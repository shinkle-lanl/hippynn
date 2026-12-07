"""
Interaction layers for particles carrying internal variables, such as orientations.
"""
import torch
from ... import custom_kernels
from .interactions import HOPInteractionLayer
from .tensors import pmaps


class HOPInteractionLayerOrient(HOPInteractionLayer):
    """
    HIP-HOP interaction layer for particles with orientations R_i.

    Each tensor sensitivity s_nu(r_ij) T_k(rhat_ij) is modulated by the relative orientation
    Q_ij = R_i^T R_j, so the message weights become::

        V0_{nu,ab} + sum_{alpha,beta} V^(alpha,beta)_{nu,ab} Q_ij[alpha,beta]

    ``int_weights`` holds V0, so this layer reduces exactly to :class:`HOPInteractionLayer`
    when ``orient_weights`` is zero. ``orient_weights[3 * alpha + beta]`` holds V^(alpha,beta).

    With ``frame_projections=True``, six more channels follow Q_ij: the components of rhat_ij in
    the body frame of particle i, then of particle j.

    With ``frame_tensors=True``, each particle's own frame is added to its tensor features before
    the invariants are formed: R_i c_f to the l=1 part and the l=2 part of R_i D_f R_i^T to the l=2 part,
    with learned body-frame vectors c_f (``frame_vec_weights``) and symmetric matrices D_f
    (``frame_quad_weights``) for each feature f. No l=3 frame term is added.
    """

    frame_tensors = False  # default for models pickled before this option existed

    def __init__(self, *args, frame_projections=False, frame_tensors=False, **kwargs):
        super().__init__(*args, **kwargs)
        n_orient = 15 if frame_projections else 9
        self.orient_weights = torch.nn.Parameter(torch.Tensor(n_orient, self.n_dist, self.nf_out, self.nf_in))
        # Initialize each orientation channel like the scalar channel.
        for w in self.orient_weights.data:
            torch.nn.init.xavier_normal_(w)

        self.frame_tensors = frame_tensors
        if frame_tensors:
            if self.invars.l_max < 1:
                raise ValueError("frame_tensors requires l_max >= 1.")
            self.frame_vec_weights = torch.nn.Parameter(torch.Tensor(self.nf_out, 3))
            torch.nn.init.xavier_normal_(self.frame_vec_weights)
            if self.invars.l_max >= 2:
                self.frame_quad_weights = torch.nn.Parameter(torch.Tensor(self.nf_out, 3, 3))
                torch.nn.init.xavier_normal_(self.frame_quad_weights)
                self.quad_pmap = torch.nn.Parameter(pmaps[2].clone(), requires_grad=False)

    def regularization_params(self):
        params = [*super().regularization_params(), self.orient_weights]
        if self.frame_tensors:
            params.append(self.frame_vec_weights)
            if self.invars.l_max >= 2:
                params.append(self.frame_quad_weights)
        return params

    def _frame_tensor_features(self, orientations, n_tensor_comp):
        """
        :param orientations: (n_atoms, 3, 3) per-particle orientations R_i
        :return: frame terms in the tensor-feature layout, shape (n_atoms, n_tensor, n_feat)
        """
        n_atoms = orientations.shape[0]
        vec = torch.einsum("aij,fj->aif", orientations, self.frame_vec_weights)
        parts = [orientations.new_zeros(n_atoms, 1, self.nf_out), vec]
        if self.invars.l_max >= 2:
            # Only the symmetric part of D_f contributes, since the l=2 map is symmetric.
            quad = torch.einsum("aij,fjk,alk,ilm->amf", orientations, self.frame_quad_weights, orientations, self.quad_pmap)
            parts.append(quad)
        n_done = sum(p.shape[1] for p in parts)
        parts.append(orientations.new_zeros(n_atoms, n_tensor_comp - n_done, self.nf_out))
        return torch.cat(parts, dim=1)

    def forward(self, in_features, pair_first, pair_second, dist_pairs, tensor_rhats, pair_orient, orientations):
        """
        :param pair_orient: (n_pairs, 9 or 15) flattened Q_ij, optionally followed by the frame projections
        :param orientations: (n_atoms, 3, 3) per-particle orientations R_i
        """
        features_out_selfpart = self.selfint(in_features)

        n_atoms_real = in_features.shape[0]
        n_pair, n_tensor_comp = tensor_rhats.shape

        # Channels [1, orientation terms] for each tensor sensitivity, shape (n_pairs, n_tensor * n_channel * n_nu)
        n_channel = 1 + pair_orient.shape[1]
        orient_channels = torch.cat([torch.ones_like(pair_orient[:, :1]), pair_orient], dim=1)
        sense_scalar = self.sensitivity(dist_pairs)
        sensitivity = tensor_rhats[:, :, None, None] * orient_channels[:, None, :, None] * sense_scalar[:, None, None, :]
        sense_flat = sensitivity.reshape(n_pair, n_tensor_comp * n_channel * self.n_dist)

        env_features = custom_kernels.envsum(sense_flat, in_features, pair_first, pair_second)

        # apply weights to tensor features, in the same channel order as the sensitivities
        weights = torch.cat([self.int_weights.unsqueeze(0), self.orient_weights], dim=0)
        weights_rs = weights.permute(0, 1, 3, 2).reshape(n_channel * self.n_dist * self.nf_in, self.nf_out)
        env_rs = env_features.reshape(n_atoms_real * n_tensor_comp, n_channel * self.n_dist * self.nf_in)
        tensor_features = torch.mm(env_rs, weights_rs)
        tensor_features = tensor_features.reshape(n_atoms_real, n_tensor_comp, self.nf_out)
        if self.frame_tensors:
            tensor_features = tensor_features + self._frame_tensor_features(orientations, n_tensor_comp)

        return self._mix_invariants(tensor_features) + features_out_selfpart
