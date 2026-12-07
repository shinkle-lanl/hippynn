"""
HIP-HOP-NN for particles carrying internal variables, such as orientations.
"""
import torch
from .hiphop import HipHopnnModule
from ..layers.hiplayers import HOPInteractionLayerOrient


class HipHopnnOrientModule(HipHopnnModule):
    """
    HIP-HOP-NN for particles with orientations (e.g. ellipsoids).

    Each particle has an orientation R_i whose columns are its body axes in the lab frame.
    The interaction layers use the relative orientation Q_ij = R_i^T R_j of each pair,
    so the model is invariant under a simultaneous global rotation of positions and orientations.

    .. Note::
       Each body axis is treated as having a direction. Physical ellipsoids are also unchanged by
       principal-axis sign flips (R_i -> R_i D, D diagonal with entries +-1);
       this linear expansion in Q_ij does not enforce that equivalence.
    """

    _interaction_class = HOPInteractionLayerOrient
    _interaction_kwargs = HipHopnnModule._interaction_kwargs + ("frame_projections", "frame_tensors")
    frame_projections = False  # default for models pickled before this option existed

    def __init__(self, *args, frame_projections=False, frame_tensors=False, **kwargs):
        """
        :param frame_projections: if True, also use the components of rhat_ij in the body frames of
            particles i and j, (R_i^T rhat_ij, R_j^T rhat_ij), as interaction channels.
        :param frame_tensors: if True, add each particle's body frame to its own tensor features
            as learned l=1 and l=2 terms; see :class:`HOPInteractionLayerOrient`.
        """
        super().__init__(*args, frame_projections=frame_projections, frame_tensors=frame_tensors, **kwargs)
        self.frame_projections = frame_projections

    def forward(self, features, pair_first, pair_second, pair_dist, pair_coord, orientations):
        """
        :param orientations: (n_atoms, 3, 3) per-particle orientations R_i
        """
        # Q_ij = R_i^T R_j; (Q_ij)_ab is the dot product of axis a of i with axis b of j.
        orientations = orientations.to(pair_dist.dtype)
        pair_orient = (orientations[pair_first].transpose(1, 2) @ orientations[pair_second]).reshape(-1, 9)
        if self.frame_projections:
            rhat = pair_coord.reshape(len(pair_first), 3) / pair_dist.reshape(-1, 1)
            proj_first = torch.einsum("pab,pa->pb", orientations[pair_first], rhat)
            proj_second = torch.einsum("pab,pa->pb", orientations[pair_second], rhat)
            pair_orient = torch.cat([pair_orient, proj_first, proj_second], dim=1)
        return super().forward(features, pair_first, pair_second, pair_dist, pair_coord, pair_orient, orientations)
