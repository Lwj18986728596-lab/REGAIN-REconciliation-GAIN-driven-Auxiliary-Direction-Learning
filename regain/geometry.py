"""Stiefel-geometry utilities used by Regain optimization."""

from .formulation import (
    combine_basis_step,
    fro_inner,
    proj_tangent,
    qr_retr,
    random_stiefel,
    sample_ball_vector,
    tangent_dimension,
    warm_start_stiefel,
)

__all__ = [
    "combine_basis_step",
    "fro_inner",
    "proj_tangent",
    "qr_retr",
    "random_stiefel",
    "sample_ball_vector",
    "tangent_dimension",
    "warm_start_stiefel",
]
