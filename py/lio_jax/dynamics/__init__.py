"""Real-time electronic and nuclear dynamics utilities and drivers.

Eagerly exports shared propagators and field/bias specs from
:mod:`lio_jax.dynamics.propagators` (zero dependency on ``scf``). Full dynamics
engines live in ``lio_jax.dynamics.{tddft,tbdft,mm_md,tddft_mo,diff_tddft,
response_kernels,ehrenfest,nonadiabatic,mm_bath}``.
"""

from __future__ import annotations

from lio_jax.dynamics import propagators
from lio_jax.dynamics.propagators import (
    FockBiasSpec,
    PreconditionedRIJData,
    TDFieldSpec,
    build_dense_coulomb_matrix_if_small,
    build_fock_bias,
    build_preconditioned_rij_fp16,
    build_td_canonical_on,
    eval_electric_field_jnp,
    eval_fock_bias_scale_jnp,
    eval_fock_bias_scale_np,
    magnus_bch_real_split,
    magnus_bch_real_split_batched,
    magnus_expm_cossin,
    solve_j_fast_td,
    solve_j_residual_fp16_td,
)

__all__ = [
    "FockBiasSpec",
    "PreconditionedRIJData",
    "TDFieldSpec",
    "build_dense_coulomb_matrix_if_small",
    "build_fock_bias",
    "build_preconditioned_rij_fp16",
    "build_td_canonical_on",
    "eval_electric_field_jnp",
    "eval_fock_bias_scale_jnp",
    "eval_fock_bias_scale_np",
    "magnus_bch_real_split",
    "magnus_bch_real_split_batched",
    "magnus_expm_cossin",
    "propagators",
    "solve_j_fast_td",
    "solve_j_residual_fp16_td",
]
