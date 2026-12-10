"""Real-time electronic and nuclear dynamics utilities and propagators."""

from __future__ import annotations

from lio_jax.dynamics import propagators
from lio_jax.dynamics.propagators import (
    FockBiasSpec,
    TDFieldSpec,
    build_dense_coulomb_matrix_if_small,
    build_fock_bias,
    build_td_canonical_on,
    eval_electric_field_jnp,
    eval_fock_bias_scale_jnp,
    eval_fock_bias_scale_np,
    magnus_bch_real_split,
    magnus_bch_real_split_batched,
    magnus_expm_cossin,
    solve_j_fast_td,
)

__all__ = [
    "propagators",
    "TDFieldSpec",
    "FockBiasSpec",
    "build_fock_bias",
    "eval_fock_bias_scale_np",
    "eval_fock_bias_scale_jnp",
    "eval_electric_field_jnp",
    "build_td_canonical_on",
    "magnus_bch_real_split",
    "magnus_bch_real_split_batched",
    "magnus_expm_cossin",
    "build_dense_coulomb_matrix_if_small",
    "solve_j_fast_td",
]
