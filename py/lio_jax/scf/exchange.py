"""Exact Hartree-Fock and range-separated hybrid exchange dispatch for SCF."""

from __future__ import annotations

from typing import Literal, overload

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.config import LioConfig
from lio_jax.integrals.cosx import CosxIncState, evaluate_cosx_exchange_incremental
from lio_jax.integrals.exchange_ri import ExchangeLRFitData, compute_exchange_ri_k

__all__ = [
    "eval_hf_exchange_closed_gpu",
    "eval_hf_exchange_open_gpu",
]


@overload
def eval_hf_exchange_closed_gpu(
    cfg: LioConfig,
    exch_full_fit: ExchangeLRFitData | None,
    exch_lr_fit: ExchangeLRFitData | None,
    rho_a: jax.Array | np.ndarray,
    cur_mo_a: jax.Array | np.ndarray | None = None,
    *,
    cosx_use_coarse: bool = False,
    cosx_inc_full: CosxIncState | None = None,
    cosx_inc_lr: CosxIncState | None = None,
    return_inc_state: Literal[False] = False,
) -> tuple[jax.Array, jax.Array | None]: ...


@overload
def eval_hf_exchange_closed_gpu(
    cfg: LioConfig,
    exch_full_fit: ExchangeLRFitData | None,
    exch_lr_fit: ExchangeLRFitData | None,
    rho_a: jax.Array | np.ndarray,
    cur_mo_a: jax.Array | np.ndarray | None = None,
    *,
    cosx_use_coarse: bool = False,
    cosx_inc_full: CosxIncState | None = None,
    cosx_inc_lr: CosxIncState | None = None,
    return_inc_state: Literal[True],
) -> tuple[jax.Array, jax.Array | None, CosxIncState | None, CosxIncState | None]: ...


def eval_hf_exchange_closed_gpu(
    cfg: LioConfig,
    exch_full_fit: ExchangeLRFitData | None,
    exch_lr_fit: ExchangeLRFitData | None,
    rho_a: jax.Array | np.ndarray,
    cur_mo_a: jax.Array | np.ndarray | None = None,
    *,
    cosx_use_coarse: bool = False,
    cosx_inc_full: CosxIncState | None = None,
    cosx_inc_lr: CosxIncState | None = None,
    return_inc_state: bool = False,
) -> (
    tuple[jax.Array, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, CosxIncState | None, CosxIncState | None]
):
    """Evaluate closed-shell hybrid / range-separated RI-K or COSX exchange `(e_hf_x, K_a)` in FP64.

    Note: `rho_a = 2 P_alpha = cur_mo_a @ cur_mo_a.T`, so `K_a = K[P_alpha] = 0.5 * K[rho_a]`
    and `E_hf_x = -0.5 * Tr(rho_a @ K_a)`.
    """
    has_full = (cfg.hf_alpha > 0.0) and (exch_full_fit is not None)
    has_lr = (cfg.hf_beta > 0.0) and (exch_lr_fit is not None)
    if not (has_full or has_lr):
        if return_inc_state:
            return jnp.asarray(0.0, dtype=jnp.float64), None, None, None
        return jnp.asarray(0.0, dtype=jnp.float64), None
    k_tot: jax.Array | None = None
    new_inc_full: CosxIncState | None = None
    new_inc_lr: CosxIncState | None = None
    ra_j = jnp.asarray(rho_a, dtype=jnp.float64)
    if has_full:
        assert exch_full_fit is not None
        if exch_full_fit.cosx_data is not None:
            k_f, _, new_inc_full = evaluate_cosx_exchange_incremental(
                exch_full_fit.cosx_data, ra_j, None, use_coarse=cosx_use_coarse, inc_state=cosx_inc_full
            )
        else:
            k_f = compute_exchange_ri_k(exch_full_fit, c_occ=cur_mo_a, rho_s=None if cur_mo_a is not None else rho_a)
        k_tot = (0.5 * float(cfg.hf_alpha)) * k_f
    if has_lr:
        assert exch_lr_fit is not None
        if exch_lr_fit.cosx_data is not None:
            k_l, _, new_inc_lr = evaluate_cosx_exchange_incremental(
                exch_lr_fit.cosx_data, ra_j, None, use_coarse=cosx_use_coarse, inc_state=cosx_inc_lr
            )
        else:
            k_l = compute_exchange_ri_k(exch_lr_fit, c_occ=cur_mo_a, rho_s=None if cur_mo_a is not None else rho_a)
        term = (0.5 * float(cfg.hf_beta)) * k_l
        k_tot = term if k_tot is None else (k_tot + term)
    assert k_tot is not None
    e_hf_x = -0.5 * jnp.sum(ra_j * k_tot)
    if return_inc_state:
        return e_hf_x, k_tot, new_inc_full, new_inc_lr
    return e_hf_x, k_tot


@overload
def eval_hf_exchange_open_gpu(
    cfg: LioConfig,
    exch_full_fit: ExchangeLRFitData | None,
    exch_lr_fit: ExchangeLRFitData | None,
    rho_a: jax.Array | np.ndarray,
    rho_b: jax.Array | np.ndarray,
    cur_mo_a: jax.Array | np.ndarray | None = None,
    cur_mo_b: jax.Array | np.ndarray | None = None,
    *,
    cosx_use_coarse: bool = False,
    cosx_inc_full: CosxIncState | None = None,
    cosx_inc_lr: CosxIncState | None = None,
    return_inc_state: Literal[False] = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]: ...


@overload
def eval_hf_exchange_open_gpu(
    cfg: LioConfig,
    exch_full_fit: ExchangeLRFitData | None,
    exch_lr_fit: ExchangeLRFitData | None,
    rho_a: jax.Array | np.ndarray,
    rho_b: jax.Array | np.ndarray,
    cur_mo_a: jax.Array | np.ndarray | None = None,
    cur_mo_b: jax.Array | np.ndarray | None = None,
    *,
    cosx_use_coarse: bool = False,
    cosx_inc_full: CosxIncState | None = None,
    cosx_inc_lr: CosxIncState | None = None,
    return_inc_state: Literal[True],
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, CosxIncState | None, CosxIncState | None]: ...


def eval_hf_exchange_open_gpu(
    cfg: LioConfig,
    exch_full_fit: ExchangeLRFitData | None,
    exch_lr_fit: ExchangeLRFitData | None,
    rho_a: jax.Array | np.ndarray,
    rho_b: jax.Array | np.ndarray,
    cur_mo_a: jax.Array | np.ndarray | None = None,
    cur_mo_b: jax.Array | np.ndarray | None = None,
    *,
    cosx_use_coarse: bool = False,
    cosx_inc_full: CosxIncState | None = None,
    cosx_inc_lr: CosxIncState | None = None,
    return_inc_state: bool = False,
) -> (
    tuple[jax.Array, jax.Array | None, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, jax.Array | None, CosxIncState | None, CosxIncState | None]
):
    """Evaluate open-shell hybrid / range-separated RI-K or COSX exchange `(e_hf_x, K_a, K_b)` in FP64."""
    has_full = (cfg.hf_alpha > 0.0) and (exch_full_fit is not None)
    has_lr = (cfg.hf_beta > 0.0) and (exch_lr_fit is not None)
    if not (has_full or has_lr):
        if return_inc_state:
            return jnp.asarray(0.0, dtype=jnp.float64), None, None, None, None
        return jnp.asarray(0.0, dtype=jnp.float64), None, None
    ka_tot: jax.Array | None = None
    kb_tot: jax.Array | None = None
    new_inc_full: CosxIncState | None = None
    new_inc_lr: CosxIncState | None = None
    ra_j = jnp.asarray(rho_a, dtype=jnp.float64)
    rb_j = jnp.asarray(rho_b, dtype=jnp.float64)
    if has_full:
        assert exch_full_fit is not None
        if exch_full_fit.cosx_data is not None:
            ka_f, kb_f, new_inc_full = evaluate_cosx_exchange_incremental(
                exch_full_fit.cosx_data, ra_j, rb_j, use_coarse=cosx_use_coarse, inc_state=cosx_inc_full
            )
            assert kb_f is not None
        else:
            ka_f = compute_exchange_ri_k(exch_full_fit, c_occ=cur_mo_a, rho_s=None if cur_mo_a is not None else rho_a)
            kb_f = compute_exchange_ri_k(exch_full_fit, c_occ=cur_mo_b, rho_s=None if cur_mo_b is not None else rho_b)
        ka_tot = float(cfg.hf_alpha) * ka_f
        kb_tot = float(cfg.hf_alpha) * kb_f
    if has_lr:
        assert exch_lr_fit is not None
        if exch_lr_fit.cosx_data is not None:
            ka_l, kb_l, new_inc_lr = evaluate_cosx_exchange_incremental(
                exch_lr_fit.cosx_data, ra_j, rb_j, use_coarse=cosx_use_coarse, inc_state=cosx_inc_lr
            )
            assert kb_l is not None
        else:
            ka_l = compute_exchange_ri_k(exch_lr_fit, c_occ=cur_mo_a, rho_s=None if cur_mo_a is not None else rho_a)
            kb_l = compute_exchange_ri_k(exch_lr_fit, c_occ=cur_mo_b, rho_s=None if cur_mo_b is not None else rho_b)
        ta = float(cfg.hf_beta) * ka_l
        tb = float(cfg.hf_beta) * kb_l
        ka_tot = ta if ka_tot is None else (ka_tot + ta)
        kb_tot = tb if kb_tot is None else (kb_tot + tb)
    assert ka_tot is not None and kb_tot is not None
    e_hf_x = -0.5 * (jnp.sum(ra_j * ka_tot) + jnp.sum(rb_j * kb_tot))
    if return_inc_state:
        return e_hf_x, ka_tot, kb_tot, new_inc_full, new_inc_lr
    return e_hf_x, ka_tot, kb_tot
