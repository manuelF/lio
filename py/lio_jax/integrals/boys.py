"""High-precision JAX Boys function F_n(T) = int_0^1 u^(2n) exp(-T u^2) du for n = 0..n_max."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import erf as sp_erf

__all__ = [
    "boys_all",
    "boys_all_np",
]


def boys_all(t: jax.Array, n_max: int) -> jax.Array:
    """Compute [F_0(T), F_1(T), ..., F_{n_max}(T)] in float64 (<1e-15) or float32 (<1e-6).

    Strategy:
      - For T >= T_cut: exact erf-based F_0(T) = 0.5 * sqrt(pi / T) * erf(sqrt(T))
        followed by stable UPWARD recursion F_{k+1}(T) = ((2k + 1) F_k(T) - exp(-T)) / (2T).
      - For T < T_cut: power series expansion at n_max followed by unconditionally stable
        DOWNWARD recursion F_k(T) = (2T * F_{k+1}(T) + exp(-T)) / (2k + 1).
    Preserves `float32` when `t.dtype == jnp.float32` so mixed-precision GPU kernels stay in FP32.
    """
    is_f32 = jnp.asarray(t).dtype == jnp.float32
    dt = jnp.float32 if is_f32 else jnp.float64
    t_cut = 10.0 if is_f32 else 14.0
    n_terms = 32 if is_f32 else 65
    exp_cap = 80.0 if is_f32 else 700.0

    t = jnp.asarray(t, dtype=dt)
    exp_neg_t = jnp.exp(-jnp.minimum(t, jnp.asarray(exp_cap, dtype=dt)))

    # --- Small/medium T branch (T < t_cut): power series for F_{n_max}(T) + downward recursion ---
    t_small = jnp.minimum(t, jnp.asarray(t_cut, dtype=dt))
    two_t = jnp.asarray(2.0, dtype=dt) * t_small
    denom0 = jnp.asarray(float(2 * n_max + 1), dtype=dt)
    term = jnp.ones_like(t_small) / denom0
    f_top = term
    for m in range(1, n_terms):
        term = term * two_t / jnp.asarray(float(2 * n_max + 2 * m + 1), dtype=dt)
        f_top = f_top + term
    f_top = exp_neg_t * f_top

    down_list = [None] * (n_max + 1)
    down_list[n_max] = f_top
    cur = f_top
    for k in range(n_max - 1, -1, -1):
        cur = (jnp.asarray(2.0, dtype=dt) * t_small * cur + exp_neg_t) / jnp.asarray(float(2 * k + 1), dtype=dt)
        down_list[k] = cur
    f_down = jnp.stack(down_list, axis=-1)

    # --- Large T branch (T >= t_cut): F_0 via erf + upward recursion ---
    t_safe = jnp.maximum(t, jnp.asarray(t_cut, dtype=dt))
    sqrt_t = jnp.sqrt(t_safe)
    f0_large = jnp.asarray(0.5 * math.sqrt(math.pi), dtype=dt) * jax.scipy.special.erf(sqrt_t) / sqrt_t
    up_list = [f0_large]
    cur_up = f0_large
    inv_2t = jnp.asarray(0.5, dtype=dt) / t_safe
    for k in range(n_max):
        cur_up = (jnp.asarray(float(2 * k + 1), dtype=dt) * cur_up - exp_neg_t) * inv_2t
        up_list.append(cur_up)
    f_up = jnp.stack(up_list, axis=-1)

    use_large = (t >= jnp.asarray(t_cut, dtype=dt))[..., None]
    return jnp.where(use_large, f_up, f_down)


def boys_all_np(t: np.ndarray, n_max: int) -> np.ndarray:
    """Fast vectorized CPU C/NumPy Boys function [F_0(T)..F_{n_max}(T)] (<1e-15 error, zero JIT cost)."""
    t = np.asarray(t, dtype=np.float64)
    out = np.empty(t.shape + (n_max + 1,), dtype=np.float64)
    large_mask = t >= 14.0
    small_mask = ~large_mask

    if np.any(small_mask):
        ts = t[small_mask]
        exp_neg = np.exp(-ts)
        two_t = 2.0 * ts
        term = np.full_like(ts, 1.0 / float(2 * n_max + 1))
        f_top = term.copy()
        base_d = 2 * n_max + 1
        for m in range(1, 65):
            term *= two_t / float(base_d + 2 * m)
            f_top += term
        f_top *= exp_neg

        sub = np.empty((ts.size, n_max + 1), dtype=np.float64)
        sub[:, n_max] = f_top
        cur = f_top
        for k in range(n_max - 1, -1, -1):
            cur = (two_t * cur + exp_neg) / float(2 * k + 1)
            sub[:, k] = cur
        out[small_mask] = sub

    if np.any(large_mask):
        tl = t[large_mask]
        exp_neg_l = np.exp(- np.minimum(tl, 700.0))
        sqrt_t = np.sqrt(tl)
        f0 = (0.5 * math.sqrt(math.pi)) * sp_erf(sqrt_t) / sqrt_t
        sub_l = np.empty((tl.size, n_max + 1), dtype=np.float64)
        sub_l[:, 0] = f0
        cur_l = f0
        inv_2t = 0.5 / tl
        for k in range(n_max):
            cur_l = (float(2 * k + 1) * cur_l - exp_neg_l) * inv_2t
            sub_l[:, k + 1] = cur_l
        out[large_mask] = sub_l

    return out
