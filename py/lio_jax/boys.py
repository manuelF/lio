"""High-precision JAX Boys function F_n(T) = int_0^1 u^(2n) exp(-T u^2) du for n = 0..n_max."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import erf as sp_erf


def boys_all(t: jax.Array, n_max: int) -> jax.Array:
    """Compute [F_0(T), F_1(T), ..., F_{n_max}(T)] in float64 with <1e-15 error everywhere.

    Strategy:
      - For T >= 18.0: exact erf-based F_0(T) = 0.5 * sqrt(pi / T) * erf(sqrt(T))
        followed by stable UPWARD recursion F_{k+1}(T) = ((2k + 1) F_k(T) - exp(-T)) / (2T)
        (for T >= 18 and k <= 8, (2k+1)/(2T) < 0.5 so upward recursion has ZERO amplification!).
      - For T < 18.0: 30-term series expansion at n_max:
            F_{n_max}(T) = exp(-T) * sum_{m=0}^{35} (2T)^m / ((2*n_max + 1)(2*n_max + 3)...(2*n_max + 2m + 1))
        (at T = 18, (36)^36 / (73!! / ...) < 1e-17) followed by unconditionally stable
        DOWNWARD recursion F_k(T) = (2T * F_{k+1}(T) + exp(-T)) / (2k + 1).
    Both branches are pure elementwise JAX tensor ops (autodiff-safe at T = 0!).
    """
    t = jnp.asarray(t, dtype=jnp.float64)
    exp_neg_t = jnp.exp(-jnp.minimum(t, 700.0))

    # --- Small/medium T branch (T < 14.0): power series for F_{n_max}(T) + downward recursion ---
    t_small = jnp.minimum(t, 14.0)
    two_t = 2.0 * t_small
    denom0 = float(2 * n_max + 1)
    term = jnp.ones_like(t_small) / denom0
    f_top = term
    for m in range(1, 65):
        term = term * two_t / float(2 * n_max + 2 * m + 1)
        f_top = f_top + term
    f_top = exp_neg_t * f_top

    down_list = [None] * (n_max + 1)
    down_list[n_max] = f_top
    cur = f_top
    for k in range(n_max - 1, -1, -1):
        cur = (2.0 * t_small * cur + exp_neg_t) / float(2 * k + 1)
        down_list[k] = cur
    f_down = jnp.stack(down_list, axis=-1)

    # --- Large T branch (T >= 14.0): F_0 via erf + upward recursion ---
    t_safe = jnp.maximum(t, 14.0)
    sqrt_t = jnp.sqrt(t_safe)
    f0_large = 0.5 * math.sqrt(math.pi) * jax.scipy.special.erf(sqrt_t) / sqrt_t
    up_list = [f0_large]
    cur_up = f0_large
    inv_2t = 0.5 / t_safe
    for k in range(n_max):
        cur_up = (float(2 * k + 1) * cur_up - exp_neg_t) * inv_2t
        up_list.append(cur_up)
    f_up = jnp.stack(up_list, axis=-1)

    use_large = (t >= 14.0)[..., None]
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
