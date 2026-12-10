"""McMurchie-Davidson Hermite expansion coefficients `E_{t}^{i,j}` and Coulomb integrals `R_{t,u,v}`.

Provides both NumPy (zero-JIT CPU) and JAX (GPU/AD-differentiable) implementations
together with canonical tetrahedral `(t, u, v)` index tables matching the CUDA
kernels in `lio_jax/backends/cuda_kernels/lio_boys_hermite.cuh`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.integrals.boys import boys_all, boys_all_np

__all__ = [
    "SHIFT_X_L2_TO_L3",
    "SHIFT_X_L4_TO_L5",
    "SHIFT_Y_L2_TO_L3",
    "SHIFT_Y_L4_TO_L5",
    "SHIFT_Z_L2_TO_L3",
    "SHIFT_Z_L4_TO_L5",
    "TUV_INDEX_L4",
    "TUV_INDEX_L5",
    "TUV_INDEX_L6",
    "TUV_LIST_BY_L",
    "TUV_LIST_L2",
    "TUV_LIST_L3",
    "TUV_LIST_L4",
    "TUV_LIST_L5",
    "TUV_LIST_L6",
    "hermite_e_1d",
    "hermite_e_1d_np",
    "hermite_e_single_center_1d",
    "hermite_e_single_center_1d_np",
    "hermite_r_3d",
    "hermite_r_3d_np",
]


def _make_tuv_list(l_max: int) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (t, u, tot - t - u)
        for tot in range(l_max + 1)
        for t in range(tot + 1)
        for u in range(tot - t + 1)
    )


TUV_LIST_L2: tuple[tuple[int, int, int], ...] = _make_tuv_list(2)
TUV_LIST_L3: tuple[tuple[int, int, int], ...] = _make_tuv_list(3)
TUV_LIST_L4: tuple[tuple[int, int, int], ...] = _make_tuv_list(4)
TUV_LIST_L5: tuple[tuple[int, int, int], ...] = _make_tuv_list(5)
TUV_LIST_L6: tuple[tuple[int, int, int], ...] = _make_tuv_list(6)

TUV_INDEX_L4: dict[tuple[int, int, int], int] = {tuv: idx for idx, tuv in enumerate(TUV_LIST_L4)}
TUV_INDEX_L5: dict[tuple[int, int, int], int] = {tuv: idx for idx, tuv in enumerate(TUV_LIST_L5)}
TUV_INDEX_L6: dict[tuple[int, int, int], int] = {tuv: idx for idx, tuv in enumerate(TUV_LIST_L6)}

TUV_LIST_BY_L: dict[int, tuple[tuple[int, int, int], ...]] = {
    lv: _make_tuv_list(lv) for lv in range(7)
}

# Derivative shift lookup tables mapping (t, u, v) -> (t+1,u,v), (t,u+1,v), (t,u,v+1).
SHIFT_X_L4_TO_L5: tuple[int, ...] = tuple(TUV_INDEX_L5[(t + 1, u, v)] for (t, u, v) in TUV_LIST_L4)
SHIFT_Y_L4_TO_L5: tuple[int, ...] = tuple(TUV_INDEX_L5[(t, u + 1, v)] for (t, u, v) in TUV_LIST_L4)
SHIFT_Z_L4_TO_L5: tuple[int, ...] = tuple(TUV_INDEX_L5[(t, u, v + 1)] for (t, u, v) in TUV_LIST_L4)
SHIFT_X_L2_TO_L3: tuple[int, ...] = tuple(TUV_INDEX_L5[(t + 1, u, v)] for (t, u, v) in TUV_LIST_L2)
SHIFT_Y_L2_TO_L3: tuple[int, ...] = tuple(TUV_INDEX_L5[(t, u + 1, v)] for (t, u, v) in TUV_LIST_L2)
SHIFT_Z_L2_TO_L3: tuple[int, ...] = tuple(TUV_INDEX_L5[(t, u, v + 1)] for (t, u, v) in TUV_LIST_L2)


def hermite_e_1d_np(
    max_a: int,
    max_b: int,
    pa: np.ndarray,
    pb: np.ndarray,
    inv_2p: np.ndarray,
) -> dict[tuple[int, int, int], np.ndarray]:
    """Computes 1D McMurchie-Davidson expansion coefficients `E_{t}^{i,j}` in NumPy.

    Args:
      max_a: Maximum bra Cartesian power `i`.
      max_b: Maximum ket Cartesian power `j`.
      pa: Displacement `P_x - A_x` in Bohr.
      pb: Displacement `P_x - B_x` in Bohr.
      inv_2p: `1 / (2 * (alpha + beta))` in Bohr^2.

    Returns:
      Dictionary mapping `(i, j, t)` to arrays matching `pa.shape`.
    """
    e: dict[tuple[int, int, int], np.ndarray] = {(0, 0, 0): np.ones_like(pa)}
    for i in range(max_a):
        for t in range(i + 2):
            acc: np.ndarray | None = None
            if (i, 0, t - 1) in e:
                acc = inv_2p * e[(i, 0, t - 1)]
            if (i, 0, t) in e:
                term = pa * e[(i, 0, t)]
                acc = term if acc is None else (acc + term)
            if (i, 0, t + 1) in e:
                term = float(t + 1) * e[(i, 0, t + 1)]
                acc = term if acc is None else (acc + term)
            if acc is not None:
                e[(i + 1, 0, t)] = acc

    for j in range(max_b):
        for i in range(max_a + 1):
            for t in range(i + j + 2):
                acc = None
                if (i, j, t - 1) in e:
                    acc = inv_2p * e[(i, j, t - 1)]
                if (i, j, t) in e:
                    term = pb * e[(i, j, t)]
                    acc = term if acc is None else (acc + term)
                if (i, j, t + 1) in e:
                    term = float(t + 1) * e[(i, j, t + 1)]
                    acc = term if acc is None else (acc + term)
                if acc is not None:
                    e[(i, j + 1, t)] = acc
    return e


def hermite_e_single_center_1d_np(
    max_c: int,
    inv_2gamma: np.ndarray,
) -> dict[tuple[int, int], np.ndarray]:
    """Computes single-center 1D Hermite coefficients `E_t^{k,0}` for auxiliary Gaussians in NumPy.

    Args:
      max_c: Maximum auxiliary Cartesian power `k`.
      inv_2gamma: `1 / (2 * gamma)` in Bohr^2.

    Returns:
      Dictionary mapping `(k, t)` to arrays matching `inv_2gamma.shape`.
    """
    e: dict[tuple[int, int], np.ndarray] = {(0, 0): np.ones_like(inv_2gamma)}
    for k in range(max_c):
        for t in range(k + 2):
            acc: np.ndarray | None = None
            if (k, t - 1) in e:
                acc = inv_2gamma * e[(k, t - 1)]
            if (k, t + 1) in e:
                term = float(t + 1) * e[(k, t + 1)]
                acc = term if acc is None else (acc + term)
            if acc is not None:
                e[(k + 1, t)] = acc
    return e


def hermite_r_3d_np(
    l_max: int,
    p: np.ndarray,
    rx: np.ndarray,
    ry: np.ndarray,
    rz: np.ndarray,
    omega: float = 0.0,
) -> dict[tuple[int, int, int], np.ndarray]:
    """Computes 3D Hermite Coulomb auxiliary integrals `R_{t,u,v}(p, r)` in NumPy.

    Supports both full Coulomb (`1/r`, `omega=0`) and long-range attenuated
    Coulomb (`erf(omega * r) / r`, `omega > 0`).

    Args:
      l_max: Maximum total Hermite order `t + u + v`.
      p: Effective Gaussian exponent in Bohr^-2.
      rx: x-component of displacement vector `P - Q` in Bohr.
      ry: y-component of displacement vector `P - Q` in Bohr.
      rz: z-component of displacement vector `P - Q` in Bohr.
      omega: Range-separation attenuation parameter in Bohr^-1 (`0.0` for `1/r`).

    Returns:
      Dictionary mapping `(t, u, v)` (`t + u + v <= l_max`) to NumPy arrays.
    """
    if omega > 0.0:
        w2 = omega * omega
        theta = w2 / (w2 + p)
        p_eff = p * theta
        pref0 = np.sqrt(theta)
    else:
        p_eff = p
        pref0 = np.ones_like(p)
    t_arg = p_eff * (rx * rx + ry * ry + rz * rz)
    f_vals = boys_all_np(t_arg, l_max)

    r_table: dict[tuple[int, int, int, int], np.ndarray] = {}
    neg_2p = -2.0 * p_eff
    pow_n = pref0.copy()
    for n in range(l_max + 1):
        r_table[(n, 0, 0, 0)] = pow_n * f_vals[..., n]
        pow_n = pow_n * neg_2p

    for tot in range(1, l_max + 1):
        for n in range(l_max - tot, -1, -1):
            for t in range(tot + 1):
                for u in range(tot - t + 1):
                    v = tot - t - u
                    if t > 0:
                        term = rx * r_table[(n + 1, t - 1, u, v)]
                        if t > 1:
                            term = term + float(t - 1) * r_table[(n + 1, t - 2, u, v)]
                    elif u > 0:
                        term = ry * r_table[(n + 1, 0, u - 1, v)]
                        if u > 1:
                            term = term + float(u - 1) * r_table[(n + 1, 0, u - 2, v)]
                    else:
                        term = rz * r_table[(n + 1, 0, 0, v - 1)]
                        if v > 1:
                            term = term + float(v - 1) * r_table[(n + 1, 0, 0, v - 2)]
                    r_table[(n, t, u, v)] = term

    return {
        (t, u, tot - t - u): r_table[(0, t, u, tot - t - u)]
        for tot in range(l_max + 1)
        for t in range(tot + 1)
        for u in range(tot - t + 1)
    }


def _add_terms(a: jax.Array | None, b: jax.Array | None) -> jax.Array | None:
    if a is None:
        return b
    if b is None:
        return a
    return a + b


def hermite_e_1d(
    max_a: int,
    max_b: int,
    pa: jax.Array,
    pb: jax.Array,
    inv_2p: jax.Array,
) -> dict[tuple[int, int, int], jax.Array]:
    """Computes 1D McMurchie-Davidson expansion coefficients `E_{t}^{i,j}` in JAX.

    Args:
      max_a: Maximum bra Cartesian power `i`.
      max_b: Maximum ket Cartesian power `j`.
      pa: Displacement `P_x - A_x` in Bohr.
      pb: Displacement `P_x - B_x` in Bohr.
      inv_2p: `1 / (2 * (alpha + beta))` in Bohr^2.

    Returns:
      Dictionary mapping `(i, j, t)` to JAX arrays matching `pa.shape`.
    """
    e: dict[tuple[int, int, int], jax.Array] = {(0, 0, 0): jnp.ones_like(pa)}
    for i in range(max_a):
        for t in range(i + 2):
            val: jax.Array | None = None
            if (i, 0, t - 1) in e:
                val = _add_terms(val, inv_2p * e[(i, 0, t - 1)])
            if (i, 0, t) in e:
                val = _add_terms(val, pa * e[(i, 0, t)])
            if (i, 0, t + 1) in e:
                val = _add_terms(val, float(t + 1) * e[(i, 0, t + 1)])
            if val is not None:
                e[(i + 1, 0, t)] = val

    for j in range(max_b):
        for i in range(max_a + 1):
            for t in range(i + j + 2):
                val = None
                if (i, j, t - 1) in e:
                    val = _add_terms(val, inv_2p * e[(i, j, t - 1)])
                if (i, j, t) in e:
                    val = _add_terms(val, pb * e[(i, j, t)])
                if (i, j, t + 1) in e:
                    val = _add_terms(val, float(t + 1) * e[(i, j, t + 1)])
                if val is not None:
                    e[(i, j + 1, t)] = val
    return e


def hermite_e_single_center_1d(
    max_c: int,
    inv_2gamma: jax.Array,
) -> dict[tuple[int, int], jax.Array]:
    """Computes single-center 1D Hermite coefficients `E_t^{k,0}` for auxiliary Gaussians in JAX.

    Args:
      max_c: Maximum auxiliary Cartesian power `k`.
      inv_2gamma: `1 / (2 * gamma)` in Bohr^2.

    Returns:
      Dictionary mapping `(k, t)` to JAX arrays matching `inv_2gamma.shape`.
    """
    e: dict[tuple[int, int], jax.Array] = {(0, 0): jnp.ones_like(inv_2gamma)}
    for k in range(max_c):
        for t in range(k + 2):
            val: jax.Array | None = None
            if (k, t - 1) in e:
                val = _add_terms(val, inv_2gamma * e[(k, t - 1)])
            if (k, t + 1) in e:
                val = _add_terms(val, float(t + 1) * e[(k, t + 1)])
            if val is not None:
                e[(k + 1, t)] = val
    return e


def hermite_r_3d(
    l_max: int,
    p: jax.Array,
    rx: jax.Array,
    ry: jax.Array,
    rz: jax.Array,
    omega: float = 0.0,
) -> dict[tuple[int, int, int], jax.Array]:
    """Computes 3D Hermite Coulomb auxiliary integrals `R_{t,u,v}(p, r)` in JAX.

    Args:
      l_max: Maximum total Hermite order `t + u + v`.
      p: Effective Gaussian exponent in Bohr^-2.
      rx: x-component of displacement vector `P - Q` in Bohr.
      ry: y-component of displacement vector `P - Q` in Bohr.
      rz: z-component of displacement vector `P - Q` in Bohr.
      omega: Range-separation attenuation parameter in Bohr^-1 (`0.0` for `1/r`).

    Returns:
      Dictionary mapping `(t, u, v)` (`t + u + v <= l_max`) to JAX arrays.
    """
    if omega > 0.0:
        w2 = jnp.asarray(omega * omega, dtype=p.dtype)
        theta = w2 / (w2 + p)
        p_eff = p * theta
        pref0 = jnp.sqrt(theta)
    else:
        p_eff = p
        pref0 = jnp.ones_like(p)
    t_arg = p_eff * (rx * rx + ry * ry + rz * rz)
    f_vals = boys_all(t_arg, l_max)

    r_table: dict[tuple[int, int, int, int], jax.Array] = {}
    neg_2p = jnp.asarray(-2.0, dtype=p.dtype) * p_eff
    pow_n = pref0
    for n in range(l_max + 1):
        r_table[(n, 0, 0, 0)] = pow_n * f_vals[..., n]
        pow_n = pow_n * neg_2p

    for tot in range(1, l_max + 1):
        for n in range(l_max - tot, -1, -1):
            for t in range(tot + 1):
                for u in range(tot - t + 1):
                    v = tot - t - u
                    if t > 0:
                        term = rx * r_table[(n + 1, t - 1, u, v)]
                        if t > 1:
                            term = term + float(t - 1) * r_table[(n + 1, t - 2, u, v)]
                    elif u > 0:
                        term = ry * r_table[(n + 1, 0, u - 1, v)]
                        if u > 1:
                            term = term + float(u - 1) * r_table[(n + 1, 0, u - 2, v)]
                    else:
                        term = rz * r_table[(n + 1, 0, 0, v - 1)]
                        if v > 1:
                            term = term + float(v - 1) * r_table[(n + 1, 0, 0, v - 2)]
                    r_table[(n, t, u, v)] = term

    return {
        (t, u, tot - t - u): r_table[(0, t, u, tot - t - u)]
        for tot in range(l_max + 1)
        for t in range(tot + 1)
        for u in range(tot - t + 1)
    }
