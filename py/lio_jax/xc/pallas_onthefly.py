"""On-the-fly dual-spin Pallas Triton IBP-GGA XC engine (`0 MB` persistent `phi4` VRAM).

Implements three composable XC accelerations in a single compact engine:
  1. **On-the-fly AO basis & gradient evaluation (Cat 1.2):** Recomputes `(phi, gx, gy, gz)`
     in zero-spill `32x32` register tiles instead of caching multi-GB `phi4_32` tensors,
     materializing only transient 1-channel `(phi, G, psi)` buffers during each call.
  2. **Residual BF16 Tensor-Core contraction (Cat 2.5):** Precomputes `(rho_0, grad_0, f4_0)`
     once in exact FP32 and evaluates `(K1(dP), K2(df4))` in BF16 Tensor Cores (preserving
     the full FP32 8-bit exponent range so tiny residuals never underflow).
  3. **Dual-grid differential XC (Cat 3.9):** Anchors `V_xc(P_0)` on a fine grid and adds
     `dV_xc(t)` evaluated on a coarse grid (`igrid=0`) through the exact same residual path.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton
import jax.numpy as jnp
import numpy as np

from lio_jax.core.basis import BasisSetData
from lio_jax.xc.grid import GridGroup

__all__ = [
    "MAX_ONTHEFLY_PHI_BYTES",
    "ONTHEFLY_FOCK_P_SPLIT",
    "OnTheFlyXCData",
    "ResidualXCState",
    "build_onthefly_xc_data",
    "can_use_onthefly_xc",
    "evaluate_onthefly_xc_closed",
    "evaluate_onthefly_xc_closed_with_residual",
    "evaluate_onthefly_xc_forces",
    "evaluate_onthefly_xc_open",
    "evaluate_onthefly_xc_open_with_residual",
    "evaluate_onthefly_xc_residual_closed",
    "evaluate_onthefly_xc_residual_closed_jit",
    "evaluate_onthefly_xc_residual_open",
    "evaluate_onthefly_xc_residual_open_jit",
    "prepare_residual_xc_closed",
    "prepare_residual_xc_open",
]

ONTHEFLY_FOCK_P_SPLIT: int = 2048
MAX_ONTHEFLY_PHI_BYTES: int = int(1.5 * 1024 * 1024 * 1024)  # 1.5 GiB transient 1-ch phi cap

_IBPClosedFn = Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]
_IBPOpenFn = Callable[
    [jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
]


@dataclass(frozen=True)
class OnTheFlyXCData:
    """Lightweight device-resident grid/basis metadata (`0 MB` persistent `phi4` VRAM)."""

    m: int
    max_prim: int
    tot_pts_pad: int
    n_blks32: int
    n_ch: int
    n_ptiles: int
    n_k1: int
    n_t64: int

    pts_flat: jax.Array   # (tot_pts_pad, 3) float32
    w_flat: jax.Array     # (tot_pts_pad,) float32
    gidx_flat: jax.Array  # (tot_f_pad,) int32 (sentinel m on padded cols)
    ctr_flat: jax.Array   # (tot_f_pad, 3) float32
    exp_flat: jax.Array   # (tot_f_pad, max_prim) float32
    cof_flat: jax.Array   # (tot_f_pad, max_prim) float32
    pwr_flat: jax.Array   # (tot_f_pad, 3) int32
    scl_flat: jax.Array   # (tot_f_pad,) float32

    b32_cb: jax.Array     # (n_blks32,) int32
    b32_fo: jax.Array     # (n_blks32,) int32
    b32_mc64: jax.Array   # (n_blks32,) int32

    pt_fi: jax.Array      # (n_ptiles,) int32
    pt_fj: jax.Array      # (n_ptiles,) int32

    k1_cb0: jax.Array     # (n_k1,) int32
    k1_cb1: jax.Array     # (n_k1,) int32
    k1_mc: jax.Array      # (n_k1,) int32
    k1_pbase: jax.Array   # (n_k1,) int32
    k1_j: jax.Array       # (n_k1,) int32
    k1_has1: jax.Array    # (n_k1,) int32

    t_cb: jax.Array       # (n_t64,) int32
    t_ns: jax.Array       # (n_t64,) int32
    t_nm: jax.Array       # (n_t64,) int32
    t_ti: jax.Array       # (n_t64,) int32
    t_tj: jax.Array       # (n_t64,) int32
    t_fi: jax.Array       # (n_t64,) int32
    t_fj: jax.Array       # (n_t64,) int32

    def sync_tensors(self) -> tuple[jax.Array, ...]:
        """Return representative device arrays for asynchronous timing synchronization."""
        return (self.pts_flat, self.w_flat)


@dataclass(frozen=True)
class ResidualXCState:
    """Precomputed exact-FP32 reference state at `P_0` for residual/dual-grid XC."""

    p0_a: jax.Array       # (M, M) float64
    p0_b: jax.Array | None
    dp0: jax.Array        # (n_spins, 4, tot_pts_pad) float32
    f4_0: jax.Array       # (n_spins, 4, tot_pts_pad) float32
    exc0_grid: jax.Array  # () float64 reference E_xc evaluated on this grid
    phi4_bf16: jax.Array | None = None  # optional (4, n_ch, 32, 64) bfloat16 cache for compact grids


def can_use_onthefly_xc(groups: list[GridGroup], use_float32: bool) -> bool:
    """Return True when the GPU backend and transient 1-channel buffer budget fit."""
    if (not use_float32) or (jax.default_backend() != "gpu"):
        return False
    n_ch = sum(
        ((len(g.points) + 31) // 32) * ((len(g.func_indices) + 63) // 64)
        for g in groups
        if len(g.points) > 0 and len(g.func_indices) > 0
    )
    return n_ch > 0 and (n_ch * 32 * 64 * 4 <= MAX_ONTHEFLY_PHI_BYTES)


def build_onthefly_xc_data(
    groups: list[GridGroup],
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    *,
    normalize: bool = True,
    p_split: int = ONTHEFLY_FOCK_P_SPLIT,
) -> OnTheFlyXCData:
    """Pack `GridGroup` coordinates and AO shell metadata into flat GPU arrays."""
    m = ao_basis.num_functions
    max_prim = ao_basis.shell_exps.shape[1]
    sh_ctr = rqm[ao_basis.shell_atom].astype(np.float32)
    f_sh = ao_basis.func_shell
    f_ctr = sh_ctr[f_sh]
    f_exp = ao_basis.shell_exps[f_sh].astype(np.float32)
    f_cof = ao_basis.shell_coefs[f_sh].astype(np.float32)
    f_pwr = ao_basis.func_powers.astype(np.int32)
    f_scl = (
        ao_basis.func_axial_scale.astype(np.float32)
        if normalize
        else np.ones(m, dtype=np.float32)
    )

    pts_l: list[np.ndarray] = []
    w_l: list[np.ndarray] = []
    gi_l: list[np.ndarray] = []
    ctr_l: list[np.ndarray] = []
    exp_l: list[np.ndarray] = []
    cof_l: list[np.ndarray] = []
    pwr_l: list[np.ndarray] = []
    scl_l: list[np.ndarray] = []

    b32_cb: list[int] = []
    b32_fo: list[int] = []
    b32_mc64: list[int] = []
    pt_fi: list[int] = []
    pt_fj: list[int] = []
    k1_cb0: list[int] = []
    k1_cb1: list[int] = []
    k1_mc: list[int] = []
    k1_pbase: list[int] = []
    k1_j: list[int] = []
    k1_has1: list[int] = []
    t_cb: list[int] = []
    t_ns: list[int] = []
    t_nm: list[int] = []
    t_ti: list[int] = []
    t_tj: list[int] = []
    t_fi: list[int] = []
    t_fj: list[int] = []

    n_ch = 0
    cur_pt = 0
    cur_f = 0
    cur_ptile = 0

    for g in groups:
        n_p = len(g.points)
        fn = g.func_indices
        n_f = len(fn)
        if n_p == 0 or n_f == 0:
            continue

        n_p_pad = ((n_p + 31) // 32) * 32
        n_f_pad = ((n_f + 63) // 64) * 64
        n_pb32 = n_p_pad // 32
        n_mb64 = n_f_pad // 64

        pp = np.zeros((n_p_pad, 3), dtype=np.float32)
        pp[:n_p] = g.points
        wp = np.zeros((n_p_pad,), dtype=np.float32)
        wp[:n_p] = g.weights
        pts_l.append(pp)
        w_l.append(wp)

        gp = np.full(n_f_pad, m, dtype=np.int32)
        gp[:n_f] = fn
        cp = np.zeros((n_f_pad, 3), dtype=np.float32)
        cp[:n_f] = f_ctr[fn]
        ep = np.full((n_f_pad, max_prim), 1.0e6, dtype=np.float32)
        ep[:n_f] = f_exp[fn]
        cfp = np.zeros((n_f_pad, max_prim), dtype=np.float32)
        cfp[:n_f] = f_cof[fn]
        pwp = np.zeros((n_f_pad, 3), dtype=np.int32)
        pwp[:n_f] = f_pwr[fn]
        sp = np.zeros((n_f_pad,), dtype=np.float32)
        sp[:n_f] = f_scl[fn]
        gi_l.append(gp)
        ctr_l.append(cp)
        exp_l.append(ep)
        cof_l.append(cfp)
        pwr_l.append(pwp)
        scl_l.append(sp)

        # Pre-gather P_sub per group: for each 64-AO col j64, 2*n_mb64 tiles of (32, 64)
        grp_pbase = cur_ptile
        for j64 in range(n_mb64):
            for l32 in range(2 * n_mb64):
                pt_fi.append(cur_f + l32 * 32)
                pt_fj.append(cur_f + j64 * 64)
                cur_ptile += 1

        for b in range(n_pb32):
            b32_cb.append(n_ch + b * n_mb64)
            b32_fo.append(cur_f)
            b32_mc64.append(n_mb64)

        # Pair consecutive 32-pt blocks in K1 GEMM to reuse each P_sub tile across 64 pts
        for b in range(0, n_pb32, 2):
            cb0 = n_ch + b * n_mb64
            has1 = 1 if (b + 1 < n_pb32) else 0
            cb1 = (n_ch + (b + 1) * n_mb64) if has1 else cb0
            for j64 in range(n_mb64):
                k1_cb0.append(cb0)
                k1_cb1.append(cb1)
                k1_mc.append(n_mb64)
                k1_pbase.append(grp_pbase + j64 * 2 * n_mb64)
                k1_j.append(j64)
                k1_has1.append(has1)

        for po in range(0, n_p_pad, p_split):
            ns = min(p_split, n_p_pad - po) // 32
            cb0 = n_ch + (po // 32) * n_mb64
            for ti in range(n_mb64):
                for tj in range(n_mb64):
                    t_cb.append(cb0)
                    t_ns.append(ns)
                    t_nm.append(n_mb64)
                    t_ti.append(ti)
                    t_tj.append(tj)
                    t_fi.append(cur_f + ti * 64)
                    t_fj.append(cur_f + tj * 64)

        n_ch += n_pb32 * n_mb64
        cur_pt += n_p_pad
        cur_f += n_f_pad

    return OnTheFlyXCData(
        m=m,
        max_prim=max_prim,
        tot_pts_pad=cur_pt,
        n_blks32=cur_pt // 32,
        n_ch=n_ch,
        n_ptiles=cur_ptile,
        n_k1=len(k1_cb0),
        n_t64=len(t_cb),
        pts_flat=jnp.asarray(np.concatenate(pts_l, axis=0), dtype=jnp.float32),
        w_flat=jnp.asarray(np.concatenate(w_l, axis=0), dtype=jnp.float32),
        gidx_flat=jnp.asarray(np.concatenate(gi_l, axis=0), dtype=jnp.int32),
        ctr_flat=jnp.asarray(np.concatenate(ctr_l, axis=0), dtype=jnp.float32),
        exp_flat=jnp.asarray(np.concatenate(exp_l, axis=0), dtype=jnp.float32),
        cof_flat=jnp.asarray(np.concatenate(cof_l, axis=0), dtype=jnp.float32),
        pwr_flat=jnp.asarray(np.concatenate(pwr_l, axis=0), dtype=jnp.int32),
        scl_flat=jnp.asarray(np.concatenate(scl_l, axis=0), dtype=jnp.float32),
        b32_cb=jnp.asarray(b32_cb, dtype=jnp.int32),
        b32_fo=jnp.asarray(b32_fo, dtype=jnp.int32),
        b32_mc64=jnp.asarray(b32_mc64, dtype=jnp.int32),
        pt_fi=jnp.asarray(pt_fi, dtype=jnp.int32),
        pt_fj=jnp.asarray(pt_fj, dtype=jnp.int32),
        k1_cb0=jnp.asarray(k1_cb0, dtype=jnp.int32),
        k1_cb1=jnp.asarray(k1_cb1, dtype=jnp.int32),
        k1_mc=jnp.asarray(k1_mc, dtype=jnp.int32),
        k1_pbase=jnp.asarray(k1_pbase, dtype=jnp.int32),
        k1_j=jnp.asarray(k1_j, dtype=jnp.int32),
        k1_has1=jnp.asarray(k1_has1, dtype=jnp.int32),
        t_cb=jnp.asarray(t_cb, dtype=jnp.int32),
        t_ns=jnp.asarray(t_ns, dtype=jnp.int32),
        t_nm=jnp.asarray(t_nm, dtype=jnp.int32),
        t_ti=jnp.asarray(t_ti, dtype=jnp.int32),
        t_tj=jnp.asarray(t_tj, dtype=jnp.int32),
        t_fi=jnp.asarray(t_fi, dtype=jnp.int32),
        t_fj=jnp.asarray(t_fj, dtype=jnp.int32),
    )


# ---------------------------------------------------------------------------
# Zero-Spill 32x32 On-The-Fly Basis Evaluators & Precision Dot Helper
# ---------------------------------------------------------------------------

def _pallas_dot(
    a: jax.Array,
    b: jax.Array,
    *,
    trans_a: bool = False,
    dot_prec: str = "highest",
) -> jax.Array:
    if dot_prec == "bf16":
        return pltriton.dot(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), trans_a=trans_a).astype(jnp.float32)
    if dot_prec == "tf32":
        return pltriton.dot(a, b, trans_a=trans_a, precision=jax.lax.Precision.DEFAULT)
    return pltriton.dot(a, b, trans_a=trans_a, precision=jax.lax.Precision.HIGHEST)


def _eval_phi_32(
    px: jax.Array,
    py: jax.Array,
    pz: jax.Array,
    f0: jax.Array,
    ctr_r,
    exp_r,
    cof_r,
    pwr_r,
    scl_r,
    max_prim: int,
) -> jax.Array:
    """Evaluate a `(32, 32)` tile of Cartesian AO values `phi(r)` in registers."""
    f0_c, f1_c, f70_c = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(70.0)
    i0_c, i1_c = jnp.int32(0), jnp.int32(1)

    vx = px - pltriton.load(ctr_r.at[pl.dslice(f0, 32), 0])[None, :]
    vy = py - pltriton.load(ctr_r.at[pl.dslice(f0, 32), 1])[None, :]
    vz = pz - pltriton.load(ctr_r.at[pl.dslice(f0, 32), 2])[None, :]
    d2 = vx * vx + vy * vy + vz * vz

    t = jnp.zeros((32, 32), dtype=jnp.float32)
    for p in range(max_prim):
        ep = pltriton.load(exp_r.at[pl.dslice(f0, 32), p])[None, :]
        cp = pltriton.load(cof_r.at[pl.dslice(f0, 32), p])[None, :]
        expon = d2 * ep
        t = t + jnp.where(expon <= f70_c, cp * jnp.exp(-jnp.minimum(expon, f70_c)), f0_c)

    lx = pltriton.load(pwr_r.at[pl.dslice(f0, 32), 0])[None, :]
    ly = pltriton.load(pwr_r.at[pl.dslice(f0, 32), 1])[None, :]
    lz = pltriton.load(pwr_r.at[pl.dslice(f0, 32), 2])[None, :]
    eta = pltriton.load(scl_r.at[pl.dslice(f0, 32)])[None, :]

    px_p = jnp.where(lx == i0_c, f1_c, jnp.where(lx == i1_c, vx, vx * vx))
    py_p = jnp.where(ly == i0_c, f1_c, jnp.where(ly == i1_c, vy, vy * vy))
    pz_p = jnp.where(lz == i0_c, f1_c, jnp.where(lz == i1_c, vz, vz * vz))
    return (eta * t) * (px_p * py_p * pz_p)


def _eval_phi4_32(
    px: jax.Array,
    py: jax.Array,
    pz: jax.Array,
    f0: jax.Array,
    ctr_r,
    exp_r,
    cof_r,
    pwr_r,
    scl_r,
    max_prim: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate a `(32, 32)` tile of AO values and gradients `(phi, gx, gy, gz)`."""
    f0_c, f1_c, f2_c, f70_c = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(2.0), jnp.float32(70.0)
    i0_c, i1_c, i2_c = jnp.int32(0), jnp.int32(1), jnp.int32(2)

    vx = px - pltriton.load(ctr_r.at[pl.dslice(f0, 32), 0])[None, :]
    vy = py - pltriton.load(ctr_r.at[pl.dslice(f0, 32), 1])[None, :]
    vz = pz - pltriton.load(ctr_r.at[pl.dslice(f0, 32), 2])[None, :]
    d2 = vx * vx + vy * vy + vz * vz

    t = jnp.zeros((32, 32), dtype=jnp.float32)
    tg = jnp.zeros((32, 32), dtype=jnp.float32)
    for p in range(max_prim):
        ep = pltriton.load(exp_r.at[pl.dslice(f0, 32), p])[None, :]
        cp = pltriton.load(cof_r.at[pl.dslice(f0, 32), p])[None, :]
        expon = d2 * ep
        t0 = jnp.where(expon <= f70_c, cp * jnp.exp(-jnp.minimum(expon, f70_c)), f0_c)
        t = t + t0
        tg = tg + ep * t0

    lx = pltriton.load(pwr_r.at[pl.dslice(f0, 32), 0])[None, :]
    ly = pltriton.load(pwr_r.at[pl.dslice(f0, 32), 1])[None, :]
    lz = pltriton.load(pwr_r.at[pl.dslice(f0, 32), 2])[None, :]
    eta = pltriton.load(scl_r.at[pl.dslice(f0, 32)])[None, :]

    px_p = jnp.where(lx == i0_c, f1_c, jnp.where(lx == i1_c, vx, vx * vx))
    dx_p = jnp.where(lx == i1_c, f1_c, jnp.where(lx == i2_c, f2_c * vx, f0_c))
    py_p = jnp.where(ly == i0_c, f1_c, jnp.where(ly == i1_c, vy, vy * vy))
    dy_p = jnp.where(ly == i1_c, f1_c, jnp.where(ly == i2_c, f2_c * vy, f0_c))
    pz_p = jnp.where(lz == i0_c, f1_c, jnp.where(lz == i1_c, vz, vz * vz))
    dz_p = jnp.where(lz == i1_c, f1_c, jnp.where(lz == i2_c, f2_c * vz, f0_c))

    et = eta * t
    etg2 = (f2_c * eta) * tg
    phi = et * px_p * py_p * pz_p
    gx = (py_p * pz_p) * (dx_p * et - vx * px_p * etg2)
    gy = (px_p * pz_p) * (dy_p * et - vy * py_p * etg2)
    gz = (px_p * py_p) * (dz_p * et - vz * pz_p * etg2)
    return phi, gx, gy, gz


def _eval_grad_hess_32(
    px: jax.Array,
    py: jax.Array,
    pz: jax.Array,
    f0: jax.Array,
    ctr_r,
    exp_r,
    cof_r,
    pwr_r,
    scl_r,
    max_prim: int,
) -> tuple[
    jax.Array, jax.Array, jax.Array,
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
]:
    """Evaluate `(gx, gy, gz, hxx, hyy, hzz, hxy, hxz, hyz)` on a `(32, 32)` tile."""
    f0_c, f1_c, f2_c, f4_c, f70_c = (
        jnp.float32(0.0), jnp.float32(1.0), jnp.float32(2.0), jnp.float32(4.0), jnp.float32(70.0),
    )
    i0_c, i1_c, i2_c = jnp.int32(0), jnp.int32(1), jnp.int32(2)

    vx = px - pltriton.load(ctr_r.at[pl.dslice(f0, 32), 0])[None, :]
    vy = py - pltriton.load(ctr_r.at[pl.dslice(f0, 32), 1])[None, :]
    vz = pz - pltriton.load(ctr_r.at[pl.dslice(f0, 32), 2])[None, :]
    d2 = vx * vx + vy * vy + vz * vz

    t = jnp.zeros((32, 32), dtype=jnp.float32)
    tg = jnp.zeros((32, 32), dtype=jnp.float32)
    th = jnp.zeros((32, 32), dtype=jnp.float32)
    for p in range(max_prim):
        ep = pltriton.load(exp_r.at[pl.dslice(f0, 32), p])[None, :]
        cp = pltriton.load(cof_r.at[pl.dslice(f0, 32), p])[None, :]
        expon = d2 * ep
        t0 = jnp.where(expon <= f70_c, cp * jnp.exp(-jnp.minimum(expon, f70_c)), f0_c)
        t = t + t0
        tg = tg + ep * t0
        th = th + (ep * ep) * t0

    lx = pltriton.load(pwr_r.at[pl.dslice(f0, 32), 0])[None, :]
    ly = pltriton.load(pwr_r.at[pl.dslice(f0, 32), 1])[None, :]
    lz = pltriton.load(pwr_r.at[pl.dslice(f0, 32), 2])[None, :]
    eta = pltriton.load(scl_r.at[pl.dslice(f0, 32)])[None, :]

    px_p = jnp.where(lx == i0_c, f1_c, jnp.where(lx == i1_c, vx, vx * vx))
    dx_p = jnp.where(lx == i1_c, f1_c, jnp.where(lx == i2_c, f2_c * vx, f0_c))
    d2x = jnp.where(lx == i2_c, f2_c, f0_c)
    py_p = jnp.where(ly == i0_c, f1_c, jnp.where(ly == i1_c, vy, vy * vy))
    dy_p = jnp.where(ly == i1_c, f1_c, jnp.where(ly == i2_c, f2_c * vy, f0_c))
    d2y = jnp.where(ly == i2_c, f2_c, f0_c)
    pz_p = jnp.where(lz == i0_c, f1_c, jnp.where(lz == i1_c, vz, vz * vz))
    dz_p = jnp.where(lz == i1_c, f1_c, jnp.where(lz == i2_c, f2_c * vz, f0_c))
    d2z = jnp.where(lz == i2_c, f2_c, f0_c)

    et = eta * t
    etg2 = (f2_c * eta) * tg
    gx = (py_p * pz_p) * (dx_p * et - vx * px_p * etg2)
    gy = (px_p * pz_p) * (dy_p * et - vy * py_p * etg2)
    gz = (px_p * py_p) * (dz_p * et - vz * pz_p * etg2)

    hxx = eta * (py_p * pz_p) * (d2x * t - f2_c * (f2_c * vx * dx_p + px_p) * tg + f4_c * vx * vx * px_p * th)
    hyy = eta * (px_p * pz_p) * (d2y * t - f2_c * (f2_c * vy * dy_p + py_p) * tg + f4_c * vy * vy * py_p * th)
    hzz = eta * (px_p * py_p) * (d2z * t - f2_c * (f2_c * vz * dz_p + pz_p) * tg + f4_c * vz * vz * pz_p * th)
    hxy = eta * pz_p * (dx_p * dy_p * t - f2_c * (vx * px_p * dy_p + vy * dx_p * py_p) * tg + f4_c * vx * vy * px_p * py_p * th)
    hxz = eta * py_p * (dx_p * dz_p * t - f2_c * (vx * px_p * dz_p + vz * dx_p * pz_p) * tg + f4_c * vx * vz * px_p * pz_p * th)
    hyz = eta * px_p * (dy_p * dz_p * t - f2_c * (vy * py_p * dz_p + vz * dy_p * pz_p) * tg + f4_c * vy * vz * py_p * pz_p * th)
    return gx, gy, gz, hxx, hyy, hzz, hxy, hxz, hyz


# ---------------------------------------------------------------------------
# Five Compact Pallas Triton Kernels (1-Channel Transient Buffers)
# ---------------------------------------------------------------------------

def _run_eval_phi_32x64(
    max_prim: int,
    n_blks32: int,
    n_ch: int,
    pts_flat: jax.Array,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc64: jax.Array,
    ctr_flat: jax.Array,
    exp_flat: jax.Array,
    cof_flat: jax.Array,
    pwr_flat: jax.Array,
    scl_flat: jax.Array,
    *,
    out_bf16: bool = False,
) -> jax.Array:
    """Build transient 1-channel `phi (n_ch, 32, 64)` in `float32` or `bfloat16`."""
    out_dt = jnp.bfloat16 if out_bf16 else jnp.float32

    def kernel(pts_r, cb_r, fo_r, mc_r, ctr_r, exp_r, cof_r, pwr_r, scl_r, phi_o):
        i0_c, i32_c, i64_c = jnp.int32(0), jnp.int32(32), jnp.int32(64)
        bid = pl.program_id(0)
        pt0 = bid * i32_c
        cb = pltriton.load(cb_r.at[bid])
        fo = pltriton.load(fo_r.at[bid])
        mc = pltriton.load(mc_r.at[bid])
        px = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 0])[:, None]
        py = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 1])[:, None]
        pz = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 2])[:, None]

        def body(j, _):
            f0 = fo + j * i64_c
            p_lo = _eval_phi_32(px, py, pz, f0, ctr_r, exp_r, cof_r, pwr_r, scl_r, max_prim)
            p_hi = _eval_phi_32(px, py, pz, f0 + i32_c, ctr_r, exp_r, cof_r, pwr_r, scl_r, max_prim)
            if out_bf16:
                p_lo = p_lo.astype(jnp.bfloat16)
                p_hi = p_hi.astype(jnp.bfloat16)
            pltriton.store(phi_o.at[cb + j, pl.dslice(0, 32), pl.dslice(0, 32)], p_lo)
            pltriton.store(phi_o.at[cb + j, pl.dslice(0, 32), pl.dslice(32, 32)], p_hi)
            return None

        jax.lax.fori_loop(i0_c, mc, body, None)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_ch, 32, 64), out_dt),
        grid=(n_blks32,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(pts_flat, b32_cb, b32_fo, b32_mc64, ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat)


def _run_eval_phi4_bf16_32x64(data: OnTheFlyXCData) -> jax.Array:
    """Precompute compact `(4, n_ch, 32, 64)` `bfloat16` `[phi, gx, gy, gz]` cache once."""
    def kernel(pts_r, cb_r, fo_r, mc_r, ctr_r, exp_r, cof_r, pwr_r, scl_r, out_r):
        i0_c, i1_c, i2_c, i3_c, i32_c, i64_c = (
            jnp.int32(0), jnp.int32(1), jnp.int32(2), jnp.int32(3), jnp.int32(32), jnp.int32(64),
        )
        bid = pl.program_id(0)
        pt0 = bid * i32_c
        cb = pltriton.load(cb_r.at[bid])
        fo = pltriton.load(fo_r.at[bid])
        mc = pltriton.load(mc_r.at[bid])
        px = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 0])[:, None]
        py = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 1])[:, None]
        pz = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 2])[:, None]

        def body(j, _):
            f0 = fo + j * i64_c
            p0, gx0, gy0, gz0 = _eval_phi4_32(px, py, pz, f0, ctr_r, exp_r, cof_r, pwr_r, scl_r, data.max_prim)
            pltriton.store(out_r.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 32)], p0.astype(jnp.bfloat16))
            pltriton.store(out_r.at[i1_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 32)], gx0.astype(jnp.bfloat16))
            pltriton.store(out_r.at[i2_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 32)], gy0.astype(jnp.bfloat16))
            pltriton.store(out_r.at[i3_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 32)], gz0.astype(jnp.bfloat16))
            p1, gx1, gy1, gz1 = _eval_phi4_32(px, py, pz, f0 + i32_c, ctr_r, exp_r, cof_r, pwr_r, scl_r, data.max_prim)
            pltriton.store(out_r.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(32, 32)], p1.astype(jnp.bfloat16))
            pltriton.store(out_r.at[i1_c, cb + j, pl.dslice(0, 32), pl.dslice(32, 32)], gx1.astype(jnp.bfloat16))
            pltriton.store(out_r.at[i2_c, cb + j, pl.dslice(0, 32), pl.dslice(32, 32)], gy1.astype(jnp.bfloat16))
            pltriton.store(out_r.at[i3_c, cb + j, pl.dslice(0, 32), pl.dslice(32, 32)], gz1.astype(jnp.bfloat16))
            return None

        jax.lax.fori_loop(i0_c, mc, body, None)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((4, data.n_ch, 32, 64), jnp.bfloat16),
        grid=(data.n_blks32,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(
        data.pts_flat, data.b32_cb, data.b32_fo, data.b32_mc64,
        data.ctr_flat, data.exp_flat, data.cof_flat, data.pwr_flat, data.scl_flat,
    )


def _run_gather_psub_32x64(
    is_open: bool,
    n_ptiles: int,
    pt_fi: jax.Array,
    pt_fj: jax.Array,
    gidx_flat: jax.Array,
    p_pad: jax.Array,
    *,
    out_bf16: bool = False,
) -> jax.Array:
    """Gather per-group contiguous `P_sub (n_spins, n_ptiles, 32, 64)` once per call."""
    n_spins = 2 if is_open else 1
    out_dt = jnp.bfloat16 if out_bf16 else jnp.float32

    def kernel(fi_r, fj_r, gi_r, p_r, po):
        i0_c, i1_c = jnp.int32(0), jnp.int32(1)
        tid = pl.program_id(0)
        gi = pltriton.load(gi_r.at[pl.dslice(pltriton.load(fi_r.at[tid]), 32)])
        gj = pltriton.load(gi_r.at[pl.dslice(pltriton.load(fj_r.at[tid]), 64)])
        pa = pltriton.load(p_r.at[i0_c, gi[:, None], gj[None, :]])
        pltriton.store(
            po.at[i0_c, tid, pl.dslice(0, 32), pl.dslice(0, 64)],
            pa.astype(jnp.bfloat16) if out_bf16 else pa,
        )
        if is_open:
            pb = pltriton.load(p_r.at[i1_c, gi[:, None], gj[None, :]])
            pltriton.store(
                po.at[i1_c, tid, pl.dslice(0, 32), pl.dslice(0, 64)],
                pb.astype(jnp.bfloat16) if out_bf16 else pb,
            )

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, n_ptiles, 32, 64), out_dt),
        grid=(n_ptiles,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(pt_fi, pt_fj, gidx_flat, p_pad)


def _run_k1_gemm_64x64(
    is_open: bool,
    n_k1: int,
    k1_cb0: jax.Array,
    k1_cb1: jax.Array,
    k1_mc: jax.Array,
    k1_pbase: jax.Array,
    k1_j: jax.Array,
    k1_has1: jax.Array,
    psub_32x64: jax.Array,
    phi_32x64: jax.Array,
    dot_prec: str = "highest",
) -> jax.Array:
    """Coalesced `64-pt x 64-AO` contraction `G = Phi @ P_sub` (`FP32` or `BF16`)."""
    n_spins = 2 if is_open else 1
    n_ch = phi_32x64.shape[0]
    # Dual-spin fusion in BF16 keeps 4 TC accumulators register-resident; in FP32, splitting
    # spins on the grid avoids register spills while keeping adjacent tiles hot in L2.
    fuse_spins = is_open and (dot_prec != "highest")
    out_bf16 = dot_prec == "bf16"
    out_dt = jnp.bfloat16 if out_bf16 else jnp.float32

    def kernel(cb0_r, cb1_r, mc_r, pb_r, j_r, h1_r, ps_r, phi_r, g_in, g_out):
        i0_c, i1_c, i2_c = jnp.int32(0), jnp.int32(1), jnp.int32(2)
        tid = pl.program_id(0)
        cb0 = pltriton.load(cb0_r.at[tid])
        cb1 = pltriton.load(cb1_r.at[tid])
        mc = pltriton.load(mc_r.at[tid])
        pbase = pltriton.load(pb_r.at[tid])
        j64 = pltriton.load(j_r.at[tid])
        has1 = pltriton.load(h1_r.at[tid])

        if not fuse_spins:
            spin = pl.program_id(1) if is_open else i0_c

            def body_s(l_idx, accs):
                a0, a1 = accs
                pt0 = pltriton.load(ps_r.at[spin, pbase + i2_c * l_idx, pl.dslice(0, 32), pl.dslice(0, 64)])
                ph00 = pltriton.load(phi_r.at[cb0 + l_idx, pl.dslice(0, 32), pl.dslice(0, 32)])
                ph10 = pltriton.load(phi_r.at[cb1 + l_idx, pl.dslice(0, 32), pl.dslice(0, 32)])
                a0 = a0 + _pallas_dot(ph00, pt0, dot_prec=dot_prec)
                a1 = a1 + _pallas_dot(ph10, pt0, dot_prec=dot_prec)

                pt1 = pltriton.load(ps_r.at[spin, pbase + i2_c * l_idx + i1_c, pl.dslice(0, 32), pl.dslice(0, 64)])
                ph01 = pltriton.load(phi_r.at[cb0 + l_idx, pl.dslice(0, 32), pl.dslice(32, 32)])
                ph11 = pltriton.load(phi_r.at[cb1 + l_idx, pl.dslice(0, 32), pl.dslice(32, 32)])
                return (
                    a0 + _pallas_dot(ph01, pt1, dot_prec=dot_prec),
                    a1 + _pallas_dot(ph11, pt1, dot_prec=dot_prec),
                )

            z = jnp.zeros((32, 64), dtype=jnp.float32)
            a0, a1 = jax.lax.fori_loop(i0_c, mc, body_s, (z, z))
            pltriton.store(
                g_out.at[spin, cb0 + j64, pl.dslice(0, 32), pl.dslice(0, 64)],
                a0.astype(jnp.bfloat16) if out_bf16 else a0,
            )
            pltriton.store(
                g_out.at[spin, cb1 + j64, pl.dslice(0, 32), pl.dslice(0, 64)],
                a1.astype(jnp.bfloat16) if out_bf16 else a1,
                mask=has1 > i0_c,
            )
        else:
            def body_d(l_idx, accs):
                aa0, aa1, ab0, ab1 = accs
                ph00 = pltriton.load(phi_r.at[cb0 + l_idx, pl.dslice(0, 32), pl.dslice(0, 32)])
                ph10 = pltriton.load(phi_r.at[cb1 + l_idx, pl.dslice(0, 32), pl.dslice(0, 32)])
                pa0 = pltriton.load(ps_r.at[i0_c, pbase + i2_c * l_idx, pl.dslice(0, 32), pl.dslice(0, 64)])
                pb0 = pltriton.load(ps_r.at[i1_c, pbase + i2_c * l_idx, pl.dslice(0, 32), pl.dslice(0, 64)])
                aa0 = aa0 + _pallas_dot(ph00, pa0, dot_prec=dot_prec)
                aa1 = aa1 + _pallas_dot(ph10, pa0, dot_prec=dot_prec)
                ab0 = ab0 + _pallas_dot(ph00, pb0, dot_prec=dot_prec)
                ab1 = ab1 + _pallas_dot(ph10, pb0, dot_prec=dot_prec)

                ph01 = pltriton.load(phi_r.at[cb0 + l_idx, pl.dslice(0, 32), pl.dslice(32, 32)])
                ph11 = pltriton.load(phi_r.at[cb1 + l_idx, pl.dslice(0, 32), pl.dslice(32, 32)])
                pa1 = pltriton.load(ps_r.at[i0_c, pbase + i2_c * l_idx + i1_c, pl.dslice(0, 32), pl.dslice(0, 64)])
                pb1 = pltriton.load(ps_r.at[i1_c, pbase + i2_c * l_idx + i1_c, pl.dslice(0, 32), pl.dslice(0, 64)])
                return (
                    aa0 + _pallas_dot(ph01, pa1, dot_prec=dot_prec),
                    aa1 + _pallas_dot(ph11, pa1, dot_prec=dot_prec),
                    ab0 + _pallas_dot(ph01, pb1, dot_prec=dot_prec),
                    ab1 + _pallas_dot(ph11, pb1, dot_prec=dot_prec),
                )

            z = jnp.zeros((32, 64), dtype=jnp.float32)
            aa0, aa1, ab0, ab1 = jax.lax.fori_loop(i0_c, mc, body_d, (z, z, z, z))
            pltriton.store(g_out.at[i0_c, cb0 + j64, pl.dslice(0, 32), pl.dslice(0, 64)], aa0.astype(jnp.bfloat16) if out_bf16 else aa0)
            pltriton.store(g_out.at[i1_c, cb0 + j64, pl.dslice(0, 32), pl.dslice(0, 64)], ab0.astype(jnp.bfloat16) if out_bf16 else ab0)
            m1 = has1 > i0_c
            pltriton.store(g_out.at[i0_c, cb1 + j64, pl.dslice(0, 32), pl.dslice(0, 64)], aa1.astype(jnp.bfloat16) if out_bf16 else aa1, mask=m1)
            pltriton.store(g_out.at[i1_c, cb1 + j64, pl.dslice(0, 32), pl.dslice(0, 64)], ab1.astype(jnp.bfloat16) if out_bf16 else ab1, mask=m1)

    grid: tuple[int, ...] = (n_k1,) if (fuse_spins or not is_open) else (n_k1, 2)
    g_init = jnp.empty((n_spins, n_ch, 32, 64), dtype=out_dt)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, n_ch, 32, 64), out_dt),
        grid=grid,
        input_output_aliases={8: 0},
        compiler_params=pltriton.CompilerParams(num_warps=8, num_stages=3),
    )(k1_cb0, k1_cb1, k1_mc, k1_pbase, k1_j, k1_has1, psub_32x64, phi_32x64, g_init)


def _run_k1_reduce_32(
    is_open: bool,
    max_prim: int,
    tot_pts_pad: int,
    n_blks32: int,
    pts_flat: jax.Array,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc64: jax.Array,
    ctr_flat: jax.Array,
    exp_flat: jax.Array,
    cof_flat: jax.Array,
    pwr_flat: jax.Array,
    scl_flat: jax.Array,
    g_32x64: jax.Array,
) -> jax.Array:
    """Dual-spin fused `32x32` on-the-fly `(phi, grad_phi) . G -> (n_spins, 4, P)`."""
    n_spins = 2 if is_open else 1

    def kernel(pts_r, cb_r, fo_r, mc_r, ctr_r, exp_r, cof_r, pwr_r, scl_r, g_r, dp_o):
        i0_c, i1_c, i32_c, i64_c = jnp.int32(0), jnp.int32(1), jnp.int32(32), jnp.int32(64)
        bid = pl.program_id(0)
        pt0 = bid * i32_c
        cb = pltriton.load(cb_r.at[bid])
        fo = pltriton.load(fo_r.at[bid])
        mc = pltriton.load(mc_r.at[bid])
        px = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 0])[:, None]
        py = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 1])[:, None]
        pz = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 2])[:, None]

        if not is_open:
            def body_c(j, accs):
                d0, d1, d2, d3 = accs
                f0 = fo + j * i64_c
                p0, gx0, gy0, gz0 = _eval_phi4_32(px, py, pz, f0, ctr_r, exp_r, cof_r, pwr_r, scl_r, max_prim)
                g0 = pltriton.load(g_r.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 32)]).astype(jnp.float32)
                d0 = d0 + jnp.sum(p0 * g0, axis=1)
                d1 = d1 + jnp.sum(gx0 * g0, axis=1)
                d2 = d2 + jnp.sum(gy0 * g0, axis=1)
                d3 = d3 + jnp.sum(gz0 * g0, axis=1)
                p1, gx1, gy1, gz1 = _eval_phi4_32(px, py, pz, f0 + i32_c, ctr_r, exp_r, cof_r, pwr_r, scl_r, max_prim)
                g1 = pltriton.load(g_r.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(32, 32)]).astype(jnp.float32)
                return (
                    d0 + jnp.sum(p1 * g1, axis=1),
                    d1 + jnp.sum(gx1 * g1, axis=1),
                    d2 + jnp.sum(gy1 * g1, axis=1),
                    d3 + jnp.sum(gz1 * g1, axis=1),
                )

            z = jnp.zeros((32,), dtype=jnp.float32)
            d0, d1, d2, d3 = jax.lax.fori_loop(i0_c, mc, body_c, (z, z, z, z))
            pltriton.store(dp_o.at[i0_c, i0_c, pl.dslice(pt0, 32)], d0)
            pltriton.store(dp_o.at[i0_c, i1_c, pl.dslice(pt0, 32)], d1)
            pltriton.store(dp_o.at[i0_c, jnp.int32(2), pl.dslice(pt0, 32)], d2)
            pltriton.store(dp_o.at[i0_c, jnp.int32(3), pl.dslice(pt0, 32)], d3)
        else:
            def body_o(j, accs):
                da0, da1, da2, da3, db0, db1, db2, db3 = accs
                f0 = fo + j * i64_c
                p0, gx0, gy0, gz0 = _eval_phi4_32(px, py, pz, f0, ctr_r, exp_r, cof_r, pwr_r, scl_r, max_prim)
                ga0 = pltriton.load(g_r.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 32)]).astype(jnp.float32)
                gb0 = pltriton.load(g_r.at[i1_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 32)]).astype(jnp.float32)
                da0 = da0 + jnp.sum(p0 * ga0, axis=1)
                da1 = da1 + jnp.sum(gx0 * ga0, axis=1)
                da2 = da2 + jnp.sum(gy0 * ga0, axis=1)
                da3 = da3 + jnp.sum(gz0 * ga0, axis=1)
                db0 = db0 + jnp.sum(p0 * gb0, axis=1)
                db1 = db1 + jnp.sum(gx0 * gb0, axis=1)
                db2 = db2 + jnp.sum(gy0 * gb0, axis=1)
                db3 = db3 + jnp.sum(gz0 * gb0, axis=1)

                p1, gx1, gy1, gz1 = _eval_phi4_32(px, py, pz, f0 + i32_c, ctr_r, exp_r, cof_r, pwr_r, scl_r, max_prim)
                ga1 = pltriton.load(g_r.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(32, 32)]).astype(jnp.float32)
                gb1 = pltriton.load(g_r.at[i1_c, cb + j, pl.dslice(0, 32), pl.dslice(32, 32)]).astype(jnp.float32)
                return (
                    da0 + jnp.sum(p1 * ga1, axis=1),
                    da1 + jnp.sum(gx1 * ga1, axis=1),
                    da2 + jnp.sum(gy1 * ga1, axis=1),
                    da3 + jnp.sum(gz1 * ga1, axis=1),
                    db0 + jnp.sum(p1 * gb1, axis=1),
                    db1 + jnp.sum(gx1 * gb1, axis=1),
                    db2 + jnp.sum(gy1 * gb1, axis=1),
                    db3 + jnp.sum(gz1 * gb1, axis=1),
                )

            z = jnp.zeros((32,), dtype=jnp.float32)
            da0, da1, da2, da3, db0, db1, db2, db3 = jax.lax.fori_loop(
                i0_c, mc, body_o, (z, z, z, z, z, z, z, z)
            )
            pltriton.store(dp_o.at[i0_c, i0_c, pl.dslice(pt0, 32)], da0)
            pltriton.store(dp_o.at[i0_c, i1_c, pl.dslice(pt0, 32)], da1)
            pltriton.store(dp_o.at[i0_c, jnp.int32(2), pl.dslice(pt0, 32)], da2)
            pltriton.store(dp_o.at[i0_c, jnp.int32(3), pl.dslice(pt0, 32)], da3)
            pltriton.store(dp_o.at[i1_c, i0_c, pl.dslice(pt0, 32)], db0)
            pltriton.store(dp_o.at[i1_c, i1_c, pl.dslice(pt0, 32)], db1)
            pltriton.store(dp_o.at[i1_c, jnp.int32(2), pl.dslice(pt0, 32)], db2)
            pltriton.store(dp_o.at[i1_c, jnp.int32(3), pl.dslice(pt0, 32)], db3)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, 4, tot_pts_pad), jnp.float32),
        grid=(n_blks32,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(pts_flat, b32_cb, b32_fo, b32_mc64, ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat, g_32x64)


def _run_k1_reduce_cached_phi4_32(
    is_open: bool,
    tot_pts_pad: int,
    n_blks32: int,
    b32_cb: jax.Array,
    b32_mc64: jax.Array,
    phi4_bf16: jax.Array,
    g_32x64: jax.Array,
) -> jax.Array:
    """Dual-spin `(phi, grad_phi) . G -> (n_spins, 4, P)` reading cached `bfloat16` `phi4`."""
    n_spins = 2 if is_open else 1

    def kernel(cb_r, mc_r, p4_r, g_r, dp_o):
        i0_c, i1_c, i2_c, i3_c, i32_c = jnp.int32(0), jnp.int32(1), jnp.int32(2), jnp.int32(3), jnp.int32(32)
        bid = pl.program_id(0)
        pt0 = bid * i32_c
        cb = pltriton.load(cb_r.at[bid])
        mc = pltriton.load(mc_r.at[bid])
        if not is_open:
            def body_c(j, accs):
                d0, d1, d2, d3 = accs
                g = pltriton.load(g_r.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
                p = pltriton.load(p4_r.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
                gx = pltriton.load(p4_r.at[i1_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
                gy = pltriton.load(p4_r.at[i2_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
                gz = pltriton.load(p4_r.at[i3_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
                return (
                    d0 + jnp.sum(p * g, axis=1),
                    d1 + jnp.sum(gx * g, axis=1),
                    d2 + jnp.sum(gy * g, axis=1),
                    d3 + jnp.sum(gz * g, axis=1),
                )

            z = jnp.zeros((32,), dtype=jnp.float32)
            d0, d1, d2, d3 = jax.lax.fori_loop(i0_c, mc, body_c, (z, z, z, z))
            pltriton.store(dp_o.at[i0_c, i0_c, pl.dslice(pt0, 32)], d0)
            pltriton.store(dp_o.at[i0_c, i1_c, pl.dslice(pt0, 32)], d1)
            pltriton.store(dp_o.at[i0_c, i2_c, pl.dslice(pt0, 32)], d2)
            pltriton.store(dp_o.at[i0_c, i3_c, pl.dslice(pt0, 32)], d3)
        else:
            def body_o(j, accs):
                da0, da1, da2, da3, db0, db1, db2, db3 = accs
                ga = pltriton.load(g_r.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
                gb = pltriton.load(g_r.at[i1_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
                p = pltriton.load(p4_r.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
                gx = pltriton.load(p4_r.at[i1_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
                gy = pltriton.load(p4_r.at[i2_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
                gz = pltriton.load(p4_r.at[i3_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
                return (
                    da0 + jnp.sum(p * ga, axis=1),
                    da1 + jnp.sum(gx * ga, axis=1),
                    da2 + jnp.sum(gy * ga, axis=1),
                    da3 + jnp.sum(gz * ga, axis=1),
                    db0 + jnp.sum(p * gb, axis=1),
                    db1 + jnp.sum(gx * gb, axis=1),
                    db2 + jnp.sum(gy * gb, axis=1),
                    db3 + jnp.sum(gz * gb, axis=1),
                )

            z = jnp.zeros((32,), dtype=jnp.float32)
            da0, da1, da2, da3, db0, db1, db2, db3 = jax.lax.fori_loop(i0_c, mc, body_o, (z, z, z, z, z, z, z, z))
            pltriton.store(dp_o.at[i0_c, i0_c, pl.dslice(pt0, 32)], da0)
            pltriton.store(dp_o.at[i0_c, i1_c, pl.dslice(pt0, 32)], da1)
            pltriton.store(dp_o.at[i0_c, i2_c, pl.dslice(pt0, 32)], da2)
            pltriton.store(dp_o.at[i0_c, i3_c, pl.dslice(pt0, 32)], da3)
            pltriton.store(dp_o.at[i1_c, i0_c, pl.dslice(pt0, 32)], db0)
            pltriton.store(dp_o.at[i1_c, i1_c, pl.dslice(pt0, 32)], db1)
            pltriton.store(dp_o.at[i1_c, i2_c, pl.dslice(pt0, 32)], db2)
            pltriton.store(dp_o.at[i1_c, i3_c, pl.dslice(pt0, 32)], db3)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, 4, tot_pts_pad), jnp.float32),
        grid=(n_blks32,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(b32_cb, b32_mc64, phi4_bf16, g_32x64)


def _run_eval_psi_cached_phi4_32x64(
    is_open: bool,
    n_blks32: int,
    n_ch: int,
    b32_cb: jax.Array,
    b32_mc64: jax.Array,
    phi4_bf16: jax.Array,
    f4_sp: jax.Array,
) -> jax.Array:
    """Dual-spin `Psi = f0*phi + f_g . grad_phi` in `bfloat16` from cached `phi4_bf16`."""
    n_spins = 2 if is_open else 1

    def kernel(cb_r, mc_r, p4_r, f4_r, psi_o):
        i0_c, i1_c, i2_c, i3_c, i32_c = jnp.int32(0), jnp.int32(1), jnp.int32(2), jnp.int32(3), jnp.int32(32)
        bid = pl.program_id(0)
        pt0 = bid * i32_c
        cb = pltriton.load(cb_r.at[bid])
        mc = pltriton.load(mc_r.at[bid])
        f0a = pltriton.load(f4_r.at[i0_c, i0_c, pl.dslice(pt0, 32)])[:, None]
        fxa = pltriton.load(f4_r.at[i0_c, i1_c, pl.dslice(pt0, 32)])[:, None]
        fya = pltriton.load(f4_r.at[i0_c, i2_c, pl.dslice(pt0, 32)])[:, None]
        fza = pltriton.load(f4_r.at[i0_c, i3_c, pl.dslice(pt0, 32)])[:, None]
        if is_open:
            f0b = pltriton.load(f4_r.at[i1_c, i0_c, pl.dslice(pt0, 32)])[:, None]
            fxb = pltriton.load(f4_r.at[i1_c, i1_c, pl.dslice(pt0, 32)])[:, None]
            fyb = pltriton.load(f4_r.at[i1_c, i2_c, pl.dslice(pt0, 32)])[:, None]
            fzb = pltriton.load(f4_r.at[i1_c, i3_c, pl.dslice(pt0, 32)])[:, None]

        def body(j, _):
            p = pltriton.load(p4_r.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
            gx = pltriton.load(p4_r.at[i1_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
            gy = pltriton.load(p4_r.at[i2_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
            gz = pltriton.load(p4_r.at[i3_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)]).astype(jnp.float32)
            pa = (f0a * p + fxa * gx + fya * gy + fza * gz).astype(jnp.bfloat16)
            pltriton.store(psi_o.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)], pa)
            if is_open:
                pb = (f0b * p + fxb * gx + fyb * gy + fzb * gz).astype(jnp.bfloat16)
                pltriton.store(psi_o.at[i1_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 64)], pb)
            return None

        jax.lax.fori_loop(i0_c, mc, body, None)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, n_ch, 32, 64), jnp.bfloat16),
        grid=(n_blks32,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(b32_cb, b32_mc64, phi4_bf16, f4_sp)


def _run_eval_psi_32x64(
    is_open: bool,
    max_prim: int,
    n_blks32: int,
    n_ch: int,
    pts_flat: jax.Array,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc64: jax.Array,
    ctr_flat: jax.Array,
    exp_flat: jax.Array,
    cof_flat: jax.Array,
    pwr_flat: jax.Array,
    scl_flat: jax.Array,
    f4_sp: jax.Array,
    *,
    out_bf16: bool = False,
) -> jax.Array:
    """Dual-spin fused on-the-fly `Psi = f0*phi + fx*gx + fy*gy + fz*gz` (`(n_spins, n_ch, 32, 64)`)."""
    n_spins = 2 if is_open else 1
    out_dt = jnp.bfloat16 if out_bf16 else jnp.float32

    def kernel(pts_r, cb_r, fo_r, mc_r, ctr_r, exp_r, cof_r, pwr_r, scl_r, f4_r, psi_o):
        i0_c, i1_c, i32_c, i64_c = jnp.int32(0), jnp.int32(1), jnp.int32(32), jnp.int32(64)
        bid = pl.program_id(0)
        pt0 = bid * i32_c
        cb = pltriton.load(cb_r.at[bid])
        fo = pltriton.load(fo_r.at[bid])
        mc = pltriton.load(mc_r.at[bid])
        px = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 0])[:, None]
        py = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 1])[:, None]
        pz = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 2])[:, None]

        f0a = pltriton.load(f4_r.at[i0_c, i0_c, pl.dslice(pt0, 32)])[:, None]
        fxa = pltriton.load(f4_r.at[i0_c, i1_c, pl.dslice(pt0, 32)])[:, None]
        fya = pltriton.load(f4_r.at[i0_c, jnp.int32(2), pl.dslice(pt0, 32)])[:, None]
        fza = pltriton.load(f4_r.at[i0_c, jnp.int32(3), pl.dslice(pt0, 32)])[:, None]
        if is_open:
            f0b = pltriton.load(f4_r.at[i1_c, i0_c, pl.dslice(pt0, 32)])[:, None]
            fxb = pltriton.load(f4_r.at[i1_c, i1_c, pl.dslice(pt0, 32)])[:, None]
            fyb = pltriton.load(f4_r.at[i1_c, jnp.int32(2), pl.dslice(pt0, 32)])[:, None]
            fzb = pltriton.load(f4_r.at[i1_c, jnp.int32(3), pl.dslice(pt0, 32)])[:, None]

        def body(j, _):
            f0 = fo + j * i64_c
            p0, gx0, gy0, gz0 = _eval_phi4_32(px, py, pz, f0, ctr_r, exp_r, cof_r, pwr_r, scl_r, max_prim)
            pa0 = f0a * p0 + fxa * gx0 + fya * gy0 + fza * gz0
            pltriton.store(psi_o.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 32)], pa0.astype(jnp.bfloat16) if out_bf16 else pa0)
            if is_open:
                pb0 = f0b * p0 + fxb * gx0 + fyb * gy0 + fzb * gz0
                pltriton.store(psi_o.at[i1_c, cb + j, pl.dslice(0, 32), pl.dslice(0, 32)], pb0.astype(jnp.bfloat16) if out_bf16 else pb0)
            p1, gx1, gy1, gz1 = _eval_phi4_32(px, py, pz, f0 + i32_c, ctr_r, exp_r, cof_r, pwr_r, scl_r, max_prim)
            pa1 = f0a * p1 + fxa * gx1 + fya * gy1 + fza * gz1
            pltriton.store(psi_o.at[i0_c, cb + j, pl.dslice(0, 32), pl.dslice(32, 32)], pa1.astype(jnp.bfloat16) if out_bf16 else pa1)
            if is_open:
                pb1 = f0b * p1 + fxb * gx1 + fyb * gy1 + fzb * gz1
                pltriton.store(psi_o.at[i1_c, cb + j, pl.dslice(0, 32), pl.dslice(32, 32)], pb1.astype(jnp.bfloat16) if out_bf16 else pb1)
            return None

        jax.lax.fori_loop(i0_c, mc, body, None)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, n_ch, 32, 64), out_dt),
        grid=(n_blks32,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(pts_flat, b32_cb, b32_fo, b32_mc64, ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat, f4_sp)


def _run_k2_fock_64x64x32(
    is_open: bool,
    m: int,
    n_t64: int,
    phi_32x64: jax.Array,
    psi_32x64: jax.Array,
    gidx_flat: jax.Array,
    t_cb: jax.Array,
    t_ns: jax.Array,
    t_nm: jax.Array,
    t_ti: jax.Array,
    t_tj: jax.Array,
    t_fi: jax.Array,
    t_fj: jax.Array,
    dot_prec: str = "highest",
) -> jax.Array:
    """Dual-spin fused `64x64x32` Fock contraction `W = Phi^T @ Psi`, then `V = W + W^T`."""
    n_spins = 2 if is_open else 1
    num_warps = 8 if (is_open and dot_prec == "highest") else 4

    def kernel(phi_r, psi_r, gi_r, cb_r, ns_r, nm_r, ti_r, tj_r, fi_r, fj_r, v_in, v_out):
        i0_c, i1_c, m_c = jnp.int32(0), jnp.int32(1), jnp.int32(m)
        tid = pl.program_id(0)
        cb0 = pltriton.load(cb_r.at[tid])
        ns = pltriton.load(ns_r.at[tid])
        nm = pltriton.load(nm_r.at[tid])
        ti = pltriton.load(ti_r.at[tid])
        tj = pltriton.load(tj_r.at[tid])
        gi = pltriton.load(gi_r.at[pl.dslice(pltriton.load(fi_r.at[tid]), 64)])
        gj = pltriton.load(gi_r.at[pl.dslice(pltriton.load(fj_r.at[tid]), 64)])

        if not is_open:
            def bp_c(s, acc):
                base = cb0 + s * nm
                pi = pltriton.load(phi_r.at[base + ti, pl.dslice(0, 32), pl.dslice(0, 64)])
                psj = pltriton.load(psi_r.at[i0_c, base + tj, pl.dslice(0, 32), pl.dslice(0, 64)])
                return acc + _pallas_dot(pi, psj, trans_a=True, dot_prec=dot_prec)

            acc = jax.lax.fori_loop(i0_c, ns, bp_c, jnp.zeros((64, 64), dtype=jnp.float32))
            valid = (gi[:, None] < m_c) & (gj[None, :] < m_c)
            pltriton.atomic_add(v_out, (i0_c, gi[:, None], gj[None, :]), acc.astype(jnp.float64), mask=valid)
        else:
            def bp_o(s, accs):
                aa, ab = accs
                base = cb0 + s * nm
                pi = pltriton.load(phi_r.at[base + ti, pl.dslice(0, 32), pl.dslice(0, 64)])
                psja = pltriton.load(psi_r.at[i0_c, base + tj, pl.dslice(0, 32), pl.dslice(0, 64)])
                psjb = pltriton.load(psi_r.at[i1_c, base + tj, pl.dslice(0, 32), pl.dslice(0, 64)])
                return (
                    aa + _pallas_dot(pi, psja, trans_a=True, dot_prec=dot_prec),
                    ab + _pallas_dot(pi, psjb, trans_a=True, dot_prec=dot_prec),
                )

            z = jnp.zeros((64, 64), dtype=jnp.float32)
            aa, ab = jax.lax.fori_loop(i0_c, ns, bp_o, (z, z))
            valid = (gi[:, None] < m_c) & (gj[None, :] < m_c)
            pltriton.atomic_add(v_out, (i0_c, gi[:, None], gj[None, :]), aa.astype(jnp.float64), mask=valid)
            pltriton.atomic_add(v_out, (i1_c, gi[:, None], gj[None, :]), ab.astype(jnp.float64), mask=valid)

    v_zero = jnp.zeros((n_spins, m + 1, m + 1), dtype=jnp.float64)
    w_ext = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, m + 1, m + 1), jnp.float64),
        grid=(n_t64,),
        input_output_aliases={10: 0},
        compiler_params=pltriton.CompilerParams(num_warps=num_warps, num_stages=3),
    )(phi_32x64, psi_32x64, gidx_flat, t_cb, t_ns, t_nm, t_ti, t_tj, t_fi, t_fj, v_zero)
    w = w_ext[:, :m, :m]
    return w + jnp.swapaxes(w, -1, -2)


def _run_forces_reduce_32(
    is_open: bool,
    m: int,
    max_prim: int,
    n_blks32: int,
    pts_flat: jax.Array,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc64: jax.Array,
    gidx_flat: jax.Array,
    ctr_flat: jax.Array,
    exp_flat: jax.Array,
    cof_flat: jax.Array,
    pwr_flat: jax.Array,
    scl_flat: jax.Array,
    f4_sp: jax.Array,
    v0_32x64: jax.Array,
    vd_32x64: jax.Array,
) -> jax.Array:
    """Accumulate exact fixed-grid IBP-GGA XC gradients into `(m, 3)` FP64 with on-the-fly Hessians."""
    n_spins = 2 if is_open else 1

    def kernel(
        pts_r, cb_r, fo_r, mc_r, gi_r, ctr_r, exp_r, cof_r, pwr_r, scl_r,
        f4_r, v0_r, vd_r, fm_in, fm_out,
    ):
        i0_c, i1_c, i2_c, i32_c, i64_c = (
            jnp.int32(0), jnp.int32(1), jnp.int32(2), jnp.int32(32), jnp.int32(64),
        )
        m_c = jnp.int32(m)
        spin = pl.program_id(0)
        bid = pl.program_id(1)
        pt0 = bid * i32_c
        cb = pltriton.load(cb_r.at[bid])
        fo = pltriton.load(fo_r.at[bid])
        mc = pltriton.load(mc_r.at[bid])

        px = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 0])[:, None]
        py = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 1])[:, None]
        pz = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 2])[:, None]

        fr = pltriton.load(f4_r.at[spin, i0_c, pl.dslice(pt0, 32)])[:, None]
        fx64 = pltriton.load(f4_r.at[spin, i1_c, pl.dslice(pt0, 32)])[:, None].astype(jnp.float64)
        fy64 = pltriton.load(f4_r.at[spin, i2_c, pl.dslice(pt0, 32)])[:, None].astype(jnp.float64)
        fz64 = pltriton.load(f4_r.at[spin, jnp.int32(3), pl.dslice(pt0, 32)])[:, None].astype(jnp.float64)

        def _accum_subtile(f_sub: jax.Array, v0_sub: jax.Array, vd_sub: jax.Array) -> None:
            gj = pltriton.load(gi_r.at[pl.dslice(f_sub, 32)])
            gx, gy, gz, hxx, hyy, hzz, hxy, hxz, hyz = _eval_grad_hess_32(
                px, py, pz, f_sub, ctr_r, exp_r, cof_r, pwr_r, scl_r, max_prim,
            )
            cg = (-2.0) * (fr * v0_sub + vd_sub).astype(jnp.float64)
            v0_m2 = (-2.0) * v0_sub.astype(jnp.float64)
            tx = cg * gx.astype(jnp.float64) + v0_m2 * (
                fx64 * hxx.astype(jnp.float64) + fy64 * hxy.astype(jnp.float64) + fz64 * hxz.astype(jnp.float64)
            )
            ty = cg * gy.astype(jnp.float64) + v0_m2 * (
                fx64 * hxy.astype(jnp.float64) + fy64 * hyy.astype(jnp.float64) + fz64 * hyz.astype(jnp.float64)
            )
            tz = cg * gz.astype(jnp.float64) + v0_m2 * (
                fx64 * hxz.astype(jnp.float64) + fy64 * hyz.astype(jnp.float64) + fz64 * hzz.astype(jnp.float64)
            )
            valid = gj < m_c
            pltriton.atomic_add(fm_out, (gj, i0_c), jnp.sum(tx, axis=0), mask=valid)
            pltriton.atomic_add(fm_out, (gj, i1_c), jnp.sum(ty, axis=0), mask=valid)
            pltriton.atomic_add(fm_out, (gj, i2_c), jnp.sum(tz, axis=0), mask=valid)

        def body(j, _):
            f0 = fo + j * i64_c
            v0_lo = pltriton.load(v0_r.at[spin, cb + j, pl.dslice(0, 32), pl.dslice(0, 32)])
            vd_lo = pltriton.load(vd_r.at[spin, cb + j, pl.dslice(0, 32), pl.dslice(0, 32)])
            _accum_subtile(f0, v0_lo, vd_lo)
            v0_hi = pltriton.load(v0_r.at[spin, cb + j, pl.dslice(0, 32), pl.dslice(32, 32)])
            vd_hi = pltriton.load(vd_r.at[spin, cb + j, pl.dslice(0, 32), pl.dslice(32, 32)])
            _accum_subtile(f0 + i32_c, v0_hi, vd_hi)
            return None

        jax.lax.fori_loop(i0_c, mc, body, None)

    fm_zero = jnp.zeros((m + 1, 3), dtype=jnp.float64)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m + 1, 3), jnp.float64),
        grid=(n_spins, n_blks32),
        input_output_aliases={13: 0},
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(
        pts_flat, b32_cb, b32_fo, b32_mc64, gidx_flat,
        ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat,
        f4_sp, v0_32x64, vd_32x64, fm_zero,
    )[:m]


# ---------------------------------------------------------------------------
# Internal Jitted Pipelines & Clean Public API
# ---------------------------------------------------------------------------

def _pad_density(m: int, rho_a: jax.Array, rho_b: jax.Array | None) -> jax.Array:
    if rho_b is None:
        return jnp.zeros((1, m + 1, m + 1), dtype=jnp.float32).at[0, :m, :m].set(rho_a.astype(jnp.float32))
    out = jnp.zeros((2, m + 1, m + 1), dtype=jnp.float32)
    out = out.at[0, :m, :m].set(rho_a.astype(jnp.float32))
    return out.at[1, :m, :m].set(rho_b.astype(jnp.float32))


def _eval_k1_dp(
    data: OnTheFlyXCData,
    is_open: bool,
    p_pad: jax.Array,
    dot_prec: str,
    *,
    phi4_bf16: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute transient `phi (n_ch, 32, 64)` and density/gradient moments `dp (n_spins, 4, P)`."""
    use_bf16_buf = dot_prec == "bf16"
    if use_bf16_buf and (phi4_bf16 is not None):
        phi = phi4_bf16[0]
    else:
        phi = _run_eval_phi_32x64(
            data.max_prim, data.n_blks32, data.n_ch,
            data.pts_flat, data.b32_cb, data.b32_fo, data.b32_mc64,
            data.ctr_flat, data.exp_flat, data.cof_flat, data.pwr_flat, data.scl_flat,
            out_bf16=use_bf16_buf,
        )
    psub = _run_gather_psub_32x64(
        is_open, data.n_ptiles, data.pt_fi, data.pt_fj, data.gidx_flat, p_pad, out_bf16=use_bf16_buf,
    )
    g_mat = _run_k1_gemm_64x64(
        is_open, data.n_k1,
        data.k1_cb0, data.k1_cb1, data.k1_mc, data.k1_pbase, data.k1_j, data.k1_has1,
        psub, phi, dot_prec=dot_prec,
    )
    if use_bf16_buf and (phi4_bf16 is not None):
        dp = _run_k1_reduce_cached_phi4_32(
            is_open, data.tot_pts_pad, data.n_blks32, data.b32_cb, data.b32_mc64, phi4_bf16, g_mat,
        )
    else:
        dp = _run_k1_reduce_32(
            is_open, data.max_prim, data.tot_pts_pad, data.n_blks32,
            data.pts_flat, data.b32_cb, data.b32_fo, data.b32_mc64,
            data.ctr_flat, data.exp_flat, data.cof_flat, data.pwr_flat, data.scl_flat,
            g_mat,
        )
    return phi, dp


def _eval_k2_vxc(
    data: OnTheFlyXCData,
    is_open: bool,
    phi: jax.Array,
    f4_sp: jax.Array,
    dot_prec: str,
    *,
    phi4_bf16: jax.Array | None = None,
) -> jax.Array:
    """Build transient `psi` and assemble symmetric `V_xc (n_spins, M, M)`."""
    use_bf16_buf = dot_prec == "bf16"
    if use_bf16_buf and (phi4_bf16 is not None):
        psi = _run_eval_psi_cached_phi4_32x64(
            is_open, data.n_blks32, data.n_ch, data.b32_cb, data.b32_mc64, phi4_bf16, f4_sp,
        )
    else:
        psi = _run_eval_psi_32x64(
            is_open, data.max_prim, data.n_blks32, data.n_ch,
            data.pts_flat, data.b32_cb, data.b32_fo, data.b32_mc64,
            data.ctr_flat, data.exp_flat, data.cof_flat, data.pwr_flat, data.scl_flat,
            f4_sp, out_bf16=use_bf16_buf,
        )
    return _run_k2_fock_64x64x32(
        is_open, data.m, data.n_t64, phi, psi, data.gidx_flat,
        data.t_cb, data.t_ns, data.t_nm, data.t_ti, data.t_tj, data.t_fi, data.t_fj,
        dot_prec=dot_prec,
    )


def _ibp_f4_closed(
    ibp_fn: _IBPClosedFn,
    w_flat: jax.Array,
    dp: jax.Array,
    need_energy: bool,
) -> tuple[jax.Array, jax.Array]:
    e_dens, v_rho, fg_vec = ibp_fn(dp[0, 0], 2.0 * dp[0, 1:4])
    e_tot = (
        jnp.sum(w_flat.astype(jnp.float64) * e_dens.astype(jnp.float64))
        if need_energy
        else jnp.asarray(0.0, dtype=jnp.float64)
    )
    f0 = (0.5 * w_flat * v_rho).astype(jnp.float32)
    fg = (w_flat[None, :] * fg_vec).astype(jnp.float32)
    return e_tot, jnp.concatenate([f0[None, :], fg], axis=0)[None, :, :]


def _ibp_f4_open(
    ibp_fn: _IBPOpenFn,
    w_flat: jax.Array,
    dp: jax.Array,
    need_energy: bool,
) -> tuple[jax.Array, jax.Array]:
    e_dens, va, vb, fga_vec, fgb_vec = ibp_fn(
        dp[0, 0], 2.0 * dp[0, 1:4], dp[1, 0], 2.0 * dp[1, 1:4],
    )
    e_tot = (
        jnp.sum(w_flat.astype(jnp.float64) * e_dens.astype(jnp.float64))
        if need_energy
        else jnp.asarray(0.0, dtype=jnp.float64)
    )
    f4_a = jnp.concatenate(
        [(0.5 * w_flat * va).astype(jnp.float32)[None, :], (w_flat[None, :] * fga_vec).astype(jnp.float32)],
        axis=0,
    )
    f4_b = jnp.concatenate(
        [(0.5 * w_flat * vb).astype(jnp.float32)[None, :], (w_flat[None, :] * fgb_vec).astype(jnp.float32)],
        axis=0,
    )
    return e_tot, jnp.stack([f4_a, f4_b], axis=0)


@partial(jax.jit, static_argnames=("ibp_fn", "need_fock", "need_energy", "dot_prec", "m", "max_prim", "tot_pts_pad", "n_blks32", "n_ch", "n_ptiles", "n_k1", "n_t64"))
def _eval_closed_jit(
    ibp_fn: _IBPClosedFn,
    need_fock: bool,
    need_energy: bool,
    dot_prec: str,
    m: int, max_prim: int, tot_pts_pad: int, n_blks32: int, n_ch: int, n_ptiles: int, n_k1: int, n_t64: int,
    pts_flat: jax.Array, w_flat: jax.Array, gidx_flat: jax.Array,
    ctr_flat: jax.Array, exp_flat: jax.Array, cof_flat: jax.Array, pwr_flat: jax.Array, scl_flat: jax.Array,
    b32_cb: jax.Array, b32_fo: jax.Array, b32_mc64: jax.Array,
    pt_fi: jax.Array, pt_fj: jax.Array,
    k1_cb0: jax.Array, k1_cb1: jax.Array, k1_mc: jax.Array, k1_pbase: jax.Array, k1_j: jax.Array, k1_has1: jax.Array,
    t_cb: jax.Array, t_ns: jax.Array, t_nm: jax.Array, t_ti: jax.Array, t_tj: jax.Array, t_fi: jax.Array, t_fj: jax.Array,
    rho_a: jax.Array,
) -> tuple[jax.Array, jax.Array | None]:
    if (not need_fock) and (not need_energy):
        return jnp.asarray(0.0, dtype=jnp.float64), None
    data = OnTheFlyXCData(
        m, max_prim, tot_pts_pad, n_blks32, n_ch, n_ptiles, n_k1, n_t64,
        pts_flat, w_flat, gidx_flat, ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat,
        b32_cb, b32_fo, b32_mc64, pt_fi, pt_fj,
        k1_cb0, k1_cb1, k1_mc, k1_pbase, k1_j, k1_has1,
        t_cb, t_ns, t_nm, t_ti, t_tj, t_fi, t_fj,
    )
    phi, dp = _eval_k1_dp(data, False, _pad_density(m, rho_a, None), dot_prec)
    e_tot, f4_sp = _ibp_f4_closed(ibp_fn, w_flat, dp, need_energy)
    if not need_fock:
        return e_tot, None
    return e_tot, _eval_k2_vxc(data, False, phi, f4_sp, dot_prec)[0]


@partial(jax.jit, static_argnames=("ibp_fn", "need_fock", "need_energy", "dot_prec", "m", "max_prim", "tot_pts_pad", "n_blks32", "n_ch", "n_ptiles", "n_k1", "n_t64"))
def _eval_open_jit(
    ibp_fn: _IBPOpenFn,
    need_fock: bool,
    need_energy: bool,
    dot_prec: str,
    m: int, max_prim: int, tot_pts_pad: int, n_blks32: int, n_ch: int, n_ptiles: int, n_k1: int, n_t64: int,
    pts_flat: jax.Array, w_flat: jax.Array, gidx_flat: jax.Array,
    ctr_flat: jax.Array, exp_flat: jax.Array, cof_flat: jax.Array, pwr_flat: jax.Array, scl_flat: jax.Array,
    b32_cb: jax.Array, b32_fo: jax.Array, b32_mc64: jax.Array,
    pt_fi: jax.Array, pt_fj: jax.Array,
    k1_cb0: jax.Array, k1_cb1: jax.Array, k1_mc: jax.Array, k1_pbase: jax.Array, k1_j: jax.Array, k1_has1: jax.Array,
    t_cb: jax.Array, t_ns: jax.Array, t_nm: jax.Array, t_ti: jax.Array, t_tj: jax.Array, t_fi: jax.Array, t_fj: jax.Array,
    rho_a: jax.Array,
    rho_b: jax.Array,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    if (not need_fock) and (not need_energy):
        return jnp.asarray(0.0, dtype=jnp.float64), None, None
    data = OnTheFlyXCData(
        m, max_prim, tot_pts_pad, n_blks32, n_ch, n_ptiles, n_k1, n_t64,
        pts_flat, w_flat, gidx_flat, ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat,
        b32_cb, b32_fo, b32_mc64, pt_fi, pt_fj,
        k1_cb0, k1_cb1, k1_mc, k1_pbase, k1_j, k1_has1,
        t_cb, t_ns, t_nm, t_ti, t_tj, t_fi, t_fj,
    )
    phi, dp = _eval_k1_dp(data, True, _pad_density(m, rho_a, rho_b), dot_prec)
    e_tot, f4_sp = _ibp_f4_open(ibp_fn, w_flat, dp, need_energy)
    if not need_fock:
        return e_tot, None, None
    v_ab = _eval_k2_vxc(data, True, phi, f4_sp, dot_prec)
    return e_tot, v_ab[0], v_ab[1]


def _unpack_arrays(data: OnTheFlyXCData) -> tuple[jax.Array, ...]:
    return (
        data.pts_flat, data.w_flat, data.gidx_flat,
        data.ctr_flat, data.exp_flat, data.cof_flat, data.pwr_flat, data.scl_flat,
        data.b32_cb, data.b32_fo, data.b32_mc64,
        data.pt_fi, data.pt_fj,
        data.k1_cb0, data.k1_cb1, data.k1_mc, data.k1_pbase, data.k1_j, data.k1_has1,
        data.t_cb, data.t_ns, data.t_nm, data.t_ti, data.t_tj, data.t_fi, data.t_fj,
    )


def _unpack_dims(data: OnTheFlyXCData) -> tuple[int, int, int, int, int, int, int, int]:
    return (
        data.m, data.max_prim, data.tot_pts_pad, data.n_blks32,
        data.n_ch, data.n_ptiles, data.n_k1, data.n_t64,
    )


def evaluate_onthefly_xc_closed(
    data: OnTheFlyXCData,
    ibp_fn: _IBPClosedFn,
    rho_ao: jax.Array | np.ndarray,
    *,
    need_fock: bool = True,
    need_energy: bool = True,
    dot_prec: str = "highest",
) -> tuple[jax.Array, jax.Array | None]:
    """Evaluate closed-shell IBP-GGA XC energy and Fock matrix with `0 MB` persistent `phi4`."""
    return _eval_closed_jit(
        ibp_fn, need_fock, need_energy, dot_prec,
        *_unpack_dims(data),
        *_unpack_arrays(data),
        jnp.asarray(rho_ao),
    )


def evaluate_onthefly_xc_open(
    data: OnTheFlyXCData,
    ibp_fn: _IBPOpenFn,
    rho_a: jax.Array | np.ndarray,
    rho_b: jax.Array | np.ndarray,
    *,
    need_fock: bool = True,
    need_energy: bool = True,
    dot_prec: str = "highest",
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Evaluate open-shell IBP-GGA XC energy and `(V_xc_a, V_xc_b)` with `0 MB` persistent `phi4`."""
    return _eval_open_jit(
        ibp_fn, need_fock, need_energy, dot_prec,
        *_unpack_dims(data),
        *_unpack_arrays(data),
        jnp.asarray(rho_a),
        jnp.asarray(rho_b),
    )


def _maybe_cache_phi4_bf16(data: OnTheFlyXCData, cache_phi4_max_mb: float) -> jax.Array | None:
    """Cache compact `(4, n_ch, 32, 64)` `bfloat16` basis values when within VRAM budget."""
    phi4_bytes = data.n_ch * 32 * 64 * 4 * 2
    if cache_phi4_max_mb > 0.0 and phi4_bytes <= int(cache_phi4_max_mb * 1.0e6):
        return _run_eval_phi4_bf16_32x64(data)
    return None


def prepare_residual_xc_closed(
    data: OnTheFlyXCData,
    ibp_fn: _IBPClosedFn,
    p0_a: jax.Array,
    *,
    cache_phi4_max_mb: float = 192.0,
) -> ResidualXCState:
    """Precompute exact-FP32 `(dp0, f4_0, exc0_grid)` at `p0_a` for residual/dual-grid XC."""
    p0_64 = jnp.asarray(p0_a, dtype=jnp.float64)
    _, dp0 = _eval_k1_dp(data, False, _pad_density(data.m, p0_64, None), "highest")
    e0, f4_0 = _ibp_f4_closed(ibp_fn, data.w_flat, dp0, True)
    phi4_bf16 = _maybe_cache_phi4_bf16(data, cache_phi4_max_mb)
    return ResidualXCState(p0_a=p0_64, p0_b=None, dp0=dp0, f4_0=f4_0, exc0_grid=e0, phi4_bf16=phi4_bf16)


def prepare_residual_xc_open(
    data: OnTheFlyXCData,
    ibp_fn: _IBPOpenFn,
    p0_a: jax.Array,
    p0_b: jax.Array,
    *,
    cache_phi4_max_mb: float = 192.0,
) -> ResidualXCState:
    """Precompute exact-FP32 `(dp0, f4_0, exc0_grid)` at `(p0_a, p0_b)` for residual/dual-grid XC."""
    pa_64 = jnp.asarray(p0_a, dtype=jnp.float64)
    pb_64 = jnp.asarray(p0_b, dtype=jnp.float64)
    _, dp0 = _eval_k1_dp(data, True, _pad_density(data.m, pa_64, pb_64), "highest")
    e0, f4_0 = _ibp_f4_open(ibp_fn, data.w_flat, dp0, True)
    phi4_bf16 = _maybe_cache_phi4_bf16(data, cache_phi4_max_mb)
    return ResidualXCState(p0_a=pa_64, p0_b=pb_64, dp0=dp0, f4_0=f4_0, exc0_grid=e0, phi4_bf16=phi4_bf16)


def evaluate_onthefly_xc_residual_closed(
    data: OnTheFlyXCData,
    ibp_fn: _IBPClosedFn,
    resid: ResidualXCState,
    rho_a: jax.Array,
    *,
    vxc0_a: jax.Array,
    exc0: jax.Array,
    need_energy: bool = False,
    dot_prec: str = "bf16",
) -> tuple[jax.Array, jax.Array]:
    """Evaluate `V_xc(P) = vxc0 + dV_xc(P - P_0)` using residual Tensor Cores on `data`.

    Safe to call directly inside `jax.lax.scan` / `jax.jit` (no nested JIT barriers).
    """
    dp_a = rho_a - resid.p0_a
    s_p = jnp.maximum(jnp.max(jnp.abs(dp_a)), jnp.float64(1.0e-30))
    phi, ddp_s = _eval_k1_dp(
        data, False, _pad_density(data.m, dp_a / s_p, None), dot_prec, phi4_bf16=resid.phi4_bf16,
    )
    ddp = ddp_s * s_p.astype(jnp.float32)
    e_cur, f4_cur = _ibp_f4_closed(ibp_fn, data.w_flat, resid.dp0 + ddp, need_energy)
    df4 = f4_cur - resid.f4_0
    s_f = jnp.maximum(jnp.max(jnp.abs(df4)), jnp.float32(1.0e-30))
    dv = _eval_k2_vxc(data, False, phi, df4 / s_f, dot_prec, phi4_bf16=resid.phi4_bf16)[0] * s_f.astype(jnp.float64)
    e_out = (exc0 + (e_cur - resid.exc0_grid)) if need_energy else jnp.asarray(0.0, dtype=jnp.float64)
    return e_out, vxc0_a + dv


def evaluate_onthefly_xc_residual_open(
    data: OnTheFlyXCData,
    ibp_fn: _IBPOpenFn,
    resid: ResidualXCState,
    rho_a: jax.Array,
    rho_b: jax.Array,
    *,
    vxc0_a: jax.Array,
    vxc0_b: jax.Array,
    exc0: jax.Array,
    need_energy: bool = False,
    dot_prec: str = "bf16",
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate open-shell `V_xc(P) = vxc0 + dV_xc(P - P_0)` using residual Tensor Cores."""
    assert resid.p0_b is not None
    dp_a = rho_a - resid.p0_a
    dp_b = rho_b - resid.p0_b
    s_p = jnp.maximum(jnp.maximum(jnp.max(jnp.abs(dp_a)), jnp.max(jnp.abs(dp_b))), jnp.float64(1.0e-30))
    phi, ddp_s = _eval_k1_dp(
        data, True, _pad_density(data.m, dp_a / s_p, dp_b / s_p), dot_prec, phi4_bf16=resid.phi4_bf16,
    )
    ddp = ddp_s * s_p.astype(jnp.float32)
    e_cur, f4_cur = _ibp_f4_open(ibp_fn, data.w_flat, resid.dp0 + ddp, need_energy)
    df4 = f4_cur - resid.f4_0
    s_f = jnp.maximum(jnp.max(jnp.abs(df4)), jnp.float32(1.0e-30))
    dv = _eval_k2_vxc(data, True, phi, df4 / s_f, dot_prec, phi4_bf16=resid.phi4_bf16) * s_f.astype(jnp.float64)
    e_out = (exc0 + (e_cur - resid.exc0_grid)) if need_energy else jnp.asarray(0.0, dtype=jnp.float64)
    return e_out, vxc0_a + dv[0], vxc0_b + dv[1]


@partial(jax.jit, static_argnames=("ibp_fn", "dot_prec", "m", "max_prim", "tot_pts_pad", "n_blks32", "n_ch", "n_ptiles", "n_k1", "n_t64"))
def _eval_closed_with_resid_jit(
    ibp_fn: _IBPClosedFn,
    dot_prec: str,
    m: int, max_prim: int, tot_pts_pad: int, n_blks32: int, n_ch: int, n_ptiles: int, n_k1: int, n_t64: int,
    pts_flat: jax.Array, w_flat: jax.Array, gidx_flat: jax.Array,
    ctr_flat: jax.Array, exp_flat: jax.Array, cof_flat: jax.Array, pwr_flat: jax.Array, scl_flat: jax.Array,
    b32_cb: jax.Array, b32_fo: jax.Array, b32_mc64: jax.Array,
    pt_fi: jax.Array, pt_fj: jax.Array,
    k1_cb0: jax.Array, k1_cb1: jax.Array, k1_mc: jax.Array, k1_pbase: jax.Array, k1_j: jax.Array, k1_has1: jax.Array,
    t_cb: jax.Array, t_ns: jax.Array, t_nm: jax.Array, t_ti: jax.Array, t_tj: jax.Array, t_fi: jax.Array, t_fj: jax.Array,
    rho_a: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    data = OnTheFlyXCData(
        m, max_prim, tot_pts_pad, n_blks32, n_ch, n_ptiles, n_k1, n_t64,
        pts_flat, w_flat, gidx_flat, ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat,
        b32_cb, b32_fo, b32_mc64, pt_fi, pt_fj,
        k1_cb0, k1_cb1, k1_mc, k1_pbase, k1_j, k1_has1,
        t_cb, t_ns, t_nm, t_ti, t_tj, t_fi, t_fj,
    )
    phi, dp = _eval_k1_dp(data, False, _pad_density(m, rho_a, None), dot_prec)
    e_tot, f4_sp = _ibp_f4_closed(ibp_fn, w_flat, dp, True)
    v_a = _eval_k2_vxc(data, False, phi, f4_sp, dot_prec)[0]
    return e_tot, v_a, dp, f4_sp


@partial(jax.jit, static_argnames=("ibp_fn", "dot_prec", "m", "max_prim", "tot_pts_pad", "n_blks32", "n_ch", "n_ptiles", "n_k1", "n_t64"))
def _eval_open_with_resid_jit(
    ibp_fn: _IBPOpenFn,
    dot_prec: str,
    m: int, max_prim: int, tot_pts_pad: int, n_blks32: int, n_ch: int, n_ptiles: int, n_k1: int, n_t64: int,
    pts_flat: jax.Array, w_flat: jax.Array, gidx_flat: jax.Array,
    ctr_flat: jax.Array, exp_flat: jax.Array, cof_flat: jax.Array, pwr_flat: jax.Array, scl_flat: jax.Array,
    b32_cb: jax.Array, b32_fo: jax.Array, b32_mc64: jax.Array,
    pt_fi: jax.Array, pt_fj: jax.Array,
    k1_cb0: jax.Array, k1_cb1: jax.Array, k1_mc: jax.Array, k1_pbase: jax.Array, k1_j: jax.Array, k1_has1: jax.Array,
    t_cb: jax.Array, t_ns: jax.Array, t_nm: jax.Array, t_ti: jax.Array, t_tj: jax.Array, t_fi: jax.Array, t_fj: jax.Array,
    rho_a: jax.Array,
    rho_b: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    data = OnTheFlyXCData(
        m, max_prim, tot_pts_pad, n_blks32, n_ch, n_ptiles, n_k1, n_t64,
        pts_flat, w_flat, gidx_flat, ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat,
        b32_cb, b32_fo, b32_mc64, pt_fi, pt_fj,
        k1_cb0, k1_cb1, k1_mc, k1_pbase, k1_j, k1_has1,
        t_cb, t_ns, t_nm, t_ti, t_tj, t_fi, t_fj,
    )
    phi, dp = _eval_k1_dp(data, True, _pad_density(m, rho_a, rho_b), dot_prec)
    e_tot, f4_sp = _ibp_f4_open(ibp_fn, w_flat, dp, True)
    v_ab = _eval_k2_vxc(data, True, phi, f4_sp, dot_prec)
    return e_tot, v_ab[0], v_ab[1], dp, f4_sp


@partial(jax.jit, static_argnames=("ibp_fn", "need_energy", "dot_prec", "m", "max_prim", "tot_pts_pad", "n_blks32", "n_ch", "n_ptiles", "n_k1", "n_t64"))
def _eval_resid_closed_jit(
    ibp_fn: _IBPClosedFn,
    need_energy: bool,
    dot_prec: str,
    m: int, max_prim: int, tot_pts_pad: int, n_blks32: int, n_ch: int, n_ptiles: int, n_k1: int, n_t64: int,
    pts_flat: jax.Array, w_flat: jax.Array, gidx_flat: jax.Array,
    ctr_flat: jax.Array, exp_flat: jax.Array, cof_flat: jax.Array, pwr_flat: jax.Array, scl_flat: jax.Array,
    b32_cb: jax.Array, b32_fo: jax.Array, b32_mc64: jax.Array,
    pt_fi: jax.Array, pt_fj: jax.Array,
    k1_cb0: jax.Array, k1_cb1: jax.Array, k1_mc: jax.Array, k1_pbase: jax.Array, k1_j: jax.Array, k1_has1: jax.Array,
    t_cb: jax.Array, t_ns: jax.Array, t_nm: jax.Array, t_ti: jax.Array, t_tj: jax.Array, t_fi: jax.Array, t_fj: jax.Array,
    p0_a: jax.Array, dp0: jax.Array, f4_0: jax.Array, exc0_grid: jax.Array, phi4_bf16: jax.Array | None,
    rho_a: jax.Array, vxc0_a: jax.Array, exc0: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    data = OnTheFlyXCData(
        m, max_prim, tot_pts_pad, n_blks32, n_ch, n_ptiles, n_k1, n_t64,
        pts_flat, w_flat, gidx_flat, ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat,
        b32_cb, b32_fo, b32_mc64, pt_fi, pt_fj,
        k1_cb0, k1_cb1, k1_mc, k1_pbase, k1_j, k1_has1,
        t_cb, t_ns, t_nm, t_ti, t_tj, t_fi, t_fj,
    )
    resid = ResidualXCState(p0_a=p0_a, p0_b=None, dp0=dp0, f4_0=f4_0, exc0_grid=exc0_grid, phi4_bf16=phi4_bf16)
    return evaluate_onthefly_xc_residual_closed(
        data, ibp_fn, resid, rho_a, vxc0_a=vxc0_a, exc0=exc0, need_energy=need_energy, dot_prec=dot_prec,
    )


@partial(jax.jit, static_argnames=("ibp_fn", "need_energy", "dot_prec", "m", "max_prim", "tot_pts_pad", "n_blks32", "n_ch", "n_ptiles", "n_k1", "n_t64"))
def _eval_resid_open_jit(
    ibp_fn: _IBPOpenFn,
    need_energy: bool,
    dot_prec: str,
    m: int, max_prim: int, tot_pts_pad: int, n_blks32: int, n_ch: int, n_ptiles: int, n_k1: int, n_t64: int,
    pts_flat: jax.Array, w_flat: jax.Array, gidx_flat: jax.Array,
    ctr_flat: jax.Array, exp_flat: jax.Array, cof_flat: jax.Array, pwr_flat: jax.Array, scl_flat: jax.Array,
    b32_cb: jax.Array, b32_fo: jax.Array, b32_mc64: jax.Array,
    pt_fi: jax.Array, pt_fj: jax.Array,
    k1_cb0: jax.Array, k1_cb1: jax.Array, k1_mc: jax.Array, k1_pbase: jax.Array, k1_j: jax.Array, k1_has1: jax.Array,
    t_cb: jax.Array, t_ns: jax.Array, t_nm: jax.Array, t_ti: jax.Array, t_tj: jax.Array, t_fi: jax.Array, t_fj: jax.Array,
    p0_a: jax.Array, p0_b: jax.Array, dp0: jax.Array, f4_0: jax.Array, exc0_grid: jax.Array, phi4_bf16: jax.Array | None,
    rho_a: jax.Array, rho_b: jax.Array, vxc0_a: jax.Array, vxc0_b: jax.Array, exc0: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    data = OnTheFlyXCData(
        m, max_prim, tot_pts_pad, n_blks32, n_ch, n_ptiles, n_k1, n_t64,
        pts_flat, w_flat, gidx_flat, ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat,
        b32_cb, b32_fo, b32_mc64, pt_fi, pt_fj,
        k1_cb0, k1_cb1, k1_mc, k1_pbase, k1_j, k1_has1,
        t_cb, t_ns, t_nm, t_ti, t_tj, t_fi, t_fj,
    )
    resid = ResidualXCState(p0_a=p0_a, p0_b=p0_b, dp0=dp0, f4_0=f4_0, exc0_grid=exc0_grid, phi4_bf16=phi4_bf16)
    return evaluate_onthefly_xc_residual_open(
        data, ibp_fn, resid, rho_a, rho_b,
        vxc0_a=vxc0_a, vxc0_b=vxc0_b, exc0=exc0, need_energy=need_energy, dot_prec=dot_prec,
    )


def evaluate_onthefly_xc_closed_with_residual(
    data: OnTheFlyXCData,
    ibp_fn: _IBPClosedFn,
    rho_a: jax.Array,
    *,
    dot_prec: str = "highest",
) -> tuple[jax.Array, jax.Array, ResidualXCState]:
    """Evaluate closed-shell XC in one pass and capture its exact `ResidualXCState` anchor at zero extra cost."""
    p0_64 = jnp.asarray(rho_a, dtype=jnp.float64)
    e_tot, v_a, dp0, f4_0 = _eval_closed_with_resid_jit(
        ibp_fn, dot_prec, *_unpack_dims(data), *_unpack_arrays(data), p0_64,
    )
    resid = ResidualXCState(p0_a=p0_64, p0_b=None, dp0=dp0, f4_0=f4_0, exc0_grid=e_tot, phi4_bf16=None)
    return e_tot, v_a, resid


def evaluate_onthefly_xc_open_with_residual(
    data: OnTheFlyXCData,
    ibp_fn: _IBPOpenFn,
    rho_a: jax.Array,
    rho_b: jax.Array,
    *,
    dot_prec: str = "highest",
) -> tuple[jax.Array, jax.Array, jax.Array, ResidualXCState]:
    """Evaluate open-shell XC in one pass and capture its exact `ResidualXCState` anchor at zero extra cost."""
    pa_64 = jnp.asarray(rho_a, dtype=jnp.float64)
    pb_64 = jnp.asarray(rho_b, dtype=jnp.float64)
    e_tot, v_a, v_b, dp0, f4_0 = _eval_open_with_resid_jit(
        ibp_fn, dot_prec, *_unpack_dims(data), *_unpack_arrays(data), pa_64, pb_64,
    )
    resid = ResidualXCState(p0_a=pa_64, p0_b=pb_64, dp0=dp0, f4_0=f4_0, exc0_grid=e_tot, phi4_bf16=None)
    return e_tot, v_a, v_b, resid


def evaluate_onthefly_xc_residual_closed_jit(
    data: OnTheFlyXCData,
    ibp_fn: _IBPClosedFn,
    resid: ResidualXCState,
    rho_a: jax.Array,
    *,
    vxc0_a: jax.Array,
    exc0: jax.Array,
    need_energy: bool = True,
    dot_prec: str = "bf16",
) -> tuple[jax.Array, jax.Array]:
    """Single-dispatch JIT wrapper around :func:`evaluate_onthefly_xc_residual_closed` for SCF loops."""
    return _eval_resid_closed_jit(
        ibp_fn, need_energy, dot_prec, *_unpack_dims(data), *_unpack_arrays(data),
        resid.p0_a, resid.dp0, resid.f4_0, resid.exc0_grid, resid.phi4_bf16,
        jnp.asarray(rho_a, dtype=jnp.float64), vxc0_a, exc0,
    )


def evaluate_onthefly_xc_residual_open_jit(
    data: OnTheFlyXCData,
    ibp_fn: _IBPOpenFn,
    resid: ResidualXCState,
    rho_a: jax.Array,
    rho_b: jax.Array,
    *,
    vxc0_a: jax.Array,
    vxc0_b: jax.Array,
    exc0: jax.Array,
    need_energy: bool = True,
    dot_prec: str = "bf16",
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single-dispatch JIT wrapper around :func:`evaluate_onthefly_xc_residual_open` for SCF loops."""
    assert resid.p0_b is not None
    return _eval_resid_open_jit(
        ibp_fn, need_energy, dot_prec, *_unpack_dims(data), *_unpack_arrays(data),
        resid.p0_a, resid.p0_b, resid.dp0, resid.f4_0, resid.exc0_grid, resid.phi4_bf16,
        jnp.asarray(rho_a, dtype=jnp.float64), jnp.asarray(rho_b, dtype=jnp.float64),
        vxc0_a, vxc0_b, exc0,
    )


@partial(jax.jit, static_argnames=("ibp_closed_fn", "ibp_open_fn", "is_open", "m", "max_prim", "tot_pts_pad", "n_blks32", "n_ch", "n_ptiles", "n_k1", "n_t64"))
def _eval_forces_jit(
    ibp_closed_fn: _IBPClosedFn | None,
    ibp_open_fn: _IBPOpenFn | None,
    is_open: bool,
    m: int, max_prim: int, tot_pts_pad: int, n_blks32: int, n_ch: int, n_ptiles: int, n_k1: int, n_t64: int,
    pts_flat: jax.Array, w_flat: jax.Array, gidx_flat: jax.Array,
    ctr_flat: jax.Array, exp_flat: jax.Array, cof_flat: jax.Array, pwr_flat: jax.Array, scl_flat: jax.Array,
    b32_cb: jax.Array, b32_fo: jax.Array, b32_mc64: jax.Array,
    pt_fi: jax.Array, pt_fj: jax.Array,
    k1_cb0: jax.Array, k1_cb1: jax.Array, k1_mc: jax.Array, k1_pbase: jax.Array, k1_j: jax.Array, k1_has1: jax.Array,
    t_cb: jax.Array, t_ns: jax.Array, t_nm: jax.Array, t_ti: jax.Array, t_tj: jax.Array, t_fi: jax.Array, t_fj: jax.Array,
    rho_a: jax.Array,
    rho_b: jax.Array | None,
) -> jax.Array:
    del n_t64, t_cb, t_ns, t_nm, t_ti, t_tj, t_fi, t_fj
    p_pad = _pad_density(m, rho_a, rho_b)
    phi = _run_eval_phi_32x64(
        max_prim, n_blks32, n_ch, pts_flat, b32_cb, b32_fo, b32_mc64,
        ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat,
    )
    psub = _run_gather_psub_32x64(is_open, n_ptiles, pt_fi, pt_fj, gidx_flat, p_pad)
    v0 = _run_k1_gemm_64x64(is_open, n_k1, k1_cb0, k1_cb1, k1_mc, k1_pbase, k1_j, k1_has1, psub, phi, "highest")
    dp = _run_k1_reduce_32(
        is_open, max_prim, tot_pts_pad, n_blks32, pts_flat, b32_cb, b32_fo, b32_mc64,
        ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat, v0,
    )
    if not is_open:
        assert ibp_closed_fn is not None
        _, v_rho, fg_vec = ibp_closed_fn(dp[0, 0], 2.0 * dp[0, 1:4])
        f4_sp = jnp.concatenate(
            [(w_flat * v_rho).astype(jnp.float32)[None, :], (w_flat[None, :] * fg_vec).astype(jnp.float32)],
            axis=0,
        )[None, :, :]
        f4_grad = f4_sp.at[0, 0].set(jnp.float32(0.0))
        fg_phi = _run_eval_psi_32x64(
            False, max_prim, n_blks32, n_ch, pts_flat, b32_cb, b32_fo, b32_mc64,
            ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat, f4_grad,
        )
        vd = _run_k1_gemm_64x64(False, n_k1, k1_cb0, k1_cb1, k1_mc, k1_pbase, k1_j, k1_has1, psub, fg_phi[0], "highest")
    else:
        assert ibp_open_fn is not None
        _, va, vb, fga_vec, fgb_vec = ibp_open_fn(dp[0, 0], 2.0 * dp[0, 1:4], dp[1, 0], 2.0 * dp[1, 1:4])
        f4_a = jnp.concatenate([(w_flat * va).astype(jnp.float32)[None, :], (w_flat[None, :] * fga_vec).astype(jnp.float32)], axis=0)
        f4_b = jnp.concatenate([(w_flat * vb).astype(jnp.float32)[None, :], (w_flat[None, :] * fgb_vec).astype(jnp.float32)], axis=0)
        f4_sp = jnp.stack([f4_a, f4_b], axis=0)
        f4_grad = f4_sp.at[:, 0].set(jnp.float32(0.0))
        fg_phi = _run_eval_psi_32x64(
            True, max_prim, n_blks32, n_ch, pts_flat, b32_cb, b32_fo, b32_mc64,
            ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat, f4_grad,
        )
        # Contract spin-specific (f_g_s . grad_phi) @ P_s cleanly via single-spin K1 GEMM
        vd_a = _run_k1_gemm_64x64(False, n_k1, k1_cb0, k1_cb1, k1_mc, k1_pbase, k1_j, k1_has1, psub[0:1], fg_phi[0], "highest")
        vd_b = _run_k1_gemm_64x64(False, n_k1, k1_cb0, k1_cb1, k1_mc, k1_pbase, k1_j, k1_has1, psub[1:2], fg_phi[1], "highest")
        vd = jnp.concatenate([vd_a, vd_b], axis=0)

    return _run_forces_reduce_32(
        is_open, m, max_prim, n_blks32, pts_flat, b32_cb, b32_fo, b32_mc64, gidx_flat,
        ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat, f4_sp, v0, vd,
    )


def evaluate_onthefly_xc_forces(
    data: OnTheFlyXCData,
    rho_a: jax.Array,
    rho_b: jax.Array | None = None,
    *,
    ibp_closed_fn: _IBPClosedFn | None = None,
    ibp_open_fn: _IBPOpenFn | None = None,
) -> jax.Array:
    """Evaluate exact fixed-grid per-AO XC gradients `(M, 3)` FP64 with on-the-fly Hessians."""
    return _eval_forces_jit(
        ibp_closed_fn,
        ibp_open_fn,
        rho_b is not None,
        *_unpack_dims(data),
        *_unpack_arrays(data),
        jnp.asarray(rho_a),
        jnp.asarray(rho_b) if rho_b is not None else None,
    )
