"""Pallas Triton block-sparse GPU XC engine for Tier-2 DFT grids (`g2g/`).

Eliminates Tier-2's sequential `jax.lax.scan` sparse+core split by packing every
non-empty `GridGroup` into uniform `(64, 64)` / `(32, 32)` tiles backed by five
FP32-exact (`Precision.HIGHEST`, zero TF32) Pallas Triton kernels:
  1. `_precompute_basis_pallas`: single-launch `(phi4_32, phi_64, h_64)` builder.
  2. `_run_k1a_mo` (`128x64x32`): MO `(psi, gx, gy, gz)` contraction + 10 moments.
  3. `_run_k1b_mo` (`64x64x32`): MO second-derivative Hessian contraction.
  4. `_run_k1_ao` (`128x32x32`): direct AO density moments (for small-basis groups).
  5. `_run_k2_fock` (`64x64x32`): lower-triangular symmetric Fock accumulation + scatter.
  6. `_run_k_forces` (`32x32x32`): fixed-grid mode-2 XC nuclear gradient scatter.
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
    "MAX_PALLAS_BASIS_BYTES",
    "MAX_PALLAS_IBP_BYTES",
    "PALLAS_FOCK_P_SPLIT",
    "PallasSparseXCData",
    "build_pallas_sparse_data",
    "can_use_pallas_sparse",
    "evaluate_pallas_xc_closed",
    "evaluate_pallas_xc_forces",
    "evaluate_pallas_xc_open",
]


MAX_PALLAS_BASIS_BYTES: int = 5 * 1024 * 1024 * 1024  # 5 GiB Tier-2 Pallas cache cap
MAX_PALLAS_IBP_BYTES: int = int(3.75 * 1024 * 1024 * 1024)  # 3.75 GiB Hessian-free IBP-GGA cap (safe 2x-build headroom on 12 GB GPU)
PALLAS_FOCK_P_SPLIT: int = 2048


_XCPointwiseFn = Callable[..., tuple[jax.Array, ...]]
_PBEClosedFn = Callable[[jax.Array, jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]
_PBEOpenFn = Callable[
    [jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
]
_IBPClosedFn = Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]
_IBPOpenFn = Callable[
    [jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
]


@dataclass
class PallasSparseXCData:
    """Device-resident flat block-sparse arrays for the Pallas Triton XC engine."""

    m: int
    tot_pts_pad: int
    n_blks32: int
    n_blks64: int
    n_ch32: int
    n_ch64: int
    n_t64: int
    mean_m_eff: float

    w_flat: jax.Array       # (tot_pts_pad,) float32
    gidx_flat: jax.Array    # (tot_f_pad,) int32 (sentinel m on padded columns)

    b32_cb: jax.Array       # (n_blks32,) int32
    b32_fo: jax.Array       # (n_blks32,) int32
    b32_mc: jax.Array       # (n_blks32,) int32
    b32_cb64: jax.Array     # (n_blks32,) int32
    b32_hp: jax.Array       # (n_blks32,) int32

    b64_cb: jax.Array       # (n_blks64,) int32
    b64_fo: jax.Array       # (n_blks64,) int32
    b64_mc: jax.Array       # (n_blks64,) int32

    c32_bid: jax.Array      # (n_ch32,) int32
    c32_cb: jax.Array       # (n_ch32,) int32
    c32_fo: jax.Array       # (n_ch32,) int32
    c32_mc: jax.Array       # (n_ch32,) int32
    c32_j: jax.Array        # (n_ch32,) int32

    t64_cb: jax.Array       # (n_t64,) int32
    t64_ns: jax.Array       # (n_t64,) int32
    t64_nm: jax.Array       # (n_t64,) int32
    t64_ti: jax.Array       # (n_t64,) int32
    t64_tj: jax.Array       # (n_t64,) int32
    t64_p0: jax.Array       # (n_t64,) int32
    t64_fi: jax.Array       # (n_t64,) int32
    t64_fj: jax.Array       # (n_t64,) int32

    phi4_32: jax.Array      # (n_ch32, 128, 32) float32
    phi_64: jax.Array | None             # (n_ch64, 64, 64) float32 (None in Hessian-free IBP mode)
    h_64: tuple[jax.Array, ...] | None   # 6 arrays of (n_ch64, 64, 64) float32 (None in IBP mode)

    # Hessian-free IBP-GGA fields (`2.75x` smaller VRAM, zero `_run_k1b_mo` Hessian pass!)
    ibp_mode: bool = False
    n_t32: int = 0
    t32_cb: jax.Array | None = None
    t32_ns: jax.Array | None = None
    t32_nm: jax.Array | None = None
    t32_ti: jax.Array | None = None
    t32_tj: jax.Array | None = None
    t32_p0: jax.Array | None = None
    t32_fi: jax.Array | None = None
    t32_fj: jax.Array | None = None
    # Lightweight basis metadata for exact on-the-fly Hessian evaluation during IBP forces
    max_prim: int = 0
    pts_flat: jax.Array | None = None
    ctr_flat: jax.Array | None = None
    exp_flat: jax.Array | None = None
    cof_flat: jax.Array | None = None
    pwr_flat: jax.Array | None = None
    scl_flat: jax.Array | None = None

    def sync_tensors(self) -> tuple[jax.Array, ...]:
        if self.ibp_mode or self.phi_64 is None or self.h_64 is None:
            return (self.phi4_32,)
        return (self.phi4_32, self.phi_64, self.h_64[0])


def can_use_pallas_sparse(
    groups: list[GridGroup],
    use_float32: bool,
    *,
    allow_ibp: bool = True,
) -> bool:
    """Return True when the GPU backend and VRAM budget support Pallas block-sparse XC."""
    if (not use_float32) or (jax.default_backend() != "gpu"):
        return False
    n_ch64 = 0
    for g in groups:
        n_p = len(g.points)
        n_f = len(g.func_indices)
        if n_p > 0 and n_f > 0:
            n_ch64 += ((n_p + 63) // 64) * ((n_f + 63) // 64)
    if n_ch64 == 0:
        return False
    est_11 = n_ch64 * 11 * 64 * 64 * 4
    if est_11 <= MAX_PALLAS_BASIS_BYTES:
        return True
    if allow_ibp:
        est_4 = n_ch64 * 4 * 64 * 64 * 4
        return est_4 <= MAX_PALLAS_IBP_BYTES
    return False


@partial(jax.jit, static_argnames=("max_prim", "n_blks32", "n_ch32"))
def _precompute_basis_pallas_ibp(
    max_prim: int,
    n_blks32: int,
    n_ch32: int,
    pts_flat: jax.Array,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc: jax.Array,
    ctr_flat: jax.Array,
    exp_flat: jax.Array,
    cof_flat: jax.Array,
    pwr_flat: jax.Array,
    scl_flat: jax.Array,
) -> jax.Array:
    """Compute ONLY `phi4_32 (n_ch32, 128, 32)` for Hessian-free IBP-GGA (`2.75x` less VRAM!)."""

    def kernel(pts_r, cb_r, fo_r, mc_r, ctr_r, exp_r, cof_r, pwr_r, scl_r, phi4_o):
        f0_c = jnp.float32(0.0)
        f1_c = jnp.float32(1.0)
        f2_c = jnp.float32(2.0)
        f70_c = jnp.float32(70.0)
        i0_c = jnp.int32(0)
        i1_c = jnp.int32(1)
        i2_c = jnp.int32(2)
        i32_c = jnp.int32(32)

        bid = pl.program_id(0)
        pt0 = bid * i32_c
        cb32 = pltriton.load(cb_r.at[bid])
        fo = pltriton.load(fo_r.at[bid])
        mc = pltriton.load(mc_r.at[bid])

        px = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 0])[:, None]
        py = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 1])[:, None]
        pz = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 2])[:, None]

        def body(j32, _):
            cid32 = cb32 + j32
            f0 = fo + j32 * i32_c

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

            pltriton.store(phi4_o.at[cid32, pl.dslice(0, 32), pl.dslice(0, 32)], phi)
            pltriton.store(phi4_o.at[cid32, pl.dslice(32, 32), pl.dslice(0, 32)], gx)
            pltriton.store(phi4_o.at[cid32, pl.dslice(64, 32), pl.dslice(0, 32)], gy)
            pltriton.store(phi4_o.at[cid32, pl.dslice(96, 32), pl.dslice(0, 32)], gz)
            return None

        jax.lax.fori_loop(i0_c, mc, body, None)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_ch32, 128, 32), jnp.float32),
        grid=(n_blks32,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(pts_flat, b32_cb, b32_fo, b32_mc, ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat)


@partial(jax.jit, static_argnames=("max_prim", "n_blks32", "n_ch32", "n_ch64"))
def _precompute_basis_pallas(
    max_prim: int,
    n_blks32: int,
    n_ch32: int,
    n_ch64: int,
    pts_flat: jax.Array,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc: jax.Array,
    b32_cb64: jax.Array,
    b32_hp: jax.Array,
    ctr_flat: jax.Array,
    exp_flat: jax.Array,
    cof_flat: jax.Array,
    pwr_flat: jax.Array,
    scl_flat: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute `(phi4_32, phi_64, hxx, hyy, hzz, hxy, hxz, hyz)` in one Pallas launch."""

    def kernel(
        pts_r, cb_r, fo_r, mc_r, cb64_r, hp_r,
        ctr_r, exp_r, cof_r, pwr_r, scl_r,
        phi4_o, phi64_o, h0_o, h1_o, h2_o, h3_o, h4_o, h5_o,
    ):
        f0_c = jnp.float32(0.0)
        f1_c = jnp.float32(1.0)
        f2_c = jnp.float32(2.0)
        f4_c = jnp.float32(4.0)
        f70_c = jnp.float32(70.0)
        i0_c = jnp.int32(0)
        i1_c = jnp.int32(1)
        i2_c = jnp.int32(2)
        i32_c = jnp.int32(32)

        bid = pl.program_id(0)
        pt0 = bid * i32_c
        cb32 = pltriton.load(cb_r.at[bid])
        fo = pltriton.load(fo_r.at[bid])
        mc = pltriton.load(mc_r.at[bid])
        cb64 = pltriton.load(cb64_r.at[bid])
        hp = pltriton.load(hp_r.at[bid])
        r0 = hp * i32_c

        px = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 0])[:, None]
        py = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 1])[:, None]
        pz = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 2])[:, None]

        def body(j32, _):
            cid32 = cb32 + j32
            f0 = fo + j32 * i32_c
            cid64 = cb64 + jax.lax.shift_right_logical(j32, i1_c)
            c0 = (j32 & i1_c) * i32_c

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
            phi = et * px_p * py_p * pz_p
            gx = (py_p * pz_p) * (dx_p * et - vx * px_p * etg2)
            gy = (px_p * pz_p) * (dy_p * et - vy * py_p * etg2)
            gz = (px_p * py_p) * (dz_p * et - vz * pz_p * etg2)

            pltriton.store(phi4_o.at[cid32, pl.dslice(0, 32), pl.dslice(0, 32)], phi)
            pltriton.store(phi4_o.at[cid32, pl.dslice(32, 32), pl.dslice(0, 32)], gx)
            pltriton.store(phi4_o.at[cid32, pl.dslice(64, 32), pl.dslice(0, 32)], gy)
            pltriton.store(phi4_o.at[cid32, pl.dslice(96, 32), pl.dslice(0, 32)], gz)

            vx2 = vx * vx
            vy2 = vy * vy
            vz2 = vz * vz
            pltriton.store(phi64_o.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)], phi)
            pltriton.store(
                h0_o.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)],
                eta * (py_p * pz_p) * (d2x * t - f2_c * (f2_c * vx * dx_p + px_p) * tg + f4_c * vx2 * px_p * th),
            )
            pltriton.store(
                h1_o.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)],
                eta * (px_p * pz_p) * (d2y * t - f2_c * (f2_c * vy * dy_p + py_p) * tg + f4_c * vy2 * py_p * th),
            )
            pltriton.store(
                h2_o.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)],
                eta * (px_p * py_p) * (d2z * t - f2_c * (f2_c * vz * dz_p + pz_p) * tg + f4_c * vz2 * pz_p * th),
            )
            pltriton.store(
                h3_o.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)],
                eta * pz_p * (dx_p * dy_p * t - f2_c * (vx * px_p * dy_p + vy * dx_p * py_p) * tg + f4_c * vx * vy * px_p * py_p * th),
            )
            pltriton.store(
                h4_o.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)],
                eta * py_p * (dx_p * dz_p * t - f2_c * (vx * px_p * dz_p + vz * dx_p * pz_p) * tg + f4_c * vx * vz * px_p * pz_p * th),
            )
            pltriton.store(
                h5_o.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)],
                eta * px_p * (dy_p * dz_p * t - f2_c * (vy * py_p * dz_p + vz * dy_p * pz_p) * tg + f4_c * vy * vz * py_p * pz_p * th),
            )
            return None

        jax.lax.fori_loop(i0_c, mc, body, None)

    s4 = jax.ShapeDtypeStruct((n_ch32, 128, 32), jnp.float32)
    s64 = jax.ShapeDtypeStruct((n_ch64, 64, 64), jnp.float32)
    return pl.pallas_call(
        kernel,
        out_shape=(s4, s64, s64, s64, s64, s64, s64, s64),
        grid=(n_blks32,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(
        pts_flat, b32_cb, b32_fo, b32_mc, b32_cb64, b32_hp,
        ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat,
    )


def build_pallas_sparse_data(
    groups: list[GridGroup],
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    normalize: bool = True,
    force_ibp: bool = False,
) -> PallasSparseXCData:
    """Pack all non-empty `GridGroup`s and precompute `(phi4_32, phi_64, h_64)` or Hessian-free IBP `phi4_32`."""
    m = ao_basis.num_functions
    max_prim = ao_basis.shell_exps.shape[1]

    est_ch64 = sum(
        ((len(g.points) + 63) // 64) * ((len(g.func_indices) + 63) // 64)
        for g in groups
        if len(g.points) > 0 and len(g.func_indices) > 0
    )
    use_ibp = bool(force_ibp or (est_ch64 * 11 * 64 * 64 * 4 > 2_500_000_000))

    sh_ctr_all = rqm[ao_basis.shell_atom].astype(np.float32)
    f_sh = ao_basis.func_shell
    f_ctr_all = sh_ctr_all[f_sh]
    f_exp_all = ao_basis.shell_exps[f_sh].astype(np.float32)
    f_cof_all = ao_basis.shell_coefs[f_sh].astype(np.float32)
    f_pwr_all = ao_basis.func_powers.astype(np.int32)
    f_scl_all = (
        ao_basis.func_axial_scale.astype(np.float32)
        if normalize
        else np.ones(m, dtype=np.float32)
    )

    n_ch64 = 0
    n_ch32 = 0
    cur_pt = 0
    cur_f = 0
    eff_num = 0
    eff_den = 0

    pts_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    gidx_list: list[np.ndarray] = []
    ctr_list: list[np.ndarray] = []
    exp_list: list[np.ndarray] = []
    cof_list: list[np.ndarray] = []
    pwr_list: list[np.ndarray] = []
    scl_list: list[np.ndarray] = []

    b32_cb: list[int] = []
    b32_fo: list[int] = []
    b32_mc: list[int] = []
    b32_cb64: list[int] = []
    b32_hp: list[int] = []

    b64_cb: list[int] = []
    b64_fo: list[int] = []
    b64_mc: list[int] = []

    c32_bid: list[int] = []
    c32_cb: list[int] = []
    c32_fo: list[int] = []
    c32_mc: list[int] = []
    c32_j: list[int] = []

    t64_cb: list[int] = []
    t64_ns: list[int] = []
    t64_nm: list[int] = []
    t64_ti: list[int] = []
    t64_tj: list[int] = []
    t64_p0: list[int] = []
    t64_fi: list[int] = []
    t64_fj: list[int] = []

    t32_cb: list[int] = []
    t32_ns: list[int] = []
    t32_nm: list[int] = []
    t32_ti: list[int] = []
    t32_tj: list[int] = []
    t32_p0: list[int] = []
    t32_fi: list[int] = []
    t32_fj: list[int] = []

    for g in groups:
        n_p = len(g.points)
        fn = g.func_indices
        n_f = len(fn)
        if n_p == 0 or n_f == 0:
            continue

        n_p_pad = ((n_p + 63) // 64) * 64
        n_f_pad = ((n_f + 63) // 64) * 64
        n_pb64 = n_p_pad // 64
        n_mb64 = n_f_pad // 64
        n_pb32 = n_p_pad // 32
        n_mb32 = n_f_pad // 32

        eff_num += n_p_pad * n_f_pad * n_f_pad
        eff_den += n_p_pad * n_f_pad

        p_pad = np.zeros((n_p_pad, 3), dtype=np.float32)
        p_pad[:n_p] = g.points.astype(np.float32)
        w_pad = np.zeros((n_p_pad,), dtype=np.float32)
        w_pad[:n_p] = g.weights.astype(np.float32)
        pts_list.append(p_pad)
        w_list.append(w_pad)

        gp = np.full(n_f_pad, m, dtype=np.int32)
        gp[:n_f] = fn
        cp = np.zeros((n_f_pad, 3), dtype=np.float32)
        cp[:n_f] = f_ctr_all[fn]
        ep = np.full((n_f_pad, max_prim), 1.0e6, dtype=np.float32)
        ep[:n_f] = f_exp_all[fn]
        cfp = np.zeros((n_f_pad, max_prim), dtype=np.float32)
        cfp[:n_f] = f_cof_all[fn]
        pp = np.zeros((n_f_pad, 3), dtype=np.int32)
        pp[:n_f] = f_pwr_all[fn]
        sp = np.zeros((n_f_pad,), dtype=np.float32)
        sp[:n_f] = f_scl_all[fn]
        gidx_list.append(gp)
        ctr_list.append(cp)
        exp_list.append(ep)
        cof_list.append(cfp)
        pwr_list.append(pp)
        scl_list.append(sp)

        for b64 in range(n_pb64):
            b64_cb.append(n_ch64 + b64 * n_mb64)
            b64_fo.append(cur_f)
            b64_mc.append(n_mb64)

        for b32 in range(n_pb32):
            bid32 = (cur_pt // 32) + b32
            cb32 = n_ch32 + b32 * n_mb32
            b64 = b32 // 2
            hp = b32 % 2
            cb64 = n_ch64 + b64 * n_mb64
            b32_cb.append(cb32)
            b32_fo.append(cur_f)
            b32_mc.append(n_mb32)
            b32_cb64.append(cb64)
            b32_hp.append(hp)
            for j32 in range(n_mb32):
                c32_bid.append(bid32)
                c32_cb.append(cb32)
                c32_fo.append(cur_f)
                c32_mc.append(n_mb32)
                c32_j.append(j32)

        for po in range(0, n_p_pad, PALLAS_FOCK_P_SPLIT):
            pc = min(PALLAS_FOCK_P_SPLIT, n_p_pad - po)
            if use_ibp:
                ns32 = pc // 32
                cb32_0 = n_ch32 + (po // 32) * n_mb32
                for ti in range(n_mb32):
                    for tj in range(ti + 1):
                        t32_cb.append(cb32_0)
                        t32_ns.append(ns32)
                        t32_nm.append(n_mb32)
                        t32_ti.append(ti)
                        t32_tj.append(tj)
                        t32_p0.append(cur_pt + po)
                        t32_fi.append(cur_f + ti * 32)
                        t32_fj.append(cur_f + tj * 32)
            else:
                ns = pc // 64
                cb0 = n_ch64 + (po // 64) * n_mb64
                for ti in range(n_mb64):
                    for tj in range(ti + 1):
                        t64_cb.append(cb0)
                        t64_ns.append(ns)
                        t64_nm.append(n_mb64)
                        t64_ti.append(ti)
                        t64_tj.append(tj)
                        t64_p0.append(cur_pt + po)
                        t64_fi.append(cur_f + ti * 64)
                        t64_fj.append(cur_f + tj * 64)

        n_ch64 += n_pb64 * n_mb64
        n_ch32 += n_pb32 * n_mb32
        cur_pt += n_p_pad
        cur_f += n_f_pad

    tot_pts_pad = cur_pt
    n_blks32 = tot_pts_pad // 32
    n_blks64 = tot_pts_pad // 64
    mean_m_eff = float(eff_num) / float(max(1, eff_den))

    pts_flat_j = jnp.asarray(np.concatenate(pts_list, axis=0), dtype=jnp.float32)
    w_flat_j = jnp.asarray(np.concatenate(w_list, axis=0), dtype=jnp.float32)
    gidx_flat_j = jnp.asarray(np.concatenate(gidx_list, axis=0), dtype=jnp.int32)
    ctr_flat_j = jnp.asarray(np.concatenate(ctr_list, axis=0), dtype=jnp.float32)
    exp_flat_j = jnp.asarray(np.concatenate(exp_list, axis=0), dtype=jnp.float32)
    cof_flat_j = jnp.asarray(np.concatenate(cof_list, axis=0), dtype=jnp.float32)
    pwr_flat_j = jnp.asarray(np.concatenate(pwr_list, axis=0), dtype=jnp.int32)
    scl_flat_j = jnp.asarray(np.concatenate(scl_list, axis=0), dtype=jnp.float32)

    b32_cb_j = jnp.asarray(b32_cb, dtype=jnp.int32)
    b32_fo_j = jnp.asarray(b32_fo, dtype=jnp.int32)
    b32_mc_j = jnp.asarray(b32_mc, dtype=jnp.int32)
    b32_cb64_j = jnp.asarray(b32_cb64, dtype=jnp.int32)
    b32_hp_j = jnp.asarray(b32_hp, dtype=jnp.int32)

    if use_ibp:
        phi4_32 = _precompute_basis_pallas_ibp(
            max_prim, n_blks32, n_ch32,
            pts_flat_j, b32_cb_j, b32_fo_j, b32_mc_j,
            ctr_flat_j, exp_flat_j, cof_flat_j, pwr_flat_j, scl_flat_j,
        )
        return PallasSparseXCData(
            m=m,
            tot_pts_pad=tot_pts_pad,
            n_blks32=n_blks32,
            n_blks64=n_blks64,
            n_ch32=n_ch32,
            n_ch64=n_ch64,
            n_t64=0,
            mean_m_eff=mean_m_eff,
            w_flat=w_flat_j,
            gidx_flat=gidx_flat_j,
            b32_cb=b32_cb_j,
            b32_fo=b32_fo_j,
            b32_mc=b32_mc_j,
            b32_cb64=b32_cb64_j,
            b32_hp=b32_hp_j,
            b64_cb=jnp.zeros((0,), dtype=jnp.int32),
            b64_fo=jnp.zeros((0,), dtype=jnp.int32),
            b64_mc=jnp.zeros((0,), dtype=jnp.int32),
            c32_bid=jnp.asarray(c32_bid, dtype=jnp.int32),
            c32_cb=jnp.asarray(c32_cb, dtype=jnp.int32),
            c32_fo=jnp.asarray(c32_fo, dtype=jnp.int32),
            c32_mc=jnp.asarray(c32_mc, dtype=jnp.int32),
            c32_j=jnp.asarray(c32_j, dtype=jnp.int32),
            t64_cb=jnp.zeros((0,), dtype=jnp.int32),
            t64_ns=jnp.zeros((0,), dtype=jnp.int32),
            t64_nm=jnp.zeros((0,), dtype=jnp.int32),
            t64_ti=jnp.zeros((0,), dtype=jnp.int32),
            t64_tj=jnp.zeros((0,), dtype=jnp.int32),
            t64_p0=jnp.zeros((0,), dtype=jnp.int32),
            t64_fi=jnp.zeros((0,), dtype=jnp.int32),
            t64_fj=jnp.zeros((0,), dtype=jnp.int32),
            phi4_32=phi4_32,
            phi_64=None,
            h_64=None,
            ibp_mode=True,
            n_t32=len(t32_cb),
            t32_cb=jnp.asarray(t32_cb, dtype=jnp.int32),
            t32_ns=jnp.asarray(t32_ns, dtype=jnp.int32),
            t32_nm=jnp.asarray(t32_nm, dtype=jnp.int32),
            t32_ti=jnp.asarray(t32_ti, dtype=jnp.int32),
            t32_tj=jnp.asarray(t32_tj, dtype=jnp.int32),
            t32_p0=jnp.asarray(t32_p0, dtype=jnp.int32),
            t32_fi=jnp.asarray(t32_fi, dtype=jnp.int32),
            t32_fj=jnp.asarray(t32_fj, dtype=jnp.int32),
            max_prim=max_prim,
            pts_flat=pts_flat_j,
            ctr_flat=ctr_flat_j,
            exp_flat=exp_flat_j,
            cof_flat=cof_flat_j,
            pwr_flat=pwr_flat_j,
            scl_flat=scl_flat_j,
        )

    phi4_32, phi_64, h0, h1, h2, h3, h4, h5 = _precompute_basis_pallas(
        max_prim, n_blks32, n_ch32, n_ch64,
        pts_flat_j, b32_cb_j, b32_fo_j, b32_mc_j, b32_cb64_j, b32_hp_j,
        ctr_flat_j, exp_flat_j, cof_flat_j, pwr_flat_j, scl_flat_j,
    )

    return PallasSparseXCData(
        m=m,
        tot_pts_pad=tot_pts_pad,
        n_blks32=n_blks32,
        n_blks64=n_blks64,
        n_ch32=n_ch32,
        n_ch64=n_ch64,
        n_t64=len(t64_cb),
        mean_m_eff=mean_m_eff,
        w_flat=w_flat_j,
        gidx_flat=gidx_flat_j,
        b32_cb=b32_cb_j,
        b32_fo=b32_fo_j,
        b32_mc=b32_mc_j,
        b32_cb64=b32_cb64_j,
        b32_hp=b32_hp_j,
        b64_cb=jnp.asarray(b64_cb, dtype=jnp.int32),
        b64_fo=jnp.asarray(b64_fo, dtype=jnp.int32),
        b64_mc=jnp.asarray(b64_mc, dtype=jnp.int32),
        c32_bid=jnp.asarray(c32_bid, dtype=jnp.int32),
        c32_cb=jnp.asarray(c32_cb, dtype=jnp.int32),
        c32_fo=jnp.asarray(c32_fo, dtype=jnp.int32),
        c32_mc=jnp.asarray(c32_mc, dtype=jnp.int32),
        c32_j=jnp.asarray(c32_j, dtype=jnp.int32),
        t64_cb=jnp.asarray(t64_cb, dtype=jnp.int32),
        t64_ns=jnp.asarray(t64_ns, dtype=jnp.int32),
        t64_nm=jnp.asarray(t64_nm, dtype=jnp.int32),
        t64_ti=jnp.asarray(t64_ti, dtype=jnp.int32),
        t64_tj=jnp.asarray(t64_tj, dtype=jnp.int32),
        t64_p0=jnp.asarray(t64_p0, dtype=jnp.int32),
        t64_fi=jnp.asarray(t64_fi, dtype=jnp.int32),
        t64_fj=jnp.asarray(t64_fj, dtype=jnp.int32),
        phi4_32=phi4_32,
        phi_64=phi_64,
        h_64=(h0, h1, h2, h3, h4, h5),
    )


# ---------------------------------------------------------------------------
# Five Pallas Triton Evaluation Kernels (`Precision.HIGHEST`, Zero TF32)
# ---------------------------------------------------------------------------

def _pallas_dot(a: jax.Array, b: jax.Array, *, trans_a: bool = False, dot_prec: str = "highest") -> jax.Array:
    if dot_prec == "bf16":
        return pltriton.dot(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), trans_a=trans_a).astype(jnp.float32)
    if dot_prec == "tf32":
        return pltriton.dot(a, b, trans_a=trans_a, precision=jax.lax.Precision.DEFAULT)
    return pltriton.dot(a, b, trans_a=trans_a, precision=jax.lax.Precision.HIGHEST)


def _run_k1a_mo(
    is_open: bool,
    nco_a: int,
    nco_b: int,
    k_tot: int,
    tot_pts_pad: int,
    n_k64: int,
    n_blks32: int,
    phi4_32: jax.Array,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc: jax.Array,
    gidx_flat: jax.Array,
    c_pad: jax.Array,
    dot_prec: str = "highest",
) -> tuple[jax.Array, jax.Array]:
    """MO `(psi, gx, gy, gz)` contraction (`128x64x32`) + 10-channel density/grad moments."""
    n_spins = 2 if is_open else 1

    def kernel(phi4_r, cb_r, fo_r, mc_r, gi_r, c_r, p0_o, dpk_o):
        i0_c = jnp.int32(0)
        i32_c = jnp.int32(32)
        ncoa_c = jnp.int32(nco_a)
        ncot_c = jnp.int32(nco_a + (nco_b if is_open else 0))

        kid = pl.program_id(0)
        bid = pl.program_id(1)
        pt0 = bid * i32_c
        k0 = kid * jnp.int32(64)

        cb = pltriton.load(cb_r.at[bid])
        fo = pltriton.load(fo_r.at[bid])
        mc = pltriton.load(mc_r.at[bid])
        k_idx = k0 + jnp.arange(64, dtype=jnp.int32)[None, :]

        def body(c, acc):
            cid = cb + c
            f0 = fo + c * i32_c
            gi = pltriton.load(gi_r.at[pl.dslice(f0, 32)])
            ct = pltriton.load(c_r.at[gi[:, None], k_idx])
            p4 = pltriton.load(phi4_r.at[cid, pl.dslice(0, 128), pl.dslice(0, 32)])
            return acc + _pallas_dot(p4, ct, dot_prec=dot_prec)

        acc = jax.lax.fori_loop(i0_c, mc, body, jnp.zeros((128, 64), dtype=jnp.float32))
        a0, ax, ay, az = jnp.split(acc, 4, axis=0)
        pltriton.store(p0_o.at[pl.dslice(pt0, 32), pl.dslice(k0, 64)], a0)

        ma = (k_idx < ncoa_c).astype(jnp.float32)
        spin_masks: tuple[tuple[int, jax.Array], ...]
        if is_open:
            mb = ((k_idx >= ncoa_c) & (k_idx < ncot_c)).astype(jnp.float32)
            spin_masks = ((0, ma), (1, mb))
        else:
            spin_masks = ((0, ma),)

        for s_idx, m_s in spin_masks:
            pltriton.store(dpk_o.at[s_idx, kid, 0, pl.dslice(pt0, 32)], jnp.sum(a0 * a0 * m_s, axis=1))
            pltriton.store(dpk_o.at[s_idx, kid, 1, pl.dslice(pt0, 32)], jnp.sum(ax * a0 * m_s, axis=1))
            pltriton.store(dpk_o.at[s_idx, kid, 2, pl.dslice(pt0, 32)], jnp.sum(ay * a0 * m_s, axis=1))
            pltriton.store(dpk_o.at[s_idx, kid, 3, pl.dslice(pt0, 32)], jnp.sum(az * a0 * m_s, axis=1))
            pltriton.store(dpk_o.at[s_idx, kid, 4, pl.dslice(pt0, 32)], jnp.sum(ax * ax * m_s, axis=1))
            pltriton.store(dpk_o.at[s_idx, kid, 5, pl.dslice(pt0, 32)], jnp.sum(ay * ay * m_s, axis=1))
            pltriton.store(dpk_o.at[s_idx, kid, 6, pl.dslice(pt0, 32)], jnp.sum(az * az * m_s, axis=1))
            pltriton.store(dpk_o.at[s_idx, kid, 7, pl.dslice(pt0, 32)], jnp.sum(ax * ay * m_s, axis=1))
            pltriton.store(dpk_o.at[s_idx, kid, 8, pl.dslice(pt0, 32)], jnp.sum(ax * az * m_s, axis=1))
            pltriton.store(dpk_o.at[s_idx, kid, 9, pl.dslice(pt0, 32)], jnp.sum(ay * az * m_s, axis=1))

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((tot_pts_pad, k_tot), jnp.float32),
            jax.ShapeDtypeStruct((n_spins, n_k64, 10, tot_pts_pad), jnp.float32),
        ),
        grid=(n_k64, n_blks32),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=3),
    )(phi4_32, b32_cb, b32_fo, b32_mc, gidx_flat, c_pad)


def _run_k1b_mo(
    is_open: bool,
    nco_a: int,
    nco_b: int,
    tot_pts_pad: int,
    n_blks64: int,
    b64_cb: jax.Array,
    b64_fo: jax.Array,
    b64_mc: jax.Array,
    gidx_flat: jax.Array,
    h_64: tuple[jax.Array, ...],
    c_t: jax.Array,
    p0: jax.Array,
    dot_prec: str = "highest",
) -> jax.Array:
    """MO second-derivative Hessian contraction (`64x64x32`) into coalesced `(n_spins, 6, P)`."""
    n_spins = 2 if is_open else 1
    nk_a32 = (nco_a + 31) // 32
    k_b_start = nco_a // 32
    nk_b32 = ((nco_a + nco_b + 31) // 32) - k_b_start if is_open else 0

    def kernel(cb_r, fo_r, mc_r, gi_r, h0_r, h1_r, h2_r, h3_r, h4_r, h5_r, ct_r, p0_r, h_out):
        i0_c = jnp.int32(0)
        i32_c = jnp.int32(32)
        i64_c = jnp.int32(64)
        ncoa_c = jnp.int32(nco_a)
        ncot_c = jnp.int32(nco_a + (nco_b if is_open else 0))

        spin = pl.program_id(0)
        bid64 = pl.program_id(1)
        pt0 = bid64 * i64_c
        cb = pltriton.load(cb_r.at[bid64])
        fo = pltriton.load(fo_r.at[bid64])
        mc = pltriton.load(mc_r.at[bid64])

        if is_open:
            k_s = jnp.where(spin == i0_c, i0_c, jnp.int32(k_b_start))
            nk = jnp.where(spin == i0_c, jnp.int32(nk_a32), jnp.int32(nk_b32))
        else:
            k_s = i0_c
            nk = jnp.int32(nk_a32)

        def outer_c(c, accs):
            a0, a1, a2, a3, a4, a5 = accs
            cid = cb + c
            f0 = fo + c * i64_c
            gi = pltriton.load(gi_r.at[pl.dslice(f0, 64)])

            def lk(k, acc):
                k0 = (k_s + k) * i32_c
                k_v = k0 + jnp.arange(32, dtype=jnp.int32)
                pt = pltriton.load(p0_r.at[pl.dslice(pt0, 64), pl.dslice(k0, 32)])
                ct = pltriton.load(ct_r.at[k_v[:, None], gi[None, :]])
                if is_open:
                    m_k = jnp.where(
                        spin == i0_c,
                        k_v[None, :] < ncoa_c,
                        (k_v[None, :] >= ncoa_c) & (k_v[None, :] < ncot_c),
                    ).astype(jnp.float32)
                else:
                    m_k = (k_v[None, :] < ncoa_c).astype(jnp.float32)
                return acc + _pallas_dot(pt * m_k, ct, dot_prec=dot_prec)

            v0 = jax.lax.fori_loop(i0_c, nk, lk, jnp.zeros((64, 64), dtype=jnp.float32))
            a0 = a0 + jnp.sum(pltriton.load(h0_r.at[cid, pl.dslice(0, 64), pl.dslice(0, 64)]) * v0, axis=1)
            a1 = a1 + jnp.sum(pltriton.load(h1_r.at[cid, pl.dslice(0, 64), pl.dslice(0, 64)]) * v0, axis=1)
            a2 = a2 + jnp.sum(pltriton.load(h2_r.at[cid, pl.dslice(0, 64), pl.dslice(0, 64)]) * v0, axis=1)
            a3 = a3 + jnp.sum(pltriton.load(h3_r.at[cid, pl.dslice(0, 64), pl.dslice(0, 64)]) * v0, axis=1)
            a4 = a4 + jnp.sum(pltriton.load(h4_r.at[cid, pl.dslice(0, 64), pl.dslice(0, 64)]) * v0, axis=1)
            a5 = a5 + jnp.sum(pltriton.load(h5_r.at[cid, pl.dslice(0, 64), pl.dslice(0, 64)]) * v0, axis=1)
            return (a0, a1, a2, a3, a4, a5)

        z64 = jnp.zeros((64,), dtype=jnp.float32)
        a0, a1, a2, a3, a4, a5 = jax.lax.fori_loop(i0_c, mc, outer_c, (z64, z64, z64, z64, z64, z64))
        pltriton.store(h_out.at[spin, i0_c, pl.dslice(pt0, 64)], a0)
        pltriton.store(h_out.at[spin, jnp.int32(1), pl.dslice(pt0, 64)], a1)
        pltriton.store(h_out.at[spin, jnp.int32(2), pl.dslice(pt0, 64)], a2)
        pltriton.store(h_out.at[spin, jnp.int32(3), pl.dslice(pt0, 64)], a3)
        pltriton.store(h_out.at[spin, jnp.int32(4), pl.dslice(pt0, 64)], a4)
        pltriton.store(h_out.at[spin, jnp.int32(5), pl.dslice(pt0, 64)], a5)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, 6, tot_pts_pad), jnp.float32),
        grid=(n_spins, n_blks64),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=3),
    )(b64_cb, b64_fo, b64_mc, gidx_flat, *h_64, c_t, p0)


def _run_k1_ao(
    n_spins: int,
    tot_pts_pad: int,
    n_blks32: int,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc: jax.Array,
    b32_cb64: jax.Array,
    b32_hp: jax.Array,
    gidx_flat: jax.Array,
    p_pad: jax.Array,
    phi4_32: jax.Array,
    h_64: tuple[jax.Array, ...],
    dot_prec: str = "highest",
) -> jax.Array:
    """Direct AO density, gradient, and Hessian moments (`128x32x32`)."""

    def kernel(
        cb_r, fo_r, mc_r, cb64_r, hp_r,
        gi_r, p_r, phi4_r, h0_r, h1_r, h2_r, h3_r, h4_r, h5_r,
        dp_o,
    ):
        i0_c = jnp.int32(0)
        i1_c = jnp.int32(1)
        i32_c = jnp.int32(32)

        spin = pl.program_id(0)
        bid32 = pl.program_id(1)
        pt0 = bid32 * i32_c
        cb = pltriton.load(cb_r.at[bid32])
        fo = pltriton.load(fo_r.at[bid32])
        mc = pltriton.load(mc_r.at[bid32])
        cb64 = pltriton.load(cb64_r.at[bid32])
        hp = pltriton.load(hp_r.at[bid32])
        r0 = hp * i32_c

        def outer_j(j32, accs):
            d0, d1, d2, d3, d4, d5, d6, d7, d8, d9 = accs
            cid32 = cb + j32
            gj = pltriton.load(gi_r.at[pl.dslice(fo + j32 * i32_c, 32)])

            def inner_l(l_idx, acc):
                gl = pltriton.load(gi_r.at[pl.dslice(fo + l_idx * i32_c, 32)])
                pt = pltriton.load(p_r.at[spin, gl[:, None], gj[None, :]])
                p4 = pltriton.load(phi4_r.at[cb + l_idx, pl.dslice(0, 128), pl.dslice(0, 32)])
                return acc + _pallas_dot(p4, pt, dot_prec=dot_prec)

            u4 = jax.lax.fori_loop(i0_c, mc, inner_l, jnp.zeros((128, 32), dtype=jnp.float32))
            v0, bgx, bgy, bgz = jnp.split(u4, 4, axis=0)
            p4j = pltriton.load(phi4_r.at[cid32, pl.dslice(0, 128), pl.dslice(0, 32)])
            pj, gxj, gyj, gzj = jnp.split(p4j, 4, axis=0)

            cid64 = cb64 + jax.lax.shift_right_logical(j32, i1_c)
            c0 = (j32 & i1_c) * i32_c

            d0 = d0 + jnp.sum(pj * v0, axis=1)
            d1 = d1 + jnp.sum(gxj * v0, axis=1)
            d2 = d2 + jnp.sum(gyj * v0, axis=1)
            d3 = d3 + jnp.sum(gzj * v0, axis=1)
            d4 = d4 + jnp.sum(gxj * bgx + pltriton.load(h0_r.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)]) * v0, axis=1)
            d5 = d5 + jnp.sum(gyj * bgy + pltriton.load(h1_r.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)]) * v0, axis=1)
            d6 = d6 + jnp.sum(gzj * bgz + pltriton.load(h2_r.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)]) * v0, axis=1)
            d7 = d7 + jnp.sum(gxj * bgy + pltriton.load(h3_r.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)]) * v0, axis=1)
            d8 = d8 + jnp.sum(gxj * bgz + pltriton.load(h4_r.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)]) * v0, axis=1)
            d9 = d9 + jnp.sum(gyj * bgz + pltriton.load(h5_r.at[cid64, pl.dslice(r0, 32), pl.dslice(c0, 32)]) * v0, axis=1)
            return (d0, d1, d2, d3, d4, d5, d6, d7, d8, d9)

        z32 = jnp.zeros((32,), dtype=jnp.float32)
        d0, d1, d2, d3, d4, d5, d6, d7, d8, d9 = jax.lax.fori_loop(
            i0_c, mc, outer_j, (z32, z32, z32, z32, z32, z32, z32, z32, z32, z32)
        )
        pltriton.store(dp_o.at[spin, i0_c, pl.dslice(pt0, 32)], d0)
        pltriton.store(dp_o.at[spin, jnp.int32(1), pl.dslice(pt0, 32)], d1)
        pltriton.store(dp_o.at[spin, jnp.int32(2), pl.dslice(pt0, 32)], d2)
        pltriton.store(dp_o.at[spin, jnp.int32(3), pl.dslice(pt0, 32)], d3)
        pltriton.store(dp_o.at[spin, jnp.int32(4), pl.dslice(pt0, 32)], d4)
        pltriton.store(dp_o.at[spin, jnp.int32(5), pl.dslice(pt0, 32)], d5)
        pltriton.store(dp_o.at[spin, jnp.int32(6), pl.dslice(pt0, 32)], d6)
        pltriton.store(dp_o.at[spin, jnp.int32(7), pl.dslice(pt0, 32)], d7)
        pltriton.store(dp_o.at[spin, jnp.int32(8), pl.dslice(pt0, 32)], d8)
        pltriton.store(dp_o.at[spin, jnp.int32(9), pl.dslice(pt0, 32)], d9)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, 10, tot_pts_pad), jnp.float32),
        grid=(n_spins, n_blks32),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(b32_cb, b32_fo, b32_mc, b32_cb64, b32_hp, gidx_flat, p_pad, phi4_32, *h_64)


def _run_k2_fock(
    n_spins: int,
    m: int,
    n_t64: int,
    phi_64: jax.Array,
    f_sp: jax.Array,
    gidx_flat: jax.Array,
    t64_cb: jax.Array,
    t64_ns: jax.Array,
    t64_nm: jax.Array,
    t64_ti: jax.Array,
    t64_tj: jax.Array,
    t64_p0: jax.Array,
    t64_fi: jax.Array,
    t64_fj: jax.Array,
    dot_prec: str = "highest",
) -> jax.Array:
    """Lower-triangular `64x64x32` XC Fock matrix accumulation & FP64 scatter."""

    def kernel(phi_r, f_r, gi_r, cb_r, ns_r, nm_r, ti_r, tj_r, p0_r, fi_r, fj_r, v_in, v_out):
        i0_c = jnp.int32(0)
        i32_c = jnp.int32(32)
        i64_c = jnp.int32(64)
        m_c = jnp.int32(m)

        spin = pl.program_id(0)
        tid = pl.program_id(1)
        cb0 = pltriton.load(cb_r.at[tid])
        ns = pltriton.load(ns_r.at[tid])
        nm = pltriton.load(nm_r.at[tid])
        ti = pltriton.load(ti_r.at[tid])
        tj = pltriton.load(tj_r.at[tid])
        ptb = pltriton.load(p0_r.at[tid])
        fi0 = pltriton.load(fi_r.at[tid])
        fj0 = pltriton.load(fj_r.at[tid])

        gi = pltriton.load(gi_r.at[pl.dslice(fi0, 64)])
        gj = pltriton.load(gi_r.at[pl.dslice(fj0, 64)])

        def bp(s, acc):
            p0 = ptb + s * i64_c
            c_i = cb0 + s * nm + ti
            c_j = cb0 + s * nm + tj

            f0 = pltriton.load(f_r.at[spin, pl.dslice(p0, 32)])[:, None]
            pi0 = pltriton.load(phi_r.at[c_i, pl.dslice(0, 32), pl.dslice(0, 64)])
            pj0 = pltriton.load(phi_r.at[c_j, pl.dslice(0, 32), pl.dslice(0, 64)])
            acc = acc + _pallas_dot(pi0 * f0, pj0, trans_a=True, dot_prec=dot_prec)

            f1 = pltriton.load(f_r.at[spin, pl.dslice(p0 + i32_c, 32)])[:, None]
            pi1 = pltriton.load(phi_r.at[c_i, pl.dslice(32, 32), pl.dslice(0, 64)])
            pj1 = pltriton.load(phi_r.at[c_j, pl.dslice(32, 32), pl.dslice(0, 64)])
            return acc + _pallas_dot(pi1 * f1, pj1, trans_a=True, dot_prec=dot_prec)

        acc = jax.lax.fori_loop(i0_c, ns, bp, jnp.zeros((64, 64), dtype=jnp.float32))
        valid = (gi[:, None] < m_c) & (gj[None, :] < m_c) & (gi[:, None] >= gj[None, :])
        pltriton.atomic_add(v_out, (spin, gi[:, None], gj[None, :]), acc.astype(jnp.float64), mask=valid)

    v_zero = jnp.zeros((n_spins, m + 1, m + 1), dtype=jnp.float64)
    v_ext = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, m + 1, m + 1), jnp.float64),
        grid=(n_spins, n_t64),
        input_output_aliases={11: 0},
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=3),
    )(
        phi_64, f_sp, gidx_flat,
        t64_cb, t64_ns, t64_nm, t64_ti, t64_tj, t64_p0, t64_fi, t64_fj,
        v_zero,
    )
    v = v_ext[:, :m, :m]
    tril = jnp.tril(v)
    return tril + jnp.swapaxes(jnp.tril(v, k=-1), -1, -2)


def _run_k_forces(
    n_spins: int,
    m: int,
    n_ch32: int,
    c32_bid: jax.Array,
    c32_cb: jax.Array,
    c32_fo: jax.Array,
    c32_mc: jax.Array,
    c32_j: jax.Array,
    gidx_flat: jax.Array,
    p_pad: jax.Array,
    f_sp: jax.Array,
    phi4_32: jax.Array,
) -> jax.Array:
    """Fixed-grid mode-2 XC gradient accumulation into per-AO `(m, 3)` FP64 array."""

    def kernel(cbid_r, ccb_r, cfo_r, cmc_r, cj_r, gi_r, p_r, f_r, phi4_r, fm_in, fm_out):
        i0_c = jnp.int32(0)
        i32_c = jnp.int32(32)
        m_c = jnp.int32(m)
        f_m2 = jnp.float32(-2.0)

        spin = pl.program_id(0)
        cid32 = pl.program_id(1)
        bid32 = pltriton.load(cbid_r.at[cid32])
        cb = pltriton.load(ccb_r.at[cid32])
        fo = pltriton.load(cfo_r.at[cid32])
        mc = pltriton.load(cmc_r.at[cid32])
        j32 = pltriton.load(cj_r.at[cid32])

        pt0 = bid32 * i32_c
        gj = pltriton.load(gi_r.at[pl.dslice(fo + j32 * i32_c, 32)])

        def body(l_idx, acc):
            gl = pltriton.load(gi_r.at[pl.dslice(fo + l_idx * i32_c, 32)])
            pt = pltriton.load(p_r.at[spin, gl[:, None], gj[None, :]])
            pl_v = pltriton.load(phi4_r.at[cb + l_idx, pl.dslice(0, 32), pl.dslice(0, 32)])
            return acc + pltriton.dot(pl_v, pt, precision=jax.lax.Precision.HIGHEST)

        v0 = jax.lax.fori_loop(i0_c, mc, body, jnp.zeros((32, 32), dtype=jnp.float32))
        wv = (f_m2 * pltriton.load(f_r.at[spin, pl.dslice(pt0, 32)])[:, None] * v0).astype(jnp.float64)
        gx = pltriton.load(phi4_r.at[cid32, pl.dslice(32, 32), pl.dslice(0, 32)]).astype(jnp.float64)
        gy = pltriton.load(phi4_r.at[cid32, pl.dslice(64, 32), pl.dslice(0, 32)]).astype(jnp.float64)
        gz = pltriton.load(phi4_r.at[cid32, pl.dslice(96, 32), pl.dslice(0, 32)]).astype(jnp.float64)

        valid = gj < m_c
        pltriton.atomic_add(fm_out, (gj, i0_c), jnp.sum(wv * gx, axis=0), mask=valid)
        pltriton.atomic_add(fm_out, (gj, jnp.int32(1)), jnp.sum(wv * gy, axis=0), mask=valid)
        pltriton.atomic_add(fm_out, (gj, jnp.int32(2)), jnp.sum(wv * gz, axis=0), mask=valid)

    fm_zero = jnp.zeros((m + 1, 3), dtype=jnp.float64)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m + 1, 3), jnp.float64),
        grid=(n_spins, n_ch32),
        input_output_aliases={9: 0},
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(c32_bid, c32_cb, c32_fo, c32_mc, c32_j, gidx_flat, p_pad, f_sp, phi4_32, fm_zero)[:m]


# ---------------------------------------------------------------------------
# End-to-End Jitted Pipelines & Public Dispatchers
# ---------------------------------------------------------------------------

def _pad_ao_density(m: int, rho_a: jax.Array, rho_b: jax.Array | None) -> jax.Array:
    if rho_b is None:
        p_pad = jnp.zeros((1, m + 1, m + 1), dtype=jnp.float32)
        return p_pad.at[0, :m, :m].set(rho_a.astype(jnp.float32))
    p_pad = jnp.zeros((2, m + 1, m + 1), dtype=jnp.float32)
    p_pad = p_pad.at[0, :m, :m].set(rho_a.astype(jnp.float32))
    return p_pad.at[1, :m, :m].set(rho_b.astype(jnp.float32))


def _pad_mo_coeffs(
    m: int,
    nco_a: int,
    nco_b: int,
    k_tot: int,
    ca: jax.Array,
    cb: jax.Array | None,
) -> jax.Array:
    c_pad = jnp.zeros((m + 1, k_tot), dtype=jnp.float32)
    c_pad = c_pad.at[:m, :nco_a].set(ca.astype(jnp.float32))
    if cb is not None and nco_b > 0:
        c_pad = c_pad.at[:m, nco_a : nco_a + nco_b].set(cb.astype(jnp.float32))
    return c_pad


@partial(
    jax.jit,
    static_argnames=(
        "pbe_fn", "is_open", "need_fock", "need_energy", "use_mo_path",
        "m", "tot_pts_pad", "n_blks32", "n_blks64", "n_t64",
        "nco_a", "nco_b", "k_tot", "dot_prec",
    ),
)
def _eval_pallas_xc_jit(
    pbe_fn: _XCPointwiseFn,
    is_open: bool,
    need_fock: bool,
    need_energy: bool,
    use_mo_path: bool,
    m: int,
    tot_pts_pad: int,
    n_blks32: int,
    n_blks64: int,
    n_t64: int,
    nco_a: int,
    nco_b: int,
    k_tot: int,
    dot_prec: str,
    w_flat: jax.Array,
    gidx_flat: jax.Array,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc: jax.Array,
    b32_cb64: jax.Array,
    b32_hp: jax.Array,
    b64_cb: jax.Array,
    b64_fo: jax.Array,
    b64_mc: jax.Array,
    t64_cb: jax.Array,
    t64_ns: jax.Array,
    t64_nm: jax.Array,
    t64_ti: jax.Array,
    t64_tj: jax.Array,
    t64_p0: jax.Array,
    t64_fi: jax.Array,
    t64_fj: jax.Array,
    phi4_32: jax.Array,
    phi_64: jax.Array,
    h0: jax.Array,
    h1: jax.Array,
    h2: jax.Array,
    h3: jax.Array,
    h4: jax.Array,
    h5: jax.Array,
    fa_in: jax.Array,
    fb_in: jax.Array | None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    h_64 = (h0, h1, h2, h3, h4, h5)
    n_spins = 2 if is_open else 1

    if (not need_fock) and (not need_energy):
        z0 = jnp.asarray(0.0, dtype=jnp.float64)
        return z0, None, None

    if use_mo_path:
        n_k64 = k_tot // 64
        c_pad = _pad_mo_coeffs(m, nco_a, nco_b, k_tot, fa_in, fb_in)
        p0, dpk = _run_k1a_mo(
            is_open, nco_a, nco_b, k_tot, tot_pts_pad, n_k64, n_blks32,
            phi4_32, b32_cb, b32_fo, b32_mc, gidx_flat, c_pad, dot_prec=dot_prec,
        )
        c_t = jnp.asarray(c_pad.T, copy=True)
        h_out = _run_k1b_mo(
            is_open, nco_a, nco_b, tot_pts_pad, n_blks64,
            b64_cb, b64_fo, b64_mc, gidx_flat, h_64, c_t, p0, dot_prec=dot_prec,
        )
        dp = jnp.sum(dpk, axis=1)
        dd1_src = dp[:, 4:7] + h_out[:, 0:3]
        dd2_src = dp[:, 7:10] + h_out[:, 3:6]
    else:
        p_pad = _pad_ao_density(m, fa_in, fb_in)
        dp = _run_k1_ao(
            n_spins, tot_pts_pad, n_blks32,
            b32_cb, b32_fo, b32_mc, b32_cb64, b32_hp,
            gidx_flat, p_pad, phi4_32, h_64, dot_prec=dot_prec,
        )
        dd1_src = dp[:, 4:7]
        dd2_src = dp[:, 7:10]

    if not is_open:
        exc_pp, v_xc = pbe_fn(dp[0, 0], 2.0 * dp[0, 1:4].T, 2.0 * dd1_src[0].T, 2.0 * dd2_src[0].T)
        e_tot = (
            jnp.sum((w_flat * dp[0, 0] * exc_pp).astype(jnp.float64))
            if need_energy
            else jnp.asarray(0.0, dtype=jnp.float64)
        )
        if not need_fock:
            return e_tot, None, None
        f_sp = (w_flat * v_xc)[None, :]
        v_mat = _run_k2_fock(
            1, m, n_t64, phi_64, f_sp, gidx_flat,
            t64_cb, t64_ns, t64_nm, t64_ti, t64_tj, t64_p0, t64_fi, t64_fj, dot_prec=dot_prec,
        )
        return e_tot, v_mat[0], None

    exc_pp, vx_a, vx_b = pbe_fn(
        dp[0, 0], 2.0 * dp[0, 1:4].T, 2.0 * dd1_src[0].T, 2.0 * dd2_src[0].T,
        dp[1, 0], 2.0 * dp[1, 1:4].T, 2.0 * dd1_src[1].T, 2.0 * dd2_src[1].T,
    )
    e_tot = (
        jnp.sum((w_flat * (dp[0, 0] + dp[1, 0]) * exc_pp).astype(jnp.float64))
        if need_energy
        else jnp.asarray(0.0, dtype=jnp.float64)
    )
    if not need_fock:
        return e_tot, None, None
    f_sp = jnp.stack([w_flat * vx_a, w_flat * vx_b], axis=0)
    v_ab = _run_k2_fock(
        2, m, n_t64, phi_64, f_sp, gidx_flat,
        t64_cb, t64_ns, t64_nm, t64_ti, t64_tj, t64_p0, t64_fi, t64_fj, dot_prec=dot_prec,
    )
    return e_tot, v_ab[0], v_ab[1]


@partial(
    jax.jit,
    static_argnames=("pbe_fn", "is_open", "m", "tot_pts_pad", "n_blks32", "n_ch32"),
)
def _eval_pallas_forces_jit(
    pbe_fn: _XCPointwiseFn,
    is_open: bool,
    m: int,
    tot_pts_pad: int,
    n_blks32: int,
    n_ch32: int,
    w_flat: jax.Array,
    gidx_flat: jax.Array,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc: jax.Array,
    b32_cb64: jax.Array,
    b32_hp: jax.Array,
    c32_bid: jax.Array,
    c32_cb: jax.Array,
    c32_fo: jax.Array,
    c32_mc: jax.Array,
    c32_j: jax.Array,
    phi4_32: jax.Array,
    h0: jax.Array,
    h1: jax.Array,
    h2: jax.Array,
    h3: jax.Array,
    h4: jax.Array,
    h5: jax.Array,
    rho_a: jax.Array,
    rho_b: jax.Array | None,
) -> jax.Array:
    n_spins = 2 if is_open else 1
    h_64 = (h0, h1, h2, h3, h4, h5)
    p_pad = _pad_ao_density(m, rho_a, rho_b)
    dp = _run_k1_ao(
        n_spins, tot_pts_pad, n_blks32,
        b32_cb, b32_fo, b32_mc, b32_cb64, b32_hp,
        gidx_flat, p_pad, phi4_32, h_64,
    )
    if not is_open:
        _, v_xc = pbe_fn(dp[0, 0], 2.0 * dp[0, 1:4].T, 2.0 * dp[0, 4:7].T, 2.0 * dp[0, 7:10].T)
        f_sp = (w_flat * v_xc)[None, :]
    else:
        _, vx_a, vx_b = pbe_fn(
            dp[0, 0], 2.0 * dp[0, 1:4].T, 2.0 * dp[0, 4:7].T, 2.0 * dp[0, 7:10].T,
            dp[1, 0], 2.0 * dp[1, 1:4].T, 2.0 * dp[1, 4:7].T, 2.0 * dp[1, 7:10].T,
        )
        f_sp = jnp.stack([w_flat * vx_a, w_flat * vx_b], axis=0)
    return _run_k_forces(
        n_spins, m, n_ch32,
        c32_bid, c32_cb, c32_fo, c32_mc, c32_j,
        gidx_flat, p_pad, f_sp, phi4_32,
    )


def _run_k1a_mo_ibp(
    is_open: bool,
    nco_a: int,
    nco_b: int,
    k_tot: int,
    tot_pts_pad: int,
    n_k64: int,
    n_blks32: int,
    phi4_32: jax.Array,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc: jax.Array,
    gidx_flat: jax.Array,
    c_pad: jax.Array,
    dot_prec: str = "highest",
) -> jax.Array:
    """Hessian-free MO `(rho, gx, gy, gz)` contraction (`128x64x32`) -> `(n_spins, n_k64, 4, P)`."""
    n_spins = 2 if is_open else 1

    def kernel(phi4_r, cb_r, fo_r, mc_r, gi_r, c_r, dpk_o):
        i0_c = jnp.int32(0)
        i32_c = jnp.int32(32)
        ncoa_c = jnp.int32(nco_a)
        ncot_c = jnp.int32(nco_a + (nco_b if is_open else 0))

        kid = pl.program_id(0)
        bid = pl.program_id(1)
        pt0 = bid * i32_c
        k0 = kid * jnp.int32(64)

        cb = pltriton.load(cb_r.at[bid])
        fo = pltriton.load(fo_r.at[bid])
        mc = pltriton.load(mc_r.at[bid])
        k_idx = k0 + jnp.arange(64, dtype=jnp.int32)[None, :]

        def body(c, acc):
            cid = cb + c
            f0 = fo + c * i32_c
            gi = pltriton.load(gi_r.at[pl.dslice(f0, 32)])
            ct = pltriton.load(c_r.at[gi[:, None], k_idx])
            p4 = pltriton.load(phi4_r.at[cid, pl.dslice(0, 128), pl.dslice(0, 32)])
            return acc + _pallas_dot(p4, ct, dot_prec=dot_prec)

        acc = jax.lax.fori_loop(i0_c, mc, body, jnp.zeros((128, 64), dtype=jnp.float32))
        a0, ax, ay, az = jnp.split(acc, 4, axis=0)

        ma = (k_idx < ncoa_c).astype(jnp.float32)
        if is_open:
            mb = ((k_idx >= ncoa_c) & (k_idx < ncot_c)).astype(jnp.float32)
            spin_masks: tuple[tuple[int, jax.Array], ...] = ((0, ma), (1, mb))
        else:
            spin_masks = ((0, ma),)

        for s_idx, m_s in spin_masks:
            a0m = a0 * m_s
            pltriton.store(dpk_o.at[s_idx, kid, 0, pl.dslice(pt0, 32)], jnp.sum(a0 * a0m, axis=1))
            pltriton.store(dpk_o.at[s_idx, kid, 1, pl.dslice(pt0, 32)], jnp.sum(ax * a0m, axis=1))
            pltriton.store(dpk_o.at[s_idx, kid, 2, pl.dslice(pt0, 32)], jnp.sum(ay * a0m, axis=1))
            pltriton.store(dpk_o.at[s_idx, kid, 3, pl.dslice(pt0, 32)], jnp.sum(az * a0m, axis=1))

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, n_k64, 4, tot_pts_pad), jnp.float32),
        grid=(n_k64, n_blks32),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=3),
    )(phi4_32, b32_cb, b32_fo, b32_mc, gidx_flat, c_pad)


def _run_k1_ao_ibp(
    n_spins: int,
    tot_pts_pad: int,
    n_blks32: int,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc: jax.Array,
    gidx_flat: jax.Array,
    p_pad: jax.Array,
    phi4_32: jax.Array,
    dot_prec: str = "highest",
) -> jax.Array:
    """Hessian-free AO `(rho, gx, gy, gz)` contraction (`32x32x32` — 4x fewer GEMM FLOPs!)."""

    def kernel(cb_r, fo_r, mc_r, gi_r, p_r, phi4_r, dp_o):
        i0_c = jnp.int32(0)
        i32_c = jnp.int32(32)
        spin = pl.program_id(0)
        bid32 = pl.program_id(1)
        pt0 = bid32 * i32_c
        cb = pltriton.load(cb_r.at[bid32])
        fo = pltriton.load(fo_r.at[bid32])
        mc = pltriton.load(mc_r.at[bid32])

        def outer_j(j32, accs):
            d0, d1, d2, d3 = accs
            cid32 = cb + j32
            gj = pltriton.load(gi_r.at[pl.dslice(fo + j32 * i32_c, 32)])

            def inner_l(l_idx, acc):
                gl = pltriton.load(gi_r.at[pl.dslice(fo + l_idx * i32_c, 32)])
                pt = pltriton.load(p_r.at[spin, gl[:, None], gj[None, :]])
                p0_l = pltriton.load(phi4_r.at[cb + l_idx, pl.dslice(0, 32), pl.dslice(0, 32)])
                return acc + _pallas_dot(p0_l, pt, dot_prec=dot_prec)

            v0 = jax.lax.fori_loop(i0_c, mc, inner_l, jnp.zeros((32, 32), dtype=jnp.float32))
            p4j = pltriton.load(phi4_r.at[cid32, pl.dslice(0, 128), pl.dslice(0, 32)])
            pj, gxj, gyj, gzj = jnp.split(p4j, 4, axis=0)
            d0 = d0 + jnp.sum(pj * v0, axis=1)
            d1 = d1 + jnp.sum(gxj * v0, axis=1)
            d2 = d2 + jnp.sum(gyj * v0, axis=1)
            d3 = d3 + jnp.sum(gzj * v0, axis=1)
            return (d0, d1, d2, d3)

        z32 = jnp.zeros((32,), dtype=jnp.float32)
        d0, d1, d2, d3 = jax.lax.fori_loop(i0_c, mc, outer_j, (z32, z32, z32, z32))
        pltriton.store(dp_o.at[spin, i0_c, pl.dslice(pt0, 32)], d0)
        pltriton.store(dp_o.at[spin, jnp.int32(1), pl.dslice(pt0, 32)], d1)
        pltriton.store(dp_o.at[spin, jnp.int32(2), pl.dslice(pt0, 32)], d2)
        pltriton.store(dp_o.at[spin, jnp.int32(3), pl.dslice(pt0, 32)], d3)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, 4, tot_pts_pad), jnp.float32),
        grid=(n_spins, n_blks32),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(b32_cb, b32_fo, b32_mc, gidx_flat, p_pad, phi4_32)


def _run_k2_fock_ibp(
    n_spins: int,
    m: int,
    n_t32: int,
    phi4_32: jax.Array,
    f4_sp: jax.Array,
    gidx_flat: jax.Array,
    t32_cb: jax.Array,
    t32_ns: jax.Array,
    t32_nm: jax.Array,
    t32_ti: jax.Array,
    t32_tj: jax.Array,
    t32_p0: jax.Array,
    t32_fi: jax.Array,
    t32_fj: jax.Array,
    dot_prec: str = "highest",
) -> jax.Array:
    """Lower-triangular `32x32x32` exact variational IBP-GGA Fock accumulation (`M + M^T`)."""

    def kernel(phi4_r, f4_r, gi_r, cb_r, ns_r, nm_r, ti_r, tj_r, p0_r, fi_r, fj_r, v_in, v_out):
        i0_c = jnp.int32(0)
        i32_c = jnp.int32(32)
        m_c = jnp.int32(m)

        spin = pl.program_id(0)
        tid = pl.program_id(1)
        cb0 = pltriton.load(cb_r.at[tid])
        ns = pltriton.load(ns_r.at[tid])
        nm = pltriton.load(nm_r.at[tid])
        ti = pltriton.load(ti_r.at[tid])
        tj = pltriton.load(tj_r.at[tid])
        ptb = pltriton.load(p0_r.at[tid])
        fi0 = pltriton.load(fi_r.at[tid])
        fj0 = pltriton.load(fj_r.at[tid])

        gi = pltriton.load(gi_r.at[pl.dslice(fi0, 32)])
        gj = pltriton.load(gi_r.at[pl.dslice(fj0, 32)])

        def bp(s, acc):
            p0 = ptb + s * i32_c
            c_i = cb0 + s * nm + ti
            c_j = cb0 + s * nm + tj

            f0 = pltriton.load(f4_r.at[spin, i0_c, pl.dslice(p0, 32)])[:, None]
            fx = pltriton.load(f4_r.at[spin, jnp.int32(1), pl.dslice(p0, 32)])[:, None]
            fy = pltriton.load(f4_r.at[spin, jnp.int32(2), pl.dslice(p0, 32)])[:, None]
            fz = pltriton.load(f4_r.at[spin, jnp.int32(3), pl.dslice(p0, 32)])[:, None]

            pi4 = pltriton.load(phi4_r.at[c_i, pl.dslice(0, 128), pl.dslice(0, 32)])
            pi, gxi, gyi, gzi = jnp.split(pi4, 4, axis=0)
            pj4 = pltriton.load(phi4_r.at[c_j, pl.dslice(0, 128), pl.dslice(0, 32)])
            pj, gxj, gyj, gzj = jnp.split(pj4, 4, axis=0)

            psi_j = f0 * pj + fx * gxj + fy * gyj + fz * gzj
            psi_i = f0 * pi + fx * gxi + fy * gyi + fz * gzi
            return (
                acc
                + _pallas_dot(pi, psi_j, trans_a=True, dot_prec=dot_prec)
                + _pallas_dot(psi_i, pj, trans_a=True, dot_prec=dot_prec)
            )

        acc = jax.lax.fori_loop(i0_c, ns, bp, jnp.zeros((32, 32), dtype=jnp.float32))
        valid = (gi[:, None] < m_c) & (gj[None, :] < m_c) & (gi[:, None] >= gj[None, :])
        pltriton.atomic_add(v_out, (spin, gi[:, None], gj[None, :]), acc.astype(jnp.float64), mask=valid)

    v_zero = jnp.zeros((n_spins, m + 1, m + 1), dtype=jnp.float64)
    v_ext = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_spins, m + 1, m + 1), jnp.float64),
        grid=(n_spins, n_t32),
        input_output_aliases={11: 0},
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(
        phi4_32, f4_sp, gidx_flat,
        t32_cb, t32_ns, t32_nm, t32_ti, t32_tj, t32_p0, t32_fi, t32_fj,
        v_zero,
    )
    v = v_ext[:, :m, :m]
    tril = jnp.tril(v)
    return tril + jnp.swapaxes(jnp.tril(v, k=-1), -1, -2)


def _run_k_forces_ibp(
    n_spins: int,
    m: int,
    n_ch32: int,
    max_prim: int,
    c32_bid: jax.Array,
    c32_cb: jax.Array,
    c32_fo: jax.Array,
    c32_mc: jax.Array,
    c32_j: jax.Array,
    gidx_flat: jax.Array,
    p_pad: jax.Array,
    f4_sp: jax.Array,
    phi4_32: jax.Array,
    pts_flat: jax.Array,
    ctr_flat: jax.Array,
    exp_flat: jax.Array,
    cof_flat: jax.Array,
    pwr_flat: jax.Array,
    scl_flat: jax.Array,
) -> jax.Array:
    """Exact fixed-grid IBP-GGA XC force accumulation into per-AO `(m, 3)` FP64 (zero stored Hessians!)."""

    def kernel(
        cbid_r, ccb_r, cfo_r, cmc_r, cj_r, gi_r, p_r, f4_r, phi4_r,
        pts_r, ctr_r, exp_r, cof_r, pwr_r, scl_r, fm_in, fm_out,
    ):
        f0_c = jnp.float32(0.0)
        f1_c = jnp.float32(1.0)
        f2_c = jnp.float32(2.0)
        f4_c = jnp.float32(4.0)
        f70_c = jnp.float32(70.0)
        i0_c = jnp.int32(0)
        i1_c = jnp.int32(1)
        i2_c = jnp.int32(2)
        i32_c = jnp.int32(32)
        m_c = jnp.int32(m)

        spin = pl.program_id(0)
        cid32 = pl.program_id(1)
        bid32 = pltriton.load(cbid_r.at[cid32])
        cb = pltriton.load(ccb_r.at[cid32])
        fo = pltriton.load(cfo_r.at[cid32])
        mc = pltriton.load(cmc_r.at[cid32])
        j32 = pltriton.load(cj_r.at[cid32])

        pt0 = bid32 * i32_c
        f_col0 = fo + j32 * i32_c
        gj = pltriton.load(gi_r.at[pl.dslice(f_col0, 32)])

        fr = pltriton.load(f4_r.at[spin, i0_c, pl.dslice(pt0, 32)])[:, None]
        fx = pltriton.load(f4_r.at[spin, i1_c, pl.dslice(pt0, 32)])[:, None]
        fy = pltriton.load(f4_r.at[spin, i2_c, pl.dslice(pt0, 32)])[:, None]
        fz = pltriton.load(f4_r.at[spin, jnp.int32(3), pl.dslice(pt0, 32)])[:, None]

        def body(l_idx, accs):
            v0, vd = accs
            gl = pltriton.load(gi_r.at[pl.dslice(fo + l_idx * i32_c, 32)])
            pt = pltriton.load(p_r.at[spin, gl[:, None], gj[None, :]])
            p4l = pltriton.load(phi4_r.at[cb + l_idx, pl.dslice(0, 128), pl.dslice(0, 32)])
            pl_v, gxl, gyl, gzl = jnp.split(p4l, 4, axis=0)
            v0 = v0 + pltriton.dot(pl_v, pt, precision=jax.lax.Precision.HIGHEST)
            fg_l = fx * gxl + fy * gyl + fz * gzl
            vd = vd + pltriton.dot(fg_l, pt, precision=jax.lax.Precision.HIGHEST)
            return (v0, vd)

        z32x32 = jnp.zeros((32, 32), dtype=jnp.float32)
        v0, vd = jax.lax.fori_loop(i0_c, mc, body, (z32x32, z32x32))

        # Reconstruct exact 2nd derivatives on-the-fly for tile (pt0..+32, f_col0..+32)
        px = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 0])[:, None]
        py = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 1])[:, None]
        pz = pltriton.load(pts_r.at[pl.dslice(pt0, 32), 2])[:, None]
        vx = px - pltriton.load(ctr_r.at[pl.dslice(f_col0, 32), 0])[None, :]
        vy = py - pltriton.load(ctr_r.at[pl.dslice(f_col0, 32), 1])[None, :]
        vz = pz - pltriton.load(ctr_r.at[pl.dslice(f_col0, 32), 2])[None, :]
        d2 = vx * vx + vy * vy + vz * vz

        t = jnp.zeros((32, 32), dtype=jnp.float32)
        tg = jnp.zeros((32, 32), dtype=jnp.float32)
        th = jnp.zeros((32, 32), dtype=jnp.float32)
        for p in range(max_prim):
            ep = pltriton.load(exp_r.at[pl.dslice(f_col0, 32), p])[None, :]
            cp = pltriton.load(cof_r.at[pl.dslice(f_col0, 32), p])[None, :]
            expon = d2 * ep
            t0 = jnp.where(expon <= f70_c, cp * jnp.exp(-jnp.minimum(expon, f70_c)), f0_c)
            t = t + t0
            tg = tg + ep * t0
            th = th + (ep * ep) * t0

        lx = pltriton.load(pwr_r.at[pl.dslice(f_col0, 32), 0])[None, :]
        ly = pltriton.load(pwr_r.at[pl.dslice(f_col0, 32), 1])[None, :]
        lz = pltriton.load(pwr_r.at[pl.dslice(f_col0, 32), 2])[None, :]
        eta = pltriton.load(scl_r.at[pl.dslice(f_col0, 32)])[None, :]

        px_p = jnp.where(lx == i0_c, f1_c, jnp.where(lx == i1_c, vx, vx * vx))
        dx_p = jnp.where(lx == i1_c, f1_c, jnp.where(lx == i2_c, f2_c * vx, f0_c))
        d2x = jnp.where(lx == i2_c, f2_c, f0_c)
        py_p = jnp.where(ly == i0_c, f1_c, jnp.where(ly == i1_c, vy, vy * vy))
        dy_p = jnp.where(ly == i1_c, f1_c, jnp.where(ly == i2_c, f2_c * vy, f0_c))
        d2y = jnp.where(ly == i2_c, f2_c, f0_c)
        pz_p = jnp.where(lz == i0_c, f1_c, jnp.where(lz == i1_c, vz, vz * vz))
        dz_p = jnp.where(lz == i1_c, f1_c, jnp.where(lz == i2_c, f2_c * vz, f0_c))
        d2z = jnp.where(lz == i2_c, f2_c, f0_c)

        hxx = eta * (py_p * pz_p) * (d2x * t - f2_c * (f2_c * vx * dx_p + px_p) * tg + f4_c * vx * vx * px_p * th)
        hyy = eta * (px_p * pz_p) * (d2y * t - f2_c * (f2_c * vy * dy_p + py_p) * tg + f4_c * vy * vy * py_p * th)
        hzz = eta * (px_p * py_p) * (d2z * t - f2_c * (f2_c * vz * dz_p + pz_p) * tg + f4_c * vz * vz * pz_p * th)
        hxy = eta * pz_p * (dx_p * dy_p * t - f2_c * (vx * px_p * dy_p + vy * dx_p * py_p) * tg + f4_c * vx * vy * px_p * py_p * th)
        hxz = eta * py_p * (dx_p * dz_p * t - f2_c * (vx * px_p * dz_p + vz * dx_p * pz_p) * tg + f4_c * vx * vz * px_p * pz_p * th)
        hyz = eta * px_p * (dy_p * dz_p * t - f2_c * (vy * py_p * dz_p + vz * dy_p * pz_p) * tg + f4_c * vy * vz * py_p * pz_p * th)

        gx = pltriton.load(phi4_r.at[cid32, pl.dslice(32, 32), pl.dslice(0, 32)]).astype(jnp.float64)
        gy = pltriton.load(phi4_r.at[cid32, pl.dslice(64, 32), pl.dslice(0, 32)]).astype(jnp.float64)
        gz = pltriton.load(phi4_r.at[cid32, pl.dslice(96, 32), pl.dslice(0, 32)]).astype(jnp.float64)

        cg = (-2.0) * (fr * v0 + vd).astype(jnp.float64)
        v0_m2 = (-2.0) * v0.astype(jnp.float64)
        fx64, fy64, fz64 = fx.astype(jnp.float64), fy.astype(jnp.float64), fz.astype(jnp.float64)
        tx = cg * gx + v0_m2 * (fx64 * hxx.astype(jnp.float64) + fy64 * hxy.astype(jnp.float64) + fz64 * hxz.astype(jnp.float64))
        ty = cg * gy + v0_m2 * (fx64 * hxy.astype(jnp.float64) + fy64 * hyy.astype(jnp.float64) + fz64 * hyz.astype(jnp.float64))
        tz = cg * gz + v0_m2 * (fx64 * hxz.astype(jnp.float64) + fy64 * hyz.astype(jnp.float64) + fz64 * hzz.astype(jnp.float64))

        valid = gj < m_c
        pltriton.atomic_add(fm_out, (gj, i0_c), jnp.sum(tx, axis=0), mask=valid)
        pltriton.atomic_add(fm_out, (gj, i1_c), jnp.sum(ty, axis=0), mask=valid)
        pltriton.atomic_add(fm_out, (gj, i2_c), jnp.sum(tz, axis=0), mask=valid)

    fm_zero = jnp.zeros((m + 1, 3), dtype=jnp.float64)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m + 1, 3), jnp.float64),
        grid=(n_spins, n_ch32),
        input_output_aliases={15: 0},
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(
        c32_bid, c32_cb, c32_fo, c32_mc, c32_j, gidx_flat, p_pad, f4_sp, phi4_32,
        pts_flat, ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat, fm_zero,
    )[:m]


@partial(
    jax.jit,
    static_argnames=(
        "ibp_fn", "is_open", "need_fock", "need_energy", "use_mo_path",
        "m", "tot_pts_pad", "n_blks32", "n_t32",
        "nco_a", "nco_b", "k_tot", "dot_prec",
    ),
)
def _eval_pallas_xc_ibp_jit(
    ibp_fn: _XCPointwiseFn,
    is_open: bool,
    need_fock: bool,
    need_energy: bool,
    use_mo_path: bool,
    m: int,
    tot_pts_pad: int,
    n_blks32: int,
    n_t32: int,
    nco_a: int,
    nco_b: int,
    k_tot: int,
    dot_prec: str,
    w_flat: jax.Array,
    gidx_flat: jax.Array,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc: jax.Array,
    t32_cb: jax.Array,
    t32_ns: jax.Array,
    t32_nm: jax.Array,
    t32_ti: jax.Array,
    t32_tj: jax.Array,
    t32_p0: jax.Array,
    t32_fi: jax.Array,
    t32_fj: jax.Array,
    phi4_32: jax.Array,
    fa_in: jax.Array,
    fb_in: jax.Array | None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    n_spins = 2 if is_open else 1
    if (not need_fock) and (not need_energy):
        return jnp.asarray(0.0, dtype=jnp.float64), None, None

    if use_mo_path:
        n_k64 = k_tot // 64
        c_pad = _pad_mo_coeffs(m, nco_a, nco_b, k_tot, fa_in, fb_in)
        dpk = _run_k1a_mo_ibp(
            is_open, nco_a, nco_b, k_tot, tot_pts_pad, n_k64, n_blks32,
            phi4_32, b32_cb, b32_fo, b32_mc, gidx_flat, c_pad, dot_prec=dot_prec,
        )
        dp = jnp.sum(dpk, axis=1)
    else:
        p_pad = _pad_ao_density(m, fa_in, fb_in)
        dp = _run_k1_ao_ibp(
            n_spins, tot_pts_pad, n_blks32,
            b32_cb, b32_fo, b32_mc, gidx_flat, p_pad, phi4_32, dot_prec=dot_prec,
        )

    if not is_open:
        e_dens, v_rho, fg_vec = ibp_fn(dp[0, 0], 2.0 * dp[0, 1:4])
        e_tot = (
            jnp.sum(w_flat.astype(jnp.float64) * e_dens.astype(jnp.float64))
            if need_energy
            else jnp.asarray(0.0, dtype=jnp.float64)
        )
        if not need_fock:
            return e_tot, None, None
        f0 = (0.5 * w_flat * v_rho).astype(jnp.float32)
        fg = (w_flat[None, :] * fg_vec).astype(jnp.float32)
        f4_sp = jnp.concatenate([f0[None, :], fg], axis=0)[None, :, :]
        v_mat = _run_k2_fock_ibp(
            1, m, n_t32, phi4_32, f4_sp, gidx_flat,
            t32_cb, t32_ns, t32_nm, t32_ti, t32_tj, t32_p0, t32_fi, t32_fj, dot_prec=dot_prec,
        )
        return e_tot, v_mat[0], None

    e_dens, va, vb, fga_vec, fgb_vec = ibp_fn(dp[0, 0], 2.0 * dp[0, 1:4], dp[1, 0], 2.0 * dp[1, 1:4])
    e_tot = (
        jnp.sum(w_flat.astype(jnp.float64) * e_dens.astype(jnp.float64))
        if need_energy
        else jnp.asarray(0.0, dtype=jnp.float64)
    )
    if not need_fock:
        return e_tot, None, None
    f4_a = jnp.concatenate([(0.5 * w_flat * va).astype(jnp.float32)[None, :], (w_flat[None, :] * fga_vec).astype(jnp.float32)], axis=0)
    f4_b = jnp.concatenate([(0.5 * w_flat * vb).astype(jnp.float32)[None, :], (w_flat[None, :] * fgb_vec).astype(jnp.float32)], axis=0)
    f4_sp = jnp.stack([f4_a, f4_b], axis=0)
    v_ab = _run_k2_fock_ibp(
        2, m, n_t32, phi4_32, f4_sp, gidx_flat,
        t32_cb, t32_ns, t32_nm, t32_ti, t32_tj, t32_p0, t32_fi, t32_fj, dot_prec=dot_prec,
    )
    return e_tot, v_ab[0], v_ab[1]


@partial(
    jax.jit,
    static_argnames=("ibp_fn", "is_open", "m", "tot_pts_pad", "n_blks32", "n_ch32", "max_prim"),
)
def _eval_pallas_forces_ibp_jit(
    ibp_fn: _XCPointwiseFn,
    is_open: bool,
    m: int,
    tot_pts_pad: int,
    n_blks32: int,
    n_ch32: int,
    max_prim: int,
    w_flat: jax.Array,
    gidx_flat: jax.Array,
    b32_cb: jax.Array,
    b32_fo: jax.Array,
    b32_mc: jax.Array,
    c32_bid: jax.Array,
    c32_cb: jax.Array,
    c32_fo: jax.Array,
    c32_mc: jax.Array,
    c32_j: jax.Array,
    phi4_32: jax.Array,
    pts_flat: jax.Array,
    ctr_flat: jax.Array,
    exp_flat: jax.Array,
    cof_flat: jax.Array,
    pwr_flat: jax.Array,
    scl_flat: jax.Array,
    rho_a: jax.Array,
    rho_b: jax.Array | None,
) -> jax.Array:
    n_spins = 2 if is_open else 1
    p_pad = _pad_ao_density(m, rho_a, rho_b)
    dp = _run_k1_ao_ibp(
        n_spins, tot_pts_pad, n_blks32,
        b32_cb, b32_fo, b32_mc, gidx_flat, p_pad, phi4_32,
    )
    if not is_open:
        _, v_rho, fg_vec = ibp_fn(dp[0, 0], 2.0 * dp[0, 1:4])
        f4_sp = jnp.concatenate([(w_flat * v_rho).astype(jnp.float32)[None, :], (w_flat[None, :] * fg_vec).astype(jnp.float32)], axis=0)[None, :, :]
    else:
        _, va, vb, fga_vec, fgb_vec = ibp_fn(dp[0, 0], 2.0 * dp[0, 1:4], dp[1, 0], 2.0 * dp[1, 1:4])
        f4_a = jnp.concatenate([(w_flat * va).astype(jnp.float32)[None, :], (w_flat[None, :] * fga_vec).astype(jnp.float32)], axis=0)
        f4_b = jnp.concatenate([(w_flat * vb).astype(jnp.float32)[None, :], (w_flat[None, :] * fgb_vec).astype(jnp.float32)], axis=0)
        f4_sp = jnp.stack([f4_a, f4_b], axis=0)
    return _run_k_forces_ibp(
        n_spins, m, n_ch32, max_prim,
        c32_bid, c32_cb, c32_fo, c32_mc, c32_j,
        gidx_flat, p_pad, f4_sp, phi4_32,
        pts_flat, ctr_flat, exp_flat, cof_flat, pwr_flat, scl_flat,
    )


def evaluate_pallas_xc_closed(
    pdata: PallasSparseXCData,
    pbe_closed_fn: _PBEClosedFn,
    rho_ao: jax.Array | np.ndarray,
    need_fock: bool = True,
    need_energy: bool = True,
    mo_occ: jax.Array | np.ndarray | None = None,
    dot_prec: str = "highest",
    ibp_closed_fn: _IBPClosedFn | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """Evaluate closed-shell PBE XC energy and Fock contribution using Pallas kernels."""
    has_mo = mo_occ is not None and mo_occ.shape[1] > 0
    if has_mo:
        assert mo_occ is not None
        nco_a = int(mo_occ.shape[1])
        ao_cost = (1.5 if pdata.ibp_mode else 4.0) * pdata.mean_m_eff
        mo_cost = (4.0 if pdata.ibp_mode else 5.0) * nco_a
        use_mo_path = (ao_cost > 1.3 * mo_cost) or (rho_ao is None)
    else:
        nco_a = 0
        use_mo_path = False

    if use_mo_path:
        assert mo_occ is not None
        k_tot = max(64, ((nco_a + 63) // 64) * 64)
        fa_in = jnp.asarray(mo_occ)
    else:
        nco_a = 0
        k_tot = 0
        fa_in = jnp.asarray(rho_ao)

    if pdata.ibp_mode:
        assert ibp_closed_fn is not None
        assert pdata.t32_cb is not None and pdata.t32_ns is not None and pdata.t32_nm is not None
        assert pdata.t32_ti is not None and pdata.t32_tj is not None and pdata.t32_p0 is not None
        assert pdata.t32_fi is not None and pdata.t32_fj is not None
        e_tot, v_xc, _ = _eval_pallas_xc_ibp_jit(
            ibp_closed_fn,
            False,
            need_fock,
            need_energy,
            use_mo_path,
            pdata.m,
            pdata.tot_pts_pad,
            pdata.n_blks32,
            pdata.n_t32,
            nco_a,
            0,
            k_tot,
            dot_prec,
            pdata.w_flat,
            pdata.gidx_flat,
            pdata.b32_cb,
            pdata.b32_fo,
            pdata.b32_mc,
            pdata.t32_cb,
            pdata.t32_ns,
            pdata.t32_nm,
            pdata.t32_ti,
            pdata.t32_tj,
            pdata.t32_p0,
            pdata.t32_fi,
            pdata.t32_fj,
            pdata.phi4_32,
            fa_in,
            None,
        )
        return e_tot, v_xc

    assert pdata.phi_64 is not None and pdata.h_64 is not None
    e_tot, v_xc, _ = _eval_pallas_xc_jit(
        pbe_closed_fn,
        False,
        need_fock,
        need_energy,
        use_mo_path,
        pdata.m,
        pdata.tot_pts_pad,
        pdata.n_blks32,
        pdata.n_blks64,
        pdata.n_t64,
        nco_a,
        0,
        k_tot,
        dot_prec,
        pdata.w_flat,
        pdata.gidx_flat,
        pdata.b32_cb,
        pdata.b32_fo,
        pdata.b32_mc,
        pdata.b32_cb64,
        pdata.b32_hp,
        pdata.b64_cb,
        pdata.b64_fo,
        pdata.b64_mc,
        pdata.t64_cb,
        pdata.t64_ns,
        pdata.t64_nm,
        pdata.t64_ti,
        pdata.t64_tj,
        pdata.t64_p0,
        pdata.t64_fi,
        pdata.t64_fj,
        pdata.phi4_32,
        pdata.phi_64,
        *pdata.h_64,
        fa_in,
        None,
    )
    return e_tot, v_xc


def evaluate_pallas_xc_open(
    pdata: PallasSparseXCData,
    pbe_open_fn: _PBEOpenFn,
    rho_a: jax.Array | np.ndarray,
    rho_b: jax.Array | np.ndarray,
    need_fock: bool = True,
    need_energy: bool = True,
    mo_occ_a: jax.Array | np.ndarray | None = None,
    mo_occ_b: jax.Array | np.ndarray | None = None,
    dot_prec: str = "highest",
    ibp_open_fn: _IBPOpenFn | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Evaluate open-shell PBE XC energy and Fock contributions using Pallas kernels."""
    has_mo = (
        mo_occ_a is not None
        and mo_occ_b is not None
        and mo_occ_a.shape[1] > 0
        and mo_occ_b.shape[1] > 0
    )
    if has_mo:
        assert mo_occ_a is not None and mo_occ_b is not None
        nco_a = int(mo_occ_a.shape[1])
        nco_b = int(mo_occ_b.shape[1])
        ao_cost = (3.0 if pdata.ibp_mode else 8.0) * pdata.mean_m_eff
        mo_cost = (4.0 if pdata.ibp_mode else 5.0) * (nco_a + nco_b)
        use_mo_path = (ao_cost > 1.3 * mo_cost) or (rho_a is None) or (rho_b is None)
    else:
        nco_a = 0
        nco_b = 0
        use_mo_path = False

    if use_mo_path:
        assert mo_occ_a is not None and mo_occ_b is not None
        k_tot = max(64, ((nco_a + nco_b + 63) // 64) * 64)
        fa_in = jnp.asarray(mo_occ_a)
        fb_in = jnp.asarray(mo_occ_b)
    else:
        nco_a = 0
        nco_b = 0
        k_tot = 0
        fa_in = jnp.asarray(rho_a)
        fb_in = jnp.asarray(rho_b)

    if pdata.ibp_mode:
        assert ibp_open_fn is not None
        assert pdata.t32_cb is not None and pdata.t32_ns is not None and pdata.t32_nm is not None
        assert pdata.t32_ti is not None and pdata.t32_tj is not None and pdata.t32_p0 is not None
        assert pdata.t32_fi is not None and pdata.t32_fj is not None
        return _eval_pallas_xc_ibp_jit(
            ibp_open_fn,
            True,
            need_fock,
            need_energy,
            use_mo_path,
            pdata.m,
            pdata.tot_pts_pad,
            pdata.n_blks32,
            pdata.n_t32,
            nco_a,
            nco_b,
            k_tot,
            dot_prec,
            pdata.w_flat,
            pdata.gidx_flat,
            pdata.b32_cb,
            pdata.b32_fo,
            pdata.b32_mc,
            pdata.t32_cb,
            pdata.t32_ns,
            pdata.t32_nm,
            pdata.t32_ti,
            pdata.t32_tj,
            pdata.t32_p0,
            pdata.t32_fi,
            pdata.t32_fj,
            pdata.phi4_32,
            fa_in,
            fb_in,
        )

    assert pdata.phi_64 is not None and pdata.h_64 is not None
    return _eval_pallas_xc_jit(
        pbe_open_fn,
        True,
        need_fock,
        need_energy,
        use_mo_path,
        pdata.m,
        pdata.tot_pts_pad,
        pdata.n_blks32,
        pdata.n_blks64,
        pdata.n_t64,
        nco_a,
        nco_b,
        k_tot,
        dot_prec,
        pdata.w_flat,
        pdata.gidx_flat,
        pdata.b32_cb,
        pdata.b32_fo,
        pdata.b32_mc,
        pdata.b32_cb64,
        pdata.b32_hp,
        pdata.b64_cb,
        pdata.b64_fo,
        pdata.b64_mc,
        pdata.t64_cb,
        pdata.t64_ns,
        pdata.t64_nm,
        pdata.t64_ti,
        pdata.t64_tj,
        pdata.t64_p0,
        pdata.t64_fi,
        pdata.t64_fj,
        pdata.phi4_32,
        pdata.phi_64,
        *pdata.h_64,
        fa_in,
        fb_in,
    )


def evaluate_pallas_xc_forces(
    pdata: PallasSparseXCData,
    pbe_fn: _XCPointwiseFn,
    rho_a: jax.Array,
    rho_b: jax.Array | None = None,
    ibp_fn: _XCPointwiseFn | None = None,
) -> jax.Array:
    """Evaluate per-AO fixed-grid XC energy gradients `(M, 3)` in FP64 via Pallas."""
    if pdata.ibp_mode:
        assert ibp_fn is not None
        assert (
            pdata.pts_flat is not None
            and pdata.ctr_flat is not None
            and pdata.exp_flat is not None
            and pdata.cof_flat is not None
            and pdata.pwr_flat is not None
            and pdata.scl_flat is not None
        )
        return _eval_pallas_forces_ibp_jit(
            ibp_fn,
            rho_b is not None,
            pdata.m,
            pdata.tot_pts_pad,
            pdata.n_blks32,
            pdata.n_ch32,
            pdata.max_prim,
            pdata.w_flat,
            pdata.gidx_flat,
            pdata.b32_cb,
            pdata.b32_fo,
            pdata.b32_mc,
            pdata.c32_bid,
            pdata.c32_cb,
            pdata.c32_fo,
            pdata.c32_mc,
            pdata.c32_j,
            pdata.phi4_32,
            pdata.pts_flat,
            pdata.ctr_flat,
            pdata.exp_flat,
            pdata.cof_flat,
            pdata.pwr_flat,
            pdata.scl_flat,
            rho_a,
            rho_b,
        )
    assert pdata.h_64 is not None
    return _eval_pallas_forces_jit(
        pbe_fn,
        rho_b is not None,
        pdata.m,
        pdata.tot_pts_pad,
        pdata.n_blks32,
        pdata.n_ch32,
        pdata.w_flat,
        pdata.gidx_flat,
        pdata.b32_cb,
        pdata.b32_fo,
        pdata.b32_mc,
        pdata.b32_cb64,
        pdata.b32_hp,
        pdata.c32_bid,
        pdata.c32_cb,
        pdata.c32_fo,
        pdata.c32_mc,
        pdata.c32_j,
        pdata.phi4_32,
        *pdata.h_64,
        rho_a,
        rho_b,
    )
