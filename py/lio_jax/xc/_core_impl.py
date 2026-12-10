"""Multi-Tier Hybrid L2-Eager & Pallas Block-Sparse GPU XC Engine (`g2g/`).

Three-tier hardware-aware execution architecture:
  1. Tier-1 Eager Basis Cache (`<= 768 MiB`): for small/medium molecules & RT-TDDFT
     (`00_agua`, `01_OxyMol`, `02_Fe3H2O6`, `05_TDDFTField`, `06_QMinPcharges`,
     `07_TDDFTHCL`, `11_LinearSearchRho`, `14_Moviedens`, `16_AoD_test`), precomputes
     `(phi4, hess1, hess2)` ONCE on GPU and evaluates XC via zero-atomic `cuBLAS`
     (zero `lax.scan` when `n_pts <= 8192`, zero per-step basis reconstruction
     across 100,000+ TD steps!).
  2. Tier-2 Unified Pallas Triton Block-Sparse Cache (`xc_pallas.py`): for large
     sparse QM & QM/MM systems (`03_fosfatoQMMM`, `13_Heme`, `15_TrpDFTD`),
     packs all `GridGroup`s into `(64, 64)` / `(32, 32)` block-sparse tiles and runs
     FP32-exact (`Precision.HIGHEST`) Pallas Triton kernels at ~21 TFLOP/s, falling
     back to `hybrid` (`PointGroup`-pruned Sparse + Core) on CPU or huge FP64 grids.
  3. Exact White-Bird / Perdew Euler-Lagrange GGA potential (`pbeCS`, `pbeOS_main`, `gcorc`)
     using density Laplacians & Hessians, plus occupied-MO (`C_occ`) FLOP reduction.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.backends.cuda_ffi import cuda_ffi_available, flat_grid_basis_cuda
from lio_jax.core.basis import BasisSetData, cartesian_axial_scale
from lio_jax.core.constants import ANG_DEG, BOHR, CARTESIAN_POWERS, INV_SQRT3
from lio_jax.grid import (
    NR2T_TABLE,
    NRT_TABLE,
    RM2T_ANGSTROM,
    GridGroup,
    compute_becke_weight_gradient,
)
from lio_jax.xc.lebedev import build_lebedev_grid
from lio_jax.xc_pallas import (
    PallasSparseXCData,
    build_pallas_sparse_data,
    can_use_pallas_sparse,
    evaluate_pallas_xc_closed,
    evaluate_pallas_xc_forces,
    evaluate_pallas_xc_open,
)


SCAN_BLOCK_PTS: int = 8192
SINGLE_BLOCK_MAX_PTS: int = 16384
SPARSE_TILE_PTS: int = 2048
M_SPARSE_CAP: int = 256
S_SPARSE_CAP: int = 128

MAX_EAGER_BASIS_BYTES: int = 768 * 1024 * 1024        # 768 MiB eager basis cache cap
MAX_EAGER_SINGLE_BYTES: int = 400 * 1024 * 1024       # 400 MiB single-block (zero-scan) eager cap
MAX_RADIAL_CACHE_BYTES: int = int(1.5 * 1024 * 1024 * 1024)  # 1.5 GiB radial cache cap
FLAT_GPU_BECKE_MAX_ATOMS: int = 64
FLAT_GPU_SUB_BLK: int = 2048


@dataclass
class SparseXCTier:
    """One `PointGroup`-pruned sparse tile tier (`m_cap` functions, `s_cap` shells)."""

    m_cap: int
    points: jax.Array            # (n_sp, P_sp, 3)
    weights: jax.Array           # (n_sp, P_sp)
    sh_centers: jax.Array        # (n_sp, s_cap, 3)
    rad: jax.Array | None        # (n_sp, 3, P_sp, s_cap) or None (streaming)
    sh_exps: jax.Array | None    # (n_sp, s_cap, K) when rad is None
    sh_coefs: jax.Array | None   # (n_sp, s_cap, K) when rad is None
    func_loc_sh: jax.Array       # (n_sp, m_cap) int32 in [0, s_cap)
    func_powers: jax.Array       # (n_sp, m_cap, 3) int32 in {0, 1, 2}
    func_scales: jax.Array       # (n_sp, m_cap) dtype (0.0 on padded cols)
    func_gidx: jax.Array         # (n_sp, m_cap) int32 unique in [0, M + m_cap)


@dataclass
class XCCache:
    """Device-resident multi-tier XC quadrature & basis cache."""

    m: int
    iexch: int
    normalize: bool
    dtype: jnp.dtype
    mode: str  # "empty" | "eager_single" | "eager_scan" | "pallas_sparse" | "hybrid"

    # Dense / core block arrays (kept for backward compatibility & core sphere groups)
    points: jax.Array          # (n_core_blocks, P_core, 3)
    weights: jax.Array         # (n_core_blocks, P_core)
    s_centers: jax.Array       # (N_s, 3)
    s_exps: jax.Array          # (N_s, K)
    s_coefs: jax.Array         # (N_s, K)
    p_centers: jax.Array       # (N_p, 3)
    p_exps: jax.Array          # (N_p, K)
    p_coefs: jax.Array         # (N_p, K)
    d_centers: jax.Array       # (N_d, 3)
    d_exps: jax.Array          # (N_d, K)
    d_coefs: jax.Array         # (N_d, K)
    rad_s: jax.Array | None = None
    rad_p: jax.Array | None = None
    rad_d: jax.Array | None = None

    # Tier-1 Eager basis arrays
    eager_phi4: jax.Array | None = None   # (4, P, M) or (n_blk, 4, P, M)
    eager_hess1: jax.Array | None = None  # (3, P, M) or (n_blk, 3, P, M)
    eager_hess2: jax.Array | None = None  # (3, P, M) or (n_blk, 3, P, M)
    eager_weights: jax.Array | None = None  # (P,) or (n_blk, P)

    # Tier-2 `PointGroup`-pruned sparse tiers (`M_cap=256`, `M_cap=768`)
    sparse_tiers: tuple[SparseXCTier, ...] = ()

    # Tier-2 Unified Pallas Triton Block-Sparse Cache
    pallas_data: PallasSparseXCData | None = None

    # Range-separated / global hybrid exchange parameters (0.0 = pure PBE fast path)
    omega_rs: float = 0.0
    hf_alpha: float = 0.0
    hf_beta: float = 0.0

    def sync_tensors(self) -> tuple[Any, ...]:
        base = (
            self.points,
            self.rad_s,
            self.rad_p,
            self.rad_d,
            self.eager_phi4,
            *(t.rad if t.rad is not None else t.points for t in self.sparse_tiers),
        )
        if self.pallas_data is not None:
            return base + self.pallas_data.sync_tensors()
        return base


# ---------------------------------------------------------------------------
# Radial Contraction `(t, t_g, t_h)` & Polynomial Cartesian Reconstruction
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("dtype",))
def _compute_radial_block(
    dtype: jnp.dtype,
    points: jax.Array,      # (P, 3)
    sh_centers: jax.Array,  # (S, 3)
    sh_exps: jax.Array,     # (S, K)
    sh_coefs: jax.Array,    # (S, K)
) -> jax.Array:
    """Compute radial shell scalars `[t, tg, th]` of shape `(3, P, S)` for one block of points."""
    v = points[:, None, :] - sh_centers[None, :, :]
    d2 = jnp.sum(v * v, axis=-1)
    expon = d2[:, :, None] * sh_exps[None, :, :]
    valid = expon <= jnp.asarray(70.0, dtype=dtype)
    safe_expon = jnp.minimum(expon, jnp.asarray(70.0, dtype=dtype))
    t0 = jnp.where(valid, sh_coefs[None, :, :] * jnp.exp(-safe_expon), jnp.zeros_like(safe_expon))

    t = jnp.sum(t0, axis=-1)
    tg = jnp.sum(sh_exps[None, :, :] * t0, axis=-1)
    th = jnp.sum((sh_exps * sh_exps)[None, :, :] * t0, axis=-1)
    return jnp.stack([t, tg, th], axis=0)


def _reconstruct_l_shells(
    l_val: int,
    normalize: bool,
    dtype: jnp.dtype,
    points: jax.Array,
    sh_centers: jax.Array,
    rad3: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Reconstruct `phi4 (4, P, S*deg)`, `hess1 (3, P, S*deg)`, `hess2 (3, P, S*deg)` from `[t, tg, th]`."""
    v = points[:, None, :] - sh_centers[None, :, :]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    vx2, vy2, vz2 = vx * vx, vy * vy, vz * vz
    t, tg, th = rad3[0], rad3[1], rad3[2]

    two = jnp.asarray(2.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    six = jnp.asarray(6.0, dtype=dtype)
    ten = jnp.asarray(10.0, dtype=dtype)

    if l_val == 0:
        phi = t[..., None]
        gx = (-two * tg * vx)[..., None]
        gy = (-two * tg * vy)[..., None]
        gz = (-two * tg * vz)[..., None]
        hxx = (four * th * vx2 - two * tg)[..., None]
        hyy = (four * th * vy2 - two * tg)[..., None]
        hzz = (four * th * vz2 - two * tg)[..., None]
        hxy = (four * th * vx * vy)[..., None]
        hxz = (four * th * vx * vz)[..., None]
        hyz = (four * th * vy * vz)[..., None]

    elif l_val == 1:
        phi = jnp.stack([vx * t, vy * t, vz * t], axis=-1)
        gx = jnp.stack([t - two * tg * vx2, -two * tg * vx * vy, -two * tg * vx * vz], axis=-1)
        gy = jnp.stack([-two * tg * vy * vx, t - two * tg * vy2, -two * tg * vy * vz], axis=-1)
        gz = jnp.stack([-two * tg * vz * vx, -two * tg * vz * vy, t - two * tg * vz2], axis=-1)

        hxx = jnp.stack([
            four * th * vx2 * vx - six * tg * vx,
            four * th * vx2 * vy - two * tg * vy,
            four * th * vx2 * vz - two * tg * vz,
        ], axis=-1)
        hyy = jnp.stack([
            four * th * vy2 * vx - two * tg * vx,
            four * th * vy2 * vy - six * tg * vy,
            four * th * vy2 * vz - two * tg * vz,
        ], axis=-1)
        hzz = jnp.stack([
            four * th * vz2 * vx - two * tg * vx,
            four * th * vz2 * vy - two * tg * vy,
            four * th * vz2 * vz - six * tg * vz,
        ], axis=-1)
        hxy = jnp.stack([
            four * th * vx2 * vy - two * tg * vy,
            four * th * vx * vy2 - two * tg * vx,
            four * th * vx * vy * vz,
        ], axis=-1)
        hxz = jnp.stack([
            four * th * vx2 * vz - two * tg * vz,
            four * th * vx * vy * vz,
            four * th * vx * vz2 - two * tg * vx,
        ], axis=-1)
        hyz = jnp.stack([
            four * th * vx * vy * vz,
            four * th * vy2 * vz - two * tg * vz,
            four * th * vy * vz2 - two * tg * vy,
        ], axis=-1)

    elif l_val == 2:
        eta = jnp.asarray(INV_SQRT3 if normalize else 1.0, dtype=dtype)
        vxy = vx * vy
        vxz = vx * vz
        vyz = vy * vz

        phi = jnp.stack([
            eta * t * vx2, t * vxy, eta * t * vy2, t * vxz, t * vyz, eta * t * vz2,
        ], axis=-1)
        gx = jnp.stack([
            eta * (two * vx * t - two * tg * vx2 * vx),
            vy * t - two * tg * vx2 * vy,
            eta * (-two * tg * vx * vy2),
            vz * t - two * tg * vx2 * vz,
            -two * tg * vx * vyz,
            eta * (-two * tg * vx * vz2),
        ], axis=-1)
        gy = jnp.stack([
            eta * (-two * tg * vy * vx2),
            vx * t - two * tg * vy2 * vx,
            eta * (two * vy * t - two * tg * vy2 * vy),
            -two * tg * vy * vxz,
            vz * t - two * tg * vy2 * vz,
            eta * (-two * tg * vy * vz2),
        ], axis=-1)
        gz = jnp.stack([
            eta * (-two * tg * vz * vx2),
            -two * tg * vz * vxy,
            eta * (-two * tg * vz * vy2),
            vx * t - two * tg * vz2 * vx,
            vy * t - two * tg * vz2 * vy,
            eta * (two * vz * t - two * tg * vz2 * vz),
        ], axis=-1)

        hxx = jnp.stack([
            eta * (four * th * vx2 * vx2 - ten * tg * vx2 + two * t),
            four * th * vx2 * vxy - six * tg * vxy,
            eta * (four * th * vx2 * vy2 - two * tg * vy2),
            four * th * vx2 * vxz - six * tg * vxz,
            four * th * vx2 * vyz - two * tg * vyz,
            eta * (four * th * vx2 * vz2 - two * tg * vz2),
        ], axis=-1)
        hyy = jnp.stack([
            eta * (four * th * vy2 * vx2 - two * tg * vx2),
            four * th * vy2 * vxy - six * tg * vxy,
            eta * (four * th * vy2 * vy2 - ten * tg * vy2 + two * t),
            four * th * vy2 * vxz - two * tg * vxz,
            four * th * vy2 * vyz - six * tg * vyz,
            eta * (four * th * vy2 * vz2 - two * tg * vz2),
        ], axis=-1)
        hzz = jnp.stack([
            eta * (four * th * vz2 * vx2 - two * tg * vx2),
            four * th * vz2 * vxy - two * tg * vxy,
            eta * (four * th * vz2 * vy2 - two * tg * vy2),
            four * th * vz2 * vxz - six * tg * vxz,
            four * th * vz2 * vyz - six * tg * vyz,
            eta * (four * th * vz2 * vz2 - ten * tg * vz2 + two * t),
        ], axis=-1)

        hxy = jnp.stack([
            eta * (four * th * vx2 * vxy - four * tg * vxy),
            four * th * vx2 * vy2 - two * (vx2 + vy2) * tg + t,
            eta * (four * th * vy2 * vxy - four * tg * vxy),
            four * th * vx2 * vyz - two * vyz * tg,
            four * th * vy2 * vxz - two * vxz * tg,
            eta * (four * th * vxy * vz2),
        ], axis=-1)
        hxz = jnp.stack([
            eta * (four * th * vx2 * vxz - four * tg * vxz),
            four * th * vx2 * vyz - two * vyz * tg,
            eta * (four * th * vxz * vy2),
            four * th * vx2 * vz2 - two * (vx2 + vz2) * tg + t,
            four * th * vz2 * vxy - two * vxy * tg,
            eta * (four * th * vz2 * vxz - four * tg * vxz),
        ], axis=-1)
        hyz = jnp.stack([
            eta * (four * th * vyz * vx2),
            four * th * vy2 * vxz - two * vxz * tg,
            eta * (four * th * vy2 * vyz - four * tg * vyz),
            four * th * vz2 * vxy - two * vxy * tg,
            four * th * vy2 * vz2 - two * (vy2 + vz2) * tg + t,
            eta * (four * th * vz2 * vyz - four * tg * vyz),
        ], axis=-1)

    elif l_val == 3:
        pows3 = jnp.asarray(CARTESIAN_POWERS[3], dtype=jnp.int32)
        scls3 = jnp.asarray(
            [cartesian_axial_scale(p) if normalize else 1.0 for p in CARTESIAN_POWERS[3]],
            dtype=dtype,
        )
        one = jnp.asarray(1.0, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        three = jnp.asarray(3.0, dtype=dtype)

        def _p1d(lv_arr: jax.Array, vf: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            l0 = (lv_arr == 0)[None, None, :]
            l1 = (lv_arr == 1)[None, None, :]
            l2 = (lv_arr == 2)[None, None, :]
            l3 = (lv_arr == 3)[None, None, :]
            vv = vf[..., None]
            pf = jnp.where(l0, one, jnp.where(l1, vv, jnp.where(l2, vv * vv, vv * vv * vv)))
            df = jnp.where(l1, one, jnp.where(l2, two * vv, jnp.where(l3, three * vv * vv, zero)))
            d2f = jnp.where(l2, two, jnp.where(l3, six * vv, zero))
            return pf, df, d2f

        px, dx, d2x = _p1d(pows3[:, 0], vx)
        py, dy, d2y = _p1d(pows3[:, 1], vy)
        pz, dz, d2z = _p1d(pows3[:, 2], vz)
        eta3 = scls3[None, None, :]
        t3, tg3, th3 = t[..., None], tg[..., None], th[..., None]
        vx3, vy3, vz3 = vx[..., None], vy[..., None], vz[..., None]

        phi = eta3 * px * py * pz * t3
        gx = eta3 * (py * pz) * (dx * t3 - two * vx3 * px * tg3)
        gy = eta3 * (px * pz) * (dy * t3 - two * vy3 * py * tg3)
        gz = eta3 * (px * py) * (dz * t3 - two * vz3 * pz * tg3)
        hxx = eta3 * (py * pz) * (d2x * t3 - two * (two * vx3 * dx + px) * tg3 + four * vx3 * vx3 * px * th3)
        hyy = eta3 * (px * pz) * (d2y * t3 - two * (two * vy3 * dy + py) * tg3 + four * vy3 * vy3 * py * th3)
        hzz = eta3 * (px * py) * (d2z * t3 - two * (two * vz3 * dz + pz) * tg3 + four * vz3 * vz3 * pz * th3)
        hxy = eta3 * pz * (dx * dy * t3 - two * (vx3 * px * dy + vy3 * dx * py) * tg3 + four * vx3 * vy3 * px * py * th3)
        hxz = eta3 * py * (dx * dz * t3 - two * (vx3 * px * dz + vz3 * dx * pz) * tg3 + four * vx3 * vz3 * px * pz * th3)
        hyz = eta3 * px * (dy * dz * t3 - two * (vy3 * py * dz + vz3 * dy * pz) * tg3 + four * vy3 * vz3 * py * pz * th3)

    else:
        raise ValueError(f"Unsupported l_val={l_val} in _reconstruct_l_shells")

    p_len = points.shape[0]
    m_len = sh_centers.shape[0] * ANG_DEG[l_val]
    phi4 = jnp.stack([
        phi.reshape(p_len, m_len),
        gx.reshape(p_len, m_len),
        gy.reshape(p_len, m_len),
        gz.reshape(p_len, m_len),
    ], axis=0)
    hess1 = jnp.stack([
        hxx.reshape(p_len, m_len),
        hyy.reshape(p_len, m_len),
        hzz.reshape(p_len, m_len),
    ], axis=0)
    hess2 = jnp.stack([
        hxy.reshape(p_len, m_len),
        hxz.reshape(p_len, m_len),
        hyz.reshape(p_len, m_len),
    ], axis=0)
    return phi4, hess1, hess2


def _reconstruct_all_basis_block(
    normalize: bool,
    dtype: jnp.dtype,
    points: jax.Array,
    s_ctr: jax.Array, rad_s: jax.Array,
    p_ctr: jax.Array, rad_p: jax.Array,
    d_ctr: jax.Array, rad_d: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    p4_list = []
    h1_list = []
    h2_list = []
    for lv, ctr, rad in ((0, s_ctr, rad_s), (1, p_ctr, rad_p), (2, d_ctr, rad_d)):
        if ctr.shape[0] > 0:
            p4, h1, h2 = _reconstruct_l_shells(lv, normalize, dtype, points, ctr, rad)
            p4_list.append(p4)
            h1_list.append(h1)
            h2_list.append(h2)
    return (
        jnp.concatenate(p4_list, axis=-1),
        jnp.concatenate(h1_list, axis=-1),
        jnp.concatenate(h2_list, axis=-1),
    )


def _reconstruct_sparse_tile(
    dtype: jnp.dtype,
    pts_c: jax.Array,       # (P_sp, 3)
    sh_ctr_c: jax.Array,    # (S_sp, 3)
    rad_c: jax.Array,       # (3, P_sp, S_sp)
    loc_sh: jax.Array,      # (M_sp,) int32
    powers: jax.Array,      # (M_sp, 3) int32
    scales: jax.Array,      # (M_sp,) dtype (0.0 for padded columns)
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Branchless unified `(s, p, d)` polynomial reconstruction for `M_SPARSE = 256` pruned tiles."""
    v_sh = pts_c[:, None, :] - sh_ctr_c[None, :, :]
    vx_f = v_sh[:, loc_sh, 0]
    vy_f = v_sh[:, loc_sh, 1]
    vz_f = v_sh[:, loc_sh, 2]
    t_f = rad_c[0, :, :][:, loc_sh]
    tg_f = rad_c[1, :, :][:, loc_sh]
    th_f = rad_c[2, :, :][:, loc_sh]

    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    six = jnp.asarray(6.0, dtype=dtype)

    def _pow_1d(l_vec: jax.Array, vf: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        l0 = (l_vec == 0)[None, :]
        l1 = (l_vec == 1)[None, :]
        l2 = (l_vec == 2)[None, :]
        l3 = (l_vec == 3)[None, :]
        pf = jnp.where(l0, one, jnp.where(l1, vf, jnp.where(l2, vf * vf, vf * vf * vf)))
        df = jnp.where(l1, one, jnp.where(l2, two * vf, jnp.where(l3, three * vf * vf, zero)))
        d2f = jnp.where(l2, two, jnp.where(l3, six * vf, zero))
        return pf, df, d2f

    px, dx, d2x = _pow_1d(powers[:, 0], vx_f)
    py, dy, d2y = _pow_1d(powers[:, 1], vy_f)
    pz, dz, d2z = _pow_1d(powers[:, 2], vz_f)
    eta = scales[None, :]

    phi = eta * px * py * pz * t_f
    gx = eta * (py * pz) * (dx * t_f - two * vx_f * px * tg_f)
    gy = eta * (px * pz) * (dy * t_f - two * vy_f * py * tg_f)
    gz = eta * (px * py) * (dz * t_f - two * vz_f * pz * tg_f)

    hxx = eta * (py * pz) * (d2x * t_f - two * (two * vx_f * dx + px) * tg_f + four * vx_f * vx_f * px * th_f)
    hyy = eta * (px * pz) * (d2y * t_f - two * (two * vy_f * dy + py) * tg_f + four * vy_f * vy_f * py * th_f)
    hzz = eta * (px * py) * (d2z * t_f - two * (two * vz_f * dz + pz) * tg_f + four * vz_f * vz_f * pz * th_f)

    hxy = eta * pz * (dx * dy * t_f - two * (vx_f * px * dy + vy_f * dx * py) * tg_f + four * vx_f * vy_f * px * py * th_f)
    hxz = eta * py * (dx * dz * t_f - two * (vx_f * px * dz + vz_f * dx * pz) * tg_f + four * vx_f * vz_f * px * pz * th_f)
    hyz = eta * px * (dy * dz * t_f - two * (vy_f * py * dz + vz_f * dy * pz) * tg_f + four * vy_f * vz_f * py * pz * th_f)

    return (
        jnp.stack([phi, gx, gy, gz], axis=0),
        jnp.stack([hxx, hyy, hzz], axis=0),
        jnp.stack([hxy, hxz, hyz], axis=0),
    )


@partial(jax.jit, static_argnames=("dtype",))
def _precompute_all_radial_blocks(
    dtype: jnp.dtype,
    points_blocks: jax.Array,
    sh_centers: jax.Array,
    sh_exps: jax.Array,
    sh_coefs: jax.Array,
) -> jax.Array:
    """Precompute `(n_blocks, 3, P, S)` radial contractions `[t, tg, th]` on GPU."""
    return jax.lax.map(
        lambda pts: _compute_radial_block(dtype, pts, sh_centers, sh_exps, sh_coefs),
        points_blocks,
    )


@partial(jax.jit, static_argnames=("dtype",))
def _precompute_sparse_radial_tiles(
    dtype: jnp.dtype,
    sp_points: jax.Array,      # (n_sp, P_sp, 3)
    sp_sh_centers: jax.Array,  # (n_sp, S_sp, 3)
    sp_sh_exps: jax.Array,     # (n_sp, S_sp, K)
    sp_sh_coefs: jax.Array,    # (n_sp, S_sp, K)
) -> jax.Array:
    """Precompute `(n_sp, 3, P_sp, S_sp)` radial contractions for pruned `PointGroup` tiles."""
    return jax.lax.map(
        lambda xs: _compute_radial_block(dtype, xs[0], xs[1], xs[2], xs[3]),
        (sp_points, sp_sh_centers, sp_sh_exps, sp_sh_coefs),
    )


@partial(jax.jit, static_argnames=("normalize", "dtype"))
def _precompute_eager_basis_blocks(
    normalize: bool,
    dtype: jnp.dtype,
    pts_blocks: jax.Array,
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Eagerly materialize `(phi4, hess1, hess2)` on GPU once for Tier-1 systems."""
    def _one_blk(pts_c: jax.Array):
        rs = _compute_radial_block(dtype, pts_c, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rp = _compute_radial_block(dtype, pts_c, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rd = _compute_radial_block(dtype, pts_c, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        return _reconstruct_all_basis_block(normalize, dtype, pts_c, s_ctr, rs, p_ctr, rp, d_ctr, rd)

    return jax.lax.map(_one_blk, pts_blocks)


@partial(jax.jit, static_argnames=("normalize", "dtype"))
def _precompute_eager_basis_blocks_f(
    normalize: bool,
    dtype: jnp.dtype,
    pts_blocks: jax.Array,
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array,
    f_ctr: jax.Array, f_exp: jax.Array, f_cof: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Eagerly materialize `(phi4, hess1, hess2)` including `l = 3` f-shells."""
    def _one_blk(pts_c: jax.Array):
        rs = _compute_radial_block(dtype, pts_c, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rp = _compute_radial_block(dtype, pts_c, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rd = _compute_radial_block(dtype, pts_c, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rf = _compute_radial_block(dtype, pts_c, f_ctr, f_exp, f_cof)
        p4_spd, h1_spd, h2_spd = _reconstruct_all_basis_block(normalize, dtype, pts_c, s_ctr, rs, p_ctr, rp, d_ctr, rd)
        p4_f, h1_f, h2_f = _reconstruct_l_shells(3, normalize, dtype, pts_c, f_ctr, rf)
        return (
            jnp.concatenate([p4_spd, p4_f], axis=-1),
            jnp.concatenate([h1_spd, h1_f], axis=-1),
            jnp.concatenate([h2_spd, h2_f], axis=-1),
        )

    return jax.lax.map(_one_blk, pts_blocks)


def _pack_sparse_groups(
    sparse_groups: list[GridGroup],
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    normalize: bool,
    dtype: jnp.dtype,
    np_dtype: type,
    *,
    tile_pts: int = SPARSE_TILE_PTS,
    m_cap: int = M_SPARSE_CAP,
    s_cap: int = S_SPARSE_CAP,
    cache_rad: bool = True,
    max_rad_bytes: int | None = None,
) -> SparseXCTier:
    """Greedily pack spatially adjacent `sparse_groups` into `(P=tile_pts, M=m_cap, S=s_cap)` tiles."""
    pieces: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for g in sparse_groups:
        n_g = len(g.points)
        if n_g == 0 or len(g.func_indices) == 0:
            continue
        for s0 in range(0, n_g, tile_pts):
            s1 = min(s0 + tile_pts, n_g)
            pieces.append((
                g.points[s0:s1].astype(np_dtype),
                g.weights[s0:s1].astype(np_dtype),
                g.shell_indices,
                g.func_indices,
            ))

    tiles: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    cur_pts: list[np.ndarray] = []
    cur_w: list[np.ndarray] = []
    cur_npts = 0
    cur_sh = np.empty(0, dtype=np.int32)
    cur_fn = np.empty(0, dtype=np.int32)

    for pts_p, w_p, sh_p, fn_p in pieces:
        np_p = len(pts_p)
        if cur_npts == 0:
            cur_pts = [pts_p]
            cur_w = [w_p]
            cur_npts = np_p
            cur_sh = sh_p
            cur_fn = fn_p
            continue

        if cur_npts + np_p <= tile_pts:
            u_sh = np.union1d(cur_sh, sh_p)
            if len(u_sh) <= s_cap:
                u_fn = np.union1d(cur_fn, fn_p)
                if len(u_fn) <= m_cap:
                    cur_pts.append(pts_p)
                    cur_w.append(w_p)
                    cur_npts += np_p
                    cur_sh = u_sh
                    cur_fn = u_fn
                    continue

        tiles.append((np.concatenate(cur_pts, axis=0), np.concatenate(cur_w, axis=0), cur_sh, cur_fn))
        cur_pts = [pts_p]
        cur_w = [w_p]
        cur_npts = np_p
        cur_sh = sh_p
        cur_fn = fn_p

    if cur_npts > 0:
        tiles.append((np.concatenate(cur_pts, axis=0), np.concatenate(cur_w, axis=0), cur_sh, cur_fn))

    n_tiles = len(tiles)
    m = ao_basis.num_functions
    max_prim = ao_basis.shell_exps.shape[1]
    all_sh_centers = rqm[ao_basis.shell_atom].astype(np_dtype)
    all_sh_exps = ao_basis.shell_exps.astype(np_dtype)
    all_sh_coefs = ao_basis.shell_coefs.astype(np_dtype)

    sp_pts_np = np.zeros((n_tiles, tile_pts, 3), dtype=np_dtype)
    sp_w_np = np.zeros((n_tiles, tile_pts), dtype=np_dtype)
    sp_ctr_np = np.zeros((n_tiles, s_cap, 3), dtype=np_dtype)
    sp_exp_np = np.ones((n_tiles, s_cap, max_prim), dtype=np_dtype)
    sp_cof_np = np.zeros((n_tiles, s_cap, max_prim), dtype=np_dtype)
    sp_loc_sh_np = np.zeros((n_tiles, m_cap), dtype=np.int32)
    sp_powers_np = np.zeros((n_tiles, m_cap, 3), dtype=np.int32)
    sp_scales_np = np.zeros((n_tiles, m_cap), dtype=np_dtype)
    sp_gidx_np = np.broadcast_to(m + np.arange(m_cap, dtype=np.int32)[None, :], (n_tiles, m_cap)).copy()

    for t_idx, (pts_t, w_t, sh_t, fn_t) in enumerate(tiles):
        n_p = len(pts_t)
        n_s = len(sh_t)
        n_f = len(fn_t)
        sp_pts_np[t_idx, :n_p] = pts_t
        sp_w_np[t_idx, :n_p] = w_t
        sp_ctr_np[t_idx, :n_s] = all_sh_centers[sh_t]
        sp_exp_np[t_idx, :n_s] = all_sh_exps[sh_t]
        sp_cof_np[t_idx, :n_s] = all_sh_coefs[sh_t]

        f_shells = ao_basis.func_shell[fn_t]
        sp_loc_sh_np[t_idx, :n_f] = np.searchsorted(sh_t, f_shells).astype(np.int32)
        sp_powers_np[t_idx, :n_f] = ao_basis.func_powers[fn_t]
        sp_scales_np[t_idx, :n_f] = (
            ao_basis.func_axial_scale[fn_t].astype(np_dtype) if normalize else 1.0
        )
        sp_gidx_np[t_idx, :n_f] = fn_t

    sp_pts_j = jnp.asarray(sp_pts_np, dtype=dtype)
    sp_w_j = jnp.asarray(sp_w_np, dtype=dtype)
    sp_ctr_j = jnp.asarray(sp_ctr_np, dtype=dtype)
    sp_exp_j = jnp.asarray(sp_exp_np, dtype=dtype)
    sp_cof_j = jnp.asarray(sp_cof_np, dtype=dtype)
    actual_rad_bytes = n_tiles * 3 * tile_pts * s_cap * np.dtype(np_dtype).itemsize
    do_cache_rad = cache_rad and (max_rad_bytes is None or actual_rad_bytes <= max_rad_bytes)
    if do_cache_rad:
        sp_rad_j: jax.Array | None = _precompute_sparse_radial_tiles(
            dtype, sp_pts_j, sp_ctr_j, sp_exp_j, sp_cof_j
        )
        sp_exp_out: jax.Array | None = None
        sp_cof_out: jax.Array | None = None
    else:
        sp_rad_j = None
        sp_exp_out = sp_exp_j
        sp_cof_out = sp_cof_j

    return SparseXCTier(
        m_cap=m_cap,
        points=sp_pts_j,
        weights=sp_w_j,
        sh_centers=sp_ctr_j,
        rad=sp_rad_j,
        sh_exps=sp_exp_out,
        sh_coefs=sp_cof_out,
        func_loc_sh=jnp.asarray(sp_loc_sh_np, dtype=jnp.int32),
        func_powers=jnp.asarray(sp_powers_np, dtype=jnp.int32),
        func_scales=jnp.asarray(sp_scales_np, dtype=dtype),
        func_gidx=jnp.asarray(sp_gidx_np, dtype=jnp.int32),
    )


def build_xc_cache(
    groups: list[GridGroup],
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    iexch: int = 9,
    normalize: bool = True,
    use_float32: bool = True,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
    force_ibp: bool = False,
) -> XCCache:
    """Build hardware-optimal Tier-1 (Eager L2/VRAM) or Tier-2 (Sparse+Core) `XCCache`."""
    rs_kw = {"omega_rs": float(omega_rs), "hf_alpha": float(hf_alpha), "hf_beta": float(hf_beta)}
    m = ao_basis.num_functions
    dtype = jnp.float32 if use_float32 else jnp.float64
    np_dtype = np.float32 if use_float32 else np.float64
    elem_bytes = 4 if use_float32 else 8

    sh_centers = rqm[ao_basis.shell_atom].astype(np_dtype)

    def _slice_l(lv: int) -> tuple[jax.Array, jax.Array, jax.Array]:
        idx = np.where(ao_basis.shell_l == lv)[0]
        return (
            jnp.asarray(sh_centers[idx], dtype=dtype),
            jnp.asarray(ao_basis.shell_exps[idx].astype(np_dtype), dtype=dtype),
            jnp.asarray(ao_basis.shell_coefs[idx].astype(np_dtype), dtype=dtype),
        )

    s_ctr, s_exp, s_cof = _slice_l(0)
    p_ctr, p_exp, p_cof = _slice_l(1)
    d_ctr, d_exp, d_cof = _slice_l(2)
    has_f_shells = ao_basis.max_l >= 3
    f_ctr, f_exp, f_cof = _slice_l(3) if has_f_shells else (d_ctr[:0], d_exp[:0], d_cof[:0])

    total_pts = sum(len(g.points) for g in groups)
    if total_pts == 0:
        empty_pts = jnp.zeros((0, SCAN_BLOCK_PTS, 3), dtype=dtype)
        empty_w = jnp.zeros((0, SCAN_BLOCK_PTS), dtype=dtype)
        return XCCache(
            m=m, iexch=iexch, normalize=normalize, dtype=dtype, mode="empty",
            points=empty_pts, weights=empty_w,
            s_centers=s_ctr, s_exps=s_exp, s_coefs=s_cof,
            p_centers=p_ctr, p_exps=p_exp, p_coefs=p_cof,
            d_centers=d_ctr, d_exps=d_exp, d_coefs=d_cof,
            **rs_kw,
        )

    # Check Tier-1 Eager Basis Cache (`<= 400 MiB`): zero per-step basis reconstruction!
    if total_pts <= SINGLE_BLOCK_MAX_PTS:
        blk_pts = min(SINGLE_BLOCK_MAX_PTS, max(2048, ((total_pts + 2047) // 2048) * 2048))
        n_eager_blocks = 1
    else:
        blk_pts = SCAN_BLOCK_PTS
        n_eager_raw = (total_pts + SCAN_BLOCK_PTS - 1) // SCAN_BLOCK_PTS
        blk_step = 2 if n_eager_raw <= 16 else (4 if n_eager_raw <= 32 else 8)
        n_eager_blocks = ((n_eager_raw + blk_step - 1) // blk_step) * blk_step

    eager_bytes = n_eager_blocks * blk_pts * 10 * m * elem_bytes
    if eager_bytes <= MAX_EAGER_BASIS_BYTES:
        all_pts = np.concatenate([g.points for g in groups], axis=0).astype(np_dtype)
        all_w = np.concatenate([g.weights for g in groups], axis=0).astype(np_dtype)
        pad = n_eager_blocks * blk_pts - total_pts
        if pad > 0:
            all_pts = np.pad(all_pts, ((0, pad), (0, 0)), constant_values=0.0)
            all_w = np.pad(all_w, (0, pad), constant_values=0.0)

        pts_blocks = jnp.asarray(all_pts.reshape((n_eager_blocks, blk_pts, 3)), dtype=dtype)
        w_blocks = jnp.asarray(all_w.reshape((n_eager_blocks, blk_pts)), dtype=dtype)
        if has_f_shells:
            e_p4, e_h1, e_h2 = _precompute_eager_basis_blocks_f(
                normalize, dtype, pts_blocks,
                s_ctr, s_exp, s_cof,
                p_ctr, p_exp, p_cof,
                d_ctr, d_exp, d_cof,
                f_ctr, f_exp, f_cof,
            )
        else:
            e_p4, e_h1, e_h2 = _precompute_eager_basis_blocks(
                normalize, dtype, pts_blocks,
                s_ctr, s_exp, s_cof,
                p_ctr, p_exp, p_cof,
                d_ctr, d_exp, d_cof,
            )
        if n_eager_blocks == 1:
            return XCCache(
                m=m, iexch=iexch, normalize=normalize, dtype=dtype, mode="eager_single",
                points=pts_blocks, weights=w_blocks,
                s_centers=s_ctr, s_exps=s_exp, s_coefs=s_cof,
                p_centers=p_ctr, p_exps=p_exp, p_coefs=p_cof,
                d_centers=d_ctr, d_exps=d_exp, d_coefs=d_cof,
                eager_phi4=e_p4[0],
                eager_hess1=e_h1[0],
                eager_hess2=e_h2[0],
                eager_weights=w_blocks[0],
                **rs_kw,
            )
        return XCCache(
            m=m, iexch=iexch, normalize=normalize, dtype=dtype, mode="eager_scan",
            points=pts_blocks, weights=w_blocks,
            s_centers=s_ctr, s_exps=s_exp, s_coefs=s_cof,
            p_centers=p_ctr, p_exps=p_exp, p_coefs=p_cof,
            d_centers=d_ctr, d_exps=d_exp, d_coefs=d_cof,
            eager_phi4=e_p4,
            eager_hess1=e_h1,
            eager_hess2=e_h2,
            eager_weights=w_blocks,
            **rs_kw,
        )

    if (not has_f_shells) and can_use_pallas_sparse(groups, use_float32, allow_ibp=True):
        p_data = build_pallas_sparse_data(groups, ao_basis, rqm, normalize=normalize, force_ibp=force_ibp)
        empty_pts = jnp.zeros((0, SCAN_BLOCK_PTS, 3), dtype=dtype)
        empty_w = jnp.zeros((0, SCAN_BLOCK_PTS), dtype=dtype)
        return XCCache(
            m=m, iexch=iexch, normalize=normalize, dtype=dtype, mode="pallas_sparse",
            points=empty_pts, weights=empty_w,
            s_centers=s_ctr, s_exps=s_exp, s_coefs=s_cof,
            p_centers=p_ctr, p_exps=p_exp, p_coefs=p_cof,
            d_centers=d_ctr, d_exps=d_exp, d_coefs=d_cof,
            pallas_data=p_data,
            **rs_kw,
        )

    # Tier-2 Hybrid `PointGroup`-Pruned Multi-Tier Sparse (`M_cap=256`, `768`, `1280`) + Core Dense (`M`) Cache!
    sparse_groups_1: list[GridGroup] = []
    sparse_groups_2: list[GridGroup] = []
    sparse_groups_3: list[GridGroup] = []
    core_groups: list[GridGroup] = []
    m_cap2, s_cap2, tile_pts2 = 768, 384, 1024
    m_cap3, s_cap3, tile_pts3 = 1280, 640, 512
    if m > M_SPARSE_CAP:
        for g in groups:
            if len(g.func_indices) == 0:
                continue
            if len(g.func_indices) <= M_SPARSE_CAP and len(g.shell_indices) <= S_SPARSE_CAP:
                sparse_groups_1.append(g)
            elif m >= 1024 and len(g.func_indices) <= m_cap2 and len(g.shell_indices) <= s_cap2:
                sparse_groups_2.append(g)
            elif m >= 2048 and len(g.func_indices) <= m_cap3 and len(g.shell_indices) <= s_cap3:
                sparse_groups_3.append(g)
            else:
                core_groups.append(g)
    else:
        core_groups = [g for g in groups if len(g.func_indices) > 0]

    sparse_tiers_list: list[SparseXCTier] = []
    rem_rad_bytes = 2_200_000_000 if m <= 4000 else 0
    for grp_list, t_pts, m_c, s_c in (
        (sparse_groups_1, SPARSE_TILE_PTS, M_SPARSE_CAP, S_SPARSE_CAP),
        (sparse_groups_2, tile_pts2, m_cap2, s_cap2),
        (sparse_groups_3, tile_pts3, m_cap3, s_cap3),
    ):
        if not grp_list:
            continue
        est_pts = sum(len(g.points) for g in grp_list)
        est_tiles = max(1, (est_pts + t_pts - 1) // t_pts)
        est_rad_bytes = est_tiles * 3 * t_pts * s_c * elem_bytes
        can_cache_rad = est_rad_bytes <= rem_rad_bytes
        tier = _pack_sparse_groups(
            grp_list, ao_basis, rqm, normalize, dtype, np_dtype,
            tile_pts=t_pts, m_cap=m_c, s_cap=s_c, cache_rad=can_cache_rad,
            max_rad_bytes=rem_rad_bytes,
        )
        if can_cache_rad and tier.rad is not None:
            rem_rad_bytes -= int(tier.rad.size) * elem_bytes
        sparse_tiers_list.append(tier)

    if core_groups and has_f_shells:
        m_cap_f = max(m, 32)
        s_cap_f = max(ao_basis.num_shells, 16)
        t_pts_f = 512 if m_cap_f <= 512 else 256
        sparse_tiers_list.append(
            _pack_sparse_groups(
                core_groups, ao_basis, rqm, normalize, dtype, np_dtype,
                tile_pts=t_pts_f, m_cap=m_cap_f, s_cap=s_cap_f, cache_rad=False,
            )
        )
        core_groups = []

    if core_groups:
        core_pts = np.concatenate([g.points for g in core_groups], axis=0).astype(np_dtype)
        core_w = np.concatenate([g.weights for g in core_groups], axis=0).astype(np_dtype)
        core_blk_pts = SCAN_BLOCK_PTS
        while core_blk_pts > 256 and (core_blk_pts * m * 10 * elem_bytes > 128 * 1024 * 1024):
            core_blk_pts //= 2
        rem = len(core_pts) % core_blk_pts
        if rem != 0:
            pad = core_blk_pts - rem
            core_pts = np.pad(core_pts, ((0, pad), (0, 0)), constant_values=0.0)
            core_w = np.pad(core_w, (0, pad), constant_values=0.0)
        n_core_blocks = len(core_pts) // core_blk_pts
        pts_blocks = jnp.asarray(core_pts.reshape((n_core_blocks, core_blk_pts, 3)), dtype=dtype)
        w_blocks = jnp.asarray(core_w.reshape((n_core_blocks, core_blk_pts)), dtype=dtype)

        est_bytes = n_core_blocks * 3 * core_blk_pts * ao_basis.num_shells * elem_bytes
        if est_bytes <= MAX_RADIAL_CACHE_BYTES:
            rad_s = (
                _precompute_all_radial_blocks(dtype, pts_blocks, s_ctr, s_exp, s_cof)
                if s_ctr.shape[0] > 0
                else jnp.zeros((n_core_blocks, 3, core_blk_pts, 0), dtype=dtype)
            )
            rad_p = (
                _precompute_all_radial_blocks(dtype, pts_blocks, p_ctr, p_exp, p_cof)
                if p_ctr.shape[0] > 0
                else jnp.zeros((n_core_blocks, 3, core_blk_pts, 0), dtype=dtype)
            )
            rad_d = (
                _precompute_all_radial_blocks(dtype, pts_blocks, d_ctr, d_exp, d_cof)
                if d_ctr.shape[0] > 0
                else jnp.zeros((n_core_blocks, 3, core_blk_pts, 0), dtype=dtype)
            )
        else:
            rad_s = rad_p = rad_d = None
    else:
        pts_blocks = jnp.zeros((0, SCAN_BLOCK_PTS, 3), dtype=dtype)
        w_blocks = jnp.zeros((0, SCAN_BLOCK_PTS), dtype=dtype)
        rad_s = rad_p = rad_d = None

    return XCCache(
        m=m,
        iexch=iexch,
        normalize=normalize,
        dtype=dtype,
        mode="hybrid",
        points=pts_blocks,
        weights=w_blocks,
        s_centers=s_ctr, s_exps=s_exp, s_coefs=s_cof,
        p_centers=p_ctr, p_exps=p_exp, p_coefs=p_cof,
        d_centers=d_ctr, d_exps=d_exp, d_coefs=d_cof,
        rad_s=rad_s, rad_p=rad_p, rad_d=rad_d,
        sparse_tiers=tuple(sparse_tiers_list),
        **rs_kw,
    )


# ---------------------------------------------------------------------------
# Pure-GPU Fused Flat Atomic Grid + Becke + Tier-1 Eager XC Cache (Zero Octree)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _FlatGridTemplate:
    """Static device-resident radial x Lebedev atomic template cached per `(iz, igrid, ao_basis)`."""

    n_raw: int
    n_pts_pad: int
    n_sub: int
    use_single: bool
    n_scan_blk: int
    rel_pts: jax.Array       # (n_sub, 2048, 3)
    w0_quad: jax.Array       # (n_sub, 2048)
    home_atom: jax.Array     # (n_sub, 2048) int32
    a_ij: jax.Array          # (natom, natom)
    atom_max_rad: jax.Array  # (natom,)
    sh_atom_s: jax.Array
    s_exps: jax.Array
    s_coefs: jax.Array
    sh_atom_p: jax.Array
    p_exps: jax.Array
    p_coefs: jax.Array
    sh_atom_d: jax.Array
    d_exps: jax.Array
    d_coefs: jax.Array
    # Flat shell/function metadata for single-launch native CUDA FFI kernel
    rel_pts_flat: jax.Array    # (n_pts_pad, 3)
    w0_quad_flat: jax.Array    # (n_pts_pad,)
    home_atom_flat: jax.Array  # (n_pts_pad,) int32
    sh_atom_all: jax.Array     # (n_shells,) int32
    sh_nprim_all: jax.Array    # (n_shells,) int32
    sh_exps_all: jax.Array     # (n_shells, max_prim)
    sh_coefs_all: jax.Array    # (n_shells, max_prim)
    fn_shell_all: jax.Array    # (M,) int32
    fn_l_all: jax.Array        # (M,) int32
    fn_comp_all: jax.Array     # (M,) int32


_FLAT_GRID_CACHE: dict[tuple[tuple[int, ...], int, int, int, bool], tuple[BasisSetData, _FlatGridTemplate]] = {}


def _flat_grid_raw_count(iz: np.ndarray, igrid: int) -> int:
    if igrid == 0:
        n_ang = 50
        shells = [NRT_TABLE[int(z)] for z in iz]
    elif igrid == 1:
        n_ang = 116
        shells = [NR2T_TABLE[int(z)] for z in iz]
    elif igrid == 2:
        n_ang = 194
        shells = [NR2T_TABLE[int(z)] for z in iz]
    elif igrid == 3:
        n_ang = 194
        shells = [2 * NR2T_TABLE[int(z)] for z in iz]
    elif igrid == 4:
        n_ang = 194
        shells = [4 * NR2T_TABLE[int(z)] for z in iz]
    else:
        return 0
    return int(sum(shells) * n_ang)


def can_use_flat_gpu_xc_cache(
    iz: np.ndarray,
    ao_basis: BasisSetData,
    igrid: int,
    use_float32: bool,
    *,
    exact_xc_grid_grad: bool = False,
) -> bool:
    """Return True when the pure-GPU fused flat grid + Becke + Tier-1 Eager XC builder applies."""
    if exact_xc_grid_grad or ao_basis.max_l > 2 or igrid not in (0, 1, 2, 3, 4):
        return False
    natom = len(iz)
    if natom == 0 or natom > FLAT_GPU_BECKE_MAX_ATOMS:
        return False
    devs = jax.devices()
    if not (devs and devs[0].platform == "gpu"):
        return False
    n_raw = _flat_grid_raw_count(iz, igrid)
    if n_raw <= 0:
        return False
    n_pts_pad = ((n_raw + FLAT_GPU_SUB_BLK - 1) // FLAT_GPU_SUB_BLK) * FLAT_GPU_SUB_BLK
    elem_bytes = 4 if use_float32 else 8
    eager_bytes = n_pts_pad * 10 * ao_basis.num_functions * elem_bytes
    return eager_bytes <= MAX_EAGER_BASIS_BYTES


def _get_flat_grid_template(
    iz: np.ndarray,
    ao_basis: BasisSetData,
    igrid: int,
    max_function_exponent: int,
    use_float32: bool,
) -> _FlatGridTemplate:
    key = (tuple(int(z) for z in iz), int(igrid), int(max_function_exponent), id(ao_basis), bool(use_float32))
    cached = _FLAT_GRID_CACHE.get(key)
    if cached is not None and cached[0] is ao_basis:
        return cached[1]

    dtype = jnp.float32 if use_float32 else jnp.float64
    np_dtype = np.float32 if use_float32 else np.float64
    elem_bytes = 4 if use_float32 else 8

    if igrid == 0:
        n_ang = 50
        shells_per_atom = np.array([NRT_TABLE[int(z)] for z in iz], dtype=np.int32)
        rm_scale = 1.0
    elif igrid == 1:
        n_ang = 116
        shells_per_atom = np.array([NR2T_TABLE[int(z)] for z in iz], dtype=np.int32)
        rm_scale = 1.0
    elif igrid == 2:
        n_ang = 194
        shells_per_atom = np.array([NR2T_TABLE[int(z)] for z in iz], dtype=np.int32)
        rm_scale = 1.0
    elif igrid == 3:
        n_ang = 194
        shells_per_atom = np.array([2 * NR2T_TABLE[int(z)] for z in iz], dtype=np.int32)
        rm_scale = 0.5
    elif igrid == 4:
        n_ang = 194
        shells_per_atom = np.array([4 * NR2T_TABLE[int(z)] for z in iz], dtype=np.int32)
        rm_scale = 0.25
    else:
        raise ValueError(f"Unsupported igrid={igrid}")

    rm_atom = np.array([RM2T_ANGSTROM[int(z)] / (2.0 * BOHR) for z in iz], dtype=np.float64) * rm_scale
    e_ang, w_ang = build_lebedev_grid(n_ang)

    elem_min_exp: dict[int, float] = {}
    for s in range(ao_basis.num_shells):
        z_s = int(iz[ao_basis.shell_atom[s]])
        s_min = float(np.min(ao_basis.shell_exps[s, : ao_basis.shell_nprim[s]]))
        elem_min_exp[z_s] = min(elem_min_exp.get(z_s, float("inf")), s_min)
    atom_max_rad = np.array(
        [2.0 * math.sqrt(max_function_exponent / elem_min_exp[int(z)]) for z in iz],
        dtype=np_dtype,
    )

    rel_parts: list[np.ndarray] = []
    w0_parts: list[np.ndarray] = []
    home_parts: list[np.ndarray] = []
    for a in range(len(iz)):
        nr = int(shells_per_atom[a])
        rm = float(rm_atom[a])
        idx = np.arange(nr, dtype=np.int32)
        t0 = math.pi / (nr + 1)
        t1 = t0 * (idx + 1)
        x_r = np.cos(t1)
        w_r = t0 * np.abs(np.sin(t1))
        r1 = rm * (1.0 + x_r) / (1.0 - x_r)
        wrad = w_r * (r1 * r1) * rm * 2.0 / ((1.0 - x_r) ** 2)
        rel_parts.append((r1[:, None, None] * e_ang[None, :, :]).reshape(-1, 3))
        w0_parts.append((wrad[:, None] * w_ang[None, :]).reshape(-1))
        home_parts.append(np.full(nr * n_ang, a, dtype=np.int32))

    rel_all = np.concatenate(rel_parts, axis=0)
    w0_all = np.concatenate(w0_parts, axis=0)
    home_all = np.concatenate(home_parts, axis=0)
    n_raw = len(rel_all)

    n_pts_sub = ((n_raw + FLAT_GPU_SUB_BLK - 1) // FLAT_GPU_SUB_BLK) * FLAT_GPU_SUB_BLK
    eager_bytes_single = n_pts_sub * 10 * ao_basis.num_functions * elem_bytes
    use_single = eager_bytes_single <= MAX_EAGER_SINGLE_BYTES
    if use_single:
        n_pts_pad = n_pts_sub
        n_scan_blk = 1
    else:
        n_scan_blk = (n_raw + SCAN_BLOCK_PTS - 1) // SCAN_BLOCK_PTS
        n_pts_pad = n_scan_blk * SCAN_BLOCK_PTS
    n_sub = n_pts_pad // FLAT_GPU_SUB_BLK

    pad = n_pts_pad - n_raw
    if pad > 0:
        rel_all = np.pad(rel_all, ((0, pad), (0, 0)), constant_values=0.0)
        w0_all = np.pad(w0_all, (0, pad), constant_values=0.0)
        home_all = np.pad(home_all, (0, pad), constant_values=0)

    rm_dt = rm_atom.astype(np_dtype)
    chi = rm_dt[:, None] / rm_dt[None, :]
    u_ij = (chi - np_dtype(1.0)) / (chi + np_dtype(1.0))
    a_ij = u_ij / (u_ij * u_ij - np_dtype(1.0))

    def _slice_meta(lv: int) -> tuple[jax.Array, jax.Array, jax.Array]:
        idx = np.where(ao_basis.shell_l == lv)[0]
        return (
            jnp.asarray(ao_basis.shell_atom[idx], dtype=jnp.int32),
            jnp.asarray(ao_basis.shell_exps[idx].astype(np_dtype), dtype=dtype),
            jnp.asarray(ao_basis.shell_coefs[idx].astype(np_dtype), dtype=dtype),
        )

    sh_s, s_exp, s_cof = _slice_meta(0)
    sh_p, p_exp, p_cof = _slice_meta(1)
    sh_d, d_exp, d_cof = _slice_meta(2)

    fn_comp_np = np.zeros(ao_basis.num_functions, dtype=np.int32)
    for s_idx in range(ao_basis.num_shells):
        f0 = int(ao_basis.shell_func_start[s_idx])
        deg = ANG_DEG[int(ao_basis.shell_l[s_idx])]
        for comp_i in range(deg):
            fn_comp_np[f0 + comp_i] = comp_i

    rel_flat_j = jnp.asarray(rel_all.astype(np_dtype), dtype=dtype)
    w0_flat_j = jnp.asarray(w0_all.astype(np_dtype), dtype=dtype)
    home_flat_j = jnp.asarray(home_all, dtype=jnp.int32)

    tmpl = _FlatGridTemplate(
        n_raw=n_raw,
        n_pts_pad=n_pts_pad,
        n_sub=n_sub,
        use_single=use_single,
        n_scan_blk=n_scan_blk,
        rel_pts=rel_flat_j.reshape(n_sub, FLAT_GPU_SUB_BLK, 3),
        w0_quad=w0_flat_j.reshape(n_sub, FLAT_GPU_SUB_BLK),
        home_atom=home_flat_j.reshape(n_sub, FLAT_GPU_SUB_BLK),
        a_ij=jnp.asarray(a_ij, dtype=dtype),
        atom_max_rad=jnp.asarray(atom_max_rad, dtype=dtype),
        sh_atom_s=sh_s, s_exps=s_exp, s_coefs=s_cof,
        sh_atom_p=sh_p, p_exps=p_exp, p_coefs=p_cof,
        sh_atom_d=sh_d, d_exps=d_exp, d_coefs=d_cof,
        rel_pts_flat=rel_flat_j,
        w0_quad_flat=w0_flat_j,
        home_atom_flat=home_flat_j,
        sh_atom_all=jnp.asarray(ao_basis.shell_atom.astype(np.int32)),
        sh_nprim_all=jnp.asarray(ao_basis.shell_nprim.astype(np.int32)),
        sh_exps_all=jnp.asarray(ao_basis.shell_exps.astype(np_dtype), dtype=dtype),
        sh_coefs_all=jnp.asarray(ao_basis.shell_coefs.astype(np_dtype), dtype=dtype),
        fn_shell_all=jnp.asarray(ao_basis.func_shell.astype(np.int32)),
        fn_l_all=jnp.asarray(ao_basis.shell_l[ao_basis.func_shell].astype(np.int32)),
        fn_comp_all=jnp.asarray(fn_comp_np, dtype=jnp.int32),
    )
    if len(_FLAT_GRID_CACHE) >= 16:
        _FLAT_GRID_CACHE.clear()
    _FLAT_GRID_CACHE[key] = (ao_basis, tmpl)
    return tmpl


@partial(jax.jit, static_argnames=("normalize", "dtype", "use_single", "n_scan_blk"))
def _build_flat_gpu_eager_jit(
    normalize: bool,
    dtype: jnp.dtype,
    use_single: bool,
    n_scan_blk: int,
    rqm: jax.Array,           # (natom, 3) dtype
    rel_pts: jax.Array,       # (n_sub, 2048, 3) dtype
    w0_quad: jax.Array,       # (n_sub, 2048) dtype
    home_atom: jax.Array,     # (n_sub, 2048) int32
    a_ij: jax.Array,          # (natom, natom) dtype
    atom_max_rad: jax.Array,  # (natom,) dtype
    sh_atom_s: jax.Array, s_exp: jax.Array, s_cof: jax.Array,
    sh_atom_p: jax.Array, p_exp: jax.Array, p_cof: jax.Array,
    sh_atom_d: jax.Array, d_exp: jax.Array, d_cof: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single fused GPU kernel: atomic points + Becke weights + eager `(phi4, hess1, hess2)`."""
    n_all = rqm.shape[0]
    x0 = jnp.min(rqm - atom_max_rad[:, None], axis=0)
    x1 = jnp.max(rqm + atom_max_rad[:, None], axis=0)

    diff_aa = rqm[:, None, :] - rqm[None, :, :]
    dist_aa = jnp.linalg.norm(diff_aa, axis=-1)
    eye_m = jnp.eye(n_all, dtype=bool)
    safe_aa = jnp.where(eye_m | (dist_aa == 0.0), jnp.ones_like(dist_aa), dist_aa)

    s_ctr = rqm[sh_atom_s]
    p_ctr = rqm[sh_atom_p]
    d_ctr = rqm[sh_atom_d]

    def _poly3(x: jax.Array) -> jax.Array:
        half = jnp.asarray(0.5, dtype=dtype)
        one5 = jnp.asarray(1.5, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        x = one5 * x - half * x * x * x
        x = one5 * x - half * x * x * x
        x = one5 * x - half * x * x * x
        return half * (one - x)

    def _sub_chunk(xs):
        rel_s, w0_s, h_s = xs  # (2048, 3), (2048,), (2048,)
        pts_s = rqm[h_s] + rel_s
        in_prism = jnp.all((pts_s >= x0[None, :]) & (pts_s <= x1[None, :]), axis=-1)

        d_pa = jnp.linalg.norm(pts_s[:, None, :] - rqm[None, :, :], axis=-1)
        mu = (d_pa[:, :, None] - d_pa[:, None, :]) / safe_aa[None, :, :]
        nu = mu + a_ij[None, :, :] * (jnp.asarray(1.0, dtype=dtype) - mu * mu)
        s_ij = jnp.where(eye_m[None, :, :], jnp.asarray(1.0, dtype=dtype), _poly3(nu))
        p_all = jnp.prod(s_ij, axis=-1)
        p_tot = jnp.sum(p_all, axis=-1)
        p_own = jnp.take_along_axis(p_all, h_s[:, None], axis=-1)[:, 0]
        bw = jnp.where(p_tot == 0.0, jnp.asarray(0.0, dtype=dtype), p_own / p_tot)
        w_s = jnp.where(in_prism, w0_s * bw, jnp.asarray(0.0, dtype=dtype))

        rs = _compute_radial_block(dtype, pts_s, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_s.shape[0], 0), dtype=dtype)
        rp = _compute_radial_block(dtype, pts_s, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_s.shape[0], 0), dtype=dtype)
        rd = _compute_radial_block(dtype, pts_s, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_s.shape[0], 0), dtype=dtype)
        p4_s, h1_s, h2_s = _reconstruct_all_basis_block(normalize, dtype, pts_s, s_ctr, rs, p_ctr, rp, d_ctr, rd)
        return pts_s, w_s, p4_s, h1_s, h2_s

    pts_sub, w_sub, p4_sub, h1_sub, h2_sub = jax.lax.map(_sub_chunk, (rel_pts, w0_quad, home_atom))
    n_pts_pad = rel_pts.shape[0] * rel_pts.shape[1]
    m_len = p4_sub.shape[-1]

    if use_single:
        pts_out = pts_sub.reshape(1, n_pts_pad, 3)
        w_out = w_sub.reshape(n_pts_pad)
        p4_out = jnp.transpose(p4_sub, (1, 0, 2, 3)).reshape(4, n_pts_pad, m_len)
        h1_out = jnp.transpose(h1_sub, (1, 0, 2, 3)).reshape(3, n_pts_pad, m_len)
        h2_out = jnp.transpose(h2_sub, (1, 0, 2, 3)).reshape(3, n_pts_pad, m_len)
    else:
        blk_p = n_pts_pad // n_scan_blk
        sub_per_blk = blk_p // rel_pts.shape[1]
        pts_out = pts_sub.reshape(n_scan_blk, blk_p, 3)
        w_out = w_sub.reshape(n_scan_blk, blk_p)
        p4_out = jnp.transpose(p4_sub.reshape(n_scan_blk, sub_per_blk, 4, -1, m_len), (0, 2, 1, 3, 4)).reshape(n_scan_blk, 4, blk_p, m_len)
        h1_out = jnp.transpose(h1_sub.reshape(n_scan_blk, sub_per_blk, 3, -1, m_len), (0, 2, 1, 3, 4)).reshape(n_scan_blk, 3, blk_p, m_len)
        h2_out = jnp.transpose(h2_sub.reshape(n_scan_blk, sub_per_blk, 3, -1, m_len), (0, 2, 1, 3, 4)).reshape(n_scan_blk, 3, blk_p, m_len)
    return pts_out, w_out, p4_out, h1_out, h2_out, s_ctr, p_ctr, d_ctr


@partial(jax.jit, static_argnames=("normalize", "use_single", "n_scan_blk"))
def _build_flat_gpu_eager_cuda_jit(
    normalize: bool,
    use_single: bool,
    n_scan_blk: int,
    rqm: jax.Array,
    rel_pts_flat: jax.Array,
    w0_quad_flat: jax.Array,
    home_atom_flat: jax.Array,
    a_ij: jax.Array,
    atom_max_rad: jax.Array,
    sh_atom_all: jax.Array,
    sh_nprim_all: jax.Array,
    sh_exps_all: jax.Array,
    sh_coefs_all: jax.Array,
    fn_shell_all: jax.Array,
    fn_l_all: jax.Array,
    fn_comp_all: jax.Array,
    sh_atom_s: jax.Array,
    sh_atom_p: jax.Array,
    sh_atom_d: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-launch fused native CUDA flat atomic grid + Becke + eager `(phi4, hess1, hess2)`."""
    pts_f, w_f, p4_f, h1_f, h2_f = flat_grid_basis_cuda(
        rqm,
        rel_pts_flat,
        w0_quad_flat,
        home_atom_flat,
        a_ij,
        atom_max_rad,
        sh_atom_all,
        sh_nprim_all,
        sh_exps_all,
        sh_coefs_all,
        fn_shell_all,
        fn_l_all,
        fn_comp_all,
        normalize=normalize,
    )
    s_ctr = rqm[sh_atom_s] if sh_atom_s.shape[0] > 0 else jnp.zeros((0, 3), dtype=rqm.dtype)
    p_ctr = rqm[sh_atom_p] if sh_atom_p.shape[0] > 0 else jnp.zeros((0, 3), dtype=rqm.dtype)
    d_ctr = rqm[sh_atom_d] if sh_atom_d.shape[0] > 0 else jnp.zeros((0, 3), dtype=rqm.dtype)

    n_pts_pad = rel_pts_flat.shape[0]
    m_len = fn_shell_all.shape[0]
    if use_single:
        return pts_f[None, :, :], w_f, p4_f, h1_f, h2_f, s_ctr, p_ctr, d_ctr

    blk_p = n_pts_pad // n_scan_blk
    pts_out = pts_f.reshape(n_scan_blk, blk_p, 3)
    w_out = w_f.reshape(n_scan_blk, blk_p)
    p4_out = jnp.transpose(p4_f.reshape(4, n_scan_blk, blk_p, m_len), (1, 0, 2, 3))
    h1_out = jnp.transpose(h1_f.reshape(3, n_scan_blk, blk_p, m_len), (1, 0, 2, 3))
    h2_out = jnp.transpose(h2_f.reshape(3, n_scan_blk, blk_p, m_len), (1, 0, 2, 3))
    return pts_out, w_out, p4_out, h1_out, h2_out, s_ctr, p_ctr, d_ctr


def build_flat_gpu_xc_cache(
    iz: np.ndarray,
    rqm: np.ndarray,
    ao_basis: BasisSetData,
    *,
    igrid: int = 2,
    max_function_exponent: int = 10,
    iexch: int = 9,
    normalize: bool = True,
    use_float32: bool = True,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> XCCache:
    """Build Tier-1 Eager `XCCache` directly on GPU from cached atomic radial x Lebedev template."""
    dtype = jnp.float32 if use_float32 else jnp.float64
    tmpl = _get_flat_grid_template(iz, ao_basis, igrid, max_function_exponent, use_float32)
    rqm_j = jnp.asarray(rqm, dtype=dtype)
    if cuda_ffi_available():
        pts_out, w_out, p4_out, h1_out, h2_out, s_ctr, p_ctr, d_ctr = _build_flat_gpu_eager_cuda_jit(
            normalize,
            tmpl.use_single,
            tmpl.n_scan_blk,
            rqm_j,
            tmpl.rel_pts_flat,
            tmpl.w0_quad_flat,
            tmpl.home_atom_flat,
            tmpl.a_ij,
            tmpl.atom_max_rad,
            tmpl.sh_atom_all,
            tmpl.sh_nprim_all,
            tmpl.sh_exps_all,
            tmpl.sh_coefs_all,
            tmpl.fn_shell_all,
            tmpl.fn_l_all,
            tmpl.fn_comp_all,
            tmpl.sh_atom_s,
            tmpl.sh_atom_p,
            tmpl.sh_atom_d,
        )
    else:
        pts_out, w_out, p4_out, h1_out, h2_out, s_ctr, p_ctr, d_ctr = _build_flat_gpu_eager_jit(
            normalize,
            dtype,
            tmpl.use_single,
            tmpl.n_scan_blk,
            rqm_j,
            tmpl.rel_pts,
            tmpl.w0_quad,
            tmpl.home_atom,
            tmpl.a_ij,
            tmpl.atom_max_rad,
            tmpl.sh_atom_s, tmpl.s_exps, tmpl.s_coefs,
            tmpl.sh_atom_p, tmpl.p_exps, tmpl.p_coefs,
            tmpl.sh_atom_d, tmpl.d_exps, tmpl.d_coefs,
        )
    rs_kw = {"omega_rs": float(omega_rs), "hf_alpha": float(hf_alpha), "hf_beta": float(hf_beta)}
    return XCCache(
        m=ao_basis.num_functions,
        iexch=iexch,
        normalize=normalize,
        dtype=dtype,
        mode="eager_single" if tmpl.use_single else "eager_scan",
        points=pts_out,
        weights=w_out[None, :] if tmpl.use_single else w_out,
        s_centers=s_ctr, s_exps=tmpl.s_exps, s_coefs=tmpl.s_coefs,
        p_centers=p_ctr, p_exps=tmpl.p_exps, p_coefs=tmpl.p_coefs,
        d_centers=d_ctr, d_exps=tmpl.d_exps, d_coefs=tmpl.d_coefs,
        eager_phi4=p4_out,
        eager_hess1=h1_out,
        eager_hess2=h2_out,
        eager_weights=w_out,
        **rs_kw,
    )


# ---------------------------------------------------------------------------
# Exact Smooth Short-Range ITYH-wPBE Exchange & White-Bird Autodiff Potential
# ---------------------------------------------------------------------------

def ityh_sr_factor(a: jax.Array) -> jax.Array:
    """Exact Gill-Adamson-Pople / Iikura-Tsuneda-Yanai-Hirao short-range exchange factor `B(a)` (FP64).

    Smooth and accurate to `<1e-11` for all `a >= 0` using exact asymptotic series for `a < 1e-6`
    and `a > 3.5` (eliminating `4 a^3` cancellation in low-density tails).
    """
    a64 = jnp.asarray(a, dtype=jnp.float64)
    small = a64 < 1e-6
    large = a64 > 3.5
    a_mid = jnp.where(small | large, 1.0, a64)
    u_mid = 0.25 / (a_mid * a_mid)
    b_mid = 1.0 - (8.0 / 3.0) * a_mid * (
        math.sqrt(math.pi) * jax.scipy.special.erf(0.5 / a_mid)
        + (2.0 * a_mid - 4.0 * a_mid * a_mid * a_mid) * jnp.exp(-u_mid)
        - 3.0 * a_mid
        + 4.0 * a_mid * a_mid * a_mid
    )
    a_hi = jnp.where(large, a64, 4.0)
    u_hi = 0.25 / (a_hi * a_hi)
    # Exact Taylor series in u = 1/(4 a^2): c_k = (-1)^k * (-8/(3 k!(2k+1)) + 4/(3 (k+1)!) + 2/(3 (k+2)!))
    b_hi = u_hi * (
        (1.0 / 9.0)
        + u_hi * (
            (-1.0 / 60.0)
            + u_hi * (
                (1.0 / 420.0)
                + u_hi * (
                    (-1.0 / 3240.0)
                    + u_hi * ((1.0 / 27720.0) + u_hi * (-1.0 / 262080.0))
                )
            )
        )
    )
    b_lo = 1.0 - (8.0 * math.sqrt(math.pi) / 3.0) * a64 + 8.0 * a64 * a64
    return jnp.where(small, b_lo, jnp.where(large, b_hi, b_mid))


def sr_wpbe_x_density_closed_fp64(rho: jax.Array, gamma: jax.Array, omega: float) -> jax.Array:
    """Exact closed-shell short-range ITYH-wPBE exchange energy density `f_x^{sr}(rho, gamma; omega)` (FP64)."""
    pi32_pbe = 29.608813203268075856503472999628
    ax = -0.738558766382022405884230032680836
    uk = 0.804
    ul = 0.273028573090195

    rho13 = jnp.cbrt(rho)
    fk = math.cbrt(pi32_pbe) * rho13
    s2 = gamma / (4.0 * fk * fk * rho * rho)
    fx_pbe = 1.0 + uk - uk / (1.0 + ul * s2)
    a_gga = (0.5 * float(omega)) * jnp.sqrt(fx_pbe) / fk
    return (ax * rho * rho13) * fx_pbe * ityh_sr_factor(a_gga)


def _sr_wpbe_wb_closed_exchange(
    rho: jax.Array,
    gx: jax.Array,
    gy: jax.Array,
    gz: jax.Array,
    hxx: jax.Array,
    hyy: jax.Array,
    hzz: jax.Array,
    hxy: jax.Array,
    hxz: jax.Array,
    hyz: jax.Array,
    omega: float,
    ex_mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact White-Bird `(ex_per_part, v_x)` for closed-shell short-range ITYH-wPBE in FP64."""
    out_dt = rho.dtype
    rho64 = jnp.where(ex_mask, rho.astype(jnp.float64), jnp.ones_like(rho, dtype=jnp.float64))
    gx64, gy64, gz64 = gx.astype(jnp.float64), gy.astype(jnp.float64), gz.astype(jnp.float64)
    hxx64, hyy64, hzz64 = hxx.astype(jnp.float64), hyy.astype(jnp.float64), hzz.astype(jnp.float64)
    hxy64, hxz64, hyz64 = hxy.astype(jnp.float64), hxz.astype(jnp.float64), hyz.astype(jnp.float64)
    gam64 = jnp.where(ex_mask, gx64 * gx64 + gy64 * gy64 + gz64 * gz64, jnp.zeros_like(rho64))
    rlap64 = jnp.where(ex_mask, hxx64 + hyy64 + hzz64, jnp.zeros_like(rho64))
    ghg64 = jnp.where(
        ex_mask,
        gx64 * gx64 * hxx64 + gy64 * gy64 * hyy64 + gz64 * gz64 * hzz64
        + 2.0 * (gx64 * gy64 * hxy64 + gx64 * gz64 * hxz64 + gy64 * gz64 * hyz64),
        jnp.zeros_like(rho64),
    )

    def _fx(r_s, g_s):
        return sr_wpbe_x_density_closed_fp64(r_s, g_s, omega)

    f_r = jax.grad(_fx, argnums=0)
    f_g = jax.grad(_fx, argnums=1)
    f_gr = jax.grad(f_g, argnums=0)
    f_gg = jax.grad(f_g, argnums=1)

    def _pt(r_s, g_s, lap_s, gg_s):
        ex_pp = _fx(r_s, g_s) / r_s
        vx = f_r(r_s, g_s) - 2.0 * f_g(r_s, g_s) * lap_s - 2.0 * f_gr(r_s, g_s) * g_s - 4.0 * f_gg(r_s, g_s) * gg_s
        return ex_pp, vx

    ex_sr, vx_sr = jax.vmap(_pt)(rho64, gam64, rlap64, ghg64)
    ex_sr = jnp.where(ex_mask & jnp.isfinite(ex_sr), ex_sr, 0.0).astype(out_dt)
    vx_sr = jnp.where(ex_mask & jnp.isfinite(vx_sr), vx_sr, 0.0).astype(out_dt)
    return ex_sr, vx_sr


# ---------------------------------------------------------------------------
# White-Bird / Perdew PBE (`IExch = 9`) Functional (`g2g/pointxc/`)
# ---------------------------------------------------------------------------

def _gcorc(rtrs: jax.Array, a0: float, a1: float, b1: float, b2: float, b3: float, b4: float) -> tuple[jax.Array, jax.Array]:
    dtype = rtrs.dtype
    c_a0 = jnp.asarray(a0, dtype=dtype)
    c_a1 = jnp.asarray(a1, dtype=dtype)
    c_b1 = jnp.asarray(b1, dtype=dtype)
    c_b2 = jnp.asarray(b2, dtype=dtype)
    c_b3 = jnp.asarray(b3, dtype=dtype)
    c_b4 = jnp.asarray(b4, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)

    q0 = -two * c_a0 * (one + c_a1 * rtrs * rtrs)
    q1 = two * c_a0 * rtrs * (c_b1 + rtrs * (c_b2 + rtrs * (c_b3 + c_b4 * rtrs)))
    q2 = jnp.log(one + one / q1)
    gg = q0 * q2
    q3 = c_a0 * (c_b1 / rtrs + two * c_b2 + rtrs * (three * c_b3 + four * c_b4 * rtrs))
    grrs = -two * c_a0 * c_a1 * q2 - q0 * q3 / (q1 * (one + q1))
    return gg, grrs


def _pbe_closed_scalars(
    rho: jax.Array,
    gx: jax.Array,
    gy: jax.Array,
    gz: jax.Array,
    hxx: jax.Array,
    hyy: jax.Array,
    hzz: jax.Array,
    hxy: jax.Array,
    hxz: jax.Array,
    hyz: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Zero-stack `pbeCS.h` + `calc_ggaCS.h` returning `(exc_per_part, v_xc)`."""
    dtype = rho.dtype
    is_f32 = dtype == jnp.float32
    rho_min = jnp.asarray(1e-12 if is_f32 else 1e-18, dtype=dtype)
    min_prec = jnp.asarray(1.17549435e-38 if is_f32 else 2.2250738585072014e-308, dtype=dtype)

    active = rho >= rho_min
    rho_s = jnp.where(active, rho, jnp.ones_like(rho))

    grad2 = jnp.maximum(gx * gx + gy * gy + gz * gz, min_prec)
    agrad = jnp.sqrt(grad2)
    delgrad = (
        gx * gx * hxx + gy * gy * hyy + gz * gz * hzz
        + 2.0 * (gx * gy * hxy + gx * gz * hxz + gy * gz * hyz)
    ) / agrad
    rlap = hxx + hyy + hzz

    pi32_pbe = jnp.asarray(29.608813203268075856503472999628, dtype=dtype)
    ax = jnp.asarray(-0.738558766382022405884230032680836, dtype=dtype)
    um = jnp.asarray(0.2195149727645171, dtype=dtype)
    uk = jnp.asarray(0.804, dtype=dtype)
    ul = jnp.asarray(0.273028573090195, dtype=dtype)
    gammainv = jnp.asarray(32.1639684429148, dtype=dtype)
    beta = jnp.asarray(0.06672455060314922, dtype=dtype)
    delta = jnp.asarray(2.14612633996736, dtype=dtype)
    m_pi = jnp.asarray(math.pi, dtype=dtype)

    rho2 = rho_s * rho_s
    rho13 = jnp.cbrt(rho_s)
    fk = jnp.cbrt(pi32_pbe) * rho13
    twofk = 2.0 * fk
    twofk2 = twofk * twofk
    twofk3 = twofk * twofk2

    s = agrad / (twofk * rho_s)
    s2 = s * s
    s3 = s * s2
    exlda = ax * rho13
    p0 = 1.0 + ul * s2
    fxpbe = 1.0 + uk - uk / p0
    expbe_raw = exlda * fxpbe

    v = rlap / (twofk2 * rho_s)
    u = delgrad / (twofk3 * rho2)
    fs = 2.0 * um / (p0 * p0)
    fss = (-4.0 * ul * s * fs) / p0
    vxpbe_raw = exlda * ((4.0 / 3.0) * fxpbe - (u - (4.0 / 3.0) * s3) * fss - v * fs)

    ex_mask = active & ((rho * rho) > rho_min)
    expbe = jnp.where(ex_mask, expbe_raw, jnp.zeros_like(rho))
    vxpbe = jnp.where(ex_mask, vxpbe_raw, jnp.zeros_like(rho))
    if hf_alpha > 0.0 or hf_beta > 0.0:
        c_full = jnp.asarray(1.0 - hf_alpha - hf_beta, dtype=dtype)
        expbe = c_full * expbe
        vxpbe = c_full * vxpbe
        if hf_beta > 0.0 and omega_rs > 0.0:
            ex_sr, vx_sr = _sr_wpbe_wb_closed_exchange(
                rho, gx, gy, gz, hxx, hyy, hzz, hxy, hxz, hyz, omega_rs, ex_mask
            )
            cb = jnp.asarray(hf_beta, dtype=dtype)
            expbe = expbe + cb * ex_sr
            vxpbe = vxpbe + cb * vx_sr

    ec_mask = active & (rho >= (rho_min * jnp.asarray(1e6, dtype=dtype)))
    rho_c = jnp.where(ec_mask, rho, jnp.ones_like(rho))
    rho_c2 = rho_c * rho_c
    fk_c = jnp.cbrt(pi32_pbe) * jnp.cbrt(rho_c)
    rs = jnp.cbrt(3.0 / (4.0 * m_pi * rho_c))
    rtrs = jnp.sqrt(rs)
    sk = jnp.sqrt(4.0 * fk_c / m_pi)
    twoks = 2.0 * sk
    twoks2 = twoks * twoks
    twoks3 = twoks2 * twoks

    t = agrad / (twoks * rho_c)
    t2 = t * t
    t4 = t2 * t2
    t6 = t4 * t2
    uu = delgrad / (rho_c2 * twoks3)
    vv = rlap / (rho_c * twoks2)

    eclda, ecrs = _gcorc(rtrs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    vclda = eclda - rs * (1.0 / 3.0) * ecrs

    pon = jnp.clip(-eclda * gammainv, jnp.asarray(1e-20, dtype=dtype), jnp.asarray(80.0, dtype=dtype))
    b = delta / (jnp.exp(pon) - 1.0)
    b2 = b * b
    q4 = 1.0 + b * t2
    q5 = 1.0 + b * t2 + b2 * t4
    h = (beta / delta) * jnp.log(1.0 + delta * q4 * t2 / q5)
    ecpbe_raw = eclda + h

    rsthrd = rs / 3.0
    fac = delta / b + 1.0
    bec = b2 * fac / beta
    q8 = (q5 + delta * q4 * t2) * q5
    q9 = 1.0 + 2.0 * b * t2
    hb = -beta * b * (t6 / q8) * (2.0 + b * t2)
    hrs = -rsthrd * hb * bec * ecrs
    fact0 = 2.0 * delta - 6.0 * b
    fact1 = q5 * q9 + q4 * q9 * q9
    hbt = 2.0 * beta * t4 * ((q4 * q5 * fact0 - delta * fact1) / q8) / q8
    hrst = rsthrd * t2 * hbt * bec * ecrs
    ht = 2.0 * beta * (q9 / q8)
    fact2 = q4 * q5 + b * t2 * (q4 * q9 + q5)
    fact3 = 2.0 * b * q5 * q9 + delta * fact2
    htt = 4.0 * beta * t * (2.0 * b / q8 - ((q9 / q8) * fact3) / q8)
    comm = h + hrs + hrst + t2 * ht / 6.0 + 7.0 * t2 * t * htt / 6.0 - uu * htt - vv * ht
    vcpbe_raw = vclda + comm

    ecpbe = jnp.where(ec_mask, ecpbe_raw, jnp.zeros_like(rho))
    vcpbe = jnp.where(ec_mask, vcpbe_raw, jnp.zeros_like(rho))
    return expbe + ecpbe, vxpbe + vcpbe


def _pbe_closed_pointwise(
    rho: jax.Array,
    grad: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Exact `pbeCS.h` + `calc_ggaCS.h` (plus optional range-separated ITYH-wPBE) returning `(exc_per_part, v_xc)`."""
    return _pbe_closed_scalars(
        rho,
        grad[..., 0], grad[..., 1], grad[..., 2],
        hess1[..., 0], hess1[..., 1], hess1[..., 2],
        hess2[..., 0], hess2[..., 1], hess2[..., 2],
        omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
    )


def _pbe_exch_spin_channel(twodens: jax.Array, dgrad_s: jax.Array, delgrad_s: jax.Array, rlap_s: jax.Array, rho_min: jax.Array) -> tuple[jax.Array, jax.Array]:
    dtype = twodens.dtype
    pi32_pbe = jnp.asarray(29.608813203268075856503472999628, dtype=dtype)
    ax = jnp.asarray(-0.738558766382022405884230032680836, dtype=dtype)
    um = jnp.asarray(0.2195149727645171, dtype=dtype)
    uk = jnp.asarray(0.804, dtype=dtype)
    ul = jnp.asarray(0.273028573090195, dtype=dtype)

    mask = twodens > rho_min
    td = jnp.where(mask, twodens, jnp.ones_like(twodens))
    td2 = td * td
    rho13 = jnp.cbrt(td)
    fk = jnp.cbrt(pi32_pbe) * rho13
    twofk = 2.0 * fk
    twofk2 = twofk * twofk
    twofk3 = twofk * twofk2

    s = (2.0 * dgrad_s) / (td * twofk)
    v = (2.0 * rlap_s) / (td * twofk2)
    u = (4.0 * delgrad_s) / (td2 * twofk3)

    s2 = s * s
    s3 = s * s2
    exunif = ax * rho13
    p0 = 1.0 + ul * s2
    fxpbe = 1.0 + uk - uk / p0
    ex = exunif * fxpbe

    fs = 2.0 * um / (p0 * p0)
    fss = (-4.0 * ul * s * fs) / p0
    vx = exunif * ((4.0 / 3.0) * fxpbe - (u - (4.0 / 3.0) * s3) * fss - v * fs)
    return jnp.where(mask, ex, jnp.zeros_like(twodens)), jnp.where(mask, vx, jnp.zeros_like(twodens))


def _invariants_from_scalar_grad_hess(
    gx: jax.Array,
    gy: jax.Array,
    gz: jax.Array,
    hxx: jax.Array,
    hyy: jax.Array,
    hzz: jax.Array,
    hxy: jax.Array,
    hxz: jax.Array,
    hyz: jax.Array,
    min_prec: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    grad2 = gx * gx + gy * gy + gz * gz
    pos_grad = grad2 > min_prec
    safe_grad2 = jnp.where(pos_grad, grad2, jnp.ones_like(grad2))
    safe_dgrad = jnp.sqrt(safe_grad2)
    dgrad = jnp.where(pos_grad, safe_dgrad, jnp.zeros_like(grad2))
    num = (
        gx * gx * hxx + gy * gy * hyy + gz * gz * hzz
        + 2.0 * (gx * gy * hxy + gx * gz * hxz + gy * gz * hyz)
    )
    delgrad = jnp.where(pos_grad, num / safe_dgrad, jnp.zeros_like(dgrad))
    rlap = hxx + hyy + hzz
    return dgrad, delgrad, rlap


def _pbe_open_scalars(
    dens_a: jax.Array,
    gxa: jax.Array,
    gya: jax.Array,
    gza: jax.Array,
    hxxa: jax.Array,
    hyya: jax.Array,
    hzza: jax.Array,
    hxya: jax.Array,
    hxza: jax.Array,
    hyza: jax.Array,
    dens_b: jax.Array,
    gxb: jax.Array,
    gyb: jax.Array,
    gzb: jax.Array,
    hxxb: jax.Array,
    hyyb: jax.Array,
    hzzb: jax.Array,
    hxyb: jax.Array,
    hxzb: jax.Array,
    hyzb: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Zero-stack `calc_ggaOS.h` + `pbeOS_main.h` + `pbeOS_exch.h` + `pbeOS_corr.h`."""
    dtype = dens_a.dtype
    is_f32 = dtype == jnp.float32
    rho_min = jnp.asarray(1e-12 if is_f32 else 1e-18, dtype=dtype)
    min_prec = jnp.asarray(1.17549435e-38 if is_f32 else 2.2250738585072014e-308, dtype=dtype)

    da = jnp.maximum(dens_a, jnp.zeros_like(dens_a))
    db = jnp.maximum(dens_b, jnp.zeros_like(dens_b))
    active = (dens_a > rho_min) | (dens_b > rho_min)

    dgrad_a, delgrad_a, rlap_a = _invariants_from_scalar_grad_hess(
        gxa, gya, gza, hxxa, hyya, hzza, hxya, hxza, hyza, min_prec
    )
    dgrad_b, delgrad_b, rlap_b = _invariants_from_scalar_grad_hess(
        gxb, gyb, gzb, hxxb, hyyb, hzzb, hxyb, hxzb, hyzb, min_prec
    )
    dgrad_t, delgrad_t, _ = _invariants_from_scalar_grad_hess(
        gxa + gxb, gya + gyb, gza + gzb,
        hxxa + hxxb, hyya + hyyb, hzza + hzzb,
        hxya + hxyb, hxza + hxzb, hyza + hyzb,
        min_prec,
    )

    expbe_a, vxpbe_a = _pbe_exch_spin_channel(2.0 * da, dgrad_a, delgrad_a, rlap_a, rho_min)
    expbe_b, vxpbe_b = _pbe_exch_spin_channel(2.0 * db, dgrad_b, delgrad_b, rlap_b, rho_min)
    if hf_alpha > 0.0 or hf_beta > 0.0:
        c_full = jnp.asarray(1.0 - hf_alpha - hf_beta, dtype=dtype)
        expbe_a, vxpbe_a = c_full * expbe_a, c_full * vxpbe_a
        expbe_b, vxpbe_b = c_full * expbe_b, c_full * vxpbe_b
        if hf_beta > 0.0 and omega_rs > 0.0:
            cb = jnp.asarray(hf_beta, dtype=dtype)
            ex_sra, vx_sra = _sr_wpbe_wb_closed_exchange(
                2.0 * da, 2.0 * gxa, 2.0 * gya, 2.0 * gza,
                2.0 * hxxa, 2.0 * hyya, 2.0 * hzza, 2.0 * hxya, 2.0 * hxza, 2.0 * hyza,
                omega_rs, (2.0 * da) > rho_min,
            )
            ex_srb, vx_srb = _sr_wpbe_wb_closed_exchange(
                2.0 * db, 2.0 * gxb, 2.0 * gyb, 2.0 * gzb,
                2.0 * hxxb, 2.0 * hyyb, 2.0 * hzzb, 2.0 * hxyb, 2.0 * hxzb, 2.0 * hyzb,
                omega_rs, (2.0 * db) > rho_min,
            )
            expbe_a, vxpbe_a = expbe_a + cb * ex_sra, vxpbe_a + cb * vx_sra
            expbe_b, vxpbe_b = expbe_b + cb * ex_srb, vxpbe_b + cb * vx_srb

    rho = da + db
    rho_safe = jnp.where(active, jnp.maximum(rho, rho_min * 0.5), jnp.ones_like(rho))
    expbe = jnp.where(active, expbe_a * (da / rho_safe) + expbe_b * (db / rho_safe), jnp.zeros_like(rho))
    vxpbe_a = jnp.where(active, vxpbe_a, jnp.zeros_like(rho))
    vxpbe_b = jnp.where(active, vxpbe_b, jnp.zeros_like(rho))

    ec_mask = active & (rho >= (rho_min * jnp.asarray(1e5, dtype=dtype)))
    da_c = jnp.where(ec_mask, da, jnp.asarray(0.5, dtype=dtype))
    db_c = jnp.where(ec_mask, db, jnp.asarray(0.5, dtype=dtype))
    rho_c = da_c + db_c

    m_pi = jnp.asarray(math.pi, dtype=dtype)
    pi32_pbe = jnp.asarray(29.608813203268075856503472999628, dtype=dtype)
    gamma_c = jnp.asarray(0.03109069086965489503494086371273, dtype=dtype)
    beta_c = jnp.asarray(0.06672455060314922, dtype=dtype)
    delta_c = jnp.asarray(0.06672455060314922 / 0.03109069086965489503494086371273, dtype=dtype)
    eta_c = jnp.asarray(1e-12, dtype=dtype)
    gam = jnp.asarray(0.5198420997897464, dtype=dtype)
    fzz = jnp.asarray(8.0 / (9.0 * 0.5198420997897464), dtype=dtype)

    zet = jnp.clip((da_c - db_c) / rho_c, jnp.asarray(-1.0, dtype=dtype), jnp.asarray(1.0, dtype=dtype))
    opz = 1.0 + zet
    omz = 1.0 - zet
    opz2 = opz * opz
    omz2 = omz * omz
    opz4 = opz2 * opz2
    omz4 = omz2 * omz2
    g = 0.5 * (jnp.cbrt(opz2) + jnp.cbrt(omz2))

    fk = jnp.cbrt(pi32_pbe) * jnp.cbrt(rho_c)
    alpha13 = jnp.cbrt(jnp.asarray(9.0 * math.pi / 4.0, dtype=dtype))
    rs = alpha13 / fk
    sk = jnp.sqrt(4.0 * fk / m_pi)
    twoksg = 2.0 * sk * g
    t = dgrad_t / (twoksg * rho_c)
    uu = delgrad_t / (rho_c * rho_c * twoksg * twoksg * twoksg)
    vv = (rlap_a + rlap_b) / (rho_c * twoksg * twoksg)
    ww = (dgrad_a * dgrad_a - dgrad_b * dgrad_b - zet * dgrad_t * dgrad_t) / (
        (rho_c * rho_c) * (twoksg * twoksg)
    )

    rtrs = jnp.sqrt(rs)
    eu, eurs = _gcorc(rtrs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    ep, eprs = _gcorc(rtrs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
    alfm, alfrsm = _gcorc(rtrs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)

    z2 = zet * zet
    z4 = z2 * z2
    f_spin = (jnp.cbrt(opz4) + jnp.cbrt(omz4) - 2.0) / gam
    ec = eu * (1.0 - f_spin * z4) + ep * f_spin * z4 - alfm * f_spin * (1.0 - z4) / fzz
    ecrs = eurs * (1.0 - f_spin * z4) + eprs * f_spin * z4 - alfrsm * f_spin * (1.0 - z4) / fzz
    fz = (4.0 / 3.0) * (jnp.cbrt(opz) - jnp.cbrt(omz)) / gam
    zet3 = zet * z2
    eczet = 4.0 * zet3 * f_spin * (ep - eu + alfm / fzz) + fz * (
        z4 * ep - z4 * eu - (1.0 - z4) * alfm / fzz
    )
    comm_lsd = ec - rs * ecrs / 3.0 - zet * eczet
    vc_a = comm_lsd + eczet
    vc_b = comm_lsd - eczet

    g3 = g * g * g
    g4 = g3 * g
    pon = jnp.clip(-ec / (g3 * gamma_c), jnp.asarray(1e-20, dtype=dtype), jnp.asarray(80.0, dtype=dtype))
    b = delta_c / (jnp.exp(pon) - 1.0)
    b2 = b * b
    t2 = t * t
    t4 = t2 * t2
    t6 = t4 * t2
    q4 = 1.0 + b * t2
    q5 = 1.0 + b * t2 + b2 * t4
    h = g3 * (beta_c / delta_c) * jnp.log(1.0 + delta_c * q4 * t2 / q5)

    rsthrd = rs / 3.0
    gz1 = 1.0 / jnp.sqrt(jnp.cbrt(opz2 + eta_c))
    gz2 = 1.0 / jnp.sqrt(jnp.cbrt(omz2 + eta_c))
    gz = (gz1 - gz2) / 3.0

    fac = delta_c / b + 1.0
    bg = -3.0 * b2 * ec * fac / (beta_c * g4)
    bec = b2 * fac / (beta_c * g3)
    q8 = q5 * q5 + delta_c * q4 * q5 * t2
    q9 = 1.0 + 2.0 * b * t2

    hb = -beta_c * g3 * b * (t6 / q8) * (2.0 + b * t2)
    hrs = -rsthrd * hb * bec * ecrs
    fact0 = 2.0 * delta_c - 6.0 * b
    fact1 = q5 * q9 + q4 * q9 * q9
    hbt = 2.0 * beta_c * g3 * t4 * ((q4 * q5 * fact0 - delta_c * fact1) / q8) / q8
    hrst = rsthrd * t2 * hbt * bec * ecrs
    hz = 3.0 * gz * h / g + hb * (bg * gz + bec * eczet)
    ht = 2.0 * beta_c * g3 * q9 / q8
    hzt = 3.0 * gz * ht / g + hbt * (bg * gz + bec * eczet)

    fact2 = q4 * q5 + b * t2 * (q4 * q9 + q5)
    fact3 = 2.0 * b * q5 * q9 + delta_c * fact2
    htt = 4.0 * beta_c * g3 * t * (2.0 * b / q8 - ((q9 / q8) * fact3) / q8)
    comm_gga = h + hrs + hrst + t2 * ht / 6.0 + 7.0 * t2 * t * htt / 6.0
    pref = hz - gz * t2 * ht / g
    fact5 = gz * (2.0 * ht + t * htt) / g
    comm_gga = comm_gga - pref * zet - uu * htt - vv * ht - ww * (hzt - fact5)

    dvc_a = comm_gga + pref
    dvc_b = comm_gga - pref

    ecpbe = jnp.where(ec_mask, ec + h, jnp.zeros_like(rho))
    vcpbe_a = jnp.where(ec_mask, vc_a + dvc_a, jnp.zeros_like(rho))
    vcpbe_b = jnp.where(ec_mask, vc_b + dvc_b, jnp.zeros_like(rho))

    return expbe + ecpbe, vxpbe_a + vcpbe_a, vxpbe_b + vcpbe_b


def _pbe_open_pointwise(
    dens_a: jax.Array,
    grad_a: jax.Array,
    hess1_a: jax.Array,
    hess2_a: jax.Array,
    dens_b: jax.Array,
    grad_b: jax.Array,
    hess1_b: jax.Array,
    hess2_b: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact `calc_ggaOS.h` + `pbeOS_main.h` + `pbeOS_exch.h` + `pbeOS_corr.h` (plus optional range-separated ITYH-wPBE)."""
    return _pbe_open_scalars(
        dens_a,
        grad_a[..., 0], grad_a[..., 1], grad_a[..., 2],
        hess1_a[..., 0], hess1_a[..., 1], hess1_a[..., 2],
        hess2_a[..., 0], hess2_a[..., 1], hess2_a[..., 2],
        dens_b,
        grad_b[..., 0], grad_b[..., 1], grad_b[..., 2],
        hess1_b[..., 0], hess1_b[..., 1], hess1_b[..., 2],
        hess2_b[..., 0], hess2_b[..., 1], hess2_b[..., 2],
        omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
    )


@lru_cache(maxsize=32)
def _get_pbe_pointwise_fn(is_open: bool, omega_rs: float, hf_alpha: float, hf_beta: float):
    base_fn = _pbe_open_pointwise if is_open else _pbe_closed_pointwise
    if omega_rs == 0.0 and hf_alpha == 0.0 and hf_beta == 0.0:
        return base_fn
    return partial(base_fn, omega_rs=float(omega_rs), hf_alpha=float(hf_alpha), hf_beta=float(hf_beta))


def _pbe_ibp_closed_pointwise(
    rho: jax.Array,
    grad_rho: jax.Array,  # (3, P)
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact variational IBP-GGA closed-shell `(e_dens, v_rho, f_g_vec (3, P))` via FP64 autodiff."""
    rho64 = rho.astype(jnp.float64)
    g64 = grad_rho.astype(jnp.float64)
    gam64 = jnp.sum(g64 * g64, axis=0)

    def _sum_e(r: jax.Array, gm: jax.Array) -> tuple[jax.Array, jax.Array]:
        ed = _pbe_closed_e_dens_rg_fp64(
            r, gm, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )
        return jnp.sum(ed), ed

    (_, e_dens), (v_rho, v_gam) = jax.value_and_grad(_sum_e, argnums=(0, 1), has_aux=True)(rho64, gam64)
    v_rho = jnp.where(jnp.isfinite(v_rho), v_rho, 0.0)
    v_gam = jnp.where(jnp.isfinite(v_gam), v_gam, 0.0)
    fg_vec = (2.0 * v_gam)[None, :] * g64
    return e_dens, v_rho, fg_vec


def _pbe_ibp_open_pointwise(
    da: jax.Array,
    ga: jax.Array,  # (3, P)
    db: jax.Array,
    gb: jax.Array,  # (3, P)
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact variational IBP-GGA open-shell `(e_dens, va, vb, fga (3, P), fgb (3, P))` via FP64 autodiff."""
    da64 = da.astype(jnp.float64)
    db64 = db.astype(jnp.float64)
    ga64 = ga.astype(jnp.float64)
    gb64 = gb.astype(jnp.float64)
    gt64 = ga64 + gb64
    gaa64 = jnp.sum(ga64 * ga64, axis=0)
    gbb64 = jnp.sum(gb64 * gb64, axis=0)
    gtt64 = jnp.sum(gt64 * gt64, axis=0)

    def _sum_e(a: jax.Array, b: jax.Array, aa: jax.Array, bb: jax.Array, tt: jax.Array) -> tuple[jax.Array, jax.Array]:
        ed = _pbe_open_e_dens_rg_fp64(
            a, b, aa, bb, tt, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )
        return jnp.sum(ed), ed

    (_, e_dens), (va, vb, v_gaa, v_gbb, v_gtt) = jax.value_and_grad(
        _sum_e, argnums=(0, 1, 2, 3, 4), has_aux=True
    )(da64, db64, gaa64, gbb64, gtt64)
    va = jnp.where(jnp.isfinite(va), va, 0.0)
    vb = jnp.where(jnp.isfinite(vb), vb, 0.0)
    v_gaa = jnp.where(jnp.isfinite(v_gaa), v_gaa, 0.0)
    v_gbb = jnp.where(jnp.isfinite(v_gbb), v_gbb, 0.0)
    v_gtt = jnp.where(jnp.isfinite(v_gtt), v_gtt, 0.0)
    fga = (2.0 * v_gaa)[None, :] * ga64 + (2.0 * v_gtt)[None, :] * gt64
    fgb = (2.0 * v_gbb)[None, :] * gb64 + (2.0 * v_gtt)[None, :] * gt64
    return e_dens, va, vb, fga, fgb


@lru_cache(maxsize=32)
def _get_pbe_ibp_fn(is_open: bool, omega_rs: float, hf_alpha: float, hf_beta: float):
    base_fn = _pbe_ibp_open_pointwise if is_open else _pbe_ibp_closed_pointwise
    if omega_rs == 0.0 and hf_alpha == 0.0 and hf_beta == 0.0:
        return base_fn
    return partial(base_fn, omega_rs=float(omega_rs), hf_alpha=float(hf_alpha), hf_beta=float(hf_beta))


# ---------------------------------------------------------------------------
# Coalesced 2D `cublasSgemm` Occupied-MO & 4-Channel Density Contractions
# ---------------------------------------------------------------------------

def _contract_density_2d_gemm(
    p_mat: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    u4 = jnp.matmul(
        phi4.reshape(4 * p_len, m_len),
        p_mat,
        precision=jax.lax.Precision.HIGHEST,
    ).reshape(4, p_len, m_len)

    phi = phi4[0]
    gx, gy, gz = phi4[1], phi4[2], phi4[3]
    v0 = u4[0]
    big_gx, big_gy, big_gz = u4[1], u4[2], u4[3]

    rho = jnp.sum(phi * v0, axis=-1)
    grad = 2.0 * jnp.stack([
        jnp.sum(gx * v0, axis=-1),
        jnp.sum(gy * v0, axis=-1),
        jnp.sum(gz * v0, axis=-1),
    ], axis=-1)
    dd1 = 2.0 * jnp.stack([
        jnp.sum(gx * big_gx + hess1[0] * v0, axis=-1),
        jnp.sum(gy * big_gy + hess1[1] * v0, axis=-1),
        jnp.sum(gz * big_gz + hess1[2] * v0, axis=-1),
    ], axis=-1)
    dd2 = 2.0 * jnp.stack([
        jnp.sum(gx * big_gy + hess2[0] * v0, axis=-1),
        jnp.sum(gx * big_gz + hess2[1] * v0, axis=-1),
        jnp.sum(gy * big_gz + hess2[2] * v0, axis=-1),
    ], axis=-1)
    return rho, grad, dd1, dd2


def _contract_density_open_2d_gemm(
    pa_mat: jax.Array,
    pb_mat: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
]:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    p_ab = jnp.concatenate([pa_mat, pb_mat], axis=1)
    u4_ab = jnp.matmul(
        phi4.reshape(4 * p_len, m_len),
        p_ab,
        precision=jax.lax.Precision.HIGHEST,
    ).reshape(4, p_len, 2 * m_len)

    phi = phi4[0]
    gx, gy, gz = phi4[1], phi4[2], phi4[3]

    def _from_u4(u4_s: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        v0 = u4_s[0]
        big_gx, big_gy, big_gz = u4_s[1], u4_s[2], u4_s[3]
        rho = jnp.sum(phi * v0, axis=-1)
        grad = 2.0 * jnp.stack([
            jnp.sum(gx * v0, axis=-1),
            jnp.sum(gy * v0, axis=-1),
            jnp.sum(gz * v0, axis=-1),
        ], axis=-1)
        dd1 = 2.0 * jnp.stack([
            jnp.sum(gx * big_gx + hess1[0] * v0, axis=-1),
            jnp.sum(gy * big_gy + hess1[1] * v0, axis=-1),
            jnp.sum(gz * big_gz + hess1[2] * v0, axis=-1),
        ], axis=-1)
        dd2 = 2.0 * jnp.stack([
            jnp.sum(gx * big_gy + hess2[0] * v0, axis=-1),
            jnp.sum(gx * big_gz + hess2[1] * v0, axis=-1),
            jnp.sum(gy * big_gz + hess2[2] * v0, axis=-1),
        ], axis=-1)
        return rho, grad, dd1, dd2

    return _from_u4(u4_ab[:, :, :m_len]), _from_u4(u4_ab[:, :, m_len:])


def _density_from_psi4(
    psi4_s: jax.Array,
    c_occ_s: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    p0, gx_p, gy_p, gz_p = psi4_s[0], psi4_s[1], psi4_s[2], psi4_s[3]
    v0 = jnp.matmul(p0, c_occ_s.T, precision=jax.lax.Precision.HIGHEST)
    rho = jnp.sum(p0 * p0, axis=-1)
    grad = 2.0 * jnp.stack([
        jnp.sum(gx_p * p0, axis=-1),
        jnp.sum(gy_p * p0, axis=-1),
        jnp.sum(gz_p * p0, axis=-1),
    ], axis=-1)
    dd1 = 2.0 * jnp.stack([
        jnp.sum(gx_p * gx_p, axis=-1) + jnp.sum(hess1[0] * v0, axis=-1),
        jnp.sum(gy_p * gy_p, axis=-1) + jnp.sum(hess1[1] * v0, axis=-1),
        jnp.sum(gz_p * gz_p, axis=-1) + jnp.sum(hess1[2] * v0, axis=-1),
    ], axis=-1)
    dd2 = 2.0 * jnp.stack([
        jnp.sum(gx_p * gy_p, axis=-1) + jnp.sum(hess2[0] * v0, axis=-1),
        jnp.sum(gx_p * gz_p, axis=-1) + jnp.sum(hess2[1] * v0, axis=-1),
        jnp.sum(gy_p * gz_p, axis=-1) + jnp.sum(hess2[2] * v0, axis=-1),
    ], axis=-1)
    return rho, grad, dd1, dd2


def _contract_mo_closed_2d_gemm(
    c_occ: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    n_occ = c_occ.shape[1]
    psi4 = jnp.matmul(
        phi4.reshape(4 * p_len, m_len),
        c_occ,
        precision=jax.lax.Precision.HIGHEST,
    ).reshape(4, p_len, n_occ)
    return _density_from_psi4(psi4, c_occ, hess1, hess2)


def _contract_mo_open_2d_gemm(
    ca_occ: jax.Array,
    cb_occ: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
]:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    na = ca_occ.shape[1]
    nb = cb_occ.shape[1]
    c_ab = jnp.concatenate([ca_occ, cb_occ], axis=1)
    psi4 = jnp.matmul(
        phi4.reshape(4 * p_len, m_len),
        c_ab,
        precision=jax.lax.Precision.HIGHEST,
    ).reshape(4, p_len, na + nb)
    return (
        _density_from_psi4(psi4[:, :, :na], ca_occ, hess1, hess2),
        _density_from_psi4(psi4[:, :, na:], cb_occ, hess1, hess2),
    )


def _spin_scalars_from_u4(
    u4_s: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
) -> tuple[jax.Array, ...]:
    phi, gx, gy, gz = phi4[0], phi4[1], phi4[2], phi4[3]
    v0, bgx, bgy, bgz = u4_s[0], u4_s[1], u4_s[2], u4_s[3]
    return (
        jnp.sum(phi * v0, axis=-1),
        2.0 * jnp.sum(gx * v0, axis=-1),
        2.0 * jnp.sum(gy * v0, axis=-1),
        2.0 * jnp.sum(gz * v0, axis=-1),
        2.0 * jnp.sum(gx * bgx + hess1[0] * v0, axis=-1),
        2.0 * jnp.sum(gy * bgy + hess1[1] * v0, axis=-1),
        2.0 * jnp.sum(gz * bgz + hess1[2] * v0, axis=-1),
        2.0 * jnp.sum(gx * bgy + hess2[0] * v0, axis=-1),
        2.0 * jnp.sum(gx * bgz + hess2[1] * v0, axis=-1),
        2.0 * jnp.sum(gy * bgz + hess2[2] * v0, axis=-1),
    )


def _xc_matmul(a: jax.Array, b: jax.Array, dot_prec: str = "highest") -> jax.Array:
    if dot_prec == "bf16":
        return jnp.matmul(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
    if dot_prec == "tf32":
        return jnp.matmul(a, b, precision=jax.lax.DotAlgorithmPreset.TF32_TF32_F32)
    return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)


def _scalars_from_psi4(
    psi4_s: jax.Array,
    c_occ_s: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    dot_prec: str = "highest",
) -> tuple[jax.Array, ...]:
    p0, gx_p, gy_p, gz_p = psi4_s[0], psi4_s[1], psi4_s[2], psi4_s[3]
    v0 = _xc_matmul(p0, c_occ_s.T, dot_prec)
    return (
        jnp.sum(p0 * p0, axis=-1),
        2.0 * jnp.sum(gx_p * p0, axis=-1),
        2.0 * jnp.sum(gy_p * p0, axis=-1),
        2.0 * jnp.sum(gz_p * p0, axis=-1),
        2.0 * (jnp.sum(gx_p * gx_p, axis=-1) + jnp.sum(hess1[0] * v0, axis=-1)),
        2.0 * (jnp.sum(gy_p * gy_p, axis=-1) + jnp.sum(hess1[1] * v0, axis=-1)),
        2.0 * (jnp.sum(gz_p * gz_p, axis=-1) + jnp.sum(hess1[2] * v0, axis=-1)),
        2.0 * (jnp.sum(gx_p * gy_p, axis=-1) + jnp.sum(hess2[0] * v0, axis=-1)),
        2.0 * (jnp.sum(gx_p * gz_p, axis=-1) + jnp.sum(hess2[1] * v0, axis=-1)),
        2.0 * (jnp.sum(gy_p * gz_p, axis=-1) + jnp.sum(hess2[2] * v0, axis=-1)),
    )


def _eval_block_closed(
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    factor_or_p: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    if use_mo:
        psi4 = _xc_matmul(
            phi4.reshape(4 * p_len, m_len),
            factor_or_p,
            dot_prec,
        ).reshape(4, p_len, factor_or_p.shape[1])
        chans = _scalars_from_psi4(psi4, factor_or_p, hess1, hess2, dot_prec)
    else:
        u4 = _xc_matmul(
            phi4.reshape(4 * p_len, m_len),
            factor_or_p,
            dot_prec,
        ).reshape(4, p_len, m_len)
        chans = _spin_scalars_from_u4(u4, phi4, hess1, hess2)
    exc_pp, v_xc = _pbe_closed_scalars(*chans, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta)

    e_blk = jnp.sum((w_c * chans[0] * exc_pp).astype(jnp.float64)) if need_energy else jnp.asarray(0.0, dtype=jnp.float64)
    if need_fock:
        phi = phi4[0]
        w_phi = (w_c * v_xc)[:, None] * phi
        v_blk = _xc_matmul(phi.T, w_phi, dot_prec).astype(jnp.float64)
    else:
        v_blk = jnp.zeros((m_len, m_len), dtype=jnp.float64)
    return e_blk, v_blk


def _eval_block_open(
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    fa_in: jax.Array,
    fb_in: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    if use_mo:
        na = fa_in.shape[1]
        c_ab = jnp.concatenate([fa_in, fb_in], axis=1)
        psi4 = _xc_matmul(
            phi4.reshape(4 * p_len, m_len),
            c_ab,
            dot_prec,
        ).reshape(4, p_len, na + fb_in.shape[1])
        chans_a = _scalars_from_psi4(psi4[:, :, :na], fa_in, hess1, hess2, dot_prec)
        chans_b = _scalars_from_psi4(psi4[:, :, na:], fb_in, hess1, hess2, dot_prec)
    else:
        p_ab = jnp.concatenate([fa_in, fb_in], axis=1)
        u4_ab = _xc_matmul(
            phi4.reshape(4 * p_len, m_len),
            p_ab,
            dot_prec,
        ).reshape(4, p_len, 2 * m_len)
        chans_a = _spin_scalars_from_u4(u4_ab[:, :, :m_len], phi4, hess1, hess2)
        chans_b = _spin_scalars_from_u4(u4_ab[:, :, m_len:], phi4, hess1, hess2)
    exc_pp, vx_a, vx_b = _pbe_open_scalars(*chans_a, *chans_b, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta)

    e_blk = (
        jnp.sum((w_c * (chans_a[0] + chans_b[0]) * exc_pp).astype(jnp.float64))
        if need_energy
        else jnp.asarray(0.0, dtype=jnp.float64)
    )
    if need_fock:
        phi = phi4[0]
        fa = (w_c * vx_a)[:, None] * phi
        fb = (w_c * vx_b)[:, None] * phi
        fab = jnp.concatenate([fa, fb], axis=1)
        vab_blk = _xc_matmul(phi.T, fab, dot_prec).astype(jnp.float64)
    else:
        vab_blk = jnp.zeros((m_len, 2 * m_len), dtype=jnp.float64)
    return e_blk, vab_blk


# ---------------------------------------------------------------------------
# Tier-1: Eager L2/VRAM Basis Kernels (Single-Block Non-Scan & Multi-Block Scan)
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("need_fock", "need_energy", "use_mo", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_xc_closed_eager_single(
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    factor_or_p: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    weights: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    return _eval_block_closed(
        need_fock, need_energy, use_mo, factor_or_p, phi4, hess1, hess2, weights,
        omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
    )


@partial(jax.jit, static_argnames=("need_fock", "need_energy", "use_mo", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_xc_open_eager_single(
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    fa_in: jax.Array,
    fb_in: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    weights: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m = fa_in.shape[0]
    e_out, vab = _eval_block_open(
        need_fock, need_energy, use_mo, fa_in, fb_in, phi4, hess1, hess2, weights,
        omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
    )
    return e_out, vab[:, :m], vab[:, m:]


@partial(jax.jit, static_argnames=("need_fock", "need_energy", "use_mo", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_closed_eager(
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    factor_or_p: jax.Array,
    phi4_blks: jax.Array,
    hess1_blks: jax.Array,
    hess2_blks: jax.Array,
    w_blks: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    m = factor_or_p.shape[0]
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    v0 = jnp.zeros((m, m), dtype=jnp.float64)

    def step_fn(carry, xs):
        e_acc, v_acc = carry
        p4, h1, h2, wc = xs
        de, dv = _eval_block_closed(
            need_fock, need_energy, use_mo, factor_or_p, p4, h1, h2, wc,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        return (e_acc + de, v_acc + dv), None

    (e_out, v_out), _ = jax.lax.scan(step_fn, (e0, v0), (phi4_blks, hess1_blks, hess2_blks, w_blks))
    return e_out, v_out


@partial(jax.jit, static_argnames=("need_fock", "need_energy", "use_mo", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_open_eager(
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    fa_in: jax.Array,
    fb_in: jax.Array,
    phi4_blks: jax.Array,
    hess1_blks: jax.Array,
    hess2_blks: jax.Array,
    w_blks: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m = fa_in.shape[0]
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    vab0 = jnp.zeros((m, 2 * m), dtype=jnp.float64)

    def step_fn(carry, xs):
        e_acc, vab_acc = carry
        p4, h1, h2, wc = xs
        de, dvab = _eval_block_open(
            need_fock, need_energy, use_mo, fa_in, fb_in, p4, h1, h2, wc,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        return (e_acc + de, vab_acc + dvab), None

    (e_out, vab_out), _ = jax.lax.scan(step_fn, (e0, vab0), (phi4_blks, hess1_blks, hess2_blks, w_blks))
    return e_out, vab_out[:, :m], vab_out[:, m:]


# ---------------------------------------------------------------------------
# Tier-2: `PointGroup`-Pruned Sparse (`M_SPARSE=256`) + Core Dense Kernels
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("dtype", "need_fock", "need_energy", "use_mo", "dot_prec", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_closed_sparse(
    dtype: jnp.dtype,
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    factor_or_p: jax.Array,
    sp_points: jax.Array,
    sp_weights: jax.Array,
    sp_sh_centers: jax.Array,
    sp_rad: jax.Array | None,
    sp_sh_exps: jax.Array | None,
    sp_sh_coefs: jax.Array | None,
    sp_loc_sh: jax.Array,
    sp_powers: jax.Array,
    sp_scales: jax.Array,
    sp_gidx: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    m = factor_or_p.shape[0]
    m_cap = sp_gidx.shape[1]
    m_ext = m + m_cap
    if use_mo:
        in_pad = jnp.pad(factor_or_p, ((0, m_cap), (0, 0)))
    else:
        in_pad = jnp.pad(factor_or_p, ((0, m_cap), (0, m_cap)))

    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    v0_ext = jnp.zeros((m_ext, m_ext), dtype=jnp.float64)

    def _eval_tile(carry, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c):
        e_acc, v_acc = carry
        phi4, hess1, hess2 = _reconstruct_sparse_tile(dtype, pts_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c)
        loc_in = in_pad[gidx_c] if use_mo else in_pad[gidx_c[:, None], gidx_c[None, :]]
        de, dv_loc = _eval_block_closed(
            need_fock, need_energy, use_mo, loc_in, phi4, hess1, hess2, w_c, dot_prec,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        if need_energy:
            e_acc = e_acc + de
        if need_fock:
            v_acc = v_acc.at[gidx_c[:, None], gidx_c[None, :]].add(dv_loc)
        return (e_acc, v_acc), None

    if sp_rad is not None:
        (e_out, v_ext), _ = jax.lax.scan(
            lambda c, xs: _eval_tile(c, *xs),
            (e0, v0_ext),
            (sp_points, sp_weights, sp_sh_centers, sp_rad, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    else:
        assert sp_sh_exps is not None and sp_sh_coefs is not None
        def step_stream(carry, xs):
            pts_c, w_c, ctr_c, exp_c, cof_c, lsh_c, pwr_c, scl_c, gidx_c = xs
            rad_c = _compute_radial_block(dtype, pts_c, ctr_c, exp_c, cof_c)
            return _eval_tile(carry, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c)
        (e_out, v_ext), _ = jax.lax.scan(
            step_stream,
            (e0, v0_ext),
            (sp_points, sp_weights, sp_sh_centers, sp_sh_exps, sp_sh_coefs, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    return e_out, v_ext[:m, :m]


@partial(jax.jit, static_argnames=("dtype", "need_fock", "need_energy", "use_mo", "dot_prec", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_open_sparse(
    dtype: jnp.dtype,
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    fa_in: jax.Array,
    fb_in: jax.Array,
    sp_points: jax.Array,
    sp_weights: jax.Array,
    sp_sh_centers: jax.Array,
    sp_rad: jax.Array | None,
    sp_sh_exps: jax.Array | None,
    sp_sh_coefs: jax.Array | None,
    sp_loc_sh: jax.Array,
    sp_powers: jax.Array,
    sp_scales: jax.Array,
    sp_gidx: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m = fa_in.shape[0]
    m_cap = sp_gidx.shape[1]
    m_ext = m + m_cap
    if use_mo:
        fa_pad = jnp.pad(fa_in, ((0, m_cap), (0, 0)))
        fb_pad = jnp.pad(fb_in, ((0, m_cap), (0, 0)))
    else:
        fa_pad = jnp.pad(fa_in, ((0, m_cap), (0, m_cap)))
        fb_pad = jnp.pad(fb_in, ((0, m_cap), (0, m_cap)))

    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    va0 = jnp.zeros((m_ext, m_ext), dtype=jnp.float64)
    vb0 = jnp.zeros((m_ext, m_ext), dtype=jnp.float64)

    def _eval_tile(carry, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c):
        e_acc, va_acc, vb_acc = carry
        phi4, hess1, hess2 = _reconstruct_sparse_tile(dtype, pts_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c)
        if use_mo:
            fa_loc = fa_pad[gidx_c]
            fb_loc = fb_pad[gidx_c]
        else:
            fa_loc = fa_pad[gidx_c[:, None], gidx_c[None, :]]
            fb_loc = fb_pad[gidx_c[:, None], gidx_c[None, :]]
        de, dvab_loc = _eval_block_open(
            need_fock, need_energy, use_mo, fa_loc, fb_loc, phi4, hess1, hess2, w_c, dot_prec,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        if need_energy:
            e_acc = e_acc + de
        if need_fock:
            r_idx = gidx_c[:, None]
            c_idx = gidx_c[None, :]
            va_acc = va_acc.at[r_idx, c_idx].add(dvab_loc[:, :m_cap])
            vb_acc = vb_acc.at[r_idx, c_idx].add(dvab_loc[:, m_cap:])
        return (e_acc, va_acc, vb_acc), None

    if sp_rad is not None:
        (e_out, va_ext, vb_ext), _ = jax.lax.scan(
            lambda c, xs: _eval_tile(c, *xs),
            (e0, va0, vb0),
            (sp_points, sp_weights, sp_sh_centers, sp_rad, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    else:
        assert sp_sh_exps is not None and sp_sh_coefs is not None
        def step_stream(carry, xs):
            pts_c, w_c, ctr_c, exp_c, cof_c, lsh_c, pwr_c, scl_c, gidx_c = xs
            rad_c = _compute_radial_block(dtype, pts_c, ctr_c, exp_c, cof_c)
            return _eval_tile(carry, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c)
        (e_out, va_ext, vb_ext), _ = jax.lax.scan(
            step_stream,
            (e0, va0, vb0),
            (sp_points, sp_weights, sp_sh_centers, sp_sh_exps, sp_sh_coefs, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    return e_out, va_ext[:m, :m], vb_ext[:m, :m]


@partial(jax.jit, static_argnames=("normalize", "dtype", "need_fock", "need_energy", "use_mo", "dot_prec", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_closed_cached(
    normalize: bool,
    dtype: jnp.dtype,
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    factor_or_p: jax.Array,
    points: jax.Array,
    weights: jax.Array,
    s_ctr: jax.Array, rad_s: jax.Array,
    p_ctr: jax.Array, rad_p: jax.Array,
    d_ctr: jax.Array, rad_d: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    m = factor_or_p.shape[0]
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    v0_mat = jnp.zeros((m, m), dtype=jnp.float64)

    def step_fn(carry: tuple[jax.Array, jax.Array], xs: tuple[jax.Array, ...]):
        e_acc, v_acc = carry
        pts_c, w_c, rs_c, rp_c, rd_c = xs
        phi4, hess1, hess2 = _reconstruct_all_basis_block(
            normalize, dtype, pts_c, s_ctr, rs_c, p_ctr, rp_c, d_ctr, rd_c
        )
        de, dv = _eval_block_closed(
            need_fock, need_energy, use_mo, factor_or_p, phi4, hess1, hess2, w_c, dot_prec,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        return (e_acc + de, v_acc + dv), None

    (e_out, v_out), _ = jax.lax.scan(
        step_fn, (e0, v0_mat), (points, weights, rad_s, rad_p, rad_d)
    )
    return e_out, v_out


@partial(jax.jit, static_argnames=("normalize", "dtype", "need_fock", "need_energy", "use_mo", "dot_prec", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_open_cached(
    normalize: bool,
    dtype: jnp.dtype,
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    fa_in: jax.Array,
    fb_in: jax.Array,
    points: jax.Array,
    weights: jax.Array,
    s_ctr: jax.Array, rad_s: jax.Array,
    p_ctr: jax.Array, rad_p: jax.Array,
    d_ctr: jax.Array, rad_d: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m = fa_in.shape[0]
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    vab0 = jnp.zeros((m, 2 * m), dtype=jnp.float64)

    def step_fn(carry: tuple[jax.Array, jax.Array], xs: tuple[jax.Array, ...]):
        e_acc, vab_acc = carry
        pts_c, w_c, rs_c, rp_c, rd_c = xs
        phi4, hess1, hess2 = _reconstruct_all_basis_block(
            normalize, dtype, pts_c, s_ctr, rs_c, p_ctr, rp_c, d_ctr, rd_c
        )
        de, dvab = _eval_block_open(
            need_fock, need_energy, use_mo, fa_in, fb_in, phi4, hess1, hess2, w_c, dot_prec,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        return (e_acc + de, vab_acc + dvab), None

    (e_out, vab_out), _ = jax.lax.scan(
        step_fn, (e0, vab0), (points, weights, rad_s, rad_p, rad_d)
    )
    return e_out, vab_out[:, :m], vab_out[:, m:]


@partial(jax.jit, static_argnames=("normalize", "dtype", "need_fock", "need_energy", "use_mo", "dot_prec", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_closed_streaming(
    normalize: bool,
    dtype: jnp.dtype,
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    factor_or_p: jax.Array,
    points: jax.Array,
    weights: jax.Array,
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    m = factor_or_p.shape[0]
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    v0_mat = jnp.zeros((m, m), dtype=jnp.float64)

    def step_fn(carry: tuple[jax.Array, jax.Array], xs: tuple[jax.Array, jax.Array]):
        e_acc, v_acc = carry
        pts_c, w_c = xs
        rs_c = _compute_radial_block(dtype, pts_c, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rp_c = _compute_radial_block(dtype, pts_c, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rd_c = _compute_radial_block(dtype, pts_c, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        phi4, hess1, hess2 = _reconstruct_all_basis_block(
            normalize, dtype, pts_c, s_ctr, rs_c, p_ctr, rp_c, d_ctr, rd_c
        )
        de, dv = _eval_block_closed(
            need_fock, need_energy, use_mo, factor_or_p, phi4, hess1, hess2, w_c, dot_prec,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        return (e_acc + de, v_acc + dv), None

    (e_out, v_out), _ = jax.lax.scan(step_fn, (e0, v0_mat), (points, weights))
    return e_out, v_out


@partial(jax.jit, static_argnames=("normalize", "dtype", "need_fock", "need_energy", "use_mo", "dot_prec", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_open_streaming(
    normalize: bool,
    dtype: jnp.dtype,
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    fa_in: jax.Array,
    fb_in: jax.Array,
    points: jax.Array,
    weights: jax.Array,
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m = fa_in.shape[0]
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    vab0 = jnp.zeros((m, 2 * m), dtype=jnp.float64)

    def step_fn(carry: tuple[jax.Array, jax.Array], xs: tuple[jax.Array, jax.Array]):
        e_acc, vab_acc = carry
        pts_c, w_c = xs
        rs_c = _compute_radial_block(dtype, pts_c, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rp_c = _compute_radial_block(dtype, pts_c, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rd_c = _compute_radial_block(dtype, pts_c, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        phi4, hess1, hess2 = _reconstruct_all_basis_block(
            normalize, dtype, pts_c, s_ctr, rs_c, p_ctr, rp_c, d_ctr, rd_c
        )
        de, dvab = _eval_block_open(
            need_fock, need_energy, use_mo, fa_in, fb_in, phi4, hess1, hess2, w_c, dot_prec,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        return (e_acc + de, vab_acc + dvab), None

    (e_out, vab_out), _ = jax.lax.scan(step_fn, (e0, vab0), (points, weights))
    return e_out, vab_out[:, :m], vab_out[:, m:]


# ---------------------------------------------------------------------------
# Public Dispatchers: `evaluate_xc_closed`, `evaluate_xc_open`, `evaluate_xc_forces`
# ---------------------------------------------------------------------------

@jax.jit
def _symmetrize_fock(v: jax.Array) -> jax.Array:
    """Fused symmetrization to avoid eager v.T + v + 0.5* temporaries on large N."""
    return 0.5 * (v + v.T)


def evaluate_xc_closed(
    cache: XCCache,
    rho_ao: jax.Array | np.ndarray,
    need_fock: bool = True,
    need_energy: bool = True,
    mo_occ: jax.Array | np.ndarray | None = None,
    dot_prec: str = "highest",
) -> tuple[jax.Array, jax.Array | None]:
    if cache.mode == "empty":
        z0 = jnp.asarray(0.0, dtype=jnp.float64)
        return z0, (jnp.zeros((cache.m, cache.m), dtype=jnp.float64) if need_fock else None)

    rs_kw = {"omega_rs": cache.omega_rs, "hf_alpha": cache.hf_alpha, "hf_beta": cache.hf_beta}

    if cache.mode == "pallas_sparse":
        assert cache.pallas_data is not None
        pbe_fn = _get_pbe_pointwise_fn(False, cache.omega_rs, cache.hf_alpha, cache.hf_beta)
        ibp_fn = _get_pbe_ibp_fn(False, cache.omega_rs, cache.hf_alpha, cache.hf_beta) if cache.pallas_data.ibp_mode else None
        return evaluate_pallas_xc_closed(
            cache.pallas_data,
            pbe_fn,
            rho_ao,
            need_fock=need_fock,
            need_energy=need_energy,
            mo_occ=mo_occ,
            dot_prec=dot_prec,
            ibp_closed_fn=ibp_fn,
        )

    use_mo = mo_occ is not None and mo_occ.shape[1] > 0
    in_arg = jnp.asarray(mo_occ if use_mo else rho_ao, dtype=cache.dtype)

    if cache.mode == "eager_single":
        assert cache.eager_phi4 is not None and cache.eager_hess1 is not None and cache.eager_hess2 is not None and cache.eager_weights is not None
        e_tot, v_xc = _eval_xc_closed_eager_single(
            need_fock, need_energy, use_mo, in_arg,
            cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights,
            **rs_kw,
        )
    elif cache.mode == "eager_scan":
        assert cache.eager_phi4 is not None and cache.eager_hess1 is not None and cache.eager_hess2 is not None and cache.eager_weights is not None
        e_tot, v_xc = _scan_xc_closed_eager(
            need_fock, need_energy, use_mo, in_arg,
            cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights,
            **rs_kw,
        )
    else:
        e_tot = jnp.asarray(0.0, dtype=jnp.float64)
        v_xc: jax.Array | None = None
        for tier in cache.sparse_tiers:
            e_sp, v_sp = _scan_xc_closed_sparse(
                cache.dtype, need_fock, need_energy, use_mo, in_arg,
                tier.points, tier.weights, tier.sh_centers, tier.rad, tier.sh_exps, tier.sh_coefs,
                tier.func_loc_sh, tier.func_powers, tier.func_scales, tier.func_gidx,
                dot_prec=dot_prec, **rs_kw,
            )
            e_tot = e_tot + e_sp
            if need_fock:
                v_xc = v_sp if v_xc is None else (v_xc + v_sp)

        if cache.points.shape[0] > 0:
            if cache.rad_s is not None and cache.rad_p is not None and cache.rad_d is not None:
                e_c, v_c = _scan_xc_closed_cached(
                    cache.normalize, cache.dtype, need_fock, need_energy, use_mo,
                    in_arg, cache.points, cache.weights,
                    cache.s_centers, cache.rad_s,
                    cache.p_centers, cache.rad_p,
                    cache.d_centers, cache.rad_d,
                    dot_prec=dot_prec, **rs_kw,
                )
            else:
                e_c, v_c = _scan_xc_closed_streaming(
                    cache.normalize, cache.dtype, need_fock, need_energy, use_mo,
                    in_arg, cache.points, cache.weights,
                    cache.s_centers, cache.s_exps, cache.s_coefs,
                    cache.p_centers, cache.p_exps, cache.p_coefs,
                    cache.d_centers, cache.d_exps, cache.d_coefs,
                    dot_prec=dot_prec, **rs_kw,
                )
            e_tot = e_tot + e_c
            if need_fock:
                v_xc = v_c if v_xc is None else (v_xc + v_c)

        if need_fock and v_xc is None:
            v_xc = jnp.zeros((cache.m, cache.m), dtype=jnp.float64)

    if not need_fock:
        return e_tot, None
    assert v_xc is not None
    return e_tot, _symmetrize_fock(v_xc)


def evaluate_xc_open(
    cache: XCCache,
    rho_a: jax.Array | np.ndarray,
    rho_b: jax.Array | np.ndarray,
    need_fock: bool = True,
    need_energy: bool = True,
    mo_occ_a: jax.Array | np.ndarray | None = None,
    mo_occ_b: jax.Array | np.ndarray | None = None,
    dot_prec: str = "highest",
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    if cache.mode == "empty":
        z0 = jnp.asarray(0.0, dtype=jnp.float64)
        zm = jnp.zeros((cache.m, cache.m), dtype=jnp.float64) if need_fock else None
        return z0, zm, zm

    rs_kw = {"omega_rs": cache.omega_rs, "hf_alpha": cache.hf_alpha, "hf_beta": cache.hf_beta}

    if cache.mode == "pallas_sparse":
        assert cache.pallas_data is not None
        pbe_fn = _get_pbe_pointwise_fn(True, cache.omega_rs, cache.hf_alpha, cache.hf_beta)
        ibp_fn = _get_pbe_ibp_fn(True, cache.omega_rs, cache.hf_alpha, cache.hf_beta) if cache.pallas_data.ibp_mode else None
        return evaluate_pallas_xc_open(
            cache.pallas_data,
            pbe_fn,
            rho_a,
            rho_b,
            need_fock=need_fock,
            need_energy=need_energy,
            mo_occ_a=mo_occ_a,
            mo_occ_b=mo_occ_b,
            dot_prec=dot_prec,
            ibp_open_fn=ibp_fn,
        )

    use_mo = (
        mo_occ_a is not None
        and mo_occ_b is not None
        and mo_occ_a.shape[1] > 0
        and mo_occ_b.shape[1] > 0
    )
    fa_in = jnp.asarray(mo_occ_a if use_mo else rho_a, dtype=cache.dtype)
    fb_in = jnp.asarray(mo_occ_b if use_mo else rho_b, dtype=cache.dtype)

    if cache.mode == "eager_single":
        assert cache.eager_phi4 is not None and cache.eager_hess1 is not None and cache.eager_hess2 is not None and cache.eager_weights is not None
        e_tot, va, vb = _eval_xc_open_eager_single(
            need_fock, need_energy, use_mo, fa_in, fb_in,
            cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights,
            **rs_kw,
        )
    elif cache.mode == "eager_scan":
        assert cache.eager_phi4 is not None and cache.eager_hess1 is not None and cache.eager_hess2 is not None and cache.eager_weights is not None
        e_tot, va, vb = _scan_xc_open_eager(
            need_fock, need_energy, use_mo, fa_in, fb_in,
            cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights,
            **rs_kw,
        )
    else:
        e_tot = jnp.asarray(0.0, dtype=jnp.float64)
        va = jnp.zeros((cache.m, cache.m), dtype=jnp.float64)
        vb = jnp.zeros((cache.m, cache.m), dtype=jnp.float64)
        for tier in cache.sparse_tiers:
            e_sp, va_sp, vb_sp = _scan_xc_open_sparse(
                cache.dtype, need_fock, need_energy, use_mo, fa_in, fb_in,
                tier.points, tier.weights, tier.sh_centers, tier.rad, tier.sh_exps, tier.sh_coefs,
                tier.func_loc_sh, tier.func_powers, tier.func_scales, tier.func_gidx,
                dot_prec=dot_prec, **rs_kw,
            )
            e_tot = e_tot + e_sp
            if need_fock:
                va = va + va_sp
                vb = vb + vb_sp

        if cache.points.shape[0] > 0:
            if cache.rad_s is not None and cache.rad_p is not None and cache.rad_d is not None:
                e_c, va_c, vb_c = _scan_xc_open_cached(
                    cache.normalize, cache.dtype, need_fock, need_energy, use_mo,
                    fa_in, fb_in, cache.points, cache.weights,
                    cache.s_centers, cache.rad_s,
                    cache.p_centers, cache.rad_p,
                    cache.d_centers, cache.rad_d,
                    dot_prec=dot_prec, **rs_kw,
                )
            else:
                e_c, va_c, vb_c = _scan_xc_open_streaming(
                    cache.normalize, cache.dtype, need_fock, need_energy, use_mo,
                    fa_in, fb_in, cache.points, cache.weights,
                    cache.s_centers, cache.s_exps, cache.s_coefs,
                    cache.p_centers, cache.p_exps, cache.p_coefs,
                    cache.d_centers, cache.d_exps, cache.d_coefs,
                    dot_prec=dot_prec, **rs_kw,
                )
            e_tot = e_tot + e_c
            if need_fock:
                va = va + va_c
                vb = vb + vb_c

    if not need_fock:
        return e_tot, None, None
    return e_tot, _symmetrize_fock(va), _symmetrize_fock(vb)


# ---------------------------------------------------------------------------
# Endpoint-Interpolated Multi-Lambda XC Energy (Rho Linear Search Fast Path)
# ---------------------------------------------------------------------------

def _density_grad_from_v0(
    v0: jax.Array,
    phi4: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return (
        jnp.sum(phi4[0] * v0, axis=-1),
        2.0 * jnp.sum(phi4[1] * v0, axis=-1),
        2.0 * jnp.sum(phi4[2] * v0, axis=-1),
        2.0 * jnp.sum(phi4[3] * v0, axis=-1),
    )


def _prep_ls_block_closed(
    p0: jax.Array, dp: jax.Array, phi4: jax.Array
) -> tuple[jax.Array, jax.Array]:
    m_len = phi4.shape[2]
    p0d = jnp.concatenate([p0, dp], axis=1)
    v0_0d = jnp.matmul(phi4[0], p0d, precision=jax.lax.Precision.HIGHEST)
    c0 = jnp.stack(_density_grad_from_v0(v0_0d[:, :m_len], phi4), axis=0)
    dc = jnp.stack(_density_grad_from_v0(v0_0d[:, m_len:], phi4), axis=0)
    return c0, dc


def _prep_ls_block_open(
    pa0: jax.Array, pb0: jax.Array, dpa: jax.Array, dpb: jax.Array, phi4: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    m_len = phi4.shape[2]
    p0d = jnp.concatenate([pa0, pb0, dpa, dpb], axis=1)
    v0_0d = jnp.matmul(phi4[0], p0d, precision=jax.lax.Precision.HIGHEST)
    ca0 = jnp.stack(_density_grad_from_v0(v0_0d[:, 0:m_len], phi4), axis=0)
    cb0 = jnp.stack(_density_grad_from_v0(v0_0d[:, m_len : 2 * m_len], phi4), axis=0)
    dca = jnp.stack(_density_grad_from_v0(v0_0d[:, 2 * m_len : 3 * m_len], phi4), axis=0)
    dcb = jnp.stack(_density_grad_from_v0(v0_0d[:, 3 * m_len : 4 * m_len], phi4), axis=0)
    return ca0, cb0, dca, dcb


def _eval_ls_scalars_closed(
    c0: jax.Array,
    dc: jax.Array,
    w_c: jax.Array,
    lambdas: jax.Array,
    use_f64: bool = False,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    dt = jnp.float64 if use_f64 else c0.dtype
    lam_b = lambdas[:, None].astype(dt)
    c_lam = tuple(c0[i][None, :].astype(dt) + lam_b * dc[i][None, :].astype(dt) for i in range(4))
    z = jnp.zeros_like(c_lam[0])
    exc_pp, _ = _pbe_closed_scalars(
        *c_lam, z, z, z, z, z, z, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )
    return jnp.sum((w_c[None, :].astype(jnp.float64) * c_lam[0].astype(jnp.float64) * exc_pp.astype(jnp.float64)), axis=1)


def _eval_ls_scalars_open(
    ca0: jax.Array,
    cb0: jax.Array,
    dca: jax.Array,
    dcb: jax.Array,
    w_c: jax.Array,
    lambdas: jax.Array,
    use_f64: bool = False,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    dt = jnp.float64 if use_f64 else ca0.dtype
    lam_b = lambdas[:, None].astype(dt)
    ca_lam = tuple(ca0[i][None, :].astype(dt) + lam_b * dca[i][None, :].astype(dt) for i in range(4))
    cb_lam = tuple(cb0[i][None, :].astype(dt) + lam_b * dcb[i][None, :].astype(dt) for i in range(4))
    z = jnp.zeros_like(ca_lam[0])
    exc_pp, _, _ = _pbe_open_scalars(
        *ca_lam, z, z, z, z, z, z, *cb_lam, z, z, z, z, z, z,
        omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
    )
    return jnp.sum(
        w_c[None, :].astype(jnp.float64) * (ca_lam[0].astype(jnp.float64) + cb_lam[0].astype(jnp.float64)) * exc_pp.astype(jnp.float64),
        axis=1,
    )


@jax.jit
def _prep_xc_ls_closed_single(p0: jax.Array, dp: jax.Array, phi4: jax.Array) -> tuple[jax.Array, jax.Array]:
    return _prep_ls_block_closed(p0, dp, phi4)


@jax.jit
def _prep_xc_ls_open_single(
    pa0: jax.Array, pb0: jax.Array, dpa: jax.Array, dpb: jax.Array, phi4: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return _prep_ls_block_open(pa0, pb0, dpa, dpb, phi4)


@jax.jit
def _prep_xc_ls_closed_scan(p0: jax.Array, dp: jax.Array, phi4_blks: jax.Array) -> tuple[jax.Array, jax.Array]:
    def step_fn(_, p4):
        return None, _prep_ls_block_closed(p0, dp, p4)

    _, (c0_blks, dc_blks) = jax.lax.scan(step_fn, None, phi4_blks)
    return c0_blks, dc_blks


@jax.jit
def _prep_xc_ls_open_scan(
    pa0: jax.Array, pb0: jax.Array, dpa: jax.Array, dpb: jax.Array, phi4_blks: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    def step_fn(_, p4):
        return None, _prep_ls_block_open(pa0, pb0, dpa, dpb, p4)

    _, (ca0_blks, cb0_blks, dca_blks, dcb_blks) = jax.lax.scan(step_fn, None, phi4_blks)
    return ca0_blks, cb0_blks, dca_blks, dcb_blks


@partial(jax.jit, static_argnames=("use_f64", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_xc_ls_closed_prepared_single(
    c0: jax.Array,
    dc: jax.Array,
    w_c: jax.Array,
    lambdas: jax.Array,
    use_f64: bool = False,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    return _eval_ls_scalars_closed(
        c0, dc, w_c, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


@partial(jax.jit, static_argnames=("use_f64", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_xc_ls_open_prepared_single(
    ca0: jax.Array,
    cb0: jax.Array,
    dca: jax.Array,
    dcb: jax.Array,
    w_c: jax.Array,
    lambdas: jax.Array,
    use_f64: bool = False,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    return _eval_ls_scalars_open(
        ca0, cb0, dca, dcb, w_c, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


@partial(jax.jit, static_argnames=("use_f64", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_xc_ls_closed_prepared_scan(
    c0_blks: jax.Array,
    dc_blks: jax.Array,
    w_blks: jax.Array,
    lambdas: jax.Array,
    use_f64: bool = False,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    e0 = jnp.zeros((lambdas.shape[0],), dtype=jnp.float64)

    def step_fn(e_acc, xs):
        c0, dc, wc = xs
        return (
            e_acc
            + _eval_ls_scalars_closed(
                c0, dc, wc, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
            ),
            None,
        )

    e_out, _ = jax.lax.scan(step_fn, e0, (c0_blks, dc_blks, w_blks))
    return e_out


@partial(jax.jit, static_argnames=("use_f64", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_xc_ls_open_prepared_scan(
    ca0_blks: jax.Array,
    cb0_blks: jax.Array,
    dca_blks: jax.Array,
    dcb_blks: jax.Array,
    w_blks: jax.Array,
    lambdas: jax.Array,
    use_f64: bool = False,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    e0 = jnp.zeros((lambdas.shape[0],), dtype=jnp.float64)

    def step_fn(e_acc, xs):
        ca0, cb0, dca, dcb, wc = xs
        return (
            e_acc
            + _eval_ls_scalars_open(
                ca0, cb0, dca, dcb, wc, lambdas, use_f64=use_f64,
                omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
            ),
            None,
        )

    e_out, _ = jax.lax.scan(step_fn, e0, (ca0_blks, cb0_blks, dca_blks, dcb_blks, w_blks))
    return e_out


def prepare_xc_line_search_closed(
    cache: XCCache,
    rho0: jax.Array,
    rho1: jax.Array,
) -> tuple[str, tuple[Any, ...]] | None:
    """Precompute `(c0, dc)` density/gradient scalars once per SCF step for fast multi-lambda XC line search."""
    if cache.mode not in ("eager_single", "eager_scan"):
        return None
    assert cache.eager_phi4 is not None and cache.eager_weights is not None
    p0 = jnp.asarray(rho0, dtype=cache.dtype)
    dp = jnp.asarray(rho1 - rho0, dtype=cache.dtype)
    rs_tup = (cache.omega_rs, cache.hf_alpha, cache.hf_beta)
    if cache.mode == "eager_single":
        c0, dc = _prep_xc_ls_closed_single(p0, dp, cache.eager_phi4)
        return ("single", (c0, dc, cache.eager_weights, rs_tup))
    c0, dc = _prep_xc_ls_closed_scan(p0, dp, cache.eager_phi4)
    return ("scan", (c0, dc, cache.eager_weights, rs_tup))


def prepare_xc_line_search_open(
    cache: XCCache,
    rho_a0: jax.Array,
    rho_b0: jax.Array,
    rho_a1: jax.Array,
    rho_b1: jax.Array,
) -> tuple[str, tuple[Any, ...]] | None:
    """Precompute open-shell `(ca0, cb0, dca, dcb)` scalars once per SCF step for fast multi-lambda XC line search."""
    if cache.mode not in ("eager_single", "eager_scan"):
        return None
    assert cache.eager_phi4 is not None and cache.eager_weights is not None
    pa0 = jnp.asarray(rho_a0, dtype=cache.dtype)
    pb0 = jnp.asarray(rho_b0, dtype=cache.dtype)
    dpa = jnp.asarray(rho_a1 - rho_a0, dtype=cache.dtype)
    dpb = jnp.asarray(rho_b1 - rho_b0, dtype=cache.dtype)
    rs_tup = (cache.omega_rs, cache.hf_alpha, cache.hf_beta)
    if cache.mode == "eager_single":
        ca0, cb0, dca, dcb = _prep_xc_ls_open_single(pa0, pb0, dpa, dpb, cache.eager_phi4)
        return ("single", (ca0, cb0, dca, dcb, cache.eager_weights, rs_tup))
    ca0, cb0, dca, dcb = _prep_xc_ls_open_scan(pa0, pb0, dpa, dpb, cache.eager_phi4)
    return ("scan", (ca0, cb0, dca, dcb, cache.eager_weights, rs_tup))


def eval_xc_line_search_prepared(
    prepared: tuple[str, tuple[Any, ...]],
    lambdas: jax.Array,
    use_f64: bool = False,
) -> jax.Array:
    """Evaluate `Exc(rho0 + lam*(rho1 - rho0))` from precomputed line-search scalars (zero GEMMs)."""
    kind, arrays = prepared
    if len(arrays) == 4:
        c0, dc, w, (omega_rs, hf_alpha, hf_beta) = arrays
        if kind == "single":
            return _eval_xc_ls_closed_prepared_single(
                c0, dc, w, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
            )
        return _eval_xc_ls_closed_prepared_scan(
            c0, dc, w, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )
    ca0, cb0, dca, dcb, w, (omega_rs, hf_alpha, hf_beta) = arrays
    if kind == "single":
        return _eval_xc_ls_open_prepared_single(
            ca0, cb0, dca, dcb, w, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )
    return _eval_xc_ls_open_prepared_scan(
        ca0, cb0, dca, dcb, w, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


# ---------------------------------------------------------------------------
# Fixed-Grid White-Bird PBE XC Forces (`g2g` Mode 2 — Eager, Sparse & Core)
# ---------------------------------------------------------------------------

def _forces_block_closed(
    p_ao: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    u4 = jnp.matmul(phi4.reshape(4 * p_len, m_len), p_ao, precision=jax.lax.Precision.HIGHEST).reshape(4, p_len, m_len)
    v0 = u4[0]
    phi, gx, gy, gz = phi4[0], phi4[1], phi4[2], phi4[3]
    big_gx, big_gy, big_gz = u4[1], u4[2], u4[3]
    rho = jnp.sum(phi * v0, axis=-1)
    grad = 2.0 * jnp.stack([jnp.sum(gx * v0, axis=-1), jnp.sum(gy * v0, axis=-1), jnp.sum(gz * v0, axis=-1)], axis=-1)
    dd1 = 2.0 * jnp.stack([
        jnp.sum(gx * big_gx + hess1[0] * v0, axis=-1),
        jnp.sum(gy * big_gy + hess1[1] * v0, axis=-1),
        jnp.sum(gz * big_gz + hess1[2] * v0, axis=-1),
    ], axis=-1)
    dd2 = 2.0 * jnp.stack([
        jnp.sum(gx * big_gy + hess2[0] * v0, axis=-1),
        jnp.sum(gx * big_gz + hess2[1] * v0, axis=-1),
        jnp.sum(gy * big_gz + hess2[2] * v0, axis=-1),
    ], axis=-1)
    _, v_xc = _pbe_closed_pointwise(
        rho, grad, dd1, dd2, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )
    wv = jnp.asarray(-2.0, dtype=phi4.dtype) * ((w_c * v_xc)[:, None] * v0)
    return jnp.einsum("pm,cpm->mc", wv, phi4[1:4], precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)


def _forces_block_open(
    pa_ao: jax.Array,
    pb_ao: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    p_ab = jnp.concatenate([pa_ao, pb_ao], axis=1)
    u4_ab = jnp.matmul(phi4.reshape(4 * p_len, m_len), p_ab, precision=jax.lax.Precision.HIGHEST).reshape(4, p_len, 2 * m_len)
    u4_a, u4_b = u4_ab[:, :, :m_len], u4_ab[:, :, m_len:]
    phi, gx, gy, gz = phi4[0], phi4[1], phi4[2], phi4[3]

    def _mom(u4_s):
        v0 = u4_s[0]
        bgx, bgy, bgz = u4_s[1], u4_s[2], u4_s[3]
        rho = jnp.sum(phi * v0, axis=-1)
        grad = 2.0 * jnp.stack([jnp.sum(gx * v0, axis=-1), jnp.sum(gy * v0, axis=-1), jnp.sum(gz * v0, axis=-1)], axis=-1)
        dd1 = 2.0 * jnp.stack([
            jnp.sum(gx * bgx + hess1[0] * v0, axis=-1),
            jnp.sum(gy * bgy + hess1[1] * v0, axis=-1),
            jnp.sum(gz * bgz + hess1[2] * v0, axis=-1),
        ], axis=-1)
        dd2 = 2.0 * jnp.stack([
            jnp.sum(gx * bgy + hess2[0] * v0, axis=-1),
            jnp.sum(gx * bgz + hess2[1] * v0, axis=-1),
            jnp.sum(gy * bgz + hess2[2] * v0, axis=-1),
        ], axis=-1)
        return v0, rho, grad, dd1, dd2

    v0_a, ra, ga, d1a, d2a = _mom(u4_a)
    v0_b, rb, gb, d1b, d2b = _mom(u4_b)
    _, vx_a, vx_b = _pbe_open_pointwise(
        ra, ga, d1a, d2a, rb, gb, d1b, d2b, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )
    wv = jnp.asarray(-2.0, dtype=phi4.dtype) * ((w_c * vx_a)[:, None] * v0_a + (w_c * vx_b)[:, None] * v0_b)
    return jnp.einsum("pm,cpm->mc", wv, phi4[1:4], precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)


def _forces_block_closed_mo(
    c_occ: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    """Occupied-MO-factorized closed-shell XC forces (`nco` cols, zero `(P, M)` gradient transpose)."""
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    psi4 = _xc_matmul(phi4.reshape(4 * p_len, m_len), c_occ, "highest").reshape(4, p_len, c_occ.shape[1])
    chans = _scalars_from_psi4(psi4, c_occ, hess1, hess2, "highest")
    _, v_xc = _pbe_closed_scalars(*chans, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta)
    w_psi = (jnp.asarray(-2.0, dtype=phi4.dtype) * (w_c * v_xc))[:, None] * psi4[0]
    mx = _xc_matmul(w_psi.T, phi4[1], "highest")
    my = _xc_matmul(w_psi.T, phi4[2], "highest")
    mz = _xc_matmul(w_psi.T, phi4[3], "highest")
    c_t = c_occ.T
    return jnp.stack(
        [jnp.sum(c_t * mx, axis=0), jnp.sum(c_t * my, axis=0), jnp.sum(c_t * mz, axis=0)],
        axis=-1,
    ).astype(jnp.float64)


def _forces_block_open_mo(
    ca_occ: jax.Array,
    cb_occ: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    """Occupied-MO-factorized open-shell XC forces (`na + nb` cols, zero `(P, M)` gradient transpose)."""
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    na = ca_occ.shape[1]
    c_ab = jnp.concatenate([ca_occ, cb_occ], axis=1)
    psi4 = _xc_matmul(phi4.reshape(4 * p_len, m_len), c_ab, "highest").reshape(4, p_len, na + cb_occ.shape[1])
    chans_a = _scalars_from_psi4(psi4[:, :, :na], ca_occ, hess1, hess2, "highest")
    chans_b = _scalars_from_psi4(psi4[:, :, na:], cb_occ, hess1, hess2, "highest")
    _, vx_a, vx_b = _pbe_open_scalars(*chans_a, *chans_b, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta)
    neg2 = jnp.asarray(-2.0, dtype=phi4.dtype)
    w_psi_ab = jnp.concatenate(
        [
            (neg2 * (w_c * vx_a))[:, None] * psi4[0, :, :na],
            (neg2 * (w_c * vx_b))[:, None] * psi4[0, :, na:],
        ],
        axis=1,
    )
    mx = _xc_matmul(w_psi_ab.T, phi4[1], "highest")
    my = _xc_matmul(w_psi_ab.T, phi4[2], "highest")
    mz = _xc_matmul(w_psi_ab.T, phi4[3], "highest")
    c_t = c_ab.T
    return jnp.stack(
        [jnp.sum(c_t * mx, axis=0), jnp.sum(c_t * my, axis=0), jnp.sum(c_t * mz, axis=0)],
        axis=-1,
    ).astype(jnp.float64)


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _forces_closed_eager_single_mo(
    c_occ: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    return _forces_block_closed_mo(
        c_occ, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _forces_open_eager_single_mo(
    ca_occ: jax.Array,
    cb_occ: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    return _forces_block_open_mo(
        ca_occ, cb_occ, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _scan_forces_closed_eager_mo(
    c_occ: jax.Array,
    p4_b: jax.Array,
    h1_b: jax.Array,
    h2_b: jax.Array,
    w_b: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    f0 = jnp.zeros((c_occ.shape[0], 3), dtype=jnp.float64)
    f_out, _ = jax.lax.scan(
        lambda acc, xs: (
            acc
            + _forces_block_closed_mo(
                c_occ, xs[0], xs[1], xs[2], xs[3], omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
            ),
            None,
        ),
        f0, (p4_b, h1_b, h2_b, w_b),
    )
    return f_out


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _scan_forces_open_eager_mo(
    ca_occ: jax.Array,
    cb_occ: jax.Array,
    p4_b: jax.Array,
    h1_b: jax.Array,
    h2_b: jax.Array,
    w_b: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    f0 = jnp.zeros((ca_occ.shape[0], 3), dtype=jnp.float64)
    f_out, _ = jax.lax.scan(
        lambda acc, xs: (
            acc
            + _forces_block_open_mo(
                ca_occ, cb_occ, xs[0], xs[1], xs[2], xs[3],
                omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
            ),
            None,
        ),
        f0, (p4_b, h1_b, h2_b, w_b),
    )
    return f_out


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _forces_closed_eager_single(
    p_ao: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    return _forces_block_closed(
        p_ao, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _forces_open_eager_single(
    pa_ao: jax.Array,
    pb_ao: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    return _forces_block_open(
        pa_ao, pb_ao, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _scan_forces_closed_eager(
    p_ao: jax.Array,
    p4_b: jax.Array,
    h1_b: jax.Array,
    h2_b: jax.Array,
    w_b: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    f0 = jnp.zeros((p_ao.shape[0], 3), dtype=jnp.float64)
    f_out, _ = jax.lax.scan(
        lambda acc, xs: (
            acc
            + _forces_block_closed(
                p_ao, xs[0], xs[1], xs[2], xs[3], omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
            ),
            None,
        ),
        f0, (p4_b, h1_b, h2_b, w_b),
    )
    return f_out


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _scan_forces_open_eager(
    pa_ao: jax.Array,
    pb_ao: jax.Array,
    p4_b: jax.Array,
    h1_b: jax.Array,
    h2_b: jax.Array,
    w_b: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    f0 = jnp.zeros((pa_ao.shape[0], 3), dtype=jnp.float64)
    f_out, _ = jax.lax.scan(
        lambda acc, xs: (
            acc
            + _forces_block_open(
                pa_ao, pb_ao, xs[0], xs[1], xs[2], xs[3],
                omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
            ),
            None,
        ),
        f0, (p4_b, h1_b, h2_b, w_b),
    )
    return f_out


@partial(jax.jit, static_argnames=("dtype", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_forces_closed_sparse(
    dtype: jnp.dtype,
    p_ao: jax.Array,
    sp_points: jax.Array,
    sp_weights: jax.Array,
    sp_sh_centers: jax.Array,
    sp_rad: jax.Array | None,
    sp_sh_exps: jax.Array | None,
    sp_sh_coefs: jax.Array | None,
    sp_loc_sh: jax.Array,
    sp_powers: jax.Array,
    sp_scales: jax.Array,
    sp_gidx: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    m = p_ao.shape[0]
    m_cap = sp_gidx.shape[1]
    p_pad = jnp.pad(p_ao, ((0, m_cap), (0, m_cap)))
    f0 = jnp.zeros((m + m_cap, 3), dtype=jnp.float64)

    def _eval_tile(f_acc, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c):
        phi4, hess1, hess2 = _reconstruct_sparse_tile(dtype, pts_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c)
        p_loc = p_pad[gidx_c[:, None], gidx_c[None, :]]
        df_loc = _forces_block_closed(
            p_loc, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )
        return f_acc.at[gidx_c].add(df_loc), None

    if sp_rad is not None:
        f_ext, _ = jax.lax.scan(
            lambda acc, xs: _eval_tile(acc, *xs),
            f0, (sp_points, sp_weights, sp_sh_centers, sp_rad, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    else:
        assert sp_sh_exps is not None and sp_sh_coefs is not None
        def step_stream(f_acc, xs):
            pts_c, w_c, ctr_c, exp_c, cof_c, lsh_c, pwr_c, scl_c, gidx_c = xs
            rad_c = _compute_radial_block(dtype, pts_c, ctr_c, exp_c, cof_c)
            return _eval_tile(f_acc, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c)
        f_ext, _ = jax.lax.scan(
            step_stream,
            f0, (sp_points, sp_weights, sp_sh_centers, sp_sh_exps, sp_sh_coefs, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    return f_ext[:m]


@partial(jax.jit, static_argnames=("dtype", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_forces_open_sparse(
    dtype: jnp.dtype,
    pa_ao: jax.Array,
    pb_ao: jax.Array,
    sp_points: jax.Array,
    sp_weights: jax.Array,
    sp_sh_centers: jax.Array,
    sp_rad: jax.Array | None,
    sp_sh_exps: jax.Array | None,
    sp_sh_coefs: jax.Array | None,
    sp_loc_sh: jax.Array,
    sp_powers: jax.Array,
    sp_scales: jax.Array,
    sp_gidx: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    m = pa_ao.shape[0]
    m_cap = sp_gidx.shape[1]
    pa_pad = jnp.pad(pa_ao, ((0, m_cap), (0, m_cap)))
    pb_pad = jnp.pad(pb_ao, ((0, m_cap), (0, m_cap)))
    f0 = jnp.zeros((m + m_cap, 3), dtype=jnp.float64)

    def _eval_tile(f_acc, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c):
        phi4, hess1, hess2 = _reconstruct_sparse_tile(dtype, pts_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c)
        pa_loc = pa_pad[gidx_c[:, None], gidx_c[None, :]]
        pb_loc = pb_pad[gidx_c[:, None], gidx_c[None, :]]
        df_loc = _forces_block_open(
            pa_loc, pb_loc, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )
        return f_acc.at[gidx_c].add(df_loc), None

    if sp_rad is not None:
        f_ext, _ = jax.lax.scan(
            lambda acc, xs: _eval_tile(acc, *xs),
            f0, (sp_points, sp_weights, sp_sh_centers, sp_rad, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    else:
        assert sp_sh_exps is not None and sp_sh_coefs is not None
        def step_stream(f_acc, xs):
            pts_c, w_c, ctr_c, exp_c, cof_c, lsh_c, pwr_c, scl_c, gidx_c = xs
            rad_c = _compute_radial_block(dtype, pts_c, ctr_c, exp_c, cof_c)
            return _eval_tile(f_acc, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c)
        f_ext, _ = jax.lax.scan(
            step_stream,
            f0, (sp_points, sp_weights, sp_sh_centers, sp_sh_exps, sp_sh_coefs, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    return f_ext[:m]


@partial(jax.jit, static_argnames=("normalize", "dtype", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_forces_closed(
    normalize: bool,
    dtype: jnp.dtype,
    p_ao: jax.Array,
    points: jax.Array,
    weights: jax.Array,
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array, rad_s: jax.Array | None,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array, rad_p: jax.Array | None,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array, rad_d: jax.Array | None,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    f0 = jnp.zeros((p_ao.shape[0], 3), dtype=jnp.float64)
    has_rad = rad_s is not None and rad_p is not None and rad_d is not None

    def _step_from_rad(f_acc, pts_c, w_c, rs_c, rp_c, rd_c):
        phi4, hess1, hess2 = _reconstruct_all_basis_block(
            normalize, dtype, pts_c, s_ctr, rs_c, p_ctr, rp_c, d_ctr, rd_c
        )
        return (
            f_acc
            + _forces_block_closed(
                p_ao, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
            ),
            None,
        )

    if has_rad:
        f_out, _ = jax.lax.scan(
            lambda acc, xs: _step_from_rad(acc, xs[0], xs[1], xs[2], xs[3], xs[4]),
            f0, (points, weights, rad_s, rad_p, rad_d),
        )
    else:
        def _stream_step(acc, xs):
            pts_c, w_c = xs
            rs_c = _compute_radial_block(dtype, pts_c, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
            rp_c = _compute_radial_block(dtype, pts_c, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
            rd_c = _compute_radial_block(dtype, pts_c, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
            return _step_from_rad(acc, pts_c, w_c, rs_c, rp_c, rd_c)

        f_out, _ = jax.lax.scan(_stream_step, f0, (points, weights))
    return f_out


@partial(jax.jit, static_argnames=("normalize", "dtype", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_forces_open(
    normalize: bool,
    dtype: jnp.dtype,
    pa_ao: jax.Array,
    pb_ao: jax.Array,
    points: jax.Array,
    weights: jax.Array,
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array, rad_s: jax.Array | None,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array, rad_p: jax.Array | None,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array, rad_d: jax.Array | None,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    f0 = jnp.zeros((pa_ao.shape[0], 3), dtype=jnp.float64)
    has_rad = rad_s is not None and rad_p is not None and rad_d is not None

    def _step_from_rad(f_acc, pts_c, w_c, rs_c, rp_c, rd_c):
        phi4, hess1, hess2 = _reconstruct_all_basis_block(
            normalize, dtype, pts_c, s_ctr, rs_c, p_ctr, rp_c, d_ctr, rd_c
        )
        return (
            f_acc
            + _forces_block_open(
                pa_ao, pb_ao, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
            ),
            None,
        )

    if has_rad:
        f_out, _ = jax.lax.scan(
            lambda acc, xs: _step_from_rad(acc, xs[0], xs[1], xs[2], xs[3], xs[4]),
            f0, (points, weights, rad_s, rad_p, rad_d),
        )
    else:
        def _stream_step(acc, xs):
            pts_c, w_c = xs
            rs_c = _compute_radial_block(dtype, pts_c, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
            rp_c = _compute_radial_block(dtype, pts_c, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
            rd_c = _compute_radial_block(dtype, pts_c, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
            return _step_from_rad(acc, pts_c, w_c, rs_c, rp_c, rd_c)

        f_out, _ = jax.lax.scan(_stream_step, f0, (points, weights))
    return f_out


def evaluate_xc_forces(
    cache: XCCache,
    func_atom: np.ndarray,
    natom: int,
    rho_a: jax.Array | np.ndarray,
    rho_b: jax.Array | np.ndarray | None = None,
    mo_occ_a: jax.Array | np.ndarray | None = None,
    mo_occ_b: jax.Array | np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate fixed-grid XC energy gradient `(natom, 3)` in Hartree/Bohr (`g2g` mode 2)."""
    if cache.mode == "empty":
        return np.zeros((natom, 3), dtype=np.float64)

    ra_j = jnp.asarray(rho_a, dtype=cache.dtype)
    rb_j = jnp.asarray(rho_b, dtype=cache.dtype) if rho_b is not None else None
    rs_kw = {"omega_rs": cache.omega_rs, "hf_alpha": cache.hf_alpha, "hf_beta": cache.hf_beta}

    if cache.mode == "eager_single":
        assert cache.eager_phi4 is not None and cache.eager_hess1 is not None and cache.eager_hess2 is not None and cache.eager_weights is not None
        if rb_j is None:
            if mo_occ_a is not None and mo_occ_a.shape[1] > 0:
                f_mu_j = _forces_closed_eager_single_mo(
                    jnp.asarray(mo_occ_a, dtype=cache.dtype),
                    cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw,
                )
            else:
                f_mu_j = _forces_closed_eager_single(
                    ra_j, cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw
                )
        else:
            if mo_occ_a is not None and mo_occ_b is not None and mo_occ_a.shape[1] > 0 and mo_occ_b.shape[1] > 0:
                f_mu_j = _forces_open_eager_single_mo(
                    jnp.asarray(mo_occ_a, dtype=cache.dtype),
                    jnp.asarray(mo_occ_b, dtype=cache.dtype),
                    cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw,
                )
            else:
                f_mu_j = _forces_open_eager_single(
                    ra_j, rb_j, cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw
                )
    elif cache.mode == "eager_scan":
        assert cache.eager_phi4 is not None and cache.eager_hess1 is not None and cache.eager_hess2 is not None and cache.eager_weights is not None
        if rb_j is None:
            if mo_occ_a is not None and mo_occ_a.shape[1] > 0:
                f_mu_j = _scan_forces_closed_eager_mo(
                    jnp.asarray(mo_occ_a, dtype=cache.dtype),
                    cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw,
                )
            else:
                f_mu_j = _scan_forces_closed_eager(
                    ra_j, cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw
                )
        else:
            if mo_occ_a is not None and mo_occ_b is not None and mo_occ_a.shape[1] > 0 and mo_occ_b.shape[1] > 0:
                f_mu_j = _scan_forces_open_eager_mo(
                    jnp.asarray(mo_occ_a, dtype=cache.dtype),
                    jnp.asarray(mo_occ_b, dtype=cache.dtype),
                    cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw,
                )
            else:
                f_mu_j = _scan_forces_open_eager(
                    ra_j, rb_j, cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw
                )
    elif cache.mode == "pallas_sparse":
        assert cache.pallas_data is not None
        pbe_fn = _get_pbe_pointwise_fn(rb_j is not None, cache.omega_rs, cache.hf_alpha, cache.hf_beta)
        ibp_fn = _get_pbe_ibp_fn(rb_j is not None, cache.omega_rs, cache.hf_alpha, cache.hf_beta) if cache.pallas_data.ibp_mode else None
        f_mu_j = evaluate_pallas_xc_forces(
            cache.pallas_data,
            pbe_fn,
            ra_j,
            rb_j,
            ibp_fn=ibp_fn,
        )
    else:
        f_mu_j = jnp.zeros((cache.m, 3), dtype=jnp.float64)
        for tier in cache.sparse_tiers:
            if rb_j is None:
                f_mu_j = f_mu_j + _scan_forces_closed_sparse(
                    cache.dtype, ra_j,
                    tier.points, tier.weights, tier.sh_centers, tier.rad, tier.sh_exps, tier.sh_coefs,
                    tier.func_loc_sh, tier.func_powers, tier.func_scales, tier.func_gidx,
                    **rs_kw,
                )
            else:
                f_mu_j = f_mu_j + _scan_forces_open_sparse(
                    cache.dtype, ra_j, rb_j,
                    tier.points, tier.weights, tier.sh_centers, tier.rad, tier.sh_exps, tier.sh_coefs,
                    tier.func_loc_sh, tier.func_powers, tier.func_scales, tier.func_gidx,
                    **rs_kw,
                )
        if cache.points.shape[0] > 0:
            if rb_j is None:
                f_mu_j = f_mu_j + _scan_xc_forces_closed(
                    cache.normalize, cache.dtype, ra_j, cache.points, cache.weights,
                    cache.s_centers, cache.s_exps, cache.s_coefs, cache.rad_s,
                    cache.p_centers, cache.p_exps, cache.p_coefs, cache.rad_p,
                    cache.d_centers, cache.d_exps, cache.d_coefs, cache.rad_d,
                    **rs_kw,
                )
            else:
                f_mu_j = f_mu_j + _scan_xc_forces_open(
                    cache.normalize, cache.dtype, ra_j, rb_j, cache.points, cache.weights,
                    cache.s_centers, cache.s_exps, cache.s_coefs, cache.rad_s,
                    cache.p_centers, cache.p_exps, cache.p_coefs, cache.rad_p,
                    cache.d_centers, cache.d_exps, cache.d_coefs, cache.rad_d,
                    **rs_kw,
                )

    f_mu = np.asarray(f_mu_j)
    grad_qm = np.zeros((natom, 3), dtype=np.float64)
    np.add.at(grad_qm, func_atom, f_mu)
    return grad_qm


# ---------------------------------------------------------------------------
# Exact Discrete Analytical XC Grid Forces (JGP + Grid-Origin Shift + Becke dw/dR)
# ---------------------------------------------------------------------------

def _pbe_closed_e_dens_rg_fp64(
    rho: jax.Array,
    gamma: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    """Exact FP64 closed-shell PBE / hybrid / ITYH-wPBE energy density `e_xc(rho, gamma) = rho * eps_xc`."""
    rho_min = 1e-18
    active = rho >= rho_min
    rho_s = jnp.where(active, rho, 1.0)
    gam_s = jnp.where(active, jnp.maximum(gamma, 0.0), 0.0)

    pi32_pbe = 29.608813203268075856503472999628
    ax = -0.738558766382022405884230032680836
    uk = 0.804
    ul = 0.273028573090195
    gammainv = 32.1639684429148
    beta = 0.06672455060314922
    delta = 2.14612633996736
    m_pi = math.pi

    rho13 = jnp.cbrt(rho_s)
    fk = math.cbrt(pi32_pbe) * rho13
    s2 = gam_s / (4.0 * fk * fk * rho_s * rho_s)
    fxpbe = 1.0 + uk - uk / (1.0 + ul * s2)
    ex_raw = rho_s * (ax * rho13) * fxpbe

    ex_mask = active & ((rho * rho) > rho_min)
    ex_dens = jnp.where(ex_mask, ex_raw, 0.0)
    if hf_alpha > 0.0 or hf_beta > 0.0:
        ex_dens = (1.0 - float(hf_alpha) - float(hf_beta)) * ex_dens
        if hf_beta > 0.0 and omega_rs > 0.0:
            ex_sr = sr_wpbe_x_density_closed_fp64(rho_s, gam_s, omega_rs)
            ex_dens = ex_dens + float(hf_beta) * jnp.where(ex_mask, ex_sr, 0.0)

    ec_mask = active & (rho >= (rho_min * 1e6))
    rho_c = jnp.where(ec_mask, rho, 1.0)
    gam_c = jnp.where(ec_mask, jnp.maximum(gamma, 0.0), 0.0)
    fk_c = math.cbrt(pi32_pbe) * jnp.cbrt(rho_c)
    rs = jnp.cbrt(3.0 / (4.0 * m_pi * rho_c))
    rtrs = jnp.sqrt(rs)
    sk = jnp.sqrt(4.0 * fk_c / m_pi)
    t2 = gam_c / (4.0 * sk * sk * rho_c * rho_c)
    t4 = t2 * t2

    eclda, _ = _gcorc(rtrs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    pon = jnp.clip(-eclda * gammainv, 1e-20, 80.0)
    b = delta / (jnp.exp(pon) - 1.0)
    b2 = b * b
    q4 = 1.0 + b * t2
    q5 = 1.0 + b * t2 + b2 * t4
    h = (beta / delta) * jnp.log(1.0 + delta * q4 * t2 / q5)
    ec_dens = jnp.where(ec_mask, rho_c * (eclda + h), 0.0)
    return ex_dens + ec_dens


def _pbe_open_e_dens_rg_fp64(
    da_in: jax.Array,
    db_in: jax.Array,
    gaa_in: jax.Array,
    gbb_in: jax.Array,
    gtt_in: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    """Exact FP64 open-shell PBE / hybrid / ITYH-wPBE energy density `e_xc(da, db, gaa, gbb, gtt)`."""
    rho_min = 1e-18
    da = jnp.maximum(da_in, 0.0)
    db = jnp.maximum(db_in, 0.0)
    active = (da_in > rho_min) | (db_in > rho_min)

    pi32_pbe = 29.608813203268075856503472999628
    ax = -0.738558766382022405884230032680836
    uk = 0.804
    ul = 0.273028573090195

    def _spin_ex_dens(two_d: jax.Array, four_g2: jax.Array) -> jax.Array:
        m = two_d > rho_min
        td = jnp.where(m, two_d, 1.0)
        fg2 = jnp.where(m, jnp.maximum(four_g2, 0.0), 0.0)
        r13 = jnp.cbrt(td)
        fk = math.cbrt(pi32_pbe) * r13
        s2 = fg2 / (4.0 * fk * fk * td * td)
        fx = 1.0 + uk - uk / (1.0 + ul * s2)
        ex_pbe = jnp.where(m, 0.5 * td * (ax * r13) * fx, 0.0)
        if hf_alpha > 0.0 or hf_beta > 0.0:
            ex_pbe = (1.0 - float(hf_alpha) - float(hf_beta)) * ex_pbe
            if hf_beta > 0.0 and omega_rs > 0.0:
                ex_sr = 0.5 * sr_wpbe_x_density_closed_fp64(td, fg2, omega_rs)
                ex_pbe = ex_pbe + float(hf_beta) * jnp.where(m, ex_sr, 0.0)
        return ex_pbe

    ex_dens = jnp.where(
        active,
        _spin_ex_dens(2.0 * da, 4.0 * gaa_in) + _spin_ex_dens(2.0 * db, 4.0 * gbb_in),
        0.0,
    )

    rho = da + db
    ec_mask = active & (rho >= (rho_min * 1e5))
    da_c = jnp.where(ec_mask, da, 0.5)
    db_c = jnp.where(ec_mask, db, 0.5)
    rho_c = da_c + db_c
    gtt_c = jnp.where(ec_mask, jnp.maximum(gtt_in, 0.0), 0.0)

    m_pi = math.pi
    gamma_c = 0.03109069086965489503494086371273
    beta_c = 0.06672455060314922
    delta_c = beta_c / gamma_c
    gam = 0.5198420997897464
    fzz = 8.0 / (9.0 * gam)

    # Smooth regularization at |zet| -> 1 avoids 0^(-1/3) NaN in autodiff on fully polarized tails
    zet = jnp.clip((da_c - db_c) / rho_c, -1.0 + 1e-12, 1.0 - 1e-12)
    opz = 1.0 + zet
    omz = 1.0 - zet
    opz2 = opz * opz
    omz2 = omz * omz
    opz4 = opz2 * opz2
    omz4 = omz2 * omz2
    g = 0.5 * (jnp.cbrt(opz2) + jnp.cbrt(omz2))

    fk = math.cbrt(pi32_pbe) * jnp.cbrt(rho_c)
    alpha13 = math.cbrt(9.0 * m_pi / 4.0)
    rs = alpha13 / fk
    sk = jnp.sqrt(4.0 * fk / m_pi)
    twoksg = 2.0 * sk * g
    t2 = gtt_c / (twoksg * twoksg * rho_c * rho_c)
    t4 = t2 * t2

    rtrs = jnp.sqrt(rs)
    eu, _ = _gcorc(rtrs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    ep, _ = _gcorc(rtrs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
    alfm, _ = _gcorc(rtrs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)

    z2 = zet * zet
    z4 = z2 * z2
    f_spin = (jnp.cbrt(opz4) + jnp.cbrt(omz4) - 2.0) / gam
    ec = eu * (1.0 - f_spin * z4) + ep * f_spin * z4 - alfm * f_spin * (1.0 - z4) / fzz

    g3 = g * g * g
    pon = jnp.clip(-ec / (g3 * gamma_c), 1e-20, 80.0)
    b = delta_c / (jnp.exp(pon) - 1.0)
    b2 = b * b
    q4 = 1.0 + b * t2
    q5 = 1.0 + b * t2 + b2 * t4
    h = g3 * (beta_c / delta_c) * jnp.log(1.0 + delta_c * q4 * t2 / q5)
    ec_dens = jnp.where(ec_mask, rho_c * (ec + h), 0.0)
    return ex_dens + ec_dens


def _pbe_closed_exc_and_jgp_grad(
    rho: jax.Array,
    gx: jax.Array,
    gy: jax.Array,
    gz: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return `(e_xc_dens, v_rho, v_gx, v_gy, v_gz)` in FP64 via exact `jax.value_and_grad`."""
    gam = gx * gx + gy * gy + gz * gz

    def _pt(r_s, g_s):
        return _pbe_closed_e_dens_rg_fp64(r_s, g_s, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta)

    e_xc, (v_rho, v_gam) = jax.vmap(jax.value_and_grad(_pt, argnums=(0, 1)))(rho, gam)
    e_xc = jnp.where(jnp.isfinite(e_xc), e_xc, 0.0)
    v_rho = jnp.where(jnp.isfinite(v_rho), v_rho, 0.0)
    v_gam = jnp.where(jnp.isfinite(v_gam), v_gam, 0.0)
    two_vg = 2.0 * v_gam
    return e_xc, v_rho, two_vg * gx, two_vg * gy, two_vg * gz


def _pbe_open_exc_and_jgp_grad(
    da: jax.Array,
    gxa: jax.Array,
    gya: jax.Array,
    gza: jax.Array,
    db: jax.Array,
    gxb: jax.Array,
    gyb: jax.Array,
    gzb: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return `(e_xc, v_ra, v_gxa, v_gya, v_gza, v_rb, v_gxb, v_gyb, v_gzb)` in FP64."""
    gaa = gxa * gxa + gya * gya + gza * gza
    gbb = gxb * gxb + gyb * gyb + gzb * gzb
    gxt, gyt, gzt = gxa + gxb, gya + gyb, gza + gzb
    gtt = gxt * gxt + gyt * gyt + gzt * gzt

    def _pt(ra_s, rb_s, gaa_s, gbb_s, gtt_s):
        return _pbe_open_e_dens_rg_fp64(
            ra_s, rb_s, gaa_s, gbb_s, gtt_s, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )

    e_xc, (v_ra, v_rb, d_gaa, d_gbb, d_gtt) = jax.vmap(
        jax.value_and_grad(_pt, argnums=(0, 1, 2, 3, 4))
    )(da, db, gaa, gbb, gtt)
    e_xc = jnp.where(jnp.isfinite(e_xc), e_xc, 0.0)
    v_ra = jnp.where(jnp.isfinite(v_ra), v_ra, 0.0)
    v_rb = jnp.where(jnp.isfinite(v_rb), v_rb, 0.0)
    d_gaa = jnp.where(jnp.isfinite(d_gaa), d_gaa, 0.0)
    d_gbb = jnp.where(jnp.isfinite(d_gbb), d_gbb, 0.0)
    d_gtt = jnp.where(jnp.isfinite(d_gtt), d_gtt, 0.0)

    v_gxa = 2.0 * d_gaa * gxa + 2.0 * d_gtt * gxt
    v_gya = 2.0 * d_gaa * gya + 2.0 * d_gtt * gyt
    v_gza = 2.0 * d_gaa * gza + 2.0 * d_gtt * gzt
    v_gxb = 2.0 * d_gbb * gxb + 2.0 * d_gtt * gxt
    v_gyb = 2.0 * d_gbb * gyb + 2.0 * d_gtt * gyt
    v_gzb = 2.0 * d_gbb * gzb + 2.0 * d_gtt * gzt
    return e_xc, v_ra, v_gxa, v_gya, v_gza, v_rb, v_gxb, v_gyb, v_gzb


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _exact_jgp_block_closed_gpu(
    pts_c: jax.Array,      # (P, 3) float64
    w_c: jax.Array,        # (P,) float64 (0 on padded rows)
    sh_ctr: jax.Array,     # (S, 3) float64
    sh_exp: jax.Array,     # (S, K) float64
    sh_cof: jax.Array,     # (S, K) float64
    loc_sh: jax.Array,     # (M_loc,) int32
    powers: jax.Array,     # (M_loc, 3) int32
    scales: jax.Array,     # (M_loc,) float64 (0 on padded cols)
    p_loc: jax.Array,      # (M_loc, M_loc) float64
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact JGP XC gradient for one local grid chunk -> `(f_mu_loc (M,3), f_home_pt (P,3), e_xc (P,))`."""
    rad_c = _compute_radial_block(jnp.float64, pts_c, sh_ctr, sh_exp, sh_cof)
    phi4, hess1, hess2 = _reconstruct_sparse_tile(jnp.float64, pts_c, sh_ctr, rad_c, loc_sh, powers, scales)
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    u4 = jnp.matmul(phi4.reshape(4 * p_len, m_len), p_loc, precision=jax.lax.Precision.HIGHEST).reshape(4, p_len, m_len)
    v0 = u4[0]
    g1x, g1y, g1z = u4[1], u4[2], u4[3]
    phi, gx, gy, gz = phi4[0], phi4[1], phi4[2], phi4[3]

    rho = jnp.sum(phi * v0, axis=-1)
    rgx = 2.0 * jnp.sum(gx * v0, axis=-1)
    rgy = 2.0 * jnp.sum(gy * v0, axis=-1)
    rgz = 2.0 * jnp.sum(gz * v0, axis=-1)

    e_xc, v_rho, vgx, vgy, vgz = _pbe_closed_exc_and_jgp_grad(
        rho, rgx, rgy, rgz, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )
    s_mu = v_rho[:, None] * v0 + vgx[:, None] * g1x + vgy[:, None] * g1y + vgz[:, None] * g1z
    hv_x = vgx[:, None] * hess1[0] + vgy[:, None] * hess2[0] + vgz[:, None] * hess2[1]
    hv_y = vgx[:, None] * hess2[0] + vgy[:, None] * hess1[1] + vgz[:, None] * hess2[2]
    hv_z = vgx[:, None] * hess2[1] + vgy[:, None] * hess2[2] + vgz[:, None] * hess1[2]

    pref = -2.0 * w_c[:, None]
    fx = pref * (s_mu * gx + v0 * hv_x)
    fy = pref * (s_mu * gy + v0 * hv_y)
    fz = pref * (s_mu * gz + v0 * hv_z)

    f_mu_loc = jnp.stack([jnp.sum(fx, axis=0), jnp.sum(fy, axis=0), jnp.sum(fz, axis=0)], axis=-1)
    f_home_pt = -jnp.stack([jnp.sum(fx, axis=1), jnp.sum(fy, axis=1), jnp.sum(fz, axis=1)], axis=-1)
    return f_mu_loc, f_home_pt, e_xc


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _exact_jgp_block_open_gpu(
    pts_c: jax.Array,
    w_c: jax.Array,
    sh_ctr: jax.Array,
    sh_exp: jax.Array,
    sh_cof: jax.Array,
    loc_sh: jax.Array,
    powers: jax.Array,
    scales: jax.Array,
    pa_loc: jax.Array,
    pb_loc: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact open-shell JGP XC gradient -> `(f_mu_loc (M,3), f_home_pt (P,3), e_xc (P,))`."""
    rad_c = _compute_radial_block(jnp.float64, pts_c, sh_ctr, sh_exp, sh_cof)
    phi4, hess1, hess2 = _reconstruct_sparse_tile(jnp.float64, pts_c, sh_ctr, rad_c, loc_sh, powers, scales)
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    p_ab = jnp.concatenate([pa_loc, pb_loc], axis=1)
    u4_ab = jnp.matmul(phi4.reshape(4 * p_len, m_len), p_ab, precision=jax.lax.Precision.HIGHEST).reshape(
        4, p_len, 2 * m_len
    )
    u4_a, u4_b = u4_ab[:, :, :m_len], u4_ab[:, :, m_len:]
    v0a, g1xa, g1ya, g1za = u4_a[0], u4_a[1], u4_a[2], u4_a[3]
    v0b, g1xb, g1yb, g1zb = u4_b[0], u4_b[1], u4_b[2], u4_b[3]
    phi, gx, gy, gz = phi4[0], phi4[1], phi4[2], phi4[3]

    da = jnp.sum(phi * v0a, axis=-1)
    gxa = 2.0 * jnp.sum(gx * v0a, axis=-1)
    gya = 2.0 * jnp.sum(gy * v0a, axis=-1)
    gza = 2.0 * jnp.sum(gz * v0a, axis=-1)
    db = jnp.sum(phi * v0b, axis=-1)
    gxb = 2.0 * jnp.sum(gx * v0b, axis=-1)
    gyb = 2.0 * jnp.sum(gy * v0b, axis=-1)
    gzb = 2.0 * jnp.sum(gz * v0b, axis=-1)

    e_xc, vra, vgxa, vgya, vgza, vrb, vgxb, vgyb, vgzb = _pbe_open_exc_and_jgp_grad(
        da, gxa, gya, gza, db, gxb, gyb, gzb, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )

    s_mu = (
        vra[:, None] * v0a + vgxa[:, None] * g1xa + vgya[:, None] * g1ya + vgza[:, None] * g1za
        + vrb[:, None] * v0b + vgxb[:, None] * g1xb + vgyb[:, None] * g1yb + vgzb[:, None] * g1zb
    )
    v0_gx = vgxa[:, None] * v0a + vgxb[:, None] * v0b
    v0_gy = vgya[:, None] * v0a + vgyb[:, None] * v0b
    v0_gz = vgza[:, None] * v0a + vgzb[:, None] * v0b

    pref = -2.0 * w_c[:, None]
    fx = pref * (s_mu * gx + v0_gx * hess1[0] + v0_gy * hess2[0] + v0_gz * hess2[1])
    fy = pref * (s_mu * gy + v0_gx * hess2[0] + v0_gy * hess1[1] + v0_gz * hess2[2])
    fz = pref * (s_mu * gz + v0_gx * hess2[1] + v0_gy * hess2[2] + v0_gz * hess1[2])

    f_mu_loc = jnp.stack([jnp.sum(fx, axis=0), jnp.sum(fy, axis=0), jnp.sum(fz, axis=0)], axis=-1)
    f_home_pt = -jnp.stack([jnp.sum(fx, axis=1), jnp.sum(fy, axis=1), jnp.sum(fz, axis=1)], axis=-1)
    return f_mu_loc, f_home_pt, e_xc


def compute_exact_xc_grid_forces(
    dft_groups: list[GridGroup],
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    rho_a: np.ndarray | jax.Array,
    rho_b: np.ndarray | jax.Array | None = None,
    *,
    normalize: bool = True,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> np.ndarray:
    """Exact discrete analytical XC gradient `(natom, 3)` including JGP basis, grid-origin shift & Becke `dw/dR`."""
    natom = len(rqm)
    if not dft_groups:
        return np.zeros((natom, 3), dtype=np.float64)

    ra_np = np.asarray(rho_a, dtype=np.float64)
    rb_np = np.asarray(rho_b, dtype=np.float64) if rho_b is not None else None
    all_sh_centers = np.asarray(rqm[ao_basis.shell_atom], dtype=np.float64)
    all_sh_exps = np.asarray(ao_basis.shell_exps, dtype=np.float64)
    all_sh_coefs = np.asarray(ao_basis.shell_coefs, dtype=np.float64)
    max_k = all_sh_exps.shape[1]

    grad_qm = np.zeros((natom, 3), dtype=np.float64)
    f_mu_total = np.zeros((ao_basis.num_functions, 3), dtype=np.float64)
    eps_xc_per_group: list[np.ndarray] = [np.zeros(len(g.points), dtype=np.float64) for g in dft_groups]

    def _cap_pow2(n: int, step: int = 32) -> int:
        if n <= step:
            return step
        c = step
        while c < n and c < 256:
            c *= 2
        if c < n:
            c = ((n + 127) // 128) * 128
        return c

    rs_kw = {"omega_rs": float(omega_rs), "hf_alpha": float(hf_alpha), "hf_beta": float(hf_beta)}

    for g_idx, g in enumerate(dft_groups):
        n_pts = len(g.points)
        if n_pts == 0:
            continue
        assert g.point_atom is not None, "GridGroup missing point_atom for exact XC grid gradient."
        fn_t = np.asarray(g.func_indices, dtype=np.int32)
        if len(fn_t) == 0:
            continue
        sh_t = np.unique(ao_basis.func_shell[fn_t]).astype(np.int32)
        n_f = len(fn_t)
        n_s = len(sh_t)
        m_cap = _cap_pow2(n_f, 32)
        s_cap = _cap_pow2(n_s, 16)
        p_blk = 1024 if m_cap <= 256 else 512

        ctr_pad = np.zeros((s_cap, 3), dtype=np.float64)
        exp_pad = np.ones((s_cap, max_k), dtype=np.float64)
        cof_pad = np.zeros((s_cap, max_k), dtype=np.float64)
        ctr_pad[:n_s] = all_sh_centers[sh_t]
        exp_pad[:n_s] = all_sh_exps[sh_t]
        cof_pad[:n_s] = all_sh_coefs[sh_t]

        lsh_pad = np.zeros((m_cap,), dtype=np.int32)
        pwr_pad = np.zeros((m_cap, 3), dtype=np.int32)
        scl_pad = np.zeros((m_cap,), dtype=np.float64)
        lsh_pad[:n_f] = np.searchsorted(sh_t, ao_basis.func_shell[fn_t]).astype(np.int32)
        pwr_pad[:n_f] = ao_basis.func_powers[fn_t]
        scl_pad[:n_f] = ao_basis.func_axial_scale[fn_t] if normalize else 1.0

        pa_pad = np.zeros((m_cap, m_cap), dtype=np.float64)
        pa_pad[:n_f, :n_f] = ra_np[np.ix_(fn_t, fn_t)]
        pb_pad = None
        if rb_np is not None:
            pb_pad = np.zeros((m_cap, m_cap), dtype=np.float64)
            pb_pad[:n_f, :n_f] = rb_np[np.ix_(fn_t, fn_t)]

        ctr_j = jnp.asarray(ctr_pad)
        exp_j = jnp.asarray(exp_pad)
        cof_j = jnp.asarray(cof_pad)
        lsh_j = jnp.asarray(lsh_pad)
        pwr_j = jnp.asarray(pwr_pad)
        scl_j = jnp.asarray(scl_pad)
        pa_j = jnp.asarray(pa_pad)
        pb_j = jnp.asarray(pb_pad) if pb_pad is not None else None

        f_mu_g = np.zeros((n_f, 3), dtype=np.float64)
        exc_g = eps_xc_per_group[g_idx]
        for s0 in range(0, n_pts, p_blk):
            s1 = min(s0 + p_blk, n_pts)
            cur = s1 - s0
            pts_pad = np.zeros((p_blk, 3), dtype=np.float64)
            w_pad = np.zeros((p_blk,), dtype=np.float64)
            pts_pad[:cur] = g.points[s0:s1]
            w_pad[:cur] = g.weights[s0:s1]

            if pb_j is None:
                f_loc_j, f_home_j, exc_j = _exact_jgp_block_closed_gpu(
                    jnp.asarray(pts_pad), jnp.asarray(w_pad),
                    ctr_j, exp_j, cof_j, lsh_j, pwr_j, scl_j, pa_j,
                    **rs_kw,
                )
            else:
                f_loc_j, f_home_j, exc_j = _exact_jgp_block_open_gpu(
                    jnp.asarray(pts_pad), jnp.asarray(w_pad),
                    ctr_j, exp_j, cof_j, lsh_j, pwr_j, scl_j, pa_j, pb_j,
                    **rs_kw,
                )
            f_mu_g += np.asarray(f_loc_j[:n_f], dtype=np.float64)
            np.add.at(grad_qm, g.point_atom[s0:s1], np.asarray(f_home_j[:cur], dtype=np.float64))
            exc_g[s0:s1] = np.asarray(exc_j[:cur], dtype=np.float64)

        f_mu_total[fn_t] += f_mu_g

    np.add.at(grad_qm, ao_basis.func_atom, f_mu_total)
    grad_qm += compute_becke_weight_gradient(dft_groups, rqm, eps_xc_per_group)
    return grad_qm


# Public aliases for shared XC building blocks used by SCF, TD-DFT, and neural_tddft.
eval_block_closed = _eval_block_closed
eval_block_open = _eval_block_open
gcorc = _gcorc
