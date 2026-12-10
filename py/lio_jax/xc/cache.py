"""Multi-tier XC quadrature grid and basis-value cache construction (Eager, Pallas, Hybrid).

Builds and caches device-resident basis values, gradients, and Hessians across
three hardware-aware execution tiers:
  1. Tier-1 L2-resident eager blocks (<= 768 MiB) and flat GPU CUDA grid/basis builder.
  2. Tier-2 Pallas Triton block-sparse (64x64 / 32x32) tiles.
  3. Tier-3 streaming/hybrid PointGroup-pruned fallback for huge grids or CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
import numpy as np
from numpy.typing import DTypeLike as NpDTypeLike

from lio_jax.backends.cuda_ffi import cuda_ffi_available, flat_grid_basis_cuda
from lio_jax.core.basis import BasisSetData, cartesian_axial_scale
from lio_jax.core.constants import ANG_DEG, BOHR, CARTESIAN_POWERS, INV_SQRT3
from lio_jax.core.runtime import BoundedCache
from lio_jax.xc.grid import (
    NR2T_TABLE,
    NRT_TABLE,
    RM2T_ANGSTROM,
    GridGroup,
)
from lio_jax.xc.lebedev import build_lebedev_grid
from lio_jax.xc.pallas_kernels import (
    PallasSparseXCData,
    build_pallas_sparse_data,
    can_use_pallas_sparse,
)
from lio_jax.xc.pallas_onthefly import (
    OnTheFlyXCData,
    build_onthefly_xc_data,
    can_use_onthefly_xc,
)

__all__ = [
    "FLAT_GPU_BECKE_MAX_ATOMS",
    "FLAT_GPU_SUB_BLK",
    "MAX_EAGER_BASIS_BYTES",
    "MAX_EAGER_SINGLE_BYTES",
    "MAX_RADIAL_CACHE_BYTES",
    "M_SPARSE_CAP",
    "SCAN_BLOCK_PTS",
    "SINGLE_BLOCK_MAX_PTS",
    "SPARSE_TILE_PTS",
    "S_SPARSE_CAP",
    "SparseXCTier",
    "XCCache",
    "build_flat_gpu_xc_cache",
    "build_xc_cache",
    "can_use_flat_gpu_xc_cache",
    "compute_radial_block",
    "reconstruct_all_basis_block",
    "reconstruct_sparse_tile",
]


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
    dtype: DTypeLike
    mode: str  # "empty" | "eager_single" | "eager_scan" | "pallas_onthefly" | "pallas_sparse" | "hybrid"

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

    # Tier-2 Unified Pallas Triton Block-Sparse / On-the-Fly Caches
    pallas_data: PallasSparseXCData | None = None
    onthefly_data: OnTheFlyXCData | None = None

    # Range-separated / global hybrid exchange parameters (0.0 = pure PBE fast path)
    omega_rs: float = 0.0
    hf_alpha: float = 0.0
    hf_beta: float = 0.0

    def sync_tensors(self) -> tuple[jax.Array | None, ...]:
        base = (
            self.points,
            self.rad_s,
            self.rad_p,
            self.rad_d,
            self.eager_phi4,
            *(t.rad if t.rad is not None else t.points for t in self.sparse_tiers),
        )
        if self.onthefly_data is not None:
            base = base + self.onthefly_data.sync_tensors()
        if self.pallas_data is not None:
            return base + self.pallas_data.sync_tensors()
        return base


# ---------------------------------------------------------------------------
# Radial Contraction `(t, t_g, t_h)` & Polynomial Cartesian Reconstruction
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("dtype",))
def compute_radial_block(
    dtype: DTypeLike,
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
    dtype: DTypeLike,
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


def reconstruct_all_basis_block(
    normalize: bool,
    dtype: DTypeLike,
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


def reconstruct_sparse_tile(
    dtype: DTypeLike,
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
    dtype: DTypeLike,
    points_blocks: jax.Array,
    sh_centers: jax.Array,
    sh_exps: jax.Array,
    sh_coefs: jax.Array,
) -> jax.Array:
    """Precompute `(n_blocks, 3, P, S)` radial contractions `[t, tg, th]` on GPU."""
    return jax.lax.map(
        lambda pts: compute_radial_block(dtype, pts, sh_centers, sh_exps, sh_coefs),
        points_blocks,
    )


@partial(jax.jit, static_argnames=("dtype",))
def _precompute_sparse_radial_tiles(
    dtype: DTypeLike,
    sp_points: jax.Array,      # (n_sp, P_sp, 3)
    sp_sh_centers: jax.Array,  # (n_sp, S_sp, 3)
    sp_sh_exps: jax.Array,     # (n_sp, S_sp, K)
    sp_sh_coefs: jax.Array,    # (n_sp, S_sp, K)
) -> jax.Array:
    """Precompute `(n_sp, 3, P_sp, S_sp)` radial contractions for pruned `PointGroup` tiles."""
    return jax.lax.map(
        lambda xs: compute_radial_block(dtype, xs[0], xs[1], xs[2], xs[3]),
        (sp_points, sp_sh_centers, sp_sh_exps, sp_sh_coefs),
    )


@partial(jax.jit, static_argnames=("normalize", "dtype"))
def _precompute_eager_basis_blocks(
    normalize: bool,
    dtype: DTypeLike,
    pts_blocks: jax.Array,
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Eagerly materialize `(phi4, hess1, hess2)` on GPU once for Tier-1 systems."""
    def _one_blk(pts_c: jax.Array):
        rs = compute_radial_block(dtype, pts_c, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rp = compute_radial_block(dtype, pts_c, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rd = compute_radial_block(dtype, pts_c, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        return reconstruct_all_basis_block(normalize, dtype, pts_c, s_ctr, rs, p_ctr, rp, d_ctr, rd)

    return jax.lax.map(_one_blk, pts_blocks)


@partial(jax.jit, static_argnames=("normalize", "dtype"))
def _precompute_eager_basis_blocks_f(
    normalize: bool,
    dtype: DTypeLike,
    pts_blocks: jax.Array,
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array,
    f_ctr: jax.Array, f_exp: jax.Array, f_cof: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Eagerly materialize `(phi4, hess1, hess2)` including `l = 3` f-shells."""
    def _one_blk(pts_c: jax.Array):
        rs = compute_radial_block(dtype, pts_c, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rp = compute_radial_block(dtype, pts_c, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rd = compute_radial_block(dtype, pts_c, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rf = compute_radial_block(dtype, pts_c, f_ctr, f_exp, f_cof)
        p4_spd, h1_spd, h2_spd = reconstruct_all_basis_block(normalize, dtype, pts_c, s_ctr, rs, p_ctr, rp, d_ctr, rd)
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
    dtype: DTypeLike,
    np_dtype: NpDTypeLike,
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
    """Builds the hardware-optimal Tier-1 (eager) or Tier-2 (sparse) ``XCCache``.

    Selects ``eager_single`` / ``eager_scan`` when precomputed AO values and
    derivatives fit within ``MAX_EAGER_BASIS_BYTES`` (400 MiB), eliminating
    per-SCF basis reconstruction; otherwise builds block-sparse + core tiles
    (or IBP Pallas-compatible sparse tiles for large GGA systems).

    Args:
        groups: Partitioned DFT quadrature groups from ``build_dft_grid``.
        ao_basis: Orbital basis set (``M`` functions).
        rqm: QM nuclear coordinates, shape ``(natom, 3)`` in Bohr.
        iexch: LIO XC functional code (e.g. ``9`` = PBE, ``2`` = BLYP, ``1`` = LDA).
        normalize: Apply Cartesian axial normalization scales when True.
        use_float32: Store grid basis tensors in FP32 (accumulators stay FP64).
        omega_rs: Range-separation parameter in ``Bohr^-1`` for hybrid/RSH XC.
        hf_alpha: Global exact-exchange fraction.
        hf_beta: Long-range exact-exchange fraction.
        force_ibp: Force integration-by-parts sparse GGA layout (skipping Hessians).

    Returns:
        Populated ``XCCache`` ready for ``evaluate_xc_closed`` / ``evaluate_xc_open``.
    """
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
            omega_rs=float(omega_rs), hf_alpha=float(hf_alpha), hf_beta=float(hf_beta),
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
                omega_rs=float(omega_rs), hf_alpha=float(hf_alpha), hf_beta=float(hf_beta),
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
            omega_rs=float(omega_rs), hf_alpha=float(hf_alpha), hf_beta=float(hf_beta),
        )

    if not has_f_shells:
        est_ch64 = sum(
            ((len(g.points) + 63) // 64) * ((len(g.func_indices) + 63) // 64)
            for g in groups
            if len(g.points) > 0 and len(g.func_indices) > 0
        )
        want_ibp = bool(force_ibp or (est_ch64 * 11 * 64 * 64 * 4 > 2_500_000_000))
        if want_ibp and can_use_onthefly_xc(groups, use_float32):
            otf_data = build_onthefly_xc_data(groups, ao_basis, rqm, normalize=normalize)
            empty_pts = jnp.zeros((0, SCAN_BLOCK_PTS, 3), dtype=dtype)
            empty_w = jnp.zeros((0, SCAN_BLOCK_PTS), dtype=dtype)
            return XCCache(
                m=m, iexch=iexch, normalize=normalize, dtype=dtype, mode="pallas_onthefly",
                points=empty_pts, weights=empty_w,
                s_centers=s_ctr, s_exps=s_exp, s_coefs=s_cof,
                p_centers=p_ctr, p_exps=p_exp, p_coefs=p_cof,
                d_centers=d_ctr, d_exps=d_exp, d_coefs=d_cof,
                onthefly_data=otf_data,
                omega_rs=float(omega_rs), hf_alpha=float(hf_alpha), hf_beta=float(hf_beta),
            )
        if can_use_pallas_sparse(groups, use_float32, allow_ibp=True):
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
                omega_rs=float(omega_rs), hf_alpha=float(hf_alpha), hf_beta=float(hf_beta),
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
        omega_rs=float(omega_rs), hf_alpha=float(hf_alpha), hf_beta=float(hf_beta),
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


_FLAT_GRID_CACHE: BoundedCache[
    tuple[tuple[int, ...], int, int, int, bool], tuple[BasisSetData, _FlatGridTemplate]
] = BoundedCache(maxsize=16)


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

    rm_dt: np.ndarray = rm_atom.astype(np_dtype)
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
    _FLAT_GRID_CACHE[key] = (ao_basis, tmpl)
    return tmpl


@partial(jax.jit, static_argnames=("normalize", "dtype", "use_single", "n_scan_blk"))
def _build_flat_gpu_eager_jit(
    normalize: bool,
    dtype: DTypeLike,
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

        rs = compute_radial_block(dtype, pts_s, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_s.shape[0], 0), dtype=dtype)
        rp = compute_radial_block(dtype, pts_s, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_s.shape[0], 0), dtype=dtype)
        rd = compute_radial_block(dtype, pts_s, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_s.shape[0], 0), dtype=dtype)
        p4_s, h1_s, h2_s = reconstruct_all_basis_block(normalize, dtype, pts_s, s_ctr, rs, p_ctr, rp, d_ctr, rd)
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
    """Builds a Tier-1 eager ``XCCache`` directly on GPU with zero CPU grid setup.

    Reuses a geometry-independent atomic radial × Lebedev template cached by
    ``(iz, ao_basis, igrid, max_function_exponent, use_float32)`` and evaluates
    Becke weights plus AO values/gradients/Hessians in a fused GPU pass.

    Args:
        iz: QM atomic numbers, shape ``(natom,)``.
        rqm: QM nuclear coordinates, shape ``(natom, 3)`` in Bohr.
        ao_basis: Orbital basis set (``max_l <= 2`` required by flat template).
        igrid: LIO grid quality level ``0..4``.
        max_function_exponent: Exponent screening cutoff.
        iexch: LIO XC functional code.
        normalize: Apply Cartesian axial normalization scales when True.
        use_float32: Build eager basis buffers in FP32 when True.
        omega_rs: Range-separation parameter in ``Bohr^-1``.
        hf_alpha: Global exact-exchange fraction.
        hf_beta: Long-range exact-exchange fraction.

    Returns:
        Tier-1 ``XCCache`` in ``eager_single`` or ``eager_scan`` mode.
    """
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
        omega_rs=float(omega_rs), hf_alpha=float(hf_alpha), hf_beta=float(hf_beta),
    )
