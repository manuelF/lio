"""Resolution-of-the-Identity Coulomb (RI-J) 2-center metric, blocked Cholesky, and 3-center engine.

Provides exact FP64 2-center Coulomb metric assembly (CPU & CUDA strip),
Ozaki-II INT8 Tensor-Core blocked GPU Cholesky factorization, and three-tier
density-fitted RI-J Coulomb evaluation (GPU-resident dense, mixed FP64/FP32,
and memory-bounded matrix-free direct-3c CUDA/JAX kernels).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TypedDict

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
import numpy as np
from numpy.typing import DTypeLike as NpDTypeLike
from scipy.linalg import cho_factor, cho_solve

from lio_jax.backends import cuda_ffi, tc_linalg
from lio_jax.core.basis import BasisSetData
from lio_jax.core.constants import ANG_DEG, CARTESIAN_POWERS, PI5
from lio_jax.core.timers import HierarchicalTimer
from lio_jax.integrals.hermite import (
    TUV_LIST_BY_L as _TUV_LIST_BY_L,
)
from lio_jax.integrals.hermite import (
    hermite_e_1d_np,
    hermite_e_single_center_1d_np,
    hermite_r_3d,
    hermite_r_3d_np,
)
from lio_jax.integrals.one_electron import build_aux_shell_blocks_cuda
from lio_jax.integrals.shell_pairs import (
    ShellGroup,
)
from lio_jax.integrals.shell_pairs import (
    comp_axial_scales as _comp_axial_scales,
)
from lio_jax.integrals.shell_pairs import (
    expand_shell_pair_primitives as _expand_shell_pair_primitives,
)
from lio_jax.integrals.shell_pairs import (
    scatter_shell_blocks_to_matrix as _scatter_shell_blocks_to_matrix,
)
from lio_jax.integrals.shell_pairs import (
    shell_prims_by_l as _shell_prims_by_l,
)

__all__ = [
    "GPU_COULOMB_VRAM_BUDGET",
    "GPU_DIRECT_BUCKET_VRAM_BUDGET",
    "CoulombFitData",
    "DirectCoulomb3cData",
    "build_coulomb_fit_data",
    "cho_factor_blocked_gpu",
    "cho_factor_blocked_gpu_resident",
    "compute_coulomb_rc",
    "compute_two_center_metric_np",
    "direct_3c_fock_scan_gpu",
    "solve_coulomb_ri_j",
    "solve_coulomb_ri_j_incremental",
    "solve_g_metric",
]


GPU_COULOMB_VRAM_BUDGET: int = 2_000_000_000        # 2.0 GiB cap for dense (Md, N) 3c tensors
GPU_DIRECT_BUCKET_VRAM_BUDGET: int = 512 * 1024 * 1024  # 512 MiB cap for GPU-resident direct 3c pair buckets


_CudaPair10 = tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
]
_CudaAux5 = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]


class _AuxGroupInfo(TypedDict):
    num_shells: int
    func_start0: int
    prim_local_sh: np.ndarray
    all_single_prim: bool
    rc_np: np.ndarray
    gamma_np: np.ndarray
    cc_np: np.ndarray


@dataclass(eq=False)
class DirectCoulomb3cData:
    """Memory-bounded matrix-free mixed-precision 3-center RI-J data for large molecules (`cool_d + cool_s > 2 GiB`)."""

    normalize: bool
    has_s: bool
    has_p: bool
    has_d: bool
    sp_s: bool
    sp_p: bool
    sp_d: bool
    n_sh_s: int
    n_sh_p: int
    n_sh_d: int
    rc_s: jax.Array
    g_s: jax.Array
    cc_s: jax.Array
    psh_s: jax.Array
    rc_p: jax.Array
    g_p: jax.Array
    cc_p: jax.Array
    psh_p: jax.Array
    rc_d: jax.Array
    g_d: jax.Array
    cc_d: jax.Array
    psh_d: jax.Array
    # Each entry: (l_ab_max, work_dtype, on_gpu, [(p_pos_ch, p_exp_ch, e_ab_ch, kk_ch), ...])
    buckets: tuple[tuple[int, DTypeLike, bool, tuple[tuple[np.ndarray | jax.Array, ...], ...]], ...]
    # Native CUDA direct-3c flat arrays (52 B/pair, 100% GPU-resident, zero e_ab host RAM!)
    cuda_rqm: jax.Array | None = None
    cuda_aux: _CudaAux5 | None = None
    cuda_tight_pairs: _CudaPair10 | None = None
    cuda_loose_pairs: _CudaPair10 | None = None

    @property
    def has_tight_f64(self) -> bool:
        return (self.cuda_tight_pairs is not None) or any(b[1] == jnp.float64 for b in self.buckets)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["g_mat", "g_inv", "kkind_d", "cool_d", "kkind_s", "cool_s"],
    meta_fields=["m", "md", "direct", "use_cholesky_g", "g_cho_cpu", "is_dense_ordered"],
)
@dataclass
class CoulombFitData:
    """Precomputed 2-center metric and transposed `(Md, N)` mixed-precision 3-center RI-J tensors on GPU."""

    m: int
    md: int
    g_mat: jax.Array       # (Md, Md) float64 2-center metric G (or Cholesky factor L when use_cholesky_g=True)
    g_inv: jax.Array       # (Md, Md) float64 Cholesky inverse G^-1 (or (0, 0) when use_cholesky_g=True)
    kkind_d: jax.Array     # (N_tight,) int32 packed lower-tri AO indices for rexp < rmaxs
    cool_d: jax.Array      # (Md, N_tight) float64 near-field 3-center integrals
    kkind_s: jax.Array     # (N_loose,) int32 packed lower-tri AO indices for rmaxs <= rexp < rmax
    cool_s: jax.Array      # (Md, N_loose) float32 far-field 3-center integrals
    direct: DirectCoulomb3cData | None = None
    use_cholesky_g: bool = False
    g_cho_cpu: tuple[np.ndarray, bool] | None = None
    is_dense_ordered: bool = False  # True iff kkind_s is empty and kkind_d == arange(MM) in identity order


# ---------------------------------------------------------------------------
# 3-Center RI-J Kernels (CPU Fast-Path for Small Systems + GPU for Large Systems)
# ---------------------------------------------------------------------------

def _eval_3c_prim_chunk_np(
    l_a: int,
    l_b: int,
    l_c: int,
    normalize: bool,
    out_dtype: NpDTypeLike,
    ra: np.ndarray,
    rb: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
    rc: np.ndarray,
    gamma: np.ndarray,
    cc: np.ndarray,
    omega: float = 0.0,
) -> np.ndarray:
    """Fast vectorized CPU C/NumPy 3-center ERIs for small systems (`< 25 ms`, zero XLA load!)."""
    p = alpha + beta
    inv_p = 1.0 / p
    inv_2p = 0.5 * inv_p
    mu = alpha * beta * inv_p
    rab = ra - rb
    kab = np.exp(-mu * np.sum(rab * rab, axis=-1))
    p_pos = (alpha[:, None] * ra + beta[:, None] * rb) * inv_p[:, None]

    ex = hermite_e_1d_np(l_a, l_b, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
    ey = hermite_e_1d_np(l_a, l_b, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
    ez = hermite_e_1d_np(l_a, l_b, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)
    ec = hermite_e_single_center_1d_np(l_c, 0.5 / gamma)

    p_plus_g = p[:, None] + gamma[None, :]
    eta = (p[:, None] * gamma[None, :]) / p_plus_g
    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]
    r_tab = hermite_r_3d_np(l_a + l_b + l_c, eta, rx, ry, rz, omega=omega)

    pref = (ca * cb * kab)[:, None] * cc[None, :] * (PI5 / ((p[:, None] * gamma[None, :]) * np.sqrt(p_plus_g)))
    scales_a = _comp_axial_scales(l_a, normalize)
    scales_b = _comp_axial_scales(l_b, normalize)
    scales_c = _comp_axial_scales(l_c, normalize)

    l_ab = l_a + l_b
    rc_contracted: list[dict[tuple[int, int, int], np.ndarray]] = []
    for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[l_c]):
        sc = scales_c[idx_c]
        d_c: dict[tuple[int, int, int], np.ndarray] = {}
        for tot_ab in range(l_ab + 1):
            for t in range(tot_ab + 1):
                for u in range(tot_ab - t + 1):
                    v = tot_ab - t - u
                    acc_c = np.zeros_like(eta)
                    for tp in range(kx + 1):
                        ectp = ec.get((kx, tp))
                        if ectp is None:
                            continue
                        for up in range(ky + 1):
                            ecup = ec.get((ky, up))
                            if ecup is None:
                                continue
                            for vp in range(kz + 1):
                                ecvp = ec.get((kz, vp))
                                if ecvp is None:
                                    continue
                                sign = -1.0 if ((tp + up + vp) & 1) else 1.0
                                acc_c += (sign * sc * (ectp * ecup * ecvp))[None, :] * r_tab[(t + tp, u + up, v + vp)]
                    d_c[(t, u, v)] = acc_c
        rc_contracted.append(d_c)

    b_len = len(alpha)
    k_len = len(gamma)
    deg_a, deg_b, deg_c = ANG_DEG[l_a], ANG_DEG[l_b], ANG_DEG[l_c]
    out = np.empty((b_len, deg_a, deg_b, k_len, deg_c), dtype=out_dtype)
    for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
        sa = scales_a[idx_a]
        for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
            sab = sa * scales_b[idx_b]
            for idx_c in range(deg_c):
                d_c = rc_contracted[idx_c]
                acc = np.zeros_like(eta)
                for t in range(ix + jx + 1):
                    ext = ex.get((ix, jx, t))
                    if ext is None:
                        continue
                    for u in range(iy + jy + 1):
                        eyu = ey.get((iy, jy, u))
                        if eyu is None:
                            continue
                        exy = ext * eyu
                        for v in range(iz_p + jz + 1):
                            ezv = ez.get((iz_p, jz, v))
                            if ezv is None:
                                continue
                            acc += (exy * ezv)[:, None] * d_c[(t, u, v)]
                out[:, idx_a, idx_b, :, idx_c] = (pref * sab * acc).astype(out_dtype)
    return out


_TUV_INDEX_BY_L: dict[int, dict[tuple[int, int, int], int]] = {
    k: {tuv: idx for idx, tuv in enumerate(lst)} for k, lst in _TUV_LIST_BY_L.items()
}


def _eval_dc_all_aux_gpu(
    l_ab_max: int,
    normalize: bool,
    has_s: bool,
    has_p: bool,
    has_d: bool,
    sp_s: bool,
    sp_p: bool,
    sp_d: bool,
    n_sh_s: int,
    n_sh_p: int,
    n_sh_d: int,
    p_pos: jax.Array,
    p_exp: jax.Array,
    rc_s: jax.Array,
    g_s: jax.Array,
    cc_s: jax.Array,
    psh_s: jax.Array,
    rc_p: jax.Array,
    g_p: jax.Array,
    cc_p: jax.Array,
    psh_p: jax.Array,
    rc_d: jax.Array,
    g_d: jax.Array,
    cc_d: jax.Array,
    psh_d: jax.Array,
    omega: float = 0.0,
) -> jax.Array:
    """Evaluate contracted auxiliary Hermite moments `D_c` `(B, N_tuv, Md)` across all `(s,p,d)` shells."""
    tuv_list = _TUV_LIST_BY_L[l_ab_max]
    n_tuv = len(tuv_list)
    b_len = p_pos.shape[0]
    scales_d = _comp_axial_scales(2, normalize)
    parts: list[jax.Array] = []

    def _finish_lc(raw_blk: jax.Array, sp_c: bool, n_sh_c: int, psh_c: jax.Array, deg_c: int) -> jax.Array:
        if sp_c:
            return raw_blk.reshape(b_len, n_tuv, n_sh_c * deg_c)
        sh_buf = jnp.zeros((b_len, n_tuv, n_sh_c, deg_c), dtype=jnp.float64)
        sh_buf = sh_buf.at[:, :, psh_c, :].add(raw_blk)
        return sh_buf.reshape(b_len, n_tuv, n_sh_c * deg_c)

    if has_s:
        p_plus_g = p_exp[:, None] + g_s[None, :]
        eta = (p_exp[:, None] * g_s[None, :]) / p_plus_g
        r_tab = hermite_r_3d(
            l_ab_max, eta, p_pos[:, None, 0] - rc_s[None, :, 0],
            p_pos[:, None, 1] - rc_s[None, :, 1], p_pos[:, None, 2] - rc_s[None, :, 2],
            omega=omega,
        )
        pref_c = cc_s[None, :] * (PI5 / ((p_exp[:, None] * g_s[None, :]) * jnp.sqrt(p_plus_g)))
        raw_s = jnp.stack([r_tab[tuv] * pref_c for tuv in tuv_list], axis=1)[..., None]
        parts.append(_finish_lc(raw_s, sp_s, n_sh_s, psh_s, 1))

    if has_p:
        p_plus_g = p_exp[:, None] + g_p[None, :]
        eta = (p_exp[:, None] * g_p[None, :]) / p_plus_g
        r_tab = hermite_r_3d(
            l_ab_max + 1, eta, p_pos[:, None, 0] - rc_p[None, :, 0],
            p_pos[:, None, 1] - rc_p[None, :, 1], p_pos[:, None, 2] - rc_p[None, :, 2],
            omega=omega,
        )
        pref_c = cc_p[None, :] * (PI5 / ((p_exp[:, None] * g_p[None, :]) * jnp.sqrt(p_plus_g)))
        w1 = -(0.5 / g_p)[None, :] * pref_c
        raw_p = jnp.stack(
            [
                jnp.stack(
                    [w1 * r_tab[(t + 1, u, v)], w1 * r_tab[(t, u + 1, v)], w1 * r_tab[(t, u, v + 1)]],
                    axis=-1,
                )
                for (t, u, v) in tuv_list
            ],
            axis=1,
        )
        parts.append(_finish_lc(raw_p, sp_p, n_sh_p, psh_p, 3))

    if has_d:
        p_plus_g = p_exp[:, None] + g_d[None, :]
        eta = (p_exp[:, None] * g_d[None, :]) / p_plus_g
        r_tab = hermite_r_3d(
            l_ab_max + 2, eta, p_pos[:, None, 0] - rc_d[None, :, 0],
            p_pos[:, None, 1] - rc_d[None, :, 1], p_pos[:, None, 2] - rc_d[None, :, 2],
            omega=omega,
        )
        pref_c = cc_d[None, :] * (PI5 / ((p_exp[:, None] * g_d[None, :]) * jnp.sqrt(p_plus_g)))
        inv_2g = (0.5 / g_d)[None, :]
        w0 = inv_2g * pref_c
        w2 = (inv_2g * inv_2g) * pref_c
        cols_d = []
        for t, u, v in tuv_list:
            terms = []
            for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[2]):
                sc = scales_d[idx_c]
                if kx == 2:
                    val = sc * (w0 * r_tab[(t, u, v)] + w2 * r_tab[(t + 2, u, v)])
                elif ky == 2:
                    val = sc * (w0 * r_tab[(t, u, v)] + w2 * r_tab[(t, u + 2, v)])
                elif kz == 2:
                    val = sc * (w0 * r_tab[(t, u, v)] + w2 * r_tab[(t, u, v + 2)])
                elif kx == 1 and ky == 1:
                    val = sc * w2 * r_tab[(t + 1, u + 1, v)]
                elif kx == 1 and kz == 1:
                    val = sc * w2 * r_tab[(t + 1, u, v + 1)]
                else:
                    val = sc * w2 * r_tab[(t, u + 1, v + 1)]
                terms.append(val)
            cols_d.append(jnp.stack(terms, axis=-1))
        raw_d = jnp.stack(cols_d, axis=1)
        parts.append(_finish_lc(raw_d, sp_d, n_sh_d, psh_d, 6))

    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)


@partial(
    jax.jit,
    static_argnames=(
        "l_ab_max", "normalize", "out_dtype",
        "has_s", "has_p", "has_d",
        "sp_s", "sp_p", "sp_d",
        "n_sh_s", "n_sh_p", "n_sh_d",
        "omega",
    ),
    donate_argnames=("cool_acc",),
)
def _accum_3c_bucket_gpu(
    l_ab_max: int,
    normalize: bool,
    out_dtype: DTypeLike,
    has_s: bool,
    has_p: bool,
    has_d: bool,
    sp_s: bool,
    sp_p: bool,
    sp_d: bool,
    n_sh_s: int,
    n_sh_p: int,
    n_sh_d: int,
    cool_acc: jax.Array,
    p_pos_ch: jax.Array,
    p_exp_ch: jax.Array,
    e_ab_ch: jax.Array,
    dst_col_ch: jax.Array,
    rc_s: jax.Array,
    g_s: jax.Array,
    cc_s: jax.Array,
    psh_s: jax.Array,
    rc_p: jax.Array,
    g_p: jax.Array,
    cc_p: jax.Array,
    psh_p: jax.Array,
    rc_d: jax.Array,
    g_d: jax.Array,
    cc_d: jax.Array,
    psh_d: jax.Array,
    omega: float = 0.0,
) -> jax.Array:
    """Unified 3c GPU kernel evaluating all `(s,p,d)` aux centers once per bucket and accumulating into `cool_acc`."""
    md_tot = cool_acc.shape[1]

    def body_fn(idx: int, acc: jax.Array) -> jax.Array:
        dc = _eval_dc_all_aux_gpu(
            l_ab_max, normalize,
            has_s, has_p, has_d, sp_s, sp_p, sp_d, n_sh_s, n_sh_p, n_sh_d,
            p_pos_ch[idx], p_exp_ch[idx],
            rc_s, g_s, cc_s, psh_s,
            rc_p, g_p, cc_p, psh_p,
            rc_d, g_d, cc_d, psh_d,
            omega=omega,
        )
        vals = jnp.einsum("bqm,bmk->bqk", e_ab_ch[idx], dc).reshape(-1, md_tot).astype(out_dtype)
        rows = dst_col_ch[idx].reshape(-1)
        return acc.at[rows].add(vals)

    return jax.lax.fori_loop(0, p_pos_ch.shape[0], body_fn, cool_acc)


@partial(jax.jit, static_argnames=("n_rows",))
def _strip_and_transpose_3c(cool_acc: jax.Array, n_rows: int) -> jax.Array:
    """Drop dummy padding row `n_rows` and transpose `(N, Md) -> (Md, N)` on device."""
    return jnp.asarray(cool_acc[:n_rows].T, copy=True)


@partial(jax.jit, donate_argnums=(0,))
def _cho_direct_gpu_f64(a: jax.Array) -> jax.Array:
    """In-place donated GPU FP64 Cholesky factorization (`L L^T = A`)."""
    return jnp.linalg.cholesky(a)


@jax.jit
def _cho_inv_lower_tile_gpu_f64(l_diag: jax.Array) -> jax.Array:
    """Invert a `(blk, blk)` lower-triangular diagonal Cholesky factor `L_kk^{-1}`."""
    eye = jnp.eye(l_diag.shape[0], dtype=jnp.float64)
    return jax.scipy.linalg.solve_triangular(l_diag, eye, lower=True)


@jax.jit
def _cho_trsm_from_inv_tile_gpu_f64(sub_tile: jax.Array, l_inv_t: jax.Array) -> jax.Array:
    """Tensor-Core exact FP64 right triangular solve `sub_tile @ L_kk^{-T}` via Ozaki-II."""
    return tc_linalg.tc_matmul_f64(sub_tile, l_inv_t)


@jax.jit
def _cho_syrk_tile_gpu_f64(
    a_tile: jax.Array, l_i: jax.Array, l_j: jax.Array
) -> jax.Array:
    """Fixed `(blk, blk)` trailing Schur update `A_ij - L_ik @ L_jk^T` via Ozaki-II Tensor-Core FP64."""
    return a_tile - tc_linalg.tc_matmul_f64(l_i, l_j.T)


def cho_factor_blocked_gpu(g_mat_np: np.ndarray, blk: int = 2048) -> np.ndarray:
    """Fixed-tile right-looking GPU FP64 Cholesky via Ozaki-II INT8 Tensor-Core GEMM (< 1.2 GiB VRAM)."""
    n = g_mat_np.shape[0]
    n_blk = (n + blk - 1) // blk

    # Extract lower-triangular contiguous (blk, blk) tiles once so inner Schur updates avoid strided copies
    tiles: dict[tuple[int, int], np.ndarray] = {}
    for bi in range(n_blk):
        r0, r1 = bi * blk, min(n, (bi + 1) * blk)
        nr = r1 - r0
        for bj in range(bi + 1):
            c0, c1 = bj * blk, min(n, (bj + 1) * blk)
            nc = c1 - c0
            if nr == blk and nc == blk:
                tiles[(bi, bj)] = np.ascontiguousarray(g_mat_np[r0:r1, c0:c1], dtype=np.float64)
            else:
                buf = np.eye(blk, dtype=np.float64) if bi == bj else np.zeros((blk, blk), dtype=np.float64)
                buf[:nr, :nc] = g_mat_np[r0:r1, c0:c1]
                tiles[(bi, bj)] = buf

    for bk in range(n_blk):
        diag_np = tiles[(bk, bk)]
        l_kk_j = _cho_direct_gpu_f64(jnp.asarray(0.5 * (diag_np + diag_np.T), dtype=jnp.float64))
        l_panel_j: list[jax.Array] = []
        if bk + 1 < n_blk:
            l_inv_t_j = _cho_inv_lower_tile_gpu_f64(l_kk_j).T
            for bi in range(bk + 1, n_blk):
                sub_j = jnp.asarray(tiles[(bi, bk)], dtype=jnp.float64)
                l_panel_j.append(_cho_trsm_from_inv_tile_gpu_f64(sub_j, l_inv_t_j))
            del l_inv_t_j

        # Fetch diagonal & panel column in one batched transfer while launching trailing updates next
        panel_host = jax.device_get((l_kk_j, *l_panel_j))
        tiles[(bk, bk)] = np.asarray(panel_host[0], dtype=np.float64)
        for ii, bi in enumerate(range(bk + 1, n_blk)):
            tiles[(bi, bk)] = np.asarray(panel_host[ii + 1], dtype=np.float64)

        for jj, bj in enumerate(range(bk + 1, n_blk)):
            l_jk_j = l_panel_j[jj]
            upd_col_j: list[jax.Array] = []
            for ii in range(jj, len(l_panel_j)):
                bi = bk + 1 + ii
                a_ij_j = jnp.asarray(tiles[(bi, bj)], dtype=jnp.float64)
                upd_col_j.append(_cho_syrk_tile_gpu_f64(a_ij_j, l_panel_j[ii], l_jk_j))
            upd_col_host = jax.device_get(tuple(upd_col_j))
            for k_u, ii in enumerate(range(jj, len(l_panel_j))):
                bi = bk + 1 + ii
                tiles[(bi, bj)] = np.asarray(upd_col_host[k_u], dtype=np.float64)
        del l_panel_j, l_kk_j

    l_out = np.zeros((n, n), dtype=np.float64, order="F")
    for (bi, bj), tile_np in tiles.items():
        r0, r1 = bi * blk, min(n, (bi + 1) * blk)
        c0, c1 = bj * blk, min(n, (bj + 1) * blk)
        l_out[r0:r1, c0:c1] = tile_np[: r1 - r0, : c1 - c0]
    return l_out


def cho_factor_blocked_gpu_resident(g_mat_np: np.ndarray, blk: int = 2048) -> jax.Array:
    """Device-resident blocked GPU FP64 Cholesky via Ozaki-II Tensor-Core GEMM (zero PCIe roundtrips)."""
    n = g_mat_np.shape[0]
    n_blk = (n + blk - 1) // blk
    tiles_j: dict[tuple[int, int], jax.Array] = {}
    for bi in range(n_blk):
        r0, r1 = bi * blk, min(n, (bi + 1) * blk)
        nr = r1 - r0
        for bj in range(bi + 1):
            c0, c1 = bj * blk, min(n, (bj + 1) * blk)
            nc = c1 - c0
            if nr == blk and nc == blk:
                buf = np.ascontiguousarray(g_mat_np[r0:r1, c0:c1], dtype=np.float64)
            else:
                buf = np.eye(blk, dtype=np.float64) if bi == bj else np.zeros((blk, blk), dtype=np.float64)
                buf[:nr, :nc] = g_mat_np[r0:r1, c0:c1]
            tiles_j[(bi, bj)] = jnp.asarray(buf, dtype=jnp.float64)

    for bk in range(n_blk):
        diag_j = tiles_j[(bk, bk)]
        l_kk_j = _cho_direct_gpu_f64(0.5 * (diag_j + diag_j.T))
        tiles_j[(bk, bk)] = l_kk_j
        if bk + 1 < n_blk:
            l_inv_t_j = _cho_inv_lower_tile_gpu_f64(l_kk_j).T
            for bi in range(bk + 1, n_blk):
                tiles_j[(bi, bk)] = _cho_trsm_from_inv_tile_gpu_f64(tiles_j[(bi, bk)], l_inv_t_j)
            del l_inv_t_j
            for bj in range(bk + 1, n_blk):
                l_jk_j = tiles_j[(bj, bk)]
                for bi in range(bj, n_blk):
                    tiles_j[(bi, bj)] = _cho_syrk_tile_gpu_f64(tiles_j[(bi, bj)], tiles_j[(bi, bk)], l_jk_j)

    l_out = jnp.zeros((n, n), dtype=jnp.float64)
    for bi in range(n_blk):
        r0, r1 = bi * blk, min(n, (bi + 1) * blk)
        nr = r1 - r0
        for bj in range(bi + 1):
            c0, c1 = bj * blk, min(n, (bj + 1) * blk)
            nc = c1 - c0
            tile = tiles_j.pop((bi, bj))[:nr, :nc]
            if bi == bj:
                tile = jnp.tril(tile)
            l_out = l_out.at[r0:r1, c0:c1].set(tile)
    return l_out


def compute_two_center_metric_np(
    aux_basis: BasisSetData,
    rqm: np.ndarray,
    *,
    normalize: bool = True,
    omega: float = 0.0,
) -> np.ndarray:
    """Computes the exact FP64 2-center auxiliary metric ``(P | w | Q)``.

    Dispatches to the CUDA FFI strip kernel when ``Md >= 256`` and ``max_l <= 2``,
    falling back to vectorized CPU McMurchie-Davidson recursion otherwise.

    Args:
        aux_basis: Auxiliary density-fitting basis set (``Md`` functions).
        rqm: QM nuclear coordinates, shape ``(natom, 3)`` in Bohr.
        normalize: Apply Cartesian axial normalization scales when True.
        omega: Range-separation parameter in ``Bohr^-1``; ``0.0`` selects the
            full ``1/r`` Coulomb kernel and ``> 0`` selects ``erf(omega*r)/r``.

    Returns:
        Symmetric ``float64`` matrix of shape ``(Md, Md)`` in atomic units.
    """
    md = aux_basis.num_functions
    if md >= 256 and aux_basis.max_l <= 2:
        if cuda_ffi.cuda_ffi_available():
            rqm_j = jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64)
            # Flatten full column aux primitive list once on GPU
            col_at_l, col_l_l, col_fc0_l, col_gam_l, col_ccg_l = [], [], [], [], []
            for s in range(aux_basis.num_shells):
                np_s = int(aux_basis.shell_nprim[s])
                if np_s <= 0:
                    continue
                at_s = int(aux_basis.shell_atom[s])
                lv_s = int(aux_basis.shell_l[s])
                fc_s = int(aux_basis.shell_func_start[s])
                gam_s = aux_basis.shell_exps[s, :np_s].astype(np.float64)
                cc_s = aux_basis.shell_coefs[s, :np_s].astype(np.float64)
                col_at_l.append(np.full(np_s, at_s, dtype=np.int32))
                col_l_l.append(np.full(np_s, lv_s, dtype=np.int32))
                col_fc0_l.append(np.full(np_s, fc_s, dtype=np.int32))
                col_gam_l.append(gam_s)
                col_ccg_l.append(cc_s / gam_s)
            if not col_at_l:
                return np.zeros((md, md), dtype=np.float64)
            col_aux_gpu = (
                jnp.asarray(np.concatenate(col_at_l), dtype=jnp.int32),
                jnp.asarray(np.concatenate(col_l_l), dtype=jnp.int32),
                jnp.asarray(np.concatenate(col_fc0_l), dtype=jnp.int32),
                jnp.asarray(np.concatenate(col_gam_l), dtype=jnp.float64),
                jnp.asarray(np.concatenate(col_ccg_l), dtype=jnp.float64),
            )
            max_strip_rows = max(512, min(md, (384 * 1024 * 1024) // max(md * 8, 1)))
            row_blocks, n_rows_fixed = build_aux_shell_blocks_cuda(aux_basis, max_strip_rows)
            g_mat_np = np.empty((md, md), dtype=np.float64)
            for r0, r1, row_blk_arrs in row_blocks:
                strip_j = cuda_ffi.eval_2c_metric_strip_cuda(
                    rqm_j, *row_blk_arrs, *col_aux_gpu,
                    n_rows=n_rows_fixed, md=md, normalize=normalize, omega=omega,
                )
                g_mat_np[r0:r1] = np.asarray(jax.device_get(strip_j[: r1 - r0]), dtype=np.float64)
            return 0.5 * (g_mat_np + g_mat_np.T)

    g_mat_np = np.zeros((md, md), dtype=np.float64)
    aux_grps = _shell_prims_by_l(aux_basis, rqm)

    for l_a in range(aux_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = aux_grps[l_a], aux_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l)
            num_sp = len(sh_a)
            num_prims = len(pa_idx)
            if num_prims == 0:
                continue

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            ra = ga["prim_pos"][pa_idx]
            rb = gb["prim_pos"][pb_idx]
            al = ga["prim_exp"][pa_idx]
            be = gb["prim_exp"][pb_idx]
            ca = ga["prim_coef"][pa_idx]
            cb = gb["prim_coef"][pb_idx]

            ea = hermite_e_single_center_1d_np(l_a, 0.5 / al)
            eb = hermite_e_single_center_1d_np(l_b, 0.5 / be)
            apb = al + be
            eta = (al * be) / apb
            rab = ra - rb
            r_tab = hermite_r_3d_np(l_a + l_b, eta, rab[:, 0], rab[:, 1], rab[:, 2], omega=omega)
            pref = ca * cb * (PI5 / (al * be * np.sqrt(apb)))
            scales_a = _comp_axial_scales(l_a, normalize)
            scales_b = _comp_axial_scales(l_b, normalize)

            g_prim = np.empty((num_prims, deg_a, deg_b), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    acc = np.zeros_like(al)
                    for t in range(ix + 1):
                        eat = ea.get((ix, t))
                        if eat is None:
                            continue
                        for u in range(iy + 1):
                            eau = ea.get((iy, u))
                            if eau is None:
                                continue
                            for v in range(iz_p + 1):
                                eav = ea.get((iz_p, v))
                                if eav is None:
                                    continue
                                ea_tuv = eat * eau * eav
                                for tp in range(jx + 1):
                                    ebtp = eb.get((jx, tp))
                                    if ebtp is None:
                                        continue
                                    for up in range(jy + 1):
                                        ebup = eb.get((jy, up))
                                        if ebup is None:
                                            continue
                                        for vp in range(jz + 1):
                                            ebvp = eb.get((jz, vp))
                                            if ebvp is None:
                                                continue
                                            sign = -1.0 if ((tp + up + vp) & 1) else 1.0
                                            acc += sign * ea_tuv * (ebtp * ebup * ebvp) * r_tab[(t + tp, u + up, v + vp)]
                    g_prim[:, idx_a, idx_b] = pref * (sa * scales_b[idx_b]) * acc

            if len(sp_id) == num_sp and np.array_equal(sp_id, np.arange(num_sp)):
                g_sp = g_prim
            else:
                g_sp = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
                np.add.at(g_sp, sp_id, g_prim)
            _scatter_shell_blocks_to_matrix(
                g_mat_np, g_sp,
                ga["shell_func_start"][sh_a], gb["shell_func_start"][sh_b],
                deg_a, deg_b, same_l,
            )

    return 0.5 * (g_mat_np + g_mat_np.T)


def build_coulomb_fit_data(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    rqm: np.ndarray,
    rmax: float = 16.0,
    rmaxs: float = 5.0,
    normalize: bool = True,
    timer: HierarchicalTimer | None = None,
    omega: float = 0.0,
    prefer_gpu_3c: bool = False,
) -> CoulombFitData:
    """Builds 2-center metric factors and 3-center RI-J data for Coulomb evaluation.

    Automatically selects the Cholesky/inverse path by auxiliary dimension ``Md``
    (explicit ``G^-1`` for ``Md < 2000``; direct GPU, Tensor-Core Ozaki-II blocked
    GPU, or host-paged Cholesky for ``Md >= 2000``; skips Cholesky when
    ``omega > 0`` since attenuated metrics can have near-zero tight eigenvalues)
    and selects CPU, in-core mixed-precision GPU, or matrix-free direct-3c CUDA
    for the 3-center integrals ``(mu nu | k)``.

    Args:
        ao_basis: Orbital basis set (``M`` functions).
        aux_basis: Auxiliary basis set (``Md`` functions).
        rqm: QM nuclear coordinates, shape ``(natom, 3)`` in Bohr.
        rmax: Gaussian exponent-weighted pair screening cutoff (dimensionless).
        rmaxs: Tight-pair threshold separating FP64 vs FP32 3-center storage.
        normalize: Apply Cartesian axial normalization scales when True.
        timer: Optional hierarchical profiler.
        omega: Range-separation parameter in ``Bohr^-1`` (``0.0`` for ``1/r``).
        prefer_gpu_3c: Lower the GPU 3-center dispatch crossover for warm GPU runs.

    Returns:
        ``CoulombFitData`` ready for ``solve_coulomb_ri_j`` and nuclear forces.
    """
    m = ao_basis.num_functions
    md = aux_basis.num_functions

    # --- 1. 2-Center Auxiliary Metric G_{kl} (Fast Vectorized C/NumPy + LAPACK dpotrf/dpotri!) ---
    if timer is not None:
        timer.start("Coulomb G matrix")
    aux_grps = _shell_prims_by_l(aux_basis, rqm)
    g_mat_np = compute_two_center_metric_np(aux_basis, rqm, normalize=normalize, omega=omega)

    if timer is not None:
        timer.start("G invert")
    use_cholesky_g = md >= 2000
    g_cho_cpu: tuple[np.ndarray, bool] | None = None
    if omega > 0.0:
        # Attenuated erf(omega*r)/r 2c metric can have near-zero tight eigenvalues; skip Cholesky and return G_mat directly
        g_mat_j = jnp.asarray(0.5 * (g_mat_np + g_mat_np.T), dtype=jnp.float64)
        g_inv_j = jnp.zeros((0, 0), dtype=jnp.float64)
        sync_g = g_mat_j
    elif use_cholesky_g:
        has_cuda = cuda_ffi.cuda_ffi_available()
        if has_cuda and md <= 5500:
            # Direct donated GPU FP64 Cholesky for small/medium Md (<= 240 MiB VRAM)
            l_gpu = _cho_direct_gpu_f64(jnp.asarray(g_mat_np, dtype=jnp.float64))
            g_mat_j = l_gpu
            sync_g = g_mat_j
        elif has_cuda and md <= 11500:
            # Device-resident Tensor-Core Ozaki-II blocked Cholesky (3-4x faster than cuSolver dpotrf!)
            l_gpu = cho_factor_blocked_gpu_resident(g_mat_np, blk=2048)
            g_mat_j = l_gpu
            sync_g = g_mat_j
        elif has_cuda:
            # Host-paged Tensor-Core Ozaki-II blocked GPU FP64 Cholesky for huge Md (e.g. Crambin Md=18489)
            l_np = cho_factor_blocked_gpu(g_mat_np, blk=2048)
            g_cho_cpu = (l_np, True)
            g_mat_j = jnp.zeros((0, 0), dtype=jnp.float64)
            sync_g = None
        else:
            c_fac = cho_factor(g_mat_np, lower=True, check_finite=False)
            if md >= 8000:
                g_cho_cpu = c_fac
                g_mat_j = jnp.zeros((0, 0), dtype=jnp.float64)
                sync_g = None
            else:
                g_mat_j = jnp.asarray(c_fac[0], dtype=jnp.float64)
                sync_g = g_mat_j
        g_inv_j = jnp.zeros((0, 0), dtype=jnp.float64)
    else:
        c_fac = cho_factor(g_mat_np, lower=True, check_finite=False)
        g_inv_np = cho_solve(c_fac, np.eye(md, dtype=np.float64), check_finite=False)
        g_inv_np = 0.5 * (g_inv_np + g_inv_np.T)
        g_mat_j = jnp.asarray(g_mat_np, dtype=jnp.float64)
        g_inv_j = jnp.asarray(g_inv_np, dtype=jnp.float64)
        sync_g = g_inv_j
    if timer is not None:
        timer.pause("G invert", sync_after=sync_g)
        timer.pause("Coulomb G matrix")

    # --- 2. 3-Center Integrals (mu nu | k): CPU fast-path when small, unified 3-bucket GPU when large ---
    if timer is not None:
        timer.start("Coulomb precalc")
    diff_at = rqm[:, None, :] - rqm[None, :, :]
    d2_at = np.sum(diff_at * diff_at, axis=-1)
    atmin = ao_basis.atmin
    mu_at = (atmin[:, None] * atmin[None, :]) / (atmin[:, None] + atmin[None, :])
    neighbor_atoms = (mu_at * d2_at) < rmax

    ao_grps = _shell_prims_by_l(ao_basis, rqm)
    use_cpu_3c = (m * md) <= (4_000 if prefer_gpu_3c else 60_000)

    aux_info: dict[int, _AuxGroupInfo] = {}
    exp_aux_off = 0
    for l_c in range(aux_basis.max_l + 1):
        gc = aux_grps[l_c]
        if gc["num_shells"] > 0:
            assert int(gc["shell_func_start"][0]) == exp_aux_off, (
                f"Expected contiguous l={l_c} aux offset {exp_aux_off}, got {gc['shell_func_start'][0]}"
            )
            exp_aux_off += gc["num_shells"] * ANG_DEG[l_c]
            aux_info[l_c] = {
                "num_shells": gc["num_shells"],
                "func_start0": int(gc["shell_func_start"][0]),
                "prim_local_sh": gc["prim_local_sh"],
                "all_single_prim": len(gc["prim_local_sh"]) == gc["num_shells"],
                "rc_np": gc["prim_pos"],
                "gamma_np": gc["prim_exp"],
                "cc_np": gc["prim_coef"],
            }

    kkind_d_parts: list[np.ndarray] = []
    cool_d_parts: list[np.ndarray] = []
    kkind_s_parts: list[np.ndarray] = []
    cool_s_parts: list[np.ndarray] = []

    gpu_buckets: dict[str, dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]] = {
        "tight": {1: [], 2: [], 4: []},
        "loose": {1: [], 2: [], 4: []},
    }
    _bucket_l_map = {(0, 0): 1, (1, 0): 1, (2, 0): 2, (1, 1): 2, (2, 1): 4, (2, 2): 4}
    _bucket_q_map = {1: 3, 2: 9, 4: 36}
    _bucket_b_map = {1: 256, 2: 256, 4: 128}
    mm_tot = (m * (m + 1)) // 2

    can_cuda_direct = (
        (not use_cpu_3c)
        and (omega == 0.0)
        and (ao_basis.max_l <= 2)
        and (aux_basis.max_l <= 2)
        and cuda_ffi.cuda_ffi_available()
    )
    cuda_tight_direct = False
    cuda_loose_direct = False
    cuda_tight_parts: list[tuple[np.ndarray, ...]] = []
    cuda_loose_parts: list[tuple[np.ndarray, ...]] = []

    def _mark_unique_kk(
        used_mask: np.ndarray,
        ga: ShellGroup,
        gb: ShellGroup,
        sh_a: np.ndarray,
        sh_b: np.ndarray,
        sp_id: np.ndarray,
        sel: np.ndarray,
        deg_a: int,
        deg_b: int,
        same_l: bool,
    ) -> None:
        if len(sel) == 0:
            return
        act_sp = np.unique(sp_id[sel])
        sa = sh_a[act_sp]
        sb = sh_b[act_sp]
        fa_s = ga["shell_func_start"][sa]
        fb_s = gb["shell_func_start"][sb]
        diff_sh = (sa != sb) if same_l else None
        for idx_a in range(deg_a):
            i_fn = fa_s + idx_a
            for idx_b in range(deg_b):
                j_fn = fb_s + idx_b
                if same_l and idx_a < idx_b:
                    assert diff_sh is not None
                    im = i_fn[diff_sh]
                    jm = j_fn[diff_sh]
                    if len(im) > 0:
                        used_mask[im + ((2 * m - jm - 1) * jm) // 2] = True
                else:
                    used_mask[i_fn + ((2 * m - j_fn - 1) * j_fn) // 2] = True

    def _pack_gpu_bucket_entry(
        reg_name: str,
        l_a: int,
        l_b: int,
        same_l: bool,
        ga: ShellGroup,
        gb: ShellGroup,
        sh_a: np.ndarray,
        sh_b: np.ndarray,
        sp_id: np.ndarray,
        ra_all: np.ndarray,
        rb_all: np.ndarray,
        al_all: np.ndarray,
        be_all: np.ndarray,
        ca_all: np.ndarray,
        cb_all: np.ndarray,
        rexp: np.ndarray,
        sel: np.ndarray,
    ) -> None:
        n_sel = len(sel)
        if n_sel == 0:
            return
        l_ab_max = _bucket_l_map[(l_a, l_b)]
        q_bucket = _bucket_q_map[l_ab_max]
        tuv_idx_map = _TUV_INDEX_BY_L[l_ab_max]
        scales_a = _comp_axial_scales(l_a, normalize)
        scales_b = _comp_axial_scales(l_b, normalize)
        sel_sp = sp_id[sel]
        act_sh_a = sh_a[sel_sp]
        act_sh_b = sh_b[sel_sp]
        fa_s = ga["shell_func_start"][act_sh_a]
        fb_s = gb["shell_func_start"][act_sh_b]
        ra_s, rb_s = ra_all[sel], rb_all[sel]
        al_s, be_s = al_all[sel], be_all[sel]
        p_s = al_s + be_s
        inv_p = 1.0 / p_s
        p_pos = (al_s[:, None] * ra_s + be_s[:, None] * rb_s) * inv_p[:, None]
        pref_base = ca_all[sel] * cb_all[sel] * np.exp(-rexp[sel])

        ex = hermite_e_1d_np(l_a, l_b, p_pos[:, 0] - ra_s[:, 0], p_pos[:, 0] - rb_s[:, 0], 0.5 * inv_p)
        ey = hermite_e_1d_np(l_a, l_b, p_pos[:, 1] - ra_s[:, 1], p_pos[:, 1] - rb_s[:, 1], 0.5 * inv_p)
        ez = hermite_e_1d_np(l_a, l_b, p_pos[:, 2] - ra_s[:, 2], p_pos[:, 2] - rb_s[:, 2], 0.5 * inv_p)

        e_ab = np.zeros((n_sel, q_bucket, len(tuv_idx_map)), dtype=np.float64)
        kk_ab = np.full((n_sel, q_bucket), -1, dtype=np.int32)
        q_idx = 0
        diff_sh = (act_sh_a != act_sh_b) if same_l else None
        for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
            sa = scales_a[idx_a]
            for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                need_mask = same_l and idx_a < idx_b
                sab_pref = pref_base * (sa * scales_b[idx_b])
                i_fn = fa_s + idx_a
                j_fn = fb_s + idx_b
                kk_q = i_fn + ((2 * m - j_fn - 1) * j_fn) // 2
                if need_mask:
                    assert diff_sh is not None
                    sab_pref = np.where(diff_sh, sab_pref, 0.0)
                    kk_ab[:, q_idx] = np.where(diff_sh, kk_q, -1)
                else:
                    kk_ab[:, q_idx] = kk_q
                for t in range(ix + jx + 1):
                    ext = ex.get((ix, jx, t))
                    if ext is None:
                        continue
                    for u in range(iy + jy + 1):
                        eyu = ey.get((iy, jy, u))
                        if eyu is None:
                            continue
                        exy = ext * eyu
                        for v in range(iz_p + jz + 1):
                            ezv = ez.get((iz_p, jz, v))
                            if ezv is None:
                                continue
                            e_ab[:, q_idx, tuv_idx_map[(t, u, v)]] = sab_pref * exy * ezv
                q_idx += 1

        gpu_buckets[reg_name][l_ab_max].append((p_pos, p_s, e_ab, kk_ab))

    def _pack_cuda_direct_entry(
        dst_list: list[tuple[np.ndarray, ...]],
        l_a: int,
        l_b: int,
        same_l: bool,
        ga: ShellGroup,
        gb: ShellGroup,
        sh_a: np.ndarray,
        sh_b: np.ndarray,
        sp_id: np.ndarray,
        al_all: np.ndarray,
        be_all: np.ndarray,
        ca_all: np.ndarray,
        cb_all: np.ndarray,
        sel: np.ndarray,
    ) -> None:
        n_sel = len(sel)
        if n_sel == 0:
            return
        sp_s = sp_id[sel]
        act_sh_a = sh_a[sp_s]
        act_sh_b = sh_b[sp_s]
        same_sh = (act_sh_a == act_sh_b) if same_l else np.zeros(n_sel, dtype=bool)
        dst_list.append((
            ga["shell_atom"][act_sh_a].astype(np.int32),
            gb["shell_atom"][act_sh_b].astype(np.int32),
            np.full(n_sel, l_a, dtype=np.int32),
            np.full(n_sel, l_b, dtype=np.int32),
            ga["shell_func_start"][act_sh_a].astype(np.int32),
            gb["shell_func_start"][act_sh_b].astype(np.int32),
            same_sh.astype(np.int32),
            al_all[sel].astype(np.float64),
            be_all[sel].astype(np.float64),
            (ca_all[sel] * cb_all[sel]).astype(np.float64),
        ))

    if can_cuda_direct:
        # Fast pre-pass: classify Tier 1/2/3 BEFORE building any Hermite E_ab tables!
        # Saves ~10 GB host RAM and ~5 s setup on Tier-3 molecules (Olestra/Crambin).
        used_tight = np.zeros(mm_tot, dtype=bool)
        used_loose = np.zeros(mm_tot, dtype=bool)
        screened_blocks: list[
            tuple[
                int, int, bool, ShellGroup, ShellGroup,
                np.ndarray, np.ndarray, np.ndarray,
                np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                np.ndarray, np.ndarray, np.ndarray,
            ]
        ] = []
        for l_a in range(ao_basis.max_l + 1):
            for l_b in range(l_a + 1):
                ga, gb = ao_grps[l_a], ao_grps[l_b]
                if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                    continue
                same_l = l_a == l_b
                na, nb = ga["num_shells"], gb["num_shells"]
                if same_l:
                    ia, ib = np.tril_indices(na)
                else:
                    ia_m, ib_m = np.meshgrid(np.arange(na), np.arange(nb), indexing="ij")
                    ia, ib = ia_m.ravel(), ib_m.ravel()
                keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
                allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
                if len(allowed_sp) == 0:
                    continue
                pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(
                    ga, gb, same_l, allowed_shell_pairs=allowed_sp
                )
                ra_all = ga["prim_pos"][pa_idx]
                rb_all = gb["prim_pos"][pb_idx]
                al_all = ga["prim_exp"][pa_idx]
                be_all = gb["prim_exp"][pb_idx]
                ca_all = ga["prim_coef"][pa_idx]
                cb_all = gb["prim_coef"][pb_idx]
                rab = ra_all - rb_all
                rexp = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
                sel_t = np.where(rexp < rmaxs)[0]
                sel_l = np.where((rexp >= rmaxs) & (rexp < rmax))[0]
                if len(sel_t) == 0 and len(sel_l) == 0:
                    continue
                deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                _mark_unique_kk(used_tight, ga, gb, sh_a, sh_b, sp_id, sel_t, deg_a, deg_b, same_l)
                _mark_unique_kk(used_loose, ga, gb, sh_a, sh_b, sp_id, sel_l, deg_a, deg_b, same_l)
                screened_blocks.append((
                    l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
                    ra_all, rb_all, al_all, be_all, ca_all, cb_all, rexp, sel_t, sel_l,
                ))

        n_u_t_est = int(np.count_nonzero(used_tight))
        n_u_l_est = int(np.count_nonzero(used_loose))
        est_t_bytes = n_u_t_est * md * 8
        est_d_bytes = est_t_bytes + n_u_l_est * md * 4
        cuda_tight_direct = est_t_bytes > GPU_COULOMB_VRAM_BUDGET
        cuda_loose_direct = est_d_bytes > GPU_COULOMB_VRAM_BUDGET

        for (
            l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
            ra_all, rb_all, al_all, be_all, ca_all, cb_all, rexp, sel_t, sel_l,
        ) in screened_blocks:
            if cuda_tight_direct:
                _pack_cuda_direct_entry(
                    cuda_tight_parts, l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
                    al_all, be_all, ca_all, cb_all, sel_t,
                )
            else:
                _pack_gpu_bucket_entry(
                    "tight", l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
                    ra_all, rb_all, al_all, be_all, ca_all, cb_all, rexp, sel_t,
                )
            if cuda_loose_direct:
                _pack_cuda_direct_entry(
                    cuda_loose_parts, l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
                    al_all, be_all, ca_all, cb_all, sel_l,
                )
            else:
                _pack_gpu_bucket_entry(
                    "loose", l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
                    ra_all, rb_all, al_all, be_all, ca_all, cb_all, rexp, sel_l,
                )
    else:
        for l_a in range(ao_basis.max_l + 1):
            for l_b in range(l_a + 1):
                ga, gb = ao_grps[l_a], ao_grps[l_b]
                if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                    continue
                same_l = l_a == l_b
                na, nb = ga["num_shells"], gb["num_shells"]
                if same_l:
                    ia, ib = np.tril_indices(na)
                else:
                    ia_m, ib_m = np.meshgrid(np.arange(na), np.arange(nb), indexing="ij")
                    ia, ib = ia_m.ravel(), ib_m.ravel()

                keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
                allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
                if len(allowed_sp) == 0:
                    continue

                pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(
                    ga, gb, same_l, allowed_shell_pairs=allowed_sp
                )
                ra_all = ga["prim_pos"][pa_idx]
                rb_all = gb["prim_pos"][pb_idx]
                al_all = ga["prim_exp"][pa_idx]
                be_all = gb["prim_exp"][pb_idx]
                ca_all = ga["prim_coef"][pa_idx]
                cb_all = gb["prim_coef"][pb_idx]

                rab = ra_all - rb_all
                d2 = np.sum(rab * rab, axis=-1)
                rexp = (al_all * be_all / (al_all + be_all)) * d2

                use_cpu_pair = use_cpu_3c or (l_a >= 3) or (aux_basis.max_l > 2)

                for reg_name, mask_reg, np_dtype, k_list, c_list in (
                    ("tight", rexp < rmaxs, np.float64, kkind_d_parts, cool_d_parts),
                    ("loose", (rexp >= rmaxs) & (rexp < rmax), np.float32, kkind_s_parts, cool_s_parts),
                ):
                    sel = np.where(mask_reg)[0]
                    if len(sel) == 0:
                        continue

                    deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                    n_sel = len(sel)

                    if use_cpu_pair:
                        active_sp, inv_sp = np.unique(sp_id[sel], return_inverse=True)
                        n_act_sp = len(active_sp)
                        sp_3c = np.zeros((n_act_sp, deg_a, deg_b, md), dtype=np_dtype)
                        cpu_b_blk = 2048
                        for b0 in range(0, n_sel, cpu_b_blk):
                            b1 = min(b0 + cpu_b_blk, n_sel)
                            sel_b = sel[b0:b1]
                            inv_b = inv_sp[b0:b1]
                            nb_cur = b1 - b0
                            for l_c, adev in aux_info.items():
                                deg_c = ANG_DEG[l_c]
                                c0 = adev["func_start0"]
                                blk_np = _eval_3c_prim_chunk_np(
                                    l_a, l_b, l_c, normalize, np_dtype,
                                    ra_all[sel_b], rb_all[sel_b], al_all[sel_b], be_all[sel_b], ca_all[sel_b], cb_all[sel_b],
                                    adev["rc_np"], adev["gamma_np"], adev["cc_np"],
                                    omega=omega,
                                )
                                if adev["all_single_prim"]:
                                    flat_c = blk_np.reshape((nb_cur, deg_a, deg_b, adev["num_shells"] * deg_c))
                                else:
                                    sh_buf = np.zeros((nb_cur, deg_a, deg_b, adev["num_shells"], deg_c), dtype=np_dtype)
                                    np.add.at(sh_buf, (slice(None), slice(None), slice(None), adev["prim_local_sh"], slice(None)), blk_np)  # type: ignore[arg-type]
                                    flat_c = sh_buf.reshape((nb_cur, deg_a, deg_b, adev["num_shells"] * deg_c))
                                np.add.at(sp_3c[:, :, :, c0 : c0 + adev["num_shells"] * deg_c], inv_b, flat_c)

                        act_sh_a = sh_a[active_sp]
                        act_sh_b = sh_b[active_sp]
                        fa_s = ga["shell_func_start"][act_sh_a]
                        fb_s = gb["shell_func_start"][act_sh_b]
                        if same_l:
                            diag_mask = act_sh_a == act_sh_b
                            off_mask = ~diag_mask
                            if np.any(diag_mask):
                                ca_tril, cb_tril = np.tril_indices(deg_a)
                                i_fn = fa_s[diag_mask, None] + ca_tril[None, :]
                                j_fn = fb_s[diag_mask, None] + cb_tril[None, :]
                                kk = i_fn + ((2 * m - j_fn - 1) * j_fn) // 2
                                vals = sp_3c[diag_mask][:, ca_tril, cb_tril, :]
                                k_list.append(kk.reshape(-1).astype(np.int32))
                                c_list.append(vals.reshape(-1, md))
                            if np.any(off_mask):
                                ca_grid, cb_grid = np.meshgrid(np.arange(deg_a), np.arange(deg_b), indexing="ij")
                                ca_r, cb_r = ca_grid.ravel(), cb_grid.ravel()
                                i_fn = fa_s[off_mask, None] + ca_r[None, :]
                                j_fn = fb_s[off_mask, None] + cb_r[None, :]
                                kk = i_fn + ((2 * m - j_fn - 1) * j_fn) // 2
                                vals = sp_3c[off_mask].reshape(-1, md)
                                k_list.append(kk.reshape(-1).astype(np.int32))
                                c_list.append(vals)
                        else:
                            ca_grid, cb_grid = np.meshgrid(np.arange(deg_a), np.arange(deg_b), indexing="ij")
                            ca_r, cb_r = ca_grid.ravel(), cb_grid.ravel()
                            i_fn = fa_s[:, None] + ca_r[None, :]
                            j_fn = fb_s[:, None] + cb_r[None, :]
                            kk = i_fn + ((2 * m - j_fn - 1) * j_fn) // 2
                            vals = sp_3c.reshape(-1, md)
                            k_list.append(kk.reshape(-1).astype(np.int32))
                            c_list.append(vals)
                    else:
                        _pack_gpu_bucket_entry(
                            reg_name, l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
                            ra_all, rb_all, al_all, be_all, ca_all, cb_all, rexp, sel,
                        )

    kk_bucket_step = 256 if mm_tot <= 8192 else 2048

    def _bucket_pad_unique_kk(unique_kk: np.ndarray) -> tuple[np.ndarray, int]:
        """Pad unique packed indices up to a clean bucket (<= mm_tot) with strictly unique unused indices."""
        n_u = len(unique_kk)
        n_pad = min(mm_tot, ((n_u + kk_bucket_step - 1) // kk_bucket_step) * kk_bucket_step)
        if n_pad <= n_u:
            return unique_kk.astype(np.int32, copy=False), n_u
        used = np.zeros(mm_tot, dtype=bool)
        used[unique_kk] = True
        pad_idx = np.flatnonzero(~used)[: n_pad - n_u].astype(np.int32)
        return np.concatenate([unique_kk.astype(np.int32, copy=False), pad_idx]), n_pad

    if use_cpu_3c:
        if kkind_d_parts:
            kkind_d_np = np.concatenate(kkind_d_parts)
            cool_d_np = np.concatenate(cool_d_parts, axis=0)
            order_d = np.argsort(kkind_d_np)
            kk_d_sorted = kkind_d_np[order_d]
            kk_d_pad, n_d_pad = _bucket_pad_unique_kk(kk_d_sorted)
            cool_d_t = np.zeros((md, n_d_pad), dtype=np.float64)
            cool_d_t[:, : len(kk_d_sorted)] = cool_d_np[order_d].T
            kkind_d_j = jnp.asarray(kk_d_pad, dtype=jnp.int32)
            cool_d_j = jnp.asarray(cool_d_t, dtype=jnp.float64)
        else:
            kkind_d_j = jnp.zeros((0,), dtype=jnp.int32)
            cool_d_j = jnp.zeros((md, 0), dtype=jnp.float64)

        if kkind_s_parts:
            kkind_s_np = np.concatenate(kkind_s_parts)
            cool_s_np = np.concatenate(cool_s_parts, axis=0)
            order_s = np.argsort(kkind_s_np)
            kk_s_sorted = kkind_s_np[order_s]
            kk_s_pad, n_s_pad = _bucket_pad_unique_kk(kk_s_sorted)
            cool_s_t = np.zeros((md, n_s_pad), dtype=np.float32)
            cool_s_t[:, : len(kk_s_sorted)] = cool_s_np[order_s].T
            kkind_s_j = jnp.asarray(kk_s_pad, dtype=jnp.int32)
            cool_s_j = jnp.asarray(cool_s_t, dtype=jnp.float32)
        else:
            kkind_s_j = jnp.zeros((0,), dtype=jnp.int32)
            cool_s_j = jnp.zeros((md, 0), dtype=jnp.float32)
    else:
        def _prep_aux(lv: int):
            if lv not in aux_info:
                return (
                    False, True, 0,
                    jnp.zeros((0, 3), dtype=jnp.float64),
                    jnp.zeros((0,), dtype=jnp.float64),
                    jnp.zeros((0,), dtype=jnp.float64),
                    jnp.zeros((0,), dtype=jnp.int32),
                )
            a = aux_info[lv]
            return (
                True, a["all_single_prim"], a["num_shells"],
                jnp.asarray(a["rc_np"], dtype=jnp.float64),
                jnp.asarray(a["gamma_np"], dtype=jnp.float64),
                jnp.asarray(a["cc_np"], dtype=jnp.float64),
                jnp.asarray(a["prim_local_sh"], dtype=jnp.int32),
            )

        has_s, sp_s, n_sh_s, rc_s, g_s, cc_s, psh_s = _prep_aux(0)
        has_p, sp_p, n_sh_p, rc_p, g_p, cc_p, psh_p = _prep_aux(1)
        has_d, sp_d, n_sh_d, rc_d, g_d, cc_d, psh_d = _prep_aux(2)

        def _count_unique(reg_name: str) -> int:
            buckets = gpu_buckets[reg_name]
            valid_chunks = [kk[kk >= 0] for lst in buckets.values() for (_, _, _, kk) in lst]
            valid_chunks = [v for v in valid_chunks if len(v) > 0]
            if not valid_chunks:
                return 0
            return len(np.unique(np.concatenate(valid_chunks)))

        n_u_tight = _count_unique("tight")
        n_u_loose = _count_unique("loose")
        est_tight_bytes = n_u_tight * md * 8
        est_dense_bytes = est_tight_bytes + n_u_loose * md * 4

        def _build_region_gpu(reg_name: str, out_dtype: DTypeLike) -> tuple[jax.Array, jax.Array]:
            buckets = gpu_buckets[reg_name]
            valid_chunks = [kk[kk >= 0] for lst in buckets.values() for (_, _, _, kk) in lst]
            valid_chunks = [v for v in valid_chunks if len(v) > 0]
            if not valid_chunks:
                return jnp.zeros((0,), dtype=jnp.int32), jnp.zeros((md, 0), dtype=out_dtype)

            unique_kk = np.unique(np.concatenate(valid_chunks))
            # Bucket-pad unique pair dimension (with strictly unique unused indices and zero columns)
            # so MD/NEB/IRC steps keep constant shapes for _strip_and_transpose_3c and RI-J kernels!
            kk_padded, n_unique_pad = _bucket_pad_unique_kk(unique_kk)
            kkind_j = jnp.asarray(kk_padded, dtype=jnp.int32)
            cool_acc = jnp.zeros((n_unique_pad + 1, md), dtype=out_dtype)

            for l_ab_max in (1, 2, 4):
                entries = buckets[l_ab_max]
                if not entries:
                    continue
                p_pos_c = np.concatenate([e[0] for e in entries], axis=0)
                p_exp_c = np.concatenate([e[1] for e in entries], axis=0)
                e_ab_c = np.concatenate([e[2] for e in entries], axis=0)
                kk_c = np.concatenate([e[3] for e in entries], axis=0)

                dst_col = np.full(kk_c.shape, n_unique_pad, dtype=np.int32)
                v_mask = kk_c >= 0
                dst_col[v_mask] = np.searchsorted(unique_kk, kk_c[v_mask]).astype(np.int32)

                b_size = _bucket_b_map[l_ab_max]
                n_tot = len(p_pos_c)
                n_chunks_raw = (n_tot + b_size - 1) // b_size
                n_chunks = ((n_chunks_raw + 3) // 4) * 4
                pad = n_chunks * b_size - n_tot
                if pad > 0:
                    p_pos_c = np.pad(p_pos_c, ((0, pad), (0, 0)), constant_values=0.0)
                    p_exp_c = np.pad(p_exp_c, (0, pad), constant_values=1.0)
                    e_ab_c = np.pad(e_ab_c, ((0, pad), (0, 0), (0, 0)), constant_values=0.0)
                    dst_col = np.pad(dst_col, ((0, pad), (0, 0)), constant_values=n_unique_pad)

                q_b = e_ab_c.shape[1]
                m_b = e_ab_c.shape[2]
                cool_acc = _accum_3c_bucket_gpu(
                    l_ab_max, normalize, out_dtype,
                    has_s, has_p, has_d, sp_s, sp_p, sp_d, n_sh_s, n_sh_p, n_sh_d,
                    cool_acc,
                    jnp.asarray(p_pos_c.reshape((n_chunks, b_size, 3)), dtype=jnp.float64),
                    jnp.asarray(p_exp_c.reshape((n_chunks, b_size)), dtype=jnp.float64),
                    jnp.asarray(e_ab_c.reshape((n_chunks, b_size, q_b, m_b)), dtype=jnp.float64),
                    jnp.asarray(dst_col.reshape((n_chunks, b_size, q_b)), dtype=jnp.int32),
                    rc_s, g_s, cc_s, psh_s,
                    rc_p, g_p, cc_p, psh_p,
                    rc_d, g_d, cc_d, psh_d,
                    omega=omega,
                )

            cool_t = _strip_and_transpose_3c(cool_acc, n_unique_pad)
            del cool_acc
            return kkind_j, cool_t

        def _pack_direct_regions(reg_specs: tuple[tuple[str, DTypeLike], ...]) -> DirectCoulomb3cData:
            k_max = max(int(rc_s.shape[0]), int(rc_p.shape[0]), int(rc_d.shape[0]), 1)
            direct_b_map = {
                1: 128 if k_max > 2500 else 256,
                2: 128 if k_max > 2500 else 256,
                4: 64 if k_max > 2500 else 128,
            }
            raw_regions: list[tuple[int, DTypeLike, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            total_bucket_bytes = 0
            for rn, target_dt in reg_specs:
                np_dt = np.float64 if target_dt == jnp.float64 else np.float32
                for l_ab_max in (1, 2, 4):
                    entries = gpu_buckets[rn][l_ab_max]
                    if not entries:
                        continue
                    p_pos_c = np.concatenate([e[0] for e in entries], axis=0).astype(np_dt, copy=False)
                    p_exp_c = np.concatenate([e[1] for e in entries], axis=0).astype(np_dt, copy=False)
                    e_ab_c = np.concatenate([e[2] for e in entries], axis=0).astype(np_dt, copy=False)
                    kk_c = np.concatenate([e[3] for e in entries], axis=0)
                    total_bucket_bytes += p_pos_c.nbytes + p_exp_c.nbytes + e_ab_c.nbytes + kk_c.nbytes
                    raw_regions.append((l_ab_max, target_dt, p_pos_c, p_exp_c, e_ab_c, kk_c))

            keep_on_gpu = total_bucket_bytes <= GPU_DIRECT_BUCKET_VRAM_BUDGET
            packed_buckets: list[tuple[int, DTypeLike, bool, tuple[tuple[np.ndarray | jax.Array, ...], ...]]] = []
            for l_ab_max, work_dt, p_pos_c, p_exp_c, e_ab_c, kk_c in raw_regions:
                b_size = direct_b_map[l_ab_max]
                n_tot = len(p_pos_c)
                n_chunks = (n_tot + b_size - 1) // b_size
                pad = n_chunks * b_size - n_tot
                if pad > 0:
                    p_pos_c = np.pad(p_pos_c, ((0, pad), (0, 0)), constant_values=0.0)
                    p_exp_c = np.pad(p_exp_c, (0, pad), constant_values=1.0)
                    e_ab_c = np.pad(e_ab_c, ((0, pad), (0, 0), (0, 0)), constant_values=0.0)
                    kk_c = np.pad(kk_c, ((0, pad), (0, 0)), constant_values=-1)
                q_b = e_ab_c.shape[1]
                m_b = e_ab_c.shape[2]
                p_pos_r = p_pos_c.reshape(n_chunks, b_size, 3)
                p_exp_r = p_exp_c.reshape(n_chunks, b_size)
                e_ab_r = e_ab_c.reshape(n_chunks, b_size, q_b, m_b)
                kk_r = kk_c.reshape(n_chunks, b_size, q_b)

                if keep_on_gpu:
                    super_chunks: tuple[tuple[np.ndarray | jax.Array, ...], ...] = (
                        (
                            jnp.asarray(p_pos_r, dtype=work_dt),
                            jnp.asarray(p_exp_r, dtype=work_dt),
                            jnp.asarray(e_ab_r, dtype=work_dt),
                            jnp.asarray(kk_r, dtype=jnp.int32),
                        ),
                    )
                else:
                    bytes_per_chunk = max(1, (p_pos_r[0].nbytes + p_exp_r[0].nbytes + e_ab_r[0].nbytes + kk_r[0].nbytes))
                    s_step = max(1, min(n_chunks, (64 * 1024 * 1024) // bytes_per_chunk))
                    sc_list = []
                    for s0 in range(0, n_chunks, s_step):
                        s1 = min(n_chunks, s0 + s_step)
                        sc_list.append((
                            np.ascontiguousarray(p_pos_r[s0:s1]),
                            np.ascontiguousarray(p_exp_r[s0:s1]),
                            np.ascontiguousarray(e_ab_r[s0:s1]),
                            np.ascontiguousarray(kk_r[s0:s1], dtype=np.int32),
                        ))
                    super_chunks = tuple(sc_list)
                packed_buckets.append((l_ab_max, work_dt, keep_on_gpu, super_chunks))

            return DirectCoulomb3cData(
                normalize=normalize,
                has_s=has_s, has_p=has_p, has_d=has_d,
                sp_s=sp_s, sp_p=sp_p, sp_d=sp_d,
                n_sh_s=n_sh_s, n_sh_p=n_sh_p, n_sh_d=n_sh_d,
                rc_s=rc_s, g_s=g_s, cc_s=cc_s, psh_s=psh_s,
                rc_p=rc_p, g_p=g_p, cc_p=cc_p, psh_p=psh_p,
                rc_d=rc_d, g_d=g_d, cc_d=cc_d, psh_d=psh_d,
                buckets=tuple(packed_buckets),
            )

        def _pack_cuda_direct_data(
            tight_parts: list[tuple[np.ndarray, ...]],
            loose_parts: list[tuple[np.ndarray, ...]],
        ) -> DirectCoulomb3cData:
            def _cat_pairs(parts: list[tuple[np.ndarray, ...]]) -> _CudaPair10 | None:
                if not parts:
                    return None
                arrs = [
                    jnp.asarray(np.concatenate([p[i] for p in parts], axis=0), dtype=jnp.int32 if i < 7 else jnp.float64)
                    for i in range(10)
                ]
                return (
                    arrs[0], arrs[1], arrs[2], arrs[3], arrs[4],
                    arrs[5], arrs[6], arrs[7], arrs[8], arrs[9],
                )

            f_aux_at_c, f_aux_lc, f_aux_fc0, f_aux_gam, f_aux_ccg = [], [], [], [], []
            for l_c in range(aux_basis.max_l + 1):
                gc = aux_grps[l_c]
                if gc["num_shells"] == 0:
                    continue
                psh = gc["prim_local_sh"]
                gam_np = gc["prim_exp"].astype(np.float64)
                cc_np = gc["prim_coef"].astype(np.float64)
                f_aux_at_c.append(gc["shell_atom"][psh].astype(np.int32))
                f_aux_lc.append(np.full(len(psh), l_c, dtype=np.int32))
                f_aux_fc0.append(gc["shell_func_start"][psh].astype(np.int32))
                f_aux_gam.append(gam_np)
                f_aux_ccg.append(cc_np / gam_np)

            cuda_aux = (
                jnp.asarray(np.concatenate(f_aux_at_c, axis=0), dtype=jnp.int32),
                jnp.asarray(np.concatenate(f_aux_lc, axis=0), dtype=jnp.int32),
                jnp.asarray(np.concatenate(f_aux_fc0, axis=0), dtype=jnp.int32),
                jnp.asarray(np.concatenate(f_aux_gam, axis=0), dtype=jnp.float64),
                jnp.asarray(np.concatenate(f_aux_ccg, axis=0), dtype=jnp.float64),
            )
            return DirectCoulomb3cData(
                normalize=normalize,
                has_s=has_s, has_p=has_p, has_d=has_d,
                sp_s=sp_s, sp_p=sp_p, sp_d=sp_d,
                n_sh_s=n_sh_s, n_sh_p=n_sh_p, n_sh_d=n_sh_d,
                rc_s=rc_s, g_s=g_s, cc_s=cc_s, psh_s=psh_s,
                rc_p=rc_p, g_p=g_p, cc_p=cc_p, psh_p=psh_p,
                rc_d=rc_d, g_d=g_d, cc_d=cc_d, psh_d=psh_d,
                buckets=(),
                cuda_rqm=jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64),
                cuda_aux=cuda_aux,
                cuda_tight_pairs=_cat_pairs(tight_parts),
                cuda_loose_pairs=_cat_pairs(loose_parts),
            )

        direct_3c: DirectCoulomb3cData | None = None
        if can_cuda_direct and (cuda_tight_direct or cuda_loose_direct):
            if cuda_tight_direct:
                kkind_d_j = jnp.zeros((0,), dtype=jnp.int32)
                cool_d_j = jnp.zeros((md, 0), dtype=jnp.float64)
            else:
                kkind_d_j, cool_d_j = _build_region_gpu("tight", jnp.float64)
            kkind_s_j = jnp.zeros((0,), dtype=jnp.int32)
            cool_s_j = jnp.zeros((md, 0), dtype=jnp.float32)
            direct_3c = _pack_cuda_direct_data(
                cuda_tight_parts if cuda_tight_direct else [],
                cuda_loose_parts if cuda_loose_direct else [],
            )
        elif est_dense_bytes <= GPU_COULOMB_VRAM_BUDGET:
            # Tier 1: Both tight (FP64) and loose (FP32) precomputed in VRAM
            kkind_d_j, cool_d_j = _build_region_gpu("tight", jnp.float64)
            kkind_s_j, cool_s_j = _build_region_gpu("loose", jnp.float32)
        elif est_tight_bytes <= GPU_COULOMB_VRAM_BUDGET:
            # Tier 2: Precomputed tight (FP64) in VRAM + matrix-free direct FP32 loose
            kkind_d_j, cool_d_j = _build_region_gpu("tight", jnp.float64)
            kkind_s_j = jnp.zeros((0,), dtype=jnp.int32)
            cool_s_j = jnp.zeros((md, 0), dtype=jnp.float32)
            direct_3c = _pack_direct_regions((("loose", jnp.float32),))
        else:
            # Tier 3: Full matrix-free direct with FP64-capable tight + FP32 loose
            kkind_d_j = jnp.zeros((0,), dtype=jnp.int32)
            cool_d_j = jnp.zeros((md, 0), dtype=jnp.float64)
            kkind_s_j = jnp.zeros((0,), dtype=jnp.int32)
            cool_s_j = jnp.zeros((md, 0), dtype=jnp.float32)
            direct_3c = _pack_direct_regions((("tight", jnp.float64), ("loose", jnp.float32)))

    if timer is not None:
        timer.pause("Coulomb precalc", sync_after=(cool_d_j, cool_s_j))

    return CoulombFitData(
        m=m,
        md=md,
        g_mat=g_mat_j,
        g_inv=g_inv_j,
        kkind_d=kkind_d_j,
        cool_d=cool_d_j,
        kkind_s=kkind_s_j,
        cool_s=cool_s_j,
        direct=direct_3c if not use_cpu_3c else None,
        use_cholesky_g=use_cholesky_g,
        g_cho_cpu=g_cho_cpu,
    )


@partial(
    jax.jit,
    static_argnames=(
        "l_ab_max", "work_dtype", "normalize",
        "has_s", "has_p", "has_d",
        "sp_s", "sp_p", "sp_d",
        "n_sh_s", "n_sh_p", "n_sh_d",
    ),
)
def _direct_3c_rc_scan_gpu(
    l_ab_max: int,
    work_dtype: jnp.dtype,
    normalize: bool,
    has_s: bool, has_p: bool, has_d: bool,
    sp_s: bool, sp_p: bool, sp_d: bool,
    n_sh_s: int, n_sh_p: int, n_sh_d: int,
    p_packed: jax.Array,
    p_pos_ch: jax.Array,
    p_exp_ch: jax.Array,
    e_ab_ch: jax.Array,
    kk_ch: jax.Array,
    rc_s: jax.Array, g_s: jax.Array, cc_s: jax.Array, psh_s: jax.Array,
    rc_p: jax.Array, g_p: jax.Array, cc_p: jax.Array, psh_p: jax.Array,
    rc_d: jax.Array, g_d: jax.Array, cc_d: jax.Array, psh_d: jax.Array,
) -> jax.Array:
    """Matrix-free mixed-precision forward contraction `rc[k] = sum_{ab} (ab|k) * p_packed[ab]`."""
    tuv_list = _TUV_LIST_BY_L[l_ab_max]
    scales_d = _comp_axial_scales(2, normalize)
    md_s = n_sh_s if has_s else 0
    md_p = 3 * n_sh_p if has_p else 0
    md_d = 6 * n_sh_d if has_d else 0
    rc_init = jnp.zeros((md_s + md_p + md_d,), dtype=jnp.float64)
    p_w = p_packed.astype(work_dtype)
    pi5_w = jnp.asarray(PI5, dtype=work_dtype)
    rc_sw, g_sw, cc_sw = rc_s.astype(work_dtype), g_s.astype(work_dtype), cc_s.astype(work_dtype)
    rc_pw, g_pw, cc_pw = rc_p.astype(work_dtype), g_p.astype(work_dtype), cc_p.astype(work_dtype)
    rc_dw, g_dw, cc_dw = rc_d.astype(work_dtype), g_d.astype(work_dtype), cc_d.astype(work_dtype)

    def _finish_vec(raw_v: jax.Array, sp_c: bool, n_sh_c: int, psh_c: jax.Array, deg_c: int) -> jax.Array:
        raw_64 = raw_v.astype(jnp.float64)
        if sp_c:
            return raw_64.reshape(n_sh_c * deg_c)
        sh_buf = jnp.zeros((n_sh_c, deg_c), dtype=jnp.float64)
        sh_buf = sh_buf.at[psh_c, :].add(raw_64)
        return sh_buf.reshape(n_sh_c * deg_c)

    def body_fn(rc_acc: jax.Array, xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
        p_pos, p_exp, e_ab, kk_ab = xs
        p_pos = p_pos.astype(work_dtype)
        p_exp = p_exp.astype(work_dtype)
        e_ab = e_ab.astype(work_dtype)
        p_vals = jnp.where(kk_ab >= 0, p_w[jnp.maximum(kk_ab, 0)], jnp.asarray(0.0, dtype=work_dtype))
        w_tuv = jnp.einsum("bq,bqm->bm", p_vals, e_ab, precision=jax.lax.Precision.HIGHEST)
        w_sc = (pi5_w / p_exp)[:, None] * w_tuv
        parts: list[jax.Array] = []

        if has_s:
            p_plus_g = p_exp[:, None] + g_sw[None, :]
            eta = (p_exp[:, None] * g_sw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max, eta, p_pos[:, None, 0] - rc_sw[None, :, 0],
                p_pos[:, None, 1] - rc_sw[None, :, 1], p_pos[:, None, 2] - rc_sw[None, :, 2],
            )
            inv_sq = jnp.asarray(1.0, dtype=work_dtype) / jnp.sqrt(p_plus_g)
            acc_bk = jnp.zeros_like(inv_sq)
            for idx_tuv, tuv in enumerate(tuv_list):
                acc_bk = acc_bk + w_sc[:, idx_tuv : idx_tuv + 1] * r_tab[tuv]
            acc_s = jnp.sum(acc_bk * inv_sq, axis=0)
            raw_s = (acc_s * (cc_sw / g_sw))[:, None]
            parts.append(_finish_vec(raw_s, sp_s, n_sh_s, psh_s, 1))

        if has_p:
            p_plus_g = p_exp[:, None] + g_pw[None, :]
            eta = (p_exp[:, None] * g_pw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max + 1, eta, p_pos[:, None, 0] - rc_pw[None, :, 0],
                p_pos[:, None, 1] - rc_pw[None, :, 1], p_pos[:, None, 2] - rc_pw[None, :, 2],
            )
            inv_sq = jnp.asarray(1.0, dtype=work_dtype) / jnp.sqrt(p_plus_g)
            acc_px_bk = jnp.zeros_like(inv_sq)
            acc_py_bk = jnp.zeros_like(inv_sq)
            acc_pz_bk = jnp.zeros_like(inv_sq)
            for idx_tuv, (t, u, v) in enumerate(tuv_list):
                wi = w_sc[:, idx_tuv : idx_tuv + 1]
                acc_px_bk = acc_px_bk + wi * r_tab[(t + 1, u, v)]
                acc_py_bk = acc_py_bk + wi * r_tab[(t, u + 1, v)]
                acc_pz_bk = acc_pz_bk + wi * r_tab[(t, u, v + 1)]
            acc_px = jnp.sum(acc_px_bk * inv_sq, axis=0)
            acc_py = jnp.sum(acc_py_bk * inv_sq, axis=0)
            acc_pz = jnp.sum(acc_pz_bk * inv_sq, axis=0)
            c_p = -(jnp.asarray(0.5, dtype=work_dtype) * cc_pw / (g_pw * g_pw))
            raw_p = jnp.stack([acc_px * c_p, acc_py * c_p, acc_pz * c_p], axis=-1)
            parts.append(_finish_vec(raw_p, sp_p, n_sh_p, psh_p, 3))

        if has_d:
            p_plus_g = p_exp[:, None] + g_dw[None, :]
            eta = (p_exp[:, None] * g_dw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max + 2, eta, p_pos[:, None, 0] - rc_dw[None, :, 0],
                p_pos[:, None, 1] - rc_dw[None, :, 1], p_pos[:, None, 2] - rc_dw[None, :, 2],
            )
            inv_sq = jnp.asarray(1.0, dtype=work_dtype) / jnp.sqrt(p_plus_g)
            acc_0_bk = jnp.zeros_like(inv_sq)
            acc_2_bk = [jnp.zeros_like(inv_sq) for _ in range(6)]
            for idx_tuv, (t, u, v) in enumerate(tuv_list):
                wi = w_sc[:, idx_tuv : idx_tuv + 1]
                acc_0_bk = acc_0_bk + wi * r_tab[(t, u, v)]
                acc_2_bk[0] = acc_2_bk[0] + wi * r_tab[(t + 2, u, v)]
                acc_2_bk[1] = acc_2_bk[1] + wi * r_tab[(t, u + 2, v)]
                acc_2_bk[2] = acc_2_bk[2] + wi * r_tab[(t, u, v + 2)]
                acc_2_bk[3] = acc_2_bk[3] + wi * r_tab[(t + 1, u + 1, v)]
                acc_2_bk[4] = acc_2_bk[4] + wi * r_tab[(t + 1, u, v + 1)]
                acc_2_bk[5] = acc_2_bk[5] + wi * r_tab[(t, u + 1, v + 1)]
            acc_0 = jnp.sum(acc_0_bk * inv_sq, axis=0)
            acc_2 = [jnp.sum(abk * inv_sq, axis=0) for abk in acc_2_bk]
            c_d0 = jnp.asarray(0.5, dtype=work_dtype) * cc_dw / (g_dw * g_dw)
            c_d2 = jnp.asarray(0.25, dtype=work_dtype) * cc_dw / (g_dw * g_dw * g_dw)
            cols = []
            for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[2]):
                sc = jnp.asarray(scales_d[idx_c], dtype=work_dtype)
                if kx == 2 or ky == 2 or kz == 2:
                    c_idx = 0 if kx == 2 else (1 if ky == 2 else 2)
                    cols.append(sc * (c_d0 * acc_0 + c_d2 * acc_2[c_idx]))
                else:
                    c_idx = 3 if (kx == 1 and ky == 1) else (4 if (kx == 1 and kz == 1) else 5)
                    cols.append(sc * (c_d2 * acc_2[c_idx]))
            raw_d = jnp.stack(cols, axis=-1)
            parts.append(_finish_vec(raw_d, sp_d, n_sh_d, psh_d, 6))

        rc_step = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
        return rc_acc + rc_step, None

    rc_out, _ = jax.lax.scan(body_fn, rc_init, (p_pos_ch, p_exp_ch, e_ab_ch, kk_ch))
    return rc_out


@partial(
    jax.jit,
    static_argnames=(
        "l_ab_max", "work_dtype", "normalize",
        "has_s", "has_p", "has_d",
        "sp_s", "sp_p", "sp_d",
        "n_sh_s", "n_sh_p", "n_sh_d",
    ),
    donate_argnames=("f_acc",),
)
def direct_3c_fock_scan_gpu(
    l_ab_max: int,
    work_dtype: jnp.dtype,
    normalize: bool,
    has_s: bool, has_p: bool, has_d: bool,
    sp_s: bool, sp_p: bool, sp_d: bool,
    n_sh_s: int, n_sh_p: int, n_sh_d: int,
    f_acc: jax.Array,
    af: jax.Array,
    p_pos_ch: jax.Array,
    p_exp_ch: jax.Array,
    e_ab_ch: jax.Array,
    kk_ch: jax.Array,
    rc_s: jax.Array, g_s: jax.Array, cc_s: jax.Array, psh_s: jax.Array,
    rc_p: jax.Array, g_p: jax.Array, cc_p: jax.Array, psh_p: jax.Array,
    rc_d: jax.Array, g_d: jax.Array, cc_d: jax.Array, psh_d: jax.Array,
) -> jax.Array:
    """Matrix-free mixed-precision backward contraction `f_acc[ab] += sum_k (ab|k) * af[k]`."""
    tuv_list = _TUV_LIST_BY_L[l_ab_max]
    n_tuv = len(tuv_list)
    scales_d = _comp_axial_scales(2, normalize)
    n_packed = f_acc.shape[0] - 1
    pi5_w = jnp.asarray(PI5, dtype=work_dtype)
    rc_sw, g_sw = rc_s.astype(work_dtype), g_s.astype(work_dtype)
    rc_pw, g_pw = rc_p.astype(work_dtype), g_p.astype(work_dtype)
    rc_dw, g_dw = rc_d.astype(work_dtype), g_d.astype(work_dtype)

    off = 0
    if has_s:
        af_s_sh = af[off : off + n_sh_s]
        off += n_sh_s
        af_s_pr = ((af_s_sh if sp_s else af_s_sh[psh_s]) * (cc_s / g_s)).astype(work_dtype)
    if has_p:
        af_p_sh = af[off : off + 3 * n_sh_p].reshape(n_sh_p, 3)
        off += 3 * n_sh_p
        af_p_pr = ((af_p_sh if sp_p else af_p_sh[psh_p, :]) * (-(0.5 * cc_p / (g_p * g_p)))[:, None]).astype(work_dtype)
    if has_d:
        af_d_sh = af[off : off + 6 * n_sh_d].reshape(n_sh_d, 6)
        af_d_pr = (af_d_sh if sp_d else af_d_sh[psh_d, :]) * jnp.asarray(scales_d, dtype=jnp.float64)[None, :]
        c_d0 = 0.5 * cc_d / (g_d * g_d)
        c_d2 = 0.25 * cc_d / (g_d * g_d * g_d)
        diag_idx = [i for i, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[2]) if kx == 2 or ky == 2 or kz == 2]
        af_d0 = ((af_d_pr[:, diag_idx[0]] + af_d_pr[:, diag_idx[1]] + af_d_pr[:, diag_idx[2]]) * c_d0).astype(work_dtype)
        idx_map = {}
        for i, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[2]):
            if kx == 2:
                idx_map[0] = i
            elif ky == 2:
                idx_map[1] = i
            elif kz == 2:
                idx_map[2] = i
            elif kx == 1 and ky == 1:
                idx_map[3] = i
            elif kx == 1 and kz == 1:
                idx_map[4] = i
            else:
                idx_map[5] = i
        af_d2 = [(af_d_pr[:, idx_map[k]] * c_d2).astype(work_dtype) for k in range(6)]

    def body_fn(f_buf: jax.Array, xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
        p_pos, p_exp, e_ab, kk_ab = xs
        p_pos = p_pos.astype(work_dtype)
        p_exp = p_exp.astype(work_dtype)
        e_ab = e_ab.astype(work_dtype)
        b_len = p_pos.shape[0]
        v_list = [jnp.zeros((b_len,), dtype=work_dtype) for _ in range(n_tuv)]

        if has_s:
            p_plus_g = p_exp[:, None] + g_sw[None, :]
            eta = (p_exp[:, None] * g_sw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max, eta, p_pos[:, None, 0] - rc_sw[None, :, 0],
                p_pos[:, None, 1] - rc_sw[None, :, 1], p_pos[:, None, 2] - rc_sw[None, :, 2],
            )
            w_s = (jnp.asarray(1.0, dtype=work_dtype) / jnp.sqrt(p_plus_g)) * af_s_pr[None, :]
            for idx_tuv, tuv in enumerate(tuv_list):
                v_list[idx_tuv] = v_list[idx_tuv] + jnp.sum(r_tab[tuv] * w_s, axis=1)

        if has_p:
            p_plus_g = p_exp[:, None] + g_pw[None, :]
            eta = (p_exp[:, None] * g_pw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max + 1, eta, p_pos[:, None, 0] - rc_pw[None, :, 0],
                p_pos[:, None, 1] - rc_pw[None, :, 1], p_pos[:, None, 2] - rc_pw[None, :, 2],
            )
            inv_sq = jnp.asarray(1.0, dtype=work_dtype) / jnp.sqrt(p_plus_g)
            wx, wy, wz = inv_sq * af_p_pr[None, :, 0], inv_sq * af_p_pr[None, :, 1], inv_sq * af_p_pr[None, :, 2]
            for idx_tuv, (t, u, v) in enumerate(tuv_list):
                v_list[idx_tuv] = v_list[idx_tuv] + jnp.sum(
                    r_tab[(t + 1, u, v)] * wx
                    + r_tab[(t, u + 1, v)] * wy
                    + r_tab[(t, u, v + 1)] * wz,
                    axis=1,
                )

        if has_d:
            p_plus_g = p_exp[:, None] + g_dw[None, :]
            eta = (p_exp[:, None] * g_dw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max + 2, eta, p_pos[:, None, 0] - rc_dw[None, :, 0],
                p_pos[:, None, 1] - rc_dw[None, :, 1], p_pos[:, None, 2] - rc_dw[None, :, 2],
            )
            inv_sq = jnp.asarray(1.0, dtype=work_dtype) / jnp.sqrt(p_plus_g)
            w0 = inv_sq * af_d0[None, :]
            w2 = [inv_sq * af_d2[k][None, :] for k in range(6)]
            for idx_tuv, (t, u, v) in enumerate(tuv_list):
                v_list[idx_tuv] = v_list[idx_tuv] + jnp.sum(
                    r_tab[(t, u, v)] * w0
                    + r_tab[(t + 2, u, v)] * w2[0]
                    + r_tab[(t, u + 2, v)] * w2[1]
                    + r_tab[(t, u, v + 2)] * w2[2]
                    + r_tab[(t + 1, u + 1, v)] * w2[3]
                    + r_tab[(t + 1, u, v + 1)] * w2[4]
                    + r_tab[(t, u + 1, v + 1)] * w2[5],
                    axis=1,
                )

        v_tuv = jnp.stack(v_list, axis=1) * (pi5_w / p_exp)[:, None]
        j_bq = jnp.einsum("bqm,bm->bq", e_ab, v_tuv, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
        dst = jnp.where(kk_ab >= 0, kk_ab, n_packed)
        val = jnp.where(kk_ab >= 0, j_bq, 0.0)
        f_buf = f_buf.at[dst].add(val)
        return f_buf, None

    f_out, _ = jax.lax.scan(body_fn, f_acc, (p_pos_ch, p_exp_ch, e_ab_ch, kk_ch))
    return f_out


@jax.jit
def _compute_coulomb_rc_precomputed(coulomb: CoulombFitData, p_packed: jax.Array) -> jax.Array:
    """JIT-fused auxiliary Coulomb projection `rc[k] = sum_{ab} (ab|k) P_{ab}`."""
    if coulomb.is_dense_ordered:
        return jnp.dot(coulomb.cool_d, p_packed)
    rc = jnp.zeros((coulomb.md,), dtype=jnp.float64)
    if coulomb.kkind_d.shape[0] > 0:
        rc = rc + jnp.dot(coulomb.cool_d, p_packed[coulomb.kkind_d])
    if coulomb.kkind_s.shape[0] > 0:
        rc = rc + jnp.dot(
            coulomb.cool_s, p_packed[coulomb.kkind_s].astype(jnp.float32), precision=jax.lax.Precision.HIGHEST
        ).astype(jnp.float64)
    return rc


def compute_coulomb_rc(
    coulomb: CoulombFitData,
    p_packed: jax.Array,
    *,
    force_f64_tight: bool = True,
) -> jax.Array:
    """Compute auxiliary Coulomb projection `rc[k] = sum_{ab} (ab|k) P_{ab}` (precomputed, hybrid, or direct)."""
    rc = _compute_coulomb_rc_precomputed(coulomb, p_packed)
    if coulomb.direct is None:
        return rc

    d = coulomb.direct
    if d.cuda_aux is not None:
        assert d.cuda_rqm is not None
        if d.cuda_tight_pairs is not None:
            rc = rc + cuda_ffi.direct_3c_rc_cuda(
                d.cuda_rqm, p_packed, *d.cuda_tight_pairs, *d.cuda_aux,
                m_funcs=coulomb.m, md=coulomb.md, normalize=d.normalize, use_f64=force_f64_tight,
            )
        if d.cuda_loose_pairs is not None:
            rc = rc + cuda_ffi.direct_3c_rc_cuda(
                d.cuda_rqm, p_packed, *d.cuda_loose_pairs, *d.cuda_aux,
                m_funcs=coulomb.m, md=coulomb.md, normalize=d.normalize, use_f64=False,
            )
        return rc

    for l_ab_max, target_dt, on_gpu, super_chunks in d.buckets:
        eff_dt = target_dt if force_f64_tight else jnp.float32
        for p_pos_sc, p_exp_sc, e_ab_sc, kk_sc in super_chunks:
            if not on_gpu:
                p_pos_sc = jnp.asarray(p_pos_sc, dtype=eff_dt)
                p_exp_sc = jnp.asarray(p_exp_sc, dtype=eff_dt)
                e_ab_sc = jnp.asarray(e_ab_sc, dtype=eff_dt)
                kk_sc = jnp.asarray(kk_sc, dtype=jnp.int32)
            rc = rc + _direct_3c_rc_scan_gpu(
                l_ab_max, eff_dt, d.normalize,
                d.has_s, d.has_p, d.has_d, d.sp_s, d.sp_p, d.sp_d, d.n_sh_s, d.n_sh_p, d.n_sh_d,
                p_packed, p_pos_sc, p_exp_sc, e_ab_sc, kk_sc,
                d.rc_s, d.g_s, d.cc_s, d.psh_s,
                d.rc_p, d.g_p, d.cc_p, d.psh_p,
                d.rc_d, d.g_d, d.cc_d, d.psh_d,
            )
    return rc


def solve_g_metric(coulomb: CoulombFitData, rhs: jax.Array) -> jax.Array:
    """Solve `G @ af = rhs` via Cholesky triangular solve (large `Md`) or precomputed `G^-1 @ rhs`."""
    if coulomb.g_cho_cpu is not None:
        return jnp.asarray(
            cho_solve(coulomb.g_cho_cpu, np.asarray(rhs, dtype=np.float64), check_finite=False),
            dtype=jnp.float64,
        )
    if coulomb.use_cholesky_g:
        return jax.scipy.linalg.cho_solve((coulomb.g_mat, True), rhs)
    return jnp.matmul(coulomb.g_inv, rhs)


@partial(jax.jit, static_argnames=("energy_only",))
def _solve_coulomb_ri_j_precomputed(
    coulomb: CoulombFitData,
    p_packed: jax.Array,
    h_packed: jax.Array,
    energy_only: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Dunlap variational Coulomb fit using precomputed transposed `(Md, N)` GPU tensors."""
    dense_full = coulomb.is_dense_ordered
    if dense_full:
        rc = jnp.dot(coulomb.cool_d, p_packed)
    else:
        rc = jnp.zeros((coulomb.md,), dtype=jnp.float64)
        if coulomb.kkind_d.shape[0] > 0:
            p_d = p_packed[coulomb.kkind_d]
            rc = rc + jnp.dot(coulomb.cool_d, p_d)
        if coulomb.kkind_s.shape[0] > 0:
            p_s = p_packed[coulomb.kkind_s].astype(jnp.float32)
            rc = rc + jnp.dot(coulomb.cool_s, p_s, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)

    af = solve_g_metric(coulomb, rc)
    if coulomb.use_cholesky_g:
        e2 = 0.5 * jnp.dot(af, rc)
    else:
        ea = jnp.dot(af, rc)
        eb = jnp.dot(af, jnp.dot(coulomb.g_mat, af))
        e2 = ea - 0.5 * eb

    if energy_only:
        return e2, h_packed

    if dense_full:
        return e2, h_packed + jnp.dot(af, coulomb.cool_d)

    f_hj = h_packed
    if coulomb.kkind_d.shape[0] > 0:
        j_d = jnp.dot(af, coulomb.cool_d)
        f_hj = f_hj.at[coulomb.kkind_d].add(j_d)
    if coulomb.kkind_s.shape[0] > 0:
        j_s = jnp.dot(af.astype(jnp.float32), coulomb.cool_s, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
        f_hj = f_hj.at[coulomb.kkind_s].add(j_s)

    return e2, f_hj


def solve_coulomb_ri_j(
    coulomb: CoulombFitData,
    p_packed: jax.Array,
    h_packed: jax.Array,
    energy_only: bool = False,
    *,
    force_f64_tight: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate Dunlap variational RI-J Coulomb energy and packed ``H + J`` matrix.

    Args:
        coulomb: Precomputed or matrix-free direct-3c :class:`CoulombFitData`.
        p_packed: Packed lower-triangle total density ``(MM,)`` (``float64``;
            off-diagonals MUST carry the 2x symmetry factor from ``pack_lower_density``).
        h_packed: Packed lower-triangle 1e core Hamiltonian ``(MM,)`` in Hartree.
        energy_only: If ``True``, skip ``J`` Fock contraction and return ``h_packed``.
        force_f64_tight: In direct-3c mode, evaluate tight AO pairs in FP64
            (required for tight SCF polish / final energy; ``False`` uses FP32).

    Returns:
        Tuple ``(e_coulomb, f_hj_packed)`` in Hartree (``float64`` JAX arrays).
    """
    if coulomb.direct is None:
        return _solve_coulomb_ri_j_precomputed(coulomb, p_packed, h_packed, energy_only=energy_only)

    rc = compute_coulomb_rc(coulomb, p_packed, force_f64_tight=force_f64_tight)
    af = solve_g_metric(coulomb, rc)
    if coulomb.use_cholesky_g:
        e2 = 0.5 * jnp.dot(af, rc)
    else:
        ea = jnp.dot(af, rc)
        eb = jnp.dot(af, jnp.dot(coulomb.g_mat, af))
        e2 = ea - 0.5 * eb
    if energy_only:
        return e2, h_packed

    f_hj = h_packed
    if coulomb.kkind_d.shape[0] > 0:
        f_hj = f_hj.at[coulomb.kkind_d].add(jnp.dot(af, coulomb.cool_d))
    if coulomb.kkind_s.shape[0] > 0:
        f_hj = f_hj.at[coulomb.kkind_s].add(
            jnp.dot(af.astype(jnp.float32), coulomb.cool_s, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
        )

    d = coulomb.direct
    if d.cuda_aux is not None:
        assert d.cuda_rqm is not None
        mm = (coulomb.m * (coulomb.m + 1)) // 2
        if d.cuda_tight_pairs is not None:
            f_hj = f_hj + cuda_ffi.direct_3c_fock_cuda(
                d.cuda_rqm, af, *d.cuda_tight_pairs, *d.cuda_aux,
                m_funcs=coulomb.m, mm=mm, normalize=d.normalize, use_f64=force_f64_tight,
            )
        if d.cuda_loose_pairs is not None:
            f_hj = f_hj + cuda_ffi.direct_3c_fock_cuda(
                d.cuda_rqm, af, *d.cuda_loose_pairs, *d.cuda_aux,
                m_funcs=coulomb.m, mm=mm, normalize=d.normalize, use_f64=False,
            )
        return e2, f_hj

    f_acc = jnp.concatenate([f_hj, jnp.zeros((1,), dtype=jnp.float64)], axis=0)
    for l_ab_max, target_dt, on_gpu, super_chunks in d.buckets:
        eff_dt = target_dt if force_f64_tight else jnp.float32
        for p_pos_sc, p_exp_sc, e_ab_sc, kk_sc in super_chunks:
            if not on_gpu:
                p_pos_sc = jnp.asarray(p_pos_sc, dtype=eff_dt)
                p_exp_sc = jnp.asarray(p_exp_sc, dtype=eff_dt)
                e_ab_sc = jnp.asarray(e_ab_sc, dtype=eff_dt)
                kk_sc = jnp.asarray(kk_sc, dtype=jnp.int32)
            f_acc = direct_3c_fock_scan_gpu(
                l_ab_max, eff_dt, d.normalize,
                d.has_s, d.has_p, d.has_d, d.sp_s, d.sp_p, d.sp_d, d.n_sh_s, d.n_sh_p, d.n_sh_d,
                f_acc, af, p_pos_sc, p_exp_sc, e_ab_sc, kk_sc,
                d.rc_s, d.g_s, d.cc_s, d.psh_s,
                d.rc_p, d.g_p, d.cc_p, d.psh_p,
                d.rc_d, d.g_d, d.cc_d, d.psh_d,
            )
    return e2, f_acc[:-1]


def solve_coulomb_ri_j_incremental(
    coulomb: CoulombFitData,
    p_packed: jax.Array,
    h_packed: jax.Array,
    *,
    force_f64_tight: bool = True,
    inc_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None]:
    """Evaluate direct-3c RI-J incrementally via ``ΔP`` / ``Δaf`` with full fallback.

    Args:
        coulomb: Direct-3c :class:`CoulombFitData` (falls back to full
            :func:`solve_coulomb_ri_j` if precomputed tensors are resident).
        p_packed: Current packed lower-triangle total density ``(MM,)`` (off-diag 2x).
        h_packed: Packed lower-triangle 1e Hamiltonian ``(MM,)`` in Hartree.
        force_f64_tight: Use FP64 on tight direct-3c AO pairs.
        inc_state: Previous ``(p_prev, rc_prev, af_prev, j_prev)`` cache tuple,
            or ``None`` to seed a fresh reference build.

    Returns:
        Tuple ``(e_coulomb, f_hj_packed, new_inc_state)`` in Hartree.
    """
    if (coulomb.direct is None) or (coulomb.direct.cuda_aux is None):
        e2, f_hj = solve_coulomb_ri_j(
            coulomb, p_packed, h_packed, energy_only=False, force_f64_tight=force_f64_tight
        )
        return e2, f_hj, None

    d = coulomb.direct
    assert d.cuda_rqm is not None and d.cuda_aux is not None
    cuda_aux = d.cuda_aux
    mm = (coulomb.m * (coulomb.m + 1)) // 2
    if inc_state is None:
        rc = compute_coulomb_rc(coulomb, p_packed, force_f64_tight=force_f64_tight)
        af = solve_g_metric(coulomb, rc)
        j_pk = jnp.zeros_like(h_packed)
        if coulomb.kkind_d.shape[0] > 0:
            j_pk = j_pk.at[coulomb.kkind_d].add(jnp.dot(af, coulomb.cool_d))
        if coulomb.kkind_s.shape[0] > 0:
            j_pk = j_pk.at[coulomb.kkind_s].add(
                jnp.dot(af.astype(jnp.float32), coulomb.cool_s, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
            )
        if d.cuda_tight_pairs is not None:
            j_pk = j_pk + cuda_ffi.direct_3c_fock_cuda(
                d.cuda_rqm, af, *d.cuda_tight_pairs, *cuda_aux,
                m_funcs=coulomb.m, mm=mm, normalize=d.normalize, use_f64=force_f64_tight,
            )
        if d.cuda_loose_pairs is not None:
            j_pk = j_pk + cuda_ffi.direct_3c_fock_cuda(
                d.cuda_rqm, af, *d.cuda_loose_pairs, *cuda_aux,
                m_funcs=coulomb.m, mm=mm, normalize=d.normalize, use_f64=False,
            )
    else:
        p_prev, rc_prev, af_prev, j_prev = inc_state
        dp = p_packed - p_prev
        drc = compute_coulomb_rc(coulomb, dp, force_f64_tight=force_f64_tight)
        rc = rc_prev + drc
        af = solve_g_metric(coulomb, rc)
        daf = af - af_prev
        j_pk = j_prev
        if coulomb.kkind_d.shape[0] > 0:
            j_pk = j_pk.at[coulomb.kkind_d].add(jnp.dot(daf, coulomb.cool_d))
        if coulomb.kkind_s.shape[0] > 0:
            j_pk = j_pk.at[coulomb.kkind_s].add(
                jnp.dot(daf.astype(jnp.float32), coulomb.cool_s, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
            )
        if d.cuda_tight_pairs is not None:
            j_pk = j_pk + cuda_ffi.direct_3c_fock_cuda(
                d.cuda_rqm, daf, *d.cuda_tight_pairs, *cuda_aux,
                m_funcs=coulomb.m, mm=mm, normalize=d.normalize, use_f64=force_f64_tight,
            )
        if d.cuda_loose_pairs is not None:
            j_pk = j_pk + cuda_ffi.direct_3c_fock_cuda(
                d.cuda_rqm, daf, *d.cuda_loose_pairs, *cuda_aux,
                m_funcs=coulomb.m, mm=mm, normalize=d.normalize, use_f64=False,
            )

    if coulomb.use_cholesky_g:
        e2 = 0.5 * jnp.dot(af, rc)
    else:
        ea = jnp.dot(af, rc)
        eb = jnp.dot(af, jnp.dot(coulomb.g_mat, af))
        e2 = ea - 0.5 * eb
    return e2, h_packed + j_pk, (p_packed, rc, af, j_pk)
