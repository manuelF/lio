"""Native CUDA O(N) Seminumerical Exchange (COSX / sn-K) with Neese Overlap Fitting & Exact Forces.

Computes exact Hartree-Fock / range-separated exchange `K[D]` and its analytical nuclear
gradient `dE_x/dR` in O(N) memory and near-linear time for large molecules:
  1. Compact pruned atomic quadrature grid (`GridX`, ~550 pts/atom) with exact per-point
     Top-48 GPU Becke weights and 3D Morton Z-order spatial clustering.
  2. Native CUDA `LioCosxGMatF32` evaluating `G[s, nu, g] = sum_sig A_{nu,sig}(r_g; omega) * F[s, sig, g]`
     using zero-atomic coalesced CSR 3D McMurchie-Davidson Hermite integrals with per-128-pt-block
     `f_max` and spatial bounding-box `1/r_min` screening (both `1/r` and `erf(omega*r)/r`).
  3. Exact Neese (2009) overlap fitting `K = 0.5 * (S N^{-1} U + U^T N^{-1} S)` where
     `N = Phi^T W Phi` and `U = Phi^T W G`, eliminating >95% of grid quadrature error.
  4. Exact analytical nuclear forces: `LioCosxForcesF64` (`dA/dR` + grid shift) + orbital `dPhi/dR`
     + overlap-fit `dN/dR` + `dS/dR` Pulay (`w_s_cosx`) + exact `jax.grad` Becke weight `dw/dR`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .basis import BasisSetData
from .constants import BOHR, PI
from .cuda_ffi import cuda_ffi_available, eval_cosx_forces_cuda, eval_cosx_gmat_cuda
from .grid import RM2T_ANGSTROM, build_lebedev_grid, _orbit_a6, _orbit_b12, _orbit_c8


COSX_CHUNK_PTS = 4096
COSX_FRC_CHUNK_PTS = 2048
COSX_BECKE_BLK = 256
COSX_BECKE_KNEAR = 48


@dataclass(eq=False)
class CosxData:
    """Reusable GPU state for seminumerical COSX / sn-K exchange & exact analytical forces."""

    m: int
    natom: int
    n_pts: int
    omega: float
    normalize: bool
    rqm_j: jax.Array                          # (natom, 3) float64
    rm_atom_j: jax.Array                      # (natom,) float64
    s_mat_j: jax.Array                        # (m, m) float64
    n_inv_j: jax.Array                        # (m, m) float64
    t_mat_j: jax.Array                        # (m, m) float64 = S @ N^{-1}
    ao_pairs_gpu: tuple[jax.Array, ...]       # 10 CSR arrays (sh_row_ptr..pr_cacb)
    # Basis shell/function metadata on GPU for fast chunked Phi & grad Phi evaluation
    sh_ctr_j: jax.Array                       # (n_sh, 3) float32
    sh_exp_j: jax.Array                       # (n_sh, max_prim) float32
    sh_cof_j: jax.Array                       # (n_sh, max_prim) float32
    fn_sh_j: jax.Array                        # (m,) int32
    fn_ctr_j: jax.Array                       # (m, 3) float32
    fn_px_j: jax.Array                        # (m,) int32
    fn_py_j: jax.Array                        # (m,) int32
    fn_pz_j: jax.Array                        # (m,) int32
    fn_sc_j: jax.Array                        # (m,) float32
    fn_atom_j: jax.Array                      # (m,) int32
    # Fixed-shape padded grid chunks (for zero XLA recompilation!)
    pts_chunks_j: tuple[jax.Array, ...]       # each (COSX_CHUNK_PTS, 3) float64 (edge-padded)
    w_chunks_j: tuple[jax.Array, ...]         # each (COSX_CHUNK_PTS,) float64 (0 on pad)
    w0_chunks_j: tuple[jax.Array, ...]        # each (COSX_CHUNK_PTS,) float64 raw radial*ang weight (0 on pad)
    atom_chunks_j: tuple[jax.Array, ...]      # each (COSX_CHUNK_PTS,) int32 (-1 on pad)


@partial(jax.jit, static_argnames=("need_grad",))
def _eval_ao_phi_chunk_gpu(
    pts_f64: jax.Array,      # (P, 3) float64
    sh_ctr: jax.Array,       # (S, 3) float32
    sh_exp: jax.Array,       # (S, K) float32
    sh_cof: jax.Array,       # (S, K) float32
    fn_sh: jax.Array,        # (M,) int32
    fn_ctr: jax.Array,       # (M, 3) float32
    fn_px: jax.Array,        # (M,) int32
    fn_py: jax.Array,        # (M,) int32
    fn_pz: jax.Array,        # (M,) int32
    fn_sc: jax.Array,        # (M,) float32
    need_grad: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]:
    """Evaluate contracted Cartesian AO basis `phi (P, M)` (and optional `grad_r phi`) in FP32."""
    pts = pts_f64.astype(jnp.float32)
    diff_s = pts[:, None, :] - sh_ctr[None, :, :]
    d2_s = jnp.sum(diff_s * diff_s, axis=-1)  # (P, S)
    expon = d2_s[:, :, None] * sh_exp[None, :, :]
    term = jnp.where(
        expon <= jnp.float32(70.0),
        sh_cof[None, :, :] * jnp.exp(-jnp.minimum(expon, jnp.float32(70.0))),
        jnp.float32(0.0),
    )
    r0_s = jnp.sum(term, axis=-1)  # (P, S)
    r0 = r0_s[:, fn_sh]            # (P, M)

    vx = pts[:, None, 0] - fn_ctr[None, :, 0]
    vy = pts[:, None, 1] - fn_ctr[None, :, 1]
    vz = pts[:, None, 2] - fn_ctr[None, :, 2]

    lx = fn_px[None, :]
    ly = fn_py[None, :]
    lz = fn_pz[None, :]

    px = jnp.where(lx == 0, jnp.float32(1.0), jnp.where(lx == 1, vx, vx * vx))
    py = jnp.where(ly == 0, jnp.float32(1.0), jnp.where(ly == 1, vy, vy * vy))
    pz = jnp.where(lz == 0, jnp.float32(1.0), jnp.where(lz == 1, vz, vz * vz))

    sc = fn_sc[None, :]
    phi = sc * (px * py * pz) * r0
    if not need_grad:
        return phi, None, None, None

    r1_s = jnp.float32(-2.0) * jnp.sum(sh_exp[None, :, :] * term, axis=-1)
    r1 = r1_s[:, fn_sh]
    dpx = jnp.where(lx == 1, jnp.float32(1.0), jnp.where(lx == 2, jnp.float32(2.0) * vx, jnp.float32(0.0)))
    dpy = jnp.where(ly == 1, jnp.float32(1.0), jnp.where(ly == 2, jnp.float32(2.0) * vy, jnp.float32(0.0)))
    dpz = jnp.where(lz == 1, jnp.float32(1.0), jnp.where(lz == 2, jnp.float32(2.0) * vz, jnp.float32(0.0)))

    gx = sc * (py * pz) * (dpx * r0 + px * vx * r1)
    gy = sc * (px * pz) * (dpy * r0 + py * vy * r1)
    gz = sc * (px * py) * (dpz * r0 + pz * vz * r1)
    return phi, gx, gy, gz


@jax.jit
def _accum_overlap_chunk_gpu(
    n_acc: jax.Array,
    phi_c: jax.Array,
    w_c: jax.Array,
) -> jax.Array:
    phi64 = phi_c.astype(jnp.float64)
    pw64 = phi64 * w_c[:, None]
    return n_acc + jnp.matmul(pw64.T, phi64, precision=jax.lax.Precision.HIGHEST)


@jax.jit
def _cosx_prep_f_chunk_gpu(
    phi_c: jax.Array,     # (P, M) float32 (P is a multiple of 128)
    d_stack: jax.Array,   # (n_spins, M, M) float32
) -> tuple[jax.Array, jax.Array]:
    # f_mat: (n_spins, M, P) float32 (AO-major for coalesced sequential reads inside CUDA!)
    # f_max_blk: (P // 128, M) float32 (per-128-pt-block max for tight spatial screening!)
    f_pm = jnp.matmul(phi_c[None, :, :], d_stack, precision=jax.lax.Precision.HIGHEST)  # (S, P, M)
    f_mat = jnp.transpose(f_pm, (0, 2, 1))
    n_blk = phi_c.shape[0] // 128
    f_max_blk = jnp.max(jnp.abs(f_pm).reshape(f_pm.shape[0], n_blk, 128, f_pm.shape[2]), axis=(0, 2))
    return f_mat, f_max_blk


@jax.jit
def _cosx_accum_u_chunk_gpu(
    u_acc: jax.Array,     # (n_spins, M, M) float64
    phi_c: jax.Array,     # (P, M) float32
    w_c: jax.Array,       # (P,) float64
    g_mat: jax.Array,     # (n_spins, M, P) float32
) -> jax.Array:
    pw = (phi_c * w_c.astype(jnp.float32)[:, None]).T  # (M, P) float32
    # u[s, mu, nu] = sum_g (w_g phi_{g, mu}) * G[s, nu, g]
    u_blk = jnp.matmul(pw[None, :, :], jnp.transpose(g_mat, (0, 2, 1)), precision=jax.lax.Precision.HIGHEST)
    return u_acc + u_blk.astype(jnp.float64)


@jax.jit
def _cosx_finish_k_gpu(
    t_mat: jax.Array,     # (M, M) float64
    u_acc: jax.Array,     # (n_spins, M, M) float64
) -> jax.Array:
    k_tilde = jnp.matmul(t_mat[None, :, :], u_acc, precision=jax.lax.Precision.HIGHEST)
    return 0.5 * (k_tilde + jnp.swapaxes(k_tilde, -1, -2))


@partial(jax.jit, static_argnames=("natom", "include_grid_shift"))
def _cosx_orb_force_accum_gpu(
    b_pm: jax.Array,       # (P, M) float64
    gx: jax.Array,         # (P, M) float32
    gy: jax.Array,         # (P, M) float32
    gz: jax.Array,         # (P, M) float32
    fn_atom: jax.Array,    # (M,) int32
    grid_atom: jax.Array,  # (P,) int32 (-1 on pad)
    natom: int,
    include_grid_shift: bool,
) -> jax.Array:
    bx = b_pm * gx.astype(jnp.float64)
    by = b_pm * gy.astype(jnp.float64)
    bz = b_pm * gz.astype(jnp.float64)

    # Atomic basis center derivative: d phi_a / d R_A = -grad_r phi_a
    fa_x = -jnp.sum(bx, axis=0)
    fa_y = -jnp.sum(by, axis=0)
    fa_z = -jnp.sum(bz, axis=0)
    grad = jnp.zeros((natom, 3), dtype=jnp.float64)
    grad = grad.at[fn_atom, 0].add(fa_x)
    grad = grad.at[fn_atom, 1].add(fa_y)
    grad = grad.at[fn_atom, 2].add(fa_z)

    if include_grid_shift:
        # Moving parent atom C shifts r_g = R_C + u_g -> +grad_r phi_a
        valid = grid_atom >= 0
        safe_ga = jnp.where(valid, grid_atom, 0)
        fg_x = jnp.where(valid, jnp.sum(bx, axis=1), 0.0)
        fg_y = jnp.where(valid, jnp.sum(by, axis=1), 0.0)
        fg_z = jnp.where(valid, jnp.sum(bz, axis=1), 0.0)
        grad = grad.at[safe_ga, 0].add(fg_x)
        grad = grad.at[safe_ga, 1].add(fg_y)
        grad = grad.at[safe_ga, 2].add(fg_z)
    return grad


def _becke_topk_chunk_impl(
    pts_c: jax.Array,      # (P, 3) float64
    home_c: jax.Array,     # (P,) int32
    rqm: jax.Array,        # (N, 3) float64
    rm_atom: jax.Array,    # (N,) float64
    k_near: int,
) -> jax.Array:
    """Exact NaN-free differentiable per-point Top-K Becke weight evaluation in FP64."""
    eye_k = jnp.eye(k_near, dtype=bool)

    def poly3(x: jax.Array) -> jax.Array:
        x = 1.5 * x - 0.5 * x * x * x
        x = 1.5 * x - 0.5 * x * x * x
        x = 1.5 * x - 0.5 * x * x * x
        return 0.5 * (1.0 - x)

    diff_pa = pts_c[:, None, :] - rqm[None, :, :]  # (P, N, 3)
    d2_pa = jnp.sum(diff_pa * diff_pa, axis=-1)    # (P, N)
    # Find K closest atoms to each point (piecewise-constant indices, smooth boundary!)
    _, nbr_idx = jax.lax.top_k(-jax.lax.stop_gradient(d2_pa), k_near)  # (P, K)

    pos_pk = rqm[nbr_idx]                          # (P, K, 3)
    rm_pk = rm_atom[nbr_idx]                       # (P, K)
    diff_pk = pts_c[:, None, :] - pos_pk           # (P, K, 3)
    d2_pk = jnp.sum(diff_pk * diff_pk, axis=-1)    # (P, K)
    d_pk = jnp.sqrt(jnp.maximum(d2_pk, 1.0e-24))

    diff_kk = pos_pk[:, :, None, :] - pos_pk[:, None, :, :]  # (P, K, K, 3)
    d2_kk = jnp.sum(diff_kk * diff_kk, axis=-1)              # (P, K, K)
    # Double-where guards diagonal (i==j) against 0/0 NaN in reverse-mode AD!
    safe_d2_kk = jnp.where(eye_k[None, :, :] | (d2_kk <= 1.0e-24), 1.0, d2_kk)
    safe_kk = jnp.sqrt(safe_d2_kk)

    chi = rm_pk[:, :, None] / rm_pk[:, None, :]
    u_ij = (chi - 1.0) / (chi + 1.0)
    a_ij = u_ij / (u_ij * u_ij - 1.0)
    mu = (d_pk[:, :, None] - d_pk[:, None, :]) / safe_kk
    nu = mu + a_ij * (1.0 - mu * mu)
    s_ij = jnp.where(eye_k[None, :, :], 1.0, poly3(nu))
    p_cells = jnp.prod(s_ij, axis=-1)              # (P, K)
    p_tot = jnp.sum(p_cells, axis=-1)              # (P,)
    match = home_c[:, None] == nbr_idx
    p_own = jnp.sum(jnp.where(match, p_cells, 0.0), axis=-1)
    safe_ptot = jnp.where(p_tot > 1.0e-300, p_tot, 1.0)
    return jnp.where(p_tot > 1.0e-300, p_own / safe_ptot, 0.0)


@partial(jax.jit, static_argnames=("k_near",))
def _compute_becke_weights_topk_gpu(
    pts_b: jax.Array,      # (B, P, 3) float64
    home_b: jax.Array,     # (B, P) int32
    rqm: jax.Array,        # (N, 3) float64
    rm_atom: jax.Array,    # (N,) float64
    k_near: int,
) -> jax.Array:
    """Compute exact per-point Top-K Becke weights in [0, 1] with O(N) memory."""
    def _body(carry, xs):
        pts_c, home_c = xs
        return carry, _becke_topk_chunk_impl(pts_c, home_c, rqm, rm_atom, k_near)

    _, bw_all = jax.lax.scan(_body, None, (pts_b, home_b))
    return bw_all


@partial(jax.jit, static_argnames=("k_near",))
def _becke_weight_grad_chunk_gpu(
    rqm: jax.Array,        # (N, 3) float64
    rm_atom: jax.Array,    # (N,) float64
    pts_c: jax.Array,      # (P, 3) float64 (P is a multiple of COSX_BECKE_BLK)
    home_c: jax.Array,     # (P,) int32 (-1 on pad)
    v_bw_c: jax.Array,     # (P,) float64 = dE_x/dw_g * w0_g (0 on pad)
    k_near: int,
) -> jax.Array:
    """Exact analytical `dE_x/dR` from Becke weight derivatives `sum_g v_bw[g] * d(bw_g)/dR`."""
    n_blk = pts_c.shape[0] // COSX_BECKE_BLK
    safe_home = jnp.where(home_c >= 0, home_c, 0)
    # Fixed relative grid vectors u_g = r_g - R_{home_g} (moving atom C shifts r_g = R_C + u_g!)
    u_fixed = jax.lax.stop_gradient(pts_c - rqm[safe_home])
    u_b = u_fixed.reshape(n_blk, COSX_BECKE_BLK, 3)
    h_b = safe_home.reshape(n_blk, COSX_BECKE_BLK)
    v_b = jnp.where(home_c >= 0, v_bw_c, 0.0).reshape(n_blk, COSX_BECKE_BLK)

    def _loss(r_var: jax.Array) -> jax.Array:
        def _body(acc, xs):
            ub, hb, vb = xs
            pb = r_var[hb] + ub
            bw = _becke_topk_chunk_impl(pb, hb, r_var, rm_atom, k_near)
            return acc + jnp.sum(vb * bw), None

        tot, _ = jax.lax.scan(_body, jnp.float64(0.0), (u_b, h_b, v_b))
        return tot

    return jax.grad(_loss)(rqm)


def _morton_order_3d(pts: np.ndarray) -> np.ndarray:
    """3D Morton Z-order spatial sort so every 128-point CUDA block lies in a compact ~2-3 Bohr ball."""
    if len(pts) <= 1:
        return np.arange(len(pts), dtype=np.int64)
    pmin = pts.min(axis=0)
    span = np.maximum(pts.max(axis=0) - pmin, 1.0e-6)
    u = np.clip(((pts - pmin) / span * 1023.0).astype(np.uint32), 0, 1023)

    def _part1by2(n: np.ndarray) -> np.ndarray:
        n = (n | (n << 16)) & np.uint32(0x030000FF)
        n = (n | (n << 8)) & np.uint32(0x0300F00F)
        n = (n | (n << 4)) & np.uint32(0x030C30C3)
        n = (n | (n << 2)) & np.uint32(0x09249249)
        return n

    code = _part1by2(u[:, 0]) | (_part1by2(u[:, 1]) << 1) | (_part1by2(u[:, 2]) << 2)
    return np.argsort(code, kind="stable")


def _build_lebedev_26() -> tuple[np.ndarray, np.ndarray]:
    """Exact 26-point octahedral Lebedev spherical quadrature (exact through L=7)."""
    a6 = _orbit_a6()
    b12 = _orbit_b12()
    c8 = _orbit_c8()
    pts = np.concatenate([a6, b12, c8], axis=0)
    w = np.concatenate([
        np.full(6, 4.0 * PI / 21.0, dtype=np.float64),
        np.full(12, 16.0 * PI / 105.0, dtype=np.float64),
        np.full(8, 9.0 * PI / 70.0, dtype=np.float64),
    ])
    return pts, w


def build_cosx_csr_pairs_cuda(
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    rmax: float = 16.0,
) -> tuple[jax.Array, ...]:
    """Build directed CSR AO primitive pair table indexed by bra shell `sh_a` for zero-atomic COSX."""
    from .integrals import build_screened_ao_pairs_cuda

    (
        u_at_a, u_at_b, u_la, u_lb, u_fa0, u_fb0, u_same_sh, u_al, u_be, u_cacb
    ) = [np.asarray(x) for x in jax.device_get(build_screened_ao_pairs_cuda(ao_basis, rqm, rmax=rmax))]

    n_sh = ao_basis.num_shells
    sh_at_a = ao_basis.shell_atom.astype(np.int32)
    sh_la = ao_basis.shell_l.astype(np.int32)
    sh_fa0 = ao_basis.shell_func_start.astype(np.int32)

    fa0_to_sh = np.full(ao_basis.num_functions, -1, dtype=np.int32)
    fa0_to_sh[sh_fa0] = np.arange(n_sh, dtype=np.int32)

    if len(u_fa0) == 0:
        return (
            jnp.zeros((n_sh + 1,), dtype=jnp.int32),
            jnp.asarray(sh_at_a, dtype=jnp.int32),
            jnp.asarray(sh_la, dtype=jnp.int32),
            jnp.asarray(sh_fa0, dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.float64),
            jnp.zeros((0,), dtype=jnp.float64),
            jnp.zeros((0,), dtype=jnp.float64),
        )

    sha_f = fa0_to_sh[u_fa0]
    shb_f = fa0_to_sh[u_fb0]
    off_mask = sha_f != shb_f

    dir_sha = np.concatenate([sha_f, shb_f[off_mask]])
    dir_at_b = np.concatenate([u_at_b, u_at_a[off_mask]]).astype(np.int32)
    dir_lb = np.concatenate([u_lb, u_la[off_mask]]).astype(np.int32)
    dir_fb0 = np.concatenate([u_fb0, u_fa0[off_mask]]).astype(np.int32)
    dir_al = np.concatenate([u_al, u_be[off_mask]]).astype(np.float64)
    dir_be = np.concatenate([u_be, u_al[off_mask]]).astype(np.float64)
    dir_cacb = np.concatenate([u_cacb, u_cacb[off_mask]]).astype(np.float64)

    order = np.lexsort((dir_fb0, dir_lb, dir_sha))
    dir_sha = dir_sha[order]
    counts = np.bincount(dir_sha, minlength=n_sh).astype(np.int32)
    sh_row_ptr = np.zeros(n_sh + 1, dtype=np.int32)
    np.cumsum(counts, out=sh_row_ptr[1:])

    return (
        jnp.asarray(sh_row_ptr, dtype=jnp.int32),
        jnp.asarray(sh_at_a, dtype=jnp.int32),
        jnp.asarray(sh_la, dtype=jnp.int32),
        jnp.asarray(sh_fa0, dtype=jnp.int32),
        jnp.asarray(dir_at_b[order], dtype=jnp.int32),
        jnp.asarray(dir_lb[order], dtype=jnp.int32),
        jnp.asarray(dir_fb0[order], dtype=jnp.int32),
        jnp.asarray(dir_al[order], dtype=jnp.float64),
        jnp.asarray(dir_be[order], dtype=jnp.float64),
        jnp.asarray(dir_cacb[order], dtype=jnp.float64),
    )


def _build_cosx_grid_points(
    iz: np.ndarray,
    rqm: np.ndarray,
    ao_basis: BasisSetData,
    *,
    nr_h: int = 16,
    nr_heavy: int = 20,
    n_ang: int = 50,
    w_cut: float = 1.0e-11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build compact 3D-Morton-sorted COSX grid `(pts, w_tot, w0_raw, home_atom)` with exact Top-48 Becke."""
    natom = len(iz)
    rm_atom = np.array([RM2T_ANGSTROM[int(z)] / (2.0 * BOHR) for z in iz], dtype=np.float64)
    e_ang50, w_ang50 = build_lebedev_grid(n_ang)
    e_ang26, w_ang26 = _build_lebedev_26()

    pts_list: list[np.ndarray] = []
    w0_list: list[np.ndarray] = []
    home_list: list[np.ndarray] = []

    for a in range(natom):
        nr = nr_h if int(iz[a]) <= 2 else nr_heavy
        rm = float(rm_atom[a])
        s_idx = np.arange(nr, dtype=np.int32)
        t0 = math.pi / (nr + 1)
        t1 = t0 * (s_idx + 1)
        x_r = np.cos(t1)
        w_r = t0 * np.abs(np.sin(t1))
        r1 = rm * (1.0 + x_r) / (1.0 - x_r)
        wrad = w_r * (r1 * r1) * rm * 2.0 / ((1.0 - x_r) ** 2)
        r_keep = r1 < 14.0
        r1 = r1[r_keep]
        wrad = wrad[r_keep]
        # Valence shells (0.35*rm .. 3.5*rm) use Lebedev-50; core & tail shells use exact Lebedev-26
        val_mask = (r1 >= 0.35 * rm) & (r1 <= 3.5 * rm)
        for mask_s, e_s, w_s in ((val_mask, e_ang50, w_ang50), (~val_mask, e_ang26, w_ang26)):
            if not np.any(mask_s):
                continue
            r_sub = r1[mask_s]
            wr_sub = wrad[mask_s]
            pts_a = rqm[a][None, None, :] + r_sub[:, None, None] * e_s[None, :, :]
            w0_a = wr_sub[:, None] * w_s[None, :]
            n_a = pts_a.shape[0] * pts_a.shape[1]
            pts_list.append(pts_a.reshape(n_a, 3))
            w0_list.append(w0_a.reshape(n_a))
            home_list.append(np.full(n_a, int(a), dtype=np.int32))

    pts_raw = np.concatenate(pts_list, axis=0)
    w0_raw = np.concatenate(w0_list, axis=0)
    home_raw = np.concatenate(home_list, axis=0)

    n_tot = len(pts_raw)
    n_ch = (n_tot + COSX_BECKE_BLK - 1) // COSX_BECKE_BLK
    pad_b = n_ch * COSX_BECKE_BLK - n_tot
    pts_p = np.pad(pts_raw, ((0, pad_b), (0, 0)), mode="edge").reshape(n_ch, COSX_BECKE_BLK, 3)
    home_p = np.pad(home_raw, (0, pad_b), mode="edge").reshape(n_ch, COSX_BECKE_BLK).astype(np.int32)
    k_near = min(natom, COSX_BECKE_KNEAR)

    bw_j = _compute_becke_weights_topk_gpu(
        jnp.asarray(pts_p, dtype=jnp.float64),
        jnp.asarray(home_p, dtype=jnp.int32),
        jnp.asarray(rqm, dtype=jnp.float64),
        jnp.asarray(rm_atom, dtype=jnp.float64),
        k_near=k_near,
    )
    bw_np = np.asarray(jax.device_get(bw_j), dtype=np.float64).ravel()[:n_tot]
    w_all = w0_raw * bw_np
    keep = w_all > w_cut

    pts_k = pts_raw[keep]
    w_k = w_all[keep]
    w0_k = w0_raw[keep]
    at_k = home_raw[keep]

    # 3D Morton Z-order sort AFTER Becke pruning so every 128-pt block is a compact ~2-3 Bohr ball!
    ord_m = _morton_order_3d(pts_k)
    return (
        np.ascontiguousarray(pts_k[ord_m], dtype=np.float64),
        np.ascontiguousarray(w_k[ord_m], dtype=np.float64),
        np.ascontiguousarray(w0_k[ord_m], dtype=np.float64),
        np.ascontiguousarray(at_k[ord_m], dtype=np.int32),
    )


def build_cosx_data(
    ao_basis: BasisSetData,
    iz: np.ndarray,
    rqm: np.ndarray,
    s_mat: np.ndarray,
    *,
    omega: float = 0.0,
    rmax: float = 16.0,
    normalize: bool = True,
    nr_h: int = 16,
    nr_heavy: int = 20,
    ao_pairs_reuse: tuple[jax.Array, ...] | None = None,
) -> CosxData:
    """Build reusable GPU COSX/sn-K data with exact Neese overlap fitting `T = S N^{-1}`."""
    assert cuda_ffi_available(), "CUDA FFI required for native COSX exchange"
    assert ao_basis.max_l <= 2, "Native CUDA COSX currently supports s/p/6d AO shells"

    m = ao_basis.num_functions
    natom = len(iz)
    rm_atom = np.array([RM2T_ANGSTROM[int(z)] / (2.0 * BOHR) for z in iz], dtype=np.float64)
    grid_out = _build_cosx_grid_points(iz, rqm, ao_basis, nr_h=nr_h, nr_heavy=nr_heavy)
    if len(grid_out) == 4:
        pts_np, w_np, w0_np, at_np = grid_out
    else:
        pts_np, w_np, at_np = grid_out
        w0_np = np.zeros_like(w_np)
    n_pts = len(w_np)

    # Pack into fixed-size COSX_CHUNK_PTS chunks (edge-padded coordinates keep bounding boxes tight!)
    n_chunks = max(1, (n_pts + COSX_CHUNK_PTS - 1) // COSX_CHUNK_PTS)
    pts_chunks: list[jax.Array] = []
    w_chunks: list[jax.Array] = []
    w0_chunks: list[jax.Array] = []
    at_chunks: list[jax.Array] = []
    for c in range(n_chunks):
        s0 = c * COSX_CHUNK_PTS
        s1 = min(n_pts, s0 + COSX_CHUNK_PTS)
        nc = s1 - s0
        p_buf = np.zeros((COSX_CHUNK_PTS, 3), dtype=np.float64)
        w_buf = np.zeros((COSX_CHUNK_PTS,), dtype=np.float64)
        w0_buf = np.zeros((COSX_CHUNK_PTS,), dtype=np.float64)
        a_buf = np.full((COSX_CHUNK_PTS,), -1, dtype=np.int32)
        if nc > 0:
            p_buf[:nc] = pts_np[s0:s1]
            if nc < COSX_CHUNK_PTS:
                p_buf[nc:] = pts_np[s1 - 1]
            w_buf[:nc] = w_np[s0:s1]
            w0_buf[:nc] = w0_np[s0:s1]
            a_buf[:nc] = at_np[s0:s1]
        pts_chunks.append(jnp.asarray(p_buf, dtype=jnp.float64))
        w_chunks.append(jnp.asarray(w_buf, dtype=jnp.float64))
        w0_chunks.append(jnp.asarray(w0_buf, dtype=jnp.float64))
        at_chunks.append(jnp.asarray(a_buf, dtype=jnp.int32))

    # Basis metadata on GPU
    sh_ctr_j = jnp.asarray(rqm[ao_basis.shell_atom], dtype=jnp.float32)
    sh_exp_j = jnp.asarray(ao_basis.shell_exps, dtype=jnp.float32)
    sh_cof_j = jnp.asarray(ao_basis.shell_coefs, dtype=jnp.float32)
    fn_sh_j = jnp.asarray(ao_basis.func_shell, dtype=jnp.int32)
    fn_ctr_j = jnp.asarray(rqm[ao_basis.func_atom], dtype=jnp.float32)
    fn_px_j = jnp.asarray(ao_basis.func_powers[:, 0], dtype=jnp.int32)
    fn_py_j = jnp.asarray(ao_basis.func_powers[:, 1], dtype=jnp.int32)
    fn_pz_j = jnp.asarray(ao_basis.func_powers[:, 2], dtype=jnp.int32)
    fn_sc_np = ao_basis.func_axial_scale if normalize else np.ones(m, dtype=np.float64)
    fn_sc_j = jnp.asarray(fn_sc_np, dtype=jnp.float32)
    fn_atom_j = jnp.asarray(ao_basis.func_atom, dtype=jnp.int32)

    # Assemble exact numerical overlap matrix N = Phi^T W Phi in FP64
    n_acc = jnp.zeros((m, m), dtype=jnp.float64)
    for p_c, w_c in zip(pts_chunks, w_chunks, strict=True):
        phi_c, _, _, _ = _eval_ao_phi_chunk_gpu(
            p_c, sh_ctr_j, sh_exp_j, sh_cof_j, fn_sh_j, fn_ctr_j, fn_px_j, fn_py_j, fn_pz_j, fn_sc_j,
            need_grad=False,
        )
        n_acc = _accum_overlap_chunk_gpu(n_acc, phi_c, w_c)

    n_np = np.asarray(jax.device_get(n_acc), dtype=np.float64)
    n_np = 0.5 * (n_np + n_np.T)
    try:
        l_n = cho_factor(n_np, lower=True, check_finite=False)
        n_inv_np = cho_solve(l_n, np.eye(m, dtype=np.float64), check_finite=False)
    except np.linalg.LinAlgError:
        ev, ec = np.linalg.eigh(n_np)
        inv_ev = np.where(ev > 1.0e-12, 1.0 / np.maximum(ev, 1.0e-12), 0.0)
        n_inv_np = (ec * inv_ev[None, :]) @ ec.T
    n_inv_np = 0.5 * (n_inv_np + n_inv_np.T)
    s_sym = 0.5 * (np.asarray(s_mat, dtype=np.float64) + np.asarray(s_mat, dtype=np.float64).T)
    t_mat_np = s_sym @ n_inv_np

    ao_pairs = ao_pairs_reuse if ao_pairs_reuse is not None else build_cosx_csr_pairs_cuda(ao_basis, rqm, rmax=rmax)

    return CosxData(
        m=m,
        natom=natom,
        n_pts=n_pts,
        omega=float(omega),
        normalize=normalize,
        rqm_j=jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64),
        rm_atom_j=jnp.asarray(rm_atom, dtype=jnp.float64),
        s_mat_j=jnp.asarray(s_sym, dtype=jnp.float64),
        n_inv_j=jnp.asarray(n_inv_np, dtype=jnp.float64),
        t_mat_j=jnp.asarray(t_mat_np, dtype=jnp.float64),
        ao_pairs_gpu=ao_pairs,
        sh_ctr_j=sh_ctr_j,
        sh_exp_j=sh_exp_j,
        sh_cof_j=sh_cof_j,
        fn_sh_j=fn_sh_j,
        fn_ctr_j=fn_ctr_j,
        fn_px_j=fn_px_j,
        fn_py_j=fn_py_j,
        fn_pz_j=fn_pz_j,
        fn_sc_j=fn_sc_j,
        fn_atom_j=fn_atom_j,
        pts_chunks_j=tuple(pts_chunks),
        w_chunks_j=tuple(w_chunks),
        w0_chunks_j=tuple(w0_chunks),
        atom_chunks_j=tuple(at_chunks),
    )


def evaluate_cosx_exchange(
    cosx: CosxData,
    rho_a: jax.Array | np.ndarray,
    rho_b: jax.Array | np.ndarray | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Compute symmetric overlap-fitted COSX exchange `K[rho_a]` (or `(K[rho_a], K[rho_b])`) in FP64."""
    ra32 = jnp.asarray(rho_a, dtype=jnp.float32)
    if rho_b is None:
        d_stack = ra32[None, :, :]
        n_spins = 1
    else:
        rb32 = jnp.asarray(rho_b, dtype=jnp.float32)
        d_stack = jnp.stack([ra32, rb32], axis=0)
        n_spins = 2

    u_acc = jnp.zeros((n_spins, cosx.m, cosx.m), dtype=jnp.float64)
    for pts_c, w_c in zip(cosx.pts_chunks_j, cosx.w_chunks_j, strict=True):
        phi_c, _, _, _ = _eval_ao_phi_chunk_gpu(
            pts_c,
            cosx.sh_ctr_j, cosx.sh_exp_j, cosx.sh_cof_j,
            cosx.fn_sh_j, cosx.fn_ctr_j, cosx.fn_px_j, cosx.fn_py_j, cosx.fn_pz_j, cosx.fn_sc_j,
            need_grad=False,
        )
        f_mat, f_max_blk = _cosx_prep_f_chunk_gpu(phi_c, d_stack)
        g_mat = eval_cosx_gmat_cuda(
            cosx.rqm_j, pts_c, f_mat, f_max_blk, *cosx.ao_pairs_gpu,
            m_funcs=cosx.m, normalize=cosx.normalize, omega=cosx.omega,
        )
        u_acc = _cosx_accum_u_chunk_gpu(u_acc, phi_c, w_c, g_mat)

    k_sym = _cosx_finish_k_gpu(cosx.t_mat_j, u_acc)
    if rho_b is None:
        return k_sym[0]
    return k_sym[0], k_sym[1]


def compute_cosx_forces(
    cosx: CosxData,
    rho_a: np.ndarray | jax.Array,
    rho_b: np.ndarray | jax.Array | None = None,
    *,
    hf_scale: float = 0.25,
    include_grid_shift: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact analytical COSX nuclear gradient `(dxyzqm_non_dS, w_s_cosx)`.

    Includes:
      1. `dA/dR` + grid-origin shift (`LioCosxForcesF64`),
      2. Orbital `dPhi/dR` + grid-origin shift,
      3. Overlap-fit `dN/dR` + `dS/dR` (`w_s_cosx`),
      4. Exact analytical Becke weight derivative `dw/dR` via `jax.grad` (when `include_grid_shift=True`).
    """
    c_s = float(hf_scale)
    if c_s == 0.0:
        return np.zeros((cosx.natom, 3), dtype=np.float64), np.zeros((cosx.m, cosx.m), dtype=np.float64)

    ra64 = jnp.asarray(rho_a, dtype=jnp.float64)
    if rho_b is None:
        d_list = [ra64]
    else:
        d_list = [ra64, jnp.asarray(rho_b, dtype=jnp.float64)]

    # D_tilde = N^{-1} S D (note: NOT symmetric!)
    sd_list = [jnp.matmul(cosx.s_mat_j, d_s, precision=jax.lax.Precision.HIGHEST) for d_s in d_list]
    dt_list = [jnp.matmul(cosx.n_inv_j, sd_s, precision=jax.lax.Precision.HIGHEST) for sd_s in sd_list]

    u_list = [jnp.zeros((cosx.m, cosx.m), dtype=jnp.float64) for _ in d_list]
    grad_acc = jnp.zeros((cosx.natom, 3), dtype=jnp.float64)
    ew_u_subchunks: list[jax.Array] = []

    sub_n = COSX_FRC_CHUNK_PTS
    n_blk_sub = sub_n // 128
    k_near = min(cosx.natom, COSX_BECKE_KNEAR)

    for pts_big, w_big, at_big in zip(cosx.pts_chunks_j, cosx.w_chunks_j, cosx.atom_chunks_j, strict=True):
        for s0 in range(0, COSX_CHUNK_PTS, sub_n):
            pts_c = pts_big[s0 : s0 + sub_n]
            w_c = w_big[s0 : s0 + sub_n]
            at_c = at_big[s0 : s0 + sub_n]
            phi_c, gx_c, gy_c, gz_c = _eval_ao_phi_chunk_gpu(
                pts_c,
                cosx.sh_ctr_j, cosx.sh_exp_j, cosx.sh_cof_j,
                cosx.fn_sh_j, cosx.fn_ctr_j, cosx.fn_px_j, cosx.fn_py_j, cosx.fn_pz_j, cosx.fn_sc_j,
                need_grad=True,
            )
            assert gx_c is not None and gy_c is not None and gz_c is not None
            b_phi = jnp.zeros((sub_n, cosx.m), dtype=jnp.float64)
            ew_u_c = jnp.zeros((sub_n,), dtype=jnp.float64)
            f_spins: list[jax.Array] = []
            ft_spins: list[jax.Array] = []

            for si, (d_s, dt_s) in enumerate(zip(d_list, dt_list, strict=True)):
                pair_stack = jnp.stack([d_s.astype(jnp.float32), dt_s.astype(jnp.float32)], axis=0)
                ff_mat, ff_max_blk = _cosx_prep_f_chunk_gpu(phi_c, pair_stack)
                # Compute G and G_tilde simultaneously in ONE CUDA launch (n_spins=2)!
                gg_mat = eval_cosx_gmat_cuda(
                    cosx.rqm_j, pts_c, ff_mat, ff_max_blk, *cosx.ao_pairs_gpu,
                    m_funcs=cosx.m, normalize=cosx.normalize, omega=cosx.omega,
                )
                g_c = gg_mat[0:1]    # (1, M, P)
                gt_c = gg_mat[1:2]   # (1, M, P)
                u_list[si] = _cosx_accum_u_chunk_gpu(u_list[si][None, :, :], phi_c, w_c, g_c)[0]
                # dE_x / dPhi_{g, alpha} from F and F_tilde: -c_s * w_g * (G^T D_tilde^T + G_tilde^T D^T)
                term_s = (
                    jnp.matmul(g_c[0].T.astype(jnp.float64), dt_s.T, precision=jax.lax.Precision.HIGHEST)
                    + jnp.matmul(gt_c[0].T.astype(jnp.float64), d_s.T, precision=jax.lax.Precision.HIGHEST)
                )
                b_phi = b_phi + ((-c_s) * w_c[:, None]) * term_s
                # dE_x / dw_g |_U = -c_s * sum_nu F_tilde[nu, g] * G[nu, g]
                ew_u_c = ew_u_c + (-c_s) * jnp.sum(
                    ff_mat[1].astype(jnp.float64) * g_c[0].astype(jnp.float64), axis=0
                )
                f_spins.append(ff_mat[0])
                ft_spins.append(ff_mat[1])

            if include_grid_shift:
                ew_u_subchunks.append(ew_u_c)

            grad_acc = grad_acc + _cosx_orb_force_accum_gpu(
                b_phi, gx_c, gy_c, gz_c, cosx.fn_atom_j, at_c, cosx.natom, include_grid_shift
            )

            f_all = jnp.stack(f_spins, axis=0)    # (n_spins, M, P)
            ft_all = jnp.stack(ft_spins, axis=0)  # (n_spins, M, P)
            f_sum = jnp.abs(f_all) + jnp.abs(ft_all)  # (n_spins, M, P)
            f_max_blk_frc = jnp.transpose(
                jnp.max(f_sum.reshape(f_sum.shape[0], cosx.m, n_blk_sub, 128), axis=(0, 3)),
                (1, 0),
            )  # (n_blk_sub, M)
            grad_acc = grad_acc + eval_cosx_forces_cuda(
                cosx.rqm_j, pts_c, (-c_s) * w_c, at_c, f_all, ft_all, f_max_blk_frc, *cosx.ao_pairs_gpu,
                m_funcs=cosx.m, normalize=cosx.normalize, include_grid_shift=include_grid_shift, omega=cosx.omega,
            )

    # Assemble W_S^cosx (dE_x/dS) and M_N (dE_x/dN via N = Phi^T W Phi)
    w_s_acc = jnp.zeros((cosx.m, cosx.m), dtype=jnp.float64)
    m_n_acc = jnp.zeros((cosx.m, cosx.m), dtype=jnp.float64)
    for d_s, u_s in zip(d_list, u_list, strict=True):
        nu_d = jnp.matmul(
            jnp.matmul(cosx.n_inv_j, u_s, precision=jax.lax.Precision.HIGHEST),
            d_s,
            precision=jax.lax.Precision.HIGHEST,
        )
        w_s_acc = w_s_acc + (-0.5 * c_s) * (nu_d + nu_d.T)
        m_tmp = jnp.matmul(nu_d, cosx.t_mat_j, precision=jax.lax.Precision.HIGHEST)
        m_n_acc = m_n_acc + 0.5 * (m_tmp + m_tmp.T)

    # Fast dN/dR + exact Becke dw/dR pass (pure basis evaluation + AD Becke, zero ERI calls!)
    sub_idx = 0
    for pts_big, w_big, w0_big, at_big in zip(
        cosx.pts_chunks_j, cosx.w_chunks_j, cosx.w0_chunks_j, cosx.atom_chunks_j, strict=True
    ):
        for s0 in range(0, COSX_CHUNK_PTS, sub_n):
            pts_c = pts_big[s0 : s0 + sub_n]
            w_c = w_big[s0 : s0 + sub_n]
            w0_c = w0_big[s0 : s0 + sub_n]
            at_c = at_big[s0 : s0 + sub_n]
            phi_c, gx_c, gy_c, gz_c = _eval_ao_phi_chunk_gpu(
                pts_c,
                cosx.sh_ctr_j, cosx.sh_exp_j, cosx.sh_cof_j,
                cosx.fn_sh_j, cosx.fn_ctr_j, cosx.fn_px_j, cosx.fn_py_j, cosx.fn_pz_j, cosx.fn_sc_j,
                need_grad=True,
            )
            assert gx_c is not None and gy_c is not None and gz_c is not None
            phi64 = phi_c.astype(jnp.float64)
            pm_n = jnp.matmul(phi64, m_n_acc, precision=jax.lax.Precision.HIGHEST)
            b_n = (2.0 * c_s) * w_c[:, None] * pm_n
            grad_acc = grad_acc + _cosx_orb_force_accum_gpu(
                b_n, gx_c, gy_c, gz_c, cosx.fn_atom_j, at_c, cosx.natom, include_grid_shift
            )
            if include_grid_shift:
                # Total dE_x / dw_g = ew_u + c_s * sum_mu Phi[g, mu] * (Phi @ M_N)[g, mu]
                ew_tot = ew_u_subchunks[sub_idx] + c_s * jnp.sum(phi64 * pm_n, axis=1)
                v_bw_c = ew_tot * w0_c
                grad_acc = grad_acc + _becke_weight_grad_chunk_gpu(
                    cosx.rqm_j, cosx.rm_atom_j, pts_c, at_c, v_bw_c, k_near=k_near
                )
            sub_idx += 1

    grad_np, w_s_np = (np.asarray(x, dtype=np.float64) for x in jax.device_get((grad_acc, w_s_acc)))
    return grad_np, w_s_np
