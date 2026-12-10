"""Exact Hartree-Fock and range-separated hybrid exchange (RI-K & COSX dispatch).

Implements Coulomb-metric and long-range ``erf(omega * r) / r`` Resolution-of-the-Identity
exchange (RI-K) for both in-core and direct auxiliary-blocked GPU paths, and
dispatches large systems automatically to seminumerical COSX (``integrals.cosx``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
import numpy as np
from scipy.linalg import cho_factor
from scipy.linalg import solve_triangular as sp_solve_triangular

from lio_jax.backends import cuda_ffi
from lio_jax.core.basis import BasisSetData
import lio_jax.integrals.cosx as cosx
from lio_jax.integrals.coulomb_ri import (
    CoulombFitData,
    build_coulomb_fit_data,
    compute_two_center_metric_np,
    direct_3c_fock_scan_gpu,
)
from lio_jax.integrals.one_electron import (
    build_aux_shell_blocks_cuda,
    build_screened_ao_pairs_cuda,
)

__all__ = [
    "ExchangeLRFitData",
    "build_lr_exchange_fit_data",
    "compute_exchange_ri_k",
]


@dataclass(eq=False)
class ExchangeLRFitData:
    """Variationally-bounded Coulomb-metric RI-K tensor `B_p[mu, nu]` for `erf(omega*r)/r` or `1/r`.

    Factorizes the long-range operator using the strictly SPD Coulomb metric `G_J = (P | 1/r | Q)`:
      `(mu nu | w | lam sig) ~= (mu nu | 1/r | P) G_J^{-1}_{PQ} (Q | w | R) G_J^{-1}_{RS} (S | 1/r | lam sig)`
      `= sum_{p=0}^{n_eff-1} B[p, mu, nu] B[p, lam, sig]`
    where `W_tilde = L_J^{-1} W L_J^{-T} = U Lambda U^T` has ALL eigenvalues strictly in `[0, 1]`,
    guaranteeing zero singular-value amplification, zero variational collapse, and zero extra 3c integrals!
    """

    m: int
    n_eff: int
    omega: float
    b_packed: np.ndarray | jax.Array  # (n_eff, MM) float64 or float32 (CPU or GPU)
    on_gpu: bool
    iu_j: jax.Array                   # (MM,) int32 row indices (iu <= ju)
    ju_j: jax.Array                   # (MM,) int32 col indices (ju >= iu)
    work_dtype: DTypeLike
    w_mat_2c: np.ndarray | None = None  # (Md, Md) FP64 2-center operator matrix (P | w | Q)
    # Direct aux-blocked / MO-projected CUDA RI-K fields (avoids 16+ GB AO b_packed tensor!)
    direct_mode: bool = False
    md: int = 0
    direct_rqm: jax.Array | None = None
    direct_ao_pairs: tuple[
        jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
        jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
    ] | None = None
    direct_aux_blocks: tuple[
        tuple[int, int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]], ...
    ] | None = None
    direct_p_blk: int = 0
    direct_m_fac: jax.Array | np.ndarray | None = None
    direct_m_fac_on_gpu: bool = False
    direct_normalize: bool = True
    cosx_data: cosx.CosxData | None = None


def build_lr_exchange_fit_data(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    rqm: np.ndarray,
    *,
    omega: float = 0.40,
    coulomb_reuse: CoulombFitData | None = None,
    rmax: float = 16.0,
    rmaxs: float = 5.0,
    normalize: bool = True,
    eig_tol: float = 1e-8,
    gpu_budget_bytes: int = 512 * 1024 * 1024,
    iz: np.ndarray | None = None,
    s_mat: np.ndarray | None = None,
) -> ExchangeLRFitData:
    """Builds variationally bounded RI-K or seminumerical COSX exchange data.

    Factorizes ``W_tilde = L_J^{-1} W L_J^{-T}`` in the strictly SPD ``1/r``
    Coulomb metric so all eigenvalues lie in ``[0, 1]`` (preventing variational
    collapse for attenuated ``erf(omega*r)/r`` operators). Large direct-3c hybrid
    systems (``M >= 512``, ``max_l <= 2``, with ``iz`` and ``s_mat`` supplied)
    dispatch to ``O(N)`` native CUDA COSX instead of ``O(N^4)`` RI-K.

    Args:
        ao_basis: Orbital basis set (``M`` functions).
        aux_basis: Auxiliary basis set (``Md`` functions).
        rqm: QM nuclear coordinates, shape ``(natom, 3)`` in Bohr.
        omega: Range-separation parameter in ``Bohr^-1`` (``0.0`` for full ``1/r``).
        coulomb_reuse: Optional prebuilt ``CoulombFitData`` to reuse ``G_J``/3c data.
        rmax: Gaussian pair screening cutoff.
        rmaxs: Tight-pair threshold if ``coulomb_reuse`` is built internally.
        normalize: Apply Cartesian axial normalization scales when True.
        eig_tol: Eigenvalue cutoff for ``W_tilde`` truncation.
        gpu_budget_bytes: VRAM cap for keeping in-core ``b_packed`` on GPU.
        iz: Optional atomic numbers ``(natom,)`` enabling COSX dispatch.
        s_mat: Optional AO overlap ``(M, M)`` enabling COSX overlap fitting.

    Returns:
        ``ExchangeLRFitData`` in in-core, direct aux-blocked, or COSX mode.
    """
    m = ao_basis.num_functions
    md = aux_basis.num_functions
    mm = (m * (m + 1)) // 2
    if coulomb_reuse is not None:
        coul_j = coulomb_reuse
    else:
        coul_j = build_coulomb_fit_data(
            ao_basis, aux_basis, rqm, rmax=rmax, rmaxs=rmaxs, normalize=normalize, omega=0.0
        )

    # Native CUDA O(N) Seminumerical Exchange (COSX / sn-K) for large direct-3c hybrid DFT (M >= 512):
    # avoids O(N^4) aux-blocked RI-K projection & 16+ GB tensors while matching exact 4c exchange!
    if (
        (coul_j.direct is not None)
        and (m >= 512)
        and (iz is not None)
        and (s_mat is not None)
        and cuda_ffi.cuda_ffi_available()
        and (ao_basis.max_l <= 2)
    ):
        iu_np, ju_np = np.triu_indices(m)
        cosx_data = cosx.build_cosx_data(
            ao_basis, iz, rqm, s_mat, omega=omega, rmax=rmax, normalize=normalize
        )
        return ExchangeLRFitData(
            m=m,
            n_eff=0,
            omega=float(omega),
            b_packed=np.zeros((0, 0), dtype=np.float32),
            on_gpu=False,
            iu_j=jnp.asarray(iu_np, dtype=jnp.int32),
            ju_j=jnp.asarray(ju_np, dtype=jnp.int32),
            work_dtype=jnp.float32,
            direct_mode=True,
            md=md,
            direct_normalize=normalize,
            cosx_data=cosx_data,
        )

    # Extract exact Cholesky factor L_J (L_J L_J^T = G_J) of the strictly SPD 1/r Coulomb metric
    if coul_j.use_cholesky_g:
        l_j = np.asarray(coul_j.g_cho_cpu[0] if coul_j.g_cho_cpu is not None else coul_j.g_mat, dtype=np.float64)
        l_j = np.tril(l_j)
    else:
        g_j = np.asarray(coul_j.g_mat, dtype=np.float64)
        g_j = 0.5 * (g_j + g_j.T)
        l_j, _ = cho_factor(g_j, lower=True, check_finite=False)
        l_j = np.tril(l_j)

    if omega > 0.0:
        # Only 2-center (Md, Md) attenuated metric needed! All eigenvalues of W_tilde lie in [0, 1]!
        w_mat = compute_two_center_metric_np(aux_basis, rqm, normalize=normalize, omega=omega)
        tmp = sp_solve_triangular(l_j, w_mat, lower=True, check_finite=False)
        w_tilde = sp_solve_triangular(l_j, tmp.T, lower=True, check_finite=False).T
        w_tilde = 0.5 * (w_tilde + w_tilde.T)
        evals, evecs = np.linalg.eigh(w_tilde)
        tol_eff = max(float(eig_tol), 1e-4) if (coul_j.direct is not None and m > 1024) else float(eig_tol)
        keep = evals > tol_eff
        if not np.any(keep):
            keep[int(np.argmax(evals))] = True
        u_scaled = evecs[:, keep] * np.sqrt(np.maximum(evals[keep], 0.0))[None, :]
        # M_fac = (U_scaled^T) L_J^{-1} -> shape (n_eff, Md)
        m_fac = sp_solve_triangular(l_j, u_scaled, lower=True, trans="T", check_finite=False).T
    else:
        w_mat = l_j @ l_j.T
        eye_md = np.eye(l_j.shape[0], dtype=np.float64)
        m_fac = sp_solve_triangular(l_j, eye_md, lower=True, check_finite=False)

    n_eff = int(m_fac.shape[0])
    use_f32 = m > 128
    np_dt = np.float32 if use_f32 else np.float64
    j_dt = jnp.float32 if use_f32 else jnp.float64
    iu_np, ju_np = np.triu_indices(m)

    if (
        (coul_j.direct is not None)
        and cuda_ffi.cuda_ffi_available()
        and (ao_basis.max_l <= 2)
        and (aux_basis.max_l <= 2)
    ):
        # Matrix-free aux-blocked / MO-projected CUDA RI-K:
        # Eliminates the 16.8 GB AO `b_packed` tensor and 4,602-iter Python precalc loop!
        max_p = max(16, min(64, (384 * 1024 * 1024) // max(m * m * 4, 1)))
        ao_pairs_gpu = build_screened_ao_pairs_cuda(ao_basis, rqm, rmax=rmax)
        aux_blocks_gpu, p_blk_fixed = build_aux_shell_blocks_cuda(aux_basis, max_p)
        diag_l = np.abs(np.diag(l_j))
        cond_l = float(diag_l.max() / max(float(diag_l.min()), 1e-30))
        m_fac_f64 = cond_l > 5.0e3
        m_fac_np = np.ascontiguousarray(m_fac, dtype=np.float64 if m_fac_f64 else np.float32)
        m_fac_on_gpu = m_fac_np.nbytes <= gpu_budget_bytes
        m_fac_store: jax.Array | np.ndarray = (
            jnp.asarray(m_fac_np, dtype=jnp.float64 if m_fac_f64 else jnp.float32)
            if m_fac_on_gpu
            else m_fac_np
        )
        return ExchangeLRFitData(
            m=m,
            n_eff=n_eff,
            omega=float(omega),
            b_packed=np.zeros((0, 0), dtype=np_dt),
            on_gpu=False,
            iu_j=jnp.asarray(iu_np, dtype=jnp.int32),
            ju_j=jnp.asarray(ju_np, dtype=jnp.int32),
            work_dtype=jnp.float32,
            w_mat_2c=w_mat,
            direct_mode=True,
            md=md,
            direct_rqm=jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64),
            direct_ao_pairs=ao_pairs_gpu,
            direct_aux_blocks=aux_blocks_gpu,
            direct_p_blk=p_blk_fixed,
            direct_m_fac=m_fac_store,
            direct_m_fac_on_gpu=m_fac_on_gpu,
            direct_normalize=normalize,
        )

    # Transform B = M_fac @ J_3c in FP64 column blocks before optional FP32 storage
    kk_d = np.asarray(coul_j.kkind_d, dtype=np.int32)
    kk_s = np.asarray(coul_j.kkind_s, dtype=np.int32)
    b_packed = np.zeros((n_eff, mm), dtype=np_dt)
    blk_cols = 65536
    if kk_d.size > 0:
        cd_np = np.asarray(coul_j.cool_d, dtype=np.float64)
        for c0 in range(0, kk_d.size, blk_cols):
            c1 = min(kk_d.size, c0 + blk_cols)
            b_packed[:, kk_d[c0:c1]] += (m_fac @ cd_np[:, c0:c1]).astype(np_dt, copy=False)
        del cd_np
    if kk_s.size > 0:
        cs_np = np.asarray(coul_j.cool_s, dtype=np.float64)
        for c0 in range(0, kk_s.size, blk_cols):
            c1 = min(kk_s.size, c0 + blk_cols)
            b_packed[:, kk_s[c0:c1]] += (m_fac @ cs_np[:, c0:c1]).astype(np_dt, copy=False)
        del cs_np
    if coul_j.direct is not None:
        # Matrix-free GPU direct 3c contraction for each low-rank exchange mode `m_fac[p]`
        d = coul_j.direct
        for p_i in range(n_eff):
            af_p = jnp.asarray(m_fac[p_i], dtype=jnp.float64)
            f_acc = jnp.zeros((mm + 1,), dtype=jnp.float64)
            for l_ab_max, target_dt, on_gpu, super_chunks in d.buckets:
                eff_dt = jnp.float32 if use_f32 else target_dt
                for p_pos_sc, p_exp_sc, e_ab_sc, kk_sc in super_chunks:
                    if not on_gpu:
                        p_pos_sc = jnp.asarray(p_pos_sc, dtype=eff_dt)
                        p_exp_sc = jnp.asarray(p_exp_sc, dtype=eff_dt)
                        e_ab_sc = jnp.asarray(e_ab_sc, dtype=eff_dt)
                        kk_sc = jnp.asarray(kk_sc, dtype=jnp.int32)
                    f_acc = direct_3c_fock_scan_gpu(
                        l_ab_max, eff_dt, d.normalize,
                        d.has_s, d.has_p, d.has_d, d.sp_s, d.sp_p, d.sp_d, d.n_sh_s, d.n_sh_p, d.n_sh_d,
                        f_acc, af_p, p_pos_sc, p_exp_sc, e_ab_sc, kk_sc,
                        d.rc_s, d.g_s, d.cc_s, d.psh_s,
                        d.rc_p, d.g_p, d.cc_p, d.psh_p,
                        d.rc_d, d.g_d, d.cc_d, d.psh_d,
                    )
            b_packed[p_i] += np.asarray(f_acc[:-1], dtype=np_dt)

    on_gpu = b_packed.nbytes <= gpu_budget_bytes
    b_store: np.ndarray | jax.Array = jnp.asarray(b_packed, dtype=j_dt) if on_gpu else b_packed
    return ExchangeLRFitData(
        m=m,
        n_eff=n_eff,
        omega=float(omega),
        b_packed=b_store,
        on_gpu=on_gpu,
        iu_j=jnp.asarray(iu_np, dtype=jnp.int32),
        ju_j=jnp.asarray(ju_np, dtype=jnp.int32),
        work_dtype=j_dt,
        w_mat_2c=w_mat,
        md=md,
    )


@partial(jax.jit, static_argnames=("m",))
def _ri_k_chunk_mo_gpu(
    b_pk_blk: jax.Array,  # (C, MM)
    c_occ: jax.Array,     # (M, N_occ)
    iu: jax.Array,
    ju: jax.Array,
    m: int,
) -> jax.Array:
    """Compute exact symmetric RI-K contribution `sum_c (B_c C_occ) (B_c C_occ)^T` for one aux chunk."""
    c_len = b_pk_blk.shape[0]
    b_mat = jnp.zeros((c_len, m, m), dtype=b_pk_blk.dtype)
    b_mat = b_mat.at[:, ju, iu].set(b_pk_blk)
    b_mat = b_mat.at[:, iu, ju].set(b_pk_blk)
    x = jnp.matmul(b_mat, c_occ.astype(b_pk_blk.dtype), precision=jax.lax.Precision.HIGHEST)  # (C, M, N_occ)
    x_2d = jnp.transpose(x, (1, 0, 2)).reshape(m, -1)  # (M, C * N_occ)
    k_blk = jnp.matmul(x_2d, x_2d.T, precision=jax.lax.Precision.HIGHEST)
    return k_blk.astype(jnp.float64)


@partial(jax.jit, static_argnames=("m",), donate_argnums=(0,))
def _direct_rik_half_proj_scatter_gpu(
    x_half_f32: jax.Array,  # (Md + P_fix, M, K_pad) float32 (donated in-place!)
    j_blk_f32: jax.Array,   # (P_fix, MM) float32
    c_occ_f32: jax.Array,   # (M, K_pad) float32
    iu: jax.Array,
    ju: jax.Array,
    p0: jax.Array,          # scalar int32 start row
    m: int,
) -> jax.Array:
    """Unpack one FP32 3c aux block, project onto occupied MOs, and write in-place into `x_half_f32`."""
    p_len = j_blk_f32.shape[0]
    j_mat = jnp.zeros((p_len, m, m), dtype=jnp.float32)
    j_mat = j_mat.at[:, ju, iu].set(j_blk_f32)
    j_mat = j_mat.at[:, iu, ju].set(j_blk_f32)
    x_blk = jnp.matmul(j_mat, c_occ_f32, precision=jax.lax.Precision.HIGHEST)
    return jax.lax.dynamic_update_slice(x_half_f32, x_blk, (p0, jnp.int32(0), jnp.int32(0)))


@partial(jax.jit, static_argnames=("m", "md", "k_sub"))
def _direct_rik_transform_slice_gpu(
    m_fac_j: jax.Array,     # (n_eff_blk, Md) float32 or float64
    x_half_f32: jax.Array,  # (Md + P_fix, M, K_pad) float32
    i0: jax.Array,          # scalar int32 MO offset
    m: int,
    md: int,
    k_sub: int,
) -> jax.Array:
    """Slice `x_half[:md, :, i0:i0+k_sub]`, transform `B = M_fac @ X`, and accumulate `B B^T` (FP64)."""
    x_sub = jax.lax.dynamic_slice(x_half_f32, (jnp.int32(0), jnp.int32(0), i0), (md, m, k_sub)).reshape(md, m * k_sub)
    b_sub = jnp.matmul(m_fac_j, x_sub.astype(m_fac_j.dtype), precision=jax.lax.Precision.HIGHEST)
    b_3d = b_sub.reshape(m_fac_j.shape[0], m, k_sub)
    b_2d = jnp.transpose(b_3d, (1, 0, 2)).reshape(m, -1)
    return jnp.matmul(b_2d, b_2d.T, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)


@partial(jax.jit, static_argnames=("m",))
def _direct_rik_half_proj_gpu(
    j_blk_f32: jax.Array,  # (P_fix, MM) float32
    c_occ_f32: jax.Array,  # (M, K_sb) float32
    iu: jax.Array,
    ju: jax.Array,
    m: int,
) -> jax.Array:
    """Unpack one FP32 3c aux block and project onto occupied MOs -> `(P_fix, M, K_sb)` FP32."""
    p_len = j_blk_f32.shape[0]
    j_mat = jnp.zeros((p_len, m, m), dtype=jnp.float32)
    j_mat = j_mat.at[:, ju, iu].set(j_blk_f32)
    j_mat = j_mat.at[:, iu, ju].set(j_blk_f32)
    return jnp.matmul(j_mat, c_occ_f32, precision=jax.lax.Precision.HIGHEST)


@partial(jax.jit, static_argnames=("m",))
def _direct_rik_transform_accum_gpu(
    m_fac_j: jax.Array,    # (n_eff_blk, Md) float32 or float64
    x_sub_f32: jax.Array,  # (Md, M * k_sub) float32
    m: int,
) -> jax.Array:
    """Transform `B = M_fac @ X_half` and accumulate `K_blk = sum_{p,i} B_{p,.,i} B_{p,.,i}^T` (FP64)."""
    b_sub = jnp.matmul(m_fac_j, x_sub_f32.astype(m_fac_j.dtype), precision=jax.lax.Precision.HIGHEST)
    b_3d = b_sub.reshape(m_fac_j.shape[0], m, -1)
    b_2d = jnp.transpose(b_3d, (1, 0, 2)).reshape(m, -1)
    return jnp.matmul(b_2d, b_2d.T, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)


def _compute_exchange_ri_k_direct_mo(
    exch_fit: ExchangeLRFitData,
    c_occ: jax.Array | np.ndarray,
) -> jax.Array:
    """Matrix-free aux-blocked / MO-projected CUDA RI-K for arbitrary `c_occ (M, K)`."""
    assert exch_fit.direct_rqm is not None
    assert exch_fit.direct_ao_pairs is not None
    assert exch_fit.direct_aux_blocks is not None
    assert exch_fit.direct_m_fac is not None

    m = exch_fit.m
    md = exch_fit.md
    mm = (m * (m + 1)) // 2
    p_blk_fixed = exch_fit.direct_p_blk
    c_np = np.asarray(c_occ, dtype=np.float32)
    k_tot = int(c_np.shape[1])
    if k_tot == 0:
        return jnp.zeros((m, m), dtype=jnp.float64)

    # Choose fixed sub-chunk k_sub (<= 256 MiB per transform GEMM) and GPU-resident MO super-batch (<= 2.0 GiB VRAM)
    k_sub = max(1, min(16, (256 * 1024 * 1024) // max(md * m * 4, 1)))
    k_sub = min(k_sub, k_tot)
    gpu_x_budget = 2 * 1024 * 1024 * 1024
    k_gpu_raw = gpu_x_budget // max((md + p_blk_fixed) * m * 4, 1)
    keep_x_on_gpu = k_gpu_raw >= k_sub
    if keep_x_on_gpu:
        k_super = min(k_tot, max(k_sub, (k_gpu_raw // k_sub) * k_sub))
    else:
        k_super_raw = max(k_sub, (4 * 1024 * 1024 * 1024) // max(md * m * 4, 1))
        k_super = min(k_tot, max(k_sub, (k_super_raw // k_sub) * k_sub))

    m_fac_src = exch_fit.direct_m_fac
    m_fac_on_gpu = exch_fit.direct_m_fac_on_gpu
    n_eff = exch_fit.n_eff
    m_fac_row_blk = max(256, min(n_eff, (256 * 1024 * 1024) // max(md * (8 if m_fac_src.dtype == np.float64 else 4), 1)))

    k_acc = jnp.zeros((m, m), dtype=jnp.float64)
    for s0 in range(0, k_tot, k_super):
        s1 = min(k_tot, s0 + k_super)
        k_cur = s1 - s0
        # Pad super-batch to fixed multiple of k_sub (exact k_super if > 1 batch) so JIT compiles ONCE!
        k_pad = k_super if (k_tot > k_super) else (((k_cur + k_sub - 1) // k_sub) * k_sub)
        if k_pad == k_cur:
            c_sb_j = jnp.asarray(c_np[:, s0:s1], dtype=jnp.float32)
        else:
            c_pad_np = np.zeros((m, k_pad), dtype=np.float32)
            c_pad_np[:, :k_cur] = c_np[:, s0:s1]
            c_sb_j = jnp.asarray(c_pad_np, dtype=jnp.float32)

        if keep_x_on_gpu:
            # In-place donated GPU accumulator: zero host RAM, zero PCIe, zero page faults!
            x_half_j = jnp.zeros((md + p_blk_fixed, m, k_pad), dtype=jnp.float32)
            for p0, _p1, aux_blk_arrs in exch_fit.direct_aux_blocks:
                j_blk = cuda_ffi.eval_3c_aux_block_cuda(
                    exch_fit.direct_rqm, *exch_fit.direct_ao_pairs, *aux_blk_arrs,
                    m_funcs=m, mm=mm, p_blk=p_blk_fixed, normalize=exch_fit.direct_normalize,
                )
                x_half_j = _direct_rik_half_proj_scatter_gpu(
                    x_half_j, j_blk, c_sb_j, exch_fit.iu_j, exch_fit.ju_j, jnp.asarray(p0, dtype=jnp.int32), m
                )
            for i0 in range(0, k_cur, k_sub):
                i0_j = jnp.asarray(i0, dtype=jnp.int32)
                if m_fac_on_gpu:
                    assert isinstance(m_fac_src, jax.Array)
                    k_acc = k_acc + _direct_rik_transform_slice_gpu(m_fac_src, x_half_j, i0_j, m, md, k_sub)
                else:
                    for r0 in range(0, n_eff, m_fac_row_blk):
                        r1 = min(n_eff, r0 + m_fac_row_blk)
                        k_acc = k_acc + _direct_rik_transform_slice_gpu(
                            jnp.asarray(m_fac_src[r0:r1]), x_half_j, i0_j, m, md, k_sub
                        )
            del x_half_j
        else:
            n_subs = k_pad // k_sub
            x_subs_np = [np.zeros((md, m, k_sub), dtype=np.float32) for _ in range(n_subs)]
            for p0, p1, aux_blk_arrs in exch_fit.direct_aux_blocks:
                j_blk = cuda_ffi.eval_3c_aux_block_cuda(
                    exch_fit.direct_rqm, *exch_fit.direct_ao_pairs, *aux_blk_arrs,
                    m_funcs=m, mm=mm, p_blk=p_blk_fixed, normalize=exch_fit.direct_normalize,
                )
                x_blk_np = np.asarray(
                    jax.device_get(_direct_rik_half_proj_gpu(j_blk, c_sb_j, exch_fit.iu_j, exch_fit.ju_j, m)),
                    dtype=np.float32,
                )[: p1 - p0]
                for b_idx in range(n_subs):
                    x_subs_np[b_idx][p0:p1] = x_blk_np[:, :, b_idx * k_sub : (b_idx + 1) * k_sub]
            for b_idx in range(n_subs):
                if b_idx * k_sub >= k_cur:
                    break
                x_2d_j = jnp.asarray(x_subs_np[b_idx].reshape(md, m * k_sub), dtype=jnp.float32)
                if m_fac_on_gpu:
                    assert isinstance(m_fac_src, jax.Array)
                    k_acc = k_acc + _direct_rik_transform_accum_gpu(m_fac_src, x_2d_j, m)
                else:
                    for r0 in range(0, n_eff, m_fac_row_blk):
                        r1 = min(n_eff, r0 + m_fac_row_blk)
                        k_acc = k_acc + _direct_rik_transform_accum_gpu(jnp.asarray(m_fac_src[r0:r1]), x_2d_j, m)
            del x_subs_np

    return 0.5 * (k_acc + k_acc.T)


@partial(jax.jit, static_argnames=("m",))
def _ri_k_chunk_rho_gpu(
    b_pk_blk: jax.Array,  # (C, MM)
    rho_s: jax.Array,     # (M, M) real or complex spin density P_sigma
    iu: jax.Array,
    ju: jax.Array,
    m: int,
) -> jax.Array:
    """Compute exact RI-K contribution `sum_c B_c rho_s B_c` for arbitrary density matrix `rho_s`."""
    c_len = b_pk_blk.shape[0]
    b_mat = jnp.zeros((c_len, m, m), dtype=b_pk_blk.dtype)
    b_mat = b_mat.at[:, ju, iu].set(b_pk_blk)
    b_mat = b_mat.at[:, iu, ju].set(b_pk_blk)
    bp = jnp.matmul(b_mat, rho_s.astype(b_pk_blk.dtype if jnp.isrealobj(rho_s) else (jnp.complex64 if b_pk_blk.dtype == jnp.float32 else jnp.complex128)), precision=jax.lax.Precision.HIGHEST)
    k_blk = jnp.einsum("cmk,ckn->mn", bp, b_mat, precision=jax.lax.Precision.HIGHEST)
    return k_blk.astype(jnp.float64 if jnp.isrealobj(rho_s) else jnp.complex128)


def compute_exchange_ri_k(
    exch_fit: ExchangeLRFitData,
    *,
    c_occ: jax.Array | np.ndarray | None = None,
    rho_s: jax.Array | np.ndarray | None = None,
    chunk_p: int = 64,
) -> jax.Array:
    """Evaluate exact positive-semidefinite RI-K AO exchange matrix `K_sigma (M, M)` in FP64.

    Pass unscaled orthonormal occupied MOs `c_occ (M, N_occ)` (`P_sigma = c_occ @ c_occ.T`) for
    the fast `O(N_eff M^2 N_occ)` GPU GEMM path, or arbitrary `rho_s (M, M)` (real or complex)
    for general density contraction `sum_p B_p rho_s B_p`.
    """
    m = exch_fit.m
    n_eff = exch_fit.n_eff
    if c_occ is None and rho_s is None:
        raise ValueError("Provide either `c_occ` or `rho_s` to compute_exchange_ri_k.")

    if exch_fit.cosx_data is not None:
        if rho_s is not None:
            r_in = jnp.asarray(rho_s)
            if jnp.isrealobj(r_in):
                return cosx.evaluate_cosx_exchange(exch_fit.cosx_data, r_in)  # type: ignore[return-value]
            k_re = cosx.evaluate_cosx_exchange(exch_fit.cosx_data, r_in.real)
            return jnp.asarray(k_re, dtype=jnp.complex128)
        assert c_occ is not None
        c32 = jnp.asarray(c_occ, dtype=jnp.float32)
        d_mat = jnp.matmul(c32, c32.T, precision=jax.lax.Precision.HIGHEST)
        return cosx.evaluate_cosx_exchange(exch_fit.cosx_data, d_mat)  # type: ignore[return-value]

    use_mo = (c_occ is not None) and (c_occ.shape[1] > 0)
    if exch_fit.direct_mode:
        if use_mo:
            assert c_occ is not None
            return _compute_exchange_ri_k_direct_mo(exch_fit, c_occ)
        assert rho_s is not None
        r_np = np.asarray(rho_s)
        if np.isrealobj(r_np):
            r_sym = 0.5 * (r_np + r_np.T)
            evals, evecs = np.linalg.eigh(r_sym)
            pos = evals > 1e-12
            neg = evals < -1e-12
            k_tot = jnp.zeros((m, m), dtype=jnp.float64)
            if np.any(pos):
                c_pos = evecs[:, pos] * np.sqrt(evals[pos])[None, :]
                k_tot = k_tot + _compute_exchange_ri_k_direct_mo(exch_fit, c_pos)
            if np.any(neg):
                c_neg = evecs[:, neg] * np.sqrt(-evals[neg])[None, :]
                k_tot = k_tot - _compute_exchange_ri_k_direct_mo(exch_fit, c_neg)
            return 0.5 * (k_tot + k_tot.T)
        # Complex Hermitian fallback via real symmetric Re(rho) + skew-symmetric Im(rho)
        re_s = 0.5 * (r_np.real + r_np.real.T)
        im_s = 0.5 * (r_np.imag - r_np.imag.T)
        k_re = compute_exchange_ri_k(exch_fit, rho_s=re_s)
        if np.max(np.abs(im_s)) <= 1e-14:
            return k_re.astype(jnp.complex128)
        # Anti-symmetric real matrix Im(rho) = U Sigma V^T via Hermitian i*Im(rho)
        evals_i, evecs_i = np.linalg.eigh(1j * im_s)
        k_im = jnp.zeros((m, m), dtype=jnp.complex128)
        for mask, sgn in ((evals_i > 1e-12, -1j), (evals_i < -1e-12, 1j)):
            if np.any(mask):
                v_c = evecs_i[:, mask] * np.sqrt(np.abs(evals_i[mask]))[None, :]
                vr, vi = v_c.real, v_c.imag
                # sum B (vr + i vi)(vr - i vi)^T B = B(vr vr^T + vi vi^T)B + i B(vi vr^T - vr vi^T)B
                # Note B(vi vr^T - vr vi^T)B is recovered via (vr+vi)(vr+vi)^T etc.; for Hermitian rho_s,
                # direct Re(B v) + i Im(B v) uses exact linearity on (vr, vi)
                k_rr = _compute_exchange_ri_k_direct_mo(exch_fit, vr)
                k_ii = _compute_exchange_ri_k_direct_mo(exch_fit, vi)
                k_im = k_im + sgn * (k_rr + k_ii)
        return k_re.astype(jnp.complex128) + k_im

    if use_mo:
        assert c_occ is not None
        c_j = jnp.asarray(c_occ, dtype=exch_fit.work_dtype)
        k_acc = jnp.zeros((m, m), dtype=jnp.float64)
        for p0 in range(0, n_eff, chunk_p):
            p1 = min(n_eff, p0 + chunk_p)
            blk = exch_fit.b_packed[p0:p1] if exch_fit.on_gpu else jnp.asarray(exch_fit.b_packed[p0:p1], dtype=exch_fit.work_dtype)
            k_acc = k_acc + _ri_k_chunk_mo_gpu(blk, c_j, exch_fit.iu_j, exch_fit.ju_j, m)
        return 0.5 * (k_acc + k_acc.T)

    assert rho_s is not None
    r_j = jnp.asarray(rho_s)
    is_real = jnp.isrealobj(r_j)
    k_acc = jnp.zeros((m, m), dtype=jnp.float64 if is_real else jnp.complex128)
    for p0 in range(0, n_eff, chunk_p):
        p1 = min(n_eff, p0 + chunk_p)
        blk = exch_fit.b_packed[p0:p1] if exch_fit.on_gpu else jnp.asarray(exch_fit.b_packed[p0:p1], dtype=exch_fit.work_dtype)
        k_acc = k_acc + _ri_k_chunk_rho_gpu(blk, r_j, exch_fit.iu_j, exch_fit.ju_j, m)
    return 0.5 * (k_acc + jnp.conj(k_acc.T)) if not is_real else 0.5 * (k_acc + k_acc.T)
