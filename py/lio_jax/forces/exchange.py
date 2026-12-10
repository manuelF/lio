"""Analytical nuclear gradients for exact and range-separated RI-K exchange."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_factor
from scipy.linalg import solve_triangular as sp_solve_triangular

from lio_jax.backends import cuda_ffi
from lio_jax.core.basis import BasisSetData
from lio_jax.core.constants import ANG_DEG, CARTESIAN_POWERS, PI5
from lio_jax.forces.density import deriv_hermite_e_bra
from lio_jax.forces.nonxc import grad_2c_metric_np, grad_3c_analytic_np
from lio_jax.integrals.coulomb_ri import (
    CoulombFitData,
    compute_two_center_metric_np,
    solve_g_metric,
)
from lio_jax.integrals.exchange_ri import ExchangeLRFitData, build_lr_exchange_fit_data
from lio_jax.integrals.hermite import (
    SHIFT_X_L2_TO_L3,
    SHIFT_X_L4_TO_L5,
    SHIFT_Y_L2_TO_L3,
    SHIFT_Y_L4_TO_L5,
    SHIFT_Z_L2_TO_L3,
    SHIFT_Z_L4_TO_L5,
    TUV_INDEX_L4,
    TUV_INDEX_L5,
    TUV_LIST_L2,
    TUV_LIST_L3,
    TUV_LIST_L4,
    TUV_LIST_L5,
    hermite_e_1d_np,
    hermite_e_single_center_1d_np,
    hermite_r_3d,
)
from lio_jax.integrals.one_electron import (
    build_aux_shell_blocks_cuda,
    build_screened_ao_pairs_cuda,
)
from lio_jax.integrals.shell_pairs import (
    comp_axial_scales,
    expand_shell_pair_primitives,
    extract_shell_pair_weights,
    proj_3c_vbv_chunk_gpu,
    shell_prims_by_l,
)

__all__ = ["compute_ri_k_forces"]


def _tuv_list_up_to(l_max: int) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (t, u, tot - t - u)
        for tot in range(l_max + 1)
        for t in range(tot + 1)
        for u in range(tot - t + 1)
    )


@partial(jax.jit, static_argnames=("l_max",))
def _hermite_r_scaled_rik_gpu(
    l_max: int,
    p_pos: jax.Array,   # (B, 3) float64
    p_exp: jax.Array,   # (B,) float64
    rc: jax.Array,      # (K_c, 3) float64
    gamma: jax.Array,   # (K_c,) float64
) -> jax.Array:
    """Compute `(N_tuv, B, K_c)` scaled Hermite Coulomb tensor ONCE per `(B, K_c)` tile for batched RI-K."""
    p_plus_g = p_exp[:, None] + gamma[None, :]
    eta = (p_exp[:, None] * gamma[None, :]) / p_plus_g
    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]
    r_tab = hermite_r_3d(l_max, eta, rx, ry, rz)
    inv_sqrt = 1.0 / jnp.sqrt(p_plus_g)
    tuv_all = _tuv_list_up_to(l_max)
    return jnp.stack([inv_sqrt * r_tab[k] for k in tuv_all], axis=0)


@partial(jax.jit, static_argnames=("l_ab_max", "l_c_max"))
def _contract_3c_rik_modes_gpu(
    l_ab_max: int,
    l_c_max: int,
    r_stack: jax.Array,    # (N_tuv, B, K_c) float64
    pref_b: jax.Array,     # (B,) float64
    q_e0: jax.Array,       # (B, R_m, q0_dim) float64
    q_dax: jax.Array,      # (B, R_m, qd_dim) float64
    q_day: jax.Array,      # (B, R_m, qd_dim) float64
    q_daz: jax.Array,      # (B, R_m, qd_dim) float64
    cc_over_g: jax.Array,  # (K_c,) float64
    q_ec: jax.Array,       # (K_c, R_m, q_c_dim) float64
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Contract precomputed Hermite tensor `r_stack` against `R_m` RI-K SVD modes via batched GPU GEMMs."""
    tuv_hi = TUV_LIST_L3 if l_ab_max == 2 else TUV_LIST_L5
    tuv_lo = TUV_LIST_L2 if l_ab_max == 2 else TUV_LIST_L4
    sh_x = SHIFT_X_L2_TO_L3 if l_ab_max == 2 else SHIFT_X_L4_TO_L5
    sh_y = SHIFT_Y_L2_TO_L3 if l_ab_max == 2 else SHIFT_Y_L4_TO_L5
    sh_z = SHIFT_Z_L2_TO_L3 if l_ab_max == 2 else SHIFT_Z_L4_TO_L5
    tuv_c_list = ((0, 0, 0),) if l_c_max == 0 else _tuv_list_up_to(2)
    tuv_all = _tuv_list_up_to(l_ab_max + l_c_max + 1)
    tuv_idx = {k: i for i, k in enumerate(tuv_all)}

    b_len, r_m, n_lo = q_e0.shape
    n_hi = len(tuv_hi)
    k_len = cc_over_g.shape[0]
    q0_flat = (q_e0 * pref_b[:, None, None]).transpose(2, 0, 1).reshape(n_lo * b_len, r_m)

    s_hi = jnp.zeros((b_len, r_m, n_hi), dtype=r_stack.dtype)
    grc_x = jnp.zeros((k_len,), dtype=r_stack.dtype)
    grc_y = jnp.zeros((k_len,), dtype=r_stack.dtype)
    grc_z = jnp.zeros((k_len,), dtype=r_stack.dtype)

    for c_idx, (tp, up, vp) in enumerate(tuv_c_list):
        wc_k = cc_over_g[:, None] * q_ec[:, :, c_idx]  # (K_c, R_m)
        idx_hi = jnp.asarray([tuv_idx[(t + tp, u + up, v + vp)] for (t, u, v) in tuv_hi], dtype=jnp.int32)
        r_hi = r_stack[idx_hi].reshape(n_hi * b_len, k_len)
        s_c = jnp.matmul(r_hi, wc_k, precision=jax.lax.Precision.HIGHEST).reshape(n_hi, b_len, r_m)
        s_hi = s_hi + s_c.transpose(1, 2, 0)

        idx_x = jnp.asarray([tuv_idx[(t + tp + 1, u + up, v + vp)] for (t, u, v) in tuv_lo], dtype=jnp.int32)
        idx_y = jnp.asarray([tuv_idx[(t + tp, u + up + 1, v + vp)] for (t, u, v) in tuv_lo], dtype=jnp.int32)
        idx_z = jnp.asarray([tuv_idx[(t + tp, u + up, v + vp + 1)] for (t, u, v) in tuv_lo], dtype=jnp.int32)

        gx_c = jnp.matmul(r_stack[idx_x].transpose(2, 0, 1).reshape(k_len, n_lo * b_len), q0_flat, precision=jax.lax.Precision.HIGHEST)
        gy_c = jnp.matmul(r_stack[idx_y].transpose(2, 0, 1).reshape(k_len, n_lo * b_len), q0_flat, precision=jax.lax.Precision.HIGHEST)
        gz_c = jnp.matmul(r_stack[idx_z].transpose(2, 0, 1).reshape(k_len, n_lo * b_len), q0_flat, precision=jax.lax.Precision.HIGHEST)
        grc_x = grc_x - jnp.sum(wc_k * gx_c, axis=-1)
        grc_y = grc_y - jnp.sum(wc_k * gy_c, axis=-1)
        grc_z = grc_z - jnp.sum(wc_k * gz_c, axis=-1)

    s_hi = s_hi * pref_b[:, None, None]
    gra = jnp.stack(
        [
            jnp.sum(q_dax * s_hi, axis=(1, 2)),
            jnp.sum(q_day * s_hi, axis=(1, 2)),
            jnp.sum(q_daz * s_hi, axis=(1, 2)),
        ],
        axis=-1,
    )
    grc_per_b = -jnp.stack(
        [
            jnp.sum(q_e0 * s_hi[:, :, jnp.asarray(sh_x)], axis=(1, 2)),
            jnp.sum(q_e0 * s_hi[:, :, jnp.asarray(sh_y)], axis=(1, 2)),
            jnp.sum(q_e0 * s_hi[:, :, jnp.asarray(sh_z)], axis=(1, 2)),
        ],
        axis=-1,
    )
    grb = -(gra + grc_per_b)
    grc = jnp.stack([grc_x, grc_y, grc_z], axis=-1)
    return gra.astype(jnp.float64), grb.astype(jnp.float64), grc.astype(jnp.float64)


@partial(jax.jit, static_argnames=("m", "k_occ"))
def _build_gamma_3c_block_gpu(
    c_sub: jax.Array,     # (p_blk, n_pairs) float64
    w_mat: jax.Array,     # (M, K) float64
    iu: jax.Array,        # (MM,) int32
    ju: jax.Array,        # (MM,) int32
    pi_idx: jax.Array,    # (n_pairs,) int32
    pj_idx: jax.Array,    # (n_pairs,) int32
    scale: jax.Array,     # scalar float64 (-spin_mult)
    m: int,
    k_occ: int,
) -> jax.Array:
    """Build packed 3-index RI-K pair density `gamma_3c (MM, p_blk)` (FP64) for one aux block."""
    p_len = c_sub.shape[0]
    c_full = jnp.zeros((p_len, k_occ, k_occ), dtype=jnp.float64)
    c_full = c_full.at[:, pi_idx, pj_idx].set(c_sub)
    c_full = c_full.at[:, pj_idx, pi_idx].set(c_sub)
    tmp = jnp.matmul(w_mat[None, :, :], c_full, precision=jax.lax.Precision.HIGHEST)
    g_dense = scale * jnp.matmul(tmp, w_mat.T[None, :, :], precision=jax.lax.Precision.HIGHEST)
    return g_dense[:, iu, ju].T


def compute_ri_k_forces(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    coulomb: CoulombFitData,
    rqm: np.ndarray,
    rho_a: np.ndarray,
    rho_b: np.ndarray | None,
    *,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
    rmax: float = 16.0,
    normalize: bool = True,
    use_gpu: bool | None = None,
    exch_full_fit: ExchangeLRFitData | None = None,
) -> np.ndarray:
    """Computes the exact analytical RI-K exchange nuclear gradient in FP64.

    Handles global hybrids (``hf_alpha > 0``) and range-separated hybrids
    (``hf_beta > 0, omega_rs > 0``) in the Coulomb metric, including both 3-center
    and 2-center metric derivative terms. Dispatches automatically between
    in-core 3c, matrix-free aux-blocked CUDA, and ``b_packed`` fallback paths.

    Args:
        ao_basis: Orbital basis set (``M`` functions).
        aux_basis: Auxiliary basis set (``Md`` functions).
        coulomb: Prebuilt ``CoulombFitData`` supplying ``G_J`` and 3c source.
        rqm: QM nuclear coordinates, shape ``(natom, 3)`` in Bohr.
        rho_a: Total closed-shell density ``(M, M)`` when ``rho_b is None``, or
            alpha spin density ``(M, M)`` when ``rho_b`` is supplied (standard
            AO convention, NOT off-diagonal doubled).
        rho_b: Optional beta spin density ``(M, M)`` for open-shell UKS.
        omega_rs: Range-separation parameter in ``Bohr^-1``.
        hf_alpha: Global exact-exchange fraction.
        hf_beta: Long-range exact-exchange fraction.
        rmax: Gaussian pair screening cutoff.
        normalize: Apply Cartesian axial normalization scales when True.
        use_gpu: Force GPU (True), CPU (False), or auto-select (None).
        exch_full_fit: Optional prebuilt ``ExchangeLRFitData`` to reuse GPU buffers.

    Returns:
        Nuclear gradient ``dE_x^{RI-K}/dR`` of shape ``(natom, 3)`` ``float64``
        in ``Ha/Bohr`` using the ``+dE/dR`` sign convention.
    """
    natom = rqm.shape[0]
    if hf_alpha == 0.0 and hf_beta == 0.0:
        return np.zeros((natom, 3), dtype=np.float64)

    m = ao_basis.num_functions
    md = aux_basis.num_functions
    mm = (m * (m + 1)) // 2
    iu, ju = np.triu_indices(m)
    has_gpu = cuda_ffi.cuda_ffi_available()
    use_cuda_rik = (ao_basis.max_l <= 2) and (aux_basis.max_l <= 2) and has_gpu and (use_gpu is not False)
    use_direct_cuda_proj = (
        (coulomb.direct is not None)
        and use_cuda_rik
        and (
            exch_full_fit is None
            or getattr(exch_full_fit, "direct_mode", False)
            or float(getattr(exch_full_fit, "omega", -1.0)) != 0.0
        )
    )

    # Assemble 3c source: in-core J_3c (Md, MM), direct aux-blocked CUDA (zero 16 GB b_packed!), or fallback b_packed
    j3c: np.ndarray | None = None
    l_j_direct: np.ndarray | None = None
    b_src_direct: np.ndarray | jax.Array | None = None
    rqm_j_shared: jax.Array | None = None
    ao_pairs_shared: tuple[
        jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
        jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
    ] | None = None
    aux_blocks_shared: tuple[
        tuple[int, int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]], ...
    ] | None = None
    p_blk_shared: int = 0
    if coulomb.direct is None:
        j3c = np.zeros((md, mm), dtype=np.float64)
        if coulomb.kkind_d.shape[0] > 0:
            j3c[:, np.asarray(coulomb.kkind_d)] += np.asarray(coulomb.cool_d, dtype=np.float64)
        if coulomb.kkind_s.shape[0] > 0:
            j3c[:, np.asarray(coulomb.kkind_s)] += np.asarray(coulomb.cool_s, dtype=np.float64)
    elif use_direct_cuda_proj:
        max_p_frc = min(
            md,
            max(16, (256 * 1024 * 1024) // max(1, mm * 8)),
            max(16, (512 * 1024 * 1024) // max(1, m * m * 8)),
        )
        if (
            exch_full_fit is not None
            and getattr(exch_full_fit, "direct_mode", False)
            and exch_full_fit.direct_ao_pairs is not None
            and exch_full_fit.direct_aux_blocks is not None
            and exch_full_fit.direct_p_blk <= max_p_frc
        ):
            rqm_j_shared = exch_full_fit.direct_rqm
            ao_pairs_shared = exch_full_fit.direct_ao_pairs
            aux_blocks_shared = exch_full_fit.direct_aux_blocks
            p_blk_shared = exch_full_fit.direct_p_blk
        else:
            rqm_j_shared = jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64)
            ao_pairs_shared = build_screened_ao_pairs_cuda(ao_basis, rqm, rmax=rmax)
            aux_blocks_shared, p_blk_shared = build_aux_shell_blocks_cuda(aux_basis, max_p_frc)
    else:
        if exch_full_fit is None or float(getattr(exch_full_fit, "omega", -1.0)) != 0.0:
            exch_full_fit = build_lr_exchange_fit_data(
                ao_basis, aux_basis, rqm, omega=0.0, coulomb_reuse=coulomb, rmax=rmax, normalize=normalize
            )
        b_src_direct = exch_full_fit.b_packed
        if coulomb.use_cholesky_g:
            l_j_direct = np.tril(
                np.asarray(coulomb.g_cho_cpu[0] if coulomb.g_cho_cpu is not None else coulomb.g_mat, dtype=np.float64)
            )
        else:
            g_j = np.asarray(coulomb.g_mat, dtype=np.float64)
            g_j = 0.5 * (g_j + g_j.T)
            l_j_direct = np.tril(cho_factor(g_j, lower=True, check_finite=False)[0])

    # Build 2c metric W_lr if range-separated
    w_lr = (
        compute_two_center_metric_np(aux_basis, rqm, normalize=normalize, omega=omega_rs)
        if (hf_beta > 0.0 and omega_rs > 0.0)
        else None
    )

    g_cho_gpu_f64: tuple[jax.Array, bool] | None = None
    if has_gpu and coulomb.use_cholesky_g and (md * md * 8 <= 512 * 1024 * 1024):
        if coulomb.g_cho_cpu is not None:
            g_cho_gpu_f64 = (
                jnp.asarray(np.asarray(coulomb.g_cho_cpu[0], dtype=np.float64), dtype=jnp.float64),
                bool(coulomb.g_cho_cpu[1]),
            )
        else:
            g_cho_gpu_f64 = (jnp.asarray(coulomb.g_mat, dtype=jnp.float64), True)

    def _solve_gj(rhs_md_k: np.ndarray) -> np.ndarray:
        n_cols = rhs_md_k.shape[1]
        if g_cho_gpu_f64 is not None and (n_cols > 512):
            l_gpu, is_lower = g_cho_gpu_f64
            out = np.empty_like(rhs_md_k, dtype=np.float64)
            c_blk = 4096
            for c0 in range(0, n_cols, c_blk):
                c1 = min(n_cols, c0 + c_blk)
                rhs_j = jnp.asarray(rhs_md_k[:, c0:c1], dtype=jnp.float64)
                out[:, c0:c1] = np.asarray(
                    jax.device_get(jax.scipy.linalg.cho_solve((l_gpu, is_lower), rhs_j)),
                    dtype=np.float64,
                )
            return out
        if n_cols <= 4096 or coulomb.g_cho_cpu is not None:
            return np.asarray(solve_g_metric(coulomb, jnp.asarray(rhs_md_k, dtype=jnp.float64)), dtype=np.float64)
        out = np.empty_like(rhs_md_k, dtype=np.float64)
        for c0 in range(0, n_cols, 4096):
            c1 = min(n_cols, c0 + 4096)
            out[:, c0:c1] = np.asarray(
                solve_g_metric(coulomb, jnp.asarray(rhs_md_k[:, c0:c1], dtype=jnp.float64)),
                dtype=np.float64,
            )
        return out

    def _accum_gram_f64(acc: np.ndarray, a_mat: np.ndarray, b_mat: np.ndarray, w_vec: np.ndarray) -> None:
        n_cols = a_mat.shape[1]
        if has_gpu and (md * n_cols > 4_000_000):
            g_acc = jnp.zeros((md, md), dtype=jnp.float64)
            c_blk = 4096
            for c0 in range(0, n_cols, c_blk):
                c1 = min(n_cols, c0 + c_blk)
                a_j = jnp.asarray(a_mat[:, c0:c1], dtype=jnp.float64) * jnp.asarray(w_vec[c0:c1], dtype=jnp.float64)[None, :]
                b_j = jnp.asarray(b_mat[:, c0:c1], dtype=jnp.float64)
                g_acc = g_acc + jnp.matmul(a_j, b_j.T, precision=jax.lax.Precision.HIGHEST)
            acc += np.asarray(jax.device_get(g_acc), dtype=np.float64)
        else:
            acc += (a_mat * w_vec[None, :]) @ b_mat.T

    # Decompose spin densities P_sigma = sum_i n_i v_i v_i^T (exact for ground & excited densities!)
    spins = [(0.5 * rho_a, 2.0)] if rho_b is None else [(rho_a, 1.0), (rho_b, 1.0)]
    gamma_cc = np.zeros((md, md), dtype=np.float64)
    gamma_ct = np.zeros((md, md), dtype=np.float64)
    pair_mats: list[np.ndarray] = []
    pair_afs: list[np.ndarray] = []
    spin_rik_terms: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]] = []
    iu_j = jnp.asarray(iu, dtype=jnp.int32) if has_gpu else None
    ju_j = jnp.asarray(ju, dtype=jnp.int32) if has_gpu else None

    for p_sig, spin_mult in spins:
        p_sym = 0.5 * (p_sig + p_sig.T)
        evals, evecs = np.linalg.eigh(p_sym)
        keep = np.abs(evals) > 1e-12
        if not np.any(keep):
            continue
        n_v = evals[keep]
        v_mat = evecs[:, keep]  # (M, K)
        k_occ = v_mat.shape[1]

        # Build b_ij[P] = v_i^T J_3c[P] v_j (or B_ij = L_J^{-1} b_ij for direct-3c) for all i <= j
        pi_idx, pj_idx = np.triu_indices(k_occ)
        n_pairs = len(pi_idx)
        mult_pair = np.where(pi_idx == pj_idx, 1.0, 2.0)
        w_pair = spin_mult * mult_pair * n_v[pi_idx] * n_v[pj_idx]

        src_3c = j3c if j3c is not None else b_src_direct
        proj_ij = np.zeros((md, n_pairs), dtype=np.float64)
        blk_p = 64
        if use_direct_cuda_proj:
            assert iu_j is not None and ju_j is not None
            assert rqm_j_shared is not None and ao_pairs_shared is not None and aux_blocks_shared is not None
            v_j = jnp.asarray(v_mat, dtype=jnp.float64)
            pi_j = jnp.asarray(pi_idx, dtype=jnp.int32)
            pj_j = jnp.asarray(pj_idx, dtype=jnp.int32)
            for p0, p1, aux_blk_arrs in aux_blocks_shared:
                ck = p1 - p0
                j_blk = cuda_ffi.eval_3c_aux_block_cuda(
                    rqm_j_shared, *ao_pairs_shared, *aux_blk_arrs,
                    m_funcs=m, mm=mm, p_blk=p_blk_shared, normalize=normalize,
                )
                proj_blk = np.asarray(
                    jax.device_get(proj_3c_vbv_chunk_gpu(j_blk, v_j, iu_j, ju_j, pi_j, pj_j, m)),
                    dtype=np.float64,
                )
                proj_ij[p0:p1] = proj_blk[:ck]
        elif has_gpu and (md * mm > 50_000 or coulomb.direct is not None):
            assert iu_j is not None and ju_j is not None and src_3c is not None
            v_j = jnp.asarray(v_mat, dtype=jnp.float64)
            pi_j = jnp.asarray(pi_idx, dtype=jnp.int32)
            pj_j = jnp.asarray(pj_idx, dtype=jnp.int32)
            src_dt = jnp.float32 if np.dtype(src_3c.dtype) == np.float32 else jnp.float64
            for p0 in range(0, md, blk_p):
                p1 = min(md, p0 + blk_p)
                ck = p1 - p0
                blk_slice = src_3c[p0:p1]
                if ck == blk_p:
                    j_blk = jnp.asarray(blk_slice, dtype=src_dt)
                else:
                    pad_np = np.zeros((blk_p, mm), dtype=np.float32 if src_dt == jnp.float32 else np.float64)
                    pad_np[:ck] = np.asarray(blk_slice)
                    j_blk = jnp.asarray(pad_np, dtype=src_dt)
                proj_blk = np.asarray(
                    jax.device_get(proj_3c_vbv_chunk_gpu(j_blk, v_j, iu_j, ju_j, pi_j, pj_j, m)),
                    dtype=np.float64,
                )
                proj_ij[p0:p1] = proj_blk[:ck]
        else:
            assert src_3c is not None
            for p0 in range(0, md, blk_p):
                p1 = min(md, p0 + blk_p)
                ck = p1 - p0
                mat_ao = np.zeros((ck, m, m), dtype=np.float64)
                blk = np.asarray(src_3c[p0:p1], dtype=np.float64)
                mat_ao[:, ju, iu] = blk
                mat_ao[:, iu, ju] = blk
                bv = np.matmul(mat_ao, v_mat)                 # (ck, M, K)
                vbv = np.matmul(v_mat.T[None, :, :], bv)      # (ck, K, K)
                proj_ij[p0:p1] = vbv[:, pi_idx, pj_idx]

        if j3c is not None or use_direct_cuda_proj:
            c_ij = _solve_gj(proj_ij)  # (Md, n_pairs)
        else:
            assert l_j_direct is not None
            c_ij = sp_solve_triangular(l_j_direct, proj_ij, lower=True, trans="T", check_finite=False)
        del proj_ij

        _accum_gram_f64(gamma_cc, c_ij, c_ij, w_pair)

        c_tilde_tot = float(hf_alpha) * c_ij
        if w_lr is not None and hf_beta > 0.0:
            c_tilde_lr = _solve_gj(w_lr @ c_ij)
            _accum_gram_f64(gamma_ct, c_ij, c_tilde_lr, w_pair)
            c_tilde_tot = c_tilde_tot + float(hf_beta) * c_tilde_lr
            del c_tilde_lr
        del c_ij

        if use_cuda_rik:
            spin_rik_terms.append(
                (
                    (v_mat * n_v[None, :]).astype(np.float64),
                    pi_idx.astype(np.int32),
                    pj_idx.astype(np.int32),
                    float(spin_mult),
                    c_tilde_tot,
                )
            )
        else:
            # Compress exact rank-1 terms via thin SVD on `(Md, n_pairs)` BEFORE forming (M, M) matrices
            # (avoids allocating O(n_pairs * M^2) RAM on large systems while preserving exact 1e-15 parity!)
            af_spin = -c_tilde_tot * w_pair[None, :]  # (Md, n_pairs)
            del c_tilde_tot
            u_s, s_v, vt_s = np.linalg.svd(af_spin, full_matrices=False)
            keep_s = s_v > (1e-11 * float(s_v[0])) if s_v.size > 0 else np.zeros((0,), dtype=bool)
            for r_idx in np.where(keep_s)[0]:
                w_r = s_v[r_idx] * vt_s[r_idx]
                m_sym = np.zeros((k_occ, k_occ), dtype=np.float64)
                m_sym[pi_idx, pj_idx] = 0.5 * w_r
                m_sym = m_sym + m_sym.T
                pair_mats.append(v_mat @ m_sym @ v_mat.T)
                pair_afs.append(u_s[:, r_idx])

    aux_grps = shell_prims_by_l(aux_basis, rqm)
    grad = np.zeros((natom, 3), dtype=np.float64)

    # 1. Exact 2-center metric gradients (G_J and W_lr)
    m2c_g = 0.5 * float(hf_alpha) * gamma_cc + 0.5 * float(hf_beta) * (gamma_ct + gamma_ct.T)
    grad += grad_2c_metric_np(aux_grps, m2c_g, natom, normalize=normalize, omega=0.0)
    if w_lr is not None and hf_beta > 0.0:
        m2c_w = -0.5 * float(hf_beta) * gamma_cc
        grad += grad_2c_metric_np(aux_grps, m2c_w, natom, normalize=normalize, omega=omega_rs)

    # 2. Exact 3-center gradient sum_{mu,nu,P} Gamma[mu,nu,P] d(mu nu | 1/r | P)/dR
    if use_cuda_rik:
        if not spin_rik_terms:
            return grad
        assert iu_j is not None and ju_j is not None

        if ao_pairs_shared is None or aux_blocks_shared is None or rqm_j_shared is None:
            max_p = min(
                md,
                max(16, (256 * 1024 * 1024) // max(1, mm * 8)),
                max(16, (512 * 1024 * 1024) // max(1, m * m * 8)),
            )
            rqm_j_shared = jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64)
            ao_pairs_shared = build_screened_ao_pairs_cuda(ao_basis, rqm, rmax=rmax)
            aux_blocks_shared, p_blk_shared = build_aux_shell_blocks_cuda(aux_basis, max_p)

        if ao_pairs_shared[0].shape[0] == 0:
            return grad

        p_blk_fixed = p_blk_shared
        spin_gpu_prep = [
            (
                jnp.asarray(w_mat_f64, dtype=jnp.float64),
                jnp.asarray(pi_s, dtype=jnp.int32),
                jnp.asarray(pj_s, dtype=jnp.int32),
                jnp.asarray(-s_mult, dtype=jnp.float64),
                w_mat_f64.shape[1],
                c_t_f64,
            )
            for (w_mat_f64, pi_s, pj_s, s_mult, c_t_f64) in spin_rik_terms
        ]

        grad_3c_acc = jnp.zeros((natom, 3), dtype=jnp.float64)
        for p0, p1, aux_blk_arrs in aux_blocks_shared:
            cur_p = p1 - p0
            gamma_blk = jnp.zeros((mm, p_blk_fixed), dtype=jnp.float64)
            for w_j, pi_j, pj_j, scale_j, k_occ_s, c_t_f64 in spin_gpu_prep:
                if cur_p == p_blk_fixed:
                    c_sub_j = jnp.asarray(c_t_f64[p0:p1], dtype=jnp.float64)
                else:
                    c_pad = np.zeros((p_blk_fixed, c_t_f64.shape[1]), dtype=jnp.float64)
                    c_pad[:cur_p] = c_t_f64[p0:p1]
                    c_sub_j = jnp.asarray(c_pad, dtype=jnp.float64)
                gamma_blk = gamma_blk + _build_gamma_3c_block_gpu(
                    c_sub_j, w_j, iu_j, ju_j, pi_j, pj_j, scale_j, m, k_occ_s
                )

            g_blk = cuda_ffi.eval_rik_3c_forces_cuda(
                rqm_j_shared,
                *ao_pairs_shared,
                *aux_blk_arrs,
                gamma_blk,
                m_funcs=m,
                normalize=normalize,
                rmax=rmax,
            )
            grad_3c_acc = grad_3c_acc + g_blk

        grad += np.asarray(jax.device_get(grad_3c_acc), dtype=np.float64)
        return grad

    if not pair_mats:
        return grad

    # Final thin SVD across alpha+beta modes if open-shell produced > md modes
    af_mat = np.stack(pair_afs, axis=0)  # (K_modes, Md)
    p_stack = np.stack(pair_mats, axis=0)  # (K_modes, M, M)
    if af_mat.shape[0] > md:
        u_s, s_v, vt_s = np.linalg.svd(af_mat, full_matrices=False)
        keep_s = s_v > (1e-11 * float(s_v[0])) if s_v.size > 0 else np.zeros((0,), dtype=bool)
        if np.any(keep_s):
            w_u = u_s[:, keep_s] * s_v[None, keep_s]  # (K_modes, R_svd)
            p_stack = np.tensordot(w_u.T, p_stack, axes=([1], [0]))  # (R_svd, M, M)
            af_mat = vt_s[keep_s]  # (R_svd, Md)
        else:
            return grad

    ao_grps = shell_prims_by_l(ao_basis, rqm)
    diff_at = rqm[:, None, :] - rqm[None, :, :]
    d2_at = np.sum(diff_at * diff_at, axis=-1)
    atmin = ao_basis.atmin
    mu_at = (atmin[:, None] * atmin[None, :]) / (atmin[:, None] + atmin[None, :])
    neighbor_atoms = (mu_at * d2_at) < rmax

    n_modes = af_mat.shape[0]
    run_gpu = (
        (((m * md > 10_000) or (n_modes > 16)) and ao_basis.max_l <= 2 and aux_basis.max_l <= 2)
        if use_gpu is None
        else (bool(use_gpu) and ao_basis.max_l <= 2 and aux_basis.max_l <= 2)
    )

    if not run_gpu:
        for k_m in range(n_modes):
            p_k = p_stack[k_m]
            af_k = af_mat[k_m]
            aux_c_np = {}
            for l_c in range(aux_basis.max_l + 1):
                gc = aux_grps[l_c]
                if gc["num_shells"] > 0:
                    deg_c = ANG_DEG[l_c]
                    c0 = int(gc["shell_func_start"][0])
                    af_sh = af_k[c0 : c0 + gc["num_shells"] * deg_c].reshape(gc["num_shells"], deg_c)
                    aux_c_np[l_c] = (
                        gc["shell_atom"][gc["prim_local_sh"]],
                        gc["prim_pos"],
                        gc["prim_exp"],
                        gc["prim_coef"],
                        af_sh[gc["prim_local_sh"]],
                    )
            for l_a in range(ao_basis.max_l + 1):
                for l_b in range(l_a + 1):
                    ga, gb = ao_grps[l_a], ao_grps[l_b]
                    if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                        continue
                    same_l = l_a == l_b
                    na, nb = ga["num_shells"], gb["num_shells"]
                    ia, ib = (
                        np.tril_indices(na)
                        if same_l
                        else tuple(x.ravel() for x in np.meshgrid(np.arange(na), np.arange(nb), indexing="ij"))
                    )
                    keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
                    allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
                    if len(allowed_sp) == 0:
                        continue
                    pa_idx, pb_idx, sp_id, sh_a, sh_b = expand_shell_pair_primitives(
                        ga, gb, same_l, allowed_shell_pairs=allowed_sp
                    )
                    ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
                    al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
                    ca_all, cb_all = ga["prim_coef"][pa_idx], gb["prim_coef"][pb_idx]
                    rab = ra_all - rb_all
                    rexp = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
                    sel = np.where(rexp < rmax)[0]
                    if len(sel) == 0:
                        continue
                    deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                    p_sp = extract_shell_pair_weights(
                        p_k, sh_a, sh_b, ga["shell_func_start"][sh_a], gb["shell_func_start"][sh_b], deg_a, deg_b, same_l
                    )
                    at_a_s = ga["shell_atom"][sh_a][sp_id[sel]]
                    at_b_s = gb["shell_atom"][sh_b][sp_id[sel]]
                    p_s = p_sp[sp_id[sel]]
                    for l_c, (at_c, rc_c, gam_c, cc_c, af_c) in aux_c_np.items():
                        gra_3, grb_3, grc_3 = grad_3c_analytic_np(
                            l_a, l_b, l_c, normalize,
                            ra_all[sel], rb_all[sel], al_all[sel], be_all[sel], ca_all[sel], cb_all[sel],
                            p_s, rc_c, gam_c, cc_c, af_c,
                        )
                        np.add.at(grad, at_a_s, gra_3)
                        np.add.at(grad, at_b_s, grb_3)
                        np.add.at(grad, at_c, grc_3)
        return grad

    # GPU-batched multi-mode Hermite 3c RI-K forces: evaluates `hermite_r_3d` ONCE per `(B_blk, K_blk)` tile!
    tuv_c_idx = {k: i for i, k in enumerate(_tuv_list_up_to(2))}
    r_blk = 64
    k_blk = 256
    b_blk = 256

    aux_by_bucket: dict[int, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = {
        0: ([], [], [], [], []),
        2: ([], [], [], [], []),
    }
    for l_c in (0, 1, 2):
        gc = aux_grps[l_c]
        if gc["num_shells"] == 0:
            continue
        deg_c = ANG_DEG[l_c]
        c0 = int(gc["shell_func_start"][0])
        gam_p = gc["prim_exp"]
        n_pc = len(gam_p)
        ec_p = hermite_e_single_center_1d_np(l_c, 0.5 / gam_p)
        scales_c = comp_axial_scales(l_c, normalize)
        b_key = 0 if l_c == 0 else 2
        q_dim_c = 1 if b_key == 0 else 10
        herm_c = np.zeros((n_pc, deg_c, q_dim_c), dtype=np.float64)
        for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[l_c]):
            sc = scales_c[idx_c]
            for tp in range(kx + 1):
                ectp = ec_p.get((kx, tp))
                if ectp is None:
                    continue
                for up in range(ky + 1):
                    ecup = ec_p.get((ky, up))
                    if ecup is None:
                        continue
                    for vp in range(kz + 1):
                        ecvp = ec_p.get((kz, vp))
                        if ecvp is None:
                            continue
                        sign = -1.0 if ((tp + up + vp) & 1) else 1.0
                        herm_c[:, idx_c, tuv_c_idx[(tp, up, vp)]] += sign * sc * ectp * ecup * ecvp
        af_sh_all = af_mat[:, c0 : c0 + gc["num_shells"] * deg_c].reshape(n_modes, gc["num_shells"], deg_c)
        af_prim_all = af_sh_all[:, gc["prim_local_sh"], :]  # (n_modes, n_pc, deg_c)
        q_ec_all = np.einsum("mkd,kdq->kmq", af_prim_all, herm_c)  # (n_pc, n_modes, q_dim_c)
        rl, gl, cl, al_c, ql = aux_by_bucket[b_key]
        rl.append(gc["prim_pos"])
        gl.append(gam_p)
        cl.append(gc["prim_coef"])
        al_c.append(gc["shell_atom"][gc["prim_local_sh"]])
        ql.append(q_ec_all)

    aux_chunks = []
    atc_parts: list[np.ndarray] = []
    for l_c_max in (0, 2):
        rl, gl, cl, al_c, ql = aux_by_bucket[l_c_max]
        if not rl:
            continue
        rc_b = np.concatenate(rl, axis=0)
        gam_b = np.concatenate(gl, axis=0)
        cc_b = np.concatenate(cl, axis=0)
        atc_b = np.concatenate(al_c, axis=0)
        qec_b = np.concatenate(ql, axis=0)  # (K_tot_b, n_modes, q_dim_c)
        atc_parts.append(atc_b)
        q_dim_c = 1 if l_c_max == 0 else 10
        k_tot_b = len(gam_b)
        for k0 in range(0, k_tot_b, k_blk):
            k1 = min(k0 + k_blk, k_tot_b)
            cur_k = k1 - k0
            rc_p = np.zeros((k_blk, 3), dtype=np.float64)
            rc_p[:cur_k] = rc_b[k0:k1]
            gm_p = np.ones(k_blk, dtype=np.float64)
            gm_p[:cur_k] = gam_b[k0:k1]
            cc_p = np.zeros(k_blk, dtype=np.float64)
            cc_p[:cur_k] = cc_b[k0:k1]
            cc_g_j = jnp.asarray(cc_p / gm_p, dtype=jnp.float64)
            qec_mode_chunks = []
            for m0 in range(0, n_modes, r_blk):
                m1 = min(m0 + r_blk, n_modes)
                cm = m1 - m0
                qp = np.zeros((k_blk, r_blk, q_dim_c), dtype=np.float64)
                qp[:cur_k, :cm] = qec_b[k0:k1, m0:m1]
                qec_mode_chunks.append(jnp.asarray(qp, dtype=jnp.float64))
            aux_chunks.append((l_c_max, cur_k, jnp.asarray(rc_p), jnp.asarray(gm_p), cc_g_j, qec_mode_chunks))

    if not aux_chunks:
        return grad
    atc_all_aux = np.concatenate(atc_parts, axis=0)
    dev_grc_accs = [jnp.zeros((k_blk, 3), dtype=jnp.float64) for _ in aux_chunks]

    for l_a in (0, 1, 2):
        for l_b in range(l_a + 1):
            ga, gb = ao_grps[l_a], ao_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            na, nb = ga["num_shells"], gb["num_shells"]
            ia, ib = (
                np.tril_indices(na)
                if same_l
                else tuple(x.ravel() for x in np.meshgrid(np.arange(na), np.arange(nb), indexing="ij"))
            )
            keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
            allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
            if len(allowed_sp) == 0:
                continue
            pa_idx, pb_idx, sp_id, sh_a, sh_b = expand_shell_pair_primitives(
                ga, gb, same_l, allowed_shell_pairs=allowed_sp
            )
            ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
            al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
            ca_all, cb_all = ga["prim_coef"][pa_idx], gb["prim_coef"][pb_idx]
            rab = ra_all - rb_all
            rexp = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
            sel = np.where(rexp < rmax)[0]
            if len(sel) == 0:
                continue

            l_ab_max = 2 if (l_a + l_b <= 2) else 4
            q0_dim = 10 if l_ab_max == 2 else 35
            qd_dim = 20 if l_ab_max == 2 else 56
            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            dab = deg_a * deg_b
            scales_a = np.asarray(comp_axial_scales(l_a, normalize), dtype=np.float64)
            scales_b = np.asarray(comp_axial_scales(l_b, normalize), dtype=np.float64)
            fa_s = ga["shell_func_start"][sh_a]
            fb_s = gb["shell_func_start"][sh_b]
            sp_sel = sp_id[sel]
            at_a_s = ga["shell_atom"][sh_a][sp_sel]
            at_b_s = gb["shell_atom"][sh_b][sp_sel]
            ra_s, rb_s = ra_all[sel], rb_all[sel]
            al_s, be_s = al_all[sel], be_all[sel]
            ca_s, cb_s = ca_all[sel], cb_all[sel]

            # Extract shell-pair weights for all modes at once: `(n_sp, n_modes, deg_a, deg_b)`
            off_a = fa_s[:, None] + np.arange(deg_a, dtype=np.int32)[None, :]
            off_b = fb_s[:, None] + np.arange(deg_b, dtype=np.int32)[None, :]
            p_sp_all = p_stack[:, off_a[:, :, None], off_b[:, None, :]].transpose(1, 0, 2, 3)  # (n_sp, n_modes, da, db)
            if same_l:
                off_diag = (sh_a != sh_b).astype(np.float64)[:, None, None, None]
                p_sp_all = p_sp_all * (1.0 + off_diag)
            else:
                p_sp_all = 2.0 * p_sp_all
            scale_ab = (scales_a[:, None] * scales_b[None, :]).reshape(dab)
            p_sp_flat = p_sp_all.reshape(len(sh_a), n_modes, dab) * scale_ab[None, None, :]

            n_sel = len(sel)
            ga_out = np.zeros((n_sel, 3), dtype=np.float64)
            gb_out = np.zeros((n_sel, 3), dtype=np.float64)

            for s0 in range(0, n_sel, b_blk):
                s1 = min(s0 + b_blk, n_sel)
                cur_b = s1 - s0
                ra_c, rb_c = ra_s[s0:s1], rb_s[s0:s1]
                al_c, be_c = al_s[s0:s1], be_s[s0:s1]
                ca_c, cb_c = ca_s[s0:s1], cb_s[s0:s1]
                p_c = al_c + be_c
                inv_p = 1.0 / p_c
                inv_2p = 0.5 * inv_p
                kab_c = np.exp(-(al_c * be_c * inv_p) * np.sum((ra_c - rb_c) ** 2, axis=-1))
                p_pos_c = (al_c[:, None] * ra_c + be_c[:, None] * rb_c) * inv_p[:, None]
                pref_b_c = ca_c * cb_c * kab_c * PI5 * inv_p

                ex = hermite_e_1d_np(l_a + 1, l_b, p_pos_c[:, 0] - ra_c[:, 0], p_pos_c[:, 0] - rb_c[:, 0], inv_2p)
                ey = hermite_e_1d_np(l_a + 1, l_b, p_pos_c[:, 1] - ra_c[:, 1], p_pos_c[:, 1] - rb_c[:, 1], inv_2p)
                ez = hermite_e_1d_np(l_a + 1, l_b, p_pos_c[:, 2] - ra_c[:, 2], p_pos_c[:, 2] - rb_c[:, 2], inv_2p)
                zeros = np.zeros_like(p_c)

                h_e0 = np.zeros((cur_b, dab, q0_dim), dtype=np.float64)
                h_dx = np.zeros((cur_b, dab, qd_dim), dtype=np.float64)
                h_dy = np.zeros((cur_b, dab, qd_dim), dtype=np.float64)
                h_dz = np.zeros((cur_b, dab, qd_dim), dtype=np.float64)
                tuv_lo_idx = TUV_INDEX_L4
                tuv_hi_idx = TUV_INDEX_L5
                max_tuv_sum = l_ab_max + 1
                for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                    for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                        ab_i = idx_a * deg_b + idx_b
                        for t in range(ix + jx + 2):
                            ex0 = ex.get((ix, jx, t), zeros)
                            dax = deriv_hermite_e_bra(ex, al_c, ix, jx, t, zeros)
                            for u in range(iy + jy + 2):
                                if t + u > max_tuv_sum:
                                    break
                                ey0 = ey.get((iy, jy, u), zeros)
                                day = deriv_hermite_e_bra(ey, al_c, iy, jy, u, zeros)
                                for v in range(iz_p + jz + 2):
                                    if t + u + v > max_tuv_sum:
                                        break
                                    ez0 = ez.get((iz_p, jz, v), zeros)
                                    daz = deriv_hermite_e_bra(ez, al_c, iz_p, jz, v, zeros)
                                    ih = tuv_hi_idx[(t, u, v)]
                                    if t <= ix + jx and u <= iy + jy and v <= iz_p + jz:
                                        h_e0[:, ab_i, tuv_lo_idx[(t, u, v)]] += ex0 * ey0 * ez0
                                    if u <= iy + jy and v <= iz_p + jz:
                                        h_dx[:, ab_i, ih] += dax * ey0 * ez0
                                    if t <= ix + jx and v <= iz_p + jz:
                                        h_dy[:, ab_i, ih] += ex0 * day * ez0
                                    if t <= ix + jx and u <= iy + jy:
                                        h_dz[:, ab_i, ih] += ex0 * ey0 * daz

                pos_pad = np.zeros((b_blk, 3), dtype=np.float64)
                pos_pad[:cur_b] = p_pos_c
                exp_pad = np.ones(b_blk, dtype=np.float64)
                exp_pad[:cur_b] = p_c
                prb_pad = np.zeros(b_blk, dtype=np.float64)
                prb_pad[:cur_b] = pref_b_c
                pos_j = jnp.asarray(pos_pad)
                exp_j = jnp.asarray(exp_pad)
                prb_j = jnp.asarray(prb_pad)

                # Precompute mode-chunked Hermite multipoles for this B_blk once across all K_chunks
                p_b_modes = p_sp_flat[sp_sel[s0:s1]]  # (cur_b, n_modes, dab)
                ab_mode_chunks = []
                for m0 in range(0, n_modes, r_blk):
                    m1 = min(m0 + r_blk, n_modes)
                    cm = m1 - m0
                    pm_c = p_b_modes[:, m0:m1, :]
                    q0_p = np.zeros((b_blk, r_blk, q0_dim), dtype=np.float64)
                    qx_p = np.zeros((b_blk, r_blk, qd_dim), dtype=np.float64)
                    qy_p = np.zeros((b_blk, r_blk, qd_dim), dtype=np.float64)
                    qz_p = np.zeros((b_blk, r_blk, qd_dim), dtype=np.float64)
                    q0_p[:cur_b, :cm] = np.einsum("bmd,bdq->bmq", pm_c, h_e0)
                    qx_p[:cur_b, :cm] = np.einsum("bmd,bdq->bmq", pm_c, h_dx)
                    qy_p[:cur_b, :cm] = np.einsum("bmd,bdq->bmq", pm_c, h_dy)
                    qz_p[:cur_b, :cm] = np.einsum("bmd,bdq->bmq", pm_c, h_dz)
                    ab_mode_chunks.append((jnp.asarray(q0_p), jnp.asarray(qx_p), jnp.asarray(qy_p), jnp.asarray(qz_p)))

                ga_acc = jnp.zeros((b_blk, 3), dtype=jnp.float64)
                gb_acc = jnp.zeros((b_blk, 3), dtype=jnp.float64)
                for ci, (l_c_max, _, rc_j, gm_j, cc_g_j, qec_m_list) in enumerate(aux_chunks):
                    r_stack = _hermite_r_scaled_rik_gpu(l_ab_max + l_c_max + 1, pos_j, exp_j, rc_j, gm_j)
                    for mi, (q0_j, qx_j, qy_j, qz_j) in enumerate(ab_mode_chunks):
                        ga_j, gb_j, gc_j = _contract_3c_rik_modes_gpu(
                            l_ab_max, l_c_max, r_stack, prb_j, q0_j, qx_j, qy_j, qz_j, cc_g_j, qec_m_list[mi]
                        )
                        ga_acc = ga_acc + ga_j
                        gb_acc = gb_acc + gb_j
                        dev_grc_accs[ci] = dev_grc_accs[ci] + gc_j

                ga_out[s0:s1] = np.asarray(ga_acc, dtype=np.float64)[:cur_b]
                gb_out[s0:s1] = np.asarray(gb_acc, dtype=np.float64)[:cur_b]

            np.add.at(grad, at_a_s, ga_out)
            np.add.at(grad, at_b_s, gb_out)

    host_grc = jax.device_get(dev_grc_accs)
    all_grc_np = np.concatenate(
        [np.asarray(host_grc[ci], dtype=np.float64)[: aux_chunks[ci][1]] for ci in range(len(aux_chunks))],
        axis=0,
    )
    np.add.at(grad, atc_all_aux, all_grc_np)
    return grad
