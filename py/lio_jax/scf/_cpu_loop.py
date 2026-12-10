"""Fast CPU-linalg and GPU-resident small-M (<= 96) SCF iteration loops."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.backends import cuda_ffi
from lio_jax.core.config import LioConfig
from lio_jax.core.linalg import diag_symmetric_cpu, solve_pulay_diis_weights
from lio_jax.core.runtime import BoundedCache
from lio_jax.core.timers import HierarchicalTimer, IterTimingRecord
from lio_jax.env.dftu import HubbardUSpec, eval_dftu_closed, eval_dftu_open
from lio_jax.env.polarizable_mm import PolarizableMMData
from lio_jax.env.solvation import PCMCavityData
from lio_jax.integrals.coulomb_ri import CoulombFitData
from lio_jax.integrals.exchange_ri import ExchangeLRFitData
from lio_jax.scf.diis import parabolic_line_search_11
from lio_jax.scf.exchange import eval_hf_exchange_closed_gpu, eval_hf_exchange_open_gpu
from lio_jax.scf.types import SCFStepLog
from lio_jax.xc import (
    XCCache,
    eval_block_closed,
    evaluate_xc_closed,
    evaluate_xc_open,
)

__all__ = [
    "eval_j_and_xc_closed_eager_single_gpu",
    "run_scf_cpu_linalg_loop",
    "run_scf_gpu_closed_while_jit",
]


# ---------------------------------------------------------------------------
# Fast Host C/BLAS SCF Helpers for `M <= CPU_LINALG_M_CUTOFF` (`M <= 96`)
# ---------------------------------------------------------------------------

_LAST_CON_GPU: BoundedCache[int, jax.Array] = BoundedCache(maxsize=8)


@partial(
    jax.jit,
    static_argnames=(
        "m",
        "m_on",
        "nco",
        "ndiis",
        "conver_method",
        "need_exc_iter",
        "init_has_mo",
        "omega_rs",
        "hf_alpha",
        "hf_beta",
    ),
)
def run_scf_gpu_closed_while_jit(
    m: int,
    m_on: int,
    nco: int,
    ndiis: int,
    conver_method: int,
    need_exc_iter: bool,
    init_has_mo: bool,
    omega_rs: float,
    hf_alpha: float,
    hf_beta: float,
    nmax_cur: jax.Array,       # int32 scalar
    told: jax.Array,           # float64 scalar
    etold: jax.Array,          # float64 scalar
    good_cut: jax.Array,       # float64 scalar
    damping_factor: jax.Array, # float64 scalar
    enuc_plus_ens: jax.Array,  # float64 scalar
    p_tot_init: jax.Array,     # (MM,) float64
    rho_a_init: jax.Array,     # (M, M) float64
    mo_occ_init: jax.Array,    # (M, nco) float64 (used iff init_has_mo)
    c_on_init: jax.Array,      # (m_on, m_on) float64 warm-start eigenvectors
    x_mat: jax.Array,          # (M, m_on) float64
    y_mat: jax.Array,          # (M, m_on) float64
    h_tot_packed: jax.Array,   # (MM,) float64
    tril_i: jax.Array,         # (MM,) int32
    tril_j: jax.Array,         # (MM,) int32
    pack_scale: jax.Array,     # (MM,) float64 (1 on diag, 2 off-diag)
    cool_d: jax.Array,         # (Md, MM) float64
    g_inv: jax.Array,          # (Md, Md) float64
    g_mat: jax.Array,          # (Md, Md) float64
    phi4: jax.Array,           # (4, P, M) xc_dtype
    hess1: jax.Array,          # (3, P, M) xc_dtype
    hess2: jax.Array,          # (3, P, M) xc_dtype
    weights: jax.Array,        # (P,) xc_dtype
    warm_guess: jax.Array,     # bool scalar (enable instant DIIS at niter=2 in quadratic basin)
) -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
]:
    """Zero-host-sync GPU-resident closed-shell Pulay-DIIS SCF loop (`M_on <= 96`)."""

    xc_dtype = phi4.dtype
    sqrt2 = math.sqrt(2.0)
    eye_ndiis = jnp.eye(ndiis, dtype=jnp.float64)
    idx_ndiis = jnp.arange(ndiis, dtype=jnp.int32)
    rhs_diis = jnp.zeros((ndiis + 1,), dtype=jnp.float64).at[ndiis].set(-1.0)
    zero_diag_mask = ~jnp.eye(m_on, dtype=bool)
    inv_m = 1.0 / float(m)

    def _one_scf_iter(state, *, use_mo_flag: bool):
        (
            niter, _converged, p_tot, rho_a, mo_occ_scaled, c_on_prev,
            _eorbs_a, _mo_a, fock_damped, has_damped, scf_prev_was_diis,
            evieja, rho_diff, _e_diff, _diis_err_last,
            fock_ring, err_ring, emat_full, ring_count, ring_head,
        ) = state

        niter = niter + jnp.int32(1)

        # 1. Fused GPU RI-J + Tier-1 single-block XC Fock
        rc = jnp.matmul(cool_d, p_tot, precision=jax.lax.Precision.HIGHEST)
        af = jnp.matmul(g_inv, rc, precision=jax.lax.Precision.HIGHEST)
        e2 = jnp.dot(af, rc) - 0.5 * jnp.dot(af, jnp.matmul(g_mat, af, precision=jax.lax.Precision.HIGHEST))
        f_hj_p = h_tot_packed + jnp.matmul(af, cool_d, precision=jax.lax.Precision.HIGHEST)
        f_hj = jnp.zeros((m, m), dtype=jnp.float64).at[tril_i, tril_j].set(f_hj_p).at[tril_j, tril_i].set(f_hj_p)

        fac_xc = (mo_occ_scaled if use_mo_flag else rho_a).astype(xc_dtype)
        e_xc, v_xc = eval_block_closed(
            True, need_exc_iter, use_mo_flag, fac_xc, phi4, hess1, hess2, weights,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        f_ao = f_hj + v_xc
        e1 = jnp.dot(p_tot, h_tot_packed)
        e_iter = e1 + e2 + enuc_plus_ens + (e_xc if need_exc_iter else 0.0)

        # 2. AO -> ON basis change & DIIS commutator
        p_on = jnp.matmul(y_mat.T, jnp.matmul(rho_a, y_mat, precision=jax.lax.Precision.HIGHEST), precision=jax.lax.Precision.HIGHEST)
        f_on_raw = jnp.matmul(x_mat.T, jnp.matmul(f_ao, x_mat, precision=jax.lax.Precision.HIGHEST), precision=jax.lax.Precision.HIGHEST)
        fp = jnp.matmul(f_on_raw, p_on, precision=jax.lax.Precision.HIGHEST)
        comm = jnp.where(zero_diag_mask, fp - fp.T, 0.0)
        diis_error = jnp.max(jnp.abs(comm))

        # 3. Ring buffer + Pulay B-matrix update
        ring_head = (ring_head + jnp.int32(1)) % jnp.int32(ndiis)
        ring_count = jnp.minimum(ring_count + jnp.int32(1), jnp.int32(ndiis))
        fock_ring = fock_ring.at[ring_head].set(f_on_raw)
        err_ring = err_ring.at[ring_head].set(comm)
        row_dots = -jnp.matmul(err_ring.reshape(ndiis, m_on * m_on), comm.reshape(m_on * m_on), precision=jax.lax.Precision.HIGHEST)
        emat_full = emat_full.at[ring_head, :].set(row_dots).at[:, ring_head].set(row_dots)

        # 4. DIIS vs Fock damping decision
        if conver_method == 2:
            diis_on = (niter > 2) | (warm_guess & (niter == 2) & (diis_error < 0.05))
        else:
            diis_on = ((niter > 2) & (rho_diff < good_cut)) | (warm_guess & (niter == 2) & (diis_error < 0.05))
        cur_energy_rise = jnp.where(niter > 1, e_iter - evieja, 0.0)
        diis_on = jnp.where(scf_prev_was_diis & (rho_diff < 0.1) & (cur_energy_rise > 10.0), False, diis_on)
        scf_prev_was_diis = diis_on

        def _do_diis(_):
            active = idx_ndiis < ring_count
            b_top = jnp.where(active[:, None] & active[None, :], emat_full, eye_ndiis)
            b_side = jnp.where(active, -1.0, 0.0)
            b_mat = jnp.zeros((ndiis + 1, ndiis + 1), dtype=jnp.float64)
            b_mat = b_mat.at[:ndiis, :ndiis].set(b_top)
            b_mat = b_mat.at[:ndiis, ndiis].set(b_side)
            b_mat = b_mat.at[ndiis, :ndiis].set(b_side)
            sol = jnp.linalg.solve(b_mat, rhs_diis)
            w_raw = jnp.where(active, sol[:ndiis], 0.0)
            ok = jnp.all(jnp.isfinite(w_raw)) & (jnp.max(jnp.abs(w_raw)) < 1.0e5)
            w_fb = jax.nn.one_hot(ring_head, ndiis, dtype=jnp.float64)
            w = jnp.where(ok, w_raw, w_fb)
            f_ext = jnp.matmul(w, fock_ring.reshape(ndiis, m_on * m_on), precision=jax.lax.Precision.HIGHEST).reshape(m_on, m_on)
            return f_ext, fock_damped, jnp.bool_(False)

        def _do_damp(_):
            is_first = (niter == 1) | (~has_damped)
            fd_new = jnp.where(is_first, f_ao, (f_ao + damping_factor * fock_damped) / (1.0 + damping_factor))
            f_on_d = jnp.matmul(x_mat.T, jnp.matmul(fd_new, x_mat, precision=jax.lax.Precision.HIGHEST), precision=jax.lax.Precision.HIGHEST)
            return f_on_d, fd_new, jnp.bool_(True)

        f_on, fock_damped, has_damped = jax.lax.cond(diis_on, _do_diis, _do_damp, operand=None)

        # 5. Warm-start exact FP64 GPU eigensolver (~0.36 ms, 3e-16 residual, ZERO host sync!)
        eorbs_new, c_on_new = cuda_ffi.sym_eigh_warm_cuda(f_on, c_on_prev)

        # 6. MOC base change + density build + convergence check
        mo_new = jnp.matmul(x_mat, c_on_new, precision=jax.lax.Precision.HIGHEST)
        mo_new = mo_new * jnp.where(mo_new[0, :] < 0.0, -1.0, 1.0)[None, :]
        ca_slice = mo_new[:, :nco]
        rho_new = 2.0 * jnp.matmul(ca_slice, ca_slice.T, precision=jax.lax.Precision.HIGHEST)
        mo_occ_new = sqrt2 * ca_slice

        p_tot_new = rho_new[tril_i, tril_j] * pack_scale
        delta_p = p_tot_new - p_tot
        rho_diff_new = jnp.sqrt(2.0 * jnp.dot(delta_p, delta_p)) * inv_m
        e_diff_new = jnp.abs(e_iter - evieja)

        tight_ok = (rho_diff_new < told) & (diis_error < 1.0e-4)
        noise_ok = (diis_error < 1.0e-4) & (rho_diff_new < 5.0 * told) & (e_diff_new < 5.0e-6)
        conv_new = (e_diff_new < etold) & (tight_ok | noise_ok)

        return (
            niter, conv_new, p_tot_new, rho_new, mo_occ_new, c_on_new,
            eorbs_new, mo_new, fock_damped, has_damped, scf_prev_was_diis,
            e_iter, rho_diff_new, e_diff_new, diis_error,
            fock_ring, err_ring, emat_full, ring_count, ring_head,
        )

    init_state = (
        jnp.int32(0),
        jnp.bool_(False),
        p_tot_init,
        rho_a_init,
        mo_occ_init,
        c_on_init,
        jnp.zeros((m_on,), dtype=jnp.float64),
        jnp.zeros((m, m_on), dtype=jnp.float64),
        jnp.zeros((m, m), dtype=jnp.float64),
        jnp.bool_(False),
        jnp.bool_(False),
        jnp.float64(0.0),
        jnp.float64(1.0e10),
        jnp.float64(1.0e10),
        jnp.float64(1.0e10),
        jnp.zeros((ndiis, m_on, m_on), dtype=jnp.float64),
        jnp.zeros((ndiis, m_on, m_on), dtype=jnp.float64),
        jnp.zeros((ndiis, ndiis), dtype=jnp.float64),
        jnp.int32(0),
        jnp.int32(-1),
    )

    # Execute iteration 1 with init_has_mo (dense rho if from MD density guess, else MO)
    state1 = _one_scf_iter(init_state, use_mo_flag=init_has_mo)

    # Execute iterations 2..nmax_cur+1 strictly on GPU using fast use_mo=True!
    def _cond_fn(st):
        return (~st[1]) & (st[0] <= nmax_cur)

    def _body_fn(st):
        return _one_scf_iter(st, use_mo_flag=True)

    fin = jax.lax.while_loop(_cond_fn, _body_fn, state1)
    return (
        fin[1],   # converged
        fin[0],   # niter
        fin[11],  # evieja (final e_iter)
        fin[6],   # eorbs_a
        fin[7],   # mo_a
        fin[3],   # rho_a
        fin[2],   # p_tot
        fin[4],   # mo_occ_scaled
        fin[5],   # c_on_fin (cached for warm-start on next MD step!)
        fin[12],  # rho_diff
        fin[13],  # e_diff
    )


@partial(jax.jit, static_argnames=("need_energy", "use_mo", "omega_rs", "hf_alpha", "hf_beta"))
def eval_j_and_xc_closed_eager_single_gpu(
    need_energy: bool,
    use_mo: bool,
    p_tot_pack: jax.Array,   # (MM,) float64
    factor_or_p: jax.Array,  # (M, nco) or (M, M) xc_dtype
    cool_d: jax.Array,       # (Md, MM) float64
    g_inv: jax.Array,        # (Md, Md) float64
    g_mat: jax.Array,        # (Md, Md) float64
    h_tot_packed: jax.Array, # (MM,) float64
    tril_i: jax.Array,       # (MM,) int32
    tril_j: jax.Array,       # (MM,) int32
    phi4: jax.Array,         # (4, P, M) xc_dtype
    hess1: jax.Array,        # (3, P, M) xc_dtype
    hess2: jax.Array,        # (3, P, M) xc_dtype
    weights: jax.Array,      # (P,) xc_dtype
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fused GPU Coulomb RI-J + Tier-1 single-block XC Fock builder (zero `cool_d` host copy)."""
    m = factor_or_p.shape[0]
    rc = jnp.matmul(cool_d, p_tot_pack, precision=jax.lax.Precision.HIGHEST)
    af = jnp.matmul(g_inv, rc, precision=jax.lax.Precision.HIGHEST)
    e2 = jnp.dot(af, rc) - 0.5 * jnp.dot(af, jnp.matmul(g_mat, af, precision=jax.lax.Precision.HIGHEST))
    f_hj_p = h_tot_packed + jnp.matmul(af, cool_d, precision=jax.lax.Precision.HIGHEST)
    f_hj = jnp.zeros((m, m), dtype=jnp.float64).at[tril_i, tril_j].set(f_hj_p).at[tril_j, tril_i].set(f_hj_p)

    e_xc, v_xc = eval_block_closed(
        True, need_energy, use_mo, factor_or_p, phi4, hess1, hess2, weights,
        omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
    )
    return e2, e_xc, f_hj + v_xc


def run_scf_cpu_linalg_loop(
    cfg: LioConfig,
    m: int,
    nco: int,
    nco_b: int,
    enuc: float,
    ens: float,
    h_tot_packed: np.ndarray,
    coulomb: CoulombFitData,
    xc_cache_scf: XCCache,
    x_mat_np: np.ndarray,
    y_mat_np: np.ndarray,
    rho_a_np: np.ndarray,
    rho_b_np: np.ndarray | None,
    ca_occ_np: np.ndarray | None,
    cb_occ_np: np.ndarray | None,
    v_bias_a_np: np.ndarray | None,
    v_bias_b_np: np.ndarray | None,
    tmr: HierarchicalTimer,
    step_callback: Callable[[SCFStepLog], None] | None,
    ls_switch_callback: Callable[[int], None] | None,
    exch_full_fit: ExchangeLRFitData | None = None,
    exch_lr_fit: ExchangeLRFitData | None = None,
    hubbard_u_spec: HubbardUSpec | None = None,
    pcm_cavity: PCMCavityData | None = None,
    polarizable_mm: PolarizableMMData | None = None,
    has_warm_guess: bool = False,
) -> tuple[bool, int, float, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None, np.ndarray | None, list[SCFStepLog]]:
    """L1/L2-cache-resident C/OpenBLAS/LAPACK SCF loop for small `M <= 96` (with GPU Tier-1 XC)."""
    iu_np, ju_np = np.triu_indices(m)
    mm = (m * (m + 1)) // 2

    use_fused_gpu_j_xc = (
        (not cfg.open_shell)
        and (xc_cache_scf.mode == "eager_single")
        and (xc_cache_scf.eager_phi4 is not None)
        and (xc_cache_scf.eager_hess1 is not None)
        and (xc_cache_scf.eager_hess2 is not None)
        and (xc_cache_scf.eager_weights is not None)
        and coulomb.is_dense_ordered
        and (not coulomb.use_cholesky_g)
        and (exch_full_fit is None)
        and (exch_lr_fit is None)
        and (hubbard_u_spec is None)
        and (pcm_cavity is None)
        and (polarizable_mm is None)
    )

    c_full_np: np.ndarray | None = None
    g_inv_np: np.ndarray | None = None
    g_mat_np: np.ndarray | None = None
    h_tot_j: jax.Array | None = None
    tril_i_j: jax.Array | None = None
    tril_j_j: jax.Array | None = None

    def _ensure_cpu_coulomb() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal c_full_np, g_inv_np, g_mat_np
        if c_full_np is not None and g_inv_np is not None and g_mat_np is not None:
            return c_full_np, g_inv_np, g_mat_np
        if coulomb.is_dense_ordered:
            c_raw, gi_raw, gm_raw = jax.device_get((coulomb.cool_d.T, coulomb.g_inv, coulomb.g_mat))
            c_full_np = np.ascontiguousarray(c_raw, dtype=np.float64)
            g_inv_np = np.asarray(gi_raw, dtype=np.float64)
            g_mat_np = np.asarray(gm_raw, dtype=np.float64)
        else:
            c_full_np = np.zeros((mm, coulomb.md), dtype=np.float64)
            if coulomb.kkind_d.shape[0] > 0:
                c_full_np[np.asarray(coulomb.kkind_d)] += np.asarray(coulomb.cool_d.T, dtype=np.float64)
            if coulomb.kkind_s.shape[0] > 0:
                c_full_np[np.asarray(coulomb.kkind_s)] += np.asarray(coulomb.cool_s.T, dtype=np.float64)
            g_inv_np = np.asarray(coulomb.g_inv, dtype=np.float64)
            g_mat_np = np.asarray(coulomb.g_mat, dtype=np.float64)
        return c_full_np, g_inv_np, g_mat_np

    if use_fused_gpu_j_xc:
        h_tot_j = jnp.asarray(h_tot_packed, dtype=jnp.float64)
        tril_i_j = jnp.asarray(ju_np, dtype=jnp.int32)
        tril_j_j = jnp.asarray(iu_np, dtype=jnp.int32)
    else:
        _ensure_cpu_coulomb()

    def _solve_j_cpu(p_pack: np.ndarray, energy_only: bool = False) -> tuple[float, np.ndarray]:
        c_mat, gi_mat, gm_mat = _ensure_cpu_coulomb()
        rc = p_pack @ c_mat
        af = gi_mat @ rc
        e2 = float(np.dot(af, rc) - 0.5 * np.dot(af, gm_mat @ af))
        if energy_only:
            return e2, h_tot_packed
        return e2, h_tot_packed + (c_mat @ af)

    def _pack_dens_cpu(rho_mat: np.ndarray) -> np.ndarray:
        dbl = rho_mat * 2.0
        dbl[np.diag_indices(m)] = np.diag(rho_mat)
        return dbl[ju_np, iu_np]

    p_tot_np = _pack_dens_cpu(rho_a_np if not cfg.open_shell else (rho_a_np + rho_b_np))

    ndiis = cfg.ndiis
    conver_method = cfg.conver_method
    rho_ls_mode = cfg.rho_ls
    nmax_cur = cfg.nmax

    m_on = x_mat_np.shape[1]

    # Zero-host-sync GPU-resident closed-shell Pulay-DIIS SCF loop (`M_on <= 96`)!

    if (
        use_fused_gpu_j_xc
        and cuda_ffi.cuda_ffi_available()
        and (m_on <= 96)
        and (nco > 0)
        and (conver_method in (2, 3))
        and (not cfg.level_shift)
        and (v_bias_a_np is None)
        and (step_callback is None)
        and (not cfg.verbose)
        and (tmr.level == 0)
        and (rho_ls_mode in (0, 1))
        and (h_tot_j is not None)
        and (tril_i_j is not None)
        and (tril_j_j is not None)
        and (xc_cache_scf.eager_phi4 is not None)
        and (xc_cache_scf.eager_hess1 is not None)
        and (xc_cache_scf.eager_hess2 is not None)
        and (xc_cache_scf.eager_weights is not None)
    ):
        init_has_mo = (ca_occ_np is not None) and (ca_occ_np.shape[1] == nco)
        mo_occ_init_j = (
            jnp.asarray(ca_occ_np, dtype=jnp.float64)
            if init_has_mo
            else jnp.zeros((m, nco), dtype=jnp.float64)
        )
        c_on_cached = _LAST_CON_GPU.get(m_on)
        c_on_init_j = (
            c_on_cached
            if (c_on_cached is not None and c_on_cached.shape == (m_on, m_on))
            else jnp.eye(m_on, dtype=jnp.float64)
        )
        pack_scale_j = jnp.where(tril_i_j == tril_j_j, 1.0, 2.0)
        (
            conv_j, niter_j, evieja_j, eorbs_j, mo_j, rho_j, ptot_j,
            mo_occ_j, c_on_fin_j, rdiff_j, ediff_j,
        ) = run_scf_gpu_closed_while_jit(
            m, m_on, nco, ndiis, conver_method, cfg.energy_all_iterations, init_has_mo,
            xc_cache_scf.omega_rs, xc_cache_scf.hf_alpha, xc_cache_scf.hf_beta,
            jnp.int32(nmax_cur),
            jnp.float64(cfg.told),
            jnp.float64(cfg.etold),
            jnp.float64(cfg.good_cut),
            jnp.float64(cfg.damping_factor),
            jnp.float64(enuc + ens),
            jnp.asarray(p_tot_np, dtype=jnp.float64),
            jnp.asarray(rho_a_np, dtype=jnp.float64),
            mo_occ_init_j,
            c_on_init_j,
            jnp.asarray(x_mat_np, dtype=jnp.float64),
            jnp.asarray(y_mat_np, dtype=jnp.float64),
            h_tot_j,
            tril_i_j,
            tril_j_j,
            pack_scale_j,
            coulomb.cool_d,
            coulomb.g_inv,
            coulomb.g_mat,
            xc_cache_scf.eager_phi4,
            xc_cache_scf.eager_hess1,
            xc_cache_scf.eager_hess2,
            xc_cache_scf.eager_weights,
            jnp.bool_(has_warm_guess),
        )
        _LAST_CON_GPU[m_on] = c_on_fin_j
        (
            conv_h, niter_h, evieja_h, eorbs_h, mo_h, rho_h, ptot_h, mo_occ_h, rdiff_h, ediff_h
        ) = jax.device_get((
            conv_j, niter_j, evieja_j, eorbs_j, mo_j, rho_j, ptot_j, mo_occ_j, rdiff_j, ediff_j
        ))
        conv_b = bool(conv_h)
        niter_i = int(niter_h)
        if conv_b or (rho_ls_mode == 0):
            return (
                conv_b,
                niter_i,
                float(evieja_h),
                np.array(eorbs_h, dtype=np.float64, copy=True),
                None,
                np.array(mo_h, dtype=np.float64, copy=True),
                None,
                np.array(rho_h, dtype=np.float64, copy=True),
                None,
                np.array(ptot_h, dtype=np.float64, copy=True),
                np.array(mo_occ_h, dtype=np.float64, copy=True),
                None,
                [SCFStepLog(step=niter_i, energy_iter=float(evieja_h), rho_diff=float(rdiff_h), e_diff=float(ediff_h))],
            )
        # If rho_ls_mode == 1 and not converged within nmax_cur, fall through to CPU line-search!
        rho_a_np = np.array(rho_h, dtype=np.float64, copy=True)
        p_tot_np = np.array(ptot_h, dtype=np.float64, copy=True)
        ca_occ_np = np.array(mo_occ_h, dtype=np.float64, copy=True)
        if ls_switch_callback is not None:
            ls_switch_callback(nmax_cur)
        rho_ls_mode = 3
        nmax_cur = 2 * nmax_cur

    fock_ring_a = np.zeros((ndiis, m_on, m_on), dtype=np.float64)
    err_ring_a = np.zeros((ndiis, m_on, m_on), dtype=np.float64)
    fock_ring_b = np.zeros((ndiis, m_on, m_on), dtype=np.float64) if cfg.open_shell else None
    err_ring_b = np.zeros((ndiis, m_on, m_on), dtype=np.float64) if cfg.open_shell else None
    diis_head = -1
    emat_win = np.zeros((0, 0), dtype=np.float64)
    slot_order: list[int] = []
    energy_hist: list[float] = []

    fock_damped_a = np.zeros((m, m), dtype=np.float64)
    fock_damped_b = np.zeros((m, m), dtype=np.float64) if cfg.open_shell else None
    has_damped = False

    evieja = 0.0
    rho_diff = 1.0e10
    scf_prev_was_diis = False
    hl_gap = 10.0
    diis_started = False
    bdiis_started = False

    ls_first_call = True
    ls_pstepsize = 1.0
    ls_elast = 0.0

    converged = False
    niter = 0
    history: list[SCFStepLog] = []

    eorbs_a = np.zeros((m_on,), dtype=np.float64)
    eorbs_b = np.zeros((m_on,), dtype=np.float64) if cfg.open_shell else None
    mo_a = np.zeros((m, m_on), dtype=np.float64)
    mo_b = np.zeros((m, m_on), dtype=np.float64) if cfg.open_shell else None
    cur_mo_a = ca_occ_np
    cur_mo_b = cb_occ_np

    while (not converged) and (niter <= nmax_cur):
        niter += 1
        rec = IterTimingRecord(step=niter)
        t_iter0 = time.perf_counter()
        tmr.start("Iteration")

        t_fock0 = time.perf_counter()
        tmr.start("Fock integrals")
        need_exc_iter = cfg.energy_all_iterations
        if use_fused_gpu_j_xc:
            assert (
                h_tot_j is not None and tril_i_j is not None and tril_j_j is not None
                and xc_cache_scf.eager_phi4 is not None and xc_cache_scf.eager_hess1 is not None
                and xc_cache_scf.eager_hess2 is not None and xc_cache_scf.eager_weights is not None
            )
            t_xc0 = time.perf_counter()
            tmr.start("Exchange-correlation Fock")
            use_mo_iter = cur_mo_a is not None and cur_mo_a.shape[1] > 0
            fac_j = jnp.asarray(cur_mo_a if use_mo_iter else rho_a_np, dtype=xc_cache_scf.dtype)
            e2_j, exc_j, f_ao_j = eval_j_and_xc_closed_eager_single_gpu(
                need_exc_iter,
                use_mo_iter,
                jnp.asarray(p_tot_np, dtype=jnp.float64),
                fac_j,
                coulomb.cool_d,
                coulomb.g_inv,
                coulomb.g_mat,
                h_tot_j,
                tril_i_j,
                tril_j_j,
                xc_cache_scf.eager_phi4,
                xc_cache_scf.eager_hess1,
                xc_cache_scf.eager_hess2,
                xc_cache_scf.eager_weights,
                omega_rs=xc_cache_scf.omega_rs,
                hf_alpha=xc_cache_scf.hf_alpha,
                hf_beta=xc_cache_scf.hf_beta,
            )
            e2_h, exc_h, f_ao_h = jax.device_get((e2_j, exc_j, f_ao_j))
            e2_val = float(e2_h)
            exc_iter = float(exc_h) if need_exc_iter else 0.0
            e_hfx_iter = 0.0
            e_dftu_iter = 0.0
            e_pcm_iter = 0.0
            e_pol_iter = 0.0
            tmr.pause("Exchange-correlation Fock")
            rec.coulomb_s = 0.0
            rec.xc_s = time.perf_counter() - t_xc0

            e1_iter = float(np.dot(p_tot_np, h_tot_packed))
            e_iter = e1_iter + e2_val + enuc + ens + exc_iter
            tmr.pause("Fock integrals")
            rec.fock_s = time.perf_counter() - t_fock0

            t_bld0 = time.perf_counter()
            tmr.start("Fock matrix build")
            f_ao_a = np.array(f_ao_h, dtype=np.float64, copy=True)
            if v_bias_a_np is not None:
                f_ao_a = f_ao_a + v_bias_a_np
            f_ao_b = None
            tmr.pause("Fock matrix build")
            rec.build_s = time.perf_counter() - t_bld0
        else:
            t_j0 = time.perf_counter()
            tmr.start("Coulomb fit + Fock")
            e2_val, f_hj_packed = _solve_j_cpu(p_tot_np, energy_only=False)
            tmr.pause("Coulomb fit + Fock")
            rec.coulomb_s = time.perf_counter() - t_j0

            t_xc0 = time.perf_counter()
            tmr.start("Exchange-correlation Fock")
            if not cfg.open_shell:
                exc_j, vxc_a_j = evaluate_xc_closed(
                    xc_cache_scf, rho_a_np, need_fock=True, need_energy=need_exc_iter, mo_occ=cur_mo_a
                )
                e_hfx_j, k_a_j = eval_hf_exchange_closed_gpu(cfg, exch_full_fit, exch_lr_fit, rho_a_np, cur_mo_a)
                vxc_a_np = np.asarray(vxc_a_j, dtype=np.float64)
                if k_a_j is not None:
                    vxc_a_np = vxc_a_np - np.asarray(k_a_j, dtype=np.float64)
                vxc_b_np = None
            else:
                assert rho_b_np is not None
                exc_j, vxc_a_j, vxc_b_j = evaluate_xc_open(
                    xc_cache_scf, rho_a_np, rho_b_np, need_fock=True, need_energy=need_exc_iter,
                    mo_occ_a=cur_mo_a, mo_occ_b=cur_mo_b,
                )
                e_hfx_j, k_a_j, k_b_j = eval_hf_exchange_open_gpu(
                    cfg, exch_full_fit, exch_lr_fit, rho_a_np, rho_b_np, cur_mo_a, cur_mo_b
                )
                vxc_a_np = np.asarray(vxc_a_j, dtype=np.float64)
                vxc_b_np = np.asarray(vxc_b_j, dtype=np.float64)
                if k_a_j is not None and k_b_j is not None:
                    vxc_a_np = vxc_a_np - np.asarray(k_a_j, dtype=np.float64)
                    vxc_b_np = vxc_b_np - np.asarray(k_b_j, dtype=np.float64)
            exc_iter = float(exc_j) if need_exc_iter else 0.0
            e_hfx_iter = float(e_hfx_j)
            e_dftu_iter = 0.0
            if hubbard_u_spec is not None:
                if not cfg.open_shell:
                    e_dftu_iter, vu_a = eval_dftu_closed(hubbard_u_spec, rho_a_np)
                    vxc_a_np = vxc_a_np + vu_a
                else:
                    assert rho_b_np is not None and vxc_b_np is not None
                    e_dftu_iter, vu_a, vu_b = eval_dftu_open(hubbard_u_spec, rho_a_np, rho_b_np)
                    vxc_a_np = vxc_a_np + vu_a
                    vxc_b_np = vxc_b_np + vu_b
            e_pcm_iter = 0.0
            if pcm_cavity is not None:
                from lio_jax.env.solvation import eval_pcm_scf

                rho_tot_cur = rho_a_np if (not cfg.open_shell or rho_b_np is None) else (rho_a_np + rho_b_np)
                e_pcm_iter, v_pcm_np, _ = eval_pcm_scf(pcm_cavity, rho_tot_cur, need_fock=True)
                if v_pcm_np is not None:
                    vxc_a_np = vxc_a_np + v_pcm_np
                    if cfg.open_shell and vxc_b_np is not None:
                        vxc_b_np = vxc_b_np + v_pcm_np
            e_pol_iter = 0.0
            if polarizable_mm is not None:
                from lio_jax.env.polarizable_mm import eval_polarizable_mm_scf

                rho_tot_cur = rho_a_np if (not cfg.open_shell or rho_b_np is None) else (rho_a_np + rho_b_np)
                e_pol_iter, v_pol_np, _ = eval_polarizable_mm_scf(polarizable_mm, rho_tot_cur, need_fock=True)
                if v_pol_np is not None:
                    vxc_a_np = vxc_a_np + v_pol_np
                    if cfg.open_shell and vxc_b_np is not None:
                        vxc_b_np = vxc_b_np + v_pol_np
            tmr.pause("Exchange-correlation Fock")
            rec.xc_s = time.perf_counter() - t_xc0

            e1_iter = float(np.dot(p_tot_np, h_tot_packed))
            e_iter = e1_iter + e2_val + enuc + ens + exc_iter + e_hfx_iter + e_dftu_iter + e_pcm_iter + e_pol_iter
            tmr.pause("Fock integrals")
            rec.fock_s = time.perf_counter() - t_fock0

            t_bld0 = time.perf_counter()
            tmr.start("Fock matrix build")
            f_hj_dense = np.zeros((m, m), dtype=np.float64)
            f_hj_dense[ju_np, iu_np] = f_hj_packed
            f_hj_dense[iu_np, ju_np] = f_hj_packed
            f_ao_a = f_hj_dense + vxc_a_np
            if v_bias_a_np is not None:
                f_ao_a = f_ao_a + v_bias_a_np
            if cfg.open_shell and vxc_b_np is not None:
                f_ao_b = f_hj_dense + vxc_b_np
                if v_bias_b_np is not None:
                    f_ao_b = f_ao_b + v_bias_b_np
            else:
                f_ao_b = None
            tmr.pause("Fock matrix build")
            rec.build_s = time.perf_counter() - t_bld0

        t_acc0 = time.perf_counter()
        tmr.start("SCF acceleration setup")
        diis_max_a = diis_avg_a = diis_max_b = diis_avg_b = None
        diis_error = 1.0e10

        if conver_method != 1:
            t_sub = time.perf_counter()
            tmr.start("Conv setup - BChange AOtoON")
            p_on_a = y_mat_np.T @ (rho_a_np @ y_mat_np)
            f_on_a_raw = x_mat_np.T @ (f_ao_a @ x_mat_np)
            if cfg.open_shell:
                assert rho_b_np is not None and f_ao_b is not None
                p_on_b = y_mat_np.T @ (rho_b_np @ y_mat_np)
                f_on_b_raw = x_mat_np.T @ (f_ao_b @ x_mat_np)
            else:
                p_on_b = f_on_b_raw = None
            tmr.pause("Conv setup - BChange AOtoON")
            rec.bchange_s = time.perf_counter() - t_sub

            t_sub = time.perf_counter()
            tmr.start("Conv setup - DIIS commut")
            fp_a = f_on_a_raw @ p_on_a
            comm_a = fp_a - fp_a.T
            np.fill_diagonal(comm_a, 0.0)
            diis_max_a = float(np.max(np.abs(comm_a)))
            diis_avg_a = float(math.sqrt(float(np.sum(comm_a * comm_a)) / float(m)))
            diis_error = diis_max_a

            if cfg.open_shell:
                assert f_on_b_raw is not None and p_on_b is not None
                fp_b = f_on_b_raw @ p_on_b
                comm_b = fp_b - fp_b.T
                np.fill_diagonal(comm_b, 0.0)
                diis_max_b = float(np.max(np.abs(comm_b)))
                diis_avg_b = float(math.sqrt(float(np.sum(comm_b * comm_b)) / float(m)))
                if diis_max_b > diis_error:
                    diis_error = diis_max_b
            else:
                comm_b = None

            diis_head = (diis_head + 1) % ndiis
            fock_ring_a[diis_head] = f_on_a_raw
            err_ring_a[diis_head] = comm_a
            if cfg.open_shell:
                assert fock_ring_b is not None and err_ring_b is not None and f_on_b_raw is not None and comm_b is not None
                fock_ring_b[diis_head] = f_on_b_raw
                err_ring_b[diis_head] = comm_b

            slot_order.append(diis_head)
            if len(slot_order) > ndiis:
                slot_order.pop(0)
                emat_win = emat_win[1:, 1:].copy()
            tmr.pause("Conv setup - DIIS commut")
            rec.commut_s = time.perf_counter() - t_sub

            t_sub = time.perf_counter()
            tmr.start("Conv setup - DIIS update_emat")
            ndiist = len(slot_order)
            row_vals = -(err_ring_a[slot_order].reshape(ndiist, m_on * m_on) @ comm_a.ravel())
            if cfg.open_shell:
                assert err_ring_b is not None and comm_b is not None
                row_vals = row_vals - (err_ring_b[slot_order].reshape(ndiist, m_on * m_on) @ comm_b.ravel())
            new_emat = np.zeros((ndiist, ndiist), dtype=np.float64)
            if ndiist > 1:
                new_emat[: ndiist - 1, : ndiist - 1] = emat_win
            new_emat[ndiist - 1, :] = row_vals
            new_emat[:, ndiist - 1] = row_vals
            emat_win = new_emat

            if conver_method > 3 and niter > 1:
                energy_hist.append(e_iter)
                if len(energy_hist) > ndiis:
                    energy_hist.pop(0)
            tmr.pause("Conv setup - DIIS update_emat")
            rec.emat_s = time.perf_counter() - t_sub

        tmr.pause("SCF acceleration setup")
        rec.accel_setup_s = time.perf_counter() - t_acc0

        diis_on = False
        bdiis_on = False
        if rho_ls_mode <= 1:
            warm_n2 = has_warm_guess and (niter == 2) and (diis_error < 0.05) and (len(slot_order) >= 2)
            if conver_method == 2:
                diis_on = (niter > 2) or warm_n2
            elif conver_method == 3:
                diis_on = ((niter > 2) and (rho_diff < cfg.good_cut)) or warm_n2
            elif conver_method == 4:
                diis_on = (niter > 2) or warm_n2
                bdiis_on = diis_on
            elif conver_method == 5:
                diis_on = ((niter > 2) and (rho_diff < cfg.good_cut)) or warm_n2
                bdiis_on = diis_on
            elif conver_method == 6 and (niter >= 3 or warm_n2):
                if diis_error < cfg.diis_start:
                    diis_started = True
                if diis_error < cfg.bdiis_start:
                    bdiis_started = True
                diis_on = diis_started
                bdiis_on = bdiis_started

        cur_energy_rise = (e_iter - evieja) if niter > 1 else 0.0
        if scf_prev_was_diis and (rho_diff < 0.1) and (cur_energy_rise > 10.0):
            diis_on = False
            bdiis_on = False
        scf_prev_was_diis = diis_on

        t_ext0 = time.perf_counter()
        tmr.start("SCF acceleration")
        if diis_on:
            has_damped = False
            ndiist = len(slot_order)
            if bdiis_on and len(energy_hist) >= ndiist:
                emin_idx = int(np.argmin(energy_hist[-ndiist:]))
                for idx_e in range(ndiist):
                    if idx_e != emin_idx:
                        emat_win[idx_e, idx_e] *= cfg.diis_bias

            weights_c = solve_pulay_diis_weights(emat_win)
            f_on_a = (weights_c @ fock_ring_a[slot_order].reshape(ndiist, m_on * m_on)).reshape(m_on, m_on)
            f_on_b = (
                (weights_c @ fock_ring_b[slot_order].reshape(ndiist, m_on * m_on)).reshape(m_on, m_on)
                if (cfg.open_shell and fock_ring_b is not None)
                else None
            )
        else:
            is_first_damp = (niter == 1) or (not has_damped)
            fock_damped_a = f_ao_a.copy() if is_first_damp else ((f_ao_a + cfg.damping_factor * fock_damped_a) / (1.0 + cfg.damping_factor))
            f_on_a = x_mat_np.T @ (fock_damped_a @ x_mat_np)
            if cfg.open_shell:
                assert f_ao_b is not None and fock_damped_b is not None
                fock_damped_b = f_ao_b.copy() if is_first_damp else ((f_ao_b + cfg.damping_factor * fock_damped_b) / (1.0 + cfg.damping_factor))
                f_on_b = x_mat_np.T @ (fock_damped_b @ x_mat_np)
            else:
                f_on_b = None
            has_damped = True

        ls_applied = cfg.level_shift and (niter == 1 or hl_gap < cfg.lvl_shift_cut)
        if ls_applied:
            occ_f_ls = 1.0 if cfg.open_shell else 2.0
            p_occ_on_a = (y_mat_np.T @ (rho_a_np @ y_mat_np)) / occ_f_ls
            eye_on = np.eye(f_on_a.shape[0], dtype=np.float64)
            f_on_a = f_on_a + cfg.lvl_shift_en * (eye_on - p_occ_on_a)
            if cfg.open_shell and f_on_b is not None and rho_b_np is not None:
                p_occ_on_b = y_mat_np.T @ (rho_b_np @ y_mat_np)
                f_on_b = f_on_b + cfg.lvl_shift_en * (eye_on - p_occ_on_b)

        tmr.pause("SCF acceleration")
        rec.accel_extrap_s = time.perf_counter() - t_ext0

        t_diag0 = time.perf_counter()
        tmr.start("SCF - Fock Diagonalization (sum)")
        eorbs_a, c_on_a = diag_symmetric_cpu(f_on_a)
        if ls_applied:
            eorbs_a = eorbs_a.copy()
            eorbs_a[nco:] -= cfg.lvl_shift_en
        if cfg.open_shell:
            assert f_on_b is not None
            eorbs_b, c_on_b = diag_symmetric_cpu(f_on_b)
            if ls_applied:
                eorbs_b = eorbs_b.copy()
                eorbs_b[nco_b:] -= cfg.lvl_shift_en
        else:
            c_on_b = None
        tmr.pause("SCF - Fock Diagonalization (sum)")
        rec.diag_s = time.perf_counter() - t_diag0

        t_moc0 = time.perf_counter()
        tmr.start("SCF - MOC base change (sum)")
        mo_a = x_mat_np @ c_on_a
        mo_a *= np.where(mo_a[0, :] < 0.0, -1.0, 1.0)[None, :]
        if cfg.open_shell:
            assert c_on_b is not None
            mo_b = x_mat_np @ c_on_b
            mo_b *= np.where(mo_b[0, :] < 0.0, -1.0, 1.0)[None, :]
        tmr.pause("SCF - MOC base change (sum)")
        rec.moc_s = time.perf_counter() - t_moc0

        t_dens0 = time.perf_counter()
        tmr.start("Density build")
        occ_f = 1.0 if cfg.open_shell else 2.0
        ca_slice = mo_a[:, :nco]
        rho_a_new = (occ_f * (ca_slice @ ca_slice.T)) if nco > 0 else np.zeros((m, m), dtype=np.float64)
        next_mo_a = (math.sqrt(occ_f) * ca_slice) if nco > 0 else None
        if cfg.open_shell:
            assert mo_b is not None
            cb_slice = mo_b[:, :nco_b]
            rho_b_new = (cb_slice @ cb_slice.T) if nco_b > 0 else np.zeros((m, m), dtype=np.float64)
            next_mo_b = cb_slice if nco_b > 0 else None
        else:
            rho_b_new = None
            next_mo_b = None
        tmr.pause("Density build")
        rec.dens_s = time.perf_counter() - t_dens0

        if cfg.level_shift:
            if not cfg.open_shell and 0 < nco < m:
                hl_gap = abs(float(eorbs_a[nco] - eorbs_a[nco - 1]))
            elif cfg.open_shell and eorbs_b is not None and 0 < nco < m and 0 < nco_b < m:
                hl_gap = abs(min(float(eorbs_a[nco]), float(eorbs_b[nco_b])) - max(float(eorbs_a[nco - 1]), float(eorbs_b[nco_b - 1])))

        t_chk0 = time.perf_counter()
        tmr.start("Rho update & check")
        if cfg.open_shell:
            assert rho_b_new is not None
            rho_tot_new = rho_a_new + rho_b_new
        else:
            rho_tot_new = rho_a_new
        p_tot_new = _pack_dens_cpu(rho_tot_new)
        delta_p = p_tot_new - p_tot_np
        rho_diff = math.sqrt(2.0 * float(np.dot(delta_p, delta_p))) / float(m)

        tmr.start("Rho linear search")
        if rho_ls_mode > 1 and niter > 10:
            def _full_energy_at_lambda(
                lam: float,
                *,
                _p_tot_np=p_tot_np,
                _p_tot_new=p_tot_new,
                _rho_a_np=rho_a_np,
                _rho_a_new=rho_a_new,
                _rho_b_np=rho_b_np,
                _rho_b_new=rho_b_new,
            ) -> float:
                pt_l = (1.0 - lam) * _p_tot_np + lam * _p_tot_new
                e1_l = float(np.dot(pt_l, h_tot_packed))
                e2_l, _ = _solve_j_cpu(pt_l, energy_only=True)
                if not cfg.open_shell:
                    ra_l = (1.0 - lam) * _rho_a_np + lam * _rho_a_new
                    exc_l, _ = evaluate_xc_closed(xc_cache_scf, ra_l, need_fock=False, need_energy=True)
                    ehfx_l, _ = eval_hf_exchange_closed_gpu(cfg, exch_full_fit, exch_lr_fit, ra_l, None)
                    edftu_l = eval_dftu_closed(hubbard_u_spec, ra_l)[0] if hubbard_u_spec is not None else 0.0
                else:
                    assert _rho_b_np is not None and _rho_b_new is not None
                    ra_l = (1.0 - lam) * _rho_a_np + lam * _rho_a_new
                    rb_l = (1.0 - lam) * _rho_b_np + lam * _rho_b_new
                    exc_l, _, _ = evaluate_xc_open(xc_cache_scf, ra_l, rb_l, need_fock=False, need_energy=True)
                    ehfx_l, _, _ = eval_hf_exchange_open_gpu(cfg, exch_full_fit, exch_lr_fit, ra_l, rb_l, None, None)
                    edftu_l = eval_dftu_open(hubbard_u_spec, ra_l, rb_l)[0] if hubbard_u_spec is not None else 0.0
                epcm_l = 0.0
                if pcm_cavity is not None:
                    from lio_jax.env.solvation import eval_pcm_scf

                    rt_l = ra_l if not cfg.open_shell else (ra_l + rb_l)
                    epcm_l, _, _ = eval_pcm_scf(pcm_cavity, rt_l, need_fock=False)
                epol_l = 0.0
                if polarizable_mm is not None:
                    from lio_jax.env.polarizable_mm import eval_polarizable_mm_scf

                    rt_l = ra_l if not cfg.open_shell else (ra_l + rb_l)
                    epol_l, _, _ = eval_polarizable_mm_scf(polarizable_mm, rt_l, need_fock=False)
                return e1_l + e2_l + enuc + ens + float(exc_l) + float(ehfx_l) + float(edftu_l) + float(epcm_l) + float(epol_l)

            if ls_first_call:
                ls_pstepsize = 1.0
                ls_elast = _full_energy_at_lambda(0.0)
                ls_first_call = False

            e_lam1 = _full_energy_at_lambda(1.0)
            if ls_elast < e_lam1:
                n_cycles = 0
                best_lam = 1.0
                while True:
                    n_cycles += 1
                    e_grid = np.array([_full_energy_at_lambda(ls_pstepsize * k / 10.0) for k in range(11)], dtype=np.float64)
                    b_idx = parabolic_line_search_11(e_grid)
                    best_lam = b_idx * ls_pstepsize / 10.0
                    if 0.2 * ls_pstepsize < best_lam < 0.8 * ls_pstepsize:
                        break
                    if best_lam <= 0.2 * ls_pstepsize:
                        ls_pstepsize *= 0.2
                    else:
                        ls_pstepsize = min(1.0, ls_pstepsize * 1.5)
                    if n_cycles > 5:
                        break
                ls_elast = _full_energy_at_lambda(best_lam)
            else:
                best_lam = 1.0
                ls_elast = e_lam1

            e_iter = ls_elast
            rho_a_new = (1.0 - best_lam) * rho_a_np + best_lam * rho_a_new
            if cfg.open_shell and rho_b_np is not None and rho_b_new is not None:
                rho_b_new = (1.0 - best_lam) * rho_b_np + best_lam * rho_b_new
            if best_lam == 0.0:
                next_mo_a = cur_mo_a
                next_mo_b = cur_mo_b
            elif best_lam != 1.0:
                next_mo_a = None
                next_mo_b = None
            if cfg.open_shell:
                assert rho_b_new is not None
                rho_tot_new = rho_a_new + rho_b_new
            else:
                rho_tot_new = rho_a_new
            p_tot_new = _pack_dens_cpu(rho_tot_new)
            delta_p = p_tot_new - p_tot_np
            rho_diff = math.sqrt(2.0 * float(np.dot(delta_p, delta_p))) / float(m)
        tmr.pause("Rho linear search")

        e_diff = abs(e_iter - evieja)

        if e_diff < cfg.etold:
            if conver_method == 1 or rho_ls_mode > 1:
                converged = rho_diff < cfg.told
            else:
                tight_ok = (rho_diff < cfg.told) and (diis_error < 1.0e-4)
                noise_robust_ok = (diis_error < 1.0e-4) and (rho_diff < 5.0 * cfg.told) and (e_diff < 5.0e-6)
                converged = tight_ok or noise_robust_ok

        p_tot_np = p_tot_new
        rho_a_np = rho_a_new
        if cfg.open_shell:
            rho_b_np = rho_b_new
        cur_mo_a = next_mo_a
        cur_mo_b = next_mo_b
        evieja = e_iter
        tmr.pause("Rho update & check")
        rec.rho_check_s = time.perf_counter() - t_chk0

        rec.total_s = time.perf_counter() - t_iter0
        rec.rest_s = max(0.0, rec.total_s - rec.fock_s - rec.build_s - rec.accel_setup_s - rec.diag_s)
        tmr.iter_records.append(rec)

        step_entry = SCFStepLog(
            step=niter,
            energy_iter=e_iter,
            rho_diff=rho_diff,
            e_diff=e_diff,
            diis_max_a=diis_max_a,
            diis_avg_a=diis_avg_a,
            diis_max_b=diis_max_b,
            diis_avg_b=diis_avg_b,
            iter_timing=rec,
        )
        history.append(step_entry)
        if step_callback is not None:
            step_callback(step_entry)

        if (not converged) and (rho_ls_mode == 1) and (niter == nmax_cur):
            if ls_switch_callback is not None:
                ls_switch_callback(nmax_cur)
            rho_ls_mode = 3
            nmax_cur = 2 * nmax_cur

        tmr.pause("Iteration")

    return (
        converged, niter, evieja,
        eorbs_a, eorbs_b, mo_a, mo_b,
        rho_a_np, rho_b_np, p_tot_np,
        cur_mo_a, cur_mo_b, history,
    )
