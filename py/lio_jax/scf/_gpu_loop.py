"""Main GPU / hybrid SCF iteration loop (`M > 96`, multigrid, DIIS/GDM, incremental J/K)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import gc
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import blas as sp_blas

from lio_jax.core.basis import BasisSetData
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.linalg import diag_symmetric_cpu, solve_pulay_diis_weights
from lio_jax.core.symmetry import pack_lower_density
from lio_jax.core.timers import HierarchicalTimer, IterTimingRecord, sync_jax
from lio_jax.env.dftu import HubbardUSpec, eval_dftu_closed_gpu, eval_dftu_open_gpu
from lio_jax.env.polarizable_mm import PolarizableMMData
from lio_jax.env.solvation import PCMCavityData
from lio_jax.integrals.cosx import CosxIncState
from lio_jax.integrals.coulomb_ri import (
    CoulombFitData,
    solve_coulomb_ri_j,
    solve_coulomb_ri_j_incremental,
)
from lio_jax.integrals.exchange_ri import ExchangeLRFitData
from lio_jax.scf.diag import (
    diag_fock_on_gpu,
    diag_fock_on_gpu_f32,
    diag_fock_open_gpu,
    diag_fock_open_gpu_f32,
    fock_build_closed_gpu,
    fock_build_open_gpu,
    moc_basechange_gpu,
    pack_density_and_diff_gpu,
    post_diag_closed_gpu,
    post_diag_open_gpu,
)
from lio_jax.scf.diis import (
    coulomb_e1_e2_endpoints_gpu,
    damp_fock_to_on_gpu,
    damp_fock_to_on_open_gpu,
    diis_commut_ao_host_gpu,
    diis_commut_occ_host_gpu,
    diis_extrapolate_fock_gpu,
    diis_extrapolate_fock_open_gpu,
    diis_setup_ao_closed_gpu,
    diis_setup_ao_open_gpu,
    diis_setup_occ_anchored_closed_gpu,
    diis_setup_occ_anchored_open_gpu,
    diis_setup_occ_closed_gpu,
    diis_setup_occ_open_gpu,
    parabolic_line_search_11,
)
from lio_jax.scf.exchange import eval_hf_exchange_closed_gpu, eval_hf_exchange_open_gpu
from lio_jax.scf.gdm import (
    gdm_eval_grad_diag_gpu,
    gdm_fock_and_grad_anchored_closed_gpu,
    gdm_fock_and_grad_anchored_open_gpu,
    gdm_fock_and_grad_closed_gpu,
    gdm_fock_and_grad_open_gpu,
    gdm_fock_to_on_gpu,
    gdm_geodesic_rotate_gpu,
    gdm_geodesic_rotate_open_gpu,
    gdm_lbfgs_direction,
    gdm_orthonormalize_gpu,
    gdm_pair_dot,
    gdm_pseudo_canon_fast_gpu,
)
from lio_jax.scf.types import SCFStepLog
from lio_jax.xc import (
    XCCache,
    build_flat_gpu_xc_cache,
    build_xc_cache,
    eval_xc_line_search_prepared,
    evaluate_xc_closed,
    evaluate_xc_open,
    prepare_xc_line_search_closed,
    prepare_xc_line_search_open,
)
from lio_jax.xc.evaluator import XCLineSearchPrepared
from lio_jax.xc.grid import GridGroup, build_dft_grid

__all__ = ["GPUSCFLoopResult", "run_scf_gpu_loop"]


_GDMPair = tuple[np.ndarray, np.ndarray | None]
_GDMBestState = tuple[
    jax.Array, jax.Array, jax.Array | None, jax.Array | None,
    jax.Array, jax.Array, jax.Array | None, jax.Array | None,
    _GDMPair, _GDMPair, _GDMPair,
]
_GDMPrecomputed = tuple[
    jax.Array, jax.Array, jax.Array, jax.Array,
    jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None,
]


@dataclass
class GPUSCFLoopResult:
    """State returned by :func:`run_scf_gpu_loop` for post-SCF finalization."""

    converged: bool
    niter: int
    evieja: float
    eorbs_a_np: np.ndarray
    eorbs_b_np: np.ndarray | None
    mo_a_np: np.ndarray
    mo_b_np: np.ndarray | None
    rho_a_np: np.ndarray
    rho_b_np: np.ndarray | None
    p_tot_np: np.ndarray
    h_tot_j: jax.Array
    p_tot_j: jax.Array
    rho_a_j: jax.Array
    rho_b_j: jax.Array | None
    cur_mo_occ_a: jax.Array | None
    cur_mo_occ_b: jax.Array | None
    history: list[SCFStepLog]
    fine_xc_latched: bool
    cosx_fine_latched: bool
    xc_cache_scf: XCCache
    scf_groups: list[GridGroup] | None
    k_inc_full_state: CosxIncState | None
    k_inc_lr_state: CosxIncState | None


def run_scf_gpu_loop(
    *,
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    m: int,
    nco: int,
    nco_b: int,
    enuc: float,
    ens: float,
    h_tot_packed: np.ndarray,
    coulomb: CoulombFitData,
    xc_cache_scf: XCCache,
    scf_groups: list[GridGroup] | None,
    fine_xc_latched: bool,
    x_mat_np: np.ndarray,
    x_mat_j: jax.Array | None,
    y_mat_j: jax.Array | None,
    rho_a_init_np: np.ndarray,
    rho_b_init_np: np.ndarray | None,
    ca_init_np: np.ndarray | None,
    cb_init_np: np.ndarray | None,
    v_bias_a_j: jax.Array | None,
    v_bias_b_j: jax.Array | None,
    exch_full_fit: ExchangeLRFitData | None,
    exch_lr_fit: ExchangeLRFitData | None,
    has_hf_exch: bool,
    has_dftu: bool,
    hubbard_u_spec: HubbardUSpec | None,
    has_pcm: bool,
    pcm_cavity: PCMCavityData | None,
    has_pol_mm: bool,
    polarizable_mm: PolarizableMMData | None,
    has_warm_guess: bool,
    use_cpu_eigh: bool,
    sync_sections: bool,
    sync_sub: bool,
    tmr: HierarchicalTimer,
    step_callback: Callable[[SCFStepLog], None] | None,
    ls_switch_callback: Callable[[int], None] | None,
) -> GPUSCFLoopResult:
    """Execute the GPU / hybrid SCF loop (`M > 96`) and return final converged state."""
    assert x_mat_j is not None and y_mat_j is not None
    h_tot_j = jnp.asarray(h_tot_packed, dtype=jnp.float64)
    cur_mo_occ_a = jnp.asarray(ca_init_np, dtype=jnp.float64) if ca_init_np is not None else None
    cur_mo_occ_b = jnp.asarray(cb_init_np, dtype=jnp.float64) if cb_init_np is not None else None
    if not cfg.open_shell:
        p_tot_j = jnp.asarray(pack_lower_density(rho_a_init_np), dtype=jnp.float64)
        rho_a_j = jnp.asarray(rho_a_init_np, dtype=jnp.float64)
        rho_b_j = None
    else:
        assert rho_b_init_np is not None
        p_tot_j = jnp.asarray(
            pack_lower_density(rho_a_init_np) + pack_lower_density(rho_b_init_np),
            dtype=jnp.float64,
        )
        rho_a_j = jnp.asarray(rho_a_init_np, dtype=jnp.float64)
        rho_b_j = jnp.asarray(rho_b_init_np, dtype=jnp.float64)
    tmr.pause("initial guess", sync_after=(p_tot_j, rho_a_j, rho_b_j, cur_mo_occ_a, cur_mo_occ_b))

    iu_np, ju_np = np.triu_indices(m)
    iu_j = jnp.asarray(iu_np, dtype=jnp.int32)
    ju_j = jnp.asarray(ju_np, dtype=jnp.int32)

    m_on = x_mat_np.shape[1]
    ndiis = min(cfg.ndiis, 12) if m_on > 1500 else cfg.ndiis
    conver_method = cfg.conver_method
    rho_ls_mode = cfg.rho_ls
    nmax_cur = cfg.nmax

    use_host_diis_ring = m_on > 4000
    fock_ring_a_np: np.ndarray | None
    err_ring_a_np: np.ndarray | None
    fock_ring_b_np: np.ndarray | None
    err_ring_b_np: np.ndarray | None
    if use_host_diis_ring:
        m_on2 = m_on * m_on
        fock_ring_a_np = np.zeros((ndiis, m_on2), dtype=np.float64)
        err_ring_a_np = np.zeros((ndiis, m_on2), dtype=np.float32)
        fock_ring_b_np = np.zeros((ndiis, m_on2), dtype=np.float64) if cfg.open_shell else None
        err_ring_b_np = np.zeros((ndiis, m_on2), dtype=np.float32) if cfg.open_shell else None
        fock_ring_a = err_ring_a = fock_ring_b = err_ring_b = None
    else:
        fock_ring_a_np = err_ring_a_np = fock_ring_b_np = err_ring_b_np = None
        err_ring_dt = jnp.float32 if m_on > 1500 else jnp.float64
        fock_ring_a = jnp.zeros((ndiis, m_on, m_on), dtype=jnp.float64)
        err_ring_a = jnp.zeros((ndiis, m_on, m_on), dtype=err_ring_dt)
        fock_ring_b = jnp.zeros((ndiis, m_on, m_on), dtype=jnp.float64) if cfg.open_shell else None
        err_ring_b = jnp.zeros((ndiis, m_on, m_on), dtype=err_ring_dt) if cfg.open_shell else None
    diis_head = -1
    emat_win = np.zeros((0, 0), dtype=np.float64)
    slot_order: list[int] = []
    energy_hist: list[float] = []

    fock_damped_a = jnp.zeros((m, m), dtype=jnp.float64)
    fock_damped_b = jnp.zeros((m, m), dtype=jnp.float64) if cfg.open_shell else None
    has_damped = False

    tmr.pause("Initialize SCF")

    evieja = 0.0
    rho_diff = 1.0e10
    scf_prev_was_diis = False
    hl_gap = 10.0
    last_hl_gap = 10.0
    tc_eigh_ok = True
    diis_started = False
    bdiis_started = False

    ls_first_call = True
    ls_f64_latched = False
    ls_pstepsize = 1.0
    ls_elast = 0.0

    converged = False
    niter = 0
    history = []

    eorbs_a_j = jnp.zeros((m_on,), dtype=jnp.float64)
    eorbs_b_j = jnp.zeros((m_on,), dtype=jnp.float64) if cfg.open_shell else None
    mo_a_j = jnp.zeros((m, m_on), dtype=jnp.float64)
    mo_b_j = jnp.zeros((m, m_on), dtype=jnp.float64) if cfg.open_shell else None

    f64_eigh_latched = (rho_ls_mode > 1) or (use_host_diis_ring and has_warm_guess)
    has_direct_tight_f64 = (coulomb.direct is not None) and coulomb.direct.has_tight_f64
    f64_direct_latched = not has_direct_tight_f64
    f64_xc_latched = xc_cache_scf.dtype == jnp.float64
    best_tail_diis = 1.0e10
    xc_stall_iters = 0
    cur_c_on_occ_a: jax.Array | None = None
    cur_c_on_occ_b: jax.Array | None = None
    last_c_on_a: jax.Array | None = None
    last_c_on_b: jax.Array | None = None
    j_inc_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None
    j_inc_age = 0
    has_cosx_coarse = (
        ((exch_full_fit is not None) and (exch_full_fit.cosx_data is not None) and (exch_full_fit.cosx_data.coarse_grid is not None))
        or ((exch_lr_fit is not None) and (exch_lr_fit.cosx_data is not None) and (exch_lr_fit.cosx_data.coarse_grid is not None))
    )
    cosx_fine_latched = (not has_cosx_coarse) or has_warm_guess or (cfg.conver_method == 1) or (cfg.rho_ls > 1)
    k_inc_full_state: CosxIncState | None = None
    k_inc_lr_state: CosxIncState | None = None
    k_inc_age = 0
    occ_f_j = jnp.asarray(1.0 if cfg.open_shell else 2.0, dtype=jnp.float64)

    # Late-SCF anchored FP32 residual F_on transform (F_on = F_on_anchor + X^T dF X).
    prev_diis_error = 1.0e10
    fon_anchor_ao_a: jax.Array | None = None
    fon_anchor_on_a: jax.Array | None = None
    fon_anchor_ao_b: jax.Array | None = None
    fon_anchor_on_b: jax.Array | None = None
    fon_anchor_age = 0
    fon_anchor_df_max = 1.0e10

    # Geometric Direct Minimization (L-BFGS orbital-rotation SOSCF) automatic fallback for stalled/oscillating DIIS
    gdm_eligible = (
        (conver_method != 1)
        and (rho_ls_mode <= 1)
        and (not cfg.level_shift)
        and (nco > 0)
        and (nco < m_on)
        and ((not cfg.open_shell) or (nco_b > 0 and nco_b < m_on))
    )
    gdm_active = False
    diis_best_err = 1.0e10
    diis_stall_count = 0
    gdm_c_occ_a: jax.Array | None = None
    gdm_c_virt_a: jax.Array | None = None
    gdm_c_occ_b: jax.Array | None = None
    gdm_c_virt_b: jax.Array | None = None
    gdm_s_hist: list[tuple[np.ndarray, np.ndarray | None]] = []
    gdm_y_hist: list[tuple[np.ndarray, np.ndarray | None]] = []
    gdm_rho_hist: list[float] = []
    gdm_prev_g: tuple[np.ndarray, np.ndarray | None] | None = None
    gdm_prev_step: tuple[np.ndarray, np.ndarray | None] | None = None
    gdm_best_e = 1.0e30
    gdm_best_state: _GDMBestState | None = None
    gdm_trust_rad = 0.30
    gdm_reject_streak = 0
    gdm_diis_cooldown = 0
    gdm_iters = 0
    gdm_basin_refreshed = False
    gdm_last_fon_a: jax.Array | None = None
    gdm_last_fon_b: jax.Array | None = None

    # --- Main GPU / Hybrid SCF Loop (`M > 96`) ---
    while (not converged) and (niter <= nmax_cur):
        niter += 1
        rec = IterTimingRecord(step=niter)
        t_iter0 = time.perf_counter()
        tmr.start("Iteration")

        t_fock0 = time.perf_counter()
        tmr.start("Fock integrals")

        t_j0 = time.perf_counter()
        tmr.start("Coulomb fit + Fock")
        if coulomb.direct is not None and coulomb.direct.cuda_aux is not None and f64_direct_latched:
            use_inc = (j_inc_state is not None) and (j_inc_age < 6) and (rho_diff < 5.0e-4)
            e2_j, f_hj_packed, j_inc_state = solve_coulomb_ri_j_incremental(
                coulomb,
                p_tot_j,
                h_tot_j,
                force_f64_tight=True,
                inc_state=j_inc_state if use_inc else None,
            )
            j_inc_age = (j_inc_age + 1) if use_inc else 0
        else:
            e2_j, f_hj_packed = solve_coulomb_ri_j(
                coulomb, p_tot_j, h_tot_j, energy_only=False, force_f64_tight=f64_direct_latched
            )
            j_inc_state = None
            j_inc_age = 0
        if sync_sub:
            sync_jax((e2_j, f_hj_packed))
        tmr.pause("Coulomb fit + Fock")
        rec.coulomb_s = time.perf_counter() - t_j0

        t_xc0 = time.perf_counter()
        tmr.start("Exchange-correlation Fock")
        need_exc_iter = cfg.energy_all_iterations or gdm_active
        early_f32_la = (not use_cpu_eigh) and (not f64_eigh_latched)
        xc_dot_prec = "bf16" if early_f32_la else "highest"
        use_cosx_inc = (k_inc_age < 5) and (rho_diff < 2.0e-2)
        if not use_cosx_inc:
            k_inc_full_state = None
            k_inc_lr_state = None
        if not cfg.open_shell:
            exc_iter_j, v_xc_a = evaluate_xc_closed(
                xc_cache_scf, rho_a_j, need_fock=True, need_energy=need_exc_iter, mo_occ=cur_mo_occ_a,
                dot_prec=xc_dot_prec,
            )
            e_hfx_j, k_a_j, k_inc_full_state, k_inc_lr_state = eval_hf_exchange_closed_gpu(
                cfg, exch_full_fit, exch_lr_fit, rho_a_j, cur_mo_occ_a,
                cosx_use_coarse=(not cosx_fine_latched),
                cosx_inc_full=k_inc_full_state,
                cosx_inc_lr=k_inc_lr_state,
                return_inc_state=True,
            )
            k_inc_age = (k_inc_age + 1) if (use_cosx_inc and (k_inc_full_state is not None or k_inc_lr_state is not None)) else 0
            if k_a_j is not None and v_xc_a is not None:
                v_xc_a = v_xc_a - k_a_j
            v_xc_b = None
        else:
            assert rho_b_j is not None
            exc_iter_j, v_xc_a, v_xc_b = evaluate_xc_open(
                xc_cache_scf,
                rho_a_j,
                rho_b_j,
                need_fock=True,
                need_energy=need_exc_iter,
                mo_occ_a=cur_mo_occ_a,
                mo_occ_b=cur_mo_occ_b,
                dot_prec=xc_dot_prec,
            )
            e_hfx_j, k_a_j, k_b_j, k_inc_full_state, k_inc_lr_state = eval_hf_exchange_open_gpu(
                cfg, exch_full_fit, exch_lr_fit, rho_a_j, rho_b_j, cur_mo_occ_a, cur_mo_occ_b,
                cosx_use_coarse=(not cosx_fine_latched),
                cosx_inc_full=k_inc_full_state,
                cosx_inc_lr=k_inc_lr_state,
                return_inc_state=True,
            )
            k_inc_age = (k_inc_age + 1) if (use_cosx_inc and (k_inc_full_state is not None or k_inc_lr_state is not None)) else 0
            if k_a_j is not None and k_b_j is not None and v_xc_a is not None and v_xc_b is not None:
                v_xc_a = v_xc_a - k_a_j
                v_xc_b = v_xc_b - k_b_j
        if has_hf_exch:
            e2_j = e2_j + e_hfx_j
        if hubbard_u_spec is not None:
            if not cfg.open_shell:
                e_dftu_j, vu_a_j = eval_dftu_closed_gpu(hubbard_u_spec, rho_a_j)
                if v_xc_a is not None:
                    v_xc_a = v_xc_a + vu_a_j
            else:
                assert rho_b_j is not None
                e_dftu_j, vu_a_j, vu_b_j = eval_dftu_open_gpu(hubbard_u_spec, rho_a_j, rho_b_j)
                if v_xc_a is not None and v_xc_b is not None:
                    v_xc_a = v_xc_a + vu_a_j
                    v_xc_b = v_xc_b + vu_b_j
            e2_j = e2_j + e_dftu_j
        if pcm_cavity is not None:
            from lio_jax.env.solvation import eval_pcm_scf

            rho_tot_cur_np = np.asarray(rho_a_j, dtype=np.float64) if (not cfg.open_shell or rho_b_j is None) else (
                np.asarray(rho_a_j, dtype=np.float64) + np.asarray(rho_b_j, dtype=np.float64)
            )
            e_pcm_val, v_pcm_np, _ = eval_pcm_scf(pcm_cavity, rho_tot_cur_np, need_fock=True)
            e2_j = e2_j + jnp.asarray(e_pcm_val, dtype=jnp.float64)
            if v_pcm_np is not None:
                v_pcm_j = jnp.asarray(v_pcm_np, dtype=jnp.float64)
                if v_xc_a is not None:
                    v_xc_a = v_xc_a + v_pcm_j
                if cfg.open_shell and v_xc_b is not None:
                    v_xc_b = v_xc_b + v_pcm_j
        if polarizable_mm is not None:
            from lio_jax.env.polarizable_mm import eval_polarizable_mm_scf

            rho_tot_cur_np = np.asarray(rho_a_j, dtype=np.float64) if (not cfg.open_shell or rho_b_j is None) else (
                np.asarray(rho_a_j, dtype=np.float64) + np.asarray(rho_b_j, dtype=np.float64)
            )
            e_pol_val, v_pol_np, _ = eval_polarizable_mm_scf(polarizable_mm, rho_tot_cur_np, need_fock=True)
            e2_j = e2_j + jnp.asarray(e_pol_val, dtype=jnp.float64)
            if v_pol_np is not None:
                v_pol_j = jnp.asarray(v_pol_np, dtype=jnp.float64)
                if v_xc_a is not None:
                    v_xc_a = v_xc_a + v_pol_j
                if cfg.open_shell and v_xc_b is not None:
                    v_xc_b = v_xc_b + v_pol_j
        if sync_sub:
            sync_jax((exc_iter_j, v_xc_a, v_xc_b))
        tmr.pause("Exchange-correlation Fock")
        rec.xc_s = time.perf_counter() - t_xc0

        if sync_sections and not sync_sub:
            sync_jax((v_xc_a, v_xc_b))
        tmr.pause("Fock integrals")
        rec.fock_s = time.perf_counter() - t_fock0

        t_bld0 = time.perf_counter()
        tmr.start("Fock matrix build")
        assert v_xc_a is not None
        if not cfg.open_shell:
            e1_j, f_ao_a = fock_build_closed_gpu(
                f_hj_packed, p_tot_j, h_tot_j, v_xc_a, iu_j, ju_j, m, v_bias_a_j
            )
            f_ao_b = None
        else:
            assert v_xc_b is not None
            e1_j, f_ao_a, f_ao_b = fock_build_open_gpu(
                f_hj_packed, p_tot_j, h_tot_j, v_xc_a, v_xc_b, iu_j, ju_j, m, v_bias_a_j, v_bias_b_j
            )
        if sync_sections:
            sync_jax((f_ao_a, f_ao_b))
        tmr.pause("Fock matrix build")
        rec.build_s = time.perf_counter() - t_bld0

        t_acc0 = time.perf_counter()
        tmr.start("SCF acceleration setup")
        diis_max_a = diis_avg_a = diis_max_b = diis_avg_b = None
        diis_error = 1.0e10
        gdm_precomputed: _GDMPrecomputed | None = None
        use_anchored_fon = (
            f64_eigh_latched
            and (not use_cpu_eigh)
            and (not use_host_diis_ring)
            and (fon_anchor_ao_a is not None)
            and (fon_anchor_on_a is not None)
            and ((not cfg.open_shell) or (fon_anchor_ao_b is not None and fon_anchor_on_b is not None))
            and (fon_anchor_age < 8)
            and (fon_anchor_df_max < 2.0e-2)
            and (prev_diis_error > 2.0e-5)
        )

        if gdm_active:
            assert gdm_c_occ_a is not None and gdm_c_virt_a is not None
            if not cfg.open_shell:
                if use_anchored_fon and fon_anchor_ao_a is not None and fon_anchor_on_a is not None:
                    f_on_cur_a, g_fov_a_j, g_eo_a_j, g_ev_a_j, hp_j = gdm_fock_and_grad_anchored_closed_gpu(
                        f_ao_a, gdm_c_occ_a, gdm_c_virt_a, x_mat_j,
                        fon_anchor_ao_a, fon_anchor_on_a, occ_f_j, e1_j, e2_j, exc_iter_j,
                    )
                    hp = np.asarray(hp_j, dtype=np.float64)
                    fon_anchor_age += 1
                    fon_anchor_df_max = float(hp[5])
                else:
                    f_on_cur_a, g_fov_a_j, g_eo_a_j, g_ev_a_j, hp_j = gdm_fock_and_grad_closed_gpu(
                        f_ao_a, gdm_c_occ_a, gdm_c_virt_a, x_mat_j, occ_f_j, e1_j, e2_j, exc_iter_j
                    )
                    hp = np.asarray(hp_j, dtype=np.float64)
                    if f64_eigh_latched and (not use_cpu_eigh) and (not use_host_diis_ring):
                        fon_anchor_ao_a = f_ao_a
                        fon_anchor_on_a = f_on_cur_a
                        fon_anchor_age = 0
                        fon_anchor_df_max = 0.0
                e1_iter, e2_val, exc_raw, diis_max_a, diis_avg_a = (
                    float(hp[0]), float(hp[1]), float(hp[2]), float(hp[3]), float(hp[4]),
                )
                diis_error = diis_max_a
                gdm_precomputed = (f_on_cur_a, g_fov_a_j, g_eo_a_j, g_ev_a_j, None, None, None, None)
            else:
                assert gdm_c_occ_b is not None and gdm_c_virt_b is not None and f_ao_b is not None
                if (
                    use_anchored_fon
                    and fon_anchor_ao_a is not None
                    and fon_anchor_on_a is not None
                    and fon_anchor_ao_b is not None
                    and fon_anchor_on_b is not None
                ):
                    (
                        f_on_cur_a, g_fov_a_j, g_eo_a_j, g_ev_a_j,
                        f_on_cur_b, g_fov_b_j, g_eo_b_j, g_ev_b_j,
                        hp_j,
                    ) = gdm_fock_and_grad_anchored_open_gpu(
                        f_ao_a, f_ao_b, gdm_c_occ_a, gdm_c_virt_a, gdm_c_occ_b, gdm_c_virt_b,
                        x_mat_j, fon_anchor_ao_a, fon_anchor_on_a, fon_anchor_ao_b, fon_anchor_on_b,
                        e1_j, e2_j, exc_iter_j,
                    )
                    hp = np.asarray(hp_j, dtype=np.float64)
                    fon_anchor_age += 1
                    fon_anchor_df_max = float(hp[7])
                else:
                    (
                        f_on_cur_a, g_fov_a_j, g_eo_a_j, g_ev_a_j,
                        f_on_cur_b, g_fov_b_j, g_eo_b_j, g_ev_b_j,
                        hp_j,
                    ) = gdm_fock_and_grad_open_gpu(
                        f_ao_a, f_ao_b, gdm_c_occ_a, gdm_c_virt_a, gdm_c_occ_b, gdm_c_virt_b,
                        x_mat_j, e1_j, e2_j, exc_iter_j,
                    )
                    hp = np.asarray(hp_j, dtype=np.float64)
                    if f64_eigh_latched and (not use_cpu_eigh) and (not use_host_diis_ring):
                        fon_anchor_ao_a = f_ao_a
                        fon_anchor_on_a = f_on_cur_a
                        fon_anchor_ao_b = f_ao_b
                        fon_anchor_on_b = f_on_cur_b
                        fon_anchor_age = 0
                        fon_anchor_df_max = 0.0
                e1_iter, e2_val, exc_raw, diis_max_a, diis_avg_a, diis_max_b, diis_avg_b = (
                    float(hp[0]), float(hp[1]), float(hp[2]),
                    float(hp[3]), float(hp[4]), float(hp[5]), float(hp[6]),
                )
                diis_error = max(diis_max_a, diis_max_b)
                gdm_precomputed = (
                    f_on_cur_a, g_fov_a_j, g_eo_a_j, g_ev_a_j,
                    f_on_cur_b, g_fov_b_j, g_eo_b_j, g_ev_b_j,
                )
            exc_iter = exc_raw if need_exc_iter else 0.0
            e_iter = e1_iter + e2_val + enuc + ens + exc_iter
        elif conver_method != 1:
            diis_head = (diis_head + 1) % ndiis
            diis_head_j = jnp.asarray(diis_head, dtype=jnp.int32)
            if use_host_diis_ring:
                assert fock_ring_a_np is not None and err_ring_a_np is not None
                active_slots = list(slot_order)
                if diis_head not in active_slots:
                    active_slots.append(diis_head)
                all_dots = np.zeros(ndiis, dtype=np.float64)
                if not cfg.open_shell:
                    if cur_c_on_occ_a is not None:
                        fon_a64, comm_a32, hp_j = diis_commut_occ_host_gpu(
                            f_ao_a, cur_c_on_occ_a, occ_f_j, x_mat_j, e1_j, e2_j, exc_iter_j, use_f32=early_f32_la
                        )
                    else:
                        fon_a64, comm_a32, hp_j = diis_commut_ao_host_gpu(
                            f_ao_a, rho_a_j, x_mat_j, y_mat_j, e1_j, e2_j, exc_iter_j, use_f32=early_f32_la
                        )
                    fon_a_h, comm_a_h, hp_h = jax.device_get((fon_a64, comm_a32, hp_j))
                    hp = np.asarray(hp_h, dtype=np.float64)
                    e1_iter, e2_val, exc_raw, diis_max_a, diis_avg_a = (
                        float(hp[0]), float(hp[1]), float(hp[2]), float(hp[3]), float(hp[4]),
                    )
                    fock_ring_a_np[diis_head] = np.asarray(fon_a_h, dtype=np.float64).ravel()
                    comm_a_flat = np.asarray(comm_a_h, dtype=np.float32).ravel()
                    err_ring_a_np[diis_head] = comm_a_flat
                    for sl in active_slots:
                        all_dots[sl] = -float(np.dot(err_ring_a_np[sl], comm_a_flat))
                    diis_error = diis_max_a
                else:
                    assert rho_b_j is not None and f_ao_b is not None and fock_ring_b_np is not None and err_ring_b_np is not None
                    one_j = jnp.asarray(1.0, dtype=jnp.float64)
                    if cur_c_on_occ_a is not None and cur_c_on_occ_b is not None:
                        fon_a64, comm_a32, hp_a = diis_commut_occ_host_gpu(
                            f_ao_a, cur_c_on_occ_a, one_j, x_mat_j, e1_j, e2_j, exc_iter_j, use_f32=early_f32_la
                        )
                        fon_b64, comm_b32, hp_b = diis_commut_occ_host_gpu(
                            f_ao_b, cur_c_on_occ_b, one_j, x_mat_j, e1_j, e2_j, exc_iter_j, use_f32=early_f32_la
                        )
                    else:
                        fon_a64, comm_a32, hp_a = diis_commut_ao_host_gpu(
                            f_ao_a, rho_a_j, x_mat_j, y_mat_j, e1_j, e2_j, exc_iter_j, use_f32=early_f32_la
                        )
                        fon_b64, comm_b32, hp_b = diis_commut_ao_host_gpu(
                            f_ao_b, rho_b_j, x_mat_j, y_mat_j, e1_j, e2_j, exc_iter_j, use_f32=early_f32_la
                        )
                    fon_a_h, comm_a_h, hpa_h, fon_b_h, comm_b_h, hpb_h = jax.device_get(
                        (fon_a64, comm_a32, hp_a, fon_b64, comm_b32, hp_b)
                    )
                    hpa = np.asarray(hpa_h, dtype=np.float64)
                    hpb = np.asarray(hpb_h, dtype=np.float64)
                    e1_iter, e2_val, exc_raw, diis_max_a, diis_avg_a = (
                        float(hpa[0]), float(hpa[1]), float(hpa[2]), float(hpa[3]), float(hpa[4]),
                    )
                    diis_max_b, diis_avg_b = float(hpb[3]), float(hpb[4])
                    fock_ring_a_np[diis_head] = np.asarray(fon_a_h, dtype=np.float64).ravel()
                    comm_a_flat = np.asarray(comm_a_h, dtype=np.float32).ravel()
                    err_ring_a_np[diis_head] = comm_a_flat
                    fock_ring_b_np[diis_head] = np.asarray(fon_b_h, dtype=np.float64).ravel()
                    comm_b_flat = np.asarray(comm_b_h, dtype=np.float32).ravel()
                    err_ring_b_np[diis_head] = comm_b_flat
                    for sl in active_slots:
                        all_dots[sl] = -(
                            float(np.dot(err_ring_a_np[sl], comm_a_flat))
                            + float(np.dot(err_ring_b_np[sl], comm_b_flat))
                        )
                    diis_error = max(diis_max_a, diis_max_b)
            elif not cfg.open_shell:
                assert fock_ring_a is not None and err_ring_a is not None
                if cur_c_on_occ_a is not None:
                    if use_anchored_fon and fon_anchor_ao_a is not None and fon_anchor_on_a is not None:
                        fock_ring_a, err_ring_a, host_pack = diis_setup_occ_anchored_closed_gpu(
                            f_ao_a, cur_c_on_occ_a, occ_f_j, x_mat_j,
                            fon_anchor_ao_a, fon_anchor_on_a, diis_head_j,
                            fock_ring_a, err_ring_a, e1_j, e2_j, exc_iter_j,
                        )
                        hp = np.asarray(host_pack, dtype=np.float64)
                        fon_anchor_age += 1
                        fon_anchor_df_max = float(hp[5])
                        all_dots = hp[6:]
                    else:
                        fock_ring_a, err_ring_a, host_pack = diis_setup_occ_closed_gpu(
                            f_ao_a, cur_c_on_occ_a, occ_f_j, x_mat_j, diis_head_j,
                            fock_ring_a, err_ring_a, e1_j, e2_j, exc_iter_j,
                            use_f32=early_f32_la,
                        )
                        if f64_eigh_latched and (not use_cpu_eigh):
                            fon_anchor_ao_a = f_ao_a
                            fon_anchor_on_a = fock_ring_a[diis_head]
                            fon_anchor_age = 0
                            fon_anchor_df_max = 0.0
                        hp = np.asarray(host_pack, dtype=np.float64)
                        all_dots = hp[5:]
                else:
                    fock_ring_a, err_ring_a, host_pack = diis_setup_ao_closed_gpu(
                        f_ao_a, rho_a_j, x_mat_j, y_mat_j, diis_head_j,
                        fock_ring_a, err_ring_a, e1_j, e2_j, exc_iter_j,
                        use_f32=early_f32_la,
                    )
                    hp = np.asarray(host_pack, dtype=np.float64)
                    all_dots = hp[5:]
                e1_iter, e2_val, exc_raw, diis_max_a, diis_avg_a = (
                    float(hp[0]), float(hp[1]), float(hp[2]), float(hp[3]), float(hp[4]),
                )
                diis_error = diis_max_a
            else:
                assert (
                    rho_b_j is not None
                    and f_ao_b is not None
                    and fock_ring_a is not None
                    and err_ring_a is not None
                    and fock_ring_b is not None
                    and err_ring_b is not None
                )
                if cur_c_on_occ_a is not None and cur_c_on_occ_b is not None:
                    if (
                        use_anchored_fon
                        and fon_anchor_ao_a is not None
                        and fon_anchor_on_a is not None
                        and fon_anchor_ao_b is not None
                        and fon_anchor_on_b is not None
                    ):
                        fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, host_pack = diis_setup_occ_anchored_open_gpu(
                            f_ao_a, f_ao_b, cur_c_on_occ_a, cur_c_on_occ_b, x_mat_j,
                            fon_anchor_ao_a, fon_anchor_on_a, fon_anchor_ao_b, fon_anchor_on_b,
                            diis_head_j, fock_ring_a, err_ring_a, fock_ring_b, err_ring_b,
                            e1_j, e2_j, exc_iter_j,
                        )
                        hp = np.asarray(host_pack, dtype=np.float64)
                        fon_anchor_age += 1
                        fon_anchor_df_max = float(hp[7])
                        all_dots = hp[8:]
                    else:
                        fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, host_pack = diis_setup_occ_open_gpu(
                            f_ao_a, f_ao_b, cur_c_on_occ_a, cur_c_on_occ_b, x_mat_j, diis_head_j,
                            fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, e1_j, e2_j, exc_iter_j,
                            use_f32=early_f32_la,
                        )
                        if f64_eigh_latched and (not use_cpu_eigh):
                            fon_anchor_ao_a = f_ao_a
                            fon_anchor_on_a = fock_ring_a[diis_head]
                            fon_anchor_ao_b = f_ao_b
                            fon_anchor_on_b = fock_ring_b[diis_head]
                            fon_anchor_age = 0
                            fon_anchor_df_max = 0.0
                        hp = np.asarray(host_pack, dtype=np.float64)
                        all_dots = hp[7:]
                else:
                    fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, host_pack = diis_setup_ao_open_gpu(
                        f_ao_a, f_ao_b, rho_a_j, rho_b_j, x_mat_j, y_mat_j, diis_head_j,
                        fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, e1_j, e2_j, exc_iter_j,
                        use_f32=early_f32_la,
                    )
                    hp = np.asarray(host_pack, dtype=np.float64)
                    all_dots = hp[7:]
                e1_iter, e2_val, exc_raw, diis_max_a, diis_avg_a, diis_max_b, diis_avg_b = (
                    float(hp[0]), float(hp[1]), float(hp[2]),
                    float(hp[3]), float(hp[4]), float(hp[5]), float(hp[6]),
                )
                diis_error = max(diis_max_a, diis_max_b)

            exc_iter = exc_raw if need_exc_iter else 0.0
            e_iter = e1_iter + e2_val + enuc + ens + exc_iter

            slot_order.append(diis_head)
            if len(slot_order) > ndiis:
                slot_order.pop(0)
                emat_win = emat_win[1:, 1:].copy()

            ndiist = len(slot_order)
            row_vals = all_dots[slot_order]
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
        else:
            hp = np.asarray(jnp.stack([e1_j, e2_j, exc_iter_j]), dtype=np.float64)
            e1_iter, e2_val, exc_raw = float(hp[0]), float(hp[1]), float(hp[2])
            exc_iter = exc_raw if need_exc_iter else 0.0
            e_iter = e1_iter + e2_val + enuc + ens + exc_iter

        tmr.pause("SCF acceleration setup")
        rec.accel_setup_s = time.perf_counter() - t_acc0

        # Engage L-BFGS Geometric Direct Minimization (GDM/SOSCF) automatically if Pulay DIIS stalls/oscillates
        if (not gdm_active) and gdm_eligible and (niter >= 10):
            if gdm_diis_cooldown > 0:
                gdm_diis_cooldown -= 1
            if diis_error < 0.70 * diis_best_err:
                diis_best_err = diis_error
                diis_stall_count = 0
            else:
                diis_stall_count += 1
            if (
                (gdm_diis_cooldown == 0)
                and (last_c_on_a is not None)
                and ((not cfg.open_shell) or (last_c_on_b is not None))
                and (
                    (niter >= 16 and diis_stall_count >= 4 and diis_error > 1.5e-3)
                    or (niter >= 24 and diis_error > 5.0e-4 and diis_stall_count >= 4)
                )
            ):
                gdm_active = True
                f64_eigh_latched = True
                c_on_a_orth = gdm_orthonormalize_gpu(last_c_on_a)
                gdm_c_occ_a = c_on_a_orth[:, :nco]
                gdm_c_virt_a = c_on_a_orth[:, nco:]
                if cfg.open_shell and last_c_on_b is not None:
                    c_on_b_orth = gdm_orthonormalize_gpu(last_c_on_b)
                    gdm_c_occ_b = c_on_b_orth[:, :nco_b]
                    gdm_c_virt_b = c_on_b_orth[:, nco_b:]
                gdm_s_hist.clear()
                gdm_y_hist.clear()
                gdm_rho_hist.clear()
                gdm_prev_g = None
                gdm_prev_step = None
                gdm_best_e = 1.0e30
                gdm_best_state = None
                gdm_trust_rad = 0.30
                gdm_reject_streak = 0
                gdm_iters = 0
                gdm_basin_refreshed = False

        gdm_step_rejected = False
        if gdm_active:
            t_ext0 = time.perf_counter()
            tmr.start("SCF acceleration")
            if gdm_precomputed is not None:
                (
                    f_on_cur_a, g_fov_a_j, g_eo_a_j, g_ev_a_j,
                    f_on_cur_b, g_fov_b_j, g_eo_b_j, g_ev_b_j,
                ) = gdm_precomputed
            else:
                f_on_cur_a = gdm_fock_to_on_gpu(f_ao_a, x_mat_j)
                f_on_cur_b = gdm_fock_to_on_gpu(f_ao_b, x_mat_j) if (cfg.open_shell and f_ao_b is not None) else None
                g_fov_a_j = g_eo_a_j = g_ev_a_j = None
                g_fov_b_j = g_eo_b_j = g_ev_b_j = None
            gdm_last_fon_a = f_on_cur_a
            gdm_last_fon_b = f_on_cur_b
            tmr.pause("SCF acceleration")
            rec.accel_extrap_s = time.perf_counter() - t_ext0

            t_diag0 = time.perf_counter()
            tmr.start("SCF - Fock Diagonalization (sum)")
            e_tol_bt = 1.0e-9 if f64_xc_latched else 5.0e-6
            if need_exc_iter and (gdm_best_state is not None) and (e_iter > gdm_best_e + e_tol_bt):
                # Trial step raised E_KS -> exact quadratic backtrack monotonically from best saved orbitals!
                gdm_step_rejected = True
                gdm_reject_streak += 1
                gdm_trust_rad = max(0.02, 0.50 * gdm_trust_rad)
                (
                    b_co_a, b_cv_a, b_co_b, b_cv_b,
                    b_eo_a, b_ev_a, b_eo_b, b_ev_b,
                    b_g, b_step, b_sd,
                ) = gdm_best_state
                if gdm_reject_streak == 1:
                    slope_bt = gdm_pair_dot(b_g, b_step)
                    denom_bt = (e_iter - gdm_best_e) - slope_bt
                    if slope_bt < 0.0 and denom_bt > 1.0e-14:
                        lam_bt = float(np.clip(-0.5 * slope_bt / denom_bt, 0.15, 0.50))
                    else:
                        lam_bt = 0.35
                    step_a_np = b_step[0] * lam_bt
                    step_b_np = (b_step[1] * lam_bt) if b_step[1] is not None else None
                else:
                    if gdm_reject_streak >= 3:
                        gdm_s_hist.clear()
                        gdm_y_hist.clear()
                        gdm_rho_hist.clear()
                    use_dir = b_sd if gdm_reject_streak >= 2 else b_step
                    scale_bt = 0.35 ** gdm_reject_streak
                    step_a_np = use_dir[0] * scale_bt
                    step_b_np = (use_dir[1] * scale_bt) if use_dir[1] is not None else None
                max_s = float(np.max(np.abs(step_a_np)))
                if step_b_np is not None:
                    max_s = max(max_s, float(np.max(np.abs(step_b_np))))
                if max_s > gdm_trust_rad and max_s > 0.0:
                    fac = gdm_trust_rad / max_s
                    step_a_np = step_a_np * fac
                    if step_b_np is not None:
                        step_b_np = step_b_np * fac
                gdm_prev_g = b_g
                gdm_prev_step = (step_a_np, step_b_np)
                if cfg.open_shell and b_co_b is not None and b_cv_b is not None and step_b_np is not None:
                    assert b_eo_b is not None and b_ev_b is not None
                    gdm_c_occ_a, gdm_c_virt_a, gdm_c_occ_b, gdm_c_virt_b = gdm_geodesic_rotate_open_gpu(
                        b_co_a, b_cv_a, jnp.asarray(step_a_np, dtype=jnp.float64),
                        b_co_b, b_cv_b, jnp.asarray(step_b_np, dtype=jnp.float64),
                    )
                    eorbs_a_j = jnp.concatenate([b_eo_a, b_ev_a])
                    c_on_a = jnp.concatenate([gdm_c_occ_a, gdm_c_virt_a], axis=1)
                    eorbs_b_j = jnp.concatenate([b_eo_b, b_ev_b])
                    c_on_b = jnp.concatenate([gdm_c_occ_b, gdm_c_virt_b], axis=1)
                else:
                    gdm_c_occ_a, gdm_c_virt_a = gdm_geodesic_rotate_gpu(
                        b_co_a, b_cv_a, jnp.asarray(step_a_np, dtype=jnp.float64)
                    )
                    eorbs_a_j = jnp.concatenate([b_eo_a, b_ev_a])
                    c_on_a = jnp.concatenate([gdm_c_occ_a, gdm_c_virt_a], axis=1)
                    c_on_b = None
            else:
                assert gdm_c_occ_a is not None and gdm_c_virt_a is not None
                gdm_reject_streak = 0
                occ_scale = 2.0 if cfg.open_shell else 4.0
                # Fast exact-unitary pseudo-canonicalization ONCE at GDM entry & ONCE entering quadratic basin
                do_pc_refresh = (gdm_iters == 0) or (
                    (not gdm_basin_refreshed) and (gdm_iters >= 6) and (diis_error < 3.0e-3)
                )
                if do_pc_refresh:
                    if gdm_iters > 0:
                        gdm_basin_refreshed = True
                        gdm_s_hist.clear()
                        gdm_y_hist.clear()
                        gdm_rho_hist.clear()
                        gdm_prev_g = None
                        gdm_prev_step = None
                    gdm_c_occ_a, gdm_c_virt_a, eps_o_a, eps_v_a, f_ov_a_j = gdm_pseudo_canon_fast_gpu(
                        gdm_c_occ_a, gdm_c_virt_a, f_on_cur_a
                    )
                    if cfg.open_shell:
                        assert gdm_c_occ_b is not None and gdm_c_virt_b is not None and f_on_cur_b is not None
                        gdm_c_occ_b, gdm_c_virt_b, eps_o_b, eps_v_b, f_ov_b_j = gdm_pseudo_canon_fast_gpu(
                            gdm_c_occ_b, gdm_c_virt_b, f_on_cur_b
                        )
                    else:
                        eps_o_b = eps_v_b = f_ov_b_j = None
                elif g_fov_a_j is not None and g_eo_a_j is not None and g_ev_a_j is not None:
                    f_ov_a_j, eps_o_a, eps_v_a = g_fov_a_j, g_eo_a_j, g_ev_a_j
                    f_ov_b_j, eps_o_b, eps_v_b = g_fov_b_j, g_eo_b_j, g_ev_b_j
                else:
                    f_ov_a_j, eps_o_a, eps_v_a = gdm_eval_grad_diag_gpu(gdm_c_occ_a, gdm_c_virt_a, f_on_cur_a)
                    if cfg.open_shell:
                        assert gdm_c_occ_b is not None and gdm_c_virt_b is not None and f_on_cur_b is not None
                        f_ov_b_j, eps_o_b, eps_v_b = gdm_eval_grad_diag_gpu(gdm_c_occ_b, gdm_c_virt_b, f_on_cur_b)
                    else:
                        eps_o_b = eps_v_b = f_ov_b_j = None

                f_ov_b_np: np.ndarray | None
                eo_b_np: np.ndarray | None
                ev_b_np: np.ndarray | None
                if cfg.open_shell:
                    assert f_ov_b_j is not None and eps_o_b is not None and eps_v_b is not None
                    f_ov_a_np, eo_a_np, ev_a_np, f_ov_b_np, eo_b_np, ev_b_np = (
                        np.asarray(x, dtype=np.float64)
                        for x in jax.device_get((f_ov_a_j, eps_o_a, eps_v_a, f_ov_b_j, eps_o_b, eps_v_b))
                    )
                else:
                    f_ov_b_np = eo_b_np = ev_b_np = None
                    f_ov_a_np, eo_a_np, ev_a_np = (
                        np.asarray(x, dtype=np.float64)
                        for x in jax.device_get((f_ov_a_j, eps_o_a, eps_v_a))
                    )

                # Exact orbital gradient G = 2 * occ * F_ov and diagonal preconditioner H_diag
                g_a_np = occ_scale * f_ov_a_np
                h_a_np = occ_scale * np.maximum(ev_a_np[None, :] - eo_a_np[:, None], 0.015)
                if cfg.open_shell and f_ov_b_np is not None and eo_b_np is not None and ev_b_np is not None:
                    g_b_np: np.ndarray | None = occ_scale * f_ov_b_np
                    h_b_np: np.ndarray | None = occ_scale * np.maximum(ev_b_np[None, :] - eo_b_np[:, None], 0.015)
                else:
                    g_b_np = None
                    h_b_np = None
                g_cur_np = (g_a_np, g_b_np)
                h_cur_np = (h_a_np, h_b_np)

                if gdm_prev_g is not None and gdm_prev_step is not None:
                    y_a = g_a_np - gdm_prev_g[0]
                    y_b = (g_b_np - gdm_prev_g[1]) if (g_b_np is not None and gdm_prev_g[1] is not None) else None
                    y_pair = (y_a, y_b)
                    sy = gdm_pair_dot(gdm_prev_step, y_pair)
                    ss = gdm_pair_dot(gdm_prev_step, gdm_prev_step)
                    yy = gdm_pair_dot(y_pair, y_pair)
                    if sy > 1.0e-12 * np.sqrt(max(ss * yy, 1.0e-30)):
                        gdm_s_hist.append(gdm_prev_step)
                        gdm_y_hist.append(y_pair)
                        gdm_rho_hist.append(1.0 / sy)
                        if len(gdm_s_hist) > 12:
                            gdm_s_hist.pop(0)
                            gdm_y_hist.pop(0)
                            gdm_rho_hist.pop(0)

                p_dir, did_reset = gdm_lbfgs_direction(g_cur_np, h_cur_np, gdm_s_hist, gdm_y_hist, gdm_rho_hist)
                if did_reset:
                    gdm_s_hist.clear()
                    gdm_y_hist.clear()
                    gdm_rho_hist.clear()

                sd_dir = (
                    -(g_a_np / h_a_np),
                    (-(g_b_np / h_b_np)) if (g_b_np is not None and h_b_np is not None) else None,
                )
                max_p = float(np.max(np.abs(p_dir[0])))
                if p_dir[1] is not None:
                    max_p = max(max_p, float(np.max(np.abs(p_dir[1]))))
                if max_p > gdm_trust_rad and max_p > 0.0:
                    fac = gdm_trust_rad / max_p
                    step_a_np = p_dir[0] * fac
                    step_b_np = (p_dir[1] * fac) if p_dir[1] is not None else None
                    was_clamped = True
                else:
                    step_a_np = p_dir[0]
                    step_b_np = p_dir[1]
                    was_clamped = False

                cur_co_a, cur_cv_a = gdm_c_occ_a, gdm_c_virt_a
                cur_co_b, cur_cv_b = gdm_c_occ_b, gdm_c_virt_b
                if need_exc_iter:
                    if was_clamped and gdm_best_state is not None and (e_iter < gdm_best_e - 1.0e-5):
                        gdm_trust_rad = min(0.50, 1.35 * gdm_trust_rad)
                    gdm_best_e = e_iter
                    gdm_best_state = (
                        cur_co_a, cur_cv_a, cur_co_b, cur_cv_b,
                        eps_o_a, eps_v_a, eps_o_b, eps_v_b,
                        g_cur_np, (step_a_np, step_b_np), sd_dir,
                    )

                gdm_prev_g = g_cur_np
                gdm_prev_step = (step_a_np, step_b_np)
                gdm_iters += 1

                if cfg.open_shell and cur_co_b is not None and cur_cv_b is not None and step_b_np is not None:
                    assert eps_o_b is not None and eps_v_b is not None
                    gdm_c_occ_a, gdm_c_virt_a, gdm_c_occ_b, gdm_c_virt_b = gdm_geodesic_rotate_open_gpu(
                        cur_co_a, cur_cv_a, jnp.asarray(step_a_np, dtype=jnp.float64),
                        cur_co_b, cur_cv_b, jnp.asarray(step_b_np, dtype=jnp.float64),
                    )
                    eorbs_a_j = jnp.concatenate([eps_o_a, eps_v_a])
                    c_on_a = jnp.concatenate([gdm_c_occ_a, gdm_c_virt_a], axis=1)
                    eorbs_b_j = jnp.concatenate([eps_o_b, eps_v_b])
                    c_on_b = jnp.concatenate([gdm_c_occ_b, gdm_c_virt_b], axis=1)
                else:
                    gdm_c_occ_a, gdm_c_virt_a = gdm_geodesic_rotate_gpu(
                        cur_co_a, cur_cv_a, jnp.asarray(step_a_np, dtype=jnp.float64)
                    )
                    eorbs_a_j = jnp.concatenate([eps_o_a, eps_v_a])
                    c_on_a = jnp.concatenate([gdm_c_occ_a, gdm_c_virt_a], axis=1)
                    c_on_b = None

            last_c_on_a = c_on_a
            last_c_on_b = c_on_b
            if sync_sections:
                sync_jax((c_on_a, c_on_b))
            tmr.pause("SCF - Fock Diagonalization (sum)")
            rec.diag_s = time.perf_counter() - t_diag0
        else:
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
                w_ring_np = np.zeros(ndiis, dtype=np.float64)
                for idx_w, sl in enumerate(slot_order):
                    w_ring_np[sl] = weights_c[idx_w]
                if use_host_diis_ring:
                    assert fock_ring_a_np is not None
                    f_acc_a = np.zeros(m_on * m_on, dtype=np.float64)
                    for idx_w, sl in enumerate(slot_order):
                        wv = float(weights_c[idx_w])
                        if wv != 0.0:
                            sp_blas.daxpy(fock_ring_a_np[sl], f_acc_a, a=wv)
                    f_on_a = jnp.asarray(f_acc_a.reshape(m_on, m_on), dtype=jnp.float64)
                    if cfg.open_shell:
                        assert fock_ring_b_np is not None
                        f_acc_b = np.zeros(m_on * m_on, dtype=np.float64)
                        for idx_w, sl in enumerate(slot_order):
                            wv = float(weights_c[idx_w])
                            if wv != 0.0:
                                sp_blas.daxpy(fock_ring_b_np[sl], f_acc_b, a=wv)
                        f_on_b = jnp.asarray(f_acc_b.reshape(m_on, m_on), dtype=jnp.float64)
                    else:
                        f_on_b = None
                elif cfg.open_shell:
                    assert fock_ring_a is not None and fock_ring_b is not None
                    w_ring_j = jnp.asarray(w_ring_np, dtype=jnp.float64)
                    f_on_a, f_on_b = diis_extrapolate_fock_open_gpu(w_ring_j, fock_ring_a, fock_ring_b)
                else:
                    assert fock_ring_a is not None
                    w_ring_j = jnp.asarray(w_ring_np, dtype=jnp.float64)
                    f_on_a = diis_extrapolate_fock_gpu(w_ring_j, fock_ring_a)
                    f_on_b = None
            else:
                is_first_damp = (niter == 1) or (not has_damped)
                if cfg.open_shell:
                    assert f_ao_b is not None and fock_damped_b is not None
                    fock_damped_a, f_on_a, fock_damped_b, f_on_b = damp_fock_to_on_open_gpu(
                        f_ao_a, fock_damped_a, f_ao_b, fock_damped_b, cfg.damping_factor, is_first_damp, x_mat_j,
                        use_f32=early_f32_la,
                    )
                else:
                    fock_damped_a, f_on_a = damp_fock_to_on_gpu(
                        f_ao_a, fock_damped_a, cfg.damping_factor, is_first_damp, x_mat_j,
                        use_f32=early_f32_la,
                    )
                    f_on_b = None
                has_damped = True

            ls_applied = cfg.level_shift and (niter == 1 or hl_gap < cfg.lvl_shift_cut)
            if ls_applied:
                eye_m = jnp.eye(f_on_a.shape[0], dtype=jnp.float64)
                if cur_c_on_occ_a is not None:
                    p_occ_a = jnp.matmul(cur_c_on_occ_a, cur_c_on_occ_a.T)
                else:
                    occ_f_ls = 1.0 if cfg.open_shell else 2.0
                    p_occ_a = (y_mat_j.T @ (rho_a_j @ y_mat_j)) / occ_f_ls
                f_on_a = f_on_a + cfg.lvl_shift_en * (eye_m - p_occ_a)
                if cfg.open_shell and f_on_b is not None:
                    if cur_c_on_occ_b is not None:
                        p_occ_b = jnp.matmul(cur_c_on_occ_b, cur_c_on_occ_b.T)
                    else:
                        assert rho_b_j is not None
                        p_occ_b = y_mat_j.T @ (rho_b_j @ y_mat_j)
                    f_on_b = f_on_b + cfg.lvl_shift_en * (eye_m - p_occ_b)

            if sync_sections:
                sync_jax((f_on_a, f_on_b))
            tmr.pause("SCF acceleration")
            rec.accel_extrap_s = time.perf_counter() - t_ext0

            # 6. Diagonalization (`SCF - Fock Diagonalization (sum)`): CPU LAPACK `dsyevd` for `M < 450`, adaptive FP32->FP64 GPU `eigh` for `M >= 450`
            t_diag0 = time.perf_counter()
            tmr.start("SCF - Fock Diagonalization (sum)")
            if use_cpu_eigh:
                ea_cpu, ca_cpu = diag_symmetric_cpu(np.asarray(f_on_a))
                eorbs_a_j = jnp.asarray(ea_cpu, dtype=jnp.float64)
                c_on_a = jnp.asarray(ca_cpu, dtype=jnp.float64)
                if cfg.open_shell:
                    assert f_on_b is not None
                    eb_cpu, cb_cpu = diag_symmetric_cpu(np.asarray(f_on_b))
                    eorbs_b_j = jnp.asarray(eb_cpu, dtype=jnp.float64)
                    c_on_b = jnp.asarray(cb_cpu, dtype=jnp.float64)
                else:
                    c_on_b = None
            else:
                if (not f64_eigh_latched) and fine_xc_latched and (
                    (conver_method != 1 and diis_error < 1.5e-3)
                    or (conver_method == 1 and rho_diff < 5.0e-4)
                    or (niter >= 60)
                    or (nmax_cur > 10 and niter >= nmax_cur - 4)
                ):
                    f64_eigh_latched = True
                if cfg.open_shell:
                    assert f_on_b is not None
                    if (
                        f64_eigh_latched
                        and tc_eigh_ok
                        and (last_hl_gap > 3.0e-3)
                        and (m_on >= 450)
                        and (0 < nco < m_on)
                        and (0 < nco_b < m_on)
                    ):
                        from lio_jax.backends.tc_linalg import tc_eigh_occupied_f64_gpu

                        ea_p, ca_p, ra_p = tc_eigh_occupied_f64_gpu(f_on_a, nco)
                        eb_p, cb_p, rb_p = tc_eigh_occupied_f64_gpu(f_on_b, nco_b)
                        if max(float(ra_p), float(rb_p)) < 1.0e-8:
                            eorbs_a_j, c_on_a, eorbs_b_j, c_on_b = ea_p, ca_p, eb_p, cb_p
                        else:
                            tc_eigh_ok = False
                            eorbs_a_j, c_on_a, eorbs_b_j, c_on_b = diag_fock_open_gpu(f_on_a, f_on_b)
                    else:
                        diag_open_fn = diag_fock_open_gpu if f64_eigh_latched else diag_fock_open_gpu_f32
                        eorbs_a_j, c_on_a, eorbs_b_j, c_on_b = diag_open_fn(f_on_a, f_on_b)
                else:
                    if (
                        f64_eigh_latched
                        and tc_eigh_ok
                        and (last_hl_gap > 3.0e-3)
                        and (m_on >= 450)
                        and (0 < nco < m_on)
                    ):
                        from lio_jax.backends.tc_linalg import tc_eigh_occupied_f64_gpu

                        ea_p, ca_p, ra_p = tc_eigh_occupied_f64_gpu(f_on_a, nco)
                        if float(ra_p) < 1.0e-8:
                            eorbs_a_j, c_on_a = ea_p, ca_p
                        else:
                            tc_eigh_ok = False
                            eorbs_a_j, c_on_a = diag_fock_on_gpu(f_on_a)
                    else:
                        diag_fn = diag_fock_on_gpu if f64_eigh_latched else diag_fock_on_gpu_f32
                        eorbs_a_j, c_on_a = diag_fn(f_on_a)
                    c_on_b = None
            if ls_applied:
                eorbs_a_j = eorbs_a_j.at[nco:].add(-cfg.lvl_shift_en)
                if cfg.open_shell and eorbs_b_j is not None:
                    eorbs_b_j = eorbs_b_j.at[nco_b:].add(-cfg.lvl_shift_en)
            last_c_on_a = c_on_a
            last_c_on_b = c_on_b
            if sync_sections:
                sync_jax((c_on_a, c_on_b))
            tmr.pause("SCF - Fock Diagonalization (sum)")
            rec.diag_s = time.perf_counter() - t_diag0

        # 7. Fused occupied-only MOC + Density + Pack + `rho_diff` (+ `hl_gap`)
        t_dens0 = time.perf_counter()
        tmr.start("Density build")
        if not cfg.open_shell:
            next_c_on_occ_a, next_mo_occ_a, rho_a_new_j, p_tot_new_j, stats_j = post_diag_closed_gpu(
                x_mat_j, c_on_a, eorbs_a_j, p_tot_j, iu_j, ju_j, nco, 2.0,
                use_f32=(not use_cpu_eigh) and (not f64_eigh_latched),
            )
            next_c_on_occ_b = None
            rho_b_new_j = None
            next_mo_occ_b = None
        else:
            assert c_on_b is not None and eorbs_b_j is not None
            (
                next_c_on_occ_a,
                next_c_on_occ_b,
                next_mo_occ_a,
                next_mo_occ_b,
                rho_a_new_j,
                rho_b_new_j,
                p_tot_new_j,
                stats_j,
            ) = post_diag_open_gpu(
                x_mat_j, c_on_a, c_on_b, eorbs_a_j, eorbs_b_j, p_tot_j, iu_j, ju_j, nco, nco_b,
                use_f32=(not use_cpu_eigh) and (not f64_eigh_latched),
            )

        stats_np = np.asarray(stats_j, dtype=np.float64)
        rho_diff = float(stats_np[0])
        last_hl_gap = float(stats_np[1])
        if cfg.level_shift:
            hl_gap = last_hl_gap
        tmr.pause("Density build")
        rec.dens_s = time.perf_counter() - t_dens0

        t_chk0 = time.perf_counter()
        tmr.start("Rho update & check")
        tmr.start("Rho linear search")
        if rho_ls_mode > 1 and niter > 10:
            ep_np = np.asarray(
                coulomb_e1_e2_endpoints_gpu(coulomb, p_tot_j, p_tot_new_j, h_tot_j),
                dtype=np.float64,
            )
            e1_0, de1, e2_0, de2_lin, de2_quad = (
                float(ep_np[0]), float(ep_np[1]), float(ep_np[2]), float(ep_np[3]), float(ep_np[4])
            )

            def _e12_nuc_at_lambda(
                lam: float | np.ndarray,
                *,
                _e1_0=e1_0,
                _e2_0=e2_0,
                _de1=de1,
                _de2_lin=de2_lin,
                _de2_quad=de2_quad,
            ):
                return (_e1_0 + _e2_0 + enuc + ens) + lam * (_de1 + _de2_lin) + (lam * lam) * _de2_quad

            xc_ls_prep: XCLineSearchPrepared | None
            if not cfg.open_shell:
                xc_ls_prep = prepare_xc_line_search_closed(xc_cache_scf, rho_a_j, rho_a_new_j)
            else:
                assert rho_b_j is not None and rho_b_new_j is not None
                xc_ls_prep = prepare_xc_line_search_open(
                    xc_cache_scf, rho_a_j, rho_b_j, rho_a_new_j, rho_b_new_j
                )

            def _full_energy_at_lambda(
                lam: float,
                *,
                _rho_a_j=rho_a_j,
                _rho_a_new_j=rho_a_new_j,
                _rho_b_j=rho_b_j,
                _rho_b_new_j=rho_b_new_j,
            ) -> float:
                if not cfg.open_shell:
                    ra_l = (1.0 - lam) * _rho_a_j + lam * _rho_a_new_j
                    exc_l, _ = evaluate_xc_closed(xc_cache_scf, ra_l, need_fock=False, need_energy=True)
                    ehfx_l, _ = eval_hf_exchange_closed_gpu(cfg, exch_full_fit, exch_lr_fit, ra_l, None)
                    edftu_l = float(eval_dftu_closed_gpu(hubbard_u_spec, ra_l)[0]) if hubbard_u_spec is not None else 0.0
                else:
                    assert _rho_b_j is not None and _rho_b_new_j is not None
                    ra_l = (1.0 - lam) * _rho_a_j + lam * _rho_a_new_j
                    rb_l = (1.0 - lam) * _rho_b_j + lam * _rho_b_new_j
                    exc_l, _, _ = evaluate_xc_open(xc_cache_scf, ra_l, rb_l, need_fock=False, need_energy=True)
                    ehfx_l, _, _ = eval_hf_exchange_open_gpu(cfg, exch_full_fit, exch_lr_fit, ra_l, rb_l, None, None)
                    edftu_l = float(eval_dftu_open_gpu(hubbard_u_spec, ra_l, rb_l)[0]) if hubbard_u_spec is not None else 0.0
                epcm_l = 0.0
                if pcm_cavity is not None:
                    from lio_jax.env.solvation import eval_pcm_scf

                    rt_l_np = np.asarray(ra_l, dtype=np.float64) if not cfg.open_shell else (
                        np.asarray(ra_l, dtype=np.float64) + np.asarray(rb_l, dtype=np.float64)
                    )
                    epcm_l, _, _ = eval_pcm_scf(pcm_cavity, rt_l_np, need_fock=False)
                epol_l = 0.0
                if polarizable_mm is not None:
                    from lio_jax.env.polarizable_mm import eval_polarizable_mm_scf

                    rt_l_np = np.asarray(ra_l, dtype=np.float64) if not cfg.open_shell else (
                        np.asarray(ra_l, dtype=np.float64) + np.asarray(rb_l, dtype=np.float64)
                    )
                    epol_l, _, _ = eval_polarizable_mm_scf(polarizable_mm, rt_l_np, need_fock=False)
                return float(_e12_nuc_at_lambda(lam)) + float(exc_l) + float(ehfx_l) + edftu_l + float(epcm_l) + float(epol_l)

            just_latched_ls_f64 = (not ls_f64_latched) and (rho_diff < 1.0e-4)
            if just_latched_ls_f64:
                ls_f64_latched = True

            def _full_energies_at_lambdas(
                lams_np: np.ndarray,
                *,
                _xc_ls_prep=xc_ls_prep,
                _ls_f64_latched=ls_f64_latched,
            ) -> np.ndarray:
                if _xc_ls_prep is not None and (not has_hf_exch) and (not has_dftu) and (not has_pcm) and (not has_pol_mm):
                    lams_j = jnp.asarray(lams_np, dtype=jnp.float64)
                    exc_vec = eval_xc_line_search_prepared(_xc_ls_prep, lams_j, use_f64=_ls_f64_latched)
                    return _e12_nuc_at_lambda(lams_np) + np.asarray(exc_vec, dtype=np.float64)
                return np.array([_full_energy_at_lambda(float(lv)) for lv in lams_np], dtype=np.float64)

            if ls_first_call:
                ls_pstepsize = 1.0
                ls_first_call = False
            e01 = _full_energies_at_lambdas(np.array([0.0, 1.0], dtype=np.float64))
            ls_elast = float(e01[0])
            e_lam1 = float(e01[1])

            if ls_elast < e_lam1:
                n_cycles = 0
                best_lam = 1.0
                while True:
                    n_cycles += 1
                    lams_grid = ls_pstepsize * (np.arange(11, dtype=np.float64) / 10.0)
                    e_grid = _full_energies_at_lambdas(lams_grid)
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
                ls_elast = float(_full_energies_at_lambdas(np.array([best_lam], dtype=np.float64))[0])
            else:
                best_lam = 1.0
                ls_elast = e_lam1

            e_iter = ls_elast
            rho_a_new_j = (1.0 - best_lam) * rho_a_j + best_lam * rho_a_new_j
            if cfg.open_shell and rho_b_j is not None and rho_b_new_j is not None:
                rho_b_new_j = (1.0 - best_lam) * rho_b_j + best_lam * rho_b_new_j
            if best_lam == 0.0:
                next_mo_occ_a = cur_mo_occ_a
                next_mo_occ_b = cur_mo_occ_b
                next_c_on_occ_a = cur_c_on_occ_a
                next_c_on_occ_b = cur_c_on_occ_b
            elif best_lam != 1.0:
                next_mo_occ_a = None
                next_mo_occ_b = None
                next_c_on_occ_a = None
                next_c_on_occ_b = None
            rho_tot_new_j = rho_a_new_j if not cfg.open_shell else (rho_a_new_j + rho_b_new_j)
            p_tot_new_j, rho_diff_j = pack_density_and_diff_gpu(rho_tot_new_j, p_tot_j, iu_j, ju_j)
            rho_diff = float(rho_diff_j)
        tmr.pause("Rho linear search")

        e_diff = abs(e_iter - evieja)

        if fine_xc_latched and cosx_fine_latched and (not gdm_step_rejected) and (e_diff < cfg.etold):
            if conver_method == 1 or rho_ls_mode > 1:
                converged = rho_diff < cfg.told
            elif gdm_active:
                tight_ok = (rho_diff < cfg.told) and (diis_error < 1.0e-4)
                noise_robust_ok = (
                    (diis_error < 6.0e-5)
                    and (rho_diff < 5.0 * cfg.told)
                    and (e_diff < 5.0e-6)
                )
                converged = tight_ok or noise_robust_ok
            else:
                tight_ok = (rho_diff < cfg.told) and (diis_error < 1.0e-4)
                noise_robust_ok = (
                    (diis_error < 1.0e-4)
                    and (rho_diff < 5.0 * cfg.told)
                    and (e_diff < 5.0e-6)
                )
                converged = tight_ok or noise_robust_ok

        p_tot_j = p_tot_new_j
        rho_a_j = rho_a_new_j
        if cfg.open_shell:
            rho_b_j = rho_b_new_j
        cur_mo_occ_a = next_mo_occ_a
        cur_mo_occ_b = next_mo_occ_b
        cur_c_on_occ_a = next_c_on_occ_a
        cur_c_on_occ_b = next_c_on_occ_b
        evieja = e_iter
        prev_diis_error = diis_error
        tmr.pause("Rho update & check")
        rec.rho_check_s = time.perf_counter() - t_chk0

        rec.total_s = time.perf_counter() - t_iter0
        rec.rest_s = max(
            0.0,
            rec.total_s - rec.fock_s - rec.build_s - rec.accel_setup_s - rec.diag_s,
        )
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

        # Coarse-to-fine multi-grid XC handoff + convergence tail polish
        if not converged:
            if (not fine_xc_latched) and (
                ((not gdm_active) and (
                    (rho_diff < 3.0e-5 and diis_error < 4.0e-4)
                    or (niter >= 14 and diis_error < 2.0e-3)
                ))
                or (gdm_active and diis_error < 2.5e-3)
                or (nmax_cur >= 8 and niter >= nmax_cur - 3)
            ):
                tmr.start("Exchange-correlation grid setup")
                del xc_cache_scf, scf_groups
                gc.collect()
                use_f32_fine = cfg.told >= 1.0e-7
                scf_groups = build_dft_grid(
                    geom.iz,
                    geom.rqm,
                    ao_basis,
                    igrid=cfg.igrid2,
                    little_cube_size=cfg.little_cube_size,
                    sphere_radius=cfg.sphere_radius,
                    max_function_exponent=cfg.max_function_exponent,
                    min_points_per_cube=cfg.min_points_per_cube,
                    assign_all_functions=cfg.assign_all_functions,
                    remove_zero_weights=cfg.remove_zero_weights,
                    gpu_float32_becke=use_f32_fine,
                )
                xc_cache_scf = build_xc_cache(
                    scf_groups,
                    ao_basis,
                    geom.rqm,
                    iexch=cfg.iexch,
                    normalize=cfg.norm,
                    use_float32=use_f32_fine,
                    omega_rs=cfg.omega_rs,
                    hf_alpha=cfg.hf_alpha,
                    hf_beta=cfg.hf_beta,
                )
                tmr.pause("Exchange-correlation grid setup", sync_after=xc_cache_scf.sync_tensors())
                # Unified fine handoff: switch XC grid, COSX GridX2, FP64 eigh, and FP64 direct-3c together once!
                fine_xc_latched = True
                cosx_fine_latched = True
                f64_eigh_latched = True
                f64_direct_latched = True
                f64_xc_latched = xc_cache_scf.dtype == jnp.float64
                j_inc_state = None
                j_inc_age = 0
                k_inc_full_state = None
                k_inc_lr_state = None
                k_inc_age = 0
                fon_anchor_ao_a = fon_anchor_on_a = fon_anchor_ao_b = fon_anchor_on_b = None
                fon_anchor_age = 0
                fon_anchor_df_max = 1.0e10
                slot_order.clear()
                energy_hist.clear()
                emat_win = np.zeros((0, 0), dtype=np.float64)
                has_damped = False
                diis_best_err = 1.0e10
                diis_stall_count = 0
                best_tail_diis = 1.0e10
                xc_stall_iters = 0
                if gdm_active:
                    gdm_s_hist.clear()
                    gdm_y_hist.clear()
                    gdm_rho_hist.clear()
                    gdm_prev_g = None
                    gdm_prev_step = None
                    gdm_best_state = None
                    gdm_best_e = 1.0e30
                    gdm_reject_streak = 0
            elif ((not f64_direct_latched) or (not cosx_fine_latched)) and fine_xc_latched and (
                (rho_diff < 5.0e-5)
                or (f64_eigh_latched and diis_error < 2.0e-3)
                or (niter >= 35)
            ):
                f64_direct_latched = True
                cosx_fine_latched = True
                f64_eigh_latched = True
                j_inc_state = None
                j_inc_age = 0
                k_inc_full_state = None
                k_inc_lr_state = None
                k_inc_age = 0
                fon_anchor_ao_a = fon_anchor_on_a = fon_anchor_ao_b = fon_anchor_on_b = None
                fon_anchor_age = 0
                fon_anchor_df_max = 1.0e10
                slot_order.clear()
                energy_hist.clear()
                emat_win = np.zeros((0, 0), dtype=np.float64)
                has_damped = False
                diis_best_err = 1.0e10
                diis_stall_count = 0
                best_tail_diis = 1.0e10
                xc_stall_iters = 0
            elif (
                f64_eigh_latched
                and f64_direct_latched
                and (not f64_xc_latched)
                and (conver_method != 1)
                and (rho_ls_mode <= 1)
                and (rho_diff < 5.0e-6)
                and ((6.0e-5 if gdm_active else 1.0e-4) <= diis_error < 4.0e-4)
            ):
                if diis_error < 0.85 * best_tail_diis:
                    best_tail_diis = diis_error
                    xc_stall_iters = 0
                else:
                    xc_stall_iters += 1
                if xc_stall_iters >= 8:
                    if scf_groups is not None:
                        xc_cache_scf = build_xc_cache(
                            scf_groups,
                            ao_basis,
                            geom.rqm,
                            iexch=cfg.iexch,
                            normalize=cfg.norm,
                            use_float32=False,
                            omega_rs=cfg.omega_rs,
                            hf_alpha=cfg.hf_alpha,
                            hf_beta=cfg.hf_beta,
                        )
                    else:
                        xc_cache_scf = build_flat_gpu_xc_cache(
                            geom.iz,
                            geom.rqm,
                            ao_basis,
                            igrid=cfg.igrid2,
                            max_function_exponent=cfg.max_function_exponent,
                            iexch=cfg.iexch,
                            normalize=cfg.norm,
                            use_float32=False,
                            omega_rs=cfg.omega_rs,
                            hf_alpha=cfg.hf_alpha,
                            hf_beta=cfg.hf_beta,
                        )
                    f64_xc_latched = True
                    fon_anchor_ao_a = fon_anchor_on_a = fon_anchor_ao_b = fon_anchor_on_b = None
                    fon_anchor_age = 0
                    fon_anchor_df_max = 1.0e10
                    slot_order.clear()
                    energy_hist.clear()
                    emat_win = np.zeros((0, 0), dtype=np.float64)
                    has_damped = False
                    if gdm_active:
                        gdm_s_hist.clear()
                        gdm_y_hist.clear()
                        gdm_rho_hist.clear()
                        gdm_prev_g = None
                        gdm_prev_step = None
                        gdm_best_state = None
                        gdm_best_e = 1.0e30
                        gdm_reject_streak = 0

        if (not converged) and (rho_ls_mode == 1) and (niter == nmax_cur):
            if ls_switch_callback is not None:
                ls_switch_callback(nmax_cur)
            rho_ls_mode = 3
            nmax_cur = 2 * nmax_cur
            f64_eigh_latched = True
            f64_direct_latched = True

        tmr.pause("Iteration")

    if gdm_active and gdm_last_fon_a is not None:
        # Final canonical diagonalization so `eorbs` and `mo` match exact canonical Kohn-Sham orbitals!
        if cfg.open_shell and gdm_last_fon_b is not None:
            eorbs_a_j, last_c_on_a, eorbs_b_j, last_c_on_b = diag_fock_open_gpu(gdm_last_fon_a, gdm_last_fon_b)
        else:
            eorbs_a_j, last_c_on_a = diag_fock_on_gpu(gdm_last_fon_a)

    if last_c_on_a is not None:
        mo_a_j = moc_basechange_gpu(x_mat_j, last_c_on_a)
        if cfg.open_shell and last_c_on_b is not None:
            mo_b_j = moc_basechange_gpu(x_mat_j, last_c_on_b)

    eorbs_a_np = np.asarray(eorbs_a_j)
    eorbs_b_np = np.asarray(eorbs_b_j) if eorbs_b_j is not None else None
    mo_a_np = np.asarray(mo_a_j)
    mo_b_np = np.asarray(mo_b_j) if mo_b_j is not None else None
    rho_a_np = np.asarray(rho_a_j)
    rho_b_np = np.asarray(rho_b_j) if rho_b_j is not None else None
    p_tot_np = np.asarray(p_tot_j)


    return GPUSCFLoopResult(
        converged=converged,
        niter=niter,
        evieja=evieja,
        eorbs_a_np=eorbs_a_np,
        eorbs_b_np=eorbs_b_np,
        mo_a_np=mo_a_np,
        mo_b_np=mo_b_np,
        rho_a_np=rho_a_np,
        rho_b_np=rho_b_np,
        p_tot_np=p_tot_np,
        h_tot_j=h_tot_j,
        p_tot_j=p_tot_j,
        rho_a_j=rho_a_j,
        rho_b_j=rho_b_j,
        cur_mo_occ_a=cur_mo_occ_a,
        cur_mo_occ_b=cur_mo_occ_b,
        history=history,
        fine_xc_latched=fine_xc_latched,
        cosx_fine_latched=cosx_fine_latched,
        xc_cache_scf=xc_cache_scf,
        scf_groups=scf_groups,
        k_inc_full_state=k_inc_full_state,
        k_inc_lr_state=k_inc_lr_state,
    )
