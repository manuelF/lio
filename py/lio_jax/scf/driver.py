"""Top-level Kohn-Sham DFT Self-Consistent Field (SCF) driver (`run_scf`)."""

from __future__ import annotations

from dataclasses import replace
import gc
from pathlib import Path
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.basis import BasisSetData
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.symmetry import pack_lower_density
from lio_jax.core.timers import HierarchicalTimer
from lio_jax.env.dftd3 import compute_dftd3
from lio_jax.env.dftu import (
    build_broken_symmetry_zeeman_bias,
    build_hubbard_u_spec,
    compute_lowdin_spin_and_s2,
    compute_yamaguchi_j_cm1,
    eval_dftu_closed,
    eval_dftu_open,
    flip_spin_density,
)
from lio_jax.env.polarizable_mm import eval_polarizable_mm_scf
from lio_jax.env.solvation import build_pcm_cavity, eval_pcm_scf
from lio_jax.integrals.coulomb_ri import solve_coulomb_ri_j
from lio_jax.interfaces.cubegen import MovieWriter
from lio_jax.interfaces.restart import write_restart
from lio_jax.scf._cpu_loop import run_scf_cpu_linalg_loop
from lio_jax.scf._gpu_loop import run_scf_gpu_loop
from lio_jax.scf.diag import purify_density_in_metric
from lio_jax.scf.exchange import eval_hf_exchange_closed_gpu, eval_hf_exchange_open_gpu
from lio_jax.scf.guess import build_initial_density
from lio_jax.scf.init import build_scf_shared_init
from lio_jax.scf.types import (
    CPU_LINALG_M_CUTOFF,
    GPU_EIGH_M_CROSSOVER,
    SCFResult,
    SCFSharedInit,
    SCFStepLog,
    get_electron_counts,
)
from lio_jax.xc import (
    build_flat_gpu_xc_cache,
    build_xc_cache,
    can_use_flat_gpu_xc_cache,
    evaluate_xc_closed,
    evaluate_xc_open,
)
from lio_jax.xc.grid import build_dft_grid

__all__ = ["run_scf", "run_broken_symmetry_scf"]


def run_scf(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    workdir: str | Path = ".",
    v_ecp_packed: np.ndarray | None = None,
    v_bias_a_override: np.ndarray | None = None,
    v_bias_b_override: np.ndarray | None = None,
    init_rho_override: tuple[np.ndarray, np.ndarray | None] | None = None,
    init_ps_override: tuple[np.ndarray, np.ndarray | None] | None = None,
    shared_init: SCFSharedInit | None = None,
    timer: HierarchicalTimer | None = None,
    step_callback: Callable[[SCFStepLog], None] | None = None,
    ls_switch_callback: Callable[[int], None] | None = None,
    movie_writer: MovieWriter | None = None,
    polarizable_mm: Any = None,
    prefer_gpu_3c: bool = False,
) -> SCFResult:
    """Run a Kohn-Sham DFT Self-Consistent Field (SCF) calculation.

    Dispatches ``M <= CPU_LINALG_M_CUTOFF`` (96) to the low-overhead CPU-linalg /
    GPU-resident while-loop path and larger bases to the hybrid GPU loop
    (multigrid coarse→fine XC, Pulay DIIS / GDM SOSCF, incremental direct-3c
    RI-J & COSX v2, and Ozaki-II INT8 Tensor-Core occupied-subspace polish).

    Convergence invariant: FP32 XC is only used when ``cfg.told >= 1e-7`` and
    exact grid gradients are not requested; true IEEE FP32 (no silent TF32) is
    enforced globally to prevent ~260 uHa shifts in chaotic transition-metal SCF.

    Args:
        cfg: Reconciled :class:`LioConfig` controlling functional, grid, DIIS/GDM,
            and convergence thresholds (``told`` RMS density, ``etold`` energy).
        geom: :class:`SystemGeometry` with QM/MM coordinates in Bohr.
        ao_basis: Contracted Cartesian AO basis (``M`` functions).
        aux_basis: Auxiliary RI-J/RI-K Coulomb fitting basis (``Md`` functions).
        workdir: Directory for optional restart/bias/movie I/O.
        v_ecp_packed: Optional packed lower-triangle ECP matrix ``(MM,)`` in Hartree.
        init_rho_override: Optional warm-start AO density ``(rho_a, rho_b)``.
        init_ps_override: Optional covariant density ``(P_a S, P_b S)`` (McWeeny
            metric-purified automatically for BOMD/MD step extrapolation).
        shared_init: Optional reusable :class:`SCFSharedInit` (e.g. for BS-DFT/CDFT).
        prefer_gpu_3c: Prefer fused pure-GPU 1e+2c+3c and flat GPU XC caches.

    Returns:
        :class:`SCFResult` containing converged energies (Hartree), AO densities
        (``rho_a`` = total for RKS or alpha for UKS; ``rho_b`` = beta or ``None``),
        canonical MOs, eigenvalues, reusable integral/XC caches, and timing history.
    """
    workdir_p = Path(workdir)
    tmr = timer if timer is not None else HierarchicalTimer(level=cfg.timers)
    sync_sections = (tmr.level >= 1) or (cfg.verbose >= 2)
    sync_sub = tmr.level >= 2

    m = ao_basis.num_functions
    use_cpu_linalg = (m <= CPU_LINALG_M_CUTOFF) and (cfg.rho_ls <= 1)
    use_cpu_eigh = m < GPU_EIGH_M_CROSSOVER
    nco, nco_b = get_electron_counts(geom.iz, cfg.charge, cfg.nunp, cfg.open_shell)
    has_warm_guess = (init_ps_override is not None) or (init_rho_override is not None)

    tmr.start("SCF")
    tmr.start("Initialize SCF")

    if shared_init is None:
        shared = build_scf_shared_init(
            cfg,
            geom,
            ao_basis,
            aux_basis,
            v_ecp_packed=v_ecp_packed,
            prefer_gpu_3c=prefer_gpu_3c,
            allow_coarse_grid=(not has_warm_guess),
            timer=tmr,
        )
    else:
        shared = shared_init

    enuc = shared.enuc
    ens = shared.ens
    s_mat = shared.s_mat
    h_gas_packed = shared.h_gas_packed
    h_tot_packed = shared.h_tot_packed
    x_mat_np = shared.x_mat_np
    y_mat_np = shared.y_mat_np
    x_mat_j = shared.x_mat_j if not use_cpu_linalg else None
    y_mat_j = shared.y_mat_j if not use_cpu_linalg else None
    if (not use_cpu_linalg) and (x_mat_j is None or y_mat_j is None):
        x_mat_j = jnp.asarray(x_mat_np, dtype=jnp.float64)
        y_mat_j = jnp.asarray(y_mat_np, dtype=jnp.float64)
    coulomb = shared.coulomb
    scf_groups = shared.dft_groups_scf
    xc_cache_scf = shared.xc_cache_scf
    fine_xc_latched = not shared.xc_is_coarse
    if shared_init is None:
        shared.xc_cache_scf = None  # type: ignore[assignment]
        shared.dft_groups_scf = None
    exch_full_fit = shared.exch_full_fit
    exch_lr_fit = shared.exch_lr_fit
    has_hf_exch = (exch_full_fit is not None) or (exch_lr_fit is not None)
    hubbard_u_spec = shared.hubbard_u_spec
    if hubbard_u_spec is None and cfg.hubbard_u_ev:
        hubbard_u_spec = build_hubbard_u_spec(
            ao_basis, geom.iz, s_mat, cfg.hubbard_u_ev, hubbard_l=cfg.hubbard_l
        )
    has_dftu = hubbard_u_spec is not None
    pcm_cavity = shared.pcm_cavity
    if pcm_cavity is None and cfg.pcm_enable:
        from lio_jax.env.solvation import build_pcm_cavity

        pcm_cavity = build_pcm_cavity(
            ao_basis,
            geom.iz,
            geom.rqm,
            eps=cfg.pcm_eps,
            eps_opt=cfg.pcm_eps_opt,
            lebedev_n=cfg.pcm_lebedev_n,
            radii_scale=cfg.pcm_radii_scale,
            cosmo_x=cfg.pcm_cosmo_x,
            rmax=cfg.rmax,
            normalize=cfg.norm,
        )
    has_pcm = pcm_cavity is not None
    if polarizable_mm is None:
        polarizable_mm = shared.polarizable_mm
    has_pol_mm = polarizable_mm is not None

    # 6. Initial Density (`initial guess` / `restart.in` / ASPC + McWeeny metric purification)
    tmr.start("initial guess")
    if init_ps_override is not None:
        qa_in, qb_in = init_ps_override
        occ_f = 1.0 if cfg.open_shell else 2.0
        rho_a_init_np = purify_density_in_metric(qa_in, x_mat_np, y_mat_np, nco, occ_f, is_ps=True)
        rho_b_init_np = (
            purify_density_in_metric(qb_in, x_mat_np, y_mat_np, nco_b, 1.0, is_ps=True)
            if (cfg.open_shell and qb_in is not None)
            else None
        )
        ca_init_np = cb_init_np = None
    elif init_rho_override is not None:
        ra_in, rb_in = init_rho_override
        occ_f = 1.0 if cfg.open_shell else 2.0
        rho_a_init_np = purify_density_in_metric(ra_in, x_mat_np, y_mat_np, nco, occ_f, is_ps=False)
        rho_b_init_np = (
            purify_density_in_metric(rb_in, x_mat_np, y_mat_np, nco_b, 1.0, is_ps=False)
            if (cfg.open_shell and rb_in is not None)
            else None
        )
        ca_init_np = cb_init_np = None
    else:
        has_ecp = (v_ecp_packed is not None) or (
            geom.iz_orig is not None and not np.array_equal(geom.iz, geom.iz_orig)
        )
        rho_a_init_np, rho_b_init_np, ca_init_np, cb_init_np = build_initial_density(
            cfg, geom, ao_basis, h_tot_packed, s_mat, x_mat_np, x_mat_j, nco, nco_b, workdir_p,
            has_ecp=has_ecp,
        )

    v_bias_a_np: np.ndarray | None = v_bias_a_override
    v_bias_b_np: np.ndarray | None = v_bias_b_override
    if cfg.fockbias_is_active:
        from lio_jax.dynamics.propagators import build_fock_bias, eval_fock_bias_scale_np

        bias_spec = build_fock_bias(cfg, ao_basis, s_mat, workdir_p)
        sc0 = eval_fock_bias_scale_np(bias_spec, 0.0)
        if sc0 != 0.0:
            fb_np = np.asarray(sc0 * bias_spec.v_bias_ao, dtype=np.float64)
            v_bias_a_np = fb_np if v_bias_a_np is None else (v_bias_a_np + fb_np)
            if cfg.open_shell:
                v_bias_b_np = fb_np if v_bias_b_np is None else (v_bias_b_np + fb_np)

    v_bias_a_j: jax.Array | None = jnp.asarray(v_bias_a_np, dtype=jnp.float64) if (v_bias_a_np is not None and not use_cpu_linalg) else None
    v_bias_b_j: jax.Array | None = jnp.asarray(v_bias_b_np, dtype=jnp.float64) if (v_bias_b_np is not None and not use_cpu_linalg) else None

    if use_cpu_linalg:
        tmr.pause("initial guess")
        tmr.pause("Initialize SCF")
        (
            converged, niter, evieja,
            eorbs_a_np, eorbs_b_np, mo_a_np, mo_b_np,
            rho_a_np, rho_b_np, p_tot_np,
            fin_mo_a, fin_mo_b, history,
        ) = run_scf_cpu_linalg_loop(
            cfg, m, nco, nco_b, enuc, ens, h_tot_packed, coulomb, xc_cache_scf,
            x_mat_np, y_mat_np, rho_a_init_np, rho_b_init_np, ca_init_np, cb_init_np,
            v_bias_a_np, v_bias_b_np, tmr, step_callback, ls_switch_callback,
            exch_full_fit=exch_full_fit, exch_lr_fit=exch_lr_fit,
            hubbard_u_spec=hubbard_u_spec,
            pcm_cavity=pcm_cavity,
            polarizable_mm=polarizable_mm,
            has_warm_guess=has_warm_guess,
        )
        p_tot_j = jnp.asarray(p_tot_np, dtype=jnp.float64)
        h_tot_j = jnp.asarray(h_tot_packed, dtype=jnp.float64)
        rho_a_j = jnp.asarray(rho_a_np, dtype=jnp.float64)
        rho_b_j = jnp.asarray(rho_b_np, dtype=jnp.float64) if rho_b_np is not None else None
        cur_mo_occ_a = jnp.asarray(fin_mo_a, dtype=jnp.float64) if fin_mo_a is not None else None
        cur_mo_occ_b = jnp.asarray(fin_mo_b, dtype=jnp.float64) if fin_mo_b is not None else None
    else:
        gpu_res = run_scf_gpu_loop(
            cfg=cfg,
            geom=geom,
            ao_basis=ao_basis,
            m=m,
            nco=nco,
            nco_b=nco_b,
            enuc=enuc,
            ens=ens,
            h_tot_packed=h_tot_packed,
            coulomb=coulomb,
            xc_cache_scf=xc_cache_scf,
            scf_groups=scf_groups,
            fine_xc_latched=fine_xc_latched,
            x_mat_np=x_mat_np,
            x_mat_j=x_mat_j,
            y_mat_j=y_mat_j,
            rho_a_init_np=rho_a_init_np,
            rho_b_init_np=rho_b_init_np,
            ca_init_np=ca_init_np,
            cb_init_np=cb_init_np,
            v_bias_a_j=v_bias_a_j,
            v_bias_b_j=v_bias_b_j,
            exch_full_fit=exch_full_fit,
            exch_lr_fit=exch_lr_fit,
            has_hf_exch=has_hf_exch,
            has_dftu=has_dftu,
            hubbard_u_spec=hubbard_u_spec,
            has_pcm=has_pcm,
            pcm_cavity=pcm_cavity,
            has_pol_mm=has_pol_mm,
            polarizable_mm=polarizable_mm,
            has_warm_guess=has_warm_guess,
            use_cpu_eigh=use_cpu_eigh,
            sync_sections=sync_sections,
            sync_sub=sync_sub,
            tmr=tmr,
            step_callback=step_callback,
            ls_switch_callback=ls_switch_callback,
        )
        converged = gpu_res.converged
        niter = gpu_res.niter
        evieja = gpu_res.evieja
        eorbs_a_np = gpu_res.eorbs_a_np
        eorbs_b_np = gpu_res.eorbs_b_np
        mo_a_np = gpu_res.mo_a_np
        mo_b_np = gpu_res.mo_b_np
        rho_a_np = gpu_res.rho_a_np
        rho_b_np = gpu_res.rho_b_np
        p_tot_np = gpu_res.p_tot_np
        h_tot_j = gpu_res.h_tot_j
        p_tot_j = gpu_res.p_tot_j
        rho_a_j = gpu_res.rho_a_j
        rho_b_j = gpu_res.rho_b_j
        cur_mo_occ_a = gpu_res.cur_mo_occ_a
        cur_mo_occ_b = gpu_res.cur_mo_occ_b
        history = gpu_res.history
        fine_xc_latched = gpu_res.fine_xc_latched
        cosx_fine_latched = gpu_res.cosx_fine_latched
        xc_cache_scf = gpu_res.xc_cache_scf
        scf_groups = gpu_res.scf_groups
        k_inc_full_state = gpu_res.k_inc_full_state
        k_inc_lr_state = gpu_res.k_inc_lr_state

    # --- Post-SCF Final Energy Evaluation (`Finalize SCF`, `SCF.f90:891-984`) ---
    if not converged and niter > cfg.nmax:
        niter -= 1

    tmr.start("Finalize SCF")
    tmr.start("Exchange-correlation energy")
    use_f32_final = (not cfg.exact_xc_grid_grad) and (cfg.told >= 1.0e-7)
    if fine_xc_latched and cfg.igrid == cfg.igrid2 and (xc_cache_scf.dtype == jnp.float32) == use_f32_final:
        final_groups = scf_groups
        xc_cache_final = xc_cache_scf
    elif prefer_gpu_3c and can_use_flat_gpu_xc_cache(
        geom.iz,
        ao_basis,
        cfg.igrid,
        use_f32_final,
        exact_xc_grid_grad=cfg.exact_xc_grid_grad,
    ):
        del xc_cache_scf, scf_groups
        gc.collect()
        final_groups = None
        xc_cache_final = build_flat_gpu_xc_cache(
            geom.iz,
            geom.rqm,
            ao_basis,
            igrid=cfg.igrid,
            max_function_exponent=cfg.max_function_exponent,
            iexch=cfg.iexch,
            normalize=cfg.norm,
            use_float32=use_f32_final,
            omega_rs=cfg.omega_rs,
            hf_alpha=cfg.hf_alpha,
            hf_beta=cfg.hf_beta,
        )
        scf_groups = final_groups
        xc_cache_scf = xc_cache_final
    else:
        del xc_cache_scf, scf_groups
        gc.collect()
        final_groups = build_dft_grid(
            geom.iz,
            geom.rqm,
            ao_basis,
            igrid=cfg.igrid,
            little_cube_size=cfg.little_cube_size,
            sphere_radius=cfg.sphere_radius,
            max_function_exponent=cfg.max_function_exponent,
            min_points_per_cube=cfg.min_points_per_cube,
            assign_all_functions=cfg.assign_all_functions,
            remove_zero_weights=cfg.remove_zero_weights,
            gpu_float32_becke=use_f32_final,
        )
        xc_cache_final = build_xc_cache(
            final_groups,
            ao_basis,
            geom.rqm,
            iexch=cfg.iexch,
            normalize=cfg.norm,
            use_float32=use_f32_final,
            omega_rs=cfg.omega_rs,
            hf_alpha=cfg.hf_alpha,
            hf_beta=cfg.hf_beta,
        )
        scf_groups = final_groups
        xc_cache_scf = xc_cache_final

    if not cfg.open_shell:
        exc_final_j, _ = evaluate_xc_closed(
            xc_cache_final, rho_a_j, need_fock=False, need_energy=True, mo_occ=cur_mo_occ_a
        )
        ehfx_final_j, _ = eval_hf_exchange_closed_gpu(
            cfg, exch_full_fit, exch_lr_fit, rho_a_j, cur_mo_occ_a,
            cosx_use_coarse=False,
            cosx_inc_full=k_inc_full_state if (not use_cpu_linalg and cosx_fine_latched) else None,
            cosx_inc_lr=k_inc_lr_state if (not use_cpu_linalg and cosx_fine_latched) else None,
        )
    else:
        assert rho_b_j is not None
        exc_final_j, _, _ = evaluate_xc_open(
            xc_cache_final,
            rho_a_j,
            rho_b_j,
            need_fock=False,
            need_energy=True,
            mo_occ_a=cur_mo_occ_a,
            mo_occ_b=cur_mo_occ_b,
        )
        ehfx_final_j, _, _ = eval_hf_exchange_open_gpu(
            cfg, exch_full_fit, exch_lr_fit, rho_a_j, rho_b_j, cur_mo_occ_a, cur_mo_occ_b,
            cosx_use_coarse=False,
            cosx_inc_full=k_inc_full_state if (not use_cpu_linalg and cosx_fine_latched) else None,
            cosx_inc_lr=k_inc_lr_state if (not use_cpu_linalg and cosx_fine_latched) else None,
        )
    e_xc_final = float(exc_final_j)
    e_hfx_final = float(ehfx_final_j)
    tmr.pause("Exchange-correlation energy")

    e_dftd3 = 0.0
    if cfg.dftd3:
        from lio_jax.env.dftd3 import compute_dftd3

        tmr.start("DFTD3 Energy")
        iz_d3 = geom.iz_orig if geom.iz_orig is not None else geom.iz
        e_dftd3, _ = compute_dftd3(iz_d3, geom.rqm, need_grad=False)
        tmr.pause("DFTD3 Energy")

    e_dftu_final = 0.0
    if hubbard_u_spec is not None:
        if not cfg.open_shell:
            e_dftu_final, _ = eval_dftu_closed(hubbard_u_spec, rho_a_np)
        else:
            assert rho_b_np is not None
            e_dftu_final, _, _ = eval_dftu_open(hubbard_u_spec, rho_a_np, rho_b_np)

    e_pcm_final = 0.0
    pcm_charges_final: np.ndarray | None = None
    if pcm_cavity is not None:
        from lio_jax.env.solvation import eval_pcm_scf

        rho_tot_fin = rho_a_np if rho_b_np is None else (rho_a_np + rho_b_np)
        e_pcm_final, _, pcm_charges_final = eval_pcm_scf(pcm_cavity, rho_tot_fin, need_fock=False)

    e_pol_final = 0.0
    mm_dipoles_final: np.ndarray | None = None
    if polarizable_mm is not None:
        from lio_jax.env.polarizable_mm import eval_polarizable_mm_scf

        rho_tot_fin = rho_a_np if rho_b_np is None else (rho_a_np + rho_b_np)
        e_pol_final, _, mm_dipoles_final = eval_polarizable_mm_scf(polarizable_mm, rho_tot_fin, need_fock=False)

    e2_final_j, _ = solve_coulomb_ri_j(coulomb, p_tot_j, h_tot_j, energy_only=True)
    e2_final = float(e2_final_j)
    e1_tot = float(np.dot(p_tot_np, h_tot_packed))
    e1_gas = float(np.dot(p_tot_np, h_gas_packed))
    e_ecp = float(np.dot(p_tot_np, v_ecp_packed)) if v_ecp_packed is not None else 0.0
    e_qmmm_elec = e1_tot - e1_gas
    total_energy = e1_tot + e2_final + enuc + ens + e_xc_final + e_hfx_final + e_dftu_final + e_pcm_final + e_pol_final + e_dftd3

    lowdin_charges = None
    lowdin_spins = None
    s2_val = 0.0
    s2_ideal = 0.0
    if cfg.open_shell or hubbard_u_spec is not None:
        lowdin_charges, lowdin_spins, s2_val, s2_ideal = compute_lowdin_spin_and_s2(
            ao_basis, geom.iz, s_mat, rho_a_np, rho_b_np
        )

    tmr.pause("Finalize SCF")
    tmr.pause("SCF")

    if movie_writer is not None and movie_writer.movie_nfreq > 0:
        rho_tot_movie = rho_a_np if rho_b_np is None else (rho_a_np + rho_b_np)
        movie_writer.maybe_write(0, geom.iz, geom.rqm, rho_tot_movie)

    if cfg.restart_freq > 0 and (1 % cfg.restart_freq == 0):
        rst_out = Path(cfg.frestart.strip())
        if not rst_out.is_absolute():
            rst_out = workdir_p / rst_out
        write_restart(
            rst_out,
            mo_a=mo_a_np,
            mo_b=mo_b_np,
            rho_a=rho_a_np,
            rho_b=rho_b_np,
            nco=nco,
            nunp=cfg.nunp,
            open_shell=cfg.open_shell,
            indexii=ao_basis.indexii,
            rst_dens=cfg.rst_dens,
        )

    return SCFResult(
        converged=converged,
        n_iterations=niter,
        final_scf_energy=evieja,
        total_energy=total_energy,
        e_one_electron=e1_gas - e_ecp,
        e_coulomb=e2_final,
        e_nuclear=enuc,
        e_xc=e_xc_final,
        e_qmmm_nuc=ens,
        e_qmmm_elec=e_qmmm_elec,
        nco=nco,
        nco_b=nco_b,
        eorbs_a=eorbs_a_np,
        eorbs_b=eorbs_b_np,
        mo_a=mo_a_np,
        mo_b=mo_b_np,
        rho_a=rho_a_np,
        rho_b=rho_b_np,
        history=history,
        timer=tmr,
        s_mat=s_mat,
        coulomb=coulomb,
        xc_cache_final=xc_cache_final,
        e_ecp=e_ecp,
        e_dftd3=e_dftd3,
        e_hf_exchange=e_hfx_final,
        e_dftu=e_dftu_final,
        e_pcm=e_pcm_final,
        e_pol_mm=e_pol_final,
        s_squared=s2_val,
        s_squared_ideal=s2_ideal,
        lowdin_charges=lowdin_charges,
        lowdin_spins=lowdin_spins,
        hubbard_u_spec=hubbard_u_spec,
        pcm_cavity=pcm_cavity,
        pcm_charges=pcm_charges_final,
        polarizable_mm=polarizable_mm,
        mm_dipoles=mm_dipoles_final,
        dft_groups_scf=scf_groups,
        dft_groups_final=final_groups,
        exch_lr_fit=exch_lr_fit,
        exch_full_fit=exch_full_fit,
    )


def run_broken_symmetry_scf(
    cfg_bs: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    *,
    flip_atoms: Sequence[int],
    nunp_hs: int,
    shared_init: SCFSharedInit | None = None,
    workdir: str | Path = ".",
) -> tuple[SCFResult, SCFResult, float]:
    """Converge high-spin determinant then run ORCA-style FlipSpin BS-UKS.

    Shares one-electron integrals, RI-J Coulomb fit, and XC grids across the
    high-spin and broken-symmetry determinants, returning ``(res_hs, res_bs,
    j_yamaguchi_cm1)``.
    """
    if shared_init is None:
        shared_init = build_scf_shared_init(cfg_bs, geom, ao_basis, aux_basis)

    cfg_hs = replace(cfg_bs, open_shell=True, nunp=int(nunp_hs), bs_spin_atoms=None)
    res_hs = run_scf(cfg_hs, geom, ao_basis, aux_basis, workdir=workdir, shared_init=shared_init)

    assert res_hs.rho_b is not None and res_hs.s_mat is not None
    pa_bs0, pb_bs0 = flip_spin_density(
        ao_basis, res_hs.s_mat, res_hs.rho_a, res_hs.rho_b, flip_atoms
    )

    cfg_bs_clean = replace(cfg_bs, open_shell=True, bs_spin_atoms=None)
    res_bs = run_scf(
        cfg_bs_clean,
        geom,
        ao_basis,
        aux_basis,
        workdir=workdir,
        shared_init=shared_init,
        init_rho_override=(pa_bs0, pb_bs0),
    )
    j_cm1 = compute_yamaguchi_j_cm1(
        res_hs.total_energy, res_hs.s_squared, res_bs.total_energy, res_bs.s_squared
    )
    return res_hs, res_bs, j_cm1
