"""Geometry-dependent shared SCF initialization (`build_scf_shared_init`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.backends import cuda_ffi
from lio_jax.core.basis import BasisSetData, build_cart_to_sph_matrix
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.symmetry import unpack_lower_operator
from lio_jax.core.timers import HierarchicalTimer
from lio_jax.env.dftu import build_hubbard_u_spec
from lio_jax.env.solvation import build_pcm_cavity
from lio_jax.integrals.coulomb_ri import build_coulomb_fit_data
from lio_jax.integrals.exchange_ri import ExchangeLRFitData, build_lr_exchange_fit_data
from lio_jax.integrals.gpu_fused import (
    can_use_gpu_integrals,
    finish_1e_and_coulomb_fused_gpu,
    launch_1e_and_coulomb_fused_gpu,
)
from lio_jax.integrals.one_electron import (
    compute_nuclear_repulsion,
    compute_one_electron_integrals,
)
from lio_jax.scf.diag import build_orthogonalizer_cpu, build_orthogonalizer_gpu
from lio_jax.scf.types import CPU_LINALG_M_CUTOFF, GPU_EIGH_M_CROSSOVER, SCFSharedInit
from lio_jax.xc import (
    build_flat_gpu_xc_cache,
    build_xc_cache,
    can_use_flat_gpu_xc_cache,
)
from lio_jax.xc.grid import build_dft_grid

__all__ = ["build_scf_shared_init"]


def build_scf_shared_init(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    v_ecp_packed: np.ndarray | None = None,
    prefer_gpu_3c: bool = False,
    allow_coarse_grid: bool = False,
    timer: HierarchicalTimer | None = None,
) -> SCFSharedInit:
    """Builds reusable 1e/2c/3c integrals, ``(X, Y)`` orthogonalizer, and XC cache.

    Overlaps GPU 1e/Coulomb/XC kernels with CPU LAPACK/overlap diagonalization
    where supported, and optionally configures hybrid/RSH exchange data, DFT+U
    projectors, and C-PCM cavity operators.

    Args:
        cfg: Parsed LIO calculation configuration.
        geom: QM (and optional MM) coordinates in Bohr and atomic numbers.
        ao_basis: Orbital basis set (``M`` functions).
        aux_basis: Auxiliary density-fitting basis set (``Md`` functions).
        v_ecp_packed: Optional packed upper-triangular ECP matrix ``(MM,)`` in
            Hartree to fold into ``h_gas_packed`` and ``h_tot_packed``.
        prefer_gpu_3c: Prefer fused GPU 3c and flat GPU XC setup when eligible.
        allow_coarse_grid: Allow two-level multigrid (coarse ``igrid=0`` initial
            SCF followed by fine ``cfg.igrid2`` polish) on large systems.
        timer: Optional hierarchical profiler.

    Returns:
        ``SCFSharedInit`` bundle consumable by ``run_scf`` and force evaluation.
    """
    tmr = timer if timer is not None else HierarchicalTimer(level=cfg.timers)
    m = ao_basis.num_functions
    use_cpu_linalg = (m <= CPU_LINALG_M_CUTOFF) and (cfg.rho_ls <= 1)
    use_cpu_eigh = m < GPU_EIGH_M_CROSSOVER
    use_f32_scf = cfg.told >= 1.0e-7

    use_fused_gpu = False
    if m * aux_basis.num_functions > 4_000:
        if prefer_gpu_3c or (cuda_ffi.cuda_ffi_available() and use_f32_scf and not cfg.exact_xc_grid_grad):
            use_fused_gpu = can_use_gpu_integrals(ao_basis, aux_basis)

    use_flat_gpu_xc = prefer_gpu_3c and can_use_flat_gpu_xc_cache(
        geom.iz,
        ao_basis,
        cfg.igrid2,
        use_f32_scf,
        exact_xc_grid_grad=cfg.exact_xc_grid_grad,
    )
    use_multigrid = (
        allow_coarse_grid
        and (not use_flat_gpu_xc)
        and (cfg.igrid2 >= 2)
        and (cfg.conver_method != 1)
        and (cfg.rho_ls <= 1)
        and (not cfg.exact_xc_grid_grad)
        and (not cfg.has_cdft)
        and (cfg.tbdft_calc == 0)
        and (len(geom.iz) * m > 300_000)
    )
    igrid_scf_init = 0 if use_multigrid else cfg.igrid2

    if use_fused_gpu and use_flat_gpu_xc:
        # Pure-GPU overlapped setup: enqueue 1e+2c+3c AND flat grid+Becke+eager XC back-to-back on GPU,
        # then compute CPU G^-1 (LAPACK) and CPU S^-1/2 (eigh) concurrently while GPU builds eager XC!
        tmr.start("1-e Fock")
        gpu_topo, gpu_1e_outs = launch_1e_and_coulomb_fused_gpu(
            ao_basis,
            aux_basis,
            geom.iz,
            geom.rqm,
            rmm=geom.rmm if cfg.nsol > 0 else None,
            pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
            rmax=cfg.rmax,
            normalize=cfg.norm,
        )
        tmr.start("Exchange-correlation grid setup")
        scf_groups = None
        xc_cache_scf = build_flat_gpu_xc_cache(
            geom.iz,
            geom.rqm,
            ao_basis,
            igrid=cfg.igrid2,
            max_function_exponent=cfg.max_function_exponent,
            iexch=cfg.iexch,
            normalize=cfg.norm,
            use_float32=use_f32_scf,
            omega_rs=cfg.omega_rs,
            hf_alpha=cfg.hf_alpha,
            hf_beta=cfg.hf_beta,
        )
        enuc, ens, s_mat, h_gas_packed, h_tot_packed, coulomb = finish_1e_and_coulomb_fused_gpu(
            gpu_topo, gpu_1e_outs
        )
        tmr.pause("1-e Fock")
        if v_ecp_packed is not None:
            h_gas_packed = h_gas_packed + v_ecp_packed
            h_tot_packed = h_tot_packed + v_ecp_packed

        tmr.start("Overlap diagonalization")
        t_c2s_np = build_cart_to_sph_matrix(ao_basis, normalize=cfg.norm) if cfg.spherical else None
        if use_cpu_eigh or t_c2s_np is not None:
            x_mat_np, y_mat_np = build_orthogonalizer_cpu(
                s_mat, use_lowdin=cfg.lowdin, t_c2s=t_c2s_np, s_eval_cut=cfg.s_eval_cut
            )
            x_mat_j = None if use_cpu_linalg else jnp.asarray(x_mat_np, dtype=jnp.float64)
            y_mat_j = None if use_cpu_linalg else jnp.asarray(y_mat_np, dtype=jnp.float64)
            tmr.pause("Overlap diagonalization")
        else:
            x_mat_j, y_mat_j = build_orthogonalizer_gpu(
                jnp.asarray(s_mat, dtype=jnp.float64), use_lowdin=cfg.lowdin
            )
            x_mat_np = np.asarray(x_mat_j)
            y_mat_np = np.asarray(y_mat_j)
            tmr.pause("Overlap diagonalization", sync_after=(x_mat_j, y_mat_j))

        exch_full_fit: ExchangeLRFitData | None = None
        exch_lr_fit: ExchangeLRFitData | None = None
        if cfg.hf_alpha > 0.0:
            exch_full_fit = build_lr_exchange_fit_data(
                ao_basis,
                aux_basis,
                geom.rqm,
                omega=0.0,
                coulomb_reuse=coulomb,
                rmax=cfg.rmax,
                rmaxs=cfg.rmaxs,
                normalize=cfg.norm,
                iz=geom.iz,
                s_mat=s_mat,
            )
        if cfg.hf_beta > 0.0 and cfg.omega_rs > 0.0:
            exch_lr_fit = build_lr_exchange_fit_data(
                ao_basis,
                aux_basis,
                geom.rqm,
                omega=cfg.omega_rs,
                coulomb_reuse=coulomb,
                rmax=cfg.rmax,
                rmaxs=cfg.rmaxs,
                normalize=cfg.norm,
                iz=geom.iz,
                s_mat=s_mat,
            )
        tmr.pause("Exchange-correlation grid setup", sync_after=xc_cache_scf.sync_tensors())
    else:
        with ThreadPoolExecutor(max_workers=1) as pool:
            grid_future = None if use_flat_gpu_xc else pool.submit(
                build_dft_grid,
                geom.iz,
                geom.rqm,
                ao_basis,
                igrid_scf_init,
                cfg.little_cube_size,
                cfg.sphere_radius,
                cfg.max_function_exponent,
                cfg.min_points_per_cube,
                cfg.assign_all_functions,
                cfg.remove_zero_weights,
                use_f32_scf,
            )

            if use_fused_gpu:
                tmr.start("1-e Fock")
                gpu_topo, gpu_1e_outs = launch_1e_and_coulomb_fused_gpu(
                    ao_basis,
                    aux_basis,
                    geom.iz,
                    geom.rqm,
                    rmm=geom.rmm if cfg.nsol > 0 else None,
                    pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
                    rmax=cfg.rmax,
                    normalize=cfg.norm,
                )
                enuc, ens, s_mat, h_gas_packed, h_tot_packed, coulomb = finish_1e_and_coulomb_fused_gpu(
                    gpu_topo, gpu_1e_outs
                )
                tmr.pause("1-e Fock")
                if v_ecp_packed is not None:
                    h_gas_packed = h_gas_packed + v_ecp_packed
                    h_tot_packed = h_tot_packed + v_ecp_packed

                tmr.start("Overlap diagonalization")
                t_c2s_np = build_cart_to_sph_matrix(ao_basis, normalize=cfg.norm) if cfg.spherical else None
                if use_cpu_eigh or t_c2s_np is not None:
                    x_mat_np, y_mat_np = build_orthogonalizer_cpu(
                        s_mat, use_lowdin=cfg.lowdin, t_c2s=t_c2s_np, s_eval_cut=cfg.s_eval_cut
                    )
                    x_mat_j = None if use_cpu_linalg else jnp.asarray(x_mat_np, dtype=jnp.float64)
                    y_mat_j = None if use_cpu_linalg else jnp.asarray(y_mat_np, dtype=jnp.float64)
                    tmr.pause("Overlap diagonalization")
                else:
                    x_mat_j, y_mat_j = build_orthogonalizer_gpu(
                        jnp.asarray(s_mat, dtype=jnp.float64), use_lowdin=cfg.lowdin
                    )
                    x_mat_np = np.asarray(x_mat_j)
                    y_mat_np = np.asarray(y_mat_j)
                    tmr.pause("Overlap diagonalization", sync_after=(x_mat_j, y_mat_j))
            else:
                enuc, ens = compute_nuclear_repulsion(
                    geom.iz,
                    geom.rqm,
                    geom.rmm if cfg.nsol > 0 else None,
                    geom.pc_mm if cfg.nsol > 0 else None,
                )
                s_mat, h_gas_packed, h_tot_packed = compute_one_electron_integrals(
                    ao_basis,
                    geom.iz,
                    geom.rqm,
                    rmm=geom.rmm if cfg.nsol > 0 else None,
                    pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
                    rmax=cfg.rmax,
                    normalize=cfg.norm,
                    timer=tmr,
                )
                if v_ecp_packed is not None:
                    h_gas_packed = h_gas_packed + v_ecp_packed
                    h_tot_packed = h_tot_packed + v_ecp_packed

                tmr.start("Overlap diagonalization")
                t_c2s_np = build_cart_to_sph_matrix(ao_basis, normalize=cfg.norm) if cfg.spherical else None
                if use_cpu_eigh or t_c2s_np is not None:
                    x_mat_np, y_mat_np = build_orthogonalizer_cpu(
                        s_mat, use_lowdin=cfg.lowdin, t_c2s=t_c2s_np, s_eval_cut=cfg.s_eval_cut
                    )
                    x_mat_j = None if use_cpu_linalg else jnp.asarray(x_mat_np, dtype=jnp.float64)
                    y_mat_j = None if use_cpu_linalg else jnp.asarray(y_mat_np, dtype=jnp.float64)
                    tmr.pause("Overlap diagonalization")
                else:
                    x_mat_j, y_mat_j = build_orthogonalizer_gpu(
                        jnp.asarray(s_mat, dtype=jnp.float64), use_lowdin=cfg.lowdin
                    )
                    x_mat_np = np.asarray(x_mat_j)
                    y_mat_np = np.asarray(y_mat_j)
                    tmr.pause("Overlap diagonalization", sync_after=(x_mat_j, y_mat_j))

                rmaxs_eff = cfg.rmaxs if use_f32_scf else max(cfg.rmaxs, cfg.rmax)
                coulomb = build_coulomb_fit_data(
                    ao_basis,
                    aux_basis,
                    geom.rqm,
                    rmax=cfg.rmax,
                    rmaxs=rmaxs_eff,
                    normalize=cfg.norm,
                    prefer_gpu_3c=prefer_gpu_3c,
                    timer=tmr,
                )

            exch_full_fit = None
            exch_lr_fit = None
            if cfg.hf_alpha > 0.0:
                exch_full_fit = build_lr_exchange_fit_data(
                    ao_basis,
                    aux_basis,
                    geom.rqm,
                    omega=0.0,
                    coulomb_reuse=coulomb,
                    rmax=cfg.rmax,
                    rmaxs=cfg.rmaxs,
                    normalize=cfg.norm,
                    iz=geom.iz,
                    s_mat=s_mat,
                )
            if cfg.hf_beta > 0.0 and cfg.omega_rs > 0.0:
                exch_lr_fit = build_lr_exchange_fit_data(
                    ao_basis,
                    aux_basis,
                    geom.rqm,
                    omega=cfg.omega_rs,
                    coulomb_reuse=coulomb,
                    rmax=cfg.rmax,
                    rmaxs=cfg.rmaxs,
                    normalize=cfg.norm,
                    iz=geom.iz,
                    s_mat=s_mat,
                )

            tmr.start("Exchange-correlation grid setup")
            if use_flat_gpu_xc:
                scf_groups = None
                xc_cache_scf = build_flat_gpu_xc_cache(
                    geom.iz,
                    geom.rqm,
                    ao_basis,
                    igrid=cfg.igrid2,
                    max_function_exponent=cfg.max_function_exponent,
                    iexch=cfg.iexch,
                    normalize=cfg.norm,
                    use_float32=use_f32_scf,
                    omega_rs=cfg.omega_rs,
                    hf_alpha=cfg.hf_alpha,
                    hf_beta=cfg.hf_beta,
                )
            else:
                assert grid_future is not None
                scf_groups = grid_future.result()
                xc_cache_scf = build_xc_cache(
                    scf_groups,
                    ao_basis,
                    geom.rqm,
                    iexch=cfg.iexch,
                    normalize=cfg.norm,
                    use_float32=use_f32_scf,
                    omega_rs=cfg.omega_rs,
                    hf_alpha=cfg.hf_alpha,
                    hf_beta=cfg.hf_beta,
                    force_ibp=use_multigrid,
                )
            tmr.pause("Exchange-correlation grid setup", sync_after=xc_cache_scf.sync_tensors())

    hubbard_u_spec = build_hubbard_u_spec(
        ao_basis, geom.iz, s_mat, cfg.hubbard_u_ev, hubbard_l=cfg.hubbard_l
    )
    pcm_cavity = None
    if cfg.pcm_enable:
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

    return SCFSharedInit(
        enuc=enuc,
        ens=ens,
        s_mat=s_mat,
        h_gas_packed=h_gas_packed,
        h_tot_packed=h_tot_packed,
        x_mat_np=x_mat_np,
        y_mat_np=y_mat_np,
        x_mat_j=x_mat_j,
        y_mat_j=y_mat_j,
        coulomb=coulomb,
        dft_groups_scf=scf_groups,
        xc_cache_scf=xc_cache_scf,
        exch_lr_fit=exch_lr_fit,
        exch_full_fit=exch_full_fit,
        hubbard_u_spec=hubbard_u_spec,
        pcm_cavity=pcm_cavity,
        xc_is_coarse=use_multigrid,
    )
