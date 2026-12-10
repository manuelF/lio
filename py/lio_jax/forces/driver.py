"""Top-level analytical nuclear and MM force orchestrator (`compute_all_forces`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from lio_jax.backends import cuda_ffi
from lio_jax.core.basis import BasisSetData
from lio_jax.core.protocols import ForceContributor
from lio_jax.core.symmetry import pack_lower_density
from lio_jax.core.timers import HierarchicalTimer
from lio_jax.env.dftu import HubbardUSpec, compute_dftu_pulay_matrix
from lio_jax.env.ecp import ECPData
from lio_jax.env.polarizable_mm import PolarizableMMData
from lio_jax.env.solvation import PCMCavityData
from lio_jax.env.terms import (
    DFTD3ForceContributor,
    ECPForceContributor,
    PCMForceContributor,
    PolarizableMMForceContributor,
)
from lio_jax.forces.exchange import compute_ri_k_forces
from lio_jax.forces.nonxc import (
    eval_nonxc_forces_cpu_hybrid,
    eval_nonxc_forces_large_cuda,
)
from lio_jax.integrals.cosx import compute_cosx_forces
from lio_jax.integrals.coulomb_ri import (
    CoulombFitData,
    compute_coulomb_rc,
    solve_g_metric,
)
from lio_jax.integrals.exchange_ri import ExchangeLRFitData
from lio_jax.integrals.gpu_fused import (
    can_use_gpu_integrals,
    eval_nonxc_forces_fused_gpu,
)
from lio_jax.xc import XCCache, compute_exact_xc_grid_forces, evaluate_xc_forces

if TYPE_CHECKING:
    from lio_jax.xc.grid import GridGroup

__all__ = ["compute_all_forces"]


def compute_all_forces(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    coulomb: CoulombFitData,
    xc_cache_final: XCCache,
    iz: np.ndarray,
    rqm: np.ndarray,
    rho_a: np.ndarray,
    rho_b: np.ndarray | None,
    w_energy_mat: np.ndarray,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
    rmax: float = 16.0,
    rmaxs: float = 5.0,
    normalize: bool = True,
    ecp_data: ECPData | None = None,
    cutecp: bool = True,
    cut2_0: float = 35.0,
    cut3_0: float = 45.0,
    ecp_full_range: bool = False,
    dftd3: bool = False,
    iz_orig: np.ndarray | None = None,
    hubbard_u_spec: HubbardUSpec | None = None,
    pcm_cavity: PCMCavityData | None = None,
    pcm_charges: np.ndarray | None = None,
    polarizable_mm: PolarizableMMData | None = None,
    mm_dipoles: np.ndarray | None = None,
    need_pe_mm_grad: bool = True,
    dft_groups_final: list[GridGroup] | None = None,
    exact_xc_grid_grad: bool = False,
    prefer_gpu_3c: bool = False,
    mo_occ_a: np.ndarray | None = None,
    mo_occ_b: np.ndarray | None = None,
    exch_full_fit: ExchangeLRFitData | None = None,
    exch_lr_fit: ExchangeLRFitData | None = None,
    extra_force_terms: Sequence[ForceContributor] = (),
    timer: HierarchicalTimer | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute analytical energy gradients ``(+dE/dR_QM, +dE/dR_MM)`` in Hartree/Bohr.

    Combines 1e (Pulay overlap, kinetic, nuclear attraction, QM/MM), 2c/3c RI-J
    Coulomb, XC grid, optional hybrid/RS exchange (COSX or RI-K), and pluggable
    :class:`ForceContributor` terms (ECP, DFT-D3, C-PCM, PE-QM/MM, plus any
    custom ``extra_force_terms``).

    Sign convention: returns **energy gradients** ``dE/dR`` (matching LIO Fortran
    ``dxyzqm`` / ``dxyzcl``); classical Newtonian forces are ``F = -dE/dR``.

    Args:
        ao_basis: Contracted Cartesian AO basis (``M`` functions).
        aux_basis: Auxiliary RI-J/RI-K fitting basis (``Md`` functions).
        coulomb: Precomputed or direct-3c :class:`CoulombFitData`.
        xc_cache_final: Final-grid :class:`XCCache`.
        iz: QM atomic numbers ``(natom,)`` (effective valence charges when ECP active).
        rqm: QM coordinates ``(natom, 3)`` in Bohr.
        rho_a: Closed-shell total AO density or open-shell alpha density ``(M, M)``.
        rho_b: Open-shell beta AO density ``(M, M)``, or ``None`` for RKS.
        w_energy_mat: Pulay energy-weighted density ``W`` ``(M, M)`` in Hartree.
        rmm: Optional MM coordinates ``(nsol, 3)`` in Bohr.
        pc_mm: Optional MM partial charges ``(nsol,)`` in elementary charge ``e``.
        extra_force_terms: Optional sequence of :class:`ForceContributor` plug-ins.

    Returns:
        Tuple ``(dxyzqm, dxyzcl)`` of ``float64`` gradients in Hartree/Bohr with
        shapes ``(natom, 3)`` and ``(nsol, 3)`` (empty ``(0, 3)`` if no MM atoms).
    """
    if timer is not None:
        timer.start("Forces")
    natom = len(iz)
    has_mm = rmm is not None and pc_mm is not None and len(pc_mm) > 0
    nsol = len(pc_mm) if (has_mm and pc_mm is not None) else 0

    dxyzqm = np.zeros((natom, 3), dtype=np.float64)
    dxyzcl = np.zeros((nsol, 3), dtype=np.float64)

    rho_tot = rho_a if rho_b is None else (rho_a + rho_b)
    # Pulay overlap term enters +dE/dR as -Tr(W * dS/dR); DFT+U and COSX dS terms add directly here.
    neg_w = -w_energy_mat
    if hubbard_u_spec is not None:
        neg_w = neg_w + compute_dftu_pulay_matrix(hubbard_u_spec, rho_a, rho_b)

    # Pre-evaluate COSX exchange forces so its exact overlap-fit dS term folds directly into neg_w!
    dxyzqm_cosx = np.zeros((natom, 3), dtype=np.float64)
    cosx_handled_full = False
    cosx_handled_lr = False
    spin_exch_fac = 0.25 if rho_b is None else 0.50
    if (
        xc_cache_final.hf_alpha > 0.0
        and exch_full_fit is not None
        and exch_full_fit.cosx_data is not None
    ):
        g_c, ws_c = compute_cosx_forces(
            exch_full_fit.cosx_data,
            rho_a,
            rho_b,
            hf_scale=spin_exch_fac * float(xc_cache_final.hf_alpha),
            include_grid_shift=True,
        )
        dxyzqm_cosx += g_c
        neg_w = neg_w + ws_c
        cosx_handled_full = True
    if (
        xc_cache_final.hf_beta > 0.0
        and exch_lr_fit is not None
        and exch_lr_fit.cosx_data is not None
    ):
        g_c, ws_c = compute_cosx_forces(
            exch_lr_fit.cosx_data,
            rho_a,
            rho_b,
            hf_scale=spin_exch_fac * float(xc_cache_final.hf_beta),
            include_grid_shift=True,
        )
        dxyzqm_cosx += g_c
        neg_w = neg_w + ws_c
        cosx_handled_lr = True

    # Fast fused pure-GPU path for persistent MD/AMBER trajectories & chunked CUDA FFI (`s, p, 6d`)
    use_fused_gpu = False
    use_large_cuda_forces = False
    if polarizable_mm is None and (ao_basis.num_functions * coulomb.md > 4_000):
        has_cuda = cuda_ffi.cuda_ffi_available()
        if prefer_gpu_3c or (has_cuda and not exact_xc_grid_grad):
            use_fused_gpu = can_use_gpu_integrals(ao_basis, aux_basis)
            if (
                not use_fused_gpu
                and has_cuda
                and not exact_xc_grid_grad
                and ao_basis.max_l <= 2
                and aux_basis.max_l <= 2
            ):
                use_large_cuda_forces = True

    if use_fused_gpu or use_large_cuda_forces:
        if timer is not None:
            timer.start("Coulomb+Exchange-correlation")
            timer.start("Coulomb gradients")
        p_packed_j = jnp.asarray(pack_lower_density(rho_tot), dtype=jnp.float64)
        af_j = solve_g_metric(coulomb, compute_coulomb_rc(coulomb, p_packed_j))
        if use_fused_gpu:
            dxyzqm, dxyzcl = eval_nonxc_forces_fused_gpu(
                ao_basis,
                aux_basis,
                iz,
                rqm,
                rho_tot,
                neg_w,
                af_j,
                rmm=rmm if has_mm else None,
                pc_mm=pc_mm if has_mm else None,
                rmax=rmax,
                normalize=normalize,
            )
        else:
            dxyzqm, dxyzcl = eval_nonxc_forces_large_cuda(
                ao_basis,
                aux_basis,
                iz,
                rqm,
                rho_tot,
                neg_w,
                af_j,
                rmm=rmm if has_mm else None,
                pc_mm=pc_mm if has_mm else None,
                rmax=rmax,
                normalize=normalize,
            )
    else:
        dxyzqm, dxyzcl = eval_nonxc_forces_cpu_hybrid(
            ao_basis,
            aux_basis,
            coulomb,
            iz,
            rqm,
            rho_tot,
            neg_w,
            rmm=rmm if has_mm else None,
            pc_mm=pc_mm if has_mm else None,
            rmax=rmax,
            normalize=normalize,
            prefer_gpu_3c=prefer_gpu_3c,
            timer=timer,
        )

    if timer is not None:
        timer.pause("Coulomb gradients")
        timer.start("Exchange-correlation gradients")

    # 4. XC Grid Gradient (Exact JGP + Grid-Origin Shift + Becke dw/dR when requested, else legacy White-Bird)
    if exact_xc_grid_grad and dft_groups_final is not None:
        dxyzqm += compute_exact_xc_grid_forces(
            dft_groups_final,
            ao_basis,
            rqm,
            rho_a,
            rho_b,
            normalize=normalize,
            omega_rs=xc_cache_final.omega_rs,
            hf_alpha=xc_cache_final.hf_alpha,
            hf_beta=xc_cache_final.hf_beta,
        )
    else:
        rho_a_j = jnp.asarray(rho_a, dtype=jnp.float64)
        rho_b_j = jnp.asarray(rho_b, dtype=jnp.float64) if rho_b is not None else None
        dxyzqm += evaluate_xc_forces(
            xc_cache_final,
            ao_basis.func_atom,
            natom,
            rho_a_j,
            rho_b_j,
            mo_occ_a=mo_occ_a,
            mo_occ_b=mo_occ_b,
        )

    # 4b. Optional Exact Hybrid / Range-Separated Exchange Gradient (`COSX` or `RI-K`)
    if cosx_handled_full or cosx_handled_lr:
        dxyzqm += dxyzqm_cosx
    rem_alpha = 0.0 if cosx_handled_full else float(xc_cache_final.hf_alpha)
    rem_beta = 0.0 if cosx_handled_lr else float(xc_cache_final.hf_beta)
    if rem_alpha > 0.0 or rem_beta > 0.0:
        dxyzqm += compute_ri_k_forces(
            ao_basis,
            aux_basis,
            coulomb,
            rqm,
            rho_a,
            rho_b,
            omega_rs=xc_cache_final.omega_rs,
            hf_alpha=rem_alpha,
            hf_beta=rem_beta,
            rmax=rmax,
            normalize=normalize,
            exch_full_fit=exch_full_fit,
        )

    if timer is not None:
        timer.pause("Exchange-correlation gradients")
        timer.pause("Coulomb+Exchange-correlation")

    # 5–8. Pluggable ForceContributor add-ons (ECP, DFT-D3, C-PCM, PE-QM/MM, custom terms)
    force_terms: list[ForceContributor] = []
    if ecp_data is not None:
        force_terms.append(
            ECPForceContributor(
                ecp_data=ecp_data,
                ao_basis=ao_basis,
                rqm=rqm,
                cutecp=cutecp,
                cut2_0=cut2_0,
                cut3_0=cut3_0,
                ecp_full_range=ecp_full_range,
                normalize=normalize,
            )
        )
    if dftd3:
        force_terms.append(
            DFTD3ForceContributor(iz=iz_orig if iz_orig is not None else iz, rqm=rqm)
        )
    if pcm_cavity is not None:
        force_terms.append(
            PCMForceContributor(cavity=pcm_cavity, ao_basis=ao_basis, pcm_charges=pcm_charges)
        )
    if polarizable_mm is not None:
        force_terms.append(
            PolarizableMMForceContributor(
                pe_data=polarizable_mm,
                ao_basis=ao_basis,
                mm_dipoles=mm_dipoles,
                need_mm_grad=need_pe_mm_grad,
            )
        )
    force_terms.extend(extra_force_terms)

    for term in force_terms:
        label = getattr(term, "timer_label", None)
        if timer is not None and label:
            timer.start(label)
        g_qm_term, g_mm_term = term.evaluate_forces(rho_a, rho_b)
        dxyzqm += g_qm_term
        if g_mm_term is not None and len(g_mm_term) > 0:
            if len(dxyzcl) == len(g_mm_term):
                dxyzcl += g_mm_term
            elif len(dxyzcl) == 0:
                dxyzcl = g_mm_term.copy()
            elif len(g_mm_term) < len(dxyzcl):
                dxyzcl[: len(g_mm_term)] += g_mm_term
        if timer is not None and label:
            timer.pause(label)

    if timer is not None:
        timer.pause("Forces")
    return dxyzqm, dxyzcl
