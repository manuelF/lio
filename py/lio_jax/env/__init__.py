"""Environment embedding operators, physical corrections, and force-field parameters.

Eagerly exports all SCF/force-safe environment operators (``mm_params``,
``ecp``, ``dftu``, ``dftd3``, ``solvation``, ``polarizable_mm``, ``terms``).
Higher-level SCF/force drivers in this subpackage (``lio_jax.env.cdft`` and
``lio_jax.env.qmmm``) should be imported from their dedicated submodules.
"""

from __future__ import annotations

from lio_jax.env import dftd3, dftu, ecp, mm_params, polarizable_mm, solvation, terms
from lio_jax.env.dftd3 import compute_dftd3
from lio_jax.env.dftu import (
    HubbardAtomBlock,
    HubbardUSpec,
    build_broken_symmetry_zeeman_bias,
    build_hubbard_u_spec,
    compute_dftu_pulay_matrix,
    compute_lowdin_spin_and_s2,
    compute_symmetric_s_half,
    compute_yamaguchi_j_cm1,
    eval_dftu_closed,
    eval_dftu_closed_gpu,
    eval_dftu_open,
    eval_dftu_open_gpu,
    flip_spin_density,
)
from lio_jax.env.ecp import (
    ECPData,
    ElementECP,
    compute_ecp_forces,
    compute_ecp_integrals,
    load_ecp_data,
)
from lio_jax.env.mm_params import (
    BB_CHARGES,
    COVALENT_RADII_ANG,
    DEFAULT_LJ_BY_Z,
    FF14SB_SIDECHAIN_CHARGES,
    GENERIC_HET_CHARGE_BY_Z,
    RESIDUE_FORMAL_CHARGE,
)
from lio_jax.env.polarizable_mm import (
    PolarizableMMData,
    build_polarizable_mm,
    compute_polarizable_mm_forces,
    default_thole_alphas_from_z,
    eval_pe_clr_correction,
    eval_pe_td_response,
    eval_polarizable_mm_scf,
    eval_qm_electronic_field,
    solve_induced_dipoles,
    update_polarizable_mm_qm_coords,
)
from lio_jax.env.solvation import (
    PCMCavityData,
    build_pcm_cavity,
    compute_pcm_forces,
    eval_pcm_clr_correction,
    eval_pcm_scf,
    eval_pcm_td_response,
    solve_pcm_charges,
)
from lio_jax.env.terms import (
    DFTD3ForceContributor,
    ECPForceContributor,
    HubbardUHamiltonianTerm,
    PCMForceContributor,
    PCMHamiltonianTerm,
    PolarizableMMForceContributor,
    PolarizableMMHamiltonianTerm,
)

__all__ = [
    "dftd3",
    "dftu",
    "ecp",
    "mm_params",
    "polarizable_mm",
    "solvation",
    "terms",
    "BB_CHARGES",
    "COVALENT_RADII_ANG",
    "DEFAULT_LJ_BY_Z",
    "DFTD3ForceContributor",
    "ECPData",
    "ECPForceContributor",
    "ElementECP",
    "FF14SB_SIDECHAIN_CHARGES",
    "GENERIC_HET_CHARGE_BY_Z",
    "HubbardAtomBlock",
    "HubbardUHamiltonianTerm",
    "HubbardUSpec",
    "PCMCavityData",
    "PCMForceContributor",
    "PCMHamiltonianTerm",
    "PolarizableMMData",
    "PolarizableMMForceContributor",
    "PolarizableMMHamiltonianTerm",
    "RESIDUE_FORMAL_CHARGE",
    "build_broken_symmetry_zeeman_bias",
    "build_hubbard_u_spec",
    "build_pcm_cavity",
    "build_polarizable_mm",
    "compute_dftd3",
    "compute_dftu_pulay_matrix",
    "compute_ecp_forces",
    "compute_ecp_integrals",
    "compute_lowdin_spin_and_s2",
    "compute_pcm_forces",
    "compute_polarizable_mm_forces",
    "compute_symmetric_s_half",
    "compute_yamaguchi_j_cm1",
    "default_thole_alphas_from_z",
    "eval_dftu_closed",
    "eval_dftu_closed_gpu",
    "eval_dftu_open",
    "eval_dftu_open_gpu",
    "eval_pcm_clr_correction",
    "eval_pcm_scf",
    "eval_pcm_td_response",
    "eval_pe_clr_correction",
    "eval_pe_td_response",
    "eval_polarizable_mm_scf",
    "eval_qm_electronic_field",
    "flip_spin_density",
    "load_ecp_data",
    "solve_induced_dipoles",
    "solve_pcm_charges",
    "update_polarizable_mm_qm_coords",
]
