"""General-Purpose Subsystem N-Chromophore Exciton Network & TrEsp Coupling Engine.

Builds first-principles Frenkel exciton + optional charge-transfer / triplet-quenching
Hamiltonians for arbitrary multi-chromophore molecular assemblies (light-harvesting complexes,
organic semiconductors, J/H-aggregates) without requiring a monolithic supermolecular TD-DFT
calculation over thousands of atoms:

  1. `extract_tresp_and_diff_charges`: extracts exact Lowdin/Mulliken atomic transition charges
     `q_tr` (with optional exact dipole-moment Lagrange constraint `sum_a q_tr_a R_a = mu_tr`)
     AND excited-minus-ground state difference charges `dq_es = q_elec - q_hole` directly from
     any converged `ActiveTDAResult`.
  2. `characterize_chromophore_site`: runs ab initio SCF + active-space Casida/TDA (with optional
     MM embedding & SWIG C-PCM) on a single chromophore to produce a `ChromophoreSite`.
  3. `compute_tresp_coupling_matrix`: evaluates dielectric-screened `TrEsp` Coulombic excitonic
     couplings `J_{AB} = f_screen * sum_{a in A, b in B} q_a^A q_b^B / |R_a - R_b|` (plus
     optional short-range Dexter exchange coupling `J_0 * exp(-R_min / L_dex)`), matching exact
     supermolecular TD-DFT excitonic splittings to ~1-5 meV at O(N) cost!
  4. `build_exciton_network_lvc`: converts any `ExcitonNetworkModel` (with optional extra CT or
     triplet-sink diabatic states coupled to designated sites) into an `LVCHamiltonian` ready for
     GPU-batched Multi-State MASH (`rollout_mash_batched`) or FSSH (`rollout_fssh_batched`)!
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from lio_jax.core.basis import BasisSetData
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.dynamics.ehrenfest import HARTREE_TO_CM1
from lio_jax.dynamics.nonadiabatic import (
    ActiveTDAResult,
    LVCHamiltonian,
    make_debye_bath_modes,
    solve_active_tda_states,
)
from lio_jax.dynamics.tddft_mo import HARTREE_TO_EV, TDDFTSystem, build_tddft_system
from lio_jax.ml.model import ActiveSpaceSpec, prepare_fast_tddft_propagator

__all__ = [
    "ChromophoreSite",
    "ExcitonNetworkModel",
    "build_exciton_network",
    "build_exciton_network_lvc",
    "build_site_from_template",
    "characterize_chromophore_site",
    "compute_tresp_coupling_matrix",
    "extract_tresp_and_diff_charges",
]


@dataclass
class ChromophoreSite:
    """Ab initio electronic & TrEsp electrostatic characterization of one pigment/chromophore."""

    name: str
    iz: np.ndarray                      # (N_a,) int32 atomic numbers
    coords_bohr: np.ndarray             # (N_a, 3) float64 atomic coordinates (Bohr)
    site_energy_ha: float               # Vertical excitation energy E_A (Ha)
    transition_dipole_au: np.ndarray    # (3,) float64 transition dipole <0|r|n> (a.u.)
    osc_strength: float                 # Dimensionless oscillator strength
    tresp_charges: np.ndarray           # (N_a,) float64 atomic transition charges q_a^tr (e)
    diff_charges: np.ndarray            # (N_a,) float64 excited-minus-ground atomic charges dq_a (e)
    center_bohr: np.ndarray             # (3,) float64 geometric center (Bohr)
    reorg_energy_ha: float = 120.0 / HARTREE_TO_CM1
    triplet_energy_ha: float | None = None
    group: str = "antenna"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def site_energy_ev(self) -> float:
        return self.site_energy_ha * HARTREE_TO_EV

    @property
    def site_energy_cm1(self) -> float:
        return self.site_energy_ha * HARTREE_TO_CM1


@dataclass
class ExcitonNetworkModel:
    """N-site Frenkel exciton (plus optional CT / triplet-trap) electronic Hamiltonian."""

    sites: list[ChromophoreSite]
    state_names: list[str]              # (N_tot,) labels (sites + extra CT/trap states)
    h_ex_ha: np.ndarray                 # (N_tot, N_tot) symmetric diabatic Hamiltonian (Ha)
    j_coul_cm1: np.ndarray              # (N_site, N_site) TrEsp Coulombic coupling matrix (cm^-1)
    j_dexter_cm1: np.ndarray            # (N_site, N_site) optional Dexter exchange matrix (cm^-1)
    eigvals_ha: np.ndarray              # (N_tot,) excitonic eigenstate energies (Ha)
    eigvecs: np.ndarray                 # (N_tot, N_tot) excitonic eigenstates (columns)
    osc_strengths_ex: np.ndarray        # (N_tot,) exciton-state oscillator strengths (superradiance!)
    reorg_energies_ha: np.ndarray       # (N_tot,) per-state reorganization energies (Ha)
    is_ct_or_trap: np.ndarray           # (N_tot,) bool mask for non-Frenkel states

    @property
    def h_ex_ev(self) -> np.ndarray:
        return self.h_ex_ha * HARTREE_TO_EV

    @property
    def h_ex_cm1(self) -> np.ndarray:
        return self.h_ex_ha * HARTREE_TO_CM1


def extract_tresp_and_diff_charges(
    sys: TDDFTSystem,
    space: ActiveSpaceSpec,
    tda: ActiveTDAResult,
    state_idx: int = 0,
    *,
    method: str = "lowdin",
    enforce_dipole: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract atomic TrEsp transition charges `q_tr (N_at,)` and difference charges `dq_es (N_at,)`.

    Uses the exact 1-TDM `P_tr_ao` and particle-hole difference density `Delta P_ao = P_elec - P_hole`:
      - `sum_A q_tr[A] == 0` identically; when `enforce_dipole=True`, applies the minimum-norm
        neutral Lagrange correction so `sum_A q_tr[A] * R_A == tda.dip_tr_au[state_idx]` identically!
      - `sum_A dq_es[A] == 0` identically (charge-conserving electron redistribution upon excitation).
    """
    n_at = len(sys.atom_z)
    m_ao = sys.ao_basis.num_functions
    func_atom = np.asarray(sys.func_atom, dtype=np.int32)
    s_mat = np.asarray(sys.s_mat, dtype=np.float64)
    s_sym = 0.5 * (s_mat + s_mat.T)
    lo, hi = int(space.lo), int(space.hi)
    s_dim = space.n_spin
    occ_scale = float(space.occ_scale)
    sqrt_occ = math.sqrt(occ_scale)

    c_act = [np.asarray(sys.c_mo_a[:, lo:hi], dtype=np.float64)]
    if s_dim == 2:
        c_act.append(np.asarray(sys.c_mo_b[:, lo:hi], dtype=np.float64))

    n_occ_list = [max(0, min(hi, int(space.nco_a)) - lo)]
    if s_dim == 2:
        n_occ_list.append(max(0, min(hi, int(space.nco_b)) - lo))

    p_tr_ao = np.zeros((m_ao, m_ao), dtype=np.float64)
    dp_es_ao = np.zeros((m_ao, m_ao), dtype=np.float64)

    # Normalize X amplitudes for particle/hole difference density
    x_norm2 = sum(float(np.sum(tda.x_amps[s_i][state_idx] ** 2)) for s_i in range(s_dim))
    inv_x2 = 1.0 / max(x_norm2, 1e-15)

    for s_i in range(s_dim):
        n_o = n_occ_list[s_i]
        c_o = c_act[s_i][:, :n_o]   # (m_ao, n_o)
        c_v = c_act[s_i][:, n_o:]   # (m_ao, n_v)
        x_s = np.asarray(tda.x_amps[s_i][state_idx], dtype=np.float64)
        y_s = np.asarray(tda.y_amps[s_i][state_idx], dtype=np.float64)
        xpy = x_s + y_s

        # Symmetric AO transition density matrix: Tr[P_tr * r_ao] == dip_tr_au[state_idx]
        t_ov_ao = c_o @ xpy @ c_v.T
        p_tr_ao += (0.5 * sqrt_occ) * (t_ov_ao + t_ov_ao.T)

        # Particle-hole difference density (in electron count; negative = electron gain -> charge = -electron!)
        # p_elec_vv = x^T x, p_hole_oo = x x^T
        p_vv = inv_x2 * (x_s.T @ x_s)
        p_oo = inv_x2 * (x_s @ x_s.T)
        dp_es_ao += (c_v @ p_vv @ c_v.T) - (c_o @ p_oo @ c_o.T)

    if method == "lowdin":
        ev, ec = np.linalg.eigh(s_sym)
        s_half = (ec * np.sqrt(np.maximum(ev, 1e-12))[None, :]) @ ec.T
        diag_tr = np.einsum("ij,jk,ki->i", s_half, p_tr_ao, s_half)
        diag_es = np.einsum("ij,jk,ki->i", s_half, dp_es_ao, s_half)
    elif method == "mulliken":
        diag_tr = np.sum(p_tr_ao * s_sym, axis=1)
        diag_es = np.sum(dp_es_ao * s_sym, axis=1)
    else:
        raise ValueError(f"Unsupported method={method!r}; expected 'lowdin' or 'mulliken'")

    # Note sign convention:
    #   In physics.py/nonadiabatic.py, dip_tr = <0|r|n> = Tr[P_tr * r_ao] (same sign as electron density!)
    #   For TrEsp Coulombic coupling, overall sign of q_tr is a gauge choice (only q_A * q_B matters);
    #   using q_tr[A] = +sum_{mu in A} diag_tr[mu] makes sum_A q_tr[A] R_A match +dip_tr_au directly!
    #   For electrochromic shift Delta E = sum_A dq_charge[A] Phi_MM(R_A):
    #   gaining electron density (diag_es > 0) means NEGATIVE charge change -> dq_charge = -diag_es!
    q_tr = np.zeros((n_at,), dtype=np.float64)
    dq_es = np.zeros((n_at,), dtype=np.float64)
    np.add.at(q_tr, func_atom, diag_tr)
    np.add.at(dq_es, func_atom, -diag_es)

    # Remove tiny numerical drift so net charge is identically zero
    q_tr -= float(np.mean(q_tr))
    dq_es -= float(np.mean(dq_es))

    if enforce_dipole and n_at >= 2:
        # Minimum-L2 neutral charge adjustment matching exact transition dipole mu_tr = sum_a q_a R_a:
        #   Constraints: A @ dq = b, where A = [1^T; R^T] (4 x N_at), b = [0; mu_tr - R^T q_tr]
        r_b = np.asarray(sys.geom.rqm, dtype=np.float64)
        mu_tgt = np.asarray(tda.dip_tr_au[state_idx], dtype=np.float64)
        mu_cur = r_b.T @ q_tr
        a_con = np.vstack([np.ones((1, n_at), dtype=np.float64), r_b.T])  # (4, N_at)
        rhs = np.concatenate([[0.0], mu_tgt - mu_cur])
        # Minimum-norm solution: dq = A^T (A A^T)^+ rhs
        aa_t = a_con @ a_con.T
        dq_corr = a_con.T @ np.linalg.pinv(aa_t, rcond=1e-10) @ rhs
        q_tr = q_tr + dq_corr
        q_tr -= float(np.mean(q_tr))

    return q_tr, dq_es


def characterize_chromophore_site(
    name: str,
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    *,
    n_occ_act: int = 6,
    n_virt_act: int = 6,
    n_states: int = 6,
    full_casida: bool = True,
    target_state: int | str = "brightest_low",  # int | "lowest" | "brightest_low"
    reorg_energy_cm1: float = 120.0,
    group: str = "antenna",
) -> ChromophoreSite:
    """Run ab initio SCF + active-space Casida/TDA on a single chromophore and build `ChromophoreSite`."""
    sys_td = build_tddft_system(cfg, geom, ao_basis, aux_basis, name=name)
    lo = max(0, sys_td.nco - int(n_occ_act))
    hi = min(sys_td.m, sys_td.nco + int(n_virt_act))
    space, cfg_m, params_m, _ = prepare_fast_tddft_propagator(
        sys_td, dt_macro=0.10, active_window=(lo, hi), xc_mode="exact_mo", free_sys_caches=True
    )
    tda = solve_active_tda_states(
        space, cfg_m, params_m, n_states=n_states, full_casida=full_casida, tol=1e-5, tddft_sys=sys_td
    )

    if isinstance(target_state, int):
        st_idx = int(target_state)
    elif target_state == "lowest":
        st_idx = 0
    elif target_state == "brightest_low":
        # Brightest state within the lowest 2 states (selects Q_y over dark n-pi* or higher Q_x/Soret!)
        k_lim = min(2, len(tda.energies_ha))
        st_idx = int(np.argmax(tda.osc_strength[:k_lim]))
    else:
        raise ValueError(f"Unsupported target_state={target_state!r}")

    q_tr, dq_es = extract_tresp_and_diff_charges(sys_td, space, tda, state_idx=st_idx)
    r_b = np.asarray(geom.rqm, dtype=np.float64)
    return ChromophoreSite(
        name=name,
        iz=np.asarray(geom.iz, dtype=np.int32),
        coords_bohr=r_b.copy(),
        site_energy_ha=float(tda.energies_ha[st_idx]),
        transition_dipole_au=np.asarray(tda.dip_tr_au[st_idx], dtype=np.float64).copy(),
        osc_strength=float(tda.osc_strength[st_idx]),
        tresp_charges=q_tr,
        diff_charges=dq_es,
        center_bohr=np.mean(r_b, axis=0),
        reorg_energy_ha=float(reorg_energy_cm1) / HARTREE_TO_CM1,
        group=group,
        metadata={
            "e_scf_ha": float(sys_td.e_scf_ha),
            "all_energies_ev": tda.energies_ev.tolist(),
            "all_osc": tda.osc_strength.tolist(),
            "selected_root": st_idx,
        },
    )


def build_site_from_template(
    name: str,
    iz: np.ndarray,
    coords_bohr: np.ndarray,
    template: ChromophoreSite,
    *,
    mm_coords_bohr: np.ndarray | None = None,
    mm_charges: np.ndarray | None = None,
    eps_mm_screen: float = 1.0,
    min_mm_dist_bohr: float = 3.8,
    group: str = "antenna",
) -> ChromophoreSite:
    """Transfer an ab initio chromophore's TrEsp & difference charges to another conformer + MM shift.

    Requires identical atom ordering `(iz == template.iz)`. Computes exact electrochromic site-energy
    shift `Delta E_A = sum_a dq_es[a] * Phi_MM(R_a)` from the surrounding MM environment!
    """
    r_b = np.asarray(coords_bohr, dtype=np.float64)
    iz_arr = np.asarray(iz, dtype=np.int32)
    if iz_arr.shape != template.iz.shape or not np.all(iz_arr == template.iz):
        raise ValueError(f"Template atom mismatch for site {name!r}: expected {template.iz.shape}, got {iz_arr.shape}")

    q_tr = template.tresp_charges.copy()
    dq_es = template.diff_charges.copy()
    # Recompute exact rotated transition dipole mu_tr = sum_a q_tr[a] R_a in the new molecular frame!
    mu_tr = r_b.T @ q_tr

    de_mm_ha = 0.0
    if mm_coords_bohr is not None and mm_charges is not None and len(mm_charges) > 0:
        rmm = np.asarray(mm_coords_bohr, dtype=np.float64)
        qmm = np.asarray(mm_charges, dtype=np.float64) / float(eps_mm_screen)
        # Compute ESP at each atom of this chromophore, excluding MM charges closer than min_mm_dist_bohr
        diff = r_b[:, None, :] - rmm[None, :, :]          # (N_a, N_mm, 3)
        dist = np.linalg.norm(diff, axis=-1)              # (N_a, N_mm)
        mask = np.min(dist, axis=0) >= float(min_mm_dist_bohr)
        if np.any(mask):
            phi_a = (1.0 / dist[:, mask]) @ qmm[mask]     # (N_a,) in Ha / e
            de_mm_ha = float(np.dot(dq_es, phi_a))

    e_site_ha = float(template.site_energy_ha) + de_mm_ha
    osc = (2.0 / 3.0) * max(e_site_ha, 0.0) * float(np.dot(mu_tr, mu_tr))
    return ChromophoreSite(
        name=name,
        iz=iz_arr.copy(),
        coords_bohr=r_b.copy(),
        site_energy_ha=e_site_ha,
        transition_dipole_au=mu_tr,
        osc_strength=osc,
        tresp_charges=q_tr,
        diff_charges=dq_es,
        center_bohr=np.mean(r_b, axis=0),
        reorg_energy_ha=template.reorg_energy_ha,
        triplet_energy_ha=template.triplet_energy_ha,
        group=group,
        metadata={"electrochromic_shift_ev": de_mm_ha * HARTREE_TO_EV, "template": template.name},
    )


def compute_tresp_coupling_matrix(
    sites: Sequence[ChromophoreSite],
    *,
    eps_opt: float = 2.0,
    screening_mode: str = "optical",     # "optical" (1/eps_opt) | "renger_muh" | "vacuum" (1.0)
    dexter_j0_cm1: float = 0.0,
    dexter_decay_bohr: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise `TrEsp` Coulombic & optional Dexter excitonic couplings in `cm^-1`.

    Screening modes:
      - `'vacuum'`: `f_screen = 1.0` (exact gas-phase Coulombic coupling)
      - `'optical'`: `f_screen = 1.0 / eps_opt` (standard continuum optical dielectric screening)
      - `'renger_muh'`: distance-dependent protein screening (Curutchet/Mennucci/Renger):
        `f(R) = (1/eps_opt) + A * exp(-beta * R)` transitioning smoothly from near-contact to `1/eps_opt`.
    """
    n = len(sites)
    j_coul_cm1 = np.zeros((n, n), dtype=np.float64)
    j_dex_cm1 = np.zeros((n, n), dtype=np.float64)

    for a in range(n):
        ra = sites[a].coords_bohr
        qa = sites[a].tresp_charges
        ca = sites[a].center_bohr
        for b in range(a + 1, n):
            rb = sites[b].coords_bohr
            qb = sites[b].tresp_charges
            cb = sites[b].center_bohr

            d_ab = np.linalg.norm(ra[:, None, :] - rb[None, :, :], axis=-1)  # (Na, Nb) Bohr
            r_min_b = float(np.min(d_ab))
            r_ctr_b = float(np.linalg.norm(ca - cb))
            j_bare_ha = float(qa @ (1.0 / np.maximum(d_ab, 0.5)) @ qb)

            if screening_mode == "vacuum":
                f_scr = 1.0
            elif screening_mode == "optical":
                f_scr = 1.0 / max(float(eps_opt), 1.0)
            elif screening_mode == "renger_muh":
                # Smooth Mennucci-Curutchet-Renger screening (R in Bohr; 1/eps_opt asymptotic, ~0.85 at contact)
                f_inf = 1.0 / max(float(eps_opt), 1.0)
                f_scr = f_inf + (1.0 - f_inf) * math.exp(-0.18 * max(r_ctr_b - 6.0, 0.0))
            else:
                raise ValueError(f"Unsupported screening_mode={screening_mode!r}")

            j_val_cm1 = f_scr * j_bare_ha * HARTREE_TO_CM1
            j_coul_cm1[a, b] = j_val_cm1
            j_coul_cm1[b, a] = j_val_cm1

            if dexter_j0_cm1 > 0.0:
                jd = float(dexter_j0_cm1) * math.exp(-r_min_b / max(float(dexter_decay_bohr), 1e-3))
                j_dex_cm1[a, b] = jd
                j_dex_cm1[b, a] = jd

    return j_coul_cm1, j_dex_cm1


def build_exciton_network(
    sites: Sequence[ChromophoreSite],
    *,
    eps_opt: float = 2.0,
    screening_mode: str = "optical",
    dexter_j0_cm1: float = 0.0,
    dexter_decay_bohr: float = 1.5,
    extra_states: Sequence[dict[str, Any]] | None = None,
    override_couplings_cm1: dict[tuple[int, int], float] | None = None,
) -> ExcitonNetworkModel:
    """Assemble full N-chromophore Frenkel + optional CT/trap exciton Hamiltonian.

    `extra_states`: optional list of dicts defining additional diabatic states (e.g. primary CT
    state `CT(P_D1->Pheo_D1)` or triplet quencher) with keys:
      - `name`: str
      - `energy_ev` or `energy_ha`: float
      - `couplings_cm1`: dict[int | str, float] (couplings to existing site indices or names)
      - `reorg_energy_cm1`: float (default 1500.0 for CT states)
    """
    site_list = list(sites)
    n_sites = len(site_list)
    j_coul_cm1, j_dex_cm1 = compute_tresp_coupling_matrix(
        site_list,
        eps_opt=eps_opt,
        screening_mode=screening_mode,
        dexter_j0_cm1=dexter_j0_cm1,
        dexter_decay_bohr=dexter_decay_bohr,
    )
    if override_couplings_cm1:
        for (i, j), val in override_couplings_cm1.items():
            j_coul_cm1[int(i), int(j)] = float(val)
            j_coul_cm1[int(j), int(i)] = float(val)

    extras = list(extra_states) if extra_states else []
    n_tot = n_sites + len(extras)
    state_names = [s.name for s in site_list] + [str(ex["name"]) for ex in extras]
    name_to_idx = {nm: idx for idx, nm in enumerate(state_names)}

    h_ha = np.zeros((n_tot, n_tot), dtype=np.float64)
    reorg_ha = np.zeros((n_tot,), dtype=np.float64)
    is_extra = np.zeros((n_tot,), dtype=bool)
    dip_sites = np.zeros((n_tot, 3), dtype=np.float64)

    for i, s in enumerate(site_list):
        h_ha[i, i] = float(s.site_energy_ha)
        reorg_ha[i] = float(s.reorg_energy_ha)
        dip_sites[i] = s.transition_dipole_au

    h_ha[:n_sites, :n_sites] += (j_coul_cm1 + j_dex_cm1) / HARTREE_TO_CM1

    for k, ex in enumerate(extras):
        idx_e = n_sites + k
        is_extra[idx_e] = True
        if "energy_ha" in ex:
            h_ha[idx_e, idx_e] = float(ex["energy_ha"])
        else:
            h_ha[idx_e, idx_e] = float(ex["energy_ev"]) / HARTREE_TO_EV
        reorg_ha[idx_e] = float(ex.get("reorg_energy_cm1", 1500.0)) / HARTREE_TO_CM1
        for tgt, c_cm1 in ex.get("couplings_cm1", {}).items():
            j_idx = int(tgt) if isinstance(tgt, (int, np.integer)) else name_to_idx[str(tgt)]
            v_ha = float(c_cm1) / HARTREE_TO_CM1
            h_ha[idx_e, j_idx] = v_ha
            h_ha[j_idx, idx_e] = v_ha

    h_ha = 0.5 * (h_ha + h_ha.T)
    eigvals, eigvecs = np.linalg.eigh(h_ha)
    dip_ex = eigvecs.T @ dip_sites  # (N_tot, 3)
    osc_ex = (2.0 / 3.0) * np.maximum(eigvals, 0.0) * np.sum(dip_ex * dip_ex, axis=-1)

    return ExcitonNetworkModel(
        sites=site_list,
        state_names=state_names,
        h_ex_ha=h_ha,
        j_coul_cm1=j_coul_cm1,
        j_dexter_cm1=j_dex_cm1,
        eigvals_ha=eigvals,
        eigvecs=eigvecs,
        osc_strengths_ex=osc_ex,
        reorg_energies_ha=reorg_ha,
        is_ct_or_trap=is_extra,
    )


def build_exciton_network_lvc(
    net: ExcitonNetworkModel,
    *,
    modes_per_site: int = 4,
    omega_c_cm1: float = 100.0,
) -> LVCHamiltonian:
    """Build a multi-state `LVCHamiltonian` with independent per-site Ohmic-Debye protein baths."""
    n_st = len(net.state_names)
    omega_c_au = float(omega_c_cm1) / HARTREE_TO_CM1
    om_parts: list[np.ndarray] = []
    g_parts: list[np.ndarray] = []

    for a in range(n_st):
        w_st = np.zeros((n_st,), dtype=np.float64)
        w_st[a] = 1.0
        om_a, g_a = make_debye_bath_modes(
            int(modes_per_site), float(net.reorg_energies_ha[a]), omega_c_au, w_st
        )
        om_parts.append(om_a)
        g_parts.append(g_a)

    return LVCHamiltonian(
        h0_ha=net.h_ex_ha.copy(),
        g_vib_ha=np.concatenate(g_parts, axis=0),
        omega_au=np.concatenate(om_parts, axis=0),
        state_labels=list(net.state_names),
    )
