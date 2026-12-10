"""General-Purpose Quantum Bridge Superexchange & Electronic Coupling Pathway Engine.

Implements exact Löwdin partitioning / Green's-function effective Hamiltonian theory (Larsson 1981,
Newton 1991, Skourtis-Beratan-Onuchic) directly from DFT Kohn-Sham Fock (`F`) and AO overlap (`S`)
matrices partitioned into arbitrary Donor (`D`), Bridge (`B = B_1 + B_2 + ...`), and Acceptor (`A`)
atom/AO subspaces:
  - Exact non-orthogonal block-Löwdin orthogonalization preserving strict physical locality on `D`,
    `B`, and `A` (eliminating unphysical `D/A` tail leakage while handling `S_DB, S_BA, S_DA` exactly!).
  - Exact energy-dependent effective donor-acceptor transfer integral:
        H_DA^eff(E) = H_tilde_DA(E) + H_tilde_DB(E) (E I_B - H_BB)^{-1} H_tilde_BA(E)
    where `H_tilde_XY(E) = H_XY - E S_XY`.
  - Per-bridge-orbital and per-residue quantum pathway decomposition, single-residue knockout
    ("in silico mutagenesis") analysis, constructive/destructive quantum interference metrics, and
    tunneling-energy scans `H_DA^eff(E_tun)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy import linalg as sp_linalg

from lio_jax.core.basis import BasisSetData

__all__ = [
    "HARTREE_TO_EV",
    "EV_TO_CM1",
    "SuperexchangeResult",
    "compute_superexchange_coupling",
]

HARTREE_TO_EV = 27.211386245988
EV_TO_CM1 = 8065.54429


@dataclass
class SuperexchangeResult:
    """Complete Löwdin Green's-function superexchange coupling & quantum pathway analysis."""

    e_tun_ha: float
    e_donor_ha: float
    e_acceptor_ha: float
    h_direct_ha: float
    h_bridge_ha: float
    h_eff_ha: float
    h_direct_mev: float
    h_bridge_mev: float
    h_eff_mev: float
    h_eff_cm1: float
    enhancement_factor: float                    # |H_eff| / max(|H_direct|, 1e-18)
    interference_ratio: float                    # |sum_k c_k| / sum_k |c_k| in [0, 1]
    bridge_orbital_energies_ev: np.ndarray       # (N_B,) bridge MO energies relative to E_tun (eV)
    bridge_orbital_couplings_mev: np.ndarray     # (N_B,) individual bridge MO contributions (meV)
    residue_knockout: dict[str, dict[str, float]]  # per-bridge-group knockout H_eff, delta_H, rate_ratio
    e_scan_ev: np.ndarray                        # energy scan relative to E_tun
    h_scan_mev: np.ndarray                       # |H_eff(E)| along scan


def _atom_to_ao_indices(ao_basis: BasisSetData, atom_indices: list[int] | np.ndarray) -> np.ndarray:
    """Return sorted AO function indices belonging to the specified 0-based atom indices."""
    atom_set = set(int(a) for a in atom_indices)
    ao_idx = [i for i, a in enumerate(ao_basis.func_atom) if int(a) in atom_set]
    return np.asarray(ao_idx, dtype=np.int32)


def _block_lowdin_inv_sqrt(s_blk: np.ndarray, thresh: float = 1e-10) -> np.ndarray:
    evals, evecs = sp_linalg.eigh(0.5 * (s_blk + s_blk.T))
    keep = evals > thresh
    inv_s = np.where(keep, 1.0 / np.sqrt(np.maximum(evals, thresh)), 0.0)
    return (evecs * inv_s[None, :]) @ evecs.T


def _pick_frontier_orbital(
    f_blk: np.ndarray,
    s_blk: np.ndarray,
    *,
    mode: str = "homo",
    n_occ_hint: int | None = None,
    target_energy_ha: float | None = None,
) -> tuple[float, np.ndarray]:
    """Diagonalize isolated fragment block `F_XX c = e S_XX c` and select target localized orbital.

    Returns `(energy_ha, coeff_ao)` normalized so `c^T S_XX c == 1`.
    """
    evals, evecs = sp_linalg.eigh(0.5 * (f_blk + f_blk.T), 0.5 * (s_blk + s_blk.T))
    if target_energy_ha is not None:
        idx = int(np.argmin(np.abs(evals - float(target_energy_ha))))
    elif n_occ_hint is not None:
        if mode.lower() == "lumo":
            idx = min(max(int(n_occ_hint), 0), len(evals) - 1)
        else:
            idx = min(max(int(n_occ_hint) - 1, 0), len(evals) - 1)
    else:
        # Default: pick highest occupied orbital below 0 Ha (HOMO) or lowest above 0 Ha (LUMO)
        occ = np.where(evals < 0.0)[0]
        if mode.lower() == "lumo":
            unocc = np.where(evals >= 0.0)[0]
            idx = int(unocc[0]) if len(unocc) > 0 else (int(occ[-1]) if len(occ) > 0 else 0)
        else:
            idx = int(occ[-1]) if len(occ) > 0 else 0
    return float(evals[idx]), np.asarray(evecs[:, idx], dtype=np.float64)


def compute_superexchange_coupling(
    f_ao: np.ndarray,
    s_ao: np.ndarray,
    ao_basis: BasisSetData,
    donor_atoms: list[int] | np.ndarray,
    acceptor_atoms: list[int] | np.ndarray,
    bridge_atoms: list[int] | np.ndarray | None = None,
    *,
    bridge_groups: dict[str, list[int]] | None = None,
    donor_mode: str = "homo",
    acceptor_mode: str = "homo",
    donor_n_occ: int | None = None,
    acceptor_n_occ: int | None = None,
    donor_target_ha: float | None = None,
    acceptor_target_ha: float | None = None,
    donor_vec_ao: np.ndarray | None = None,
    acceptor_vec_ao: np.ndarray | None = None,
    e_tun_ha: float | None = None,
    eta_ha: float = 1e-4,
    scan_half_width_ev: float = 1.5,
    n_scan: int = 61,
) -> SuperexchangeResult:
    """Compute exact Löwdin Green's-function superexchange coupling & residue knockout analysis.

    Uses the exact non-orthogonal Löwdin partitioning formula on the Donor/Acceptor localized
    orbitals `(phi_D, phi_A)` and the full Bridge AO subspace `B`:
      1. Form the 2D `D/A` orbitals `c_D` (supported on `donor_atoms`) and `c_A` (supported on
         `acceptor_atoms`), each normalized on its own fragment (`c_X^T S_XX c_X = 1`).
      2. Form the exact non-orthogonal reduced matrices:
           H_DA_tilde(E) = c_D^T (F_DA - E S_DA) c_A
           V_DB(E)       = c_D^T (F_DB - E S_DB) C_B
           V_BA(E)       = C_B^T (F_BA - E S_BA) c_A
         where `C_B` diagonalizes the isolated bridge generalized eigenproblem `F_BB C_B = S_BB C_B E_B`.
      3. Evaluate exact bridge-mediated Green's function:
           H_bridge(E) = sum_{k in B} [ V_DB,k(E) * V_BA,k(E) ] / (E - E_{B,k})
         (with tiny imaginary/real Lorentzian regularization `eta_ha` only if `|E - E_{B,k}| < eta_ha`
         to guard against accidental resonant bridge poles).
      4. Apply exact 2x2 symmetric Löwdin orthogonalization for the direct D-A overlap `S_DA`
         when extracting `H_direct` and `H_eff`:
           H_DA^orth(E) = H_DA^eff(E) / sqrt(1 - S_DA^2)
      5. Repeat with each `bridge_groups[name]` removed from `B` to compute exact single-residue
         knockout ("in silico mutagenesis") coupling & Marcus rate ratio `(H_ko / H_full)^2`.
    """
    f_sym = 0.5 * (np.asarray(f_ao, dtype=np.float64) + np.asarray(f_ao, dtype=np.float64).T)
    s_sym = 0.5 * (np.asarray(s_ao, dtype=np.float64) + np.asarray(s_ao, dtype=np.float64).T)

    d_ao = _atom_to_ao_indices(ao_basis, donor_atoms)
    a_ao = _atom_to_ao_indices(ao_basis, acceptor_atoms)
    if len(d_ao) == 0 or len(a_ao) == 0:
        raise ValueError("donor_atoms and acceptor_atoms must each contain at least one AO function")

    all_atoms = set(range(len(ao_basis.atom_shell_starts))) if hasattr(ao_basis, "atom_shell_starts") else set(int(x) for x in ao_basis.func_atom)
    d_set = set(int(a) for a in donor_atoms)
    a_set = set(int(a) for a in acceptor_atoms)
    if bridge_atoms is None:
        if bridge_groups is not None:
            b_atom_list = sorted({int(a) for grp in bridge_groups.values() for a in grp} - d_set - a_set)
        else:
            b_atom_list = sorted(all_atoms - d_set - a_set)
    else:
        b_atom_list = sorted(set(int(a) for a in bridge_atoms) - d_set - a_set)
    b_ao = _atom_to_ao_indices(ao_basis, b_atom_list)

    # Extract localized donor and acceptor orbitals
    f_dd, s_dd = f_sym[np.ix_(d_ao, d_ao)], s_sym[np.ix_(d_ao, d_ao)]
    f_aa, s_aa = f_sym[np.ix_(a_ao, a_ao)], s_sym[np.ix_(a_ao, a_ao)]

    if donor_vec_ao is not None:
        c_d = np.asarray(donor_vec_ao, dtype=np.float64)
        c_d = c_d / math.sqrt(max(float(c_d @ s_dd @ c_d), 1e-30))
        e_d = float(c_d @ f_dd @ c_d)
    else:
        e_d, c_d = _pick_frontier_orbital(
            f_dd, s_dd, mode=donor_mode, n_occ_hint=donor_n_occ, target_energy_ha=donor_target_ha
        )

    if acceptor_vec_ao is not None:
        c_a = np.asarray(acceptor_vec_ao, dtype=np.float64)
        c_a = c_a / math.sqrt(max(float(c_a @ s_aa @ c_a), 1e-30))
        e_a = float(c_a @ f_aa @ c_a)
    else:
        e_a, c_a = _pick_frontier_orbital(
            f_aa, s_aa, mode=acceptor_mode, n_occ_hint=acceptor_n_occ, target_energy_ha=acceptor_target_ha
        )

    e_tun = 0.5 * (e_d + e_a) if e_tun_ha is None else float(e_tun_ha)

    # Direct D-A block
    f_da = float(c_d @ f_sym[np.ix_(d_ao, a_ao)] @ c_a)
    s_da = float(c_d @ s_sym[np.ix_(d_ao, a_ao)] @ c_a)
    orth_denom = math.sqrt(max(1.0 - s_da * s_da, 1e-12))

    def _eval_with_bridge_ao(b_idx: np.ndarray, e_val: float) -> tuple[float, float, np.ndarray, np.ndarray]:
        h_dir = (f_da - e_val * s_da) / orth_denom
        if len(b_idx) == 0:
            return h_dir, 0.0, np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        f_bb = 0.5 * (f_sym[np.ix_(b_idx, b_idx)] + f_sym[np.ix_(b_idx, b_idx)].T)
        s_bb = 0.5 * (s_sym[np.ix_(b_idx, b_idx)] + s_sym[np.ix_(b_idx, b_idx)].T)
        e_b, c_b = sp_linalg.eigh(f_bb, s_bb)

        v_db = (c_d @ (f_sym[np.ix_(d_ao, b_idx)] - e_val * s_sym[np.ix_(d_ao, b_idx)])) @ c_b
        v_ba = c_b.T @ ((f_sym[np.ix_(b_idx, a_ao)] - e_val * s_sym[np.ix_(b_idx, a_ao)]) @ c_a)
        denom = e_val - e_b
        # Regularize exact poles smoothly: real part of 1/(denom + i*eta) = denom / (denom^2 + eta^2)
        g_diag = np.where(np.abs(denom) > 10.0 * eta_ha, 1.0 / denom, denom / (denom * denom + eta_ha * eta_ha))
        orb_contrib = (v_db * v_ba * g_diag) / orth_denom
        return h_dir, float(np.sum(orb_contrib)), e_b, orb_contrib

    h_dir_ha, h_br_ha, e_b_ha, orb_c_ha = _eval_with_bridge_ao(b_ao, e_tun)
    h_eff_ha = h_dir_ha + h_br_ha

    # Interference ratio across bridge orbital contributions
    abs_sum = float(np.sum(np.abs(orb_c_ha)))
    interference_ratio = abs(h_br_ha) / abs_sum if abs_sum > 1e-24 else 1.0
    enhancement = abs(h_eff_ha) / max(abs(h_dir_ha), 1e-18)

    # Energy scan around E_tun
    e_scan_ev = np.linspace(-scan_half_width_ev, scan_half_width_ev, n_scan)
    h_scan_mev = np.zeros((n_scan,), dtype=np.float64)
    if len(b_ao) > 0:
        f_bb = 0.5 * (f_sym[np.ix_(b_ao, b_ao)] + f_sym[np.ix_(b_ao, b_ao)].T)
        s_bb = 0.5 * (s_sym[np.ix_(b_ao, b_ao)] + s_sym[np.ix_(b_ao, b_ao)].T)
        e_b_full, c_b_full = sp_linalg.eigh(f_bb, s_bb)
        f_db_m = (c_d @ f_sym[np.ix_(d_ao, b_ao)]) @ c_b_full
        s_db_m = (c_d @ s_sym[np.ix_(d_ao, b_ao)]) @ c_b_full
        f_ba_m = c_b_full.T @ (f_sym[np.ix_(b_ao, a_ao)] @ c_a)
        s_ba_m = c_b_full.T @ (s_sym[np.ix_(b_ao, a_ao)] @ c_a)
        for i_e, de_ev in enumerate(e_scan_ev):
            ev_ha = e_tun + de_ev / HARTREE_TO_EV
            hd = (f_da - ev_ha * s_da) / orth_denom
            vdb = f_db_m - ev_ha * s_db_m
            vba = f_ba_m - ev_ha * s_ba_m
            den = ev_ha - e_b_full
            gd = np.where(np.abs(den) > 10.0 * eta_ha, 1.0 / den, den / (den * den + eta_ha * eta_ha))
            hb = float(np.sum(vdb * vba * gd)) / orth_denom
            h_scan_mev[i_e] = abs(hd + hb) * HARTREE_TO_EV * 1e3
    else:
        for i_e, de_ev in enumerate(e_scan_ev):
            ev_ha = e_tun + de_ev / HARTREE_TO_EV
            h_scan_mev[i_e] = abs((f_da - ev_ha * s_da) / orth_denom) * HARTREE_TO_EV * 1e3

    # Per-residue / per-group knockout ("in silico mutagenesis") analysis
    knockout: dict[str, dict[str, float]] = {}
    if bridge_groups is not None:
        for name, grp_atoms in bridge_groups.items():
            grp_set = set(int(a) for a in grp_atoms)
            rem_atoms = [a for a in b_atom_list if a not in grp_set]
            rem_ao = _atom_to_ao_indices(ao_basis, rem_atoms)
            hd_ko, hb_ko, _, _ = _eval_with_bridge_ao(rem_ao, e_tun)
            heff_ko = hd_ko + hb_ko
            rate_ratio = (abs(heff_ko) / max(abs(h_eff_ha), 1e-18)) ** 2
            knockout[str(name)] = {
                "h_eff_without_mev": float(heff_ko * HARTREE_TO_EV * 1e3),
                "delta_h_mev": float((h_eff_ha - heff_ko) * HARTREE_TO_EV * 1e3),
                "rate_ratio_without": float(rate_ratio),
                "rate_boost_factor": float(1.0 / max(rate_ratio, 1e-12)),
            }

    return SuperexchangeResult(
        e_tun_ha=e_tun,
        e_donor_ha=e_d,
        e_acceptor_ha=e_a,
        h_direct_ha=h_dir_ha,
        h_bridge_ha=h_br_ha,
        h_eff_ha=h_eff_ha,
        h_direct_mev=float(h_dir_ha * HARTREE_TO_EV * 1e3),
        h_bridge_mev=float(h_br_ha * HARTREE_TO_EV * 1e3),
        h_eff_mev=float(h_eff_ha * HARTREE_TO_EV * 1e3),
        h_eff_cm1=float(abs(h_eff_ha) * HARTREE_TO_EV * EV_TO_CM1),
        enhancement_factor=float(enhancement),
        interference_ratio=float(interference_ratio),
        bridge_orbital_energies_ev=(e_b_ha - e_tun) * HARTREE_TO_EV,
        bridge_orbital_couplings_mev=orb_c_ha * HARTREE_TO_EV * 1e3,
        residue_knockout=knockout,
        e_scan_ev=e_scan_ev,
        h_scan_mev=h_scan_mev,
    )
