"""General-Purpose Biomolecular QM/MM Environment, Link-Atom & Boundary Force Engine.

100% general-purpose quantum-mechanics / molecular-mechanics infrastructure with zero
hardcoded molecule or protein specifics and zero mandatory external dependencies:
  - Native PDB (`ATOM`/`HETATM`/`CONECT`) and AMBER `.prmtop` parsers.
  - Built-in AMBER `ff14SB` / `TIP3P` / biological-ion partial charges and Lennard-Jones 12-6
    parameters, with automatic united-atom H-charge absorption for X-ray structures lacking H
    and optional custom parameter overrides.
  - Generic QM/MM partitioning (`partition_qmmm_system`) with automatic boundary bond detection,
    H-link atom placement `R_L = (1 - g) R_Q + g R_M1`, and Lin-Truhlar Redistributed Charge
    and Dipole (`RCD`) boundary electrostatics (exact charge & dipole conservation!).
  - Exact chain-rule link-atom and RCD virtual-site force/gradient projection (`project_link_atom_forces`).
  - Vectorized QM-MM Lennard-Jones 12-6 energy & exact analytical gradients with automatic
    1-2 / 1-3 boundary exclusions (`compute_qmmm_lj_energy_and_forces`).
  - Gaussian-blurred near-field MM charge electrostatic correction `erf(omega r)/r - 1/r`
    (`compute_blurred_mm_correction`) to prevent electron spill-out onto close MM boundary charges.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.special import erf as sp_erf

from .basis import BasisSetData
from .constants import ANG_DEG, BOHR, CARTESIAN_POWERS, PI, SYMBOL_TO_Z, Z_TO_SYMBOL
from .forces import _extract_shell_pair_weights, build_energy_weighted_density, compute_all_forces
from .input_parser import LioConfig, SystemGeometry
from .integrals import (
    _comp_axial_scales,
    _expand_shell_pair_primitives,
    _scatter_shell_blocks_to_matrix,
    _shell_prims_by_l,
    hermite_e_1d_np,
    hermite_r_3d_np,
)
from .scf import SCFResult, run_scf

ANG_TO_BOHR: float = 1.0 / BOHR
KCAL_MOL_TO_HA: float = 1.0 / 627.5094740631

# Standard covalent radii (Angstrom) for bond inference & default link-atom lever ratios
COVALENT_RADII_ANG: dict[int, float] = {
    1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 11: 1.66, 12: 1.41,
    15: 1.07, 16: 1.05, 17: 1.02, 19: 2.03, 20: 1.76, 25: 1.39, 26: 1.32, 29: 1.32, 30: 1.22,
}

# Standard AMBER ff14SB / GAFF / TIP3P Lennard-Jones parameters: Z -> (sigma_ang, eps_kcal_mol)
DEFAULT_LJ_BY_Z: dict[int, tuple[float, float]] = {
    1:  (2.6495, 0.0157),
    6:  (3.3997, 0.0860),
    7:  (3.2500, 0.1700),
    8:  (3.0665, 0.2104),
    9:  (3.1181, 0.0610),
    11: (2.4393, 0.0874),
    12: (1.4123, 0.8947),
    15: (3.7418, 0.2000),
    16: (3.5636, 0.2500),
    17: (4.4010, 0.1000),
    19: (3.0380, 0.1937),
    20: (3.0524, 0.4598),
    25: (2.6380, 0.0130),
    26: (2.5940, 0.0130),
    29: (2.2000, 0.0130),
    30: (1.9600, 0.0125),
}

# Standard AMBER ff14SB amino-acid backbone & sidechain partial charges (elementary charge e)
_BB_CHARGES: dict[str, float] = {
    "N": -0.4157, "H": 0.2719, "HN": 0.2719, "CA": 0.0337, "HA": 0.0823, "C": 0.5973, "O": -0.5679, "OXT": -0.8055,
}

# Formal integer charges for standard biological residues/ions
RESIDUE_FORMAL_CHARGE: dict[str, float] = {
    "ASP": -1.0, "GLU": -1.0, "LYS": +1.0, "ARG": +1.0, "HIP": +1.0,
    "CYM": -1.0, "TYM": -1.0, "CL": -1.0, "NA": +1.0, "K": +1.0,
    "MG": +2.0, "CA": +2.0, "MN": +2.0, "FE": +2.0, "ZN": +2.0,
    "BCT": -1.0,  # bicarbonate
}

# AMBER ff14SB sidechain charges (representative atom-name charges; missing H absorbed onto heavy parents)
FF14SB_SIDECHAIN_CHARGES: dict[str, dict[str, float]] = {
    "ALA": {"CB": -0.1825, "HB1": 0.0603, "HB2": 0.0603, "HB3": 0.0603},
    "GLY": {"CA": -0.0252, "HA2": 0.0698, "HA3": 0.0698},
    "PRO": {"N": -0.2548, "CA": -0.0266, "CB": -0.0070, "CG": 0.0189, "CD": 0.0192},
    "VAL": {"CB": 0.2985, "CG1": -0.3192, "CG2": -0.3192},
    "LEU": {"CB": -0.1102, "CG": 0.3531, "CD1": -0.4121, "CD2": -0.4121},
    "ILE": {"CB": 0.1303, "CG1": -0.0430, "CG2": -0.3204, "CD1": -0.0660},
    "MET": {"CB": 0.0342, "CG": 0.0018, "SD": -0.2737, "CE": -0.0536},
    "SER": {"CB": 0.2117, "OG": -0.6546, "HG": 0.4275},
    "THR": {"CB": 0.3654, "OG1": -0.6761, "HG1": 0.4102, "CG2": -0.2438},
    "CYS": {"CB": -0.1231, "SG": -0.3119, "HG": 0.1933},
    "CYM": {"CB": -0.2413, "SG": -0.8844},
    "ASN": {"CB": -0.2041, "CG": 0.7130, "OD1": -0.5931, "ND2": -0.9191, "HD21": 0.4196, "HD22": 0.4196},
    "GLN": {"CB": -0.0036, "CG": -0.0645, "CD": 0.6951, "OE1": -0.6086, "NE2": -0.9407, "HE21": 0.4251, "HE22": 0.4251},
    "ASP": {"CA": 0.0381, "CB": -0.0303, "CG": 0.7994, "OD1": -0.8014, "OD2": -0.8014},
    "ASH": {"CB": -0.0316, "CG": 0.6462, "OD1": -0.5554, "OD2": -0.6376, "HD2": 0.4747},
    "GLU": {"CA": 0.0397, "CB": 0.0560, "CG": 0.0136, "CD": 0.8054, "OE1": -0.8188, "OE2": -0.8188},
    "GLH": {"CB": -0.0074, "CG": -0.0174, "CD": 0.6801, "OE1": -0.5838, "OE2": -0.6511, "HE2": 0.4641},
    "LYS": {"CA": -0.2400, "CB": -0.0094, "CG": 0.0187, "CD": -0.0479, "CE": -0.0143, "NZ": -0.3854, "HZ1": 0.3400, "HZ2": 0.3400, "HZ3": 0.3400},
    "ARG": {"CA": -0.2637, "CB": -0.0007, "CG": 0.0390, "CD": 0.0486, "NE": -0.5295, "HE": 0.3456, "CZ": 0.8076, "NH1": -0.8627, "NH2": -0.8627, "HH11": 0.4478, "HH12": 0.4478, "HH21": 0.4478, "HH22": 0.4478},
    "HIS": {"CB": -0.0462, "CG": -0.0266, "ND1": -0.3811, "HD1": 0.3649, "CE1": 0.2057, "NE2": -0.5727, "CD2": 0.1292},
    "HID": {"CB": -0.0462, "CG": -0.0266, "ND1": -0.3811, "HD1": 0.3649, "CE1": 0.2057, "NE2": -0.5727, "CD2": 0.1292},
    "HIE": {"CB": -0.0581, "CG": 0.1868, "ND1": -0.5432, "CE1": 0.1635, "NE2": -0.2795, "HE2": 0.3339, "CD2": -0.2207},
    "HIP": {"CB": -0.0414, "CG": -0.0012, "ND1": -0.1513, "HD1": 0.3866, "CE1": -0.0170, "NE2": -0.1718, "HE2": 0.3911, "CD2": -0.1141},
    "PHE": {"CB": -0.0343, "CG": 0.0118, "CD1": -0.1256, "CD2": -0.1256, "CE1": -0.1704, "CE2": -0.1704, "CZ": -0.1072},
    "TYR": {"CB": -0.0152, "CG": -0.0011, "CD1": -0.1906, "CD2": -0.1906, "CE1": -0.2341, "CE2": -0.2341, "CZ": 0.3226, "OH": -0.5579, "HH": 0.3992},
    "TYM": {"CB": -0.0152, "CG": -0.0500, "CD1": -0.2200, "CD2": -0.2200, "CE1": -0.2800, "CE2": -0.2800, "CZ": 0.4800, "OH": -0.8200},
    "TRP": {"CB": -0.0050, "CG": -0.1415, "CD1": -0.1638, "NE1": -0.3418, "HE1": 0.3412, "CE2": 0.1380, "CD2": 0.1243, "CE3": -0.2387, "CZ3": -0.1972, "CH2": -0.1134, "CZ2": -0.2601},
    "HOH": {"O": -0.8340, "OW": -0.8340, "H1": 0.4170, "H2": 0.4170, "HW1": 0.4170, "HW2": 0.4170},
    "WAT": {"O": -0.8340, "OW": -0.8340, "H1": 0.4170, "H2": 0.4170, "HW1": 0.4170, "HW2": 0.4170},
    "BCT": {"C": 0.80, "O1": -0.75, "O2": -0.75, "O3": -0.30},
}

# Electronegativity-based united-atom partial charges for unparameterized heterogens (cofactors/lipids)
_GENERIC_HET_CHARGE_BY_Z: dict[int, float] = {
    1: 0.12, 6: 0.04, 7: -0.35, 8: -0.45, 12: 1.20, 15: 0.90, 16: -0.20, 17: -1.0,
    19: 1.0, 11: 1.0, 20: 2.0, 25: 2.0, 26: 2.0, 30: 2.0,
}


@dataclass
class BiomolSystem:
    """Structured biomolecular system parsed from PDB or AMBER `.prmtop`."""

    coords_bohr: np.ndarray        # (N, 3) float64
    iz: np.ndarray                 # (N,) int32 atomic numbers
    charges: np.ndarray            # (N,) float64 MM partial charges (elementary charge e)
    sigma_bohr: np.ndarray         # (N,) float64 LJ sigma (Bohr)
    eps_ha: np.ndarray             # (N,) float64 LJ epsilon (Hartree)
    atom_names: list[str]
    res_names: list[str]
    res_ids: np.ndarray            # (N,) int32
    chains: list[str]
    bonds: list[tuple[int, int]]   # 0-based undirected covalent bond list (i < j)
    is_hetatm: np.ndarray          # (N,) bool

    @property
    def n_atoms(self) -> int:
        return len(self.iz)

    def adjacency(self) -> list[list[int]]:
        adj: list[list[int]] = [[] for _ in range(self.n_atoms)]
        for i, j in self.bonds:
            adj[i].append(j)
            adj[j].append(i)
        return adj


@dataclass
class LinkAtomSpec:
    """One covalent QM-MM boundary bond capped by an H-link atom `R_L = (1 - g) R_Q + g R_M1`."""

    qm_local_idx: int       # 0-based index inside real QM atoms
    mm_local_idx: int       # 0-based index inside active MM atoms
    qm_orig_idx: int        # 0-based index inside full BiomolSystem
    mm_orig_idx: int        # 0-based index inside full BiomolSystem
    link_qm_idx: int        # 0-based index of appended H-link atom inside rqm_full
    g_factor: float         # Lever ratio g = d(Q-H) / d(Q-M1)


@dataclass
class RCDSiteSpec:
    """Lin-Truhlar Redistributed Charge & Dipole virtual midpoint `R_mid = 0.5 * (R_M1 + R_M2)`."""

    mm1_local_idx: int      # 0-based index of boundary M1 atom inside active MM atoms
    mm2_local_idx: int      # 0-based index of bonded M2 neighbor inside active MM atoms
    virt_mm_idx: int        # 0-based index inside rmm_eff / q_mm_eff (>= N_mm)
    charge_virt: float      # +2 * q_M1 / N_2


@dataclass
class QMMMPartition:
    """Complete partitioned QM/MM geometry, link atoms, RCD charges, and LJ exclusion metadata."""

    qm_orig_indices: np.ndarray     # (N_qm,) int32
    mm_orig_indices: np.ndarray     # (N_mm,) int32
    iz_qm_real: np.ndarray          # (N_qm,) int32
    iz_qm_full: np.ndarray          # (N_qm + N_link,) int32 (real QM + H link atoms)
    rqm_real: np.ndarray            # (N_qm, 3) float64 Bohr
    rqm_full: np.ndarray            # (N_qm + N_link, 3) float64 Bohr
    rmm_real: np.ndarray            # (N_mm, 3) float64 Bohr
    rmm_eff: np.ndarray             # (N_mm + N_virt, 3) float64 Bohr
    q_mm_raw: np.ndarray            # (N_mm,) float64 original MM charges before RCD
    q_mm_eff: np.ndarray            # (N_mm + N_virt,) float64 effective MM charges after RCD
    sigma_qm_bohr: np.ndarray       # (N_qm,) float64
    eps_qm_ha: np.ndarray           # (N_qm,) float64
    sigma_mm_bohr: np.ndarray       # (N_mm,) float64
    eps_mm_ha: np.ndarray           # (N_mm,) float64
    link_atoms: list[LinkAtomSpec] = field(default_factory=list)
    rcd_sites: list[RCDSiteSpec] = field(default_factory=list)
    lj_exclude_pairs: set[tuple[int, int]] = field(default_factory=set)
    scheme: str = "RCD"

    @property
    def n_qm_real(self) -> int:
        return len(self.qm_orig_indices)

    @property
    def n_link(self) -> int:
        return len(self.link_atoms)

    @property
    def n_qm_full(self) -> int:
        return len(self.iz_qm_full)

    @property
    def n_mm_real(self) -> int:
        return len(self.mm_orig_indices)


def _infer_element_z(elem_col: str, atom_name: str, res_name: str) -> int:
    """Infer atomic number Z robustly from PDB element column (cols 77-78) or atom name."""
    e = elem_col.strip().upper()
    # Strip trailing charge digits/+/-
    e_clean = "".join(ch for ch in e if ch.isalpha())
    if e_clean in SYMBOL_TO_Z:
        return SYMBOL_TO_Z[e_clean]

    an = atom_name.strip().upper()
    rn = res_name.strip().upper()
    if rn in ("MG", "CA", "MN", "FE", "ZN", "CL", "NA", "K") and rn in SYMBOL_TO_Z:
        return SYMBOL_TO_Z[rn]
    # Standard two-letter elements appearing as atom names
    letters = "".join(ch for ch in an if ch.isalpha())
    if len(letters) >= 2 and letters[:2] in ("MG", "MN", "FE", "CA", "CL", "NA", "ZN", "CU"):
        if rn not in FF14SB_SIDECHAIN_CHARGES:
            return SYMBOL_TO_Z[letters[:2]]
    if letters and letters[0] in SYMBOL_TO_Z:
        return SYMBOL_TO_Z[letters[0]]
    return 6


def _infer_covalent_bonds(
    coords_bohr: np.ndarray,
    iz: np.ndarray,
    existing_bonds: set[tuple[int, int]] | None = None,
    *,
    tol_scale: float = 1.22,
    max_bond_ang: float = 2.35,
) -> list[tuple[int, int]]:
    """Infer covalent bonds via spatial grid hashing and covalent-radius thresholds (O(N) scaling!)."""
    bonds: set[tuple[int, int]] = set(existing_bonds) if existing_bonds else set()
    n = len(iz)
    if n <= 1:
        return sorted(bonds)

    coords_ang = coords_bohr * BOHR
    rcov = np.array([COVALENT_RADII_ANG.get(int(z), 1.0) for z in iz], dtype=np.float64)
    cell = max(max_bond_ang, 2.5)
    grid: dict[tuple[int, int, int], list[int]] = {}
    keys = np.floor(coords_ang / cell).astype(np.int64)
    for i in range(n):
        k = (int(keys[i, 0]), int(keys[i, 1]), int(keys[i, 2]))
        grid.setdefault(k, []).append(i)

    neighbor_offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    for k, idxs in grid.items():
        kx, ky, kz = k
        cand: list[int] = []
        for dx, dy, dz in neighbor_offsets:
            lst = grid.get((kx + dx, ky + dy, kz + dz))
            if lst:
                cand.extend(lst)
        if not cand:
            continue
        cand_arr = np.asarray(cand, dtype=np.int32)
        for i in idxs:
            # Only consider j > i to avoid duplicate checks
            js = cand_arr[cand_arr > i]
            if len(js) == 0:
                continue
            # Do not infer covalent bonds from free alkali/halide ions
            zi = int(iz[i])
            if zi in (11, 17, 19):
                continue
            d = np.linalg.norm(coords_ang[js] - coords_ang[i][None, :], axis=-1)
            r_cut = np.minimum(tol_scale * (rcov[i] + rcov[js]), max_bond_ang)
            hit = np.where((d > 0.4) & (d <= r_cut))[0]
            for h_idx in hit:
                j = int(js[h_idx])
                if int(iz[j]) in (11, 17, 19):
                    continue
                bonds.add((i, j))
    return sorted(bonds)


def _assign_default_mm_params(
    iz: np.ndarray,
    atom_names: list[str],
    res_names: list[str],
    res_ids: np.ndarray,
    chains: list[str],
    is_hetatm: np.ndarray,
    *,
    default_his: str = "HIE",
    united_atom_missing_h: bool = True,
    charge_overrides: dict[int, float] | None = None,
    lj_overrides: dict[int, tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign AMBER ff14SB / TIP3P / ion charges and LJ (sigma_bohr, eps_ha) to any PDB structure."""
    n = len(iz)
    charges = np.zeros(n, dtype=np.float64)
    sigma_bohr = np.zeros(n, dtype=np.float64)
    eps_ha = np.zeros(n, dtype=np.float64)

    for i in range(n):
        zi = int(iz[i])
        sig_a, eps_k = DEFAULT_LJ_BY_Z.get(zi, (3.20, 0.10))
        if lj_overrides is not None and i in lj_overrides:
            sig_a, eps_k = lj_overrides[i]
        sigma_bohr[i] = sig_a * ANG_TO_BOHR
        eps_ha[i] = eps_k * KCAL_MOL_TO_HA

    # Group atoms by residue `(chain, res_id, res_name)` so residue net charge stays exact!
    res_groups: dict[tuple[str, int, str], list[int]] = {}
    for i in range(n):
        key = (chains[i], int(res_ids[i]), res_names[i])
        res_groups.setdefault(key, []).append(i)

    for (_, _, rname), idxs in res_groups.items():
        rn = rname.upper()
        if rn == "HIS":
            rn = default_his.upper()
        has_explicit_h = any(int(iz[i]) == 1 for i in idxs)

        if rn in ("HOH", "WAT"):
            if has_explicit_h:
                for i in idxs:
                    charges[i] = -0.8340 if int(iz[i]) == 8 else 0.4170
            else:
                # Crystal water without explicit H atoms: neutral oxygen (avoid spurious -0.834 monopole!)
                for i in idxs:
                    charges[i] = 0.0
            continue

        if len(idxs) == 1 and rn in RESIDUE_FORMAL_CHARGE:
            charges[idxs[0]] = RESIDUE_FORMAL_CHARGE[rn]
            continue

        if rn in FF14SB_SIDECHAIN_CHARGES:
            sc_map = FF14SB_SIDECHAIN_CHARGES[rn]
            for i in idxs:
                an = atom_names[i].upper()
                if an in sc_map:
                    charges[i] = sc_map[an]
                elif an in _BB_CHARGES:
                    charges[i] = _BB_CHARGES[an]
                elif int(iz[i]) == 1:
                    charges[i] = 0.08
                else:
                    charges[i] = 0.0
            # Enforce exact integer residue formal charge (absorbs missing H charges cleanly on X-ray PDBs)
            if united_atom_missing_h or (not has_explicit_h):
                q_target = RESIDUE_FORMAL_CHARGE.get(rn, 0.0)
                q_cur = float(np.sum(charges[idxs]))
                dq = q_target - q_cur
                if abs(dq) > 1e-6:
                    # Distribute missing-H charge across polar/carbon heavy atoms of the residue
                    heavy = [i for i in idxs if int(iz[i]) > 1]
                    if heavy:
                        for i in heavy:
                            charges[i] += dq / float(len(heavy))
        else:
            # Generic cofactor / ligand / heterogen: electronegativity-balanced formal charge
            q_target = RESIDUE_FORMAL_CHARGE.get(rn, 0.0)
            for i in idxs:
                charges[i] = _GENERIC_HET_CHARGE_BY_Z.get(int(iz[i]), 0.0)
            if len(idxs) > 1:
                dq = q_target - float(np.sum(charges[idxs]))
                for i in idxs:
                    charges[i] += dq / float(len(idxs))

    if charge_overrides is not None:
        for i, q_val in charge_overrides.items():
            charges[int(i)] = float(q_val)

    return charges, sigma_bohr, eps_ha


def read_pdb_structure(
    path: str | Path,
    *,
    chains_filter: set[str] | None = None,
    default_his: str = "HIE",
    infer_bonds: bool = True,
    united_atom_missing_h: bool = True,
    charge_overrides: dict[int, float] | None = None,
    lj_overrides: dict[int, tuple[float, float]] | None = None,
) -> BiomolSystem:
    """Parse any standard PDB file into a parameterized `BiomolSystem` (zero external dependencies)."""
    p = Path(path)
    coords_list: list[list[float]] = []
    iz_list: list[int] = []
    atom_names: list[str] = []
    res_names: list[str] = []
    res_ids: list[int] = []
    chains: list[str] = []
    het_list: list[bool] = []
    serial_to_idx: dict[int, int] = {}
    conect_pairs: set[tuple[int, int]] = set()

    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        rec = line[:6].strip()
        if rec in ("ATOM", "HETATM"):
            alt = line[16:17].strip()
            if alt not in ("", "A", "1"):
                continue
            ch = line[21:22].strip() or "A"
            if chains_filter is not None and ch not in chains_filter:
                continue
            serial = int(line[6:11].strip())
            aname = line[12:16].strip()
            rname = line[17:20].strip()
            resid = int(line[22:26].strip())
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            elem = line[76:78] if len(line) >= 78 else ""
            idx = len(iz_list)
            serial_to_idx[serial] = idx
            coords_list.append([x * ANG_TO_BOHR, y * ANG_TO_BOHR, z * ANG_TO_BOHR])
            iz_list.append(_infer_element_z(elem, aname, rname))
            atom_names.append(aname)
            res_names.append(rname)
            res_ids.append(resid)
            chains.append(ch)
            het_list.append(rec == "HETATM")
        elif rec == "CONECT":
            toks = [line[6:11], line[11:16], line[16:21], line[21:26], line[26:31]]
            nums = [int(t.strip()) for t in toks if t.strip().isdigit()]
            if len(nums) >= 2 and nums[0] in serial_to_idx:
                i0 = serial_to_idx[nums[0]]
                for s_other in nums[1:]:
                    if s_other in serial_to_idx:
                        j0 = serial_to_idx[s_other]
                        if i0 != j0:
                            conect_pairs.add((min(i0, j0), max(i0, j0)))

    coords_bohr = np.asarray(coords_list, dtype=np.float64).reshape(-1, 3)
    iz = np.asarray(iz_list, dtype=np.int32)
    res_ids_arr = np.asarray(res_ids, dtype=np.int32)
    is_het = np.asarray(het_list, dtype=bool)

    charges, sigma_bohr, eps_ha = _assign_default_mm_params(
        iz, atom_names, res_names, res_ids_arr, chains, is_het,
        default_his=default_his,
        united_atom_missing_h=united_atom_missing_h,
        charge_overrides=charge_overrides,
        lj_overrides=lj_overrides,
    )
    bonds = (
        _infer_covalent_bonds(coords_bohr, iz, conect_pairs)
        if infer_bonds
        else sorted(conect_pairs)
    )
    return BiomolSystem(
        coords_bohr=coords_bohr,
        iz=iz,
        charges=charges,
        sigma_bohr=sigma_bohr,
        eps_ha=eps_ha,
        atom_names=atom_names,
        res_names=res_names,
        res_ids=res_ids_arr,
        chains=chains,
        bonds=bonds,
        is_hetatm=is_het,
    )


def read_amber_prmtop(
    prmtop_path: str | Path,
    coords_bohr: np.ndarray,
) -> BiomolSystem:
    """Parse an AMBER `.prmtop` topology file directly (zero external dependencies)."""
    text = Path(prmtop_path).read_text(encoding="utf-8", errors="replace").splitlines()
    sections: dict[str, list[str]] = {}
    cur_flag: str | None = None
    for line in text:
        if line.startswith("%FLAG"):
            cur_flag = line.split()[1].strip()
            sections[cur_flag] = []
        elif line.startswith("%FORMAT") or line.startswith("%VERSION") or line.startswith("%COMMENT"):
            continue
        elif cur_flag is not None:
            sections[cur_flag].append(line)

    def _parse_floats(flag: str) -> np.ndarray:
        vals = " ".join(sections.get(flag, [])).split()
        return np.array([float(v) for v in vals], dtype=np.float64)

    def _parse_ints(flag: str) -> np.ndarray:
        vals = " ".join(sections.get(flag, [])).split()
        return np.array([int(v) for v in vals], dtype=np.int32)

    def _parse_names4(flag: str) -> list[str]:
        out: list[str] = []
        for ln in sections.get(flag, []):
            for k in range(0, len(ln), 4):
                tok = ln[k : k + 4].strip()
                if tok:
                    out.append(tok)
        return out

    ptrs = _parse_ints("POINTERS")
    n_atom = int(ptrs[0])
    n_types = int(ptrs[1])
    coords = np.asarray(coords_bohr, dtype=np.float64)
    assert coords.shape == (n_atom, 3), f"Expected coords shape ({n_atom}, 3), got {coords.shape}"

    atom_names = _parse_names4("ATOM_NAME")[:n_atom]
    charges = _parse_floats("CHARGE")[:n_atom] / 18.2223  # AMBER internal charge -> e
    if "ATOMIC_NUMBER" in sections:
        iz = _parse_ints("ATOMIC_NUMBER")[:n_atom]
    else:
        masses = _parse_floats("MASS")[:n_atom]
        iz = np.array([1 if m < 2.5 else (6 if m < 13.0 else (7 if m < 15.0 else (8 if m < 18.0 else 16))) for m in masses], dtype=np.int32)

    # Extract per-atom LJ sigma & epsilon from AMBER A/B diagonal coefficients
    at_type_idx = _parse_ints("ATOM_TYPE_INDEX")[:n_atom] - 1
    nb_parm_idx = _parse_ints("NONBONDED_PARM_INDEX")
    acoef = _parse_floats("LENNARD_JONES_ACOEF")
    bcoef = _parse_floats("LENNARD_JONES_BCOEF")
    sigma_bohr = np.zeros(n_atom, dtype=np.float64)
    eps_ha = np.zeros(n_atom, dtype=np.float64)
    for i in range(n_atom):
        t = int(at_type_idx[i])
        ico = int(nb_parm_idx[t * n_types + t]) - 1
        if ico >= 0 and ico < len(acoef) and acoef[ico] > 0.0 and bcoef[ico] > 0.0:
            sig_a = (acoef[ico] / bcoef[ico]) ** (1.0 / 6.0)
            eps_k = (bcoef[ico] * bcoef[ico]) / (4.0 * acoef[ico])
            sigma_bohr[i] = sig_a * ANG_TO_BOHR
            eps_ha[i] = eps_k * KCAL_MOL_TO_HA
        else:
            sig_a, eps_k = DEFAULT_LJ_BY_Z.get(int(iz[i]), (3.20, 0.10))
            sigma_bohr[i] = sig_a * ANG_TO_BOHR
            eps_ha[i] = eps_k * KCAL_MOL_TO_HA

    # Residues
    res_labels = _parse_names4("RESIDUE_LABEL")
    res_ptrs = _parse_ints("RESIDUE_POINTER") - 1
    res_names = ["UNK"] * n_atom
    res_ids = np.ones(n_atom, dtype=np.int32)
    for r_i, start in enumerate(res_ptrs):
        end = int(res_ptrs[r_i + 1]) if (r_i + 1 < len(res_ptrs)) else n_atom
        lbl = res_labels[r_i] if r_i < len(res_labels) else "UNK"
        for a in range(int(start), end):
            res_names[a] = lbl
            res_ids[a] = r_i + 1

    # Exact covalent bonds from AMBER bond pointers (indices stored as 3*atom_idx)
    bonds_set: set[tuple[int, int]] = set()
    for bflag in ("BONDS_INC_HYDROGEN", "BONDS_WITHOUT_HYDROGEN"):
        arr = _parse_ints(bflag)
        for k in range(0, len(arr) - 2, 3):
            a = int(arr[k]) // 3
            b = int(arr[k + 1]) // 3
            if a != b:
                bonds_set.add((min(a, b), max(a, b)))

    return BiomolSystem(
        coords_bohr=coords,
        iz=iz,
        charges=charges,
        sigma_bohr=sigma_bohr,
        eps_ha=eps_ha,
        atom_names=atom_names,
        res_names=res_names,
        res_ids=res_ids,
        chains=["A"] * n_atom,
        bonds=sorted(bonds_set),
        is_hetatm=np.zeros(n_atom, dtype=bool),
    )


def _default_link_g(z_q: int, z_m1: int) -> float:
    """Default covalent lever ratio `g = d(Q-H) / d(Q-M1)` (0.723 for C-C)."""
    if z_q == 6 and z_m1 == 6:
        return 0.723
    if z_q == 6 and z_m1 == 7:
        return 0.709
    if z_q == 6 and z_m1 == 8:
        return 0.680
    r_q = COVALENT_RADII_ANG.get(z_q, 0.76)
    r_m1 = COVALENT_RADII_ANG.get(z_m1, 0.76)
    r_h = COVALENT_RADII_ANG[1]
    return float(np.clip((r_q + r_h) / max(r_q + r_m1, 0.8), 0.55, 0.85))


def partition_qmmm_system(
    system: BiomolSystem,
    qm_indices: Sequence[int],
    *,
    mm_cutoff_ang: float | None = None,
    scheme: str = "RCD",
    link_g_override: dict[tuple[int, int], float] | None = None,
    exclude_zero_charge_mm_from_elec: bool = False,
) -> QMMMPartition:
    """Partition ANY `BiomolSystem` into QM + automatic H-link atoms + MM with Lin-Truhlar RCD boundary."""
    qm_orig = np.array(sorted(set(int(i) for i in qm_indices)), dtype=np.int32)
    qm_set = set(qm_orig.tolist())
    qm_orig_to_local = {int(orig): loc for loc, orig in enumerate(qm_orig)}

    adj = system.adjacency()

    # Determine active MM indices (all non-QM atoms, or within mm_cutoff_ang of any QM atom + all M1/M2 boundary atoms)
    boundary_bonds: list[tuple[int, int]] = []  # (q_orig, m1_orig)
    must_keep_mm: set[int] = set()
    for q_orig in qm_orig:
        for nb in adj[int(q_orig)]:
            if nb not in qm_set:
                boundary_bonds.append((int(q_orig), int(nb)))
                must_keep_mm.add(int(nb))
                for m2 in adj[int(nb)]:
                    if m2 not in qm_set:
                        must_keep_mm.add(int(m2))

    all_mm = [i for i in range(system.n_atoms) if i not in qm_set]
    if mm_cutoff_ang is not None and len(all_mm) > 0:
        r_qm_ang = system.coords_bohr[qm_orig] * BOHR
        mm_arr = np.asarray(all_mm, dtype=np.int32)
        r_mm_ang = system.coords_bohr[mm_arr] * BOHR
        keep_mm: list[int] = []
        cut2 = float(mm_cutoff_ang) ** 2
        for k0 in range(0, len(mm_arr), 4096):
            k1 = min(k0 + 4096, len(mm_arr))
            diff = r_mm_ang[k0:k1, None, :] - r_qm_ang[None, :, :]
            min_d2 = np.min(np.sum(diff * diff, axis=-1), axis=1)
            for loc_k, orig_idx in enumerate(mm_arr[k0:k1]):
                oi = int(orig_idx)
                if min_d2[loc_k] <= cut2 or oi in must_keep_mm:
                    keep_mm.append(oi)
        mm_orig = np.asarray(sorted(keep_mm), dtype=np.int32)
    else:
        mm_orig = np.asarray(all_mm, dtype=np.int32)

    mm_orig_to_local = {int(orig): loc for loc, orig in enumerate(mm_orig)}
    n_qm = len(qm_orig)
    n_mm = len(mm_orig)

    rqm_real = system.coords_bohr[qm_orig].copy()
    rmm_real = system.coords_bohr[mm_orig].copy()
    iz_qm_real = system.iz[qm_orig].copy()
    q_mm_raw = system.charges[mm_orig].copy()
    q_mm_mod = q_mm_raw.copy()

    # Build H-link atoms & RCD charge/dipole redistribution
    link_atoms: list[LinkAtomSpec] = []
    link_coords: list[np.ndarray] = []
    rcd_sites: list[RCDSiteSpec] = []
    virt_coords: list[np.ndarray] = []
    virt_charges: list[float] = []
    lj_excl: set[tuple[int, int]] = set()

    scheme_up = scheme.upper()
    processed_m1: set[int] = set()
    for q_orig, m1_orig in boundary_bonds:
        q_loc = qm_orig_to_local[q_orig]
        m1_loc = mm_orig_to_local[m1_orig]
        g = (
            link_g_override[(q_orig, m1_orig)]
            if (link_g_override is not None and (q_orig, m1_orig) in link_g_override)
            else _default_link_g(int(system.iz[q_orig]), int(system.iz[m1_orig]))
        )
        link_idx = n_qm + len(link_atoms)
        r_link = (1.0 - g) * rqm_real[q_loc] + g * rmm_real[m1_loc]
        link_coords.append(r_link)
        link_atoms.append(
            LinkAtomSpec(
                qm_local_idx=q_loc,
                mm_local_idx=m1_loc,
                qm_orig_idx=q_orig,
                mm_orig_idx=m1_orig,
                link_qm_idx=link_idx,
                g_factor=g,
            )
        )

        # Exclude 1-2 (Q-M1) and 1-3 (Q-M2, Q2-M1) boundary pairs from nonbonded LJ 12-6
        lj_excl.add((q_loc, m1_loc))
        for q_nb in adj[q_orig]:
            if q_nb in qm_orig_to_local:
                lj_excl.add((qm_orig_to_local[q_nb], m1_loc))
        m2_origs = [nb for nb in adj[m1_orig] if nb not in qm_set and nb in mm_orig_to_local]
        for m2_o in m2_origs:
            lj_excl.add((q_loc, mm_orig_to_local[m2_o]))

        # Boundary charge redistribution (once per unique M1 atom)
        if m1_orig not in processed_m1 and scheme_up != "NONE":
            processed_m1.add(m1_orig)
            q_m1 = float(q_mm_mod[m1_loc])
            q_mm_mod[m1_loc] = 0.0
            if abs(q_m1) > 1e-15 and len(m2_origs) > 0:
                n2 = float(len(m2_origs))
                if scheme_up == "RCD":
                    # Lin-Truhlar RCD: exact charge AND exact dipole conservation!
                    for m2_o in m2_origs:
                        m2_loc = mm_orig_to_local[m2_o]
                        q_mm_mod[m2_loc] -= q_m1 / n2
                        q_mid = 2.0 * q_m1 / n2
                        r_mid = 0.5 * (rmm_real[m1_loc] + rmm_real[m2_loc])
                        virt_idx = n_mm + len(virt_coords)
                        virt_coords.append(r_mid)
                        virt_charges.append(q_mid)
                        rcd_sites.append(
                            RCDSiteSpec(
                                mm1_local_idx=m1_loc,
                                mm2_local_idx=m2_loc,
                                virt_mm_idx=virt_idx,
                                charge_virt=q_mid,
                            )
                        )
                elif scheme_up == "Z1":
                    for m2_o in m2_origs:
                        q_mm_mod[mm_orig_to_local[m2_o]] += q_m1 / n2

    if link_coords:
        rqm_full = np.vstack([rqm_real, np.asarray(link_coords, dtype=np.float64)])
        iz_qm_full = np.concatenate([iz_qm_real, np.ones(len(link_coords), dtype=np.int32)])
    else:
        rqm_full = rqm_real.copy()
        iz_qm_full = iz_qm_real.copy()

    if virt_coords:
        rmm_eff = np.vstack([rmm_real, np.asarray(virt_coords, dtype=np.float64)])
        q_mm_eff = np.concatenate([q_mm_mod, np.asarray(virt_charges, dtype=np.float64)])
    else:
        rmm_eff = rmm_real.copy()
        q_mm_eff = q_mm_mod.copy()

    return QMMMPartition(
        qm_orig_indices=qm_orig,
        mm_orig_indices=mm_orig,
        iz_qm_real=iz_qm_real,
        iz_qm_full=iz_qm_full,
        rqm_real=rqm_real,
        rqm_full=rqm_full,
        rmm_real=rmm_real,
        rmm_eff=rmm_eff,
        q_mm_raw=q_mm_raw,
        q_mm_eff=q_mm_eff,
        sigma_qm_bohr=system.sigma_bohr[qm_orig].copy(),
        eps_qm_ha=system.eps_ha[qm_orig].copy(),
        sigma_mm_bohr=system.sigma_bohr[mm_orig].copy(),
        eps_mm_ha=system.eps_ha[mm_orig].copy(),
        link_atoms=link_atoms,
        rcd_sites=rcd_sites,
        lj_exclude_pairs=lj_excl,
        scheme=scheme_up,
    )


def update_partition_geometry(
    part: QMMMPartition,
    r_qm_real: np.ndarray,
    r_mm_real: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute `(rqm_full, rmm_eff)` with exact link-atom & RCD virtual-site positions."""
    rq = np.asarray(r_qm_real, dtype=np.float64)
    rm = part.rmm_real if r_mm_real is None else np.asarray(r_mm_real, dtype=np.float64)

    if part.link_atoms:
        r_links = np.array(
            [(1.0 - lk.g_factor) * rq[lk.qm_local_idx] + lk.g_factor * rm[lk.mm_local_idx] for lk in part.link_atoms],
            dtype=np.float64,
        )
        rqm_full = np.vstack([rq, r_links])
    else:
        rqm_full = rq.copy()

    if part.rcd_sites:
        r_virts = np.array(
            [0.5 * (rm[rcd.mm1_local_idx] + rm[rcd.mm2_local_idx]) for rcd in part.rcd_sites],
            dtype=np.float64,
        )
        rmm_eff = np.vstack([rm, r_virts])
    else:
        rmm_eff = rm.copy()
    return rqm_full, rmm_eff


def project_link_atom_forces(
    part: QMMMPartition,
    grad_qm_full: np.ndarray,
    grad_mm_eff: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact chain-rule projection of link-atom & RCD virtual-site gradients/forces onto real `(QM, MM)` atoms."""
    n_qm = part.n_qm_real
    n_mm = part.n_mm_real
    g_qm = np.array(grad_qm_full[:n_qm], dtype=np.float64, copy=True)
    if grad_mm_eff is not None and len(grad_mm_eff) >= n_mm:
        g_mm = np.array(grad_mm_eff[:n_mm], dtype=np.float64, copy=True)
    else:
        g_mm = np.zeros((n_mm, 3), dtype=np.float64)

    for lk in part.link_atoms:
        g_l = grad_qm_full[lk.link_qm_idx]
        g_qm[lk.qm_local_idx] += (1.0 - lk.g_factor) * g_l
        g_mm[lk.mm_local_idx] += lk.g_factor * g_l

    if grad_mm_eff is not None:
        for rcd in part.rcd_sites:
            g_v = grad_mm_eff[rcd.virt_mm_idx]
            g_mm[rcd.mm1_local_idx] += 0.5 * g_v
            g_mm[rcd.mm2_local_idx] += 0.5 * g_v

    return g_qm, g_mm


def compute_qmmm_lj_energy_and_forces(
    r_qm: np.ndarray,
    r_mm: np.ndarray,
    sigma_qm_bohr: np.ndarray,
    eps_qm_ha: np.ndarray,
    sigma_mm_bohr: np.ndarray,
    eps_mm_ha: np.ndarray,
    *,
    exclude_pairs: set[tuple[int, int]] | None = None,
    need_grad: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Vectorized QM-MM Lennard-Jones 12-6 energy (Ha) and analytical gradients `+dE/dR (Ha/Bohr)`."""
    rq = np.asarray(r_qm, dtype=np.float64)
    rm = np.asarray(r_mm, dtype=np.float64)
    n_qm = len(rq)
    n_mm = len(rm)
    grad_qm = np.zeros((n_qm, 3), dtype=np.float64)
    grad_mm = np.zeros((n_mm, 3), dtype=np.float64)
    if n_qm == 0 or n_mm == 0:
        return 0.0, grad_qm, grad_mm

    excl_by_mm: dict[int, list[int]] = {}
    if exclude_pairs:
        for qi, mi in exclude_pairs:
            if 0 <= qi < n_qm and 0 <= mi < n_mm:
                excl_by_mm.setdefault(mi, []).append(qi)

    e_lj = 0.0
    blk = 2048
    for m0 in range(0, n_mm, blk):
        m1 = min(m0 + blk, n_mm)
        diff = rq[:, None, :] - rm[None, m0:m1, :]         # (N_qm, B_mm, 3)
        r2 = np.sum(diff * diff, axis=-1)                  # (N_qm, B_mm)
        sig = 0.5 * (sigma_qm_bohr[:, None] + sigma_mm_bohr[None, m0:m1])
        eps = np.sqrt(np.maximum(eps_qm_ha[:, None] * eps_mm_ha[None, m0:m1], 0.0))

        # Apply exclusions cleanly
        mask = (eps > 0.0) & (r2 > 1e-12)
        if excl_by_mm:
            for m_abs in range(m0, m1):
                q_list = excl_by_mm.get(m_abs)
                if q_list:
                    mask[q_list, m_abs - m0] = False

        safe_r2 = np.where(mask, r2, 1.0)
        sr2 = (sig * sig) / safe_r2
        sr6 = sr2 * sr2 * sr2
        sr12 = sr6 * sr6
        e_pair = np.where(mask, 4.0 * eps * (sr12 - sr6), 0.0)
        e_lj += float(np.sum(e_pair))

        if need_grad:
            # dE/dr_ij * (diff / r_ij) = -24 * eps * (2*sr12 - sr6) / r^2 * diff
            fac = np.where(mask, (-24.0 * eps * (2.0 * sr12 - sr6)) / safe_r2, 0.0)
            g_pair = fac[:, :, None] * diff
            grad_qm += np.sum(g_pair, axis=1)
            grad_mm[m0:m1] -= np.sum(g_pair, axis=0)

    return e_lj, grad_qm, grad_mm


def compute_blurred_mm_correction(
    ao_basis: BasisSetData,
    iz_qm: np.ndarray,
    rqm: np.ndarray,
    rmm: np.ndarray,
    pc_mm: np.ndarray,
    *,
    omega_blur: float = 0.40,
    r_blur_bohr: float = 10.0,
    rmax: float = 16.0,
    normalize: bool = True,
    rho_tot: np.ndarray | None = None,
    need_grad: bool = False,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Gaussian-blurred near-field MM electrostatic correction `q_k * (erf(omega r) - 1) / r`.

    Prevents electron spill-out onto nearby MM charges (`r < r_blur_bohr`) while keeping
    far-field point-charge evaluation at 100% full speed.
    Returns `(de_nuc_ha, dv_ao_mat, dgrad_qm, dgrad_mm)` where:
      - `de_nuc_ha` is the nuclear-MM blurring energy correction
      - `dv_ao_mat` is the AO Fock correction matrix `(M, M)` (add as `v_bias_ao` in SCF!)
      - `dgrad_qm`, `dgrad_mm` are exact analytical gradients (nonzero when `need_grad=True` and `rho_tot` provided).
    """
    m = ao_basis.num_functions
    n_qm = len(iz_qm)
    n_mm = len(pc_mm)
    dv_ao = np.zeros((m, m), dtype=np.float64)
    dgrad_qm = np.zeros((n_qm, 3), dtype=np.float64)
    dgrad_mm = np.zeros((n_mm, 3), dtype=np.float64)
    if n_mm == 0 or omega_blur <= 0.0:
        return 0.0, dv_ao, dgrad_qm, dgrad_mm

    # Select near-field MM charges within r_blur_bohr of any QM atom
    diff_all = rmm[:, None, :] - rqm[None, :, :]
    min_d2 = np.min(np.sum(diff_all * diff_all, axis=-1), axis=1)
    near_idx = np.where((min_d2 <= float(r_blur_bohr) ** 2) & (np.abs(pc_mm) > 1e-15))[0]
    if len(near_idx) == 0:
        return 0.0, dv_ao, dgrad_qm, dgrad_mm

    r_near = rmm[near_idx]
    q_near = pc_mm[near_idx]
    w = float(omega_blur)
    z_f64 = iz_qm.astype(np.float64)

    # 1. Nuclear-MM blurring correction: Z_A q_k (erf(w r) - 1) / r
    diff_nm = rqm[:, None, :] - r_near[None, :, :]
    d_nm = np.linalg.norm(diff_nm, axis=-1)
    safe_d = np.maximum(d_nm, 1e-12)
    wr = w * safe_d
    erfc_m1 = sp_erf(wr) - 1.0  # = -erfc(wr)
    zq = z_f64[:, None] * q_near[None, :]
    de_nuc = float(np.sum(zq * erfc_m1 / safe_d))
    if need_grad:
        # d/dr [(erf(w r) - 1)/r] = (2 w / sqrt(pi)) exp(-w^2 r^2) / r - (erf(w r) - 1) / r^2
        dphi_dr_over_r = ((2.0 * w / math.sqrt(math.pi)) * np.exp(-wr * wr) * safe_d - erfc_m1) / (safe_d ** 3)
        f_pair = (zq * dphi_dr_over_r)[:, :, None] * diff_nm
        dgrad_qm += np.sum(f_pair, axis=1)
        dgrad_mm[near_idx] -= np.sum(f_pair, axis=0)

    # 2. Electronic AO potential correction: -sum_k q_k <mu | (erf(w r_k) - 1)/r_k | nu>
    ao_grps = _shell_prims_by_l(ao_basis, rqm)
    for l_a in range(ao_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = ao_grps[l_a], ao_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l)
            if len(pa_idx) == 0:
                continue
            ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
            al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
            p_all = al_all + be_all
            inv_p_all = 1.0 / p_all
            mu_d2 = (al_all * be_all * inv_p_all) * np.sum((ra_all - rb_all) ** 2, axis=-1)
            keep = np.where(mu_d2 < rmax)[0]
            if len(keep) == 0:
                continue

            ra, rb = ra_all[keep], rb_all[keep]
            al, be = al_all[keep], be_all[keep]
            ca, cb = ga["prim_coef"][pa_idx[keep]], gb["prim_coef"][pb_idx[keep]]
            p = p_all[keep]
            inv_p = inv_p_all[keep]
            inv_2p = 0.5 * inv_p
            kab = np.exp(-mu_d2[keep])
            p_pos = (al[:, None] * ra + be[:, None] * rb) * inv_p[:, None]
            pref_v = ca * cb * kab * (2.0 * PI * inv_p)

            ex = hermite_e_1d_np(l_a + (1 if need_grad else 0), l_b, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
            ey = hermite_e_1d_np(l_a + (1 if need_grad else 0), l_b, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
            ez = hermite_e_1d_np(l_a + (1 if need_grad else 0), l_b, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)
            zeros = np.zeros_like(p)
            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            scales_a = _comp_axial_scales(l_a, normalize)
            scales_b = _comp_axial_scales(l_b, normalize)

            rx = p_pos[:, None, 0] - r_near[None, :, 0]
            ry = p_pos[:, None, 1] - r_near[None, :, 1]
            rz = p_pos[:, None, 2] - r_near[None, :, 2]
            l_max_r = l_a + l_b + (1 if need_grad else 0)
            r_lr = hermite_r_3d_np(l_max_r, p[:, None], rx, ry, rz, omega=w)
            r_full = hermite_r_3d_np(l_max_r, p[:, None], rx, ry, rz, omega=0.0)
            r_diff = {k: r_lr[k] - r_full[k] for k in r_full}

            # Potential matrix contribution
            qc = -q_near
            v_prim = np.zeros((len(keep), deg_a, deg_b), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    acc = np.zeros_like(p)
                    for t in range(ix + jx + 1):
                        ext = ex.get((ix, jx, t))
                        if ext is None:
                            continue
                        for u in range(iy + jy + 1):
                            eyu = ey.get((iy, jy, u))
                            if eyu is None:
                                continue
                            exy = ext * eyu
                            for v in range(iz_p + jz + 1):
                                ezv = ez.get((iz_p, jz, v))
                                if ezv is None:
                                    continue
                                acc += exy * ezv * (r_diff[(t, u, v)] @ qc)
                    v_prim[:, idx_a, idx_b] = pref_v * (sa * scales_b[idx_b]) * acc

            v_sp = np.zeros((len(sh_a), deg_a, deg_b), dtype=np.float64)
            np.add.at(v_sp, sp_id[keep], v_prim)
            _scatter_shell_blocks_to_matrix(
                dv_ao, v_sp, ga["shell_func_start"][sh_a], gb["shell_func_start"][sh_b], deg_a, deg_b, same_l
            )

            # Exact analytical gradient contribution if requested
            if need_grad and rho_tot is not None:
                p_sp = _extract_shell_pair_weights(
                    rho_tot, sh_a, sh_b, ga["shell_func_start"][sh_a], gb["shell_func_start"][sh_b], deg_a, deg_b, same_l
                )
                p_prim = p_sp[sp_id[keep]]

                def _da(et, ip: int, jp: int, t: int) -> np.ndarray:
                    res = 2.0 * al * et.get((ip + 1, jp, t), zeros)
                    if ip >= 1:
                        res = res - float(ip) * et.get((ip - 1, jp, t), zeros)
                    return res

                q_e0: dict[tuple[int, int, int], np.ndarray] = {}
                q_dx: dict[tuple[int, int, int], np.ndarray] = {}
                q_dy: dict[tuple[int, int, int], np.ndarray] = {}
                q_dz: dict[tuple[int, int, int], np.ndarray] = {}
                for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                    sa = scales_a[idx_a]
                    for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                        wv = p_prim[:, idx_a, idx_b] * pref_v * (sa * scales_b[idx_b])
                        for t in range(ix + jx + 2):
                            ex0 = ex.get((ix, jx, t), zeros)
                            dax = _da(ex, ix, jx, t)
                            for u in range(iy + jy + 2):
                                ey0 = ey.get((iy, jy, u), zeros)
                                day = _da(ey, iy, jy, u)
                                for v in range(iz_p + jz + 2):
                                    ez0 = ez.get((iz_p, jz, v), zeros)
                                    daz = _da(ez, iz_p, jz, v)
                                    key = (t, u, v)
                                    if t <= ix + jx and u <= iy + jy and v <= iz_p + jz:
                                        val = wv * ex0 * ey0 * ez0
                                        q_e0[key] = val if key not in q_e0 else (q_e0[key] + val)
                                    if u <= iy + jy and v <= iz_p + jz:
                                        val = wv * dax * ey0 * ez0
                                        q_dx[key] = val if key not in q_dx else (q_dx[key] + val)
                                    if t <= ix + jx and v <= iz_p + jz:
                                        val = wv * ex0 * day * ez0
                                        q_dy[key] = val if key not in q_dy else (q_dy[key] + val)
                                    if t <= ix + jx and u <= iy + jy:
                                        val = wv * ex0 * ey0 * daz
                                        q_dz[key] = val if key not in q_dz else (q_dz[key] + val)

                gra = np.zeros((len(keep), 3), dtype=np.float64)
                grc_b = np.zeros((len(keep), 3), dtype=np.float64)
                grc = np.zeros((len(near_idx), 3), dtype=np.float64)
                for tuv, qx in q_dx.items():
                    gra[:, 0] += qx * (r_diff[tuv] @ qc)
                for tuv, qy in q_dy.items():
                    gra[:, 1] += qy * (r_diff[tuv] @ qc)
                for tuv, qz in q_dz.items():
                    gra[:, 2] += qz * (r_diff[tuv] @ qc)
                for (t, u, v), q0 in q_e0.items():
                    rx_s, ry_s, rz_s = r_diff[(t + 1, u, v)], r_diff[(t, u + 1, v)], r_diff[(t, u, v + 1)]
                    grc_b[:, 0] -= q0 * (rx_s @ qc)
                    grc_b[:, 1] -= q0 * (ry_s @ qc)
                    grc_b[:, 2] -= q0 * (rz_s @ qc)
                    grc[:, 0] -= qc * (q0 @ rx_s)
                    grc[:, 1] -= qc * (q0 @ ry_s)
                    grc[:, 2] -= qc * (q0 @ rz_s)
                grb = -(gra + grc_b)
                np.add.at(dgrad_qm, ga["shell_atom"][sh_a][sp_id[keep]], gra)
                np.add.at(dgrad_qm, gb["shell_atom"][sh_b][sp_id[keep]], grb)
                dgrad_mm[near_idx] += grc

    dv_ao = 0.5 * (dv_ao + dv_ao.T)
    return de_nuc, dv_ao, dgrad_qm, dgrad_mm


def evaluate_qmmm_energy_and_forces(
    part: QMMMPartition,
    cfg: LioConfig,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    *,
    r_qm_real: np.ndarray | None = None,
    r_mm_real: np.ndarray | None = None,
    include_lj: bool = True,
    blur_omega: float = 0.0,
    r_blur_bohr: float = 10.0,
    init_rho: tuple[np.ndarray, np.ndarray | None] | None = None,
) -> tuple[float, np.ndarray, np.ndarray, SCFResult]:
    """Evaluate total QM/MM energy (`E_QM + E_QM-MM_elec + E_QM-MM_LJ`) and exact projected gradients `(dE/dR_QM, dE/dR_MM)`."""
    rq = part.rqm_real if r_qm_real is None else np.asarray(r_qm_real, dtype=np.float64)
    rm = part.rmm_real if r_mm_real is None else np.asarray(r_mm_real, dtype=np.float64)
    rqm_full, rmm_eff = update_partition_geometry(part, rq, rm)

    cfg_run = cfg
    cfg_run.natom = part.n_qm_full
    cfg_run.nsol = len(part.q_mm_eff)

    de_blur_nuc = 0.0
    v_blur_ao: np.ndarray | None = None
    if blur_omega > 0.0 and len(part.q_mm_eff) > 0:
        de_blur_nuc, v_blur_ao, _, _ = compute_blurred_mm_correction(
            ao_basis, part.iz_qm_full, rqm_full, rmm_eff, part.q_mm_eff,
            omega_blur=blur_omega, r_blur_bohr=r_blur_bohr, rmax=cfg.rmax, normalize=cfg.norm, need_grad=False,
        )

    geom = SystemGeometry(
        iz=part.iz_qm_full,
        rqm=rqm_full,
        rmm=rmm_eff,
        pc_mm=part.q_mm_eff,
        geom_center=np.mean(rqm_full, axis=0),
    )
    res = run_scf(
        cfg_run, geom, ao_basis, aux_basis,
        init_rho_override=init_rho,
        v_bias_a_override=v_blur_ao,
        v_bias_b_override=(v_blur_ao if cfg.open_shell else None),
    )
    rho_tot = res.rho_a if res.rho_b is None else (res.rho_a + res.rho_b)
    e_blur_el = float(np.sum(rho_tot * v_blur_ao)) if v_blur_ao is not None else 0.0

    w_en = build_energy_weighted_density(
        res.eorbs_a, res.mo_a, nco=res.nco, open_shell=cfg.open_shell,
        eorbs_b=res.eorbs_b, mo_b=res.mo_b, nco_b=res.nco_b,
    )
    g_qm_full, g_mm_eff = compute_all_forces(
        ao_basis, aux_basis, res.coulomb, res.xc_cache_final,
        part.iz_qm_full, rqm_full, res.rho_a, res.rho_b, w_en,
        rmm=rmm_eff if len(part.q_mm_eff) > 0 else None,
        pc_mm=part.q_mm_eff if len(part.q_mm_eff) > 0 else None,
        rmax=cfg.rmax, rmaxs=cfg.rmaxs, normalize=cfg.norm,
        dftd3=cfg.dftd3, hubbard_u_spec=res.hubbard_u_spec,
        pcm_cavity=res.pcm_cavity, pcm_charges=res.pcm_charges,
        dft_groups_final=res.dft_groups_final, exact_xc_grid_grad=cfg.exact_xc_grid_grad,
    )
    if blur_omega > 0.0 and len(part.q_mm_eff) > 0:
        _, _, dg_q_b, dg_m_b = compute_blurred_mm_correction(
            ao_basis, part.iz_qm_full, rqm_full, rmm_eff, part.q_mm_eff,
            omega_blur=blur_omega, r_blur_bohr=r_blur_bohr, rmax=cfg.rmax, normalize=cfg.norm,
            rho_tot=rho_tot, need_grad=True,
        )
        g_qm_full = g_qm_full + dg_q_b
        g_mm_eff = g_mm_eff + dg_m_b

    g_qm_real, g_mm_real = project_link_atom_forces(part, g_qm_full, g_mm_eff)

    e_lj = 0.0
    if include_lj and part.n_mm_real > 0:
        e_lj, g_q_lj, g_m_lj = compute_qmmm_lj_energy_and_forces(
            rq, rm, part.sigma_qm_bohr, part.eps_qm_ha, part.sigma_mm_bohr, part.eps_mm_ha,
            exclude_pairs=part.lj_exclude_pairs, need_grad=True,
        )
        g_qm_real += g_q_lj
        g_mm_real += g_m_lj

    e_total = float(res.total_energy) + de_blur_nuc + e_blur_el + e_lj
    return e_total, g_qm_real, g_mm_real, res
