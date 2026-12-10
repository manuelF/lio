"""Extract and construct the 3WU2.pdb Photosystem II Mn4CaO5 Oxygen-Evolving Complex (OEC) Kok-cycle clusters.

Reads the 1.9 A X-ray structure of Photosystem II (PDB ID: 3WU2; Umena et al., Nature 473, 55-60, 2011)
and constructs the canonical first-shell QM cluster model:
  - Core `Mn4CaO5` cluster (`MN1, MN2, MN3, MN4, CA1, O1, O2, O3, O4, O5`)
  - 4 crystallographic coordinating waters (`W1=HOH595`, `W2=HOH624` on Mn4; `W3=HOH569`, `W4=HOH544` on Ca1)
  - 6 first-shell carboxylate ligands capped as formates `HCOO-`
    (`A:ASP170, A:GLU189, A:GLU333, A:ASP342, A:ALA344, C:GLU354`)
  - 1 first-shell histidine ligand capped as neutral imidazole `C3H4N2` (`A:HIS332`, `NE2 -> MN1`)

Generates the complete Kok cycle (`S0 -> S1 -> S2 -> S3 -> S4_oxyl -> S4_peroxo`) with canonical
Siegbahn / Pantazis-Neese stoichiometry, charge, spin multiplicity, broken-symmetry `flip_atoms`,
and protein-backbone anchor indices (`fixed_atoms`) for constrained optimization & CI-NEB!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import urllib.request

import numpy as np

from lio_jax.core.constants import BOHR, Z_TO_SYMBOL

PDB_URL_3WU2 = "https://files.rcsb.org/download/3WU2.pdb"

# Canonical ligand specification in 3WU2.pdb
CARBOXYLATE_LIGANDS: tuple[tuple[str, str, int, str, str, str, str], ...] = (
    # (chain, resname, resseq, C_carb, O1, O2, C_anchor)
    ("A", "ASP", 170, "CG", "OD1", "OD2", "CB"),
    ("A", "GLU", 189, "CD", "OE1", "OE2", "CG"),
    ("A", "GLU", 333, "CD", "OE1", "OE2", "CG"),
    ("A", "ASP", 342, "CG", "OD1", "OD2", "CB"),
    ("A", "ALA", 344, "C",  "O",   "OXT", "CA"),
    ("C", "GLU", 354, "CD", "OE1", "OE2", "CG"),
)

WATER_LIGANDS: tuple[tuple[str, int, str], ...] = (
    # (label, resseq_in_chain_A, metal_name)
    ("W1", 595, "MN4"),
    ("W2", 624, "MN4"),
    ("W3", 569, "CA1"),
    ("W4", 544, "CA1"),
)

OEX_ORDER: tuple[tuple[str, int], ...] = (
    ("MN1", 25),
    ("MN2", 25),
    ("MN3", 25),
    ("MN4", 25),
    ("CA1", 20),
    ("O1", 8),
    ("O2", 8),
    ("O3", 8),
    ("O4", 8),
    ("O5", 8),
)


@dataclass
class OECStateModel:
    """Complete quantum-chemical specification of one Kok-cycle intermediate."""

    name: str
    description: str
    oxidation_states: str
    iz: np.ndarray              # (N,) int32 atomic numbers
    coords_ang: np.ndarray      # (N, 3) float64 coordinates in Angstrom
    atom_labels: list[str]      # human-readable label per atom (e.g. 'MN1', 'O5', 'O6', 'ASP170:CG')
    charge: int
    nunp_bs: int                # net unpaired electrons of target BS ground state
    nunp_hs: int                # net unpaired electrons of ferromagnetic HS reference
    flip_atoms: list[int]       # 0-based atom indices to flip in FlipSpin (from HS -> BS)
    fixed_atoms: list[int]      # protein-backbone anchor atoms held fixed in opt/NEB
    o5_idx: int
    o6_idx: int | None = None   # index of substrate O6 (present in S3, S4_oxyl, S4_peroxo)

    @property
    def coords_bohr(self) -> np.ndarray:
        return self.coords_ang / BOHR


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)


def _ortho_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e3 = _unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(e3[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = _unit(np.cross(e3, ref))
    e2 = _unit(np.cross(e3, e1))
    return e1, e2, e3


def _place_water_hydrogens(
    o_pos: np.ndarray,
    metal_pos: np.ndarray,
    all_heavy: np.ndarray,
    *,
    n_h: int = 2,
    oh_len: float = 0.97,
) -> list[np.ndarray]:
    """Place 1 (OH-) or 2 (H2O) hydrogens pointing away from the coordinated metal and avoiding steric clashes."""
    away = _unit(o_pos - metal_pos)
    e1, e2, _ = _ortho_basis(away)
    # Tetrahedral half-angle ~54.5 deg around `away` axis
    cos_t = np.cos(np.deg2rad(54.5))
    sin_t = np.sin(np.deg2rad(54.5))

    best_score = -1.0
    best_hs: list[np.ndarray] = []
    for phi_deg in range(0, 360, 10):
        phi = np.deg2rad(phi_deg)
        u1 = cos_t * away + sin_t * (np.cos(phi) * e1 + np.sin(phi) * e2)
        u2 = cos_t * away - sin_t * (np.cos(phi) * e1 + np.sin(phi) * e2)
        cands = [o_pos + oh_len * u1] if n_h == 1 else [o_pos + oh_len * u1, o_pos + oh_len * u2]
        min_d = min(float(np.min(np.linalg.norm(all_heavy - h[None, :], axis=1))) for h in cands)
        if min_d > best_score:
            best_score = min_d
            best_hs = cands
    return best_hs


def _parse_3wu2_oec_pdb(pdb_path: Path) -> tuple[dict[str, np.ndarray], dict[int, np.ndarray], dict[tuple[str, str, int], dict[str, np.ndarray]]]:
    oex: dict[str, np.ndarray] = {}
    hohs: dict[int, np.ndarray] = {}
    ligs: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}
    want_ligs = {(ch, res, rsq) for ch, res, rsq, *_ in CARBOXYLATE_LIGANDS} | {("A", "HIS", 332)}
    want_hoh = {rsq for _, rsq, _ in WATER_LIGANDS}

    with pdb_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            rec = line[:6].strip()
            if rec not in ("ATOM", "HETATM"):
                continue
            alt = line[16].strip()
            if alt not in ("", "A"):
                continue
            name = line[12:16].strip()
            res = line[17:20].strip()
            chain = line[21].strip()
            try:
                resseq = int(line[22:26])
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            except ValueError:
                continue
            if res == "OEX" and chain == "A" and resseq == 401:
                oex[name] = xyz
            elif res == "HOH" and chain == "A" and resseq in want_hoh:
                hohs[resseq] = xyz
            elif (chain, res, resseq) in want_ligs:
                ligs.setdefault((chain, res, resseq), {})[name] = xyz
    return oex, hohs, ligs


def ensure_3wu2_oec_pdb(pdb_path: str | Path = "/tmp/3WU2_oec.pdb") -> Path:
    """Return path to a PDB containing 3WU2 OEX + first-shell ligands, downloading from RCSB if missing."""
    p = Path(pdb_path)
    if p.exists() and p.stat().st_size > 1000:
        return p
    full_tmp = Path("/tmp/3WU2.pdb")
    if not full_tmp.exists():
        urllib.request.urlretrieve(PDB_URL_3WU2, str(full_tmp))
    # Filter to OEC slice for fast parsing
    want_keys = {("A", "ASP", 170), ("A", "GLU", 189), ("A", "HIS", 332), ("A", "GLU", 333),
                 ("A", "ASP", 342), ("A", "ALA", 344), ("C", "GLU", 354)}
    lines_out: list[str] = []
    with full_tmp.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            rec = line[:6].strip()
            if rec not in ("ATOM", "HETATM"):
                continue
            res = line[17:20].strip()
            chain = line[21].strip()
            try:
                resseq = int(line[22:26])
            except ValueError:
                continue
            if (res == "OEX" and chain == "A") or (res == "HOH" and chain == "A") or ((chain, res, resseq) in want_keys):
                lines_out.append(line)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(lines_out), encoding="utf-8")
    return p


def build_kok_cycle_models(pdb_path: str | Path = "/tmp/3WU2_oec.pdb") -> dict[str, OECStateModel]:
    """Construct all 6 Kok-cycle models (`S0, S1, S2_open, S3, S4_oxyl, S4_peroxo`) from 3WU2.pdb."""
    p = ensure_3wu2_oec_pdb(pdb_path)
    oex, hohs, ligs = _parse_3wu2_oec_pdb(p)

    # 1. Core heavy atoms (0..9)
    base_iz: list[int] = []
    base_xyz: list[np.ndarray] = []
    base_lbl: list[str] = []
    fixed_atoms: list[int] = []

    for nm, z in OEX_ORDER:
        base_iz.append(z)
        base_xyz.append(oex[nm].copy())
        base_lbl.append(f"OEX:{nm}")
    o5_idx = 9

    # 2. 6 Carboxylate ligands capped as formates (HCOO-) -> C_carb + H_cap held fixed as protein anchors!
    for ch, res, rsq, c_nm, o1_nm, o2_nm, anc_nm in CARBOXYLATE_LIGANDS:
        ad = ligs[(ch, res, rsq)]
        c_pos = ad[c_nm].copy()
        o1_pos = ad[o1_nm].copy()
        o2_pos = ad[o2_nm].copy()
        h_cap = c_pos + 1.09 * _unit(ad[anc_nm] - c_pos)

        c_idx = len(base_iz)
        base_iz.extend([6, 8, 8, 1])
        base_xyz.extend([c_pos, o1_pos, o2_pos, h_cap])
        tag = f"{res}{rsq}"
        base_lbl.extend([f"{tag}:{c_nm}", f"{tag}:{o1_nm}", f"{tag}:{o2_nm}", f"{tag}:Hcap"])
        fixed_atoms.extend([c_idx, c_idx + 3])  # anchor carboxylate C and cap H to protein backbone!

    # 3. His332 capped as neutral imidazole (CG, ND1, CD2, CE1, NE2 + 4 H: H_CG, H_ND1, H_CD2, H_CE1)
    his = ligs[("A", "HIS", 332)]
    cg, nd1, cd2, ce1, ne2 = his["CG"], his["ND1"], his["CD2"], his["CE1"], his["NE2"]
    ring_center = (cg + nd1 + cd2 + ce1 + ne2) / 5.0
    h_cg = cg + 1.09 * _unit(his["CB"] - cg)
    h_nd1 = nd1 + 1.01 * _unit(nd1 - ring_center)
    h_cd2 = cd2 + 1.08 * _unit(cd2 - ring_center)
    h_ce1 = ce1 + 1.08 * _unit(ce1 - ring_center)

    cg_idx = len(base_iz)
    base_iz.extend([6, 7, 6, 6, 7, 1, 1, 1, 1])
    base_xyz.extend([cg, nd1, cd2, ce1, ne2, h_cg, h_nd1, h_cd2, h_ce1])
    base_lbl.extend([
        "HIS332:CG", "HIS332:ND1", "HIS332:CD2", "HIS332:CE1", "HIS332:NE2",
        "HIS332:Hcap", "HIS332:HND1", "HIS332:HCD2", "HIS332:HCE1",
    ])
    fixed_atoms.extend([cg_idx, cg_idx + 5])  # anchor His332 CG + Hcap

    # Heavy atoms array (including 4 water O's) for clash-free H placement
    heavy_list = list(base_xyz) + [hohs[rsq] for _, rsq, _ in WATER_LIGANDS]
    all_heavy = np.asarray(heavy_list, dtype=np.float64)

    # 4. Coordinating waters: W1=H2O (Mn4), W2=OH- (Mn4), W3=H2O (Ca1), W4=H2O (Ca1)
    for w_lbl, rsq, m_nm in WATER_LIGANDS:
        o_pos = hohs[rsq].copy()
        n_h = 1 if w_lbl == "W2" else 2
        hs = _place_water_hydrogens(o_pos, oex[m_nm], all_heavy, n_h=n_h)
        base_iz.append(8)
        base_xyz.append(o_pos)
        base_lbl.append(f"{w_lbl}:O")
        for hi, h_pos in enumerate(hs, start=1):
            base_iz.append(1)
            base_xyz.append(h_pos)
            base_lbl.append(f"{w_lbl}:H{hi}")

    # Shift center of mass of OEX to origin for clean visualization & numerical hygiene
    origin_shift = np.mean(np.asarray(base_xyz[:10]), axis=0)
    base_xyz_arr = np.asarray(base_xyz, dtype=np.float64) - origin_shift[None, :]
    base_iz_arr = np.asarray(base_iz, dtype=np.int32)

    # Helper to construct open-cubane O5 + substrate O6 geometry for S3 / S4_oxyl / S4_peroxo
    p_mn1 = base_xyz_arr[0]
    p_mn3 = base_xyz_arr[2]
    p_mn4 = base_xyz_arr[3]
    p_ca1 = base_xyz_arr[4]
    p_o5_xtal = base_xyz_arr[9]
    asp342_od2 = base_xyz_arr[base_lbl.index("ASP342:OD2")]

    # Open 6th octahedral site on Mn1 is trans to Asp342:OD2 (points directly toward O5 cavity!)
    v_mn1_open = _unit(p_mn1 - asp342_od2)

    # In S3/S4 open-cubane (Kern et al., Nature 2018 XFEL), O5 shifts ~0.55 A toward Mn3-Mn4 bridge
    # so Mn4-O5 ~ 1.88 A, Mn3-O5 ~ 1.95 A, opening a clean pocket for O6 at Mn1-O6 = 1.85 A!
    v_o5_shift = _unit(0.55 * (p_mn4 - p_o5_xtal) + 0.45 * (p_mn3 - p_o5_xtal))
    p_o5_s3 = p_o5_xtal + 0.62 * v_o5_shift
    p_o6_s3 = p_mn1 + 1.85 * v_mn1_open
    # Gently tilt O6 slightly away from O5 toward Ca1 so d(O5-O6) = 2.25 A and d(Ca1-O6) ~ 2.55 A
    for _ in range(12):
        d56 = float(np.linalg.norm(p_o6_s3 - p_o5_s3))
        if d56 >= 2.25:
            break
        away_o5 = _unit(p_o6_s3 - p_o5_s3)
        # Move O6 orthogonally around Mn1 sphere (keep d(Mn1-O6) = 1.85 A)
        rad = p_o6_s3 - p_mn1
        tang = away_o5 - float(np.dot(away_o5, _unit(rad))) * _unit(rad)
        p_o6_s3 = p_mn1 + 1.85 * _unit(rad + 0.12 * _unit(tang))
        # Also nudge O5 slightly closer to Mn4-Mn3 midpoint
        p_o5_s3 = p_o5_s3 + 0.04 * v_o5_shift

    # S4_peroxo: O5 and O6 move together along their midpoint to form a 1.38 A peroxo bond (Mn1-O6-O5-Mn4)
    mid_56 = 0.5 * (p_o5_s3 + p_o6_s3)
    axis_56 = _unit(p_o6_s3 - p_o5_s3)
    p_o5_peroxo = mid_56 - 0.69 * axis_56
    p_o6_peroxo = mid_56 + 0.69 * axis_56

    models: dict[str, OECStateModel] = {}

    # --- S0: Mn(III, IV, III, III), O5H-, charge=-1, HS nunp=15, BS S=1/2 nunp=1 (Mn1↑, Mn2↓, Mn3↓, Mn4↑) ---
    s0_iz = np.append(base_iz_arr, np.int32(1))
    # Place H on O5 pointing away from Mn1/Mn3/Mn4/Ca1 centroid
    m_cent = 0.25 * (p_mn1 + p_mn3 + p_mn4 + p_ca1)
    h_o5 = _place_water_hydrogens(p_o5_xtal, m_cent, base_xyz_arr, n_h=1, oh_len=0.98)[0]
    s0_xyz = np.vstack([base_xyz_arr, h_o5[None, :]])
    s0_lbl = list(base_lbl) + ["O5:H"]
    models["S0"] = OECStateModel(
        name="S0",
        description="Most reduced state: Mn(III,IV,III,III) with protonated mu-hydroxo O5H-",
        oxidation_states="Mn1(III) Mn2(IV) Mn3(III) Mn4(III)",
        iz=s0_iz,
        coords_ang=s0_xyz,
        atom_labels=s0_lbl,
        charge=-1,
        nunp_bs=1,
        nunp_hs=15,
        flip_atoms=[1, 2],  # Mn2(-3), Mn3(-4) -> +4 - 3 - 4 + 4 = +1 (S=1/2)
        fixed_atoms=list(fixed_atoms),
        o5_idx=o5_idx,
        o6_idx=None,
    )

    # --- S1: Dark-stable Mn(III, IV, IV, III), O5(2-), charge=-1, HS nunp=14, BS S=0 nunp=0 (↑↓↑↓) ---
    models["S1"] = OECStateModel(
        name="S1",
        description="Dark-stable resting state (3WU2): Mn(III,IV,IV,III), deprotonated O5(2-)",
        oxidation_states="Mn1(III) Mn2(IV) Mn3(IV) Mn4(III)",
        iz=base_iz_arr.copy(),
        coords_ang=base_xyz_arr.copy(),
        atom_labels=list(base_lbl),
        charge=-1,
        nunp_bs=0,
        nunp_hs=14,
        flip_atoms=[1, 3],  # Mn2(-3), Mn4(-4) -> +4 - 3 + 3 - 4 = 0 (S=0 diamagnetic)
        fixed_atoms=list(fixed_atoms),
        o5_idx=o5_idx,
        o6_idx=None,
    )

    # --- S2_open: Multiline EPR S=1/2 state, Mn(III, IV, IV, IV), O5(2-), charge=0, HS nunp=13, BS nunp=1 (↑↓↓↑) ---
    models["S2_open"] = OECStateModel(
        name="S2_open",
        description="Open-cubane multiline EPR S=1/2 state: Mn(III,IV,IV,IV), pure ET (-1e-, 0H+)",
        oxidation_states="Mn1(III) Mn2(IV) Mn3(IV) Mn4(IV)",
        iz=base_iz_arr.copy(),
        coords_ang=base_xyz_arr.copy(),
        atom_labels=list(base_lbl),
        charge=0,
        nunp_bs=1,
        nunp_hs=13,
        flip_atoms=[1, 2],  # Mn2(-3), Mn3(-3) -> +4 - 3 - 3 + 3 = +1 (S=1/2)
        fixed_atoms=list(fixed_atoms),
        o5_idx=o5_idx,
        o6_idx=None,
    )

    # --- S3: All-Mn(IV) + substrate O6H- on Mn1, charge=0, HS nunp=12, BS S=3 nunp=6 (↑↑↑↓, Cox et al. Science 2014) ---
    s3_xyz_base = base_xyz_arr.copy()
    s3_xyz_base[o5_idx] = p_o5_s3
    h_o6 = _place_water_hydrogens(p_o6_s3, p_mn1, np.vstack([s3_xyz_base, p_o6_s3[None, :]]), n_h=1, oh_len=0.97)[0]
    s3_iz = np.concatenate([base_iz_arr, np.array([8, 1], dtype=np.int32)])
    s3_xyz = np.vstack([s3_xyz_base, p_o6_s3[None, :], h_o6[None, :]])
    s3_lbl = list(base_lbl) + ["O6:O", "O6:H"]
    o6_idx = len(base_iz_arr)
    models["S3"] = OECStateModel(
        name="S3",
        description="All-Mn(IV) S=3 state with substrate O6H- bound at Mn1 open site (XFEL 6DHO motif)",
        oxidation_states="Mn1(IV) Mn2(IV) Mn3(IV) Mn4(IV)",
        iz=s3_iz,
        coords_ang=s3_xyz,
        atom_labels=s3_lbl,
        charge=0,
        nunp_bs=6,
        nunp_hs=12,
        flip_atoms=[3],  # Mn4(-3) -> +3 + 3 + 3 - 3 = +6 (S=3 EPR state!)
        fixed_atoms=list(fixed_atoms),
        o5_idx=o5_idx,
        o6_idx=o6_idx,
    )

    # --- S4_oxyl: Reactive Mn(IV)4-O6* oxyl radical (S3 - e- - H+), Siegbahn spin alignment Mn1(↓)-O6*(↑)...O5-Mn4(↑) ---
    s4_iz = np.append(base_iz_arr, np.int32(8))
    s4_xyz = np.vstack([s3_xyz_base, p_o6_s3[None, :]])
    s4_lbl = list(base_lbl) + ["O6:O_oxyl"]
    models["S4_oxyl"] = OECStateModel(
        name="S4_oxyl",
        description="Reactive Mn(IV)4-O6* oxyl-oxo intermediate prior to O5-O6 bond formation",
        oxidation_states="Mn1(IV) Mn2(IV) Mn3(IV) Mn4(IV) + O6*",
        iz=s4_iz,
        coords_ang=s4_xyz,
        atom_labels=s4_lbl,
        charge=0,
        nunp_bs=1,
        nunp_hs=13,
        flip_atoms=[0, 2],  # Mn1(-3), Mn2(+3), Mn3(-3), Mn4(+3), O6*(+1) -> +1 (spin-allowed O-O coupling!)
        fixed_atoms=list(fixed_atoms),
        o5_idx=o5_idx,
        o6_idx=o6_idx,
    )

    # --- S4_peroxo: Peroxo [O5-O6]2- intermediate formed on SAME nunp=1 PES (Mn1(-3), Mn2(+3), Mn3(-3), Mn4(+4)) ---
    s4p_xyz = s4_xyz.copy()
    s4p_xyz[o5_idx] = p_o5_peroxo
    s4p_xyz[o6_idx] = p_o6_peroxo
    models["S4_peroxo"] = OECStateModel(
        name="S4_peroxo",
        description="Bridging mu-peroxo [O5-O6]2- product (Mn1(IV)-O6-O5-Mn4(III)) on S_z=1/2 PES",
        oxidation_states="Mn1(IV) Mn2(IV) Mn3(IV) Mn4(III) + [O5-O6]2-",
        iz=s4_iz.copy(),
        coords_ang=s4p_xyz,
        atom_labels=list(s4_lbl),
        charge=0,
        nunp_bs=1,
        nunp_hs=13,
        flip_atoms=[0, 2],
        fixed_atoms=list(fixed_atoms),
        o5_idx=o5_idx,
        o6_idx=o6_idx,
    )

    return models


def write_xyz(path: Path, iz: np.ndarray, coords_ang: np.ndarray, comment: str) -> None:
    lines = [str(len(iz)), comment]
    for z, (x, y, zc) in zip(iz, coords_ang):
        sym = Z_TO_SYMBOL[int(z)]
        lines.append(f"{sym:<2s} {x:14.8f} {y:14.8f} {zc:14.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_oec_test_suite(
    out_dir: str | Path = "test/LIO_test/27_PSII_OEC_Kok",
    pdb_path: str | Path = "/tmp/3WU2_oec.pdb",
) -> dict[str, OECStateModel]:
    """Generate and save all 6 Kok-cycle XYZ structures + JSON metadata into `test/LIO_test/27_PSII_OEC_Kok/`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = build_kok_cycle_models(pdb_path=pdb_path)

    meta: dict[str, dict] = {}
    for name, m in models.items():
        xyz_file = out / f"{name}.xyz"
        write_xyz(
            xyz_file,
            m.iz,
            m.coords_ang,
            f"3WU2 PSII OEC {name} | {m.oxidation_states} | Q={m.charge} nunp_BS={m.nunp_bs} (HS={m.nunp_hs})",
        )
        d_o5_o6 = (
            float(np.linalg.norm(m.coords_ang[m.o5_idx] - m.coords_ang[m.o6_idx]))
            if m.o6_idx is not None
            else None
        )
        meta[name] = {
            "xyz": xyz_file.name,
            "natom": int(len(m.iz)),
            "description": m.description,
            "oxidation_states": m.oxidation_states,
            "charge": int(m.charge),
            "nunp_bs": int(m.nunp_bs),
            "nunp_hs": int(m.nunp_hs),
            "flip_atoms": list(m.flip_atoms),
            "fixed_atoms": list(m.fixed_atoms),
            "o5_idx": int(m.o5_idx),
            "o6_idx": int(m.o6_idx) if m.o6_idx is not None else None,
            "d_o5_o6_ang": d_o5_o6,
            "atom_labels": list(m.atom_labels),
        }

    (out / "oec_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return models


if __name__ == "__main__":
    models = export_oec_test_suite()
    for name, m in models.items():
        dmat = np.linalg.norm(m.coords_ang[:, None, :] - m.coords_ang[None, :, :], axis=-1)
        np.fill_diagonal(dmat, 99.0)
        i_min, j_min = np.unravel_index(int(np.argmin(dmat)), dmat.shape)
        d56 = f"d(O5-O6)={np.linalg.norm(m.coords_ang[m.o5_idx]-m.coords_ang[m.o6_idx]):.3f} A" if m.o6_idx is not None else "no O6"
        print(
            f"{name:10s}: N={len(m.iz):2d} Q={m.charge:+d} nunp={m.nunp_bs} (HS={m.nunp_hs:2d}) "
            f"flip={m.flip_atoms} | {d56:16s} | min_dist={dmat[i_min,j_min]:.3f} A ({m.atom_labels[i_min]}-{m.atom_labels[j_min]})"
        )
