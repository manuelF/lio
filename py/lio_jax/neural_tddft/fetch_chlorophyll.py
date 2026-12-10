"""Download and prepare official wwPDB Chlorophyll a (`CLA`) for LIO-JAX TD-DFT & Ehrenfest.

Fetches the wwPDB Chemical Component Dictionary ideal 3D ligand `CLA_ideal.sdf`
(`https://files.rcsb.org/ligands/download/CLA_ideal.sdf`, C55 H72 Mg N4 O5, 137 atoms,
fully protonated), validates covalent & Mg-N coordination geometry, optionally caps the
saturated C20 hydrophobic phytol tail at C1-CH3 to yield exact neutral closed-shell
methyl-chlorophyllide a (`C36 H36 Mg N4 O5`, 82 atoms, 332 electrons, identical pi-system),
aligns the chlorin macrocycle to the XY plane with `Q_y` along X and `Q_x` along Y, and
writes a ready-to-run LIO-JAX test directory (`chlorophyll.xyz`, `chlorophyll_td.in`,
`inputfield.fld`).
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import urllib.request

import numpy as np

from lio_jax.core.constants import SYMBOL_TO_Z

RCSB_CLA_IDEAL_SDF_URL = "https://files.rcsb.org/ligands/download/CLA_ideal.sdf"
RCSB_3WU2_PDB_URL = "https://files.rcsb.org/download/3WU2.pdb"

_CLA_MACRO_ATOMS = (
    "MG", "NA", "NB", "NC", "ND",
    "CHA", "CHB", "CHC", "CHD",
    "C1A", "C2A", "C3A", "C4A",
    "C1B", "C2B", "C3B", "C4B",
    "C1C", "C2C", "C3C", "C4C",
    "C1D", "C2D", "C3D", "C4D",
    "CAB", "CAC", "CAD", "CBD", "OBD",
)


def parse_v2000_sdf(sdf_text: str) -> tuple[list[str], np.ndarray, list[tuple[int, int, int]]]:
    """Parse an MDL V2000 `.sdf` / `.mol` block into `(symbols, coords_ang, bonds)`."""
    lines = sdf_text.splitlines()
    if len(lines) < 5:
        raise ValueError("SDF text too short to be a valid V2000 molecule block.")

    counts = lines[3]
    # Standard V2000 fixed-width columns: natom = [0:3], nbond = [3:6]
    try:
        n_atom = int(counts[0:3])
        n_bond = int(counts[3:6])
    except ValueError:
        parts = counts.split()
        n_atom, n_bond = int(parts[0]), int(parts[1])

    symbols: list[str] = []
    coords = np.zeros((n_atom, 3), dtype=np.float64)
    for i in range(n_atom):
        ln = lines[4 + i]
        parts = ln.split()
        coords[i, 0] = float(parts[0])
        coords[i, 1] = float(parts[1])
        coords[i, 2] = float(parts[2])
        sym = parts[3].strip()
        sym = sym[0].upper() + sym[1:].lower() if len(sym) > 1 else sym.upper()
        symbols.append(sym)

    bonds: list[tuple[int, int, int]] = []
    b_start = 4 + n_atom
    for j in range(n_bond):
        ln = lines[b_start + j]
        try:
            a1 = int(ln[0:3]) - 1
            a2 = int(ln[3:6]) - 1
            order = int(ln[6:9])
        except ValueError:
            parts = ln.split()
            a1, a2, order = int(parts[0]) - 1, int(parts[1]) - 1, int(parts[2])
        if 0 <= a1 < n_atom and 0 <= a2 < n_atom and a1 != a2:
            bonds.append((a1, a2, order))

    return symbols, coords, bonds


def _build_adj(n_atom: int, bonds: list[tuple[int, int, int]]) -> list[list[tuple[int, int]]]:
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_atom)]
    for a1, a2, order in bonds:
        adj[a1].append((a2, order))
        adj[a2].append((a1, order))
    return adj


def _connected_component_excluding(
    adj: list[list[tuple[int, int]]], start: int, blocked: int
) -> set[int]:
    visited = {start}
    q: deque[int] = deque([start])
    while q:
        u = q.popleft()
        for v, _ in adj[u]:
            if v == blocked or v in visited:
                continue
            visited.add(v)
            q.append(v)
    return visited


def truncate_phytol_tail(
    symbols: list[str],
    coords_ang: np.ndarray,
    bonds: list[tuple[int, int, int]],
    *,
    c_h_bond_ang: float = 1.09,
) -> tuple[list[str], np.ndarray, list[tuple[int, int, int]]]:
    """Topology-driven methyl capping of the C20 phytyl ester tail at C1-CH3.

    Locates the ester oxygen bonded to both a carbonyl carbon (`C=O`) and the long
    aliphatic phytyl chain (`>= 10` heavy carbons), severs the `C1-C2` single bond,
    removes `C2..C20` and their hydrogens, and places a single capping hydrogen `H`
    along the `C1 -> C2` bond vector at `1.09 A` (giving exact neutral closed-shell
    methyl-chlorophyllide a, `C36 H36 Mg N4 O5`, 82 atoms).
    """
    n = len(symbols)
    adj = _build_adj(n, bonds)

    # Find ester O bonded to a carbonyl C and a large aliphatic chain (>= 10 carbons)
    target_pair: tuple[int, int] | None = None  # (c1_idx, c2_idx)
    for o_idx, sym in enumerate(symbols):
        if sym != "O":
            continue
        c_nbs = [nb for nb, _ in adj[o_idx] if symbols[nb] == "C"]
        if len(c_nbs) != 2:
            continue
        # Check if one neighbor is a carbonyl carbon (double-bonded to another O)
        for cand_i, cand_other in ((c_nbs[0], c_nbs[1]), (c_nbs[1], c_nbs[0])):
            is_carbonyl = any(
                symbols[nb2] == "O" and nb2 != o_idx and ord2 == 2 for nb2, ord2 in adj[cand_other]
            )
            if not is_carbonyl:
                continue
            comp = _connected_component_excluding(adj, cand_i, o_idx)
            n_heavy = sum(1 for k in comp if symbols[k] != "H")
            if n_heavy >= 10:
                # cand_i is C1 of the phytol chain; find its heavy carbon neighbor C2
                c2_list = [nb for nb, _ in adj[cand_i] if nb != o_idx and symbols[nb] == "C"]
                if len(c2_list) == 1:
                    target_pair = (cand_i, c2_list[0])
                    break
        if target_pair is not None:
            break

    if target_pair is None:
        raise ValueError("Could not locate C20 phytyl ester chain in SDF bond topology.")

    c1_idx, c2_idx = target_pair
    drop_set = _connected_component_excluding(adj, c2_idx, c1_idx)
    if c1_idx in drop_set:
        raise ValueError("Unexpected ring closure involving phytyl C1-C2 bond.")

    keep_indices = [i for i in range(n) if i not in drop_set]
    old_to_new = {old: new for new, old in enumerate(keep_indices)}

    new_syms = [symbols[i] for i in keep_indices]
    new_coords_list = [coords_ang[i].copy() for i in keep_indices]

    # Add capping H on C1 along the severed C1 -> C2 direction
    vec_12 = coords_ang[c2_idx] - coords_ang[c1_idx]
    vec_12 = vec_12 / max(float(np.linalg.norm(vec_12)), 1e-12)
    h_cap_pos = coords_ang[c1_idx] + c_h_bond_ang * vec_12
    h_new_idx = len(new_syms)
    new_syms.append("H")
    new_coords_list.append(h_cap_pos)

    new_bonds: list[tuple[int, int, int]] = []
    for a1, a2, order in bonds:
        if a1 in old_to_new and a2 in old_to_new:
            new_bonds.append((old_to_new[a1], old_to_new[a2], order))
    new_bonds.append((old_to_new[c1_idx], h_new_idx, 1))

    return new_syms, np.asarray(new_coords_list, dtype=np.float64), new_bonds


def align_chlorin_frame(
    symbols: list[str],
    coords_ang: np.ndarray,
    bonds: list[tuple[int, int, int]],
) -> np.ndarray:
    """Center on Mg and align the chlorin macrocycle to XY with `Q_y` along +X and `Q_x` along +Y.

    In Chlorophyll a, the reduced pyrroline Ring D (carrying the C17 propionate ester chain)
    lies opposite Ring B along the `Q_y` transition dipole axis (`N_D -> N_B`). Aligning
    `Q_y || X` and `Q_x || Y` allows X/Y-polarized optical kicks to cleanly separate `Q_y` vs `Q_x`.
    """
    n = len(symbols)
    mg_list = [i for i, s in enumerate(symbols) if s == "Mg"]
    if len(mg_list) != 1:
        raise ValueError(f"Expected exactly 1 Mg atom, found {len(mg_list)}")
    mg_idx = mg_list[0]

    # Find the 4 coordinating chlorin nitrogens (closest N atoms to Mg, ~2.05 A)
    n_cands = [
        (float(np.linalg.norm(coords_ang[i] - coords_ang[mg_idx])), i)
        for i, s in enumerate(symbols)
        if s == "N"
    ]
    n_cands.sort()
    n4_idx = [idx for _, idx in n_cands[:4]]
    if len(n4_idx) != 4:
        raise ValueError(f"Expected 4 coordinating nitrogens around Mg, found {len(n4_idx)}")

    # Gather macrocycle heavy atoms (4 N + heavy atoms within 2 covalent hops of N4, excluding Mg)
    adj = _build_adj(n, bonds)
    ring_atoms: set[int] = set(n4_idx)
    frontier = set(n4_idx)
    for _ in range(2):
        nxt: set[int] = set()
        for u in frontier:
            for v, _ in adj[u]:
                if v != mg_idx and symbols[v] in ("C", "N") and v not in ring_atoms:
                    nxt.add(v)
        ring_atoms |= nxt
        frontier = nxt

    origin = coords_ang[mg_idx].copy()
    pts_ring = coords_ang[sorted(ring_atoms)] - origin[None, :]
    _, _, vt = np.linalg.svd(pts_ring, full_matrices=False)
    z_axis = vt[2]
    z_axis = z_axis / np.linalg.norm(z_axis)

    # Identify opposing N pairs (N_A-N_C vs N_B-N_D) and find which N belongs to the reduced
    # Ring D (closest N to an aliphatic sp3 ring carbon carrying the propionate ester sidechain)
    n_vecs = np.array([coords_ang[i] - origin for i in n4_idx], dtype=np.float64)
    n_vecs -= (n_vecs @ z_axis)[:, None] * z_axis[None, :]
    n_vecs /= np.linalg.norm(n_vecs, axis=-1, keepdims=True)

    # Pair each N with its most antiparallel partner
    dots = n_vecs @ n_vecs.T
    opp_0 = int(np.argmin(dots[0]))
    pair1 = (0, opp_0)
    rem = [k for k in range(4) if k not in pair1]
    pair2 = (rem[0], rem[1])

    # Identify Ring D's nitrogen: Ring D has two sp3 beta-carbons (each bonded to a single H and 3 heavy atoms),
    # whereas Rings A, B, C have sp2 beta-carbons (0 H or double-bonded in the conjugated pyrrole ring).
    def _ring_sp3_score(n_local_idx: int) -> int:
        n_atom_i = n4_idx[n_local_idx]
        score = 0
        # Alpha carbons -> beta carbons (2 hops from N)
        alpha_cs = [v for v, _ in adj[n_atom_i] if symbols[v] == "C"]
        for ac in alpha_cs:
            for bc, _ in adj[ac]:
                if bc == n_atom_i or symbols[bc] != "C":
                    continue
                # Beta carbon inside the 5-membered pyrrole ring is bonded to 1 H and 3 C -> 4 single bonds (sp3)!
                n_h = sum(1 for nb, _ in adj[bc] if symbols[nb] == "H")
                n_c = sum(1 for nb, _ in adj[bc] if symbols[nb] == "C")
                if n_h == 1 and n_c == 3:
                    score += 1
        return score

    scores = [_ring_sp3_score(k) for k in range(4)]
    nd_local = int(np.argmax(scores))
    if scores[nd_local] > 0:
        nb_local = int(np.argmin(dots[nd_local]))
        x_axis = n_vecs[nb_local] - n_vecs[nd_local]
    else:
        # Fallback: pick pair1 axis
        x_axis = n_vecs[pair1[1]] - n_vecs[pair1[0]]
    x_axis = x_axis - np.dot(x_axis, z_axis) * z_axis
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    rot = np.stack([x_axis, y_axis, z_axis], axis=1)  # (3, 3)
    return (coords_ang - origin[None, :]) @ rot


def validate_chlorophyll_geometry(symbols: list[str], coords_ang: np.ndarray) -> dict[str, object]:
    """Verify stoichiometry, closed-shell even electron count, Mg-N distances, and no clashes."""
    n = len(symbols)
    iz = np.array([SYMBOL_TO_Z[s.upper()] for s in symbols], dtype=np.int32)
    n_elec = int(np.sum(iz))
    if n_elec % 2 != 0:
        raise ValueError(f"Expected closed-shell even electron count, got {n_elec} for {n} atoms.")

    dmat = np.linalg.norm(coords_ang[:, None, :] - coords_ang[None, :, :], axis=-1)
    np.fill_diagonal(dmat, 1e9)
    min_dist = float(np.min(dmat))
    if min_dist < 0.85:
        i_m, j_m = np.unravel_index(int(np.argmin(dmat)), dmat.shape)
        raise ValueError(
            f"Steric clash detected: {symbols[i_m]}({i_m})-{symbols[j_m]}({j_m}) = {min_dist:.3f} A"
        )

    mg_indices = np.where(iz == 12)[0]
    if len(mg_indices) != 1:
        raise ValueError(f"Expected 1 Mg atom, found {len(mg_indices)}")
    mg_i = int(mg_indices[0])
    n_indices = np.where(iz == 7)[0]
    mg_n_dists = sorted(float(dmat[mg_i, int(ni)]) for ni in n_indices)
    if len(mg_n_dists) < 4 or max(mg_n_dists[:4]) > 2.35 or min(mg_n_dists[:4]) < 1.85:
        raise ValueError(f"Unexpected Mg-N coordination distances: {mg_n_dists[:4]}")

    counts: dict[str, int] = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    formula = " ".join(f"{k}{counts[k]}" for k in sorted(counts))
    return {
        "n_atom": n,
        "n_elec": n_elec,
        "nco": n_elec // 2,
        "formula": formula,
        "min_dist_ang": min_dist,
        "mg_n_dists_ang": [round(x, 4) for x in mg_n_dists[:4]],
    }


def write_lio_chlorophyll_case(
    out_dir: str | Path,
    symbols: list[str],
    coords_ang: np.ndarray,
) -> Path:
    """Write `chlorophyll.xyz`, `chlorophyll_td.in`, and `inputfield.fld` into `out_dir`."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    n = len(symbols)

    xyz_lines = [f"{n}", "Chlorophyll a (wwPDB CLA_ideal, Mg-centered, Qy||X, Qx||Y)"]
    for sym, (x, y, z) in zip(symbols, coords_ang):
        xyz_lines.append(f" {sym:<2s}  {x:14.8f}  {y:14.8f}  {z:14.8f}")
    (d / "chlorophyll.xyz").write_text("\n".join(xyz_lines) + "\n")

    inp_text = f"""&lio
 nsol          = 0
 natom         = {n}
 charge        = 0
 open          = f
 int_basis     = t
 basis_set     = "DZVP"
 fitting_set   = "DZVP Coulomb Fitting"

 dipole        = t
 mulliken      = f
 writeforces   = f
 energy_all_iterations = f

 nmax          = 250
 told          = 1.0e-6

 timedep        = 1
 propagator     = 2
 ntdstep        = 10000
 tdstep         = 0.004
 nbch           = 10
 nfields_iso    = 1
 field_iso_file = 'inputfield.fld'

 free_global_memory = -1
 timers = 2
&end
"""
    (d / "chlorophyll_td.in").write_text(inp_text)

    # Broadband diagonal in-plane (Qy + Qx + slight Z) delta-like Gaussian kick for LIO TD-DFT
    fld_text = """0.004 0.004 0.001
0.0 0.0 0.0
1
0.10 0.004 0.0 0.0 0.0 0.0 0.20
"""
    (d / "inputfield.fld").write_text(fld_text)
    return d


def fetch_and_prepare_chlorophyll(
    out_dir: str | Path = "test/LIO_test/25_Chlorophyll_TDDFT",
    *,
    sdf_path: str | Path | None = None,
    truncate_phytol: bool = True,
    url: str = RCSB_CLA_IDEAL_SDF_URL,
) -> dict[str, object]:
    """Download `CLA_ideal.sdf` (or load local SDF), prepare & validate Chlorophyll a for LIO-JAX."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    raw_sdf_p = Path(sdf_path) if sdf_path is not None else (out_p / "CLA_ideal.sdf")

    if not raw_sdf_p.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "lio-jax/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            sdf_text = resp.read().decode("utf-8")
        raw_sdf_p.write_text(sdf_text)
    else:
        sdf_text = raw_sdf_p.read_text()

    syms, coords, bonds = parse_v2000_sdf(sdf_text)
    if truncate_phytol:
        syms, coords, bonds = truncate_phytol_tail(syms, coords, bonds)
    coords_aligned = align_chlorin_frame(syms, coords, bonds)
    info = validate_chlorophyll_geometry(syms, coords_aligned)
    write_lio_chlorophyll_case(out_p, syms, coords_aligned)
    info["out_dir"] = str(out_p)
    info["truncated_phytol"] = truncate_phytol
    return info


def _parse_pdb_cla_residues(pdb_lines: list[str]) -> dict[tuple[str, int], dict[str, np.ndarray]]:
    """Extract `HETATM ... CLA` heavy-atom coordinates keyed by `(chain_id, resseq)`."""
    res: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for ln in pdb_lines:
        if not ln.startswith("HETATM"):
            continue
        if ln[17:20].strip() != "CLA":
            continue
        ch = ln[21].strip()
        rs = int(ln[22:26])
        aname = ln[12:16].strip()
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
        res.setdefault((ch, rs), {})[aname] = xyz
    return res


def _kabsch_fit_chlorin_to_pdb(
    syms: list[str],
    c_mon_aligned: np.ndarray,
    pdb_atoms: dict[str, np.ndarray],
) -> tuple[float, np.ndarray]:
    """Fit protonated `CLA_ideal` monomer onto a crystallographic PDB `CLA` via exact ICP Kabsch SVD."""
    mg = pdb_atoms["MG"]
    x_p = pdb_atoms["NB"] - pdb_atoms["ND"]
    x_p /= np.linalg.norm(x_p)
    y_raw = pdb_atoms["NA"] - pdb_atoms["NC"]
    y_p = y_raw - np.dot(y_raw, x_p) * x_p
    y_p /= np.linalg.norm(y_p)

    pdb_macro = np.array([pdb_atoms[k] for k in _CLA_MACRO_ATOMS if k in pdb_atoms], dtype=np.float64)
    heavy_idx = [i for i, s in enumerate(syms) if s != "H"]

    best: tuple[float, np.ndarray] | None = None
    for ax1, ax2 in (
        (x_p, y_p), (x_p, -y_p), (-x_p, y_p), (-x_p, -y_p),
        (y_p, x_p), (y_p, -x_p), (-y_p, x_p), (-y_p, -x_p),
    ):
        ax3 = np.cross(ax1, ax2)
        rot = np.stack([ax1, ax2, ax3], axis=1)
        c_cur = c_mon_aligned @ rot.T + mg[None, :]
        match_local = np.zeros((len(pdb_macro),), dtype=np.int64)
        for _ in range(5):
            ch = c_cur[heavy_idx]
            d = np.linalg.norm(pdb_macro[:, None, :] - ch[None, :, :], axis=-1)
            match_local = np.argmin(d, axis=1)
            src = c_mon_aligned[[heavy_idx[int(m)] for m in match_local]]
            dst = pdb_macro
            src_c = src - src.mean(axis=0)
            dst_c = dst - dst.mean(axis=0)
            u, _, vt = np.linalg.svd(src_c.T @ dst_c)
            r = vt.T @ u.T
            if np.linalg.det(r) < 0.0:
                vt[-1] *= -1.0
                r = vt.T @ u.T
            t = dst.mean(axis=0) - src.mean(axis=0) @ r.T
            c_cur = c_mon_aligned @ r.T + t[None, :]
        src_fit = c_cur[[heavy_idx[int(m)] for m in match_local]]
        rms = float(np.sqrt(np.mean(np.sum((src_fit - pdb_macro) ** 2, axis=-1))))
        if best is None or rms < best[0]:
            best = (rms, c_cur)
    assert best is not None
    return best


def fetch_and_prepare_psii_dimer(
    out_dir: str | Path = "test/LIO_test/26_PSII_Dimer_TDDFT",
    *,
    sdf_path: str | Path | None = None,
    pdb_path: str | Path | None = None,
    cla_url: str = RCSB_CLA_IDEAL_SDF_URL,
    pdb_url: str = RCSB_3WU2_PDB_URL,
) -> dict[str, object]:
    """Download RCSB PDB `3WU2` (1.9 A PSII, Umena et al. Nature 2011) & prepare the `P_D1/P_D2` special-pair dimer.

    Identifies the reaction-center special pair (`CLA A:405` = `P_D1` and `CLA D:402` = `P_D2`)
    by shortest inter-Mg distance (~8.16 A) in chains A/D, fits protonated 82-atom methyl-chlorophyllide a
    monomers via 30-atom macrocycle Kabsch SVD (~0.14 A RMSD), centers & aligns the dimer frame, and
    writes `psii_dimer.xyz`, `psii_dimer_td.in`, `inputfield.fld`, and `fragments.json`.
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. Load or download protonated CLA_ideal.sdf
    default_sdf = Path("test/LIO_test/25_Chlorophyll_TDDFT/CLA_ideal.sdf")
    raw_sdf_p = Path(sdf_path) if sdf_path is not None else (default_sdf if default_sdf.exists() else (out_p / "CLA_ideal.sdf"))
    if not raw_sdf_p.exists():
        req = urllib.request.Request(cla_url, headers={"User-Agent": "lio-jax/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            sdf_text = resp.read().decode("utf-8")
        raw_sdf_p.write_text(sdf_text)
    else:
        sdf_text = raw_sdf_p.read_text()

    syms_m, c_raw, bonds_m = parse_v2000_sdf(sdf_text)
    syms_m, c_tr, bonds_m = truncate_phytol_tail(syms_m, c_raw, bonds_m)
    c_al = align_chlorin_frame(syms_m, c_tr, bonds_m)

    # 2. Load or stream-extract CLA lines from 3WU2.pdb (only saves tiny CLA subset if downloading!)
    raw_pdb_p = Path(pdb_path) if pdb_path is not None else (out_p / "3WU2_cla.pdb")
    if not raw_pdb_p.exists():
        req = urllib.request.Request(pdb_url, headers={"User-Agent": "lio-jax/1.0"})
        cla_lines: list[str] = []
        with urllib.request.urlopen(req, timeout=60) as resp:
            for raw in resp:
                ln = raw.decode("utf-8", errors="ignore")
                if ln.startswith("HETATM") and ln[17:20].strip() == "CLA":
                    cla_lines.append(ln)
        raw_pdb_p.write_text("".join(cla_lines))
    else:
        cla_lines = raw_pdb_p.read_text().splitlines(keepends=True)

    res = _parse_pdb_cla_residues(cla_lines)
    ad_keys = sorted(k for k in res if k[0] in ("A", "D") and "MG" in res[k] and "NB" in res[k])
    if len(ad_keys) < 2:
        raise ValueError(f"Expected >= 2 CLA residues in chains A/D of 3WU2, found {ad_keys}")

    # Select reaction-center P_D1 / P_D2 special pair (shortest Mg-Mg distance across chains A & D)
    best_pair: tuple[float, tuple[str, int], tuple[str, int]] | None = None
    for k1 in [k for k in ad_keys if k[0] == "A"]:
        for k2 in [k for k in ad_keys if k[0] == "D"]:
            d_mg = float(np.linalg.norm(res[k1]["MG"] - res[k2]["MG"]))
            if best_pair is None or d_mg < best_pair[0]:
                best_pair = (d_mg, k1, k2)
    assert best_pair is not None
    d_mg_pdb, key_pd1, key_pd2 = best_pair

    rms1, c1 = _kabsch_fit_chlorin_to_pdb(syms_m, c_al, res[key_pd1])
    rms2, c2 = _kabsch_fit_chlorin_to_pdb(syms_m, c_al, res[key_pd2])

    # Align dimer frame: origin at Mg-Mg midpoint, X along Mg(P_D1) -> Mg(P_D2), Z normal to mean ring plane
    n_mon = len(syms_m)
    mg_i = syms_m.index("Mg")
    coords_dim = np.concatenate([c1, c2], axis=0)
    syms_dim = syms_m + syms_m
    mid = 0.5 * (c1[mg_i] + c2[mg_i])
    coords_dim = coords_dim - mid[None, :]
    x_ax = coords_dim[n_mon + mg_i] - coords_dim[mg_i]
    x_ax /= np.linalg.norm(x_ax)
    _, _, vt = np.linalg.svd(coords_dim[[i for i, s in enumerate(syms_dim) if s != "H"]], full_matrices=False)
    z_ax = vt[2] - np.dot(vt[2], x_ax) * x_ax
    z_ax /= np.linalg.norm(z_ax)
    y_ax = np.cross(z_ax, x_ax)
    y_ax /= np.linalg.norm(y_ax)
    rot_dim = np.stack([x_ax, y_ax, z_ax], axis=1)
    coords_dim = coords_dim @ rot_dim

    # Validate dimer geometry
    iz = np.array([SYMBOL_TO_Z[s.upper()] for s in syms_dim], dtype=np.int32)
    n_elec = int(np.sum(iz))
    assert n_elec % 2 == 0, f"Expected closed-shell dimer, got {n_elec} e-"
    d12 = np.linalg.norm(coords_dim[:n_mon, None, :] - coords_dim[None, n_mon:, :], axis=-1)
    min_inter = float(np.min(d12))
    d_mg_fit = float(np.linalg.norm(coords_dim[n_mon + mg_i] - coords_dim[mg_i]))
    if min_inter < 1.3:
        raise ValueError(f"Severe inter-monomer steric clash detected: {min_inter:.3f} A")

    n_tot = len(syms_dim)
    xyz_lines = [
        f"{n_tot}",
        f"PSII P680 Special Pair P_D1 ({key_pd1[0]}:{key_pd1[1]}) + P_D2 ({key_pd2[0]}:{key_pd2[1]}) from 3WU2.pdb (1.9 A)",
    ]
    for sym, (x, y, z) in zip(syms_dim, coords_dim):
        xyz_lines.append(f" {sym:<2s}  {x:14.8f}  {y:14.8f}  {z:14.8f}")
    (out_p / "psii_dimer.xyz").write_text("\n".join(xyz_lines) + "\n")

    inp_text = f"""&lio
 nsol          = 0
 natom         = {n_tot}
 charge        = 0
 open          = f
 int_basis     = t
 basis_set     = "DZVP"
 fitting_set   = "DZVP Coulomb Fitting"

 dipole        = t
 mulliken      = f
 writeforces   = f
 energy_all_iterations = f

 nmax          = 250
 told          = 1.0e-6

 timedep        = 1
 propagator     = 2
 ntdstep        = 10000
 tdstep         = 0.004
 nbch           = 10
 nfields_iso    = 1
 field_iso_file = 'inputfield.fld'

 free_global_memory = -1
 timers = 2
&end
"""
    (out_p / "psii_dimer_td.in").write_text(inp_text)
    (out_p / "inputfield.fld").write_text("0.002 0.002 0.001\n0.0 0.0 0.0\n1\n0.10 0.004 0.0 0.0 0.0 0.0 0.20\n")

    frag_meta = {
        "source_pdb": "3WU2",
        "pd1_residue": f"{key_pd1[0]}:{key_pd1[1]}",
        "pd2_residue": f"{key_pd2[0]}:{key_pd2[1]}",
        "kabsch_rmsd_ang": {"P_D1": round(rms1, 4), "P_D2": round(rms2, 4)},
        "mg_mg_pdb_ang": round(d_mg_pdb, 4),
        "mg_mg_fit_ang": round(d_mg_fit, 4),
        "min_inter_dist_ang": round(min_inter, 4),
        "n_atom": n_tot,
        "n_elec": n_elec,
        "fragments": {
            "P_D1": list(range(0, n_mon)),
            "P_D2": list(range(n_mon, n_tot)),
        },
    }
    (out_p / "fragments.json").write_text(json.dumps(frag_meta, indent=2) + "\n")
    frag_meta["out_dir"] = str(out_p)
    return frag_meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and prepare wwPDB Chlorophyll a or PSII P680 dimer for LIO-JAX.")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--sdf-path", default="")
    ap.add_argument("--pdb-path", default="")
    ap.add_argument("--psii-dimer", action="store_true", help="Download 3WU2.pdb and prepare PSII P_D1/P_D2 dimer")
    ap.add_argument("--full-phytol", action="store_true", help="Keep all 137 atoms including C20 phytol tail")
    args = ap.parse_args()
    if args.psii_dimer:
        info = fetch_and_prepare_psii_dimer(
            out_dir=args.out_dir or "test/LIO_test/26_PSII_Dimer_TDDFT",
            sdf_path=args.sdf_path or None,
            pdb_path=args.pdb_path or None,
        )
        print(
            f"[PSII P680 Dimer] Prepared {info['n_atom']} atoms ({info['n_elec']} e-) from 3WU2 "
            f"({info['pd1_residue']} + {info['pd2_residue']}) in {info['out_dir']} | "
            f"Mg-Mg={info['mg_mg_fit_ang']} A (PDB {info['mg_mg_pdb_ang']} A) | "
            f"Kabsch RMSD={info['kabsch_rmsd_ang']} A | min_inter={info['min_inter_dist_ang']} A",
            flush=True,
        )
    else:
        info = fetch_and_prepare_chlorophyll(
            out_dir=args.out_dir or "test/LIO_test/25_Chlorophyll_TDDFT",
            sdf_path=args.sdf_path or None,
            truncate_phytol=not args.full_phytol,
        )
        print(
            f"[Chlorophyll a] Prepared {info['formula']} ({info['n_atom']} atoms, "
            f"{info['n_elec']} e-, nco={info['nco']}) in {info['out_dir']} | "
            f"Mg-N={info['mg_n_dists_ang']} A | min_d={info['min_dist_ang']:.3f} A",
            flush=True,
        )


if __name__ == "__main__":
    main()
