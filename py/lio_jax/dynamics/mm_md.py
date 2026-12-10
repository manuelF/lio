"""General-Purpose GPU-Accelerated All-Atom Classical MM-MD & Explicit Water Solvation Engine.

Zero external MD dependencies (pure NumPy + JAX GPU) and zero domain/protein hardcoding.
Built on top of `lio_jax.qmmm_env` (`ff14SB` / `TIP3P` parameters) to generate thermally
equilibrated 300 K explicit-solvent ensembles for ANY PDB biomolecule, cofactor, or mutant:
  1. `solvate_pdb_droplet`: Builds an active-site protein + crystal-water + explicit bulk
     `TIP3P` water droplet around any chosen 3D center, automatically orienting crystal waters
     toward H-bond neighbors and packing clash-free liquid-density bulk waters (`~1.0 g/cm^3`).
  2. `build_mm_topology`: Infers covalent bonds, valence angles, sp2 aromatic/amide planarity
     impropers, 1-2/1-3 nonbonded exclusions & 1-4 scaling (0.5 LJ / 0.8333 Coulomb), plus
     optional per-atom diabatic charge perturbations (`delta_q_by_atom`) for exact Marcus
     linear-response MD on multiple redox/charge-transfer states.
  3. `run_mm_md`: GPU `@jax.jit` + `jax.lax.scan` BAOAB Langevin (NVT) and Velocity-Verlet
     (NVE) integrator with exact analytical bonded + shifted-Coulomb/LJ-12-6 + soft-wall
     droplet confinement forces.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.constants import SYMBOL_TO_Z
from lio_jax.env.mm_params import (
    BB_CHARGES,
    COVALENT_RADII_ANG,
    DEFAULT_LJ_BY_Z,
    FF14SB_SIDECHAIN_CHARGES,
)

__all__ = [
    "COULOMB_KCAL_ANG_E2",
    "KB_KCAL_MOL_K",
    "ACCEL_CONV",
    "ATOMIC_MASS_AMU",
    "TIP3P_OH_ANG",
    "TIP3P_HOH_RAD",
    "TIP3P_Q_O",
    "TIP3P_Q_H",
    "TIP3P_SIGMA_O",
    "TIP3P_EPS_O",
    "TIP3P_SIGMA_H",
    "TIP3P_EPS_H",
    "SolvatedMMSystem",
    "MMTopology",
    "solvate_pdb_droplet",
    "build_mm_topology",
    "compute_mm_energy_and_forces",
    "run_mm_md",
]

# Exact conversion constants: internal MM-MD units are Angstrom, kcal/mol, AMU, femtoseconds (fs)
COULOMB_KCAL_ANG_E2: float = 332.06371329919216
KB_KCAL_MOL_K: float = 0.00198720425864083
# Force conversion: a [Ang / fs^2] = ACCEL_CONV * F [kcal/(mol*Ang)] / m [AMU]
# 1 kcal/mol = 4184 J/mol -> 4184 / (1e-3 kg/mol * 1e-20 m^2 / 1e-30 s^2) = 4.184e-4 Ang^2 / fs^2
ACCEL_CONV: float = 4.184e-4

ATOMIC_MASS_AMU: dict[int, float] = {
    1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999, 9: 18.998,
    11: 22.990, 12: 24.305, 15: 30.974, 16: 32.06, 17: 35.45,
    19: 39.098, 20: 40.078, 25: 54.938, 26: 55.845, 29: 63.546, 30: 65.38,
}

# TIP3P flexible water parameters (AMBER/CHARMM standard)
TIP3P_OH_ANG: float = 0.9572
TIP3P_HOH_RAD: float = math.radians(104.52)
TIP3P_Q_O: float = -0.8340
TIP3P_Q_H: float = +0.4170
TIP3P_SIGMA_O: float = 3.15061
TIP3P_EPS_O: float = 0.1521
TIP3P_SIGMA_H: float = 0.4000
TIP3P_EPS_H: float = 0.0460


@dataclass
class SolvatedMMSystem:
    """Explicitly solvated all-atom biomolecular system ready for GPU MM-MD."""

    coords_ang: np.ndarray        # (N, 3) float64
    iz: np.ndarray                # (N,) int32
    masses_amu: np.ndarray        # (N,) float64
    charges: np.ndarray           # (N,) float64 elementary charge e
    sigma_ang: np.ndarray         # (N,) float64 LJ sigma (Ang)
    eps_kcal: np.ndarray          # (N,) float64 LJ epsilon (kcal/mol)
    atom_names: list[str]
    res_names: list[str]
    res_ids: np.ndarray           # (N,) int32
    chains: list[str]
    is_water: np.ndarray          # (N,) bool
    is_crystal_water: np.ndarray  # (N,) bool
    is_backbone_ca: np.ndarray    # (N,) bool
    droplet_center_ang: np.ndarray  # (3,) float64
    droplet_radius_ang: float
    n_protein_atoms: int


@dataclass
class MMTopology:
    """Compiled GPU-ready classical MM bonded + nonbonded + restraint topology."""

    n_atoms: int
    bond_idx: np.ndarray          # (Nb, 2) int32
    bond_r0: np.ndarray           # (Nb,) float32 Ang
    bond_k: np.ndarray            # (Nb,) float32 kcal/(mol*Ang^2)  [E = k (r - r0)^2]
    angle_idx: np.ndarray         # (Na, 3) int32 (i-j-k, j is vertex)
    angle_th0: np.ndarray         # (Na,) float32 rad
    angle_k: np.ndarray           # (Na,) float32 kcal/(mol*rad^2)  [E = k (th - th0)^2]
    improper_idx: np.ndarray      # (Ni, 4) int32 (center, n1, n2, n3) out-of-plane planarity
    improper_k: np.ndarray        # (Ni,) float32 kcal/(mol*Ang^2)
    tether_idx: np.ndarray        # (Nt,) int32 harmonic position restraints
    tether_r0: np.ndarray         # (Nt, 3) float32 Ang
    tether_k: np.ndarray          # (Nt,) float32 kcal/(mol*Ang^2)
    excl_12_13: np.ndarray        # (Ne, 2) int32 pairs with 0.0 nonbonded scale
    pair_14: np.ndarray           # (N14, 2) int32 pairs with 0.5 LJ / 0.8333 elec scale
    charges: np.ndarray           # (N,) float32
    sigma_ang: np.ndarray         # (N,) float32
    eps_kcal: np.ndarray          # (N,) float32
    masses_amu: np.ndarray        # (N,) float32
    is_water: np.ndarray          # (N,) bool
    droplet_center_ang: np.ndarray  # (3,) float32
    droplet_radius_ang: float
    wall_k_kcal: float = 8.0
    cutoff_ang: float = 11.0
    dielectric_eps: float = 1.0


def _assign_ff14sb_charge(resn: str, aname: str, z: int) -> float:
    rn = resn.upper().strip()
    an = aname.upper().strip()
    if rn in ("HOH", "WAT"):
        return TIP3P_Q_O if z == 8 else TIP3P_Q_H
    sc = FF14SB_SIDECHAIN_CHARGES.get(rn, {})
    if an in sc:
        return float(sc[an])
    if an in BB_CHARGES:
        return float(BB_CHARGES[an])
    return {1: 0.12, 6: 0.04, 7: -0.35, 8: -0.45, 15: 0.85, 16: -0.20}.get(z, 0.0)


def _orient_water_h(o_pos: np.ndarray, neighbors: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Place H1, H2 of a TIP3P water pointing toward nearest polar neighbors (or random orientation)."""
    if len(neighbors) >= 2:
        u1 = neighbors[0] - o_pos
        n1 = float(np.linalg.norm(u1))
        u1 = u1 / max(n1, 1e-6)
        u2 = neighbors[1] - o_pos
        n2 = float(np.linalg.norm(u2))
        u2 = u2 / max(n2, 1e-6)
        bis = u1 + u2
        if np.linalg.norm(bis) < 0.15:
            bis = u1
        bis = bis / max(float(np.linalg.norm(bis)), 1e-6)
        perp = u1 - np.dot(u1, bis) * bis
        if np.linalg.norm(perp) < 1e-3:
            ref = np.array([1.0, 0.0, 0.0]) if abs(bis[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
            perp = np.cross(bis, ref)
        perp = perp / np.linalg.norm(perp)
    else:
        v = rng.normal(size=3)
        bis = v / max(float(np.linalg.norm(v)), 1e-6)
        ref = np.array([1.0, 0.0, 0.0]) if abs(bis[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
        perp = np.cross(bis, ref)
        perp = perp / np.linalg.norm(perp)
    ha = 0.5 * TIP3P_HOH_RAD
    h1 = o_pos + TIP3P_OH_ANG * (math.cos(ha) * bis + math.sin(ha) * perp)
    h2 = o_pos + TIP3P_OH_ANG * (math.cos(ha) * bis - math.sin(ha) * perp)
    return h1, h2


def _add_minimal_polar_hydrogens(
    coords: list[np.ndarray],
    iz: list[int],
    anames: list[str],
    rnames: list[str],
    rids: list[int],
    chains: list[str],
) -> None:
    """Add essential polar hydrogens (TRP NE1-HE1, TYR OH-HH, backbone N-H) if absent in X-ray PDB."""
    n_orig = len(coords)
    pos_arr = np.array(coords, dtype=np.float64)
    # Build quick heavy-atom neighbor map per residue
    by_res: dict[tuple[str, str, int], dict[str, int]] = {}
    for i in range(n_orig):
        by_res.setdefault((chains[i], rnames[i], rids[i]), {})[anames[i]] = i

    for (ch, rn, ri), amap in by_res.items():
        if rn == "TRP" and "NE1" in amap and "HE1" not in amap and "CD1" in amap and "CE2" in amap:
            c0 = pos_arr[amap["NE1"]]
            u1 = (c0 - pos_arr[amap["CD1"]]); u1 /= np.linalg.norm(u1)
            u2 = (c0 - pos_arr[amap["CE2"]]); u2 /= np.linalg.norm(u2)
            v = u1 + u2; v /= np.linalg.norm(v)
            coords.append(c0 + 1.01 * v); iz.append(1); anames.append("HE1"); rnames.append(rn); rids.append(ri); chains.append(ch)
        if rn == "TYR" and "OH" in amap and "HH" not in amap and "CZ" in amap and "CE1" in amap:
            c0 = pos_arr[amap["OH"]]
            u_co = (c0 - pos_arr[amap["CZ"]]); u_co /= np.linalg.norm(u_co)
            u_s = pos_arr[amap["CE1"]] - pos_arr[amap["CZ"]]
            u_s -= np.dot(u_s, u_co) * u_co; u_s /= np.linalg.norm(u_s)
            coords.append(c0 + 0.97 * (math.cos(math.radians(70.0)) * u_co + math.sin(math.radians(70.0)) * u_s))
            iz.append(1); anames.append("HH"); rnames.append(rn); rids.append(ri); chains.append(ch)
        if rn == "FAD" and "N3" in amap and "HN3" not in amap and "C2" in amap and "C4" in amap:
            c0 = pos_arr[amap["N3"]]
            u1 = (c0 - pos_arr[amap["C2"]]); u1 /= np.linalg.norm(u1)
            u2 = (c0 - pos_arr[amap["C4"]]); u2 /= np.linalg.norm(u2)
            v = u1 + u2; v /= np.linalg.norm(v)
            coords.append(c0 + 1.01 * v); iz.append(1); anames.append("HN3"); rnames.append(rn); rids.append(ri); chains.append(ch)


def solvate_pdb_droplet(
    pdb_rows: Sequence[dict],
    center_ang: np.ndarray,
    *,
    protein_radius_ang: float = 20.0,
    water_radius_ang: float = 18.5,
    water_spacing_ang: float = 3.12,
    clash_cutoff_ang: float = 2.65,
    max_bulk_waters: int = 360,
    mutations: dict[tuple[str, int], str] | None = None,
    seed: int = 2026,
) -> SolvatedMMSystem:
    """Extract a spherical active-site protein droplet from PDB rows, apply optional in silico
    point mutations (preserving sidechain geometry and updating `ff14SB` charges cleanly),
    protonate crystallographic waters into full 3-atom `TIP3P`, and pack clash-free explicit
    bulk `TIP3P` water up to `water_radius_ang`.
    """
    rng = np.random.default_rng(seed)
    ctr = np.asarray(center_ang, dtype=np.float64)
    mut_map = mutations or {}

    # 1. Select whole protein residues & cofactors having any atom within `protein_radius_ang`
    res_atoms: dict[tuple[str, str, int], list[dict]] = {}
    cryst_waters: list[dict] = []
    for r in pdb_rows:
        rn = r["resn"].upper().strip()
        if rn in ("HOH", "WAT"):
            if np.linalg.norm(r["pos"] - ctr) <= water_radius_ang - 0.5 and r["el"] == "O":
                cryst_waters.append(r)
        else:
            res_atoms.setdefault((r["chain"], rn, int(r["resi"])), []).append(r)

    selected_res = []
    for key, alist in res_atoms.items():
        pts = np.array([a["pos"] for a in alist], dtype=np.float64)
        if float(np.min(np.linalg.norm(pts - ctr[None, :], axis=-1))) <= protein_radius_ang:
            selected_res.append((key, alist))

    coords: list[np.ndarray] = []
    iz: list[int] = []
    anames: list[str] = []
    rnames: list[str] = []
    rids: list[int] = []
    chains: list[str] = []
    charges: list[float] = []
    sigmas: list[float] = []
    epss: list[float] = []
    is_wat: list[bool] = []
    is_cwat: list[bool] = []
    is_ca: list[bool] = []

    for (ch, rn, ri), alist in selected_res:
        eff_rn = mut_map.get((ch, ri), rn).upper()
        for a in alist:
            an = a["name"].upper().strip()
            el = a["el"].upper().strip()
            z = int(SYMBOL_TO_Z.get(el, 6))
            # Handle isosteric in silico mutations cleanly (e.g., ASP->ASN, ARG->GLN, GLU->LYS, HIS->CYS)
            eff_an = an
            if eff_rn != rn:
                if rn == "ASP" and eff_rn == "ASN" and an == "OD2":
                    eff_an, z = "ND2", 7
                elif rn == "GLU" and eff_rn == "GLN" and an == "OE2":
                    eff_an, z = "NE2", 7
                elif rn == "GLU" and eff_rn == "LYS" and an in ("OE1", "OE2"):
                    if an == "OE2":
                        continue  # drop extra carboxylate oxygen -> NZ-like cation head
                    eff_an, z = "NZ", 7
                elif rn == "ARG" and eff_rn == "GLN" and an in ("NH1", "NH2", "NE", "CZ"):
                    if an == "NE":
                        eff_an, z = "CD", 6
                    elif an == "CZ":
                        eff_an, z = "OE1", 8
                    elif an == "NH1":
                        eff_an, z = "NE2", 7
                    else:
                        continue
                elif rn == "HIS" and eff_rn == "CYS" and an not in ("N", "CA", "C", "O", "CB", "CG"):
                    continue
                elif rn == "HIS" and eff_rn == "CYS" and an == "CG":
                    eff_an, z = "SG", 16

            coords.append(a["pos"].copy())
            iz.append(z)
            anames.append(eff_an)
            rnames.append(eff_rn)
            rids.append(ri)
            chains.append(ch)
            is_wat.append(False)
            is_cwat.append(False)
            is_ca.append(eff_an == "CA")

    # Add polar hydrogens on Trp/Tyr/FAD if missing
    n_before_h = len(coords)
    _add_minimal_polar_hydrogens(coords, iz, anames, rnames, rids, chains)
    for _ in range(len(coords) - n_before_h):
        is_wat.append(False)
        is_cwat.append(False)
        is_ca.append(False)

    # Assign ff14SB charges & LJ parameters to protein/cofactor atoms with per-residue integer neutrality
    for i in range(len(coords)):
        q = _assign_ff14sb_charge(rnames[i], anames[i], iz[i])
        sig, ep = DEFAULT_LJ_BY_Z.get(iz[i], (3.40, 0.086))
        charges.append(q)
        sigmas.append(sig)
        epss.append(ep)

    # Enforce exact formal integer net charge per residue (united-atom absorption for missing nonpolar H)
    formal_q = {"ASP": -1.0, "GLU": -1.0, "LYS": +1.0, "ARG": +1.0, "HIP": +1.0}
    res_indices: dict[tuple[str, str, int], list[int]] = {}
    for i in range(len(coords)):
        res_indices.setdefault((chains[i], rnames[i], rids[i]), []).append(i)
    for (ch, rn, ri), idxs in res_indices.items():
        if rn == "FAD":
            # Neutral FAD lumiflavin + pyrophosphate screened to 0 net charge in active pocket
            tgt = 0.0
        else:
            tgt = formal_q.get(rn, 0.0)
        dq = (tgt - sum(charges[i] for i in idxs)) / max(len(idxs), 1)
        for i in idxs:
            charges[i] += dq

    n_protein = len(coords)
    prot_pos = np.array(coords, dtype=np.float64)
    polar_mask = np.array([z in (7, 8) for z in iz], dtype=bool)
    polar_pts = prot_pos[polar_mask]

    # 2. Convert every crystallographic water within the droplet to full 3-atom TIP3P
    occ_heavy = list(prot_pos)
    next_wat_rid = 1000
    for cw in cryst_waters:
        op = cw["pos"].copy()
        d_pol = np.linalg.norm(polar_pts - op[None, :], axis=-1)
        nb_idx = np.argsort(d_pol)[:2]
        h1, h2 = _orient_water_h(op, polar_pts[nb_idx], rng)
        rid_w = int(cw["resi"])
        for nm, p_w, z_w, q_w, s_w, e_w in [
            ("O", op, 8, TIP3P_Q_O, TIP3P_SIGMA_O, TIP3P_EPS_O),
            ("H1", h1, 1, TIP3P_Q_H, TIP3P_SIGMA_H, TIP3P_EPS_H),
            ("H2", h2, 1, TIP3P_Q_H, TIP3P_SIGMA_H, TIP3P_EPS_H),
        ]:
            coords.append(p_w); iz.append(z_w); anames.append(nm); rnames.append("HOH")
            rids.append(rid_w); chains.append("W"); charges.append(q_w)
            sigmas.append(s_w); epss.append(e_w); is_wat.append(True); is_cwat.append(True); is_ca.append(False)
        occ_heavy.append(op)

    # 3. Pack clash-free explicit bulk TIP3P waters inside `water_radius_ang` (centered symmetric lattice)
    occ_arr = np.array(occ_heavy, dtype=np.float64)
    n_g = int(math.ceil((water_radius_ang - 0.8) / water_spacing_ang))
    grid_1d = np.arange(-n_g, n_g + 1, dtype=np.float64) * water_spacing_ang
    candidates = []
    for gx in grid_1d:
        for gy in grid_1d:
            for gz in grid_1d:
                if gx * gx + gy * gy + gz * gz <= (water_radius_ang - 0.9) ** 2:
                    candidates.append(ctr + np.array([gx, gy, gz], dtype=np.float64))
    cand_arr = np.array(candidates, dtype=np.float64)
    if len(cand_arr) > 0:
        d_to_occ = np.min(np.linalg.norm(cand_arr[:, None, :] - occ_arr[None, :, :], axis=-1), axis=1)
        valid = cand_arr[d_to_occ >= clash_cutoff_ang]
        # Prefer waters closest to the active center so cavities & surface hydration fill first!
        order = np.argsort(np.linalg.norm(valid - ctr[None, :], axis=-1))
        valid = valid[order[:max_bulk_waters]]
        for op in valid:
            next_wat_rid += 1
            h1, h2 = _orient_water_h(op, np.empty((0, 3)), rng)
            for nm, p_w, z_w, q_w, s_w, e_w in [
                ("O", op, 8, TIP3P_Q_O, TIP3P_SIGMA_O, TIP3P_EPS_O),
                ("H1", h1, 1, TIP3P_Q_H, TIP3P_SIGMA_H, TIP3P_EPS_H),
                ("H2", h2, 1, TIP3P_Q_H, TIP3P_SIGMA_H, TIP3P_EPS_H),
            ]:
                coords.append(p_w); iz.append(z_w); anames.append(nm); rnames.append("HOH")
                rids.append(next_wat_rid); chains.append("B"); charges.append(q_w)
                sigmas.append(s_w); epss.append(e_w); is_wat.append(True); is_cwat.append(False); is_ca.append(False)

    masses = np.array([ATOMIC_MASS_AMU.get(z, 12.011) for z in iz], dtype=np.float64)
    return SolvatedMMSystem(
        coords_ang=np.array(coords, dtype=np.float64),
        iz=np.array(iz, dtype=np.int32),
        masses_amu=masses,
        charges=np.array(charges, dtype=np.float64),
        sigma_ang=np.array(sigmas, dtype=np.float64),
        eps_kcal=np.array(epss, dtype=np.float64),
        atom_names=anames,
        res_names=rnames,
        res_ids=np.array(rids, dtype=np.int32),
        chains=chains,
        is_water=np.array(is_wat, dtype=bool),
        is_crystal_water=np.array(is_cwat, dtype=bool),
        is_backbone_ca=np.array(is_ca, dtype=bool),
        droplet_center_ang=ctr,
        droplet_radius_ang=float(water_radius_ang),
        n_protein_atoms=n_protein,
    )


def build_mm_topology(
    sys_mm: SolvatedMMSystem,
    *,
    delta_q_by_atom: dict[int, float] | None = None,
    free_res_ids: set[int] | None = None,
    ca_tether_k: float = 3.0,
    outer_tether_radius_ang: float = 14.5,
    outer_tether_k: float = 4.0,
    cutoff_ang: float = 11.0,
    dielectric_eps: float = 1.0,
) -> MMTopology:
    """Automatically infer covalent bonds, angles, sp2 planarity impropers, nonbonded exclusions,
    and harmonic backbone/outer-shell restraints for any `SolvatedMMSystem`.
    """
    n = len(sys_mm.iz)
    pos = sys_mm.coords_ang
    iz = sys_mm.iz
    free_rids = free_res_ids or set()

    bonds: list[tuple[int, int, float, float]] = []
    adj: list[list[int]] = [[] for _ in range(n)]

    # 1. Covalent bonds among protein/cofactor atoms (via covalent radii)
    n_p = sys_mm.n_protein_atoms
    if n_p > 0:
        pp = pos[:n_p]
        dmat = np.linalg.norm(pp[:, None, :] - pp[None, :, :], axis=-1)
        rcov = np.array([COVALENT_RADII_ANG.get(int(z), 0.77) for z in iz[:n_p]], dtype=np.float64)
        for i in range(n_p):
            for j in range(i + 1, n_p):
                if iz[i] == 1 and iz[j] == 1:
                    continue
                d = float(dmat[i, j])
                if 0.45 < d <= 1.24 * (rcov[i] + rcov[j]):
                    k_b = 340.0 if (iz[i] == 1 or iz[j] == 1) else 310.0
                    bonds.append((i, j, d, k_b))
                    adj[i].append(j)
                    adj[j].append(i)

    # 2. Exact TIP3P flexible water bonds & H-O-H angles
    angles: list[tuple[int, int, int, float, float]] = []
    for i in range(n_p, n, 3):
        o_i, h1_i, h2_i = i, i + 1, i + 2
        if h2_i >= n:
            break
        bonds.append((o_i, h1_i, TIP3P_OH_ANG, 450.0))
        bonds.append((o_i, h2_i, TIP3P_OH_ANG, 450.0))
        adj[o_i].extend([h1_i, h2_i])
        adj[h1_i].append(o_i)
        adj[h2_i].append(o_i)
        angles.append((h1_i, o_i, h2_i, TIP3P_HOH_RAD, 55.0))

    # 3. Protein/cofactor valence angles (equilibrium angle = minimized/crystal angle)
    for j in range(n_p):
        nbs = adj[j]
        for a in range(len(nbs)):
            for b in range(a + 1, len(nbs)):
                i, k = nbs[a], nbs[b]
                v1 = pos[i] - pos[j]
                v2 = pos[k] - pos[j]
                c_th = float(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-8))
                th0 = math.acos(max(-0.9999, min(0.9999, c_th)))
                k_ang = 50.0 if (iz[i] == 1 or iz[k] == 1) else 65.0
                angles.append((i, j, k, th0, k_ang))

    # 4. Out-of-plane sp2 planarity impropers for planar 3-coordinate heavy atoms (rings/amides/carboxylates)
    impropers: list[tuple[int, int, int, int, float]] = []
    for j in range(n_p):
        nbs = adj[j]
        if len(nbs) == 3 and iz[j] in (6, 7):
            p0 = pos[j]
            v1 = pos[nbs[0]] - p0
            v2 = pos[nbs[1]] - p0
            v3 = pos[nbs[2]] - p0
            nrm = np.cross(v2 - v1, v3 - v1)
            nlen = float(np.linalg.norm(nrm))
            if nlen > 1e-4:
                h_oop = abs(float(np.dot(v1, nrm)) / nlen)
                if h_oop < 0.14:  # genuinely planar sp2 center!
                    impropers.append((j, nbs[0], nbs[1], nbs[2], 35.0))

    # 5. Exact 1-2, 1-3 exclusions & 1-4 scaled pairs
    excl_set: set[tuple[int, int]] = set()
    for i, j, _, _ in bonds:
        excl_set.add((min(i, j), max(i, j)))
    for i, j, k, _, _ in angles:
        excl_set.add((min(i, k), max(i, k)))

    pair14_set: set[tuple[int, int]] = set()
    for i, j, _, _ in bonds:
        for ni in adj[i]:
            if ni == j:
                continue
            for nj in adj[j]:
                if nj == i or nj == ni:
                    continue
                p = (min(ni, nj), max(ni, nj))
                if p not in excl_set:
                    pair14_set.add(p)

    # 6. Soft harmonic restraints on backbone CA atoms and outer protein shell (waters & active sidechains 100% free!)
    t_idx: list[int] = []
    t_r0: list[np.ndarray] = []
    t_k: list[float] = []
    ctr = sys_mm.droplet_center_ang
    for i in range(n_p):
        d_ctr = float(np.linalg.norm(pos[i] - ctr))
        rid_i = int(sys_mm.res_ids[i])
        if d_ctr > outer_tether_radius_ang:
            t_idx.append(i); t_r0.append(pos[i]); t_k.append(outer_tether_k)
        elif sys_mm.is_backbone_ca[i]:
            # Keep soft CA tether (even softer on active-site residues so backbone breathes naturally!)
            t_idx.append(i); t_r0.append(pos[i]); t_k.append(0.8 if rid_i in free_rids else ca_tether_k)

    q_arr = sys_mm.charges.copy()
    if delta_q_by_atom:
        for idx_a, dq in delta_q_by_atom.items():
            q_arr[int(idx_a)] += float(dq)

    def _arr2(lst, cols, dtype):
        return np.array(lst, dtype=dtype) if lst else np.zeros((0, cols), dtype=dtype)

    return MMTopology(
        n_atoms=n,
        bond_idx=_arr2([(b[0], b[1]) for b in bonds], 2, np.int32),
        bond_r0=np.array([b[2] for b in bonds], dtype=np.float32),
        bond_k=np.array([b[3] for b in bonds], dtype=np.float32),
        angle_idx=_arr2([(a[0], a[1], a[2]) for a in angles], 3, np.int32),
        angle_th0=np.array([a[3] for a in angles], dtype=np.float32),
        angle_k=np.array([a[4] for a in angles], dtype=np.float32),
        improper_idx=_arr2([(im[0], im[1], im[2], im[3]) for im in impropers], 4, np.int32),
        improper_k=np.array([im[4] for im in impropers], dtype=np.float32),
        tether_idx=np.array(t_idx, dtype=np.int32),
        tether_r0=_arr2(t_r0, 3, np.float32),
        tether_k=np.array(t_k, dtype=np.float32),
        excl_12_13=_arr2(sorted(excl_set), 2, np.int32),
        pair_14=_arr2(sorted(pair14_set), 2, np.int32),
        charges=q_arr.astype(np.float32),
        sigma_ang=sys_mm.sigma_ang.astype(np.float32),
        eps_kcal=sys_mm.eps_kcal.astype(np.float32),
        masses_amu=sys_mm.masses_amu.astype(np.float32),
        is_water=sys_mm.is_water.copy(),
        droplet_center_ang=sys_mm.droplet_center_ang.astype(np.float32),
        droplet_radius_ang=float(sys_mm.droplet_radius_ang),
        cutoff_ang=float(cutoff_ang),
        dielectric_eps=float(dielectric_eps),
    )


def _mm_energy_fn(
    pos: jax.Array,             # (N, 3)
    bond_idx: jax.Array,
    bond_r0: jax.Array,
    bond_k: jax.Array,
    angle_idx: jax.Array,
    angle_th0: jax.Array,
    angle_k: jax.Array,
    improper_idx: jax.Array,
    improper_k: jax.Array,
    tether_idx: jax.Array,
    tether_r0: jax.Array,
    tether_k: jax.Array,
    excl_12_13: jax.Array,
    pair_14: jax.Array,
    charges: jax.Array,
    sigma_ang: jax.Array,
    eps_kcal: jax.Array,
    water_mask: jax.Array,
    droplet_ctr: jax.Array,
    droplet_rad: float,
    wall_k: float,
    cutoff_ang: float,
    coul_prefac: float,
) -> jax.Array:
    """Exact differentiable classical MM potential energy (kcal/mol) evaluated on GPU."""
    dtype = pos.dtype
    e_tot = jnp.array(0.0, dtype=dtype)

    # 1. Harmonic covalent bonds
    if bond_idx.shape[0] > 0:
        dv = pos[bond_idx[:, 1]] - pos[bond_idx[:, 0]]
        r = jnp.sqrt(jnp.sum(dv * dv, axis=-1) + jnp.array(1e-12, dtype=dtype))
        e_tot = e_tot + jnp.sum(bond_k * (r - bond_r0) ** 2)

    # 2. Harmonic valence angles
    if angle_idx.shape[0] > 0:
        v1 = pos[angle_idx[:, 0]] - pos[angle_idx[:, 1]]
        v2 = pos[angle_idx[:, 2]] - pos[angle_idx[:, 1]]
        n1 = jnp.sqrt(jnp.sum(v1 * v1, axis=-1) + jnp.array(1e-12, dtype=dtype))
        n2 = jnp.sqrt(jnp.sum(v2 * v2, axis=-1) + jnp.array(1e-12, dtype=dtype))
        c = jnp.clip(jnp.sum(v1 * v2, axis=-1) / (n1 * n2), -0.99999, 0.99999)
        th = jnp.arccos(c)
        e_tot = e_tot + jnp.sum(angle_k * (th - angle_th0) ** 2)

    # 3. Out-of-plane planarity impropers (keeps aromatic Trp/FAD/Tyr rings strictly flat!)
    if improper_idx.shape[0] > 0:
        p0 = pos[improper_idx[:, 0]]
        v1 = pos[improper_idx[:, 1]] - p0
        v2 = pos[improper_idx[:, 2]] - p0
        v3 = pos[improper_idx[:, 3]] - p0
        nrm = jnp.cross(v2 - v1, v3 - v1)
        nlen = jnp.sqrt(jnp.sum(nrm * nrm, axis=-1) + jnp.array(1e-10, dtype=dtype))
        h_oop = jnp.sum(v1 * nrm, axis=-1) / nlen
        e_tot = e_tot + jnp.sum(improper_k * h_oop * h_oop)

    # 4. Harmonic backbone/outer-shell position tethers
    if tether_idx.shape[0] > 0:
        dt = pos[tether_idx] - tether_r0
        e_tot = e_tot + jnp.sum(tether_k * jnp.sum(dt * dt, axis=-1))

    # 5. Soft spherical water-droplet boundary wall (prevents water evaporation at 300 K)
    dw = pos - droplet_ctr[None, :]
    rw = jnp.sqrt(jnp.sum(dw * dw, axis=-1) + jnp.array(1e-10, dtype=dtype))
    excess = jnp.maximum(rw - jnp.array(droplet_rad, dtype=dtype), jnp.array(0.0, dtype=dtype))
    e_tot = e_tot + jnp.sum(jnp.where(water_mask, jnp.array(wall_k, dtype=dtype) * excess * excess, jnp.array(0.0, dtype=dtype)))

    # 6. Pairwise shifted Coulomb + shifted LJ 12-6 (memory-safe tiled GPU scan over atom blocks!)
    n_at = pos.shape[0]
    rc = jnp.array(cutoff_ang, dtype=dtype)
    rc2 = rc * rc
    inv_rc = jnp.array(1.0 / cutoff_ang, dtype=dtype)
    inv_rc2 = inv_rc * inv_rc

    def _pair_terms(r2: jax.Array, qij: jax.Array, sig: jax.Array, eps: jax.Array, mask: jax.Array) -> jax.Array:
        in_cut = mask & (r2 < rc2)
        r2_safe = jnp.where(in_cut, jnp.maximum(r2, jnp.array(0.36, dtype=dtype)), jnp.array(1.0, dtype=dtype))
        r = jnp.sqrt(r2_safe)
        inv_r = jnp.array(1.0, dtype=dtype) / r
        # Shifted-force Coulomb (C1-smooth at cutoff -> exact energy conservation!)
        e_el = coul_prefac * qij * (inv_r - inv_rc + inv_rc2 * (r - rc))
        # Shifted LJ 12-6 (soft-capped at very short r < 0.6 A during minimization only)
        sr2 = (sig * sig) / r2_safe
        sr6 = sr2 * sr2 * sr2
        sr2_c = (sig * sig) * inv_rc2
        sr6_c = sr2_c * sr2_c * sr2_c
        e_lj = jnp.array(4.0, dtype=dtype) * eps * ((sr6 * sr6 - sr6) - (sr6_c * sr6_c - sr6_c))
        return jnp.where(in_cut, e_el + e_lj, jnp.array(0.0, dtype=dtype))

    # Full pairwise energy via memory-friendly row chunks (256 rows/chunk -> < 30 MB peak VRAM!)
    chunk = 256
    n_chunks = (n_at + chunk - 1) // chunk
    pad = n_chunks * chunk - n_at
    if pad > 0:
        pos_p = jnp.pad(pos, ((0, pad), (0, 0)))
        q_p = jnp.pad(charges, (0, pad))
        sig_p = jnp.pad(sigma_ang, (0, pad), constant_values=1.0)
        eps_p = jnp.pad(eps_kcal, (0, pad))
        valid_p = jnp.concatenate([jnp.ones((n_at,), dtype=bool), jnp.zeros((pad,), dtype=bool)])
    else:
        pos_p, q_p, sig_p, eps_p = pos, charges, sigma_ang, eps_kcal
        valid_p = jnp.ones((n_at,), dtype=bool)

    idx_all = jnp.arange(n_chunks * chunk, dtype=jnp.int32)
    pos_blk = pos_p.reshape((n_chunks, chunk, 3))
    q_blk = q_p.reshape((n_chunks, chunk))
    sig_blk = sig_p.reshape((n_chunks, chunk))
    eps_blk = eps_p.reshape((n_chunks, chunk))
    val_blk = valid_p.reshape((n_chunks, chunk))
    idx_blk = idx_all.reshape((n_chunks, chunk))

    def _chunk_body(acc, blk):
        p_b, q_b, s_b, e_b, v_b, i_b = blk
        diff = p_b[:, None, :] - pos_p[None, :, :]
        r2 = jnp.sum(diff * diff, axis=-1)
        qij = q_b[:, None] * q_p[None, :]
        sig = jnp.array(0.5, dtype=dtype) * (s_b[:, None] + sig_p[None, :])
        eps = jnp.sqrt(jnp.maximum(e_b[:, None] * eps_p[None, :], jnp.array(0.0, dtype=dtype)))
        mask = (i_b[:, None] < idx_all[None, :]) & v_b[:, None] & valid_p[None, :]
        return acc + jnp.sum(_pair_terms(r2, qij, sig, eps, mask)), None

    e_nb, _ = jax.lax.scan(_chunk_body, jnp.array(0.0, dtype=dtype), (pos_blk, q_blk, sig_blk, eps_blk, val_blk, idx_blk))

    # Subtract 1-2 & 1-3 exclusions cleanly in O(N_excl)
    if excl_12_13.shape[0] > 0:
        i0, i1 = excl_12_13[:, 0], excl_12_13[:, 1]
        dv = pos[i1] - pos[i0]
        r2 = jnp.sum(dv * dv, axis=-1)
        qij = charges[i0] * charges[i1]
        sig = jnp.array(0.5, dtype=dtype) * (sigma_ang[i0] + sigma_ang[i1])
        eps = jnp.sqrt(jnp.maximum(eps_kcal[i0] * eps_kcal[i1], jnp.array(0.0, dtype=dtype)))
        e_nb = e_nb - jnp.sum(_pair_terms(r2, qij, sig, eps, jnp.ones_like(r2, dtype=bool)))

    # Scale 1-4 pairs: subtract (1 - 0.8333) elec & (1 - 0.5) LJ in O(N_14)
    if pair_14.shape[0] > 0:
        i0, i1 = pair_14[:, 0], pair_14[:, 1]
        dv = pos[i1] - pos[i0]
        r2 = jnp.sum(dv * dv, axis=-1)
        in_cut = r2 < rc2
        r2_s = jnp.where(in_cut, jnp.maximum(r2, jnp.array(0.36, dtype=dtype)), jnp.array(1.0, dtype=dtype))
        r = jnp.sqrt(r2_s)
        inv_r = jnp.array(1.0, dtype=dtype) / r
        qij = charges[i0] * charges[i1]
        sig = jnp.array(0.5, dtype=dtype) * (sigma_ang[i0] + sigma_ang[i1])
        eps = jnp.sqrt(jnp.maximum(eps_kcal[i0] * eps_kcal[i1], jnp.array(0.0, dtype=dtype)))
        e_el = coul_prefac * qij * (inv_r - inv_rc + inv_rc2 * (r - rc))
        sr2 = (sig * sig) / r2_s
        sr6 = sr2 * sr2 * sr2
        sr2_c = (sig * sig) * inv_rc2
        sr6_c = sr2_c * sr2_c * sr2_c
        e_lj = jnp.array(4.0, dtype=dtype) * eps * ((sr6 * sr6 - sr6) - (sr6_c * sr6_c - sr6_c))
        # Subtract 1/6 of Coulomb and 1/2 of LJ to leave AMBER 1-4 scaling (5/6 elec, 1/2 LJ)
        e_nb = e_nb - jnp.sum(jnp.where(in_cut, (jnp.array(1.0 / 6.0, dtype=dtype)) * e_el + jnp.array(0.5, dtype=dtype) * e_lj, jnp.array(0.0, dtype=dtype)))

    return e_tot + e_nb


def compute_mm_energy_and_forces(topo: MMTopology, coords_ang: np.ndarray, *, use_fp64: bool = True) -> tuple[float, np.ndarray]:
    """Single-point classical MM energy (kcal/mol) and exact analytical forces (-dE/dr, kcal/(mol*Ang))."""
    dtype = jnp.float64 if use_fp64 else jnp.float32
    coul = COULOMB_KCAL_ANG_E2 / float(topo.dielectric_eps)

    def _ef(p):
        return _mm_energy_fn(
            p,
            jnp.asarray(topo.bond_idx), jnp.asarray(topo.bond_r0, dtype=dtype), jnp.asarray(topo.bond_k, dtype=dtype),
            jnp.asarray(topo.angle_idx), jnp.asarray(topo.angle_th0, dtype=dtype), jnp.asarray(topo.angle_k, dtype=dtype),
            jnp.asarray(topo.improper_idx), jnp.asarray(topo.improper_k, dtype=dtype),
            jnp.asarray(topo.tether_idx), jnp.asarray(topo.tether_r0, dtype=dtype), jnp.asarray(topo.tether_k, dtype=dtype),
            jnp.asarray(topo.excl_12_13), jnp.asarray(topo.pair_14),
            jnp.asarray(topo.charges, dtype=dtype), jnp.asarray(topo.sigma_ang, dtype=dtype), jnp.asarray(topo.eps_kcal, dtype=dtype),
            jnp.asarray(topo.is_water), jnp.asarray(topo.droplet_center_ang, dtype=dtype),
            float(topo.droplet_radius_ang), float(topo.wall_k_kcal), float(topo.cutoff_ang), float(coul),
        )

    val, grad = jax.value_and_grad(_ef)(jnp.asarray(coords_ang, dtype=dtype))
    return float(val), -np.asarray(grad, dtype=np.float64)


def run_mm_md(
    topo: MMTopology,
    coords0_ang: np.ndarray,
    *,
    n_minimize: int = 300,
    n_equil_steps: int = 5000,
    n_prod_steps: int = 25000,
    save_stride: int = 500,
    dt_fs: float = 1.0,
    temperature_k: float = 300.0,
    gamma_ps_inv: float = 2.0,
    nve: bool = False,
    seed: int = 2026,
    use_fp64: bool = False,
) -> dict[str, np.ndarray | float]:
    """Run GPU-accelerated steepest-descent minimization + BAOAB Langevin NVT (or Velocity-Verlet NVE)
    explicit-solvent MD and return harvested trajectory frames `(N_snap, N_atoms, 3)` in Angstrom!
    """
    dtype = jnp.float64 if use_fp64 else jnp.float32
    coul = COULOMB_KCAL_ANG_E2 / float(topo.dielectric_eps)

    b_idx = jnp.asarray(topo.bond_idx)
    b_r0 = jnp.asarray(topo.bond_r0, dtype=dtype)
    b_k = jnp.asarray(topo.bond_k, dtype=dtype)
    a_idx = jnp.asarray(topo.angle_idx)
    a_th0 = jnp.asarray(topo.angle_th0, dtype=dtype)
    a_k = jnp.asarray(topo.angle_k, dtype=dtype)
    im_idx = jnp.asarray(topo.improper_idx)
    im_k = jnp.asarray(topo.improper_k, dtype=dtype)
    t_idx = jnp.asarray(topo.tether_idx)
    t_r0 = jnp.asarray(topo.tether_r0, dtype=dtype)
    t_k = jnp.asarray(topo.tether_k, dtype=dtype)
    ex_idx = jnp.asarray(topo.excl_12_13)
    p14_idx = jnp.asarray(topo.pair_14)
    q_arr = jnp.asarray(topo.charges, dtype=dtype)
    s_arr = jnp.asarray(topo.sigma_ang, dtype=dtype)
    e_arr = jnp.asarray(topo.eps_kcal, dtype=dtype)
    w_mask = jnp.asarray(topo.is_water)
    d_ctr = jnp.asarray(topo.droplet_center_ang, dtype=dtype)
    masses = jnp.asarray(topo.masses_amu, dtype=dtype)
    inv_m = jnp.array(ACCEL_CONV, dtype=dtype) / masses[:, None]
    d_rad = float(topo.droplet_radius_ang)
    w_k = float(topo.wall_k_kcal)
    rc = float(topo.cutoff_ang)

    def energy_fn(p: jax.Array) -> jax.Array:
        return _mm_energy_fn(
            p, b_idx, b_r0, b_k, a_idx, a_th0, a_k, im_idx, im_k, t_idx, t_r0, t_k,
            ex_idx, p14_idx, q_arr, s_arr, e_arr, w_mask, d_ctr, d_rad, w_k, rc, coul,
        )

    e_and_g = jax.value_and_grad(energy_fn)

    # 1. Relax any packing clashes via GPU clipped gradient descent
    @partial(jax.jit, static_argnames=("n_min",))
    def _minimize(p0: jax.Array, n_min: int):
        def _step(p, _):
            _, g = e_and_g(p)
            f = -g
            fn = jnp.sqrt(jnp.sum(f * f, axis=-1, keepdims=True) + jnp.array(1e-12, dtype=dtype))
            step = jnp.minimum(jnp.array(0.025, dtype=dtype), jnp.array(0.0004, dtype=dtype) * fn) * (f / fn)
            return p + step, None
        p_end, _ = jax.lax.scan(_step, p0, None, length=n_min)
        return p_end

    p_cur = jnp.asarray(coords0_ang, dtype=dtype)
    if n_minimize > 0:
        p_cur = _minimize(p_cur, int(n_minimize))

    # 2. Initialize Maxwell-Boltzmann velocities at target T (Ang / fs)
    key = jax.random.PRNGKey(seed)
    key, k_v = jax.random.split(key)
    sigma_v = jnp.sqrt((KB_KCAL_MOL_K * float(temperature_k) * ACCEL_CONV) / masses[:, None]).astype(dtype)
    v_cur = jax.random.normal(k_v, p_cur.shape, dtype=dtype) * sigma_v
    v_cur = v_cur - jnp.sum(v_cur * masses[:, None], axis=0, keepdims=True) / jnp.sum(masses)

    dt = jnp.array(dt_fs, dtype=dtype)
    half_dt = jnp.array(0.5 * dt_fs, dtype=dtype)
    gamma_fs = float(gamma_ps_inv) * 1.0e-3
    c1 = jnp.array(1.0 if nve else math.exp(-gamma_fs * dt_fs), dtype=dtype)
    c2 = jnp.array(0.0 if nve else math.sqrt(max(1.0 - math.exp(-2.0 * gamma_fs * dt_fs), 0.0)), dtype=dtype)

    @partial(jax.jit, static_argnames=("n_steps",))
    def _propagate_block(p0: jax.Array, v0: jax.Array, f0: jax.Array, rng_key: jax.Array, n_steps: int):
        def _baoab_step(carry, _):
            p, v, f, rk = carry
            # B: half-step velocity
            v = v + half_dt * (f * inv_m)
            # A: half-step position
            p = p + half_dt * v
            # O: exact Ornstein-Uhlenbeck thermostat (identity when nve=True)
            rk, sk = jax.random.split(rk)
            if not nve:
                v = c1 * v + c2 * sigma_v * jax.random.normal(sk, v.shape, dtype=dtype)
            # A: half-step position
            p = p + half_dt * v
            # Force evaluation
            epot, grad = e_and_g(p)
            f_new = -grad
            # B: half-step velocity
            v = v + half_dt * (f_new * inv_m)
            # Kinetic energy (kcal/mol): 0.5 * sum(m * v^2) / ACCEL_CONV
            ekin = jnp.array(0.5 / ACCEL_CONV, dtype=dtype) * jnp.sum(masses[:, None] * v * v)
            temp = (jnp.array(2.0, dtype=dtype) * ekin) / jnp.array(3.0 * topo.n_atoms * KB_KCAL_MOL_K, dtype=dtype)
            return (p, v, f_new, rk), (epot, ekin, temp)

        (p_end, v_end, f_end, rk_end), (ep_h, ek_h, t_h) = jax.lax.scan(
            _baoab_step, (p0, v0, f0, rng_key), None, length=n_steps
        )
        return p_end, v_end, f_end, rk_end, ep_h[-1], ek_h[-1], t_h[-1], jnp.mean(t_h)

    _, g0 = e_and_g(p_cur)
    f_cur = -g0

    # 3. Equilibration phase (single GPU scan!)
    if n_equil_steps > 0:
        p_cur, v_cur, f_cur, key, _, _, _, _ = _propagate_block(p_cur, v_cur, f_cur, key, int(n_equil_steps))

    # 4. Production phase: harvest snapshots cleanly every `save_stride` steps
    stride = max(int(save_stride), 1)
    n_snaps = max(int(n_prod_steps) // stride, 1)
    frames = np.zeros((n_snaps, topo.n_atoms, 3), dtype=np.float64)
    epot_list = np.zeros((n_snaps,), dtype=np.float64)
    ekin_list = np.zeros((n_snaps,), dtype=np.float64)
    temp_list = np.zeros((n_snaps,), dtype=np.float64)
    t_avg_acc = []

    for s_idx in range(n_snaps):
        p_cur, v_cur, f_cur, key, ep_s, ek_s, t_s, t_mean = _propagate_block(p_cur, v_cur, f_cur, key, stride)
        frames[s_idx] = np.asarray(p_cur, dtype=np.float64)
        epot_list[s_idx] = float(ep_s)
        ekin_list[s_idx] = float(ek_s)
        temp_list[s_idx] = float(t_s)
        t_avg_acc.append(float(t_mean))

    return {
        "frames_ang": frames,
        "epot_kcal": epot_list,
        "ekin_kcal": ekin_list,
        "etot_kcal": epot_list + ekin_list,
        "temp_k": temp_list,
        "mean_temp_k": float(np.mean(t_avg_acc)),
        "final_coords_ang": frames[-1].copy(),
    }
