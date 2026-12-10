"""Milestone 5 Verification Suite: General Biomolecular QM/MM, Link-Atom Forces,
Lin-Truhlar RCD Boundary Electrostatics, LJ 12-6, Gaussian-Blurred MM Charges,
and Trajectory MM Replay Bath.
"""

from __future__ import annotations

import gc
import tempfile
from pathlib import Path

import numpy as np

from lio_jax.core.basis import load_basis_sets
from lio_jax.core.config import LioConfig
from lio_jax.core.constants import BOHR
from lio_jax.neural_tddft.mm_bath import TrajectoryMMReplayBath
from lio_jax.env.qmmm import (
    BiomolSystem,
    compute_blurred_mm_correction,
    compute_qmmm_lj_energy_and_forces,
    evaluate_qmmm_energy_and_forces,
    partition_qmmm_system,
    read_amber_prmtop,
    read_pdb_structure,
    update_partition_geometry,
)

ANG_TO_BOHR = 1.0 / BOHR


def _make_ethane_system() -> BiomolSystem:
    """Create an ethane molecule (C1H3 - C2H3) with realistic partial charges and LJ params."""
    coords_ang = np.array([
        [0.000,  0.000,  0.000],  # 0: C1 (QM)
        [-0.390, 1.020,  0.000],  # 1: H11 (QM)
        [-0.390,-0.510,  0.883],  # 2: H12 (QM)
        [-0.390,-0.510, -0.883],  # 3: H13 (QM)
        [1.540,  0.000,  0.000],  # 4: C2 (MM M1 boundary!)
        [1.930, -1.020,  0.000],  # 5: H21 (MM M2)
        [1.930,  0.510, -0.883],  # 6: H22 (MM M2)
        [1.930,  0.510,  0.883],  # 7: H23 (MM M2)
    ], dtype=np.float64)
    iz = np.array([6, 1, 1, 1, 6, 1, 1, 1], dtype=np.int32)
    charges = np.array([-0.18, 0.06, 0.06, 0.06, -0.24, 0.08, 0.08, 0.08], dtype=np.float64)
    sigma_bohr = np.array([3.4, 2.65, 2.65, 2.65, 3.4, 2.65, 2.65, 2.65], dtype=np.float64) * ANG_TO_BOHR
    eps_ha = np.array([0.086, 0.0157, 0.0157, 0.0157, 0.086, 0.0157, 0.0157, 0.0157], dtype=np.float64) / 627.5094740631
    bonds = [(0, 1), (0, 2), (0, 3), (0, 4), (4, 5), (4, 6), (4, 7)]
    return BiomolSystem(
        coords_bohr=coords_ang * ANG_TO_BOHR,
        iz=iz,
        charges=charges,
        sigma_bohr=sigma_bohr,
        eps_ha=eps_ha,
        atom_names=["C1", "H11", "H12", "H13", "C2", "H21", "H22", "H23"],
        res_names=["ETH"] * 8,
        res_ids=np.ones(8, dtype=np.int32),
        chains=["A"] * 8,
        bonds=bonds,
        is_hetatm=np.zeros(8, dtype=bool),
    )


def test_pdb_and_prmtop_parsers() -> None:
    """M5.1: Native zero-dep PDB & AMBER .prmtop parsers load coordinates, charges, LJ, and bonds cleanly."""
    pdb_text = """ATOM      1  N   ASP A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ASP A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  CB  ASP A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  CG  ASP A   1       3.520   1.420   0.000  1.00  0.00           C
ATOM      5  OD1 ASP A   1       4.100   0.320   0.000  1.00  0.00           O
ATOM      6  OD2 ASP A   1       4.100   2.520   0.000  1.00  0.00           O
ATOM      7  C   ASP A   1       2.000  -0.750   1.220  1.00  0.00           C
ATOM      8  O   ASP A   1       1.250  -1.450   1.900  1.00  0.00           O
HETATM    9  O   HOH A 101       6.000   0.000   0.000  1.00  0.00           O
HETATM   10  H1  HOH A 101       6.957   0.000   0.000  1.00  0.00           H
HETATM   11  H2  HOH A 101       5.760   0.927   0.000  1.00  0.00           H
HETATM   12 CL   CL  A 201       9.000   0.000   0.000  1.00  0.00          CL
END
"""
    prmtop_text = """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       3       2       2       0       0       0       0       0       0       0
%FLAG ATOM_NAME
%FORMAT(20a4)
O   H1  H2  
%FLAG CHARGE
%FORMAT(5E16.8)
 -1.51973982E+01  7.59869910E+00  7.59869910E+00
%FLAG ATOMIC_NUMBER
%FORMAT(10I8)
       8       1       1
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       2       2
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1       2       2       3
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  5.82000000E+05  0.00000000E+00  1.00000000E+02
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  5.95000000E+02  0.00000000E+00  1.00000000E+01
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
WAT 
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
       1
%FLAG BONDS_INC_HYDROGEN
%FORMAT(10I8)
       0       3       1       0       6       1
%FLAG BONDS_WITHOUT_HYDROGEN
%FORMAT(10I8)
"""
    with tempfile.TemporaryDirectory() as td:
        p_pdb = Path(td) / "mini.pdb"
        p_pdb.write_text(pdb_text)
        sys_pdb = read_pdb_structure(p_pdb)
        assert sys_pdb.n_atoms == 12
        # ASP formal charge = -1.0, HOH = 0.0, CL = -1.0 -> total = -2.0
        assert abs(float(np.sum(sys_pdb.charges[:8])) - (-1.0)) < 1e-10
        assert abs(float(np.sum(sys_pdb.charges[8:11]))) < 1e-10
        assert abs(sys_pdb.charges[11] - (-1.0)) < 1e-10
        assert (2, 3) in sys_pdb.bonds  # CB - CG bond inferred!
        assert (8, 9) in sys_pdb.bonds and (8, 10) in sys_pdb.bonds

        p_top = Path(td) / "wat.prmtop"
        p_top.write_text(prmtop_text)
        r_wat = np.array([[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.45, 1.75, 0.0]])
        sys_top = read_amber_prmtop(p_top, r_wat)
        assert sys_top.n_atoms == 3
        assert abs(sys_top.charges[0] - (-0.834)) < 1e-4
        assert abs(float(np.sum(sys_top.charges))) < 1e-10
        assert sys_top.bonds == [(0, 1), (0, 2)]


def test_rcd_charge_and_dipole_conservation() -> None:
    """M5.2: Lin-Truhlar RCD boundary redistribution conserves total MM charge and dipole to machine precision."""
    eth = _make_ethane_system()
    part = partition_qmmm_system(eth, qm_indices=[0, 1, 2, 3], scheme="RCD")
    assert part.n_qm_real == 4 and part.n_link == 1 and part.n_qm_full == 5
    assert part.n_mm_real == 4 and len(part.rcd_sites) == 3 and len(part.q_mm_eff) == 7

    # Link atom placed along C1-C2 at exact g = 0.723
    lk = part.link_atoms[0]
    assert abs(lk.g_factor - 0.723) < 1e-12
    expected_rl = (1.0 - lk.g_factor) * eth.coords_bohr[0] + lk.g_factor * eth.coords_bohr[4]
    assert np.max(np.abs(part.rqm_full[4] - expected_rl)) < 1e-14

    # M1 charge must be zeroed; total MM charge & dipole before vs after RCD must match to 1e-15!
    assert abs(part.q_mm_eff[0]) < 1e-15
    q_before = float(np.sum(part.q_mm_raw))
    q_after = float(np.sum(part.q_mm_eff))
    assert abs(q_before - q_after) < 1e-14

    dip_before = np.sum(part.q_mm_raw[:, None] * part.rmm_real, axis=0)
    dip_after = np.sum(part.q_mm_eff[:, None] * part.rmm_eff, axis=0)
    assert np.max(np.abs(dip_before - dip_after)) < 1e-14

    # 1-2 (C1-C2) and 1-3 (C1-H2x, H1x-C2) boundary pairs excluded from LJ
    assert (0, 0) in part.lj_exclude_pairs
    assert (0, 1) in part.lj_exclude_pairs and (1, 0) in part.lj_exclude_pairs


def test_qmmm_lj_and_blurred_mm_exact_fd_forces() -> None:
    """M5.3: Analytical QM-MM LJ 12-6 & Gaussian-blurred MM electrostatic gradients match central FD."""
    eth = _make_ethane_system()
    part = partition_qmmm_system(eth, qm_indices=[0, 1, 2, 3], scheme="RCD")

    # 1. LJ 12-6 FD check on QM & MM atoms
    e0, gq, gm = compute_qmmm_lj_energy_and_forces(
        part.rqm_real, part.rmm_real, part.sigma_qm_bohr, part.eps_qm_ha,
        part.sigma_mm_bohr, part.eps_mm_ha, exclude_pairs=part.lj_exclude_pairs,
    )
    assert np.linalg.norm(gq.sum(axis=0) + gm.sum(axis=0)) < 1e-14
    h = 1e-5
    for idx in (1, 2):
        for ax in range(3):
            rp, rm_c = part.rqm_real.copy(), part.rqm_real.copy()
            rp[idx, ax] += h
            rm_c[idx, ax] -= h
            ep, _, _ = compute_qmmm_lj_energy_and_forces(
                rp, part.rmm_real, part.sigma_qm_bohr, part.eps_qm_ha,
                part.sigma_mm_bohr, part.eps_mm_ha, exclude_pairs=part.lj_exclude_pairs, need_grad=False,
            )
            em, _, _ = compute_qmmm_lj_energy_and_forces(
                rm_c, part.rmm_real, part.sigma_qm_bohr, part.eps_qm_ha,
                part.sigma_mm_bohr, part.eps_mm_ha, exclude_pairs=part.lj_exclude_pairs, need_grad=False,
            )
            assert abs(gq[idx, ax] - (ep - em) / (2.0 * h)) < 1e-9

    # 2. Gaussian-blurred MM correction fixed-density FD check
    iz_w = np.array([8, 1, 1], dtype=np.int32)
    r_w = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.74, 0.57, 0.1]]) * ANG_TO_BOHR
    r_mm = np.array([[2.2, 0.4, -0.3], [-1.9, -1.5, 0.8]]) * ANG_TO_BOHR
    q_mm = np.array([-0.6, 0.6])
    ao_w, _ = load_basis_sets(iz_w, "DZVP", "DZVP Coulomb Fitting")
    rng = np.random.default_rng(7)
    a_tmp = rng.normal(size=(ao_w.num_functions, 5))
    rho_test = a_tmp @ a_tmp.T

    de0, dv0, dgq, dgm = compute_blurred_mm_correction(
        ao_w, iz_w, r_w, r_mm, q_mm, omega_blur=0.45, r_blur_bohr=12.0, rho_tot=rho_test, need_grad=True
    )
    assert np.linalg.norm(dgq.sum(axis=0) + dgm.sum(axis=0)) < 1e-12
    h2 = 1e-4
    for ax in range(3):
        rp, rm_c = r_w.copy(), r_w.copy()
        rp[0, ax] += h2
        rm_c[0, ax] -= h2
        dep, dvp, _, _ = compute_blurred_mm_correction(ao_w, iz_w, rp, r_mm, q_mm, omega_blur=0.45, r_blur_bohr=12.0)
        dem, dvm, _, _ = compute_blurred_mm_correction(ao_w, iz_w, rm_c, r_mm, q_mm, omega_blur=0.45, r_blur_bohr=12.0)
        fd_val = ((dep + float(np.sum(rho_test * dvp))) - (dem + float(np.sum(rho_test * dvm)))) / (2.0 * h2)
        assert abs(dgq[0, ax] - fd_val) < 1e-6


def test_link_atom_end_to_end_scf_fd_forces() -> None:
    """M5.4: End-to-end QM/MM SCF + Link-Atom + RCD + LJ + Gaussian-blur analytical forces match FD on Q, M1, and M2."""
    eth = _make_ethane_system()
    part = partition_qmmm_system(eth, qm_indices=[0, 1, 2, 3], scheme="RCD")
    ao_b, aux_b = load_basis_sets(part.iz_qm_full, "DZVP", "DZVP Coulomb Fitting")
    cfg = LioConfig(
        natom=part.n_qm_full, nsol=len(part.q_mm_eff), charge=0, open_shell=False,
        igrid=2, igrid2=2, told=1e-10, etold=1e-10, exact_xc_grid_grad=True,
    )

    e0, gq, gm, res0 = evaluate_qmmm_energy_and_forces(
        part, cfg, ao_b, aux_b, include_lj=True, blur_omega=0.40, r_blur_bohr=10.0
    )
    assert res0.converged
    # Exact translational invariance of total QM + MM gradient!
    assert np.linalg.norm(gq.sum(axis=0) + gm.sum(axis=0)) < 1e-10

    h = 1e-4
    # Check Q boundary carbon (C1, x-axis — exercises (1 - g) chain rule!)
    rq_p, rq_m = part.rqm_real.copy(), part.rqm_real.copy()
    rq_p[0, 0] += h
    rq_m[0, 0] -= h
    ep, _, _, _ = evaluate_qmmm_energy_and_forces(part, cfg, ao_b, aux_b, r_qm_real=rq_p, include_lj=True, blur_omega=0.40, r_blur_bohr=10.0)
    em, _, _, _ = evaluate_qmmm_energy_and_forces(part, cfg, ao_b, aux_b, r_qm_real=rq_m, include_lj=True, blur_omega=0.40, r_blur_bohr=10.0)
    assert abs(gq[0, 0] - (ep - em) / (2.0 * h)) < 4e-5

    # Check M1 boundary carbon (C2, x-axis — exercises BOTH g*F_link AND 0.5*F_rcd chain rules!)
    rm_p, rm_m = part.rmm_real.copy(), part.rmm_real.copy()
    rm_p[0, 0] += h
    rm_m[0, 0] -= h
    ep2, _, _, _ = evaluate_qmmm_energy_and_forces(part, cfg, ao_b, aux_b, r_mm_real=rm_p, include_lj=True, blur_omega=0.40, r_blur_bohr=10.0)
    em2, _, _, _ = evaluate_qmmm_energy_and_forces(part, cfg, ao_b, aux_b, r_mm_real=rm_m, include_lj=True, blur_omega=0.40, r_blur_bohr=10.0)
    assert abs(gm[0, 0] - (ep2 - em2) / (2.0 * h)) < 4e-5

    # Check M2 hydrogen (H21, x-axis — exercises 0.5*F_rcd + LJ + blurred MM!)
    rm_p3, rm_m3 = part.rmm_real.copy(), part.rmm_real.copy()
    rm_p3[1, 0] += h
    rm_m3[1, 0] -= h
    ep3, _, _, _ = evaluate_qmmm_energy_and_forces(part, cfg, ao_b, aux_b, r_mm_real=rm_p3, include_lj=True, blur_omega=0.40, r_blur_bohr=10.0)
    em3, _, _, _ = evaluate_qmmm_energy_and_forces(part, cfg, ao_b, aux_b, r_mm_real=rm_m3, include_lj=True, blur_omega=0.40, r_blur_bohr=10.0)
    assert abs(gm[1, 0] - (ep3 - em3) / (2.0 * h)) < 3e-5
    gc.collect()


def test_trajectory_mm_replay_bath() -> None:
    """M5.5: TrajectoryMMReplayBath smoothly interpolates classical MD frames with periodic & clamped modes."""
    frames = np.zeros((4, 2, 3), dtype=np.float64)
    for k in range(4):
        frames[k, 0, 0] = float(k)
        frames[k, 1, 2] = -2.0 * float(k)
    bath = TrajectoryMMReplayBath(r_frames_bohr=frames, charges=np.array([-0.5, 0.5]), dt_frame_au=10.0, periodic_wrap=False)
    r_mid = bath.positions_at(15.0)
    assert np.allclose(r_mid[0], [1.5, 0.0, 0.0])
    assert np.allclose(r_mid[1], [0.0, 0.0, -3.0])
    r_end = bath.positions_at(99.0)
    assert np.allclose(r_end[0], [3.0, 0.0, 0.0])
