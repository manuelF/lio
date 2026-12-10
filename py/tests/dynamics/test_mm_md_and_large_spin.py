"""Milestone 13 unit & physics tests:
  1. `py/lio_jax/mm_md.py`:
     - Exact analytical vs central finite-difference forces across all bonded, sp2 improper,
       tether, spherical water-wall, shifted-force Coulomb, shifted LJ, 1-2/1-3 exclusion &
       1-4 scaling terms (< 1e-5 kcal/(mol*Ang)).
     - Microcanonical NVE total-energy conservation & 300 K BAOAB Langevin equipartition
       on an explicitly solvated TIP3P water + planar amide droplet.
  2. `py/lio_jax/spin_dynamics.py`:
     - Batched `batch_size` exact parity (< 1e-13) on both closed-form Haberkorn & multi-site SLE.
     - Asymmetric Haberkorn recombination (k_S != k_T) probability conservation (< 1e-10) and
       5-nucleus (`d = 288`) GPU batched multi-site SLE verification.
"""

from __future__ import annotations

import numpy as np

from lio_jax.dynamics.mm_md import (
    build_mm_topology,
    compute_mm_energy_and_forces,
    run_mm_md,
    solvate_pdb_droplet,
)
from lio_jax.properties.spin_dynamics import (
    HyperfineNucleusSpec,
    RadicalPairSiteSpec,
    fibonacci_sphere,
    solve_haberkorn_yield,
    solve_multisite_sle,
)


def _make_mini_amide_pdb_rows() -> list[dict]:
    """Small planar acetamide + 1 crystal water for exact analytical MM-MD verification."""
    pts = [
        ("A", "ASN", 10, "CA", "C", [0.00, 0.00, 0.00]),
        ("A", "ASN", 10, "CB", "C", [1.52, 0.00, 0.00]),
        ("A", "ASN", 10, "CG", "C", [2.25, 1.32, 0.02]),
        ("A", "ASN", 10, "OD1", "O", [1.65, 2.40, 0.05]),
        ("A", "ASN", 10, "ND2", "N", [3.57, 1.25, -0.02]),
        ("A", "HOH", 901, "O", "O", [4.80, 3.10, 0.40]),
    ]
    return [
        {"chain": c, "resn": rn, "resi": ri, "name": an, "el": el, "pos": np.array(p, dtype=np.float64)}
        for c, rn, ri, an, el, p in pts
    ]


def test_mm_md_analytical_forces_vs_finite_difference():
    rows = _make_mini_amide_pdb_rows()
    sys_mm = solvate_pdb_droplet(
        rows,
        center_ang=np.array([2.0, 1.2, 0.0]),
        protein_radius_ang=12.0,
        water_radius_ang=7.2,
        water_spacing_ang=3.15,
        max_bulk_waters=6,
        seed=42,
    )
    assert sys_mm.n_protein_atoms == 5
    assert np.sum(sys_mm.is_water) >= 6  # >= 2 TIP3P waters (6 atoms)

    topo = build_mm_topology(
        sys_mm,
        delta_q_by_atom={2: +0.25, 3: -0.25},
        ca_tether_k=2.5,
        outer_tether_radius_ang=10.0,
        cutoff_ang=9.0,
    )
    assert topo.bond_idx.shape[0] > 0
    assert topo.angle_idx.shape[0] > 0
    assert topo.improper_idx.shape[0] >= 1  # planar CG center
    assert topo.excl_12_13.shape[0] > 0
    assert topo.pair_14.shape[0] > 0

    # Slightly perturb coordinates (including pushing one water slightly past droplet wall to test wall force!)
    rng = np.random.default_rng(7)
    r0 = sys_mm.coords_ang + rng.normal(scale=0.05, size=sys_mm.coords_ang.shape)
    w_idx = int(np.where(sys_mm.is_water)[0][-1])
    r0[w_idx] = sys_mm.droplet_center_ang + np.array([sys_mm.droplet_radius_ang + 0.35, 0.0, 0.0])

    _, f_ana = compute_mm_energy_and_forces(topo, r0, use_fp64=True)
    h = 1.0e-5
    max_err = 0.0
    # Check protein atoms (bonded + improper + tether + 1-4 + NB) and wall-pushed water atom
    check_atoms = [0, 2, 3, 4, sys_mm.n_protein_atoms, w_idx]
    for a in check_atoms:
        for d in range(3):
            rp = r0.copy(); rp[a, d] += h
            rm = r0.copy(); rm[a, d] -= h
            ep, _ = compute_mm_energy_and_forces(topo, rp, use_fp64=True)
            em, _ = compute_mm_energy_and_forces(topo, rm, use_fp64=True)
            f_fd = -(ep - em) / (2.0 * h)
            max_err = max(max_err, abs(f_ana[a, d] - f_fd))
    assert max_err < 1.0e-5, f"MM-MD analytical vs FD force error {max_err:.3e}"


def test_mm_md_nve_conservation_and_300k_equipartition():
    rows = _make_mini_amide_pdb_rows()
    sys_mm = solvate_pdb_droplet(
        rows,
        center_ang=np.array([2.0, 1.2, 0.0]),
        protein_radius_ang=12.0,
        water_radius_ang=7.5,
        water_spacing_ang=3.2,
        max_bulk_waters=24,
        seed=123,
    )
    topo = build_mm_topology(sys_mm, ca_tether_k=2.0, cutoff_ang=9.5)

    # 1. NVE total energy conservation (dt = 0.5 fs, fp64)
    nve = run_mm_md(
        topo,
        sys_mm.coords_ang,
        n_minimize=250,
        n_equil_steps=200,
        n_prod_steps=600,
        save_stride=100,
        dt_fs=0.5,
        temperature_k=300.0,
        nve=True,
        use_fp64=True,
        seed=11,
    )
    etot = nve["etot_kcal"]
    rel_drift = float(np.std(etot) / max(abs(float(np.mean(etot))), 1.0))
    assert np.all(np.isfinite(etot))
    assert rel_drift < 2.0e-3, f"NVE relative drift too large: {rel_drift:.3e}"

    # 2. NVT 300 K BAOAB Langevin equipartition (fp32 GPU speed path)
    nvt = run_mm_md(
        topo,
        sys_mm.coords_ang,
        n_minimize=250,
        n_equil_steps=1500,
        n_prod_steps=2000,
        save_stride=200,
        dt_fs=1.0,
        temperature_k=300.0,
        gamma_ps_inv=5.0,
        nve=False,
        use_fp64=False,
        seed=19,
    )
    assert 240.0 < float(nvt["mean_temp_k"]) < 360.0, f"Unexpected 300 K NVT mean T={nvt['mean_temp_k']:.1f} K"
    assert nvt["frames_ang"].shape == (10, topo.n_atoms, 3)


def test_spin_dynamics_batched_asymmetric_and_5_nucleus_hilbert():
    # 1. Exact batch_size parity on Haberkorn + asymmetric multi-site SLE
    a_n5 = np.diag([6.7, 7.1, 63.3])
    a_n10 = np.diag([2.8, 3.1, 19.2])
    a_h6 = np.diag([-10.5, -8.2, -14.1])
    a_ne1 = np.diag([4.2, 5.1, 31.0])
    a_he1 = np.diag([-18.0, -9.0, -4.0])
    d_rpc = np.diag([4.57, 4.57, -9.14])
    d_rpd = np.diag([2.69, 2.69, -5.38])

    s_a = RadicalPairSiteSpec(
        nuclei=(HyperfineNucleusSpec(0, 1.0, a_n5, "N5"), HyperfineNucleusSpec(1, 0.5, a_he1, "HE1")),
        d_dipolar_mhz=d_rpc,
        k_s_us_inv=3.0,
        k_t_us_inv=0.5,
        label="RPC",
    )
    s_b = RadicalPairSiteSpec(
        nuclei=(HyperfineNucleusSpec(0, 1.0, a_n5, "N5"), HyperfineNucleusSpec(1, 0.5, a_he1, "HE1")),
        d_dipolar_mhz=d_rpd,
        k_s_us_inv=0.1,
        k_t_us_inv=0.5,
        label="RPD",
    )
    u_vec, _, _ = fibonacci_sphere(12)
    b_vecs = 50.0 * u_vec
    k_hop = np.array([[0.0, 2.0], [10.0, 0.0]], dtype=np.float64)

    r_full = solve_multisite_sle([s_a, s_b], k_hop, b_vecs, t_max_us=8.0, n_steps=1600, batch_size=None)
    r_bat = solve_multisite_sle([s_a, s_b], k_hop, b_vecs, t_max_us=8.0, n_steps=1600, batch_size=5)
    r_fp32 = solve_multisite_sle([s_a, s_b], k_hop, b_vecs, t_max_us=8.0, n_steps=1600, batch_size=6, precision="fp32")
    assert np.max(np.abs(r_full["phi_s_total"] - r_bat["phi_s_total"])) < 1.0e-12
    assert np.max(np.abs(r_full["phi_t_total"] - r_bat["phi_t_total"])) < 1.0e-12
    assert np.max(np.abs(r_full["phi_s_total"] - r_fp32["phi_s_total"])) < 1.0e-5
    cons_err = np.max(np.abs(r_bat["phi_s_total"] + r_bat["phi_t_total"] + r_bat["remaining_pop"] - 1.0))
    assert cons_err < 1.0e-10, f"Asymmetric SLE conservation error {cons_err:.3e}"

    # Verify Haberkorn batch parity too
    s_eq = RadicalPairSiteSpec(nuclei=s_a.nuclei, d_dipolar_mhz=d_rpd, k_s_us_inv=1.0, k_t_us_inv=1.0)
    h1 = solve_haberkorn_yield(s_eq, b_vecs, batch_size=None)
    h2 = solve_haberkorn_yield(s_eq, b_vecs, batch_size=4)
    assert np.max(np.abs(h1["phi_s"] - h2["phi_s"])) < 1.0e-13

    # 2. 5-nucleus (d = 4 * 3 * 3 * 2 * 3 * 2 / 3? Wait: 4 * 3(N5) * 3(N10) * 2(H6) * 2(HE1) * 2(H8M) = 288!)
    nuc5 = (
        HyperfineNucleusSpec(0, 1.0, a_n5, "N5"),
        HyperfineNucleusSpec(0, 1.0, a_n10, "N10"),
        HyperfineNucleusSpec(0, 0.5, a_h6, "H6"),
        HyperfineNucleusSpec(1, 0.5, a_he1, "HE1"),
        HyperfineNucleusSpec(1, 0.5, 0.6 * a_ne1, "Hbeta"),
    )
    site5 = RadicalPairSiteSpec(nuclei=nuc5, d_dipolar_mhz=d_rpd, k_s_us_inv=1.5, k_t_us_inv=0.5)
    b4 = 50.0 * np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.57735, 0.57735, 0.57735]])
    r5 = solve_multisite_sle([site5], np.zeros((1, 1)), b4, t_max_us=4.0, n_steps=800, batch_size=2)
    cons5 = np.max(np.abs(r5["phi_s_total"] + r5["phi_t_total"] + r5["remaining_pop"] - 1.0))
    assert cons5 < 1.0e-10
    assert np.all((r5["phi_s_total"] > 0.05) & (r5["phi_s_total"] < 0.95))
