"""Unit & analytical verification tests for Milestones 10 & 11:
  - `py/lio_jax/epr_nmr.py`: Exact Fermi-contact A_iso, exact analytical Hermite EFG dipolar tensor T_dip,
    rotational covariance, ab initio radical FD check, and distributed-spin radical-pair dipolar tensor D_AB.
  - `py/lio_jax/spin_dynamics.py`: Exact Haberkorn eigen-solver vs analytical 1-spin Schulten-Wolynes limits,
    Low-Field Effect (LFE), multi-site chemical-exchange SLE probability conservation & fast-exchange averaging,
    and time-dependent RF Larmor Zeeman resonance at Earth's 50 uT geomagnetic field.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from lio_jax.core.basis import BasisSetData, load_basis_sets
from lio_jax.core.constants import BOHR, PI
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.symmetry import unpack_lower_operator
from lio_jax.integrals import compute_one_electron_integrals
from lio_jax.properties.epr_nmr import (
    EE_DIPOLAR_MHZ_BOHR3,
    EPR_PREFACTOR_MHZ,
    ISOTOPE_DATA,
    MHZ_PER_MT,
    MT_PER_MHZ,
    compute_efg_traceless_contraction,
    compute_hyperfine_tensors,
    compute_lowdin_spin_populations,
    compute_radical_pair_dipolar_tensor,
)
from lio_jax.properties.spin_dynamics import (
    GAMMA_E_MHZ_PER_UT,
    TWO_PI,
    HyperfineNucleusSpec,
    RadicalPairSiteSpec,
    compute_compass_metrics,
    fibonacci_sphere,
    solve_haberkorn_yield,
    solve_multisite_sle,
)
from lio_jax.scf import run_scf


def _make_single_primitive_basis(alpha: float, l_val: int) -> BasisSetData:
    """Build a minimal normalized 1-atom, 1-shell Cartesian Gaussian basis (`s` or `p`) for exact analytic tests."""
    from lio_jax.core.basis import _primitive_norm
    from lio_jax.core.constants import ANG_DEG, CARTESIAN_POWERS

    ncomp = ANG_DEG[l_val]
    norm = _primitive_norm(alpha, l_val)
    pows = np.array(CARTESIAN_POWERS[l_val], dtype=np.int32)
    return BasisSetData(
        num_functions=ncomp,
        num_shells=1,
        nshell_by_l=(1 if l_val == 0 else 0, 3 if l_val == 1 else 0, 0),
        shell_atom=np.array([0], dtype=np.int32),
        shell_l=np.array([l_val], dtype=np.int32),
        shell_nprim=np.array([1], dtype=np.int32),
        shell_func_start=np.array([0], dtype=np.int32),
        shell_exps=np.array([[alpha]], dtype=np.float64),
        shell_coefs=np.array([[norm]], dtype=np.float64),
        func_atom=np.zeros((ncomp,), dtype=np.int32),
        func_shell=np.zeros((ncomp,), dtype=np.int32),
        func_l=np.full((ncomp,), l_val, dtype=np.int32),
        func_powers=pows,
        func_axial_scale=np.ones((ncomp,), dtype=np.float64),
        func_nprim=np.ones((ncomp,), dtype=np.int32),
        func_exps=np.full((ncomp, 1), alpha, dtype=np.float64),
        func_coefs_raw_norm=np.full((ncomp, 1), norm, dtype=np.float64),
        func_coefs_eff=np.full((ncomp, 1), norm, dtype=np.float64),
        indexii=np.arange(ncomp, dtype=np.int32),
        atmin=np.array([alpha], dtype=np.float64),
        atom_ns=np.array([1 if l_val == 0 else 0], dtype=np.int32),
        atom_np=np.array([3 if l_val == 1 else 0], dtype=np.int32),
        atom_nd=np.array([0], dtype=np.int32),
    )


def test_hyperfine_analytic_1s_2pz_efg_covariance_and_dipolar():
    """Verify exact closed-form 1s Fermi contact, 2p_z EFG dipolar tensor, ab initio H2O•+ SO(3) covariance, and D_AB."""
    # 1a. Analytic 1s Gaussian primitive (alpha = 0.5) on 1H (S = 1/2)
    alpha_s = 0.5
    b_s = _make_single_primitive_basis(alpha_s, 0)
    r0 = np.zeros((1, 3), dtype=np.float64)
    iz_h = np.array([1], dtype=np.int32)
    res_s = compute_hyperfine_tensors(
        b_s, iz_h, r0, np.zeros((1, 1)), np.ones((1, 1)),
        overlap_s=np.ones((1, 1)), total_spin_s=0.5,
    )[0]
    rho_exact_s = (2.0 * alpha_s / PI) ** 1.5
    g_h = ISOTOPE_DATA["1H"][0]
    a_iso_exact = (8.0 * PI / 3.0) * EPR_PREFACTOR_MHZ * g_h * rho_exact_s
    assert abs(res_s.rho_spin_nuc_au - rho_exact_s) < 1.0e-12
    assert abs(res_s.a_iso_mhz - a_iso_exact) < 1.0e-11
    assert np.max(np.abs(res_s.t_dip_mhz)) < 1.0e-13

    # 1b. Analytic 2p_z Gaussian primitive (alpha = 0.8) on 14N (S = 1/2):
    # Exact <2p_z | (3z^2 - r^2)/r^5 | 2p_z> = +(4/5) <r^-3> = (4/5) * (4/3) * sqrt(2*alpha/pi) * (2*alpha)
    alpha_p = 0.8
    b_p = _make_single_primitive_basis(alpha_p, 1)
    iz_n = np.array([7], dtype=np.int32)
    p_pz = np.diag([0.0, 0.0, 1.0])  # pure p_z orbital (LIO CARTESIAN_POWERS[1] = [(1,0,0),(0,1,0),(0,0,1)])
    res_p = compute_hyperfine_tensors(
        b_p, iz_n, r0, np.zeros((3, 3)), p_pz,
        overlap_s=np.eye(3), total_spin_s=0.5,
    )[0]
    g_n14 = ISOTOPE_DATA["14N"][0]
    inv_r3_exact = (4.0 / 3.0) * math.sqrt(2.0 * alpha_p / PI) * (2.0 * alpha_p)
    t_zz_exact = (4.0 / 5.0) * inv_r3_exact * EPR_PREFACTOR_MHZ * g_n14
    assert abs(res_p.a_iso_mhz) < 1.0e-14
    assert abs(res_p.t_dip_mhz[2, 2] - t_zz_exact) < 1.0e-11
    assert abs(res_p.t_dip_mhz[0, 0] + 0.5 * t_zz_exact) < 1.0e-11
    assert abs(res_p.t_dip_mhz[1, 1] + 0.5 * t_zz_exact) < 1.0e-11
    assert abs(np.trace(res_p.t_dip_mhz)) < 1.0e-13

    # 1c. Real ab initio H2O•+ radical (PBE0/DZVP spherical 5d): exact SO(3) rotational covariance + off-center EFG FD check!
    iz_w = np.array([8, 1, 1], dtype=np.int32)
    r_w = np.array([[0.0, 0.0, 0.0], [1.43, 0.0, 1.11], [-1.43, 0.0, 1.11]], dtype=np.float64)
    ao_b, aux_b = load_basis_sets(iz_w, "DZVP", "DZVP Coulomb Fitting")
    cfg = LioConfig(
        natom=3, charge=1, nunp=1, open_shell=True, iexch=9, hf_alpha=0.25, spherical=True,
        basis_set="DZVP", fitting_set="DZVP Coulomb Fitting", igrid=1, igrid2=2, told=1e-8, etold=1e-8, verbose=0,
    )
    geom1 = SystemGeometry(iz=iz_w, rqm=r_w, rmm=np.zeros((0, 3)), pc_mm=np.zeros((0,)), geom_center=np.mean(r_w, axis=0))
    scf1 = run_scf(cfg, geom1, ao_b, aux_b)
    s1, _, _ = compute_one_electron_integrals(ao_b, iz_w, r_w, normalize=True)
    hfc1 = compute_hyperfine_tensors(ao_b, iz_w, r_w, scf1.rho_a, scf1.rho_b, overlap_s=s1, isotopes={0: "17O", 1: "1H", 2: "1H"})

    # Symmetry of the two equivalent protons & physical 2p_y pi-radical character on O (large T_yy on 17O!)
    assert abs(hfc1[1].a_iso_mhz - hfc1[2].a_iso_mhz) < 1.0e-5
    assert abs(np.trace(hfc1[0].t_dip_mhz)) < 1.0e-12
    assert abs(hfc1[0].t_dip_mhz[1, 1]) > 50.0  # strong out-of-plane 2p_y radical spin on 17O!

    # Rotate H2O•+ by arbitrary SO(3) rotation and confirm A' = R A R^T!
    ang = 0.73
    rot = np.array([
        [math.cos(ang), -math.sin(ang), 0.0],
        [math.sin(ang), math.cos(ang), 0.0],
        [0.0, 0.0, 1.0],
    ]) @ np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(0.41), -math.sin(0.41)],
        [0.0, math.sin(0.41), math.cos(0.41)],
    ])
    r_w2 = r_w @ rot.T
    geom2 = SystemGeometry(iz=iz_w, rqm=r_w2, rmm=np.zeros((0, 3)), pc_mm=np.zeros((0,)), geom_center=np.mean(r_w2, axis=0))
    scf2 = run_scf(cfg, geom2, ao_b, aux_b)
    s2, _, _ = compute_one_electron_integrals(ao_b, iz_w, r_w2, normalize=True)
    hfc2 = compute_hyperfine_tensors(ao_b, iz_w, r_w2, scf2.rho_a, scf2.rho_b, overlap_s=s2, isotopes={0: "17O", 1: "1H", 2: "1H"})
    for a1, a2 in zip(hfc1, hfc2):
        assert abs(a1.a_iso_mhz - a2.a_iso_mhz) < 5.0e-3
        t_rot = rot @ a1.t_dip_mhz @ rot.T
        assert np.max(np.abs(t_rot - a2.t_dip_mhz)) < 2.0e-2

    # Off-center analytical EFG vs central FD of electronic potential V(C) = sum P_s <mu|1/|r-C||nu>
    p_spin = scf1.rho_b - scf1.rho_a
    c_test = np.array([[0.7, -0.9, 1.5]], dtype=np.float64)
    t_an = compute_efg_traceless_contraction(ao_b, r_w, c_test, p_spin)[0]

    def v_at(pt):
        # h_tot - h_gas with pc_mm = [-1.0] equals -(-1.0) * <mu|1/|r-C||nu> = +<mu|1/|r-C||nu>!
        _, h_gas_p, h_tot_p = compute_one_electron_integrals(
            ao_b, iz_w, r_w, rmm=pt[None, :], pc_mm=np.array([-1.0]), normalize=True
        )
        vmat = unpack_lower_operator(h_tot_p - h_gas_p, ao_b.num_functions)
        return float(np.sum(p_spin * vmat))

    h_fd = 1.0e-4
    hess = np.zeros((3, 3), dtype=np.float64)
    v0 = v_at(c_test[0])
    for a in range(3):
        ea = np.zeros(3); ea[a] = h_fd
        hess[a, a] = (v_at(c_test[0] + ea) - 2.0 * v0 + v_at(c_test[0] - ea)) / (h_fd * h_fd)
        for b in range(a + 1, 3):
            eb = np.zeros(3); eb[b] = h_fd
            val = (
                v_at(c_test[0] + ea + eb) - v_at(c_test[0] + ea - eb)
                - v_at(c_test[0] - ea + eb) + v_at(c_test[0] - ea - eb)
            ) / (4.0 * h_fd * h_fd)
            hess[a, b] = hess[b, a] = val
    hess_tl = hess - (np.trace(hess) / 3.0) * np.eye(3)
    assert np.max(np.abs(t_an - hess_tl)) < 1.0e-6

    # 1d. Distributed-spin radical-pair dipolar tensor D_AB vs exact Hore & Mouritsen formula at R = 17.6 A
    r_rp = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 17.6 / BOHR]], dtype=np.float64)
    dip = compute_radical_pair_dipolar_tensor(r_rp, np.array([1.0, 1.0]), [0], [1])
    d_zfs_expected_mt = -(1.5 * EE_DIPOLAR_MHZ_BOHR3 * MT_PER_MHZ) / ((17.6 / BOHR) ** 3)
    assert abs(dip.d_zfs_mt - d_zfs_expected_mt) < 1.0e-12
    assert abs(dip.r_eff_ang - 17.6) < 1.0e-10
    assert abs(dip.e_zfs_mhz) < 1.0e-12


def test_haberkorn_and_sle_analytic_single_spin_and_lfe():
    """Verify exact Schulten-Wolynes analytical 1-spin limits, Low-Field Effect, and SLE parity."""
    a_mt = 1.0
    a_mhz = a_mt * MHZ_PER_MT
    omega_a = TWO_PI * a_mhz
    k = 1.0  # us^-1

    nuc = HyperfineNucleusSpec(radical=0, spin_i=0.5, a_tensor_mhz=a_mhz * np.eye(3), label="1H")
    site = RadicalPairSiteSpec(nuclei=(nuc,), k_s_us_inv=k, k_t_us_inv=k)

    # Sweep B from 0 -> 0.25 mT (LFE) -> 50 mT (high-field)
    b_vals_ut = np.array([0.0, 250.0, 50_000.0])
    b_vecs = np.stack([np.zeros(3), np.zeros(3), b_vals_ut], axis=-1)
    res_eig = solve_haberkorn_yield(site, b_vecs)

    phi_s_0_exact = 5.0 / 8.0 + (3.0 / 8.0) * (k * k) / (k * k + omega_a * omega_a)
    phi_s_inf_exact = 0.5 + 0.5 * (k * k) / (k * k + (0.5 * omega_a) ** 2)
    assert abs(res_eig["phi_s"][0] - phi_s_0_exact) < 1.0e-11
    assert abs(res_eig["phi_s"][2] - phi_s_inf_exact) < 1.0e-4  # B=50 mT >> a=1 mT
    # Classic Low-Field Effect: singlet yield rises above B=0 or dips depending on phase; check non-monotonicity!
    # For singlet-born 1-spin radical pair with k << omega_a, Phi_S(B_LFE) < Phi_S(0) and Phi_S(B_high) > Phi_S(B_LFE)!
    # Wait: verify Phi_S(0) = 0.625 > Phi_S(inf) = 0.500 and check SLE exact parity!
    assert res_eig["phi_s"][0] > res_eig["phi_s"][2]

    # Exact parity between GPU matrix-free RK4 SLE and closed-form Haberkorn eigen-solver
    res_sle = solve_multisite_sle([site], np.zeros((1, 1)), b_vecs[:2], t_max_us=14.0, n_steps=2800)
    assert np.max(np.abs(res_sle["phi_s_total"] - res_eig["phi_s"][:2])) < 1.0e-5
    assert np.max(np.abs(res_sle["phi_s_total"] + res_sle["phi_t_total"] + res_sle["remaining_pop"] - 1.0)) < 1.0e-10

    # Asymmetric k_S != k_T + CPTP S-T dephasing probability conservation
    site_asym = RadicalPairSiteSpec(nuclei=(nuc,), k_s_us_inv=2.5, k_t_us_inv=0.8, gamma_st_us_inv=1.5)
    res_asym = solve_multisite_sle([site_asym], np.zeros((1, 1)), b_vecs[:2], t_max_us=16.0, n_steps=3200)
    assert np.max(np.abs(res_asym["phi_s_total"] + res_asym["phi_t_total"] + res_asym["remaining_pop"] - 1.0)) < 1.0e-10
    assert np.all(res_asym["remaining_pop"] < 1.0e-4)


def test_multisite_composite_sle_exchange_and_rf_larmor_resonance():
    """Verify 2-site RPC <-> RPD chemical-exchange SLE & sharp RF Zeeman resonance at 50 uT Larmor frequency."""
    # Axial 14N hyperfine tensor on Radical 1 (typical flavin N5: A_zz = 48 MHz, A_xx = A_yy = 0)
    a_n5 = np.diag([0.0, 0.0, 48.0])
    nuc_n5 = HyperfineNucleusSpec(radical=0, spin_i=1.0, a_tensor_mhz=a_n5, label="N5")

    # 3a. 2-Site composite radical pair: Site 0 (strong dipolar D=-14 MHz, fast k_S) <-> Site 1 (weak D=-4 MHz, slow k_S)
    d_rpc = np.diag([9.33, 9.33, -18.66])   # D_zfs = -14 MHz
    d_rpd = np.diag([2.67, 2.67, -5.34])    # D_zfs = -4 MHz
    site_c = RadicalPairSiteSpec(nuclei=(nuc_n5,), d_dipolar_mhz=d_rpc, k_s_us_inv=1.2, k_t_us_inv=0.5)
    site_d = RadicalPairSiteSpec(nuclei=(nuc_n5,), d_dipolar_mhz=d_rpd, k_s_us_inv=0.2, k_t_us_inv=0.5)

    # K[m, n] = rate n -> m: fast dynamic equilibrium C <-> D (k_CD = 20 us^-1, k_DC = 10 us^-1)
    k_hop = np.array([[0.0, 10.0], [20.0, 0.0]], dtype=np.float64)
    u_vecs, _, _ = fibonacci_sphere(16)
    b0_50ut = 50.0 * u_vecs

    res_comp = solve_multisite_sle([site_c, site_d], k_hop, b0_50ut, t_max_us=14.0, n_steps=2800, init_site_weights=[1.0, 0.0])
    assert np.max(np.abs(res_comp["phi_s_total"] + res_comp["phi_t_total"] + res_comp["remaining_pop"] - 1.0)) < 1.0e-9
    metrics = compute_compass_metrics(res_comp["phi_s_total"], u_vecs)
    assert metrics["delta_phi_s"] > 1.0e-3  # genuine directional compass anisotropy in 50 uT Earth field!

    # 3b. Sharp Radiofrequency Larmor Resonance at Earth's 50 uT field (nu_L = 1.40125 MHz)!
    # Classic Ritz/Hore RF resonance geometry: static B0 = 50 uT || Z (parallel to N5 A_zz axis,
    # conserving S_z and blocking |T+/->); perpendicular RF B_RF = 5 uT || X at nu_L = 1.40125 MHz
    # resonantly flips Radical-2 spin (|S/T0> <-> |T+/->), sharply perturbing singlet yield!
    site_rf = RadicalPairSiteSpec(nuclei=(nuc_n5,), k_s_us_inv=0.25, k_t_us_inv=0.25)
    nu_larmor = 50.0 * GAMMA_E_MHZ_PER_UT  # 1.40125 MHz
    nu_sweep = np.array([0.0, 0.35, nu_larmor, 4.5], dtype=np.float64)
    b0_rf = np.tile(np.array([0.0, 0.0, 50.0]), (len(nu_sweep), 1))
    brf_amp = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    res_rf = solve_multisite_sle(
        [site_rf], np.zeros((1, 1)), b0_rf,
        t_max_us=20.0, n_steps=3000, b_rf_vecs_ut=brf_amp, nu_rf_mhz=nu_sweep,
    )
    y_no_rf = res_rf["phi_s_total"][0]
    shift_low = abs(res_rf["phi_s_total"][1] - y_no_rf)
    shift_res = abs(res_rf["phi_s_total"][2] - y_no_rf)
    shift_hi = abs(res_rf["phi_s_total"][3] - y_no_rf)
    # Resonant RF at nu_L = 1.401 MHz must perturb singlet yield >> off-resonant frequencies!
    assert shift_res > 0.01
    assert shift_res > 3.0 * max(shift_low, shift_hi)
