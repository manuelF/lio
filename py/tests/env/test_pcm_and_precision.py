"""Milestone 4 Verification Suite: SWIG C-PCM, Exact Becke Grid Gradients, GPU RI-K Forces,
Harmonic Thermochemistry, and Spherical 5d/7f + l=3 f-Shells + .gbs Mixed Basis Engine.
"""

from __future__ import annotations

import gc
import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lio_jax.core.basis import (
    build_cart_to_sph_matrix,
    cartesian_axial_scale,
    get_cart_to_sph_block,
    load_basis_sets,
    parse_gbs_file,
)
from lio_jax.core.constants import BOHR, CARTESIAN_POWERS
from lio_jax.forces import build_energy_weighted_density, compute_all_forces, compute_ri_k_forces
from lio_jax.xc.grid import build_dft_grid
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.symmetry import unpack_lower_operator
from lio_jax.env.solvation import (
    build_pcm_cavity,
    compute_pcm_forces,
    eval_pcm_clr_correction,
    eval_pcm_scf,
    eval_pcm_td_response,
)
from lio_jax.integrals import compute_one_electron_integrals
from lio_jax.properties.thermochem import (
    compute_eyring_rate,
    compute_harmonic_hessian,
    compute_thermochemistry,
)
from lio_jax.scf import run_scf
from lio_jax.workflows.neb import make_lio_evaluator, optimize_geometry
from lio_jax.xc import build_xc_cache, compute_exact_xc_grid_forces, evaluate_xc_closed

ANG_TO_BOHR = 1.0 / BOHR
HA_TO_KCAL = 627.5094740631


def _geom(iz: np.ndarray, coords_bohr: np.ndarray) -> SystemGeometry:
    return SystemGeometry(
        iz=iz,
        rqm=coords_bohr,
        rmm=np.zeros((0, 3), dtype=np.float64),
        pc_mm=np.zeros((0,), dtype=np.float64),
        geom_center=np.mean(coords_bohr, axis=0),
    )


def _scf_and_grad(cfg: LioConfig, iz: np.ndarray, r: np.ndarray, ao, aux):
    res = run_scf(cfg, _geom(iz, r), ao, aux)
    w_en = build_energy_weighted_density(
        res.eorbs_a,
        res.mo_a,
        nco=res.nco,
        open_shell=cfg.open_shell,
        eorbs_b=res.eorbs_b,
        mo_b=res.mo_b,
        nco_b=res.nco_b,
    )
    g, _ = compute_all_forces(
        ao,
        aux,
        res.coulomb,
        res.xc_cache_final,
        iz,
        r,
        res.rho_a,
        res.rho_b,
        w_en,
        rmax=cfg.rmax,
        normalize=cfg.norm,
        dftd3=cfg.dftd3,
        hubbard_u_spec=res.hubbard_u_spec,
        pcm_cavity=res.pcm_cavity,
        pcm_charges=res.pcm_charges,
        dft_groups_final=res.dft_groups_final,
        exact_xc_grid_grad=cfg.exact_xc_grid_grad,
    )
    return res, g


def test_swig_cpcm_solvation_and_analytical_forces() -> None:
    """M4.1: SWIG C-PCM solvation free energy, Gauss law, TD optical response, and exact analytical gradients."""
    iz_w = np.array([8, 1, 1], dtype=np.int32)
    r_w = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.74, 0.57, 0.1]], dtype=np.float64) * ANG_TO_BOHR
    ao_w, aux_w = load_basis_sets(iz_w, "DZVP", "DZVP Coulomb Fitting")

    cfg_gas = LioConfig(natom=3, charge=0, open_shell=False, igrid=2, igrid2=2, told=1e-10, etold=1e-10)
    cfg_pcm = LioConfig(
        natom=3, charge=0, open_shell=False, igrid=2, igrid2=2, told=1e-10, etold=1e-10,
        pcm_enable=True, pcm_eps=78.355, pcm_eps_opt=1.778,
    )
    res_gas = run_scf(cfg_gas, _geom(iz_w, r_w), ao_w, aux_w)
    res_pcm = run_scf(cfg_pcm, _geom(iz_w, r_w), ao_w, aux_w)
    dg_h2o_kcal = (res_pcm.total_energy - res_gas.total_energy) * HA_TO_KCAL
    assert -12.0 < dg_h2o_kcal < -4.5, f"Unexpected H2O dG_solv={dg_h2o_kcal:.2f} kcal/mol"

    # Fixed-density analytical dE_PCM/dR vs central FD across all 9 Cartesian coordinates
    assert res_pcm.pcm_cavity is not None
    g_an = compute_pcm_forces(res_pcm.pcm_cavity, ao_w, res_pcm.rho_a, q_pcm=res_pcm.pcm_charges)
    assert np.linalg.norm(g_an.sum(axis=0)) < 1e-7

    h = 1e-4
    g_fd = np.zeros_like(r_w)
    for a in range(3):
        for j in range(3):
            rp, rm = r_w.copy(), r_w.copy()
            rp[a, j] += h
            rm[a, j] -= h
            ep, _, _ = eval_pcm_scf(build_pcm_cavity(ao_w, iz_w, rp, eps=78.355), res_pcm.rho_a, need_fock=False)
            em, _, _ = eval_pcm_scf(build_pcm_cavity(ao_w, iz_w, rm, eps=78.355), res_pcm.rho_a, need_fock=False)
            g_fd[a, j] = (ep - em) / (2.0 * h)
    assert np.max(np.abs(g_an - g_fd)) < 1e-6

    # Optical TD-DFT linear-response potential must be symmetric & finite
    dr_test = res_pcm.rho_a - res_gas.rho_a
    dv_opt = eval_pcm_td_response(res_pcm.pcm_cavity, dr_test)
    assert np.all(np.isfinite(dv_opt))
    assert np.max(np.abs(dv_opt - dv_opt.T)) < 1e-12

    # State-specific cLR-PCM dielectric stabilization & reorganization energy
    clr = eval_pcm_clr_correction(res_pcm.pcm_cavity, dr_test)
    assert clr["de_clr_eq_ha"] <= clr["de_clr_opt_ha"] <= 0.0
    assert abs(clr["reorg_pcm_ha"] - (clr["de_clr_opt_ha"] - clr["de_clr_eq_ha"])) < 1e-15

    # Charged ion NH4+ solvation & Gauss law
    iz_nh4 = np.array([7, 1, 1, 1, 1], dtype=np.int32)
    d = 1.03 * ANG_TO_BOHR / np.sqrt(3.0)
    r_nh4 = np.array([[0, 0, 0], [d, d, d], [d, -d, -d], [-d, d, -d], [-d, -d, d]], dtype=np.float64)
    ao_n, aux_n = load_basis_sets(iz_nh4, "DZVP", "DZVP Coulomb Fitting")
    res_n_gas = run_scf(LioConfig(natom=5, charge=1, igrid=2, igrid2=2, told=1e-9, etold=1e-9), _geom(iz_nh4, r_nh4), ao_n, aux_n)
    res_n_pcm = run_scf(LioConfig(natom=5, charge=1, igrid=2, igrid2=2, told=1e-9, etold=1e-9, pcm_enable=True, pcm_eps=78.355), _geom(iz_nh4, r_nh4), ao_n, aux_n)
    dg_nh4_kcal = (res_n_pcm.total_energy - res_n_gas.total_energy) * HA_TO_KCAL
    assert -100.0 < dg_nh4_kcal < -65.0
    assert res_n_pcm.pcm_charges is not None and abs(float(np.sum(res_n_pcm.pcm_charges)) + 1.0) < 0.08
    gc.collect()


def test_exact_becke_and_jgp_xc_grid_forces() -> None:
    """M4.2: Exact JGP + grid-origin shift + Becke dw/dR analytical forces on H2O (PCM), O2 (UKS), and [MnO4]- (DFT+U)."""
    iz_w = np.array([8, 1, 1], dtype=np.int32)
    r_w = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.74, 0.57, 0.1]], dtype=np.float64) * ANG_TO_BOHR
    ao_w, aux_w = load_basis_sets(iz_w, "DZVP", "DZVP Coulomb Fitting")
    cfg_w = LioConfig(
        natom=3, charge=0, open_shell=False, igrid=2, igrid2=2, told=1e-10, etold=1e-10,
        exact_xc_grid_grad=True, pcm_enable=True, pcm_eps=78.355,
    )
    res_w, g_w_an = _scf_and_grad(cfg_w, iz_w, r_w, ao_w, aux_w)
    g_xc_an = compute_exact_xc_grid_forces(res_w.dft_groups_final, ao_w, r_w, res_w.rho_a, normalize=True)
    assert np.linalg.norm(g_xc_an.sum(axis=0)) < 1e-12
    assert np.linalg.norm(g_w_an.sum(axis=0)) < 1e-7

    # Fixed-density E_XC FD check on H1_x
    h = 1e-4
    rp, rm = r_w.copy(), r_w.copy()
    rp[1, 0] += h
    rm[1, 0] -= h
    ep_xc, _ = evaluate_xc_closed(
        build_xc_cache(build_dft_grid(iz_w, rp, ao_w, igrid=2, gpu_float32_becke=False), ao_w, rp, use_float32=False),
        res_w.rho_a, need_fock=False, need_energy=True,
    )
    em_xc, _ = evaluate_xc_closed(
        build_xc_cache(build_dft_grid(iz_w, rm, ao_w, igrid=2, gpu_float32_becke=False), ao_w, rm, use_float32=False),
        res_w.rho_a, need_fock=False, need_energy=True,
    )
    assert abs(g_xc_an[1, 0] - (float(ep_xc) - float(em_xc)) / (2.0 * h)) < 1e-5

    # Total SCF (PBE + SWIG C-PCM) FD check on H1_x
    ep = run_scf(cfg_w, _geom(iz_w, rp), ao_w, aux_w).total_energy
    em = run_scf(cfg_w, _geom(iz_w, rm), ao_w, aux_w).total_energy
    assert abs(g_w_an[1, 0] - (ep - em) / (2.0 * h)) < 2e-5

    # Open-shell O2 triplet (UKS) FD check
    iz_o2 = np.array([8, 8], dtype=np.int32)
    r_o2 = np.array([[0.0, 0.0, -0.63], [0.0, 0.0, 0.63]], dtype=np.float64) * ANG_TO_BOHR
    ao_o2, aux_o2 = load_basis_sets(iz_o2, "DZVP", "DZVP Coulomb Fitting")
    cfg_o2 = LioConfig(natom=2, open_shell=True, nunp=2, igrid=2, igrid2=2, told=1e-10, etold=1e-10, exact_xc_grid_grad=True)
    _, g_o2_an = _scf_and_grad(cfg_o2, iz_o2, r_o2, ao_o2, aux_o2)
    assert np.linalg.norm(g_o2_an.sum(axis=0)) < 1e-11
    rp2, rm2 = r_o2.copy(), r_o2.copy()
    rp2[1, 2] += h
    rm2[1, 2] -= h
    fd_o2 = (run_scf(cfg_o2, _geom(iz_o2, rp2), ao_o2, aux_o2).total_energy - run_scf(cfg_o2, _geom(iz_o2, rm2), ao_o2, aux_o2).total_energy) / (2.0 * h)
    assert abs(g_o2_an[1, 2] - fd_o2) < 5e-5

    # [MnO4]- DFT+U=4.0 eV: must eliminate legacy ~6.6e-3 fixed-grid residual by >60x to < 1e-4 Ha/Bohr (igrid=3)
    iz_mn = np.array([25, 8, 8, 8, 8], dtype=np.int32)
    d_mn = 1.62 * ANG_TO_BOHR / np.sqrt(3.0)
    r_mn = np.array([[0.05, 0.0, 0.0], [d_mn, d_mn, d_mn], [d_mn, -d_mn, -d_mn], [-d_mn, d_mn, -d_mn], [-d_mn, -d_mn, d_mn]], dtype=np.float64)
    ao_mn, aux_mn = load_basis_sets(iz_mn, "DZVP", "DZVP Coulomb Fitting")
    cfg_mn = LioConfig(natom=5, charge=-1, igrid=3, igrid2=3, told=1e-10, etold=1e-10, hubbard_u_ev={25: 4.0}, exact_xc_grid_grad=True)
    _, g_mn_an = _scf_and_grad(cfg_mn, iz_mn, r_mn, ao_mn, aux_mn)
    assert np.linalg.norm(g_mn_an.sum(axis=0)) < 1e-11
    rp3, rm3 = r_mn.copy(), r_mn.copy()
    rp3[0, 0] += h
    rm3[0, 0] -= h
    fd_mn = (run_scf(cfg_mn, _geom(iz_mn, rp3), ao_mn, aux_mn).total_energy - run_scf(cfg_mn, _geom(iz_mn, rm3), ao_mn, aux_mn).total_energy) / (2.0 * h)
    assert abs(g_mn_an[0, 0] - fd_mn) < 1e-4
    gc.collect()


def test_gpu_batched_rik_forces_parity_and_fd() -> None:
    """M4.3a: GPU-batched 3c RI-K forces match CPU FP64 to < 1e-12 and total SCF FD to < 2e-5 for PBE0 & LC-wPBE."""
    iz_w = np.array([8, 1, 1], dtype=np.int32)
    r_w = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.74, 0.57, 0.1]], dtype=np.float64) * ANG_TO_BOHR
    ao_w, aux_w = load_basis_sets(iz_w, "DZVP", "DZVP Coulomb Fitting")
    h = 1e-4
    rp, rm = r_w.copy(), r_w.copy()
    rp[1, 0] += h
    rm[1, 0] -= h

    for kw in (dict(hf_alpha=0.25, hf_beta=0.0, omega_rs=0.0), dict(hf_alpha=0.0, hf_beta=1.0, omega_rs=0.40)):
        cfg = LioConfig(natom=3, igrid=2, igrid2=2, told=1e-10, etold=1e-10, exact_xc_grid_grad=True, **kw)
        res, g_tot = _scf_and_grad(cfg, iz_w, r_w, ao_w, aux_w)
        g_cpu = compute_ri_k_forces(ao_w, aux_w, res.coulomb, r_w, res.rho_a, None, **kw, use_gpu=False)
        g_gpu = compute_ri_k_forces(ao_w, aux_w, res.coulomb, r_w, res.rho_a, None, **kw, use_gpu=True)
        assert np.max(np.abs(g_gpu - g_cpu)) < 1e-12

        fd = (run_scf(cfg, _geom(iz_w, rp), ao_w, aux_w).total_energy - run_scf(cfg, _geom(iz_w, rm), ao_w, aux_w).total_energy) / (2.0 * h)
        assert abs(g_tot[1, 0] - fd) < 2e-5
    gc.collect()


def test_harmonic_hessian_qrrho_and_eyring_tst() -> None:
    """M4.3b: Harmonic Hessian & quasi-RRHO on H2O minimum (0 imag) and planar NH3 TS (1 imag + Wigner tunneling)."""
    iz_w = np.array([8, 1, 1], dtype=np.int32)
    r_w = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.74, 0.57, 0.0]], dtype=np.float64) * ANG_TO_BOHR
    ao_w, aux_w = load_basis_sets(iz_w, "DZVP", "DZVP Coulomb Fitting")
    cfg_w = LioConfig(natom=3, igrid=2, igrid2=2, told=1e-9, etold=1e-9, exact_xc_grid_grad=True)
    eval_w = make_lio_evaluator(cfg_w, iz_w, ao_w, aux_w)
    opt_w = optimize_geometry(eval_w, r_w, max_steps=25, fmax_ha_bohr=1e-4)
    hess_w = compute_harmonic_hessian(eval_w, opt_w.coords_bohr, iz_w, step_bohr=0.01)

    assert hess_w.n_imaginary == 0
    assert len(hess_w.frequencies_cm1) == 3
    assert 1450.0 < hess_w.frequencies_cm1[0] < 1850.0
    assert 3450.0 < hess_w.frequencies_cm1[1] < 3900.0
    assert 3550.0 < hess_w.frequencies_cm1[2] < 4050.0

    tc_w = compute_thermochemistry(hess_w.frequencies_cm1, hess_w.e_ref_ha, iz_w, opt_w.coords_bohr, symmetry_number=2)
    assert 11.5 < tc_w.zpe_ha * HA_TO_KCAL < 15.0
    assert 12.0 < tc_w.ts_total_ha * HA_TO_KCAL < 15.0

    # Planar D3h NH3 inversion TS must have exactly 1 imaginary mode
    iz_n = np.array([7, 1, 1, 1], dtype=np.int32)
    r_nh = 1.002 * ANG_TO_BOHR
    r_n = np.array([[0.0, 0.0, 0.0], [r_nh, 0.0, 0.0], [-0.5 * r_nh, 0.5 * np.sqrt(3.0) * r_nh, 0.0], [-0.5 * r_nh, -0.5 * np.sqrt(3.0) * r_nh, 0.0]], dtype=np.float64)
    ao_n, aux_n = load_basis_sets(iz_n, "DZVP", "DZVP Coulomb Fitting")
    eval_n = make_lio_evaluator(LioConfig(natom=4, igrid=2, igrid2=2, told=1e-9, etold=1e-9, exact_xc_grid_grad=True), iz_n, ao_n, aux_n)
    hess_n = compute_harmonic_hessian(eval_n, r_n, iz_n, step_bohr=0.01)
    assert hess_n.n_imaginary == 1
    assert hess_n.frequencies_cm1[0] < -600.0
    rate = compute_eyring_rate(5.5, 298.15, imag_freq_cm1=hess_n.frequencies_cm1[0])
    assert rate["kappa_wigner"] > 1.3 and rate["k_tst_s"] > 0.0
    gc.collect()


def test_spherical_5d7f_fshells_and_gbs_basis() -> None:
    """M4.4: Spherical 5d/7f, l=3 f-shells, Gaussian94 .gbs parser, SO(3) invariance, diffuse 6-311++G**, and FD forces."""
    # 1. Exact T^T S_norm T == I for d (6->5) and f (10->7)
    def _dfact(n: int) -> int:
        r = 1
        for k in range(n, 1, -2):
            r *= k
        return r

    for lv, ns in ((2, 5), (3, 7)):
        pows = CARTESIAN_POWERS[lv]
        scls = np.array([cartesian_axial_scale(p) for p in pows])
        s_n = np.zeros((len(pows), len(pows)))
        for a, (ia, ja, ka) in enumerate(pows):
            for b, (ib, jb, kb) in enumerate(pows):
                if ((ia + ib) % 2 == 0) and ((ja + jb) % 2 == 0) and ((ka + kb) % 2 == 0):
                    s_n[a, b] = _dfact(ia + ib - 1) * _dfact(ja + jb - 1) * _dfact(ka + kb - 1) * scls[a] * scls[b]
        t = get_cart_to_sph_block(lv, normalize=True)
        assert t.shape == (len(pows), ns)
        assert np.max(np.abs(t.T @ s_n @ t - np.eye(ns))) < 1e-14

    # 2. Gaussian94 .gbs parser with SP + F shells
    gbs_text = """! Test .gbs
****
O 0
S 2 1.00
 130.70932D+00 0.30D+00
  23.80886D+00 0.70D+00
SP 2 1.00
   5.03315D+00 -0.10D+00 0.25D+00
   1.16959D+00  0.50D+00 0.75D+00
D 1 1.00
   0.80000D+00  1.00D+00
F 1 1.00
   1.40000D+00  1.00D+00
****
H 0
S 2 1.00
   3.42525D+00 0.30D+00
   0.62391D+00 0.70D+00
****
"""
    with tempfile.TemporaryDirectory() as td:
        gp = Path(td) / "mini.gbs"
        gp.write_text(gbs_text)
        blks = parse_gbs_file(gp)
        assert len(blks) == 2 and blks[0].l_per_shell == [0, 0, 1, 2, 3]
        ao_g, _ = load_basis_sets(np.array([8, 1, 1], dtype=np.int32), gp, "DZVP Coulomb Fitting")
        assert ao_g.max_l == 3 and ao_g.nf_funcs == 10

    # 3. H2O / aug-cc-pVTZ (O has l=3 f-shells!) in spherical 5d/7f + C-PCM: SO(3) invariance + FD forces!
    iz_w = np.array([8, 1, 1], dtype=np.int32)
    r_w = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.74, 0.57, 0.1]], dtype=np.float64) * ANG_TO_BOHR
    ao_tz, aux_tz = load_basis_sets(iz_w, "aug-cc-pVTZ", "DZVP Coulomb Fitting")
    t_tz = build_cart_to_sph_matrix(ao_tz, normalize=True)
    assert ao_tz.max_l == 3 and ao_tz.nf_funcs == 20 and t_tz.shape[1] < ao_tz.num_functions

    rot = Rotation.from_euler("xyz", [37.0, 53.0, 19.0], degrees=True).as_matrix()
    s0, h0, _ = compute_one_electron_integrals(ao_tz, iz_w, r_w)
    s1, h1, _ = compute_one_electron_integrals(ao_tz, iz_w, r_w @ rot.T)
    ev_s0, w0 = np.linalg.eigh(t_tz.T @ s0 @ t_tz)
    ev_s1, w1 = np.linalg.eigh(t_tz.T @ s1 @ t_tz)
    assert np.max(np.abs(ev_s0 - ev_s1)) < 1e-12
    x0 = t_tz @ (w0 / np.sqrt(ev_s0)[None, :])
    x1 = t_tz @ (w1 / np.sqrt(ev_s1)[None, :])
    ev_h0 = np.linalg.eigvalsh(x0.T @ unpack_lower_operator(h0, ao_tz.num_functions) @ x0)
    ev_h1 = np.linalg.eigvalsh(x1.T @ unpack_lower_operator(h1, ao_tz.num_functions) @ x1)
    assert np.max(np.abs(ev_h0 - ev_h1)) < 1e-9

    cfg_tz = LioConfig(
        natom=3, charge=0, open_shell=False, igrid=2, igrid2=2,
        told=1e-9, etold=1e-9, spherical=True, exact_xc_grid_grad=True,
        pcm_enable=True, pcm_eps=78.355,
    )
    res_tz, g_tz = _scf_and_grad(cfg_tz, iz_w, r_w, ao_tz, aux_tz)
    assert res_tz.converged and len(res_tz.eorbs_a) == t_tz.shape[1]
    assert np.linalg.norm(g_tz.sum(axis=0)) < 1e-7
    h = 1e-4
    rp, rm = r_w.copy(), r_w.copy()
    rp[1, 0] += h
    rm[1, 0] -= h
    fd = (run_scf(cfg_tz, _geom(iz_w, rp), ao_tz, aux_tz).total_energy - run_scf(cfg_tz, _geom(iz_w, rm), ao_tz, aux_tz).total_energy) / (2.0 * h)
    assert abs(g_tz[1, 0] - fd) < 3e-5

    # 4. Mixed per-element basis on [MnO4]- (Mn: aug-cc-pVDZ with 20 f-funcs, O: 6-311+G**) in spherical 5d/7f
    iz_mn = np.array([25, 8, 8, 8, 8], dtype=np.int32)
    d_mn = 1.62 * ANG_TO_BOHR / np.sqrt(3.0)
    r_mn = np.array([[0.05, 0.0, 0.0], [d_mn, d_mn, d_mn], [d_mn, -d_mn, -d_mn], [-d_mn, d_mn, -d_mn], [-d_mn, -d_mn, d_mn]], dtype=np.float64)
    ao_mn, aux_mn = load_basis_sets(iz_mn, {"Mn": "aug-cc-pVDZ", "O": "6-311+G**"}, "DZVP Coulomb Fitting")
    t_mn = build_cart_to_sph_matrix(ao_mn, normalize=True)
    assert ao_mn.max_l == 3 and ao_mn.nf_funcs == 20
    res_mn = run_scf(LioConfig(natom=5, charge=-1, igrid=2, igrid2=2, told=1e-8, etold=1e-8, spherical=True), _geom(iz_mn, r_mn), ao_mn, aux_mn)
    assert res_mn.converged and len(res_mn.eorbs_a) == t_mn.shape[1]

    # 5. Diffuse basis 6-311++G** on H2O in Cartesian & Spherical
    ao_d, aux_d = load_basis_sets(iz_w, "6-311++G**", "DZVP Coulomb Fitting")
    r_cart = run_scf(LioConfig(natom=3, igrid=2, igrid2=2, told=1e-9, etold=1e-9, spherical=False), _geom(iz_w, r_w), ao_d, aux_d)
    r_sph = run_scf(LioConfig(natom=3, igrid=2, igrid2=2, told=1e-9, etold=1e-9, spherical=True), _geom(iz_w, r_w), ao_d, aux_d)
    assert r_cart.converged and r_sph.converged
    assert len(r_sph.eorbs_a) == len(r_cart.eorbs_a) - 1  # 1 d-shell on O: 6d -> 5d
    assert r_sph.total_energy > r_cart.total_energy  # Variational principle: 5d subspace >= 6d space
    gc.collect()
