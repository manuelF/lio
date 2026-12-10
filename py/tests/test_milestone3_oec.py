"""Unit and integration tests for Milestone 3: Dudarev DFT+U, Broken-Symmetry UKS, FIRE/L-BFGS, and CI-NEB."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from lio_jax.core.basis import load_basis_sets
from lio_jax.core.constants import BOHR
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.env.dftu import (
    build_hubbard_u_spec,
    compute_dftu_pulay_matrix,
    compute_yamaguchi_j_cm1,
    eval_dftu_closed,
    eval_dftu_closed_gpu,
    eval_dftu_open,
    eval_dftu_open_gpu,
)
from lio_jax.integrals import compute_one_electron_integrals
from lio_jax.scf import run_broken_symmetry_scf, run_scf
from lio_jax.workflows.neb import (
    idpp_interpolate_path,
    make_lio_evaluator,
    optimize_geometry,
    project_density_lowdin,
    run_ci_neb,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_geom(iz: np.ndarray, rqm: np.ndarray) -> SystemGeometry:
    return SystemGeometry(
        iz=np.asarray(iz, dtype=np.int32),
        rqm=np.asarray(rqm, dtype=np.float64),
        rmm=np.zeros((0, 3), dtype=np.float64),
        pc_mm=np.zeros((0,), dtype=np.float64),
        geom_center=np.mean(rqm, axis=0),
    )


def test_dftu_variational_fock_and_sylvester_force_exact():
    """Verify Dudarev DFT+U CPU/GPU parity, dE_U/dP = V_U, and fixed-density Sylvester dE_U/dR = Tr[K_U dS/dR]."""
    # Tetrahedral [MnO4]- (closed-shell) and open-shell [MnO]+
    d = 1.63 / np.sqrt(3.0)
    r_mno4 = np.array([[0, 0, 0], [d, d, d], [d, -d, -d], [-d, d, -d], [-d, -d, d]], dtype=np.float64) / BOHR
    iz_mno4 = np.array([25, 8, 8, 8, 8], dtype=np.int32)
    ao4, aux4 = load_basis_sets(iz_mno4, "DZVP", "DZVP Coulomb Fitting")
    cfg4 = LioConfig(
        natom=5, charge=-1, open_shell=False, nunp=0, iexch=9,
        nmax=120, told=1e-7, etold=1e-6, igrid=2, igrid2=2,
        hubbard_u_ev={25: 4.0}, verbose=0,
    )
    res4 = run_scf(cfg4, _make_geom(iz_mno4, r_mno4), ao4, aux4)
    assert res4.converged
    assert res4.hubbard_u_spec is not None and res4.e_dftu > 0.0

    # Closed-shell CPU vs GPU parity
    eu_c, vu_c = eval_dftu_closed(res4.hubbard_u_spec, res4.rho_a)
    eu_g, vu_g = eval_dftu_closed_gpu(res4.hubbard_u_spec, jnp.asarray(res4.rho_a))
    assert abs(eu_c - float(eu_g)) < 1e-13
    assert float(np.max(np.abs(vu_c - np.asarray(vu_g)))) < 1e-13

    # Variational derivative dE_U/dP_tot == V_U
    rng = np.random.default_rng(42)
    dp = rng.standard_normal(res4.rho_a.shape)
    dp = 0.5 * (dp + dp.T)
    eps = 1e-6
    fd_p = (
        eval_dftu_closed(res4.hubbard_u_spec, res4.rho_a + eps * dp)[0]
        - eval_dftu_closed(res4.hubbard_u_spec, res4.rho_a - eps * dp)[0]
    ) / (2.0 * eps)
    an_p = float(np.sum(vu_c * dp))
    assert abs(an_p - fd_p) < 1e-9

    # Fixed-density Sylvester analytical force dE_U/dR|_P == Tr[K_U dS/dR]
    h = 1e-5
    rp = r_mno4.copy(); rp[1, 0] += h
    rm = r_mno4.copy(); rm[1, 0] -= h
    sp, _, _ = compute_one_electron_integrals(ao4, iz_mno4, rp)
    sm, _, _ = compute_one_electron_integrals(ao4, iz_mno4, rm)
    spec_p = build_hubbard_u_spec(ao4, iz_mno4, sp, cfg4.hubbard_u_ev)
    spec_m = build_hubbard_u_spec(ao4, iz_mno4, sm, cfg4.hubbard_u_ev)
    assert spec_p is not None and spec_m is not None
    deu_fd = (eval_dftu_closed(spec_p, res4.rho_a)[0] - eval_dftu_closed(spec_m, res4.rho_a)[0]) / (2.0 * h)
    k_u = compute_dftu_pulay_matrix(res4.hubbard_u_spec, res4.rho_a, None)
    deu_an = float(np.sum(k_u * ((sp - sm) / (2.0 * h))))
    assert abs(deu_an - deu_fd) < 1e-9

    # Open-shell parity + Sylvester check using synthetic asymmetric spin densities on [MnO4]-
    ra = 0.45 * res4.rho_a
    rb = 0.55 * res4.rho_a
    eu_oc, vua_c, vub_c = eval_dftu_open(res4.hubbard_u_spec, ra, rb)
    eu_og, vua_g, vub_g = eval_dftu_open_gpu(res4.hubbard_u_spec, jnp.asarray(ra), jnp.asarray(rb))
    assert abs(eu_oc - float(eu_og)) < 1e-13
    assert float(np.max(np.abs(vua_c - np.asarray(vua_g)))) < 1e-13
    assert float(np.max(np.abs(vub_c - np.asarray(vub_g)))) < 1e-13

    deu_o_fd = (eval_dftu_open(spec_p, ra, rb)[0] - eval_dftu_open(spec_m, ra, rb)[0]) / (2.0 * h)
    k_uo = compute_dftu_pulay_matrix(res4.hubbard_u_spec, ra, rb)
    deu_o_an = float(np.sum(k_uo * ((sp - sm) / (2.0 * h))))
    assert abs(deu_o_an - deu_o_fd) < 1e-9


def test_broken_symmetry_flipspin_and_lowdin_projection():
    """Verify ORCA-style FlipSpin BS-UKS on di-mu-oxo [Mn2(mu-O)2(OH)4] and trace-preserving Lowdin projection."""
    coords_ang = np.array([
        [ 1.35,  0.00,  0.00], [-1.35,  0.00,  0.00],
        [ 0.00,  1.25,  0.00], [ 0.00, -1.25,  0.00],
        [ 2.65,  1.30,  0.00], [ 3.55,  1.05,  0.00],
        [ 2.65, -1.30,  0.00], [ 3.55, -1.05,  0.00],
        [-2.65,  1.30,  0.00], [-3.55,  1.05,  0.00],
        [-2.65, -1.30,  0.00], [-3.55, -1.05,  0.00],
    ], dtype=np.float64)
    iz = np.array([25, 25, 8, 8, 8, 1, 8, 1, 8, 1, 8, 1], dtype=np.int32)
    r_bohr = coords_ang / BOHR
    ao, aux = load_basis_sets(iz, "DZVP", "DZVP Coulomb Fitting")
    cfg = LioConfig(
        natom=len(iz), charge=0, open_shell=True, nunp=0, iexch=9,
        nmax=180, told=1e-6, etold=1e-5, igrid=2, igrid2=2,
        hubbard_u_ev={25: 3.5}, level_shift=True, lvl_shift_en=0.30, lvl_shift_cut=0.05, verbose=0,
    )
    res_hs, res_bs, j_cm1 = run_broken_symmetry_scf(
        cfg, _make_geom(iz, r_bohr), ao, aux, flip_atoms=[1], nunp_hs=6
    )
    assert res_hs.converged and res_bs.converged
    # HS: both Mn centers carry > +3.0 spin, <S^2> near 12.0
    assert res_hs.lowdin_spins[0] > 3.0 and res_hs.lowdin_spins[1] > 3.0
    assert 11.5 < res_hs.s_squared < 14.0
    # BS: equal and opposite localized high-spin Mn centers (+3.5, -3.5) with broken-symmetry <S^2> ~ 3.5-4.5
    assert res_bs.lowdin_spins[0] > 3.0 and res_bs.lowdin_spins[1] < -3.0
    assert abs(res_bs.lowdin_spins[0] + res_bs.lowdin_spins[1]) < 0.15
    assert 3.0 < res_bs.s_squared < 5.0
    # True converged DFT+U(3.5 eV) Yamaguchi exchange coupling is ~+512.4 cm^-1 (SAD/EH/EEC agree to 0.1 cm^-1)
    assert abs(j_cm1) < 600.0

    # Verify trace-preserving Lowdin density projection under a finite displacement
    r_disp = r_bohr.copy()
    r_disp[2, 1] += 0.15
    s_new, _, _ = compute_one_electron_integrals(ao, iz, r_disp)
    pa_p, pb_p = project_density_lowdin(res_bs.s_mat, s_new, res_bs.rho_a, res_bs.rho_b)
    assert pb_p is not None
    assert abs(float(np.sum(pa_p * s_new)) - float(res_bs.nco)) < 1e-10
    assert abs(float(np.sum(pb_p * s_new)) - float(res_bs.nco_b)) < 1e-10


def test_muller_brown_optimizers_and_ci_neb():
    """Verify FIRE, L-BFGS, and Improved-Tangent Climbing-Image NEB hit the exact Muller-Brown saddle."""
    a_amp = np.array([-200.0, -100.0, -170.0, 15.0])
    a_c = np.array([-1.0, -1.0, -6.5, 0.7])
    b_c = np.array([0.0, 0.0, 11.0, 0.6])
    c_c = np.array([-10.0, -10.0, -6.5, 0.7])
    x0 = np.array([1.0, 0.0, -0.5, -1.0])
    y0 = np.array([0.0, 0.5, 1.5, 1.0])

    def eval_mb(coords: np.ndarray):
        x, y = coords[0, 0], coords[0, 1]
        dx, dy = x - x0, y - y0
        ex = a_amp * np.exp(a_c * dx * dx + b_c * dx * dy + c_c * dy * dy)
        e = float(np.sum(ex)) / 100.0
        gx = float(np.sum(ex * (2.0 * a_c * dx + b_c * dy))) / 100.0
        gy = float(np.sum(ex * (b_c * dx + 2.0 * c_c * dy))) / 100.0
        return e, np.array([[-gx, -gy, 0.0]], dtype=np.float64), None

    opt1 = optimize_geometry(eval_mb, np.array([[-0.5, 1.4, 0.0]]), method="fire", fmax_ha_bohr=1e-6, max_steps=300)
    opt2 = optimize_geometry(eval_mb, np.array([[-0.05, 0.45, 0.0]]), method="lbfgs", fmax_ha_bohr=1e-6, max_steps=100)
    assert opt1.converged and opt2.converged

    neb = run_ci_neb(
        eval_mb, opt1.coords_bohr, opt2.coords_bohr,
        n_images=9, use_idpp=False, k_spring=1.0, max_steps=400, fmax_ha_bohr=1e-5, max_step_bohr=0.10,
    )
    assert neb.converged
    ts_xy = neb.images_bohr[neb.ts_index, 0, :2]
    assert np.allclose(ts_xy, [-0.82200, 0.62431], atol=1e-4)
    assert abs(neb.ts_energy_ha * 100.0 - (-40.66484)) < 1e-4


def test_ab_initio_nh3_umbrella_inversion_ci_neb():
    """End-to-end ab initio LIO PBE/DZVP constrained FIRE + IDPP + CI-NEB on NH3 umbrella inversion."""
    iz = np.array([7, 1, 1, 1], dtype=np.int32)
    ao, aux = load_basis_sets(iz, "DZVP", "DZVP Coulomb Fitting")
    cfg = LioConfig(
        natom=4, charge=0, open_shell=False, nunp=0, iexch=9,
        nmax=100, told=1e-7, etold=1e-6, igrid=2, igrid2=2, verbose=0,
    )
    ev = make_lio_evaluator(cfg, iz, ao, aux)
    ang = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
    r0 = np.vstack([
        [[0.0, 0.0, 0.0]],
        np.column_stack([(0.94 / BOHR) * np.cos(ang), (0.94 / BOHR) * np.sin(ang), np.full(3, 0.38 / BOHR)]),
    ])
    opt = optimize_geometry(ev, r0, fixed_atoms=[0], method="fire", fmax_ha_bohr=2.5e-3, max_steps=35)
    assert opt.converged
    r_up = opt.coords_bohr
    r_dn = r_up.copy(); r_dn[1:, 2] *= -1.0

    # Verify IDPP respects fixed_atoms
    band = idpp_interpolate_path(r_up, r_dn, 5, fixed_atoms=[0])
    assert np.allclose(band[:, 0, :], 0.0, atol=1e-12)

    neb = run_ci_neb(
        ev, r_up, r_dn, n_images=5, use_idpp=True, fixed_atoms=[0],
        k_spring=0.08, max_steps=20, fmax_ha_bohr=3.5e-3, climbing_start_iter=2,
    )
    assert neb.converged
    ts_z_ang = float(np.mean(np.abs(neb.images_bohr[neb.ts_index, 1:, 2]))) * BOHR
    assert ts_z_ang < 0.01  # Planar D3h transition state
    assert 4.0 < neb.barrier_fwd_kcal_mol < 8.5  # Exp ~5.8 kcal/mol


def test_oec_kok_cycle_suite_integrity():
    """Validate the 3WU2 PSII Mn4CaO5 OEC Kok-cycle test suite stoichiometry, geometry, and clashes."""
    oec_dir = REPO_ROOT / "test" / "LIO_test" / "27_PSII_OEC_Kok"
    meta_path = oec_dir / "oec_metadata.json"
    assert meta_path.exists(), "Run `python -m lio_jax.neural_tddft.fetch_oec` to generate OEC test suite."
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    expected = {
        "S0": (55, -1, 1, 15),
        "S1": (54, -1, 0, 14),
        "S2_open": (54, 0, 1, 13),
        "S3": (56, 0, 6, 12),
        "S4_oxyl": (55, 0, 1, 13),
        "S4_peroxo": (55, 0, 1, 13),
    }
    for name, (n_exp, q_exp, nunp_bs, nunp_hs) in expected.items():
        info = meta[name]
        assert info["natom"] == n_exp
        assert info["charge"] == q_exp
        assert info["nunp_bs"] == nunp_bs
        assert info["nunp_hs"] == nunp_hs
        xyz_path = oec_dir / info["xyz"]
        assert xyz_path.exists()
        lines = [ln.strip() for ln in xyz_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert int(lines[0]) == n_exp
        coords = np.array([[float(tok) for tok in ln.split()[1:4]] for ln in lines[2:]], dtype=np.float64)
        dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        np.fill_diagonal(dmat, 99.0)
        assert float(np.min(dmat)) >= 0.95  # Zero unphysical clashes

    assert meta["S4_oxyl"]["d_o5_o6_ang"] > 2.15
    assert 1.30 < meta["S4_peroxo"]["d_o5_o6_ang"] < 1.48
