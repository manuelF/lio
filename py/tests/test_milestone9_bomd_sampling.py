"""Milestone 9 Unit Tests: Collective Variables, XL-BOMD, Umbrella Sampling, WHAM/MBAR & WT-MetaD."""

from __future__ import annotations

import numpy as np
import pytest

from lio_jax.core.basis import load_basis_sets
from lio_jax.core.config import LioConfig
from lio_jax.core.constants import BOHR
from lio_jax.workflows.neb import make_lio_evaluator
from lio_jax.workflows.sampling import (
    CVSpec,
    CompositeBias,
    HarmonicUmbrellaBias,
    HarmonicWallBias,
    WellTemperedMetadynamics,
    eval_cv_and_grad,
    run_bomd,
    solve_mbar,
    solve_wham,
)
from lio_jax.properties.thermochem import HA_TO_KCAL_MOL, KB_HA


def test_cv_exact_autodiff_vs_fd():
    """Verify exact JAX autodiff gradients for all 7 collective variable types vs central FD."""
    r = np.array(
        [
            [0.00, 0.00, 0.00],
            [2.00, 0.30, -0.10],
            [4.00, -0.20, 0.40],
            [5.40, 1.30, -0.80],
        ],
        dtype=np.float64,
    )
    # Build 3 reference path frames for path_s / path_z
    r_ref = np.stack([r * 0.9, r, r * 1.1], axis=0)
    specs = [
        CVSpec("bond", (0, 1), units="bohr"),
        CVSpec("bond", (0, 1), units="ang"),
        CVSpec("bond_diff", (0, 1, 1, 2), units="ang"),
        CVSpec("bond_sum", (0, 1, 2, 3), units="bohr"),
        CVSpec("coord_num", (0, 1, 2, 3), units="bohr", params={"r0": float(np.linalg.norm(r[1] - r[0])), "n": 6, "m": 12}),
        CVSpec("angle", (0, 1, 2)),
        CVSpec("dihedral", (0, 1, 2, 3)),
        CVSpec("path_s", (0, 1, 2, 3), params={"ref_coords": r_ref, "lam": 1.5}),
        CVSpec("path_z", (0, 1, 2, 3), params={"ref_coords": r_ref, "lam": 1.5}),
    ]
    h = 1e-5
    for spec in specs:
        val, g_ana = eval_cv_and_grad(r, spec)
        assert np.isfinite(val) and np.all(np.isfinite(g_ana))
        g_fd = np.zeros_like(r)
        for a in range(len(r)):
            for d in range(3):
                rp, rm = r.copy(), r.copy()
                rp[a, d] += h
                rm[a, d] -= h
                vp, _ = eval_cv_and_grad(rp, spec)
                vm, _ = eval_cv_and_grad(rm, spec)
                g_fd[a, d] = (vp - vm) / (2.0 * h)
        err = float(np.max(np.abs(g_ana - g_fd)))
        assert err < 1e-8, f"CV {spec.kind}({spec.units}) grad mismatch: max_err={err:.2e}"


def test_bomd_nve_conservation_and_baoab_equipartition():
    """Verify ab initio PBE/DZVP NVE XL-BOMD energy conservation & 300 K BAOAB Langevin equipartition."""
    # 1. Ab initio PBE/DZVP microcanonical NVE XL-BOMD on stretched H2
    iz = np.array([1, 1], dtype=np.int32)
    r0 = np.array([[0.0, 0.0, 0.0], [1.58, 0.0, 0.0]], dtype=np.float64)  # stretched from ~1.42 Bohr
    ao_basis, aux_basis = load_basis_sets(iz, "DZVP", "DZVP Coulomb Fitting")
    cfg = LioConfig(
        natom=2, charge=0, open_shell=False, iexch=9, basis_set="DZVP",
        fitting_set="DZVP Coulomb Fitting", told=1e-10, etold=1e-10, verbose=0,
    )
    eval_fn = make_lio_evaluator(cfg, iz, ao_basis, aux_basis)
    cv_bond = CVSpec("bond", (0, 1), units="bohr", name="r_HH")

    res_nve = run_bomd(
        eval_fn,
        r0,
        iz,
        n_steps=25,
        dt_fs=0.25,
        temperature_k=0.0,
        gamma_fs_inv=0.0,
        velocities_init_au=np.zeros((2, 3), dtype=np.float64),
        record_cvs=[cv_bond],
        use_xl_bomd=True,
    )
    e_swing = float(np.ptp(res_nve.e_pot_ha))
    e_drift = float(np.max(np.abs(res_nve.e_tot_ha - res_nve.e_tot_ha[0])))
    assert e_swing > 3e-3, f"Expected substantial H2 vibrational swing, got {e_swing}"
    assert e_drift < 3e-4, f"NVE energy drift too large: {e_drift:.3e} Ha (swing={e_swing:.3e})"

    # 2. 300 K BAOAB Langevin equipartition on harmonic oscillator (fixed atom 0, mobile atom 1)
    k_ho = 0.05  # Ha/Bohr^2

    def _ho_eval(coords: np.ndarray, extra=None):
        dr = coords[1] - coords[0]
        e = 0.5 * k_ho * float(np.dot(dr, dr))
        f = np.zeros_like(coords)
        f[1] = -k_ho * dr
        f[0] = k_ho * dr
        return e, f, extra

    res_nvt = run_bomd(
        _ho_eval,
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        np.array([6, 6], dtype=np.int32),
        n_steps=2000,
        dt_fs=1.0,
        temperature_k=300.0,
        gamma_fs_inv=0.05,
        fixed_atoms=[0],
        seed=7,
    )
    t_mean = float(np.mean(res_nvt.temperatures_k[200:]))
    assert 260.0 < t_mean < 340.0, f"300 K BAOAB equipartition drifted: mean T={t_mean:.1f} K"


def test_umbrella_sampling_wham_mbar_and_wt_metad_exact_pmf():
    """Verify Umbrella Sampling + WHAM + MBAR and WT-MetaD accurately recover an exact asymmetric double-well PMF."""
    # Exact 1D asymmetric double well on atom 1's x-coordinate (atom 0 fixed at x = -5.0 Bohr):
    #   xi = r_01 - 5.0 = x_1 in [-1.5, +1.5] Bohr
    #   V_true(xi) = E_b * ((xi^2 - 1)^2 + 0.20 * xi),  E_b = 4.5 kcal/mol (barrier ~ 4.7 kcal/mol!)
    e_b_kcal = 4.5
    e_b_ha = e_b_kcal / HA_TO_KCAL_MOL
    k_perp = 2.0  # stiff harmonic confinement in y, z so 1D PMF == V_true(xi) exactly!

    def _v_true_kcal(xi: np.ndarray) -> np.ndarray:
        v = e_b_kcal * (((xi * xi - 1.0) ** 2) + 0.20 * xi)
        return v - float(np.min(v))

    def _dw_eval(coords: np.ndarray, extra=None):
        x, y, z = float(coords[1, 0]), float(coords[1, 1]), float(coords[1, 2])
        e = e_b_ha * (((x * x - 1.0) ** 2) + 0.20 * x) + 0.5 * k_perp * (y * y + z * z)
        fx = -e_b_ha * (4.0 * x * (x * x - 1.0) + 0.20)
        fy = -k_perp * y
        fz = -k_perp * z
        return e, np.array([[0.0, 0.0, 0.0], [fx, fy, fz]], dtype=np.float64), extra

    iz = np.array([8, 1], dtype=np.int32)
    cv_x = CVSpec("bond", (0, 1), units="bohr", name="d01")  # d01 = x + 5.0 when y=z~0!

    # --- Part A: 11 Umbrella Windows + WHAM & MBAR ---
    centers_x = np.linspace(-1.25, 1.25, 11)
    centers_d = centers_x + 5.0
    kappa_ha = 0.055  # ~ 34.5 kcal/(mol*Bohr^2)
    win_samples: list[np.ndarray] = []

    for idx_w, (cx, cd) in enumerate(zip(centers_x, centers_d)):
        r_start = np.array([[-5.0, 0.0, 0.0], [cx, 0.0, 0.0]], dtype=np.float64)
        umb = HarmonicUmbrellaBias(cv_x, center=cd, kappa_ha=kappa_ha)
        traj = run_bomd(
            _dw_eval,
            r_start,
            iz,
            n_steps=650,
            dt_fs=0.6,
            temperature_k=300.0,
            gamma_fs_inv=0.05,
            fixed_atoms=[0],
            bias=umb,
            record_cvs=[cv_x],
            use_xl_bomd=False,
            seed=100 + idx_w,
        )
        # Discard 150-step equilibration
        win_samples.append(traj.cv_trajs["d01"][150:] - 5.0)

    wham = solve_wham(
        win_samples, centers_x, np.full_like(centers_x, kappa_ha),
        temperature_k=300.0, n_bins=36, xi_range=(-1.25, 1.25), n_bootstrap=20,
    )
    assert wham["converged"]

    # Build MBAR reduced potential matrix u_{k, n} = 0.5 * beta * kappa * (x_n - c_k)^2
    beta_ha = 1.0 / (KB_HA * 300.0)
    x_all = np.concatenate(win_samples)
    n_k = [len(s) for s in win_samples]
    u_kn = 0.5 * beta_ha * kappa_ha * ((x_all[None, :] - centers_x[:, None]) ** 2)
    mbar = solve_mbar(u_kn, n_k, xi_all=x_all, n_bins=36, xi_range=(-1.25, 1.25), temperature_k=300.0)
    assert mbar["converged"]

    # Compare both WHAM and MBAR against exact analytical V_true(xi) on [-1.15, +1.15]
    xb = wham["xi_bins"]
    mask = (np.abs(xb) <= 1.15) & np.isfinite(wham["pmf_kcal_mol"]) & np.isfinite(mbar["pmf_kcal_mol"])
    v_exact = _v_true_kcal(xb[mask])
    v_wham = wham["pmf_kcal_mol"][mask]
    v_wham = v_wham - float(np.min(v_wham))
    v_mbar = mbar["pmf_kcal_mol"][mask]
    v_mbar = v_mbar - float(np.min(v_mbar))

    rmse_wham = float(np.sqrt(np.mean((v_wham - v_exact) ** 2)))
    rmse_mbar = float(np.sqrt(np.mean((v_mbar - v_exact) ** 2)))
    wham_mbar_diff = float(np.sqrt(np.mean((v_wham - v_mbar) ** 2)))
    assert rmse_wham < 0.35, f"WHAM PMF RMSE too large: {rmse_wham:.3f} kcal/mol"
    assert rmse_mbar < 0.35, f"MBAR PMF RMSE too large: {rmse_mbar:.3f} kcal/mol"
    assert wham_mbar_diff < 0.15, f"WHAM vs MBAR discrepancy: {wham_mbar_diff:.3f} kcal/mol"
    assert np.all(np.isfinite(wham["pmf_std_kcal_mol"][mask]))

    # --- Part B: Well-Tempered Metadynamics (`WT-MetaD`) on the same double well ---
    wtm = WellTemperedMetadynamics(
        cv_x,
        height_ha=0.0008,
        sigmas=0.14,
        bias_factor_gamma=6.0,
        temperature_k=300.0,
        stride=12,
    )
    wall = HarmonicWallBias(cv_x, lower=3.5, upper=6.5, kappa_ha=0.2)
    comp = CompositeBias([wtm, wall])
    traj_m = run_bomd(
        _dw_eval,
        np.array([[-5.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
        iz,
        n_steps=4000,
        dt_fs=0.6,
        temperature_k=300.0,
        gamma_fs_inv=0.05,
        fixed_atoms=[0],
        bias=comp,
        record_cvs=[cv_x],
        use_xl_bomd=False,
        seed=99,
    )
    # Must cross barrier multiple times (visiting both x < -0.7 and x > +0.7!)
    x_traj = traj_m.cv_trajs["d01"] - 5.0
    assert np.min(x_traj) < -0.8 and np.max(x_traj) > 0.8
    fes_grid_x = np.linspace(-1.1, 1.1, 45)
    fes_wtm = wtm.reconstruct_fes_kcal(fes_grid_x + 5.0)
    v_ex_m = _v_true_kcal(fes_grid_x)
    rmse_wtm = float(np.sqrt(np.mean((fes_wtm - v_ex_m) ** 2)))
    assert rmse_wtm < 0.85, f"WT-MetaD FES RMSE too large: {rmse_wtm:.3f} kcal/mol"
