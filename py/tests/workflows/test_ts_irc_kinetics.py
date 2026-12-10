"""Milestone 8 Unit Tests: P-RFO Saddle Optimization, GS2 IRC, Asymmetric Eckart Tunneling & Catalytic Kinetics."""

from __future__ import annotations

import math

import numpy as np

from lio_jax.core.basis import load_basis_sets
from lio_jax.core.config import LioConfig
from lio_jax.core.constants import BOHR
from lio_jax.properties.thermochem import (
    HA_TO_KCAL_MOL,
    KB_HA,
    compute_eyring_rate,
    eckart_tunneling_factor,
)
from lio_jax.workflows.kinetics import compute_michaelis_menten, solve_catalytic_cycle
from lio_jax.workflows.neb import make_lio_evaluator
from lio_jax.workflows.ts_irc import optimize_transition_state_prfo, run_irc


def _muller_brown_eval(coords: np.ndarray, extra=None):
    """Analytic 2D Müller-Brown surface embedded in 1-atom 3D coordinates (z harmonic)."""
    x, y, z = float(coords[0, 0]), float(coords[0, 1]), float(coords[0, 2])
    a_c = np.array([-200.0, -100.0, -170.0, 15.0])
    a = np.array([-1.0, -1.0, -6.5, 0.7])
    b = np.array([0.0, 0.0, 11.0, 0.6])
    c = np.array([-10.0, -10.0, -6.5, 0.7])
    x0 = np.array([1.0, 0.0, -0.5, -1.0])
    y0 = np.array([0.0, 0.5, 1.5, 1.0])

    dx = x - x0
    dy = y - y0
    ex = np.exp(a * dx * dx + b * dx * dy + c * dy * dy)
    e = float(np.sum(a_c * ex)) + 50.0 * z * z
    gx = float(np.sum(a_c * ex * (2.0 * a * dx + b * dy)))
    gy = float(np.sum(a_c * ex * (b * dx + 2.0 * c * dy)))
    gz = 100.0 * z
    forces = np.array([[-gx, -gy, -gz]], dtype=np.float64)
    return e, forces, extra


def test_prfo_and_irc_muller_brown_analytic():
    """Verify exact P-RFO saddle convergence & GS2 IRC connectivity on Müller-Brown surface."""
    iz = np.array([1], dtype=np.int32)
    r_init = np.array([[-0.72, 0.52, 0.08]], dtype=np.float64)
    prfo = optimize_transition_state_prfo(
        _muller_brown_eval,
        r_init,
        iz,
        max_steps=30,
        grad_tol=1e-6,
        rms_tol=1e-6,
        max_step_bohr=0.12,
        project_tr=False,
    )
    assert prfo.converged
    assert prfo.n_imaginary == 1
    assert abs(prfo.coords_bohr[0, 0] - (-0.82200156)) < 1e-4
    assert abs(prfo.coords_bohr[0, 1] - 0.62431280) < 1e-4
    assert abs(prfo.coords_bohr[0, 2]) < 1e-5
    assert abs(prfo.energy_ha - (-40.6648435)) < 1e-4

    # Trace GS2 IRC forward and backward from exact saddle
    irc = run_irc(
        _muller_brown_eval,
        prfo.coords_bohr,
        iz,
        prfo.ts_mode_mw,
        step_size_mw=0.05,
        max_steps_per_side=40,
        grad_tol_mw=0.2,
    )
    assert irc.ts_index > 0 and irc.n_forward > 5 and irc.n_reverse > 5
    # Energy must strictly decrease moving away from TS in both directions
    assert np.all(np.diff(irc.energies_ha[irc.ts_index:]) <= 1e-5)
    assert np.all(np.diff(irc.energies_ha[: irc.ts_index + 1]) >= -1e-5)
    # Endpoints must drop into the two connected Müller-Brown minima (~ -146.70 and -80.77)
    end_e = sorted([irc.energies_ha[0], irc.energies_ha[-1]])
    assert end_e[0] < -140.0 and end_e[1] < -80.0, f"Unexpected IRC basin energies: {end_e}"


def test_ab_initio_nh3_prfo_and_irc():
    """Verify ab initio PBE/DZVP P-RFO planar TS convergence & symmetric IRC on NH3 inversion."""
    iz = np.array([7, 1, 1, 1], dtype=np.int32)
    r_nh = 1.02
    # Start perturbed off-plane (z_N = 0.14 A)
    coords_ang = np.array(
        [
            [0.0, 0.0, 0.14],
            [r_nh, 0.0, 0.0],
            [-0.5 * r_nh, 0.5 * math.sqrt(3.0) * r_nh, 0.0],
            [-0.5 * r_nh, -0.5 * math.sqrt(3.0) * r_nh, 0.0],
        ],
        dtype=np.float64,
    )
    r_init = coords_ang / BOHR
    ao_basis, aux_basis = load_basis_sets(iz, "DZVP", "DZVP Coulomb Fitting")
    cfg = LioConfig(
        natom=4, charge=0, open_shell=False, iexch=9, basis_set="DZVP",
        fitting_set="DZVP Coulomb Fitting", told=1e-9, etold=1e-9, verbose=0,
    )
    eval_fn = make_lio_evaluator(cfg, iz, ao_basis, aux_basis)

    prfo = optimize_transition_state_prfo(
        eval_fn,
        r_init,
        iz,
        max_steps=18,
        grad_tol=1.5e-4,
        rms_tol=1.0e-4,
        max_step_bohr=0.12,
        hess_step_bohr=0.01,
    )
    assert prfo.converged, f"NH3 P-RFO did not converge: last={prfo.history[-1]}"
    assert prfo.n_imaginary == 1
    assert -1300.0 < prfo.imag_freq_cm1 < -600.0, f"Unexpected NH3 imag freq {prfo.imag_freq_cm1}"
    # Converged TS must be planar (N out-of-plane distance < 0.004 Bohr ~ 0.002 A)
    r_ts = prfo.coords_bohr
    v1 = r_ts[2] - r_ts[1]
    v2 = r_ts[3] - r_ts[1]
    n_hat = np.cross(v1, v2)
    n_hat /= np.linalg.norm(n_hat)
    z_out = abs(float(np.dot(r_ts[0] - r_ts[1], n_hat)))
    assert z_out < 4e-3, f"NH3 TS not planar: z_out={z_out:.5f} Bohr"

    # Trace short symmetric GS2 IRC forward and reverse from planar TS
    irc = run_irc(
        eval_fn,
        r_ts,
        iz,
        prfo.ts_mode_mw,
        step_size_mw=0.25,
        max_steps_per_side=5,
        grad_tol_mw=5e-4,
    )
    # Forward & reverse must be energetically symmetric (umbrella double-well!) and lower than TS
    assert irc.n_forward >= 3 and irc.n_reverse >= 3
    e_ts = irc.energies_ha[irc.ts_index]
    assert irc.energies_ha[0] < e_ts - 1e-3 and irc.energies_ha[-1] < e_ts - 1e-3
    assert abs(irc.energies_ha[0] - irc.energies_ha[-1]) < 3e-4


def test_eckart_tunneling_limits_and_kie():
    """Verify exact Eckart quantum transmission limits, Wigner convergence, deep tunneling & H/D KIE."""
    # 1. Weak tunneling high-T / low-nu limit matches Wigner to < 0.5%
    eck_weak = eckart_tunneling_factor(15.0, 15.0, 150.0, temperature_k=298.15)
    assert abs(eck_weak["kappa_eckart"] - eck_weak["kappa_wigner"]) / eck_weak["kappa_wigner"] < 5e-3
    # Exact analytical barrier-top transmission for finite symmetric Eckart barrier: 1 / (1 + exp(-pi^2/(4*alpha)))
    p_top_exact = 1.0 / (1.0 + math.exp(-(math.pi ** 2) / (4.0 * eck_weak["alpha_1"])))
    assert abs(eck_weak["p_at_barrier_top"] - p_top_exact) < 1e-4

    # 2. Deep proton tunneling: Eckart >> Wigner, and large primary H/D KIE
    nu_h = 1500.0
    nu_d = nu_h / math.sqrt(2.0)
    eck_h = eckart_tunneling_factor(14.0, 16.0, nu_h, temperature_k=298.15)
    eck_d = eckart_tunneling_factor(14.0, 16.0, nu_d, temperature_k=298.15)
    assert eck_h["kappa_eckart"] > 3.0 * eck_h["kappa_wigner"]
    assert eck_h["kappa_eckart"] > eck_d["kappa_eckart"] > 1.0
    # Combine ZPE shift (~1.1 kcal/mol) + Eckart tunneling ratio for total H/D KIE
    r_h = compute_eyring_rate(14.0, 298.15, imag_freq_cm1=nu_h, dv_rev_kcal_mol=16.0, tunneling_model="eckart")
    r_d = compute_eyring_rate(15.1, 298.15, imag_freq_cm1=nu_d, dv_rev_kcal_mol=17.1, tunneling_model="eckart")
    kie_eck = r_h["k_tst_s"] / r_d["k_tst_s"]
    assert kie_eck > 15.0, f"Expected deep tunneling KIE > 15, got {kie_eck:.2f}"
    assert r_h["kappa_eckart"] > r_d["kappa_eckart"]

    # 3. Overflow safety at massive barrier (alpha > 300)
    eck_big = eckart_tunneling_factor(80.0, 85.0, 500.0, temperature_k=298.15)
    assert np.isfinite(eck_big["kappa_eckart"]) and eck_big["kappa_eckart"] > 1.0


def test_catalytic_cycle_energetic_span_drc_and_mm():
    """Verify Kozuch-Shaik TOF vs exact steady-state master equation, Campbell DRC & Michaelis-Menten."""
    int_names = ["E", "ES", "EI", "EP"]
    g_int = [0.0, -2.5, -4.0, -6.2]
    ts_names = ["TS_bind", "TS_chem", "TS_hydr", "TS_rel"]
    g_ts = [8.5, 13.8, 10.2, 6.5]
    dg_rxn = -8.0
    kappas = [1.0, 2.8, 1.3, 1.0]
    t_k = 298.15

    res = solve_catalytic_cycle(int_names, g_int, ts_names, g_ts, dg_rxn, temperature_k=t_k, ts_kappas=kappas)

    # 1. Verify exact parity with direct linear steady-state master equation K p = 0
    rt_kcal = KB_HA * t_k * HA_TO_KCAL_MOL
    pref = (1.380649e-23 * t_k) / 6.62607015e-34
    n = len(int_names)
    kf = np.zeros(n)
    kr = np.zeros(n)
    for i in range(n):
        g_next = g_int[i + 1] if (i + 1 < n) else (g_int[0] + dg_rxn)
        kf[i] = kappas[i] * pref * math.exp(-(g_ts[i] - g_int[i]) / rt_kcal)
        kr[i] = kappas[i] * pref * math.exp(-(g_ts[i] - g_next) / rt_kcal)
    k_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        j = (i + 1) % n
        k_mat[j, i] += kf[i]
        k_mat[i, i] -= kf[i]
        k_mat[i, j] += kr[i]
        k_mat[j, j] -= kr[i]
    # Replace last row with normalization sum(p) = 1
    a_lin = k_mat.copy()
    a_lin[-1, :] = 1.0
    rhs = np.zeros(n)
    rhs[-1] = 1.0
    p_lin = np.linalg.solve(a_lin, rhs)
    tof_lin = kf[0] * p_lin[0] - kr[0] * p_lin[1]
    assert abs(res["tof_s"] - tof_lin) / tof_lin < 1e-10
    for i, nm in enumerate(int_names):
        assert abs(res["steady_state_populations"][nm] - p_lin[i]) < 1e-10

    # 2. Verify exact Campbell DRC sum rules & numerical FD sensitivity
    assert abs(sum(res["x_rc_ts"].values()) - 1.0) < 1e-12
    assert abs(sum(res["x_rc_intermediates"].values()) - (-1.0)) < 1e-12
    assert res["tdi_name"] == "ES" and res["tdts_name"] == "TS_chem"
    eps = 1e-5
    for j, tnm in enumerate(ts_names):
        gp, gm = list(g_ts), list(g_ts)
        gp[j] -= eps * rt_kcal  # +eps in (-G/RT)
        gm[j] += eps * rt_kcal
        tp = solve_catalytic_cycle(int_names, g_int, ts_names, gp, dg_rxn, temperature_k=t_k, ts_kappas=kappas)["tof_s"]
        tm = solve_catalytic_cycle(int_names, g_int, ts_names, gm, dg_rxn, temperature_k=t_k, ts_kappas=kappas)["tof_s"]
        fd_drc = (math.log(tp) - math.log(tm)) / (2.0 * eps)
        assert abs(fd_drc - res["x_rc_ts"][tnm]) < 1e-6

    # 3. Verify exact hyperbolic Michaelis-Menten curve v([S]) == k_cat [S] / (K_M + [S])
    mm = compute_michaelis_menten(
        int_names, g_int, ts_names, g_ts, dg_rxn, substrate_step_index=0,
        temperature_k=t_k, ts_kappas=kappas, product_conc_m=1e-12, product_step_index=3,
    )
    v_pred = mm["k_cat_s"] * mm["conc_s_m"] / (mm["k_m_m"] + mm["conc_s_m"])
    rel_err = np.max(np.abs(mm["tof_s"] - v_pred) / np.maximum(v_pred, 1e-30))
    assert rel_err < 1e-4, f"Michaelis-Menten hyperbola deviation: {rel_err}"
