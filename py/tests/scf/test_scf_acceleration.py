"""Unit & parity tests for SAD initial guess, Grassmann GDM, and BOMD density extrapolation/purification."""

from __future__ import annotations

import gc

import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from lio_jax.core.basis import load_basis_sets
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.constants import BOHR
from lio_jax.integrals import compute_one_electron_integrals
from lio_jax.interfaces.amber_server import MD_DENSITY_EXTRAP_WEIGHTS
from lio_jax.scf import (
    build_orthogonalizer_cpu,
    build_sad_initial_density,
    gdm_geodesic_rotate_gpu,
    gdm_pseudo_canon_gpu,
    get_electron_counts,
    purify_density_in_metric,
    run_scf,
)

ANG_TO_BOHR = 1.0 / BOHR


def _geom(iz: np.ndarray, rqm: np.ndarray) -> SystemGeometry:
    return SystemGeometry(
        iz=iz.astype(np.int32),
        rqm=rqm.astype(np.float64),
        rmm=np.zeros((0, 3), dtype=np.float64),
        pc_mm=np.zeros((0,), dtype=np.float64),
        geom_center=np.zeros(3, dtype=np.float64),
        iz_orig=iz.astype(np.int32),
    )


def test_sad_initial_guess_trace_invariance_and_convergence() -> None:
    """SAD guess preserves exact electron count, SO(3) energy invariance, and matches core-guess SCF energy."""
    # Neutral H2O (6-31G*) + SO(3) rotation invariance
    iz_w = np.array([8, 1, 1], dtype=np.int32)
    r_w = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.74, 0.57, 0.1]], dtype=np.float64) * ANG_TO_BOHR
    ao_w, aux_w = load_basis_sets(iz_w, "6-31G*", "DZVP Coulomb Fitting")
    cfg_sad = LioConfig(natom=3, igrid=2, igrid2=2, told=1e-9, etold=1e-9, initial_guess=0)
    cfg_eh = LioConfig(natom=3, igrid=2, igrid2=2, told=1e-9, etold=1e-9, initial_guess=2)

    s_mat, _, _ = compute_one_electron_integrals(ao_w, iz_w, r_w)
    nco, nco_b = get_electron_counts(iz_w, 0, 0, False)
    p_sad, _, _, _ = build_sad_initial_density(cfg_sad, _geom(iz_w, r_w), ao_w, nco, nco_b)
    assert abs(float(np.sum(p_sad * s_mat)) - 10.0) < 1.0e-10

    res_sad = run_scf(cfg_sad, _geom(iz_w, r_w), ao_w, aux_w)
    res_eh = run_scf(cfg_eh, _geom(iz_w, r_w), ao_w, aux_w)
    assert res_sad.converged and res_eh.converged
    assert abs(res_sad.total_energy - res_eh.total_energy) < 1.0e-7

    rot = Rotation.from_euler("xyz", [41.0, 67.0, 23.0], degrees=True).as_matrix()
    res_rot = run_scf(cfg_sad, _geom(iz_w, r_w @ rot.T), ao_w, aux_w)
    assert res_rot.converged
    assert abs(res_rot.total_energy - res_sad.total_energy) < 1.0e-5

    # Charged anion [OH]- + open-shell triplet O2
    iz_oh = np.array([8, 1], dtype=np.int32)
    r_oh = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]], dtype=np.float64) * ANG_TO_BOHR
    ao_oh, aux_oh = load_basis_sets(iz_oh, "6-31G*", "DZVP Coulomb Fitting")
    cfg_oh = LioConfig(natom=2, charge=-1, igrid=2, igrid2=2, told=1e-8, etold=1e-8)
    s_oh, _, _ = compute_one_electron_integrals(ao_oh, iz_oh, r_oh)
    nco_oh, nco_oh_b = get_electron_counts(iz_oh, -1, 0, False)
    p_oh, _, _, _ = build_sad_initial_density(cfg_oh, _geom(iz_oh, r_oh), ao_oh, nco_oh, nco_oh_b)
    assert abs(float(np.sum(p_oh * s_oh)) - 10.0) < 1.0e-10
    assert run_scf(cfg_oh, _geom(iz_oh, r_oh), ao_oh, aux_oh).converged

    iz_o2 = np.array([8, 8], dtype=np.int32)
    r_o2 = np.array([[0.0, 0.0, -0.61], [0.0, 0.0, 0.61]], dtype=np.float64) * ANG_TO_BOHR
    ao_o2, aux_o2 = load_basis_sets(iz_o2, "DZVP", "DZVP Coulomb Fitting")
    cfg_o2 = LioConfig(natom=2, open_shell=True, nunp=2, igrid=2, igrid2=2, told=1e-8, etold=1e-8)
    res_o2 = run_scf(cfg_o2, _geom(iz_o2, r_o2), ao_o2, aux_o2)
    assert res_o2.converged
    gc.collect()


def test_gdm_geodesic_unitarity_and_gradient_parity() -> None:
    """Grassmann geodesic `gdm_geodesic_rotate_gpu` preserves exact unitarity and exact directional derivative."""
    rng = np.random.default_rng(2026)
    m_on, n_occ = 24, 9
    n_virt = m_on - n_occ
    q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, (m_on, m_on)))
    a_sym = rng.normal(0.0, 0.5, (m_on, m_on))
    f_on = 0.5 * (a_sym + a_sym.T)

    c_occ_j = jnp.asarray(q_mat[:, :n_occ], dtype=jnp.float64)
    c_virt_j = jnp.asarray(q_mat[:, n_occ:], dtype=jnp.float64)
    f_on_j = jnp.asarray(f_on, dtype=jnp.float64)

    # Pseudo-canonicalization invariance: same projector P = C_occ @ C_occ.T and diagonal F_oo / F_vv
    co_pc, cv_pc, eo, ev, f_ov, _, _ = gdm_pseudo_canon_gpu(c_occ_j, c_virt_j, f_on_j)
    p0 = np.asarray(c_occ_j @ c_occ_j.T)
    p_pc = np.asarray(co_pc @ co_pc.T)
    assert np.max(np.abs(p_pc - p0)) < 1.0e-13
    assert np.max(np.abs(np.asarray(co_pc.T @ f_on_j @ co_pc) - np.diag(np.asarray(eo)))) < 1.0e-12
    assert np.max(np.abs(np.asarray(cv_pc.T @ f_on_j @ cv_pc) - np.diag(np.asarray(ev)))) < 1.0e-12

    # Geodesic unitarity at both moderate (Taylor fast path, ||G||_1 <= 1) and large (eigh fallback, ||G||_1 > 1) angles
    delta_small = rng.normal(0.0, 0.04, (n_occ, n_virt))
    co_s, cv_s = gdm_geodesic_rotate_gpu(co_pc, cv_pc, jnp.asarray(delta_small, dtype=jnp.float64))
    c_all_s = np.concatenate([np.asarray(co_s), np.asarray(cv_s)], axis=1)
    assert np.max(np.abs(c_all_s.T @ c_all_s - np.eye(m_on))) < 1.0e-13

    delta = rng.normal(0.0, 0.4, (n_occ, n_virt))
    co_new, cv_new = gdm_geodesic_rotate_gpu(co_pc, cv_pc, jnp.asarray(delta, dtype=jnp.float64))
    c_all = np.concatenate([np.asarray(co_new), np.asarray(cv_new)], axis=1)
    assert np.max(np.abs(c_all.T @ c_all - np.eye(m_on))) < 1.0e-13

    # Exact first-order directional derivative d/dt [2 * Tr(F_on C_occ(t) C_occ(t)^T)] |_{t=0} == <4 F_ov, delta>
    eps = 1.0e-6
    co_p, _ = gdm_geodesic_rotate_gpu(co_pc, cv_pc, jnp.asarray(eps * delta, dtype=jnp.float64))
    co_m, _ = gdm_geodesic_rotate_gpu(co_pc, cv_pc, jnp.asarray(-eps * delta, dtype=jnp.float64))
    e_p = float(2.0 * jnp.sum(f_on_j * (co_p @ co_p.T)))
    e_m = float(2.0 * jnp.sum(f_on_j * (co_m @ co_m.T)))
    fd_deriv = (e_p - e_m) / (2.0 * eps)
    an_deriv = float(np.sum((4.0 * np.asarray(f_ov)) * delta))
    assert abs(fd_deriv - an_deriv) < 1.0e-8


def test_bomd_extrapolation_and_mcweeny_metric_purification() -> None:
    """Wave-3 McWeeny metric purification preserves exact Tr(PS)=N_elec, idempotency, BS-DFT safety, and speeds BOMD."""
    iz = np.array([8, 1, 1], dtype=np.int32)
    r0 = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]], dtype=np.float64) * ANG_TO_BOHR
    ao_b, aux_b = load_basis_sets(iz, "6-31G*", "DGauss A2 DFT Coulomb Fitting")
    cfg = LioConfig(natom=3, iexch=9, igrid=1, igrid2=1, nmax=60, told=1e-6, timers=0)
    cfg.reconcile()

    # 1. Exact idempotency and Tr(PS) = N_elec after geometry displacement (both AO rho and covariant Q = P S)
    g0 = SystemGeometry(iz=iz, rqm=r0, rmm=np.zeros((0, 3)), pc_mm=np.zeros((0,)), geom_center=np.zeros(3))
    res0 = run_scf(cfg, g0, ao_b, aux_b, prefer_gpu_3c=True)
    r1 = r0.copy()
    r1[1, 0] += 0.03
    r1[2, 1] -= 0.02
    s1, _, _ = compute_one_electron_integrals(ao_b, iz, r1, rmax=16.0, normalize=True)
    x1, y1 = build_orthogonalizer_cpu(s1, use_lowdin=False)

    rho_pur_ao = purify_density_in_metric(res0.rho_a, x1, y1, res0.nco, 2.0, is_ps=False)
    rho_pur_ps = purify_density_in_metric(res0.rho_a @ res0.s_mat, x1, y1, res0.nco, 2.0, is_ps=True)
    for rp in (rho_pur_ao, rho_pur_ps):
        assert abs(float(np.trace(rp @ s1)) - 2.0 * res0.nco) < 1.0e-11
        assert np.max(np.abs((rp @ s1 @ rp) - 2.0 * rp)) < 1.0e-11

    # 2. Safety guard: non-idempotent guess (e.g., spin-flipped BS-DFT initial guess) passes through untouched
    bad_rho = 0.5 * res0.rho_a
    untouched = purify_density_in_metric(bad_rho, x1, y1, res0.nco, 2.0, is_ps=False)
    assert np.max(np.abs(untouched - bad_rho)) < 1.0e-14

    # 3. 10-step smooth BOMD trajectory: 4-point Lagrange + McWeeny purification slashes SCF iterations!
    disp = np.array([[0.0, 0.0, 0.0], [0.008, 0.003, 0.0], [-0.006, 0.004, 0.0]], dtype=np.float64)
    frames = [r0 + np.sin(0.25 * t) * disp for t in range(10)]
    cold_iters = []
    warm_iters = []
    hist: list[np.ndarray] = []
    for rf in frames:
        gf = SystemGeometry(iz=iz, rqm=rf, rmm=np.zeros((0, 3)), pc_mm=np.zeros((0,)), geom_center=np.zeros(3))
        rc = run_scf(cfg, gf, ao_b, aux_b, prefer_gpu_3c=True)
        cold_iters.append(rc.n_iterations)
        irho = None
        if len(hist) >= 1:
            nu = min(len(hist), 4)
            ws = MD_DENSITY_EXTRAP_WEIGHTS[nu]
            pred = sum((ws[k] * hist[-1 - k] for k in range(nu)), np.zeros_like(hist[-1]))
            irho = (pred, None)
        rw = run_scf(cfg, gf, ao_b, aux_b, init_rho_override=irho, prefer_gpu_3c=True)
        assert rw.converged
        assert abs(rw.total_energy - rc.total_energy) < 1.0e-6
        warm_iters.append(rw.n_iterations)
        hist.append(rw.rho_a.copy())
        if len(hist) > 4:
            hist.pop(0)
    assert float(np.mean(warm_iters[5:])) <= 0.65 * float(np.mean(cold_iters[5:]))


def test_anchored_incremental_fon_diis_and_gdm_parity() -> None:
    """Anchored FP32 residual `F_on` transform matches exact FP64 DIIS & GDM to < 1e-6 Ha."""
    from lio_jax.scf.diag import fock_ao_to_on_anchored_f64
    from lio_jax.scf.diis import (
        diis_setup_occ_anchored_closed_gpu,
        diis_setup_occ_anchored_open_gpu,
        diis_setup_occ_closed_gpu,
        diis_setup_occ_open_gpu,
    )
    from lio_jax.scf.gdm import (
        gdm_fock_and_grad_anchored_closed_gpu,
        gdm_fock_and_grad_anchored_open_gpu,
        gdm_fock_and_grad_closed_gpu,
        gdm_fock_and_grad_open_gpu,
    )

    rng = np.random.default_rng(707)
    m, nco_a, nco_b = 48, 14, 12
    a_tmp = rng.normal(0.0, 0.3, (m, m))
    s_mat = a_tmp.T @ a_tmp + 2.0 * np.eye(m)
    x_np, _ = build_orthogonalizer_cpu(s_mat, use_lowdin=True)
    q_a, _ = np.linalg.qr(rng.normal(0.0, 1.0, (m, m)))
    q_b, _ = np.linalg.qr(rng.normal(0.0, 1.0, (m, m)))

    def _sym(scale: float) -> np.ndarray:
        z = rng.normal(0.0, scale, (m, m))
        return 0.5 * (z + z.T)

    fa0 = _sym(1.5)
    fb0 = _sym(1.5)
    dfa_small = _sym(1.0e-3)
    dfb_small = _sym(1.0e-3)
    dfa_big = _sym(0.25)

    x_j = jnp.asarray(x_np, dtype=jnp.float64)
    fa0_j, fb0_j = jnp.asarray(fa0, dtype=jnp.float64), jnp.asarray(fb0, dtype=jnp.float64)
    fa1_j, fb1_j = jnp.asarray(fa0 + dfa_small, dtype=jnp.float64), jnp.asarray(fb0 + dfb_small, dtype=jnp.float64)
    fa_big_j = jnp.asarray(fa0 + dfa_big, dtype=jnp.float64)
    fon_a0_j = jnp.asarray(0.5 * (x_np.T @ fa0 @ x_np + (x_np.T @ fa0 @ x_np).T), dtype=jnp.float64)
    fon_b0_j = jnp.asarray(0.5 * (x_np.T @ fb0 @ x_np + (x_np.T @ fb0 @ x_np).T), dtype=jnp.float64)

    # 1. Direct helper: small dF uses fast FP32 (< 1e-6), big dF auto-falls back to exact FP64 (< 1e-13)
    fon_small, dfm_s = fock_ao_to_on_anchored_f64(fa1_j, x_j, fa0_j, fon_a0_j)
    fon_ref_s = x_np.T @ (fa0 + dfa_small) @ x_np
    assert float(jnp.max(jnp.abs(fon_small - fon_ref_s))) < 1.0e-6
    assert float(dfm_s) < 1.0e-2

    fon_big, dfm_b = fock_ao_to_on_anchored_f64(fa_big_j, x_j, fa0_j, fon_a0_j)
    fon_ref_b = x_np.T @ (fa0 + dfa_big) @ x_np
    assert float(jnp.max(jnp.abs(fon_big - fon_ref_b))) < 1.0e-12
    assert float(dfm_b) > 5.0e-2

    # 2. Closed- & open-shell DIIS parity
    co_a = jnp.asarray(q_a[:, :nco_a], dtype=jnp.float64)
    cv_a = jnp.asarray(q_a[:, nco_a:], dtype=jnp.float64)
    co_b = jnp.asarray(q_b[:, :nco_b], dtype=jnp.float64)
    cv_b = jnp.asarray(q_b[:, nco_b:], dtype=jnp.float64)
    z0 = jnp.asarray(0.0, dtype=jnp.float64)
    occ2 = jnp.asarray(2.0, dtype=jnp.float64)
    head = jnp.asarray(0, dtype=jnp.int32)

    fr_ref, er_ref, hp_ref = diis_setup_occ_closed_gpu(
        fa1_j, co_a, occ2, x_j, head,
        jnp.zeros((4, m, m), dtype=jnp.float64), jnp.zeros((4, m, m), dtype=jnp.float64),
        z0, z0, z0, use_f32=False,
    )
    fr_anc, er_anc, hp_anc = diis_setup_occ_anchored_closed_gpu(
        fa1_j, co_a, occ2, x_j, fa0_j, fon_a0_j, head,
        jnp.zeros((4, m, m), dtype=jnp.float64), jnp.zeros((4, m, m), dtype=jnp.float64),
        z0, z0, z0,
    )
    assert float(jnp.max(jnp.abs(fr_anc[0] - fr_ref[0]))) < 1.0e-6
    assert float(jnp.max(jnp.abs(er_anc[0] - er_ref[0]))) < 1.0e-6
    assert abs(float(hp_anc[3]) - float(hp_ref[3])) < 1.0e-6

    fra_r, _, frb_r, _, hpo_r = diis_setup_occ_open_gpu(
        fa1_j, fb1_j, co_a, co_b, x_j, head,
        jnp.zeros((4, m, m), dtype=jnp.float64), jnp.zeros((4, m, m), dtype=jnp.float64),
        jnp.zeros((4, m, m), dtype=jnp.float64), jnp.zeros((4, m, m), dtype=jnp.float64),
        z0, z0, z0, use_f32=False,
    )
    fra_a, _, frb_a, _, hpo_a = diis_setup_occ_anchored_open_gpu(
        fa1_j, fb1_j, co_a, co_b, x_j, fa0_j, fon_a0_j, fb0_j, fon_b0_j, head,
        jnp.zeros((4, m, m), dtype=jnp.float64), jnp.zeros((4, m, m), dtype=jnp.float64),
        jnp.zeros((4, m, m), dtype=jnp.float64), jnp.zeros((4, m, m), dtype=jnp.float64),
        z0, z0, z0,
    )
    assert float(jnp.max(jnp.abs(fra_a[0] - fra_r[0]))) < 1.0e-6
    assert float(jnp.max(jnp.abs(frb_a[0] - frb_r[0]))) < 1.0e-6
    assert abs(float(hpo_a[3]) - float(hpo_r[3])) < 1.0e-6
    assert abs(float(hpo_a[5]) - float(hpo_r[5])) < 1.0e-6

    # 3. Closed- & open-shell GDM parity (exact symmetric f_ov + anchored F_on)
    fon_gr, fov_gr, eo_gr, ev_gr, hpg_r = gdm_fock_and_grad_closed_gpu(
        fa1_j, co_a, cv_a, x_j, occ2, z0, z0, z0,
    )
    fon_ga, fov_ga, eo_ga, ev_ga, hpg_a = gdm_fock_and_grad_anchored_closed_gpu(
        fa1_j, co_a, cv_a, x_j, fa0_j, fon_a0_j, occ2, z0, z0, z0,
    )
    assert float(jnp.max(jnp.abs(fon_ga - fon_gr))) < 1.0e-6
    assert float(jnp.max(jnp.abs(fov_ga - fov_gr))) < 1.0e-6
    assert float(jnp.max(jnp.abs(eo_ga - eo_gr))) < 1.0e-6
    assert float(jnp.max(jnp.abs(ev_ga - ev_gr))) < 1.0e-5
    assert abs(float(hpg_a[3]) - float(hpg_r[3])) < 1.0e-6

    fa_gr, fova_gr, _, _, fb_gr, fovb_gr, _, _, hpgo_r = gdm_fock_and_grad_open_gpu(
        fa1_j, fb1_j, co_a, cv_a, co_b, cv_b, x_j, z0, z0, z0,
    )
    fa_ga, fova_ga, _, _, fb_ga, fovb_ga, _, _, hpgo_a = gdm_fock_and_grad_anchored_open_gpu(
        fa1_j, fb1_j, co_a, cv_a, co_b, cv_b, x_j, fa0_j, fon_a0_j, fb0_j, fon_b0_j, z0, z0, z0,
    )
    assert float(jnp.max(jnp.abs(fa_ga - fa_gr))) < 1.0e-6
    assert float(jnp.max(jnp.abs(fb_ga - fb_gr))) < 1.0e-6
    assert float(jnp.max(jnp.abs(fova_ga - fova_gr))) < 1.0e-6
    assert float(jnp.max(jnp.abs(fovb_ga - fovb_gr))) < 1.0e-6
    assert abs(float(hpgo_a[3]) - float(hpgo_r[3])) < 1.0e-6
