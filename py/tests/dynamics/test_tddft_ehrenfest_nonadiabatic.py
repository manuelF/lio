"""Tests for MO-basis RT-TDDFT, analytic LR-XC/cRPA kernels, Ehrenfest, MM bath, and MASH/FSSH."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.dynamics.diff_tddft import propagate_exact_tddft
from lio_jax.dynamics.ehrenfest import (
    build_vibronic_model,
    compute_dds_berry_force,
    compute_ehrenfest_basis_forces,
    compute_lowdin_dmat,
    compute_overlap_grad_and_bmat,
    load_vibronic_model,
    propagate_ehrenfest_exact,
    rollout_vibronic_ehrenfest,
    rollout_vibronic_ehrenfest_batched,
    rollout_vibronic_thermal_ensemble,
    save_vibronic_model,
)
from lio_jax.dynamics.response_kernels import (
    apply_aux_xc_kernel,
    apply_crpa_screening_correction,
    apply_exact_mo_xc_kernel,
    build_crpa_screening,
    build_exact_aux_xc_kernel,
)
from lio_jax.dynamics.tddft import load_td_fields
from lio_jax.dynamics.tddft_mo import (
    PulseParams,
    compute_filon_field_matrix,
    compute_quantum_invariants,
    eval_pulse_waveform,
    expm_unitary_pade6,
    expm_unitary_ps12,
    prepare_tddft_system,
)
from lio_jax.ml.data import generate_trajectory
from lio_jax.ml.model import (
    ActiveSpaceSpec,
    build_streaming_field_nodes,
    prepare_fast_tddft_propagator,
    rollout_unitary_streaming_field,
)
from lio_jax.workflows.optimal_control import verify_tddft_gradients

REPO_ROOT = Path(__file__).resolve().parents[3]
LIO_TEST = REPO_ROOT / "test" / "LIO_test"


def test_expm_unitary_invariants_and_zero_grad():
    key = jax.random.PRNGKey(0)
    a = jax.random.normal(key, (10, 10), dtype=jnp.float64) + 1j * jax.random.normal(
        jax.random.PRNGKey(1), (10, 10), dtype=jnp.float64
    )
    h = 0.5 * (a + jnp.conj(a.T))
    u_ref = jax.scipy.linalg.expm(-1j * 0.25 * h)

    for fn, n_sq in [(expm_unitary_pade6, 2), (expm_unitary_ps12, 3)]:
        u = fn(h, dt=0.25, sign=-1.0, n_sq=n_sq)
        unit_err = float(jnp.linalg.norm(u @ jnp.conj(u.T) - jnp.eye(10)))
        ref_err = float(jnp.linalg.norm(u - u_ref))
        assert unit_err < 1e-13, f"{fn.__name__} unitarity error {unit_err}"
        assert ref_err < 1e-13, f"{fn.__name__} expm parity error {ref_err}"

        # Degenerate zero-matrix gradient must be finite (no eigh NaN!)
        g0 = jax.grad(lambda x: jnp.real(jnp.sum(jnp.abs(fn(x, 0.2, -1.0, n_sq)) ** 2)))(
            jnp.zeros((6, 6), dtype=jnp.complex128)
        )
        assert bool(jnp.all(jnp.isfinite(g0)))


def test_filon_quadrature_exactness_and_hermiticity():
    eps = jnp.asarray([-260.0, -15.0, -0.4, 0.15, 1.2], dtype=jnp.float64)
    d_raw = jax.random.normal(jax.random.PRNGKey(2), (3, 5, 5), dtype=jnp.float64)
    dip = 0.5 * (d_raw + jnp.swapaxes(d_raw, -1, -2))
    pulse = PulseParams.chirped_pulse((0.02, -0.015, 0.025), t0=0.12, sigma=0.07, omega=0.6, chirp=0.4, phase=0.2)
    dt_m = 0.20

    t_sub = jnp.linspace(0.0, dt_m, 25)
    e_sub = eval_pulse_waveform(pulse, t_sub)
    v_filon = compute_filon_field_matrix(eps, dip, e_sub, dt_m, sign=-1.0)
    assert float(jnp.linalg.norm(v_filon - jnp.conj(v_filon.T))) < 1e-14

    t_fine = jnp.linspace(0.0, dt_m, 4001)
    tau_fine = t_fine - 0.5 * dt_m
    e_fine = eval_pulse_waveform(pulse, t_fine)
    omega = eps[:, None] - eps[None, :]
    integ = jnp.einsum("td,dab->tab", e_fine, dip) * jnp.exp(1j * tau_fine[:, None, None] * omega[None, :, :])
    v_ref = jnp.trapezoid(integ, t_fine, axis=0) / dt_m
    assert float(jnp.linalg.norm(v_filon - v_ref)) < 1e-3

    # Verify AD differentiability w.r.t. e_samples
    g_e = jax.grad(lambda e: jnp.real(jnp.sum(jnp.abs(compute_filon_field_matrix(eps, dip, e, dt_m, -1.0)) ** 2)))(e_sub)
    assert bool(jnp.all(jnp.isfinite(g_e))) and float(jnp.linalg.norm(g_e)) > 0.0


def test_exact_tddft_parity_05_tddftfield(hcl_rks_system):
    d = LIO_TEST / "05_TDDFTField"
    pulse = PulseParams.from_lio_field_spec(load_td_fields(hcl_rks_system.cfg, d))
    n_steps = 500
    dt = 0.002
    t = jnp.arange(n_steps, dtype=jnp.float64) * dt
    out = propagate_exact_tddft(
        hcl_rks_system,
        eval_pulse_waveform(pulse, t),
        dt,
        stride=1,
        return_densities=True,
        e_mid_series=eval_pulse_waveform(pulse, t + 0.5 * dt),
    )
    ref = np.loadtxt(d / "dipole_moment_td.ok")[:n_steps, 1:4]
    dips = np.asarray(out["dipoles"])[1:]
    rmse_z = float(np.sqrt(np.mean((dips[:, 2] - ref[:, 2]) ** 2)))
    assert rmse_z < 1e-5, f"Exact MO-basis TDDFT parity RMSE_z={rmse_z}"

    inv = compute_quantum_invariants(out["rhos"], hcl_rks_system.n_elec, hcl_rks_system.occ_scale)
    assert inv["hermiticity_max"] < 1e-11
    assert inv["trace_err_max"] < 1e-11
    assert inv["idempotency_max"] < 1e-11


def test_differentiable_tddft_gradients_rks_and_uks(h2o_system):
    g_rks = verify_tddft_gradients(h2o_system, n_steps=10, dt_au=0.02)
    assert g_rks["rel_err"] < 1e-5, f"RKS AD grad check failed: {g_rks}"

    d_uks = LIO_TEST / "07_TDDFTHCL"
    sys_uks = prepare_tddft_system(d_uks, "chloride.in", "chloride.xyz", int_basis=True, xc_float32=False, sign=-1.0)
    g_uks = verify_tddft_gradients(sys_uks, n_steps=10, dt_au=0.01)
    assert g_uks["rel_err"] < 1e-5, f"UKS AD grad check failed: {g_uks}"


def test_exact_mo_and_aux_xc_kernel_parity_rks_and_uks(h2o_system, hcl_uks_system):
    # 1. ExactMOXCKernel operator & zero-training OOD trajectory parity on both RKS (H2O) and UKS (HCl)
    for label, sys_obj, dt_fine, macro_k in [
        ("rks_h2o", h2o_system, 0.004, 25),
        ("uks_hcl", hcl_uks_system, 0.004, 25),
    ]:
        dt_m = dt_fine * macro_k
        space, cfg, params, info = prepare_fast_tddft_propagator(sys_obj, dt_m, xc_mode="exact_mo")
        assert info["xc_mode"] == "exact_mo"
        assert space.k_xc_mo is not None

        pulse = PulseParams.chirped_pulse((0.015, -0.012, 0.018), t0=1.2, sigma=0.45, omega=0.18, chirp=0.01, phase=0.4)
        samp = generate_trajectory(
            sys_obj, space, f"ood_{label}", pulse, n_macro=40, macro_k=macro_k, dt_fine=dt_fine, compute_xc_targets=True
        )
        # Operator-level parity against exact nonlinear PBE Delta V_xc
        r_mat = jnp.real(samp.rhos_act[1:] - space.rho0[None, ...])
        pred_dv = jax.vmap(lambda ri: apply_exact_mo_xc_kernel(space.k_xc_mo, space, ri))(r_mat)
        op_rel = float(jnp.linalg.norm(pred_dv - samp.dv_xc_targets) / (jnp.linalg.norm(samp.dv_xc_targets) + 1e-12))
        assert op_rel < 0.01, f"{label} ExactMOXCKernel op RMSE too high: {op_rel:.4f}"

        # Zero-training OOD dipole rollout parity
        ef, ec1, ec12 = build_streaming_field_nodes(pulse, 40, dt_m, q_sub=25)
        out = rollout_unitary_streaming_field(params, cfg, space, ef, ec1, ec12, check_invariants_every=10)
        dp = np.asarray(out["dipoles"])[1:] - np.asarray(out["dipoles"])[0:1]
        dr = np.asarray(samp.dipoles)[1:] - np.asarray(samp.dipoles)[0:1]
        nrmse = float(np.sqrt(np.mean((dp - dr) ** 2)) / (np.sqrt(np.mean(dr ** 2)) + 1e-12))
        corr = float(np.corrcoef(dp.reshape(-1), dr.reshape(-1))[0, 1])
        assert nrmse < 0.01, f"{label} zero-training ExactMO OOD NRMSE={nrmse:.4f}"
        assert corr > 0.9995, f"{label} zero-training ExactMO OOD corr={corr:.6f}"
        assert float(out["trace_err_max"]) < 1e-11
        assert float(out["idempotency_max"]) < 1e-11

    # 2. AuxXCKernel symmetry + dense-vs-sparse-tiled parity (fp64)
    k_dense = build_exact_aux_xc_kernel(h2o_system, m_dtype="fp64", spatial_prune_threshold=10**9)
    k_sparse = build_exact_aux_xc_kernel(h2o_system, m_dtype="fp64", spatial_prune_threshold=0)
    m_d = np.asarray(k_dense.m_xc)
    m_s = np.asarray(k_sparse.m_xc)
    sym_err = float(np.linalg.norm(m_d[0, 0] - m_d[0, 0].T) / (np.linalg.norm(m_d[0, 0]) + 1e-12))
    sp_diff = float(np.linalg.norm(m_d - m_s) / (np.linalg.norm(m_d) + 1e-12))
    assert sym_err < 1e-12, f"AuxXCKernel asymmetry: {sym_err}"
    assert sp_diff < 1e-5, f"AuxXCKernel dense vs sparse mismatch: {sp_diff}"

    # Verify apply_aux_xc_kernel matches explicit contraction
    c_test = jnp.asarray(np.random.default_rng(1).normal(size=(1, h2o_system.md)), dtype=jnp.float64)
    y_ker = apply_aux_xc_kernel(k_dense.m_xc, c_test, k_dense.m_xc_scale)
    y_ref = jnp.einsum("stij,tj->si", k_dense.m_xc, c_test)
    assert float(jnp.max(jnp.abs(y_ker - y_ref))) < 1e-13


def test_crpa_screening_properties_and_truncated_window(h2o_system):
    dt_m = 0.10
    win = (1, 12)  # truncated active window (R=11 < M=19, leaving 1 core + 7 virtuals in rest space)
    space_t = ActiveSpaceSpec.from_system(h2o_system, dt_m, active_window=win, build_rij=True, q_dtype="fp64")
    ker_aux = build_exact_aux_xc_kernel(h2o_system, m_dtype="fp64")
    crpa = build_crpa_screening(
        h2o_system, space_t, m_xc=np.asarray(ker_aux.m_xc), rank=16, screen_xc=True, u_dtype=jnp.float64
    )

    # 1. Background static polarizability tensor alpha_rest_0 must be symmetric PSD with positive trace
    alpha = np.asarray(crpa.alpha_rest_0, dtype=np.float64)
    assert float(np.linalg.norm(alpha - alpha.T) / (np.linalg.norm(alpha) + 1e-12)) < 1e-5
    evals = np.linalg.eigvalsh(0.5 * (alpha + alpha.T))
    assert float(np.min(evals)) > -1e-10
    assert float(np.trace(alpha)) > 0.0

    # 2. Screening operator -U U^T must be strictly negative semi-definite and symmetric
    u = np.asarray(crpa.u_scr, dtype=np.float64)
    assert u.shape[0] == h2o_system.md and u.shape[1] > 0
    c_rand = jnp.asarray(np.random.default_rng(7).normal(size=(1, h2o_system.md)), dtype=jnp.float64)
    dc_scr = apply_crpa_screening_correction(crpa.u_scr, c_rand)
    quad = float(jnp.sum(c_rand * dc_scr))
    assert quad <= 1e-14, f"cRPA screening quadratic form must be <= 0, got {quad}"

    # 3. Dressed dipole operator must remain symmetric in active MO indices
    dm = np.asarray(crpa.dip_mo_dressed)
    assert dm.shape == (1, 3, space_t.r_dim, space_t.r_dim)
    assert float(np.max(np.abs(dm - np.swapaxes(dm, -1, -2)))) < 1e-12

    # 4. Rollout with cRPA screening preserves quantum invariants to machine precision
    sp_crpa, cfg_crpa, p_crpa, info = prepare_fast_tddft_propagator(
        h2o_system, dt_m, active_window=win, xc_mode="aux_kernel", use_crpa=True, crpa_rank=16
    )
    assert cfg_crpa.use_crpa_screening and sp_crpa.u_crpa_scr is not None
    assert "crpa_rank_eff" in info and info["crpa_rank_eff"] > 0
    pulse = PulseParams.gaussian_kick((0.02, -0.015, 0.02), t0=0.2, sigma=0.02, windowed=False)
    ef, ec1, ec12 = build_streaming_field_nodes(pulse, 20, dt_m, q_sub=16)
    out = rollout_unitary_streaming_field(p_crpa, cfg_crpa, sp_crpa, ef, ec1, ec12, check_invariants_every=5)
    assert float(out["trace_err_max"]) < 1e-11
    assert float(out["idempotency_max"]) < 1e-11


def test_ehrenfest_overlap_grad_lowdin_dmat_and_berry_zero_work(h2o_system, hcl_uks_system):
    from lio_jax.dynamics.ehrenfest import _build_geometry_state, _eval_fock_and_energy_at_geom
    from lio_jax.forces import compute_all_forces
    from lio_jax.integrals import compute_one_electron_integrals

    rng = np.random.default_rng(123)
    eps = 1e-6

    for sys in (h2o_system, hcl_uks_system):
        rqm0 = np.asarray(sys.geom.rqm, dtype=np.float64)
        vel = rng.normal(0.0, 2e-3, size=rqm0.shape)
        b_grad, b_mat = compute_overlap_grad_and_bmat(sys.ao_basis, rqm0, vel, normalize=bool(sys.cfg.norm))
        s0, _, _ = compute_one_electron_integrals(
            sys.ao_basis, sys.geom.iz, rqm0, rmax=sys.cfg.rmax, normalize=bool(sys.cfg.norm)
        )

        # 1. Analytical dS/dR and dS/dt match central finite differences to < 1e-9
        sp_t, _, _ = compute_one_electron_integrals(
            sys.ao_basis, sys.geom.iz, rqm0 + eps * vel, rmax=sys.cfg.rmax, normalize=bool(sys.cfg.norm)
        )
        sm_t, _, _ = compute_one_electron_integrals(
            sys.ao_basis, sys.geom.iz, rqm0 - eps * vel, rmax=sys.cfg.rmax, normalize=bool(sys.cfg.norm)
        )
        assert float(np.max(np.abs((sp_t - sm_t) / (2.0 * eps) - (b_mat + b_mat.T)))) < 1e-9

        for a in range(len(rqm0)):
            mask_a = (sys.ao_basis.func_atom == a).astype(np.float64)
            rp = rqm0.copy(); rp[a, 0] += eps
            rm = rqm0.copy(); rm[a, 0] -= eps
            sp, _, _ = compute_one_electron_integrals(sys.ao_basis, sys.geom.iz, rp, rmax=sys.cfg.rmax, normalize=bool(sys.cfg.norm))
            sm, _, _ = compute_one_electron_integrals(sys.ao_basis, sys.geom.iz, rm, rmax=sys.cfg.rmax, normalize=bool(sys.cfg.norm))
            ds_an = b_grad[0] * mask_a[None, :] + (b_grad[0] * mask_a[None, :]).T
            assert float(np.max(np.abs((sp - sm) / (2.0 * eps) - ds_an))) < 1e-9

        # 2. Lowdin D_mat is strictly antisymmetric and matches FD of X^T B X + X^{-1} dX/dt
        x0, xinv0, d_mat = compute_lowdin_dmat(s0, b_mat)
        assert float(np.max(np.abs(d_mat + d_mat.T))) < 1e-14

        def _low_x(s):
            ev, ec = np.linalg.eigh(0.5 * (s + s.T))
            return (ec * (1.0 / np.sqrt(ev))[None, :]) @ ec.T

        d_fd = x0 @ b_mat @ x0 + xinv0 @ ((_low_x(sp_t) - _low_x(sm_t)) / (2.0 * eps))
        assert float(np.max(np.abs(d_mat - d_fd))) < 1e-8

        # 3. Equilibrium Pulay parity vs compute_all_forces AND exact zero Berry work
        gst = _build_geometry_state(sys, rqm0, xc_float32=False)
        if not sys.open_shell:
            p0_ao = (np.asarray(sys.c_mo_a) @ np.asarray(sys.rho0_mo_a) @ np.asarray(sys.c_mo_a).T)[None]
            w_eq = 2.0 * (np.asarray(sys.c_mo_a)[:, : sys.nco] * np.asarray(sys.eps_a)[: sys.nco][None, :]) @ np.asarray(sys.c_mo_a)[:, : sys.nco].T
        else:
            p0_ao = np.stack([
                np.asarray(sys.c_mo_a) @ np.asarray(sys.rho0_mo_a) @ np.asarray(sys.c_mo_a).T,
                np.asarray(sys.c_mo_b) @ np.asarray(sys.rho0_mo_b) @ np.asarray(sys.c_mo_b).T,
            ], axis=0)
            w_eq = (
                (np.asarray(sys.c_mo_a)[:, : sys.nco] * np.asarray(sys.eps_a)[: sys.nco][None, :]) @ np.asarray(sys.c_mo_a)[:, : sys.nco].T
                + (np.asarray(sys.c_mo_b)[:, : sys.nco_b] * np.asarray(sys.eps_b)[: sys.nco_b][None, :]) @ np.asarray(sys.c_mo_b)[:, : sys.nco_b].T
            )
        f0_ao, _, _ = _eval_fock_and_energy_at_geom(sys, gst, p0_ao, np.zeros(3))
        g_w, _ = compute_all_forces(
            sys.ao_basis, sys.aux_basis, gst["coulomb"], gst["xc_cache"], sys.geom.iz, rqm0,
            np.real(p0_ao[0]), np.real(p0_ao[1]) if sys.open_shell else None, w_eq,
            rmax=sys.cfg.rmax, rmaxs=sys.cfg.rmaxs, normalize=bool(sys.cfg.norm),
        )
        g_0, _ = compute_all_forces(
            sys.ao_basis, sys.aux_basis, gst["coulomb"], gst["xc_cache"], sys.geom.iz, rqm0,
            np.real(p0_ao[0]), np.real(p0_ao[1]) if sys.open_shell else None, np.zeros_like(w_eq),
            rmax=sys.cfg.rmax, rmaxs=sys.cfg.rmaxs, normalize=bool(sys.cfg.norm),
        )
        f_pulay_ehr = compute_ehrenfest_basis_forces(
            sys.ao_basis, rqm0, np.zeros_like(vel), p0_ao, f0_ao, gst["s_inv"], gst["b_grad"], np.zeros_like(b_mat),
            sign=sys.sign, normalize=bool(sys.cfg.norm),
        )
        assert float(np.max(np.abs(-(g_w - g_0) - f_pulay_ehr))) < 1e-5

        z = rng.normal(0.0, 0.05, size=(sys.m, sys.m))
        p_im = z - z.T
        p_cplx = p0_ao.copy()
        p_cplx[0] = p_cplx[0] + 1j * p_im
        f_tot = compute_ehrenfest_basis_forces(
            sys.ao_basis, rqm0, vel, p_cplx, f0_ao, gst["s_inv"], gst["b_grad"], b_mat,
            sign=sys.sign, normalize=bool(sys.cfg.norm),
        )
        f_dds = compute_dds_berry_force(sys.ao_basis, rqm0, vel, p_im, normalize=bool(sys.cfg.norm))
        assert abs(float(np.sum(vel * (f_tot - f_pulay_ehr)))) < 1e-15
        assert abs(float(np.sum(vel * f_dds))) < 1e-15


def test_ehrenfest_exact_energy_conservation_rks_and_uks(h2o_system, hcl_uks_system):
    import lio_jax.dynamics.ehrenfest as ehr_mod

    pulse = PulseParams.gaussian_kick(amp_xyz=(0.04, 0.03, 0.035), t0=1.0, sigma=0.3, t_start=0.0, t_end=3.0)

    for sys in (h2o_system, hcl_uks_system):
        # Moving-nuclei Tier-1 Ehrenfest: field-free energy conservation & unitarity
        res = propagate_ehrenfest_exact(
            sys, pulse, n_nuc_steps=12, dt_nuc_au=1.0, n_el_sub=10,
            temp_k=300.0, seed=7, xc_float32=False,
        )
        e_ff = res.e_tot_ha[4:]
        assert float(np.max(np.abs(e_ff - e_ff[0]))) < 5e-5
        assert res.trace_err_max < 1e-11
        assert res.idempotency_max < 1e-11

    # Clamped-nuclei limit matches exact fixed-nuclei propagate_exact_tddft on HCl UKS
    dt_el = 0.05
    t_grid = jnp.arange(60, dtype=jnp.float64) * dt_el
    ref = propagate_exact_tddft(
        hcl_uks_system,
        eval_pulse_waveform(pulse, t_grid),
        dt_el,
        stride=1,
        return_densities=False,
        e_mid_series=eval_pulse_waveform(pulse, t_grid + 0.5 * dt_el),
    )
    orig_m = ehr_mod.get_atomic_masses_au
    try:
        ehr_mod.get_atomic_masses_au = lambda iz: orig_m(iz) * 1e12
        clamped = propagate_ehrenfest_exact(
            hcl_uks_system, pulse, n_nuc_steps=3, dt_nuc_au=1.0, n_el_sub=20, temp_k=0.0, xc_float32=False
        )
    finally:
        ehr_mod.get_atomic_masses_au = orig_m
    dip_ref = np.asarray(ref["dipoles"])
    assert float(np.max(np.abs(dip_ref - clamped.dipoles_debye))) < 1e-5


def test_vibronic_ehrenfest_matches_exact_and_thermal_broadening(hcl_uks_system, tmp_path):
    # Build exact full-Hessian VibronicModel on HCl UKS and verify serialization round-trip
    space, cfg, params, _ = prepare_fast_tddft_propagator(
        hcl_uks_system, dt_macro=0.05, xc_mode="exact_mo", precision="fp64"
    )
    vib = build_vibronic_model(hcl_uks_system, space, cfg, params, xc_float32=False, verbose=False)
    assert vib.method == "full_hessian"
    assert vib.n_modes == 1
    # Physical PBE/DZVP H-Cl stretch frequency (~2900-3200 cm^-1)
    assert 2700.0 < float(vib.freqs_bo_cm1[0]) < 3400.0
    assert float(np.max(np.abs(vib.d_mo + np.swapaxes(vib.d_mo, -1, -2)))) < 1e-14

    cache_p = tmp_path / "hcl_vib.npz"
    save_vibronic_model(cache_p, vib)
    vib2 = load_vibronic_model(cache_p)
    assert np.allclose(vib.g_mo, vib2.g_mo, atol=1e-14)
    assert np.allclose(vib.omega_eff_au, vib2.omega_eff_au, atol=1e-14)

    # 1. Symplectic total energy conservation with both G_k and D_k active
    pulse = PulseParams.gaussian_kick(amp_xyz=(0.05, 0.03, 0.04), t0=1.0, sigma=0.3, t_start=0.0, t_end=3.0)
    n_mac = 600  # 30 a.u.
    ef, ec1, ec12 = build_streaming_field_nodes(pulse, n_mac, cfg.dt_macro, q_sub=16)
    res_t2 = rollout_vibronic_ehrenfest(
        params, cfg, space, vib, ef, ec1, ec12,
        p0=np.array([0.04]), include_g0=True, include_nac=True, record_coords=True,
    )
    et_ff = np.asarray(res_t2["e_tot_t"])[80:]
    assert float(np.max(np.abs(et_ff - et_ff[0]))) < 5e-6
    assert float(res_t2["trace_err_max"]) < 1e-10
    assert float(res_t2["idempotency_max"]) < 1e-10

    # 2. Bond-length trajectory matches Tier-1 exact full-geometry Ehrenfest!
    res_t1 = propagate_ehrenfest_exact(
        hcl_uks_system, pulse, n_nuc_steps=15, dt_nuc_au=2.0, n_el_sub=20, temp_k=0.0, xc_float32=False
    )
    res_t2_0 = rollout_vibronic_ehrenfest(
        params, cfg, space, vib, ef, ec1, ec12, include_g0=True, include_nac=True, record_coords=True
    )
    r_t1 = np.linalg.norm(res_t1.coords_bohr[:, 1] - res_t1.coords_bohr[:, 0], axis=-1)
    c_t2 = np.asarray(res_t2_0["coords_bohr"])[::40]
    r_t2 = np.linalg.norm(c_t2[:, 1] - c_t2[:, 0], axis=-1)
    dr1 = r_t1 - r_t1[0]
    dr2 = r_t2 - r_t2[0]
    assert float(np.corrcoef(dr1, dr2)[0, 1]) > 0.99
    assert abs(dr1[-1] - dr2[-1]) / max(abs(dr1[-1]), 1e-8) < 0.05

    # 3. 300 K Wigner thermal ensemble introduces physical vibronic coherence damping
    sp20, cfg20, p20, _ = prepare_fast_tddft_propagator(
        hcl_uks_system, dt_macro=0.2, xc_mode="exact_mo", precision="fp64"
    )
    p_kick = PulseParams.gaussian_kick(amp_xyz=(0.005, 0.005, 0.005), t0=0.1, sigma=0.004, t_start=0.0, t_end=0.2)
    n_l = 1200
    ef_l, ec1_l, ec12_l = build_streaming_field_nodes(p_kick, n_l, 0.2, q_sub=16)
    cl_d = np.asarray(rollout_unitary_streaming_field(p20, cfg20, sp20, ef_l, ec1_l, ec12_l)["dipoles"])
    ens = rollout_vibronic_thermal_ensemble(
        p20, cfg20, sp20, vib, p_kick, n_l, n_traj=8, temp_k=300.0, sampling="wigner", seed=0, batch_size=8
    )
    assert ens["trace_err_max"] < 1e-9
    assert ens["idempotency_max"] < 1e-9
    d_cl = cl_d - cl_d[0:1]
    d_en = ens["dipoles_induced_mean"] - ens["dipoles_induced_mean"][0:1]
    coh_cl = float(np.sqrt(np.mean(d_cl[-250:] ** 2)) / np.sqrt(np.mean(d_cl[20:270] ** 2)))
    coh_en = float(np.sqrt(np.mean(d_en[-250:] ** 2)) / np.sqrt(np.mean(d_en[20:270] ** 2)))
    assert coh_en < coh_cl * 0.92, f"Expected 300 K thermal decoherence: coh_en={coh_en:.3f} vs coh_cl={coh_cl:.3f}"


def test_batched_blas3_ehrenfest_matches_single_and_fused_bg(hcl_uks_system):
    dt = 0.2
    pulse = PulseParams.gaussian_kick(amp_xyz=(0.01, 0.008, 0.006), t0=0.2, sigma=0.01, t_start=0.0, t_end=0.4)
    ef, ec1, ec12 = build_streaming_field_nodes(pulse, 40, dt, q_sub=16)

    for xc_mode, prec, tol_d, tol_q in [
        ("exact_mo", "fp64", 1e-12, 1e-13),
        ("aux_kernel", "fp32_psi64", 2e-5, 2e-5),
    ]:
        sp, cfg, pr, _ = prepare_fast_tddft_propagator(
            hcl_uks_system, dt_macro=dt, xc_mode=xc_mode, precision=prec
        )
        vib = build_vibronic_model(hcl_uks_system, sp, cfg, pr, xc_float32=False, verbose=False)
        q_b = np.array([[0.8], [-0.5], [0.8], [-0.5]], dtype=np.float64)
        p_b = np.array([[0.03], [-0.02], [0.03], [-0.02]], dtype=np.float64)
        fmask = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)

        res_bat = rollout_vibronic_ehrenfest_batched(
            pr, cfg, sp, vib, ef, ec1, ec12, q_b, p_b, field_mask=fmask, include_g0=False
        )
        z_ef, z_c1, z_c12 = jnp.zeros_like(ef), jnp.zeros_like(ec1), jnp.zeros_like(ec12)
        for bi in range(4):
            use_f = fmask[bi] > 0.5
            res_s = rollout_vibronic_ehrenfest(
                pr, cfg, sp, vib,
                ef if use_f else z_ef, ec1 if use_f else z_c1, ec12 if use_f else z_c12,
                q0=q_b[bi], p0=p_b[bi], include_g0=False,
            )
            dd = float(np.max(np.abs(np.asarray(res_bat["dipoles"][bi]) - np.asarray(res_s["dipoles"]))))
            dq = float(np.max(np.abs(np.asarray(res_bat["q_t"][bi]) - np.asarray(res_s["q_t"]))))
            assert dd < tol_d, f"[{xc_mode}/{prec}] batched vs single dipole diff={dd:.3e}"
            assert dq < tol_q, f"[{xc_mode}/{prec}] batched vs single q diff={dq:.3e}"


def test_vibronic_anharmonicity_and_full_keff_accuracy_vs_tier1(hcl_uks_system, tmp_path):
    sp, cfg, pr, _ = prepare_fast_tddft_propagator(
        hcl_uks_system, dt_macro=0.05, xc_mode="exact_mo", precision="fp64"
    )
    vib = build_vibronic_model(hcl_uks_system, sp, cfg, pr, xc_float32=False, include_anharmonic=True, verbose=False)
    assert vib.k_eff_mat is not None and vib.k_eff_mat.shape == (1, 1)
    assert vib.c3_au is not None and abs(float(vib.c3_au[0])) > 1e-6
    assert vib.c4_au is not None and float(vib.c4_au[0]) > 0.0
    assert vib.g2_mo is not None and vib.g2_mo.shape == vib.g_mo.shape

    # Verify full serialization round-trip of k_eff_mat, c3_au, c4_au, g2_mo
    cp = tmp_path / "hcl_vib_anharm.npz"
    save_vibronic_model(cp, vib)
    vib2 = load_vibronic_model(cp)
    assert np.allclose(vib.k_eff_mat, vib2.k_eff_mat, atol=1e-14)
    assert np.allclose(vib.c3_au, vib2.c3_au, atol=1e-14)
    assert np.allclose(vib.c4_au, vib2.c4_au, atol=1e-14)
    assert np.allclose(vib.g2_mo, vib2.g2_mo, atol=1e-14)

    # Large-amplitude stretch (max|dr| ~ 0.15 Bohr) vs Tier-1 exact full-geometry Ehrenfest!
    pulse = PulseParams.gaussian_kick(amp_xyz=(0.04, 0.03, 0.03), t0=1.0, sigma=0.3, t_start=0.0, t_end=3.0)
    p0_big = np.array([0.22], dtype=np.float64)
    v0_big = np.einsum("k,kac->ac", p0_big, vib.modes_cart)
    r_t1 = propagate_ehrenfest_exact(
        hcl_uks_system, pulse, n_nuc_steps=100, dt_nuc_au=0.5, n_el_sub=5, init_vel_au=v0_big, xc_float32=False
    )
    ef, ec1, ec12 = build_streaming_field_nodes(pulse, 1000, 0.05, q_sub=16)
    r_lin = rollout_vibronic_ehrenfest(
        pr, cfg, sp, vib, ef, ec1, ec12, p0=p0_big, include_g0=True, include_anharmonic=False, record_coords=True
    )
    r_anh = rollout_vibronic_ehrenfest(
        pr, cfg, sp, vib, ef, ec1, ec12, p0=p0_big, include_g0=True, include_anharmonic=True, record_coords=True
    )
    dr1 = np.linalg.norm(r_t1.coords_bohr[:, 1] - r_t1.coords_bohr[:, 0], axis=-1)
    dr1 -= dr1[0]
    c_lin = np.asarray(r_lin["coords_bohr"])[::10]
    c_anh = np.asarray(r_anh["coords_bohr"])[::10]
    dr_lin = np.linalg.norm(c_lin[:, 1] - c_lin[:, 0], axis=-1)
    dr_lin -= dr_lin[0]
    dr_anh = np.linalg.norm(c_anh[:, 1] - c_anh[:, 0], axis=-1)
    dr_anh -= dr_anh[0]
    rmse_lin = float(np.sqrt(np.mean((dr1 - dr_lin) ** 2)))
    rmse_anh = float(np.sqrt(np.mean((dr1 - dr_anh) ** 2)))
    corr_anh = float(np.corrcoef(dr1, dr_anh)[0, 1])
    assert rmse_anh < 3e-4, f"Expected anharmonic RMSE < 3e-4 Bohr, got {rmse_anh:.3e}"
    assert rmse_anh < 0.25 * rmse_lin, f"Expected >=4x anharmonic improvement: anh={rmse_anh:.3e} vs lin={rmse_lin:.3e}"
    assert corr_anh > 0.9999


def test_range_separated_hybrid_scf_forces_and_rt_tddft_parity():
    from lio_jax.dynamics.diff_tddft import propagate_exact_tddft
    from lio_jax.dynamics.tddft_mo import prepare_tddft_system
    from lio_jax.forces import compute_all_forces
    from lio_jax.integrals import compute_exchange_ri_k
    from lio_jax.ml.model import (
        apply_lr_exchange_from_space,
        build_streaming_field_nodes,
        prepare_fast_tddft_propagator,
        rollout_unitary_streaming_field,
    )
    from lio_jax.scf import run_scf

    agua_dir = Path(__file__).resolve().parents[3] / "test/LIO_test/00_agua"
    hcl_dir = Path(__file__).resolve().parents[3] / "test/LIO_test/07_TDDFTHCL"

    # 1. RKS LC-wPBE (omega=0.40) widens HOMO-LUMO gap & converges cleanly
    sys_pbe = prepare_tddft_system(agua_dir, "agua.in", "agua.xyz")
    sys_lc = prepare_tddft_system(agua_dir, "agua.in", "agua.xyz", omega_rs=0.40, hf_alpha=0.0, hf_beta=1.0)
    gap_pbe = float(sys_pbe.eps_a[sys_pbe.nco] - sys_pbe.eps_a[sys_pbe.nco - 1])
    gap_lc = float(sys_lc.eps_a[sys_lc.nco] - sys_lc.eps_a[sys_lc.nco - 1])
    assert gap_lc > gap_pbe + 0.15

    # 2. UKS LC-wPBE converges cleanly on open-shell HCl
    sys_hcl_lc = prepare_tddft_system(hcl_dir, "chloride.in", "chloride.xyz", omega_rs=0.40, hf_alpha=0.0, hf_beta=1.0)
    assert sys_hcl_lc.open_shell and float(sys_hcl_lc.eps_a[sys_hcl_lc.nco - 1]) < -0.40

    # 3. Exact analytical CAM-PBE (alpha=0.15, beta=0.85, omega=0.40) forces vs finite differences
    sys_cam = prepare_tddft_system(agua_dir, "agua.in", "agua.xyz", omega_rs=0.40, hf_alpha=0.15, hf_beta=0.85)
    c_a = np.asarray(sys_cam.c_mo_a, dtype=np.float64)
    p0_ao = c_a @ np.asarray(jnp.real(sys_cam.rho0_mo_a), dtype=np.float64) @ c_a.T
    w_eq = 2.0 * (c_a[:, : sys_cam.nco] * np.asarray(sys_cam.eps_a)[: sys_cam.nco][None, :]) @ c_a[:, : sys_cam.nco].T
    g_an, _ = compute_all_forces(
        sys_cam.ao_basis, sys_cam.aux_basis, sys_cam.coulomb, sys_cam.xc_cache,
        sys_cam.geom.iz, sys_cam.geom.rqm, p0_ao, None, w_eq,
        rmax=sys_cam.cfg.rmax, rmaxs=sys_cam.cfg.rmaxs, normalize=bool(sys_cam.cfg.norm),
    )
    eps_fd = 1e-3
    g_fd_0 = np.zeros(3, dtype=np.float64)
    for c_i in range(3):
        geom_p = dataclasses.replace(sys_cam.geom, rqm=sys_cam.geom.rqm.copy())
        geom_m = dataclasses.replace(sys_cam.geom, rqm=sys_cam.geom.rqm.copy())
        geom_p.rqm[0, c_i] += eps_fd
        geom_m.rqm[0, c_i] -= eps_fd
        ep = run_scf(sys_cam.cfg, geom_p, sys_cam.ao_basis, sys_cam.aux_basis).total_energy
        em = run_scf(sys_cam.cfg, geom_m, sys_cam.ao_basis, sys_cam.aux_basis).total_energy
        g_fd_0[c_i] = (ep - em) / (2.0 * eps_fd)
    assert float(np.max(np.abs(g_an[0] - g_fd_0))) < 2e-3

    # 4. Direct low-rank B_ex operator & 5x GL4-IP RT-TDDFT parity vs exact full-AO RI-K oracle
    sp, cfg, par, info = prepare_fast_tddft_propagator(sys_lc, dt_macro=0.10)
    assert info["lr_exch_mode"] == "direct"
    rng = np.random.default_rng(7)
    dr_re = rng.normal(size=(1, sp.r_dim, sp.r_dim))
    dr_re = 0.5 * (dr_re + np.swapaxes(dr_re, -1, -2))
    dr_im = rng.normal(size=(1, sp.r_dim, sp.r_dim))
    dr_im = 0.5 * (dr_im - np.swapaxes(dr_im, -1, -2))
    dr_c = jnp.asarray(dr_re + 1j * dr_im, dtype=jnp.complex128)
    k_fast = apply_lr_exchange_from_space(sp, dr_c)
    c_act = sys_lc.c_mo_a[:, sp.lo:sp.hi]
    k_ex_ao = -(1.0 / sys_lc.occ_scale) * compute_exchange_ri_k(sys_lc.exch_lr_fit, rho_s=(c_act @ dr_c[0] @ c_act.T))
    k_exact = (c_act.T @ k_ex_ao @ c_act)[None]
    assert float(jnp.linalg.norm(k_fast - k_exact) / jnp.linalg.norm(k_exact)) < 1e-8
    assert float(jnp.max(jnp.abs(k_fast - jnp.conj(jnp.swapaxes(k_fast, -1, -2))))) < 1e-14

    pulse = PulseParams.gaussian_kick((0.0, 0.0, 0.005), t0=0.5, sigma=0.1, t_start=0.0, t_end=1.2)
    t_grid = jnp.arange(500, dtype=jnp.float64) * 0.02
    ex = propagate_exact_tddft(
        sys_lc, eval_pulse_waveform(pulse, t_grid), dt_au=0.02,
        e_mid_series=eval_pulse_waveform(pulse, t_grid + 0.01), return_densities=False,
    )
    ef, ec1, ec12 = build_streaming_field_nodes(pulse, 100, 0.10)
    fast = rollout_unitary_streaming_field(par, cfg, sp, ef, ec1, ec12)
    d_ex = np.asarray(ex["dipoles"][::5, 2])
    d_fa = np.asarray(fast["dipoles"][:, 2])
    rel_rmse = float(np.linalg.norm(d_fa - d_ex) / np.linalg.norm(d_ex - d_ex[0]))
    assert rel_rmse < 0.01
    assert float(fast["trace_err_max"]) < 1e-12
    assert float(fast["idempotency_max"]) < 1e-12


def test_live_mm_bath_forces_nve_and_baoab_thermostat(h2o_system):
    from lio_jax.dynamics.ehrenfest import (
        KB_HARTREE_PER_K,
        build_vibronic_model,
        rollout_vibronic_ehrenfest_batched,
    )
    from lio_jax.dynamics.mm_bath import (
        HarmonicMMBath,
        build_mm_coupling_cache,
        compute_mm_potential_and_forces,
        rollout_coupled_qm_mm_tddft,
    )
    from lio_jax.ml.model import build_streaming_field_nodes, prepare_fast_tddft_propagator

    sp, cfg, par, _ = prepare_fast_tddft_propagator(h2o_system, dt_macro=0.10)
    rmm0 = np.array([[5.0, 0.2, 0.0], [6.1, 1.4, 0.2], [5.9, -1.1, -0.3]], dtype=np.float64)
    qmm = np.array([-0.834, 0.417, 0.417], dtype=np.float64)
    masses_mm = np.array([15.9994, 1.00794, 1.00794], dtype=np.float64) * 1822.888486209

    mm_cache = build_mm_coupling_cache(h2o_system, sp)
    rng = np.random.default_rng(19)
    dr = rng.normal(scale=0.05, size=(1, sp.r_dim, sp.r_dim))
    dr = 0.5 * (dr + np.swapaxes(dr, -1, -2))
    rho_t = np.asarray(sp.rho0, dtype=np.complex128) + dr
    _, f_an, _ = compute_mm_potential_and_forces(mm_cache, sp, rho_t, rmm0, qmm)
    eps = 1e-5
    f_fd = np.zeros_like(f_an)
    for a in range(len(qmm)):
        for c in range(3):
            rp = rmm0.copy(); rp[a, c] += eps
            rm = rmm0.copy(); rm[a, c] -= eps
            _, _, ep = compute_mm_potential_and_forces(mm_cache, sp, rho_t, rp, qmm)
            _, _, em = compute_mm_potential_and_forces(mm_cache, sp, rho_t, rm, qmm)
            f_fd[a, c] = -(ep - em) / (2.0 * eps)
    assert float(np.max(np.abs(f_an - f_fd))) < 1e-8

    # Bidirectional coupled NVE energy conservation (gamma=0)
    bath = HarmonicMMBath(
        r0_bohr=rmm0, charges=qmm, masses_au=masses_mm,
        k_cage_au=np.array([0.05, 0.05, 0.05]), gamma_au=0.0, temp_k=0.0,
    )
    v_mm0 = np.array([[0.0, 0.0005, 0.0], [0.0, -0.002, 0.001], [0.0, 0.002, -0.001]], dtype=np.float64)
    zero_p = PulseParams.gaussian_kick((0.0, 0.0, 0.0), t0=0.1, sigma=0.01, t_start=0.0, t_end=0.2)
    res_mm = rollout_coupled_qm_mm_tddft(
        h2o_system, sp, cfg, par, bath, zero_p,
        n_mm_steps=80, n_el_substeps=5, r_mm_init=rmm0, v_mm_init=v_mm0, cache=mm_cache,
    )
    et = res_mm["e_tot_t"]
    assert float(np.max(np.abs(et - et[0]))) < 2e-5

    # Symplectic BAOAB Langevin thermostat reaches 300 K equipartition
    vib = build_vibronic_model(h2o_system, sp, cfg, par, n_modes=3, verbose=False)
    n_b, n_st = 48, 6000
    ef, ec1, ec12 = build_streaming_field_nodes(zero_p, n_st, 0.10, q_sub=8)
    res_th = rollout_vibronic_ehrenfest_batched(
        par, cfg, sp, vib, ef, ec1, ec12,
        np.zeros((n_b, vib.n_modes)), np.zeros((n_b, vib.n_modes)),
        include_g0=False, include_nac=False, include_anharmonic=False, adiabatic_init=False,
        gamma_bath_au=0.02, bath_temp_k=300.0, rng_seed=77,
    )
    p_tail = np.asarray(res_th["p_t"][:, n_st // 2 :, :])
    t_meas = float(np.mean(p_tail ** 2)) / KB_HARTREE_PER_K
    assert 255.0 < t_meas < 345.0, f"BAOAB equipartition out of range: {t_meas:.1f} K"
    assert float(res_th["trace_err_max"]) < 1e-9
    assert float(res_th["idempotency_max"]) < 1e-9


def test_active_casida_tda_and_mash_fssh_detailed_balance(h2o_system):
    from lio_jax.dynamics.ehrenfest import KB_HARTREE_PER_K, build_vibronic_model
    from lio_jax.dynamics.nonadiabatic import (
        LVCHamiltonian,
        build_excited_vibronic_hamiltonian,
        make_debye_bath_modes,
        rollout_fssh_batched,
        rollout_lvc_ehrenfest_batched,
        rollout_mash_batched,
        solve_active_tda_states,
    )
    from lio_jax.dynamics.tddft_mo import HARTREE_TO_EV, compute_absorption_spectrum
    from lio_jax.ml.model import (
        build_streaming_field_nodes,
        prepare_fast_tddft_propagator,
        rollout_unitary_streaming_field,
    )

    # 1. Exact active-space Casida matches RT-TDDFT bright optical peaks on H2O
    sp, cfg, par, _ = prepare_fast_tddft_propagator(h2o_system, dt_macro=0.10)
    cas = solve_active_tda_states(sp, cfg, par, n_states=6, full_casida=True)
    tda = solve_active_tda_states(sp, cfg, par, n_states=6, full_casida=False)
    assert len(cas.energies_ev) == 6 and len(tda.energies_ev) == 6
    pk = PulseParams.gaussian_kick((0.001, 0.001, 0.001), t0=0.2, sigma=0.02, t_start=0.0, t_end=0.5)
    ef, ec1, ec12 = build_streaming_field_nodes(pk, 4000, 0.10)
    r_rt = rollout_unitary_streaming_field(par, cfg, sp, ef, ec1, ec12)
    ev_rt, sp_rt = compute_absorption_spectrum(np.asarray(r_rt["dipoles"]), dt_au=0.10, gamma_au=0.003, max_ev=14.0)
    rt_pks = [
        float(ev_rt[i])
        for i in range(1, len(sp_rt) - 1)
        if sp_rt[i] > sp_rt[i - 1] and sp_rt[i] > sp_rt[i + 1] and sp_rt[i] > 0.05 * np.max(sp_rt)
    ]
    bright = [i for i in range(len(cas.energies_ev)) if cas.osc_strength[i] > 0.05]
    assert len(bright) >= 2
    for idx in bright[:2]:
        assert min(abs(float(cas.energies_ev[idx]) - rp) for rp in rt_pks) < 0.06

    # 2. Slater-Condon projection of VibronicModel onto excited states
    vib = build_vibronic_model(h2o_system, sp, cfg, par, n_modes=3, verbose=False)
    lvc_h2o = build_excited_vibronic_hamiltonian(cas, vib, sp, state_indices=[0, 1, 2], include_ground=True)
    assert lvc_h2o.n_states == 4 and lvc_h2o.n_modes == 3
    assert np.allclose(lvc_h2o.g_vib_ha, np.swapaxes(lvc_h2o.g_vib_ha, -1, -2), atol=1e-13)
    assert np.all(lvc_h2o.reorganization_energies_ha() >= 0.0)

    # 3. Spin-boson NVE energy conservation + 300 K Boltzmann detailed balance (MASH & EDC-FSSH vs Ehrenfest)
    de_ha = 0.06 / HARTREE_TO_EV
    v_ha = 0.015 / HARTREE_TO_EV
    reorg_ha = 0.08 / HARTREE_TO_EV
    wc_au = 200.0 / 219474.63136320
    om_b, g_b = make_debye_bath_modes(12, reorg_ha, wc_au, np.array([+0.5, -0.5]))
    h0_sb = np.array([[0.5 * de_ha, v_ha], [v_ha, -0.5 * de_ha]], dtype=np.float64)
    lvc_sb = LVCHamiltonian(h0_ha=h0_sb, g_vib_ha=g_b, omega_au=om_b, state_labels=["Donor", "Acceptor"])

    r_nve = rollout_mash_batched(
        lvc_sb, init_state=0, n_steps=1500, dt_au=5.0, n_traj=24, temp_k=300.0, gamma_bath_au=0.0, record_stride=10
    )
    assert float(np.max(np.abs(r_nve["e_tot_mean_ha"] - r_nve["e_tot_mean_ha"][0]))) < 5e-4

    kt_300 = KB_HARTREE_PER_K * 300.0
    rng = np.random.default_rng(0)
    q_mc = rng.normal(0.0, 1.0, size=(40000, len(om_b))) * (np.sqrt(kt_300) / om_b)[None, :]
    ev_mc = np.linalg.eigvalsh(h0_sb[None, :, :] + np.einsum("bk,kmn->bmn", q_mc, g_b))
    w_n = np.exp(-(ev_mc - np.min(ev_mc)) / kt_300)
    p_boltz_ad = np.sum(w_n, axis=0) / np.sum(w_n)

    r_mash = rollout_mash_batched(
        lvc_sb, init_state=0, n_steps=8000, dt_au=10.0, n_traj=192, temp_k=300.0, gamma_bath_au=0.002, record_stride=40
    )
    r_fssh = rollout_fssh_batched(
        lvc_sb, init_state=0, n_steps=8000, dt_au=10.0, n_traj=192, temp_k=300.0, gamma_bath_au=0.002, record_stride=40
    )
    r_ehr = rollout_lvc_ehrenfest_batched(
        lvc_sb, init_state=0, n_steps=8000, dt_au=10.0, n_traj=192, temp_k=300.0, gamma_bath_au=0.002, record_stride=40
    )
    p_m = np.mean(r_mash["pop_adiab_act"][-60:], axis=0)
    p_f = np.mean(r_fssh["pop_adiab_act"][-60:], axis=0)
    p_e = np.mean(r_ehr["pop_adiab_wf"][-60:], axis=0)
    assert float(np.max(np.abs(p_m - p_boltz_ad))) < 0.04
    assert float(np.max(np.abs(p_f - p_boltz_ad))) < 0.04
    assert float(np.max(np.abs(p_e - p_boltz_ad))) > 0.12  # Ehrenfest violates detailed balance!

