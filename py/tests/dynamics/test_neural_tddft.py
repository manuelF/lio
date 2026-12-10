"""Automated test suite for `lio_jax.neural_tddft` (invariants, AD parity, QOC, & GL4-HybridRIJ)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lio_jax.integrals import solve_coulomb_ri_j
from lio_jax.neural_tddft import (
    ActiveSpaceSpec,
    EquivariantXCConfig,
    ModelConfig,
    PulseParams,
    apply_aux_xc_kernel,
    apply_crpa_screening_correction,
    apply_exact_mo_xc_kernel,
    build_aux_multipole_spec,
    build_crpa_screening,
    build_exact_aux_xc_kernel,
    build_exact_mo_xc_kernel,
    build_streaming_field_nodes,
    build_training_pulses,
    build_vibronic_model,
    compute_dds_berry_force,
    compute_ehrenfest_basis_forces,
    compute_filon_field_matrix,
    compute_gl4_field_pack,
    compute_lowdin_dmat,
    compute_overlap_grad_and_bmat,
    compute_quantum_invariants,
    count_params,
    eval_equivariant_xc_energy_from_a,
    eval_equivariant_xc_potential_c,
    eval_pulse_waveform,
    expm_orbital_action,
    expm_unitary_pade6,
    expm_unitary_ps12,
    generate_trajectory,
    init_equivariant_xc_params,
    init_unitary_params,
    load_checkpoint,
    load_vibronic_model,
    optimize_laser_pulse,
    orbital_newton_schulz_polish,
    prepare_fast_tddft_propagator,
    prepare_tddft_system,
    propagate_ehrenfest_exact,
    propagate_exact_tddft,
    propagate_hartree_rpa,
    rollout_unitary_neural_tddft,
    rollout_unitary_streaming_field,
    rollout_vibronic_ehrenfest,
    rollout_vibronic_ehrenfest_batched,
    rollout_vibronic_thermal_ensemble,
    save_checkpoint,
    save_vibronic_model,
    select_active_window,
    train_equivariant_xc_residual,
    train_unitary_neural_tddft,
    unitary_newton_schulz_polish,
    unitary_step_orbital,
    verify_tddft_gradients,
)
from lio_jax.neural_tddft.benchmark import _eval_ipa_for_space, evaluate_prediction
from lio_jax.core.symmetry import pack_real_density_jnp, unpack_op_jnp
from lio_jax.dynamics.tddft import load_td_fields

REPO_ROOT = Path(__file__).resolve().parents[3]
LIO_TEST = REPO_ROOT / "test" / "LIO_test"


@pytest.fixture(scope="module")
def h2o_system():
    d = LIO_TEST / "00_agua"
    return prepare_tddft_system(d, "agua.in", "agua.xyz", basis_file="basis", xc_float32=False, sign=-1.0)


@pytest.fixture(scope="module")
def hcl_rks_system():
    d = LIO_TEST / "05_TDDFTField"
    return prepare_tddft_system(d, "chloride.in", "chloride.xyz", int_basis=True, xc_float32=True, sign=-1.0)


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


def test_q_rij_exact_algebraic_parity(h2o_system):
    space = ActiveSpaceSpec.from_system(h2o_system, dt_macro=0.1, build_rij=True)
    rng = np.random.default_rng(123)
    dr = rng.normal(size=(h2o_system.m, h2o_system.m))
    dr = 0.5 * (dr + dr.T)
    dr_j = jnp.asarray(dr, dtype=jnp.float64)
    _, df_q = space.exact_hartree_active(dr_j[None, :, :])

    dr_ao = h2o_system.c_mo_a @ dr_j @ h2o_system.c_mo_a.T
    p_pk = pack_real_density_jnp(dr_ao, h2o_system.iu, h2o_system.ju)
    _, fj_pk = solve_coulomb_ri_j(h2o_system.coulomb, p_pk, jnp.zeros_like(h2o_system.h_tot_packed), energy_only=False)
    fj_ao = unpack_op_jnp(fj_pk, h2o_system.iu, h2o_system.ju, h2o_system.m)
    fj_mo = h2o_system.c_mo_a.T @ fj_ao @ h2o_system.c_mo_a
    assert float(jnp.max(jnp.abs(df_q[0] - fj_mo))) < 1e-7


def test_unitary_equilibrium_invariants_and_checkpoint_roundtrip(h2o_system, tmp_path):
    dt_macro = 0.10
    space = ActiveSpaceSpec.from_system(h2o_system, dt_macro, build_rij=True)
    cfg = ModelConfig(
        n_spin=1, r_dim=space.r_dim, dt_macro=dt_macro, sign=h2o_system.sign,
        md_aux=space.md_aux, k_modes=24, d_hidden=64, n_bilinear=2, n_lie=2, d_mem=16,
    )
    params = init_unitary_params(cfg, jax.random.PRNGKey(7))

    # 1. Zero-field equilibrium must be an exact fixed point!
    zero_pulse = PulseParams.gaussian_kick((0.0, 0.0, 0.0), windowed=False)
    vp_zero = compute_gl4_field_pack(space, zero_pulse, 40, dt_macro, h2o_system.sign, q_sub=16)
    out_z = rollout_unitary_neural_tddft(params, cfg, space, vp_zero)
    assert float(jnp.max(jnp.abs(out_z["rhos"] - space.rho0[None, ...]))) < 1e-13

    # 2. Strong non-zero field long rollout must preserve all quantum invariants to ~1e-12!
    kick = PulseParams.gaussian_kick((0.08, -0.06, 0.07), t0=0.1, sigma=0.02, windowed=False)
    vp_k = compute_gl4_field_pack(space, kick, 200, dt_macro, h2o_system.sign, q_sub=25)
    out_k = rollout_unitary_neural_tddft(params, cfg, space, vp_k)
    inv = compute_quantum_invariants(np.asarray(out_k["rhos"])[:, 0], h2o_system.n_elec, h2o_system.occ_scale)
    assert inv["hermiticity_max"] < 1e-12
    assert inv["trace_err_max"] < 1e-11
    assert inv["idempotency_max"] < 1e-11
    assert inv["pauli_violation_final"] < 1e-11

    # 3. Checkpoint save/load roundtrip must match bit-identically
    ckpt_path = tmp_path / "test_ckpt.npz"
    save_checkpoint(ckpt_path, cfg, params, {"tag": "unit_test"})
    cfg_l, params_l, meta_l = load_checkpoint(ckpt_path)
    assert cfg_l == cfg and meta_l["tag"] == "unit_test"
    out_l = rollout_unitary_neural_tddft(params_l, cfg_l, space, vp_k)
    assert float(jnp.max(jnp.abs(out_l["dipoles"] - out_k["dipoles"]))) < 1e-14


def test_gl4_neural_xc_training_beats_rpa_and_ipa_ood(h2o_system):
    dt_fine = 0.004
    macro_k = 25
    dt_macro = macro_k * dt_fine
    space = ActiveSpaceSpec.from_system(h2o_system, dt_macro, build_rij=True)
    n_elec_act = float(h2o_system.n_elec)

    # Compact fast training set (6 pulses x 40 macro-steps = 1,000 exact steps each)
    tr_pulses = build_training_pulses(h2o_system, 40 * dt_macro, n_pulses=6)
    train_data = [
        generate_trajectory(h2o_system, space, nm, p, n_macro=40, macro_k=macro_k, dt_fine=dt_fine, compute_xc_targets=True)
        for nm, p in tr_pulses
    ]
    # Strictly held-out chirped laser pulse at 2x horizon (2,000 exact steps!)
    ood_pulse = PulseParams.chirped_pulse((0.02, 0.015, -0.025), t0=2.0, sigma=0.8, omega=0.12, chirp=0.015, phase=0.9)
    ood_sample = generate_trajectory(h2o_system, space, "ood_chirp", ood_pulse, n_macro=80, macro_k=macro_k, dt_fine=dt_fine)

    cfg = ModelConfig(
        n_spin=1, r_dim=space.r_dim, dt_macro=dt_macro, sign=h2o_system.sign,
        md_aux=space.md_aux, k_modes=32, d_hidden=64, n_bilinear=2, n_lie=0, d_mem=0,
        use_exact_hartree=True, use_gl4=True, use_aux_xc=True, n_sq=3,
    )
    tr = train_unitary_neural_tddft(cfg, space, train_data, stages=[], op_pretrain_steps=400, seed=0, verbose=False)

    out_u = rollout_unitary_neural_tddft(tr.params, cfg, space, ood_sample.v_pack)
    m_u = evaluate_prediction(out_u["dipoles"], out_u["rhos"], ood_sample.dipoles, ood_sample.rhos_act,
                              dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=h2o_system.occ_scale)
    out_rpa = propagate_hartree_rpa(space, ood_sample.v_pack, dt_macro, sign=h2o_system.sign, n_sq=3)
    m_rpa = evaluate_prediction(out_rpa["dipoles"], out_rpa["rhos"], ood_sample.dipoles, ood_sample.rhos_act,
                                dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=h2o_system.occ_scale)
    out_ipa = _eval_ipa_for_space(h2o_system, space, ood_sample)
    m_ipa = evaluate_prediction(out_ipa["dipoles"], out_ipa["rhos"], ood_sample.dipoles, ood_sample.rhos_act,
                                dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=h2o_system.occ_scale)

    assert m_u["dip_corr"] > 0.995, f"Expected OOD corr > 0.995, got {m_u['dip_corr']}"
    assert m_u["dip_nrmse"] < 0.05, f"Expected OOD dip_NRMSE < 0.05, got {m_u['dip_nrmse']}"
    assert m_u["dip_nrmse"] < 0.2 * m_rpa["dip_nrmse"], f"Should beat RPA by >5x: {m_u['dip_nrmse']} vs {m_rpa['dip_nrmse']}"
    assert m_u["dip_nrmse"] < 0.1 * m_ipa["dip_nrmse"], f"Should beat IPA by >10x: {m_u['dip_nrmse']} vs {m_ipa['dip_nrmse']}"
    assert m_u["invariants"]["idempotency_max"] < 1e-11
    assert m_u["invariants"]["trace_err_max"] < 1e-11


def test_quantum_optimal_control_improves_excitation(h2o_system):
    q = optimize_laser_pulse(
        h2o_system, objective="homo_lumo_excitation", n_steps=40, dt_au=0.02,
        n_basis=8, max_amp=0.06, fluence_weight=0.02, n_iters=12, lr=0.02, chunk_size=10,
    )
    assert q.final_metric > 10.0 * q.initial_metric
    assert q.final_loss < q.initial_loss


def test_mixed_precision_streaming_and_packed_rij_grad(h2o_system):
    # 1. Verify complex64 expm + Newton-Schulz FP64 polish unitarity
    key = jax.random.PRNGKey(9)
    a = jax.random.normal(key, (16, 16), dtype=jnp.float32) + 1j * jax.random.normal(
        jax.random.PRNGKey(10), (16, 16), dtype=jnp.float32
    )
    h32 = jnp.asarray(0.5, dtype=jnp.float32) * (a + jnp.conj(a.T))
    u32 = expm_unitary_ps12(h32, dt=0.2, sign=-1.0, n_sq=3)
    assert u32.dtype == jnp.complex64
    u64 = unitary_newton_schulz_polish(u32, to_fp64=True)
    assert u64.dtype == jnp.complex128
    assert float(jnp.linalg.norm(u64 @ jnp.conj(u64.T) - jnp.eye(16, dtype=jnp.complex128))) < 1e-10

    # 2. Verify packed upper-triangle lift_rij reverse-mode AD matches central finite differences
    space = ActiveSpaceSpec.from_system(h2o_system, dt_macro=0.10, build_rij=True, q_float32=False)
    rng = np.random.default_rng(7)
    coeff = jnp.asarray(rng.normal(size=(1, space.md_aux)), dtype=jnp.float64)
    w_probe = jnp.asarray(rng.normal(size=(1, space.r_dim, space.r_dim)), dtype=jnp.float64)
    fn = lambda c: jnp.sum(space.lift_rij(c) * w_probe)
    g_ad = np.asarray(jax.grad(fn)(coeff))
    eps_fd = 1e-6
    for idx in [0, space.md_aux // 2, space.md_aux - 1]:
        e = np.zeros_like(coeff)
        e[0, idx] = eps_fd
        g_fd = float((fn(coeff + e) - fn(coeff - e)) / (2.0 * eps_fd))
        assert abs(g_ad[0, idx] - g_fd) < 1e-7

    # 3. Verify streaming field rollout matches pre-materialized v_pack in fp64, fp32_ns64, and fp32
    cfg64 = ModelConfig(
        n_spin=1, r_dim=space.r_dim, dt_macro=0.10, sign=h2o_system.sign,
        md_aux=space.md_aux, k_modes=12, d_hidden=32, n_bilinear=0, n_lie=0, d_mem=0,
        use_exact_hartree=True, use_gl4=True, use_aux_xc=True, factored_rank=4, precision="fp64",
    )
    params = init_unitary_params(cfg64, jax.random.PRNGKey(3))
    pulse = PulseParams.gaussian_kick((0.03, -0.02, 0.025), t0=0.2, sigma=0.03, windowed=False)
    n_m = 30
    vp = compute_gl4_field_pack(space, pulse, n_m, 0.10, h2o_system.sign, q_sub=16)
    ef, ec1, ec12 = build_streaming_field_nodes(pulse, n_m, 0.10, q_sub=16)

    out_ref = rollout_unitary_neural_tddft(params, cfg64, space, vp)
    out_str64 = rollout_unitary_streaming_field(params, cfg64, space, ef, ec1, ec12, check_invariants_every=5)
    assert float(jnp.max(jnp.abs(out_ref["dipoles"] - out_str64["dipoles"]))) < 1e-13
    assert float(out_str64["idempotency_max"]) < 1e-11
    assert float(out_str64["trace_err_max"]) < 1e-11

    space_f32 = ActiveSpaceSpec.from_system(h2o_system, dt_macro=0.10, build_rij=True, q_float32=True)
    cfg_ns64 = dataclasses.replace(cfg64, precision="fp32_ns64")
    out_ns64 = rollout_unitary_streaming_field(params, cfg_ns64, space_f32, ef, ec1, ec12, check_invariants_every=5)
    assert float(jnp.max(jnp.abs(out_ref["dipoles"] - out_ns64["dipoles"]))) < 1e-5
    assert float(out_ns64["idempotency_max"]) < 1e-10
    assert float(out_ns64["trace_err_max"]) < 1e-10

    cfg_f32 = dataclasses.replace(cfg64, precision="fp32")
    out_f32 = rollout_unitary_streaming_field(params, cfg_f32, space_f32, ef, ec1, ec12, check_invariants_every=5)
    assert float(jnp.max(jnp.abs(out_ref["dipoles"] - out_f32["dipoles"]))) < 1e-4
    assert float(out_f32["idempotency_max"]) < 1e-4
    assert float(out_f32["trace_err_max"]) < 1e-4


def test_orbital_propagation_expm_action_and_fp16_rij(h2o_system):
    # 1. Verify expm_orbital_action parity (fp32 and residual_fp64) + AD differentiability
    key = jax.random.PRNGKey(21)
    a = jax.random.normal(key, (1, 20, 20), dtype=jnp.float32) + 1j * jax.random.normal(
        jax.random.PRNGKey(22), (1, 20, 20), dtype=jnp.float32
    )
    h32 = jnp.asarray(0.25, dtype=jnp.float32) * (a + jnp.conj(jnp.swapaxes(a, -1, -2)))
    psi0 = jnp.eye(20, 5, dtype=jnp.complex128)[None, :, :]
    u_ref = expm_unitary_ps12(h32.astype(jnp.complex128), dt=0.2, sign=-1.0, n_sq=3)
    p_ref = jnp.matmul(u_ref, psi0)

    p_act32 = expm_orbital_action(h32, 0.2, psi0.astype(jnp.complex64), sign=-1.0, m_sub=2, degree=8, residual_fp64=False)
    p_act64 = expm_orbital_action(h32, 0.2, psi0, sign=-1.0, m_sub=2, degree=8, residual_fp64=True)
    assert p_act32.dtype == jnp.complex64
    assert p_act64.dtype == jnp.complex128
    assert float(jnp.max(jnp.abs(p_act32.astype(jnp.complex128) - p_ref))) < 1e-6
    assert float(jnp.max(jnp.abs(p_act64 - p_ref))) < 1e-6

    p_pol = orbital_newton_schulz_polish(p_act64, jnp.ones((1, 5), dtype=jnp.float64), to_fp64=True)
    g_err = float(jnp.linalg.norm(jnp.matmul(jnp.conj(jnp.swapaxes(p_pol, -1, -2)), p_pol) - jnp.eye(5)[None]))
    assert g_err < 1e-12

    g_h = jax.grad(lambda x: jnp.real(jnp.sum(jnp.abs(expm_orbital_action(x, 0.2, psi0, m_sub=2, degree=6, residual_fp64=True)) ** 2)))(h32)
    assert bool(jnp.all(jnp.isfinite(g_h))) and float(jnp.linalg.norm(g_h)) > 0.0

    # 2. Verify fp32_psi64 orbital rollout + streaming rollout vs fp64 density-matrix reference
    space = ActiveSpaceSpec.from_system(h2o_system, dt_macro=0.10, build_rij=True, q_dtype="fp32")
    cfg64 = ModelConfig(
        n_spin=1, r_dim=space.r_dim, dt_macro=0.10, sign=h2o_system.sign,
        md_aux=space.md_aux, k_modes=12, d_hidden=32, n_bilinear=1, n_lie=2, d_mem=8,
        use_exact_hartree=True, use_gl4=True, use_aux_xc=True, factored_rank=4, precision="fp64",
    )
    params = init_unitary_params(cfg64, jax.random.PRNGKey(5))
    pulse = PulseParams.gaussian_kick((0.025, -0.02, 0.015), t0=0.15, sigma=0.02, windowed=False)
    n_m = 25
    vp = compute_gl4_field_pack(space, pulse, n_m, 0.10, h2o_system.sign, q_sub=16)
    ef, ec1, ec12 = build_streaming_field_nodes(pulse, n_m, 0.10, q_sub=16)

    out_ref = rollout_unitary_neural_tddft(params, cfg64, space, vp)
    cfg_psi = dataclasses.replace(cfg64, precision="fp32_psi64")
    out_psi = rollout_unitary_neural_tddft(params, cfg_psi, space, vp)
    out_str_psi = rollout_unitary_streaming_field(params, cfg_psi, space, ef, ec1, ec12, check_invariants_every=5)

    assert float(jnp.max(jnp.abs(out_ref["dipoles"] - out_psi["dipoles"]))) < 1e-5
    assert float(jnp.max(jnp.abs(out_psi["dipoles"] - out_str_psi["dipoles"]))) < 1e-10
    assert float(out_str_psi["trace_err_max"]) < 1e-12
    assert float(out_str_psi["idempotency_max"]) < 1e-12

    # 3. Verify asymmetric open-shell (nco_a != nco_b) orbital padding + exact invariants
    d_uks = LIO_TEST / "07_TDDFTHCL"
    sys_uks = prepare_tddft_system(d_uks, "chloride.in", "chloride.xyz", int_basis=True, xc_float32=False, sign=-1.0)
    sp_uks = ActiveSpaceSpec.from_system(sys_uks, dt_macro=0.10, active_window=(5, sys_uks.m), build_rij=True, q_dtype="fp32")
    rho0_asym = sp_uks.rho0.at[1, 2, 2].set(0.0).at[1, 3, 3].set(0.0)
    sp_asym = dataclasses.replace(sp_uks, nco_b=sp_uks.nco_a - 2, rho0=rho0_asym)
    psi_a0, mask_a0 = sp_asym.psi0_active()
    assert float(jnp.max(jnp.abs(sp_asym.rho_from_orbitals(psi_a0) - sp_asym.rho0))) == 0.0
    cfg_u = ModelConfig(
        n_spin=2, r_dim=sp_asym.r_dim, dt_macro=0.10, sign=sys_uks.sign,
        md_aux=sp_asym.md_aux, k_modes=8, d_hidden=16, n_bilinear=0, n_lie=0, d_mem=0,
        precision="fp32_ns64",
    )
    p_u = init_unitary_params(cfg_u, jax.random.PRNGKey(11))
    vp_u = compute_gl4_field_pack(sp_asym, pulse, 15, 0.10, sys_uks.sign, q_sub=16)
    out_u_ns = rollout_unitary_neural_tddft(p_u, cfg_u, sp_asym, vp_u)
    out_u_psi = rollout_unitary_neural_tddft(p_u, dataclasses.replace(cfg_u, precision="fp32_psi64"), sp_asym, vp_u)
    assert float(jnp.max(jnp.abs(out_u_ns["dipoles"] - out_u_psi["dipoles"]))) < 1e-5
    assert float(jnp.max(jnp.abs(out_u_ns["final_rho"] - out_u_psi["final_rho"]))) < 1e-5

    # 4. Verify row-scaled float16 packed q_rij accuracy, with_dt preservation, and project_rij AD parity
    sp_f16 = ActiveSpaceSpec.from_system(h2o_system, dt_macro=0.10, build_rij=True, q_dtype="fp16")
    assert sp_f16.q_rij.dtype == jnp.float16
    assert sp_f16.q_rij_scale is not None and sp_f16.q_rij_scale.dtype == jnp.float32
    assert sp_f16.with_dt(0.20, h2o_system.sign).q_rij_scale is not None

    rng = np.random.default_rng(42)
    r_np = rng.normal(0.0, 1e-2, size=(1, space.r_dim, space.r_dim)).astype(np.float32)
    r_j = jnp.asarray(0.5 * (r_np + np.swapaxes(r_np, -1, -2)))
    c32, df32 = space.exact_hartree_active(r_j)
    c16, df16 = sp_f16.exact_hartree_active(r_j)
    assert float(jnp.linalg.norm(c16 - c32) / jnp.linalg.norm(c32)) < 1e-3
    assert float(jnp.linalg.norm(df16 - df32) / jnp.linalg.norm(df32)) < 1e-3

    # Verify optimization_barrier in project_rij preserves exact reverse-mode AD!
    w_c = jnp.asarray(rng.normal(size=c32.shape), dtype=jnp.float64)
    sp64 = ActiveSpaceSpec.from_system(h2o_system, dt_macro=0.10, build_rij=True, q_dtype="fp64")
    r64 = r_j.astype(jnp.float64)
    fn_p = lambda rm: jnp.sum(sp64.project_rij(rm) * w_c)
    g_p = np.asarray(jax.grad(fn_p)(r64))
    eps_fd = 1e-6
    for i, j in [(0, 0), (1, 4), (space.r_dim - 1, space.r_dim - 1)]:
        e = np.zeros_like(r64)
        e[0, i, j] = eps_fd
        g_fd = float((fn_p(r64 + e) - fn_p(r64 - e)) / (2.0 * eps_fd))
        assert abs(g_p[0, i, j] - g_fd) < 1e-7


@pytest.fixture(scope="module")
def hcl_uks_system():
    d = LIO_TEST / "07_TDDFTHCL"
    return prepare_tddft_system(d, "chloride.in", "chloride.xyz", int_basis=True, xc_float32=False, sign=-1.0)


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


def test_equivariant_atomic_xc_symmetries_and_multimol_train(h2o_system, hcl_uks_system):
    eq_cfg = EquivariantXCConfig(n_radii=6, d_ctx=16, d_nl=16, use_nonlinear=True)
    eq_params = init_equivariant_xc_params(eq_cfg, jax.random.PRNGKey(13))
    n_eq_params = count_params(eq_params)
    assert 0 < n_eq_params < 20000

    # Populate non-zero output weights so symmetry & Jacobian checks are strictly non-trivial
    rng = np.random.default_rng(19)
    eq_params_nz = dict(eq_params)
    for k in ("quad_w", "quad_b", "nl_w3", "nl_b3"):
        eq_params_nz[k] = jnp.asarray(rng.normal(0.0, 0.2, size=eq_params[k].shape), dtype=jnp.float64)

    spec_h2o = build_aux_multipole_spec(h2o_system, metric_dtype=jnp.float64)
    spec_hcl = build_aux_multipole_spec(hcl_uks_system, metric_dtype=jnp.float64)

    # 1. Exact equilibrium fixed point Delta V_xc(0) == 0 on both RKS (S=1) and UKS (S=2) with SAME weights
    for sp_m, n_spin, md in [(spec_h2o, 1, h2o_system.md), (spec_hcl, 2, hcl_uks_system.md)]:
        dc0 = eval_equivariant_xc_potential_c(eq_params_nz, eq_cfg, sp_m, jnp.zeros((n_spin, md), dtype=jnp.float64))
        assert float(jnp.max(jnp.abs(dc0))) < 1e-15

    # 2. Exact variational Jacobian symmetry (d(delta_c)/d(c) == symmetric)
    c_vec = jnp.asarray(rng.normal(0.0, 0.05, size=(1, h2o_system.md)), dtype=jnp.float64)
    f_flat = lambda x: eval_equivariant_xc_potential_c(eq_params_nz, eq_cfg, spec_h2o, x.reshape((1, -1))).reshape((-1,))
    jac = jax.jacfwd(f_flat)(c_vec.reshape((-1,)))
    assert float(jnp.linalg.norm(jac)) > 1e-4
    jac_asym = float(jnp.linalg.norm(jac - jac.T) / (jnp.linalg.norm(jac) + 1e-15))
    assert jac_asym < 1e-13, f"Variational Jacobian asymmetry={jac_asym}"

    # 3. Exact O(3) rotation + improper reflection invariance (det = -1) through public API
    a_rand = np.asarray(rng.normal(0.0, 0.05, size=(1, h2o_system.md)), dtype=np.float64)
    e_base = float(eval_equivariant_xc_energy_from_a(eq_params_nz, eq_cfg, spec_h2o, jnp.asarray(a_rand)))
    assert abs(e_base) > 1e-6

    q_orth, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_orth) > 0:
        q_orth[:, 0] *= -1.0
    a_rot = a_rand.copy()
    for p0 in np.asarray(spec_h2o.p_start):
        a_rot[0, p0 : p0 + 3] = q_orth @ a_rand[0, p0 : p0 + 3]
    eta = spec_h2o.d_eta
    for d0 in np.asarray(spec_h2o.d_start):
        ad = a_rand[0, d0 : d0 + 6]
        t_mat = np.array(
            [[eta * ad[0], 0.5 * ad[1], 0.5 * ad[3]],
             [0.5 * ad[1], eta * ad[2], 0.5 * ad[4]],
             [0.5 * ad[3], 0.5 * ad[4], eta * ad[5]]],
            dtype=np.float64,
        )
        tp = q_orth @ t_mat @ q_orth.T
        a_rot[0, d0 : d0 + 6] = [tp[0, 0] / eta, 2.0 * tp[0, 1], tp[1, 1] / eta, 2.0 * tp[0, 2], 2.0 * tp[1, 2], tp[2, 2] / eta]

    r_j = jnp.asarray(q_orth, dtype=jnp.float64)
    rot_p = lambda x: jnp.einsum("ij,arj->ari", r_j, x)
    rot_d = lambda x: jnp.einsum("ik,jl,arkl->arij", r_j, r_j, x)
    spec_rot = dataclasses.replace(
        spec_h2o,
        p0_plus=rot_p(spec_h2o.p0_plus),
        d0_plus=rot_d(spec_h2o.d0_plus),
        p0_minus=rot_p(spec_h2o.p0_minus),
        d0_minus=rot_d(spec_h2o.d0_minus),
    )
    e_rot = float(eval_equivariant_xc_energy_from_a(eq_params_nz, eq_cfg, spec_rot, jnp.asarray(a_rot)))
    assert abs(e_rot - e_base) / (abs(e_base) + 1e-12) < 1e-13

    # 4. Exact atom-permutation invariance through public API
    perm = np.array([2, 0, 1], dtype=np.int32)
    inv_perm = np.argsort(perm).astype(np.int32)
    spec_perm = dataclasses.replace(
        spec_h2o,
        s_atom=jnp.asarray(inv_perm[np.asarray(spec_h2o.s_atom)], dtype=jnp.int32),
        p_atom=jnp.asarray(inv_perm[np.asarray(spec_h2o.p_atom)], dtype=jnp.int32),
        d_atom=jnp.asarray(inv_perm[np.asarray(spec_h2o.d_atom)], dtype=jnp.int32),
        s0_plus=spec_h2o.s0_plus[perm],
        p0_plus=spec_h2o.p0_plus[perm],
        d0_plus=spec_h2o.d0_plus[perm],
        s0_minus=spec_h2o.s0_minus[perm],
        p0_minus=spec_h2o.p0_minus[perm],
        d0_minus=spec_h2o.d0_minus[perm],
    )
    e_perm = float(eval_equivariant_xc_energy_from_a(eq_params_nz, eq_cfg, spec_perm, jnp.asarray(a_rand)))
    assert abs(e_perm - e_base) / (abs(e_base) + 1e-12) < 1e-14

    # 5. Heterogeneous multi-molecule training (H2O RKS 3-atom + HCl UKS 2-atom) reduces residual loss
    sp_h2o, _, _, _ = prepare_fast_tddft_propagator(h2o_system, 0.10, xc_mode="aux_kernel", use_equivariant_xc=True)
    sp_hcl, _, _, _ = prepare_fast_tddft_propagator(hcl_uks_system, 0.10, xc_mode="aux_kernel", use_equivariant_xc=True)
    p_kick = PulseParams.gaussian_kick((0.04, -0.03, 0.035), t0=0.15, sigma=0.02, windowed=False)
    s_h2o = generate_trajectory(h2o_system, sp_h2o, "h2o_k", p_kick, n_macro=10, macro_k=25, dt_fine=0.004, compute_xc_targets=True)
    s_hcl = generate_trajectory(hcl_uks_system, sp_hcl, "hcl_k", p_kick, n_macro=10, macro_k=25, dt_fine=0.004, compute_xc_targets=True)
    tr_params, rmse_i, rmse_f = train_equivariant_xc_residual(
        [(sp_h2o, [s_h2o]), (sp_hcl, [s_hcl])], eq_cfg=eq_cfg, n_steps=40, lr_start=3e-3, lr_end=5e-4, verbose=False
    )
    assert rmse_f < rmse_i, f"Multi-molecule EquivariantAtomicXC did not improve residual: {rmse_i:.4f} -> {rmse_f:.4f}"
    assert count_params(tr_params) == n_eq_params


def test_prepare_fast_tddft_propagator_generic_auto(h2o_system, hcl_uks_system):
    # Compact systems (M <= 48) retain full space (0, M), auto-pick exact_mo + fp64, and require zero training
    assert select_active_window(h2o_system) == (0, h2o_system.m)
    assert select_active_window(hcl_uks_system) == (0, hcl_uks_system.m)
    assert select_active_window(h2o_system, max_active_r=10) == (0, 10) or (
        select_active_window(h2o_system, max_active_r=10)[1] - select_active_window(h2o_system, max_active_r=10)[0] == 10
    )

    dt_m = 0.10
    sp_auto, cfg_auto, p_auto, info_auto = prepare_fast_tddft_propagator(h2o_system, dt_m, xc_mode="auto")
    assert info_auto["xc_mode"] == "exact_mo"
    assert info_auto["q_dtype"] == "fp64"
    assert info_auto["precision"] == "fp64"
    assert info_auto["n_params"] == 1  # only c_hartree scalar, zero learned XC weights!
    assert sp_auto.with_dt(0.20, h2o_system.sign).k_xc_mo is not None

    # Compare auto (exact_mo) and aux_kernel against zero-XC RPA (`xc_mode="none"`) on an OOD pulse
    pulse = PulseParams.gaussian_kick((0.025, -0.02, 0.02), t0=0.2, sigma=0.02, windowed=False)
    ref = generate_trajectory(h2o_system, sp_auto, "auto_ood", pulse, n_macro=30, macro_k=25, dt_fine=0.004)
    ef, ec1, ec12 = build_streaming_field_nodes(pulse, 30, dt_m, q_sub=25)
    dr = np.asarray(ref.dipoles)[1:] - np.asarray(ref.dipoles)[0:1]

    errs = {}
    for mode in ("exact_mo", "aux_kernel", "none"):
        sp_m, cfg_m, p_m, _ = prepare_fast_tddft_propagator(h2o_system, dt_m, xc_mode=mode)
        out_m = rollout_unitary_streaming_field(p_m, cfg_m, sp_m, ef, ec1, ec12, check_invariants_every=10)
        assert float(out_m["trace_err_max"]) < 1e-11
        assert float(out_m["idempotency_max"]) < 1e-11
        dp = np.asarray(out_m["dipoles"])[1:] - np.asarray(out_m["dipoles"])[0:1]
        errs[mode] = float(np.sqrt(np.mean((dp - dr) ** 2)) / (np.sqrt(np.mean(dr ** 2)) + 1e-12))

    assert errs["exact_mo"] < 0.01
    assert errs["aux_kernel"] < 0.05
    assert errs["exact_mo"] < 0.1 * errs["none"]
    assert errs["aux_kernel"] < 0.5 * errs["none"]


# ---------------------------------------------------------------------------
# First-Principles Ehrenfest (Tier-1 Exact AO & Tier-2 Symplectic Vibronic)
# ---------------------------------------------------------------------------

def test_ehrenfest_overlap_grad_lowdin_dmat_and_berry_zero_work(h2o_system, hcl_uks_system):
    from lio_jax.forces import compute_all_forces
    from lio_jax.integrals import compute_one_electron_integrals
    from lio_jax.neural_tddft.ehrenfest import _build_geometry_state, _eval_fock_and_energy_at_geom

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
    import lio_jax.neural_tddft.ehrenfest as ehr_mod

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


def test_particle_hole_duality_and_spectral_norm_expm_parity(hcl_uks_system):
    # Asymmetric UKS active window [0, 14): nco_a=9, nco_b=9 => N_occ=9 > N_virt=5 -> exact hole duality!
    dt = 0.2
    sp_h, cfg_h, p_h, _ = prepare_fast_tddft_propagator(
        hcl_uks_system, dt_macro=dt, active_window=(0, 14), xc_mode="aux_kernel", precision="fp32_psi64"
    )
    assert sp_h.use_hole_orbitals is True
    psi0_prop, mask_prop, is_hole = sp_h.psi0_prop_active()
    assert is_hole is True
    assert psi0_prop.shape == (2, 14, 5)
    assert float(jnp.max(jnp.abs(sp_h.rho_from_orbitals(psi0_prop, is_hole=True) - sp_h.rho0))) < 1e-14

    # Compare hole-dual fp32_psi64 orbital propagation vs exact fp64 density-matrix on identical active space
    cfg_64 = dataclasses.replace(cfg_h, precision="fp64")
    pulse = PulseParams.gaussian_kick(amp_xyz=(0.015, 0.012, 0.01), t0=0.2, sigma=0.01, t_start=0.0, t_end=0.4)
    ef, ec1, ec12 = build_streaming_field_nodes(pulse, 80, dt, q_sub=16)
    res_hole = rollout_unitary_streaming_field(p_h, cfg_h, sp_h, ef, ec1, ec12)
    res_f64 = rollout_unitary_streaming_field(p_h, cfg_64, sp_h, ef, ec1, ec12)
    dip_diff = float(np.max(np.abs(np.asarray(res_hole["dipoles"]) - np.asarray(res_f64["dipoles"]))))
    assert dip_diff < 2e-5, f"Hole-dual vs FP64 dipole diff too large: {dip_diff:.3e}"
    assert float(res_hole["trace_err_max"]) < 1e-12
    assert float(res_hole["idempotency_max"]) < 1e-12

    # Verify spectral-norm power-iteration adaptive expm_orbital_action (m_sub=0, deg=10) at large norm!
    rng = np.random.default_rng(42)
    a_r = rng.normal(size=(2, 2, 32, 32)) + 1j * rng.normal(size=(2, 2, 32, 32))
    h_test = 0.25 * (a_r + np.conj(np.swapaxes(a_r, -1, -2)))  # ||dt*H||_2 ~ 1.8, ||dt*H||_inf ~ 7+
    q_rand, _ = np.linalg.qr(rng.normal(size=(32, 10)) + 1j * rng.normal(size=(32, 10)))
    psi_test = jnp.broadcast_to(jnp.asarray(q_rand, dtype=jnp.complex128)[None, None, :, :], (2, 2, 32, 10))
    u_ref = expm_unitary_pade6(jnp.asarray(h_test, dtype=jnp.complex128), 0.5, sign=-1.0, n_sq=4)
    psi_ref = jnp.matmul(u_ref, psi_test)
    psi_act = expm_orbital_action(
        jnp.asarray(h_test, dtype=jnp.complex64), 0.5, psi_test, sign=-1.0, m_sub=0, degree=10, residual_fp64=True
    )
    assert float(jnp.max(jnp.abs(psi_act - psi_ref))) < 3e-6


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


def test_chlorophyll_sdf_parser_and_mg_basis_load():
    from lio_jax.core.basis import load_basis_sets
    from lio_jax.core.constants import SYMBOL_TO_Z
    from lio_jax.neural_tddft.animate import detect_bonds_and_fragments
    from lio_jax.neural_tddft.fetch_chlorophyll import (
        align_chlorin_frame,
        parse_v2000_sdf,
        truncate_phytol_tail,
        validate_chlorophyll_geometry,
    )

    sdf_p = Path(__file__).resolve().parents[3] / "test/LIO_test/25_Chlorophyll_TDDFT/CLA_ideal.sdf"
    if not sdf_p.is_file():
        pytest.skip("CLA_ideal.sdf not present locally")
    syms, coords, bonds = parse_v2000_sdf(sdf_p.read_text())
    assert len(syms) == 137
    syms_t, coords_t, bonds_t = truncate_phytol_tail(syms, coords, bonds)
    assert len(syms_t) == 82
    aligned = align_chlorin_frame(syms_t, coords_t, bonds_t)
    info = validate_chlorophyll_geometry(syms_t, aligned)
    assert info["formula"] == "C36 H36 Mg1 N4 O5"
    assert info["n_elec"] == 332 and info["nco"] == 166
    assert float(np.linalg.norm(aligned[syms_t.index("Mg")])) < 1e-12

    iz = np.array([SYMBOL_TO_Z[s.upper()] for s in syms_t], dtype=np.int32)
    ao, aux = load_basis_sets(iz, basis_set="DZVP", fitting_set="DZVP Coulomb Fitting", int_basis=True)
    assert ao.num_functions == 766 and aux.num_functions == 1713
    meta = detect_bonds_and_fragments(aligned, iz, "chlorophyll")
    assert meta["fe_idx"] == syms_t.index("Mg")
    assert len(meta["coord_bonds"]) == 4
    assert any("Mg" in nm for nm, _, _ in meta["fragments"])


# ---------------------------------------------------------------------------
# Milestone 2: Range-Separated Hybrids, Live MM Bath/BAOAB, Casida/MASH/FSSH, Fragments
# ---------------------------------------------------------------------------

def test_range_separated_hybrid_scf_forces_and_rt_tddft_parity():
    from lio_jax.forces import compute_all_forces
    from lio_jax.integrals import compute_exchange_ri_k
    from lio_jax.neural_tddft import (
        apply_lr_exchange_from_space,
        build_streaming_field_nodes,
        prepare_fast_tddft_propagator,
        prepare_tddft_system,
        propagate_exact_tddft,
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
    from lio_jax.neural_tddft import (
        HarmonicMMBath,
        KB_HARTREE_PER_K,
        build_mm_coupling_cache,
        build_streaming_field_nodes,
        build_vibronic_model,
        compute_mm_potential_and_forces,
        prepare_fast_tddft_propagator,
        rollout_coupled_qm_mm_tddft,
        rollout_vibronic_ehrenfest_batched,
    )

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
    from lio_jax.neural_tddft import (
        HARTREE_TO_EV,
        KB_HARTREE_PER_K,
        LVCHamiltonian,
        build_excited_vibronic_hamiltonian,
        build_streaming_field_nodes,
        build_vibronic_model,
        compute_absorption_spectrum,
        make_debye_bath_modes,
        prepare_fast_tddft_propagator,
        rollout_fssh_batched,
        rollout_lvc_ehrenfest_batched,
        rollout_mash_batched,
        rollout_unitary_streaming_field,
        solve_active_tda_states,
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


def test_fragment_localization_plasser_lischka_and_diabatization(h2o_system):
    import json
    from lio_jax.neural_tddft import (
        analyze_rt_fragment_populations,
        analyze_tda_fragments,
        build_fragment_spec,
        diabatize_fragment_states,
        pipek_mezey_localize_active,
        prepare_fast_tddft_propagator,
        solve_active_tda_states,
    )

    sp, cfg, par, _ = prepare_fast_tddft_propagator(h2o_system, dt_macro=0.10)
    # Partition H2O into O (atom 0) vs H2 (atoms 1, 2)
    frag = build_fragment_spec(h2o_system, sp, {"O": [0], "H2": [1, 2]})
    # Exact Lowdin partition of unity: sum_F Q^{(F)} == I_R
    q_sum = np.sum(frag.q_proj[:, 0], axis=0)
    assert float(np.max(np.abs(q_sum - np.eye(sp.r_dim)))) < 1e-12

    # Pipek-Mezey localization strictly increases or preserves locality & stays orthogonal
    pm = pipek_mezey_localize_active(frag)
    u = pm["u_loc"][0]
    assert float(np.max(np.abs(u.T @ u - np.eye(sp.r_dim)))) < 1e-12
    assert 0.5 < pm["mean_purity"] <= 1.0 + 1e-12

    # Plasser-Lischka 1-TDM charge-transfer numbers sum strictly to 1.0 per state
    cas = solve_active_tda_states(sp, cfg, par, n_states=6, full_casida=True)
    fa = analyze_tda_fragments(cas, frag)
    assert np.allclose(np.sum(fa["omega"], axis=(1, 2)), 1.0, atol=1e-12)
    assert np.all(fa["omega"] >= -1e-14)
    assert np.allclose(fa["le_tot"] + fa["ct_tot"], 1.0, atol=1e-12)

    # Fragment diabatization preserves exact Hamiltonian trace & orthogonality
    diab = diabatize_fragment_states(cas, frag, [0, 1, 2])
    w = diab["w_rot"]
    assert float(np.max(np.abs(w.T @ w - np.eye(3)))) < 1e-12
    assert abs(float(np.trace(diab["h_diab_ha"])) - float(np.sum(cas.energies_ha[:3]))) < 1e-12

    # Real-time fragment electron transfer sums strictly to 0.0 on any trace-conserving density
    rng = np.random.default_rng(5)
    a_r = rng.normal(scale=0.05, size=(sp.r_dim, sp.r_dim))
    u_r = np.linalg.qr(np.eye(sp.r_dim) + 0.1 * (a_r - a_r.T))[0]
    rho_rot = (u_r @ np.asarray(sp.rho0[0]) @ u_r.T)[None, :, :]
    dn = analyze_rt_fragment_populations(frag, sp, rho_rot)
    assert abs(float(np.sum(dn))) < 1e-12

    # Verify PSII P680 dimer test case metadata if present locally
    psii_meta = Path(__file__).resolve().parents[3] / "test/LIO_test/26_PSII_Dimer_TDDFT/fragments.json"
    if psii_meta.is_file():
        m = json.loads(psii_meta.read_text())
        assert m["n_atom"] == 164 and m["n_elec"] == 664
        assert len(m["fragments"]["P_D1"]) == 82 and len(m["fragments"]["P_D2"]) == 82



