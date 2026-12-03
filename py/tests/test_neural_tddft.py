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
    ModelConfig,
    PulseParams,
    build_streaming_field_nodes,
    build_training_pulses,
    compute_filon_field_matrix,
    compute_gl4_field_pack,
    compute_quantum_invariants,
    eval_pulse_waveform,
    expm_unitary_pade6,
    expm_unitary_ps12,
    generate_trajectory,
    init_unitary_params,
    load_checkpoint,
    optimize_laser_pulse,
    prepare_tddft_system,
    propagate_exact_tddft,
    propagate_hartree_rpa,
    rollout_unitary_neural_tddft,
    rollout_unitary_streaming_field,
    save_checkpoint,
    train_unitary_neural_tddft,
    unitary_newton_schulz_polish,
    verify_tddft_gradients,
)
from lio_jax.neural_tddft.benchmark import _eval_ipa_for_space, evaluate_prediction
from lio_jax.tddft import _pack_real_density_jnp, _unpack_op_jnp, load_td_fields

REPO_ROOT = Path(__file__).resolve().parents[2]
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
    p_pk = _pack_real_density_jnp(dr_ao, h2o_system.iu, h2o_system.ju)
    _, fj_pk = solve_coulomb_ri_j(h2o_system.coulomb, p_pk, jnp.zeros_like(h2o_system.h_tot_packed), energy_only=False)
    fj_ao = _unpack_op_jnp(fj_pk, h2o_system.iu, h2o_system.ju, h2o_system.m)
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
