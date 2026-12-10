"""Tests for `lio_jax.ml` (GL4 unitary neural TDDFT, E(3)-equivariant XC, streaming & checkpoints)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.symmetry import pack_real_density_jnp, unpack_op_jnp
from lio_jax.dynamics.tddft_mo import (
    PulseParams,
    compute_quantum_invariants,
    expm_orbital_action,
    expm_unitary_pade6,
    expm_unitary_ps12,
    prepare_tddft_system,
    unitary_newton_schulz_polish,
)
from lio_jax.integrals import solve_coulomb_ri_j
from lio_jax.ml import (
    ActiveSpaceSpec,
    EquivariantXCConfig,
    ModelConfig,
    build_aux_multipole_spec,
    build_streaming_field_nodes,
    build_training_pulses,
    compute_gl4_field_pack,
    count_params,
    eval_equivariant_xc_energy_from_a,
    eval_equivariant_xc_potential_c,
    eval_ipa_for_space,
    evaluate_prediction,
    generate_trajectory,
    init_equivariant_xc_params,
    init_unitary_params,
    load_checkpoint,
    orbital_newton_schulz_polish,
    prepare_fast_tddft_propagator,
    propagate_hartree_rpa,
    rollout_unitary_neural_tddft,
    rollout_unitary_streaming_field,
    save_checkpoint,
    select_active_window,
    train_equivariant_xc_residual,
    train_unitary_neural_tddft,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
LIO_TEST = REPO_ROOT / "test" / "LIO_test"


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
    out_ipa = eval_ipa_for_space(h2o_system, space, ood_sample)
    m_ipa = evaluate_prediction(out_ipa["dipoles"], out_ipa["rhos"], ood_sample.dipoles, ood_sample.rhos_act,
                                dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=h2o_system.occ_scale)

    assert m_u["dip_corr"] > 0.995, f"Expected OOD corr > 0.995, got {m_u['dip_corr']}"
    assert m_u["dip_nrmse"] < 0.05, f"Expected OOD dip_NRMSE < 0.05, got {m_u['dip_nrmse']}"
    assert m_u["dip_nrmse"] < 0.2 * m_rpa["dip_nrmse"], f"Should beat RPA by >5x: {m_u['dip_nrmse']} vs {m_rpa['dip_nrmse']}"
    assert m_u["dip_nrmse"] < 0.1 * m_ipa["dip_nrmse"], f"Should beat IPA by >10x: {m_u['dip_nrmse']} vs {m_ipa['dip_nrmse']}"
    assert m_u["invariants"]["idempotency_max"] < 1e-11
    assert m_u["invariants"]["trace_err_max"] < 1e-11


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

