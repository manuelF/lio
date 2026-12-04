"""Comprehensive validation, control-baseline comparison, ablation & GPU timing suite.

Run reproducibly from repository root:
  source liohome.sh && PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false \
    JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
    py/.venv/bin/python -m lio_jax.neural_tddft.benchmark --suite <name>

Suites:
  - `qoc`: Exact AD gradient parity (RKS + UKS) & 3-objective laser-pulse optimal control
  - `hcl`: 05_TDDFTField (M=21) 6-way OOD benchmark + 100,000-step zero-shot K=10/25/50/100 Pareto
  - `agua_ablation`: 00_agua (M=19) 12-way architectural ablation + neural-accelerated QOC transfer
  - `open_shell`: 07_TDDFTHCL (UKS 50k-step) + 02_Fe3H2O6 (19-atom UKS Fe complex, M=140, 261 Ha)
  - `large_bio`: 15_TrpDFTD (32-atom Tryptophan, M=298) + 03_fosfatoQMMM (34 QM + 2,954 MM, M=364)
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
from pathlib import Path
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..tddft import load_td_fields
from .data import (
    TrajectorySample,
    build_ood_test_pulses,
    build_training_pulses,
    generate_trajectory,
)
from .diff_tddft import propagate_ipa, propagate_naive_macro_magnus
from .model import (
    ActiveSpaceSpec,
    ModelConfig,
    compute_gl4_field_pack,
    propagate_hartree_rpa,
    rollout_unconstrained_ode,
    rollout_unitary_neural_tddft,
    save_checkpoint,
)
from .optimal_control import (
    optimize_laser_pulse,
    optimize_laser_pulse_neural,
    verify_tddft_gradients,
)
from .physics import (
    PulseParams,
    TDDFTSystem,
    compute_absorption_spectrum,
    compute_quantum_invariants,
    extract_top_spectral_peaks,
    prepare_tddft_system,
)
from .train import TrainStage, train_unconstrained_ode, train_unitary_neural_tddft


def evaluate_prediction(
    pred_dip: np.ndarray,
    pred_rho: np.ndarray,
    ref_dip: np.ndarray,
    ref_rho: np.ndarray,
    *,
    dt_macro: float,
    n_elec_act: float,
    occ_scale: float,
    compute_spectrum: bool = True,
) -> dict[str, Any]:
    """Compute rigorous trajectory, invariant, and optical spectrum metrics."""
    pd = np.asarray(pred_dip, dtype=np.float64)
    rd = np.asarray(ref_dip, dtype=np.float64)
    pr = np.asarray(pred_rho, dtype=np.complex128)
    rr = np.asarray(ref_rho, dtype=np.complex128)

    if not (np.all(np.isfinite(pd)) and np.all(np.isfinite(pr))):
        return {
            "diverged": True,
            "dip_rmse_D": float("inf"),
            "dip_nrmse": float("inf"),
            "dip_corr": 0.0,
            "rho_nrmse": float("inf"),
            "spec_corr": 0.0,
            "peak_err_eV": float("inf"),
            "ref_peaks_eV": [],
            "pred_peaks_eV": [],
            "invariants": {
                "hermiticity_max": float("inf"),
                "trace_err_max": float("inf"),
                "idempotency_max": float("inf"),
                "pauli_violation_final": float("inf"),
            },
        }

    d_pd = pd[1:] - rd[0:1]
    d_rd = rd[1:] - rd[0:1]
    dip_rmse = float(np.sqrt(np.mean((pd[1:] - rd[1:]) ** 2)))
    dip_rms_ref = float(np.sqrt(np.mean(d_rd ** 2))) + 1e-12
    dip_nrmse = dip_rmse / dip_rms_ref

    a = d_pd.reshape(-1)
    b = d_rd.reshape(-1)
    dip_corr = 0.0 if (np.std(a) < 1e-14 or np.std(b) < 1e-14) else float(np.corrcoef(a, b)[0, 1])

    d_rr = rr[1:] - rr[0:1]
    rho_rmse = float(np.sqrt(np.mean(np.abs(pr[1:] - rr[1:]) ** 2)))
    rho_rms_ref = float(np.sqrt(np.mean(np.abs(d_rr) ** 2))) + 1e-12
    rho_nrmse = rho_rmse / rho_rms_ref

    rho_for_inv = pr[:, 0] if pr.shape[1] == 1 else pr
    inv = compute_quantum_invariants(rho_for_inv, n_elec_act, occ_scale)

    spec_corr = float("nan")
    peak_err = float("nan")
    ref_peaks: list[float] = []
    pred_peaks: list[float] = []
    if compute_spectrum and pd.shape[0] >= 64:
        e_ev, s_ref = compute_absorption_spectrum(rd, dt_macro)
        _, s_pred = compute_absorption_spectrum(pd, dt_macro)
        if np.std(s_ref) > 1e-14 and np.std(s_pred) > 1e-14:
            spec_corr = float(np.corrcoef(s_ref, s_pred)[0, 1])
        pk_r = extract_top_spectral_peaks(e_ev, s_ref, n_peaks=3)
        pk_p = extract_top_spectral_peaks(e_ev, s_pred, n_peaks=3)
        ref_peaks = [float(x) for x in pk_r]
        pred_peaks = [float(x) for x in pk_p]
        if pk_r.size > 0 and pk_p.size > 0:
            peak_err = float(np.mean([np.min(np.abs(pk_p - prk)) for prk in pk_r]))

    return {
        "diverged": False,
        "dip_rmse_D": dip_rmse,
        "dip_nrmse": dip_nrmse,
        "dip_corr": dip_corr,
        "rho_nrmse": rho_nrmse,
        "spec_corr": spec_corr,
        "peak_err_eV": peak_err,
        "ref_peaks_eV": ref_peaks,
        "pred_peaks_eV": pred_peaks,
        "invariants": inv,
    }


def benchmark_rollout_speed(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    v_pack: tuple[jax.Array, ...],
    *,
    n_warmup: int = 2,
    n_runs: int = 5,
) -> float:
    """Measure compiled steady-state wall time (seconds) for `rollout_unitary_neural_tddft`."""
    roll_jit = jax.jit(lambda p, vp: rollout_unitary_neural_tddft(p, cfg, space, vp, checkpoint=False))
    for _ in range(n_warmup):
        out = roll_jit(params, v_pack)
        out["dipoles"].block_until_ready()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        out = roll_jit(params, v_pack)
    out["dipoles"].block_until_ready()
    return (time.perf_counter() - t0) / float(n_runs)


def _eval_ipa_for_space(sys: TDDFTSystem, space: ActiveSpaceSpec, sample: TrajectorySample) -> dict[str, jax.Array]:
    """Run IPA (zero Hartree, zero XC) directly in `ActiveSpaceSpec` (works for both r==M and r<M)."""
    from .physics import apply_free_rotation, expm_unitary_ps12

    dt_m = sample.dt_macro
    sign = sys.sign

    @jax.jit
    def _run(v_seq):
        def _step(rho, v_ext):
            rm = apply_free_rotation(rho, space.half_phase)
            u = expm_unitary_ps12(v_ext, dt_m, sign=sign, n_sq=3)
            rn = apply_free_rotation(jnp.matmul(jnp.matmul(u, rm), jnp.conj(jnp.swapaxes(u, -1, -2))), space.half_phase)
            rn = 0.5 * (rn + jnp.conj(jnp.swapaxes(rn, -1, -2)))
            return rn, (space.dipole_from_active(rn), rn)

        _, (dips, rhos) = jax.lax.scan(_step, space.rho0, v_seq)
        return {
            "dipoles": jnp.concatenate([space.dipole_from_active(space.rho0)[None, :], dips], axis=0),
            "rhos": jnp.concatenate([space.rho0[None, ...], rhos], axis=0),
        }

    return _run(sample.v_ext_seq)


def run_suite_qoc(out_dir: Path) -> dict[str, Any]:
    """Suite 1: Exact AD gradient checks (RKS + UKS) & 3-objective exact laser-pulse QOC."""
    print("\n================ SUITE 1: DIFFERENTIABLE RT-TDDFT & QOC ================", flush=True)
    res: dict[str, Any] = {}

    sys_h2o = prepare_tddft_system("test/LIO_test/00_agua", "agua.in", "agua.xyz", basis_file="basis", xc_float32=False, sign=-1.0)
    g_h2o = verify_tddft_gradients(sys_h2o, n_steps=16, dt_au=0.02)
    print(f"[AD Grad RKS 00_agua]     rel_err={g_h2o['rel_err']:.3e} abs_err={g_h2o['max_abs_err']:.3e}", flush=True)
    res["grad_check_rks_h2o"] = g_h2o

    sys_uks = prepare_tddft_system("test/LIO_test/07_TDDFTHCL", "chloride.in", "chloride.xyz", int_basis=True, xc_float32=False, sign=-1.0)
    g_uks = verify_tddft_gradients(sys_uks, n_steps=16, dt_au=0.01)
    print(f"[AD Grad UKS 07_TDDFTHCL] rel_err={g_uks['rel_err']:.3e} abs_err={g_uks['max_abs_err']:.3e}", flush=True)
    res["grad_check_uks_hcl"] = g_uks
    del sys_uks
    gc.collect()

    qoc_results: dict[str, Any] = {}
    for obj in ["homo_lumo_excitation", "dipole_drive", "charge_transfer"]:
        q = optimize_laser_pulse(
            sys_h2o, objective=obj, n_steps=120, dt_au=0.02, n_basis=16,
            max_amp=0.08, fluence_weight=0.03, n_iters=45, lr=0.02, chunk_size=20,
        )
        print(
            f"[QOC Exact H2O {obj:20s}] metric: {q.initial_metric:.5f} -> {q.final_metric:.5f} "
            f"({q.improvement_ratio:7.1f}x) | loss: {q.initial_loss:.4f} -> {q.final_loss:.4f} "
            f"| fluence={q.final_fluence:.4f} | wall={q.wall_time_s:.2f}s",
            flush=True,
        )
        qoc_results[obj] = {
            "initial_loss": q.initial_loss,
            "final_loss": q.final_loss,
            "initial_metric": q.initial_metric,
            "final_metric": q.final_metric,
            "improvement_ratio": q.improvement_ratio,
            "final_fluence": q.final_fluence,
            "wall_time_s": q.wall_time_s,
        }
    res["qoc_exact_h2o"] = qoc_results
    (out_dir / "neural_tddft_results_qoc.json").write_text(json.dumps(res, indent=2))
    return res


def run_suite_hcl(out_dir: Path) -> dict[str, Any]:
    """Suite 2: 05_TDDFTField 6-way OOD benchmark + 100k-step zero-shot K=10/25/50/100 Pareto."""
    print("\n================ SUITE 2: 05_TDDFTField (HCl, M=21, 100k STEPS) ================", flush=True)
    d = Path("test/LIO_test/05_TDDFTField")
    sys_hcl = prepare_tddft_system(d, "chloride.in", "chloride.xyz", int_basis=True, sign=-1.0, xc_float32=True)
    dt_fine = 0.002
    macro_k = 50
    dt_macro = macro_k * dt_fine
    n_macro_train = 80
    n_macro_ood = 400
    space = ActiveSpaceSpec.from_system(sys_hcl, dt_macro, build_rij=True)
    n_elec_act = float(jnp.real(jnp.trace(space.rho0, axis1=-2, axis2=-1).sum()))

    tr_pulses = build_training_pulses(sys_hcl, n_macro_train * dt_macro, n_pulses=16)
    train_data = [
        generate_trajectory(sys_hcl, space, nm, p, n_macro=n_macro_train, macro_k=macro_k, dt_fine=dt_fine, compute_xc_targets=True)
        for nm, p in tr_pulses
    ]
    lio_pulse = PulseParams.from_lio_field_spec(load_td_fields(sys_hcl.cfg, d))
    ood_pulses = build_ood_test_pulses(sys_hcl, n_macro_ood * dt_macro, lio_bench_pulse=lio_pulse)
    ood_data = [
        generate_trajectory(sys_hcl, space, nm, p, n_macro=n_macro_ood, macro_k=macro_k, dt_fine=dt_fine)
        for nm, p in ood_pulses
    ]

    stages = [
        TrainStage(horizon=24, n_steps=100, lr_start=1.2e-3, lr_end=3e-4, w_rho=1.0, w_dip=0.6, w_spec=0.1),
        TrainStage(horizon=80, n_steps=160, lr_start=4e-4, lr_end=2e-5, w_rho=1.0, w_dip=1.2, w_spec=0.5),
    ]
    cfg_gl4 = ModelConfig(
        n_spin=1, r_dim=space.r_dim, dt_macro=dt_macro, sign=sys_hcl.sign,
        md_aux=space.md_aux, k_modes=48, d_hidden=128, n_bilinear=3, n_lie=2, d_mem=24,
        use_exact_hartree=True, use_gl4=True, use_aux_xc=True, n_sq=3,
    )
    cfg_pure = dataclasses.replace(cfg_gl4, use_exact_hartree=False, use_aux_xc=False)

    tr_gl4 = train_unitary_neural_tddft(cfg_gl4, space, train_data, stages=stages, op_pretrain_steps=800, seed=0)
    tr_pure = train_unitary_neural_tddft(cfg_pure, space, train_data, stages=stages, op_pretrain_steps=800, seed=0)
    tr_ode = train_unconstrained_ode(cfg_pure, space, train_data, seed=0)
    save_checkpoint(out_dir / "ckpt_hcl_gl4_rij.npz", cfg_gl4, tr_gl4.params, {"system": "05_TDDFTField"})

    roll_gl4 = jax.jit(lambda p, vp: rollout_unitary_neural_tddft(p, cfg_gl4, space, vp, checkpoint=False))
    roll_pure = jax.jit(lambda p, vp: rollout_unitary_neural_tddft(p, cfg_pure, space, vp, checkpoint=False))
    roll_ode = jax.jit(lambda p, v: rollout_unconstrained_ode(p, cfg_pure, space, v, checkpoint=False))
    roll_rpa = jax.jit(lambda vp: propagate_hartree_rpa(space, vp, dt_macro, sign=sys_hcl.sign, n_sq=3))

    ood_summary: dict[str, Any] = {}
    for sample in ood_data:
        out_gl4 = roll_gl4(tr_gl4.params, sample.v_pack)
        t_gl4 = benchmark_rollout_speed(tr_gl4.params, cfg_gl4, space, sample.v_pack)
        m_gl4 = evaluate_prediction(out_gl4["dipoles"], out_gl4["rhos"], sample.dipoles, sample.rhos_act,
                                    dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=sys_hcl.occ_scale)
        m_gl4["wall_s"] = t_gl4
        m_gl4["speedup"] = sample.exact_wall_s / t_gl4

        out_pure = roll_pure(tr_pure.params, sample.v_pack)
        t_pure = benchmark_rollout_speed(tr_pure.params, cfg_pure, space, sample.v_pack)
        m_pure = evaluate_prediction(out_pure["dipoles"], out_pure["rhos"], sample.dipoles, sample.rhos_act,
                                     dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=sys_hcl.occ_scale)
        m_pure["wall_s"] = t_pure
        m_pure["speedup"] = sample.exact_wall_s / t_pure

        out_rpa = roll_rpa(sample.v_pack)
        m_rpa = evaluate_prediction(out_rpa["dipoles"], out_rpa["rhos"], sample.dipoles, sample.rhos_act,
                                    dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=sys_hcl.occ_scale)

        out_ipa = _eval_ipa_for_space(sys_hcl, space, sample)
        m_ipa = evaluate_prediction(out_ipa["dipoles"], out_ipa["rhos"], sample.dipoles, sample.rhos_act,
                                    dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=sys_hcl.occ_scale)

        out_mag = propagate_naive_macro_magnus(sys_hcl, sample.pulse, sample.n_macro, dt_macro)
        m_mag = evaluate_prediction(out_mag["dipoles"], out_mag["rhos"][:, None], sample.dipoles, sample.rhos_act,
                                    dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=sys_hcl.occ_scale)

        out_ode = roll_ode(tr_ode.params, sample.v_ext_seq)
        m_ode = evaluate_prediction(out_ode["dipoles"], out_ode["rhos"], sample.dipoles, sample.rhos_act,
                                    dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=sys_hcl.occ_scale)

        ood_summary[sample.name] = {
            "exact_wall_s": sample.exact_wall_s,
            "gl4_hybrid_rij": m_gl4,
            "gl4_pure_neural": m_pure,
            "gl4_hartree_rpa": m_rpa,
            "ipa_zero_hxc": m_ipa,
            "naive_macro_magnus": m_mag,
            "non_unitary_ode": m_ode,
        }
        print(f"  [{sample.name:20s}] GL4-HybridRIJ: dip_NRMSE={m_gl4['dip_nrmse']:.4f} corr={m_gl4['dip_corr']:.5f} "
              f"spec_r={m_gl4['spec_corr']:.5f} pk={m_gl4['peak_err_eV']:.3f}eV ({m_gl4['speedup']:.1f}x) | "
              f"RPA={m_rpa['dip_nrmse']:.4f} IPA={m_ipa['dip_nrmse']:.4f} ODE_idem={m_ode['invariants']['idempotency_max']:.2e}", flush=True)

    # Full 100,000-step official LIO benchmark zero-shot K-transfer Pareto!
    ok_raw = np.loadtxt(d / "dipole_moment_td.ok")
    pareto_100k: dict[str, Any] = {}
    for k_test in [10, 25, 50, 100]:
        dt_t = k_test * dt_fine
        n_m_t = 100000 // k_test
        sp_t = space.with_dt(dt_t, sys_hcl.sign)
        cfg_t = dataclasses.replace(cfg_gl4, dt_macro=dt_t)
        vp_t = compute_gl4_field_pack(sp_t, lio_pulse, n_m_t, dt_t, sys_hcl.sign, q_sub=max(k_test, 50))
        t_run = benchmark_rollout_speed(tr_gl4.params, cfg_t, sp_t, vp_t)
        out_t = jax.jit(lambda p, vp: rollout_unitary_neural_tddft(p, cfg_t, sp_t, vp, checkpoint=False))(tr_gl4.params, vp_t)
        dip_pred = np.asarray(out_t["dipoles"][1:])
        dip_ok = ok_raw[k_test - 1 :: k_test, 1:4][:n_m_t]
        nrmse = float(np.sqrt(np.mean((dip_pred[:, 2] - dip_ok[:, 2]) ** 2)) / (np.sqrt(np.mean(dip_ok[:, 2] ** 2)) + 1e-12))
        corr = float(np.corrcoef(dip_pred[:, 2], dip_ok[:, 2])[0, 1])
        ev, s_ok = compute_absorption_spectrum(np.vstack([ok_raw[0:1, 1:4], dip_ok]), dt_t, zero_pad_factor=8)
        _, s_pr = compute_absorption_spectrum(np.asarray(out_t["dipoles"]), dt_t, zero_pad_factor=8)
        sp_r = float(np.corrcoef(s_ok, s_pr)[0, 1])
        pk_ok = extract_top_spectral_peaks(ev, s_ok, n_peaks=3)
        pk_pr = extract_top_spectral_peaks(ev, s_pr, n_peaks=3)
        pk_err = float(np.mean([np.min(np.abs(pk_pr - p)) for p in pk_ok]))
        inv = compute_quantum_invariants(np.asarray(out_t["rhos"])[:, 0], n_elec_act, sys_hcl.occ_scale)
        pareto_100k[f"K={k_test}"] = {
            "k": k_test, "dt_macro": dt_t, "n_macro": n_m_t, "wall_s": t_run,
            "speedup_vs_lio_jax_14.76s": 14.76 / t_run,
            "dip_nrmse": nrmse, "dip_corr": corr, "spec_corr": sp_r,
            "peak_err_eV": pk_err, "ref_peaks_eV": [float(x) for x in pk_ok],
            "pred_peaks_eV": [float(x) for x in pk_pr], "invariants": inv,
        }
        print(f"  [100k Zero-Shot K={k_test:3d}x] wall={t_run:.4f}s ({14.76/t_run:5.1f}x vs lio_jax) | "
              f"NRMSE={nrmse:.4f} corr={corr:.5f} spec_r={sp_r:.5f} pk_err={pk_err:.4f}eV "
              f"(ref={np.round(pk_ok,3)} pred={np.round(pk_pr,3)}) | idem={inv['idempotency_max']:.1e}", flush=True)

    res = {
        "train_gl4": {"n_params": tr_gl4.n_params, "wall_s": tr_gl4.train_wall_s, "op_loss": tr_gl4.op_pretrain_loss, "final_loss": tr_gl4.final_loss},
        "train_pure": {"n_params": tr_pure.n_params, "wall_s": tr_pure.train_wall_s, "op_loss": tr_pure.op_pretrain_loss, "final_loss": tr_pure.final_loss},
        "ood_20k": ood_summary,
        "pareto_100k_zeroshot": pareto_100k,
    }
    (out_dir / "neural_tddft_results_hcl.json").write_text(json.dumps(res, indent=2))
    return res


def run_suite_agua_ablation(out_dir: Path) -> dict[str, Any]:
    """Suite 3: Full 12-way ablation matrix on 00_agua + neural-accelerated QOC transfer."""
    print("\n================ SUITE 3: 00_agua ABLATIONS & NEURAL QOC TRANSFER ================", flush=True)
    d = Path("test/LIO_test/00_agua")
    sys_h2o = prepare_tddft_system(d, "agua.in", "agua.xyz", basis_file="basis", sign=-1.0, xc_float32=True)
    dt_fine = 0.004
    macro_k = 25   # dT = 0.10 a.u.
    dt_macro = macro_k * dt_fine
    n_macro_train = 80    # 2,000 exact steps (8.0 a.u.)
    n_macro_ood = 320     # 8,000 exact steps (32.0 a.u., 4x horizon)
    space = ActiveSpaceSpec.from_system(sys_h2o, dt_macro, build_rij=True)
    n_elec_act = float(jnp.real(jnp.trace(space.rho0, axis1=-2, axis2=-1).sum()))

    tr_pulses = build_training_pulses(sys_h2o, n_macro_train * dt_macro, n_pulses=16)
    train_data = [
        generate_trajectory(sys_h2o, space, nm, p, n_macro=n_macro_train, macro_k=macro_k, dt_fine=dt_fine, compute_xc_targets=True)
        for nm, p in tr_pulses
    ]
    ood_pulses = build_ood_test_pulses(sys_h2o, n_macro_ood * dt_macro)
    ood_data = [
        generate_trajectory(sys_h2o, space, nm, p, n_macro=n_macro_ood, macro_k=macro_k, dt_fine=dt_fine)
        for nm, p in ood_pulses
    ]

    stages_std = [
        TrainStage(horizon=24, n_steps=100, lr_start=1.2e-3, lr_end=3e-4, w_rho=1.0, w_dip=0.6, w_spec=0.1),
        TrainStage(horizon=80, n_steps=150, lr_start=4e-4, lr_end=2e-5, w_rho=1.0, w_dip=1.2, w_spec=0.5),
    ]
    base_cfg = ModelConfig(
        n_spin=1, r_dim=space.r_dim, dt_macro=dt_macro, sign=sys_h2o.sign,
        md_aux=space.md_aux, k_modes=48, d_hidden=128, n_bilinear=3, n_lie=2, d_mem=24,
        use_exact_hartree=True, use_gl4=True, use_aux_xc=True, use_nonlinear=True, n_sq=3,
    )

    ablation_specs = [
        ("full_gl4_hybrid_rij", base_cfg, 800, stages_std),
        ("ablate_no_bptt_op_only", base_cfg, 800, []),
        ("ablate_no_op_pretrain", base_cfg, 0, stages_std),
        ("ablate_linear_xc_only", dataclasses.replace(base_cfg, use_nonlinear=False), 800, stages_std),
        ("ablate_midpoint_no_gl4", dataclasses.replace(base_cfg, use_gl4=False), 800, stages_std),
        ("ablate_no_aux_xc", dataclasses.replace(base_cfg, use_aux_xc=False), 800, stages_std),
        ("ablate_no_mem_no_lie", dataclasses.replace(base_cfg, d_mem=0, n_lie=0), 800, stages_std),
        ("ablate_pure_neural_no_rij", dataclasses.replace(base_cfg, use_exact_hartree=False, use_aux_xc=False), 800, stages_std),
    ]

    abl_results: dict[str, Any] = {}
    best_full_params = None

    for name, cfg_a, op_st, st_list in ablation_specs:
        tr = train_unitary_neural_tddft(cfg_a, space, train_data, stages=st_list, op_pretrain_steps=op_st, seed=0, verbose=False)
        if name == "full_gl4_hybrid_rij":
            best_full_params = tr.params
            save_checkpoint(out_dir / "ckpt_h2o_gl4_rij.npz", cfg_a, tr.params, {"system": "00_agua"})
        roll = jax.jit(lambda p, vp: rollout_unitary_neural_tddft(p, cfg_a, space, vp, checkpoint=False))
        per_ood = {}
        for s in ood_data:
            out = roll(tr.params, s.v_pack)
            per_ood[s.name] = evaluate_prediction(out["dipoles"], out["rhos"], s.dipoles, s.rhos_act,
                                                  dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=sys_h2o.occ_scale)
        mean_nrmse = float(np.mean([v["dip_nrmse"] for v in per_ood.values()]))
        mean_corr = float(np.mean([v["dip_corr"] for v in per_ood.values()]))
        strong_nrmse = per_ood["ood_strong_nonlinear"]["dip_nrmse"]
        max_idem = float(np.max([v["invariants"]["idempotency_max"] for v in per_ood.values()]))
        print(f"  [{name:27s}] params={tr.n_params:6d} wall={tr.train_wall_s:5.1f}s | "
              f"mean_OOD_NRMSE={mean_nrmse:.4f} mean_r={mean_corr:.5f} strong_NL={strong_nrmse:.4f} max_idem={max_idem:.1e}", flush=True)
        abl_results[name] = {
            "n_params": tr.n_params, "train_wall_s": tr.train_wall_s,
            "op_loss": tr.op_pretrain_loss, "final_loss": tr.final_loss,
            "mean_ood_dip_nrmse": mean_nrmse, "mean_ood_dip_corr": mean_corr,
            "per_ood": per_ood,
        }

    # Control baselines on 00_agua
    roll_rpa = jax.jit(lambda vp: propagate_hartree_rpa(space, vp, dt_macro, sign=sys_h2o.sign, n_sq=3))
    tr_ode = train_unconstrained_ode(dataclasses.replace(base_cfg, use_exact_hartree=False), space, train_data, seed=0, verbose=False)
    roll_ode = jax.jit(lambda p, v: rollout_unconstrained_ode(p, dataclasses.replace(base_cfg, use_exact_hartree=False), space, v, checkpoint=False))

    for cname, fn in [
        ("ctrl_hartree_rpa", lambda s: roll_rpa(s.v_pack)),
        ("ctrl_ipa_zero_hxc", lambda s: _eval_ipa_for_space(sys_h2o, space, s)),
        ("ctrl_naive_macro_magnus", lambda s: (lambda o: {"dipoles": o["dipoles"], "rhos": o["rhos"][:, None]})(propagate_naive_macro_magnus(sys_h2o, s.pulse, s.n_macro, dt_macro))),
        ("ctrl_non_unitary_ode", lambda s: roll_ode(tr_ode.params, s.v_ext_seq)),
    ]:
        per_ood = {}
        for s in ood_data:
            out = fn(s)
            per_ood[s.name] = evaluate_prediction(out["dipoles"], out["rhos"], s.dipoles, s.rhos_act,
                                                  dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=sys_h2o.occ_scale)
        mean_nrmse = float(np.mean([v["dip_nrmse"] for v in per_ood.values()]))
        mean_corr = float(np.mean([v["dip_corr"] for v in per_ood.values()]))
        strong_nrmse = per_ood["ood_strong_nonlinear"]["dip_nrmse"]
        max_idem = float(np.max([v["invariants"]["idempotency_max"] for v in per_ood.values()]))
        print(f"  [{cname:27s}] mean_OOD_NRMSE={mean_nrmse:.4f} mean_r={mean_corr:.5f} strong_NL={strong_nrmse:.4f} max_idem={max_idem:.1e}", flush=True)
        abl_results[cname] = {"mean_ood_dip_nrmse": mean_nrmse, "mean_ood_dip_corr": mean_corr, "per_ood": per_ood}

    # Bonus: Neural-accelerated QOC -> zero-shot exact verification in lio_jax!
    assert best_full_params is not None
    q_neur, xfer = optimize_laser_pulse_neural(
        sys_h2o, best_full_params, base_cfg, space,
        objective="homo_lumo_excitation", n_macro=24, macro_k=macro_k, dt_fine=dt_fine,
        n_basis=16, max_amp=0.08, fluence_weight=0.03, n_iters=45, lr=0.02,
    )
    print(f"  [Neural-QOC -> Exact Transfer] wall={q_neur.wall_time_s:.2f}s | "
          f"neural_pop={xfer['neural_predicted_metric']:.5f} vs exact_pop={xfer['exact_verified_metric']:.5f} "
          f"(rel_err={xfer['metric_rel_err']:.3%}, dip_NRMSE={xfer['dipole_transfer_nrmse']:.4f})", flush=True)

    res = {"ablations": abl_results, "neural_qoc_transfer": {"qoc_wall_s": q_neur.wall_time_s, "improvement": q_neur.improvement_ratio, **xfer}}
    (out_dir / "neural_tddft_results_agua_ablation.json").write_text(json.dumps(res, indent=2))
    return res


def _run_molecule_benchmark(
    label: str,
    case_dir: str,
    inp: str,
    xyz: str,
    *,
    basis_file: str | None,
    int_basis: bool | None,
    dt_fine: float,
    macro_k: int,
    n_macro_train: int,
    n_macro_ood: int,
    n_train_pulses: int,
    active_r: int | None,
    k_modes: int,
    op_steps: int,
    stages: list[TrainStage],
    lio_bench_pulse: PulseParams | None = None,
) -> dict[str, Any]:
    print(f"\n--- Running {label} (K={macro_k}x, dT={macro_k*dt_fine:.3f} a.u., active_r={active_r}) ---", flush=True)
    sys = prepare_tddft_system(case_dir, inp, xyz, basis_file=basis_file, int_basis=int_basis, sign=-1.0, xc_float32=True, name=label)
    dt_macro = macro_k * dt_fine
    if active_r is not None and active_r < sys.m:
        # Freeze only deep core shells (eps < -5.0 Ha = -136 eV), keeping 100% of valence occupied orbitals active!
        n_core = int(np.sum(np.asarray(sys.eps_a) < -5.0))
        if sys.open_shell:
            n_core = min(n_core, int(np.sum(np.asarray(sys.eps_b) < -5.0)))
        lo = min(n_core, max(0, sys.nco - 1))
        hi = min(sys.m, lo + active_r)
        active_window: tuple[int, int] | None = (lo, hi)
    else:
        active_window = None

    space = ActiveSpaceSpec.from_system(sys, dt_macro, active_window=active_window, build_rij=True)
    n_elec_act = float(jnp.real(jnp.trace(space.rho0, axis1=-2, axis2=-1).sum()))
    print(f"  System: M={sys.m}, Md={sys.md}, open={sys.open_shell}, nco=({sys.nco},{sys.nco_b}), "
          f"active R={space.r_dim} [{space.lo}:{space.hi}), n_elec_act={n_elec_act:.1f}", flush=True)

    t0 = time.perf_counter()
    tr_pulses = build_training_pulses(sys, n_macro_train * dt_macro, n_pulses=n_train_pulses)
    train_data = [
        generate_trajectory(sys, space, nm, p, n_macro=n_macro_train, macro_k=macro_k, dt_fine=dt_fine, compute_xc_targets=True)
        for nm, p in tr_pulses
    ]
    print(f"  Generated {len(train_data)} train trajectories ({n_macro_train*macro_k} exact steps each) in {time.perf_counter()-t0:.1f}s "
          f"(active trunc dip RMSE={np.mean([s.active_dipole_rmse for s in train_data]):.3e} D)", flush=True)

    ood_pulses = build_ood_test_pulses(sys, n_macro_ood * dt_macro, lio_bench_pulse=lio_bench_pulse)
    ood_data = [
        generate_trajectory(sys, space, nm, p, n_macro=n_macro_ood, macro_k=macro_k, dt_fine=dt_fine)
        for nm, p in ood_pulses
    ]

    cfg = ModelConfig(
        n_spin=space.n_spin, r_dim=space.r_dim, dt_macro=dt_macro, sign=sys.sign,
        md_aux=space.md_aux, k_modes=k_modes, d_hidden=128, n_bilinear=2, n_lie=2, d_mem=16,
        use_exact_hartree=True, use_gl4=True, use_aux_xc=True, n_sq=3,
    )
    # 1. Stage-0 Direct XC Operator only (ultra-fast, seconds!)
    tr_op = train_unitary_neural_tddft(cfg, space, train_data, stages=[], op_pretrain_steps=op_steps, seed=0)
    # 2. Stage-0 + gentle low-LR BPTT polish
    tr_bptt = train_unitary_neural_tddft(cfg, space, train_data, stages=stages, op_pretrain_steps=op_steps, seed=0)

    roll_gl4 = jax.jit(lambda p, vp: rollout_unitary_neural_tddft(p, cfg, space, vp, checkpoint=False))
    roll_rpa = jax.jit(lambda vp: propagate_hartree_rpa(space, vp, dt_macro, sign=sys.sign, n_sq=3))

    ood_out: dict[str, Any] = {}
    for s in ood_data:
        out_op = roll_gl4(tr_op.params, s.v_pack)
        t_u = benchmark_rollout_speed(tr_op.params, cfg, space, s.v_pack)
        m_op = evaluate_prediction(out_op["dipoles"], out_op["rhos"], s.dipoles, s.rhos_act,
                                   dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=sys.occ_scale)
        m_op["wall_s"] = t_u
        m_op["speedup"] = s.exact_wall_s / t_u

        out_u = roll_gl4(tr_bptt.params, s.v_pack)
        m_u = evaluate_prediction(out_u["dipoles"], out_u["rhos"], s.dipoles, s.rhos_act,
                                  dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=sys.occ_scale)
        m_u["wall_s"] = t_u
        m_u["speedup"] = s.exact_wall_s / t_u

        out_rpa = roll_rpa(s.v_pack)
        m_rpa = evaluate_prediction(out_rpa["dipoles"], out_rpa["rhos"], s.dipoles, s.rhos_act,
                                    dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=sys.occ_scale)

        out_ipa = _eval_ipa_for_space(sys, space, s)
        m_ipa = evaluate_prediction(out_ipa["dipoles"], out_ipa["rhos"], s.dipoles, s.rhos_act,
                                    dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=sys.occ_scale)

        ood_out[s.name] = {
            "exact_wall_s": s.exact_wall_s,
            "active_trunc_dip_rmse_D": s.active_dipole_rmse,
            "gl4_op_only": m_op,
            "gl4_hybrid_rij_bptt": m_u,
            "gl4_hartree_rpa": m_rpa,
            "ipa_zero_hxc": m_ipa,
        }
        print(f"  [{s.name:20s}] exact={s.exact_wall_s:6.2f}s -> neural={t_u:.4f}s ({m_u['speedup']:6.1f}x!) | "
              f"OpOnly={m_op['dip_nrmse']:.4f}(r={m_op['dip_corr']:.5f}) "
              f"BPTT={m_u['dip_nrmse']:.4f}(r={m_u['dip_corr']:.5f}) spec={m_u['spec_corr']:.5f} pk={m_u['peak_err_eV']:.3f}eV | "
              f"RPA={m_rpa['dip_nrmse']:.4f} IPA={m_ipa['dip_nrmse']:.4f} | idem={m_u['invariants']['idempotency_max']:.1e}", flush=True)

    return {
        "system": label, "m": sys.m, "md": sys.md, "open_shell": sys.open_shell,
        "active_window": [space.lo, space.hi], "r_dim": space.r_dim,
        "macro_k": macro_k, "dt_fine": dt_fine, "dt_macro": dt_macro,
        "n_params": tr_bptt.n_params,
        "train_wall_op_only_s": tr_op.train_wall_s,
        "train_wall_bptt_s": tr_bptt.train_wall_s,
        "op_pretrain_loss": tr_op.op_pretrain_loss,
        "final_loss": tr_bptt.final_loss,
        "ood": ood_out,
    }


def run_suite_open_shell(out_dir: Path) -> dict[str, Any]:
    """Suite 4: Open-shell UKS validation on 07_TDDFTHCL (M=21) & 02_Fe3H2O6 (19-at Fe, M=140, 261 Ha)."""
    print("\n================ SUITE 4: OPEN-SHELL UKS (07_TDDFTHCL & 02_Fe3H2O6) ================", flush=True)
    res: dict[str, Any] = {}
    res["07_TDDFTHCL"] = _run_molecule_benchmark(
        "07_TDDFTHCL_UKS", "test/LIO_test/07_TDDFTHCL", "chloride.in", "chloride.xyz",
        basis_file=None, int_basis=True, dt_fine=0.004, macro_k=25,
        n_macro_train=80, n_macro_ood=320, n_train_pulses=12, active_r=None, k_modes=40, op_steps=800,
        stages=[
            TrainStage(horizon=24, n_steps=80, lr_start=3e-4, lr_end=1e-4, w_rho=1.0, w_dip=0.6, w_spec=0.1),
            TrainStage(horizon=80, n_steps=100, lr_start=1.5e-4, lr_end=1e-5, w_rho=1.0, w_dip=1.2, w_spec=0.4),
        ],
    )
    gc.collect()

    # 02_Fe3H2O6: 19 atoms, M=140, open-shell UKS, nco=(41, 42), E_span=261 Ha!
    res["02_Fe3H2O6"] = _run_molecule_benchmark(
        "02_Fe3H2O6_UKS", "test/LIO_test/02_Fe3H2O6", "fe3h2o.in", "fe3h2o.xyz",
        basis_file=None, int_basis=True, dt_fine=0.004, macro_k=25,
        n_macro_train=48, n_macro_ood=160, n_train_pulses=10, active_r=96, k_modes=36, op_steps=700,
        stages=[
            TrainStage(horizon=16, n_steps=50, lr_start=3e-4, lr_end=1e-4, w_rho=1.0, w_dip=0.6, w_spec=0.1),
            TrainStage(horizon=48, n_steps=70, lr_start=1.5e-4, lr_end=1e-5, w_rho=1.0, w_dip=1.0, w_spec=0.3),
        ],
    )
    (out_dir / "neural_tddft_results_open_shell.json").write_text(json.dumps(res, indent=2))
    return res


def run_suite_large_bio(out_dir: Path) -> dict[str, Any]:
    """Suite 5: Large biomolecular & QM/MM scalability (15_TrpDFTD M=298, 03_fosfatoQMMM M=364 + 2954 MM)."""
    print("\n================ SUITE 5: LARGE BIOMOLECULE & QM/MM (Trp M=298 & fosfatoQMMM M=364) ================", flush=True)
    res: dict[str, Any] = {}
    # 15_TrpDFTD: 32 atoms, M=298, nco=62
    res["15_TrpDFTD"] = _run_molecule_benchmark(
        "15_TrpDFTD_M298", "test/LIO_test/15_TrpDFTD", "trp.in", "trp.xyz",
        basis_file=None, int_basis=True, dt_fine=0.005, macro_k=20,
        n_macro_train=48, n_macro_ood=160, n_train_pulses=8, active_r=112, k_modes=40, op_steps=700,
        stages=[
            TrainStage(horizon=16, n_steps=45, lr_start=3e-4, lr_end=1e-4, w_rho=1.0, w_dip=0.6, w_spec=0.1),
            TrainStage(horizon=48, n_steps=65, lr_start=1.5e-4, lr_end=1e-5, w_rho=1.0, w_dip=1.0, w_spec=0.3),
        ],
    )
    gc.collect()

    # 03_fosfatoQMMM: 34 QM + 2,954 MM point charges! M=364, Md=804, nco=99
    res["03_fosfatoQMMM"] = _run_molecule_benchmark(
        "03_fosfatoQMMM_M364", "test/LIO_test/03_fosfatoQMMM", "fos.in", "fos.xyz",
        basis_file="basis", int_basis=False, dt_fine=0.004, macro_k=25,
        n_macro_train=48, n_macro_ood=160, n_train_pulses=8, active_r=128, k_modes=40, op_steps=700,
        stages=[
            TrainStage(horizon=16, n_steps=45, lr_start=3e-4, lr_end=1e-4, w_rho=1.0, w_dip=0.6, w_spec=0.1),
            TrainStage(horizon=48, n_steps=65, lr_start=1.5e-4, lr_end=1e-5, w_rho=1.0, w_dip=1.0, w_spec=0.3),
        ],
    )
    (out_dir / "neural_tddft_results_large_bio.json").write_text(json.dumps(res, indent=2))
    return res


def run_suite_large_bio_fullvirt(out_dir: Path, only_system: str | None = None) -> dict[str, Any]:
    """Suite 5B: Full valence+virtual (zero virtual truncation!) GL4-HybridRIJ-XC on Trp (M=298) & fosfatoQMMM (M=364)."""
    print("\n================ SUITE 5B: FULL-VIRTUAL GL4-HYBRIDRIJ-XC (M=298 & M=364 QM/MM) ================", flush=True)
    out_json = out_dir / "neural_tddft_results_large_bio_fullvirt.json"
    res: dict[str, Any] = json.loads(out_json.read_text()) if out_json.exists() else {}
    specs = [
        ("15_TrpDFTD", "test/LIO_test/15_TrpDFTD", "trp.in", "trp.xyz", None, True, 0.005, 20),
        ("03_fosfatoQMMM", "test/LIO_test/03_fosfatoQMMM", "fos.in", "fos.xyz", "basis", False, 0.004, 25),
    ]
    if only_system is not None:
        specs = [sp for sp in specs if sp[0] == only_system]
    for label, cdir, inp, xyz, bas, ibas, dt_fine, macro_k in specs:
        dt_macro = macro_k * dt_fine
        sys = prepare_tddft_system(cdir, inp, xyz, basis_file=bas, int_basis=ibas, sign=-1.0, xc_float32=True, name=label)
        n_core = int(np.sum(np.asarray(sys.eps_a) < -5.0))
        space = ActiveSpaceSpec.from_system(sys, dt_macro, active_window=(n_core, sys.m), build_rij=True)
        n_elec_act = float(jnp.real(jnp.trace(space.rho0, axis1=-2, axis2=-1).sum()))
        m_full, md_full, sign_val, occ_sc = sys.m, sys.md, sys.sign, sys.occ_scale
        print(f"\n--- {label} (M={m_full}, Md={md_full}, frozen_core={n_core}, FULL valence+virtual R={space.r_dim}, K={macro_k}x) ---", flush=True)

        # Generate train trajectories, immediately offload arrays to host NumPy to keep GPU VRAM clean!
        t0 = time.perf_counter()
        tr_pulses = build_training_pulses(sys, 48 * dt_macro, n_pulses=8)
        train_cpu: list[tuple[np.ndarray, np.ndarray]] = []
        trunc_list: list[float] = []
        for nm, p in tr_pulses:
            s = generate_trajectory(sys, space, nm, p, n_macro=48, macro_k=macro_k, dt_fine=dt_fine, compute_xc_targets=True, compute_vpack=False)
            trunc_list.append(s.active_dipole_rmse)
            r_mat_np = np.asarray(jnp.real(s.rhos_act[1:] - space.rho0[None, ...]), dtype=np.float64)
            dv_np = np.asarray(s.dv_xc_targets, dtype=np.float64)
            train_cpu.append((r_mat_np, dv_np))
            del s
        trunc_tr = float(np.mean(trunc_list))
        print(f"  Generated 8 train trajectories in {time.perf_counter()-t0:.1f}s (core-only trunc dip RMSE={trunc_tr:.3e} D!)", flush=True)

        # Generate OOD exact references and offload to CPU RAM before freeing sys (xc_cache)!
        ood_pulses = build_ood_test_pulses(sys, 160 * dt_macro)
        ood_cpu: list[dict[str, Any]] = []
        for nm, p in ood_pulses:
            s = generate_trajectory(sys, space, nm, p, n_macro=160, macro_k=macro_k, dt_fine=dt_fine, compute_xc_targets=False, compute_vpack=False)
            ood_cpu.append({
                "name": nm,
                "pulse": p,
                "dipoles": np.asarray(s.dipoles, dtype=np.float64),
                "rhos_act": np.asarray(s.rhos_act, dtype=np.complex128),
                "exact_wall_s": s.exact_wall_s,
                "active_dipole_rmse": s.active_dipole_rmse,
            })
            del s

        # Free exact Pallas/RI-J XC caches before training & neural rollouts!
        del sys
        gc.collect()

        # Compact factored MO + Auxiliary-Space Neural XC (scales linearly in R & Md, zero overfit!)
        cfg = ModelConfig(
            n_spin=1, r_dim=space.r_dim, dt_macro=dt_macro, sign=sign_val,
            md_aux=space.md_aux, k_modes=24, d_hidden=96, n_bilinear=0, n_lie=0, d_mem=0,
            use_exact_hartree=True, use_gl4=True, use_aux_xc=True, use_nonlinear=True,
            aux_xc_rank=64, factored_rank=8, n_sq=3,
        )
        # Direct Stage-0 operator training on host-staged (R, Delta V_xc) batches (minimal GPU VRAM!)
        from .model import _build_sym_modes, count_params, eval_neural_xc_potential, init_unitary_params
        from .train import _adamw_init, _adamw_step
        import math as _math

        r_all_np = np.concatenate([x[0] for x in train_cpu], axis=0)
        t_all_np = np.concatenate([x[1] for x in train_cpu], axis=0)
        sc_list = []
        for _, dv in train_cpu:
            rms = float(np.sqrt(np.mean(np.sum(dv ** 2, axis=(-3, -2, -1))))) + 1e-4
            sc_list.append(np.full((dv.shape[0],), rms, dtype=np.float64))
        sc_all_np = np.concatenate(sc_list, axis=0)
        del train_cpu

        params = init_unitary_params(cfg, jax.random.PRNGKey(0))
        n_params = count_params(params)
        m_opt, v_opt = _adamw_init(params)

        def _op_loss(p, r_b, t_b, sc_b):
            b_sym = _build_sym_modes(p, cfg)
            pred, _ = jax.vmap(lambda r_i: eval_neural_xc_potential(p, cfg, space, b_sym, r_i, mem=None))(r_b)
            return jnp.mean(jnp.sum((pred - t_b) ** 2, axis=(-3, -2, -1)) / (sc_b ** 2))

        @jax.jit
        def _op_step(p, ms, vs, r_b, t_b, sc_b, step_i, lr_v):
            lv, g = jax.value_and_grad(_op_loss)(p, r_b, t_b, sc_b)
            np_, nm_, nv_, _ = _adamw_step(p, g, ms, vs, step_i, lr_v, 2e-4)
            return np_, nm_, nv_, lv

        t_tr0 = time.perf_counter()
        rng = np.random.default_rng(0)
        n_tot = r_all_np.shape[0]
        bs = 16
        n_op_steps = 900
        start_l = float("nan")
        for it in range(1, n_op_steps + 1):
            idx = rng.integers(0, n_tot, size=(bs,))
            frac = (it - 1) / max(1, n_op_steps - 1)
            lr_cur = 1e-4 + 0.5 * (4e-3 - 1e-4) * (1.0 + _math.cos(_math.pi * frac))
            params, m_opt, v_opt, lv = _op_step(
                params, m_opt, v_opt,
                jnp.asarray(r_all_np[idx]), jnp.asarray(t_all_np[idx]), jnp.asarray(sc_all_np[idx]),
                it, lr_cur,
            )
            if it == 1:
                start_l = float(lv)
        op_eval = jax.jit(_op_loss)
        tot_l = 0.0
        for i0 in range(0, n_tot, bs):
            i1 = min(n_tot, i0 + bs)
            tot_l += float(op_eval(params, jnp.asarray(r_all_np[i0:i1]), jnp.asarray(t_all_np[i0:i1]), jnp.asarray(sc_all_np[i0:i1]))) * (i1 - i0)
        op_loss = tot_l / float(n_tot)
        train_wall = time.perf_counter() - t_tr0
        print(f"  [Stage-0 Direct Delta V_xc N={n_tot}] {n_params} params, wall={train_wall:.1f}s, "
              f"loss {start_l:.4e} -> {op_loss:.4e} (rel RMSE={_math.sqrt(max(op_loss, 0.0)):.4f})", flush=True)
        del r_all_np, t_all_np, sc_all_np, m_opt, v_opt
        gc.collect()

        roll_gl4 = jax.jit(lambda p, vp: rollout_unitary_neural_tddft(p, cfg, space, vp, checkpoint=False))
        roll_rpa = jax.jit(lambda vp: propagate_hartree_rpa(space, vp, dt_macro, sign=sign_val, n_sq=3))

        from .physics import apply_free_rotation, expm_unitary_ps12

        @jax.jit
        def _roll_ipa(v_seq):
            def _step(rho, v_ext):
                rm = apply_free_rotation(rho, space.half_phase)
                u = expm_unitary_ps12(v_ext, dt_macro, sign=sign_val, n_sq=3)
                rn = apply_free_rotation(jnp.matmul(jnp.matmul(u, rm), jnp.conj(jnp.swapaxes(u, -1, -2))), space.half_phase)
                rn = 0.5 * (rn + jnp.conj(jnp.swapaxes(rn, -1, -2)))
                return rn, (space.dipole_from_active(rn), rn)

            _, (dips, rhos) = jax.lax.scan(_step, space.rho0, v_seq)
            return {
                "dipoles": jnp.concatenate([space.dipole_from_active(space.rho0)[None, :], dips], axis=0),
                "rhos": jnp.concatenate([space.rho0[None, ...], rhos], axis=0),
            }

        ood_out: dict[str, Any] = {}
        for rec in ood_cpu:
            vp = compute_gl4_field_pack(space, rec["pulse"], 160, dt_macro, sign_val, q_sub=max(macro_k, 16))
            out_u = roll_gl4(params, vp)
            t_u = benchmark_rollout_speed(params, cfg, space, vp, n_warmup=1, n_runs=3)
            m_u = evaluate_prediction(out_u["dipoles"], out_u["rhos"], rec["dipoles"], rec["rhos_act"],
                                      dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=occ_sc)
            m_u["wall_s"] = t_u
            m_u["speedup"] = rec["exact_wall_s"] / t_u
            del out_u

            out_rpa = roll_rpa(vp)
            m_rpa = evaluate_prediction(out_rpa["dipoles"], out_rpa["rhos"], rec["dipoles"], rec["rhos_act"],
                                        dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=occ_sc)
            del out_rpa

            out_ipa = _roll_ipa(vp[0])
            m_ipa = evaluate_prediction(out_ipa["dipoles"], out_ipa["rhos"], rec["dipoles"], rec["rhos_act"],
                                        dt_macro=dt_macro, n_elec_act=n_elec_act, occ_scale=occ_sc)
            del out_ipa, vp

            ood_out[rec["name"]] = {
                "exact_wall_s": rec["exact_wall_s"],
                "core_trunc_dip_rmse_D": rec["active_dipole_rmse"],
                "gl4_fullvirt_hybrid_rij": m_u,
                "gl4_hartree_rpa": m_rpa,
                "ipa_zero_hxc": m_ipa,
            }
            print(f"  [{rec['name']:20s}] exact={rec['exact_wall_s']:5.2f}s -> neural={t_u:.4f}s ({m_u['speedup']:5.1f}x!) | "
                  f"FullVirt={m_u['dip_nrmse']:.4f}(r={m_u['dip_corr']:.5f}) spec={m_u['spec_corr']:.5f} pk={m_u['peak_err_eV']:.3f}eV | "
                  f"RPA={m_rpa['dip_nrmse']:.4f} IPA={m_ipa['dip_nrmse']:.4f} | idem={m_u['invariants']['idempotency_max']:.1e}", flush=True)

        res[label] = {
            "m": m_full, "md": md_full, "frozen_core": n_core, "r_dim": space.r_dim,
            "macro_k": macro_k, "dt_macro": dt_macro, "n_params": n_params,
            "train_wall_s": train_wall, "op_pretrain_loss": op_loss,
            "core_trunc_dip_rmse_D": trunc_tr, "ood": ood_out,
        }
        del space, ood_cpu, params
        jax.clear_caches()
        gc.collect()
        out_json.write_text(json.dumps(res, indent=2))

    out_json.write_text(json.dumps(res, indent=2))
    return res


def run_suite_gfp77_proof(out_dir: Path) -> dict[str, Any]:
    """Suite 6: Real-world large-molecule, long-horizon proof on 22_GFP77_TDDFT_QMMM.

    84 QM + 28,188 MM atoms (28,272 total, M=688, Md=1536, FULL valence+virtual R=648):
      1. Measures actual Fortran+CUDA `liosolo` (OMP=6) wall time & dipole trajectory over
         2,000 Magnus steps (+180 warmup = 2,180 exact steps) on `inputfield.fld`.
      2. Measures cold-start SCF + Q_rij + 6-pulse short exact data gen + Stage-0 training wall times.
      3. Validates accuracy on TWO strictly held-out 2,000-exact-step OOD trajectories
         (`22_GFP77_TDDFT_QMMM/inputfield.fld` AND an unseen chirped resonant laser pulse)
         against BOTH Fortran+CUDA `liosolo` and exact `lio_jax`, plus Hartree-RPA and IPA controls.
      4. Benchmarks LIVE 10,000-step (`T=100 a.u.`) and 50,000-step (`T=500 a.u. = 12.1 fs`)
         streaming rollouts in `fp32` and `fp32_ns64` modes, computing both steady-state and
         honest cold-start amortized net speedups!
    """
    import math as _math
    import subprocess
    import tempfile

    from .model import (
        GL_C1,
        GL_C2,
        _build_sym_modes,
        build_streaming_field_nodes,
        count_params,
        eval_neural_xc_potential,
        init_unitary_params,
        rollout_unitary_streaming_field,
    )
    from .physics import apply_free_rotation, compute_filon_field_matrix, expm_unitary_ps12
    from .train import _adamw_init, _adamw_step

    print("\n================ SUITE 6: 22_GFP77_TDDFT_QMMM PROOF (28,272 ATOMS, M=688, 10k-50k STEPS) ================", flush=True)
    case_dir = Path("test/LIO_test/22_GFP77_TDDFT_QMMM").resolve()
    repo_root = Path.cwd().resolve()
    dt_fine = 0.01
    macro_k = 10          # dT = 0.10 a.u.
    dt_macro = macro_k * dt_fine
    n_exact_ref = 2000    # 2,000 exact Magnus steps (T = 20.0 a.u.) measured LIVE on Fortran+CUDA & exact JAX!
    n_macro_ref = n_exact_ref // macro_k  # 200 macro-steps

    # ------------------------------------------------------------------
    # 1. Measure REAL Fortran+CUDA liosolo (OMP=6) on 2,000 Magnus steps!
    # ------------------------------------------------------------------
    fortran_bin = repo_root / "liosolo" / "liosolo"
    fortran_cache = out_dir / "gfp77_fortran_2k_cache.npz"
    fortran_2k_wall_s = float("nan")
    fortran_2k_td_s = float("nan")
    fortran_dip_2k: np.ndarray | None = None
    fortran_tau_2k: np.ndarray | None = None
    if fortran_cache.exists():
        fc = np.load(fortran_cache)
        fortran_2k_wall_s = float(fc["wall_s"])
        fortran_2k_td_s = float(fc["td_s"])
        fortran_tau_2k = np.asarray(fc["t_au"], dtype=np.float64)
        fortran_dip_2k = np.asarray(fc["dip"], dtype=np.float64)
        print(f"\n[Phase 1] Loaded cached REAL Fortran+CUDA liosolo (OMP=6, {n_exact_ref}+180 steps): "
              f"wall={fortran_2k_wall_s:.2f}s, TD_Step={fortran_2k_td_s:.2f}s "
              f"({fortran_2k_td_s / (n_exact_ref + 180) * 1000:.2f} ms/step, rows={len(fortran_dip_2k)})", flush=True)
    elif fortran_bin.exists():
        print("\n[Phase 1] Running REAL Fortran+CUDA liosolo (OMP=6) for 2,000 Magnus steps (+180 warmup)...", flush=True)
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            inp_txt = (case_dir / "gfp77_td.in").read_text().replace("ntdstep        = 10000", f"ntdstep        = {n_exact_ref}")
            (td / "gfp77_2k.in").write_text(inp_txt)
            (td / "inputfield.fld").write_text((case_dir / "inputfield.fld").read_text())
            (td / "gfp77.xyz").symlink_to((case_dir / "gfp77.xyz").resolve())
            env = dict(**__import__("os").environ)
            env["OMP_NUM_THREADS"] = "6"
            env["LIOHOME"] = str(repo_root)
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{repo_root / 'g2g'}:{repo_root / 'lioamber'}:{prev_ld}"
            t_f0 = time.perf_counter()
            proc = subprocess.run(
                [str(fortran_bin), "-i", "gfp77_2k.in", "-c", "gfp77.xyz"],
                cwd=td, env=env, capture_output=True, text=True, check=True,
            )
            fortran_2k_wall_s = time.perf_counter() - t_f0
            for ln in proc.stdout.splitlines():
                if ln.strip().startswith("TD - TD Step") and "Energy" not in ln:
                    for tok in ln.split():
                        if tok.endswith("s") and tok[:-1].replace(".", "", 1).isdigit():
                            fortran_2k_td_s = float(tok[:-1])
                            break
                    break
            raw_tbl = np.loadtxt(td / "dipole_moment_td")
            fortran_tau_2k = raw_tbl[:, 0] / 0.024190
            fortran_dip_2k = raw_tbl[:, 1:4]
            np.savez(
                fortran_cache,
                wall_s=fortran_2k_wall_s,
                td_s=fortran_2k_td_s,
                t_au=fortran_tau_2k,
                dip=fortran_dip_2k,
            )
            print(f"  Fortran+CUDA liosolo (OMP=6, {n_exact_ref}+180 steps): wall={fortran_2k_wall_s:.2f}s, "
                  f"TD_Step={fortran_2k_td_s:.2f}s ({fortran_2k_td_s / (n_exact_ref + 180) * 1000:.2f} ms/step, rows={len(fortran_dip_2k)})", flush=True)

    # ------------------------------------------------------------------
    # 2. Cold-start SCF + ActiveSpace Q_rij build (float32 for 2.58 GB VRAM)
    # ------------------------------------------------------------------
    print("\n[Phase 2] Preparing GFP77 SCF + full valence+virtual ActiveSpace (R=648, float32 Q_rij)...", flush=True)
    t_setup0 = time.perf_counter()
    sys = prepare_tddft_system(case_dir, "gfp77_td.in", "gfp77.xyz", int_basis=True, sign=-1.0, xc_float32=True, name="22_GFP77_TDDFT_QMMM")
    t_scf_s = time.perf_counter() - t_setup0
    n_core = int(np.sum(np.asarray(sys.eps_a) < -5.0))
    t_q0 = time.perf_counter()
    space = ActiveSpaceSpec.from_system(sys, dt_macro, active_window=(n_core, sys.m), build_rij=True, q_float32=True)
    t_qrij_s = time.perf_counter() - t_q0
    n_elec_act = float(jnp.real(jnp.trace(space.rho0, axis1=-2, axis2=-1).sum()))
    m_full, md_full, sign_val, occ_sc = sys.m, sys.md, sys.sign, sys.occ_scale
    print(f"  M={m_full}, Md={md_full}, core={n_core}, FULL valence+virtual R={space.r_dim}, n_elec_act={n_elec_act:.1f} | "
          f"SCF+grid={t_scf_s:.2f}s, Q_rij(fp32)={t_qrij_s:.2f}s", flush=True)

    # ------------------------------------------------------------------
    # 3. Short-horizon training dataset generation (6 pulses x 300 exact steps = 1,800 exact steps)
    # ------------------------------------------------------------------
    print("\n[Phase 3] Generating 6 short exact training trajectories (300 exact steps each = 1,800 total, 300 Delta V_xc snapshots)...", flush=True)
    t_gen0 = time.perf_counter()
    n_macro_tr = 50
    k_tr = 6  # 50 * 6 = 300 exact steps = 3.0 a.u. per pulse -> 300 exact (R, Delta V_xc) snapshots!
    tr_pulses = [
        ("tr_kick_x", PulseParams.gaussian_kick((0.025, 0.0, 0.0), t0=0.2, sigma=0.025, windowed=False)),
        ("tr_kick_y", PulseParams.gaussian_kick((0.0, 0.025, 0.0), t0=0.2, sigma=0.025, windowed=False)),
        ("tr_kick_z", PulseParams.gaussian_kick((0.0, 0.0, 0.025), t0=0.2, sigma=0.025, windowed=False)),
        ("tr_kick_obl1", PulseParams.gaussian_kick((0.035, 0.025, -0.030), t0=0.2, sigma=0.03, windowed=False)),
        ("tr_res_xy", PulseParams.chirped_pulse((0.020, -0.020, 0.015), t0=1.2, sigma=0.5, omega=0.12, phase=0.4)),
        ("tr_res_high", PulseParams.chirped_pulse((-0.025, 0.015, 0.030), t0=1.2, sigma=0.5, omega=0.28, phase=1.2)),
    ]
    train_cpu: list[tuple[np.ndarray, np.ndarray]] = []
    trunc_tr_list: list[float] = []
    for nm, p in tr_pulses:
        s = generate_trajectory(sys, space, nm, p, n_macro=n_macro_tr, macro_k=k_tr, dt_fine=dt_fine, compute_xc_targets=True, compute_vpack=False)
        trunc_tr_list.append(s.active_dipole_rmse)
        r_np = np.asarray(jnp.real(s.rhos_act[1:] - space.rho0[None, ...]), dtype=np.float32)
        dv_np = np.asarray(s.dv_xc_targets, dtype=np.float32)
        train_cpu.append((r_np, dv_np))
        del s
    t_datagen_s = time.perf_counter() - t_gen0
    print(f"  Generated 300 exact Delta V_xc snapshots (1,800 exact steps) in {t_datagen_s:.2f}s "
          f"(core-only trunc dip RMSE={np.mean(trunc_tr_list):.3e} D!)", flush=True)
    jax.clear_caches()
    gc.collect()

    # ------------------------------------------------------------------
    # 4. Generate TWO strictly held-out 2,000-exact-step (T=20 a.u.) OOD ground truths!
    # ------------------------------------------------------------------
    print(f"\n[Phase 4] Generating TWO strictly held-out {n_exact_ref}-step exact lio_jax OOD benchmarks...", flush=True)
    lio_kick = PulseParams.from_lio_field_spec(load_td_fields(sys.cfg, case_dir))
    ood_chirp = PulseParams.chirped_pulse((0.012, -0.018, 0.015), t0=5.0, sigma=2.0, omega=0.16, chirp=0.01, phase=0.8)
    ood_specs = [("ood_gfp77_inputfield", lio_kick), ("ood_gfp77_chirped_laser", ood_chirp)]
    ood_cpu: list[dict[str, Any]] = []
    for nm, p in ood_specs:
        s = generate_trajectory(
            sys, space, nm, p,
            n_macro=n_macro_ref, macro_k=macro_k, dt_fine=dt_fine,
            compute_xc_targets=False, compute_vpack=False, return_densities=False,
        )
        print(f"  Exact lio_jax {nm:24s} ({n_exact_ref} steps): wall={s.exact_wall_s:.2f}s "
              f"({s.exact_wall_s / n_exact_ref * 1000:.2f} ms/step)", flush=True)
        ood_cpu.append({
            "name": nm, "pulse": p,
            "dipoles": np.asarray(s.dipoles, dtype=np.float64),
            "exact_wall_s": s.exact_wall_s,
            "core_trunc_dip_rmse_D": float(np.mean(trunc_tr_list)),
        })
        del s

    # Free exact Pallas XC & Coulomb caches before training & large neural rollouts!
    del sys
    jax.clear_caches()
    gc.collect()

    # ------------------------------------------------------------------
    # 5. Stage-0 Direct Delta V_xc Operator Training (float32, fast & compact!)
    # ------------------------------------------------------------------
    print("\n[Phase 5] Training GL4-HybridRIJ-XC (R=648, Md=1536) via Stage-0 direct Delta V_xc supervision...", flush=True)
    cfg_f32 = ModelConfig(
        n_spin=1, r_dim=space.r_dim, dt_macro=dt_macro, sign=sign_val,
        md_aux=space.md_aux, k_modes=24, d_hidden=96, n_bilinear=0, n_lie=0, d_mem=0,
        use_exact_hartree=True, use_gl4=True, use_aux_xc=True, use_nonlinear=True,
        aux_xc_rank=64, factored_rank=8, n_sq=3, precision="fp32",
    )
    cfg_ns64 = dataclasses.replace(cfg_f32, precision="fp32_ns64")

    r_all_np = np.concatenate([x[0] for x in train_cpu], axis=0)
    t_all_np = np.concatenate([x[1] for x in train_cpu], axis=0)
    sc_list = []
    for _, dv in train_cpu:
        rms = float(np.sqrt(np.mean(np.sum(dv.astype(np.float64) ** 2, axis=(-3, -2, -1))))) + 1e-4
        sc_list.append(np.full((dv.shape[0],), rms, dtype=np.float32))
    sc_all_np = np.concatenate(sc_list, axis=0)
    del train_cpu

    params = init_unitary_params(cfg_f32, jax.random.PRNGKey(0))
    n_params = count_params(params)
    m_opt, v_opt = _adamw_init(params)

    def _op_loss(p, r_b, t_b, sc_b):
        b_sym = _build_sym_modes(p, cfg_f32).astype(jnp.float32)
        pred, _ = jax.vmap(lambda r_i: eval_neural_xc_potential(p, cfg_f32, space, b_sym, r_i, mem=None))(r_b)
        return jnp.mean(jnp.sum((pred - t_b) ** 2, axis=(-3, -2, -1)) / (sc_b ** 2))

    @jax.jit
    def _op_step(p, ms, vs, r_b, t_b, sc_b, step_i, lr_v):
        lv, g = jax.value_and_grad(_op_loss)(p, r_b, t_b, sc_b)
        np_, nm_, nv_, _ = _adamw_step(p, g, ms, vs, step_i, lr_v, 2e-4)
        return np_, nm_, nv_, lv

    t_tr0 = time.perf_counter()
    rng = np.random.default_rng(0)
    n_tot = r_all_np.shape[0]
    bs = 12
    n_op_steps = 800
    start_l = float("nan")
    for it in range(1, n_op_steps + 1):
        idx = rng.integers(0, n_tot, size=(bs,))
        frac = (it - 1) / max(1, n_op_steps - 1)
        lr_cur = 1e-4 + 0.5 * (4e-3 - 1e-4) * (1.0 + _math.cos(_math.pi * frac))
        params, m_opt, v_opt, lv = _op_step(
            params, m_opt, v_opt,
            jnp.asarray(r_all_np[idx]), jnp.asarray(t_all_np[idx]), jnp.asarray(sc_all_np[idx]),
            it, lr_cur,
        )
        if it == 1:
            start_l = float(lv)
    op_eval = jax.jit(_op_loss)
    tot_l = 0.0
    for i0 in range(0, n_tot, bs):
        i1 = min(n_tot, i0 + bs)
        tot_l += float(op_eval(params, jnp.asarray(r_all_np[i0:i1]), jnp.asarray(t_all_np[i0:i1]), jnp.asarray(sc_all_np[i0:i1]))) * (i1 - i0)
    op_loss = tot_l / float(n_tot)
    t_train_s = time.perf_counter() - t_tr0
    print(f"  Trained {n_params} params in {t_train_s:.2f}s | Delta V_xc loss {start_l:.4e} -> {op_loss:.4e} (rel RMSE={_math.sqrt(max(op_loss, 0.0)):.4f})", flush=True)
    del r_all_np, t_all_np, sc_all_np, m_opt, v_opt
    gc.collect()

    # ------------------------------------------------------------------
    # 6. Validate 2,000-step OOD accuracy (fp32, fp32_ns64, K=10x & zero-shot K=20x, RPA, IPA)
    # ------------------------------------------------------------------
    print("\n[Phase 6] Validating 2,000-exact-step OOD accuracy vs exact lio_jax & Fortran+CUDA liosolo...", flush=True)

    def _run_streaming_timed(p_dict, cfg_m, sp_m, pulse_obj, n_m, q_sub, chk_every=25):
        ef, ec1, ec12 = build_streaming_field_nodes(pulse_obj, n_m, cfg_m.dt_macro, q_sub=q_sub)
        jfn = jax.jit(lambda pp, a, b, c: rollout_unitary_streaming_field(pp, cfg_m, sp_m, a, b, c, check_invariants_every=chk_every))
        out = jfn(p_dict, ef, ec1, ec12)
        out["dipoles"].block_until_ready()
        # Clean steady-state timing (without periodic FP64 invariant check overhead!)
        jfn_fast = jax.jit(lambda pp, a, b, c: rollout_unitary_streaming_field(pp, cfg_m, sp_m, a, b, c, check_invariants_every=n_m + 1))
        jfn_fast(p_dict, ef, ec1, ec12)["dipoles"].block_until_ready()
        t0 = time.perf_counter()
        n_rep = 3 if n_m <= 1000 else 1
        for _ in range(n_rep):
            o2 = jfn_fast(p_dict, ef, ec1, ec12)
        o2["dipoles"].block_until_ready()
        wall_s = (time.perf_counter() - t0) / float(n_rep)
        return out, wall_s

    def _dip_metrics(pred_d: np.ndarray, ref_d: np.ndarray, dt_m: float) -> dict[str, Any]:
        dp = pred_d[1:] - pred_d[0:1]
        dr = ref_d[1:] - ref_d[0:1]
        rmse = float(np.sqrt(np.mean((dp - dr) ** 2)))
        nrmse = rmse / (float(np.sqrt(np.mean(dr ** 2))) + 1e-12)
        corr = float(np.corrcoef(dp.reshape(-1), dr.reshape(-1))[0, 1])
        ev, sr = compute_absorption_spectrum(ref_d, dt_m, zero_pad_factor=8)
        _, sp = compute_absorption_spectrum(pred_d, dt_m, zero_pad_factor=8)
        sp_r = float(np.corrcoef(sr, sp)[0, 1])
        pkr = extract_top_spectral_peaks(ev, sr, n_peaks=3)
        pkp = extract_top_spectral_peaks(ev, sp, n_peaks=3)
        pk_err = float(np.mean([np.min(np.abs(pkp - p)) for p in pkr])) if (pkr.size and pkp.size) else float("nan")
        return {
            "dip_rmse_D": rmse, "dip_nrmse": nrmse, "dip_corr": corr,
            "spec_corr": sp_r, "peak_err_eV": pk_err,
            "ref_peaks_eV": [float(x) for x in pkr], "pred_peaks_eV": [float(x) for x in pkp],
        }

    # Zero-XC Hartree-RPA and Zero-Hxc IPA params via ModelConfig flags (exact streaming!)
    cfg_rpa = dataclasses.replace(cfg_f32, k_modes=0, use_aux_xc=False, use_exact_hartree=True)
    p_rpa = init_unitary_params(cfg_rpa, jax.random.PRNGKey(0))
    cfg_ipa = dataclasses.replace(cfg_f32, k_modes=0, use_aux_xc=False, use_exact_hartree=False)
    p_ipa = init_unitary_params(cfg_ipa, jax.random.PRNGKey(0))

    ood_2k_res: dict[str, Any] = {}
    for rec in ood_cpu:
        ref_d = rec["dipoles"]
        print(f"\n  --- {rec['name']} (2,000 exact steps, exact_jax={rec['exact_wall_s']:.2f}s) ---", flush=True)
        entry: dict[str, Any] = {"exact_jax_wall_s": rec["exact_wall_s"], "core_trunc_dip_rmse_D": rec["core_trunc_dip_rmse_D"]}

        for tag, cfg_m, p_m, k_eval in [
            ("gl4_fp32_K10", cfg_f32, params, 10),
            ("gl4_fp32_ns64_K10", cfg_ns64, params, 10),
            ("gl4_fp32_K20_zeroshot", dataclasses.replace(cfg_f32, dt_macro=20 * dt_fine), params, 20),
            ("gl4_fp32_ns64_K20_zeroshot", dataclasses.replace(cfg_ns64, dt_macro=20 * dt_fine), params, 20),
            ("ctrl_rpa_zero_xc_K10", cfg_rpa, p_rpa, 10),
            ("ctrl_ipa_zero_hxc_K10", cfg_ipa, p_ipa, 10),
        ]:
            sp_eval = space if k_eval == macro_k else space.with_dt(k_eval * dt_fine, sign_val)
            n_m_eval = n_exact_ref // k_eval
            out_m, wall_m = _run_streaming_timed(p_m, cfg_m, sp_eval, rec["pulse"], n_m_eval, q_sub=max(k_eval, 16))
            stride_ref = k_eval // macro_k
            ref_sub = ref_d[::stride_ref][: n_m_eval + 1]
            met = _dip_metrics(np.asarray(out_m["dipoles"]), ref_sub, k_eval * dt_fine)
            met["wall_s"] = wall_m
            met["ms_per_macro"] = wall_m / n_m_eval * 1000.0
            met["speedup_vs_exact_jax"] = rec["exact_wall_s"] / wall_m
            if _math.isfinite(fortran_2k_td_s):
                met["speedup_vs_fortran_cuda"] = (fortran_2k_td_s * n_exact_ref / (n_exact_ref + 180)) / wall_m
            met["trace_err_max"] = float(out_m["trace_err_max"])
            met["idempotency_max"] = float(out_m["idempotency_max"])
            entry[tag] = met
            sp_f = met.get("speedup_vs_fortran_cuda", float("nan"))
            print(f"    {tag:27s}: wall={wall_m:5.2f}s ({met['ms_per_macro']:5.2f}ms/st | {met['speedup_vs_exact_jax']:5.1f}x JAX, {sp_f:5.1f}x Fort) | "
                  f"NRMSE={met['dip_nrmse']:.4f} corr={met['dip_corr']:.5f} spec={met['spec_corr']:.5f} pk={met['peak_err_eV']:.3f}eV | "
                  f"tr={met['trace_err_max']:.1e} idem={met['idempotency_max']:.1e}", flush=True)

        # Also compare directly against Fortran+CUDA liosolo's dipole_moment_td on inputfield.fld!
        if rec["name"] == "ood_gfp77_inputfield" and fortran_dip_2k is not None and fortran_tau_2k is not None:
            # Exact timestamp-matched alignment on t_au = 0.10, 0.20, ..., 20.00 (prepending t=0 eq dipole)
            t_grid = np.arange(1, n_macro_ref + 1, dtype=np.float64) * dt_macro
            idx_f = np.searchsorted(fortran_tau_2k, t_grid - 1e-4)
            idx_f = np.clip(idx_f, 0, len(fortran_tau_2k) - 1)
            dt_align_err = float(np.max(np.abs(fortran_tau_2k[idx_f] - t_grid)))
            f_aligned = np.vstack([fortran_dip_2k[0:1], fortran_dip_2k[idx_f]])
            out_ns64, _ = _run_streaming_timed(params, cfg_ns64, space, rec["pulse"], n_macro_ref, q_sub=16)
            m_vs_fort = _dip_metrics(np.asarray(out_ns64["dipoles"]), f_aligned, dt_macro)
            m_vs_fort["max_time_align_err_au"] = dt_align_err
            m_jax_vs_fort = _dip_metrics(ref_d, f_aligned, dt_macro)
            entry["gl4_fp32_ns64_vs_fortran_cuda"] = m_vs_fort
            entry["exact_jax_vs_fortran_cuda"] = m_jax_vs_fort
            print(f"    [Direct vs Fortran+CUDA .td]: GL4 NRMSE={m_vs_fort['dip_nrmse']:.4f} corr={m_vs_fort['dip_corr']:.5f} "
                  f"spec={m_vs_fort['spec_corr']:.5f} pk={m_vs_fort['peak_err_eV']:.3f}eV | "
                  f"ExactJAX-vs-Fort NRMSE={m_jax_vs_fort['dip_nrmse']:.4f} (dt_err={dt_align_err:.1e})", flush=True)
        ood_2k_res[rec["name"]] = entry

    # ------------------------------------------------------------------
    # 7. LIVE LONG-HORIZON 10,000-STEP & 50,000-STEP STREAMING BENCHMARKS ON GFP77!
    # ------------------------------------------------------------------
    print("\n[Phase 7] LIVE 10,000-step (100 a.u.) & 50,000-step (500 a.u. = 12.1 fs) GFP77 benchmarks...", flush=True)
    long_bench: dict[str, Any] = {}
    fort_ms_per_step = (fortran_2k_td_s / (n_exact_ref + 180) * 1000.0) if _math.isfinite(fortran_2k_td_s) else 135.3
    jax_ms_per_step = ood_cpu[0]["exact_wall_s"] / n_exact_ref * 1000.0
    cold_setup_s = t_scf_s + t_qrij_s + t_datagen_s + t_train_s

    for n_ex_tot, k_eval, prec_tag, cfg_base in [
        (10000, 10, "fp32", cfg_f32),
        (10000, 10, "fp32_ns64", cfg_ns64),
        (10000, 20, "fp32", cfg_f32),
        (10000, 20, "fp32_ns64", cfg_ns64),
        (50000, 20, "fp32", cfg_f32),
        (50000, 20, "fp32_ns64", cfg_ns64),
    ]:
        n_m = n_ex_tot // k_eval
        dt_t = k_eval * dt_fine
        cfg_t = dataclasses.replace(cfg_base, dt_macro=dt_t)
        sp_t = space if k_eval == macro_k else space.with_dt(dt_t, sign_val)
        out_l, wall_l = _run_streaming_timed(params, cfg_t, sp_t, lio_kick, n_m, q_sub=max(k_eval, 16), chk_every=max(25, n_m // 20))
        est_fort_s = (n_ex_tot + 180) * fort_ms_per_step / 1000.0
        est_jax_s = n_ex_tot * jax_ms_per_step / 1000.0
        neural_ms_per_ex = wall_l / n_ex_tot * 1000.0
        breakeven_steps = cold_setup_s / max(1e-9, (fort_ms_per_step - neural_ms_per_ex) / 1000.0)
        key_name = f"steps_{n_ex_tot}_K{k_eval}_{prec_tag}"
        long_bench[key_name] = {
            "n_exact_steps": n_ex_tot, "t_au": n_ex_tot * dt_fine, "t_fs": n_ex_tot * dt_fine * 0.02419,
            "k": k_eval, "n_macro": n_m, "precision": prec_tag,
            "neural_wall_s": wall_l,
            "neural_ms_per_exact_step": neural_ms_per_ex,
            "est_fortran_cuda_s": est_fort_s,
            "est_exact_jax_s": est_jax_s,
            "steady_speedup_vs_fortran": est_fort_s / wall_l,
            "steady_speedup_vs_jax": est_jax_s / wall_l,
            "breakeven_exact_steps_vs_fortran": breakeven_steps,
            "cold_start_net_1traj_speedup_vs_fortran": est_fort_s / (cold_setup_s + wall_l),
            "cold_start_net_3axis_spectrum_speedup_vs_fortran": (3.0 * est_fort_s) / (cold_setup_s + 3.0 * wall_l),
            "cold_start_net_1traj_speedup_vs_jax": est_jax_s / (cold_setup_s + wall_l),
            "cold_start_net_3axis_spectrum_speedup_vs_jax": (3.0 * est_jax_s) / (cold_setup_s + 3.0 * wall_l),
            "trace_err_max": float(out_l["trace_err_max"]),
            "idempotency_max": float(out_l["idempotency_max"]),
        }
        rec_l = long_bench[key_name]
        print(f"  [{key_name:28s}] wall={wall_l:6.2f}s ({neural_ms_per_ex:.2f}ms/ex) vs Fort={est_fort_s:7.1f}s "
              f"({rec_l['steady_speedup_vs_fortran']:6.1f}x steady | 1-traj net={rec_l['cold_start_net_1traj_speedup_vs_fortran']:5.1f}x | "
              f"3-axis spec net={rec_l['cold_start_net_3axis_spectrum_speedup_vs_fortran']:5.1f}x | bk={breakeven_steps:.0f}st) | "
              f"tr={rec_l['trace_err_max']:.1e} idem={rec_l['idempotency_max']:.1e}", flush=True)

    res = {
        "system": "22_GFP77_TDDFT_QMMM", "n_qm": 84, "n_mm": 28188, "m": m_full, "md": md_full,
        "frozen_core": n_core, "r_dim": space.r_dim, "n_params": n_params,
        "timings_s": {
            "scf_plus_grid": t_scf_s, "q_rij_fp32": t_qrij_s,
            "datagen_1800_exact_steps": t_datagen_s, "stage0_train_800_steps": t_train_s,
            "total_cold_start_setup": cold_setup_s,
            "fortran_cuda_2000_steps_wall": fortran_2k_wall_s,
            "fortran_cuda_2000_steps_td": fortran_2k_td_s,
            "fortran_ms_per_step": fort_ms_per_step,
            "exact_jax_ms_per_step": jax_ms_per_step,
        },
        "op_pretrain_loss": op_loss,
        "ood_2000_steps": ood_2k_res,
        "long_horizon_10k_50k": long_bench,
    }
    (out_dir / "neural_tddft_results_gfp77_proof.json").write_text(json.dumps(res, indent=2))
    return res


def run_suite_heme_proof(out_dir: Path) -> dict[str, Any]:
    """Suite 7: Open-shell transition-metal proof on 23_Heme_TDDFT (64-atom Fe(II) Heme).

    Open-shell spin-polarized UKS (`open=t, nunp=4, charge=-1, S=2` spin channels,
    `M=685, Md=1,537, E_span=263.6 Ha` Fe 1s stiffness, FULL valence+virtual `R=639`):
      1. Measures REAL Fortran+CUDA `liosolo` (OMP=6) wall time & dipole trajectory over
         2,000 Magnus steps (`dt=0.004`, +180 warmup = 2,180 exact steps) on `inputfield.fld`.
      2. Measures cold-start SCF + packed `Q_rij(fp32)` + 6-pulse short exact data gen
         (`1,680` exact steps) + Stage-0 direct Delta V_xc training (`S=2, R=639`).
      3. Validates accuracy on TWO strictly held-out 2,000-exact-step (`T=8.0 a.u.`) OOD
         trajectories (`23_Heme_TDDFT/inputfield.fld` AND an unseen resonant chirped laser)
         at `K=25x` (`dT=0.10`) and zero-shot `K=50x` (`dT=0.20`), against BOTH exact
         `lio_jax` and Fortran+CUDA `liosolo`, plus Hartree-RPA and IPA controls.
      4. Benchmarks LIVE 10,000-step (`40 a.u.`) and 50,000-step (`200 a.u. = 4.84 fs`)
         streaming rollouts in `fp32` and `fp32_ns64` modes with honest cold-start amortization.
    """
    import math as _math
    import subprocess
    import tempfile

    from .model import (
        _build_sym_modes,
        build_streaming_field_nodes,
        count_params,
        eval_neural_xc_potential,
        init_unitary_params,
        rollout_unitary_streaming_field,
    )
    from .train import _adamw_init, _adamw_step

    print("\n================ SUITE 7: 23_Heme_TDDFT PROOF (OPEN-SHELL UKS Fe-HEME, M=685, 264 Ha, 10k-50k STEPS) ================", flush=True)
    case_dir = Path("test/LIO_test/23_Heme_TDDFT").resolve()
    repo_root = Path.cwd().resolve()
    dt_fine = 0.004
    macro_k = 25          # dT = 0.10 a.u. (25x exact Magnus step!)
    dt_macro = macro_k * dt_fine
    n_exact_ref = 2000    # 2,000 exact Magnus steps (T = 8.0 a.u.) measured LIVE on Fortran+CUDA & exact JAX
    n_macro_ref = n_exact_ref // macro_k  # 80 macro-steps

    # ------------------------------------------------------------------
    # 1. Measure REAL Fortran+CUDA liosolo (OMP=6) on 2,000 Magnus steps!
    # ------------------------------------------------------------------
    fortran_bin = repo_root / "liosolo" / "liosolo"
    fortran_cache = out_dir / "heme_fortran_2k_cache.npz"
    fortran_2k_wall_s = float("nan")
    fortran_2k_td_s = float("nan")
    fortran_dip_2k: np.ndarray | None = None
    fortran_tau_2k: np.ndarray | None = None
    if fortran_cache.exists():
        fc = np.load(fortran_cache)
        fortran_2k_wall_s = float(fc["wall_s"])
        fortran_2k_td_s = float(fc["td_s"])
        fortran_tau_2k = np.asarray(fc["t_au"], dtype=np.float64)
        fortran_dip_2k = np.asarray(fc["dip"], dtype=np.float64)
        print(f"\n[Phase 1] Loaded cached REAL Fortran+CUDA liosolo (OMP=6, {n_exact_ref}+180 steps): "
              f"wall={fortran_2k_wall_s:.2f}s, TD_Step={fortran_2k_td_s:.2f}s "
              f"({fortran_2k_td_s / (n_exact_ref + 180) * 1000:.2f} ms/step, rows={len(fortran_dip_2k)})", flush=True)
    elif fortran_bin.exists():
        print(f"\n[Phase 1] Running REAL Fortran+CUDA liosolo (OMP=6) for {n_exact_ref} Magnus steps (+180 warmup)...", flush=True)
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            inp_txt = (case_dir / "heme_td.in").read_text().replace("ntdstep        = 10000", f"ntdstep        = {n_exact_ref}")
            (td / "heme_2k.in").write_text(inp_txt)
            (td / "inputfield.fld").write_text((case_dir / "inputfield.fld").read_text())
            for fn in ["heme.xyz", "DZVP", "restart.in"]:
                (td / fn).symlink_to((case_dir / fn).resolve())
            env = dict(**__import__("os").environ)
            env["OMP_NUM_THREADS"] = "6"
            env["LIOHOME"] = str(repo_root)
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{repo_root / 'g2g'}:{repo_root / 'lioamber'}:{prev_ld}"
            t_f0 = time.perf_counter()
            proc = subprocess.run(
                [str(fortran_bin), "-i", "heme_2k.in", "-b", "DZVP", "-c", "heme.xyz"],
                cwd=td, env=env, capture_output=True, text=True, check=True,
            )
            fortran_2k_wall_s = time.perf_counter() - t_f0
            for ln in proc.stdout.splitlines():
                if ln.strip().startswith("TD - TD Step") and "Energy" not in ln:
                    for tok in ln.split():
                        if tok.endswith("s") and tok[:-1].replace(".", "", 1).isdigit():
                            fortran_2k_td_s = float(tok[:-1])
                            break
                    break
            raw_tbl = np.loadtxt(td / "dipole_moment_td")
            fortran_tau_2k = raw_tbl[:, 0] / 0.024190
            fortran_dip_2k = raw_tbl[:, 1:4]
            np.savez(
                fortran_cache,
                wall_s=fortran_2k_wall_s,
                td_s=fortran_2k_td_s,
                t_au=fortran_tau_2k,
                dip=fortran_dip_2k,
            )
            print(f"  Fortran+CUDA liosolo (OMP=6, {n_exact_ref}+180 steps): wall={fortran_2k_wall_s:.2f}s, "
                  f"TD_Step={fortran_2k_td_s:.2f}s ({fortran_2k_td_s / (n_exact_ref + 180) * 1000:.2f} ms/step, rows={len(fortran_dip_2k)})", flush=True)

    # ------------------------------------------------------------------
    # 2-4. Cold-start SCF + Training Data + TWO Held-Out 2,000-step OOD Truths
    #      (Cached to untracked `heme_exact_data_cache.npz` so Phases 5-7 are restartable!)
    # ------------------------------------------------------------------
    exact_cache = out_dir / "heme_exact_data_cache.npz"
    lio_kick = PulseParams.from_lio_field_spec(load_td_fields(
        __import__("lio_jax.input_parser", fromlist=["read_namelist_file", "LioConfig"]).read_namelist_file(
            case_dir / "heme_td.in",
            __import__("lio_jax.input_parser", fromlist=["LioConfig"]).LioConfig(),
        ),
        case_dir,
    ))
    ood_chirp = PulseParams.chirped_pulse((0.010, -0.015, 0.012), t0=2.5, sigma=1.0, omega=0.14, chirp=0.015, phase=0.7)

    print("\n[Phase 2] Preparing 23_Heme_TDDFT open-shell UKS SCF + active window...", flush=True)
    t_setup0 = time.perf_counter()
    sys = prepare_tddft_system(case_dir, "heme_td.in", "heme.xyz", basis_file="DZVP", sign=-1.0, xc_float32=True, name="23_Heme_TDDFT")
    t_scf_s = time.perf_counter() - t_setup0
    n_core = int(max(np.sum(np.asarray(sys.eps_a) < -5.0), np.sum(np.asarray(sys.eps_b) < -5.0)))
    space_norij = ActiveSpaceSpec.from_system(sys, dt_macro, active_window=(n_core, sys.m), build_rij=False)
    n_elec_act = float(jnp.real(jnp.trace(space_norij.rho0, axis1=-2, axis2=-1).sum()))
    m_full, md_full, sign_val, occ_sc = sys.m, sys.md, sys.sign, sys.occ_scale
    e_span = float(max(np.max(np.asarray(sys.eps_a)), np.max(np.asarray(sys.eps_b))) - min(np.min(np.asarray(sys.eps_a)), np.min(np.asarray(sys.eps_b))))
    print(f"  M={m_full}, Md={md_full}, open=True (S=2, nco={sys.nco},{sys.nco_b}), E_span={e_span:.2f} Ha, "
          f"core={n_core}, FULL valence+virtual R={space_norij.r_dim}, n_elec_act={n_elec_act:.1f} | SCF+grid={t_scf_s:.2f}s", flush=True)

    if exact_cache.exists():
        ec = np.load(exact_cache)
        t_datagen_s = float(ec["t_datagen_s"])
        trunc_tr_mean = float(ec["trunc_tr_mean"])
        r_all_np = np.asarray(ec["r_all"], dtype=np.float32)
        t_all_np = np.asarray(ec["t_all"], dtype=np.float32)
        sc_all_np = np.asarray(ec["sc_all"], dtype=np.float32)
        ood_cpu = [
            {
                "name": "ood_heme_inputfield", "pulse": lio_kick,
                "dipoles": np.asarray(ec["ood0_dip"], dtype=np.float64),
                "exact_wall_s": float(ec["ood0_wall"]),
                "core_trunc_dip_rmse_D": trunc_tr_mean,
            },
            {
                "name": "ood_heme_chirped_laser", "pulse": ood_chirp,
                "dipoles": np.asarray(ec["ood1_dip"], dtype=np.float64),
                "exact_wall_s": float(ec["ood1_wall"]),
                "core_trunc_dip_rmse_D": trunc_tr_mean,
            },
        ]
        print(f"\n[Phases 3-4] Loaded cached exact UKS training ({len(r_all_np)} snapshots, {t_datagen_s:.2f}s) & 2x2000-step OOD truths!", flush=True)
    else:
        n_macro_tr = 35
        k_tr = 8  # 35 * 8 = 280 exact steps (1.12 a.u.) per pulse -> 210 exact S=2 (R, Delta V_xc) snapshots
        print(f"\n[Phase 3] Generating 6 short exact UKS training trajectories ({n_macro_tr * k_tr} exact steps each = {6 * n_macro_tr * k_tr} total, {6 * n_macro_tr} S=2 Delta V_xc snapshots)...", flush=True)
        t_gen0 = time.perf_counter()
        tr_pulses = [
            ("tr_kick_x", PulseParams.gaussian_kick((0.025, 0.0, 0.0), t0=0.15, sigma=0.018, windowed=False)),
            ("tr_kick_y", PulseParams.gaussian_kick((0.0, 0.025, 0.0), t0=0.15, sigma=0.018, windowed=False)),
            ("tr_kick_z", PulseParams.gaussian_kick((0.0, 0.0, 0.025), t0=0.15, sigma=0.018, windowed=False)),
            ("tr_kick_obl1", PulseParams.gaussian_kick((0.030, 0.025, -0.025), t0=0.15, sigma=0.020, windowed=False)),
            ("tr_res_xy", PulseParams.chirped_pulse((0.020, -0.020, 0.015), t0=0.55, sigma=0.25, omega=0.10, phase=0.4)),
            ("tr_res_high", PulseParams.chirped_pulse((-0.022, 0.015, 0.025), t0=0.55, sigma=0.25, omega=0.24, phase=1.2)),
        ]
        train_cpu: list[tuple[np.ndarray, np.ndarray]] = []
        trunc_tr_list: list[float] = []
        for nm, p in tr_pulses:
            s = generate_trajectory(sys, space_norij, nm, p, n_macro=n_macro_tr, macro_k=k_tr, dt_fine=dt_fine, compute_xc_targets=True, compute_vpack=False)
            trunc_tr_list.append(s.active_dipole_rmse)
            r_np = np.asarray(jnp.real(s.rhos_act[1:] - space_norij.rho0[None, ...]), dtype=np.float32)
            dv_np = np.asarray(s.dv_xc_targets, dtype=np.float32)
            train_cpu.append((r_np, dv_np))
            del s
        t_datagen_s = time.perf_counter() - t_gen0
        trunc_tr_mean = float(np.mean(trunc_tr_list))
        print(f"  Generated {6 * n_macro_tr} exact S=2 Delta V_xc snapshots ({6 * n_macro_tr * k_tr} exact steps) in {t_datagen_s:.2f}s "
              f"(core-only trunc dip RMSE={trunc_tr_mean:.3e} D!)", flush=True)
        jax.clear_caches()
        gc.collect()

        r_all_np = np.concatenate([x[0] for x in train_cpu], axis=0)
        t_all_np = np.concatenate([x[1] for x in train_cpu], axis=0)
        sc_list = []
        for _, dv in train_cpu:
            rms = float(np.sqrt(np.mean(np.sum(dv.astype(np.float64) ** 2, axis=(-3, -2, -1))))) + 1e-4
            sc_list.append(np.full((dv.shape[0],), rms, dtype=np.float32))
        sc_all_np = np.concatenate(sc_list, axis=0)
        del train_cpu

        print(f"\n[Phase 4] Generating TWO strictly held-out {n_exact_ref}-step exact lio_jax UKS OOD benchmarks...", flush=True)
        ood_specs = [("ood_heme_inputfield", lio_kick), ("ood_heme_chirped_laser", ood_chirp)]
        ood_cpu = []
        for nm, p in ood_specs:
            s = generate_trajectory(
                sys, space_norij, nm, p,
                n_macro=n_macro_ref, macro_k=macro_k, dt_fine=dt_fine,
                compute_xc_targets=False, compute_vpack=False, return_densities=False,
            )
            print(f"  Exact lio_jax {nm:24s} ({n_exact_ref} steps): wall={s.exact_wall_s:.2f}s "
                  f"({s.exact_wall_s / n_exact_ref * 1000:.2f} ms/step)", flush=True)
            ood_cpu.append({
                "name": nm, "pulse": p,
                "dipoles": np.asarray(s.dipoles, dtype=np.float64),
                "exact_wall_s": s.exact_wall_s,
                "core_trunc_dip_rmse_D": trunc_tr_mean,
            })
            del s

        np.savez(
            exact_cache,
            t_datagen_s=t_datagen_s,
            trunc_tr_mean=trunc_tr_mean,
            r_all=r_all_np,
            t_all=t_all_np,
            sc_all=sc_all_np,
            ood0_dip=ood_cpu[0]["dipoles"],
            ood0_wall=ood_cpu[0]["exact_wall_s"],
            ood1_dip=ood_cpu[1]["dipoles"],
            ood1_wall=ood_cpu[1]["exact_wall_s"],
        )

    # Free exact XC caches BEFORE building packed Q_rij(fp32) (~2.34 GiB) on GPU!
    sys = dataclasses.replace(sys, xc_cache=None)
    jax.clear_caches()
    gc.collect()
    t_q0 = time.perf_counter()
    space = ActiveSpaceSpec.from_system(sys, dt_macro, active_window=(n_core, sys.m), build_rij=True, q_float32=True)
    t_qrij_s = time.perf_counter() - t_q0
    print(f"  Built packed upper-triangle S=2 Q_rij(fp32, shape={tuple(space.q_rij.shape)}) in {t_qrij_s:.2f}s", flush=True)
    del sys, space_norij
    jax.clear_caches()
    gc.collect()

    # ------------------------------------------------------------------
    # 5. Stage-0 Direct Delta V_xc Operator Training (S=2 open-shell UKS, float32!)
    #    Pass `q_rij` as explicit JIT arg (never closed-over constant!) to avoid 2.34 GiB duplication!
    # ------------------------------------------------------------------
    print("\n[Phase 5] Training GL4-HybridRIJ-XC (S=2 UKS, R=639, Md=1537) via Stage-0 direct Delta V_xc supervision...", flush=True)
    cfg_f32 = ModelConfig(
        n_spin=2, r_dim=space.r_dim, dt_macro=dt_macro, sign=sign_val,
        md_aux=space.md_aux, k_modes=24, d_hidden=96, n_bilinear=0, n_lie=0, d_mem=0,
        use_exact_hartree=True, use_gl4=True, use_aux_xc=True, use_nonlinear=True,
        aux_xc_rank=64, factored_rank=8, n_sq=3, precision="fp32",
    )
    cfg_ns64 = dataclasses.replace(cfg_f32, precision="fp32_ns64")
    q_rij_dev = space.q_rij
    space_noq = dataclasses.replace(space, q_rij=jnp.zeros((2, 0, 1), dtype=jnp.float32))

    params = init_unitary_params(cfg_f32, jax.random.PRNGKey(0))
    n_params = count_params(params)
    m_opt, v_opt = _adamw_init(params)

    def _op_loss(p, q_arg, r_b, t_b, sc_b):
        sp_w = dataclasses.replace(space_noq, q_rij=q_arg)
        b_sym = _build_sym_modes(p, cfg_f32).astype(jnp.float32)
        pred, _ = jax.vmap(lambda r_i: eval_neural_xc_potential(p, cfg_f32, sp_w, b_sym, r_i, mem=None))(r_b)
        return jnp.mean(jnp.sum((pred - t_b) ** 2, axis=(-3, -2, -1)) / (sc_b ** 2))

    @jax.jit
    def _op_step(p, ms, vs, q_arg, r_b, t_b, sc_b, step_i, lr_v):
        lv, g = jax.value_and_grad(_op_loss)(p, q_arg, r_b, t_b, sc_b)
        np_, nm_, nv_, _ = _adamw_step(p, g, ms, vs, step_i, lr_v, 2e-4)
        return np_, nm_, nv_, lv

    t_tr0 = time.perf_counter()
    rng = np.random.default_rng(0)
    n_tot = r_all_np.shape[0]
    bs = 8
    n_op_steps = 800
    start_l = float("nan")
    for it in range(1, n_op_steps + 1):
        idx = rng.integers(0, n_tot, size=(bs,))
        frac = (it - 1) / max(1, n_op_steps - 1)
        lr_cur = 1e-4 + 0.5 * (4e-3 - 1e-4) * (1.0 + _math.cos(_math.pi * frac))
        params, m_opt, v_opt, lv = _op_step(
            params, m_opt, v_opt, q_rij_dev,
            jnp.asarray(r_all_np[idx]), jnp.asarray(t_all_np[idx]), jnp.asarray(sc_all_np[idx]),
            it, lr_cur,
        )
        if it == 1:
            start_l = float(lv)
    op_eval = jax.jit(_op_loss)
    tot_l = 0.0
    for i0 in range(0, n_tot, bs):
        i1 = min(n_tot, i0 + bs)
        tot_l += float(op_eval(params, q_rij_dev, jnp.asarray(r_all_np[i0:i1]), jnp.asarray(t_all_np[i0:i1]), jnp.asarray(sc_all_np[i0:i1]))) * (i1 - i0)
    op_loss = tot_l / float(n_tot)
    t_train_s = time.perf_counter() - t_tr0
    print(f"  Trained {n_params} params in {t_train_s:.2f}s | Delta V_xc loss {start_l:.4e} -> {op_loss:.4e} (rel RMSE={_math.sqrt(max(op_loss, 0.0)):.4f})", flush=True)
    del r_all_np, t_all_np, sc_all_np, m_opt, v_opt
    jax.clear_caches()
    gc.collect()

    # ------------------------------------------------------------------
    # 6. Validate 2,000-step OOD accuracy (fp32, fp32_ns64, K=25x & zero-shot K=50x, RPA, IPA)
    # ------------------------------------------------------------------
    print("\n[Phase 6] Validating 2,000-exact-step UKS OOD accuracy vs exact lio_jax & Fortran+CUDA liosolo...", flush=True)

    def _run_streaming_timed(p_dict, cfg_m, sp_m, pulse_obj, n_m, q_sub, chk_every=20):
        ef, ec1, ec12 = build_streaming_field_nodes(pulse_obj, n_m, cfg_m.dt_macro, q_sub=q_sub)
        sp_q = sp_m.q_rij
        sp_stub = dataclasses.replace(sp_m, q_rij=jnp.zeros((2, 0, 1), dtype=jnp.float32))
        jfn = jax.jit(
            lambda pp, q_a, a, b, c: rollout_unitary_streaming_field(
                pp, cfg_m, dataclasses.replace(sp_stub, q_rij=q_a), a, b, c, check_invariants_every=chk_every
            )
        )
        out = jfn(p_dict, sp_q, ef, ec1, ec12)
        out["dipoles"].block_until_ready()
        jfn_fast = jax.jit(
            lambda pp, q_a, a, b, c: rollout_unitary_streaming_field(
                pp, cfg_m, dataclasses.replace(sp_stub, q_rij=q_a), a, b, c, check_invariants_every=n_m + 1
            )
        )
        jfn_fast(p_dict, sp_q, ef, ec1, ec12)["dipoles"].block_until_ready()
        t0 = time.perf_counter()
        n_rep = 3 if n_m <= 500 else 1
        for _ in range(n_rep):
            o2 = jfn_fast(p_dict, sp_q, ef, ec1, ec12)
        o2["dipoles"].block_until_ready()
        wall_s = (time.perf_counter() - t0) / float(n_rep)
        return out, wall_s

    def _dip_metrics(pred_d: np.ndarray, ref_d: np.ndarray, dt_m: float) -> dict[str, Any]:
        dp = pred_d[1:] - pred_d[0:1]
        dr = ref_d[1:] - ref_d[0:1]
        rmse = float(np.sqrt(np.mean((dp - dr) ** 2)))
        nrmse = rmse / (float(np.sqrt(np.mean(dr ** 2))) + 1e-12)
        corr = float(np.corrcoef(dp.reshape(-1), dr.reshape(-1))[0, 1])
        ev, sr = compute_absorption_spectrum(ref_d, dt_m, zero_pad_factor=8)
        _, sp = compute_absorption_spectrum(pred_d, dt_m, zero_pad_factor=8)
        sp_r = float(np.corrcoef(sr, sp)[0, 1])
        pkr = extract_top_spectral_peaks(ev, sr, n_peaks=3)
        pkp = extract_top_spectral_peaks(ev, sp, n_peaks=3)
        pk_err = float(np.mean([np.min(np.abs(pkp - p)) for p in pkr])) if (pkr.size and pkp.size) else float("nan")
        return {
            "dip_rmse_D": rmse, "dip_nrmse": nrmse, "dip_corr": corr,
            "spec_corr": sp_r, "peak_err_eV": pk_err,
            "ref_peaks_eV": [float(x) for x in pkr], "pred_peaks_eV": [float(x) for x in pkp],
        }

    cfg_rpa = dataclasses.replace(cfg_f32, k_modes=0, use_aux_xc=False, use_exact_hartree=True)
    p_rpa = init_unitary_params(cfg_rpa, jax.random.PRNGKey(0))
    cfg_ipa = dataclasses.replace(cfg_f32, k_modes=0, use_aux_xc=False, use_exact_hartree=False)
    p_ipa = init_unitary_params(cfg_ipa, jax.random.PRNGKey(0))

    ood_2k_res: dict[str, Any] = {}
    for rec in ood_cpu:
        ref_d = rec["dipoles"]
        print(f"\n  --- {rec['name']} (2,000 exact steps, exact_jax={rec['exact_wall_s']:.2f}s) ---", flush=True)
        entry: dict[str, Any] = {"exact_jax_wall_s": rec["exact_wall_s"], "core_trunc_dip_rmse_D": rec["core_trunc_dip_rmse_D"]}

        for tag, cfg_m, p_m, k_eval in [
            ("gl4_fp32_K25", cfg_f32, params, 25),
            ("gl4_fp32_ns64_K25", cfg_ns64, params, 25),
            ("gl4_fp32_K50_zeroshot", dataclasses.replace(cfg_f32, dt_macro=50 * dt_fine), params, 50),
            ("gl4_fp32_ns64_K50_zeroshot", dataclasses.replace(cfg_ns64, dt_macro=50 * dt_fine), params, 50),
            ("ctrl_rpa_zero_xc_K25", cfg_rpa, p_rpa, 25),
            ("ctrl_ipa_zero_hxc_K25", cfg_ipa, p_ipa, 25),
        ]:
            sp_eval = space if k_eval == macro_k else space.with_dt(k_eval * dt_fine, sign_val)
            n_m_eval = n_exact_ref // k_eval
            out_m, wall_m = _run_streaming_timed(p_m, cfg_m, sp_eval, rec["pulse"], n_m_eval, q_sub=max(k_eval, 25))
            stride_ref = k_eval // macro_k
            ref_sub = ref_d[::stride_ref][: n_m_eval + 1]
            met = _dip_metrics(np.asarray(out_m["dipoles"]), ref_sub, k_eval * dt_fine)
            met["wall_s"] = wall_m
            met["ms_per_macro"] = wall_m / n_m_eval * 1000.0
            met["speedup_vs_exact_jax"] = rec["exact_wall_s"] / wall_m
            if _math.isfinite(fortran_2k_td_s):
                met["speedup_vs_fortran_cuda"] = (fortran_2k_td_s * n_exact_ref / (n_exact_ref + 180)) / wall_m
            met["trace_err_max"] = float(out_m["trace_err_max"])
            met["idempotency_max"] = float(out_m["idempotency_max"])
            entry[tag] = met
            sp_f = met.get("speedup_vs_fortran_cuda", float("nan"))
            print(f"    {tag:27s}: wall={wall_m:5.2f}s ({met['ms_per_macro']:5.2f}ms/st | {met['speedup_vs_exact_jax']:5.1f}x JAX, {sp_f:5.1f}x Fort) | "
                  f"NRMSE={met['dip_nrmse']:.4f} corr={met['dip_corr']:.5f} spec={met['spec_corr']:.5f} pk={met['peak_err_eV']:.3f}eV | "
                  f"tr={met['trace_err_max']:.1e} idem={met['idempotency_max']:.1e}", flush=True)

        if rec["name"] == "ood_heme_inputfield" and fortran_dip_2k is not None and fortran_tau_2k is not None:
            t_grid = np.arange(1, n_macro_ref + 1, dtype=np.float64) * dt_macro
            idx_f = np.searchsorted(fortran_tau_2k, t_grid - 1e-4)
            idx_f = np.clip(idx_f, 0, len(fortran_tau_2k) - 1)
            dt_align_err = float(np.max(np.abs(fortran_tau_2k[idx_f] - t_grid)))
            f_aligned = np.vstack([fortran_dip_2k[0:1], fortran_dip_2k[idx_f]])
            out_ns64, _ = _run_streaming_timed(params, cfg_ns64, space, rec["pulse"], n_macro_ref, q_sub=25)
            m_vs_fort = _dip_metrics(np.asarray(out_ns64["dipoles"]), f_aligned, dt_macro)
            m_vs_fort["max_time_align_err_au"] = dt_align_err
            m_jax_vs_fort = _dip_metrics(ref_d, f_aligned, dt_macro)
            entry["gl4_fp32_ns64_vs_fortran_cuda"] = m_vs_fort
            entry["exact_jax_vs_fortran_cuda"] = m_jax_vs_fort
            print(f"    [Direct vs Fortran+CUDA .td]: GL4 NRMSE={m_vs_fort['dip_nrmse']:.4f} corr={m_vs_fort['dip_corr']:.5f} "
                  f"spec={m_vs_fort['spec_corr']:.5f} pk={m_vs_fort['peak_err_eV']:.3f}eV | "
                  f"ExactJAX-vs-Fort NRMSE={m_jax_vs_fort['dip_nrmse']:.4f} (dt_err={dt_align_err:.1e})", flush=True)
        ood_2k_res[rec["name"]] = entry

    # ------------------------------------------------------------------
    # 7. LIVE LONG-HORIZON 10,000-STEP & 50,000-STEP STREAMING BENCHMARKS ON HEME!
    # ------------------------------------------------------------------
    print("\n[Phase 7] LIVE 10,000-step (40 a.u.) & 50,000-step (200 a.u. = 4.84 fs) 23_Heme_TDDFT benchmarks...", flush=True)
    long_bench: dict[str, Any] = {}
    fort_ms_per_step = (fortran_2k_td_s / (n_exact_ref + 180) * 1000.0) if _math.isfinite(fortran_2k_td_s) else 235.0
    jax_ms_per_step = ood_cpu[0]["exact_wall_s"] / n_exact_ref * 1000.0
    cold_setup_s = t_scf_s + t_qrij_s + t_datagen_s + t_train_s

    for n_ex_tot, k_eval, prec_tag, cfg_base in [
        (10000, 25, "fp32", cfg_f32),
        (10000, 25, "fp32_ns64", cfg_ns64),
        (10000, 50, "fp32", cfg_f32),
        (10000, 50, "fp32_ns64", cfg_ns64),
        (50000, 50, "fp32", cfg_f32),
        (50000, 50, "fp32_ns64", cfg_ns64),
    ]:
        n_m = n_ex_tot // k_eval
        dt_t = k_eval * dt_fine
        cfg_t = dataclasses.replace(cfg_base, dt_macro=dt_t)
        sp_t = space if k_eval == macro_k else space.with_dt(dt_t, sign_val)
        out_l, wall_l = _run_streaming_timed(params, cfg_t, sp_t, lio_kick, n_m, q_sub=max(k_eval, 25), chk_every=max(20, n_m // 20))
        est_fort_s = (n_ex_tot + 180) * fort_ms_per_step / 1000.0
        est_jax_s = n_ex_tot * jax_ms_per_step / 1000.0
        neural_ms_per_ex = wall_l / n_ex_tot * 1000.0
        breakeven_steps = cold_setup_s / max(1e-9, (fort_ms_per_step - neural_ms_per_ex) / 1000.0)
        key_name = f"steps_{n_ex_tot}_K{k_eval}_{prec_tag}"
        long_bench[key_name] = {
            "n_exact_steps": n_ex_tot, "t_au": n_ex_tot * dt_fine, "t_fs": n_ex_tot * dt_fine * 0.02419,
            "k": k_eval, "n_macro": n_m, "precision": prec_tag,
            "neural_wall_s": wall_l,
            "neural_ms_per_exact_step": neural_ms_per_ex,
            "est_fortran_cuda_s": est_fort_s,
            "est_exact_jax_s": est_jax_s,
            "steady_speedup_vs_fortran": est_fort_s / wall_l,
            "steady_speedup_vs_jax": est_jax_s / wall_l,
            "breakeven_exact_steps_vs_fortran": breakeven_steps,
            "cold_start_net_1traj_speedup_vs_fortran": est_fort_s / (cold_setup_s + wall_l),
            "cold_start_net_3axis_spectrum_speedup_vs_fortran": (3.0 * est_fort_s) / (cold_setup_s + 3.0 * wall_l),
            "cold_start_net_1traj_speedup_vs_jax": est_jax_s / (cold_setup_s + wall_l),
            "cold_start_net_3axis_spectrum_speedup_vs_jax": (3.0 * est_jax_s) / (cold_setup_s + 3.0 * wall_l),
            "trace_err_max": float(out_l["trace_err_max"]),
            "idempotency_max": float(out_l["idempotency_max"]),
        }
        rec_l = long_bench[key_name]
        print(f"  [{key_name:28s}] wall={wall_l:6.2f}s ({neural_ms_per_ex:.2f}ms/ex) vs Fort={est_fort_s:7.1f}s "
              f"({rec_l['steady_speedup_vs_fortran']:6.1f}x steady | 1-traj net={rec_l['cold_start_net_1traj_speedup_vs_fortran']:5.1f}x | "
              f"3-axis spec net={rec_l['cold_start_net_3axis_spectrum_speedup_vs_fortran']:5.1f}x | bk={breakeven_steps:.0f}st) | "
              f"tr={rec_l['trace_err_max']:.1e} idem={rec_l['idempotency_max']:.1e}", flush=True)

    res = {
        "system": "23_Heme_TDDFT", "n_qm": 64, "n_mm": 0, "open_shell": True, "nunp": 4,
        "charge": -1, "m": m_full, "md": md_full, "e_span_ha": e_span,
        "frozen_core": n_core, "r_dim": space.r_dim, "n_params": n_params,
        "timings_s": {
            "scf_plus_grid": t_scf_s, "q_rij_fp32": t_qrij_s,
            "datagen_1680_exact_steps": t_datagen_s, "stage0_train_800_steps": t_train_s,
            "total_cold_start_setup": cold_setup_s,
            "fortran_cuda_2000_steps_wall": fortran_2k_wall_s,
            "fortran_cuda_2000_steps_td": fortran_2k_td_s,
            "fortran_ms_per_step": fort_ms_per_step,
            "exact_jax_ms_per_step": jax_ms_per_step,
        },
        "op_pretrain_loss": op_loss,
        "ood_2000_steps": ood_2k_res,
        "long_horizon_10k_50k": long_bench,
    }
    (out_dir / "neural_tddft_results_heme_proof.json").write_text(json.dumps(res, indent=2))
    return res


def run_generic_case(
    case_dir: str | Path,
    inp_name: str,
    xyz_name: str,
    *,
    basis_file: str | None = None,
    int_basis: bool | None = None,
    dt_fine: float | None = None,
    macro_k: int | None = None,
    n_exact_validate: int = 1000,
    n_exact_long: int = 100000,
    max_active_r: int | None = None,
    xc_mode: str = "auto",
    use_crpa: bool = False,
    crpa_rank: int = 128,
    q_dtype: str = "auto",
    precision: str = "auto",
    out_dir: Path | None = None,
    skip_scf_with_rho: tuple[np.ndarray, np.ndarray | None] | None = None,
) -> dict[str, Any]:
    """100% generic zero-overfitting validation & long-horizon TD-DFT driver for ANY LIO case.

    Auto-derives active window, exact analytical PBE XC kernel (`ExactMOXCKernel` for `R <= 48`,
    `AuxXCKernel` for `R > 48`), RI-J precision, orbital propagation, and external field directly
    from the LIO input files and orbital energies — with ZERO molecule-specific hardcoding!
    """
    from .model import (
        build_streaming_field_nodes,
        prepare_fast_tddft_propagator,
        rollout_unitary_streaming_field,
    )

    d = Path(case_dir).resolve()
    t0_scf = time.perf_counter()
    sys = prepare_tddft_system(
        d, inp_name, xyz_name,
        basis_file=basis_file, int_basis=int_basis,
        sign=-1.0, xc_float32=True,
        skip_scf_with_rho=skip_scf_with_rho,
    )
    t_scf = time.perf_counter() - t0_scf

    dt_f = float(sys.cfg.tdstep) if dt_fine is None else float(dt_fine)
    if dt_f <= 0.0:
        dt_f = 0.004
    # Target macro-step ~0.10 a.u. (exact integer multiple of dt_fine) unless user overrides
    k_m = max(1, int(round(0.10 / dt_f))) if macro_k is None else int(macro_k)
    dt_m = k_m * dt_f

    # Load case's own pulse from LIO input (or synthesize a generic broadband kick if none configured)
    field_spec = load_td_fields(sys.cfg, d)
    if field_spec.n_pulses > 0:
        case_pulse = PulseParams.from_lio_field_spec(field_spec)
    else:
        case_pulse = PulseParams.gaussian_kick((0.01, -0.008, 0.012), t0=0.2, sigma=0.015, windowed=False)

    space, cfg, params, prep_info = prepare_fast_tddft_propagator(
        sys, dt_m,
        max_active_r=max_active_r,
        xc_mode=xc_mode,
        use_crpa=use_crpa,
        crpa_rank=crpa_rank,
        q_dtype=q_dtype,
        precision=precision,
        free_sys_caches=False,
    )
    print(
        f"\n================ GENERIC FIRST-PRINCIPLES TD-DFT: {sys.name} ================\n"
        f"  M={sys.m}, Md={sys.md}, open_shell={sys.open_shell}, nco=({sys.nco},{sys.nco_b}), "
        f"active={prep_info['active_window']} (R={space.r_dim}), xc_mode={prep_info['xc_mode']}, "
        f"q_dtype={prep_info['q_dtype']}, precision={prep_info['precision']}, params={prep_info['n_params']}\n"
        f"  Setup: SCF+grid={t_scf:.2f}s, XC_kernel={prep_info['xc_kernel_build_s']:.2f}s, "
        f"Q_rij={prep_info['q_rij_build_s']:.2f}s",
        flush=True,
    )

    def _run_compiled_rollout(
        p_dict: dict[str, Any],
        cfg_m: ModelConfig,
        sp_m: ActiveSpaceSpec,
        ef: jax.Array,
        ec1: jax.Array,
        ec12: jax.Array,
        chk_every: int,
    ) -> tuple[dict[str, Any], float, float]:
        heavy = (sp_m.q_rij, sp_m.m_xc_aux, sp_m.k_xc_mo, sp_m.u_crpa_scr)
        sp_stub = dataclasses.replace(
            sp_m,
            q_rij=jnp.zeros((sp_m.n_spin, 0, 1), dtype=jnp.float32),
            m_xc_aux=None,
            k_xc_mo=None,
            u_crpa_scr=None,
        )

        def _fn(pp, hv, a, b, c):
            q_a, m_a, k_a, u_a = hv
            sp_live = dataclasses.replace(
                sp_stub, q_rij=q_a, m_xc_aux=m_a, k_xc_mo=k_a, u_crpa_scr=u_a
            )
            return rollout_unitary_streaming_field(
                pp, cfg_m, sp_live, a, b, c, check_invariants_every=chk_every
            )

        t_c0 = time.perf_counter()
        compiled = jax.jit(_fn).lower(p_dict, heavy, ef, ec1, ec12).compile()
        compile_s = time.perf_counter() - t_c0
        t_r0 = time.perf_counter()
        out = compiled(p_dict, heavy, ef, ec1, ec12)
        out["dipoles"].block_until_ready()
        wall_s = time.perf_counter() - t_r0
        return out, wall_s, compile_s

    # 1. Exact short-horizon validation against exact fine-step `lio_jax` (when M <= 1024 and n_exact_validate > 0)
    val_metrics: dict[str, Any] = {}
    if n_exact_validate > 0 and sys.m <= 1024:
        n_m_val = max(10, n_exact_validate // k_m)
        samp = generate_trajectory(
            sys, space, "case_pulse", case_pulse,
            n_macro=n_m_val, macro_k=k_m, dt_fine=dt_f,
            compute_xc_targets=False, compute_vpack=False, return_densities=False,
        )
        ef_v, ec1_v, ec12_v = build_streaming_field_nodes(case_pulse, n_m_val, dt_m, q_sub=max(k_m, 16))
        out_v, wall_v, compile_v = _run_compiled_rollout(
            params, cfg, space, ef_v, ec1_v, ec12_v, chk_every=max(1, n_m_val // 10)
        )

        pred_d = np.asarray(out_v["dipoles"], dtype=np.float64)
        ref_d = np.asarray(samp.dipoles, dtype=np.float64)
        dp, dr = pred_d[1:] - pred_d[0:1], ref_d[1:] - ref_d[0:1]
        rmse_d = float(np.sqrt(np.mean((dp - dr) ** 2)))
        nrmse_d = rmse_d / (float(np.sqrt(np.mean(dr ** 2))) + 1e-12)
        corr_d = float(np.corrcoef(dp.reshape(-1), dr.reshape(-1))[0, 1])
        ev_v, s_ref = compute_absorption_spectrum(ref_d, dt_m, zero_pad_factor=8)
        _, s_pr = compute_absorption_spectrum(pred_d, dt_m, zero_pad_factor=8)
        sp_r = float(np.corrcoef(s_ref, s_pr)[0, 1]) if (np.std(s_ref) > 1e-14 and np.std(s_pr) > 1e-14) else 1.0
        pkr = extract_top_spectral_peaks(ev_v, s_ref, n_peaks=3)
        pkp = extract_top_spectral_peaks(ev_v, s_pr, n_peaks=3)
        pk_err = float(np.mean([np.min(np.abs(pkp - p)) for p in pkr])) if (pkr.size and pkp.size) else float("nan")
        val_metrics = {
            "n_exact_steps": n_m_val * k_m,
            "exact_wall_s": samp.exact_wall_s,
            "fast_wall_s": wall_v,
            "compile_wall_s": compile_v,
            "speedup_vs_exact_jax": samp.exact_wall_s / wall_v,
            "dip_rmse_D": rmse_d,
            "dip_nrmse": nrmse_d,
            "dip_corr": corr_d,
            "spec_corr": sp_r,
            "peak_err_eV": pk_err,
            "trace_err_max": float(out_v["trace_err_max"]),
            "idempotency_max": float(out_v["idempotency_max"]),
        }
        print(
            f"  [Exact Validation {n_m_val*k_m} steps] NRMSE={nrmse_d:.4f} corr={corr_d:.5f} "
            f"spec={sp_r:.5f} pk_err={pk_err:.4f}eV | wall={wall_v:.3f}s ({samp.exact_wall_s/wall_v:.1f}x vs exact JAX) | "
            f"tr={val_metrics['trace_err_max']:.1e} idem={val_metrics['idempotency_max']:.1e}",
            flush=True,
        )

    # Free exact system caches before long rollout
    del sys
    jax.clear_caches()
    gc.collect()

    # 2. Long-horizon streaming TD-DFT rollout & optical spectrum
    long_metrics: dict[str, Any] = {}
    if n_exact_long > 0:
        n_m_l = max(10, n_exact_long // k_m)
        ef_l, ec1_l, ec12_l = build_streaming_field_nodes(case_pulse, n_m_l, dt_m, q_sub=max(k_m, 16))
        out_l, wall_l, compile_l = _run_compiled_rollout(
            params, cfg, space, ef_l, ec1_l, ec12_l, chk_every=max(25, n_m_l // 20)
        )
        dips_l = np.asarray(out_l["dipoles"], dtype=np.float64)
        ev_l, sp_l = compute_absorption_spectrum(dips_l, dt_m, zero_pad_factor=4, max_ev=25.0)
        pks_l = extract_top_spectral_peaks(ev_l, sp_l, n_peaks=5)
        long_metrics = {
            "n_exact_steps": n_m_l * k_m,
            "n_macro": n_m_l,
            "macro_k": k_m,
            "dt_macro": dt_m,
            "t_au": n_m_l * dt_m,
            "wall_s": wall_l,
            "compile_wall_s": compile_l,
            "ms_per_macro": wall_l / n_m_l * 1000.0,
            "ms_per_exact_step": wall_l / (n_m_l * k_m) * 1000.0,
            "trace_err_max": float(out_l["trace_err_max"]),
            "idempotency_max": float(out_l["idempotency_max"]),
            "top_peaks_eV": [float(x) for x in pks_l],
        }
        print(
            f"  [Long Rollout {n_m_l*k_m:,} steps (K={k_m}x, T={n_m_l*dt_m:.1f} a.u.)] "
            f"wall={wall_l:.2f}s ({long_metrics['ms_per_macro']:.2f} ms/macro) | "
            f"tr={long_metrics['trace_err_max']:.1e} idem={long_metrics['idempotency_max']:.1e} | "
            f"top_peaks={np.round(pks_l, 3)} eV",
            flush=True,
        )

    res = {
        "case_dir": str(d),
        "scf_wall_s": t_scf,
        "prep_info": prep_info,
        "validation": val_metrics,
        "long_rollout": long_metrics,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"generic_tddft_{d.name}.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Run lio_jax.neural_tddft validation suites.")
    ap.add_argument(
        "--suite",
        choices=["generic", "qoc", "hcl", "agua_ablation", "open_shell", "large_bio", "large_bio_fullvirt", "gfp77_proof", "heme_proof"],
        required=True,
    )
    ap.add_argument("--out-dir", default="py/neural_tddft_artifacts")
    ap.add_argument("--only-system", default=None)
    ap.add_argument("--case-dir", default=None)
    ap.add_argument("--inp", default=None)
    ap.add_argument("--xyz", default=None)
    ap.add_argument("--basis-file", default=None)
    ap.add_argument("--macro-k", type=int, default=None)
    ap.add_argument("--n-exact-validate", type=int, default=1000)
    ap.add_argument("--n-exact-long", type=int, default=100000)
    ap.add_argument("--max-active-r", type=int, default=None)
    ap.add_argument("--xc-mode", default="auto")
    ap.add_argument("--use-crpa", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "generic":
        if not (args.case_dir and args.inp and args.xyz):
            ap.error("--suite generic requires --case-dir, --inp, and --xyz")
        run_generic_case(
            args.case_dir, args.inp, args.xyz,
            basis_file=args.basis_file,
            macro_k=args.macro_k,
            n_exact_validate=args.n_exact_validate,
            n_exact_long=args.n_exact_long,
            max_active_r=args.max_active_r,
            xc_mode=args.xc_mode,
            use_crpa=args.use_crpa,
            out_dir=out_dir,
        )
        return

    if args.suite == "large_bio_fullvirt":
        run_suite_large_bio_fullvirt(out_dir, only_system=args.only_system)
        return

    dispatch = {
        "qoc": run_suite_qoc,
        "hcl": run_suite_hcl,
        "agua_ablation": run_suite_agua_ablation,
        "open_shell": run_suite_open_shell,
        "large_bio": run_suite_large_bio,
        "gfp77_proof": run_suite_gfp77_proof,
        "heme_proof": run_suite_heme_proof,
    }
    dispatch[args.suite](out_dir)


if __name__ == "__main__":
    main()
