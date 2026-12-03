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


def main() -> None:
    ap = argparse.ArgumentParser(description="Run lio_jax.neural_tddft validation suites.")
    ap.add_argument("--suite", choices=["qoc", "hcl", "agua_ablation", "open_shell", "large_bio", "large_bio_fullvirt"], required=True)
    ap.add_argument("--out-dir", default="py/neural_tddft_artifacts")
    ap.add_argument("--only-system", default=None)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "large_bio_fullvirt":
        run_suite_large_bio_fullvirt(out_dir, only_system=args.only_system)
        return

    dispatch = {
        "qoc": run_suite_qoc,
        "hcl": run_suite_hcl,
        "agua_ablation": run_suite_agua_ablation,
        "open_shell": run_suite_open_shell,
        "large_bio": run_suite_large_bio,
    }
    dispatch[args.suite](out_dir)


if __name__ == "__main__":
    main()
