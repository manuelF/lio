"""Evaluation metrics, IPA active-space baseline, and rollout speed benchmarking for ML RT-TDDFT."""

from __future__ import annotations

import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.dynamics.tddft_mo import (
    TDDFTSystem,
    apply_free_rotation,
    compute_absorption_spectrum,
    compute_quantum_invariants,
    expm_unitary_ps12,
    extract_top_spectral_peaks,
)
from lio_jax.ml.data import TrajectorySample
from lio_jax.ml.model import ActiveSpaceSpec, ModelConfig, rollout_unitary_neural_tddft

__all__ = [
    "benchmark_rollout_speed",
    "eval_ipa_for_space",
    "evaluate_prediction",
]


def evaluate_prediction(
    pred_dip: np.ndarray | jax.Array,
    pred_rho: np.ndarray | jax.Array,
    ref_dip: np.ndarray | jax.Array,
    ref_rho: np.ndarray | jax.Array,
    *,
    dt_macro: float,
    n_elec_act: float,
    occ_scale: float,
    compute_spectrum: bool = True,
) -> dict[str, Any]:
    """Computes trajectory, quantum-invariant, and optical-spectrum error metrics."""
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
    """Measures compiled steady-state wall time (s) for ``rollout_unitary_neural_tddft``."""
    roll_jit = jax.jit(lambda p, vp: rollout_unitary_neural_tddft(p, cfg, space, vp, checkpoint=False))
    for _ in range(n_warmup):
        out = roll_jit(params, v_pack)
        out["dipoles"].block_until_ready()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        out = roll_jit(params, v_pack)
    out["dipoles"].block_until_ready()
    return (time.perf_counter() - t0) / float(n_runs)


def eval_ipa_for_space(
    sys: TDDFTSystem,
    space: ActiveSpaceSpec,
    sample: TrajectorySample,
) -> dict[str, jax.Array]:
    """Runs the independent-particle approximation (IPA) directly in ``ActiveSpaceSpec``."""
    dt_m = sample.dt_macro
    sign = sys.sign

    @jax.jit
    def _run(v_seq: jax.Array) -> dict[str, jax.Array]:
        def _step(rho: jax.Array, v_ext: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            rm = apply_free_rotation(rho, space.half_phase)
            u = expm_unitary_ps12(v_ext, dt_m, sign=sign, n_sq=3)
            rn = apply_free_rotation(
                jnp.matmul(jnp.matmul(u, rm), jnp.conj(jnp.swapaxes(u, -1, -2))),
                space.half_phase,
            )
            rn = 0.5 * (rn + jnp.conj(jnp.swapaxes(rn, -1, -2)))
            return rn, (space.dipole_from_active(rn), rn)

        _, (dips, rhos) = jax.lax.scan(_step, space.rho0, v_seq)
        return {
            "dipoles": jnp.concatenate([space.dipole_from_active(space.rho0)[None, :], dips], axis=0),
            "rhos": jnp.concatenate([space.rho0[None, ...], rhos], axis=0),
        }

    return _run(sample.v_ext_seq)
