"""End-to-end differentiable RT-TDDFT laser-pulse Quantum Optimal Control (QOC).

Differentiates straight through `lio_jax`'s checkpointed exact Kohn-Sham RT-TDDFT
propagator (`jax.lax.scan` + `jax.checkpoint`) to optimize arbitrary continuous laser
waveforms `E(t)` for targeted electronic excitation, dipole driving, or charge transfer.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.dynamics.diff_tddft import propagate_exact_tddft
from lio_jax.dynamics.tddft_mo import PulseParams, TDDFTSystem, eval_pulse_waveform

__all__ = [
    "OptimalControlResult",
    "optimize_laser_pulse",
    "optimize_laser_pulse_neural",
    "verify_tddft_gradients",
]


@dataclass
class OptimalControlResult:
    objective_name: str
    initial_loss: float
    final_loss: float
    initial_metric: float
    final_metric: float
    improvement_ratio: float
    final_fluence: float
    best_waveform: np.ndarray      # (n_steps, 3) optimal E(t) in a.u.
    best_dipoles: np.ndarray       # (n_steps + 1, 3) dipole trajectory in Debye
    loss_history: list[float]
    metric_history: list[float]
    wall_time_s: float


def _fourier_windowed_waveform(
    coeffs: jax.Array,  # (n_basis, 3)
    t_norm: jax.Array,  # (n_steps,) in [0, 1]
    freqs_rad: jax.Array,  # (n_basis,)
    max_amp: float,
) -> jax.Array:
    """Smooth zero-endpoint laser pulse `E(t) = max_amp * tanh(sin^2(pi*u) * sum_k c_k sin(w_k t))`."""
    env = jnp.sin(math.pi * t_norm) ** 2  # zero value and zero slope at t=0 and t=T
    basis = jnp.sin(t_norm[:, None] * freqs_rad[None, :])  # (n_steps, n_basis)
    raw = env[:, None] * jnp.matmul(basis, coeffs)
    return max_amp * jnp.tanh(raw / max(max_amp, 1e-6))


def verify_tddft_gradients(
    sys: TDDFTSystem,
    n_steps: int = 20,
    dt_au: float = 0.02,
    eps_fd: float = 1e-6,
) -> dict[str, float]:
    """Verify `jax.grad` through exact `lio_jax` RT-TDDFT against central finite differences."""
    t_grid = jnp.arange(n_steps, dtype=jnp.float64) * dt_au
    t_mid = t_grid + 0.5 * dt_au
    t_tot = float(n_steps * dt_au)

    def _loss_fn(params: jax.Array) -> jax.Array:
        # params = [ax, ay, az, omega, phase]
        pulse = PulseParams.chirped_pulse(
            amp_xyz=params[:3],
            t0=0.5 * t_tot,
            sigma=0.25 * t_tot,
            omega=params[3],
            chirp=0.0,
            phase=params[4],
        )
        e_t = eval_pulse_waveform(pulse, t_grid)
        e_m = eval_pulse_waveform(pulse, t_mid)
        out = propagate_exact_tddft(
            sys, e_t, dt_au, stride=1, checkpoint=True, chunk_size=max(1, n_steps // 2),
            return_densities=True, e_mid_series=e_m,
        )
        # Differentiable physical observable: final dipole shift + excited-state population
        d_dip = out["dipoles"][-1] - sys.dip0_debye
        rho_f = out["final_rho_a"]
        virt_pop = jnp.real(jnp.sum(jnp.diag(rho_f)[sys.nco:]))
        return jnp.sum(d_dip * d_dip) + 2.0 * virt_pop

    p0 = jnp.asarray([0.015, -0.01, 0.02, 0.25, 0.4], dtype=jnp.float64)
    val, grad_ad = jax.jit(jax.value_and_grad(_loss_fn))(p0)
    grad_ad_np = np.asarray(grad_ad, dtype=np.float64)

    loss_jit = jax.jit(_loss_fn)
    grad_fd_np = np.zeros_like(grad_ad_np)
    p0_np = np.asarray(p0, dtype=np.float64)
    for idx in range(p0_np.size):
        dp = np.zeros_like(p0_np)
        dp[idx] = eps_fd
        f_plus = float(loss_jit(jnp.asarray(p0_np + dp)))
        f_minus = float(loss_jit(jnp.asarray(p0_np - dp)))
        grad_fd_np[idx] = (f_plus - f_minus) / (2.0 * eps_fd)

    abs_err = float(np.max(np.abs(grad_ad_np - grad_fd_np)))
    rel_err = float(np.linalg.norm(grad_ad_np - grad_fd_np) / (np.linalg.norm(grad_fd_np) + 1e-15))
    return {
        "loss_val": float(val),
        "grad_ad_norm": float(np.linalg.norm(grad_ad_np)),
        "grad_fd_norm": float(np.linalg.norm(grad_fd_np)),
        "max_abs_err": abs_err,
        "rel_err": rel_err,
    }


def optimize_laser_pulse(
    sys: TDDFTSystem,
    *,
    objective: str = "homo_lumo_excitation",
    n_steps: int = 200,
    dt_au: float = 0.02,
    n_basis: int = 16,
    max_amp: float = 0.08,
    fluence_weight: float = 0.05,
    n_iters: int = 60,
    lr: float = 0.015,
    chunk_size: int = 20,
    target_dipole_shift_z: float = 1.5,
    seed: int = 42,
) -> OptimalControlResult:
    """Optimize a shaped laser pulse `E(t)` end-to-end through exact `lio_jax` RT-TDDFT.

    Objectives:
      - `"homo_lumo_excitation"`: maximize virtual-orbital excited population `Tr(P_virt rho(T))`
        (specifically targeting LUMO/virtual excitation at bounded laser fluence).
      - `"dipole_drive"`: maximize induced dipole oscillation / target dipole shift at `t = T`.
      - `"charge_transfer"`: maximize Mulliken charge shift on atom 0 relative to ground state.
    """
    t0_wall = time.perf_counter()
    t_norm = (jnp.arange(n_steps, dtype=jnp.float64) + 0.5) / float(n_steps)
    t_norm_mid = (jnp.arange(n_steps, dtype=jnp.float64) + 1.0) / float(n_steps)
    # Frequencies spanning low-to-UV valence transitions (1..n_basis half-waves over T)
    freqs_rad = jnp.arange(1, n_basis + 1, dtype=jnp.float64) * math.pi

    # Precompute Mulliken atom-0 projector in MO basis for charge_transfer objective
    atom0_mask = jnp.asarray((sys.func_atom == 0).astype(np.float64))
    # Mulliken population on atom 0: Tr(P_ao S_ao[:, mask]) -> in MO basis: Tr(rho_mo * M0_mo)
    sc_a = sys.s_mat @ sys.c_mo_a
    m0_mo_a = 0.5 * (
        (sys.c_mo_a.T * atom0_mask[None, :]) @ sc_a + sc_a.T @ (atom0_mask[:, None] * sys.c_mo_a)
    )
    q0_init = float(jnp.real(jnp.sum(m0_mo_a * sys.rho0_mo_a.T)))

    def _evaluate(coeffs: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        e_t = _fourier_windowed_waveform(coeffs, t_norm, freqs_rad, max_amp)
        e_m = _fourier_windowed_waveform(coeffs, t_norm_mid, freqs_rad, max_amp)
        out = propagate_exact_tddft(
            sys,
            e_t,
            dt_au,
            stride=1,
            checkpoint=True,
            chunk_size=chunk_size,
            return_densities=False,
            e_mid_series=e_m,
        )
        fluence = jnp.sum(e_t * e_t) * dt_au
        rho_f = out["final_rho_a"]

        if objective == "homo_lumo_excitation":
            # Total excited electrons promoted out of ground-state occupied space
            virt_pop = jnp.real(jnp.sum(jnp.diag(rho_f)[sys.nco:]))
            metric = virt_pop
            loss = -metric + fluence_weight * fluence
        elif objective == "dipole_drive":
            d_shift = out["dipoles"][-1] - sys.dip0_debye
            # Drive z-component (or total norm) toward target_dipole_shift_z
            metric = jnp.linalg.norm(d_shift)
            loss = (d_shift[2] - target_dipole_shift_z) ** 2 + fluence_weight * fluence
        elif objective == "charge_transfer":
            q0_f = jnp.real(jnp.sum(m0_mo_a * rho_f.T))
            metric = jnp.abs(q0_f - q0_init)
            loss = -(q0_f - q0_init) ** 2 + fluence_weight * fluence
        else:
            raise ValueError(f"Unknown QOC objective: {objective}")

        return loss, (metric, fluence, e_t, out["dipoles"])

    val_and_grad = jax.jit(jax.value_and_grad(_evaluate, has_aux=True))

    rng = np.random.default_rng(seed)
    coeffs = jnp.asarray(rng.normal(scale=0.005, size=(n_basis, 3)), dtype=jnp.float64)

    # Pure-JAX Adam with cosine learning rate
    m_adam = jnp.zeros_like(coeffs)
    v_adam = jnp.zeros_like(coeffs)
    b1, b2, eps = 0.9, 0.999, 1e-8

    loss_hist: list[float] = []
    metric_hist: list[float] = []
    best_loss = float("inf")
    best_metric = 0.0
    best_fluence = 0.0
    best_wave = np.zeros((n_steps, 3), dtype=np.float64)
    best_dips = np.zeros((n_steps + 1, 3), dtype=np.float64)

    for it in range(1, n_iters + 1):
        (loss_v, (metric_v, flu_v, e_t, dips)), grad = val_and_grad(coeffs)
        lf = float(loss_v)
        mf = float(metric_v)
        loss_hist.append(lf)
        metric_hist.append(mf)

        if lf < best_loss:
            best_loss = lf
            best_metric = mf
            best_fluence = float(flu_v)
            best_wave = np.asarray(e_t, dtype=np.float64)
            best_dips = np.asarray(dips, dtype=np.float64)

        # Cosine LR decay + grad norm clipping
        lr_it = lr * 0.5 * (1.0 + math.cos(math.pi * (it - 1) / max(1, n_iters)))
        gnorm = jnp.linalg.norm(grad)
        grad = jnp.where(gnorm > 5.0, grad * (5.0 / (gnorm + 1e-12)), grad)

        m_adam = b1 * m_adam + (1.0 - b1) * grad
        v_adam = b2 * v_adam + (1.0 - b2) * (grad * grad)
        m_hat = m_adam / (1.0 - b1 ** it)
        v_hat = v_adam / (1.0 - b2 ** it)
        coeffs = coeffs - lr_it * m_hat / (jnp.sqrt(v_hat) + eps)

    init_m = metric_hist[0]
    ratio = best_metric / max(abs(init_m), 1e-12)
    return OptimalControlResult(
        objective_name=objective,
        initial_loss=loss_hist[0],
        final_loss=best_loss,
        initial_metric=init_m,
        final_metric=best_metric,
        improvement_ratio=ratio,
        final_fluence=best_fluence,
        best_waveform=best_wave,
        best_dipoles=best_dips,
        loss_history=loss_hist,
        metric_history=metric_hist,
        wall_time_s=time.perf_counter() - t0_wall,
    )


def optimize_laser_pulse_neural(
    sys: TDDFTSystem,
    params: dict,
    cfg,
    space,
    *,
    objective: str = "homo_lumo_excitation",
    n_macro: int = 24,
    macro_k: int = 25,
    dt_fine: float = 0.004,
    n_basis: int = 16,
    max_amp: float = 0.08,
    fluence_weight: float = 0.05,
    n_iters: int = 60,
    lr: float = 0.015,
    seed: int = 42,
) -> tuple[OptimalControlResult, dict[str, float]]:
    """Optimize a laser pulse through `GL4UnitaryNeuralTDDFT`, then verify in EXACT `lio_jax` RT-TDDFT!"""
    from lio_jax.dynamics.tddft_mo import compute_filon_field_matrix
    from lio_jax.ml.model import GL_C1, GL_C2, rollout_unitary_neural_tddft

    t0_wall = time.perf_counter()
    dt_macro = macro_k * dt_fine
    n_fine = n_macro * macro_k
    t_total = n_fine * dt_fine

    q_even = max(16, (macro_k + 1) // 2 * 2)
    q_half = q_even // 2
    q_sub_gl = max(8, q_even // 2)

    n_idx = jnp.arange(n_macro, dtype=jnp.float64)
    u_full = jnp.linspace(0.0, 1.0, q_even + 1, dtype=jnp.float64)
    u_c1 = jnp.linspace(0.0, GL_C1, q_sub_gl + 1, dtype=jnp.float64)
    u_c12 = jnp.linspace(GL_C1, GL_C2, q_sub_gl + 1, dtype=jnp.float64)

    tn_full = ((n_idx[:, None] + u_full[None, :]) * dt_macro / t_total).reshape((-1,))
    tn_c1 = ((n_idx[:, None] + u_c1[None, :]) * dt_macro / t_total).reshape((-1,))
    tn_c12 = ((n_idx[:, None] + u_c12[None, :]) * dt_macro / t_total).reshape((-1,))
    freqs_rad = jnp.arange(1, n_basis + 1, dtype=jnp.float64) * math.pi
    nco_act = sys.nco - space.lo

    def _build_vpack_from_coeffs(coeffs: jax.Array):
        ef = _fourier_windowed_waveform(coeffs, tn_full, freqs_rad, max_amp).reshape((n_macro, q_even + 1, 3))
        ec1 = _fourier_windowed_waveform(coeffs, tn_c1, freqs_rad, max_amp).reshape((n_macro, q_sub_gl + 1, 3))
        ec12 = _fourier_windowed_waveform(coeffs, tn_c12, freqs_rad, max_amp).reshape((n_macro, q_sub_gl + 1, 3))
        eps_s = space.eps[0]
        dip_s = space.dip_mo[0]
        vf = jax.vmap(lambda e: compute_filon_field_matrix(eps_s, dip_s, e, dt_macro, sys.sign))(ef)[:, None]
        vh1 = jax.vmap(lambda e: compute_filon_field_matrix(eps_s, dip_s, e, 0.5 * dt_macro, sys.sign))(ef[:, : q_half + 1])[:, None]
        vh2 = jax.vmap(lambda e: compute_filon_field_matrix(eps_s, dip_s, e, 0.5 * dt_macro, sys.sign))(ef[:, q_half:])[:, None]
        vc1 = jax.vmap(lambda e: compute_filon_field_matrix(eps_s, dip_s, e, GL_C1 * dt_macro, sys.sign))(ec1)[:, None]
        vc12 = jax.vmap(lambda e: compute_filon_field_matrix(eps_s, dip_s, e, (GL_C2 - GL_C1) * dt_macro, sys.sign))(ec12)[:, None]
        return (vf, vh1, vh2, vc1, vc12), ef

    def _eval_neural(coeffs: jax.Array):
        vp, ef = _build_vpack_from_coeffs(coeffs)
        out = rollout_unitary_neural_tddft(params, cfg, space, vp, checkpoint=True)
        # Fluence via trapezoid rule over ef
        fluence = jnp.sum(ef[:, :-1, :] ** 2) * (dt_macro / float(q_even))
        rho_f = out["final_rho"][0]
        if objective == "homo_lumo_excitation":
            metric = jnp.real(jnp.sum(jnp.diag(rho_f)[nco_act:]))
            loss = -metric + fluence_weight * fluence
        else:
            d_shift = out["dipoles"][-1] - sys.dip0_debye
            metric = jnp.linalg.norm(d_shift)
            loss = -metric + fluence_weight * fluence
        return loss, (metric, fluence, out["dipoles"])

    vg = jax.jit(jax.value_and_grad(_eval_neural, has_aux=True))
    rng = np.random.default_rng(seed)
    coeffs = jnp.asarray(rng.normal(scale=0.005, size=(n_basis, 3)), dtype=jnp.float64)
    m_adam, v_adam = jnp.zeros_like(coeffs), jnp.zeros_like(coeffs)
    b1, b2, eps = 0.9, 0.999, 1e-8

    loss_hist, metric_hist = [], []
    best_loss, best_metric, best_flu = float("inf"), 0.0, 0.0
    best_coeffs = coeffs
    best_dips = np.zeros((n_macro + 1, 3), dtype=np.float64)

    for it in range(1, n_iters + 1):
        (lv, (mv, fv, dips)), grad = vg(coeffs)
        lf, mf = float(lv), float(mv)
        loss_hist.append(lf)
        metric_hist.append(mf)
        if lf < best_loss:
            best_loss, best_metric, best_flu = lf, mf, float(fv)
            best_coeffs = coeffs
            best_dips = np.asarray(dips)
        lr_it = lr * 0.5 * (1.0 + math.cos(math.pi * (it - 1) / max(1, n_iters)))
        gnorm = jnp.linalg.norm(grad)
        grad = jnp.where(gnorm > 5.0, grad * (5.0 / (gnorm + 1e-12)), grad)
        m_adam = b1 * m_adam + (1.0 - b1) * grad
        v_adam = b2 * v_adam + (1.0 - b2) * (grad * grad)
        coeffs = coeffs - lr_it * (m_adam / (1.0 - b1 ** it)) / (jnp.sqrt(v_adam / (1.0 - b2 ** it)) + eps)

    opt_wall = time.perf_counter() - t0_wall

    # Zero-shot verification: replay the NEURAL-DESIGNED pulse inside EXACT lio_jax RT-TDDFT!
    t_fine_norm = (jnp.arange(n_fine, dtype=jnp.float64) + 0.5) / float(n_fine)
    t_mid_norm = (jnp.arange(n_fine, dtype=jnp.float64) + 1.0) / float(n_fine)
    e_exact = _fourier_windowed_waveform(best_coeffs, t_fine_norm, freqs_rad, max_amp)
    e_mid_exact = _fourier_windowed_waveform(best_coeffs, t_mid_norm, freqs_rad, max_amp)
    out_ex = propagate_exact_tddft(sys, e_exact, dt_fine, stride=macro_k, return_densities=False, e_mid_series=e_mid_exact)
    if objective == "homo_lumo_excitation":
        exact_metric = float(jnp.real(jnp.sum(jnp.diag(out_ex["final_rho_a"])[sys.nco:])))
    else:
        exact_metric = float(jnp.linalg.norm(out_ex["dipoles"][-1] - sys.dip0_debye))

    dip_ex = np.asarray(out_ex["dipoles"])
    dip_nrmse = float(
        np.sqrt(np.mean((best_dips[1:] - dip_ex[1:]) ** 2))
        / (np.sqrt(np.mean((dip_ex[1:] - dip_ex[0:1]) ** 2)) + 1e-12)
    )

    qoc_res = OptimalControlResult(
        objective_name=f"neural_{objective}",
        initial_loss=loss_hist[0],
        final_loss=best_loss,
        initial_metric=metric_hist[0],
        final_metric=best_metric,
        improvement_ratio=best_metric / max(abs(metric_hist[0]), 1e-12),
        final_fluence=best_flu,
        best_waveform=np.asarray(e_exact),
        best_dipoles=best_dips,
        loss_history=loss_hist,
        metric_history=metric_hist,
        wall_time_s=opt_wall,
    )
    transfer_check = {
        "neural_predicted_metric": best_metric,
        "exact_verified_metric": exact_metric,
        "metric_rel_err": abs(best_metric - exact_metric) / max(abs(exact_metric), 1e-12),
        "dipole_transfer_nrmse": dip_nrmse,
    }
    return qoc_res, transfer_check
