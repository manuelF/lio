"""Exact `lio_jax` multi-pulse RT-TDDFT dataset, exact XC operator supervision & OOD suite."""

from __future__ import annotations

from dataclasses import dataclass
import time

import jax
import jax.numpy as jnp

from lio_jax.dynamics.diff_tddft import make_exact_xc_evaluator, propagate_exact_tddft
from lio_jax.dynamics.tddft_mo import PulseParams, TDDFTSystem, eval_pulse_waveform
from lio_jax.ml.model import ActiveSpaceSpec, compute_gl4_field_pack

__all__ = [
    "TrajectorySample",
    "build_ood_test_pulses",
    "build_training_pulses",
    "compute_exact_dvxc_targets",
    "generate_trajectory",
]


@dataclass
class TrajectorySample:
    """Single exact `lio_jax` RT-TDDFT trajectory sampled at macro-step grid `dt_macro`."""

    name: str
    pulse: PulseParams
    n_macro: int
    macro_k: int
    dt_fine: float
    dt_macro: float
    v_pack: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    rhos_act: jax.Array        # (n_macro + 1, S, R, R) complex128
    dipoles: jax.Array         # (n_macro + 1, 3) float64 exact full-space dipoles (Debye)
    exact_wall_s: float
    active_dipole_rmse: float  # exact active-window truncation error on dipole (0.0 if r == M)
    dv_xc_targets: jax.Array | None = None  # optional (n_macro, S, R, R) exact Delta V_xc in active MO basis!

    @property
    def v_ext_seq(self) -> jax.Array:
        return self.v_pack[0]


def compute_exact_dvxc_targets(
    sys: TDDFTSystem,
    space: ActiveSpaceSpec,
    rhos_full: jax.Array,  # (T, [2,] M, M) complex128
) -> jax.Array:
    """Evaluate exact Schrödinger-frame `Delta V_xc = V_xc(rho) - V_xc(rho0)` in active MO space.

    Used for Stage-0 direct operator supervision of `eval_neural_xc_potential` — giving
    dense `S * R * R` zero-drift supervision per macro-step snapshot!
    """
    xc_fn = make_exact_xc_evaluator(sys)
    lo, hi = space.lo, space.hi
    c_a = sys.c_mo_a
    c_b = sys.c_mo_b
    c_a_act = c_a[:, lo:hi]
    c_b_act = c_b[:, lo:hi]

    ra0_ao = c_a @ jnp.real(sys.rho0_mo_a) @ c_a.T
    rb0_ao = (c_b @ jnp.real(sys.rho0_mo_b) @ c_b.T) if sys.open_shell else jnp.zeros_like(ra0_ao)
    vxc0_a_ao, vxc0_b_ao = xc_fn(ra0_ao, rb0_ao)
    vxc0_a_act = c_a_act.T @ vxc0_a_ao @ c_a_act
    vxc0_a_act = 0.5 * (vxc0_a_act + vxc0_a_act.T)
    if sys.open_shell:
        vxc0_b_act = c_b_act.T @ vxc0_b_ao @ c_b_act
        vxc0_b_act = 0.5 * (vxc0_b_act + vxc0_b_act.T)
    else:
        vxc0_b_act = jnp.zeros_like(vxc0_a_act)

    @jax.jit
    def _eval_one(rho_step):
        if sys.open_shell:
            ra_ao = c_a @ jnp.real(rho_step[0]) @ c_a.T
            rb_ao = c_b @ jnp.real(rho_step[1]) @ c_b.T
            va_ao, vb_ao = xc_fn(ra_ao, rb_ao)
            dva = c_a_act.T @ va_ao @ c_a_act - vxc0_a_act
            dvb = c_b_act.T @ vb_ao @ c_b_act - vxc0_b_act
            dva = 0.5 * (dva + dva.T)
            dvb = 0.5 * (dvb + dvb.T)
            return jnp.stack([dva, dvb], axis=0)
        ra_ao = c_a @ jnp.real(rho_step) @ c_a.T
        va_ao, _ = xc_fn(ra_ao, jnp.zeros_like(ra_ao))
        dva = c_a_act.T @ va_ao @ c_a_act - vxc0_a_act
        dva = 0.5 * (dva + dva.T)
        return dva[None, :, :]

    # Scan sequentially so large Pallas/eager XC caches don't multiply VRAM by batch size
    _, dv_all = jax.lax.scan(lambda _, r: (None, _eval_one(r)), None, rhos_full)
    return dv_all


def generate_trajectory(
    sys: TDDFTSystem,
    space: ActiveSpaceSpec,
    name: str,
    pulse: PulseParams,
    *,
    n_macro: int,
    macro_k: int,
    dt_fine: float,
    q_sub: int | None = None,
    compute_xc_targets: bool = False,
    compute_vpack: bool = True,
    return_densities: bool = True,
) -> TrajectorySample:
    """Run exact fine-step `lio_jax` RT-TDDFT and package macro-step ground truth."""
    dt_macro = macro_k * dt_fine
    q_eff = max(macro_k, 16) if q_sub is None else q_sub
    n_fine = n_macro * macro_k
    t_fine = jnp.arange(n_fine, dtype=jnp.float64) * dt_fine
    t_mid = t_fine + 0.5 * dt_fine
    e_t = eval_pulse_waveform(pulse, t_fine)
    e_m = eval_pulse_waveform(pulse, t_mid)

    need_rho = bool(return_densities or compute_xc_targets)
    t0 = time.perf_counter()
    out = propagate_exact_tddft(
        sys, e_t, dt_fine, stride=macro_k, checkpoint=False, return_densities=need_rho, e_mid_series=e_m
    )
    out["dipoles"].block_until_ready()
    exact_wall_s = time.perf_counter() - t0

    dips_full = out["dipoles"]
    if need_rho:
        rhos_full = out["rhos"]
        rhos_act = space.slice_rho(rhos_full)
        dips_from_act = jax.lax.map(space.dipole_from_active, rhos_act)
        trunc_rmse = float(jnp.sqrt(jnp.mean((dips_from_act - dips_full) ** 2)))
        dv_xc = compute_exact_dvxc_targets(sys, space, rhos_full[1:]) if compute_xc_targets else None
    else:
        rhos_act = jnp.zeros((0,), dtype=jnp.complex128)
        trunc_rmse = 0.0
        dv_xc = None

    if compute_vpack:
        v_pack = compute_gl4_field_pack(space, pulse, n_macro, dt_macro, sys.sign, q_sub=q_eff)
    else:
        empty = jnp.zeros((0,), dtype=jnp.complex128)
        v_pack = (empty, empty, empty, empty, empty)

    return TrajectorySample(
        name=name,
        pulse=pulse,
        n_macro=n_macro,
        macro_k=macro_k,
        dt_fine=dt_fine,
        dt_macro=dt_macro,
        v_pack=v_pack,
        rhos_act=rhos_act,
        dipoles=dips_full,
        exact_wall_s=exact_wall_s,
        active_dipole_rmse=trunc_rmse,
        dv_xc_targets=dv_xc,
    )


def build_training_pulses(
    sys: TDDFTSystem,
    t_total: float,
    *,
    n_pulses: int = 16,
) -> list[tuple[str, PulseParams]]:
    """Construct diverse multi-regime training excitations (kicks, resonant CW, multi-pulse)."""
    gap_ha = float(sys.eps_a[sys.nco] - sys.eps_a[sys.nco - 1]) if sys.nco < sys.m else 0.25
    gap_ha = max(0.05, min(gap_ha, 0.50))

    t_kick = min(0.15, 0.08 * t_total)
    sig_kick = min(0.04, 0.02 * t_total)
    t_mid = 0.38 * t_total
    sig_env = 0.16 * t_total

    all_pulses: list[tuple[str, PulseParams]] = [
        ("kick_x_weak", PulseParams.gaussian_kick((0.015, 0.0, 0.0), t0=t_kick, sigma=sig_kick, windowed=False)),
        ("kick_y_weak", PulseParams.gaussian_kick((0.0, 0.015, 0.0), t0=t_kick, sigma=sig_kick, windowed=False)),
        ("kick_z_weak", PulseParams.gaussian_kick((0.0, 0.0, 0.015), t0=t_kick, sigma=sig_kick, windowed=False)),
        ("kick_x_mod", PulseParams.gaussian_kick((0.045, 0.0, 0.0), t0=0.1, sigma=0.008, windowed=False)),
        ("kick_y_mod", PulseParams.gaussian_kick((0.0, 0.045, 0.0), t0=0.1, sigma=0.008, windowed=False)),
        ("kick_z_mod", PulseParams.gaussian_kick((0.0, 0.0, 0.045), t0=0.1, sigma=0.008, windowed=False)),
        ("kick_xy_obl", PulseParams.gaussian_kick((0.035, -0.035, 0.015), t0=t_kick, sigma=sig_kick, windowed=False)),
        ("kick_yz_obl", PulseParams.gaussian_kick((-0.015, 0.035, 0.035), t0=t_kick, sigma=sig_kick, windowed=False)),
        ("kick_xz_strong", PulseParams.gaussian_kick((0.06, 0.02, -0.055), t0=0.12, sigma=0.015, windowed=False)),
        ("res_gap_x", PulseParams.chirped_pulse((0.025, 0.0, 0.0), t0=t_mid, sigma=sig_env, omega=gap_ha, phase=0.0)),
        ("res_gap_y", PulseParams.chirped_pulse((0.0, 0.025, 0.0), t0=t_mid, sigma=sig_env, omega=1.35 * gap_ha, phase=0.5)),
        ("res_gap_z", PulseParams.chirped_pulse((0.0, 0.0, 0.025), t0=t_mid, sigma=sig_env, omega=1.8 * gap_ha, phase=1.1)),
        ("res_high_3d", PulseParams.chirped_pulse((0.02, -0.02, 0.025), t0=0.45 * t_total, sigma=0.18 * t_total, omega=2.6 * gap_ha, phase=0.3)),
        ("res_strong_3d", PulseParams.chirped_pulse((-0.04, 0.035, 0.04), t0=0.35 * t_total, sigma=0.14 * t_total, omega=1.1 * gap_ha, phase=2.0)),
        (
            "two_pulse_xz",
            PulseParams.combine([
                PulseParams.gaussian_kick((0.04, 0.0, 0.0), t0=0.08 * t_total, sigma=sig_kick, windowed=False),
                PulseParams.chirped_pulse((0.0, 0.02, 0.035), t0=0.48 * t_total, sigma=0.12 * t_total, omega=1.5 * gap_ha, phase=0.7),
            ]),
        ),
        (
            "two_pulse_strong",
            PulseParams.combine([
                PulseParams.gaussian_kick((0.0, 0.055, -0.03), t0=0.10 * t_total, sigma=0.012, windowed=False),
                PulseParams.gaussian_kick((-0.045, 0.0, 0.045), t0=0.42 * t_total, sigma=0.020, windowed=False),
            ]),
        ),
    ]
    return all_pulses[:n_pulses]


def build_ood_test_pulses(
    sys: TDDFTSystem,
    t_total: float,
    *,
    lio_bench_pulse: PulseParams | None = None,
) -> list[tuple[str, PulseParams]]:
    """Strictly held-out OOD pulses (unseen shapes, frequencies, polarizations, amplitudes)."""
    gap_ha = float(sys.eps_a[sys.nco] - sys.eps_a[sys.nco - 1]) if sys.nco < sys.m else 0.25
    gap_ha = max(0.05, min(gap_ha, 0.50))

    ood: list[tuple[str, PulseParams]] = []
    if lio_bench_pulse is not None:
        ood.append(("ood_lio_bench", lio_bench_pulse))

    ood.extend([
        (
            "ood_oblique_kick",
            PulseParams.gaussian_kick((0.022, -0.036, 0.027), t0=0.1, sigma=0.005, windowed=False),
        ),
        (
            "ood_chirped_laser",
            PulseParams.chirped_pulse(
                (0.020, 0.018, -0.025),
                t0=0.25 * t_total,
                sigma=0.10 * t_total,
                omega=1.25 * gap_ha,
                chirp=0.08 / max(t_total, 1.0),
                phase=0.85,
            ),
        ),
        (
            "ood_pump_probe",
            PulseParams.combine([
                PulseParams.gaussian_kick((0.032, 0.0, 0.018), t0=0.05 * t_total, sigma=0.006, windowed=False),
                PulseParams.chirped_pulse((0.0, -0.028, 0.022), t0=0.35 * t_total, sigma=0.08 * t_total, omega=2.1 * gap_ha, phase=1.7),
            ]),
        ),
        (
            "ood_strong_nonlinear",
            PulseParams.gaussian_kick((0.09, -0.07, 0.08), t0=0.12, sigma=0.012, windowed=False),
        ),
    ])
    return ood
