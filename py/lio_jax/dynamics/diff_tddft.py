"""Differentiable exact RT-TDDFT, IPA control, and naive macro-step Magnus control.

Built directly on top of `lio_jax`'s exact RI-J Coulomb + White-Bird PBE XC engine,
with `jax.checkpoint` over scan chunks so reverse-mode autodiff (`jax.grad`) through
thousands of real-time electronic steps runs with bounded VRAM and exact gradients.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.symmetry import pack_real_density_jnp, unpack_op_jnp
from lio_jax.dynamics.propagators import solve_j_fast_td
from lio_jax.dynamics.tddft_mo import (
    PulseParams,
    TDDFTSystem,
    apply_free_rotation,
    dipole_from_mo_density,
    eval_pulse_waveform,
    expm_unitary_pade6,
    expm_unitary_ps12,
    make_free_phase_matrix,
)
from lio_jax.integrals import compute_exchange_ri_k
from lio_jax.xc import (
    XCCache,
    eval_block_closed,
    eval_block_open,
    evaluate_xc_closed,
    evaluate_xc_open,
)

__all__ = [
    "build_fock_mo_exact",
    "make_exact_xc_evaluator",
    "propagate_exact_tddft",
    "propagate_ipa",
    "propagate_naive_macro_magnus",
]


def make_exact_xc_evaluator(
    sys: TDDFTSystem,
    *,
    diff_safe: bool = False,
) -> Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Return pure-JAX `(ra_ao, rb_ao) -> (vxc_a_ao, vxc_b_ao)` callable."""
    xc_cache: XCCache = sys.xc_cache
    m = sys.m
    open_shell = sys.open_shell

    if diff_safe and xc_cache.mode in ("eager_single", "eager_scan") and xc_cache.eager_phi4 is not None:
        # Differentiable FP64 PBE potential with safe grad2 floor to avoid 1/min_prec^2 overflow in backward
        phi4_s = xc_cache.eager_phi4
        hess1_s = xc_cache.eager_hess1
        hess2_s = xc_cache.eager_hess2
        weights_s = xc_cache.eager_weights
        assert hess1_s is not None and hess2_s is not None and weights_s is not None
        omega_rs_s, hf_alpha_s, hf_beta_s = xc_cache.omega_rs, xc_cache.hf_alpha, xc_cache.hf_beta

        def _safe_eval_single(ra: jax.Array, rb: jax.Array) -> tuple[jax.Array, jax.Array]:
            ra_d = ra.astype(phi4_s.dtype)
            if not open_shell:
                _, v_raw = eval_block_closed(
                    True, False, False, ra_d, phi4_s, hess1_s, hess2_s, weights_s,
                    omega_rs=omega_rs_s, hf_alpha=hf_alpha_s, hf_beta=hf_beta_s,
                )
                v = 0.5 * (v_raw + v_raw.T)
                return v, jnp.zeros_like(v)
            rb_d = rb.astype(phi4_s.dtype)
            _, vab = eval_block_open(
                True, False, False, ra_d, rb_d, phi4_s, hess1_s, hess2_s, weights_s,
                omega_rs=omega_rs_s, hf_alpha=hf_alpha_s, hf_beta=hf_beta_s,
            )
            va = 0.5 * (vab[:, :m] + vab[:, :m].T)
            vb = 0.5 * (vab[:, m:] + vab[:, m:].T)
            return va, vb

        if xc_cache.mode == "eager_single":
            return _safe_eval_single

    if xc_cache.mode == "eager_single" and xc_cache.eager_phi4 is not None:
        phi4 = xc_cache.eager_phi4
        hess1 = xc_cache.eager_hess1
        hess2 = xc_cache.eager_hess2
        weights = xc_cache.eager_weights
        xc_dtype = xc_cache.dtype
        assert hess1 is not None and hess2 is not None and weights is not None
        omega_rs_e, hf_alpha_e, hf_beta_e = xc_cache.omega_rs, xc_cache.hf_alpha, xc_cache.hf_beta

        def _eager_single(ra: jax.Array, rb: jax.Array) -> tuple[jax.Array, jax.Array]:
            if not open_shell:
                _, v_raw = eval_block_closed(
                    True, False, False, ra.astype(xc_dtype), phi4, hess1, hess2, weights,
                    omega_rs=omega_rs_e, hf_alpha=hf_alpha_e, hf_beta=hf_beta_e,
                )
                v = 0.5 * (v_raw + v_raw.T)
                return v, jnp.zeros_like(v)
            _, vab = eval_block_open(
                True, False, False, ra.astype(xc_dtype), rb.astype(xc_dtype), phi4, hess1, hess2, weights,
                omega_rs=omega_rs_e, hf_alpha=hf_alpha_e, hf_beta=hf_beta_e,
            )
            va = 0.5 * (vab[:, :m] + vab[:, :m].T)
            vb = 0.5 * (vab[:, m:] + vab[:, m:].T)
            return va, vb

        return _eager_single

    def _general_xc(ra: jax.Array, rb: jax.Array) -> tuple[jax.Array, jax.Array]:
        if not open_shell:
            _, va = evaluate_xc_closed(xc_cache, ra, need_fock=True, need_energy=False)
            assert va is not None
            return va, jnp.zeros_like(va)
        _, va, vb = evaluate_xc_open(xc_cache, ra, rb, need_fock=True, need_energy=False)
        assert va is not None and vb is not None
        return va, vb

    return _general_xc


def build_fock_mo_exact(
    sys: TDDFTSystem,
    rho_mo_a: jax.Array,
    rho_mo_b: jax.Array,
    e_vec: jax.Array,
    xc_fn: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    *,
    fusable_small: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Build exact Kohn-Sham Fock matrix `(F_mo_a, F_mo_b)` in the MO eigenbasis."""
    ra_ao = sys.c_mo_a @ jnp.real(rho_mo_a) @ sys.c_mo_a.T
    if sys.open_shell:
        rb_ao = sys.c_mo_b @ jnp.real(rho_mo_b) @ sys.c_mo_b.T
        p_pack = pack_real_density_jnp(ra_ao + rb_ao, sys.iu, sys.ju)
    else:
        rb_ao = jnp.zeros_like(ra_ao)
        p_pack = pack_real_density_jnp(ra_ao, sys.iu, sys.ju)

    _, f_hj_pack = solve_j_fast_td(
        p_pack, sys.c_full, sys.coulomb, sys.h_tot_packed, fusable_small, need_energy=False
    )
    f_base_ao = unpack_op_jnp(f_hj_pack, sys.iu, sys.ju, sys.m)
    vxc_a, vxc_b = xc_fn(ra_ao, rb_ao)

    # External dipole coupling `+E(t) . D` (exact LIO convention in tddft.py:540)
    v_ext_ao = jnp.einsum("d,dij->ij", e_vec, sys.dip_dense_ao)
    f_ao_a: jax.Array = f_base_ao + vxc_a + v_ext_ao

    # Exact complex Hermitian hybrid / range-separated RI-K exchange (acts on BOTH Re & Im of rho!)
    has_full = (sys.cfg.hf_alpha > 0.0) and (sys.exch_full_fit is not None)
    has_lr = (sys.cfg.hf_beta > 0.0) and (sys.exch_lr_fit is not None)
    if has_full or has_lr:
        spin_sc = 1.0 / float(sys.occ_scale)  # 0.5 for RKS (rho_a = 2 P_a), 1.0 for UKS
        rho_ao_a_c = sys.c_mo_a @ rho_mo_a @ sys.c_mo_a.T
        if has_full:
            assert sys.exch_full_fit is not None
            f_ao_a = f_ao_a - (spin_sc * float(sys.cfg.hf_alpha)) * compute_exchange_ri_k(
                sys.exch_full_fit, rho_s=rho_ao_a_c
            )
        if has_lr:
            assert sys.exch_lr_fit is not None
            f_ao_a = f_ao_a - (spin_sc * float(sys.cfg.hf_beta)) * compute_exchange_ri_k(
                sys.exch_lr_fit, rho_s=rho_ao_a_c
            )
        f_mo_a = sys.c_mo_a.T @ f_ao_a @ sys.c_mo_a
        f_mo_a = 0.5 * (f_mo_a + jnp.conj(f_mo_a.T))
        if not sys.open_shell:
            return f_mo_a, jnp.zeros_like(f_mo_a)
        f_ao_b: jax.Array = f_base_ao + vxc_b + v_ext_ao
        rho_ao_b_c = sys.c_mo_b @ rho_mo_b @ sys.c_mo_b.T
        if has_full:
            assert sys.exch_full_fit is not None
            f_ao_b = f_ao_b - (spin_sc * float(sys.cfg.hf_alpha)) * compute_exchange_ri_k(
                sys.exch_full_fit, rho_s=rho_ao_b_c
            )
        if has_lr:
            assert sys.exch_lr_fit is not None
            f_ao_b = f_ao_b - (spin_sc * float(sys.cfg.hf_beta)) * compute_exchange_ri_k(
                sys.exch_lr_fit, rho_s=rho_ao_b_c
            )
        f_mo_b = sys.c_mo_b.T @ f_ao_b @ sys.c_mo_b
        f_mo_b = 0.5 * (f_mo_b + jnp.conj(f_mo_b.T))
        return f_mo_a, f_mo_b

    f_mo_a = sys.c_mo_a.T @ f_ao_a @ sys.c_mo_a
    f_mo_a = 0.5 * (f_mo_a + f_mo_a.T)

    if sys.open_shell:
        f_ao_b = f_base_ao + vxc_b + v_ext_ao
        f_mo_b = sys.c_mo_b.T @ f_ao_b @ sys.c_mo_b
        f_mo_b = 0.5 * (f_mo_b + f_mo_b.T)
    else:
        f_mo_b = jnp.zeros_like(f_mo_a)
    return f_mo_a, f_mo_b


def propagate_exact_tddft(
    sys: TDDFTSystem,
    e_series: jax.Array,
    dt_au: float,
    *,
    stride: int = 1,
    n_sq: int | None = None,
    checkpoint: bool = False,
    chunk_size: int = 100,
    return_densities: bool = True,
    e_mid_series: jax.Array | None = None,
) -> dict[str, jax.Array]:
    """Exact 2nd-order unitary midpoint Magnus RT-TDDFT in the MO eigenbasis.

    Uses predictor-corrector unitary Padé `[6/6]` propagation:
      1. Half-step predictor with extrapolated midpoint Fock `F_pred = 1.5*F_n - 0.5*F_{n-1}`
         (or `F_0` on step 0) to estimate `rho(t_n + dt/2)`.
      2. Exact midpoint Fock build `F_mid = F(rho_pred, E(t_n + dt/2))`.
      3. Full unitary step `rho_{n+1} = U_mid rho_n U_mid^H` with `U_mid = exp(i*sign*dt*F_mid)`.

    When `checkpoint=True`, wraps inner chunks of `chunk_size` steps in `jax.checkpoint`
    for O(sqrt(T)) memory reverse-mode differentiation with `jax.grad`!

    Args:
      sys: Prepared `TDDFTSystem`.
      e_series: `(n_steps, 3)` external electric field at `t_n = n * dt_au`.
      dt_au: Fine integration timestep in a.u.
      stride: Record snapshots every `stride` steps (must divide `n_steps` when `stride > 1`).
      n_sq: Padé scaling-and-squaring count (auto-chosen from spectral span if None).
      checkpoint: Enable `jax.checkpoint` across chunks for memory-bounded BPTT.
      chunk_size: Steps per checkpointed chunk (used when `checkpoint=True` or `stride > 1`).
      return_densities: Whether to return full density snapshots `(n_saved, [2,] M, M)`.
      e_mid_series: Optional `(n_steps, 3)` field at midpoints `t_n + 0.5*dt_au`; if None,
        uses midpoint average `0.5 * (E[n] + E[min(n+1, N-1)])`.
    """
    n_steps = int(e_series.shape[0])
    if n_steps % stride != 0:
        raise ValueError(f"n_steps={n_steps} must be divisible by stride={stride}")

    if e_mid_series is None:
        e_next = jnp.concatenate([e_series[1:], e_series[-1:]], axis=0)
        e_mid_series = 0.5 * (e_series + e_next)

    if n_sq is None:
        f_bound = max(float(np.max(np.abs(np.asarray(sys.eps_a)))), 10.0) * 1.25
        if sys.open_shell:
            f_bound = max(f_bound, float(np.max(np.abs(np.asarray(sys.eps_b)))) * 1.25)
        n_sq_val = 0
        while (dt_au * f_bound) / float(1 << n_sq_val) > 0.35:
            n_sq_val += 1
        n_sq = n_sq_val

    xc_fn = make_exact_xc_evaluator(sys, diff_safe=checkpoint)
    fusable_small = sys.m <= 32
    sign = sys.sign
    dt_half = 0.5 * dt_au

    def _one_step(carry, e_pair):
        rho_a, rho_b, f_prev_a, f_prev_b, f_cur_a, f_cur_b, is_first = carry
        _, e_mid = e_pair

        # Predictor Fock at t + dt/2
        f_pred_a = jnp.where(is_first, f_cur_a, 1.5 * f_cur_a - 0.5 * f_prev_a)
        u_pred_a = expm_unitary_ps12(f_pred_a, dt_half, sign=sign, n_sq=max(0, n_sq - 1))
        rho_pred_a = u_pred_a @ rho_a @ jnp.conj(u_pred_a.T)

        if sys.open_shell:
            f_pred_b = jnp.where(is_first, f_cur_b, 1.5 * f_cur_b - 0.5 * f_prev_b)
            u_pred_b = expm_unitary_ps12(f_pred_b, dt_half, sign=sign, n_sq=max(0, n_sq - 1))
            rho_pred_b = u_pred_b @ rho_b @ jnp.conj(u_pred_b.T)
        else:
            rho_pred_b = rho_b

        f_mid_a, f_mid_b = build_fock_mo_exact(
            sys, rho_pred_a, rho_pred_b, e_mid, xc_fn, fusable_small=fusable_small
        )

        # Full unitary step
        u_a = expm_unitary_ps12(f_mid_a, dt_au, sign=sign, n_sq=n_sq)
        next_rho_a = u_a @ rho_a @ jnp.conj(u_a.T)
        if sys.open_shell:
            u_b = expm_unitary_ps12(f_mid_b, dt_au, sign=sign, n_sq=n_sq)
            next_rho_b = u_b @ rho_b @ jnp.conj(u_b.T)
        else:
            next_rho_b = rho_b

        new_carry = (next_rho_a, next_rho_b, f_cur_a, f_cur_b, f_mid_a, f_mid_b, jnp.asarray(False))
        return new_carry, None

    has_hyb_exch = (
        (sys.cfg.hf_alpha > 0.0 and sys.exch_full_fit is not None)
        or (sys.cfg.hf_beta > 0.0 and sys.exch_lr_fit is not None)
    )
    f0_init_a = sys.f0_mo_a.astype(jnp.complex128) if has_hyb_exch else sys.f0_mo_a
    f0_init_b = sys.f0_mo_b.astype(jnp.complex128) if has_hyb_exch else sys.f0_mo_b

    init_carry = (
        sys.rho0_mo_a,
        sys.rho0_mo_b,
        f0_init_a,
        f0_init_b,
        f0_init_a,
        f0_init_b,
        jnp.asarray(True),
    )

    n_saved = n_steps // stride
    e_blk = e_series.reshape((n_saved, stride, 3))
    em_blk = e_mid_series.reshape((n_saved, stride, 3))

    def _run_stride_block(carry, block_inputs):
        eb, emb = block_inputs
        new_carry, _ = jax.lax.scan(_one_step, carry, (eb, emb))
        ra, rb = new_carry[0], new_carry[1]
        dip = dipole_from_mo_density(
            ra, rb if sys.open_shell else None,
            sys.dip_mo_a, sys.dip_mo_b if sys.open_shell else None,
            sys.u_nuc, sys.dip_factor, sys.open_shell,
        )
        if return_densities:
            rho_out = jnp.stack([ra, rb], axis=0) if sys.open_shell else ra
            return new_carry, (dip, rho_out)
        return new_carry, dip

    step_fn = jax.checkpoint(_run_stride_block) if checkpoint else _run_stride_block

    if checkpoint and stride == 1 and n_saved > chunk_size and (n_saved % chunk_size == 0):
        # Hierarchical 2-level checkpointing for long stride=1 trajectories (e.g., QOC)
        n_chunks = n_saved // chunk_size
        e_ch = e_blk.reshape((n_chunks, chunk_size, 1, 3))
        em_ch = em_blk.reshape((n_chunks, chunk_size, 1, 3))

        @jax.checkpoint
        def _run_chunk(carry, ch_in):
            return jax.lax.scan(_run_stride_block, carry, ch_in)

        final_carry, outs = jax.lax.scan(_run_chunk, init_carry, (e_ch, em_ch))
        if return_densities:
            dips = outs[0].reshape((n_saved, 3))
            rhos = outs[1].reshape((n_saved,) + outs[1].shape[2:])
        else:
            dips = outs.reshape((n_saved, 3))
            rhos = None
    else:
        final_carry, outs = jax.lax.scan(step_fn, init_carry, (e_blk, em_blk))
        if return_densities:
            dips, rhos = outs
        else:
            dips, rhos = outs, None

    dip_all = jnp.concatenate([sys.dip0_debye[None, :], dips], axis=0)
    res: dict[str, jax.Array] = {
        "dipoles": dip_all,
        "final_rho_a": final_carry[0],
        "final_rho_b": final_carry[1],
    }
    if return_densities and rhos is not None:
        rho0 = jnp.stack([sys.rho0_mo_a, sys.rho0_mo_b], axis=0) if sys.open_shell else sys.rho0_mo_a
        res["rhos"] = jnp.concatenate([rho0[None, ...], rhos], axis=0)
    return res


def propagate_ipa(
    sys: TDDFTSystem,
    v_ext_seq_a: jax.Array,
    dt_macro: float,
    *,
    v_ext_seq_b: jax.Array | None = None,
    n_sq: int = 2,
) -> dict[str, jax.Array]:
    """Control Baseline 1: Independent-Particle Approximation (IPA, zero Hartree-XC response).

    Uses exact interaction-picture free propagator `U0(dT/2)` + exact Filon external field
    `V_ext(t_n, dT)` with `Delta F_Hxc == 0`. Quantifies pure non-interacting accuracy so we
    can rigorously prove our neural generator learns true many-body electron-electron screening!
    """
    half_phase_a = make_free_phase_matrix(sys.eps_a, 0.5 * dt_macro, sign=sys.sign)
    half_phase_b = (
        make_free_phase_matrix(sys.eps_b, 0.5 * dt_macro, sign=sys.sign) if sys.open_shell else half_phase_a
    )
    if v_ext_seq_b is None:
        v_ext_seq_b = v_ext_seq_a

    def _ipa_step(carry, v_pair):
        rho_a, rho_b = carry
        va, vb = v_pair

        ra_mid = apply_free_rotation(rho_a, half_phase_a)
        ua = expm_unitary_pade6(va, dt_macro, sign=sys.sign, n_sq=n_sq)
        ra_next = apply_free_rotation(ua @ ra_mid @ jnp.conj(ua.T), half_phase_a)

        if sys.open_shell:
            rb_mid = apply_free_rotation(rho_b, half_phase_b)
            ub = expm_unitary_pade6(vb, dt_macro, sign=sys.sign, n_sq=n_sq)
            rb_next = apply_free_rotation(ub @ rb_mid @ jnp.conj(ub.T), half_phase_b)
            rho_out = jnp.stack([ra_next, rb_next], axis=0)
        else:
            rb_next = rho_b
            rho_out = ra_next

        dip = dipole_from_mo_density(
            ra_next, rb_next if sys.open_shell else None,
            sys.dip_mo_a, sys.dip_mo_b if sys.open_shell else None,
            sys.u_nuc, sys.dip_factor, sys.open_shell,
        )
        return (ra_next, rb_next), (dip, rho_out)

    (final_a, final_b), (dips, rhos) = jax.lax.scan(
        _ipa_step, (sys.rho0_mo_a, sys.rho0_mo_b), (v_ext_seq_a, v_ext_seq_b)
    )
    rho0 = jnp.stack([sys.rho0_mo_a, sys.rho0_mo_b], axis=0) if sys.open_shell else sys.rho0_mo_a
    return {
        "dipoles": jnp.concatenate([sys.dip0_debye[None, :], dips], axis=0),
        "rhos": jnp.concatenate([rho0[None, ...], rhos], axis=0),
        "final_rho_a": final_a,
        "final_rho_b": final_b,
    }


def propagate_naive_macro_magnus(
    sys: TDDFTSystem,
    pulse: PulseParams,
    n_macro: int,
    dt_macro: float,
) -> dict[str, jax.Array]:
    """Control Baseline 2: Classical exact `lio_jax` Magnus directly at large macro-step `dt_macro`."""
    t_grid = jnp.arange(n_macro, dtype=jnp.float64) * dt_macro
    t_mid = t_grid + 0.5 * dt_macro
    e_series = eval_pulse_waveform(pulse, t_grid)
    e_mid_series = eval_pulse_waveform(pulse, t_mid)
    return propagate_exact_tddft(
        sys, e_series, dt_macro, stride=1, checkpoint=False, return_densities=True, e_mid_series=e_mid_series
    )
