"""Unit parity and unitarity tests for Residual Mixed-FP32 C_occ Strang-IP RT-TDDFT."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lio_jax.dynamics.propagators import (
    cocc_residual_to_ao_density_fp32,
    magnus_expm_cossin,
    orthonormalize_cocc_ns_f64,
    strang_ip_cocc_mixed_fp32,
)


def _make_ill_conditioned_f0(
    x_mat: np.ndarray,
    seed: int,
    core_ha: float = -250.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic ground-state F0_on, eigenbasis U, MO basis C0 = X U, and eigenvalues."""
    m = x_mat.shape[0]
    rng = np.random.default_rng(seed)
    q_f, _ = np.linalg.qr(rng.standard_normal((m, m)))
    eps = np.linspace(-2.0, 5.0, m)
    eps[0] = core_ha
    eps[1] = 0.5 * core_ha
    f0_on = (q_f * eps[None, :]) @ q_f.T
    c0 = x_mat @ q_f
    return f0_on, q_f, c0, eps


@pytest.mark.parametrize("open_shell", [False, True])
def test_residual_mixed_fp32_matches_exact_fp64_ill_conditioned_core(open_shell: bool) -> None:
    """Residual Mixed-FP32 C_occ matches exact FP64 Magnus even with cond(S)=1e4 and -250 Ha core."""
    m = 48
    nco_a = 11
    nco_b = 9
    nco_max = max(nco_a, nco_b) if open_shell else nco_a
    dt = 0.004
    n_steps = 80
    rng = np.random.default_rng(42 if not open_shell else 99)

    q_s, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((m, m)))
    s_evals = np.geomspace(1.0e-4, 1.0, m)
    x_np = q_s * (1.0 / np.sqrt(s_evals))[None, :]

    f0_a_np, u_a_np, c0_a_np, eps_a_np = _make_ill_conditioned_f0(x_np, seed=1)
    f0_b_np, u_b_np, c0_b_np, eps_b_np = _make_ill_conditioned_f0(x_np, seed=2)

    # Physically scaled time-dependent perturbation in ON basis (||v_on|| ~ 0.15 Ha,
    # realistic strong laser + Hxc response; transformed via Y^T so AO norm reflects S).
    v_raw = rng.standard_normal((m, m))
    v_on_a = 0.02 * 0.5 * (v_raw + v_raw.T)
    v_on_b = 0.8 * v_on_a
    v_mo_a = u_a_np.T @ v_on_a @ u_a_np
    v_mo_b = u_b_np.T @ v_on_b @ u_b_np

    x_j = jnp.asarray(x_np, dtype=jnp.float64)
    dt_j = jnp.asarray(dt, dtype=jnp.float64)
    dt32 = jnp.float32(dt)

    if not open_shell:
        c_occ0_mo = np.eye(m, nco_a, dtype=np.float64)
        q_on = u_a_np @ c_occ0_mo
        rho_ref = jnp.asarray(2.0 * (q_on @ q_on.T), dtype=jnp.complex128)
        f0_on_j = jnp.asarray(f0_a_np, dtype=jnp.float64)
        v_on_j = jnp.asarray(v_on_a, dtype=jnp.float64)

        c0_32 = jnp.asarray(c0_a_np, dtype=jnp.float32)
        c_occ0_j = jnp.asarray(c_occ0_mo, dtype=jnp.float64)
        c_ao0_32 = jnp.asarray(c0_a_np @ c_occ0_mo, dtype=jnp.float32)
        p0_ao = jnp.asarray(2.0 * ((c0_a_np @ c_occ0_mo) @ (c0_a_np @ c_occ0_mo).T), dtype=jnp.float64)
        eps_j = jnp.asarray(eps_a_np, dtype=jnp.float64)
        eps_occ_j = jnp.asarray(eps_a_np[:nco_a], dtype=jnp.float64)
        ph_half = jnp.exp(+1j * (0.5 * dt) * eps_j)
        ph_col = jnp.exp(-1j * dt * eps_occ_j)
        v_mo32 = jnp.asarray(v_mo_a, dtype=jnp.float32)

        c_re = c_occ0_j
        c_im = jnp.zeros_like(c_occ0_j)
        for step in range(n_steps):
            amp = float(np.sin(0.15 * (step + 1)))
            rho_ref = magnus_expm_cossin(f0_on_j + amp * v_on_j, rho_ref, dt_j, 10, 2, fusable_mm=False)
            c_re, c_im = strang_ip_cocc_mixed_fp32(
                jnp.float32(amp) * v_mo32, c_re, c_im, ph_half, ph_col, dt32, order=6,
            )
            if (step + 1) % 40 == 0:
                c_re, c_im = orthonormalize_cocc_ns_f64(c_re, c_im, nco_a)

        p_ref = np.asarray(x_j @ (jnp.real(rho_ref) @ x_j.T))
        p_mix = np.asarray(cocc_residual_to_ao_density_fp32(c_re, c_im, c_occ0_j, c0_32, c_ao0_32, p0_ao, 2.0))
        c_end = np.asarray(c_re + 1j * c_im)
        gram = c_end.T.conj() @ c_end
        assert np.max(np.abs(gram - np.eye(nco_a))) < 1e-13
        assert abs(2.0 * np.real(np.trace(gram)) - 2 * nco_a) < 1e-12
        rel_err = np.linalg.norm(p_mix - p_ref) / np.linalg.norm(p_ref - np.asarray(p0_ao))
        assert rel_err < 3e-3, f"Closed-shell residual density rel_err={rel_err:.3e}"
    else:
        ca0_raw = np.eye(m, nco_a, dtype=np.float64)
        cb0_raw = np.eye(m, nco_b, dtype=np.float64)
        qa, qb = u_a_np @ ca0_raw, u_b_np @ cb0_raw
        rho_ref = jnp.asarray(np.stack([qa @ qa.T, qb @ qb.T], axis=0), dtype=jnp.complex128)
        f0_on_j = jnp.asarray(np.stack([f0_a_np, f0_b_np], axis=0), dtype=jnp.float64)
        v_on_j = jnp.asarray(np.stack([v_on_a, v_on_b], axis=0), dtype=jnp.float64)

        ca0 = np.pad(ca0_raw, ((0, 0), (0, nco_max - nco_a)))
        cb0 = np.pad(cb0_raw, ((0, 0), (0, nco_max - nco_b)))
        c0_32 = jnp.asarray(np.stack([c0_a_np, c0_b_np], axis=0), dtype=jnp.float32)
        c_occ0_j = jnp.asarray(np.stack([ca0, cb0], axis=0), dtype=jnp.float64)
        c_ao0_32 = jnp.asarray(np.stack([c0_a_np @ ca0, c0_b_np @ cb0], axis=0), dtype=jnp.float32)
        pa0 = (c0_a_np @ ca0) @ (c0_a_np @ ca0).T
        pb0 = (c0_b_np @ cb0) @ (c0_b_np @ cb0).T
        p0_ao = jnp.asarray(np.stack([pa0, pb0], axis=0), dtype=jnp.float64)
        eps_j = jnp.asarray(np.stack([eps_a_np, eps_b_np], axis=0), dtype=jnp.float64)
        eps_occ_a = np.pad(eps_a_np[:nco_a], (0, nco_max - nco_a))
        eps_occ_b = np.pad(eps_b_np[:nco_b], (0, nco_max - nco_b))
        eps_occ_j = jnp.asarray(np.stack([eps_occ_a, eps_occ_b], axis=0), dtype=jnp.float64)
        ph_half = jnp.exp(+1j * (0.5 * dt) * eps_j)
        ph_col = jnp.exp(-1j * dt * eps_occ_j)
        v_mo32 = jnp.asarray(np.stack([v_mo_a, v_mo_b], axis=0), dtype=jnp.float32)

        c_re = c_occ0_j
        c_im = jnp.zeros_like(c_occ0_j)
        for step in range(n_steps):
            amp = float(np.sin(0.15 * (step + 1)))
            rho_ref = magnus_expm_cossin(f0_on_j + amp * v_on_j, rho_ref, dt_j, 10, 2, fusable_mm=False)
            c_re, c_im = strang_ip_cocc_mixed_fp32(
                jnp.float32(amp) * v_mo32, c_re, c_im, ph_half, ph_col, dt32, order=6,
            )
            if (step + 1) % 40 == 0:
                c_re, c_im = orthonormalize_cocc_ns_f64(c_re, c_im, nco_a, nco_b)

        p_ref = np.asarray(jnp.matmul(x_j, jnp.matmul(jnp.real(rho_ref), x_j.T)))
        p_mix = np.asarray(cocc_residual_to_ao_density_fp32(c_re, c_im, c_occ0_j, c0_32, c_ao0_32, p0_ao, 1.0))
        ca_end = np.asarray((c_re[0] + 1j * c_im[0])[:, :nco_a])
        cb_end = np.asarray((c_re[1] + 1j * c_im[1])[:, :nco_b])
        ga, gb = ca_end.T.conj() @ ca_end, cb_end.T.conj() @ cb_end
        assert np.max(np.abs(ga - np.eye(nco_a))) < 1e-13
        assert np.max(np.abs(gb - np.eye(nco_b))) < 1e-13
        # Padded beta columns must remain exact zeros
        assert float(np.max(np.abs(np.asarray(c_re[1, :, nco_b:])))) == 0.0
        assert float(np.max(np.abs(np.asarray(c_im[1, :, nco_b:])))) == 0.0
        rel_err = np.linalg.norm(p_mix - p_ref) / np.linalg.norm(p_ref - np.asarray(p0_ao))
        assert rel_err < 3e-3, f"Open-shell residual density rel_err={rel_err:.3e}"


def test_preconditioned_rij_fp16_matches_exact() -> None:
    """Preconditioned B = G^{-1/2} C FP16 residual RI-J matches exact Dunlap J and E_J."""
    from lio_jax.dynamics.propagators import (
        build_preconditioned_rij_fp16,
        solve_j_fast_td,
        solve_j_residual_fp16_td,
    )
    from lio_jax.integrals.coulomb_ri import CoulombFitData

    rng = np.random.default_rng(123)
    m, md = 24, 48
    mm = m * (m + 1) // 2
    nd, ns = 120, 140
    idx = rng.permutation(mm)
    kk_d = jnp.asarray(idx[:nd], dtype=jnp.int32)
    kk_s = jnp.asarray(idx[nd : nd + ns], dtype=jnp.int32)

    # Construct moderately ill-conditioned SPD metric G (cond = 1e4)
    q, _ = np.linalg.qr(rng.standard_normal((md, md)))
    evals = np.geomspace(1.0e-4, 1.0, md)
    g_mat = (q * evals) @ q.T
    g_inv = (q * (1.0 / evals)) @ q.T
    cool_d = jnp.asarray(rng.standard_normal((md, nd)) * 0.5, dtype=jnp.float64)
    cool_s = jnp.asarray(rng.standard_normal((md, ns)) * 0.1, dtype=jnp.float32)

    coul = CoulombFitData(
        m=m,
        md=md,
        cool_d=cool_d,
        kkind_d=kk_d,
        cool_s=cool_s,
        kkind_s=kk_s,
        g_mat=jnp.asarray(g_mat, dtype=jnp.float64),
        g_inv=jnp.asarray(g_inv, dtype=jnp.float64),
        is_dense_ordered=False,
        use_cholesky_g=False,
    )
    h_tot = jnp.asarray(rng.standard_normal((mm,)), dtype=jnp.float64)
    p0 = jnp.asarray(rng.standard_normal((mm,)) * 0.2, dtype=jnp.float64)
    dp = jnp.asarray(rng.standard_normal((mm,)) * 1.0e-3, dtype=jnp.float64)

    e0, f0 = solve_j_fast_td(p0, None, coul, h_tot, False, need_energy=True)
    e1_ref, f1_ref = solve_j_fast_td(p0 + dp, None, coul, h_tot, False, need_energy=True)
    precond = build_preconditioned_rij_fp16(coul, p0, e0, f0)
    assert precond is not None

    # Exact zero-dP identity
    ez, fz = jax.jit(lambda p: solve_j_residual_fp16_td(p, precond, need_energy=True))(p0)
    assert float(jnp.max(jnp.abs(fz - f0))) == 0.0
    assert abs(float(ez - e0)) == 0.0

    # Perturbed dJ and E_J accuracy without G^{-1} amplification
    e1_fp16, f1_fp16 = jax.jit(lambda p: solve_j_residual_fp16_td(p, precond, need_energy=True))(p0 + dp)
    dj_ref = f1_ref - f0
    dj_fp16 = f1_fp16 - f0
    rel_dj = float(jnp.linalg.norm(dj_fp16 - dj_ref) / jnp.linalg.norm(dj_ref))
    rel_de = abs(float((e1_fp16 - e0) - (e1_ref - e0))) / abs(float(e1_ref - e0))
    assert rel_dj < 1.5e-3, f"Preconditioned FP16 RI-J rel_dj={rel_dj:.3e}"
    assert rel_de < 1.5e-3, f"Preconditioned FP16 RI-J rel_de={rel_de:.3e}"
