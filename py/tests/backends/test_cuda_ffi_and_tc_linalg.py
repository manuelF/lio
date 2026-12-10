"""Unit & parity tests for CUDA FFI kernels (point charges, 1e/2c) and Ozaki-II Tensor-Core linalg."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

from lio_jax.backends import cuda_ffi as cuda_ffi_mod
from lio_jax.backends.cuda_ffi import (
    cuda_ffi_available,
    eval_1e_cuda,
    eval_pc_grad_cuda,
    eval_pc_moments_cuda,
)
from lio_jax.backends.tc_linalg import tc_eigh_occupied_f64_gpu, tc_matmul_f64_jit
from lio_jax.core.basis import load_basis_sets
from lio_jax.core.constants import BOHR
from lio_jax.integrals import (
    build_screened_ao_pairs_cuda,
    cho_factor_blocked_gpu,
    cho_factor_blocked_gpu_resident,
    compute_one_electron_integrals,
    compute_two_center_metric_np,
)
from lio_jax.integrals.hermite import TUV_LIST_L4, TUV_LIST_L5, hermite_r_3d_np

ANG_TO_BOHR = 1.0 / BOHR


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI library not available")
def test_decoupled_pc_moments_and_grad_cuda() -> None:
    """Single-launch CUDA FFI point-charge moments (R_35) and gradients (R_56, grad_rc) match FP64 CPU."""
    rng = np.random.default_rng(123)
    n_p, n_c = 137, 523
    p_pos = rng.normal(0.0, 2.0, (n_p, 3))
    p_exp = rng.uniform(0.25, 4.5, (n_p,))
    l_ab = rng.integers(0, 5, size=(n_p,), dtype=np.int32)
    rc = rng.normal(0.0, 4.0, (n_c, 3))
    charges = rng.normal(0.0, 0.5, (n_c,))

    q_mult35 = np.zeros((n_p, 35), dtype=np.float64)
    for i in range(n_p):
        n_lo = (int(l_ab[i]) + 1) * (int(l_ab[i]) + 2) * (int(l_ab[i]) + 3) // 6
        q_mult35[i, :n_lo] = rng.normal(0.0, 0.25, size=(n_lo,))

    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]

    r_tab4 = hermite_r_3d_np(4, p_exp[:, None], rx, ry, rz)
    ref_35 = np.zeros((n_p, 35), dtype=np.float64)
    for idx, (t, u, v) in enumerate(TUV_LIST_L4):
        mask = (t + u + v) <= l_ab
        ref_35[mask, idx] = -np.dot(r_tab4[(t, u, v)][mask], charges)

    out_35 = np.asarray(
        eval_pc_moments_cuda(
            jnp.asarray(p_pos), jnp.asarray(p_exp), jnp.asarray(l_ab),
            jnp.asarray(rc), jnp.asarray(charges),
        ),
        dtype=np.float64,
    )
    assert np.max(np.abs(out_35 - ref_35)) / max(1.0, float(np.max(np.abs(ref_35)))) < 5.0e-6

    r_tab5 = hermite_r_3d_np(5, p_exp[:, None], rx, ry, rz)
    ref_56 = np.zeros((n_p, 56), dtype=np.float64)
    for idx, (t, u, v) in enumerate(TUV_LIST_L5):
        mask = (t + u + v) <= (l_ab + 1)
        ref_56[mask, idx] = -np.dot(r_tab5[(t, u, v)][mask], charges)

    gx = np.zeros(n_c, dtype=np.float64)
    gy = np.zeros(n_c, dtype=np.float64)
    gz = np.zeros(n_c, dtype=np.float64)
    for m_idx, (t, u, v) in enumerate(TUV_LIST_L4):
        qm = q_mult35[:, m_idx]
        gx += np.dot(qm, r_tab5[(t + 1, u, v)])
        gy += np.dot(qm, r_tab5[(t, u + 1, v)])
        gz += np.dot(qm, r_tab5[(t, u, v + 1)])
    ref_grc = charges[:, None] * np.stack([gx, gy, gz], axis=-1)

    out_56_j, out_grc_j = eval_pc_grad_cuda(
        jnp.asarray(p_pos), jnp.asarray(p_exp), jnp.asarray(q_mult35), jnp.asarray(l_ab),
        jnp.asarray(rc), jnp.asarray(charges),
    )
    out_56 = np.asarray(out_56_j, dtype=np.float64)
    out_grc = np.asarray(out_grc_j, dtype=np.float64)
    assert np.max(np.abs(out_56 - ref_56)) / max(1.0, float(np.max(np.abs(ref_56)))) < 5.0e-6
    assert np.max(np.abs(out_grc - ref_grc)) / max(1.0, float(np.max(np.abs(ref_grc)))) < 5.0e-6


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI library not available")
def test_eval_1e_and_2c_metric_strip_cuda_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-3 `LioEval1eF64`, `LioEval2cMetricStripF64` (omega=0 & 0.4), and blocked GPU Cholesky match CPU."""
    # 11-atom ethanol+water cluster so aux md >= 256 exercises LioEval2cMetricStripF64!
    iz = np.array([8, 1, 1, 6, 6, 8, 1, 1, 1, 1, 1], dtype=np.int32)
    rqm = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.76, 0.59, 0.0],
            [-0.76, 0.59, 0.0],
            [2.40, 0.15, 0.25],
            [3.88, 0.10, -0.10],
            [4.45, 1.38, -0.30],
            [2.10, 1.12, 0.65],
            [2.15, -0.60, 0.98],
            [4.35, -0.45, 0.72],
            [5.38, 1.30, -0.52],
            [4.12, -0.35, -1.05],
        ],
        dtype=np.float64,
    ) * ANG_TO_BOHR
    rmm = np.array([[6.5, -1.2, 0.8], [-3.8, 2.1, -1.4]], dtype=np.float64) * ANG_TO_BOHR
    pc_mm = np.array([-0.834, 0.417], dtype=np.float64)

    ao_b, aux_b = load_basis_sets(iz, "6-31G*", "DGauss A2 DFT Coulomb Fitting")
    assert aux_b.num_functions >= 256
    m = ao_b.num_functions
    mm = m * (m + 1) // 2

    # 1. Exact LioEval1eF64 parity vs CPU 1e (QM + MM, respecting rmax=16.0 screening)
    with monkeypatch.context() as mp:
        mp.setattr(cuda_ffi_mod, "cuda_ffi_available", lambda: False)
        s_ref, hg_ref, ht_ref = compute_one_electron_integrals(
            ao_b, iz, rqm, rmm=rmm, pc_mm=pc_mm, rmax=16.0, normalize=True
        )
    pairs = build_screened_ao_pairs_cuda(ao_b, rqm, rmax=45.0)
    s_cu, hg_cu, ht_cu = eval_1e_cuda(
        jnp.asarray(rqm, dtype=jnp.float64),
        jnp.asarray(iz, dtype=jnp.float64),
        jnp.asarray(rmm, dtype=jnp.float64),
        jnp.asarray(pc_mm, dtype=jnp.float64),
        *pairs,
        m_funcs=m,
        mm=mm,
        normalize=True,
        rmax=16.0,
    )
    assert np.max(np.abs(np.asarray(s_cu) - s_ref)) < 1.0e-13
    assert np.max(np.abs(np.asarray(hg_cu) - hg_ref)) < 1.0e-12
    assert np.max(np.abs(np.asarray(ht_cu) - ht_ref)) < 1.0e-12

    # 2. Exact LioEval2cMetricStripF64 parity (omega=0.0 and omega=0.4) + Fortran-order blocked GPU Cholesky
    for omega in (0.0, 0.40):
        with monkeypatch.context() as mp:
            mp.setattr(cuda_ffi_mod, "cuda_ffi_available", lambda: False)
            g_ref = compute_two_center_metric_np(aux_b, rqm, normalize=True, omega=omega)
        g_cu = compute_two_center_metric_np(aux_b, rqm, normalize=True, omega=omega)
        assert np.max(np.abs(g_cu - g_ref)) < 1.0e-12

    g_pd = compute_two_center_metric_np(aux_b, rqm, normalize=True, omega=0.0)
    l_blk = cho_factor_blocked_gpu(g_pd, blk=64)
    assert l_blk.flags["F_CONTIGUOUS"]
    l_ref, _ = cho_factor(g_pd, lower=True, check_finite=False)
    rhs = np.linspace(-1.0, 1.0, g_pd.shape[0], dtype=np.float64)
    x_blk = cho_solve((l_blk, True), rhs, check_finite=False)
    x_ref = cho_solve((l_ref, True), rhs, check_finite=False)
    assert np.max(np.abs(x_blk - x_ref)) / max(1.0, float(np.max(np.abs(x_ref)))) < 1.0e-10
    assert np.max(np.abs(g_pd @ x_blk - rhs)) < 1.0e-9


def test_ozaki2_tc_gemm_cholesky_and_eigh_parity() -> None:
    """Wave-4 Ozaki-II INT8 Tensor-Core FP64 GEMM, blocked Cholesky, and polished occupied eigh match exact FP64."""
    rng = np.random.default_rng(2026)

    # 1. Ozaki-II 16-modulus CRT FP64 GEMM (`N=1056` -> M*N*K > 1e9 activates INT8 Tensor-Core path)
    n_mm = 1056
    a_np = rng.standard_normal((n_mm, n_mm)) * (10.0 ** rng.uniform(-2.0, 2.0, size=(n_mm, 1)))
    b_np = rng.standard_normal((n_mm, n_mm)) * (10.0 ** rng.uniform(-2.0, 2.0, size=(1, n_mm)))
    a_j = jnp.asarray(a_np, dtype=jnp.float64)
    b_j = jnp.asarray(b_np, dtype=jnp.float64)
    c_tc = np.asarray(jax.device_get(tc_matmul_f64_jit(a_j, b_j)), dtype=np.float64)
    c_ref = np.asarray(jax.device_get(jnp.matmul(a_j, b_j, precision=jax.lax.Precision.HIGHEST)), dtype=np.float64)
    rel_err = float(np.linalg.norm(c_tc - c_ref) / np.linalg.norm(c_ref))
    assert rel_err < 1.0e-13, f"Ozaki-II rel_err={rel_err:.3e}"

    # 2. Blocked GPU Cholesky (both device-resident and host-tiled paths) via Ozaki-II TRSM/SYRK
    n_ch = 1280
    r_ch = rng.standard_normal((n_ch, n_ch)) / np.sqrt(n_ch)
    spd = r_ch @ r_ch.T + 2.0 * np.eye(n_ch)
    l_res = np.asarray(jax.device_get(cho_factor_blocked_gpu_resident(spd, blk=640)), dtype=np.float64)
    l_ooc = cho_factor_blocked_gpu(spd, blk=640)
    for tag, l_mat in (("resident", l_res), ("ooc", l_ooc)):
        recon_err = float(np.linalg.norm(l_mat @ l_mat.T - spd) / np.linalg.norm(spd))
        assert recon_err < 1.0e-13, f"Cholesky ({tag}) recon_err={recon_err:.3e}"

    # 3. Polished occupied-subspace eigensolver (`ssyevd` + 1-step FP64 Rayleigh-Ritz via Ozaki-II)
    n_eig, nocc = 1024, 96
    h0 = rng.standard_normal((n_eig, n_eig))
    h0 = (h0 + h0.T) / np.sqrt(2.0 * n_eig)
    _, q_orth = np.linalg.eigh(h0)
    w_gapped = np.concatenate([np.linspace(-15.0, -0.35, nocc), np.linspace(-0.28, 6.0, n_eig - nocc)])
    h_gapped = (q_orth * w_gapped[None, :]) @ q_orth.T
    h_j = jnp.asarray(h_gapped, dtype=jnp.float64)

    eo_tc, c_tc_j, res_tc = tc_eigh_occupied_f64_gpu(h_j, nocc)
    w_ref, v_ref = jnp.linalg.eigh(h_j)
    eo_np, c_np, w_np, v_np = (np.asarray(x, dtype=np.float64) for x in jax.device_get((eo_tc, c_tc_j, w_ref, v_ref)))
    assert float(res_tc) < 1.0e-10, f"TC eigh residual too high: {float(res_tc):.3e}"
    assert float(np.max(np.abs(eo_np[:nocc] - w_np[:nocc]))) < 1.0e-12
    p_tc = c_np[:, :nocc] @ c_np[:, :nocc].T
    p_ref = v_np[:, :nocc] @ v_np[:, :nocc].T
    assert float(np.max(np.abs(p_tc - p_ref))) < 1.0e-11

    # 4. Metallic small-gap safety guard triggers fallback (`res_eff >= 1.0`)
    w_metal = np.concatenate([np.linspace(-15.0, -0.30005, nocc), np.linspace(-0.29995, 6.0, n_eig - nocc)])
    h_metal = (q_orth * w_metal[None, :]) @ q_orth.T
    _, _, res_metal = tc_eigh_occupied_f64_gpu(jnp.asarray(h_metal, dtype=jnp.float64), nocc)
    assert float(res_metal) >= 1.0
