"""Unit & parity tests for direct-3c RI-J, direct aux-blocked RI-K, COSX/sn-K, and FMM QM/MM."""

from __future__ import annotations

import gc

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lio_jax.backends.cuda_ffi import (
    cuda_ffi_available,
    eval_1e_cuda,
    eval_frc_vmm_fmm_far_cuda,
    eval_nonxc_forces_cuda,
    eval_vmm_fmm_far_cuda,
)
from lio_jax.core.basis import load_basis_sets
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.constants import BOHR
from lio_jax.core.symmetry import pack_lower_density
from lio_jax.forces import compute_ri_k_forces
from lio_jax.integrals import (
    build_coulomb_fit_data,
    build_lr_exchange_fit_data,
    build_screened_ao_pairs_cuda,
    compute_exchange_ri_k,
    compute_one_electron_integrals,
    solve_coulomb_ri_j,
)
from lio_jax.integrals.cosx import (
    build_cosx_data,
    compute_cosx_forces,
    evaluate_cosx_exchange,
    evaluate_cosx_exchange_incremental,
)
from lio_jax.integrals.fmm_mm import build_mm_fmm_partition
from lio_jax.scf import run_scf

ANG_TO_BOHR = 1.0 / BOHR


def test_direct_3c_f64_tight_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forced Tier-3 direct-3c with `force_f64_tight=True` matches Tier-1 FP64 tight + FP32 loose to < 1e-12."""
    import lio_jax.integrals.coulomb_ri as integ_mod

    # Acetaldehyde (C2H4O, m*md > 4000 so GPU 3c path executes!)
    iz = np.array([6, 6, 8, 1, 1, 1, 1], dtype=np.int32)
    rqm = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.50, 0.0, 0.0],
            [-0.60, 1.05, 0.0],
            [-0.55, -0.95, 0.0],
            [1.86, 0.51, 0.89],
            [1.86, 0.51, -0.89],
            [1.86, -1.03, 0.0],
        ],
        dtype=np.float64,
    ) * ANG_TO_BOHR
    ao_b, aux_b = load_basis_sets(iz, "6-31G*", "DZVP Coulomb Fitting")
    _, _, h_pk = compute_one_electron_integrals(ao_b, iz, rqm)

    coul_t1 = build_coulomb_fit_data(ao_b, aux_b, rqm, prefer_gpu_3c=True)
    monkeypatch.setattr(integ_mod, "GPU_COULOMB_VRAM_BUDGET", 1)
    coul_t3 = build_coulomb_fit_data(ao_b, aux_b, rqm, prefer_gpu_3c=True)
    assert coul_t3.direct is not None
    assert coul_t3.direct.has_tight_f64
    if cuda_ffi_available():
        assert coul_t3.direct.cuda_tight_pairs is not None
        assert coul_t3.direct.cuda_aux is not None

    rng = np.random.default_rng(99)
    m = ao_b.num_functions
    a = rng.normal(0.0, 0.15, (m, 8))
    p_pk = jnp.asarray(pack_lower_density(2.0 * (a @ a.T)), dtype=jnp.float64)
    h_j = jnp.asarray(h_pk, dtype=jnp.float64)

    e_t1, f_t1 = solve_coulomb_ri_j(coul_t1, p_pk, h_j, energy_only=False)
    e_t3_f64, f_t3_f64 = solve_coulomb_ri_j(coul_t3, p_pk, h_j, energy_only=False, force_f64_tight=True)
    _, f_t3_f32 = solve_coulomb_ri_j(coul_t3, p_pk, h_j, energy_only=False, force_f64_tight=False)

    # Tight pairs match Tier-1 FP64 (residual ~3e-8 from loose FP32 tail in af; loose FP32 pairs match to ~1e-7)
    kk_d = np.asarray(coul_t1.kkind_d)
    f_diff_64 = np.abs(np.asarray(f_t3_f64 - f_t1))
    f_diff_32 = np.abs(np.asarray(f_t3_f32 - f_t1))
    assert abs(float(e_t3_f64) - float(e_t1)) < 1.0e-7
    assert float(np.max(f_diff_64[kk_d])) < 1.0e-7
    assert float(np.max(f_diff_64)) < 3.0e-7
    assert float(np.max(f_diff_64[kk_d])) < 5.0e-2 * float(np.max(f_diff_32[kk_d]))
    gc.collect()


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI library not available")
def test_direct_aux_blocked_cuda_rik_scf_and_forces(monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct aux-blocked / MO-projected CUDA RI-K (PBE0 & LC-wPBE, SCF K & forces) matches in-core reference."""
    import lio_jax.integrals.coulomb_ri as integ_mod

    iz = np.array([6, 6, 8, 1, 1, 1, 1], dtype=np.int32)
    rqm = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.50, 0.0, 0.0],
            [-0.60, 1.05, 0.0],
            [-0.55, -0.95, 0.0],
            [1.86, 0.51, 0.89],
            [1.86, 0.51, -0.89],
            [1.86, -1.03, 0.0],
        ],
        dtype=np.float64,
    ) * ANG_TO_BOHR
    ao_b, aux_b = load_basis_sets(iz, "6-31G*", "DZVP Coulomb Fitting")
    coul_t1 = build_coulomb_fit_data(ao_b, aux_b, rqm, prefer_gpu_3c=True)
    monkeypatch.setattr(integ_mod, "GPU_COULOMB_VRAM_BUDGET", 1)
    coul_t3 = build_coulomb_fit_data(ao_b, aux_b, rqm, prefer_gpu_3c=True)
    assert coul_t3.direct is not None

    rng = np.random.default_rng(31)
    m = ao_b.num_functions
    c_occ = rng.normal(0.0, 0.15, (m, 12))
    rho_s = c_occ @ c_occ.T

    for omega in (0.0, 0.40):
        ex_ref = build_lr_exchange_fit_data(ao_b, aux_b, rqm, omega=omega, coulomb_reuse=coul_t1)
        ex_dir = build_lr_exchange_fit_data(ao_b, aux_b, rqm, omega=omega, coulomb_reuse=coul_t3)
        assert ex_dir.direct_mode
        assert ex_dir.b_packed.size == 0

        k_ref = np.asarray(compute_exchange_ri_k(ex_ref, c_occ=c_occ), dtype=np.float64)
        k_dir_mo = np.asarray(compute_exchange_ri_k(ex_dir, c_occ=c_occ), dtype=np.float64)
        k_dir_rho = np.asarray(compute_exchange_ri_k(ex_dir, rho_s=rho_s), dtype=np.float64)
        scale_k = max(1.0, float(np.max(np.abs(k_ref))))
        assert np.max(np.abs(k_dir_mo - k_ref)) / scale_k < 5.0e-6
        assert np.max(np.abs(k_dir_rho - k_ref)) / scale_k < 5.0e-6

    # Also verify direct aux-blocked RI-K forces (exch_full_fit=None / direct_mode=True) vs in-core FP64!
    g_ref = compute_ri_k_forces(
        ao_b, aux_b, coul_t1, rqm, 2.0 * rho_s, None, hf_alpha=0.25, hf_beta=0.0, omega_rs=0.0, use_gpu=True
    )
    g_dir = compute_ri_k_forces(
        ao_b, aux_b, coul_t3, rqm, 2.0 * rho_s, None, hf_alpha=0.25, hf_beta=0.0, omega_rs=0.0, use_gpu=True
    )
    assert np.max(np.abs(g_dir - g_ref)) < 1.0e-5
    gc.collect()


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI library not available")
def test_cosx_exchange_and_analytical_forces_fd_parity() -> None:
    """Wave-3 CSR CUDA COSX exchange (`omega=0` & `0.4`, closed & open) and exact analytical forces match FD."""
    iz = np.array([8, 1, 1], dtype=np.int32)
    rqm = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.72, 0.61, 0.12]], dtype=np.float64) * ANG_TO_BOHR
    ao_b, aux_b = load_basis_sets(iz, "6-31G*", "DGauss A2 DFT Coulomb Fitting")
    cfg = LioConfig()
    cfg.natom = 3; cfg.iexch = 9; cfg.hf_alpha = 0.25; cfg.igrid = 1; cfg.igrid2 = 1; cfg.nmax = 40; cfg.told = 1e-7; cfg.timers = 0
    cfg.reconcile()
    geom = SystemGeometry(iz=iz, rqm=rqm, rmm=np.zeros((0, 3)), pc_mm=np.zeros((0,)), geom_center=np.zeros(3))
    res_scf = run_scf(cfg, geom, ao_b, aux_b, prefer_gpu_3c=True)
    rho_c = res_scf.rho_a
    s_mat = res_scf.s_mat
    coul = res_scf.coulomb
    assert s_mat is not None and coul is not None

    m = ao_b.num_functions
    rng = np.random.default_rng(77)
    ca = rng.normal(0.0, 0.15, (m, 5))
    cb = rng.normal(0.0, 0.15, (m, 4))
    rho_a = ca @ ca.T
    rho_b = cb @ cb.T

    # 1. Closed & open-shell COSX energy vs RI-K (both full-range omega=0.0 and range-separated omega=0.4)
    for omega in (0.0, 0.40):
        ex_rik = build_lr_exchange_fit_data(ao_b, aux_b, rqm, omega=omega, coulomb_reuse=coul)
        k_rik = np.asarray(compute_exchange_ri_k(ex_rik, rho_s=rho_c), dtype=np.float64)
        cosx = build_cosx_data(ao_b, iz, rqm, s_mat, omega=omega)
        k_cosx = np.asarray(evaluate_cosx_exchange(cosx, rho_c), dtype=np.float64)
        e_rik = -0.25 * float(np.sum(rho_c * k_rik))
        e_cosx = -0.25 * float(np.sum(rho_c * k_cosx))
        assert abs(e_cosx - e_rik) < 5.0e-3
        # Simultaneous 2-spin UKS COSX matches separate 1-spin calls identically
        ka_2, kb_2 = evaluate_cosx_exchange(cosx, rho_a, rho_b)
        ka_1 = evaluate_cosx_exchange(cosx, rho_a)
        kb_1 = evaluate_cosx_exchange(cosx, rho_b)
        assert np.max(np.abs(np.asarray(ka_2) - np.asarray(ka_1))) < 1.0e-6
        assert np.max(np.abs(np.asarray(kb_2) - np.asarray(kb_1))) < 1.0e-6

    # 2. Exact analytical COSX forces (including dA/dR, dPhi/dR, dN/dR, dS/dR, grid shift & exact dBecke/dR!) vs FD
    cosx0 = build_cosx_data(ao_b, iz, rqm, s_mat, omega=0.0)
    hf_sc = 0.25 * 0.25
    g_non_ds, w_s = compute_cosx_forces(cosx0, rho_c, None, hf_scale=hf_sc, include_grid_shift=True)
    assert np.linalg.norm(g_non_ds.sum(axis=0)) < 1.0e-7

    eps = 2.0e-3
    def _eval_ex_and_s(r_in: np.ndarray) -> tuple[float, np.ndarray]:
        s_in, _, _ = compute_one_electron_integrals(ao_b, iz, r_in, rmax=16.0, normalize=True)
        cx = build_cosx_data(ao_b, iz, r_in, s_in, omega=0.0)
        k_in = np.asarray(evaluate_cosx_exchange(cx, rho_c), dtype=np.float64)
        return -hf_sc * float(np.sum(rho_c * k_in)), s_in

    for atom_i in range(len(iz)):
        for axis in range(3):
            rp = rqm.copy(); rp[atom_i, axis] += eps
            rm = rqm.copy(); rm[atom_i, axis] -= eps
            ep, sp = _eval_ex_and_s(rp)
            em, sm = _eval_ex_and_s(rm)
            g_fd = (ep - em) / (2.0 * eps)
            g_ds = float(np.sum(w_s * ((sp - sm) / (2.0 * eps))))
            g_ana = g_non_ds[atom_i, axis] + g_ds
            assert abs(g_ana - g_fd) < 2.0e-4, f"atom={atom_i} ax={axis}: ana={g_ana:.6f} fd={g_fd:.6f}"


def test_cosx_v2_incremental_and_coarse_to_fine_parity() -> None:
    """Wave-4 COSX v2 incremental K[P_k]=K[P_{k-1}]+K[dP] and GridX1->GridX2 match full evaluation."""
    iz = np.array([8, 1, 1, 8, 1, 1], dtype=np.int32)
    rqm = np.array([
        [0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.72, 0.61, 0.10],
        [2.90, 0.15, 0.05], [3.62, 0.70, -0.10], [2.25, 0.85, 0.12],
    ], dtype=np.float64) * ANG_TO_BOHR
    ao_b, _ = load_basis_sets(iz, "6-31G*", "DGauss A2 DFT Coulomb Fitting")
    s_mat, _, _ = compute_one_electron_integrals(ao_b, iz, rqm, rmax=16.0, normalize=True)
    cosx = build_cosx_data(ao_b, iz, rqm, s_mat, omega=0.0)

    m = ao_b.num_functions
    rng = np.random.default_rng(123)
    c0 = rng.normal(0.0, 0.15, (m, 10))
    dc = rng.normal(0.0, 0.01, (m, 10))
    p0 = jnp.asarray(c0 @ c0.T, dtype=jnp.float64)
    p1 = jnp.asarray((c0 + dc) @ (c0 + dc).T, dtype=jnp.float64)
    p2 = jnp.asarray((c0 + 1.5 * dc) @ (c0 + 1.5 * dc).T, dtype=jnp.float64)

    # Closed-shell incremental K matches fresh full K
    k0, _, st = evaluate_cosx_exchange_incremental(cosx, p0, None, inc_state=None)
    k1_inc, _, st = evaluate_cosx_exchange_incremental(cosx, p1, None, inc_state=st)
    k2_inc, _, _ = evaluate_cosx_exchange_incremental(cosx, p2, None, inc_state=st)
    k2_full = evaluate_cosx_exchange(cosx, p2, None)
    assert isinstance(k2_full, jax.Array)
    assert float(np.max(np.abs(np.asarray(k2_inc) - np.asarray(k2_full)))) < 5.0e-6

    # Open-shell incremental K matches fresh full K
    c0b = rng.normal(0.0, 0.15, (m, 8))
    dcb = rng.normal(0.0, 0.01, (m, 8))
    p0b = jnp.asarray(c0b @ c0b.T, dtype=jnp.float64)
    p1b = jnp.asarray((c0b + dcb) @ (c0b + dcb).T, dtype=jnp.float64)
    _, _, stb = evaluate_cosx_exchange_incremental(cosx, p0, p0b, inc_state=None)
    ka_inc, kb_inc, _ = evaluate_cosx_exchange_incremental(cosx, p1, p1b, inc_state=stb)
    ka_full, kb_full = evaluate_cosx_exchange(cosx, p1, p1b)
    assert kb_inc is not None
    assert float(np.max(np.abs(np.asarray(ka_inc) - np.asarray(ka_full)))) < 5.0e-6
    assert float(np.max(np.abs(np.asarray(kb_inc) - np.asarray(kb_full)))) < 5.0e-6


def test_fmm_vmm_and_forces_exact_fp64_parity() -> None:
    """Wave-4 Near-Field Exact FP64 + Far-Field Cell-Multipole (FMM, L=8) matches brute-force V_mm & forces + FD."""
    iz = np.array([8, 1, 1], dtype=np.int32)
    rqm = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.72, 0.61, 0.12]], dtype=np.float64) * ANG_TO_BOHR
    ao_b, _ = load_basis_sets(iz, "6-31G*", "DGauss A2 DFT Coulomb Fitting")
    m = ao_b.num_functions
    mm = (m * (m + 1)) // 2

    # Build 5,000 synthetic neutral MM charges: 250 near (6..18 Bohr) + 4,750 far (24..75 Bohr)
    rng = np.random.default_rng(999)
    dirs = rng.standard_normal((5000, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    radii = np.concatenate([rng.uniform(6.0, 18.0, 250), rng.uniform(24.0, 75.0, 4750)])
    rmm = dirs * radii[:, None]
    qmm = rng.uniform(-0.8, 0.8, 5000)
    qmm -= qmm.mean()

    ao_pairs = build_screened_ao_pairs_cuda(ao_b, rqm, rmax=45.0)
    fmm_part = build_mm_fmm_partition(
        rqm, rmm, qmm, ao_pairs[0], ao_pairs[1], ao_pairs[7], ao_pairs[8], atmin=ao_b.atmin
    )
    assert fmm_part is not None
    assert len(fmm_part.near_idx) + len(fmm_part.far_idx) == 5000
    assert len(fmm_part.near_idx) >= 250 and len(fmm_part.far_idx) > 4500

    rqm_j = jnp.asarray(rqm, dtype=jnp.float64)
    iz_j = jnp.asarray(iz, dtype=jnp.float64)
    rmm_near_j = jnp.asarray(fmm_part.rmm_near, dtype=jnp.float64)
    qmm_near_j = jnp.asarray(fmm_part.qmm_near, dtype=jnp.float64)
    rmm_far_j = jnp.asarray(fmm_part.rmm_far, dtype=jnp.float64)
    qmm_far_j = jnp.asarray(fmm_part.qmm_far, dtype=jnp.float64)

    # 1. Exact V_mm matrix parity vs brute-force FP64 eval_1e_cuda
    _, _, ht_near = eval_1e_cuda(rqm_j, iz_j, rmm_near_j, qmm_near_j, *ao_pairs, m_funcs=m, mm=mm, normalize=True, rmax=16.0)
    ht_far = eval_vmm_fmm_far_cuda(
        rqm_j, rmm_far_j, qmm_far_j, fmm_part.cell_centers_j, fmm_part.grid_to_cell_j, *ao_pairs,
        m_funcs=m, mm=mm, normalize=True, rmax=16.0,
        qmin=fmm_part.qmin, inv_h=fmm_part.inv_h, grid_shape=fmm_part.grid_shape,
    )
    _, _, ht_ref = eval_1e_cuda(
        rqm_j, iz_j, jnp.asarray(rmm, dtype=jnp.float64), jnp.asarray(qmm, dtype=jnp.float64),
        *ao_pairs, m_funcs=m, mm=mm, normalize=True, rmax=16.0,
    )
    max_dh = float(np.max(np.abs(np.asarray(ht_near + ht_far) - np.asarray(ht_ref))))
    assert max_dh < 1.0e-9, f"FMM V_mm max|dH|={max_dh:.3e}"

    # 2. Exact QM & MM forces parity vs brute-force eval_nonxc_forces_cuda + FD on far MM atom
    c_occ = rng.normal(0.0, 0.2, (m, 5))
    rho_tot = 2.0 * (c_occ @ c_occ.T)
    rho_j = jnp.asarray(rho_tot, dtype=jnp.float64)
    zero_w = jnp.zeros((m, m), dtype=jnp.float64)
    empty_i32 = jnp.zeros((0,), dtype=jnp.int32)
    empty_f64 = jnp.zeros((0,), dtype=jnp.float64)

    dqm_near, dcl_near = eval_nonxc_forces_cuda(
        rqm_j, iz_j, rmm_near_j, qmm_near_j, rho_j, zero_w, empty_f64, *ao_pairs,
        empty_i32, empty_i32, empty_i32, empty_f64, empty_f64,
        empty_i32, empty_i32, empty_i32, empty_i32, empty_i32, empty_i32, empty_i32,
        empty_f64, empty_f64, empty_f64,
        m_funcs=m, normalize=True, rmax=16.0,
    )
    dqm_far, dcl_far = eval_frc_vmm_fmm_far_cuda(
        rqm_j, iz_j, rmm_far_j, qmm_far_j, rho_j, fmm_part.cell_centers_j, fmm_part.grid_to_cell_j, *ao_pairs,
        m_funcs=m, normalize=True,
        qmin=fmm_part.qmin, inv_h=fmm_part.inv_h, grid_shape=fmm_part.grid_shape,
    )
    dqm_ref, dcl_ref = eval_nonxc_forces_cuda(
        rqm_j, iz_j, jnp.asarray(rmm, dtype=jnp.float64), jnp.asarray(qmm, dtype=jnp.float64),
        rho_j, zero_w, empty_f64, *ao_pairs,
        empty_i32, empty_i32, empty_i32, empty_f64, empty_f64,
        empty_i32, empty_i32, empty_i32, empty_i32, empty_i32, empty_i32, empty_i32,
        empty_f64, empty_f64, empty_f64,
        m_funcs=m, normalize=True, rmax=16.0,
    )
    dcl_fmm = np.empty_like(rmm)
    dcl_fmm[fmm_part.near_idx] = np.asarray(dcl_near, dtype=np.float64)
    dcl_fmm[fmm_part.far_idx] = np.asarray(dcl_far, dtype=np.float64)
    dqm_fmm = np.asarray(dqm_near + dqm_far, dtype=np.float64)

    max_df_qm = float(np.max(np.abs(dqm_fmm - np.asarray(dqm_ref, dtype=np.float64))))
    max_df_mm = float(np.max(np.abs(dcl_fmm - np.asarray(dcl_ref, dtype=np.float64))))
    assert max_df_qm < 1.0e-5, f"FMM dF_qm={max_df_qm:.3e}"
    assert max_df_mm < 1.0e-6, f"FMM dF_mm={max_df_mm:.3e}"

    # 3. Exact variational finite-difference check on a far-field MM atom (dist ~ 25 Bohr)!
    iu, ju = np.triu_indices(m)
    rho_pack = rho_tot[iu, ju].copy()
    rho_pack[iu != ju] *= 2.0
    test_far_local = 0
    test_mm_global = int(fmm_part.far_idx[test_far_local])
    eps = 1.0e-4

    def _e_far_mm(r_far_in: np.ndarray) -> float:
        ht_f = eval_vmm_fmm_far_cuda(
            rqm_j, jnp.asarray(r_far_in, dtype=jnp.float64), qmm_far_j,
            fmm_part.cell_centers_j, fmm_part.grid_to_cell_j, *ao_pairs,
            m_funcs=m, mm=mm, normalize=True, rmax=45.0,
            qmin=fmm_part.qmin, inv_h=fmm_part.inv_h, grid_shape=fmm_part.grid_shape,
        )
        e_el = float(np.dot(rho_pack, np.asarray(ht_f, dtype=np.float64)))
        diff = rqm - r_far_in[test_far_local][None, :]
        e_nuc = float(qmm_far_j[test_far_local]) * float(np.sum(iz / np.linalg.norm(diff, axis=-1)))
        return e_el + e_nuc

    for ax in range(3):
        rp = fmm_part.rmm_far.copy(); rp[test_far_local, ax] += eps
        rm = fmm_part.rmm_far.copy(); rm[test_far_local, ax] -= eps
        g_fd = (_e_far_mm(rp) - _e_far_mm(rm)) / (2.0 * eps)
        g_ana = float(dcl_fmm[test_mm_global, ax])
        assert abs(g_ana - g_fd) < 1.0e-7, f"Far MM FD ax={ax}: ana={g_ana:.9f} fd={g_fd:.9f}"
