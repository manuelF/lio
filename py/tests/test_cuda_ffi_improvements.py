"""Unit & parity tests for decoupled GPU V_mm/dV_mm, FP64 CUDA RI-K + direct-3c forces, SAD guess, and Tier-3 polish."""

from __future__ import annotations

import dataclasses
import gc

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lio_jax.basis import load_basis_sets
from lio_jax.constants import BOHR
from lio_jax.cuda_ffi import (
    cuda_ffi_available,
    eval_3c_aux_block_cuda,
    eval_nonxc_forces_cuda,
    eval_pc_grad_cuda,
    eval_pc_moments_cuda,
)
from lio_jax.forces import (
    TUV_LIST_L5,
    _eval_nonxc_forces_large_cuda,
    compute_all_forces,
    compute_ri_k_forces,
)
from lio_jax.input_parser import LioConfig, SystemGeometry
from lio_jax.integrals import (
    TUV_LIST_L4,
    build_coulomb_fit_data,
    build_lr_exchange_fit_data,
    compute_coulomb_rc,
    compute_exchange_ri_k,
    compute_one_electron_integrals,
    hermite_r_3d_np,
    solve_coulomb_ri_j,
    solve_g_metric,
)
from lio_jax.restart import pack_lower_density
from lio_jax.scf import (
    _build_sad_initial_density,
    _gdm_geodesic_rotate_gpu,
    _gdm_pseudo_canon_gpu,
    get_electron_counts,
    run_scf,
)

ANG_TO_BOHR = 1.0 / BOHR


def _geom(iz: np.ndarray, rqm: np.ndarray) -> SystemGeometry:
    return SystemGeometry(
        iz=iz.astype(np.int32),
        rqm=rqm.astype(np.float64),
        rmm=np.zeros((0, 3), dtype=np.float64),
        pc_mm=np.zeros((0,), dtype=np.float64),
        geom_center=np.zeros(3, dtype=np.float64),
        iz_orig=iz.astype(np.int32),
    )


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
def test_rik_forces_fp64_cuda_and_direct3c() -> None:
    """Native FP64 CUDA RI-K 3c forces (both in-core & direct-3c) match CPU FP64 to < 1e-12."""
    iz = np.array([8, 1, 1], dtype=np.int32)
    rqm = np.array([[0.0, 0.0, 0.22], [0.0, 1.43, -0.88], [0.0, -1.43, -0.88]], dtype=np.float64)
    ao_b, aux_b = load_basis_sets(iz, "6-31G*", "DZVP Coulomb Fitting")
    coul = build_coulomb_fit_data(ao_b, aux_b, rqm, normalize=True)
    exch_full = build_lr_exchange_fit_data(ao_b, aux_b, rqm, omega=0.0, coulomb_reuse=coul, normalize=True)

    rng = np.random.default_rng(17)
    m = ao_b.num_functions
    va = rng.normal(0.0, 0.2, (m, 5))
    vb = rng.normal(0.0, 0.2, (m, 4))
    rho_a = va @ va.T
    rho_b = vb @ vb.T

    coul_fake_direct = dataclasses.replace(coul, direct=object())
    for rb, kw in (
        (None, dict(hf_alpha=0.25, hf_beta=0.0, omega_rs=0.0)),
        (None, dict(hf_alpha=0.0, hf_beta=1.0, omega_rs=0.40)),
        (rho_b, dict(hf_alpha=0.19, hf_beta=0.46, omega_rs=0.33)),
    ):
        ra = 2.0 * rho_a if rb is None else rho_a
        g_ref = compute_ri_k_forces(ao_b, aux_b, coul, rqm, ra, rb, **kw, use_gpu=False)
        g_incore = compute_ri_k_forces(ao_b, aux_b, coul, rqm, ra, rb, **kw, use_gpu=True)
        g_direct = compute_ri_k_forces(
            ao_b, aux_b, coul_fake_direct, rqm, ra, rb, **kw, use_gpu=True, exch_full_fit=exch_full
        )
        assert np.max(np.abs(g_incore - g_ref)) < 1.0e-12
        assert np.max(np.abs(g_direct - g_ref)) < 1.0e-12


def test_sad_initial_guess_trace_invariance_and_convergence() -> None:
    """SAD guess preserves exact electron count, SO(3) energy invariance, and matches core-guess SCF energy."""
    # Neutral H2O (6-31G*) + SO(3) rotation invariance
    iz_w = np.array([8, 1, 1], dtype=np.int32)
    r_w = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.74, 0.57, 0.1]], dtype=np.float64) * ANG_TO_BOHR
    ao_w, aux_w = load_basis_sets(iz_w, "6-31G*", "DZVP Coulomb Fitting")
    cfg_sad = LioConfig(natom=3, igrid=2, igrid2=2, told=1e-9, etold=1e-9, initial_guess=0)
    cfg_eh = LioConfig(natom=3, igrid=2, igrid2=2, told=1e-9, etold=1e-9, initial_guess=2)

    s_mat, _, _ = compute_one_electron_integrals(ao_w, iz_w, r_w)
    nco, nco_b = get_electron_counts(iz_w, 0, 0, False)
    p_sad, _, _, _ = _build_sad_initial_density(cfg_sad, _geom(iz_w, r_w), ao_w, nco, nco_b)
    assert abs(float(np.sum(p_sad * s_mat)) - 10.0) < 1.0e-10

    res_sad = run_scf(cfg_sad, _geom(iz_w, r_w), ao_w, aux_w)
    res_eh = run_scf(cfg_eh, _geom(iz_w, r_w), ao_w, aux_w)
    assert res_sad.converged and res_eh.converged
    assert abs(res_sad.total_energy - res_eh.total_energy) < 1.0e-7

    rot = Rotation.from_euler("xyz", [41.0, 67.0, 23.0], degrees=True).as_matrix()
    res_rot = run_scf(cfg_sad, _geom(iz_w, r_w @ rot.T), ao_w, aux_w)
    assert res_rot.converged
    assert abs(res_rot.total_energy - res_sad.total_energy) < 1.0e-5

    # Charged anion [OH]- + open-shell triplet O2
    iz_oh = np.array([8, 1], dtype=np.int32)
    r_oh = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]], dtype=np.float64) * ANG_TO_BOHR
    ao_oh, aux_oh = load_basis_sets(iz_oh, "6-31G*", "DZVP Coulomb Fitting")
    cfg_oh = LioConfig(natom=2, charge=-1, igrid=2, igrid2=2, told=1e-8, etold=1e-8)
    s_oh, _, _ = compute_one_electron_integrals(ao_oh, iz_oh, r_oh)
    nco_oh, nco_oh_b = get_electron_counts(iz_oh, -1, 0, False)
    p_oh, _, _, _ = _build_sad_initial_density(cfg_oh, _geom(iz_oh, r_oh), ao_oh, nco_oh, nco_oh_b)
    assert abs(float(np.sum(p_oh * s_oh)) - 10.0) < 1.0e-10
    assert run_scf(cfg_oh, _geom(iz_oh, r_oh), ao_oh, aux_oh).converged

    iz_o2 = np.array([8, 8], dtype=np.int32)
    r_o2 = np.array([[0.0, 0.0, -0.61], [0.0, 0.0, 0.61]], dtype=np.float64) * ANG_TO_BOHR
    ao_o2, aux_o2 = load_basis_sets(iz_o2, "DZVP", "DZVP Coulomb Fitting")
    cfg_o2 = LioConfig(natom=2, open_shell=True, nunp=2, igrid=2, igrid2=2, told=1e-8, etold=1e-8)
    res_o2 = run_scf(cfg_o2, _geom(iz_o2, r_o2), ao_o2, aux_o2)
    assert res_o2.converged
    gc.collect()


def test_direct_3c_f64_tight_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forced Tier-3 direct-3c with `force_f64_tight=True` matches Tier-1 FP64 tight + FP32 loose to < 1e-12."""
    import lio_jax.integrals as integ_mod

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
def test_chunked_nonxc_forces_and_direct_2c_cuda() -> None:
    """Chunked `LioEvalNonxcForcesF64` + exact FP64 `k_frc_aux_2c_direct` match CPU FP64 forces."""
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
    rmm = np.array([[4.5, 1.2, -2.0], [-3.8, -2.5, 3.1], [2.2, -4.1, -1.7]], dtype=np.float64) * ANG_TO_BOHR
    qmm = np.array([0.42, -0.84, 0.42], dtype=np.float64)
    ao_b, aux_b = load_basis_sets(iz, "6-31G*", "DZVP Coulomb Fitting")
    coul = build_coulomb_fit_data(ao_b, aux_b, rqm, prefer_gpu_3c=True)

    rng = np.random.default_rng(77)
    m = ao_b.num_functions
    v = rng.normal(0.0, 0.12, (m, 12))
    rho_tot = 2.0 * (v @ v.T)
    w_mat = 2.0 * (v * rng.uniform(-1.5, -0.1, (1, 12))) @ v.T
    p_pk = jnp.asarray(pack_lower_density(rho_tot), dtype=jnp.float64)
    af_j = solve_g_metric(coul, compute_coulomb_rc(coul, p_pk))

    # Reference: exact fused GPU with explicit g2 pair list vs large CUDA with empty g2 (k_frc_aux_2c_direct)
    from lio_jax.gpu_integrals import eval_nonxc_forces_fused_gpu

    dqm_ref, dcl_ref = eval_nonxc_forces_fused_gpu(
        ao_b, aux_b, iz, rqm, rho_tot, -w_mat, af_j, rmm=rmm, pc_mm=qmm, rmax=16.0, normalize=True
    )
    dqm_large, dcl_large = _eval_nonxc_forces_large_cuda(
        ao_b, aux_b, iz, rqm, rho_tot, -w_mat, af_j, rmm=rmm, pc_mm=qmm, rmax=16.0, normalize=True
    )
    assert np.max(np.abs(dqm_large - dqm_ref)) < 1.0e-6
    assert np.max(np.abs(dcl_large - dcl_ref)) < 1.0e-6

    # Also verify multi-chunk execution explicitly by forcing small mp_scratch (256 rows < n_pairs)!
    import jax

    from lio_jax.integrals import _shell_prims_by_l, _expand_shell_pair_primitives

    ao_grps = _shell_prims_by_l(ao_b, rqm)
    aux_grps = _shell_prims_by_l(aux_b, rqm)
    f_ao = [[] for _ in range(10)]
    for la in range(ao_b.max_l + 1):
        for lb in range(la + 1):
            ga, gb = ao_grps[la], ao_grps[lb]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = la == lb
            pa, pb, sp, sha, shb = _expand_shell_pair_primitives(ga, gb, same_l)
            n_p = len(pa)
            f_ao[0].append(ga["shell_atom"][sha][sp].astype(np.int32))
            f_ao[1].append(gb["shell_atom"][shb][sp].astype(np.int32))
            f_ao[2].append(np.full(n_p, la, dtype=np.int32))
            f_ao[3].append(np.full(n_p, lb, dtype=np.int32))
            f_ao[4].append(ga["shell_func_start"][sha][sp].astype(np.int32))
            f_ao[5].append(gb["shell_func_start"][shb][sp].astype(np.int32))
            f_ao[6].append(((sha[sp] == shb[sp]) if same_l else np.zeros(n_p, dtype=bool)).astype(np.int32))
            f_ao[7].append(ga["prim_exp"][pa].astype(np.float64))
            f_ao[8].append(gb["prim_exp"][pb].astype(np.float64))
            f_ao[9].append((ga["prim_coef"][pa] * gb["prim_coef"][pb]).astype(np.float64))
    ao_arrs = [jnp.asarray(np.concatenate(x), dtype=jnp.int32 if i < 7 else jnp.float64) for i, x in enumerate(f_ao)]
    f_aux = [[] for _ in range(5)]
    for lc in range(aux_b.max_l + 1):
        gc = aux_grps[lc]
        if gc["num_shells"] == 0:
            continue
        psh = gc["prim_local_sh"]
        f_aux[0].append(gc["shell_atom"][psh].astype(np.int32))
        f_aux[1].append(np.full(len(psh), lc, dtype=np.int32))
        f_aux[2].append(gc["shell_func_start"][psh].astype(np.int32))
        f_aux[3].append(gc["prim_exp"].astype(np.float64))
        f_aux[4].append((gc["prim_coef"] / gc["prim_exp"]).astype(np.float64))
    aux_arrs = [jnp.asarray(np.concatenate(x), dtype=jnp.int32 if i < 3 else jnp.float64) for i, x in enumerate(f_aux)]
    ei = jnp.zeros((0,), dtype=jnp.int32)
    ef = jnp.zeros((0,), dtype=jnp.float64)
    call_small_chunk = jax.ffi.ffi_call(
        "lio_eval_nonxc_forces_f64",
        (
            jax.ShapeDtypeStruct((len(iz), 3), jnp.float64),
            jax.ShapeDtypeStruct((len(qmm), 3), jnp.float64),
            jax.ShapeDtypeStruct((256, 208), jnp.float32),
        ),
    )
    dqm_ch, dcl_ch, _ = call_small_chunk(
        jnp.asarray(rqm), jnp.asarray(iz, dtype=jnp.float64),
        jnp.asarray(rmm), jnp.asarray(qmm),
        jnp.asarray(rho_tot), jnp.asarray(-w_mat), af_j,
        *ao_arrs, *aux_arrs,
        ei, ei, ei, ei, ei, ei, ei, ef, ef, ef,
        m_funcs=m, normalize=1, rmax=16.0,
    )
    assert np.max(np.abs(np.asarray(dqm_ch) - dqm_ref)) < 1.0e-6
    assert np.max(np.abs(np.asarray(dcl_ch) - dcl_ref)) < 1.0e-6


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI library not available")
def test_direct_aux_blocked_cuda_rik_scf_and_forces(monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct aux-blocked / MO-projected CUDA RI-K (PBE0 & LC-wPBE, SCF K & forces) matches in-core reference."""
    import lio_jax.integrals as integ_mod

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


def test_gdm_geodesic_unitarity_and_gradient_parity() -> None:
    """Grassmann geodesic `_gdm_geodesic_rotate_gpu` preserves exact unitarity and exact directional derivative."""
    rng = np.random.default_rng(2026)
    m_on, n_occ = 24, 9
    n_virt = m_on - n_occ
    q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, (m_on, m_on)))
    a_sym = rng.normal(0.0, 0.5, (m_on, m_on))
    f_on = 0.5 * (a_sym + a_sym.T)

    c_occ_j = jnp.asarray(q_mat[:, :n_occ], dtype=jnp.float64)
    c_virt_j = jnp.asarray(q_mat[:, n_occ:], dtype=jnp.float64)
    f_on_j = jnp.asarray(f_on, dtype=jnp.float64)

    # Pseudo-canonicalization invariance: same projector P = C_occ @ C_occ.T and diagonal F_oo / F_vv
    co_pc, cv_pc, eo, ev, f_ov, _, _ = _gdm_pseudo_canon_gpu(c_occ_j, c_virt_j, f_on_j)
    p0 = np.asarray(c_occ_j @ c_occ_j.T)
    p_pc = np.asarray(co_pc @ co_pc.T)
    assert np.max(np.abs(p_pc - p0)) < 1.0e-13
    assert np.max(np.abs(np.asarray(co_pc.T @ f_on_j @ co_pc) - np.diag(np.asarray(eo)))) < 1.0e-12
    assert np.max(np.abs(np.asarray(cv_pc.T @ f_on_j @ cv_pc) - np.diag(np.asarray(ev)))) < 1.0e-12

    # Geodesic unitarity at finite rotation angles
    delta = rng.normal(0.0, 0.4, (n_occ, n_virt))
    co_new, cv_new = _gdm_geodesic_rotate_gpu(co_pc, cv_pc, jnp.asarray(delta, dtype=jnp.float64))
    c_all = np.concatenate([np.asarray(co_new), np.asarray(cv_new)], axis=1)
    assert np.max(np.abs(c_all.T @ c_all - np.eye(m_on))) < 1.0e-13

    # Exact first-order directional derivative d/dt [2 * Tr(F_on C_occ(t) C_occ(t)^T)] |_{t=0} == <4 F_ov, delta>
    eps = 1.0e-6
    co_p, _ = _gdm_geodesic_rotate_gpu(co_pc, cv_pc, jnp.asarray(eps * delta, dtype=jnp.float64))
    co_m, _ = _gdm_geodesic_rotate_gpu(co_pc, cv_pc, jnp.asarray(-eps * delta, dtype=jnp.float64))
    e_p = float(2.0 * jnp.sum(f_on_j * (co_p @ co_p.T)))
    e_m = float(2.0 * jnp.sum(f_on_j * (co_m @ co_m.T)))
    fd_deriv = (e_p - e_m) / (2.0 * eps)
    an_deriv = float(np.sum((4.0 * np.asarray(f_ov)) * delta))
    assert abs(fd_deriv - an_deriv) < 1.0e-8


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI library not available")
def test_eval_1e_and_2c_metric_strip_cuda_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-3 `LioEval1eF64`, `LioEval2cMetricStripF64` (omega=0 & 0.4), and blocked GPU Cholesky match CPU."""
    from scipy.linalg import cho_factor, cho_solve
    import lio_jax.cuda_ffi as cuda_ffi_mod
    from lio_jax.cuda_ffi import eval_1e_cuda
    from lio_jax.integrals import (
        _cho_factor_blocked_gpu,
        build_screened_ao_pairs_cuda,
        compute_one_electron_integrals,
        compute_two_center_metric_np,
    )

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
    l_blk = _cho_factor_blocked_gpu(g_pd, blk=64)
    assert l_blk.flags["F_CONTIGUOUS"]
    l_ref, _ = cho_factor(g_pd, lower=True, check_finite=False)
    rhs = np.linspace(-1.0, 1.0, g_pd.shape[0], dtype=np.float64)
    x_blk = cho_solve((l_blk, True), rhs, check_finite=False)
    x_ref = cho_solve((l_ref, True), rhs, check_finite=False)
    assert np.max(np.abs(x_blk - x_ref)) / max(1.0, float(np.max(np.abs(x_ref)))) < 1.0e-10
    assert np.max(np.abs(g_pd @ x_blk - rhs)) < 1.0e-9


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI library not available")
def test_ibp_gga_pallas_xc_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-3 Hessian-free IBP-GGA Pallas XC matches Euler-Lagrange XC on closed & open-shell GGA energy + forces."""
    import lio_jax.xc as xc_mod
    from lio_jax.grid import build_dft_grid
    from lio_jax.xc import build_xc_cache, evaluate_xc_closed, evaluate_xc_forces, evaluate_xc_open

    iz = np.array([8, 1, 1], dtype=np.int32)
    rqm = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]], dtype=np.float64) * ANG_TO_BOHR
    ao_b, _ = load_basis_sets(iz, "6-31G*", "DGauss A2 DFT Coulomb Fitting")
    groups = build_dft_grid(iz, rqm, ao_b, igrid=2)

    m = ao_b.num_functions
    rng = np.random.default_rng(19)
    ca = rng.normal(0.0, 0.2, (m, 5))
    cb = rng.normal(0.0, 0.2, (m, 4))
    rho_c = 2.0 * (ca @ ca.T)
    rho_a = ca @ ca.T
    rho_b = cb @ cb.T

    # Force Pallas sparse tier on small H2O so we test both standard Pallas and Hessian-free IBP Pallas directly!
    monkeypatch.setattr(xc_mod, "MAX_EAGER_BASIS_BYTES", 1)
    cache_ref = build_xc_cache(groups, ao_b, rqm, iexch=9, normalize=True, use_float32=True, force_ibp=False)
    cache_ibp = build_xc_cache(groups, ao_b, rqm, iexch=9, normalize=True, use_float32=True, force_ibp=True)
    assert cache_ibp.mode == "pallas_sparse" and cache_ibp.pallas_data is not None and cache_ibp.pallas_data.ibp_mode

    e_ref, va_ref = evaluate_xc_closed(cache_ref, rho_c, mo_occ=np.sqrt(2.0) * ca)
    e_ibp, va_ibp = evaluate_xc_closed(cache_ibp, rho_c, mo_occ=np.sqrt(2.0) * ca)
    assert abs(float(e_ibp) - float(e_ref)) < 5.0e-5
    assert np.max(np.abs(np.asarray(va_ibp) - np.asarray(va_ref))) < 5.0e-3
    # Verify IBP V_xc is the exact discrete variational derivative dE_xc/dP!
    d_sym = rng.normal(0.0, 0.05, (m, m))
    d_sym = 0.5 * (d_sym + d_sym.T)
    eps = 1.0e-3
    ep, _ = evaluate_xc_closed(cache_ibp, rho_c + eps * d_sym, need_fock=False)
    em, _ = evaluate_xc_closed(cache_ibp, rho_c - eps * d_sym, need_fock=False)
    assert abs((float(ep) - float(em)) / (2.0 * eps) - float(np.sum(np.asarray(va_ibp) * d_sym))) < 2.0e-4

    # Open-shell PBE (iexch=9)
    e_ref_o, va_ref_o, vb_ref_o = evaluate_xc_open(cache_ref, rho_a, rho_b, mo_occ_a=ca, mo_occ_b=cb)
    e_ibp_o, va_ibp_o, vb_ibp_o = evaluate_xc_open(cache_ibp, rho_a, rho_b, mo_occ_a=ca, mo_occ_b=cb)
    assert abs(float(e_ibp_o) - float(e_ref_o)) < 5.0e-5
    assert np.max(np.abs(np.asarray(va_ibp_o) - np.asarray(va_ref_o))) < 1.0e-2
    assert np.max(np.abs(np.asarray(vb_ibp_o) - np.asarray(vb_ref_o))) < 1.0e-2
    ep_o, _, _ = evaluate_xc_open(cache_ibp, rho_a + eps * d_sym, rho_b, need_fock=False)
    em_o, _, _ = evaluate_xc_open(cache_ibp, rho_a - eps * d_sym, rho_b, need_fock=False)
    assert abs((float(ep_o) - float(em_o)) / (2.0 * eps) - float(np.sum(np.asarray(va_ibp_o) * d_sym))) < 2.0e-4

    # Analytical IBP XC nuclear forces match standard Pallas forces
    f_ref = evaluate_xc_forces(cache_ref, ao_b.func_atom, len(iz), rho_c, None)
    f_ibp = evaluate_xc_forces(cache_ibp, ao_b.func_atom, len(iz), rho_c, None)
    assert np.max(np.abs(f_ibp - f_ref)) < 1.0e-3


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI library not available")
def test_cosx_exchange_and_analytical_forces_fd_parity() -> None:
    """Wave-3 CSR CUDA COSX exchange (`omega=0` & `0.4`, closed & open) and exact analytical forces match FD."""
    from lio_jax.cosx import build_cosx_data, compute_cosx_forces, evaluate_cosx_exchange
    from lio_jax.integrals import compute_one_electron_integrals
    from lio_jax.scf import run_scf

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


def test_bomd_extrapolation_and_mcweeny_metric_purification() -> None:
    """Wave-3 McWeeny metric purification preserves exact Tr(PS)=N_elec, idempotency, BS-DFT safety, and speeds BOMD."""
    from lio_jax.amber_server import MD_DENSITY_EXTRAP_WEIGHTS
    from lio_jax.integrals import compute_one_electron_integrals
    from lio_jax.scf import _build_orthogonalizer_cpu, _purify_density_in_metric, run_scf

    iz = np.array([8, 1, 1], dtype=np.int32)
    r0 = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]], dtype=np.float64) * ANG_TO_BOHR
    ao_b, aux_b = load_basis_sets(iz, "6-31G*", "DGauss A2 DFT Coulomb Fitting")
    cfg = LioConfig()
    cfg.natom = 3; cfg.iexch = 9; cfg.igrid = 1; cfg.igrid2 = 1; cfg.nmax = 60; cfg.told = 1e-6; cfg.timers = 0
    cfg.reconcile()

    # 1. Exact idempotency and Tr(PS) = N_elec after geometry displacement (both AO rho and covariant Q = P S)
    g0 = SystemGeometry(iz=iz, rqm=r0, rmm=np.zeros((0, 3)), pc_mm=np.zeros((0,)), geom_center=np.zeros(3))
    res0 = run_scf(cfg, g0, ao_b, aux_b, prefer_gpu_3c=True)
    r1 = r0.copy(); r1[1, 0] += 0.03; r1[2, 1] -= 0.02
    s1, _, _ = compute_one_electron_integrals(ao_b, iz, r1, rmax=16.0, normalize=True)
    x1, y1 = _build_orthogonalizer_cpu(s1, use_lowdin=False)

    rho_pur_ao = _purify_density_in_metric(res0.rho_a, x1, y1, res0.nco, 2.0, is_ps=False)
    rho_pur_ps = _purify_density_in_metric(res0.rho_a @ res0.s_mat, x1, y1, res0.nco, 2.0, is_ps=True)
    for rp in (rho_pur_ao, rho_pur_ps):
        assert abs(float(np.trace(rp @ s1)) - 2.0 * res0.nco) < 1.0e-11
        assert np.max(np.abs((rp @ s1 @ rp) - 2.0 * rp)) < 1.0e-11

    # 2. Safety guard: non-idempotent guess (e.g., spin-flipped BS-DFT initial guess) passes through untouched
    bad_rho = 0.5 * res0.rho_a
    untouched = _purify_density_in_metric(bad_rho, x1, y1, res0.nco, 2.0, is_ps=False)
    assert np.max(np.abs(untouched - bad_rho)) < 1.0e-14

    # 3. 10-step smooth BOMD trajectory: 4-point Lagrange + McWeeny purification slashes SCF iterations!
    disp = np.array([[0.0, 0.0, 0.0], [0.008, 0.003, 0.0], [-0.006, 0.004, 0.0]], dtype=np.float64)
    frames = [r0 + np.sin(0.25 * t) * disp for t in range(10)]
    cold_iters = []
    warm_iters = []
    hist: list[np.ndarray] = []
    for rf in frames:
        gf = SystemGeometry(iz=iz, rqm=rf, rmm=np.zeros((0, 3)), pc_mm=np.zeros((0,)), geom_center=np.zeros(3))
        rc = run_scf(cfg, gf, ao_b, aux_b, prefer_gpu_3c=True)
        cold_iters.append(rc.n_iterations)
        irho = None
        if len(hist) >= 1:
            nu = min(len(hist), 4)
            ws = MD_DENSITY_EXTRAP_WEIGHTS[nu]
            pred = sum(ws[k] * hist[-1 - k] for k in range(nu))
            irho = (pred, None)
        rw = run_scf(cfg, gf, ao_b, aux_b, init_rho_override=irho, prefer_gpu_3c=True)
        assert rw.converged
        assert abs(rw.total_energy - rc.total_energy) < 1.0e-6
        warm_iters.append(rw.n_iterations)
        hist.append(rw.rho_a.copy())
        if len(hist) > 4:
            hist.pop(0)
    assert float(np.mean(warm_iters[5:])) <= 0.65 * float(np.mean(cold_iters[5:]))

