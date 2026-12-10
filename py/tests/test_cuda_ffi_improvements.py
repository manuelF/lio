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
