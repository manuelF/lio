"""Unit & parity tests for CUDA FP64 RI-K forces and chunked non-XC forces."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lio_jax.backends.cuda_ffi import cuda_ffi_available
from lio_jax.core.basis import load_basis_sets
from lio_jax.core.constants import BOHR
from lio_jax.core.symmetry import pack_lower_density
from lio_jax.forces import compute_ri_k_forces, eval_nonxc_forces_large_cuda
from lio_jax.integrals import (
    build_coulomb_fit_data,
    build_lr_exchange_fit_data,
    compute_coulomb_rc,
    solve_g_metric,
)
from lio_jax.integrals.gpu_fused import eval_nonxc_forces_fused_gpu
from lio_jax.integrals.shell_pairs import expand_shell_pair_primitives, shell_prims_by_l

ANG_TO_BOHR = 1.0 / BOHR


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
    dqm_ref, dcl_ref = eval_nonxc_forces_fused_gpu(
        ao_b, aux_b, iz, rqm, rho_tot, -w_mat, af_j, rmm=rmm, pc_mm=qmm, rmax=16.0, normalize=True
    )
    dqm_large, dcl_large = eval_nonxc_forces_large_cuda(
        ao_b, aux_b, iz, rqm, rho_tot, -w_mat, af_j, rmm=rmm, pc_mm=qmm, rmax=16.0, normalize=True
    )
    assert np.max(np.abs(dqm_large - dqm_ref)) < 1.0e-6
    assert np.max(np.abs(dcl_large - dcl_ref)) < 1.0e-6

    # Also verify multi-chunk execution explicitly by forcing small mp_scratch (256 rows < n_pairs)!
    ao_grps = shell_prims_by_l(ao_b, rqm)
    aux_grps = shell_prims_by_l(aux_b, rqm)
    f_ao = [[] for _ in range(10)]
    for la in range(ao_b.max_l + 1):
        for lb in range(la + 1):
            ga, gb = ao_grps[la], ao_grps[lb]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = la == lb
            pa, pb, sp, sha, shb = expand_shell_pair_primitives(ga, gb, same_l)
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
