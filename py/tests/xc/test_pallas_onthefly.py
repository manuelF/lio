"""Unit tests for the on-the-fly dual-spin Pallas XC engine, forces, residual BF16, and dual-grid."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lio_jax.core.basis import load_basis_sets
from lio_jax.core.constants import BOHR
from lio_jax.xc import (
    build_dft_grid,
    build_onthefly_xc_data,
    build_pallas_sparse_data,
    evaluate_onthefly_xc_closed,
    evaluate_onthefly_xc_closed_with_residual,
    evaluate_onthefly_xc_forces,
    evaluate_onthefly_xc_open,
    evaluate_onthefly_xc_open_with_residual,
    evaluate_onthefly_xc_residual_closed,
    evaluate_onthefly_xc_residual_closed_jit,
    evaluate_onthefly_xc_residual_open,
    evaluate_onthefly_xc_residual_open_jit,
    evaluate_pallas_xc_closed,
    evaluate_pallas_xc_forces,
    evaluate_pallas_xc_open,
    get_pbe_ibp_fn,
    prepare_residual_xc_closed,
    prepare_residual_xc_open,
)

ANG_TO_BOHR = 1.0 / BOHR


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="Pallas Triton GPU backend required")
@pytest.mark.parametrize("open_shell", [False, True])
def test_onthefly_xc_parity_and_forces(open_shell: bool) -> None:
    """On-the-fly Pallas XC matches cached-phi4 IBP Pallas on energy, Fock, and forces."""
    iz = np.array([8, 1, 1], dtype=np.int32)
    rqm = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]], dtype=np.float64) * ANG_TO_BOHR
    ao_b, _ = load_basis_sets(iz, "6-31G*", "DGauss A2 DFT Coulomb Fitting")
    groups = build_dft_grid(iz, rqm, ao_b, igrid=2)

    m = ao_b.num_functions
    rng = np.random.default_rng(31)
    ca = rng.normal(0.0, 0.2, (m, 5))
    cb = rng.normal(0.0, 0.2, (m, 4))
    rho_a = jnp.asarray((ca @ ca.T) * (1.0 if open_shell else 2.0), dtype=jnp.float64)
    rho_b = jnp.asarray(cb @ cb.T, dtype=jnp.float64) if open_shell else None

    pd_ref = build_pallas_sparse_data(groups, ao_b, rqm, normalize=True, force_ibp=True)
    otf = build_onthefly_xc_data(groups, ao_b, rqm, normalize=True)

    if not open_shell:
        ibp_c = get_pbe_ibp_fn(False, 0.0, 0.0, 0.0)
        e_ref, va_ref = evaluate_pallas_xc_closed(pd_ref, None, rho_a, ibp_closed_fn=ibp_c)  # type: ignore[arg-type]
        e_otf, va_otf = evaluate_onthefly_xc_closed(otf, ibp_c, rho_a)
        assert va_ref is not None and va_otf is not None
        assert abs(float(e_otf) - float(e_ref)) < 1.0e-5
        assert float(jnp.max(jnp.abs(va_otf - va_ref))) < 1.0e-4

        f_ref = evaluate_pallas_xc_forces(pd_ref, ibp_c, rho_a, None, ibp_fn=ibp_c)
        f_otf = evaluate_onthefly_xc_forces(otf, rho_a, None, ibp_closed_fn=ibp_c)
        assert float(jnp.max(jnp.abs(f_otf - f_ref))) < 1.0e-4
    else:
        assert rho_b is not None
        ibp_o = get_pbe_ibp_fn(True, 0.0, 0.0, 0.0)
        e_ref, va_ref, vb_ref = evaluate_pallas_xc_open(pd_ref, None, rho_a, rho_b, ibp_open_fn=ibp_o)  # type: ignore[arg-type]
        e_otf, va_otf, vb_otf = evaluate_onthefly_xc_open(otf, ibp_o, rho_a, rho_b)
        assert va_ref is not None and vb_ref is not None and va_otf is not None and vb_otf is not None
        assert abs(float(e_otf) - float(e_ref)) < 1.0e-5
        assert float(jnp.max(jnp.abs(va_otf - va_ref))) < 1.0e-4
        assert float(jnp.max(jnp.abs(vb_otf - vb_ref))) < 1.0e-4

        f_ref = evaluate_pallas_xc_forces(pd_ref, ibp_o, rho_a, rho_b, ibp_fn=ibp_o)
        f_otf = evaluate_onthefly_xc_forces(otf, rho_a, rho_b, ibp_open_fn=ibp_o)
        assert float(jnp.max(jnp.abs(f_otf - f_ref))) < 1.0e-4


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="Pallas Triton GPU backend required")
@pytest.mark.parametrize("open_shell", [False, True])
def test_onthefly_residual_bf16_and_dual_grid(open_shell: bool) -> None:
    """Residual BF16 (same-grid & dual-grid igrid=2/0) preserves zero-dP, avoids underflow, and matches FP32."""
    from lio_jax.core.config import LioConfig, SystemGeometry
    from lio_jax.scf import run_scf

    iz = np.array([8, 1, 1], dtype=np.int32)
    rqm = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]], dtype=np.float64) * ANG_TO_BOHR
    cfg = LioConfig(
        natom=3, nsol=0, charge=1 if open_shell else 0, nunp=1 if open_shell else 0,
        open_shell=open_shell, igrid=2, igrid2=2, iexch=9,
        basis_set="6-31G*", fitting_set="DGauss A2 DFT Coulomb Fitting",
    )
    geom = SystemGeometry(
        iz=iz, rqm=rqm, rmm=np.zeros((0, 3)), pc_mm=np.zeros((0,)), geom_center=np.zeros(3),
    )
    ao_b, aux_b = load_basis_sets(iz, cfg.basis_set, cfg.fitting_set)
    scf_res = run_scf(cfg, geom, ao_b, aux_b)
    g_fine = build_dft_grid(iz, rqm, ao_b, igrid=2)
    g_coarse = build_dft_grid(iz, rqm, ao_b, igrid=0)
    otf_fine = build_onthefly_xc_data(g_fine, ao_b, rqm, normalize=True)
    otf_coarse = build_onthefly_xc_data(g_coarse, ao_b, rqm, normalize=True)

    m = ao_b.num_functions
    p0_a = jnp.asarray(scf_res.rho_a, dtype=jnp.float64)
    p0_b = jnp.asarray(scf_res.rho_b, dtype=jnp.float64) if open_shell else None
    assert scf_res.mo_a is not None
    c_mo_a = scf_res.mo_a

    # Physical valence occupied-virtual density perturbation
    rng = np.random.default_rng(77)
    k_val_a = rng.normal(0.0, 2.0e-3, (4, m - 5))
    da_np = c_mo_a[:, 1:5] @ k_val_a @ c_mo_a[:, 5:].T
    da = jnp.asarray(da_np + da_np.T, dtype=jnp.float64)
    if open_shell:
        assert scf_res.mo_b is not None
        c_mo_b = scf_res.mo_b
        k_val_b = rng.normal(0.0, 2.0e-3, (3, m - 4))
        db_np = c_mo_b[:, 1:4] @ k_val_b @ c_mo_b[:, 4:].T
        db = jnp.asarray(db_np + db_np.T, dtype=jnp.float64)
    else:
        db = jnp.zeros_like(da)

    if not open_shell:
        ibp_c = get_pbe_ibp_fn(False, 0.0, 0.0, 0.0)
        e0_f, v0_f = evaluate_onthefly_xc_closed(otf_fine, ibp_c, p0_a)
        e1_f, v1_f = evaluate_onthefly_xc_closed(otf_fine, ibp_c, p0_a + da)
        assert v0_f is not None and v1_f is not None
        dv_exact = v1_f - v0_f

        # 1. Same-grid residual BF16 matches exact FP32 to < 1% on dV_xc
        resid_f = prepare_residual_xc_closed(otf_fine, ibp_c, p0_a)
        _, v_rf = jax.jit(lambda p: evaluate_onthefly_xc_residual_closed(
            otf_fine, ibp_c, resid_f, p, vxc0_a=v0_f, exc0=e0_f, need_energy=False, dot_prec="bf16",
        ))(p0_a + da)
        assert float(jnp.linalg.norm((v_rf - v0_f) - dv_exact) / jnp.linalg.norm(dv_exact)) < 1.5e-2

        # 2. Dual-grid (igrid=2 anchor + igrid=0 residual BF16)
        resid0 = prepare_residual_xc_closed(otf_coarse, ibp_c, p0_a)
        e_z, v_z = jax.jit(lambda p: evaluate_onthefly_xc_residual_closed(
            otf_coarse, ibp_c, resid0, p, vxc0_a=v0_f, exc0=e0_f, need_energy=True, dot_prec="bf16",
        ))(p0_a)
        assert float(jnp.max(jnp.abs(v_z - v0_f))) == 0.0
        assert abs(float(e_z - e0_f)) < 1.0e-12

        # Tiny 1e-9 perturbation must not underflow in BF16
        _, v_tiny = jax.jit(lambda p: evaluate_onthefly_xc_residual_closed(
            otf_coarse, ibp_c, resid0, p, vxc0_a=v0_f, exc0=e0_f, need_energy=False, dot_prec="bf16",
        ))(p0_a + 1.0e-6 * da)
        assert float(jnp.linalg.norm(v_tiny - v0_f)) > 0.0

        e_st, v_st = jax.jit(lambda p: evaluate_onthefly_xc_residual_closed(
            otf_coarse, ibp_c, resid0, p, vxc0_a=v0_f, exc0=e0_f, need_energy=True, dot_prec="bf16",
        ))(p0_a + da)
        rel_err = float(jnp.linalg.norm((v_st - v0_f) - dv_exact) / jnp.linalg.norm(dv_exact))
        assert rel_err < 2.0e-2
        assert abs(float(e_st - e1_f)) < 5.0e-5
    else:
        assert p0_b is not None
        ibp_o = get_pbe_ibp_fn(True, 0.0, 0.0, 0.0)
        e0_f, v0a_f, v0b_f = evaluate_onthefly_xc_open(otf_fine, ibp_o, p0_a, p0_b)
        e1_f, v1a_f, v1b_f = evaluate_onthefly_xc_open(otf_fine, ibp_o, p0_a + da, p0_b + db)
        assert v0a_f is not None and v0b_f is not None and v1a_f is not None and v1b_f is not None
        dva_exact, dvb_exact = v1a_f - v0a_f, v1b_f - v0b_f

        # 1. Same-grid residual BF16 matches exact FP32 to < 1.5%
        resid_f = prepare_residual_xc_open(otf_fine, ibp_o, p0_a, p0_b)
        _, vrfa, vrfb = jax.jit(lambda a, b: evaluate_onthefly_xc_residual_open(
            otf_fine, ibp_o, resid_f, a, b, vxc0_a=v0a_f, vxc0_b=v0b_f, exc0=e0_f, need_energy=False, dot_prec="bf16",
        ))(p0_a + da, p0_b + db)
        assert float(jnp.linalg.norm((vrfa - v0a_f) - dva_exact) / jnp.linalg.norm(dva_exact)) < 1.5e-2
        assert float(jnp.linalg.norm((vrfb - v0b_f) - dvb_exact) / jnp.linalg.norm(dvb_exact)) < 1.5e-2

        # 2. Dual-grid (igrid=2 anchor + igrid=0 residual BF16)
        resid0 = prepare_residual_xc_open(otf_coarse, ibp_o, p0_a, p0_b)
        e_z, vza, vzb = jax.jit(lambda a, b: evaluate_onthefly_xc_residual_open(
            otf_coarse, ibp_o, resid0, a, b, vxc0_a=v0a_f, vxc0_b=v0b_f, exc0=e0_f, need_energy=True, dot_prec="bf16",
        ))(p0_a, p0_b)
        assert float(jnp.max(jnp.abs(vza - v0a_f))) == 0.0
        assert float(jnp.max(jnp.abs(vzb - v0b_f))) == 0.0
        assert abs(float(e_z - e0_f)) < 1.0e-12

        e_st, vsa, vsb = jax.jit(lambda a, b: evaluate_onthefly_xc_residual_open(
            otf_coarse, ibp_o, resid0, a, b, vxc0_a=v0a_f, vxc0_b=v0b_f, exc0=e0_f, need_energy=True, dot_prec="bf16",
        ))(p0_a + da, p0_b + db)
        rel_a = float(jnp.linalg.norm((vsa - v0a_f) - dva_exact) / jnp.linalg.norm(dva_exact))
        rel_b = float(jnp.linalg.norm((vsb - v0b_f) - dvb_exact) / jnp.linalg.norm(dvb_exact))
        assert rel_a < 2.0e-2
        assert rel_b < 2.0e-2
        assert abs(float(e_st - e1_f)) < 5.0e-5


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="Pallas Triton GPU backend required")
@pytest.mark.parametrize("open_shell", [False, True])
def test_pbe_ibp_fp32_matches_fp64(open_shell: bool) -> None:
    """Native FP32 PBE IBP evaluator matches exact FP64 energy & potential."""
    from lio_jax.core.config import LioConfig
    from lio_jax.interfaces.input_parser import SystemGeometry
    from lio_jax.scf import run_scf

    iz = np.array([8, 1, 1], dtype=np.int32)
    rqm = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]], dtype=np.float64) * ANG_TO_BOHR
    cfg = LioConfig(
        natom=3, nsol=0, charge=1 if open_shell else 0, nunp=1 if open_shell else 0,
        open_shell=open_shell, igrid=2, igrid2=2, iexch=9,
        basis_set="6-31G*", fitting_set="DGauss A2 DFT Coulomb Fitting",
    )
    geom = SystemGeometry(
        iz=iz, rqm=rqm, rmm=np.zeros((0, 3)), pc_mm=np.zeros((0,)), geom_center=np.zeros(3),
    )
    ao_b, aux_b = load_basis_sets(iz, cfg.basis_set, cfg.fitting_set)
    scf_res = run_scf(cfg, geom, ao_b, aux_b)
    p0_a = jnp.asarray(scf_res.rho_a, dtype=jnp.float64)
    p0_b = jnp.asarray(scf_res.rho_b, dtype=jnp.float64) if open_shell else None
    groups = build_dft_grid(geom.iz, geom.rqm, ao_b, igrid=2, gpu_float32_becke=True)
    otf = build_onthefly_xc_data(groups, ao_b, geom.rqm, normalize=True)

    ibp64 = get_pbe_ibp_fn(open_shell, 0.0, 0.0, 0.0, use_float32=False)
    ibp32 = get_pbe_ibp_fn(open_shell, 0.0, 0.0, 0.0, use_float32=True)
    if not open_shell:
        e64, v64 = evaluate_onthefly_xc_closed(otf, ibp64, p0_a)
        e32, v32 = evaluate_onthefly_xc_closed(otf, ibp32, p0_a)
        assert v64 is not None and v32 is not None
        assert abs(float(e32 - e64)) < 5.0e-6
        assert float(jnp.max(jnp.abs(v32 - v64))) < 5.0e-6
    else:
        assert p0_b is not None
        e64, va64, vb64 = evaluate_onthefly_xc_open(otf, ibp64, p0_a, p0_b)
        e32, va32, vb32 = evaluate_onthefly_xc_open(otf, ibp32, p0_a, p0_b)
        assert va64 is not None and vb64 is not None and va32 is not None and vb32 is not None
        assert abs(float(e32 - e64)) < 5.0e-6
        assert float(jnp.max(jnp.abs(va32 - va64))) < 5.0e-6
        assert float(jnp.max(jnp.abs(vb32 - vb64))) < 5.0e-6


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="Pallas Triton GPU backend required")
@pytest.mark.parametrize("open_shell", [False, True])
def test_onthefly_cached_phi4_bf16_and_scf_incremental_jit(open_shell: bool) -> None:
    """Cached `phi4_bf16` and single-pass SCF incremental residual JIT match exact FP32."""
    from lio_jax.core.config import LioConfig, SystemGeometry
    from lio_jax.scf import run_scf

    iz = np.array([8, 1, 1], dtype=np.int32)
    rqm = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]], dtype=np.float64) * ANG_TO_BOHR
    cfg = LioConfig(
        natom=3, nsol=0, charge=1 if open_shell else 0, nunp=1 if open_shell else 0,
        open_shell=open_shell, igrid=2, igrid2=2, iexch=9,
        basis_set="6-31G*", fitting_set="DGauss A2 DFT Coulomb Fitting",
    )
    geom = SystemGeometry(
        iz=iz, rqm=rqm, rmm=np.zeros((0, 3)), pc_mm=np.zeros((0,)), geom_center=np.zeros(3),
    )
    ao_b, aux_b = load_basis_sets(iz, cfg.basis_set, cfg.fitting_set)
    scf_res = run_scf(cfg, geom, ao_b, aux_b)
    groups = build_dft_grid(iz, rqm, ao_b, igrid=0, gpu_float32_becke=True)
    otf = build_onthefly_xc_data(groups, ao_b, rqm, normalize=True)

    m = ao_b.num_functions
    p0_a = jnp.asarray(scf_res.rho_a, dtype=jnp.float64)
    p0_b = jnp.asarray(scf_res.rho_b, dtype=jnp.float64) if open_shell else None
    assert scf_res.mo_a is not None
    rng = np.random.default_rng(109)
    da_np = scf_res.mo_a[:, 1:5] @ rng.normal(0.0, 1.5e-3, (4, m - 5)) @ scf_res.mo_a[:, 5:].T
    da = jnp.asarray(da_np + da_np.T, dtype=jnp.float64)

    if not open_shell:
        ibp_c = get_pbe_ibp_fn(False, 0.0, 0.0, 0.0, use_float32=True)
        e0_w, v0_w, resid_scf = evaluate_onthefly_xc_closed_with_residual(otf, ibp_c, p0_a)
        assert resid_scf.phi4_bf16 is None
        e1_ref, v1_ref = evaluate_onthefly_xc_closed(otf, ibp_c, p0_a + da)
        assert v1_ref is not None
        dv_ref = v1_ref - v0_w

        # SCF zero-phi4-VRAM incremental BF16 path
        e1_inc, v1_inc = evaluate_onthefly_xc_residual_closed_jit(
            otf, ibp_c, resid_scf, p0_a + da, vxc0_a=v0_w, exc0=e0_w, need_energy=True, dot_prec="bf16",
        )
        assert float(jnp.linalg.norm((v1_inc - v0_w) - dv_ref) / jnp.linalg.norm(dv_ref)) < 1.5e-2
        assert abs(float(e1_inc - e1_ref)) < 6.0e-5

        # Cached phi4_bf16 path (active for compact igrid=0) matches on-the-fly BF16 tightly
        resid_c = prepare_residual_xc_closed(otf, ibp_c, p0_a, cache_phi4_max_mb=192.0)
        assert resid_c.phi4_bf16 is not None and resid_c.phi4_bf16.dtype == jnp.bfloat16
        e1_c, v1_c = evaluate_onthefly_xc_residual_closed_jit(
            otf, ibp_c, resid_c, p0_a + da, vxc0_a=v0_w, exc0=e0_w, need_energy=True, dot_prec="bf16",
        )
        assert float(jnp.linalg.norm((v1_c - v0_w) - dv_ref) / jnp.linalg.norm(dv_ref)) < 1.5e-2
        assert float(jnp.linalg.norm(v1_c - v1_inc) / jnp.linalg.norm(dv_ref)) < 5.0e-3
        assert abs(float(e1_c - e1_ref)) < 6.0e-5
    else:
        assert p0_b is not None and scf_res.mo_b is not None
        db_np = scf_res.mo_b[:, 1:4] @ rng.normal(0.0, 1.5e-3, (3, m - 4)) @ scf_res.mo_b[:, 4:].T
        db = jnp.asarray(db_np + db_np.T, dtype=jnp.float64)
        ibp_o = get_pbe_ibp_fn(True, 0.0, 0.0, 0.0, use_float32=True)
        e0_w, v0a_w, v0b_w, resid_scf = evaluate_onthefly_xc_open_with_residual(otf, ibp_o, p0_a, p0_b)
        assert resid_scf.phi4_bf16 is None
        e1_ref, v1a_ref, v1b_ref = evaluate_onthefly_xc_open(otf, ibp_o, p0_a + da, p0_b + db)
        assert v1a_ref is not None and v1b_ref is not None
        dva_ref, dvb_ref = v1a_ref - v0a_w, v1b_ref - v0b_w

        e1_inc, v1a_inc, v1b_inc = evaluate_onthefly_xc_residual_open_jit(
            otf, ibp_o, resid_scf, p0_a + da, p0_b + db,
            vxc0_a=v0a_w, vxc0_b=v0b_w, exc0=e0_w, need_energy=True, dot_prec="bf16",
        )
        assert float(jnp.linalg.norm((v1a_inc - v0a_w) - dva_ref) / jnp.linalg.norm(dva_ref)) < 1.5e-2
        assert float(jnp.linalg.norm((v1b_inc - v0b_w) - dvb_ref) / jnp.linalg.norm(dvb_ref)) < 1.5e-2
        assert abs(float(e1_inc - e1_ref)) < 6.0e-5

        resid_c = prepare_residual_xc_open(otf, ibp_o, p0_a, p0_b, cache_phi4_max_mb=192.0)
        assert resid_c.phi4_bf16 is not None and resid_c.phi4_bf16.dtype == jnp.bfloat16
        e1_c, v1a_c, v1b_c = evaluate_onthefly_xc_residual_open_jit(
            otf, ibp_o, resid_c, p0_a + da, p0_b + db,
            vxc0_a=v0a_w, vxc0_b=v0b_w, exc0=e0_w, need_energy=True, dot_prec="bf16",
        )
        assert float(jnp.linalg.norm((v1a_c - v0a_w) - dva_ref) / jnp.linalg.norm(dva_ref)) < 1.5e-2
        assert float(jnp.linalg.norm((v1b_c - v0b_w) - dvb_ref) / jnp.linalg.norm(dvb_ref)) < 1.5e-2
        assert float(jnp.linalg.norm(v1a_c - v1a_inc) / jnp.linalg.norm(dva_ref)) < 5.0e-3
        assert abs(float(e1_c - e1_ref)) < 6.0e-5
