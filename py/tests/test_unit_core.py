"""Unit tests for core mathematical primitives, parsers, grid, and PBE XC in `lio_jax`."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import hyp1f1

from lio_jax.core.basis import load_basis_sets
from lio_jax.core.timers import HierarchicalTimer
from lio_jax.xc.grid import build_dft_grid
from lio_jax.integrals import compute_nuclear_repulsion, compute_one_electron_integrals
from lio_jax.integrals.boys import boys_all
from lio_jax.interfaces.input_parser import read_namelist_file, read_xyz_coords
from lio_jax.interfaces.restart import read_restart_with_mos
from lio_jax.xc import (
    build_xc_cache,
    evaluate_xc_closed,
    evaluate_xc_forces,
    evaluate_xc_open,
)
from lio_jax.xc.functionals import pbe_closed_pointwise, pbe_open_pointwise
from lio_jax.xc.lebedev import build_lebedev_grid
from lio_jax.xc.pallas_kernels import (
    build_pallas_sparse_data,
    evaluate_pallas_xc_closed,
    evaluate_pallas_xc_forces,
    evaluate_pallas_xc_open,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_boys_accuracy_all_regimes() -> None:
    t_vals = np.array([0.0, 1e-12, 1e-6, 0.1, 1.5, 10.0, 17.99, 18.0, 18.01, 35.0, 120.0])
    got = np.asarray(boys_all(jnp.asarray(t_vals), 6))
    for n in range(7):
        ref = hyp1f1(n + 0.5, n + 1.5, -t_vals) / (2 * n + 1)
        np.testing.assert_allclose(got[:, n], ref, rtol=1e-13, atol=1e-15)


def test_lebedev_grids_partition_and_spherical_moments() -> None:
    for n_ang in (50, 116, 194):
        e, w = build_lebedev_grid(n_ang)
        assert e.shape == (n_ang, 3)
        np.testing.assert_allclose(np.sum(e * e, axis=-1), 1.0, atol=1e-11)
        np.testing.assert_allclose(np.sum(w), 4.0 * np.pi, rtol=1e-11)
        # Odd moments vanish; x^2 integral over unit sphere = 4*pi/3
        np.testing.assert_allclose(np.sum(w[:, None] * e, axis=0), 0.0, atol=1e-11)
        np.testing.assert_allclose(np.sum(w[:, None] * (e * e), axis=0), 4.0 * np.pi / 3.0, rtol=1e-10)


def test_pbe_open_matches_closed_for_unpolarized_density() -> None:
    rho = jnp.array([1e-4, 0.02, 0.5, 3.2], dtype=jnp.float64)
    grad = jnp.array(
        [[1e-5, -2e-5, 3e-5], [0.01, -0.02, 0.015], [0.3, 0.1, -0.2], [-1.2, 0.8, 0.5]],
        dtype=jnp.float64,
    )
    hess1 = jnp.array(
        [[1e-4, 2e-4, -1e-4], [-0.05, 0.02, 0.01], [-0.8, -0.4, 0.2], [5.0, -3.0, 2.0]],
        dtype=jnp.float64,
    )
    hess2 = jnp.array(
        [[2e-5, -1e-5, 1e-5], [0.01, -0.01, 0.005], [0.1, -0.2, 0.05], [-0.5, 0.4, -0.3]],
        dtype=jnp.float64,
    )
    exc_cs, v_cs = pbe_closed_pointwise(rho, grad, hess1, hess2)
    exc_os, va_os, vb_os = pbe_open_pointwise(
        0.5 * rho, 0.5 * grad, 0.5 * hess1, 0.5 * hess2,
        0.5 * rho, 0.5 * grad, 0.5 * hess1, 0.5 * hess2,
    )
    np.testing.assert_allclose(np.asarray(exc_os), np.asarray(exc_cs), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(np.asarray(va_os), np.asarray(vb_os), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(va_os), np.asarray(v_cs), rtol=1e-5, atol=1e-7)


def test_fe3h2o6_basis_and_nuclear_energy() -> None:
    test_dir = REPO_ROOT / "test" / "LIO_test" / "02_Fe3H2O6"
    cfg = read_namelist_file(test_dir / "fe3h2o.in")
    geom = read_xyz_coords(test_dir / "fe3h2o.xyz", natom=cfg.natom, nsol=cfg.nsol)
    ao, aux = load_basis_sets(
        geom.iz, cfg.basis_set, cfg.fitting_set, cfg.int_basis, workdir=test_dir, liohome=REPO_ROOT
    )
    # Match exact basis counts from 02_Fe3H2O6/output.ok
    assert ao.num_functions == 140
    assert ao.nshell_by_l == (47, 15 * 3, 8 * 6)
    assert aux.num_functions == 307
    assert aux.nshell_by_l == (100, 23 * 3, 23 * 6)

    enuc, _ = compute_nuclear_repulsion(geom.iz, geom.rqm)
    # Current liosolo output (with CODATA BOHR = 0.529177210903): Nuclear = 697.367732
    np.testing.assert_allclose(enuc, 697.367732, atol=1e-6)

    s_mat, _, _ = compute_one_electron_integrals(ao, geom.iz, geom.rqm, normalize=True)
    # Uncontracted single-primitive d shells must have exact unit diagonal overlap (validating 1/sqrt(3) axial scale)
    d_start = ao.nshell_by_l[0] + ao.nshell_by_l[1]
    single_prim_d = [
        i for i in range(d_start, ao.num_functions) if ao.func_nprim[i] == 1
    ]
    np.testing.assert_allclose(np.diag(s_mat)[single_prim_d], 1.0, atol=1e-12)

    groups = build_dft_grid(geom.iz, geom.rqm, ao, igrid=2, little_cube_size=15.5, sphere_radius=0.5)
    assert len(groups) > 0

    # Validate MO-space XC fast path matches full AO density contraction & HierarchicalTimer output
    pa, pb, ca, cb = read_restart_with_mos(
        test_dir / "restart.in", m=ao.num_functions, nco=41, nunp=cfg.nunp, open_shell=True, indexii=ao.indexii
    )
    assert pb is not None and ca is not None and cb is not None
    cache = build_xc_cache(groups[:4], ao, geom.rqm, iexch=cfg.iexch, normalize=True, use_float32=False)

    tmr = HierarchicalTimer(level=2)
    tmr.start("Total")
    tmr.start("SCF")
    tmr.start("Exchange-correlation Fock")
    e_p, va_p, vb_p = evaluate_xc_open(cache, jnp.asarray(pa), jnp.asarray(pb), need_fock=True, need_energy=True)
    e_m, va_m, vb_m = evaluate_xc_open(
        cache,
        jnp.asarray(pa),
        jnp.asarray(pb),
        need_fock=True,
        need_energy=True,
        mo_occ_a=jnp.asarray(ca),
        mo_occ_b=jnp.asarray(cb),
    )
    tmr.pause("Exchange-correlation Fock", sync_after=(va_m, vb_m))
    tmr.pause("SCF")
    tmr.pause("Total")

    np.testing.assert_allclose(float(e_m), float(e_p), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(va_m), np.asarray(va_p), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.asarray(vb_m), np.asarray(vb_p), rtol=1e-11, atol=1e-12)
    summary = tmr.format_summary()
    assert "LIO TIMING INFORMATION:" in summary
    assert "Exchange-correlation Fock" in summary


def test_pallas_sparse_xc_matches_reference_fe3h2o6() -> None:
    """Validate Pallas block-sparse closed/open XC energy, Fock, MO/AO spin boundaries, and forces."""
    if jax.default_backend() != "gpu":
        pytest.skip("Pallas GPU XC test requires GPU backend")

    test_dir = REPO_ROOT / "test" / "LIO_test" / "02_Fe3H2O6"
    cfg = read_namelist_file(test_dir / "fe3h2o.in")
    geom = read_xyz_coords(test_dir / "fe3h2o.xyz", natom=cfg.natom, nsol=cfg.nsol)
    ao, _ = load_basis_sets(
        geom.iz, cfg.basis_set, cfg.fitting_set, cfg.int_basis, workdir=test_dir, liohome=REPO_ROOT
    )
    groups = build_dft_grid(geom.iz, geom.rqm, ao, igrid=2, little_cube_size=15.5, sphere_radius=0.5)
    # Subset covering small & large PointGroups for fast unit verification
    sub_groups = groups[:8]
    m = ao.num_functions

    pa, pb, ca, cb = read_restart_with_mos(
        test_dir / "restart.in", m=m, nco=41, nunp=cfg.nunp, open_shell=True, indexii=ao.indexii
    )
    assert pb is not None and ca is not None and cb is not None

    ref_cache = build_xc_cache(sub_groups, ao, geom.rqm, iexch=cfg.iexch, normalize=True, use_float32=True)
    pdata = build_pallas_sparse_data(sub_groups, ao, geom.rqm, normalize=True)

    # Force MO path in addition to AO path by testing directly & via a low-mean_m_eff copy
    pa_j, pb_j = jnp.asarray(pa, dtype=jnp.float32), jnp.asarray(pb, dtype=jnp.float32)
    ca_j, cb_j = jnp.asarray(ca, dtype=jnp.float32), jnp.asarray(cb, dtype=jnp.float32)

    # 1. Open-shell physical MO case: nco_a=41 (<64) and nco_a+nco_b=87 (>64)
    e_ref, va_ref, vb_ref = evaluate_xc_open(ref_cache, pa_j, pb_j, need_fock=True, need_energy=True)
    assert va_ref is not None and vb_ref is not None
    e_ao, va_ao, vb_ao = evaluate_pallas_xc_open(pdata, pbe_open_pointwise, pa_j, pb_j, need_fock=True, need_energy=True)
    e_mo, va_mo, vb_mo = evaluate_pallas_xc_open(
        pdata, pbe_open_pointwise, pa_j, pb_j, need_fock=True, need_energy=True, mo_occ_a=ca_j, mo_occ_b=cb_j
    )
    assert va_ao is not None and vb_ao is not None and va_mo is not None and vb_mo is not None
    assert abs(float(e_ao) - float(e_ref)) < 5.0e-6
    assert abs(float(e_mo) - float(e_ref)) < 5.0e-6
    e_ao_rep, _, _ = evaluate_pallas_xc_open(
        pdata, pbe_open_pointwise, pa_j, pb_j, need_fock=False, need_energy=True
    )
    e_mo_rep, _, _ = evaluate_pallas_xc_open(
        pdata, pbe_open_pointwise, pa_j, pb_j, need_fock=False, need_energy=True, mo_occ_a=ca_j, mo_occ_b=cb_j
    )
    assert float(e_ao_rep) == float(e_ao)
    assert float(e_mo_rep) == float(e_mo)
    np.testing.assert_allclose(np.asarray(va_ao), np.asarray(va_ref), atol=5.0e-5)
    np.testing.assert_allclose(np.asarray(vb_ao), np.asarray(vb_ref), atol=5.0e-5)
    np.testing.assert_allclose(np.asarray(va_mo), np.asarray(va_ref), atol=5.0e-5)
    np.testing.assert_allclose(np.asarray(vb_mo), np.asarray(vb_ref), atol=5.0e-5)

    # Verify need_fock=False and need_energy=False branches
    e_only, va_none, vb_none = evaluate_pallas_xc_open(
        pdata, pbe_open_pointwise, pa_j, pb_j, need_fock=False, need_energy=True, mo_occ_a=ca_j, mo_occ_b=cb_j
    )
    assert va_none is None and vb_none is None
    assert abs(float(e_only) - float(e_ref)) < 5.0e-6
    e_zero, va_nf, vb_nf = evaluate_pallas_xc_open(
        pdata, pbe_open_pointwise, pa_j, pb_j, need_fock=True, need_energy=False, mo_occ_a=ca_j, mo_occ_b=cb_j
    )
    assert float(e_zero) == 0.0 and va_nf is not None and vb_nf is not None
    np.testing.assert_allclose(np.asarray(va_nf), np.asarray(va_mo), atol=1.0e-6)

    # 2. Spin-boundary test: nco_a=64, nco_b=64 (aligned 64) and nco_a=32, nco_b=32 (aligned 32)
    rng = np.random.default_rng(123)
    for na_test, nb_test in ((64, 64), (32, 32)):
        ca_t = jnp.asarray(rng.standard_normal((m, na_test)) * 0.03, dtype=jnp.float32)
        cb_t = jnp.asarray(rng.standard_normal((m, nb_test)) * 0.03, dtype=jnp.float32)
        pa_t, pb_t = ca_t @ ca_t.T, cb_t @ cb_t.T
        er, var, vbr = evaluate_xc_open(ref_cache, pa_t, pb_t, need_fock=True, need_energy=True)
        em, vam, vbm = evaluate_pallas_xc_open(
            pdata, pbe_open_pointwise, pa_t, pb_t, need_fock=True, need_energy=True, mo_occ_a=ca_t, mo_occ_b=cb_t
        )
        assert abs(float(em) - float(er)) < 5.0e-6
        np.testing.assert_allclose(np.asarray(vam), np.asarray(var), atol=5.0e-5)
        np.testing.assert_allclose(np.asarray(vbm), np.asarray(vbr), atol=5.0e-5)

    # 3. Closed-shell MO & AO parity
    p_cs = pa_j + pb_j
    ca_cs = jnp.asarray(ca[:, :41] * np.sqrt(2.0), dtype=jnp.float32)
    p_cs_mo = ca_cs @ ca_cs.T
    e_cs_ref, v_cs_ref = evaluate_xc_closed(ref_cache, p_cs_mo, need_fock=True, need_energy=True)
    e_cs_ao, v_cs_ao = evaluate_pallas_xc_closed(pdata, pbe_closed_pointwise, p_cs_mo, need_fock=True, need_energy=True)
    e_cs_mo, v_cs_mo = evaluate_pallas_xc_closed(
        pdata, pbe_closed_pointwise, p_cs_mo, need_fock=True, need_energy=True, mo_occ=ca_cs
    )
    assert abs(float(e_cs_ao) - float(e_cs_ref)) < 5.0e-6
    assert abs(float(e_cs_mo) - float(e_cs_ref)) < 5.0e-6
    np.testing.assert_allclose(np.asarray(v_cs_ao), np.asarray(v_cs_ref), atol=5.0e-5)
    np.testing.assert_allclose(np.asarray(v_cs_mo), np.asarray(v_cs_ref), atol=5.0e-5)

    # 4. Open-shell & closed-shell XC nuclear forces parity
    g_os_ref = evaluate_xc_forces(ref_cache, ao.func_atom, len(geom.iz), pa_j, pb_j)
    f_os_mu = np.asarray(evaluate_pallas_xc_forces(pdata, pbe_open_pointwise, pa_j, pb_j))
    g_os_pal = np.zeros_like(g_os_ref)
    np.add.at(g_os_pal, ao.func_atom, f_os_mu)
    np.testing.assert_allclose(g_os_pal, g_os_ref, atol=5.0e-5)

    g_cs_ref = evaluate_xc_forces(ref_cache, ao.func_atom, len(geom.iz), p_cs)
    f_cs_mu = np.asarray(evaluate_pallas_xc_forces(pdata, pbe_closed_pointwise, p_cs))
    g_cs_pal = np.zeros_like(g_cs_ref)
    np.add.at(g_cs_pal, ao.func_atom, f_cs_mu)
    np.testing.assert_allclose(g_cs_pal, g_cs_ref, atol=5.0e-5)


def test_protocol_adapters_and_extra_force_terms() -> None:
    """Verify HamiltonianTerm/ForceContributor adapters and custom extra_force_terms dispatch."""
    from lio_jax.core.config import LioConfig, SystemGeometry
    from lio_jax.core.constants import BOHR
    from lio_jax.core.protocols import ForceContributor, HamiltonianTerm
    from lio_jax.env.dftd3 import compute_dftd3
    from lio_jax.env.terms import (
        DFTD3ForceContributor,
        ECPForceContributor,
        HubbardUHamiltonianTerm,
        PCMForceContributor,
        PCMHamiltonianTerm,
        PolarizableMMForceContributor,
        PolarizableMMHamiltonianTerm,
    )
    from lio_jax.forces import build_energy_weighted_density, compute_all_forces
    from lio_jax.scf import run_scf

    for cls in (HubbardUHamiltonianTerm, PCMHamiltonianTerm, PolarizableMMHamiltonianTerm):
        assert issubclass(cls, HamiltonianTerm)
    for cls in (
        ECPForceContributor,
        DFTD3ForceContributor,
        PCMForceContributor,
        PolarizableMMForceContributor,
    ):
        assert issubclass(cls, ForceContributor)

    iz = np.array([8, 1, 1], dtype=np.int32)
    rqm = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]) / BOHR
    _, grad_d3_ref = compute_dftd3(iz, rqm, need_grad=True)
    d3_term = DFTD3ForceContributor(iz=iz, rqm=rqm)
    assert isinstance(d3_term, ForceContributor)
    g_qm_d3, g_mm_d3 = d3_term.evaluate_forces(np.zeros((1, 1)))
    assert g_mm_d3 is None
    np.testing.assert_allclose(g_qm_d3, grad_d3_ref, atol=1e-14)

    class _ConstantForceTerm:
        timer_label = "Custom Force Term"

        def __init__(self, delta_qm: np.ndarray) -> None:
            self._delta_qm = delta_qm

        def evaluate_forces(
            self, rho_a: np.ndarray, rho_b: np.ndarray | None = None
        ) -> tuple[np.ndarray, np.ndarray | None]:
            return self._delta_qm, None

    ao_b, aux_b = load_basis_sets(iz, "6-31G*", "DGauss A2 DFT Coulomb Fitting")
    cfg = LioConfig(natom=3, iexch=9, igrid=1, igrid2=1, nmax=60, told=1e-6, timers=0)
    cfg.reconcile()
    geom = SystemGeometry(
        iz=iz, rqm=rqm, rmm=np.zeros((0, 3)), pc_mm=np.zeros((0,)), geom_center=np.zeros(3)
    )
    res = run_scf(cfg, geom, ao_b, aux_b)
    w_mat = build_energy_weighted_density(res.eorbs_a, res.mo_a, res.nco)
    g_base, _ = compute_all_forces(
        ao_b, aux_b, res.coulomb, res.xc_cache_final, iz, rqm, res.rho_a, None, w_mat
    )
    delta = np.array([[0.01, -0.02, 0.03], [-0.01, 0.0, 0.0], [0.0, 0.02, -0.03]])
    custom = _ConstantForceTerm(delta)
    assert isinstance(custom, ForceContributor)
    g_plus, _ = compute_all_forces(
        ao_b,
        aux_b,
        res.coulomb,
        res.xc_cache_final,
        iz,
        rqm,
        res.rho_a,
        None,
        w_mat,
        extra_force_terms=(custom,),
    )
    np.testing.assert_allclose(g_plus - g_base, delta, atol=1e-12)
