"""Unit tests for core mathematical primitives, parsers, grid, and PBE XC in `lio_jax`."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.special import hyp1f1

from lio_jax.basis import load_basis_sets
from lio_jax.boys import boys_all
from lio_jax.grid import build_dft_grid, build_lebedev_grid
from lio_jax.input_parser import read_namelist_file, read_xyz_coords
from lio_jax.integrals import compute_nuclear_repulsion, compute_one_electron_integrals
from lio_jax.restart import read_restart_with_mos
from lio_jax.timers import HierarchicalTimer
from lio_jax.xc import _pbe_closed_pointwise, _pbe_open_pointwise, build_xc_cache, evaluate_xc_open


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
    exc_cs, v_cs = _pbe_closed_pointwise(rho, grad, hess1, hess2)
    exc_os, va_os, vb_os = _pbe_open_pointwise(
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
