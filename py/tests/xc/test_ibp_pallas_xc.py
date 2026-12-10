"""Unit & parity tests for Hessian-free IBP-GGA Pallas XC evaluation and forces."""

from __future__ import annotations

import numpy as np
import pytest

from lio_jax.backends.cuda_ffi import cuda_ffi_available
from lio_jax.core.basis import load_basis_sets
from lio_jax.core.constants import BOHR
from lio_jax.xc import (
    build_dft_grid,
    build_xc_cache,
    evaluate_xc_closed,
    evaluate_xc_forces,
    evaluate_xc_open,
)

ANG_TO_BOHR = 1.0 / BOHR


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI library not available")
def test_ibp_gga_pallas_xc_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-3 Hessian-free IBP-GGA Pallas XC matches Euler-Lagrange XC on closed & open-shell GGA energy + forces."""
    import lio_jax.xc.cache as xc_mod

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
