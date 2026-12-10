"""Tests for `lio_jax.viz` bond/fragment perception and dataset preparation scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def test_chlorophyll_sdf_parser_and_mg_basis_load():
    from scripts.fetch_chlorophyll import (
        align_chlorin_frame,
        parse_v2000_sdf,
        truncate_phytol_tail,
        validate_chlorophyll_geometry,
    )

    from lio_jax.core.basis import load_basis_sets
    from lio_jax.core.constants import SYMBOL_TO_Z
    from lio_jax.viz.animate import detect_bonds_and_fragments

    sdf_p = Path(__file__).resolve().parents[3] / "test/LIO_test/25_Chlorophyll_TDDFT/CLA_ideal.sdf"
    if not sdf_p.is_file():
        pytest.skip("CLA_ideal.sdf not present locally")
    syms, coords, bonds = parse_v2000_sdf(sdf_p.read_text())
    assert len(syms) == 137
    syms_t, coords_t, bonds_t = truncate_phytol_tail(syms, coords, bonds)
    assert len(syms_t) == 82
    aligned = align_chlorin_frame(syms_t, coords_t, bonds_t)
    info = validate_chlorophyll_geometry(syms_t, aligned)
    assert info["formula"] == "C36 H36 Mg1 N4 O5"
    assert info["n_elec"] == 332 and info["nco"] == 166
    assert float(np.linalg.norm(aligned[syms_t.index("Mg")])) < 1e-12

    iz = np.array([SYMBOL_TO_Z[s.upper()] for s in syms_t], dtype=np.int32)
    ao, aux = load_basis_sets(iz, basis_set="DZVP", fitting_set="DZVP Coulomb Fitting", int_basis=True)
    assert ao.num_functions == 766 and aux.num_functions == 1713
    meta = detect_bonds_and_fragments(aligned, iz, "chlorophyll")
    assert meta["fe_idx"] == syms_t.index("Mg")
    assert len(meta["coord_bonds"]) == 4
    assert any("Mg" in nm for nm, _, _ in meta["fragments"])

