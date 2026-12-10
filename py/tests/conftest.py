"""Shared pytest configuration, path constants, and TDDFT system fixtures."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

TESTS_DIR = Path(__file__).resolve().parent
PY_DIR = TESTS_DIR.parent
REPO_ROOT = PY_DIR.parent
LIO_TEST_DIR = REPO_ROOT / "test" / "LIO_test"

if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))


@pytest.fixture(scope="session")
def h2o_system():
    from lio_jax.dynamics.tddft_mo import prepare_tddft_system

    return prepare_tddft_system(
        LIO_TEST_DIR / "00_agua", "agua.in", "agua.xyz", basis_file="basis", xc_float32=False, sign=-1.0
    )


@pytest.fixture(scope="session")
def hcl_rks_system():
    from lio_jax.dynamics.tddft_mo import prepare_tddft_system

    return prepare_tddft_system(
        LIO_TEST_DIR / "05_TDDFTField", "chloride.in", "chloride.xyz", int_basis=True, xc_float32=True, sign=-1.0
    )


@pytest.fixture(scope="session")
def hcl_uks_system():
    from lio_jax.dynamics.tddft_mo import prepare_tddft_system

    return prepare_tddft_system(
        LIO_TEST_DIR / "07_TDDFTHCL", "chloride.in", "chloride.xyz", int_basis=True, xc_float32=False, sign=-1.0
    )
