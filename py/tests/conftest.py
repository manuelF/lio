"""Shared pytest configuration and path constants for ``lio_jax`` domain tests."""

from __future__ import annotations

from pathlib import Path
import sys

TESTS_DIR = Path(__file__).resolve().parent
PY_DIR = TESTS_DIR.parent
REPO_ROOT = PY_DIR.parent
LIO_TEST_DIR = REPO_ROOT / "test" / "LIO_test"

if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))
