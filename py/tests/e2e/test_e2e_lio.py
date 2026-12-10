"""End-to-end validation tests for Phase 1–4 `LIO_test` cases.

Note:
- `08_CDFT` and `10_TB-DLVN` have stale Feb-2020 `*.ok` files generated before
  upstream fixes to `g2g/cpu/iteration.cpp:178` and `lioamber/tbdft_subs.f90:656`,
  so both Fortran+CUDA `liosolo` and `liosolo_jax` fail `check_test.py` on them;
  they are tested directly against physical constraints + CUDA `liosolo` parity
  in `test_phase4_features.py`.
- `12_Zn_timers` has `#$LIOBIN` commented out in `run.sh` (manual 2-step timer test).
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run_tests import run_single_e2e_case


@pytest.mark.parametrize(
    "case_name",
    [
        "00_agua",
        "01_OxyMol",
        "02_Fe3H2O6",
        "03_fosfatoQMMM",
        "04_ECP",
        "04_2_ECP",
        "05_TDDFTField",
        "06_QMinPcharges",
        "07_TDDFTHCL",
        "09_TBDFT",
        "11_LinearSearchRho",
        "13_Heme",
        "14_Moviedens",
        "15_TrpDFTD",
        "16_AoD_test",
    ],
)
def test_e2e_lio_case(case_name: str) -> None:
    passed, summary = run_single_e2e_case(case_name)
    assert passed, summary
