#!/usr/bin/env python3
"""Isolated end-to-end test runner for `lio_jax` against `test/LIO_test/` cases.

Copies/symlinks each target test directory into an isolated temporary workspace
so running `liosolo_jax` never collides with concurrent runs in `test/LIO_test/`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


PY_DIR = Path(__file__).resolve().parent
REPO_ROOT = PY_DIR.parent
LIO_TEST_DIR = REPO_ROOT / "test" / "LIO_test"
LIOBIN_JAX = PY_DIR / "liosolo_jax"


def run_single_e2e_case(case_name: str, keep_dir: bool = False) -> tuple[bool, str]:
    src_dir = LIO_TEST_DIR / case_name
    if not src_dir.is_dir():
        return False, f"Missing test directory: {src_dir}"

    tmp_parent = tempfile.mkdtemp(prefix=f"lio_jax_{case_name}_")
    try:
        # Mirror `test/LIO_test/<case_name>` depth relative to `test/tests_engine`
        tmp_test_root = Path(tmp_parent) / "test"
        work_dir = tmp_test_root / "LIO_test" / case_name
        work_dir.mkdir(parents=True)
        (tmp_test_root / "tests_engine").symlink_to(REPO_ROOT / "test" / "tests_engine")

        # Copy/symlink inputs (never copy stale generated outputs from src_dir)
        skip_names = {
            "output",
            "restart.out",
            "__pycache__",
            "forces",
            "Forces.log",
            "ECP_deriv_values",
            "dipole_moment",
            "dipole_moment_td",
            "mulliken",
            "mulliken_spin",
            "becke",
            "becke_spin",
            "currentTB",
            "mullikenTB",
            "fukui",
            "chain_grnd.out",
            "chain_edyn.out",
            "chain_1pic.out",
        }
        for item in src_dir.iterdir():
            if (
                item.name in skip_names
                or item.name.startswith("AMDuProf")
                or item.name.startswith("liomovie_")
                or item.name.startswith("frame")
            ):
                continue
            dst = work_dir / item.name
            if item.stat().st_size > 100_000:
                dst.symlink_to(item.resolve())
            elif item.is_file():
                shutil.copy2(item, dst)
                if item.suffix == ".ok":
                    raw_b = dst.read_bytes()
                    try:
                        raw_b.decode("utf-8")
                    except UnicodeDecodeError:
                        dst.write_text(raw_b.decode("utf-8", errors="replace"), encoding="utf-8")

        env = os.environ.copy()
        env["LIOBIN"] = str(LIOBIN_JAX)
        env["LIOHOME"] = str(REPO_ROOT)
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["JAX_COMPILATION_CACHE_DIR"] = str(PY_DIR / ".jax-cache")

        # Execute `./liosolo_jax` via bash -c referencing the exact CLI line in run.sh
        # (note: some `run.sh` scripts execute `source ../../../liohome.sh`, so symlink liohome.sh at root)
        (Path(tmp_parent) / "liohome.sh").symlink_to(REPO_ROOT / "liohome.sh")
        (Path(tmp_parent) / "dat").symlink_to(REPO_ROOT / "dat")
        (Path(tmp_parent) / "tools").symlink_to(REPO_ROOT / "tools")

        run_proc = subprocess.run(
            ["./run.sh"],
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
        )
        out_text = (work_dir / "output").read_text(encoding="utf-8") if (work_dir / "output").is_file() else ""
        if run_proc.returncode != 0:
            return False, (
                f"[{case_name}] run.sh failed (rc={run_proc.returncode}):\n"
                f"STDERR:\n{run_proc.stderr}\nOUTPUT:\n{out_text[-2000:]}"
            )

        chk_proc = subprocess.run(
            ["./check_test.py"],
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
        )
        passed = chk_proc.returncode == 0
        tail_lines = "\n".join(out_text.splitlines()[-20:])
        summary = (
            f"[{case_name}] {'PASS' if passed else 'FAIL'}\n"
            f"{chk_proc.stdout}{chk_proc.stderr}"
            f"--- Output Tail ---\n{tail_lines}\n"
        )
        return passed, summary
    finally:
        if not keep_dir:
            shutil.rmtree(tmp_parent, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LIO e2e tests using py/liosolo_jax.")
    parser.add_argument(
        "--filter_rx",
        default="^(02_Fe3H2O6|13_Heme)$",
        help="Regex matching test folder names in test/LIO_test/",
    )
    parser.add_argument("--keep", action="store_true", help="Keep temporary test directories")
    args = parser.parse_args()

    cases = sorted(
        d.name for d in LIO_TEST_DIR.iterdir()
        if d.is_dir() and re.search(args.filter_rx, d.name)
    )
    if not cases:
        print(f"No tests matched {args.filter_rx}")
        return 1

    all_ok = True
    for case in cases:
        ok, msg = run_single_e2e_case(case, keep_dir=args.keep)
        print(msg)
        all_ok = all_ok and ok

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
