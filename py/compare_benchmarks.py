#!/usr/bin/env python3
"""Head-to-head section timing & SCF iteration-count comparator: Legacy `liosolo` vs `liosolo_jax`.

Follows the project's Heme Lyapunov-chaos rule (`CLAUDE.md`):
  - Evaluates legacy Fortran/CUDA `liosolo` across `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS`
    in `{1, 4, 6, 8}` and computes median/range for iteration count and section timings.
  - Evaluates `py/liosolo_jax` (with warm `.jax-cache`, plus determinism check across OMP).
  - Parses the identical `LIO TIMING INFORMATION:` tree (`timers = 2`) and `[iter]` lines
    from both binaries to report cumulative seconds, per-iteration milliseconds, and deltas.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from typing import Any


PY_DIR = Path(__file__).resolve().parent
REPO_ROOT = PY_DIR.parent
LIO_TEST_DIR = REPO_ROOT / "test" / "LIO_test"
LIOSOLO_FORTRAN = REPO_ROOT / "liosolo" / "liosolo"
LIOSOLO_JAX = PY_DIR / "liosolo_jax"

SECTION_KEYS_INIT = [
    "ECP_full",
    "Initialize SCF",
    "1-e Fock",
    "Nuclear attraction",
    "Coulomb G matrix",
    "G invert",
    "Coulomb precalc",
    "Exchange-correlation grid setup",
    "Overlap diagonalization",
]

SECTION_KEYS_ITER = [
    "Iteration",
    "Fock integrals",
    "Coulomb fit + Fock",
    "Exchange-correlation Fock",
    "Fock matrix build",
    "SCF acceleration setup",
    "Conv setup - BChange AOtoON",
    "Conv setup - DIIS commut",
    "Conv setup - DIIS update_emat",
    "SCF acceleration",
    "SCF - Fock Diagonalization (sum)",
    "SCF - MOC base change (sum)",
    "Density build",
    "Rho update & check",
]

SECTION_KEYS_FINAL = [
    "Finalize SCF",
    "Exchange-correlation energy",
    "DFTD3 Energy",
    "Forces",
    "Overlap gradients",
    "Nuclear attraction gradients",
    "QM/MM gradients",
    "Coulomb+Exchange-correlation",
    "Coulomb gradients",
    "Exchange-correlation gradients",
    "ECP_grad",
    "DFTD3 Gradients",
    "TD - Exchange-correlation grid setup",
    "TD - TD Step",
]


def _ensure_timers_2(in_file: Path) -> None:
    text = in_file.read_text(encoding="utf-8")
    if re.search(r"(?im)^\s*timers\s*=", text):
        text = re.sub(r"(?im)^\s*timers\s*=\s*\d+", " timers = 2", text)
    else:
        text = re.sub(r"(?im)^(\s*&end\b)", " timers = 2\n\\1", text, count=1)
    in_file.write_text(text, encoding="utf-8")


def parse_lio_output(text: str) -> dict[str, Any]:
    """Extract iteration count, energies, `[iter]` steady stats, and `LIO TIMING INFORMATION:`."""
    m_convs = list(
        re.finditer(
            r"Convergence achieved in\s+(\d+)\s+iterations\.\s+Final energy\s+([0-9.+-]+)",
            text,
        )
    )
    n_iters = sum(int(m.group(1)) for m in m_convs) if m_convs else -1
    e_scf = float(m_convs[-1].group(2)) if m_convs else float("nan")

    def _grab_en(label: str) -> float | None:
        ms = re.findall(rf"^\s+{label}\s*=\s*([0-9.+-]+)", text, re.MULTILINE)
        return float(ms[-1]) if ms else None

    energies = {
        "total": _grab_en("Total energy"),
        "one_electron": _grab_en("One electron"),
        "coulomb": _grab_en("Coulomb"),
        "nuclear": _grab_en("Nuclear"),
        "xc": _grab_en("Exch\\. Corr\\."),
    }

    # Parse `LIO TIMING INFORMATION:` lines: `<indent><name>  <sec>s (<pct>% of <parent>)`
    timers_s: dict[str, float] = {}
    in_timing = False
    line_re = re.compile(r"^\s*([A-Za-z0-9_ /()+-]+?)\s+([0-9]+\.[0-9]+)s\s+\(")
    for line in text.splitlines():
        if "LIO TIMING INFORMATION:" in line:
            in_timing = True
            continue
        if in_timing:
            m_t = line_re.match(line)
            if m_t:
                timers_s[m_t.group(1).strip()] = float(m_t.group(2))

    # Parse `[iter]` per-step lines
    iter_re = re.compile(
        r"^\s*\[iter\]\s*(\d+)\s+fock=\s*([0-9.]+)\s+build=\s*([0-9.]+)\s+"
        r"accel=\s*([0-9.]+)\s+diag=\s*([0-9.]+)\s+rest=\s*([0-9.]+)\s+tot=\s*([0-9.]+)ms",
        re.MULTILINE,
    )
    iters_ms = [
        {
            "step": int(m.group(1)),
            "fock": float(m.group(2)),
            "build": float(m.group(3)),
            "accel": float(m.group(4)),
            "diag": float(m.group(5)),
            "rest": float(m.group(6)),
            "tot": float(m.group(7)),
        }
        for m in iter_re.finditer(text)
    ]

    steady = iters_ms[1:] if len(iters_ms) > 1 else iters_ms
    steady_stats = {}
    if steady:
        for k in ("fock", "build", "accel", "diag", "rest", "tot"):
            vals = [r[k] for r in steady]
            steady_stats[f"{k}_mean_ms"] = statistics.mean(vals)
            steady_stats[f"{k}_median_ms"] = statistics.median(vals)

    return {
        "n_iterations": n_iters,
        "scf_energy": e_scf,
        "energies": energies,
        "timers_s": timers_s,
        "iter1_ms": iters_ms[0] if iters_ms else None,
        "steady_iter_ms": steady_stats,
    }


def run_case_once(case_name: str, binary: Path, omp_threads: int) -> dict[str, Any]:
    src_dir = LIO_TEST_DIR / case_name
    tmp_parent = tempfile.mkdtemp(prefix=f"bench_{case_name}_{binary.name}_omp{omp_threads}_")
    try:
        tmp_root = Path(tmp_parent)
        (tmp_root / "liohome.sh").symlink_to(REPO_ROOT / "liohome.sh")
        (tmp_root / "dat").symlink_to(REPO_ROOT / "dat")
        (tmp_root / "tools").symlink_to(REPO_ROOT / "tools")
        tmp_test = tmp_root / "test"
        work_dir = tmp_test / "LIO_test" / case_name
        work_dir.mkdir(parents=True)
        (tmp_test / "tests_engine").symlink_to(REPO_ROOT / "test" / "tests_engine")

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
                if item.suffix == ".in" and item.name not in {"restart.in", "gamma.in", "field.in", "fieldaniso.in", "atombias.in"}:
                    _ensure_timers_2(dst)

        env = os.environ.copy()
        env["LIOBIN"] = str(binary)
        env["LIOHOME"] = str(REPO_ROOT)
        lib_dirs = f"{REPO_ROOT / 'g2g'}:{REPO_ROOT / 'lioamber'}"
        env["LD_LIBRARY_PATH"] = f"{lib_dirs}:{env.get('LD_LIBRARY_PATH', '')}"
        env["OMP_NUM_THREADS"] = str(omp_threads)
        env["OPENBLAS_NUM_THREADS"] = str(omp_threads)
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["JAX_COMPILATION_CACHE_DIR"] = str(PY_DIR / ".jax-cache")

        t0_wall = time.perf_counter()
        proc = subprocess.run(["./run.sh"], cwd=work_dir, env=env, capture_output=True, text=True)
        wall_run_s = time.perf_counter() - t0_wall
        if proc.returncode != 0:
            raise RuntimeError(f"{binary.name} failed in {case_name}: {proc.stderr}")

        chk = subprocess.run(["./check_test.py"], cwd=work_dir, env=env, capture_output=True, text=True)
        out_path = work_dir / "output"
        if not out_path.is_file():
            for alt in ("chain_edyn.out", "chain_grnd.out"):
                if (work_dir / alt).is_file():
                    out_path = work_dir / alt
                    break
        out_txt = out_path.read_text(encoding="utf-8", errors="replace") if out_path.is_file() else ""
        parsed = parse_lio_output(out_txt)
        parsed["wall_run_s"] = wall_run_s
        if "Total" not in parsed["timers_s"] or case_name == "14_Moviedens":
            parsed["timers_s"]["Total"] = wall_run_s
        parsed["omp_threads"] = omp_threads
        parsed["check_passed"] = chk.returncode == 0
        return parsed
    finally:
        shutil.rmtree(tmp_parent, ignore_errors=True)


def print_comparison_tables(case_name: str, fort_runs: list[dict[str, Any]], jax_runs: list[dict[str, Any]]) -> None:
    print(f"\n{'=' * 96}")
    print(f"  CASE: {case_name}")
    print(f"{'=' * 96}")

    # 1. Iteration Count & Total Wall Table across OMP
    print("\n### 1. Iteration Count, Basin Energy & Total Wall Time")
    print("| Engine & Config | Check | Iters | Total Energy (Ha) | Total Wall (s) | Steady Iter Median (ms) |")
    print("|---|---|---:|---:|---:|---:|")
    def _fmt_e(v: float | None) -> str:
        return f"{v:.6f}" if v is not None else "—"

    for r in fort_runs:
        tot_s = r["timers_s"].get("Total", float("nan"))
        med_ms = r["steady_iter_ms"].get("tot_median_ms", float("nan"))
        print(
            f"| Fortran+CUDA `liosolo` (OMP={r['omp_threads']}) | {'PASS' if r['check_passed'] else 'FAIL'} | "
            f"{r['n_iterations']} | {_fmt_e(r['energies']['total'])} | {tot_s:.3f} | {med_ms:.2f} |"
        )
    f_iters = [r["n_iterations"] for r in fort_runs]
    f_walls = [r["timers_s"].get("Total", 0.0) for r in fort_runs]
    f_meds = [r["steady_iter_ms"].get("tot_median_ms", 0.0) for r in fort_runs]
    f_etots = [r["energies"]["total"] for r in fort_runs if r["energies"]["total"] is not None]
    f_pass_n = sum(1 for r in fort_runs if r["check_passed"])
    f_pass_lbl = "PASS" if f_pass_n == len(fort_runs) else f"{f_pass_n}/{len(fort_runs)} PASS"
    print(
        f"| **Fortran+CUDA Median (range)** | **{f_pass_lbl}** | "
        f"**{statistics.median(f_iters):.1f}** ({min(f_iters)}–{max(f_iters)}) | "
        f"{_fmt_e(statistics.median(f_etots) if f_etots else None)} | "
        f"**{statistics.median(f_walls):.3f}** ({min(f_walls):.2f}–{max(f_walls):.2f}) | "
        f"**{statistics.median(f_meds):.2f}** |"
    )
    for idx, r in enumerate(jax_runs):
        tot_s = r["timers_s"].get("Total", float("nan"))
        med_ms = r["steady_iter_ms"].get("tot_median_ms", float("nan"))
        label = f"JAX GPU `liosolo_jax` (OMP={r['omp_threads']}, run {idx + 1})"
        print(
            f"| **{label}** | **{'PASS' if r['check_passed'] else 'FAIL'}** | "
            f"**{r['n_iterations']}** | {_fmt_e(r['energies']['total'])} | **{tot_s:.3f}** | **{med_ms:.2f}** |"
        )
    if len(jax_runs) > 1:
        j_iters = [r["n_iterations"] for r in jax_runs]
        j_walls = [r["timers_s"].get("Total", 0.0) for r in jax_runs]
        j_meds = [r["steady_iter_ms"].get("tot_median_ms", 0.0) for r in jax_runs]
        j_etots = [r["energies"]["total"] for r in jax_runs if r["energies"]["total"] is not None]
        j_pass_n = sum(1 for r in jax_runs if r["check_passed"])
        j_pass_lbl = "PASS" if j_pass_n == len(jax_runs) else f"{j_pass_n}/{len(jax_runs)} PASS"
        print(
            f"| **JAX GPU Median (range)** | **{j_pass_lbl}** | "
            f"**{statistics.median(j_iters):.1f}** ({min(j_iters)}–{max(j_iters)}) | "
            f"{_fmt_e(statistics.median(j_etots) if j_etots else None)} | "
            f"**{statistics.median(j_walls):.3f}** ({min(j_walls):.2f}–{max(j_walls):.2f}) | "
            f"**{statistics.median(j_meds):.2f}** |"
        )

    # Pick median-iter Fortran run (or OMP=4/6 closest to median) as representative section baseline,
    # AND normalize Iteration sub-timers per-iteration (ms/iter) so per-step speed is separated from iter-count!
    fort_sorted = sorted(fort_runs, key=lambda x: x["n_iterations"])
    fort_rep = fort_sorted[len(fort_sorted) // 2]
    jax_rep = jax_runs[-1]  # Warmest XLA cache run

    print(f"\n### 2. Initialization & Finalization Section Comparison (Seconds)")
    print(f"| Section | Fortran+CUDA (OMP={fort_rep['omp_threads']}) [s] | JAX GPU (Warm) [s] | Delta [s] | Ratio (JAX/Fort) |")
    print("|---|---:|---:|---:|---:|")
    for key in SECTION_KEYS_INIT + SECTION_KEYS_FINAL:
        fs = fort_rep["timers_s"].get(key, 0.0)
        js = jax_rep["timers_s"].get(key, 0.0)
        ratio = (js / fs) if fs > 1e-6 else float("nan")
        ratio_s = f"{ratio:.2f}x" if not (ratio != ratio) else "—"
        print(f"| {key} | {fs:.4f} | {js:.4f} | {js - fs:+.4f} | {ratio_s} |")

    fn = max(1, fort_rep["n_iterations"])
    jn = max(1, jax_rep["n_iterations"])
    # Note: in JAX, Iter 1 includes ~XLA executable deserialization from .jax-cache; also show cumulative ms/iter!
    print(
        f"\n### 3. Per-Iteration Section Comparison (Normalized ms/iter: Fortran {fn} iters vs JAX {jn} iters)"
    )
    print("| Iteration Section | Fortran+CUDA [ms/iter] | JAX GPU [ms/iter] | Delta [ms/iter] | Speedup (Fort/JAX) |")
    print("|---|---:|---:|---:|---:|")
    for key in SECTION_KEYS_ITER:
        f_ms = fort_rep["timers_s"].get(key, 0.0) * 1e3 / fn
        j_ms = jax_rep["timers_s"].get(key, 0.0) * 1e3 / jn
        sp = (f_ms / j_ms) if j_ms > 1e-4 else float("nan")
        sp_s = f"{sp:.2f}x" if not (sp != sp) else "—"
        print(f"| {key} | {f_ms:.2f} | {j_ms:.2f} | {j_ms - f_ms:+.2f} | {sp_s} |")

    print("\n### 4. Steady-State `[iter]` Median Comparison (`iters >= 2`, Excludes Iter-1 Warmup)")
    print("| `[iter]` Phase | Fortran+CUDA Median [ms] | JAX GPU Median [ms] | Delta [ms] | Speedup (Fort/JAX) |")
    print("|---|---:|---:|---:|---:|")
    for phase, label in (
        ("fock", "fock (RI-J + XC + E1)"),
        ("build", "build (Fock unpack/sum)"),
        ("accel", "accel (AO->ON + DIIS commut + EMAT)"),
        ("diag", "diag (Fock ON eigh)"),
        ("rest", "rest (DIIS extrap + MOC + Dens + Check)"),
        ("tot", "tot (Full Steady SCF Step)"),
    ):
        fm = fort_rep["steady_iter_ms"].get(f"{phase}_median_ms", 0.0)
        jm = jax_rep["steady_iter_ms"].get(f"{phase}_median_ms", 0.0)
        sp = (fm / jm) if jm > 1e-4 else float("nan")
        sp_s = f"{sp:.2f}x" if not (sp != sp) else "—"
        print(f"| {label} | {fm:.2f} | {jm:.2f} | {jm - fm:+.2f} | {sp_s} |")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=["02_Fe3H2O6", "13_Heme"])
    parser.add_argument("--omp", nargs="+", type=int, default=[1, 4, 6, 8])
    parser.add_argument("--jax-omp", nargs="+", type=int, default=[1, 4, 6, 8])
    parser.add_argument("--reuse-fortran", nargs="*", default=[])
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--out", default=str(PY_DIR / "benchmark_comparison.json"))
    args = parser.parse_args()

    cached_fortran: dict[str, list[dict[str, Any]]] = {}
    for rf in args.reuse_fortran:
        rf_path = Path(rf)
        if rf_path.is_file():
            data = json.loads(rf_path.read_text(encoding="utf-8"))
            for k, v in data.items():
                if isinstance(v, dict) and "fortran_cuda" in v:
                    cached_fortran[k] = v["fortran_cuda"]

    all_results: dict[str, Any] = {}
    for case in args.cases:
        if not args.no_warmup:
            print(f"\n>>> Running warmup for JAX XLA compilation cache on {case}...", flush=True)
            _ = run_case_once(case, LIOSOLO_JAX, omp_threads=1)

        if case in cached_fortran:
            print(f">>> Reusing saved Fortran+CUDA liosolo OMP sweep for {case}...", flush=True)
            fort_runs = cached_fortran[case]
        else:
            fort_runs = []
            for omp_n in args.omp:
                print(f">>> Running Fortran+CUDA liosolo on {case} (OMP={omp_n})...", flush=True)
                fort_runs.append(run_case_once(case, LIOSOLO_FORTRAN, omp_threads=omp_n))

        jax_runs = []
        for omp_n in args.jax_omp:
            print(f">>> Running Warm JAX GPU liosolo_jax on {case} (OMP={omp_n})...", flush=True)
            jax_runs.append(run_case_once(case, LIOSOLO_JAX, omp_threads=omp_n))

        all_results[case] = {"fortran_cuda": fort_runs, "jax_gpu": jax_runs}
        print_comparison_tables(case, fort_runs, jax_runs)

    Path(args.out).write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark comparison JSON to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
