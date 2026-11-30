#!/usr/bin/env python3
"""Run large-scale LIO benchmarks under test/benchmarks/ and report timings & RSS."""

import argparse
import os
import re
import resource
import subprocess
import sys
import time


def lio_env(bench_root):
    repo_root = os.path.abspath(os.path.join(bench_root, "..", ".."))
    env = os.environ.copy()
    env["LIOBIN"] = os.path.join(repo_root, "liosolo", "liosolo")
    dirs = [os.path.join(repo_root, "g2g"), os.path.join(repo_root, "lioamber")]
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(([prev] if prev else []) + dirs)
    env["LIOHOME"] = repo_root
    return env


def parse_summary(output_text):
    pats = {
        "total":      r"^Total\s+([0-9.]+)s",
        "init_scf":   r"^\s+Initialize SCF\s+([0-9.]+)s",
        "xc_grid":    r"^\s+Exchange-correlation grid setup\s+([0-9.]+)s",
        "iter":       r"^\s+Iteration\s+([0-9.]+)s",
        "fock_diag":  r"^\s+SCF - Fock Diagonalization \(sum\)\s+([0-9.]+)s",
        "accel_set":  r"^\s+SCF acceleration setup\s+([0-9.]+)s",
        "xc_fock":    r"^\s+Exchange-correlation Fock\s+([0-9.]+)s",
        "forces":     r"^\s+Forces\s+([0-9.]+)s",
        "xc_grad":    r"^\s+Exchange-correlation gradients\s+([0-9.]+)s",
        "coul_grad":  r"^\s+Coulomb gradients\s+([0-9.]+)s",
        "qmmm_grad":  r"^\s+QM/MM gradients\s+([0-9.]+)s",
        "nuc_grad":   r"^\s+Nuclear attraction gradients\s+([0-9.]+)s",
    }
    res = {}
    for k, pat in pats.items():
        m = re.search(pat, output_text, re.M)
        if m:
            res[k] = float(m.group(1))
    m_e = re.search(r"Total energy\s*=\s*([-0-9.]+)", output_text)
    if m_e:
        res["energy"] = float(m_e.group(1))
    m_b = re.search(r"GPU cache budget:.*", output_text)
    if m_b:
        res["budget"] = m_b.group(0)
    return res


def main():
    parser = argparse.ArgumentParser(description="Run large-scale LIO benchmarks.")
    parser.add_argument("--filter_rx", default=".*",
                        help="Regex filter on benchmark directory name.")
    args = parser.parse_args()

    bench_root = os.path.dirname(os.path.abspath(__file__))
    subdirs = sorted(
        d for d in os.listdir(bench_root)
        if os.path.isdir(os.path.join(bench_root, d))
        and os.path.isfile(os.path.join(bench_root, d, "run.sh"))
        and re.search(args.filter_rx, d)
    )
    if not subdirs:
        print("No matching benchmarks found.")
        return 1

    env = lio_env(bench_root)
    failed = False

    for name in subdirs:
        bdir = os.path.join(bench_root, name)
        print(f"=== Running benchmark: {name} ===")
        t0 = time.perf_counter()
        proc = subprocess.run(
            ["/usr/bin/time", "-v", "./run.sh"],
            cwd=bdir, env=env, capture_output=True, text=True
        )
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"FAILED ({proc.returncode}): {name}")
            print(proc.stderr[-800:])
            failed = True
            continue

        rss_gb = 0.0
        m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr)
        if m_rss:
            rss_gb = int(m_rss.group(1)) / (1024.0 * 1024.0)

        out_path = os.path.join(bdir, "output")
        summary = parse_summary(open(out_path).read()) if os.path.isfile(out_path) else {}
        print(f"  Wall: {wall:.2f}s | LIO Total: {summary.get('total', 0):.2f}s | Peak RSS: {rss_gb:.2f} GB")
        if "budget" in summary:
            print(f"  {summary['budget']}")
        print(
            f"  Init: {summary.get('init_scf', 0):.2f}s (xc_grid={summary.get('xc_grid', 0):.2f}s) | "
            f"Iter: {summary.get('iter', 0):.2f}s (diag={summary.get('fock_diag', 0):.2f}s, "
            f"accel_setup={summary.get('accel_set', 0):.2f}s, xc={summary.get('xc_fock', 0):.2f}s)"
        )
        print(
            f"  Forces: {summary.get('forces', 0):.2f}s (xc={summary.get('xc_grad', 0):.2f}s, "
            f"coul={summary.get('coul_grad', 0):.2f}s, qmmm={summary.get('qmmm_grad', 0):.2f}s, "
            f"nuc={summary.get('nuc_grad', 0):.2f}s) | Energy: {summary.get('energy', 0):.6f} Eh"
        )

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
