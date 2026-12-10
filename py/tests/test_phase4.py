"""Unit & physical validation tests for Phase 4 capabilities (DFT-D3, SBKJC ECP, Becke/CDFT, TBDFT)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from lio_jax.core.basis import load_basis_sets
from lio_jax.env.dftd3 import compute_dftd3
from lio_jax.env.ecp import compute_ecp_forces, compute_ecp_integrals, load_ecp_data
from lio_jax.interfaces.input_parser import read_xyz_coords


PY_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PY_DIR.parent
LIO_TEST_DIR = REPO_ROOT / "test" / "LIO_test"


def test_dftd3_energy_and_analytic_grad_trp() -> None:
    """Verify `15_TrpDFTD` dispersion energy (`-0.022248` Ha) and `jax.grad` vs finite differences."""
    geom = read_xyz_coords(LIO_TEST_DIR / "15_TrpDFTD" / "trp.xyz", natom=32, nsol=0)
    assert geom.iz_orig is not None
    e_d3, grad_d3 = compute_dftd3(geom.iz_orig, geom.rqm, need_grad=True)
    assert grad_d3 is not None
    assert abs(e_d3 - (-0.022248)) < 2.0e-6

    # Translational invariance (`sum_A dE/dR_A == 0`) & finite-difference check on Atom 0
    assert np.max(np.abs(np.sum(grad_d3, axis=0))) < 1.0e-12
    eps = 1.0e-5
    for crd in range(3):
        rp = geom.rqm.copy(); rp[0, crd] += eps
        rm = geom.rqm.copy(); rm[0, crd] -= eps
        ep, _ = compute_dftd3(geom.iz_orig, rp, need_grad=False)
        em, _ = compute_dftd3(geom.iz_orig, rm, need_grad=False)
        fd = (ep - em) / (2.0 * eps)
        assert abs(grad_d3[0, crd] - fd) < 1.0e-9


def test_ecp_integrals_and_forces_cl2() -> None:
    """Verify SBKJC core reassignment, symmetry, and translational-invariant ECP forces on `04_ECP`."""
    cl2_dir = LIO_TEST_DIR / "04_ECP"
    geom = read_xyz_coords(cl2_dir / "cl2.xyz", natom=2, nsol=0)
    assert geom.iz_orig is not None
    ao_basis, _ = load_basis_sets(geom.iz_orig, basis_set="DZVP", int_basis=True, normalize=True, workdir=cl2_dir)
    ecp_data = load_ecp_data("SBKJC", [17], geom.iz_orig, workdir=cl2_dir)
    assert list(ecp_data.iz_eff) == [7, 7]

    v_ecp = compute_ecp_integrals(ecp_data, ao_basis, geom.rqm)
    assert np.all(np.isfinite(v_ecp))
    assert np.linalg.norm(v_ecp) > 1.0

    rng = np.random.default_rng(42)
    p_pack = rng.normal(size=v_ecp.shape[0])
    g_ecp = compute_ecp_forces(ecp_data, ao_basis, geom.rqm, p_pack)
    assert np.max(np.abs(np.sum(g_ecp, axis=0))) < 1.0e-12

    eps = 1.0e-5
    rp = geom.rqm.copy(); rp[0, 0] += eps
    rm = geom.rqm.copy(); rm[0, 0] -= eps
    ep = float(np.dot(p_pack, compute_ecp_integrals(ecp_data, ao_basis, rp)))
    em = float(np.dot(p_pack, compute_ecp_integrals(ecp_data, ao_basis, rm)))
    assert abs(g_ecp[0, 0] - (ep - em) / (2.0 * eps)) < 1.0e-7


def test_cdft_physical_constraints_and_gpu_parity() -> None:
    """Verify `08_CDFT` enforces exact Becke region charges `(-1, 0, 0)` and matches physical CUDA `liosolo`."""
    src_dir = LIO_TEST_DIR / "08_CDFT"
    tmp_root = Path(tempfile.mkdtemp(prefix="lio_jax_08_cdft_test_"))
    try:
        (tmp_root / "liohome.sh").symlink_to(REPO_ROOT / "liohome.sh")
        (tmp_root / "dat").symlink_to(REPO_ROOT / "dat")
        tmp_dir = tmp_root / "test" / "LIO_test" / "08_CDFT"
        tmp_dir.mkdir(parents=True)
        for item in src_dir.iterdir():
            if item.is_file() and item.suffix in {".in", ".xyz", ".sh"}:
                shutil.copy2(item, tmp_dir / item.name)
        env = os.environ.copy()
        env["LIOBIN"] = str(PY_DIR / "liosolo_jax")
        env["LIOHOME"] = str(REPO_ROOT)
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["JAX_COMPILATION_CACHE_DIR"] = str(PY_DIR / ".jax-cache")

        proc = subprocess.run(
            ["./run.sh"],
            cwd=tmp_dir,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr + "\n" + (tmp_dir / "output").read_text(encoding="utf-8", errors="replace")

        # Parse generated `becke` charges
        b_vals = []
        for ln in (tmp_dir / "becke").read_text(encoding="utf-8").splitlines():
            parts = ln.split()
            if len(parts) == 3 and parts[0].isdigit():
                b_vals.append(float(parts[2]))
        assert len(b_vals) == 10

        # Region 1 = Atom 10 (`idx 9`), target = -1.0
        # Region 2 = Atom 9  (`idx 8`), target =  0.0
        # Region 3 = Atoms 1..8 (`0..7`), target = 0.0
        assert abs(b_vals[9] - (-1.0)) < 1.0e-4
        assert abs(b_vals[8] - 0.0) < 1.0e-4
        assert abs(sum(b_vals[:8]) - 0.0) < 1.0e-4
        assert abs(sum(b_vals) - (-1.0)) < 1.0e-5

        # Also compare against CUDA `liosolo` if binary is present (`g2g/cuda/kernels/becke.h:70`)
        fort_bin = REPO_ROOT / "liosolo" / "liosolo"
        if fort_bin.is_file():
            tmp_fort_root = Path(tempfile.mkdtemp(prefix="lio_fort_08_cdft_"))
            try:
                (tmp_fort_root / "liohome.sh").symlink_to(REPO_ROOT / "liohome.sh")
                (tmp_fort_root / "dat").symlink_to(REPO_ROOT / "dat")
                tmp_fort = tmp_fort_root / "test" / "LIO_test" / "08_CDFT"
                tmp_fort.mkdir(parents=True)
                for item in src_dir.iterdir():
                    if item.is_file() and item.suffix in {".in", ".xyz", ".sh"}:
                        shutil.copy2(item, tmp_fort / item.name)
                env_f = env.copy()
                env_f["LIOBIN"] = str(fort_bin)
                env_f["LD_LIBRARY_PATH"] = f"{REPO_ROOT / 'g2g'}:{REPO_ROOT / 'lioamber'}:{env_f.get('LD_LIBRARY_PATH', '')}"
                pf = subprocess.run(["./run.sh"], cwd=tmp_fort, env=env_f, capture_output=True, text=True)
                assert pf.returncode == 0
                bf_vals = [
                    float(ln.split()[2])
                    for ln in (tmp_fort / "becke").read_text(encoding="utf-8").splitlines()
                    if len(ln.split()) == 3 and ln.split()[0].isdigit()
                ]
                assert np.max(np.abs(np.array(b_vals) - np.array(bf_vals))) < 5.0e-3
            finally:
                shutil.rmtree(tmp_fort_root, ignore_errors=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_tb_dlvn_dipole_and_gpu_parity() -> None:
    """Verify `10_TB-DLVN` passes `dipole.Check('td')` and matches physical CUDA `liosolo` to `< 1.5e-4` Ha."""
    src_dir = LIO_TEST_DIR / "10_TB-DLVN"
    tmp_root = Path(tempfile.mkdtemp(prefix="lio_jax_10_tbdlvn_test_"))
    try:
        (tmp_root / "liohome.sh").symlink_to(REPO_ROOT / "liohome.sh")
        (tmp_root / "dat").symlink_to(REPO_ROOT / "dat")
        (tmp_root / "test" / "tests_engine").parent.mkdir(parents=True, exist_ok=True)
        (tmp_root / "test" / "tests_engine").symlink_to(REPO_ROOT / "test" / "tests_engine")
        tmp_dir = tmp_root / "test" / "LIO_test" / "10_TB-DLVN"
        tmp_dir.mkdir(parents=True)
        for item in src_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, tmp_dir / item.name)

        env = os.environ.copy()
        env["LIOBIN"] = str(PY_DIR / "liosolo_jax")
        env["LIOHOME"] = str(REPO_ROOT)
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["JAX_COMPILATION_CACHE_DIR"] = str(PY_DIR / ".jax-cache")

        proc = subprocess.run(["./run.sh"], cwd=tmp_dir, env=env, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

        # Verify `dipole_td` passes `tests_engine/dipole.py` against `dipole_td.ok`
        dip_chk = subprocess.run(
            ["python3", "-c", "import sys; sys.path.insert(0, '../../tests_engine'); import dipole; sys.exit(dipole.Check('td'))"],
            cwd=tmp_dir,
            env=env,
            capture_output=True,
            text=True,
        )
        assert dip_chk.returncode == 0, dip_chk.stdout + "\n" + dip_chk.stderr
        assert (tmp_dir / "currentTB").is_file()
        assert (tmp_dir / "mullikenTB").is_file()

        def _last_energies(out_file: Path) -> dict[str, float]:
            vals: dict[str, float] = {}
            for ln in out_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if "Total energy =" in ln:
                    vals["total"] = float(ln.split("=")[-1])
                elif "One electron =" in ln:
                    vals["e1"] = float(ln.split("=")[-1])
                elif "Coulomb      =" in ln:
                    vals["e2"] = float(ln.split("=")[-1])
                elif "Nuclear      =" in ln:
                    vals["enuc"] = float(ln.split("=")[-1])
                elif "Exch. Corr.  =" in ln:
                    vals["exc"] = float(ln.split("=")[-1])
            return vals

        jax_e = _last_energies(tmp_dir / "output")
        assert abs(jax_e["total"] - (-2.169962)) < 1.5e-4

        fort_bin = REPO_ROOT / "liosolo" / "liosolo"
        if fort_bin.is_file():
            tmp_fort_root = Path(tempfile.mkdtemp(prefix="lio_fort_10_tbdlvn_"))
            try:
                (tmp_fort_root / "liohome.sh").symlink_to(REPO_ROOT / "liohome.sh")
                (tmp_fort_root / "dat").symlink_to(REPO_ROOT / "dat")
                tmp_fort = tmp_fort_root / "test" / "LIO_test" / "10_TB-DLVN"
                tmp_fort.mkdir(parents=True)
                for item in src_dir.iterdir():
                    if item.is_file():
                        shutil.copy2(item, tmp_fort / item.name)
                env_f = env.copy()
                env_f["LIOBIN"] = str(fort_bin)
                env_f["LD_LIBRARY_PATH"] = f"{REPO_ROOT / 'g2g'}:{REPO_ROOT / 'lioamber'}:{env_f.get('LD_LIBRARY_PATH', '')}"
                pf = subprocess.run(["./run.sh"], cwd=tmp_fort, env=env_f, capture_output=True, text=True)
                assert pf.returncode == 0
                fort_e = _last_energies(tmp_fort / "output")
                assert abs(jax_e["total"] - fort_e["total"]) < 1.5e-4
                assert abs(jax_e["e1"] - fort_e["e1"]) < 1.5e-2
                assert abs(jax_e["e2"] - fort_e["e2"]) < 1.5e-2
            finally:
                shutil.rmtree(tmp_fort_root, ignore_errors=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
