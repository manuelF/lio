"""Tests for the AMBER `sander` QM/MM drop-in bridge (`py/amber_bridge/` & `lio_jax.amber_server`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

from lio_jax.interfaces.amber_server import (
    OP_FINALIZE,
    OP_INIT,
    OP_MM_FORCES,
    OP_OK,
    OP_QM_FORCES,
    OP_SCF,
    _recv_msg,
    _send_msg,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
BRIDGE_DIR = REPO_ROOT / "py" / "amber_bridge"
SANDER_BIN = Path(os.environ.get("AMBERHOME", "/media/manuel/storage/amber/ambertools26")) / "bin" / "sander"


def test_amber_server_ipc_water_qmmm(tmp_path: Path) -> None:
    """Verify binary pipe IPC protocol (INIT -> SCF -> QM/MM forces -> FINALIZE) on H2O + 1 MM water."""
    r_in, w_in = os.pipe()
    r_out, w_out = os.pipe()
    os.set_inheritable(r_in, True)
    os.set_inheritable(w_out, True)

    env = os.environ.copy()
    env["LIOHOME"] = str(REPO_ROOT)
    env["PYTHONPATH"] = str(REPO_ROOT / "py")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("JAX_COMPILATION_CACHE_DIR", str(REPO_ROOT / "py" / ".jax-cache"))

    proc = subprocess.Popen(
        [sys.executable, "-m", "lio_jax.interfaces.amber_server", "--fd-in", str(r_in), "--fd-out", str(w_out)],
        cwd=tmp_path,
        env=env,
        pass_fds=(r_in, w_out),
    )
    os.close(r_in)
    os.close(w_out)

    try:
        init_payload = json.dumps(
            {
                "natom": 3,
                "iz": [8, 1, 1],
                "nclatom": 3,
                "charge": 0,
                "basis": "basis",
                "fcoord": "qm.xyz",
                "fmulliken": "mulliken",
                "frestart": "restart.out",
                "frestartin": "restart.in",
                "verbose": False,
                "open_shell": False,
                "nmax": 100,
                "nunp": 0,
                "vcinp": False,
                "gold": 10.0,
                "told": 1.0e-6,
                "rmax": 16.0,
                "rmaxs": 5.0,
                "writexyz": False,
                "diis": True,
                "ndiis": 30,
                "iexch": 9,
                "igrid": 2,
                "igrid2": 2,
                "timedep": 0,
                "tdstep": 2.0e-3,
                "ntdstep": 1,
                "field": False,
                "a0": 1000.0,
                "epsilon": 1.0,
                "fx": 0.0,
                "fy": 0.0,
                "fz": 0.0,
                "nbch": 10,
                "propagator": 1,
                "writedens": False,
                "tdrestart": False,
            }
        ).encode("utf-8")
        _send_msg(w_in, OP_INIT, init_payload)
        op, _ = _recv_msg(r_out)
        assert op == OP_OK

        # QM water (Angstrom) + 1 TIP3P MM water (Angstrom + charge e)
        qm_ang = np.array(
            [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]],
            dtype="<f8",
        )
        cl_raw = np.array(
            [
                [0.0, 3.0, 0.0, -0.834],
                [0.757, 3.586, 0.0, 0.417],
                [-0.757, 3.586, 0.0, 0.417],
            ],
            dtype="<f8",
        )
        scf_payload = struct.pack("<i", 3) + qm_ang.tobytes() + cl_raw.tobytes()
        _send_msg(w_in, OP_SCF, scf_payload)
        op, resp = _recv_msg(r_out)
        assert op == OP_OK
        escf, _, _, _ = struct.unpack("<4d", resp)
        # PBE/DZVP water energy ~ -76.36 Ha
        assert -76.45 < escf < -76.25

        _send_msg(w_in, OP_QM_FORCES)
        op, qm_buf = _recv_msg(r_out)
        assert op == OP_OK
        dxyzqm = np.frombuffer(qm_buf, dtype="<f8").reshape(3, 3)

        _send_msg(w_in, OP_MM_FORCES, struct.pack("<i", 3))
        op, mm_buf = _recv_msg(r_out)
        assert op == OP_OK
        dxyzcl = np.frombuffer(mm_buf, dtype="<f8").reshape(3, 3)

        assert np.all(np.isfinite(dxyzqm)) and np.all(np.isfinite(dxyzcl))
        assert np.linalg.norm(dxyzcl) > 1.0e-4
        # Translational invariance: sum of all QM + MM forces ~ 0 (up to fixed-grid XC residual)
        net_force = dxyzqm.sum(axis=0) + dxyzcl.sum(axis=0)
        assert np.linalg.norm(net_force) < 1.0e-3

        _send_msg(w_in, OP_FINALIZE)
        op, _ = _recv_msg(r_out)
        assert op == OP_OK
    finally:
        os.close(w_in)
        os.close(r_out)
        assert proc.wait(timeout=30) == 0


@pytest.mark.skipif(
    not (SANDER_BIN.is_file() and (BRIDGE_DIR / "liblio-g2g.so").is_file()),
    reason="Requires AMBER sander compiled with -DLIO and built py/amber_bridge/liblio-g2g.so",
)
def test_sander_e2e_nh4_qmmm_parity_with_fortran_lio(tmp_path: Path) -> None:
    """Run the exact same AMBER `sander` binary on NH4+ + H2O QM/MM MD with Fortran LIO vs JAX LIO."""
    src_dir = REPO_ROOT / "test" / "AMBER_test" / "lennard_jones_switch"
    mdin_txt = """NH4+ QM/MM NVE 3-step parity test
&cntrl
   imin=0, ntx=1, irest=0, ntt=0, ifqnt=1,
   dt=0.0005, nstlim=3, cut=10.0, ioutfm=0,
   ntpr=1, ntwf=1, ntb=0, ntc=1, ntf=1,
&end
&qmmm
   qm_theory='EXTERN', qmmask=':1', qmcharge=+1, qmcut=15.0,
&end
&lio
   writexyz=.false., verbose=.false., DIIS=.true., ndiis=30,
   told=1.0D-6, Iexch=9, IGRID=2, IGRID2=2,
&end
"""
    lio_in_txt = """&lio
   int_basis = t,
   basis_set = "DZVP",
   max_function_exponent = 15,
   energy_all_iterations = t,
   min_points_per_cube = 1,
   little_cube_size = 10.0,
   sphere_radius = 0.6,
   writexyz = f,
   told = 1.0D-6,
&end
"""

    def _run(tag: str, ld_path: str) -> list[float]:
        d = tmp_path / tag
        d.mkdir()
        shutil.copy(src_dir / "NH4.prmtop", d / "nh4.prmtop")
        shutil.copy(src_dir / "NH4.rst7", d / "nh4.rst7")
        (d / "mdin").write_text(mdin_txt)
        (d / "lio.in").write_text(lio_in_txt)
        env = os.environ.copy()
        env["LIOHOME"] = str(REPO_ROOT)
        env["LD_LIBRARY_PATH"] = ld_path
        res = subprocess.run(
            [str(SANDER_BIN), "-O", "-i", "mdin", "-p", "nh4.prmtop", "-c", "nh4.rst7", "-o", "mdout"],
            cwd=d,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.returncode == 0
        body = (d / "mdout").read_text().split("A V E R A G E S")[0]
        return [float(ln.split("=")[1].strip()) for ln in body.splitlines() if "EXTERNESCF" in ln]

    f_escf = _run("fortran", f"{REPO_ROOT / 'lioamber'}:{REPO_ROOT / 'g2g'}")
    j_escf = _run("jax", str(BRIDGE_DIR))
    assert len(f_escf) == len(j_escf) == 4
    max_diff_kcal = max(abs(a - b) for a, b in zip(f_escf, j_escf, strict=True))
    assert max_diff_kcal < 0.01, f"Fortran vs JAX AMBER ESCF mismatch: {max_diff_kcal:.6f} kcal/mol"
