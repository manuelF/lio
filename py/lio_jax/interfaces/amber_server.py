"""Persistent JAX LIO QM/MM worker server for AMBER `sander` (`py/amber_bridge/`).

Communicates with the thin Fortran/C shared-library shim (`liblio-g2g.so`) over
dedicated binary pipes (`--fd-in`, `--fd-out`), keeping JAX/XLA and GPU memory
warm across all AMBER MD steps with zero per-step PJRT startup cost and zero
`libpython` / CUDA runtime symbol conflicts inside `sander`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import struct
import sys
import traceback
from typing import NotRequired, TextIO, TypedDict

import jax
import numpy as np

from lio_jax.core.basis import BasisSetData, load_basis_sets
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.timers import HierarchicalTimer
from lio_jax.env.ecp import ECPData
from lio_jax.forces import build_energy_weighted_density, compute_all_forces
from lio_jax.interfaces.input_parser import read_namelist_file
from lio_jax.interfaces.restart import write_restart
from lio_jax.properties import (
    compute_dipole_moment,
    compute_mulliken_charges,
    write_dipole_file,
    write_mulliken_files,
)
from lio_jax.scf import SCFResult, get_electron_counts, run_scf

__all__ = [
    "AMBER_LIO_BOHR",
    "KOLAFA_ASPC_WEIGHTS",
    "MD_DENSITY_EXTRAP_WEIGHTS",
    "OP_ERR",
    "OP_FINALIZE",
    "OP_INIT",
    "OP_MM_FORCES",
    "OP_OK",
    "OP_QM_FORCES",
    "OP_SCF",
    "AmberLioServer",
    "main",
    "run_server",
]

# Binary IPC opcodes (must match py/amber_bridge/lio_jax_ipc.c)
OP_OK = 0
OP_INIT = 1
OP_SCF = 2
OP_QM_FORCES = 3
OP_MM_FORCES = 4
OP_FINALIZE = 5
OP_ERR = 0xFFFFFFFF

# Exact Angstrom->Bohr divisor used in lioamber/SCF_exter.f90:48,58
AMBER_LIO_BOHR = 0.529177

# 3rd-order (4-point) Lagrange polynomial density extrapolation weights for BOMD
# Combined with McWeeny orthogonal purification in S(R_n) inside `run_scf`
# (preserves exact idempotency P S P = occ * P and electron count Tr(P S) = N_elec).
MD_DENSITY_EXTRAP_WEIGHTS: dict[int, tuple[float, ...]] = {
    1: (1.0,),
    2: (2.0, -1.0),
    3: (3.0, -3.0, 1.0),
    4: (4.0, -6.0, 4.0, -1.0),
}

# Exact time-reversible Kolafa (2004) Table I ASPC predictor weights B_m (k = 0..4, N = 1..6)
KOLAFA_ASPC_WEIGHTS: dict[int, tuple[float, ...]] = {
    1: (1.0,),
    2: (2.0, -1.0),
    3: (2.5, -2.0, 0.5),
    4: (14.0 / 5.0, -14.0 / 5.0, 6.0 / 5.0, -1.0 / 5.0),
    5: (3.0, -24.0 / 7.0, 27.0 / 14.0, -4.0 / 7.0, 1.0 / 14.0),
    6: (22.0 / 7.0, -55.0 / 14.0, 55.0 / 21.0, -22.0 / 21.0, 5.0 / 21.0, -1.0 / 42.0),
}


def _read_exact(fd: int, n: int) -> bytes:
    if n == 0:
        return b""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        data = os.read(fd, remaining)
        if not data:
            raise EOFError(f"Unexpected EOF on AMBER IPC pipe ({remaining} bytes left)")
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


def _write_exact(fd: int, data: bytes | memoryview) -> None:
    view = memoryview(data)
    total = len(view)
    sent = 0
    while sent < total:
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Write failed on AMBER IPC pipe")
        sent += n


def _recv_msg(fd: int) -> tuple[int, bytes]:
    hdr = _read_exact(fd, 8)
    opcode, length = struct.unpack("<II", hdr)
    payload = _read_exact(fd, length)
    return opcode, payload


def _send_msg(fd: int, opcode: int, payload: bytes | memoryview = b"") -> None:
    hdr = struct.pack("<II", opcode, len(payload))
    _write_exact(fd, hdr)
    if payload:
        _write_exact(fd, payload)


class AmberInitParams(TypedDict):
    """JSON initialization payload sent by AMBER's ``qm2_extern_lio_module``."""

    natom: int
    iz: list[int]
    nclatom: int
    charge: int
    open_shell: bool
    nmax: int
    nunp: int
    vcinp: bool
    gold: float
    told: float
    rmax: float
    rmaxs: float
    writexyz: bool
    diis: bool
    ndiis: int
    iexch: int
    igrid: int
    igrid2: int
    timedep: int
    tdstep: float
    ntdstep: int
    field: bool
    a0: float
    epsilon: float
    fx: float
    fy: float
    fz: float
    nbch: int
    propagator: int
    tdrestart: bool
    verbose: bool
    frestart: NotRequired[str]
    frestartin: NotRequired[str]
    basis: NotRequired[str]
    fcoord: NotRequired[str]


class AmberLioServer:
    """Stateful LIO-JAX session backing AMBER's `qm2_extern_lio_module`."""

    def __init__(self) -> None:
        self.cfg: LioConfig = LioConfig()
        self.workdir: Path = Path.cwd()
        self.natom: int = 0
        self.iz_orig: np.ndarray | None = None
        self.iz_eff: np.ndarray | None = None
        self.ao_basis: BasisSetData | None = None
        self.aux_basis: BasisSetData | None = None
        self.ecp_data: ECPData | None = None
        self.v_ecp_packed: np.ndarray | None = None

        self.step_count: int = 0
        self.rho_history: list[tuple[np.ndarray, np.ndarray | None]] = []
        self.ps_history: list[tuple[np.ndarray, np.ndarray | None]] = []
        self.last_geom: SystemGeometry | None = None
        self.last_scf: SCFResult | None = None
        self.cached_dxyzqm: np.ndarray | None = None
        self.cached_dxyzcl: np.ndarray | None = None
        self.fcoord_fh: TextIO | None = None
        self.timer: HierarchicalTimer = HierarchicalTimer(level=0)

    def handle_init(self, params: AmberInitParams) -> None:
        self.workdir = Path.cwd()
        self.natom = int(params["natom"])
        self.iz_orig = np.asarray(params["iz"], dtype=np.int32)
        if self.iz_orig.shape != (self.natom,):
            raise ValueError(f"Expected {self.natom} atomic numbers, got {self.iz_orig.shape}")

        # 1. Start from LIO defaults and apply AMBER &lio namelist arguments
        #    (matches lioamber/init_lio.f90:400-420).
        cfg = LioConfig()
        cfg.natom = self.natom
        cfg.nsol = int(params["nclatom"])
        cfg.charge = int(params["charge"])
        cfg.open_shell = bool(params["open_shell"])
        cfg.nmax = int(params["nmax"])
        cfg.nunp = int(params["nunp"])
        cfg.vcinp = bool(params["vcinp"])
        cfg.gold = float(params["gold"])
        cfg.told = float(params["told"])
        cfg.rmax = float(params["rmax"])
        cfg.rmaxs = float(params["rmaxs"])
        cfg.writexyz = bool(params["writexyz"])
        cfg.diis = bool(params["diis"])
        cfg.ndiis = int(params["ndiis"])
        cfg.iexch = int(params["iexch"])
        cfg.igrid = int(params["igrid"])
        cfg.igrid2 = int(params["igrid2"])
        cfg.timedep = int(params["timedep"])
        cfg.tdstep = float(params["tdstep"])
        cfg.ntdstep = int(params["ntdstep"])
        cfg.field = bool(params["field"])
        cfg.a0 = float(params["a0"])
        cfg.epsilon = float(params["epsilon"])
        cfg.fx = float(params["fx"])
        cfg.fy = float(params["fy"])
        cfg.fz = float(params["fz"])
        cfg.nbch = int(params["nbch"])
        cfg.propagator = int(params["propagator"])
        cfg.tdrestart = bool(params["tdrestart"])
        cfg.frestart = str(params.get("frestart", "restart.out")).strip() or "restart.out"
        cfg.frestartin = str(params.get("frestartin", "restart.in")).strip() or "restart.in"
        cfg.verbose = 1 if bool(params["verbose"]) else 0

        # 2. Overlay lio.in from current working directory if present
        #    (matches lioamber/init_lio.f90:423-425).
        lio_in = self.workdir / "lio.in"
        if lio_in.is_file():
            cfg = read_namelist_file(lio_in, cfg)
            # Keep AMBER's authoritative QM atom count and charge unless lio.in overrode charge
            cfg.natom = self.natom

        # 3. Check custom external basis file specified in AMBER &lio `basis=...`
        #    (matches lioamber/init_lio.f90:427-432).
        basis_i = str(params.get("basis", "")).strip()
        if basis_i and (self.workdir / basis_i).is_file():
            cfg.int_basis = False
            cfg.basis_set = basis_i

        cfg.reconcile()
        self.cfg = cfg
        self.timer = HierarchicalTimer(level=cfg.timers)

        # 4. Load orbital and auxiliary fitting basis sets once for the entire MD run.
        self.ao_basis, self.aux_basis = load_basis_sets(
            self.iz_orig,
            basis_set=cfg.basis_set,
            fitting_set=cfg.fitting_set,
            int_basis=cfg.int_basis,
            normalize=cfg.norm,
            workdir=self.workdir,
        )

        # 5. Optional ECP setup
        if cfg.ecpmode:
            from lio_jax.env.ecp import load_ecp_data

            self.ecp_data = load_ecp_data(
                cfg.tipeecp,
                cfg.parse_zlist_ecp(),
                self.iz_orig,
                workdir=self.workdir,
            )
            self.iz_eff = self.ecp_data.iz_eff.copy()
        else:
            self.ecp_data = None
            self.iz_eff = self.iz_orig.copy()

        # 6. Optional qm.xyz trajectory file
        if cfg.writexyz:
            fcoord_name = str(params.get("fcoord", "qm.xyz")).strip() or "qm.xyz"
            self.fcoord_fh = open(self.workdir / fcoord_name, "w", encoding="utf-8")

        nco, nco_b = get_electron_counts(self.iz_eff, cfg.charge, cfg.nunp, cfg.open_shell)
        devs = jax.devices()
        dev_desc = devs[0].device_kind if devs else "CPU"
        shell_str = (
            f"Open shell calculation - Occupied MO: alpha={nco}, beta={nco_b}"
            if cfg.open_shell
            else f"Closed shell calculation - Occupied MO: {nco}"
        )
        print(
            f"  [LIO-JAX AMBER Bridge] Device: {dev_desc}\n"
            f"  QM atoms: {self.natom} - Initial MM atoms: {cfg.nsol}\n"
            f"  Total number of basis: {self.ao_basis.num_functions} "
            f"(aux: {self.aux_basis.num_functions}, basis: {cfg.basis_set})\n"
            f"  {shell_str}",
            flush=True,
        )

    def handle_scf(self, payload: bytes) -> bytes:
        assert self.iz_orig is not None and self.iz_eff is not None
        assert self.ao_basis is not None and self.aux_basis is not None

        (nsol,) = struct.unpack_from("<i", payload, 0)
        off = 4
        qm_bytes = self.natom * 3 * 8
        qm_ang = np.frombuffer(payload, dtype="<f8", count=self.natom * 3, offset=off).reshape(
            self.natom, 3
        )
        off += qm_bytes
        if nsol > 0:
            cl_raw = np.frombuffer(payload, dtype="<f8", count=nsol * 4, offset=off).reshape(
                nsol, 4
            )
            rmm_ang = cl_raw[:, :3]
            pc_mm = np.array(cl_raw[:, 3], dtype=np.float64, copy=True)
        else:
            rmm_ang = np.zeros((0, 3), dtype=np.float64)
            pc_mm = np.zeros((0,), dtype=np.float64)

        self.step_count += 1
        self.cfg.nsol = nsol

        # Optional QM XYZ frame dump (Angstrom, matching SCF_exter.f90:42-52)
        if self.fcoord_fh is not None:
            self.fcoord_fh.write(f"{self.natom}\n\n")
            for z_i, xyz in zip(self.iz_orig, qm_ang, strict=True):
                self.fcoord_fh.write(f"  {int(z_i):2d}  {xyz[0]:10.6f}  {xyz[1]:10.6f}  {xyz[2]:10.6f}\n")
            self.fcoord_fh.flush()

        # Convert Angstrom -> Bohr and recenter on QM centroid (translationally invariant)
        rqm = np.array(qm_ang, dtype=np.float64, copy=True) / AMBER_LIO_BOHR
        rmm = np.array(rmm_ang, dtype=np.float64, copy=True) / AMBER_LIO_BOHR
        center = rqm.mean(axis=0)
        rqm -= center
        if nsol > 0:
            rmm -= center

        geom = SystemGeometry(
            iz=self.iz_eff.copy(),
            rqm=rqm,
            rmm=rmm,
            pc_mm=pc_mm,
            geom_center=center,
            iz_orig=self.iz_orig.copy(),
        )
        self.last_geom = geom
        self.cached_dxyzqm = None
        self.cached_dxyzcl = None

        # ECP 1e matrix depends on current QM coordinates
        v_ecp_packed = None
        if self.ecp_data is not None:
            from lio_jax.env.ecp import compute_ecp_integrals

            self.timer.start("ECP_full")
            v_ecp_packed = compute_ecp_integrals(
                self.ecp_data,
                self.ao_basis,
                geom.rqm,
                cutecp=self.cfg.cutecp,
                cut2_0=self.cfg.cut2_0,
                cut3_0=self.cfg.cut3_0,
                full_range=self.cfg.ecp_full_range_int,
                normalize=self.cfg.norm,
            )
            self.timer.pause("ECP_full")
        self.v_ecp_packed = v_ecp_packed

        # Extrapolate AO density via 3rd-order (4-point) Lagrange polynomial and purify in
        # the new geometry's overlap metric S(R_n) via guarded McWeeny orthogonal purification!
        guess_rho: tuple[np.ndarray, np.ndarray | None] | None = None
        n_hist = len(self.rho_history)
        if n_hist >= 1:
            n_use = min(n_hist, 4)
            weights = MD_DENSITY_EXTRAP_WEIGHTS[n_use]
            ra0, rb0 = self.rho_history[-1]
            ra_pred: np.ndarray = weights[0] * ra0
            has_beta = rb0 is not None
            rb_pred: np.ndarray | None = (weights[0] * rb0) if rb0 is not None else None
            for idx_k in range(1, n_use):
                rak, rbk = self.rho_history[-1 - idx_k]
                wk = weights[idx_k]
                ra_pred = ra_pred + wk * rak
                if has_beta and rb_pred is not None and rbk is not None:
                    rb_pred = rb_pred + wk * rbk
                else:
                    has_beta = False
                    rb_pred = None
            guess_rho = (ra_pred, rb_pred)

        def _solve_scf(
            *,
            init_rho: tuple[np.ndarray, np.ndarray | None] | None = None,
            init_ps: tuple[np.ndarray, np.ndarray | None] | None = None,
        ) -> SCFResult:
            assert self.ao_basis is not None and self.aux_basis is not None
            return run_scf(
                self.cfg,
                geom,
                self.ao_basis,
                self.aux_basis,
                workdir=self.workdir,
                v_ecp_packed=v_ecp_packed,
                init_rho_override=init_rho,
                init_ps_override=init_ps,
                prefer_gpu_3c=True,
                timer=self.timer,
            )

        result = _solve_scf(init_rho=guess_rho)
        if (not result.converged) and len(self.rho_history) >= 2:
            # Fallback 1: 0th-order previous AO density purified in new metric
            result = _solve_scf(init_rho=self.rho_history[-1])
        if (not result.converged) and (guess_rho is not None):
            # Fallback 2: fresh initial guess
            result = _solve_scf()

        self.last_scf = result
        if result.converged:
            self.rho_history.append(
                (
                    result.rho_a.copy(),
                    result.rho_b.copy() if result.rho_b is not None else None,
                )
            )
            if len(self.rho_history) > 4:
                self.rho_history.pop(0)
            if result.s_mat is not None:
                s_cur = result.s_mat
                qa_cur = result.rho_a @ s_cur
                qb_cur = (result.rho_b @ s_cur) if result.rho_b is not None else None
                self.ps_history.append((qa_cur, qb_cur))
                if len(self.ps_history) > 6:
                    self.ps_history.pop(0)

        # Optional post-SCF properties / restart / TD-DFT
        nco, nco_b = get_electron_counts(
            geom.iz, self.cfg.charge, self.cfg.nunp, self.cfg.open_shell
        )
        n_elec = 2 * nco if not self.cfg.open_shell else (nco + nco_b)
        rho_tot = result.rho_a if result.rho_b is None else (result.rho_a + result.rho_b)

        dip_vec = np.zeros(3, dtype=np.float64)
        if self.cfg.dipole:
            dip_vec, dip_abs = compute_dipole_moment(
                self.ao_basis,
                geom.iz,
                geom.rqm,
                rho_tot,
                n_elec=n_elec,
                pc_mm=geom.pc_mm if nsol > 0 else None,
                normalize=self.cfg.norm,
            )
            write_dipole_file(self.workdir / "dipole_moment", dip_vec, dip_abs)

        if self.cfg.mulliken and result.s_mat is not None:
            mull_q, mull_spin = compute_mulliken_charges(
                self.ao_basis, geom.iz, result.s_mat, result.rho_a, result.rho_b
            )
            write_mulliken_files(self.workdir, geom.iz, mull_q, mull_spin)

        if self.cfg.restart_freq > 0 and (self.step_count % self.cfg.restart_freq == 0):
            assert result.mo_a is not None
            write_restart(
                self.workdir / self.cfg.frestart,
                mo_a=result.mo_a,
                mo_b=result.mo_b,
                rho_a=result.rho_a,
                rho_b=result.rho_b,
                nco=nco,
                nunp=self.cfg.nunp,
                open_shell=self.cfg.open_shell,
                indexii=self.ao_basis.indexii,
                rst_dens=self.cfg.rst_dens,
            )

        if self.cfg.timedep > 0:
            from lio_jax.dynamics.tddft import run_tddft

            run_tddft(
                self.cfg,
                geom,
                self.ao_basis,
                self.aux_basis,
                workdir=self.workdir,
                scf_result=result,
                timer=self.timer,
            )

        return struct.pack(
            "<4d",
            float(result.total_energy),
            float(dip_vec[0]),
            float(dip_vec[1]),
            float(dip_vec[2]),
        )

    def _ensure_forces(self) -> tuple[np.ndarray, np.ndarray]:
        if self.cached_dxyzqm is not None and self.cached_dxyzcl is not None:
            return self.cached_dxyzqm, self.cached_dxyzcl

        assert self.last_geom is not None and self.last_scf is not None
        assert self.ao_basis is not None and self.aux_basis is not None
        result = self.last_scf
        geom = self.last_geom
        assert result.coulomb is not None and result.xc_cache_final is not None

        nco, nco_b = get_electron_counts(
            geom.iz, self.cfg.charge, self.cfg.nunp, self.cfg.open_shell
        )
        w_en = build_energy_weighted_density(
            result.eorbs_a,
            result.mo_a,
            nco=nco,
            open_shell=self.cfg.open_shell,
            eorbs_b=result.eorbs_b,
            mo_b=result.mo_b,
            nco_b=nco_b,
        )
        if not self.cfg.open_shell:
            mo_occ_a = (np.sqrt(2.0) * result.mo_a[:, :nco]) if (result.mo_a is not None and nco > 0) else None
            mo_occ_b = None
        else:
            mo_occ_a = result.mo_a[:, :nco] if (result.mo_a is not None and nco > 0) else None
            mo_occ_b = result.mo_b[:, :nco_b] if (result.mo_b is not None and nco_b > 0) else None
        dxyzqm, dxyzcl = compute_all_forces(
            self.ao_basis,
            self.aux_basis,
            result.coulomb,
            result.xc_cache_final,
            geom.iz,
            geom.rqm,
            result.rho_a,
            result.rho_b,
            w_en,
            rmm=geom.rmm if len(geom.pc_mm) > 0 else None,
            pc_mm=geom.pc_mm if len(geom.pc_mm) > 0 else None,
            rmax=self.cfg.rmax,
            rmaxs=self.cfg.rmaxs,
            normalize=self.cfg.norm,
            ecp_data=self.ecp_data,
            cutecp=self.cfg.cutecp,
            cut2_0=self.cfg.cut2_0,
            cut3_0=self.cfg.cut3_0,
            ecp_full_range=self.cfg.ecp_full_range_int,
            dftd3=self.cfg.dftd3,
            iz_orig=geom.iz_orig,
            hubbard_u_spec=result.hubbard_u_spec,
            pcm_cavity=result.pcm_cavity,
            pcm_charges=result.pcm_charges,
            dft_groups_final=result.dft_groups_final,
            exact_xc_grid_grad=self.cfg.exact_xc_grid_grad,
            prefer_gpu_3c=True,
            mo_occ_a=mo_occ_a,
            mo_occ_b=mo_occ_b,
            exch_full_fit=result.exch_full_fit,
            timer=self.timer,
        )
        self.cached_dxyzqm = np.ascontiguousarray(dxyzqm, dtype="<f8")
        self.cached_dxyzcl = np.ascontiguousarray(dxyzcl, dtype="<f8")
        return self.cached_dxyzqm, self.cached_dxyzcl

    def handle_qm_forces(self) -> bytes:
        dxyzqm, _ = self._ensure_forces()
        return dxyzqm.tobytes()

    def handle_mm_forces(self, payload: bytes) -> bytes:
        (nsol,) = struct.unpack_from("<i", payload, 0)
        if nsol <= 0:
            return b""
        _, dxyzcl = self._ensure_forces()
        if dxyzcl.shape[0] != nsol:
            raise ValueError(f"MM force count mismatch: cached {dxyzcl.shape[0]} vs requested {nsol}")
        return dxyzcl.tobytes()

    def handle_finalize(self) -> None:
        if self.fcoord_fh is not None:
            self.fcoord_fh.close()
            self.fcoord_fh = None
        if self.cfg.timers > 0:
            s_txt = self.timer.format_summary()
            if s_txt:
                print(s_txt, flush=True)


def run_server(fd_in: int, fd_out: int) -> int:
    server = AmberLioServer()
    while True:
        try:
            opcode, payload = _recv_msg(fd_in)
        except EOFError:
            server.handle_finalize()
            return 0

        try:
            if opcode == OP_INIT:
                params = json.loads(payload.decode("utf-8"))
                server.handle_init(params)
                _send_msg(fd_out, OP_OK)
            elif opcode == OP_SCF:
                resp = server.handle_scf(payload)
                _send_msg(fd_out, OP_OK, resp)
            elif opcode == OP_QM_FORCES:
                resp = server.handle_qm_forces()
                _send_msg(fd_out, OP_OK, resp)
            elif opcode == OP_MM_FORCES:
                resp = server.handle_mm_forces(payload)
                _send_msg(fd_out, OP_OK, resp)
            elif opcode == OP_FINALIZE:
                server.handle_finalize()
                _send_msg(fd_out, OP_OK)
                return 0
            else:
                raise ValueError(f"Unknown AMBER IPC opcode: {opcode}")
        except Exception as exc:
            tb = traceback.format_exc()
            sys.stderr.write(f"[LIO-JAX AMBER Bridge ERROR]\n{tb}\n")
            sys.stderr.flush()
            with contextlib.suppress(OSError):
                _send_msg(fd_out, OP_ERR, str(exc).encode("utf-8"))
            return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Persistent LIO-JAX IPC worker for AMBER sander.")
    parser.add_argument("--fd-in", type=int, required=True)
    parser.add_argument("--fd-out", type=int, required=True)
    args = parser.parse_args(argv)
    return run_server(args.fd_in, args.fd_out)


if __name__ == "__main__":
    raise SystemExit(main())
