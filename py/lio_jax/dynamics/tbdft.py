"""Tight-Binding DFT (`tbdft_calc = 1`) & Driven Liouville-von Neumann (`tbdft_calc = 3`).

Matches `lioamber/tbdft_subs.f90`, `SCF.f90`, `TD.f90`, and `propagators.f90`:
  - Super-system Chimera basis `M_tot = MTB + M` (`0 .. MTB-1`: orthogonal tight-binding
    electrode sites; `MTB .. MTB+M-1`: non-orthogonal QM atomic orbitals).
  - Exact `gamma.in` coupling parser (`VbiasTB`, `linkTB`, `basTB`, `gammaW`, `Iend_TB`)
    and `rhofirstTB` reference density reader (`tbdft_calc == 3`).
  - Chimera SCF (`nco_ext = nco + MTB // 2`, `VCinp` `(M, nco_ext)` restart reader,
    pure-QM energy breakdown, `mullikenTB` output).
  - Fused GPU `jax.lax.scan` Chimera RT-TDDFT (`complex128` Verlet warmup + Magnus
    predictor-corrector with cosine bias ramp `tbdft_calc == 1` and Gaussian-ramped
    DLVN lead driving `-D_ON(t)` subtraction `tbdft_calc == 3`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import io
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.basis import BasisSetData
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.constants import DEBYE_LIO
from lio_jax.core.linalg import diag_symmetric_cpu, solve_pulay_diis_weights
from lio_jax.core.symmetry import (
    pack_real_density_jnp,
    unpack_lower_operator,
    unpack_op_jnp,
)
from lio_jax.core.timers import HierarchicalTimer, IterTimingRecord
from lio_jax.dynamics.propagators import (
    build_dense_coulomb_matrix_if_small,
    build_fock_bias,
    build_td_canonical_on,
    eval_electric_field_jnp,
    eval_fock_bias_scale_jnp,
    magnus_bch_real_split,
)
from lio_jax.dynamics.tddft import (
    FS_PER_AU,
    TDDFTResult,
    load_td_fields,
)
from lio_jax.integrals import (
    build_coulomb_fit_data,
    compute_dipole_integrals,
    compute_nuclear_repulsion,
    compute_one_electron_integrals,
    solve_coulomb_ri_j,
)
from lio_jax.interfaces.cubegen import MovieWriter
from lio_jax.interfaces.restart import read_restart_with_mos, write_restart
from lio_jax.scf import (
    SCFResult,
    SCFStepLog,
    build_orthogonalizer,
    get_electron_counts,
)
from lio_jax.xc import (
    build_xc_cache,
    eval_block_closed,
    eval_block_open,
    evaluate_xc_closed,
    evaluate_xc_open,
)
from lio_jax.xc.grid import build_dft_grid

__all__ = [
    "TBDFTSCFState",
    "TBDFTSetup",
    "load_tbdft_setup",
    "run_tbdft_scf",
    "run_tbdft_td",
]


@dataclass
class TBDFTSetup:
    tbdft_calc: int
    mtb: int
    m_qm: int
    m_tot: int
    n_bias: int
    n_attb: int
    alfa_tb: float
    beta_tb: float
    gamma_tb: float
    start_tdtb: int
    end_tdtb: int
    driving_rate: float
    vbias: np.ndarray            # (n_bias,) float64
    h_tb_base: np.ndarray        # (m_tot, m_tot) float64 static `alfaTB`, `betaTB`, & `gammaTB` couplings
    h_tb_bias_unit: np.ndarray   # (m_tot, m_tot) float64 diagonal `VbiasTB` pattern
    rhofirst_a: np.ndarray | None = None  # (m_tot, m_tot) float64 true AO ref density (`tbdft_calc == 3`)
    rhofirst_b: np.ndarray | None = None


@dataclass
class TBDFTSCFState:
    setup: TBDFTSetup
    rho_ext_a: np.ndarray        # (m_tot, m_tot) float64 true AO Chimera density (un-doubled off-diags)
    rho_ext_b: np.ndarray | None


def load_tbdft_setup(cfg: LioConfig, ao_basis: BasisSetData, workdir: Path) -> TBDFTSetup:
    """Parse `gamma.in` (and `rhofirstTB` if `tbdft_calc == 3`) matching `tbdft_init` (`tbdft_subs.f90:13-136`)."""
    mtb = int(cfg.mtb)
    n_bias = int(cfg.n_biastb)
    m_qm = ao_basis.num_functions
    m_tot = mtb + m_qm
    if mtb <= 0 or n_bias <= 0 or (mtb % n_bias) != 0 or (mtb % 2) != 0:
        raise ValueError(f"Invalid TBDFT dimensions: MTB={mtb}, n_biasTB={n_bias}")
    n_attb = mtb // n_bias

    gamma_path = workdir / "gamma.in"
    lines = [
        ln.split("!")[0].replace("D", "E").replace("d", "e").strip()
        for ln in gamma_path.read_text(encoding="utf-8").splitlines()
        if ln.split("!")[0].strip()
    ]
    vbias = np.array([float(x) for x in lines[0].split()[:n_bias]], dtype=np.float64)
    n_atperbias = int(lines[1].split()[0])
    end_btb = int(lines[2].split()[0])

    pos = 3
    link_tb = np.zeros((n_bias, n_atperbias), dtype=np.int32)
    for ii in range(n_bias):
        vals: list[int] = []
        while len(vals) < n_atperbias:
            vals.extend(int(x) - 1 for x in lines[pos].split())  # 0-based atom index
            pos += 1
        link_tb[ii, :] = vals[:n_atperbias]

    bas_vals: list[int] = []
    while len(bas_vals) < end_btb:
        bas_vals.extend(int(x) for x in lines[pos].split())      # 1-based local ordinal
        pos += 1
    bas_tb = bas_vals[:end_btb]

    n_gw = end_btb * n_atperbias
    gw_vals: list[float] = []
    while len(gw_vals) < n_gw:
        gw_vals.extend(float(x) for x in lines[pos].split())
        pos += 1
    gamma_w = np.asarray(gw_vals[:n_gw], dtype=np.float64)

    # Match `Iend_TB` (`tbdft_subs.f90:69-85`): scan `0 .. m_qm-1` in internal `(s, p, d)` order!
    iend_tb = np.zeros((n_bias, n_gw), dtype=np.int32)
    func_atom = ao_basis.func_atom
    for jj in range(n_bias):
        rr = 0
        for kk in range(n_atperbias):
            target_at = int(link_tb[jj, kk])
            ll = 0
            pp = 0
            for ii in range(m_qm):
                if int(func_atom[ii]) == target_at:
                    ll += 1
                    if pp < end_btb and ll == bas_tb[pp]:
                        iend_tb[jj, rr] = ii
                        pp += 1
                        rr += 1

    # Static Chimera Hamiltonian matrices (`build_chimera_TBDFT`, `tbdft_subs.f90:263-301`)
    h_base = np.zeros((m_tot, m_tot), dtype=np.float64)
    h_bias_u = np.zeros((m_tot, m_tot), dtype=np.float64)

    for ii in range(n_bias):
        link_site = n_attb * (ii + 1) - 1  # 0-based last site of lead `ii` (`99`, `199`, ...)
        for jj in range(n_gw):
            qm_col = mtb + int(iend_tb[ii, jj])
            coup = float(gamma_w[jj]) * float(cfg.gammatb)
            h_base[link_site, qm_col] = coup
            h_base[qm_col, link_site] = coup

        s0 = ii * n_attb
        for jj in range(n_attb):
            kk = s0 + jj
            h_base[kk, kk] = float(cfg.alfatb)
            h_bias_u[kk, kk] = float(vbias[ii])
            if jj < n_attb - 1:
                h_base[kk, kk + 1] = float(cfg.betatb)
                h_base[kk + 1, kk] = float(cfg.betatb)

    rhofirst_a = None
    rhofirst_b = None
    if cfg.tbdft_calc == 3:
        rf_path = workdir / "rhofirstTB"
        raw = rf_path.read_text(encoding="utf-8").replace("D", "E").replace("d", "e")
        rf_vals = np.fromstring(raw, sep=" ", dtype=np.float64)
        n_el = m_tot * m_tot
        if cfg.open_shell:
            pairs = rf_vals[: 2 * n_el].reshape((n_el, 2))
            ra = pairs[:, 0].reshape((m_tot, m_tot), order="F").copy()
            rb = pairs[:, 1].reshape((m_tot, m_tot), order="F").copy()
            da = np.diag(ra).copy()
            db = np.diag(rb).copy()
            ra *= 0.5
            rb *= 0.5
            ra[np.diag_indices(m_tot)] = da
            rb[np.diag_indices(m_tot)] = db
            rhofirst_a, rhofirst_b = ra, rb
        else:
            ra = rf_vals[:n_el].reshape((m_tot, m_tot), order="F").copy()
            da = np.diag(ra).copy()
            ra *= 0.5
            ra[np.diag_indices(m_tot)] = da
            rhofirst_a = ra
        print(" RHOFIRST_TB READ")

    return TBDFTSetup(
        tbdft_calc=int(cfg.tbdft_calc),
        mtb=mtb,
        m_qm=m_qm,
        m_tot=m_tot,
        n_bias=n_bias,
        n_attb=n_attb,
        alfa_tb=float(cfg.alfatb),
        beta_tb=float(cfg.betatb),
        gamma_tb=float(cfg.gammatb),
        start_tdtb=int(cfg.start_tdtb),
        end_tdtb=int(cfg.end_tdtb),
        driving_rate=float(cfg.driving_ratetb),
        vbias=vbias,
        h_tb_base=h_base,
        h_tb_bias_unit=h_bias_u,
        rhofirst_a=rhofirst_a,
        rhofirst_b=rhofirst_b,
    )


def _write_mulliken_tb_scf(
    workdir: Path,
    setup: TBDFTSetup,
    rho_ext_a: np.ndarray,
    rho_ext_b: np.ndarray | None,
    open_shell: bool,
) -> None:
    """Write `mullikenTB` after Chimera SCF (`tbdft_scf_output`, `tbdft_subs.f90:410-453`)."""
    rho_tot = rho_ext_a if not open_shell else (rho_ext_a + rho_ext_b)
    lines: list[str] = []
    if open_shell and rho_ext_b is not None:
        for ii in range(setup.n_bias):
            s0 = ii * setup.n_attb
            spin_q = float(np.sum(np.diag(rho_ext_b)[s0 : s0 + setup.n_attb] - np.diag(rho_ext_a)[s0 : s0 + setup.n_attb]))
            lines.append(f" Mulliken Spin TB  electrode {ii + 1:11d} {spin_q:23.15E}")
    for ii in range(setup.n_bias):
        s0 = ii * setup.n_attb
        chrg = float(setup.n_attb) - float(np.sum(np.diag(rho_tot)[s0 : s0 + setup.n_attb]))
        lines.append(f" Mulliken TB  electrode {ii + 1:11d} {chrg:23.15E}")
    (workdir / "mullikenTB").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_tbdft_scf(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    workdir: Path,
    v_ecp_packed: np.ndarray | None = None,
    timer: HierarchicalTimer | None = None,
    step_callback: Callable[[SCFStepLog], None] | None = None,
) -> SCFResult:
    """Execute Chimera Tight-Binding + DFT SCF (`SCF.f90` with `tbdft_calc > 0`)."""
    tmr = timer if timer is not None else HierarchicalTimer(level=cfg.timers)
    tmr.start("SCF")
    tmr.start("Initialize SCF")

    setup = load_tbdft_setup(cfg, ao_basis, workdir)
    m_qm = setup.m_qm
    mtb = setup.mtb
    m_tot = setup.m_tot

    nco_qm, nco_b_qm = get_electron_counts(geom.iz, cfg.charge, cfg.nunp, cfg.open_shell)
    nco_ext = nco_qm + mtb // 2
    nco_b_ext = nco_b_qm + mtb // 2

    enuc, ens = compute_nuclear_repulsion(
        geom.iz, geom.rqm,
        geom.rmm if cfg.nsol > 0 else None,
        geom.pc_mm if cfg.nsol > 0 else None,
    )

    s_mat, h_gas_packed, h_tot_packed = compute_one_electron_integrals(
        ao_basis, geom.iz, geom.rqm,
        rmm=geom.rmm if cfg.nsol > 0 else None,
        pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
        rmax=cfg.rmax, normalize=cfg.norm, timer=tmr,
    )
    if v_ecp_packed is not None:
        h_gas_packed = h_gas_packed + v_ecp_packed
        h_tot_packed = h_tot_packed + v_ecp_packed

    coulomb = build_coulomb_fit_data(
        ao_basis, aux_basis, geom.rqm, rmax=cfg.rmax, rmaxs=cfg.rmaxs, normalize=cfg.norm, timer=tmr
    )

    tmr.start("Exchange-correlation grid setup")
    dft_groups = build_dft_grid(
        geom.iz, geom.rqm, ao_basis,
        igrid=cfg.igrid2,
        little_cube_size=cfg.little_cube_size,
        sphere_radius=cfg.sphere_radius,
        max_function_exponent=cfg.max_function_exponent,
        min_points_per_cube=cfg.min_points_per_cube,
        assign_all_functions=cfg.assign_all_functions,
        remove_zero_weights=cfg.remove_zero_weights,
        gpu_float32_becke=True,
    )
    xc_cache_scf = build_xc_cache(dft_groups, ao_basis, geom.rqm, iexch=cfg.iexch, normalize=cfg.norm, use_float32=False)
    tmr.pause("Exchange-correlation grid setup", sync_after=xc_cache_scf.sync_tensors())

    tmr.start("Overlap diagonalization")
    x_qm, y_qm = build_orthogonalizer(s_mat, use_lowdin=cfg.lowdin)
    x_ext = np.eye(m_tot, dtype=np.float64)
    y_ext = np.eye(m_tot, dtype=np.float64)
    x_ext[mtb:, mtb:] = x_qm
    y_ext[mtb:, mtb:] = y_qm
    tmr.pause("Overlap diagonalization")

    # Initial QM density (`restart.in` has `m_qm * nco_ext` floats when `VCinp = T`!)
    tmr.start("initial guess")
    if cfg.vcinp:
        rst_path = Path(cfg.frestartin.strip())
        if not rst_path.is_absolute():
            rst_path = workdir / rst_path
        rho_qm_a, rho_qm_b, cur_mo_a, cur_mo_b = read_restart_with_mos(
            rst_path, m=m_qm, nco=nco_ext, nunp=(nco_b_ext - nco_ext),
            open_shell=cfg.open_shell, indexii=ao_basis.indexii, rst_dens=cfg.rst_dens,
        )
    else:
        h_qm = unpack_lower_operator(h_tot_packed, m_qm)
        _, c_on = diag_symmetric_cpu(x_qm.T @ h_qm @ x_qm)
        c_ao = x_qm @ c_on
        if not cfg.open_shell:
            rho_qm_a = 2.0 * (c_ao[:, :nco_qm] @ c_ao[:, :nco_qm].T)
            rho_qm_b = None
            cur_mo_a = math.sqrt(2.0) * c_ao[:, :nco_qm]
            cur_mo_b = None
        else:
            rho_qm_a = c_ao[:, :nco_qm] @ c_ao[:, :nco_qm].T
            rho_qm_b = c_ao[:, :nco_b_qm] @ c_ao[:, :nco_b_qm].T
            cur_mo_a = c_ao[:, :nco_qm]
            cur_mo_b = c_ao[:, :nco_b_qm]
    tmr.pause("initial guess")
    tmr.pause("Initialize SCF")

    # Initialize extended Chimera density (`construct_rhoTBDFT` at `niter == 1`)
    ocup_tb = 0.5 if cfg.open_shell else 1.0
    rho_ext_a = np.zeros((m_tot, m_tot), dtype=np.float64)
    rho_ext_a[np.arange(mtb), np.arange(mtb)] = ocup_tb
    rho_ext_a[mtb:, mtb:] = rho_qm_a
    if cfg.open_shell:
        assert rho_qm_b is not None
        rho_ext_b = np.zeros((m_tot, m_tot), dtype=np.float64)
        rho_ext_b[np.arange(mtb), np.arange(mtb)] = ocup_tb
        rho_ext_b[mtb:, mtb:] = rho_qm_b
    else:
        rho_ext_b = None

    # Dense L2-resident `(MM, Md)` Coulomb 3c matrix
    iu_qm, ju_qm = np.triu_indices(m_qm)
    mm_qm = (m_qm * (m_qm + 1)) // 2
    c_full_np = np.zeros((mm_qm, coulomb.md), dtype=np.float64)
    if coulomb.kkind_d.shape[0] > 0:
        c_full_np[np.asarray(coulomb.kkind_d)] += np.asarray(coulomb.cool_d.T, dtype=np.float64)
    if coulomb.kkind_s.shape[0] > 0:
        c_full_np[np.asarray(coulomb.kkind_s)] += np.asarray(coulomb.cool_s.T, dtype=np.float64)
    g_inv_np = np.asarray(coulomb.g_inv, dtype=np.float64)
    g_mat_np = np.asarray(coulomb.g_mat, dtype=np.float64)

    def _pack_qm_dens(r_qm: np.ndarray) -> np.ndarray:
        dbl = r_qm * 2.0
        dbl[np.diag_indices(m_qm)] = np.diag(r_qm)
        return dbl[ju_qm, iu_qm]

    p_tot_np = _pack_qm_dens(rho_qm_a if not cfg.open_shell else (rho_qm_a + rho_qm_b))
    v_aux_scf = 0.0 if setup.tbdft_calc == 1 else 1.0
    h_chimera_static = setup.h_tb_base + v_aux_scf * setup.h_tb_bias_unit

    ndiis = cfg.ndiis
    fock_ring_a = np.zeros((ndiis, m_tot, m_tot), dtype=np.float64)
    err_ring_a = np.zeros((ndiis, m_tot, m_tot), dtype=np.float64)
    fock_ring_b = np.zeros((ndiis, m_tot, m_tot), dtype=np.float64) if cfg.open_shell else None
    err_ring_b = np.zeros((ndiis, m_tot, m_tot), dtype=np.float64) if cfg.open_shell else None
    diis_head = -1
    emat_win = np.zeros((0, 0), dtype=np.float64)
    slot_order: list[int] = []
    fock_damped_a = np.zeros((m_tot, m_tot), dtype=np.float64)
    fock_damped_b = np.zeros((m_tot, m_tot), dtype=np.float64) if cfg.open_shell else None
    has_damped = False

    evieja = 0.0
    rho_diff = 1.0e10
    converged = False
    niter = 0
    history: list[SCFStepLog] = []
    eorbs_a = np.zeros(m_tot, dtype=np.float64)
    eorbs_b = np.zeros(m_tot, dtype=np.float64) if cfg.open_shell else None
    mo_a = np.zeros((m_tot, m_tot), dtype=np.float64)
    mo_b = np.zeros((m_tot, m_tot), dtype=np.float64) if cfg.open_shell else None

    while (not converged) and (niter <= cfg.nmax):
        niter += 1
        rec = IterTimingRecord(step=niter)
        t_iter0 = time.perf_counter()
        tmr.start("Iteration")

        t_fock0 = time.perf_counter()
        tmr.start("Fock integrals")
        tmr.start("Coulomb fit + Fock")
        rc = p_tot_np @ c_full_np
        af = g_inv_np @ rc
        e2_val = float(np.dot(af, rc) - 0.5 * np.dot(af, g_mat_np @ af))
        f_hj_packed = h_tot_packed + (c_full_np @ af)
        tmr.pause("Coulomb fit + Fock")

        tmr.start("Exchange-correlation Fock")
        need_exc = cfg.energy_all_iterations
        if not cfg.open_shell:
            exc_j, vxc_a_j = evaluate_xc_closed(xc_cache_scf, rho_qm_a, need_fock=True, need_energy=need_exc, mo_occ=cur_mo_a)
            vxc_a_np = np.asarray(vxc_a_j, dtype=np.float64)
            vxc_b_np = None
        else:
            assert rho_qm_b is not None
            exc_j, vxc_a_j, vxc_b_j = evaluate_xc_open(
                xc_cache_scf, rho_qm_a, rho_qm_b, need_fock=True, need_energy=need_exc,
                mo_occ_a=cur_mo_a, mo_occ_b=cur_mo_b,
            )
            vxc_a_np = np.asarray(vxc_a_j, dtype=np.float64)
            vxc_b_np = np.asarray(vxc_b_j, dtype=np.float64)
        exc_iter = float(exc_j) if need_exc else 0.0
        tmr.pause("Exchange-correlation Fock")

        e1_iter = float(np.dot(p_tot_np, h_tot_packed))
        e_iter = e1_iter + e2_val + enuc + ens + exc_iter
        tmr.pause("Fock integrals")
        rec.fock_s = time.perf_counter() - t_fock0

        t_bld0 = time.perf_counter()
        tmr.start("Fock matrix build")
        f_hj_qm = np.zeros((m_qm, m_qm), dtype=np.float64)
        f_hj_qm[ju_qm, iu_qm] = f_hj_packed
        f_hj_qm[iu_qm, ju_qm] = f_hj_packed

        f_ext_a = h_chimera_static.copy()
        f_ext_a[mtb:, mtb:] = f_hj_qm + vxc_a_np
        if cfg.open_shell and vxc_b_np is not None:
            f_ext_b = h_chimera_static.copy()
            f_ext_b[mtb:, mtb:] = f_hj_qm + vxc_b_np
        else:
            f_ext_b = None
        tmr.pause("Fock matrix build")
        rec.build_s = time.perf_counter() - t_bld0

        t_acc0 = time.perf_counter()
        tmr.start("SCF acceleration setup")
        diis_max_a = diis_avg_a = diis_max_b = diis_avg_b = None
        if cfg.conver_method != 1:
            p_on_a = y_ext.T @ (rho_ext_a @ y_ext)
            f_on_a_raw = x_ext.T @ (f_ext_a @ x_ext)
            fp_a = f_on_a_raw @ p_on_a
            comm_a = fp_a - fp_a.T
            np.fill_diagonal(comm_a, 0.0)
            diis_max_a = float(np.max(np.abs(comm_a)))
            diis_avg_a = float(math.sqrt(float(np.sum(comm_a * comm_a)) / float(m_tot)))

            f_on_b_raw: np.ndarray | None
            comm_b: np.ndarray | None
            if cfg.open_shell and rho_ext_b is not None and f_ext_b is not None:
                p_on_b = y_ext.T @ (rho_ext_b @ y_ext)
                f_on_b_raw = x_ext.T @ (f_ext_b @ x_ext)
                fp_b = f_on_b_raw @ p_on_b
                comm_b = fp_b - fp_b.T
                np.fill_diagonal(comm_b, 0.0)
                diis_max_b = float(np.max(np.abs(comm_b)))
                diis_avg_b = float(math.sqrt(float(np.sum(comm_b * comm_b)) / float(m_tot)))
            else:
                f_on_b_raw = comm_b = None

            diis_head = (diis_head + 1) % ndiis
            fock_ring_a[diis_head] = f_on_a_raw
            err_ring_a[diis_head] = comm_a
            if cfg.open_shell and fock_ring_b is not None and err_ring_b is not None and f_on_b_raw is not None and comm_b is not None:
                fock_ring_b[diis_head] = f_on_b_raw
                err_ring_b[diis_head] = comm_b

            slot_order.append(diis_head)
            if len(slot_order) > ndiis:
                slot_order.pop(0)
                emat_win = emat_win[1:, 1:].copy()

            ndiist = len(slot_order)
            all_dots = -np.einsum("ijk,jk->i", err_ring_a, comm_a)
            if cfg.open_shell and err_ring_b is not None and comm_b is not None:
                all_dots = all_dots - np.einsum("ijk,jk->i", err_ring_b, comm_b)
            row_vals = all_dots[slot_order]
            new_emat = np.zeros((ndiist, ndiist), dtype=np.float64)
            if ndiist > 1:
                new_emat[: ndiist - 1, : ndiist - 1] = emat_win
            new_emat[ndiist - 1, :] = row_vals
            new_emat[:, ndiist - 1] = row_vals
            emat_win = new_emat
        tmr.pause("SCF acceleration setup")
        rec.accel_setup_s = time.perf_counter() - t_acc0

        diis_on = (cfg.conver_method == 2 and niter > 2) or (cfg.conver_method == 3 and niter > 2 and rho_diff < cfg.good_cut)

        tmr.start("SCF acceleration")
        if diis_on:
            weights_c = solve_pulay_diis_weights(emat_win)
            w_ring = np.zeros(ndiis, dtype=np.float64)
            for idx_w, sl in enumerate(slot_order):
                w_ring[sl] = weights_c[idx_w]
            f_on_a = np.einsum("k,kij->ij", w_ring, fock_ring_a)
            f_on_b = np.einsum("k,kij->ij", w_ring, fock_ring_b) if (cfg.open_shell and fock_ring_b is not None) else None
        else:
            first_d = (niter == 1) or (not has_damped)
            fock_damped_a = f_ext_a.copy() if first_d else ((f_ext_a + cfg.damping_factor * fock_damped_a) / (1.0 + cfg.damping_factor))
            f_on_a = x_ext.T @ (fock_damped_a @ x_ext)
            if cfg.open_shell and f_ext_b is not None and fock_damped_b is not None:
                fock_damped_b = f_ext_b.copy() if first_d else ((f_ext_b + cfg.damping_factor * fock_damped_b) / (1.0 + cfg.damping_factor))
                f_on_b = x_ext.T @ (fock_damped_b @ x_ext)
            else:
                f_on_b = None
            has_damped = True
        tmr.pause("SCF acceleration")

        t_diag0 = time.perf_counter()
        tmr.start("SCF - Fock Diagonalization (sum)")
        eorbs_a, c_on_a = diag_symmetric_cpu(f_on_a)
        if cfg.open_shell and f_on_b is not None:
            eorbs_b, c_on_b = diag_symmetric_cpu(f_on_b)
        else:
            c_on_b = None
        tmr.pause("SCF - Fock Diagonalization (sum)")
        rec.diag_s = time.perf_counter() - t_diag0

        tmr.start("SCF - MOC base change (sum)")
        mo_a = x_ext @ c_on_a
        mo_a *= np.where(mo_a[0, :] < 0.0, -1.0, 1.0)[None, :]
        if cfg.open_shell and c_on_b is not None:
            mo_b = x_ext @ c_on_b
            mo_b *= np.where(mo_b[0, :] < 0.0, -1.0, 1.0)[None, :]
        tmr.pause("SCF - MOC base change (sum)")

        tmr.start("Density build")
        occ_f = 1.0 if cfg.open_shell else 2.0
        ca_occ_ext = mo_a[:, :nco_ext]
        rho_ext_a = occ_f * (ca_occ_ext @ ca_occ_ext.T)
        rho_qm_a = rho_ext_a[mtb:, mtb:].copy()
        cur_mo_a = math.sqrt(occ_f) * ca_occ_ext[mtb:, :]
        if cfg.open_shell and mo_b is not None:
            cb_occ_ext = mo_b[:, :nco_b_ext]
            rho_ext_b = cb_occ_ext @ cb_occ_ext.T
            rho_qm_b = rho_ext_b[mtb:, mtb:].copy()
            cur_mo_b = cb_occ_ext[mtb:, :]
        else:
            rho_ext_b = None
            rho_qm_b = None
            cur_mo_b = None
        tmr.pause("Density build")

        tmr.start("Rho update & check")
        p_tot_new = _pack_qm_dens(rho_qm_a if not cfg.open_shell else (rho_qm_a + rho_qm_b))
        delta_p = p_tot_new - p_tot_np
        rho_diff = math.sqrt(2.0 * float(np.dot(delta_p, delta_p))) / float(m_qm)
        p_tot_np = p_tot_new
        e_diff = abs(e_iter - evieja)
        evieja = e_iter
        if (rho_diff <= cfg.told) and (e_diff <= cfg.etold):
            converged = True
        tmr.pause("Rho update & check")
        tmr.pause("Iteration")

        rec.total_s = time.perf_counter() - t_iter0
        step_log = SCFStepLog(
            step=niter, energy_iter=e_iter, rho_diff=rho_diff, e_diff=e_diff,
            diis_max_a=diis_max_a, diis_avg_a=diis_avg_a, diis_max_b=diis_max_b, diis_avg_b=diis_avg_b,
            iter_timing=rec if cfg.timers >= 2 else None,
        )
        history.append(step_log)
        if step_callback is not None:
            step_callback(step_log)

    if not converged:
        niter -= 1

    # Finalize pure-QM energies (`SCF.f90` post-loop)
    tmr.start("Finalize SCF")
    rc = p_tot_np @ c_full_np
    af = g_inv_np @ rc
    e2_final = float(np.dot(af, rc) - 0.5 * np.dot(af, g_mat_np @ af))
    e1_tot = float(np.dot(p_tot_np, h_tot_packed))
    e1_gas = float(np.dot(p_tot_np, h_gas_packed))
    e_ecp = float(np.dot(p_tot_np, v_ecp_packed)) if v_ecp_packed is not None else 0.0
    e_qmmm_elec = e1_tot - e1_gas

    if cfg.igrid == cfg.igrid2:
        xc_cache_final = xc_cache_scf
    else:
        fin_groups = build_dft_grid(
            geom.iz, geom.rqm, ao_basis, igrid=cfg.igrid,
            little_cube_size=cfg.little_cube_size, sphere_radius=cfg.sphere_radius,
            max_function_exponent=cfg.max_function_exponent, min_points_per_cube=cfg.min_points_per_cube,
            assign_all_functions=cfg.assign_all_functions, remove_zero_weights=cfg.remove_zero_weights,
            gpu_float32_becke=True,
        )
        xc_cache_final = build_xc_cache(fin_groups, ao_basis, geom.rqm, iexch=cfg.iexch, normalize=cfg.norm, use_float32=True)

    tmr.start("Exchange-correlation energy")
    if not cfg.open_shell:
        exc_fin_j, _ = evaluate_xc_closed(xc_cache_final, rho_qm_a, need_fock=False, need_energy=True, mo_occ=cur_mo_a)
    else:
        assert rho_qm_b is not None
        exc_fin_j, _, _ = evaluate_xc_open(xc_cache_final, rho_qm_a, rho_qm_b, need_fock=False, need_energy=True, mo_occ_a=cur_mo_a, mo_occ_b=cur_mo_b)
    exc_final = float(exc_fin_j)
    tmr.pause("Exchange-correlation energy")

    _write_mulliken_tb_scf(workdir, setup, rho_ext_a, rho_ext_b, cfg.open_shell)

    if setup.tbdft_calc == 2:
        # Write off-diagonal-doubled `rhofirstTB` (`write_rhofirstTB`, `tbdft_subs.f90:569-601`)
        rf_out = workdir / "rhofirstTB"
        da = rho_ext_a * 2.0
        da[np.diag_indices(m_tot)] = np.diag(rho_ext_a)
        with rf_out.open("w", encoding="utf-8") as fh:
            if cfg.open_shell and rho_ext_b is not None:
                db = rho_ext_b * 2.0
                db[np.diag_indices(m_tot)] = np.diag(rho_ext_b)
                for jj in range(m_tot):
                    for ii in range(m_tot):
                        fh.write(f" {da[ii, jj]:24.16E} {db[ii, jj]:24.16E}\n")
            else:
                for jj in range(m_tot):
                    for ii in range(m_tot):
                        fh.write(f" {da[ii, jj]:24.16E}\n")
        print(" RHOFIRST_TB writed")

    # Write `restart.out` (`m_qm` rows x `nco_ext` cols in pre-reorder `indexii` order)
    if cfg.frestart.strip():
        rst_out = Path(cfg.frestart.strip())
        if not rst_out.is_absolute():
            rst_out = workdir / rst_out
        write_restart(
            rst_out,
            mo_a=mo_a[mtb:, :],
            mo_b=(mo_b[mtb:, :] if mo_b is not None else None),
            rho_a=rho_qm_a,
            rho_b=rho_qm_b,
            nco=nco_ext,
            nunp=(nco_b_ext - nco_ext),
            open_shell=cfg.open_shell,
            indexii=ao_basis.indexii,
            rst_dens=cfg.rst_dens,
        )

    tmr.pause("Finalize SCF")
    tmr.pause("SCF")

    total_energy = e1_tot + e2_final + enuc + ens + exc_final
    return SCFResult(
        converged=converged,
        n_iterations=niter,
        final_scf_energy=evieja,
        total_energy=total_energy,
        e_one_electron=e1_gas - e_ecp,
        e_coulomb=e2_final,
        e_nuclear=enuc,
        e_xc=exc_final,
        e_qmmm_nuc=ens,
        e_qmmm_elec=e_qmmm_elec,
        nco=nco_qm,
        nco_b=nco_b_qm,
        eorbs_a=eorbs_a[mtb:],
        eorbs_b=(eorbs_b[mtb:] if eorbs_b is not None else None),
        mo_a=mo_a[mtb:, :m_qm],
        mo_b=(mo_b[mtb:, :m_qm] if mo_b is not None else None),
        rho_a=rho_qm_a,
        rho_b=rho_qm_b,
        history=history,
        timer=tmr,
        s_mat=s_mat,
        coulomb=coulomb,
        xc_cache_final=xc_cache_final,
        e_ecp=e_ecp,
        tbdft_state=TBDFTSCFState(setup=setup, rho_ext_a=rho_ext_a, rho_ext_b=rho_ext_b),
    )


def run_tbdft_td(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    workdir: Path,
    scf_result: SCFResult,
    v_ecp_packed: np.ndarray | None = None,
    movie_writer: MovieWriter | None = None,
    timer: HierarchicalTimer | None = None,
) -> TDDFTResult:
    """Execute Chimera Real-Time TD-DFT (`tbdft_calc == 1` or `tbdft_calc == 3`) via GPU `jax.lax.scan`."""
    tmr = timer if timer is not None else HierarchicalTimer(level=cfg.timers)
    assert isinstance(scf_result.tbdft_state, TBDFTSCFState)
    tb_state: TBDFTSCFState = scf_result.tbdft_state
    setup = tb_state.setup

    m_qm = setup.m_qm
    mtb = setup.mtb
    m_tot = setup.m_tot

    nco_qm, nco_b_qm = get_electron_counts(geom.iz, cfg.charge, cfg.nunp, cfg.open_shell)
    n_elec_qm = (2 * nco_qm) if not cfg.open_shell else (nco_qm + nco_b_qm)

    enuc, ens = compute_nuclear_repulsion(
        geom.iz, geom.rqm,
        geom.rmm if cfg.nsol > 0 else None,
        geom.pc_mm if cfg.nsol > 0 else None,
    )

    s_mat = scf_result.s_mat
    assert s_mat is not None and scf_result.coulomb is not None
    _, h_gas_packed, h_tot_packed = compute_one_electron_integrals(
        ao_basis, geom.iz, geom.rqm,
        rmm=geom.rmm if cfg.nsol > 0 else None,
        pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
        rmax=cfg.rmax, normalize=cfg.norm,
    )
    if v_ecp_packed is not None:
        h_gas_packed = h_gas_packed + v_ecp_packed
        h_tot_packed = h_tot_packed + v_ecp_packed
    coulomb = scf_result.coulomb

    tmr.start("TD - Exchange-correlation grid setup")
    td_groups = build_dft_grid(
        geom.iz, geom.rqm, ao_basis,
        igrid=cfg.igrid2,
        little_cube_size=cfg.little_cube_size,
        sphere_radius=cfg.sphere_radius,
        max_function_exponent=cfg.max_function_exponent,
        min_points_per_cube=cfg.min_points_per_cube,
        assign_all_functions=cfg.assign_all_functions,
        remove_zero_weights=cfg.remove_zero_weights,
        gpu_float32_becke=True,
    )
    xc_cache = build_xc_cache(td_groups, ao_basis, geom.rqm, iexch=cfg.iexch, normalize=cfg.norm, use_float32=True)
    tmr.pause("TD - Exchange-correlation grid setup", sync_after=xc_cache.sync_tensors())

    tmr.start("TD - TD Step")

    # Extended canonical orthonormalizer `(m_tot, m_tot)` (`TD.f90:632-716`, `getXY_TBDFT`)
    x_qm_j, y_qm_j = build_td_canonical_on(s_mat)
    x_ext_np = np.eye(m_tot, dtype=np.float64)
    y_ext_np = np.eye(m_tot, dtype=np.float64)
    x_ext_np[mtb:, mtb:] = np.asarray(x_qm_j)
    y_ext_np[mtb:, mtb:] = np.asarray(y_qm_j)
    x_ext_j = jnp.asarray(x_ext_np, dtype=jnp.float64)
    y_ext_j = jnp.asarray(y_ext_np, dtype=jnp.float64)
    x_ext_c = x_ext_j.astype(jnp.complex128)
    y_ext_c = y_ext_j.astype(jnp.complex128)

    dip_dense_np, dip_packed_np = compute_dipole_integrals(ao_basis, geom.rqm, normalize=cfg.norm)
    dip_dense_j = jnp.asarray(dip_dense_np, dtype=jnp.float64)
    dip_packed_j = jnp.asarray(dip_packed_np, dtype=jnp.float64)
    u_nuc_j = jnp.asarray(np.sum(geom.iz[:, None].astype(np.float64) * geom.rqm, axis=0), dtype=jnp.float64)
    qc = float(np.sum(geom.iz)) + (float(np.sum(geom.pc_mm)) if cfg.nsol > 0 else 0.0)
    dip_factor = qc / float(n_elec_qm)

    field_spec = load_td_fields(cfg, workdir)
    bias_spec = build_fock_bias(cfg, ao_basis, s_mat, workdir)

    iu_qm_np, ju_qm_np = np.triu_indices(m_qm)
    iu_j = jnp.asarray(iu_qm_np, dtype=jnp.int32)
    ju_j = jnp.asarray(ju_qm_np, dtype=jnp.int32)
    h_tot_j = jnp.asarray(h_tot_packed, dtype=jnp.float64)
    c_full_j = build_dense_coulomb_matrix_if_small(coulomb)

    h_tb_base_j = jnp.asarray(setup.h_tb_base, dtype=jnp.float64)
    h_tb_bias_j = jnp.asarray(setup.h_tb_bias_unit, dtype=jnp.float64)

    # DLVN mask `W` (`1.0` on `[0:mtb, 0:mtb]`, `0.5` on `[0:mtb, mtb:]` & `[mtb:, 0:mtb]`, `0.0` on `[mtb:, mtb:]`)
    dlvn_w_np = np.zeros((m_tot, m_tot), dtype=np.float64)
    dlvn_w_np[:mtb, :mtb] = 1.0
    dlvn_w_np[:mtb, mtb:] = 0.5
    dlvn_w_np[mtb:, :mtb] = 0.5
    dlvn_w_j = jnp.asarray(dlvn_w_np, dtype=jnp.complex128)

    rhofirst_a_j = (
        jnp.asarray(setup.rhofirst_a, dtype=jnp.complex128)
        if setup.rhofirst_a is not None
        else jnp.zeros((m_tot, m_tot), dtype=jnp.complex128)
    )
    rhofirst_b_j = (
        jnp.asarray(setup.rhofirst_b, dtype=jnp.complex128)
        if setup.rhofirst_b is not None
        else jnp.zeros((m_tot, m_tot), dtype=jnp.complex128)
    )

    # Initial extended AO -> ON density (`tbdft_td_init`, `tbdft_subs.f90:139-185`)
    rho0_ext_a_np = tb_state.rho_ext_a.copy()
    rho0_ext_a_np[mtb:, mtb:] = scf_result.rho_a
    rho0_a_c = jnp.asarray(rho0_ext_a_np, dtype=jnp.complex128)
    rho_on_a = jnp.matmul(y_ext_c.T, jnp.matmul(rho0_a_c, y_ext_c))
    ra_qm0 = jnp.asarray(scf_result.rho_a, dtype=jnp.float64)

    if cfg.open_shell:
        assert tb_state.rho_ext_b is not None and scf_result.rho_b is not None
        rho0_ext_b_np = tb_state.rho_ext_b.copy()
        rho0_ext_b_np[mtb:, mtb:] = scf_result.rho_b
        rho0_b_c = jnp.asarray(rho0_ext_b_np, dtype=jnp.complex128)
        rho_on_b = jnp.matmul(y_ext_c.T, jnp.matmul(rho0_b_c, y_ext_c))
        rb_qm0 = jnp.asarray(scf_result.rho_b, dtype=jnp.float64)
        p_packed0 = pack_real_density_jnp(ra_qm0 + rb_qm0, iu_j, ju_j)
    else:
        rho_on_b = jnp.zeros((m_tot, m_tot), dtype=jnp.complex128)
        rb_qm0 = jnp.zeros((m_qm, m_qm), dtype=jnp.float64)
        p_packed0 = pack_real_density_jnp(ra_qm0, iu_j, ju_j)

    propagator = int(cfg.propagator)
    ntdstep_in = int(cfg.ntdstep)
    ntdstep_actual = ntdstep_in if propagator == 1 else (ntdstep_in + 180)
    tdstep = float(cfg.tdstep)
    nbch = int(cfg.nbch)
    nbch_pred = min(nbch, max(4, nbch // 2))
    td_eu_step = int(cfg.td_eu_step)
    need_exc_td = cfg.energy_all_iterations
    solv_shift = -0.5 * (1.0 - 1.0 / float(cfg.epsilon)) * (float(cfg.charge * cfg.charge) / float(cfg.a0))
    tbdft_calc = setup.tbdft_calc
    start_tdtb = setup.start_tdtb
    end_tdtb = setup.end_tdtb
    driving_rate = setup.driving_rate

    def _dipole_debye_jnp(p_pack: jax.Array) -> jax.Array:
        u_el = jnp.dot(dip_packed_j, p_pack)
        return (u_nuc_j - dip_factor * u_el) * DEBYE_LIO

    def _solve_j_fast(p_pack: jax.Array) -> tuple[jax.Array, jax.Array]:
        if c_full_j is not None:
            rc = jnp.dot(p_pack, c_full_j)
            af = jnp.dot(coulomb.g_inv, rc)
            e2_v = jnp.dot(af, rc) - 0.5 * jnp.dot(af, jnp.dot(coulomb.g_mat, af))
            return e2_v, h_tot_j + jnp.dot(c_full_j, af)
        return solve_coulomb_ri_j(coulomb, p_pack, h_tot_j, energy_only=False)

    def _bias_ramp_jnp(istep: jax.Array) -> jax.Array:
        if tbdft_calc != 1:
            return jnp.asarray(1.0, dtype=jnp.float64)
        denom = float(max(1, end_tdtb - start_tdtb))
        ramp = 0.5 * (1.0 - jnp.cos(jnp.pi * (istep - start_tdtb).astype(jnp.float64) / denom))
        val = jnp.where(istep < start_tdtb, 0.0, ramp)
        return jnp.where(istep >= end_tdtb, 1.0, val)

    def _dlvn_gamma_jnp(istep: jax.Array) -> jax.Array:
        if tbdft_calc != 3:
            return jnp.asarray(0.0, dtype=jnp.float64)
        diff_s = (istep - 1200).astype(jnp.float64)
        g_ramp = driving_rate * jnp.exp(-0.0001 * diff_s * diff_s)
        g_val = jnp.where(istep <= 200, 0.0, g_ramp)
        return jnp.where(istep > 1200, driving_rate, g_val)

    def _build_chimera_fock_on_jnp(
        p_pack: jax.Array,
        ra_qm: jax.Array,
        rb_qm: jax.Array,
        t_au: jax.Array,
        istep: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        e2, f_hj_pack = _solve_j_fast(p_pack)
        if xc_cache.mode == "eager_single":
            assert xc_cache.eager_phi4 is not None and xc_cache.eager_hess1 is not None and xc_cache.eager_hess2 is not None and xc_cache.eager_weights is not None
            if not cfg.open_shell:
                exc_v, v_raw = eval_block_closed(
                    True, need_exc_td, False, ra_qm.astype(xc_cache.dtype),
                    xc_cache.eager_phi4, xc_cache.eager_hess1, xc_cache.eager_hess2, xc_cache.eager_weights,
                )
                v_xc_a = 0.5 * (v_raw + v_raw.T)
                v_xc_b = jnp.zeros_like(ra_qm)
            else:
                exc_v, vab_raw = eval_block_open(
                    True, need_exc_td, False, ra_qm.astype(xc_cache.dtype), rb_qm.astype(xc_cache.dtype),
                    xc_cache.eager_phi4, xc_cache.eager_hess1, xc_cache.eager_hess2, xc_cache.eager_weights,
                )
                va_r, vb_r = vab_raw[:, :m_qm], vab_raw[:, m_qm:]
                v_xc_a = 0.5 * (va_r + va_r.T)
                v_xc_b = 0.5 * (vb_r + vb_r.T)
        else:
            if not cfg.open_shell:
                exc_v, v_xc_a_opt = evaluate_xc_closed(xc_cache, ra_qm, need_fock=True, need_energy=need_exc_td)
                assert v_xc_a_opt is not None
                v_xc_a = v_xc_a_opt
                v_xc_b = jnp.zeros_like(ra_qm)
            else:
                exc_v, v_xc_a_opt, v_xc_b_opt = evaluate_xc_open(xc_cache, ra_qm, rb_qm, need_fock=True, need_energy=need_exc_td)
                assert v_xc_a_opt is not None and v_xc_b_opt is not None
                v_xc_a = v_xc_a_opt
                v_xc_b = v_xc_b_opt
        assert v_xc_a is not None
        exc_out = exc_v if need_exc_td else jnp.asarray(0.0, dtype=jnp.float64)

        e_vec = eval_electric_field_jnp(field_spec, t_au)
        has_e = jnp.max(jnp.abs(e_vec)) >= 1.0e-16
        dip_cur = _dipole_debye_jnp(p_pack)
        e_field = jnp.where(has_e, -jnp.sum(e_vec * dip_cur) / DEBYE_LIO + solv_shift, 0.0)
        e1 = e_field + jnp.sum(p_pack * h_tot_j)

        v_fld = jnp.where(has_e, jnp.sum(e_vec[:, None, None] * dip_dense_j, axis=0), 0.0)
        bias_sc = eval_fock_bias_scale_jnp(
            bias_spec.active, bias_spec.is_shaped, bias_spec.timegrow, bias_spec.timefall, bias_spec.timeamp0, t_au
        )
        f_qm_base = unpack_op_jnp(f_hj_pack, iu_j, ju_j, m_qm) + v_fld + bias_sc * bias_spec.v_bias_ao

        ft = _bias_ramp_jnp(istep)
        h_chim = h_tb_base_j + ft * h_tb_bias_j

        f_ao_a = h_chim.at[mtb:, mtb:].set(f_qm_base + v_xc_a)
        f_on_a = jnp.matmul(x_ext_j.T, jnp.matmul(f_ao_a, x_ext_j))
        if cfg.open_shell:
            f_ao_b = h_chim.at[mtb:, mtb:].set(f_qm_base + v_xc_b)
            f_on_b = jnp.matmul(x_ext_j.T, jnp.matmul(f_ao_b, x_ext_j))
        else:
            f_on_b = jnp.zeros_like(f_on_a)
        return e1, e2, exc_out, f_on_a, f_on_b

    s_mat_j = jnp.asarray(s_mat, dtype=jnp.float64)
    z_sum_qm = float(np.sum(geom.iz))

    @jax.jit
    def _scan_tb_chunk(carry, isteps: jax.Array):
        def step_body(state, istep: jax.Array):
            (
                rho_a_on, rho_b_on,
                rho_old_a, rho_old_b,
                p_pack, ra_qm, rb_qm,
                f1a_a, f1b_a, f1a_b, f1b_b,
                last_e2, last_exc,
            ) = state

            is_lpfrg = (propagator == 1) | (istep < 200)
            t_lpfrg = (istep - 1).astype(jnp.float64) * (tdstep if propagator == 1 else (0.1 * tdstep))
            t_mag = (istep - 180).astype(jnp.float64) * tdstep
            t_au = jnp.where(is_lpfrg, t_lpfrg, t_mag)
            t_fs = t_au * FS_PER_AU

            # Pre-step AO density (`rhold_AOTB` for `tbdft_calc == 1`, and input to `transport_TB` for `tbdft_calc == 3`)
            rho_ao_pre_a = jnp.matmul(x_ext_c, jnp.matmul(rho_a_on, x_ext_c.T))
            rho_ao_pre_b = jnp.matmul(x_ext_c, jnp.matmul(rho_b_on, x_ext_c.T)) if cfg.open_shell else rho_b_on

            def _do_verlet(_):
                dt_l = jnp.asarray(tdstep if propagator == 1 else (0.1 * tdstep), dtype=jnp.float64)
                e1_l, e2_l, exc_l, fon_a, fon_b = _build_chimera_fock_on_jnp(p_pack, ra_qm, rb_qm, t_au, istep)

                def _verlet_spin(fon, r_cur, r_prev):
                    fon_c = fon.astype(jnp.complex128)
                    comm = jnp.matmul(fon_c, r_cur) - jnp.matmul(r_cur, fon_c)
                    r_prev_eff = jnp.where(istep == 1, r_cur + 2j * dt_l * comm, r_prev)
                    is_euler = (td_eu_step != 0) & ((istep % max(1, td_eu_step)) == 0)
                    r_next = jnp.where(is_euler, r_cur - 1j * dt_l * comm, r_prev_eff - 2j * dt_l * comm)
                    return r_next, r_cur

                new_ra_on, next_old_a = _verlet_spin(fon_a, rho_a_on, rho_old_a)
                if cfg.open_shell:
                    new_rb_on, next_old_b = _verlet_spin(fon_b, rho_b_on, rho_old_b)
                else:
                    new_rb_on, next_old_b = rho_b_on, rho_old_b

                nf1a_a = jnp.where((propagator == 2) & (istep == 185), fon_a, f1a_a)
                nf1b_a = jnp.where((propagator == 2) & (istep == 195), fon_a, f1b_a)
                nf1a_b = jnp.where((propagator == 2) & (istep == 185), fon_b, f1a_b)
                nf1b_b = jnp.where((propagator == 2) & (istep == 195), fon_b, f1b_b)
                d_ao_zero = jnp.zeros_like(rho_a_on)
                return (
                    e1_l, e2_l, exc_l,
                    new_ra_on, new_rb_on, next_old_a, next_old_b,
                    nf1a_a, nf1b_a, nf1a_b, nf1b_b,
                    d_ao_zero, d_ao_zero,
                )

            def _do_magnus(_):
                dt_m = jnp.asarray(tdstep, dtype=jnp.float64)
                e_vec = eval_electric_field_jnp(field_spec, t_au)
                has_e = jnp.max(jnp.abs(e_vec)) >= 1.0e-16
                dip_cur = _dipole_debye_jnp(p_pack)
                e_field = jnp.where(has_e, -jnp.sum(e_vec * dip_cur) / DEBYE_LIO + solv_shift, 0.0)
                e1_m = e_field + jnp.sum(p_pack * h_tot_j)

                # `transport_TB` (`tbdft_subs.f90:603-672`): computed at START of Magnus step before predictor!
                gam_d = _dlvn_gamma_jnp(istep)
                d_ao_a = gam_d * dlvn_w_j * (rho_ao_pre_a - rhofirst_a_j)
                d_on_a = jnp.matmul(y_ext_c.T, jnp.matmul(d_ao_a, y_ext_c)) if tbdft_calc == 3 else jnp.zeros_like(rho_a_on)
                if cfg.open_shell and tbdft_calc == 3:
                    d_ao_b = gam_d * dlvn_w_j * (rho_ao_pre_b - rhofirst_b_j)
                    d_on_b = jnp.matmul(y_ext_c.T, jnp.matmul(d_ao_b, y_ext_c))
                else:
                    d_ao_b = jnp.zeros_like(rho_a_on)
                    d_on_b = jnp.zeros_like(rho_a_on)

                f3_a = 1.75 * f1b_a - 0.75 * f1a_a
                rho4_a = magnus_bch_real_split(f3_a, rho_a_on, nbch_pred, 0.5 * dt_m, fusable_mm=False)
                fba_a = jnp.matmul(x_ext_j, jnp.matmul(jnp.real(rho4_a), x_ext_j.T))
                pa_pred = fba_a[mtb:, mtb:]
                if cfg.open_shell:
                    f3_b = 1.75 * f1b_b - 0.75 * f1a_b
                    rho4_b = magnus_bch_real_split(f3_b, rho_b_on, nbch_pred, 0.5 * dt_m, fusable_mm=False)
                    fba_b = jnp.matmul(x_ext_j, jnp.matmul(jnp.real(rho4_b), x_ext_j.T))
                    pb_pred = fba_b[mtb:, mtb:]
                    p_pred_pack = pack_real_density_jnp(pa_pred + pb_pred, iu_j, ju_j)
                else:
                    pb_pred = rb_qm
                    p_pred_pack = pack_real_density_jnp(pa_pred, iu_j, ju_j)

                _, _, _, fmid_a, fmid_b = _build_chimera_fock_on_jnp(p_pred_pack, pa_pred, pb_pred, t_au, istep)
                unit_ra_on = magnus_bch_real_split(fmid_a, rho_a_on, nbch, dt_m, fusable_mm=False)
                new_ra_on = unit_ra_on - d_on_a if tbdft_calc == 3 else unit_ra_on
                if cfg.open_shell:
                    unit_rb_on = magnus_bch_real_split(fmid_b, rho_b_on, nbch, dt_m, fusable_mm=False)
                    new_rb_on = unit_rb_on - d_on_b if tbdft_calc == 3 else unit_rb_on
                else:
                    new_rb_on = rho_b_on

                return (
                    e1_m, last_e2, last_exc,
                    new_ra_on, new_rb_on, rho_old_a, rho_old_b,
                    f1b_a, fmid_a, f1b_b, fmid_b,
                    d_ao_a, d_ao_b,
                )

            (
                e1_s, e2_s, exc_s,
                next_ra_on, next_rb_on, next_old_a, next_old_b,
                nf1a_a, nf1b_a, nf1a_b, nf1b_b,
                d_ao_a_s, d_ao_b_s,
            ) = jax.lax.cond(is_lpfrg, _do_verlet, _do_magnus, operand=None)

            next_ra_ao_full = jnp.matmul(x_ext_j, jnp.matmul(jnp.real(next_ra_on), x_ext_j.T))
            next_ra_qm = next_ra_ao_full[mtb:, mtb:]
            if cfg.open_shell:
                next_rb_ao_full = jnp.matmul(x_ext_j, jnp.matmul(jnp.real(next_rb_on), x_ext_j.T))
                next_rb_qm = next_rb_ao_full[mtb:, mtb:]
                next_p_pack = pack_real_density_jnp(next_ra_qm + next_rb_qm, iu_j, ju_j)
            else:
                next_rb_ao_full = jnp.zeros_like(next_ra_ao_full)
                next_rb_qm = rb_qm
                next_p_pack = pack_real_density_jnp(next_ra_qm, iu_j, ju_j)

            dip_after = _dipole_debye_jnp(next_p_pack)
            write_dip = jnp.where((propagator > 1) & is_lpfrg, ((istep - 1) % 10) == 0, True)
            e_tot_s = e1_s + e2_s + enuc + ens + exc_s

            # Electrode & QM current / Mulliken summaries (`tbdft_td_output`, `tbdft_subs.f90:455-566`)
            if tbdft_calc == 1:
                drho_a = next_ra_ao_full - jnp.real(rho_ao_pre_a)
                drho_b = (next_rb_ao_full - jnp.real(rho_ao_pre_b)) if cfg.open_shell else jnp.zeros_like(drho_a)
            else:
                drho_a = jnp.real(d_ao_a_s)
                drho_b = jnp.real(d_ao_b_s) if cfg.open_shell else jnp.zeros_like(drho_a)

            drho_tot = drho_a + drho_b if cfg.open_shell else drho_a
            i_tb_elec = jnp.sum(jnp.diag(drho_tot)[:mtb].reshape((setup.n_bias, setup.n_attb)), axis=1)
            i_tb_m = jnp.sum(drho_tot[mtb:, mtb:] * s_mat_j)

            tot_ao_full = (next_ra_ao_full + next_rb_ao_full) if cfg.open_shell else next_ra_ao_full
            q_tb_elec = float(setup.n_attb) - jnp.sum(jnp.diag(tot_ao_full)[:mtb].reshape((setup.n_bias, setup.n_attb)), axis=1)
            q_m_tb = z_sum_qm - jnp.sum(tot_ao_full[mtb:, mtb:] * s_mat_j)

            new_state = (
                next_ra_on, next_rb_on,
                next_old_a, next_old_b,
                next_p_pack, next_ra_qm, next_rb_qm,
                nf1a_a, nf1b_a, nf1a_b, nf1b_b,
                e2_s, exc_s,
            )
            out_row = (istep, t_fs, e_tot_s, e1_s, e2_s, exc_s, dip_after, write_dip, i_tb_elec, i_tb_m, q_tb_elec, q_m_tb)
            return new_state, out_row

        return jax.lax.scan(step_body, carry, isteps)

    f1_zero = jnp.zeros((m_tot, m_tot), dtype=jnp.float64)
    state = (
        rho_on_a, rho_on_b,
        rho_on_a, rho_on_b,
        p_packed0, ra_qm0, rb_qm0,
        f1_zero, f1_zero, f1_zero, f1_zero,
        jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64),
    )

    dip_td_path = workdir / "dipole_moment_td"
    dip_buf = io.StringIO()
    dip_buf.write(f"# {tdstep:12.5E} {float(cfg.fx):12.5E} {float(cfg.fy):12.5E} {float(cfg.fz):12.5E}\n")
    cur_buf = io.StringIO()
    mul_buf = io.StringIO()

    e1_last = 0.0
    e2_last = 0.0
    exc_last = 0.0
    etot_last = 0.0

    chunk_len = 1000
    step0 = 1
    while step0 <= ntdstep_actual:
        cur_n = min(chunk_len, ntdstep_actual - step0 + 1)
        isteps_arr = jnp.arange(step0, step0 + cur_n, dtype=jnp.int32)
        state, outs = _scan_tb_chunk(state, isteps_arr)

        ist_np = np.asarray(outs[0])
        tfs_np = np.asarray(outs[1])
        etot_np = np.asarray(outs[2])
        e1_np = np.asarray(outs[3])
        e2_np = np.asarray(outs[4])
        exc_np = np.asarray(outs[5])
        dip_np = np.asarray(outs[6])
        wdip_np = np.asarray(outs[7], dtype=bool)
        itb_np = np.asarray(outs[8])
        itm_np = np.asarray(outs[9])
        qtb_np = np.asarray(outs[10])
        qtm_np = np.asarray(outs[11])

        if np.any(wdip_np):
            dip_table = np.column_stack([tfs_np[wdip_np], dip_np[wdip_np]])
            np.savetxt(dip_buf, dip_table, fmt=" %15.8E  %15.8E  %15.8E  %15.8E")

        if cfg.verbose > 2:
            out_lines: list[str] = []
            for idx_i in range(cur_n):
                ist_v = int(ist_np[idx_i])
                out_lines.append(
                    f"  TD Step: {ist_v:6d} - Time: {float(tfs_np[idx_i]):12.6f} fs - Energy : {float(etot_np[idx_i]):12.6f} A.U."
                )
                if tbdft_calc == 3 and ist_v >= 200:
                    out_lines.append(" Transport TB: Adding driving term to the density.")
            if out_lines:
                print("\n".join(out_lines))

        # Write `currentTB` and `mullikenTB` for `istep >= 2` (`tbdft_td_output`, `tbdft_subs.f90:484-565`)
        for idx_i in range(cur_n):
            ist_v = int(ist_np[idx_i])
            if ist_v == 1:
                continue
            for ii in range(setup.n_bias):
                cur_buf.write(f" Current TB electrode {ii + 1:11d} {float(itb_np[idx_i, ii]):23.15E}\n")
            cur_buf.write(f" Current DFT part M {float(itm_np[idx_i]):23.15E}\n")
            for ii in range(setup.n_bias):
                mul_buf.write(f" Mulliken TB electrode {ii + 1:11d} {float(qtb_np[idx_i, ii]):23.15E}\n")
            mul_buf.write(f" Mulliken DFT  part M {float(qtm_np[idx_i]):23.15E}\n")

        e1_last = float(e1_np[cur_n - 1])
        e2_last = float(e2_np[cur_n - 1])
        exc_last = float(exc_np[cur_n - 1])
        etot_last = float(etot_np[cur_n - 1])
        step0 += cur_n

    if ntdstep_actual > 0:
        dip_td_path.write_text(dip_buf.getvalue(), encoding="utf-8")
        (workdir / "currentTB").write_text(cur_buf.getvalue(), encoding="utf-8")
        (workdir / "mullikenTB").write_text(mul_buf.getvalue(), encoding="utf-8")

    p_end_np = np.asarray(state[4])
    e1_gas_end = float(np.dot(p_end_np, h_gas_packed))
    e1_tot_end = float(np.dot(p_end_np, h_tot_packed))
    e_ecp_end = float(np.dot(p_end_np, v_ecp_packed)) if v_ecp_packed is not None else 0.0
    e_qmmm_elec = e1_tot_end - e1_gas_end
    e1_printed = e1_last - e_qmmm_elec - e_ecp_end

    tmr.pause("TD - TD Step")

    return TDDFTResult(
        n_steps_executed=ntdstep_actual,
        total_energy=etot_last,
        e_one_electron=e1_printed,
        e_coulomb=e2_last,
        e_nuclear=enuc,
        e_xc=exc_last,
        e_qmmm_nuc=ens,
        e_qmmm_elec=e_qmmm_elec,
    )
