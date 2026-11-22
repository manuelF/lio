"""Device-resident Real-Time TD-DFT engine (`TD.f90`, `propagators.f90`, `field_subs.f90`).

Key capabilities & performance architecture:
  - Fused GPU `jax.lax.scan` (`TD_SCAN_CHUNK = 2500`) over 50,000–100,000 steps with L2-cached
    Tier-1 eager `(phi4, hess1, hess2)` XC evaluation (zero basis reconstruction inside TD loop!)
    and contiguous dense BLAS-2 RI-J contraction (zero indexed gather/scatter per step!)
  - `propagator == 1`: Verlet leapfrog (with exact `istep == 1` `Im = 2i` initialization)
  - `propagator == 2`: 199-step `0.1 * tdstep` leapfrog warmup (`F1a@185`, `F1b@195`) +
    Magnus predictor-corrector (`1.75*F1b - 0.75*F1a`, half-order predictor + full-`NBCH`
    real-split Hermitian BCH corrector, total `ntdstep + 180` steps)
  - Shaped / kick isotropic & anisotropic external electric fields (`+E(t) . <mu|r|nu>` in Fock)
  - Löwdin-projected Fock bias potentials (`fockbias_subs.f90`)
  - `tdrestart = T` (`td_in.restart` / `td_a_in.restart`, `td_b_in.restart`) + 20-step McWeeny
    idempotency purification (`td_rho_purify = 1`, keeping `istep == 1` `Pmat_vec` unpurified!)
  - Vectorized C `np.savetxt` `dipole_moment_td` output & `MovieWriter` frames
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np

from .basis import BasisSetData
from .cubegen import MovieWriter
from .grid import build_dft_grid
from .input_parser import LioConfig, SystemGeometry
from .integrals import (
    CoulombFitData,
    build_coulomb_fit_data,
    compute_dipole_integrals,
    compute_nuclear_repulsion,
    compute_one_electron_integrals,
    solve_coulomb_ri_j,
)
from .properties import DEBYE_LIO, compute_mulliken_charges, write_mulliken_files
from .scf import SCFResult, get_electron_counts
from .timers import HierarchicalTimer, sync_jax
from .xc import (
    _eval_block_closed,
    _eval_block_open,
    build_xc_cache,
    evaluate_xc_closed,
    evaluate_xc_open,
)


FS_PER_AU: float = 0.024190
TD_SCAN_CHUNK: int = 2500


@dataclass
class TDFieldSpec:
    """Vectorized shaped electric field table (`shape_data.f90`)."""

    n_pulses: int
    shape_type: jax.Array   # (N,) int32
    periodic: jax.Array     # (N,) bool
    t_start: jax.Array      # (N,) float64
    t_end: jax.Array        # (N,) float64
    t_decay: jax.Array      # (N,) float64
    center: jax.Array       # (N,) float64
    amp_xyz: jax.Array      # (N, 3) float64


@dataclass
class FockBiasSpec:
    """Löwdin-projected atomic Fock bias potential (`fockbias_subs.f90`)."""

    active: bool
    v_bias_ao: jax.Array    # (M, M) float64
    is_shaped: bool = False
    timegrow: float = 0.0
    timefall: float = 0.0
    timeamp0: float = 0.01


@dataclass
class TDDFTResult:
    n_steps_executed: int
    total_energy: float
    e_one_electron: float
    e_coulomb: float
    e_nuclear: float
    e_xc: float
    e_qmmm_nuc: float
    e_qmmm_elec: float


def _parse_fortran_float(tok: str) -> float:
    return float(re.sub(r"(?<=[0-9.])([dD])(?=[+-]?[0-9])", "e", tok.strip()))


def _parse_fortran_bool(tok: str) -> bool:
    return tok.strip().lower() in {"t", ".true.", "true", ".t."}


def load_td_fields(cfg: LioConfig, workdir: Path) -> TDFieldSpec:
    """Parse legacy `field=T` and/or `field_iso_file` / `field_aniso_file` (`field_subs.f90`)."""
    shapes: list[int] = []
    periodics: list[bool] = []
    starts: list[float] = []
    ends: list[float] = []
    decays: list[float] = []
    centers: list[float] = []
    amps: list[list[float]] = []

    field_flag = bool(getattr(cfg, "field", False))
    fx = float(getattr(cfg, "fx", 0.0))
    fy = float(getattr(cfg, "fy", 0.0))
    fz = float(getattr(cfg, "fz", 0.0))
    n_iso = int(getattr(cfg, "nfields_iso", 0) or getattr(cfg, "n_fields_iso", 0))
    n_aniso = int(getattr(cfg, "nfields_aniso", 0) or getattr(cfg, "n_fields_aniso", 0))

    if field_flag:
        shapes.append(1)
        periodics.append(False)
        starts.append(0.0)
        ends.append(0.2)
        decays.append(0.2 / 50.0)
        centers.append(0.1)
        amps.append([fx, fy, fz])
    else:
        if n_iso > 0:
            iso_name = str(getattr(cfg, "field_iso_file", "field.in")).strip()
            p_iso = Path(iso_name) if Path(iso_name).is_absolute() else (workdir / iso_name)
            lines = [ln.strip() for ln in p_iso.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("!")]
            for idx in range(n_iso):
                toks = lines[idx].split()
                shapes.append(int(toks[0]))
                periodics.append(_parse_fortran_bool(toks[1]))
                starts.append(_parse_fortran_float(toks[2]))
                ends.append(_parse_fortran_float(toks[3]))
                decays.append(_parse_fortran_float(toks[4]))
                centers.append(_parse_fortran_float(toks[5]))
                amps.append([_parse_fortran_float(toks[6]), _parse_fortran_float(toks[7]), _parse_fortran_float(toks[8])])

        if n_aniso > 0:
            aniso_name = str(getattr(cfg, "field_aniso_file", "fieldaniso.in")).strip()
            p_aniso = Path(aniso_name) if Path(aniso_name).is_absolute() else (workdir / aniso_name)
            lines = [ln.strip() for ln in p_aniso.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("!")]
            for idx in range(3 * n_aniso):
                coord_idx = idx % 3
                toks = lines[idx].split()
                shapes.append(int(toks[0]))
                periodics.append(_parse_fortran_bool(toks[1]))
                starts.append(_parse_fortran_float(toks[2]))
                ends.append(_parse_fortran_float(toks[3]))
                decays.append(_parse_fortran_float(toks[4]))
                centers.append(_parse_fortran_float(toks[5]))
                vec = [0.0, 0.0, 0.0]
                vec[coord_idx] = _parse_fortran_float(toks[6])
                amps.append(vec)

    if not shapes:
        return TDFieldSpec(
            n_pulses=0,
            shape_type=jnp.zeros((0,), dtype=jnp.int32),
            periodic=jnp.zeros((0,), dtype=bool),
            t_start=jnp.zeros((0,), dtype=jnp.float64),
            t_end=jnp.zeros((0,), dtype=jnp.float64),
            t_decay=jnp.ones((0,), dtype=jnp.float64),
            center=jnp.zeros((0,), dtype=jnp.float64),
            amp_xyz=jnp.zeros((0, 3), dtype=jnp.float64),
        )

    return TDFieldSpec(
        n_pulses=len(shapes),
        shape_type=jnp.asarray(shapes, dtype=jnp.int32),
        periodic=jnp.asarray(periodics, dtype=bool),
        t_start=jnp.asarray(starts, dtype=jnp.float64),
        t_end=jnp.asarray(ends, dtype=jnp.float64),
        t_decay=jnp.asarray(decays, dtype=jnp.float64),
        center=jnp.asarray(centers, dtype=jnp.float64),
        amp_xyz=jnp.asarray(amps, dtype=jnp.float64),
    )


def build_fock_bias(cfg: LioConfig, ao_basis: BasisSetData, s_mat: np.ndarray, workdir: Path) -> FockBiasSpec:
    """Build `V_bias = S^{1/2} diag(w_{Nuc(mu)}) S^{1/2}` (`fockbias_subs.f90`)."""
    m = ao_basis.num_functions
    active = bool(getattr(cfg, "fockbias_is_active", False))
    if not active:
        return FockBiasSpec(active=False, v_bias_ao=jnp.zeros((m, m), dtype=jnp.float64))

    fname = str(getattr(cfg, "fockbias_readfile", "atombias.in")).strip()
    fpath = Path(fname) if Path(fname).is_absolute() else (workdir / fname)
    raw_tokens = fpath.read_text(encoding="utf-8").replace("D", "E").replace("d", "e").split()
    w_atom = np.array([float(x) for x in raw_tokens[: cfg.natom]], dtype=np.float64)
    w_func = w_atom[ao_basis.func_atom]

    evals, evecs = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
    s_half = (evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]) @ evecs.T
    s_half = np.where(np.abs(s_half) < 1.0e-10, 0.0, s_half)
    v_bias = (s_half * w_func[None, :]) @ s_half.T

    return FockBiasSpec(
        active=True,
        v_bias_ao=jnp.asarray(v_bias, dtype=jnp.float64),
        is_shaped=bool(getattr(cfg, "fockbias_is_shaped", False)),
        timegrow=float(getattr(cfg, "fockbias_timegrow", 0.0)),
        timefall=float(getattr(cfg, "fockbias_timefall", 0.0)),
        timeamp0=float(getattr(cfg, "fockbias_timeamp0", 0.01)),
    )


def eval_fock_bias_scale_np(bias: FockBiasSpec, t_au: float) -> float:
    if not bias.active:
        return 0.0
    scale = 1.0
    if bias.is_shaped:
        amp0 = max(abs(bias.timeamp0), 1e-30)
        if t_au <= bias.timegrow:
            scale *= math.exp(-(((t_au - bias.timegrow) / amp0) ** 2))
        if t_au >= bias.timefall:
            scale *= math.exp(-(((t_au - bias.timefall) / amp0) ** 2))
    return 0.0 if scale < 1.0e-16 else scale


def _eval_fock_bias_scale_jnp(
    active: bool,
    is_shaped: bool,
    timegrow: float,
    timefall: float,
    timeamp0: float,
    t_au: jax.Array,
) -> jax.Array:
    if not active:
        return jnp.asarray(0.0, dtype=jnp.float64)
    scale = jnp.asarray(1.0, dtype=jnp.float64)
    if is_shaped:
        amp0 = max(abs(timeamp0), 1e-30)
        scale = jnp.where(
            t_au <= timegrow,
            scale * jnp.exp(-(((t_au - timegrow) / amp0) ** 2)),
            scale,
        )
        scale = jnp.where(
            t_au >= timefall,
            scale * jnp.exp(-(((t_au - timefall) / amp0) ** 2)),
            scale,
        )
    return jnp.where(scale < 1.0e-16, 0.0, scale)


def _eval_electric_field_jnp(field_spec: TDFieldSpec, t_au: jax.Array) -> jax.Array:
    """Evaluate total `(Ex, Ey, Ez)` in a.u. at `t_au` (`shape_data.f90:41-127`)."""
    if field_spec.n_pulses == 0:
        return jnp.zeros((3,), dtype=jnp.float64)

    period = jnp.maximum(field_spec.t_end - field_spec.t_start, 1.0e-30)
    tau_per = t_au - jnp.floor(t_au / period) * period
    tau = jnp.where(field_spec.periodic, tau_per, t_au)
    in_win = field_spec.periodic | ((t_au >= field_spec.t_start) & (t_au <= field_spec.t_end))

    safe_dec = jnp.where(jnp.abs(field_spec.t_decay) > 1.0e-30, field_spec.t_decay, 1.0)
    arg = (tau - field_spec.center) / safe_dec
    arg_clip = jnp.clip(arg, -30.0, 30.0)

    env_gauss = jnp.exp(-(arg_clip * arg_clip))
    env_sin = jnp.sin(arg)
    env_cos = jnp.cos(arg)

    st = field_spec.shape_type
    env = jnp.ones_like(tau)
    env = jnp.where((st >= 1) & (st <= 3), env_gauss, env)
    env = jnp.where((st == 4) | (st == 5), env_sin, env)
    env = jnp.where((st == 6) | (st == 7), env_cos, env)
    env = jnp.where(in_win, env, 0.0)

    e_vec = jnp.sum(env[:, None] * field_spec.amp_xyz, axis=0)
    return jnp.where(jnp.max(jnp.abs(e_vec)) < 1.0e-16, jnp.zeros((3,), dtype=jnp.float64), e_vec)


def _build_td_canonical_on(s_mat: np.ndarray) -> tuple[jax.Array, jax.Array]:
    """Canonical orthonormalizer `X = U / sqrt(s)`, `Y = U * sqrt(s)` (`TD.f90:632-716`)."""
    evals, evecs = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
    keep = evals >= 1.0e-6
    inv_sqrt = np.where(keep, 1.0 / np.sqrt(np.maximum(evals, 1.0e-30)), 0.0)
    sqrt_s = np.where(keep, np.sqrt(np.maximum(evals, 0.0)), 0.0)
    x_mat = evecs * inv_sqrt[None, :]
    y_mat = evecs * sqrt_s[None, :]
    return jnp.asarray(x_mat, dtype=jnp.float64), jnp.asarray(y_mat, dtype=jnp.float64)


def _read_td_restart_matrix(path: Path, m: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Read `td_in.restart` / `td_a_in.restart` (`M*M` complex lines + optional `F1a, F1b`)."""
    raw = path.read_text(encoding="utf-8").replace("D", "E").replace("d", "e")
    vals = np.fromstring(raw, sep=" ", dtype=np.float64)
    n_c = 2 * m * m
    if vals.size < n_c:
        raise ValueError(f"TD restart {path}: expected >= {n_c} floats, got {vals.size}")
    re_im = vals[:n_c].reshape((m, m, 2))
    rho_0 = re_im[:, :, 0] + 1j * re_im[:, :, 1]
    if vals.size >= n_c + 2 * m * m:
        f1a = vals[n_c : n_c + m * m].reshape((m, m))
        f1b = vals[n_c + m * m : n_c + 2 * m * m].reshape((m, m))
        return rho_0, f1a, f1b
    return rho_0, None, None


def _purify_mcweeny_on(rho_on: jax.Array, open_shell: bool) -> jax.Array:
    """20 fixed iterations of McWeeny purification in ON basis (`Idempotency_purify.f90:5-53`)."""
    a_coef = 3.0 if open_shell else 1.5
    b_coef = 2.0 if open_shell else 0.5
    cur = rho_on
    for _ in range(20):
        cur2 = jnp.matmul(cur, cur)
        cur3 = jnp.matmul(cur2, cur)
        cur = a_coef * cur2 - b_coef * cur3
    return cur


def _pack_real_density_jnp(rho_real: jax.Array, iu: jax.Array, ju: jax.Array) -> jax.Array:
    m = rho_real.shape[0]
    doubled = rho_real * 2.0
    doubled = doubled.at[jnp.diag_indices(m)].set(jnp.diag(rho_real))
    return doubled[ju, iu]


def _unpack_op_jnp(vec: jax.Array, iu: jax.Array, ju: jax.Array, m: int) -> jax.Array:
    mat = jnp.zeros((m, m), dtype=jnp.float64)
    mat = mat.at[ju, iu].set(vec)
    mat = mat.at[iu, ju].set(vec)
    return mat


def _magnus_bch_real_split(
    f_on: jax.Array,
    rho_old: jax.Array,
    n_order: int,
    dt: jax.Array,
    fusable_mm: bool = False,
) -> jax.Array:
    """Exact real-split Hermitian BCH `C_k = +i*(dt/k)*[F, C_{k-1}]` (`propagators.f90:217-278`)."""
    m = f_on.shape[0]
    f_dt = f_on * dt
    rho_re = jnp.real(rho_old)
    rho_im = jnp.imag(rho_old)
    c_prev = jnp.concatenate([rho_re, rho_im], axis=1)

    for k in range(1, n_order + 1):
        prod = jnp.sum(f_dt[:, :, None] * c_prev[None, :, :], axis=1) if fusable_mm else jnp.matmul(f_dt, c_prev)
        a_buf = (1.0 / float(k)) * prod
        a_r = a_buf[:, :m]
        a_i = a_buf[:, m:]
        r_val = -(a_i + a_i.T)
        i_val = a_r - a_r.T
        c_prev = jnp.concatenate([r_val, i_val], axis=1)
        rho_re = rho_re + r_val
        rho_im = rho_im + i_val

    return rho_re + 1j * rho_im


def _build_dense_coulomb_matrix_if_small(coulomb: CoulombFitData) -> jax.Array | None:
    """Materialize contiguous `(MM, Md)` 3c tensor when `<= 32 MiB` to avoid per-step gather/scatter."""
    mm = (coulomb.m * (coulomb.m + 1)) // 2
    if mm * coulomb.md * 8 > 32 * 1024 * 1024:
        return None
    c_full = np.zeros((mm, coulomb.md), dtype=np.float64)
    if coulomb.kkind_d.shape[0] > 0:
        c_full[np.asarray(coulomb.kkind_d)] += np.asarray(coulomb.cool_d, dtype=np.float64)
    if coulomb.kkind_s.shape[0] > 0:
        c_full[np.asarray(coulomb.kkind_s)] += np.asarray(coulomb.cool_s, dtype=np.float64)
    return jnp.asarray(c_full, dtype=jnp.float64)


# ---------------------------------------------------------------------------
# Fused GPU `jax.lax.scan` Propagator Kernels (Closed & Open Shell)
# ---------------------------------------------------------------------------

def run_tddft(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    workdir: Path,
    scf_result: SCFResult | None = None,
    movie_writer: MovieWriter | None = None,
    timer: HierarchicalTimer | None = None,
) -> TDDFTResult:
    """Execute Real-Time TD-DFT (`timedep > 0`) with fused L2-resident GPU `jax.lax.scan` chunks."""
    tmr = timer if timer is not None else HierarchicalTimer(level=cfg.timers)

    m = ao_basis.num_functions
    nco, nco_b = get_electron_counts(geom.iz, cfg.charge, cfg.nunp, cfg.open_shell)
    n_elec = (2 * nco) if not cfg.open_shell else (nco + nco_b)

    enuc, ens = compute_nuclear_repulsion(
        geom.iz,
        geom.rqm,
        geom.rmm if cfg.nsol > 0 else None,
        geom.pc_mm if cfg.nsol > 0 else None,
    )

    if scf_result is not None and scf_result.s_mat is not None and scf_result.coulomb is not None:
        s_mat = scf_result.s_mat
        _, h_gas_packed, h_tot_packed = compute_one_electron_integrals(
            ao_basis, geom.iz, geom.rqm,
            rmm=geom.rmm if cfg.nsol > 0 else None,
            pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
            rmax=cfg.rmax, normalize=cfg.norm,
        )
        coulomb = scf_result.coulomb
    else:
        tmr.start("TD - 1-e Fock")
        s_mat, h_gas_packed, h_tot_packed = compute_one_electron_integrals(
            ao_basis, geom.iz, geom.rqm,
            rmm=geom.rmm if cfg.nsol > 0 else None,
            pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
            rmax=cfg.rmax, normalize=cfg.norm,
        )
        tmr.pause("TD - 1-e Fock")
        coulomb = build_coulomb_fit_data(
            ao_basis, aux_basis, geom.rqm, rmax=cfg.rmax, rmaxs=cfg.rmaxs, normalize=cfg.norm, timer=tmr
        )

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

    x_mat_j, y_mat_j = _build_td_canonical_on(s_mat)
    dip_dense_np, dip_packed_np = compute_dipole_integrals(ao_basis, geom.rqm, normalize=cfg.norm)
    dip_dense_j = jnp.asarray(dip_dense_np, dtype=jnp.float64)
    dip_packed_j = jnp.asarray(dip_packed_np, dtype=jnp.float64)
    u_nuc_j = jnp.asarray(np.sum(geom.iz[:, None].astype(np.float64) * geom.rqm, axis=0), dtype=jnp.float64)
    qc = float(np.sum(geom.iz)) + (float(np.sum(geom.pc_mm)) if cfg.nsol > 0 else 0.0)
    dip_factor = qc / float(n_elec)

    field_spec = load_td_fields(cfg, workdir)
    bias_spec = build_fock_bias(cfg, ao_basis, s_mat, workdir)

    iu_np, ju_np = np.triu_indices(m)
    iu_j = jnp.asarray(iu_np, dtype=jnp.int32)
    ju_j = jnp.asarray(ju_np, dtype=jnp.int32)
    h_tot_j = jnp.asarray(h_tot_packed, dtype=jnp.float64)
    c_full_j = _build_dense_coulomb_matrix_if_small(coulomb)

    tdrestart = bool(getattr(cfg, "tdrestart", False))
    td_rho_purify = int(getattr(cfg, "td_rho_purify", 0))
    propagator = int(getattr(cfg, "propagator", 1))
    ntdstep_in = int(getattr(cfg, "ntdstep", 0))
    tdstep = float(getattr(cfg, "tdstep", 0.002))
    nbch = int(getattr(cfg, "nbch", 10))
    td_eu_step = int(getattr(cfg, "td_eu_step", 0))
    a0_solv = float(getattr(cfg, "a0", 1000.0))
    eps_solv = float(getattr(cfg, "epsilon", 1.0))
    fx_hdr = float(getattr(cfg, "fx", 0.0))
    fy_hdr = float(getattr(cfg, "fy", 0.0))
    fz_hdr = float(getattr(cfg, "fz", 0.0))
    need_exc_td = cfg.energy_all_iterations

    fock_restart = False
    f1a_init_a = jnp.zeros((m, m), dtype=jnp.float64)
    f1b_init_a = jnp.zeros((m, m), dtype=jnp.float64)
    f1a_init_b = jnp.zeros((m, m), dtype=jnp.float64)
    f1b_init_b = jnp.zeros((m, m), dtype=jnp.float64)

    if tdrestart:
        if not cfg.open_shell:
            rho0_a_np, f1a_np, f1b_np = _read_td_restart_matrix(workdir / "td_in.restart", m)
            rho0_a_j = jnp.asarray(rho0_a_np, dtype=jnp.complex128)
            rho0_b_j = jnp.zeros((m, m), dtype=jnp.complex128)
            rho_a_real0 = jnp.real(rho0_a_j)
            rho_b_real0 = jnp.zeros((m, m), dtype=jnp.float64)
            p_packed0 = _pack_real_density_jnp(rho_a_real0, iu_j, ju_j)
            if propagator == 2 and f1a_np is not None and f1b_np is not None:
                fock_restart = True
                f1a_init_a = jnp.asarray(f1a_np, dtype=jnp.float64)
                f1b_init_a = jnp.asarray(f1b_np, dtype=jnp.float64)
        else:
            rho0_a_np, f1a_a_np, f1b_a_np = _read_td_restart_matrix(workdir / "td_a_in.restart", m)
            rho0_b_np, f1a_b_np, f1b_b_np = _read_td_restart_matrix(workdir / "td_b_in.restart", m)
            rho0_a_j = jnp.asarray(rho0_a_np, dtype=jnp.complex128)
            rho0_b_j = jnp.asarray(rho0_b_np, dtype=jnp.complex128)
            rho_a_real0 = jnp.real(rho0_a_j)
            rho_b_real0 = jnp.real(rho0_b_j)
            p_packed0 = _pack_real_density_jnp(rho_a_real0 + rho_b_real0, iu_j, ju_j)
            if propagator == 2 and f1a_a_np is not None and f1b_a_np is not None and f1a_b_np is not None and f1b_b_np is not None:
                fock_restart = True
                f1a_init_a = jnp.asarray(f1a_a_np, dtype=jnp.float64)
                f1b_init_a = jnp.asarray(f1b_a_np, dtype=jnp.float64)
                f1a_init_b = jnp.asarray(f1a_b_np, dtype=jnp.float64)
                f1b_init_b = jnp.asarray(f1b_b_np, dtype=jnp.float64)
    else:
        assert scf_result is not None
        rho0_a_j = jnp.asarray(scf_result.rho_a, dtype=jnp.complex128)
        rho_a_real0 = jnp.asarray(scf_result.rho_a, dtype=jnp.float64)
        if cfg.open_shell:
            assert scf_result.rho_b is not None
            rho0_b_j = jnp.asarray(scf_result.rho_b, dtype=jnp.complex128)
            rho_b_real0 = jnp.asarray(scf_result.rho_b, dtype=jnp.float64)
            p_packed0 = _pack_real_density_jnp(rho_a_real0 + rho_b_real0, iu_j, ju_j)
        else:
            rho0_b_j = jnp.zeros((m, m), dtype=jnp.complex128)
            rho_b_real0 = jnp.zeros((m, m), dtype=jnp.float64)
            p_packed0 = _pack_real_density_jnp(rho_a_real0, iu_j, ju_j)

    y_c = y_mat_j.astype(jnp.complex128)
    x_c = x_mat_j.astype(jnp.complex128)
    rho_on_a = jnp.matmul(y_c.T, jnp.matmul(rho0_a_j, y_c))
    rho_on_b = jnp.matmul(y_c.T, jnp.matmul(rho0_b_j, y_c)) if cfg.open_shell else rho0_b_j

    if td_rho_purify > 0:
        rho_on_a = _purify_mcweeny_on(rho_on_a, cfg.open_shell)
        if cfg.open_shell:
            rho_on_b = _purify_mcweeny_on(rho_on_b, True)

    ntdstep_actual = ntdstep_in if (propagator == 1 or fock_restart) else (ntdstep_in + 180)
    nbch_pred = min(nbch, max(4, nbch // 2))
    solv_shift = -0.5 * (1.0 - 1.0 / eps_solv) * (float(cfg.charge * cfg.charge) / a0_solv)
    fusable_small = m <= 32

    def _mm(a: jax.Array, b: jax.Array) -> jax.Array:
        if fusable_small:
            return jnp.sum(a[:, :, None] * b[None, :, :], axis=1)
        return jnp.matmul(a, b)

    def _dipole_debye_jnp(p_pack: jax.Array) -> jax.Array:
        u_el = jnp.sum(dip_packed_j * p_pack[None, :], axis=1) if fusable_small else jnp.dot(dip_packed_j, p_pack)
        return (u_nuc_j - dip_factor * u_el) * DEBYE_LIO

    def _solve_j_fast(p_pack: jax.Array) -> tuple[jax.Array, jax.Array]:
        if c_full_j is not None:
            if fusable_small:
                rc = jnp.sum(p_pack[:, None] * c_full_j, axis=0)
                af = jnp.sum(coulomb.g_inv * rc[None, :], axis=1)
                g_af = jnp.sum(coulomb.g_mat * af[None, :], axis=1)
                e2_v = jnp.sum(af * rc) - 0.5 * jnp.sum(af * g_af)
                return e2_v, h_tot_j + jnp.sum(c_full_j * af[None, :], axis=1)
            rc = jnp.dot(p_pack, c_full_j)
            af = jnp.dot(coulomb.g_inv, rc)
            e2_v = jnp.dot(af, rc) - 0.5 * jnp.dot(af, jnp.dot(coulomb.g_mat, af))
            return e2_v, h_tot_j + jnp.dot(c_full_j, af)
        return solve_coulomb_ri_j(coulomb, p_pack, h_tot_j, energy_only=False)

    def _build_fock_on_jnp(
        p_pack: jax.Array,
        ra_real: jax.Array,
        rb_real: jax.Array,
        t_au: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        e2, f_hj_pack = _solve_j_fast(p_pack)
        if xc_cache.mode == "eager_single":
            assert xc_cache.eager_phi4 is not None and xc_cache.eager_hess1 is not None and xc_cache.eager_hess2 is not None and xc_cache.eager_weights is not None
            if not cfg.open_shell:
                exc_v, v_raw = _eval_block_closed(
                    True, need_exc_td, False, ra_real.astype(xc_cache.dtype),
                    xc_cache.eager_phi4, xc_cache.eager_hess1, xc_cache.eager_hess2, xc_cache.eager_weights,
                )
                v_xc_a = 0.5 * (v_raw + v_raw.T)
                v_xc_b = jnp.zeros_like(ra_real)
            else:
                exc_v, vab_raw = _eval_block_open(
                    True, need_exc_td, False, ra_real.astype(xc_cache.dtype), rb_real.astype(xc_cache.dtype),
                    xc_cache.eager_phi4, xc_cache.eager_hess1, xc_cache.eager_hess2, xc_cache.eager_weights,
                )
                va_r, vb_r = vab_raw[:, :m], vab_raw[:, m:]
                v_xc_a = 0.5 * (va_r + va_r.T)
                v_xc_b = 0.5 * (vb_r + vb_r.T)
        else:
            if not cfg.open_shell:
                exc_v, v_xc_a = evaluate_xc_closed(xc_cache, ra_real, need_fock=True, need_energy=need_exc_td)
                v_xc_b = jnp.zeros_like(ra_real)
            else:
                exc_v, v_xc_a, v_xc_b = evaluate_xc_open(xc_cache, ra_real, rb_real, need_fock=True, need_energy=need_exc_td)
                assert v_xc_a is not None and v_xc_b is not None
        assert v_xc_a is not None
        exc_out = exc_v if need_exc_td else jnp.asarray(0.0, dtype=jnp.float64)

        e_vec = _eval_electric_field_jnp(field_spec, t_au)
        has_e = jnp.max(jnp.abs(e_vec)) >= 1.0e-16
        dip_cur = _dipole_debye_jnp(p_pack)
        e_field = jnp.where(has_e, -jnp.sum(e_vec * dip_cur) / DEBYE_LIO + solv_shift, 0.0)
        e1 = e_field + jnp.sum(p_pack * h_tot_j)

        v_fld = jnp.where(has_e, jnp.sum(e_vec[:, None, None] * dip_dense_j, axis=0), 0.0)
        bias_sc = _eval_fock_bias_scale_jnp(
            bias_spec.active, bias_spec.is_shaped, bias_spec.timegrow, bias_spec.timefall, bias_spec.timeamp0, t_au
        )
        f_base = _unpack_op_jnp(f_hj_pack, iu_j, ju_j, m) + v_fld + bias_sc * bias_spec.v_bias_ao

        f_ao_a = f_base + v_xc_a
        f_on_a = _mm(x_mat_j.T, _mm(f_ao_a, x_mat_j))
        if cfg.open_shell:
            f_ao_b = f_base + v_xc_b
            f_on_b = _mm(x_mat_j.T, _mm(f_ao_b, x_mat_j))
        else:
            f_on_b = jnp.zeros_like(f_on_a)
        return e1, e2, exc_out, f_on_a, f_on_b

    @jax.jit
    def _scan_td_chunk(carry, isteps: jax.Array):
        def step_body(state, istep: jax.Array):
            (
                rho_a_on, rho_b_on,
                rho_old_a, rho_old_b,
                p_pack, ra_real, rb_real,
                f1a_a, f1b_a, f1a_b, f1b_b,
                last_e2, last_exc,
            ) = state

            is_lpfrg = (propagator == 1) | ((~jnp.asarray(fock_restart)) & (istep < 200))
            t_lpfrg = (istep - 1).astype(jnp.float64) * (tdstep if propagator == 1 else (0.1 * tdstep))
            t_mag = (
                (istep - 1).astype(jnp.float64) * tdstep
                if fock_restart
                else (istep - 180).astype(jnp.float64) * tdstep
            )
            t_au = jnp.where(is_lpfrg, t_lpfrg, t_mag)
            t_fs = t_au * FS_PER_AU

            def _do_verlet(_):
                dt_l = jnp.asarray(tdstep if propagator == 1 else (0.1 * tdstep), dtype=jnp.float64)
                e1_l, e2_l, exc_l, fon_a, fon_b = _build_fock_on_jnp(p_pack, ra_real, rb_real, t_au)

                def _verlet_spin(fon, r_cur, r_prev):
                    fon_c = fon.astype(jnp.complex128)
                    comm = _mm(fon_c, r_cur) - _mm(r_cur, fon_c)
                    r_prev_eff = jnp.where(istep == 1, r_cur + 2j * dt_l * comm, r_prev)
                    is_euler = (td_eu_step != 0) & ((istep % max(1, td_eu_step)) == 0)
                    r_next = jnp.where(is_euler, r_cur - 1j * dt_l * comm, r_prev_eff - 2j * dt_l * comm)
                    return r_next, r_cur

                new_ra_on, next_old_a = _verlet_spin(fon_a, rho_a_on, rho_old_a)
                if cfg.open_shell:
                    new_rb_on, next_old_b = _verlet_spin(fon_b, rho_b_on, rho_old_b)
                else:
                    new_rb_on, next_old_b = rho_b_on, rho_old_b

                next_f1a_a = jnp.where((propagator == 2) & (istep == 185), fon_a, f1a_a)
                next_f1b_a = jnp.where((propagator == 2) & (istep == 195), fon_a, f1b_a)
                next_f1a_b = jnp.where((propagator == 2) & (istep == 185), fon_b, f1a_b)
                next_f1b_b = jnp.where((propagator == 2) & (istep == 195), fon_b, f1b_b)
                return (
                    e1_l, e2_l, exc_l,
                    new_ra_on, new_rb_on, next_old_a, next_old_b,
                    next_f1a_a, next_f1b_a, next_f1a_b, next_f1b_b,
                )

            def _do_magnus(_):
                dt_m = jnp.asarray(tdstep, dtype=jnp.float64)
                e_vec = _eval_electric_field_jnp(field_spec, t_au)
                has_e = jnp.max(jnp.abs(e_vec)) >= 1.0e-16
                dip_cur = _dipole_debye_jnp(p_pack)
                e_field = jnp.where(has_e, -jnp.sum(e_vec * dip_cur) / DEBYE_LIO + solv_shift, 0.0)
                e1_m = e_field + jnp.sum(p_pack * h_tot_j)

                f3_a = 1.75 * f1b_a - 0.75 * f1a_a
                rho4_a = _magnus_bch_real_split(f3_a, rho_a_on, nbch_pred, 0.5 * dt_m, fusable_mm=fusable_small)
                pa_pred = _mm(x_mat_j, _mm(jnp.real(rho4_a), x_mat_j.T))
                if cfg.open_shell:
                    f3_b = 1.75 * f1b_b - 0.75 * f1a_b
                    rho4_b = _magnus_bch_real_split(f3_b, rho_b_on, nbch_pred, 0.5 * dt_m, fusable_mm=fusable_small)
                    pb_pred = _mm(x_mat_j, _mm(jnp.real(rho4_b), x_mat_j.T))
                    p_pred_pack = _pack_real_density_jnp(pa_pred + pb_pred, iu_j, ju_j)
                else:
                    pb_pred = rb_real
                    p_pred_pack = _pack_real_density_jnp(pa_pred, iu_j, ju_j)

                _, _, _, fmid_a, fmid_b = _build_fock_on_jnp(p_pred_pack, pa_pred, pb_pred, t_au)
                new_ra_on = _magnus_bch_real_split(fmid_a, rho_a_on, nbch, dt_m, fusable_mm=fusable_small)
                new_rb_on = _magnus_bch_real_split(fmid_b, rho_b_on, nbch, dt_m, fusable_mm=fusable_small) if cfg.open_shell else rho_b_on
                return (
                    e1_m, last_e2, last_exc,
                    new_ra_on, new_rb_on, rho_old_a, rho_old_b,
                    f1b_a, fmid_a, f1b_b, fmid_b,
                )

            (
                e1_s, e2_s, exc_s,
                next_ra_on, next_rb_on, next_old_a, next_old_b,
                nf1a_a, nf1b_a, nf1a_b, nf1b_b,
            ) = jax.lax.cond(is_lpfrg, _do_verlet, _do_magnus, operand=None)

            next_ra_real = _mm(x_mat_j, _mm(jnp.real(next_ra_on), x_mat_j.T))
            if cfg.open_shell:
                next_rb_real = _mm(x_mat_j, _mm(jnp.real(next_rb_on), x_mat_j.T))
                next_p_pack = _pack_real_density_jnp(next_ra_real + next_rb_real, iu_j, ju_j)
            else:
                next_rb_real = rb_real
                next_p_pack = _pack_real_density_jnp(next_ra_real, iu_j, ju_j)

            dip_after = _dipole_debye_jnp(next_p_pack)
            write_dip = jnp.where((propagator > 1) & is_lpfrg, ((istep - 1) % 10) == 0, True)
            e_tot_s = e1_s + e2_s + enuc + ens + exc_s

            new_state = (
                next_ra_on, next_rb_on,
                next_old_a, next_old_b,
                next_p_pack, next_ra_real, next_rb_real,
                nf1a_a, nf1b_a, nf1a_b, nf1b_b,
                e2_s, exc_s,
            )
            out_row = (istep, t_fs, e_tot_s, e1_s, e2_s, exc_s, dip_after, write_dip)
            return new_state, out_row

        return jax.lax.scan(step_body, carry, isteps)

    state = (
        rho_on_a, rho_on_b,
        rho_on_a, rho_on_b,
        p_packed0, rho_a_real0, rho_b_real0,
        f1a_init_a, f1b_init_a, f1a_init_b, f1b_init_b,
        jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64),
    )

    movie_active = movie_writer is not None and movie_writer.movie_nfreq > 0
    chunk_len = 1 if movie_active else TD_SCAN_CHUNK

    dip_td_path = workdir / "dipole_moment_td"
    dip_buf = io.StringIO()
    dip_buf.write(f"# {tdstep:12.5E} {fx_hdr:12.5E} {fy_hdr:12.5E} {fz_hdr:12.5E}\n")

    e1_last = 0.0
    e2_last = 0.0
    exc_last = 0.0
    etot_last = 0.0

    step0 = 1
    while step0 <= ntdstep_actual:
        cur_n = min(chunk_len, ntdstep_actual - step0 + 1)
        isteps_arr = jnp.arange(step0, step0 + cur_n, dtype=jnp.int32)
        state, outs = _scan_td_chunk(state, isteps_arr)

        ist_np = np.asarray(outs[0])
        tfs_np = np.asarray(outs[1])
        etot_np = np.asarray(outs[2])
        e1_np = np.asarray(outs[3])
        e2_np = np.asarray(outs[4])
        exc_np = np.asarray(outs[5])
        dip_np = np.asarray(outs[6])
        wdip_np = np.asarray(outs[7], dtype=bool)

        if np.any(wdip_np):
            dip_table = np.column_stack([tfs_np[wdip_np], dip_np[wdip_np]])
            np.savetxt(dip_buf, dip_table, fmt=" %15.8E  %15.8E  %15.8E  %15.8E")

        if cfg.verbose > 2:
            stdout_chunk = [
                f"  TD Step: {int(ist_np[i]):6d} - Time: {float(tfs_np[i]):12.6f} fs - Energy : {float(etot_np[i]):12.6f} A.U."
                for i in range(cur_n)
            ]
            if stdout_chunk:
                print("\n".join(stdout_chunk))

        if movie_active and movie_writer is not None:
            for idx in range(cur_n):
                ist_v = int(ist_np[idx])
                is_lp = (propagator == 1) or ((not fock_restart) and (ist_v < 200))
                if propagator > 1 and is_lp:
                    if (ist_v % 10) == 0:
                        rho_c_tot = _ao_complex_tot(state[0], state[1], x_c, cfg.open_shell)
                        movie_writer.maybe_write(ist_v // 10, geom.iz, geom.rqm, rho_c_tot)
                else:
                    rho_c_tot = _ao_complex_tot(state[0], state[1], x_c, cfg.open_shell)
                    movie_writer.maybe_write(ist_v, geom.iz, geom.rqm, rho_c_tot)

        e1_last = float(e1_np[cur_n - 1])
        e2_last = float(e2_np[cur_n - 1])
        exc_last = float(exc_np[cur_n - 1])
        etot_last = float(etot_np[cur_n - 1])
        step0 += cur_n

    if ntdstep_actual > 0:
        dip_td_path.write_text(dip_buf.getvalue(), encoding="utf-8")

    td_do_pop = int(getattr(cfg, "td_do_pop", 0))
    if td_do_pop > 0 and ntdstep_actual > 0:
        ra_end = np.asarray(state[5])
        rb_end = np.asarray(state[6]) if cfg.open_shell else None
        q_mull, s_mull = compute_mulliken_charges(ao_basis, geom.iz, s_mat, ra_end, rb_end)
        write_mulliken_files(workdir, geom.iz, q_mull, s_mull)

    p_end_np = np.asarray(state[4])
    e1_gas_end = float(np.dot(p_end_np, h_gas_packed))
    e1_tot_end = float(np.dot(p_end_np, h_tot_packed))
    e_qmmm_elec = e1_tot_end - e1_gas_end
    e1_printed = e1_last - e_qmmm_elec

    sync_jax(state[0])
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


def _ao_complex_tot(rho_a_on: jax.Array, rho_b_on: jax.Array, x_c: jax.Array, open_shell: bool) -> np.ndarray:
    ra_ao = jnp.matmul(x_c, jnp.matmul(rho_a_on, x_c.T))
    if open_shell:
        rb_ao = jnp.matmul(x_c, jnp.matmul(rho_b_on, x_c.T))
        return np.asarray(ra_ao + rb_ao)
    return np.asarray(ra_ao)
