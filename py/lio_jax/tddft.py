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
from functools import partial
import io
import math
from pathlib import Path
import re
from typing import Any, Callable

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


def _magnus_bch_real_split_batched(
    f_on_ab: jax.Array,
    rho_old_ab: jax.Array,
    n_order: int,
    dt: jax.Array,
) -> jax.Array:
    """Batched `(2, M, M)` real-split Hermitian BCH using unrolled `jnp.matmul`."""
    m = f_on_ab.shape[-1]
    f_dt = f_on_ab * dt
    rho_re = jnp.real(rho_old_ab)
    rho_im = jnp.imag(rho_old_ab)
    c_prev = jnp.concatenate([rho_re, rho_im], axis=2)

    for k in range(1, n_order + 1):
        prod = jnp.matmul(f_dt, c_prev)
        a_buf = (1.0 / float(k)) * prod
        a_r = a_buf[:, :, :m]
        a_i = a_buf[:, :, m:]
        r_val = -(a_i + jnp.swapaxes(a_i, -1, -2))
        i_val = a_r - jnp.swapaxes(a_r, -1, -2)
        c_prev = jnp.concatenate([r_val, i_val], axis=2)
        rho_re = rho_re + r_val
        rho_im = rho_im + i_val

    return rho_re + 1j * rho_im


def _magnus_expm_cossin(
    f_on: jax.Array,
    rho_old: jax.Array,
    dt: jax.Array,
    deg: int,
    n_sq: int,
    fusable_mm: bool = False,
) -> jax.Array:
    """Paterson-Stockmeyer `exp(+i dt F) rho exp(-i dt F)` via real `cos`/`sin` Taylor + scaling & squaring."""
    m = f_on.shape[-1]
    eye = jnp.eye(m, dtype=jnp.float64)
    if f_on.ndim == 3:
        eye = eye[None, :, :]

    def _mm(a: jax.Array, b: jax.Array) -> jax.Array:
        if fusable_mm:
            if a.ndim == 2:
                return jnp.sum(a[:, :, None] * b[None, :, :], axis=1)
            return jnp.sum(a[:, :, :, None] * b[:, None, :, :], axis=2)
        return jnp.matmul(a, b)

    scale_dt = dt * (0.5 ** n_sq) if n_sq > 0 else dt
    x = f_on * scale_dt
    x2 = _mm(x, x)
    x4 = _mm(x2, x2)
    if deg <= 6:
        c_m = eye - 0.5 * x2 + (1.0 / 24.0) * x4 - (1.0 / 720.0) * _mm(x4, x2)
        s_m = _mm(x, eye - (1.0 / 6.0) * x2 + (1.0 / 120.0) * x4)
    elif deg <= 8:
        c_m = eye - 0.5 * x2 + _mm(x4, (1.0 / 24.0) * eye - (1.0 / 720.0) * x2 + (1.0 / 40320.0) * x4)
        s_m = _mm(x, eye - (1.0 / 6.0) * x2 + _mm(x4, (1.0 / 120.0) * eye - (1.0 / 5040.0) * x2 + (1.0 / 362880.0) * x4))
    else:
        c_m = eye - 0.5 * x2 + _mm(
            x4, (1.0 / 24.0) * eye - (1.0 / 720.0) * x2 + _mm(x4, (1.0 / 40320.0) * eye - (1.0 / 3628800.0) * x2)
        )
        s_m = _mm(
            x,
            eye - (1.0 / 6.0) * x2 + _mm(
                x4, (1.0 / 120.0) * eye - (1.0 / 5040.0) * x2 + _mm(x4, (1.0 / 362880.0) * eye - (1.0 / 39916800.0) * x2)
            ),
        )

    for _ in range(n_sq):
        c_next = 2.0 * _mm(c_m, c_m) - eye
        s_next = 2.0 * _mm(s_m, c_m)
        c_m, s_m = c_next, s_next

    u = c_m + 1j * s_m
    u_h = jnp.swapaxes(jnp.conj(u), -1, -2)
    return _mm(_mm(u, rho_old), u_h)


def _mm_td(a: jax.Array, b: jax.Array, fusable_small: bool) -> jax.Array:
    if fusable_small:
        return jnp.sum(a[:, :, None] * b[None, :, :], axis=1)
    return jnp.matmul(a, b)


def _mm_td_batched(a: jax.Array, b: jax.Array, fusable_small: bool) -> jax.Array:
    """Batched 3D matrix multiply supporting `(2, M, M)` against `(M, M)` or `(2, M, M)`."""
    if fusable_small:
        if a.ndim == 2 and b.ndim == 3:
            return jnp.sum(a[None, :, :, None] * b[:, None, :, :], axis=2)
        if a.ndim == 3 and b.ndim == 2:
            return jnp.sum(a[:, :, :, None] * b[None, None, :, :], axis=2)
        return jnp.sum(a[:, :, :, None] * b[:, None, :, :], axis=2)
    return jnp.matmul(a, b)


def _dipole_debye_td(
    p_pack: jax.Array,
    dip_packed: jax.Array,
    u_nuc: jax.Array,
    dip_factor: float,
    fusable_small: bool,
) -> jax.Array:
    u_el = jnp.sum(dip_packed * p_pack[None, :], axis=1) if fusable_small else jnp.dot(dip_packed, p_pack)
    return (u_nuc - dip_factor * u_el) * DEBYE_LIO


def _solve_j_fast_td(
    p_pack: jax.Array,
    c_full: jax.Array | None,
    coulomb: CoulombFitData,
    h_tot: jax.Array,
    fusable_small: bool,
    need_energy: bool = True,
) -> tuple[jax.Array, jax.Array]:
    if c_full is not None:
        if fusable_small:
            rc = jnp.sum(p_pack[:, None] * c_full, axis=0)
            af = jnp.sum(coulomb.g_inv * rc[None, :], axis=1)
            if need_energy:
                g_af = jnp.sum(coulomb.g_mat * af[None, :], axis=1)
                e2_v = jnp.sum(af * rc) - 0.5 * jnp.sum(af * g_af)
            else:
                e2_v = jnp.asarray(0.0, dtype=jnp.float64)
            return e2_v, h_tot + jnp.sum(c_full * af[None, :], axis=1)
        rc = jnp.dot(p_pack, c_full)
        af = jnp.dot(coulomb.g_inv, rc)
        e2_v = (
            (jnp.dot(af, rc) - 0.5 * jnp.dot(af, jnp.dot(coulomb.g_mat, af)))
            if need_energy
            else jnp.asarray(0.0, dtype=jnp.float64)
        )
        return e2_v, h_tot + jnp.dot(c_full, af)
    return solve_coulomb_ri_j(coulomb, p_pack, h_tot, energy_only=False)


def _build_fock_on_td(
    p_pack: jax.Array,
    ra_real: jax.Array,
    rb_real: jax.Array,
    t_au: jax.Array,
    *,
    open_shell: bool,
    need_exc_td: bool,
    need_energies: bool,
    has_fields: bool,
    fusable_small: bool,
    m: int,
    x_mat: jax.Array,
    dip_dense: jax.Array,
    dip_packed: jax.Array,
    u_nuc: jax.Array,
    dip_factor: float,
    solv_shift: float,
    h_tot: jax.Array,
    c_full: jax.Array | None,
    coulomb: CoulombFitData,
    iu: jax.Array,
    ju: jax.Array,
    field_spec: TDFieldSpec,
    bias_active: bool,
    bias_shaped: bool,
    bias_tg: float,
    bias_tf: float,
    bias_amp0: float,
    bias_v_ao: jax.Array,
    xc_fn: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    e2, f_hj_pack = _solve_j_fast_td(p_pack, c_full, coulomb, h_tot, fusable_small, need_energy=need_energies)
    exc_v, v_xc_a, v_xc_b = xc_fn(ra_real, rb_real)
    exc_out = exc_v if (need_exc_td and need_energies) else jnp.asarray(0.0, dtype=jnp.float64)

    f_base = _unpack_op_jnp(f_hj_pack, iu, ju, m)
    if has_fields:
        e_vec = _eval_electric_field_jnp(field_spec, t_au)
        has_e = jnp.max(jnp.abs(e_vec)) >= 1.0e-16
        f_base = f_base + jnp.where(has_e, jnp.sum(e_vec[:, None, None] * dip_dense, axis=0), 0.0)
        if need_energies:
            dip_cur = _dipole_debye_td(p_pack, dip_packed, u_nuc, dip_factor, fusable_small)
            e_field = jnp.where(has_e, -jnp.sum(e_vec * dip_cur) / DEBYE_LIO + solv_shift, 0.0)
            e1 = e_field + jnp.sum(p_pack * h_tot)
        else:
            e1 = jnp.asarray(0.0, dtype=jnp.float64)
    else:
        e1 = jnp.sum(p_pack * h_tot) if need_energies else jnp.asarray(0.0, dtype=jnp.float64)

    if bias_active:
        bias_sc = _eval_fock_bias_scale_jnp(bias_active, bias_shaped, bias_tg, bias_tf, bias_amp0, t_au)
        f_base = f_base + bias_sc * bias_v_ao

    if open_shell:
        f_ao_ab = jnp.stack([f_base + v_xc_a, f_base + v_xc_b], axis=0)
        f_on_ab = _mm_td_batched(x_mat.T, _mm_td_batched(f_ao_ab, x_mat, fusable_small), fusable_small)
        return e1, e2, exc_out, f_on_ab[0], f_on_ab[1]

    f_ao_a = f_base + v_xc_a
    f_on_a = _mm_td(x_mat.T, _mm_td(f_ao_a, x_mat, fusable_small), fusable_small)
    return e1, e2, exc_out, f_on_a, jnp.zeros_like(f_on_a)


def _verlet_step_core(
    state: tuple[Any, ...],
    step_and_mask: tuple[jax.Array, jax.Array],
    *,
    open_shell: bool,
    need_exc_td: bool,
    has_fields: bool,
    use_euler: bool,
    fusable_small: bool,
    is_magnus_warmup: bool,
    td_eu_step: int,
    m: int,
    x_mat: jax.Array,
    dip_dense: jax.Array,
    dip_packed: jax.Array,
    u_nuc: jax.Array,
    dip_factor: float,
    solv_shift: float,
    enuc_ens: float,
    dt_verlet: float,
    h_tot: jax.Array,
    c_full: jax.Array | None,
    coulomb: CoulombFitData,
    iu: jax.Array,
    ju: jax.Array,
    field_spec: TDFieldSpec,
    bias_active: bool,
    bias_shaped: bool,
    bias_tg: float,
    bias_tf: float,
    bias_amp0: float,
    bias_v_ao: jax.Array,
    xc_fn: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    istep, valid = step_and_mask
    (
        rho_a_on, rho_b_on,
        rho_old_a, rho_old_b,
        p_pack, ra_real, rb_real,
        f1a_a, f1b_a, f1a_b, f1b_b,
        _, _,
    ) = state

    t_au = (istep - 1).astype(jnp.float64) * dt_verlet
    t_fs = t_au * FS_PER_AU
    dt_l = jnp.asarray(dt_verlet, dtype=jnp.float64)

    e1_l, e2_l, exc_l, fon_a, fon_b = _build_fock_on_td(
        p_pack, ra_real, rb_real, t_au,
        open_shell=open_shell, need_exc_td=need_exc_td, need_energies=True, has_fields=has_fields,
        fusable_small=fusable_small, m=m,
        x_mat=x_mat, dip_dense=dip_dense, dip_packed=dip_packed, u_nuc=u_nuc,
        dip_factor=dip_factor, solv_shift=solv_shift, h_tot=h_tot, c_full=c_full,
        coulomb=coulomb, iu=iu, ju=ju, field_spec=field_spec,
        bias_active=bias_active, bias_shaped=bias_shaped, bias_tg=bias_tg, bias_tf=bias_tf,
        bias_amp0=bias_amp0, bias_v_ao=bias_v_ao, xc_fn=xc_fn,
    )

    def _verlet_spin(fon: jax.Array, r_cur: jax.Array, r_prev: jax.Array) -> tuple[jax.Array, jax.Array]:
        fr = _mm_td(fon, jnp.real(r_cur), fusable_small)
        fi = _mm_td(fon, jnp.imag(r_cur), fusable_small)
        comm = (fr - fr.T) + 1j * (fi + fi.T)
        r_prev_eff = jnp.where(istep == 1, r_cur + 2j * dt_l * comm, r_prev)
        if use_euler:
            is_euler = (istep % max(1, td_eu_step)) == 0
            r_next = jnp.where(is_euler, r_cur - 1j * dt_l * comm, r_prev_eff - 2j * dt_l * comm)
        else:
            r_next = r_prev_eff - 2j * dt_l * comm
        return r_next, r_cur

    next_ra_on, next_old_a = _verlet_spin(fon_a, rho_a_on, rho_old_a)
    if open_shell:
        next_rb_on, next_old_b = _verlet_spin(fon_b, rho_b_on, rho_old_b)
    else:
        next_rb_on, next_old_b = rho_b_on, rho_old_b

    if is_magnus_warmup:
        nf1a_a = jnp.where(istep == 185, fon_a, f1a_a)
        nf1b_a = jnp.where(istep == 195, fon_a, f1b_a)
        nf1a_b = jnp.where(istep == 185, fon_b, f1a_b)
        nf1b_b = jnp.where(istep == 195, fon_b, f1b_b)
    else:
        nf1a_a, nf1b_a, nf1a_b, nf1b_b = f1a_a, f1b_a, f1a_b, f1b_b

    if open_shell:
        next_rab_re_on = jnp.stack([jnp.real(next_ra_on), jnp.real(next_rb_on)], axis=0)
        next_rab_real = _mm_td_batched(x_mat, _mm_td_batched(next_rab_re_on, x_mat.T, fusable_small), fusable_small)
        next_ra_real, next_rb_real = next_rab_real[0], next_rab_real[1]
        next_p_pack = _pack_real_density_jnp(next_ra_real + next_rb_real, iu, ju)
    else:
        next_ra_real = _mm_td(x_mat, _mm_td(jnp.real(next_ra_on), x_mat.T, fusable_small), fusable_small)
        next_rb_real = rb_real
        next_p_pack = _pack_real_density_jnp(next_ra_real, iu, ju)

    dip_after = _dipole_debye_td(next_p_pack, dip_packed, u_nuc, dip_factor, fusable_small)
    write_dip = valid & (((istep - 1) % 10 == 0) if is_magnus_warmup else jnp.asarray(True))
    e_tot_s = e1_l + e2_l + enuc_ens + exc_l

    raw_new_state = (
        next_ra_on, next_rb_on,
        next_old_a, next_old_b,
        next_p_pack, next_ra_real, next_rb_real,
        nf1a_a, nf1b_a, nf1a_b, nf1b_b,
        e2_l, exc_l,
    )
    new_state = jax.tree.map(lambda n, o: jnp.where(valid, n, o), raw_new_state, state)
    out_row = (istep, t_fs, e_tot_s, e1_l, e2_l, exc_l, dip_after, write_dip)
    return new_state, out_row


def _magnus_step_core(
    state: tuple[Any, ...],
    step_and_mask: tuple[jax.Array, jax.Array],
    *,
    open_shell: bool,
    need_exc_td: bool,
    has_fields: bool,
    fusable_small: bool,
    fock_restart: bool,
    nbch: int,
    nbch_pred: int,
    n_sq_pred: int,
    n_sq_corr: int,
    m: int,
    x_mat: jax.Array,
    dip_dense: jax.Array,
    dip_packed: jax.Array,
    u_nuc: jax.Array,
    dip_factor: float,
    solv_shift: float,
    enuc_ens: float,
    tdstep: float,
    h_tot: jax.Array,
    c_full: jax.Array | None,
    coulomb: CoulombFitData,
    iu: jax.Array,
    ju: jax.Array,
    field_spec: TDFieldSpec,
    bias_active: bool,
    bias_shaped: bool,
    bias_tg: float,
    bias_tf: float,
    bias_amp0: float,
    bias_v_ao: jax.Array,
    xc_fn: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    xc_fn_mid: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    istep, valid = step_and_mask
    (
        rho_a_on, rho_b_on,
        rho_old_a, rho_old_b,
        p_pack, ra_real, rb_real,
        f1a_a, f1b_a, f1a_b, f1b_b,
        last_e2, last_exc,
    ) = state

    step_offset = 1 if fock_restart else 180
    t_au = (istep - step_offset).astype(jnp.float64) * tdstep
    t_fs = t_au * FS_PER_AU
    dt_m = jnp.asarray(tdstep, dtype=jnp.float64)

    if has_fields:
        e_vec = _eval_electric_field_jnp(field_spec, t_au)
        has_e = jnp.max(jnp.abs(e_vec)) >= 1.0e-16
        dip_cur = _dipole_debye_td(p_pack, dip_packed, u_nuc, dip_factor, fusable_small)
        e_field = jnp.where(has_e, -jnp.sum(e_vec * dip_cur) / DEBYE_LIO + solv_shift, 0.0)
        e1_m = e_field + jnp.sum(p_pack * h_tot)
    else:
        e1_m = jnp.sum(p_pack * h_tot)

    use_expm = nbch <= 16
    if open_shell:
        f3_ab = jnp.stack([1.75 * f1b_a - 0.75 * f1a_a, 1.75 * f1b_b - 0.75 * f1a_b], axis=0)
        r_ab = jnp.stack([rho_a_on, rho_b_on], axis=0)
        if use_expm:
            rho4_ab = _magnus_expm_cossin(f3_ab, r_ab, 0.5 * dt_m, 8, n_sq_pred, fusable_mm=fusable_small)
        else:
            rho4_ab = _magnus_bch_real_split_batched(f3_ab, r_ab, nbch_pred, 0.5 * dt_m)
        p_pred_ab = _mm_td_batched(x_mat, _mm_td_batched(jnp.real(rho4_ab), x_mat.T, fusable_small), fusable_small)
        pa_pred, pb_pred = p_pred_ab[0], p_pred_ab[1]
        p_pred_pack = _pack_real_density_jnp(pa_pred + pb_pred, iu, ju)
    else:
        f3_a = 1.75 * f1b_a - 0.75 * f1a_a
        if use_expm:
            rho4_a = _magnus_expm_cossin(f3_a, rho_a_on, 0.5 * dt_m, 8, n_sq_pred, fusable_mm=fusable_small)
        else:
            rho4_a = _magnus_bch_real_split(f3_a, rho_a_on, nbch_pred, 0.5 * dt_m, fusable_mm=fusable_small)
        pa_pred = _mm_td(x_mat, _mm_td(jnp.real(rho4_a), x_mat.T, fusable_small), fusable_small)
        pb_pred = rb_real
        p_pred_pack = _pack_real_density_jnp(pa_pred, iu, ju)

    _, _, _, fmid_a, fmid_b = _build_fock_on_td(
        p_pred_pack, pa_pred, pb_pred, t_au,
        open_shell=open_shell, need_exc_td=False, need_energies=False, has_fields=has_fields,
        fusable_small=fusable_small, m=m,
        x_mat=x_mat, dip_dense=dip_dense, dip_packed=dip_packed, u_nuc=u_nuc,
        dip_factor=dip_factor, solv_shift=solv_shift, h_tot=h_tot, c_full=c_full,
        coulomb=coulomb, iu=iu, ju=ju, field_spec=field_spec,
        bias_active=bias_active, bias_shaped=bias_shaped, bias_tg=bias_tg, bias_tf=bias_tf,
        bias_amp0=bias_amp0, bias_v_ao=bias_v_ao, xc_fn=xc_fn_mid,
    )

    if open_shell:
        fmid_ab = jnp.stack([fmid_a, fmid_b], axis=0)
        if use_expm:
            new_rab_on = _magnus_expm_cossin(fmid_ab, r_ab, dt_m, max(8, nbch), n_sq_corr, fusable_mm=fusable_small)
        else:
            new_rab_on = _magnus_bch_real_split_batched(fmid_ab, r_ab, nbch, dt_m)
        next_ra_on, next_rb_on = new_rab_on[0], new_rab_on[1]
        next_rab_real = _mm_td_batched(x_mat, _mm_td_batched(jnp.real(new_rab_on), x_mat.T, fusable_small), fusable_small)
        next_ra_real, next_rb_real = next_rab_real[0], next_rab_real[1]
        next_p_pack = _pack_real_density_jnp(next_ra_real + next_rb_real, iu, ju)
    else:
        if use_expm:
            next_ra_on = _magnus_expm_cossin(fmid_a, rho_a_on, dt_m, max(8, nbch), n_sq_corr, fusable_mm=fusable_small)
        else:
            next_ra_on = _magnus_bch_real_split(fmid_a, rho_a_on, nbch, dt_m, fusable_mm=fusable_small)
        next_rb_on = rho_b_on
        next_ra_real = _mm_td(x_mat, _mm_td(jnp.real(next_ra_on), x_mat.T, fusable_small), fusable_small)
        next_rb_real = rb_real
        next_p_pack = _pack_real_density_jnp(next_ra_real, iu, ju)

    dip_after = _dipole_debye_td(next_p_pack, dip_packed, u_nuc, dip_factor, fusable_small)
    e_tot_s = e1_m + last_e2 + enuc_ens + last_exc
    raw_new_state = (
        next_ra_on, next_rb_on,
        rho_old_a, rho_old_b,
        next_p_pack, next_ra_real, next_rb_real,
        f1b_a, fmid_a, f1b_b, fmid_b,
        last_e2, last_exc,
    )
    new_state = jax.tree.map(lambda n, o: jnp.where(valid, n, o), raw_new_state, state)
    out_row = (istep, t_fs, e_tot_s, e1_m, last_e2, last_exc, dip_after, valid)
    return new_state, out_row


def _eager_single_xc_fn(
    open_shell: bool,
    need_exc_td: bool,
    m: int,
    xc_dtype: jnp.dtype,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    weights: jax.Array,
) -> Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    def _fn(ra_real: jax.Array, rb_real: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        if not open_shell:
            exc_v, v_raw = _eval_block_closed(
                True, need_exc_td, False, ra_real.astype(xc_dtype),
                phi4, hess1, hess2, weights,
            )
            return exc_v, 0.5 * (v_raw + v_raw.T), jnp.zeros_like(ra_real)
        exc_v, vab_raw = _eval_block_open(
            True, need_exc_td, False, ra_real.astype(xc_dtype), rb_real.astype(xc_dtype),
            phi4, hess1, hess2, weights,
        )
        va_r, vb_r = vab_raw[:, :m], vab_raw[:, m:]
        return exc_v, 0.5 * (va_r + va_r.T), 0.5 * (vb_r + vb_r.T)
    return _fn


@partial(
    jax.jit,
    static_argnames=(
        "open_shell", "need_exc_td", "has_fields", "use_euler", "fusable_small",
        "is_magnus_warmup", "td_eu_step", "m", "xc_dtype", "bias_active", "bias_shaped",
    ),
)
def _scan_verlet_chunk_jit(
    carry: tuple[Any, ...],
    isteps: jax.Array,
    valid_mask: jax.Array,
    open_shell: bool,
    need_exc_td: bool,
    has_fields: bool,
    use_euler: bool,
    fusable_small: bool,
    is_magnus_warmup: bool,
    td_eu_step: int,
    m: int,
    xc_dtype: jnp.dtype,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    weights: jax.Array,
    x_mat: jax.Array,
    dip_dense: jax.Array,
    dip_packed: jax.Array,
    u_nuc: jax.Array,
    dip_factor: float,
    solv_shift: float,
    enuc_ens: float,
    dt_verlet: float,
    h_tot: jax.Array,
    c_full: jax.Array | None,
    coulomb: CoulombFitData,
    iu: jax.Array,
    ju: jax.Array,
    shape_type: jax.Array,
    periodic: jax.Array,
    t_start: jax.Array,
    t_end: jax.Array,
    t_decay: jax.Array,
    center: jax.Array,
    amp_xyz: jax.Array,
    bias_active: bool,
    bias_shaped: bool,
    bias_tg: float,
    bias_tf: float,
    bias_amp0: float,
    bias_v_ao: jax.Array,
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    f_spec = TDFieldSpec(
        n_pulses=int(shape_type.shape[0]),
        shape_type=shape_type, periodic=periodic,
        t_start=t_start, t_end=t_end, t_decay=t_decay, center=center, amp_xyz=amp_xyz,
    )
    xc_fn = _eager_single_xc_fn(open_shell, need_exc_td, m, xc_dtype, phi4, hess1, hess2, weights)
    return jax.lax.scan(
        lambda st, sm: _verlet_step_core(
            st, sm,
            open_shell=open_shell, need_exc_td=need_exc_td, has_fields=has_fields,
            use_euler=use_euler, fusable_small=fusable_small,
            is_magnus_warmup=is_magnus_warmup, td_eu_step=td_eu_step, m=m,
            x_mat=x_mat, dip_dense=dip_dense, dip_packed=dip_packed, u_nuc=u_nuc,
            dip_factor=dip_factor, solv_shift=solv_shift, enuc_ens=enuc_ens,
            dt_verlet=dt_verlet, h_tot=h_tot, c_full=c_full, coulomb=coulomb, iu=iu, ju=ju,
            field_spec=f_spec, bias_active=bias_active, bias_shaped=bias_shaped,
            bias_tg=bias_tg, bias_tf=bias_tf, bias_amp0=bias_amp0, bias_v_ao=bias_v_ao,
            xc_fn=xc_fn,
        ),
        carry,
        (isteps, valid_mask),
    )


@partial(
    jax.jit,
    static_argnames=(
        "open_shell", "need_exc_td", "has_fields", "fusable_small", "fock_restart",
        "nbch", "nbch_pred", "n_sq_pred", "n_sq_corr", "m", "xc_dtype", "bias_active", "bias_shaped",
    ),
)
def _scan_magnus_chunk_jit(
    carry: tuple[Any, ...],
    isteps: jax.Array,
    valid_mask: jax.Array,
    open_shell: bool,
    need_exc_td: bool,
    has_fields: bool,
    fusable_small: bool,
    fock_restart: bool,
    nbch: int,
    nbch_pred: int,
    n_sq_pred: int,
    n_sq_corr: int,
    m: int,
    xc_dtype: jnp.dtype,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    weights: jax.Array,
    x_mat: jax.Array,
    dip_dense: jax.Array,
    dip_packed: jax.Array,
    u_nuc: jax.Array,
    dip_factor: float,
    solv_shift: float,
    enuc_ens: float,
    tdstep: float,
    h_tot: jax.Array,
    c_full: jax.Array | None,
    coulomb: CoulombFitData,
    iu: jax.Array,
    ju: jax.Array,
    shape_type: jax.Array,
    periodic: jax.Array,
    t_start: jax.Array,
    t_end: jax.Array,
    t_decay: jax.Array,
    center: jax.Array,
    amp_xyz: jax.Array,
    bias_active: bool,
    bias_shaped: bool,
    bias_tg: float,
    bias_tf: float,
    bias_amp0: float,
    bias_v_ao: jax.Array,
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    f_spec = TDFieldSpec(
        n_pulses=int(shape_type.shape[0]),
        shape_type=shape_type, periodic=periodic,
        t_start=t_start, t_end=t_end, t_decay=t_decay, center=center, amp_xyz=amp_xyz,
    )
    xc_fn = _eager_single_xc_fn(open_shell, False, m, xc_dtype, phi4, hess1, hess2, weights)
    return jax.lax.scan(
        lambda st, sm: _magnus_step_core(
            st, sm,
            open_shell=open_shell, need_exc_td=need_exc_td, has_fields=has_fields,
            fusable_small=fusable_small,
            fock_restart=fock_restart, nbch=nbch, nbch_pred=nbch_pred,
            n_sq_pred=n_sq_pred, n_sq_corr=n_sq_corr, m=m,
            x_mat=x_mat, dip_dense=dip_dense, dip_packed=dip_packed, u_nuc=u_nuc,
            dip_factor=dip_factor, solv_shift=solv_shift, enuc_ens=enuc_ens,
            tdstep=tdstep, h_tot=h_tot, c_full=c_full, coulomb=coulomb, iu=iu, ju=ju,
            field_spec=f_spec, bias_active=bias_active, bias_shaped=bias_shaped,
            bias_tg=bias_tg, bias_tf=bias_tf, bias_amp0=bias_amp0, bias_v_ao=bias_v_ao,
            xc_fn=xc_fn, xc_fn_mid=xc_fn,
        ),
        carry,
        (isteps, valid_mask),
    )


def _build_dense_coulomb_matrix_if_small(coulomb: CoulombFitData) -> jax.Array | None:
    """Materialize contiguous `(MM, Md)` 3c tensor when `<= 32 MiB` to avoid per-step gather/scatter."""
    mm = (coulomb.m * (coulomb.m + 1)) // 2
    if mm * coulomb.md * 8 > 32 * 1024 * 1024:
        return None
    c_full = np.zeros((mm, coulomb.md), dtype=np.float64)
    if coulomb.kkind_d.shape[0] > 0:
        c_full[np.asarray(coulomb.kkind_d)] += np.asarray(coulomb.cool_d.T, dtype=np.float64)
    if coulomb.kkind_s.shape[0] > 0:
        c_full[np.asarray(coulomb.kkind_s)] += np.asarray(coulomb.cool_s.T, dtype=np.float64)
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
    has_fields = field_spec.n_pulses > 0
    use_euler = td_eu_step != 0
    solv_shift = -0.5 * (1.0 - 1.0 / eps_solv) * (float(cfg.charge * cfg.charge) / a0_solv)
    fusable_small = m <= 32
    enuc_ens = enuc + ens

    if scf_result is not None:
        max_eig_a = float(np.max(np.abs(scf_result.eorbs_a))) if len(scf_result.eorbs_a) > 0 else 10.0
        max_eig_b = (
            float(np.max(np.abs(scf_result.eorbs_b)))
            if (scf_result.eorbs_b is not None and len(scf_result.eorbs_b) > 0)
            else 0.0
        )
        f_spec_bound = max(10.0, 1.15 * max(max_eig_a, max_eig_b))
    else:
        f_norm = max(float(np.linalg.norm(np.asarray(f1a_init_a), ord=np.inf)), 150.0)
        f_spec_bound = max(150.0, f_norm)

    def _choose_n_sq(dt_eff: float) -> int:
        n_sq = 0
        while (dt_eff * f_spec_bound) / float(1 << n_sq) > 0.50:
            n_sq += 1
        return n_sq

    n_sq_pred = _choose_n_sq(0.5 * tdstep)
    n_sq_corr = _choose_n_sq(tdstep)

    state = (
        rho_on_a, rho_on_b,
        rho_on_a, rho_on_b,
        p_packed0, rho_a_real0, rho_b_real0,
        f1a_init_a, f1b_init_a, f1a_init_b, f1b_init_b,
        jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64),
    )

    movie_active = movie_writer is not None and movie_writer.movie_nfreq > 0
    chunk_len = 1 if movie_active else TD_SCAN_CHUNK
    use_eager_single = xc_cache.mode == "eager_single"

    if not use_eager_single:
        def _fallback_xc_fn(ra_real: jax.Array, rb_real: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            if not cfg.open_shell:
                exc_v, v_xc_a = evaluate_xc_closed(xc_cache, ra_real, need_fock=True, need_energy=need_exc_td)
                assert v_xc_a is not None
                return exc_v, v_xc_a, jnp.zeros_like(ra_real)
            exc_v, v_xc_a, v_xc_b = evaluate_xc_open(xc_cache, ra_real, rb_real, need_fock=True, need_energy=need_exc_td)
            assert v_xc_a is not None and v_xc_b is not None
            return exc_v, v_xc_a, v_xc_b

        @partial(jax.jit, static_argnames=("is_warm", "dt_v"))
        def _scan_verlet_fallback(carry, isteps: jax.Array, valid_mask: jax.Array, is_warm: bool, dt_v: float):
            return jax.lax.scan(
                lambda st, sm: _verlet_step_core(
                    st, sm,
                    open_shell=cfg.open_shell, need_exc_td=need_exc_td, has_fields=has_fields,
                    use_euler=use_euler, fusable_small=fusable_small,
                    is_magnus_warmup=is_warm, td_eu_step=td_eu_step, m=m,
                    x_mat=x_mat_j, dip_dense=dip_dense_j, dip_packed=dip_packed_j, u_nuc=u_nuc_j,
                    dip_factor=dip_factor, solv_shift=solv_shift, enuc_ens=enuc_ens,
                    dt_verlet=dt_v, h_tot=h_tot_j, c_full=c_full_j, coulomb=coulomb, iu=iu_j, ju=ju_j,
                    field_spec=field_spec, bias_active=bias_spec.active, bias_shaped=bias_spec.is_shaped,
                    bias_tg=bias_spec.timegrow, bias_tf=bias_spec.timefall, bias_amp0=bias_spec.timeamp0,
                    bias_v_ao=bias_spec.v_bias_ao, xc_fn=_fallback_xc_fn,
                ),
                carry,
                (isteps, valid_mask),
            )

        @jax.jit
        def _scan_magnus_fallback(carry, isteps: jax.Array, valid_mask: jax.Array):
            return jax.lax.scan(
                lambda st, sm: _magnus_step_core(
                    st, sm,
                    open_shell=cfg.open_shell, need_exc_td=need_exc_td, has_fields=has_fields,
                    fusable_small=fusable_small,
                    fock_restart=fock_restart, nbch=nbch, nbch_pred=nbch_pred,
                    n_sq_pred=n_sq_pred, n_sq_corr=n_sq_corr, m=m,
                    x_mat=x_mat_j, dip_dense=dip_dense_j, dip_packed=dip_packed_j, u_nuc=u_nuc_j,
                    dip_factor=dip_factor, solv_shift=solv_shift, enuc_ens=enuc_ens,
                    tdstep=tdstep, h_tot=h_tot_j, c_full=c_full_j, coulomb=coulomb, iu=iu_j, ju=ju_j,
                    field_spec=field_spec, bias_active=bias_spec.active, bias_shaped=bias_spec.is_shaped,
                    bias_tg=bias_spec.timegrow, bias_tf=bias_spec.timefall, bias_amp0=bias_spec.timeamp0,
                    bias_v_ao=bias_spec.v_bias_ao, xc_fn=_fallback_xc_fn, xc_fn_mid=_fallback_xc_fn,
                ),
                carry,
                (isteps, valid_mask),
            )

    dip_td_path = workdir / "dipole_moment_td"
    dip_buf = io.StringIO()
    dip_buf.write(f"# {tdstep:12.5E} {fx_hdr:12.5E} {fy_hdr:12.5E} {fz_hdr:12.5E}\n")

    e1_last = 0.0
    e2_last = 0.0
    exc_last = 0.0
    etot_last = 0.0

    def _run_phase(step_start: int, step_end: int, phase_chunk_len: int, kind: str) -> None:
        nonlocal state, e1_last, e2_last, exc_last, etot_last
        dt_ver = tdstep if kind == "verlet" else (0.1 * tdstep)
        is_warm = kind == "magnus_warmup"
        valid_all_true = jnp.ones((phase_chunk_len,), dtype=bool)
        step0 = step_start
        while step0 <= step_end:
            cur_n = min(phase_chunk_len, step_end - step0 + 1)
            isteps_arr = jnp.arange(step0, step0 + phase_chunk_len, dtype=jnp.int32)
            valid_arr = valid_all_true if cur_n == phase_chunk_len else jnp.asarray(np.arange(phase_chunk_len) < cur_n, dtype=bool)
            if use_eager_single:
                assert xc_cache.eager_phi4 is not None and xc_cache.eager_hess1 is not None
                assert xc_cache.eager_hess2 is not None and xc_cache.eager_weights is not None
                if kind in ("verlet", "magnus_warmup"):
                    state, outs = _scan_verlet_chunk_jit(
                        state, isteps_arr, valid_arr,
                        cfg.open_shell, need_exc_td, has_fields, use_euler, fusable_small, is_warm, td_eu_step, m,
                        xc_cache.dtype, xc_cache.eager_phi4, xc_cache.eager_hess1, xc_cache.eager_hess2, xc_cache.eager_weights,
                        x_mat_j, dip_dense_j, dip_packed_j, u_nuc_j, dip_factor, solv_shift, enuc_ens, dt_ver,
                        h_tot_j, c_full_j, coulomb, iu_j, ju_j,
                        field_spec.shape_type, field_spec.periodic, field_spec.t_start, field_spec.t_end,
                        field_spec.t_decay, field_spec.center, field_spec.amp_xyz,
                        bias_spec.active, bias_spec.is_shaped, bias_spec.timegrow, bias_spec.timefall,
                        bias_spec.timeamp0, bias_spec.v_bias_ao,
                    )
                else:
                    state, outs = _scan_magnus_chunk_jit(
                        state, isteps_arr, valid_arr,
                        cfg.open_shell, need_exc_td, has_fields, fusable_small, fock_restart,
                        nbch, nbch_pred, n_sq_pred, n_sq_corr, m,
                        xc_cache.dtype, xc_cache.eager_phi4, xc_cache.eager_hess1, xc_cache.eager_hess2, xc_cache.eager_weights,
                        x_mat_j, dip_dense_j, dip_packed_j, u_nuc_j, dip_factor, solv_shift, enuc_ens, tdstep,
                        h_tot_j, c_full_j, coulomb, iu_j, ju_j,
                        field_spec.shape_type, field_spec.periodic, field_spec.t_start, field_spec.t_end,
                        field_spec.t_decay, field_spec.center, field_spec.amp_xyz,
                        bias_spec.active, bias_spec.is_shaped, bias_spec.timegrow, bias_spec.timefall,
                        bias_spec.timeamp0, bias_spec.v_bias_ao,
                    )
            else:
                if kind in ("verlet", "magnus_warmup"):
                    state, outs = _scan_verlet_fallback(state, isteps_arr, valid_arr, is_warm, dt_ver)
                else:
                    state, outs = _scan_magnus_fallback(state, isteps_arr, valid_arr)

            ist_np = np.asarray(outs[0])[:cur_n]
            tfs_np = np.asarray(outs[1])[:cur_n]
            etot_np = np.asarray(outs[2])[:cur_n]
            e1_np = np.asarray(outs[3])[:cur_n]
            e2_np = np.asarray(outs[4])[:cur_n]
            exc_np = np.asarray(outs[5])[:cur_n]
            dip_np = np.asarray(outs[6])[:cur_n]
            wdip_np = np.asarray(outs[7], dtype=bool)[:cur_n]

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
                    if is_warm:
                        if (ist_v % 10) == 0:
                            rho_c_tot = _ao_complex_tot(state[0], state[1], x_c, cfg.open_shell)
                            movie_writer.maybe_write(ist_v // 10, geom.iz, geom.rqm, rho_c_tot)
                    else:
                        rho_c_tot = _ao_complex_tot(state[0], state[1], x_c, cfg.open_shell)
                        movie_writer.maybe_write(ist_v, geom.iz, geom.rqm, rho_c_tot)

            if cur_n > 0:
                e1_last = float(e1_np[cur_n - 1])
                e2_last = float(e2_np[cur_n - 1])
                exc_last = float(exc_np[cur_n - 1])
                etot_last = float(etot_np[cur_n - 1])
            step0 += cur_n

    if ntdstep_actual > 0:
        if propagator == 1:
            _run_phase(1, ntdstep_actual, chunk_len, "verlet")
        elif fock_restart:
            _run_phase(1, ntdstep_actual, chunk_len, "magnus")
        else:
            warm_end = min(199, ntdstep_actual)
            warm_chunk = 1 if movie_active else warm_end
            _run_phase(1, warm_end, warm_chunk, "magnus_warmup")
            if ntdstep_actual > warm_end:
                _run_phase(warm_end + 1, ntdstep_actual, chunk_len, "magnus")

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
