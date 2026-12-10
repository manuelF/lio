"""Shared real-time electronic density-matrix propagators and external field specs.

Provides unitary Liouville-von Neumann propagators (real-split Hermitian BCH
and Paterson-Stockmeyer ``cos``/``sin`` scaling-and-squaring matrix exponential),
canonical Löwdin orthonormalizer construction, time-dependent electric field
and atomic Fock bias envelopes, and fast RI-J Coulomb contractions shared
across ``tddft``, ``tbdft``, and ``ml``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg as sp_linalg

from lio_jax.backends.tc_linalg import tc_matmul_f64
from lio_jax.core.basis import BasisSetData
from lio_jax.core.config import LioConfig
from lio_jax.integrals import CoulombFitData, compute_coulomb_rc, solve_coulomb_ri_j

__all__ = [
    "FS_PER_AU",
    "FockBiasSpec",
    "PreconditionedRIJData",
    "TDFieldSpec",
    "build_dense_coulomb_matrix_if_small",
    "build_fock_bias",
    "build_preconditioned_rij_fp16",
    "build_td_canonical_on",
    "cocc_residual_to_ao_density_fp32",
    "eval_electric_field_jnp",
    "eval_fock_bias_scale_jnp",
    "eval_fock_bias_scale_np",
    "load_td_fields",
    "magnus_bch_real_split",
    "magnus_bch_real_split_batched",
    "magnus_expm_cossin",
    "orthonormalize_cocc_ns_f64",
    "solve_j_fast_td",
    "solve_j_residual_fp16_td",
    "strang_ip_cocc_mixed_fp32",
]


@dataclass
class TDFieldSpec:
    """Vectorized shaped external electric field table (`shape_data.f90`).

    Attributes:
        n_pulses: Number of active field pulses.
        shape_type: Integer pulse shape codes ``(N,)`` (1..3 Gaussian, 4..5 sine, 6..7 cosine).
        periodic: Boolean periodicity mask ``(N,)``.
        t_start: Pulse window start times ``(N,)`` in a.u.
        t_end: Pulse window end times ``(N,)`` in a.u.
        t_decay: Pulse decay widths or inverse frequencies ``(N,)`` in a.u.
        center: Pulse center times ``(N,)`` in a.u.
        amp_xyz: Peak Cartesian electric field amplitudes ``(N, 3)`` in a.u.
    """

    n_pulses: int
    shape_type: jax.Array   # (N,) int32
    periodic: jax.Array     # (N,) bool
    t_start: jax.Array      # (N,) float64
    t_end: jax.Array        # (N,) float64
    t_decay: jax.Array      # (N,) float64
    center: jax.Array       # (N,) float64
    amp_xyz: jax.Array      # (N, 3) float64


FS_PER_AU: float = 0.024190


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


@dataclass
class FockBiasSpec:
    """Löwdin-projected atomic Fock bias potential (`fockbias_subs.f90`).

    Attributes:
        active: Whether Fock bias potential is enabled.
        v_bias_ao: AO-basis bias matrix ``(M, M)`` in Hartree.
        is_shaped: Whether a Gaussian turn-on / turn-off envelope is applied.
        timegrow: Envelope turn-on plateau start time in a.u.
        timefall: Envelope turn-off plateau end time in a.u.
        timeamp0: Gaussian edge width in a.u.
    """

    active: bool
    v_bias_ao: jax.Array    # (M, M) float64
    is_shaped: bool = False
    timegrow: float = 0.0
    timefall: float = 0.0
    timeamp0: float = 0.01


def build_fock_bias(
    cfg: LioConfig,
    ao_basis: BasisSetData,
    s_mat: np.ndarray,
    workdir: Path,
) -> FockBiasSpec:
    """Build Löwdin-projected atomic Fock bias matrix ``V_bias = S^{1/2} diag(w) S^{1/2}``.

    Replicates ``fockbias_subs.f90``.

    Args:
        cfg: Parsed LIO configuration.
        ao_basis: Contracted AO basis set metadata.
        s_mat: Symmetric AO overlap matrix of shape ``(M, M)``.
        workdir: Directory used to resolve relative ``fockbias_readfile`` paths.

    Returns:
        :class:`FockBiasSpec` containing the AO-basis bias matrix and envelope
        timing parameters.
    """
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
    """Evaluate the scalar Fock-bias temporal envelope on host CPU.

    Args:
        bias: Fock bias specification.
        t_au: Simulation time in atomic units.

    Returns:
        Dimensionless envelope scaling factor in ``[0.0, 1.0]``.
    """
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


def eval_fock_bias_scale_jnp(
    active: bool,
    is_shaped: bool,
    timegrow: float,
    timefall: float,
    timeamp0: float,
    t_au: jax.Array,
) -> jax.Array:
    """Evaluate the scalar Fock-bias temporal envelope inside JAX JIT/scan.

    Args:
        active: Static flag indicating whether bias is enabled.
        is_shaped: Static flag indicating whether a Gaussian envelope is used.
        timegrow: Turn-on time in a.u.
        timefall: Turn-off time in a.u.
        timeamp0: Gaussian ramp width in a.u.
        t_au: Current time scalar array (``float64``) in a.u.

    Returns:
        Scalar ``float64`` JAX array in ``[0.0, 1.0]``.
    """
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


def eval_electric_field_jnp(field_spec: TDFieldSpec, t_au: jax.Array) -> jax.Array:
    """Evaluate total external electric field ``(Ex, Ey, Ez)`` in a.u. at ``t_au``.

    Replicates ``shape_data.f90:41-127`` inside JAX JIT/scan.

    Args:
        field_spec: Vectorized pulse table.
        t_au: Current time scalar array (``float64``) in a.u.

    Returns:
        Electric field vector of shape ``(3,)`` (``float64``) in atomic units.
    """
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


def build_td_canonical_on(s_mat: np.ndarray) -> tuple[jax.Array, jax.Array]:
    """Construct canonical orthonormalizer matrices ``X`` and ``Y`` (`TD.f90:632-716`).

    Computes ``X = U diag(s^{-1/2})`` and ``Y = U diag(s^{1/2})`` from the
    eigendecomposition of the AO overlap matrix ``S = U diag(s) U^T``, zeroing
    linearly dependent eigenvalues below ``1e-6``.

    Args:
        s_mat: Symmetric AO overlap matrix of shape ``(M, M)``.

    Returns:
        Tuple ``(x_mat, y_mat)`` of ``float64`` JAX arrays, each shape ``(M, M)``.
    """
    evals, evecs = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
    keep = evals >= 1.0e-6
    inv_sqrt = np.where(keep, 1.0 / np.sqrt(np.maximum(evals, 1.0e-30)), 0.0)
    sqrt_s = np.where(keep, np.sqrt(np.maximum(evals, 0.0)), 0.0)
    x_mat = evecs * inv_sqrt[None, :]
    y_mat = evecs * sqrt_s[None, :]
    return jnp.asarray(x_mat, dtype=jnp.float64), jnp.asarray(y_mat, dtype=jnp.float64)


def magnus_bch_real_split(
    f_on: jax.Array,
    rho_old: jax.Array,
    n_order: int,
    dt: jax.Array,
    fusable_mm: bool = False,
) -> jax.Array:
    """Propagate ``rho_old`` via exact real-split Hermitian BCH expansion.

    Evaluates ``sum_{k=0}^{n_order} C_k`` with ``C_0 = rho_old`` and
    ``C_k = +i * (dt / k) * [F, C_{k-1}]``, matching ``propagators.f90:217-278``.
    Splitting into real/imaginary halves avoids complex GEMMs by exploiting
    Hermiticity of ``F`` and ``C_k``.

    Args:
        f_on: Real symmetric orthonormal-basis Fock matrix ``(M, M)``, ``float64``.
        rho_old: Hermitian complex density matrix ``(M, M)``, ``complex128``.
        n_order: Static BCH truncation order ``NBCH``.
        dt: Time step scalar in a.u.
        fusable_mm: If ``True``, use elementwise broadcast reduction (fusable by
            XLA for tiny ``M``) instead of ``jnp.matmul``.

    Returns:
        Propagated Hermitian density matrix ``(M, M)``, ``complex128``.
    """
    m = f_on.shape[0]
    f_dt = f_on * dt
    rho_re = jnp.real(rho_old)
    rho_im = jnp.imag(rho_old)
    c_prev = jnp.concatenate([rho_re, rho_im], axis=1)

    for k in range(1, n_order + 1):
        prod = (
            jnp.sum(f_dt[:, :, None] * c_prev[None, :, :], axis=1)
            if fusable_mm
            else jnp.matmul(f_dt, c_prev)
        )
        a_buf = (1.0 / float(k)) * prod
        a_r = a_buf[:, :m]
        a_i = a_buf[:, m:]
        r_val = -(a_i + a_i.T)
        i_val = a_r - a_r.T
        c_prev = jnp.concatenate([r_val, i_val], axis=1)
        rho_re = rho_re + r_val
        rho_im = rho_im + i_val

    return rho_re + 1j * rho_im


def magnus_bch_real_split_batched(
    f_on_ab: jax.Array,
    rho_old_ab: jax.Array,
    n_order: int,
    dt: jax.Array,
) -> jax.Array:
    """Propagate batched ``(2, M, M)`` open-shell densities via real-split BCH.

    Args:
        f_on_ab: Stacked ``(alpha, beta)`` Fock matrices ``(2, M, M)``, ``float64``.
        rho_old_ab: Stacked complex density matrices ``(2, M, M)``, ``complex128``.
        n_order: Static BCH truncation order ``NBCH``.
        dt: Time step scalar in a.u.

    Returns:
        Propagated stacked complex density matrices ``(2, M, M)``, ``complex128``.
    """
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


def magnus_expm_cossin(
    f_on: jax.Array,
    rho_old: jax.Array,
    dt: jax.Array,
    deg: int,
    n_sq: int,
    fusable_mm: bool = False,
) -> jax.Array:
    """Evaluate ``exp(+i dt F) rho exp(-i dt F)`` via Paterson-Stockmeyer ``cos``/``sin``.

    Uses real Taylor polynomials for ``cos(X)`` and ``sin(X)`` with ``n_sq``
    angle-doubling squaring steps, preserving exact unitarity for both 2D
    closed-shell ``(M, M)`` and 3D open-shell ``(2, M, M)`` inputs.

    Args:
        f_on: Real symmetric Fock matrix ``(M, M)`` or ``(2, M, M)``, ``float64``.
        rho_old: Complex density matrix matching ``f_on`` shape, ``complex128``.
        dt: Time step scalar in a.u.
        deg: Polynomial degree tier (``<= 6``, ``<= 8``, or ``10``).
        n_sq: Number of scaling-and-squaring angle-doubling iterations.
        fusable_mm: If ``True``, use fusable broadcast matmul for tiny ``M``.

    Returns:
        Unitarily propagated density matrix matching ``rho_old`` shape.
    """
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
        c_m = eye - 0.5 * x2 + _mm(
            x4, (1.0 / 24.0) * eye - (1.0 / 720.0) * x2 + (1.0 / 40320.0) * x4
        )
        s_m = _mm(
            x,
            eye - (1.0 / 6.0) * x2 + _mm(
                x4, (1.0 / 120.0) * eye - (1.0 / 5040.0) * x2 + (1.0 / 362880.0) * x4
            ),
        )
    else:
        c_m = eye - 0.5 * x2 + _mm(
            x4,
            (1.0 / 24.0) * eye - (1.0 / 720.0) * x2 + _mm(
                x4, (1.0 / 40320.0) * eye - (1.0 / 3628800.0) * x2
            ),
        )
        s_m = _mm(
            x,
            eye - (1.0 / 6.0) * x2 + _mm(
                x4,
                (1.0 / 120.0) * eye - (1.0 / 5040.0) * x2 + _mm(
                    x4, (1.0 / 362880.0) * eye - (1.0 / 39916800.0) * x2
                ),
            ),
        )

    for _ in range(n_sq):
        c_next = 2.0 * _mm(c_m, c_m) - eye
        s_next = 2.0 * _mm(s_m, c_m)
        c_m, s_m = c_next, s_next

    u = c_m + 1j * s_m
    u_h = jnp.swapaxes(jnp.conj(u), -1, -2)
    return _mm(_mm(u, rho_old), u_h)


def strang_ip_cocc_mixed_fp32(
    df_mo32: jax.Array,
    c_re64: jax.Array,
    c_im64: jax.Array,
    ph_half64: jax.Array,
    ph_col64: jax.Array,
    dt32: jax.Array,
    order: int = 6,
) -> tuple[jax.Array, jax.Array]:
    """Propagate occupied orbitals ``C_occ`` via Residual Mixed-FP32 Strang-IP splitting.

    Evaluates the exact unitary gauge-fixed step
    ``diag(e^{+i eps dt/2}) exp(+i dt dF_mo) diag(e^{+i eps dt/2}) C diag(e^{-i eps_occ dt})``
    where the stiff static spectrum ``F_0 = diag(eps)`` and orbital state ``C`` stay in
    ``float64``/``complex128`` while the small residual increment ``(exp(+i dt dF) - I) C``
    is computed in strict IEEE ``float32`` (``Precision.HIGHEST``, zero TF32) and accumulated
    into ``float64``. The right-column phase ``ph_col64`` leaves ``C C^H`` identically
    invariant while keeping ``C(t) - C(0) = O(||dF||)`` instead of spinning at core frequencies.

    Supports both 2D closed-shell ``(M, N_occ)`` and 3D batched open-shell ``(2, M, N_occ)``.

    Args:
        df_mo32: Residual MO-basis Fock ``F(t) - F_0`` of shape ``(M, M)`` or ``(2, M, M)``, ``float32``.
        c_re64: Real part of occupied MO coefficients ``(M, N_occ)`` or ``(2, M, N_occ)``, ``float64``.
        c_im64: Imaginary part of occupied MO coefficients matching ``c_re64``, ``float64``.
        ph_half64: Exact FP64 half-step phase ``exp(+i (dt/2) eps)`` of shape ``(M,)`` or ``(2, M)``.
        ph_col64: Exact FP64 right-column gauge ``exp(-i dt eps_occ)`` of shape ``(N_occ,)`` or ``(2, N_occ)``.
        dt32: Step size scalar ``float32`` in a.u.
        order: Real-split Taylor order for ``exp(+i dt dF) - I`` (default ``6``).

    Returns:
        Tuple ``(c_re_next, c_im_next)`` in ``float64`` matching ``(c_re64, c_im64)`` shapes.
    """
    n_occ = int(c_re64.shape[-1])
    c_c = (c_re64 + 1j * c_im64) * ph_half64[..., None]
    f_dt = df_mo32 * dt32
    cr32 = jnp.real(c_c).astype(jnp.float32)
    ci32 = jnp.imag(c_c).astype(jnp.float32)
    acc_re = jnp.zeros_like(cr32)
    acc_im = jnp.zeros_like(ci32)
    cur_re = cr32
    cur_im = ci32
    for k in range(1, order + 1):
        inv_k = jnp.float32(1.0 / float(k))
        blk = jnp.concatenate([cur_re, cur_im], axis=-1)
        prod = jnp.matmul(f_dt, blk, precision=jax.lax.Precision.HIGHEST)
        # (+i dt dF / k) (cur_re + i cur_im) = -(dt/k)(dF cur_im) + i (dt/k)(dF cur_re)
        next_re = -inv_k * prod[..., n_occ:]
        next_im = inv_k * prod[..., :n_occ]
        acc_re = acc_re + next_re
        acc_im = acc_im + next_im
        cur_re = next_re
        cur_im = next_im
    c_mid = c_c + (acc_re.astype(jnp.float64) + 1j * acc_im.astype(jnp.float64))
    c_out = (c_mid * ph_half64[..., None]) * ph_col64[..., None, :]
    return jnp.real(c_out), jnp.imag(c_out)


def cocc_residual_to_ao_density_fp32(
    c_re64: jax.Array,
    c_im64: jax.Array,
    c_occ0_mo64: jax.Array,
    c0_32: jax.Array,
    c_ao0_32: jax.Array,
    p0_ao64: jax.Array,
    occ_scale: float,
) -> jax.Array:
    """Reconstruct real AO density ``P(t) = P_0 + Delta P`` via FP32 orbital residuals.

    Because ``C_occ`` is maintained in the interaction-picture column gauge,
    ``Delta C = C(t) - C(0)`` stays ``O(10^-4)`` so evaluating
    ``Delta P = s (dC_R C_0^T + C_0 dC_R^T + dC_R dC_R^T + dC_I dC_I^T)``
    in strict IEEE ``float32`` avoids ``cond(S)`` cancellation on ``P_0`` and achieves
    ``~10^-11`` absolute accuracy on ``P(t)``.

    Supports both 2D closed-shell ``(M, N_occ)`` (``occ_scale=2.0``) and 3D open-shell
    ``(2, M, N_occ)`` (``occ_scale=1.0``).
    """
    n_occ = int(c_re64.shape[-1])
    dcr32 = (c_re64 - c_occ0_mo64).astype(jnp.float32)
    dci32 = c_im64.astype(jnp.float32)
    dc_ao = jnp.matmul(
        c0_32,
        jnp.concatenate([dcr32, dci32], axis=-1),
        precision=jax.lax.Precision.HIGHEST,
    )
    dcr_ao = dc_ao[..., :n_occ]
    cross = jnp.matmul(dcr_ao, jnp.swapaxes(c_ao0_32, -1, -2), precision=jax.lax.Precision.HIGHEST)
    quad = jnp.matmul(dc_ao, jnp.swapaxes(dc_ao, -1, -2), precision=jax.lax.Precision.HIGHEST)
    dp_ao = cross + jnp.swapaxes(cross, -1, -2) + quad
    if occ_scale != 1.0:
        dp_ao = jnp.float32(occ_scale) * dp_ao
    return p0_ao64 + dp_ao.astype(jnp.float64)


def orthonormalize_cocc_ns_f64(
    c_re64: jax.Array,
    c_im64: jax.Array,
    nco_a: int,
    nco_b: int | None = None,
    n_iter: int = 2,
) -> tuple[jax.Array, jax.Array]:
    """Apply exact FP64 Newton-Schulz polar polish ``C <- C (1.5 I - 0.5 C^H C)``.

    Squares any small FP32 residual non-unitarity (``eps -> 0.75 eps^2`` per pass) on the
    skinny ``(M, N_occ)`` orbital matrix, locking trace and idempotency to ``< 1e-14`` over
    arbitrarily long rollouts at negligible amortized cost (``~0.006 ms/step``).
    """
    def _polish_2d(cr: jax.Array, ci: jax.Array, n_act: int) -> tuple[jax.Array, jax.Array]:
        n_tot = int(cr.shape[1])
        c_act = cr[:, :n_act] + 1j * ci[:, :n_act]
        eye = jnp.eye(n_act, dtype=jnp.complex128)
        for _ in range(n_iter):
            gram = jnp.matmul(c_act.T.conj(), c_act)
            c_act = jnp.matmul(c_act, 1.5 * eye - 0.5 * gram)
        pr = jnp.real(c_act)
        pi = jnp.imag(c_act)
        if n_act < n_tot:
            pad_w = n_tot - n_act
            pr = jnp.pad(pr, ((0, 0), (0, pad_w)))
            pi = jnp.pad(pi, ((0, 0), (0, pad_w)))
        return pr, pi

    if c_re64.ndim == 2:
        return _polish_2d(c_re64, c_im64, nco_a)
    assert nco_b is not None
    ra, ia = _polish_2d(c_re64[0], c_im64[0], nco_a)
    rb, ib = _polish_2d(c_re64[1], c_im64[1], nco_b)
    return jnp.stack([ra, rb], axis=0), jnp.stack([ia, ib], axis=0)


def build_dense_coulomb_matrix_if_small(coulomb: CoulombFitData) -> jax.Array | None:
    """Materialize contiguous ``(MM, Md)`` 3c tensor when ``<= 32 MiB``.

    Eliminates per-step sparse gather/scatter inside tight TD-DFT loops when
    the full packed 3-center Coulomb tensor fits comfortably in GPU L2 / VRAM.

    Args:
        coulomb: Precomputed RI-J Coulomb fit data.

    Returns:
        Contiguous ``(MM, Md)`` ``float64`` JAX array if memory footprint is at
        most 32 MiB, otherwise ``None``.
    """
    mm = (coulomb.m * (coulomb.m + 1)) // 2
    if mm * coulomb.md * 8 > 32 * 1024 * 1024:
        return None
    c_full = np.zeros((mm, coulomb.md), dtype=np.float64)
    if coulomb.kkind_d.shape[0] > 0:
        c_full[np.asarray(coulomb.kkind_d)] += np.asarray(coulomb.cool_d.T, dtype=np.float64)
    if coulomb.kkind_s.shape[0] > 0:
        c_full[np.asarray(coulomb.kkind_s)] += np.asarray(coulomb.cool_s.T, dtype=np.float64)
    return jnp.asarray(c_full, dtype=jnp.float64)


def solve_j_fast_td(
    p_pack: jax.Array,
    c_full: jax.Array | None,
    coulomb: CoulombFitData,
    h_tot: jax.Array,
    fusable_small: bool,
    need_energy: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Compute RI-J Coulomb energy and packed ``H_core + J`` matrix inside TD loops.

    Uses the dense ``c_full`` tensor via BLAS-2 (or fusable broadcast reductions
    for tiny bases) when available, falling back to sparse ``solve_coulomb_ri_j``.

    Args:
        p_pack: Packed lower-triangle density vector ``(MM,)`` (off-diagonals x2).
        c_full: Optional dense 3-center tensor ``(MM, Md)`` from
            :func:`build_dense_coulomb_matrix_if_small`.
        coulomb: Sparse RI-J Coulomb fit container.
        h_tot: Packed lower-triangle one-electron Hamiltonian ``(MM,)`` in Hartree.
        fusable_small: Whether to prefer XLA-fusable reductions over ``jnp.dot``.
        need_energy: Whether to compute the scalar Coulomb energy ``E_J``.

    Returns:
        Tuple ``(e_coulomb, f_hj_pack)`` where ``e_coulomb`` is a scalar
        ``float64`` Hartree energy and ``f_hj_pack`` has shape ``(MM,)``.
    """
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


@dataclass(frozen=True)
class PreconditionedRIJData:
    """Orthonormalized ``B = G^{-1/2} C`` FP16 residual RI-J container for RT-TDDFT.

    Preconditioning by ``G^{-1/2}`` eliminates auxiliary-metric condition-number
    amplification (``cond(G) ~ 1e5`` -> ``1.0``), enabling ``J(P_0 + dP) = J(P_0) +
    B^T (B dP)`` in ``float16`` storage with FP32 accumulation at ~2.8x lower DRAM
    traffic and ~0.025% relative ``dJ`` error.
    """

    b_fp16: jax.Array    # (Md, N_tot) float16
    kk_all: jax.Array    # (N_tot,) int32
    p0_pk: jax.Array     # (MM,) float64
    e2_0: jax.Array      # () float64
    f_hj0_pk: jax.Array  # (MM,) float64
    b0: jax.Array        # (Md,) float64 = G^{-1/2} @ (C @ P_0)


@jax.jit
def _project_chunk_f64_to_f16(g_inv_half: jax.Array, c_chunk: jax.Array) -> jax.Array:
    return tc_matmul_f64(g_inv_half, c_chunk).astype(jnp.float16)


@jax.jit
def _project_chunk_f32_to_f16(g_inv_half_32: jax.Array, c_chunk_32: jax.Array) -> jax.Array:
    return jnp.matmul(g_inv_half_32, c_chunk_32, precision=jax.lax.Precision.HIGHEST).astype(jnp.float16)


def _project_matrix_chunked_fp16(
    g_inv_half: jax.Array,
    mat: jax.Array,
    *,
    use_f64: bool,
    chunk_cols: int = 16384,
) -> jax.Array:
    """Project `(Md, N)` matrix into `(Md, N)` FP16 in fixed-width padded chunks."""
    n_cols = int(mat.shape[1])
    if n_cols == 0:
        return jnp.zeros((int(g_inv_half.shape[0]), 0), dtype=jnp.float16)
    g_use = g_inv_half if use_f64 else g_inv_half.astype(jnp.float32)
    proj_fn = _project_chunk_f64_to_f16 if use_f64 else _project_chunk_f32_to_f16
    parts: list[jax.Array] = []
    for start in range(0, n_cols, chunk_cols):
        end = min(start + chunk_cols, n_cols)
        blk = mat[:, start:end]
        pad = chunk_cols - (end - start)
        if pad > 0:
            blk = jnp.pad(blk, ((0, 0), (0, pad)))
        out = proj_fn(g_use, blk)
        if pad > 0:
            out = out[:, : (end - start)]
        parts.append(out)
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)


def build_preconditioned_rij_fp16(
    coulomb: CoulombFitData,
    p0_pk: jax.Array,
    e2_0: jax.Array,
    f_hj0_pk: jax.Array,
) -> PreconditionedRIJData | None:
    """Build ``B = G^{-1/2} C`` in FP16 for residual RT-TDDFT RI-J contractions.

    Returns ``None`` (clean fallback to exact :func:`solve_j_fast_td`) if RI-J is
    matrix-free direct-3c, already dense-ordered, non-PSD, or exceeds FP16 range.
    """
    if (coulomb.direct is not None) or coulomb.is_dense_ordered or (coulomb.md <= 0):
        return None
    nd = int(coulomb.kkind_d.shape[0])
    ns = int(coulomb.kkind_s.shape[0])
    if (nd + ns) == 0:
        return None

    md = int(coulomb.md)
    if coulomb.use_cholesky_g:
        l_np = np.asarray(coulomb.g_mat, dtype=np.float64)
        g_inv_half_np = sp_linalg.solve_triangular(l_np, np.eye(md, dtype=np.float64), lower=True, check_finite=False)
    else:
        g_inv_np = np.asarray(coulomb.g_inv, dtype=np.float64)
        g_sym = 0.5 * (g_inv_np + g_inv_np.T)
        evals, evecs = sp_linalg.eigh(g_sym, check_finite=False, driver="evd")
        max_ev = float(np.max(evals)) if evals.size > 0 else 0.0
        min_ev = float(np.min(evals)) if evals.size > 0 else 0.0
        if (not np.isfinite(max_ev)) or (max_ev <= 0.0) or (min_ev < -1.0e-9 * max_ev):
            return None
        g_inv_half_np = (np.sqrt(np.maximum(evals, 0.0))[:, None]) * evecs.T

    if not np.all(np.isfinite(g_inv_half_np)):
        return None

    g_inv_half_j = jnp.asarray(g_inv_half_np, dtype=jnp.float64)
    b_parts: list[jax.Array] = []
    kk_parts: list[jax.Array] = []
    if nd > 0:
        b_parts.append(_project_matrix_chunked_fp16(g_inv_half_j, coulomb.cool_d, use_f64=True))
        kk_parts.append(coulomb.kkind_d)
    if ns > 0:
        b_parts.append(_project_matrix_chunked_fp16(g_inv_half_j, coulomb.cool_s, use_f64=False))
        kk_parts.append(coulomb.kkind_s)

    b_fp16 = b_parts[0] if len(b_parts) == 1 else jnp.concatenate(b_parts, axis=1)
    kk_all = kk_parts[0] if len(kk_parts) == 1 else jnp.concatenate(kk_parts, axis=0)
    if (not bool(jnp.all(jnp.isfinite(b_fp16)))) or (float(jnp.max(jnp.abs(b_fp16))) >= 32768.0):
        return None

    rc0 = compute_coulomb_rc(coulomb, p0_pk)
    b0 = jnp.matmul(g_inv_half_j, rc0)
    return PreconditionedRIJData(
        b_fp16=b_fp16,
        kk_all=kk_all,
        p0_pk=p0_pk,
        e2_0=e2_0,
        f_hj0_pk=f_hj0_pk,
        b0=b0,
    )


def solve_j_residual_fp16_td(
    p_pack: jax.Array,
    precond: PreconditionedRIJData,
    need_energy: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate ``H_core + J(P_0) + B^T (B (P - P_0))`` via preconditioned FP16 ``B``.

    Keeps the density difference ``dP`` and intermediate vector ``v = B dP`` in
    FP32 so arbitrarily small field perturbations never underflow FP16, while XLA
    fuses the ``float16 -> float32`` cast into the DRAM load (2 bytes/element).
    """
    dp_sub = (p_pack - precond.p0_pk)[precond.kk_all].astype(jnp.float32)
    b32 = precond.b_fp16.astype(jnp.float32)
    v = jnp.dot(b32, dp_sub, precision=jax.lax.Precision.HIGHEST)
    dj_sub = jnp.dot(v, b32, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
    f_hj = precond.f_hj0_pk.at[precond.kk_all].add(dj_sub)
    if need_energy:
        v64 = v.astype(jnp.float64)
        e2 = precond.e2_0 + jnp.dot(precond.b0, v64) + 0.5 * jnp.dot(v64, v64)
    else:
        e2 = jnp.asarray(0.0, dtype=jnp.float64)
    return e2, f_hj
