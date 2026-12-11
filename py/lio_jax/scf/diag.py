"""AO/ON orthogonalizers, metric purification, Fock diagonalization, and density-build kernels."""

from __future__ import annotations

from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg as sp_linalg

from lio_jax.backends.tc_linalg import tc_matmul_f64
from lio_jax.scf.types import GPU_EIGH_M_CROSSOVER

__all__ = [
    "build_orthogonalizer",
    "build_orthogonalizer_cpu",
    "build_orthogonalizer_gpu",
    "diag_fock_on_gpu",
    "diag_fock_on_gpu_f32",
    "diag_fock_open_gpu",
    "diag_fock_open_gpu_f32",
    "fock_ao_to_on_anchored_f64",
    "fock_build_closed_gpu",
    "fock_build_open_gpu",
    "moc_basechange_gpu",
    "pack_density_and_diff_gpu",
    "pack_density_and_diff_impl",
    "post_diag_closed_gpu",
    "post_diag_open_gpu",
    "post_diag_spin_impl",
    "purify_density_in_metric",
    "unpack_op_impl",
]


@partial(jax.jit, static_argnames=("use_lowdin",))
def build_orthogonalizer_gpu(s_mat: jax.Array, use_lowdin: bool = False) -> tuple[jax.Array, jax.Array]:
    """Deterministic GPU `(X, Y)` orthogonalizer invariant to host `OMP_NUM_THREADS`."""
    s_sym = 0.5 * (s_mat + s_mat.T)
    if use_lowdin:
        evals, evecs = jnp.linalg.eigh(s_sym)
        sigma = jnp.sqrt(jnp.maximum(evals, 1.0e-30))
        x_mat = jnp.matmul(evecs / sigma[None, :], evecs.T)
        y_mat = jnp.matmul(evecs * sigma[None, :], evecs.T)
    else:
        l_chol = jnp.linalg.cholesky(s_sym)
        eye = jnp.eye(s_mat.shape[0], dtype=jnp.float64)
        x_mat = jax.scipy.linalg.solve_triangular(l_chol, eye, lower=True).T
        y_mat = l_chol
    x_mat = jnp.where(jnp.abs(x_mat) < 1.0e-10, 0.0, x_mat)
    y_mat = jnp.where(jnp.abs(y_mat) < 1.0e-10, 0.0, y_mat)
    return x_mat, y_mat


def build_orthogonalizer_cpu(
    s_mat: np.ndarray,
    use_lowdin: bool = False,
    *,
    t_c2s: np.ndarray | None = None,
    s_eval_cut: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast LAPACK Cholesky / `dsyevd` orthogonalizer with optional spherical `5d/7f` & linear-dependence pruning."""
    s_sym = 0.5 * (s_mat + s_mat.T)
    if t_c2s is not None:
        s_sph = t_c2s.T @ s_sym @ t_c2s
        s_sph = 0.5 * (s_sph + s_sph.T)
        evals, evecs = sp_linalg.eigh(s_sph, check_finite=False, driver="evd")
        keep = evals > float(s_eval_cut)
        if not np.any(keep):
            keep = evals > 1.0e-12
        x_sph = evecs[:, keep] / np.sqrt(evals[keep])[None, :]
        x_mat = t_c2s @ x_sph
        y_mat = s_sym @ x_mat
        x_mat[np.abs(x_mat) < 1.0e-12] = 0.0
        y_mat[np.abs(y_mat) < 1.0e-12] = 0.0
        return x_mat, y_mat

    if use_lowdin:
        evals, evecs = sp_linalg.eigh(s_sym, check_finite=False, driver="evd")
        if s_eval_cut > 0.0 and float(evals[0]) <= float(s_eval_cut):
            keep = evals > float(s_eval_cut)
            x_mat = evecs[:, keep] / np.sqrt(evals[keep])[None, :]
            y_mat = s_sym @ x_mat
        else:
            sigma = np.sqrt(np.maximum(evals, 1.0e-30))
            x_mat = (evecs / sigma[None, :]) @ evecs.T
            y_mat = (evecs * sigma[None, :]) @ evecs.T
    else:
        use_canon = False
        try:
            l_chol = sp_linalg.cholesky(s_sym, lower=True, check_finite=False)
            min_l2 = float(np.min(np.diag(l_chol))) ** 2
            if s_eval_cut > 0.0 and min_l2 <= 10.0 * float(s_eval_cut):
                evals, evecs = sp_linalg.eigh(s_sym, check_finite=False, driver="evd")
                if float(evals[0]) <= float(s_eval_cut):
                    use_canon = True
                    keep = evals > float(s_eval_cut)
                    x_mat = evecs[:, keep] / np.sqrt(evals[keep])[None, :]
                    y_mat = s_sym @ x_mat
        except np.linalg.LinAlgError:
            use_canon = True
            evals, evecs = sp_linalg.eigh(s_sym, check_finite=False, driver="evd")
            keep = evals > max(float(s_eval_cut), 1.0e-10)
            x_mat = evecs[:, keep] / np.sqrt(evals[keep])[None, :]
            y_mat = s_sym @ x_mat
        if not use_canon:
            eye = np.eye(s_mat.shape[0], dtype=np.float64)
            x_mat = sp_linalg.solve_triangular(l_chol, eye, lower=True, check_finite=False).T
            y_mat = l_chol
    x_mat[np.abs(x_mat) < 1.0e-10] = 0.0
    y_mat[np.abs(y_mat) < 1.0e-10] = 0.0
    return x_mat, y_mat


def build_orthogonalizer(
    s_mat: np.ndarray,
    use_lowdin: bool = False,
    *,
    t_c2s: np.ndarray | None = None,
    s_eval_cut: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray]:
    if t_c2s is not None or s_mat.shape[0] < GPU_EIGH_M_CROSSOVER:
        return build_orthogonalizer_cpu(s_mat, use_lowdin=use_lowdin, t_c2s=t_c2s, s_eval_cut=s_eval_cut)
    x_j, y_j = build_orthogonalizer_gpu(jnp.asarray(s_mat, dtype=jnp.float64), use_lowdin=use_lowdin)
    return np.asarray(x_j), np.asarray(y_j)


# ---------------------------------------------------------------------------
# Modular GPU Kernels Mapped 1-to-1 to LIO SCF Timer Sections
# ---------------------------------------------------------------------------

@jax.jit
def diag_fock_on_gpu(f_on: jax.Array) -> tuple[jax.Array, jax.Array]:
    f_sym = 0.5 * (f_on + f_on.T)
    return jnp.linalg.eigh(f_sym)


@jax.jit
def diag_fock_on_gpu_f32(f_on: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Coarse-SCF FP32 `eigh` (~3.7x faster on RTX 3080 Ti) promoted back to FP64."""
    f_sym = (0.5 * (f_on + f_on.T)).astype(jnp.float32)
    evals, evecs = jnp.linalg.eigh(f_sym)
    return evals.astype(jnp.float64), evecs.astype(jnp.float64)


@jax.jit
def diag_fock_open_gpu(
    f_on_a: jax.Array, f_on_b: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    ea, ca = jnp.linalg.eigh(0.5 * (f_on_a + f_on_a.T))
    eb, cb = jnp.linalg.eigh(0.5 * (f_on_b + f_on_b.T))
    return ea, ca, eb, cb


@jax.jit
def diag_fock_open_gpu_f32(
    f_on_a: jax.Array, f_on_b: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Coarse-SCF open-shell FP32 sequential `eigh` fused into one XLA executable."""
    ea, ca = jnp.linalg.eigh((0.5 * (f_on_a + f_on_a.T)).astype(jnp.float32))
    eb, cb = jnp.linalg.eigh((0.5 * (f_on_b + f_on_b.T)).astype(jnp.float32))
    return (
        ea.astype(jnp.float64),
        ca.astype(jnp.float64),
        eb.astype(jnp.float64),
        cb.astype(jnp.float64),
    )


@jax.jit
def moc_basechange_gpu(x_mat: jax.Array, c_on: jax.Array) -> jax.Array:

    c_ao = tc_matmul_f64(x_mat, c_on)
    signs = jnp.where(c_ao[0, :] < 0.0, -1.0, 1.0)
    return c_ao * signs[None, :]


@jax.jit
def pack_density_and_diff_gpu(
    rho_tot_new: jax.Array,
    p_tot_old_packed: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    return pack_density_and_diff_impl(rho_tot_new, p_tot_old_packed, iu, ju)


def unpack_op_impl(vec: jax.Array, iu: jax.Array, ju: jax.Array, m: int) -> jax.Array:
    mat = jnp.zeros((m, m), dtype=jnp.float64)
    mat = mat.at[ju, iu].set(vec)
    mat = mat.at[iu, ju].set(vec)
    return mat


def pack_density_and_diff_impl(
    rho_tot_new: jax.Array,
    p_tot_old_packed: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    m = rho_tot_new.shape[0]
    doubled = rho_tot_new * 2.0
    doubled = doubled.at[jnp.diag_indices(m)].set(jnp.diag(rho_tot_new))
    p_new_packed = doubled[ju, iu]
    delta = p_new_packed - p_tot_old_packed
    rho_diff = jnp.sqrt(2.0 * jnp.dot(delta, delta)) / float(m)
    return p_new_packed, rho_diff


def post_diag_spin_impl(
    x_mat: jax.Array,
    c_on: jax.Array,
    nco: int,
    occ_f: float,
    use_f32: bool = False,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array]:
    m = x_mat.shape[0]
    if nco <= 0:
        return None, None, jnp.zeros((m, m), dtype=jnp.float64)
    c_on_occ = c_on[:, :nco]
    if use_f32:
        mo_occ32 = jnp.matmul(
            x_mat.astype(jnp.float32),
            c_on_occ.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        signs32 = jnp.where(mo_occ32[0, :] < 0.0, jnp.float32(-1.0), jnp.float32(1.0))
        mo_occ32 = mo_occ32 * signs32[None, :]
        rho_new = (jnp.float32(occ_f) * jnp.matmul(mo_occ32, mo_occ32.T, precision=jax.lax.Precision.HIGHEST)).astype(jnp.float64)
        mo_occ = mo_occ32.astype(jnp.float64)
    else:

        mo_occ = tc_matmul_f64(x_mat, c_on_occ)
        signs = jnp.where(mo_occ[0, :] < 0.0, -1.0, 1.0)
        mo_occ = mo_occ * signs[None, :]
        rho_new = occ_f * tc_matmul_f64(mo_occ, mo_occ.T)
    next_mo_occ = math.sqrt(occ_f) * mo_occ if occ_f != 1.0 else mo_occ
    return c_on_occ, next_mo_occ, rho_new


@partial(jax.jit, static_argnames=("m",))
def fock_build_closed_gpu(
    f_hj_packed: jax.Array,
    p_tot: jax.Array,
    h_tot: jax.Array,
    v_xc_a: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
    m: int,
    v_bias_a: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    e1 = jnp.dot(p_tot, h_tot)
    f_ao = unpack_op_impl(f_hj_packed, iu, ju, m) + v_xc_a
    if v_bias_a is not None:
        f_ao = f_ao + v_bias_a
    return e1, f_ao


@partial(jax.jit, static_argnames=("m",))
def fock_build_open_gpu(
    f_hj_packed: jax.Array,
    p_tot: jax.Array,
    h_tot: jax.Array,
    v_xc_a: jax.Array,
    v_xc_b: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
    m: int,
    v_bias_a: jax.Array | None = None,
    v_bias_b: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    e1 = jnp.dot(p_tot, h_tot)
    f_hj = unpack_op_impl(f_hj_packed, iu, ju, m)
    f_ao_a = f_hj + v_xc_a
    f_ao_b = f_hj + v_xc_b
    if v_bias_a is not None:
        f_ao_a = f_ao_a + v_bias_a
    if v_bias_b is not None:
        f_ao_b = f_ao_b + v_bias_b
    return e1, f_ao_a, f_ao_b


@partial(jax.jit, static_argnames=("nco", "occ_f", "use_f32"))
def post_diag_closed_gpu(
    x_mat: jax.Array,
    c_on_a: jax.Array,
    eorbs_a: jax.Array,
    p_tot_old: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
    nco: int,
    occ_f: float,
    use_f32: bool = False,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array, jax.Array, jax.Array]:
    m = x_mat.shape[0]
    c_on_occ_a, next_mo_occ_a, rho_a_new = post_diag_spin_impl(x_mat, c_on_a, nco, occ_f, use_f32=use_f32)
    p_tot_new, rho_diff = pack_density_and_diff_impl(rho_a_new, p_tot_old, iu, ju)
    hl_gap = (
        jnp.abs(eorbs_a[nco] - eorbs_a[nco - 1])
        if 0 < nco < m
        else jnp.asarray(10.0, dtype=jnp.float64)
    )
    return c_on_occ_a, next_mo_occ_a, rho_a_new, p_tot_new, jnp.stack([rho_diff, hl_gap])


@partial(jax.jit, static_argnames=("nco", "nco_b", "use_f32"))
def post_diag_open_gpu(
    x_mat: jax.Array,
    c_on_a: jax.Array,
    c_on_b: jax.Array,
    eorbs_a: jax.Array,
    eorbs_b: jax.Array,
    p_tot_old: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
    nco: int,
    nco_b: int,
    use_f32: bool = False,
) -> tuple[
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    m = x_mat.shape[0]
    c_on_occ_a, next_mo_occ_a, rho_a_new = post_diag_spin_impl(x_mat, c_on_a, nco, 1.0, use_f32=use_f32)
    c_on_occ_b, next_mo_occ_b, rho_b_new = post_diag_spin_impl(x_mat, c_on_b, nco_b, 1.0, use_f32=use_f32)
    p_tot_new, rho_diff = pack_density_and_diff_impl(rho_a_new + rho_b_new, p_tot_old, iu, ju)
    if 0 < nco < m and 0 < nco_b < m:
        hl_gap = jnp.abs(
            jnp.minimum(eorbs_a[nco], eorbs_b[nco_b])
            - jnp.maximum(eorbs_a[nco - 1], eorbs_b[nco_b - 1])
        )
    else:
        hl_gap = jnp.asarray(10.0, dtype=jnp.float64)
    return (
        c_on_occ_a,
        c_on_occ_b,
        next_mo_occ_a,
        next_mo_occ_b,
        rho_a_new,
        rho_b_new,
        p_tot_new,
        jnp.stack([rho_diff, hl_gap]),
    )


def purify_density_in_metric(
    rho_in: np.ndarray,
    x_mat_np: np.ndarray,
    y_mat_np: np.ndarray,
    nco: int,
    occ_factor: float,
    *,
    is_ps: bool = False,
) -> np.ndarray:
    """Project an extrapolated BOMD density (or covariant `Q = P S`) into the new overlap metric
    and apply guarded McWeeny orthogonal purification (`P_on <- 3 P_on^2 - 2 P_on^3`).

    Preserves `Tr(P S) = occ_factor * nco` to machine precision when `is_ps=True` and leaves
    non-idempotent guesses (e.g. broken-symmetry spin-flipped initial densities) untouched.
    """
    arr = np.asarray(rho_in, dtype=np.float64)
    if nco <= 0:
        return np.zeros_like(arr)
    inv_occ = 1.0 / float(occ_factor)
    if is_ps:
        # Q = P S => Y^T Q X = Y^T P (S X) = Y^T P Y = occ * P_on (exact trace preservation!)
        yx = y_mat_np.T @ arr @ x_mat_np
        p_on = (0.5 * inv_occ) * (yx + yx.T)
    else:
        rho_sym = 0.5 * (arr + arr.T)
        p_on = inv_occ * (y_mat_np.T @ rho_sym @ y_mat_np)
        p_on = 0.5 * (p_on + p_on.T)

    # Safety guard: only purify guesses already inside McWeeny's quadratic convergence basin
    # (prevents perturbing non-idempotent BS-DFT / fractional-occupation guesses).
    p2 = p_on @ p_on
    idemp_err = float(np.max(np.abs(p2 - p_on)))
    tr_err = abs(float(np.trace(p_on)) - float(nco))
    if not (np.isfinite(idemp_err) and np.isfinite(tr_err) and idemp_err < 0.25 and tr_err < 0.25):
        if is_ps:
            rho_proj = float(occ_factor) * (x_mat_np @ p_on @ x_mat_np.T)
            return 0.5 * (rho_proj + rho_proj.T)
        return 0.5 * (arr + arr.T)

    # 4 McWeeny steps drive idempotency defect ~1e-2 -> ~1e-16 quadratically
    for _ in range(4):
        if idemp_err < 1.0e-12:
            break
        p_on = 3.0 * p2 - 2.0 * (p2 @ p_on)
        p_on = 0.5 * (p_on + p_on.T)
        p2 = p_on @ p_on
        idemp_err = float(np.max(np.abs(p2 - p_on)))

    rho_pur = float(occ_factor) * (x_mat_np @ p_on @ x_mat_np.T)
    return 0.5 * (rho_pur + rho_pur.T)


def fock_ao_to_on_anchored_f64(
    f_ao: jax.Array,
    x_mat: jax.Array,
    f_ao_anchor: jax.Array,
    f_on_anchor: jax.Array,
    max_df_exact: float = 5.0e-2,
) -> tuple[jax.Array, jax.Array]:
    """Compute `F_on = F_on_anchor + X^T (F_ao - F_ao_anchor) X` via FP32 residual GEMM (~13x faster).

    Automatically falls back to exact FP64 inside XLA whenever `max|F_ao - F_ao_anchor| > max_df_exact`.
    Returns `(f_on, df_max)` where `f_on` is symmetrized FP64.
    """
    df_ao = f_ao - f_ao_anchor
    df_max = jnp.max(jnp.abs(df_ao))

    def _fast_f32(_: None) -> jax.Array:
        x32 = x_mat.astype(jnp.float32)
        df32 = df_ao.astype(jnp.float32)
        df_on32 = jnp.matmul(
            x32.T,
            jnp.matmul(df32, x32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        )
        f_on = f_on_anchor + df_on32.astype(jnp.float64)
        return 0.5 * (f_on + f_on.T)

    def _exact_f64(_: None) -> jax.Array:
        f_on = tc_matmul_f64(x_mat.T, tc_matmul_f64(f_ao, x_mat))
        return 0.5 * (f_on + f_on.T)

    f_on = jax.lax.cond(df_max <= max_df_exact, _fast_f32, _exact_f64, None)
    return f_on, df_max
