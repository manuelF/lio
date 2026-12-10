"""Geometric Direct Minimization (L-BFGS orbital rotation SOSCF) GPU kernels."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "gdm_fock_to_on_gpu",
    "gdm_eval_grad_diag_gpu",
    "gdm_orthonormalize_gpu",
    "gdm_fock_and_grad_closed_gpu",
    "gdm_fock_and_grad_open_gpu",
    "gdm_pseudo_canon_fast_gpu",
    "gdm_pseudo_canon_gpu",
    "gdm_geodesic_rotate_gpu",
    "gdm_geodesic_rotate_open_gpu",
    "gdm_pair_dot",
    "gdm_lbfgs_direction",
]


@jax.jit
def gdm_fock_to_on_gpu(f_ao: jax.Array, x_mat: jax.Array) -> jax.Array:
    """Transform AO Fock matrix `f_ao` to orthonormal basis `F_on = X^T F X` in exact FP64."""
    f_on = jnp.matmul(
        x_mat.T,
        jnp.matmul(f_ao, x_mat, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    return 0.5 * (f_on + f_on.T)


@jax.jit
def gdm_eval_grad_diag_gpu(
    c_occ: jax.Array,
    c_virt: jax.Array,
    f_on: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Zero-eigh GDM gradient & diagonal orbital energies `(f_ov, eps_o, eps_v)` in exact FP64 (< 0.4 ms!)."""
    fc_o = jnp.matmul(f_on, c_occ, precision=jax.lax.Precision.HIGHEST)
    fc_v = jnp.matmul(f_on, c_virt, precision=jax.lax.Precision.HIGHEST)
    eps_o = jnp.sum(c_occ * fc_o, axis=0)
    eps_v = jnp.sum(c_virt * fc_v, axis=0)
    f_ov = jnp.matmul(c_occ.T, fc_v, precision=jax.lax.Precision.HIGHEST)
    return f_ov, eps_o, eps_v


@jax.jit
def gdm_orthonormalize_gpu(c_on: jax.Array) -> jax.Array:
    """Exact FP64 column orthonormalization preserving occupied subspace span (fixes FP32-eigh entry)."""
    q_mat, _ = jnp.linalg.qr(c_on.astype(jnp.float64))
    return q_mat


@jax.jit
def gdm_fock_and_grad_closed_gpu(
    f_ao: jax.Array,
    c_occ: jax.Array,
    c_virt: jax.Array,
    x_mat: jax.Array,
    occ_f: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-dispatch GDM Fock transform + exact commutator + Grassmann gradient (skips DIIS ring)."""
    m = f_ao.shape[0]
    f_on = jnp.matmul(
        x_mat.T,
        jnp.matmul(f_ao, x_mat, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    f_on = 0.5 * (f_on + f_on.T)
    fc_o = jnp.matmul(f_on, c_occ, precision=jax.lax.Precision.HIGHEST)
    fc_v = jnp.matmul(f_on, c_virt, precision=jax.lax.Precision.HIGHEST)
    eps_o = jnp.sum(c_occ * fc_o, axis=0)
    eps_v = jnp.sum(c_virt * fc_v, axis=0)
    f_ov = jnp.matmul(c_occ.T, fc_v, precision=jax.lax.Precision.HIGHEST)
    fp = occ_f * jnp.matmul(fc_o, c_occ.T, precision=jax.lax.Precision.HIGHEST)
    comm = fp - fp.T
    comm = comm.at[jnp.diag_indices(m)].set(0.0)
    max_e = jnp.max(jnp.abs(comm))
    avg_e = jnp.sqrt(jnp.sum(comm * comm) / float(m))
    return f_on, f_ov, eps_o, eps_v, jnp.stack([e1_j, e2_j, exc_j, max_e, avg_e])


@jax.jit
def gdm_fock_and_grad_open_gpu(
    f_ao_a: jax.Array,
    f_ao_b: jax.Array,
    c_occ_a: jax.Array,
    c_virt_a: jax.Array,
    c_occ_b: jax.Array,
    c_virt_b: jax.Array,
    x_mat: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
) -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
    jax.Array, jax.Array, jax.Array, jax.Array,
]:
    """Single-dispatch open-shell GDM Fock transform + exact commutator + Grassmann gradient."""
    m = f_ao_a.shape[0]
    f_on_a = jnp.matmul(
        x_mat.T,
        jnp.matmul(f_ao_a, x_mat, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    f_on_a = 0.5 * (f_on_a + f_on_a.T)
    fc_oa = jnp.matmul(f_on_a, c_occ_a, precision=jax.lax.Precision.HIGHEST)
    fc_va = jnp.matmul(f_on_a, c_virt_a, precision=jax.lax.Precision.HIGHEST)
    eps_oa = jnp.sum(c_occ_a * fc_oa, axis=0)
    eps_va = jnp.sum(c_virt_a * fc_va, axis=0)
    f_ov_a = jnp.matmul(c_occ_a.T, fc_va, precision=jax.lax.Precision.HIGHEST)
    fp_a = jnp.matmul(fc_oa, c_occ_a.T, precision=jax.lax.Precision.HIGHEST)
    comm_a = fp_a - fp_a.T
    comm_a = comm_a.at[jnp.diag_indices(m)].set(0.0)
    max_a = jnp.max(jnp.abs(comm_a))
    avg_a = jnp.sqrt(jnp.sum(comm_a * comm_a) / float(m))

    f_on_b = jnp.matmul(
        x_mat.T,
        jnp.matmul(f_ao_b, x_mat, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    f_on_b = 0.5 * (f_on_b + f_on_b.T)
    fc_ob = jnp.matmul(f_on_b, c_occ_b, precision=jax.lax.Precision.HIGHEST)
    fc_vb = jnp.matmul(f_on_b, c_virt_b, precision=jax.lax.Precision.HIGHEST)
    eps_ob = jnp.sum(c_occ_b * fc_ob, axis=0)
    eps_vb = jnp.sum(c_virt_b * fc_vb, axis=0)
    f_ov_b = jnp.matmul(c_occ_b.T, fc_vb, precision=jax.lax.Precision.HIGHEST)
    fp_b = jnp.matmul(fc_ob, c_occ_b.T, precision=jax.lax.Precision.HIGHEST)
    comm_b = fp_b - fp_b.T
    comm_b = comm_b.at[jnp.diag_indices(m)].set(0.0)
    max_b = jnp.max(jnp.abs(comm_b))
    avg_b = jnp.sqrt(jnp.sum(comm_b * comm_b) / float(m))

    host_pack = jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a, max_b, avg_b])
    return f_on_a, f_ov_a, eps_oa, eps_va, f_on_b, f_ov_b, eps_ob, eps_vb, host_pack


@jax.jit
def gdm_pseudo_canon_fast_gpu(
    c_occ: jax.Array,
    c_virt: jax.Array,
    f_on: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fast exact-unitary pseudo-canonicalization (~9 ms vs 85 ms for large virtual blocks).

    Uses FP64 `eigh(f_oo)` and FP32 `eigh(f_vv)` followed by 2 FP64 Newton-Schulz orthogonalization
    sweeps so `W_v^T W_v = I` to machine precision (~1e-15) and exact FP64 diagonal orbital energies.
    """
    fc_o = jnp.matmul(f_on, c_occ, precision=jax.lax.Precision.HIGHEST)
    f_oo = jnp.matmul(c_occ.T, fc_o, precision=jax.lax.Precision.HIGHEST)
    f_oo = 0.5 * (f_oo + f_oo.T)
    eps_o, w_o = jnp.linalg.eigh(f_oo)

    fc_v = jnp.matmul(f_on, c_virt, precision=jax.lax.Precision.HIGHEST)
    f_vv = jnp.matmul(c_virt.T, fc_v, precision=jax.lax.Precision.HIGHEST)
    f_vv = 0.5 * (f_vv + f_vv.T)
    nv = c_virt.shape[1]
    if nv > 128:
        _, w_v32 = jnp.linalg.eigh(f_vv.astype(jnp.float32))
        w_v = w_v32.astype(jnp.float64)
        eye_v = jnp.eye(nv, dtype=jnp.float64)
        for _ in range(2):
            wt_w = jnp.matmul(w_v.T, w_v, precision=jax.lax.Precision.HIGHEST)
            w_v = 0.5 * jnp.matmul(w_v, 3.0 * eye_v - wt_w, precision=jax.lax.Precision.HIGHEST)
        c_virt_pc = jnp.matmul(c_virt, w_v, precision=jax.lax.Precision.HIGHEST)
        fc_v_pc = jnp.matmul(fc_v, w_v, precision=jax.lax.Precision.HIGHEST)
        eps_v = jnp.sum(c_virt_pc * fc_v_pc, axis=0)
    else:
        eps_v, w_v = jnp.linalg.eigh(f_vv)
        c_virt_pc = jnp.matmul(c_virt, w_v, precision=jax.lax.Precision.HIGHEST)
        fc_v_pc = jnp.matmul(fc_v, w_v, precision=jax.lax.Precision.HIGHEST)

    c_occ_pc = jnp.matmul(c_occ, w_o, precision=jax.lax.Precision.HIGHEST)
    f_ov_pc = jnp.matmul(c_occ_pc.T, fc_v_pc, precision=jax.lax.Precision.HIGHEST)
    return c_occ_pc, c_virt_pc, eps_o, eps_v, f_ov_pc


@jax.jit
def gdm_pseudo_canon_gpu(
    c_occ: jax.Array,
    c_virt: jax.Array,
    f_on: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pseudo-canonicalize occupied & virtual subspaces in `f_on` (Van Voorhis & Head-Gordon 2002)."""
    fc_o = jnp.matmul(f_on, c_occ, precision=jax.lax.Precision.HIGHEST)
    f_oo = jnp.matmul(c_occ.T, fc_o, precision=jax.lax.Precision.HIGHEST)
    f_oo = 0.5 * (f_oo + f_oo.T)
    eps_o, w_o = jnp.linalg.eigh(f_oo)

    fc_v = jnp.matmul(f_on, c_virt, precision=jax.lax.Precision.HIGHEST)
    f_vv = jnp.matmul(c_virt.T, fc_v, precision=jax.lax.Precision.HIGHEST)
    f_vv = 0.5 * (f_vv + f_vv.T)
    eps_v, w_v = jnp.linalg.eigh(f_vv)

    c_occ_pc = jnp.matmul(c_occ, w_o, precision=jax.lax.Precision.HIGHEST)
    c_virt_pc = jnp.matmul(c_virt, w_v, precision=jax.lax.Precision.HIGHEST)
    f_ov_raw = jnp.matmul(c_occ.T, fc_v, precision=jax.lax.Precision.HIGHEST)
    f_ov_pc = jnp.matmul(
        w_o.T,
        jnp.matmul(f_ov_raw, w_v, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    return c_occ_pc, c_virt_pc, eps_o, eps_v, f_ov_pc, w_o, w_v


@jax.jit
def gdm_geodesic_rotate_gpu(
    c_occ: jax.Array,
    c_virt: jax.Array,
    delta: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact unitary Grassmann geodesic `C_new = C @ exp([[0, -D], [D^T, 0]])` via compact Gram `eigh`.

    Avoids slow GPU FP64 `svd` (~67 ms -> ~6 ms, 11x faster) by diagonalizing the smaller Gram matrix
    `D D^T` (`n_occ x n_occ`) or `D^T D` (`n_virt x n_virt`), with smooth Taylor branches near `sigma = 0`.
    Preserves exact orthonormality to machine precision (~1e-15).
    """
    if c_occ.shape[1] <= c_virt.shape[1]:
        gram = jnp.matmul(delta, delta.T, precision=jax.lax.Precision.HIGHEST)
        gram = 0.5 * (gram + gram.T)
        lam, u = jnp.linalg.eigh(gram)
        lam = jnp.maximum(lam, 0.0)
        s = jnp.sqrt(lam)
        small = lam < 1.0e-8
        phi1 = jnp.where(small, 1.0 - lam / 6.0 + (lam * lam) / 120.0, jnp.sin(s) / jnp.where(small, 1.0, s))
        phi2 = jnp.where(small, -0.5 + lam / 24.0 - (lam * lam) / 720.0, (jnp.cos(s) - 1.0) / jnp.where(small, 1.0, lam))
        cos_m1 = jnp.cos(s) - 1.0
        ut_d = jnp.matmul(u.T, delta, precision=jax.lax.Precision.HIGHEST)
        a_o = jnp.matmul(c_occ, u, precision=jax.lax.Precision.HIGHEST)
        b_v = jnp.matmul(c_virt, ut_d.T, precision=jax.lax.Precision.HIGHEST)
        c_occ_new = c_occ + jnp.matmul(
            a_o * cos_m1[None, :] + b_v * phi1[None, :],
            u.T,
            precision=jax.lax.Precision.HIGHEST,
        )
        c_virt_new = c_virt + jnp.matmul(
            b_v * phi2[None, :] - a_o * phi1[None, :],
            ut_d,
            precision=jax.lax.Precision.HIGHEST,
        )
        return c_occ_new, c_virt_new

    gram = jnp.matmul(delta.T, delta, precision=jax.lax.Precision.HIGHEST)
    gram = 0.5 * (gram + gram.T)
    lam, v = jnp.linalg.eigh(gram)
    lam = jnp.maximum(lam, 0.0)
    s = jnp.sqrt(lam)
    small = lam < 1.0e-8
    phi1 = jnp.where(small, 1.0 - lam / 6.0 + (lam * lam) / 120.0, jnp.sin(s) / jnp.where(small, 1.0, s))
    phi2 = jnp.where(small, -0.5 + lam / 24.0 - (lam * lam) / 720.0, (jnp.cos(s) - 1.0) / jnp.where(small, 1.0, lam))
    cos_m1 = jnp.cos(s) - 1.0
    d_v = jnp.matmul(delta, v, precision=jax.lax.Precision.HIGHEST)
    a_v = jnp.matmul(c_virt, v, precision=jax.lax.Precision.HIGHEST)
    b_o = jnp.matmul(c_occ, d_v, precision=jax.lax.Precision.HIGHEST)
    c_occ_new = c_occ + jnp.matmul(
        b_o * phi2[None, :] + a_v * phi1[None, :],
        d_v.T,
        precision=jax.lax.Precision.HIGHEST,
    )
    c_virt_new = c_virt + jnp.matmul(
        a_v * cos_m1[None, :] - b_o * phi1[None, :],
        v.T,
        precision=jax.lax.Precision.HIGHEST,
    )
    return c_occ_new, c_virt_new


@jax.jit
def gdm_geodesic_rotate_open_gpu(
    c_occ_a: jax.Array,
    c_virt_a: jax.Array,
    delta_a: jax.Array,
    c_occ_b: jax.Array,
    c_virt_b: jax.Array,
    delta_b: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-dispatch open-shell Grassmann geodesic update."""
    co_a, cv_a = gdm_geodesic_rotate_gpu(c_occ_a, c_virt_a, delta_a)
    co_b, cv_b = gdm_geodesic_rotate_gpu(c_occ_b, c_virt_b, delta_b)
    return co_a, cv_a, co_b, cv_b


def gdm_pair_dot(
    a: tuple[np.ndarray, np.ndarray | None],
    b: tuple[np.ndarray, np.ndarray | None],
) -> float:
    val = float(np.dot(a[0].ravel(), b[0].ravel()))
    if a[1] is not None and b[1] is not None:
        val += float(np.dot(a[1].ravel(), b[1].ravel()))
    return val


def gdm_lbfgs_direction(
    g_cur: tuple[np.ndarray, np.ndarray | None],
    h_diag: tuple[np.ndarray, np.ndarray | None],
    s_hist: list[tuple[np.ndarray, np.ndarray | None]],
    y_hist: list[tuple[np.ndarray, np.ndarray | None]],
    rho_hist: list[float],
) -> tuple[tuple[np.ndarray, np.ndarray | None], bool]:
    """Two-loop L-BFGS orbital-rotation descent direction with preconditioned Barzilai-Borwein scaling."""
    qa = g_cur[0].copy()
    qb = g_cur[1].copy() if g_cur[1] is not None else None
    m_h = len(s_hist)
    alphas = [0.0] * m_h
    for k in range(m_h - 1, -1, -1):
        ak = rho_hist[k] * gdm_pair_dot(s_hist[k], (qa, qb))
        alphas[k] = ak
        qa -= ak * y_hist[k][0]
        if qb is not None and y_hist[k][1] is not None:
            qb -= ak * y_hist[k][1]

    # Preconditioned Barzilai-Borwein scale gamma = <s, y> / <y, H_diag^{-1} y>
    gamma = 1.0
    if m_h > 0:
        yl = y_hist[-1]
        y0_r = yl[0].ravel()
        yh_y = float(np.dot(y0_r, y0_r / h_diag[0].ravel()))
        if yl[1] is not None and h_diag[1] is not None:
            y1_r = yl[1].ravel()
            yh_y += float(np.dot(y1_r, y1_r / h_diag[1].ravel()))
        sy_last = 1.0 / rho_hist[-1]
        if yh_y > 1.0e-24 and sy_last > 0.0:
            gamma = float(np.clip(sy_last / yh_y, 0.1, 8.0))

    ra = gamma * (qa / h_diag[0])
    rb = (gamma * (qb / h_diag[1])) if (qb is not None and h_diag[1] is not None) else None

    for k in range(m_h):
        bk = rho_hist[k] * gdm_pair_dot(y_hist[k], (ra, rb))
        diff = alphas[k] - bk
        ra += diff * s_hist[k][0]
        if rb is not None and s_hist[k][1] is not None:
            rb += diff * s_hist[k][1]

    pa = -ra
    pb = (-rb) if rb is not None else None
    if gdm_pair_dot(g_cur, (pa, pb)) >= 0.0:
        pa = -(g_cur[0] / h_diag[0])
        pb = (-(g_cur[1] / h_diag[1])) if (g_cur[1] is not None and h_diag[1] is not None) else None
        return (pa, pb), True
    return (pa, pb), False
