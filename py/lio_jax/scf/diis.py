"""Pulay DIIS commutator/extrapolation kernels, Fock damping, and parabolic line search."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.backends.tc_linalg import tc_matmul_f64
from lio_jax.integrals.coulomb_ri import (
    CoulombFitData,
    compute_coulomb_rc,
    solve_g_metric,
)
from lio_jax.scf.diag import fock_ao_to_on_anchored_f64

__all__ = [
    "coulomb_e1_e2_endpoints_gpu",
    "coulomb_e1_e2_endpoints_precomp_gpu",
    "damp_fock_to_on_gpu",
    "damp_fock_to_on_open_gpu",
    "diis_commut_ao_host_gpu",
    "diis_commut_ao_impl",
    "diis_commut_occ_anchored_impl",
    "diis_commut_occ_host_gpu",
    "diis_commut_occ_impl",
    "diis_dots_gpu",
    "diis_extrapolate_fock_gpu",
    "diis_extrapolate_fock_open_gpu",
    "diis_setup_ao_closed_gpu",
    "diis_setup_ao_open_gpu",
    "diis_setup_occ_anchored_closed_gpu",
    "diis_setup_occ_anchored_open_gpu",
    "diis_setup_occ_closed_gpu",
    "diis_setup_occ_open_gpu",
    "parabolic_line_search_11",
]


def diis_dots_gpu(err_ring: jax.Array, comm: jax.Array) -> jax.Array:
    """Zero-copy DIIS commutator inner products (avoids 1-3 GiB reshape copies on donated rings)."""
    n = err_ring.shape[0]
    comm_r = comm.astype(err_ring.dtype)
    out0 = jnp.zeros((n,), dtype=jnp.float64)
    return jax.lax.fori_loop(
        0, n, lambda k, out: out.at[k].set(jnp.sum(err_ring[k] * comm_r).astype(jnp.float64)), out0
    )


@jax.jit
def diis_extrapolate_fock_gpu(w_ring: jax.Array, fock_ring: jax.Array) -> jax.Array:
    w_r = w_ring.astype(fock_ring.dtype)
    acc0 = jnp.zeros((fock_ring.shape[1], fock_ring.shape[2]), dtype=fock_ring.dtype)
    out = jax.lax.fori_loop(
        0, fock_ring.shape[0], lambda k, acc: acc + w_r[k] * fock_ring[k], acc0
    )
    return out.astype(jnp.float64)


@partial(jax.jit, static_argnames=("use_f32",))
def damp_fock_to_on_gpu(
    f_ao: jax.Array,
    f_damped_prev: jax.Array,
    damp_factor: float,
    is_first: bool,
    x_mat: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array]:
    f_damped = jnp.where(
        is_first,
        f_ao,
        (f_ao + damp_factor * f_damped_prev) / (1.0 + damp_factor),
    )
    if use_f32:
        x32 = x_mat.astype(jnp.float32)
        f32 = f_damped.astype(jnp.float32)
        f_on = jnp.matmul(
            x32.T,
            jnp.matmul(f32, x32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        ).astype(jnp.float64)
    else:
        f_on = jnp.matmul(x_mat.T, jnp.matmul(f_damped, x_mat))
    return f_damped, f_on


@jax.jit
def coulomb_e1_e2_endpoints_precomp_gpu(
    coulomb: CoulombFitData,
    p0: jax.Array,
    p1: jax.Array,
    h_tot: jax.Array,
) -> jax.Array:
    """Cancellation-free linear E1(lam) and quadratic E2(lam) coeffs `[e1_0, de1, e2_0, de2_lin, de2_quad]`."""
    dp = p1 - p0
    e1_0 = jnp.dot(p0, h_tot)
    de1 = jnp.dot(dp, h_tot)
    rc_0d = jnp.zeros((coulomb.md, 2), dtype=jnp.float64)
    if coulomb.kkind_d.shape[0] > 0:
        p0d_d = jnp.stack([p0[coulomb.kkind_d], dp[coulomb.kkind_d]], axis=1)
        rc_0d = rc_0d + jnp.matmul(coulomb.cool_d, p0d_d)
    if coulomb.kkind_s.shape[0] > 0:
        p0d_s = jnp.stack([p0[coulomb.kkind_s], dp[coulomb.kkind_s]], axis=1).astype(jnp.float32)
        rc_0d = rc_0d + jnp.matmul(coulomb.cool_s, p0d_s, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
    af_0d = solve_g_metric(coulomb, rc_0d)
    rc0, drc = rc_0d[:, 0], rc_0d[:, 1]
    af0, daf = af_0d[:, 0], af_0d[:, 1]
    if coulomb.use_cholesky_g:
        e2_0 = 0.5 * jnp.dot(af0, rc0)
        de2_lin = jnp.dot(af0, drc)
        de2_quad = 0.5 * jnp.dot(daf, drc)
    else:
        gaf_0d = jnp.matmul(coulomb.g_mat, af_0d)
        g0, dg = gaf_0d[:, 0], gaf_0d[:, 1]
        e2_0 = jnp.dot(af0, rc0) - 0.5 * jnp.dot(af0, g0)
        de2_lin = jnp.dot(daf, rc0) + jnp.dot(af0, drc) - 0.5 * (jnp.dot(daf, g0) + jnp.dot(af0, dg))
        de2_quad = jnp.dot(daf, drc) - 0.5 * jnp.dot(daf, dg)
    return jnp.stack([e1_0, de1, e2_0, de2_lin, de2_quad])


def coulomb_e1_e2_endpoints_gpu(
    coulomb: CoulombFitData,
    p0: jax.Array,
    p1: jax.Array,
    h_tot: jax.Array,
) -> jax.Array:
    if coulomb.direct is None:
        return coulomb_e1_e2_endpoints_precomp_gpu(coulomb, p0, p1, h_tot)
    dp = p1 - p0
    e1_0 = jnp.dot(p0, h_tot)
    de1 = jnp.dot(dp, h_tot)
    rc0 = compute_coulomb_rc(coulomb, p0)
    drc = compute_coulomb_rc(coulomb, dp)
    rc_0d = jnp.stack([rc0, drc], axis=1)
    af_0d = solve_g_metric(coulomb, rc_0d)
    af0, daf = af_0d[:, 0], af_0d[:, 1]
    if coulomb.use_cholesky_g:
        e2_0 = 0.5 * jnp.dot(af0, rc0)
        de2_lin = jnp.dot(af0, drc)
        de2_quad = 0.5 * jnp.dot(daf, drc)
    else:
        gaf_0d = jnp.matmul(coulomb.g_mat, af_0d)
        g0, dg = gaf_0d[:, 0], gaf_0d[:, 1]
        e2_0 = jnp.dot(af0, rc0) - 0.5 * jnp.dot(af0, g0)
        de2_lin = jnp.dot(daf, rc0) + jnp.dot(af0, drc) - 0.5 * (jnp.dot(daf, g0) + jnp.dot(af0, dg))
        de2_quad = jnp.dot(daf, drc) - 0.5 * jnp.dot(daf, dg)
    return jnp.stack([e1_0, de1, e2_0, de2_lin, de2_quad])


def diis_commut_occ_impl(
    f_ao: jax.Array,
    c_on_occ: jax.Array,
    occ_f: jax.Array,
    x_mat: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    m = f_ao.shape[0]
    if use_f32:
        x32 = x_mat.astype(jnp.float32)
        f32 = f_ao.astype(jnp.float32)
        c32 = c_on_occ.astype(jnp.float32)
        f_on32 = jnp.matmul(
            x32.T,
            jnp.matmul(f32, x32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        )
        fc32 = jnp.matmul(f_on32, c32, precision=jax.lax.Precision.HIGHEST)
        fp32 = occ_f.astype(jnp.float32) * jnp.matmul(fc32, c32.T, precision=jax.lax.Precision.HIGHEST)
        comm32 = fp32 - fp32.T
        comm32 = comm32.at[jnp.diag_indices(m)].set(0.0)
        return (
            f_on32.astype(jnp.float64),
            comm32.astype(jnp.float64),
            jnp.max(jnp.abs(comm32)).astype(jnp.float64),
            jnp.sqrt(jnp.sum(comm32 * comm32) / float(m)).astype(jnp.float64),
        )

    f_on = tc_matmul_f64(x_mat.T, tc_matmul_f64(f_ao, x_mat))
    fc = tc_matmul_f64(f_on, c_on_occ)
    fp = occ_f * tc_matmul_f64(fc, c_on_occ.T)
    comm = fp - fp.T
    comm = comm.at[jnp.diag_indices(m)].set(0.0)
    return f_on, comm, jnp.max(jnp.abs(comm)), jnp.sqrt(jnp.sum(comm * comm) / float(m))


def diis_commut_occ_anchored_impl(
    f_ao: jax.Array,
    c_on_occ: jax.Array,
    occ_f: jax.Array,
    x_mat: jax.Array,
    f_ao_anchor: jax.Array,
    f_on_anchor: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Late-SCF anchored FP32 `F_on` transform + exact FP64 occupied Pulay commutator."""
    m = f_ao.shape[0]
    f_on, df_max = fock_ao_to_on_anchored_f64(f_ao, x_mat, f_ao_anchor, f_on_anchor)
    fc = tc_matmul_f64(f_on, c_on_occ)
    fp = occ_f * tc_matmul_f64(fc, c_on_occ.T)
    comm = fp - fp.T
    comm = comm.at[jnp.diag_indices(m)].set(0.0)
    return f_on, comm, jnp.max(jnp.abs(comm)), jnp.sqrt(jnp.sum(comm * comm) / float(m)), df_max


def diis_commut_ao_impl(
    f_ao: jax.Array,
    rho_ao: jax.Array,
    x_mat: jax.Array,
    y_mat: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    m = f_ao.shape[0]
    if use_f32:
        x32 = x_mat.astype(jnp.float32)
        y32 = y_mat.astype(jnp.float32)
        p_on32 = jnp.matmul(
            y32.T,
            jnp.matmul(rho_ao.astype(jnp.float32), y32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        )
        f_on32 = jnp.matmul(
            x32.T,
            jnp.matmul(f_ao.astype(jnp.float32), x32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        )
        fp32 = jnp.matmul(f_on32, p_on32, precision=jax.lax.Precision.HIGHEST)
        comm32 = fp32 - fp32.T
        comm32 = comm32.at[jnp.diag_indices(m)].set(0.0)
        return (
            f_on32.astype(jnp.float64),
            comm32.astype(jnp.float64),
            jnp.max(jnp.abs(comm32)).astype(jnp.float64),
            jnp.sqrt(jnp.sum(comm32 * comm32) / float(m)).astype(jnp.float64),
        )

    p_on = tc_matmul_f64(y_mat.T, tc_matmul_f64(rho_ao, y_mat))
    f_on = tc_matmul_f64(x_mat.T, tc_matmul_f64(f_ao, x_mat))
    fp = tc_matmul_f64(f_on, p_on)
    comm = fp - fp.T
    comm = comm.at[jnp.diag_indices(m)].set(0.0)
    return f_on, comm, jnp.max(jnp.abs(comm)), jnp.sqrt(jnp.sum(comm * comm) / float(m))


@partial(jax.jit, static_argnames=("use_f32",))
def diis_commut_occ_host_gpu(
    f_ao: jax.Array,
    c_on_occ: jax.Array,
    occ_f: jax.Array,
    x_mat: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    f_on, comm, max_e, avg_e = diis_commut_occ_impl(f_ao, c_on_occ, occ_f, x_mat, use_f32=use_f32)
    return f_on.astype(jnp.float64), comm.astype(jnp.float32), jnp.stack([e1_j, e2_j, exc_j, max_e, avg_e])


@partial(jax.jit, static_argnames=("use_f32",))
def diis_commut_ao_host_gpu(
    f_ao: jax.Array,
    rho_ao: jax.Array,
    x_mat: jax.Array,
    y_mat: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    f_on, comm, max_e, avg_e = diis_commut_ao_impl(f_ao, rho_ao, x_mat, y_mat, use_f32=use_f32)
    return f_on.astype(jnp.float64), comm.astype(jnp.float32), jnp.stack([e1_j, e2_j, exc_j, max_e, avg_e])


@partial(jax.jit, static_argnames=("use_f32",), donate_argnames=("fock_ring_a", "err_ring_a"))
def diis_setup_occ_closed_gpu(
    f_ao_a: jax.Array,
    c_on_occ_a: jax.Array,
    occ_f: jax.Array,
    x_mat: jax.Array,
    diis_head: jax.Array,
    fock_ring_a: jax.Array,
    err_ring_a: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    f_on_a, comm_a, max_a, avg_a = diis_commut_occ_impl(f_ao_a, c_on_occ_a, occ_f, x_mat, use_f32=use_f32)
    fock_ring_a = fock_ring_a.at[diis_head].set(f_on_a.astype(fock_ring_a.dtype))
    err_ring_a = err_ring_a.at[diis_head].set(comm_a.astype(err_ring_a.dtype))
    all_dots = -diis_dots_gpu(err_ring_a, comm_a)
    host_pack = jnp.concatenate([jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a]), all_dots])
    return fock_ring_a, err_ring_a, host_pack


@partial(jax.jit, donate_argnames=("fock_ring_a", "err_ring_a"))
def diis_setup_occ_anchored_closed_gpu(
    f_ao_a: jax.Array,
    c_on_occ_a: jax.Array,
    occ_f: jax.Array,
    x_mat: jax.Array,
    f_ao_anchor_a: jax.Array,
    f_on_anchor_a: jax.Array,
    diis_head: jax.Array,
    fock_ring_a: jax.Array,
    err_ring_a: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Closed-shell DIIS setup with anchored FP32 residual `F_on` transform and exact FP64 commutator."""
    f_on_a, comm_a, max_a, avg_a, df_max_a = diis_commut_occ_anchored_impl(
        f_ao_a, c_on_occ_a, occ_f, x_mat, f_ao_anchor_a, f_on_anchor_a,
    )
    fock_ring_a = fock_ring_a.at[diis_head].set(f_on_a.astype(fock_ring_a.dtype))
    err_ring_a = err_ring_a.at[diis_head].set(comm_a.astype(err_ring_a.dtype))
    all_dots = -diis_dots_gpu(err_ring_a, comm_a)
    host_pack = jnp.concatenate([jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a, df_max_a]), all_dots])
    return fock_ring_a, err_ring_a, host_pack


@partial(jax.jit, static_argnames=("use_f32",), donate_argnames=("fock_ring_a", "err_ring_a"))
def diis_setup_ao_closed_gpu(
    f_ao_a: jax.Array,
    rho_a: jax.Array,
    x_mat: jax.Array,
    y_mat: jax.Array,
    diis_head: jax.Array,
    fock_ring_a: jax.Array,
    err_ring_a: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    f_on_a, comm_a, max_a, avg_a = diis_commut_ao_impl(f_ao_a, rho_a, x_mat, y_mat, use_f32=use_f32)
    fock_ring_a = fock_ring_a.at[diis_head].set(f_on_a.astype(fock_ring_a.dtype))
    err_ring_a = err_ring_a.at[diis_head].set(comm_a.astype(err_ring_a.dtype))
    all_dots = -diis_dots_gpu(err_ring_a, comm_a)
    host_pack = jnp.concatenate([jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a]), all_dots])
    return fock_ring_a, err_ring_a, host_pack


@partial(jax.jit, static_argnames=("use_f32",), donate_argnames=("fock_ring_a", "err_ring_a", "fock_ring_b", "err_ring_b"))
def diis_setup_occ_open_gpu(
    f_ao_a: jax.Array,
    f_ao_b: jax.Array,
    c_on_occ_a: jax.Array,
    c_on_occ_b: jax.Array,
    x_mat: jax.Array,
    diis_head: jax.Array,
    fock_ring_a: jax.Array,
    err_ring_a: jax.Array,
    fock_ring_b: jax.Array,
    err_ring_b: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    one = jnp.asarray(1.0, dtype=jnp.float64)
    f_on_a, comm_a, max_a, avg_a = diis_commut_occ_impl(f_ao_a, c_on_occ_a, one, x_mat, use_f32=use_f32)
    f_on_b, comm_b, max_b, avg_b = diis_commut_occ_impl(f_ao_b, c_on_occ_b, one, x_mat, use_f32=use_f32)
    fock_ring_a = fock_ring_a.at[diis_head].set(f_on_a.astype(fock_ring_a.dtype))
    err_ring_a = err_ring_a.at[diis_head].set(comm_a.astype(err_ring_a.dtype))
    fock_ring_b = fock_ring_b.at[diis_head].set(f_on_b.astype(fock_ring_b.dtype))
    err_ring_b = err_ring_b.at[diis_head].set(comm_b.astype(err_ring_b.dtype))
    all_dots = -(diis_dots_gpu(err_ring_a, comm_a) + diis_dots_gpu(err_ring_b, comm_b))
    host_pack = jnp.concatenate([
        jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a, max_b, avg_b]),
        all_dots,
    ])
    return fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, host_pack


@partial(jax.jit, donate_argnames=("fock_ring_a", "err_ring_a", "fock_ring_b", "err_ring_b"))
def diis_setup_occ_anchored_open_gpu(
    f_ao_a: jax.Array,
    f_ao_b: jax.Array,
    c_on_occ_a: jax.Array,
    c_on_occ_b: jax.Array,
    x_mat: jax.Array,
    f_ao_anchor_a: jax.Array,
    f_on_anchor_a: jax.Array,
    f_ao_anchor_b: jax.Array,
    f_on_anchor_b: jax.Array,
    diis_head: jax.Array,
    fock_ring_a: jax.Array,
    err_ring_a: jax.Array,
    fock_ring_b: jax.Array,
    err_ring_b: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Open-shell DIIS setup with anchored FP32 residual `F_on` transform and exact FP64 commutator."""
    one = jnp.asarray(1.0, dtype=jnp.float64)
    f_on_a, comm_a, max_a, avg_a, df_max_a = diis_commut_occ_anchored_impl(
        f_ao_a, c_on_occ_a, one, x_mat, f_ao_anchor_a, f_on_anchor_a,
    )
    f_on_b, comm_b, max_b, avg_b, df_max_b = diis_commut_occ_anchored_impl(
        f_ao_b, c_on_occ_b, one, x_mat, f_ao_anchor_b, f_on_anchor_b,
    )
    fock_ring_a = fock_ring_a.at[diis_head].set(f_on_a.astype(fock_ring_a.dtype))
    err_ring_a = err_ring_a.at[diis_head].set(comm_a.astype(err_ring_a.dtype))
    fock_ring_b = fock_ring_b.at[diis_head].set(f_on_b.astype(fock_ring_b.dtype))
    err_ring_b = err_ring_b.at[diis_head].set(comm_b.astype(err_ring_b.dtype))
    all_dots = -(diis_dots_gpu(err_ring_a, comm_a) + diis_dots_gpu(err_ring_b, comm_b))
    df_max_ab = jnp.maximum(df_max_a, df_max_b)
    host_pack = jnp.concatenate([
        jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a, max_b, avg_b, df_max_ab]),
        all_dots,
    ])
    return fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, host_pack


@partial(jax.jit, static_argnames=("use_f32",), donate_argnames=("fock_ring_a", "err_ring_a", "fock_ring_b", "err_ring_b"))
def diis_setup_ao_open_gpu(
    f_ao_a: jax.Array,
    f_ao_b: jax.Array,
    rho_a: jax.Array,
    rho_b: jax.Array,
    x_mat: jax.Array,
    y_mat: jax.Array,
    diis_head: jax.Array,
    fock_ring_a: jax.Array,
    err_ring_a: jax.Array,
    fock_ring_b: jax.Array,
    err_ring_b: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    f_on_a, comm_a, max_a, avg_a = diis_commut_ao_impl(f_ao_a, rho_a, x_mat, y_mat, use_f32=use_f32)
    f_on_b, comm_b, max_b, avg_b = diis_commut_ao_impl(f_ao_b, rho_b, x_mat, y_mat, use_f32=use_f32)
    fock_ring_a = fock_ring_a.at[diis_head].set(f_on_a.astype(fock_ring_a.dtype))
    err_ring_a = err_ring_a.at[diis_head].set(comm_a.astype(err_ring_a.dtype))
    fock_ring_b = fock_ring_b.at[diis_head].set(f_on_b.astype(fock_ring_b.dtype))
    err_ring_b = err_ring_b.at[diis_head].set(comm_b.astype(err_ring_b.dtype))
    all_dots = -(diis_dots_gpu(err_ring_a, comm_a) + diis_dots_gpu(err_ring_b, comm_b))
    host_pack = jnp.concatenate([
        jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a, max_b, avg_b]),
        all_dots,
    ])
    return fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, host_pack


@jax.jit
def diis_extrapolate_fock_open_gpu(
    w_ring: jax.Array,
    fock_ring_a: jax.Array,
    fock_ring_b: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    w_r = w_ring.astype(fock_ring_a.dtype)
    acc0 = jnp.zeros((fock_ring_a.shape[1], fock_ring_a.shape[2]), dtype=fock_ring_a.dtype)
    fa = jax.lax.fori_loop(
        0, fock_ring_a.shape[0], lambda k, acc: acc + w_r[k] * fock_ring_a[k], acc0
    )
    fb = jax.lax.fori_loop(
        0, fock_ring_b.shape[0], lambda k, acc: acc + w_r[k] * fock_ring_b[k], acc0
    )
    return fa.astype(jnp.float64), fb.astype(jnp.float64)


@partial(jax.jit, static_argnames=("use_f32",))
def damp_fock_to_on_open_gpu(
    f_ao_a: jax.Array,
    f_damped_prev_a: jax.Array,
    f_ao_b: jax.Array,
    f_damped_prev_b: jax.Array,
    damp_factor: float,
    is_first: bool,
    x_mat: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    f_damped_a = jnp.where(
        is_first, f_ao_a, (f_ao_a + damp_factor * f_damped_prev_a) / (1.0 + damp_factor)
    )
    f_damped_b = jnp.where(
        is_first, f_ao_b, (f_ao_b + damp_factor * f_damped_prev_b) / (1.0 + damp_factor)
    )
    if use_f32:
        x32 = x_mat.astype(jnp.float32)
        f_on_a = jnp.matmul(
            x32.T,
            jnp.matmul(f_damped_a.astype(jnp.float32), x32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        ).astype(jnp.float64)
        f_on_b = jnp.matmul(
            x32.T,
            jnp.matmul(f_damped_b.astype(jnp.float32), x32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        ).astype(jnp.float64)
    else:
        f_on_a = jnp.matmul(x_mat.T, jnp.matmul(f_damped_a, x_mat))
        f_on_b = jnp.matmul(x_mat.T, jnp.matmul(f_damped_b, x_mat))
    return f_damped_a, f_on_a, f_damped_b, f_on_b


def parabolic_line_search_11(e_vals: np.ndarray) -> float:
    """Exact `line_search(11, E_lambda, 1.0D0, Blambda)` (`lioamber/liosubs/line_search.f90:25-41`)."""
    imin = int(np.argmin(e_vals))
    if imin == 0:
        return 0.0
    if imin == len(e_vals) - 1:
        return float(len(e_vals) - 1)
    de2 = abs(float(e_vals[imin]) - float(e_vals[imin + 1]))
    de1 = abs(float(e_vals[imin]) - float(e_vals[imin - 1]))
    if de1 + de2 < 1e-30:
        return float(imin)
    best = float(imin) - 0.5 * (de2 - de1) / (de1 + de2)
    return max(0.0, min(10.0, best))
