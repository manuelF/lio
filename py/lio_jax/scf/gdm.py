"""Geometric Direct Minimization (L-BFGS orbital rotation SOSCF) GPU kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.scf.diag import fock_ao_to_on_anchored_f64

__all__ = [
    "gdm_eval_grad_diag_gpu",
    "gdm_fock_and_grad_anchored_closed_gpu",
    "gdm_fock_and_grad_anchored_open_gpu",
    "gdm_fock_and_grad_closed_gpu",
    "gdm_fock_and_grad_open_gpu",
    "gdm_fock_to_on_gpu",
    "gdm_geodesic_rotate_gpu",
    "gdm_geodesic_rotate_open_gpu",
    "gdm_lbfgs_direction",
    "gdm_orthonormalize_gpu",
    "gdm_pair_dot",
    "gdm_pseudo_canon_fast_gpu",
    "gdm_pseudo_canon_gpu",
]


def _gdm_spin_grad_commut(
    f_on: jax.Array,
    c_occ: jax.Array,
    c_virt: jax.Array,
    occ_f: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute exact FP64 `(f_ov, eps_o, max_e, avg_e)` and fast FP32 diagonal `eps_v` preconditioner.

    Uses the exact symmetric identity `C_occ^T F_on C_virt = (F_on C_occ)^T C_virt`, eliminating
    the large `(M, M) @ (M, n_virt)` FP64 DGEMM while keeping the Grassmann gradient `f_ov` and
    Pulay commutator exact to machine precision.
    """
    m = f_on.shape[0]
    fc_o = jnp.matmul(f_on, c_occ, precision=jax.lax.Precision.HIGHEST)
    eps_o = jnp.sum(c_occ * fc_o, axis=0)
    f_ov = jnp.matmul(fc_o.T, c_virt, precision=jax.lax.Precision.HIGHEST)
    cv32 = c_virt.astype(jnp.float32)
    fc_v32 = jnp.matmul(f_on.astype(jnp.float32), cv32, precision=jax.lax.Precision.HIGHEST)
    eps_v = jnp.sum(cv32 * fc_v32, axis=0).astype(jnp.float64)
    fp = occ_f * jnp.matmul(fc_o, c_occ.T, precision=jax.lax.Precision.HIGHEST)
    comm = fp - fp.T
    comm = comm.at[jnp.diag_indices(m)].set(0.0)
    max_e = jnp.max(jnp.abs(comm))
    avg_e = jnp.sqrt(jnp.sum(comm * comm) / float(m))
    return f_ov, eps_o, eps_v, max_e, avg_e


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
    """Zero-eigh GDM gradient & diagonal orbital energies `(f_ov, eps_o, eps_v)` (exact FP64 `f_ov`)."""
    fc_o = jnp.matmul(f_on, c_occ, precision=jax.lax.Precision.HIGHEST)
    eps_o = jnp.sum(c_occ * fc_o, axis=0)
    f_ov = jnp.matmul(fc_o.T, c_virt, precision=jax.lax.Precision.HIGHEST)
    cv32 = c_virt.astype(jnp.float32)
    fc_v32 = jnp.matmul(f_on.astype(jnp.float32), cv32, precision=jax.lax.Precision.HIGHEST)
    eps_v = jnp.sum(cv32 * fc_v32, axis=0).astype(jnp.float64)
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
    f_on = jnp.matmul(
        x_mat.T,
        jnp.matmul(f_ao, x_mat, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    f_on = 0.5 * (f_on + f_on.T)
    f_ov, eps_o, eps_v, max_e, avg_e = _gdm_spin_grad_commut(f_on, c_occ, c_virt, occ_f)
    return f_on, f_ov, eps_o, eps_v, jnp.stack([e1_j, e2_j, exc_j, max_e, avg_e])


@jax.jit
def gdm_fock_and_grad_anchored_closed_gpu(
    f_ao: jax.Array,
    c_occ: jax.Array,
    c_virt: jax.Array,
    x_mat: jax.Array,
    f_ao_anchor: jax.Array,
    f_on_anchor: jax.Array,
    occ_f: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-dispatch closed-shell GDM with anchored FP32 residual `F_on` transform."""
    f_on, df_max = fock_ao_to_on_anchored_f64(f_ao, x_mat, f_ao_anchor, f_on_anchor)
    f_ov, eps_o, eps_v, max_e, avg_e = _gdm_spin_grad_commut(f_on, c_occ, c_virt, occ_f)
    return f_on, f_ov, eps_o, eps_v, jnp.stack([e1_j, e2_j, exc_j, max_e, avg_e, df_max])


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
    one = jnp.asarray(1.0, dtype=jnp.float64)
    f_on_a = jnp.matmul(
        x_mat.T,
        jnp.matmul(f_ao_a, x_mat, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    f_on_a = 0.5 * (f_on_a + f_on_a.T)
    f_ov_a, eps_oa, eps_va, max_a, avg_a = _gdm_spin_grad_commut(f_on_a, c_occ_a, c_virt_a, one)

    f_on_b = jnp.matmul(
        x_mat.T,
        jnp.matmul(f_ao_b, x_mat, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    f_on_b = 0.5 * (f_on_b + f_on_b.T)
    f_ov_b, eps_ob, eps_vb, max_b, avg_b = _gdm_spin_grad_commut(f_on_b, c_occ_b, c_virt_b, one)

    host_pack = jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a, max_b, avg_b])
    return f_on_a, f_ov_a, eps_oa, eps_va, f_on_b, f_ov_b, eps_ob, eps_vb, host_pack


@jax.jit
def gdm_fock_and_grad_anchored_open_gpu(
    f_ao_a: jax.Array,
    f_ao_b: jax.Array,
    c_occ_a: jax.Array,
    c_virt_a: jax.Array,
    c_occ_b: jax.Array,
    c_virt_b: jax.Array,
    x_mat: jax.Array,
    f_ao_anchor_a: jax.Array,
    f_on_anchor_a: jax.Array,
    f_ao_anchor_b: jax.Array,
    f_on_anchor_b: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
) -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
    jax.Array, jax.Array, jax.Array, jax.Array,
]:
    """Single-dispatch open-shell GDM with anchored FP32 residual `F_on` transform."""
    one = jnp.asarray(1.0, dtype=jnp.float64)
    f_on_a, df_max_a = fock_ao_to_on_anchored_f64(f_ao_a, x_mat, f_ao_anchor_a, f_on_anchor_a)
    f_ov_a, eps_oa, eps_va, max_a, avg_a = _gdm_spin_grad_commut(f_on_a, c_occ_a, c_virt_a, one)

    f_on_b, df_max_b = fock_ao_to_on_anchored_f64(f_ao_b, x_mat, f_ao_anchor_b, f_on_anchor_b)
    f_ov_b, eps_ob, eps_vb, max_b, avg_b = _gdm_spin_grad_commut(f_on_b, c_occ_b, c_virt_b, one)

    df_max_ab = jnp.maximum(df_max_a, df_max_b)
    host_pack = jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a, max_b, avg_b, df_max_ab])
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


def _gdm_geodesic_phi1_phi2_taylor(gram: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Exact degree-8 Paterson-Stockmeyer matrix polynomials for `sinc(sqrt(G))` and `(cos(sqrt(G))-I)/G`.

    For `||G||_1 <= 1.0`, truncating at `G^8` has error `<= 1/18! = 1.56e-16` (exact IEEE FP64 machine
    precision) while avoiding slow GPU FP64 `eigh` (~6.5 ms -> ~0.1 ms per spin!).
    """
    n = gram.shape[0]
    eye_n = jnp.eye(n, dtype=jnp.float64)
    g2 = jnp.matmul(gram, gram, precision=jax.lax.Precision.HIGHEST)
    g3 = jnp.matmul(g2, gram, precision=jax.lax.Precision.HIGHEST)
    g4 = jnp.matmul(g2, g2, precision=jax.lax.Precision.HIGHEST)

    p1_lo = eye_n - (1.0 / 6.0) * gram + (1.0 / 120.0) * g2 - (1.0 / 5040.0) * g3
    p1_hi = (
        (1.0 / 362880.0) * eye_n
        - (1.0 / 39916800.0) * gram
        + (1.0 / 6227020800.0) * g2
        - (1.0 / 1307674368000.0) * g3
        + (1.0 / 355687428096000.0) * g4
    )
    phi1 = p1_lo + jnp.matmul(g4, p1_hi, precision=jax.lax.Precision.HIGHEST)

    p2_lo = -0.5 * eye_n + (1.0 / 24.0) * gram - (1.0 / 720.0) * g2 + (1.0 / 40320.0) * g3
    p2_hi = (
        (-1.0 / 3628800.0) * eye_n
        + (1.0 / 479001600.0) * gram
        - (1.0 / 87178291200.0) * g2
        + (1.0 / 20922789888000.0) * g3
        - (1.0 / 6402373705728000.0) * g4
    )
    phi2 = p2_lo + jnp.matmul(g4, p2_hi, precision=jax.lax.Precision.HIGHEST)
    return phi1, phi2


@jax.jit
def gdm_geodesic_rotate_gpu(
    c_occ: jax.Array,
    c_virt: jax.Array,
    delta: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact unitary Grassmann geodesic `C_new = C @ exp([[0, -D], [D^T, 0]])`.

    Uses an `eigh`-free degree-8 Paterson-Stockmeyer matrix polynomial whenever `||G||_1 <= 1.0`
    (`~1.5e-16` error, ~8x faster than GPU FP64 `eigh`), falling back seamlessly to compact Gram
    `eigh` for large early rotation steps (`||G||_1 > 1.0`).
    """
    if c_occ.shape[1] <= c_virt.shape[1]:
        gram = jnp.matmul(delta, delta.T, precision=jax.lax.Precision.HIGHEST)
        gram = 0.5 * (gram + gram.T)
        g_norm1 = jnp.max(jnp.sum(jnp.abs(gram), axis=1))

        def _taylor_o(_: None) -> tuple[jax.Array, jax.Array]:
            phi1, phi2 = _gdm_geodesic_phi1_phi2_taylor(gram)
            cos_m1 = jnp.matmul(gram, phi2, precision=jax.lax.Precision.HIGHEST)
            cv_dt = jnp.matmul(c_virt, delta.T, precision=jax.lax.Precision.HIGHEST)
            c_occ_new = (
                c_occ
                + jnp.matmul(c_occ, cos_m1, precision=jax.lax.Precision.HIGHEST)
                + jnp.matmul(cv_dt, phi1, precision=jax.lax.Precision.HIGHEST)
            )
            c_virt_new = c_virt + jnp.matmul(
                jnp.matmul(cv_dt, phi2, precision=jax.lax.Precision.HIGHEST)
                - jnp.matmul(c_occ, phi1, precision=jax.lax.Precision.HIGHEST),
                delta,
                precision=jax.lax.Precision.HIGHEST,
            )
            return c_occ_new, c_virt_new

        def _eigh_o(_: None) -> tuple[jax.Array, jax.Array]:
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

        return jax.lax.cond(g_norm1 <= 1.0, _taylor_o, _eigh_o, None)

    gram = jnp.matmul(delta.T, delta, precision=jax.lax.Precision.HIGHEST)
    gram = 0.5 * (gram + gram.T)
    g_norm1 = jnp.max(jnp.sum(jnp.abs(gram), axis=1))

    def _taylor_v(_: None) -> tuple[jax.Array, jax.Array]:
        phi1, phi2 = _gdm_geodesic_phi1_phi2_taylor(gram)
        cos_m1 = jnp.matmul(gram, phi2, precision=jax.lax.Precision.HIGHEST)
        co_d = jnp.matmul(c_occ, delta, precision=jax.lax.Precision.HIGHEST)
        c_occ_new = c_occ + jnp.matmul(
            jnp.matmul(co_d, phi2, precision=jax.lax.Precision.HIGHEST)
            + jnp.matmul(c_virt, phi1, precision=jax.lax.Precision.HIGHEST),
            delta.T,
            precision=jax.lax.Precision.HIGHEST,
        )
        c_virt_new = (
            c_virt
            + jnp.matmul(c_virt, cos_m1, precision=jax.lax.Precision.HIGHEST)
            - jnp.matmul(co_d, phi1, precision=jax.lax.Precision.HIGHEST)
        )
        return c_occ_new, c_virt_new

    def _eigh_v(_: None) -> tuple[jax.Array, jax.Array]:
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

    return jax.lax.cond(g_norm1 <= 1.0, _taylor_v, _eigh_v, None)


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
        yk1 = y_hist[k][1]
        if qb is not None and yk1 is not None:
            qb -= ak * yk1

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
        sk1 = s_hist[k][1]
        if rb is not None and sk1 is not None:
            rb += diff * sk1

    pa = -ra
    pb = (-rb) if rb is not None else None
    if gdm_pair_dot(g_cur, (pa, pb)) >= 0.0:
        pa = -(g_cur[0] / h_diag[0])
        pb = (-(g_cur[1] / h_diag[1])) if (g_cur[1] is not None and h_diag[1] is not None) else None
        return (pa, pb), True
    return (pa, pb), False
