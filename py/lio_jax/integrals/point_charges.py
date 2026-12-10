"""Shared point-charge Hermite moment, gradient, and AO-pair electrostatic utilities.

Shared by 1-electron QM/MM (`integrals`), analytical forces (`forces`),
continuum solvation (`solvation`), polarizable embedding (`polarizable_mm`),
QM/MM environment (`qmmm_env`), and polarizable/MM baths (`dynamics.mm_bath`),
eliminating the `forces <-> solvation` and `forces <-> polarizable_mm` cycles.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import TypedDict

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.backends import cuda_ffi
from lio_jax.core.basis import BasisSetData
from lio_jax.core.constants import ANG_DEG, CARTESIAN_POWERS, PI
import lio_jax.integrals.hermite as hermite
import lio_jax.integrals.shell_pairs as shell_pairs

__all__ = [
    "AOPairBatch",
    "eval_point_charge_moments_and_grad_c",
    "precompute_ao_pair_table",
    "scatter_moments_to_ao",
    "sum_point_charges_hermite_batched",
]


class AOPairBatch(TypedDict):
    """Precomputed angular-momentum shell-pair Hermite expansion batch."""

    l_a: int
    l_b: int
    same_l: bool
    offset: int
    n_keep: int
    r_dim: int
    deg_a: int
    deg_b: int
    sp_k: np.ndarray
    sh_a: np.ndarray
    sh_b: np.ndarray
    fa_starts: np.ndarray
    fb_starts: np.ndarray
    e_mat: np.ndarray


@partial(jax.jit, static_argnames=("l_ab_max",))
def _sum_point_charges_hermite_gpu(
    l_ab_max: int,
    p_pos: jax.Array,
    p_exp: jax.Array,
    rc: jax.Array,
    charges: jax.Array,
) -> jax.Array:
    """Bucketed GPU kernel (`l_ab_max in (2, 4)`): `-sum_C q_C R_{t,u,v}(p, P - C)`."""
    tuv_list = hermite.TUV_LIST_L2 if l_ab_max == 2 else hermite.TUV_LIST_L4
    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]
    r_tab = hermite.hermite_r_3d(l_ab_max, p_exp[:, None], rx, ry, rz)
    cols = [-jnp.dot(r_tab[tuv], charges, precision=jax.lax.Precision.HIGHEST) for tuv in tuv_list]
    return jnp.stack(cols, axis=-1)


def sum_point_charges_hermite_batched(
    p_pos_np: np.ndarray,
    p_exp_np: np.ndarray,
    rc_np: np.ndarray,
    charges_np: np.ndarray,
    l_ab_np: np.ndarray | None = None,
    exact_fp64: bool = False,
) -> np.ndarray:
    """Evaluates `(N_pairs, 35)` Hermite electrostatic moments `-sum_C q_C R_{t,u,v}(p, P - C)`.

    Dispatches across three regimes:
      - `N_pairs * N_c <= 60_000`: zero-overhead NumPy CPU path.
      - CUDA FFI available (and `not exact_fp64`): single-launch exact FP64 CUDA kernel.
      - Fallback: fixed-shape chunked JAX GPU evaluation.

    Args:
      p_pos_np: Gaussian pair centers `P` of shape `(N_pairs, 3)`, dtype `float64`, in Bohr.
      p_exp_np: Total pair exponents `p = alpha + beta` of shape `(N_pairs,)`, in Bohr^-2.
      rc_np: Point-charge coordinates of shape `(N_c, 3)`, dtype `float64`, in Bohr.
      charges_np: Point-charge values of shape `(N_c,)`, dtype `float64`, in elementary charge.
      l_ab_np: Optional per-pair total angular momentum `l_a + l_b`, shape `(N_pairs,)`.
      exact_fp64: Force chunked JAX FP64 fallback instead of CUDA FFI.

    Returns:
      Array of shape `(N_pairs, 35)`, dtype `float64`, indexed by `hermite.TUV_LIST_L4`.
    """
    n_pairs = len(p_exp_np)
    n_c = len(charges_np)
    if n_pairs == 0 or n_c == 0:
        return np.zeros((n_pairs, 35), dtype=np.float64)

    if n_pairs * n_c <= 60_000:
        rx = p_pos_np[:, None, 0] - rc_np[None, :, 0]
        ry = p_pos_np[:, None, 1] - rc_np[None, :, 1]
        rz = p_pos_np[:, None, 2] - rc_np[None, :, 2]
        r_tab = hermite.hermite_r_3d_np(4, p_exp_np[:, None], rx, ry, rz)
        out = np.empty((n_pairs, 35), dtype=np.float64)
        for idx, tuv in enumerate(hermite.TUV_LIST_L4):
            out[:, idx] = -np.dot(r_tab[tuv], charges_np)
        return out

    if not exact_fp64 and cuda_ffi.cuda_ffi_available():
        gran = 1024 if n_pairs >= 1024 else 128
        n_pad = ((n_pairs + gran - 1) // gran) * gran
        if n_pad == n_pairs:
            pos_in = np.ascontiguousarray(p_pos_np, dtype=np.float64)
            exp_in = np.ascontiguousarray(p_exp_np, dtype=np.float64)
            lab_in = (
                np.ascontiguousarray(l_ab_np, dtype=np.int32)
                if l_ab_np is not None
                else np.full(n_pairs, 4, dtype=np.int32)
            )
        else:
            pos_in = np.zeros((n_pad, 3), dtype=np.float64)
            pos_in[:n_pairs] = p_pos_np
            exp_in = np.ones(n_pad, dtype=np.float64)
            exp_in[:n_pairs] = p_exp_np
            lab_in = np.zeros(n_pad, dtype=np.int32)
            lab_in[:n_pairs] = l_ab_np if l_ab_np is not None else 4
        out_j = cuda_ffi.eval_pc_moments_cuda(
            jnp.asarray(pos_in, dtype=jnp.float64),
            jnp.asarray(exp_in, dtype=jnp.float64),
            jnp.asarray(lab_in, dtype=jnp.int32),
            jnp.asarray(np.ascontiguousarray(rc_np, dtype=np.float64), dtype=jnp.float64),
            jnp.asarray(np.ascontiguousarray(charges_np, dtype=np.float64), dtype=jnp.float64),
        )
        return np.asarray(jax.device_get(out_j), dtype=np.float64)[:n_pairs]

    b_blk = 1024
    c_blk = 64 if n_c <= 64 else (128 if n_c <= 128 else 256)

    c_chunks = []
    for c0 in range(0, n_c, c_blk):
        c1 = min(c0 + c_blk, n_c)
        cur_c = c1 - c0
        rc_pad = np.zeros((c_blk, 3), dtype=np.float64)
        rc_pad[:cur_c] = rc_np[c0:c1]
        q_pad = np.zeros(c_blk, dtype=np.float64)
        q_pad[:cur_c] = charges_np[c0:c1]
        c_chunks.append((jnp.asarray(rc_pad), jnp.asarray(q_pad)))

    out_np = np.zeros((n_pairs, 35), dtype=np.float64)
    buckets = (
        [(2, np.where(l_ab_np <= 2)[0]), (4, np.where(l_ab_np > 2)[0])]
        if l_ab_np is not None
        else [(4, np.arange(n_pairs))]
    )
    for l_ab_max, idx_sub in buckets:
        n_sub = len(idx_sub)
        if n_sub == 0:
            continue
        r_dim = 10 if l_ab_max == 2 else 35
        sub_pos = p_pos_np[idx_sub]
        sub_exp = p_exp_np[idx_sub]
        dev_chunks: list[jax.Array] = []
        chunk_spans: list[tuple[int, int]] = []
        for s0 in range(0, n_sub, b_blk):
            s1 = min(s0 + b_blk, n_sub)
            cur_b = s1 - s0
            pos_pad = np.zeros((b_blk, 3), dtype=np.float64)
            pos_pad[:cur_b] = sub_pos[s0:s1]
            exp_pad = np.ones(b_blk, dtype=np.float64)
            exp_pad[:cur_b] = sub_exp[s0:s1]
            pos_j = jnp.asarray(pos_pad)
            exp_j = jnp.asarray(exp_pad)

            acc_j = jnp.zeros((b_blk, r_dim), dtype=jnp.float64)
            for rc_j, q_j in c_chunks:
                acc_j = acc_j + _sum_point_charges_hermite_gpu(l_ab_max, pos_j, exp_j, rc_j, q_j)
            dev_chunks.append(acc_j)
            chunk_spans.append((s0, s1))

        host_chunks = jax.device_get(dev_chunks)
        for chunk_np, (s0, s1) in zip(host_chunks, chunk_spans):
            out_np[idx_sub[s0:s1], :r_dim] = np.asarray(chunk_np[: s1 - s0], dtype=np.float64)

    return out_np


@partial(jax.jit, static_argnames=("l_ab_max",))
def _grad_point_charges_hermite_gpu(
    l_ab_max: int,
    p_pos: jax.Array,
    p_exp: jax.Array,
    q_mult: jax.Array,
    rc: jax.Array,
    charges: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Bucketed GPU kernel returning `(r_sum (B, 20|56), grad_rc (N_c, 3))`."""
    tuv_hi = hermite.TUV_LIST_L3 if l_ab_max == 2 else hermite.TUV_LIST_L5
    tuv_lo = hermite.TUV_LIST_L2 if l_ab_max == 2 else hermite.TUV_LIST_L4
    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]
    r_tab = hermite.hermite_r_3d(l_ab_max + 1, p_exp[:, None], rx, ry, rz)

    r_sum = jnp.stack(
        [-jnp.dot(r_tab[tuv], charges, precision=jax.lax.Precision.HIGHEST) for tuv in tuv_hi],
        axis=-1,
    )

    # d/dC_x [-q_C R_{t,u,v}(P - C)] = +q_C R_{t+1, u, v}(P - C).
    gx_c = jnp.zeros_like(charges)
    gy_c = jnp.zeros_like(charges)
    gz_c = jnp.zeros_like(charges)
    for m_idx, (t, u, v) in enumerate(tuv_lo):
        qm = q_mult[:, m_idx]
        gx_c = gx_c + jnp.dot(qm, r_tab[(t + 1, u, v)], precision=jax.lax.Precision.HIGHEST)
        gy_c = gy_c + jnp.dot(qm, r_tab[(t, u + 1, v)], precision=jax.lax.Precision.HIGHEST)
        gz_c = gz_c + jnp.dot(qm, r_tab[(t, u, v + 1)], precision=jax.lax.Precision.HIGHEST)
    return r_sum, charges[:, None] * jnp.stack([gx_c, gy_c, gz_c], axis=-1)


def eval_point_charge_moments_and_grad_c(
    p_pos_np: np.ndarray,
    p_exp_np: np.ndarray,
    q_mult35_np: np.ndarray,
    rc_np: np.ndarray,
    charges_np: np.ndarray,
    l_ab_np: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates order-5 Hermite moments `(N_p, 56)` and point-charge gradients `(N_c, 3)`.

    Args:
      p_pos_np: Pair centers `P` of shape `(N_p, 3)`, dtype `float64`, in Bohr.
      p_exp_np: Pair total exponents `p` of shape `(N_p,)`, dtype `float64`, in Bohr^-2.
      q_mult35_np: Density-contracted Hermite multipoles of shape `(N_p, 35)`, dtype `float64`.
      rc_np: Point-charge coordinates of shape `(N_c, 3)`, dtype `float64`, in Bohr.
      charges_np: Point charges of shape `(N_c,)`, dtype `float64`, in elementary charge.
      l_ab_np: Optional per-pair total angular momentum `l_a + l_b`, shape `(N_p,)`.

    Returns:
      A 2-tuple `(r_sum_56, grad_rc)` where `r_sum_56` has shape `(N_p, 56)`
      and `grad_rc` has shape `(N_c, 3)` in Hartree/Bohr.
    """
    n_p = len(p_exp_np)
    n_c = len(charges_np)
    if n_p == 0 or n_c == 0:
        return np.zeros((n_p, 56), dtype=np.float64), np.zeros((n_c, 3), dtype=np.float64)

    if n_p * n_c <= 60_000:
        rx = p_pos_np[:, None, 0] - rc_np[None, :, 0]
        ry = p_pos_np[:, None, 1] - rc_np[None, :, 1]
        rz = p_pos_np[:, None, 2] - rc_np[None, :, 2]
        r_tab = hermite.hermite_r_3d_np(5, p_exp_np[:, None], rx, ry, rz)
        r_sum_56 = np.empty((n_p, 56), dtype=np.float64)
        for idx, tuv in enumerate(hermite.TUV_LIST_L5):
            r_sum_56[:, idx] = -np.dot(r_tab[tuv], charges_np)

        gx_c = np.zeros(n_c, dtype=np.float64)
        gy_c = np.zeros(n_c, dtype=np.float64)
        gz_c = np.zeros(n_c, dtype=np.float64)
        for m_idx, (t, u, v) in enumerate(hermite.TUV_LIST_L4):
            qm = q_mult35_np[:, m_idx]
            gx_c += np.dot(qm, r_tab[(t + 1, u, v)])
            gy_c += np.dot(qm, r_tab[(t, u + 1, v)])
            gz_c += np.dot(qm, r_tab[(t, u, v + 1)])
        grad_rc = charges_np[:, None] * np.stack([gx_c, gy_c, gz_c], axis=-1)
        return r_sum_56, grad_rc

    if cuda_ffi.cuda_ffi_available():
        gran = 1024 if n_p >= 1024 else 128
        n_pad = ((n_p + gran - 1) // gran) * gran
        if n_pad == n_p:
            pos_in = np.ascontiguousarray(p_pos_np, dtype=np.float64)
            exp_in = np.ascontiguousarray(p_exp_np, dtype=np.float64)
            qm_in = np.ascontiguousarray(q_mult35_np, dtype=np.float64)
            lab_in = (
                np.ascontiguousarray(l_ab_np, dtype=np.int32)
                if l_ab_np is not None
                else np.full(n_p, 4, dtype=np.int32)
            )
        else:
            pos_in = np.zeros((n_pad, 3), dtype=np.float64)
            pos_in[:n_p] = p_pos_np
            exp_in = np.ones(n_pad, dtype=np.float64)
            exp_in[:n_p] = p_exp_np
            qm_in = np.zeros((n_pad, 35), dtype=np.float64)
            qm_in[:n_p] = q_mult35_np
            lab_in = np.zeros(n_pad, dtype=np.int32)
            lab_in[:n_p] = l_ab_np if l_ab_np is not None else 4
        r56_j, grc_j = cuda_ffi.eval_pc_grad_cuda(
            jnp.asarray(pos_in, dtype=jnp.float64),
            jnp.asarray(exp_in, dtype=jnp.float64),
            jnp.asarray(qm_in, dtype=jnp.float64),
            jnp.asarray(lab_in, dtype=jnp.int32),
            jnp.asarray(np.ascontiguousarray(rc_np, dtype=np.float64), dtype=jnp.float64),
            jnp.asarray(np.ascontiguousarray(charges_np, dtype=np.float64), dtype=jnp.float64),
        )
        r56_np, grc_np = jax.device_get((r56_j, grc_j))
        return np.asarray(r56_np[:n_p], dtype=np.float64), np.asarray(grc_np, dtype=np.float64)

    b_blk = 2048
    c_blk = 64 if n_c <= 64 else (128 if n_c <= 128 else (256 if n_c <= 256 else 1024))

    c_chunks = []
    for c0 in range(0, n_c, c_blk):
        c1 = min(c0 + c_blk, n_c)
        cur_c = c1 - c0
        rc_pad = np.zeros((c_blk, 3), dtype=np.float32)
        rc_pad[:cur_c] = rc_np[c0:c1]
        q_pad = np.zeros(c_blk, dtype=np.float32)
        q_pad[:cur_c] = charges_np[c0:c1]
        c_chunks.append((cur_c, jnp.asarray(rc_pad), jnp.asarray(q_pad)))

    r_sum_out = np.zeros((n_p, 56), dtype=np.float64)
    dev_grad_c_accs = [jnp.zeros((c_blk, 3), dtype=jnp.float64) for _ in c_chunks]

    buckets = (
        [(2, np.where(l_ab_np <= 2)[0]), (4, np.where(l_ab_np > 2)[0])]
        if l_ab_np is not None
        else [(4, np.arange(n_p))]
    )
    for l_ab_max, idx_sub in buckets:
        n_sub = len(idx_sub)
        if n_sub == 0:
            continue
        q_dim = 10 if l_ab_max == 2 else 35
        r_dim = 20 if l_ab_max == 2 else 56
        sub_pos = p_pos_np[idx_sub]
        sub_exp = p_exp_np[idx_sub]
        sub_qm = q_mult35_np[idx_sub, :q_dim]
        dev_r_chunks: list[jax.Array] = []
        chunk_spans: list[tuple[int, int]] = []
        for s0 in range(0, n_sub, b_blk):
            s1 = min(s0 + b_blk, n_sub)
            cur_b = s1 - s0
            pos_pad = np.zeros((b_blk, 3), dtype=np.float32)
            pos_pad[:cur_b] = sub_pos[s0:s1]
            exp_pad = np.ones(b_blk, dtype=np.float32)
            exp_pad[:cur_b] = sub_exp[s0:s1]
            qm_pad = np.zeros((b_blk, q_dim), dtype=np.float32)
            qm_pad[:cur_b] = sub_qm[s0:s1]

            pos_j = jnp.asarray(pos_pad)
            exp_j = jnp.asarray(exp_pad)
            qm_j = jnp.asarray(qm_pad)

            acc_r = jnp.zeros((b_blk, r_dim), dtype=jnp.float64)
            for ci, (_, rc_j, q_j) in enumerate(c_chunks):
                r_sub, grc_sub = _grad_point_charges_hermite_gpu(
                    l_ab_max, pos_j, exp_j, qm_j, rc_j, q_j
                )
                acc_r = acc_r + r_sub.astype(jnp.float64)
                dev_grad_c_accs[ci] = dev_grad_c_accs[ci] + grc_sub.astype(jnp.float64)
            dev_r_chunks.append(acc_r)
            chunk_spans.append((s0, s1))

        host_r_chunks = jax.device_get(dev_r_chunks)
        for chunk_np, (s0, s1) in zip(host_r_chunks, chunk_spans):
            r_sum_out[idx_sub[s0:s1], :r_dim] = np.asarray(chunk_np[: s1 - s0], dtype=np.float64)

    host_grad_c = jax.device_get(dev_grad_c_accs)
    grad_rc_out = np.empty((n_c, 3), dtype=np.float64)
    c_off = 0
    for grc_np, (cur_c, _, _) in zip(host_grad_c, c_chunks):
        grad_rc_out[c_off : c_off + cur_c] = np.asarray(grc_np[:cur_c], dtype=np.float64)
        c_off += cur_c
    return r_sum_out, grad_rc_out


def precompute_ao_pair_table(
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    *,
    rmax: float = 16.0,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[AOPairBatch]]:
    """Builds precomputed AO Gaussian-pair Hermite expansion tensors for electrostatic coupling.

    Used by continuum solvation (C-PCM/COSMO) and polarizable MM embedding to
    evaluate electronic electrostatic potentials/fields and scatter reaction-field
    moments back into the AO Fock matrix.

    Args:
      ao_basis: Orbital basis set metadata.
      rqm: QM atomic coordinates of shape `(natom, 3)`, dtype `float64`, in Bohr.
      rmax: Primitive pair Gaussian overlap screening cutoff `mu * d^2 < rmax`.
      normalize: Whether LIO axial Cartesian normalization is active.

    Returns:
      A 4-tuple `(p_pos, p_exp, l_ab, batches)` where `p_pos` has shape `(N_p, 3)`,
      `p_exp` has shape `(N_p,)`, `l_ab` has shape `(N_p,)`, and `batches` is a
      list of angular-momentum-pair dicts containing `e_mat` expansion tensors.
    """
    grps = shell_pairs.shell_prims_by_l(ao_basis, rqm)
    pos_parts: list[np.ndarray] = []
    exp_parts: list[np.ndarray] = []
    lab_parts: list[np.ndarray] = []
    batches: list[AOPairBatch] = []
    offset = 0

    for l_a in range(ao_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = grps[l_a], grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = shell_pairs.expand_shell_pair_primitives(
                ga, gb, same_l
            )
            if len(pa_idx) == 0:
                continue
            ra_all = ga["prim_pos"][pa_idx]
            rb_all = gb["prim_pos"][pb_idx]
            al_all = ga["prim_exp"][pa_idx]
            be_all = gb["prim_exp"][pb_idx]
            p_all = al_all + be_all
            inv_p_all = 1.0 / p_all
            mu_d2_all = (al_all * be_all * inv_p_all) * np.sum((ra_all - rb_all) ** 2, axis=-1)
            keep = np.where(mu_d2_all < rmax)[0]
            if len(keep) == 0:
                continue

            ra = ra_all[keep]
            rb = rb_all[keep]
            al = al_all[keep]
            be = be_all[keep]
            ca = ga["prim_coef"][pa_idx[keep]]
            cb = gb["prim_coef"][pb_idx[keep]]
            p = p_all[keep]
            inv_p = inv_p_all[keep]
            kab = np.exp(-mu_d2_all[keep])
            p_pos = (al[:, None] * ra + be[:, None] * rb) * inv_p[:, None]

            ex = hermite.hermite_e_1d_np(
                l_a, l_b, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], 0.5 * inv_p
            )
            ey = hermite.hermite_e_1d_np(
                l_a, l_b, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], 0.5 * inv_p
            )
            ez = hermite.hermite_e_1d_np(
                l_a, l_b, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], 0.5 * inv_p
            )

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            scales_a = shell_pairs.comp_axial_scales(l_a, normalize)
            scales_b = shell_pairs.comp_axial_scales(l_b, normalize)
            pref_v = ca * cb * kab * (2.0 * PI * inv_p)
            r_dim = 10 if (l_a + l_b) <= 2 else (35 if (l_a + l_b) <= 4 else 84)

            e_mat = np.zeros((len(keep), deg_a, deg_b, r_dim), dtype=np.float64)
            zeros = np.zeros(len(keep), dtype=np.float64)
            for ia_c, (ix, iy, iz_c) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[ia_c]
                for ib_c, (jx, jy, jz_c) in enumerate(CARTESIAN_POWERS[l_b]):
                    w_ab = pref_v * (sa * scales_b[ib_c])
                    for t in range(ix + jx + 1):
                        ext = ex.get((ix, jx, t), zeros)
                        for u in range(iy + jy + 1):
                            eyu = ey.get((iy, jy, u), zeros)
                            for v in range(iz_c + jz_c + 1):
                                ezv = ez.get((iz_c, jz_c, v), zeros)
                                e_mat[:, ia_c, ib_c, hermite.TUV_INDEX_L6[(t, u, v)]] = (
                                    w_ab * ext * eyu * ezv
                                )

            n_k = len(keep)
            pos_parts.append(p_pos)
            exp_parts.append(p)
            lab_parts.append(np.full(n_k, l_a + l_b, dtype=np.int32))
            batches.append({
                "l_a": l_a,
                "l_b": l_b,
                "same_l": same_l,
                "offset": offset,
                "n_keep": n_k,
                "r_dim": r_dim,
                "deg_a": deg_a,
                "deg_b": deg_b,
                "sp_k": sp_id[keep],
                "sh_a": sh_a,
                "sh_b": sh_b,
                "fa_starts": ga["shell_func_start"][sh_a],
                "fb_starts": gb["shell_func_start"][sh_b],
                "e_mat": e_mat,
            })
            offset += n_k

    if not pos_parts:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int32),
            [],
        )
    return (
        np.concatenate(pos_parts, axis=0),
        np.concatenate(exp_parts, axis=0),
        np.concatenate(lab_parts, axis=0),
        batches,
    )


def scatter_moments_to_ao(
    m: int,
    batches: Sequence[AOPairBatch],
    m_moments: np.ndarray,
) -> np.ndarray:
    """Scatters `(N_p, r_dim)` Hermite electrostatic moments into a symmetric `(M, M)` AO matrix.

    Args:
      m: Number of AO basis functions `M`.
      batches: Shell-pair batch metadata returned by `precompute_ao_pair_table`.
      m_moments: Per-pair Hermite electrostatic moments of shape `(N_p, >=r_dim)`.

    Returns:
      Symmetric AO operator matrix of shape `(M, M)`, dtype `float64`.
    """
    v_ao = np.zeros((m, m), dtype=np.float64)
    for b in batches:
        m_blk = m_moments[b["offset"] : b["offset"] + b["n_keep"], : b["r_dim"]]
        v_prim = np.einsum("kr,kabr->kab", m_blk, b["e_mat"])
        n_sp = len(b["sh_a"])
        v_sp = np.zeros((n_sp, b["deg_a"], b["deg_b"]), dtype=np.float64)
        np.add.at(v_sp, b["sp_k"], v_prim)
        shell_pairs.scatter_shell_blocks_to_matrix(
            v_ao, v_sp, b["fa_starts"], b["fb_starts"], b["deg_a"], b["deg_b"], b["same_l"]
        )
    return 0.5 * (v_ao + v_ao.T)
