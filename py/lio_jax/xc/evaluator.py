"""XC energy, Fock potential, line-search, and nuclear gradient evaluators.

Drives closed-shell and open-shell XC evaluation across all cache tiers
(single-block eager, scan eager, Pallas block-sparse, hybrid sparse, streaming),
plus exact analytical grid-weight and basis nuclear gradients.
"""

from __future__ import annotations

from functools import partial
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.basis import BasisSetData, cartesian_axial_scale
from lio_jax.core.constants import ANG_DEG, CARTESIAN_POWERS
from lio_jax.xc.cache import (
    XCCache,
    compute_radial_block,
    reconstruct_all_basis_block,
    reconstruct_sparse_tile,
)
from lio_jax.xc.functionals import (
    get_pbe_ibp_fn,
    get_pbe_pointwise_fn,
    pbe_closed_exc_and_jgp_grad,
    pbe_closed_pointwise,
    pbe_closed_scalars,
    pbe_open_exc_and_jgp_grad,
    pbe_open_pointwise,
    pbe_open_scalars,
)
from lio_jax.xc.grid import GridGroup, compute_becke_weight_gradient
from lio_jax.xc.pallas_kernels import (
    evaluate_pallas_xc_closed,
    evaluate_pallas_xc_forces,
    evaluate_pallas_xc_open,
)

__all__ = [
    "eval_block_closed",
    "eval_block_open",
    "evaluate_xc_closed",
    "evaluate_xc_open",
    "prepare_xc_line_search_closed",
    "prepare_xc_line_search_open",
    "eval_xc_line_search_prepared",
    "evaluate_xc_forces",
    "compute_exact_xc_grid_forces",
]


def _contract_density_2d_gemm(
    p_mat: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    u4 = jnp.matmul(
        phi4.reshape(4 * p_len, m_len),
        p_mat,
        precision=jax.lax.Precision.HIGHEST,
    ).reshape(4, p_len, m_len)

    phi = phi4[0]
    gx, gy, gz = phi4[1], phi4[2], phi4[3]
    v0 = u4[0]
    big_gx, big_gy, big_gz = u4[1], u4[2], u4[3]

    rho = jnp.sum(phi * v0, axis=-1)
    grad = 2.0 * jnp.stack([
        jnp.sum(gx * v0, axis=-1),
        jnp.sum(gy * v0, axis=-1),
        jnp.sum(gz * v0, axis=-1),
    ], axis=-1)
    dd1 = 2.0 * jnp.stack([
        jnp.sum(gx * big_gx + hess1[0] * v0, axis=-1),
        jnp.sum(gy * big_gy + hess1[1] * v0, axis=-1),
        jnp.sum(gz * big_gz + hess1[2] * v0, axis=-1),
    ], axis=-1)
    dd2 = 2.0 * jnp.stack([
        jnp.sum(gx * big_gy + hess2[0] * v0, axis=-1),
        jnp.sum(gx * big_gz + hess2[1] * v0, axis=-1),
        jnp.sum(gy * big_gz + hess2[2] * v0, axis=-1),
    ], axis=-1)
    return rho, grad, dd1, dd2


def _contract_density_open_2d_gemm(
    pa_mat: jax.Array,
    pb_mat: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
]:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    p_ab = jnp.concatenate([pa_mat, pb_mat], axis=1)
    u4_ab = jnp.matmul(
        phi4.reshape(4 * p_len, m_len),
        p_ab,
        precision=jax.lax.Precision.HIGHEST,
    ).reshape(4, p_len, 2 * m_len)

    phi = phi4[0]
    gx, gy, gz = phi4[1], phi4[2], phi4[3]

    def _from_u4(u4_s: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        v0 = u4_s[0]
        big_gx, big_gy, big_gz = u4_s[1], u4_s[2], u4_s[3]
        rho = jnp.sum(phi * v0, axis=-1)
        grad = 2.0 * jnp.stack([
            jnp.sum(gx * v0, axis=-1),
            jnp.sum(gy * v0, axis=-1),
            jnp.sum(gz * v0, axis=-1),
        ], axis=-1)
        dd1 = 2.0 * jnp.stack([
            jnp.sum(gx * big_gx + hess1[0] * v0, axis=-1),
            jnp.sum(gy * big_gy + hess1[1] * v0, axis=-1),
            jnp.sum(gz * big_gz + hess1[2] * v0, axis=-1),
        ], axis=-1)
        dd2 = 2.0 * jnp.stack([
            jnp.sum(gx * big_gy + hess2[0] * v0, axis=-1),
            jnp.sum(gx * big_gz + hess2[1] * v0, axis=-1),
            jnp.sum(gy * big_gz + hess2[2] * v0, axis=-1),
        ], axis=-1)
        return rho, grad, dd1, dd2

    return _from_u4(u4_ab[:, :, :m_len]), _from_u4(u4_ab[:, :, m_len:])


def _density_from_psi4(
    psi4_s: jax.Array,
    c_occ_s: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    p0, gx_p, gy_p, gz_p = psi4_s[0], psi4_s[1], psi4_s[2], psi4_s[3]
    v0 = jnp.matmul(p0, c_occ_s.T, precision=jax.lax.Precision.HIGHEST)
    rho = jnp.sum(p0 * p0, axis=-1)
    grad = 2.0 * jnp.stack([
        jnp.sum(gx_p * p0, axis=-1),
        jnp.sum(gy_p * p0, axis=-1),
        jnp.sum(gz_p * p0, axis=-1),
    ], axis=-1)
    dd1 = 2.0 * jnp.stack([
        jnp.sum(gx_p * gx_p, axis=-1) + jnp.sum(hess1[0] * v0, axis=-1),
        jnp.sum(gy_p * gy_p, axis=-1) + jnp.sum(hess1[1] * v0, axis=-1),
        jnp.sum(gz_p * gz_p, axis=-1) + jnp.sum(hess1[2] * v0, axis=-1),
    ], axis=-1)
    dd2 = 2.0 * jnp.stack([
        jnp.sum(gx_p * gy_p, axis=-1) + jnp.sum(hess2[0] * v0, axis=-1),
        jnp.sum(gx_p * gz_p, axis=-1) + jnp.sum(hess2[1] * v0, axis=-1),
        jnp.sum(gy_p * gz_p, axis=-1) + jnp.sum(hess2[2] * v0, axis=-1),
    ], axis=-1)
    return rho, grad, dd1, dd2


def _contract_mo_closed_2d_gemm(
    c_occ: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    n_occ = c_occ.shape[1]
    psi4 = jnp.matmul(
        phi4.reshape(4 * p_len, m_len),
        c_occ,
        precision=jax.lax.Precision.HIGHEST,
    ).reshape(4, p_len, n_occ)
    return _density_from_psi4(psi4, c_occ, hess1, hess2)


def _contract_mo_open_2d_gemm(
    ca_occ: jax.Array,
    cb_occ: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
]:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    na = ca_occ.shape[1]
    nb = cb_occ.shape[1]
    c_ab = jnp.concatenate([ca_occ, cb_occ], axis=1)
    psi4 = jnp.matmul(
        phi4.reshape(4 * p_len, m_len),
        c_ab,
        precision=jax.lax.Precision.HIGHEST,
    ).reshape(4, p_len, na + nb)
    return (
        _density_from_psi4(psi4[:, :, :na], ca_occ, hess1, hess2),
        _density_from_psi4(psi4[:, :, na:], cb_occ, hess1, hess2),
    )


def _spin_scalars_from_u4(
    u4_s: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
) -> tuple[jax.Array, ...]:
    phi, gx, gy, gz = phi4[0], phi4[1], phi4[2], phi4[3]
    v0, bgx, bgy, bgz = u4_s[0], u4_s[1], u4_s[2], u4_s[3]
    return (
        jnp.sum(phi * v0, axis=-1),
        2.0 * jnp.sum(gx * v0, axis=-1),
        2.0 * jnp.sum(gy * v0, axis=-1),
        2.0 * jnp.sum(gz * v0, axis=-1),
        2.0 * jnp.sum(gx * bgx + hess1[0] * v0, axis=-1),
        2.0 * jnp.sum(gy * bgy + hess1[1] * v0, axis=-1),
        2.0 * jnp.sum(gz * bgz + hess1[2] * v0, axis=-1),
        2.0 * jnp.sum(gx * bgy + hess2[0] * v0, axis=-1),
        2.0 * jnp.sum(gx * bgz + hess2[1] * v0, axis=-1),
        2.0 * jnp.sum(gy * bgz + hess2[2] * v0, axis=-1),
    )


def _xc_matmul(a: jax.Array, b: jax.Array, dot_prec: str = "highest") -> jax.Array:
    if dot_prec == "bf16":
        return jnp.matmul(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
    if dot_prec == "tf32":
        return jnp.matmul(a, b, precision=jax.lax.DotAlgorithmPreset.TF32_TF32_F32)
    return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)


def _scalars_from_psi4(
    psi4_s: jax.Array,
    c_occ_s: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    dot_prec: str = "highest",
) -> tuple[jax.Array, ...]:
    p0, gx_p, gy_p, gz_p = psi4_s[0], psi4_s[1], psi4_s[2], psi4_s[3]
    v0 = _xc_matmul(p0, c_occ_s.T, dot_prec)
    return (
        jnp.sum(p0 * p0, axis=-1),
        2.0 * jnp.sum(gx_p * p0, axis=-1),
        2.0 * jnp.sum(gy_p * p0, axis=-1),
        2.0 * jnp.sum(gz_p * p0, axis=-1),
        2.0 * (jnp.sum(gx_p * gx_p, axis=-1) + jnp.sum(hess1[0] * v0, axis=-1)),
        2.0 * (jnp.sum(gy_p * gy_p, axis=-1) + jnp.sum(hess1[1] * v0, axis=-1)),
        2.0 * (jnp.sum(gz_p * gz_p, axis=-1) + jnp.sum(hess1[2] * v0, axis=-1)),
        2.0 * (jnp.sum(gx_p * gy_p, axis=-1) + jnp.sum(hess2[0] * v0, axis=-1)),
        2.0 * (jnp.sum(gx_p * gz_p, axis=-1) + jnp.sum(hess2[1] * v0, axis=-1)),
        2.0 * (jnp.sum(gy_p * gz_p, axis=-1) + jnp.sum(hess2[2] * v0, axis=-1)),
    )


def eval_block_closed(
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    factor_or_p: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    if use_mo:
        psi4 = _xc_matmul(
            phi4.reshape(4 * p_len, m_len),
            factor_or_p,
            dot_prec,
        ).reshape(4, p_len, factor_or_p.shape[1])
        chans = _scalars_from_psi4(psi4, factor_or_p, hess1, hess2, dot_prec)
    else:
        u4 = _xc_matmul(
            phi4.reshape(4 * p_len, m_len),
            factor_or_p,
            dot_prec,
        ).reshape(4, p_len, m_len)
        chans = _spin_scalars_from_u4(u4, phi4, hess1, hess2)
    exc_pp, v_xc = pbe_closed_scalars(*chans, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta)

    e_blk = jnp.sum((w_c * chans[0] * exc_pp).astype(jnp.float64)) if need_energy else jnp.asarray(0.0, dtype=jnp.float64)
    if need_fock:
        phi = phi4[0]
        w_phi = (w_c * v_xc)[:, None] * phi
        v_blk = _xc_matmul(phi.T, w_phi, dot_prec).astype(jnp.float64)
    else:
        v_blk = jnp.zeros((m_len, m_len), dtype=jnp.float64)
    return e_blk, v_blk


def eval_block_open(
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    fa_in: jax.Array,
    fb_in: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    if use_mo:
        na = fa_in.shape[1]
        c_ab = jnp.concatenate([fa_in, fb_in], axis=1)
        psi4 = _xc_matmul(
            phi4.reshape(4 * p_len, m_len),
            c_ab,
            dot_prec,
        ).reshape(4, p_len, na + fb_in.shape[1])
        chans_a = _scalars_from_psi4(psi4[:, :, :na], fa_in, hess1, hess2, dot_prec)
        chans_b = _scalars_from_psi4(psi4[:, :, na:], fb_in, hess1, hess2, dot_prec)
    else:
        p_ab = jnp.concatenate([fa_in, fb_in], axis=1)
        u4_ab = _xc_matmul(
            phi4.reshape(4 * p_len, m_len),
            p_ab,
            dot_prec,
        ).reshape(4, p_len, 2 * m_len)
        chans_a = _spin_scalars_from_u4(u4_ab[:, :, :m_len], phi4, hess1, hess2)
        chans_b = _spin_scalars_from_u4(u4_ab[:, :, m_len:], phi4, hess1, hess2)
    exc_pp, vx_a, vx_b = pbe_open_scalars(*chans_a, *chans_b, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta)

    e_blk = (
        jnp.sum((w_c * (chans_a[0] + chans_b[0]) * exc_pp).astype(jnp.float64))
        if need_energy
        else jnp.asarray(0.0, dtype=jnp.float64)
    )
    if need_fock:
        phi = phi4[0]
        fa = (w_c * vx_a)[:, None] * phi
        fb = (w_c * vx_b)[:, None] * phi
        fab = jnp.concatenate([fa, fb], axis=1)
        vab_blk = _xc_matmul(phi.T, fab, dot_prec).astype(jnp.float64)
    else:
        vab_blk = jnp.zeros((m_len, 2 * m_len), dtype=jnp.float64)
    return e_blk, vab_blk


# ---------------------------------------------------------------------------
# Tier-1: Eager L2/VRAM Basis Kernels (Single-Block Non-Scan & Multi-Block Scan)
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("need_fock", "need_energy", "use_mo", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_xc_closed_eager_single(
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    factor_or_p: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    weights: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    return eval_block_closed(
        need_fock, need_energy, use_mo, factor_or_p, phi4, hess1, hess2, weights,
        omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
    )


@partial(jax.jit, static_argnames=("need_fock", "need_energy", "use_mo", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_xc_open_eager_single(
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    fa_in: jax.Array,
    fb_in: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    weights: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m = fa_in.shape[0]
    e_out, vab = eval_block_open(
        need_fock, need_energy, use_mo, fa_in, fb_in, phi4, hess1, hess2, weights,
        omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
    )
    return e_out, vab[:, :m], vab[:, m:]


@partial(jax.jit, static_argnames=("need_fock", "need_energy", "use_mo", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_closed_eager(
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    factor_or_p: jax.Array,
    phi4_blks: jax.Array,
    hess1_blks: jax.Array,
    hess2_blks: jax.Array,
    w_blks: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    m = factor_or_p.shape[0]
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    v0 = jnp.zeros((m, m), dtype=jnp.float64)

    def step_fn(carry, xs):
        e_acc, v_acc = carry
        p4, h1, h2, wc = xs
        de, dv = eval_block_closed(
            need_fock, need_energy, use_mo, factor_or_p, p4, h1, h2, wc,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        return (e_acc + de, v_acc + dv), None

    (e_out, v_out), _ = jax.lax.scan(step_fn, (e0, v0), (phi4_blks, hess1_blks, hess2_blks, w_blks))
    return e_out, v_out


@partial(jax.jit, static_argnames=("need_fock", "need_energy", "use_mo", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_open_eager(
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    fa_in: jax.Array,
    fb_in: jax.Array,
    phi4_blks: jax.Array,
    hess1_blks: jax.Array,
    hess2_blks: jax.Array,
    w_blks: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m = fa_in.shape[0]
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    vab0 = jnp.zeros((m, 2 * m), dtype=jnp.float64)

    def step_fn(carry, xs):
        e_acc, vab_acc = carry
        p4, h1, h2, wc = xs
        de, dvab = eval_block_open(
            need_fock, need_energy, use_mo, fa_in, fb_in, p4, h1, h2, wc,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        return (e_acc + de, vab_acc + dvab), None

    (e_out, vab_out), _ = jax.lax.scan(step_fn, (e0, vab0), (phi4_blks, hess1_blks, hess2_blks, w_blks))
    return e_out, vab_out[:, :m], vab_out[:, m:]


# ---------------------------------------------------------------------------
# Tier-2: `PointGroup`-Pruned Sparse (`M_SPARSE=256`) + Core Dense Kernels
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("dtype", "need_fock", "need_energy", "use_mo", "dot_prec", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_closed_sparse(
    dtype: jnp.dtype,
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    factor_or_p: jax.Array,
    sp_points: jax.Array,
    sp_weights: jax.Array,
    sp_sh_centers: jax.Array,
    sp_rad: jax.Array | None,
    sp_sh_exps: jax.Array | None,
    sp_sh_coefs: jax.Array | None,
    sp_loc_sh: jax.Array,
    sp_powers: jax.Array,
    sp_scales: jax.Array,
    sp_gidx: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    m = factor_or_p.shape[0]
    m_cap = sp_gidx.shape[1]
    m_ext = m + m_cap
    if use_mo:
        in_pad = jnp.pad(factor_or_p, ((0, m_cap), (0, 0)))
    else:
        in_pad = jnp.pad(factor_or_p, ((0, m_cap), (0, m_cap)))

    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    v0_ext = jnp.zeros((m_ext, m_ext), dtype=jnp.float64)

    def _eval_tile(carry, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c):
        e_acc, v_acc = carry
        phi4, hess1, hess2 = reconstruct_sparse_tile(dtype, pts_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c)
        loc_in = in_pad[gidx_c] if use_mo else in_pad[gidx_c[:, None], gidx_c[None, :]]
        de, dv_loc = eval_block_closed(
            need_fock, need_energy, use_mo, loc_in, phi4, hess1, hess2, w_c, dot_prec,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        if need_energy:
            e_acc = e_acc + de
        if need_fock:
            v_acc = v_acc.at[gidx_c[:, None], gidx_c[None, :]].add(dv_loc)
        return (e_acc, v_acc), None

    if sp_rad is not None:
        (e_out, v_ext), _ = jax.lax.scan(
            lambda c, xs: _eval_tile(c, *xs),
            (e0, v0_ext),
            (sp_points, sp_weights, sp_sh_centers, sp_rad, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    else:
        assert sp_sh_exps is not None and sp_sh_coefs is not None
        def step_stream(carry, xs):
            pts_c, w_c, ctr_c, exp_c, cof_c, lsh_c, pwr_c, scl_c, gidx_c = xs
            rad_c = compute_radial_block(dtype, pts_c, ctr_c, exp_c, cof_c)
            return _eval_tile(carry, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c)
        (e_out, v_ext), _ = jax.lax.scan(
            step_stream,
            (e0, v0_ext),
            (sp_points, sp_weights, sp_sh_centers, sp_sh_exps, sp_sh_coefs, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    return e_out, v_ext[:m, :m]


@partial(jax.jit, static_argnames=("dtype", "need_fock", "need_energy", "use_mo", "dot_prec", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_open_sparse(
    dtype: jnp.dtype,
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    fa_in: jax.Array,
    fb_in: jax.Array,
    sp_points: jax.Array,
    sp_weights: jax.Array,
    sp_sh_centers: jax.Array,
    sp_rad: jax.Array | None,
    sp_sh_exps: jax.Array | None,
    sp_sh_coefs: jax.Array | None,
    sp_loc_sh: jax.Array,
    sp_powers: jax.Array,
    sp_scales: jax.Array,
    sp_gidx: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m = fa_in.shape[0]
    m_cap = sp_gidx.shape[1]
    m_ext = m + m_cap
    if use_mo:
        fa_pad = jnp.pad(fa_in, ((0, m_cap), (0, 0)))
        fb_pad = jnp.pad(fb_in, ((0, m_cap), (0, 0)))
    else:
        fa_pad = jnp.pad(fa_in, ((0, m_cap), (0, m_cap)))
        fb_pad = jnp.pad(fb_in, ((0, m_cap), (0, m_cap)))

    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    va0 = jnp.zeros((m_ext, m_ext), dtype=jnp.float64)
    vb0 = jnp.zeros((m_ext, m_ext), dtype=jnp.float64)

    def _eval_tile(carry, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c):
        e_acc, va_acc, vb_acc = carry
        phi4, hess1, hess2 = reconstruct_sparse_tile(dtype, pts_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c)
        if use_mo:
            fa_loc = fa_pad[gidx_c]
            fb_loc = fb_pad[gidx_c]
        else:
            fa_loc = fa_pad[gidx_c[:, None], gidx_c[None, :]]
            fb_loc = fb_pad[gidx_c[:, None], gidx_c[None, :]]
        de, dvab_loc = eval_block_open(
            need_fock, need_energy, use_mo, fa_loc, fb_loc, phi4, hess1, hess2, w_c, dot_prec,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        if need_energy:
            e_acc = e_acc + de
        if need_fock:
            r_idx = gidx_c[:, None]
            c_idx = gidx_c[None, :]
            va_acc = va_acc.at[r_idx, c_idx].add(dvab_loc[:, :m_cap])
            vb_acc = vb_acc.at[r_idx, c_idx].add(dvab_loc[:, m_cap:])
        return (e_acc, va_acc, vb_acc), None

    if sp_rad is not None:
        (e_out, va_ext, vb_ext), _ = jax.lax.scan(
            lambda c, xs: _eval_tile(c, *xs),
            (e0, va0, vb0),
            (sp_points, sp_weights, sp_sh_centers, sp_rad, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    else:
        assert sp_sh_exps is not None and sp_sh_coefs is not None
        def step_stream(carry, xs):
            pts_c, w_c, ctr_c, exp_c, cof_c, lsh_c, pwr_c, scl_c, gidx_c = xs
            rad_c = compute_radial_block(dtype, pts_c, ctr_c, exp_c, cof_c)
            return _eval_tile(carry, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c)
        (e_out, va_ext, vb_ext), _ = jax.lax.scan(
            step_stream,
            (e0, va0, vb0),
            (sp_points, sp_weights, sp_sh_centers, sp_sh_exps, sp_sh_coefs, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    return e_out, va_ext[:m, :m], vb_ext[:m, :m]


@partial(jax.jit, static_argnames=("normalize", "dtype", "need_fock", "need_energy", "use_mo", "dot_prec", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_closed_cached(
    normalize: bool,
    dtype: jnp.dtype,
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    factor_or_p: jax.Array,
    points: jax.Array,
    weights: jax.Array,
    s_ctr: jax.Array, rad_s: jax.Array,
    p_ctr: jax.Array, rad_p: jax.Array,
    d_ctr: jax.Array, rad_d: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    m = factor_or_p.shape[0]
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    v0_mat = jnp.zeros((m, m), dtype=jnp.float64)

    def step_fn(carry: tuple[jax.Array, jax.Array], xs: tuple[jax.Array, ...]):
        e_acc, v_acc = carry
        pts_c, w_c, rs_c, rp_c, rd_c = xs
        phi4, hess1, hess2 = reconstruct_all_basis_block(
            normalize, dtype, pts_c, s_ctr, rs_c, p_ctr, rp_c, d_ctr, rd_c
        )
        de, dv = eval_block_closed(
            need_fock, need_energy, use_mo, factor_or_p, phi4, hess1, hess2, w_c, dot_prec,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        return (e_acc + de, v_acc + dv), None

    (e_out, v_out), _ = jax.lax.scan(
        step_fn, (e0, v0_mat), (points, weights, rad_s, rad_p, rad_d)
    )
    return e_out, v_out


@partial(jax.jit, static_argnames=("normalize", "dtype", "need_fock", "need_energy", "use_mo", "dot_prec", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_open_cached(
    normalize: bool,
    dtype: jnp.dtype,
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    fa_in: jax.Array,
    fb_in: jax.Array,
    points: jax.Array,
    weights: jax.Array,
    s_ctr: jax.Array, rad_s: jax.Array,
    p_ctr: jax.Array, rad_p: jax.Array,
    d_ctr: jax.Array, rad_d: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m = fa_in.shape[0]
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    vab0 = jnp.zeros((m, 2 * m), dtype=jnp.float64)

    def step_fn(carry: tuple[jax.Array, jax.Array], xs: tuple[jax.Array, ...]):
        e_acc, vab_acc = carry
        pts_c, w_c, rs_c, rp_c, rd_c = xs
        phi4, hess1, hess2 = reconstruct_all_basis_block(
            normalize, dtype, pts_c, s_ctr, rs_c, p_ctr, rp_c, d_ctr, rd_c
        )
        de, dvab = eval_block_open(
            need_fock, need_energy, use_mo, fa_in, fb_in, phi4, hess1, hess2, w_c, dot_prec,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        return (e_acc + de, vab_acc + dvab), None

    (e_out, vab_out), _ = jax.lax.scan(
        step_fn, (e0, vab0), (points, weights, rad_s, rad_p, rad_d)
    )
    return e_out, vab_out[:, :m], vab_out[:, m:]


@partial(jax.jit, static_argnames=("normalize", "dtype", "need_fock", "need_energy", "use_mo", "dot_prec", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_closed_streaming(
    normalize: bool,
    dtype: jnp.dtype,
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    factor_or_p: jax.Array,
    points: jax.Array,
    weights: jax.Array,
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    m = factor_or_p.shape[0]
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    v0_mat = jnp.zeros((m, m), dtype=jnp.float64)

    def step_fn(carry: tuple[jax.Array, jax.Array], xs: tuple[jax.Array, jax.Array]):
        e_acc, v_acc = carry
        pts_c, w_c = xs
        rs_c = compute_radial_block(dtype, pts_c, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rp_c = compute_radial_block(dtype, pts_c, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rd_c = compute_radial_block(dtype, pts_c, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        phi4, hess1, hess2 = reconstruct_all_basis_block(
            normalize, dtype, pts_c, s_ctr, rs_c, p_ctr, rp_c, d_ctr, rd_c
        )
        de, dv = eval_block_closed(
            need_fock, need_energy, use_mo, factor_or_p, phi4, hess1, hess2, w_c, dot_prec,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        return (e_acc + de, v_acc + dv), None

    (e_out, v_out), _ = jax.lax.scan(step_fn, (e0, v0_mat), (points, weights))
    return e_out, v_out


@partial(jax.jit, static_argnames=("normalize", "dtype", "need_fock", "need_energy", "use_mo", "dot_prec", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_open_streaming(
    normalize: bool,
    dtype: jnp.dtype,
    need_fock: bool,
    need_energy: bool,
    use_mo: bool,
    fa_in: jax.Array,
    fb_in: jax.Array,
    points: jax.Array,
    weights: jax.Array,
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array,
    dot_prec: str = "highest",
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m = fa_in.shape[0]
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    vab0 = jnp.zeros((m, 2 * m), dtype=jnp.float64)

    def step_fn(carry: tuple[jax.Array, jax.Array], xs: tuple[jax.Array, jax.Array]):
        e_acc, vab_acc = carry
        pts_c, w_c = xs
        rs_c = compute_radial_block(dtype, pts_c, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rp_c = compute_radial_block(dtype, pts_c, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        rd_c = compute_radial_block(dtype, pts_c, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
        phi4, hess1, hess2 = reconstruct_all_basis_block(
            normalize, dtype, pts_c, s_ctr, rs_c, p_ctr, rp_c, d_ctr, rd_c
        )
        de, dvab = eval_block_open(
            need_fock, need_energy, use_mo, fa_in, fb_in, phi4, hess1, hess2, w_c, dot_prec,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        return (e_acc + de, vab_acc + dvab), None

    (e_out, vab_out), _ = jax.lax.scan(step_fn, (e0, vab0), (points, weights))
    return e_out, vab_out[:, :m], vab_out[:, m:]


# ---------------------------------------------------------------------------
# Public Dispatchers: `evaluate_xc_closed`, `evaluate_xc_open`, `evaluate_xc_forces`
# ---------------------------------------------------------------------------

@jax.jit
def _symmetrize_fock(v: jax.Array) -> jax.Array:
    """Fused symmetrization to avoid eager v.T + v + 0.5* temporaries on large N."""
    return 0.5 * (v + v.T)


def evaluate_xc_closed(
    cache: XCCache,
    rho_ao: jax.Array | np.ndarray,
    need_fock: bool = True,
    need_energy: bool = True,
    mo_occ: jax.Array | np.ndarray | None = None,
    dot_prec: str = "highest",
) -> tuple[jax.Array, jax.Array | None]:
    """Evaluate closed-shell DFT exchange-correlation energy and symmetric AO potential.

    Dispatches across Pallas block-sparse, L2-resident eager, hybrid sparse, and
    streaming grid tiers. When ``mo_occ`` is provided (scaled by ``sqrt(2)`` so
    ``rho_ao = mo_occ @ mo_occ.T``), uses occupied-MO contraction for lower FLOPs.

    Args:
        cache: Prebuilt :class:`XCCache` carrying grid weights, basis values, and
            functional/range-separation metadata.
        rho_ao: Symmetric closed-shell total AO density ``(M, M)`` (``Tr(P S) = N_elec``).
        need_fock: Whether to assemble and return ``V_xc`` ``(M, M)``.
        need_energy: Whether to compute scalar ``E_xc`` in Hartree.
        mo_occ: Optional scaled occupied MOs ``(M, n_occ)`` satisfying ``rho_ao = C C^T``.
        dot_prec: JAX matmul precision tag (``"highest"`` enforces true IEEE FP32).

    Returns:
        Tuple ``(e_xc, v_xc)`` in Hartree (``float64``), where ``v_xc`` is
        symmetric ``(M, M)`` or ``None`` when ``need_fock=False``.
    """
    if cache.mode == "empty":
        z0 = jnp.asarray(0.0, dtype=jnp.float64)
        return z0, (jnp.zeros((cache.m, cache.m), dtype=jnp.float64) if need_fock else None)

    rs_kw = {"omega_rs": cache.omega_rs, "hf_alpha": cache.hf_alpha, "hf_beta": cache.hf_beta}

    if cache.mode == "pallas_sparse":
        assert cache.pallas_data is not None
        pbe_fn = get_pbe_pointwise_fn(False, cache.omega_rs, cache.hf_alpha, cache.hf_beta)
        ibp_fn = get_pbe_ibp_fn(False, cache.omega_rs, cache.hf_alpha, cache.hf_beta) if cache.pallas_data.ibp_mode else None
        return evaluate_pallas_xc_closed(
            cache.pallas_data,
            pbe_fn,
            rho_ao,
            need_fock=need_fock,
            need_energy=need_energy,
            mo_occ=mo_occ,
            dot_prec=dot_prec,
            ibp_closed_fn=ibp_fn,
        )

    use_mo = mo_occ is not None and mo_occ.shape[1] > 0
    in_arg = jnp.asarray(mo_occ if use_mo else rho_ao, dtype=cache.dtype)

    if cache.mode == "eager_single":
        assert cache.eager_phi4 is not None and cache.eager_hess1 is not None and cache.eager_hess2 is not None and cache.eager_weights is not None
        e_tot, v_xc = _eval_xc_closed_eager_single(
            need_fock, need_energy, use_mo, in_arg,
            cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights,
            **rs_kw,
        )
    elif cache.mode == "eager_scan":
        assert cache.eager_phi4 is not None and cache.eager_hess1 is not None and cache.eager_hess2 is not None and cache.eager_weights is not None
        e_tot, v_xc = _scan_xc_closed_eager(
            need_fock, need_energy, use_mo, in_arg,
            cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights,
            **rs_kw,
        )
    else:
        e_tot = jnp.asarray(0.0, dtype=jnp.float64)
        v_xc: jax.Array | None = None
        for tier in cache.sparse_tiers:
            e_sp, v_sp = _scan_xc_closed_sparse(
                cache.dtype, need_fock, need_energy, use_mo, in_arg,
                tier.points, tier.weights, tier.sh_centers, tier.rad, tier.sh_exps, tier.sh_coefs,
                tier.func_loc_sh, tier.func_powers, tier.func_scales, tier.func_gidx,
                dot_prec=dot_prec, **rs_kw,
            )
            e_tot = e_tot + e_sp
            if need_fock:
                v_xc = v_sp if v_xc is None else (v_xc + v_sp)

        if cache.points.shape[0] > 0:
            if cache.rad_s is not None and cache.rad_p is not None and cache.rad_d is not None:
                e_c, v_c = _scan_xc_closed_cached(
                    cache.normalize, cache.dtype, need_fock, need_energy, use_mo,
                    in_arg, cache.points, cache.weights,
                    cache.s_centers, cache.rad_s,
                    cache.p_centers, cache.rad_p,
                    cache.d_centers, cache.rad_d,
                    dot_prec=dot_prec, **rs_kw,
                )
            else:
                e_c, v_c = _scan_xc_closed_streaming(
                    cache.normalize, cache.dtype, need_fock, need_energy, use_mo,
                    in_arg, cache.points, cache.weights,
                    cache.s_centers, cache.s_exps, cache.s_coefs,
                    cache.p_centers, cache.p_exps, cache.p_coefs,
                    cache.d_centers, cache.d_exps, cache.d_coefs,
                    dot_prec=dot_prec, **rs_kw,
                )
            e_tot = e_tot + e_c
            if need_fock:
                v_xc = v_c if v_xc is None else (v_xc + v_c)

        if need_fock and v_xc is None:
            v_xc = jnp.zeros((cache.m, cache.m), dtype=jnp.float64)

    if not need_fock:
        return e_tot, None
    assert v_xc is not None
    return e_tot, _symmetrize_fock(v_xc)


def evaluate_xc_open(
    cache: XCCache,
    rho_a: jax.Array | np.ndarray,
    rho_b: jax.Array | np.ndarray,
    need_fock: bool = True,
    need_energy: bool = True,
    mo_occ_a: jax.Array | np.ndarray | None = None,
    mo_occ_b: jax.Array | np.ndarray | None = None,
    dot_prec: str = "highest",
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Evaluate unrestricted open-shell XC energy and ``(V_xc_a, V_xc_b)`` potentials.

    Args:
        cache: Prebuilt :class:`XCCache`.
        rho_a: Alpha spin AO density ``(M, M)`` (``Tr(P_a S) = N_alpha``).
        rho_b: Beta spin AO density ``(M, M)`` (``Tr(P_b S) = N_beta``).
        need_fock: Whether to assemble ``(V_xc_a, V_xc_b)``.
        need_energy: Whether to evaluate scalar ``E_xc`` in Hartree.
        mo_occ_a: Optional occupied alpha MOs ``(M, n_alpha)`` (``rho_a = C_a C_a^T``).
        mo_occ_b: Optional occupied beta MOs ``(M, n_beta)`` (``rho_b = C_b C_b^T``).
        dot_prec: JAX matmul precision tag (``"highest"`` enforces IEEE FP32).

    Returns:
        Tuple ``(e_xc, v_xc_a, v_xc_b)`` in Hartree (``float64``); potentials are
        symmetric ``(M, M)`` or ``None`` when ``need_fock=False``.
    """
    if cache.mode == "empty":
        z0 = jnp.asarray(0.0, dtype=jnp.float64)
        zm = jnp.zeros((cache.m, cache.m), dtype=jnp.float64) if need_fock else None
        return z0, zm, zm

    rs_kw = {"omega_rs": cache.omega_rs, "hf_alpha": cache.hf_alpha, "hf_beta": cache.hf_beta}

    if cache.mode == "pallas_sparse":
        assert cache.pallas_data is not None
        pbe_fn = get_pbe_pointwise_fn(True, cache.omega_rs, cache.hf_alpha, cache.hf_beta)
        ibp_fn = get_pbe_ibp_fn(True, cache.omega_rs, cache.hf_alpha, cache.hf_beta) if cache.pallas_data.ibp_mode else None
        return evaluate_pallas_xc_open(
            cache.pallas_data,
            pbe_fn,
            rho_a,
            rho_b,
            need_fock=need_fock,
            need_energy=need_energy,
            mo_occ_a=mo_occ_a,
            mo_occ_b=mo_occ_b,
            dot_prec=dot_prec,
            ibp_open_fn=ibp_fn,
        )

    use_mo = (
        mo_occ_a is not None
        and mo_occ_b is not None
        and mo_occ_a.shape[1] > 0
        and mo_occ_b.shape[1] > 0
    )
    fa_in = jnp.asarray(mo_occ_a if use_mo else rho_a, dtype=cache.dtype)
    fb_in = jnp.asarray(mo_occ_b if use_mo else rho_b, dtype=cache.dtype)

    if cache.mode == "eager_single":
        assert cache.eager_phi4 is not None and cache.eager_hess1 is not None and cache.eager_hess2 is not None and cache.eager_weights is not None
        e_tot, va, vb = _eval_xc_open_eager_single(
            need_fock, need_energy, use_mo, fa_in, fb_in,
            cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights,
            **rs_kw,
        )
    elif cache.mode == "eager_scan":
        assert cache.eager_phi4 is not None and cache.eager_hess1 is not None and cache.eager_hess2 is not None and cache.eager_weights is not None
        e_tot, va, vb = _scan_xc_open_eager(
            need_fock, need_energy, use_mo, fa_in, fb_in,
            cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights,
            **rs_kw,
        )
    else:
        e_tot = jnp.asarray(0.0, dtype=jnp.float64)
        va = jnp.zeros((cache.m, cache.m), dtype=jnp.float64)
        vb = jnp.zeros((cache.m, cache.m), dtype=jnp.float64)
        for tier in cache.sparse_tiers:
            e_sp, va_sp, vb_sp = _scan_xc_open_sparse(
                cache.dtype, need_fock, need_energy, use_mo, fa_in, fb_in,
                tier.points, tier.weights, tier.sh_centers, tier.rad, tier.sh_exps, tier.sh_coefs,
                tier.func_loc_sh, tier.func_powers, tier.func_scales, tier.func_gidx,
                dot_prec=dot_prec, **rs_kw,
            )
            e_tot = e_tot + e_sp
            if need_fock:
                va = va + va_sp
                vb = vb + vb_sp

        if cache.points.shape[0] > 0:
            if cache.rad_s is not None and cache.rad_p is not None and cache.rad_d is not None:
                e_c, va_c, vb_c = _scan_xc_open_cached(
                    cache.normalize, cache.dtype, need_fock, need_energy, use_mo,
                    fa_in, fb_in, cache.points, cache.weights,
                    cache.s_centers, cache.rad_s,
                    cache.p_centers, cache.rad_p,
                    cache.d_centers, cache.rad_d,
                    dot_prec=dot_prec, **rs_kw,
                )
            else:
                e_c, va_c, vb_c = _scan_xc_open_streaming(
                    cache.normalize, cache.dtype, need_fock, need_energy, use_mo,
                    fa_in, fb_in, cache.points, cache.weights,
                    cache.s_centers, cache.s_exps, cache.s_coefs,
                    cache.p_centers, cache.p_exps, cache.p_coefs,
                    cache.d_centers, cache.d_exps, cache.d_coefs,
                    dot_prec=dot_prec, **rs_kw,
                )
            e_tot = e_tot + e_c
            if need_fock:
                va = va + va_c
                vb = vb + vb_c

    if not need_fock:
        return e_tot, None, None
    return e_tot, _symmetrize_fock(va), _symmetrize_fock(vb)


# ---------------------------------------------------------------------------
# Endpoint-Interpolated Multi-Lambda XC Energy (Rho Linear Search Fast Path)
# ---------------------------------------------------------------------------

def _density_grad_from_v0(
    v0: jax.Array,
    phi4: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return (
        jnp.sum(phi4[0] * v0, axis=-1),
        2.0 * jnp.sum(phi4[1] * v0, axis=-1),
        2.0 * jnp.sum(phi4[2] * v0, axis=-1),
        2.0 * jnp.sum(phi4[3] * v0, axis=-1),
    )


def _prep_ls_block_closed(
    p0: jax.Array, dp: jax.Array, phi4: jax.Array
) -> tuple[jax.Array, jax.Array]:
    m_len = phi4.shape[2]
    p0d = jnp.concatenate([p0, dp], axis=1)
    v0_0d = jnp.matmul(phi4[0], p0d, precision=jax.lax.Precision.HIGHEST)
    c0 = jnp.stack(_density_grad_from_v0(v0_0d[:, :m_len], phi4), axis=0)
    dc = jnp.stack(_density_grad_from_v0(v0_0d[:, m_len:], phi4), axis=0)
    return c0, dc


def _prep_ls_block_open(
    pa0: jax.Array, pb0: jax.Array, dpa: jax.Array, dpb: jax.Array, phi4: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    m_len = phi4.shape[2]
    p0d = jnp.concatenate([pa0, pb0, dpa, dpb], axis=1)
    v0_0d = jnp.matmul(phi4[0], p0d, precision=jax.lax.Precision.HIGHEST)
    ca0 = jnp.stack(_density_grad_from_v0(v0_0d[:, 0:m_len], phi4), axis=0)
    cb0 = jnp.stack(_density_grad_from_v0(v0_0d[:, m_len : 2 * m_len], phi4), axis=0)
    dca = jnp.stack(_density_grad_from_v0(v0_0d[:, 2 * m_len : 3 * m_len], phi4), axis=0)
    dcb = jnp.stack(_density_grad_from_v0(v0_0d[:, 3 * m_len : 4 * m_len], phi4), axis=0)
    return ca0, cb0, dca, dcb


def _eval_ls_scalars_closed(
    c0: jax.Array,
    dc: jax.Array,
    w_c: jax.Array,
    lambdas: jax.Array,
    use_f64: bool = False,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    dt = jnp.float64 if use_f64 else c0.dtype
    lam_b = lambdas[:, None].astype(dt)
    c_lam = tuple(c0[i][None, :].astype(dt) + lam_b * dc[i][None, :].astype(dt) for i in range(4))
    z = jnp.zeros_like(c_lam[0])
    exc_pp, _ = pbe_closed_scalars(
        *c_lam, z, z, z, z, z, z, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )
    return jnp.sum((w_c[None, :].astype(jnp.float64) * c_lam[0].astype(jnp.float64) * exc_pp.astype(jnp.float64)), axis=1)


def _eval_ls_scalars_open(
    ca0: jax.Array,
    cb0: jax.Array,
    dca: jax.Array,
    dcb: jax.Array,
    w_c: jax.Array,
    lambdas: jax.Array,
    use_f64: bool = False,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    dt = jnp.float64 if use_f64 else ca0.dtype
    lam_b = lambdas[:, None].astype(dt)
    ca_lam = tuple(ca0[i][None, :].astype(dt) + lam_b * dca[i][None, :].astype(dt) for i in range(4))
    cb_lam = tuple(cb0[i][None, :].astype(dt) + lam_b * dcb[i][None, :].astype(dt) for i in range(4))
    z = jnp.zeros_like(ca_lam[0])
    exc_pp, _, _ = pbe_open_scalars(
        *ca_lam, z, z, z, z, z, z, *cb_lam, z, z, z, z, z, z,
        omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
    )
    return jnp.sum(
        w_c[None, :].astype(jnp.float64) * (ca_lam[0].astype(jnp.float64) + cb_lam[0].astype(jnp.float64)) * exc_pp.astype(jnp.float64),
        axis=1,
    )


@jax.jit
def _prep_xc_ls_closed_single(p0: jax.Array, dp: jax.Array, phi4: jax.Array) -> tuple[jax.Array, jax.Array]:
    return _prep_ls_block_closed(p0, dp, phi4)


@jax.jit
def _prep_xc_ls_open_single(
    pa0: jax.Array, pb0: jax.Array, dpa: jax.Array, dpb: jax.Array, phi4: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return _prep_ls_block_open(pa0, pb0, dpa, dpb, phi4)


@jax.jit
def _prep_xc_ls_closed_scan(p0: jax.Array, dp: jax.Array, phi4_blks: jax.Array) -> tuple[jax.Array, jax.Array]:
    def step_fn(_, p4):
        return None, _prep_ls_block_closed(p0, dp, p4)

    _, (c0_blks, dc_blks) = jax.lax.scan(step_fn, None, phi4_blks)
    return c0_blks, dc_blks


@jax.jit
def _prep_xc_ls_open_scan(
    pa0: jax.Array, pb0: jax.Array, dpa: jax.Array, dpb: jax.Array, phi4_blks: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    def step_fn(_, p4):
        return None, _prep_ls_block_open(pa0, pb0, dpa, dpb, p4)

    _, (ca0_blks, cb0_blks, dca_blks, dcb_blks) = jax.lax.scan(step_fn, None, phi4_blks)
    return ca0_blks, cb0_blks, dca_blks, dcb_blks


@partial(jax.jit, static_argnames=("use_f64", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_xc_ls_closed_prepared_single(
    c0: jax.Array,
    dc: jax.Array,
    w_c: jax.Array,
    lambdas: jax.Array,
    use_f64: bool = False,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    return _eval_ls_scalars_closed(
        c0, dc, w_c, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


@partial(jax.jit, static_argnames=("use_f64", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_xc_ls_open_prepared_single(
    ca0: jax.Array,
    cb0: jax.Array,
    dca: jax.Array,
    dcb: jax.Array,
    w_c: jax.Array,
    lambdas: jax.Array,
    use_f64: bool = False,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    return _eval_ls_scalars_open(
        ca0, cb0, dca, dcb, w_c, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


@partial(jax.jit, static_argnames=("use_f64", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_xc_ls_closed_prepared_scan(
    c0_blks: jax.Array,
    dc_blks: jax.Array,
    w_blks: jax.Array,
    lambdas: jax.Array,
    use_f64: bool = False,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    e0 = jnp.zeros((lambdas.shape[0],), dtype=jnp.float64)

    def step_fn(e_acc, xs):
        c0, dc, wc = xs
        return (
            e_acc
            + _eval_ls_scalars_closed(
                c0, dc, wc, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
            ),
            None,
        )

    e_out, _ = jax.lax.scan(step_fn, e0, (c0_blks, dc_blks, w_blks))
    return e_out


@partial(jax.jit, static_argnames=("use_f64", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_xc_ls_open_prepared_scan(
    ca0_blks: jax.Array,
    cb0_blks: jax.Array,
    dca_blks: jax.Array,
    dcb_blks: jax.Array,
    w_blks: jax.Array,
    lambdas: jax.Array,
    use_f64: bool = False,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    e0 = jnp.zeros((lambdas.shape[0],), dtype=jnp.float64)

    def step_fn(e_acc, xs):
        ca0, cb0, dca, dcb, wc = xs
        return (
            e_acc
            + _eval_ls_scalars_open(
                ca0, cb0, dca, dcb, wc, lambdas, use_f64=use_f64,
                omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
            ),
            None,
        )

    e_out, _ = jax.lax.scan(step_fn, e0, (ca0_blks, cb0_blks, dca_blks, dcb_blks, w_blks))
    return e_out


def prepare_xc_line_search_closed(
    cache: XCCache,
    rho0: jax.Array,
    rho1: jax.Array,
) -> tuple[str, tuple[Any, ...]] | None:
    """Precompute `(c0, dc)` density/gradient scalars once per SCF step for fast multi-lambda XC line search."""
    if cache.mode not in ("eager_single", "eager_scan"):
        return None
    assert cache.eager_phi4 is not None and cache.eager_weights is not None
    p0 = jnp.asarray(rho0, dtype=cache.dtype)
    dp = jnp.asarray(rho1 - rho0, dtype=cache.dtype)
    rs_tup = (cache.omega_rs, cache.hf_alpha, cache.hf_beta)
    if cache.mode == "eager_single":
        c0, dc = _prep_xc_ls_closed_single(p0, dp, cache.eager_phi4)
        return ("single", (c0, dc, cache.eager_weights, rs_tup))
    c0, dc = _prep_xc_ls_closed_scan(p0, dp, cache.eager_phi4)
    return ("scan", (c0, dc, cache.eager_weights, rs_tup))


def prepare_xc_line_search_open(
    cache: XCCache,
    rho_a0: jax.Array,
    rho_b0: jax.Array,
    rho_a1: jax.Array,
    rho_b1: jax.Array,
) -> tuple[str, tuple[Any, ...]] | None:
    """Precompute open-shell `(ca0, cb0, dca, dcb)` scalars once per SCF step for fast multi-lambda XC line search."""
    if cache.mode not in ("eager_single", "eager_scan"):
        return None
    assert cache.eager_phi4 is not None and cache.eager_weights is not None
    pa0 = jnp.asarray(rho_a0, dtype=cache.dtype)
    pb0 = jnp.asarray(rho_b0, dtype=cache.dtype)
    dpa = jnp.asarray(rho_a1 - rho_a0, dtype=cache.dtype)
    dpb = jnp.asarray(rho_b1 - rho_b0, dtype=cache.dtype)
    rs_tup = (cache.omega_rs, cache.hf_alpha, cache.hf_beta)
    if cache.mode == "eager_single":
        ca0, cb0, dca, dcb = _prep_xc_ls_open_single(pa0, pb0, dpa, dpb, cache.eager_phi4)
        return ("single", (ca0, cb0, dca, dcb, cache.eager_weights, rs_tup))
    ca0, cb0, dca, dcb = _prep_xc_ls_open_scan(pa0, pb0, dpa, dpb, cache.eager_phi4)
    return ("scan", (ca0, cb0, dca, dcb, cache.eager_weights, rs_tup))


def eval_xc_line_search_prepared(
    prepared: tuple[str, tuple[Any, ...]],
    lambdas: jax.Array,
    use_f64: bool = False,
) -> jax.Array:
    """Evaluate `Exc(rho0 + lam*(rho1 - rho0))` from precomputed line-search scalars (zero GEMMs)."""
    kind, arrays = prepared
    if len(arrays) == 4:
        c0, dc, w, (omega_rs, hf_alpha, hf_beta) = arrays
        if kind == "single":
            return _eval_xc_ls_closed_prepared_single(
                c0, dc, w, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
            )
        return _eval_xc_ls_closed_prepared_scan(
            c0, dc, w, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )
    ca0, cb0, dca, dcb, w, (omega_rs, hf_alpha, hf_beta) = arrays
    if kind == "single":
        return _eval_xc_ls_open_prepared_single(
            ca0, cb0, dca, dcb, w, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )
    return _eval_xc_ls_open_prepared_scan(
        ca0, cb0, dca, dcb, w, lambdas, use_f64=use_f64, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


# ---------------------------------------------------------------------------
# Fixed-Grid White-Bird PBE XC Forces (`g2g` Mode 2 — Eager, Sparse & Core)
# ---------------------------------------------------------------------------

def _forces_block_closed(
    p_ao: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    u4 = jnp.matmul(phi4.reshape(4 * p_len, m_len), p_ao, precision=jax.lax.Precision.HIGHEST).reshape(4, p_len, m_len)
    v0 = u4[0]
    phi, gx, gy, gz = phi4[0], phi4[1], phi4[2], phi4[3]
    big_gx, big_gy, big_gz = u4[1], u4[2], u4[3]
    rho = jnp.sum(phi * v0, axis=-1)
    grad = 2.0 * jnp.stack([jnp.sum(gx * v0, axis=-1), jnp.sum(gy * v0, axis=-1), jnp.sum(gz * v0, axis=-1)], axis=-1)
    dd1 = 2.0 * jnp.stack([
        jnp.sum(gx * big_gx + hess1[0] * v0, axis=-1),
        jnp.sum(gy * big_gy + hess1[1] * v0, axis=-1),
        jnp.sum(gz * big_gz + hess1[2] * v0, axis=-1),
    ], axis=-1)
    dd2 = 2.0 * jnp.stack([
        jnp.sum(gx * big_gy + hess2[0] * v0, axis=-1),
        jnp.sum(gx * big_gz + hess2[1] * v0, axis=-1),
        jnp.sum(gy * big_gz + hess2[2] * v0, axis=-1),
    ], axis=-1)
    _, v_xc = pbe_closed_pointwise(
        rho, grad, dd1, dd2, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )
    wv = jnp.asarray(-2.0, dtype=phi4.dtype) * ((w_c * v_xc)[:, None] * v0)
    return jnp.einsum("pm,cpm->mc", wv, phi4[1:4], precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)


def _forces_block_open(
    pa_ao: jax.Array,
    pb_ao: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    p_ab = jnp.concatenate([pa_ao, pb_ao], axis=1)
    u4_ab = jnp.matmul(phi4.reshape(4 * p_len, m_len), p_ab, precision=jax.lax.Precision.HIGHEST).reshape(4, p_len, 2 * m_len)
    u4_a, u4_b = u4_ab[:, :, :m_len], u4_ab[:, :, m_len:]
    phi, gx, gy, gz = phi4[0], phi4[1], phi4[2], phi4[3]

    def _mom(u4_s):
        v0 = u4_s[0]
        bgx, bgy, bgz = u4_s[1], u4_s[2], u4_s[3]
        rho = jnp.sum(phi * v0, axis=-1)
        grad = 2.0 * jnp.stack([jnp.sum(gx * v0, axis=-1), jnp.sum(gy * v0, axis=-1), jnp.sum(gz * v0, axis=-1)], axis=-1)
        dd1 = 2.0 * jnp.stack([
            jnp.sum(gx * bgx + hess1[0] * v0, axis=-1),
            jnp.sum(gy * bgy + hess1[1] * v0, axis=-1),
            jnp.sum(gz * bgz + hess1[2] * v0, axis=-1),
        ], axis=-1)
        dd2 = 2.0 * jnp.stack([
            jnp.sum(gx * bgy + hess2[0] * v0, axis=-1),
            jnp.sum(gx * bgz + hess2[1] * v0, axis=-1),
            jnp.sum(gy * bgz + hess2[2] * v0, axis=-1),
        ], axis=-1)
        return v0, rho, grad, dd1, dd2

    v0_a, ra, ga, d1a, d2a = _mom(u4_a)
    v0_b, rb, gb, d1b, d2b = _mom(u4_b)
    _, vx_a, vx_b = pbe_open_pointwise(
        ra, ga, d1a, d2a, rb, gb, d1b, d2b, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )
    wv = jnp.asarray(-2.0, dtype=phi4.dtype) * ((w_c * vx_a)[:, None] * v0_a + (w_c * vx_b)[:, None] * v0_b)
    return jnp.einsum("pm,cpm->mc", wv, phi4[1:4], precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)


def _forces_block_closed_mo(
    c_occ: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    """Occupied-MO-factorized closed-shell XC forces (`nco` cols, zero `(P, M)` gradient transpose)."""
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    psi4 = _xc_matmul(phi4.reshape(4 * p_len, m_len), c_occ, "highest").reshape(4, p_len, c_occ.shape[1])
    chans = _scalars_from_psi4(psi4, c_occ, hess1, hess2, "highest")
    _, v_xc = pbe_closed_scalars(*chans, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta)
    w_psi = (jnp.asarray(-2.0, dtype=phi4.dtype) * (w_c * v_xc))[:, None] * psi4[0]
    mx = _xc_matmul(w_psi.T, phi4[1], "highest")
    my = _xc_matmul(w_psi.T, phi4[2], "highest")
    mz = _xc_matmul(w_psi.T, phi4[3], "highest")
    c_t = c_occ.T
    return jnp.stack(
        [jnp.sum(c_t * mx, axis=0), jnp.sum(c_t * my, axis=0), jnp.sum(c_t * mz, axis=0)],
        axis=-1,
    ).astype(jnp.float64)


def _forces_block_open_mo(
    ca_occ: jax.Array,
    cb_occ: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    """Occupied-MO-factorized open-shell XC forces (`na + nb` cols, zero `(P, M)` gradient transpose)."""
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    na = ca_occ.shape[1]
    c_ab = jnp.concatenate([ca_occ, cb_occ], axis=1)
    psi4 = _xc_matmul(phi4.reshape(4 * p_len, m_len), c_ab, "highest").reshape(4, p_len, na + cb_occ.shape[1])
    chans_a = _scalars_from_psi4(psi4[:, :, :na], ca_occ, hess1, hess2, "highest")
    chans_b = _scalars_from_psi4(psi4[:, :, na:], cb_occ, hess1, hess2, "highest")
    _, vx_a, vx_b = pbe_open_scalars(*chans_a, *chans_b, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta)
    neg2 = jnp.asarray(-2.0, dtype=phi4.dtype)
    w_psi_ab = jnp.concatenate(
        [
            (neg2 * (w_c * vx_a))[:, None] * psi4[0, :, :na],
            (neg2 * (w_c * vx_b))[:, None] * psi4[0, :, na:],
        ],
        axis=1,
    )
    mx = _xc_matmul(w_psi_ab.T, phi4[1], "highest")
    my = _xc_matmul(w_psi_ab.T, phi4[2], "highest")
    mz = _xc_matmul(w_psi_ab.T, phi4[3], "highest")
    c_t = c_ab.T
    return jnp.stack(
        [jnp.sum(c_t * mx, axis=0), jnp.sum(c_t * my, axis=0), jnp.sum(c_t * mz, axis=0)],
        axis=-1,
    ).astype(jnp.float64)


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _forces_closed_eager_single_mo(
    c_occ: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    return _forces_block_closed_mo(
        c_occ, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _forces_open_eager_single_mo(
    ca_occ: jax.Array,
    cb_occ: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    return _forces_block_open_mo(
        ca_occ, cb_occ, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _scan_forces_closed_eager_mo(
    c_occ: jax.Array,
    p4_b: jax.Array,
    h1_b: jax.Array,
    h2_b: jax.Array,
    w_b: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    f0 = jnp.zeros((c_occ.shape[0], 3), dtype=jnp.float64)
    f_out, _ = jax.lax.scan(
        lambda acc, xs: (
            acc
            + _forces_block_closed_mo(
                c_occ, xs[0], xs[1], xs[2], xs[3], omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
            ),
            None,
        ),
        f0, (p4_b, h1_b, h2_b, w_b),
    )
    return f_out


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _scan_forces_open_eager_mo(
    ca_occ: jax.Array,
    cb_occ: jax.Array,
    p4_b: jax.Array,
    h1_b: jax.Array,
    h2_b: jax.Array,
    w_b: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    f0 = jnp.zeros((ca_occ.shape[0], 3), dtype=jnp.float64)
    f_out, _ = jax.lax.scan(
        lambda acc, xs: (
            acc
            + _forces_block_open_mo(
                ca_occ, cb_occ, xs[0], xs[1], xs[2], xs[3],
                omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
            ),
            None,
        ),
        f0, (p4_b, h1_b, h2_b, w_b),
    )
    return f_out


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _forces_closed_eager_single(
    p_ao: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    return _forces_block_closed(
        p_ao, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _forces_open_eager_single(
    pa_ao: jax.Array,
    pb_ao: jax.Array,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    w_c: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    return _forces_block_open(
        pa_ao, pb_ao, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _scan_forces_closed_eager(
    p_ao: jax.Array,
    p4_b: jax.Array,
    h1_b: jax.Array,
    h2_b: jax.Array,
    w_b: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    f0 = jnp.zeros((p_ao.shape[0], 3), dtype=jnp.float64)
    f_out, _ = jax.lax.scan(
        lambda acc, xs: (
            acc
            + _forces_block_closed(
                p_ao, xs[0], xs[1], xs[2], xs[3], omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
            ),
            None,
        ),
        f0, (p4_b, h1_b, h2_b, w_b),
    )
    return f_out


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _scan_forces_open_eager(
    pa_ao: jax.Array,
    pb_ao: jax.Array,
    p4_b: jax.Array,
    h1_b: jax.Array,
    h2_b: jax.Array,
    w_b: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    f0 = jnp.zeros((pa_ao.shape[0], 3), dtype=jnp.float64)
    f_out, _ = jax.lax.scan(
        lambda acc, xs: (
            acc
            + _forces_block_open(
                pa_ao, pb_ao, xs[0], xs[1], xs[2], xs[3],
                omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
            ),
            None,
        ),
        f0, (p4_b, h1_b, h2_b, w_b),
    )
    return f_out


@partial(jax.jit, static_argnames=("dtype", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_forces_closed_sparse(
    dtype: jnp.dtype,
    p_ao: jax.Array,
    sp_points: jax.Array,
    sp_weights: jax.Array,
    sp_sh_centers: jax.Array,
    sp_rad: jax.Array | None,
    sp_sh_exps: jax.Array | None,
    sp_sh_coefs: jax.Array | None,
    sp_loc_sh: jax.Array,
    sp_powers: jax.Array,
    sp_scales: jax.Array,
    sp_gidx: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    m = p_ao.shape[0]
    m_cap = sp_gidx.shape[1]
    p_pad = jnp.pad(p_ao, ((0, m_cap), (0, m_cap)))
    f0 = jnp.zeros((m + m_cap, 3), dtype=jnp.float64)

    def _eval_tile(f_acc, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c):
        phi4, hess1, hess2 = reconstruct_sparse_tile(dtype, pts_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c)
        p_loc = p_pad[gidx_c[:, None], gidx_c[None, :]]
        df_loc = _forces_block_closed(
            p_loc, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )
        return f_acc.at[gidx_c].add(df_loc), None

    if sp_rad is not None:
        f_ext, _ = jax.lax.scan(
            lambda acc, xs: _eval_tile(acc, *xs),
            f0, (sp_points, sp_weights, sp_sh_centers, sp_rad, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    else:
        assert sp_sh_exps is not None and sp_sh_coefs is not None
        def step_stream(f_acc, xs):
            pts_c, w_c, ctr_c, exp_c, cof_c, lsh_c, pwr_c, scl_c, gidx_c = xs
            rad_c = compute_radial_block(dtype, pts_c, ctr_c, exp_c, cof_c)
            return _eval_tile(f_acc, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c)
        f_ext, _ = jax.lax.scan(
            step_stream,
            f0, (sp_points, sp_weights, sp_sh_centers, sp_sh_exps, sp_sh_coefs, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    return f_ext[:m]


@partial(jax.jit, static_argnames=("dtype", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_forces_open_sparse(
    dtype: jnp.dtype,
    pa_ao: jax.Array,
    pb_ao: jax.Array,
    sp_points: jax.Array,
    sp_weights: jax.Array,
    sp_sh_centers: jax.Array,
    sp_rad: jax.Array | None,
    sp_sh_exps: jax.Array | None,
    sp_sh_coefs: jax.Array | None,
    sp_loc_sh: jax.Array,
    sp_powers: jax.Array,
    sp_scales: jax.Array,
    sp_gidx: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    m = pa_ao.shape[0]
    m_cap = sp_gidx.shape[1]
    pa_pad = jnp.pad(pa_ao, ((0, m_cap), (0, m_cap)))
    pb_pad = jnp.pad(pb_ao, ((0, m_cap), (0, m_cap)))
    f0 = jnp.zeros((m + m_cap, 3), dtype=jnp.float64)

    def _eval_tile(f_acc, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c):
        phi4, hess1, hess2 = reconstruct_sparse_tile(dtype, pts_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c)
        pa_loc = pa_pad[gidx_c[:, None], gidx_c[None, :]]
        pb_loc = pb_pad[gidx_c[:, None], gidx_c[None, :]]
        df_loc = _forces_block_open(
            pa_loc, pb_loc, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )
        return f_acc.at[gidx_c].add(df_loc), None

    if sp_rad is not None:
        f_ext, _ = jax.lax.scan(
            lambda acc, xs: _eval_tile(acc, *xs),
            f0, (sp_points, sp_weights, sp_sh_centers, sp_rad, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    else:
        assert sp_sh_exps is not None and sp_sh_coefs is not None
        def step_stream(f_acc, xs):
            pts_c, w_c, ctr_c, exp_c, cof_c, lsh_c, pwr_c, scl_c, gidx_c = xs
            rad_c = compute_radial_block(dtype, pts_c, ctr_c, exp_c, cof_c)
            return _eval_tile(f_acc, pts_c, w_c, ctr_c, rad_c, lsh_c, pwr_c, scl_c, gidx_c)
        f_ext, _ = jax.lax.scan(
            step_stream,
            f0, (sp_points, sp_weights, sp_sh_centers, sp_sh_exps, sp_sh_coefs, sp_loc_sh, sp_powers, sp_scales, sp_gidx),
        )
    return f_ext[:m]


@partial(jax.jit, static_argnames=("normalize", "dtype", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_forces_closed(
    normalize: bool,
    dtype: jnp.dtype,
    p_ao: jax.Array,
    points: jax.Array,
    weights: jax.Array,
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array, rad_s: jax.Array | None,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array, rad_p: jax.Array | None,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array, rad_d: jax.Array | None,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    f0 = jnp.zeros((p_ao.shape[0], 3), dtype=jnp.float64)
    has_rad = rad_s is not None and rad_p is not None and rad_d is not None

    def _step_from_rad(f_acc, pts_c, w_c, rs_c, rp_c, rd_c):
        phi4, hess1, hess2 = reconstruct_all_basis_block(
            normalize, dtype, pts_c, s_ctr, rs_c, p_ctr, rp_c, d_ctr, rd_c
        )
        return (
            f_acc
            + _forces_block_closed(
                p_ao, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
            ),
            None,
        )

    if has_rad:
        f_out, _ = jax.lax.scan(
            lambda acc, xs: _step_from_rad(acc, xs[0], xs[1], xs[2], xs[3], xs[4]),
            f0, (points, weights, rad_s, rad_p, rad_d),
        )
    else:
        def _stream_step(acc, xs):
            pts_c, w_c = xs
            rs_c = compute_radial_block(dtype, pts_c, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
            rp_c = compute_radial_block(dtype, pts_c, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
            rd_c = compute_radial_block(dtype, pts_c, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
            return _step_from_rad(acc, pts_c, w_c, rs_c, rp_c, rd_c)

        f_out, _ = jax.lax.scan(_stream_step, f0, (points, weights))
    return f_out


@partial(jax.jit, static_argnames=("normalize", "dtype", "omega_rs", "hf_alpha", "hf_beta"))
def _scan_xc_forces_open(
    normalize: bool,
    dtype: jnp.dtype,
    pa_ao: jax.Array,
    pb_ao: jax.Array,
    points: jax.Array,
    weights: jax.Array,
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array, rad_s: jax.Array | None,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array, rad_p: jax.Array | None,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array, rad_d: jax.Array | None,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    f0 = jnp.zeros((pa_ao.shape[0], 3), dtype=jnp.float64)
    has_rad = rad_s is not None and rad_p is not None and rad_d is not None

    def _step_from_rad(f_acc, pts_c, w_c, rs_c, rp_c, rd_c):
        phi4, hess1, hess2 = reconstruct_all_basis_block(
            normalize, dtype, pts_c, s_ctr, rs_c, p_ctr, rp_c, d_ctr, rd_c
        )
        return (
            f_acc
            + _forces_block_open(
                pa_ao, pb_ao, phi4, hess1, hess2, w_c, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
            ),
            None,
        )

    if has_rad:
        f_out, _ = jax.lax.scan(
            lambda acc, xs: _step_from_rad(acc, xs[0], xs[1], xs[2], xs[3], xs[4]),
            f0, (points, weights, rad_s, rad_p, rad_d),
        )
    else:
        def _stream_step(acc, xs):
            pts_c, w_c = xs
            rs_c = compute_radial_block(dtype, pts_c, s_ctr, s_exp, s_cof) if s_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
            rp_c = compute_radial_block(dtype, pts_c, p_ctr, p_exp, p_cof) if p_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
            rd_c = compute_radial_block(dtype, pts_c, d_ctr, d_exp, d_cof) if d_ctr.shape[0] > 0 else jnp.zeros((3, pts_c.shape[0], 0), dtype=dtype)
            return _step_from_rad(acc, pts_c, w_c, rs_c, rp_c, rd_c)

        f_out, _ = jax.lax.scan(_stream_step, f0, (points, weights))
    return f_out


def evaluate_xc_forces(
    cache: XCCache,
    func_atom: np.ndarray,
    natom: int,
    rho_a: jax.Array | np.ndarray,
    rho_b: jax.Array | np.ndarray | None = None,
    mo_occ_a: jax.Array | np.ndarray | None = None,
    mo_occ_b: jax.Array | np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate fixed-grid XC energy gradient ``+dE_xc/dR`` in Hartree/Bohr (`g2g` mode 2).

    Args:
        cache: Prebuilt :class:`XCCache`.
        func_atom: Parent QM atom index ``(M,)`` for each AO basis function.
        natom: Number of QM atoms.
        rho_a: Closed-shell total density or open-shell alpha density ``(M, M)``.
        rho_b: Optional beta spin density ``(M, M)`` for UKS runs.
        mo_occ_a: Optional occupied MOs (scaled by ``sqrt(2)`` for closed-shell).
        mo_occ_b: Optional occupied beta MOs for UKS runs.

    Returns:
        Energy gradient array ``+dE_xc/dR`` of shape ``(natom, 3)`` (``float64``)
        in Hartree/Bohr (atomic force is ``-grad``).
    """
    if cache.mode == "empty":
        return np.zeros((natom, 3), dtype=np.float64)

    ra_j = jnp.asarray(rho_a, dtype=cache.dtype)
    rb_j = jnp.asarray(rho_b, dtype=cache.dtype) if rho_b is not None else None
    rs_kw = {"omega_rs": cache.omega_rs, "hf_alpha": cache.hf_alpha, "hf_beta": cache.hf_beta}

    if cache.mode == "eager_single":
        assert cache.eager_phi4 is not None and cache.eager_hess1 is not None and cache.eager_hess2 is not None and cache.eager_weights is not None
        if rb_j is None:
            if mo_occ_a is not None and mo_occ_a.shape[1] > 0:
                f_mu_j = _forces_closed_eager_single_mo(
                    jnp.asarray(mo_occ_a, dtype=cache.dtype),
                    cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw,
                )
            else:
                f_mu_j = _forces_closed_eager_single(
                    ra_j, cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw
                )
        else:
            if mo_occ_a is not None and mo_occ_b is not None and mo_occ_a.shape[1] > 0 and mo_occ_b.shape[1] > 0:
                f_mu_j = _forces_open_eager_single_mo(
                    jnp.asarray(mo_occ_a, dtype=cache.dtype),
                    jnp.asarray(mo_occ_b, dtype=cache.dtype),
                    cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw,
                )
            else:
                f_mu_j = _forces_open_eager_single(
                    ra_j, rb_j, cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw
                )
    elif cache.mode == "eager_scan":
        assert cache.eager_phi4 is not None and cache.eager_hess1 is not None and cache.eager_hess2 is not None and cache.eager_weights is not None
        if rb_j is None:
            if mo_occ_a is not None and mo_occ_a.shape[1] > 0:
                f_mu_j = _scan_forces_closed_eager_mo(
                    jnp.asarray(mo_occ_a, dtype=cache.dtype),
                    cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw,
                )
            else:
                f_mu_j = _scan_forces_closed_eager(
                    ra_j, cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw
                )
        else:
            if mo_occ_a is not None and mo_occ_b is not None and mo_occ_a.shape[1] > 0 and mo_occ_b.shape[1] > 0:
                f_mu_j = _scan_forces_open_eager_mo(
                    jnp.asarray(mo_occ_a, dtype=cache.dtype),
                    jnp.asarray(mo_occ_b, dtype=cache.dtype),
                    cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw,
                )
            else:
                f_mu_j = _scan_forces_open_eager(
                    ra_j, rb_j, cache.eager_phi4, cache.eager_hess1, cache.eager_hess2, cache.eager_weights, **rs_kw
                )
    elif cache.mode == "pallas_sparse":
        assert cache.pallas_data is not None
        pbe_fn = get_pbe_pointwise_fn(rb_j is not None, cache.omega_rs, cache.hf_alpha, cache.hf_beta)
        ibp_fn = get_pbe_ibp_fn(rb_j is not None, cache.omega_rs, cache.hf_alpha, cache.hf_beta) if cache.pallas_data.ibp_mode else None
        f_mu_j = evaluate_pallas_xc_forces(
            cache.pallas_data,
            pbe_fn,
            ra_j,
            rb_j,
            ibp_fn=ibp_fn,
        )
    else:
        f_mu_j = jnp.zeros((cache.m, 3), dtype=jnp.float64)
        for tier in cache.sparse_tiers:
            if rb_j is None:
                f_mu_j = f_mu_j + _scan_forces_closed_sparse(
                    cache.dtype, ra_j,
                    tier.points, tier.weights, tier.sh_centers, tier.rad, tier.sh_exps, tier.sh_coefs,
                    tier.func_loc_sh, tier.func_powers, tier.func_scales, tier.func_gidx,
                    **rs_kw,
                )
            else:
                f_mu_j = f_mu_j + _scan_forces_open_sparse(
                    cache.dtype, ra_j, rb_j,
                    tier.points, tier.weights, tier.sh_centers, tier.rad, tier.sh_exps, tier.sh_coefs,
                    tier.func_loc_sh, tier.func_powers, tier.func_scales, tier.func_gidx,
                    **rs_kw,
                )
        if cache.points.shape[0] > 0:
            if rb_j is None:
                f_mu_j = f_mu_j + _scan_xc_forces_closed(
                    cache.normalize, cache.dtype, ra_j, cache.points, cache.weights,
                    cache.s_centers, cache.s_exps, cache.s_coefs, cache.rad_s,
                    cache.p_centers, cache.p_exps, cache.p_coefs, cache.rad_p,
                    cache.d_centers, cache.d_exps, cache.d_coefs, cache.rad_d,
                    **rs_kw,
                )
            else:
                f_mu_j = f_mu_j + _scan_xc_forces_open(
                    cache.normalize, cache.dtype, ra_j, rb_j, cache.points, cache.weights,
                    cache.s_centers, cache.s_exps, cache.s_coefs, cache.rad_s,
                    cache.p_centers, cache.p_exps, cache.p_coefs, cache.rad_p,
                    cache.d_centers, cache.d_exps, cache.d_coefs, cache.rad_d,
                    **rs_kw,
                )

    f_mu = np.asarray(f_mu_j)
    grad_qm = np.zeros((natom, 3), dtype=np.float64)
    np.add.at(grad_qm, func_atom, f_mu)
    return grad_qm


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _exact_jgp_block_closed_gpu(
    pts_c: jax.Array,      # (P, 3) float64
    w_c: jax.Array,        # (P,) float64 (0 on padded rows)
    sh_ctr: jax.Array,     # (S, 3) float64
    sh_exp: jax.Array,     # (S, K) float64
    sh_cof: jax.Array,     # (S, K) float64
    loc_sh: jax.Array,     # (M_loc,) int32
    powers: jax.Array,     # (M_loc, 3) int32
    scales: jax.Array,     # (M_loc,) float64 (0 on padded cols)
    p_loc: jax.Array,      # (M_loc, M_loc) float64
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact JGP XC gradient for one local grid chunk -> `(f_mu_loc (M,3), f_home_pt (P,3), e_xc (P,))`."""
    rad_c = compute_radial_block(jnp.float64, pts_c, sh_ctr, sh_exp, sh_cof)
    phi4, hess1, hess2 = reconstruct_sparse_tile(jnp.float64, pts_c, sh_ctr, rad_c, loc_sh, powers, scales)
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    u4 = jnp.matmul(phi4.reshape(4 * p_len, m_len), p_loc, precision=jax.lax.Precision.HIGHEST).reshape(4, p_len, m_len)
    v0 = u4[0]
    g1x, g1y, g1z = u4[1], u4[2], u4[3]
    phi, gx, gy, gz = phi4[0], phi4[1], phi4[2], phi4[3]

    rho = jnp.sum(phi * v0, axis=-1)
    rgx = 2.0 * jnp.sum(gx * v0, axis=-1)
    rgy = 2.0 * jnp.sum(gy * v0, axis=-1)
    rgz = 2.0 * jnp.sum(gz * v0, axis=-1)

    e_xc, v_rho, vgx, vgy, vgz = pbe_closed_exc_and_jgp_grad(
        rho, rgx, rgy, rgz, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )
    s_mu = v_rho[:, None] * v0 + vgx[:, None] * g1x + vgy[:, None] * g1y + vgz[:, None] * g1z
    hv_x = vgx[:, None] * hess1[0] + vgy[:, None] * hess2[0] + vgz[:, None] * hess2[1]
    hv_y = vgx[:, None] * hess2[0] + vgy[:, None] * hess1[1] + vgz[:, None] * hess2[2]
    hv_z = vgx[:, None] * hess2[1] + vgy[:, None] * hess2[2] + vgz[:, None] * hess1[2]

    pref = -2.0 * w_c[:, None]
    fx = pref * (s_mu * gx + v0 * hv_x)
    fy = pref * (s_mu * gy + v0 * hv_y)
    fz = pref * (s_mu * gz + v0 * hv_z)

    f_mu_loc = jnp.stack([jnp.sum(fx, axis=0), jnp.sum(fy, axis=0), jnp.sum(fz, axis=0)], axis=-1)
    f_home_pt = -jnp.stack([jnp.sum(fx, axis=1), jnp.sum(fy, axis=1), jnp.sum(fz, axis=1)], axis=-1)
    return f_mu_loc, f_home_pt, e_xc


@partial(jax.jit, static_argnames=("omega_rs", "hf_alpha", "hf_beta"))
def _exact_jgp_block_open_gpu(
    pts_c: jax.Array,
    w_c: jax.Array,
    sh_ctr: jax.Array,
    sh_exp: jax.Array,
    sh_cof: jax.Array,
    loc_sh: jax.Array,
    powers: jax.Array,
    scales: jax.Array,
    pa_loc: jax.Array,
    pb_loc: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact open-shell JGP XC gradient -> `(f_mu_loc (M,3), f_home_pt (P,3), e_xc (P,))`."""
    rad_c = compute_radial_block(jnp.float64, pts_c, sh_ctr, sh_exp, sh_cof)
    phi4, hess1, hess2 = reconstruct_sparse_tile(jnp.float64, pts_c, sh_ctr, rad_c, loc_sh, powers, scales)
    p_len, m_len = phi4.shape[1], phi4.shape[2]
    p_ab = jnp.concatenate([pa_loc, pb_loc], axis=1)
    u4_ab = jnp.matmul(phi4.reshape(4 * p_len, m_len), p_ab, precision=jax.lax.Precision.HIGHEST).reshape(
        4, p_len, 2 * m_len
    )
    u4_a, u4_b = u4_ab[:, :, :m_len], u4_ab[:, :, m_len:]
    v0a, g1xa, g1ya, g1za = u4_a[0], u4_a[1], u4_a[2], u4_a[3]
    v0b, g1xb, g1yb, g1zb = u4_b[0], u4_b[1], u4_b[2], u4_b[3]
    phi, gx, gy, gz = phi4[0], phi4[1], phi4[2], phi4[3]

    da = jnp.sum(phi * v0a, axis=-1)
    gxa = 2.0 * jnp.sum(gx * v0a, axis=-1)
    gya = 2.0 * jnp.sum(gy * v0a, axis=-1)
    gza = 2.0 * jnp.sum(gz * v0a, axis=-1)
    db = jnp.sum(phi * v0b, axis=-1)
    gxb = 2.0 * jnp.sum(gx * v0b, axis=-1)
    gyb = 2.0 * jnp.sum(gy * v0b, axis=-1)
    gzb = 2.0 * jnp.sum(gz * v0b, axis=-1)

    e_xc, vra, vgxa, vgya, vgza, vrb, vgxb, vgyb, vgzb = pbe_open_exc_and_jgp_grad(
        da, gxa, gya, gza, db, gxb, gyb, gzb, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
    )

    s_mu = (
        vra[:, None] * v0a + vgxa[:, None] * g1xa + vgya[:, None] * g1ya + vgza[:, None] * g1za
        + vrb[:, None] * v0b + vgxb[:, None] * g1xb + vgyb[:, None] * g1yb + vgzb[:, None] * g1zb
    )
    v0_gx = vgxa[:, None] * v0a + vgxb[:, None] * v0b
    v0_gy = vgya[:, None] * v0a + vgyb[:, None] * v0b
    v0_gz = vgza[:, None] * v0a + vgzb[:, None] * v0b

    pref = -2.0 * w_c[:, None]
    fx = pref * (s_mu * gx + v0_gx * hess1[0] + v0_gy * hess2[0] + v0_gz * hess2[1])
    fy = pref * (s_mu * gy + v0_gx * hess2[0] + v0_gy * hess1[1] + v0_gz * hess2[2])
    fz = pref * (s_mu * gz + v0_gx * hess2[1] + v0_gy * hess2[2] + v0_gz * hess1[2])

    f_mu_loc = jnp.stack([jnp.sum(fx, axis=0), jnp.sum(fy, axis=0), jnp.sum(fz, axis=0)], axis=-1)
    f_home_pt = -jnp.stack([jnp.sum(fx, axis=1), jnp.sum(fy, axis=1), jnp.sum(fz, axis=1)], axis=-1)
    return f_mu_loc, f_home_pt, e_xc


def compute_exact_xc_grid_forces(
    dft_groups: list[GridGroup],
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    rho_a: np.ndarray | jax.Array,
    rho_b: np.ndarray | jax.Array | None = None,
    *,
    normalize: bool = True,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> np.ndarray:
    """Computes the exact discrete FP64 XC nuclear gradient including grid terms.

    Sums all three exact derivatives of the discrete quadrature ``E_xc``:
    Johnson-Gill-Pople (JGP) AO basis-center derivatives, atomic grid-origin
    translation terms, and exact Becke partition-weight derivatives ``dw/dR``.

    Args:
        dft_groups: ``GridGroup`` list built with FP64 Becke metadata.
        ao_basis: Orbital basis set (``M`` functions).
        rqm: QM nuclear coordinates, shape ``(natom, 3)`` in Bohr.
        rho_a: Total closed-shell density ``(M, M)`` when ``rho_b is None``, or
            alpha spin density ``(M, M)`` when ``rho_b`` is supplied (standard
            AO convention, NOT off-diagonal doubled).
        rho_b: Optional beta spin density ``(M, M)`` for open-shell UKS.
        normalize: Apply Cartesian axial normalization scales when True.
        omega_rs: Range-separation parameter in ``Bohr^-1``.
        hf_alpha: Global exact-exchange fraction.
        hf_beta: Long-range exact-exchange fraction.

    Returns:
        Nuclear gradient array of shape ``(natom, 3)`` ``float64`` in ``Ha/Bohr``
        using the ``+dE/dR`` sign convention.
    """
    natom = len(rqm)
    if not dft_groups:
        return np.zeros((natom, 3), dtype=np.float64)

    ra_np = np.asarray(rho_a, dtype=np.float64)
    rb_np = np.asarray(rho_b, dtype=np.float64) if rho_b is not None else None
    all_sh_centers = np.asarray(rqm[ao_basis.shell_atom], dtype=np.float64)
    all_sh_exps = np.asarray(ao_basis.shell_exps, dtype=np.float64)
    all_sh_coefs = np.asarray(ao_basis.shell_coefs, dtype=np.float64)
    max_k = all_sh_exps.shape[1]

    grad_qm = np.zeros((natom, 3), dtype=np.float64)
    f_mu_total = np.zeros((ao_basis.num_functions, 3), dtype=np.float64)
    eps_xc_per_group: list[np.ndarray] = [np.zeros(len(g.points), dtype=np.float64) for g in dft_groups]

    def _cap_pow2(n: int, step: int = 32) -> int:
        if n <= step:
            return step
        c = step
        while c < n and c < 256:
            c *= 2
        if c < n:
            c = ((n + 127) // 128) * 128
        return c

    rs_kw = {"omega_rs": float(omega_rs), "hf_alpha": float(hf_alpha), "hf_beta": float(hf_beta)}

    for g_idx, g in enumerate(dft_groups):
        n_pts = len(g.points)
        if n_pts == 0:
            continue
        assert g.point_atom is not None, "GridGroup missing point_atom for exact XC grid gradient."
        fn_t = np.asarray(g.func_indices, dtype=np.int32)
        if len(fn_t) == 0:
            continue
        sh_t = np.unique(ao_basis.func_shell[fn_t]).astype(np.int32)
        n_f = len(fn_t)
        n_s = len(sh_t)
        m_cap = _cap_pow2(n_f, 32)
        s_cap = _cap_pow2(n_s, 16)
        p_blk = 1024 if m_cap <= 256 else 512

        ctr_pad = np.zeros((s_cap, 3), dtype=np.float64)
        exp_pad = np.ones((s_cap, max_k), dtype=np.float64)
        cof_pad = np.zeros((s_cap, max_k), dtype=np.float64)
        ctr_pad[:n_s] = all_sh_centers[sh_t]
        exp_pad[:n_s] = all_sh_exps[sh_t]
        cof_pad[:n_s] = all_sh_coefs[sh_t]

        lsh_pad = np.zeros((m_cap,), dtype=np.int32)
        pwr_pad = np.zeros((m_cap, 3), dtype=np.int32)
        scl_pad = np.zeros((m_cap,), dtype=np.float64)
        lsh_pad[:n_f] = np.searchsorted(sh_t, ao_basis.func_shell[fn_t]).astype(np.int32)
        pwr_pad[:n_f] = ao_basis.func_powers[fn_t]
        scl_pad[:n_f] = ao_basis.func_axial_scale[fn_t] if normalize else 1.0

        pa_pad = np.zeros((m_cap, m_cap), dtype=np.float64)
        pa_pad[:n_f, :n_f] = ra_np[np.ix_(fn_t, fn_t)]
        pb_pad = None
        if rb_np is not None:
            pb_pad = np.zeros((m_cap, m_cap), dtype=np.float64)
            pb_pad[:n_f, :n_f] = rb_np[np.ix_(fn_t, fn_t)]

        ctr_j = jnp.asarray(ctr_pad)
        exp_j = jnp.asarray(exp_pad)
        cof_j = jnp.asarray(cof_pad)
        lsh_j = jnp.asarray(lsh_pad)
        pwr_j = jnp.asarray(pwr_pad)
        scl_j = jnp.asarray(scl_pad)
        pa_j = jnp.asarray(pa_pad)
        pb_j = jnp.asarray(pb_pad) if pb_pad is not None else None

        f_mu_g = np.zeros((n_f, 3), dtype=np.float64)
        exc_g = eps_xc_per_group[g_idx]
        for s0 in range(0, n_pts, p_blk):
            s1 = min(s0 + p_blk, n_pts)
            cur = s1 - s0
            pts_pad = np.zeros((p_blk, 3), dtype=np.float64)
            w_pad = np.zeros((p_blk,), dtype=np.float64)
            pts_pad[:cur] = g.points[s0:s1]
            w_pad[:cur] = g.weights[s0:s1]

            if pb_j is None:
                f_loc_j, f_home_j, exc_j = _exact_jgp_block_closed_gpu(
                    jnp.asarray(pts_pad), jnp.asarray(w_pad),
                    ctr_j, exp_j, cof_j, lsh_j, pwr_j, scl_j, pa_j,
                    **rs_kw,
                )
            else:
                f_loc_j, f_home_j, exc_j = _exact_jgp_block_open_gpu(
                    jnp.asarray(pts_pad), jnp.asarray(w_pad),
                    ctr_j, exp_j, cof_j, lsh_j, pwr_j, scl_j, pa_j, pb_j,
                    **rs_kw,
                )
            f_mu_g += np.asarray(f_loc_j[:n_f], dtype=np.float64)
            np.add.at(grad_qm, g.point_atom[s0:s1], np.asarray(f_home_j[:cur], dtype=np.float64))
            exc_g[s0:s1] = np.asarray(exc_j[:cur], dtype=np.float64)

        f_mu_total[fn_t] += f_mu_g

    np.add.at(grad_qm, ao_basis.func_atom, f_mu_total)
    grad_qm += compute_becke_weight_gradient(dft_groups, rqm, eps_xc_per_group)
    return grad_qm
