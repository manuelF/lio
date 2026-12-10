"""High-speed analytical QM & QM/MM energy gradients (`+dE/dR = -F`, Hartree/Bohr).

Uses exact closed-form McMurchie-Davidson Hermite shift derivatives (`2*alpha*e^{i+1} - i*e^{i-1}`
and `dR_{t,u,v}/dC_x = -R_{t+1,u,v}`) plus translational invariance (`grad_B = -grad_A - grad_C`),
eliminating all 30 reverse-mode `jax.grad` HLO graphs (~20s startup eliminated!) while combining:
  - Vectorized C/NumPy analytical Hermite gradients for 1e (`S, T`), 2c (`G_kl`), and small 3c
  - ONE unified GPU Hermite multipole force kernel (`_grad_point_charges_hermite_gpu`) for
    thousands of QM/MM point charges (`03_fosfatoQMMM`: `4.64s -> < 0.05s`)
  - Analytical closed-form 3c Hermite shift GPU kernel (`_grad_3c_analytic_gpu`) for large QM
  - Fixed-grid White-Bird PBE XC forces (`evaluate_xc_forces`)
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .basis import BasisSetData
from .constants import ANG_DEG, CARTESIAN_POWERS, PI, PI32, PI5
from .integrals import (
    CoulombFitData,
    build_lr_exchange_fit_data,
    compute_coulomb_rc,
    compute_two_center_metric_np,
    solve_g_metric,
    TUV_INDEX_L4,
    TUV_LIST_L4,
    _comp_axial_scales,
    _expand_shell_pair_primitives,
    _shell_prims_by_l,
    hermite_e_1d_np,
    hermite_e_single_center_1d_np,
    hermite_r_3d,
    hermite_r_3d_np,
)
from .restart import pack_lower_density
from .timers import HierarchicalTimer
from .xc import XCCache, compute_exact_xc_grid_forces, evaluate_xc_forces


def _da_1d_np(
    e_tab: dict[tuple[int, int, int], np.ndarray],
    al: np.ndarray,
    ip: int,
    jp: int,
    t: int,
    zeros: np.ndarray,
) -> np.ndarray:
    """Exact 1D Gaussian bra center derivative `d/dA_x E^{ij}_t = 2*al*E^{i+1,j}_t - i*E^{i-1,j}_t`."""
    res = 2.0 * al * e_tab.get((ip + 1, jp, t), zeros)
    if ip >= 1:
        res = res - float(ip) * e_tab.get((ip - 1, jp, t), zeros)
    return res


# All 56 (t, u, v) tuples for t + u + v <= 5 (needed for bra shift i+1 -> l_a + l_b + 1 = 5)
TUV_LIST_L5: tuple[tuple[int, int, int], ...] = tuple(
    (t, u, tot - t - u)
    for tot in range(6)
    for t in range(tot + 1)
    for u in range(tot - t + 1)
)
TUV_INDEX_L5: dict[tuple[int, int, int], int] = {tuv: idx for idx, tuv in enumerate(TUV_LIST_L5)}

TUV_LIST_L2: tuple[tuple[int, int, int], ...] = TUV_LIST_L4[:10]
TUV_LIST_L3: tuple[tuple[int, int, int], ...] = TUV_LIST_L5[:20]

# Shift indices mapping each (t, u, v) in L4/L2 to (t+1,u,v), (t,u+1,v), (t,u,v+1) in L5/L3!
SHIFT_X_L4_TO_L5: tuple[int, ...] = tuple(TUV_INDEX_L5[(t + 1, u, v)] for (t, u, v) in TUV_LIST_L4)
SHIFT_Y_L4_TO_L5: tuple[int, ...] = tuple(TUV_INDEX_L5[(t, u + 1, v)] for (t, u, v) in TUV_LIST_L4)
SHIFT_Z_L4_TO_L5: tuple[int, ...] = tuple(TUV_INDEX_L5[(t, u, v + 1)] for (t, u, v) in TUV_LIST_L4)
SHIFT_X_L2_TO_L3: tuple[int, ...] = tuple(TUV_INDEX_L5[(t + 1, u, v)] for (t, u, v) in TUV_LIST_L2)
SHIFT_Y_L2_TO_L3: tuple[int, ...] = tuple(TUV_INDEX_L5[(t, u + 1, v)] for (t, u, v) in TUV_LIST_L2)
SHIFT_Z_L2_TO_L3: tuple[int, ...] = tuple(TUV_INDEX_L5[(t, u, v + 1)] for (t, u, v) in TUV_LIST_L2)


@partial(jax.jit, static_argnames=("l_ab_max",))
def _grad_point_charges_hermite_gpu(
    l_ab_max: int,
    p_pos: jax.Array,      # (B, 3)
    p_exp: jax.Array,      # (B,)
    q_mult: jax.Array,     # (B, 10) for l_ab_max=2 or (B, 35) for l_ab_max=4
    rc: jax.Array,         # (N_c, 3)
    charges: jax.Array,    # (N_c,)
) -> tuple[jax.Array, jax.Array]:
    """Bucketed GPU kernel (`l_ab_max in (2, 4)`) returning `(r_sum, grad_rc)` without 3D stacking."""
    tuv_hi = TUV_LIST_L3 if l_ab_max == 2 else TUV_LIST_L5
    tuv_lo = TUV_LIST_L2 if l_ab_max == 2 else TUV_LIST_L4
    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]
    r_tab = hermite_r_3d(l_ab_max + 1, p_exp[:, None], rx, ry, rz)

    r_sum = jnp.stack([-jnp.dot(r_tab[tuv], charges, precision=jax.lax.Precision.HIGHEST) for tuv in tuv_hi], axis=-1)

    # Operator derivative wrt R_C: d/dC_x [-q_C R_{t,u,v}(P - C)] = +q_C R_{t+1, u, v}(P - C)!
    gx_c = jnp.zeros_like(charges)
    gy_c = jnp.zeros_like(charges)
    gz_c = jnp.zeros_like(charges)
    for m_idx, (t, u, v) in enumerate(tuv_lo):
        qm = q_mult[:, m_idx]
        gx_c = gx_c + jnp.dot(qm, r_tab[(t + 1, u, v)], precision=jax.lax.Precision.HIGHEST)
        gy_c = gy_c + jnp.dot(qm, r_tab[(t, u + 1, v)], precision=jax.lax.Precision.HIGHEST)
        gz_c = gz_c + jnp.dot(qm, r_tab[(t, u, v + 1)], precision=jax.lax.Precision.HIGHEST)
    return r_sum, charges[:, None] * jnp.stack([gx_c, gy_c, gz_c], axis=-1)


def _eval_point_charge_moments_and_grad_c(
    p_pos_np: np.ndarray,
    p_exp_np: np.ndarray,
    q_mult35_np: np.ndarray,
    rc_np: np.ndarray,
    charges_np: np.ndarray,
    l_ab_np: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Hybrid CPU/GPU `(r_sum_56 (N_p, 56), grad_rc (N_c, 3))` evaluator bucketed by `l_ab <= 2` vs `> 2`."""
    n_p = len(p_exp_np)
    n_c = len(charges_np)
    if n_p == 0 or n_c == 0:
        return np.zeros((n_p, 56), dtype=np.float64), np.zeros((n_c, 3), dtype=np.float64)

    if n_p * n_c <= 60_000:
        rx = p_pos_np[:, None, 0] - rc_np[None, :, 0]
        ry = p_pos_np[:, None, 1] - rc_np[None, :, 1]
        rz = p_pos_np[:, None, 2] - rc_np[None, :, 2]
        r_tab = hermite_r_3d_np(5, p_exp_np[:, None], rx, ry, rz)
        r_sum_56 = np.empty((n_p, 56), dtype=np.float64)
        for idx, tuv in enumerate(TUV_LIST_L5):
            r_sum_56[:, idx] = -np.dot(r_tab[tuv], charges_np)

        gx_c = np.zeros(n_c, dtype=np.float64)
        gy_c = np.zeros(n_c, dtype=np.float64)
        gz_c = np.zeros(n_c, dtype=np.float64)
        for m_idx, (t, u, v) in enumerate(TUV_LIST_L4):
            qm = q_mult35_np[:, m_idx]
            gx_c += np.dot(qm, r_tab[(t + 1, u, v)])
            gy_c += np.dot(qm, r_tab[(t, u + 1, v)])
            gz_c += np.dot(qm, r_tab[(t, u, v + 1)])
        grad_rc = charges_np[:, None] * np.stack([gx_c, gy_c, gz_c], axis=-1)
        return r_sum_56, grad_rc

    # Fast single-launch native CUDA FFI path (decoupled from prefer_gpu_3c for ANY M & ANY N_mm!)
    from .cuda_ffi import cuda_ffi_available, eval_pc_grad_cuda

    if cuda_ffi_available():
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
        r56_j, grc_j = eval_pc_grad_cuda(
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
                r_sub, grc_sub = _grad_point_charges_hermite_gpu(l_ab_max, pos_j, exp_j, qm_j, rc_j, q_j)
                acc_r = acc_r + r_sub.astype(jnp.float64)
                dev_grad_c_accs[ci] = dev_grad_c_accs[ci] + grc_sub.astype(jnp.float64)
            dev_r_chunks.append(acc_r)
            chunk_spans.append((s0, s1))

        # Transfer fixed-shape chunks and slice tails in NumPy (zero variable-shape XLA slice/concat compiles!)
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


def _extract_shell_pair_weights(
    sym_mat: np.ndarray,
    sh_a: np.ndarray,
    sh_b: np.ndarray,
    fa_starts: np.ndarray,
    fb_starts: np.ndarray,
    deg_a: int,
    deg_b: int,
    same_l: bool,
) -> np.ndarray:
    if len(sh_a) == 0:
        return np.empty((0, deg_a, deg_b), dtype=np.float64)
    ia = fa_starts[:, None, None] + np.arange(deg_a, dtype=np.int32)[None, :, None]
    ib = fb_starts[:, None, None] + np.arange(deg_b, dtype=np.int32)[None, None, :]
    out = sym_mat[ia, ib]
    factors = np.where(sh_a == sh_b, 1.0, 2.0)[:, None, None] if same_l else 2.0
    return out * factors


def build_energy_weighted_density(
    eorbs_a: np.ndarray,
    mo_a: np.ndarray,
    nco: int,
    open_shell: bool = False,
    eorbs_b: np.ndarray | None = None,
    mo_b: np.ndarray | None = None,
    nco_b: int = 0,
) -> np.ndarray:
    if not open_shell:
        c_occ = mo_a[:, :nco]
        e_occ = eorbs_a[:nco]
        return 2.0 * (c_occ * e_occ[None, :]) @ c_occ.T
    assert eorbs_b is not None and mo_b is not None
    ca = mo_a[:, :nco]
    ea = eorbs_a[:nco]
    cb = mo_b[:, :nco_b]
    eb = eorbs_b[:nco_b]
    return (ca * ea[None, :]) @ ca.T + (cb * eb[None, :]) @ cb.T


# ---------------------------------------------------------------------------
# Closed-Form Analytical 3-Center RI-J Derivative Evaluators (CPU & GPU)
# ---------------------------------------------------------------------------

def _grad_3c_analytic_np(
    l_a: int,
    l_b: int,
    l_c: int,
    normalize: bool,
    ra: np.ndarray,
    rb: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
    p_ab: np.ndarray,       # (B, deg_a, deg_b)
    rc: np.ndarray,         # (K_c, 3)
    gamma: np.ndarray,      # (K_c,)
    cc: np.ndarray,         # (K_c,)
    af_prim_c: np.ndarray,  # (K_c, deg_c)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytical `(grad_ra (B,3), grad_rb (B,3), grad_rc (K_c,3))` via Hermite shift recurrences."""
    p = alpha + beta
    inv_p = 1.0 / p
    inv_2p = 0.5 * inv_p
    mu = alpha * beta * inv_p
    rab = ra - rb
    kab = np.exp(-mu * np.sum(rab * rab, axis=-1))
    p_pos = (alpha[:, None] * ra + beta[:, None] * rb) * inv_p[:, None]

    # Need l_a + 1 for bra derivative d/dA_x = 2*alpha*(i+1) - i*(i-1)
    ex = hermite_e_1d_np(l_a + 1, l_b, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
    ey = hermite_e_1d_np(l_a + 1, l_b, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
    ez = hermite_e_1d_np(l_a + 1, l_b, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)
    ec = hermite_e_single_center_1d_np(l_c, 0.5 / gamma)

    b_len = len(alpha)
    k_len = len(gamma)
    zeros_b = np.zeros(b_len, dtype=np.float64)

    def _da_1d(e_tab, i_pow: int, j_pow: int, t: int) -> np.ndarray:
        res = 2.0 * alpha * e_tab.get((i_pow + 1, j_pow, t), zeros_b)
        if i_pow >= 1:
            res = res - float(i_pow) * e_tab.get((i_pow - 1, j_pow, t), zeros_b)
        return res

    # Contract `P_{ab}` with `(E_{t,u,v}, dAx E, dAy E, dAz E)` FIRST -> only ~35 moments instead of deg_a*deg_b!
    l_ab = l_a + l_b
    scales_a = _comp_axial_scales(l_a, normalize)
    scales_b = _comp_axial_scales(l_b, normalize)

    q_e0: dict[tuple[int, int, int], np.ndarray] = {}
    q_dax: dict[tuple[int, int, int], np.ndarray] = {}
    q_day: dict[tuple[int, int, int], np.ndarray] = {}
    q_daz: dict[tuple[int, int, int], np.ndarray] = {}

    for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
        sa = scales_a[idx_a]
        for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
            w_ab = p_ab[:, idx_a, idx_b] * (sa * scales_b[idx_b])
            for t in range(ix + jx + 2):
                ex0 = ex.get((ix, jx, t), zeros_b)
                dax = _da_1d(ex, ix, jx, t)
                for u in range(iy + jy + 2):
                    if t + u > l_ab + 1:
                        break
                    ey0 = ey.get((iy, jy, u), zeros_b)
                    day = _da_1d(ey, iy, jy, u)
                    for v in range(iz_p + jz + 2):
                        if t + u + v > l_ab + 1:
                            break
                        ez0 = ez.get((iz_p, jz, v), zeros_b)
                        daz = _da_1d(ez, iz_p, jz, v)
                        key = (t, u, v)
                        if t <= ix + jx and u <= iy + jy and v <= iz_p + jz:
                            val0 = w_ab * ex0 * ey0 * ez0
                            q_e0[key] = val0 if key not in q_e0 else (q_e0[key] + val0)
                        if u <= iy + jy and v <= iz_p + jz:
                            vx = w_ab * dax * ey0 * ez0
                            q_dax[key] = vx if key not in q_dax else (q_dax[key] + vx)
                        if t <= ix + jx and v <= iz_p + jz:
                            vy = w_ab * ex0 * day * ez0
                            q_day[key] = vy if key not in q_day else (q_day[key] + vy)
                        if t <= ix + jx and u <= iy + jy:
                            vz = w_ab * ex0 * ey0 * daz
                            q_daz[key] = vz if key not in q_daz else (q_daz[key] + vz)

    # Contract `af_prim_c` with single-center `ec` FIRST -> `(K_c, n_tuv_c)`!
    scales_c = _comp_axial_scales(l_c, normalize)
    q_ec: dict[tuple[int, int, int], np.ndarray] = {}
    for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[l_c]):
        w_c = af_prim_c[:, idx_c] * scales_c[idx_c]
        for tp in range(kx + 1):
            ectp = ec.get((kx, tp))
            if ectp is None:
                continue
            for up in range(ky + 1):
                ecup = ec.get((ky, up))
                if ecup is None:
                    continue
                for vp in range(kz + 1):
                    ecvp = ec.get((kz, vp))
                    if ecvp is None:
                        continue
                    sign = -1.0 if ((tp + up + vp) & 1) else 1.0
                    key_c = (tp, up, vp)
                    term_c = sign * w_c * ectp * ecup * ecvp
                    q_ec[key_c] = term_c if key_c not in q_ec else (q_ec[key_c] + term_c)

    p_plus_g = p[:, None] + gamma[None, :]
    eta = (p[:, None] * gamma[None, :]) / p_plus_g
    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]
    r_tab = hermite_r_3d_np(l_ab + l_c + 1, eta, rx, ry, rz)
    pref = (ca * cb * kab)[:, None] * cc[None, :] * (PI5 / ((p[:, None] * gamma[None, :]) * np.sqrt(p_plus_g)))

    gra = np.zeros((b_len, 3), dtype=np.float64)
    grc_pair = np.zeros((b_len, k_len, 3), dtype=np.float64)

    for (tp, up, vp), wc_vec in q_ec.items():
        pref_wc = pref * wc_vec[None, :]
        for (t, u, v), qx in q_dax.items():
            gra[:, 0] += qx * np.sum(pref_wc * r_tab[(t + tp, u + up, v + vp)], axis=1)
        for (t, u, v), qy in q_day.items():
            gra[:, 1] += qy * np.sum(pref_wc * r_tab[(t + tp, u + up, v + vp)], axis=1)
        for (t, u, v), qz in q_daz.items():
            gra[:, 2] += qz * np.sum(pref_wc * r_tab[(t + tp, u + up, v + vp)], axis=1)
        for (t, u, v), q0 in q_e0.items():
            w_bk = q0[:, None] * pref_wc
            # d/dC_x R_{T,U,V}(P - C) = -R_{T+1, U, V}(P - C)
            grc_pair[:, :, 0] -= w_bk * r_tab[(t + tp + 1, u + up, v + vp)]
            grc_pair[:, :, 1] -= w_bk * r_tab[(t + tp, u + up + 1, v + vp)]
            grc_pair[:, :, 2] -= w_bk * r_tab[(t + tp, u + up, v + vp + 1)]

    grc_per_b = np.sum(grc_pair, axis=1)
    grb = -(gra + grc_per_b)
    grc = np.sum(grc_pair, axis=0)
    return gra, grb, grc


@partial(jax.jit, static_argnames=("l_ab_max", "l_c_max"))
def _grad_3c_unified_hermite_gpu(
    l_ab_max: int,
    l_c_max: int,
    p_pos: jax.Array,   # (B, 3)
    p_exp: jax.Array,   # (B,)
    pref_b: jax.Array,  # (B,) `ca * cb * kab * PI5 / p`
    q_e0: jax.Array,    # (B, 10) for l_ab_max=2 or (B, 35) for l_ab_max=4
    q_dax: jax.Array,   # (B, 20) for l_ab_max=2 or (B, 56) for l_ab_max=4
    q_day: jax.Array,   # (B, 20) or (B, 56)
    q_daz: jax.Array,   # (B, 20) or (B, 56)
    rc: jax.Array,      # (K_c, 3)
    gamma: jax.Array,   # (K_c,)
    cc: jax.Array,      # (K_c,)
    q_ec: jax.Array,    # (K_c, 1) for l_c_max=0 or (K_c, 10) for l_c_max=2
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Bucketed GPU kernel (`l_ab_max in (2, 4)`, `l_c_max in (0, 2)`) for 3-center RI-J forces."""
    tuv_hi = TUV_LIST_L3 if l_ab_max == 2 else TUV_LIST_L5
    tuv_lo = TUV_LIST_L2 if l_ab_max == 2 else TUV_LIST_L4
    sh_x = SHIFT_X_L2_TO_L3 if l_ab_max == 2 else SHIFT_X_L4_TO_L5
    sh_y = SHIFT_Y_L2_TO_L3 if l_ab_max == 2 else SHIFT_Y_L4_TO_L5
    sh_z = SHIFT_Z_L2_TO_L3 if l_ab_max == 2 else SHIFT_Z_L4_TO_L5

    tuv_c_list = (
        ((0, 0, 0),)
        if l_c_max == 0
        else tuple(
            (tp, up, tot - tp - up)
            for tot in range(3)
            for tp in range(tot + 1)
            for up in range(tot - tp + 1)
        )
    )

    p_plus_g = p_exp[:, None] + gamma[None, :]
    eta = (p_exp[:, None] * gamma[None, :]) / p_plus_g
    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]
    r_tab = hermite_r_3d(l_ab_max + l_c_max + 1, eta, rx, ry, rz)

    inv_sqrt = 1.0 / jnp.sqrt(p_plus_g)
    r_scaled = {k: inv_sqrt * v for k, v in r_tab.items()}
    cc_over_g = cc / gamma
    q_e0_pref = q_e0 * pref_b[:, None]

    s_hi_list = [jnp.zeros_like(p_exp) for _ in range(len(tuv_hi))]
    grc_x = jnp.zeros_like(gamma)
    grc_y = jnp.zeros_like(gamma)
    grc_z = jnp.zeros_like(gamma)

    for c_idx, (tp, up, vp) in enumerate(tuv_c_list):
        wc_k = cc_over_g * q_ec[:, c_idx]
        for m_hi, (t, u, v) in enumerate(tuv_hi):
            s_hi_list[m_hi] = s_hi_list[m_hi] + jnp.dot(
                r_scaled[(t + tp, u + up, v + vp)], wc_k, precision=jax.lax.Precision.HIGHEST
            )
        gx_c = jnp.zeros_like(gamma)
        gy_c = jnp.zeros_like(gamma)
        gz_c = jnp.zeros_like(gamma)
        for m_lo, (t, u, v) in enumerate(tuv_lo):
            qm = q_e0_pref[:, m_lo]
            gx_c = gx_c + jnp.dot(qm, r_scaled[(t + tp + 1, u + up, v + vp)], precision=jax.lax.Precision.HIGHEST)
            gy_c = gy_c + jnp.dot(qm, r_scaled[(t + tp, u + up + 1, v + vp)], precision=jax.lax.Precision.HIGHEST)
            gz_c = gz_c + jnp.dot(qm, r_scaled[(t + tp, u + up, v + vp + 1)], precision=jax.lax.Precision.HIGHEST)
        grc_x = grc_x - wc_k * gx_c
        grc_y = grc_y - wc_k * gy_c
        grc_z = grc_z - wc_k * gz_c

    s_hi = jnp.stack(s_hi_list, axis=-1) * pref_b[:, None]
    gra = jnp.stack(
        [
            jnp.sum(q_dax * s_hi, axis=-1),
            jnp.sum(q_day * s_hi, axis=-1),
            jnp.sum(q_daz * s_hi, axis=-1),
        ],
        axis=-1,
    )
    grc_per_b = -jnp.stack(
        [
            jnp.sum(q_e0 * s_hi[:, jnp.asarray(sh_x)], axis=-1),
            jnp.sum(q_e0 * s_hi[:, jnp.asarray(sh_y)], axis=-1),
            jnp.sum(q_e0 * s_hi[:, jnp.asarray(sh_z)], axis=-1),
        ],
        axis=-1,
    )
    grb = -(gra + grc_per_b)
    grc = jnp.stack([grc_x, grc_y, grc_z], axis=-1)
    return gra.astype(jnp.float64), grb.astype(jnp.float64), grc.astype(jnp.float64)


def _tuv_list_up_to(l_max: int) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (t, u, tot - t - u)
        for tot in range(l_max + 1)
        for t in range(tot + 1)
        for u in range(tot - t + 1)
    )


@partial(jax.jit, static_argnames=("l_max",))
def _hermite_r_scaled_rik_gpu(
    l_max: int,
    p_pos: jax.Array,   # (B, 3) float64
    p_exp: jax.Array,   # (B,) float64
    rc: jax.Array,      # (K_c, 3) float64
    gamma: jax.Array,   # (K_c,) float64
) -> jax.Array:
    """Compute `(N_tuv, B, K_c)` scaled Hermite Coulomb tensor ONCE per `(B, K_c)` tile for batched RI-K."""
    p_plus_g = p_exp[:, None] + gamma[None, :]
    eta = (p_exp[:, None] * gamma[None, :]) / p_plus_g
    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]
    r_tab = hermite_r_3d(l_max, eta, rx, ry, rz)
    inv_sqrt = 1.0 / jnp.sqrt(p_plus_g)
    tuv_all = _tuv_list_up_to(l_max)
    return jnp.stack([inv_sqrt * r_tab[k] for k in tuv_all], axis=0)


@partial(jax.jit, static_argnames=("l_ab_max", "l_c_max"))
def _contract_3c_rik_modes_gpu(
    l_ab_max: int,
    l_c_max: int,
    r_stack: jax.Array,    # (N_tuv, B, K_c) float64
    pref_b: jax.Array,     # (B,) float64
    q_e0: jax.Array,       # (B, R_m, q0_dim) float64
    q_dax: jax.Array,      # (B, R_m, qd_dim) float64
    q_day: jax.Array,      # (B, R_m, qd_dim) float64
    q_daz: jax.Array,      # (B, R_m, qd_dim) float64
    cc_over_g: jax.Array,  # (K_c,) float64
    q_ec: jax.Array,       # (K_c, R_m, q_c_dim) float64
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Contract precomputed Hermite tensor `r_stack` against `R_m` RI-K SVD modes via batched GPU GEMMs."""
    tuv_hi = TUV_LIST_L3 if l_ab_max == 2 else TUV_LIST_L5
    tuv_lo = TUV_LIST_L2 if l_ab_max == 2 else TUV_LIST_L4
    sh_x = SHIFT_X_L2_TO_L3 if l_ab_max == 2 else SHIFT_X_L4_TO_L5
    sh_y = SHIFT_Y_L2_TO_L3 if l_ab_max == 2 else SHIFT_Y_L4_TO_L5
    sh_z = SHIFT_Z_L2_TO_L3 if l_ab_max == 2 else SHIFT_Z_L4_TO_L5
    tuv_c_list = ((0, 0, 0),) if l_c_max == 0 else _tuv_list_up_to(2)
    tuv_all = _tuv_list_up_to(l_ab_max + l_c_max + 1)
    tuv_idx = {k: i for i, k in enumerate(tuv_all)}

    b_len, r_m, n_lo = q_e0.shape
    n_hi = len(tuv_hi)
    k_len = cc_over_g.shape[0]
    q0_flat = (q_e0 * pref_b[:, None, None]).transpose(2, 0, 1).reshape(n_lo * b_len, r_m)

    s_hi = jnp.zeros((b_len, r_m, n_hi), dtype=r_stack.dtype)
    grc_x = jnp.zeros((k_len,), dtype=r_stack.dtype)
    grc_y = jnp.zeros((k_len,), dtype=r_stack.dtype)
    grc_z = jnp.zeros((k_len,), dtype=r_stack.dtype)

    for c_idx, (tp, up, vp) in enumerate(tuv_c_list):
        wc_k = cc_over_g[:, None] * q_ec[:, :, c_idx]  # (K_c, R_m)
        idx_hi = jnp.asarray([tuv_idx[(t + tp, u + up, v + vp)] for (t, u, v) in tuv_hi], dtype=jnp.int32)
        r_hi = r_stack[idx_hi].reshape(n_hi * b_len, k_len)
        s_c = jnp.matmul(r_hi, wc_k, precision=jax.lax.Precision.HIGHEST).reshape(n_hi, b_len, r_m)
        s_hi = s_hi + s_c.transpose(1, 2, 0)

        idx_x = jnp.asarray([tuv_idx[(t + tp + 1, u + up, v + vp)] for (t, u, v) in tuv_lo], dtype=jnp.int32)
        idx_y = jnp.asarray([tuv_idx[(t + tp, u + up + 1, v + vp)] for (t, u, v) in tuv_lo], dtype=jnp.int32)
        idx_z = jnp.asarray([tuv_idx[(t + tp, u + up, v + vp + 1)] for (t, u, v) in tuv_lo], dtype=jnp.int32)

        gx_c = jnp.matmul(r_stack[idx_x].transpose(2, 0, 1).reshape(k_len, n_lo * b_len), q0_flat, precision=jax.lax.Precision.HIGHEST)
        gy_c = jnp.matmul(r_stack[idx_y].transpose(2, 0, 1).reshape(k_len, n_lo * b_len), q0_flat, precision=jax.lax.Precision.HIGHEST)
        gz_c = jnp.matmul(r_stack[idx_z].transpose(2, 0, 1).reshape(k_len, n_lo * b_len), q0_flat, precision=jax.lax.Precision.HIGHEST)
        grc_x = grc_x - jnp.sum(wc_k * gx_c, axis=-1)
        grc_y = grc_y - jnp.sum(wc_k * gy_c, axis=-1)
        grc_z = grc_z - jnp.sum(wc_k * gz_c, axis=-1)

    s_hi = s_hi * pref_b[:, None, None]
    gra = jnp.stack(
        [
            jnp.sum(q_dax * s_hi, axis=(1, 2)),
            jnp.sum(q_day * s_hi, axis=(1, 2)),
            jnp.sum(q_daz * s_hi, axis=(1, 2)),
        ],
        axis=-1,
    )
    grc_per_b = -jnp.stack(
        [
            jnp.sum(q_e0 * s_hi[:, :, jnp.asarray(sh_x)], axis=(1, 2)),
            jnp.sum(q_e0 * s_hi[:, :, jnp.asarray(sh_y)], axis=(1, 2)),
            jnp.sum(q_e0 * s_hi[:, :, jnp.asarray(sh_z)], axis=(1, 2)),
        ],
        axis=-1,
    )
    grb = -(gra + grc_per_b)
    grc = jnp.stack([grc_x, grc_y, grc_z], axis=-1)
    return gra.astype(jnp.float64), grb.astype(jnp.float64), grc.astype(jnp.float64)


def _grad_2c_metric_np(
    aux_grps: dict[int, dict[str, Any]],
    m2c_sym: np.ndarray,
    natom: int,
    *,
    normalize: bool = True,
    omega: float = 0.0,
) -> np.ndarray:
    """Analytical 2-center auxiliary metric gradient `sum_{P,Q} M_{PQ} d(P|w|Q)/dR` `(natom, 3)`."""
    grad = np.zeros((natom, 3), dtype=np.float64)
    l_list = sorted(aux_grps.keys())
    for l_a in l_list:
        for l_b in range(l_a + 1):
            ga, gb = aux_grps[l_a], aux_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l)
            if len(pa_idx) == 0:
                continue
            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            fa_starts = ga["shell_func_start"][sh_a]
            fb_starts = gb["shell_func_start"][sh_b]
            m2c_sp = _extract_shell_pair_weights(m2c_sym, sh_a, sh_b, fa_starts, fb_starts, deg_a, deg_b, same_l)
            m2c_prim = m2c_sp[sp_id]

            ra = ga["prim_pos"][pa_idx]
            rb = gb["prim_pos"][pb_idx]
            al = ga["prim_exp"][pa_idx]
            be = gb["prim_exp"][pb_idx]
            ca = ga["prim_coef"][pa_idx]
            cb = gb["prim_coef"][pb_idx]
            at_a = ga["shell_atom"][sh_a][sp_id]
            at_b = gb["shell_atom"][sh_b][sp_id]

            ea = hermite_e_single_center_1d_np(l_a, 0.5 / al)
            eb = hermite_e_single_center_1d_np(l_b, 0.5 / be)
            apb = al + be
            eta = (al * be) / apb
            rab = ra - rb
            r_tab = hermite_r_3d_np(l_a + l_b + 1, eta, rab[:, 0], rab[:, 1], rab[:, 2], omega=omega)
            pref = ca * cb * (PI5 / (al * be * np.sqrt(apb)))
            scales_a = np.asarray(_comp_axial_scales(l_a, normalize), dtype=np.float64)
            scales_b = np.asarray(_comp_axial_scales(l_b, normalize), dtype=np.float64)

            gra_2c = np.zeros((len(pa_idx), 3), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    w_ab = m2c_prim[:, idx_a, idx_b] * pref * (sa * scales_b[idx_b])
                    for t in range(ix + 1):
                        eat = ea.get((ix, t))
                        if eat is None:
                            continue
                        for u in range(iy + 1):
                            eau = ea.get((iy, u))
                            if eau is None:
                                continue
                            for v in range(iz_p + 1):
                                eav = ea.get((iz_p, v))
                                if eav is None:
                                    continue
                                ea_tuv = eat * eau * eav
                                for tp in range(jx + 1):
                                    ebtp = eb.get((jx, tp))
                                    if ebtp is None:
                                        continue
                                    for up in range(jy + 1):
                                        ebup = eb.get((jy, up))
                                        if ebup is None:
                                            continue
                                        for vp in range(jz + 1):
                                            ebvp = eb.get((jz, vp))
                                            if ebvp is None:
                                                continue
                                            sign = -1.0 if ((tp + up + vp) & 1) else 1.0
                                            w_term = w_ab * sign * ea_tuv * ebtp * ebup * ebvp
                                            tt, uu, vv = t + tp, u + up, v + vp
                                            gra_2c[:, 0] += w_term * r_tab[(tt + 1, uu, vv)]
                                            gra_2c[:, 1] += w_term * r_tab[(tt, uu + 1, vv)]
                                            gra_2c[:, 2] += w_term * r_tab[(tt, uu, vv + 1)]

            np.add.at(grad, at_a, gra_2c)
            np.add.at(grad, at_b, -gra_2c)
    return grad


@partial(jax.jit, static_argnames=("m",))
def _proj_3c_vbv_chunk_gpu(
    j_blk: jax.Array,   # (blk_p, MM)
    v_mat: jax.Array,   # (M, K)
    iu: jax.Array,      # (MM,)
    ju: jax.Array,      # (MM,)
    pi_idx: jax.Array,  # (n_pairs,)
    pj_idx: jax.Array,  # (n_pairs,)
    m: int,
) -> jax.Array:
    """Project a chunk of packed 3c integrals `(C, MM)` into MO-pair space `(C, n_pairs)`."""
    c_len = j_blk.shape[0]
    dt = j_blk.dtype
    v_dt = v_mat.astype(dt)
    mat_ao = jnp.zeros((c_len, m, m), dtype=dt)
    mat_ao = mat_ao.at[:, ju, iu].set(j_blk)
    mat_ao = mat_ao.at[:, iu, ju].set(j_blk)
    bv = jnp.matmul(mat_ao, v_dt, precision=jax.lax.Precision.HIGHEST)
    vbv = jnp.matmul(v_dt.T[None, :, :], bv, precision=jax.lax.Precision.HIGHEST)
    return vbv[:, pi_idx, pj_idx].astype(jnp.float64)


@partial(jax.jit, static_argnames=("m", "k_occ"))
def _build_gamma_3c_block_gpu(
    c_sub: jax.Array,     # (p_blk, n_pairs) float64
    w_mat: jax.Array,     # (M, K) float64
    iu: jax.Array,        # (MM,) int32
    ju: jax.Array,        # (MM,) int32
    pi_idx: jax.Array,    # (n_pairs,) int32
    pj_idx: jax.Array,    # (n_pairs,) int32
    scale: jax.Array,     # scalar float64 (-spin_mult)
    m: int,
    k_occ: int,
) -> jax.Array:
    """Build packed 3-index RI-K pair density `gamma_3c (MM, p_blk)` (FP64) for one aux block."""
    p_len = c_sub.shape[0]
    c_full = jnp.zeros((p_len, k_occ, k_occ), dtype=jnp.float64)
    c_full = c_full.at[:, pi_idx, pj_idx].set(c_sub)
    c_full = c_full.at[:, pj_idx, pi_idx].set(c_sub)
    tmp = jnp.matmul(w_mat[None, :, :], c_full, precision=jax.lax.Precision.HIGHEST)
    g_dense = scale * jnp.matmul(tmp, w_mat.T[None, :, :], precision=jax.lax.Precision.HIGHEST)
    return g_dense[:, iu, ju].T


def compute_ri_k_forces(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    coulomb: CoulombFitData,
    rqm: np.ndarray,
    rho_a: np.ndarray,
    rho_b: np.ndarray | None,
    *,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
    rmax: float = 16.0,
    normalize: bool = True,
    use_gpu: bool | None = None,
    exch_full_fit: Any = None,
) -> np.ndarray:
    """Exact analytical nuclear gradient `dE_x^{RI-K}/dR` `(natom, 3)` for Coulomb-metric RI-K (`PBE0/CAM-PBE/LC-wPBE`)."""
    natom = rqm.shape[0]
    if hf_alpha == 0.0 and hf_beta == 0.0:
        return np.zeros((natom, 3), dtype=np.float64)

    from scipy.linalg import cho_factor, solve_triangular as sp_solve_triangular
    from .cuda_ffi import cuda_ffi_available, eval_3c_aux_block_cuda, eval_rik_3c_forces_cuda
    from .integrals import build_aux_shell_blocks_cuda, build_screened_ao_pairs_cuda

    m = ao_basis.num_functions
    md = aux_basis.num_functions
    mm = (m * (m + 1)) // 2
    iu, ju = np.triu_indices(m)
    has_gpu = cuda_ffi_available()
    use_cuda_rik = (ao_basis.max_l <= 2) and (aux_basis.max_l <= 2) and has_gpu and (use_gpu is not False)
    use_direct_cuda_proj = (
        (coulomb.direct is not None)
        and use_cuda_rik
        and (
            exch_full_fit is None
            or getattr(exch_full_fit, "direct_mode", False)
            or float(getattr(exch_full_fit, "omega", -1.0)) != 0.0
        )
    )

    # Assemble 3c source: in-core J_3c (Md, MM), direct aux-blocked CUDA (zero 16 GB b_packed!), or fallback b_packed
    j3c: np.ndarray | None = None
    l_j_direct: np.ndarray | None = None
    b_src_direct: Any = None
    rqm_j_shared: jax.Array | None = None
    ao_pairs_shared: tuple[jax.Array, ...] | None = None
    aux_blocks_shared: tuple[tuple[int, int, tuple[jax.Array, ...]], ...] | None = None
    p_blk_shared: int = 0
    if coulomb.direct is None:
        j3c = np.zeros((md, mm), dtype=np.float64)
        if coulomb.kkind_d.shape[0] > 0:
            j3c[:, np.asarray(coulomb.kkind_d)] += np.asarray(coulomb.cool_d, dtype=np.float64)
        if coulomb.kkind_s.shape[0] > 0:
            j3c[:, np.asarray(coulomb.kkind_s)] += np.asarray(coulomb.cool_s, dtype=np.float64)
    elif use_direct_cuda_proj:
        max_p_frc = min(
            md,
            max(16, (256 * 1024 * 1024) // max(1, mm * 8)),
            max(16, (512 * 1024 * 1024) // max(1, m * m * 8)),
        )
        if (
            exch_full_fit is not None
            and getattr(exch_full_fit, "direct_mode", False)
            and exch_full_fit.direct_ao_pairs is not None
            and exch_full_fit.direct_aux_blocks is not None
            and exch_full_fit.direct_p_blk <= max_p_frc
        ):
            rqm_j_shared = exch_full_fit.direct_rqm
            ao_pairs_shared = exch_full_fit.direct_ao_pairs
            aux_blocks_shared = exch_full_fit.direct_aux_blocks
            p_blk_shared = exch_full_fit.direct_p_blk
        else:
            rqm_j_shared = jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64)
            ao_pairs_shared = build_screened_ao_pairs_cuda(ao_basis, rqm, rmax=rmax)
            aux_blocks_shared, p_blk_shared = build_aux_shell_blocks_cuda(aux_basis, max_p_frc)
    else:
        if exch_full_fit is None or float(getattr(exch_full_fit, "omega", -1.0)) != 0.0:
            exch_full_fit = build_lr_exchange_fit_data(
                ao_basis, aux_basis, rqm, omega=0.0, coulomb_reuse=coulomb, rmax=rmax, normalize=normalize
            )
        b_src_direct = exch_full_fit.b_packed
        if coulomb.use_cholesky_g:
            l_j_direct = np.tril(
                np.asarray(coulomb.g_cho_cpu[0] if coulomb.g_cho_cpu is not None else coulomb.g_mat, dtype=np.float64)
            )
        else:
            g_j = np.asarray(coulomb.g_mat, dtype=np.float64)
            g_j = 0.5 * (g_j + g_j.T)
            l_j_direct = np.tril(cho_factor(g_j, lower=True, check_finite=False)[0])

    # Build 2c metric W_lr if range-separated
    w_lr = (
        compute_two_center_metric_np(aux_basis, rqm, normalize=normalize, omega=omega_rs)
        if (hf_beta > 0.0 and omega_rs > 0.0)
        else None
    )

    g_cho_gpu_f64: tuple[jax.Array, bool] | None = None
    if has_gpu and coulomb.use_cholesky_g and (md * md * 8 <= 512 * 1024 * 1024):
        if coulomb.g_cho_cpu is not None:
            g_cho_gpu_f64 = (
                jnp.asarray(np.asarray(coulomb.g_cho_cpu[0], dtype=np.float64), dtype=jnp.float64),
                bool(coulomb.g_cho_cpu[1]),
            )
        else:
            g_cho_gpu_f64 = (jnp.asarray(coulomb.g_mat, dtype=jnp.float64), True)

    def _solve_gj(rhs_md_k: np.ndarray) -> np.ndarray:
        n_cols = rhs_md_k.shape[1]
        if g_cho_gpu_f64 is not None and (n_cols > 512):
            l_gpu, is_lower = g_cho_gpu_f64
            out = np.empty_like(rhs_md_k, dtype=np.float64)
            c_blk = 4096
            for c0 in range(0, n_cols, c_blk):
                c1 = min(n_cols, c0 + c_blk)
                rhs_j = jnp.asarray(rhs_md_k[:, c0:c1], dtype=jnp.float64)
                out[:, c0:c1] = np.asarray(
                    jax.device_get(jax.scipy.linalg.cho_solve((l_gpu, is_lower), rhs_j)),
                    dtype=np.float64,
                )
            return out
        if n_cols <= 4096 or coulomb.g_cho_cpu is not None:
            return np.asarray(solve_g_metric(coulomb, jnp.asarray(rhs_md_k, dtype=jnp.float64)), dtype=np.float64)
        out = np.empty_like(rhs_md_k, dtype=np.float64)
        for c0 in range(0, n_cols, 4096):
            c1 = min(n_cols, c0 + 4096)
            out[:, c0:c1] = np.asarray(
                solve_g_metric(coulomb, jnp.asarray(rhs_md_k[:, c0:c1], dtype=jnp.float64)),
                dtype=np.float64,
            )
        return out

    def _accum_gram_f64(acc: np.ndarray, a_mat: np.ndarray, b_mat: np.ndarray, w_vec: np.ndarray) -> None:
        n_cols = a_mat.shape[1]
        if has_gpu and (md * n_cols > 4_000_000):
            g_acc = jnp.zeros((md, md), dtype=jnp.float64)
            c_blk = 4096
            for c0 in range(0, n_cols, c_blk):
                c1 = min(n_cols, c0 + c_blk)
                a_j = jnp.asarray(a_mat[:, c0:c1], dtype=jnp.float64) * jnp.asarray(w_vec[c0:c1], dtype=jnp.float64)[None, :]
                b_j = jnp.asarray(b_mat[:, c0:c1], dtype=jnp.float64)
                g_acc = g_acc + jnp.matmul(a_j, b_j.T, precision=jax.lax.Precision.HIGHEST)
            acc += np.asarray(jax.device_get(g_acc), dtype=np.float64)
        else:
            acc += (a_mat * w_vec[None, :]) @ b_mat.T

    # Decompose spin densities P_sigma = sum_i n_i v_i v_i^T (exact for ground & excited densities!)
    spins = [(0.5 * rho_a, 2.0)] if rho_b is None else [(rho_a, 1.0), (rho_b, 1.0)]
    gamma_cc = np.zeros((md, md), dtype=np.float64)
    gamma_ct = np.zeros((md, md), dtype=np.float64)
    pair_mats: list[np.ndarray] = []
    pair_afs: list[np.ndarray] = []
    spin_rik_terms: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]] = []
    iu_j = jnp.asarray(iu, dtype=jnp.int32) if has_gpu else None
    ju_j = jnp.asarray(ju, dtype=jnp.int32) if has_gpu else None

    for p_sig, spin_mult in spins:
        p_sym = 0.5 * (p_sig + p_sig.T)
        evals, evecs = np.linalg.eigh(p_sym)
        keep = np.abs(evals) > 1e-12
        if not np.any(keep):
            continue
        n_v = evals[keep]
        v_mat = evecs[:, keep]  # (M, K)
        k_occ = v_mat.shape[1]

        # Build b_ij[P] = v_i^T J_3c[P] v_j (or B_ij = L_J^{-1} b_ij for direct-3c) for all i <= j
        pi_idx, pj_idx = np.triu_indices(k_occ)
        n_pairs = len(pi_idx)
        mult_pair = np.where(pi_idx == pj_idx, 1.0, 2.0)
        w_pair = spin_mult * mult_pair * n_v[pi_idx] * n_v[pj_idx]

        src_3c = j3c if j3c is not None else b_src_direct
        proj_ij = np.zeros((md, n_pairs), dtype=np.float64)
        blk_p = 64
        if use_direct_cuda_proj:
            assert iu_j is not None and ju_j is not None
            assert rqm_j_shared is not None and ao_pairs_shared is not None and aux_blocks_shared is not None
            v_j = jnp.asarray(v_mat, dtype=jnp.float64)
            pi_j = jnp.asarray(pi_idx, dtype=jnp.int32)
            pj_j = jnp.asarray(pj_idx, dtype=jnp.int32)
            for p0, p1, aux_blk_arrs in aux_blocks_shared:
                ck = p1 - p0
                j_blk = eval_3c_aux_block_cuda(
                    rqm_j_shared, *ao_pairs_shared, *aux_blk_arrs,
                    m_funcs=m, mm=mm, p_blk=p_blk_shared, normalize=normalize,
                )
                proj_blk = np.asarray(
                    jax.device_get(_proj_3c_vbv_chunk_gpu(j_blk, v_j, iu_j, ju_j, pi_j, pj_j, m)),
                    dtype=np.float64,
                )
                proj_ij[p0:p1] = proj_blk[:ck]
        elif has_gpu and (md * mm > 50_000 or coulomb.direct is not None):
            assert iu_j is not None and ju_j is not None
            v_j = jnp.asarray(v_mat, dtype=jnp.float64)
            pi_j = jnp.asarray(pi_idx, dtype=jnp.int32)
            pj_j = jnp.asarray(pj_idx, dtype=jnp.int32)
            src_dt = jnp.float32 if np.dtype(src_3c.dtype) == np.float32 else jnp.float64
            for p0 in range(0, md, blk_p):
                p1 = min(md, p0 + blk_p)
                ck = p1 - p0
                blk_slice = src_3c[p0:p1]
                if ck == blk_p:
                    j_blk = jnp.asarray(blk_slice, dtype=src_dt)
                else:
                    pad_np = np.zeros((blk_p, mm), dtype=np.float32 if src_dt == jnp.float32 else np.float64)
                    pad_np[:ck] = np.asarray(blk_slice)
                    j_blk = jnp.asarray(pad_np, dtype=src_dt)
                proj_blk = np.asarray(
                    jax.device_get(_proj_3c_vbv_chunk_gpu(j_blk, v_j, iu_j, ju_j, pi_j, pj_j, m)),
                    dtype=np.float64,
                )
                proj_ij[p0:p1] = proj_blk[:ck]
        else:
            for p0 in range(0, md, blk_p):
                p1 = min(md, p0 + blk_p)
                ck = p1 - p0
                mat_ao = np.zeros((ck, m, m), dtype=np.float64)
                blk = np.asarray(src_3c[p0:p1], dtype=np.float64)
                mat_ao[:, ju, iu] = blk
                mat_ao[:, iu, ju] = blk
                bv = np.matmul(mat_ao, v_mat)                 # (ck, M, K)
                vbv = np.matmul(v_mat.T[None, :, :], bv)      # (ck, K, K)
                proj_ij[p0:p1] = vbv[:, pi_idx, pj_idx]

        if j3c is not None or use_direct_cuda_proj:
            c_ij = _solve_gj(proj_ij)  # (Md, n_pairs)
        else:
            assert l_j_direct is not None
            c_ij = sp_solve_triangular(l_j_direct, proj_ij, lower=True, trans="T", check_finite=False)
        del proj_ij

        _accum_gram_f64(gamma_cc, c_ij, c_ij, w_pair)

        c_tilde_tot = float(hf_alpha) * c_ij
        if w_lr is not None and hf_beta > 0.0:
            c_tilde_lr = _solve_gj(w_lr @ c_ij)
            _accum_gram_f64(gamma_ct, c_ij, c_tilde_lr, w_pair)
            c_tilde_tot = c_tilde_tot + float(hf_beta) * c_tilde_lr
            del c_tilde_lr
        del c_ij

        if use_cuda_rik:
            spin_rik_terms.append(
                (
                    (v_mat * n_v[None, :]).astype(np.float64),
                    pi_idx.astype(np.int32),
                    pj_idx.astype(np.int32),
                    float(spin_mult),
                    c_tilde_tot,
                )
            )
        else:
            # Compress exact rank-1 terms via thin SVD on `(Md, n_pairs)` BEFORE forming (M, M) matrices
            # (avoids allocating O(n_pairs * M^2) RAM on large systems while preserving exact 1e-15 parity!)
            af_spin = -c_tilde_tot * w_pair[None, :]  # (Md, n_pairs)
            del c_tilde_tot
            u_s, s_v, vt_s = np.linalg.svd(af_spin, full_matrices=False)
            keep_s = s_v > (1e-11 * float(s_v[0])) if s_v.size > 0 else np.zeros((0,), dtype=bool)
            for r_idx in np.where(keep_s)[0]:
                w_r = s_v[r_idx] * vt_s[r_idx]
                m_sym = np.zeros((k_occ, k_occ), dtype=np.float64)
                m_sym[pi_idx, pj_idx] = 0.5 * w_r
                m_sym = m_sym + m_sym.T
                pair_mats.append(v_mat @ m_sym @ v_mat.T)
                pair_afs.append(u_s[:, r_idx])

    aux_grps = _shell_prims_by_l(aux_basis, rqm)
    grad = np.zeros((natom, 3), dtype=np.float64)

    # 1. Exact 2-center metric gradients (G_J and W_lr)
    m2c_g = 0.5 * float(hf_alpha) * gamma_cc + 0.5 * float(hf_beta) * (gamma_ct + gamma_ct.T)
    grad += _grad_2c_metric_np(aux_grps, m2c_g, natom, normalize=normalize, omega=0.0)
    if w_lr is not None and hf_beta > 0.0:
        m2c_w = -0.5 * float(hf_beta) * gamma_cc
        grad += _grad_2c_metric_np(aux_grps, m2c_w, natom, normalize=normalize, omega=omega_rs)

    # 2. Exact 3-center gradient sum_{mu,nu,P} Gamma[mu,nu,P] d(mu nu | 1/r | P)/dR
    if use_cuda_rik:
        if not spin_rik_terms:
            return grad
        assert iu_j is not None and ju_j is not None

        if ao_pairs_shared is None or aux_blocks_shared is None or rqm_j_shared is None:
            max_p = min(
                md,
                max(16, (256 * 1024 * 1024) // max(1, mm * 8)),
                max(16, (512 * 1024 * 1024) // max(1, m * m * 8)),
            )
            rqm_j_shared = jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64)
            ao_pairs_shared = build_screened_ao_pairs_cuda(ao_basis, rqm, rmax=rmax)
            aux_blocks_shared, p_blk_shared = build_aux_shell_blocks_cuda(aux_basis, max_p)

        if ao_pairs_shared[0].shape[0] == 0:
            return grad

        p_blk_fixed = p_blk_shared
        spin_gpu_prep = [
            (
                jnp.asarray(w_mat_f64, dtype=jnp.float64),
                jnp.asarray(pi_s, dtype=jnp.int32),
                jnp.asarray(pj_s, dtype=jnp.int32),
                jnp.asarray(-s_mult, dtype=jnp.float64),
                w_mat_f64.shape[1],
                c_t_f64,
            )
            for (w_mat_f64, pi_s, pj_s, s_mult, c_t_f64) in spin_rik_terms
        ]

        grad_3c_acc = jnp.zeros((natom, 3), dtype=jnp.float64)
        for p0, p1, aux_blk_arrs in aux_blocks_shared:
            cur_p = p1 - p0
            gamma_blk = jnp.zeros((mm, p_blk_fixed), dtype=jnp.float64)
            for w_j, pi_j, pj_j, scale_j, k_occ_s, c_t_f64 in spin_gpu_prep:
                if cur_p == p_blk_fixed:
                    c_sub_j = jnp.asarray(c_t_f64[p0:p1], dtype=jnp.float64)
                else:
                    c_pad = np.zeros((p_blk_fixed, c_t_f64.shape[1]), dtype=jnp.float64)
                    c_pad[:cur_p] = c_t_f64[p0:p1]
                    c_sub_j = jnp.asarray(c_pad, dtype=jnp.float64)
                gamma_blk = gamma_blk + _build_gamma_3c_block_gpu(
                    c_sub_j, w_j, iu_j, ju_j, pi_j, pj_j, scale_j, m, k_occ_s
                )

            g_blk = eval_rik_3c_forces_cuda(
                rqm_j_shared,
                *ao_pairs_shared,
                *aux_blk_arrs,
                gamma_blk,
                m_funcs=m,
                normalize=normalize,
                rmax=rmax,
            )
            grad_3c_acc = grad_3c_acc + g_blk

        grad += np.asarray(jax.device_get(grad_3c_acc), dtype=np.float64)
        return grad

    if not pair_mats:
        return grad

    # Final thin SVD across alpha+beta modes if open-shell produced > md modes
    af_mat = np.stack(pair_afs, axis=0)  # (K_modes, Md)
    p_stack = np.stack(pair_mats, axis=0)  # (K_modes, M, M)
    if af_mat.shape[0] > md:
        u_s, s_v, vt_s = np.linalg.svd(af_mat, full_matrices=False)
        keep_s = s_v > (1e-11 * float(s_v[0])) if s_v.size > 0 else np.zeros((0,), dtype=bool)
        if np.any(keep_s):
            w_u = u_s[:, keep_s] * s_v[None, keep_s]  # (K_modes, R_svd)
            p_stack = np.tensordot(w_u.T, p_stack, axes=([1], [0]))  # (R_svd, M, M)
            af_mat = vt_s[keep_s]  # (R_svd, Md)
        else:
            return grad

    ao_grps = _shell_prims_by_l(ao_basis, rqm)
    diff_at = rqm[:, None, :] - rqm[None, :, :]
    d2_at = np.sum(diff_at * diff_at, axis=-1)
    atmin = ao_basis.atmin
    mu_at = (atmin[:, None] * atmin[None, :]) / (atmin[:, None] + atmin[None, :])
    neighbor_atoms = (mu_at * d2_at) < rmax

    n_modes = af_mat.shape[0]
    run_gpu = (
        (((m * md > 10_000) or (n_modes > 16)) and ao_basis.max_l <= 2 and aux_basis.max_l <= 2)
        if use_gpu is None
        else (bool(use_gpu) and ao_basis.max_l <= 2 and aux_basis.max_l <= 2)
    )

    if not run_gpu:
        for k_m in range(n_modes):
            p_k = p_stack[k_m]
            af_k = af_mat[k_m]
            aux_c_np = {}
            for l_c in range(aux_basis.max_l + 1):
                gc = aux_grps[l_c]
                if gc["num_shells"] > 0:
                    deg_c = ANG_DEG[l_c]
                    c0 = int(gc["shell_func_start"][0])
                    af_sh = af_k[c0 : c0 + gc["num_shells"] * deg_c].reshape(gc["num_shells"], deg_c)
                    aux_c_np[l_c] = (
                        gc["shell_atom"][gc["prim_local_sh"]],
                        gc["prim_pos"],
                        gc["prim_exp"],
                        gc["prim_coef"],
                        af_sh[gc["prim_local_sh"]],
                    )
            for l_a in range(ao_basis.max_l + 1):
                for l_b in range(l_a + 1):
                    ga, gb = ao_grps[l_a], ao_grps[l_b]
                    if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                        continue
                    same_l = l_a == l_b
                    na, nb = ga["num_shells"], gb["num_shells"]
                    ia, ib = (
                        np.tril_indices(na)
                        if same_l
                        else tuple(x.ravel() for x in np.meshgrid(np.arange(na), np.arange(nb), indexing="ij"))
                    )
                    keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
                    allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
                    if len(allowed_sp) == 0:
                        continue
                    pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(
                        ga, gb, same_l, allowed_shell_pairs=allowed_sp
                    )
                    ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
                    al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
                    ca_all, cb_all = ga["prim_coef"][pa_idx], gb["prim_coef"][pb_idx]
                    rab = ra_all - rb_all
                    rexp = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
                    sel = np.where(rexp < rmax)[0]
                    if len(sel) == 0:
                        continue
                    deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                    p_sp = _extract_shell_pair_weights(
                        p_k, sh_a, sh_b, ga["shell_func_start"][sh_a], gb["shell_func_start"][sh_b], deg_a, deg_b, same_l
                    )
                    at_a_s = ga["shell_atom"][sh_a][sp_id[sel]]
                    at_b_s = gb["shell_atom"][sh_b][sp_id[sel]]
                    p_s = p_sp[sp_id[sel]]
                    for l_c, (at_c, rc_c, gam_c, cc_c, af_c) in aux_c_np.items():
                        gra_3, grb_3, grc_3 = _grad_3c_analytic_np(
                            l_a, l_b, l_c, normalize,
                            ra_all[sel], rb_all[sel], al_all[sel], be_all[sel], ca_all[sel], cb_all[sel],
                            p_s, rc_c, gam_c, cc_c, af_c,
                        )
                        np.add.at(grad, at_a_s, gra_3)
                        np.add.at(grad, at_b_s, grb_3)
                        np.add.at(grad, at_c, grc_3)
        return grad

    # GPU-batched multi-mode Hermite 3c RI-K forces: evaluates `hermite_r_3d` ONCE per `(B_blk, K_blk)` tile!
    tuv_c_idx = {k: i for i, k in enumerate(_tuv_list_up_to(2))}
    r_blk = 64
    k_blk = 256
    b_blk = 256

    aux_by_bucket: dict[int, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = {
        0: ([], [], [], [], []),
        2: ([], [], [], [], []),
    }
    for l_c in (0, 1, 2):
        gc = aux_grps[l_c]
        if gc["num_shells"] == 0:
            continue
        deg_c = ANG_DEG[l_c]
        c0 = int(gc["shell_func_start"][0])
        gam_p = gc["prim_exp"]
        n_pc = len(gam_p)
        ec_p = hermite_e_single_center_1d_np(l_c, 0.5 / gam_p)
        scales_c = _comp_axial_scales(l_c, normalize)
        b_key = 0 if l_c == 0 else 2
        q_dim_c = 1 if b_key == 0 else 10
        herm_c = np.zeros((n_pc, deg_c, q_dim_c), dtype=np.float64)
        for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[l_c]):
            sc = scales_c[idx_c]
            for tp in range(kx + 1):
                ectp = ec_p.get((kx, tp))
                if ectp is None:
                    continue
                for up in range(ky + 1):
                    ecup = ec_p.get((ky, up))
                    if ecup is None:
                        continue
                    for vp in range(kz + 1):
                        ecvp = ec_p.get((kz, vp))
                        if ecvp is None:
                            continue
                        sign = -1.0 if ((tp + up + vp) & 1) else 1.0
                        herm_c[:, idx_c, tuv_c_idx[(tp, up, vp)]] += sign * sc * ectp * ecup * ecvp
        af_sh_all = af_mat[:, c0 : c0 + gc["num_shells"] * deg_c].reshape(n_modes, gc["num_shells"], deg_c)
        af_prim_all = af_sh_all[:, gc["prim_local_sh"], :]  # (n_modes, n_pc, deg_c)
        q_ec_all = np.einsum("mkd,kdq->kmq", af_prim_all, herm_c)  # (n_pc, n_modes, q_dim_c)
        rl, gl, cl, al_c, ql = aux_by_bucket[b_key]
        rl.append(gc["prim_pos"])
        gl.append(gam_p)
        cl.append(gc["prim_coef"])
        al_c.append(gc["shell_atom"][gc["prim_local_sh"]])
        ql.append(q_ec_all)

    aux_chunks = []
    atc_parts: list[np.ndarray] = []
    for l_c_max in (0, 2):
        rl, gl, cl, al_c, ql = aux_by_bucket[l_c_max]
        if not rl:
            continue
        rc_b = np.concatenate(rl, axis=0)
        gam_b = np.concatenate(gl, axis=0)
        cc_b = np.concatenate(cl, axis=0)
        atc_b = np.concatenate(al_c, axis=0)
        qec_b = np.concatenate(ql, axis=0)  # (K_tot_b, n_modes, q_dim_c)
        atc_parts.append(atc_b)
        q_dim_c = 1 if l_c_max == 0 else 10
        k_tot_b = len(gam_b)
        for k0 in range(0, k_tot_b, k_blk):
            k1 = min(k0 + k_blk, k_tot_b)
            cur_k = k1 - k0
            rc_p = np.zeros((k_blk, 3), dtype=np.float64)
            rc_p[:cur_k] = rc_b[k0:k1]
            gm_p = np.ones(k_blk, dtype=np.float64)
            gm_p[:cur_k] = gam_b[k0:k1]
            cc_p = np.zeros(k_blk, dtype=np.float64)
            cc_p[:cur_k] = cc_b[k0:k1]
            cc_g_j = jnp.asarray(cc_p / gm_p, dtype=jnp.float64)
            qec_mode_chunks = []
            for m0 in range(0, n_modes, r_blk):
                m1 = min(m0 + r_blk, n_modes)
                cm = m1 - m0
                qp = np.zeros((k_blk, r_blk, q_dim_c), dtype=np.float64)
                qp[:cur_k, :cm] = qec_b[k0:k1, m0:m1]
                qec_mode_chunks.append(jnp.asarray(qp, dtype=jnp.float64))
            aux_chunks.append((l_c_max, cur_k, jnp.asarray(rc_p), jnp.asarray(gm_p), cc_g_j, qec_mode_chunks))

    if not aux_chunks:
        return grad
    atc_all_aux = np.concatenate(atc_parts, axis=0)
    dev_grc_accs = [jnp.zeros((k_blk, 3), dtype=jnp.float64) for _ in aux_chunks]

    for l_a in (0, 1, 2):
        for l_b in range(l_a + 1):
            ga, gb = ao_grps[l_a], ao_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            na, nb = ga["num_shells"], gb["num_shells"]
            ia, ib = (
                np.tril_indices(na)
                if same_l
                else tuple(x.ravel() for x in np.meshgrid(np.arange(na), np.arange(nb), indexing="ij"))
            )
            keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
            allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
            if len(allowed_sp) == 0:
                continue
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(
                ga, gb, same_l, allowed_shell_pairs=allowed_sp
            )
            ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
            al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
            ca_all, cb_all = ga["prim_coef"][pa_idx], gb["prim_coef"][pb_idx]
            rab = ra_all - rb_all
            rexp = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
            sel = np.where(rexp < rmax)[0]
            if len(sel) == 0:
                continue

            l_ab_max = 2 if (l_a + l_b <= 2) else 4
            q0_dim = 10 if l_ab_max == 2 else 35
            qd_dim = 20 if l_ab_max == 2 else 56
            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            dab = deg_a * deg_b
            scales_a = np.asarray(_comp_axial_scales(l_a, normalize), dtype=np.float64)
            scales_b = np.asarray(_comp_axial_scales(l_b, normalize), dtype=np.float64)
            fa_s = ga["shell_func_start"][sh_a]
            fb_s = gb["shell_func_start"][sh_b]
            sp_sel = sp_id[sel]
            at_a_s = ga["shell_atom"][sh_a][sp_sel]
            at_b_s = gb["shell_atom"][sh_b][sp_sel]
            ra_s, rb_s = ra_all[sel], rb_all[sel]
            al_s, be_s = al_all[sel], be_all[sel]
            ca_s, cb_s = ca_all[sel], cb_all[sel]

            # Extract shell-pair weights for all modes at once: `(n_sp, n_modes, deg_a, deg_b)`
            off_a = fa_s[:, None] + np.arange(deg_a, dtype=np.int32)[None, :]
            off_b = fb_s[:, None] + np.arange(deg_b, dtype=np.int32)[None, :]
            p_sp_all = p_stack[:, off_a[:, :, None], off_b[:, None, :]].transpose(1, 0, 2, 3)  # (n_sp, n_modes, da, db)
            if same_l:
                off_diag = (sh_a != sh_b).astype(np.float64)[:, None, None, None]
                p_sp_all = p_sp_all * (1.0 + off_diag)
            else:
                p_sp_all = 2.0 * p_sp_all
            scale_ab = (scales_a[:, None] * scales_b[None, :]).reshape(dab)
            p_sp_flat = p_sp_all.reshape(len(sh_a), n_modes, dab) * scale_ab[None, None, :]

            n_sel = len(sel)
            ga_out = np.zeros((n_sel, 3), dtype=np.float64)
            gb_out = np.zeros((n_sel, 3), dtype=np.float64)

            for s0 in range(0, n_sel, b_blk):
                s1 = min(s0 + b_blk, n_sel)
                cur_b = s1 - s0
                ra_c, rb_c = ra_s[s0:s1], rb_s[s0:s1]
                al_c, be_c = al_s[s0:s1], be_s[s0:s1]
                ca_c, cb_c = ca_s[s0:s1], cb_s[s0:s1]
                p_c = al_c + be_c
                inv_p = 1.0 / p_c
                inv_2p = 0.5 * inv_p
                kab_c = np.exp(-(al_c * be_c * inv_p) * np.sum((ra_c - rb_c) ** 2, axis=-1))
                p_pos_c = (al_c[:, None] * ra_c + be_c[:, None] * rb_c) * inv_p[:, None]
                pref_b_c = ca_c * cb_c * kab_c * PI5 * inv_p

                ex = hermite_e_1d_np(l_a + 1, l_b, p_pos_c[:, 0] - ra_c[:, 0], p_pos_c[:, 0] - rb_c[:, 0], inv_2p)
                ey = hermite_e_1d_np(l_a + 1, l_b, p_pos_c[:, 1] - ra_c[:, 1], p_pos_c[:, 1] - rb_c[:, 1], inv_2p)
                ez = hermite_e_1d_np(l_a + 1, l_b, p_pos_c[:, 2] - ra_c[:, 2], p_pos_c[:, 2] - rb_c[:, 2], inv_2p)
                zeros = np.zeros_like(p_c)

                h_e0 = np.zeros((cur_b, dab, q0_dim), dtype=np.float64)
                h_dx = np.zeros((cur_b, dab, qd_dim), dtype=np.float64)
                h_dy = np.zeros((cur_b, dab, qd_dim), dtype=np.float64)
                h_dz = np.zeros((cur_b, dab, qd_dim), dtype=np.float64)
                tuv_lo_idx = TUV_INDEX_L4
                tuv_hi_idx = TUV_INDEX_L5
                max_tuv_sum = l_ab_max + 1
                for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                    for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                        ab_i = idx_a * deg_b + idx_b
                        for t in range(ix + jx + 2):
                            ex0 = ex.get((ix, jx, t), zeros)
                            dax = _da_1d_np(ex, al_c, ix, jx, t, zeros)
                            for u in range(iy + jy + 2):
                                if t + u > max_tuv_sum:
                                    break
                                ey0 = ey.get((iy, jy, u), zeros)
                                day = _da_1d_np(ey, al_c, iy, jy, u, zeros)
                                for v in range(iz_p + jz + 2):
                                    if t + u + v > max_tuv_sum:
                                        break
                                    ez0 = ez.get((iz_p, jz, v), zeros)
                                    daz = _da_1d_np(ez, al_c, iz_p, jz, v, zeros)
                                    ih = tuv_hi_idx[(t, u, v)]
                                    if t <= ix + jx and u <= iy + jy and v <= iz_p + jz:
                                        h_e0[:, ab_i, tuv_lo_idx[(t, u, v)]] += ex0 * ey0 * ez0
                                    if u <= iy + jy and v <= iz_p + jz:
                                        h_dx[:, ab_i, ih] += dax * ey0 * ez0
                                    if t <= ix + jx and v <= iz_p + jz:
                                        h_dy[:, ab_i, ih] += ex0 * day * ez0
                                    if t <= ix + jx and u <= iy + jy:
                                        h_dz[:, ab_i, ih] += ex0 * ey0 * daz

                pos_pad = np.zeros((b_blk, 3), dtype=np.float64)
                pos_pad[:cur_b] = p_pos_c
                exp_pad = np.ones(b_blk, dtype=np.float64)
                exp_pad[:cur_b] = p_c
                prb_pad = np.zeros(b_blk, dtype=np.float64)
                prb_pad[:cur_b] = pref_b_c
                pos_j = jnp.asarray(pos_pad)
                exp_j = jnp.asarray(exp_pad)
                prb_j = jnp.asarray(prb_pad)

                # Precompute mode-chunked Hermite multipoles for this B_blk once across all K_chunks
                p_b_modes = p_sp_flat[sp_sel[s0:s1]]  # (cur_b, n_modes, dab)
                ab_mode_chunks = []
                for m0 in range(0, n_modes, r_blk):
                    m1 = min(m0 + r_blk, n_modes)
                    cm = m1 - m0
                    pm_c = p_b_modes[:, m0:m1, :]
                    q0_p = np.zeros((b_blk, r_blk, q0_dim), dtype=np.float64)
                    qx_p = np.zeros((b_blk, r_blk, qd_dim), dtype=np.float64)
                    qy_p = np.zeros((b_blk, r_blk, qd_dim), dtype=np.float64)
                    qz_p = np.zeros((b_blk, r_blk, qd_dim), dtype=np.float64)
                    q0_p[:cur_b, :cm] = np.einsum("bmd,bdq->bmq", pm_c, h_e0)
                    qx_p[:cur_b, :cm] = np.einsum("bmd,bdq->bmq", pm_c, h_dx)
                    qy_p[:cur_b, :cm] = np.einsum("bmd,bdq->bmq", pm_c, h_dy)
                    qz_p[:cur_b, :cm] = np.einsum("bmd,bdq->bmq", pm_c, h_dz)
                    ab_mode_chunks.append((jnp.asarray(q0_p), jnp.asarray(qx_p), jnp.asarray(qy_p), jnp.asarray(qz_p)))

                ga_acc = jnp.zeros((b_blk, 3), dtype=jnp.float64)
                gb_acc = jnp.zeros((b_blk, 3), dtype=jnp.float64)
                for ci, (l_c_max, _, rc_j, gm_j, cc_g_j, qec_m_list) in enumerate(aux_chunks):
                    r_stack = _hermite_r_scaled_rik_gpu(l_ab_max + l_c_max + 1, pos_j, exp_j, rc_j, gm_j)
                    for mi, (q0_j, qx_j, qy_j, qz_j) in enumerate(ab_mode_chunks):
                        ga_j, gb_j, gc_j = _contract_3c_rik_modes_gpu(
                            l_ab_max, l_c_max, r_stack, prb_j, q0_j, qx_j, qy_j, qz_j, cc_g_j, qec_m_list[mi]
                        )
                        ga_acc = ga_acc + ga_j
                        gb_acc = gb_acc + gb_j
                        dev_grc_accs[ci] = dev_grc_accs[ci] + gc_j

                ga_out[s0:s1] = np.asarray(ga_acc, dtype=np.float64)[:cur_b]
                gb_out[s0:s1] = np.asarray(gb_acc, dtype=np.float64)[:cur_b]

            np.add.at(grad, at_a_s, ga_out)
            np.add.at(grad, at_b_s, gb_out)

    host_grc = jax.device_get(dev_grc_accs)
    all_grc_np = np.concatenate(
        [np.asarray(host_grc[ci], dtype=np.float64)[: aux_chunks[ci][1]] for ci in range(len(aux_chunks))],
        axis=0,
    )
    np.add.at(grad, atc_all_aux, all_grc_np)
    return grad


def _eval_nonxc_forces_large_cuda(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    iz: np.ndarray,
    rqm: np.ndarray,
    rho_tot: np.ndarray,
    neg_w: np.ndarray,
    af: np.ndarray | jax.Array,
    *,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
    rmax: float = 16.0,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Chunked native CUDA non-XC analytical forces for arbitrarily large molecules (`s, p, 6d`).

    Pre-screens AO primitive pairs with `mu * d^2 < max(45.0, rmax)` and runs `LioEvalNonxcForcesF64`
    with empty `g2_*` arrays (engaging the exact FP64 2D `k_frc_aux_2c_direct` kernel) and 52 MiB-capped
    chunked multipole scratch — supporting Valinomycin (168 atoms), Olestra (453 atoms), and Crambin (642 atoms).
    """
    from .cuda_ffi import eval_nonxc_forces_cuda

    m_funcs = ao_basis.num_functions
    r_cut = max(45.0, float(rmax))

    diff_at = rqm[:, None, :] - rqm[None, :, :]
    d2_at = np.sum(diff_at * diff_at, axis=-1)
    atmin = ao_basis.atmin
    mu_at = (atmin[:, None] * atmin[None, :]) / (atmin[:, None] + atmin[None, :])
    neighbor_atoms = (mu_at * d2_at) < r_cut

    ao_grps = _shell_prims_by_l(ao_basis, rqm)
    aux_grps = _shell_prims_by_l(aux_basis, rqm)

    f_ao_at_a, f_ao_at_b, f_ao_la, f_ao_lb = [], [], [], []
    f_ao_fa0, f_ao_fb0, f_ao_same, f_ao_al, f_ao_be, f_ao_cacb = [], [], [], [], [], []
    for l_a in range(ao_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = ao_grps[l_a], ao_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            na, nb = ga["num_shells"], gb["num_shells"]
            if same_l:
                ia, ib = np.tril_indices(na)
            else:
                ia, ib = (x.ravel() for x in np.meshgrid(np.arange(na), np.arange(nb), indexing="ij"))
            keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
            allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
            if len(allowed_sp) == 0:
                continue
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(
                ga, gb, same_l, allowed_shell_pairs=allowed_sp
            )
            if len(pa_idx) == 0:
                continue
            ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
            al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
            rab = ra_all - rb_all
            mu_d2 = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
            sel = np.where(mu_d2 < r_cut)[0]
            if len(sel) == 0:
                continue
            sp_s = sp_id[sel]
            pa_s = pa_idx[sel]
            pb_s = pb_idx[sel]
            n_sel = len(sel)
            f_ao_at_a.append(ga["shell_atom"][sh_a][sp_s].astype(np.int32))
            f_ao_at_b.append(gb["shell_atom"][sh_b][sp_s].astype(np.int32))
            f_ao_la.append(np.full(n_sel, l_a, dtype=np.int32))
            f_ao_lb.append(np.full(n_sel, l_b, dtype=np.int32))
            f_ao_fa0.append(ga["shell_func_start"][sh_a][sp_s].astype(np.int32))
            f_ao_fb0.append(gb["shell_func_start"][sh_b][sp_s].astype(np.int32))
            same_sh = (sh_a[sp_s] == sh_b[sp_s]) if same_l else np.zeros(n_sel, dtype=bool)
            f_ao_same.append(same_sh.astype(np.int32))
            f_ao_al.append(al_all[sel].astype(np.float64))
            f_ao_be.append(be_all[sel].astype(np.float64))
            f_ao_cacb.append((ga["prim_coef"][pa_s] * gb["prim_coef"][pb_s]).astype(np.float64))

    f_aux_at_c, f_aux_lc, f_aux_fc0, f_aux_gam, f_aux_ccg = [], [], [], [], []
    for l_c in range(aux_basis.max_l + 1):
        gc = aux_grps[l_c]
        if gc["num_shells"] == 0:
            continue
        psh = gc["prim_local_sh"]
        gam_np = gc["prim_exp"].astype(np.float64)
        cc_np = gc["prim_coef"].astype(np.float64)
        f_aux_at_c.append(gc["shell_atom"][psh].astype(np.int32))
        f_aux_lc.append(np.full(len(psh), l_c, dtype=np.int32))
        f_aux_fc0.append(gc["shell_func_start"][psh].astype(np.int32))
        f_aux_gam.append(gam_np)
        f_aux_ccg.append(cc_np / gam_np)

    def _cat_i32(parts: list[np.ndarray]) -> jax.Array:
        return jnp.asarray(np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.int32), dtype=jnp.int32)

    def _cat_f64(parts: list[np.ndarray]) -> jax.Array:
        return jnp.asarray(np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.float64), dtype=jnp.float64)

    from .cuda_ffi import eval_frc_vmm_fmm_far_cuda, eval_nonxc_forces_cuda
    from .fmm_mm import build_mm_fmm_partition

    empty_i32 = jnp.zeros((0,), dtype=jnp.int32)
    empty_f64 = jnp.zeros((0,), dtype=jnp.float64)
    has_mm = rmm is not None and pc_mm is not None and len(pc_mm) > 0
    ao_arrs = (
        _cat_i32(f_ao_at_a), _cat_i32(f_ao_at_b), _cat_i32(f_ao_la), _cat_i32(f_ao_lb),
        _cat_i32(f_ao_fa0), _cat_i32(f_ao_fb0), _cat_i32(f_ao_same),
        _cat_f64(f_ao_al), _cat_f64(f_ao_be), _cat_f64(f_ao_cacb),
    )
    rqm_j = jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64)
    iz_j = jnp.asarray(iz, dtype=jnp.float64)
    rho_j = jnp.asarray(np.ascontiguousarray(rho_tot, dtype=np.float64), dtype=jnp.float64)
    neg_w_j = jnp.asarray(np.ascontiguousarray(neg_w, dtype=np.float64), dtype=jnp.float64)
    af_j = jnp.asarray(af, dtype=jnp.float64)

    fmm_part = None
    if has_mm:
        assert rmm is not None and pc_mm is not None
        fmm_part = build_mm_fmm_partition(
            rqm, rmm, pc_mm, ao_arrs[0], ao_arrs[1], ao_arrs[7], ao_arrs[8],
            atmin=ao_basis.atmin,
        )
        if fmm_part is not None:
            rmm_j = jnp.asarray(fmm_part.rmm_near, dtype=jnp.float64)
            qmm_j = jnp.asarray(fmm_part.qmm_near, dtype=jnp.float64)
        else:
            rmm_j = jnp.asarray(np.ascontiguousarray(rmm, dtype=np.float64), dtype=jnp.float64)
            qmm_j = jnp.asarray(np.ascontiguousarray(pc_mm, dtype=np.float64), dtype=jnp.float64)
    else:
        rmm_j = jnp.zeros((0, 3), dtype=jnp.float64)
        qmm_j = jnp.zeros((0,), dtype=jnp.float64)

    dqm_j, dcl_j = eval_nonxc_forces_cuda(
        rqm_j, iz_j, rmm_j, qmm_j, rho_j, neg_w_j, af_j,
        *ao_arrs,
        _cat_i32(f_aux_at_c), _cat_i32(f_aux_lc), _cat_i32(f_aux_fc0), _cat_f64(f_aux_gam), _cat_f64(f_aux_ccg),
        empty_i32, empty_i32, empty_i32, empty_i32, empty_i32, empty_i32, empty_i32,
        empty_f64, empty_f64, empty_f64,
        m_funcs=m_funcs,
        normalize=normalize,
        rmax=float(rmax),
    )
    if fmm_part is not None:
        assert pc_mm is not None
        dqm_far_j, dcl_far_j = eval_frc_vmm_fmm_far_cuda(
            rqm_j,
            iz_j,
            jnp.asarray(fmm_part.rmm_far, dtype=jnp.float64),
            jnp.asarray(fmm_part.qmm_far, dtype=jnp.float64),
            rho_j,
            fmm_part.cell_centers_j,
            fmm_part.grid_to_cell_j,
            *ao_arrs,
            m_funcs=m_funcs,
            normalize=normalize,
            qmin=fmm_part.qmin,
            inv_h=fmm_part.inv_h,
            grid_shape=fmm_part.grid_shape,
        )
        dqm_np, dcl_near_np, dcl_far_np = jax.device_get((dqm_j + dqm_far_j, dcl_j, dcl_far_j))
        dcl_full = np.empty((len(pc_mm), 3), dtype=np.float64)
        if len(fmm_part.near_idx) > 0:
            dcl_full[fmm_part.near_idx] = np.asarray(dcl_near_np, dtype=np.float64)
        dcl_full[fmm_part.far_idx] = np.asarray(dcl_far_np, dtype=np.float64)
        return np.array(dqm_np, dtype=np.float64, copy=True), dcl_full
    if has_mm:
        dqm_np, dcl_np = jax.device_get((dqm_j, dcl_j))
        return np.array(dqm_np, dtype=np.float64, copy=True), np.array(dcl_np, dtype=np.float64, copy=True)
    dqm_np = np.asarray(jax.device_get(dqm_j), dtype=np.float64)
    return np.array(dqm_np, dtype=np.float64, copy=True), np.zeros((0, 3), dtype=np.float64)


def compute_all_forces(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    coulomb: CoulombFitData,
    xc_cache_final: XCCache,
    iz: np.ndarray,
    rqm: np.ndarray,
    rho_a: np.ndarray,
    rho_b: np.ndarray | None,
    w_energy_mat: np.ndarray,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
    rmax: float = 16.0,
    rmaxs: float = 5.0,
    normalize: bool = True,
    ecp_data: Any = None,
    cutecp: bool = True,
    cut2_0: float = 35.0,
    cut3_0: float = 45.0,
    ecp_full_range: bool = False,
    dftd3: bool = False,
    iz_orig: np.ndarray | None = None,
    hubbard_u_spec: Any = None,
    pcm_cavity: Any = None,
    pcm_charges: np.ndarray | None = None,
    polarizable_mm: Any = None,
    mm_dipoles: np.ndarray | None = None,
    need_pe_mm_grad: bool = True,
    dft_groups_final: Any = None,
    exact_xc_grid_grad: bool = False,
    prefer_gpu_3c: bool = False,
    mo_occ_a: np.ndarray | None = None,
    mo_occ_b: np.ndarray | None = None,
    exch_full_fit: Any = None,
    exch_lr_fit: Any = None,
    timer: HierarchicalTimer | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute analytical gradients `(dxyzqm (natom, 3), dxyzcl (nsol, 3))` in Hartree/Bohr."""
    if timer is not None:
        timer.start("Forces")
    natom = len(iz)
    has_mm = rmm is not None and pc_mm is not None and len(pc_mm) > 0
    nsol = len(pc_mm) if has_mm else 0

    dxyzqm = np.zeros((natom, 3), dtype=np.float64)
    dxyzcl = np.zeros((nsol, 3), dtype=np.float64)

    rho_tot = rho_a if rho_b is None else (rho_a + rho_b)
    neg_w = -w_energy_mat
    if hubbard_u_spec is not None:
        from .dftu import compute_dftu_pulay_matrix

        neg_w = neg_w + compute_dftu_pulay_matrix(hubbard_u_spec, rho_a, rho_b)

    # Pre-evaluate COSX exchange forces so its exact overlap-fit dS term folds directly into neg_w!
    dxyzqm_cosx = np.zeros((natom, 3), dtype=np.float64)
    cosx_handled_full = False
    cosx_handled_lr = False
    spin_exch_fac = 0.25 if rho_b is None else 0.50
    if (
        xc_cache_final.hf_alpha > 0.0
        and exch_full_fit is not None
        and getattr(exch_full_fit, "cosx_data", None) is not None
    ):
        from .cosx import compute_cosx_forces

        g_c, ws_c = compute_cosx_forces(
            exch_full_fit.cosx_data,
            rho_a,
            rho_b,
            hf_scale=spin_exch_fac * float(xc_cache_final.hf_alpha),
            include_grid_shift=True,
        )
        dxyzqm_cosx += g_c
        neg_w = neg_w + ws_c
        cosx_handled_full = True
    if (
        xc_cache_final.hf_beta > 0.0
        and exch_lr_fit is not None
        and getattr(exch_lr_fit, "cosx_data", None) is not None
    ):
        from .cosx import compute_cosx_forces

        g_c, ws_c = compute_cosx_forces(
            exch_lr_fit.cosx_data,
            rho_a,
            rho_b,
            hf_scale=spin_exch_fac * float(xc_cache_final.hf_beta),
            include_grid_shift=True,
        )
        dxyzqm_cosx += g_c
        neg_w = neg_w + ws_c
        cosx_handled_lr = True
    z_f64 = iz.astype(np.float64)

    # Fast fused pure-GPU path for persistent MD/AMBER trajectories & chunked CUDA FFI (`s, p, 6d`)
    use_fused_gpu = False
    use_large_cuda_forces = False
    if polarizable_mm is None and (ao_basis.num_functions * coulomb.md > 4_000):
        from .cuda_ffi import cuda_ffi_available

        has_cuda = cuda_ffi_available()
        if prefer_gpu_3c or (has_cuda and not exact_xc_grid_grad):
            from .gpu_integrals import can_use_gpu_integrals

            use_fused_gpu = can_use_gpu_integrals(ao_basis, aux_basis)
            if (
                not use_fused_gpu
                and has_cuda
                and not exact_xc_grid_grad
                and ao_basis.max_l <= 2
                and aux_basis.max_l <= 2
            ):
                use_large_cuda_forces = True

    if use_fused_gpu or use_large_cuda_forces:
        if timer is not None:
            timer.start("Coulomb+Exchange-correlation")
            timer.start("Coulomb gradients")
        p_packed_j = jnp.asarray(pack_lower_density(rho_tot), dtype=jnp.float64)
        af_j = solve_g_metric(coulomb, compute_coulomb_rc(coulomb, p_packed_j))
        if use_fused_gpu:
            from .gpu_integrals import eval_nonxc_forces_fused_gpu

            dxyzqm, dxyzcl = eval_nonxc_forces_fused_gpu(
                ao_basis,
                aux_basis,
                iz,
                rqm,
                rho_tot,
                neg_w,
                af_j,
                rmm=rmm if has_mm else None,
                pc_mm=pc_mm if has_mm else None,
                rmax=rmax,
                normalize=normalize,
            )
        else:
            dxyzqm, dxyzcl = _eval_nonxc_forces_large_cuda(
                ao_basis,
                aux_basis,
                iz,
                rqm,
                rho_tot,
                neg_w,
                af_j,
                rmm=rmm if has_mm else None,
                pc_mm=pc_mm if has_mm else None,
                rmax=rmax,
                normalize=normalize,
            )
    else:
        # 1. QM Nuclear-Nuclear & QM-MM Nuclear Repulsion Gradients
        if natom > 1:
            diff = rqm[:, None, :] - rqm[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1)
            np.fill_diagonal(dist2, 1.0)
            inv_r3 = 1.0 / (dist2 * np.sqrt(dist2))
            np.fill_diagonal(inv_r3, 0.0)
            zz = z_f64[:, None] * z_f64[None, :]
            dxyzqm += -np.sum((zz * inv_r3)[:, :, None] * diff, axis=1)

        if has_mm:
            assert rmm is not None and pc_mm is not None
            for m0 in range(0, nsol, 4096):
                m1 = min(m0 + 4096, nsol)
                diff_qm_mm = rqm[:, None, :] - rmm[None, m0:m1, :]
                d2_qm_mm = np.sum(diff_qm_mm * diff_qm_mm, axis=-1)
                inv_r3_mm = 1.0 / (d2_qm_mm * np.sqrt(d2_qm_mm))
                zq = z_f64[:, None] * pc_mm[None, m0:m1]
                f_pair = (zq * inv_r3_mm)[:, :, None] * diff_qm_mm
                dxyzqm += -np.sum(f_pair, axis=1)
                dxyzcl[m0:m1] += np.sum(f_pair, axis=0)

        # 2. 1e Overlap Pulay (`intSG`), Kinetic + QM Nuclear Attraction (`int1G`), & QM/MM (`intsolG`)
        ao_grps = _shell_prims_by_l(ao_basis, rqm)
        nuc_pos_parts: list[np.ndarray] = []
        nuc_exp_parts: list[np.ndarray] = []
        nuc_q35_parts: list[np.ndarray] = []
        nuc_qx56_parts: list[np.ndarray] = []
        nuc_qy56_parts: list[np.ndarray] = []
        nuc_qz56_parts: list[np.ndarray] = []
        nuc_ata_parts: list[np.ndarray] = []
        nuc_atb_parts: list[np.ndarray] = []
        nuc_mud2_parts: list[np.ndarray] = []
        nuc_lab_parts: list[np.ndarray] = []

        def _eval_pc_grad_hi_np(
            l_ab: int,
            p_pos_h: np.ndarray,
            p_exp_h: np.ndarray,
            q_e0_d: dict[tuple[int, int, int], np.ndarray],
            q_dx_d: dict[tuple[int, int, int], np.ndarray],
            q_dy_d: dict[tuple[int, int, int], np.ndarray],
            q_dz_d: dict[tuple[int, int, int], np.ndarray],
            r_chg: np.ndarray,
            q_chg: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            gra_h = np.zeros((len(p_exp_h), 3), dtype=np.float64)
            grc_per_b_h = np.zeros((len(p_exp_h), 3), dtype=np.float64)
            grc_h = np.zeros((len(q_chg), 3), dtype=np.float64)
            for c0 in range(0, len(q_chg), 128):
                c1 = min(c0 + 128, len(q_chg))
                rx = p_pos_h[:, None, 0] - r_chg[None, c0:c1, 0]
                ry = p_pos_h[:, None, 1] - r_chg[None, c0:c1, 1]
                rz = p_pos_h[:, None, 2] - r_chg[None, c0:c1, 2]
                r_tab = hermite_r_3d_np(l_ab + 1, p_exp_h[:, None], rx, ry, rz)
                qc = -q_chg[c0:c1]
                for tuv, qx in q_dx_d.items():
                    gra_h[:, 0] += qx * (r_tab[tuv] @ qc)
                for tuv, qy in q_dy_d.items():
                    gra_h[:, 1] += qy * (r_tab[tuv] @ qc)
                for tuv, qz in q_dz_d.items():
                    gra_h[:, 2] += qz * (r_tab[tuv] @ qc)
                for (t, u, v), q0 in q_e0_d.items():
                    rx_s = r_tab[(t + 1, u, v)]
                    ry_s = r_tab[(t, u + 1, v)]
                    rz_s = r_tab[(t, u, v + 1)]
                    grc_per_b_h[:, 0] -= q0 * (rx_s @ qc)
                    grc_per_b_h[:, 1] -= q0 * (ry_s @ qc)
                    grc_per_b_h[:, 2] -= q0 * (rz_s @ qc)
                    grc_h[c0:c1, 0] -= qc * (q0 @ rx_s)
                    grc_h[c0:c1, 1] -= qc * (q0 @ ry_s)
                    grc_h[c0:c1, 2] -= qc * (q0 @ rz_s)
            grb_h = -(gra_h + grc_per_b_h)
            return gra_h, grb_h, grc_h

        for l_a in range(ao_basis.max_l + 1):
            for l_b in range(l_a + 1):
                ga, gb = ao_grps[l_a], ao_grps[l_b]
                if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                    continue
                same_l = l_a == l_b
                pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l)
                if len(pa_idx) == 0:
                    continue

                ra_all = ga["prim_pos"][pa_idx]
                rb_all = gb["prim_pos"][pb_idx]
                al_all = ga["prim_exp"][pa_idx]
                be_all = gb["prim_exp"][pb_idx]
                p_all = al_all + be_all
                inv_p_all = 1.0 / p_all
                mu_d2_all = (al_all * be_all * inv_p_all) * np.sum((ra_all - rb_all) ** 2, axis=-1)
                keep_45 = np.where(mu_d2_all < 45.0)[0]
                num_p = len(keep_45)
                if num_p == 0:
                    continue

                deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                fa_starts = ga["shell_func_start"][sh_a]
                fb_starts = gb["shell_func_start"][sh_b]
                p_sp_all = _extract_shell_pair_weights(rho_tot, sh_a, sh_b, fa_starts, fb_starts, deg_a, deg_b, same_l)
                w_sp_all = _extract_shell_pair_weights(neg_w, sh_a, sh_b, fa_starts, fb_starts, deg_a, deg_b, same_l)

                sp_k = sp_id[keep_45]
                pa_k = pa_idx[keep_45]
                pb_k = pb_idx[keep_45]
                ra = ra_all[keep_45]
                rb = rb_all[keep_45]
                al = al_all[keep_45]
                be = be_all[keep_45]
                ca = ga["prim_coef"][pa_k]
                cb = gb["prim_coef"][pb_k]
                at_a = ga["shell_atom"][sh_a][sp_k]
                at_b = gb["shell_atom"][sh_b][sp_k]
                p_prim = p_sp_all[sp_k]
                w_prim = w_sp_all[sp_k]

                p = p_all[keep_45]
                inv_p = inv_p_all[keep_45]
                inv_2p = 0.5 * inv_p
                mu_d2 = mu_d2_all[keep_45]
                kab = np.exp(-mu_d2)
                p_pos = (al[:, None] * ra + be[:, None] * rb) * inv_p[:, None]

                ex = hermite_e_1d_np(l_a + 1, l_b + 2, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
                ey = hermite_e_1d_np(l_a + 1, l_b + 2, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
                ez = hermite_e_1d_np(l_a + 1, l_b + 2, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)

                zeros = np.zeros_like(p)
                pref_st = ca * cb * kab * (PI32 / (p * np.sqrt(p)))
                pref_v = ca * cb * kab * (2.0 * PI * inv_p)
                scales_a = np.asarray(_comp_axial_scales(l_a, normalize), dtype=np.float64)
                scales_b = np.asarray(_comp_axial_scales(l_b, normalize), dtype=np.float64)

                # 2a. Overlap Pulay + Kinetic Gradient (`dB = -dA`)
                if timer is not None:
                    timer.start("Overlap gradients")
                gra_st = np.zeros((num_p, 3), dtype=np.float64)
                is_hi_1e = (l_a + l_b) > 4
                q_mult35 = np.zeros((num_p, 35), dtype=np.float64) if not is_hi_1e else None
                q_dax56 = np.zeros((num_p, 56), dtype=np.float64) if not is_hi_1e else None
                q_day56 = np.zeros((num_p, 56), dtype=np.float64) if not is_hi_1e else None
                q_daz56 = np.zeros((num_p, 56), dtype=np.float64) if not is_hi_1e else None
                q_e0_hi: dict[tuple[int, int, int], np.ndarray] = {}
                q_dx_hi: dict[tuple[int, int, int], np.ndarray] = {}
                q_dy_hi: dict[tuple[int, int, int], np.ndarray] = {}
                q_dz_hi: dict[tuple[int, int, int], np.ndarray] = {}

                for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                    sa = scales_a[idx_a]
                    for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                        sab = sa * scales_b[idx_b]
                        w_s = w_prim[:, idx_a, idx_b] * pref_st * sab
                        w_t = p_prim[:, idx_a, idx_b] * pref_st * sab
                        w_v = p_prim[:, idx_a, idx_b] * pref_v * sab

                        sx = ex.get((ix, jx, 0), zeros)
                        sy = ey.get((iy, jy, 0), zeros)
                        sz = ez.get((iz_p, jz, 0), zeros)
                        dsx = _da_1d_np(ex, al, ix, jx, 0, zeros)
                        dsy = _da_1d_np(ey, al, iy, jy, 0, zeros)
                        dsz = _da_1d_np(ez, al, iz_p, jz, 0, zeros)

                        sx_p2 = ex.get((ix, jx + 2, 0), zeros)
                        sy_p2 = ey.get((iy, jy + 2, 0), zeros)
                        sz_p2 = ez.get((iz_p, jz + 2, 0), zeros)
                        sx_m2 = ex.get((ix, jx - 2, 0), zeros) if jx >= 2 else zeros
                        sy_m2 = ey.get((iy, jy - 2, 0), zeros) if jy >= 2 else zeros
                        sz_m2 = ez.get((iz_p, jz - 2, 0), zeros) if jz >= 2 else zeros

                        dsx_p2 = _da_1d_np(ex, al, ix, jx + 2, 0, zeros)
                        dsy_p2 = _da_1d_np(ey, al, iy, jy + 2, 0, zeros)
                        dsz_p2 = _da_1d_np(ez, al, iz_p, jz + 2, 0, zeros)
                        dsx_m2 = _da_1d_np(ex, al, ix, jx - 2, 0, zeros) if jx >= 2 else zeros
                        dsy_m2 = _da_1d_np(ey, al, iy, jy - 2, 0, zeros) if jy >= 2 else zeros
                        dsz_m2 = _da_1d_np(ez, al, iz_p, jz - 2, 0, zeros) if jz >= 2 else zeros

                        tx = be * float(2 * jx + 1) * sx - 2.0 * (be * be) * sx_p2 - 0.5 * float(jx * (jx - 1)) * sx_m2
                        ty = be * float(2 * jy + 1) * sy - 2.0 * (be * be) * sy_p2 - 0.5 * float(jy * (jy - 1)) * sy_m2
                        tz = be * float(2 * jz + 1) * sz - 2.0 * (be * be) * sz_p2 - 0.5 * float(jz * (jz - 1)) * sz_m2

                        dtx = be * float(2 * jx + 1) * dsx - 2.0 * (be * be) * dsx_p2 - 0.5 * float(jx * (jx - 1)) * dsx_m2
                        dty = be * float(2 * jy + 1) * dsy - 2.0 * (be * be) * dsy_p2 - 0.5 * float(jy * (jy - 1)) * dsy_m2
                        dtz = be * float(2 * jz + 1) * dsz - 2.0 * (be * be) * dsz_p2 - 0.5 * float(jz * (jz - 1)) * dsz_m2

                        gra_st[:, 0] += w_s * (dsx * sy * sz) + w_t * (dtx * sy * sz + dsx * ty * sz + dsx * sy * tz)
                        gra_st[:, 1] += w_s * (sx * dsy * sz) + w_t * (tx * dsy * sz + sx * dty * sz + sx * dsy * tz)
                        gra_st[:, 2] += w_s * (sx * sy * dsz) + w_t * (tx * sy * dsz + sx * ty * dsz + sx * sy * dtz)

                        # Accumulate Hermite moments for V_nuc & V_mm!
                        if not is_hi_1e:
                            assert q_mult35 is not None and q_dax56 is not None and q_day56 is not None and q_daz56 is not None
                            for t in range(ix + jx + 2):
                                ex0 = ex.get((ix, jx, t), zeros)
                                dax = _da_1d_np(ex, al, ix, jx, t, zeros)
                                for u in range(iy + jy + 2):
                                    if t + u > 5:
                                        break
                                    ey0 = ey.get((iy, jy, u), zeros)
                                    day = _da_1d_np(ey, al, iy, jy, u, zeros)
                                    for v in range(iz_p + jz + 2):
                                        if t + u + v > 5:
                                            break
                                        ez0 = ez.get((iz_p, jz, v), zeros)
                                        daz = _da_1d_np(ez, al, iz_p, jz, v, zeros)
                                        idx5 = TUV_INDEX_L5[(t, u, v)]
                                        if t <= ix + jx and u <= iy + jy and v <= iz_p + jz:
                                            q_mult35[:, TUV_INDEX_L4[(t, u, v)]] += w_v * ex0 * ey0 * ez0
                                        if u <= iy + jy and v <= iz_p + jz:
                                            q_dax56[:, idx5] += w_v * dax * ey0 * ez0
                                        if t <= ix + jx and v <= iz_p + jz:
                                            q_day56[:, idx5] += w_v * ex0 * day * ez0
                                        if t <= ix + jx and u <= iy + jy:
                                            q_daz56[:, idx5] += w_v * ex0 * ey0 * daz
                        else:
                            for t in range(ix + jx + 2):
                                ex0 = ex.get((ix, jx, t), zeros)
                                dax = _da_1d_np(ex, al, ix, jx, t, zeros)
                                for u in range(iy + jy + 2):
                                    ey0 = ey.get((iy, jy, u), zeros)
                                    day = _da_1d_np(ey, al, iy, jy, u, zeros)
                                    for v in range(iz_p + jz + 2):
                                        ez0 = ez.get((iz_p, jz, v), zeros)
                                        daz = _da_1d_np(ez, al, iz_p, jz, v, zeros)
                                        key = (t, u, v)
                                        if t <= ix + jx and u <= iy + jy and v <= iz_p + jz:
                                            val = w_v * ex0 * ey0 * ez0
                                            q_e0_hi[key] = val if key not in q_e0_hi else (q_e0_hi[key] + val)
                                        if u <= iy + jy and v <= iz_p + jz:
                                            val = w_v * dax * ey0 * ez0
                                            q_dx_hi[key] = val if key not in q_dx_hi else (q_dx_hi[key] + val)
                                        if t <= ix + jx and v <= iz_p + jz:
                                            val = w_v * ex0 * day * ez0
                                            q_dy_hi[key] = val if key not in q_dy_hi else (q_dy_hi[key] + val)
                                        if t <= ix + jx and u <= iy + jy:
                                            val = w_v * ex0 * ey0 * daz
                                            q_dz_hi[key] = val if key not in q_dz_hi else (q_dz_hi[key] + val)

                np.add.at(dxyzqm, at_a, gra_st)
                np.add.at(dxyzqm, at_b, -gra_st)
                if timer is not None:
                    timer.pause("Overlap gradients")

                if not is_hi_1e:
                    assert q_mult35 is not None and q_dax56 is not None and q_day56 is not None and q_daz56 is not None
                    nuc_pos_parts.append(p_pos)
                    nuc_exp_parts.append(p)
                    nuc_q35_parts.append(q_mult35)
                    nuc_qx56_parts.append(q_dax56)
                    nuc_qy56_parts.append(q_day56)
                    nuc_qz56_parts.append(q_daz56)
                    nuc_ata_parts.append(at_a)
                    nuc_atb_parts.append(at_b)
                    nuc_mud2_parts.append(mu_d2)
                    nuc_lab_parts.append(np.full(len(p), l_a + l_b, dtype=np.int32))
                else:
                    gra_n, grb_n, grc_n = _eval_pc_grad_hi_np(
                        l_a + l_b, p_pos, p, q_e0_hi, q_dx_hi, q_dy_hi, q_dz_hi, rqm, z_f64
                    )
                    np.add.at(dxyzqm, at_a, gra_n)
                    np.add.at(dxyzqm, at_b, grb_n)
                    dxyzqm += grc_n
                    if has_mm:
                        assert rmm is not None and pc_mm is not None
                        keep_mm = np.where(mu_d2 < rmax)[0]
                        if len(keep_mm) > 0:
                            gra_m, grb_m, grc_m = _eval_pc_grad_hi_np(
                                l_a + l_b,
                                p_pos[keep_mm],
                                p[keep_mm],
                                {k: v[keep_mm] for k, v in q_e0_hi.items()},
                                {k: v[keep_mm] for k, v in q_dx_hi.items()},
                                {k: v[keep_mm] for k, v in q_dy_hi.items()},
                                {k: v[keep_mm] for k, v in q_dz_hi.items()},
                                rmm,
                                pc_mm,
                            )
                            np.add.at(dxyzqm, at_a[keep_mm], gra_m)
                            np.add.at(dxyzqm, at_b[keep_mm], grb_m)
                            dxyzcl += grc_m

        if nuc_exp_parts:
            all_p_pos = np.concatenate(nuc_pos_parts, axis=0)
            all_p_exp = np.concatenate(nuc_exp_parts, axis=0)
            all_q35 = np.concatenate(nuc_q35_parts, axis=0)
            all_qx56 = np.concatenate(nuc_qx56_parts, axis=0)
            all_qy56 = np.concatenate(nuc_qy56_parts, axis=0)
            all_qz56 = np.concatenate(nuc_qz56_parts, axis=0)
            all_ata_1e = np.concatenate(nuc_ata_parts, axis=0)
            all_atb_1e = np.concatenate(nuc_atb_parts, axis=0)
            all_mud2 = np.concatenate(nuc_mud2_parts, axis=0)
            all_lab_1e = np.concatenate(nuc_lab_parts, axis=0)

            # 2b. Batched QM Nuclear Attraction Gradients across all (l_a, l_b)
            if timer is not None:
                timer.start("Nuclear attraction gradients")
            r56_nuc, grc_nuc = _eval_point_charge_moments_and_grad_c(
                all_p_pos, all_p_exp, all_q35, rqm, z_f64, l_ab_np=all_lab_1e
            )
            gra_vn = np.stack(
                [
                    np.sum(all_qx56 * r56_nuc, axis=-1),
                    np.sum(all_qy56 * r56_nuc, axis=-1),
                    np.sum(all_qz56 * r56_nuc, axis=-1),
                ],
                axis=-1,
            )
            neg_grc_per_pair = np.stack(
                [
                    np.sum(all_q35 * r56_nuc[:, SHIFT_X_L4_TO_L5], axis=-1),
                    np.sum(all_q35 * r56_nuc[:, SHIFT_Y_L4_TO_L5], axis=-1),
                    np.sum(all_q35 * r56_nuc[:, SHIFT_Z_L4_TO_L5], axis=-1),
                ],
                axis=-1,
            )
            grb_vn = -gra_vn + neg_grc_per_pair
            np.add.at(dxyzqm, all_ata_1e, gra_vn)
            np.add.at(dxyzqm, all_atb_1e, grb_vn)
            dxyzqm += grc_nuc
            if timer is not None:
                timer.pause("Nuclear attraction gradients")

            # 2c. Batched QM/MM Point-Charge Attraction Gradients across all (l_a, l_b)
            if has_mm:
                assert rmm is not None and pc_mm is not None
                if timer is not None:
                    timer.start("QM/MM gradients")
                keep = np.where(all_mud2 < rmax)[0]
                if len(keep) > 0:
                    r56_mm, grc_mm = _eval_point_charge_moments_and_grad_c(
                        all_p_pos[keep], all_p_exp[keep], all_q35[keep], rmm, pc_mm, l_ab_np=all_lab_1e[keep]
                    )
                    gra_mm = np.stack(
                        [
                            np.sum(all_qx56[keep] * r56_mm, axis=-1),
                            np.sum(all_qy56[keep] * r56_mm, axis=-1),
                            np.sum(all_qz56[keep] * r56_mm, axis=-1),
                        ],
                        axis=-1,
                    )
                    neg_grc_mm_pair = np.stack(
                        [
                            np.sum(all_q35[keep] * r56_mm[:, SHIFT_X_L4_TO_L5], axis=-1),
                            np.sum(all_q35[keep] * r56_mm[:, SHIFT_Y_L4_TO_L5], axis=-1),
                            np.sum(all_q35[keep] * r56_mm[:, SHIFT_Z_L4_TO_L5], axis=-1),
                        ],
                        axis=-1,
                    )
                    grb_mm = -gra_mm + neg_grc_mm_pair
                    np.add.at(dxyzqm, all_ata_1e[keep], gra_mm)
                    np.add.at(dxyzqm, all_atb_1e[keep], grb_mm)
                    dxyzcl += grc_mm
                if timer is not None:
                    timer.pause("QM/MM gradients")

        # 3. Auxiliary RI-J Coulomb Forces (`int2G` + `int3G_cou`)
        if timer is not None:
            timer.start("Coulomb+Exchange-correlation")
            timer.start("Coulomb gradients")

        p_packed_j = jnp.asarray(pack_lower_density(rho_tot), dtype=jnp.float64)
        rc_vec = compute_coulomb_rc(coulomb, p_packed_j)
        af_np = np.asarray(solve_g_metric(coulomb, rc_vec), dtype=np.float64)

        # 3a. 2-Center Metric Gradient (`int2G`: fast C/NumPy analytical Hermite shift, `< 8 ms`!)
        m2c_sym = -0.5 * np.outer(af_np, af_np)
        aux_grps = _shell_prims_by_l(aux_basis, rqm)
        for l_a in range(aux_basis.max_l + 1):
            for l_b in range(l_a + 1):
                ga, gb = aux_grps[l_a], aux_grps[l_b]
                if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                    continue
                same_l = l_a == l_b
                pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l)
                if len(pa_idx) == 0:
                    continue
                deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                fa_starts = ga["shell_func_start"][sh_a]
                fb_starts = gb["shell_func_start"][sh_b]
                m2c_sp = _extract_shell_pair_weights(m2c_sym, sh_a, sh_b, fa_starts, fb_starts, deg_a, deg_b, same_l)
                m2c_prim = m2c_sp[sp_id]

                ra = ga["prim_pos"][pa_idx]
                rb = gb["prim_pos"][pb_idx]
                al = ga["prim_exp"][pa_idx]
                be = gb["prim_exp"][pb_idx]
                ca = ga["prim_coef"][pa_idx]
                cb = gb["prim_coef"][pb_idx]
                at_a = ga["shell_atom"][sh_a][sp_id]
                at_b = gb["shell_atom"][sh_b][sp_id]

                ea = hermite_e_single_center_1d_np(l_a, 0.5 / al)
                eb = hermite_e_single_center_1d_np(l_b, 0.5 / be)
                apb = al + be
                eta = (al * be) / apb
                rab = ra - rb
                r_tab = hermite_r_3d_np(l_a + l_b + 1, eta, rab[:, 0], rab[:, 1], rab[:, 2])
                pref = ca * cb * (PI5 / (al * be * np.sqrt(apb)))
                scales_a = np.asarray(_comp_axial_scales(l_a, normalize), dtype=np.float64)
                scales_b = np.asarray(_comp_axial_scales(l_b, normalize), dtype=np.float64)

                gra_2c = np.zeros((len(pa_idx), 3), dtype=np.float64)
                for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                    sa = scales_a[idx_a]
                    for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                        w_ab = m2c_prim[:, idx_a, idx_b] * pref * (sa * scales_b[idx_b])
                        for t in range(ix + 1):
                            eat = ea.get((ix, t))
                            if eat is None:
                                continue
                            for u in range(iy + 1):
                                eau = ea.get((iy, u))
                                if eau is None:
                                    continue
                                for v in range(iz_p + 1):
                                    eav = ea.get((iz_p, v))
                                    if eav is None:
                                        continue
                                    ea_tuv = eat * eau * eav
                                    for tp in range(jx + 1):
                                        ebtp = eb.get((jx, tp))
                                        if ebtp is None:
                                            continue
                                        for up in range(jy + 1):
                                            ebup = eb.get((jy, up))
                                            if ebup is None:
                                                continue
                                            for vp in range(jz + 1):
                                                ebvp = eb.get((jz, vp))
                                                if ebvp is None:
                                                    continue
                                                sign = -1.0 if ((tp + up + vp) & 1) else 1.0
                                                w_term = w_ab * sign * ea_tuv * ebtp * ebup * ebvp
                                                tt, uu, vv = t + tp, u + up, v + vp
                                                gra_2c[:, 0] += w_term * r_tab[(tt + 1, uu, vv)]
                                                gra_2c[:, 1] += w_term * r_tab[(tt, uu + 1, vv)]
                                                gra_2c[:, 2] += w_term * r_tab[(tt, uu, vv + 1)]

                np.add.at(dxyzqm, at_a, gra_2c)
                np.add.at(dxyzqm, at_b, -gra_2c)

        # 3b. 3-Center RI-J Gradient (`int3G_cou`: CPU fast-path for small systems, ONE unified GPU kernel for large!)
        diff_at = rqm[:, None, :] - rqm[None, :, :]
        d2_at = np.sum(diff_at * diff_at, axis=-1)
        atmin = ao_basis.atmin
        mu_at = (atmin[:, None] * atmin[None, :]) / (atmin[:, None] + atmin[None, :])
        neighbor_atoms = (mu_at * d2_at) < rmax

        use_cpu_3c_g = (
            ((ao_basis.num_functions * coulomb.md) <= (4_000 if prefer_gpu_3c else 25_000))
            or (ao_basis.max_l > 2)
            or (aux_basis.max_l > 2)
        )

        if use_cpu_3c_g:
            aux_c_np = {}
            for l_c in range(aux_basis.max_l + 1):
                gc = aux_grps[l_c]
                if gc["num_shells"] > 0:
                    deg_c = ANG_DEG[l_c]
                    c0 = int(gc["shell_func_start"][0])
                    af_sh = af_np[c0 : c0 + gc["num_shells"] * deg_c].reshape(gc["num_shells"], deg_c)
                    aux_c_np[l_c] = (
                        gc["shell_atom"][gc["prim_local_sh"]],
                        gc["prim_pos"],
                        gc["prim_exp"],
                        gc["prim_coef"],
                        af_sh[gc["prim_local_sh"]],
                    )

            for l_a in range(ao_basis.max_l + 1):
                for l_b in range(l_a + 1):
                    ga, gb = ao_grps[l_a], ao_grps[l_b]
                    if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                        continue
                    same_l = l_a == l_b
                    na, nb = ga["num_shells"], gb["num_shells"]
                    ia, ib = np.tril_indices(na) if same_l else tuple(x.ravel() for x in np.meshgrid(np.arange(na), np.arange(nb), indexing="ij"))
                    keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
                    allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
                    if len(allowed_sp) == 0:
                        continue
                    pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l, allowed_shell_pairs=allowed_sp)
                    ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
                    al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
                    ca_all, cb_all = ga["prim_coef"][pa_idx], gb["prim_coef"][pb_idx]
                    rab = ra_all - rb_all
                    rexp = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
                    sel = np.where(rexp < rmax)[0]
                    if len(sel) == 0:
                        continue
                    deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                    p_sp = _extract_shell_pair_weights(
                        rho_tot, sh_a, sh_b, ga["shell_func_start"][sh_a], gb["shell_func_start"][sh_b], deg_a, deg_b, same_l
                    )
                    at_a_s = ga["shell_atom"][sh_a][sp_id[sel]]
                    at_b_s = gb["shell_atom"][sh_b][sp_id[sel]]
                    p_s = p_sp[sp_id[sel]]

                    for l_c, (at_c, rc_c, gam_c, cc_c, af_c) in aux_c_np.items():
                        gra_3, grb_3, grc_3 = _grad_3c_analytic_np(
                            l_a, l_b, l_c, normalize,
                            ra_all[sel], rb_all[sel], al_all[sel], be_all[sel], ca_all[sel], cb_all[sel],
                            p_s, rc_c, gam_c, cc_c, af_c,
                        )
                        np.add.at(dxyzqm, at_a_s, gra_3)
                        np.add.at(dxyzqm, at_b_s, grb_3)
                        np.add.at(dxyzqm, at_c, grc_3)
        else:
            # Large system (`03_fosfatoQMMM`, `13_Heme`): pack ALL aux primitives into `(K_tot, 10)`
            # and ALL AO primitive pairs into `(N_tot, 35/56)` and run ONE SINGLE UNIFIED GPU KERNEL!
            tuv_c_idx = {
                (tp, up, tot - tp - up): idx
                for idx, (tot, tp, up) in enumerate(
                    (tot, tp, up) for tot in range(3) for tp in range(tot + 1) for up in range(tot - tp + 1)
                )
            }
            # Pack aux primitives separately for l_c == 0 (1 Hermite term!) vs l_c in (1, 2) (10 terms)
            aux_by_bucket: dict[int, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = {
                0: ([], [], [], [], []),
                2: ([], [], [], [], []),
            }
            for l_c in (0, 1, 2):
                gc = aux_grps[l_c]
                if gc["num_shells"] == 0:
                    continue
                deg_c = ANG_DEG[l_c]
                c0 = int(gc["shell_func_start"][0])
                af_sh = af_np[c0 : c0 + gc["num_shells"] * deg_c].reshape(gc["num_shells"], deg_c)
                af_p = af_sh[gc["prim_local_sh"]]
                gam_p = gc["prim_exp"]
                ec_p = hermite_e_single_center_1d_np(l_c, 0.5 / gam_p)
                scales_c = _comp_axial_scales(l_c, normalize)
                b_key = 0 if l_c == 0 else 2
                q_dim_c = 1 if b_key == 0 else 10
                q_ec = np.zeros((len(gam_p), q_dim_c), dtype=np.float64)
                for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[l_c]):
                    w_c = af_p[:, idx_c] * scales_c[idx_c]
                    for tp in range(kx + 1):
                        ectp = ec_p.get((kx, tp))
                        if ectp is None:
                            continue
                        for up in range(ky + 1):
                            ecup = ec_p.get((ky, up))
                            if ecup is None:
                                continue
                            for vp in range(kz + 1):
                                ecvp = ec_p.get((kz, vp))
                                if ecvp is None:
                                    continue
                                sign = -1.0 if ((tp + up + vp) & 1) else 1.0
                                q_ec[:, tuv_c_idx[(tp, up, vp)]] += sign * w_c * ectp * ecup * ecvp
                rl, gl, cl, al_c, ql = aux_by_bucket[b_key]
                rl.append(gc["prim_pos"])
                gl.append(gam_p)
                cl.append(gc["prim_coef"])
                al_c.append(gc["shell_atom"][gc["prim_local_sh"]])
                ql.append(q_ec)

            # Pad each aux bucket to multiple of 512 so GPU kernels compile ONCE per (l_ab_max, l_c_max)!
            k_blk = 512
            aux_chunks = []
            atc_ordered_parts: list[np.ndarray] = []
            for l_c_max in (0, 2):
                rl, gl, cl, al_c, ql = aux_by_bucket[l_c_max]
                if not rl:
                    continue
                rc_b = np.concatenate(rl, axis=0)
                gam_b = np.concatenate(gl, axis=0)
                cc_b = np.concatenate(cl, axis=0)
                atc_b = np.concatenate(al_c, axis=0)
                qec_b = np.concatenate(ql, axis=0)
                atc_ordered_parts.append(atc_b)
                q_dim_c = 1 if l_c_max == 0 else 10
                k_tot_b = len(gam_b)
                for k0 in range(0, k_tot_b, k_blk):
                    k1 = min(k0 + k_blk, k_tot_b)
                    cur_k = k1 - k0
                    rc_p = np.zeros((k_blk, 3), dtype=np.float64)
                    rc_p[:cur_k] = rc_b[k0:k1]
                    gm_p = np.ones(k_blk, dtype=np.float64)
                    gm_p[:cur_k] = gam_b[k0:k1]
                    cc_p = np.zeros(k_blk, dtype=np.float64)
                    cc_p[:cur_k] = cc_b[k0:k1]
                    qe_p = np.zeros((k_blk, q_dim_c), dtype=np.float64)
                    qe_p[:cur_k] = qec_b[k0:k1]
                    aux_chunks.append((l_c_max, cur_k, jnp.asarray(rc_p), jnp.asarray(gm_p), jnp.asarray(cc_p), jnp.asarray(qe_p)))
            atc_all_aux = np.concatenate(atc_ordered_parts, axis=0)

            p_pos_parts, p_exp_parts, prefb_parts = [], [], []
            qe0_parts, qdx_parts, qdy_parts, qdz_parts = [], [], [], []
            ata_parts, atb_parts, lab_parts = [], [], []

            for l_a in (0, 1, 2):
                for l_b in range(l_a + 1):
                    ga, gb = ao_grps[l_a], ao_grps[l_b]
                    if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                        continue
                    same_l = l_a == l_b
                    na, nb = ga["num_shells"], gb["num_shells"]
                    ia, ib = np.tril_indices(na) if same_l else tuple(x.ravel() for x in np.meshgrid(np.arange(na), np.arange(nb), indexing="ij"))
                    keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
                    allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
                    if len(allowed_sp) == 0:
                        continue
                    pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l, allowed_shell_pairs=allowed_sp)
                    ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
                    al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
                    ca_all, cb_all = ga["prim_coef"][pa_idx], gb["prim_coef"][pb_idx]
                    rab = ra_all - rb_all
                    rexp = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
                    sel = np.where(rexp < rmax)[0]
                    if len(sel) == 0:
                        continue

                    deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                    p_sp = _extract_shell_pair_weights(
                        rho_tot, sh_a, sh_b, ga["shell_func_start"][sh_a], gb["shell_func_start"][sh_b], deg_a, deg_b, same_l
                    )
                    ra, rb = ra_all[sel], rb_all[sel]
                    al, be = al_all[sel], be_all[sel]
                    ca, cb = ca_all[sel], cb_all[sel]
                    p_s = p_sp[sp_id[sel]]

                    p = al + be
                    inv_p = 1.0 / p
                    inv_2p = 0.5 * inv_p
                    kab = np.exp(-(al * be * inv_p) * np.sum((ra - rb) ** 2, axis=-1))
                    p_pos = (al[:, None] * ra + be[:, None] * rb) * inv_p[:, None]

                    ex = hermite_e_1d_np(l_a + 1, l_b, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
                    ey = hermite_e_1d_np(l_a + 1, l_b, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
                    ez = hermite_e_1d_np(l_a + 1, l_b, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)
                    zeros = np.zeros_like(p)
                    scales_a = _comp_axial_scales(l_a, normalize)
                    scales_b = _comp_axial_scales(l_b, normalize)

                    qe0 = np.zeros((len(sel), 35), dtype=np.float64)
                    qdx = np.zeros((len(sel), 56), dtype=np.float64)
                    qdy = np.zeros((len(sel), 56), dtype=np.float64)
                    qdz = np.zeros((len(sel), 56), dtype=np.float64)
                    for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                        sa = scales_a[idx_a]
                        for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                            w_ab = p_s[:, idx_a, idx_b] * (sa * scales_b[idx_b])
                            for t in range(ix + jx + 2):
                                ex0 = ex.get((ix, jx, t), zeros)
                                dax = _da_1d_np(ex, al, ix, jx, t, zeros)
                                for u in range(iy + jy + 2):
                                    if t + u > 5:
                                        break
                                    ey0 = ey.get((iy, jy, u), zeros)
                                    day = _da_1d_np(ey, al, iy, jy, u, zeros)
                                    for v in range(iz_p + jz + 2):
                                        if t + u + v > 5:
                                            break
                                        ez0 = ez.get((iz_p, jz, v), zeros)
                                        daz = _da_1d_np(ez, al, iz_p, jz, v, zeros)
                                        idx5 = TUV_INDEX_L5[(t, u, v)]
                                        if t <= ix + jx and u <= iy + jy and v <= iz_p + jz:
                                            qe0[:, TUV_INDEX_L4[(t, u, v)]] += w_ab * ex0 * ey0 * ez0
                                        if u <= iy + jy and v <= iz_p + jz:
                                            qdx[:, idx5] += w_ab * dax * ey0 * ez0
                                        if t <= ix + jx and v <= iz_p + jz:
                                            qdy[:, idx5] += w_ab * ex0 * day * ez0
                                        if t <= ix + jx and u <= iy + jy:
                                            qdz[:, idx5] += w_ab * ex0 * ey0 * daz

                    p_pos_parts.append(p_pos)
                    p_exp_parts.append(p)
                    prefb_parts.append(ca * cb * kab * PI5 * inv_p)
                    qe0_parts.append(qe0)
                    qdx_parts.append(qdx)
                    qdy_parts.append(qdy)
                    qdz_parts.append(qdz)
                    ata_parts.append(ga["shell_atom"][sh_a][sp_id[sel]])
                    atb_parts.append(gb["shell_atom"][sh_b][sp_id[sel]])
                    lab_parts.append(np.full(len(sel), l_a + l_b, dtype=np.int32))

            if p_exp_parts:
                all_pos = np.concatenate(p_pos_parts, axis=0)
                all_exp = np.concatenate(p_exp_parts, axis=0)
                all_prb = np.concatenate(prefb_parts, axis=0)
                all_qe0 = np.concatenate(qe0_parts, axis=0)
                all_qdx = np.concatenate(qdx_parts, axis=0)
                all_qdy = np.concatenate(qdy_parts, axis=0)
                all_qdz = np.concatenate(qdz_parts, axis=0)
                all_ata = np.concatenate(ata_parts, axis=0)
                all_atb = np.concatenate(atb_parts, axis=0)
                all_lab = np.concatenate(lab_parts, axis=0)

                aux_chunks_f32 = [
                    (
                        l_c_max, ck,
                        rc_j.astype(jnp.float32),
                        gm_j.astype(jnp.float32),
                        cc_j.astype(jnp.float32),
                        qec_j.astype(jnp.float32),
                    )
                    for (l_c_max, ck, rc_j, gm_j, cc_j, qec_j) in aux_chunks
                ]

                dev_grc_accs = [jnp.zeros((k_blk, 3), dtype=jnp.float64) for _ in aux_chunks]

                def _eval_3c_grad_subset(mask_sub: np.ndarray, l_ab_max: int, use_f32: bool) -> None:
                    idx_sub = np.where(mask_sub)[0]
                    if len(idx_sub) == 0:
                        return
                    np_dt = np.float32 if use_f32 else np.float64
                    j_dt = jnp.float32 if use_f32 else jnp.float64
                    chunks_aux = aux_chunks_f32 if use_f32 else aux_chunks
                    q0_dim = 10 if l_ab_max == 2 else 35
                    qd_dim = 20 if l_ab_max == 2 else 56
                    sub_pos = all_pos[idx_sub]
                    sub_exp = all_exp[idx_sub]
                    sub_prb = all_prb[idx_sub]
                    sub_qe0 = all_qe0[idx_sub, :q0_dim]
                    sub_qdx = all_qdx[idx_sub, :qd_dim]
                    sub_qdy = all_qdy[idx_sub, :qd_dim]
                    sub_qdz = all_qdz[idx_sub, :qd_dim]
                    sub_ata = all_ata[idx_sub]
                    sub_atb = all_atb[idx_sub]

                    b_blk = 1024
                    n_tot_b = len(idx_sub)
                    dev_ga_chunks: list[jax.Array] = []
                    dev_gb_chunks: list[jax.Array] = []
                    for s0 in range(0, n_tot_b, b_blk):
                        s1 = min(s0 + b_blk, n_tot_b)
                        cur_b = s1 - s0
                        pos_p = np.zeros((b_blk, 3), dtype=np_dt)
                        pos_p[:cur_b] = sub_pos[s0:s1]
                        exp_p = np.ones(b_blk, dtype=np_dt)
                        exp_p[:cur_b] = sub_exp[s0:s1]
                        prb_p = np.zeros(b_blk, dtype=np_dt)
                        prb_p[:cur_b] = sub_prb[s0:s1]
                        qe0_p = np.zeros((b_blk, q0_dim), dtype=np_dt)
                        qe0_p[:cur_b] = sub_qe0[s0:s1]
                        qdx_p = np.zeros((b_blk, qd_dim), dtype=np_dt)
                        qdx_p[:cur_b] = sub_qdx[s0:s1]
                        qdy_p = np.zeros((b_blk, qd_dim), dtype=np_dt)
                        qdy_p[:cur_b] = sub_qdy[s0:s1]
                        qdz_p = np.zeros((b_blk, qd_dim), dtype=np_dt)
                        qdz_p[:cur_b] = sub_qdz[s0:s1]

                        pos_j = jnp.asarray(pos_p, dtype=j_dt)
                        exp_j = jnp.asarray(exp_p, dtype=j_dt)
                        prb_j = jnp.asarray(prb_p, dtype=j_dt)
                        qe0_j = jnp.asarray(qe0_p, dtype=j_dt)
                        qdx_j = jnp.asarray(qdx_p, dtype=j_dt)
                        qdy_j = jnp.asarray(qdy_p, dtype=j_dt)
                        qdz_j = jnp.asarray(qdz_p, dtype=j_dt)

                        ga_acc = jnp.zeros((b_blk, 3), dtype=jnp.float64)
                        gb_acc = jnp.zeros((b_blk, 3), dtype=jnp.float64)
                        for ci, (l_c_max, _, rc_j, gm_j, cc_j, qec_j) in enumerate(chunks_aux):
                            ga_j, gb_j, gc_j = _grad_3c_unified_hermite_gpu(
                                l_ab_max, l_c_max, pos_j, exp_j, prb_j, qe0_j, qdx_j, qdy_j, qdz_j, rc_j, gm_j, cc_j, qec_j
                            )
                            ga_acc = ga_acc + ga_j
                            gb_acc = gb_acc + gb_j
                            dev_grc_accs[ci] = dev_grc_accs[ci] + gc_j
                        dev_ga_chunks.append(ga_acc)
                        dev_gb_chunks.append(gb_acc)

                    host_ga, host_gb = jax.device_get((dev_ga_chunks, dev_gb_chunks))
                    ga_np = np.concatenate(
                        [np.asarray(g, dtype=np.float64)[: min(b_blk, n_tot_b - i * b_blk)] for i, g in enumerate(host_ga)],
                        axis=0,
                    )
                    gb_np = np.concatenate(
                        [np.asarray(g, dtype=np.float64)[: min(b_blk, n_tot_b - i * b_blk)] for i, g in enumerate(host_gb)],
                        axis=0,
                    )
                    np.add.at(dxyzqm, sub_ata, ga_np)
                    np.add.at(dxyzqm, sub_atb, gb_np)

                # Bucketed by l_ab <= 2 (500 GEMVs, l_max=5) vs > 2 (1610 GEMVs, l_max=7) + l_c=0/2, exact FP32 + FP64 acc!
                is_low = all_lab <= 2
                _eval_3c_grad_subset(is_low, l_ab_max=2, use_f32=True)
                _eval_3c_grad_subset(~is_low, l_ab_max=4, use_f32=True)

                host_grc = jax.device_get(dev_grc_accs)
                all_grc_np = np.concatenate(
                    [np.asarray(host_grc[ci], dtype=np.float64)[: aux_chunks[ci][1]] for ci in range(len(aux_chunks))],
                    axis=0,
                )
                np.add.at(dxyzqm, atc_all_aux, all_grc_np)

    if timer is not None:
        timer.pause("Coulomb gradients")
        timer.start("Exchange-correlation gradients")

    # 4. XC Grid Gradient (Exact JGP + Grid-Origin Shift + Becke dw/dR when requested, else legacy White-Bird)
    if exact_xc_grid_grad and dft_groups_final is not None:
        dxyzqm += compute_exact_xc_grid_forces(
            dft_groups_final,
            ao_basis,
            rqm,
            rho_a,
            rho_b,
            normalize=normalize,
            omega_rs=xc_cache_final.omega_rs,
            hf_alpha=xc_cache_final.hf_alpha,
            hf_beta=xc_cache_final.hf_beta,
        )
    else:
        rho_a_j = jnp.asarray(rho_a, dtype=jnp.float64)
        rho_b_j = jnp.asarray(rho_b, dtype=jnp.float64) if rho_b is not None else None
        dxyzqm += evaluate_xc_forces(
            xc_cache_final,
            ao_basis.func_atom,
            natom,
            rho_a_j,
            rho_b_j,
            mo_occ_a=mo_occ_a,
            mo_occ_b=mo_occ_b,
        )

    # 4b. Optional Exact Hybrid / Range-Separated Exchange Gradient (`COSX` or `RI-K`)
    if cosx_handled_full or cosx_handled_lr:
        dxyzqm += dxyzqm_cosx
    rem_alpha = 0.0 if cosx_handled_full else float(xc_cache_final.hf_alpha)
    rem_beta = 0.0 if cosx_handled_lr else float(xc_cache_final.hf_beta)
    if rem_alpha > 0.0 or rem_beta > 0.0:
        dxyzqm += compute_ri_k_forces(
            ao_basis,
            aux_basis,
            coulomb,
            rqm,
            rho_a,
            rho_b,
            omega_rs=xc_cache_final.omega_rs,
            hf_alpha=rem_alpha,
            hf_beta=rem_beta,
            rmax=rmax,
            normalize=normalize,
            exch_full_fit=exch_full_fit,
        )

    if timer is not None:
        timer.pause("Exchange-correlation gradients")
        timer.pause("Coulomb+Exchange-correlation")

    # 5. Optional Effective Core Potential Gradients (`ECP_grad`)
    if ecp_data is not None:
        from .ecp import compute_ecp_forces

        if timer is not None:
            timer.start("ECP_grad")
        dxyzqm += compute_ecp_forces(
            ecp_data,
            ao_basis,
            rqm,
            pack_lower_density(rho_tot),
            cutecp=cutecp,
            cut2_0=cut2_0,
            cut3_0=cut3_0,
            full_range=ecp_full_range,
            normalize=normalize,
        )
        if timer is not None:
            timer.pause("ECP_grad")

    # 6. Optional Grimme DFT-D3 Dispersion Gradients (`DFTD3 Gradients`)
    if dftd3:
        from .dftd3 import compute_dftd3

        if timer is not None:
            timer.start("DFTD3 Gradients")
        _, grad_d3 = compute_dftd3(iz_orig if iz_orig is not None else iz, rqm, need_grad=True)
        if grad_d3 is not None:
            dxyzqm += grad_d3
        if timer is not None:
            timer.pause("DFTD3 Gradients")

    # 7. Optional SWIG C-PCM / COSMO Solvation Gradients
    if pcm_cavity is not None:
        from .solvation import compute_pcm_forces

        if timer is not None:
            timer.start("PCM Gradients")
        dxyzqm += compute_pcm_forces(pcm_cavity, ao_basis, rho_tot, q_pcm=pcm_charges)
        if timer is not None:
            timer.pause("PCM Gradients")

    # 8. Optional Thole Polarizable Embedding (`PE-QM/MM`) Gradients
    if polarizable_mm is not None:
        from .polarizable_mm import compute_polarizable_mm_forces

        if timer is not None:
            timer.start("PE-MM Gradients")
        g_pe_qm, g_pe_mm = compute_polarizable_mm_forces(
            polarizable_mm, ao_basis, rho_tot, mu_ind=mm_dipoles, need_mm_grad=need_pe_mm_grad
        )
        dxyzqm += g_pe_qm
        if len(g_pe_mm) > 0:
            if len(dxyzcl) == len(g_pe_mm):
                dxyzcl += g_pe_mm
            elif len(dxyzcl) == 0:
                dxyzcl = g_pe_mm.copy()
            elif len(g_pe_mm) < len(dxyzcl):
                dxyzcl[: len(g_pe_mm)] += g_pe_mm
        if timer is not None:
            timer.pause("PE-MM Gradients")

    if timer is not None:
        timer.pause("Forces")
    return dxyzqm, dxyzcl


def write_forces_file(
    path: str | Path,
    dxyzqm: np.ndarray,
    dxyzcl: np.ndarray | None = None,
) -> None:
    lines = [" # Forces QM atoms (atomic units)"]
    for idx, row in enumerate(dxyzqm, start=1):
        lines.append(f"{idx:5d}  {row[0]:10.6f}  {row[1]:10.6f}  {row[2]:10.6f}")
    if dxyzcl is not None and len(dxyzcl) > 0:
        lines.append(" # Forces MM atoms (atomic units)")
        for idx, row in enumerate(dxyzcl, start=1):
            lines.append(f"{idx:5d}  {row[0]:10.6f}  {row[1]:10.6f}  {row[2]:10.6f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
