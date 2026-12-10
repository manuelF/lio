"""Analytical non-XC nuclear and MM gradients (1e Pulay/kinetic/V_nuc/V_mm and 2c/3c RI-J).

Implements:
  - CPU & hybrid-GPU McMurchie-Davidson 1e, nuclear, QM/MM, and RI-J gradients
    (``eval_nonxc_forces_cpu_hybrid``, ``grad_2c_metric_np``, ``grad_3c_analytic_np``).
  - Memory-bounded chunked CUDA FFI non-XC force driver with optional FMM far-field
    splitting (``eval_nonxc_forces_large_cuda``) for large biomolecular QM/MM systems.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.backends import cuda_ffi
from lio_jax.core.basis import BasisSetData
from lio_jax.core.constants import ANG_DEG, CARTESIAN_POWERS, PI, PI5, PI32
from lio_jax.core.symmetry import pack_lower_density
from lio_jax.core.timers import HierarchicalTimer
from lio_jax.forces.density import deriv_hermite_e_bra
from lio_jax.integrals import fmm_mm
from lio_jax.integrals.coulomb_ri import (
    CoulombFitData,
    compute_coulomb_rc,
    solve_g_metric,
)
from lio_jax.integrals.hermite import (
    SHIFT_X_L2_TO_L3,
    SHIFT_X_L4_TO_L5,
    SHIFT_Y_L2_TO_L3,
    SHIFT_Y_L4_TO_L5,
    SHIFT_Z_L2_TO_L3,
    SHIFT_Z_L4_TO_L5,
    TUV_INDEX_L4,
    TUV_INDEX_L5,
    TUV_LIST_L2,
    TUV_LIST_L3,
    TUV_LIST_L4,
    TUV_LIST_L5,
    hermite_e_1d_np,
    hermite_e_single_center_1d_np,
    hermite_r_3d,
    hermite_r_3d_np,
)
from lio_jax.integrals.point_charges import eval_point_charge_moments_and_grad_c
from lio_jax.integrals.shell_pairs import (
    ShellGroup,
    comp_axial_scales,
    expand_shell_pair_primitives,
    extract_shell_pair_weights,
    shell_prims_by_l,
)

__all__ = [
    "eval_nonxc_forces_cpu_hybrid",
    "eval_nonxc_forces_large_cuda",
    "grad_2c_metric_np",
    "grad_3c_analytic_np",
    "grad_3c_unified_hermite_gpu",
]


def grad_3c_analytic_np(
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
    scales_a = comp_axial_scales(l_a, normalize)
    scales_b = comp_axial_scales(l_b, normalize)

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
    scales_c = comp_axial_scales(l_c, normalize)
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
def grad_3c_unified_hermite_gpu(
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


def grad_2c_metric_np(
    aux_grps: dict[int, ShellGroup],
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
            pa_idx, pb_idx, sp_id, sh_a, sh_b = expand_shell_pair_primitives(ga, gb, same_l)
            if len(pa_idx) == 0:
                continue
            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            fa_starts = ga["shell_func_start"][sh_a]
            fb_starts = gb["shell_func_start"][sh_b]
            m2c_sp = extract_shell_pair_weights(m2c_sym, sh_a, sh_b, fa_starts, fb_starts, deg_a, deg_b, same_l)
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
            scales_a = np.asarray(comp_axial_scales(l_a, normalize), dtype=np.float64)
            scales_b = np.asarray(comp_axial_scales(l_b, normalize), dtype=np.float64)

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


def eval_nonxc_forces_large_cuda(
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
    m_funcs = ao_basis.num_functions
    r_cut = max(45.0, float(rmax))

    diff_at = rqm[:, None, :] - rqm[None, :, :]
    d2_at = np.sum(diff_at * diff_at, axis=-1)
    atmin = ao_basis.atmin
    mu_at = (atmin[:, None] * atmin[None, :]) / (atmin[:, None] + atmin[None, :])
    neighbor_atoms = (mu_at * d2_at) < r_cut

    ao_grps = shell_prims_by_l(ao_basis, rqm)
    aux_grps = shell_prims_by_l(aux_basis, rqm)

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
            pa_idx, pb_idx, sp_id, sh_a, sh_b = expand_shell_pair_primitives(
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
        fmm_part = fmm_mm.build_mm_fmm_partition(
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

    dqm_j, dcl_j = cuda_ffi.eval_nonxc_forces_cuda(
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
        dqm_far_j, dcl_far_j = cuda_ffi.eval_frc_vmm_fmm_far_cuda(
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


def eval_nonxc_forces_cpu_hybrid(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    coulomb: CoulombFitData,
    iz: np.ndarray,
    rqm: np.ndarray,
    rho_tot: np.ndarray,
    neg_w: np.ndarray,
    *,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
    rmax: float = 16.0,
    normalize: bool = True,
    prefer_gpu_3c: bool = False,
    timer: HierarchicalTimer | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate non-XC nuclear and MM gradients via CPU/hybrid-GPU Hermite kernels."""
    natom = len(iz)
    has_mm = rmm is not None and pc_mm is not None and len(pc_mm) > 0
    nsol = len(pc_mm) if (has_mm and pc_mm is not None) else 0
    z_f64 = iz.astype(np.float64)
    dxyzqm = np.zeros((natom, 3), dtype=np.float64)
    dxyzcl = np.zeros((nsol, 3), dtype=np.float64)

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
    ao_grps = shell_prims_by_l(ao_basis, rqm)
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
            pa_idx, pb_idx, sp_id, sh_a, sh_b = expand_shell_pair_primitives(ga, gb, same_l)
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
            p_sp_all = extract_shell_pair_weights(rho_tot, sh_a, sh_b, fa_starts, fb_starts, deg_a, deg_b, same_l)
            w_sp_all = extract_shell_pair_weights(neg_w, sh_a, sh_b, fa_starts, fb_starts, deg_a, deg_b, same_l)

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
            scales_a = np.asarray(comp_axial_scales(l_a, normalize), dtype=np.float64)
            scales_b = np.asarray(comp_axial_scales(l_b, normalize), dtype=np.float64)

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
                    dsx = deriv_hermite_e_bra(ex, al, ix, jx, 0, zeros)
                    dsy = deriv_hermite_e_bra(ey, al, iy, jy, 0, zeros)
                    dsz = deriv_hermite_e_bra(ez, al, iz_p, jz, 0, zeros)

                    sx_p2 = ex.get((ix, jx + 2, 0), zeros)
                    sy_p2 = ey.get((iy, jy + 2, 0), zeros)
                    sz_p2 = ez.get((iz_p, jz + 2, 0), zeros)
                    sx_m2 = ex.get((ix, jx - 2, 0), zeros) if jx >= 2 else zeros
                    sy_m2 = ey.get((iy, jy - 2, 0), zeros) if jy >= 2 else zeros
                    sz_m2 = ez.get((iz_p, jz - 2, 0), zeros) if jz >= 2 else zeros

                    dsx_p2 = deriv_hermite_e_bra(ex, al, ix, jx + 2, 0, zeros)
                    dsy_p2 = deriv_hermite_e_bra(ey, al, iy, jy + 2, 0, zeros)
                    dsz_p2 = deriv_hermite_e_bra(ez, al, iz_p, jz + 2, 0, zeros)
                    dsx_m2 = deriv_hermite_e_bra(ex, al, ix, jx - 2, 0, zeros) if jx >= 2 else zeros
                    dsy_m2 = deriv_hermite_e_bra(ey, al, iy, jy - 2, 0, zeros) if jy >= 2 else zeros
                    dsz_m2 = deriv_hermite_e_bra(ez, al, iz_p, jz - 2, 0, zeros) if jz >= 2 else zeros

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
                            dax = deriv_hermite_e_bra(ex, al, ix, jx, t, zeros)
                            for u in range(iy + jy + 2):
                                if t + u > 5:
                                    break
                                ey0 = ey.get((iy, jy, u), zeros)
                                day = deriv_hermite_e_bra(ey, al, iy, jy, u, zeros)
                                for v in range(iz_p + jz + 2):
                                    if t + u + v > 5:
                                        break
                                    ez0 = ez.get((iz_p, jz, v), zeros)
                                    daz = deriv_hermite_e_bra(ez, al, iz_p, jz, v, zeros)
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
                            dax = deriv_hermite_e_bra(ex, al, ix, jx, t, zeros)
                            for u in range(iy + jy + 2):
                                ey0 = ey.get((iy, jy, u), zeros)
                                day = deriv_hermite_e_bra(ey, al, iy, jy, u, zeros)
                                for v in range(iz_p + jz + 2):
                                    ez0 = ez.get((iz_p, jz, v), zeros)
                                    daz = deriv_hermite_e_bra(ez, al, iz_p, jz, v, zeros)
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
        r56_nuc, grc_nuc = eval_point_charge_moments_and_grad_c(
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
                r56_mm, grc_mm = eval_point_charge_moments_and_grad_c(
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
    aux_grps = shell_prims_by_l(aux_basis, rqm)
    for l_a in range(aux_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = aux_grps[l_a], aux_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = expand_shell_pair_primitives(ga, gb, same_l)
            if len(pa_idx) == 0:
                continue
            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            fa_starts = ga["shell_func_start"][sh_a]
            fb_starts = gb["shell_func_start"][sh_b]
            m2c_sp = extract_shell_pair_weights(m2c_sym, sh_a, sh_b, fa_starts, fb_starts, deg_a, deg_b, same_l)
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
            scales_a = np.asarray(comp_axial_scales(l_a, normalize), dtype=np.float64)
            scales_b = np.asarray(comp_axial_scales(l_b, normalize), dtype=np.float64)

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
                pa_idx, pb_idx, sp_id, sh_a, sh_b = expand_shell_pair_primitives(ga, gb, same_l, allowed_shell_pairs=allowed_sp)
                ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
                al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
                ca_all, cb_all = ga["prim_coef"][pa_idx], gb["prim_coef"][pb_idx]
                rab = ra_all - rb_all
                rexp = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
                sel = np.where(rexp < rmax)[0]
                if len(sel) == 0:
                    continue
                deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                p_sp = extract_shell_pair_weights(
                    rho_tot, sh_a, sh_b, ga["shell_func_start"][sh_a], gb["shell_func_start"][sh_b], deg_a, deg_b, same_l
                )
                at_a_s = ga["shell_atom"][sh_a][sp_id[sel]]
                at_b_s = gb["shell_atom"][sh_b][sp_id[sel]]
                p_s = p_sp[sp_id[sel]]

                for l_c, (at_c, rc_c, gam_c, cc_c, af_c) in aux_c_np.items():
                    gra_3, grb_3, grc_3 = grad_3c_analytic_np(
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
            scales_c = comp_axial_scales(l_c, normalize)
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
                pa_idx, pb_idx, sp_id, sh_a, sh_b = expand_shell_pair_primitives(ga, gb, same_l, allowed_shell_pairs=allowed_sp)
                ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
                al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
                ca_all, cb_all = ga["prim_coef"][pa_idx], gb["prim_coef"][pb_idx]
                rab = ra_all - rb_all
                rexp = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
                sel = np.where(rexp < rmax)[0]
                if len(sel) == 0:
                    continue

                deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                p_sp = extract_shell_pair_weights(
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
                scales_a_t = comp_axial_scales(l_a, normalize)
                scales_b_t = comp_axial_scales(l_b, normalize)

                qe0 = np.zeros((len(sel), 35), dtype=np.float64)
                qdx = np.zeros((len(sel), 56), dtype=np.float64)
                qdy = np.zeros((len(sel), 56), dtype=np.float64)
                qdz = np.zeros((len(sel), 56), dtype=np.float64)
                for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                    sa = scales_a_t[idx_a]
                    for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                        w_ab = p_s[:, idx_a, idx_b] * (sa * scales_b_t[idx_b])
                        for t in range(ix + jx + 2):
                            ex0 = ex.get((ix, jx, t), zeros)
                            dax = deriv_hermite_e_bra(ex, al, ix, jx, t, zeros)
                            for u in range(iy + jy + 2):
                                if t + u > 5:
                                    break
                                ey0 = ey.get((iy, jy, u), zeros)
                                day = deriv_hermite_e_bra(ey, al, iy, jy, u, zeros)
                                for v in range(iz_p + jz + 2):
                                    if t + u + v > 5:
                                        break
                                    ez0 = ez.get((iz_p, jz, v), zeros)
                                    daz = deriv_hermite_e_bra(ez, al, iz_p, jz, v, zeros)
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
                        ga_j, gb_j, gc_j = grad_3c_unified_hermite_gpu(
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


    return dxyzqm, dxyzcl
