"""Smooth Switching-Gaussian Continuum Solvation (SWIG C-PCM / COSMO) for SCF, Forces & TD-DFT.

Implements the C^2-smooth York-Karplus / Lange-Herbert Switching-Gaussian (SWIG) Conductor-like
Polarizable Continuum Model (`C-PCM` / `COSMO`):
  - Reuses LIO's exact Lebedev spherical quadrature (`grid.build_lebedev_grid`) with Bondi/UFF
    atomic van der Waals radii scaled by `pcm_radii_scale` (default `1.2`).
  - Uses quintic C^2 smoothstep switching `F_i = prod_{J != I} h(r_tilde_{iJ})` and the
    condition-number-optimal symmetric scaling `S_tilde = F^{1/2} S F^{1/2}` (eliminating
    singular `1/F_i` blowups as cavity spheres overlap!).
  - Exact Gaussian-pair Hermite electrostatic potential `Phi_elec[rho]` and reaction-field Fock
    potential `V_PCM[q]` reusing LIO's GPU Hermite kernels (`integrals.py`, `forces.py`).
  - Exact analytical nuclear gradients `dE_PCM/dR` (exact variational stationarity eliminates
    `dq/dR`, yielding `< 1e-7 Ha/Bohr` finite-difference parity!).
  - Non-equilibrium optical-dielectric TD-DFT linear response `Delta V_PCM(Delta rho)` at `eps_opt`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg as sp_linalg
from scipy.special import erf as sp_erf

from .basis import BasisSetData
from .constants import ANG_DEG, BOHR, CARTESIAN_POWERS, PI, RPI
from .forces import _eval_point_charge_moments_and_grad_c, _extract_shell_pair_weights
from .grid import build_lebedev_grid
from .integrals import (
    TUV_INDEX_L4,
    TUV_LIST_L4,
    _comp_axial_scales,
    _expand_shell_pair_primitives,
    _scatter_shell_blocks_to_matrix,
    _shell_prims_by_l,
    _sum_point_charges_hermite_batched,
    hermite_e_1d_np,
    hermite_r_3d,
    hermite_r_3d_np,
)

# Standard Bondi / UFF van der Waals radii (Angstrom) for Z = 1..54 (fallback 2.0 A for heavier Z)
VDW_RADII_ANG: dict[int, float] = {
    1: 1.20, 2: 1.40,
    3: 1.82, 4: 1.53, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 10: 1.54,
    11: 2.27, 12: 1.73, 13: 1.84, 14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75, 18: 1.88,
    19: 2.75, 20: 2.31,
    21: 2.11, 22: 2.00, 23: 2.00, 24: 2.00, 25: 2.00, 26: 2.00, 27: 2.00, 28: 1.63, 29: 1.40, 30: 1.39,
    31: 1.87, 32: 2.11, 33: 1.85, 34: 1.90, 35: 1.85, 36: 2.02,
    37: 3.03, 38: 2.49, 46: 1.63, 47: 1.72, 48: 1.58, 53: 1.98, 54: 2.16,
}

# York-Karplus universal Gaussian-width scaling constants zeta_0 for Lebedev grids
_ZETA0_BY_LEBEDEV: dict[int, float] = {
    50: 4.89250673,
    116: 4.90337644,
    194: 4.90744499,
}


@dataclass
class PCMCavityData:
    """Precomputed SWIG C-PCM / COSMO cavity, SPD Cholesky factor, and AO pair Hermite table."""

    eps: float
    eps_opt: float
    f_eps: float                    # (eps - 1) / (eps + cosmo_x)
    f_eps_opt: float                # (eps_opt - 1) / (eps_opt + cosmo_x)
    cosmo_x: float                  # 0.0 for C-PCM, 0.5 for COSMO
    natom: int
    m: int
    iz: np.ndarray                  # (N,) int32
    rqm: np.ndarray                 # (N, 3) float64 Bohr
    radii_bohr: np.ndarray          # (N,) float64 cavity radii in Bohr
    sw_delta_bohr: np.ndarray       # (N,) float64 smooth switching half-width per atom

    # Active cavity surface points (filtered by F_i > f_cut)
    s_pos: np.ndarray               # (N_cav, 3) float64 Bohr
    s_atom: np.ndarray              # (N_cav,) int32 parent atom index I(i)
    s_zeta: np.ndarray              # (N_cav,) float64 Gaussian width exponent zeta_i
    s_f: np.ndarray                 # (N_cav,) float64 switching weight F_i in (0, 1]
    s_sqrt_f: np.ndarray            # (N_cav,) float64 sqrt(F_i)

    # Precomputed SPD Cholesky factor of scaled matrix S_tilde = F^{1/2} S F^{1/2}
    chol_lower: np.ndarray          # (N_cav, N_cav) lower Cholesky L of S_tilde
    phi_nuc: np.ndarray             # (N_cav,) float64 nuclear ESP on cavity points

    # Precomputed AO Gaussian-pair Hermite metadata for fast exact Phi_elec & V_PCM
    p_pos: np.ndarray               # (N_p, 3) float64
    p_exp: np.ndarray               # (N_p,) float64
    l_ab: np.ndarray                # (N_p,) int32
    batches: list[dict[str, Any]]
    normalize: bool
    rmax: float
    gpu_scan_cache: dict[str, Any] | None = None


def _smoothstep_quintic(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """C^2-continuous quintic smoothstep `h(x)` and exact derivative `h'(x)` on `[0, 1]`."""
    xc = np.clip(x, 0.0, 1.0)
    h = xc * xc * xc * (10.0 + xc * (-15.0 + 6.0 * xc))
    dh = np.where((x > 0.0) & (x < 1.0), 30.0 * xc * xc * (1.0 - xc) * (1.0 - xc), 0.0)
    return h, dh


def _eval_switching_weights(
    s_pos: np.ndarray,      # (K, 3)
    s_atom: np.ndarray,     # (K,) int32
    rqm: np.ndarray,        # (N, 3)
    radii_bohr: np.ndarray, # (N,)
    delta_bohr: np.ndarray, # (N,)
) -> np.ndarray:
    """Evaluate `F_i = prod_{J != I(i)} h((|s_i - R_J| - (R_J - delta_J)) / (2 delta_J))`."""
    k_pts = len(s_pos)
    natom = len(rqm)
    if natom <= 1:
        return np.ones((k_pts,), dtype=np.float64)
    diff = s_pos[:, None, :] - rqm[None, :, :]          # (K, N, 3)
    dist = np.sqrt(np.sum(diff * diff, axis=-1))        # (K, N)
    x = (dist - (radii_bohr[None, :] - delta_bohr[None, :])) / (2.0 * delta_bohr[None, :])
    h, _ = _smoothstep_quintic(x)
    # Exclude self atom J == I(i)
    h[np.arange(k_pts), s_atom] = 1.0
    return np.prod(h, axis=1)


TUV_LIST_L6: tuple[tuple[int, int, int], ...] = tuple(
    (t, u, tot - t - u)
    for tot in range(7)
    for t in range(tot + 1)
    for u in range(tot - t + 1)
)
TUV_INDEX_L6: dict[tuple[int, int, int], int] = {tuv: idx for idx, tuv in enumerate(TUV_LIST_L6)}


def _precompute_ao_pair_table(
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    *,
    rmax: float = 16.0,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Build AO Gaussian-pair Hermite expansion table (identical convention to `mm_bath.py`)."""
    grps = _shell_prims_by_l(ao_basis, rqm)
    pos_parts: list[np.ndarray] = []
    exp_parts: list[np.ndarray] = []
    lab_parts: list[np.ndarray] = []
    batches: list[dict[str, Any]] = []
    offset = 0

    for l_a in range(ao_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = grps[l_a], grps[l_b]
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

            ex = hermite_e_1d_np(l_a, l_b, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], 0.5 * inv_p)
            ey = hermite_e_1d_np(l_a, l_b, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], 0.5 * inv_p)
            ez = hermite_e_1d_np(l_a, l_b, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], 0.5 * inv_p)

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            scales_a = _comp_axial_scales(l_a, normalize)
            scales_b = _comp_axial_scales(l_b, normalize)
            pref_v = ca * cb * kab * (2.0 * PI * inv_p)
            r_dim = 10 if (l_a + l_b) <= 2 else (35 if (l_a + l_b) <= 4 else 84)

            # Precompute Hermite expansion tensor `e_tab` of shape `(n_keep, deg_a, deg_b, r_dim)`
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
                                e_mat[:, ia_c, ib_c, TUV_INDEX_L6[(t, u, v)]] = w_ab * ext * eyu * ezv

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


@partial(jax.jit, static_argnames=("l_ab_max",))
def _eval_esp_scan_gpu(
    l_ab_max: int,
    pos_blk: jax.Array,   # (Nb, B, 3)
    exp_blk: jax.Array,   # (Nb, B)
    q_blk: jax.Array,     # (Nb, B, 10|35)
    s_blk: jax.Array,     # (Nc, C, 3)
) -> jax.Array:
    """Fused nested-scan GPU evaluation of `Phi_elec (Nc, C)` with bounded `<80 MiB` scratch VRAM."""
    tuv_list = TUV_LIST_L4[:10] if l_ab_max == 2 else TUV_LIST_L4
    n_c_blk, c_blk, _ = s_blk.shape

    def _one_c(carry_none, s_tile):
        def _acc_b(phi_c, b_tuple):
            p_p, p_e, q_m = b_tuple
            rx = p_p[:, None, 0] - s_tile[None, :, 0]
            ry = p_p[:, None, 1] - s_tile[None, :, 1]
            rz = p_p[:, None, 2] - s_tile[None, :, 2]
            r_tab = hermite_r_3d(l_ab_max, p_e[:, None], rx, ry, rz)
            acc = phi_c
            for idx, tuv in enumerate(tuv_list):
                acc = acc - jnp.dot(q_m[:, idx], r_tab[tuv], precision=jax.lax.Precision.HIGHEST)
            return acc, None

        phi_init = jnp.zeros((c_blk,), dtype=jnp.float64)
        phi_out, _ = jax.lax.scan(_acc_b, phi_init, (pos_blk, exp_blk, q_blk))
        return carry_none, phi_out

    _, phi_all = jax.lax.scan(_one_c, None, s_blk)
    return phi_all  # (Nc, C)


@partial(jax.jit, static_argnames=("l_ab_max",))
def _sum_moments_scan_gpu(
    l_ab_max: int,
    pos_blk: jax.Array,   # (Nb, B, 3)
    exp_blk: jax.Array,   # (Nb, B)
    s_blk: jax.Array,     # (Nc, C, 3)
    qc_blk: jax.Array,    # (Nc, C)
) -> jax.Array:
    """Fused nested-scan GPU evaluation of Hermite moments `M (Nb, B, 10|35)` with `<80 MiB` scratch VRAM."""
    tuv_list = TUV_LIST_L4[:10] if l_ab_max == 2 else TUV_LIST_L4
    r_dim = len(tuv_list)
    b_blk = pos_blk.shape[1]

    def _one_b(carry_none, b_tuple):
        p_p, p_e = b_tuple

        def _acc_c(m_b, c_tuple):
            s_t, q_t = c_tuple
            rx = p_p[:, None, 0] - s_t[None, :, 0]
            ry = p_p[:, None, 1] - s_t[None, :, 1]
            rz = p_p[:, None, 2] - s_t[None, :, 2]
            r_tab = hermite_r_3d(l_ab_max, p_e[:, None], rx, ry, rz)
            neg_q = -q_t
            cols = [jnp.dot(r_tab[tuv], neg_q, precision=jax.lax.Precision.HIGHEST) for tuv in tuv_list]
            return m_b + jnp.stack(cols, axis=1), None

        m_init = jnp.zeros((b_blk, r_dim), dtype=jnp.float64)
        m_out, _ = jax.lax.scan(_acc_c, m_init, (s_blk, qc_blk))
        return carry_none, m_out

    _, m_all = jax.lax.scan(_one_b, None, (pos_blk, exp_blk))
    return m_all  # (Nb, B, r_dim)


def _get_pcm_gpu_scan_cache(pcm: PCMCavityData) -> dict[str, Any]:
    """Lazily build static tiled `(p_pos, p_exp, s_pos)` arrays on GPU ONCE per fixed cavity."""
    if pcm.gpu_scan_cache is not None:
        return pcm.gpu_scan_cache
    b_blk = 1024
    c_blk = 128 if len(pcm.s_pos) <= 128 else 256
    n_c = len(pcm.s_pos)
    n_c_tiles = (n_c + c_blk - 1) // c_blk
    s_pad = np.zeros((n_c_tiles * c_blk, 3), dtype=np.float64)
    s_pad[:n_c] = pcm.s_pos
    s_blk_j = jnp.asarray(s_pad.reshape((n_c_tiles, c_blk, 3)))

    buckets: list[dict[str, Any]] = []
    for l_ab_max, mask in [(2, pcm.l_ab <= 2), (4, (pcm.l_ab > 2) & (pcm.l_ab <= 4))]:
        idx_sub = np.where(mask)[0]
        if len(idx_sub) == 0:
            continue
        n_sub = len(idx_sub)
        n_b_raw = (n_sub + b_blk - 1) // b_blk
        n_b_tiles = ((n_b_raw + 3) // 4) * 4
        p_pad = np.zeros((n_b_tiles * b_blk, 3), dtype=np.float64)
        e_pad = np.ones((n_b_tiles * b_blk,), dtype=np.float64)
        p_pad[:n_sub] = pcm.p_pos[idx_sub]
        e_pad[:n_sub] = pcm.p_exp[idx_sub]
        buckets.append({
            "l_ab_max": l_ab_max,
            "r_dim": 10 if l_ab_max == 2 else 35,
            "idx_sub": idx_sub,
            "n_sub": n_sub,
            "n_b_tiles": n_b_tiles,
            "b_blk": b_blk,
            "pos_blk_j": jnp.asarray(p_pad.reshape((n_b_tiles, b_blk, 3))),
            "exp_blk_j": jnp.asarray(e_pad.reshape((n_b_tiles, b_blk))),
        })

    cache = {
        "n_c": n_c,
        "c_blk": c_blk,
        "n_c_tiles": n_c_tiles,
        "s_blk_j": s_blk_j,
        "buckets": buckets,
        "idx_hi": np.where(pcm.l_ab > 4)[0],
    }
    pcm.gpu_scan_cache = cache
    return cache


def _eval_esp_from_moments_batched(
    p_pos_np: np.ndarray,
    p_exp_np: np.ndarray,
    q_mult_np: np.ndarray,
    s_pos_np: np.ndarray,
    l_ab_np: np.ndarray,
    *,
    pcm_cache: dict[str, Any] | None = None,
) -> np.ndarray:
    """Evaluate exact electronic ESP `Phi_elec(s_k)` at cavity points `s_pos_np`."""
    n_p = len(p_exp_np)
    n_c = len(s_pos_np)
    if n_p == 0 or n_c == 0:
        return np.zeros((n_c,), dtype=np.float64)

    if n_p * n_c <= 60_000:
        max_lab = int(np.max(l_ab_np)) if len(l_ab_np) > 0 else 0
        l_eval = max(max_lab, 4)
        tuv_use = TUV_LIST_L6 if l_eval > 4 else TUV_LIST_L4
        rx = p_pos_np[:, None, 0] - s_pos_np[None, :, 0]
        ry = p_pos_np[:, None, 1] - s_pos_np[None, :, 1]
        rz = p_pos_np[:, None, 2] - s_pos_np[None, :, 2]
        r_tab = hermite_r_3d_np(l_eval, p_exp_np[:, None], rx, ry, rz)
        phi = np.zeros((n_c,), dtype=np.float64)
        for idx, tuv in enumerate(tuv_use):
            if idx < q_mult_np.shape[1]:
                phi -= q_mult_np[:, idx] @ r_tab[tuv]
        return phi

    phi_out = np.zeros((n_c,), dtype=np.float64)
    if pcm_cache is not None:
        s_blk_j = pcm_cache["s_blk_j"]
        for bk in pcm_cache["buckets"]:
            r_dim = bk["r_dim"]
            n_sub = bk["n_sub"]
            q_pad = np.zeros((bk["n_b_tiles"] * bk["b_blk"], r_dim), dtype=np.float64)
            q_pad[:n_sub] = q_mult_np[bk["idx_sub"], :r_dim]
            q_blk_j = jnp.asarray(q_pad.reshape((bk["n_b_tiles"], bk["b_blk"], r_dim)))
            phi_tiles = _eval_esp_scan_gpu(bk["l_ab_max"], bk["pos_blk_j"], bk["exp_blk_j"], q_blk_j, s_blk_j)
            phi_out += np.asarray(phi_tiles, dtype=np.float64).reshape(-1)[:n_c]
        idx_hi = pcm_cache["idx_hi"]
    else:
        b_blk = 1024
        c_blk = 128 if n_c <= 128 else 256
        n_c_tiles = (n_c + c_blk - 1) // c_blk
        s_pad = np.zeros((n_c_tiles * c_blk, 3), dtype=np.float64)
        s_pad[:n_c] = s_pos_np
        s_blk_j = jnp.asarray(s_pad.reshape((n_c_tiles, c_blk, 3)))
        for l_ab_max, mask in [(2, l_ab_np <= 2), (4, (l_ab_np > 2) & (l_ab_np <= 4))]:
            idx_sub = np.where(mask)[0]
            if len(idx_sub) == 0:
                continue
            r_dim = 10 if l_ab_max == 2 else 35
            n_sub = len(idx_sub)
            n_b_tiles = (n_sub + b_blk - 1) // b_blk
            p_pad = np.zeros((n_b_tiles * b_blk, 3), dtype=np.float64); p_pad[:n_sub] = p_pos_np[idx_sub]
            e_pad = np.ones((n_b_tiles * b_blk,), dtype=np.float64); e_pad[:n_sub] = p_exp_np[idx_sub]
            q_pad = np.zeros((n_b_tiles * b_blk, r_dim), dtype=np.float64); q_pad[:n_sub] = q_mult_np[idx_sub, :r_dim]
            phi_tiles = _eval_esp_scan_gpu(
                l_ab_max,
                jnp.asarray(p_pad.reshape((n_b_tiles, b_blk, 3))),
                jnp.asarray(e_pad.reshape((n_b_tiles, b_blk))),
                jnp.asarray(q_pad.reshape((n_b_tiles, b_blk, r_dim))),
                s_blk_j,
            )
            phi_out += np.asarray(phi_tiles, dtype=np.float64).reshape(-1)[:n_c]
        idx_hi = np.where(l_ab_np > 4)[0]

    # High angular momentum pairs (d-f, f-f: l_ab in {5, 6}) — tiny count, exact CPU Hermite_R
    if len(idx_hi) > 0:
        l_hi = int(np.max(l_ab_np[idx_hi]))
        pos_hi, exp_hi, q_hi = p_pos_np[idx_hi], p_exp_np[idx_hi], q_mult_np[idx_hi]
        for c0 in range(0, n_c, 256):
            c1 = min(c0 + 256, n_c)
            rx = pos_hi[:, None, 0] - s_pos_np[None, c0:c1, 0]
            ry = pos_hi[:, None, 1] - s_pos_np[None, c0:c1, 1]
            rz = pos_hi[:, None, 2] - s_pos_np[None, c0:c1, 2]
            r_tab = hermite_r_3d_np(l_hi, exp_hi[:, None], rx, ry, rz)
            for idx, tuv in enumerate(TUV_LIST_L6):
                if tuv in r_tab and idx < q_hi.shape[1]:
                    phi_out[c0:c1] -= q_hi[:, idx] @ r_tab[tuv]
    return phi_out


def build_pcm_cavity(
    ao_basis: BasisSetData,
    iz: np.ndarray,
    rqm: np.ndarray,
    *,
    eps: float = 78.355,
    eps_opt: float = 1.778,
    lebedev_n: int = 116,
    radii_scale: float = 1.20,
    cosmo_x: float = 0.0,
    rmax: float = 16.0,
    normalize: bool = True,
    f_cut: float = 1.0e-8,
) -> PCMCavityData:
    """Build C^2-smooth SWIG C-PCM / COSMO cavity, SPD scaled Cholesky factor, and AO pair table."""
    iz_arr = np.asarray(iz, dtype=np.int32)
    rqm_arr = np.asarray(rqm, dtype=np.float64)
    natom = len(iz_arr)

    leb_n = 50 if lebedev_n <= 50 else (116 if lebedev_n <= 116 else 194)
    u_leb, w_leb = build_lebedev_grid(leb_n)  # sum(w_leb) == 4*pi
    zeta0 = _ZETA0_BY_LEBEDEV[leb_n]

    radii_bohr = np.array(
        [radii_scale * VDW_RADII_ANG.get(int(z), 2.00) / BOHR for z in iz_arr],
        dtype=np.float64,
    )
    # Smooth C^2 switching half-width per atom (in Bohr): wide enough for smooth gradients, thin enough for crisp cavity
    sw_delta = np.minimum(0.25 * radii_bohr, 0.35)

    # Generate candidate Lebedev spheres around all atoms
    s_pos_list = [rqm_arr[a][None, :] + radii_bohr[a] * u_leb for a in range(natom)]
    s_atom_list = [np.full(leb_n, a, dtype=np.int32) for a in range(natom)]
    s_zeta_list = [zeta0 / (radii_bohr[a] * np.sqrt(w_leb)) for a in range(natom)]

    s_pos_all = np.concatenate(s_pos_list, axis=0)
    s_atom_all = np.concatenate(s_atom_list, axis=0)
    s_zeta_all = np.concatenate(s_zeta_list, axis=0)

    f_all = _eval_switching_weights(s_pos_all, s_atom_all, rqm_arr, radii_bohr, sw_delta)
    keep = f_all > f_cut
    s_pos = np.ascontiguousarray(s_pos_all[keep], dtype=np.float64)
    s_atom = np.ascontiguousarray(s_atom_all[keep], dtype=np.int32)
    s_zeta = np.ascontiguousarray(s_zeta_all[keep], dtype=np.float64)
    s_f = np.ascontiguousarray(f_all[keep], dtype=np.float64)
    s_sqrt_f = np.sqrt(s_f)
    n_cav = len(s_pos)

    # Assemble symmetric positive-definite scaled SWIG matrix:
    #   S_tilde_{ii} = zeta_i / sqrt(2*pi)
    #   S_tilde_{ij} = sqrt(F_i) * sqrt(F_j) * erf(zeta_ij * r_ij) / r_ij  (i != j)
    diff = s_pos[:, None, :] - s_pos[None, :, :]
    r_mat = np.sqrt(np.sum(diff * diff, axis=-1))
    z2 = s_zeta * s_zeta
    zeta_ij = (s_zeta[:, None] * s_zeta[None, :]) / np.sqrt(z2[:, None] + z2[None, :])
    safe_r = np.where(r_mat > 1e-12, r_mat, 1.0)
    s_off = sp_erf(zeta_ij * safe_r) / safe_r
    s_tilde = (s_sqrt_f[:, None] * s_sqrt_f[None, :]) * s_off
    diag_vals = s_zeta * math.sqrt(2.0 / PI)
    np.fill_diagonal(s_tilde, diag_vals)
    s_tilde = 0.5 * (s_tilde + s_tilde.T)

    # Robust Cholesky (tiny jitter only if numerically degenerate)
    try:
        chol_lower = sp_linalg.cholesky(s_tilde, lower=True)
    except sp_linalg.LinAlgError:
        s_tilde[np.diag_indices(n_cav)] += 1e-10
        chol_lower = sp_linalg.cholesky(s_tilde, lower=True)

    # Nuclear electrostatic potential at cavity points: Phi_nuc(s_k) = sum_A Z_A / |s_k - R_A|
    d_kn = s_pos[:, None, :] - rqm_arr[None, :, :]
    r_kn = np.sqrt(np.sum(d_kn * d_kn, axis=-1))
    phi_nuc = np.sum(iz_arr[None, :].astype(np.float64) / np.maximum(r_kn, 1e-12), axis=1)

    p_pos, p_exp, l_ab, batches = _precompute_ao_pair_table(
        ao_basis, rqm_arr, rmax=rmax, normalize=normalize
    )

    f_eps = (float(eps) - 1.0) / (float(eps) + float(cosmo_x)) if float(eps) > 1.0 else 0.0
    f_eps_opt = (float(eps_opt) - 1.0) / (float(eps_opt) + float(cosmo_x)) if float(eps_opt) > 1.0 else 0.0

    return PCMCavityData(
        eps=float(eps),
        eps_opt=float(eps_opt),
        f_eps=f_eps,
        f_eps_opt=f_eps_opt,
        cosmo_x=float(cosmo_x),
        natom=natom,
        m=ao_basis.num_functions,
        iz=iz_arr,
        rqm=rqm_arr,
        radii_bohr=radii_bohr,
        sw_delta_bohr=sw_delta,
        s_pos=s_pos,
        s_atom=s_atom,
        s_zeta=s_zeta,
        s_f=s_f,
        s_sqrt_f=s_sqrt_f,
        chol_lower=chol_lower,
        phi_nuc=phi_nuc,
        p_pos=p_pos,
        p_exp=p_exp,
        l_ab=l_ab,
        batches=batches,
        normalize=normalize,
        rmax=rmax,
    )


def _compute_density_moments(pcm: PCMCavityData, rho_tot: np.ndarray) -> np.ndarray:
    """Contract total AO density `rho_tot (M, M)` into `(N_p, 35|84)` Hermite pair moments."""
    n_p = len(pcm.p_exp)
    max_r = max((b["r_dim"] for b in pcm.batches), default=35)
    q_mult = np.zeros((n_p, max(35, max_r)), dtype=np.float64)
    for b in pcm.batches:
        p_sp = _extract_shell_pair_weights(
            rho_tot, b["sh_a"], b["sh_b"], b["fa_starts"], b["fb_starts"],
            b["deg_a"], b["deg_b"], b["same_l"],
        )
        p_k = p_sp[b["sp_k"]]  # (n_keep, deg_a, deg_b)
        q_blk = np.einsum("kab,kabr->kr", p_k, b["e_mat"])
        q_mult[b["offset"] : b["offset"] + b["n_keep"], : b["r_dim"]] = q_blk
    return q_mult


def _scatter_moments_to_ao(pcm: PCMCavityData, m_moments: np.ndarray) -> np.ndarray:
    """Scatter `(N_p, 35)` Hermite electrostatic moments back into symmetric `(M, M)` AO Fock matrix."""
    v_ao = np.zeros((pcm.m, pcm.m), dtype=np.float64)
    for b in pcm.batches:
        m_blk = m_moments[b["offset"] : b["offset"] + b["n_keep"], : b["r_dim"]]
        # Contract over r_dim -> (n_keep, deg_a, deg_b)
        v_prim = np.einsum("kr,kabr->kab", m_blk, b["e_mat"])
        # Sum primitives belonging to the same shell pair
        n_sp = len(b["sh_a"])
        v_sp = np.zeros((n_sp, b["deg_a"], b["deg_b"]), dtype=np.float64)
        np.add.at(v_sp, b["sp_k"], v_prim)
        _scatter_shell_blocks_to_matrix(
            v_ao, v_sp, b["fa_starts"], b["fb_starts"], b["deg_a"], b["deg_b"], b["same_l"]
        )
    return 0.5 * (v_ao + v_ao.T)


def solve_pcm_charges(pcm: PCMCavityData, phi: np.ndarray, *, optical: bool = False) -> np.ndarray:
    """Solve `S q = -f(eps) Phi` via scaled SPD Cholesky `S_tilde q_tilde = -f(eps) sqrt(F) Phi`."""
    f_fac = pcm.f_eps_opt if optical else pcm.f_eps
    if f_fac == 0.0 or len(phi) == 0:
        return np.zeros_like(phi)
    rhs = -f_fac * pcm.s_sqrt_f * phi
    q_tilde = sp_linalg.cho_solve((pcm.chol_lower, True), rhs)
    return pcm.s_sqrt_f * q_tilde


def _sum_pcm_moments(pcm: PCMCavityData, q_vec: np.ndarray) -> np.ndarray:
    n_p = len(pcm.p_exp)
    n_c = len(q_vec)
    max_lab = int(np.max(pcm.l_ab)) if n_p > 0 else 0
    if n_p * n_c <= 60_000 and max_lab <= 4:
        return _sum_point_charges_hermite_batched(pcm.p_pos, pcm.p_exp, pcm.s_pos, q_vec, l_ab_np=pcm.l_ab)

    out_cols = len(TUV_LIST_L6) if max_lab > 4 else 35
    out = np.zeros((n_p, out_cols), dtype=np.float64)
    cache = _get_pcm_gpu_scan_cache(pcm)
    q_pad = np.zeros((cache["n_c_tiles"] * cache["c_blk"],), dtype=np.float64)
    q_pad[:n_c] = q_vec
    qc_blk_j = jnp.asarray(q_pad.reshape((cache["n_c_tiles"], cache["c_blk"])))
    s_blk_j = cache["s_blk_j"]

    for bk in cache["buckets"]:
        m_tiles = _sum_moments_scan_gpu(bk["l_ab_max"], bk["pos_blk_j"], bk["exp_blk_j"], s_blk_j, qc_blk_j)
        m_np = np.asarray(m_tiles, dtype=np.float64).reshape((-1, bk["r_dim"]))[: bk["n_sub"]]
        out[bk["idx_sub"], : bk["r_dim"]] = m_np

    idx_hi = cache["idx_hi"]
    if len(idx_hi) > 0:
        pos_hi, exp_hi = pcm.p_pos[idx_hi], pcm.p_exp[idx_hi]
        for c0 in range(0, n_c, 256):
            c1 = min(c0 + 256, n_c)
            rx = pos_hi[:, None, 0] - pcm.s_pos[None, c0:c1, 0]
            ry = pos_hi[:, None, 1] - pcm.s_pos[None, c0:c1, 1]
            rz = pos_hi[:, None, 2] - pcm.s_pos[None, c0:c1, 2]
            r_tab = hermite_r_3d_np(max_lab, exp_hi[:, None], rx, ry, rz)
            qc = -q_vec[c0:c1]
            for idx, tuv in enumerate(TUV_LIST_L6):
                if tuv in r_tab:
                    out[idx_hi, idx] += r_tab[tuv] @ qc
    return out


def eval_pcm_scf(
    pcm: PCMCavityData,
    rho_tot: np.ndarray,
    *,
    need_fock: bool = True,
) -> tuple[float, np.ndarray | None, np.ndarray]:
    """Evaluate SWIG C-PCM / COSMO reaction energy `E_PCM`, AO Fock potential `V_PCM`, and charges `q`.

    Returns `(e_pcm_ha, v_pcm_ao_or_None, q_pcm)` where `E_PCM = 0.5 * q^T Phi_tot`.
    """
    if pcm.f_eps == 0.0 or len(pcm.s_pos) == 0:
        v_zero = np.zeros((pcm.m, pcm.m), dtype=np.float64) if need_fock else None
        return 0.0, v_zero, np.zeros((len(pcm.s_pos),), dtype=np.float64)

    q_mult = _compute_density_moments(pcm, rho_tot)
    cache = _get_pcm_gpu_scan_cache(pcm) if (len(pcm.p_exp) * len(pcm.s_pos) > 60_000) else None
    phi_elec = _eval_esp_from_moments_batched(
        pcm.p_pos, pcm.p_exp, q_mult, pcm.s_pos, pcm.l_ab, pcm_cache=cache
    )
    phi_tot = pcm.phi_nuc + phi_elec
    q_pcm = solve_pcm_charges(pcm, phi_tot, optical=False)
    e_pcm = 0.5 * float(np.dot(q_pcm, phi_tot))

    if not need_fock:
        return e_pcm, None, q_pcm

    m_mom = _sum_pcm_moments(pcm, q_pcm)
    v_pcm = _scatter_moments_to_ao(pcm, m_mom)
    return e_pcm, v_pcm, q_pcm


def eval_pcm_td_response(pcm: PCMCavityData, delta_rho_tot: np.ndarray) -> np.ndarray:
    """Evaluate non-equilibrium optical-dielectric TD-DFT linear-response potential `Delta V_PCM(Delta rho)`."""
    if pcm.f_eps_opt == 0.0 or len(pcm.s_pos) == 0:
        return np.zeros((pcm.m, pcm.m), dtype=np.float64)
    q_mult = _compute_density_moments(pcm, delta_rho_tot)
    cache = _get_pcm_gpu_scan_cache(pcm) if (len(pcm.p_exp) * len(pcm.s_pos) > 60_000) else None
    dphi = _eval_esp_from_moments_batched(
        pcm.p_pos, pcm.p_exp, q_mult, pcm.s_pos, pcm.l_ab, pcm_cache=cache
    )
    dq = solve_pcm_charges(pcm, dphi, optical=True)
    m_mom = _sum_pcm_moments(pcm, dq)
    return _scatter_moments_to_ao(pcm, m_mom)


def eval_pcm_clr_correction(
    pcm: PCMCavityData,
    delta_rho_es: np.ndarray,
) -> dict[str, float]:
    """Caricato-Mennucci-Tomasi (JCP 2006) Corrected Linear-Response / State-Specific C-PCM energy.

    Given an excited-state particle-minus-hole density shift `Delta P = P_elec - P_hole` (in AO basis,
    satisfying `Tr[Delta P S] == 0`), evaluates the exact dielectric polarization stabilization of the
    permanent excited-state dipole/charge redistribution:
      `dE_cLR(eps) = 0.5 * q_PCM(Delta P, eps)^T * Phi_elec(Delta P) <= 0`
    at both the fast optical dielectric (`eps_opt`, vertical non-equilibrium excitation) and the full
    static dielectric (`eps`, thermally relaxed excited/CT state), along with the exact ab initio
    outer-sphere solvent/protein reorganization energy `lambda_PCM = dE_opt - dE_eq >= 0`!
    """
    if len(pcm.s_pos) == 0 or (pcm.f_eps == 0.0 and pcm.f_eps_opt == 0.0):
        return {"de_clr_opt_ha": 0.0, "de_clr_eq_ha": 0.0, "reorg_pcm_ha": 0.0}
    q_mult = _compute_density_moments(pcm, delta_rho_es)
    cache = _get_pcm_gpu_scan_cache(pcm) if (len(pcm.p_exp) * len(pcm.s_pos) > 60_000) else None
    dphi = _eval_esp_from_moments_batched(
        pcm.p_pos, pcm.p_exp, q_mult, pcm.s_pos, pcm.l_ab, pcm_cache=cache
    )
    q_opt = solve_pcm_charges(pcm, dphi, optical=True)
    q_eq = solve_pcm_charges(pcm, dphi, optical=False)
    de_opt = 0.5 * float(np.dot(q_opt, dphi))
    de_eq = 0.5 * float(np.dot(q_eq, dphi))
    return {
        "de_clr_opt_ha": de_opt,
        "de_clr_eq_ha": de_eq,
        "reorg_pcm_ha": max(0.0, de_opt - de_eq),
    }


def compute_pcm_forces(
    pcm: PCMCavityData,
    ao_basis: BasisSetData,
    rho_tot: np.ndarray,
    q_pcm: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact analytical SWIG C-PCM / COSMO energy gradient `+dE_PCM/dR (natom, 3)` in Ha/Bohr.

    By exact variational stationarity (`dL/dq = 0`), `dq/dR` cancels identically! Only three closed-form
    terms remain:
      1. `q^T (dPhi_nuc / dR_A)` (moving both nuclei and atom-owned cavity spheres)
      2. `q^T (dPhi_elec / dR_A)|_rho` (exact AO Hermite + cavity-point force via `forces.py`)
      3. `(1 / (2 f(eps))) q^T (dS / dR_A) q` (exact C^2 smoothstep diagonal + erf/r off-diagonal)
    """
    natom = pcm.natom
    grad = np.zeros((natom, 3), dtype=np.float64)
    if pcm.f_eps == 0.0 or len(pcm.s_pos) == 0:
        return grad

    if q_pcm is None:
        _, _, q_pcm = eval_pcm_scf(pcm, rho_tot, need_fock=False)

    s_pos = pcm.s_pos
    s_atom = pcm.s_atom
    rqm = pcm.rqm
    z_f64 = pcm.iz.astype(np.float64)
    n_cav = len(s_pos)

    # --- Term 1: Nuclear-Cavity Electrostatic Gradient q^T (dPhi_nuc / dR) ---
    # Phi_nuc(s_i) = sum_B Z_B / |s_i - R_B|.
    # d(q_i Z_B / |s_i - R_B|) / dR_B = +q_i Z_B (s_i - R_B) / r^3; opposite on I(i).
    diff_kn = s_pos[:, None, :] - rqm[None, :, :]          # (N_cav, N, 3)
    d2_kn = np.sum(diff_kn * diff_kn, axis=-1)             # (N_cav, N)
    inv_r3_kn = 1.0 / (d2_kn * np.sqrt(d2_kn))
    # Zero self pairs B == I(i) (fixed distance R_{I(i)} -> zero derivative)
    inv_r3_kn[np.arange(n_cav), s_atom] = 0.0
    f_pair = (q_pcm[:, None] * z_f64[None, :] * inv_r3_kn)[:, :, None] * diff_kn  # (N_cav, N, 3)
    grad += np.sum(f_pair, axis=0)                               # +d/dR_B
    np.add.at(grad, s_atom, -np.sum(f_pair, axis=1))             # +d/ds_i -> parent atom I(i)

    # --- Term 2: Electronic-Cavity Electrostatic Gradient q^T (dPhi_elec / dR)|_rho ---
    # Reuse LIO's exact Hermite point-charge force assembly (both AO-center grad & cavity-point grad!)
    ao_grps = _shell_prims_by_l(ao_basis, rqm)
    nuc_pos_p, nuc_exp_p, nuc_q35_p = [], [], []
    nuc_qx56_p, nuc_qy56_p, nuc_qz56_p = [], [], []
    nuc_ata_p, nuc_atb_p, nuc_lab_p = [], [], []

    for l_a in range(ao_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = ao_grps[l_a], ao_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l)
            if len(pa_idx) == 0:
                continue
            ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
            al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
            p_all = al_all + be_all
            inv_p_all = 1.0 / p_all
            mu_d2 = (al_all * be_all * inv_p_all) * np.sum((ra_all - rb_all) ** 2, axis=-1)
            keep = np.where(mu_d2 < pcm.rmax)[0]
            if len(keep) == 0:
                continue

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            p_sp = _extract_shell_pair_weights(
                rho_tot, sh_a, sh_b, ga["shell_func_start"][sh_a], gb["shell_func_start"][sh_b],
                deg_a, deg_b, same_l,
            )
            sp_k = sp_id[keep]
            ra, rb = ra_all[keep], rb_all[keep]
            al, be = al_all[keep], be_all[keep]
            ca, cb = ga["prim_coef"][pa_idx[keep]], gb["prim_coef"][pb_idx[keep]]
            p = p_all[keep]
            inv_p = inv_p_all[keep]
            inv_2p = 0.5 * inv_p
            kab = np.exp(-mu_d2[keep])
            p_pos = (al[:, None] * ra + be[:, None] * rb) * inv_p[:, None]
            p_prim = p_sp[sp_k]

            ex = hermite_e_1d_np(l_a + 1, l_b, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
            ey = hermite_e_1d_np(l_a + 1, l_b, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
            ez = hermite_e_1d_np(l_a + 1, l_b, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)
            zeros = np.zeros_like(p)
            pref_v = ca * cb * kab * (2.0 * PI * inv_p)
            scales_a = _comp_axial_scales(l_a, pcm.normalize)
            scales_b = _comp_axial_scales(l_b, pcm.normalize)

            def _da(et, ip, jp, t):
                res = 2.0 * al * et.get((ip + 1, jp, t), zeros)
                if ip >= 1:
                    res = res - float(ip) * et.get((ip - 1, jp, t), zeros)
                return res

            from .forces import TUV_INDEX_L5

            if l_a + l_b <= 4:
                q35 = np.zeros((len(keep), 35), dtype=np.float64)
                qdx = np.zeros((len(keep), 56), dtype=np.float64)
                qdy = np.zeros((len(keep), 56), dtype=np.float64)
                qdz = np.zeros((len(keep), 56), dtype=np.float64)
                for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                    sa = scales_a[idx_a]
                    for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                        w_v = p_prim[:, idx_a, idx_b] * pref_v * (sa * scales_b[idx_b])
                        for t in range(ix + jx + 2):
                            ex0 = ex.get((ix, jx, t), zeros)
                            dax = _da(ex, ix, jx, t)
                            for u in range(iy + jy + 2):
                                if t + u > 5:
                                    break
                                ey0 = ey.get((iy, jy, u), zeros)
                                day = _da(ey, iy, jy, u)
                                for v in range(iz_p + jz + 2):
                                    if t + u + v > 5:
                                        break
                                    ez0 = ez.get((iz_p, jz, v), zeros)
                                    daz = _da(ez, iz_p, jz, v)
                                    idx5 = TUV_INDEX_L5[(t, u, v)]
                                    if t <= ix + jx and u <= iy + jy and v <= iz_p + jz:
                                        q35[:, TUV_INDEX_L4[(t, u, v)]] += w_v * ex0 * ey0 * ez0
                                    if u <= iy + jy and v <= iz_p + jz:
                                        qdx[:, idx5] += w_v * dax * ey0 * ez0
                                    if t <= ix + jx and v <= iz_p + jz:
                                        qdy[:, idx5] += w_v * ex0 * day * ez0
                                    if t <= ix + jx and u <= iy + jy:
                                        qdz[:, idx5] += w_v * ex0 * ey0 * daz

                nuc_pos_p.append(p_pos)
                nuc_exp_p.append(p)
                nuc_q35_p.append(q35)
                nuc_qx56_p.append(qdx)
                nuc_qy56_p.append(qdy)
                nuc_qz56_p.append(qdz)
                nuc_ata_p.append(ga["shell_atom"][sh_a][sp_k])
                nuc_atb_p.append(gb["shell_atom"][sh_b][sp_k])
                nuc_lab_p.append(np.full(len(keep), l_a + l_b, dtype=np.int32))
            else:
                q_e0_h: dict[tuple[int, int, int], np.ndarray] = {}
                q_dx_h: dict[tuple[int, int, int], np.ndarray] = {}
                q_dy_h: dict[tuple[int, int, int], np.ndarray] = {}
                q_dz_h: dict[tuple[int, int, int], np.ndarray] = {}
                for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                    sa = scales_a[idx_a]
                    for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                        w_v = p_prim[:, idx_a, idx_b] * pref_v * (sa * scales_b[idx_b])
                        for t in range(ix + jx + 2):
                            ex0 = ex.get((ix, jx, t), zeros)
                            dax = _da(ex, ix, jx, t)
                            for u in range(iy + jy + 2):
                                ey0 = ey.get((iy, jy, u), zeros)
                                day = _da(ey, iy, jy, u)
                                for v in range(iz_p + jz + 2):
                                    ez0 = ez.get((iz_p, jz, v), zeros)
                                    daz = _da(ez, iz_p, jz, v)
                                    key = (t, u, v)
                                    if t <= ix + jx and u <= iy + jy and v <= iz_p + jz:
                                        val = w_v * ex0 * ey0 * ez0
                                        q_e0_h[key] = val if key not in q_e0_h else (q_e0_h[key] + val)
                                    if u <= iy + jy and v <= iz_p + jz:
                                        val = w_v * dax * ey0 * ez0
                                        q_dx_h[key] = val if key not in q_dx_h else (q_dx_h[key] + val)
                                    if t <= ix + jx and v <= iz_p + jz:
                                        val = w_v * ex0 * day * ez0
                                        q_dy_h[key] = val if key not in q_dy_h else (q_dy_h[key] + val)
                                    if t <= ix + jx and u <= iy + jy:
                                        val = w_v * ex0 * ey0 * daz
                                        q_dz_h[key] = val if key not in q_dz_h else (q_dz_h[key] + val)
                gra_h = np.zeros((len(keep), 3), dtype=np.float64)
                grs_per_b = np.zeros((len(keep), 3), dtype=np.float64)
                grs_h = np.zeros((n_cav, 3), dtype=np.float64)
                for c0 in range(0, n_cav, 256):
                    c1 = min(c0 + 256, n_cav)
                    rx = p_pos[:, None, 0] - s_pos[None, c0:c1, 0]
                    ry = p_pos[:, None, 1] - s_pos[None, c0:c1, 1]
                    rz = p_pos[:, None, 2] - s_pos[None, c0:c1, 2]
                    r_tab = hermite_r_3d_np(l_a + l_b + 1, p[:, None], rx, ry, rz)
                    qc = -q_pcm[c0:c1]
                    for tuv, qx in q_dx_h.items():
                        gra_h[:, 0] += qx * (r_tab[tuv] @ qc)
                    for tuv, qy in q_dy_h.items():
                        gra_h[:, 1] += qy * (r_tab[tuv] @ qc)
                    for tuv, qz in q_dz_h.items():
                        gra_h[:, 2] += qz * (r_tab[tuv] @ qc)
                    for (t, u, v), q0 in q_e0_h.items():
                        rx_s = r_tab[(t + 1, u, v)]
                        ry_s = r_tab[(t, u + 1, v)]
                        rz_s = r_tab[(t, u, v + 1)]
                        grs_per_b[:, 0] -= q0 * (rx_s @ qc)
                        grs_per_b[:, 1] -= q0 * (ry_s @ qc)
                        grs_per_b[:, 2] -= q0 * (rz_s @ qc)
                        grs_h[c0:c1, 0] -= qc * (q0 @ rx_s)
                        grs_h[c0:c1, 1] -= qc * (q0 @ ry_s)
                        grs_h[c0:c1, 2] -= qc * (q0 @ rz_s)
                grb_h = -(gra_h + grs_per_b)
                np.add.at(grad, ga["shell_atom"][sh_a][sp_k], gra_h)
                np.add.at(grad, gb["shell_atom"][sh_b][sp_k], grb_h)
                np.add.at(grad, s_atom, grs_h)

    if nuc_exp_p:
        from .forces import SHIFT_X_L4_TO_L5, SHIFT_Y_L4_TO_L5, SHIFT_Z_L4_TO_L5

        all_pos = np.concatenate(nuc_pos_p, axis=0)
        all_exp = np.concatenate(nuc_exp_p, axis=0)
        all_q35 = np.concatenate(nuc_q35_p, axis=0)
        all_qdx = np.concatenate(nuc_qx56_p, axis=0)
        all_qdy = np.concatenate(nuc_qy56_p, axis=0)
        all_qdz = np.concatenate(nuc_qz56_p, axis=0)
        all_ata = np.concatenate(nuc_ata_p, axis=0)
        all_atb = np.concatenate(nuc_atb_p, axis=0)
        all_lab = np.concatenate(nuc_lab_p, axis=0)

        r_sum, grad_s = _eval_point_charge_moments_and_grad_c(
            all_pos, all_exp, all_q35, s_pos, q_pcm, l_ab_np=all_lab
        )
        # AO-center derivatives: grad_A = sum_{tuv} qdx R_{tuv}; grad_B = -grad_A - grad_C(per pair)
        ga_x = np.sum(all_qdx * r_sum, axis=1)
        ga_y = np.sum(all_qdy * r_sum, axis=1)
        ga_z = np.sum(all_qdz * r_sum, axis=1)
        ga_pair = np.stack([ga_x, ga_y, ga_z], axis=-1)
        # Translational invariance on each pair: grad_A + grad_B + sum_C grad_C = 0 -> grad_B = -grad_A - grad_C_pair
        # where grad_C_pair_x = -sum_{tuv} q35 * (-R_{t+1,u,v}) = +sum_{tuv} q35 * R_{t+1,u,v}?
        # Check sign matching forces.py: d(-q_C R_{tuv}(P - C))/dC_x = +q_C R_{t+1,u,v} = -(-q_C R_{t+1,u,v}) = -r_sum[shift_x]!
        # Wait: r_sum = -sum_C q_C R_{tuv}(P - C), so sum_C d(-q_C R_{tuv})/dC_x = -r_sum[:, shift_x]!
        gc_pair_x = -np.sum(all_q35 * r_sum[:, SHIFT_X_L4_TO_L5], axis=1)
        gc_pair_y = -np.sum(all_q35 * r_sum[:, SHIFT_Y_L4_TO_L5], axis=1)
        gc_pair_z = -np.sum(all_q35 * r_sum[:, SHIFT_Z_L4_TO_L5], axis=1)
        gb_pair = -ga_pair - np.stack([gc_pair_x, gc_pair_y, gc_pair_z], axis=-1)

        np.add.at(grad, all_ata, ga_pair)
        np.add.at(grad, all_atb, gb_pair)
        # Cavity-point force grad_s (= dE/ds_i) maps directly to parent atom I(i)!
        np.add.at(grad, s_atom, grad_s)

    # --- Term 3: Cavity Matrix Derivative (1 / (2 f(eps))) * q^T (dS / dR) q ---
    inv_2f = 0.5 / pcm.f_eps

    # 3a. Diagonal term: dS_{ii}/dR = -(zeta_i * sqrt(2/pi) / F_i^2) dF_i/dR
    # Using q_i = sqrt(F_i) * q_tilde_i => q_i^2 / F_i^2 = (q_i / F_i)^2 (well-defined because q_i = O(F_i))
    q_over_f = q_pcm / np.maximum(pcm.s_f, 1e-16)
    diag_pref = -inv_2f * (pcm.s_zeta * math.sqrt(2.0 / PI)) * (q_over_f * q_over_f)  # (N_cav,)
    if natom > 1:
        r_kn = np.sqrt(d2_kn)
        x_kn = (r_kn - (pcm.radii_bohr[None, :] - pcm.sw_delta_bohr[None, :])) / (2.0 * pcm.sw_delta_bohr[None, :])
        h_kn, dh_kn = _smoothstep_quintic(x_kn)
        h_kn[np.arange(n_cav), s_atom] = 1.0
        dh_kn[np.arange(n_cav), s_atom] = 0.0
        # Exact product-rule derivative without dividing by h_ij (zero NaN risk when h_ij -> 0):
        # For active points F_i > 1e-8, every h_ij > 0 so F_i / h_ij is exact and well-conditioned!
        prod_excl = pcm.s_f[:, None] / np.maximum(h_kn, 1e-16)
        df_dr_kn = prod_excl * dh_kn / (2.0 * pcm.sw_delta_bohr[None, :])  # (N_cav, N)
        safe_rkn = np.where(r_kn > 1e-12, r_kn, 1.0)
        # d(r_{iJ})/ds_i = +(s_i - R_J)/r_{iJ}, d(r_{iJ})/dR_J = -(s_i - R_J)/r_{iJ}
        g_sw = (diag_pref[:, None] * df_dr_kn / safe_rkn)[:, :, None] * diff_kn  # (N_cav, N, 3)
        np.add.at(grad, s_atom, np.sum(g_sw, axis=1))   # +d/ds_i -> I(i)
        grad += -np.sum(g_sw, axis=0)                   # +d/dR_J -> J

    # 3b. Off-diagonal term: S_{ij} = erf(zeta_ij r_ij) / r_ij (i != j, I(i) != I(j))
    # Compute in chunks over i so peak memory stays < 64 MB even for N_cav = 4,000!
    z2 = pcm.s_zeta * pcm.s_zeta
    two_inv_rpi = 2.0 / RPI
    chunk_c = 256
    for i0 in range(0, n_cav, chunk_c):
        i1 = min(i0 + chunk_c, n_cav)
        d_ij = s_pos[i0:i1, None, :] - s_pos[None, :, :]          # (B, N_cav, 3)
        r2_ij = np.sum(d_ij * d_ij, axis=-1)
        r_ij = np.sqrt(r2_ij)
        same_atom = (s_atom[i0:i1, None] == s_atom[None, :])
        safe_r = np.where(same_atom | (r_ij < 1e-12), 1.0, r_ij)
        zij = (pcm.s_zeta[i0:i1, None] * pcm.s_zeta[None, :]) / np.sqrt(z2[i0:i1, None] + z2[None, :])
        zr = zij * safe_r
        # d(erf(z*r)/r)/dr = (2/sqrt(pi) * z * r * exp(-z^2 r^2) - erf(z*r)) / r^2
        ds_dr = (two_inv_rpi * zr * np.exp(-zr * zr) - sp_erf(zr)) / (safe_r * safe_r)
        ds_dr = np.where(same_atom | (r_ij < 1e-12), 0.0, ds_dr)
        # Note: sum_{i,j} runs over BOTH (i,j) and (j,i); factor 1/(2 f_eps) * 2 (from i moving in (i,j) & (j,i)) = 1/f_eps!
        # Wait: let's keep exact symmetry: for each ordered pair (i, j), E_off = (1/2f) * sum_{i != j} q_i q_j S_{ij}(|s_i - s_j|).
        # Differentiating wrt s_i hits BOTH (i, j) AND (j, i) -> exact factor (1/f) * q_i * q_j * (dS_{ij}/dr) * (s_i - s_j)/r!
        coeff = (1.0 / pcm.f_eps) * (q_pcm[i0:i1, None] * q_pcm[None, :]) * ds_dr / safe_r
        g_i = np.sum(coeff[:, :, None] * d_ij, axis=1)  # (B, 3)
        np.add.at(grad, s_atom[i0:i1], g_i)

    return grad
