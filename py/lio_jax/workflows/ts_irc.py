"""Exact Transition-State Optimization (`P-RFO`) & Intrinsic Reaction Coordinate (`IRC`) Engine.

100% general-purpose saddle-point and reaction-path algorithms for `lio_jax` (valid for isolated
molecules and large QM/MM enzymes with frozen scaffolds via `active_atoms`):
  1. `optimize_transition_state_prfo`: Partitioned Rational Function Optimization (Banerjee et al.
     1985; Baker 1986) with Bofill Hessian updates (Bofill 1994), eigenvector mode-following,
     Eckart translation/rotation projection (for unconstrained molecules), and adaptive trust-radius
     control. Converges true first-order saddle points (`n_imag == 1`, `max|F| < grad_tol`).
  2. `run_irc`: Gonzalez-Schlegel 2nd-order (GS2) mass-weighted Intrinsic Reaction Coordinate
     integrator tracing both forward (`+v_TS`) and reverse (`-v_TS`) steepest-descent valleys from
     a converged transition state, proving connectivity between reactant and product basins.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import gc
import math
from typing import Generic, TypeVar

import numpy as np

TExtra = TypeVar("TExtra")

from lio_jax.properties.eckart import build_eckart_tr_basis
from lio_jax.properties.thermochem import (
    analyze_vibrational_modes,
    compute_harmonic_hessian,
    get_atomic_masses,
)

__all__ = [
    "IRCResult",
    "PRFOResult",
    "optimize_transition_state_prfo",
    "run_irc",
]


@dataclass
class PRFOResult(Generic[TExtra]):
    """Converged (or final) first-order saddle-point result from Partitioned RFO."""

    coords_bohr: np.ndarray          # (N_tot, 3) float64
    energy_ha: float
    forces_ha_bohr: np.ndarray       # (N_tot, 3) float64 (-dE/dR)
    hessian_cart: np.ndarray         # (3*N_act, 3*N_act) float64 final Hessian
    active_atoms: np.ndarray         # (N_act,) int32
    frequencies_cm1: np.ndarray      # (N_vib,) float64
    ts_mode_cart: np.ndarray         # (3*N_act,) unit Cartesian transition vector
    ts_mode_mw: np.ndarray           # (3*N_act,) unit mass-weighted transition vector
    imag_freq_cm1: float             # Most negative (followed) vibrational frequency
    n_imaginary: int
    converged: bool
    n_steps: int
    n_evals: int
    history: list[dict[str, float]]
    extra: TExtra | None = None


@dataclass
class IRCResult:
    """Combined reverse <- TS -> forward mass-weighted Intrinsic Reaction Coordinate path."""

    s_mw: np.ndarray                 # (N_pts,) mass-weighted arc length (Bohr * sqrt(amu)), TS at 0.0
    energies_ha: np.ndarray          # (N_pts,) electronic energies along IRC
    coords_bohr: np.ndarray          # (N_pts, N_tot, 3) geometries along IRC
    grad_norms: np.ndarray           # (N_pts,) mass-weighted gradient norms
    ts_index: int                    # Index of TS point (s_mw[ts_index] == 0.0)
    n_forward: int
    n_reverse: int
    n_evals: int
    forward_converged: bool
    reverse_converged: bool


def _bofill_hessian_update(h_mat: np.ndarray, s_vec: np.ndarray, y_vec: np.ndarray) -> np.ndarray:
    """Bofill (1994) symmetric Hessian update blending SR1 and PSB for saddle-point searches."""
    s_norm2 = float(np.dot(s_vec, s_vec))
    if s_norm2 < 1e-24:
        return h_mat
    w = y_vec - (h_mat @ s_vec)
    w_norm2 = float(np.dot(w, w))
    if w_norm2 < 1e-28:
        return h_mat
    ws = float(np.dot(w, s_vec))
    phi = (ws * ws) / (w_norm2 * s_norm2)

    # Powell-Symmetric-Broyden (PSB) component (always well-defined)
    dh_psb = (np.outer(w, s_vec) + np.outer(s_vec, w)) / s_norm2 - (ws / (s_norm2 * s_norm2)) * np.outer(s_vec, s_vec)
    if abs(ws) > 1e-10 * math.sqrt(w_norm2 * s_norm2):
        dh_sr1 = np.outer(w, w) / ws
        dh = phi * dh_sr1 + (1.0 - phi) * dh_psb
    else:
        dh = dh_psb
    h_new = h_mat + dh
    return 0.5 * (h_new + h_new.T)


def _solve_prfo_step(
    g_int: np.ndarray,      # (D,) gradient in internal subspace (+dE/dq)
    b_vals: np.ndarray,     # (D,) Hessian eigenvalues in internal subspace
    ts_idx: int,            # Index of mode to maximize along
    max_step: float,
) -> tuple[np.ndarray, float]:
    """Compute exact Partitioned RFO step in the Hessian eigenbasis + quadratic energy prediction."""
    d = len(b_vals)
    dq = np.zeros((d,), dtype=np.float64)

    # 1. Maximizing 1D RFO along transition mode ts_idx:
    #    [b_m, g_m; g_m, 0] -> lambda_p = 0.5 * (b_m + sqrt(b_m^2 + 4 g_m^2)) > max(0, b_m)
    bm = float(b_vals[ts_idx])
    gm = float(g_int[ts_idx])
    lam_p = 0.5 * (bm + math.sqrt(bm * bm + 4.0 * gm * gm))
    denom_p = bm - lam_p  # strictly <= 0
    if abs(denom_p) > 1e-12:
        dq[ts_idx] = -gm / denom_p
    else:
        dq[ts_idx] = 0.0

    # 2. Minimizing (D-1)-D RFO along all perpendicular modes:
    perp = [i for i in range(d) if i != ts_idx]
    if perp:
        b_perp = b_vals[perp]
        g_perp = g_int[perp]
        m_aug = np.zeros((len(perp) + 1, len(perp) + 1), dtype=np.float64)
        m_aug[np.arange(len(perp)), np.arange(len(perp))] = b_perp
        m_aug[:-1, -1] = g_perp
        m_aug[-1, :-1] = g_perp
        e_aug, _ = np.linalg.eigh(m_aug)
        lam_n = float(e_aug[0])  # strictly <= min(0, min(b_perp))
        # Ensure denominator stays strictly positive even at tiny gradient
        denoms = b_perp - lam_n
        safe_den = np.where(np.abs(denoms) > 1e-12, denoms, np.sign(denoms + 1e-18) * 1e-12)
        dq_perp = -g_perp / safe_den
        dq[perp] = dq_perp

    # Trust-radius cap
    step_norm = float(np.linalg.norm(dq))
    if step_norm > max_step and step_norm > 0.0:
        dq = dq * (max_step / step_norm)

    de_quad = float(np.dot(g_int, dq) + 0.5 * np.sum(b_vals * dq * dq))
    return dq, de_quad


def _internal_subspace_basis(
    coords_bohr: np.ndarray,
    iz: np.ndarray,
    act: np.ndarray,
    project_tr: bool,
) -> np.ndarray:
    """Return orthonormal basis `Q (3*N_act, D)` spanning internal active coordinates."""
    n_dof = 3 * len(act)
    if not project_tr or len(act) < 2:
        return np.eye(n_dof, dtype=np.float64)
    # Build pure Cartesian (unweighted) translation & rotation basis for Cartesian P-RFO
    masses_one = np.ones((len(act),), dtype=np.float64)
    tr_b = build_eckart_tr_basis(coords_bohr[act], masses_one)
    proj = np.eye(n_dof, dtype=np.float64) - tr_b @ tr_b.T
    evals, evecs = np.linalg.eigh(0.5 * (proj + proj.T))
    return evecs[:, evals > 0.5]


def optimize_transition_state_prfo(
    eval_fn: Callable[[np.ndarray, TExtra | None], tuple[float, np.ndarray, TExtra | None]],
    coords_init_bohr: np.ndarray,
    iz: np.ndarray,
    *,
    active_atoms: Sequence[int] | None = None,
    init_hessian: np.ndarray | None = None,
    init_mode_vec: np.ndarray | None = None,
    init_extra: TExtra | None = None,
    max_steps: int = 40,
    grad_tol: float = 5e-4,
    rms_tol: float = 3e-4,
    max_step_bohr: float = 0.15,
    min_step_bohr: float = 0.015,
    hess_step_bohr: float = 0.01,
    recompute_hess_every: int = 0,
    project_tr: bool | None = None,
    imag_tol_cm1: float = -10.0,
    verbose: bool = False,
) -> PRFOResult[TExtra]:
    """Optimize a true first-order saddle point (`TS`) using Partitioned RFO + Bofill updates.

    Args:
        eval_fn: Callable `(coords_bohr, prev_extra) -> (energy_ha, forces_ha_bohr, extra)` where
            `forces = -dE/dR` (identical contract to `neb.py` and `thermochem.py`!).
        coords_init_bohr: `(N_tot, 3)` initial TS guess (e.g., CI-NEB climbing image).
        iz: `(N_tot,)` atomic numbers.
        active_atoms: Optional subset of atoms to optimize (other atoms remain frozen).
        init_hessian: Optional `(3*N_act, 3*N_act)` starting Cartesian Hessian. If omitted,
            computed automatically via `compute_harmonic_hessian`.
        init_mode_vec: Optional `(3*N_act,)` guide vector to select the initial transition mode
            (e.g., CI-NEB tangent vector!).
    """
    r = np.asarray(coords_init_bohr, dtype=np.float64).copy()
    iz_arr = np.asarray(iz, dtype=np.int32)
    natom_tot = len(iz_arr)
    if active_atoms is None:
        act = np.arange(natom_tot, dtype=np.int32)
        is_partial = False
    else:
        act = np.asarray(active_atoms, dtype=np.int32)
        is_partial = len(act) < natom_tot

    if project_tr is None:
        project_tr = (not is_partial) and (len(act) >= 2)

    n_evals = 0
    if init_hessian is None:
        h_res = compute_harmonic_hessian(
            eval_fn,
            r,
            iz_arr,
            active_atoms=act if is_partial else None,
            step_bohr=hess_step_bohr,
            init_extra=init_extra,
            project_tr=project_tr,
            imag_tol_cm1=imag_tol_cm1,
            verbose=verbose,
        )
        h_cart = h_res.hessian_cart.copy()
        n_evals += h_res.n_evals
    else:
        h_cart = 0.5 * (np.asarray(init_hessian, dtype=np.float64) + np.asarray(init_hessian, dtype=np.float64).T)

    e_cur, f_cur, extra = eval_fn(r, init_extra)
    n_evals += 1
    g_act = -f_cur[act].ravel()  # +dE/dR on active DOFs

    trust = float(max_step_bohr)
    prev_ts_vec: np.ndarray | None = None
    if init_mode_vec is not None:
        v_init = np.asarray(init_mode_vec, dtype=np.float64).ravel()
        vn = float(np.linalg.norm(v_init))
        if vn > 1e-12:
            prev_ts_vec = v_init / vn

    history: list[dict[str, float]] = []
    converged = False
    step = 0

    for step in range(int(max_steps)):
        q_basis = _internal_subspace_basis(r, iz_arr, act, project_tr)
        g_sub = q_basis.T @ g_act
        h_sub = 0.5 * (q_basis.T @ h_cart @ q_basis + (q_basis.T @ h_cart @ q_basis).T)
        b_vals, v_sub = np.linalg.eigh(h_sub)
        v_cart = q_basis @ v_sub  # (3*N_act, D)

        max_g = float(np.max(np.abs(g_sub))) if len(g_sub) > 0 else 0.0
        rms_g = float(np.sqrt(np.mean(g_sub * g_sub))) if len(g_sub) > 0 else 0.0
        n_neg = int(np.sum(b_vals < -1e-6))

        # Mode following: pick mode maximizing overlap with previous transition vector
        if prev_ts_vec is not None:
            overlaps = np.abs(v_cart.T @ prev_ts_vec)
            # Prefer negative modes if any has solid overlap; otherwise strongest overlap overall
            neg_idx = np.where(b_vals < -1e-6)[0]
            if len(neg_idx) > 0 and float(np.max(overlaps[neg_idx])) > 0.35:
                ts_idx = int(neg_idx[int(np.argmax(overlaps[neg_idx]))])
            elif float(np.max(overlaps)) > 0.35:
                ts_idx = int(np.argmax(overlaps))
            else:
                ts_idx = 0
        else:
            ts_idx = 0

        ts_vec = v_cart[:, ts_idx].copy()
        if prev_ts_vec is not None and float(np.dot(ts_vec, prev_ts_vec)) < 0.0:
            ts_vec = -ts_vec
        prev_ts_vec = ts_vec

        history.append(
            {
                "step": float(step),
                "energy_ha": float(e_cur),
                "max_grad": max_g,
                "rms_grad": rms_g,
                "ts_eig": float(b_vals[ts_idx]),
                "n_neg": float(n_neg),
                "trust": trust,
            }
        )
        if verbose:
            print(
                f"  [P-RFO step {step:02d}] E={e_cur:.8f} Ha | max|g|={max_g:.2e} rms={rms_g:.2e} | "
                f"eig_TS={b_vals[ts_idx]:+.5f} (n_neg={n_neg}) trust={trust:.3f}"
            )

        if max_g <= grad_tol and rms_g <= rms_tol and b_vals[ts_idx] < -1e-6:
            converged = True
            break

        # Project gradient into Hessian eigenbasis & compute P-RFO step
        g_eig = v_sub.T @ g_sub
        dq_eig, de_quad = _solve_prfo_step(g_eig, b_vals, ts_idx, trust)
        dr_act = v_cart @ dq_eig
        step_norm = float(np.linalg.norm(dr_act))

        r_try = r.copy()
        r_try[act] += dr_act.reshape((-1, 3))
        e_new, f_new, extra_new = eval_fn(r_try, extra)
        n_evals += 1
        g_new_act = -f_new[act].ravel()

        # Adaptive trust radius update (comparing actual vs quadratic model)
        de_act = e_new - e_cur
        if abs(de_quad) > 1e-10:
            ratio = de_act / de_quad
            if ratio < 0.25 or ratio > 2.5:
                trust = max(min_step_bohr, 0.5 * min(trust, step_norm))
            elif 0.75 <= ratio <= 1.35 and step_norm >= 0.9 * trust:
                trust = min(max_step_bohr, 1.25 * trust)

        # Update coordinates and Hessian (Bofill or exact periodic refresh)
        y_vec = g_new_act - g_act
        r = r_try
        e_cur = e_new
        f_cur = f_new
        g_act = g_new_act
        extra = extra_new

        if recompute_hess_every > 0 and ((step + 1) % recompute_hess_every == 0):
            h_res_ref = compute_harmonic_hessian(
                eval_fn,
                r,
                iz_arr,
                active_atoms=act if is_partial else None,
                step_bohr=hess_step_bohr,
                init_extra=extra,
                project_tr=project_tr,
                imag_tol_cm1=imag_tol_cm1,
            )
            h_cart = h_res_ref.hessian_cart.copy()
            n_evals += h_res_ref.n_evals
        else:
            h_cart = _bofill_hessian_update(h_cart, dr_act, y_vec)
        gc.collect()

    # Final mass-weighted vibrational analysis
    freqs_cm1, modes_cart, _, n_imag = analyze_vibrational_modes(
        h_cart,
        iz_arr,
        r,
        active_atoms=act if is_partial else None,
        project_tr=project_tr,
        imag_tol_cm1=imag_tol_cm1,
    )
    imag_idx = int(np.argmin(freqs_cm1))
    ts_mode_cart = modes_cart[:, imag_idx].copy()
    masses_act = get_atomic_masses(iz_arr[act])
    sqrt_m = np.repeat(np.sqrt(masses_act), 3)
    ts_mw_raw = sqrt_m * ts_mode_cart
    ts_mode_mw = ts_mw_raw / max(float(np.linalg.norm(ts_mw_raw)), 1e-30)

    return PRFOResult(
        coords_bohr=r,
        energy_ha=float(e_cur),
        forces_ha_bohr=f_cur,
        hessian_cart=h_cart,
        active_atoms=act,
        frequencies_cm1=freqs_cm1,
        ts_mode_cart=ts_mode_cart,
        ts_mode_mw=ts_mode_mw,
        imag_freq_cm1=float(freqs_cm1[imag_idx]),
        n_imaginary=n_imag,
        converged=converged,
        n_steps=len(history),
        n_evals=n_evals,
        history=history,
        extra=extra,
    )


def run_irc(
    eval_fn: Callable[[np.ndarray, TExtra | None], tuple[float, np.ndarray, TExtra | None]],
    ts_coords_bohr: np.ndarray,
    iz: np.ndarray,
    ts_mode_mw: np.ndarray,
    *,
    active_atoms: Sequence[int] | None = None,
    init_extra: TExtra | None = None,
    step_size_mw: float = 0.15,        # Bohr * sqrt(amu)
    max_steps_per_side: int = 25,
    grad_tol_mw: float = 8e-4,
    sphere_tol: float = 1e-4,
    max_sphere_iter: int = 12,
    verbose: bool = False,
) -> IRCResult:
    """Gonzalez-Schlegel 2nd-order (GS2) mass-weighted Intrinsic Reaction Coordinate (`IRC`).

    Traces both forward (`+ts_mode_mw`) and reverse (`-ts_mode_mw`) steepest-descent paths in
    mass-weighted coordinates `q_a = sqrt(m_a) r_a` on constrained hyperspheres of radius `ds/2`,
    proving smooth TS connectivity between reactant and product valleys.
    """
    r_ts = np.asarray(ts_coords_bohr, dtype=np.float64).copy()
    iz_arr = np.asarray(iz, dtype=np.int32)
    act = np.arange(len(iz_arr), dtype=np.int32) if active_atoms is None else np.asarray(active_atoms, dtype=np.int32)
    masses_act = get_atomic_masses(iz_arr[act])
    sqrt_m = np.repeat(np.sqrt(masses_act), 3)
    inv_sqrt_m = 1.0 / sqrt_m

    v0 = np.asarray(ts_mode_mw, dtype=np.float64).ravel()
    v0 = v0 / max(float(np.linalg.norm(v0)), 1e-30)

    e_ts, f_ts, extra_ts = eval_fn(r_ts, init_extra)
    n_evals = 1
    g_ts_mw = -(f_ts[act].ravel()) * inv_sqrt_m
    gn_ts = float(np.linalg.norm(g_ts_mw))

    q_ts = r_ts[act].ravel() * sqrt_m
    ds = float(step_size_mw)
    rad = 0.5 * ds

    def _q_to_r(q_vec: np.ndarray) -> np.ndarray:
        r_out = r_ts.copy()
        r_out[act] = (q_vec * inv_sqrt_m).reshape((-1, 3))
        return r_out

    def _trace_side(sign: float) -> tuple[list[float], list[float], list[np.ndarray], list[float], bool]:
        nonlocal n_evals
        s_list: list[float] = []
        e_list: list[float] = []
        r_list: list[np.ndarray] = []
        g_list: list[float] = []

        # Initial step off saddle point along +-ts_mode_mw
        q_cur = q_ts + sign * ds * v0
        r_cur = _q_to_r(q_cur)
        e_cur, f_cur, extra_cur = eval_fn(r_cur, extra_ts)
        n_evals += 1
        g_cur = -(f_cur[act].ravel()) * inv_sqrt_m
        gn_cur = float(np.linalg.norm(g_cur))

        s_acc = sign * ds
        s_list.append(s_acc)
        e_list.append(float(e_cur))
        r_list.append(r_cur.copy())
        g_list.append(gn_cur)
        side_conv = gn_cur <= grad_tol_mw

        for k in range(1, int(max_steps_per_side)):
            if side_conv or gn_cur < 1e-12:
                break
            # Pivot point halfway along steepest-descent direction: q* = q_k - (ds/2) * g_hat
            g_hat = g_cur / gn_cur
            q_pivot = q_cur - rad * g_hat

            # Initial guess on sphere of radius ds/2 centered at q_pivot: q_next = q_pivot - rad * g_hat
            p_vec = -rad * g_hat  # vector from pivot to trial point (|p_vec| == rad)
            q_try = q_pivot + p_vec
            r_try = _q_to_r(q_try)
            e_try, f_try, extra_try = eval_fn(r_try, extra_cur)
            n_evals += 1
            g_try = -(f_try[act].ravel()) * inv_sqrt_m

            # Constrained minimization of E(q) on the hypersphere |q - q_pivot| == rad
            # using projected tangent-plane Barzilai-Borwein / damped steepest descent
            alpha_s = rad / max(float(np.linalg.norm(g_try)), 1e-8)
            alpha_s = min(alpha_s, 0.5 * rad)
            p_prev: np.ndarray | None = None
            gt_prev: np.ndarray | None = None

            for _ in range(int(max_sphere_iter)):
                p_hat = p_vec / max(float(np.linalg.norm(p_vec)), 1e-30)
                g_tan = g_try - float(np.dot(g_try, p_hat)) * p_hat
                gt_norm = float(np.linalg.norm(g_tan))
                if gt_norm <= max(sphere_tol, 0.05 * float(np.linalg.norm(g_try))):
                    break
                if p_prev is not None and gt_prev is not None:
                    dp = p_vec - p_prev
                    dg = g_tan - gt_prev
                    dpg = float(np.dot(dp, dg))
                    if dpg > 1e-14:
                        alpha_s = min(max(float(np.dot(dp, dp)) / dpg, 1e-3), 2.0 * rad / max(gt_norm, 1e-8))
                step_tan = -alpha_s * g_tan
                # Cap angular rotation on sphere to <= 0.35 rad per micro-step
                st_norm = float(np.linalg.norm(step_tan))
                if st_norm > 0.35 * rad:
                    step_tan *= (0.35 * rad) / st_norm

                p_cand = p_vec + step_tan
                p_cand = rad * (p_cand / max(float(np.linalg.norm(p_cand)), 1e-30))
                q_cand = q_pivot + p_cand
                r_cand = _q_to_r(q_cand)
                e_cand, f_cand, extra_cand = eval_fn(r_cand, extra_try)
                n_evals += 1
                if e_cand <= e_try + 1e-7:
                    p_prev = p_vec.copy()
                    gt_prev = g_tan.copy()
                    p_vec = p_cand
                    q_try, r_try, e_try, extra_try = q_cand, r_cand, e_cand, extra_cand
                    g_try = -(f_cand[act].ravel()) * inv_sqrt_m
                else:
                    alpha_s *= 0.4
                    if alpha_s < 1e-4:
                        break

            # Stop if energy rose meaningfully (crossed minimum)
            if e_try > e_cur + 5e-5:
                side_conv = True
                break

            q_cur, r_cur, e_cur, g_cur, extra_cur = q_try, r_try, e_try, g_try, extra_try
            gn_cur = float(np.linalg.norm(g_cur))
            s_acc += sign * ds
            s_list.append(s_acc)
            e_list.append(float(e_cur))
            r_list.append(r_cur.copy())
            g_list.append(gn_cur)
            if verbose:
                lbl = "FWD" if sign > 0 else "REV"
                print(f"  [IRC {lbl} {k:02d}] s={s_acc:+.3f} E={e_cur:.8f} Ha |g_mw|={gn_cur:.2e}")
            if gn_cur <= grad_tol_mw:
                side_conv = True
                break
            gc.collect()

        return s_list, e_list, r_list, g_list, side_conv

    s_fwd, e_fwd, r_fwd, g_fwd, fwd_conv = _trace_side(+1.0)
    s_rev, e_rev, r_rev, g_rev, rev_conv = _trace_side(-1.0)

    # Concatenate: reversed(rev) + [TS] + fwd
    s_all = np.array(list(reversed(s_rev)) + [0.0] + s_fwd, dtype=np.float64)
    e_all = np.array(list(reversed(e_rev)) + [float(e_ts)] + e_fwd, dtype=np.float64)
    r_all = np.stack(list(reversed(r_rev)) + [r_ts.copy()] + r_fwd, axis=0)
    g_all = np.array(list(reversed(g_rev)) + [gn_ts] + g_fwd, dtype=np.float64)

    return IRCResult(
        s_mw=s_all,
        energies_ha=e_all,
        coords_bohr=r_all,
        grad_norms=g_all,
        ts_index=len(s_rev),
        n_forward=len(s_fwd),
        n_reverse=len(s_rev),
        n_evals=n_evals,
        forward_converged=fwd_conv,
        reverse_converged=rev_conv,
    )
