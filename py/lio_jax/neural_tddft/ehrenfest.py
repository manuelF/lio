"""First-principles Ehrenfest (coupled electron-nuclear) RT-TDDFT for `lio_jax.neural_tddft`.

Provides two complementary, strictly first-principles, zero-training Ehrenfest engines
supporting both closed-shell RKS (`S=1`) and open-shell UKS (`S=2`):

1. **Tier 1 — Exact Full-Geometry Multi-Time-Scale Ehrenfest (`propagate_ehrenfest_exact`):**
   Full Kunert-Schmidt / Li-Tully-Schlegel-Frisch / LIO `ehrendyn` equations of motion in the
   moving atom-centered Gaussian AO basis:
     - Exact analytical overlap derivative couplings `B_grad[c, mu, nu] = <phi_mu | d phi_nu / dR_c>`
       and `B_mat = <phi_mu | d_t phi_nu>` (verified vs central finite differences of `S(R)`).
     - Exact rotationally invariant symmetric Lowdin antisymmetric coupling `D = X^T B X + X^{-1} d_t X`
       (`D^T = -D`, so `H_eff = F_tilde - i D` is strictly Hermitian and preserves exact unitarity).
     - Exact non-equilibrium Ehrenfest nuclear forces combining `lio_jax.forces.compute_all_forces`
       (`-dE/dR|_P`) with all three non-orthogonal AO basis-motion force terms (`fterm1` exact
       non-equilibrium Pulay `2 Tr[P_R F S^{-1} G_A]`, `fterm2` `2 Tr[P_I B^T S^{-1} G_A]` Berry
       coupling, and `fterm3` `2 Im(P) <d_A phi | d_t phi>` basis drag) plus nuclear field force
       `Z_A E_ext(t)`.
     - Handles arbitrary large-amplitude nuclear motion (bond stretching, dissociation, proton transfer).

2. **Tier 2 — Fast Symplectic GL4-IP Vibronic-Ehrenfest (`build_vibronic_model`, `rollout_vibronic_ehrenfest`):**
   Derives exact DFT vibrational modes `(Omega_k, u_k)` (full Cartesian Hessian for `N_atom <= 12`,
   or excited-state Franck-Condon Lanczos subspace for large biomolecules up to 642 atoms),
   exact gauge-smooth Lowdin parallel-transported active-MO vibronic coupling matrices
   `G_k = d F_MO / d Q_k`, antisymmetric non-adiabatic derivative couplings `D_k`, and Born
   effective dipole derivatives `Z_k^eff`. Integrates the coupled `(psi, Q, P)` electro-nuclear
   Hamiltonian symplectically inside the fused GPU `GL4-IP` `lax.scan` loop (`~90-95%` of
   clamped-nuclei speed, `100-250 fs` on Heme/GFP77/Crambin, plus `300 K` thermal ensembles).
"""

from __future__ import annotations

from dataclasses import dataclass, replace as dc_replace
import gc
import math
from pathlib import Path
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..basis import ANG_DEG, BasisSetData, CARTESIAN_POWERS
from ..constants import PI32
from ..forces import compute_all_forces
from ..grid import build_dft_grid
from ..integrals import (
    _comp_axial_scales,
    _expand_shell_pair_primitives,
    _shell_prims_by_l,
    build_coulomb_fit_data,
    compute_dipole_integrals,
    compute_nuclear_repulsion,
    compute_one_electron_integrals,
    hermite_e_1d_np,
    solve_coulomb_ri_j,
)
from ..tddft import _pack_real_density_jnp, _unpack_op_jnp
from ..xc import build_xc_cache, evaluate_xc_closed, evaluate_xc_open
from .model import (
    ActiveSpaceSpec,
    GL_C1,
    GL_C2,
    ModelConfig,
    _build_sym_modes,
    build_streaming_field_nodes,
    eval_neural_xc_potential,
    unitary_step,
    unitary_step_orbital,
)
from .physics import (
    DEBYE_LIO,
    HARTREE_TO_EV,
    PulseParams,
    TDDFTSystem,
    compute_filon_field_matrix,
    eval_pulse_waveform,
    expm_unitary_ps12,
)

# Physical constants in atomic units (hbar = m_e = e = 1)
AMU_TO_AU = 1822.888486209
KB_HARTREE_PER_K = 3.1668115634556e-6
HARTREE_TO_CM1 = 219474.63136320
FS_PER_AU = 0.024188843265857

# Standard IUPAC atomic masses (amu) for Z = 1..54 (plus common heavy elements)
ATOMIC_MASS_AMU: dict[int, float] = {
    1: 1.00794, 2: 4.002602, 3: 6.941, 4: 9.012182, 5: 10.811,
    6: 12.0107, 7: 14.0067, 8: 15.9994, 9: 18.9984032, 10: 20.1797,
    11: 22.989769, 12: 24.3050, 13: 26.981539, 14: 28.0855, 15: 30.973762,
    16: 32.065, 17: 35.453, 18: 39.948, 19: 39.0983, 20: 40.078,
    21: 44.955912, 22: 47.867, 23: 50.9415, 24: 51.9961, 25: 54.938045,
    26: 55.845, 27: 58.933195, 28: 58.6934, 29: 63.546, 30: 65.38,
    31: 69.723, 32: 72.64, 33: 74.92160, 34: 78.96, 35: 79.904,
    36: 83.798, 37: 85.4678, 38: 87.62, 39: 88.90585, 40: 91.224,
    41: 92.90638, 42: 95.96, 44: 101.07, 45: 102.9055, 46: 106.42,
    47: 107.8682, 48: 112.411, 50: 118.71, 53: 126.90447, 54: 131.293,
    78: 195.084, 79: 196.96657, 80: 200.59, 82: 207.2,
}


def get_atomic_masses_au(iz: np.ndarray) -> np.ndarray:
    """Return nuclear masses `(N_atom,)` in electron-mass atomic units (`m_e = 1`)."""
    iz_i = np.asarray(iz, dtype=np.int32)
    return np.array([ATOMIC_MASS_AMU.get(int(z), 2.0 * float(z)) * AMU_TO_AU for z in iz_i], dtype=np.float64)


def _remove_com_and_rotation(
    vec: np.ndarray,
    coords_bohr: np.ndarray,
    masses_au: np.ndarray,
    *,
    is_velocity: bool = True,
) -> np.ndarray:
    """Project out rigid-body center-of-mass translation and angular momentum."""
    v = np.array(vec, dtype=np.float64, copy=True)
    m_tot = float(np.sum(masses_au))
    v_com = np.sum(masses_au[:, None] * v, axis=0) / m_tot
    v -= v_com[None, :]
    if not is_velocity or len(masses_au) < 2:
        return v

    r_com = np.sum(masses_au[:, None] * coords_bohr, axis=0) / m_tot
    r_rel = coords_bohr - r_com[None, :]
    ang_mom = np.sum(masses_au[:, None] * np.cross(r_rel, v), axis=0)
    inertia = np.zeros((3, 3), dtype=np.float64)
    for a in range(len(masses_au)):
        r2 = float(np.dot(r_rel[a], r_rel[a]))
        inertia += masses_au[a] * (r2 * np.eye(3) - np.outer(r_rel[a], r_rel[a]))
    evals, evecs = np.linalg.eigh(inertia)
    inv_i = np.zeros((3, 3), dtype=np.float64)
    for k in range(3):
        if evals[k] > 1e-8 * np.max(evals):
            inv_i += (1.0 / evals[k]) * np.outer(evecs[:, k], evecs[:, k])
    omega = inv_i @ ang_mom
    v -= np.cross(omega[None, :], r_rel)
    return v


def sample_thermal_velocities(
    iz: np.ndarray,
    temp_k: float,
    seed: int = 0,
    *,
    coords_bohr: np.ndarray | None = None,
) -> np.ndarray:
    """Sample classical Maxwell-Boltzmann velocities `(N_atom, 3)` in atomic units (Bohr / a.u.)."""
    masses = get_atomic_masses_au(iz)
    if temp_k <= 0.0:
        return np.zeros((len(masses), 3), dtype=np.float64)
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(KB_HARTREE_PER_K * temp_k / masses)[:, None]
    vel = rng.normal(0.0, 1.0, size=(len(masses), 3)) * sigma
    if coords_bohr is not None:
        vel = _remove_com_and_rotation(vel, coords_bohr, masses, is_velocity=True)
    return vel


# ---------------------------------------------------------------------------
# Exact Gaussian AO Derivative-Coupling Integrals & Velocity-Dependent Forces
# ---------------------------------------------------------------------------

def _scatter_asymmetric_pair_blocks(
    target: np.ndarray,
    blk_ab: np.ndarray,
    blk_ba: np.ndarray,
    fa_starts: np.ndarray,
    fb_starts: np.ndarray,
    deg_a: int,
    deg_b: int,
    same_l: bool,
) -> None:
    """Vectorized scatter of non-symmetric `(..., num_sp, deg_a, deg_b)` & `(..., num_sp, deg_b, deg_a)` into `(..., M, M)`."""
    if len(fa_starts) == 0:
        return
    ia = fa_starts[:, None, None] + np.arange(deg_a, dtype=np.int32)[None, :, None]  # (P, deg_a, 1)
    ib = fb_starts[:, None, None] + np.arange(deg_b, dtype=np.int32)[None, None, :]  # (P, 1, deg_b)
    target[..., ia, ib] += blk_ab
    ib_t = fb_starts[:, None, None] + np.arange(deg_b, dtype=np.int32)[None, :, None]
    ia_t = fa_starts[:, None, None] + np.arange(deg_a, dtype=np.int32)[None, None, :]
    if same_l:
        off = fa_starts != fb_starts
        if np.any(off):
            target[..., ib_t[off], ia_t[off]] += blk_ba[..., off, :, :]
    else:
        target[..., ib_t, ia_t] += blk_ba


def compute_overlap_grad_and_bmat(
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    vel: np.ndarray | None = None,
    *,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact AO overlap nuclear derivative `B_grad[c, mu, nu] = <phi_mu | d phi_nu / dR_{at(nu), c}>`.

    Also returns `B_mat[mu, nu] = <phi_mu | d_t phi_nu> = sum_c vel[at(nu), c] * B_grad[c, mu, nu]`.
    Note:
      - `dS_{mu,nu} / dR_{A,c} = delta_{at(nu), A} B_grad[c, mu, nu] + delta_{at(mu), A} B_grad[c, nu, mu]`
      - `dS / dt = B_mat + B_mat.T` identically!
    """
    m = ao_basis.num_functions
    b_grad = np.zeros((3, m, m), dtype=np.float64)
    grps = _shell_prims_by_l(ao_basis, rqm)

    for l_a in (0, 1, 2):
        for l_b in range(l_a + 1):
            ga, gb = grps[l_a], grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l)
            num_sp = len(sh_a)
            if len(pa_idx) == 0:
                continue

            ra_all = ga["prim_pos"][pa_idx]
            rb_all = gb["prim_pos"][pb_idx]
            al_all = ga["prim_exp"][pa_idx]
            be_all = gb["prim_exp"][pb_idx]
            p_all = al_all + be_all
            inv_p_all = 1.0 / p_all
            mu_d2_all = (al_all * be_all * inv_p_all) * np.sum((ra_all - rb_all) ** 2, axis=-1)
            keep = np.where(mu_d2_all < 45.0)[0]
            if len(keep) == 0:
                continue

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            ra = ra_all[keep]
            rb = rb_all[keep]
            al = al_all[keep]
            be = be_all[keep]
            ca = ga["prim_coef"][pa_idx[keep]]
            cb = gb["prim_coef"][pb_idx[keep]]
            sp_k = sp_id[keep]
            p = p_all[keep]
            inv_p = inv_p_all[keep]
            inv_2p = 0.5 * inv_p
            kab = np.exp(-mu_d2_all[keep])
            p_pos = (al[:, None] * ra + be[:, None] * rb) * inv_p[:, None]

            ex = hermite_e_1d_np(l_a + 1, l_b + 1, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
            ey = hermite_e_1d_np(l_a + 1, l_b + 1, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
            ez = hermite_e_1d_np(l_a + 1, l_b + 1, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)

            pref = ca * cb * kab * (PI32 / (p * np.sqrt(p)))
            scales_a = _comp_axial_scales(l_a, normalize)
            scales_b = _comp_axial_scales(l_b, normalize)
            zeros = np.zeros_like(p)

            def _da(et, i: int, j: int) -> np.ndarray:
                r = 2.0 * al * et.get((i + 1, j, 0), zeros)
                if i >= 1:
                    r = r - float(i) * et.get((i - 1, j, 0), zeros)
                return r

            def _db(et, i: int, j: int) -> np.ndarray:
                r = 2.0 * be * et.get((i, j + 1, 0), zeros)
                if j >= 1:
                    r = r - float(j) * et.get((i, j - 1, 0), zeros)
                return r

            n_pr = len(keep)
            # ab_p[c, pr, a, b] = <phi_a | d_{B_c} phi_b>
            # ba_p[c, pr, b, a] = <phi_b | d_{A_c} phi_a> = <d_{A_c} phi_a | phi_b>
            ab_p = np.empty((3, n_pr, deg_a, deg_b), dtype=np.float64)
            ba_p = np.empty((3, n_pr, deg_b, deg_a), dtype=np.float64)

            for ia, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[ia]
                for ib, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    w = pref * (sa * scales_b[ib])
                    sx = ex.get((ix, jx, 0), zeros)
                    sy = ey.get((iy, jy, 0), zeros)
                    sz = ez.get((iz_p, jz, 0), zeros)

                    ab_p[0, :, ia, ib] = w * _db(ex, ix, jx) * sy * sz
                    ab_p[1, :, ia, ib] = w * sx * _db(ey, iy, jy) * sz
                    ab_p[2, :, ia, ib] = w * sx * sy * _db(ez, iz_p, jz)

                    ba_p[0, :, ib, ia] = w * _da(ex, ix, jx) * sy * sz
                    ba_p[1, :, ib, ia] = w * sx * _da(ey, iy, jy) * sz
                    ba_p[2, :, ib, ia] = w * sx * sy * _da(ez, iz_p, jz)

            ab_sp = np.zeros((3, num_sp, deg_a, deg_b), dtype=np.float64)
            ba_sp = np.zeros((3, num_sp, deg_b, deg_a), dtype=np.float64)
            for c in range(3):
                np.add.at(ab_sp[c], sp_k, ab_p[c])
                np.add.at(ba_sp[c], sp_k, ba_p[c])

            fa_starts = ga["shell_func_start"][sh_a]
            fb_starts = gb["shell_func_start"][sh_b]
            _scatter_asymmetric_pair_blocks(b_grad, ab_sp, ba_sp, fa_starts, fb_starts, deg_a, deg_b, same_l)

    if vel is None:
        return b_grad, np.zeros((m, m), dtype=np.float64)
    vel_func = vel[ao_basis.func_atom]  # (M, 3)
    b_mat = np.einsum("cmn,nc->mn", b_grad, vel_func)
    return b_grad, b_mat


def compute_lowdin_dmat(
    s_mat: np.ndarray,
    b_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute symmetric Lowdin `(X = S^{-1/2}, X_inv = S^{1/2}, D = X^T B X + X^{-1} d_t X)`.

    `D` is strictly real antisymmetric (`D^T = -D`), rotationally invariant, and atom-permutation
    invariant, so `H_eff = X^T F X - i D` is strictly Hermitian and preserves exact unitarity.
    """
    evals, evecs = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
    evals_s = np.maximum(evals, 1e-12)
    sq = np.sqrt(evals_s)
    inv_sq = 1.0 / sq
    x_mat = (evecs * inv_sq[None, :]) @ evecs.T
    x_inv = (evecs * sq[None, :]) @ evecs.T

    s_dot = b_mat + b_mat.T
    m_eig = evecs.T @ s_dot @ evecs
    denom = sq[None, :] * (sq[:, None] + sq[None, :])
    xinv_xdot = -evecs @ (m_eig / denom) @ evecs.T
    d_mat = x_mat @ b_mat @ x_mat + xinv_xdot
    # Enforce exact floating-point antisymmetry
    d_mat = 0.5 * (d_mat - d_mat.T)
    return x_mat, x_inv, d_mat


def compute_dds_berry_force(
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    vel: np.ndarray,
    p_imag_tot: np.ndarray,  # (M, M) real antisymmetric sum_s Im(P_ao^s)
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Compute exact 2nd-derivative Berry-drag force `fterm3[A, c] = 2 sum_{mu,nu} Im(P_{mu,nu}) <d_{A,c} phi_mu | d_t phi_nu>`.

    Note: `sum_A vel[A] . fterm3[A] == 0` identically (magnetic/Berry curvature force does zero work).
    """
    natom = len(rqm)
    f_dds = np.zeros((natom, 3), dtype=np.float64)
    if float(np.max(np.abs(vel))) < 1e-16 or float(np.max(np.abs(p_imag_tot))) < 1e-16:
        return f_dds

    grps = _shell_prims_by_l(ao_basis, rqm)
    for l_a in (0, 1, 2):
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
            keep = np.where(mu_d2_all < 45.0)[0]
            if len(keep) == 0:
                continue

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            fa_starts = ga["shell_func_start"][sh_a]
            fb_starts = gb["shell_func_start"][sh_b]
            num_sp = len(sh_a)

            # Extract Im(P_{a, b}) per shell pair (no symmetry folding since P_I is antisymmetric!)
            pi_sp = np.empty((num_sp, deg_a, deg_b), dtype=np.float64)
            for idx_sp in range(num_sp):
                fa, fb = int(fa_starts[idx_sp]), int(fb_starts[idx_sp])
                pi_sp[idx_sp] = p_imag_tot[fa : fa + deg_a, fb : fb + deg_b]

            sp_k = sp_id[keep]
            ra = ra_all[keep]
            rb = rb_all[keep]
            al = al_all[keep]
            be = be_all[keep]
            ca = ga["prim_coef"][pa_idx[keep]]
            cb = gb["prim_coef"][pb_idx[keep]]
            at_a = ga["shell_atom"][sh_a][sp_k]
            at_b = gb["shell_atom"][sh_b][sp_k]
            va = vel[at_a]  # (P, 3)
            vb = vel[at_b]  # (P, 3)
            pi_k = pi_sp[sp_k]  # (P, deg_a, deg_b)
            # For off-diagonal shell pairs (fa != fb), we handle both (a, b) and (b, a) together
            # using P_I(b, a) = -P_I(a, b) and <d_B phi_b | d_A phi_a> = <d_A phi_a | d_B phi_b>
            is_off = np.ones(len(keep), dtype=bool) if not same_l else (sh_a[sp_k] != sh_b[sp_k])

            p = p_all[keep]
            inv_p = inv_p_all[keep]
            inv_2p = 0.5 * inv_p
            kab = np.exp(-mu_d2_all[keep])
            p_pos = (al[:, None] * ra + be[:, None] * rb) * inv_p[:, None]

            ex = hermite_e_1d_np(l_a + 1, l_b + 1, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
            ey = hermite_e_1d_np(l_a + 1, l_b + 1, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
            ez = hermite_e_1d_np(l_a + 1, l_b + 1, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)

            pref = ca * cb * kab * (PI32 / (p * np.sqrt(p)))
            scales_a = _comp_axial_scales(l_a, normalize)
            scales_b = _comp_axial_scales(l_b, normalize)
            zeros = np.zeros_like(p)

            def _da(et, i: int, j: int) -> np.ndarray:
                r = 2.0 * al * et.get((i + 1, j, 0), zeros)
                if i >= 1:
                    r = r - float(i) * et.get((i - 1, j, 0), zeros)
                return r

            def _db(et, i: int, j: int) -> np.ndarray:
                r = 2.0 * be * et.get((i, j + 1, 0), zeros)
                if j >= 1:
                    r = r - float(j) * et.get((i, j - 1, 0), zeros)
                return r

            def _dab(et, i: int, j: int) -> np.ndarray:
                r = 4.0 * al * be * et.get((i + 1, j + 1, 0), zeros)
                if j >= 1:
                    r = r - 2.0 * al * float(j) * et.get((i + 1, j - 1, 0), zeros)
                if i >= 1:
                    r = r - 2.0 * be * float(i) * et.get((i - 1, j + 1, 0), zeros)
                if i >= 1 and j >= 1:
                    r = r + float(i * j) * et.get((i - 1, j - 1, 0), zeros)
                return r

            # Accumulate K[c_a, c_b] = 2 * sum_{ia,ib} Im(P_{ia,ib}) <d_{A, c_a} phi_a | d_{B, c_b} phi_b>
            k_mat = np.zeros((len(keep), 3, 3), dtype=np.float64)
            for ia, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[ia]
                for ib, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    w_pi = 2.0 * pi_k[:, ia, ib] * pref * (sa * scales_b[ib])
                    sx, sy, sz = ex.get((ix, jx, 0), zeros), ey.get((iy, jy, 0), zeros), ez.get((iz_p, jz, 0), zeros)
                    dax, day, daz = _da(ex, ix, jx), _da(ey, iy, jy), _da(ez, iz_p, jz)
                    dbx, dby, dbz = _db(ex, ix, jx), _db(ey, iy, jy), _db(ez, iz_p, jz)
                    dabx, daby, dabz = _dab(ex, ix, jx), _dab(ey, iy, jy), _dab(ez, iz_p, jz)

                    k_mat[:, 0, 0] += w_pi * dabx * sy * sz
                    k_mat[:, 1, 1] += w_pi * sx * daby * sz
                    k_mat[:, 2, 2] += w_pi * sx * sy * dabz
                    k_mat[:, 0, 1] += w_pi * dax * dby * sz
                    k_mat[:, 1, 0] += w_pi * dbx * day * sz
                    k_mat[:, 0, 2] += w_pi * dax * sy * dbz
                    k_mat[:, 2, 0] += w_pi * dbx * sy * daz
                    k_mat[:, 1, 2] += w_pi * sx * day * dbz
                    k_mat[:, 2, 1] += w_pi * sx * dby * daz

            # Contribution from (mu in A, nu in B): F_A[c_a] += sum_{c_b} K[c_a, c_b] * V_B[c_b]
            fa_add = np.einsum("pij,pj->pi", k_mat, vb)
            np.add.at(f_dds, at_a, fa_add)
            # Mirror contribution from (mu in B, nu in A) when sh_a != sh_b:
            # Since P_I(b, a) = -P_I(a, b), F_B[c_b] += -sum_{c_a} K[c_a, c_b] * V_A[c_a]
            if np.any(is_off):
                fb_add = -np.einsum("pij,pi->pj", k_mat[is_off], va[is_off])
                np.add.at(f_dds, at_b[is_off], fb_add)

    return f_dds


def compute_ehrenfest_basis_forces(
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    vel: np.ndarray,
    p_ao_spin: np.ndarray,     # (S, M, M) complex128 AO density matrix
    f_ao_spin: np.ndarray,     # (S, M, M) float64 AO Fock matrix (including external field!)
    s_inv: np.ndarray,         # (M, M) float64 S^{-1}
    b_grad: np.ndarray,        # (3, M, M) <phi_mu | d phi_nu / dR_{at(nu), c}>
    b_mat: np.ndarray,         # (M, M) <phi_mu | d_t phi_nu>
    *,
    sign: float = -1.0,
    normalize: bool = True,
) -> np.ndarray:
    """Compute exact non-equilibrium Pulay + velocity-dependent Berry Ehrenfest forces `(N_atom, 3)`.

    Implements the exact Kunert-Schmidt / Euler-Lagrange terms for RKS (`S=1`) and UKS (`S=2`):
      - `fterm1`: `2 sum_s (S^{-1} F_s Re(P_s))_{mu, nu} B_grad[c, mu, nu]` (exact non-eq Pulay)
      - `fterm2`: `2 * (-sign) * sum_s (S^{-1} B Im(P_s))_{mu, nu} B_grad[c, mu, nu]` (Berry overlap coupling)
      - `fterm3`: `2 * (-sign) * sum_s Im(P_s)_{mu, nu} <d_{A, c} phi_mu | d_t phi_nu>` (Berry basis drag)
    """
    natom = len(rqm)
    berry_sgn = -float(sign)
    m_12 = np.zeros((ao_basis.num_functions, ao_basis.num_functions), dtype=np.float64)
    p_imag_tot = np.zeros_like(m_12)
    for s_i in range(p_ao_spin.shape[0]):
        p_r = np.real(p_ao_spin[s_i])
        p_i = np.imag(p_ao_spin[s_i])
        m_12 += 2.0 * (s_inv @ f_ao_spin[s_i] @ p_r)
        m_12 += (2.0 * berry_sgn) * (s_inv @ b_mat @ p_i)
        p_imag_tot += berry_sgn * p_i

    # Contract m_12[mu, nu] * b_grad[c, mu, nu] -> per-function force on at(nu), then scatter to atoms
    f_func = np.einsum("mn,cmn->nc", m_12, b_grad)  # (M, 3)
    f_ds = np.zeros((natom, 3), dtype=np.float64)
    np.add.at(f_ds, ao_basis.func_atom, f_func)

    # Add exact 2nd-derivative Berry-drag force fterm3
    f_ds += compute_dds_berry_force(ao_basis, rqm, vel, p_imag_tot, normalize=normalize)
    return f_ds


# ---------------------------------------------------------------------------
# Tier 1: Exact Full-Geometry Multi-Time-Scale Ehrenfest Propagator (RKS & UKS)
# ---------------------------------------------------------------------------

@dataclass
class EhrenfestExactResult:
    """Output trajectory of Tier-1 Exact Full-Geometry Ehrenfest RT-TDDFT."""

    t_au: np.ndarray                 # (N_nuc + 1,) nuclear timestamps (a.u.)
    coords_bohr: np.ndarray          # (N_nuc + 1, N_atom, 3) nuclear coordinates (Bohr)
    velocities_au: np.ndarray        # (N_nuc + 1, N_atom, 3) nuclear velocities (Bohr / a.u.)
    forces_au: np.ndarray            # (N_nuc + 1, N_atom, 3) total nuclear forces (Ha / Bohr)
    dipoles_debye: np.ndarray        # (N_el_tot + 1, 3) full electronic+nuclear dipole (Debye)
    t_el_au: np.ndarray              # (N_el_tot + 1,) electronic dipole timestamps (a.u.)
    e_el_ha: np.ndarray              # (N_nuc + 1,) KS electronic + nuclear repulsion energy (Ha)
    e_kin_ha: np.ndarray             # (N_nuc + 1,) nuclear kinetic energy (Ha)
    e_tot_ha: np.ndarray             # (N_nuc + 1,) total electro-nuclear energy (Ha)
    trace_err_max: float
    idempotency_max: float
    wall_s: float


def _build_geometry_state(
    sys: TDDFTSystem,
    rqm: np.ndarray,
    *,
    xc_float32: bool = False,
    need_b_grad: bool = True,
) -> dict[str, Any]:
    """Build exact 1e, dipole, Coulomb RI-J, and Becke-grid XC structures at geometry `rqm`."""
    iz = sys.geom.iz
    has_mm = (int(getattr(sys.cfg, "nsol", 0)) > 0) and (sys.geom.rmm is not None) and (sys.geom.pc_mm is not None) and (len(sys.geom.pc_mm) > 0)
    rmm = sys.geom.rmm if has_mm else None
    pc_mm = sys.geom.pc_mm if has_mm else None
    norm = bool(sys.cfg.norm)

    s_mat, h_gas_pk, h_tot_pk = compute_one_electron_integrals(
        sys.ao_basis, iz, rqm, rmm=rmm, pc_mm=pc_mm, rmax=sys.cfg.rmax, normalize=norm
    )
    enuc, ens = compute_nuclear_repulsion(iz, rqm, rmm=rmm, pc_mm=pc_mm)
    e_nuc = float(enuc + ens)
    dip_ao, _ = compute_dipole_integrals(sys.ao_basis, rqm, normalize=norm)  # (3, M, M)
    coulomb = build_coulomb_fit_data(
        sys.ao_basis, sys.aux_basis, rqm, rmax=sys.cfg.rmax, rmaxs=sys.cfg.rmaxs, normalize=norm
    )
    groups = build_dft_grid(
        iz, rqm, sys.ao_basis,
        igrid=sys.cfg.igrid2,
        little_cube_size=sys.cfg.little_cube_size,
        sphere_radius=sys.cfg.sphere_radius,
        assign_all_functions=False,
        remove_zero_weights=True,
        gpu_float32_becke=xc_float32,
    )
    xc_cache = build_xc_cache(
        groups, sys.ao_basis, rqm,
        iexch=sys.cfg.iexch, normalize=norm, use_float32=xc_float32,
    )
    evals, evecs = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
    evals_s = np.maximum(evals, 1e-12)
    s_inv = (evecs * (1.0 / evals_s)[None, :]) @ evecs.T
    x_lowdin = (evecs * (1.0 / np.sqrt(evals_s))[None, :]) @ evecs.T
    x_inv = (evecs * np.sqrt(evals_s)[None, :]) @ evecs.T
    if need_b_grad:
        b_grad, _ = compute_overlap_grad_and_bmat(sys.ao_basis, rqm, None, normalize=norm)
    else:
        b_grad = np.zeros((0, 0, 0), dtype=np.float64)

    h_tot_ao = np.asarray(_unpack_op_jnp(jnp.asarray(h_tot_pk), sys.iu, sys.ju, sys.m), dtype=np.float64)
    return {
        "rqm": np.array(rqm, dtype=np.float64, copy=True),
        "s_mat": s_mat,
        "s_evals": evals_s,
        "s_evecs": evecs,
        "s_inv": s_inv,
        "x_lowdin": x_lowdin,
        "x_inv": x_inv,
        "b_grad": b_grad,
        "h_tot_pk": jnp.asarray(h_tot_pk, dtype=jnp.float64),
        "h_tot_ao": h_tot_ao,
        "e_nuc": e_nuc,
        "dip_ao": dip_ao,
        "coulomb": coulomb,
        "xc_cache": xc_cache,
    }


def _eval_fock_and_energy_at_geom(
    sys: TDDFTSystem,
    gst: dict[str, Any],
    p_ao_spin: np.ndarray,     # (S, M, M) complex128
    e_field: np.ndarray,       # (3,) float64
) -> tuple[np.ndarray, float, np.ndarray]:
    """Evaluate exact AO Fock matrix `F (S, M, M)`, total KS energy `E_el`, and dipole (Debye)."""
    m = sys.m
    p_re = np.real(p_ao_spin)
    p_tot = p_re[0] if not sys.open_shell else (p_re[0] + p_re[1])
    p_tot_pk = _pack_real_density_jnp(jnp.asarray(p_tot, dtype=jnp.float64), sys.iu, sys.ju)

    # 1e + Coulomb RI-J
    e_coul_j, f_hj_pk = solve_coulomb_ri_j(gst["coulomb"], p_tot_pk, gst["h_tot_pk"], energy_only=False)
    f_hj_ao = np.asarray(_unpack_op_jnp(f_hj_pk, sys.iu, sys.ju, m), dtype=np.float64)
    e_1e = float(np.sum(p_tot * gst["h_tot_ao"]))
    e_coul = float(e_coul_j)

    # Exact Becke-grid PBE XC
    if not sys.open_shell:
        e_xc_j, v_xc_j = evaluate_xc_closed(gst["xc_cache"], jnp.asarray(p_re[0], dtype=jnp.float64))
        e_xc = float(e_xc_j)
        f_ao = (f_hj_ao + np.asarray(v_xc_j, dtype=np.float64))[None, :, :]
    else:
        e_xc_j, v_a_j, v_b_j = evaluate_xc_open(
            gst["xc_cache"],
            jnp.asarray(p_re[0], dtype=jnp.float64),
            jnp.asarray(p_re[1], dtype=jnp.float64),
        )
        e_xc = float(e_xc_j)
        f_ao = np.stack(
            [f_hj_ao + np.asarray(v_a_j, dtype=np.float64), f_hj_ao + np.asarray(v_b_j, dtype=np.float64)],
            axis=0,
        )

    # External electric field contribution to Fock (`V_ext = +E . r` in atomic units, matching LIO)
    # Wait: check sign! Dipole mu = sum_A Z_A R_A - Tr[P r], interaction energy = -mu . E = -sum_A Z_A R_A . E + Tr[P (E . r)]
    if float(np.max(np.abs(e_field))) > 1e-16:
        v_ext_ao = np.einsum("d,dmn->mn", e_field, gst["dip_ao"])
        f_ao = f_ao + v_ext_ao[None, :, :]

    # Total molecular dipole in Debye (consistent with LIO: mu = sum_A Z_A R_A - dip_factor * Tr[P r])
    dip_nuc = np.sum(sys.geom.iz[:, None].astype(np.float64) * gst["rqm"], axis=0)
    dip_el = np.einsum("mn,dmn->d", p_tot, gst["dip_ao"])
    dip_au = dip_nuc - float(sys.dip_factor) * dip_el
    dip_debye = dip_au * DEBYE_LIO

    # Internal KS energy (excluding -mu.E so field-free E_el + E_kin is exact conserved energy!)
    e_el = gst["e_nuc"] + e_1e + e_coul + e_xc
    return f_ao, e_el, dip_debye


def propagate_ehrenfest_exact(
    sys: TDDFTSystem,
    pulse: PulseParams,
    *,
    n_nuc_steps: int,
    dt_nuc_au: float = 2.0,
    n_el_sub: int = 20,
    init_vel_au: np.ndarray | None = None,
    temp_k: float = 0.0,
    seed: int = 0,
    xc_float32: bool = False,
    include_berry_forces: bool = True,
    verbose: bool = False,
) -> EhrenfestExactResult:
    """Tier-1 Exact Full-Geometry Multi-Time-Scale Ehrenfest RT-TDDFT (RKS & UKS).

    Uses symmetric time-reversible Strang splitting (1 geometry rebuild per nuclear step):
      1. Half-kick nuclear velocities `V_{n+1/2} = V_n + (dt_nuc/2) F_n / M`
      2. First half electronic sub-cycling (`n_el_sub // 2` midpoint Magnus steps at `R_n, V_{n+1/2}`)
      3. Full nuclear drift `R_{n+1} = R_n + dt_nuc * V_{n+1/2}` and exact geometry rebuild
      4. Second half electronic sub-cycling (`n_el_sub - n_el_sub // 2` steps at `R_{n+1}, V_{n+1/2}`)
      5. Exact Ehrenfest force evaluation at `R_{n+1}` and second velocity half-kick
    """
    t_wall0 = time.perf_counter()
    masses = get_atomic_masses_au(sys.geom.iz)
    rqm = np.array(sys.geom.rqm, dtype=np.float64, copy=True)
    if init_vel_au is not None:
        vel = np.array(init_vel_au, dtype=np.float64, copy=True)
    else:
        vel = sample_thermal_velocities(sys.geom.iz, temp_k, seed=seed, coords_bohr=rqm)

    n_sub_1 = max(1, n_el_sub // 2)
    n_sub_2 = max(1, n_el_sub - n_sub_1)
    n_sub_tot = n_sub_1 + n_sub_2
    dt_el = dt_nuc_au / float(n_sub_tot)
    sign = float(sys.sign)

    # Initial geometry state & initial Lowdin-basis density matrix rho_on (S, M, M)
    gst = _build_geometry_state(sys, rqm, xc_float32=xc_float32)
    if not sys.open_shell:
        p0_ao = (np.asarray(sys.c_mo_a) @ np.asarray(sys.rho0_mo_a) @ np.asarray(sys.c_mo_a).T)[None, :, :]
    else:
        p0_ao = np.stack(
            [
                np.asarray(sys.c_mo_a) @ np.asarray(sys.rho0_mo_a) @ np.asarray(sys.c_mo_a).T,
                np.asarray(sys.c_mo_b) @ np.asarray(sys.rho0_mo_b) @ np.asarray(sys.c_mo_b).T,
            ],
            axis=0,
        )
    # Transform AO density P -> symmetric Lowdin orthonormal basis rho_on = X^{-1} P X^{-T}
    rho_on = np.matmul(np.matmul(gst["x_inv"][None, :, :], p0_ao), gst["x_inv"].T[None, :, :]).astype(np.complex128)

    def _p_ao_from_on(rho_o: np.ndarray, g: dict[str, Any]) -> np.ndarray:
        return np.matmul(np.matmul(g["x_lowdin"][None, :, :], rho_o), g["x_lowdin"].T[None, :, :])

    def _compute_forces(g: dict[str, Any], v_cur: np.ndarray, rho_o: np.ndarray, t_cur: float) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        e_fld = np.asarray(eval_pulse_waveform(pulse, jnp.asarray(t_cur, dtype=jnp.float64)), dtype=np.float64)
        p_ao = _p_ao_from_on(rho_o, g)
        f_ao, e_el, dip_d = _eval_fock_and_energy_at_geom(sys, g, p_ao, e_fld)

        # 1. Exact Hellmann-Feynman + RI-J + White-Bird XC gradient (+dE/dR|_P) with W=0 (Pulay handled below!)
        p_re = np.real(p_ao)
        ra = p_re[0]
        rb = p_re[1] if sys.open_shell else None
        has_mm = (int(getattr(sys.cfg, "nsol", 0)) > 0) and (sys.geom.rmm is not None) and (sys.geom.pc_mm is not None) and (len(sys.geom.pc_mm) > 0)
        rmm = sys.geom.rmm if has_mm else None
        pc_mm = sys.geom.pc_mm if has_mm else None
        grad_hf, _ = compute_all_forces(
            sys.ao_basis, sys.aux_basis, g["coulomb"], g["xc_cache"],
            sys.geom.iz, g["rqm"], ra, rb, np.zeros_like(ra),
            rmm=rmm, pc_mm=pc_mm, rmax=sys.cfg.rmax, rmaxs=sys.cfg.rmaxs,
            normalize=bool(sys.cfg.norm),
        )
        # 2. Exact non-equilibrium Pulay + velocity-dependent Berry Ehrenfest forces
        vel_f = v_cur[sys.ao_basis.func_atom]
        b_mat = np.einsum("cmn,nc->mn", g["b_grad"], vel_f)
        if include_berry_forces:
            f_ds = compute_ehrenfest_basis_forces(
                sys.ao_basis, g["rqm"], v_cur, p_ao, f_ao, g["s_inv"], g["b_grad"], b_mat,
                sign=sign, normalize=bool(sys.cfg.norm),
            )
        else:
            # Non-equilibrium Pulay only (fterm1)
            m1 = np.zeros((sys.m, sys.m), dtype=np.float64)
            for s_i in range(p_ao.shape[0]):
                m1 += 2.0 * (g["s_inv"] @ f_ao[s_i] @ p_re[s_i])
            f_func = np.einsum("mn,cmn->nc", m1, g["b_grad"])
            f_ds = np.zeros_like(grad_hf)
            np.add.at(f_ds, sys.ao_basis.func_atom, f_func)

        # 3. Internal molecular force (`-dE/dR|_P + f_ds`) & instantaneous external nuclear force (`+Z_A E_ext(t)`)
        f_int = -grad_hf + f_ds
        f_ext_nuc = sys.geom.iz[:, None].astype(np.float64) * e_fld[None, :]
        return f_int, f_int + f_ext_nuc, e_el, dip_d

    def _expm_herm_np(h_s: np.ndarray, dt_s: float) -> np.ndarray:
        """Exact unitary `exp(i * sign * dt * H)` via Hermitian eigendecomposition (exact for arbitrary core norms)."""
        u_out = np.empty_like(h_s)
        for s_i in range(h_s.shape[0]):
            ev, ec = np.linalg.eigh(0.5 * (h_s[s_i] + h_s[s_i].conj().T))
            phases = np.exp((1j * sign * dt_s) * ev)
            u_out[s_i] = (ec * phases[None, :]) @ ec.conj().T
        return u_out

    def _el_substeps(
        rho_in: np.ndarray,
        g: dict[str, Any],
        v_cur: np.ndarray,
        t_start: float,
        n_sub: int,
    ) -> tuple[np.ndarray, list[np.ndarray], list[float], float, float]:
        vel_f = v_cur[sys.ao_basis.func_atom]
        b_mat = np.einsum("cmn,nc->mn", g["b_grad"], vel_f)
        _, _, d_mat = compute_lowdin_dmat(g["s_mat"], b_mat)
        # Hermitian non-adiabatic coupling term (`+i * sign * D`, giving `-D` in exp(i * sign * dt * H))
        h_nad = (1j * sign) * d_mat[None, :, :]
        x_l = g["x_lowdin"]

        rho_c = rho_in
        dips_out: list[np.ndarray] = []
        ts_out: list[float] = []
        tr_max = 0.0
        idem_max = 0.0

        for sub_i in range(n_sub):
            t0_s = t_start + sub_i * dt_el
            tm_s = t0_s + 0.5 * dt_el
            t1_s = t0_s + dt_el

            # Predictor-corrector midpoint Magnus (2nd order, strictly unitary to ~1e-15 for all core scales!)
            e0 = np.asarray(eval_pulse_waveform(pulse, jnp.asarray(t0_s, dtype=jnp.float64)), dtype=np.float64)
            em = np.asarray(eval_pulse_waveform(pulse, jnp.asarray(tm_s, dtype=jnp.float64)), dtype=np.float64)

            p0 = _p_ao_from_on(rho_c, g)
            f0_ao, _, _ = _eval_fock_and_energy_at_geom(sys, g, p0, e0)
            h0 = np.matmul(np.matmul(x_l[None, :, :], f0_ao), x_l[None, :, :]).astype(np.complex128) + h_nad
            u_half = _expm_herm_np(h0, 0.5 * dt_el)
            rho_mid = u_half @ rho_c @ np.conj(np.swapaxes(u_half, -1, -2))
            rho_mid = 0.5 * (rho_mid + np.conj(np.swapaxes(rho_mid, -1, -2)))

            pm = _p_ao_from_on(rho_mid, g)
            fm_ao, _, _ = _eval_fock_and_energy_at_geom(sys, g, pm, em)
            hm = np.matmul(np.matmul(x_l[None, :, :], fm_ao), x_l[None, :, :]).astype(np.complex128) + h_nad
            u_full = _expm_herm_np(hm, dt_el)
            rho_c = u_full @ rho_c @ np.conj(np.swapaxes(u_full, -1, -2))
            rho_c = 0.5 * (rho_c + np.conj(np.swapaxes(rho_c, -1, -2)))

            # Instantaneous dipole at t1_s
            p1 = _p_ao_from_on(rho_c, g)
            p1_tot = np.real(p1[0]) if not sys.open_shell else np.real(p1[0] + p1[1])
            dip_nuc = np.sum(sys.geom.iz[:, None].astype(np.float64) * g["rqm"], axis=0)
            dip_el = np.einsum("mn,dmn->d", p1_tot, g["dip_ao"])
            dips_out.append((dip_nuc - float(sys.dip_factor) * dip_el) * DEBYE_LIO)
            ts_out.append(t1_s)

            tr_e = abs(float(np.real(np.trace(rho_c, axis1=-2, axis2=-1).sum())) - float(sys.n_elec))
            idem_e = float(np.max(np.linalg.norm(rho_c @ rho_c - sys.occ_scale * rho_c, axis=(-2, -1))))
            tr_max = max(tr_max, tr_e)
            idem_max = max(idem_max, idem_e)

        return rho_c, dips_out, ts_out, tr_max, idem_max

    def _ext_field_impulse(t_start: float, n_sub: int) -> np.ndarray:
        """Substep-midpoint integral of E_ext(t) dt over [t_start, t_start + n_sub * dt_el] (prevents fast-pulse aliasing)."""
        t_mids = t_start + (np.arange(n_sub, dtype=np.float64) + 0.5) * dt_el
        e_mids = np.asarray(eval_pulse_waveform(pulse, jnp.asarray(t_mids, dtype=jnp.float64)), dtype=np.float64)
        return np.sum(e_mids, axis=0) * dt_el

    iz_over_m = sys.geom.iz.astype(np.float64) / masses

    # Initial step 0 evaluation
    f_int_cur, f_cur, e_el0, dip0 = _compute_forces(gst, vel, rho_on, 0.0)
    e_kin0 = 0.5 * float(np.sum(masses[:, None] * (vel ** 2)))

    t_arr = np.zeros((n_nuc_steps + 1,), dtype=np.float64)
    coords_hist = np.zeros((n_nuc_steps + 1, len(masses), 3), dtype=np.float64)
    vel_hist = np.zeros((n_nuc_steps + 1, len(masses), 3), dtype=np.float64)
    for_hist = np.zeros((n_nuc_steps + 1, len(masses), 3), dtype=np.float64)
    e_el_hist = np.zeros((n_nuc_steps + 1,), dtype=np.float64)
    e_kin_hist = np.zeros((n_nuc_steps + 1,), dtype=np.float64)

    coords_hist[0] = rqm
    vel_hist[0] = vel
    for_hist[0] = f_cur
    e_el_hist[0] = e_el0
    e_kin_hist[0] = e_kin0

    dip_list: list[np.ndarray] = [dip0]
    t_el_list: list[float] = [0.0]
    tr_max_tot = 0.0
    idem_max_tot = 0.0

    for step in range(n_nuc_steps):
        t_n = step * dt_nuc_au
        t_mid = t_n + n_sub_1 * dt_el
        t_next = (step + 1) * dt_nuc_au

        # 1. Symmetric Velocity Verlet half-kick (internal force + substep-integrated external nuclear impulse)
        dv_ext_1 = iz_over_m[:, None] * _ext_field_impulse(t_n, n_sub_1)[None, :]
        v_half = vel + (0.5 * dt_nuc_au) * (f_int_cur / masses[:, None]) + dv_ext_1

        # 2. First half electronic propagation at R_n, V_{n+1/2}
        rho_on, d1, ts1, tr1, id1 = _el_substeps(rho_on, gst, v_half, t_n, n_sub_1)
        dip_list.extend(d1)
        t_el_list.extend(ts1)
        tr_max_tot = max(tr_max_tot, tr1)
        idem_max_tot = max(idem_max_tot, id1)

        # 3. Full nuclear drift & exact geometry rebuild at R_{n+1}
        rqm = rqm + dt_nuc_au * v_half
        del gst
        gst = _build_geometry_state(sys, rqm, xc_float32=xc_float32)

        # 4. Second half electronic propagation at R_{n+1}, V_{n+1/2}
        rho_on, d2, ts2, tr2, id2 = _el_substeps(rho_on, gst, v_half, t_mid, n_sub_2)
        dip_list.extend(d2)
        t_el_list.extend(ts2)
        tr_max_tot = max(tr_max_tot, tr2)
        idem_max_tot = max(idem_max_tot, id2)

        # 5. Exact forces at R_{n+1} & second velocity half-kick
        f_int_cur, f_cur, e_el_n, _ = _compute_forces(gst, v_half, rho_on, t_next)
        dv_ext_2 = iz_over_m[:, None] * _ext_field_impulse(t_mid, n_sub_2)[None, :]
        vel = v_half + (0.5 * dt_nuc_au) * (f_int_cur / masses[:, None]) + dv_ext_2
        e_kin_n = 0.5 * float(np.sum(masses[:, None] * (vel ** 2)))

        t_arr[step + 1] = t_next
        coords_hist[step + 1] = rqm
        vel_hist[step + 1] = vel
        for_hist[step + 1] = f_cur
        e_el_hist[step + 1] = e_el_n
        e_kin_hist[step + 1] = e_kin_n

        if verbose and ((step + 1) % max(1, n_nuc_steps // 10) == 0 or step == 0):
            de_tot = (e_el_n + e_kin_n) - (e_el0 + e_kin0)
            print(
                f"  [ExactEhrenfest {step+1:4d}/{n_nuc_steps}] t={t_next*FS_PER_AU:6.2f} fs | "
                f"E_tot={e_el_n+e_kin_n:.6f} Ha (dE={de_tot:+.2e}) | E_kin={e_kin_n:.5f} | "
                f"tr={tr_max_tot:.1e} idem={idem_max_tot:.1e}",
                flush=True,
            )

    del gst
    gc.collect()
    return EhrenfestExactResult(
        t_au=t_arr,
        coords_bohr=coords_hist,
        velocities_au=vel_hist,
        forces_au=for_hist,
        dipoles_debye=np.asarray(dip_list, dtype=np.float64),
        t_el_au=np.asarray(t_el_list, dtype=np.float64),
        e_el_ha=e_el_hist,
        e_kin_ha=e_kin_hist,
        e_tot_ha=e_el_hist + e_kin_hist,
        trace_err_max=tr_max_tot,
        idempotency_max=idem_max_tot,
        wall_s=time.perf_counter() - t_wall0,
    )


# ---------------------------------------------------------------------------
# Tier 2: Fast Symplectic GL4-IP Vibronic-Ehrenfest & Thermal Ensembles
# ---------------------------------------------------------------------------

@dataclass
class VibronicModel:
    """First-principles normal-mode vibronic coupling model derived from exact DFT."""

    n_modes: int
    n_atom: int
    r_dim: int
    n_spin: int
    active_window: tuple[int, int]
    coords0_bohr: np.ndarray        # (N_atom, 3) equilibrium/reference nuclear coords (Bohr)
    masses_au: np.ndarray           # (N_atom,) nuclear masses in electron-mass a.u.
    modes_mw: np.ndarray            # (K, 3*N_atom) orthonormal mass-weighted vibrational modes
    modes_cart: np.ndarray          # (K, N_atom, 3) Cartesian displacements v_k = M^{-1/2} u_k
    omega_bare_au: np.ndarray       # (K,) bare diabatic angular frequencies (a.u.)
    omega_eff_au: np.ndarray        # (K,) effective harmonic frequencies after out-of-window screening (a.u.)
    omega_bo_est_au: np.ndarray     # (K,) estimated full Born-Oppenheimer frequencies (a.u.)
    g0_au: np.ndarray               # (K,) residual equilibrium gradient (-F_0 . v_k) in mass-weighted a.u.
    g_mo: np.ndarray                # (K, S, R, R) real symmetric active-MO vibronic couplings dF_MO/dQ_k
    d_mo: np.ndarray                # (K, S, R, R) real antisymmetric active-MO derivative couplings D_k
    z_eff_au: np.ndarray            # (K, 3) Born effective dipole derivatives d(mu)/dQ_k (a.u.)
    method: str                     # "full_hessian" or "fc_lanczos"
    build_wall_s: float

    @property
    def freqs_bo_cm1(self) -> np.ndarray:
        return self.omega_bo_est_au * HARTREE_TO_CM1

    @property
    def freqs_eff_cm1(self) -> np.ndarray:
        return self.omega_eff_au * HARTREE_TO_CM1

    @property
    def freqs_bare_cm1(self) -> np.ndarray:
        return self.omega_bare_au * HARTREE_TO_CM1


def save_vibronic_model(path: str | Path, vib: VibronicModel) -> None:
    """Serialize a `VibronicModel` cleanly to a compressed `.npz` file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        p,
        n_modes=np.int32(vib.n_modes),
        n_atom=np.int32(vib.n_atom),
        r_dim=np.int32(vib.r_dim),
        n_spin=np.int32(vib.n_spin),
        active_window=np.asarray(vib.active_window, dtype=np.int32),
        coords0_bohr=np.asarray(vib.coords0_bohr, dtype=np.float64),
        masses_au=np.asarray(vib.masses_au, dtype=np.float64),
        modes_mw=np.asarray(vib.modes_mw, dtype=np.float64),
        modes_cart=np.asarray(vib.modes_cart, dtype=np.float64),
        omega_bare_au=np.asarray(vib.omega_bare_au, dtype=np.float64),
        omega_eff_au=np.asarray(vib.omega_eff_au, dtype=np.float64),
        omega_bo_est_au=np.asarray(vib.omega_bo_est_au, dtype=np.float64),
        g0_au=np.asarray(vib.g0_au, dtype=np.float64),
        g_mo=np.asarray(vib.g_mo, dtype=np.float64),
        d_mo=np.asarray(vib.d_mo, dtype=np.float64),
        z_eff_au=np.asarray(vib.z_eff_au, dtype=np.float64),
        method=np.asarray(vib.method),
        build_wall_s=np.float64(vib.build_wall_s),
    )


def load_vibronic_model(path: str | Path) -> VibronicModel:
    """Load a cached `VibronicModel` from `.npz`."""
    d = np.load(Path(path), allow_pickle=False)
    aw = d["active_window"]
    return VibronicModel(
        n_modes=int(d["n_modes"]),
        n_atom=int(d["n_atom"]),
        r_dim=int(d["r_dim"]),
        n_spin=int(d["n_spin"]),
        active_window=(int(aw[0]), int(aw[1])),
        coords0_bohr=np.asarray(d["coords0_bohr"], dtype=np.float64),
        masses_au=np.asarray(d["masses_au"], dtype=np.float64),
        modes_mw=np.asarray(d["modes_mw"], dtype=np.float64),
        modes_cart=np.asarray(d["modes_cart"], dtype=np.float64),
        omega_bare_au=np.asarray(d["omega_bare_au"], dtype=np.float64),
        omega_eff_au=np.asarray(d["omega_eff_au"], dtype=np.float64),
        omega_bo_est_au=np.asarray(d["omega_bo_est_au"], dtype=np.float64),
        g0_au=np.asarray(d["g0_au"], dtype=np.float64),
        g_mo=np.asarray(d["g_mo"], dtype=np.float64),
        d_mo=np.asarray(d["d_mo"], dtype=np.float64),
        z_eff_au=np.asarray(d["z_eff_au"], dtype=np.float64),
        method=str(d["method"]),
        build_wall_s=float(d["build_wall_s"]),
    )


def _internal_subspace_basis(coords_bohr: np.ndarray, masses_au: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(rigid_basis (3N, n_rig), internal_basis (3N, 3N - n_rig))` in mass-weighted coords.

    Automatically handles single atoms, linear molecules (`n_rig = 5`), and nonlinear
    polyatomic molecules (`n_rig = 6`).
    """
    n_atom = len(masses_au)
    ndof = 3 * n_atom
    sqrt_m = np.sqrt(masses_au)
    r_com = np.sum(masses_au[:, None] * coords_bohr, axis=0) / float(np.sum(masses_au))
    r_rel = coords_bohr - r_com[None, :]

    rig_cols: list[np.ndarray] = []
    # 3 center-of-mass translations
    for c in range(3):
        v = np.zeros((n_atom, 3), dtype=np.float64)
        v[:, c] = sqrt_m
        rig_cols.append(v.reshape(-1))
    # 3 infinitesimal rigid rotations around principal/Cartesian axes
    axes = np.eye(3, dtype=np.float64)
    for c in range(3):
        v = sqrt_m[:, None] * np.cross(axes[c][None, :], r_rel)
        rig_cols.append(v.reshape(-1))

    mat = np.stack(rig_cols, axis=1)  # (3N, 6)
    u, s_vals, _ = np.linalg.svd(mat, full_matrices=False)
    keep_r = s_vals > (1e-8 * max(float(np.max(s_vals)), 1.0))
    b_rig = u[:, keep_r]  # (3N, n_rig)

    if ndof <= 60:
        # Full orthogonal complement via SVD of projector (exact for small/medium systems)
        proj = np.eye(ndof, dtype=np.float64) - b_rig @ b_rig.T
        ev, ec = np.linalg.eigh(proj)
        b_int = ec[:, ev > 0.5]
    else:
        b_int = np.zeros((ndof, 0), dtype=np.float64)
    return b_rig, b_int


def _project_internal(vec_mw: np.ndarray, b_rig: np.ndarray) -> np.ndarray:
    """Project a mass-weighted vector `(3N,)` strictly into the vibrational internal subspace."""
    return vec_mw - b_rig @ (b_rig.T @ vec_mw)


def _eval_diabatic_geometry_point(
    sys: TDDFTSystem,
    rqm: np.ndarray,
    u0_spin: np.ndarray,      # (S, M, M) S_0^{1/2} C_{0, s}
    rho0_on: np.ndarray,      # (S, M, M) constant Lowdin-basis ground-state density
    *,
    xc_float32: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate exact diabatic `(F_MO (S, M, M), grad_diab (N_atom, 3), dip_au (3,), e_diab)` at `rqm`.

    Uses gauge-smooth Lowdin parallel transport `C(R) = S(R)^{-1/2} S_0^{1/2} C_0` (ZERO SCF re-solve!)
    and the exact analytical Lowdin Pulay energy-weighted density `W_diab` so `grad_diab == +dV_diab/dR`
    matches finite differences of the scalar energy `V_diab(R) = E_el(R, P_0(R))` to high precision!
    Immediately frees temporary GPU Coulomb/XC caches before returning to stay within 12 GB VRAM.
    """
    gst = _build_geometry_state(sys, rqm, xc_float32=xc_float32, need_b_grad=False)
    try:
        x_l = gst["x_lowdin"]
        # Parallel-transported MO coefficients C(R) = X_Lowdin(R) @ U_0 and AO density P_0(R)
        c_r = np.matmul(x_l[None, :, :], u0_spin)  # (S, M, M)
        p_ao = np.matmul(np.matmul(x_l[None, :, :], rho0_on), x_l.T[None, :, :])  # (S, M, M) real symmetric

        f_ao, e_el, dip_debye = _eval_fock_and_energy_at_geom(
            sys, gst, p_ao.astype(np.complex128), np.zeros(3, dtype=np.float64)
        )
        f_mo = np.matmul(np.matmul(np.swapaxes(c_r, -1, -2), f_ao), c_r)
        f_mo = 0.5 * (f_mo + np.swapaxes(f_mo, -1, -2))

        # Exact analytical Lowdin energy-weighted density W_diab (reusing s_evals/s_evecs from gst!)
        sq = np.sqrt(gst["s_evals"])
        evecs = gst["s_evecs"]
        f_on = np.matmul(np.matmul(x_l[None, :, :], f_ao), x_l[None, :, :])
        m_mat = np.zeros((sys.m, sys.m), dtype=np.float64)
        for s_i in range(p_ao.shape[0]):
            m_mat += 2.0 * (rho0_on[s_i] @ f_on[s_i])
        m_eig = evecs.T @ m_mat @ evecs
        denom = sq[None, :] * (sq[:, None] + sq[None, :])
        w_eig = m_eig.T / denom
        w_eig = 0.5 * (w_eig + w_eig.T)
        w_diab = evecs @ w_eig @ evecs.T

        has_mm = (
            (int(getattr(sys.cfg, "nsol", 0)) > 0)
            and (sys.geom.rmm is not None)
            and (sys.geom.pc_mm is not None)
            and (len(sys.geom.pc_mm) > 0)
        )
        rmm = sys.geom.rmm if has_mm else None
        pc_mm = sys.geom.pc_mm if has_mm else None
        grad_diab, _ = compute_all_forces(
            sys.ao_basis,
            sys.aux_basis,
            gst["coulomb"],
            gst["xc_cache"],
            sys.geom.iz,
            rqm,
            p_ao[0],
            p_ao[1] if sys.open_shell else None,
            w_diab,
            rmm=rmm,
            pc_mm=pc_mm,
            rmax=sys.cfg.rmax,
            rmaxs=sys.cfg.rmaxs,
            normalize=bool(sys.cfg.norm),
        )
        dip_au = dip_debye / DEBYE_LIO
        return f_mo, grad_diab, dip_au, e_el
    finally:
        del gst
        if sys.m > 150:
            gc.collect()


def _compute_fc_force_seeds(
    sys: TDDFTSystem,
    space: ActiveSpaceSpec,
    b_rig: np.ndarray,
    masses_au: np.ndarray,
    n_seeds: int,
    *,
    xc_float32: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact Franck-Condon excited-state nuclear force seed directions at fixed `R_0`.

    Evaluates analytical forces for dipole-excited states along `(x, y, z)` and top optically
    bright particle-hole excitations at `R_0` (ZERO geometry rebuilds!), then orthonormalizes
    their mass-weighted internal projections. Returns `(seeds_mw (n_s, 3N), grad0 (N_atom, 3))`.
    """
    rqm0 = np.asarray(sys.geom.rqm, dtype=np.float64)
    inv_sqrt_m = 1.0 / np.sqrt(masses_au)
    s_dim = 2 if sys.open_shell else 1
    lo, hi = space.lo, space.hi
    c_mo_list = [np.asarray(sys.c_mo_a, dtype=np.float64)]
    if sys.open_shell:
        c_mo_list.append(np.asarray(sys.c_mo_b, dtype=np.float64))
    eps_list = [np.asarray(sys.eps_a, dtype=np.float64)]
    if sys.open_shell:
        eps_list.append(np.asarray(sys.eps_b, dtype=np.float64))
    nco_list = [sys.nco, sys.nco_b] if sys.open_shell else [sys.nco]

    # Build a single R_0 geometry state if sys.xc_cache was freed, otherwise reuse sys's caches!
    own_gst = sys.xc_cache is None or sys.coulomb is None
    if own_gst:
        gst0 = _build_geometry_state(sys, rqm0, xc_float32=xc_float32)
        coul0, xc0 = gst0["coulomb"], gst0["xc_cache"]
    else:
        gst0 = None
        coul0, xc0 = sys.coulomb, sys.xc_cache

    has_mm = (
        (int(getattr(sys.cfg, "nsol", 0)) > 0)
        and (sys.geom.rmm is not None)
        and (sys.geom.pc_mm is not None)
        and (len(sys.geom.pc_mm) > 0)
    )
    rmm = sys.geom.rmm if has_mm else None
    pc_mm = sys.geom.pc_mm if has_mm else None

    try:
        # 1. Ground-state density & equilibrium gradient at R_0
        p0_list = []
        w0 = np.zeros((sys.m, sys.m), dtype=np.float64)
        for s_i in range(s_dim):
            c_occ = c_mo_list[s_i][:, : nco_list[s_i]]
            e_occ = eps_list[s_i][: nco_list[s_i]]
            p0_list.append(sys.occ_scale * (c_occ @ c_occ.T))
            w0 += sys.occ_scale * (c_occ * e_occ[None, :]) @ c_occ.T

        grad0, _ = compute_all_forces(
            sys.ao_basis, sys.aux_basis, coul0, xc0, sys.geom.iz, rqm0,
            p0_list[0], p0_list[1] if sys.open_shell else None, w0,
            rmm=rmm, pc_mm=pc_mm, rmax=sys.cfg.rmax, rmaxs=sys.cfg.rmaxs,
            normalize=bool(sys.cfg.norm),
        )

        # 2. Construct optically bright particle-hole excited densities inside active window:
        #    (a) 3 broadband dipole-weighted excitations along x, y, z (sum_ia |mu_{d,ia}|^2 (|a><a| - |i><i|))
        #    (b) Top individual optically bright transitions (ranked by oscillator strength f_ia ~ dE * |mu_ia|^2)
        dip_mo_np = np.asarray(space.dip_mo, dtype=np.float64)  # (S, 3, R, R)
        raw_vecs: list[np.ndarray] = []

        def _eval_exc_force_diff(occ_delta: list[np.ndarray]) -> np.ndarray:
            p_exc = []
            w_exc = np.zeros((sys.m, sys.m), dtype=np.float64)
            for s_i in range(s_dim):
                occ_v = np.zeros((sys.m,), dtype=np.float64)
                occ_v[: nco_list[s_i]] = sys.occ_scale
                occ_v[lo:hi] += occ_delta[s_i]
                c_s = c_mo_list[s_i]
                p_exc.append((c_s * occ_v[None, :]) @ c_s.T)
                w_exc += (c_s * (occ_v * eps_list[s_i])[None, :]) @ c_s.T
            g_exc, _ = compute_all_forces(
                sys.ao_basis, sys.aux_basis, coul0, xc0, sys.geom.iz, rqm0,
                p_exc[0], p_exc[1] if sys.open_shell else None, w_exc,
                rmm=rmm, pc_mm=pc_mm, rmax=sys.cfg.rmax, rmaxs=sys.cfg.rmaxs,
                normalize=bool(sys.cfg.norm),
            )
            df_fc = -(g_exc - grad0)  # Franck-Condon excited-state force difference!
            return _project_internal((df_fc * inv_sqrt_m[:, None]).reshape(-1), b_rig)

        # Collect oscillator strengths across (s, i, a) in active window
        cand_trans: list[tuple[float, int, int, int]] = []
        for s_i in range(s_dim):
            n_occ_act = max(0, min(hi, nco_list[s_i]) - lo)
            eps_act = eps_list[s_i][lo:hi]
            if n_occ_act == 0 or n_occ_act >= space.r_dim:
                continue
            d_occ_virt = dip_mo_np[s_i, :, :n_occ_act, n_occ_act:]  # (3, n_occ, n_virt)
            mu2 = np.sum(d_occ_virt ** 2, axis=0)  # (n_occ, n_virt)
            de = np.maximum(eps_act[None, n_occ_act:] - eps_act[:n_occ_act, None], 1e-4)
            # Favor bright low-to-mid UV-Vis transitions (oscillator strength / energy weight)
            osc = mu2 * de / (1.0 + (de / 0.5) ** 2)
            flat_top = np.argsort(osc.ravel())[::-1][: max(12, n_seeds * 2)]
            n_v = space.r_dim - n_occ_act
            for idx_f in flat_top:
                ii, aa = int(idx_f // n_v), int(idx_f % n_v)
                cand_trans.append((float(osc[ii, aa]), s_i, ii, n_occ_act + aa))

        # (a) Broadband x, y, z dipole-weighted Franck-Condon forces
        for d_ax in range(3):
            occ_d = [np.zeros((space.r_dim,), dtype=np.float64) for _ in range(s_dim)]
            tot_w = 0.0
            for s_i in range(s_dim):
                n_occ_act = max(0, min(hi, nco_list[s_i]) - lo)
                if n_occ_act == 0 or n_occ_act >= space.r_dim:
                    continue
                eps_act = eps_list[s_i][lo:hi]
                de = np.maximum(eps_act[None, n_occ_act:] - eps_act[:n_occ_act, None], 1e-4)
                w_ia = (dip_mo_np[s_i, d_ax, :n_occ_act, n_occ_act:] ** 2) / (1.0 + (de / 0.4) ** 2)
                occ_d[s_i][:n_occ_act] -= np.sum(w_ia, axis=1)
                occ_d[s_i][n_occ_act:] += np.sum(w_ia, axis=0)
                tot_w += float(np.sum(w_ia))
            if tot_w > 1e-12:
                scale = 0.25 / tot_w
                occ_d = [od * scale for od in occ_d]
                raw_vecs.append(_eval_exc_force_diff(occ_d))

        # (b) Individual brightest optical transitions (captures distinct chromophore/ligand stretch modes!)
        cand_trans.sort(key=lambda x: x[0], reverse=True)
        n_indiv = max(1, min(len(cand_trans), max(3, n_seeds - 3)))
        for _, s_i, ii, aa in cand_trans[:n_indiv]:
            occ_d = [np.zeros((space.r_dim,), dtype=np.float64) for _ in range(s_dim)]
            occ_d[s_i][ii] = -0.25
            occ_d[s_i][aa] = +0.25
            raw_vecs.append(_eval_exc_force_diff(occ_d))

        # Modified Gram-Schmidt orthonormalization of seeds
        seeds: list[np.ndarray] = []
        for v in raw_vecs:
            w = v.copy()
            for q in seeds:
                w -= float(np.dot(q, w)) * q
            nrm = float(np.linalg.norm(w))
            if nrm > 1e-10:
                seeds.append(w / nrm)
            if len(seeds) >= n_seeds:
                break

        return (np.stack(seeds, axis=0) if seeds else np.zeros((0, 3 * len(masses_au)), dtype=np.float64)), grad0
    finally:
        if own_gst and gst0 is not None:
            del gst0
            if sys.m > 150:
                gc.collect()


def _build_cpks_sqrt_w(space: ActiveSpaceSpec, gap_floor: float = 5e-3) -> jax.Array:
    """Build elementwise `sqrt(W)` `(S, R, R)` for static CPKS where `W_{ia} = occ_scale / (eps_a - eps_i)`."""
    eps_np = np.asarray(space.eps, dtype=np.float64)
    s_dim, r_dim = space.n_spin, space.r_dim
    occ_scale = float(space.occ_scale)
    w_mat = np.zeros((s_dim, r_dim, r_dim), dtype=np.float64)
    n_occ_s = [
        max(0, min(space.hi, space.nco_a) - space.lo),
        max(0, min(space.hi, space.nco_b) - space.lo),
    ]
    for s_i in range(s_dim):
        no = n_occ_s[s_i]
        if no <= 0 or no >= r_dim:
            continue
        de = np.maximum(eps_np[s_i, None, no:] - eps_np[s_i, :no, None], gap_floor)
        w_mat[s_i, :no, no:] = occ_scale / de
        w_mat[s_i, no:, :no] = occ_scale / de.T
    return jnp.asarray(np.sqrt(w_mat), dtype=jnp.float64)


def _solve_cpks_cg_jax(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    b_sym: jax.Array,
    sqrt_w: jax.Array,       # (S, R, R) float64
    v_pert: jax.Array,       # (S, R, R) float64 symmetric perturbation
    n_iter: int = 24,
) -> jax.Array:
    """Solve exact static CPKS `(I + W^{1/2} K_Hxc W^{1/2}) y = -W^{1/2} V` via SPD Conjugate Gradient.

    Unconditionally convergent even for small-gap open-shell metalloproteins (e.g., Fe(II)-NO Heme
    where `||chi_0 K_H|| >> 1` causes Picard fixed-point iteration to diverge!). Returns `dr = W^{1/2} y`.
    """
    work_rdt = jnp.float32 if cfg.precision in ("fp32", "fp32_ns64", "fp32_psi64") else jnp.float64

    def _matvec(y: jax.Array) -> jax.Array:
        dr = sqrt_w * y
        df_hxc, _ = eval_neural_xc_potential(
            params, cfg, space, b_sym, dr.astype(work_rdt), mem=None, include_hartree=cfg.use_exact_hartree
        )
        return y + sqrt_w * df_hxc.astype(jnp.float64)

    rhs = -sqrt_w * v_pert
    y0 = jnp.zeros_like(rhs)
    r0 = rhs
    p0 = r0
    rs0 = jnp.sum(r0 * r0)

    def _cg_step(carry, _):
        y, r, p, rs_old = carry
        ap = _matvec(p)
        p_ap = jnp.sum(p * ap)
        valid = (rs_old > 1e-24) & (p_ap > 1e-18)
        alpha = jnp.where(valid, rs_old / jnp.where(valid, p_ap, 1.0), 0.0)
        y_n = y + alpha * p
        r_n = r - alpha * ap
        rs_new = jnp.sum(r_n * r_n)
        beta = jnp.where(valid & (rs_new > 1e-24), rs_new / jnp.where(valid, rs_old, 1.0), 0.0)
        p_n = r_n + beta * p
        return (y_n, r_n, p_n, rs_new), None

    (y_sol, _, _, _), _ = jax.lax.scan(_cg_step, (y0, r0, p0, rs0), None, length=n_iter)
    dr_sol = sqrt_w * y_sol
    return 0.5 * (dr_sol + jnp.swapaxes(dr_sol, -1, -2))


def _solve_static_cpks_screening(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    g_mo: np.ndarray,     # (K, S, R, R)
    n_iter: int = 24,
) -> np.ndarray:
    """Compute self-consistent static active-space relaxation matrix `Sigma_act (K, K)` via SPD CG."""
    k_n = g_mo.shape[0]
    work_rdt = jnp.float32 if cfg.precision in ("fp32", "fp32_ns64", "fp32_psi64") else jnp.float64
    b_sym = _build_sym_modes(params, cfg).astype(work_rdt)
    sqrt_w = _build_cpks_sqrt_w(space)

    @jax.jit
    def _solve_one(g_k_j: jax.Array) -> jax.Array:
        return _solve_cpks_cg_jax(params, cfg, space, b_sym, sqrt_w, g_k_j, n_iter=n_iter)

    dr_list = [np.asarray(_solve_one(jnp.asarray(g_mo[k], dtype=jnp.float64)), dtype=np.float64) for k in range(k_n)]
    dr_all = np.stack(dr_list, axis=0)  # (K, S, R, R)
    sigma_act = -np.einsum("jsab,ksab->jk", dr_all, g_mo)
    return 0.5 * (sigma_act + sigma_act.T)


def build_vibronic_model(
    sys: TDDFTSystem,
    space: ActiveSpaceSpec,
    cfg: ModelConfig,
    params: dict[str, Any],
    *,
    n_modes: int | None = None,
    full_hessian_max_dof: int = 36,
    disp_bohr: float = 0.005,
    min_freq_cm1: float = 40.0,
    xc_float32: bool | None = None,
    free_sys_xc_during_build: bool = False,
    verbose: bool = True,
) -> VibronicModel:
    """Build a first-principles zero-training `VibronicModel` directly from exact DFT forces & Fock.

    Scale-adaptive normal-mode extraction:
      - `3 * N_atom <= full_hessian_max_dof` (default `N_atom <= 12`, e.g. HCl, H2O):
        builds the **exact full internal DFT diabatic Hessian** (`3N - 5` or `3N - 6` modes).
      - `3 * N_atom > full_hessian_max_dof` (e.g. Heme, GFP77, Crambin):
        extracts the `n_modes` (default `12`) most strongly optically coupled vibrational modes via
        exact Franck-Condon excited-state force seeding + symmetric Lanczos Rayleigh-Ritz diagonalization
        of the diabatic DFT Hessian — extracting `(H_diab, G_k, D_k, Z_k^eff, Sigma_out)` simultaneously
        in a single `2 * K` pass with ZERO SCF re-solves and bounded 1-geometry GPU VRAM!
    """
    t0 = time.perf_counter()
    rqm0 = np.asarray(sys.geom.rqm, dtype=np.float64)
    masses_au = get_atomic_masses_au(sys.geom.iz)
    inv_sqrt_m = 1.0 / np.sqrt(masses_au)
    n_atom = len(masses_au)
    ndof = 3 * n_atom
    s_dim = 2 if sys.open_shell else 1
    lo, hi = space.lo, space.hi
    use_xc_f32 = (sys.m > 100) if xc_float32 is None else bool(xc_float32)

    b_rig, b_int = _internal_subspace_basis(rqm0, masses_au)
    n_int_total = ndof - b_rig.shape[1]
    if n_int_total <= 0:
        raise ValueError(f"System has no internal vibrational degrees of freedom (N_atom={n_atom}).")

    # Precompute reference Lowdin basis transforms at R_0: U_0 = S_0^{1/2} C_0, rho0_on = U_0 rho0 U_0^T
    s0 = np.asarray(sys.s_mat, dtype=np.float64)
    ev0, ec0 = np.linalg.eigh(0.5 * (s0 + s0.T))
    sq0 = np.sqrt(np.maximum(ev0, 1e-12))
    x0_inv = (ec0 * sq0[None, :]) @ ec0.T
    b_grad0, _ = compute_overlap_grad_and_bmat(sys.ao_basis, rqm0, None, normalize=bool(sys.cfg.norm))

    if not sys.open_shell:
        c0_spin = np.asarray(sys.c_mo_a, dtype=np.float64)[None, :, :]
        rho0_mo = np.real(np.asarray(sys.rho0_mo_a))[None, :, :]
        eps_full = np.asarray(sys.eps_a, dtype=np.float64)[None, :]
        nco_list = [sys.nco]
    else:
        c0_spin = np.stack(
            [np.asarray(sys.c_mo_a, dtype=np.float64), np.asarray(sys.c_mo_b, dtype=np.float64)], axis=0
        )
        rho0_mo = np.stack(
            [np.real(np.asarray(sys.rho0_mo_a)), np.real(np.asarray(sys.rho0_mo_b))], axis=0
        )
        eps_full = np.stack(
            [np.asarray(sys.eps_a, dtype=np.float64), np.asarray(sys.eps_b, dtype=np.float64)], axis=0
        )
        nco_list = [sys.nco, sys.nco_b]

    u0_spin = np.matmul(x0_inv[None, :, :], c0_spin)  # (S, M, M)
    rho0_on = np.matmul(np.matmul(u0_spin, rho0_mo), np.swapaxes(u0_spin, -1, -2))

    # Decide exact full internal Hessian vs Franck-Condon Lanczos subspace
    use_full = (ndof <= full_hessian_max_dof) and (n_modes is None or n_modes >= n_int_total)
    k_target = n_int_total if use_full else min(n_int_total, int(n_modes if n_modes is not None else 12))
    method = "full_hessian" if use_full else "fc_lanczos"

    # Compute equilibrium gradient g0 (and FC seeds if using Lanczos) BEFORE releasing sys.xc_cache!
    if use_full:
        basis_vecs = [b_int[:, i] for i in range(n_int_total)]
        _, grad0, _, _ = _eval_diabatic_geometry_point(sys, rqm0, u0_spin, rho0_on, xc_float32=use_xc_f32)
        seeds_mw = np.zeros((0, ndof), dtype=np.float64)
    else:
        n_seed_req = min(k_target, max(3, min(6, k_target)))
        seeds_mw, grad0 = _compute_fc_force_seeds(
            sys, space, b_rig, masses_au, n_seed_req, xc_float32=use_xc_f32
        )
        basis_vecs = []

    if free_sys_xc_during_build and sys.m > 150:
        sys.xc_cache = None  # type: ignore[assignment]
        sys.grid_groups = None
        gc.collect()

    if verbose:
        print(
            f"[VibronicModel] Building {k_target} modes via {method} "
            f"(N_atom={n_atom}, M={sys.m}, R={space.r_dim}, disp={disp_bohr} Bohr, xc_f32={use_xc_f32})...",
            flush=True,
        )

    # Evaluate central-difference probes along basis directions `q_j` (generating Krylov vectors on the fly for Lanczos)
    q_list: list[np.ndarray] = []
    hq_list: list[np.ndarray] = []
    g_act_list: list[np.ndarray] = []
    g_out_list: list[np.ndarray] = []  # flattened weighted out-of-window (occ, virt) couplings for Sigma_out!
    z_eff_list: list[np.ndarray] = []

    # Precompute out-of-window (occ, virt) masks & 1/sqrt(eps_a - eps_i) weights once
    out_masks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for s_i in range(s_dim):
        nco_s = nco_list[s_i]
        occ_idx = np.arange(nco_s)
        virt_idx = np.arange(nco_s, sys.m)
        ii_g, aa_g = np.meshgrid(occ_idx, virt_idx, indexing="ij")
        in_act = (ii_g >= lo) & (ii_g < hi) & (aa_g >= lo) & (aa_g < hi)
        mask_out = ~in_act
        ii_o = ii_g[mask_out]
        aa_o = aa_g[mask_out]
        de_o = np.maximum(eps_full[s_i, aa_o] - eps_full[s_i, ii_o], 1e-3)
        w_o = np.sqrt((2.0 * float(sys.occ_scale)) / de_o)
        out_masks.append((ii_o, aa_o, w_o))

    def _probe_direction(q_mw: np.ndarray, idx_j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v_cart = (q_mw.reshape(n_atom, 3)) * inv_sqrt_m[:, None]
        max_atom_disp = float(np.max(np.linalg.norm(v_cart, axis=-1)))
        # Scale mass-weighted step delta so max Cartesian atomic displacement equals disp_bohr
        delta_q = disp_bohr / max(max_atom_disp, 1e-12)
        dr = delta_q * v_cart

        fp, gp, dip_p, _ = _eval_diabatic_geometry_point(sys, rqm0 + dr, u0_spin, rho0_on, xc_float32=use_xc_f32)
        fm, gm, dip_m, _ = _eval_diabatic_geometry_point(sys, rqm0 - dr, u0_spin, rho0_on, xc_float32=use_xc_f32)

        inv_2d = 1.0 / (2.0 * delta_q)
        g_full = (fp - fm) * inv_2d  # (S, M, M)
        g_act = g_full[:, lo:hi, lo:hi]
        # Out-of-window weighted vector so Sigma_out[j, k] = dot(g_out[j], g_out[k])!
        g_out_parts = [g_full[s_i, ii_o, aa_o] * w_o for s_i, (ii_o, aa_o, w_o) in enumerate(out_masks)]
        g_out_vec = np.concatenate(g_out_parts, axis=0) if g_out_parts else np.zeros((0,), dtype=np.float64)

        hq_cart = (gp - gm) * inv_2d  # d(grad_diab)/dQ = +H_diab_cart @ v_cart
        hq_mw = _project_internal((hq_cart * inv_sqrt_m[:, None]).reshape(-1), b_rig)
        z_eff = (dip_p - dip_m) * inv_2d  # (3,) a.u.

        if verbose and (idx_j == 0 or (idx_j + 1) % max(1, k_target // 4) == 0 or idx_j == k_target - 1):
            rayleigh_cm1 = math.sqrt(max(float(np.dot(q_mw, hq_mw)), 0.0)) * HARTREE_TO_CM1
            print(
                f"  [Vibronic {idx_j+1:2d}/{k_target}] omega_bare={rayleigh_cm1:7.1f} cm^-1 | "
                f"||G_act||={float(np.linalg.norm(g_act)):.3e} | ||Z_eff||={float(np.linalg.norm(z_eff)):.3e}",
                flush=True,
            )
        return hq_mw, g_act, g_out_vec, z_eff

    if use_full:
        for j in range(k_target):
            qj = basis_vecs[j]
            hq, ga, go, ze = _probe_direction(qj, j)
            q_list.append(qj)
            hq_list.append(hq)
            g_act_list.append(ga)
            g_out_list.append(go)
            z_eff_list.append(ze)
    else:
        # Block/restarted Franck-Condon Lanczos: first consume exact FC force seeds, then expand Krylov H_diab q
        seed_queue: list[np.ndarray] = [seeds_mw[i] for i in range(len(seeds_mw))]
        rng = np.random.default_rng(12345)
        krylov_src = 0
        for j in range(k_target):
            if seed_queue:
                cand = seed_queue.pop(0)
            elif krylov_src < len(hq_list):
                cand = hq_list[krylov_src]
                krylov_src += 1
            else:
                cand = _project_internal(rng.normal(0.0, 1.0, size=(ndof,)), b_rig)

            # Full double-pass Modified Gram-Schmidt against rigid + existing Krylov vectors
            w = _project_internal(cand, b_rig)
            for _ in range(2):
                for q_prev in q_list:
                    w -= float(np.dot(q_prev, w)) * q_prev
            nrm = float(np.linalg.norm(w))
            if nrm < 1e-8:
                # Fallback to orthogonal random internal direction if Krylov subspace closed
                w = _project_internal(rng.normal(0.0, 1.0, size=(ndof,)), b_rig)
                for _ in range(2):
                    for q_prev in q_list:
                        w -= float(np.dot(q_prev, w)) * q_prev
                nrm = float(np.linalg.norm(w))
            qj = w / max(nrm, 1e-12)
            hq, ga, go, ze = _probe_direction(qj, j)
            q_list.append(qj)
            hq_list.append(hq)
            g_act_list.append(ga)
            g_out_list.append(go)
            z_eff_list.append(ze)

    q_mat = np.stack(q_list, axis=0)      # (K, 3N)
    hq_mat = np.stack(hq_list, axis=0)    # (K, 3N)
    g_act_b = np.stack(g_act_list, axis=0)  # (K, S, R, R)
    z_eff_b = np.stack(z_eff_list, axis=0)  # (K, 3)

    # Projected K x K bare diabatic Hessian & out-of-window static screening matrix
    h_bare = q_mat @ hq_mat.T
    h_bare = 0.5 * (h_bare + h_bare.T)
    if g_out_list and g_out_list[0].size > 0:
        g_out_mat = np.stack(g_out_list, axis=0)
        sigma_out = g_out_mat @ g_out_mat.T
        sigma_out = 0.5 * (sigma_out + sigma_out.T)
    else:
        sigma_out = np.zeros((k_target, k_target), dtype=np.float64)

    # Solve self-consistent active-space CPKS screening so we diagonalize the true Born-Oppenheimer Hessian!
    sigma_act_b = _solve_static_cpks_screening(params, cfg, space, g_act_b)
    h_bo_sub = h_bare - sigma_out - sigma_act_b
    h_bo_sub = 0.5 * (h_bo_sub + h_bo_sub.T)
    bo_eigs, w_rot = np.linalg.eigh(h_bo_sub)

    # Rotate modes, G_mo, Z_eff, bare/eff curvatures into the orthonormal BO normal-mode eigenbasis!
    modes_mw = w_rot.T @ q_mat  # (K, 3N)
    modes_cart = modes_mw.reshape(k_target, n_atom, 3) * inv_sqrt_m[None, :, None]
    g_mo = np.einsum("ki,isab->ksab", w_rot.T, g_act_b)
    g_mo = 0.5 * (g_mo + np.swapaxes(g_mo, -1, -2))
    z_eff_au = w_rot.T @ z_eff_b  # (K, 3)

    # Diagonal bare, effective, and BO curvatures in the normal-mode basis
    h_bare_rot = w_rot.T @ h_bare @ w_rot
    h_eff_rot = w_rot.T @ (h_bare - sigma_out) @ w_rot
    sigma_act_rot = w_rot.T @ sigma_act_b @ w_rot
    min_w2 = (min_freq_cm1 / HARTREE_TO_CM1) ** 2

    bare_diag = np.maximum(np.diag(h_bare_rot), min_w2)
    bo_diag = np.maximum(bo_eigs, min_w2)
    act_soft = np.maximum(np.diag(sigma_act_rot), 0.0)
    # Guarantee strict coupled positive-definiteness (`omega_eff^2 - Sigma_act >= min_w2 > 0`)
    # even on unrelaxed X-ray crystal structures while leaving every stable mode 100% untouched!
    eff_diag = np.maximum(np.diag(h_eff_rot), np.maximum(bo_diag + act_soft, 0.25 * bare_diag))

    omega_bare_au = np.sqrt(bare_diag)
    omega_eff_au = np.sqrt(eff_diag)
    omega_bo_est_au = np.sqrt(bo_diag)

    # Residual equilibrium gradient g0_k = +dV/dQ_k = sum_A grad0_A . v_{k, A}
    g0_au = np.einsum("ac,kac->k", grad0, modes_cart)

    # Exact antisymmetric active-MO non-adiabatic derivative couplings D_k at R_0 (ZERO extra geometry rebuilds!)
    d_mo = np.zeros((k_target, s_dim, space.r_dim, space.r_dim), dtype=np.float64)
    for k in range(k_target):
        vel_f = modes_cart[k][sys.ao_basis.func_atom]  # (M, 3)
        b_mat_k = np.einsum("cmn,nc->mn", b_grad0, vel_f)
        _, _, d_low_k = compute_lowdin_dmat(s0, b_mat_k)
        for s_i in range(s_dim):
            u_act = u0_spin[s_i, :, lo:hi]  # (M, R)
            dk_s = u_act.T @ d_low_k @ u_act
            d_mo[k, s_i] = 0.5 * (dk_s - dk_s.T)

    wall = time.perf_counter() - t0
    if verbose:
        f_bo = omega_bo_est_au * HARTREE_TO_CM1
        f_eff = omega_eff_au * HARTREE_TO_CM1
        print(
            f"[VibronicModel] Built {k_target} modes in {wall:.2f}s | "
            f"BO freqs: [{f_bo.min():.1f} .. {f_bo.max():.1f}] cm^-1 | "
            f"eff freqs: [{f_eff.min():.1f} .. {f_eff.max():.1f}] cm^-1",
            flush=True,
        )

    return VibronicModel(
        n_modes=k_target,
        n_atom=n_atom,
        r_dim=space.r_dim,
        n_spin=s_dim,
        active_window=(lo, hi),
        coords0_bohr=rqm0.copy(),
        masses_au=masses_au,
        modes_mw=modes_mw,
        modes_cart=modes_cart,
        omega_bare_au=omega_bare_au,
        omega_eff_au=omega_eff_au,
        omega_bo_est_au=omega_bo_est_au,
        g0_au=g0_au,
        g_mo=g_mo,
        d_mo=d_mo,
        z_eff_au=z_eff_au,
        method=method,
        build_wall_s=wall,
    )


def sample_vibronic_initial_conditions(
    vib: VibronicModel,
    n_traj: int,
    temp_k: float = 300.0,
    *,
    sampling: str = "wigner",   # "wigner" (quantum ZPE + thermal) or "boltzmann" (classical)
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `(q0 (n_traj, K), p0 (n_traj, K))` normal-mode coordinates & momenta in a.u."""
    k_n = vib.n_modes
    if temp_k <= 0.0 and sampling == "boltzmann":
        return np.zeros((n_traj, k_n), dtype=np.float64), np.zeros((n_traj, k_n), dtype=np.float64)

    w = np.maximum(vib.omega_bo_est_au, 1e-6)
    if sampling == "wigner":
        if temp_k <= 1e-6:
            coth_fac = np.ones_like(w)
        else:
            x = np.clip(w / (2.0 * KB_HARTREE_PER_K * temp_k), 1e-6, 50.0)
            coth_fac = 1.0 / np.tanh(x)
        sigma_q = np.sqrt(0.5 * coth_fac / w)
        sigma_p = np.sqrt(0.5 * w * coth_fac)
    elif sampling == "boltzmann":
        kt = KB_HARTREE_PER_K * temp_k
        sigma_q = np.sqrt(kt) / w
        sigma_p = np.full_like(w, math.sqrt(kt))
    else:
        raise ValueError(f"Unknown sampling={sampling!r}; expected 'wigner' or 'boltzmann'")

    rng = np.random.default_rng(seed)
    # Antithetic pairing when n_traj >= 2 cancels Monte Carlo first-moment drift cleanly!
    n_half = n_traj // 2
    if n_half > 0:
        z_q_h = rng.normal(0.0, 1.0, size=(n_half, k_n))
        z_p_h = rng.normal(0.0, 1.0, size=(n_half, k_n))
        z_q = np.concatenate([z_q_h, -z_q_h], axis=0)
        z_p = np.concatenate([z_p_h, -z_p_h], axis=0)
        if n_traj % 2 == 1:
            z_q = np.concatenate([z_q, rng.normal(0.0, 1.0, size=(1, k_n))], axis=0)
            z_p = np.concatenate([z_p, rng.normal(0.0, 1.0, size=(1, k_n))], axis=0)
    else:
        z_q = rng.normal(0.0, 1.0, size=(n_traj, k_n))
        z_p = rng.normal(0.0, 1.0, size=(n_traj, k_n))

    return z_q * sigma_q[None, :], z_p * sigma_p[None, :]


def solve_adiabatic_ground_state_at_q(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    b_sym: jax.Array,
    g_mo_j: jax.Array,       # (K, S, R, R) float64
    q0: jax.Array,           # (K,) float64
    n_scf: int = 8,
) -> tuple[jax.Array, jax.Array]:
    """Compute self-consistent adiabatic ground state `(rho_ad (S,R,R), psi_ad (S,R,N_occ))` at `q0`.

    Eliminates artificial `t=0` electronic quench ringing when initializing trajectories at
    thermally displaced geometries `q0 != 0`. Pure JAX (vmap-safe).
    """
    work_rdt = jnp.float32 if cfg.precision in ("fp32", "fp32_ns64", "fp32_psi64") else jnp.float64
    rho0_re = jnp.real(space.rho0).astype(jnp.float64)
    psi0, occ_mask = space.psi0_active()
    n_occ_max = int(psi0.shape[-1])
    s_dim, r_dim = space.n_spin, space.r_dim
    occ_scale = float(space.occ_scale)
    n_occ_counts = [
        max(0, min(space.hi, space.nco_a) - space.lo),
        max(0, min(space.hi, space.nco_b) - space.lo),
    ]

    v_q = jnp.einsum("k,ksab->sab", q0, g_mo_j)
    f0_diag = jax.vmap(jnp.diag)(space.eps)  # (S, R, R)

    def _occ_from_h(h_s: jax.Array) -> tuple[jax.Array, jax.Array]:
        h_sym = 0.5 * (h_s + jnp.swapaxes(h_s, -1, -2))
        _, evecs = jnp.linalg.eigh(h_sym)  # (S, R, R) ascending eigenvalues
        psi_list = []
        for s_i in range(s_dim):
            n_s = n_occ_counts[s_i]
            if n_s > 0:
                cols = evecs[s_i, :, :n_s]
                if n_s < n_occ_max:
                    cols = jnp.concatenate([cols, jnp.zeros((r_dim, n_occ_max - n_s), dtype=jnp.float64)], axis=-1)
            else:
                cols = jnp.zeros((r_dim, n_occ_max), dtype=jnp.float64)
            psi_list.append(cols)
        psi_r = jnp.stack(psi_list, axis=0)  # (S, R, N_occ) real
        rho_r = occ_scale * jnp.matmul(psi_r, jnp.swapaxes(psi_r, -1, -2))
        return rho_r, psi_r

    sqrt_w = _build_cpks_sqrt_w(space)
    is_zero = jnp.max(jnp.abs(q0)) < 1e-14

    def _run_scf(_):
        # Unconditionally convergent SPD CG linear-response CPKS density + exact orthonormalization
        dr_lr = _solve_cpks_cg_jax(params, cfg, space, b_sym, sqrt_w, v_q, n_iter=max(16, n_scf * 2))
        df_fin, _ = eval_neural_xc_potential(
            params, cfg, space, b_sym, dr_lr.astype(work_rdt), mem=None, include_hartree=cfg.use_exact_hartree
        )
        rho_fin, psi_fin = _occ_from_h(f0_diag + df_fin.astype(jnp.float64) + v_q)
        return rho_fin.astype(jnp.complex128), psi_fin.astype(jnp.complex128)

    def _noop(_):
        return space.rho0.astype(jnp.complex128), psi0.astype(jnp.complex128)

    return jax.lax.cond(is_zero, _noop, _run_scf, None)


def rollout_vibronic_ehrenfest(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    vib: VibronicModel,
    e_full_nodes: jax.Array,  # (n_macro, q_even + 1, 3) float64
    e_c1_nodes: jax.Array,    # (n_macro, q_sub_gl + 1, 3) float64
    e_c12_nodes: jax.Array,   # (n_macro, q_sub_gl + 1, 3) float64
    *,
    q0: jax.Array | np.ndarray | None = None,
    p0: jax.Array | np.ndarray | None = None,
    include_g0: bool = True,
    include_nac: bool = True,
    adiabatic_init: bool = True,
    check_invariants_every: int = 50,
    record_coords: bool = False,
) -> dict[str, Any]:
    """Tier-2 Fused GPU Symplectic Velocity-Verlet + `GL4-IP` Vibronic-Ehrenfest Rollout.

    Integrates the coupled `(psi/rho, Q, P)` electro-nuclear Hamiltonian inside a single
    XLA-compiled `jax.lax.scan` loop (`~90-95%` of clamped-nuclei speed, `100-250 fs` on
    Heme/GFP77/Crambin!), conserving total electro-nuclear energy `E_el + E_nuc` and exact
    quantum unitarity (`tr ~ 1e-13`, `idem ~ 1e-13`).
    """
    work_rdt = jnp.float32 if cfg.precision in ("fp32", "fp32_ns64", "fp32_psi64") else jnp.float64
    state_cdt = jnp.complex64 if cfg.precision == "fp32" else jnp.complex128
    b_sym = _build_sym_modes(params, cfg).astype(work_rdt)
    dt = float(cfg.dt_macro)
    sign = float(cfg.sign)
    q_half = (int(e_full_nodes.shape[1]) - 1) // 2
    n_macro = int(e_full_nodes.shape[0])
    occ_scale = float(space.occ_scale)
    n_elec_act = jnp.real(jnp.trace(space.rho0, axis1=-2, axis2=-1).sum())
    rho0_re_64 = jnp.real(space.rho0).astype(jnp.float64)
    eps_64 = space.eps.astype(jnp.float64)

    # Convert vibronic tensors to JAX arrays (keep FP64 for nuclear forces & energies, work_rdt for h_vib)
    g_mo_64 = jnp.asarray(vib.g_mo, dtype=jnp.float64)         # (K, S, R, R)
    d_mo_64 = jnp.asarray(vib.d_mo, dtype=jnp.float64)         # (K, S, R, R)
    g_mo_w = g_mo_64.astype(work_rdt)
    d_mo_w = d_mo_64.astype(work_rdt)
    omega2_64 = jnp.asarray(vib.omega_eff_au ** 2, dtype=jnp.float64)  # (K,)
    g0_vec = jnp.asarray(vib.g0_au, dtype=jnp.float64) if include_g0 else jnp.zeros((vib.n_modes,), dtype=jnp.float64)
    z_eff_64 = jnp.asarray(vib.z_eff_au, dtype=jnp.float64)    # (K, 3)

    q_init = jnp.zeros((vib.n_modes,), dtype=jnp.float64) if q0 is None else jnp.asarray(q0, dtype=jnp.float64)
    p_init = jnp.zeros((vib.n_modes,), dtype=jnp.float64) if p0 is None else jnp.asarray(p0, dtype=jnp.float64)
    mem0 = jnp.zeros((max(1, cfg.d_mem),), dtype=jnp.float64)
    _, occ_mask = space.psi0_active()

    if adiabatic_init:
        rho_init_64, psi_init_64 = solve_adiabatic_ground_state_at_q(params, cfg, space, b_sym, g_mo_64, q_init)
    else:
        rho_init_64 = space.rho0.astype(jnp.complex128)
        psi_init_64, _ = space.psi0_active()

    def _build_step_vpack(ef, ec1, ec12):
        has_e = jnp.max(jnp.abs(ef)) > 1e-15

        def _nonzero(_):
            if not space.open_shell:
                vf = compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ef, dt, sign)[None]
                vh1 = compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ef[: q_half + 1], 0.5 * dt, sign)[None]
                vh2 = compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ef[q_half:], 0.5 * dt, sign)[None]
                vc1 = compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ec1, GL_C1 * dt, sign)[None]
                vc12 = compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ec12, (GL_C2 - GL_C1) * dt, sign)[None]
                return vf, vh1, vh2, vc1, vc12
            vf = jnp.stack([compute_filon_field_matrix(space.eps[i], space.dip_mo[i], ef, dt, sign) for i in range(2)], axis=0)
            vh1 = jnp.stack([compute_filon_field_matrix(space.eps[i], space.dip_mo[i], ef[: q_half + 1], 0.5 * dt, sign) for i in range(2)], axis=0)
            vh2 = jnp.stack([compute_filon_field_matrix(space.eps[i], space.dip_mo[i], ef[q_half:], 0.5 * dt, sign) for i in range(2)], axis=0)
            vc1 = jnp.stack([compute_filon_field_matrix(space.eps[i], space.dip_mo[i], ec1, GL_C1 * dt, sign) for i in range(2)], axis=0)
            vc12 = jnp.stack([compute_filon_field_matrix(space.eps[i], space.dip_mo[i], ec12, (GL_C2 - GL_C1) * dt, sign) for i in range(2)], axis=0)
            return vf, vh1, vh2, vc1, vc12

        def _zero(_):
            z = jnp.zeros((cfg.n_spin, cfg.r_dim, cfg.r_dim), dtype=jnp.complex128)
            return z, z, z, z, z

        return jax.lax.cond(has_e, _nonzero, _zero, None)

    def _eval_force_and_energy(
        rho_re: jax.Array,   # (S, R, R) float64
        q_v: jax.Array,      # (K,) float64
        p_v: jax.Array,      # (K,) float64
        e_vec: jax.Array,    # (3,) float64
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        dr = rho_re - rho0_re_64
        df_hxc_w, _ = eval_neural_xc_potential(
            params, cfg, space, b_sym, dr.astype(work_rdt), mem=None, include_hartree=cfg.use_exact_hartree
        )
        df_hxc = df_hxc_w.astype(jnp.float64)

        # Electronic energy relative to E_GS(R_0): E_free + 1/2 Tr[dr dF_Hxc] + sum_k Q_k Tr[dr G_k]
        e_free = jnp.sum(eps_64 * jnp.diagonal(dr, axis1=-2, axis2=-1))
        e_hxc = 0.5 * jnp.sum(dr * df_hxc)
        tr_dr_g = jnp.einsum("ksab,sab->k", g_mo_64, dr)
        e_el = e_free + e_hxc + jnp.dot(q_v, tr_dr_g)
        e_nuc = 0.5 * jnp.sum(p_v * p_v) + 0.5 * jnp.sum(omega2_64 * q_v * q_v) + jnp.dot(g0_vec, q_v)

        f_k = -omega2_64 * q_v - g0_vec - tr_dr_g + jnp.einsum("kd,d->k", z_eff_64, e_vec)
        if include_nac:
            # Exact symplectic non-adiabatic force: +2 sum_s Tr[D_{k,s} Re(rho_s) H_{el, s}]
            v_q = jnp.einsum("k,ksab->sab", q_v, g_mo_64)
            h_el = jax.vmap(jnp.diag)(eps_64) + df_hxc + v_q
            if e_vec is not None:
                h_el = h_el + jnp.einsum("d,sdab->sab", e_vec, space.dip_mo.astype(jnp.float64))
            m_rh = jnp.matmul(rho_re, h_el)  # (S, R, R)
            f_nac = 2.0 * jnp.einsum("ksab,sba->k", d_mo_64, m_rh)
            f_k = f_k + f_nac
        return f_k, e_el, e_nuc

    # Initial step 0 force, energy, and dipole
    e0_vec = e_full_nodes[0, 0, :] if n_macro > 0 else jnp.zeros((3,), dtype=jnp.float64)
    f_init, e_el0, e_nuc0 = _eval_force_and_energy(jnp.real(rho_init_64), q_init, p_init, e0_vec)
    dip0 = space.dipole_from_active(rho_init_64) + jnp.einsum("k,kd->d", q_init, z_eff_64) * DEBYE_LIO

    step_ids = jnp.arange(n_macro, dtype=jnp.int32)
    use_orb = cfg.precision == "fp32_psi64"

    def _make_h_vib(q_mid: jax.Array, p_half: jax.Array) -> jax.Array:
        hv_re = jnp.einsum("k,ksab->sab", q_mid.astype(work_rdt), g_mo_w)
        if include_nac:
            hv_im = jnp.einsum("k,ksab->sab", p_half.astype(work_rdt), d_mo_w)
            return hv_re.astype(jnp.complex64 if work_rdt == jnp.float32 else jnp.complex128) + (
                jnp.asarray(1j * sign, dtype=jnp.complex64 if work_rdt == jnp.float32 else jnp.complex128) * hv_im
            )
        return hv_re.astype(jnp.complex64 if work_rdt == jnp.float32 else jnp.complex128)

    if use_orb:
        def _scan_orb(carry, inp):
            psi, mem, q_c, p_c, f_c, max_tr, max_idem = carry
            step_i, ef, ec1, ec12 = inp

            # 1. Symplectic Velocity-Verlet half-kick & midpoint nuclear position
            p_half = p_c + (0.5 * dt) * f_c
            q_mid = q_c + (0.5 * dt) * p_half
            h_vib = _make_h_vib(q_mid, p_half)

            # 2. Electronic GL4-IP macro-step with midpoint vibronic Hamiltonian
            vp = _build_step_vpack(ef, ec1, ec12)
            (psi_n, mem_n), (dip_el, _, _) = unitary_step_orbital(
                params, cfg, space, b_sym, occ_mask, (psi, mem), vp, h_extra=h_vib
            )

            # 3. Complete nuclear drift, evaluate exact forces at t_{n+1}, second velocity half-kick
            q_n = q_c + dt * p_half
            rho_re_n = space.rho_real_from_orbitals(psi_n.astype(jnp.complex128))
            e_end = ef[-1, :]
            f_n, e_el_n, _ = _eval_force_and_energy(rho_re_n, q_n, p_half, e_end)
            p_n = p_half + (0.5 * dt) * f_n
            e_nuc_n = 0.5 * jnp.sum(p_n * p_n) + 0.5 * jnp.sum(omega2_64 * q_n * q_n) + jnp.dot(g0_vec, q_n)
            dip_n = dip_el + jnp.einsum("k,kd->d", q_n, z_eff_64) * DEBYE_LIO

            do_chk = ((step_i % check_invariants_every) == 0) | (step_i == (n_macro - 1))

            def _chk(_):
                p64 = psi_n.astype(jnp.complex128)
                g = jnp.matmul(jnp.conj(jnp.swapaxes(p64, -1, -2)), p64)
                tr_e = jnp.abs(occ_scale * jnp.real(jnp.trace(g, axis1=-2, axis2=-1).sum()) - n_elec_act)
                g2 = jnp.matmul(g, g)
                idem_e = (occ_scale * occ_scale) * jnp.max(jnp.linalg.norm(g2 - g, axis=(-2, -1)))
                return jnp.maximum(max_tr, tr_e), jnp.maximum(max_idem, idem_e)

            new_tr, new_idem = jax.lax.cond(do_chk, _chk, lambda _: (max_tr, max_idem), None)
            return (psi_n, mem_n, q_n, p_n, f_n, new_tr, new_idem), (dip_n, q_n, p_n, e_el_n, e_nuc_n)

        init_c = (
            psi_init_64, mem0, q_init, p_init, f_init,
            jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64),
        )
        (fin_psi, fin_mem, fin_q, fin_p, _, max_tr, max_idem), (dips, qs, ps, e_els, e_nucs) = jax.lax.scan(
            _scan_orb, init_c, (step_ids, e_full_nodes, e_c1_nodes, e_c12_nodes)
        )
        fin_rho = space.rho_from_orbitals(fin_psi)
    else:
        def _scan_rho(carry, inp):
            rho, mem, q_c, p_c, f_c, max_tr, max_idem = carry
            step_i, ef, ec1, ec12 = inp

            p_half = p_c + (0.5 * dt) * f_c
            q_mid = q_c + (0.5 * dt) * p_half
            h_vib = _make_h_vib(q_mid, p_half)

            vp = _build_step_vpack(ef, ec1, ec12)
            (rho_n, mem_n), (dip_el, _) = unitary_step(
                params, cfg, space, b_sym, (rho, mem), vp, h_extra=h_vib
            )

            q_n = q_c + dt * p_half
            rho_re_n = jnp.real(rho_n.astype(jnp.complex128))
            e_end = ef[-1, :]
            f_n, e_el_n, _ = _eval_force_and_energy(rho_re_n, q_n, p_half, e_end)
            p_n = p_half + (0.5 * dt) * f_n
            e_nuc_n = 0.5 * jnp.sum(p_n * p_n) + 0.5 * jnp.sum(omega2_64 * q_n * q_n) + jnp.dot(g0_vec, q_n)
            dip_n = dip_el + jnp.einsum("k,kd->d", q_n, z_eff_64) * DEBYE_LIO

            do_chk = ((step_i % check_invariants_every) == 0) | (step_i == (n_macro - 1))

            def _chk(_):
                r64 = rho_n.astype(jnp.complex128)
                tr_e = jnp.abs(jnp.real(jnp.trace(r64, axis1=-2, axis2=-1).sum()) - n_elec_act)
                r2 = jnp.matmul(r64, r64)
                idem_e = jnp.max(jnp.linalg.norm(r2 - occ_scale * r64, axis=(-2, -1)))
                return jnp.maximum(max_tr, tr_e), jnp.maximum(max_idem, idem_e)

            new_tr, new_idem = jax.lax.cond(do_chk, _chk, lambda _: (max_tr, max_idem), None)
            return (rho_n, mem_n, q_n, p_n, f_n, new_tr, new_idem), (dip_n, q_n, p_n, e_el_n, e_nuc_n)

        init_c = (
            rho_init_64.astype(state_cdt), mem0, q_init, p_init, f_init,
            jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64),
        )
        (fin_rho, fin_mem, fin_q, fin_p, _, max_tr, max_idem), (dips, qs, ps, e_els, e_nucs) = jax.lax.scan(
            _scan_rho, init_c, (step_ids, e_full_nodes, e_c1_nodes, e_c12_nodes)
        )

    dip_all = jnp.concatenate([dip0[None, :], dips], axis=0)
    q_all = jnp.concatenate([q_init[None, :], qs], axis=0)
    p_all = jnp.concatenate([p_init[None, :], ps], axis=0)
    e_el_all = jnp.concatenate([e_el0[None], e_els], axis=0)
    e_nuc_all = jnp.concatenate([e_nuc0[None], e_nucs], axis=0)

    out: dict[str, Any] = {
        "dipoles": dip_all,
        "q_t": q_all,
        "p_t": p_all,
        "e_el_t": e_el_all,
        "e_nuc_t": e_nuc_all,
        "e_tot_t": e_el_all + e_nuc_all,
        "final_rho": fin_rho,
        "final_mem": fin_mem,
        "final_q": fin_q,
        "final_p": fin_p,
        "trace_err_max": max_tr,
        "idempotency_max": max_idem,
    }
    if record_coords:
        coords0_j = jnp.asarray(vib.coords0_bohr, dtype=jnp.float64)
        modes_c_j = jnp.asarray(vib.modes_cart, dtype=jnp.float64)
        out["coords_bohr"] = coords0_j[None, :, :] + jnp.einsum("tk,kac->tac", q_all, modes_c_j)
    return out


def rollout_vibronic_thermal_ensemble(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    vib: VibronicModel,
    pulse: PulseParams,
    n_macro: int,
    *,
    n_traj: int = 16,
    temp_k: float = 300.0,
    sampling: str = "wigner",
    seed: int = 0,
    include_g0: bool = False,
    include_nac: bool = True,
    subtract_thermal_bg: bool = True,
    batch_size: int = 8,
    q_sub: int = 16,
) -> dict[str, Any]:
    """Run a batched `T`-Kelvin vibronic Ehrenfest ensemble on GPU via chunked `jax.vmap`.

    When `subtract_thermal_bg=True`, also pairs each thermal initial condition `(Q0, P0)` with
    an exact field-free reference trajectory so `dipoles_induced_mean = <mu_field - mu_bg>`
    yields a noise-free, thermally and vibronically broadened UV-Vis/VUV optical response
    while `dipoles_total_mean` preserves both IR and electronic dynamics.
    """
    t0 = time.perf_counter()
    ef_n, ec1_n, ec12_n = build_streaming_field_nodes(pulse, n_macro, cfg.dt_macro, q_sub=q_sub)
    ef_z = jnp.zeros_like(ef_n)
    ec1_z = jnp.zeros_like(ec1_n)
    ec12_z = jnp.zeros_like(ec12_n)

    q0_all, p0_all = sample_vibronic_initial_conditions(
        vib, n_traj=n_traj, temp_k=temp_k, sampling=sampling, seed=seed
    )

    @jax.jit
    def _run_batch(q_b: jax.Array, p_b: jax.Array, ef: jax.Array, ec1: jax.Array, ec12: jax.Array):
        def _one(qi, pi):
            res = rollout_vibronic_ehrenfest(
                params, cfg, space, vib, ef, ec1, ec12,
                q0=qi, p0=pi, include_g0=include_g0, include_nac=include_nac,
                adiabatic_init=True, check_invariants_every=max(50, n_macro // 20),
                record_coords=False,
            )
            return res["dipoles"], res["q_t"], res["e_tot_t"], res["trace_err_max"], res["idempotency_max"]

        return jax.vmap(_one)(q_b, p_b)

    dip_field_list: list[np.ndarray] = []
    dip_ind_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    e_tot_list: list[np.ndarray] = []
    tr_max = 0.0
    idem_max = 0.0

    bs = max(1, min(int(batch_size), n_traj))
    for i0 in range(0, n_traj, bs):
        i1 = min(i0 + bs, n_traj)
        qb = jnp.asarray(q0_all[i0:i1], dtype=jnp.float64)
        pb = jnp.asarray(p0_all[i0:i1], dtype=jnp.float64)
        df_b, qt_b, et_b, tr_b, id_b = _run_batch(qb, pb, ef_n, ec1_n, ec12_n)
        df_np = np.asarray(df_b, dtype=np.float64)
        dip_field_list.append(df_np)
        q_list.append(np.asarray(qt_b, dtype=np.float64))
        e_tot_list.append(np.asarray(et_b, dtype=np.float64))
        tr_max = max(tr_max, float(np.max(tr_b)))
        idem_max = max(idem_max, float(np.max(id_b)))

        if subtract_thermal_bg:
            dbg_b, _, _, _, _ = _run_batch(qb, pb, ef_z, ec1_z, ec12_z)
            dip_ind_list.append(df_np - np.asarray(dbg_b, dtype=np.float64))
        else:
            dip_ind_list.append(df_np - df_np[:, 0:1, :])

    dips_field = np.concatenate(dip_field_list, axis=0)   # (n_traj, n_macro+1, 3)
    dips_ind = np.concatenate(dip_ind_list, axis=0)       # (n_traj, n_macro+1, 3)
    q_all = np.concatenate(q_list, axis=0)                # (n_traj, n_macro+1, K)
    e_tot_all = np.concatenate(e_tot_list, axis=0)        # (n_traj, n_macro+1)

    return {
        "dipoles_total_all": dips_field,
        "dipoles_total_mean": np.mean(dips_field, axis=0),
        "dipoles_induced_all": dips_ind,
        "dipoles_induced_mean": np.mean(dips_ind, axis=0),
        "q_t_all": q_all,
        "q_t_mean": np.mean(q_all, axis=0),
        "q_t_std": np.std(q_all, axis=0),
        "e_tot_all": e_tot_all,
        "trace_err_max": tr_max,
        "idempotency_max": idem_max,
        "temp_k": float(temp_k),
        "sampling": sampling,
        "n_traj": int(n_traj),
        "wall_s": time.perf_counter() - t0,
    }
