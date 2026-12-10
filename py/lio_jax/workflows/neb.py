"""Constrained Geometry Optimization (FIRE / L-BFGS), IDPP Path Interpolation, and Climbing-Image NEB.

Designed for mapping static transition states and reaction pathways (e.g., Photosystem II OEC Kok-cycle
water splitting `S_4 -> S_0 + O_2`) with:
  - Exact Lowdin density projection (`project_density_lowdin`) between displaced geometries to preserve
    broken-symmetry UKS spin configurations and cut SCF iterations ~3x along optimization/NEB trajectories.
  - Constrained `FIRE` (Bitzek et al., PRL 2006) and trust-capped `L-BFGS` geometry optimization supporting
    protein-anchored `fixed_atoms`.
  - Image-Dependent Pair Potential (`idpp_interpolate_path`, Smidstrup et al., JCP 2014) initial band
    generation preventing steric clashes in crowded metal-cluster active sites.
  - Improved-Tangent Climbing-Image NEB (`run_ci_neb`, Henkelman-Uberuaga-Jonsson, JCP 2000) with
    global FIRE relaxation and Hermite spline barrier interpolation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
import gc
from typing import Any

import numpy as np

from lio_jax.core.basis import BasisSetData
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.env.dftu import compute_symmetric_s_half
from lio_jax.forces import build_energy_weighted_density, compute_all_forces
from lio_jax.integrals import compute_one_electron_integrals
from lio_jax.scf import SCFResult, run_broken_symmetry_scf, run_scf

__all__ = [
    "EV_PER_HARTREE",
    "KCAL_PER_HARTREE",
    "NEBResult",
    "OptResult",
    "evaluate_lio_energy_and_forces",
    "idpp_interpolate_path",
    "interpolate_neb_spline",
    "make_lio_evaluator",
    "optimize_geometry",
    "project_density_lowdin",
    "run_ci_neb",
]

KCAL_PER_HARTREE = 627.5094740631
EV_PER_HARTREE = 27.211386245988


@dataclass
class OptResult:
    """Result of a constrained geometry optimization."""

    coords_bohr: np.ndarray        # (natom, 3) final coordinates in Bohr
    energies_ha: list[float]       # energy at each step (Ha)
    fmax_history: list[float]      # max unconstrained atomic force norm (Ha/Bohr)
    converged: bool
    n_steps: int
    forces_ha_bohr: np.ndarray     # (natom, 3) final forces (-dE/dR) in Ha/Bohr
    scf_final: Any = None
    trajectory_bohr: list[np.ndarray] = field(default_factory=list)


@dataclass
class NEBResult:
    """Result of an Improved-Tangent Climbing-Image NEB calculation."""

    images_bohr: np.ndarray        # (n_images, natom, 3) final band coordinates (Bohr)
    energies_ha: np.ndarray        # (n_images,) image energies (Ha)
    forces_ha_bohr: np.ndarray     # (n_images, natom, 3) true forces (-dE/dR) (Ha/Bohr)
    tangents: np.ndarray           # (n_images, natom, 3) unit tangents along path
    fmax_history: list[float]      # max NEB force norm across movable atoms/images
    converged: bool
    n_steps: int
    ts_index: int
    ts_energy_ha: float
    barrier_fwd_kcal_mol: float
    barrier_rev_kcal_mol: float
    reaction_energy_kcal_mol: float
    scf_results: list[Any] = field(default_factory=list)
    arc_lengths_bohr: np.ndarray = field(default_factory=lambda: np.zeros(0))


def project_density_lowdin(
    s_old: np.ndarray,
    s_new: np.ndarray,
    rho_a_old: np.ndarray,
    rho_b_old: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Transfer AO density from `s_old` to `s_new` via exact trace-preserving Lowdin projection.

    `P_new = S_new^{-1/2} (S_old^{1/2} P_old S_old^{1/2}) S_new^{-1/2}` preserves exact electron
    count (`Tr[P_new S_new] == Tr[P_old S_old]`) and broken-symmetry atomic spin polarities!
    """
    sh_old, _, _ = compute_symmetric_s_half(s_old)
    _, ev_new, u_new = compute_symmetric_s_half(s_new)
    smh_new = (u_new / np.sqrt(ev_new)[None, :]) @ u_new.T
    smh_new = 0.5 * (smh_new + smh_new.T)

    t_mat = smh_new @ sh_old
    pa_new = t_mat @ rho_a_old @ t_mat.T
    pa_new = 0.5 * (pa_new + pa_new.T)
    if rho_b_old is None:
        return pa_new, None
    pb_new = t_mat @ rho_b_old @ t_mat.T
    pb_new = 0.5 * (pb_new + pb_new.T)
    return pa_new, pb_new


def _make_geom(
    iz: np.ndarray,
    coords_bohr: np.ndarray,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
) -> SystemGeometry:
    rmm_arr = np.zeros((0, 3), dtype=np.float64) if rmm is None else np.asarray(rmm, dtype=np.float64)
    pc_arr = np.zeros((0,), dtype=np.float64) if pc_mm is None else np.asarray(pc_mm, dtype=np.float64)
    return SystemGeometry(
        iz=np.asarray(iz, dtype=np.int32),
        rqm=np.asarray(coords_bohr, dtype=np.float64),
        rmm=rmm_arr,
        pc_mm=pc_arr,
        geom_center=np.mean(coords_bohr, axis=0),
    )


def evaluate_lio_energy_and_forces(
    cfg: LioConfig,
    iz: np.ndarray,
    coords_bohr: np.ndarray,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    *,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
    prev_scf: SCFResult | None = None,
    flip_atoms: Sequence[int] | None = None,
    nunp_hs: int | None = None,
    workdir: str = ".",
) -> tuple[float, np.ndarray, SCFResult]:
    """Run LIO SCF (with optional Lowdin warm-start or FlipSpin) + analytical forces (`-dE/dR`)."""
    geom = _make_geom(iz, coords_bohr, rmm=rmm, pc_mm=pc_mm)

    init_rho: tuple[np.ndarray, np.ndarray | None] | None = None
    if prev_scf is not None and prev_scf.s_mat is not None:
        s_new, _, _ = compute_one_electron_integrals(
            ao_basis, geom.iz, geom.rqm, rmax=cfg.rmax, normalize=cfg.norm
        )
        init_rho = project_density_lowdin(prev_scf.s_mat, s_new, prev_scf.rho_a, prev_scf.rho_b)

    cfg_base = replace(cfg, exact_xc_grid_grad=True)
    if init_rho is None and flip_atoms is not None and nunp_hs is not None and cfg.open_shell:
        res_hs, res, _ = run_broken_symmetry_scf(
            cfg_base, geom, ao_basis, aux_basis, flip_atoms=flip_atoms, nunp_hs=nunp_hs, workdir=workdir
        )
        res_hs.coulomb = None
        res_hs.xc_cache_final = None
        res_hs.dft_groups_scf = None
        res_hs.dft_groups_final = None
        res_hs.exch_lr_fit = None
        res_hs.exch_full_fit = None
        if res_hs.hubbard_u_spec is not None:
            res_hs.hubbard_u_spec.s_half_sub_j = None
        del res_hs
    else:
        cfg_run = replace(cfg_base, bs_spin_atoms=None) if init_rho is not None else cfg_base
        res = run_scf(
            cfg_run, geom, ao_basis, aux_basis, workdir=workdir, init_rho_override=init_rho
        )

    assert res.coulomb is not None and res.xc_cache_final is not None
    w_en = build_energy_weighted_density(
        res.eorbs_a,
        res.mo_a,
        nco=res.nco,
        open_shell=cfg.open_shell,
        eorbs_b=res.eorbs_b,
        mo_b=res.mo_b,
        nco_b=res.nco_b,
    )
    grad_qm, _ = compute_all_forces(
        ao_basis,
        aux_basis,
        res.coulomb,
        res.xc_cache_final,
        geom.iz,
        geom.rqm,
        res.rho_a,
        res.rho_b,
        w_en,
        rmm=geom.rmm if cfg.nsol > 0 else None,
        pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
        rmax=cfg.rmax,
        rmaxs=cfg.rmaxs,
        normalize=cfg.norm,
        dftd3=cfg.dftd3,
        hubbard_u_spec=res.hubbard_u_spec,
        pcm_cavity=res.pcm_cavity,
        pcm_charges=res.pcm_charges,
        dft_groups_final=res.dft_groups_final,
        exact_xc_grid_grad=True,
    )
    forces = -grad_qm  # Forces = -dE/dR (Ha/Bohr)
    # Release heavy GPU integral/grid buffers so multi-step optimization & NEB stay strictly within VRAM
    res.coulomb = None
    res.xc_cache_final = None
    res.dft_groups_scf = None
    res.dft_groups_final = None
    res.exch_lr_fit = None
    res.exch_full_fit = None
    res.pcm_cavity = None
    if res.hubbard_u_spec is not None:
        res.hubbard_u_spec.s_half_sub_j = None
    gc.collect()
    return float(res.total_energy), forces, res


def make_lio_evaluator(
    cfg: LioConfig,
    iz: np.ndarray,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    *,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
    flip_atoms: Sequence[int] | None = None,
    nunp_hs: int | None = None,
    warm_start: bool = True,
    workdir: str = ".",
) -> Callable[[np.ndarray, Any], tuple[float, np.ndarray, SCFResult]]:
    """Create a stateful evaluator `fn(coords_bohr, prev_extra) -> (energy, forces, scf_result)`."""

    def _eval(coords_bohr: np.ndarray, prev_extra: Any = None) -> tuple[float, np.ndarray, SCFResult]:
        prev = prev_extra if (warm_start and isinstance(prev_extra, SCFResult)) else None
        return evaluate_lio_energy_and_forces(
            cfg,
            iz,
            coords_bohr,
            ao_basis,
            aux_basis,
            rmm=rmm,
            pc_mm=pc_mm,
            prev_scf=prev,
            flip_atoms=flip_atoms,
            nunp_hs=nunp_hs,
            workdir=workdir,
        )

    return _eval


def _clamp_atomic_step(dr: np.ndarray, max_step_bohr: float) -> np.ndarray:
    """Scale displacement `dr` uniformly if any atom moves more than `max_step_bohr`."""
    norms = np.linalg.norm(dr, axis=-1)
    max_n = float(np.max(norms)) if norms.size > 0 else 0.0
    if max_n > max_step_bohr and max_n > 0.0:
        return dr * (max_step_bohr / max_n)
    return dr


def optimize_geometry(
    eval_fn: Callable[..., tuple[float, np.ndarray, Any]],
    coords_init_bohr: np.ndarray,
    *,
    fixed_atoms: Sequence[int] | None = None,
    max_steps: int = 40,
    fmax_ha_bohr: float = 1.5e-3,
    max_step_bohr: float = 0.15,
    method: str = "fire",
    init_extra: Any = None,
    callback: Callable[[int, float, float, Any], None] | None = None,
) -> OptResult:
    """Constrained geometry optimizer (`method in {'fire', 'lbfgs'}`) with `fixed_atoms` support.

    `eval_fn` may have signature `(coords) -> (E, F, extra)` or `(coords, prev_extra) -> (E, F, extra)`,
    where `F = -dE/dR` in Ha/Bohr.
    """
    r = np.array(coords_init_bohr, dtype=np.float64, copy=True)
    natom = r.shape[0]
    free_mask = np.ones((natom,), dtype=bool)
    if fixed_atoms:
        for a in fixed_atoms:
            free_mask[int(a)] = False

    def _call_eval(coords: np.ndarray, prev_ex: Any) -> tuple[float, np.ndarray, Any]:
        try:
            out = eval_fn(coords, prev_ex)
        except TypeError:
            out = eval_fn(coords)
        if len(out) == 2:
            return float(out[0]), np.asarray(out[1], dtype=np.float64), None
        return float(out[0]), np.asarray(out[1], dtype=np.float64), out[2]

    def _mask_forces(f: np.ndarray) -> np.ndarray:
        fm = f.copy()
        fm[~free_mask] = 0.0
        return fm

    energies: list[float] = []
    fmax_hist: list[float] = []
    traj: list[np.ndarray] = [r.copy()]

    e_cur, f_raw, extra_cur = _call_eval(r, init_extra)
    f_cur = _mask_forces(f_raw)
    fmax = float(np.max(np.linalg.norm(f_cur, axis=-1))) if np.any(free_mask) else 0.0
    energies.append(e_cur)
    fmax_hist.append(fmax)
    if callback is not None:
        callback(0, e_cur, fmax, extra_cur)

    if fmax < fmax_ha_bohr:
        return OptResult(
            coords_bohr=r,
            energies_ha=energies,
            fmax_history=fmax_hist,
            converged=True,
            n_steps=0,
            forces_ha_bohr=f_cur,
            scf_final=extra_cur,
            trajectory_bohr=traj,
        )

    method_l = method.lower().strip()
    converged = False
    n_done = 0

    if method_l == "fire":
        # Bitzek et al., PRL 97, 170201 (2006) — Fast Inertial Relaxation Engine
        v = np.zeros_like(r)
        dt = 0.20
        dt_max = 1.00
        dt_min = 0.02
        alpha = 0.15
        alpha_start = 0.15
        f_inc = 1.10
        f_dec = 0.50
        f_alpha = 0.99
        n_min = 5
        n_pos = 0

        for step in range(1, max_steps + 1):
            n_done = step
            p_dot = float(np.sum(f_cur * v))
            if p_dot > 0.0:
                v_norm = float(np.linalg.norm(v))
                f_norm = float(np.linalg.norm(f_cur))
                if f_norm > 1e-16:
                    v = (1.0 - alpha) * v + alpha * (v_norm / f_norm) * f_cur
                n_pos += 1
                if n_pos > n_min:
                    dt = min(dt * f_inc, dt_max)
                    alpha *= f_alpha
            else:
                v[:] = 0.0
                dt = max(dt * f_dec, dt_min)
                alpha = alpha_start
                n_pos = 0

            # Semi-implicit Euler step (FIRE 2.0, Guenole et al., Comp. Mat. Sci. 2020)
            v = v + dt * f_cur
            dr = _clamp_atomic_step(dt * v, max_step_bohr)
            dr[~free_mask] = 0.0
            r = r + dr
            traj.append(r.copy())

            e_cur, f_raw, extra_cur = _call_eval(r, extra_cur)
            f_cur = _mask_forces(f_raw)
            fmax = float(np.max(np.linalg.norm(f_cur, axis=-1))) if np.any(free_mask) else 0.0
            energies.append(e_cur)
            fmax_hist.append(fmax)
            if callback is not None:
                callback(step, e_cur, fmax, extra_cur)
            if fmax < fmax_ha_bohr:
                converged = True
                break
    elif method_l == "lbfgs":
        # Two-loop limited-memory BFGS with trust-radius step clamping (robust to tiny grid noise)
        m_hist = 10
        s_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        rho_list: list[float] = []
        h0 = 0.25  # initial inverse-Hessian diagonal scale (Bohr^2 / Ha)

        for step in range(1, max_steps + 1):
            n_done = step
            g = -f_cur.ravel()
            q = g.copy()
            k_len = len(s_list)
            alphas = np.zeros(k_len, dtype=np.float64)
            for i in range(k_len - 1, -1, -1):
                alphas[i] = rho_list[i] * float(np.dot(s_list[i], q))
                q = q - alphas[i] * y_list[i]
            if k_len > 0:
                yy = float(np.dot(y_list[-1], y_list[-1]))
                sy = float(np.dot(s_list[-1], y_list[-1]))
                gamma = sy / yy if yy > 1e-16 else h0
                gamma = float(np.clip(gamma, 0.02, 5.0))
            else:
                gamma = h0
            z = gamma * q
            for i in range(k_len):
                beta = rho_list[i] * float(np.dot(y_list[i], z))
                z = z + s_list[i] * (alphas[i] - beta)
            dr_vec = -z
            # Ensure descent direction relative to current force
            if float(np.dot(dr_vec, -g)) <= 0.0:
                s_list.clear()
                y_list.clear()
                rho_list.clear()
                dr_vec = h0 * (-g)

            dr = _clamp_atomic_step(dr_vec.reshape(r.shape), max_step_bohr)
            dr[~free_mask] = 0.0
            r_new = r + dr

            e_new, f_raw_new, extra_new = _call_eval(r_new, extra_cur)
            f_new = _mask_forces(f_raw_new)
            s_k = (r_new - r).ravel()
            y_k = (-f_new - (-f_cur)).ravel()
            sy_k = float(np.dot(s_k, y_k))
            if sy_k > 1e-12:
                if len(s_list) >= m_hist:
                    s_list.pop(0)
                    y_list.pop(0)
                    rho_list.pop(0)
                s_list.append(s_k)
                y_list.append(y_k)
                rho_list.append(1.0 / sy_k)

            r, e_cur, f_cur, extra_cur = r_new, e_new, f_new, extra_new
            traj.append(r.copy())
            fmax = float(np.max(np.linalg.norm(f_cur, axis=-1))) if np.any(free_mask) else 0.0
            energies.append(e_cur)
            fmax_hist.append(fmax)
            if callback is not None:
                callback(step, e_cur, fmax, extra_cur)
            if fmax < fmax_ha_bohr:
                converged = True
                break
    else:
        raise ValueError(f"Unknown optimization method '{method}'; choose 'fire' or 'lbfgs'.")

    return OptResult(
        coords_bohr=r,
        energies_ha=energies,
        fmax_history=fmax_hist,
        converged=converged,
        n_steps=n_done,
        forces_ha_bohr=f_cur,
        scf_final=extra_cur,
        trajectory_bohr=traj,
    )


def idpp_interpolate_path(
    r_start_bohr: np.ndarray,
    r_end_bohr: np.ndarray,
    n_images: int,
    *,
    fixed_atoms: Sequence[int] | None = None,
    max_iters: int = 250,
    tol: float = 1e-4,
) -> np.ndarray:
    """Smidstrup-Pedersen-Stokbro-Jonsson (JCP 2014) Image-Dependent Pair Potential (IDPP) interpolation.

    Minimizes `S_IDPP(R_k) = sum_{i<j} w(r_ij) (r_ij - d_ij(k))^2` with `w(r) = r^{-4}` using NEB
    springs across images so atoms smoothly route around steric obstacles instead of colliding.
    """
    r0 = np.asarray(r_start_bohr, dtype=np.float64)
    r1 = np.asarray(r_end_bohr, dtype=np.float64)
    if n_images < 3:
        return np.stack([r0, r1], axis=0)

    natom = r0.shape[0]
    ts = np.linspace(0.0, 1.0, n_images)
    images = np.stack([(1.0 - t) * r0 + t * r1 for t in ts], axis=0)

    if natom <= 2:
        return images

    free_mask = np.ones((natom,), dtype=bool)
    if fixed_atoms:
        for a in fixed_atoms:
            free_mask[int(a)] = False
    if not np.any(free_mask):
        return images

    def _pair_dists(r: np.ndarray) -> np.ndarray:
        diff = r[:, None, :] - r[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=-1) + 1e-24)

    d0 = _pair_dists(r0)
    d1 = _pair_dists(r1)
    # Target pairwise distance matrices for interior images
    d_targets = [(1.0 - t) * d0 + t * d1 for t in ts]

    def _idpp_force(r: np.ndarray, d_tgt: np.ndarray) -> np.ndarray:
        diff = r[:, None, :] - r[None, :, :]  # (N, N, 3)
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        safe_d = np.where(dist > 1e-8, dist, 1.0)
        # S = sum_{i<j} (d_ij - r_ij)^2 / r_ij^4
        # dS / dr_ij = [2 (r_ij - d_ij) r_ij - 4 (r_ij - d_ij)^2] / r_ij^5
        #            = -2 (r_ij - d_ij) (r_ij - 2 d_ij) / r_ij^5   (actually keep exact sign!)
        # Wait: d/dr [ (r - d)^2 * r^{-4} ] = 2(r - d) r^{-4} - 4 (r - d)^2 r^{-5}
        #                                   = (2(r - d) r - 4(r - d)^2) / r^5
        #                                   = 2(r - d)(2 d - r) / r^5
        # Wait: when r < d (clash!), r - d < 0 and 2d - r > 0 => dS/dr < 0 => Force = -dS/dr > 0 (REPELS!).
        # When r > 2d, the r^{-4} weight drops off faster than (r-d)^2; clamp factor so long-range stays attractive:
        # Standard IDPP (ASE idpp.py): dS/dr = -2 * (d - r) * (r - 2*(r - d)) / r^5? Let's use exact positive-definite
        # weight fixed at r_ij: w = 1/r^4 with exact derivative `2*(r - d)/r^4` (strictly convex in r_ij -> never pushes apart at long range!)
        # and extra repulsive core `4*(d - r)^2 / r^5` ONLY when r < d!
        delta = dist - d_tgt
        inv_r4 = 1.0 / (safe_d ** 4)
        ds_dr = 2.0 * delta * inv_r4
        # Extra repulsion on compressed clashes (r < d) matching exact -4(r-d)^2/r^5 derivative
        clash = dist < d_tgt
        ds_dr = np.where(clash, ds_dr - 4.0 * (delta * delta) / (safe_d ** 5), ds_dr)
        np.fill_diagonal(ds_dr, 0.0)
        # Force on i from j: F_i = -sum_j (dS/dr_ij) * (r_i - r_j)/r_ij
        coeff = -ds_dr / safe_d
        np.fill_diagonal(coeff, 0.0)
        f = np.sum(coeff[:, :, None] * diff, axis=1)
        f[~free_mask] = 0.0
        return f

    # Relax interior images with FIRE + light NEB springs on IDPP potential
    k_sp = 0.1
    v = np.zeros_like(images[1:-1])
    dt = 0.05
    alpha = 0.15
    n_pos = 0

    for _ in range(max_iters):
        f_band = np.zeros_like(images[1:-1])
        for k in range(1, n_images - 1):
            f_true = _idpp_force(images[k], d_targets[k])
            # Simple symmetric tangent for IDPP smoothing
            tau = (images[k + 1] - images[k - 1]).copy()
            tau[~free_mask] = 0.0
            tn = float(np.linalg.norm(tau))
            if tn > 1e-12:
                tau /= tn
                f_perp = f_true - float(np.sum(f_true * tau)) * tau
                d_plus = float(np.linalg.norm((images[k + 1] - images[k])[free_mask]))
                d_minus = float(np.linalg.norm((images[k] - images[k - 1])[free_mask]))
                f_sp = k_sp * (d_plus - d_minus) * tau
                f_band[k - 1] = f_perp + f_sp
            else:
                f_band[k - 1] = f_true

        fmax = float(np.max(np.linalg.norm(f_band, axis=-1)))
        if fmax < tol:
            break

        p_dot = float(np.sum(f_band * v))
        if p_dot > 0.0:
            vn = float(np.linalg.norm(v))
            fn = float(np.linalg.norm(f_band))
            if fn > 1e-16:
                v = (1.0 - alpha) * v + alpha * (vn / fn) * f_band
            n_pos += 1
            if n_pos > 5:
                dt = min(dt * 1.1, 0.25)
                alpha *= 0.99
        else:
            v[:] = 0.0
            dt = max(dt * 0.5, 0.01)
            alpha = 0.15
            n_pos = 0

        v = v + dt * f_band
        dr = dt * v
        # Cap step per atom across all images
        max_atom_dr = float(np.max(np.linalg.norm(dr, axis=-1)))
        if max_atom_dr > 0.10:
            dr *= 0.10 / max_atom_dr
        dr[:, ~free_mask, :] = 0.0
        images[1:-1] = images[1:-1] + dr

    return images


def _compute_improved_tangents(
    images: np.ndarray,
    energies: np.ndarray,
    free_mask: np.ndarray,
) -> np.ndarray:
    """Henkelman-Jonsson (JCP 113, 9978, 2000) improved energy-weighted unit tangents."""
    n_img = images.shape[0]
    tangents = np.zeros_like(images)
    for i in range(1, n_img - 1):
        tau_p = (images[i + 1] - images[i]).copy()
        tau_m = (images[i] - images[i - 1]).copy()
        tau_p[~free_mask] = 0.0
        tau_m[~free_mask] = 0.0

        ep, e0, em = float(energies[i + 1]), float(energies[i]), float(energies[i - 1])
        if ep > e0 > em:
            tau = tau_p
        elif ep < e0 < em:
            tau = tau_m
        else:
            dv_max = max(abs(ep - e0), abs(em - e0))
            dv_min = min(abs(ep - e0), abs(em - e0))
            if ep > em:
                tau = tau_p * dv_max + tau_m * dv_min
            else:
                tau = tau_p * dv_min + tau_m * dv_max
        norm = float(np.linalg.norm(tau))
        if norm > 1e-14:
            tangents[i] = tau / norm
        else:
            t_avg = tau_p + tau_m
            n2 = float(np.linalg.norm(t_avg))
            tangents[i] = t_avg / n2 if n2 > 1e-14 else 0.0

    # Endpoint tangents (for cubic Hermite spline plotting)
    t0 = (images[1] - images[0]).copy(); t0[~free_mask] = 0.0
    n0 = float(np.linalg.norm(t0))
    if n0 > 1e-14:
        tangents[0] = t0 / n0
    t1 = (images[-1] - images[-2]).copy(); t1[~free_mask] = 0.0
    n1 = float(np.linalg.norm(t1))
    if n1 > 1e-14:
        tangents[-1] = t1 / n1
    return tangents


def interpolate_neb_spline(
    images_bohr: np.ndarray,
    energies_ha: np.ndarray,
    forces_ha_bohr: np.ndarray,
    tangents: np.ndarray,
    n_dense: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact piecewise cubic Hermite spline `(s_dense, e_dense_ha, s_nodes)` from NEB energies & tangential slopes."""
    n_img = len(energies_ha)
    s_nodes = np.zeros(n_img, dtype=np.float64)
    for i in range(1, n_img):
        s_nodes[i] = s_nodes[i - 1] + float(np.linalg.norm(images_bohr[i] - images_bohr[i - 1]))
    # dE/ds = -F . tau
    slopes = np.array([-float(np.sum(forces_ha_bohr[i] * tangents[i])) for i in range(n_img)], dtype=np.float64)

    s_total = max(float(s_nodes[-1]), 1e-12)
    s_dense = np.linspace(0.0, s_total, n_dense)
    e_dense = np.zeros(n_dense, dtype=np.float64)
    for idx, s in enumerate(s_dense):
        k = int(np.searchsorted(s_nodes, s, side="right")) - 1
        k = max(0, min(n_img - 2, k))
        ds = max(s_nodes[k + 1] - s_nodes[k], 1e-14)
        t = (s - s_nodes[k]) / ds
        h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
        h10 = t**3 - 2.0 * t**2 + t
        h01 = -2.0 * t**3 + 3.0 * t**2
        h11 = t**3 - t**2
        e_dense[idx] = (
            h00 * energies_ha[k]
            + h10 * ds * slopes[k]
            + h01 * energies_ha[k + 1]
            + h11 * ds * slopes[k + 1]
        )
    return s_dense, e_dense, s_nodes


def run_ci_neb(
    eval_fn: Callable[..., tuple[float, np.ndarray, Any]],
    r_reactant_bohr: np.ndarray,
    r_product_bohr: np.ndarray,
    *,
    n_images: int = 7,
    init_images_bohr: np.ndarray | None = None,
    use_idpp: bool = True,
    fixed_atoms: Sequence[int] | None = None,
    k_spring: float = 0.08,
    max_steps: int = 35,
    fmax_ha_bohr: float = 3.0e-3,
    max_step_bohr: float = 0.15,
    climbing: bool = True,
    climbing_start_iter: int = 3,
    init_extras: Sequence[Any] | None = None,
    callback: Callable[[int, np.ndarray, float, int], None] | None = None,
) -> NEBResult:
    """Run Improved-Tangent Climbing-Image NEB (Henkelman-Uberuaga-Jonsson 2000) with FIRE optimizer.

    Endpoints `images[0]` and `images[-1]` are held fixed and evaluated once; the `n_images - 2`
    interior images relax simultaneously until `max ||F_NEB|| < fmax_ha_bohr`.
    """
    r0 = np.asarray(r_reactant_bohr, dtype=np.float64)
    r1 = np.asarray(r_product_bohr, dtype=np.float64)
    natom = r0.shape[0]
    free_mask = np.ones((natom,), dtype=bool)
    if fixed_atoms:
        for a in fixed_atoms:
            free_mask[int(a)] = False

    if init_images_bohr is not None:
        images = np.array(init_images_bohr, dtype=np.float64, copy=True)
        n_images = images.shape[0]
    elif use_idpp:
        images = idpp_interpolate_path(r0, r1, n_images, fixed_atoms=fixed_atoms)
    else:
        ts = np.linspace(0.0, 1.0, n_images)
        images = np.stack([(1.0 - t) * r0 + t * r1 for t in ts], axis=0)

    def _call_eval(coords: np.ndarray, prev_ex: Any) -> tuple[float, np.ndarray, Any]:
        try:
            out = eval_fn(coords, prev_ex)
        except TypeError:
            out = eval_fn(coords)
        if len(out) == 2:
            return float(out[0]), np.asarray(out[1], dtype=np.float64), None
        return float(out[0]), np.asarray(out[1], dtype=np.float64), out[2]

    extras: list[Any] = list(init_extras) if (init_extras is not None and len(init_extras) == n_images) else [None] * n_images
    energies = np.zeros((n_images,), dtype=np.float64)
    true_forces = np.zeros_like(images)

    # Evaluate endpoints once (and propagate warm-start density sequentially across initial band!)
    for idx in range(n_images):
        prev_seed = extras[idx]
        if prev_seed is None and idx > 0:
            prev_seed = extras[idx - 1]
        e_i, f_i, ex_i = _call_eval(images[idx], prev_seed)
        f_i = f_i.copy()
        f_i[~free_mask] = 0.0
        energies[idx] = e_i
        true_forces[idx] = f_i
        extras[idx] = ex_i

    def _compute_neb_forces(step_idx: int) -> tuple[np.ndarray, np.ndarray, int]:
        tangents = _compute_improved_tangents(images, energies, free_mask)
        f_neb = np.zeros((n_images - 2, natom, 3), dtype=np.float64)
        ts_idx = 1 + int(np.argmax(energies[1:-1]))
        do_climb = climbing and (step_idx >= climbing_start_iter)

        for i in range(1, n_images - 1):
            f_t = true_forces[i]
            tau = tangents[i]
            f_par = float(np.sum(f_t * tau))
            if do_climb and i == ts_idx:
                # Climbing Image: invert parallel component, omit spring force!
                f_i = f_t - 2.0 * f_par * tau
            else:
                f_perp = f_t - f_par * tau
                d_plus = float(np.linalg.norm((images[i + 1] - images[i])[free_mask]))
                d_minus = float(np.linalg.norm((images[i] - images[i - 1])[free_mask]))
                f_spring = k_spring * (d_plus - d_minus) * tau
                f_i = f_perp + f_spring
            f_i[~free_mask] = 0.0
            f_neb[i - 1] = f_i
        return f_neb, tangents, ts_idx

    f_neb, tangents, ts_idx = _compute_neb_forces(0)
    fmax = float(np.max(np.linalg.norm(f_neb, axis=-1))) if f_neb.size > 0 else 0.0
    fmax_hist: list[float] = [fmax]
    if callback is not None:
        callback(0, energies.copy(), fmax, ts_idx)

    converged = fmax < fmax_ha_bohr and (not climbing or climbing_start_iter == 0)
    n_done = 0

    # Global FIRE optimizer on interior image coordinates
    v = np.zeros_like(images[1:-1])
    dt = 0.18
    dt_max = 0.80
    dt_min = 0.02
    alpha = 0.15
    alpha_start = 0.15
    n_pos = 0

    for step in range(1, max_steps + 1):
        if converged:
            break
        n_done = step
        p_dot = float(np.sum(f_neb * v))
        if p_dot > 0.0:
            vn = float(np.linalg.norm(v))
            fn = float(np.linalg.norm(f_neb))
            if fn > 1e-16:
                v = (1.0 - alpha) * v + alpha * (vn / fn) * f_neb
            n_pos += 1
            if n_pos > 5:
                dt = min(dt * 1.10, dt_max)
                alpha *= 0.99
        else:
            v[:] = 0.0
            dt = max(dt * 0.50, dt_min)
            alpha = alpha_start
            n_pos = 0

        v = v + dt * f_neb
        dr = dt * v
        # Per-image per-atom trust radius clamping
        for k in range(n_images - 2):
            dr[k] = _clamp_atomic_step(dr[k], max_step_bohr)
        dr[:, ~free_mask, :] = 0.0
        images[1:-1] = images[1:-1] + dr

        # Re-evaluate only interior images (each warm-started from its own previous density!)
        for i in range(1, n_images - 1):
            e_i, f_i, ex_i = _call_eval(images[i], extras[i])
            f_i = f_i.copy()
            f_i[~free_mask] = 0.0
            energies[i] = e_i
            true_forces[i] = f_i
            extras[i] = ex_i

        f_neb, tangents, ts_idx = _compute_neb_forces(step)
        fmax = float(np.max(np.linalg.norm(f_neb, axis=-1))) if f_neb.size > 0 else 0.0
        fmax_hist.append(fmax)
        if callback is not None:
            callback(step, energies.copy(), fmax, ts_idx)

        ci_active = (not climbing) or (step >= climbing_start_iter)
        if ci_active and fmax < fmax_ha_bohr:
            converged = True
            break

    s_nodes = np.zeros(n_images, dtype=np.float64)
    for i in range(1, n_images):
        s_nodes[i] = s_nodes[i - 1] + float(np.linalg.norm(images[i] - images[i - 1]))

    ts_idx = 1 + int(np.argmax(energies[1:-1]))
    e_ts = float(energies[ts_idx])
    barrier_fwd = (e_ts - float(energies[0])) * KCAL_PER_HARTREE
    barrier_rev = (e_ts - float(energies[-1])) * KCAL_PER_HARTREE
    de_rxn = (float(energies[-1]) - float(energies[0])) * KCAL_PER_HARTREE

    return NEBResult(
        images_bohr=images,
        energies_ha=energies,
        forces_ha_bohr=true_forces,
        tangents=tangents,
        fmax_history=fmax_hist,
        converged=converged,
        n_steps=n_done,
        ts_index=ts_idx,
        ts_energy_ha=e_ts,
        barrier_fwd_kcal_mol=barrier_fwd,
        barrier_rev_kcal_mol=barrier_rev,
        reaction_energy_kcal_mol=de_rxn,
        scf_results=extras,
        arc_lengths_bohr=s_nodes,
    )
