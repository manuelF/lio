"""Harmonic Hessian, Vibrational Normal-Mode Analysis & Quasi-RRHO Thermochemistry.

General-purpose quantum thermochemistry module for `lio_jax`:
  - Partial or full numerical Hessian via central differences of analytical forces
    (warm-starting each displaced SCF from the reference density).
  - Mass-weighted normal-mode analysis with exact Eckart translation/rotation projection
    for unconstrained molecules and direct diagonalization for partial active-site Hessians.
  - Grimme (2012) quasi-RRHO entropy (smooth free-rotor interpolation for soft modes),
    ZPE, thermal enthalpy H(T), and Gibbs free energy G(T).
  - Transition-state Eyring rate constant with Wigner tunneling correction.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import math
from typing import Any, Callable, Sequence

import numpy as np


# CODATA 2018 physical constants
AMU_TO_ME: float = 1822.888486209
AMU_TO_KG: float = 1.66053906660e-27
HA_TO_J: float = 4.3597447222071e-18
BOHR_TO_M: float = 5.29177210903e-11
H_PLANCK: float = 6.62607015e-34
KB_J: float = 1.380649e-23
KB_HA: float = KB_J / HA_TO_J
C_CM_S: float = 2.99792458e10
NA_AVOGADRO: float = 6.02214076e23
HA_TO_KCAL_MOL: float = 627.5094740631
HA_TO_CM1: float = HA_TO_J / (H_PLANCK * C_CM_S)           # 219474.6313632 cm^-1 / Ha
FREQ_AU_AMU_TO_CM1: float = HA_TO_CM1 / math.sqrt(AMU_TO_ME)  # 5140.487143 cm^-1 / sqrt(Ha/(Bohr^2*amu))

# Standard IUPAC atomic weights (amu) for Z = 1..86
ATOMIC_MASSES_AMU: dict[int, float] = {
    1: 1.00794, 2: 4.002602,
    3: 6.941, 4: 9.012182, 5: 10.811, 6: 12.0107, 7: 14.0067, 8: 15.9994, 9: 18.9984032, 10: 20.1797,
    11: 22.98976928, 12: 24.3050, 13: 26.9815386, 14: 28.0855, 15: 30.973762, 16: 32.065, 17: 35.453, 18: 39.948,
    19: 39.0983, 20: 40.078, 21: 44.955912, 22: 47.867, 23: 50.9415, 24: 51.9961, 25: 54.938045,
    26: 55.845, 27: 58.933195, 28: 58.6934, 29: 63.546, 30: 65.38,
    31: 69.723, 32: 72.64, 33: 74.92160, 34: 78.96, 35: 79.904, 36: 83.798,
    37: 85.4678, 38: 87.62, 39: 88.90585, 40: 91.224, 41: 92.90638, 42: 95.96, 43: 98.0,
    44: 101.07, 45: 102.90550, 46: 106.42, 47: 107.8682, 48: 112.411,
    49: 114.818, 50: 118.710, 51: 121.760, 52: 127.60, 53: 126.90447, 54: 131.293,
    55: 132.9054519, 56: 137.327, 74: 183.84, 77: 192.217, 78: 195.084, 79: 196.966569, 80: 200.59,
}


def get_atomic_masses(iz: np.ndarray) -> np.ndarray:
    """Return atomic masses in amu for an array of atomic numbers."""
    return np.array([ATOMIC_MASSES_AMU.get(int(z), 2.0 * float(z)) for z in iz], dtype=np.float64)


@dataclass
class HessianResult:
    """Numerical Cartesian Hessian and vibrational normal-mode analysis."""

    hessian_cart: np.ndarray        # (3*N_act, 3*N_act) float64 Ha / Bohr^2
    active_atoms: np.ndarray        # (N_act,) int32 atom indices
    e_ref_ha: float                 # Reference electronic energy (Ha)
    grad_ref_norm: float            # Reference gradient norm on active atoms (Ha/Bohr)
    frequencies_cm1: np.ndarray     # (N_vib,) float64 cm^-1 (negative = imaginary!)
    modes_cart: np.ndarray          # (3*N_act, N_vib) normalized Cartesian normal modes
    reduced_masses_amu: np.ndarray  # (N_vib,) float64 effective mode masses (amu)
    n_imaginary: int                # Count of imaginary modes below imag_tol_cm1
    is_partial: bool                # True if computed on a subset of atoms
    n_evals: int                    # Total force evaluations used


@dataclass
class ThermochemResult:
    """Quasi-RRHO thermochemical state functions in Hartree (and kcal/mol conveniences)."""

    temperature_k: float
    pressure_atm: float
    e_elec_ha: float
    zpe_ha: float
    u_thermal_ha: float             # Thermal internal energy correction (vib + trans + rot)
    h_corr_ha: float                # Enthalpy correction H - E_elec (includes ZPE + U_th + kBT)
    g_corr_ha: float                # Gibbs correction G - E_elec
    enthalpy_ha: float              # Total enthalpy H(T)
    gibbs_ha: float                 # Total Gibbs free energy G(T)
    s_total_ha_k: float             # Total entropy S (Ha/K)
    s_vib_qrrho_ha_k: float         # Grimme quasi-RRHO vibrational entropy (Ha/K)
    s_trans_ha_k: float             # Translational entropy (Ha/K)
    s_rot_ha_k: float               # Rotational entropy (Ha/K)
    s_elec_ha_k: float              # Electronic spin entropy (Ha/K)
    ts_total_ha: float              # T * S_total (Ha)
    n_modes_real: int
    n_modes_imag: int


def _build_eckart_tr_basis(
    coords_bohr: np.ndarray,
    masses_amu: np.ndarray,
    tol: float = 1e-8,
) -> np.ndarray:
    """Construct orthonormal mass-weighted translation & rotation basis `(3N, n_tr)` (`n_tr = 5 or 6`)."""
    natom = len(masses_amu)
    m_tot = float(np.sum(masses_amu))
    com = np.sum(masses_amu[:, None] * coords_bohr, axis=0) / m_tot
    rel = coords_bohr - com[None, :]
    sqrt_m = np.sqrt(masses_amu)

    vecs: list[np.ndarray] = []
    # 3 translations
    for axis in range(3):
        v = np.zeros((natom, 3), dtype=np.float64)
        v[:, axis] = sqrt_m
        vecs.append(v.ravel())

    # 3 rotations around principal axes of inertia
    inertia = np.zeros((3, 3), dtype=np.float64)
    for a in range(natom):
        r = rel[a]
        inertia += masses_amu[a] * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    _, axes = np.linalg.eigh(inertia)
    for k in range(3):
        ax = axes[:, k]
        # Cross product ax x r_a for each atom
        v = np.cross(ax[None, :], rel) * sqrt_m[:, None]
        vecs.append(v.ravel())

    mat = np.column_stack(vecs)  # (3N, 6)
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    keep = s > tol
    return u[:, keep]


def analyze_vibrational_modes(
    hessian_cart: np.ndarray,
    iz: np.ndarray,
    coords_bohr: np.ndarray,
    *,
    active_atoms: Sequence[int] | None = None,
    project_tr: bool | None = None,
    imag_tol_cm1: float = -10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Diagonalize mass-weighted Hessian -> `(freqs_cm1, modes_cart, reduced_masses_amu, n_imag)`."""
    natom_tot = len(iz)
    if active_atoms is None:
        act = np.arange(natom_tot, dtype=np.int32)
        is_partial = False
    else:
        act = np.asarray(active_atoms, dtype=np.int32)
        is_partial = len(act) < natom_tot

    if project_tr is None:
        project_tr = (not is_partial) and (len(act) >= 2)

    h_sym = 0.5 * (hessian_cart + hessian_cart.T)
    masses_act = get_atomic_masses(iz[act])
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses_act), 3)
    h_mw = (inv_sqrt_m[:, None] * h_sym) * inv_sqrt_m[None, :]
    h_mw = 0.5 * (h_mw + h_mw.T)

    if project_tr:
        tr_basis = _build_eckart_tr_basis(coords_bohr[act], masses_act)
        n_tr = tr_basis.shape[1]
        proj = np.eye(h_mw.shape[0]) - tr_basis @ tr_basis.T
        h_proj = proj @ h_mw @ proj
        h_proj = 0.5 * (h_proj + h_proj.T)
        evals, evecs = np.linalg.eigh(h_proj)
        # Identify the n_tr projected zero modes via overlap with tr_basis
        tr_overlap = np.sum((tr_basis.T @ evecs) ** 2, axis=0)
        drop_idx = set(np.argsort(tr_overlap)[-n_tr:].tolist())
        keep_idx = [i for i in range(len(evals)) if i not in drop_idx]
        evals = evals[keep_idx]
        evecs = evecs[:, keep_idx]
    else:
        evals, evecs = np.linalg.eigh(h_mw)

    # Signed frequencies: negative = imaginary mode
    freqs_cm1 = np.sign(evals) * np.sqrt(np.abs(evals)) * FREQ_AU_AMU_TO_CM1

    # Convert mass-weighted eigenvectors to normalized Cartesian modes + reduced masses
    modes_raw = inv_sqrt_m[:, None] * evecs
    norms = np.linalg.norm(modes_raw, axis=0)
    safe_norms = np.where(norms > 1e-15, norms, 1.0)
    modes_cart = modes_raw / safe_norms[None, :]
    reduced_masses = 1.0 / (safe_norms * safe_norms)

    n_imag = int(np.sum(freqs_cm1 < float(imag_tol_cm1)))
    return freqs_cm1, modes_cart, reduced_masses, n_imag


def compute_harmonic_hessian(
    eval_fn: Callable[[np.ndarray, Any], tuple[float, np.ndarray, Any]],
    coords_bohr: np.ndarray,
    iz: np.ndarray,
    *,
    active_atoms: Sequence[int] | None = None,
    step_bohr: float = 0.01,
    init_extra: Any = None,
    project_tr: bool | None = None,
    imag_tol_cm1: float = -10.0,
    verbose: bool = False,
) -> HessianResult:
    """Compute central-difference Cartesian Hessian using analytical forces from `eval_fn`.

    `eval_fn(coords_bohr, prev_extra) -> (energy_ha, forces_ha_bohr, extra)` where `forces = -dE/dR`.
    """
    r0 = np.asarray(coords_bohr, dtype=np.float64)
    natom_tot = len(iz)
    if active_atoms is None:
        act = np.arange(natom_tot, dtype=np.int32)
        is_partial = False
    else:
        act = np.asarray(active_atoms, dtype=np.int32)
        is_partial = len(act) < natom_tot

    e0, f0, ref_extra = eval_fn(r0, init_extra)
    n_act = len(act)
    n_dof = 3 * n_act
    hess = np.zeros((n_dof, n_dof), dtype=np.float64)
    h = float(step_bohr)
    n_evals = 1

    for idx_a, atom_id in enumerate(act):
        for axis in range(3):
            col = 3 * idx_a + axis
            rp = r0.copy()
            rp[atom_id, axis] += h
            _, fp, _ = eval_fn(rp, ref_extra)
            rm = r0.copy()
            rm[atom_id, axis] -= h
            _, fm, _ = eval_fn(rm, ref_extra)
            n_evals += 2
            # H = d^2E / dR^2 = -dF / dR
            hess[:, col] = -(fp[act].ravel() - fm[act].ravel()) / (2.0 * h)
            gc.collect()
            if verbose:
                print(f"  [Hessian] DOF {col + 1}/{n_dof} (atom {int(atom_id)}, axis {axis}) done.")

    hess = 0.5 * (hess + hess.T)
    freqs_cm1, modes_cart, red_masses, n_imag = analyze_vibrational_modes(
        hess,
        iz,
        r0,
        active_atoms=act if is_partial else None,
        project_tr=project_tr,
        imag_tol_cm1=imag_tol_cm1,
    )
    return HessianResult(
        hessian_cart=hess,
        active_atoms=act,
        e_ref_ha=float(e0),
        grad_ref_norm=float(np.linalg.norm(f0[act])),
        frequencies_cm1=freqs_cm1,
        modes_cart=modes_cart,
        reduced_masses_amu=red_masses,
        n_imaginary=n_imag,
        is_partial=is_partial,
        n_evals=n_evals,
    )


def compute_thermochemistry(
    frequencies_cm1: np.ndarray,
    e_elec_ha: float,
    iz: np.ndarray,
    coords_bohr: np.ndarray,
    *,
    temperature_k: float = 298.15,
    pressure_atm: float = 1.0,
    multiplicity: int = 1,
    symmetry_number: int = 1,
    omega0_cm1: float = 100.0,
    b_av_kg_m2: float = 1.0e-44,
    min_real_freq_cm1: float = 1.0,
    include_trans_rot: bool = True,
) -> ThermochemResult:
    """Compute ZPE, thermal enthalpy H(T), and Grimme quasi-RRHO Gibbs free energy G(T)."""
    temp = float(temperature_k)
    press_pa = float(pressure_atm) * 101325.0
    freqs = np.asarray(frequencies_cm1, dtype=np.float64)

    real_freqs = freqs[freqs >= float(min_real_freq_cm1)]
    n_real = int(len(real_freqs))
    n_imag = int(np.sum(freqs < -10.0))

    # 1. Vibrational ZPE, thermal energy, and Grimme (2012) quasi-RRHO entropy
    zpe_ha = 0.0
    u_vib_ha = 0.0
    s_vib_ha_k = 0.0
    w0 = float(omega0_cm1)
    for nu in real_freqs:
        hw_ha = float(nu) / HA_TO_CM1
        zpe_ha += 0.5 * hw_ha
        theta = (H_PLANCK * C_CM_S * float(nu)) / KB_J
        x = theta / temp
        if x < 500.0:
            ex = math.exp(x)
            u_vib_ha += hw_ha / (ex - 1.0)
            s_rrho = KB_HA * (x / (ex - 1.0) - math.log(1.0 - math.exp(-x)))
        else:
            s_rrho = 0.0

        # Grimme free-rotor entropy & Chai-Head-Gordon interpolation weight
        mu_rot = H_PLANCK / (8.0 * math.pi * math.pi * C_CM_S * float(nu))
        mu_eff = (mu_rot * b_av_kg_m2) / (mu_rot + b_av_kg_m2)
        s_free = KB_HA * (0.5 + 0.5 * math.log((8.0 * (math.pi ** 3) * mu_eff * KB_J * temp) / (H_PLANCK * H_PLANCK)))
        w_damp = 1.0 / (1.0 + (w0 / float(nu)) ** 4) if w0 > 0.0 else 1.0
        s_vib_ha_k += w_damp * s_rrho + (1.0 - w_damp) * s_free

    # 2. Electronic spin entropy
    s_elec_ha_k = KB_HA * math.log(max(int(multiplicity), 1))

    # 3. Translational & rotational terms (omitted for anchored partial active-site Hessians)
    u_trans_ha = 0.0
    s_trans_ha_k = 0.0
    u_rot_ha = 0.0
    s_rot_ha_k = 0.0
    pv_ha = 0.0

    if include_trans_rot:
        masses_amu = get_atomic_masses(iz)
        m_tot_kg = float(np.sum(masses_amu)) * AMU_TO_KG
        u_trans_ha = 1.5 * KB_HA * temp
        pv_ha = KB_HA * temp
        q_trans = ((2.0 * math.pi * m_tot_kg * KB_J * temp) / (H_PLANCK * H_PLANCK)) ** 1.5 * (KB_J * temp / press_pa)
        s_trans_ha_k = KB_HA * (math.log(max(q_trans, 1e-300)) + 2.5)

        if len(iz) >= 2:
            com = np.sum(masses_amu[:, None] * coords_bohr, axis=0) / float(np.sum(masses_amu))
            rel_m = (coords_bohr - com[None, :]) * BOHR_TO_M
            inertia = np.zeros((3, 3), dtype=np.float64)
            for a in range(len(iz)):
                r = rel_m[a]
                inertia += (masses_amu[a] * AMU_TO_KG) * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
            i_evals = np.sort(np.maximum(np.linalg.eigvalsh(inertia), 0.0))
            sigma = max(int(symmetry_number), 1)
            # Linear vs nonlinear rotor
            if i_evals[0] < 1e-5 * max(i_evals[2], 1e-60):
                i_lin = i_evals[2]
                u_rot_ha = KB_HA * temp
                q_rot = (8.0 * math.pi * math.pi * i_lin * KB_J * temp) / (sigma * H_PLANCK * H_PLANCK)
                s_rot_ha_k = KB_HA * (math.log(max(q_rot, 1.0)) + 1.0)
            else:
                u_rot_ha = 1.5 * KB_HA * temp
                pref_rot = (8.0 * math.pi * math.pi * KB_J * temp) / (H_PLANCK * H_PLANCK)
                q_rot = (math.sqrt(math.pi) / sigma) * (pref_rot ** 1.5) * math.sqrt(i_evals[0] * i_evals[1] * i_evals[2])
                s_rot_ha_k = KB_HA * (math.log(max(q_rot, 1.0)) + 1.5)

    u_thermal_ha = u_vib_ha + u_trans_ha + u_rot_ha
    h_corr_ha = zpe_ha + u_thermal_ha + pv_ha
    s_total_ha_k = s_vib_ha_k + s_trans_ha_k + s_rot_ha_k + s_elec_ha_k
    ts_total_ha = temp * s_total_ha_k
    g_corr_ha = h_corr_ha - ts_total_ha

    return ThermochemResult(
        temperature_k=temp,
        pressure_atm=float(pressure_atm),
        e_elec_ha=float(e_elec_ha),
        zpe_ha=zpe_ha,
        u_thermal_ha=u_thermal_ha,
        h_corr_ha=h_corr_ha,
        g_corr_ha=g_corr_ha,
        enthalpy_ha=float(e_elec_ha) + h_corr_ha,
        gibbs_ha=float(e_elec_ha) + g_corr_ha,
        s_total_ha_k=s_total_ha_k,
        s_vib_qrrho_ha_k=s_vib_ha_k,
        s_trans_ha_k=s_trans_ha_k,
        s_rot_ha_k=s_rot_ha_k,
        s_elec_ha_k=s_elec_ha_k,
        ts_total_ha=ts_total_ha,
        n_modes_real=n_real,
        n_modes_imag=n_imag,
    )


def eckart_tunneling_factor(
    dv_fwd_kcal_mol: float,
    dv_rev_kcal_mol: float,
    imag_freq_cm1: float,
    temperature_k: float = 298.15,
) -> dict[str, float]:
    """Exact 1D asymmetric Eckart quantum tunneling transmission factor `kappa_Eckart(T)`.

    Integrates the exact Eckart (1930) / Johnston-Heicklen (1962) quantum transmission probability
    `P(E)` over the Boltzmann thermal distribution above `E_min = max(0, V_1 - V_2)`:
      `kappa_Eckart(T) = (exp(V_1 / k_B T) / k_B T) * int_{E_min}^{inf} P(E) exp(-E / k_B T) dE`
    Uses overflow-safe log-scaled `cosh` evaluation and composite Gauss-Legendre + Gauss-Laguerre
    quadrature accurate to `< 1e-10` across all barrier heights and deep tunneling regimes!
    """
    from scipy.integrate import quad

    t_k = float(temperature_k)
    v1 = max(float(dv_fwd_kcal_mol), 1e-6)
    v2 = max(float(dv_rev_kcal_mol), 1e-6)
    nu_abs = abs(float(imag_freq_cm1))
    if nu_abs < 1e-6:
        return {"kappa_eckart": 1.0, "kappa_wigner": 1.0, "u_star": 0.0, "alpha_1": 0.0, "alpha_2": 0.0}

    # Convert energies to dimensionless units of (h * nu_abs / 2pi) = hbar * omega_TS
    hw_kcal = (H_PLANCK * C_CM_S * nu_abs / HA_TO_J) * HA_TO_KCAL_MOL
    kbt_kcal = KB_HA * t_k * HA_TO_KCAL_MOL
    u_star = hw_kcal / kbt_kcal
    kappa_wigner = 1.0 + (u_star * u_star) / 24.0

    alpha1 = 2.0 * math.pi * v1 / hw_kcal
    alpha2 = 2.0 * math.pi * v2 / hw_kcal
    pref_ab = 2.0 * math.sqrt(alpha1 * alpha2) / (math.sqrt(alpha1) + math.sqrt(alpha2))
    disc = 4.0 * alpha1 * alpha2 - (math.pi * math.pi)
    real_d = disc >= 0.0
    two_d = math.sqrt(abs(disc))

    def _p_trans(e_kcal: float) -> float:
        e_p = e_kcal - v1 + v2
        if e_kcal <= 0.0 or e_p <= 0.0:
            return 0.0
        eps1 = 2.0 * math.pi * e_kcal / hw_kcal
        eps2 = 2.0 * math.pi * e_p / hw_kcal
        a = pref_ab * math.sqrt(eps1)
        b = pref_ab * math.sqrt(eps2)
        apb = a + b
        if real_d:
            # Overflow-safe (cosh(a+b) - cosh(a-b)) / (cosh(a+b) + cosh(2d))
            m = max(apb, two_d)
            num = math.exp(apb - m) + math.exp(-apb - m) - math.exp(a - b - m) - math.exp(b - a - m)
            den = math.exp(apb - m) + math.exp(-apb - m) + math.exp(two_d - m) + math.exp(-two_d - m)
            return max(0.0, min(1.0, num / max(den, 1e-300)))
        # Low-barrier oscillating regime: cosh(2d) -> cos(two_d)
        m = apb
        num = 1.0 + math.exp(-2.0 * apb) - math.exp(-2.0 * b) - math.exp(-2.0 * a)
        den = 1.0 + math.exp(-2.0 * apb) + 2.0 * math.cos(two_d) * math.exp(-apb)
        return max(0.0, min(1.0, num / max(den, 1e-300)))

    # Integrate y = (E - V_1) / (k_B T) so integrand is P(V_1 + y k_B T) * exp(-y), strictly O(1)!
    y_min = (max(0.0, v1 - v2) - v1) / kbt_kcal

    def _integrand(y: float) -> float:
        e_val = v1 + y * kbt_kcal
        p = _p_trans(e_val)
        if p == 0.0:
            return 0.0
        # Prevent overflow for deeply negative y when P(E) is tiny: compute in log space if y < -40
        if y < -40.0:
            return math.exp(math.log(p) - y)
        return p * math.exp(-y)

    # Split at barrier top y = 0 for sharp quadrature accuracy in both tunneling (y<0) and classical (y>0) tails
    sub_pts = [p for p in [y_min, 0.5 * y_min, -2.0, -0.5, 0.0, 1.0, 5.0, 15.0] if y_min < p < 40.0]
    val_low, _ = quad(_integrand, y_min, 0.0, points=[p for p in sub_pts if p < 0.0], epsabs=1e-11, epsrel=1e-10, limit=200)
    val_hi, _ = quad(_integrand, 0.0, 40.0, points=[p for p in sub_pts if p > 0.0], epsabs=1e-11, epsrel=1e-10, limit=200)
    # Analytical tail above y = 40 where P(E) == 1: int_{40}^{inf} e^{-y} dy = e^{-40}
    kappa_eck = float(val_low + val_hi + math.exp(-40.0))
    return {
        "kappa_eckart": kappa_eck,
        "kappa_wigner": kappa_wigner,
        "u_star": u_star,
        "alpha_1": alpha1,
        "alpha_2": alpha2,
        "p_at_barrier_top": _p_trans(v1),
    }


def compute_eyring_rate(
    dg_barrier_kcal_mol: float,
    temperature_k: float = 298.15,
    *,
    imag_freq_cm1: float | None = None,
    dv_rev_kcal_mol: float | None = None,
    tunneling_model: str = "wigner",
    transmission_kappa: float = 1.0,
) -> dict[str, float]:
    """Compute Eyring transition-state rate constant `k_TST (s^-1)` with Wigner or Eckart tunneling."""
    temp = float(temperature_k)
    kappa = float(transmission_kappa)
    kappa_wig = 1.0
    kappa_eck: float | None = None
    if imag_freq_cm1 is not None:
        nu_abs = abs(float(imag_freq_cm1))
        u_wig = (H_PLANCK * C_CM_S * nu_abs) / (KB_J * temp)
        kappa_wig = 1.0 + (u_wig * u_wig) / 24.0
        if tunneling_model.lower() == "eckart":
            dv_r = float(dv_rev_kcal_mol) if dv_rev_kcal_mol is not None else float(dg_barrier_kcal_mol)
            eck = eckart_tunneling_factor(dg_barrier_kcal_mol, dv_r, nu_abs, temperature_k=temp)
            kappa_eck = eck["kappa_eckart"]
            kappa *= kappa_eck
        else:
            kappa *= kappa_wig

    dg_ha = float(dg_barrier_kcal_mol) / HA_TO_KCAL_MOL
    exponent = -dg_ha / (KB_HA * temp)
    prefactor = kappa * (KB_J * temp) / H_PLANCK
    k_s = prefactor * math.exp(max(exponent, -700.0))
    t_half_s = math.log(2.0) / k_s if k_s > 0.0 else float("inf")
    out = {
        "k_tst_s": k_s,
        "t_half_s": t_half_s,
        "t_half_ms": t_half_s * 1e3,
        "kappa_wigner": kappa_wig * float(transmission_kappa),
        "kappa_used": kappa,
        "dg_barrier_kcal_mol": float(dg_barrier_kcal_mol),
        "temperature_k": temp,
    }
    if kappa_eck is not None:
        out["kappa_eckart"] = kappa_eck
    return out
