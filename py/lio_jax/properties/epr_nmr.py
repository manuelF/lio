"""General ab initio EPR/NMR hyperfine coupling and spin-spin dipolar tensor engine.

Implements exact non-relativistic magnetic-resonance tensors directly from any
open-shell Gaussian AO spin density matrix `P_spin = P_maj - P_min`:
  1. Exact Fermi-contact isotropic hyperfine coupling `A_iso` at arbitrary nuclei.
  2. Exact analytical McMurchie-Davidson Electric-Field-Gradient (EFG) anisotropic
     electron-nuclear hyperfine dipolar tensor `T_dip` (traceless 3x3, machine-precision
     for all `s, p, d, f` Gaussian shells in both Cartesian and spherical representations).
  3. Fragment-resolved distributed-spin electron-electron magnetic dipolar tensor `D_AB`
     and zero-field splitting parameters `(D_ZFS, E_ZFS)` for arbitrary biradicals / radical pairs.
  4. Anderson kinetic-exchange coupling `J_kin` helper linking superexchange couplings to spin dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from lio_jax.core.basis import BasisSetData, build_cart_to_sph_matrix
from lio_jax.core.constants import ANG_DEG, BOHR, CARTESIAN_POWERS, PI
from lio_jax.integrals.hermite import hermite_e_1d_np, hermite_r_3d_np

__all__ = [
    "G_FREE_ELECTRON",
    "MU_B_J_PER_T",
    "MU_N_J_PER_T",
    "PLANCK_H_J_S",
    "BOHR_M",
    "MU0_OVER_4PI",
    "MHZ_PER_MT",
    "MT_PER_MHZ",
    "EPR_PREFACTOR_MHZ",
    "EE_DIPOLAR_MHZ_BOHR3",
    "ISOTOPE_DATA",
    "DEFAULT_ISOTOPE_BY_Z",
    "HyperfineTensorResult",
    "DipolarCouplingResult",
    "compute_ao_values_at_points",
    "compute_efg_traceless_contraction",
    "compute_hyperfine_tensors",
    "compute_lowdin_spin_populations",
    "compute_radical_pair_dipolar_tensor",
    "compute_anderson_exchange_mhz",
]

# Exact CODATA 2018 fundamental physical constants
G_FREE_ELECTRON: float = 2.00231930436256
MU_B_J_PER_T: float = 9.2740100783e-24
MU_N_J_PER_T: float = 5.0507837461e-27
PLANCK_H_J_S: float = 6.62607015e-34
BOHR_M: float = 5.29177210903e-11
MU0_OVER_4PI: float = 1.0e-7

# Electron gyromagnetic ratio: gamma_e / (2 pi) = g_e * mu_B / h in MHz / mT
# (28.0249514242 MHz/mT  <=>  1 mT = 28.0249514 MHz  <=>  50 uT = 1.40125 MHz)
MHZ_PER_MT: float = (G_FREE_ELECTRON * MU_B_J_PER_T / PLANCK_H_J_S) * 1.0e-9
MT_PER_MHZ: float = 1.0 / MHZ_PER_MT

# Hyperfine prefactor P_0 = (mu_0 / 4pi) * (g_e * mu_B * mu_N) / (h * a_0^3) in MHz / a_0^-3 (~95.4193 MHz)
EPR_PREFACTOR_MHZ: float = (
    MU0_OVER_4PI * G_FREE_ELECTRON * MU_B_J_PER_T * MU_N_J_PER_T
    / (PLANCK_H_J_S * (BOHR_M ** 3))
) * 1.0e-6

# Electron-electron dipolar constant: (mu_0 / 4pi) * (g_e^2 * mu_B^2) / (h * a_0^3) in MHz * Bohr^3
EE_DIPOLAR_MHZ_BOHR3: float = (
    MU0_OVER_4PI * (G_FREE_ELECTRON ** 2) * (MU_B_J_PER_T ** 2)
    / (PLANCK_H_J_S * (BOHR_M ** 3))
) * 1.0e-6

# CODATA 2018 / IUPAC nuclear g-factors (g_N = mu_N_nuc / (I * mu_N)) and nuclear spins I
ISOTOPE_DATA: dict[str, tuple[float, float]] = {
    "1H": (5.5856946893, 0.5),
    "2H": (0.8574382338, 1.0),
    "13C": (1.4048236, 0.5),
    "14N": (0.40376100, 1.0),
    "15N": (-0.5663784, 0.5),
    "17O": (-0.757516, 2.5),
    "19F": (5.257736, 0.5),
    "23Na": (1.478347, 1.5),
    "25Mg": (-0.34218, 2.5),
    "31P": (2.26320, 0.5),
    "33S": (0.429214, 1.5),
    "35Cl": (0.547916, 1.5),
    "55Mn": (1.3875, 2.5),
    "57Fe": (0.181246, 0.5),
    "63Cu": (1.4821, 1.5),
    "67Zn": (0.35019, 2.5),
}

DEFAULT_ISOTOPE_BY_Z: dict[int, str] = {
    1: "1H",
    6: "13C",
    7: "14N",
    8: "17O",
    9: "19F",
    11: "23Na",
    12: "25Mg",
    15: "31P",
    16: "33S",
    17: "35Cl",
    25: "55Mn",
    26: "57Fe",
    29: "63Cu",
    30: "67Zn",
}


@dataclass
class HyperfineTensorResult:
    """Ab initio hyperfine coupling tensor for a single nucleus."""

    atom_index: int
    z: int
    isotope: str
    g_n: float
    spin_i: float
    rho_spin_nuc_au: float
    a_iso_mhz: float
    a_iso_mt: float
    t_dip_mhz: np.ndarray        # (3, 3) traceless symmetric anisotropic dipolar tensor (MHz)
    t_dip_mt: np.ndarray         # (3, 3) (mT)
    a_total_mhz: np.ndarray      # (3, 3) A_iso * I + T_dip (MHz)
    a_total_mt: np.ndarray       # (3, 3) (mT)
    principal_mhz: np.ndarray    # (3,) eigenvalues of A_total sorted by value
    principal_mt: np.ndarray     # (3,)
    principal_axes: np.ndarray   # (3, 3) eigenvectors as columns


@dataclass
class DipolarCouplingResult:
    """Inter-radical electron-electron magnetic dipolar tensor D_AB (H_dip = S1 . D . S2)."""

    d_tensor_mhz: np.ndarray     # (3, 3) traceless symmetric tensor D (MHz)
    d_tensor_mt: np.ndarray      # (3, 3) (mT)
    d_zfs_mhz: float             # axial ZFS D = (3/2) * D_zz_eig / 2 = (3/4) D_zz_eig (MHz, negative for prolate)
    d_zfs_mt: float              # axial ZFS D (mT)
    e_zfs_mhz: float             # rhombic ZFS E (MHz)
    e_zfs_mt: float              # rhombic ZFS E (mT)
    principal_mhz: np.ndarray    # (3,) eigenvalues of D_tensor_mhz
    principal_axes: np.ndarray   # (3, 3) columns are principal axes (col 2 = unique axis)
    r_eff_ang: float             # effective point-dipole distance corresponding to |D_zfs| (Angstrom)


def _to_cartesian_density(p_mat: np.ndarray, ao_basis: BasisSetData, normalize: bool = True) -> np.ndarray:
    """Ensure AO density matrix is in LIO Cartesian AO representation `(M_cart, M_cart)`."""
    p = np.asarray(p_mat, dtype=np.float64)
    m_cart = ao_basis.num_functions
    if p.shape == (m_cart, m_cart):
        return p
    t_c2s = build_cart_to_sph_matrix(ao_basis, normalize=normalize)
    if p.shape == (t_c2s.shape[1], t_c2s.shape[1]):
        return t_c2s @ p @ t_c2s.T
    raise ValueError(
        f"Density shape {p.shape} matches neither Cartesian ({m_cart}, {m_cart}) "
        f"nor spherical ({t_c2s.shape[1]}, {t_c2s.shape[1]}) basis dimensions."
    )


def _extract_majority_spin_density(
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    ao_basis: BasisSetData,
    *,
    overlap_s: np.ndarray | None = None,
    total_spin_s: float | None = None,
    normalize: bool = True,
) -> tuple[np.ndarray, float]:
    """Return `(P_spin_cart, two_s)` with `Tr(P_spin S) = +2S > 0` regardless of alpha/beta ordering."""
    pa = _to_cartesian_density(rho_a, ao_basis, normalize=normalize)
    pb = _to_cartesian_density(rho_b, ao_basis, normalize=normalize)
    p_diff = pa - pb

    if overlap_s is not None:
        s_cart = _to_cartesian_density(overlap_s, ao_basis, normalize=normalize)
        n_excess = float(np.sum(p_diff * s_cart))
    else:
        n_excess = float(np.trace(p_diff))

    if n_excess < 0.0:
        p_spin = -p_diff
        two_s_meas = -n_excess
    else:
        p_spin = p_diff
        two_s_meas = n_excess

    two_s = float(2.0 * total_spin_s) if total_spin_s is not None else max(two_s_meas, 1.0)
    return 0.5 * (p_spin + p_spin.T), two_s


def compute_ao_values_at_points(
    ao_basis: BasisSetData,
    rqm_bohr: np.ndarray,
    points_bohr: np.ndarray,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Evaluate all Cartesian AO basis functions `chi_mu(r_k)` at `points_bohr (N_pts, 3)` -> `(N_pts, M_cart)`."""
    rqm = np.asarray(rqm_bohr, dtype=np.float64)
    pts = np.asarray(points_bohr, dtype=np.float64)
    n_pts = pts.shape[0]
    m_cart = ao_basis.num_functions
    chi = np.zeros((n_pts, m_cart), dtype=np.float64)

    coefs_all = ao_basis.func_coefs_eff if normalize else ao_basis.func_coefs_raw_norm
    for sh_i in range(ao_basis.num_shells):
        at = int(ao_basis.shell_atom[sh_i])
        lv = int(ao_basis.shell_l[sh_i])
        nprim = int(ao_basis.shell_nprim[sh_i])
        f0 = int(ao_basis.shell_func_start[sh_i])
        ncomp = ANG_DEG[lv]

        d = pts - rqm[at][None, :]                                # (N_pts, 3)
        r2 = np.sum(d * d, axis=-1)                               # (N_pts,)
        exps = ao_basis.shell_exps[sh_i, :nprim]                  # (nprim,)
        exp_mat = np.exp(-r2[:, None] * exps[None, :])            # (N_pts, nprim)

        pows = CARTESIAN_POWERS[lv]
        for c_idx, (lx, ly, lz) in enumerate(pows):
            f_idx = f0 + c_idx
            c_eff = coefs_all[f_idx, :nprim]                      # (nprim,)
            rad = exp_mat @ c_eff                                 # (N_pts,)
            ang = np.ones((n_pts,), dtype=np.float64)
            if lx:
                ang = ang * (d[:, 0] ** lx)
            if ly:
                ang = ang * (d[:, 1] ** ly)
            if lz:
                ang = ang * (d[:, 2] ** lz)
            chi[:, f_idx] = rad * ang
    return chi


def compute_efg_traceless_contraction(
    ao_basis: BasisSetData,
    rqm_bohr: np.ndarray,
    centers_bohr: np.ndarray,
    p_spin_cart: np.ndarray,
    *,
    normalize: bool = True,
    pair_cutoff: float = 1.0e-13,
) -> np.ndarray:
    """Exact analytical McMurchie-Davidson traceless EFG dipolar integral contraction.

    Returns `T_au (N_centers, 3, 3)` where:
      `T_au[c, a, b] = sum_{mu, nu} P_spin[mu, nu] * <mu | (3 r_a r_b - r^2 delta_ab) / r^5 | nu>`
    with `r = r_e - C_c`, exact to machine precision for all `s, p, d, f` Gaussian shells.
    """
    rqm = np.asarray(rqm_bohr, dtype=np.float64)
    ctrs = np.asarray(centers_bohr, dtype=np.float64)
    p_mat = np.asarray(p_spin_cart, dtype=np.float64)
    n_ctr = ctrs.shape[0]
    v_efg = np.zeros((n_ctr, 3, 3), dtype=np.float64)

    coefs_all = ao_basis.func_coefs_eff if normalize else ao_basis.func_coefs_raw_norm
    n_sh = ao_basis.num_shells

    # Pre-extract per-shell slices for clean inner loop
    sh_atoms = [int(a) for a in ao_basis.shell_atom]
    sh_ls = [int(lv) for lv in ao_basis.shell_l]
    sh_nprim = [int(np_) for np_ in ao_basis.shell_nprim]
    sh_f0 = [int(f) for f in ao_basis.shell_func_start]
    sh_exps = [ao_basis.shell_exps[i, : sh_nprim[i]] for i in range(n_sh)]
    sh_coefs = [
        coefs_all[sh_f0[i] : sh_f0[i] + ANG_DEG[sh_ls[i]], : sh_nprim[i]]
        for i in range(n_sh)
    ]

    # Second-derivative index shifts for the 6 unique symmetric EFG components (xx, xy, xz, yy, yz, zz)
    efg_shifts: tuple[tuple[int, int, int, int, int], ...] = (
        (0, 0, 2, 0, 0),
        (0, 1, 1, 1, 0),
        (0, 2, 1, 0, 1),
        (1, 1, 0, 2, 0),
        (1, 2, 0, 1, 1),
        (2, 2, 0, 0, 2),
    )

    for i in range(n_sh):
        la = sh_ls[i]
        na = ANG_DEG[la]
        fa = sh_f0[i]
        ra = rqm[sh_atoms[i]]
        ea = sh_exps[i]
        ca = sh_coefs[i]          # (na, npa)
        pows_a = CARTESIAN_POWERS[la]

        for j in range(i, n_sh):
            lb = sh_ls[j]
            nb = ANG_DEG[lb]
            fb = sh_f0[j]

            p_blk = p_mat[fa : fa + na, fb : fb + nb]
            p_max = float(np.max(np.abs(p_blk)))
            if p_max < pair_cutoff:
                continue

            rb = rqm[sh_atoms[j]]
            eb = sh_exps[j]
            cb = sh_coefs[j]      # (nb, npb)
            pows_b = CARTESIAN_POWERS[lb]
            sym_fac = 1.0 if i == j else 2.0

            # Primitive Cartesian product (npa * npb,)
            ab = ra - rb
            rab2 = float(np.dot(ab, ab))
            alpha_p = ea[:, None] + eb[None, :]                   # (npa, npb)
            mu_ab = (ea[:, None] * eb[None, :]) / alpha_p
            k_ab = np.exp(-mu_ab * rab2)                          # (npa, npb)

            # Weight matrix W_pq(ia, ib) = sym_fac * P_blk[ia, ib] * ca[ia, p] * cb[ib, q] * k_ab[p, q] * (2pi / p)
            # Contract primitive-pair screening before Hermite expansion
            pref_pq = (sym_fac * (2.0 * PI) / alpha_p) * k_ab     # (npa, npb)
            # Build density-contracted primitive weights for every (ia, ib) component pair -> (na, nb, np_active)
            ca_max = np.max(np.abs(ca), axis=0)                   # (npa,)
            cb_max = np.max(np.abs(cb), axis=0)                   # (npb,)
            pair_est = np.abs(pref_pq) * (ca_max[:, None] * cb_max[None, :]) * p_max
            mask = pair_est > pair_cutoff
            if not np.any(mask):
                continue

            idx_p, idx_q = np.nonzero(mask)
            p_vec = alpha_p[idx_p, idx_q]                         # (K,)
            inv_2p = 0.5 / p_vec
            ea_sel = ea[idx_p]
            eb_sel = eb[idx_q]
            p_ctr = (ea_sel[:, None] * ra[None, :] + eb_sel[:, None] * rb[None, :]) / p_vec[:, None]  # (K, 3)
            pa_vec = p_ctr - ra[None, :]
            pb_vec = p_ctr - rb[None, :]
            pref_sel = pref_pq[idx_p, idx_q]                      # (K,)

            # 1D Hermite expansion tables along x, y, z for all K active primitive pairs
            ex = hermite_e_1d_np(la, lb, pa_vec[:, 0], pb_vec[:, 0], inv_2p)
            ey = hermite_e_1d_np(la, lb, pa_vec[:, 1], pb_vec[:, 1], inv_2p)
            ez = hermite_e_1d_np(la, lb, pa_vec[:, 2], pb_vec[:, 2], inv_2p)

            # Contract AO density block + primitive coefficients directly into Hermite multipole weights `W_tuv (K,)`!
            # Reduces (na * nb) angular loop BEFORE looping over nuclei!
            w_tuv: dict[tuple[int, int, int], np.ndarray] = {}
            for ia, (ixa, iya, iza) in enumerate(pows_a):
                ca_sel = ca[ia, idx_p]
                for ib, (ixb, iyb, izb) in enumerate(pows_b):
                    p_val = float(p_blk[ia, ib])
                    if abs(p_val) < 1.0e-16:
                        continue
                    w_ab = (p_val * pref_sel) * ca_sel * cb[ib, idx_q]  # (K,)
                    for t in range(ixa + ixb + 1):
                        et = ex[(ixa, ixb, t)] * w_ab
                        for u in range(iya + iyb + 1):
                            etu = et * ey[(iya, iyb, u)]
                            for v in range(iza + izb + 1):
                                val_tuv = etu * ez[(iza, izb, v)]
                                key = (t, u, v)
                                if key in w_tuv:
                                    w_tuv[key] = w_tuv[key] + val_tuv
                                else:
                                    w_tuv[key] = val_tuv.copy()

            if not w_tuv:
                continue

            # Evaluate 3D Hermite Coulomb R-integrals up to l_max = la + lb + 2 for all target nuclei in ONE vectorized batch!
            l_max = la + lb + 2
            # Shape (N_ctr, K)
            dx = p_ctr[None, :, 0] - ctrs[:, None, 0]
            dy = p_ctr[None, :, 1] - ctrs[:, None, 1]
            dz = p_ctr[None, :, 2] - ctrs[:, None, 2]
            p_bcast = np.broadcast_to(p_vec[None, :], dx.shape)
            r_tab = hermite_r_3d_np(l_max, p_bcast, dx, dy, dz)

            # Contract sum_{t,u,v} W_tuv[k] * R_{t+dx, u+dy, v+dz}[c, k]
            for a_ax, b_ax, dt, du, dv in efg_shifts:
                acc = np.zeros((n_ctr,), dtype=np.float64)
                for (t, u, v), wk in w_tuv.items():
                    acc += r_tab[(t + dt, u + du, v + dv)] @ wk
                v_efg[:, a_ax, b_ax] += acc
                if a_ax != b_ax:
                    v_efg[:, b_ax, a_ax] += acc

    # Subtract isotropic trace (cancels -(4pi/3) delta(r - C) delta_ab identically!) -> exact traceless dipolar tensor!
    tr_third = np.trace(v_efg, axis1=1, axis2=2) / 3.0
    t_au = v_efg.copy()
    t_au[:, 0, 0] -= tr_third
    t_au[:, 1, 1] -= tr_third
    t_au[:, 2, 2] -= tr_third
    return t_au


def compute_hyperfine_tensors(
    ao_basis: BasisSetData,
    iz: np.ndarray,
    rqm_bohr: np.ndarray,
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    *,
    overlap_s: np.ndarray | None = None,
    atom_indices: Sequence[int] | None = None,
    isotopes: dict[int, str] | None = None,
    total_spin_s: float | None = None,
    normalize: bool = True,
) -> list[HyperfineTensorResult]:
    """Compute exact ab initio Fermi-contact `A_iso` and dipolar `T_dip` hyperfine tensors for selected nuclei."""
    iz_arr = np.asarray(iz, dtype=np.int32)
    rqm = np.asarray(rqm_bohr, dtype=np.float64)
    p_spin, two_s = _extract_majority_spin_density(
        rho_a, rho_b, ao_basis, overlap_s=overlap_s, total_spin_s=total_spin_s, normalize=normalize
    )

    if atom_indices is None:
        sel = list(range(len(iz_arr)))
    else:
        sel = [int(i) for i in atom_indices]
    if not sel:
        return []

    centers = rqm[sel]
    # 1. Exact Fermi-contact spin density rho_s(R_N) = sum_{mu, nu} P_s[mu, nu] chi_mu(R_N) chi_nu(R_N)
    chi_nuc = compute_ao_values_at_points(ao_basis, rqm, centers, normalize=normalize)   # (N_sel, M)
    rho_nuc = np.einsum("ki,ij,kj->k", chi_nuc, p_spin, chi_nuc)                         # (N_sel,)

    # 2. Exact analytical McMurchie-Davidson traceless EFG dipolar integrals
    t_au_all = compute_efg_traceless_contraction(ao_basis, rqm, centers, p_spin, normalize=normalize)  # (N_sel, 3, 3)

    iso_map = isotopes or {}
    results: list[HyperfineTensorResult] = []
    for k, at_idx in enumerate(sel):
        z_val = int(iz_arr[at_idx])
        iso_name = iso_map.get(at_idx, DEFAULT_ISOTOPE_BY_Z.get(z_val))
        if iso_name is None or iso_name not in ISOTOPE_DATA:
            raise ValueError(f"No nuclear g-factor configured for atom {at_idx} (Z={z_val}, isotope={iso_name!r}).")
        g_n, spin_i = ISOTOPE_DATA[iso_name]

        scale_mhz = (EPR_PREFACTOR_MHZ * g_n) / two_s
        a_iso_mhz = (8.0 * PI / 3.0) * scale_mhz * float(rho_nuc[k])
        t_dip_mhz = scale_mhz * 0.5 * (t_au_all[k] + t_au_all[k].T)
        a_tot_mhz = a_iso_mhz * np.eye(3, dtype=np.float64) + t_dip_mhz
        evals, evecs = np.linalg.eigh(a_tot_mhz)

        results.append(
            HyperfineTensorResult(
                atom_index=at_idx,
                z=z_val,
                isotope=iso_name,
                g_n=g_n,
                spin_i=spin_i,
                rho_spin_nuc_au=float(rho_nuc[k]),
                a_iso_mhz=float(a_iso_mhz),
                a_iso_mt=float(a_iso_mhz * MT_PER_MHZ),
                t_dip_mhz=t_dip_mhz,
                t_dip_mt=t_dip_mhz * MT_PER_MHZ,
                a_total_mhz=a_tot_mhz,
                a_total_mt=a_tot_mhz * MT_PER_MHZ,
                principal_mhz=evals,
                principal_mt=evals * MT_PER_MHZ,
                principal_axes=evecs,
            )
        )
    return results


def compute_lowdin_spin_populations(
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    overlap_s: np.ndarray,
    ao_basis: BasisSetData,
    natom: int,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Compute Löwdin per-atom spin populations `(natom,)` with positive sum `2S`."""
    p_spin, _ = _extract_majority_spin_density(rho_a, rho_b, ao_basis, overlap_s=overlap_s, normalize=normalize)
    s_cart = _to_cartesian_density(overlap_s, ao_basis, normalize=normalize)
    s_sym = 0.5 * (s_cart + s_cart.T)
    evals, evecs = np.linalg.eigh(s_sym)
    s_half = (evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]) @ evecs.T
    diag_low = np.einsum("ij,jk,ki->i", s_half, p_spin, s_half)
    pops = np.zeros((natom,), dtype=np.float64)
    np.add.at(pops, ao_basis.func_atom, diag_low)
    return pops


def compute_radical_pair_dipolar_tensor(
    coords_bohr: np.ndarray,
    spin_pops: np.ndarray,
    frag_a_atoms: Sequence[int],
    frag_b_atoms: Sequence[int],
    *,
    use_abs_weights: bool = False,
) -> DipolarCouplingResult:
    """Compute distributed-spin inter-radical dipolar coupling tensor `D_AB` (`H_dip = S1 . D . S2`).

    Uses atom-resolved spin densities `w_i` on radical A and `w_j` on radical B (normalized to sum 1
    on each radical), capturing delocalized aromatic spin distributions cleanly.
    """
    r = np.asarray(coords_bohr, dtype=np.float64)
    s_pop = np.asarray(spin_pops, dtype=np.float64)
    idx_a = np.asarray(frag_a_atoms, dtype=np.int32)
    idx_b = np.asarray(frag_b_atoms, dtype=np.int32)

    wa = np.abs(s_pop[idx_a]) if use_abs_weights else s_pop[idx_a].copy()
    wb = np.abs(s_pop[idx_b]) if use_abs_weights else s_pop[idx_b].copy()
    sum_a = float(np.sum(wa))
    sum_b = float(np.sum(wb))
    if abs(sum_a) < 1.0e-12 or abs(sum_b) < 1.0e-12:
        raise ValueError(f"Vanishing fragment spin population sum: sum_a={sum_a}, sum_b={sum_b}")
    wa = wa / sum_a
    wb = wb / sum_b

    d_mat = np.zeros((3, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for ia, w1 in zip(idx_a, wa):
        if abs(w1) < 1.0e-14:
            continue
        for ib, w2 in zip(idx_b, wb):
            w12 = float(w1 * w2)
            if abs(w12) < 1.0e-14:
                continue
            vec = r[ia] - r[ib]
            r2 = float(np.dot(vec, vec))
            if r2 < 1.0e-10:
                continue
            r5 = r2 * r2 * math.sqrt(r2)
            # H_dip = S1 . D . S2 with D_ab = -C_dd * (3 r_a r_b - r^2 delta_ab) / r^5
            d_mat -= (EE_DIPOLAR_MHZ_BOHR3 * w12 / r5) * (3.0 * np.outer(vec, vec) - r2 * eye3)

    d_mat = 0.5 * (d_mat + d_mat.T)
    # Remove any numerical trace
    d_mat -= (np.trace(d_mat) / 3.0) * eye3
    evals, evecs = np.linalg.eigh(d_mat)

    # Sort eigenvalues so index 2 is the unique principal axis (largest |eigenvalue|)
    order = np.argsort(np.abs(evals))
    evals = evals[order]
    evecs = evecs[:, order]
    # Standard ZFS parameters for H_dip = D_zfs (S_z^2 - S^2/3) + E_zfs (S_x^2 - S_y^2):
    # Since S1 . D . S2 = 0.5 * S . D . S (on S=1), D_zfs = (3/4) D_zz, E_zfs = (1/4) (D_xx - D_yy).
    d_zfs_mhz = 0.75 * float(evals[2])
    e_zfs_mhz = 0.25 * float(evals[1] - evals[0])

    # Effective point-dipole distance corresponding to |D_zfs| = (3/2) * C_dd / R^3
    d_abs = max(abs(d_zfs_mhz), 1.0e-15)
    r_eff_bohr = ((1.5 * EE_DIPOLAR_MHZ_BOHR3) / d_abs) ** (1.0 / 3.0)
    return DipolarCouplingResult(
        d_tensor_mhz=d_mat,
        d_tensor_mt=d_mat * MT_PER_MHZ,
        d_zfs_mhz=d_zfs_mhz,
        d_zfs_mt=d_zfs_mhz * MT_PER_MHZ,
        e_zfs_mhz=e_zfs_mhz,
        e_zfs_mt=e_zfs_mhz * MT_PER_MHZ,
        principal_mhz=evals,
        principal_axes=evecs,
        r_eff_ang=float(r_eff_bohr * BOHR),
    )


def compute_anderson_exchange_mhz(h_eff_mev: float, delta_e_ct_ev: float) -> float:
    """Kinetic superexchange singlet-triplet splitting `J_kin` (MHz) from Anderson perturbation theory.

    In the convention `H_ex = -2 J S1 . S2` (`E_S - E_T = +2 J`), mixing the singlet radical pair
    with a ground state at energy `-Delta E_CT` below lowers the singlet by `H_eff^2 / Delta E_CT`,
    giving `J_kin = -0.5 * H_eff^2 / Delta E_CT` (in MHz; `1 meV = 2.417989242e5 MHz`).
    """
    mev_to_mhz = 2.417989242e5
    h_mhz = float(h_eff_mev) * mev_to_mhz
    de_mhz = float(delta_e_ct_ev) * 1.0e3 * mev_to_mhz
    if abs(de_mhz) < 1.0e-12:
        return 0.0
    return -0.5 * (h_mhz * h_mhz) / de_mhz
