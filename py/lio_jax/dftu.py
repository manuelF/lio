"""Rotationally-Invariant Dudarev DFT+U, Broken-Symmetry UKS Seeds, and Spin Diagnostics.

Implements:
  1. **Exact Lowdin Dudarev DFT+U (Dudarev et al., PRB 1998; CP2K Lowdin DFT+U):**
       `n^{I,s} = (S^{1/2} P^s S^{1/2})_{D_I, D_I}`
       `E_U     = sum_I (U_eff,I / 2) sum_s Tr[n^{I,s} (I - n^{I,s})]`
       `V_U^s   = S^{1/2} [bigoplus_I (U_eff,I / 2)(I - 2 n^{I,s})] S^{1/2}`
     with exact analytical nuclear force matrix `K_U` via the Lyapunov/Sylvester derivative of `S^{1/2}`:
       `dE_U / dR|_P = Tr[K_U (dS / dR)]`,  `K_U = U [(U^T M_U U)_{pq} / (sqrt(lam_p) + sqrt(lam_q))] U^T`
     which enters `forces.py` directly alongside the Pulay matrix `W` with ZERO extra integral calls!

  2. **Broken-Symmetry UKS Local Zeeman Seeding (`build_broken_symmetry_zeeman_bias`):**
     Builds atom-localized Lowdin spin-polarization potentials (automatically targeting `d`-shells on
     transition metals and `p`-shells on ligand radicals like oxyl `O6•`) to seed exact antiferromagnetic
     broken-symmetry determinants on iter 0 before unconstrained SCF convergence.
     Follows LIO's UKS convention (`nco = (N_e - nunp)//2` minority in `rho_a`, `nco_b = nco + nunp`
     majority in `rho_b`): positive `bs_spin_atoms` stabilizes majority `rho_b` (`+spin`), negative
     stabilizes minority `rho_a` (`-spin`).

  3. **Spin Diagnostics & Yamaguchi-Noodleman Heisenberg Coupling (`compute_lowdin_spin_and_s2`,
     `compute_yamaguchi_j_cm1`):**
     Exact per-atom Lowdin spin densities (`N_b - N_a`, summing to `+nunp`), UKS `<S^2>`, and
     broken-symmetry exchange coupling `J_AB`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.basis import BasisSetData
from lio_jax.core.constants import ANG_DEG

EV_PER_HARTREE = 27.211386245988


@dataclass
class HubbardAtomBlock:
    atom_idx: int
    z_num: int
    u_eff_ha: float
    func_indices: np.ndarray  # (m_I,) int32 AO indices of target angular shell on atom_idx
    sub_start: int            # start offset inside concatenated subspace `all_indices`
    sub_end: int              # end offset inside concatenated subspace `all_indices`


@dataclass
class HubbardUSpec:
    """Precomputed atomic-shell index map and Lowdin `S^{1/2}` projections for Dudarev DFT+U."""

    atoms: list[HubbardAtomBlock]
    s_half: np.ndarray        # (M, M) symmetric Lowdin S^{1/2}
    s_evals: np.ndarray       # (M,) eigenvalues of S (clipped >= 1e-12)
    s_evecs: np.ndarray       # (M, M) eigenvectors of S
    all_indices: np.ndarray   # (K,) concatenated AO indices of all Hubbard blocks
    s_half_sub: np.ndarray    # (K, M) rows `s_half[all_indices, :]` for O(K*M^2) projection
    s_half_sub_j: jax.Array | None = None  # lazily cached GPU (K, M) float64 array

    @property
    def active(self) -> bool:
        return len(self.atoms) > 0


def compute_symmetric_s_half(s_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(s_half, evals, evecs)` for symmetric overlap matrix `s_mat`."""
    s_sym = 0.5 * (s_mat + s_mat.T)
    evals, evecs = np.linalg.eigh(s_sym)
    evals_pos = np.maximum(evals, 1e-12)
    s_half = (evecs * np.sqrt(evals_pos)[None, :]) @ evecs.T
    s_half = 0.5 * (s_half + s_half.T)
    return s_half, evals_pos, evecs


def build_hubbard_u_spec(
    ao_basis: BasisSetData,
    iz: np.ndarray,
    s_mat: np.ndarray,
    hubbard_u_ev: Mapping[int, float] | None,
    *,
    hubbard_l: int = 2,
) -> HubbardUSpec | None:
    """Construct `HubbardUSpec` mapping every atom with `Z in hubbard_u_ev` to its `l=hubbard_l` AOs."""
    if not hubbard_u_ev:
        return None
    u_map = {int(z): float(u) / EV_PER_HARTREE for z, u in hubbard_u_ev.items() if float(u) > 0.0}
    if not u_map:
        return None

    atom_l_funcs: dict[int, list[int]] = {}
    for sh_i in range(ao_basis.num_shells):
        if int(ao_basis.shell_l[sh_i]) != int(hubbard_l):
            continue
        at = int(ao_basis.shell_atom[sh_i])
        if int(iz[at]) not in u_map:
            continue
        f0 = int(ao_basis.shell_func_start[sh_i])
        deg = ANG_DEG[int(ao_basis.shell_l[sh_i])]
        atom_l_funcs.setdefault(at, []).extend(range(f0, f0 + deg))

    blocks: list[HubbardAtomBlock] = []
    all_idx_list: list[np.ndarray] = []
    offset = 0
    for at in sorted(atom_l_funcs.keys()):
        f_idx = np.asarray(atom_l_funcs[at], dtype=np.int32)
        if f_idx.size > 0:
            z_at = int(iz[at])
            blocks.append(
                HubbardAtomBlock(
                    atom_idx=at,
                    z_num=z_at,
                    u_eff_ha=u_map[z_at],
                    func_indices=f_idx,
                    sub_start=offset,
                    sub_end=offset + int(f_idx.size),
                )
            )
            all_idx_list.append(f_idx)
            offset += int(f_idx.size)

    if not blocks:
        return None
    s_half, evals, evecs = compute_symmetric_s_half(s_mat)
    all_indices = np.concatenate(all_idx_list, axis=0)
    s_half_sub = np.ascontiguousarray(s_half[all_indices, :], dtype=np.float64)
    return HubbardUSpec(
        atoms=blocks,
        s_half=s_half,
        s_evals=evals,
        s_evecs=evecs,
        all_indices=all_indices,
        s_half_sub=s_half_sub,
    )


def eval_dftu_closed(spec: HubbardUSpec, rho_tot: np.ndarray) -> tuple[float, np.ndarray]:
    """Evaluate closed-shell Dudarev DFT+U energy `E_U` and AO Fock potential `V_U = dE_U/dP_tot`."""
    sh_sub = spec.s_half_sub  # (K, M)
    k_dim = sh_sub.shape[0]
    p_low_sub = 0.5 * (sh_sub @ rho_tot @ sh_sub.T)  # spin-alpha Lowdin density in Hubbard subspace
    vt_sub = np.zeros((k_dim, k_dim), dtype=np.float64)
    e_u = 0.0
    for blk in spec.atoms:
        s0, s1 = blk.sub_start, blk.sub_end
        n_i = p_low_sub[s0:s1, s0:s1]
        n_i = 0.5 * (n_i + n_i.T)
        # Sum over 2 spins: 2 * (U/2) * Tr[n (I - n)] = U * Tr[n - n^2]
        e_u += blk.u_eff_ha * float(np.trace(n_i) - np.sum(n_i * n_i))
        vt_sub[s0:s1, s0:s1] = (0.5 * blk.u_eff_ha) * (np.eye(s1 - s0, dtype=np.float64) - 2.0 * n_i)
    v_u = sh_sub.T @ (vt_sub @ sh_sub)
    v_u = 0.5 * (v_u + v_u.T)
    return e_u, v_u


def eval_dftu_open(
    spec: HubbardUSpec, rho_a: np.ndarray, rho_b: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate open-shell UKS Dudarev DFT+U energy `E_U` and spin Fock potentials `(V_U^a, V_U^b)`."""
    sh_sub = spec.s_half_sub
    k_dim = sh_sub.shape[0]
    p_la = sh_sub @ rho_a @ sh_sub.T
    p_lb = sh_sub @ rho_b @ sh_sub.T
    vt_a = np.zeros((k_dim, k_dim), dtype=np.float64)
    vt_b = np.zeros((k_dim, k_dim), dtype=np.float64)
    e_u = 0.0
    for blk in spec.atoms:
        s0, s1 = blk.sub_start, blk.sub_end
        eye_i = np.eye(s1 - s0, dtype=np.float64)
        half_u = 0.5 * blk.u_eff_ha

        na = p_la[s0:s1, s0:s1]
        na = 0.5 * (na + na.T)
        nb = p_lb[s0:s1, s0:s1]
        nb = 0.5 * (nb + nb.T)

        e_u += half_u * float(np.trace(na) - np.sum(na * na) + np.trace(nb) - np.sum(nb * nb))
        vt_a[s0:s1, s0:s1] = half_u * (eye_i - 2.0 * na)
        vt_b[s0:s1, s0:s1] = half_u * (eye_i - 2.0 * nb)

    vu_a = sh_sub.T @ (vt_a @ sh_sub)
    vu_b = sh_sub.T @ (vt_b @ sh_sub)
    vu_a = 0.5 * (vu_a + vu_a.T)
    vu_b = 0.5 * (vu_b + vu_b.T)
    return e_u, vu_a, vu_b


def eval_dftu_closed_gpu(spec: HubbardUSpec, rho_tot: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Device-resident FP64 closed-shell Dudarev DFT+U evaluation `(e_u_j, v_u_j)`."""
    if spec.s_half_sub_j is None:
        spec.s_half_sub_j = jnp.asarray(spec.s_half_sub, dtype=jnp.float64)
    sh = spec.s_half_sub_j
    k_dim = sh.shape[0]
    p_low_sub = 0.5 * jnp.matmul(jnp.matmul(sh, rho_tot), sh.T)
    vt_sub = jnp.zeros((k_dim, k_dim), dtype=jnp.float64)
    e_u = jnp.asarray(0.0, dtype=jnp.float64)
    for blk in spec.atoms:
        s0, s1 = blk.sub_start, blk.sub_end
        n_i = 0.5 * (p_low_sub[s0:s1, s0:s1] + p_low_sub[s0:s1, s0:s1].T)
        e_u = e_u + blk.u_eff_ha * (jnp.trace(n_i) - jnp.sum(n_i * n_i))
        w_i = (0.5 * blk.u_eff_ha) * (jnp.eye(s1 - s0, dtype=jnp.float64) - 2.0 * n_i)
        vt_sub = vt_sub.at[s0:s1, s0:s1].set(w_i)
    v_u = jnp.matmul(sh.T, jnp.matmul(vt_sub, sh))
    v_u = 0.5 * (v_u + v_u.T)
    return e_u, v_u


def eval_dftu_open_gpu(
    spec: HubbardUSpec, rho_a: jax.Array, rho_b: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Device-resident FP64 open-shell Dudarev DFT+U evaluation `(e_u_j, vu_a_j, vu_b_j)`."""
    if spec.s_half_sub_j is None:
        spec.s_half_sub_j = jnp.asarray(spec.s_half_sub, dtype=jnp.float64)
    sh = spec.s_half_sub_j
    k_dim = sh.shape[0]
    p_la = jnp.matmul(jnp.matmul(sh, rho_a), sh.T)
    p_lb = jnp.matmul(jnp.matmul(sh, rho_b), sh.T)
    vt_a = jnp.zeros((k_dim, k_dim), dtype=jnp.float64)
    vt_b = jnp.zeros((k_dim, k_dim), dtype=jnp.float64)
    e_u = jnp.asarray(0.0, dtype=jnp.float64)
    for blk in spec.atoms:
        s0, s1 = blk.sub_start, blk.sub_end
        eye_i = jnp.eye(s1 - s0, dtype=jnp.float64)
        half_u = 0.5 * blk.u_eff_ha
        na = 0.5 * (p_la[s0:s1, s0:s1] + p_la[s0:s1, s0:s1].T)
        nb = 0.5 * (p_lb[s0:s1, s0:s1] + p_lb[s0:s1, s0:s1].T)
        e_u = e_u + half_u * (jnp.trace(na) - jnp.sum(na * na) + jnp.trace(nb) - jnp.sum(nb * nb))
        vt_a = vt_a.at[s0:s1, s0:s1].set(half_u * (eye_i - 2.0 * na))
        vt_b = vt_b.at[s0:s1, s0:s1].set(half_u * (eye_i - 2.0 * nb))
    vu_a = jnp.matmul(sh.T, jnp.matmul(vt_a, sh))
    vu_b = jnp.matmul(sh.T, jnp.matmul(vt_b, sh))
    vu_a = 0.5 * (vu_a + vu_a.T)
    vu_b = 0.5 * (vu_b + vu_b.T)
    return e_u, vu_a, vu_b


def compute_dftu_pulay_matrix(
    spec: HubbardUSpec,
    rho_a: np.ndarray,
    rho_b: np.ndarray | None,
) -> np.ndarray:
    """Compute exact symmetric matrix `K_U` such that `dE_U / dR|_P = Tr[K_U (dS / dR)]`.

    Add `+K_U` directly to `neg_w = -w_energy_mat` in `forces.py` for exact analytical DFT+U forces!
    """
    sh_sub = spec.s_half_sub  # (K, M)
    k_dim = sh_sub.shape[0]
    m = rho_a.shape[0]
    idx_all = spec.all_indices

    if rho_b is None:
        # Closed-shell: rho_a is P_tot = 2 * P_alpha; sum over 2 spins uses P_tot directly.
        p_la = 0.5 * (sh_sub @ rho_a @ sh_sub.T)
        vt_sub = np.zeros((k_dim, k_dim), dtype=np.float64)
        for blk in spec.atoms:
            s0, s1 = blk.sub_start, blk.sub_end
            na = 0.5 * (p_la[s0:s1, s0:s1] + p_la[s0:s1, s0:s1].T)
            vt_sub[s0:s1, s0:s1] = (0.5 * blk.u_eff_ha) * (np.eye(s1 - s0, dtype=np.float64) - 2.0 * na)
        # M_U = (P_tot @ S^{1/2} @ V_tilde) + h.c.; V_tilde has support only on idx_all!
        # Wait: (P_tot @ S^{1/2})[:, idx_all] = P_tot @ (S^{1/2}[:, idx_all]) = P_tot @ sh_sub.T!
        rhs = (rho_a @ sh_sub.T) @ vt_sub  # (M, K)
        m_u = np.zeros((m, m), dtype=np.float64)
        m_u[:, idx_all] += rhs
        m_u[idx_all, :] += rhs.T
    else:
        p_la = sh_sub @ rho_a @ sh_sub.T
        p_lb = sh_sub @ rho_b @ sh_sub.T
        vt_a = np.zeros((k_dim, k_dim), dtype=np.float64)
        vt_b = np.zeros((k_dim, k_dim), dtype=np.float64)
        for blk in spec.atoms:
            s0, s1 = blk.sub_start, blk.sub_end
            eye_i = np.eye(s1 - s0, dtype=np.float64)
            half_u = 0.5 * blk.u_eff_ha
            na = 0.5 * (p_la[s0:s1, s0:s1] + p_la[s0:s1, s0:s1].T)
            nb = 0.5 * (p_lb[s0:s1, s0:s1] + p_lb[s0:s1, s0:s1].T)
            vt_a[s0:s1, s0:s1] = half_u * (eye_i - 2.0 * na)
            vt_b[s0:s1, s0:s1] = half_u * (eye_i - 2.0 * nb)
        rhs = ((rho_a @ sh_sub.T) @ vt_a) + ((rho_b @ sh_sub.T) @ vt_b)  # (M, K)
        m_u = np.zeros((m, m), dtype=np.float64)
        m_u[:, idx_all] += rhs
        m_u[idx_all, :] += rhs.T

    # Solve exact Sylvester equation: S^{1/2} K_U + K_U S^{1/2} = M_U in S eigenbasis
    sq = np.sqrt(spec.s_evals)
    u = spec.s_evecs
    m_eig = u.T @ m_u @ u
    k_eig = m_eig / (sq[:, None] + sq[None, :])
    k_u = u @ k_eig @ u.T
    return 0.5 * (k_u + k_u.T)


def build_broken_symmetry_zeeman_bias(
    ao_basis: BasisSetData,
    s_mat: np.ndarray,
    bs_spin_atoms: Mapping[int, float] | None,
    *,
    strength_ha: float = 0.30,
    prefer_l: int = 2,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build atom-localized Lowdin Zeeman seeding potentials `(v_seed_a, v_seed_b)` for Broken-Symmetry UKS.

    Follows LIO's UKS convention (`rho_b` = majority spin with `nco_b = nco + nunp`, `rho_a` = minority spin
    with `nco = (N_e - nunp) // 2`):
      - Positive entries in `bs_spin_atoms` stabilize majority spin (`v_seed_b < 0`, `v_seed_a > 0`)
        producing positive Lowdin atomic spin (`N_b - N_a > 0`).
      - Negative entries stabilize minority spin (`v_seed_a < 0`, `v_seed_b > 0`)
        producing negative Lowdin atomic spin (`N_b - N_a < 0`).
    Automatically targets `l=prefer_l` (`3d`) shells on transition metals, falling back to `l=1` (`2p`,
    e.g. oxyl radicals) or `l=0` otherwise.
    """
    if not bs_spin_atoms:
        return None
    m = ao_basis.num_functions
    v_tilde_b = np.zeros((m, m), dtype=np.float64)
    any_set = False

    for at_idx, s_val in bs_spin_atoms.items():
        sv = float(s_val)
        if abs(sv) < 1e-12:
            continue
        at = int(at_idx)
        idxs: list[int] = []
        for l_try in (prefer_l, 1, 0):
            cand = []
            for sh_i in range(ao_basis.num_shells):
                if int(ao_basis.shell_atom[sh_i]) == at and int(ao_basis.shell_l[sh_i]) == l_try:
                    f0 = int(ao_basis.shell_func_start[sh_i])
                    cand.extend(range(f0, f0 + ANG_DEG[l_try]))
            if cand:
                idxs = cand
                break
        if idxs:
            mag = float(strength_ha) * min(max(abs(sv), 0.5), 4.0) * 0.5
            shift_b = -math.copysign(mag, sv)  # negative -> stabilizes majority channel rho_b
            for k in idxs:
                v_tilde_b[k, k] = shift_b
            any_set = True

    if not any_set:
        return None
    s_half, _, _ = compute_symmetric_s_half(s_mat)
    vb = s_half @ v_tilde_b @ s_half
    vb = 0.5 * (vb + vb.T)
    va = -vb
    return va, vb


def compute_lowdin_spin_and_s2(
    ao_basis: BasisSetData,
    iz: np.ndarray,
    s_mat: np.ndarray,
    rho_a: np.ndarray,
    rho_b: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute exact Lowdin atomic charges, atomic spin densities (`N_b - N_a`), UKS `<S^2>`, and ideal `S_z(S_z+1)`."""
    natom = len(iz)
    s_half, _, _ = compute_symmetric_s_half(s_mat)
    func_atom = np.asarray(ao_basis.func_atom, dtype=np.int32)

    if rho_b is None:
        p_low = s_half @ rho_a @ s_half
        diag_tot = np.diag(p_low)
        elec_at = np.zeros((natom,), dtype=np.float64)
        np.add.at(elec_at, func_atom, diag_tot)
        charges = iz.astype(np.float64) - elec_at
        spins = np.zeros((natom,), dtype=np.float64)
        return charges, spins, 0.0, 0.0

    p_la = s_half @ rho_a @ s_half
    p_lb = s_half @ rho_b @ s_half
    diag_a = np.diag(p_la)
    diag_b = np.diag(p_lb)
    elec_at = np.zeros((natom,), dtype=np.float64)
    spin_at = np.zeros((natom,), dtype=np.float64)
    np.add.at(elec_at, func_atom, diag_a + diag_b)
    # In LIO UKS, rho_b holds nco_b = nco + nunp (majority spin), so spin = N_b - N_a sums to +nunp.
    np.add.at(spin_at, func_atom, diag_b - diag_a)
    charges = iz.astype(np.float64) - elec_at

    n_a = float(np.sum(diag_a))
    n_b = float(np.sum(diag_b))
    s_z = 0.5 * abs(n_b - n_a)
    n_min = min(n_a, n_b)
    s2_ideal = s_z * (s_z + 1.0)
    # Exact UKS <S^2> = S_z(S_z + 1) + N_min - Tr[P_low^a P_low^b]
    s2_val = s2_ideal + n_min - float(np.sum(p_la * p_lb))
    return charges, spin_at, float(s2_val), float(s2_ideal)


def compute_yamaguchi_j_cm1(
    e_hs_ha: float,
    s2_hs: float,
    e_bs_ha: float,
    s2_bs: float,
) -> float:
    """Compute Yamaguchi-Noodleman isotropic Heisenberg exchange coupling `J` (cm^-1, `H = -2 J S_A . S_B`).

    Negative `J` indicates antiferromagnetic coupling (`E_BS < E_HS`); positive `J` ferromagnetic.
    """
    denom = float(s2_hs - s2_bs)
    if abs(denom) < 1e-8:
        return 0.0
    j_ha = -(float(e_hs_ha) - float(e_bs_ha)) / denom
    return j_ha * 219474.63136320


def flip_spin_density(
    ao_basis: BasisSetData,
    s_mat: np.ndarray,
    rho_a_hs: np.ndarray,
    rho_b_hs: np.ndarray,
    flip_atoms: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """ORCA-style Lowdin `FlipSpin`: invert local spin density on `flip_atoms` from a converged HS state.

    Preserves the exact converged ligand-field charge density `Q = (P_b + P_a)/2` and local high-spin
    d-manifold occupations while inverting `D = (P_b - P_a)/2` on `flip_atoms` to seed unconstrained
    broken-symmetry UKS SCF (`init_rho_override`).
    """
    s_half, evals, evecs = compute_symmetric_s_half(s_mat)
    s_mhalf = (evecs / np.sqrt(evals)[None, :]) @ evecs.T
    s_mhalf = 0.5 * (s_mhalf + s_mhalf.T)

    p_la = s_half @ rho_a_hs @ s_half
    p_lb = s_half @ rho_b_hs @ s_half
    q_low = 0.5 * (p_lb + p_la)
    d_low = 0.5 * (p_lb - p_la)

    flip_set = np.asarray(sorted({int(a) for a in flip_atoms}), dtype=np.int32)
    flip_mask = np.isin(np.asarray(ao_basis.func_atom, dtype=np.int32), flip_set)

    d_new = d_low.copy()
    if np.any(flip_mask):
        d_new[np.ix_(flip_mask, flip_mask)] = -d_low[np.ix_(flip_mask, flip_mask)]
        d_new[np.ix_(flip_mask, ~flip_mask)] = 0.0
        d_new[np.ix_(~flip_mask, flip_mask)] = 0.0

    rho_a_bs = s_mhalf @ (q_low - d_new) @ s_mhalf
    rho_b_bs = s_mhalf @ (q_low + d_new) @ s_mhalf
    return 0.5 * (rho_a_bs + rho_a_bs.T), 0.5 * (rho_b_bs + rho_b_bs.T)


def run_broken_symmetry_scf(
    cfg_bs: Any,
    geom: Any,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    *,
    flip_atoms: Sequence[int],
    nunp_hs: int,
    shared_init: Any = None,
    workdir: str = ".",
) -> tuple[Any, Any, float]:
    """Converge HS determinant then run ORCA-style FlipSpin BS-UKS sharing integrals/grid.

    Returns `(res_hs, res_bs, j_yamaguchi_cm1)`.
    """
    from dataclasses import replace
    from .scf import build_scf_shared_init, run_scf

    if shared_init is None:
        shared_init = build_scf_shared_init(cfg_bs, geom, ao_basis, aux_basis)

    cfg_hs = replace(cfg_bs, open_shell=True, nunp=int(nunp_hs), bs_spin_atoms=None)
    res_hs = run_scf(cfg_hs, geom, ao_basis, aux_basis, workdir=workdir, shared_init=shared_init)

    assert res_hs.rho_b is not None and res_hs.s_mat is not None
    pa_bs0, pb_bs0 = flip_spin_density(ao_basis, res_hs.s_mat, res_hs.rho_a, res_hs.rho_b, flip_atoms)

    cfg_bs_clean = replace(cfg_bs, open_shell=True, bs_spin_atoms=None)
    res_bs = run_scf(
        cfg_bs_clean,
        geom,
        ao_basis,
        aux_basis,
        workdir=workdir,
        shared_init=shared_init,
        init_rho_override=(pa_bs0, pb_bs0),
    )
    j_cm1 = compute_yamaguchi_j_cm1(
        res_hs.total_energy, res_hs.s_squared, res_bs.total_energy, res_bs.s_squared
    )
    return res_hs, res_bs, j_cm1

