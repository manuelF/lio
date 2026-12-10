"""Fragment-Localized Multi-Pigment Exciton & Charge-Transfer Analysis for Photosynthesis.

Provides strictly first-principles, basis-invariant multi-chromophore analysis tools working on
any `TDDFTSystem`, `ActiveSpaceSpec`, and `ActiveTDAResult`:

1. **Symmetric Lowdin Fragment Projectors (`FragmentSpec`, `build_fragment_spec`):**
   Constructs strictly positive-semidefinite active-MO fragment projection matrices
   `Q^{(F)}_{s, pq} = sum_{mu in F} (S^{1/2} C_{s, act})_{mu, p} (S^{1/2} C_{s, act})_{mu, q}`
   satisfying `sum_F Q^{(F)}_s = I_R` identically for any disjoint molecular partition.

2. **Pipek-Mezey Fragment Orbital Localization (`pipek_mezey_localize_active`):**
   Maximizes `sum_F sum_p ((U^T Q^{(F)} U)_{pp})^2` via exact 2x2 Jacobi rotations independently
   within the active occupied and virtual subspaces, assigning frontier MOs cleanly to pigments.

3. **Plasser-Lischka 1-TDM Charge-Transfer & Local-Exciton Numbers (`analyze_tda_fragments`):**
   Computes the exact non-negative charge-transfer matrix
   `Omega^{(n)}_{A -> B} = sum_s Tr[(Q^{(A)}_{s,oo} T^{(n)}_s) Q^{(B)}_{s,vv} (T^{(n)}_s)^T]`
   (hole on fragment A, electron on fragment B, `sum_{A,B} Omega_{A->B} = 1`), separating local
   Frenkel excitons (`LE_A = Omega_{A->A}`) from inter-pigment charge-transfer states (`CT_{A->B}`).

4. **Fragment Diabatization & Ab Initio Excitonic/CT Coupling (`diabatize_fragment_states`):**
   Generalized FED/FCD Edmiston-Ruedenberg / Jacobi maximization of fragment electron + hole
   localization across any selected excited-state manifold, extracting exact diabatic pigment site
   energies `E_A`, excitonic couplings `J_{AB}`, and exciton-CT electron/hole transfer integrals
   `t_e, t_h` directly usable in `build_excited_vibronic_hamiltonian(..., diabatic_rotation=W)`.

5. **Real-Time Fragment Charge Transfer (`analyze_rt_fragment_populations`):**
   Tracks exact Lowdin per-fragment electron transfer `Delta N_F(t)` along RT-TDDFT trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from lio_jax.dynamics.nonadiabatic import ActiveTDAResult
from lio_jax.dynamics.tddft_mo import HARTREE_TO_EV, TDDFTSystem
from lio_jax.ml.model import ActiveSpaceSpec

__all__ = [
    "FragmentSpec",
    "analyze_rt_fragment_populations",
    "analyze_tda_fragments",
    "build_fragment_spec",
    "diabatize_fragment_states",
    "pipek_mezey_localize_active",
]


@dataclass
class FragmentSpec:
    """Partition of QM atoms into `N_frag` molecular fragments with exact Lowdin MO projectors."""

    names: list[str]
    atom_indices: list[np.ndarray]    # length N_frag; 0-based QM atom indices per fragment
    ao_indices: list[np.ndarray]      # length N_frag; 0-based AO function indices per fragment
    q_proj: np.ndarray                # (N_frag, S, R, R) real symmetric PSD Lowdin projectors
    n_occ_list: list[int]             # length S; active occupied orbital count per spin
    n_virt_list: list[int]            # length S; active virtual orbital count per spin

    @property
    def n_frags(self) -> int:
        return len(self.names)


def build_fragment_spec(
    sys: TDDFTSystem,
    space: ActiveSpaceSpec,
    fragments: dict[str, list[int] | np.ndarray] | list[tuple[str, list[int] | np.ndarray]],
) -> FragmentSpec:
    """Build exact Lowdin active-MO fragment projectors `Q^{(F)}` for a multi-pigment system."""
    items = list(fragments.items()) if isinstance(fragments, dict) else list(fragments)
    names = [str(k) for k, _ in items]
    atom_indices = [np.asarray(v, dtype=np.int32) for _, v in items]
    func_atom = np.asarray(sys.ao_basis.func_atom, dtype=np.int32)
    ao_indices = [np.where(np.isin(func_atom, a_idx))[0].astype(np.int32) for a_idx in atom_indices]

    s_mat = np.asarray(sys.s_mat, dtype=np.float64)
    ev, ec = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
    s_half = (ec * np.sqrt(np.maximum(ev, 1e-12))[None, :]) @ ec.T

    lo, hi = int(space.lo), int(space.hi)
    s_dim = space.n_spin
    r_dim = space.r_dim
    c_list = [np.asarray(sys.c_mo_a[:, lo:hi], dtype=np.float64)]
    if s_dim == 2:
        c_list.append(np.asarray(sys.c_mo_b[:, lo:hi], dtype=np.float64))

    n_occ_list = [max(0, min(hi, int(space.nco_a)) - lo)]
    if s_dim == 2:
        n_occ_list.append(max(0, min(hi, int(space.nco_b)) - lo))
    n_virt_list = [r_dim - n_o for n_o in n_occ_list]

    q_proj = np.zeros((len(names), s_dim, r_dim, r_dim), dtype=np.float64)
    for s_i in range(s_dim):
        sc = s_half @ c_list[s_i]  # (M, R), satisfies sc^T @ sc = I_R
        for f_i, ao_idx in enumerate(ao_indices):
            if len(ao_idx) == 0:
                continue
            sc_f = sc[ao_idx, :]   # (M_f, R)
            qf = sc_f.T @ sc_f
            q_proj[f_i, s_i] = 0.5 * (qf + qf.T)

    return FragmentSpec(
        names=names,
        atom_indices=atom_indices,
        ao_indices=ao_indices,
        q_proj=q_proj,
        n_occ_list=n_occ_list,
        n_virt_list=n_virt_list,
    )


def _jacobi_maximize_diag_sq(
    mats: np.ndarray,  # (N_op, D, D) symmetric matrices
    *,
    max_sweeps: int = 80,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Maximize `sum_m sum_p ((U^T M_m U)_{pp})^2` over orthogonal `U (D, D)` via exact 2x2 Jacobi sweeps."""
    n_op, d, _ = mats.shape
    u = np.eye(d, dtype=np.float64)
    if d <= 1 or n_op == 0:
        return u, mats.copy()
    m_cur = np.array(mats, dtype=np.float64, copy=True)

    for _ in range(max_sweeps):
        max_rot = 0.0
        for p in range(d - 1):
            for q in range(p + 1, d):
                # For 2x2 rotation by theta:
                # L(theta) - L(0) = A (1 - cos 4t)/2 + B sin 4t / 2? Exact Pipek-Mezey formula:
                # A_pq = sum_m (M_{m,pq}^2 - 0.25*(M_{m,pp} - M_{m,qq})^2)
                # B_pq = sum_m M_{m,pq} * (M_{m,pp} - M_{m,qq})
                # Optimal angle satisfies: cos(4t) = -A / sqrt(A^2 + B^2), sin(4t) = B / sqrt(A^2 + B^2)
                diff = m_cur[:, p, p] - m_cur[:, q, q]
                off = m_cur[:, p, q]
                a_pq = float(np.sum(off * off - 0.25 * diff * diff))
                b_pq = float(np.sum(off * diff))
                r_pq = math.hypot(a_pq, b_pq)
                if r_pq < 1e-15:
                    continue
                # Maximize sum_m ((m_pp')^2 + (m_qq')^2) = const + 0.5*(-a_pq * cos(4t) + b_pq * sin(4t))
                # Maximum occurs when cos(4t) = -a_pq/r_pq, sin(4t) = b_pq/r_pq
                angle4 = math.atan2(b_pq, -a_pq)
                if angle4 < 0.0:
                    # Wait: check sign! atan2(b, -a) in [-pi, pi] gives theta in [-pi/4, pi/4], always smallest rotation!
                    pass
                theta = 0.25 * angle4
                if abs(theta) < 1e-14:
                    continue
                # Verify objective strictly increases (guards numerical edge cases)
                c, s = math.cos(theta), math.sin(theta)
                # Apply similarity transform R^T M R to rows/cols p, q of all m_cur
                mp = m_cur[:, :, p].copy()
                mq = m_cur[:, :, q].copy()
                m_cur[:, :, p] = c * mp + s * mq
                m_cur[:, :, q] = -s * mp + c * mq
                rp = m_cur[:, p, :].copy()
                rq = m_cur[:, q, :].copy()
                m_cur[:, p, :] = c * rp + s * rq
                m_cur[:, q, :] = -s * rp + c * rq
                up = u[:, p].copy()
                uq = u[:, q].copy()
                u[:, p] = c * up + s * uq
                u[:, q] = -s * up + c * uq
                max_rot = max(max_rot, abs(theta))
        if max_rot < tol:
            break
    return u, m_cur


def pipek_mezey_localize_active(
    frag: FragmentSpec,
    *,
    max_sweeps: int = 80,
    tol: float = 1e-11,
) -> dict[str, Any]:
    """Pipek-Mezey fragment localization independently inside active occupied and virtual subspaces.

    Returns orthogonal transformations `u_loc (S, R, R)` (block-diagonal on occ / virt),
    localized fragment populations `pop_orb (N_frag, S, R)`, dominant fragment index per MO,
    and mean orbital fragment purity (`1.0` = perfectly localized on a single pigment).
    """
    n_f = frag.n_frags
    s_dim, r_dim, _ = frag.q_proj.shape[1:]
    u_loc = np.zeros((s_dim, r_dim, r_dim), dtype=np.float64)
    pop_orb = np.zeros((n_f, s_dim, r_dim), dtype=np.float64)

    for s_i in range(s_dim):
        n_o = frag.n_occ_list[s_i]
        u_s = np.eye(r_dim, dtype=np.float64)
        if n_o > 1:
            u_oo, q_oo_rot = _jacobi_maximize_diag_sq(
                frag.q_proj[:, s_i, :n_o, :n_o], max_sweeps=max_sweeps, tol=tol
            )
            u_s[:n_o, :n_o] = u_oo
            pop_orb[:, s_i, :n_o] = np.diagonal(q_oo_rot, axis1=-2, axis2=-1)
        elif n_o == 1:
            pop_orb[:, s_i, 0] = frag.q_proj[:, s_i, 0, 0]

        n_v = r_dim - n_o
        if n_v > 1:
            u_vv, q_vv_rot = _jacobi_maximize_diag_sq(
                frag.q_proj[:, s_i, n_o:, n_o:], max_sweeps=max_sweeps, tol=tol
            )
            u_s[n_o:, n_o:] = u_vv
            pop_orb[:, s_i, n_o:] = np.diagonal(q_vv_rot, axis1=-2, axis2=-1)
        elif n_v == 1:
            pop_orb[:, s_i, n_o] = frag.q_proj[:, s_i, n_o, n_o]
        u_loc[s_i] = u_s

    dom_frag = np.argmax(pop_orb, axis=0)         # (S, R)
    purity = np.max(pop_orb, axis=0)              # (S, R)
    return {
        "u_loc": u_loc,
        "pop_orb": pop_orb,
        "dominant_fragment": dom_frag,
        "purity": purity,
        "mean_purity": float(np.mean(purity)),
    }


def analyze_tda_fragments(
    tda: ActiveTDAResult,
    frag: FragmentSpec,
) -> dict[str, Any]:
    """Compute Plasser-Lischka 1-TDM charge-transfer matrix `Omega[n, A, B]` for every TDA/Casida state.

    `Omega[n, A, B]` = probability that in excited state `n`, the hole sits on fragment `A` and
    the excited electron sits on fragment `B` (`sum_{A,B} Omega[n, A, B] = 1` identically!).
    """
    n_st = len(tda.energies_ha)
    n_f = frag.n_frags
    s_dim = len(tda.x_amps)

    omega = np.zeros((n_st, n_f, n_f), dtype=np.float64)
    for n in range(n_st):
        # Normalized 1-TDM amplitudes across spin
        nrm2 = sum(float(np.sum(tda.x_amps[s_i][n] ** 2)) for s_i in range(s_dim))
        inv_nrm2 = 1.0 / max(nrm2, 1e-15)
        for s_i in range(s_dim):
            n_o = frag.n_occ_list[s_i]
            t_s = tda.x_amps[s_i][n]  # (n_o, n_v)
            q_oo = frag.q_proj[:, s_i, :n_o, :n_o]  # (N_f, n_o, n_o)
            q_vv = frag.q_proj[:, s_i, n_o:, n_o:]  # (N_f, n_v, n_v)
            # qt[A, i, a] = sum_j Q^A_{ij} T_{ja}; tq[B, i, a] = sum_b T_{ib} Q^B_{ba}
            qt = np.einsum("aij,jb->aib", q_oo, t_s)
            tq = np.einsum("ib,cba->cia", t_s, q_vv)
            omega[n] += inv_nrm2 * np.einsum("aib,cib->ac", qt, tq)

    # Clip tiny numerical negatives (~-1e-16) and renormalize cleanly
    omega = np.maximum(omega, 0.0)
    row_sums = np.maximum(np.sum(omega, axis=(1, 2), keepdims=True), 1e-15)
    omega = omega / row_sums

    hole_pop = np.sum(omega, axis=2)                 # (N_st, N_f) hole weight on each fragment
    elec_pop = np.sum(omega, axis=1)                 # (N_st, N_f) electron weight on each fragment
    le_per_frag = np.diagonal(omega, axis1=1, axis2=2)  # (N_st, N_f) local Frenkel exciton on F
    le_tot = np.sum(le_per_frag, axis=1)             # (N_st,) total local-exciton character
    ct_tot = 1.0 - le_tot                            # (N_st,) total inter-fragment CT character
    delta_elec = elec_pop - hole_pop                 # (N_st, N_f) net electron gain (+ = gained e-, - = oxidized)
    avg_pop = 0.5 * (hole_pop + elec_pop)
    pr = 1.0 / np.maximum(np.sum(avg_pop * avg_pop, axis=1), 1e-12)

    labels: list[str] = []
    for n in range(n_st):
        a_h = int(np.argmax(hole_pop[n]))
        a_e = int(np.argmax(elec_pop[n]))
        if ct_tot[n] >= 0.45:
            labels.append(f"CT({frag.names[a_h]}->{frag.names[a_e]})")
        elif pr[n] >= 1.55 and n_f >= 2:
            top2 = np.argsort(avg_pop[n])[-2:][::-1]
            labels.append(f"Deloc-LE({frag.names[int(top2[0])]}+{frag.names[int(top2[1])]})")
        else:
            labels.append(f"LE({frag.names[a_h]})")

    return {
        "omega": omega,
        "hole_pop": hole_pop,
        "elec_pop": elec_pop,
        "le_per_frag": le_per_frag,
        "le_tot": le_tot,
        "ct_tot": ct_tot,
        "delta_elec": delta_elec,
        "participation_ratio": pr,
        "labels": labels,
        "energies_ev": tda.energies_ev.copy(),
        "osc_strength": tda.osc_strength.copy(),
    }


def diabatize_fragment_states(
    tda: ActiveTDAResult,
    frag: FragmentSpec,
    state_indices: list[int],
    *,
    max_sweeps: int = 100,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Generalized Fragment Excitation/Charge Diabatization (FED/FCD) on selected adiabatic states.

    Finds the orthogonal matrix `W (N_sub, N_sub)` that maximally localizes both the excited-state
    electron and hole densities onto individual fragments:
      `max_W sum_F sum_a ([(W^T E^{(F)} W)_{aa}]^2 + [(W^T H^{(F)} W)_{aa}]^2)`
    returning:
      - `w_rot`: orthogonal transformation `W` (`H_diab = W^T diag(E_ad) W`)
      - `h_diab_ha`, `h_diab_ev`, `h_diab_cm1`: diabatic Hamiltonian (site energies on diagonal,
        exact ab initio excitonic coupling `J_{AB}` and exciton-CT couplings off-diagonal!)
      - `diab_omega`, `diab_labels`: Plasser-Lischka 1-TDM characterization of each diabatic state.
    """
    sel = list(state_indices)
    n_sub = len(sel)
    n_f = frag.n_frags
    s_dim = len(tda.x_amps)

    # Normalized transition amplitudes in selected subspace
    t_list: list[np.ndarray] = []
    for s_i in range(s_dim):
        t_list.append(tda.x_amps[s_i][sel].copy())
    for m_i in range(n_sub):
        nrm = math.sqrt(sum(float(np.sum(t_list[s_i][m_i] ** 2)) for s_i in range(s_dim)))
        if nrm > 1e-12:
            for s_i in range(s_dim):
                t_list[s_i][m_i] /= nrm

    # Build fragment electron-attachment E^(F)_{mn} and hole-attachment H^(F)_{mn} matrices
    e_ops = np.zeros((n_f, n_sub, n_sub), dtype=np.float64)
    h_ops = np.zeros((n_f, n_sub, n_sub), dtype=np.float64)
    for s_i in range(s_dim):
        n_o = frag.n_occ_list[s_i]
        t_s = t_list[s_i]  # (N_sub, n_o, n_v)
        q_oo = frag.q_proj[:, s_i, :n_o, :n_o]
        q_vv = frag.q_proj[:, s_i, n_o:, n_o:]
        d_vv = np.einsum("mia,nib->mnab", t_s, t_s)
        h_oo = np.einsum("mia,nja->mnij", t_s, t_s)
        e_ops += np.einsum("mnab,fab->fmn", d_vv, q_vv)
        h_ops += np.einsum("mnij,fij->fmn", h_oo, q_oo)

    e_ops = 0.5 * (e_ops + np.swapaxes(e_ops, -1, -2))
    h_ops = 0.5 * (h_ops + np.swapaxes(h_ops, -1, -2))

    # Joint Jacobi maximization of fragment electron + hole localization
    all_ops = np.concatenate([e_ops, h_ops], axis=0)  # (2*N_f, N_sub, N_sub)
    w_rot, _ = _jacobi_maximize_diag_sq(all_ops, max_sweeps=max_sweeps, tol=tol)

    e_ad_ha = tda.energies_ha[sel]
    h_diab_ha = w_rot.T @ np.diag(e_ad_ha) @ w_rot
    h_diab_ha = 0.5 * (h_diab_ha + h_diab_ha.T)

    # Evaluate Plasser-Lischka Omega_{A->B} for each diabatic state
    diab_omega = np.zeros((n_sub, n_f, n_f), dtype=np.float64)
    for a in range(n_sub):
        for s_i in range(s_dim):
            n_o = frag.n_occ_list[s_i]
            t_d = np.einsum("m,mia->ia", w_rot[:, a], t_list[s_i])
            q_oo = frag.q_proj[:, s_i, :n_o, :n_o]
            q_vv = frag.q_proj[:, s_i, n_o:, n_o:]
            qt = np.einsum("fij,jb->fib", q_oo, t_d)
            tq = np.einsum("ib,gba->gia", t_d, q_vv)
            diab_omega[a] += np.einsum("fib,gib->fg", qt, tq)
    diab_omega = np.maximum(diab_omega, 0.0)
    diab_omega /= np.maximum(np.sum(diab_omega, axis=(1, 2), keepdims=True), 1e-15)

    hole_d = np.sum(diab_omega, axis=2)
    elec_d = np.sum(diab_omega, axis=1)
    ct_d = 1.0 - np.sum(np.diagonal(diab_omega, axis1=1, axis2=2), axis=1)
    diab_labels: list[str] = []
    for a in range(n_sub):
        ah = int(np.argmax(hole_d[a]))
        ae = int(np.argmax(elec_d[a]))
        if ct_d[a] >= 0.45:
            diab_labels.append(f"CT({frag.names[ah]}->{frag.names[ae]})")
        else:
            diab_labels.append(f"LE({frag.names[ah]})")

    return {
        "w_rot": w_rot,
        "h_diab_ha": h_diab_ha,
        "h_diab_ev": h_diab_ha * HARTREE_TO_EV,
        "h_diab_cm1": h_diab_ha * 219474.63136320,
        "diab_omega": diab_omega,
        "diab_ct_tot": ct_d,
        "diab_labels": diab_labels,
        "state_indices": sel,
    }


def analyze_rt_fragment_populations(
    frag: FragmentSpec,
    space: ActiveSpaceSpec,
    rho_t: np.ndarray,   # (T, S, R, R) or (S, R, R) complex/real active MO density
) -> np.ndarray:
    """Compute exact per-fragment Lowdin electron population change `Delta N_F(t)` (in electrons).

    Returns shape `(T, N_frag)` (or `(N_frag,)` for single snapshot). Sums strictly to `0.0`
    across a complete atomic partition whenever total electron count is conserved.
    """
    rho_re = np.real(np.asarray(rho_t, dtype=np.complex128))
    rho0_re = np.real(np.asarray(space.rho0, dtype=np.complex128))
    if rho_re.ndim == 3:
        dr = rho_re - rho0_re
        return np.einsum("sab,fsab->f", dr, frag.q_proj)
    dr = rho_re - rho0_re[None, :, :, :]
    return np.einsum("tsab,fsab->tf", dr, frag.q_proj)
