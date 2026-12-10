"""Exact Heisenberg-Dirac-van Vleck (HDvV) Spin Projection & Exchange Coupling Engine.

General-purpose multi-center magnetic cluster module for `lio_jax`:
  1. `generate_bs_spin_patterns`: minimal canonical broken-symmetry FlipSpin patterns for any
     N-center open-shell cluster spanning all pairwise exchange pathways `J_{ij}`.
  2. `fit_heisenberg_j_couplings`: exact 2-center Yamaguchi projection and general N-center
     Noodleman/Pantazis-Neese least-squares extraction of pairwise `J_{ij}` from BS-DFT energies.
  3. `diagonalize_hdvv_hamiltonian`: exact quantum diagonalization of
       `H_HDvV = -2 * sum_{i<j} J_{ij} (S_i . S_j)`
     in the minimal `M_S` sector (`0` or `1/2`, containing every spin multiplet `S` exactly once),
     extracting the full exact spin ladder `E(S)`, exact ground-state spin `S_0`, spin-projected
     total energy `E_proj(S_0)`, site spin-projection factors `rho_i = <S_i^z>/M_S`, and exact
     van Vleck molar magnetic susceptibility `chi(T)*T` (`cm^3 K mol^-1`).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
import math
from typing import Any, Sequence

import numpy as np

__all__ = [
    "HA_TO_CM1",
    "K_TO_CM1",
    "CURIE_PREFACTOR_CGS",
    "HeisenbergFitResult",
    "HDvVResult",
    "generate_bs_spin_patterns",
    "fit_heisenberg_j_couplings",
    "diagonalize_hdvv_hamiltonian",
]


HA_TO_CM1: float = 219474.63136320
K_TO_CM1: float = 0.6950348004861274        # k_B / (h * c) in cm^-1 / K
CURIE_PREFACTOR_CGS: float = 0.125048612    # N_A * mu_B^2 / (3 * k_B) in cm^3 K mol^-1 (for g=2: g^2/8 = 0.5002)


@dataclass
class HeisenbergFitResult:
    """Extracted pairwise Heisenberg exchange constants `J_{ij}` from BS-DFT energies."""

    n_centers: int
    local_spins: np.ndarray                 # (N,) half-integer local spins S_i
    pairs: list[tuple[int, int]]            # list of fitted (i, j) pairs with i < j
    j_couplings_cm1: dict[tuple[int, int], float]
    j_couplings_ha: dict[tuple[int, int], float]
    j_matrix_cm1: np.ndarray                # (N, N) symmetric exchange matrix (cm^-1)
    e0_ha: float                            # Heisenberg reference energy E_0 (Ha)
    fit_energies_ha: np.ndarray             # (N_cfg,) fitted BS energies (Ha)
    residuals_cm1: np.ndarray               # (N_cfg,) fit residuals (cm^-1)
    rms_residual_cm1: float
    method: str


@dataclass
class HDvVResult:
    """Exact quantum eigenstates, spin ladder, and magnetic properties of `H_HDvV`."""

    local_spins: np.ndarray                 # (N,) local spins S_i
    ms_sector: float                        # 0.0 (even total 2S) or 0.5 (odd total 2S)
    dim_ms: int                             # Dimension of minimal M_S sector
    energies_cm1: np.ndarray                # (D,) all eigenvalues in M_S sector, shifted so min=0 (cm^-1)
    energies_abs_cm1: np.ndarray            # (D,) raw eigenvalues of -2 sum J S_i.S_j (cm^-1)
    energies_ha: np.ndarray                 # (D,) absolute spin-projected energies E0 + E_k (Ha)
    total_spins: np.ndarray                 # (D,) exact total spin quantum number S for each state
    eigenvectors: np.ndarray                # (D, D) columns = eigenstates in M_S product basis
    ground_spin: float                      # Exact quantum ground-state total spin S_0
    first_excited_spin: float               # Total spin of first state above ground state (or S_0 if degenerate)
    first_excitation_cm1: float             # Energy gap to first non-degenerate excited spin state (cm^-1)
    e_proj_ground_ha: float                 # Spin-projected ground-state energy E_0 + E_HDvV(S_0) (Ha)
    spin_projection_factors: np.ndarray     # (N,) site spin projections <psi_0|S_i^z|psi_0> / M_S (at M_S=S_0)
    temperatures_k: np.ndarray | None = None
    chi_t_cgs: np.ndarray | None = None     # (T,) molar chi(T)*T in cm^3 K mol^-1
    mu_eff_bohr: np.ndarray | None = None   # (T,) effective magnetic moment mu_eff = sqrt(8*chi*T) in mu_B


def generate_bs_spin_patterns(
    n_centers: int,
    *,
    include_hs: bool = True,
    max_patterns: int | None = None,
) -> list[list[int]]:
    """Generate symmetry-unique broken-symmetry flip-index sets spanning all pairs `(i, j)`.

    Because flipping all `N` centers is time-reversal equivalent to flipping none (`sigma -> -sigma`),
    only subsets with `|flip| <= N // 2` (and for even `N` and `|flip| == N // 2`, subsets containing
    index `0` fixed as unflipped) are distinct!
    Returns list of 0-based lists of center indices to flip (`[]` = ferromagnetic HS reference).
    """
    n = int(n_centers)
    if n < 2:
        return [[]] if include_hs else []

    patterns: list[list[int]] = [[]] if include_hs else []
    max_k = n // 2
    for k in range(1, max_k + 1):
        for comb in combinations(range(n), k):
            if (n % 2 == 0) and (k == max_k) and (0 in comb):
                # Time-reversal duplicate of its complement (which excludes 0)
                continue
            patterns.append(list(comb))
            if max_patterns is not None and len(patterns) >= max_patterns:
                return patterns
    return patterns


def fit_heisenberg_j_couplings(
    energies_ha: Sequence[float],
    spin_signs: Sequence[Sequence[float]],
    *,
    local_spins: Sequence[float],
    s_squared_values: Sequence[float] | None = None,
    pairs: Sequence[tuple[int, int]] | None = None,
    method: str = "auto",  # "auto" | "ising_lsq" | "yamaguchi"
) -> HeisenbergFitResult:
    """Extract pairwise Heisenberg `J_{ij}` (`H = E_0 - 2 sum_{i<j} J_{ij} S_i . S_j`) from BS-DFT energies.

    Args:
      energies_ha: sequence of `N_cfg` DFT total energies in Hartree.
      spin_signs: `(N_cfg, N)` array of local center spin orientations (`+1`/`-1`, or signed local
        spin populations `s_i` whose signs define each broken-symmetry configuration).
      local_spins: `(N,)` formal local spin magnitudes `S_i` (e.g. `[1.5, 1.5, 1.5, 2.0]` for Mn4).
      s_squared_values: optional `(N_cfg,)` DFT `<S^2>` expectation values (used by exact 2-center
        Yamaguchi projection when `N == 2` or `method == 'yamaguchi'`).
      pairs: optional list of `(i, j)` pairs (`i < j`) to fit; defaults to all `N*(N-1)/2` pairs.
      method: `'yamaguchi'` (exact 2-center `<S^2>` projection or generalized Yamaguchi-weighted LSQ),
        `'ising_lsq'` (standard Noodleman/Pantazis-Neese Ising design matrix), or `'auto'`.
    """
    e_arr = np.asarray(energies_ha, dtype=np.float64).ravel()
    signs_raw = np.asarray(spin_signs, dtype=np.float64)
    s_loc = np.asarray(local_spins, dtype=np.float64).ravel()
    n_cfg, n = signs_raw.shape
    if len(s_loc) != n:
        raise ValueError(f"local_spins length {len(s_loc)} != spin_signs width {n}")
    if len(e_arr) != n_cfg:
        raise ValueError(f"energies_ha length {len(e_arr)} != spin_signs rows {n_cfg}")

    sig = np.where(signs_raw >= 0.0, 1.0, -1.0)
    pair_list = (
        [(int(min(i, j)), int(max(i, j))) for i, j in pairs]
        if pairs is not None
        else [(i, j) for i in range(n) for j in range(i + 1, n)]
    )
    n_pairs = len(pair_list)

    use_yam = (method == "yamaguchi") or (method == "auto" and n == 2 and n_pairs == 1 and s_squared_values is not None)

    if use_yam and n == 2 and n_pairs == 1 and s_squared_values is not None:
        s2_arr = np.asarray(s_squared_values, dtype=np.float64).ravel()
        # Exact Yamaguchi 2-center spin projection:
        #   E_cfg = E_0 - J * (<S^2>_cfg - S_1(S_1+1) - S_2(S_2+1))
        # so E_HS - E_BS = -J * (<S^2>_HS - <S^2>_BS)  =>  J = -(E_HS - E_BS) / (<S^2>_HS - <S^2>_BS)
        s_self = float(s_loc[0] * (s_loc[0] + 1.0) + s_loc[1] * (s_loc[1] + 1.0))
        a_mat = np.column_stack([np.ones(n_cfg, dtype=np.float64), -(s2_arr - s_self)])
        theta, *_ = np.linalg.lstsq(a_mat, e_arr, rcond=None)
        e0_ha = float(theta[0])
        j_vec_ha = np.array([float(theta[1])], dtype=np.float64)
        e_fit = a_mat @ theta
        meth_used = "yamaguchi_2center"
    else:
        # Generalized N-center Noodleman / Pantazis-Neese Ising design matrix:
        #   E_cfg = E_0 - 2 * sum_{(i,j)} J_{ij} * (sig_{cfg, i} * sig_{cfg, j} * S_i * S_j)
        # Optionally apply uniform Yamaguchi <S^2> scaling if requested via method == 'yamaguchi'
        a_mat = np.zeros((n_cfg, 1 + n_pairs), dtype=np.float64)
        a_mat[:, 0] = 1.0
        for p_idx, (i, j) in enumerate(pair_list):
            a_mat[:, 1 + p_idx] = -2.0 * (sig[:, i] * sig[:, j] * s_loc[i] * s_loc[j])

        if use_yam and s_squared_values is not None:
            # Scale pairwise terms by exact Yamaguchi ratio (<S^2>_cfg - sum S_i) / (<S^2>_Ising - sum S_i)
            s2_arr = np.asarray(s_squared_values, dtype=np.float64).ravel()
            s_z_tot = sig @ s_loc
            s2_ising = s_z_tot * s_z_tot + np.sum(s_loc)
            # For HS config (all same sign), exact ratio is 1.0; for BS configs, rescale cross-spin terms
            hs_mask = np.all(sig == sig[:, :1], axis=1)
            s2_hs_ref = float(np.mean(s2_arr[hs_mask])) if np.any(hs_mask) else float(np.max(s2_arr))
            s2_ising_hs = float((np.sum(s_loc)) ** 2 + np.sum(s_loc))
            for c_i in range(n_cfg):
                denom = s2_ising_hs - s2_ising[c_i]
                if abs(denom) > 1e-6:
                    scale_c = (s2_hs_ref - s2_arr[c_i]) / denom
                    # Replace cross-pair Ising sum consistently
                    if 0.2 <= scale_c <= 5.0:
                        for p_idx, (i, j) in enumerate(pair_list):
                            if sig[c_i, i] * sig[c_i, j] < 0.0:
                                a_mat[c_i, 1 + p_idx] *= scale_c
            meth_used = "yamaguchi_generalized_lsq"
        else:
            meth_used = "ising_lsq"

        e_shift = float(np.mean(e_arr))
        theta, *_ = np.linalg.lstsq(a_mat, e_arr - e_shift, rcond=None)
        e0_ha = float(theta[0]) + e_shift
        j_vec_ha = np.asarray(theta[1:], dtype=np.float64)
        e_fit = a_mat @ theta + e_shift

    j_mat_cm1 = np.zeros((n, n), dtype=np.float64)
    j_dict_ha: dict[tuple[int, int], float] = {}
    j_dict_cm1: dict[tuple[int, int], float] = {}
    for p_idx, (i, j) in enumerate(pair_list):
        jh = float(j_vec_ha[p_idx])
        jc = jh * HA_TO_CM1
        j_dict_ha[(i, j)] = jh
        j_dict_cm1[(i, j)] = jc
        j_mat_cm1[i, j] = jc
        j_mat_cm1[j, i] = jc

    res_cm1 = (e_arr - e_fit) * HA_TO_CM1
    rms_cm1 = float(np.sqrt(np.mean(res_cm1 * res_cm1))) if len(res_cm1) > 0 else 0.0

    return HeisenbergFitResult(
        n_centers=n,
        local_spins=s_loc,
        pairs=pair_list,
        j_couplings_cm1=j_dict_cm1,
        j_couplings_ha=j_dict_ha,
        j_matrix_cm1=j_mat_cm1,
        e0_ha=e0_ha,
        fit_energies_ha=e_fit,
        residuals_cm1=res_cm1,
        rms_residual_cm1=rms_cm1,
        method=meth_used,
    )


def _build_ms_basis(two_s_list: list[int], target_two_ms: int) -> list[tuple[int, ...]]:
    """Enumerate all product states `(2*m_1, ..., 2*m_N)` with `sum(2*m_i) == target_two_ms`."""
    ranges = [list(range(-ts, ts + 1, 2)) for ts in two_s_list]
    n = len(two_s_list)
    # Suffix min/max pruning keeps enumeration instant even for 6-8 spin centers
    suf_min = [0] * (n + 1)
    suf_max = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suf_min[i] = suf_min[i + 1] - two_s_list[i]
        suf_max[i] = suf_max[i + 1] + two_s_list[i]

    states: list[tuple[int, ...]] = []
    cur: list[int] = []

    def _dfs(idx: int, rem: int) -> None:
        if idx == n:
            if rem == 0:
                states.append(tuple(cur))
            return
        lo_next = suf_min[idx + 1]
        hi_next = suf_max[idx + 1]
        for tm in ranges[idx]:
            r_next = rem - tm
            if lo_next <= r_next <= hi_next:
                cur.append(tm)
                _dfs(idx + 1, r_next)
                cur.pop()

    _dfs(0, target_two_ms)
    return states


def _build_hdvv_and_s2_in_sector(
    two_s_list: list[int],
    j_mat_cm1: np.ndarray,
    target_two_ms: int,
) -> tuple[list[tuple[int, ...]], np.ndarray, np.ndarray]:
    """Build exact `H_HDvV` (cm^-1) and total-spin `S^2` matrices in a fixed `2*M_S` block."""
    basis = _build_ms_basis(two_s_list, target_two_ms)
    dim = len(basis)
    idx_map = {st: k for k, st in enumerate(basis)}
    n = len(two_s_list)
    s_vals = [0.5 * ts for ts in two_s_list]
    s_self_sum = sum(s * (s + 1.0) for s in s_vals)

    h_mat = np.zeros((dim, dim), dtype=np.float64)
    s2_mat = np.zeros((dim, dim), dtype=np.float64)

    for col, st in enumerate(basis):
        m_vals = [0.5 * tm for tm in st]
        # Diagonal: -2 sum_{i<j} J_{ij} m_i m_j  and  S^2 = sum S_i(S_i+1) + 2 sum_{i<j} m_i m_j
        diag_h = 0.0
        diag_s2 = s_self_sum
        for i in range(n):
            si = s_vals[i]
            mi = m_vals[i]
            for j in range(i + 1, n):
                sj = s_vals[j]
                mj = m_vals[j]
                j_ij = float(j_mat_cm1[i, j])
                mm = mi * mj
                diag_h += -2.0 * j_ij * mm
                diag_s2 += 2.0 * mm

                # Off-diagonal flip-flop: S_i^+ S_j^- (increases 2*m_i by +2, decreases 2*m_j by -2)
                if st[i] + 2 <= two_s_list[i] and st[j] - 2 >= -two_s_list[j]:
                    st_new = list(st)
                    st_new[i] += 2
                    st_new[j] -= 2
                    row = idx_map[tuple(st_new)]
                    amp = math.sqrt((si - mi) * (si + mi + 1.0) * (sj + mj) * (sj - mj + 1.0))
                    # H has -2 * J * (1/2) * S_i^+ S_j^- = -J * amp
                    h_mat[row, col] += -j_ij * amp
                    # S^2 has +2 * (1/2) * S_i^+ S_j^- = +amp
                    s2_mat[row, col] += amp

                # Off-diagonal flip-flop: S_i^- S_j^+
                if st[i] - 2 >= -two_s_list[i] and st[j] + 2 <= two_s_list[j]:
                    st_new = list(st)
                    st_new[i] -= 2
                    st_new[j] += 2
                    row = idx_map[tuple(st_new)]
                    amp = math.sqrt((si + mi) * (si - mi + 1.0) * (sj - mj) * (sj + mj + 1.0))
                    h_mat[row, col] += -j_ij * amp
                    s2_mat[row, col] += amp

        h_mat[col, col] = diag_h
        s2_mat[col, col] = diag_s2

    h_mat = 0.5 * (h_mat + h_mat.T)
    s2_mat = 0.5 * (s2_mat + s2_mat.T)
    return basis, h_mat, s2_mat


def diagonalize_hdvv_hamiltonian(
    local_spins: Sequence[float],
    j_couplings_cm1: dict[tuple[int, int], float] | np.ndarray,
    *,
    e0_ha: float = 0.0,
    g_factor: float = 2.0,
    temperatures_k: Sequence[float] | None = None,
) -> HDvVResult:
    """Exact diagonalization of the quantum Heisenberg-Dirac-van Vleck spin Hamiltonian.

    Diagonalizes `H_HDvV = -2 * sum_{i<j} J_{ij} (S_i . S_j)` in the minimal `M_S` block
    (`M_S = 0` for integer total spin, `M_S = 1/2` for half-integer total spin), which contains
    every total-spin multiplet `S` exactly once. Because `[H_HDvV, S^2] = 0`, adds a tiny
    commuting tie-breaker `1e-9 * S^2` during eigendecomposition so degenerate states of
    different total spin `S` are cleanly separated into exact `S^2` eigenstates!
    """
    s_loc = np.asarray(local_spins, dtype=np.float64).ravel()
    n = len(s_loc)
    two_s = [int(round(2.0 * float(s))) for s in s_loc]
    for ts, sv in zip(two_s, s_loc):
        if ts < 0 or abs(0.5 * ts - float(sv)) > 1e-6:
            raise ValueError(f"local_spins must be non-negative half-integers, got {sv}")

    if isinstance(j_couplings_cm1, dict):
        j_mat = np.zeros((n, n), dtype=np.float64)
        for (i, j), val in j_couplings_cm1.items():
            if i != j:
                j_mat[int(i), int(j)] = float(val)
                j_mat[int(j), int(i)] = float(val)
    else:
        j_mat = np.asarray(j_couplings_cm1, dtype=np.float64)
        j_mat = 0.5 * (j_mat + j_mat.T)

    two_s_tot = sum(two_s)
    target_two_ms = two_s_tot % 2  # 0 for integer total spin, 1 for half-integer total spin
    ms_sector = 0.5 * target_two_ms

    basis, h_mat, s2_mat = _build_hdvv_and_s2_in_sector(two_s, j_mat, target_two_ms)
    # Tiny commuting tie-breaker separates exact degeneracies by total spin S without perturbing E
    eps_tie = 1e-10 * max(1.0, float(np.max(np.abs(j_mat))))
    _, evecs = np.linalg.eigh(h_mat + eps_tie * s2_mat)
    # Exact Rayleigh quotients for H_HDvV and S^2
    e_raw = np.einsum("ik,ij,jk->k", evecs, h_mat, evecs)
    s2_exp = np.einsum("ik,ij,jk->k", evecs, s2_mat, evecs)
    order = np.argsort(e_raw)
    e_raw = e_raw[order]
    s2_exp = np.maximum(s2_exp[order], 0.0)
    evecs = evecs[:, order]

    # Exact total spin S from S(S+1) = s2_exp -> S = 0.5 * (-1 + sqrt(1 + 4*s2_exp))
    total_spins_raw = 0.5 * (-1.0 + np.sqrt(1.0 + 4.0 * s2_exp))
    total_spins = 0.5 * np.round(2.0 * total_spins_raw)

    e_min = float(e_raw[0])
    e_rel = e_raw - e_min
    e_abs_ha = float(e0_ha) + e_raw / HA_TO_CM1

    s0 = float(total_spins[0])
    # First non-degenerate excited state
    first_ex_s = s0
    first_ex_gap = 0.0
    for k in range(1, len(e_rel)):
        if e_rel[k] > 1e-6:
            first_ex_s = float(total_spins[k])
            first_ex_gap = float(e_rel[k])
            break

    # Site spin-projection coefficients rho_i = <S_0, M_S=S_0 | S_i^z | S_0, M_S=S_0> / S_0
    # (for S_0 > 0, diagonalize in M_S = S_0 sector to get exact stretched-state spin projections!)
    spin_proj = np.zeros((n,), dtype=np.float64)
    if s0 > 1e-6:
        two_s0 = int(round(2.0 * s0))
        if two_s0 == target_two_ms:
            b_st, v0 = basis, evecs[:, 0]
        else:
            b_st, h_st, s2_st = _build_hdvv_and_s2_in_sector(two_s, j_mat, two_s0)
            _, v_st = np.linalg.eigh(h_st + eps_tie * s2_st)
            e_st = np.einsum("ik,ij,jk->k", v_st, h_st, v_st)
            s2_st_exp = np.einsum("ik,ij,jk->k", v_st, s2_st, v_st)
            s_st = 0.5 * np.round(2.0 * 0.5 * (-1.0 + np.sqrt(1.0 + 4.0 * np.maximum(s2_st_exp, 0.0))))
            cand = np.where(np.abs(s_st - s0) < 0.25)[0]
            best_c = cand[int(np.argmin(e_st[cand]))]
            v0 = v_st[:, best_c]
        probs = v0 * v0
        m_arr = 0.5 * np.asarray(b_st, dtype=np.float64)  # (D_st, N)
        spin_proj = (probs @ m_arr) / s0

    # Exact van Vleck magnetic susceptibility chi(T)*T (cm^3 K mol^-1):
    #   chi(T)*T = (N_A g^2 mu_B^2 / 3 k_B) * [sum_k (2 S_k + 1) S_k(S_k+1) exp(-E_k / k_B T)] / [sum_k (2 S_k + 1) exp(-E_k / k_B T)]
    t_arr: np.ndarray | None = None
    chi_t: np.ndarray | None = None
    mu_eff: np.ndarray | None = None
    if temperatures_k is not None:
        t_arr = np.asarray(temperatures_k, dtype=np.float64).ravel()
        deg = 2.0 * total_spins + 1.0
        s_s1 = total_spins * (total_spins + 1.0)
        chi_t = np.zeros_like(t_arr)
        for ti, temp in enumerate(t_arr):
            if temp <= 1e-9:
                # Zero-temperature limit: ground multiplet only
                g_mask = e_rel < 1e-6
                num = float(np.sum(deg[g_mask] * s_s1[g_mask]))
                den = float(np.sum(deg[g_mask]))
            else:
                beta_e = np.clip(e_rel / (K_TO_CM1 * float(temp)), 0.0, 700.0)
                w = deg * np.exp(-beta_e)
                num = float(np.sum(w * s_s1))
                den = float(np.sum(w))
            chi_t[ti] = CURIE_PREFACTOR_CGS * (float(g_factor) ** 2) * (num / max(den, 1e-300))
        mu_eff = np.sqrt(np.maximum(8.0 * chi_t, 0.0))

    return HDvVResult(
        local_spins=s_loc,
        ms_sector=ms_sector,
        dim_ms=len(basis),
        energies_cm1=e_rel,
        energies_abs_cm1=e_raw,
        energies_ha=e_abs_ha,
        total_spins=total_spins,
        eigenvectors=evecs,
        ground_spin=s0,
        first_excited_spin=first_ex_s,
        first_excitation_cm1=first_ex_gap,
        e_proj_ground_ha=float(e_abs_ha[0]),
        spin_projection_factors=spin_proj,
        temperatures_k=t_arr,
        chi_t_cgs=chi_t,
        mu_eff_bohr=mu_eff,
    )
