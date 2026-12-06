"""Multiscale Quantum-to-Macroscopic Kinetics Engine (Marcus ET, SHS PCET, Eyring TST, Master Eq & KMC).

General-purpose chemical kinetics module for `lio_jax` spanning 15+ orders of magnitude
(`10^-15 s` ultrafast photoexcitation -> `10^0 s` catalytic turnover):
  1. `marcus_et_rate`: non-adiabatic Marcus electron-transfer rate `k_ET (s^-1)` from ab initio
     CDFT-CI coupling `H_AB`, driving force `Delta G^0`, and reorganization energy `lambda`.
  2. `marcus_levich_jortner_rate`: quantum high-frequency mode vibronic Marcus-Levich-Jortner ET rate.
  3. `shs_pcet_rate`: Soudackov-Hammes-Schiffer (SHS) vibronic non-adiabatic Proton-Coupled
     Electron Transfer (PCET) rate with exact displaced-oscillator proton Franck-Condon overlaps
     (yielding exact H/D kinetic isotope effects `KIE = k_H / k_D`!).
  4. `eyring_tst_rate`: Eyring transition-state rate with Wigner tunneling (delegating to `thermochem.py`).
  5. `ReactionNetwork`, `solve_master_equation_bdf`, and `run_gillespie_kmc`: stiff BDF/Radau
     linear master equation (`dP/dt = K P`) and exact continuous-time Gillespie stochastic
     simulation (KMC) across logarithmic timescales (`10^-15 s -> 10^0 s`) with exact probability
     conservation, quantum yield, and catalytic turnover flux diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np
from scipy.integrate import solve_ivp

from .thermochem import (
    AMU_TO_KG,
    C_CM_S,
    H_PLANCK,
    KB_J,
    compute_eyring_rate,
)


EV_TO_J: float = 1.602176634e-19
HBAR_J_S: float = H_PLANCK / (2.0 * math.pi)
KB_EV_PER_K: float = KB_J / EV_TO_J
CM1_TO_EV: float = (H_PLANCK * C_CM_S) / EV_TO_J


def marcus_et_rate(
    h_ab_ev: float,
    delta_g_ev: float,
    reorg_ev: float,
    *,
    temperature_k: float = 298.15,
) -> dict[str, float]:
    """Non-adiabatic Marcus electron-transfer rate constant `k_ET (s^-1)`.

      `k_ET = (2*pi / hbar) * |H_AB|^2 * (4*pi*lambda*k_B*T)^{-1/2} * exp(-(Delta G^0 + lambda)^2 / (4*lambda*k_B*T))`
    """
    t_k = float(temperature_k)
    kbt_ev = KB_EV_PER_K * t_k
    lam = max(float(reorg_ev), 1e-9)
    h_j = abs(float(h_ab_ev)) * EV_TO_J
    lam_j = lam * EV_TO_J
    kbt_j = KB_J * t_k

    dg_act_ev = ((float(delta_g_ev) + lam) ** 2) / (4.0 * lam)
    pref = (2.0 * math.pi / HBAR_J_S) * (h_j * h_j) / math.sqrt(4.0 * math.pi * lam_j * kbt_j)
    k_s = pref * math.exp(max(-dg_act_ev / kbt_ev, -700.0))
    tau_s = (1.0 / k_s) if k_s > 0.0 else float("inf")
    return {
        "k_et_s": k_s,
        "tau_s": tau_s,
        "tau_ns": tau_s * 1e9,
        "dg_act_ev": dg_act_ev,
        "dg_act_kcal_mol": dg_act_ev * 23.06054783,
        "h_ab_ev": abs(float(h_ab_ev)),
        "delta_g_ev": float(delta_g_ev),
        "reorg_ev": lam,
    }


def marcus_levich_jortner_rate(
    h_ab_ev: float,
    delta_g_ev: float,
    reorg_outer_ev: float,
    *,
    omega_vib_cm1: float = 1500.0,
    huang_rhys_s: float = 0.5,
    temperature_k: float = 298.15,
    n_max: int = 12,
) -> dict[str, float]:
    """Marcus-Levich-Jortner (MLJ) ET rate with one effective quantum intramolecular mode."""
    hw_ev = float(omega_vib_cm1) * CM1_TO_EV
    s_hr = max(float(huang_rhys_s), 0.0)
    k_tot = 0.0
    fc_pref = math.exp(-s_hr)
    for n in range(int(n_max) + 1):
        fc_w = fc_pref * (s_hr ** n) / math.factorial(n)
        r_n = marcus_et_rate(
            h_ab_ev, float(delta_g_ev) + n * hw_ev, reorg_outer_ev, temperature_k=temperature_k
        )
        k_tot += fc_w * r_n["k_et_s"]
    tau_s = (1.0 / k_tot) if k_tot > 0.0 else float("inf")
    return {
        "k_mlj_s": k_tot,
        "tau_s": tau_s,
        "tau_ns": tau_s * 1e9,
        "reorg_outer_ev": float(reorg_outer_ev),
        "huang_rhys_s": s_hr,
        "omega_vib_cm1": float(omega_vib_cm1),
    }


def _harmonic_fc_overlap_sq(mu: int, nu: int, s_hr: float) -> float:
    """Exact squared Franck-Condon overlap `|<mu | nu>|^2` between identical-frequency displaced HO states.

    Uses exact closed-form Laguerre/combinatorial series for `S = 0.5 * m * omega * (Delta R)^2 / hbar`:
      `<mu|nu> = exp(-S/2) * sqrt(mu! nu!) * sum_{k=0}^{min(mu,nu)} (-1)^{mu-k} S^{(mu+nu)/2 - k} / (k! (mu-k)! (nu-k)!)`.
    """
    if s_hr <= 1e-15:
        return 1.0 if mu == nu else 0.0
    sqrt_s = math.sqrt(s_hr)
    acc = 0.0
    for k in range(min(mu, nu) + 1):
        sgn = -1.0 if ((mu - k) % 2 == 1) else 1.0
        pow_s = (sqrt_s ** (mu + nu - 2 * k))
        denom = math.factorial(k) * math.factorial(mu - k) * math.factorial(nu - k)
        acc += sgn * pow_s / denom
    ov = math.exp(-0.5 * s_hr) * math.sqrt(math.factorial(mu) * math.factorial(nu)) * acc
    return ov * ov


def shs_pcet_rate(
    h_ab_ev: float,
    delta_g_ev: float,
    reorg_ev: float,
    proton_shift_ang: float,
    *,
    proton_freq_cm1: float = 3000.0,
    proton_mass_amu: float = 1.00794,
    temperature_k: float = 298.15,
    n_vib: int = 6,
) -> dict[str, float]:
    """Soudackov-Hammes-Schiffer (SHS) vibronic non-adiabatic PCET rate `k_PCET (s^-1)`.

      `k_PCET = sum_{mu} P_mu * sum_{nu} |<chi_mu^R | chi_nu^P>|^2 * k_Marcus(H_AB, Delta G_{mu,nu}, lambda)`
    where `Delta G_{mu,nu} = Delta G^0 + (nu - mu) * hbar * omega_p` and `S_p = (m_p omega_p / 2 hbar) (Delta R_p)^2`.
    """
    t_k = float(temperature_k)
    kbt_ev = KB_EV_PER_K * t_k
    omega_rad_s = 2.0 * math.pi * C_CM_S * float(proton_freq_cm1)
    hw_ev = float(proton_freq_cm1) * CM1_TO_EV
    m_kg = float(proton_mass_amu) * AMU_TO_KG
    dr_m = float(proton_shift_ang) * 1.0e-10
    s_p = 0.5 * (m_kg * omega_rad_s / HBAR_J_S) * (dr_m * dr_m)

    # Boltzmann weights of reactant proton vibrational states mu = 0..n_vib-1
    e_mu = np.arange(int(n_vib), dtype=np.float64) * hw_ev
    w_mu = np.exp(-np.clip(e_mu / kbt_ev, 0.0, 700.0))
    p_mu = w_mu / np.sum(w_mu)

    k_tot = 0.0
    fc_00 = _harmonic_fc_overlap_sq(0, 0, s_p)
    for mu in range(int(n_vib)):
        if p_mu[mu] < 1e-16:
            continue
        for nu in range(int(n_vib)):
            fc2 = _harmonic_fc_overlap_sq(mu, nu, s_p)
            if fc2 < 1e-30:
                continue
            dg_mn = float(delta_g_ev) + (nu - mu) * hw_ev
            r_mn = marcus_et_rate(h_ab_ev, dg_mn, reorg_ev, temperature_k=t_k)
            k_tot += float(p_mu[mu]) * fc2 * r_mn["k_et_s"]

    tau_s = (1.0 / k_tot) if k_tot > 0.0 else float("inf")
    return {
        "k_pcet_s": k_tot,
        "tau_s": tau_s,
        "tau_ns": tau_s * 1e9,
        "tau_us": tau_s * 1e6,
        "huang_rhys_proton": s_p,
        "fc_00_sq": fc_00,
        "proton_mass_amu": float(proton_mass_amu),
        "proton_shift_ang": float(proton_shift_ang),
    }


def eyring_tst_rate(
    dg_barrier_kcal_mol: float,
    *,
    temperature_k: float = 298.15,
    imag_freq_cm1: float | None = None,
    transmission_kappa: float = 1.0,
) -> dict[str, float]:
    """Eyring transition-state rate constant with Wigner tunneling (`thermochem.compute_eyring_rate`)."""
    return compute_eyring_rate(
        dg_barrier_kcal_mol,
        temperature_k=temperature_k,
        imag_freq_cm1=imag_freq_cm1,
        transmission_kappa=transmission_kappa,
    )


@dataclass
class ReactionNetwork:
    """Directed continuous-time Markov kinetic network `dP/dt = K P` across arbitrary timescales."""

    states: list[str]
    transitions: list[tuple[int, int, float, str]] = field(default_factory=list)  # (src, dst, rate_s, label)

    def state_index(self, state: int | str) -> int:
        if isinstance(state, (int, np.integer)):
            return int(state)
        return self.states.index(str(state))

    def add_transition(
        self,
        src: int | str,
        dst: int | str,
        rate_s: float,
        *,
        label: str = "",
        reverse_rate_s: float | None = None,
    ) -> None:
        i = self.state_index(src)
        j = self.state_index(dst)
        if rate_s < 0.0:
            raise ValueError(f"Negative rate {rate_s} on transition {src} -> {dst}")
        self.transitions.append((i, j, float(rate_s), label or f"{self.states[i]}->{self.states[j]}"))
        if reverse_rate_s is not None and reverse_rate_s > 0.0:
            self.transitions.append((j, i, float(reverse_rate_s), f"{self.states[j]}->{self.states[i]}"))

    def rate_matrix(self) -> np.ndarray:
        """Build column-stochastic generator matrix `K (N, N)` (`sum_i K_{ij} == 0`, `dP/dt = K P`)."""
        n = len(self.states)
        k_mat = np.zeros((n, n), dtype=np.float64)
        for src, dst, r, _ in self.transitions:
            if src != dst and r > 0.0:
                k_mat[dst, src] += r
                k_mat[src, src] -= r
        return k_mat


def solve_master_equation_bdf(
    network: ReactionNetwork,
    p0: Sequence[float],
    t_eval_s: Sequence[float],
    *,
    method: str = "Radau",  # "Radau" | "BDF"
    rtol: float = 1e-10,
    atol: float = 1e-13,
) -> dict[str, Any]:
    """Solve stiff Master Equation `dP/dt = K P` across arbitrary logarithmic timescales (`10^-15 s -> 10^0 s`)."""
    k_mat = network.rate_matrix()
    p_init = np.asarray(p0, dtype=np.float64).ravel()
    p_init = p_init / max(float(np.sum(p_init)), 1e-30)
    t_grid = np.asarray(t_eval_s, dtype=np.float64).ravel()
    if t_grid[0] < 0.0 or np.any(np.diff(t_grid) < 0.0):
        raise ValueError("t_eval_s must be non-negative and monotonically non-decreasing")

    def _rhs(_t: float, y: np.ndarray) -> np.ndarray:
        return k_mat @ y

    def _jac(_t: float, _y: np.ndarray) -> np.ndarray:
        return k_mat

    sol = solve_ivp(
        _rhs,
        (0.0, float(t_grid[-1])),
        p_init,
        method=method,
        t_eval=t_grid,
        jac=_jac,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"Master equation solver ({method}) failed: {sol.message}")

    pop = sol.y.T  # (T, N)
    max_prob_drift = float(np.max(np.abs(np.sum(pop, axis=1) - 1.0)))

    # Compute cumulative integrated flux along every named transition via trapezoidal integration on t_grid
    cum_flux: dict[str, np.ndarray] = {}
    for src, dst, r, lbl in network.transitions:
        rate_t = r * pop[:, src]
        dt_arr = np.diff(t_grid)
        inc = 0.5 * (rate_t[:-1] + rate_t[1:]) * dt_arr
        cum_flux[lbl] = np.concatenate([[0.0], np.cumsum(inc)])

    return {
        "states": list(network.states),
        "t_s": t_grid,
        "populations": pop,
        "max_prob_drift": max_prob_drift,
        "cumulative_flux": cum_flux,
        "k_matrix": k_mat,
    }


def run_gillespie_kmc(
    network: ReactionNetwork,
    init_state: int | str,
    t_end_s: float,
    *,
    n_traj: int = 2000,
    t_grid_s: Sequence[float] | None = None,
    count_labels: Sequence[str] | None = None,
    max_events_per_traj: int = 100_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Exact continuous-time Gillespie Stochastic Simulation Algorithm (KMC) across `n_traj` trajectories."""
    n_st = len(network.states)
    s0 = network.state_index(init_state)
    t_end = float(t_end_s)
    if t_grid_s is None:
        t_grid = np.concatenate([[0.0], np.geomspace(max(t_end * 1e-12, 1e-15), t_end, 120)])
    else:
        t_grid = np.asarray(t_grid_s, dtype=np.float64).ravel()
    n_t = len(t_grid)

    # Pre-index outgoing transitions per state for O(out_degree) event selection
    out_dst: list[np.ndarray] = []
    out_cdf: list[np.ndarray] = []
    out_tot: np.ndarray = np.zeros((n_st,), dtype=np.float64)
    out_lbl: list[list[str]] = []

    by_src: list[list[tuple[int, float, str]]] = [[] for _ in range(n_st)]
    for src, dst, r, lbl in network.transitions:
        if r > 0.0 and src != dst:
            by_src[src].append((dst, r, lbl))

    for i in range(n_st):
        if by_src[i]:
            dsts = np.array([x[0] for x in by_src[i]], dtype=np.int32)
            rates = np.array([x[1] for x in by_src[i]], dtype=np.float64)
            tot = float(np.sum(rates))
            out_dst.append(dsts)
            out_cdf.append(np.cumsum(rates) / tot)
            out_tot[i] = tot
            out_lbl.append([x[2] for x in by_src[i]])
        else:
            out_dst.append(np.zeros((0,), dtype=np.int32))
            out_cdf.append(np.zeros((0,), dtype=np.float64))
            out_tot[i] = 0.0
            out_lbl.append([])

    watch = set(count_labels) if count_labels is not None else {lbl for _, _, _, lbl in network.transitions}
    counts_by_lbl: dict[str, np.ndarray] = {lbl: np.zeros((n_traj,), dtype=np.int64) for lbl in watch}
    first_hit_s: dict[str, list[float]] = {lbl: [] for lbl in watch}
    pop_counts = np.zeros((n_t, n_st), dtype=np.int64)

    rng = np.random.default_rng(seed)

    for tr in range(int(n_traj)):
        st = s0
        t_cur = 0.0
        g_idx = 0
        hit_seen: set[str] = set()

        for _ in range(int(max_events_per_traj)):
            r_tot = float(out_tot[st])
            if r_tot <= 0.0:
                # Absorbing state: fill remaining time grid
                pop_counts[g_idx:, st] += 1
                break

            u1 = max(float(rng.random()), 1e-300)
            dt = -math.log(u1) / r_tot
            t_next = t_cur + dt

            # Record state on all grid timestamps in [t_cur, min(t_next, t_end)]
            while g_idx < n_t and t_grid[g_idx] < t_next:
                pop_counts[g_idx, st] += 1
                g_idx += 1

            if t_next >= t_end or g_idx >= n_t:
                break

            # Select transition channel
            u2 = float(rng.random())
            ch = int(np.searchsorted(out_cdf[st], u2, side="right"))
            if ch >= len(out_dst[st]):
                ch = len(out_dst[st]) - 1
            lbl = out_lbl[st][ch]
            if lbl in counts_by_lbl:
                counts_by_lbl[lbl][tr] += 1
                if lbl not in hit_seen:
                    hit_seen.add(lbl)
                    first_hit_s[lbl].append(t_next)
            st = int(out_dst[st][ch])
            t_cur = t_next
        else:
            # Hit event cap before t_end: fill remaining grid slots with final state
            if g_idx < n_t:
                pop_counts[g_idx:, st] += 1

    populations = pop_counts.astype(np.float64) / float(n_traj)
    mean_counts = {lbl: float(np.mean(arr)) for lbl, arr in counts_by_lbl.items()}
    mean_first_passage_s = {
        lbl: (float(np.mean(vals)) if vals else float("inf")) for lbl, vals in first_hit_s.items()
    }
    return {
        "states": list(network.states),
        "t_s": t_grid,
        "populations": populations,
        "n_traj": int(n_traj),
        "mean_transition_counts": mean_counts,
        "mean_first_passage_s": mean_first_passage_s,
    }
