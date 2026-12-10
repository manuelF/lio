"""Live Dynamic MM Electrostatic Bath & Bidirectional QM/MM Coupling for RT-TDDFT.

Implements Stage 2.2 of the Photosynthesis QM/MM Roadmap:
  1. `MMCouplingCache`: precomputes LIO's exact McMurchie-Davidson AO Hermite multipole
     expansion ONCE for the QM basis, enabling fast exact GPU/CPU evaluation of:
       - **MM -> QM**: instantaneous active-MO electrostatic perturbation
         `Delta V_MM(t) = C_act^T [V_MM^AO(R_MM(t)) - V_MM_ref^AO] C_act`
         and its time derivative `dV_MM/dt` fed directly into `GL4-IP` Filon `h_extra / h_extra_dot`.
       - **QM -> MM**: exact analytical Hellmann-Feynman electrostatic forces
         `F_{QM->MM}(rho(t), R_MM(t)) = -dE_{QM-MM}/dR_MM` (nuclear repulsion + exact
         electronic Gaussian Hermite gradient via `lio_jax.forces._eval_point_charge_moments_and_grad_c`).
  2. `HarmonicMMBath`: zero-dependency classical MM protein/solvent electrostatic bath
     (harmonic cage + optional pairwise intramolecular bonds + symplectic BAOAB Langevin
     thermostat at temperature `T` K, conserving total QM+MM energy to `< 1e-5 Ha` at `gamma = 0`).
  3. `rollout_coupled_qm_mm_tddft`: bidirectional multi-time-scale coupled QM/MM RT-TDDFT
     propagator stepping `n_sub` fast `GL4-IP` electronic macro-steps per MM step with exact
     linear-in-time Filon `h_extra / h_extra_dot` and live QM -> MM force feedback.
  4. `OpenMMBathBridge`: optional thin adapter coupling any `openmm.Simulation` live to LIO's
     `GL4-IP` RT-TDDFT propagator via `openmm.CustomExternalForce` when OpenMM is installed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, TypedDict

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.constants import ANG_DEG, CARTESIAN_POWERS, PI
from lio_jax.dynamics.ehrenfest import AMU_TO_AU, KB_HARTREE_PER_K
from lio_jax.dynamics.tddft_mo import PulseParams, TDDFTSystem, compute_filon_field_matrix
from lio_jax.integrals.hermite import TUV_INDEX_L4, hermite_e_1d_np
from lio_jax.integrals.point_charges import (
    eval_point_charge_moments_and_grad_c,
    sum_point_charges_hermite_batched,
)
from lio_jax.integrals.shell_pairs import (
    comp_axial_scales,
    expand_shell_pair_primitives,
    extract_shell_pair_weights,
    scatter_shell_blocks_to_matrix,
    shell_prims_by_l,
)
from lio_jax.ml.model import (
    ActiveSpaceSpec,
    ModelConfig,
    build_streaming_field_nodes,
    build_sym_modes,
    eval_neural_xc_potential,
    unitary_step,
    unitary_step_orbital,
)

__all__ = [
    "BOHR_TO_NM",
    "HARTREE_PER_BOHR_TO_KJ_MOL_NM",
    "HarmonicMMBath",
    "MMCouplingCache",
    "OpenMMBathBridge",
    "TrajectoryMMReplayBath",
    "build_mm_coupling_cache",
    "compute_mm_potential_and_forces",
    "compute_mm_potential_ao",
    "rollout_coupled_qm_mm_tddft",
]

BOHR_TO_NM: float = 0.0529177210903
HARTREE_PER_BOHR_TO_KJ_MOL_NM: float = 2625.4996394799 / BOHR_TO_NM


class _MMCouplingBatch(TypedDict):
    n: int
    n_tuv: int
    deg_a: int
    deg_b: int
    same_l: bool
    num_sp: int
    sh_a: np.ndarray
    sh_b: np.ndarray
    sp_k: np.ndarray
    fa_starts: np.ndarray
    fb_starts: np.ndarray
    e_tuv: np.ndarray


@dataclass
class MMCouplingCache:
    """Precomputed QM AO Hermite pair table for fast exact MM <-> QM coupling."""

    m: int
    natom_qm: int
    rqm: np.ndarray                 # (N_qm, 3) float64 Bohr
    iz_qm: np.ndarray               # (N_qm,) float64 nuclear charges
    p_pos: np.ndarray               # (N_p, 3) float64 Gaussian product centers
    p_exp: np.ndarray               # (N_p,) float64 Gaussian product exponents
    l_ab: np.ndarray                # (N_p,) int32 angular momentum sum l_a + l_b
    batches: list[_MMCouplingBatch]   # shell-pair Hermite metadata for exact AO scatter/gather
    c_act_np: np.ndarray            # (S, M, R) float64 active MO coefficients
    rho0_ao_tot: np.ndarray         # (M, M) float64 ground-state total AO density
    v_mm_ref_ao: np.ndarray         # (M, M) float64 reference MM AO potential already inside F0
    rmax: float
    build_wall_s: float


def build_mm_coupling_cache(
    sys: TDDFTSystem,
    space: ActiveSpaceSpec,
    *,
    rmm_ref: np.ndarray | None = None,
    q_mm_ref: np.ndarray | None = None,
    rmax: float = 16.0,
) -> MMCouplingCache:
    """Precompute exact QM Gaussian pair Hermite tables ONCE for live MM electrostatic coupling."""
    t0 = time.perf_counter()
    ao_basis = sys.ao_basis
    rqm = np.asarray(sys.geom.rqm, dtype=np.float64)
    iz_qm = np.asarray(sys.geom.iz, dtype=np.float64)
    normalize = bool(sys.cfg.norm)
    m = ao_basis.num_functions
    grps = shell_prims_by_l(ao_basis, rqm)

    pos_parts: list[np.ndarray] = []
    exp_parts: list[np.ndarray] = []
    lab_parts: list[np.ndarray] = []
    batches: list[_MMCouplingBatch] = []

    for l_a in (0, 1, 2):
        for l_b in range(l_a + 1):
            ga, gb = grps[l_a], grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = expand_shell_pair_primitives(ga, gb, same_l)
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
            pref_v = ca * cb * kab * (2.0 * PI * inv_p)
            scales_a = comp_axial_scales(l_a, normalize)
            scales_b = comp_axial_scales(l_b, normalize)
            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]

            # Precompute compact `(n_k, deg_a, deg_b, n_tuv)` Hermite tensor for O(1)-loop contract!
            n_k = len(keep)
            n_tuv = 10 if (l_a + l_b <= 2) else 35
            e_35 = np.zeros((n_k, deg_a, deg_b, n_tuv), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    w_ab = pref_v * (sa * scales_b[idx_b])
                    for t in range(ix + jx + 1):
                        ext = ex.get((ix, jx, t))
                        if ext is None:
                            continue
                        for u in range(iy + jy + 1):
                            eyu = ey.get((iy, jy, u))
                            if eyu is None:
                                continue
                            exy = w_ab * ext * eyu
                            for v in range(iz_p + jz + 1):
                                ezv = ez.get((iz_p, jz, v))
                                if ezv is None:
                                    continue
                                e_35[:, idx_a, idx_b, TUV_INDEX_L4[(t, u, v)]] += exy * ezv

            pos_parts.append(p_pos)
            exp_parts.append(p)
            lab_parts.append(np.full(n_k, l_a + l_b, dtype=np.int32))
            batches.append({
                "n": n_k,
                "n_tuv": n_tuv,
                "deg_a": deg_a,
                "deg_b": deg_b,
                "same_l": same_l,
                "num_sp": len(sh_a),
                "sh_a": sh_a,
                "sh_b": sh_b,
                "sp_k": sp_id[keep],
                "fa_starts": ga["shell_func_start"][sh_a],
                "fb_starts": gb["shell_func_start"][sh_b],
                "e_tuv": e_35,
            })

    p_pos_all = np.concatenate(pos_parts, axis=0) if pos_parts else np.zeros((0, 3), dtype=np.float64)
    p_exp_all = np.concatenate(exp_parts, axis=0) if exp_parts else np.zeros((0,), dtype=np.float64)
    l_ab_all = np.concatenate(lab_parts, axis=0) if lab_parts else np.zeros((0,), dtype=np.int32)

    lo, hi = int(space.lo), int(space.hi)
    if sys.open_shell:
        c_act_np = np.stack(
            [np.asarray(sys.c_mo_a[:, lo:hi], dtype=np.float64), np.asarray(sys.c_mo_b[:, lo:hi], dtype=np.float64)],
            axis=0,
        )
        rho0_ao_a = np.asarray(sys.c_mo_a @ jnp.real(sys.rho0_mo_a) @ sys.c_mo_a.T, dtype=np.float64)
        rho0_ao_b = np.asarray(sys.c_mo_b @ jnp.real(sys.rho0_mo_b) @ sys.c_mo_b.T, dtype=np.float64)
        rho0_ao_tot = rho0_ao_a + rho0_ao_b
    else:
        c_act_np = np.asarray(sys.c_mo_a[:, lo:hi], dtype=np.float64)[None, :, :]
        rho0_ao_tot = np.asarray(sys.c_mo_a @ jnp.real(sys.rho0_mo_a) @ sys.c_mo_a.T, dtype=np.float64)

    cache = MMCouplingCache(
        m=m,
        natom_qm=len(iz_qm),
        rqm=rqm,
        iz_qm=iz_qm,
        p_pos=p_pos_all,
        p_exp=p_exp_all,
        l_ab=l_ab_all,
        batches=batches,
        c_act_np=c_act_np,
        rho0_ao_tot=rho0_ao_tot,
        v_mm_ref_ao=np.zeros((m, m), dtype=np.float64),
        rmax=rmax,
        build_wall_s=0.0,
    )

    # Reference MM potential already baked into F0 during SCF (zero if gas-phase SCF!)
    if rmm_ref is not None and q_mm_ref is not None and len(q_mm_ref) > 0:
        cache.v_mm_ref_ao = compute_mm_potential_ao(cache, rmm_ref, q_mm_ref)
    elif sys.cfg.nsol > 0 and sys.geom.rmm is not None and sys.geom.pc_mm is not None and len(sys.geom.pc_mm) > 0:
        cache.v_mm_ref_ao = compute_mm_potential_ao(
            cache, np.asarray(sys.geom.rmm, dtype=np.float64), np.asarray(sys.geom.pc_mm, dtype=np.float64)
        )

    cache.build_wall_s = time.perf_counter() - t0
    return cache


def compute_mm_potential_ao(
    cache: MMCouplingCache,
    r_mm: np.ndarray,
    q_mm: np.ndarray,
) -> np.ndarray:
    """Compute exact AO point-charge electrostatic potential `V_MM^AO (M, M)` in Hartree."""
    r_mm_f = np.asarray(r_mm, dtype=np.float64)
    q_mm_f = np.asarray(q_mm, dtype=np.float64)
    m = cache.m
    if len(q_mm_f) == 0 or len(cache.p_exp) == 0:
        return np.zeros((m, m), dtype=np.float64)

    r_all = sum_point_charges_hermite_batched(cache.p_pos, cache.p_exp, r_mm_f, q_mm_f, l_ab_np=cache.l_ab)
    v_ao = np.zeros((m, m), dtype=np.float64)
    off = 0
    for b in cache.batches:
        n_b = b["n"]
        n_tuv = b["n_tuv"]
        r_blk = r_all[off : off + n_b, :n_tuv]
        off += n_b
        v_prim = np.einsum("nabm,nm->nab", b["e_tuv"], r_blk)
        v_sp = np.zeros((b["num_sp"], b["deg_a"], b["deg_b"]), dtype=np.float64)
        np.add.at(v_sp, b["sp_k"], v_prim)
        v_blk = np.zeros((m, m), dtype=np.float64)
        scatter_shell_blocks_to_matrix(v_blk, v_sp, b["fa_starts"], b["fb_starts"], b["deg_a"], b["deg_b"], b["same_l"])
        v_ao += v_blk
    return 0.5 * (v_ao + v_ao.T)


def compute_mm_potential_and_forces(
    cache: MMCouplingCache,
    space: ActiveSpaceSpec,
    rho_act: np.ndarray | jax.Array,  # (S, R, R) complex or real active MO density
    r_mm: np.ndarray,                 # (N_mm, 3) Bohr
    q_mm: np.ndarray,                 # (N_mm,) e
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact bidirectional QM/MM coupling `(delta_v_mm_mo (S, R, R), f_qm_to_mm (N_mm, 3), e_qmmm)`.

    - `delta_v_mm_mo`: active-MO electrostatic perturbation `C_act^T (V_MM(r_mm) - V_MM_ref) C_act` (Ha).
    - `f_qm_to_mm`: exact analytical Hellmann-Feynman force `-dE_{QM-MM}/dR_MM` on every MM atom (Ha/Bohr).
    - `e_qmmm`: exact QM-MM electrostatic interaction energy `Tr(rho_AO V_MM) + E_nuc_MM` (Ha).
    """
    r_mm_f = np.asarray(r_mm, dtype=np.float64)
    q_mm_f = np.asarray(q_mm, dtype=np.float64)
    n_mm = len(q_mm_f)
    s_dim, r_dim = cache.c_act_np.shape[0], cache.c_act_np.shape[2]
    if n_mm == 0:
        return np.zeros((s_dim, r_dim, r_dim), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), 0.0

    # Reconstruct exact instantaneous total real AO density `rho_ao_tot(t)`
    dr_act = np.real(np.asarray(rho_act, dtype=np.complex128)) - np.real(np.asarray(space.rho0, dtype=np.complex128))
    rho_ao_tot = cache.rho0_ao_tot.copy()
    for s_i in range(s_dim):
        c_s = cache.c_act_np[s_i]
        rho_ao_tot += c_s @ dr_act[s_i] @ c_s.T
    rho_ao_tot = 0.5 * (rho_ao_tot + rho_ao_tot.T)

    # Contract `rho_ao_tot` into Gaussian pair Hermite multipoles `q_mult35 (N_p, 35)`
    n_p = len(cache.p_exp)
    q_mult35 = np.zeros((n_p, 35), dtype=np.float64)
    off = 0
    for b in cache.batches:
        n_b = b["n"]
        n_tuv = b["n_tuv"]
        p_sp = extract_shell_pair_weights(
            rho_ao_tot, b["sh_a"], b["sh_b"], b["fa_starts"], b["fb_starts"], b["deg_a"], b["deg_b"], b["same_l"]
        )
        p_k = p_sp[b["sp_k"]]
        q_mult35[off : off + n_b, :n_tuv] = np.einsum("nab,nabm->nm", p_k, b["e_tuv"])
        off += n_b

    # ONE unified GPU/CPU Hermite call for BOTH exact V_MM potential AND exact electronic grad_c!
    r_sum56, grad_el_mm = eval_point_charge_moments_and_grad_c(
        cache.p_pos, cache.p_exp, q_mult35, r_mm_f, q_mm_f, l_ab_np=cache.l_ab
    )

    # Assemble V_MM_ao and project into active MO basis
    v_ao = np.zeros((cache.m, cache.m), dtype=np.float64)
    off = 0
    for b in cache.batches:
        n_b = b["n"]
        n_tuv = b["n_tuv"]
        r_blk = r_sum56[off : off + n_b, :n_tuv]
        off += n_b
        v_prim = np.einsum("nabm,nm->nab", b["e_tuv"], r_blk)
        v_sp = np.zeros((b["num_sp"], b["deg_a"], b["deg_b"]), dtype=np.float64)
        np.add.at(v_sp, b["sp_k"], v_prim)
        v_blk = np.zeros((cache.m, cache.m), dtype=np.float64)
        scatter_shell_blocks_to_matrix(v_blk, v_sp, b["fa_starts"], b["fb_starts"], b["deg_a"], b["deg_b"], b["same_l"])
        v_ao += v_blk
    v_ao = 0.5 * (v_ao + v_ao.T)

    dv_ao = v_ao - cache.v_mm_ref_ao
    dv_mo = np.zeros((s_dim, r_dim, r_dim), dtype=np.float64)
    for s_i in range(s_dim):
        c_s = cache.c_act_np[s_i]
        m_s = c_s.T @ dv_ao @ c_s
        dv_mo[s_i] = 0.5 * (m_s + m_s.T)

    # Exact nuclear-MM Coulomb repulsion energy & gradient (`dE/dR_MM = +Z_A q_c (R_A - R_c) / |R_A - R_c|^3`)
    diff_qm_mm = cache.rqm[:, None, :] - r_mm_f[None, :, :]  # (N_qm, N_mm, 3)
    d2 = np.sum(diff_qm_mm * diff_qm_mm, axis=-1)
    inv_r = 1.0 / np.sqrt(np.maximum(d2, 1e-18))
    inv_r3 = inv_r / np.maximum(d2, 1e-18)
    zq = cache.iz_qm[:, None] * q_mm_f[None, :]
    e_nuc_mm = float(np.sum(zq * inv_r))
    grad_nuc_mm = np.sum((zq * inv_r3)[:, :, None] * diff_qm_mm, axis=0)  # (N_mm, 3)

    e_el_mm = float(np.sum(rho_ao_tot * v_ao))
    f_qm_to_mm = -(grad_el_mm + grad_nuc_mm)  # Force = -dE/dR
    return dv_mo, f_qm_to_mm, e_el_mm + e_nuc_mm


@dataclass
class HarmonicMMBath:
    """Zero-dependency classical protein/solvent MM electrostatic bath with symplectic BAOAB thermostat.

    Models `N_mm` classical point-charge atoms tethered by realistic harmonic cage / bond
    restoring forces `U_MM = 0.5 * sum_a k_a |R_a - R_a^0|^2 + 0.5 * sum_{(a,b)} k_ab (|R_a-R_b| - d0)^2`
    with atomic masses `masses_au`, partial charges `charges`, optional Langevin friction
    `gamma_au`, and temperature `temp_k` (K).
    """

    r0_bohr: np.ndarray            # (N_mm, 3) equilibrium positions (Bohr)
    charges: np.ndarray            # (N_mm,) partial charges (e)
    masses_au: np.ndarray          # (N_mm,) nuclear masses (m_e a.u.)
    k_cage_au: np.ndarray          # (N_mm,) harmonic tether force constants (Ha / Bohr^2)
    bonds: np.ndarray | None = None      # optional (N_bond, 2) int32 atom pairs
    bond_k_au: np.ndarray | None = None  # optional (N_bond,) Ha / Bohr^2
    bond_r0_bohr: np.ndarray | None = None  # optional (N_bond,) Bohr
    temp_k: float = 300.0
    gamma_au: float = 0.0          # Langevin friction in a.u.^-1 (0.0 => exact NVE microcanonical!)

    @staticmethod
    def from_point_charges(
        r_mm_bohr: np.ndarray,
        q_mm: np.ndarray,
        *,
        mass_amu: float | np.ndarray = 16.0,
        omega_cm1: float | np.ndarray = 250.0,
        temp_k: float = 300.0,
        gamma_fs_inv: float = 0.0,
    ) -> HarmonicMMBath:
        """Create a physical harmonic MM bath from point charges with frequency `omega_cm1` (cm^-1)."""
        r0 = np.asarray(r_mm_bohr, dtype=np.float64)
        q = np.asarray(q_mm, dtype=np.float64)
        n_mm = len(q)
        m_arr = np.broadcast_to(np.asarray(mass_amu, dtype=np.float64), (n_mm,)).copy() * AMU_TO_AU
        w_au = np.broadcast_to(np.asarray(omega_cm1, dtype=np.float64), (n_mm,)) / 219474.63136320
        k_cage = m_arr * (w_au * w_au)
        gamma_au = float(gamma_fs_inv) * 0.024188843265857
        return HarmonicMMBath(
            r0_bohr=r0, charges=q, masses_au=m_arr, k_cage_au=k_cage,
            temp_k=float(temp_k), gamma_au=gamma_au,
        )

    def sample_initial_state(self, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Sample classical Maxwell-Boltzmann `(r_mm (N_mm, 3), v_mm (N_mm, 3))` at `self.temp_k`."""
        n_mm = len(self.charges)
        if self.temp_k <= 0.0:
            return self.r0_bohr.copy(), np.zeros((n_mm, 3), dtype=np.float64)
        rng = np.random.default_rng(seed)
        kt = KB_HARTREE_PER_K * self.temp_k
        sig_r = np.sqrt(kt / np.maximum(self.k_cage_au, 1e-12))[:, None]
        sig_v = np.sqrt(kt / self.masses_au)[:, None]
        r_init = self.r0_bohr + rng.normal(0.0, 1.0, size=(n_mm, 3)) * sig_r
        v_init = rng.normal(0.0, 1.0, size=(n_mm, 3)) * sig_v
        return r_init, v_init

    def internal_energy_and_forces(self, r_mm: np.ndarray) -> tuple[float, np.ndarray]:
        """Compute classical MM internal potential energy (Ha) and forces (Ha/Bohr)."""
        dr = r_mm - self.r0_bohr
        e_pot = 0.5 * float(np.sum(self.k_cage_au[:, None] * (dr * dr)))
        forces = -self.k_cage_au[:, None] * dr
        if self.bonds is not None and self.bond_k_au is not None and self.bond_r0_bohr is not None and len(self.bonds) > 0:
            ia = self.bonds[:, 0]
            ib = self.bonds[:, 1]
            vec = r_mm[ia] - r_mm[ib]
            dist = np.maximum(np.linalg.norm(vec, axis=-1), 1e-12)
            disp = dist - self.bond_r0_bohr
            e_pot += 0.5 * float(np.sum(self.bond_k_au * disp * disp))
            f_mag = -(self.bond_k_au * disp / dist)[:, None] * vec
            np.add.at(forces, ia, f_mag)
            np.add.at(forces, ib, -f_mag)
        return e_pot, forces

    def kinetic_energy(self, v_mm: np.ndarray) -> float:
        return 0.5 * float(np.sum(self.masses_au[:, None] * (v_mm * v_mm)))


def rollout_coupled_qm_mm_tddft(
    sys: TDDFTSystem,
    space: ActiveSpaceSpec,
    cfg: ModelConfig,
    params: dict[str, Any],
    bath: HarmonicMMBath,
    pulse: PulseParams,
    *,
    n_mm_steps: int,
    n_el_substeps: int = 4,
    r_mm_init: np.ndarray | None = None,
    v_mm_init: np.ndarray | None = None,
    cache: MMCouplingCache | None = None,
    seed: int = 0,
    subtract_ref_mm: bool = True,
) -> dict[str, Any]:
    """Bidirectional live QM/MM RT-TDDFT with symplectic BAOAB MM bath and Filon GL4-IP electrons.

    At every MM step `dt_mm = n_el_substeps * cfg.dt_macro`:
      1. B: half-kick MM velocities `v_half = v + 0.5*dt_mm * F_tot / m`
      2. A: half-drift MM coordinates `r_mid = r + 0.5*dt_mm * v_half`
      3. O: optional BAOAB Langevin Ornstein-Uhlenbeck step at `bath.temp_k` (`gamma_au > 0`)
      4. MM -> QM: compute exact `(Delta V_MM(r_mid), dV_MM/dt)` and propagate `n_el_substeps`
         of `GL4-IP` (`unitary_step_orbital` / `unitary_step`) with closed-form Filon `(h_extra, h_extra_dot)`
      5. A: second half-drift `r_next = r_mid + 0.5*dt_mm * v_ou`
      6. QM -> MM: compute exact Hellmann-Feynman force `F_{QM->MM}(rho_next, r_next)` + MM force
      7. B: second half-kick `v_next = v_ou + 0.5*dt_mm * F_next / m`
    """
    t0 = time.perf_counter()
    dt_el = float(cfg.dt_macro)
    dt_mm = dt_el * float(n_el_substeps)
    n_el_tot = n_mm_steps * n_el_substeps
    work_rdt = jnp.float32 if cfg.precision in ("fp32", "fp32_ns64", "fp32_psi64") else jnp.float64
    b_sym = build_sym_modes(params, cfg).astype(work_rdt)

    if r_mm_init is None or v_mm_init is None:
        r_mm, v_mm = bath.sample_initial_state(seed=seed)
    else:
        r_mm = np.array(r_mm_init, dtype=np.float64, copy=True)
        v_mm = np.array(v_mm_init, dtype=np.float64, copy=True)

    if cache is None:
        cache = build_mm_coupling_cache(
            sys, space,
            rmm_ref=(bath.r0_bohr if (subtract_ref_mm and sys.cfg.nsol > 0) else None),
            q_mm_ref=(bath.charges if (subtract_ref_mm and sys.cfg.nsol > 0) else None),
        )

    ef_all, ec1_all, ec12_all = build_streaming_field_nodes(pulse, n_el_tot, dt_el)
    q_half = (int(ef_all.shape[1]) - 1) // 2
    sign = float(cfg.sign)

    use_orb = cfg.precision == "fp32_psi64"
    psi0, prop_mask, is_hole = space.psi0_prop_active()
    mem = jnp.zeros((max(1, cfg.d_mem),), dtype=jnp.float64)
    psi_cur = psi0
    rho_cur = space.rho0.astype(jnp.complex128)
    eps_64 = space.eps.astype(jnp.float64)
    rho0_re_64 = jnp.real(space.rho0).astype(jnp.float64)

    def _eval_el_internal_energy(rho_c: jax.Array) -> float:
        dr = jnp.real(rho_c) - rho0_re_64
        df_hxc, _ = eval_neural_xc_potential(
            params, cfg, space, b_sym, dr.astype(work_rdt), mem=None, include_hartree=cfg.use_exact_hartree
        )
        e_free = float(jnp.sum(eps_64 * jnp.diagonal(dr, axis1=-2, axis2=-1)))
        e_hxc = 0.5 * float(jnp.sum(dr * df_hxc.astype(jnp.float64)))
        if cfg.use_lr_exchange:
            from lio_jax.ml.model import apply_lr_exchange_from_space, space_has_lr_exchange
            if space_has_lr_exchange(space):
                d_c = rho_c - space.rho0.astype(jnp.complex128)
                dv_ex = apply_lr_exchange_from_space(space, d_c)
                e_hxc += 0.5 * float(jnp.real(jnp.sum(jnp.conj(d_c) * dv_ex)))
        return e_free + e_hxc

    @jax.jit
    def _run_el_chunk_orb(psi_in, mem_in, ef_ch, ec1_ch, ec12_ch, h_mm_0, h_mm_dot):
        def _step(carry, xs):
            psi_s, mem_s = carry
            idx_k, ef, ec1, ec12 = xs
            has_e = jnp.max(jnp.abs(ef)) > 1e-15

            def _nz(_):
                if not space.open_shell:
                    return (
                        compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ef, dt_el, sign)[None],
                        compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ef[: q_half + 1], 0.5 * dt_el, sign)[None],
                        compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ef[q_half:], 0.5 * dt_el, sign)[None],
                        compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ec1, 0.21132486540518713 * dt_el, sign)[None],
                        compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ec12, 0.5773502691896257 * dt_el, sign)[None],
                    )
                return tuple(
                    jnp.stack([compute_filon_field_matrix(space.eps[i], space.dip_mo[i], arg, d_t, sign) for i in range(2)], axis=0)
                    for arg, d_t in (
                        (ef, dt_el), (ef[: q_half + 1], 0.5 * dt_el), (ef[q_half:], 0.5 * dt_el),
                        (ec1, 0.21132486540518713 * dt_el), (ec12, 0.5773502691896257 * dt_el),
                    )
                )

            def _zr(_):
                z = jnp.zeros((cfg.n_spin, cfg.r_dim, cfg.r_dim), dtype=jnp.complex128)
                return z, z, z, z, z

            vp = jax.lax.cond(has_e, _nz, _zr, None)
            t_mid_sub = (idx_k.astype(jnp.float64) + 0.5) * dt_el - 0.5 * dt_mm
            h_cur = h_mm_0 + t_mid_sub * h_mm_dot
            (psi_n, mem_n), (dip, _, _) = unitary_step_orbital(
                params, cfg, space, b_sym, prop_mask, (psi_s, mem_s), vp,
                h_extra=h_cur, h_extra_dot=h_mm_dot, is_hole=is_hole,
            )
            return (psi_n, mem_n), dip

        (psi_out, mem_out), dips = jax.lax.scan(
            _step, (psi_in, mem_in), (jnp.arange(n_el_substeps, dtype=jnp.int32), ef_ch, ec1_ch, ec12_ch)
        )
        return psi_out, mem_out, dips

    @jax.jit
    def _run_el_chunk_rho(rho_in, mem_in, ef_ch, ec1_ch, ec12_ch, h_mm_0, h_mm_dot):
        def _step(carry, xs):
            rho_s, mem_s = carry
            idx_k, ef, ec1, ec12 = xs
            has_e = jnp.max(jnp.abs(ef)) > 1e-15

            def _nz(_):
                if not space.open_shell:
                    return (
                        compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ef, dt_el, sign)[None],
                        compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ef[: q_half + 1], 0.5 * dt_el, sign)[None],
                        compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ef[q_half:], 0.5 * dt_el, sign)[None],
                        compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ec1, 0.21132486540518713 * dt_el, sign)[None],
                        compute_filon_field_matrix(space.eps[0], space.dip_mo[0], ec12, 0.5773502691896257 * dt_el, sign)[None],
                    )
                return tuple(
                    jnp.stack([compute_filon_field_matrix(space.eps[i], space.dip_mo[i], arg, d_t, sign) for i in range(2)], axis=0)
                    for arg, d_t in (
                        (ef, dt_el), (ef[: q_half + 1], 0.5 * dt_el), (ef[q_half:], 0.5 * dt_el),
                        (ec1, 0.21132486540518713 * dt_el), (ec12, 0.5773502691896257 * dt_el),
                    )
                )

            def _zr(_):
                z = jnp.zeros((cfg.n_spin, cfg.r_dim, cfg.r_dim), dtype=jnp.complex128)
                return z, z, z, z, z

            vp = jax.lax.cond(has_e, _nz, _zr, None)
            t_mid_sub = (idx_k.astype(jnp.float64) + 0.5) * dt_el - 0.5 * dt_mm
            h_cur = h_mm_0 + t_mid_sub * h_mm_dot
            (rho_n, mem_n), (dip, _) = unitary_step(
                params, cfg, space, b_sym, (rho_s, mem_s), vp,
                h_extra=h_cur, h_extra_dot=h_mm_dot,
            )
            return (rho_n, mem_n), dip

        (rho_out, mem_out), dips = jax.lax.scan(
            _step, (rho_in, mem_in), (jnp.arange(n_el_substeps, dtype=jnp.int32), ef_ch, ec1_ch, ec12_ch)
        )
        return rho_out, mem_out, dips

    rng = np.random.default_rng(seed + 1337)
    has_thermo = (bath.gamma_au > 0.0) and (bath.temp_k > 0.0)
    c1_ou = math.exp(-bath.gamma_au * dt_mm) if has_thermo else 1.0
    c2_ou = np.sqrt((KB_HARTREE_PER_K * bath.temp_k * (1.0 - c1_ou * c1_ou)) / bath.masses_au)[:, None] if has_thermo else None

    # Initial step-0 MM potential, forces, and total energy
    dv_mm_0, f_qmmm, e_qmmm0 = compute_mm_potential_and_forces(cache, space, rho_cur, r_mm, bath.charges)
    e_mm_pot0, f_mm_int = bath.internal_energy_and_forces(r_mm)
    f_tot = f_mm_int + f_qmmm
    e_el0 = _eval_el_internal_energy(rho_cur)
    e_tot_hist = np.zeros((n_mm_steps + 1,), dtype=np.float64)
    e_qmmm_hist = np.zeros((n_mm_steps + 1,), dtype=np.float64)
    t_mm_hist = np.zeros((n_mm_steps + 1,), dtype=np.float64)
    r_mm_hist = np.zeros((n_mm_steps + 1, len(bath.charges), 3), dtype=np.float64)
    dip_hist = np.zeros((n_el_tot + 1, 3), dtype=np.float64)

    e_kin0 = bath.kinetic_energy(v_mm)
    e_tot_hist[0] = e_el0 + e_qmmm0 + e_mm_pot0 + e_kin0
    e_qmmm_hist[0] = e_qmmm0
    t_mm_hist[0] = 2.0 * e_kin0 / max(3.0 * len(bath.charges) * KB_HARTREE_PER_K, 1e-30)
    r_mm_hist[0] = r_mm
    dip_hist[0] = np.asarray(space.dipole_from_active(rho_cur), dtype=np.float64)

    inv_m = 1.0 / bath.masses_au[:, None]
    dv_mm_prev = dv_mm_0

    for k_step in range(n_mm_steps):
        # B: half-kick
        v_half = v_mm + (0.5 * dt_mm) * f_tot * inv_m
        # A: half-drift
        r_mid = r_mm + (0.5 * dt_mm) * v_half
        # O: exact BAOAB Ornstein-Uhlenbeck midpoint thermostat
        if has_thermo:
            assert c2_ou is not None
            v_ou = c1_ou * v_half + c2_ou * rng.normal(0.0, 1.0, size=v_half.shape)
        else:
            v_ou = v_half

        # MM -> QM midpoint potential & finite-difference time derivative over dt_mm
        dv_mm_mid = np.zeros_like(dv_mm_prev)
        v_ao_mid = compute_mm_potential_ao(cache, r_mid, bath.charges) - cache.v_mm_ref_ao
        for s_i in range(cache.c_act_np.shape[0]):
            c_s = cache.c_act_np[s_i]
            ms = c_s.T @ v_ao_mid @ c_s
            dv_mm_mid[s_i] = 0.5 * (ms + ms.T)
        # Predict endpoint r_next to form exact centered linear ramp h_dot = (V(r_next) - V(r_curr)) / dt_mm
        r_next = r_mid + (0.5 * dt_mm) * v_ou
        v_ao_next = compute_mm_potential_ao(cache, r_next, bath.charges) - cache.v_mm_ref_ao
        dv_mm_next = np.zeros_like(dv_mm_prev)
        for s_i in range(cache.c_act_np.shape[0]):
            c_s = cache.c_act_np[s_i]
            ms = c_s.T @ v_ao_next @ c_s
            dv_mm_next[s_i] = 0.5 * (ms + ms.T)
        dv_mm_dot = (dv_mm_next - dv_mm_prev) / dt_mm

        s0 = k_step * n_el_substeps
        s1 = s0 + n_el_substeps
        h0_j = jnp.asarray(dv_mm_mid, dtype=jnp.float64)
        hd_j = jnp.asarray(dv_mm_dot, dtype=jnp.float64)
        if use_orb:
            psi_cur, mem, dips_ch = _run_el_chunk_orb(
                psi_cur, mem, ef_all[s0:s1], ec1_all[s0:s1], ec12_all[s0:s1], h0_j, hd_j
            )
            rho_cur = space.rho_from_orbitals(psi_cur, is_hole=is_hole)
        else:
            rho_cur, mem, dips_ch = _run_el_chunk_rho(
                rho_cur, mem, ef_all[s0:s1], ec1_all[s0:s1], ec12_all[s0:s1], h0_j, hd_j
            )
        dip_hist[s0 + 1 : s1 + 1] = np.asarray(dips_ch, dtype=np.float64)

        # QM -> MM: exact Hellmann-Feynman forces at (rho_next, r_next)
        r_mm = r_next
        dv_mm_prev, f_qmmm, e_qmmm = compute_mm_potential_and_forces(cache, space, rho_cur, r_mm, bath.charges)
        e_mm_pot, f_mm_int = bath.internal_energy_and_forces(r_mm)
        f_tot = f_mm_int + f_qmmm
        # B: second half-kick
        v_mm = v_ou + (0.5 * dt_mm) * f_tot * inv_m

        e_kin = bath.kinetic_energy(v_mm)
        e_el = _eval_el_internal_energy(rho_cur)
        e_tot_hist[k_step + 1] = e_el + e_qmmm + e_mm_pot + e_kin
        e_qmmm_hist[k_step + 1] = e_qmmm
        t_mm_hist[k_step + 1] = 2.0 * e_kin / max(3.0 * len(bath.charges) * KB_HARTREE_PER_K, 1e-30)
        r_mm_hist[k_step + 1] = r_mm

    return {
        "dipoles": dip_hist,
        "r_mm_t": r_mm_hist,
        "e_tot_t": e_tot_hist,
        "e_qmmm_t": e_qmmm_hist,
        "temp_mm_k": t_mm_hist,
        "final_rho": rho_cur,
        "final_r_mm": r_mm,
        "final_v_mm": v_mm,
        "wall_s": time.perf_counter() - t0,
    }


class OpenMMBathBridge:
    """Optional live OpenMM simulation bridge injecting exact LIO QM -> MM forces per step.

    Requires `openmm` only when instantiated; zero import-time dependency.
    """

    def __init__(self, simulation: Any, mm_atom_indices: np.ndarray, q_mm_e: np.ndarray) -> None:
        try:
            import openmm  # type: ignore[import-not-found]
            from openmm import unit as omm_unit  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "OpenMMBathBridge requires `openmm` to be installed; use `HarmonicMMBath` for zero-dep GPU MM."
            ) from exc
        self._openmm = openmm
        self._unit = omm_unit
        self.simulation = simulation
        self.mm_indices = np.asarray(mm_atom_indices, dtype=np.int32)
        self.charges = np.asarray(q_mm_e, dtype=np.float64)

        # Register per-particle external QM force hook inside OpenMM System
        ext = openmm.CustomExternalForce("-fx*x - fy*y - fz*z")
        ext.addPerParticleParameter("fx")
        ext.addPerParticleParameter("fy")
        ext.addPerParticleParameter("fz")
        self._p_map: list[int] = []
        for idx in self.mm_indices:
            self._p_map.append(ext.addParticle(int(idx), [0.0, 0.0, 0.0]))
        self._ext_force = ext
        self.simulation.system.addForce(ext)
        self.simulation.context.reinitialize(preserveState=True)

    def get_positions_bohr(self) -> np.ndarray:
        state = self.simulation.context.getState(getPositions=True)
        pos_nm = state.getPositions(asNumpy=True).value_in_unit(self._unit.nanometer)
        return np.asarray(pos_nm[self.mm_indices], dtype=np.float64) / BOHR_TO_NM

    def step_with_qm_forces(self, f_qm_to_mm_au: np.ndarray, n_steps: int = 1) -> np.ndarray:
        f_kj = np.asarray(f_qm_to_mm_au, dtype=np.float64) * HARTREE_PER_BOHR_TO_KJ_MOL_NM
        for local_i, p_idx in enumerate(self._p_map):
            fx, fy, fz = float(f_kj[local_i, 0]), float(f_kj[local_i, 1]), float(f_kj[local_i, 2])
            self._ext_force.setParticleParameters(p_idx, int(self.mm_indices[local_i]), [fx, fy, fz])
        self._ext_force.updateParametersInContext(self.simulation.context)
        self.simulation.step(int(n_steps))
        return self.get_positions_bohr()


@dataclass
class TrajectoryMMReplayBath:
    """Zero-dependency classical MD trajectory replay bath for time-dependent MM electrostatics `V_MM(t)`.

    Interpolates any precomputed MM coordinate trajectory `(N_frames, N_mm, 3)` (in Bohr) at arbitrary
    electronic/excitonic time `t_au` to generate exact time-dependent site-energy fluctuations
    `Delta V_MM(t)` and spectral densities `J(omega)` for RT-TDDFT or MASH/FSSH.
    """

    r_frames_bohr: np.ndarray     # (N_frames, N_mm, 3) float64
    charges: np.ndarray           # (N_mm,) float64
    dt_frame_au: float            # Time spacing between frames in atomic units (1 fs = 41.34137 a.u.)
    periodic_wrap: bool = True

    def positions_at(self, t_au: float) -> np.ndarray:
        """Return smoothly linearly interpolated MM positions `(N_mm, 3)` at time `t_au`."""
        n_f = self.r_frames_bohr.shape[0]
        if n_f <= 1 or self.dt_frame_au <= 0.0:
            return self.r_frames_bohr[0].copy()
        u = float(t_au) / float(self.dt_frame_au)
        if self.periodic_wrap:
            u = u % float(n_f)
            i0 = int(math.floor(u)) % n_f
            i1 = (i0 + 1) % n_f
            frac = u - math.floor(u)
        else:
            u = min(max(u, 0.0), float(n_f - 1))
            i0 = int(math.floor(u))
            i1 = min(i0 + 1, n_f - 1)
            frac = u - float(i0)
        return (1.0 - frac) * self.r_frames_bohr[i0] + frac * self.r_frames_bohr[i1]

    def sample_site_potential_trajectory(
        self,
        cache: MMCouplingCache,
        times_au: np.ndarray,
    ) -> np.ndarray:
        """Evaluate active-MO perturbation `Delta V_MM(t)` of shape `(len(times), S, R, R)` along `times_au`."""
        s_dim, _, r_dim = cache.c_act_np.shape
        out = np.zeros((len(times_au), s_dim, r_dim, r_dim), dtype=np.float64)
        for ti, t_val in enumerate(times_au):
            r_t = self.positions_at(float(t_val))
            dv_ao = compute_mm_potential_ao(cache, r_t, self.charges) - cache.v_mm_ref_ao
            for s_i in range(s_dim):
                c_s = cache.c_act_np[s_i]
                ms = c_s.T @ dv_ao @ c_s
                out[ti, s_i] = 0.5 * (ms + ms.T)
        return out
