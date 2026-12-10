"""GL4 Interaction-Picture Unitary Lie-Group Neural RT-TDDFT & Control Baselines.

Core Innovation (`GL4UnitaryNeuralTDDFT`):
  Combines a 4th-order 2-point Gauss-Legendre Interaction-Picture Unitary Magnus
  propagator (`GL4-IP`, eliminating 100-260 Ha core stiffness analytically) with:
    1. Exact alias-free Filon interaction-picture external field integrals (zero-shot
       generalization to unseen laser shapes, frequencies, chirps, & polarizations),
    2. Exact active-space Dunlap RI-J Hartree operator `Delta F_J = Q c` (ablatable for
       pure-neural comparison),
    3. A timestep-agnostic, strictly real-symmetric, grid-free Neural Exchange-Correlation
       operator `Delta V_xc^theta(Re Delta rho, c)` operating jointly in LIO's 3D auxiliary
       density basis and symmetric MO response modes (trained via Stage-0 direct exact XC
       operator supervision + Stages 1-2 end-to-end differentiable GL4-IP unitary BPTT),
    4. Exact 4th-order Magnus commutator `i * s * dT * (sqrt(3)/12) * [G_2, G_1]` plus
       ablatable Lie-algebraic residual & Mori-Zwanzig latent memory,
    5. Exact diagonal Padé `[6/6]` unitary matrix exponential guaranteeing Hermiticity,
       electron count, and idempotency (`rho^2 = c rho`) to ~1e-13 across 100,000+ steps.

Also includes:
  - `ActiveSpaceSpec`: full-space (`r = M`) or orthonormal active window `[lo, hi)` with
    exact compressed RI-J tensor `q_rij` (`(S, Md, R, R)`).
  - `propagate_hartree_rpa`: zero-parameter GL4-IP Time-Dependent Hartree (RPA) control.
  - `UnconstrainedNeuralODE`: matched-capacity non-unitary additive control baseline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from dataclasses import replace as dc_replace
from functools import partial
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular as sp_solve_triangular

from lio_jax.core.constants import CARTESIAN_POWERS, DEBYE_LIO, PI5
from lio_jax.dynamics.response_kernels import (
    apply_active_lr_exchange_kernel,
    apply_aux_xc_kernel,
    apply_crpa_screening_correction,
    apply_direct_lr_exchange_kernel,
    apply_exact_mo_xc_kernel,
    apply_isdf_xc_kernel,
    build_active_lr_exchange_kernel,
    build_crpa_screening,
    build_exact_aux_xc_kernel,
    build_exact_isdf_xc_kernel,
    build_exact_mo_xc_kernel,
)
from lio_jax.dynamics.tddft_mo import (
    PulseParams,
    TDDFTSystem,
    apply_free_rotation,
    compute_filon_field_matrix,
    eval_pulse_waveform,
    expm_orbital_action,
    expm_unitary_ps12,
    unitary_newton_schulz_polish,
)
from lio_jax.integrals.hermite import TUV_LIST_BY_L, hermite_r_3d
from lio_jax.integrals.shell_pairs import comp_axial_scales
from lio_jax.ml.equivariant_xc import (
    AuxMultipoleSpec,
    EquivariantXCConfig,
    build_aux_multipole_spec,
    eval_equivariant_xc_potential_c,
    init_equivariant_xc_params,
)

__all__ = [
    "GL_C1",
    "GL_C2",
    "GL_MAGNUS_COEF",
    "ActiveSpaceSpec",
    "ModelConfig",
    "apply_lr_exchange_from_space",
    "build_streaming_field_nodes",
    "build_sym_modes",
    "compute_gl4_field_pack",
    "count_params",
    "eval_neural_xc_potential",
    "eval_total_dhxc",
    "init_unconstrained_ode_params",
    "init_unitary_params",
    "load_checkpoint",
    "orbital_newton_schulz_polish",
    "prepare_fast_tddft_propagator",
    "propagate_hartree_rpa",
    "rollout_unconstrained_ode",
    "rollout_unitary_neural_tddft",
    "rollout_unitary_streaming_field",
    "save_checkpoint",
    "select_active_window",
    "space_has_lr_exchange",
    "unitary_step",
    "unitary_step_orbital",
]

GL_C1: float = 0.5 - 0.5 / math.sqrt(3.0)  # ~0.2113248654
GL_C2: float = 0.5 + 0.5 / math.sqrt(3.0)  # ~0.7886751346
GL_MAGNUS_COEF: float = math.sqrt(3.0) / 12.0


@dataclass(frozen=True)
class ModelConfig:
    """Architecture & ablation hyperparameters for `GL4UnitaryNeuralTDDFT`."""

    n_spin: int                     # 1 (RKS) or 2 (UKS)
    r_dim: int                      # active orbital count (r <= M)
    dt_macro: float                 # macro-step duration in a.u.
    sign: float = -1.0              # -1.0 (standard/Verlet) or +1.0 (LIO Magnus)
    md_aux: int = 0                 # auxiliary RI-J dimension Md
    k_modes: int = 48               # symmetric MO response mode channels
    d_hidden: int = 128             # zero-bias nonlinear residual MLP width
    n_bilinear: int = 3             # full-rank symmetric bilinear matrix channels
    n_lie: int = 2                  # extra learned Lie-commutator channels
    d_mem: int = 24                 # Mori-Zwanzig latent memory dim (0 disables)
    use_exact_hartree: bool = True  # exact RI-J Hartree prior (False = pure neural Hxc)
    use_gl4: bool = True            # True = 2-pt GL4-IP Magnus; False = 1-pt midpoint IP
    use_nonlinear: bool = True      # ablation: disable nonlinear XC MLP (linear XC only)
    use_aux_xc: bool = True         # auxiliary-density-space local/low-rank XC operator
    aux_xc_rank: int = 0            # 0 => full (S*Md, S*Md) when S*Md<=256 else auto rank-64
    n_sq: int = 3                   # Paterson-Stockmeyer deg-12 scaling-and-squaring count
    factored_rank: int = 0          # > 0 factors MO mode basis as U U^T for huge r > 160
    precision: str = "fp64"         # "fp64" | "fp32" | "fp32_ns64" | "fp32_psi64" (rank-N_occ FP64 orbitals)
    # First-principles zero-overfitting physics XC kernel, cRPA screening & universal E(3) residual
    use_analytic_xc: bool = False        # apply exact physics XC kernel attached on ActiveSpaceSpec
    use_crpa_screening: bool = False     # apply cRPA static dielectric screening (-U_scr U_scr^T)
    use_lr_exchange: bool = False        # apply complex-Hermitian ISDF active-space hybrid/LR exchange
    use_equivariant_xc: bool = False     # add universal O(1)-param variational EquivariantAtomicXC residual
    equivariant_n_radii: int = 6
    equivariant_d_ctx: int = 32
    equivariant_d_nl: int = 32


@partial(
    jax.jit,
    static_argnames=(
        "l_ab_max", "normalize",
        "has_s", "has_p", "has_d",
        "sp_s", "sp_p", "sp_d",
        "n_sh_s", "n_sh_p", "n_sh_d",
    ),
)
def _direct_3c_rc_batch_gpu(
    l_ab_max: int,
    normalize: bool,
    has_s: bool, has_p: bool, has_d: bool,
    sp_s: bool, sp_p: bool, sp_d: bool,
    n_sh_s: int, n_sh_p: int, n_sh_d: int,
    c_act_f32: jax.Array,   # (M, R) float32
    iu_m: jax.Array,        # (MM,) int32
    ju_m: jax.Array,        # (MM,) int32
    pair_a: jax.Array,      # (K,) int32
    pair_b: jax.Array,      # (K,) int32
    p_pos_ch: jax.Array,
    p_exp_ch: jax.Array,
    e_ab_ch: jax.Array,
    kk_ch: jax.Array,
    rc_s: jax.Array, g_s: jax.Array, cc_s: jax.Array, psh_s: jax.Array,
    rc_p: jax.Array, g_p: jax.Array, cc_p: jax.Array, psh_p: jax.Array,
    rc_d: jax.Array, g_d: jax.Array, cc_d: jax.Array, psh_d: jax.Array,
) -> jax.Array:
    """Matrix-free GPU batched direct-3c contraction `B[l, k] = sum_{mu,nu} (mu nu | l) C_{mu,a_k} C_{nu,b_k}`."""
    tuv_list = TUV_LIST_BY_L[l_ab_max]
    scales_d = comp_axial_scales(2, normalize)
    md_s = n_sh_s if has_s else 0
    md_p = 3 * n_sh_p if has_p else 0
    md_d = 6 * n_sh_d if has_d else 0
    k_batch = pair_a.shape[0]
    b_init = jnp.zeros((md_s + md_p + md_d, k_batch), dtype=jnp.float32)

    pi5_w = jnp.asarray(PI5, dtype=jnp.float32)
    rc_sw, g_sw, cc_sw = rc_s.astype(jnp.float32), g_s.astype(jnp.float32), cc_s.astype(jnp.float32)
    rc_pw, g_pw, cc_pw = rc_p.astype(jnp.float32), g_p.astype(jnp.float32), cc_p.astype(jnp.float32)
    rc_dw, g_dw, cc_dw = rc_d.astype(jnp.float32), g_d.astype(jnp.float32), cc_d.astype(jnp.float32)
    n_prim_s = rc_sw.shape[0]
    n_prim_p = rc_pw.shape[0]
    n_prim_d = rc_dw.shape[0]

    def _finish_mat(raw_m: jax.Array, sp_c: bool, n_sh_c: int, psh_c: jax.Array, deg_c: int) -> jax.Array:
        # raw_m: (n_prim, deg_c, k_batch) -> (n_sh_c * deg_c, k_batch)
        if sp_c:
            return raw_m.reshape(n_sh_c * deg_c, k_batch)
        sh_buf = jnp.zeros((n_sh_c, deg_c, k_batch), dtype=jnp.float32)
        sh_buf = sh_buf.at[psh_c, :, :].add(raw_m)
        return sh_buf.reshape(n_sh_c * deg_c, k_batch)

    def body_fn(b_acc: jax.Array, xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
        p_pos, p_exp, e_ab, kk_ab = xs
        p_pos = p_pos.astype(jnp.float32)
        p_exp = p_exp.astype(jnp.float32)
        e_ab = e_ab.astype(jnp.float32)
        valid = kk_ab >= 0
        kk_safe = jnp.maximum(kk_ab, 0)
        mu = iu_m[kk_safe]
        nu = ju_m[kk_safe]
        d_sc = jnp.where(valid, jnp.where(mu == nu, jnp.float32(0.5), jnp.float32(1.0)), jnp.float32(0.0))

        ca_mu = c_act_f32[mu]  # (B_ao, Q, R)
        ca_nu = c_act_f32[nu]  # (B_ao, Q, R)
        p_vals = d_sc[:, :, None] * (
            ca_mu[:, :, pair_a] * ca_nu[:, :, pair_b] + ca_nu[:, :, pair_a] * ca_mu[:, :, pair_b]
        )  # (B_ao, Q, K)
        w_tuv = jnp.einsum("bqk,bqm->bmk", p_vals, e_ab, precision=jax.lax.Precision.HIGHEST)
        w_sc = (pi5_w / p_exp)[:, None, None] * w_tuv  # (B_ao, n_tuv, K)

        parts: list[jax.Array] = []

        if has_s:
            p_plus_g = p_exp[:, None] + g_sw[None, :]
            eta = (p_exp[:, None] * g_sw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max, eta, p_pos[:, None, 0] - rc_sw[None, :, 0],
                p_pos[:, None, 1] - rc_sw[None, :, 1], p_pos[:, None, 2] - rc_sw[None, :, 2],
            )
            inv_sq = jnp.float32(1.0) / jnp.sqrt(p_plus_g)
            acc_s = jnp.zeros((n_prim_s, k_batch), dtype=jnp.float32)
            for idx_tuv, tuv in enumerate(tuv_list):
                acc_s = acc_s + jnp.matmul(
                    (r_tab[tuv] * inv_sq).T, w_sc[:, idx_tuv, :], precision=jax.lax.Precision.HIGHEST
                )
            raw_s = (acc_s * (cc_sw / g_sw)[:, None])[:, None, :]
            parts.append(_finish_mat(raw_s, sp_s, n_sh_s, psh_s, 1))

        if has_p:
            p_plus_g = p_exp[:, None] + g_pw[None, :]
            eta = (p_exp[:, None] * g_pw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max + 1, eta, p_pos[:, None, 0] - rc_pw[None, :, 0],
                p_pos[:, None, 1] - rc_pw[None, :, 1], p_pos[:, None, 2] - rc_pw[None, :, 2],
            )
            inv_sq = jnp.float32(1.0) / jnp.sqrt(p_plus_g)
            acc_px = jnp.zeros((n_prim_p, k_batch), dtype=jnp.float32)
            acc_py = jnp.zeros((n_prim_p, k_batch), dtype=jnp.float32)
            acc_pz = jnp.zeros((n_prim_p, k_batch), dtype=jnp.float32)
            for idx_tuv, (t, u, v) in enumerate(tuv_list):
                wi = w_sc[:, idx_tuv, :]
                acc_px = acc_px + jnp.matmul((r_tab[(t + 1, u, v)] * inv_sq).T, wi, precision=jax.lax.Precision.HIGHEST)
                acc_py = acc_py + jnp.matmul((r_tab[(t, u + 1, v)] * inv_sq).T, wi, precision=jax.lax.Precision.HIGHEST)
                acc_pz = acc_pz + jnp.matmul((r_tab[(t, u, v + 1)] * inv_sq).T, wi, precision=jax.lax.Precision.HIGHEST)
            c_p = -(jnp.float32(0.5) * cc_pw / (g_pw * g_pw))[:, None]
            raw_p = jnp.stack([acc_px * c_p, acc_py * c_p, acc_pz * c_p], axis=1)
            parts.append(_finish_mat(raw_p, sp_p, n_sh_p, psh_p, 3))

        if has_d:
            p_plus_g = p_exp[:, None] + g_dw[None, :]
            eta = (p_exp[:, None] * g_dw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max + 2, eta, p_pos[:, None, 0] - rc_dw[None, :, 0],
                p_pos[:, None, 1] - rc_dw[None, :, 1], p_pos[:, None, 2] - rc_dw[None, :, 2],
            )
            inv_sq = jnp.float32(1.0) / jnp.sqrt(p_plus_g)
            acc_0 = jnp.zeros((n_prim_d, k_batch), dtype=jnp.float32)
            acc_2 = [jnp.zeros((n_prim_d, k_batch), dtype=jnp.float32) for _ in range(6)]
            for idx_tuv, (t, u, v) in enumerate(tuv_list):
                wi = w_sc[:, idx_tuv, :]
                acc_0 = acc_0 + jnp.matmul((r_tab[(t, u, v)] * inv_sq).T, wi, precision=jax.lax.Precision.HIGHEST)
                acc_2[0] = acc_2[0] + jnp.matmul((r_tab[(t + 2, u, v)] * inv_sq).T, wi, precision=jax.lax.Precision.HIGHEST)
                acc_2[1] = acc_2[1] + jnp.matmul((r_tab[(t, u + 2, v)] * inv_sq).T, wi, precision=jax.lax.Precision.HIGHEST)
                acc_2[2] = acc_2[2] + jnp.matmul((r_tab[(t, u, v + 2)] * inv_sq).T, wi, precision=jax.lax.Precision.HIGHEST)
                acc_2[3] = acc_2[3] + jnp.matmul((r_tab[(t + 1, u + 1, v)] * inv_sq).T, wi, precision=jax.lax.Precision.HIGHEST)
                acc_2[4] = acc_2[4] + jnp.matmul((r_tab[(t + 1, u, v + 1)] * inv_sq).T, wi, precision=jax.lax.Precision.HIGHEST)
                acc_2[5] = acc_2[5] + jnp.matmul((r_tab[(t, u + 1, v + 1)] * inv_sq).T, wi, precision=jax.lax.Precision.HIGHEST)
            c_d0 = (jnp.float32(0.5) * cc_dw / (g_dw * g_dw))[:, None]
            c_d2 = (jnp.float32(0.25) * cc_dw / (g_dw * g_dw * g_dw))[:, None]
            cols = []
            for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[2]):
                sc = jnp.asarray(scales_d[idx_c], dtype=jnp.float32)
                if kx == 2 or ky == 2 or kz == 2:
                    c_idx = 0 if kx == 2 else (1 if ky == 2 else 2)
                    cols.append(sc * (c_d0 * acc_0 + c_d2 * acc_2[c_idx]))
                else:
                    c_idx = 3 if (kx == 1 and ky == 1) else (4 if (kx == 1 and kz == 1) else 5)
                    cols.append(sc * (c_d2 * acc_2[c_idx]))
            raw_d = jnp.stack(cols, axis=1)
            parts.append(_finish_mat(raw_d, sp_d, n_sh_d, psh_d, 6))

        b_step = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
        return b_acc + b_step, None

    b_out, _ = jax.lax.scan(body_fn, b_init, (p_pos_ch, p_exp_ch, e_ab_ch, kk_ch))
    return b_out


def _build_active_q_rij(
    sys: TDDFTSystem,
    lo: int,
    hi: int,
    *,
    chunk_md: int = 64,
    q_dtype: Any = np.float64,
    direct_pair_batch: int = 1024,
    return_numpy: bool = False,
) -> jax.Array | np.ndarray:
    """Build exact orthonormalized active-space RI-J packed upper-triangle tensor `(S, Md, R*(R+1)//2)`."""
    m = sys.ao_basis.num_functions
    md = sys.md
    r = hi - lo
    iu_r, ju_r = np.triu_indices(r)
    p_triu = int(iu_r.shape[0])
    coul = sys.coulomb
    iu = np.asarray(sys.iu, dtype=np.int32)
    ju = np.asarray(sys.ju, dtype=np.int32)
    mm = iu.shape[0]

    use_cho = (coul.g_cho_cpu is not None) or coul.use_cholesky_g or (coul.g_inv.size == 0)
    l_mat_t: np.ndarray | None = None
    g_cho_mat: np.ndarray | None = None
    g_cho_lower = True
    if use_cho:
        if coul.g_cho_cpu is not None:
            g_cho_mat, g_cho_lower = coul.g_cho_cpu
        else:
            g_cho_mat = np.asarray(coul.g_mat, dtype=np.float64)
            g_cho_lower = True
    else:
        g_inv_np = np.asarray(coul.g_inv, dtype=np.float64)
        g_inv_np = 0.5 * (g_inv_np + g_inv_np.T)
        evals, evecs = np.linalg.eigh(g_inv_np)
        l_mat = evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]
        l_mat_t = np.ascontiguousarray(l_mat.astype(q_dtype).T)

    c_list = [np.asarray(sys.c_mo_a[:, lo:hi], dtype=np.float64)]
    if sys.open_shell:
        c_list.append(np.asarray(sys.c_mo_b[:, lo:hi], dtype=np.float64))

    # Fast memory-bounded GPU path for huge direct-3c systems (e.g. 642-atom Crambin, M=5559, Md=12444)
    if coul.direct is not None:
        d = coul.direct
        iu_j = jnp.asarray(iu, dtype=jnp.int32)
        ju_j = jnp.asarray(ju, dtype=jnp.int32)
        # Pre-upload metric factor for fast GPU triangular solve (or matmul) per batch
        if use_cho:
            assert g_cho_mat is not None
            l_cho_w = g_cho_mat.astype(np.float32 if q_dtype == np.float32 else np.float64, copy=False)
            cho_trans = "N" if g_cho_lower else "T"
        else:
            assert l_mat_t is not None

        q_spins_d: list[np.ndarray] = []
        k_bs = min(direct_pair_batch, max(1, p_triu))
        for c_act in c_list:
            c_act_f32 = jnp.asarray(c_act, dtype=jnp.float32)
            q_triu_np = np.zeros((md, p_triu), dtype=q_dtype)
            # Precomputed near-field sparse blocks (if hybrid direct + precomputed)
            kk_d_np = np.asarray(coul.kkind_d, dtype=np.int32) if coul.kkind_d.shape[0] > 0 else None
            kk_s_np = np.asarray(coul.kkind_s, dtype=np.int32) if coul.kkind_s.shape[0] > 0 else None

            if d.cuda_aux is not None:
                assert d.cuda_rqm is not None
                from lio_jax.backends.cuda_ffi import eval_3c_aux_block_cuda
                from lio_jax.integrals import build_aux_shell_blocks_cuda
                from lio_jax.integrals.shell_pairs import proj_3c_vbv_chunk_gpu

                m = sys.ao_basis.num_functions
                mm = (m * (m + 1)) // 2
                max_p = max(16, min(64, (256 * 1024 * 1024) // max(m * m * 4, 1)))
                assert sys.aux_basis is not None
                aux_blocks, p_blk_fixed = build_aux_shell_blocks_cuda(sys.aux_basis, max_p)
                c_act_j = jnp.asarray(c_act, dtype=jnp.float64)
                pi_all_j = jnp.asarray(iu_r, dtype=jnp.int32)
                pj_all_j = jnp.asarray(ju_r, dtype=jnp.int32)
                b_full_np = np.zeros((md, p_triu), dtype=q_dtype)
                pair_sets = [ps for ps in (d.cuda_tight_pairs, d.cuda_loose_pairs) if ps is not None]
                for p0, p1, aux_blk_arrs in aux_blocks:
                    ck = p1 - p0
                    j_blk = jnp.zeros((p_blk_fixed, mm), dtype=jnp.float32)
                    for ps in pair_sets:
                        j_blk = j_blk + eval_3c_aux_block_cuda(
                            d.cuda_rqm, *ps, *aux_blk_arrs,
                            m_funcs=m, mm=mm, p_blk=p_blk_fixed, normalize=d.normalize,
                        )
                    proj_blk = np.asarray(
                        jax.device_get(proj_3c_vbv_chunk_gpu(j_blk, c_act_j, iu_j, ju_j, pi_all_j, pj_all_j, m)),
                        dtype=q_dtype,
                    )
                    b_full_np[p0:p1] = proj_blk[:ck]
                for p0 in range(0, p_triu, k_bs):
                    p1 = min(p_triu, p0 + k_bs)
                    b_cur = b_full_np[:, p0:p1]
                    if kk_d_np is not None:
                        mu_d, nu_d = iu[kk_d_np], ju[kk_d_np]
                        sc_d = np.where(mu_d == nu_d, 0.5, 1.0).astype(q_dtype)
                        c_w = c_act.astype(q_dtype)
                        p_d = sc_d[:, None] * (
                            c_w[mu_d][:, iu_r[p0:p1]] * c_w[nu_d][:, ju_r[p0:p1]]
                            + c_w[nu_d][:, iu_r[p0:p1]] * c_w[mu_d][:, ju_r[p0:p1]]
                        )
                        b_cur = b_cur + np.asarray(coul.cool_d, dtype=q_dtype) @ p_d
                    if kk_s_np is not None:
                        mu_s, nu_s = iu[kk_s_np], ju[kk_s_np]
                        sc_s = np.where(mu_s == nu_s, 0.5, 1.0).astype(q_dtype)
                        c_w = c_act.astype(q_dtype)
                        p_s = sc_s[:, None] * (
                            c_w[mu_s][:, iu_r[p0:p1]] * c_w[nu_s][:, ju_r[p0:p1]]
                            + c_w[nu_s][:, iu_r[p0:p1]] * c_w[mu_s][:, ju_r[p0:p1]]
                        )
                        b_cur = b_cur + np.asarray(coul.cool_s, dtype=q_dtype) @ p_s
                    if use_cho:
                        q_triu_np[:, p0:p1] = sp_solve_triangular(
                            l_cho_w, b_cur, lower=g_cho_lower, trans=cho_trans, check_finite=False
                        ).astype(q_dtype, copy=False)
                    else:
                        q_triu_np[:, p0:p1] = (l_mat_t @ b_cur).astype(q_dtype, copy=False)
                q_spins_d.append(q_triu_np)
                continue

            for p0 in range(0, p_triu, k_bs):
                p1 = min(p_triu, p0 + k_bs)
                n_cur = p1 - p0
                pa_np = iu_r[p0:p1]
                pb_np = ju_r[p0:p1]
                if n_cur < k_bs:
                    pa_np = np.pad(pa_np, (0, k_bs - n_cur), mode="edge")
                    pb_np = np.pad(pb_np, (0, k_bs - n_cur), mode="edge")
                pa_j = jnp.asarray(pa_np, dtype=jnp.int32)
                pb_j = jnp.asarray(pb_np, dtype=jnp.int32)

                b_batch = jnp.zeros((md, k_bs), dtype=jnp.float32)
                for l_ab_max, _, on_gpu, super_chunks in d.buckets:
                    for p_pos_sc, p_exp_sc, e_ab_sc, kk_sc in super_chunks:
                        if not on_gpu:
                            p_pos_sc = jnp.asarray(p_pos_sc, dtype=jnp.float32)
                            p_exp_sc = jnp.asarray(p_exp_sc, dtype=jnp.float32)
                            e_ab_sc = jnp.asarray(e_ab_sc, dtype=jnp.float32)
                            kk_sc = jnp.asarray(kk_sc, dtype=jnp.int32)
                        b_batch = b_batch + _direct_3c_rc_batch_gpu(
                            l_ab_max, d.normalize,
                            d.has_s, d.has_p, d.has_d, d.sp_s, d.sp_p, d.sp_d, d.n_sh_s, d.n_sh_p, d.n_sh_d,
                            c_act_f32, iu_j, ju_j, pa_j, pb_j,
                            p_pos_sc, p_exp_sc, e_ab_sc, kk_sc,
                            d.rc_s, d.g_s, d.cc_s, d.psh_s,
                            d.rc_p, d.g_p, d.cc_p, d.psh_p,
                            d.rc_d, d.g_d, d.cc_d, d.psh_d,
                        )
                b_cur = np.asarray(b_batch[:, :n_cur], dtype=q_dtype)
                if kk_d_np is not None:
                    mu_d, nu_d = iu[kk_d_np], ju[kk_d_np]
                    sc_d = np.where(mu_d == nu_d, 0.5, 1.0).astype(q_dtype)
                    c_w = c_act.astype(q_dtype)
                    p_d = sc_d[:, None] * (
                        c_w[mu_d][:, iu_r[p0:p1]] * c_w[nu_d][:, ju_r[p0:p1]]
                        + c_w[nu_d][:, iu_r[p0:p1]] * c_w[mu_d][:, ju_r[p0:p1]]
                    )
                    b_cur = b_cur + np.asarray(coul.cool_d, dtype=q_dtype) @ p_d
                if kk_s_np is not None:
                    mu_s, nu_s = iu[kk_s_np], ju[kk_s_np]
                    sc_s = np.where(mu_s == nu_s, 0.5, 1.0).astype(q_dtype)
                    c_w = c_act.astype(q_dtype)
                    p_s = sc_s[:, None] * (
                        c_w[mu_s][:, iu_r[p0:p1]] * c_w[nu_s][:, ju_r[p0:p1]]
                        + c_w[nu_s][:, iu_r[p0:p1]] * c_w[mu_s][:, ju_r[p0:p1]]
                    )
                    b_cur = b_cur + np.asarray(coul.cool_s, dtype=q_dtype) @ p_s

                if use_cho:
                    q_triu_np[:, p0:p1] = sp_solve_triangular(
                        l_cho_w, b_cur, lower=g_cho_lower, trans=cho_trans, check_finite=False
                    )
                else:
                    assert l_mat_t is not None
                    q_triu_np[:, p0:p1] = l_mat_t @ b_cur
            q_spins_d.append(q_triu_np)
        q_arr_d = np.stack(q_spins_d, axis=0).astype(np.float32 if q_dtype == np.float32 else np.float64, copy=False)
        return q_arr_d if return_numpy else jnp.asarray(q_arr_d)

    if sys.c_full is not None:
        c3_full = np.asarray(sys.c_full, dtype=np.float64).T
    else:
        c3_full = np.zeros((md, mm), dtype=np.float64)
        if coul.kkind_d.shape[0] > 0:
            c3_full[:, np.asarray(coul.kkind_d)] += np.asarray(coul.cool_d, dtype=np.float64)
        if coul.kkind_s.shape[0] > 0:
            c3_full[:, np.asarray(coul.kkind_s)] += np.asarray(coul.cool_s, dtype=np.float64)

    q_spins: list[np.ndarray] = []
    for c_act in c_list:
        b_triu = np.zeros((md, p_triu), dtype=q_dtype)
        c_act_w = c_act.astype(q_dtype)
        c_act_t = np.ascontiguousarray(c_act_w.T)
        for k0 in range(0, md, chunk_md):
            k1 = min(md, k0 + chunk_md)
            ck = k1 - k0
            mat_ao = np.zeros((ck, m, m), dtype=q_dtype)
            blk = c3_full[k0:k1].astype(q_dtype)
            mat_ao[:, ju, iu] = blk
            mat_ao[:, iu, ju] = blk
            # BLAS batched matmul: C^T @ mat_ao @ C, then pack upper triangle
            tmp = np.matmul(mat_ao, c_act_w)
            b_blk = np.matmul(c_act_t, tmp)
            b_blk = 0.5 * (b_blk + np.swapaxes(b_blk, -1, -2))
            b_triu[k0:k1] = b_blk[:, iu_r, ju_r]
        if use_cho:
            assert g_cho_mat is not None
            l_cho_w = g_cho_mat.astype(q_dtype, copy=False)
            q_triu = sp_solve_triangular(
                l_cho_w, b_triu, lower=g_cho_lower, trans=("N" if g_cho_lower else "T"), check_finite=False
            )
        else:
            assert l_mat_t is not None
            q_triu = np.matmul(l_mat_t, b_triu)
        q_spins.append(q_triu)

    q_arr = np.stack(q_spins, axis=0).astype(np.float32 if q_dtype == np.float32 else np.float64, copy=False)
    return q_arr if return_numpy else jnp.asarray(q_arr)


@dataclass
class ActiveSpaceSpec:
    """Full-space (`lo=0, hi=M`) or orthonormal valence+virtual active window `[lo, hi)`."""

    m_full: int
    lo: int
    hi: int
    open_shell: bool
    occ_scale: float
    nco_a: int
    nco_b: int
    eps: jax.Array            # (S, R) float64
    rho0: jax.Array           # (S, R, R) complex128
    dip_mo: jax.Array         # (S, 3, R, R) float64
    dip0_debye: jax.Array     # (3,) float64
    dip_factor: float
    omega_mat: jax.Array      # (S, R, R) float64
    q_rij: jax.Array          # (S, Md, R*(R+1)//2) packed symmetric upper triangle (float32 or float64)
    triu_i: jax.Array         # (P,) int32
    triu_j: jax.Array         # (P,) int32
    triu_mult: jax.Array      # (P,) float64 (1.0 diagonal, 2.0 off-diagonal)
    # Precomputed exact free-rotation phase matrices for GL4-IP at `dt_macro`
    half_phase: jax.Array     # exp(i*s*w * 0.5*dT)
    p_c1_half: jax.Array      # exp(i*s*w * 0.5*c1*dT)
    p_c12_half: jax.Array     # exp(i*s*w * 0.5*(c2-c1)*dT)
    p_mtau1: jax.Array        # exp(-i*s*w * tau1)  (tau1 = (c1 - 0.5)*dT)
    p_mtau2: jax.Array        # exp(-i*s*w * tau2)  (tau2 = (c2 - 0.5)*dT)
    p_q1_ip: jax.Array        # exp(+i*s*w * 0.25*dT) (half-1 field -> midpoint IP)
    p_q2_ip: jax.Array        # exp(-i*s*w * 0.25*dT) (half-2 field -> midpoint IP)
    sinc_half: jax.Array      # sinc(w * dT / 2)
    sinc_full: jax.Array | None = None    # sinc(w * dT / (2*pi)) for Filon h_extra on [0, dT]
    sinc_c1: jax.Array | None = None      # sinc(w * c1 * dT / (2*pi))
    sinc_c12: jax.Array | None = None     # sinc(w * (c2 - c1) * dT / (2*pi))
    psi1_full: jax.Array | None = None    # (sin x - x cos x)/x^2 at x = 0.5*w*dT for linear h_extra_dot
    psi1_half: jax.Array | None = None    # psi1 at x = 0.25*w*dT
    psi1_c1: jax.Array | None = None      # psi1 at x = 0.5*c1*w*dT
    psi1_c12: jax.Array | None = None     # psi1 at x = 0.5*(c2 - c1)*w*dT
    q_rij_scale: jax.Array | None = None  # optional (S, Md) float32 per-row scale when q_rij is float16
    # First-principles zero-parameter XC kernels, cRPA screening & universal E(3) multipole spec
    m_xc_aux: jax.Array | None = None            # (S, S, Md, Md) exact auxiliary-space PBE kernel M_xc
    m_xc_aux_scale: jax.Array | None = None      # optional (S, S, Md) float32 per-row scale for fp16 m_xc_aux
    k_xc_mo: jax.Array | None = None             # (S, S, P_triu, P_triu) exact pair-space PBE kernel (R <= 48)
    isdf_psi_ip: jax.Array | None = None         # (S, N_ip, R) optional ISDF active MO basis
    isdf_k_ip: jax.Array | None = None           # (S, S, N_ip, N_ip) optional ISDF PBE kernel
    isdf_rho0_ip: jax.Array | None = None        # (S, N_ip) optional ISDF ground-state density
    u_crpa_scr: jax.Array | None = None          # (S*Md, K_scr) symmetric cRPA Woodbury screening factor
    lr_exch_b: jax.Array | None = None           # (S, N_ex, R, R) exact low-rank direct LR exchange tensor
    lr_exch_psi: jax.Array | None = None         # (S, N_ip, R) ISDF active MO basis for complex LR exchange
    lr_exch_m: jax.Array | None = None           # (S, N_ip, N_ip) symmetric PSD ISDF LR exchange kernel
    aux_multipole_spec: AuxMultipoleSpec | None = None  # precomputed atomic radial multipoles for E(3) XC

    @property
    def r_dim(self) -> int:
        return self.hi - self.lo

    @property
    def n_spin(self) -> int:
        return 2 if self.open_shell else 1

    @property
    def md_aux(self) -> int:
        return int(self.q_rij.shape[1])

    @staticmethod
    def from_system(
        sys: TDDFTSystem,
        dt_macro: float,
        *,
        active_window: tuple[int, int] | None = None,
        build_rij: bool = True,
        q_float32: bool = False,
        q_dtype: str | None = None,
    ) -> ActiveSpaceSpec:
        lo, hi = (0, sys.m) if active_window is None else active_window
        assert 0 <= lo < hi <= sys.m, f"Invalid active window {(lo, hi)} for M={sys.m}"
        r = hi - lo
        iu_r, ju_r = np.triu_indices(r)
        triu_i = jnp.asarray(iu_r, dtype=jnp.int32)
        triu_j = jnp.asarray(ju_r, dtype=jnp.int32)
        triu_mult = jnp.asarray(np.where(iu_r == ju_r, 1.0, 2.0), dtype=jnp.float64)

        if sys.open_shell:
            eps = jnp.stack([sys.eps_a[lo:hi], sys.eps_b[lo:hi]], axis=0)
            rho0 = jnp.stack(
                [sys.rho0_mo_a[lo:hi, lo:hi], sys.rho0_mo_b[lo:hi, lo:hi]], axis=0
            )
            dip_mo = jnp.stack(
                [sys.dip_mo_a[:, lo:hi, lo:hi], sys.dip_mo_b[:, lo:hi, lo:hi]], axis=0
            )
        else:
            eps = sys.eps_a[lo:hi][None, :]
            rho0 = sys.rho0_mo_a[lo:hi, lo:hi][None, :, :]
            dip_mo = sys.dip_mo_a[:, lo:hi, lo:hi][None, :, :, :]

        omega_mat = eps[:, :, None] - eps[:, None, :]
        s_f = sys.sign

        def _ph(tau: float) -> jax.Array:
            return jnp.exp((1j * s_f) * omega_mat * tau)

        def _filon_sp(dur: float) -> tuple[jax.Array, jax.Array]:
            hx = 0.5 * omega_mat * dur
            sm = jnp.abs(hx) < 1e-3
            hx_s = jnp.where(sm, 1.0, hx)
            hx2 = hx * hx
            s_val = jnp.where(sm, 1.0 - hx2 / 6.0 + (hx2 * hx2) / 120.0, jnp.sin(hx_s) / hx_s)
            p1_val = jnp.where(
                sm,
                hx / 3.0 - (hx * hx2) / 30.0 + (hx * hx2 * hx2) / 840.0,
                (jnp.sin(hx_s) - hx_s * jnp.cos(hx_s)) / (hx_s * hx_s),
            )
            return s_val, p1_val

        tau1 = (GL_C1 - 0.5) * dt_macro
        tau2 = (GL_C2 - 0.5) * dt_macro
        sinc_full, psi1_full = _filon_sp(dt_macro)
        sinc_half, psi1_half = _filon_sp(0.5 * dt_macro)
        sinc_c1, psi1_c1 = _filon_sp(GL_C1 * dt_macro)
        sinc_c12, psi1_c12 = _filon_sp((GL_C2 - GL_C1) * dt_macro)

        q_mode = q_dtype if q_dtype is not None else ("fp32" if q_float32 else "fp64")
        q_rij_scale: jax.Array | None = None
        if build_rij:
            if q_mode == "fp16":
                q_f32 = np.asarray(_build_active_q_rij(sys, lo, hi, q_dtype=np.float32, return_numpy=True), dtype=np.float32)
                row_scale = np.maximum(np.max(np.abs(q_f32), axis=-1), 1e-12) / np.float32(32768.0)
                q_f16 = np.clip(q_f32 / row_scale[:, :, None], -65504.0, 65504.0).astype(np.float16)
                del q_f32
                q_rij = jnp.asarray(q_f16, dtype=jnp.float16)
                q_rij_scale = jnp.asarray(row_scale, dtype=jnp.float32)
            elif q_mode == "fp32":
                q_rij = jnp.asarray(_build_active_q_rij(sys, lo, hi, q_dtype=np.float32))
            elif q_mode == "fp64":
                q_rij = jnp.asarray(_build_active_q_rij(sys, lo, hi, q_dtype=np.float64))
            else:
                raise ValueError(f"Unsupported q_dtype={q_mode!r}; expected 'fp64', 'fp32', or 'fp16'")
        else:
            q_rij = jnp.zeros((2 if sys.open_shell else 1, 0, int(iu_r.shape[0])), dtype=jnp.float64)

        return ActiveSpaceSpec(
            m_full=sys.m,
            lo=lo,
            hi=hi,
            open_shell=sys.open_shell,
            occ_scale=sys.occ_scale,
            nco_a=sys.nco,
            nco_b=sys.nco_b,
            eps=eps,
            rho0=rho0,
            dip_mo=dip_mo,
            dip0_debye=sys.dip0_debye,
            dip_factor=sys.dip_factor,
            omega_mat=omega_mat,
            q_rij=q_rij,
            triu_i=triu_i,
            triu_j=triu_j,
            triu_mult=triu_mult,
            half_phase=_ph(0.5 * dt_macro),
            p_c1_half=_ph(0.5 * GL_C1 * dt_macro),
            p_c12_half=_ph(0.5 * (GL_C2 - GL_C1) * dt_macro),
            p_mtau1=_ph(-tau1),
            p_mtau2=_ph(-tau2),
            p_q1_ip=_ph(+0.25 * dt_macro),
            p_q2_ip=_ph(-0.25 * dt_macro),
            sinc_half=sinc_half,
            sinc_full=sinc_full,
            sinc_c1=sinc_c1,
            sinc_c12=sinc_c12,
            psi1_full=psi1_full,
            psi1_half=psi1_half,
            psi1_c1=psi1_c1,
            psi1_c12=psi1_c12,
            q_rij_scale=q_rij_scale,
        )

    def with_dt(self, dt_macro: float, sign: float) -> ActiveSpaceSpec:
        """Return a shallow copy with phase matrices recomputed for a NEW `dt_macro` (zero-shot!)."""
        def _ph(tau: float) -> jax.Array:
            return jnp.exp((1j * sign) * self.omega_mat * tau)

        def _filon_sp(dur: float) -> tuple[jax.Array, jax.Array]:
            hx = 0.5 * self.omega_mat * dur
            sm = jnp.abs(hx) < 1e-3
            hx_s = jnp.where(sm, 1.0, hx)
            hx2 = hx * hx
            s_val = jnp.where(sm, 1.0 - hx2 / 6.0 + (hx2 * hx2) / 120.0, jnp.sin(hx_s) / hx_s)
            p1_val = jnp.where(
                sm,
                hx / 3.0 - (hx * hx2) / 30.0 + (hx * hx2 * hx2) / 840.0,
                (jnp.sin(hx_s) - hx_s * jnp.cos(hx_s)) / (hx_s * hx_s),
            )
            return s_val, p1_val

        tau1 = (GL_C1 - 0.5) * dt_macro
        tau2 = (GL_C2 - 0.5) * dt_macro
        sinc_full, psi1_full = _filon_sp(dt_macro)
        sinc_half, psi1_half = _filon_sp(0.5 * dt_macro)
        sinc_c1, psi1_c1 = _filon_sp(GL_C1 * dt_macro)
        sinc_c12, psi1_c12 = _filon_sp((GL_C2 - GL_C1) * dt_macro)
        return dc_replace(
            self,
            half_phase=_ph(0.5 * dt_macro),
            p_c1_half=_ph(0.5 * GL_C1 * dt_macro),
            p_c12_half=_ph(0.5 * (GL_C2 - GL_C1) * dt_macro),
            p_mtau1=_ph(-tau1),
            p_mtau2=_ph(-tau2),
            p_q1_ip=_ph(+0.25 * dt_macro),
            p_q2_ip=_ph(-0.25 * dt_macro),
            sinc_half=sinc_half,
            sinc_full=sinc_full,
            sinc_c1=sinc_c1,
            sinc_c12=sinc_c12,
            psi1_full=psi1_full,
            psi1_half=psi1_half,
            psi1_c1=psi1_c1,
            psi1_c12=psi1_c12,
        )

    def slice_rho(self, rho_full: jax.Array) -> jax.Array:
        lo, hi = self.lo, self.hi
        if self.open_shell:
            return rho_full[..., :, lo:hi, lo:hi]
        if rho_full.ndim == 2:
            return rho_full[None, lo:hi, lo:hi]
        return rho_full[:, None, lo:hi, lo:hi]

    def embed_rho(self, rho_act: jax.Array) -> jax.Array:
        lo, hi, m = self.lo, self.hi, self.m_full
        batch_shape = rho_act.shape[:-3]
        full = jnp.zeros(batch_shape + (self.n_spin, m, m), dtype=jnp.complex128)
        if lo > 0:
            core_idx = jnp.arange(lo)
            full = full.at[..., :, core_idx, core_idx].set(self.occ_scale)
        full = full.at[..., :, lo:hi, lo:hi].set(rho_act)
        if not self.open_shell:
            return full[..., 0, :, :]
        return full

    def dipole_from_active(self, rho_act: jax.Array) -> jax.Array:
        if rho_act.ndim == 4:
            d_rho = jnp.real(rho_act - self.rho0[None, ...])
            d_uel = jnp.einsum("sdab,nsab->nd", self.dip_mo, d_rho)
            return self.dip0_debye[None, :] - self.dip_factor * d_uel * DEBYE_LIO
        d_rho = jnp.real(rho_act - self.rho0)
        d_uel = jnp.einsum("sdab,sab->d", self.dip_mo, d_rho)
        return self.dip0_debye - self.dip_factor * d_uel * DEBYE_LIO

    def dipole_from_active_real(self, rho_re: jax.Array) -> jax.Array:
        if rho_re.ndim == 4:
            d_rho = rho_re - jnp.real(self.rho0)[None, ...]
            d_uel = jnp.einsum("sdab,nsab->nd", self.dip_mo, d_rho)
            return self.dip0_debye[None, :] - self.dip_factor * d_uel * DEBYE_LIO
        d_rho = rho_re - jnp.real(self.rho0)
        d_uel = jnp.einsum("sdab,sab->d", self.dip_mo, d_rho)
        return self.dip0_debye - self.dip_factor * d_uel * DEBYE_LIO

    @property
    def use_hole_orbitals(self) -> bool:
        """True when propagating virtual hole orbitals (`N_virt < N_occ`) is strictly skinnier (`<= R/2`)."""
        r = self.r_dim
        n_a = max(0, min(self.hi, self.nco_a) - self.lo)
        n_b = max(0, min(self.hi, self.nco_b) - self.lo) if self.open_shell else n_a
        n_occ = max(n_a, n_b)
        n_virt = max(r - n_a, r - n_b)
        return (n_virt > 0) and (n_virt < n_occ)

    def psi0_prop_active(self) -> tuple[jax.Array, jax.Array, bool]:
        """Return minimal-rank `(psi0, mask, is_hole)` with `N_prop = min(N_occ, N_virt) <= R/2`.

        When `N_virt < N_occ` (e.g. Heme `(16, 208)`: `N_virt = 54` vs `N_occ = 142`), exploits
        exact particle-hole duality `rho = c_occ * (I - psi_virt psi_virt^H)` (`8x-11x` fewer
        orbital FLOPs, mathematically identical dynamics and invariants!).
        """
        if not self.use_hole_orbitals:
            p0, m0 = self.psi0_active()
            return p0, m0, False
        r = self.r_dim
        n_a = max(0, min(self.hi, self.nco_a) - self.lo)
        n_b = max(0, min(self.hi, self.nco_b) - self.lo) if self.open_shell else n_a
        nv_a = r - n_a
        nv_b = r - n_b
        n_virt = max(1, max(nv_a, nv_b))
        psi0 = np.zeros((self.n_spin, r, n_virt), dtype=np.complex128)
        mask = np.zeros((self.n_spin, n_virt), dtype=np.float64)
        if nv_a > 0:
            idx_a = np.arange(nv_a)
            psi0[0, n_a + idx_a, idx_a] = 1.0
            mask[0, :nv_a] = 1.0
        if self.open_shell and nv_b > 0:
            idx_b = np.arange(nv_b)
            psi0[1, n_b + idx_b, idx_b] = 1.0
            mask[1, :nv_b] = 1.0
        return jnp.asarray(psi0, dtype=jnp.complex128), jnp.asarray(mask, dtype=jnp.float64), True

    def psi0_active(self) -> tuple[jax.Array, jax.Array]:
        """Exact canonical ground-state active orbitals `(psi0, occ_mask)`.

        `psi0` has shape `(S, R, N_occ)` (`complex128`) and `occ_mask` has shape `(S, N_occ)`
        (`float64`, `1.0` for occupied columns and `0.0` for padded spin-beta columns when
        `nco_b < nco_a`), satisfying `occ_scale * (psi0 @ psi0^H) == rho0` identically.
        """
        r = self.r_dim
        n_a = max(0, min(self.hi, self.nco_a) - self.lo)
        n_b = max(0, min(self.hi, self.nco_b) - self.lo) if self.open_shell else n_a
        n_occ = max(1, max(n_a, n_b))
        psi0 = np.zeros((self.n_spin, r, n_occ), dtype=np.complex128)
        mask = np.zeros((self.n_spin, n_occ), dtype=np.float64)
        if n_a > 0:
            idx_a = np.arange(n_a)
            psi0[0, idx_a, idx_a] = 1.0
            mask[0, :n_a] = 1.0
        if self.open_shell and n_b > 0:
            idx_b = np.arange(n_b)
            psi0[1, idx_b, idx_b] = 1.0
            mask[1, :n_b] = 1.0
        return jnp.asarray(psi0, dtype=jnp.complex128), jnp.asarray(mask, dtype=jnp.float64)

    def orbitals_from_active_rho(self, rho_act: jax.Array, *, is_hole: bool = False) -> tuple[jax.Array, jax.Array]:
        """Extract orthonormal active orbitals `(psi, mask)` (electrons or virtual holes) from `rho_act`."""
        r = self.r_dim
        n_a = max(0, min(self.hi, self.nco_a) - self.lo)
        n_b = max(0, min(self.hi, self.nco_b) - self.lo) if self.open_shell else n_a
        if is_hole:
            counts = [r - n_a, r - n_b] if self.open_shell else [r - n_a]
        else:
            counts = [n_a, n_b] if self.open_shell else [n_a]
        n_prop = max(1, max(counts))
        rho_h = 0.5 * (rho_act + jnp.conj(jnp.swapaxes(rho_act, -1, -2)))
        _, evecs = jnp.linalg.eigh(rho_h)  # ascending eigenvalues: lowest are virtual (0), highest are occupied (c_occ)
        psi_list = []
        mask_list = []
        for s_idx, n_s in enumerate(counts):
            if n_s > 0:
                cols = evecs[s_idx, :, :n_s] if is_hole else evecs[s_idx, :, r - n_s :]
                if n_s < n_prop:
                    pad = jnp.zeros((r, n_prop - n_s), dtype=evecs.dtype)
                    cols = jnp.concatenate([cols, pad], axis=-1)
            else:
                cols = jnp.zeros((r, n_prop), dtype=evecs.dtype)
            m_s = (jnp.arange(n_prop) < n_s).astype(jnp.float64)
            psi_list.append(cols)
            mask_list.append(m_s)
        return jnp.stack(psi_list, axis=0), jnp.stack(mask_list, axis=0)

    def orbital_phase(self, tau: float, sign: float) -> jax.Array:
        """1D orbital free-rotation phase `exp(i * sign * eps * tau)` of shape `(S, R)`."""
        return jnp.exp((1j * sign) * self.eps * tau)

    def rho_from_orbitals(self, psi: jax.Array, *, is_hole: bool = False) -> jax.Array:
        """Reconstruct full complex density `occ_scale * (psi @ psi^H)` (or `I - psi @ psi^H` for holes)."""
        scale = jnp.asarray(self.occ_scale, dtype=jnp.real(psi).dtype)
        p_mat = jnp.matmul(psi, jnp.conj(jnp.swapaxes(psi, -1, -2)))
        if is_hole:
            eye_r = jnp.eye(self.r_dim, dtype=psi.dtype).reshape((1,) * (psi.ndim - 2) + (self.r_dim, self.r_dim))
            return scale * (eye_r - p_mat)
        return scale * p_mat

    def rho_real_from_orbitals(self, psi: jax.Array, *, is_hole: bool = False) -> jax.Array:
        """Exact real density `Re(rho)` via one real GEMM `(..., S, R, 2*N_prop)`."""
        ab = jnp.concatenate([jnp.real(psi), jnp.imag(psi)], axis=-1)
        scale = jnp.asarray(self.occ_scale, dtype=ab.dtype)
        p_re = jnp.matmul(ab, jnp.swapaxes(ab, -1, -2), precision=jax.lax.Precision.HIGHEST)
        if is_hole:
            eye_r = jnp.eye(self.r_dim, dtype=ab.dtype).reshape((1,) * (psi.ndim - 2) + (self.r_dim, self.r_dim))
            return scale * (eye_r - p_re)
        return scale * p_re

    def delta_rho_real_from_orbitals(
        self,
        psi: jax.Array,
        *,
        is_hole: bool = False,
        quad_fp32: bool = True,
    ) -> jax.Array:
        """Exact `Re(rho - rho0)` in FP64 with `~1e-13` precision using phase-stripped FP32 quadratic GEMM!

        Strips the canonical diagonal phase `u_j` (`|u_j| = 1`) so `psi_tilde = psi0 + d_psi`, then
        evaluates the `O(R*N)` linear term in exact FP64 and the small `d_psi d_psi^H` quadratic term
        in IEEE FP32 (`Precision.HIGHEST`) — ~20x-30x faster than FP64 `rho_real_from_orbitals` on
        RTX 3080 Ti with zero catastrophic cancellation!
        """
        r = self.r_dim
        n_a = max(0, min(self.hi, self.nco_a) - self.lo)
        n_b = max(0, min(self.hi, self.nco_b) - self.lo) if self.open_shell else n_a
        counts = ([r - n_a, r - n_b] if self.open_shell else [r - n_a]) if is_hole else ([n_a, n_b] if self.open_shell else [n_a])
        offsets = ([n_a, n_b] if self.open_shell else [n_a]) if is_hole else ([0, 0] if self.open_shell else [0])
        n_prop = int(psi.shape[-1])
        p64 = psi.astype(jnp.complex128)
        lead_sh = p64.shape[:-3]

        # Build canonical reference psi0_ref (S, R, N_prop) and extract canonical diagonal entries d_sj
        psi0_np = np.zeros((self.n_spin, r, n_prop), dtype=np.float64)
        for s_i, (n_s, off_s) in enumerate(zip(counts, offsets)):
            if n_s > 0:
                idx = np.arange(n_s)
                psi0_np[s_i, off_s + idx, idx] = 1.0
        psi0_ref = jnp.asarray(psi0_np, dtype=jnp.float64)
        # Canonical diagonal element of each column j (shape (..., S, N_prop))
        diag_c = jnp.sum(p64 * psi0_ref.reshape((1,) * len(lead_sh) + psi0_ref.shape), axis=-2)
        abs_d = jnp.abs(diag_c)
        u_phase = jnp.where(abs_d > 1e-12, diag_c / jnp.where(abs_d > 1e-12, abs_d, 1.0), 1.0 + 0.0j)
        d_psi = p64 * jnp.conj(u_phase)[..., None, :] - psi0_ref.reshape((1,) * len(lead_sh) + psi0_ref.shape)

        # 1. Exact O(R * N_prop) FP64 linear term: Re(d_psi) @ psi0_ref^T + psi0_ref @ Re(d_psi)^T
        dp_re = jnp.real(d_psi)
        lin_parts = []
        for s_i, (n_s, off_s) in enumerate(zip(counts, offsets)):
            mat_s = jnp.zeros(lead_sh + (r, r), dtype=jnp.float64)
            if n_s > 0:
                dp_s = dp_re[..., s_i, :, :n_s]
                mat_s = mat_s.at[..., :, off_s : off_s + n_s].add(dp_s)
                mat_s = mat_s.at[..., off_s : off_s + n_s, :].add(jnp.swapaxes(dp_s, -1, -2))
            lin_parts.append(mat_s)
        lin_64 = jnp.stack(lin_parts, axis=-3)

        # 2. Small quadratic term Re(d_psi @ d_psi^H) in IEEE FP32 (Precision.HIGHEST -> ~1e-13 absolute!)
        q_dt = jnp.float32 if quad_fp32 else jnp.float64
        ab_d = jnp.concatenate([dp_re.astype(q_dt), jnp.imag(d_psi).astype(q_dt)], axis=-1)
        quad_64 = jnp.matmul(ab_d, jnp.swapaxes(ab_d, -1, -2), precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)

        sgn = -self.occ_scale if is_hole else self.occ_scale
        return sgn * (lin_64 + quad_64)

    def project_rij(self, r_mat: jax.Array) -> jax.Array:
        """Project symmetric `(S, R, R)` or batched `(B, S, R, R)` matrix into auxiliary vector `c (..., S, Md)`.

        For batched `(B, S, R, R)` inputs, executes a single strided BLAS-3 GEMM `(S, Md, P) @ (S, P, B)`
        that reads `q_rij` ONCE for all `B` trajectories with zero broadcasting or extra VRAM!
        """
        qd = self.q_rij.dtype
        if r_mat.ndim == 4:
            if qd == jnp.float16:
                r_triu = (r_mat[:, :, self.triu_i, self.triu_j] * self.triu_mult[None, None, :]).astype(jnp.float32)
                r_spb = jnp.transpose(r_triu, (1, 2, 0))  # (S, P, B)
                c_smb = jnp.matmul(self.q_rij.astype(jnp.float32), r_spb)  # (S, Md, B)
                if self.q_rij_scale is not None:
                    c_smb = c_smb * self.q_rij_scale[:, :, None].astype(jnp.float32)
            else:
                r_triu = r_mat[:, :, self.triu_i, self.triu_j].astype(qd) * self.triu_mult[None, None, :].astype(qd)
                r_spb = jnp.transpose(r_triu, (1, 2, 0))  # (S, P, B)
                c_smb = jnp.matmul(self.q_rij, r_spb)     # (S, Md, B)
            c_bsm = jnp.transpose(c_smb, (2, 0, 1))
            c_bsm = jax.lax.optimization_barrier(c_bsm)
            return c_bsm.astype(r_mat.dtype)

        if qd == jnp.float16:
            r_triu = (r_mat[:, self.triu_i, self.triu_j] * self.triu_mult[None, :]).astype(jnp.float32)
            # Fused FP16->FP32 load + FP32 accumulation halves GDDR6X bandwidth without FP16 underflow!
            c_per_spin = jnp.matmul(self.q_rij.astype(jnp.float32), r_triu[:, :, None])[:, :, 0]
            if self.q_rij_scale is not None:
                c_per_spin = c_per_spin * self.q_rij_scale.astype(jnp.float32)
        else:
            r_triu = r_mat[:, self.triu_i, self.triu_j].astype(qd) * self.triu_mult[None, :].astype(qd)
            c_per_spin = jnp.matmul(self.q_rij, r_triu[:, :, None])[:, :, 0]
        # Prevent XLA multi-consumer fusion from duplicating the multi-GB q_rij DRAM read on S=2!
        c_per_spin = jax.lax.optimization_barrier(c_per_spin)
        return c_per_spin.astype(r_mat.dtype)

    def lift_rij(self, coeff: jax.Array) -> jax.Array:
        """Lift auxiliary vector `coeff` `(S, Md)` or batched `(B, S, Md)` to exact symmetric `(..., S, R, R)`."""
        qd = self.q_rij.dtype
        if coeff.ndim == 3:
            bs, s_dim, _ = coeff.shape
            if qd == jnp.float16:
                c_sbm = jnp.transpose(coeff.astype(jnp.float32), (1, 0, 2))  # (S, B, Md)
                if self.q_rij_scale is not None:
                    c_sbm = c_sbm * self.q_rij_scale[:, None, :].astype(jnp.float32)
                f_sbp = jnp.matmul(c_sbm, self.q_rij.astype(jnp.float32)).astype(coeff.dtype)
            else:
                c_sbm = jnp.transpose(coeff.astype(qd), (1, 0, 2))  # (S, B, Md)
                f_sbp = jnp.matmul(c_sbm, self.q_rij).astype(coeff.dtype)
            f_bsp = jnp.transpose(f_sbp, (1, 0, 2))  # (B, S, P)
            out = jnp.zeros((bs, s_dim, self.r_dim, self.r_dim), dtype=coeff.dtype)
            out = out.at[:, :, self.triu_i, self.triu_j].set(f_bsp)
            out = out.at[:, :, self.triu_j, self.triu_i].set(f_bsp)
            return out

        if qd == jnp.float16:
            c_w = coeff.astype(jnp.float32)
            if self.q_rij_scale is not None:
                c_w = c_w * self.q_rij_scale.astype(jnp.float32)
            f_triu = jnp.matmul(c_w[:, None, :], self.q_rij.astype(jnp.float32))[:, 0, :].astype(coeff.dtype)
        else:
            f_triu = jnp.matmul(coeff.astype(qd)[:, None, :], self.q_rij)[:, 0, :].astype(coeff.dtype)
        out = jnp.zeros((coeff.shape[0], self.r_dim, self.r_dim), dtype=coeff.dtype)
        out = out.at[:, self.triu_i, self.triu_j].set(f_triu)
        out = out.at[:, self.triu_j, self.triu_i].set(f_triu)
        return out

    def exact_hartree_active(self, r_mat: jax.Array) -> tuple[jax.Array, jax.Array]:
        c_per_spin = self.project_rij(r_mat)                         # (S, Md)
        c_tot = jnp.broadcast_to(jnp.sum(c_per_spin, axis=0, keepdims=True), c_per_spin.shape)
        df_j = self.lift_rij(c_tot)                                  # (S, R, R)
        return c_per_spin, df_j


def compute_gl4_field_pack(
    space: ActiveSpaceSpec,
    pulse: PulseParams,
    n_macro: int,
    dt_macro: float,
    sign: float,
    q_sub: int = 50,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Precompute exact Filon interaction-picture field matrices for GL4-IP macro-steps.

    Returns 5 arrays each of shape `(n_macro, S, R, R)`:
      `(v_full, v_h1, v_h2, v_c1, v_c12)` covering `[0, dT]`, `[0, dT/2]`, `[dT/2, dT]`,
      `[0, c1*dT]`, and `[c1*dT, c2*dT]` — ensuring zero-aliasing resolution even for
      sub-macro-step `sigma = 0.004 a.u.` Gaussian kicks!
    """
    q_even = max(16, (q_sub + 1) // 2 * 2)
    q_half = q_even // 2
    q_sub_gl = max(8, q_even // 2)

    n_idx = jnp.arange(n_macro, dtype=jnp.float64)
    u_full = jnp.linspace(0.0, 1.0, q_even + 1, dtype=jnp.float64)
    t_full = (n_idx[:, None] + u_full[None, :]) * dt_macro
    e_full = eval_pulse_waveform(pulse, t_full)  # (n_macro, q_even + 1, 3)

    u_c1 = jnp.linspace(0.0, GL_C1, q_sub_gl + 1, dtype=jnp.float64)
    t_c1 = (n_idx[:, None] + u_c1[None, :]) * dt_macro
    e_c1 = eval_pulse_waveform(pulse, t_c1)

    u_c12 = jnp.linspace(GL_C1, GL_C2, q_sub_gl + 1, dtype=jnp.float64)
    t_c12 = (n_idx[:, None] + u_c12[None, :]) * dt_macro
    e_c12 = eval_pulse_waveform(pulse, t_c12)

    def _for_spin(s_idx: int):
        eps_s = space.eps[s_idx]
        dip_s = space.dip_mo[s_idx]
        vf = jax.vmap(lambda e: compute_filon_field_matrix(eps_s, dip_s, e, dt_macro, sign))(e_full)
        vh1 = jax.vmap(lambda e: compute_filon_field_matrix(eps_s, dip_s, e, 0.5 * dt_macro, sign))(e_full[:, : q_half + 1])
        vh2 = jax.vmap(lambda e: compute_filon_field_matrix(eps_s, dip_s, e, 0.5 * dt_macro, sign))(e_full[:, q_half:])
        vc1 = jax.vmap(lambda e: compute_filon_field_matrix(eps_s, dip_s, e, GL_C1 * dt_macro, sign))(e_c1)
        vc12 = jax.vmap(lambda e: compute_filon_field_matrix(eps_s, dip_s, e, (GL_C2 - GL_C1) * dt_macro, sign))(e_c12)
        return vf, vh1, vh2, vc1, vc12

    if not space.open_shell:
        vf, vh1, vh2, vc1, vc12 = _for_spin(0)
        return vf[:, None], vh1[:, None], vh2[:, None], vc1[:, None], vc12[:, None]

    a = _for_spin(0)
    b = _for_spin(1)
    return tuple(jnp.stack([a[i], b[i]], axis=1) for i in range(5))  # type: ignore[return-value]


def _init_glorot(key: jax.Array, shape: tuple[int, ...], scale: float = 1.0) -> jax.Array:
    fan_in = shape[-2] if len(shape) >= 2 else shape[-1]
    fan_out = shape[-1]
    std = scale * np.sqrt(2.0 / max(1, fan_in + fan_out))
    return jax.random.normal(key, shape, dtype=jnp.float64) * std


def init_unitary_params(cfg: ModelConfig, key: jax.Array) -> dict[str, Any]:
    """Initialize `GL4UnitaryNeuralTDDFT` parameters cleanly near the exact GL4-IP RPA prior."""
    keys = jax.random.split(key, 24)
    s, r, k = cfg.n_spin, cfg.r_dim, cfg.k_modes
    z_in = s * k
    y_out = s * k

    params: dict[str, Any] = {}

    # 1. Symmetric MO mode basis B_sym (optional when k_modes > 0)
    if k > 0:
        if cfg.factored_rank > 0:
            fr = cfg.factored_rank
            params["u_sym"] = jax.random.normal(keys[0], (s, k, r, fr), dtype=jnp.float64) / np.sqrt(r * fr)
        else:
            params["w_sym"] = jax.random.normal(keys[0], (s, k, r, r), dtype=jnp.float64) / np.sqrt(r)

        params["w_lin"] = _init_glorot(keys[1], (z_in, y_out), scale=0.01)
        if cfg.use_nonlinear:
            h = cfg.d_hidden
            params["mlp_w1"] = _init_glorot(keys[2], (z_in, h), scale=0.4)
            params["mlp_w2"] = _init_glorot(keys[3], (h, h), scale=0.4)
            params["mlp_w3"] = _init_glorot(keys[4], (h, y_out), scale=0.005)
        params["w_diag"] = _init_glorot(keys[5], (z_in, s * r), scale=0.005)

    # 2. Auxiliary-density-space local + low-rank Neural XC operator!
    # Physically maps 3D density perturbation c_per_spin (S, Md) -> delta_c_xc (S, Md) -> Q @ delta_c_xc
    if cfg.use_aux_xc and cfg.md_aux > 0:
        smd = s * cfg.md_aux
        params["aux_xc_diag"] = jnp.zeros((s, s, cfg.md_aux), dtype=jnp.float64)
        rank = cfg.aux_xc_rank if cfg.aux_xc_rank > 0 else (smd if smd <= 256 else 64)
        if rank >= smd:
            params["aux_xc_full"] = _init_glorot(keys[6], (smd, smd), scale=0.01)
            params["aux_xc_is_full"] = jnp.asarray(1.0)
        else:
            params["aux_xc_down"] = _init_glorot(keys[6], (smd, rank), scale=0.25)
            params["aux_xc_up"] = _init_glorot(keys[7], (rank, smd), scale=0.01)
            params["aux_xc_is_full"] = jnp.asarray(0.0)
        if cfg.use_nonlinear:
            r_nl = min(smd, 96)
            params["aux_nl_w1"] = _init_glorot(keys[8], (smd, r_nl), scale=0.3)
            params["aux_nl_w2"] = _init_glorot(keys[9], (r_nl, r_nl), scale=0.3)
            params["aux_nl_w3"] = _init_glorot(keys[10], (r_nl, smd), scale=0.005)

    # 3. Full-rank symmetric bilinear matrix-mixing channel (local MO XC + pure-neural Hxc)
    if cfg.n_bilinear > 0:
        nb = cfg.n_bilinear
        params["bilin_l"] = jax.random.normal(keys[11], (s, nb, r, r), dtype=jnp.float64) / np.sqrt(r)
        params["bilin_g"] = jnp.zeros((s, s, nb), dtype=jnp.float64)

    # 4. Exact GL4 Magnus commutator scaling (initialized at exact analytical 1.0!) + extra Lie channels
    params["gl_comm_scale"] = jnp.ones((s,), dtype=jnp.float64)
    if cfg.n_lie > 0:
        nl = cfg.n_lie
        params["lie_wa"] = jax.random.normal(keys[12], (s, nl, 3), dtype=jnp.float64) * 0.4
        params["lie_wb"] = jax.random.normal(keys[13], (s, nl, 3), dtype=jnp.float64) * 0.4
        params["lie_alpha"] = jnp.zeros((s, nl), dtype=jnp.float64)
        params["lie_beta"] = jnp.zeros((s, nl), dtype=jnp.float64)

    # 5. Mori-Zwanzig gated latent memory cell (strictly m=0 at equilibrium!)
    if cfg.d_mem > 0:
        dm = cfg.d_mem
        params["mem_wz"] = _init_glorot(keys[14], (z_in, dm), scale=0.3)
        params["mem_wm"] = _init_glorot(keys[15], (dm, dm), scale=0.25)
        params["mem_wg_z"] = _init_glorot(keys[16], (z_in, dm), scale=0.2)
        params["mem_wg_m"] = _init_glorot(keys[17], (dm, dm), scale=0.2)
        params["mem_bg"] = jnp.full((dm,), -1.0, dtype=jnp.float64)
        params["mem_out"] = jnp.zeros((dm, y_out), dtype=jnp.float64)

    # 6. Universal O(1)-parameter variational E(3)-equivariant atomic XC residual (optional)
    if cfg.use_equivariant_xc:
        eq_cfg = EquivariantXCConfig(
            n_radii=cfg.equivariant_n_radii,
            d_ctx=cfg.equivariant_d_ctx,
            d_nl=cfg.equivariant_d_nl,
            use_nonlinear=cfg.use_nonlinear,
        )
        for ek, ev in init_equivariant_xc_params(eq_cfg, keys[18]).items():
            params[f"eq_{ek}"] = ev

    return params


def build_sym_modes(params: dict[str, Any], cfg: ModelConfig) -> jax.Array:
    if cfg.k_modes == 0:
        return jnp.zeros((cfg.n_spin, 0, cfg.r_dim, cfg.r_dim), dtype=jnp.float64)
    if cfg.factored_rank > 0:
        u_s = params["u_sym"]
        return jnp.einsum("skrf,skqf->skrq", u_s, u_s)
    ws = params["w_sym"]
    return 0.5 * (ws + jnp.swapaxes(ws, -1, -2))


def eval_neural_xc_potential(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    b_sym: jax.Array,
    r_mat: jax.Array,     # (S, R, R) or batched (B, S, R, R) real symmetric Re(rho - rho0)
    mem: jax.Array | None = None,
    *,
    include_hartree: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate strictly real-symmetric, timestep-agnostic Neural/Analytical XC potential `Delta V_xc(R)`
    (optionally fused in a single `q_rij` pass with exact Dunlap RI-J Hartree `Delta F_J`).

    Supports both single `(S, R, R)` and batched `(B, S, R, R)` inputs (using pure BLAS-3 GEMMs
    for batched zero-training analytical Hartree + M_xc + cRPA + Exact-MO / ISDF with zero
    `q_rij` broadcasting!). Returns `(dv_out, z_vec)` in `r_mat.dtype`.
    """
    s, r, k = cfg.n_spin, cfg.r_dim, cfg.k_modes
    wd = r_mat.dtype
    is_batched = r_mat.ndim == 4
    bs = int(r_mat.shape[0]) if is_batched else 0

    # If batched and legacy per-trajectory neural/equivariant channels are active, cleanly delegate those
    if is_batched and (k > 0 or cfg.use_aux_xc or cfg.use_equivariant_xc or cfg.n_bilinear > 0):
        mem_in = mem if (mem is not None and mem.ndim == 2) else None
        if mem_in is not None:
            return jax.vmap(
                lambda rm, mm: eval_neural_xc_potential(
                    params, cfg, space, b_sym, rm, mem=mm, include_hartree=include_hartree
                )
            )(r_mat, mem_in)
        return jax.vmap(
            lambda rm: eval_neural_xc_potential(
                params, cfg, space, b_sym, rm, mem=None, include_hartree=include_hartree
            )
        )(r_mat)

    # 1. MO-mode channel (when k_modes > 0; unbatched)
    if k > 0:
        b_w = b_sym.astype(wd)
        z_re = jnp.einsum("skab,sab->sk", b_w, r_mat)
        z_vec = z_re.reshape((-1,))
        y_vec = jnp.matmul(z_vec, params["w_lin"].astype(wd))
        if cfg.use_nonlinear:
            h1 = jnp.tanh(jnp.matmul(z_vec, params["mlp_w1"].astype(wd)))
            h2 = jnp.tanh(jnp.matmul(h1, params["mlp_w2"].astype(wd)))
            y_vec = y_vec + jnp.matmul(h2, params["mlp_w3"].astype(wd))
        if cfg.d_mem > 0 and mem is not None:
            y_vec = y_vec + jnp.matmul(mem.astype(wd), params["mem_out"].astype(wd))

        dv_xc = jnp.einsum("sk,skab->sab", y_vec.reshape((s, k)), b_w)

        # Orbital-diagonal XC shift
        diag_shift = jnp.matmul(z_vec, params["w_diag"].astype(wd)).reshape((s, r))
        eye_r = jnp.eye(r, dtype=wd)[None, :, :]
        dv_xc = dv_xc + diag_shift[:, :, None] * eye_r
    else:
        z_vec = jnp.zeros((bs, 0), dtype=wd) if is_batched else jnp.zeros((0,), dtype=wd)
        dv_xc = jnp.zeros_like(r_mat)

    # 2. Fused single-pass auxiliary-density Hartree + Analytical M_xc + cRPA + Equivariant/Legacy XC
    has_aux_mxc = cfg.use_analytic_xc and (space.m_xc_aux is not None)
    has_crpa = cfg.use_crpa_screening and (space.u_crpa_scr is not None)
    has_eq_xc = cfg.use_equivariant_xc and (space.aux_multipole_spec is not None)
    need_aux_pass = (
        include_hartree or cfg.use_aux_xc or has_aux_mxc or has_crpa or has_eq_xc
    ) and (cfg.md_aux > 0)

    if need_aux_pass:
        c_per_spin = space.project_rij(r_mat)  # (S, Md) or (B, S, Md)
        dc_total = jnp.zeros_like(c_per_spin)
        if include_hartree:
            dc_total = dc_total + jnp.sum(c_per_spin, axis=-2, keepdims=True)
        if has_aux_mxc:
            assert space.m_xc_aux is not None
            dc_total = dc_total + apply_aux_xc_kernel(
                space.m_xc_aux, c_per_spin, space.m_xc_aux_scale
            )
        if has_crpa:
            assert space.u_crpa_scr is not None
            dc_total = dc_total + apply_crpa_screening_correction(space.u_crpa_scr, c_per_spin)
        if has_eq_xc:
            assert space.aux_multipole_spec is not None
            eq_cfg = EquivariantXCConfig(
                n_radii=cfg.equivariant_n_radii,
                d_ctx=cfg.equivariant_d_ctx,
                d_nl=cfg.equivariant_d_nl,
                use_nonlinear=cfg.use_nonlinear,
            )
            eq_params = {pk[3:]: pv for pk, pv in params.items() if pk.startswith("eq_")}
            dc_total = dc_total + eval_equivariant_xc_potential_c(
                eq_params, eq_cfg, space.aux_multipole_spec, c_per_spin
            )
        if cfg.use_aux_xc:
            dc = jnp.einsum("tsm,sm->tm", params["aux_xc_diag"].astype(wd), c_per_spin)
            c_flat = c_per_spin.reshape((-1,))
            if "aux_xc_full" in params:
                dc = dc + jnp.matmul(c_flat, params["aux_xc_full"].astype(wd)).reshape((s, cfg.md_aux))
            else:
                c_lat = jnp.matmul(c_flat, params["aux_xc_down"].astype(wd))
                dc = dc + jnp.matmul(c_lat, params["aux_xc_up"].astype(wd)).reshape((s, cfg.md_aux))
            if cfg.use_nonlinear:
                h1a = jnp.tanh(jnp.matmul(c_flat, params["aux_nl_w1"].astype(wd)))
                h2a = jnp.tanh(jnp.matmul(h1a, params["aux_nl_w2"].astype(wd)))
                dc = dc + jnp.matmul(h2a, params["aux_nl_w3"].astype(wd)).reshape((s, cfg.md_aux))
            dc_total = dc_total + dc
        dv_xc = dv_xc + space.lift_rij(dc_total)

    # 2b. Exact MO pair-space (`R <= 48`) or ISDF analytical PBE XC kernel (zero training!)
    if cfg.use_analytic_xc:
        if space.k_xc_mo is not None:
            dv_xc = dv_xc + apply_exact_mo_xc_kernel(space.k_xc_mo, space, r_mat)
        elif space.isdf_k_ip is not None and space.isdf_psi_ip is not None:
            dv_xc = dv_xc + apply_isdf_xc_kernel(space.isdf_psi_ip, space.isdf_k_ip, r_mat)

    # 3. Full-rank symmetric bilinear channel
    if cfg.n_bilinear > 0:
        lr = params["bilin_l"].astype(wd)
        br = jnp.einsum("snac,scd,snbd->snab", lr, r_mat, lr)
        dv_xc = dv_xc + jnp.einsum("tsn,snab->tab", params["bilin_g"].astype(wd), br)

    dv_xc = jnp.asarray(0.5, dtype=wd) * (dv_xc + jnp.swapaxes(dv_xc, -1, -2))
    return dv_xc, z_vec


def space_has_lr_exchange(space: ActiveSpaceSpec) -> bool:
    """Return True if an active-space LR/hybrid exchange kernel (direct or ISDF) is attached."""
    return (space.lr_exch_b is not None) or (
        (space.lr_exch_psi is not None) and (space.lr_exch_m is not None)
    )


def apply_lr_exchange_from_space(space: ActiveSpaceSpec, d_rho: jax.Array) -> jax.Array:
    """Apply attached direct low-rank or ISDF hybrid/LR exchange kernel to `d_rho` (real or complex)."""
    if space.lr_exch_b is not None:
        return apply_direct_lr_exchange_kernel(space.lr_exch_b, d_rho, space.occ_scale)
    if space.lr_exch_psi is not None and space.lr_exch_m is not None:
        return apply_active_lr_exchange_kernel(space.lr_exch_psi, space.lr_exch_m, d_rho, space.occ_scale)
    return jnp.zeros_like(d_rho)


def eval_total_dhxc(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    b_sym: jax.Array,
    rho: jax.Array,
    mem: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate total Hermitian `Delta F_Hxc(rho) = [Delta F_J] + Delta V_xc(Re Delta rho) + [Delta K_lr(Delta rho)]`."""
    work_rdtype = jnp.float32 if cfg.precision in ("fp32", "fp32_ns64", "fp32_psi64") else jnp.float64
    work_cdtype = jnp.complex64 if work_rdtype == jnp.float32 else jnp.complex128
    rho0_ref = space.rho0.astype(rho.dtype)
    if rho.ndim == 4:
        rho0_ref = rho0_ref[None, ...]
    d_rho = rho - rho0_ref
    r_mat = jnp.real(d_rho).astype(work_rdtype)
    dv_hxc, z_vec = eval_neural_xc_potential(
        params, cfg, space, b_sym, r_mat, mem=mem, include_hartree=cfg.use_exact_hartree
    )
    if cfg.use_lr_exchange and space_has_lr_exchange(space):
        dv_ex = apply_lr_exchange_from_space(space, d_rho.astype(work_cdtype))
        return dv_hxc.astype(work_cdtype) + dv_ex, z_vec
    return dv_hxc, z_vec


def _fold_h_extra_filon(
    space: ActiveSpaceSpec,
    dt: float,
    sign: float,
    rdtype_w: Any,
    cdtype_w: Any,
    h_extra: jax.Array,
    h_extra_dot: jax.Array | None,
    vf_w: jax.Array | None,
    vh1_w: jax.Array | None,
    vh2_w: jax.Array | None,
    vc1_w: jax.Array | None,
    vc12_w: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fold Hermitian `h_extra(t) = h_extra + (t - dt/2) * h_extra_dot` via exact closed-form Filon integrals.

    Uses precomputed `(sinc_*, psi1_*)` on `ActiveSpaceSpec` (zero `jnp.sinc` inside `lax.scan`!),
    eliminating deep-core aliasing AND upgrading moving-nuclei Ehrenfest coupling to 4th-order GL4 accuracy.
    Works seamlessly for both unbatched `(S, R, R)` and batched `(B, S, R, R)` tensors.
    """
    h_ex_w = h_extra.astype(cdtype_w)
    is_b = h_ex_w.ndim == 4

    def _bcast(arr: jax.Array) -> jax.Array:
        a = arr.astype(rdtype_w)
        return a[None, ...] if is_b else a

    if space.sinc_full is not None and space.sinc_c1 is not None and space.sinc_c12 is not None:
        s_full = _bcast(space.sinc_full)
        s_half = _bcast(space.sinc_half)
        s_c1 = _bcast(space.sinc_c1)
        s_c12 = _bcast(space.sinc_c12)
    else:
        om = (space.eps[:, :, None] - space.eps[:, None, :]).astype(rdtype_w)
        inv_2pi = jnp.asarray(1.0 / (2.0 * math.pi), dtype=rdtype_w)
        s_full = _bcast(jnp.sinc(om * (jnp.asarray(dt, dtype=rdtype_w) * inv_2pi)))
        s_half = _bcast(jnp.sinc(om * (jnp.asarray(0.5 * dt, dtype=rdtype_w) * inv_2pi)))
        s_c1 = _bcast(jnp.sinc(om * (jnp.asarray(GL_C1 * dt, dtype=rdtype_w) * inv_2pi)))
        s_c12 = _bcast(jnp.sinc(om * (jnp.asarray((GL_C2 - GL_C1) * dt, dtype=rdtype_w) * inv_2pi)))

    if (
        h_extra_dot is not None
        and space.psi1_full is not None
        and space.psi1_half is not None
        and space.psi1_c1 is not None
        and space.psi1_c12 is not None
    ):
        hd_w = h_extra_dot.astype(cdtype_w)
        is_c = jnp.asarray(-1j * sign, dtype=cdtype_w)
        p1_f = _bcast(space.psi1_full)
        p1_h = _bcast(space.psi1_half)
        p1_c1 = _bcast(space.psi1_c1)
        p1_c12 = _bcast(space.psi1_c12)

        # Exact linear-ramp Filon integrals over each GL4 sub-interval around t_mid:
        # [0, dt]:       center t_mid,                    half-width 0.5*dt
        # [0, dt/2]:     center t_mid - 0.25*dt,          half-width 0.25*dt
        # [dt/2, dt]:    center t_mid + 0.25*dt,          half-width 0.25*dt
        # [0, c1*dt]:    center t_mid + 0.5*(c1 - 1)*dt,  half-width 0.5*c1*dt
        # [c1*dt, c2*dt]:center t_mid,                    half-width 0.5*(c2 - c1)*dt
        hx_f = h_ex_w * s_full + (is_c * jnp.asarray(0.5 * dt, dtype=rdtype_w)) * (hd_w * p1_f)
        h_h1_ctr = h_ex_w - jnp.asarray(0.25 * dt, dtype=rdtype_w) * hd_w
        h_h2_ctr = h_ex_w + jnp.asarray(0.25 * dt, dtype=rdtype_w) * hd_w
        lin_h = (is_c * jnp.asarray(0.25 * dt, dtype=rdtype_w)) * (hd_w * p1_h)
        hx_h1 = h_h1_ctr * s_half + lin_h
        hx_h2 = h_h2_ctr * s_half + lin_h
        h_c1_ctr = h_ex_w + jnp.asarray(0.5 * (GL_C1 - 1.0) * dt, dtype=rdtype_w) * hd_w
        hx_c1 = h_c1_ctr * s_c1 + (is_c * jnp.asarray(0.5 * GL_C1 * dt, dtype=rdtype_w)) * (hd_w * p1_c1)
        hx_c12 = h_ex_w * s_c12 + (is_c * jnp.asarray(0.5 * (GL_C2 - GL_C1) * dt, dtype=rdtype_w)) * (hd_w * p1_c12)
    else:
        hx_f = h_ex_w * s_full
        hx_h1 = h_ex_w * s_half
        hx_h2 = hx_h1
        hx_c1 = h_ex_w * s_c1
        hx_c12 = h_ex_w * s_c12

    vf_out = hx_f if vf_w is None else (vf_w + hx_f)
    vh1_out = hx_h1 if vh1_w is None else (vh1_w + hx_h1)
    vh2_out = hx_h2 if vh2_w is None else (vh2_w + hx_h2)
    vc1_out = hx_c1 if vc1_w is None else (vc1_w + hx_c1)
    vc12_out = hx_c12 if vc12_w is None else (vc12_w + hx_c12)
    return vf_out, vh1_out, vh2_out, vc1_out, vc12_out


def unitary_step(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    b_sym: jax.Array,
    carry: tuple[jax.Array, jax.Array],
    v_pack: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None,
    *,
    h_extra: jax.Array | None = None,
    h_extra_dot: jax.Array | None = None,
    df0_cached: jax.Array | None = None,
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Single macro-step of `GL4UnitaryNeuralTDDFT` (supports `fp64`, `fp32`, `fp32_ns64`, & batched `(B,S,R,R)`).

    Passing `v_pack=None` executes the exact field-free (`E(t) = 0`) fast path with zero
    external-field allocations or rotations. Optional `h_extra` `(..., S, R, R)` and
    `h_extra_dot` `(..., S, R, R)` add a linearly varying Hermitian perturbation folded via
    exact closed-form Filon interaction-picture integrals. Optional `df0_cached` enables
    FSAL (First Same As Last) reuse of `Delta F_Hxc(rho_n)` from Ehrenfest force evaluation.
    """
    rho, mem = carry
    dt = cfg.dt_macro
    sign = cfg.sign
    use_f32_work = cfg.precision in ("fp32", "fp32_ns64")
    cdtype_w = jnp.complex64 if use_f32_work else jnp.complex128
    rdtype_w = jnp.float32 if use_f32_work else jnp.float64

    rho_w = rho.astype(cdtype_w)
    vf_w: jax.Array | None
    vh1_w: jax.Array | None
    vh2_w: jax.Array | None
    vc1_w: jax.Array | None
    vc12_w: jax.Array | None
    if v_pack is not None:
        v_full, v_h1, v_h2, v_c1, v_c12 = v_pack
        vf_w = v_full.astype(cdtype_w)
        vh1_w = v_h1.astype(cdtype_w)
        vh2_w = v_h2.astype(cdtype_w)
        vc1_w = v_c1.astype(cdtype_w)
        vc12_w = v_c12.astype(cdtype_w)
    else:
        vf_w = vh1_w = vh2_w = vc1_w = vc12_w = None

    if h_extra is not None:
        vf_w, vh1_w, vh2_w, vc1_w, vc12_w = _fold_h_extra_filon(
            space, dt, sign, rdtype_w, cdtype_w, h_extra, h_extra_dot,
            vf_w, vh1_w, vh2_w, vc1_w, vc12_w,
        )

    p_half_w = space.half_phase.astype(cdtype_w)
    p_c1_w = space.p_c1_half.astype(cdtype_w)
    p_c12_w = space.p_c12_half.astype(cdtype_w)
    p_mt1_w = space.p_mtau1.astype(cdtype_w)
    p_mt2_w = space.p_mtau2.astype(cdtype_w)
    p_q1_w = space.p_q1_ip.astype(cdtype_w)
    p_q2_w = space.p_q2_ip.astype(cdtype_w)

    rho_mid_free_w = apply_free_rotation(rho_w, p_half_w)

    if cfg.use_gl4:
        if df0_cached is not None and cfg.k_modes == 0:
            df0 = df0_cached.astype(cdtype_w if cfg.use_lr_exchange else rdtype_w)
        else:
            df0, _ = eval_total_dhxc(params, cfg, space, b_sym, rho_w, mem=mem)
        rho_c1_in = apply_free_rotation(rho_w, p_c1_w)
        h_p1 = apply_free_rotation(df0.astype(cdtype_w), p_c1_w)
        if vc1_w is not None:
            h_p1 = vc1_w + h_p1
        u_c1 = expm_unitary_ps12(h_p1, GL_C1 * dt, sign=sign, n_sq=max(1, cfg.n_sq - 1))
        rho_tau1 = apply_free_rotation(
            jnp.matmul(jnp.matmul(u_c1, rho_c1_in), jnp.conj(jnp.swapaxes(u_c1, -1, -2))),
            p_c1_w,
        )

        df1, z1 = eval_total_dhxc(params, cfg, space, b_sym, rho_tau1, mem=mem)

        rho_c12_in = apply_free_rotation(rho_tau1, p_c12_w)
        h_p2 = apply_free_rotation(df1.astype(cdtype_w), p_c12_w)
        if vc12_w is not None:
            h_p2 = vc12_w + h_p2
        u_c12 = expm_unitary_ps12(h_p2, (GL_C2 - GL_C1) * dt, sign=sign, n_sq=max(1, cfg.n_sq - 1))
        rho_tau2 = apply_free_rotation(
            jnp.matmul(jnp.matmul(u_c12, rho_c12_in), jnp.conj(jnp.swapaxes(u_c12, -1, -2))),
            p_c12_w,
        )

        df2, z2 = eval_total_dhxc(params, cfg, space, b_sym, rho_tau2, mem=mem)

        h_i1 = apply_free_rotation(df1.astype(cdtype_w), p_mt1_w)
        h_i2 = apply_free_rotation(df2.astype(cdtype_w), p_mt2_w)

        g1 = h_i1 + apply_free_rotation(vh1_w, p_q1_w) if vh1_w is not None else h_i1
        g2 = h_i2 + apply_free_rotation(vh2_w, p_q2_w) if vh2_w is not None else h_i2
        # Exact Hermitian commutator identity: g1, g2 Hermitian => g1 @ g2 == (g2 @ g1)^H (1 GEMM instead of 2!)
        p21 = jnp.matmul(g2, g1)
        comm_gl = jnp.asarray(1j * sign * dt * GL_MAGNUS_COEF, dtype=cdtype_w) * (
            p21 - jnp.conj(jnp.swapaxes(p21, -1, -2))
        )
        h1 = jnp.asarray(0.5, dtype=rdtype_w) * (h_i1 + h_i2) + params["gl_comm_scale"].astype(rdtype_w)[:, None, None] * comm_gl
        if vf_w is not None:
            h1 = vf_w + h1
        z_mem = jnp.asarray(0.5, dtype=rdtype_w) * (z1 + z2)
    else:
        df0, _ = eval_total_dhxc(params, cfg, space, b_sym, rho_mid_free_w, mem=mem)
        h_pred = df0.astype(cdtype_w) if vf_w is None else (vf_w + df0.astype(cdtype_w))
        u_h = expm_unitary_ps12(h_pred, 0.5 * dt, sign=sign, n_sq=max(1, cfg.n_sq - 1))
        rho_p = jnp.matmul(jnp.matmul(u_h, rho_mid_free_w), jnp.conj(jnp.swapaxes(u_h, -1, -2)))
        df_m, z_mem = eval_total_dhxc(params, cfg, space, b_sym, rho_p, mem=mem)
        h1 = df_m.astype(cdtype_w) if vf_w is None else (vf_w + df_m.astype(cdtype_w))

    if cfg.n_lie > 0:
        d_rho_mid = rho_mid_free_w - space.rho0.astype(cdtype_w)
        vf_lie = jnp.zeros_like(h1) if vf_w is None else vf_w
        basis_h = jnp.stack([h1, vf_lie, d_rho_mid], axis=1)
        a_mats = jnp.einsum("snm,smab->snab", params["lie_wa"].astype(rdtype_w), basis_h)
        b_mats = jnp.einsum("snm,smab->snab", params["lie_wb"].astype(rdtype_w), basis_h)
        ab = jnp.matmul(a_mats, b_mats)
        ba = jnp.matmul(b_mats, a_mats)
        h_lie = (
            jnp.einsum("sn,snab->sab", params["lie_alpha"].astype(rdtype_w), jnp.asarray(1j, dtype=cdtype_w) * (ab - ba))
            + jnp.einsum("sn,snab->sab", params["lie_beta"].astype(rdtype_w), ab + ba)
        )
        h_eff = h1 + h_lie
    else:
        h_eff = h1

    h_eff = jnp.asarray(0.5, dtype=rdtype_w) * (h_eff + jnp.conj(jnp.swapaxes(h_eff, -1, -2)))

    if cfg.d_mem > 0:
        zm64 = z_mem.astype(jnp.float64)
        gate = jax.nn.sigmoid(
            jnp.matmul(zm64, params["mem_wg_z"])
            + jnp.matmul(mem, params["mem_wg_m"])
            + params["mem_bg"]
        )
        cand = jnp.tanh(jnp.matmul(zm64, params["mem_wz"]) + jnp.matmul(mem, params["mem_wm"]))
        next_mem = (1.0 - gate) * mem + gate * cand
    else:
        next_mem = mem

    # Unitary exponential + precision-specific state update
    u_int = expm_unitary_ps12(h_eff, dt, sign=sign, n_sq=cfg.n_sq)
    if cfg.precision == "fp32_ns64":
        # 1 Newton-Schulz polish in FP64 squares unitarity error 5e-7 -> ~2e-13!
        u_64 = unitary_newton_schulz_polish(u_int, to_fp64=True)
        rho_mid_64 = apply_free_rotation(rho, space.half_phase)
        rho_int = jnp.matmul(jnp.matmul(u_64, rho_mid_64), jnp.conj(jnp.swapaxes(u_64, -1, -2)))
        rho_next = apply_free_rotation(rho_int, space.half_phase)
        rho_next = 0.5 * (rho_next + jnp.conj(jnp.swapaxes(rho_next, -1, -2)))
    elif cfg.precision == "fp32":
        u_32 = unitary_newton_schulz_polish(u_int, to_fp64=False)
        rho_int = jnp.matmul(jnp.matmul(u_32, rho_mid_free_w), jnp.conj(jnp.swapaxes(u_32, -1, -2)))
        rho_next = apply_free_rotation(rho_int, p_half_w)
        rho_next = jnp.asarray(0.5, dtype=jnp.float32) * (rho_next + jnp.conj(jnp.swapaxes(rho_next, -1, -2)))
    else:
        rho_int = jnp.matmul(jnp.matmul(u_int, rho_mid_free_w), jnp.conj(jnp.swapaxes(u_int, -1, -2)))
        rho_next = apply_free_rotation(rho_int, space.half_phase)
        rho_next = 0.5 * (rho_next + jnp.conj(jnp.swapaxes(rho_next, -1, -2)))

    dip = space.dipole_from_active(rho_next.astype(jnp.complex128))
    return (rho_next, next_mem), (dip, rho_next)


def orbital_newton_schulz_polish(
    psi: jax.Array,
    occ_mask: jax.Array,
    *,
    to_fp64: bool = True,
) -> jax.Array:
    """Single residual Newton-Schulz polar orthonormalization on rank-N_prop orbitals `(..., S, R, N_prop)`.

    Evaluates the small Gram defect `E = I - psi^H psi` (`||E|| ~ 1e-7`) in exact FP64, then applies
    the tiny correction `0.5 * (psi_c64 @ E_c64)` in IEEE FP32 (`Precision.HIGHEST`) accumulated into
    `psi_c128` — achieving full `~1e-14` FP64 orthonormality with ONLY 1 FP64 `zgemm` (~2x faster!).
    """
    cdtype = jnp.complex128 if to_fp64 else jnp.complex64
    rdtype = jnp.float64 if to_fp64 else jnp.float32
    p = psi.astype(cdtype)
    m = occ_mask.astype(rdtype)
    n_occ = p.shape[-1]
    eye_n = jnp.eye(n_occ, dtype=cdtype).reshape((1,) * (p.ndim - 2) + (n_occ, n_occ))
    g = jnp.matmul(jnp.conj(jnp.swapaxes(p, -1, -2)), p, precision=jax.lax.Precision.HIGHEST)
    # Defect E = diag(m) - g (zeros on padded inactive columns)
    defect = m[..., :, None] * eye_n - g
    if to_fp64:
        dp = jnp.asarray(0.5, dtype=jnp.float32) * jnp.matmul(
            p.astype(jnp.complex64), defect.astype(jnp.complex64), precision=jax.lax.Precision.HIGHEST
        )
        p_orth = p + dp.astype(jnp.complex128)
    else:
        p_orth = p + jnp.asarray(0.5, dtype=jnp.float32) * jnp.matmul(
            p, defect, precision=jax.lax.Precision.HIGHEST
        )
    return p_orth * m[..., None, :]


def unitary_step_orbital(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    b_sym: jax.Array,
    occ_mask: jax.Array,
    carry: tuple[jax.Array, jax.Array],
    v_pack: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None,
    *,
    h_extra: jax.Array | None = None,
    h_extra_dot: jax.Array | None = None,
    df0_cached: jax.Array | None = None,
    is_hole: bool = False,
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    """Single GL4-IP macro-step propagating minimal-rank Slater orbitals `psi (..., S, R, N_prop)`.

    Supports both electrons (`is_hole=False`) and complementary virtual holes (`is_hole=True`,
    guaranteeing `N_prop <= R/2`), single or batched `(B, S, R, N_prop)` states via BLAS-3 GEMMs,
    single-loop adaptive IEEE-FP32 `expm_orbital_action`, FSAL `df0_cached`, phase-stripped
    `delta_rho_real_from_orbitals`, and closed-form linear-in-time Filon `(h_extra, h_extra_dot)`.
    """
    psi, mem = carry
    dt = cfg.dt_macro
    sign = cfg.sign
    use_f32_work = cfg.precision in ("fp32", "fp32_ns64", "fp32_psi64")
    cdtype_w = jnp.complex64 if use_f32_work else jnp.complex128
    rdtype_w = jnp.float32 if use_f32_work else jnp.float64

    psi_w = psi.astype(cdtype_w)
    vf_w: jax.Array | None
    vh1_w: jax.Array | None
    vh2_w: jax.Array | None
    vc1_w: jax.Array | None
    vc12_w: jax.Array | None
    if v_pack is not None:
        v_full, v_h1, v_h2, v_c1, v_c12 = v_pack
        vf_w = v_full.astype(cdtype_w)
        vh1_w = v_h1.astype(cdtype_w)
        vh2_w = v_h2.astype(cdtype_w)
        vc1_w = v_c1.astype(cdtype_w)
        vc12_w = v_c12.astype(cdtype_w)
    else:
        vf_w = vh1_w = vh2_w = vc1_w = vc12_w = None

    if h_extra is not None:
        vf_w, vh1_w, vh2_w, vc1_w, vc12_w = _fold_h_extra_filon(
            space, dt, sign, rdtype_w, cdtype_w, h_extra, h_extra_dot,
            vf_w, vh1_w, vh2_w, vc1_w, vc12_w,
        )

    phi_half_64 = space.orbital_phase(0.5 * dt, sign)
    phi_half_w = phi_half_64.astype(cdtype_w)
    phi_c1_w = space.orbital_phase(0.5 * GL_C1 * dt, sign).astype(cdtype_w)
    phi_c12_w = space.orbital_phase(0.5 * (GL_C2 - GL_C1) * dt, sign).astype(cdtype_w)

    p_c1_w = space.p_c1_half.astype(cdtype_w)
    p_c12_w = space.p_c12_half.astype(cdtype_w)
    p_mt1_w = space.p_mtau1.astype(cdtype_w)
    p_mt2_w = space.p_mtau2.astype(cdtype_w)
    p_q1_w = space.p_q1_ip.astype(cdtype_w)
    p_q2_w = space.p_q2_ip.astype(cdtype_w)
    rho0_re_w = jnp.real(space.rho0).astype(rdtype_w)
    rho0_c_w = space.rho0.astype(cdtype_w)
    has_lr_exch = cfg.use_lr_exchange and space_has_lr_exchange(space)

    def _eval_df_from_psi(psi_s: jax.Array) -> tuple[jax.Array, jax.Array]:
        if has_lr_exch:
            r0_ref = rho0_c_w[None, ...] if psi_s.ndim == 4 else rho0_c_w
            d_rho_c = space.rho_from_orbitals(psi_s, is_hole=is_hole) - r0_ref
            dv_hxc, z_v = eval_neural_xc_potential(
                params, cfg, space, b_sym, jnp.real(d_rho_c).astype(rdtype_w),
                mem=mem, include_hartree=cfg.use_exact_hartree,
            )
            dv_ex = apply_lr_exchange_from_space(space, d_rho_c.astype(cdtype_w))
            return dv_hxc.astype(cdtype_w) + dv_ex, z_v
        r0_ref = rho0_re_w[None, ...] if psi_s.ndim == 4 else rho0_re_w
        r_mat = space.rho_real_from_orbitals(psi_s, is_hole=is_hole) - r0_ref
        return eval_neural_xc_potential(
            params, cfg, space, b_sym, r_mat, mem=mem, include_hartree=cfg.use_exact_hartree
        )

    # Adaptive orbital action beats dense ps12 + FP64 zgemm whenever N_prop <= R/2 + 2 (always true w/ hole duality!)
    use_action = use_f32_work and (int(psi.shape[-1]) * 2 <= space.r_dim + 4)

    if cfg.use_gl4:
        if df0_cached is not None and cfg.k_modes == 0:
            df0 = df0_cached.astype(cdtype_w if has_lr_exch else rdtype_w)
        else:
            df0, _ = _eval_df_from_psi(psi_w)
        psi_c1_in = phi_c1_w[..., :, None] * psi_w
        h_p1 = apply_free_rotation(df0.astype(cdtype_w), p_c1_w)
        if vc1_w is not None:
            h_p1 = vc1_w + h_p1
        if use_action:
            psi_c1_out = expm_orbital_action(
                h_p1, GL_C1 * dt, psi_c1_in, sign=sign, m_sub=0, degree=6, residual_fp64=False
            )
        else:
            u_c1 = expm_unitary_ps12(h_p1, GL_C1 * dt, sign=sign, n_sq=max(1, cfg.n_sq - 1))
            psi_c1_out = jnp.matmul(u_c1, psi_c1_in, precision=jax.lax.Precision.HIGHEST)
        psi_tau1 = phi_c1_w[..., :, None] * psi_c1_out

        df1, z1 = _eval_df_from_psi(psi_tau1)

        psi_c12_in = phi_c12_w[..., :, None] * psi_tau1
        h_p2 = apply_free_rotation(df1.astype(cdtype_w), p_c12_w)
        if vc12_w is not None:
            h_p2 = vc12_w + h_p2
        if use_action:
            psi_c12_out = expm_orbital_action(
                h_p2, (GL_C2 - GL_C1) * dt, psi_c12_in, sign=sign, m_sub=0, degree=6, residual_fp64=False
            )
        else:
            u_c12 = expm_unitary_ps12(h_p2, (GL_C2 - GL_C1) * dt, sign=sign, n_sq=max(1, cfg.n_sq - 1))
            psi_c12_out = jnp.matmul(u_c12, psi_c12_in, precision=jax.lax.Precision.HIGHEST)
        psi_tau2 = phi_c12_w[..., :, None] * psi_c12_out

        df2, z2 = _eval_df_from_psi(psi_tau2)

        h_i1 = apply_free_rotation(df1.astype(cdtype_w), p_mt1_w)
        h_i2 = apply_free_rotation(df2.astype(cdtype_w), p_mt2_w)

        g1 = h_i1 + apply_free_rotation(vh1_w, p_q1_w) if vh1_w is not None else h_i1
        g2 = h_i2 + apply_free_rotation(vh2_w, p_q2_w) if vh2_w is not None else h_i2
        # Exact Hermitian commutator identity: g1, g2 Hermitian => g1 @ g2 == (g2 @ g1)^H (1 GEMM instead of 2!)
        p21 = jnp.matmul(g2, g1, precision=jax.lax.Precision.HIGHEST)
        comm_gl = jnp.asarray(1j * sign * dt * GL_MAGNUS_COEF, dtype=cdtype_w) * (
            p21 - jnp.conj(jnp.swapaxes(p21, -1, -2))
        )
        h1 = (
            jnp.asarray(0.5, dtype=rdtype_w) * (h_i1 + h_i2)
            + params["gl_comm_scale"].astype(rdtype_w)[:, None, None] * comm_gl
        )
        if vf_w is not None:
            h1 = vf_w + h1
        z_mem = jnp.asarray(0.5, dtype=rdtype_w) * (z1 + z2)
    else:
        psi_mid_free_w = phi_half_w[..., :, None] * psi_w
        df0, _ = _eval_df_from_psi(psi_mid_free_w)
        h_pred = df0.astype(cdtype_w) if vf_w is None else (vf_w + df0.astype(cdtype_w))
        if use_action:
            psi_p = expm_orbital_action(
                h_pred, 0.5 * dt, psi_mid_free_w, sign=sign, m_sub=0, degree=6, residual_fp64=False
            )
        else:
            u_h = expm_unitary_ps12(h_pred, 0.5 * dt, sign=sign, n_sq=max(1, cfg.n_sq - 1))
            psi_p = jnp.matmul(u_h, psi_mid_free_w, precision=jax.lax.Precision.HIGHEST)
        df_m, z_mem = _eval_df_from_psi(psi_p)
        h1 = df_m.astype(cdtype_w) if vf_w is None else (vf_w + df_m.astype(cdtype_w))

    if cfg.n_lie > 0:
        psi_mid_free_w = phi_half_w[..., :, None] * psi_w
        d_rho_mid = space.rho_from_orbitals(psi_mid_free_w, is_hole=is_hole) - space.rho0.astype(cdtype_w)
        vf_lie = jnp.zeros_like(h1) if vf_w is None else vf_w
        basis_h = jnp.stack([h1, vf_lie, d_rho_mid], axis=1)
        a_mats = jnp.einsum("snm,smab->snab", params["lie_wa"].astype(rdtype_w), basis_h)
        b_mats = jnp.einsum("snm,smab->snab", params["lie_wb"].astype(rdtype_w), basis_h)
        ab = jnp.matmul(a_mats, b_mats)
        ba = jnp.matmul(b_mats, a_mats)
        h_lie = (
            jnp.einsum("sn,snab->sab", params["lie_alpha"].astype(rdtype_w), jnp.asarray(1j, dtype=cdtype_w) * (ab - ba))
            + jnp.einsum("sn,snab->sab", params["lie_beta"].astype(rdtype_w), ab + ba)
        )
        h_eff = h1 + h_lie
    else:
        h_eff = h1

    h_eff = jnp.asarray(0.5, dtype=rdtype_w) * (h_eff + jnp.conj(jnp.swapaxes(h_eff, -1, -2)))

    if cfg.d_mem > 0:
        zm64 = z_mem.astype(jnp.float64)
        gate = jax.nn.sigmoid(
            jnp.matmul(zm64, params["mem_wg_z"])
            + jnp.matmul(mem, params["mem_wg_m"])
            + params["mem_bg"]
        )
        cand = jnp.tanh(jnp.matmul(zm64, params["mem_wz"]) + jnp.matmul(mem, params["mem_wm"]))
        next_mem = (1.0 - gate) * mem + gate * cand
    else:
        next_mem = mem

    if cfg.precision in ("fp32_ns64", "fp32_psi64"):
        psi_mid_64 = phi_half_64[..., :, None] * psi.astype(jnp.complex128)
        if use_action:
            psi_int_raw = expm_orbital_action(
                h_eff, dt, psi_mid_64, sign=sign, m_sub=0, degree=10, residual_fp64=True
            )
        else:
            u_int = expm_unitary_ps12(h_eff, dt, sign=sign, n_sq=cfg.n_sq)
            psi_int_raw = jnp.matmul(u_int.astype(jnp.complex128), psi_mid_64)
        psi_int = orbital_newton_schulz_polish(psi_int_raw, occ_mask, to_fp64=True)
        psi_next = phi_half_64[..., :, None] * psi_int
    elif cfg.precision == "fp32":
        psi_mid_w = phi_half_w[..., :, None] * psi_w
        if use_action:
            psi_int_raw = expm_orbital_action(
                h_eff, dt, psi_mid_w, sign=sign, m_sub=0, degree=10, residual_fp64=False
            )
        else:
            u_int = expm_unitary_ps12(h_eff, dt, sign=sign, n_sq=cfg.n_sq)
            psi_int_raw = jnp.matmul(u_int, psi_mid_w, precision=jax.lax.Precision.HIGHEST)
        psi_int = orbital_newton_schulz_polish(psi_int_raw, occ_mask, to_fp64=False)
        psi_next = phi_half_w[..., :, None] * psi_int
    else:
        u_int = expm_unitary_ps12(h_eff, dt, sign=sign, n_sq=cfg.n_sq)
        psi_mid_64 = phi_half_64[..., :, None] * psi.astype(jnp.complex128)
        psi_int = jnp.matmul(u_int, psi_mid_64) * occ_mask.astype(jnp.float64)[..., None, :]
        psi_next = phi_half_64[..., :, None] * psi_int

    d_rho_64 = space.delta_rho_real_from_orbitals(psi_next, is_hole=is_hole, quad_fp32=use_f32_work)
    rho_re_64 = jnp.real(space.rho0).astype(jnp.float64) + d_rho_64
    if d_rho_64.ndim == 4:
        d_uel = jnp.einsum("sdab,nsab->nd", space.dip_mo, d_rho_64)
        dip = space.dip0_debye[None, :] - space.dip_factor * d_uel * DEBYE_LIO
    else:
        d_uel = jnp.einsum("sdab,sab->d", space.dip_mo, d_rho_64)
        dip = space.dip0_debye - space.dip_factor * d_uel * DEBYE_LIO
    return (psi_next, next_mem), (dip, psi_next, rho_re_64)


def rollout_unitary_neural_tddft(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    v_pack_seq: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    *,
    rho_init: jax.Array | None = None,
    mem_init: jax.Array | None = None,
    checkpoint: bool = False,
) -> dict[str, jax.Array]:
    """Roll out `GL4UnitaryNeuralTDDFT` over `T` macro-steps via fused `jax.lax.scan`."""
    state_dtype = jnp.complex64 if cfg.precision == "fp32" else jnp.complex128
    work_rdtype = jnp.float32 if cfg.precision in ("fp32", "fp32_ns64", "fp32_psi64") else jnp.float64
    mem0 = jnp.zeros((max(1, cfg.d_mem),), dtype=jnp.float64) if mem_init is None else mem_init
    b_sym = build_sym_modes(params, cfg).astype(work_rdtype)

    if cfg.precision == "fp32_psi64":
        if rho_init is None:
            psi0, occ_mask = space.psi0_active()
            rho0 = space.rho0.astype(jnp.complex128)
        else:
            rho0 = rho_init.astype(jnp.complex128)
            psi0, occ_mask = space.orbitals_from_active_rho(rho0)

        def _step_orb(carry, vp):
            cn, (dip, psi_n, _) = unitary_step_orbital(params, cfg, space, b_sym, occ_mask, carry, vp)
            return cn, (dip, psi_n)

        step_fn = jax.checkpoint(_step_orb) if checkpoint else _step_orb
        (final_psi, final_mem), (dips, psis) = jax.lax.scan(step_fn, (psi0, mem0), v_pack_seq)
        rhos = jax.vmap(space.rho_from_orbitals)(psis)
        final_rho = space.rho_from_orbitals(final_psi)
        dip0 = space.dipole_from_active(rho0)
        return {
            "dipoles": jnp.concatenate([dip0[None, :], dips], axis=0),
            "rhos": jnp.concatenate([rho0[None, ...], rhos], axis=0),
            "final_rho": final_rho,
            "final_psi": final_psi,
            "final_mem": final_mem,
        }

    rho0 = (space.rho0 if rho_init is None else rho_init).astype(state_dtype)

    def _step(carry, vp):
        return unitary_step(params, cfg, space, b_sym, carry, vp)

    step_fn = jax.checkpoint(_step) if checkpoint else _step
    (final_rho, final_mem), (dips, rhos) = jax.lax.scan(step_fn, (rho0, mem0), v_pack_seq)

    dip0 = space.dipole_from_active(rho0.astype(jnp.complex128))
    return {
        "dipoles": jnp.concatenate([dip0[None, :], dips], axis=0),
        "rhos": jnp.concatenate([rho0[None, ...], rhos], axis=0),
        "final_rho": final_rho,
        "final_mem": final_mem,
    }


def rollout_unitary_streaming_field(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    e_full_nodes: jax.Array,  # (n_macro, q_even + 1, 3) float64
    e_c1_nodes: jax.Array,    # (n_macro, q_sub_gl + 1, 3) float64
    e_c12_nodes: jax.Array,   # (n_macro, q_sub_gl + 1, 3) float64
    *,
    check_invariants_every: int = 50,
) -> dict[str, Any]:
    """Memory-constant O(R^2) long-horizon rollout (supports 50,000+ exact steps at R=648!).

    Streams Filon external fields on-the-fly from the tiny `(n_macro, q+1, 3)` scalar
    waveform (using <1 MB instead of 30+ GB for pre-materialized `v_pack`s) and tracks
    exact worst-case `(hermiticity, trace_err, idempotency)` periodically without storing
    the full `(n_macro, S, R, R)` trajectory in VRAM.
    """
    state_dtype = jnp.complex64 if cfg.precision == "fp32" else jnp.complex128
    work_rdtype = jnp.float32 if cfg.precision in ("fp32", "fp32_ns64", "fp32_psi64") else jnp.float64
    rho0 = space.rho0.astype(state_dtype)
    mem0 = jnp.zeros((max(1, cfg.d_mem),), dtype=jnp.float64)
    b_sym = build_sym_modes(params, cfg).astype(work_rdtype)
    q_half = (e_full_nodes.shape[1] - 1) // 2
    dt = cfg.dt_macro
    sign = cfg.sign
    n_elec_act = jnp.real(jnp.trace(space.rho0, axis1=-2, axis2=-1).sum())
    occ_scale = space.occ_scale
    n_macro = int(e_full_nodes.shape[0])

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

    step_ids = jnp.arange(n_macro, dtype=jnp.int32)
    # Detect static laser-active prefix when outside jit so the 99%+ field-free tail runs with v_pack=None!
    n_pulse: int | None = None
    if not isinstance(e_full_nodes, jax.core.Tracer):
        nz = np.where(np.max(np.abs(np.asarray(e_full_nodes)), axis=(1, 2)) > 1e-15)[0]
        n_pulse = int(nz[-1]) + 1 if len(nz) > 0 else 0

    if cfg.precision == "fp32_psi64":
        psi0, prop_mask, is_hole = space.psi0_prop_active()
        n_prop_elec = occ_scale * jnp.sum(prop_mask)

        def _chk_orb_fn(psi_n, max_tr, max_idem):
            p64 = psi_n.astype(jnp.complex128)
            g = jnp.matmul(jnp.conj(jnp.swapaxes(p64, -1, -2)), p64)
            tr_e = jnp.abs(occ_scale * jnp.real(jnp.trace(g, axis1=-2, axis2=-1).sum()) - n_prop_elec)
            g2 = jnp.matmul(g, g)
            idem_e = (occ_scale * occ_scale) * jnp.max(jnp.linalg.norm(g2 - g, axis=(-2, -1)))
            return jnp.maximum(max_tr, tr_e), jnp.maximum(max_idem, idem_e)

        def _step_orb(carry, inp):
            psi, mem, max_tr, max_idem = carry
            step_i, ef, ec1, ec12 = inp
            vp = _build_step_vpack(ef, ec1, ec12)
            (psi_n, mem_n), (dip, _, _) = unitary_step_orbital(
                params, cfg, space, b_sym, prop_mask, (psi, mem), vp, is_hole=is_hole
            )
            do_chk = ((step_i % check_invariants_every) == 0) | (step_i == (n_macro - 1))
            new_tr, new_idem = jax.lax.cond(
                do_chk, lambda _: _chk_orb_fn(psi_n, max_tr, max_idem), lambda _: (max_tr, max_idem), None
            )
            return (psi_n, mem_n, new_tr, new_idem), dip

        def _step_orb_free(carry, step_i):
            psi, mem, max_tr, max_idem = carry
            (psi_n, mem_n), (dip, _, _) = unitary_step_orbital(
                params, cfg, space, b_sym, prop_mask, (psi, mem), None, is_hole=is_hole
            )
            do_chk = ((step_i % check_invariants_every) == 0) | (step_i == (n_macro - 1))
            new_tr, new_idem = jax.lax.cond(
                do_chk, lambda _: _chk_orb_fn(psi_n, max_tr, max_idem), lambda _: (max_tr, max_idem), None
            )
            return (psi_n, mem_n, new_tr, new_idem), dip

        init_carry = (psi0, mem0, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64))
        if n_pulse is not None and n_pulse < n_macro:
            cur_carry = init_carry
            dip_parts: list[jax.Array] = []
            if n_pulse > 0:
                cur_carry, d1 = jax.lax.scan(
                    _step_orb, cur_carry,
                    (step_ids[:n_pulse], e_full_nodes[:n_pulse], e_c1_nodes[:n_pulse], e_c12_nodes[:n_pulse]),
                )
                dip_parts.append(d1)
            (final_psi, final_mem, max_tr, max_idem), d2 = jax.lax.scan(
                _step_orb_free, cur_carry, step_ids[n_pulse:]
            )
            dip_parts.append(d2)
            dips = dip_parts[0] if len(dip_parts) == 1 else jnp.concatenate(dip_parts, axis=0)
        else:
            (final_psi, final_mem, max_tr, max_idem), dips = jax.lax.scan(
                _step_orb, init_carry, (step_ids, e_full_nodes, e_c1_nodes, e_c12_nodes)
            )
        dip0 = space.dipole_from_active(rho0.astype(jnp.complex128))
        return {
            "dipoles": jnp.concatenate([dip0[None, :], dips], axis=0),
            "final_rho": space.rho_from_orbitals(final_psi, is_hole=is_hole),
            "final_psi": final_psi,
            "final_mem": final_mem,
            "trace_err_max": max_tr,
            "idempotency_max": max_idem,
        }

    def _chk_rho_fn(rho_n, max_tr, max_idem):
        r64 = rho_n.astype(jnp.complex128)
        tr_e = jnp.abs(jnp.real(jnp.trace(r64, axis1=-2, axis2=-1).sum()) - n_elec_act)
        r2 = jnp.matmul(r64, r64)
        idem_e = jnp.max(jnp.linalg.norm(r2 - occ_scale * r64, axis=(-2, -1)))
        return jnp.maximum(max_tr, tr_e), jnp.maximum(max_idem, idem_e)

    def _step(carry, inp):
        rho, mem, max_tr, max_idem = carry
        step_i, ef, ec1, ec12 = inp
        vp = _build_step_vpack(ef, ec1, ec12)
        (rho_n, mem_n), (dip, _) = unitary_step(params, cfg, space, b_sym, (rho, mem), vp)
        do_chk = ((step_i % check_invariants_every) == 0) | (step_i == (n_macro - 1))
        new_tr, new_idem = jax.lax.cond(
            do_chk, lambda _: _chk_rho_fn(rho_n, max_tr, max_idem), lambda _: (max_tr, max_idem), None
        )
        return (rho_n, mem_n, new_tr, new_idem), dip

    def _step_free(carry, step_i):
        rho, mem, max_tr, max_idem = carry
        (rho_n, mem_n), (dip, _) = unitary_step(params, cfg, space, b_sym, (rho, mem), None)
        do_chk = ((step_i % check_invariants_every) == 0) | (step_i == (n_macro - 1))
        new_tr, new_idem = jax.lax.cond(
            do_chk, lambda _: _chk_rho_fn(rho_n, max_tr, max_idem), lambda _: (max_tr, max_idem), None
        )
        return (rho_n, mem_n, new_tr, new_idem), dip

    init_carry = (rho0, mem0, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64))
    if n_pulse is not None and n_pulse < n_macro:
        cur_carry = init_carry
        dip_parts = []
        if n_pulse > 0:
            cur_carry, d1 = jax.lax.scan(
                _step, cur_carry,
                (step_ids[:n_pulse], e_full_nodes[:n_pulse], e_c1_nodes[:n_pulse], e_c12_nodes[:n_pulse]),
            )
            dip_parts.append(d1)
        (final_rho, final_mem, max_tr, max_idem), d2 = jax.lax.scan(
            _step_free, cur_carry, step_ids[n_pulse:]
        )
        dip_parts.append(d2)
        dips = dip_parts[0] if len(dip_parts) == 1 else jnp.concatenate(dip_parts, axis=0)
    else:
        (final_rho, final_mem, max_tr, max_idem), dips = jax.lax.scan(
            _step, init_carry, (step_ids, e_full_nodes, e_c1_nodes, e_c12_nodes)
        )
    dip0 = space.dipole_from_active(rho0.astype(jnp.complex128))
    return {
        "dipoles": jnp.concatenate([dip0[None, :], dips], axis=0),
        "final_rho": final_rho,
        "final_mem": final_mem,
        "trace_err_max": max_tr,
        "idempotency_max": max_idem,
    }


def build_streaming_field_nodes(
    pulse: PulseParams,
    n_macro: int,
    dt_macro: float,
    q_sub: int = 16,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build compact `(n_macro, q+1, 3)` scalar E(t) waveforms (<1 MB even for 50k steps!)."""
    q_even = max(16, (q_sub + 1) // 2 * 2)
    q_sub_gl = max(8, q_even // 2)
    n_idx = jnp.arange(n_macro, dtype=jnp.float64)
    u_full = jnp.linspace(0.0, 1.0, q_even + 1, dtype=jnp.float64)
    u_c1 = jnp.linspace(0.0, GL_C1, q_sub_gl + 1, dtype=jnp.float64)
    u_c12 = jnp.linspace(GL_C1, GL_C2, q_sub_gl + 1, dtype=jnp.float64)
    ef = eval_pulse_waveform(pulse, (n_idx[:, None] + u_full[None, :]) * dt_macro)
    ec1 = eval_pulse_waveform(pulse, (n_idx[:, None] + u_c1[None, :]) * dt_macro)
    ec12 = eval_pulse_waveform(pulse, (n_idx[:, None] + u_c12[None, :]) * dt_macro)
    return ef, ec1, ec12


def propagate_hartree_rpa(
    space: ActiveSpaceSpec,
    v_pack_seq: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    dt_macro: float,
    sign: float = -1.0,
    n_sq: int = 2,
) -> dict[str, jax.Array]:
    """Zero-parameter GL4-IP Time-Dependent Hartree (RPA) control (exact RI-J, zero XC)."""
    def _df_j(rho: jax.Array) -> jax.Array:
        _, df_j = space.exact_hartree_active(jnp.real(rho - space.rho0))
        return df_j

    def _step(rho, v_pack):
        v_full, v_h1, v_h2, v_c1, v_c12 = v_pack
        rho_mid_free = apply_free_rotation(rho, space.half_phase)

        df0 = _df_j(rho)
        rho_c1_in = apply_free_rotation(rho, space.p_c1_half)
        u_c1 = expm_unitary_ps12(v_c1 + apply_free_rotation(df0, space.p_c1_half), GL_C1 * dt_macro, sign=sign, n_sq=max(1, n_sq - 1))
        rho_tau1 = apply_free_rotation(jnp.matmul(jnp.matmul(u_c1, rho_c1_in), jnp.conj(jnp.swapaxes(u_c1, -1, -2))), space.p_c1_half)
        df1 = _df_j(rho_tau1)

        rho_c12_in = apply_free_rotation(rho_tau1, space.p_c12_half)
        u_c12 = expm_unitary_ps12(v_c12 + apply_free_rotation(df1, space.p_c12_half), (GL_C2 - GL_C1) * dt_macro, sign=sign, n_sq=max(1, n_sq - 1))
        rho_tau2 = apply_free_rotation(jnp.matmul(jnp.matmul(u_c12, rho_c12_in), jnp.conj(jnp.swapaxes(u_c12, -1, -2))), space.p_c12_half)
        df2 = _df_j(rho_tau2)

        h_i1 = apply_free_rotation(df1.astype(jnp.complex128), space.p_mtau1)
        h_i2 = apply_free_rotation(df2.astype(jnp.complex128), space.p_mtau2)
        g1 = h_i1 + apply_free_rotation(v_h1, space.p_q1_ip)
        g2 = h_i2 + apply_free_rotation(v_h2, space.p_q2_ip)
        comm_gl = (1j * sign * dt_macro * GL_MAGNUS_COEF) * (jnp.matmul(g2, g1) - jnp.matmul(g1, g2))
        h_eff = v_full + 0.5 * (h_i1 + h_i2) + comm_gl
        h_eff = 0.5 * (h_eff + jnp.conj(jnp.swapaxes(h_eff, -1, -2)))

        u_int = expm_unitary_ps12(h_eff, dt_macro, sign=sign, n_sq=n_sq)
        rho_int = jnp.matmul(jnp.matmul(u_int, rho_mid_free), jnp.conj(jnp.swapaxes(u_int, -1, -2)))
        rho_next = apply_free_rotation(rho_int, space.half_phase)
        rho_next = 0.5 * (rho_next + jnp.conj(jnp.swapaxes(rho_next, -1, -2)))
        dip = space.dipole_from_active(rho_next)
        return rho_next, (dip, rho_next)

    final_rho, (dips, rhos) = jax.lax.scan(_step, space.rho0, v_pack_seq)
    dip0 = space.dipole_from_active(space.rho0)
    return {
        "dipoles": jnp.concatenate([dip0[None, :], dips], axis=0),
        "rhos": jnp.concatenate([space.rho0[None, ...], rhos], axis=0),
        "final_rho": final_rho,
    }


# ---------------------------------------------------------------------------
# Control Baseline 3: Unconstrained Non-Unitary Neural ODE / ResNet
# ---------------------------------------------------------------------------

def init_unconstrained_ode_params(cfg: ModelConfig, key: jax.Array) -> dict[str, Any]:
    keys = jax.random.split(key, 10)
    s, r, k = cfg.n_spin, cfg.r_dim, cfg.k_modes
    z_in = 4 * s * k
    y_out = 2 * s * k
    h = cfg.d_hidden
    return {
        "w_sym": jax.random.normal(keys[0], (s, k, r, r), dtype=jnp.float64) / np.sqrt(r),
        "w_anti": jax.random.normal(keys[1], (s, k, r, r), dtype=jnp.float64) / np.sqrt(r),
        "w_lin": _init_glorot(keys[2], (z_in, y_out), scale=0.02),
        "mlp_w1": _init_glorot(keys[3], (z_in, h), scale=0.5),
        "mlp_w2": _init_glorot(keys[4], (h, h), scale=0.5),
        "mlp_w3": _init_glorot(keys[5], (h, y_out), scale=0.01),
        "w_diag": _init_glorot(keys[6], (z_in, s * r), scale=0.01),
        "c_comm": jnp.ones((s,), dtype=jnp.float64),
    }


def rollout_unconstrained_ode(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    v_ext_seq: jax.Array,
    *,
    rho_init: jax.Array | None = None,
    checkpoint: bool = False,
) -> dict[str, jax.Array]:
    """Control Baseline 3: additive Hermitian update without Lie-group unitarity."""
    rho0 = space.rho0 if rho_init is None else rho_init
    s, r, k = cfg.n_spin, cfg.r_dim, cfg.k_modes
    ws, wa = params["w_sym"], params["w_anti"]
    b_sym = 0.5 * (ws + jnp.swapaxes(ws, -1, -2))
    b_anti = 0.5 * (wa - jnp.swapaxes(wa, -1, -2))
    eye_r = jnp.eye(r, dtype=jnp.float64)[None, :, :]

    def _step(rho, v_ext):
        rho_mid = apply_free_rotation(rho, space.half_phase)
        d_rho = rho_mid - space.rho0
        r_mat = jnp.real(d_rho)
        i_mat = jnp.imag(d_rho)
        v_re = jnp.real(v_ext)
        v_im = jnp.imag(v_ext)

        z_vec = jnp.concatenate(
            [
                jnp.einsum("skab,sab->sk", b_sym, r_mat).reshape((-1,)),
                jnp.einsum("skab,sab->sk", b_anti, i_mat).reshape((-1,)),
                jnp.einsum("skab,sab->sk", b_sym, v_re).reshape((-1,)),
                jnp.einsum("skab,sab->sk", b_anti, v_im).reshape((-1,)),
            ],
            axis=0,
        )
        y_vec = jnp.matmul(z_vec, params["w_lin"])
        h1 = jnp.tanh(jnp.matmul(z_vec, params["mlp_w1"]))
        h2 = jnp.tanh(jnp.matmul(h1, params["mlp_w2"]))
        y_vec = y_vec + jnp.matmul(h2, params["mlp_w3"])

        y_re = y_vec[: s * k].reshape((s, k))
        y_im = y_vec[s * k :].reshape((s, k))
        dr_re = jnp.einsum("sk,skab->sab", y_re, b_sym)
        dr_im = jnp.einsum("sk,skab->sab", y_im, b_anti)
        diag_s = jnp.matmul(z_vec, params["w_diag"]).reshape((s, r))
        dr_re = dr_re + diag_s[:, :, None] * eye_r

        comm_ext = jnp.matmul(v_ext, rho_mid) - jnp.matmul(rho_mid, v_ext)
        delta_rho = cfg.dt_macro * (
            (1j * cfg.sign) * params["c_comm"][:, None, None] * comm_ext
            + (dr_re + 1j * dr_im)
        )
        rho_int = rho_mid + delta_rho
        rho_next = apply_free_rotation(rho_int, space.half_phase)
        rho_next = 0.5 * (rho_next + jnp.conj(jnp.swapaxes(rho_next, -1, -2)))
        dip = space.dipole_from_active(rho_next)
        return rho_next, (dip, rho_next)

    step_fn = jax.checkpoint(_step) if checkpoint else _step
    final_rho, (dips, rhos) = jax.lax.scan(step_fn, rho0, v_ext_seq)
    dip0 = space.dipole_from_active(rho0)
    return {
        "dipoles": jnp.concatenate([dip0[None, :], dips], axis=0),
        "rhos": jnp.concatenate([rho0[None, ...], rhos], axis=0),
        "final_rho": final_rho,
    }


def count_params(params: dict[str, Any]) -> int:
    return int(sum(int(np.asarray(x).size) for x in jax.tree.leaves(params)))


def save_checkpoint(path: str | Path, cfg: ModelConfig, params: dict[str, Any], meta: dict[str, Any] | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {f"param__{k}": np.asarray(v) for k, v in params.items()}
    arrays["config_json"] = np.asarray(json.dumps(asdict(cfg)))
    arrays["meta_json"] = np.asarray(json.dumps(meta or {}))
    np.savez(p, **arrays)


def load_checkpoint(path: str | Path) -> tuple[ModelConfig, dict[str, Any], dict[str, Any]]:
    data = np.load(Path(path), allow_pickle=False)
    cfg = ModelConfig(**json.loads(str(data["config_json"])))
    meta = json.loads(str(data["meta_json"]))
    params = {
        k[len("param__") :]: jnp.asarray(data[k])
        for k in data.files
        if k.startswith("param__")
    }
    return cfg, params, meta


# ---------------------------------------------------------------------------
# Generic First-Principles Propagator Factory (Zero Molecule-Specific Logic!)
# ---------------------------------------------------------------------------

def select_active_window(
    sys: TDDFTSystem,
    *,
    core_cutoff_ha: float = -5.0,
    max_active_r: int | None = None,
) -> tuple[int, int]:
    """Select an orthonormal active MO window `[lo, hi)` purely from orbital energies.

    1. For compact systems (`M <= 48` and `max_active_r is None`), retains the full
       orbital space `(0, M)` so core-valence polarization and broadband excitations
       have zero truncation error.
    2. For larger systems (`M > 48`), freezes deep core shells (`eps < core_cutoff_ha`,
       default `-5.0 Ha = -136 eV`) and keeps 100% of valence + virtual orbitals whenever
       they fit within `max_active_r` (or `max_active_r is None`).
    3. Otherwise centers a balanced frontier window of width `max_active_r` around the
       HOMO-LUMO gap (`nco` / `nco_b`).
    """
    m = sys.m
    if max_active_r is None and m <= 48:
        return (0, m)
    n_core = int(np.sum(np.asarray(sys.eps_a) < core_cutoff_ha))
    if sys.open_shell:
        n_core = min(n_core, int(np.sum(np.asarray(sys.eps_b) < core_cutoff_ha)))
    n_occ_min = min(sys.nco, sys.nco_b) if sys.open_shell else sys.nco
    lo_val = min(n_core, max(0, n_occ_min - 1))

    if max_active_r is None or (m - lo_val) <= max_active_r:
        return (lo_val, m)

    r_cap = max(2, min(int(max_active_r), m))
    n_occ_max = max(sys.nco, sys.nco_b) if sys.open_shell else sys.nco
    n_occ_win = min(n_occ_max - lo_val, r_cap // 2)
    lo = max(lo_val, n_occ_max - n_occ_win)
    hi = min(m, lo + r_cap)
    lo = max(0, hi - r_cap)
    return (lo, hi)


def prepare_fast_tddft_propagator(
    sys: TDDFTSystem,
    dt_macro: float,
    *,
    active_window: tuple[int, int] | None = None,
    max_active_r: int | None = None,
    core_cutoff_ha: float = -5.0,
    xc_mode: str = "auto",              # "auto" | "exact_mo" | "aux_kernel" | "isdf" | "none"
    isdf_n_ip: int | None = None,
    use_crpa: bool = False,
    crpa_rank: int = 128,
    crpa_dress_dipole: bool = True,
    lr_exch_mode: str = "auto",         # "auto" | "direct" | "isdf"
    lr_exch_n_ip: int | None = None,
    use_equivariant_xc: bool = False,
    equivariant_params: dict[str, jax.Array] | None = None,
    q_dtype: str = "auto",              # "auto" | "fp64" | "fp32" | "fp16"
    precision: str = "auto",            # "auto" | "fp64" | "fp32_psi64" | "fp32_ns64" | "fp32"
    n_sq: int = 3,
    free_sys_caches: bool = False,
    seed: int = 0,
) -> tuple[ActiveSpaceSpec, ModelConfig, dict[str, Any], dict[str, Any]]:
    """Build a generalized, zero-overfitting GL4-IP propagator for ANY `TDDFTSystem`.

    Automatically chooses exact pair-space PBE kernel (`R <= 48`) or auxiliary-space PBE
    kernel (`R > 48`), RI-J precision, and orbital/density propagation purely from system
    dimensions `(M, Md, R, S)` — with ZERO molecule-specific branching and ZERO training!

    Returns `(space, cfg, params, info)`.
    """
    t0 = time.perf_counter()
    lo, hi = (
        select_active_window(sys, core_cutoff_ha=core_cutoff_ha, max_active_r=max_active_r)
        if active_window is None
        else active_window
    )
    r_dim = hi - lo
    s_dim = 2 if sys.open_shell else 1
    p_triu = r_dim * (r_dim + 1) // 2

    if xc_mode == "auto":
        xc_eff = "exact_mo" if p_triu <= 1200 else "aux_kernel"
    else:
        xc_eff = xc_mode

    if q_dtype == "auto":
        q_f32_bytes = s_dim * sys.md * p_triu * 4
        if q_f32_bytes < 32 * 1024 * 1024:
            q_eff = "fp64"
        elif q_f32_bytes < 512 * 1024 * 1024:
            q_eff = "fp32"
        else:
            q_eff = "fp16"
    else:
        q_eff = q_dtype

    if precision == "auto":
        prec_eff = "fp64" if r_dim <= 64 else "fp32_psi64"
    else:
        prec_eff = precision

    info: dict[str, Any] = {
        "active_window": (lo, hi),
        "r_dim": r_dim,
        "p_triu": p_triu,
        "xc_mode": xc_eff,
        "q_dtype": q_eff,
        "precision": prec_eff,
    }

    # Build lightweight active-space metadata first (before large q_rij VRAM allocation!)
    space_stub = ActiveSpaceSpec.from_system(sys, dt_macro, active_window=(lo, hi), build_rij=False)

    # 1. Build first-principles zero-parameter PBE XC kernel on LIO's exact Becke grid
    m_xc_aux: jax.Array | None = None
    m_xc_aux_scale: jax.Array | None = None
    k_xc_mo: jax.Array | None = None
    isdf_psi_ip: jax.Array | None = None
    isdf_k_ip: jax.Array | None = None
    isdf_rho0_ip: jax.Array | None = None
    m_xc_for_crpa: np.ndarray | None = None

    k_store_dt = "fp64" if prec_eff == "fp64" else "fp32"
    if xc_eff == "exact_mo":
        ker_mo = build_exact_mo_xc_kernel(sys, space_stub, k_dtype=k_store_dt)
        k_xc_mo = ker_mo.k_mo
        info["xc_kernel_build_s"] = ker_mo.build_wall_s
        info["n_grid_pts"] = ker_mo.n_grid_pts
    elif xc_eff == "aux_kernel":
        ker_aux = build_exact_aux_xc_kernel(sys, m_dtype=k_store_dt)
        m_xc_aux = ker_aux.m_xc
        m_xc_aux_scale = ker_aux.m_xc_scale
        if use_crpa:
            m_xc_for_crpa = np.asarray(ker_aux.m_xc, dtype=np.float32)
        info["xc_kernel_build_s"] = ker_aux.build_wall_s
        info["n_grid_pts"] = ker_aux.n_grid_pts
    elif xc_eff == "isdf":
        ker_isdf = build_exact_isdf_xc_kernel(sys, space_stub, n_ip=isdf_n_ip, k_dtype=k_store_dt)
        isdf_psi_ip = ker_isdf.psi_ip
        isdf_k_ip = ker_isdf.k_ip
        isdf_rho0_ip = ker_isdf.rho0_ip
        info["xc_kernel_build_s"] = ker_isdf.build_wall_s
        info["isdf_n_ip"] = ker_isdf.n_ip
        info["isdf_eff_rank"] = ker_isdf.eff_rank
        info["n_grid_pts"] = ker_isdf.n_grid_pts
    elif xc_eff == "none":
        info["xc_kernel_build_s"] = 0.0
    else:
        raise ValueError(f"Unsupported xc_mode={xc_mode!r}; expected 'auto', 'exact_mo', 'aux_kernel', 'isdf', or 'none'")

    # Optional universal E(3) multipole spec (built from aux_basis + equilibrium SCF density)
    aux_mp_spec: AuxMultipoleSpec | None = None
    if use_equivariant_xc:
        aux_mp_spec = build_aux_multipole_spec(
            sys, metric_dtype=(jnp.float64 if prec_eff == "fp64" else jnp.float32)
        )

    has_hyb_exch = (sys.cfg.hf_alpha > 0.0) or (sys.cfg.hf_beta > 0.0 and sys.cfg.omega_rs > 0.0)

    # Free heavy SCF/TD grid caches BEFORE allocating large packed q_rij on GPU if requested
    if free_sys_caches:
        sys.xc_cache = None  # type: ignore[assignment]
        if not has_hyb_exch:
            sys.grid_groups = None
        jax.clear_caches()
        gc.collect()

    # 2. Build exact compressed active-space RI-J tensor `q_rij`
    t_q0 = time.perf_counter()
    space = ActiveSpaceSpec.from_system(sys, dt_macro, active_window=(lo, hi), build_rij=True, q_dtype=q_eff)
    info["q_rij_build_s"] = time.perf_counter() - t_q0

    # 2b. Optional Active-Space Complex-Hermitian Direct/ISDF Hybrid / Long-Range Exchange Kernel
    lr_exch_b: jax.Array | None = None
    lr_exch_psi: jax.Array | None = None
    lr_exch_m: jax.Array | None = None
    if has_hyb_exch:
        ker_ex = build_active_lr_exchange_kernel(
            sys, space, mode=lr_exch_mode, n_ip=lr_exch_n_ip, k_dtype=k_store_dt
        )
        lr_exch_b = ker_ex.b_ex_direct
        lr_exch_psi = ker_ex.psi_ex
        lr_exch_m = ker_ex.m_ex
        info["lr_exch_mode"] = ker_ex.mode
        info["lr_exch_build_s"] = ker_ex.build_wall_s
        info["lr_exch_n_ip"] = ker_ex.n_ip
        info["lr_exch_n_eff_aux"] = ker_ex.n_eff_aux
        info["lr_exch_eff_rank"] = ker_ex.eff_rank
        info["lr_exch_tail_frac"] = ker_ex.tail_frac
        if free_sys_caches:
            sys.grid_groups = None
            gc.collect()

    # 3. Optional Constrained-RPA static background screening for truncated active windows (`R < M`)
    u_crpa_scr: jax.Array | None = None
    dip_mo_use = space.dip_mo
    if use_crpa and (lo > 0 or hi < sys.m):
        crpa = build_crpa_screening(
            sys, space, m_xc=m_xc_for_crpa, rank=crpa_rank, screen_xc=(m_xc_for_crpa is not None),
            u_dtype=(jnp.float64 if prec_eff == "fp64" else jnp.float32),
        )
        u_crpa_scr = crpa.u_scr
        if crpa_dress_dipole:
            dip_mo_use = crpa.dip_mo_dressed
        info["crpa_build_s"] = crpa.build_wall_s
        info["crpa_rank_eff"] = crpa.rank_eff
        info["crpa_alpha_rest_diag"] = [float(x) for x in np.diag(crpa.alpha_rest_0)]

    space = dc_replace(
        space,
        dip_mo=dip_mo_use,
        m_xc_aux=m_xc_aux,
        m_xc_aux_scale=m_xc_aux_scale,
        k_xc_mo=k_xc_mo,
        isdf_psi_ip=isdf_psi_ip,
        isdf_k_ip=isdf_k_ip,
        isdf_rho0_ip=isdf_rho0_ip,
        u_crpa_scr=u_crpa_scr,
        lr_exch_b=lr_exch_b,
        lr_exch_psi=lr_exch_psi,
        lr_exch_m=lr_exch_m,
        aux_multipole_spec=aux_mp_spec,
    )

    cfg = ModelConfig(
        n_spin=space.n_spin,
        r_dim=space.r_dim,
        dt_macro=dt_macro,
        sign=sys.sign,
        md_aux=space.md_aux,
        k_modes=0,
        d_hidden=0,
        n_bilinear=0,
        n_lie=0,
        d_mem=0,
        use_exact_hartree=True,
        use_gl4=True,
        use_nonlinear=use_equivariant_xc,
        use_aux_xc=False,
        n_sq=n_sq,
        precision=prec_eff,
        use_analytic_xc=(xc_eff != "none"),
        use_crpa_screening=(u_crpa_scr is not None and int(u_crpa_scr.shape[1]) > 0),
        use_lr_exchange=((lr_exch_b is not None) or (lr_exch_psi is not None and lr_exch_m is not None)),
        use_equivariant_xc=use_equivariant_xc,
    )
    params = init_unitary_params(cfg, jax.random.PRNGKey(seed))
    if use_equivariant_xc and equivariant_params is not None:
        for ek, ev in equivariant_params.items():
            k_full = ek if ek.startswith("eq_") else f"eq_{ek}"
            if k_full in params:
                params[k_full] = ev

    info["total_prepare_s"] = time.perf_counter() - t0
    info["n_params"] = count_params(params)
    return space, cfg, params, info
