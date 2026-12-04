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

from dataclasses import asdict, dataclass, replace as dc_replace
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

from ..constants import CARTESIAN_POWERS, PI5
from ..integrals import _TUV_LIST_BY_L, _comp_axial_scales, hermite_r_3d
from ..properties import DEBYE_LIO

from .equivariant_xc import (
    AuxMultipoleSpec,
    EquivariantXCConfig,
    build_aux_multipole_spec,
    eval_equivariant_xc_potential_c,
    init_equivariant_xc_params,
)
from .kernels import (
    apply_aux_xc_kernel,
    apply_crpa_screening_correction,
    apply_exact_mo_xc_kernel,
    apply_isdf_xc_kernel,
    build_crpa_screening,
    build_exact_aux_xc_kernel,
    build_exact_isdf_xc_kernel,
    build_exact_mo_xc_kernel,
)
from .physics import (
    PulseParams,
    TDDFTSystem,
    apply_free_rotation,
    compute_filon_field_matrix,
    eval_pulse_waveform,
    expm_orbital_action,
    expm_unitary_pade6,
    expm_unitary_ps12,
    unitary_newton_schulz_polish,
)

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
    tuv_list = _TUV_LIST_BY_L[l_ab_max]
    scales_d = _comp_axial_scales(2, normalize)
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
) -> jax.Array:
    """Build exact orthonormalized active-space RI-J packed upper-triangle tensor `(S, Md, R*(R+1)//2)`."""
    m = sys.m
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
        return jnp.asarray(np.stack(q_spins_d, axis=0), dtype=jnp.float32 if q_dtype == np.float32 else jnp.float64)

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

    return jnp.asarray(np.stack(q_spins, axis=0), dtype=jnp.float32 if q_dtype == np.float32 else jnp.float64)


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
    q_rij_scale: jax.Array | None = None  # optional (S, Md) float32 per-row scale when q_rij is float16
    # First-principles zero-parameter XC kernels, cRPA screening & universal E(3) multipole spec
    m_xc_aux: jax.Array | None = None            # (S, S, Md, Md) exact auxiliary-space PBE kernel M_xc
    m_xc_aux_scale: jax.Array | None = None      # optional (S, S, Md) float32 per-row scale for fp16 m_xc_aux
    k_xc_mo: jax.Array | None = None             # (S, S, P_triu, P_triu) exact pair-space PBE kernel (R <= 48)
    isdf_psi_ip: jax.Array | None = None         # (S, N_ip, R) optional ISDF active MO basis
    isdf_k_ip: jax.Array | None = None           # (S, S, N_ip, N_ip) optional ISDF PBE kernel
    isdf_rho0_ip: jax.Array | None = None        # (S, N_ip) optional ISDF ground-state density
    u_crpa_scr: jax.Array | None = None          # (S*Md, K_scr) symmetric cRPA Woodbury screening factor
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
    ) -> "ActiveSpaceSpec":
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

        tau1 = (GL_C1 - 0.5) * dt_macro
        tau2 = (GL_C2 - 0.5) * dt_macro
        hx = 0.5 * omega_mat * dt_macro
        small = jnp.abs(hx) < 1e-4
        hx_safe = jnp.where(small, 1.0, hx)
        sinc_half = jnp.where(small, 1.0 - hx * hx / 6.0, jnp.sin(hx_safe) / hx_safe)

        q_mode = q_dtype if q_dtype is not None else ("fp32" if q_float32 else "fp64")
        q_rij_scale: jax.Array | None = None
        if build_rij:
            if q_mode == "fp16":
                q_f32 = np.asarray(_build_active_q_rij(sys, lo, hi, q_dtype=np.float32), dtype=np.float32)
                row_scale = np.maximum(np.max(np.abs(q_f32), axis=-1), 1e-12) / np.float32(32768.0)
                q_f16 = np.clip(q_f32 / row_scale[:, :, None], -65504.0, 65504.0).astype(np.float16)
                q_rij = jnp.asarray(q_f16, dtype=jnp.float16)
                q_rij_scale = jnp.asarray(row_scale, dtype=jnp.float32)
            elif q_mode == "fp32":
                q_rij = _build_active_q_rij(sys, lo, hi, q_dtype=np.float32)
            elif q_mode == "fp64":
                q_rij = _build_active_q_rij(sys, lo, hi, q_dtype=np.float64)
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
            q_rij_scale=q_rij_scale,
        )

    def with_dt(self, dt_macro: float, sign: float) -> "ActiveSpaceSpec":
        """Return a shallow copy with phase matrices recomputed for a NEW `dt_macro` (zero-shot!)."""
        def _ph(tau: float) -> jax.Array:
            return jnp.exp((1j * sign) * self.omega_mat * tau)

        tau1 = (GL_C1 - 0.5) * dt_macro
        tau2 = (GL_C2 - 0.5) * dt_macro
        hx = 0.5 * self.omega_mat * dt_macro
        small = jnp.abs(hx) < 1e-4
        hx_safe = jnp.where(small, 1.0, hx)
        sinc_half = jnp.where(small, 1.0 - hx * hx / 6.0, jnp.sin(hx_safe) / hx_safe)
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
        d_rho = jnp.real(rho_act - self.rho0)
        d_uel = jnp.einsum("sdab,sab->d", self.dip_mo, d_rho)
        return self.dip0_debye - self.dip_factor * d_uel * DEBYE_LIO

    def dipole_from_active_real(self, rho_re: jax.Array) -> jax.Array:
        d_rho = rho_re - jnp.real(self.rho0)
        d_uel = jnp.einsum("sdab,sab->d", self.dip_mo, d_rho)
        return self.dip0_debye - self.dip_factor * d_uel * DEBYE_LIO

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

    def orbitals_from_active_rho(self, rho_act: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Extract orthonormal active orbitals `(psi, occ_mask)` from a pure-state density matrix."""
        r = self.r_dim
        n_a = max(0, min(self.hi, self.nco_a) - self.lo)
        n_b = max(0, min(self.hi, self.nco_b) - self.lo) if self.open_shell else n_a
        n_occ = max(1, max(n_a, n_b))
        counts = [n_a, n_b] if self.open_shell else [n_a]
        rho_h = 0.5 * (rho_act + jnp.conj(jnp.swapaxes(rho_act, -1, -2)))
        _, evecs = jnp.linalg.eigh(rho_h)  # ascending eigenvalues; top n_s columns are occupied
        psi_list = []
        mask_list = []
        for s_idx, n_s in enumerate(counts):
            if n_s > 0:
                cols = evecs[s_idx, :, r - n_s :]  # (R, n_s)
                if n_s < n_occ:
                    pad = jnp.zeros((r, n_occ - n_s), dtype=evecs.dtype)
                    cols = jnp.concatenate([cols, pad], axis=-1)
            else:
                cols = jnp.zeros((r, n_occ), dtype=evecs.dtype)
            m_s = (jnp.arange(n_occ) < n_s).astype(jnp.float64)
            psi_list.append(cols)
            mask_list.append(m_s)
        return jnp.stack(psi_list, axis=0), jnp.stack(mask_list, axis=0)

    def orbital_phase(self, tau: float, sign: float) -> jax.Array:
        """1D orbital free-rotation phase `exp(i * sign * eps * tau)` of shape `(S, R)`."""
        return jnp.exp((1j * sign) * self.eps * tau)

    def rho_from_orbitals(self, psi: jax.Array) -> jax.Array:
        """Reconstruct full complex density `occ_scale * (psi @ psi^H)` `(S, R, R)`."""
        scale = jnp.asarray(self.occ_scale, dtype=jnp.real(psi).dtype)
        return scale * jnp.matmul(psi, jnp.conj(jnp.swapaxes(psi, -1, -2)))

    def rho_real_from_orbitals(self, psi: jax.Array) -> jax.Array:
        """Exact real density `Re(occ_scale * psi @ psi^H)` via one real GEMM `(S, R, 2*N_occ)`."""
        ab = jnp.concatenate([jnp.real(psi), jnp.imag(psi)], axis=-1)
        scale = jnp.asarray(self.occ_scale, dtype=ab.dtype)
        return scale * jnp.matmul(ab, jnp.swapaxes(ab, -1, -2))

    def project_rij(self, r_mat: jax.Array) -> jax.Array:
        """Project symmetric `(S, R, R)` matrix into auxiliary density vector `c` `(S, Md)` (packed BLAS-2)."""
        qd = self.q_rij.dtype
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
        """Lift auxiliary vector `coeff` `(S, Md)` to exact symmetric `(S, R, R)` matrix (packed BLAS-2)."""
        qd = self.q_rij.dtype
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


def _build_sym_modes(params: dict[str, Any], cfg: ModelConfig) -> jax.Array:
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
    r_mat: jax.Array,     # (S, R, R) real symmetric Re(rho - rho0)
    mem: jax.Array | None = None,
    *,
    include_hartree: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate strictly real-symmetric, timestep-agnostic Neural XC potential `Delta V_xc^theta(R)`
    (optionally fused in a single `q_rij` pass with exact Dunlap RI-J Hartree `Delta F_J`).

    Returns `(dv_out (S, R, R), z_vec (S*K,))` in `r_mat.dtype` (`float32` or `float64`).
    Strictly zero at equilibrium `r_mat == 0` (and `mem == 0`).
    """
    s, r, k = cfg.n_spin, cfg.r_dim, cfg.k_modes
    wd = r_mat.dtype

    # 1. MO-mode channel (when k_modes > 0)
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
        z_vec = jnp.zeros((0,), dtype=wd)
        dv_xc = jnp.zeros((s, r, r), dtype=wd)

    # 2. Fused single-pass auxiliary-density Hartree + Analytical M_xc + cRPA + Equivariant/Legacy XC
    has_aux_mxc = cfg.use_analytic_xc and (space.m_xc_aux is not None)
    has_crpa = cfg.use_crpa_screening and (space.u_crpa_scr is not None)
    has_eq_xc = cfg.use_equivariant_xc and (space.aux_multipole_spec is not None)
    need_aux_pass = (
        include_hartree or cfg.use_aux_xc or has_aux_mxc or has_crpa or has_eq_xc
    ) and (cfg.md_aux > 0)

    if need_aux_pass:
        c_per_spin = space.project_rij(r_mat)  # (S, Md)
        dc_total = jnp.zeros_like(c_per_spin)
        if include_hartree:
            dc_total = dc_total + jnp.sum(c_per_spin, axis=0, keepdims=True)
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


def eval_total_dhxc(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    b_sym: jax.Array,
    rho: jax.Array,
    mem: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate total real-symmetric `Delta F_Hxc(rho) = [Delta F_J] + Delta V_xc^theta(Re Delta rho)`."""
    work_rdtype = jnp.float32 if cfg.precision in ("fp32", "fp32_ns64", "fp32_psi64") else jnp.float64
    r_mat = jnp.real(rho - space.rho0.astype(rho.dtype)).astype(work_rdtype)
    return eval_neural_xc_potential(
        params, cfg, space, b_sym, r_mat, mem=mem, include_hartree=cfg.use_exact_hartree
    )


def unitary_step(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    b_sym: jax.Array,
    carry: tuple[jax.Array, jax.Array],
    v_pack: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None,
    *,
    h_extra: jax.Array | None = None,
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Single macro-step of `GL4UnitaryNeuralTDDFT` (supports `fp64`, `fp32`, and `fp32_ns64`).

    Passing `v_pack=None` executes the exact field-free (`E(t) = 0`) fast path with zero
    external-field allocations or rotations. Optional `h_extra` `(S, R, R)` adds a Hermitian
    Schrodinger-picture perturbation (e.g., Ehrenfest vibronic coupling `sum Q_k G_k + i*sign*sum P_k D_k`).
    """
    rho, mem = carry
    dt = cfg.dt_macro
    sign = cfg.sign
    use_f32_work = cfg.precision in ("fp32", "fp32_ns64")
    cdtype_w = jnp.complex64 if use_f32_work else jnp.complex128
    rdtype_w = jnp.float32 if use_f32_work else jnp.float64

    rho_w = rho.astype(cdtype_w)
    if v_pack is not None:
        v_full, v_h1, v_h2, v_c1, v_c12 = v_pack
        vf_w = v_full.astype(cdtype_w)
        vh1_w = v_h1.astype(cdtype_w)
        vh2_w = v_h2.astype(cdtype_w)
        vc1_w = v_c1.astype(cdtype_w)
        vc12_w = v_c12.astype(cdtype_w)
    else:
        vf_w = vh1_w = vh2_w = vc1_w = vc12_w = None

    # Exact Filon interaction-picture sinc averaging for constant-over-step h_extra:
    # eliminates core-valence aliasing even for -101 Ha Cl 1s / -260 Ha Fe 1s at large dt!
    if h_extra is not None:
        h_ex_w = h_extra.astype(cdtype_w)
        om = (space.eps[:, :, None] - space.eps[:, None, :]).astype(rdtype_w)
        inv_2pi = jnp.asarray(1.0 / (2.0 * math.pi), dtype=rdtype_w)
        s_full = jnp.sinc(om * (jnp.asarray(dt, dtype=rdtype_w) * inv_2pi))
        s_half = jnp.sinc(om * (jnp.asarray(0.5 * dt, dtype=rdtype_w) * inv_2pi))
        s_c1 = jnp.sinc(om * (jnp.asarray(GL_C1 * dt, dtype=rdtype_w) * inv_2pi))
        s_c12 = jnp.sinc(om * (jnp.asarray((GL_C2 - GL_C1) * dt, dtype=rdtype_w) * inv_2pi))
        hx_f = h_ex_w * s_full
        hx_h = h_ex_w * s_half
        hx_c1 = h_ex_w * s_c1
        hx_c12 = h_ex_w * s_c12
        vf_w = hx_f if vf_w is None else (vf_w + hx_f)
        vh1_w = hx_h if vh1_w is None else (vh1_w + hx_h)
        vh2_w = hx_h if vh2_w is None else (vh2_w + hx_h)
        vc1_w = hx_c1 if vc1_w is None else (vc1_w + hx_c1)
        vc12_w = hx_c12 if vc12_w is None else (vc12_w + hx_c12)

    p_half_w = space.half_phase.astype(cdtype_w)
    p_c1_w = space.p_c1_half.astype(cdtype_w)
    p_c12_w = space.p_c12_half.astype(cdtype_w)
    p_mt1_w = space.p_mtau1.astype(cdtype_w)
    p_mt2_w = space.p_mtau2.astype(cdtype_w)
    p_q1_w = space.p_q1_ip.astype(cdtype_w)
    p_q2_w = space.p_q2_ip.astype(cdtype_w)

    rho_mid_free_w = apply_free_rotation(rho_w, p_half_w)

    if cfg.use_gl4:
        df0, z0 = eval_total_dhxc(params, cfg, space, b_sym, rho_w, mem=mem)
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
        comm_gl = jnp.asarray(1j * sign * dt * GL_MAGNUS_COEF, dtype=cdtype_w) * (
            jnp.matmul(g2, g1) - jnp.matmul(g1, g2)
        )
        h1 = jnp.asarray(0.5, dtype=rdtype_w) * (h_i1 + h_i2) + params["gl_comm_scale"].astype(rdtype_w)[:, None, None] * comm_gl
        if vf_w is not None:
            h1 = vf_w + h1
        z_mem = jnp.asarray(0.5, dtype=rdtype_w) * (z1 + z2)
    else:
        df0, z0 = eval_total_dhxc(params, cfg, space, b_sym, rho_mid_free_w, mem=mem)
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
    """Single Newton-Schulz polar orthonormalization on rank-N_occ orbitals `(S, R, N_occ)`.

    Refines `psi^H psi = diag(occ_mask) + O(eps)` to `diag(occ_mask) + O(eps^2)` (~1e-13 in
    FP64) in `O(R * N_occ^2)` FLOPs — ~100x cheaper than full `R x R` unitary polishing.
    """
    cdtype = jnp.complex128 if to_fp64 else jnp.complex64
    rdtype = jnp.float64 if to_fp64 else jnp.float32
    p = psi.astype(cdtype)
    m = occ_mask.astype(rdtype)
    n_occ = p.shape[-1]
    eye_n = jnp.eye(n_occ, dtype=cdtype)[None, :, :]
    g = jnp.matmul(jnp.conj(jnp.swapaxes(p, -1, -2)), p)
    g_pad = g + (jnp.asarray(1.0, dtype=rdtype) - m)[:, :, None] * eye_n
    p_orth = jnp.asarray(0.5, dtype=rdtype) * jnp.matmul(
        p, jnp.asarray(3.0, dtype=rdtype) * eye_n - g_pad
    )
    return p_orth * m[:, None, :]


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
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    """Single GL4-IP macro-step propagating rank-N_occ Slater orbitals `psi (S, R, N_occ)`.

    Mathematically equivalent to `unitary_step` on pure Kohn-Sham states `rho = c_occ psi psi^H`
    while replacing 4 full `R x R` FP64 `zgemm`s (`4 R^3`) with skinny `(R, N_occ)` orbital
    products + `N_occ x N_occ` FP64 Newton-Schulz orthonormalization (~13x fewer FP64 FLOPs
    on Heme/GFP77, preserving trace & idempotency to ~1e-13). Optional `h_extra` `(S, R, R)`
    adds a Hermitian Schrodinger-picture perturbation (e.g., Ehrenfest vibronic coupling).
    """
    psi, mem = carry
    dt = cfg.dt_macro
    sign = cfg.sign
    use_f32_work = cfg.precision in ("fp32", "fp32_ns64", "fp32_psi64")
    cdtype_w = jnp.complex64 if use_f32_work else jnp.complex128
    rdtype_w = jnp.float32 if use_f32_work else jnp.float64

    psi_w = psi.astype(cdtype_w)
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
        h_ex_w = h_extra.astype(cdtype_w)
        om = (space.eps[:, :, None] - space.eps[:, None, :]).astype(rdtype_w)
        inv_2pi = jnp.asarray(1.0 / (2.0 * math.pi), dtype=rdtype_w)
        s_full = jnp.sinc(om * (jnp.asarray(dt, dtype=rdtype_w) * inv_2pi))
        s_half = jnp.sinc(om * (jnp.asarray(0.5 * dt, dtype=rdtype_w) * inv_2pi))
        s_c1 = jnp.sinc(om * (jnp.asarray(GL_C1 * dt, dtype=rdtype_w) * inv_2pi))
        s_c12 = jnp.sinc(om * (jnp.asarray((GL_C2 - GL_C1) * dt, dtype=rdtype_w) * inv_2pi))
        hx_f = h_ex_w * s_full
        hx_h = h_ex_w * s_half
        hx_c1 = h_ex_w * s_c1
        hx_c12 = h_ex_w * s_c12
        vf_w = hx_f if vf_w is None else (vf_w + hx_f)
        vh1_w = hx_h if vh1_w is None else (vh1_w + hx_h)
        vh2_w = hx_h if vh2_w is None else (vh2_w + hx_h)
        vc1_w = hx_c1 if vc1_w is None else (vc1_w + hx_c1)
        vc12_w = hx_c12 if vc12_w is None else (vc12_w + hx_c12)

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

    def _r_from_psi(psi_s: jax.Array) -> jax.Array:
        return space.rho_real_from_orbitals(psi_s) - rho0_re_w

    use_action = use_f32_work and (int(psi.shape[-1]) * 3 < space.r_dim)
    m_sub_stage = 2 ** max(0, cfg.n_sq - 3)
    m_sub_int = 2 ** max(0, cfg.n_sq - 2)

    if cfg.use_gl4:
        df0, z0 = eval_neural_xc_potential(
            params, cfg, space, b_sym, _r_from_psi(psi_w), mem=mem, include_hartree=cfg.use_exact_hartree
        )
        psi_c1_in = phi_c1_w[:, :, None] * psi_w
        h_p1 = apply_free_rotation(df0.astype(cdtype_w), p_c1_w)
        if vc1_w is not None:
            h_p1 = vc1_w + h_p1
        if use_action:
            psi_c1_out = expm_orbital_action(
                h_p1, GL_C1 * dt, psi_c1_in, sign=sign, m_sub=m_sub_stage, degree=6
            )
        else:
            u_c1 = expm_unitary_ps12(h_p1, GL_C1 * dt, sign=sign, n_sq=max(1, cfg.n_sq - 1))
            psi_c1_out = jnp.matmul(u_c1, psi_c1_in)
        psi_tau1 = phi_c1_w[:, :, None] * psi_c1_out

        df1, z1 = eval_neural_xc_potential(
            params, cfg, space, b_sym, _r_from_psi(psi_tau1), mem=mem, include_hartree=cfg.use_exact_hartree
        )

        psi_c12_in = phi_c12_w[:, :, None] * psi_tau1
        h_p2 = apply_free_rotation(df1.astype(cdtype_w), p_c12_w)
        if vc12_w is not None:
            h_p2 = vc12_w + h_p2
        if use_action:
            psi_c12_out = expm_orbital_action(
                h_p2, (GL_C2 - GL_C1) * dt, psi_c12_in, sign=sign, m_sub=m_sub_stage, degree=8
            )
        else:
            u_c12 = expm_unitary_ps12(h_p2, (GL_C2 - GL_C1) * dt, sign=sign, n_sq=max(1, cfg.n_sq - 1))
            psi_c12_out = jnp.matmul(u_c12, psi_c12_in)
        psi_tau2 = phi_c12_w[:, :, None] * psi_c12_out

        df2, z2 = eval_neural_xc_potential(
            params, cfg, space, b_sym, _r_from_psi(psi_tau2), mem=mem, include_hartree=cfg.use_exact_hartree
        )

        h_i1 = apply_free_rotation(df1.astype(cdtype_w), p_mt1_w)
        h_i2 = apply_free_rotation(df2.astype(cdtype_w), p_mt2_w)

        g1 = h_i1 + apply_free_rotation(vh1_w, p_q1_w) if vh1_w is not None else h_i1
        g2 = h_i2 + apply_free_rotation(vh2_w, p_q2_w) if vh2_w is not None else h_i2
        # Exact Hermitian commutator identity: g1, g2 Hermitian => g1 @ g2 == (g2 @ g1)^H (1 GEMM instead of 2!)
        p21 = jnp.matmul(g2, g1)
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
        psi_mid_free_w = phi_half_w[:, :, None] * psi_w
        df0, z0 = eval_neural_xc_potential(
            params, cfg, space, b_sym, _r_from_psi(psi_mid_free_w), mem=mem, include_hartree=cfg.use_exact_hartree
        )
        h_pred = df0.astype(cdtype_w) if vf_w is None else (vf_w + df0.astype(cdtype_w))
        if use_action:
            psi_p = expm_orbital_action(
                h_pred, 0.5 * dt, psi_mid_free_w, sign=sign, m_sub=m_sub_stage, degree=8
            )
        else:
            u_h = expm_unitary_ps12(h_pred, 0.5 * dt, sign=sign, n_sq=max(1, cfg.n_sq - 1))
            psi_p = jnp.matmul(u_h, psi_mid_free_w)
        df_m, z_mem = eval_neural_xc_potential(
            params, cfg, space, b_sym, _r_from_psi(psi_p), mem=mem, include_hartree=cfg.use_exact_hartree
        )
        h1 = df_m.astype(cdtype_w) if vf_w is None else (vf_w + df_m.astype(cdtype_w))

    if cfg.n_lie > 0:
        psi_mid_free_w = phi_half_w[:, :, None] * psi_w
        d_rho_mid = space.rho_from_orbitals(psi_mid_free_w) - space.rho0.astype(cdtype_w)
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
        psi_mid_64 = phi_half_64[:, :, None] * psi.astype(jnp.complex128)
        if use_action:
            psi_int_raw = expm_orbital_action(
                h_eff, dt, psi_mid_64, sign=sign, m_sub=m_sub_int, degree=8, residual_fp64=True
            )
        else:
            u_int = expm_unitary_ps12(h_eff, dt, sign=sign, n_sq=cfg.n_sq)
            psi_int_raw = jnp.matmul(u_int.astype(jnp.complex128), psi_mid_64)
        psi_int = orbital_newton_schulz_polish(psi_int_raw, occ_mask, to_fp64=True)
        psi_next = phi_half_64[:, :, None] * psi_int
    elif cfg.precision == "fp32":
        psi_mid_w = phi_half_w[:, :, None] * psi_w
        if use_action:
            psi_int_raw = expm_orbital_action(
                h_eff, dt, psi_mid_w, sign=sign, m_sub=m_sub_int, degree=8, residual_fp64=False
            )
        else:
            u_int = expm_unitary_ps12(h_eff, dt, sign=sign, n_sq=cfg.n_sq)
            psi_int_raw = jnp.matmul(u_int, psi_mid_w)
        psi_int = orbital_newton_schulz_polish(psi_int_raw, occ_mask, to_fp64=False)
        psi_next = phi_half_w[:, :, None] * psi_int
    else:
        u_int = expm_unitary_ps12(h_eff, dt, sign=sign, n_sq=cfg.n_sq)
        psi_mid_64 = phi_half_64[:, :, None] * psi.astype(jnp.complex128)
        psi_int = jnp.matmul(u_int, psi_mid_64) * occ_mask.astype(jnp.float64)[:, None, :]
        psi_next = phi_half_64[:, :, None] * psi_int

    rho_re_64 = space.rho_real_from_orbitals(psi_next.astype(jnp.complex128))
    dip = space.dipole_from_active_real(rho_re_64)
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
    b_sym = _build_sym_modes(params, cfg).astype(work_rdtype)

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
    b_sym = _build_sym_modes(params, cfg).astype(work_rdtype)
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

    if cfg.precision == "fp32_psi64":
        psi0, occ_mask = space.psi0_active()

        def _step_orb(carry, inp):
            psi, mem, max_tr, max_idem = carry
            step_i, ef, ec1, ec12 = inp
            vp = _build_step_vpack(ef, ec1, ec12)
            (psi_n, mem_n), (dip, _, _) = unitary_step_orbital(
                params, cfg, space, b_sym, occ_mask, (psi, mem), vp
            )

            do_chk = ((step_i % check_invariants_every) == 0) | (step_i == (n_macro - 1))

            def _chk_orb(_):
                p64 = psi_n.astype(jnp.complex128)
                g = jnp.matmul(jnp.conj(jnp.swapaxes(p64, -1, -2)), p64)
                tr_e = jnp.abs(occ_scale * jnp.real(jnp.trace(g, axis1=-2, axis2=-1).sum()) - n_elec_act)
                g2 = jnp.matmul(g, g)
                idem_e = (occ_scale * occ_scale) * jnp.max(jnp.linalg.norm(g2 - g, axis=(-2, -1)))
                return jnp.maximum(max_tr, tr_e), jnp.maximum(max_idem, idem_e)

            new_tr, new_idem = jax.lax.cond(do_chk, _chk_orb, lambda _: (max_tr, max_idem), None)
            return (psi_n, mem_n, new_tr, new_idem), dip

        init_carry = (psi0, mem0, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64))
        (final_psi, final_mem, max_tr, max_idem), dips = jax.lax.scan(
            _step_orb, init_carry, (step_ids, e_full_nodes, e_c1_nodes, e_c12_nodes)
        )
        dip0 = space.dipole_from_active(rho0.astype(jnp.complex128))
        return {
            "dipoles": jnp.concatenate([dip0[None, :], dips], axis=0),
            "final_rho": space.rho_from_orbitals(final_psi),
            "final_psi": final_psi,
            "final_mem": final_mem,
            "trace_err_max": max_tr,
            "idempotency_max": max_idem,
        }

    def _step(carry, inp):
        rho, mem, max_tr, max_idem = carry
        step_i, ef, ec1, ec12 = inp
        vp = _build_step_vpack(ef, ec1, ec12)
        (rho_n, mem_n), (dip, _) = unitary_step(params, cfg, space, b_sym, (rho, mem), vp)

        do_chk = ((step_i % check_invariants_every) == 0) | (step_i == (n_macro - 1))

        def _chk(_):
            r64 = rho_n.astype(jnp.complex128)
            tr_e = jnp.abs(jnp.real(jnp.trace(r64, axis1=-2, axis2=-1).sum()) - n_elec_act)
            r2 = jnp.matmul(r64, r64)
            idem_e = jnp.max(jnp.linalg.norm(r2 - occ_scale * r64, axis=(-2, -1)))
            return jnp.maximum(max_tr, tr_e), jnp.maximum(max_idem, idem_e)

        new_tr, new_idem = jax.lax.cond(do_chk, _chk, lambda _: (max_tr, max_idem), None)
        return (rho_n, mem_n, new_tr, new_idem), dip

    init_carry = (rho0, mem0, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64))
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

    # Free heavy SCF/TD grid caches BEFORE allocating large packed q_rij on GPU if requested
    if free_sys_caches:
        sys.xc_cache = None  # type: ignore[assignment]
        sys.grid_groups = None
        jax.clear_caches()
        gc.collect()

    # 2. Build exact compressed active-space RI-J tensor `q_rij`
    t_q0 = time.perf_counter()
    space = ActiveSpaceSpec.from_system(sys, dt_macro, active_window=(lo, hi), build_rij=True, q_dtype=q_eff)
    info["q_rij_build_s"] = time.perf_counter() - t_q0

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
