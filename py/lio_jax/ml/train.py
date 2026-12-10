"""Two-Phase Physics Trainer for `GL4UnitaryNeuralTDDFT` & `UnconstrainedNeuralODE`.

Phase 1 (Stage-0 Direct Operator Supervision, when `dv_xc_targets` are available):
  Trains `eval_neural_xc_potential` directly against exact `Delta V_xc(rho)` matrices
  (or `Delta F_Hxc` in pure-neural mode) across all macro-step snapshots — ultra-fast,
  zero-vanishing-gradient, exact matrix-level supervision of the XC operator!
Phase 2 (End-to-End Differentiable GL4-IP Unitary BPTT Curriculum):
  Unrolls the full 4th-order GL4-IP unitary propagator across horizons `H_1 -> H_2 -> H_3`
  with per-trajectory RMS-normalized complex density, dipole, and FFT optical spectrum
  losses to eliminate residual phase drift and compensate for macro-step/active-space truncation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.ml.data import TrajectorySample
from lio_jax.ml.model import (
    ActiveSpaceSpec,
    ModelConfig,
    build_sym_modes,
    count_params,
    eval_neural_xc_potential,
    init_unconstrained_ode_params,
    init_unitary_params,
    rollout_unconstrained_ode,
    rollout_unitary_neural_tddft,
)

__all__ = [
    "TrainResult",
    "TrainStage",
    "adamw_init",
    "adamw_step",
    "train_equivariant_xc_residual",
    "train_unconstrained_ode",
    "train_unitary_neural_tddft",
]


@dataclass(frozen=True)
class TrainStage:
    horizon: int
    n_steps: int
    lr_start: float
    lr_end: float
    w_rho: float = 1.0
    w_dip: float = 0.5
    w_spec: float = 0.0


@dataclass
class TrainResult:
    cfg: ModelConfig
    params: dict[str, Any]
    n_params: int
    final_loss: float
    op_pretrain_loss: float
    stage_losses: list[tuple[int, float, float]]
    train_wall_s: float


def _pack_batch(
    samples: list[TrajectorySample],
    horizon: int,
) -> tuple[tuple[jax.Array, ...], jax.Array, jax.Array, jax.Array, jax.Array]:
    v_packs = tuple(
        jnp.stack([s.v_pack[i][:horizon] for s in samples], axis=0) for i in range(5)
    )
    rho_batch = jnp.stack([s.rhos_act[: horizon + 1] for s in samples], axis=0)
    dip_batch = jnp.stack([s.dipoles[: horizon + 1] for s in samples], axis=0)

    d_rho = rho_batch[:, 1:] - rho_batch[:, :1]
    rho_scale = jnp.sqrt(jnp.mean(jnp.sum(jnp.abs(d_rho) ** 2, axis=(-3, -2, -1)), axis=1)) + 1e-4

    d_dip = dip_batch[:, 1:] - dip_batch[:, :1]
    dip_scale = jnp.sqrt(jnp.mean(jnp.sum(d_dip ** 2, axis=-1), axis=1)) + 1e-4
    return v_packs, rho_batch, dip_batch, rho_scale, dip_scale


def adamw_init(params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    return jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params)


def adamw_step(
    params: dict[str, Any],
    grads: dict[str, Any],
    m: dict[str, Any],
    v: dict[str, Any],
    step_idx: int,
    lr: float,
    weight_decay: float,
    max_grad_norm: float = 5.0,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], jax.Array]:
    leaves = jax.tree.leaves(grads)
    gnorm = jnp.sqrt(sum(jnp.sum(g * g) for g in leaves) + 1e-24)
    clip = jnp.minimum(1.0, max_grad_norm / (gnorm + 1e-12))
    grads = jax.tree.map(lambda g: g * clip, grads)

    b1, b2, eps = 0.9, 0.999, 1e-8
    m = jax.tree.map(lambda m_i, g_i: b1 * m_i + (1.0 - b1) * g_i, m, grads)
    v = jax.tree.map(lambda v_i, g_i: b2 * v_i + (1.0 - b2) * (g_i * g_i), v, grads)
    bc1 = 1.0 - b1 ** step_idx
    bc2 = 1.0 - b2 ** step_idx

    def _update(p_i, m_i, v_i):
        m_hat = m_i / bc1
        v_hat = v_i / bc2
        return p_i * (1.0 - lr * weight_decay) - lr * m_hat / (jnp.sqrt(v_hat) + eps)

    new_params = jax.tree.map(_update, params, m, v)
    return new_params, m, v, gnorm


def _pretrain_xc_operator(
    params: dict[str, Any],
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    train_samples: list[TrajectorySample],
    *,
    n_steps: int = 500,
    lr_start: float = 5e-3,
    lr_end: float = 2e-4,
    weight_decay: float = 1e-6,
    batch_size: int = 256,
    seed: int = 0,
    verbose: bool = True,
) -> tuple[dict[str, Any], float]:
    """Stage-0 direct operator supervision on exact `Delta V_xc` (or `Delta F_Hxc` if pure neural)."""
    r_list = []
    t_list = []
    sc_list = []
    for s in train_samples:
        if s.dv_xc_targets is None:
            continue
        r_mat = jnp.real(s.rhos_act[1:] - space.rho0[None, ...])  # (H, S, R, R)
        tgt = s.dv_xc_targets
        if not cfg.use_exact_hartree and space.md_aux > 0:
            # Pure-neural mode must predict total Delta F_J + Delta V_xc!
            _, df_j_all = jax.vmap(space.exact_hartree_active)(r_mat)
            tgt = tgt + df_j_all
        # Per-trajectory RMS normalization so weak linear-response & strong nonlinear weigh equally
        t_rms = jnp.sqrt(jnp.mean(jnp.sum(tgt ** 2, axis=(-3, -2, -1)))) + 1e-4
        r_list.append(r_mat)
        t_list.append(tgt)
        sc_list.append(jnp.full((r_mat.shape[0],), t_rms, dtype=jnp.float64))

    if not r_list or n_steps <= 0:
        return params, float("nan")

    r_all = jnp.concatenate(r_list, axis=0)   # (N, S, R, R)
    t_all = jnp.concatenate(t_list, axis=0)   # (N, S, R, R)
    sc_all = jnp.concatenate(sc_list, axis=0) # (N,)
    n_tot = int(r_all.shape[0])
    bs = min(batch_size, n_tot)

    def _op_loss(p, r_b, t_b, sc_b):
        b_sym = build_sym_modes(p, cfg)
        pred, _ = jax.vmap(lambda r_i: eval_neural_xc_potential(p, cfg, space, b_sym, r_i, mem=None))(r_b)
        per_ex = jnp.sum((pred - t_b) ** 2, axis=(-3, -2, -1)) / (sc_b ** 2)
        return jnp.mean(per_ex)

    @jax.jit
    def _step(p, m_s, v_s, r_b, t_b, sc_b, step_num, lr_val):
        loss_v, grads = jax.value_and_grad(_op_loss)(p, r_b, t_b, sc_b)
        new_p, new_m, new_v, _ = adamw_step(p, grads, m_s, v_s, step_num, lr_val, weight_decay)
        return new_p, new_m, new_v, loss_v

    m_opt, v_opt = adamw_init(params)
    rng = np.random.default_rng(seed)
    start_l = float("nan")
    for it in range(1, n_steps + 1):
        idx = rng.integers(0, n_tot, size=(bs,))
        frac = (it - 1) / max(1, n_steps - 1)
        lr_cur = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        params, m_opt, v_opt, lv = _step(params, m_opt, v_opt, r_all[idx], t_all[idx], sc_all[idx], it, lr_cur)
        if it == 1:
            start_l = float(lv)

    # Evaluate exact full-dataset operator relative RMSE in chunks of `bs` to bound VRAM for large R
    op_eval = jax.jit(_op_loss)
    tot_l = 0.0
    for i0 in range(0, n_tot, bs):
        i1 = min(n_tot, i0 + bs)
        tot_l += float(op_eval(params, r_all[i0:i1], t_all[i0:i1], sc_all[i0:i1])) * (i1 - i0)
    full_loss = tot_l / float(n_tot)
    if verbose:
        mode = "Delta V_xc" if cfg.use_exact_hartree else "Delta F_Hxc"
        print(
            f"  [Stage-0 Direct {mode} Operator Pretrain N={n_tot}] "
            f"loss {start_l:.4e} -> {full_loss:.4e} (rel RMSE={math.sqrt(max(full_loss, 0.0)):.4f})",
            flush=True,
        )
    return params, full_loss


def train_unitary_neural_tddft(
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    train_samples: list[TrajectorySample],
    *,
    stages: list[TrainStage] | None = None,
    op_pretrain_steps: int = 500,
    op_weight_decay: float = 1e-6,
    op_batch_size: int = 256,
    weight_decay: float = 1e-6,
    seed: int = 0,
    checkpoint_bptt: bool = True,
    verbose: bool = True,
) -> TrainResult:
    """Train `GL4UnitaryNeuralTDDFT` via Stage-0 direct XC pretraining + curriculum GL4-IP BPTT."""
    t0 = time.perf_counter()
    max_h = min(s.n_macro for s in train_samples)
    if stages is None:
        h1 = min(24, max_h)
        h2 = min(64, max_h)
        h3 = max_h
        stages = [
            TrainStage(horizon=h1, n_steps=120, lr_start=1.5e-3, lr_end=4e-4, w_rho=1.0, w_dip=0.6, w_spec=0.1),
            TrainStage(horizon=h2, n_steps=160, lr_start=6e-4, lr_end=1e-4, w_rho=1.0, w_dip=1.0, w_spec=0.3),
            TrainStage(horizon=h3, n_steps=200, lr_start=2.5e-4, lr_end=1e-5, w_rho=1.0, w_dip=1.2, w_spec=0.5),
        ]

    params = init_unitary_params(cfg, jax.random.PRNGKey(seed))
    n_params = count_params(params)

    # Phase 1: Stage-0 Direct XC Operator Supervision
    has_xc = any(s.dv_xc_targets is not None for s in train_samples)
    if has_xc and op_pretrain_steps > 0:
        params, op_loss = _pretrain_xc_operator(
            params, cfg, space, train_samples,
            n_steps=op_pretrain_steps, weight_decay=op_weight_decay,
            batch_size=op_batch_size, seed=seed, verbose=verbose,
        )
    else:
        op_loss = float("nan")

    # Phase 2: End-to-End Differentiable GL4-IP Unitary Rollout BPTT
    m_opt, v_opt = adamw_init(params)
    global_step = 0
    stage_losses: list[tuple[int, float, float]] = []
    best_params = params
    best_final_loss = float("inf")

    for st_idx, st in enumerate(stages):
        h = min(st.horizon, max_h)
        v_packs, rho_b, dip_b, rho_sc, dip_sc = _pack_batch(train_samples, h)
        hann = jnp.hanning(2 * h)[h:]

        def _stage_loss(p: dict[str, Any]) -> jax.Array:
            def _one(vp0, vp1, vp2, vp3, vp4, r_ref, d_ref, r_sc, d_sc):
                out = rollout_unitary_neural_tddft(
                    p, cfg, space, (vp0, vp1, vp2, vp3, vp4), checkpoint=checkpoint_bptt
                )
                r_pred = out["rhos"][1:]
                d_pred = out["dipoles"][1:]
                err_r = jnp.mean(jnp.sum(jnp.abs(r_pred - r_ref[1:]) ** 2, axis=(-3, -2, -1))) / (r_sc ** 2)
                err_d = jnp.mean(jnp.sum((d_pred - d_ref[1:]) ** 2, axis=-1)) / (d_sc ** 2)
                loss_val = st.w_rho * err_r + st.w_dip * err_d

                if st.w_spec > 0.0 and h >= 16:
                    mu_p = (d_pred - d_ref[:1]) * hann[:, None]
                    mu_t = (d_ref[1:] - d_ref[:1]) * hann[:, None]
                    sp_p = jnp.abs(jnp.fft.rfft(mu_p, axis=0))
                    sp_t = jnp.abs(jnp.fft.rfft(mu_t, axis=0))
                    sp_norm = jnp.mean(sp_t ** 2) + 1e-8
                    loss_val = loss_val + st.w_spec * jnp.mean((sp_p - sp_t) ** 2) / sp_norm
                return loss_val

            per_traj = jax.vmap(_one)(
                v_packs[0], v_packs[1], v_packs[2], v_packs[3], v_packs[4],
                rho_b, dip_b, rho_sc, dip_sc,
            )
            return jnp.mean(per_traj)

        @jax.jit
        def _train_step(p, m_s, v_s, step_num, lr_val):
            loss_v, grads = jax.value_and_grad(_stage_loss)(p)
            new_p, new_m, new_v, gnorm = adamw_step(p, grads, m_s, v_s, step_num, lr_val, weight_decay)
            return new_p, new_m, new_v, loss_v, gnorm

        start_loss = float("nan")
        end_loss = float("nan")
        for i in range(st.n_steps):
            global_step += 1
            frac = i / max(1, st.n_steps - 1)
            lr_cur = st.lr_end + 0.5 * (st.lr_start - st.lr_end) * (1.0 + math.cos(math.pi * frac))
            params, m_opt, v_opt, loss_v, _ = _train_step(params, m_opt, v_opt, global_step, lr_cur)
            lv = float(loss_v)
            if i == 0:
                start_loss = lv
            end_loss = lv
            if st_idx == len(stages) - 1 and lv < best_final_loss:
                best_final_loss = lv
                best_params = params

        stage_losses.append((h, start_loss, end_loss))
        if verbose:
            print(
                f"  [GL4-Unitary Stage {st_idx + 1}/{len(stages)} H={h:3d}] "
                f"loss {start_loss:.4e} -> {end_loss:.4e} (steps={st.n_steps})",
                flush=True,
            )

    if best_final_loss == float("inf"):
        best_params = params
        best_final_loss = stage_losses[-1][2] if stage_losses else op_loss

    return TrainResult(
        cfg=cfg,
        params=best_params,
        n_params=n_params,
        final_loss=best_final_loss,
        op_pretrain_loss=op_loss,
        stage_losses=stage_losses,
        train_wall_s=time.perf_counter() - t0,
    )


def train_unconstrained_ode(
    cfg: ModelConfig,
    space: ActiveSpaceSpec,
    train_samples: list[TrajectorySample],
    *,
    stages: list[TrainStage] | None = None,
    weight_decay: float = 1e-5,
    seed: int = 0,
    checkpoint_bptt: bool = True,
    verbose: bool = True,
) -> TrainResult:
    """Train Control Baseline 3 (`UnconstrainedNeuralODE`)."""
    t0 = time.perf_counter()
    max_h = min(s.n_macro for s in train_samples)
    if stages is None:
        h1 = min(20, max_h)
        h2 = min(60, max_h)
        h3 = max_h
        stages = [
            TrainStage(horizon=h1, n_steps=200, lr_start=3e-3, lr_end=1e-3, w_rho=1.0, w_dip=0.5, w_spec=0.0),
            TrainStage(horizon=h2, n_steps=220, lr_start=1.2e-3, lr_end=2e-4, w_rho=1.0, w_dip=0.8, w_spec=0.25),
            TrainStage(horizon=h3, n_steps=250, lr_start=5e-4, lr_end=2e-5, w_rho=1.0, w_dip=1.0, w_spec=0.5),
        ]

    params = init_unconstrained_ode_params(cfg, jax.random.PRNGKey(seed))
    n_params = count_params(params)
    m_opt, v_opt = adamw_init(params)
    global_step = 0
    stage_losses: list[tuple[int, float, float]] = []
    best_params = params
    best_final_loss = float("inf")

    for st_idx, st in enumerate(stages):
        h = min(st.horizon, max_h)
        v_packs, rho_b, dip_b, rho_sc, dip_sc = _pack_batch(train_samples, h)
        v_b = v_packs[0]
        hann = jnp.hanning(2 * h)[h:]

        def _stage_loss(p: dict[str, Any]) -> jax.Array:
            def _one(v_seq, r_ref, d_ref, r_sc, d_sc):
                out = rollout_unconstrained_ode(p, cfg, space, v_seq, checkpoint=checkpoint_bptt)
                r_pred = out["rhos"][1:]
                d_pred = out["dipoles"][1:]
                err_r = jnp.mean(jnp.sum(jnp.abs(r_pred - r_ref[1:]) ** 2, axis=(-3, -2, -1))) / (r_sc ** 2)
                err_d = jnp.mean(jnp.sum((d_pred - d_ref[1:]) ** 2, axis=-1)) / (d_sc ** 2)
                loss_val = st.w_rho * err_r + st.w_dip * err_d
                if st.w_spec > 0.0 and h >= 16:
                    mu_p = (d_pred - d_ref[:1]) * hann[:, None]
                    mu_t = (d_ref[1:] - d_ref[:1]) * hann[:, None]
                    sp_p = jnp.abs(jnp.fft.rfft(mu_p, axis=0))
                    sp_t = jnp.abs(jnp.fft.rfft(mu_t, axis=0))
                    sp_norm = jnp.mean(sp_t ** 2) + 1e-8
                    loss_val = loss_val + st.w_spec * jnp.mean((sp_p - sp_t) ** 2) / sp_norm
                return loss_val

            return jnp.mean(jax.vmap(_one)(v_b, rho_b, dip_b, rho_sc, dip_sc))

        @jax.jit
        def _train_step(p, m_s, v_s, step_num, lr_val):
            loss_v, grads = jax.value_and_grad(_stage_loss)(p)
            new_p, new_m, new_v, gnorm = adamw_step(p, grads, m_s, v_s, step_num, lr_val, weight_decay)
            return new_p, new_m, new_v, loss_v, gnorm

        start_loss = float("nan")
        end_loss = float("nan")
        for i in range(st.n_steps):
            global_step += 1
            frac = i / max(1, st.n_steps - 1)
            lr_cur = st.lr_end + 0.5 * (st.lr_start - st.lr_end) * (1.0 + math.cos(math.pi * frac))
            params, m_opt, v_opt, loss_v, _ = _train_step(params, m_opt, v_opt, global_step, lr_cur)
            lv = float(loss_v)
            if not math.isfinite(lv):
                break
            if i == 0:
                start_loss = lv
            end_loss = lv
            if st_idx == len(stages) - 1 and lv < best_final_loss:
                best_final_loss = lv
                best_params = params

        stage_losses.append((h, start_loss, end_loss))
        if verbose:
            print(
                f"  [Non-Unitary ODE Stage {st_idx + 1}/{len(stages)} H={h:3d}] "
                f"loss {start_loss:.4e} -> {end_loss:.4e}",
                flush=True,
            )

    if best_final_loss == float("inf"):
        best_params = params
        best_final_loss = stage_losses[-1][2] if stage_losses else float("nan")

    return TrainResult(
        cfg=cfg,
        params=best_params,
        n_params=n_params,
        final_loss=best_final_loss,
        op_pretrain_loss=float("nan"),
        stage_losses=stage_losses,
        train_wall_s=time.perf_counter() - t0,
    )


def train_equivariant_xc_residual(
    datasets: list[tuple[ActiveSpaceSpec, list[TrajectorySample]]],
    *,
    eq_cfg: Any | None = None,
    n_steps: int = 300,
    lr_start: float = 4e-3,
    lr_end: float = 1e-4,
    weight_decay: float = 1e-4,
    seed: int = 0,
    verbose: bool = True,
) -> tuple[dict[str, jax.Array], float, float]:
    """Train ONE universal `O(1)`-param `EquivariantAtomicXC` residual across 1+ molecules.

    Each entry `(space, samples)` in `datasets` must have `space.aux_multipole_spec` attached
    and `samples` containing exact `dv_xc_targets`. The residual target is automatically
    `dv_xc_exact - dv_xc_analytic`, so the network learns ONLY the nonlinear / basis-projection
    residual on top of the exact first-principles kernel!

    Returns `(eq_params, initial_rel_rmse, final_rel_rmse)`.
    """
    from lio_jax.dynamics.response_kernels import (
        apply_aux_xc_kernel,
        apply_exact_mo_xc_kernel,
        apply_isdf_xc_kernel,
    )
    from lio_jax.ml.equivariant_xc import (
        EquivariantXCConfig,
        eval_equivariant_xc_potential_c,
        init_equivariant_xc_params,
    )

    cfg_e = EquivariantXCConfig() if eq_cfg is None else eq_cfg
    packed_mols: list[tuple[ActiveSpaceSpec, jax.Array, jax.Array, jax.Array]] = []
    for sp, samples in datasets:
        if sp.aux_multipole_spec is None:
            raise ValueError("ActiveSpaceSpec.aux_multipole_spec must be populated for EquivariantAtomicXC training")
        c_list, res_list, sc_list = [], [], []
        for s in samples:
            if s.dv_xc_targets is None:
                continue
            r_mat = jnp.real(s.rhos_act[1:] - sp.rho0[None, ...])
            c_all = jax.vmap(sp.project_rij)(r_mat)
            dv_base = jnp.zeros_like(s.dv_xc_targets)
            if sp.m_xc_aux is not None:
                m_xc_aux = sp.m_xc_aux
                dv_base = dv_base + jax.vmap(
                    lambda ci, _m=m_xc_aux: sp.lift_rij(apply_aux_xc_kernel(_m, ci, sp.m_xc_aux_scale))
                )(c_all)
            if sp.k_xc_mo is not None:
                k_xc_mo = sp.k_xc_mo
                dv_base = dv_base + jax.vmap(lambda ri, _k=k_xc_mo: apply_exact_mo_xc_kernel(_k, sp, ri))(r_mat)
            elif sp.isdf_k_ip is not None and sp.isdf_psi_ip is not None:
                isdf_psi, isdf_k = sp.isdf_psi_ip, sp.isdf_k_ip
                dv_base = dv_base + jax.vmap(
                    lambda ri, _p=isdf_psi, _k=isdf_k: apply_isdf_xc_kernel(_p, _k, ri)
                )(r_mat)
            dv_res = s.dv_xc_targets - dv_base
            rms = jnp.sqrt(jnp.mean(jnp.sum(s.dv_xc_targets ** 2, axis=(-3, -2, -1)))) + 1e-4
            c_list.append(c_all)
            res_list.append(dv_res)
            sc_list.append(jnp.full((r_mat.shape[0],), rms, dtype=r_mat.dtype))
        if c_list:
            packed_mols.append((
                sp,
                jnp.concatenate(c_list, axis=0),
                jnp.concatenate(res_list, axis=0),
                jnp.concatenate(sc_list, axis=0),
            ))

    if not packed_mols:
        raise ValueError("No valid `dv_xc_targets` found across datasets")

    params = init_equivariant_xc_params(cfg_e, jax.random.PRNGKey(seed))
    m_opt, v_opt = adamw_init(params)

    def _mol_loss(p: dict[str, jax.Array], sp: ActiveSpaceSpec, c_b: jax.Array, res_b: jax.Array, sc_b: jax.Array) -> jax.Array:
        aux_spec = sp.aux_multipole_spec
        assert aux_spec is not None
        pred_dc = jax.vmap(lambda ci: eval_equivariant_xc_potential_c(p, cfg_e, aux_spec, ci))(c_b)
        pred_dv = jax.vmap(sp.lift_rij)(pred_dc)
        return jnp.mean(jnp.sum((pred_dv - res_b) ** 2, axis=(-3, -2, -1)) / (sc_b ** 2))

    # Compile one value_and_grad kernel per molecule (handles heterogeneous Md, R, N_atom, S!)
    mol_grad_fns = [
        jax.jit(lambda p, _sp=sp, _c=c_b, _r=res_b, _s=sc_b: jax.value_and_grad(_mol_loss)(p, _sp, _c, _r, _s))
        for sp, c_b, res_b, sc_b in packed_mols
    ]
    mol_loss_fns = [
        jax.jit(lambda p, _sp=sp, _c=c_b, _r=res_b, _s=sc_b: _mol_loss(p, _sp, _c, _r, _s))
        for sp, c_b, res_b, sc_b in packed_mols
    ]
    inv_nm = 1.0 / float(len(packed_mols))

    init_l = float(np.mean([float(fn(params)) for fn in mol_loss_fns]))
    for it in range(1, n_steps + 1):
        frac = (it - 1) / max(1, n_steps - 1)
        lr_cur = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        grad_acc = None
        for gfn in mol_grad_fns:
            _, g = gfn(params)
            grad_acc = g if grad_acc is None else jax.tree.map(lambda a, b: a + b, grad_acc, g)
        assert grad_acc is not None
        grad_avg = jax.tree.map(lambda g: g * inv_nm, grad_acc)
        params, m_opt, v_opt, _ = adamw_step(params, grad_avg, m_opt, v_opt, it, lr_cur, weight_decay)

    final_l = float(np.mean([float(fn(params)) for fn in mol_loss_fns]))
    if verbose:
        print(
            f"  [EquivariantAtomicXC Multi-Mol N_mol={len(packed_mols)}, {count_params(params):,} params] "
            f"rel_RMSE {math.sqrt(max(init_l, 0.0)):.4f} -> {math.sqrt(max(final_l, 0.0)):.4f}",
            flush=True,
        )
    return params, math.sqrt(max(init_l, 0.0)), math.sqrt(max(final_l, 0.0))
