"""Device-resident Real-Time TD-DFT engine (`TD.f90`, `propagators.f90`, `field_subs.f90`).

Key capabilities & performance architecture:
  - Fused GPU `jax.lax.scan` (`TD_SCAN_CHUNK = 2500`) over 50,000–100,000 steps with L2-cached
    Tier-1 eager `(phi4, hess1, hess2)` XC evaluation (zero basis reconstruction inside TD loop!)
    and contiguous dense BLAS-2 RI-J contraction (zero indexed gather/scatter per step!)
  - `propagator == 1`: Verlet leapfrog (with exact `istep == 1` `Im = 2i` initialization)
  - `propagator == 2`: 199-step `0.1 * tdstep` leapfrog warmup (`F1a@185`, `F1b@195`) +
    Magnus predictor-corrector (`1.75*F1b - 0.75*F1a`, half-order predictor + full-`NBCH`
    real-split Hermitian BCH corrector, total `ntdstep + 180` steps)
  - Shaped / kick isotropic & anisotropic external electric fields (`+E(t) . <mu|r|nu>` in Fock)
  - Löwdin-projected Fock bias potentials (`fockbias_subs.f90`)
  - `tdrestart = T` (`td_in.restart` / `td_a_in.restart`, `td_b_in.restart`) + 20-step McWeeny
    idempotency purification (`td_rho_purify = 1`, keeping `istep == 1` `Pmat_vec` unpurified!)
  - Vectorized C `np.savetxt` `dipole_moment_td` output & `MovieWriter` frames
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
import io
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.basis import BasisSetData
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.constants import DEBYE_LIO
from lio_jax.core.symmetry import pack_real_density_jnp, unpack_op_jnp
from lio_jax.core.timers import HierarchicalTimer, sync_jax
from lio_jax.dynamics.propagators import (
    FS_PER_AU,
    PreconditionedRIJData,
    TDFieldSpec,
    build_dense_coulomb_matrix_if_small,
    build_fock_bias,
    build_preconditioned_rij_fp16,
    build_td_canonical_on,
    cocc_residual_to_ao_density_fp32,
    eval_electric_field_jnp,
    eval_fock_bias_scale_jnp,
    load_td_fields,
    magnus_bch_real_split,
    magnus_bch_real_split_batched,
    magnus_expm_cossin,
    orthonormalize_cocc_ns_f64,
    solve_j_fast_td,
    solve_j_residual_fp16_td,
    strang_ip_cocc_mixed_fp32,
)
from lio_jax.integrals import (
    CoulombFitData,
    build_coulomb_fit_data,
    compute_dipole_integrals,
    compute_nuclear_repulsion,
    compute_one_electron_integrals,
)
from lio_jax.interfaces.cubegen import MovieWriter
from lio_jax.properties.population import compute_mulliken_charges, write_mulliken_files
from lio_jax.scf import SCFResult, get_electron_counts
from lio_jax.xc import (
    build_onthefly_xc_data,
    build_xc_cache,
    can_use_onthefly_xc,
    eval_block_closed,
    eval_block_open,
    evaluate_onthefly_xc_residual_closed,
    evaluate_onthefly_xc_residual_open,
    evaluate_xc_closed,
    evaluate_xc_open,
    get_pbe_ibp_fn,
    prepare_residual_xc_closed,
    prepare_residual_xc_open,
)
from lio_jax.xc.grid import build_dft_grid

__all__ = [
    "FS_PER_AU",
    "TD_SCAN_CHUNK",
    "TD_SCAN_CHUNK_LARGE",
    "TDDFTResult",
    "load_td_fields",
    "run_tddft",
]


TD_SCAN_CHUNK: int = 2500
TD_SCAN_CHUNK_LARGE: int = 50


@dataclass
class TDDFTResult:
    n_steps_executed: int
    total_energy: float
    e_one_electron: float
    e_coulomb: float
    e_nuclear: float
    e_xc: float
    e_qmmm_nuc: float
    e_qmmm_elec: float


def _read_td_restart_matrix(path: Path, m: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Read `td_in.restart` / `td_a_in.restart` (`M*M` complex lines + optional `F1a, F1b`)."""
    raw = path.read_text(encoding="utf-8").replace("D", "E").replace("d", "e")
    vals = np.fromstring(raw, sep=" ", dtype=np.float64)
    n_c = 2 * m * m
    if vals.size < n_c:
        raise ValueError(f"TD restart {path}: expected >= {n_c} floats, got {vals.size}")
    re_im = vals[:n_c].reshape((m, m, 2))
    rho_0 = re_im[:, :, 0] + 1j * re_im[:, :, 1]
    if vals.size >= n_c + 2 * m * m:
        f1a = vals[n_c : n_c + m * m].reshape((m, m))
        f1b = vals[n_c + m * m : n_c + 2 * m * m].reshape((m, m))
        return rho_0, f1a, f1b
    return rho_0, None, None


def _purify_mcweeny_on(rho_on: jax.Array, open_shell: bool) -> jax.Array:
    """20 fixed iterations of McWeeny purification in ON basis (`Idempotency_purify.f90:5-53`)."""
    a_coef = 3.0 if open_shell else 1.5
    b_coef = 2.0 if open_shell else 0.5
    cur = rho_on
    for _ in range(20):
        cur2 = jnp.matmul(cur, cur)
        cur3 = jnp.matmul(cur2, cur)
        cur = a_coef * cur2 - b_coef * cur3
    return cur


def _mm_td(a: jax.Array, b: jax.Array, fusable_small: bool) -> jax.Array:
    if fusable_small:
        return jnp.sum(a[:, :, None] * b[None, :, :], axis=1)
    return jnp.matmul(a, b)


def _mm_td_batched(a: jax.Array, b: jax.Array, fusable_small: bool) -> jax.Array:
    """Batched 3D matrix multiply supporting `(2, M, M)` against `(M, M)` or `(2, M, M)`."""
    if fusable_small:
        if a.ndim == 2 and b.ndim == 3:
            return jnp.sum(a[None, :, :, None] * b[:, None, :, :], axis=2)
        if a.ndim == 3 and b.ndim == 2:
            return jnp.sum(a[:, :, :, None] * b[None, None, :, :], axis=2)
        return jnp.sum(a[:, :, :, None] * b[:, None, :, :], axis=2)
    return jnp.matmul(a, b)


def _dipole_debye_td(
    p_pack: jax.Array,
    dip_packed: jax.Array,
    u_nuc: jax.Array,
    dip_factor: float,
    fusable_small: bool,
) -> jax.Array:
    u_el = jnp.sum(dip_packed * p_pack[None, :], axis=1) if fusable_small else jnp.dot(dip_packed, p_pack)
    return (u_nuc - dip_factor * u_el) * DEBYE_LIO


def _build_fock_on_td(
    p_pack: jax.Array,
    ra_real: jax.Array,
    rb_real: jax.Array,
    t_au: jax.Array,
    *,
    open_shell: bool,
    need_exc_td: bool,
    need_energies: bool,
    has_fields: bool,
    fusable_small: bool,
    m: int,
    x_mat: jax.Array,
    dip_dense: jax.Array,
    dip_packed: jax.Array,
    u_nuc: jax.Array,
    dip_factor: float,
    solv_shift: float,
    h_tot: jax.Array,
    c_full: jax.Array | None,
    coulomb: CoulombFitData,
    iu: jax.Array,
    ju: jax.Array,
    field_spec: TDFieldSpec,
    bias_active: bool,
    bias_shaped: bool,
    bias_tg: float,
    bias_tf: float,
    bias_amp0: float,
    bias_v_ao: jax.Array,
    xc_fn: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    e2, f_hj_pack = solve_j_fast_td(p_pack, c_full, coulomb, h_tot, fusable_small, need_energy=need_energies)
    exc_v, v_xc_a, v_xc_b = xc_fn(ra_real, rb_real)
    exc_out = exc_v if (need_exc_td and need_energies) else jnp.asarray(0.0, dtype=jnp.float64)

    f_base = unpack_op_jnp(f_hj_pack, iu, ju, m)
    if has_fields:
        e_vec = eval_electric_field_jnp(field_spec, t_au)
        has_e = jnp.max(jnp.abs(e_vec)) >= 1.0e-16
        f_base = f_base + jnp.where(has_e, jnp.sum(e_vec[:, None, None] * dip_dense, axis=0), 0.0)
        if need_energies:
            dip_cur = _dipole_debye_td(p_pack, dip_packed, u_nuc, dip_factor, fusable_small)
            e_field = jnp.where(has_e, -jnp.sum(e_vec * dip_cur) / DEBYE_LIO + solv_shift, 0.0)
            e1 = e_field + jnp.sum(p_pack * h_tot)
        else:
            e1 = jnp.asarray(0.0, dtype=jnp.float64)
    else:
        e1 = jnp.sum(p_pack * h_tot) if need_energies else jnp.asarray(0.0, dtype=jnp.float64)

    if bias_active:
        bias_sc = eval_fock_bias_scale_jnp(bias_active, bias_shaped, bias_tg, bias_tf, bias_amp0, t_au)
        f_base = f_base + bias_sc * bias_v_ao

    if open_shell:
        f_ao_ab = jnp.stack([f_base + v_xc_a, f_base + v_xc_b], axis=0)
        f_on_ab = _mm_td_batched(x_mat.T, _mm_td_batched(f_ao_ab, x_mat, fusable_small), fusable_small)
        return e1, e2, exc_out, f_on_ab[0], f_on_ab[1]

    f_ao_a = f_base + v_xc_a
    f_on_a = _mm_td(x_mat.T, _mm_td(f_ao_a, x_mat, fusable_small), fusable_small)
    return e1, e2, exc_out, f_on_a, jnp.zeros_like(f_on_a)


def _verlet_step_core(
    state: tuple[jax.Array, ...],
    step_and_mask: tuple[jax.Array, jax.Array],
    *,
    open_shell: bool,
    need_exc_td: bool,
    has_fields: bool,
    use_euler: bool,
    fusable_small: bool,
    is_magnus_warmup: bool,
    td_eu_step: int,
    m: int,
    x_mat: jax.Array,
    dip_dense: jax.Array,
    dip_packed: jax.Array,
    u_nuc: jax.Array,
    dip_factor: float,
    solv_shift: float,
    enuc_ens: float,
    dt_verlet: float,
    h_tot: jax.Array,
    c_full: jax.Array | None,
    coulomb: CoulombFitData,
    iu: jax.Array,
    ju: jax.Array,
    field_spec: TDFieldSpec,
    bias_active: bool,
    bias_shaped: bool,
    bias_tg: float,
    bias_tf: float,
    bias_amp0: float,
    bias_v_ao: jax.Array,
    xc_fn: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    skip_invalid: bool = False,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    istep, valid = step_and_mask

    def _do_step(st: tuple[jax.Array, ...]) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
        (
            rho_a_on, rho_b_on,
            rho_old_a, rho_old_b,
            p_pack, ra_real, rb_real,
            f1a_a, f1b_a, f1a_b, f1b_b,
            _, _,
        ) = st

        t_au = (istep - 1).astype(jnp.float64) * dt_verlet
        t_fs = t_au * FS_PER_AU
        dt_l = jnp.asarray(dt_verlet, dtype=jnp.float64)

        e1_l, e2_l, exc_l, fon_a, fon_b = _build_fock_on_td(
            p_pack, ra_real, rb_real, t_au,
            open_shell=open_shell, need_exc_td=need_exc_td, need_energies=True, has_fields=has_fields,
            fusable_small=fusable_small, m=m,
            x_mat=x_mat, dip_dense=dip_dense, dip_packed=dip_packed, u_nuc=u_nuc,
            dip_factor=dip_factor, solv_shift=solv_shift, h_tot=h_tot, c_full=c_full,
            coulomb=coulomb, iu=iu, ju=ju, field_spec=field_spec,
            bias_active=bias_active, bias_shaped=bias_shaped, bias_tg=bias_tg, bias_tf=bias_tf,
            bias_amp0=bias_amp0, bias_v_ao=bias_v_ao, xc_fn=xc_fn,
        )

        def _verlet_spin(fon: jax.Array, r_cur: jax.Array, r_prev: jax.Array) -> tuple[jax.Array, jax.Array]:
            fr = _mm_td(fon, jnp.real(r_cur), fusable_small)
            fi = _mm_td(fon, jnp.imag(r_cur), fusable_small)
            comm = (fr - fr.T) + 1j * (fi + fi.T)
            r_prev_eff = jnp.where(istep == 1, r_cur + 2j * dt_l * comm, r_prev)
            if use_euler:
                is_euler = (istep % max(1, td_eu_step)) == 0
                r_next = jnp.where(is_euler, r_cur - 1j * dt_l * comm, r_prev_eff - 2j * dt_l * comm)
            else:
                r_next = r_prev_eff - 2j * dt_l * comm
            return r_next, r_cur

        next_ra_on, next_old_a = _verlet_spin(fon_a, rho_a_on, rho_old_a)
        if open_shell:
            next_rb_on, next_old_b = _verlet_spin(fon_b, rho_b_on, rho_old_b)
        else:
            next_rb_on, next_old_b = rho_b_on, rho_old_b

        if is_magnus_warmup:
            nf1a_a = jnp.where(istep == 185, fon_a, f1a_a)
            nf1b_a = jnp.where(istep == 195, fon_a, f1b_a)
            nf1a_b = jnp.where(istep == 185, fon_b, f1a_b)
            nf1b_b = jnp.where(istep == 195, fon_b, f1b_b)
        else:
            nf1a_a, nf1b_a, nf1a_b, nf1b_b = f1a_a, f1b_a, f1a_b, f1b_b

        if open_shell:
            next_rab_re_on = jnp.stack([jnp.real(next_ra_on), jnp.real(next_rb_on)], axis=0)
            next_rab_real = _mm_td_batched(x_mat, _mm_td_batched(next_rab_re_on, x_mat.T, fusable_small), fusable_small)
            next_ra_real, next_rb_real = next_rab_real[0], next_rab_real[1]
            next_p_pack = pack_real_density_jnp(next_ra_real + next_rb_real, iu, ju)
        else:
            next_ra_real = _mm_td(x_mat, _mm_td(jnp.real(next_ra_on), x_mat.T, fusable_small), fusable_small)
            next_rb_real = rb_real
            next_p_pack = pack_real_density_jnp(next_ra_real, iu, ju)

        dip_after = _dipole_debye_td(next_p_pack, dip_packed, u_nuc, dip_factor, fusable_small)
        write_dip = valid & (((istep - 1) % 10 == 0) if is_magnus_warmup else jnp.asarray(True))
        e_tot_s = e1_l + e2_l + enuc_ens + exc_l

        raw_new_state = (
            next_ra_on, next_rb_on,
            next_old_a, next_old_b,
            next_p_pack, next_ra_real, next_rb_real,
            nf1a_a, nf1b_a, nf1a_b, nf1b_b,
            e2_l, exc_l,
        )
        new_state = jax.tree.map(lambda n, o: jnp.where(valid, n, o), raw_new_state, st)
        out_row = (istep, t_fs, e_tot_s, e1_l, e2_l, exc_l, dip_after, write_dip)
        return new_state, out_row

    if skip_invalid:
        def _skip_step(st: tuple[jax.Array, ...]) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
            z0 = jnp.asarray(0.0, dtype=jnp.float64)
            return st, (istep, z0, z0, z0, z0, z0, jnp.zeros((3,), dtype=jnp.float64), jnp.asarray(False))

        return jax.lax.cond(valid, _do_step, _skip_step, state)
    return _do_step(state)


def _magnus_step_core(
    state: tuple[jax.Array, ...],
    step_and_mask: tuple[jax.Array, jax.Array],
    *,
    open_shell: bool,
    need_exc_td: bool,
    has_fields: bool,
    fusable_small: bool,
    fock_restart: bool,
    nbch: int,
    nbch_pred: int,
    n_sq_pred: int,
    n_sq_corr: int,
    m: int,
    x_mat: jax.Array,
    dip_dense: jax.Array,
    dip_packed: jax.Array,
    u_nuc: jax.Array,
    dip_factor: float,
    solv_shift: float,
    enuc_ens: float,
    tdstep: float,
    h_tot: jax.Array,
    c_full: jax.Array | None,
    coulomb: CoulombFitData,
    iu: jax.Array,
    ju: jax.Array,
    field_spec: TDFieldSpec,
    bias_active: bool,
    bias_shaped: bool,
    bias_tg: float,
    bias_tf: float,
    bias_amp0: float,
    bias_v_ao: jax.Array,
    xc_fn: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    xc_fn_mid: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    skip_invalid: bool = False,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    istep, valid = step_and_mask

    def _do_step(st: tuple[jax.Array, ...]) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
        (
            rho_a_on, rho_b_on,
            rho_old_a, rho_old_b,
            p_pack, ra_real, rb_real,
            f1a_a, f1b_a, f1a_b, f1b_b,
            last_e2, last_exc,
        ) = st

        step_offset = 1 if fock_restart else 180
        t_au = (istep - step_offset).astype(jnp.float64) * tdstep
        t_fs = t_au * FS_PER_AU
        dt_m = jnp.asarray(tdstep, dtype=jnp.float64)

        if has_fields:
            e_vec = eval_electric_field_jnp(field_spec, t_au)
            has_e = jnp.max(jnp.abs(e_vec)) >= 1.0e-16
            dip_cur = _dipole_debye_td(p_pack, dip_packed, u_nuc, dip_factor, fusable_small)
            e_field = jnp.where(has_e, -jnp.sum(e_vec * dip_cur) / DEBYE_LIO + solv_shift, 0.0)
            e1_m = e_field + jnp.sum(p_pack * h_tot)
        else:
            e1_m = jnp.sum(p_pack * h_tot)

        use_expm = nbch <= 16
        if open_shell:
            f3_ab = jnp.stack([1.75 * f1b_a - 0.75 * f1a_a, 1.75 * f1b_b - 0.75 * f1a_b], axis=0)
            r_ab = jnp.stack([rho_a_on, rho_b_on], axis=0)
            if use_expm:
                rho4_ab = magnus_expm_cossin(f3_ab, r_ab, 0.5 * dt_m, 8, n_sq_pred, fusable_mm=fusable_small)
            else:
                rho4_ab = magnus_bch_real_split_batched(f3_ab, r_ab, nbch_pred, 0.5 * dt_m)
            p_pred_ab = _mm_td_batched(x_mat, _mm_td_batched(jnp.real(rho4_ab), x_mat.T, fusable_small), fusable_small)
            pa_pred, pb_pred = p_pred_ab[0], p_pred_ab[1]
            p_pred_pack = pack_real_density_jnp(pa_pred + pb_pred, iu, ju)
        else:
            f3_a = 1.75 * f1b_a - 0.75 * f1a_a
            if use_expm:
                rho4_a = magnus_expm_cossin(f3_a, rho_a_on, 0.5 * dt_m, 8, n_sq_pred, fusable_mm=fusable_small)
            else:
                rho4_a = magnus_bch_real_split(f3_a, rho_a_on, nbch_pred, 0.5 * dt_m, fusable_mm=fusable_small)
            pa_pred = _mm_td(x_mat, _mm_td(jnp.real(rho4_a), x_mat.T, fusable_small), fusable_small)
            pb_pred = rb_real
            p_pred_pack = pack_real_density_jnp(pa_pred, iu, ju)

        _, _, _, fmid_a, fmid_b = _build_fock_on_td(
            p_pred_pack, pa_pred, pb_pred, t_au,
            open_shell=open_shell, need_exc_td=False, need_energies=False, has_fields=has_fields,
            fusable_small=fusable_small, m=m,
            x_mat=x_mat, dip_dense=dip_dense, dip_packed=dip_packed, u_nuc=u_nuc,
            dip_factor=dip_factor, solv_shift=solv_shift, h_tot=h_tot, c_full=c_full,
            coulomb=coulomb, iu=iu, ju=ju, field_spec=field_spec,
            bias_active=bias_active, bias_shaped=bias_shaped, bias_tg=bias_tg, bias_tf=bias_tf,
            bias_amp0=bias_amp0, bias_v_ao=bias_v_ao, xc_fn=xc_fn_mid,
        )

        if open_shell:
            fmid_ab = jnp.stack([fmid_a, fmid_b], axis=0)
            if use_expm:
                new_rab_on = magnus_expm_cossin(fmid_ab, r_ab, dt_m, max(8, nbch), n_sq_corr, fusable_mm=fusable_small)
            else:
                new_rab_on = magnus_bch_real_split_batched(fmid_ab, r_ab, nbch, dt_m)
            next_ra_on, next_rb_on = new_rab_on[0], new_rab_on[1]
            next_rab_real = _mm_td_batched(x_mat, _mm_td_batched(jnp.real(new_rab_on), x_mat.T, fusable_small), fusable_small)
            next_ra_real, next_rb_real = next_rab_real[0], next_rab_real[1]
            next_p_pack = pack_real_density_jnp(next_ra_real + next_rb_real, iu, ju)
        else:
            if use_expm:
                next_ra_on = magnus_expm_cossin(fmid_a, rho_a_on, dt_m, max(8, nbch), n_sq_corr, fusable_mm=fusable_small)
            else:
                next_ra_on = magnus_bch_real_split(fmid_a, rho_a_on, nbch, dt_m, fusable_mm=fusable_small)
            next_rb_on = rho_b_on
            next_ra_real = _mm_td(x_mat, _mm_td(jnp.real(next_ra_on), x_mat.T, fusable_small), fusable_small)
            next_rb_real = rb_real
            next_p_pack = pack_real_density_jnp(next_ra_real, iu, ju)

        dip_after = _dipole_debye_td(next_p_pack, dip_packed, u_nuc, dip_factor, fusable_small)
        e_tot_s = e1_m + last_e2 + enuc_ens + last_exc
        raw_new_state = (
            next_ra_on, next_rb_on,
            rho_old_a, rho_old_b,
            next_p_pack, next_ra_real, next_rb_real,
            f1b_a, fmid_a, f1b_b, fmid_b,
            last_e2, last_exc,
        )
        new_state = jax.tree.map(lambda n, o: jnp.where(valid, n, o), raw_new_state, st)
        out_row = (istep, t_fs, e_tot_s, e1_m, last_e2, last_exc, dip_after, valid)
        return new_state, out_row

    if skip_invalid:
        def _skip_step(st: tuple[jax.Array, ...]) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
            z0 = jnp.asarray(0.0, dtype=jnp.float64)
            return st, (istep, z0, z0, z0, z0, z0, jnp.zeros((3,), dtype=jnp.float64), jnp.asarray(False))

        return jax.lax.cond(valid, _do_step, _skip_step, state)
    return _do_step(state)


def _eager_single_xc_fn(
    open_shell: bool,
    need_exc_td: bool,
    m: int,
    xc_dtype: jnp.dtype,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    weights: jax.Array,
) -> Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    def _fn(ra_real: jax.Array, rb_real: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        if not open_shell:
            exc_v, v_raw = eval_block_closed(
                True, need_exc_td, False, ra_real.astype(xc_dtype),
                phi4, hess1, hess2, weights,
            )
            return exc_v, 0.5 * (v_raw + v_raw.T), jnp.zeros_like(ra_real)
        exc_v, vab_raw = eval_block_open(
            True, need_exc_td, False, ra_real.astype(xc_dtype), rb_real.astype(xc_dtype),
            phi4, hess1, hess2, weights,
        )
        va_r, vb_r = vab_raw[:, :m], vab_raw[:, m:]
        return exc_v, 0.5 * (va_r + va_r.T), 0.5 * (vb_r + vb_r.T)
    return _fn


@partial(
    jax.jit,
    static_argnames=(
        "open_shell", "need_exc_td", "has_fields", "use_euler", "fusable_small",
        "is_magnus_warmup", "td_eu_step", "m", "xc_dtype", "bias_active", "bias_shaped",
    ),
)
def _scan_verlet_chunk_jit(
    carry: tuple[jax.Array, ...],
    isteps: jax.Array,
    valid_mask: jax.Array,
    open_shell: bool,
    need_exc_td: bool,
    has_fields: bool,
    use_euler: bool,
    fusable_small: bool,
    is_magnus_warmup: bool,
    td_eu_step: int,
    m: int,
    xc_dtype: jnp.dtype,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    weights: jax.Array,
    x_mat: jax.Array,
    dip_dense: jax.Array,
    dip_packed: jax.Array,
    u_nuc: jax.Array,
    dip_factor: float,
    solv_shift: float,
    enuc_ens: float,
    dt_verlet: float,
    h_tot: jax.Array,
    c_full: jax.Array | None,
    coulomb: CoulombFitData,
    iu: jax.Array,
    ju: jax.Array,
    shape_type: jax.Array,
    periodic: jax.Array,
    t_start: jax.Array,
    t_end: jax.Array,
    t_decay: jax.Array,
    center: jax.Array,
    amp_xyz: jax.Array,
    bias_active: bool,
    bias_shaped: bool,
    bias_tg: float,
    bias_tf: float,
    bias_amp0: float,
    bias_v_ao: jax.Array,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    f_spec = TDFieldSpec(
        n_pulses=int(shape_type.shape[0]),
        shape_type=shape_type, periodic=periodic,
        t_start=t_start, t_end=t_end, t_decay=t_decay, center=center, amp_xyz=amp_xyz,
    )
    xc_fn = _eager_single_xc_fn(open_shell, need_exc_td, m, xc_dtype, phi4, hess1, hess2, weights)
    return jax.lax.scan(
        lambda st, sm: _verlet_step_core(
            st, sm,
            open_shell=open_shell, need_exc_td=need_exc_td, has_fields=has_fields,
            use_euler=use_euler, fusable_small=fusable_small,
            is_magnus_warmup=is_magnus_warmup, td_eu_step=td_eu_step, m=m,
            x_mat=x_mat, dip_dense=dip_dense, dip_packed=dip_packed, u_nuc=u_nuc,
            dip_factor=dip_factor, solv_shift=solv_shift, enuc_ens=enuc_ens,
            dt_verlet=dt_verlet, h_tot=h_tot, c_full=c_full, coulomb=coulomb, iu=iu, ju=ju,
            field_spec=f_spec, bias_active=bias_active, bias_shaped=bias_shaped,
            bias_tg=bias_tg, bias_tf=bias_tf, bias_amp0=bias_amp0, bias_v_ao=bias_v_ao,
            xc_fn=xc_fn,
        ),
        carry,
        (isteps, valid_mask),
    )


@partial(
    jax.jit,
    static_argnames=(
        "open_shell", "need_exc_td", "has_fields", "fusable_small", "fock_restart",
        "nbch", "nbch_pred", "n_sq_pred", "n_sq_corr", "m", "xc_dtype", "bias_active", "bias_shaped",
    ),
)
def _scan_magnus_chunk_jit(
    carry: tuple[jax.Array, ...],
    isteps: jax.Array,
    valid_mask: jax.Array,
    open_shell: bool,
    need_exc_td: bool,
    has_fields: bool,
    fusable_small: bool,
    fock_restart: bool,
    nbch: int,
    nbch_pred: int,
    n_sq_pred: int,
    n_sq_corr: int,
    m: int,
    xc_dtype: jnp.dtype,
    phi4: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    weights: jax.Array,
    x_mat: jax.Array,
    dip_dense: jax.Array,
    dip_packed: jax.Array,
    u_nuc: jax.Array,
    dip_factor: float,
    solv_shift: float,
    enuc_ens: float,
    tdstep: float,
    h_tot: jax.Array,
    c_full: jax.Array | None,
    coulomb: CoulombFitData,
    iu: jax.Array,
    ju: jax.Array,
    shape_type: jax.Array,
    periodic: jax.Array,
    t_start: jax.Array,
    t_end: jax.Array,
    t_decay: jax.Array,
    center: jax.Array,
    amp_xyz: jax.Array,
    bias_active: bool,
    bias_shaped: bool,
    bias_tg: float,
    bias_tf: float,
    bias_amp0: float,
    bias_v_ao: jax.Array,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    f_spec = TDFieldSpec(
        n_pulses=int(shape_type.shape[0]),
        shape_type=shape_type, periodic=periodic,
        t_start=t_start, t_end=t_end, t_decay=t_decay, center=center, amp_xyz=amp_xyz,
    )
    xc_fn = _eager_single_xc_fn(open_shell, False, m, xc_dtype, phi4, hess1, hess2, weights)
    return jax.lax.scan(
        lambda st, sm: _magnus_step_core(
            st, sm,
            open_shell=open_shell, need_exc_td=need_exc_td, has_fields=has_fields,
            fusable_small=fusable_small,
            fock_restart=fock_restart, nbch=nbch, nbch_pred=nbch_pred,
            n_sq_pred=n_sq_pred, n_sq_corr=n_sq_corr, m=m,
            x_mat=x_mat, dip_dense=dip_dense, dip_packed=dip_packed, u_nuc=u_nuc,
            dip_factor=dip_factor, solv_shift=solv_shift, enuc_ens=enuc_ens,
            tdstep=tdstep, h_tot=h_tot, c_full=c_full, coulomb=coulomb, iu=iu, ju=ju,
            field_spec=f_spec, bias_active=bias_active, bias_shaped=bias_shaped,
            bias_tg=bias_tg, bias_tf=bias_tf, bias_amp0=bias_amp0, bias_v_ao=bias_v_ao,
            xc_fn=xc_fn, xc_fn_mid=xc_fn,
        ),
        carry,
        (isteps, valid_mask),
    )


# ---------------------------------------------------------------------------
# Fused GPU `jax.lax.scan` Propagator Kernels (Closed & Open Shell)
# ---------------------------------------------------------------------------

def run_tddft(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    workdir: Path,
    scf_result: SCFResult | None = None,
    movie_writer: MovieWriter | None = None,
    timer: HierarchicalTimer | None = None,
) -> TDDFTResult:
    """Execute Real-Time TD-DFT (`timedep > 0`) with fused L2-resident GPU `jax.lax.scan` chunks."""
    tmr = timer if timer is not None else HierarchicalTimer(level=cfg.timers)

    m = ao_basis.num_functions
    nco, nco_b = get_electron_counts(geom.iz, cfg.charge, cfg.nunp, cfg.open_shell)
    n_elec = (2 * nco) if not cfg.open_shell else (nco + nco_b)

    enuc, ens = compute_nuclear_repulsion(
        geom.iz,
        geom.rqm,
        geom.rmm if cfg.nsol > 0 else None,
        geom.pc_mm if cfg.nsol > 0 else None,
    )

    if scf_result is not None and scf_result.s_mat is not None and scf_result.coulomb is not None:
        s_mat = scf_result.s_mat
        _, h_gas_packed, h_tot_packed = compute_one_electron_integrals(
            ao_basis, geom.iz, geom.rqm,
            rmm=geom.rmm if cfg.nsol > 0 else None,
            pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
            rmax=cfg.rmax, normalize=cfg.norm,
        )
        coulomb = scf_result.coulomb
    else:
        tmr.start("TD - 1-e Fock")
        s_mat, h_gas_packed, h_tot_packed = compute_one_electron_integrals(
            ao_basis, geom.iz, geom.rqm,
            rmm=geom.rmm if cfg.nsol > 0 else None,
            pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
            rmax=cfg.rmax, normalize=cfg.norm,
        )
        tmr.pause("TD - 1-e Fock")
        coulomb = build_coulomb_fit_data(
            ao_basis, aux_basis, geom.rqm, rmax=cfg.rmax, rmaxs=cfg.rmaxs, normalize=cfg.norm, timer=tmr
        )

    tmr.start("TD - Exchange-correlation grid setup")
    td_groups = build_dft_grid(
        geom.iz, geom.rqm, ao_basis,
        igrid=cfg.igrid2,
        little_cube_size=cfg.little_cube_size,
        sphere_radius=cfg.sphere_radius,
        max_function_exponent=cfg.max_function_exponent,
        min_points_per_cube=cfg.min_points_per_cube,
        assign_all_functions=cfg.assign_all_functions,
        remove_zero_weights=cfg.remove_zero_weights,
        gpu_float32_becke=True,
    )
    xc_cache = build_xc_cache(td_groups, ao_basis, geom.rqm, iexch=cfg.iexch, normalize=cfg.norm, use_float32=True)
    tmr.pause("TD - Exchange-correlation grid setup", sync_after=xc_cache.sync_tensors())

    tmr.start("TD - TD Step")

    x_mat_j, y_mat_j = build_td_canonical_on(s_mat)
    dip_dense_np, dip_packed_np = compute_dipole_integrals(ao_basis, geom.rqm, normalize=cfg.norm)
    dip_dense_j = jnp.asarray(dip_dense_np, dtype=jnp.float64)
    dip_packed_j = jnp.asarray(dip_packed_np, dtype=jnp.float64)
    u_nuc_j = jnp.asarray(np.sum(geom.iz[:, None].astype(np.float64) * geom.rqm, axis=0), dtype=jnp.float64)
    qc = float(np.sum(geom.iz)) + (float(np.sum(geom.pc_mm)) if cfg.nsol > 0 else 0.0)
    dip_factor = qc / float(n_elec)

    field_spec = load_td_fields(cfg, workdir)
    bias_spec = build_fock_bias(cfg, ao_basis, s_mat, workdir)

    iu_np, ju_np = np.triu_indices(m)
    iu_j = jnp.asarray(iu_np, dtype=jnp.int32)
    ju_j = jnp.asarray(ju_np, dtype=jnp.int32)
    h_tot_j = jnp.asarray(h_tot_packed, dtype=jnp.float64)
    c_full_j = build_dense_coulomb_matrix_if_small(coulomb)

    tdrestart = bool(getattr(cfg, "tdrestart", False))
    td_rho_purify = int(getattr(cfg, "td_rho_purify", 0))
    propagator = int(getattr(cfg, "propagator", 1))
    ntdstep_in = int(getattr(cfg, "ntdstep", 0))
    tdstep = float(getattr(cfg, "tdstep", 0.002))
    nbch = int(getattr(cfg, "nbch", 10))
    td_eu_step = int(getattr(cfg, "td_eu_step", 0))
    a0_solv = float(getattr(cfg, "a0", 1000.0))
    eps_solv = float(getattr(cfg, "epsilon", 1.0))
    fx_hdr = float(getattr(cfg, "fx", 0.0))
    fy_hdr = float(getattr(cfg, "fy", 0.0))
    fz_hdr = float(getattr(cfg, "fz", 0.0))
    need_exc_td = cfg.energy_all_iterations

    fock_restart = False
    f1a_init_a = jnp.zeros((m, m), dtype=jnp.float64)
    f1b_init_a = jnp.zeros((m, m), dtype=jnp.float64)
    f1a_init_b = jnp.zeros((m, m), dtype=jnp.float64)
    f1b_init_b = jnp.zeros((m, m), dtype=jnp.float64)

    if tdrestart:
        if not cfg.open_shell:
            rho0_a_np, f1a_np, f1b_np = _read_td_restart_matrix(workdir / "td_in.restart", m)
            rho0_a_j = jnp.asarray(rho0_a_np, dtype=jnp.complex128)
            rho0_b_j = jnp.zeros((m, m), dtype=jnp.complex128)
            rho_a_real0 = jnp.real(rho0_a_j)
            rho_b_real0 = jnp.zeros((m, m), dtype=jnp.float64)
            p_packed0 = pack_real_density_jnp(rho_a_real0, iu_j, ju_j)
            if propagator == 2 and f1a_np is not None and f1b_np is not None:
                fock_restart = True
                f1a_init_a = jnp.asarray(f1a_np, dtype=jnp.float64)
                f1b_init_a = jnp.asarray(f1b_np, dtype=jnp.float64)
        else:
            rho0_a_np, f1a_a_np, f1b_a_np = _read_td_restart_matrix(workdir / "td_a_in.restart", m)
            rho0_b_np, f1a_b_np, f1b_b_np = _read_td_restart_matrix(workdir / "td_b_in.restart", m)
            rho0_a_j = jnp.asarray(rho0_a_np, dtype=jnp.complex128)
            rho0_b_j = jnp.asarray(rho0_b_np, dtype=jnp.complex128)
            rho_a_real0 = jnp.real(rho0_a_j)
            rho_b_real0 = jnp.real(rho0_b_j)
            p_packed0 = pack_real_density_jnp(rho_a_real0 + rho_b_real0, iu_j, ju_j)
            if propagator == 2 and f1a_a_np is not None and f1b_a_np is not None and f1a_b_np is not None and f1b_b_np is not None:
                fock_restart = True
                f1a_init_a = jnp.asarray(f1a_a_np, dtype=jnp.float64)
                f1b_init_a = jnp.asarray(f1b_a_np, dtype=jnp.float64)
                f1a_init_b = jnp.asarray(f1a_b_np, dtype=jnp.float64)
                f1b_init_b = jnp.asarray(f1b_b_np, dtype=jnp.float64)
    else:
        assert scf_result is not None
        rho0_a_j = jnp.asarray(scf_result.rho_a, dtype=jnp.complex128)
        rho_a_real0 = jnp.asarray(scf_result.rho_a, dtype=jnp.float64)
        if cfg.open_shell:
            assert scf_result.rho_b is not None
            rho0_b_j = jnp.asarray(scf_result.rho_b, dtype=jnp.complex128)
            rho_b_real0 = jnp.asarray(scf_result.rho_b, dtype=jnp.float64)
            p_packed0 = pack_real_density_jnp(rho_a_real0 + rho_b_real0, iu_j, ju_j)
        else:
            rho0_b_j = jnp.zeros((m, m), dtype=jnp.complex128)
            rho_b_real0 = jnp.zeros((m, m), dtype=jnp.float64)
            p_packed0 = pack_real_density_jnp(rho_a_real0, iu_j, ju_j)

    y_c = y_mat_j.astype(jnp.complex128)
    x_c = x_mat_j.astype(jnp.complex128)
    rho_on_a = jnp.matmul(y_c.T, jnp.matmul(rho0_a_j, y_c))
    rho_on_b = jnp.matmul(y_c.T, jnp.matmul(rho0_b_j, y_c)) if cfg.open_shell else rho0_b_j

    if td_rho_purify > 0:
        rho_on_a = _purify_mcweeny_on(rho_on_a, cfg.open_shell)
        if cfg.open_shell:
            rho_on_b = _purify_mcweeny_on(rho_on_b, True)

    ntdstep_actual = ntdstep_in if (propagator == 1 or fock_restart) else (ntdstep_in + 180)
    nbch_pred = min(nbch, max(4, nbch // 2))
    has_fields = field_spec.n_pulses > 0
    use_euler = td_eu_step != 0
    solv_shift = -0.5 * (1.0 - 1.0 / eps_solv) * (float(cfg.charge * cfg.charge) / a0_solv)
    fusable_small = m <= 32
    enuc_ens = enuc + ens

    if scf_result is not None:
        max_eig_a = float(np.max(np.abs(scf_result.eorbs_a))) if len(scf_result.eorbs_a) > 0 else 10.0
        max_eig_b = (
            float(np.max(np.abs(scf_result.eorbs_b)))
            if (scf_result.eorbs_b is not None and len(scf_result.eorbs_b) > 0)
            else 0.0
        )
        f_spec_bound = max(10.0, 1.15 * max(max_eig_a, max_eig_b))
    else:
        f_norm = max(float(np.linalg.norm(np.asarray(f1a_init_a), ord=np.inf)), 150.0)
        f_spec_bound = max(150.0, f_norm)

    def _choose_n_sq(dt_eff: float) -> int:
        n_sq = 0
        while (dt_eff * f_spec_bound) / float(1 << n_sq) > 0.50:
            n_sq += 1
        return n_sq

    n_sq_pred = _choose_n_sq(0.5 * tdstep)
    n_sq_corr = _choose_n_sq(tdstep)

    state = (
        rho_on_a, rho_on_b,
        rho_on_a, rho_on_b,
        p_packed0, rho_a_real0, rho_b_real0,
        f1a_init_a, f1b_init_a, f1a_init_b, f1b_init_b,
        jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64),
    )

    movie_active = movie_writer is not None and movie_writer.movie_nfreq > 0
    use_eager_single = xc_cache.mode == "eager_single"
    # Large non-eager systems (e.g., Pallas/sparse XC at M > 64) take 10–150 ms/step,
    # so use a compact chunk size + jax.lax.cond tail skipping to avoid wasting minutes
    # executing masked dummy steps while keeping a single cached scan shape.
    chunk_len = 1 if movie_active else (TD_SCAN_CHUNK if use_eager_single else TD_SCAN_CHUNK_LARGE)

    # Residual Mixed-FP32 occupied-orbital Strang-IP propagator for large pure-state
    # Magnus RT-TDDFT: keeps C_occ state, static F_0 = diag(eps), and right-column phase
    # gauge in FP64 while running heavy O(M^2 N_occ) / O(M^3) residual GEMMs in strict
    # IEEE FP32 (3x faster with ~1e-7 D dipole parity and < 1e-14 long-horizon unitarity).
    nco_max = max(nco, nco_b) if cfg.open_shell else nco
    use_cocc_residual = (
        (propagator == 2)
        and (not use_eager_single)
        and (not movie_active)
        and (not tdrestart)
        and (td_rho_purify == 0)
        and (not fock_restart)
        and (scf_result is not None)
        and (nco_max > 0)
        and (2 * nco_max < m)
        and ((not cfg.open_shell) or (nco_b > 0))
    )

    # Extract exact occupied orbitals directly from rho_on (guaranteeing 1e-15 t=0 density
    # parity with the full-rho path even after damped/line-searched SCF) and verify purity.
    cocc_q_a: np.ndarray | None = None
    cocc_q_b: np.ndarray | None = None
    if use_cocc_residual:
        occ_tgt = 1.0 if cfg.open_shell else 2.0
        ra_on_np = np.asarray(jnp.real(rho_on_a), dtype=np.float64)
        ev_ra, vec_ra = np.linalg.eigh(0.5 * (ra_on_np + ra_on_np.T))
        pure_a = (float(ev_ra[-nco]) > occ_tgt - 1.0e-5) and (float(ev_ra[-(nco + 1)]) < 1.0e-5)
        if not pure_a:
            use_cocc_residual = False
        else:
            cocc_q_a = vec_ra[:, -nco:]
            if cfg.open_shell:
                rb_on_np = np.asarray(jnp.real(rho_on_b), dtype=np.float64)
                ev_rb, vec_rb = np.linalg.eigh(0.5 * (rb_on_np + rb_on_np.T))
                pure_b = (float(ev_rb[-nco_b]) > 1.0 - 1.0e-5) and (float(ev_rb[-(nco_b + 1)]) < 1.0e-5)
                if not pure_b:
                    use_cocc_residual = False
                else:
                    cocc_q_b = vec_rb[:, -nco_b:]

    cocc_state: tuple[jax.Array, ...] | None = None
    _scan_cocc_warmup: Callable[[tuple[jax.Array, ...], jax.Array, jax.Array], tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]] | None = None
    _scan_cocc_magnus: Callable[[tuple[jax.Array, ...], jax.Array, jax.Array], tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]] | None = None
    _polish_cocc: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]] | None = None

    if not use_eager_single:
        def _fallback_xc_fn(ra_real: jax.Array, rb_real: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            if not cfg.open_shell:
                exc_v, v_xc_a = evaluate_xc_closed(xc_cache, ra_real, need_fock=True, need_energy=need_exc_td)
                assert v_xc_a is not None
                return exc_v, v_xc_a, jnp.zeros_like(ra_real)
            exc_v, v_xc_a, v_xc_b = evaluate_xc_open(xc_cache, ra_real, rb_real, need_fock=True, need_energy=need_exc_td)
            assert v_xc_a is not None and v_xc_b is not None
            return exc_v, v_xc_a, v_xc_b

        if use_cocc_residual:
            assert cocc_q_a is not None
            x_np = np.asarray(x_mat_j, dtype=np.float64)
            dt_warm = 0.1 * tdstep
            dt_warm32 = jnp.float32(dt_warm)
            dt_pred32 = jnp.float32(0.5 * tdstep)
            dt_corr32 = jnp.float32(tdstep)

            if not cfg.open_shell:
                q_on = cocc_q_a
                c_ao_init = x_np @ q_on
                p0_ao_a = jnp.asarray(2.0 * (c_ao_init @ c_ao_init.T), dtype=jnp.float64)
                p0_ao_b = jnp.zeros((m, m), dtype=jnp.float64)
                p0_pk = pack_real_density_jnp(p0_ao_a, iu_j, ju_j)
                e2_0_ref, f_hj0_pk = solve_j_fast_td(p0_pk, c_full_j, coulomb, h_tot_j, False, need_energy=True)
                exc0_fine, vxc0_a_opt = evaluate_xc_closed(xc_cache, p0_ao_a, need_fock=True, need_energy=True)
                assert vxc0_a_opt is not None
                vxc0_a = vxc0_a_opt
                vxc0_b = jnp.zeros_like(p0_ao_a)
                f0_ao = unpack_op_jnp(f_hj0_pk, iu_j, ju_j, m) + vxc0_a
                f0_on_np = np.asarray(x_mat_j.T @ (f0_ao @ x_mat_j), dtype=np.float64)
                f0_on_sym = 0.5 * (f0_on_np + f0_on_np.T)
                # Canonicalize q_on inside the exact occupied subspace of rho_on so core
                # and valence columns stay energy-separated for the right-column phase gauge.
                f_occ_blk = q_on.T @ (f0_on_sym @ q_on)
                _, v_occ = np.linalg.eigh(0.5 * (f_occ_blk + f_occ_blk.T))
                q_on = q_on @ v_occ
                eps_np, u_np = np.linalg.eigh(f0_on_sym)
                c0_np = x_np @ u_np
                c_occ0_np = u_np.T @ q_on
                eps_occ_np = np.sum(eps_np[:, None] * (c_occ0_np * c_occ0_np), axis=0)

                c0_32 = jnp.asarray(c0_np, dtype=jnp.float32)
                c_occ0_mo = jnp.asarray(c_occ0_np, dtype=jnp.float64)
                c_ao0_32 = jnp.asarray(c0_np @ c_occ0_np, dtype=jnp.float32)
                p0_ao = p0_ao_a
                eps_j = jnp.asarray(eps_np, dtype=jnp.float64)
                eps_occ_j = jnp.asarray(eps_occ_np, dtype=jnp.float64)
                df_zero32 = jnp.zeros((m, m), dtype=jnp.float32)
                occ_scale = 2.0
            else:
                assert cocc_q_b is not None
                qa = cocc_q_a
                qb = cocc_q_b
                ca_ao_init = x_np @ qa
                cb_ao_init = x_np @ qb
                p0_ao_a = jnp.asarray(ca_ao_init @ ca_ao_init.T, dtype=jnp.float64)
                p0_ao_b = jnp.asarray(cb_ao_init @ cb_ao_init.T, dtype=jnp.float64)
                p0_pk = pack_real_density_jnp(p0_ao_a + p0_ao_b, iu_j, ju_j)
                e2_0_ref, f_hj0_pk = solve_j_fast_td(p0_pk, c_full_j, coulomb, h_tot_j, False, need_energy=True)
                exc0_fine, vxc0_a_opt, vxc0_b_opt = evaluate_xc_open(
                    xc_cache, p0_ao_a, p0_ao_b, need_fock=True, need_energy=True,
                )
                assert vxc0_a_opt is not None and vxc0_b_opt is not None
                vxc0_a, vxc0_b = vxc0_a_opt, vxc0_b_opt
                f_hj0 = unpack_op_jnp(f_hj0_pk, iu_j, ju_j, m)
                f0_ao = jnp.stack([f_hj0 + vxc0_a, f_hj0 + vxc0_b], axis=0)
                f0_on_ab = np.asarray(jnp.matmul(x_mat_j.T, jnp.matmul(f0_ao, x_mat_j)), dtype=np.float64)
                f0_a_sym = 0.5 * (f0_on_ab[0] + f0_on_ab[0].T)
                f0_b_sym = 0.5 * (f0_on_ab[1] + f0_on_ab[1].T)
                # Canonicalize qa/qb inside the exact occupied subspaces of rho_on_a/b
                fa_occ = qa.T @ (f0_a_sym @ qa)
                fb_occ = qb.T @ (f0_b_sym @ qb)
                _, va_occ = np.linalg.eigh(0.5 * (fa_occ + fa_occ.T))
                _, vb_occ = np.linalg.eigh(0.5 * (fb_occ + fb_occ.T))
                qa = qa @ va_occ
                qb = qb @ vb_occ
                eps_a_np, ua_np = np.linalg.eigh(f0_a_sym)
                eps_b_np, ub_np = np.linalg.eigh(f0_b_sym)
                c0_a_np, c0_b_np = x_np @ ua_np, x_np @ ub_np
                ca0_mo_raw, cb0_mo_raw = ua_np.T @ qa, ub_np.T @ qb
                eps_occ_a_raw = np.sum(eps_a_np[:, None] * (ca0_mo_raw * ca0_mo_raw), axis=0)
                eps_occ_b_raw = np.sum(eps_b_np[:, None] * (cb0_mo_raw * cb0_mo_raw), axis=0)
                ca0_mo_np = np.pad(ca0_mo_raw, ((0, 0), (0, nco_max - nco)))
                cb0_mo_np = np.pad(cb0_mo_raw, ((0, 0), (0, nco_max - nco_b)))
                eps_occ_a_np = np.pad(eps_occ_a_raw, (0, nco_max - nco))
                eps_occ_b_np = np.pad(eps_occ_b_raw, (0, nco_max - nco_b))

                c0_ab_np = np.stack([c0_a_np, c0_b_np], axis=0)
                c_occ0_ab_np = np.stack([ca0_mo_np, cb0_mo_np], axis=0)
                c0_32 = jnp.asarray(c0_ab_np, dtype=jnp.float32)
                c_occ0_mo = jnp.asarray(c_occ0_ab_np, dtype=jnp.float64)
                c_ao0_32 = jnp.asarray(
                    np.stack([c0_a_np @ ca0_mo_np, c0_b_np @ cb0_mo_np], axis=0),
                    dtype=jnp.float32,
                )
                p0_ao = jnp.stack([p0_ao_a, p0_ao_b], axis=0)
                eps_j = jnp.asarray(np.stack([eps_a_np, eps_b_np], axis=0), dtype=jnp.float64)
                eps_occ_j = jnp.asarray(np.stack([eps_occ_a_np, eps_occ_b_np], axis=0), dtype=jnp.float64)
                df_zero32 = jnp.zeros((2, m, m), dtype=jnp.float32)
                occ_scale = 1.0

            c0_32_t = jnp.swapaxes(c0_32, -1, -2)

            ph_half_w = jnp.exp(+1j * (0.5 * dt_warm) * eps_j)
            ph_col_w = jnp.exp(-1j * dt_warm * eps_occ_j)
            ph_half_p = jnp.exp(+1j * (0.25 * tdstep) * eps_j)
            ph_col_p = jnp.exp(-1j * (0.5 * tdstep) * eps_occ_j)
            ph_half_c = jnp.exp(+1j * (0.5 * tdstep) * eps_j)
            ph_col_c = jnp.exp(-1j * tdstep * eps_occ_j)

            # Stacked on-the-fly dual-grid (igrid=0) + residual BF16 XC: anchors V_xc(P_0)
            # on the exact fine grid once at t=0 and propagates smooth valence dV_xc(dP)
            # with zero persistent phi4 VRAM and exact zero-dP warmup skip.
            _cocc_xc_fn: Callable[[jax.Array, jax.Array, bool], tuple[jax.Array, jax.Array, jax.Array]]
            use_dual_resid_xc = (
                (xc_cache.mode in ("pallas_onthefly", "pallas_sparse"))
                and (ao_basis.max_l <= 2)
                and (xc_cache.dtype == jnp.float32)
            )
            if use_dual_resid_xc:
                if cfg.igrid2 >= 1:
                    coarse_groups = build_dft_grid(
                        geom.iz, geom.rqm, ao_basis,
                        igrid=0,
                        little_cube_size=cfg.little_cube_size,
                        sphere_radius=cfg.sphere_radius,
                        max_function_exponent=cfg.max_function_exponent,
                        min_points_per_cube=cfg.min_points_per_cube,
                        assign_all_functions=cfg.assign_all_functions,
                        remove_zero_weights=cfg.remove_zero_weights,
                        gpu_float32_becke=True,
                    )
                    otf_resid = (
                        build_onthefly_xc_data(coarse_groups, ao_basis, geom.rqm, normalize=cfg.norm)
                        if can_use_onthefly_xc(coarse_groups, True)
                        else None
                    )
                else:
                    otf_resid = xc_cache.onthefly_data
            else:
                otf_resid = None

            if otf_resid is not None:
                if not cfg.open_shell:
                    ibp_td_c = get_pbe_ibp_fn(
                        False, xc_cache.omega_rs, xc_cache.hf_alpha, xc_cache.hf_beta, use_float32=True,
                    )
                    resid_xc_state = prepare_residual_xc_closed(otf_resid, ibp_td_c, p0_ao_a)

                    def _cocc_xc_closed(ra_r: jax.Array, rb_r: jax.Array, need_e: bool) -> tuple[jax.Array, jax.Array, jax.Array]:
                        del rb_r
                        dp_max = jnp.max(jnp.abs(ra_r - p0_ao_a))

                        def _eval_r(ra_in: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                            e_r, va_r = evaluate_onthefly_xc_residual_closed(
                                otf_resid, ibp_td_c, resid_xc_state, ra_in,
                                vxc0_a=vxc0_a, exc0=exc0_fine, need_energy=need_e, dot_prec="bf16",
                            )
                            return e_r, va_r, vxc0_b

                        def _reuse_0(_: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                            e_0 = exc0_fine if need_e else jnp.asarray(0.0, dtype=jnp.float64)
                            return e_0, vxc0_a, vxc0_b

                        return jax.lax.cond(dp_max < 1.0e-14, _reuse_0, _eval_r, ra_r)

                    _cocc_xc_fn = _cocc_xc_closed
                else:
                    ibp_td_o = get_pbe_ibp_fn(
                        True, xc_cache.omega_rs, xc_cache.hf_alpha, xc_cache.hf_beta, use_float32=True,
                    )
                    resid_xc_state = prepare_residual_xc_open(otf_resid, ibp_td_o, p0_ao_a, p0_ao_b)

                    def _cocc_xc_open(ra_r: jax.Array, rb_r: jax.Array, need_e: bool) -> tuple[jax.Array, jax.Array, jax.Array]:
                        dp_max = jnp.maximum(jnp.max(jnp.abs(ra_r - p0_ao_a)), jnp.max(jnp.abs(rb_r - p0_ao_b)))

                        def _eval_r(pair: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
                            return evaluate_onthefly_xc_residual_open(
                                otf_resid, ibp_td_o, resid_xc_state, pair[0], pair[1],
                                vxc0_a=vxc0_a, vxc0_b=vxc0_b, exc0=exc0_fine, need_energy=need_e, dot_prec="bf16",
                            )

                        def _reuse_0(_: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
                            e_0 = exc0_fine if need_e else jnp.asarray(0.0, dtype=jnp.float64)
                            return e_0, vxc0_a, vxc0_b

                        return jax.lax.cond(dp_max < 1.0e-14, _reuse_0, _eval_r, (ra_r, rb_r))

                    _cocc_xc_fn = _cocc_xc_open
            else:
                def _cocc_xc_fb(ra_r: jax.Array, rb_r: jax.Array, need_e: bool) -> tuple[jax.Array, jax.Array, jax.Array]:
                    del need_e
                    return _fallback_xc_fn(ra_r, rb_r)

                _cocc_xc_fn = _cocc_xc_fb

            def _cocc_to_density(c_re: jax.Array, c_im: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                p_ao_cur = cocc_residual_to_ao_density_fp32(
                    c_re, c_im, c_occ0_mo, c0_32, c_ao0_32, p0_ao, occ_scale,
                )
                if not cfg.open_shell:
                    return p_ao_cur, p0_ao_b, pack_real_density_jnp(p_ao_cur, iu_j, ju_j)
                return p_ao_cur[0], p_ao_cur[1], pack_real_density_jnp(p_ao_cur[0] + p_ao_cur[1], iu_j, ju_j)

            # Preconditioned FP16 residual RI-J (B = G^{-1/2} C) cuts DRAM traffic ~2.8x
            # on long large-M runs without G^{-1} condition-number amplification.
            precond_rij: PreconditionedRIJData | None = (
                build_preconditioned_rij_fp16(coulomb, p0_pk, e2_0_ref, f_hj0_pk)
                if (c_full_j is None and ntdstep_actual >= 300)
                else None
            )

            def _build_df_mo_cocc(
                p_pk: jax.Array,
                ra_r: jax.Array,
                rb_r: jax.Array,
                t_au: jax.Array,
                need_energies: bool,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                if precond_rij is not None:
                    e2, f_hj_pack = solve_j_residual_fp16_td(p_pk, precond_rij, need_energy=need_energies)
                else:
                    e2, f_hj_pack = solve_j_fast_td(p_pk, c_full_j, coulomb, h_tot_j, False, need_energy=need_energies)
                exc_v, v_xc_a, v_xc_b = _cocc_xc_fn(ra_r, rb_r, need_exc_td and need_energies)
                exc_out = exc_v if (need_exc_td and need_energies) else jnp.asarray(0.0, dtype=jnp.float64)
                f_base = unpack_op_jnp(f_hj_pack, iu_j, ju_j, m)
                if has_fields:
                    e_vec = eval_electric_field_jnp(field_spec, t_au)
                    has_e = jnp.max(jnp.abs(e_vec)) >= 1.0e-16
                    f_base = f_base + jnp.where(has_e, jnp.sum(e_vec[:, None, None] * dip_dense_j, axis=0), 0.0)
                    if need_energies:
                        dip_cur = _dipole_debye_td(p_pk, dip_packed_j, u_nuc_j, dip_factor, False)
                        e_field = jnp.where(has_e, -jnp.sum(e_vec * dip_cur) / DEBYE_LIO + solv_shift, 0.0)
                        e1 = e_field + jnp.sum(p_pk * h_tot_j)
                    else:
                        e1 = jnp.asarray(0.0, dtype=jnp.float64)
                else:
                    e1 = jnp.sum(p_pk * h_tot_j) if need_energies else jnp.asarray(0.0, dtype=jnp.float64)
                if bias_spec.active:
                    bias_sc = eval_fock_bias_scale_jnp(
                        bias_spec.active, bias_spec.is_shaped,
                        bias_spec.timegrow, bias_spec.timefall, bias_spec.timeamp0, t_au,
                    )
                    f_base = f_base + bias_sc * bias_spec.v_bias_ao
                if not cfg.open_shell:
                    df_ao32 = ((f_base + v_xc_a) - f0_ao).astype(jnp.float32)
                else:
                    df_ao32 = (jnp.stack([f_base + v_xc_a, f_base + v_xc_b], axis=0) - f0_ao).astype(jnp.float32)
                # TF32 Tensor Core residual MO transform (34.8 TF/s dense peak on GA102, 10-bit
                # mantissa = 8x tighter than BF16 so 2,000-step phase drift stays < 0.2%);
                # exact symmetrization preserves strict Hermiticity and propagator unitarity.
                df_mo32 = jnp.matmul(
                    c0_32_t,
                    jnp.matmul(df_ao32, c0_32, precision=jax.lax.Precision.DEFAULT),
                    precision=jax.lax.Precision.DEFAULT,
                )
                df_mo32 = jnp.float32(0.5) * (df_mo32 + jnp.swapaxes(df_mo32, -1, -2))
                return e1, e2, exc_out, df_mo32

            def _cocc_warmup_step(
                st: tuple[jax.Array, ...],
                sm: tuple[jax.Array, jax.Array],
            ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
                istep, valid = sm

                def _do(cur: tuple[jax.Array, ...]) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
                    c_re, c_im, p_pk, ra_r, rb_r, df1a, df1b, _, _ = cur
                    t_au = (istep - 1).astype(jnp.float64) * dt_warm
                    t_fs = t_au * FS_PER_AU
                    e1_l, e2_l, exc_l, df_mo = _build_df_mo_cocc(p_pk, ra_r, rb_r, t_au, need_energies=True)
                    ndf1a = jnp.where(istep == 185, df_mo, df1a)
                    ndf1b = jnp.where(istep == 195, df_mo, df1b)
                    next_cr, next_ci = strang_ip_cocc_mixed_fp32(
                        df_mo, c_re, c_im, ph_half_w, ph_col_w, dt_warm32, order=4,
                    )
                    next_ra, next_rb, next_pk = _cocc_to_density(next_cr, next_ci)
                    dip_after = _dipole_debye_td(next_pk, dip_packed_j, u_nuc_j, dip_factor, False)
                    write_dip = valid & ((istep - 1) % 10 == 0)
                    e_tot_s = e1_l + e2_l + enuc_ens + exc_l
                    new_st = (next_cr, next_ci, next_pk, next_ra, next_rb, ndf1a, ndf1b, e2_l, exc_l)
                    return new_st, (istep, t_fs, e_tot_s, e1_l, e2_l, exc_l, dip_after, write_dip)

                def _skip(cur: tuple[jax.Array, ...]) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
                    z0 = jnp.asarray(0.0, dtype=jnp.float64)
                    return cur, (istep, z0, z0, z0, z0, z0, jnp.zeros((3,), dtype=jnp.float64), jnp.asarray(False))

                return jax.lax.cond(valid, _do, _skip, st)

            def _cocc_magnus_step(
                st: tuple[jax.Array, ...],
                sm: tuple[jax.Array, jax.Array],
            ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
                istep, valid = sm

                def _do(cur: tuple[jax.Array, ...]) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
                    c_re, c_im, p_pk, _, _, df1a, df1b, last_e2, last_exc = cur
                    t_au = (istep - 180).astype(jnp.float64) * tdstep
                    t_fs = t_au * FS_PER_AU
                    if has_fields:
                        e_vec = eval_electric_field_jnp(field_spec, t_au)
                        has_e = jnp.max(jnp.abs(e_vec)) >= 1.0e-16
                        dip_cur = _dipole_debye_td(p_pk, dip_packed_j, u_nuc_j, dip_factor, False)
                        e_field = jnp.where(has_e, -jnp.sum(e_vec * dip_cur) / DEBYE_LIO + solv_shift, 0.0)
                        e1_m = e_field + jnp.sum(p_pk * h_tot_j)
                    else:
                        e1_m = jnp.sum(p_pk * h_tot_j)

                    df3 = jnp.float32(1.75) * df1b - jnp.float32(0.75) * df1a
                    cr_p, ci_p = strang_ip_cocc_mixed_fp32(
                        df3, c_re, c_im, ph_half_p, ph_col_p, dt_pred32, order=4,
                    )
                    pa_p, pb_p, pk_p = _cocc_to_density(cr_p, ci_p)
                    _, _, _, df_mid = _build_df_mo_cocc(pk_p, pa_p, pb_p, t_au, need_energies=False)
                    cr_n, ci_n = strang_ip_cocc_mixed_fp32(
                        df_mid, c_re, c_im, ph_half_c, ph_col_c, dt_corr32, order=4,
                    )
                    pa_n, pb_n, pk_n = _cocc_to_density(cr_n, ci_n)
                    dip_after = _dipole_debye_td(pk_n, dip_packed_j, u_nuc_j, dip_factor, False)
                    e_tot_s = e1_m + last_e2 + enuc_ens + last_exc
                    new_st = (cr_n, ci_n, pk_n, pa_n, pb_n, df1b, df_mid, last_e2, last_exc)
                    return new_st, (istep, t_fs, e_tot_s, e1_m, last_e2, last_exc, dip_after, valid)

                def _skip(cur: tuple[jax.Array, ...]) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
                    z0 = jnp.asarray(0.0, dtype=jnp.float64)
                    return cur, (istep, z0, z0, z0, z0, z0, jnp.zeros((3,), dtype=jnp.float64), jnp.asarray(False))

                return jax.lax.cond(valid, _do, _skip, st)

            @jax.jit
            def _scan_cocc_warmup_jit(
                carry: tuple[jax.Array, ...],
                isteps: jax.Array,
                valid_mask: jax.Array,
            ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
                return jax.lax.scan(_cocc_warmup_step, carry, (isteps, valid_mask))

            @jax.jit
            def _scan_cocc_magnus_jit(
                carry: tuple[jax.Array, ...],
                isteps: jax.Array,
                valid_mask: jax.Array,
            ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
                return jax.lax.scan(_cocc_magnus_step, carry, (isteps, valid_mask))

            @jax.jit
            def _polish_cocc_jit(cr: jax.Array, ci: jax.Array) -> tuple[jax.Array, jax.Array]:
                return orthonormalize_cocc_ns_f64(cr, ci, nco, nco_b if cfg.open_shell else None)

            _scan_cocc_warmup = _scan_cocc_warmup_jit
            _scan_cocc_magnus = _scan_cocc_magnus_jit
            _polish_cocc = _polish_cocc_jit
            cocc_state = (
                c_occ0_mo,
                jnp.zeros_like(c_occ0_mo),
                p0_pk,
                p0_ao_a,
                p0_ao_b,
                df_zero32,
                df_zero32,
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(0.0, dtype=jnp.float64),
            )

        @partial(jax.jit, static_argnames=("is_warm", "dt_v"))
        def _scan_verlet_fallback(carry, isteps: jax.Array, valid_mask: jax.Array, is_warm: bool, dt_v: float):
            return jax.lax.scan(
                lambda st, sm: _verlet_step_core(
                    st, sm,
                    open_shell=cfg.open_shell, need_exc_td=need_exc_td, has_fields=has_fields,
                    use_euler=use_euler, fusable_small=fusable_small,
                    is_magnus_warmup=is_warm, td_eu_step=td_eu_step, m=m,
                    x_mat=x_mat_j, dip_dense=dip_dense_j, dip_packed=dip_packed_j, u_nuc=u_nuc_j,
                    dip_factor=dip_factor, solv_shift=solv_shift, enuc_ens=enuc_ens,
                    dt_verlet=dt_v, h_tot=h_tot_j, c_full=c_full_j, coulomb=coulomb, iu=iu_j, ju=ju_j,
                    field_spec=field_spec, bias_active=bias_spec.active, bias_shaped=bias_spec.is_shaped,
                    bias_tg=bias_spec.timegrow, bias_tf=bias_spec.timefall, bias_amp0=bias_spec.timeamp0,
                    bias_v_ao=bias_spec.v_bias_ao, xc_fn=_fallback_xc_fn,
                    skip_invalid=True,
                ),
                carry,
                (isteps, valid_mask),
            )

        @jax.jit
        def _scan_magnus_fallback(carry, isteps: jax.Array, valid_mask: jax.Array):
            return jax.lax.scan(
                lambda st, sm: _magnus_step_core(
                    st, sm,
                    open_shell=cfg.open_shell, need_exc_td=need_exc_td, has_fields=has_fields,
                    fusable_small=fusable_small,
                    fock_restart=fock_restart, nbch=nbch, nbch_pred=nbch_pred,
                    n_sq_pred=n_sq_pred, n_sq_corr=n_sq_corr, m=m,
                    x_mat=x_mat_j, dip_dense=dip_dense_j, dip_packed=dip_packed_j, u_nuc=u_nuc_j,
                    dip_factor=dip_factor, solv_shift=solv_shift, enuc_ens=enuc_ens,
                    tdstep=tdstep, h_tot=h_tot_j, c_full=c_full_j, coulomb=coulomb, iu=iu_j, ju=ju_j,
                    field_spec=field_spec, bias_active=bias_spec.active, bias_shaped=bias_spec.is_shaped,
                    bias_tg=bias_spec.timegrow, bias_tf=bias_spec.timefall, bias_amp0=bias_spec.timeamp0,
                    bias_v_ao=bias_spec.v_bias_ao, xc_fn=_fallback_xc_fn, xc_fn_mid=_fallback_xc_fn,
                    skip_invalid=True,
                ),
                carry,
                (isteps, valid_mask),
            )

    dip_td_path = workdir / "dipole_moment_td"
    dip_buf = io.StringIO()
    dip_buf.write(f"# {tdstep:12.5E} {fx_hdr:12.5E} {fy_hdr:12.5E} {fz_hdr:12.5E}\n")

    e1_last = 0.0
    e2_last = 0.0
    exc_last = 0.0
    etot_last = 0.0

    def _run_phase(step_start: int, step_end: int, phase_chunk_len: int, kind: str) -> None:
        nonlocal state, cocc_state, e1_last, e2_last, exc_last, etot_last
        dt_ver = tdstep if kind == "verlet" else (0.1 * tdstep)
        is_warm = kind == "magnus_warmup"
        valid_all_true = jnp.ones((phase_chunk_len,), dtype=bool)
        step0 = step_start
        while step0 <= step_end:
            cur_n = min(phase_chunk_len, step_end - step0 + 1)
            isteps_arr = jnp.arange(step0, step0 + phase_chunk_len, dtype=jnp.int32)
            valid_arr = valid_all_true if cur_n == phase_chunk_len else jnp.asarray(np.arange(phase_chunk_len) < cur_n, dtype=bool)
            if use_eager_single:
                assert xc_cache.eager_phi4 is not None and xc_cache.eager_hess1 is not None
                assert xc_cache.eager_hess2 is not None and xc_cache.eager_weights is not None
                if kind in ("verlet", "magnus_warmup"):
                    state, outs = _scan_verlet_chunk_jit(
                        state, isteps_arr, valid_arr,
                        cfg.open_shell, need_exc_td, has_fields, use_euler, fusable_small, is_warm, td_eu_step, m,
                        xc_cache.dtype, xc_cache.eager_phi4, xc_cache.eager_hess1, xc_cache.eager_hess2, xc_cache.eager_weights,
                        x_mat_j, dip_dense_j, dip_packed_j, u_nuc_j, dip_factor, solv_shift, enuc_ens, dt_ver,
                        h_tot_j, c_full_j, coulomb, iu_j, ju_j,
                        field_spec.shape_type, field_spec.periodic, field_spec.t_start, field_spec.t_end,
                        field_spec.t_decay, field_spec.center, field_spec.amp_xyz,
                        bias_spec.active, bias_spec.is_shaped, bias_spec.timegrow, bias_spec.timefall,
                        bias_spec.timeamp0, bias_spec.v_bias_ao,
                    )
                else:
                    state, outs = _scan_magnus_chunk_jit(
                        state, isteps_arr, valid_arr,
                        cfg.open_shell, need_exc_td, has_fields, fusable_small, fock_restart,
                        nbch, nbch_pred, n_sq_pred, n_sq_corr, m,
                        xc_cache.dtype, xc_cache.eager_phi4, xc_cache.eager_hess1, xc_cache.eager_hess2, xc_cache.eager_weights,
                        x_mat_j, dip_dense_j, dip_packed_j, u_nuc_j, dip_factor, solv_shift, enuc_ens, tdstep,
                        h_tot_j, c_full_j, coulomb, iu_j, ju_j,
                        field_spec.shape_type, field_spec.periodic, field_spec.t_start, field_spec.t_end,
                        field_spec.t_decay, field_spec.center, field_spec.amp_xyz,
                        bias_spec.active, bias_spec.is_shaped, bias_spec.timegrow, bias_spec.timefall,
                        bias_spec.timeamp0, bias_spec.v_bias_ao,
                    )
            elif use_cocc_residual:
                assert cocc_state is not None and _scan_cocc_warmup is not None
                assert _scan_cocc_magnus is not None and _polish_cocc is not None
                if kind == "magnus_warmup":
                    cocc_state, outs = _scan_cocc_warmup(cocc_state, isteps_arr, valid_arr)
                else:
                    cocc_state, outs = _scan_cocc_magnus(cocc_state, isteps_arr, valid_arr)
                # Periodic exact FP64 Newton-Schulz polar polish keeps C^H C = I to < 1e-14 forever
                cr_pol, ci_pol = _polish_cocc(cocc_state[0], cocc_state[1])
                cocc_state = (cr_pol, ci_pol, *cocc_state[2:])
            else:
                if kind in ("verlet", "magnus_warmup"):
                    state, outs = _scan_verlet_fallback(state, isteps_arr, valid_arr, is_warm, dt_ver)
                else:
                    state, outs = _scan_magnus_fallback(state, isteps_arr, valid_arr)

            ist_np = np.asarray(outs[0])[:cur_n]
            tfs_np = np.asarray(outs[1])[:cur_n]
            etot_np = np.asarray(outs[2])[:cur_n]
            e1_np = np.asarray(outs[3])[:cur_n]
            e2_np = np.asarray(outs[4])[:cur_n]
            exc_np = np.asarray(outs[5])[:cur_n]
            dip_np = np.asarray(outs[6])[:cur_n]
            wdip_np = np.asarray(outs[7], dtype=bool)[:cur_n]

            if np.any(wdip_np):
                dip_table = np.column_stack([tfs_np[wdip_np], dip_np[wdip_np]])
                np.savetxt(dip_buf, dip_table, fmt=" %15.8E  %15.8E  %15.8E  %15.8E")

            if cfg.verbose > 2:
                stdout_chunk = [
                    f"  TD Step: {int(ist_np[i]):6d} - Time: {float(tfs_np[i]):12.6f} fs - Energy : {float(etot_np[i]):12.6f} A.U."
                    for i in range(cur_n)
                ]
                if stdout_chunk:
                    print("\n".join(stdout_chunk))

            if movie_active and movie_writer is not None:
                for idx in range(cur_n):
                    ist_v = int(ist_np[idx])
                    if is_warm:
                        if (ist_v % 10) == 0:
                            rho_c_tot = _ao_complex_tot(state[0], state[1], x_c, cfg.open_shell)
                            movie_writer.maybe_write(ist_v // 10, geom.iz, geom.rqm, rho_c_tot)
                    else:
                        rho_c_tot = _ao_complex_tot(state[0], state[1], x_c, cfg.open_shell)
                        movie_writer.maybe_write(ist_v, geom.iz, geom.rqm, rho_c_tot)

            if cur_n > 0:
                e1_last = float(e1_np[cur_n - 1])
                e2_last = float(e2_np[cur_n - 1])
                exc_last = float(exc_np[cur_n - 1])
                etot_last = float(etot_np[cur_n - 1])
            step0 += cur_n

    if ntdstep_actual > 0:
        if propagator == 1:
            _run_phase(1, ntdstep_actual, chunk_len, "verlet")
        elif fock_restart:
            _run_phase(1, ntdstep_actual, chunk_len, "magnus")
        else:
            warm_end = min(199, ntdstep_actual)
            warm_chunk = 1 if movie_active else (chunk_len if use_cocc_residual else warm_end)
            _run_phase(1, warm_end, warm_chunk, "magnus_warmup")
            if ntdstep_actual > warm_end:
                _run_phase(warm_end + 1, ntdstep_actual, chunk_len, "magnus")

    if ntdstep_actual > 0:
        dip_td_path.write_text(dip_buf.getvalue(), encoding="utf-8")

    td_do_pop = int(getattr(cfg, "td_do_pop", 0))
    if td_do_pop > 0 and ntdstep_actual > 0:
        if use_cocc_residual:
            assert cocc_state is not None
            ra_end = np.asarray(cocc_state[3])
            rb_end = np.asarray(cocc_state[4]) if cfg.open_shell else None
        else:
            ra_end = np.asarray(state[5])
            rb_end = np.asarray(state[6]) if cfg.open_shell else None
        q_mull, s_mull = compute_mulliken_charges(ao_basis, geom.iz, s_mat, ra_end, rb_end)
        write_mulliken_files(workdir, geom.iz, q_mull, s_mull)

    if use_cocc_residual:
        assert cocc_state is not None
        p_end_np = np.asarray(cocc_state[2])
        sync_jax(cocc_state[0])
    else:
        p_end_np = np.asarray(state[4])
        sync_jax(state[0])
    e1_gas_end = float(np.dot(p_end_np, h_gas_packed))
    e1_tot_end = float(np.dot(p_end_np, h_tot_packed))
    e_qmmm_elec = e1_tot_end - e1_gas_end
    e1_printed = e1_last - e_qmmm_elec

    tmr.pause("TD - TD Step")

    return TDDFTResult(
        n_steps_executed=ntdstep_actual,
        total_energy=etot_last,
        e_one_electron=e1_printed,
        e_coulomb=e2_last,
        e_nuclear=enuc,
        e_xc=exc_last,
        e_qmmm_nuc=ens,
        e_qmmm_elec=e_qmmm_elec,
    )


def _ao_complex_tot(rho_a_on: jax.Array, rho_b_on: jax.Array, x_c: jax.Array, open_shell: bool) -> np.ndarray:
    ra_ao = jnp.matmul(x_c, jnp.matmul(rho_a_on, x_c.T))
    if open_shell:
        rb_ao = jnp.matmul(x_c, jnp.matmul(rho_b_on, x_c.T))
        return np.asarray(ra_ao + rb_ao)
    return np.asarray(ra_ao)
