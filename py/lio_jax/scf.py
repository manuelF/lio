"""Hybrid CPU + GPU Kohn-Sham RKS/UKS SCF solver with LIO-compatible section timers (`SCF.f90`).

Hardware-aware CPU + GPU cooperative execution:
  1. Asynchronous CPU + GPU Initialization Overlap (`ThreadPoolExecutor`): overlaps CPU
     quadrature octree/prism partitioning (`build_dft_grid`) concurrently with 1e/2c/3c
     integral precomputation (`compute_one_electron_integrals` + `build_coulomb_fit_data`).
  2. Three-Tier Linear Algebra Dispatch:
     - `M <= 96` (small molecules): executes L1/L2-resident host C/OpenBLAS/LAPACK `dsyevd`
       Fock build, DIIS, eigensolve, MOC, and RI-J in `< 0.15 ms/iter` (avoiding `~8 ms/iter`
       GPU launch latency & `cuSolver` startup), while fused Tier-1 XC runs on GPU!
     - `96 < M < 450` (medium QM & QM/MM, e.g. `02_Fe3H2O6`, `03_fosfatoQMMM`): keeps RI-J,
       XC, DIIS, and `DGEMM`s on GPU cuBLAS while running `dsyevd` on multi-core CPU LAPACK
       (`2-6 ms` vs `11-12 ms` `cuSolver` launch floor).
     - `M >= 450` (large QM, e.g. `13_Heme` `M=685`): keeps 100% of SCF algebra, DIIS, and
       `jnp.linalg.eigh` device-resident on GPU (`OMP`-invariant & faster than CPU).
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
import gc
import math
from pathlib import Path
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg as sp_linalg
from scipy.linalg import blas as sp_blas
from scipy.linalg import lapack as sp_lapack

from .basis import BasisSetData, build_cart_to_sph_matrix
from .constants import ANG_DEG, BOHR, PI
from .cubegen import MovieWriter
from .dftu import (
    HubbardUSpec,
    build_broken_symmetry_zeeman_bias,
    build_hubbard_u_spec,
    compute_lowdin_spin_and_s2,
    eval_dftu_closed,
    eval_dftu_closed_gpu,
    eval_dftu_open,
    eval_dftu_open_gpu,
)
from .grid import RM2T_ANGSTROM, build_dft_grid, build_lebedev_grid
from .input_parser import LioConfig, SystemGeometry
from .integrals import (
    CoulombFitData,
    ExchangeLRFitData,
    build_coulomb_fit_data,
    build_lr_exchange_fit_data,
    compute_coulomb_rc,
    compute_exchange_ri_k,
    compute_nuclear_repulsion,
    compute_one_electron_integrals,
    solve_coulomb_ri_j,
    solve_coulomb_ri_j_incremental,
    solve_g_metric,
)
from .restart import (
    pack_lower_density,
    read_restart_with_mos,
    unpack_lower_operator,
    write_restart,
)
from .timers import HierarchicalTimer, IterTimingRecord, sync_jax
from .xc import (
    XCCache,
    _eval_block_closed,
    build_flat_gpu_xc_cache,
    build_xc_cache,
    can_use_flat_gpu_xc_cache,
    eval_xc_line_search_prepared,
    evaluate_xc_closed,
    evaluate_xc_open,
    prepare_xc_line_search_closed,
    prepare_xc_line_search_open,
)


CPU_LINALG_M_CUTOFF: int = 96
GPU_EIGH_M_CROSSOVER: int = 450


_ATOMIC_EEC_SPD: dict[int, tuple[float, float, float]] = {
    1: (1.0, 0.0, 0.0), 2: (2.0, 0.0, 0.0),
    3: (3.0, 0.0, 0.0), 4: (4.0, 0.0, 0.0), 5: (4.0, 1.0, 0.0),
    6: (4.0, 2.0, 0.0), 7: (4.0, 3.0, 0.0), 8: (4.0, 4.0, 0.0),
    9: (4.0, 5.0, 0.0), 10: (4.0, 6.0, 0.0),
    11: (5.0, 6.0, 0.0), 12: (6.0, 6.0, 0.0), 13: (6.0, 7.0, 0.0),
    14: (6.0, 8.0, 0.0), 15: (6.0, 9.0, 0.0), 16: (6.0, 10.0, 0.0),
    17: (6.0, 11.0, 0.0), 18: (6.0, 12.0, 0.0),
    19: (7.0, 12.0, 0.0), 20: (8.0, 12.0, 0.0),
    21: (8.0, 12.0, 1.0), 22: (8.0, 12.0, 2.0), 23: (8.0, 12.0, 3.0),
    24: (7.0, 12.0, 5.0), 25: (8.0, 12.0, 5.0), 26: (8.0, 12.0, 6.0),
    27: (8.0, 12.0, 7.0), 28: (8.0, 12.0, 8.0), 29: (7.0, 12.0, 10.0),
    30: (8.0, 12.0, 10.0),
}


@dataclass
class SCFStepLog:
    step: int
    energy_iter: float
    rho_diff: float
    e_diff: float
    diis_max_a: float | None = None
    diis_avg_a: float | None = None
    diis_max_b: float | None = None
    diis_avg_b: float | None = None
    iter_timing: IterTimingRecord | None = None


@dataclass
class SCFResult:
    converged: bool
    n_iterations: int
    final_scf_energy: float
    total_energy: float
    e_one_electron: float
    e_coulomb: float
    e_nuclear: float
    e_xc: float
    e_qmmm_nuc: float
    e_qmmm_elec: float
    nco: int
    nco_b: int
    eorbs_a: np.ndarray
    eorbs_b: np.ndarray | None
    mo_a: np.ndarray
    mo_b: np.ndarray | None
    rho_a: np.ndarray
    rho_b: np.ndarray | None
    history: list[SCFStepLog]
    timer: HierarchicalTimer = field(default_factory=HierarchicalTimer)
    s_mat: np.ndarray | None = None
    coulomb: CoulombFitData | None = None
    xc_cache_final: XCCache | None = None
    e_ecp: float = 0.0
    e_dftd3: float = 0.0
    e_hf_exchange: float = 0.0
    e_dftu: float = 0.0
    e_pcm: float = 0.0
    e_pol_mm: float = 0.0
    s_squared: float = 0.0
    s_squared_ideal: float = 0.0
    lowdin_charges: np.ndarray | None = None
    lowdin_spins: np.ndarray | None = None
    hubbard_u_spec: HubbardUSpec | None = None
    pcm_cavity: Any = None
    pcm_charges: np.ndarray | None = None
    polarizable_mm: Any = None
    mm_dipoles: np.ndarray | None = None
    dft_groups_scf: Any = None
    dft_groups_final: Any = None
    tbdft_state: Any = None
    exch_lr_fit: ExchangeLRFitData | None = None
    exch_full_fit: ExchangeLRFitData | None = None


@dataclass
class SCFSharedInit:
    """Reusable integral, orthogonalizer, and grid setup across outer CDFT/scan loops."""

    enuc: float
    ens: float
    s_mat: np.ndarray
    h_gas_packed: np.ndarray
    h_tot_packed: np.ndarray
    x_mat_np: np.ndarray
    y_mat_np: np.ndarray
    x_mat_j: jax.Array | None
    y_mat_j: jax.Array | None
    coulomb: CoulombFitData
    dft_groups_scf: Any
    xc_cache_scf: XCCache
    exch_lr_fit: ExchangeLRFitData | None = None
    exch_full_fit: ExchangeLRFitData | None = None
    hubbard_u_spec: HubbardUSpec | None = None
    pcm_cavity: Any = None
    polarizable_mm: Any = None
    xc_is_coarse: bool = False


def _eval_hf_exchange_closed_gpu(
    cfg: LioConfig,
    exch_full_fit: ExchangeLRFitData | None,
    exch_lr_fit: ExchangeLRFitData | None,
    rho_a: jax.Array | np.ndarray,
    cur_mo_a: jax.Array | np.ndarray | None = None,
    *,
    cosx_use_coarse: bool = False,
    cosx_inc_full: Any = None,
    cosx_inc_lr: Any = None,
    return_inc_state: bool = False,
) -> Any:
    """Evaluate closed-shell hybrid / range-separated RI-K or COSX exchange `(e_hf_x, K_a)` in FP64.

    Note: `rho_a = 2 P_alpha = cur_mo_a @ cur_mo_a.T`, so `K_a = K[P_alpha] = 0.5 * K[rho_a]`
    and `E_hf_x = -0.5 * Tr(rho_a @ K_a)`.
    """
    has_full = (cfg.hf_alpha > 0.0) and (exch_full_fit is not None)
    has_lr = (cfg.hf_beta > 0.0) and (exch_lr_fit is not None)
    if not (has_full or has_lr):
        if return_inc_state:
            return jnp.asarray(0.0, dtype=jnp.float64), None, None, None
        return jnp.asarray(0.0, dtype=jnp.float64), None
    k_tot: jax.Array | None = None
    new_inc_full = None
    new_inc_lr = None
    ra_j = jnp.asarray(rho_a, dtype=jnp.float64)
    if has_full:
        assert exch_full_fit is not None
        if exch_full_fit.cosx_data is not None:
            from .cosx import evaluate_cosx_exchange_incremental

            k_f, _, new_inc_full = evaluate_cosx_exchange_incremental(
                exch_full_fit.cosx_data, ra_j, None, use_coarse=cosx_use_coarse, inc_state=cosx_inc_full
            )
        else:
            k_f = compute_exchange_ri_k(exch_full_fit, c_occ=cur_mo_a, rho_s=None if cur_mo_a is not None else rho_a)
        k_tot = (0.5 * float(cfg.hf_alpha)) * k_f
    if has_lr:
        assert exch_lr_fit is not None
        if exch_lr_fit.cosx_data is not None:
            from .cosx import evaluate_cosx_exchange_incremental

            k_l, _, new_inc_lr = evaluate_cosx_exchange_incremental(
                exch_lr_fit.cosx_data, ra_j, None, use_coarse=cosx_use_coarse, inc_state=cosx_inc_lr
            )
        else:
            k_l = compute_exchange_ri_k(exch_lr_fit, c_occ=cur_mo_a, rho_s=None if cur_mo_a is not None else rho_a)
        term = (0.5 * float(cfg.hf_beta)) * k_l
        k_tot = term if k_tot is None else (k_tot + term)
    assert k_tot is not None
    e_hf_x = -0.5 * jnp.sum(ra_j * k_tot)
    if return_inc_state:
        return e_hf_x, k_tot, new_inc_full, new_inc_lr
    return e_hf_x, k_tot


def _eval_hf_exchange_open_gpu(
    cfg: LioConfig,
    exch_full_fit: ExchangeLRFitData | None,
    exch_lr_fit: ExchangeLRFitData | None,
    rho_a: jax.Array | np.ndarray,
    rho_b: jax.Array | np.ndarray,
    cur_mo_a: jax.Array | np.ndarray | None = None,
    cur_mo_b: jax.Array | np.ndarray | None = None,
    *,
    cosx_use_coarse: bool = False,
    cosx_inc_full: Any = None,
    cosx_inc_lr: Any = None,
    return_inc_state: bool = False,
) -> Any:
    """Evaluate open-shell hybrid / range-separated RI-K or COSX exchange `(e_hf_x, K_a, K_b)` in FP64."""
    has_full = (cfg.hf_alpha > 0.0) and (exch_full_fit is not None)
    has_lr = (cfg.hf_beta > 0.0) and (exch_lr_fit is not None)
    if not (has_full or has_lr):
        if return_inc_state:
            return jnp.asarray(0.0, dtype=jnp.float64), None, None, None, None
        return jnp.asarray(0.0, dtype=jnp.float64), None, None
    ka_tot: jax.Array | None = None
    kb_tot: jax.Array | None = None
    new_inc_full = None
    new_inc_lr = None
    ra_j = jnp.asarray(rho_a, dtype=jnp.float64)
    rb_j = jnp.asarray(rho_b, dtype=jnp.float64)
    if has_full:
        assert exch_full_fit is not None
        if exch_full_fit.cosx_data is not None:
            from .cosx import evaluate_cosx_exchange_incremental

            ka_f, kb_f, new_inc_full = evaluate_cosx_exchange_incremental(
                exch_full_fit.cosx_data, ra_j, rb_j, use_coarse=cosx_use_coarse, inc_state=cosx_inc_full
            )
            assert kb_f is not None
        else:
            ka_f = compute_exchange_ri_k(exch_full_fit, c_occ=cur_mo_a, rho_s=None if cur_mo_a is not None else rho_a)
            kb_f = compute_exchange_ri_k(exch_full_fit, c_occ=cur_mo_b, rho_s=None if cur_mo_b is not None else rho_b)
        ka_tot = float(cfg.hf_alpha) * ka_f
        kb_tot = float(cfg.hf_alpha) * kb_f
    if has_lr:
        assert exch_lr_fit is not None
        if exch_lr_fit.cosx_data is not None:
            from .cosx import evaluate_cosx_exchange_incremental

            ka_l, kb_l, new_inc_lr = evaluate_cosx_exchange_incremental(
                exch_lr_fit.cosx_data, ra_j, rb_j, use_coarse=cosx_use_coarse, inc_state=cosx_inc_lr
            )
            assert kb_l is not None
        else:
            ka_l = compute_exchange_ri_k(exch_lr_fit, c_occ=cur_mo_a, rho_s=None if cur_mo_a is not None else rho_a)
            kb_l = compute_exchange_ri_k(exch_lr_fit, c_occ=cur_mo_b, rho_s=None if cur_mo_b is not None else rho_b)
        ta = float(cfg.hf_beta) * ka_l
        tb = float(cfg.hf_beta) * kb_l
        ka_tot = ta if ka_tot is None else (ka_tot + ta)
        kb_tot = tb if kb_tot is None else (kb_tot + tb)
    assert ka_tot is not None and kb_tot is not None
    e_hf_x = -0.5 * (jnp.sum(ra_j * ka_tot) + jnp.sum(rb_j * kb_tot))
    if return_inc_state:
        return e_hf_x, ka_tot, kb_tot, new_inc_full, new_inc_lr
    return e_hf_x, ka_tot, kb_tot


def get_electron_counts(iz: np.ndarray, charge: int, nunp: int, open_shell: bool) -> tuple[int, int]:
    """Compute `(nco, nco_b)` matching `get_nco` (`drive.f90:213-261`)."""
    n_elec = int(np.sum(iz)) - int(charge)
    if not open_shell:
        if n_elec % 2 != 0:
            raise ValueError(f"Closed-shell calculation with odd electron count {n_elec}")
        nco = n_elec // 2
        return nco, nco
    if (n_elec - nunp) % 2 != 0 or (n_elec - nunp) < 0:
        raise ValueError(f"Incompatible n_elec={n_elec} and nunp={nunp} for open-shell")
    nco = (n_elec - nunp) // 2
    return nco, nco + nunp


@partial(jax.jit, static_argnames=("use_lowdin",))
def _build_orthogonalizer_gpu(s_mat: jax.Array, use_lowdin: bool = False) -> tuple[jax.Array, jax.Array]:
    """Deterministic GPU `(X, Y)` orthogonalizer invariant to host `OMP_NUM_THREADS`."""
    s_sym = 0.5 * (s_mat + s_mat.T)
    if use_lowdin:
        evals, evecs = jnp.linalg.eigh(s_sym)
        sigma = jnp.sqrt(jnp.maximum(evals, 1.0e-30))
        x_mat = jnp.matmul(evecs / sigma[None, :], evecs.T)
        y_mat = jnp.matmul(evecs * sigma[None, :], evecs.T)
    else:
        l_chol = jnp.linalg.cholesky(s_sym)
        eye = jnp.eye(s_mat.shape[0], dtype=jnp.float64)
        x_mat = jax.scipy.linalg.solve_triangular(l_chol, eye, lower=True).T
        y_mat = l_chol
    x_mat = jnp.where(jnp.abs(x_mat) < 1.0e-10, 0.0, x_mat)
    y_mat = jnp.where(jnp.abs(y_mat) < 1.0e-10, 0.0, y_mat)
    return x_mat, y_mat


def _build_orthogonalizer_cpu(
    s_mat: np.ndarray,
    use_lowdin: bool = False,
    *,
    t_c2s: np.ndarray | None = None,
    s_eval_cut: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast LAPACK Cholesky / `dsyevd` orthogonalizer with optional spherical `5d/7f` & linear-dependence pruning."""
    s_sym = 0.5 * (s_mat + s_mat.T)
    if t_c2s is not None:
        s_sph = t_c2s.T @ s_sym @ t_c2s
        s_sph = 0.5 * (s_sph + s_sph.T)
        evals, evecs = sp_linalg.eigh(s_sph, check_finite=False, driver="evd")
        keep = evals > float(s_eval_cut)
        if not np.any(keep):
            keep = evals > 1.0e-12
        x_sph = evecs[:, keep] / np.sqrt(evals[keep])[None, :]
        x_mat = t_c2s @ x_sph
        y_mat = s_sym @ x_mat
        x_mat[np.abs(x_mat) < 1.0e-12] = 0.0
        y_mat[np.abs(y_mat) < 1.0e-12] = 0.0
        return x_mat, y_mat

    if use_lowdin:
        evals, evecs = sp_linalg.eigh(s_sym, check_finite=False, driver="evd")
        if s_eval_cut > 0.0 and float(evals[0]) <= float(s_eval_cut):
            keep = evals > float(s_eval_cut)
            x_mat = evecs[:, keep] / np.sqrt(evals[keep])[None, :]
            y_mat = s_sym @ x_mat
        else:
            sigma = np.sqrt(np.maximum(evals, 1.0e-30))
            x_mat = (evecs / sigma[None, :]) @ evecs.T
            y_mat = (evecs * sigma[None, :]) @ evecs.T
    else:
        use_canon = False
        try:
            l_chol = sp_linalg.cholesky(s_sym, lower=True, check_finite=False)
            min_l2 = float(np.min(np.diag(l_chol))) ** 2
            if s_eval_cut > 0.0 and min_l2 <= 10.0 * float(s_eval_cut):
                evals, evecs = sp_linalg.eigh(s_sym, check_finite=False, driver="evd")
                if float(evals[0]) <= float(s_eval_cut):
                    use_canon = True
                    keep = evals > float(s_eval_cut)
                    x_mat = evecs[:, keep] / np.sqrt(evals[keep])[None, :]
                    y_mat = s_sym @ x_mat
        except np.linalg.LinAlgError:
            use_canon = True
            evals, evecs = sp_linalg.eigh(s_sym, check_finite=False, driver="evd")
            keep = evals > max(float(s_eval_cut), 1.0e-10)
            x_mat = evecs[:, keep] / np.sqrt(evals[keep])[None, :]
            y_mat = s_sym @ x_mat
        if not use_canon:
            eye = np.eye(s_mat.shape[0], dtype=np.float64)
            x_mat = sp_linalg.solve_triangular(l_chol, eye, lower=True, check_finite=False).T
            y_mat = l_chol
    x_mat[np.abs(x_mat) < 1.0e-10] = 0.0
    y_mat[np.abs(y_mat) < 1.0e-10] = 0.0
    return x_mat, y_mat


def build_orthogonalizer(
    s_mat: np.ndarray,
    use_lowdin: bool = False,
    *,
    t_c2s: np.ndarray | None = None,
    s_eval_cut: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray]:
    if t_c2s is not None or s_mat.shape[0] < GPU_EIGH_M_CROSSOVER:
        return _build_orthogonalizer_cpu(s_mat, use_lowdin=use_lowdin, t_c2s=t_c2s, s_eval_cut=s_eval_cut)
    x_j, y_j = _build_orthogonalizer_gpu(jnp.asarray(s_mat, dtype=jnp.float64), use_lowdin=use_lowdin)
    return np.asarray(x_j), np.asarray(y_j)


def _diag_fock_on_cpu(f_on_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast LAPACK divide-and-conquer `dsyevd` eigensolver for `M < 450`."""
    f_sym = 0.5 * (f_on_np + f_on_np.T)
    return sp_linalg.eigh(f_sym, check_finite=False, driver="evd")


# ---------------------------------------------------------------------------
# Modular GPU Kernels Mapped 1-to-1 to LIO SCF Timer Sections
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("m",))
def _unpack_op_gpu(vec: jax.Array, iu: jax.Array, ju: jax.Array, m: int) -> jax.Array:
    mat = jnp.zeros((m, m), dtype=jnp.float64)
    mat = mat.at[ju, iu].set(vec)
    mat = mat.at[iu, ju].set(vec)
    return mat


@jax.jit
def _bchange_ao_to_on_gpu(
    p_ao: jax.Array,
    f_ao: jax.Array,
    x_mat: jax.Array,
    y_mat: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    p_on = jnp.matmul(y_mat.T, jnp.matmul(p_ao, y_mat))
    f_on = jnp.matmul(x_mat.T, jnp.matmul(f_ao, x_mat))
    return p_on, f_on


@jax.jit
def _diis_commut_and_err_gpu(
    f_on: jax.Array,
    p_on: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m = f_on.shape[0]
    fp = jnp.matmul(f_on, p_on)
    comm = fp - fp.T
    comm = comm.at[jnp.diag_indices(m)].set(0.0)
    max_err = jnp.max(jnp.abs(comm))
    avg_err = jnp.sqrt(jnp.sum(comm * comm) / float(m))
    return comm, max_err, avg_err


def _diis_dots_gpu(err_ring: jax.Array, comm: jax.Array) -> jax.Array:
    """Zero-copy DIIS commutator inner products (avoids 1-3 GiB reshape copies on donated rings)."""
    n = err_ring.shape[0]
    comm_r = comm.astype(err_ring.dtype)
    out0 = jnp.zeros((n,), dtype=jnp.float64)
    return jax.lax.fori_loop(
        0, n, lambda k, out: out.at[k].set(jnp.sum(err_ring[k] * comm_r).astype(jnp.float64)), out0
    )


@jax.jit
def _diis_emat_row_closed_gpu(err_ring: jax.Array, comm: jax.Array) -> jax.Array:
    return -_diis_dots_gpu(err_ring, comm)


@jax.jit
def _diis_emat_row_open_gpu(
    err_ring_a: jax.Array,
    comm_a: jax.Array,
    err_ring_b: jax.Array,
    comm_b: jax.Array,
) -> jax.Array:
    return -(_diis_dots_gpu(err_ring_a, comm_a) + _diis_dots_gpu(err_ring_b, comm_b))


@jax.jit
def _diis_extrapolate_fock_gpu(w_ring: jax.Array, fock_ring: jax.Array) -> jax.Array:
    w_r = w_ring.astype(fock_ring.dtype)
    acc0 = jnp.zeros((fock_ring.shape[1], fock_ring.shape[2]), dtype=fock_ring.dtype)
    out = jax.lax.fori_loop(
        0, fock_ring.shape[0], lambda k, acc: acc + w_r[k] * fock_ring[k], acc0
    )
    return out.astype(jnp.float64)


@partial(jax.jit, static_argnames=("use_f32",))
def _damp_fock_to_on_gpu(
    f_ao: jax.Array,
    f_damped_prev: jax.Array,
    damp_factor: float,
    is_first: bool,
    x_mat: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array]:
    f_damped = jnp.where(
        is_first,
        f_ao,
        (f_ao + damp_factor * f_damped_prev) / (1.0 + damp_factor),
    )
    if use_f32:
        x32 = x_mat.astype(jnp.float32)
        f32 = f_damped.astype(jnp.float32)
        f_on = jnp.matmul(
            x32.T,
            jnp.matmul(f32, x32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        ).astype(jnp.float64)
    else:
        f_on = jnp.matmul(x_mat.T, jnp.matmul(f_damped, x_mat))
    return f_damped, f_on


@jax.jit
def _coulomb_e1_e2_endpoints_precomp_gpu(
    coulomb: CoulombFitData,
    p0: jax.Array,
    p1: jax.Array,
    h_tot: jax.Array,
) -> jax.Array:
    """Cancellation-free linear E1(lam) and quadratic E2(lam) coeffs `[e1_0, de1, e2_0, de2_lin, de2_quad]`."""
    dp = p1 - p0
    e1_0 = jnp.dot(p0, h_tot)
    de1 = jnp.dot(dp, h_tot)
    rc_0d = jnp.zeros((coulomb.md, 2), dtype=jnp.float64)
    if coulomb.kkind_d.shape[0] > 0:
        p0d_d = jnp.stack([p0[coulomb.kkind_d], dp[coulomb.kkind_d]], axis=1)
        rc_0d = rc_0d + jnp.matmul(coulomb.cool_d, p0d_d)
    if coulomb.kkind_s.shape[0] > 0:
        p0d_s = jnp.stack([p0[coulomb.kkind_s], dp[coulomb.kkind_s]], axis=1).astype(jnp.float32)
        rc_0d = rc_0d + jnp.matmul(coulomb.cool_s, p0d_s, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
    af_0d = solve_g_metric(coulomb, rc_0d)
    rc0, drc = rc_0d[:, 0], rc_0d[:, 1]
    af0, daf = af_0d[:, 0], af_0d[:, 1]
    if coulomb.use_cholesky_g:
        e2_0 = 0.5 * jnp.dot(af0, rc0)
        de2_lin = jnp.dot(af0, drc)
        de2_quad = 0.5 * jnp.dot(daf, drc)
    else:
        gaf_0d = jnp.matmul(coulomb.g_mat, af_0d)
        g0, dg = gaf_0d[:, 0], gaf_0d[:, 1]
        e2_0 = jnp.dot(af0, rc0) - 0.5 * jnp.dot(af0, g0)
        de2_lin = jnp.dot(daf, rc0) + jnp.dot(af0, drc) - 0.5 * (jnp.dot(daf, g0) + jnp.dot(af0, dg))
        de2_quad = jnp.dot(daf, drc) - 0.5 * jnp.dot(daf, dg)
    return jnp.stack([e1_0, de1, e2_0, de2_lin, de2_quad])


def _coulomb_e1_e2_endpoints_gpu(
    coulomb: CoulombFitData,
    p0: jax.Array,
    p1: jax.Array,
    h_tot: jax.Array,
) -> jax.Array:
    if coulomb.direct is None:
        return _coulomb_e1_e2_endpoints_precomp_gpu(coulomb, p0, p1, h_tot)
    dp = p1 - p0
    e1_0 = jnp.dot(p0, h_tot)
    de1 = jnp.dot(dp, h_tot)
    rc0 = compute_coulomb_rc(coulomb, p0)
    drc = compute_coulomb_rc(coulomb, dp)
    rc_0d = jnp.stack([rc0, drc], axis=1)
    af_0d = solve_g_metric(coulomb, rc_0d)
    af0, daf = af_0d[:, 0], af_0d[:, 1]
    if coulomb.use_cholesky_g:
        e2_0 = 0.5 * jnp.dot(af0, rc0)
        de2_lin = jnp.dot(af0, drc)
        de2_quad = 0.5 * jnp.dot(daf, drc)
    else:
        gaf_0d = jnp.matmul(coulomb.g_mat, af_0d)
        g0, dg = gaf_0d[:, 0], gaf_0d[:, 1]
        e2_0 = jnp.dot(af0, rc0) - 0.5 * jnp.dot(af0, g0)
        de2_lin = jnp.dot(daf, rc0) + jnp.dot(af0, drc) - 0.5 * (jnp.dot(daf, g0) + jnp.dot(af0, dg))
        de2_quad = jnp.dot(daf, drc) - 0.5 * jnp.dot(daf, dg)
    return jnp.stack([e1_0, de1, e2_0, de2_lin, de2_quad])


@jax.jit
def _diag_fock_on_gpu(f_on: jax.Array) -> tuple[jax.Array, jax.Array]:
    f_sym = 0.5 * (f_on + f_on.T)
    return jnp.linalg.eigh(f_sym)


@jax.jit
def _diag_fock_on_gpu_f32(f_on: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Coarse-SCF FP32 `eigh` (~3.7x faster on RTX 3080 Ti) promoted back to FP64."""
    f_sym = (0.5 * (f_on + f_on.T)).astype(jnp.float32)
    evals, evecs = jnp.linalg.eigh(f_sym)
    return evals.astype(jnp.float64), evecs.astype(jnp.float64)


@jax.jit
def _diag_fock_open_gpu(
    f_on_a: jax.Array, f_on_b: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    ea, ca = jnp.linalg.eigh(0.5 * (f_on_a + f_on_a.T))
    eb, cb = jnp.linalg.eigh(0.5 * (f_on_b + f_on_b.T))
    return ea, ca, eb, cb


@jax.jit
def _diag_fock_open_gpu_f32(
    f_on_a: jax.Array, f_on_b: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Coarse-SCF open-shell FP32 sequential `eigh` fused into one XLA executable."""
    ea, ca = jnp.linalg.eigh((0.5 * (f_on_a + f_on_a.T)).astype(jnp.float32))
    eb, cb = jnp.linalg.eigh((0.5 * (f_on_b + f_on_b.T)).astype(jnp.float32))
    return (
        ea.astype(jnp.float64),
        ca.astype(jnp.float64),
        eb.astype(jnp.float64),
        cb.astype(jnp.float64),
    )


@jax.jit
def _moc_basechange_gpu(x_mat: jax.Array, c_on: jax.Array) -> jax.Array:
    from .tc_linalg import tc_matmul_f64

    c_ao = tc_matmul_f64(x_mat, c_on)
    signs = jnp.where(c_ao[0, :] < 0.0, -1.0, 1.0)
    return c_ao * signs[None, :]


@jax.jit
def _density_build_gpu(c_ao: jax.Array, n_occ: int, occ_factor: float) -> jax.Array:
    idx = (jnp.arange(c_ao.shape[1]) < n_occ).astype(jnp.float64)
    c_occ = c_ao * idx[None, :]
    return occ_factor * jnp.matmul(c_occ, c_occ.T)


@jax.jit
def _pack_density_and_diff_gpu(
    rho_tot_new: jax.Array,
    p_tot_old_packed: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    return _pack_density_and_diff_impl(rho_tot_new, p_tot_old_packed, iu, ju)


def _unpack_op_impl(vec: jax.Array, iu: jax.Array, ju: jax.Array, m: int) -> jax.Array:
    mat = jnp.zeros((m, m), dtype=jnp.float64)
    mat = mat.at[ju, iu].set(vec)
    mat = mat.at[iu, ju].set(vec)
    return mat


def _pack_density_and_diff_impl(
    rho_tot_new: jax.Array,
    p_tot_old_packed: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    m = rho_tot_new.shape[0]
    doubled = rho_tot_new * 2.0
    doubled = doubled.at[jnp.diag_indices(m)].set(jnp.diag(rho_tot_new))
    p_new_packed = doubled[ju, iu]
    delta = p_new_packed - p_tot_old_packed
    rho_diff = jnp.sqrt(2.0 * jnp.dot(delta, delta)) / float(m)
    return p_new_packed, rho_diff


def _diis_commut_occ_impl(
    f_ao: jax.Array,
    c_on_occ: jax.Array,
    occ_f: jax.Array,
    x_mat: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    m = f_ao.shape[0]
    if use_f32:
        x32 = x_mat.astype(jnp.float32)
        f32 = f_ao.astype(jnp.float32)
        c32 = c_on_occ.astype(jnp.float32)
        f_on32 = jnp.matmul(
            x32.T,
            jnp.matmul(f32, x32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        )
        fc32 = jnp.matmul(f_on32, c32, precision=jax.lax.Precision.HIGHEST)
        fp32 = occ_f.astype(jnp.float32) * jnp.matmul(fc32, c32.T, precision=jax.lax.Precision.HIGHEST)
        comm32 = fp32 - fp32.T
        comm32 = comm32.at[jnp.diag_indices(m)].set(0.0)
        return (
            f_on32.astype(jnp.float64),
            comm32.astype(jnp.float64),
            jnp.max(jnp.abs(comm32)).astype(jnp.float64),
            jnp.sqrt(jnp.sum(comm32 * comm32) / float(m)).astype(jnp.float64),
        )
    from .tc_linalg import tc_matmul_f64

    f_on = tc_matmul_f64(x_mat.T, tc_matmul_f64(f_ao, x_mat))
    fc = tc_matmul_f64(f_on, c_on_occ)
    fp = occ_f * tc_matmul_f64(fc, c_on_occ.T)
    comm = fp - fp.T
    comm = comm.at[jnp.diag_indices(m)].set(0.0)
    return f_on, comm, jnp.max(jnp.abs(comm)), jnp.sqrt(jnp.sum(comm * comm) / float(m))


def _diis_commut_ao_impl(
    f_ao: jax.Array,
    rho_ao: jax.Array,
    x_mat: jax.Array,
    y_mat: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    m = f_ao.shape[0]
    if use_f32:
        x32 = x_mat.astype(jnp.float32)
        y32 = y_mat.astype(jnp.float32)
        p_on32 = jnp.matmul(
            y32.T,
            jnp.matmul(rho_ao.astype(jnp.float32), y32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        )
        f_on32 = jnp.matmul(
            x32.T,
            jnp.matmul(f_ao.astype(jnp.float32), x32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        )
        fp32 = jnp.matmul(f_on32, p_on32, precision=jax.lax.Precision.HIGHEST)
        comm32 = fp32 - fp32.T
        comm32 = comm32.at[jnp.diag_indices(m)].set(0.0)
        return (
            f_on32.astype(jnp.float64),
            comm32.astype(jnp.float64),
            jnp.max(jnp.abs(comm32)).astype(jnp.float64),
            jnp.sqrt(jnp.sum(comm32 * comm32) / float(m)).astype(jnp.float64),
        )
    from .tc_linalg import tc_matmul_f64

    p_on = tc_matmul_f64(y_mat.T, tc_matmul_f64(rho_ao, y_mat))
    f_on = tc_matmul_f64(x_mat.T, tc_matmul_f64(f_ao, x_mat))
    fp = tc_matmul_f64(f_on, p_on)
    comm = fp - fp.T
    comm = comm.at[jnp.diag_indices(m)].set(0.0)
    return f_on, comm, jnp.max(jnp.abs(comm)), jnp.sqrt(jnp.sum(comm * comm) / float(m))


def _post_diag_spin_impl(
    x_mat: jax.Array,
    c_on: jax.Array,
    nco: int,
    occ_f: float,
    use_f32: bool = False,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array]:
    m = x_mat.shape[0]
    if nco <= 0:
        return None, None, jnp.zeros((m, m), dtype=jnp.float64)
    c_on_occ = c_on[:, :nco]
    if use_f32:
        mo_occ32 = jnp.matmul(
            x_mat.astype(jnp.float32),
            c_on_occ.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        signs32 = jnp.where(mo_occ32[0, :] < 0.0, jnp.float32(-1.0), jnp.float32(1.0))
        mo_occ32 = mo_occ32 * signs32[None, :]
        rho_new = (jnp.float32(occ_f) * jnp.matmul(mo_occ32, mo_occ32.T, precision=jax.lax.Precision.HIGHEST)).astype(jnp.float64)
        mo_occ = mo_occ32.astype(jnp.float64)
    else:
        from .tc_linalg import tc_matmul_f64

        mo_occ = tc_matmul_f64(x_mat, c_on_occ)
        signs = jnp.where(mo_occ[0, :] < 0.0, -1.0, 1.0)
        mo_occ = mo_occ * signs[None, :]
        rho_new = occ_f * tc_matmul_f64(mo_occ, mo_occ.T)
    next_mo_occ = math.sqrt(occ_f) * mo_occ if occ_f != 1.0 else mo_occ
    return c_on_occ, next_mo_occ, rho_new


@partial(jax.jit, static_argnames=("m",))
def _fock_build_closed_gpu(
    f_hj_packed: jax.Array,
    p_tot: jax.Array,
    h_tot: jax.Array,
    v_xc_a: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
    m: int,
    v_bias_a: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    e1 = jnp.dot(p_tot, h_tot)
    f_ao = _unpack_op_impl(f_hj_packed, iu, ju, m) + v_xc_a
    if v_bias_a is not None:
        f_ao = f_ao + v_bias_a
    return e1, f_ao


@partial(jax.jit, static_argnames=("m",))
def _fock_build_open_gpu(
    f_hj_packed: jax.Array,
    p_tot: jax.Array,
    h_tot: jax.Array,
    v_xc_a: jax.Array,
    v_xc_b: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
    m: int,
    v_bias_a: jax.Array | None = None,
    v_bias_b: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    e1 = jnp.dot(p_tot, h_tot)
    f_hj = _unpack_op_impl(f_hj_packed, iu, ju, m)
    f_ao_a = f_hj + v_xc_a
    f_ao_b = f_hj + v_xc_b
    if v_bias_a is not None:
        f_ao_a = f_ao_a + v_bias_a
    if v_bias_b is not None:
        f_ao_b = f_ao_b + v_bias_b
    return e1, f_ao_a, f_ao_b


@partial(jax.jit, static_argnames=("use_f32",))
def _diis_commut_occ_host_gpu(
    f_ao: jax.Array,
    c_on_occ: jax.Array,
    occ_f: jax.Array,
    x_mat: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    f_on, comm, max_e, avg_e = _diis_commut_occ_impl(f_ao, c_on_occ, occ_f, x_mat, use_f32=use_f32)
    return f_on.astype(jnp.float64), comm.astype(jnp.float32), jnp.stack([e1_j, e2_j, exc_j, max_e, avg_e])


@partial(jax.jit, static_argnames=("use_f32",))
def _diis_commut_ao_host_gpu(
    f_ao: jax.Array,
    rho_ao: jax.Array,
    x_mat: jax.Array,
    y_mat: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    f_on, comm, max_e, avg_e = _diis_commut_ao_impl(f_ao, rho_ao, x_mat, y_mat, use_f32=use_f32)
    return f_on.astype(jnp.float64), comm.astype(jnp.float32), jnp.stack([e1_j, e2_j, exc_j, max_e, avg_e])


@partial(jax.jit, static_argnames=("use_f32",), donate_argnames=("fock_ring_a", "err_ring_a"))
def _diis_setup_occ_closed_gpu(
    f_ao_a: jax.Array,
    c_on_occ_a: jax.Array,
    occ_f: jax.Array,
    x_mat: jax.Array,
    diis_head: jax.Array,
    fock_ring_a: jax.Array,
    err_ring_a: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    f_on_a, comm_a, max_a, avg_a = _diis_commut_occ_impl(f_ao_a, c_on_occ_a, occ_f, x_mat, use_f32=use_f32)
    fock_ring_a = fock_ring_a.at[diis_head].set(f_on_a.astype(fock_ring_a.dtype))
    err_ring_a = err_ring_a.at[diis_head].set(comm_a.astype(err_ring_a.dtype))
    all_dots = -_diis_dots_gpu(err_ring_a, comm_a)
    host_pack = jnp.concatenate([jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a]), all_dots])
    return fock_ring_a, err_ring_a, host_pack


@partial(jax.jit, static_argnames=("use_f32",), donate_argnames=("fock_ring_a", "err_ring_a"))
def _diis_setup_ao_closed_gpu(
    f_ao_a: jax.Array,
    rho_a: jax.Array,
    x_mat: jax.Array,
    y_mat: jax.Array,
    diis_head: jax.Array,
    fock_ring_a: jax.Array,
    err_ring_a: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    f_on_a, comm_a, max_a, avg_a = _diis_commut_ao_impl(f_ao_a, rho_a, x_mat, y_mat, use_f32=use_f32)
    fock_ring_a = fock_ring_a.at[diis_head].set(f_on_a.astype(fock_ring_a.dtype))
    err_ring_a = err_ring_a.at[diis_head].set(comm_a.astype(err_ring_a.dtype))
    all_dots = -_diis_dots_gpu(err_ring_a, comm_a)
    host_pack = jnp.concatenate([jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a]), all_dots])
    return fock_ring_a, err_ring_a, host_pack


@partial(jax.jit, static_argnames=("use_f32",), donate_argnames=("fock_ring_a", "err_ring_a", "fock_ring_b", "err_ring_b"))
def _diis_setup_occ_open_gpu(
    f_ao_a: jax.Array,
    f_ao_b: jax.Array,
    c_on_occ_a: jax.Array,
    c_on_occ_b: jax.Array,
    x_mat: jax.Array,
    diis_head: jax.Array,
    fock_ring_a: jax.Array,
    err_ring_a: jax.Array,
    fock_ring_b: jax.Array,
    err_ring_b: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    one = jnp.asarray(1.0, dtype=jnp.float64)
    f_on_a, comm_a, max_a, avg_a = _diis_commut_occ_impl(f_ao_a, c_on_occ_a, one, x_mat, use_f32=use_f32)
    f_on_b, comm_b, max_b, avg_b = _diis_commut_occ_impl(f_ao_b, c_on_occ_b, one, x_mat, use_f32=use_f32)
    fock_ring_a = fock_ring_a.at[diis_head].set(f_on_a.astype(fock_ring_a.dtype))
    err_ring_a = err_ring_a.at[diis_head].set(comm_a.astype(err_ring_a.dtype))
    fock_ring_b = fock_ring_b.at[diis_head].set(f_on_b.astype(fock_ring_b.dtype))
    err_ring_b = err_ring_b.at[diis_head].set(comm_b.astype(err_ring_b.dtype))
    all_dots = -(_diis_dots_gpu(err_ring_a, comm_a) + _diis_dots_gpu(err_ring_b, comm_b))
    host_pack = jnp.concatenate([
        jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a, max_b, avg_b]),
        all_dots,
    ])
    return fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, host_pack


@partial(jax.jit, static_argnames=("use_f32",), donate_argnames=("fock_ring_a", "err_ring_a", "fock_ring_b", "err_ring_b"))
def _diis_setup_ao_open_gpu(
    f_ao_a: jax.Array,
    f_ao_b: jax.Array,
    rho_a: jax.Array,
    rho_b: jax.Array,
    x_mat: jax.Array,
    y_mat: jax.Array,
    diis_head: jax.Array,
    fock_ring_a: jax.Array,
    err_ring_a: jax.Array,
    fock_ring_b: jax.Array,
    err_ring_b: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    f_on_a, comm_a, max_a, avg_a = _diis_commut_ao_impl(f_ao_a, rho_a, x_mat, y_mat, use_f32=use_f32)
    f_on_b, comm_b, max_b, avg_b = _diis_commut_ao_impl(f_ao_b, rho_b, x_mat, y_mat, use_f32=use_f32)
    fock_ring_a = fock_ring_a.at[diis_head].set(f_on_a.astype(fock_ring_a.dtype))
    err_ring_a = err_ring_a.at[diis_head].set(comm_a.astype(err_ring_a.dtype))
    fock_ring_b = fock_ring_b.at[diis_head].set(f_on_b.astype(fock_ring_b.dtype))
    err_ring_b = err_ring_b.at[diis_head].set(comm_b.astype(err_ring_b.dtype))
    all_dots = -(_diis_dots_gpu(err_ring_a, comm_a) + _diis_dots_gpu(err_ring_b, comm_b))
    host_pack = jnp.concatenate([
        jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a, max_b, avg_b]),
        all_dots,
    ])
    return fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, host_pack


@jax.jit
def _diis_extrapolate_fock_open_gpu(
    w_ring: jax.Array,
    fock_ring_a: jax.Array,
    fock_ring_b: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    w_r = w_ring.astype(fock_ring_a.dtype)
    acc0 = jnp.zeros((fock_ring_a.shape[1], fock_ring_a.shape[2]), dtype=fock_ring_a.dtype)
    fa = jax.lax.fori_loop(
        0, fock_ring_a.shape[0], lambda k, acc: acc + w_r[k] * fock_ring_a[k], acc0
    )
    fb = jax.lax.fori_loop(
        0, fock_ring_b.shape[0], lambda k, acc: acc + w_r[k] * fock_ring_b[k], acc0
    )
    return fa.astype(jnp.float64), fb.astype(jnp.float64)


@partial(jax.jit, static_argnames=("use_f32",))
def _damp_fock_to_on_open_gpu(
    f_ao_a: jax.Array,
    f_damped_prev_a: jax.Array,
    f_ao_b: jax.Array,
    f_damped_prev_b: jax.Array,
    damp_factor: float,
    is_first: bool,
    x_mat: jax.Array,
    use_f32: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    f_damped_a = jnp.where(
        is_first, f_ao_a, (f_ao_a + damp_factor * f_damped_prev_a) / (1.0 + damp_factor)
    )
    f_damped_b = jnp.where(
        is_first, f_ao_b, (f_ao_b + damp_factor * f_damped_prev_b) / (1.0 + damp_factor)
    )
    if use_f32:
        x32 = x_mat.astype(jnp.float32)
        f_on_a = jnp.matmul(
            x32.T,
            jnp.matmul(f_damped_a.astype(jnp.float32), x32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        ).astype(jnp.float64)
        f_on_b = jnp.matmul(
            x32.T,
            jnp.matmul(f_damped_b.astype(jnp.float32), x32, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        ).astype(jnp.float64)
    else:
        f_on_a = jnp.matmul(x_mat.T, jnp.matmul(f_damped_a, x_mat))
        f_on_b = jnp.matmul(x_mat.T, jnp.matmul(f_damped_b, x_mat))
    return f_damped_a, f_on_a, f_damped_b, f_on_b


@partial(jax.jit, static_argnames=("nco", "occ_f", "use_f32"))
def _post_diag_closed_gpu(
    x_mat: jax.Array,
    c_on_a: jax.Array,
    eorbs_a: jax.Array,
    p_tot_old: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
    nco: int,
    occ_f: float,
    use_f32: bool = False,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array, jax.Array, jax.Array]:
    m = x_mat.shape[0]
    c_on_occ_a, next_mo_occ_a, rho_a_new = _post_diag_spin_impl(x_mat, c_on_a, nco, occ_f, use_f32=use_f32)
    p_tot_new, rho_diff = _pack_density_and_diff_impl(rho_a_new, p_tot_old, iu, ju)
    hl_gap = (
        jnp.abs(eorbs_a[nco] - eorbs_a[nco - 1])
        if 0 < nco < m
        else jnp.asarray(10.0, dtype=jnp.float64)
    )
    return c_on_occ_a, next_mo_occ_a, rho_a_new, p_tot_new, jnp.stack([rho_diff, hl_gap])


@partial(jax.jit, static_argnames=("nco", "nco_b", "use_f32"))
def _post_diag_open_gpu(
    x_mat: jax.Array,
    c_on_a: jax.Array,
    c_on_b: jax.Array,
    eorbs_a: jax.Array,
    eorbs_b: jax.Array,
    p_tot_old: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
    nco: int,
    nco_b: int,
    use_f32: bool = False,
) -> tuple[
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    m = x_mat.shape[0]
    c_on_occ_a, next_mo_occ_a, rho_a_new = _post_diag_spin_impl(x_mat, c_on_a, nco, 1.0, use_f32=use_f32)
    c_on_occ_b, next_mo_occ_b, rho_b_new = _post_diag_spin_impl(x_mat, c_on_b, nco_b, 1.0, use_f32=use_f32)
    p_tot_new, rho_diff = _pack_density_and_diff_impl(rho_a_new + rho_b_new, p_tot_old, iu, ju)
    if 0 < nco < m and 0 < nco_b < m:
        hl_gap = jnp.abs(
            jnp.minimum(eorbs_a[nco], eorbs_b[nco_b])
            - jnp.maximum(eorbs_a[nco - 1], eorbs_b[nco_b - 1])
        )
    else:
        hl_gap = jnp.asarray(10.0, dtype=jnp.float64)
    return (
        c_on_occ_a,
        c_on_occ_b,
        next_mo_occ_a,
        next_mo_occ_b,
        rho_a_new,
        rho_b_new,
        p_tot_new,
        jnp.stack([rho_diff, hl_gap]),
    )


@jax.jit
def _gdm_fock_to_on_gpu(f_ao: jax.Array, x_mat: jax.Array) -> jax.Array:
    """Transform AO Fock matrix `f_ao` to orthonormal basis `F_on = X^T F X` in exact FP64."""
    f_on = jnp.matmul(
        x_mat.T,
        jnp.matmul(f_ao, x_mat, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    return 0.5 * (f_on + f_on.T)


@jax.jit
def _gdm_eval_grad_diag_gpu(
    c_occ: jax.Array,
    c_virt: jax.Array,
    f_on: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Zero-eigh GDM gradient & diagonal orbital energies `(f_ov, eps_o, eps_v)` in exact FP64 (< 0.4 ms!)."""
    fc_o = jnp.matmul(f_on, c_occ, precision=jax.lax.Precision.HIGHEST)
    fc_v = jnp.matmul(f_on, c_virt, precision=jax.lax.Precision.HIGHEST)
    eps_o = jnp.sum(c_occ * fc_o, axis=0)
    eps_v = jnp.sum(c_virt * fc_v, axis=0)
    f_ov = jnp.matmul(c_occ.T, fc_v, precision=jax.lax.Precision.HIGHEST)
    return f_ov, eps_o, eps_v


@jax.jit
def _gdm_orthonormalize_gpu(c_on: jax.Array) -> jax.Array:
    """Exact FP64 column orthonormalization preserving occupied subspace span (fixes FP32-eigh entry)."""
    q_mat, _ = jnp.linalg.qr(c_on.astype(jnp.float64))
    return q_mat


@jax.jit
def _gdm_fock_and_grad_closed_gpu(
    f_ao: jax.Array,
    c_occ: jax.Array,
    c_virt: jax.Array,
    x_mat: jax.Array,
    occ_f: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-dispatch GDM Fock transform + exact commutator + Grassmann gradient (skips DIIS ring)."""
    m = f_ao.shape[0]
    f_on = jnp.matmul(
        x_mat.T,
        jnp.matmul(f_ao, x_mat, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    f_on = 0.5 * (f_on + f_on.T)
    fc_o = jnp.matmul(f_on, c_occ, precision=jax.lax.Precision.HIGHEST)
    fc_v = jnp.matmul(f_on, c_virt, precision=jax.lax.Precision.HIGHEST)
    eps_o = jnp.sum(c_occ * fc_o, axis=0)
    eps_v = jnp.sum(c_virt * fc_v, axis=0)
    f_ov = jnp.matmul(c_occ.T, fc_v, precision=jax.lax.Precision.HIGHEST)
    fp = occ_f * jnp.matmul(fc_o, c_occ.T, precision=jax.lax.Precision.HIGHEST)
    comm = fp - fp.T
    comm = comm.at[jnp.diag_indices(m)].set(0.0)
    max_e = jnp.max(jnp.abs(comm))
    avg_e = jnp.sqrt(jnp.sum(comm * comm) / float(m))
    return f_on, f_ov, eps_o, eps_v, jnp.stack([e1_j, e2_j, exc_j, max_e, avg_e])


@jax.jit
def _gdm_fock_and_grad_open_gpu(
    f_ao_a: jax.Array,
    f_ao_b: jax.Array,
    c_occ_a: jax.Array,
    c_virt_a: jax.Array,
    c_occ_b: jax.Array,
    c_virt_b: jax.Array,
    x_mat: jax.Array,
    e1_j: jax.Array,
    e2_j: jax.Array,
    exc_j: jax.Array,
) -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
    jax.Array, jax.Array, jax.Array, jax.Array,
]:
    """Single-dispatch open-shell GDM Fock transform + exact commutator + Grassmann gradient."""
    m = f_ao_a.shape[0]
    f_on_a = jnp.matmul(
        x_mat.T,
        jnp.matmul(f_ao_a, x_mat, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    f_on_a = 0.5 * (f_on_a + f_on_a.T)
    fc_oa = jnp.matmul(f_on_a, c_occ_a, precision=jax.lax.Precision.HIGHEST)
    fc_va = jnp.matmul(f_on_a, c_virt_a, precision=jax.lax.Precision.HIGHEST)
    eps_oa = jnp.sum(c_occ_a * fc_oa, axis=0)
    eps_va = jnp.sum(c_virt_a * fc_va, axis=0)
    f_ov_a = jnp.matmul(c_occ_a.T, fc_va, precision=jax.lax.Precision.HIGHEST)
    fp_a = jnp.matmul(fc_oa, c_occ_a.T, precision=jax.lax.Precision.HIGHEST)
    comm_a = fp_a - fp_a.T
    comm_a = comm_a.at[jnp.diag_indices(m)].set(0.0)
    max_a = jnp.max(jnp.abs(comm_a))
    avg_a = jnp.sqrt(jnp.sum(comm_a * comm_a) / float(m))

    f_on_b = jnp.matmul(
        x_mat.T,
        jnp.matmul(f_ao_b, x_mat, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    f_on_b = 0.5 * (f_on_b + f_on_b.T)
    fc_ob = jnp.matmul(f_on_b, c_occ_b, precision=jax.lax.Precision.HIGHEST)
    fc_vb = jnp.matmul(f_on_b, c_virt_b, precision=jax.lax.Precision.HIGHEST)
    eps_ob = jnp.sum(c_occ_b * fc_ob, axis=0)
    eps_vb = jnp.sum(c_virt_b * fc_vb, axis=0)
    f_ov_b = jnp.matmul(c_occ_b.T, fc_vb, precision=jax.lax.Precision.HIGHEST)
    fp_b = jnp.matmul(fc_ob, c_occ_b.T, precision=jax.lax.Precision.HIGHEST)
    comm_b = fp_b - fp_b.T
    comm_b = comm_b.at[jnp.diag_indices(m)].set(0.0)
    max_b = jnp.max(jnp.abs(comm_b))
    avg_b = jnp.sqrt(jnp.sum(comm_b * comm_b) / float(m))

    host_pack = jnp.stack([e1_j, e2_j, exc_j, max_a, avg_a, max_b, avg_b])
    return f_on_a, f_ov_a, eps_oa, eps_va, f_on_b, f_ov_b, eps_ob, eps_vb, host_pack


@jax.jit
def _gdm_pseudo_canon_fast_gpu(
    c_occ: jax.Array,
    c_virt: jax.Array,
    f_on: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fast exact-unitary pseudo-canonicalization (~9 ms vs 85 ms for large virtual blocks).

    Uses FP64 `eigh(f_oo)` and FP32 `eigh(f_vv)` followed by 2 FP64 Newton-Schulz orthogonalization
    sweeps so `W_v^T W_v = I` to machine precision (~1e-15) and exact FP64 diagonal orbital energies.
    """
    fc_o = jnp.matmul(f_on, c_occ, precision=jax.lax.Precision.HIGHEST)
    f_oo = jnp.matmul(c_occ.T, fc_o, precision=jax.lax.Precision.HIGHEST)
    f_oo = 0.5 * (f_oo + f_oo.T)
    eps_o, w_o = jnp.linalg.eigh(f_oo)

    fc_v = jnp.matmul(f_on, c_virt, precision=jax.lax.Precision.HIGHEST)
    f_vv = jnp.matmul(c_virt.T, fc_v, precision=jax.lax.Precision.HIGHEST)
    f_vv = 0.5 * (f_vv + f_vv.T)
    nv = c_virt.shape[1]
    if nv > 128:
        _, w_v32 = jnp.linalg.eigh(f_vv.astype(jnp.float32))
        w_v = w_v32.astype(jnp.float64)
        eye_v = jnp.eye(nv, dtype=jnp.float64)
        for _ in range(2):
            wt_w = jnp.matmul(w_v.T, w_v, precision=jax.lax.Precision.HIGHEST)
            w_v = 0.5 * jnp.matmul(w_v, 3.0 * eye_v - wt_w, precision=jax.lax.Precision.HIGHEST)
        c_virt_pc = jnp.matmul(c_virt, w_v, precision=jax.lax.Precision.HIGHEST)
        fc_v_pc = jnp.matmul(fc_v, w_v, precision=jax.lax.Precision.HIGHEST)
        eps_v = jnp.sum(c_virt_pc * fc_v_pc, axis=0)
    else:
        eps_v, w_v = jnp.linalg.eigh(f_vv)
        c_virt_pc = jnp.matmul(c_virt, w_v, precision=jax.lax.Precision.HIGHEST)
        fc_v_pc = jnp.matmul(fc_v, w_v, precision=jax.lax.Precision.HIGHEST)

    c_occ_pc = jnp.matmul(c_occ, w_o, precision=jax.lax.Precision.HIGHEST)
    f_ov_pc = jnp.matmul(c_occ_pc.T, fc_v_pc, precision=jax.lax.Precision.HIGHEST)
    return c_occ_pc, c_virt_pc, eps_o, eps_v, f_ov_pc


@jax.jit
def _gdm_pseudo_canon_gpu(
    c_occ: jax.Array,
    c_virt: jax.Array,
    f_on: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pseudo-canonicalize occupied & virtual subspaces in `f_on` (Van Voorhis & Head-Gordon 2002)."""
    fc_o = jnp.matmul(f_on, c_occ, precision=jax.lax.Precision.HIGHEST)
    f_oo = jnp.matmul(c_occ.T, fc_o, precision=jax.lax.Precision.HIGHEST)
    f_oo = 0.5 * (f_oo + f_oo.T)
    eps_o, w_o = jnp.linalg.eigh(f_oo)

    fc_v = jnp.matmul(f_on, c_virt, precision=jax.lax.Precision.HIGHEST)
    f_vv = jnp.matmul(c_virt.T, fc_v, precision=jax.lax.Precision.HIGHEST)
    f_vv = 0.5 * (f_vv + f_vv.T)
    eps_v, w_v = jnp.linalg.eigh(f_vv)

    c_occ_pc = jnp.matmul(c_occ, w_o, precision=jax.lax.Precision.HIGHEST)
    c_virt_pc = jnp.matmul(c_virt, w_v, precision=jax.lax.Precision.HIGHEST)
    f_ov_raw = jnp.matmul(c_occ.T, fc_v, precision=jax.lax.Precision.HIGHEST)
    f_ov_pc = jnp.matmul(
        w_o.T,
        jnp.matmul(f_ov_raw, w_v, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    return c_occ_pc, c_virt_pc, eps_o, eps_v, f_ov_pc, w_o, w_v


@jax.jit
def _gdm_geodesic_rotate_gpu(
    c_occ: jax.Array,
    c_virt: jax.Array,
    delta: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact unitary Grassmann geodesic `C_new = C @ exp([[0, -D], [D^T, 0]])` via compact Gram `eigh`.

    Avoids slow GPU FP64 `svd` (~67 ms -> ~6 ms, 11x faster) by diagonalizing the smaller Gram matrix
    `D D^T` (`n_occ x n_occ`) or `D^T D` (`n_virt x n_virt`), with smooth Taylor branches near `sigma = 0`.
    Preserves exact orthonormality to machine precision (~1e-15).
    """
    if c_occ.shape[1] <= c_virt.shape[1]:
        gram = jnp.matmul(delta, delta.T, precision=jax.lax.Precision.HIGHEST)
        gram = 0.5 * (gram + gram.T)
        lam, u = jnp.linalg.eigh(gram)
        lam = jnp.maximum(lam, 0.0)
        s = jnp.sqrt(lam)
        small = lam < 1.0e-8
        phi1 = jnp.where(small, 1.0 - lam / 6.0 + (lam * lam) / 120.0, jnp.sin(s) / jnp.where(small, 1.0, s))
        phi2 = jnp.where(small, -0.5 + lam / 24.0 - (lam * lam) / 720.0, (jnp.cos(s) - 1.0) / jnp.where(small, 1.0, lam))
        cos_m1 = jnp.cos(s) - 1.0
        ut_d = jnp.matmul(u.T, delta, precision=jax.lax.Precision.HIGHEST)
        a_o = jnp.matmul(c_occ, u, precision=jax.lax.Precision.HIGHEST)
        b_v = jnp.matmul(c_virt, ut_d.T, precision=jax.lax.Precision.HIGHEST)
        c_occ_new = c_occ + jnp.matmul(
            a_o * cos_m1[None, :] + b_v * phi1[None, :],
            u.T,
            precision=jax.lax.Precision.HIGHEST,
        )
        c_virt_new = c_virt + jnp.matmul(
            b_v * phi2[None, :] - a_o * phi1[None, :],
            ut_d,
            precision=jax.lax.Precision.HIGHEST,
        )
        return c_occ_new, c_virt_new

    gram = jnp.matmul(delta.T, delta, precision=jax.lax.Precision.HIGHEST)
    gram = 0.5 * (gram + gram.T)
    lam, v = jnp.linalg.eigh(gram)
    lam = jnp.maximum(lam, 0.0)
    s = jnp.sqrt(lam)
    small = lam < 1.0e-8
    phi1 = jnp.where(small, 1.0 - lam / 6.0 + (lam * lam) / 120.0, jnp.sin(s) / jnp.where(small, 1.0, s))
    phi2 = jnp.where(small, -0.5 + lam / 24.0 - (lam * lam) / 720.0, (jnp.cos(s) - 1.0) / jnp.where(small, 1.0, lam))
    cos_m1 = jnp.cos(s) - 1.0
    d_v = jnp.matmul(delta, v, precision=jax.lax.Precision.HIGHEST)
    a_v = jnp.matmul(c_virt, v, precision=jax.lax.Precision.HIGHEST)
    b_o = jnp.matmul(c_occ, d_v, precision=jax.lax.Precision.HIGHEST)
    c_occ_new = c_occ + jnp.matmul(
        b_o * phi2[None, :] + a_v * phi1[None, :],
        d_v.T,
        precision=jax.lax.Precision.HIGHEST,
    )
    c_virt_new = c_virt + jnp.matmul(
        a_v * cos_m1[None, :] - b_o * phi1[None, :],
        v.T,
        precision=jax.lax.Precision.HIGHEST,
    )
    return c_occ_new, c_virt_new


@jax.jit
def _gdm_geodesic_rotate_open_gpu(
    c_occ_a: jax.Array,
    c_virt_a: jax.Array,
    delta_a: jax.Array,
    c_occ_b: jax.Array,
    c_virt_b: jax.Array,
    delta_b: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-dispatch open-shell Grassmann geodesic update."""
    co_a, cv_a = _gdm_geodesic_rotate_gpu(c_occ_a, c_virt_a, delta_a)
    co_b, cv_b = _gdm_geodesic_rotate_gpu(c_occ_b, c_virt_b, delta_b)
    return co_a, cv_a, co_b, cv_b


def _gdm_pair_dot(
    a: tuple[np.ndarray, np.ndarray | None],
    b: tuple[np.ndarray, np.ndarray | None],
) -> float:
    val = float(np.dot(a[0].ravel(), b[0].ravel()))
    if a[1] is not None and b[1] is not None:
        val += float(np.dot(a[1].ravel(), b[1].ravel()))
    return val


def _gdm_lbfgs_direction(
    g_cur: tuple[np.ndarray, np.ndarray | None],
    h_diag: tuple[np.ndarray, np.ndarray | None],
    s_hist: list[tuple[np.ndarray, np.ndarray | None]],
    y_hist: list[tuple[np.ndarray, np.ndarray | None]],
    rho_hist: list[float],
) -> tuple[tuple[np.ndarray, np.ndarray | None], bool]:
    """Two-loop L-BFGS orbital-rotation descent direction with preconditioned Barzilai-Borwein scaling."""
    qa = g_cur[0].copy()
    qb = g_cur[1].copy() if g_cur[1] is not None else None
    m_h = len(s_hist)
    alphas = [0.0] * m_h
    for k in range(m_h - 1, -1, -1):
        ak = rho_hist[k] * _gdm_pair_dot(s_hist[k], (qa, qb))
        alphas[k] = ak
        qa -= ak * y_hist[k][0]
        if qb is not None and y_hist[k][1] is not None:
            qb -= ak * y_hist[k][1]

    # Preconditioned Barzilai-Borwein scale gamma = <s, y> / <y, H_diag^{-1} y>
    gamma = 1.0
    if m_h > 0:
        yl = y_hist[-1]
        y0_r = yl[0].ravel()
        yh_y = float(np.dot(y0_r, y0_r / h_diag[0].ravel()))
        if yl[1] is not None and h_diag[1] is not None:
            y1_r = yl[1].ravel()
            yh_y += float(np.dot(y1_r, y1_r / h_diag[1].ravel()))
        sy_last = 1.0 / rho_hist[-1]
        if yh_y > 1.0e-24 and sy_last > 0.0:
            gamma = float(np.clip(sy_last / yh_y, 0.1, 8.0))

    ra = gamma * (qa / h_diag[0])
    rb = (gamma * (qb / h_diag[1])) if (qb is not None and h_diag[1] is not None) else None

    for k in range(m_h):
        bk = rho_hist[k] * _gdm_pair_dot(y_hist[k], (ra, rb))
        diff = alphas[k] - bk
        ra += diff * s_hist[k][0]
        if rb is not None and s_hist[k][1] is not None:
            rb += diff * s_hist[k][1]

    pa = -ra
    pb = (-rb) if rb is not None else None
    if _gdm_pair_dot(g_cur, (pa, pb)) >= 0.0:
        pa = -(g_cur[0] / h_diag[0])
        pb = (-(g_cur[1] / h_diag[1])) if (g_cur[1] is not None and h_diag[1] is not None) else None
        return (pa, pb), True
    return (pa, pb), False


@partial(jax.jit, static_argnames=("n_occ_max",))
def _initial_guess_gpu_f32(
    f_guess: jax.Array,
    x_mat: jax.Array,
    n_occ_max: int,
) -> jax.Array:
    """Fast FP32 GPU Extended-Huckel/core initial guess (only occupied MOs transformed)."""
    x32 = x_mat.astype(jnp.float32)
    f32 = f_guess.astype(jnp.float32)
    f_on = jnp.matmul(
        x32.T,
        jnp.matmul(f32, x32, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    f_sym = jnp.float32(0.5) * (f_on + f_on.T)
    _, c_on = jnp.linalg.eigh(f_sym)
    c_occ = c_on[:, :n_occ_max]
    c_ao = jnp.matmul(x32, c_occ, precision=jax.lax.Precision.HIGHEST)
    signs = jnp.where(c_ao[0, :] < 0.0, jnp.float32(-1.0), jnp.float32(1.0))
    return (c_ao * signs[None, :]).astype(jnp.float64)


_SAD_ATOM_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_SAD_ANG_GRID: tuple[np.ndarray, np.ndarray] | None = None


def _vwn5_vc_np(rho: np.ndarray) -> np.ndarray:
    """Unpolarized VWN5 LDA correlation potential `v_c(rho)` for 1-atom spherical SAD."""
    rs = (3.0 / (4.0 * PI * rho)) ** (1.0 / 3.0)
    x = np.sqrt(rs)
    a_c, x0, b_c, c_c = 0.0310907, -0.10498, 3.72744, 12.9352
    q_c = math.sqrt(4.0 * c_c - b_c * b_c)
    x_poly = x * x + b_c * x + c_c
    x0_poly = x0 * x0 + b_c * x0 + c_c
    atan_t = np.arctan(q_c / (2.0 * x + b_c))
    ec = a_c * (
        np.log(x * x / x_poly)
        + (2.0 * b_c / q_c) * atan_t
        - (b_c * x0 / x0_poly) * (np.log((x - x0) ** 2 / x_poly) + (2.0 * (b_c + 2.0 * x0) / q_c) * atan_t)
    )
    dec_dx = a_c * (
        2.0 / x
        - (2.0 * x + b_c) / x_poly
        - (4.0 * b_c) / ((2.0 * x + b_c) ** 2 + q_c * q_c)
        - (b_c * x0 / x0_poly)
        * (
            2.0 / (x - x0)
            - (2.0 * x + b_c) / x_poly
            - 4.0 * (b_c + 2.0 * x0) / ((2.0 * x + b_c) ** 2 + q_c * q_c)
        )
    )
    return ec - (x / 6.0) * dec_dx


def _sad_build_occ(eps: np.ndarray, nel: float, temp: float = 0.0) -> np.ndarray:
    """Spherical degeneracy-averaged Aufbau (or smooth Fermi-Dirac) occupations for 1-atom SAD."""
    n_orb = len(eps)
    if temp > 0.0:
        lo = float(eps[0]) - 20.0 * temp
        hi = float(eps[-1]) + 20.0 * temp
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            occ = 2.0 / (1.0 + np.exp(np.clip((eps - mid) / temp, -60.0, 60.0)))
            if float(np.sum(occ)) > nel:
                hi = mid
            else:
                lo = mid
        mid = 0.5 * (lo + hi)
        return 2.0 / (1.0 + np.exp(np.clip((eps - mid) / temp, -60.0, 60.0)))

    occ = np.zeros(n_orb, dtype=np.float64)
    rem = float(nel)
    idx = 0
    while idx < n_orb and rem > 1.0e-12:
        j = idx + 1
        while j < n_orb and abs(float(eps[j]) - float(eps[idx])) < 1.0e-3:
            j += 1
        deg = j - idx
        cap = 2.0 * deg
        if rem >= cap:
            occ[idx:j] = 2.0
            rem -= cap
        else:
            occ[idx:j] = rem / deg
            rem = 0.0
        idx = j
    return occ


def _extract_single_atom_basis(ao_basis: BasisSetData, atom_idx: int) -> tuple[BasisSetData, np.ndarray, tuple[Any, ...]]:
    """Slice a single atom's basis shells out of `ao_basis` for cached spherical SAD."""
    sh_idx = np.where(ao_basis.shell_atom == atom_idx)[0]
    n_sh = len(sh_idx)
    f_idx_parts: list[np.ndarray] = []
    sh_fstart = np.empty(n_sh, dtype=np.int32)
    cur = 0
    sig_shells: list[tuple[Any, ...]] = []
    for loc_s, s_raw in enumerate(sh_idx):
        s = int(s_raw)
        sh_fstart[loc_s] = cur
        lv = int(ao_basis.shell_l[s])
        n_pr = int(ao_basis.shell_nprim[s])
        deg = ANG_DEG[lv]
        fs = int(ao_basis.shell_func_start[s])
        f_idx_parts.append(np.arange(fs, fs + deg, dtype=np.int32))
        cur += deg
        sig_shells.append(
            (
                lv,
                n_pr,
                tuple(round(float(v), 12) for v in ao_basis.shell_exps[s, :n_pr]),
                tuple(round(float(v), 12) for v in ao_basis.shell_coefs[s, :n_pr]),
            )
        )

    f_idx = np.concatenate(f_idx_parts) if f_idx_parts else np.empty(0, dtype=np.int32)
    m_at = len(f_idx)
    sh_l = ao_basis.shell_l[sh_idx].copy()
    sh_np = ao_basis.shell_nprim[sh_idx].copy()
    max_p = int(sh_np.max()) if n_sh > 0 else 1
    sh_exps = ao_basis.shell_exps[sh_idx, :max_p].copy()
    sh_coefs = ao_basis.shell_coefs[sh_idx, :max_p].copy()
    ns = int(np.sum(sh_l == 0))
    n_p = int(np.sum(sh_l == 1)) * 3
    n_d = int(np.sum(sh_l == 2)) * 6
    n_f = int(np.sum(sh_l == 3)) * 10
    func_sh = (
        np.repeat(np.arange(n_sh, dtype=np.int32), [ANG_DEG[int(lv)] for lv in sh_l])
        if n_sh > 0
        else np.empty(0, dtype=np.int32)
    )
    ao_at = BasisSetData(
        num_functions=m_at,
        num_shells=n_sh,
        nshell_by_l=(ns, n_p, n_d),
        shell_atom=np.zeros(n_sh, dtype=np.int32),
        shell_l=sh_l,
        shell_nprim=sh_np,
        shell_func_start=sh_fstart,
        shell_exps=sh_exps,
        shell_coefs=sh_coefs,
        func_atom=np.zeros(m_at, dtype=np.int32),
        func_shell=func_sh,
        func_l=ao_basis.func_l[f_idx].copy(),
        func_powers=ao_basis.func_powers[f_idx].copy(),
        func_axial_scale=ao_basis.func_axial_scale[f_idx].copy(),
        func_nprim=ao_basis.func_nprim[f_idx].copy(),
        func_exps=ao_basis.func_exps[f_idx, :max_p].copy(),
        func_coefs_raw_norm=ao_basis.func_coefs_raw_norm[f_idx, :max_p].copy(),
        func_coefs_eff=ao_basis.func_coefs_eff[f_idx, :max_p].copy(),
        indexii=np.arange(m_at, dtype=np.int32),
        atmin=np.array([float(ao_basis.atmin[atom_idx])], dtype=np.float64),
        atom_ns=np.array([ns], dtype=np.int32),
        atom_np=np.array([n_p], dtype=np.int32),
        atom_nd=np.array([n_d], dtype=np.int32),
        atom_nf=np.array([n_f], dtype=np.int32),
        nf_funcs=n_f,
        max_l=int(sh_l.max()) if n_sh > 0 else 0,
    )
    return ao_at, f_idx, tuple(sig_shells)


def _solve_atomic_sad_density(
    z: int,
    ao_at: BasisSetData,
    *,
    normalize: bool,
    spherical: bool,
    cache_key: tuple[Any, ...],
) -> np.ndarray:
    """Cached spherical-averaged 1-atom LDA-VWN5 KS-DFT density matrix `(m_at, m_at)`."""
    cached = _SAD_ATOM_CACHE.get(cache_key)
    if cached is not None:
        return cached

    global _SAD_ANG_GRID
    if _SAD_ANG_GRID is None:
        e_a, w_a = build_lebedev_grid(50)
        _SAD_ANG_GRID = (e_a, w_a / (4.0 * PI))
    e_ang, w_norm = _SAD_ANG_GRID

    m_at = ao_at.num_functions
    if m_at == 0 or z <= 0:
        return np.zeros((m_at, m_at), dtype=np.float64)

    s_at, h_pk, _ = compute_one_electron_integrals(
        ao_at,
        np.array([z], dtype=np.int32),
        np.zeros((1, 3), dtype=np.float64),
        normalize=normalize,
    )
    h_at = unpack_lower_operator(h_pk, m_at)
    t_c2s = build_cart_to_sph_matrix(ao_at, normalize=normalize) if spherical else None
    x_at, _ = _build_orthogonalizer_cpu(s_at, use_lowdin=True, t_c2s=t_c2s, s_eval_cut=1.0e-7)

    n_r = 64
    q_rad = np.arange(1, n_r + 1, dtype=np.float64) / (n_r + 1.0)
    rm = (RM2T_ANGSTROM[z] if z < len(RM2T_ANGSTROM) else 1.5) / BOHR
    r_k = rm * (q_rad / (1.0 - q_rad)) ** 2
    dr_dq = 2.0 * rm * q_rad / ((1.0 - q_rad) ** 3)
    w_r = 4.0 * PI * (r_k ** 2) * dr_dq / (n_r + 1.0)

    y_ang = (
        (e_ang[:, 0:1] ** ao_at.func_powers[None, :, 0])
        * (e_ang[:, 1:2] ** ao_at.func_powers[None, :, 1])
        * (e_ang[:, 2:3] ** ao_at.func_powers[None, :, 2])
    )
    ang_mat = (y_ang * w_norm[:, None]).T @ y_ang

    rad_mat = np.zeros((n_r, m_at), dtype=np.float64)
    r2 = r_k * r_k
    coefs_src = ao_at.func_coefs_eff if normalize else ao_at.func_coefs_raw_norm
    for i in range(m_at):
        np_i = int(ao_at.func_nprim[i])
        rad_mat[:, i] = (r_k ** int(ao_at.func_l[i])) * np.sum(
            coefs_src[i, :np_i][None, :] * np.exp(-r2[:, None] * ao_at.func_exps[i, :np_i][None, :]),
            axis=1,
        )

    ev0, c0 = _diag_fock_on_cpu(x_at.T @ h_at @ x_at)
    ca0 = x_at @ c0
    p_at = (ca0 * _sad_build_occ(ev0, float(z))[None, :]) @ ca0.T

    f_hist: list[np.ndarray] = []
    e_hist: list[np.ndarray] = []
    temp = 0.02 if z >= 21 else 0.0
    for it in range(1, 51):
        rho = np.maximum(np.einsum("km,mn,kn->k", rad_mat, p_at * ang_mat, rad_mat), 1.0e-30)
        dq = w_r * rho
        q_in = np.cumsum(dq) - 0.5 * dq
        dq_r = dq / r_k
        u_out = np.cumsum(dq_r[::-1])[::-1] - 0.5 * dq_r
        v_eff = (q_in / r_k + u_out) - ((3.0 / PI) ** (1.0 / 3.0)) * (rho ** (1.0 / 3.0)) + _vwn5_vc_np(rho)
        f_at = h_at + ang_mat * (rad_mat.T @ ((w_r * v_eff)[:, None] * rad_mat))
        f_on = x_at.T @ f_at @ x_at
        if it >= 2:
            p_on = x_at.T @ (s_at @ p_at @ s_at) @ x_at
            err = f_on @ p_on - p_on @ f_on
            f_hist.append(f_on)
            e_hist.append(err.ravel())
            if len(f_hist) > 6:
                f_hist.pop(0)
                e_hist.pop(0)
            nd = len(f_hist)
            if nd >= 2:
                b_mat = np.full((nd + 1, nd + 1), -1.0, dtype=np.float64)
                b_mat[nd, nd] = 0.0
                e_stk = np.stack(e_hist, axis=0)
                b_mat[:nd, :nd] = e_stk @ e_stk.T
                rhs = np.zeros(nd + 1, dtype=np.float64)
                rhs[nd] = -1.0
                try:
                    w_d = np.linalg.solve(b_mat, rhs)[:nd]
                    f_on = sum(w_d[k] * f_hist[k] for k in range(nd))
                except np.linalg.LinAlgError:
                    pass
        ev, c_on = _diag_fock_on_cpu(f_on)
        c_ao = x_at @ c_on
        occ = _sad_build_occ(ev, float(z), temp=temp)
        p_new = (c_ao * occ[None, :]) @ c_ao.T
        diff = float(np.max(np.abs(p_new - p_at)))
        p_at = (0.5 * p_at + 0.5 * p_new) if it <= 3 else p_new
        if diff < 1.0e-7:
            break

    p_at = 0.5 * (p_at + p_at.T)
    _SAD_ATOM_CACHE[cache_key] = p_at
    return p_at


def _build_sad_initial_density(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    nco: int,
    nco_b: int,
) -> tuple[np.ndarray, np.ndarray | None, None, None]:
    """Assemble block-diagonal Superposition of Atomic Densities (SAD) guess in `O(N_atom * m_at^2)`."""
    m = ao_basis.num_functions
    natom = len(geom.iz)
    p_sad = np.zeros((m, m), dtype=np.float64)
    z_sum = 0.0
    for at_idx in range(natom):
        z = int(geom.iz[at_idx])
        if z <= 0:
            continue
        ao_at, f_idx, sig_shells = _extract_single_atom_basis(ao_basis, at_idx)
        if len(f_idx) == 0:
            continue
        cache_key = (z, bool(cfg.norm), bool(cfg.spherical), sig_shells)
        p_at = _solve_atomic_sad_density(
            z, ao_at, normalize=cfg.norm, spherical=cfg.spherical, cache_key=cache_key
        )
        p_sad[np.ix_(f_idx, f_idx)] = p_at
        z_sum += float(z)

    if z_sum <= 0.0:
        if not cfg.open_shell:
            return p_sad, None, None, None
        return p_sad, p_sad.copy(), None, None

    if not cfg.open_shell:
        scale = (2.0 * float(nco)) / z_sum
        return (p_sad * scale if abs(scale - 1.0) > 1.0e-12 else p_sad), None, None, None
    return p_sad * (float(nco) / z_sum), p_sad * (float(nco_b) / z_sum), None, None


def _build_initial_density(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    h_tot_packed: np.ndarray,
    s_mat: np.ndarray,
    x_mat_np: np.ndarray,
    x_mat_j: jax.Array | None,
    nco: int,
    nco_b: int,
    workdir: Path,
    *,
    has_ecp: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Construct initial AO density `(rho_a, rho_b)` and occupied MOs `(mo_occ_a, mo_occ_b)`."""
    m = ao_basis.num_functions
    if cfg.vcinp:
        rst_path = Path(cfg.frestartin.strip())
        if not rst_path.is_absolute():
            rst_path = workdir / rst_path
        pa, pb, ca, cb = read_restart_with_mos(
            rst_path,
            m=m,
            nco=nco,
            nunp=cfg.nunp,
            open_shell=cfg.open_shell,
            indexii=ao_basis.indexii,
            rst_dens=cfg.rst_dens,
        )
        return pa, pb, ca, cb

    h_mat = unpack_lower_operator(h_tot_packed, m)

    # Broken-Symmetry UKS local Lowdin Zeeman seeding (iter 0 only -> unconstrained SCF thereafter)
    if cfg.open_shell and cfg.bs_spin_atoms:
        bs_seed = build_broken_symmetry_zeeman_bias(
            ao_basis,
            s_mat,
            cfg.bs_spin_atoms,
            strength_ha=cfg.bs_seed_strength_ha,
            prefer_l=cfg.hubbard_l,
        )
        if bs_seed is not None:
            va_seed, vb_seed = bs_seed
            # Extended-Huckel (Wolffberg-Helmholtz) base Hamiltonian gives proper valence d-shell ordering
            h_diag = np.diag(h_mat)
            f_base = 0.5 * 1.75 * s_mat * (h_diag[:, None] + h_diag[None, :])
            f_base[np.diag_indices(m)] = h_diag
            fa_on = x_mat_np.T @ ((f_base + va_seed) @ x_mat_np)
            fb_on = x_mat_np.T @ ((f_base + vb_seed) @ x_mat_np)
            _, ca_on = _diag_fock_on_cpu(fa_on)
            _, cb_on = _diag_fock_on_cpu(fb_on)
            ca_ao = x_mat_np @ ca_on
            cb_ao = x_mat_np @ cb_on
            ca_ao *= np.where(ca_ao[0, :] < 0.0, -1.0, 1.0)[None, :]
            cb_ao *= np.where(cb_ao[0, :] < 0.0, -1.0, 1.0)[None, :]
            ca_raw = ca_ao[:, :nco]
            cb_raw = cb_ao[:, :nco_b]
            p_a = (ca_raw @ ca_raw.T) if nco > 0 else np.zeros((m, m), dtype=np.float64)
            p_b = (cb_raw @ cb_raw.T) if nco_b > 0 else np.zeros((m, m), dtype=np.float64)
            return p_a, p_b, (ca_raw if nco > 0 else None), (cb_raw if nco_b > 0 else None)

    if cfg.initial_guess == 1:
        natom = len(geom.iz)
        rem_s = np.array([_ATOMIC_EEC_SPD.get(int(z), (float(z), 0.0, 0.0))[0] for z in geom.iz], dtype=np.float64)
        rem_p = np.array([_ATOMIC_EEC_SPD.get(int(z), (float(z), 0.0, 0.0))[1] for z in geom.iz], dtype=np.float64)
        rem_d = np.array([_ATOMIC_EEC_SPD.get(int(z), (float(z), 0.0, 0.0))[2] for z in geom.iz], dtype=np.float64)

        ns0, np0, nd0 = ao_basis.nshell_by_l
        diag = np.zeros(m, dtype=np.float64)

        for i in range(ns0):
            at = int(ao_basis.func_atom[i])
            if rem_s[at] >= 2.0:
                diag[i] = 2.0
                rem_s[at] -= 2.0
            elif rem_s[at] > 0.0:
                diag[i] = 1.0
                rem_s[at] = 0.0

        for i in range(ns0, ns0 + np0, 3):
            at = int(ao_basis.func_atom[i])
            if rem_p[at] >= 6.0:
                diag[i : i + 3] = 2.0
                rem_p[at] -= 6.0
            elif rem_p[at] > 0.0:
                diag[i : i + 3] = rem_p[at] / 3.0
                rem_p[at] = 0.0

        for i in range(ns0 + np0, ns0 + np0 + nd0, 6):
            at = int(ao_basis.func_atom[i])
            if rem_d[at] >= 10.0:
                diag[i : i + 6] = 5.0 / 3.0
                rem_d[at] -= 10.0
            elif rem_d[at] > 0.0:
                diag[i : i + 6] = rem_d[at] / 6.0
                rem_d[at] = 0.0

        z_sum = float(np.sum(geom.iz[:natom]))
        if not cfg.open_shell:
            return np.diag(diag * (2.0 * nco / z_sum)), None, None, None
        return (
            np.diag(diag * (float(nco) / z_sum)),
            np.diag(diag * (float(nco_b) / z_sum)),
            None,
            None,
        )

    if cfg.initial_guess == 0 and (not has_ecp) and len(geom.iz) > 1 and not (cfg.open_shell and nco == nco_b):
        return _build_sad_initial_density(cfg, geom, ao_basis, nco, nco_b)

    if cfg.initial_guess == 2:
        h_diag = np.diag(h_mat)
        f_guess = 0.5 * 1.75 * s_mat * (h_diag[:, None] + h_diag[None, :])
        f_guess[np.diag_indices(m)] = h_diag
    else:
        f_guess = h_mat

    if m < GPU_EIGH_M_CROSSOVER:
        f_on_np = x_mat_np.T @ (f_guess @ x_mat_np)
        _, c_on_np = _diag_fock_on_cpu(f_on_np)
        c_ao_np = x_mat_np @ c_on_np
        signs = np.where(c_ao_np[0, :] < 0.0, -1.0, 1.0)
        c_ao_np = c_ao_np * signs[None, :]
    else:
        assert x_mat_j is not None
        n_occ_max = max(nco, nco_b) if cfg.open_shell else nco
        if n_occ_max > 0:
            c_ao_occ_j = _initial_guess_gpu_f32(jnp.asarray(f_guess, dtype=jnp.float32), x_mat_j, n_occ_max)
            if not cfg.open_shell:
                p_tot_j = (
                    jnp.float32(2.0)
                    * jnp.matmul(
                        c_ao_occ_j.astype(jnp.float32),
                        c_ao_occ_j.astype(jnp.float32).T,
                        precision=jax.lax.Precision.HIGHEST,
                    )
                ).astype(jnp.float64)
                return np.asarray(p_tot_j, dtype=np.float64), None, math.sqrt(2.0) * np.asarray(c_ao_occ_j, dtype=np.float64), None
            ca_j = c_ao_occ_j[:, :nco].astype(jnp.float32)
            cb_j = c_ao_occ_j[:, :nco_b].astype(jnp.float32)
            pa_np = np.asarray(jnp.matmul(ca_j, ca_j.T, precision=jax.lax.Precision.HIGHEST), dtype=np.float64) if nco > 0 else np.zeros((m, m), dtype=np.float64)
            pb_np = np.asarray(jnp.matmul(cb_j, cb_j.T, precision=jax.lax.Precision.HIGHEST), dtype=np.float64) if nco_b > 0 else np.zeros((m, m), dtype=np.float64)
            return pa_np, pb_np, (np.asarray(c_ao_occ_j[:, :nco], dtype=np.float64) if nco > 0 else None), (np.asarray(c_ao_occ_j[:, :nco_b], dtype=np.float64) if nco_b > 0 else None)
        c_ao_np = np.zeros((m, 0), dtype=np.float64)

    if not cfg.open_shell:
        ca_raw = c_ao_np[:, :nco]
        p_tot = 2.0 * (ca_raw @ ca_raw.T) if nco > 0 else np.zeros((m, m), dtype=np.float64)
        ca_occ = (math.sqrt(2.0) * ca_raw) if nco > 0 else None
        return p_tot, None, ca_occ, None
    ca_raw = c_ao_np[:, :nco]
    cb_raw = c_ao_np[:, :nco_b]
    p_a = (ca_raw @ ca_raw.T) if nco > 0 else np.zeros((m, m), dtype=np.float64)
    p_b = (cb_raw @ cb_raw.T) if nco_b > 0 else np.zeros((m, m), dtype=np.float64)
    return p_a, p_b, (ca_raw if nco > 0 else None), (cb_raw if nco_b > 0 else None)


def _solve_pulay_diis_weights(emat: np.ndarray) -> np.ndarray:
    """Solve `(ndiist+1)x(ndiist+1)` Pulay DIIS system using exact LAPACK `dgels`."""
    n = emat.shape[0]
    a_mat = np.zeros((n + 1, n + 1), dtype=np.float64, order="F")
    a_mat[:n, :n] = emat
    a_mat[:n, n] = -1.0
    a_mat[n, :n] = -1.0
    rhs = np.zeros((n + 1, 1), dtype=np.float64, order="F")
    rhs[n, 0] = -1.0
    _, x_sol, info = sp_lapack.dgels(a_mat, rhs)
    if info != 0:
        x_ls, *_ = np.linalg.lstsq(a_mat, rhs[:, 0], rcond=None)
        return x_ls[:n]
    return np.asarray(x_sol[:n, 0], dtype=np.float64)


def _parabolic_line_search_11(e_vals: np.ndarray) -> float:
    """Exact `line_search(11, E_lambda, 1.0D0, Blambda)` (`lioamber/liosubs/line_search.f90:25-41`)."""
    imin = int(np.argmin(e_vals))
    if imin == 0:
        return 0.0
    if imin == len(e_vals) - 1:
        return float(len(e_vals) - 1)
    de2 = abs(float(e_vals[imin]) - float(e_vals[imin + 1]))
    de1 = abs(float(e_vals[imin]) - float(e_vals[imin - 1]))
    if de1 + de2 < 1e-30:
        return float(imin)
    best = float(imin) - 0.5 * (de2 - de1) / (de1 + de2)
    return max(0.0, min(10.0, best))


# ---------------------------------------------------------------------------
# Fast Host C/BLAS SCF Helpers for `M <= CPU_LINALG_M_CUTOFF` (`M <= 96`)
# ---------------------------------------------------------------------------

_LAST_CON_GPU: dict[int, jax.Array] = {}


@partial(
    jax.jit,
    static_argnames=(
        "m",
        "m_on",
        "nco",
        "ndiis",
        "conver_method",
        "need_exc_iter",
        "init_has_mo",
        "omega_rs",
        "hf_alpha",
        "hf_beta",
    ),
)
def _run_scf_gpu_closed_while_jit(
    m: int,
    m_on: int,
    nco: int,
    ndiis: int,
    conver_method: int,
    need_exc_iter: bool,
    init_has_mo: bool,
    omega_rs: float,
    hf_alpha: float,
    hf_beta: float,
    nmax_cur: jax.Array,       # int32 scalar
    told: jax.Array,           # float64 scalar
    etold: jax.Array,          # float64 scalar
    good_cut: jax.Array,       # float64 scalar
    damping_factor: jax.Array, # float64 scalar
    enuc_plus_ens: jax.Array,  # float64 scalar
    p_tot_init: jax.Array,     # (MM,) float64
    rho_a_init: jax.Array,     # (M, M) float64
    mo_occ_init: jax.Array,    # (M, nco) float64 (used iff init_has_mo)
    c_on_init: jax.Array,      # (m_on, m_on) float64 warm-start eigenvectors
    x_mat: jax.Array,          # (M, m_on) float64
    y_mat: jax.Array,          # (M, m_on) float64
    h_tot_packed: jax.Array,   # (MM,) float64
    tril_i: jax.Array,         # (MM,) int32
    tril_j: jax.Array,         # (MM,) int32
    pack_scale: jax.Array,     # (MM,) float64 (1 on diag, 2 off-diag)
    cool_d: jax.Array,         # (Md, MM) float64
    g_inv: jax.Array,          # (Md, Md) float64
    g_mat: jax.Array,          # (Md, Md) float64
    phi4: jax.Array,           # (4, P, M) xc_dtype
    hess1: jax.Array,          # (3, P, M) xc_dtype
    hess2: jax.Array,          # (3, P, M) xc_dtype
    weights: jax.Array,        # (P,) xc_dtype
    warm_guess: jax.Array,     # bool scalar (enable instant DIIS at niter=2 in quadratic basin)
) -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
]:
    """Zero-host-sync GPU-resident closed-shell Pulay-DIIS SCF loop (`M_on <= 96`)."""
    from .cuda_ffi import sym_eigh_warm_cuda

    xc_dtype = phi4.dtype
    sqrt2 = math.sqrt(2.0)
    eye_ndiis = jnp.eye(ndiis, dtype=jnp.float64)
    idx_ndiis = jnp.arange(ndiis, dtype=jnp.int32)
    rhs_diis = jnp.zeros((ndiis + 1,), dtype=jnp.float64).at[ndiis].set(-1.0)
    zero_diag_mask = ~jnp.eye(m_on, dtype=bool)
    inv_m = 1.0 / float(m)

    def _one_scf_iter(state, *, use_mo_flag: bool):
        (
            niter, _converged, p_tot, rho_a, mo_occ_scaled, c_on_prev,
            _eorbs_a, _mo_a, fock_damped, has_damped, scf_prev_was_diis,
            evieja, rho_diff, _e_diff, _diis_err_last,
            fock_ring, err_ring, emat_full, ring_count, ring_head,
        ) = state

        niter = niter + jnp.int32(1)

        # 1. Fused GPU RI-J + Tier-1 single-block XC Fock
        rc = jnp.matmul(cool_d, p_tot, precision=jax.lax.Precision.HIGHEST)
        af = jnp.matmul(g_inv, rc, precision=jax.lax.Precision.HIGHEST)
        e2 = jnp.dot(af, rc) - 0.5 * jnp.dot(af, jnp.matmul(g_mat, af, precision=jax.lax.Precision.HIGHEST))
        f_hj_p = h_tot_packed + jnp.matmul(af, cool_d, precision=jax.lax.Precision.HIGHEST)
        f_hj = jnp.zeros((m, m), dtype=jnp.float64).at[tril_i, tril_j].set(f_hj_p).at[tril_j, tril_i].set(f_hj_p)

        fac_xc = (mo_occ_scaled if use_mo_flag else rho_a).astype(xc_dtype)
        e_xc, v_xc = _eval_block_closed(
            True, need_exc_iter, use_mo_flag, fac_xc, phi4, hess1, hess2, weights,
            omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
        )
        f_ao = f_hj + v_xc
        e1 = jnp.dot(p_tot, h_tot_packed)
        e_iter = e1 + e2 + enuc_plus_ens + (e_xc if need_exc_iter else 0.0)

        # 2. AO -> ON basis change & DIIS commutator
        p_on = jnp.matmul(y_mat.T, jnp.matmul(rho_a, y_mat, precision=jax.lax.Precision.HIGHEST), precision=jax.lax.Precision.HIGHEST)
        f_on_raw = jnp.matmul(x_mat.T, jnp.matmul(f_ao, x_mat, precision=jax.lax.Precision.HIGHEST), precision=jax.lax.Precision.HIGHEST)
        fp = jnp.matmul(f_on_raw, p_on, precision=jax.lax.Precision.HIGHEST)
        comm = jnp.where(zero_diag_mask, fp - fp.T, 0.0)
        diis_error = jnp.max(jnp.abs(comm))

        # 3. Ring buffer + Pulay B-matrix update
        ring_head = (ring_head + jnp.int32(1)) % jnp.int32(ndiis)
        ring_count = jnp.minimum(ring_count + jnp.int32(1), jnp.int32(ndiis))
        fock_ring = fock_ring.at[ring_head].set(f_on_raw)
        err_ring = err_ring.at[ring_head].set(comm)
        row_dots = -jnp.matmul(err_ring.reshape(ndiis, m_on * m_on), comm.reshape(m_on * m_on), precision=jax.lax.Precision.HIGHEST)
        emat_full = emat_full.at[ring_head, :].set(row_dots).at[:, ring_head].set(row_dots)

        # 4. DIIS vs Fock damping decision
        if conver_method == 2:
            diis_on = (niter > 2) | (warm_guess & (niter == 2) & (diis_error < 0.05))
        else:
            diis_on = ((niter > 2) & (rho_diff < good_cut)) | (warm_guess & (niter == 2) & (diis_error < 0.05))
        cur_energy_rise = jnp.where(niter > 1, e_iter - evieja, 0.0)
        diis_on = jnp.where(scf_prev_was_diis & (rho_diff < 0.1) & (cur_energy_rise > 10.0), False, diis_on)
        scf_prev_was_diis = diis_on

        def _do_diis(_):
            active = idx_ndiis < ring_count
            b_top = jnp.where(active[:, None] & active[None, :], emat_full, eye_ndiis)
            b_side = jnp.where(active, -1.0, 0.0)
            b_mat = jnp.zeros((ndiis + 1, ndiis + 1), dtype=jnp.float64)
            b_mat = b_mat.at[:ndiis, :ndiis].set(b_top)
            b_mat = b_mat.at[:ndiis, ndiis].set(b_side)
            b_mat = b_mat.at[ndiis, :ndiis].set(b_side)
            sol = jnp.linalg.solve(b_mat, rhs_diis)
            w_raw = jnp.where(active, sol[:ndiis], 0.0)
            ok = jnp.all(jnp.isfinite(w_raw)) & (jnp.max(jnp.abs(w_raw)) < 1.0e5)
            w_fb = jax.nn.one_hot(ring_head, ndiis, dtype=jnp.float64)
            w = jnp.where(ok, w_raw, w_fb)
            f_ext = jnp.matmul(w, fock_ring.reshape(ndiis, m_on * m_on), precision=jax.lax.Precision.HIGHEST).reshape(m_on, m_on)
            return f_ext, fock_damped, jnp.bool_(False)

        def _do_damp(_):
            is_first = (niter == 1) | (~has_damped)
            fd_new = jnp.where(is_first, f_ao, (f_ao + damping_factor * fock_damped) / (1.0 + damping_factor))
            f_on_d = jnp.matmul(x_mat.T, jnp.matmul(fd_new, x_mat, precision=jax.lax.Precision.HIGHEST), precision=jax.lax.Precision.HIGHEST)
            return f_on_d, fd_new, jnp.bool_(True)

        f_on, fock_damped, has_damped = jax.lax.cond(diis_on, _do_diis, _do_damp, operand=None)

        # 5. Warm-start exact FP64 GPU eigensolver (~0.36 ms, 3e-16 residual, ZERO host sync!)
        eorbs_new, c_on_new = sym_eigh_warm_cuda(f_on, c_on_prev)

        # 6. MOC base change + density build + convergence check
        mo_new = jnp.matmul(x_mat, c_on_new, precision=jax.lax.Precision.HIGHEST)
        mo_new = mo_new * jnp.where(mo_new[0, :] < 0.0, -1.0, 1.0)[None, :]
        ca_slice = mo_new[:, :nco]
        rho_new = 2.0 * jnp.matmul(ca_slice, ca_slice.T, precision=jax.lax.Precision.HIGHEST)
        mo_occ_new = sqrt2 * ca_slice

        p_tot_new = rho_new[tril_i, tril_j] * pack_scale
        delta_p = p_tot_new - p_tot
        rho_diff_new = jnp.sqrt(2.0 * jnp.dot(delta_p, delta_p)) * inv_m
        e_diff_new = jnp.abs(e_iter - evieja)

        tight_ok = (rho_diff_new < told) & (diis_error < 1.0e-4)
        noise_ok = (diis_error < 1.0e-4) & (rho_diff_new < 5.0 * told) & (e_diff_new < 5.0e-6)
        conv_new = (e_diff_new < etold) & (tight_ok | noise_ok)

        return (
            niter, conv_new, p_tot_new, rho_new, mo_occ_new, c_on_new,
            eorbs_new, mo_new, fock_damped, has_damped, scf_prev_was_diis,
            e_iter, rho_diff_new, e_diff_new, diis_error,
            fock_ring, err_ring, emat_full, ring_count, ring_head,
        )

    init_state = (
        jnp.int32(0),
        jnp.bool_(False),
        p_tot_init,
        rho_a_init,
        mo_occ_init,
        c_on_init,
        jnp.zeros((m_on,), dtype=jnp.float64),
        jnp.zeros((m, m_on), dtype=jnp.float64),
        jnp.zeros((m, m), dtype=jnp.float64),
        jnp.bool_(False),
        jnp.bool_(False),
        jnp.float64(0.0),
        jnp.float64(1.0e10),
        jnp.float64(1.0e10),
        jnp.float64(1.0e10),
        jnp.zeros((ndiis, m_on, m_on), dtype=jnp.float64),
        jnp.zeros((ndiis, m_on, m_on), dtype=jnp.float64),
        jnp.zeros((ndiis, ndiis), dtype=jnp.float64),
        jnp.int32(0),
        jnp.int32(-1),
    )

    # Execute iteration 1 with init_has_mo (dense rho if from MD density guess, else MO)
    state1 = _one_scf_iter(init_state, use_mo_flag=init_has_mo)

    # Execute iterations 2..nmax_cur+1 strictly on GPU using fast use_mo=True!
    def _cond_fn(st):
        return (~st[1]) & (st[0] <= nmax_cur)

    def _body_fn(st):
        return _one_scf_iter(st, use_mo_flag=True)

    fin = jax.lax.while_loop(_cond_fn, _body_fn, state1)
    return (
        fin[1],   # converged
        fin[0],   # niter
        fin[11],  # evieja (final e_iter)
        fin[6],   # eorbs_a
        fin[7],   # mo_a
        fin[3],   # rho_a
        fin[2],   # p_tot
        fin[4],   # mo_occ_scaled
        fin[5],   # c_on_fin (cached for warm-start on next MD step!)
        fin[12],  # rho_diff
        fin[13],  # e_diff
    )


@partial(jax.jit, static_argnames=("need_energy", "use_mo", "omega_rs", "hf_alpha", "hf_beta"))
def _eval_j_and_xc_closed_eager_single_gpu(
    need_energy: bool,
    use_mo: bool,
    p_tot_pack: jax.Array,   # (MM,) float64
    factor_or_p: jax.Array,  # (M, nco) or (M, M) xc_dtype
    cool_d: jax.Array,       # (Md, MM) float64
    g_inv: jax.Array,        # (Md, Md) float64
    g_mat: jax.Array,        # (Md, Md) float64
    h_tot_packed: jax.Array, # (MM,) float64
    tril_i: jax.Array,       # (MM,) int32
    tril_j: jax.Array,       # (MM,) int32
    phi4: jax.Array,         # (4, P, M) xc_dtype
    hess1: jax.Array,        # (3, P, M) xc_dtype
    hess2: jax.Array,        # (3, P, M) xc_dtype
    weights: jax.Array,      # (P,) xc_dtype
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fused GPU Coulomb RI-J + Tier-1 single-block XC Fock builder (zero `cool_d` host copy)."""
    m = factor_or_p.shape[0]
    rc = jnp.matmul(cool_d, p_tot_pack, precision=jax.lax.Precision.HIGHEST)
    af = jnp.matmul(g_inv, rc, precision=jax.lax.Precision.HIGHEST)
    e2 = jnp.dot(af, rc) - 0.5 * jnp.dot(af, jnp.matmul(g_mat, af, precision=jax.lax.Precision.HIGHEST))
    f_hj_p = h_tot_packed + jnp.matmul(af, cool_d, precision=jax.lax.Precision.HIGHEST)
    f_hj = jnp.zeros((m, m), dtype=jnp.float64).at[tril_i, tril_j].set(f_hj_p).at[tril_j, tril_i].set(f_hj_p)

    e_xc, v_xc = _eval_block_closed(
        True, need_energy, use_mo, factor_or_p, phi4, hess1, hess2, weights,
        omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
    )
    return e2, e_xc, f_hj + v_xc


def _run_scf_cpu_linalg_loop(
    cfg: LioConfig,
    m: int,
    nco: int,
    nco_b: int,
    enuc: float,
    ens: float,
    h_tot_packed: np.ndarray,
    coulomb: CoulombFitData,
    xc_cache_scf: XCCache,
    x_mat_np: np.ndarray,
    y_mat_np: np.ndarray,
    rho_a_np: np.ndarray,
    rho_b_np: np.ndarray | None,
    ca_occ_np: np.ndarray | None,
    cb_occ_np: np.ndarray | None,
    v_bias_a_np: np.ndarray | None,
    v_bias_b_np: np.ndarray | None,
    tmr: HierarchicalTimer,
    step_callback: Callable[[SCFStepLog], None] | None,
    ls_switch_callback: Callable[[int], None] | None,
    exch_full_fit: ExchangeLRFitData | None = None,
    exch_lr_fit: ExchangeLRFitData | None = None,
    hubbard_u_spec: HubbardUSpec | None = None,
    pcm_cavity: Any = None,
    polarizable_mm: Any = None,
    has_warm_guess: bool = False,
) -> tuple[bool, int, float, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None, np.ndarray | None, list[SCFStepLog]]:
    """L1/L2-cache-resident C/OpenBLAS/LAPACK SCF loop for small `M <= 96` (with GPU Tier-1 XC)."""
    iu_np, ju_np = np.triu_indices(m)
    mm = (m * (m + 1)) // 2

    use_fused_gpu_j_xc = (
        (not cfg.open_shell)
        and (xc_cache_scf.mode == "eager_single")
        and (xc_cache_scf.eager_phi4 is not None)
        and (xc_cache_scf.eager_hess1 is not None)
        and (xc_cache_scf.eager_hess2 is not None)
        and (xc_cache_scf.eager_weights is not None)
        and coulomb.is_dense_ordered
        and (not coulomb.use_cholesky_g)
        and (exch_full_fit is None)
        and (exch_lr_fit is None)
        and (hubbard_u_spec is None)
        and (pcm_cavity is None)
        and (polarizable_mm is None)
    )

    c_full_np: np.ndarray | None = None
    g_inv_np: np.ndarray | None = None
    g_mat_np: np.ndarray | None = None
    h_tot_j: jax.Array | None = None
    tril_i_j: jax.Array | None = None
    tril_j_j: jax.Array | None = None

    def _ensure_cpu_coulomb() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal c_full_np, g_inv_np, g_mat_np
        if c_full_np is not None and g_inv_np is not None and g_mat_np is not None:
            return c_full_np, g_inv_np, g_mat_np
        if coulomb.is_dense_ordered:
            c_raw, gi_raw, gm_raw = jax.device_get((coulomb.cool_d.T, coulomb.g_inv, coulomb.g_mat))
            c_full_np = np.ascontiguousarray(c_raw, dtype=np.float64)
            g_inv_np = np.asarray(gi_raw, dtype=np.float64)
            g_mat_np = np.asarray(gm_raw, dtype=np.float64)
        else:
            c_full_np = np.zeros((mm, coulomb.md), dtype=np.float64)
            if coulomb.kkind_d.shape[0] > 0:
                c_full_np[np.asarray(coulomb.kkind_d)] += np.asarray(coulomb.cool_d.T, dtype=np.float64)
            if coulomb.kkind_s.shape[0] > 0:
                c_full_np[np.asarray(coulomb.kkind_s)] += np.asarray(coulomb.cool_s.T, dtype=np.float64)
            g_inv_np = np.asarray(coulomb.g_inv, dtype=np.float64)
            g_mat_np = np.asarray(coulomb.g_mat, dtype=np.float64)
        return c_full_np, g_inv_np, g_mat_np

    if use_fused_gpu_j_xc:
        h_tot_j = jnp.asarray(h_tot_packed, dtype=jnp.float64)
        tril_i_j = jnp.asarray(ju_np, dtype=jnp.int32)
        tril_j_j = jnp.asarray(iu_np, dtype=jnp.int32)
    else:
        _ensure_cpu_coulomb()

    def _solve_j_cpu(p_pack: np.ndarray, energy_only: bool = False) -> tuple[float, np.ndarray]:
        c_mat, gi_mat, gm_mat = _ensure_cpu_coulomb()
        rc = p_pack @ c_mat
        af = gi_mat @ rc
        e2 = float(np.dot(af, rc) - 0.5 * np.dot(af, gm_mat @ af))
        if energy_only:
            return e2, h_tot_packed
        return e2, h_tot_packed + (c_mat @ af)

    def _pack_dens_cpu(rho_mat: np.ndarray) -> np.ndarray:
        dbl = rho_mat * 2.0
        dbl[np.diag_indices(m)] = np.diag(rho_mat)
        return dbl[ju_np, iu_np]

    p_tot_np = _pack_dens_cpu(rho_a_np if not cfg.open_shell else (rho_a_np + rho_b_np))

    ndiis = cfg.ndiis
    conver_method = cfg.conver_method
    rho_ls_mode = cfg.rho_ls
    nmax_cur = cfg.nmax

    m_on = x_mat_np.shape[1]

    # Zero-host-sync GPU-resident closed-shell Pulay-DIIS SCF loop (`M_on <= 96`)!
    from .cuda_ffi import cuda_ffi_available

    if (
        use_fused_gpu_j_xc
        and cuda_ffi_available()
        and (m_on <= 96)
        and (nco > 0)
        and (conver_method in (2, 3))
        and (not cfg.level_shift)
        and (v_bias_a_np is None)
        and (step_callback is None)
        and (not cfg.verbose)
        and (tmr.level == 0)
        and (rho_ls_mode in (0, 1))
        and (h_tot_j is not None)
        and (tril_i_j is not None)
        and (tril_j_j is not None)
        and (xc_cache_scf.eager_phi4 is not None)
        and (xc_cache_scf.eager_hess1 is not None)
        and (xc_cache_scf.eager_hess2 is not None)
        and (xc_cache_scf.eager_weights is not None)
    ):
        init_has_mo = (ca_occ_np is not None) and (ca_occ_np.shape[1] == nco)
        mo_occ_init_j = (
            jnp.asarray(ca_occ_np, dtype=jnp.float64)
            if init_has_mo
            else jnp.zeros((m, nco), dtype=jnp.float64)
        )
        c_on_cached = _LAST_CON_GPU.get(m_on)
        c_on_init_j = (
            c_on_cached
            if (c_on_cached is not None and c_on_cached.shape == (m_on, m_on))
            else jnp.eye(m_on, dtype=jnp.float64)
        )
        pack_scale_j = jnp.where(tril_i_j == tril_j_j, 1.0, 2.0)
        (
            conv_j, niter_j, evieja_j, eorbs_j, mo_j, rho_j, ptot_j,
            mo_occ_j, c_on_fin_j, rdiff_j, ediff_j,
        ) = _run_scf_gpu_closed_while_jit(
            m, m_on, nco, ndiis, conver_method, cfg.energy_all_iterations, init_has_mo,
            xc_cache_scf.omega_rs, xc_cache_scf.hf_alpha, xc_cache_scf.hf_beta,
            jnp.int32(nmax_cur),
            jnp.float64(cfg.told),
            jnp.float64(cfg.etold),
            jnp.float64(cfg.good_cut),
            jnp.float64(cfg.damping_factor),
            jnp.float64(enuc + ens),
            jnp.asarray(p_tot_np, dtype=jnp.float64),
            jnp.asarray(rho_a_np, dtype=jnp.float64),
            mo_occ_init_j,
            c_on_init_j,
            jnp.asarray(x_mat_np, dtype=jnp.float64),
            jnp.asarray(y_mat_np, dtype=jnp.float64),
            h_tot_j,
            tril_i_j,
            tril_j_j,
            pack_scale_j,
            coulomb.cool_d,
            coulomb.g_inv,
            coulomb.g_mat,
            xc_cache_scf.eager_phi4,
            xc_cache_scf.eager_hess1,
            xc_cache_scf.eager_hess2,
            xc_cache_scf.eager_weights,
            jnp.bool_(has_warm_guess),
        )
        _LAST_CON_GPU[m_on] = c_on_fin_j
        (
            conv_h, niter_h, evieja_h, eorbs_h, mo_h, rho_h, ptot_h, mo_occ_h, rdiff_h, ediff_h
        ) = jax.device_get((
            conv_j, niter_j, evieja_j, eorbs_j, mo_j, rho_j, ptot_j, mo_occ_j, rdiff_j, ediff_j
        ))
        conv_b = bool(conv_h)
        niter_i = int(niter_h)
        if conv_b or (rho_ls_mode == 0):
            return (
                conv_b,
                niter_i,
                float(evieja_h),
                np.array(eorbs_h, dtype=np.float64, copy=True),
                None,
                np.array(mo_h, dtype=np.float64, copy=True),
                None,
                np.array(rho_h, dtype=np.float64, copy=True),
                None,
                np.array(ptot_h, dtype=np.float64, copy=True),
                np.array(mo_occ_h, dtype=np.float64, copy=True),
                None,
                [SCFStepLog(step=niter_i, energy_iter=float(evieja_h), rho_diff=float(rdiff_h), e_diff=float(ediff_h))],
            )
        # If rho_ls_mode == 1 and not converged within nmax_cur, fall through to CPU line-search!
        rho_a_np = np.array(rho_h, dtype=np.float64, copy=True)
        p_tot_np = np.array(ptot_h, dtype=np.float64, copy=True)
        ca_occ_np = np.array(mo_occ_h, dtype=np.float64, copy=True)
        if ls_switch_callback is not None:
            ls_switch_callback(nmax_cur)
        rho_ls_mode = 3
        nmax_cur = 2 * nmax_cur

    fock_ring_a = np.zeros((ndiis, m_on, m_on), dtype=np.float64)
    err_ring_a = np.zeros((ndiis, m_on, m_on), dtype=np.float64)
    fock_ring_b = np.zeros((ndiis, m_on, m_on), dtype=np.float64) if cfg.open_shell else None
    err_ring_b = np.zeros((ndiis, m_on, m_on), dtype=np.float64) if cfg.open_shell else None
    diis_head = -1
    emat_win = np.zeros((0, 0), dtype=np.float64)
    slot_order: list[int] = []
    energy_hist: list[float] = []

    fock_damped_a = np.zeros((m, m), dtype=np.float64)
    fock_damped_b = np.zeros((m, m), dtype=np.float64) if cfg.open_shell else None
    has_damped = False

    evieja = 0.0
    rho_diff = 1.0e10
    scf_prev_was_diis = False
    hl_gap = 10.0
    diis_started = False
    bdiis_started = False

    ls_first_call = True
    ls_pstepsize = 1.0
    ls_elast = 0.0

    converged = False
    niter = 0
    history: list[SCFStepLog] = []

    eorbs_a = np.zeros((m_on,), dtype=np.float64)
    eorbs_b = np.zeros((m_on,), dtype=np.float64) if cfg.open_shell else None
    mo_a = np.zeros((m, m_on), dtype=np.float64)
    mo_b = np.zeros((m, m_on), dtype=np.float64) if cfg.open_shell else None
    cur_mo_a = ca_occ_np
    cur_mo_b = cb_occ_np

    while (not converged) and (niter <= nmax_cur):
        niter += 1
        rec = IterTimingRecord(step=niter)
        t_iter0 = time.perf_counter()
        tmr.start("Iteration")

        t_fock0 = time.perf_counter()
        tmr.start("Fock integrals")
        need_exc_iter = cfg.energy_all_iterations
        if use_fused_gpu_j_xc:
            assert (
                h_tot_j is not None and tril_i_j is not None and tril_j_j is not None
                and xc_cache_scf.eager_phi4 is not None and xc_cache_scf.eager_hess1 is not None
                and xc_cache_scf.eager_hess2 is not None and xc_cache_scf.eager_weights is not None
            )
            t_xc0 = time.perf_counter()
            tmr.start("Exchange-correlation Fock")
            use_mo_iter = cur_mo_a is not None and cur_mo_a.shape[1] > 0
            fac_j = jnp.asarray(cur_mo_a if use_mo_iter else rho_a_np, dtype=xc_cache_scf.dtype)
            e2_j, exc_j, f_ao_j = _eval_j_and_xc_closed_eager_single_gpu(
                need_exc_iter,
                use_mo_iter,
                jnp.asarray(p_tot_np, dtype=jnp.float64),
                fac_j,
                coulomb.cool_d,
                coulomb.g_inv,
                coulomb.g_mat,
                h_tot_j,
                tril_i_j,
                tril_j_j,
                xc_cache_scf.eager_phi4,
                xc_cache_scf.eager_hess1,
                xc_cache_scf.eager_hess2,
                xc_cache_scf.eager_weights,
                omega_rs=xc_cache_scf.omega_rs,
                hf_alpha=xc_cache_scf.hf_alpha,
                hf_beta=xc_cache_scf.hf_beta,
            )
            e2_h, exc_h, f_ao_h = jax.device_get((e2_j, exc_j, f_ao_j))
            e2_val = float(e2_h)
            exc_iter = float(exc_h) if need_exc_iter else 0.0
            e_hfx_iter = 0.0
            e_dftu_iter = 0.0
            e_pcm_iter = 0.0
            e_pol_iter = 0.0
            tmr.pause("Exchange-correlation Fock")
            rec.coulomb_s = 0.0
            rec.xc_s = time.perf_counter() - t_xc0

            e1_iter = float(np.dot(p_tot_np, h_tot_packed))
            e_iter = e1_iter + e2_val + enuc + ens + exc_iter
            tmr.pause("Fock integrals")
            rec.fock_s = time.perf_counter() - t_fock0

            t_bld0 = time.perf_counter()
            tmr.start("Fock matrix build")
            f_ao_a = np.array(f_ao_h, dtype=np.float64, copy=True)
            if v_bias_a_np is not None:
                f_ao_a = f_ao_a + v_bias_a_np
            f_ao_b = None
            tmr.pause("Fock matrix build")
            rec.build_s = time.perf_counter() - t_bld0
        else:
            t_j0 = time.perf_counter()
            tmr.start("Coulomb fit + Fock")
            e2_val, f_hj_packed = _solve_j_cpu(p_tot_np, energy_only=False)
            tmr.pause("Coulomb fit + Fock")
            rec.coulomb_s = time.perf_counter() - t_j0

            t_xc0 = time.perf_counter()
            tmr.start("Exchange-correlation Fock")
            if not cfg.open_shell:
                exc_j, vxc_a_j = evaluate_xc_closed(
                    xc_cache_scf, rho_a_np, need_fock=True, need_energy=need_exc_iter, mo_occ=cur_mo_a
                )
                e_hfx_j, k_a_j = _eval_hf_exchange_closed_gpu(cfg, exch_full_fit, exch_lr_fit, rho_a_np, cur_mo_a)
                vxc_a_np = np.asarray(vxc_a_j, dtype=np.float64)
                if k_a_j is not None:
                    vxc_a_np = vxc_a_np - np.asarray(k_a_j, dtype=np.float64)
                vxc_b_np = None
            else:
                assert rho_b_np is not None
                exc_j, vxc_a_j, vxc_b_j = evaluate_xc_open(
                    xc_cache_scf, rho_a_np, rho_b_np, need_fock=True, need_energy=need_exc_iter,
                    mo_occ_a=cur_mo_a, mo_occ_b=cur_mo_b,
                )
                e_hfx_j, k_a_j, k_b_j = _eval_hf_exchange_open_gpu(
                    cfg, exch_full_fit, exch_lr_fit, rho_a_np, rho_b_np, cur_mo_a, cur_mo_b
                )
                vxc_a_np = np.asarray(vxc_a_j, dtype=np.float64)
                vxc_b_np = np.asarray(vxc_b_j, dtype=np.float64)
                if k_a_j is not None and k_b_j is not None:
                    vxc_a_np = vxc_a_np - np.asarray(k_a_j, dtype=np.float64)
                    vxc_b_np = vxc_b_np - np.asarray(k_b_j, dtype=np.float64)
            exc_iter = float(exc_j) if need_exc_iter else 0.0
            e_hfx_iter = float(e_hfx_j)
            e_dftu_iter = 0.0
            if hubbard_u_spec is not None:
                if not cfg.open_shell:
                    e_dftu_iter, vu_a = eval_dftu_closed(hubbard_u_spec, rho_a_np)
                    vxc_a_np = vxc_a_np + vu_a
                else:
                    assert rho_b_np is not None and vxc_b_np is not None
                    e_dftu_iter, vu_a, vu_b = eval_dftu_open(hubbard_u_spec, rho_a_np, rho_b_np)
                    vxc_a_np = vxc_a_np + vu_a
                    vxc_b_np = vxc_b_np + vu_b
            e_pcm_iter = 0.0
            if pcm_cavity is not None:
                from .solvation import eval_pcm_scf

                rho_tot_cur = rho_a_np if (not cfg.open_shell or rho_b_np is None) else (rho_a_np + rho_b_np)
                e_pcm_iter, v_pcm_np, _ = eval_pcm_scf(pcm_cavity, rho_tot_cur, need_fock=True)
                if v_pcm_np is not None:
                    vxc_a_np = vxc_a_np + v_pcm_np
                    if cfg.open_shell and vxc_b_np is not None:
                        vxc_b_np = vxc_b_np + v_pcm_np
            e_pol_iter = 0.0
            if polarizable_mm is not None:
                from .polarizable_mm import eval_polarizable_mm_scf

                rho_tot_cur = rho_a_np if (not cfg.open_shell or rho_b_np is None) else (rho_a_np + rho_b_np)
                e_pol_iter, v_pol_np, _ = eval_polarizable_mm_scf(polarizable_mm, rho_tot_cur, need_fock=True)
                if v_pol_np is not None:
                    vxc_a_np = vxc_a_np + v_pol_np
                    if cfg.open_shell and vxc_b_np is not None:
                        vxc_b_np = vxc_b_np + v_pol_np
            tmr.pause("Exchange-correlation Fock")
            rec.xc_s = time.perf_counter() - t_xc0

            e1_iter = float(np.dot(p_tot_np, h_tot_packed))
            e_iter = e1_iter + e2_val + enuc + ens + exc_iter + e_hfx_iter + e_dftu_iter + e_pcm_iter + e_pol_iter
            tmr.pause("Fock integrals")
            rec.fock_s = time.perf_counter() - t_fock0

            t_bld0 = time.perf_counter()
            tmr.start("Fock matrix build")
            f_hj_dense = np.zeros((m, m), dtype=np.float64)
            f_hj_dense[ju_np, iu_np] = f_hj_packed
            f_hj_dense[iu_np, ju_np] = f_hj_packed
            f_ao_a = f_hj_dense + vxc_a_np
            if v_bias_a_np is not None:
                f_ao_a = f_ao_a + v_bias_a_np
            if cfg.open_shell and vxc_b_np is not None:
                f_ao_b = f_hj_dense + vxc_b_np
                if v_bias_b_np is not None:
                    f_ao_b = f_ao_b + v_bias_b_np
            else:
                f_ao_b = None
            tmr.pause("Fock matrix build")
            rec.build_s = time.perf_counter() - t_bld0

        t_acc0 = time.perf_counter()
        tmr.start("SCF acceleration setup")
        diis_max_a = diis_avg_a = diis_max_b = diis_avg_b = None
        diis_error = 1.0e10

        if conver_method != 1:
            t_sub = time.perf_counter()
            tmr.start("Conv setup - BChange AOtoON")
            p_on_a = y_mat_np.T @ (rho_a_np @ y_mat_np)
            f_on_a_raw = x_mat_np.T @ (f_ao_a @ x_mat_np)
            if cfg.open_shell:
                assert rho_b_np is not None and f_ao_b is not None
                p_on_b = y_mat_np.T @ (rho_b_np @ y_mat_np)
                f_on_b_raw = x_mat_np.T @ (f_ao_b @ x_mat_np)
            else:
                p_on_b = f_on_b_raw = None
            tmr.pause("Conv setup - BChange AOtoON")
            rec.bchange_s = time.perf_counter() - t_sub

            t_sub = time.perf_counter()
            tmr.start("Conv setup - DIIS commut")
            fp_a = f_on_a_raw @ p_on_a
            comm_a = fp_a - fp_a.T
            np.fill_diagonal(comm_a, 0.0)
            diis_max_a = float(np.max(np.abs(comm_a)))
            diis_avg_a = float(math.sqrt(float(np.sum(comm_a * comm_a)) / float(m)))
            diis_error = diis_max_a

            if cfg.open_shell:
                assert f_on_b_raw is not None and p_on_b is not None
                fp_b = f_on_b_raw @ p_on_b
                comm_b = fp_b - fp_b.T
                np.fill_diagonal(comm_b, 0.0)
                diis_max_b = float(np.max(np.abs(comm_b)))
                diis_avg_b = float(math.sqrt(float(np.sum(comm_b * comm_b)) / float(m)))
                if diis_max_b > diis_error:
                    diis_error = diis_max_b
            else:
                comm_b = None

            diis_head = (diis_head + 1) % ndiis
            fock_ring_a[diis_head] = f_on_a_raw
            err_ring_a[diis_head] = comm_a
            if cfg.open_shell:
                assert fock_ring_b is not None and err_ring_b is not None and f_on_b_raw is not None and comm_b is not None
                fock_ring_b[diis_head] = f_on_b_raw
                err_ring_b[diis_head] = comm_b

            slot_order.append(diis_head)
            if len(slot_order) > ndiis:
                slot_order.pop(0)
                emat_win = emat_win[1:, 1:].copy()
            tmr.pause("Conv setup - DIIS commut")
            rec.commut_s = time.perf_counter() - t_sub

            t_sub = time.perf_counter()
            tmr.start("Conv setup - DIIS update_emat")
            ndiist = len(slot_order)
            row_vals = -(err_ring_a[slot_order].reshape(ndiist, m_on * m_on) @ comm_a.ravel())
            if cfg.open_shell:
                assert err_ring_b is not None and comm_b is not None
                row_vals = row_vals - (err_ring_b[slot_order].reshape(ndiist, m_on * m_on) @ comm_b.ravel())
            new_emat = np.zeros((ndiist, ndiist), dtype=np.float64)
            if ndiist > 1:
                new_emat[: ndiist - 1, : ndiist - 1] = emat_win
            new_emat[ndiist - 1, :] = row_vals
            new_emat[:, ndiist - 1] = row_vals
            emat_win = new_emat

            if conver_method > 3 and niter > 1:
                energy_hist.append(e_iter)
                if len(energy_hist) > ndiis:
                    energy_hist.pop(0)
            tmr.pause("Conv setup - DIIS update_emat")
            rec.emat_s = time.perf_counter() - t_sub

        tmr.pause("SCF acceleration setup")
        rec.accel_setup_s = time.perf_counter() - t_acc0

        diis_on = False
        bdiis_on = False
        if rho_ls_mode <= 1:
            warm_n2 = has_warm_guess and (niter == 2) and (diis_error < 0.05) and (len(slot_order) >= 2)
            if conver_method == 2:
                diis_on = (niter > 2) or warm_n2
            elif conver_method == 3:
                diis_on = ((niter > 2) and (rho_diff < cfg.good_cut)) or warm_n2
            elif conver_method == 4:
                diis_on = (niter > 2) or warm_n2
                bdiis_on = diis_on
            elif conver_method == 5:
                diis_on = ((niter > 2) and (rho_diff < cfg.good_cut)) or warm_n2
                bdiis_on = diis_on
            elif conver_method == 6 and (niter >= 3 or warm_n2):
                if diis_error < cfg.diis_start:
                    diis_started = True
                if diis_error < cfg.bdiis_start:
                    bdiis_started = True
                diis_on = diis_started
                bdiis_on = bdiis_started

        cur_energy_rise = (e_iter - evieja) if niter > 1 else 0.0
        if scf_prev_was_diis and (rho_diff < 0.1) and (cur_energy_rise > 10.0):
            diis_on = False
            bdiis_on = False
        scf_prev_was_diis = diis_on

        t_ext0 = time.perf_counter()
        tmr.start("SCF acceleration")
        if diis_on:
            has_damped = False
            ndiist = len(slot_order)
            if bdiis_on and len(energy_hist) >= ndiist:
                emin_idx = int(np.argmin(energy_hist[-ndiist:]))
                for idx_e in range(ndiist):
                    if idx_e != emin_idx:
                        emat_win[idx_e, idx_e] *= cfg.diis_bias

            weights_c = _solve_pulay_diis_weights(emat_win)
            f_on_a = (weights_c @ fock_ring_a[slot_order].reshape(ndiist, m_on * m_on)).reshape(m_on, m_on)
            f_on_b = (
                (weights_c @ fock_ring_b[slot_order].reshape(ndiist, m_on * m_on)).reshape(m_on, m_on)
                if (cfg.open_shell and fock_ring_b is not None)
                else None
            )
        else:
            is_first_damp = (niter == 1) or (not has_damped)
            fock_damped_a = f_ao_a.copy() if is_first_damp else ((f_ao_a + cfg.damping_factor * fock_damped_a) / (1.0 + cfg.damping_factor))
            f_on_a = x_mat_np.T @ (fock_damped_a @ x_mat_np)
            if cfg.open_shell:
                assert f_ao_b is not None and fock_damped_b is not None
                fock_damped_b = f_ao_b.copy() if is_first_damp else ((f_ao_b + cfg.damping_factor * fock_damped_b) / (1.0 + cfg.damping_factor))
                f_on_b = x_mat_np.T @ (fock_damped_b @ x_mat_np)
            else:
                f_on_b = None
            has_damped = True

        ls_applied = cfg.level_shift and (niter == 1 or hl_gap < cfg.lvl_shift_cut)
        if ls_applied:
            occ_f_ls = 1.0 if cfg.open_shell else 2.0
            p_occ_on_a = (y_mat_np.T @ (rho_a_np @ y_mat_np)) / occ_f_ls
            eye_on = np.eye(f_on_a.shape[0], dtype=np.float64)
            f_on_a = f_on_a + cfg.lvl_shift_en * (eye_on - p_occ_on_a)
            if cfg.open_shell and f_on_b is not None and rho_b_np is not None:
                p_occ_on_b = y_mat_np.T @ (rho_b_np @ y_mat_np)
                f_on_b = f_on_b + cfg.lvl_shift_en * (eye_on - p_occ_on_b)

        tmr.pause("SCF acceleration")
        rec.accel_extrap_s = time.perf_counter() - t_ext0

        t_diag0 = time.perf_counter()
        tmr.start("SCF - Fock Diagonalization (sum)")
        eorbs_a, c_on_a = _diag_fock_on_cpu(f_on_a)
        if ls_applied:
            eorbs_a = eorbs_a.copy()
            eorbs_a[nco:] -= cfg.lvl_shift_en
        if cfg.open_shell:
            assert f_on_b is not None
            eorbs_b, c_on_b = _diag_fock_on_cpu(f_on_b)
            if ls_applied:
                eorbs_b = eorbs_b.copy()
                eorbs_b[nco_b:] -= cfg.lvl_shift_en
        else:
            c_on_b = None
        tmr.pause("SCF - Fock Diagonalization (sum)")
        rec.diag_s = time.perf_counter() - t_diag0

        t_moc0 = time.perf_counter()
        tmr.start("SCF - MOC base change (sum)")
        mo_a = x_mat_np @ c_on_a
        mo_a *= np.where(mo_a[0, :] < 0.0, -1.0, 1.0)[None, :]
        if cfg.open_shell:
            assert c_on_b is not None
            mo_b = x_mat_np @ c_on_b
            mo_b *= np.where(mo_b[0, :] < 0.0, -1.0, 1.0)[None, :]
        tmr.pause("SCF - MOC base change (sum)")
        rec.moc_s = time.perf_counter() - t_moc0

        t_dens0 = time.perf_counter()
        tmr.start("Density build")
        occ_f = 1.0 if cfg.open_shell else 2.0
        ca_slice = mo_a[:, :nco]
        rho_a_new = (occ_f * (ca_slice @ ca_slice.T)) if nco > 0 else np.zeros((m, m), dtype=np.float64)
        next_mo_a = (math.sqrt(occ_f) * ca_slice) if nco > 0 else None
        if cfg.open_shell:
            assert mo_b is not None
            cb_slice = mo_b[:, :nco_b]
            rho_b_new = (cb_slice @ cb_slice.T) if nco_b > 0 else np.zeros((m, m), dtype=np.float64)
            next_mo_b = cb_slice if nco_b > 0 else None
        else:
            rho_b_new = None
            next_mo_b = None
        tmr.pause("Density build")
        rec.dens_s = time.perf_counter() - t_dens0

        if cfg.level_shift:
            if not cfg.open_shell and 0 < nco < m:
                hl_gap = abs(float(eorbs_a[nco] - eorbs_a[nco - 1]))
            elif cfg.open_shell and eorbs_b is not None and 0 < nco < m and 0 < nco_b < m:
                hl_gap = abs(min(float(eorbs_a[nco]), float(eorbs_b[nco_b])) - max(float(eorbs_a[nco - 1]), float(eorbs_b[nco_b - 1])))

        t_chk0 = time.perf_counter()
        tmr.start("Rho update & check")
        rho_tot_new = rho_a_new if not cfg.open_shell else (rho_a_new + rho_b_new)
        p_tot_new = _pack_dens_cpu(rho_tot_new)
        delta_p = p_tot_new - p_tot_np
        rho_diff = math.sqrt(2.0 * float(np.dot(delta_p, delta_p))) / float(m)

        tmr.start("Rho linear search")
        if rho_ls_mode > 1 and niter > 10:
            def _full_energy_at_lambda(
                lam: float,
                *,
                _p_tot_np=p_tot_np,
                _p_tot_new=p_tot_new,
                _rho_a_np=rho_a_np,
                _rho_a_new=rho_a_new,
                _rho_b_np=rho_b_np,
                _rho_b_new=rho_b_new,
            ) -> float:
                pt_l = (1.0 - lam) * _p_tot_np + lam * _p_tot_new
                e1_l = float(np.dot(pt_l, h_tot_packed))
                e2_l, _ = _solve_j_cpu(pt_l, energy_only=True)
                if not cfg.open_shell:
                    ra_l = (1.0 - lam) * _rho_a_np + lam * _rho_a_new
                    exc_l, _ = evaluate_xc_closed(xc_cache_scf, ra_l, need_fock=False, need_energy=True)
                    ehfx_l, _ = _eval_hf_exchange_closed_gpu(cfg, exch_full_fit, exch_lr_fit, ra_l, None)
                    edftu_l = eval_dftu_closed(hubbard_u_spec, ra_l)[0] if hubbard_u_spec is not None else 0.0
                else:
                    assert _rho_b_np is not None and _rho_b_new is not None
                    ra_l = (1.0 - lam) * _rho_a_np + lam * _rho_a_new
                    rb_l = (1.0 - lam) * _rho_b_np + lam * _rho_b_new
                    exc_l, _, _ = evaluate_xc_open(xc_cache_scf, ra_l, rb_l, need_fock=False, need_energy=True)
                    ehfx_l, _, _ = _eval_hf_exchange_open_gpu(cfg, exch_full_fit, exch_lr_fit, ra_l, rb_l, None, None)
                    edftu_l = eval_dftu_open(hubbard_u_spec, ra_l, rb_l)[0] if hubbard_u_spec is not None else 0.0
                epcm_l = 0.0
                if pcm_cavity is not None:
                    from .solvation import eval_pcm_scf

                    rt_l = ra_l if not cfg.open_shell else (ra_l + rb_l)
                    epcm_l, _, _ = eval_pcm_scf(pcm_cavity, rt_l, need_fock=False)
                epol_l = 0.0
                if polarizable_mm is not None:
                    from .polarizable_mm import eval_polarizable_mm_scf

                    rt_l = ra_l if not cfg.open_shell else (ra_l + rb_l)
                    epol_l, _, _ = eval_polarizable_mm_scf(polarizable_mm, rt_l, need_fock=False)
                return e1_l + e2_l + enuc + ens + float(exc_l) + float(ehfx_l) + float(edftu_l) + float(epcm_l) + float(epol_l)

            if ls_first_call:
                ls_pstepsize = 1.0
                ls_elast = _full_energy_at_lambda(0.0)
                ls_first_call = False

            e_lam1 = _full_energy_at_lambda(1.0)
            if ls_elast < e_lam1:
                n_cycles = 0
                best_lam = 1.0
                while True:
                    n_cycles += 1
                    e_grid = np.array([_full_energy_at_lambda(ls_pstepsize * k / 10.0) for k in range(11)], dtype=np.float64)
                    b_idx = _parabolic_line_search_11(e_grid)
                    best_lam = b_idx * ls_pstepsize / 10.0
                    if 0.2 * ls_pstepsize < best_lam < 0.8 * ls_pstepsize:
                        break
                    if best_lam <= 0.2 * ls_pstepsize:
                        ls_pstepsize *= 0.2
                    else:
                        ls_pstepsize = min(1.0, ls_pstepsize * 1.5)
                    if n_cycles > 5:
                        break
                ls_elast = _full_energy_at_lambda(best_lam)
            else:
                best_lam = 1.0
                ls_elast = e_lam1

            e_iter = ls_elast
            rho_a_new = (1.0 - best_lam) * rho_a_np + best_lam * rho_a_new
            if cfg.open_shell and rho_b_np is not None and rho_b_new is not None:
                rho_b_new = (1.0 - best_lam) * rho_b_np + best_lam * rho_b_new
            if best_lam == 0.0:
                next_mo_a = cur_mo_a
                next_mo_b = cur_mo_b
            elif best_lam != 1.0:
                next_mo_a = None
                next_mo_b = None
            rho_tot_new = rho_a_new if not cfg.open_shell else (rho_a_new + rho_b_new)
            p_tot_new = _pack_dens_cpu(rho_tot_new)
            delta_p = p_tot_new - p_tot_np
            rho_diff = math.sqrt(2.0 * float(np.dot(delta_p, delta_p))) / float(m)
        tmr.pause("Rho linear search")

        e_diff = abs(e_iter - evieja)

        if e_diff < cfg.etold:
            if conver_method == 1 or rho_ls_mode > 1:
                converged = rho_diff < cfg.told
            else:
                tight_ok = (rho_diff < cfg.told) and (diis_error < 1.0e-4)
                noise_robust_ok = (diis_error < 1.0e-4) and (rho_diff < 5.0 * cfg.told) and (e_diff < 5.0e-6)
                converged = tight_ok or noise_robust_ok

        p_tot_np = p_tot_new
        rho_a_np = rho_a_new
        if cfg.open_shell:
            rho_b_np = rho_b_new
        cur_mo_a = next_mo_a
        cur_mo_b = next_mo_b
        evieja = e_iter
        tmr.pause("Rho update & check")
        rec.rho_check_s = time.perf_counter() - t_chk0

        rec.total_s = time.perf_counter() - t_iter0
        rec.rest_s = max(0.0, rec.total_s - rec.fock_s - rec.build_s - rec.accel_setup_s - rec.diag_s)
        tmr.iter_records.append(rec)

        step_entry = SCFStepLog(
            step=niter,
            energy_iter=e_iter,
            rho_diff=rho_diff,
            e_diff=e_diff,
            diis_max_a=diis_max_a,
            diis_avg_a=diis_avg_a,
            diis_max_b=diis_max_b,
            diis_avg_b=diis_avg_b,
            iter_timing=rec,
        )
        history.append(step_entry)
        if step_callback is not None:
            step_callback(step_entry)

        if (not converged) and (rho_ls_mode == 1) and (niter == nmax_cur):
            if ls_switch_callback is not None:
                ls_switch_callback(nmax_cur)
            rho_ls_mode = 3
            nmax_cur = 2 * nmax_cur

        tmr.pause("Iteration")

    return (
        converged, niter, evieja,
        eorbs_a, eorbs_b, mo_a, mo_b,
        rho_a_np, rho_b_np, p_tot_np,
        cur_mo_a, cur_mo_b, history,
    )


def build_scf_shared_init(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    v_ecp_packed: np.ndarray | None = None,
    prefer_gpu_3c: bool = False,
    allow_coarse_grid: bool = False,
    timer: HierarchicalTimer | None = None,
) -> SCFSharedInit:
    """Compute reusable 1e/2c/3c integrals, `(X, Y)` orthogonalizer, and `XCCache` concurrently."""
    tmr = timer if timer is not None else HierarchicalTimer(level=cfg.timers)
    m = ao_basis.num_functions
    use_cpu_linalg = (m <= CPU_LINALG_M_CUTOFF) and (cfg.rho_ls <= 1)
    use_cpu_eigh = m < GPU_EIGH_M_CROSSOVER
    use_f32_scf = cfg.told >= 1.0e-7

    use_fused_gpu = False
    if m * aux_basis.num_functions > 4_000:
        from .cuda_ffi import cuda_ffi_available

        if prefer_gpu_3c or (cuda_ffi_available() and use_f32_scf and not cfg.exact_xc_grid_grad):
            from .gpu_integrals import can_use_gpu_integrals

            use_fused_gpu = can_use_gpu_integrals(ao_basis, aux_basis)

    use_flat_gpu_xc = prefer_gpu_3c and can_use_flat_gpu_xc_cache(
        geom.iz,
        ao_basis,
        cfg.igrid2,
        use_f32_scf,
        exact_xc_grid_grad=cfg.exact_xc_grid_grad,
    )
    use_multigrid = (
        allow_coarse_grid
        and (not use_flat_gpu_xc)
        and (cfg.igrid2 >= 2)
        and (cfg.conver_method != 1)
        and (cfg.rho_ls <= 1)
        and (not cfg.exact_xc_grid_grad)
        and (not cfg.has_cdft)
        and (cfg.tbdft_calc == 0)
        and (len(geom.iz) * m > 300_000)
    )
    igrid_scf_init = 0 if use_multigrid else cfg.igrid2

    if use_fused_gpu and use_flat_gpu_xc:
        from .gpu_integrals import (
            finish_1e_and_coulomb_fused_gpu,
            launch_1e_and_coulomb_fused_gpu,
        )

        # Pure-GPU overlapped setup: enqueue 1e+2c+3c AND flat grid+Becke+eager XC back-to-back on GPU,
        # then compute CPU G^-1 (LAPACK) and CPU S^-1/2 (eigh) concurrently while GPU builds eager XC!
        tmr.start("1-e Fock")
        gpu_topo, gpu_1e_outs = launch_1e_and_coulomb_fused_gpu(
            ao_basis,
            aux_basis,
            geom.iz,
            geom.rqm,
            rmm=geom.rmm if cfg.nsol > 0 else None,
            pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
            rmax=cfg.rmax,
            normalize=cfg.norm,
        )
        tmr.start("Exchange-correlation grid setup")
        scf_groups = None
        xc_cache_scf = build_flat_gpu_xc_cache(
            geom.iz,
            geom.rqm,
            ao_basis,
            igrid=cfg.igrid2,
            max_function_exponent=cfg.max_function_exponent,
            iexch=cfg.iexch,
            normalize=cfg.norm,
            use_float32=use_f32_scf,
            omega_rs=cfg.omega_rs,
            hf_alpha=cfg.hf_alpha,
            hf_beta=cfg.hf_beta,
        )
        enuc, ens, s_mat, h_gas_packed, h_tot_packed, coulomb = finish_1e_and_coulomb_fused_gpu(
            gpu_topo, gpu_1e_outs
        )
        tmr.pause("1-e Fock")
        if v_ecp_packed is not None:
            h_gas_packed = h_gas_packed + v_ecp_packed
            h_tot_packed = h_tot_packed + v_ecp_packed

        tmr.start("Overlap diagonalization")
        t_c2s_np = build_cart_to_sph_matrix(ao_basis, normalize=cfg.norm) if cfg.spherical else None
        if use_cpu_eigh or t_c2s_np is not None:
            x_mat_np, y_mat_np = _build_orthogonalizer_cpu(
                s_mat, use_lowdin=cfg.lowdin, t_c2s=t_c2s_np, s_eval_cut=cfg.s_eval_cut
            )
            x_mat_j = None if use_cpu_linalg else jnp.asarray(x_mat_np, dtype=jnp.float64)
            y_mat_j = None if use_cpu_linalg else jnp.asarray(y_mat_np, dtype=jnp.float64)
            tmr.pause("Overlap diagonalization")
        else:
            x_mat_j, y_mat_j = _build_orthogonalizer_gpu(
                jnp.asarray(s_mat, dtype=jnp.float64), use_lowdin=cfg.lowdin
            )
            x_mat_np = np.asarray(x_mat_j)
            y_mat_np = np.asarray(y_mat_j)
            tmr.pause("Overlap diagonalization", sync_after=(x_mat_j, y_mat_j))

        exch_full_fit: ExchangeLRFitData | None = None
        exch_lr_fit: ExchangeLRFitData | None = None
        if cfg.hf_alpha > 0.0:
            exch_full_fit = build_lr_exchange_fit_data(
                ao_basis,
                aux_basis,
                geom.rqm,
                omega=0.0,
                coulomb_reuse=coulomb,
                rmax=cfg.rmax,
                rmaxs=cfg.rmaxs,
                normalize=cfg.norm,
                iz=geom.iz,
                s_mat=s_mat,
            )
        if cfg.hf_beta > 0.0 and cfg.omega_rs > 0.0:
            exch_lr_fit = build_lr_exchange_fit_data(
                ao_basis,
                aux_basis,
                geom.rqm,
                omega=cfg.omega_rs,
                coulomb_reuse=coulomb,
                rmax=cfg.rmax,
                rmaxs=cfg.rmaxs,
                normalize=cfg.norm,
                iz=geom.iz,
                s_mat=s_mat,
            )
        tmr.pause("Exchange-correlation grid setup", sync_after=xc_cache_scf.sync_tensors())
    else:
        with ThreadPoolExecutor(max_workers=1) as pool:
            grid_future = None if use_flat_gpu_xc else pool.submit(
                build_dft_grid,
                geom.iz,
                geom.rqm,
                ao_basis,
                igrid_scf_init,
                cfg.little_cube_size,
                cfg.sphere_radius,
                cfg.max_function_exponent,
                cfg.min_points_per_cube,
                cfg.assign_all_functions,
                cfg.remove_zero_weights,
                use_f32_scf,
            )

            if use_fused_gpu:
                from .gpu_integrals import (
                    finish_1e_and_coulomb_fused_gpu,
                    launch_1e_and_coulomb_fused_gpu,
                )

                tmr.start("1-e Fock")
                gpu_topo, gpu_1e_outs = launch_1e_and_coulomb_fused_gpu(
                    ao_basis,
                    aux_basis,
                    geom.iz,
                    geom.rqm,
                    rmm=geom.rmm if cfg.nsol > 0 else None,
                    pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
                    rmax=cfg.rmax,
                    normalize=cfg.norm,
                )
                enuc, ens, s_mat, h_gas_packed, h_tot_packed, coulomb = finish_1e_and_coulomb_fused_gpu(
                    gpu_topo, gpu_1e_outs
                )
                tmr.pause("1-e Fock")
                if v_ecp_packed is not None:
                    h_gas_packed = h_gas_packed + v_ecp_packed
                    h_tot_packed = h_tot_packed + v_ecp_packed

                tmr.start("Overlap diagonalization")
                t_c2s_np = build_cart_to_sph_matrix(ao_basis, normalize=cfg.norm) if cfg.spherical else None
                if use_cpu_eigh or t_c2s_np is not None:
                    x_mat_np, y_mat_np = _build_orthogonalizer_cpu(
                        s_mat, use_lowdin=cfg.lowdin, t_c2s=t_c2s_np, s_eval_cut=cfg.s_eval_cut
                    )
                    x_mat_j = None if use_cpu_linalg else jnp.asarray(x_mat_np, dtype=jnp.float64)
                    y_mat_j = None if use_cpu_linalg else jnp.asarray(y_mat_np, dtype=jnp.float64)
                    tmr.pause("Overlap diagonalization")
                else:
                    x_mat_j, y_mat_j = _build_orthogonalizer_gpu(
                        jnp.asarray(s_mat, dtype=jnp.float64), use_lowdin=cfg.lowdin
                    )
                    x_mat_np = np.asarray(x_mat_j)
                    y_mat_np = np.asarray(y_mat_j)
                    tmr.pause("Overlap diagonalization", sync_after=(x_mat_j, y_mat_j))
            else:
                enuc, ens = compute_nuclear_repulsion(
                    geom.iz,
                    geom.rqm,
                    geom.rmm if cfg.nsol > 0 else None,
                    geom.pc_mm if cfg.nsol > 0 else None,
                )
                s_mat, h_gas_packed, h_tot_packed = compute_one_electron_integrals(
                    ao_basis,
                    geom.iz,
                    geom.rqm,
                    rmm=geom.rmm if cfg.nsol > 0 else None,
                    pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
                    rmax=cfg.rmax,
                    normalize=cfg.norm,
                    timer=tmr,
                )
                if v_ecp_packed is not None:
                    h_gas_packed = h_gas_packed + v_ecp_packed
                    h_tot_packed = h_tot_packed + v_ecp_packed

                tmr.start("Overlap diagonalization")
                t_c2s_np = build_cart_to_sph_matrix(ao_basis, normalize=cfg.norm) if cfg.spherical else None
                if use_cpu_eigh or t_c2s_np is not None:
                    x_mat_np, y_mat_np = _build_orthogonalizer_cpu(
                        s_mat, use_lowdin=cfg.lowdin, t_c2s=t_c2s_np, s_eval_cut=cfg.s_eval_cut
                    )
                    x_mat_j = None if use_cpu_linalg else jnp.asarray(x_mat_np, dtype=jnp.float64)
                    y_mat_j = None if use_cpu_linalg else jnp.asarray(y_mat_np, dtype=jnp.float64)
                    tmr.pause("Overlap diagonalization")
                else:
                    x_mat_j, y_mat_j = _build_orthogonalizer_gpu(
                        jnp.asarray(s_mat, dtype=jnp.float64), use_lowdin=cfg.lowdin
                    )
                    x_mat_np = np.asarray(x_mat_j)
                    y_mat_np = np.asarray(y_mat_j)
                    tmr.pause("Overlap diagonalization", sync_after=(x_mat_j, y_mat_j))

                rmaxs_eff = cfg.rmaxs if use_f32_scf else max(cfg.rmaxs, cfg.rmax)
                coulomb = build_coulomb_fit_data(
                    ao_basis,
                    aux_basis,
                    geom.rqm,
                    rmax=cfg.rmax,
                    rmaxs=rmaxs_eff,
                    normalize=cfg.norm,
                    prefer_gpu_3c=prefer_gpu_3c,
                    timer=tmr,
                )

            exch_full_fit = None
            exch_lr_fit = None
            if cfg.hf_alpha > 0.0:
                exch_full_fit = build_lr_exchange_fit_data(
                    ao_basis,
                    aux_basis,
                    geom.rqm,
                    omega=0.0,
                    coulomb_reuse=coulomb,
                    rmax=cfg.rmax,
                    rmaxs=cfg.rmaxs,
                    normalize=cfg.norm,
                    iz=geom.iz,
                    s_mat=s_mat,
                )
            if cfg.hf_beta > 0.0 and cfg.omega_rs > 0.0:
                exch_lr_fit = build_lr_exchange_fit_data(
                    ao_basis,
                    aux_basis,
                    geom.rqm,
                    omega=cfg.omega_rs,
                    coulomb_reuse=coulomb,
                    rmax=cfg.rmax,
                    rmaxs=cfg.rmaxs,
                    normalize=cfg.norm,
                    iz=geom.iz,
                    s_mat=s_mat,
                )

            tmr.start("Exchange-correlation grid setup")
            if use_flat_gpu_xc:
                scf_groups = None
                xc_cache_scf = build_flat_gpu_xc_cache(
                    geom.iz,
                    geom.rqm,
                    ao_basis,
                    igrid=cfg.igrid2,
                    max_function_exponent=cfg.max_function_exponent,
                    iexch=cfg.iexch,
                    normalize=cfg.norm,
                    use_float32=use_f32_scf,
                    omega_rs=cfg.omega_rs,
                    hf_alpha=cfg.hf_alpha,
                    hf_beta=cfg.hf_beta,
                )
            else:
                assert grid_future is not None
                scf_groups = grid_future.result()
                xc_cache_scf = build_xc_cache(
                    scf_groups,
                    ao_basis,
                    geom.rqm,
                    iexch=cfg.iexch,
                    normalize=cfg.norm,
                    use_float32=use_f32_scf,
                    omega_rs=cfg.omega_rs,
                    hf_alpha=cfg.hf_alpha,
                    hf_beta=cfg.hf_beta,
                    force_ibp=use_multigrid,
                )
            tmr.pause("Exchange-correlation grid setup", sync_after=xc_cache_scf.sync_tensors())

    hubbard_u_spec = build_hubbard_u_spec(
        ao_basis, geom.iz, s_mat, cfg.hubbard_u_ev, hubbard_l=cfg.hubbard_l
    )
    pcm_cavity = None
    if cfg.pcm_enable:
        from .solvation import build_pcm_cavity

        pcm_cavity = build_pcm_cavity(
            ao_basis,
            geom.iz,
            geom.rqm,
            eps=cfg.pcm_eps,
            eps_opt=cfg.pcm_eps_opt,
            lebedev_n=cfg.pcm_lebedev_n,
            radii_scale=cfg.pcm_radii_scale,
            cosmo_x=cfg.pcm_cosmo_x,
            rmax=cfg.rmax,
            normalize=cfg.norm,
        )

    return SCFSharedInit(
        enuc=enuc,
        ens=ens,
        s_mat=s_mat,
        h_gas_packed=h_gas_packed,
        h_tot_packed=h_tot_packed,
        x_mat_np=x_mat_np,
        y_mat_np=y_mat_np,
        x_mat_j=x_mat_j,
        y_mat_j=y_mat_j,
        coulomb=coulomb,
        dft_groups_scf=scf_groups,
        xc_cache_scf=xc_cache_scf,
        exch_lr_fit=exch_lr_fit,
        exch_full_fit=exch_full_fit,
        hubbard_u_spec=hubbard_u_spec,
        pcm_cavity=pcm_cavity,
        xc_is_coarse=use_multigrid,
    )


def _purify_density_in_metric(
    rho_in: np.ndarray,
    x_mat_np: np.ndarray,
    y_mat_np: np.ndarray,
    nco: int,
    occ_factor: float,
    *,
    is_ps: bool = False,
) -> np.ndarray:
    """Project an extrapolated BOMD density (or covariant `Q = P S`) into the new overlap metric
    and apply guarded McWeeny orthogonal purification (`P_on <- 3 P_on^2 - 2 P_on^3`).

    Preserves `Tr(P S) = occ_factor * nco` to machine precision when `is_ps=True` and leaves
    non-idempotent guesses (e.g. broken-symmetry spin-flipped initial densities) untouched.
    """
    arr = np.asarray(rho_in, dtype=np.float64)
    if nco <= 0:
        return np.zeros_like(arr)
    inv_occ = 1.0 / float(occ_factor)
    if is_ps:
        # Q = P S => Y^T Q X = Y^T P (S X) = Y^T P Y = occ * P_on (exact trace preservation!)
        yx = y_mat_np.T @ arr @ x_mat_np
        p_on = (0.5 * inv_occ) * (yx + yx.T)
    else:
        rho_sym = 0.5 * (arr + arr.T)
        p_on = inv_occ * (y_mat_np.T @ rho_sym @ y_mat_np)
        p_on = 0.5 * (p_on + p_on.T)

    # Safety guard: only purify guesses already inside McWeeny's quadratic convergence basin
    # (prevents perturbing non-idempotent BS-DFT / fractional-occupation guesses).
    p2 = p_on @ p_on
    idemp_err = float(np.max(np.abs(p2 - p_on)))
    tr_err = abs(float(np.trace(p_on)) - float(nco))
    if not (np.isfinite(idemp_err) and np.isfinite(tr_err) and idemp_err < 0.25 and tr_err < 0.25):
        if is_ps:
            rho_proj = float(occ_factor) * (x_mat_np @ p_on @ x_mat_np.T)
            return 0.5 * (rho_proj + rho_proj.T)
        return 0.5 * (arr + arr.T)

    # 4 McWeeny steps drive idempotency defect ~1e-2 -> ~1e-16 quadratically
    for _ in range(4):
        if idemp_err < 1.0e-12:
            break
        p_on = 3.0 * p2 - 2.0 * (p2 @ p_on)
        p_on = 0.5 * (p_on + p_on.T)
        p2 = p_on @ p_on
        idemp_err = float(np.max(np.abs(p2 - p_on)))

    rho_pur = float(occ_factor) * (x_mat_np @ p_on @ x_mat_np.T)
    return 0.5 * (rho_pur + rho_pur.T)


def run_scf(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    workdir: str | Path = ".",
    v_ecp_packed: np.ndarray | None = None,
    v_bias_a_override: np.ndarray | None = None,
    v_bias_b_override: np.ndarray | None = None,
    init_rho_override: tuple[np.ndarray, np.ndarray | None] | None = None,
    init_ps_override: tuple[np.ndarray, np.ndarray | None] | None = None,
    shared_init: SCFSharedInit | None = None,
    timer: HierarchicalTimer | None = None,
    step_callback: Callable[[SCFStepLog], None] | None = None,
    ls_switch_callback: Callable[[int], None] | None = None,
    movie_writer: MovieWriter | None = None,
    polarizable_mm: Any = None,
    prefer_gpu_3c: bool = False,
) -> SCFResult:
    """Execute full Kohn-Sham SCF calculation with hybrid CPU + GPU acceleration & timing."""
    workdir_p = Path(workdir)
    tmr = timer if timer is not None else HierarchicalTimer(level=cfg.timers)
    sync_sections = (tmr.level >= 1) or (cfg.verbose >= 2)
    sync_sub = tmr.level >= 2

    m = ao_basis.num_functions
    use_cpu_linalg = (m <= CPU_LINALG_M_CUTOFF) and (cfg.rho_ls <= 1)
    use_cpu_eigh = m < GPU_EIGH_M_CROSSOVER
    nco, nco_b = get_electron_counts(geom.iz, cfg.charge, cfg.nunp, cfg.open_shell)
    has_warm_guess = (init_ps_override is not None) or (init_rho_override is not None)

    tmr.start("SCF")
    tmr.start("Initialize SCF")

    if shared_init is None:
        shared = build_scf_shared_init(
            cfg,
            geom,
            ao_basis,
            aux_basis,
            v_ecp_packed=v_ecp_packed,
            prefer_gpu_3c=prefer_gpu_3c,
            allow_coarse_grid=(not has_warm_guess),
            timer=tmr,
        )
    else:
        shared = shared_init

    enuc = shared.enuc
    ens = shared.ens
    s_mat = shared.s_mat
    h_gas_packed = shared.h_gas_packed
    h_tot_packed = shared.h_tot_packed
    x_mat_np = shared.x_mat_np
    y_mat_np = shared.y_mat_np
    x_mat_j = shared.x_mat_j if not use_cpu_linalg else None
    y_mat_j = shared.y_mat_j if not use_cpu_linalg else None
    if (not use_cpu_linalg) and (x_mat_j is None or y_mat_j is None):
        x_mat_j = jnp.asarray(x_mat_np, dtype=jnp.float64)
        y_mat_j = jnp.asarray(y_mat_np, dtype=jnp.float64)
    coulomb = shared.coulomb
    scf_groups = shared.dft_groups_scf
    xc_cache_scf = shared.xc_cache_scf
    fine_xc_latched = not shared.xc_is_coarse
    if shared_init is None:
        shared.xc_cache_scf = None  # type: ignore[assignment]
        shared.dft_groups_scf = None
    exch_full_fit = shared.exch_full_fit
    exch_lr_fit = shared.exch_lr_fit
    has_hf_exch = (exch_full_fit is not None) or (exch_lr_fit is not None)
    hubbard_u_spec = shared.hubbard_u_spec
    if hubbard_u_spec is None and cfg.hubbard_u_ev:
        hubbard_u_spec = build_hubbard_u_spec(
            ao_basis, geom.iz, s_mat, cfg.hubbard_u_ev, hubbard_l=cfg.hubbard_l
        )
    has_dftu = hubbard_u_spec is not None
    pcm_cavity = shared.pcm_cavity
    if pcm_cavity is None and cfg.pcm_enable:
        from .solvation import build_pcm_cavity

        pcm_cavity = build_pcm_cavity(
            ao_basis,
            geom.iz,
            geom.rqm,
            eps=cfg.pcm_eps,
            eps_opt=cfg.pcm_eps_opt,
            lebedev_n=cfg.pcm_lebedev_n,
            radii_scale=cfg.pcm_radii_scale,
            cosmo_x=cfg.pcm_cosmo_x,
            rmax=cfg.rmax,
            normalize=cfg.norm,
        )
    has_pcm = pcm_cavity is not None
    if polarizable_mm is None:
        polarizable_mm = shared.polarizable_mm
    has_pol_mm = polarizable_mm is not None

    # 6. Initial Density (`initial guess` / `restart.in` / ASPC + McWeeny metric purification)
    tmr.start("initial guess")
    if init_ps_override is not None:
        qa_in, qb_in = init_ps_override
        occ_f = 1.0 if cfg.open_shell else 2.0
        rho_a_init_np = _purify_density_in_metric(qa_in, x_mat_np, y_mat_np, nco, occ_f, is_ps=True)
        rho_b_init_np = (
            _purify_density_in_metric(qb_in, x_mat_np, y_mat_np, nco_b, 1.0, is_ps=True)
            if (cfg.open_shell and qb_in is not None)
            else None
        )
        ca_init_np = cb_init_np = None
    elif init_rho_override is not None:
        ra_in, rb_in = init_rho_override
        occ_f = 1.0 if cfg.open_shell else 2.0
        rho_a_init_np = _purify_density_in_metric(ra_in, x_mat_np, y_mat_np, nco, occ_f, is_ps=False)
        rho_b_init_np = (
            _purify_density_in_metric(rb_in, x_mat_np, y_mat_np, nco_b, 1.0, is_ps=False)
            if (cfg.open_shell and rb_in is not None)
            else None
        )
        ca_init_np = cb_init_np = None
    else:
        has_ecp = (v_ecp_packed is not None) or (
            geom.iz_orig is not None and not np.array_equal(geom.iz, geom.iz_orig)
        )
        rho_a_init_np, rho_b_init_np, ca_init_np, cb_init_np = _build_initial_density(
            cfg, geom, ao_basis, h_tot_packed, s_mat, x_mat_np, x_mat_j, nco, nco_b, workdir_p,
            has_ecp=has_ecp,
        )

    v_bias_a_np: np.ndarray | None = v_bias_a_override
    v_bias_b_np: np.ndarray | None = v_bias_b_override
    if cfg.fockbias_is_active:
        from .tddft import build_fock_bias, eval_fock_bias_scale_np

        bias_spec = build_fock_bias(cfg, ao_basis, s_mat, workdir_p)
        sc0 = eval_fock_bias_scale_np(bias_spec, 0.0)
        if sc0 != 0.0:
            fb_np = np.asarray(sc0 * bias_spec.v_bias_ao, dtype=np.float64)
            v_bias_a_np = fb_np if v_bias_a_np is None else (v_bias_a_np + fb_np)
            if cfg.open_shell:
                v_bias_b_np = fb_np if v_bias_b_np is None else (v_bias_b_np + fb_np)

    v_bias_a_j: jax.Array | None = jnp.asarray(v_bias_a_np, dtype=jnp.float64) if (v_bias_a_np is not None and not use_cpu_linalg) else None
    v_bias_b_j: jax.Array | None = jnp.asarray(v_bias_b_np, dtype=jnp.float64) if (v_bias_b_np is not None and not use_cpu_linalg) else None

    if use_cpu_linalg:
        tmr.pause("initial guess")
        tmr.pause("Initialize SCF")
        (
            converged, niter, evieja,
            eorbs_a_np, eorbs_b_np, mo_a_np, mo_b_np,
            rho_a_np, rho_b_np, p_tot_np,
            fin_mo_a, fin_mo_b, history,
        ) = _run_scf_cpu_linalg_loop(
            cfg, m, nco, nco_b, enuc, ens, h_tot_packed, coulomb, xc_cache_scf,
            x_mat_np, y_mat_np, rho_a_init_np, rho_b_init_np, ca_init_np, cb_init_np,
            v_bias_a_np, v_bias_b_np, tmr, step_callback, ls_switch_callback,
            exch_full_fit=exch_full_fit, exch_lr_fit=exch_lr_fit,
            hubbard_u_spec=hubbard_u_spec,
            pcm_cavity=pcm_cavity,
            polarizable_mm=polarizable_mm,
            has_warm_guess=has_warm_guess,
        )
        p_tot_j = jnp.asarray(p_tot_np, dtype=jnp.float64)
        h_tot_j = jnp.asarray(h_tot_packed, dtype=jnp.float64)
        rho_a_j = jnp.asarray(rho_a_np, dtype=jnp.float64)
        rho_b_j = jnp.asarray(rho_b_np, dtype=jnp.float64) if rho_b_np is not None else None
        cur_mo_occ_a = jnp.asarray(fin_mo_a, dtype=jnp.float64) if fin_mo_a is not None else None
        cur_mo_occ_b = jnp.asarray(fin_mo_b, dtype=jnp.float64) if fin_mo_b is not None else None
    else:
        assert x_mat_j is not None and y_mat_j is not None
        h_tot_j = jnp.asarray(h_tot_packed, dtype=jnp.float64)
        cur_mo_occ_a = jnp.asarray(ca_init_np, dtype=jnp.float64) if ca_init_np is not None else None
        cur_mo_occ_b = jnp.asarray(cb_init_np, dtype=jnp.float64) if cb_init_np is not None else None
        if not cfg.open_shell:
            p_tot_j = jnp.asarray(pack_lower_density(rho_a_init_np), dtype=jnp.float64)
            rho_a_j = jnp.asarray(rho_a_init_np, dtype=jnp.float64)
            rho_b_j = None
        else:
            assert rho_b_init_np is not None
            p_tot_j = jnp.asarray(
                pack_lower_density(rho_a_init_np) + pack_lower_density(rho_b_init_np),
                dtype=jnp.float64,
            )
            rho_a_j = jnp.asarray(rho_a_init_np, dtype=jnp.float64)
            rho_b_j = jnp.asarray(rho_b_init_np, dtype=jnp.float64)
        tmr.pause("initial guess", sync_after=(p_tot_j, rho_a_j, rho_b_j, cur_mo_occ_a, cur_mo_occ_b))

        iu_np, ju_np = np.triu_indices(m)
        iu_j = jnp.asarray(iu_np, dtype=jnp.int32)
        ju_j = jnp.asarray(ju_np, dtype=jnp.int32)

        m_on = x_mat_np.shape[1]
        ndiis = min(cfg.ndiis, 12) if m_on > 1500 else cfg.ndiis
        conver_method = cfg.conver_method
        rho_ls_mode = cfg.rho_ls
        nmax_cur = cfg.nmax

        use_host_diis_ring = m_on > 4000
        if use_host_diis_ring:
            m_on2 = m_on * m_on
            fock_ring_a_np = np.zeros((ndiis, m_on2), dtype=np.float64)
            err_ring_a_np = np.zeros((ndiis, m_on2), dtype=np.float32)
            fock_ring_b_np = np.zeros((ndiis, m_on2), dtype=np.float64) if cfg.open_shell else None
            err_ring_b_np = np.zeros((ndiis, m_on2), dtype=np.float32) if cfg.open_shell else None
            fock_ring_a = err_ring_a = fock_ring_b = err_ring_b = None
        else:
            fock_ring_a_np = err_ring_a_np = fock_ring_b_np = err_ring_b_np = None
            err_ring_dt = jnp.float32 if m_on > 1500 else jnp.float64
            fock_ring_a = jnp.zeros((ndiis, m_on, m_on), dtype=jnp.float64)
            err_ring_a = jnp.zeros((ndiis, m_on, m_on), dtype=err_ring_dt)
            fock_ring_b = jnp.zeros((ndiis, m_on, m_on), dtype=jnp.float64) if cfg.open_shell else None
            err_ring_b = jnp.zeros((ndiis, m_on, m_on), dtype=err_ring_dt) if cfg.open_shell else None
        diis_head = -1
        emat_win = np.zeros((0, 0), dtype=np.float64)
        slot_order: list[int] = []
        energy_hist: list[float] = []

        fock_damped_a = jnp.zeros((m, m), dtype=jnp.float64)
        fock_damped_b = jnp.zeros((m, m), dtype=jnp.float64) if cfg.open_shell else None
        has_damped = False

        tmr.pause("Initialize SCF")

        evieja = 0.0
        rho_diff = 1.0e10
        scf_prev_was_diis = False
        hl_gap = 10.0
        diis_started = False
        bdiis_started = False

        ls_first_call = True
        ls_f64_latched = False
        ls_pstepsize = 1.0
        ls_elast = 0.0

        converged = False
        niter = 0
        history = []

        eorbs_a_j = jnp.zeros((m_on,), dtype=jnp.float64)
        eorbs_b_j = jnp.zeros((m_on,), dtype=jnp.float64) if cfg.open_shell else None
        mo_a_j = jnp.zeros((m, m_on), dtype=jnp.float64)
        mo_b_j = jnp.zeros((m, m_on), dtype=jnp.float64) if cfg.open_shell else None

        f64_eigh_latched = (rho_ls_mode > 1) or (use_host_diis_ring and has_warm_guess)
        has_direct_tight_f64 = (coulomb.direct is not None) and coulomb.direct.has_tight_f64
        f64_direct_latched = not has_direct_tight_f64
        f64_xc_latched = xc_cache_scf.dtype == jnp.float64
        best_tail_diis = 1.0e10
        xc_stall_iters = 0
        cur_c_on_occ_a: jax.Array | None = None
        cur_c_on_occ_b: jax.Array | None = None
        last_c_on_a: jax.Array | None = None
        last_c_on_b: jax.Array | None = None
        j_inc_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None
        j_inc_age = 0
        has_cosx_coarse = (
            ((exch_full_fit is not None) and (exch_full_fit.cosx_data is not None) and (exch_full_fit.cosx_data.coarse_grid is not None))
            or ((exch_lr_fit is not None) and (exch_lr_fit.cosx_data is not None) and (exch_lr_fit.cosx_data.coarse_grid is not None))
        )
        cosx_fine_latched = (not has_cosx_coarse) or has_warm_guess or (cfg.conver_method == 1) or (cfg.rho_ls > 1)
        k_inc_full_state: Any = None
        k_inc_lr_state: Any = None
        k_inc_age = 0
        occ_f_j = jnp.asarray(1.0 if cfg.open_shell else 2.0, dtype=jnp.float64)

        # Geometric Direct Minimization (L-BFGS orbital-rotation SOSCF) automatic fallback for stalled/oscillating DIIS
        gdm_eligible = (
            (conver_method != 1)
            and (rho_ls_mode <= 1)
            and (not cfg.level_shift)
            and (nco > 0)
            and (nco < m_on)
            and ((not cfg.open_shell) or (nco_b > 0 and nco_b < m_on))
        )
        gdm_active = False
        diis_best_err = 1.0e10
        diis_stall_count = 0
        gdm_c_occ_a: jax.Array | None = None
        gdm_c_virt_a: jax.Array | None = None
        gdm_c_occ_b: jax.Array | None = None
        gdm_c_virt_b: jax.Array | None = None
        gdm_s_hist: list[tuple[np.ndarray, np.ndarray | None]] = []
        gdm_y_hist: list[tuple[np.ndarray, np.ndarray | None]] = []
        gdm_rho_hist: list[float] = []
        gdm_prev_g: tuple[np.ndarray, np.ndarray | None] | None = None
        gdm_prev_step: tuple[np.ndarray, np.ndarray | None] | None = None
        gdm_best_e = 1.0e30
        gdm_best_state: tuple[Any, ...] | None = None
        gdm_trust_rad = 0.30
        gdm_reject_streak = 0
        gdm_low_err_streak = 0
        gdm_diis_cooldown = 0
        gdm_iters = 0
        gdm_basin_refreshed = False
        gdm_last_fon_a: jax.Array | None = None
        gdm_last_fon_b: jax.Array | None = None

        # --- Main GPU / Hybrid SCF Loop (`M > 96`) ---
        while (not converged) and (niter <= nmax_cur):
            niter += 1
            rec = IterTimingRecord(step=niter)
            t_iter0 = time.perf_counter()
            tmr.start("Iteration")

            t_fock0 = time.perf_counter()
            tmr.start("Fock integrals")

            t_j0 = time.perf_counter()
            tmr.start("Coulomb fit + Fock")
            if coulomb.direct is not None and coulomb.direct.cuda_aux is not None and f64_direct_latched:
                use_inc = (j_inc_state is not None) and (j_inc_age < 6) and (rho_diff < 5.0e-4)
                e2_j, f_hj_packed, j_inc_state = solve_coulomb_ri_j_incremental(
                    coulomb,
                    p_tot_j,
                    h_tot_j,
                    force_f64_tight=True,
                    inc_state=j_inc_state if use_inc else None,
                )
                j_inc_age = (j_inc_age + 1) if use_inc else 0
            else:
                e2_j, f_hj_packed = solve_coulomb_ri_j(
                    coulomb, p_tot_j, h_tot_j, energy_only=False, force_f64_tight=f64_direct_latched
                )
                j_inc_state = None
                j_inc_age = 0
            if sync_sub:
                sync_jax((e2_j, f_hj_packed))
            tmr.pause("Coulomb fit + Fock")
            rec.coulomb_s = time.perf_counter() - t_j0

            t_xc0 = time.perf_counter()
            tmr.start("Exchange-correlation Fock")
            need_exc_iter = cfg.energy_all_iterations or gdm_active
            early_f32_la = (not use_cpu_eigh) and (not f64_eigh_latched)
            xc_dot_prec = "bf16" if early_f32_la else "highest"
            use_cosx_inc = (k_inc_age < 5) and (rho_diff < 2.0e-2)
            if not use_cosx_inc:
                k_inc_full_state = None
                k_inc_lr_state = None
            if not cfg.open_shell:
                exc_iter_j, v_xc_a = evaluate_xc_closed(
                    xc_cache_scf, rho_a_j, need_fock=True, need_energy=need_exc_iter, mo_occ=cur_mo_occ_a,
                    dot_prec=xc_dot_prec,
                )
                e_hfx_j, k_a_j, k_inc_full_state, k_inc_lr_state = _eval_hf_exchange_closed_gpu(
                    cfg, exch_full_fit, exch_lr_fit, rho_a_j, cur_mo_occ_a,
                    cosx_use_coarse=(not cosx_fine_latched),
                    cosx_inc_full=k_inc_full_state,
                    cosx_inc_lr=k_inc_lr_state,
                    return_inc_state=True,
                )
                k_inc_age = (k_inc_age + 1) if (use_cosx_inc and (k_inc_full_state is not None or k_inc_lr_state is not None)) else 0
                if k_a_j is not None and v_xc_a is not None:
                    v_xc_a = v_xc_a - k_a_j
                v_xc_b = None
            else:
                assert rho_b_j is not None
                exc_iter_j, v_xc_a, v_xc_b = evaluate_xc_open(
                    xc_cache_scf,
                    rho_a_j,
                    rho_b_j,
                    need_fock=True,
                    need_energy=need_exc_iter,
                    mo_occ_a=cur_mo_occ_a,
                    mo_occ_b=cur_mo_occ_b,
                    dot_prec=xc_dot_prec,
                )
                e_hfx_j, k_a_j, k_b_j, k_inc_full_state, k_inc_lr_state = _eval_hf_exchange_open_gpu(
                    cfg, exch_full_fit, exch_lr_fit, rho_a_j, rho_b_j, cur_mo_occ_a, cur_mo_occ_b,
                    cosx_use_coarse=(not cosx_fine_latched),
                    cosx_inc_full=k_inc_full_state,
                    cosx_inc_lr=k_inc_lr_state,
                    return_inc_state=True,
                )
                k_inc_age = (k_inc_age + 1) if (use_cosx_inc and (k_inc_full_state is not None or k_inc_lr_state is not None)) else 0
                if k_a_j is not None and k_b_j is not None and v_xc_a is not None and v_xc_b is not None:
                    v_xc_a = v_xc_a - k_a_j
                    v_xc_b = v_xc_b - k_b_j
            if has_hf_exch:
                e2_j = e2_j + e_hfx_j
            if hubbard_u_spec is not None:
                if not cfg.open_shell:
                    e_dftu_j, vu_a_j = eval_dftu_closed_gpu(hubbard_u_spec, rho_a_j)
                    if v_xc_a is not None:
                        v_xc_a = v_xc_a + vu_a_j
                else:
                    assert rho_b_j is not None
                    e_dftu_j, vu_a_j, vu_b_j = eval_dftu_open_gpu(hubbard_u_spec, rho_a_j, rho_b_j)
                    if v_xc_a is not None and v_xc_b is not None:
                        v_xc_a = v_xc_a + vu_a_j
                        v_xc_b = v_xc_b + vu_b_j
                e2_j = e2_j + e_dftu_j
            if pcm_cavity is not None:
                from .solvation import eval_pcm_scf

                rho_tot_cur_np = np.asarray(rho_a_j, dtype=np.float64) if (not cfg.open_shell or rho_b_j is None) else (
                    np.asarray(rho_a_j, dtype=np.float64) + np.asarray(rho_b_j, dtype=np.float64)
                )
                e_pcm_val, v_pcm_np, _ = eval_pcm_scf(pcm_cavity, rho_tot_cur_np, need_fock=True)
                e2_j = e2_j + jnp.asarray(e_pcm_val, dtype=jnp.float64)
                if v_pcm_np is not None:
                    v_pcm_j = jnp.asarray(v_pcm_np, dtype=jnp.float64)
                    if v_xc_a is not None:
                        v_xc_a = v_xc_a + v_pcm_j
                    if cfg.open_shell and v_xc_b is not None:
                        v_xc_b = v_xc_b + v_pcm_j
            if polarizable_mm is not None:
                from .polarizable_mm import eval_polarizable_mm_scf

                rho_tot_cur_np = np.asarray(rho_a_j, dtype=np.float64) if (not cfg.open_shell or rho_b_j is None) else (
                    np.asarray(rho_a_j, dtype=np.float64) + np.asarray(rho_b_j, dtype=np.float64)
                )
                e_pol_val, v_pol_np, _ = eval_polarizable_mm_scf(polarizable_mm, rho_tot_cur_np, need_fock=True)
                e2_j = e2_j + jnp.asarray(e_pol_val, dtype=jnp.float64)
                if v_pol_np is not None:
                    v_pol_j = jnp.asarray(v_pol_np, dtype=jnp.float64)
                    if v_xc_a is not None:
                        v_xc_a = v_xc_a + v_pol_j
                    if cfg.open_shell and v_xc_b is not None:
                        v_xc_b = v_xc_b + v_pol_j
            if sync_sub:
                sync_jax((exc_iter_j, v_xc_a, v_xc_b))
            tmr.pause("Exchange-correlation Fock")
            rec.xc_s = time.perf_counter() - t_xc0

            if sync_sections and not sync_sub:
                sync_jax((v_xc_a, v_xc_b))
            tmr.pause("Fock integrals")
            rec.fock_s = time.perf_counter() - t_fock0

            t_bld0 = time.perf_counter()
            tmr.start("Fock matrix build")
            assert v_xc_a is not None
            if not cfg.open_shell:
                e1_j, f_ao_a = _fock_build_closed_gpu(
                    f_hj_packed, p_tot_j, h_tot_j, v_xc_a, iu_j, ju_j, m, v_bias_a_j
                )
                f_ao_b = None
            else:
                assert v_xc_b is not None
                e1_j, f_ao_a, f_ao_b = _fock_build_open_gpu(
                    f_hj_packed, p_tot_j, h_tot_j, v_xc_a, v_xc_b, iu_j, ju_j, m, v_bias_a_j, v_bias_b_j
                )
            if sync_sections:
                sync_jax((f_ao_a, f_ao_b))
            tmr.pause("Fock matrix build")
            rec.build_s = time.perf_counter() - t_bld0

            t_acc0 = time.perf_counter()
            tmr.start("SCF acceleration setup")
            diis_max_a = diis_avg_a = diis_max_b = diis_avg_b = None
            diis_error = 1.0e10
            gdm_precomputed: tuple[Any, ...] | None = None

            if gdm_active:
                assert gdm_c_occ_a is not None and gdm_c_virt_a is not None
                if not cfg.open_shell:
                    f_on_cur_a, g_fov_a_j, g_eo_a_j, g_ev_a_j, hp_j = _gdm_fock_and_grad_closed_gpu(
                        f_ao_a, gdm_c_occ_a, gdm_c_virt_a, x_mat_j, occ_f_j, e1_j, e2_j, exc_iter_j
                    )
                    hp = np.asarray(hp_j, dtype=np.float64)
                    e1_iter, e2_val, exc_raw, diis_max_a, diis_avg_a = (
                        float(hp[0]), float(hp[1]), float(hp[2]), float(hp[3]), float(hp[4]),
                    )
                    diis_error = diis_max_a
                    gdm_precomputed = (f_on_cur_a, g_fov_a_j, g_eo_a_j, g_ev_a_j, None, None, None, None)
                else:
                    assert gdm_c_occ_b is not None and gdm_c_virt_b is not None and f_ao_b is not None
                    (
                        f_on_cur_a, g_fov_a_j, g_eo_a_j, g_ev_a_j,
                        f_on_cur_b, g_fov_b_j, g_eo_b_j, g_ev_b_j,
                        hp_j,
                    ) = _gdm_fock_and_grad_open_gpu(
                        f_ao_a, f_ao_b, gdm_c_occ_a, gdm_c_virt_a, gdm_c_occ_b, gdm_c_virt_b,
                        x_mat_j, e1_j, e2_j, exc_iter_j,
                    )
                    hp = np.asarray(hp_j, dtype=np.float64)
                    e1_iter, e2_val, exc_raw, diis_max_a, diis_avg_a, diis_max_b, diis_avg_b = (
                        float(hp[0]), float(hp[1]), float(hp[2]),
                        float(hp[3]), float(hp[4]), float(hp[5]), float(hp[6]),
                    )
                    diis_error = max(diis_max_a, diis_max_b)
                    gdm_precomputed = (
                        f_on_cur_a, g_fov_a_j, g_eo_a_j, g_ev_a_j,
                        f_on_cur_b, g_fov_b_j, g_eo_b_j, g_ev_b_j,
                    )
                exc_iter = exc_raw if need_exc_iter else 0.0
                e_iter = e1_iter + e2_val + enuc + ens + exc_iter
            elif conver_method != 1:
                diis_head = (diis_head + 1) % ndiis
                diis_head_j = jnp.asarray(diis_head, dtype=jnp.int32)
                if use_host_diis_ring:
                    assert fock_ring_a_np is not None and err_ring_a_np is not None
                    active_slots = list(slot_order)
                    if diis_head not in active_slots:
                        active_slots.append(diis_head)
                    all_dots = np.zeros(ndiis, dtype=np.float64)
                    if not cfg.open_shell:
                        if cur_c_on_occ_a is not None:
                            fon_a64, comm_a32, hp_j = _diis_commut_occ_host_gpu(
                                f_ao_a, cur_c_on_occ_a, occ_f_j, x_mat_j, e1_j, e2_j, exc_iter_j, use_f32=early_f32_la
                            )
                        else:
                            fon_a64, comm_a32, hp_j = _diis_commut_ao_host_gpu(
                                f_ao_a, rho_a_j, x_mat_j, y_mat_j, e1_j, e2_j, exc_iter_j, use_f32=early_f32_la
                            )
                        fon_a_h, comm_a_h, hp_h = jax.device_get((fon_a64, comm_a32, hp_j))
                        hp = np.asarray(hp_h, dtype=np.float64)
                        e1_iter, e2_val, exc_raw, diis_max_a, diis_avg_a = (
                            float(hp[0]), float(hp[1]), float(hp[2]), float(hp[3]), float(hp[4]),
                        )
                        fock_ring_a_np[diis_head] = np.asarray(fon_a_h, dtype=np.float64).ravel()
                        comm_a_flat = np.asarray(comm_a_h, dtype=np.float32).ravel()
                        err_ring_a_np[diis_head] = comm_a_flat
                        for sl in active_slots:
                            all_dots[sl] = -float(np.dot(err_ring_a_np[sl], comm_a_flat))
                        diis_error = diis_max_a
                    else:
                        assert rho_b_j is not None and f_ao_b is not None and fock_ring_b_np is not None and err_ring_b_np is not None
                        one_j = jnp.asarray(1.0, dtype=jnp.float64)
                        if cur_c_on_occ_a is not None and cur_c_on_occ_b is not None:
                            fon_a64, comm_a32, hp_a = _diis_commut_occ_host_gpu(
                                f_ao_a, cur_c_on_occ_a, one_j, x_mat_j, e1_j, e2_j, exc_iter_j, use_f32=early_f32_la
                            )
                            fon_b64, comm_b32, hp_b = _diis_commut_occ_host_gpu(
                                f_ao_b, cur_c_on_occ_b, one_j, x_mat_j, e1_j, e2_j, exc_iter_j, use_f32=early_f32_la
                            )
                        else:
                            fon_a64, comm_a32, hp_a = _diis_commut_ao_host_gpu(
                                f_ao_a, rho_a_j, x_mat_j, y_mat_j, e1_j, e2_j, exc_iter_j, use_f32=early_f32_la
                            )
                            fon_b64, comm_b32, hp_b = _diis_commut_ao_host_gpu(
                                f_ao_b, rho_b_j, x_mat_j, y_mat_j, e1_j, e2_j, exc_iter_j, use_f32=early_f32_la
                            )
                        fon_a_h, comm_a_h, hpa_h, fon_b_h, comm_b_h, hpb_h = jax.device_get(
                            (fon_a64, comm_a32, hp_a, fon_b64, comm_b32, hp_b)
                        )
                        hpa = np.asarray(hpa_h, dtype=np.float64)
                        hpb = np.asarray(hpb_h, dtype=np.float64)
                        e1_iter, e2_val, exc_raw, diis_max_a, diis_avg_a = (
                            float(hpa[0]), float(hpa[1]), float(hpa[2]), float(hpa[3]), float(hpa[4]),
                        )
                        diis_max_b, diis_avg_b = float(hpb[3]), float(hpb[4])
                        fock_ring_a_np[diis_head] = np.asarray(fon_a_h, dtype=np.float64).ravel()
                        comm_a_flat = np.asarray(comm_a_h, dtype=np.float32).ravel()
                        err_ring_a_np[diis_head] = comm_a_flat
                        fock_ring_b_np[diis_head] = np.asarray(fon_b_h, dtype=np.float64).ravel()
                        comm_b_flat = np.asarray(comm_b_h, dtype=np.float32).ravel()
                        err_ring_b_np[diis_head] = comm_b_flat
                        for sl in active_slots:
                            all_dots[sl] = -(
                                float(np.dot(err_ring_a_np[sl], comm_a_flat))
                                + float(np.dot(err_ring_b_np[sl], comm_b_flat))
                            )
                        diis_error = max(diis_max_a, diis_max_b)
                elif not cfg.open_shell:
                    assert fock_ring_a is not None and err_ring_a is not None
                    if cur_c_on_occ_a is not None:
                        fock_ring_a, err_ring_a, host_pack = _diis_setup_occ_closed_gpu(
                            f_ao_a, cur_c_on_occ_a, occ_f_j, x_mat_j, diis_head_j,
                            fock_ring_a, err_ring_a, e1_j, e2_j, exc_iter_j,
                            use_f32=early_f32_la,
                        )
                    else:
                        fock_ring_a, err_ring_a, host_pack = _diis_setup_ao_closed_gpu(
                            f_ao_a, rho_a_j, x_mat_j, y_mat_j, diis_head_j,
                            fock_ring_a, err_ring_a, e1_j, e2_j, exc_iter_j,
                            use_f32=early_f32_la,
                        )
                    hp = np.asarray(host_pack, dtype=np.float64)
                    e1_iter, e2_val, exc_raw, diis_max_a, diis_avg_a = (
                        float(hp[0]), float(hp[1]), float(hp[2]), float(hp[3]), float(hp[4]),
                    )
                    all_dots = hp[5:]
                    diis_error = diis_max_a
                else:
                    assert (
                        rho_b_j is not None
                        and f_ao_b is not None
                        and fock_ring_b is not None
                        and err_ring_b is not None
                    )
                    if cur_c_on_occ_a is not None and cur_c_on_occ_b is not None:
                        fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, host_pack = _diis_setup_occ_open_gpu(
                            f_ao_a, f_ao_b, cur_c_on_occ_a, cur_c_on_occ_b, x_mat_j, diis_head_j,
                            fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, e1_j, e2_j, exc_iter_j,
                            use_f32=early_f32_la,
                        )
                    else:
                        fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, host_pack = _diis_setup_ao_open_gpu(
                            f_ao_a, f_ao_b, rho_a_j, rho_b_j, x_mat_j, y_mat_j, diis_head_j,
                            fock_ring_a, err_ring_a, fock_ring_b, err_ring_b, e1_j, e2_j, exc_iter_j,
                            use_f32=early_f32_la,
                        )
                    hp = np.asarray(host_pack, dtype=np.float64)
                    e1_iter, e2_val, exc_raw, diis_max_a, diis_avg_a, diis_max_b, diis_avg_b = (
                        float(hp[0]), float(hp[1]), float(hp[2]),
                        float(hp[3]), float(hp[4]), float(hp[5]), float(hp[6]),
                    )
                    all_dots = hp[7:]
                    diis_error = max(diis_max_a, diis_max_b)

                exc_iter = exc_raw if need_exc_iter else 0.0
                e_iter = e1_iter + e2_val + enuc + ens + exc_iter

                slot_order.append(diis_head)
                if len(slot_order) > ndiis:
                    slot_order.pop(0)
                    emat_win = emat_win[1:, 1:].copy()

                ndiist = len(slot_order)
                row_vals = all_dots[slot_order]
                new_emat = np.zeros((ndiist, ndiist), dtype=np.float64)
                if ndiist > 1:
                    new_emat[: ndiist - 1, : ndiist - 1] = emat_win
                new_emat[ndiist - 1, :] = row_vals
                new_emat[:, ndiist - 1] = row_vals
                emat_win = new_emat

                if conver_method > 3 and niter > 1:
                    energy_hist.append(e_iter)
                    if len(energy_hist) > ndiis:
                        energy_hist.pop(0)
            else:
                hp = np.asarray(jnp.stack([e1_j, e2_j, exc_iter_j]), dtype=np.float64)
                e1_iter, e2_val, exc_raw = float(hp[0]), float(hp[1]), float(hp[2])
                exc_iter = exc_raw if need_exc_iter else 0.0
                e_iter = e1_iter + e2_val + enuc + ens + exc_iter

            tmr.pause("SCF acceleration setup")
            rec.accel_setup_s = time.perf_counter() - t_acc0

            # Engage L-BFGS Geometric Direct Minimization (GDM/SOSCF) automatically if Pulay DIIS stalls/oscillates
            if (not gdm_active) and gdm_eligible and (niter >= 10):
                if gdm_diis_cooldown > 0:
                    gdm_diis_cooldown -= 1
                if diis_error < 0.70 * diis_best_err:
                    diis_best_err = diis_error
                    diis_stall_count = 0
                else:
                    diis_stall_count += 1
                if (
                    (gdm_diis_cooldown == 0)
                    and (last_c_on_a is not None)
                    and ((not cfg.open_shell) or (last_c_on_b is not None))
                    and (
                        (niter >= 16 and diis_stall_count >= 4 and diis_error > 1.5e-3)
                        or (niter >= 24 and diis_error > 5.0e-4 and diis_stall_count >= 4)
                    )
                ):
                    gdm_active = True
                    f64_eigh_latched = True
                    c_on_a_orth = _gdm_orthonormalize_gpu(last_c_on_a)
                    gdm_c_occ_a = c_on_a_orth[:, :nco]
                    gdm_c_virt_a = c_on_a_orth[:, nco:]
                    if cfg.open_shell and last_c_on_b is not None:
                        c_on_b_orth = _gdm_orthonormalize_gpu(last_c_on_b)
                        gdm_c_occ_b = c_on_b_orth[:, :nco_b]
                        gdm_c_virt_b = c_on_b_orth[:, nco_b:]
                    gdm_s_hist.clear()
                    gdm_y_hist.clear()
                    gdm_rho_hist.clear()
                    gdm_prev_g = None
                    gdm_prev_step = None
                    gdm_best_e = 1.0e30
                    gdm_best_state = None
                    gdm_trust_rad = 0.30
                    gdm_reject_streak = 0
                    gdm_low_err_streak = 0
                    gdm_iters = 0
                    gdm_basin_refreshed = False

            gdm_step_rejected = False
            if gdm_active:
                t_ext0 = time.perf_counter()
                tmr.start("SCF acceleration")
                if gdm_precomputed is not None:
                    (
                        f_on_cur_a, g_fov_a_j, g_eo_a_j, g_ev_a_j,
                        f_on_cur_b, g_fov_b_j, g_eo_b_j, g_ev_b_j,
                    ) = gdm_precomputed
                else:
                    f_on_cur_a = _gdm_fock_to_on_gpu(f_ao_a, x_mat_j)
                    f_on_cur_b = _gdm_fock_to_on_gpu(f_ao_b, x_mat_j) if (cfg.open_shell and f_ao_b is not None) else None
                    g_fov_a_j = g_eo_a_j = g_ev_a_j = None
                    g_fov_b_j = g_eo_b_j = g_ev_b_j = None
                gdm_last_fon_a = f_on_cur_a
                gdm_last_fon_b = f_on_cur_b
                tmr.pause("SCF acceleration")
                rec.accel_extrap_s = time.perf_counter() - t_ext0

                t_diag0 = time.perf_counter()
                tmr.start("SCF - Fock Diagonalization (sum)")
                e_tol_bt = 1.0e-9 if f64_xc_latched else 5.0e-6
                if need_exc_iter and (gdm_best_state is not None) and (e_iter > gdm_best_e + e_tol_bt):
                    # Trial step raised E_KS -> exact quadratic backtrack monotonically from best saved orbitals!
                    gdm_step_rejected = True
                    gdm_reject_streak += 1
                    gdm_trust_rad = max(0.02, 0.50 * gdm_trust_rad)
                    (
                        b_co_a, b_cv_a, b_co_b, b_cv_b,
                        b_eo_a, b_ev_a, b_eo_b, b_ev_b,
                        b_g, b_step, b_sd,
                    ) = gdm_best_state
                    if gdm_reject_streak == 1:
                        slope_bt = _gdm_pair_dot(b_g, b_step)
                        denom_bt = (e_iter - gdm_best_e) - slope_bt
                        if slope_bt < 0.0 and denom_bt > 1.0e-14:
                            lam_bt = float(np.clip(-0.5 * slope_bt / denom_bt, 0.15, 0.50))
                        else:
                            lam_bt = 0.35
                        step_a_np = b_step[0] * lam_bt
                        step_b_np = (b_step[1] * lam_bt) if b_step[1] is not None else None
                    else:
                        if gdm_reject_streak >= 3:
                            gdm_s_hist.clear()
                            gdm_y_hist.clear()
                            gdm_rho_hist.clear()
                        use_dir = b_sd if gdm_reject_streak >= 2 else b_step
                        scale_bt = 0.35 ** gdm_reject_streak
                        step_a_np = use_dir[0] * scale_bt
                        step_b_np = (use_dir[1] * scale_bt) if use_dir[1] is not None else None
                    max_s = float(np.max(np.abs(step_a_np)))
                    if step_b_np is not None:
                        max_s = max(max_s, float(np.max(np.abs(step_b_np))))
                    if max_s > gdm_trust_rad and max_s > 0.0:
                        fac = gdm_trust_rad / max_s
                        step_a_np = step_a_np * fac
                        if step_b_np is not None:
                            step_b_np = step_b_np * fac
                    gdm_prev_g = b_g
                    gdm_prev_step = (step_a_np, step_b_np)
                    if cfg.open_shell and b_co_b is not None and b_cv_b is not None and step_b_np is not None:
                        gdm_c_occ_a, gdm_c_virt_a, gdm_c_occ_b, gdm_c_virt_b = _gdm_geodesic_rotate_open_gpu(
                            b_co_a, b_cv_a, jnp.asarray(step_a_np, dtype=jnp.float64),
                            b_co_b, b_cv_b, jnp.asarray(step_b_np, dtype=jnp.float64),
                        )
                        eorbs_a_j = jnp.concatenate([b_eo_a, b_ev_a])
                        c_on_a = jnp.concatenate([gdm_c_occ_a, gdm_c_virt_a], axis=1)
                        eorbs_b_j = jnp.concatenate([b_eo_b, b_ev_b])
                        c_on_b = jnp.concatenate([gdm_c_occ_b, gdm_c_virt_b], axis=1)
                    else:
                        gdm_c_occ_a, gdm_c_virt_a = _gdm_geodesic_rotate_gpu(
                            b_co_a, b_cv_a, jnp.asarray(step_a_np, dtype=jnp.float64)
                        )
                        eorbs_a_j = jnp.concatenate([b_eo_a, b_ev_a])
                        c_on_a = jnp.concatenate([gdm_c_occ_a, gdm_c_virt_a], axis=1)
                        c_on_b = None
                else:
                    assert gdm_c_occ_a is not None and gdm_c_virt_a is not None
                    gdm_reject_streak = 0
                    occ_scale = 2.0 if cfg.open_shell else 4.0
                    # Fast exact-unitary pseudo-canonicalization ONCE at GDM entry & ONCE entering quadratic basin
                    do_pc_refresh = (gdm_iters == 0) or (
                        (not gdm_basin_refreshed) and (gdm_iters >= 6) and (diis_error < 3.0e-3)
                    )
                    if do_pc_refresh:
                        if gdm_iters > 0:
                            gdm_basin_refreshed = True
                            gdm_s_hist.clear()
                            gdm_y_hist.clear()
                            gdm_rho_hist.clear()
                            gdm_prev_g = None
                            gdm_prev_step = None
                        gdm_c_occ_a, gdm_c_virt_a, eps_o_a, eps_v_a, f_ov_a_j = _gdm_pseudo_canon_fast_gpu(
                            gdm_c_occ_a, gdm_c_virt_a, f_on_cur_a
                        )
                        if cfg.open_shell:
                            assert gdm_c_occ_b is not None and gdm_c_virt_b is not None and f_on_cur_b is not None
                            gdm_c_occ_b, gdm_c_virt_b, eps_o_b, eps_v_b, f_ov_b_j = _gdm_pseudo_canon_fast_gpu(
                                gdm_c_occ_b, gdm_c_virt_b, f_on_cur_b
                            )
                        else:
                            eps_o_b = eps_v_b = f_ov_b_j = None
                    elif g_fov_a_j is not None and g_eo_a_j is not None and g_ev_a_j is not None:
                        f_ov_a_j, eps_o_a, eps_v_a = g_fov_a_j, g_eo_a_j, g_ev_a_j
                        f_ov_b_j, eps_o_b, eps_v_b = g_fov_b_j, g_eo_b_j, g_ev_b_j
                    else:
                        f_ov_a_j, eps_o_a, eps_v_a = _gdm_eval_grad_diag_gpu(gdm_c_occ_a, gdm_c_virt_a, f_on_cur_a)
                        if cfg.open_shell:
                            assert gdm_c_occ_b is not None and gdm_c_virt_b is not None and f_on_cur_b is not None
                            f_ov_b_j, eps_o_b, eps_v_b = _gdm_eval_grad_diag_gpu(gdm_c_occ_b, gdm_c_virt_b, f_on_cur_b)
                        else:
                            eps_o_b = eps_v_b = f_ov_b_j = None

                    if cfg.open_shell:
                        assert f_ov_b_j is not None and eps_o_b is not None and eps_v_b is not None
                        f_ov_a_np, eo_a_np, ev_a_np, f_ov_b_np, eo_b_np, ev_b_np = (
                            np.asarray(x, dtype=np.float64)
                            for x in jax.device_get((f_ov_a_j, eps_o_a, eps_v_a, f_ov_b_j, eps_o_b, eps_v_b))
                        )
                    else:
                        f_ov_b_np = eo_b_np = ev_b_np = None
                        f_ov_a_np, eo_a_np, ev_a_np = (
                            np.asarray(x, dtype=np.float64)
                            for x in jax.device_get((f_ov_a_j, eps_o_a, eps_v_a))
                        )

                    # Exact orbital gradient G = 2 * occ * F_ov and diagonal preconditioner H_diag
                    g_a_np = occ_scale * f_ov_a_np
                    h_a_np = occ_scale * np.maximum(ev_a_np[None, :] - eo_a_np[:, None], 0.015)
                    if cfg.open_shell and f_ov_b_np is not None and eo_b_np is not None and ev_b_np is not None:
                        g_b_np: np.ndarray | None = occ_scale * f_ov_b_np
                        h_b_np: np.ndarray | None = occ_scale * np.maximum(ev_b_np[None, :] - eo_b_np[:, None], 0.015)
                    else:
                        g_b_np = None
                        h_b_np = None
                    g_cur_np = (g_a_np, g_b_np)
                    h_cur_np = (h_a_np, h_b_np)

                    if gdm_prev_g is not None and gdm_prev_step is not None:
                        y_a = g_a_np - gdm_prev_g[0]
                        y_b = (g_b_np - gdm_prev_g[1]) if (g_b_np is not None and gdm_prev_g[1] is not None) else None
                        y_pair = (y_a, y_b)
                        sy = _gdm_pair_dot(gdm_prev_step, y_pair)
                        ss = _gdm_pair_dot(gdm_prev_step, gdm_prev_step)
                        yy = _gdm_pair_dot(y_pair, y_pair)
                        if sy > 1.0e-12 * np.sqrt(max(ss * yy, 1.0e-30)):
                            gdm_s_hist.append(gdm_prev_step)
                            gdm_y_hist.append(y_pair)
                            gdm_rho_hist.append(1.0 / sy)
                            if len(gdm_s_hist) > 12:
                                gdm_s_hist.pop(0)
                                gdm_y_hist.pop(0)
                                gdm_rho_hist.pop(0)

                    p_dir, did_reset = _gdm_lbfgs_direction(g_cur_np, h_cur_np, gdm_s_hist, gdm_y_hist, gdm_rho_hist)
                    if did_reset:
                        gdm_s_hist.clear()
                        gdm_y_hist.clear()
                        gdm_rho_hist.clear()

                    sd_dir = (
                        -(g_a_np / h_a_np),
                        (-(g_b_np / h_b_np)) if (g_b_np is not None and h_b_np is not None) else None,
                    )
                    max_p = float(np.max(np.abs(p_dir[0])))
                    if p_dir[1] is not None:
                        max_p = max(max_p, float(np.max(np.abs(p_dir[1]))))
                    if max_p > gdm_trust_rad and max_p > 0.0:
                        fac = gdm_trust_rad / max_p
                        step_a_np = p_dir[0] * fac
                        step_b_np = (p_dir[1] * fac) if p_dir[1] is not None else None
                        was_clamped = True
                    else:
                        step_a_np = p_dir[0]
                        step_b_np = p_dir[1]
                        was_clamped = False

                    cur_co_a, cur_cv_a = gdm_c_occ_a, gdm_c_virt_a
                    cur_co_b, cur_cv_b = gdm_c_occ_b, gdm_c_virt_b
                    if need_exc_iter:
                        if was_clamped and gdm_best_state is not None and (e_iter < gdm_best_e - 1.0e-5):
                            gdm_trust_rad = min(0.50, 1.35 * gdm_trust_rad)
                        gdm_best_e = e_iter
                        gdm_best_state = (
                            cur_co_a, cur_cv_a, cur_co_b, cur_cv_b,
                            eps_o_a, eps_v_a, eps_o_b, eps_v_b,
                            g_cur_np, (step_a_np, step_b_np), sd_dir,
                        )

                    gdm_prev_g = g_cur_np
                    gdm_prev_step = (step_a_np, step_b_np)
                    gdm_iters += 1

                    if cfg.open_shell and cur_co_b is not None and cur_cv_b is not None and step_b_np is not None:
                        assert eps_o_b is not None and eps_v_b is not None
                        gdm_c_occ_a, gdm_c_virt_a, gdm_c_occ_b, gdm_c_virt_b = _gdm_geodesic_rotate_open_gpu(
                            cur_co_a, cur_cv_a, jnp.asarray(step_a_np, dtype=jnp.float64),
                            cur_co_b, cur_cv_b, jnp.asarray(step_b_np, dtype=jnp.float64),
                        )
                        eorbs_a_j = jnp.concatenate([eps_o_a, eps_v_a])
                        c_on_a = jnp.concatenate([gdm_c_occ_a, gdm_c_virt_a], axis=1)
                        eorbs_b_j = jnp.concatenate([eps_o_b, eps_v_b])
                        c_on_b = jnp.concatenate([gdm_c_occ_b, gdm_c_virt_b], axis=1)
                    else:
                        gdm_c_occ_a, gdm_c_virt_a = _gdm_geodesic_rotate_gpu(
                            cur_co_a, cur_cv_a, jnp.asarray(step_a_np, dtype=jnp.float64)
                        )
                        eorbs_a_j = jnp.concatenate([eps_o_a, eps_v_a])
                        c_on_a = jnp.concatenate([gdm_c_occ_a, gdm_c_virt_a], axis=1)
                        c_on_b = None

                last_c_on_a = c_on_a
                last_c_on_b = c_on_b
                if sync_sections:
                    sync_jax((c_on_a, c_on_b))
                tmr.pause("SCF - Fock Diagonalization (sum)")
                rec.diag_s = time.perf_counter() - t_diag0
            else:
                diis_on = False
                bdiis_on = False
                if rho_ls_mode <= 1:
                    warm_n2 = has_warm_guess and (niter == 2) and (diis_error < 0.05) and (len(slot_order) >= 2)
                    if conver_method == 2:
                        diis_on = (niter > 2) or warm_n2
                    elif conver_method == 3:
                        diis_on = ((niter > 2) and (rho_diff < cfg.good_cut)) or warm_n2
                    elif conver_method == 4:
                        diis_on = (niter > 2) or warm_n2
                        bdiis_on = diis_on
                    elif conver_method == 5:
                        diis_on = ((niter > 2) and (rho_diff < cfg.good_cut)) or warm_n2
                        bdiis_on = diis_on
                    elif conver_method == 6 and (niter >= 3 or warm_n2):
                        if diis_error < cfg.diis_start:
                            diis_started = True
                        if diis_error < cfg.bdiis_start:
                            bdiis_started = True
                        diis_on = diis_started
                        bdiis_on = bdiis_started

                cur_energy_rise = (e_iter - evieja) if niter > 1 else 0.0
                if scf_prev_was_diis and (rho_diff < 0.1) and (cur_energy_rise > 10.0):
                    diis_on = False
                    bdiis_on = False
                scf_prev_was_diis = diis_on

                t_ext0 = time.perf_counter()
                tmr.start("SCF acceleration")
                if diis_on:
                    has_damped = False
                    ndiist = len(slot_order)
                    if bdiis_on and len(energy_hist) >= ndiist:
                        emin_idx = int(np.argmin(energy_hist[-ndiist:]))
                        for idx_e in range(ndiist):
                            if idx_e != emin_idx:
                                emat_win[idx_e, idx_e] *= cfg.diis_bias

                    weights_c = _solve_pulay_diis_weights(emat_win)
                    w_ring_np = np.zeros(ndiis, dtype=np.float64)
                    for idx_w, sl in enumerate(slot_order):
                        w_ring_np[sl] = weights_c[idx_w]
                    if use_host_diis_ring:
                        assert fock_ring_a_np is not None
                        f_acc_a = np.zeros(m_on * m_on, dtype=np.float64)
                        for idx_w, sl in enumerate(slot_order):
                            wv = float(weights_c[idx_w])
                            if wv != 0.0:
                                sp_blas.daxpy(fock_ring_a_np[sl], f_acc_a, a=wv)
                        f_on_a = jnp.asarray(f_acc_a.reshape(m_on, m_on), dtype=jnp.float64)
                        if cfg.open_shell:
                            assert fock_ring_b_np is not None
                            f_acc_b = np.zeros(m_on * m_on, dtype=np.float64)
                            for idx_w, sl in enumerate(slot_order):
                                wv = float(weights_c[idx_w])
                                if wv != 0.0:
                                    sp_blas.daxpy(fock_ring_b_np[sl], f_acc_b, a=wv)
                            f_on_b = jnp.asarray(f_acc_b.reshape(m_on, m_on), dtype=jnp.float64)
                        else:
                            f_on_b = None
                    elif cfg.open_shell:
                        assert fock_ring_a is not None and fock_ring_b is not None
                        w_ring_j = jnp.asarray(w_ring_np, dtype=jnp.float64)
                        f_on_a, f_on_b = _diis_extrapolate_fock_open_gpu(w_ring_j, fock_ring_a, fock_ring_b)
                    else:
                        assert fock_ring_a is not None
                        w_ring_j = jnp.asarray(w_ring_np, dtype=jnp.float64)
                        f_on_a = _diis_extrapolate_fock_gpu(w_ring_j, fock_ring_a)
                        f_on_b = None
                else:
                    is_first_damp = (niter == 1) or (not has_damped)
                    if cfg.open_shell:
                        assert f_ao_b is not None and fock_damped_b is not None
                        fock_damped_a, f_on_a, fock_damped_b, f_on_b = _damp_fock_to_on_open_gpu(
                            f_ao_a, fock_damped_a, f_ao_b, fock_damped_b, cfg.damping_factor, is_first_damp, x_mat_j,
                            use_f32=early_f32_la,
                        )
                    else:
                        fock_damped_a, f_on_a = _damp_fock_to_on_gpu(
                            f_ao_a, fock_damped_a, cfg.damping_factor, is_first_damp, x_mat_j,
                            use_f32=early_f32_la,
                        )
                        f_on_b = None
                    has_damped = True

                ls_applied = cfg.level_shift and (niter == 1 or hl_gap < cfg.lvl_shift_cut)
                if ls_applied:
                    eye_m = jnp.eye(f_on_a.shape[0], dtype=jnp.float64)
                    if cur_c_on_occ_a is not None:
                        p_occ_a = jnp.matmul(cur_c_on_occ_a, cur_c_on_occ_a.T)
                    else:
                        occ_f_ls = 1.0 if cfg.open_shell else 2.0
                        p_occ_a = (y_mat_j.T @ (rho_a_j @ y_mat_j)) / occ_f_ls
                    f_on_a = f_on_a + cfg.lvl_shift_en * (eye_m - p_occ_a)
                    if cfg.open_shell and f_on_b is not None:
                        if cur_c_on_occ_b is not None:
                            p_occ_b = jnp.matmul(cur_c_on_occ_b, cur_c_on_occ_b.T)
                        else:
                            p_occ_b = y_mat_j.T @ (rho_b_j @ y_mat_j)
                        f_on_b = f_on_b + cfg.lvl_shift_en * (eye_m - p_occ_b)

                if sync_sections:
                    sync_jax((f_on_a, f_on_b))
                tmr.pause("SCF acceleration")
                rec.accel_extrap_s = time.perf_counter() - t_ext0

                # 6. Diagonalization (`SCF - Fock Diagonalization (sum)`): CPU LAPACK `dsyevd` for `M < 450`, adaptive FP32->FP64 GPU `eigh` for `M >= 450`
                t_diag0 = time.perf_counter()
                tmr.start("SCF - Fock Diagonalization (sum)")
                if use_cpu_eigh:
                    ea_cpu, ca_cpu = _diag_fock_on_cpu(np.asarray(f_on_a))
                    eorbs_a_j = jnp.asarray(ea_cpu, dtype=jnp.float64)
                    c_on_a = jnp.asarray(ca_cpu, dtype=jnp.float64)
                    if cfg.open_shell:
                        assert f_on_b is not None
                        eb_cpu, cb_cpu = _diag_fock_on_cpu(np.asarray(f_on_b))
                        eorbs_b_j = jnp.asarray(eb_cpu, dtype=jnp.float64)
                        c_on_b = jnp.asarray(cb_cpu, dtype=jnp.float64)
                    else:
                        c_on_b = None
                else:
                    if (not f64_eigh_latched) and fine_xc_latched and (
                        (conver_method != 1 and diis_error < 1.5e-3)
                        or (conver_method == 1 and rho_diff < 5.0e-4)
                        or (niter >= 60)
                        or (nmax_cur > 10 and niter >= nmax_cur - 4)
                    ):
                        f64_eigh_latched = True
                    if cfg.open_shell:
                        assert f_on_b is not None
                        if f64_eigh_latched and m_on >= 1500 and (0 < nco < m_on) and (0 < nco_b < m_on):
                            from .tc_linalg import tc_eigh_occupied_f64_gpu

                            ea_p, ca_p, ra_p = tc_eigh_occupied_f64_gpu(f_on_a, nco)
                            eb_p, cb_p, rb_p = tc_eigh_occupied_f64_gpu(f_on_b, nco_b)
                            if max(float(ra_p), float(rb_p)) < 1.0e-8:
                                eorbs_a_j, c_on_a, eorbs_b_j, c_on_b = ea_p, ca_p, eb_p, cb_p
                            else:
                                eorbs_a_j, c_on_a, eorbs_b_j, c_on_b = _diag_fock_open_gpu(f_on_a, f_on_b)
                        else:
                            diag_open_fn = _diag_fock_open_gpu if f64_eigh_latched else _diag_fock_open_gpu_f32
                            eorbs_a_j, c_on_a, eorbs_b_j, c_on_b = diag_open_fn(f_on_a, f_on_b)
                    else:
                        if f64_eigh_latched and m_on >= 1500 and (0 < nco < m_on):
                            from .tc_linalg import tc_eigh_occupied_f64_gpu

                            ea_p, ca_p, ra_p = tc_eigh_occupied_f64_gpu(f_on_a, nco)
                            if float(ra_p) < 1.0e-8:
                                eorbs_a_j, c_on_a = ea_p, ca_p
                            else:
                                eorbs_a_j, c_on_a = _diag_fock_on_gpu(f_on_a)
                        else:
                            diag_fn = _diag_fock_on_gpu if f64_eigh_latched else _diag_fock_on_gpu_f32
                            eorbs_a_j, c_on_a = diag_fn(f_on_a)
                        c_on_b = None
                if ls_applied:
                    eorbs_a_j = eorbs_a_j.at[nco:].add(-cfg.lvl_shift_en)
                    if cfg.open_shell and eorbs_b_j is not None:
                        eorbs_b_j = eorbs_b_j.at[nco_b:].add(-cfg.lvl_shift_en)
                last_c_on_a = c_on_a
                last_c_on_b = c_on_b
                if sync_sections:
                    sync_jax((c_on_a, c_on_b))
                tmr.pause("SCF - Fock Diagonalization (sum)")
                rec.diag_s = time.perf_counter() - t_diag0

            # 7. Fused occupied-only MOC + Density + Pack + `rho_diff` (+ `hl_gap`)
            t_dens0 = time.perf_counter()
            tmr.start("Density build")
            if not cfg.open_shell:
                next_c_on_occ_a, next_mo_occ_a, rho_a_new_j, p_tot_new_j, stats_j = _post_diag_closed_gpu(
                    x_mat_j, c_on_a, eorbs_a_j, p_tot_j, iu_j, ju_j, nco, 2.0,
                    use_f32=(not use_cpu_eigh) and (not f64_eigh_latched),
                )
                next_c_on_occ_b = None
                rho_b_new_j = None
                next_mo_occ_b = None
            else:
                assert c_on_b is not None and eorbs_b_j is not None
                (
                    next_c_on_occ_a,
                    next_c_on_occ_b,
                    next_mo_occ_a,
                    next_mo_occ_b,
                    rho_a_new_j,
                    rho_b_new_j,
                    p_tot_new_j,
                    stats_j,
                ) = _post_diag_open_gpu(
                    x_mat_j, c_on_a, c_on_b, eorbs_a_j, eorbs_b_j, p_tot_j, iu_j, ju_j, nco, nco_b,
                    use_f32=(not use_cpu_eigh) and (not f64_eigh_latched),
                )

            stats_np = np.asarray(stats_j, dtype=np.float64)
            rho_diff = float(stats_np[0])
            if cfg.level_shift:
                hl_gap = float(stats_np[1])
            tmr.pause("Density build")
            rec.dens_s = time.perf_counter() - t_dens0

            t_chk0 = time.perf_counter()
            tmr.start("Rho update & check")
            tmr.start("Rho linear search")
            if rho_ls_mode > 1 and niter > 10:
                ep_np = np.asarray(
                    _coulomb_e1_e2_endpoints_gpu(coulomb, p_tot_j, p_tot_new_j, h_tot_j),
                    dtype=np.float64,
                )
                e1_0, de1, e2_0, de2_lin, de2_quad = (
                    float(ep_np[0]), float(ep_np[1]), float(ep_np[2]), float(ep_np[3]), float(ep_np[4])
                )

                def _e12_nuc_at_lambda(
                    lam: float | np.ndarray,
                    *,
                    _e1_0=e1_0,
                    _e2_0=e2_0,
                    _de1=de1,
                    _de2_lin=de2_lin,
                    _de2_quad=de2_quad,
                ):
                    return (_e1_0 + _e2_0 + enuc + ens) + lam * (_de1 + _de2_lin) + (lam * lam) * _de2_quad

                if not cfg.open_shell:
                    xc_ls_prep = prepare_xc_line_search_closed(xc_cache_scf, rho_a_j, rho_a_new_j)
                else:
                    assert rho_b_j is not None and rho_b_new_j is not None
                    xc_ls_prep = prepare_xc_line_search_open(
                        xc_cache_scf, rho_a_j, rho_b_j, rho_a_new_j, rho_b_new_j
                    )

                def _full_energy_at_lambda(
                    lam: float,
                    *,
                    _rho_a_j=rho_a_j,
                    _rho_a_new_j=rho_a_new_j,
                    _rho_b_j=rho_b_j,
                    _rho_b_new_j=rho_b_new_j,
                ) -> float:
                    if not cfg.open_shell:
                        ra_l = (1.0 - lam) * _rho_a_j + lam * _rho_a_new_j
                        exc_l, _ = evaluate_xc_closed(xc_cache_scf, ra_l, need_fock=False, need_energy=True)
                        ehfx_l, _ = _eval_hf_exchange_closed_gpu(cfg, exch_full_fit, exch_lr_fit, ra_l, None)
                        edftu_l = float(eval_dftu_closed_gpu(hubbard_u_spec, ra_l)[0]) if hubbard_u_spec is not None else 0.0
                    else:
                        assert _rho_b_j is not None and _rho_b_new_j is not None
                        ra_l = (1.0 - lam) * _rho_a_j + lam * _rho_a_new_j
                        rb_l = (1.0 - lam) * _rho_b_j + lam * _rho_b_new_j
                        exc_l, _, _ = evaluate_xc_open(xc_cache_scf, ra_l, rb_l, need_fock=False, need_energy=True)
                        ehfx_l, _, _ = _eval_hf_exchange_open_gpu(cfg, exch_full_fit, exch_lr_fit, ra_l, rb_l, None, None)
                        edftu_l = float(eval_dftu_open_gpu(hubbard_u_spec, ra_l, rb_l)[0]) if hubbard_u_spec is not None else 0.0
                    epcm_l = 0.0
                    if pcm_cavity is not None:
                        from .solvation import eval_pcm_scf

                        rt_l_np = np.asarray(ra_l, dtype=np.float64) if not cfg.open_shell else (
                            np.asarray(ra_l, dtype=np.float64) + np.asarray(rb_l, dtype=np.float64)
                        )
                        epcm_l, _, _ = eval_pcm_scf(pcm_cavity, rt_l_np, need_fock=False)
                    epol_l = 0.0
                    if polarizable_mm is not None:
                        from .polarizable_mm import eval_polarizable_mm_scf

                        rt_l_np = np.asarray(ra_l, dtype=np.float64) if not cfg.open_shell else (
                            np.asarray(ra_l, dtype=np.float64) + np.asarray(rb_l, dtype=np.float64)
                        )
                        epol_l, _, _ = eval_polarizable_mm_scf(polarizable_mm, rt_l_np, need_fock=False)
                    return float(_e12_nuc_at_lambda(lam)) + float(exc_l) + float(ehfx_l) + edftu_l + float(epcm_l) + float(epol_l)

                just_latched_ls_f64 = (not ls_f64_latched) and (rho_diff < 1.0e-4)
                if just_latched_ls_f64:
                    ls_f64_latched = True

                def _full_energies_at_lambdas(
                    lams_np: np.ndarray,
                    *,
                    _xc_ls_prep=xc_ls_prep,
                    _ls_f64_latched=ls_f64_latched,
                ) -> np.ndarray:
                    if _xc_ls_prep is not None and (not has_hf_exch) and (not has_dftu) and (not has_pcm) and (not has_pol_mm):
                        lams_j = jnp.asarray(lams_np, dtype=jnp.float64)
                        exc_vec = eval_xc_line_search_prepared(_xc_ls_prep, lams_j, use_f64=_ls_f64_latched)
                        return _e12_nuc_at_lambda(lams_np) + np.asarray(exc_vec, dtype=np.float64)
                    return np.array([_full_energy_at_lambda(float(lv)) for lv in lams_np], dtype=np.float64)

                if ls_first_call:
                    ls_pstepsize = 1.0
                    ls_first_call = False
                e01 = _full_energies_at_lambdas(np.array([0.0, 1.0], dtype=np.float64))
                ls_elast = float(e01[0])
                e_lam1 = float(e01[1])

                if ls_elast < e_lam1:
                    n_cycles = 0
                    best_lam = 1.0
                    while True:
                        n_cycles += 1
                        lams_grid = ls_pstepsize * (np.arange(11, dtype=np.float64) / 10.0)
                        e_grid = _full_energies_at_lambdas(lams_grid)
                        b_idx = _parabolic_line_search_11(e_grid)
                        best_lam = b_idx * ls_pstepsize / 10.0
                        if 0.2 * ls_pstepsize < best_lam < 0.8 * ls_pstepsize:
                            break
                        if best_lam <= 0.2 * ls_pstepsize:
                            ls_pstepsize *= 0.2
                        else:
                            ls_pstepsize = min(1.0, ls_pstepsize * 1.5)
                        if n_cycles > 5:
                            break
                    ls_elast = float(_full_energies_at_lambdas(np.array([best_lam], dtype=np.float64))[0])
                else:
                    best_lam = 1.0
                    ls_elast = e_lam1

                e_iter = ls_elast
                rho_a_new_j = (1.0 - best_lam) * rho_a_j + best_lam * rho_a_new_j
                if cfg.open_shell and rho_b_j is not None and rho_b_new_j is not None:
                    rho_b_new_j = (1.0 - best_lam) * rho_b_j + best_lam * rho_b_new_j
                if best_lam == 0.0:
                    next_mo_occ_a = cur_mo_occ_a
                    next_mo_occ_b = cur_mo_occ_b
                    next_c_on_occ_a = cur_c_on_occ_a
                    next_c_on_occ_b = cur_c_on_occ_b
                elif best_lam != 1.0:
                    next_mo_occ_a = None
                    next_mo_occ_b = None
                    next_c_on_occ_a = None
                    next_c_on_occ_b = None
                rho_tot_new_j = rho_a_new_j if not cfg.open_shell else (rho_a_new_j + rho_b_new_j)
                p_tot_new_j, rho_diff_j = _pack_density_and_diff_gpu(rho_tot_new_j, p_tot_j, iu_j, ju_j)
                rho_diff = float(rho_diff_j)
            tmr.pause("Rho linear search")

            e_diff = abs(e_iter - evieja)

            if fine_xc_latched and cosx_fine_latched and (not gdm_step_rejected) and (e_diff < cfg.etold):
                if conver_method == 1 or rho_ls_mode > 1:
                    converged = rho_diff < cfg.told
                elif gdm_active:
                    tight_ok = (rho_diff < cfg.told) and (diis_error < 1.0e-4)
                    noise_robust_ok = (
                        (diis_error < 6.0e-5)
                        and (rho_diff < 5.0 * cfg.told)
                        and (e_diff < 5.0e-6)
                    )
                    converged = tight_ok or noise_robust_ok
                else:
                    tight_ok = (rho_diff < cfg.told) and (diis_error < 1.0e-4)
                    noise_robust_ok = (
                        (diis_error < 1.0e-4)
                        and (rho_diff < 5.0 * cfg.told)
                        and (e_diff < 5.0e-6)
                    )
                    converged = tight_ok or noise_robust_ok

            p_tot_j = p_tot_new_j
            rho_a_j = rho_a_new_j
            if cfg.open_shell:
                rho_b_j = rho_b_new_j
            cur_mo_occ_a = next_mo_occ_a
            cur_mo_occ_b = next_mo_occ_b
            cur_c_on_occ_a = next_c_on_occ_a
            cur_c_on_occ_b = next_c_on_occ_b
            evieja = e_iter
            tmr.pause("Rho update & check")
            rec.rho_check_s = time.perf_counter() - t_chk0

            rec.total_s = time.perf_counter() - t_iter0
            rec.rest_s = max(
                0.0,
                rec.total_s - rec.fock_s - rec.build_s - rec.accel_setup_s - rec.diag_s,
            )
            tmr.iter_records.append(rec)

            step_entry = SCFStepLog(
                step=niter,
                energy_iter=e_iter,
                rho_diff=rho_diff,
                e_diff=e_diff,
                diis_max_a=diis_max_a,
                diis_avg_a=diis_avg_a,
                diis_max_b=diis_max_b,
                diis_avg_b=diis_avg_b,
                iter_timing=rec,
            )
            history.append(step_entry)
            if step_callback is not None:
                step_callback(step_entry)

            # Coarse-to-fine multi-grid XC handoff + convergence tail polish
            if not converged:
                if (not fine_xc_latched) and (
                    ((not gdm_active) and (
                        (rho_diff < 3.0e-5 and diis_error < 4.0e-4)
                        or (niter >= 14 and diis_error < 2.0e-3)
                    ))
                    or (gdm_active and diis_error < 2.5e-3)
                    or (nmax_cur >= 8 and niter >= nmax_cur - 3)
                ):
                    tmr.start("Exchange-correlation grid setup")
                    del xc_cache_scf, scf_groups
                    gc.collect()
                    use_f32_fine = cfg.told >= 1.0e-7
                    scf_groups = build_dft_grid(
                        geom.iz,
                        geom.rqm,
                        ao_basis,
                        igrid=cfg.igrid2,
                        little_cube_size=cfg.little_cube_size,
                        sphere_radius=cfg.sphere_radius,
                        max_function_exponent=cfg.max_function_exponent,
                        min_points_per_cube=cfg.min_points_per_cube,
                        assign_all_functions=cfg.assign_all_functions,
                        remove_zero_weights=cfg.remove_zero_weights,
                        gpu_float32_becke=use_f32_fine,
                    )
                    xc_cache_scf = build_xc_cache(
                        scf_groups,
                        ao_basis,
                        geom.rqm,
                        iexch=cfg.iexch,
                        normalize=cfg.norm,
                        use_float32=use_f32_fine,
                        omega_rs=cfg.omega_rs,
                        hf_alpha=cfg.hf_alpha,
                        hf_beta=cfg.hf_beta,
                    )
                    tmr.pause("Exchange-correlation grid setup", sync_after=xc_cache_scf.sync_tensors())
                    # Unified fine handoff: switch XC grid, COSX GridX2, FP64 eigh, and FP64 direct-3c together once!
                    fine_xc_latched = True
                    cosx_fine_latched = True
                    f64_eigh_latched = True
                    f64_direct_latched = True
                    f64_xc_latched = xc_cache_scf.dtype == jnp.float64
                    j_inc_state = None
                    j_inc_age = 0
                    k_inc_full_state = None
                    k_inc_lr_state = None
                    k_inc_age = 0
                    slot_order.clear()
                    energy_hist.clear()
                    emat_win = np.zeros((0, 0), dtype=np.float64)
                    has_damped = False
                    diis_best_err = 1.0e10
                    diis_stall_count = 0
                    best_tail_diis = 1.0e10
                    xc_stall_iters = 0
                    if gdm_active:
                        gdm_s_hist.clear()
                        gdm_y_hist.clear()
                        gdm_rho_hist.clear()
                        gdm_prev_g = None
                        gdm_prev_step = None
                        gdm_best_state = None
                        gdm_best_e = 1.0e30
                        gdm_reject_streak = 0
                elif ((not f64_direct_latched) or (not cosx_fine_latched)) and fine_xc_latched and (
                    (rho_diff < 5.0e-5)
                    or (f64_eigh_latched and diis_error < 2.0e-3)
                    or (niter >= 35)
                ):
                    f64_direct_latched = True
                    cosx_fine_latched = True
                    f64_eigh_latched = True
                    j_inc_state = None
                    j_inc_age = 0
                    k_inc_full_state = None
                    k_inc_lr_state = None
                    k_inc_age = 0
                    slot_order.clear()
                    energy_hist.clear()
                    emat_win = np.zeros((0, 0), dtype=np.float64)
                    has_damped = False
                    diis_best_err = 1.0e10
                    diis_stall_count = 0
                    best_tail_diis = 1.0e10
                    xc_stall_iters = 0
                elif (
                    f64_eigh_latched
                    and f64_direct_latched
                    and (not f64_xc_latched)
                    and (conver_method != 1)
                    and (rho_ls_mode <= 1)
                    and (rho_diff < 5.0e-6)
                    and ((6.0e-5 if gdm_active else 1.0e-4) <= diis_error < 4.0e-4)
                ):
                    if diis_error < 0.85 * best_tail_diis:
                        best_tail_diis = diis_error
                        xc_stall_iters = 0
                    else:
                        xc_stall_iters += 1
                    if xc_stall_iters >= 8:
                        if scf_groups is not None:
                            xc_cache_scf = build_xc_cache(
                                scf_groups,
                                ao_basis,
                                geom.rqm,
                                iexch=cfg.iexch,
                                normalize=cfg.norm,
                                use_float32=False,
                                omega_rs=cfg.omega_rs,
                                hf_alpha=cfg.hf_alpha,
                                hf_beta=cfg.hf_beta,
                            )
                        else:
                            xc_cache_scf = build_flat_gpu_xc_cache(
                                geom.iz,
                                geom.rqm,
                                ao_basis,
                                igrid=cfg.igrid2,
                                max_function_exponent=cfg.max_function_exponent,
                                iexch=cfg.iexch,
                                normalize=cfg.norm,
                                use_float32=False,
                                omega_rs=cfg.omega_rs,
                                hf_alpha=cfg.hf_alpha,
                                hf_beta=cfg.hf_beta,
                            )
                        f64_xc_latched = True
                        slot_order.clear()
                        energy_hist.clear()
                        emat_win = np.zeros((0, 0), dtype=np.float64)
                        has_damped = False
                        if gdm_active:
                            gdm_s_hist.clear()
                            gdm_y_hist.clear()
                            gdm_rho_hist.clear()
                            gdm_prev_g = None
                            gdm_prev_step = None
                            gdm_best_state = None
                            gdm_best_e = 1.0e30
                            gdm_reject_streak = 0

            if (not converged) and (rho_ls_mode == 1) and (niter == nmax_cur):
                if ls_switch_callback is not None:
                    ls_switch_callback(nmax_cur)
                rho_ls_mode = 3
                nmax_cur = 2 * nmax_cur
                f64_eigh_latched = True
                f64_direct_latched = True

            tmr.pause("Iteration")

        if gdm_active and gdm_last_fon_a is not None:
            # Final canonical diagonalization so `eorbs` and `mo` match exact canonical Kohn-Sham orbitals!
            if cfg.open_shell and gdm_last_fon_b is not None:
                eorbs_a_j, last_c_on_a, eorbs_b_j, last_c_on_b = _diag_fock_open_gpu(gdm_last_fon_a, gdm_last_fon_b)
            else:
                eorbs_a_j, last_c_on_a = _diag_fock_on_gpu(gdm_last_fon_a)

        if last_c_on_a is not None:
            mo_a_j = _moc_basechange_gpu(x_mat_j, last_c_on_a)
            if cfg.open_shell and last_c_on_b is not None:
                mo_b_j = _moc_basechange_gpu(x_mat_j, last_c_on_b)

        eorbs_a_np = np.asarray(eorbs_a_j)
        eorbs_b_np = np.asarray(eorbs_b_j) if eorbs_b_j is not None else None
        mo_a_np = np.asarray(mo_a_j)
        mo_b_np = np.asarray(mo_b_j) if mo_b_j is not None else None
        rho_a_np = np.asarray(rho_a_j)
        rho_b_np = np.asarray(rho_b_j) if rho_b_j is not None else None
        p_tot_np = np.asarray(p_tot_j)

    # --- Post-SCF Final Energy Evaluation (`Finalize SCF`, `SCF.f90:891-984`) ---
    if not converged and niter > cfg.nmax:
        niter -= 1

    tmr.start("Finalize SCF")
    tmr.start("Exchange-correlation energy")
    use_f32_final = (not cfg.exact_xc_grid_grad) and (cfg.told >= 1.0e-7)
    if fine_xc_latched and cfg.igrid == cfg.igrid2 and (xc_cache_scf.dtype == jnp.float32) == use_f32_final:
        final_groups = scf_groups
        xc_cache_final = xc_cache_scf
    elif prefer_gpu_3c and can_use_flat_gpu_xc_cache(
        geom.iz,
        ao_basis,
        cfg.igrid,
        use_f32_final,
        exact_xc_grid_grad=cfg.exact_xc_grid_grad,
    ):
        del xc_cache_scf, scf_groups
        gc.collect()
        final_groups = None
        xc_cache_final = build_flat_gpu_xc_cache(
            geom.iz,
            geom.rqm,
            ao_basis,
            igrid=cfg.igrid,
            max_function_exponent=cfg.max_function_exponent,
            iexch=cfg.iexch,
            normalize=cfg.norm,
            use_float32=use_f32_final,
            omega_rs=cfg.omega_rs,
            hf_alpha=cfg.hf_alpha,
            hf_beta=cfg.hf_beta,
        )
        scf_groups = final_groups
        xc_cache_scf = xc_cache_final
    else:
        del xc_cache_scf, scf_groups
        gc.collect()
        final_groups = build_dft_grid(
            geom.iz,
            geom.rqm,
            ao_basis,
            igrid=cfg.igrid,
            little_cube_size=cfg.little_cube_size,
            sphere_radius=cfg.sphere_radius,
            max_function_exponent=cfg.max_function_exponent,
            min_points_per_cube=cfg.min_points_per_cube,
            assign_all_functions=cfg.assign_all_functions,
            remove_zero_weights=cfg.remove_zero_weights,
            gpu_float32_becke=use_f32_final,
        )
        xc_cache_final = build_xc_cache(
            final_groups,
            ao_basis,
            geom.rqm,
            iexch=cfg.iexch,
            normalize=cfg.norm,
            use_float32=use_f32_final,
            omega_rs=cfg.omega_rs,
            hf_alpha=cfg.hf_alpha,
            hf_beta=cfg.hf_beta,
        )
        scf_groups = final_groups
        xc_cache_scf = xc_cache_final

    if not cfg.open_shell:
        exc_final_j, _ = evaluate_xc_closed(
            xc_cache_final, rho_a_j, need_fock=False, need_energy=True, mo_occ=cur_mo_occ_a
        )
        ehfx_final_j, _ = _eval_hf_exchange_closed_gpu(
            cfg, exch_full_fit, exch_lr_fit, rho_a_j, cur_mo_occ_a,
            cosx_use_coarse=False,
            cosx_inc_full=k_inc_full_state if (not use_cpu_linalg and cosx_fine_latched) else None,
            cosx_inc_lr=k_inc_lr_state if (not use_cpu_linalg and cosx_fine_latched) else None,
        )
    else:
        assert rho_b_j is not None
        exc_final_j, _, _ = evaluate_xc_open(
            xc_cache_final,
            rho_a_j,
            rho_b_j,
            need_fock=False,
            need_energy=True,
            mo_occ_a=cur_mo_occ_a,
            mo_occ_b=cur_mo_occ_b,
        )
        ehfx_final_j, _, _ = _eval_hf_exchange_open_gpu(
            cfg, exch_full_fit, exch_lr_fit, rho_a_j, rho_b_j, cur_mo_occ_a, cur_mo_occ_b,
            cosx_use_coarse=False,
            cosx_inc_full=k_inc_full_state if (not use_cpu_linalg and cosx_fine_latched) else None,
            cosx_inc_lr=k_inc_lr_state if (not use_cpu_linalg and cosx_fine_latched) else None,
        )
    e_xc_final = float(exc_final_j)
    e_hfx_final = float(ehfx_final_j)
    tmr.pause("Exchange-correlation energy")

    e_dftd3 = 0.0
    if cfg.dftd3:
        from .dftd3 import compute_dftd3

        tmr.start("DFTD3 Energy")
        iz_d3 = geom.iz_orig if geom.iz_orig is not None else geom.iz
        e_dftd3, _ = compute_dftd3(iz_d3, geom.rqm, need_grad=False)
        tmr.pause("DFTD3 Energy")

    e_dftu_final = 0.0
    if hubbard_u_spec is not None:
        if not cfg.open_shell:
            e_dftu_final, _ = eval_dftu_closed(hubbard_u_spec, rho_a_np)
        else:
            assert rho_b_np is not None
            e_dftu_final, _, _ = eval_dftu_open(hubbard_u_spec, rho_a_np, rho_b_np)

    e_pcm_final = 0.0
    pcm_charges_final: np.ndarray | None = None
    if pcm_cavity is not None:
        from .solvation import eval_pcm_scf

        rho_tot_fin = rho_a_np if rho_b_np is None else (rho_a_np + rho_b_np)
        e_pcm_final, _, pcm_charges_final = eval_pcm_scf(pcm_cavity, rho_tot_fin, need_fock=False)

    e_pol_final = 0.0
    mm_dipoles_final: np.ndarray | None = None
    if polarizable_mm is not None:
        from .polarizable_mm import eval_polarizable_mm_scf

        rho_tot_fin = rho_a_np if rho_b_np is None else (rho_a_np + rho_b_np)
        e_pol_final, _, mm_dipoles_final = eval_polarizable_mm_scf(polarizable_mm, rho_tot_fin, need_fock=False)

    e2_final_j, _ = solve_coulomb_ri_j(coulomb, p_tot_j, h_tot_j, energy_only=True)
    e2_final = float(e2_final_j)
    e1_tot = float(np.dot(p_tot_np, h_tot_packed))
    e1_gas = float(np.dot(p_tot_np, h_gas_packed))
    e_ecp = float(np.dot(p_tot_np, v_ecp_packed)) if v_ecp_packed is not None else 0.0
    e_qmmm_elec = e1_tot - e1_gas
    total_energy = e1_tot + e2_final + enuc + ens + e_xc_final + e_hfx_final + e_dftu_final + e_pcm_final + e_pol_final + e_dftd3

    lowdin_charges = None
    lowdin_spins = None
    s2_val = 0.0
    s2_ideal = 0.0
    if cfg.open_shell or hubbard_u_spec is not None:
        lowdin_charges, lowdin_spins, s2_val, s2_ideal = compute_lowdin_spin_and_s2(
            ao_basis, geom.iz, s_mat, rho_a_np, rho_b_np
        )

    tmr.pause("Finalize SCF")
    tmr.pause("SCF")

    if movie_writer is not None and movie_writer.movie_nfreq > 0:
        rho_tot_movie = rho_a_np if rho_b_np is None else (rho_a_np + rho_b_np)
        movie_writer.maybe_write(0, geom.iz, geom.rqm, rho_tot_movie)

    if cfg.restart_freq > 0 and (1 % cfg.restart_freq == 0):
        rst_out = Path(cfg.frestart.strip())
        if not rst_out.is_absolute():
            rst_out = workdir_p / rst_out
        write_restart(
            rst_out,
            mo_a=mo_a_np,
            mo_b=mo_b_np,
            rho_a=rho_a_np,
            rho_b=rho_b_np,
            nco=nco,
            nunp=cfg.nunp,
            open_shell=cfg.open_shell,
            indexii=ao_basis.indexii,
            rst_dens=cfg.rst_dens,
        )

    return SCFResult(
        converged=converged,
        n_iterations=niter,
        final_scf_energy=evieja,
        total_energy=total_energy,
        e_one_electron=e1_gas - e_ecp,
        e_coulomb=e2_final,
        e_nuclear=enuc,
        e_xc=e_xc_final,
        e_qmmm_nuc=ens,
        e_qmmm_elec=e_qmmm_elec,
        nco=nco,
        nco_b=nco_b,
        eorbs_a=eorbs_a_np,
        eorbs_b=eorbs_b_np,
        mo_a=mo_a_np,
        mo_b=mo_b_np,
        rho_a=rho_a_np,
        rho_b=rho_b_np,
        history=history,
        timer=tmr,
        s_mat=s_mat,
        coulomb=coulomb,
        xc_cache_final=xc_cache_final,
        e_ecp=e_ecp,
        e_dftd3=e_dftd3,
        e_hf_exchange=e_hfx_final,
        e_dftu=e_dftu_final,
        e_pcm=e_pcm_final,
        e_pol_mm=e_pol_final,
        s_squared=s2_val,
        s_squared_ideal=s2_ideal,
        lowdin_charges=lowdin_charges,
        lowdin_spins=lowdin_spins,
        hubbard_u_spec=hubbard_u_spec,
        pcm_cavity=pcm_cavity,
        pcm_charges=pcm_charges_final,
        polarizable_mm=polarizable_mm,
        mm_dipoles=mm_dipoles_final,
        dft_groups_scf=scf_groups,
        dft_groups_final=final_groups,
        exch_lr_fit=exch_lr_fit,
        exch_full_fit=exch_full_fit,
    )
