"""Hybrid CPU/GPU McMurchie-Davidson 1e, 2c-2e, and 3c-2e Cartesian Gaussian integrals.

Architecture for optimal CPU + GPU utilization:
  1. Vectorized C/NumPy Hermite engine (`hermite_e_1d_np`, `hermite_r_3d_np`) evaluates
     1e (`S, T, dipole`), 2c (`G_kl`), and small/medium `V_nuc` / `3c` batches directly in
     host L2/L3 cache in 1-60 ms with ZERO XLA kernel deserialization overhead.
  2. Unified single-kernel GPU Hermite multipole solver (`_sum_point_charges_hermite_gpu`)
     evaluates QM nuclear & large QM/MM point-charge potentials (`N_sol = 2,954+`) across
     all `(s, p, d)` shell pairs in ONE compiled XLA kernel instead of 12 per-`(l_a, l_b)` kernels.
  3. Unified GPU 3-center RI-J solver (`solve_coulomb_ri_j`) + batched GPU 3c precalculator
     for large biomolecular systems (`02_Fe3H2O6`, `03_fosfatoQMMM`, `13_Heme`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular as sp_solve_triangular

from .basis import BasisSetData, cartesian_axial_scale
from .boys import boys_all, boys_all_np
from .constants import ANG_DEG, CARTESIAN_POWERS, PI, PI32, PI5
from .restart import pack_lower_operator
from .timers import HierarchicalTimer


# Ordered list of all 35 (t, u, v) Hermite multipole tuples for t + u + v <= 4
TUV_LIST_L4: tuple[tuple[int, int, int], ...] = tuple(
    (t, u, tot - t - u)
    for tot in range(5)
    for t in range(tot + 1)
    for u in range(tot - t + 1)
)
TUV_INDEX_L4: dict[tuple[int, int, int], int] = {tuv: idx for idx, tuv in enumerate(TUV_LIST_L4)}


GPU_COULOMB_VRAM_BUDGET: int = 2_000_000_000        # 2.0 GiB cap for dense (Md, N) 3c tensors
GPU_DIRECT_BUCKET_VRAM_BUDGET: int = 512 * 1024 * 1024  # 512 MiB cap for GPU-resident direct 3c pair buckets


@dataclass(eq=False)
class DirectCoulomb3cData:
    """Memory-bounded matrix-free mixed-precision 3-center RI-J data for large molecules (`cool_d + cool_s > 2 GiB`)."""

    normalize: bool
    has_s: bool
    has_p: bool
    has_d: bool
    sp_s: bool
    sp_p: bool
    sp_d: bool
    n_sh_s: int
    n_sh_p: int
    n_sh_d: int
    rc_s: jax.Array
    g_s: jax.Array
    cc_s: jax.Array
    psh_s: jax.Array
    rc_p: jax.Array
    g_p: jax.Array
    cc_p: jax.Array
    psh_p: jax.Array
    rc_d: jax.Array
    g_d: jax.Array
    cc_d: jax.Array
    psh_d: jax.Array
    # Each entry: (l_ab_max, work_dtype, on_gpu, [(p_pos_ch, p_exp_ch, e_ab_ch, kk_ch), ...])
    buckets: tuple[tuple[int, jnp.dtype, bool, tuple[tuple[np.ndarray | jax.Array, ...], ...]], ...]
    # Native CUDA direct-3c flat arrays (52 B/pair, 100% GPU-resident, zero e_ab host RAM!)
    cuda_rqm: jax.Array | None = None
    cuda_aux: tuple[jax.Array, ...] | None = None
    cuda_tight_pairs: tuple[jax.Array, ...] | None = None
    cuda_loose_pairs: tuple[jax.Array, ...] | None = None

    @property
    def has_tight_f64(self) -> bool:
        return (self.cuda_tight_pairs is not None) or any(b[1] == jnp.float64 for b in self.buckets)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["g_mat", "g_inv", "kkind_d", "cool_d", "kkind_s", "cool_s"],
    meta_fields=["m", "md", "direct", "use_cholesky_g", "g_cho_cpu", "is_dense_ordered"],
)
@dataclass
class CoulombFitData:
    """Precomputed 2-center metric and transposed `(Md, N)` mixed-precision 3-center RI-J tensors on GPU."""

    m: int
    md: int
    g_mat: jax.Array       # (Md, Md) float64 2-center metric G (or Cholesky factor L when use_cholesky_g=True)
    g_inv: jax.Array       # (Md, Md) float64 Cholesky inverse G^-1 (or (0, 0) when use_cholesky_g=True)
    kkind_d: jax.Array     # (N_tight,) int32 packed lower-tri AO indices for rexp < rmaxs
    cool_d: jax.Array      # (Md, N_tight) float64 near-field 3-center integrals
    kkind_s: jax.Array     # (N_loose,) int32 packed lower-tri AO indices for rmaxs <= rexp < rmax
    cool_s: jax.Array      # (Md, N_loose) float32 far-field 3-center integrals
    direct: DirectCoulomb3cData | None = None
    use_cholesky_g: bool = False
    g_cho_cpu: tuple[np.ndarray, bool] | None = None
    is_dense_ordered: bool = False  # True iff kkind_s is empty and kkind_d == arange(MM) in identity order


def compute_nuclear_repulsion(
    iz: np.ndarray,
    rqm: np.ndarray,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute QM nuclear-nuclear repulsion E_nuc and QM-MM nuclear interaction E_ns."""
    natom = len(iz)
    if natom <= 1:
        enuc = 0.0
    else:
        diff = rqm[:, None, :] - rqm[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        iu, ju = np.triu_indices(natom, k=1)
        enuc = float(np.sum((iz[iu].astype(np.float64) * iz[ju].astype(np.float64)) / dist[iu, ju]))

    ens = 0.0
    if rmm is not None and pc_mm is not None and len(pc_mm) > 0:
        mm_chunk = 4096
        for m0 in range(0, len(pc_mm), mm_chunk):
            m1 = min(m0 + mm_chunk, len(pc_mm))
            diff_mm = rqm[:, None, :] - rmm[None, m0:m1, :]
            dist_mm = np.linalg.norm(diff_mm, axis=-1)
            ens += float(np.sum((iz[:, None].astype(np.float64) * pc_mm[None, m0:m1]) / dist_mm))

    return enuc, ens


def _comp_axial_scales(l_val: int, normalize: bool = True) -> tuple[float, ...]:
    if not normalize or l_val < 2:
        return (1.0,) * ANG_DEG[l_val]
    return tuple(cartesian_axial_scale(p) for p in CARTESIAN_POWERS[l_val])


# ---------------------------------------------------------------------------
# Fast Vectorized CPU C/NumPy Hermite Recurrences (Zero JIT Overhead!)
# ---------------------------------------------------------------------------

def hermite_e_1d_np(
    max_a: int,
    max_b: int,
    pa: np.ndarray,
    pb: np.ndarray,
    inv_2p: np.ndarray,
) -> dict[tuple[int, int, int], np.ndarray]:
    e: dict[tuple[int, int, int], np.ndarray] = {(0, 0, 0): np.ones_like(pa)}
    for i in range(max_a):
        for t in range(i + 2):
            acc: np.ndarray | None = None
            if (i, 0, t - 1) in e:
                acc = inv_2p * e[(i, 0, t - 1)]
            if (i, 0, t) in e:
                term = pa * e[(i, 0, t)]
                acc = term if acc is None else (acc + term)
            if (i, 0, t + 1) in e:
                term = float(t + 1) * e[(i, 0, t + 1)]
                acc = term if acc is None else (acc + term)
            if acc is not None:
                e[(i + 1, 0, t)] = acc

    for j in range(max_b):
        for i in range(max_a + 1):
            for t in range(i + j + 2):
                acc = None
                if (i, j, t - 1) in e:
                    acc = inv_2p * e[(i, j, t - 1)]
                if (i, j, t) in e:
                    term = pb * e[(i, j, t)]
                    acc = term if acc is None else (acc + term)
                if (i, j, t + 1) in e:
                    term = float(t + 1) * e[(i, j, t + 1)]
                    acc = term if acc is None else (acc + term)
                if acc is not None:
                    e[(i, j + 1, t)] = acc
    return e


def hermite_e_single_center_1d_np(max_c: int, inv_2gamma: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    e: dict[tuple[int, int], np.ndarray] = {(0, 0): np.ones_like(inv_2gamma)}
    for k in range(max_c):
        for t in range(k + 2):
            acc: np.ndarray | None = None
            if (k, t - 1) in e:
                acc = inv_2gamma * e[(k, t - 1)]
            if (k, t + 1) in e:
                term = float(t + 1) * e[(k, t + 1)]
                acc = term if acc is None else (acc + term)
            if acc is not None:
                e[(k + 1, t)] = acc
    return e


def hermite_r_3d_np(
    l_max: int,
    p: np.ndarray,
    rx: np.ndarray,
    ry: np.ndarray,
    rz: np.ndarray,
    omega: float = 0.0,
) -> dict[tuple[int, int, int], np.ndarray]:
    if omega > 0.0:
        w2 = omega * omega
        theta = w2 / (w2 + p)
        p_eff = p * theta
        pref0 = np.sqrt(theta)
    else:
        p_eff = p
        pref0 = np.ones_like(p)
    t_arg = p_eff * (rx * rx + ry * ry + rz * rz)
    f_vals = boys_all_np(t_arg, l_max)

    r_table: dict[tuple[int, int, int, int], np.ndarray] = {}
    neg_2p = -2.0 * p_eff
    pow_n = pref0.copy()
    for n in range(l_max + 1):
        r_table[(n, 0, 0, 0)] = pow_n * f_vals[..., n]
        pow_n = pow_n * neg_2p

    for tot in range(1, l_max + 1):
        for n in range(l_max - tot, -1, -1):
            for t in range(tot + 1):
                for u in range(tot - t + 1):
                    v = tot - t - u
                    if t > 0:
                        term = rx * r_table[(n + 1, t - 1, u, v)]
                        if t > 1:
                            term = term + float(t - 1) * r_table[(n + 1, t - 2, u, v)]
                    elif u > 0:
                        term = ry * r_table[(n + 1, 0, u - 1, v)]
                        if u > 1:
                            term = term + float(u - 1) * r_table[(n + 1, 0, u - 2, v)]
                    else:
                        term = rz * r_table[(n + 1, 0, 0, v - 1)]
                        if v > 1:
                            term = term + float(v - 1) * r_table[(n + 1, 0, 0, v - 2)]
                    r_table[(n, t, u, v)] = term

    return {
        (t, u, tot - t - u): r_table[(0, t, u, tot - t - u)]
        for tot in range(l_max + 1)
        for t in range(tot + 1)
        for u in range(tot - t + 1)
    }


# ---------------------------------------------------------------------------
# JAX GPU Hermite Primitives (Single Unified Multipole + 3c GPU Kernels)
# ---------------------------------------------------------------------------

def _add_terms(a: jax.Array | None, b: jax.Array | None) -> jax.Array | None:
    if a is None:
        return b
    if b is None:
        return a
    return a + b


def hermite_e_1d(
    max_a: int,
    max_b: int,
    pa: jax.Array,
    pb: jax.Array,
    inv_2p: jax.Array,
) -> dict[tuple[int, int, int], jax.Array]:
    e: dict[tuple[int, int, int], jax.Array] = {(0, 0, 0): jnp.ones_like(pa)}
    for i in range(max_a):
        for t in range(i + 2):
            val: jax.Array | None = None
            if (i, 0, t - 1) in e:
                val = _add_terms(val, inv_2p * e[(i, 0, t - 1)])
            if (i, 0, t) in e:
                val = _add_terms(val, pa * e[(i, 0, t)])
            if (i, 0, t + 1) in e:
                val = _add_terms(val, float(t + 1) * e[(i, 0, t + 1)])
            if val is not None:
                e[(i + 1, 0, t)] = val

    for j in range(max_b):
        for i in range(max_a + 1):
            for t in range(i + j + 2):
                val = None
                if (i, j, t - 1) in e:
                    val = _add_terms(val, inv_2p * e[(i, j, t - 1)])
                if (i, j, t) in e:
                    val = _add_terms(val, pb * e[(i, j, t)])
                if (i, j, t + 1) in e:
                    val = _add_terms(val, float(t + 1) * e[(i, j, t + 1)])
                if val is not None:
                    e[(i, j + 1, t)] = val
    return e


def hermite_e_single_center_1d(max_c: int, inv_2gamma: jax.Array) -> dict[tuple[int, int], jax.Array]:
    e: dict[tuple[int, int], jax.Array] = {(0, 0): jnp.ones_like(inv_2gamma)}
    for k in range(max_c):
        for t in range(k + 2):
            val: jax.Array | None = None
            if (k, t - 1) in e:
                val = _add_terms(val, inv_2gamma * e[(k, t - 1)])
            if (k, t + 1) in e:
                val = _add_terms(val, float(t + 1) * e[(k, t + 1)])
            if val is not None:
                e[(k + 1, t)] = val
    return e


def hermite_r_3d(
    l_max: int,
    p: jax.Array,
    rx: jax.Array,
    ry: jax.Array,
    rz: jax.Array,
    omega: float = 0.0,
) -> dict[tuple[int, int, int], jax.Array]:
    if omega > 0.0:
        w2 = jnp.asarray(omega * omega, dtype=p.dtype)
        theta = w2 / (w2 + p)
        p_eff = p * theta
        pref0 = jnp.sqrt(theta)
    else:
        p_eff = p
        pref0 = jnp.ones_like(p)
    t_arg = p_eff * (rx * rx + ry * ry + rz * rz)
    f_vals = boys_all(t_arg, l_max)

    r_table: dict[tuple[int, int, int, int], jax.Array] = {}
    neg_2p = jnp.asarray(-2.0, dtype=p.dtype) * p_eff
    pow_n = pref0
    for n in range(l_max + 1):
        r_table[(n, 0, 0, 0)] = pow_n * f_vals[..., n]
        pow_n = pow_n * neg_2p

    for tot in range(1, l_max + 1):
        for n in range(l_max - tot, -1, -1):
            for t in range(tot + 1):
                for u in range(tot - t + 1):
                    v = tot - t - u
                    if t > 0:
                        term = rx * r_table[(n + 1, t - 1, u, v)]
                        if t > 1:
                            term = term + float(t - 1) * r_table[(n + 1, t - 2, u, v)]
                    elif u > 0:
                        term = ry * r_table[(n + 1, 0, u - 1, v)]
                        if u > 1:
                            term = term + float(u - 1) * r_table[(n + 1, 0, u - 2, v)]
                    else:
                        term = rz * r_table[(n + 1, 0, 0, v - 1)]
                        if v > 1:
                            term = term + float(v - 1) * r_table[(n + 1, 0, 0, v - 2)]
                    r_table[(n, t, u, v)] = term

    return {
        (t, u, tot - t - u): r_table[(0, t, u, tot - t - u)]
        for tot in range(l_max + 1)
        for t in range(tot + 1)
        for u in range(tot - t + 1)
    }


@partial(jax.jit, static_argnames=("l_ab_max",))
def _sum_point_charges_hermite_gpu(
    l_ab_max: int,
    p_pos: jax.Array,    # (B, 3) float64
    p_exp: jax.Array,    # (B,) float64
    rc: jax.Array,       # (N_c, 3) float64
    charges: jax.Array,  # (N_c,) float64
) -> jax.Array:
    """Bucketed GPU kernel (`l_ab_max in (2, 4)`): `-sum_C q_C R_{t,u,v}(p, P - C)` -> `(B, 10|35)`."""
    tuv_list = TUV_LIST_L4[:10] if l_ab_max == 2 else TUV_LIST_L4
    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]
    r_tab = hermite_r_3d(l_ab_max, p_exp[:, None], rx, ry, rz)
    cols = [-jnp.dot(r_tab[tuv], charges, precision=jax.lax.Precision.HIGHEST) for tuv in tuv_list]
    return jnp.stack(cols, axis=-1)


def _sum_point_charges_hermite_batched(
    p_pos_np: np.ndarray,
    p_exp_np: np.ndarray,
    rc_np: np.ndarray,
    charges_np: np.ndarray,
    l_ab_np: np.ndarray | None = None,
    exact_fp64: bool = False,
) -> np.ndarray:
    """Evaluate `(N_pairs, 35)` Hermite electrostatic moments bucketed by `l_ab <= 2` vs `> 2`."""
    n_pairs = len(p_exp_np)
    n_c = len(charges_np)
    if n_pairs == 0 or n_c == 0:
        return np.zeros((n_pairs, 35), dtype=np.float64)

    # Crossover: below 60,000 pair-charge interactions, pure NumPy finishes in < 4 ms with 0 GPU launch/load!
    if n_pairs * n_c <= 60_000:
        rx = p_pos_np[:, None, 0] - rc_np[None, :, 0]
        ry = p_pos_np[:, None, 1] - rc_np[None, :, 1]
        rz = p_pos_np[:, None, 2] - rc_np[None, :, 2]
        r_tab = hermite_r_3d_np(4, p_exp_np[:, None], rx, ry, rz)
        out = np.empty((n_pairs, 35), dtype=np.float64)
        for idx, tuv in enumerate(TUV_LIST_L4):
            out[:, idx] = -np.dot(r_tab[tuv], charges_np)
        return out

    # Fast single-launch native CUDA FFI path (decoupled from prefer_gpu_3c for ANY M & ANY N_mm!)
    if not exact_fp64:
        from .cuda_ffi import cuda_ffi_available, eval_pc_moments_cuda

        if cuda_ffi_available():
            gran = 1024 if n_pairs >= 1024 else 128
            n_pad = ((n_pairs + gran - 1) // gran) * gran
            if n_pad == n_pairs:
                pos_in = np.ascontiguousarray(p_pos_np, dtype=np.float64)
                exp_in = np.ascontiguousarray(p_exp_np, dtype=np.float64)
                lab_in = (
                    np.ascontiguousarray(l_ab_np, dtype=np.int32)
                    if l_ab_np is not None
                    else np.full(n_pairs, 4, dtype=np.int32)
                )
            else:
                pos_in = np.zeros((n_pad, 3), dtype=np.float64)
                pos_in[:n_pairs] = p_pos_np
                exp_in = np.ones(n_pad, dtype=np.float64)
                exp_in[:n_pairs] = p_exp_np
                lab_in = np.zeros(n_pad, dtype=np.int32)
                lab_in[:n_pairs] = l_ab_np if l_ab_np is not None else 4
            out_j = eval_pc_moments_cuda(
                jnp.asarray(pos_in, dtype=jnp.float64),
                jnp.asarray(exp_in, dtype=jnp.float64),
                jnp.asarray(lab_in, dtype=jnp.int32),
                jnp.asarray(np.ascontiguousarray(rc_np, dtype=np.float64), dtype=jnp.float64),
                jnp.asarray(np.ascontiguousarray(charges_np, dtype=np.float64), dtype=jnp.float64),
            )
            return np.asarray(jax.device_get(out_j), dtype=np.float64)[:n_pairs]

    # Large batch: bounded tile sizes keep Hermite workspace < 100 MiB even for 6,000+ MM/PCM charges!
    b_blk = 1024
    c_blk = 64 if n_c <= 64 else (128 if n_c <= 128 else 256)

    # Pre-pad charge chunks
    c_chunks = []
    for c0 in range(0, n_c, c_blk):
        c1 = min(c0 + c_blk, n_c)
        cur_c = c1 - c0
        rc_pad = np.zeros((c_blk, 3), dtype=np.float64)
        rc_pad[:cur_c] = rc_np[c0:c1]
        q_pad = np.zeros(c_blk, dtype=np.float64)
        q_pad[:cur_c] = charges_np[c0:c1]
        c_chunks.append((jnp.asarray(rc_pad), jnp.asarray(q_pad)))

    out_np = np.zeros((n_pairs, 35), dtype=np.float64)
    buckets = (
        [(2, np.where(l_ab_np <= 2)[0]), (4, np.where(l_ab_np > 2)[0])]
        if l_ab_np is not None
        else [(4, np.arange(n_pairs))]
    )
    for l_ab_max, idx_sub in buckets:
        n_sub = len(idx_sub)
        if n_sub == 0:
            continue
        r_dim = 10 if l_ab_max == 2 else 35
        sub_pos = p_pos_np[idx_sub]
        sub_exp = p_exp_np[idx_sub]
        dev_chunks: list[jax.Array] = []
        chunk_spans: list[tuple[int, int]] = []
        for s0 in range(0, n_sub, b_blk):
            s1 = min(s0 + b_blk, n_sub)
            cur_b = s1 - s0
            pos_pad = np.zeros((b_blk, 3), dtype=np.float64)
            pos_pad[:cur_b] = sub_pos[s0:s1]
            exp_pad = np.ones(b_blk, dtype=np.float64)
            exp_pad[:cur_b] = sub_exp[s0:s1]
            pos_j = jnp.asarray(pos_pad)
            exp_j = jnp.asarray(exp_pad)

            acc_j = jnp.zeros((b_blk, r_dim), dtype=jnp.float64)
            for rc_j, q_j in c_chunks:
                acc_j = acc_j + _sum_point_charges_hermite_gpu(l_ab_max, pos_j, exp_j, rc_j, q_j)
            dev_chunks.append(acc_j)
            chunk_spans.append((s0, s1))

        # Transfer fixed-shape chunks and slice tail in NumPy (zero variable-shape XLA slice/concat compiles!)
        host_chunks = jax.device_get(dev_chunks)
        for chunk_np, (s0, s1) in zip(host_chunks, chunk_spans):
            out_np[idx_sub[s0:s1], :r_dim] = np.asarray(chunk_np[: s1 - s0], dtype=np.float64)

    return out_np


# ---------------------------------------------------------------------------
# Shell-Pair Helpers & Fast 1e / Dipole / 2c / 3c Integral Assemblers
# ---------------------------------------------------------------------------

def _shell_prims_by_l(basis: BasisSetData, coords: np.ndarray) -> dict[int, dict[str, np.ndarray]]:
    out: dict[int, dict[str, np.ndarray]] = {}
    for lv in range(max(basis.max_l, 2) + 1):
        sh_mask = np.where(basis.shell_l == lv)[0]
        if len(sh_mask) == 0:
            out[lv] = {
                "num_shells": 0,
                "shell_func_start": np.empty(0, dtype=np.int32),
                "shell_atom": np.empty(0, dtype=np.int32),
                "prim_local_sh": np.empty(0, dtype=np.int32),
                "prim_pos": np.empty((0, 3), dtype=np.float64),
                "prim_exp": np.empty(0, dtype=np.float64),
                "prim_coef": np.empty(0, dtype=np.float64),
            }
            continue
        local_sh_list = []
        pos_list = []
        exp_list = []
        coef_list = []
        for loc_idx, s_idx in enumerate(sh_mask):
            np_s = int(basis.shell_nprim[s_idx])
            at_s = int(basis.shell_atom[s_idx])
            for p_idx in range(np_s):
                local_sh_list.append(loc_idx)
                pos_list.append(coords[at_s])
                exp_list.append(basis.shell_exps[s_idx, p_idx])
                coef_list.append(basis.shell_coefs[s_idx, p_idx])
        out[lv] = {
            "num_shells": len(sh_mask),
            "shell_func_start": basis.shell_func_start[sh_mask],
            "shell_atom": basis.shell_atom[sh_mask],
            "prim_local_sh": np.array(local_sh_list, dtype=np.int32),
            "prim_pos": np.array(pos_list, dtype=np.float64),
            "prim_exp": np.array(exp_list, dtype=np.float64),
            "prim_coef": np.array(coef_list, dtype=np.float64),
        }
    return out


def _expand_shell_pair_primitives(
    grp_a: dict[str, np.ndarray],
    grp_b: dict[str, np.ndarray],
    same_l: bool,
    allowed_shell_pairs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    na = grp_a["num_shells"]
    nb = grp_b["num_shells"]
    if allowed_shell_pairs is not None:
        sh_a = allowed_shell_pairs[:, 0]
        sh_b = allowed_shell_pairs[:, 1]
    elif same_l:
        ia, ib = np.tril_indices(na)
        sh_a, sh_b = ia.astype(np.int32), ib.astype(np.int32)
    else:
        ia, ib = np.meshgrid(np.arange(na, dtype=np.int32), np.arange(nb, dtype=np.int32), indexing="ij")
        sh_a, sh_b = ia.ravel(), ib.ravel()

    num_sp = len(sh_a)
    if num_sp == 0:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i, empty_i, sh_a, sh_b

    # Single-primitive-per-shell fast path (all auxiliary bases in LIO)
    if len(grp_a["prim_local_sh"]) == na and len(grp_b["prim_local_sh"]) == nb:
        return (
            sh_a.copy(),
            sh_b.copy(),
            np.arange(num_sp, dtype=np.int32),
            sh_a,
            sh_b,
        )

    cnt_a = np.bincount(grp_a["prim_local_sh"], minlength=na).astype(np.int32)
    cnt_b = np.bincount(grp_b["prim_local_sh"], minlength=nb).astype(np.int32)
    off_a = np.empty(na, dtype=np.int32)
    off_a[0] = 0
    if na > 1:
        off_a[1:] = np.cumsum(cnt_a[:-1])
    off_b = np.empty(nb, dtype=np.int32)
    off_b[0] = 0
    if nb > 1:
        off_b[1:] = np.cumsum(cnt_b[:-1])

    na_sp = cnt_a[sh_a]
    nb_sp = cnt_b[sh_b]
    pairs_per_sp = na_sp * nb_sp
    tot = int(np.sum(pairs_per_sp))
    if tot == 0:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i, empty_i, sh_a, sh_b

    sp_id = np.repeat(np.arange(num_sp, dtype=np.int32), pairs_per_sp)
    sp_start = np.empty(num_sp, dtype=np.int32)
    sp_start[0] = 0
    if num_sp > 1:
        sp_start[1:] = np.cumsum(pairs_per_sp[:-1])
    local_idx = np.arange(tot, dtype=np.int32) - np.repeat(sp_start, pairs_per_sp)
    nb_rep = np.repeat(nb_sp, pairs_per_sp)
    ia_loc = local_idx // nb_rep
    ib_loc = local_idx - ia_loc * nb_rep
    pa_idx = np.repeat(off_a[sh_a], pairs_per_sp) + ia_loc
    pb_idx = np.repeat(off_b[sh_b], pairs_per_sp) + ib_loc

    return pa_idx, pb_idx, sp_id, sh_a, sh_b


def _scatter_shell_blocks_to_matrix(
    mat: np.ndarray,
    blocks: np.ndarray,
    fa_starts: np.ndarray,
    fb_starts: np.ndarray,
    deg_a: int,
    deg_b: int,
    same_l: bool,
) -> None:
    if len(fa_starts) == 0:
        return
    ia = fa_starts[:, None, None] + np.arange(deg_a, dtype=np.int32)[None, :, None]
    ib = fb_starts[:, None, None] + np.arange(deg_b, dtype=np.int32)[None, None, :]
    mat[ia, ib] = blocks
    ia_t = np.swapaxes(ia, 1, 2)
    ib_t = np.swapaxes(ib, 1, 2)
    blocks_t = np.swapaxes(blocks, 1, 2)
    if same_l:
        off = fa_starts != fb_starts
        if np.any(off):
            mat[ib_t[off], ia_t[off]] = blocks_t[off]
    else:
        mat[ib_t, ia_t] = blocks_t


def compute_one_electron_integrals(
    ao_basis: BasisSetData,
    iz: np.ndarray,
    rqm: np.ndarray,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
    rmax: float = 16.0,
    normalize: bool = True,
    timer: HierarchicalTimer | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute overlap S (M, M), gas-phase core H_core_packed (MM,), and total H_packed (MM,) including QM/MM."""
    if timer is not None:
        timer.start("1-e Fock")
    m = ao_basis.num_functions
    has_mm = rmm is not None and pc_mm is not None and len(pc_mm) > 0
    if m >= 128 and ao_basis.max_l <= 2:
        from .cuda_ffi import cuda_ffi_available, eval_1e_cuda, eval_vmm_fmm_far_cuda
        from .fmm_mm import build_mm_fmm_partition

        if cuda_ffi_available():
            mm = (m * (m + 1)) // 2
            ao_pairs = build_screened_ao_pairs_cuda(ao_basis, rqm, rmax=45.0)
            rqm_j = jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64)
            iz_j = jnp.asarray(np.ascontiguousarray(iz, dtype=np.float64), dtype=jnp.float64)
            fmm_part = None
            if has_mm:
                assert rmm is not None and pc_mm is not None
                fmm_part = build_mm_fmm_partition(
                    rqm, rmm, pc_mm, ao_pairs[0], ao_pairs[1], ao_pairs[7], ao_pairs[8],
                    atmin=ao_basis.atmin,
                )
                if fmm_part is not None:
                    rmm_j = jnp.asarray(fmm_part.rmm_near, dtype=jnp.float64)
                    qmm_j = jnp.asarray(fmm_part.qmm_near, dtype=jnp.float64)
                else:
                    rmm_j = jnp.asarray(np.ascontiguousarray(rmm, dtype=np.float64), dtype=jnp.float64)
                    qmm_j = jnp.asarray(np.ascontiguousarray(pc_mm, dtype=np.float64), dtype=jnp.float64)
            else:
                rmm_j = jnp.zeros((0, 3), dtype=jnp.float64)
                qmm_j = jnp.zeros((0,), dtype=jnp.float64)
            s_j, hg_j, ht_j = eval_1e_cuda(
                rqm_j, iz_j, rmm_j, qmm_j, *ao_pairs, m_funcs=m, mm=mm, normalize=normalize, rmax=rmax
            )
            if fmm_part is not None:
                ht_far_j = eval_vmm_fmm_far_cuda(
                    rqm_j,
                    jnp.asarray(fmm_part.rmm_far, dtype=jnp.float64),
                    jnp.asarray(fmm_part.qmm_far, dtype=jnp.float64),
                    fmm_part.cell_centers_j,
                    fmm_part.grid_to_cell_j,
                    *ao_pairs,
                    m_funcs=m,
                    mm=mm,
                    normalize=normalize,
                    rmax=rmax,
                    qmin=fmm_part.qmin,
                    inv_h=fmm_part.inv_h,
                    grid_shape=fmm_part.grid_shape,
                )
                ht_j = ht_j + ht_far_j
            s_np, hg_np, ht_np = (np.asarray(x, dtype=np.float64) for x in jax.device_get((s_j, hg_j, ht_j)))
            if timer is not None:
                timer.pause("1-e Fock")
            return s_np, hg_np, ht_np

    s_mat = np.zeros((m, m), dtype=np.float64)
    h_gas = np.zeros((m, m), dtype=np.float64)
    v_mm_mat = np.zeros((m, m), dtype=np.float64)

    z_f64 = iz.astype(np.float64)
    grps = _shell_prims_by_l(ao_basis, rqm)

    nuc_batches: list[dict[str, Any]] = []
    nuc_pos_parts: list[np.ndarray] = []
    nuc_exp_parts: list[np.ndarray] = []
    mm_batches: list[dict[str, Any]] = []
    mm_pos_parts: list[np.ndarray] = []
    mm_exp_parts: list[np.ndarray] = []

    def _sum_charges_hi_np(l_ab: int, pos_p: np.ndarray, exp_p: np.ndarray, r_chg: np.ndarray, q_chg: np.ndarray) -> dict[tuple[int, int, int], np.ndarray]:
        tuv_hi = tuple(
            (t, u, tot - t - u) for tot in range(l_ab + 1) for t in range(tot + 1) for u in range(tot - t + 1)
        )
        out_r = {k: np.zeros(len(exp_p), dtype=np.float64) for k in tuv_hi}
        for c0 in range(0, len(q_chg), 128):
            c1 = min(c0 + 128, len(q_chg))
            rx = pos_p[:, None, 0] - r_chg[None, c0:c1, 0]
            ry = pos_p[:, None, 1] - r_chg[None, c0:c1, 1]
            rz = pos_p[:, None, 2] - r_chg[None, c0:c1, 2]
            r_tab = hermite_r_3d_np(l_ab, exp_p[:, None], rx, ry, rz)
            qc = -q_chg[c0:c1]
            for k in tuv_hi:
                out_r[k] += r_tab[k] @ qc
        return out_r

    for l_a in range(ao_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = grps[l_a], grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l)
            num_sp = len(sh_a)
            if len(pa_idx) == 0:
                continue

            ra_all = ga["prim_pos"][pa_idx]
            rb_all = gb["prim_pos"][pb_idx]
            al_all = ga["prim_exp"][pa_idx]
            be_all = gb["prim_exp"][pb_idx]
            p_all = al_all + be_all
            inv_p_all = 1.0 / p_all
            mu_d2_all = (al_all * be_all * inv_p_all) * np.sum((ra_all - rb_all) ** 2, axis=-1)
            keep_45 = np.where(mu_d2_all < 45.0)[0]
            num_prims = len(keep_45)
            if num_prims == 0:
                continue

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            ra = ra_all[keep_45]
            rb = rb_all[keep_45]
            al = al_all[keep_45]
            be = be_all[keep_45]
            ca = ga["prim_coef"][pa_idx[keep_45]]
            cb = gb["prim_coef"][pb_idx[keep_45]]
            sp_k = sp_id[keep_45]

            p = p_all[keep_45]
            inv_p = inv_p_all[keep_45]
            inv_2p = 0.5 * inv_p
            mu_d2 = mu_d2_all[keep_45]
            kab = np.exp(-mu_d2)
            p_pos = (al[:, None] * ra + be[:, None] * rb) * inv_p[:, None]

            ex = hermite_e_1d_np(l_a, l_b + 2, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
            ey = hermite_e_1d_np(l_a, l_b + 2, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
            ez = hermite_e_1d_np(l_a, l_b + 2, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)

            pref_st = ca * cb * kab * (PI32 / (p * np.sqrt(p)))
            pref_v = ca * cb * kab * (2.0 * PI * inv_p)
            scales_a = _comp_axial_scales(l_a, normalize)
            scales_b = _comp_axial_scales(l_b, normalize)
            zeros = np.zeros_like(p)

            s_prim = np.empty((num_prims, deg_a, deg_b), dtype=np.float64)
            t_prim = np.empty((num_prims, deg_a, deg_b), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    w = pref_st * (sa * scales_b[idx_b])
                    sx = ex.get((ix, jx, 0), zeros)
                    sy = ey.get((iy, jy, 0), zeros)
                    sz = ez.get((iz_p, jz, 0), zeros)
                    s_prim[:, idx_a, idx_b] = w * sx * sy * sz

                    sx_p2 = ex.get((ix, jx + 2, 0), zeros)
                    sy_p2 = ey.get((iy, jy + 2, 0), zeros)
                    sz_p2 = ez.get((iz_p, jz + 2, 0), zeros)
                    sx_m2 = ex.get((ix, jx - 2, 0), zeros) if jx >= 2 else zeros
                    sy_m2 = ey.get((iy, jy - 2, 0), zeros) if jy >= 2 else zeros
                    sz_m2 = ez.get((iz_p, jz - 2, 0), zeros) if jz >= 2 else zeros

                    tx = be * float(2 * jx + 1) * sx - 2.0 * (be * be) * sx_p2 - 0.5 * float(jx * (jx - 1)) * sx_m2
                    ty = be * float(2 * jy + 1) * sy - 2.0 * (be * be) * sy_p2 - 0.5 * float(jy * (jy - 1)) * sy_m2
                    tz = be * float(2 * jz + 1) * sz - 2.0 * (be * be) * sz_p2 - 0.5 * float(jz * (jz - 1)) * sz_m2
                    t_prim[:, idx_a, idx_b] = w * (tx * sy * sz + sx * ty * sz + sx * sy * tz)

            s_sp = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
            np.add.at(s_sp, sp_k, s_prim)
            h_sp = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
            np.add.at(h_sp, sp_k, t_prim)

            fa_starts = ga["shell_func_start"][sh_a]
            fb_starts = gb["shell_func_start"][sh_b]
            _scatter_shell_blocks_to_matrix(s_mat, s_sp, fa_starts, fb_starts, deg_a, deg_b, same_l)
            _scatter_shell_blocks_to_matrix(h_gas, h_sp, fa_starts, fb_starts, deg_a, deg_b, same_l)

            if l_a + l_b <= 4:
                nuc_pos_parts.append(p_pos)
                nuc_exp_parts.append(p)
                nuc_batches.append({
                    "n": num_prims, "l_a": l_a, "l_b": l_b, "deg_a": deg_a, "deg_b": deg_b,
                    "same_l": same_l, "num_sp": num_sp, "sp_k": sp_k, "ex": ex, "ey": ey, "ez": ez,
                    "pref_v": pref_v, "scales_a": scales_a, "scales_b": scales_b,
                    "fa_starts": fa_starts, "fb_starts": fb_starts,
                })

                if has_mm:
                    keep_mm = np.where(mu_d2 < rmax)[0]
                    if len(keep_mm) > 0:
                        mm_pos_parts.append(p_pos[keep_mm])
                        mm_exp_parts.append(p[keep_mm])
                        mm_batches.append({
                            "n": len(keep_mm), "keep": keep_mm, "l_a": l_a, "l_b": l_b,
                            "deg_a": deg_a, "deg_b": deg_b, "same_l": same_l, "num_sp": num_sp,
                            "sp_k": sp_k[keep_mm], "ex": ex, "ey": ey, "ez": ez,
                            "pref_v": pref_v[keep_mm], "scales_a": scales_a, "scales_b": scales_b,
                            "fa_starts": fa_starts, "fb_starts": fb_starts,
                        })
            else:
                r_hi_nuc = _sum_charges_hi_np(l_a + l_b, p_pos, p, rqm, z_f64)
                v_prim_hi = np.zeros((num_prims, deg_a, deg_b), dtype=np.float64)
                for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                    sa = scales_a[idx_a]
                    for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                        acc = np.zeros(num_prims, dtype=np.float64)
                        for t in range(ix + jx + 1):
                            ext = ex.get((ix, jx, t))
                            if ext is None:
                                continue
                            for u in range(iy + jy + 1):
                                eyu = ey.get((iy, jy, u))
                                if eyu is None:
                                    continue
                                exy = ext * eyu
                                for v in range(iz_p + jz + 1):
                                    ezv = ez.get((iz_p, jz, v))
                                    if ezv is None:
                                        continue
                                    acc += exy * ezv * r_hi_nuc[(t, u, v)]
                        v_prim_hi[:, idx_a, idx_b] = pref_v * (sa * scales_b[idx_b]) * acc
                v_sp_hi = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
                np.add.at(v_sp_hi, sp_k, v_prim_hi)
                v_mat_hi = np.zeros((m, m), dtype=np.float64)
                _scatter_shell_blocks_to_matrix(v_mat_hi, v_sp_hi, fa_starts, fb_starts, deg_a, deg_b, same_l)
                h_gas += v_mat_hi

                if has_mm:
                    assert rmm is not None and pc_mm is not None
                    keep_mm = np.where(mu_d2 < rmax)[0]
                    if len(keep_mm) > 0:
                        r_hi_mm = _sum_charges_hi_np(l_a + l_b, p_pos[keep_mm], p[keep_mm], rmm, pc_mm)
                        vmm_hi = np.zeros((len(keep_mm), deg_a, deg_b), dtype=np.float64)
                        for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                            sa = scales_a[idx_a]
                            for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                                acc_m = np.zeros(len(keep_mm), dtype=np.float64)
                                for t in range(ix + jx + 1):
                                    ext = ex.get((ix, jx, t))
                                    if ext is None:
                                        continue
                                    ext_k = ext[keep_mm]
                                    for u in range(iy + jy + 1):
                                        eyu = ey.get((iy, jy, u))
                                        if eyu is None:
                                            continue
                                        exy_k = ext_k * eyu[keep_mm]
                                        for v in range(iz_p + jz + 1):
                                            ezv = ez.get((iz_p, jz, v))
                                            if ezv is None:
                                                continue
                                            acc_m += exy_k * ezv[keep_mm] * r_hi_mm[(t, u, v)]
                                vmm_hi[:, idx_a, idx_b] = pref_v[keep_mm] * (sa * scales_b[idx_b]) * acc_m
                        vmm_sp_hi = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
                        np.add.at(vmm_sp_hi, sp_k[keep_mm], vmm_hi)
                        _scatter_shell_blocks_to_matrix(v_mm_mat, vmm_sp_hi, fa_starts, fb_starts, deg_a, deg_b, same_l)

    # Batched QM nuclear attraction across all (l_a, l_b) -> ONE GPU/CPU Hermite call
    if nuc_exp_parts:
        if timer is not None:
            timer.start("Nuclear attraction")
        nuc_lab = np.concatenate([np.full(b["n"], b["l_a"] + b["l_b"], dtype=np.int32) for b in nuc_batches])
        r_nuc_all = _sum_point_charges_hermite_batched(
            np.concatenate(nuc_pos_parts, axis=0), np.concatenate(nuc_exp_parts, axis=0), rqm, z_f64,
            l_ab_np=nuc_lab,
            exact_fp64=True,
        )
        off = 0
        for b in nuc_batches:
            n_b = b["n"]
            r_nuc_35 = r_nuc_all[off : off + n_b]
            off += n_b
            l_a, l_b, deg_a, deg_b = b["l_a"], b["l_b"], b["deg_a"], b["deg_b"]
            ex, ey, ez = b["ex"], b["ey"], b["ez"]
            scales_a, scales_b, pref_v = b["scales_a"], b["scales_b"], b["pref_v"]
            v_prim = np.zeros((n_b, deg_a, deg_b), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    acc = np.zeros(n_b, dtype=np.float64)
                    for t in range(ix + jx + 1):
                        ext = ex.get((ix, jx, t))
                        if ext is None:
                            continue
                        for u in range(iy + jy + 1):
                            eyu = ey.get((iy, jy, u))
                            if eyu is None:
                                continue
                            exy = ext * eyu
                            for v in range(iz_p + jz + 1):
                                ezv = ez.get((iz_p, jz, v))
                                if ezv is None:
                                    continue
                                acc += exy * ezv * r_nuc_35[:, TUV_INDEX_L4[(t, u, v)]]
                    v_prim[:, idx_a, idx_b] = pref_v * (sa * scales_b[idx_b]) * acc
            v_sp = np.zeros((b["num_sp"], deg_a, deg_b), dtype=np.float64)
            np.add.at(v_sp, b["sp_k"], v_prim)
            v_mat_blk = np.zeros((m, m), dtype=np.float64)
            _scatter_shell_blocks_to_matrix(v_mat_blk, v_sp, b["fa_starts"], b["fb_starts"], deg_a, deg_b, b["same_l"])
            h_gas += v_mat_blk
        if timer is not None:
            timer.pause("Nuclear attraction")

    # Batched QM/MM point-charge attraction across all (l_a, l_b) -> ONE GPU/CPU Hermite call
    if has_mm and mm_exp_parts:
        assert rmm is not None and pc_mm is not None
        if timer is not None:
            timer.start("QM/MM")
        mm_lab = np.concatenate([np.full(b["n"], b["l_a"] + b["l_b"], dtype=np.int32) for b in mm_batches])
        r_mm_all = _sum_point_charges_hermite_batched(
            np.concatenate(mm_pos_parts, axis=0), np.concatenate(mm_exp_parts, axis=0), rmm, pc_mm,
            l_ab_np=mm_lab,
        )
        off = 0
        for b in mm_batches:
            n_b = b["n"]
            keep = b["keep"]
            r_mm_35 = r_mm_all[off : off + n_b]
            off += n_b
            l_a, l_b, deg_a, deg_b = b["l_a"], b["l_b"], b["deg_a"], b["deg_b"]
            ex, ey, ez = b["ex"], b["ey"], b["ez"]
            scales_a, scales_b, pref_v = b["scales_a"], b["scales_b"], b["pref_v"]
            vmm_prim = np.zeros((n_b, deg_a, deg_b), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    acc_m = np.zeros(n_b, dtype=np.float64)
                    for t in range(ix + jx + 1):
                        ext = ex.get((ix, jx, t))
                        if ext is None:
                            continue
                        ext_k = ext[keep]
                        for u in range(iy + jy + 1):
                            eyu = ey.get((iy, jy, u))
                            if eyu is None:
                                continue
                            exy_k = ext_k * eyu[keep]
                            for v in range(iz_p + jz + 1):
                                ezv = ez.get((iz_p, jz, v))
                                if ezv is None:
                                    continue
                                acc_m += exy_k * ezv[keep] * r_mm_35[:, TUV_INDEX_L4[(t, u, v)]]
                    vmm_prim[:, idx_a, idx_b] = pref_v * (sa * scales_b[idx_b]) * acc_m
            vmm_sp = np.zeros((b["num_sp"], deg_a, deg_b), dtype=np.float64)
            np.add.at(vmm_sp, b["sp_k"], vmm_prim)
            _scatter_shell_blocks_to_matrix(v_mm_mat, vmm_sp, b["fa_starts"], b["fb_starts"], deg_a, deg_b, b["same_l"])
        if timer is not None:
            timer.pause("QM/MM")

    h_gas_packed = pack_lower_operator(h_gas)
    h_tot_packed = pack_lower_operator(h_gas + v_mm_mat) if has_mm else h_gas_packed.copy()
    if timer is not None:
        timer.pause("1-e Fock")
    return s_mat, h_gas_packed, h_tot_packed


def compute_dipole_integrals(
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized CPU C/NumPy AO position integrals `<mu | r | nu>` (`< 3 ms`, zero XLA load!)."""
    m = ao_basis.num_functions
    dip_dense = np.zeros((3, m, m), dtype=np.float64)
    grps = _shell_prims_by_l(ao_basis, rqm)

    for l_a in range(ao_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = grps[l_a], grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l)
            num_sp = len(sh_a)
            num_prims = len(pa_idx)
            if num_prims == 0:
                continue

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            ra = ga["prim_pos"][pa_idx]
            rb = gb["prim_pos"][pb_idx]
            al = ga["prim_exp"][pa_idx]
            be = gb["prim_exp"][pb_idx]
            ca = ga["prim_coef"][pa_idx]
            cb = gb["prim_coef"][pb_idx]

            p = al + be
            inv_p = 1.0 / p
            inv_2p = 0.5 * inv_p
            mu = al * be * inv_p
            rab = ra - rb
            kab = np.exp(-mu * np.sum(rab * rab, axis=-1))
            px = (al * ra[:, 0] + be * rb[:, 0]) * inv_p
            py = (al * ra[:, 1] + be * rb[:, 1]) * inv_p
            pz = (al * ra[:, 2] + be * rb[:, 2]) * inv_p

            ex = hermite_e_1d_np(l_a, l_b + 1, px - ra[:, 0], px - rb[:, 0], inv_2p)
            ey = hermite_e_1d_np(l_a, l_b + 1, py - ra[:, 1], py - rb[:, 1], inv_2p)
            ez = hermite_e_1d_np(l_a, l_b + 1, pz - ra[:, 2], pz - rb[:, 2], inv_2p)

            pref = ca * cb * kab * (PI32 / (p * np.sqrt(p)))
            scales_a = _comp_axial_scales(l_a, normalize)
            scales_b = _comp_axial_scales(l_b, normalize)
            zeros = np.zeros_like(p)

            d_prim = np.empty((3, num_prims, deg_a, deg_b), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    w = pref * (sa * scales_b[idx_b])
                    sx = ex.get((ix, jx, 0), zeros)
                    sy = ey.get((iy, jy, 0), zeros)
                    sz = ez.get((iz_p, jz, 0), zeros)
                    dx_1d = ex.get((ix, jx + 1, 0), zeros) + rb[:, 0] * sx
                    dy_1d = ey.get((iy, jy + 1, 0), zeros) + rb[:, 1] * sy
                    dz_1d = ez.get((iz_p, jz + 1, 0), zeros) + rb[:, 2] * sz
                    d_prim[0, :, idx_a, idx_b] = w * dx_1d * sy * sz
                    d_prim[1, :, idx_a, idx_b] = w * sx * dy_1d * sz
                    d_prim[2, :, idx_a, idx_b] = w * sx * sy * dz_1d

            d_sp = np.zeros((3, num_sp, deg_a, deg_b), dtype=np.float64)
            for c_idx in range(3):
                np.add.at(d_sp[c_idx], sp_id, d_prim[c_idx])

            fa_starts = ga["shell_func_start"][sh_a]
            fb_starts = gb["shell_func_start"][sh_b]
            for c_idx in range(3):
                _scatter_shell_blocks_to_matrix(dip_dense[c_idx], d_sp[c_idx], fa_starts, fb_starts, deg_a, deg_b, same_l)

    dip_packed = np.stack([pack_lower_operator(dip_dense[c]) for c in range(3)], axis=0)
    return dip_dense, dip_packed


# ---------------------------------------------------------------------------
# 3-Center RI-J Kernels (CPU Fast-Path for Small Systems + GPU for Large Systems)
# ---------------------------------------------------------------------------

def _eval_3c_prim_chunk_np(
    l_a: int,
    l_b: int,
    l_c: int,
    normalize: bool,
    out_dtype: type,
    ra: np.ndarray,
    rb: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
    rc: np.ndarray,
    gamma: np.ndarray,
    cc: np.ndarray,
    omega: float = 0.0,
) -> np.ndarray:
    """Fast vectorized CPU C/NumPy 3-center ERIs for small systems (`< 25 ms`, zero XLA load!)."""
    p = alpha + beta
    inv_p = 1.0 / p
    inv_2p = 0.5 * inv_p
    mu = alpha * beta * inv_p
    rab = ra - rb
    kab = np.exp(-mu * np.sum(rab * rab, axis=-1))
    p_pos = (alpha[:, None] * ra + beta[:, None] * rb) * inv_p[:, None]

    ex = hermite_e_1d_np(l_a, l_b, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
    ey = hermite_e_1d_np(l_a, l_b, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
    ez = hermite_e_1d_np(l_a, l_b, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)
    ec = hermite_e_single_center_1d_np(l_c, 0.5 / gamma)

    p_plus_g = p[:, None] + gamma[None, :]
    eta = (p[:, None] * gamma[None, :]) / p_plus_g
    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]
    r_tab = hermite_r_3d_np(l_a + l_b + l_c, eta, rx, ry, rz, omega=omega)

    pref = (ca * cb * kab)[:, None] * cc[None, :] * (PI5 / ((p[:, None] * gamma[None, :]) * np.sqrt(p_plus_g)))
    scales_a = _comp_axial_scales(l_a, normalize)
    scales_b = _comp_axial_scales(l_b, normalize)
    scales_c = _comp_axial_scales(l_c, normalize)

    l_ab = l_a + l_b
    rc_contracted: list[dict[tuple[int, int, int], np.ndarray]] = []
    for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[l_c]):
        sc = scales_c[idx_c]
        d_c: dict[tuple[int, int, int], np.ndarray] = {}
        for tot_ab in range(l_ab + 1):
            for t in range(tot_ab + 1):
                for u in range(tot_ab - t + 1):
                    v = tot_ab - t - u
                    acc_c = np.zeros_like(eta)
                    for tp in range(kx + 1):
                        ectp = ec.get((kx, tp))
                        if ectp is None:
                            continue
                        for up in range(ky + 1):
                            ecup = ec.get((ky, up))
                            if ecup is None:
                                continue
                            for vp in range(kz + 1):
                                ecvp = ec.get((kz, vp))
                                if ecvp is None:
                                    continue
                                sign = -1.0 if ((tp + up + vp) & 1) else 1.0
                                acc_c += (sign * sc * (ectp * ecup * ecvp))[None, :] * r_tab[(t + tp, u + up, v + vp)]
                    d_c[(t, u, v)] = acc_c
        rc_contracted.append(d_c)

    b_len = len(alpha)
    k_len = len(gamma)
    deg_a, deg_b, deg_c = ANG_DEG[l_a], ANG_DEG[l_b], ANG_DEG[l_c]
    out = np.empty((b_len, deg_a, deg_b, k_len, deg_c), dtype=out_dtype)
    for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
        sa = scales_a[idx_a]
        for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
            sab = sa * scales_b[idx_b]
            for idx_c in range(deg_c):
                d_c = rc_contracted[idx_c]
                acc = np.zeros_like(eta)
                for t in range(ix + jx + 1):
                    ext = ex.get((ix, jx, t))
                    if ext is None:
                        continue
                    for u in range(iy + jy + 1):
                        eyu = ey.get((iy, jy, u))
                        if eyu is None:
                            continue
                        exy = ext * eyu
                        for v in range(iz_p + jz + 1):
                            ezv = ez.get((iz_p, jz, v))
                            if ezv is None:
                                continue
                            acc += (exy * ezv)[:, None] * d_c[(t, u, v)]
                out[:, idx_a, idx_b, :, idx_c] = (pref * sab * acc).astype(out_dtype)
    return out


_TUV_LIST_BY_L: dict[int, tuple[tuple[int, int, int], ...]] = {
    1: tuple((t, u, tot - t - u) for tot in range(2) for t in range(tot + 1) for u in range(tot - t + 1)),
    2: tuple((t, u, tot - t - u) for tot in range(3) for t in range(tot + 1) for u in range(tot - t + 1)),
    4: TUV_LIST_L4,
}
_TUV_INDEX_BY_L: dict[int, dict[tuple[int, int, int], int]] = {
    k: {tuv: idx for idx, tuv in enumerate(lst)} for k, lst in _TUV_LIST_BY_L.items()
}


def _eval_dc_all_aux_gpu(
    l_ab_max: int,
    normalize: bool,
    has_s: bool,
    has_p: bool,
    has_d: bool,
    sp_s: bool,
    sp_p: bool,
    sp_d: bool,
    n_sh_s: int,
    n_sh_p: int,
    n_sh_d: int,
    p_pos: jax.Array,
    p_exp: jax.Array,
    rc_s: jax.Array,
    g_s: jax.Array,
    cc_s: jax.Array,
    psh_s: jax.Array,
    rc_p: jax.Array,
    g_p: jax.Array,
    cc_p: jax.Array,
    psh_p: jax.Array,
    rc_d: jax.Array,
    g_d: jax.Array,
    cc_d: jax.Array,
    psh_d: jax.Array,
    omega: float = 0.0,
) -> jax.Array:
    """Evaluate contracted auxiliary Hermite moments `D_c` `(B, N_tuv, Md)` across all `(s,p,d)` shells."""
    tuv_list = _TUV_LIST_BY_L[l_ab_max]
    n_tuv = len(tuv_list)
    b_len = p_pos.shape[0]
    scales_d = _comp_axial_scales(2, normalize)
    parts: list[jax.Array] = []

    def _finish_lc(raw_blk: jax.Array, sp_c: bool, n_sh_c: int, psh_c: jax.Array, deg_c: int) -> jax.Array:
        if sp_c:
            return raw_blk.reshape(b_len, n_tuv, n_sh_c * deg_c)
        sh_buf = jnp.zeros((b_len, n_tuv, n_sh_c, deg_c), dtype=jnp.float64)
        sh_buf = sh_buf.at[:, :, psh_c, :].add(raw_blk)
        return sh_buf.reshape(b_len, n_tuv, n_sh_c * deg_c)

    if has_s:
        p_plus_g = p_exp[:, None] + g_s[None, :]
        eta = (p_exp[:, None] * g_s[None, :]) / p_plus_g
        r_tab = hermite_r_3d(
            l_ab_max, eta, p_pos[:, None, 0] - rc_s[None, :, 0],
            p_pos[:, None, 1] - rc_s[None, :, 1], p_pos[:, None, 2] - rc_s[None, :, 2],
            omega=omega,
        )
        pref_c = cc_s[None, :] * (PI5 / ((p_exp[:, None] * g_s[None, :]) * jnp.sqrt(p_plus_g)))
        raw_s = jnp.stack([r_tab[tuv] * pref_c for tuv in tuv_list], axis=1)[..., None]
        parts.append(_finish_lc(raw_s, sp_s, n_sh_s, psh_s, 1))

    if has_p:
        p_plus_g = p_exp[:, None] + g_p[None, :]
        eta = (p_exp[:, None] * g_p[None, :]) / p_plus_g
        r_tab = hermite_r_3d(
            l_ab_max + 1, eta, p_pos[:, None, 0] - rc_p[None, :, 0],
            p_pos[:, None, 1] - rc_p[None, :, 1], p_pos[:, None, 2] - rc_p[None, :, 2],
            omega=omega,
        )
        pref_c = cc_p[None, :] * (PI5 / ((p_exp[:, None] * g_p[None, :]) * jnp.sqrt(p_plus_g)))
        w1 = -(0.5 / g_p)[None, :] * pref_c
        raw_p = jnp.stack(
            [
                jnp.stack(
                    [w1 * r_tab[(t + 1, u, v)], w1 * r_tab[(t, u + 1, v)], w1 * r_tab[(t, u, v + 1)]],
                    axis=-1,
                )
                for (t, u, v) in tuv_list
            ],
            axis=1,
        )
        parts.append(_finish_lc(raw_p, sp_p, n_sh_p, psh_p, 3))

    if has_d:
        p_plus_g = p_exp[:, None] + g_d[None, :]
        eta = (p_exp[:, None] * g_d[None, :]) / p_plus_g
        r_tab = hermite_r_3d(
            l_ab_max + 2, eta, p_pos[:, None, 0] - rc_d[None, :, 0],
            p_pos[:, None, 1] - rc_d[None, :, 1], p_pos[:, None, 2] - rc_d[None, :, 2],
            omega=omega,
        )
        pref_c = cc_d[None, :] * (PI5 / ((p_exp[:, None] * g_d[None, :]) * jnp.sqrt(p_plus_g)))
        inv_2g = (0.5 / g_d)[None, :]
        w0 = inv_2g * pref_c
        w2 = (inv_2g * inv_2g) * pref_c
        cols_d = []
        for t, u, v in tuv_list:
            terms = []
            for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[2]):
                sc = scales_d[idx_c]
                if kx == 2:
                    val = sc * (w0 * r_tab[(t, u, v)] + w2 * r_tab[(t + 2, u, v)])
                elif ky == 2:
                    val = sc * (w0 * r_tab[(t, u, v)] + w2 * r_tab[(t, u + 2, v)])
                elif kz == 2:
                    val = sc * (w0 * r_tab[(t, u, v)] + w2 * r_tab[(t, u, v + 2)])
                elif kx == 1 and ky == 1:
                    val = sc * w2 * r_tab[(t + 1, u + 1, v)]
                elif kx == 1 and kz == 1:
                    val = sc * w2 * r_tab[(t + 1, u, v + 1)]
                else:
                    val = sc * w2 * r_tab[(t, u + 1, v + 1)]
                terms.append(val)
            cols_d.append(jnp.stack(terms, axis=-1))
        raw_d = jnp.stack(cols_d, axis=1)
        parts.append(_finish_lc(raw_d, sp_d, n_sh_d, psh_d, 6))

    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)


@partial(
    jax.jit,
    static_argnames=(
        "l_ab_max", "normalize", "out_dtype",
        "has_s", "has_p", "has_d",
        "sp_s", "sp_p", "sp_d",
        "n_sh_s", "n_sh_p", "n_sh_d",
        "omega",
    ),
    donate_argnames=("cool_acc",),
)
def _accum_3c_bucket_gpu(
    l_ab_max: int,
    normalize: bool,
    out_dtype: jnp.dtype,
    has_s: bool,
    has_p: bool,
    has_d: bool,
    sp_s: bool,
    sp_p: bool,
    sp_d: bool,
    n_sh_s: int,
    n_sh_p: int,
    n_sh_d: int,
    cool_acc: jax.Array,
    p_pos_ch: jax.Array,
    p_exp_ch: jax.Array,
    e_ab_ch: jax.Array,
    dst_col_ch: jax.Array,
    rc_s: jax.Array,
    g_s: jax.Array,
    cc_s: jax.Array,
    psh_s: jax.Array,
    rc_p: jax.Array,
    g_p: jax.Array,
    cc_p: jax.Array,
    psh_p: jax.Array,
    rc_d: jax.Array,
    g_d: jax.Array,
    cc_d: jax.Array,
    psh_d: jax.Array,
    omega: float = 0.0,
) -> jax.Array:
    """Unified 3c GPU kernel evaluating all `(s,p,d)` aux centers once per bucket and accumulating into `cool_acc`."""
    md_tot = cool_acc.shape[1]

    def body_fn(idx: int, acc: jax.Array) -> jax.Array:
        dc = _eval_dc_all_aux_gpu(
            l_ab_max, normalize,
            has_s, has_p, has_d, sp_s, sp_p, sp_d, n_sh_s, n_sh_p, n_sh_d,
            p_pos_ch[idx], p_exp_ch[idx],
            rc_s, g_s, cc_s, psh_s,
            rc_p, g_p, cc_p, psh_p,
            rc_d, g_d, cc_d, psh_d,
            omega=omega,
        )
        vals = jnp.einsum("bqm,bmk->bqk", e_ab_ch[idx], dc).reshape(-1, md_tot).astype(out_dtype)
        rows = dst_col_ch[idx].reshape(-1)
        return acc.at[rows].add(vals)

    return jax.lax.fori_loop(0, p_pos_ch.shape[0], body_fn, cool_acc)


@partial(jax.jit, static_argnames=("n_rows",))
def _strip_and_transpose_3c(cool_acc: jax.Array, n_rows: int) -> jax.Array:
    """Drop dummy padding row `n_rows` and transpose `(N, Md) -> (Md, N)` on device."""
    return jnp.asarray(cool_acc[:n_rows].T, copy=True)


@partial(jax.jit, donate_argnums=(0,))
def _cho_direct_gpu_f64(a: jax.Array) -> jax.Array:
    """In-place donated GPU FP64 Cholesky factorization (`L L^T = A`)."""
    return jnp.linalg.cholesky(a)


@jax.jit
def _cho_inv_lower_tile_gpu_f64(l_diag: jax.Array) -> jax.Array:
    """Invert a `(blk, blk)` lower-triangular diagonal Cholesky factor `L_kk^{-1}`."""
    eye = jnp.eye(l_diag.shape[0], dtype=jnp.float64)
    return jax.scipy.linalg.solve_triangular(l_diag, eye, lower=True)


@jax.jit
def _cho_trsm_from_inv_tile_gpu_f64(sub_tile: jax.Array, l_inv_t: jax.Array) -> jax.Array:
    """Tensor-Core exact FP64 right triangular solve `sub_tile @ L_kk^{-T}` via Ozaki-II."""
    from .tc_linalg import tc_matmul_f64

    return tc_matmul_f64(sub_tile, l_inv_t)


@jax.jit
def _cho_syrk_tile_gpu_f64(
    a_tile: jax.Array, l_i: jax.Array, l_j: jax.Array
) -> jax.Array:
    """Fixed `(blk, blk)` trailing Schur update `A_ij - L_ik @ L_jk^T` via Ozaki-II Tensor-Core FP64."""
    from .tc_linalg import tc_matmul_f64

    return a_tile - tc_matmul_f64(l_i, l_j.T)


def _cho_factor_blocked_gpu(g_mat_np: np.ndarray, blk: int = 2048) -> np.ndarray:
    """Fixed-tile right-looking GPU FP64 Cholesky via Ozaki-II INT8 Tensor-Core GEMM (< 1.2 GiB VRAM)."""
    n = g_mat_np.shape[0]
    n_blk = (n + blk - 1) // blk

    # Extract lower-triangular contiguous (blk, blk) tiles once so inner Schur updates avoid strided copies
    tiles: dict[tuple[int, int], np.ndarray] = {}
    for bi in range(n_blk):
        r0, r1 = bi * blk, min(n, (bi + 1) * blk)
        nr = r1 - r0
        for bj in range(bi + 1):
            c0, c1 = bj * blk, min(n, (bj + 1) * blk)
            nc = c1 - c0
            if nr == blk and nc == blk:
                tiles[(bi, bj)] = np.ascontiguousarray(g_mat_np[r0:r1, c0:c1], dtype=np.float64)
            else:
                buf = np.eye(blk, dtype=np.float64) if bi == bj else np.zeros((blk, blk), dtype=np.float64)
                buf[:nr, :nc] = g_mat_np[r0:r1, c0:c1]
                tiles[(bi, bj)] = buf

    for bk in range(n_blk):
        diag_np = tiles[(bk, bk)]
        l_kk_j = _cho_direct_gpu_f64(jnp.asarray(0.5 * (diag_np + diag_np.T), dtype=jnp.float64))
        l_panel_j: list[jax.Array] = []
        if bk + 1 < n_blk:
            l_inv_t_j = _cho_inv_lower_tile_gpu_f64(l_kk_j).T
            for bi in range(bk + 1, n_blk):
                sub_j = jnp.asarray(tiles[(bi, bk)], dtype=jnp.float64)
                l_panel_j.append(_cho_trsm_from_inv_tile_gpu_f64(sub_j, l_inv_t_j))
            del l_inv_t_j

        # Fetch diagonal & panel column in one batched transfer while launching trailing updates next
        panel_host = jax.device_get((l_kk_j, *l_panel_j))
        tiles[(bk, bk)] = np.asarray(panel_host[0], dtype=np.float64)
        for ii, bi in enumerate(range(bk + 1, n_blk)):
            tiles[(bi, bk)] = np.asarray(panel_host[ii + 1], dtype=np.float64)

        for jj, bj in enumerate(range(bk + 1, n_blk)):
            l_jk_j = l_panel_j[jj]
            upd_col_j: list[jax.Array] = []
            for ii in range(jj, len(l_panel_j)):
                bi = bk + 1 + ii
                a_ij_j = jnp.asarray(tiles[(bi, bj)], dtype=jnp.float64)
                upd_col_j.append(_cho_syrk_tile_gpu_f64(a_ij_j, l_panel_j[ii], l_jk_j))
            upd_col_host = jax.device_get(tuple(upd_col_j))
            for k_u, ii in enumerate(range(jj, len(l_panel_j))):
                bi = bk + 1 + ii
                tiles[(bi, bj)] = np.asarray(upd_col_host[k_u], dtype=np.float64)
        del l_panel_j, l_kk_j

    l_out = np.zeros((n, n), dtype=np.float64, order="F")
    for (bi, bj), tile_np in tiles.items():
        r0, r1 = bi * blk, min(n, (bi + 1) * blk)
        c0, c1 = bj * blk, min(n, (bj + 1) * blk)
        l_out[r0:r1, c0:c1] = tile_np[: r1 - r0, : c1 - c0]
    return l_out


def _cho_factor_blocked_gpu_resident(g_mat_np: np.ndarray, blk: int = 2048) -> jax.Array:
    """Device-resident blocked GPU FP64 Cholesky via Ozaki-II Tensor-Core GEMM (zero PCIe roundtrips)."""
    n = g_mat_np.shape[0]
    n_blk = (n + blk - 1) // blk
    tiles_j: dict[tuple[int, int], jax.Array] = {}
    for bi in range(n_blk):
        r0, r1 = bi * blk, min(n, (bi + 1) * blk)
        nr = r1 - r0
        for bj in range(bi + 1):
            c0, c1 = bj * blk, min(n, (bj + 1) * blk)
            nc = c1 - c0
            if nr == blk and nc == blk:
                buf = np.ascontiguousarray(g_mat_np[r0:r1, c0:c1], dtype=np.float64)
            else:
                buf = np.eye(blk, dtype=np.float64) if bi == bj else np.zeros((blk, blk), dtype=np.float64)
                buf[:nr, :nc] = g_mat_np[r0:r1, c0:c1]
            tiles_j[(bi, bj)] = jnp.asarray(buf, dtype=jnp.float64)

    for bk in range(n_blk):
        diag_j = tiles_j[(bk, bk)]
        l_kk_j = _cho_direct_gpu_f64(0.5 * (diag_j + diag_j.T))
        tiles_j[(bk, bk)] = l_kk_j
        if bk + 1 < n_blk:
            l_inv_t_j = _cho_inv_lower_tile_gpu_f64(l_kk_j).T
            for bi in range(bk + 1, n_blk):
                tiles_j[(bi, bk)] = _cho_trsm_from_inv_tile_gpu_f64(tiles_j[(bi, bk)], l_inv_t_j)
            del l_inv_t_j
            for bj in range(bk + 1, n_blk):
                l_jk_j = tiles_j[(bj, bk)]
                for bi in range(bj, n_blk):
                    tiles_j[(bi, bj)] = _cho_syrk_tile_gpu_f64(tiles_j[(bi, bj)], tiles_j[(bi, bk)], l_jk_j)

    l_out = jnp.zeros((n, n), dtype=jnp.float64)
    for bi in range(n_blk):
        r0, r1 = bi * blk, min(n, (bi + 1) * blk)
        nr = r1 - r0
        for bj in range(bi + 1):
            c0, c1 = bj * blk, min(n, (bj + 1) * blk)
            nc = c1 - c0
            tile = tiles_j.pop((bi, bj))[:nr, :nc]
            if bi == bj:
                tile = jnp.tril(tile)
            l_out = l_out.at[r0:r1, c0:c1].set(tile)
    return l_out


def compute_two_center_metric_np(
    aux_basis: BasisSetData,
    rqm: np.ndarray,
    *,
    normalize: bool = True,
    omega: float = 0.0,
) -> np.ndarray:
    """Compute exact FP64 2-center auxiliary metric `(P | w | Q)` for `1/r` (`omega=0`) or `erf(omega*r)/r`."""
    md = aux_basis.num_functions
    if md >= 256 and aux_basis.max_l <= 2:
        from .cuda_ffi import cuda_ffi_available, eval_2c_metric_strip_cuda

        if cuda_ffi_available():
            rqm_j = jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64)
            # Flatten full column aux primitive list once on GPU
            col_at_l, col_l_l, col_fc0_l, col_gam_l, col_ccg_l = [], [], [], [], []
            for s in range(aux_basis.num_shells):
                np_s = int(aux_basis.shell_nprim[s])
                if np_s <= 0:
                    continue
                at_s = int(aux_basis.shell_atom[s])
                lv_s = int(aux_basis.shell_l[s])
                fc_s = int(aux_basis.shell_func_start[s])
                gam_s = aux_basis.shell_exps[s, :np_s].astype(np.float64)
                cc_s = aux_basis.shell_coefs[s, :np_s].astype(np.float64)
                col_at_l.append(np.full(np_s, at_s, dtype=np.int32))
                col_l_l.append(np.full(np_s, lv_s, dtype=np.int32))
                col_fc0_l.append(np.full(np_s, fc_s, dtype=np.int32))
                col_gam_l.append(gam_s)
                col_ccg_l.append(cc_s / gam_s)
            if not col_at_l:
                return np.zeros((md, md), dtype=np.float64)
            col_aux_gpu = (
                jnp.asarray(np.concatenate(col_at_l), dtype=jnp.int32),
                jnp.asarray(np.concatenate(col_l_l), dtype=jnp.int32),
                jnp.asarray(np.concatenate(col_fc0_l), dtype=jnp.int32),
                jnp.asarray(np.concatenate(col_gam_l), dtype=jnp.float64),
                jnp.asarray(np.concatenate(col_ccg_l), dtype=jnp.float64),
            )
            max_strip_rows = max(512, min(md, (384 * 1024 * 1024) // max(md * 8, 1)))
            row_blocks, n_rows_fixed = build_aux_shell_blocks_cuda(aux_basis, max_strip_rows)
            g_mat_np = np.empty((md, md), dtype=np.float64)
            for r0, r1, row_blk_arrs in row_blocks:
                strip_j = eval_2c_metric_strip_cuda(
                    rqm_j, *row_blk_arrs, *col_aux_gpu,
                    n_rows=n_rows_fixed, md=md, normalize=normalize, omega=omega,
                )
                g_mat_np[r0:r1] = np.asarray(jax.device_get(strip_j[: r1 - r0]), dtype=np.float64)
            return 0.5 * (g_mat_np + g_mat_np.T)

    g_mat_np = np.zeros((md, md), dtype=np.float64)
    aux_grps = _shell_prims_by_l(aux_basis, rqm)

    for l_a in range(aux_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = aux_grps[l_a], aux_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l)
            num_sp = len(sh_a)
            num_prims = len(pa_idx)
            if num_prims == 0:
                continue

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            ra = ga["prim_pos"][pa_idx]
            rb = gb["prim_pos"][pb_idx]
            al = ga["prim_exp"][pa_idx]
            be = gb["prim_exp"][pb_idx]
            ca = ga["prim_coef"][pa_idx]
            cb = gb["prim_coef"][pb_idx]

            ea = hermite_e_single_center_1d_np(l_a, 0.5 / al)
            eb = hermite_e_single_center_1d_np(l_b, 0.5 / be)
            apb = al + be
            eta = (al * be) / apb
            rab = ra - rb
            r_tab = hermite_r_3d_np(l_a + l_b, eta, rab[:, 0], rab[:, 1], rab[:, 2], omega=omega)
            pref = ca * cb * (PI5 / (al * be * np.sqrt(apb)))
            scales_a = _comp_axial_scales(l_a, normalize)
            scales_b = _comp_axial_scales(l_b, normalize)

            g_prim = np.empty((num_prims, deg_a, deg_b), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    acc = np.zeros_like(al)
                    for t in range(ix + 1):
                        eat = ea.get((ix, t))
                        if eat is None:
                            continue
                        for u in range(iy + 1):
                            eau = ea.get((iy, u))
                            if eau is None:
                                continue
                            for v in range(iz_p + 1):
                                eav = ea.get((iz_p, v))
                                if eav is None:
                                    continue
                                ea_tuv = eat * eau * eav
                                for tp in range(jx + 1):
                                    ebtp = eb.get((jx, tp))
                                    if ebtp is None:
                                        continue
                                    for up in range(jy + 1):
                                        ebup = eb.get((jy, up))
                                        if ebup is None:
                                            continue
                                        for vp in range(jz + 1):
                                            ebvp = eb.get((jz, vp))
                                            if ebvp is None:
                                                continue
                                            sign = -1.0 if ((tp + up + vp) & 1) else 1.0
                                            acc += sign * ea_tuv * (ebtp * ebup * ebvp) * r_tab[(t + tp, u + up, v + vp)]
                    g_prim[:, idx_a, idx_b] = pref * (sa * scales_b[idx_b]) * acc

            if len(sp_id) == num_sp and np.array_equal(sp_id, np.arange(num_sp)):
                g_sp = g_prim
            else:
                g_sp = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
                np.add.at(g_sp, sp_id, g_prim)
            _scatter_shell_blocks_to_matrix(
                g_mat_np, g_sp,
                ga["shell_func_start"][sh_a], gb["shell_func_start"][sh_b],
                deg_a, deg_b, same_l,
            )

    return 0.5 * (g_mat_np + g_mat_np.T)


def build_coulomb_fit_data(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    rqm: np.ndarray,
    rmax: float = 16.0,
    rmaxs: float = 5.0,
    normalize: bool = True,
    timer: HierarchicalTimer | None = None,
    omega: float = 0.0,
    prefer_gpu_3c: bool = False,
) -> CoulombFitData:
    """Precompute 2-center metric G, Cholesky G^-1, and mixed-precision 3c-2e tensors (hybrid CPU/GPU)."""
    m = ao_basis.num_functions
    md = aux_basis.num_functions

    # --- 1. 2-Center Auxiliary Metric G_{kl} (Fast Vectorized C/NumPy + LAPACK dpotrf/dpotri!) ---
    if timer is not None:
        timer.start("Coulomb G matrix")
    aux_grps = _shell_prims_by_l(aux_basis, rqm)
    g_mat_np = compute_two_center_metric_np(aux_basis, rqm, normalize=normalize, omega=omega)

    if timer is not None:
        timer.start("G invert")
    use_cholesky_g = md >= 2000
    g_cho_cpu: tuple[np.ndarray, bool] | None = None
    if omega > 0.0:
        # Attenuated erf(omega*r)/r 2c metric can have near-zero tight eigenvalues; skip Cholesky and return G_mat directly
        g_mat_j = jnp.asarray(0.5 * (g_mat_np + g_mat_np.T), dtype=jnp.float64)
        g_inv_j = jnp.zeros((0, 0), dtype=jnp.float64)
        sync_g = g_mat_j
    elif use_cholesky_g:
        from .cuda_ffi import cuda_ffi_available

        has_cuda = cuda_ffi_available()
        if has_cuda and md <= 5500:
            # Direct donated GPU FP64 Cholesky for small/medium Md (<= 240 MiB VRAM)
            l_gpu = _cho_direct_gpu_f64(jnp.asarray(g_mat_np, dtype=jnp.float64))
            g_mat_j = l_gpu
            sync_g = g_mat_j
        elif has_cuda and md <= 11500:
            # Device-resident Tensor-Core Ozaki-II blocked Cholesky (3-4x faster than cuSolver dpotrf!)
            l_gpu = _cho_factor_blocked_gpu_resident(g_mat_np, blk=2048)
            g_mat_j = l_gpu
            sync_g = g_mat_j
        elif has_cuda:
            # Host-paged Tensor-Core Ozaki-II blocked GPU FP64 Cholesky for huge Md (e.g. Crambin Md=18489)
            l_np = _cho_factor_blocked_gpu(g_mat_np, blk=2048)
            g_cho_cpu = (l_np, True)
            g_mat_j = jnp.zeros((0, 0), dtype=jnp.float64)
            sync_g = None
        else:
            c_fac = cho_factor(g_mat_np, lower=True, check_finite=False)
            if md >= 8000:
                g_cho_cpu = c_fac
                g_mat_j = jnp.zeros((0, 0), dtype=jnp.float64)
                sync_g = None
            else:
                g_mat_j = jnp.asarray(c_fac[0], dtype=jnp.float64)
                sync_g = g_mat_j
        g_inv_j = jnp.zeros((0, 0), dtype=jnp.float64)
    else:
        c_fac = cho_factor(g_mat_np, lower=True, check_finite=False)
        g_inv_np = cho_solve(c_fac, np.eye(md, dtype=np.float64), check_finite=False)
        g_inv_np = 0.5 * (g_inv_np + g_inv_np.T)
        g_mat_j = jnp.asarray(g_mat_np, dtype=jnp.float64)
        g_inv_j = jnp.asarray(g_inv_np, dtype=jnp.float64)
        sync_g = g_inv_j
    if timer is not None:
        timer.pause("G invert", sync_after=sync_g)
        timer.pause("Coulomb G matrix")

    # --- 2. 3-Center Integrals (mu nu | k): CPU fast-path when small, unified 3-bucket GPU when large ---
    if timer is not None:
        timer.start("Coulomb precalc")
    diff_at = rqm[:, None, :] - rqm[None, :, :]
    d2_at = np.sum(diff_at * diff_at, axis=-1)
    atmin = ao_basis.atmin
    mu_at = (atmin[:, None] * atmin[None, :]) / (atmin[:, None] + atmin[None, :])
    neighbor_atoms = (mu_at * d2_at) < rmax

    ao_grps = _shell_prims_by_l(ao_basis, rqm)
    use_cpu_3c = (m * md) <= (4_000 if prefer_gpu_3c else 60_000)

    aux_info = {}
    exp_aux_off = 0
    for l_c in range(aux_basis.max_l + 1):
        gc = aux_grps[l_c]
        if gc["num_shells"] > 0:
            assert int(gc["shell_func_start"][0]) == exp_aux_off, (
                f"Expected contiguous l={l_c} aux offset {exp_aux_off}, got {gc['shell_func_start'][0]}"
            )
            exp_aux_off += gc["num_shells"] * ANG_DEG[l_c]
            aux_info[l_c] = {
                "num_shells": gc["num_shells"],
                "func_start0": int(gc["shell_func_start"][0]),
                "prim_local_sh": gc["prim_local_sh"],
                "all_single_prim": len(gc["prim_local_sh"]) == gc["num_shells"],
                "rc_np": gc["prim_pos"],
                "gamma_np": gc["prim_exp"],
                "cc_np": gc["prim_coef"],
            }

    kkind_d_parts: list[np.ndarray] = []
    cool_d_parts: list[np.ndarray] = []
    kkind_s_parts: list[np.ndarray] = []
    cool_s_parts: list[np.ndarray] = []

    gpu_buckets: dict[str, dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]] = {
        "tight": {1: [], 2: [], 4: []},
        "loose": {1: [], 2: [], 4: []},
    }
    _bucket_l_map = {(0, 0): 1, (1, 0): 1, (2, 0): 2, (1, 1): 2, (2, 1): 4, (2, 2): 4}
    _bucket_q_map = {1: 3, 2: 9, 4: 36}
    _bucket_b_map = {1: 256, 2: 256, 4: 128}
    mm_tot = (m * (m + 1)) // 2

    from .cuda_ffi import cuda_ffi_available

    can_cuda_direct = (
        (not use_cpu_3c)
        and (omega == 0.0)
        and (ao_basis.max_l <= 2)
        and (aux_basis.max_l <= 2)
        and cuda_ffi_available()
    )
    cuda_tight_direct = False
    cuda_loose_direct = False
    cuda_tight_parts: list[tuple[np.ndarray, ...]] = []
    cuda_loose_parts: list[tuple[np.ndarray, ...]] = []

    def _mark_unique_kk(
        used_mask: np.ndarray,
        ga: dict[str, Any],
        gb: dict[str, Any],
        sh_a: np.ndarray,
        sh_b: np.ndarray,
        sp_id: np.ndarray,
        sel: np.ndarray,
        deg_a: int,
        deg_b: int,
        same_l: bool,
    ) -> None:
        if len(sel) == 0:
            return
        act_sp = np.unique(sp_id[sel])
        sa = sh_a[act_sp]
        sb = sh_b[act_sp]
        fa_s = ga["shell_func_start"][sa]
        fb_s = gb["shell_func_start"][sb]
        diff_sh = (sa != sb) if same_l else None
        for idx_a in range(deg_a):
            i_fn = fa_s + idx_a
            for idx_b in range(deg_b):
                j_fn = fb_s + idx_b
                if same_l and idx_a < idx_b:
                    assert diff_sh is not None
                    im = i_fn[diff_sh]
                    jm = j_fn[diff_sh]
                    if len(im) > 0:
                        used_mask[im + ((2 * m - jm - 1) * jm) // 2] = True
                else:
                    used_mask[i_fn + ((2 * m - j_fn - 1) * j_fn) // 2] = True

    def _pack_gpu_bucket_entry(
        reg_name: str,
        l_a: int,
        l_b: int,
        same_l: bool,
        ga: dict[str, Any],
        gb: dict[str, Any],
        sh_a: np.ndarray,
        sh_b: np.ndarray,
        sp_id: np.ndarray,
        ra_all: np.ndarray,
        rb_all: np.ndarray,
        al_all: np.ndarray,
        be_all: np.ndarray,
        ca_all: np.ndarray,
        cb_all: np.ndarray,
        rexp: np.ndarray,
        sel: np.ndarray,
    ) -> None:
        n_sel = len(sel)
        if n_sel == 0:
            return
        l_ab_max = _bucket_l_map[(l_a, l_b)]
        q_bucket = _bucket_q_map[l_ab_max]
        tuv_idx_map = _TUV_INDEX_BY_L[l_ab_max]
        scales_a = _comp_axial_scales(l_a, normalize)
        scales_b = _comp_axial_scales(l_b, normalize)
        sel_sp = sp_id[sel]
        act_sh_a = sh_a[sel_sp]
        act_sh_b = sh_b[sel_sp]
        fa_s = ga["shell_func_start"][act_sh_a]
        fb_s = gb["shell_func_start"][act_sh_b]
        ra_s, rb_s = ra_all[sel], rb_all[sel]
        al_s, be_s = al_all[sel], be_all[sel]
        p_s = al_s + be_s
        inv_p = 1.0 / p_s
        p_pos = (al_s[:, None] * ra_s + be_s[:, None] * rb_s) * inv_p[:, None]
        pref_base = ca_all[sel] * cb_all[sel] * np.exp(-rexp[sel])

        ex = hermite_e_1d_np(l_a, l_b, p_pos[:, 0] - ra_s[:, 0], p_pos[:, 0] - rb_s[:, 0], 0.5 * inv_p)
        ey = hermite_e_1d_np(l_a, l_b, p_pos[:, 1] - ra_s[:, 1], p_pos[:, 1] - rb_s[:, 1], 0.5 * inv_p)
        ez = hermite_e_1d_np(l_a, l_b, p_pos[:, 2] - ra_s[:, 2], p_pos[:, 2] - rb_s[:, 2], 0.5 * inv_p)

        e_ab = np.zeros((n_sel, q_bucket, len(tuv_idx_map)), dtype=np.float64)
        kk_ab = np.full((n_sel, q_bucket), -1, dtype=np.int32)
        q_idx = 0
        diff_sh = (act_sh_a != act_sh_b) if same_l else None
        for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
            sa = scales_a[idx_a]
            for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                need_mask = same_l and idx_a < idx_b
                sab_pref = pref_base * (sa * scales_b[idx_b])
                i_fn = fa_s + idx_a
                j_fn = fb_s + idx_b
                kk_q = i_fn + ((2 * m - j_fn - 1) * j_fn) // 2
                if need_mask:
                    assert diff_sh is not None
                    sab_pref = np.where(diff_sh, sab_pref, 0.0)
                    kk_ab[:, q_idx] = np.where(diff_sh, kk_q, -1)
                else:
                    kk_ab[:, q_idx] = kk_q
                for t in range(ix + jx + 1):
                    ext = ex.get((ix, jx, t))
                    if ext is None:
                        continue
                    for u in range(iy + jy + 1):
                        eyu = ey.get((iy, jy, u))
                        if eyu is None:
                            continue
                        exy = ext * eyu
                        for v in range(iz_p + jz + 1):
                            ezv = ez.get((iz_p, jz, v))
                            if ezv is None:
                                continue
                            e_ab[:, q_idx, tuv_idx_map[(t, u, v)]] = sab_pref * exy * ezv
                q_idx += 1

        gpu_buckets[reg_name][l_ab_max].append((p_pos, p_s, e_ab, kk_ab))

    def _pack_cuda_direct_entry(
        dst_list: list[tuple[np.ndarray, ...]],
        l_a: int,
        l_b: int,
        same_l: bool,
        ga: dict[str, Any],
        gb: dict[str, Any],
        sh_a: np.ndarray,
        sh_b: np.ndarray,
        sp_id: np.ndarray,
        al_all: np.ndarray,
        be_all: np.ndarray,
        ca_all: np.ndarray,
        cb_all: np.ndarray,
        sel: np.ndarray,
    ) -> None:
        n_sel = len(sel)
        if n_sel == 0:
            return
        sp_s = sp_id[sel]
        act_sh_a = sh_a[sp_s]
        act_sh_b = sh_b[sp_s]
        same_sh = (act_sh_a == act_sh_b) if same_l else np.zeros(n_sel, dtype=bool)
        dst_list.append((
            ga["shell_atom"][act_sh_a].astype(np.int32),
            gb["shell_atom"][act_sh_b].astype(np.int32),
            np.full(n_sel, l_a, dtype=np.int32),
            np.full(n_sel, l_b, dtype=np.int32),
            ga["shell_func_start"][act_sh_a].astype(np.int32),
            gb["shell_func_start"][act_sh_b].astype(np.int32),
            same_sh.astype(np.int32),
            al_all[sel].astype(np.float64),
            be_all[sel].astype(np.float64),
            (ca_all[sel] * cb_all[sel]).astype(np.float64),
        ))

    if can_cuda_direct:
        # Fast pre-pass: classify Tier 1/2/3 BEFORE building any Hermite E_ab tables!
        # Saves ~10 GB host RAM and ~5 s setup on Tier-3 molecules (Olestra/Crambin).
        used_tight = np.zeros(mm_tot, dtype=bool)
        used_loose = np.zeros(mm_tot, dtype=bool)
        screened_blocks: list[tuple[Any, ...]] = []
        for l_a in range(ao_basis.max_l + 1):
            for l_b in range(l_a + 1):
                ga, gb = ao_grps[l_a], ao_grps[l_b]
                if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                    continue
                same_l = l_a == l_b
                na, nb = ga["num_shells"], gb["num_shells"]
                if same_l:
                    ia, ib = np.tril_indices(na)
                else:
                    ia_m, ib_m = np.meshgrid(np.arange(na), np.arange(nb), indexing="ij")
                    ia, ib = ia_m.ravel(), ib_m.ravel()
                keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
                allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
                if len(allowed_sp) == 0:
                    continue
                pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(
                    ga, gb, same_l, allowed_shell_pairs=allowed_sp
                )
                ra_all = ga["prim_pos"][pa_idx]
                rb_all = gb["prim_pos"][pb_idx]
                al_all = ga["prim_exp"][pa_idx]
                be_all = gb["prim_exp"][pb_idx]
                ca_all = ga["prim_coef"][pa_idx]
                cb_all = gb["prim_coef"][pb_idx]
                rab = ra_all - rb_all
                rexp = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
                sel_t = np.where(rexp < rmaxs)[0]
                sel_l = np.where((rexp >= rmaxs) & (rexp < rmax))[0]
                if len(sel_t) == 0 and len(sel_l) == 0:
                    continue
                deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                _mark_unique_kk(used_tight, ga, gb, sh_a, sh_b, sp_id, sel_t, deg_a, deg_b, same_l)
                _mark_unique_kk(used_loose, ga, gb, sh_a, sh_b, sp_id, sel_l, deg_a, deg_b, same_l)
                screened_blocks.append((
                    l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
                    ra_all, rb_all, al_all, be_all, ca_all, cb_all, rexp, sel_t, sel_l,
                ))

        n_u_t_est = int(np.count_nonzero(used_tight))
        n_u_l_est = int(np.count_nonzero(used_loose))
        est_t_bytes = n_u_t_est * md * 8
        est_d_bytes = est_t_bytes + n_u_l_est * md * 4
        cuda_tight_direct = est_t_bytes > GPU_COULOMB_VRAM_BUDGET
        cuda_loose_direct = est_d_bytes > GPU_COULOMB_VRAM_BUDGET

        for (
            l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
            ra_all, rb_all, al_all, be_all, ca_all, cb_all, rexp, sel_t, sel_l,
        ) in screened_blocks:
            if cuda_tight_direct:
                _pack_cuda_direct_entry(
                    cuda_tight_parts, l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
                    al_all, be_all, ca_all, cb_all, sel_t,
                )
            else:
                _pack_gpu_bucket_entry(
                    "tight", l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
                    ra_all, rb_all, al_all, be_all, ca_all, cb_all, rexp, sel_t,
                )
            if cuda_loose_direct:
                _pack_cuda_direct_entry(
                    cuda_loose_parts, l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
                    al_all, be_all, ca_all, cb_all, sel_l,
                )
            else:
                _pack_gpu_bucket_entry(
                    "loose", l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
                    ra_all, rb_all, al_all, be_all, ca_all, cb_all, rexp, sel_l,
                )
    else:
        for l_a in range(ao_basis.max_l + 1):
            for l_b in range(l_a + 1):
                ga, gb = ao_grps[l_a], ao_grps[l_b]
                if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                    continue
                same_l = l_a == l_b
                na, nb = ga["num_shells"], gb["num_shells"]
                if same_l:
                    ia, ib = np.tril_indices(na)
                else:
                    ia_m, ib_m = np.meshgrid(np.arange(na), np.arange(nb), indexing="ij")
                    ia, ib = ia_m.ravel(), ib_m.ravel()

                keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
                allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
                if len(allowed_sp) == 0:
                    continue

                pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(
                    ga, gb, same_l, allowed_shell_pairs=allowed_sp
                )
                ra_all = ga["prim_pos"][pa_idx]
                rb_all = gb["prim_pos"][pb_idx]
                al_all = ga["prim_exp"][pa_idx]
                be_all = gb["prim_exp"][pb_idx]
                ca_all = ga["prim_coef"][pa_idx]
                cb_all = gb["prim_coef"][pb_idx]

                rab = ra_all - rb_all
                d2 = np.sum(rab * rab, axis=-1)
                rexp = (al_all * be_all / (al_all + be_all)) * d2

                use_cpu_pair = use_cpu_3c or (l_a >= 3) or (aux_basis.max_l > 2)

                for reg_name, mask_reg, np_dtype, k_list, c_list in (
                    ("tight", rexp < rmaxs, np.float64, kkind_d_parts, cool_d_parts),
                    ("loose", (rexp >= rmaxs) & (rexp < rmax), np.float32, kkind_s_parts, cool_s_parts),
                ):
                    sel = np.where(mask_reg)[0]
                    if len(sel) == 0:
                        continue

                    deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                    n_sel = len(sel)

                    if use_cpu_pair:
                        active_sp, inv_sp = np.unique(sp_id[sel], return_inverse=True)
                        n_act_sp = len(active_sp)
                        sp_3c = np.zeros((n_act_sp, deg_a, deg_b, md), dtype=np_dtype)
                        cpu_b_blk = 2048
                        for b0 in range(0, n_sel, cpu_b_blk):
                            b1 = min(b0 + cpu_b_blk, n_sel)
                            sel_b = sel[b0:b1]
                            inv_b = inv_sp[b0:b1]
                            nb_cur = b1 - b0
                            for l_c, adev in aux_info.items():
                                deg_c = ANG_DEG[l_c]
                                c0 = adev["func_start0"]
                                blk_np = _eval_3c_prim_chunk_np(
                                    l_a, l_b, l_c, normalize, np_dtype,
                                    ra_all[sel_b], rb_all[sel_b], al_all[sel_b], be_all[sel_b], ca_all[sel_b], cb_all[sel_b],
                                    adev["rc_np"], adev["gamma_np"], adev["cc_np"],
                                    omega=omega,
                                )
                                if adev["all_single_prim"]:
                                    flat_c = blk_np.reshape((nb_cur, deg_a, deg_b, adev["num_shells"] * deg_c))
                                else:
                                    sh_buf = np.zeros((nb_cur, deg_a, deg_b, adev["num_shells"], deg_c), dtype=np_dtype)
                                    np.add.at(sh_buf, (slice(None), slice(None), slice(None), adev["prim_local_sh"], slice(None)), blk_np)
                                    flat_c = sh_buf.reshape((nb_cur, deg_a, deg_b, adev["num_shells"] * deg_c))
                                np.add.at(sp_3c[:, :, :, c0 : c0 + adev["num_shells"] * deg_c], inv_b, flat_c)

                        act_sh_a = sh_a[active_sp]
                        act_sh_b = sh_b[active_sp]
                        fa_s = ga["shell_func_start"][act_sh_a]
                        fb_s = gb["shell_func_start"][act_sh_b]
                        if same_l:
                            diag_mask = act_sh_a == act_sh_b
                            off_mask = ~diag_mask
                            if np.any(diag_mask):
                                ca_tril, cb_tril = np.tril_indices(deg_a)
                                i_fn = fa_s[diag_mask, None] + ca_tril[None, :]
                                j_fn = fb_s[diag_mask, None] + cb_tril[None, :]
                                kk = i_fn + ((2 * m - j_fn - 1) * j_fn) // 2
                                vals = sp_3c[diag_mask][:, ca_tril, cb_tril, :]
                                k_list.append(kk.reshape(-1).astype(np.int32))
                                c_list.append(vals.reshape(-1, md))
                            if np.any(off_mask):
                                ca_grid, cb_grid = np.meshgrid(np.arange(deg_a), np.arange(deg_b), indexing="ij")
                                ca_r, cb_r = ca_grid.ravel(), cb_grid.ravel()
                                i_fn = fa_s[off_mask, None] + ca_r[None, :]
                                j_fn = fb_s[off_mask, None] + cb_r[None, :]
                                kk = i_fn + ((2 * m - j_fn - 1) * j_fn) // 2
                                vals = sp_3c[off_mask].reshape(-1, md)
                                k_list.append(kk.reshape(-1).astype(np.int32))
                                c_list.append(vals)
                        else:
                            ca_grid, cb_grid = np.meshgrid(np.arange(deg_a), np.arange(deg_b), indexing="ij")
                            ca_r, cb_r = ca_grid.ravel(), cb_grid.ravel()
                            i_fn = fa_s[:, None] + ca_r[None, :]
                            j_fn = fb_s[:, None] + cb_r[None, :]
                            kk = i_fn + ((2 * m - j_fn - 1) * j_fn) // 2
                            vals = sp_3c.reshape(-1, md)
                            k_list.append(kk.reshape(-1).astype(np.int32))
                            c_list.append(vals)
                    else:
                        _pack_gpu_bucket_entry(
                            reg_name, l_a, l_b, same_l, ga, gb, sh_a, sh_b, sp_id,
                            ra_all, rb_all, al_all, be_all, ca_all, cb_all, rexp, sel,
                        )

    kk_bucket_step = 256 if mm_tot <= 8192 else 2048

    def _bucket_pad_unique_kk(unique_kk: np.ndarray) -> tuple[np.ndarray, int]:
        """Pad unique packed indices up to a clean bucket (<= mm_tot) with strictly unique unused indices."""
        n_u = len(unique_kk)
        n_pad = min(mm_tot, ((n_u + kk_bucket_step - 1) // kk_bucket_step) * kk_bucket_step)
        if n_pad <= n_u:
            return unique_kk.astype(np.int32, copy=False), n_u
        used = np.zeros(mm_tot, dtype=bool)
        used[unique_kk] = True
        pad_idx = np.flatnonzero(~used)[: n_pad - n_u].astype(np.int32)
        return np.concatenate([unique_kk.astype(np.int32, copy=False), pad_idx]), n_pad

    if use_cpu_3c:
        if kkind_d_parts:
            kkind_d_np = np.concatenate(kkind_d_parts)
            cool_d_np = np.concatenate(cool_d_parts, axis=0)
            order_d = np.argsort(kkind_d_np)
            kk_d_sorted = kkind_d_np[order_d]
            kk_d_pad, n_d_pad = _bucket_pad_unique_kk(kk_d_sorted)
            cool_d_t = np.zeros((md, n_d_pad), dtype=np.float64)
            cool_d_t[:, : len(kk_d_sorted)] = cool_d_np[order_d].T
            kkind_d_j = jnp.asarray(kk_d_pad, dtype=jnp.int32)
            cool_d_j = jnp.asarray(cool_d_t, dtype=jnp.float64)
        else:
            kkind_d_j = jnp.zeros((0,), dtype=jnp.int32)
            cool_d_j = jnp.zeros((md, 0), dtype=jnp.float64)

        if kkind_s_parts:
            kkind_s_np = np.concatenate(kkind_s_parts)
            cool_s_np = np.concatenate(cool_s_parts, axis=0)
            order_s = np.argsort(kkind_s_np)
            kk_s_sorted = kkind_s_np[order_s]
            kk_s_pad, n_s_pad = _bucket_pad_unique_kk(kk_s_sorted)
            cool_s_t = np.zeros((md, n_s_pad), dtype=np.float32)
            cool_s_t[:, : len(kk_s_sorted)] = cool_s_np[order_s].T
            kkind_s_j = jnp.asarray(kk_s_pad, dtype=jnp.int32)
            cool_s_j = jnp.asarray(cool_s_t, dtype=jnp.float32)
        else:
            kkind_s_j = jnp.zeros((0,), dtype=jnp.int32)
            cool_s_j = jnp.zeros((md, 0), dtype=jnp.float32)
    else:
        def _prep_aux(lv: int):
            if lv not in aux_info:
                return (
                    False, True, 0,
                    jnp.zeros((0, 3), dtype=jnp.float64),
                    jnp.zeros((0,), dtype=jnp.float64),
                    jnp.zeros((0,), dtype=jnp.float64),
                    jnp.zeros((0,), dtype=jnp.int32),
                )
            a = aux_info[lv]
            return (
                True, a["all_single_prim"], a["num_shells"],
                jnp.asarray(a["rc_np"], dtype=jnp.float64),
                jnp.asarray(a["gamma_np"], dtype=jnp.float64),
                jnp.asarray(a["cc_np"], dtype=jnp.float64),
                jnp.asarray(a["prim_local_sh"], dtype=jnp.int32),
            )

        has_s, sp_s, n_sh_s, rc_s, g_s, cc_s, psh_s = _prep_aux(0)
        has_p, sp_p, n_sh_p, rc_p, g_p, cc_p, psh_p = _prep_aux(1)
        has_d, sp_d, n_sh_d, rc_d, g_d, cc_d, psh_d = _prep_aux(2)

        def _count_unique(reg_name: str) -> int:
            buckets = gpu_buckets[reg_name]
            valid_chunks = [kk[kk >= 0] for lst in buckets.values() for (_, _, _, kk) in lst]
            valid_chunks = [v for v in valid_chunks if len(v) > 0]
            if not valid_chunks:
                return 0
            return len(np.unique(np.concatenate(valid_chunks)))

        n_u_tight = _count_unique("tight")
        n_u_loose = _count_unique("loose")
        est_tight_bytes = n_u_tight * md * 8
        est_dense_bytes = est_tight_bytes + n_u_loose * md * 4

        def _build_region_gpu(reg_name: str, out_dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
            buckets = gpu_buckets[reg_name]
            valid_chunks = [kk[kk >= 0] for lst in buckets.values() for (_, _, _, kk) in lst]
            valid_chunks = [v for v in valid_chunks if len(v) > 0]
            if not valid_chunks:
                return jnp.zeros((0,), dtype=jnp.int32), jnp.zeros((md, 0), dtype=out_dtype)

            unique_kk = np.unique(np.concatenate(valid_chunks))
            # Bucket-pad unique pair dimension (with strictly unique unused indices and zero columns)
            # so MD/NEB/IRC steps keep constant shapes for _strip_and_transpose_3c and RI-J kernels!
            kk_padded, n_unique_pad = _bucket_pad_unique_kk(unique_kk)
            kkind_j = jnp.asarray(kk_padded, dtype=jnp.int32)
            cool_acc = jnp.zeros((n_unique_pad + 1, md), dtype=out_dtype)

            for l_ab_max in (1, 2, 4):
                entries = buckets[l_ab_max]
                if not entries:
                    continue
                p_pos_c = np.concatenate([e[0] for e in entries], axis=0)
                p_exp_c = np.concatenate([e[1] for e in entries], axis=0)
                e_ab_c = np.concatenate([e[2] for e in entries], axis=0)
                kk_c = np.concatenate([e[3] for e in entries], axis=0)

                dst_col = np.full(kk_c.shape, n_unique_pad, dtype=np.int32)
                v_mask = kk_c >= 0
                dst_col[v_mask] = np.searchsorted(unique_kk, kk_c[v_mask]).astype(np.int32)

                b_size = _bucket_b_map[l_ab_max]
                n_tot = len(p_pos_c)
                n_chunks_raw = (n_tot + b_size - 1) // b_size
                n_chunks = ((n_chunks_raw + 3) // 4) * 4
                pad = n_chunks * b_size - n_tot
                if pad > 0:
                    p_pos_c = np.pad(p_pos_c, ((0, pad), (0, 0)), constant_values=0.0)
                    p_exp_c = np.pad(p_exp_c, (0, pad), constant_values=1.0)
                    e_ab_c = np.pad(e_ab_c, ((0, pad), (0, 0), (0, 0)), constant_values=0.0)
                    dst_col = np.pad(dst_col, ((0, pad), (0, 0)), constant_values=n_unique_pad)

                q_b = e_ab_c.shape[1]
                m_b = e_ab_c.shape[2]
                cool_acc = _accum_3c_bucket_gpu(
                    l_ab_max, normalize, out_dtype,
                    has_s, has_p, has_d, sp_s, sp_p, sp_d, n_sh_s, n_sh_p, n_sh_d,
                    cool_acc,
                    jnp.asarray(p_pos_c.reshape((n_chunks, b_size, 3)), dtype=jnp.float64),
                    jnp.asarray(p_exp_c.reshape((n_chunks, b_size)), dtype=jnp.float64),
                    jnp.asarray(e_ab_c.reshape((n_chunks, b_size, q_b, m_b)), dtype=jnp.float64),
                    jnp.asarray(dst_col.reshape((n_chunks, b_size, q_b)), dtype=jnp.int32),
                    rc_s, g_s, cc_s, psh_s,
                    rc_p, g_p, cc_p, psh_p,
                    rc_d, g_d, cc_d, psh_d,
                    omega=omega,
                )

            cool_t = _strip_and_transpose_3c(cool_acc, n_unique_pad)
            del cool_acc
            return kkind_j, cool_t

        def _pack_direct_regions(reg_specs: tuple[tuple[str, jnp.dtype], ...]) -> DirectCoulomb3cData:
            k_max = max(int(rc_s.shape[0]), int(rc_p.shape[0]), int(rc_d.shape[0]), 1)
            direct_b_map = {
                1: 128 if k_max > 2500 else 256,
                2: 128 if k_max > 2500 else 256,
                4: 64 if k_max > 2500 else 128,
            }
            raw_regions: list[tuple[int, jnp.dtype, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            total_bucket_bytes = 0
            for rn, target_dt in reg_specs:
                np_dt = np.float64 if target_dt == jnp.float64 else np.float32
                for l_ab_max in (1, 2, 4):
                    entries = gpu_buckets[rn][l_ab_max]
                    if not entries:
                        continue
                    p_pos_c = np.concatenate([e[0] for e in entries], axis=0).astype(np_dt, copy=False)
                    p_exp_c = np.concatenate([e[1] for e in entries], axis=0).astype(np_dt, copy=False)
                    e_ab_c = np.concatenate([e[2] for e in entries], axis=0).astype(np_dt, copy=False)
                    kk_c = np.concatenate([e[3] for e in entries], axis=0)
                    total_bucket_bytes += p_pos_c.nbytes + p_exp_c.nbytes + e_ab_c.nbytes + kk_c.nbytes
                    raw_regions.append((l_ab_max, target_dt, p_pos_c, p_exp_c, e_ab_c, kk_c))

            keep_on_gpu = total_bucket_bytes <= GPU_DIRECT_BUCKET_VRAM_BUDGET
            packed_buckets: list[tuple[int, jnp.dtype, bool, tuple[tuple[np.ndarray | jax.Array, ...], ...]]] = []
            for l_ab_max, work_dt, p_pos_c, p_exp_c, e_ab_c, kk_c in raw_regions:
                b_size = direct_b_map[l_ab_max]
                n_tot = len(p_pos_c)
                n_chunks = (n_tot + b_size - 1) // b_size
                pad = n_chunks * b_size - n_tot
                if pad > 0:
                    p_pos_c = np.pad(p_pos_c, ((0, pad), (0, 0)), constant_values=0.0)
                    p_exp_c = np.pad(p_exp_c, (0, pad), constant_values=1.0)
                    e_ab_c = np.pad(e_ab_c, ((0, pad), (0, 0), (0, 0)), constant_values=0.0)
                    kk_c = np.pad(kk_c, ((0, pad), (0, 0)), constant_values=-1)
                q_b = e_ab_c.shape[1]
                m_b = e_ab_c.shape[2]
                p_pos_r = p_pos_c.reshape(n_chunks, b_size, 3)
                p_exp_r = p_exp_c.reshape(n_chunks, b_size)
                e_ab_r = e_ab_c.reshape(n_chunks, b_size, q_b, m_b)
                kk_r = kk_c.reshape(n_chunks, b_size, q_b)

                if keep_on_gpu:
                    super_chunks: tuple[tuple[np.ndarray | jax.Array, ...], ...] = (
                        (
                            jnp.asarray(p_pos_r, dtype=work_dt),
                            jnp.asarray(p_exp_r, dtype=work_dt),
                            jnp.asarray(e_ab_r, dtype=work_dt),
                            jnp.asarray(kk_r, dtype=jnp.int32),
                        ),
                    )
                else:
                    bytes_per_chunk = max(1, (p_pos_r[0].nbytes + p_exp_r[0].nbytes + e_ab_r[0].nbytes + kk_r[0].nbytes))
                    s_step = max(1, min(n_chunks, (64 * 1024 * 1024) // bytes_per_chunk))
                    sc_list = []
                    for s0 in range(0, n_chunks, s_step):
                        s1 = min(n_chunks, s0 + s_step)
                        sc_list.append((
                            np.ascontiguousarray(p_pos_r[s0:s1]),
                            np.ascontiguousarray(p_exp_r[s0:s1]),
                            np.ascontiguousarray(e_ab_r[s0:s1]),
                            np.ascontiguousarray(kk_r[s0:s1], dtype=np.int32),
                        ))
                    super_chunks = tuple(sc_list)
                packed_buckets.append((l_ab_max, work_dt, keep_on_gpu, super_chunks))

            return DirectCoulomb3cData(
                normalize=normalize,
                has_s=has_s, has_p=has_p, has_d=has_d,
                sp_s=sp_s, sp_p=sp_p, sp_d=sp_d,
                n_sh_s=n_sh_s, n_sh_p=n_sh_p, n_sh_d=n_sh_d,
                rc_s=rc_s, g_s=g_s, cc_s=cc_s, psh_s=psh_s,
                rc_p=rc_p, g_p=g_p, cc_p=cc_p, psh_p=psh_p,
                rc_d=rc_d, g_d=g_d, cc_d=cc_d, psh_d=psh_d,
                buckets=tuple(packed_buckets),
            )

        def _pack_cuda_direct_data(
            tight_parts: list[tuple[np.ndarray, ...]],
            loose_parts: list[tuple[np.ndarray, ...]],
        ) -> DirectCoulomb3cData:
            def _cat_pairs(parts: list[tuple[np.ndarray, ...]]) -> tuple[jax.Array, ...] | None:
                if not parts:
                    return None
                return tuple(
                    jnp.asarray(np.concatenate([p[i] for p in parts], axis=0), dtype=jnp.int32 if i < 7 else jnp.float64)
                    for i in range(10)
                )

            f_aux_at_c, f_aux_lc, f_aux_fc0, f_aux_gam, f_aux_ccg = [], [], [], [], []
            for l_c in range(aux_basis.max_l + 1):
                gc = aux_grps[l_c]
                if gc["num_shells"] == 0:
                    continue
                psh = gc["prim_local_sh"]
                gam_np = gc["prim_exp"].astype(np.float64)
                cc_np = gc["prim_coef"].astype(np.float64)
                f_aux_at_c.append(gc["shell_atom"][psh].astype(np.int32))
                f_aux_lc.append(np.full(len(psh), l_c, dtype=np.int32))
                f_aux_fc0.append(gc["shell_func_start"][psh].astype(np.int32))
                f_aux_gam.append(gam_np)
                f_aux_ccg.append(cc_np / gam_np)

            cuda_aux = (
                jnp.asarray(np.concatenate(f_aux_at_c, axis=0), dtype=jnp.int32),
                jnp.asarray(np.concatenate(f_aux_lc, axis=0), dtype=jnp.int32),
                jnp.asarray(np.concatenate(f_aux_fc0, axis=0), dtype=jnp.int32),
                jnp.asarray(np.concatenate(f_aux_gam, axis=0), dtype=jnp.float64),
                jnp.asarray(np.concatenate(f_aux_ccg, axis=0), dtype=jnp.float64),
            )
            return DirectCoulomb3cData(
                normalize=normalize,
                has_s=has_s, has_p=has_p, has_d=has_d,
                sp_s=sp_s, sp_p=sp_p, sp_d=sp_d,
                n_sh_s=n_sh_s, n_sh_p=n_sh_p, n_sh_d=n_sh_d,
                rc_s=rc_s, g_s=g_s, cc_s=cc_s, psh_s=psh_s,
                rc_p=rc_p, g_p=g_p, cc_p=cc_p, psh_p=psh_p,
                rc_d=rc_d, g_d=g_d, cc_d=cc_d, psh_d=psh_d,
                buckets=(),
                cuda_rqm=jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64),
                cuda_aux=cuda_aux,
                cuda_tight_pairs=_cat_pairs(tight_parts),
                cuda_loose_pairs=_cat_pairs(loose_parts),
            )

        direct_3c: DirectCoulomb3cData | None = None
        if can_cuda_direct and (cuda_tight_direct or cuda_loose_direct):
            if cuda_tight_direct:
                kkind_d_j = jnp.zeros((0,), dtype=jnp.int32)
                cool_d_j = jnp.zeros((md, 0), dtype=jnp.float64)
            else:
                kkind_d_j, cool_d_j = _build_region_gpu("tight", jnp.float64)
            kkind_s_j = jnp.zeros((0,), dtype=jnp.int32)
            cool_s_j = jnp.zeros((md, 0), dtype=jnp.float32)
            direct_3c = _pack_cuda_direct_data(
                cuda_tight_parts if cuda_tight_direct else [],
                cuda_loose_parts if cuda_loose_direct else [],
            )
        elif est_dense_bytes <= GPU_COULOMB_VRAM_BUDGET:
            # Tier 1: Both tight (FP64) and loose (FP32) precomputed in VRAM
            kkind_d_j, cool_d_j = _build_region_gpu("tight", jnp.float64)
            kkind_s_j, cool_s_j = _build_region_gpu("loose", jnp.float32)
        elif est_tight_bytes <= GPU_COULOMB_VRAM_BUDGET:
            # Tier 2: Precomputed tight (FP64) in VRAM + matrix-free direct FP32 loose
            kkind_d_j, cool_d_j = _build_region_gpu("tight", jnp.float64)
            kkind_s_j = jnp.zeros((0,), dtype=jnp.int32)
            cool_s_j = jnp.zeros((md, 0), dtype=jnp.float32)
            direct_3c = _pack_direct_regions((("loose", jnp.float32),))
        else:
            # Tier 3: Full matrix-free direct with FP64-capable tight + FP32 loose
            kkind_d_j = jnp.zeros((0,), dtype=jnp.int32)
            cool_d_j = jnp.zeros((md, 0), dtype=jnp.float64)
            kkind_s_j = jnp.zeros((0,), dtype=jnp.int32)
            cool_s_j = jnp.zeros((md, 0), dtype=jnp.float32)
            direct_3c = _pack_direct_regions((("tight", jnp.float64), ("loose", jnp.float32)))

    if timer is not None:
        timer.pause("Coulomb precalc", sync_after=(cool_d_j, cool_s_j))

    return CoulombFitData(
        m=m,
        md=md,
        g_mat=g_mat_j,
        g_inv=g_inv_j,
        kkind_d=kkind_d_j,
        cool_d=cool_d_j,
        kkind_s=kkind_s_j,
        cool_s=cool_s_j,
        direct=direct_3c if not use_cpu_3c else None,
        use_cholesky_g=use_cholesky_g,
        g_cho_cpu=g_cho_cpu,
    )


@partial(
    jax.jit,
    static_argnames=(
        "l_ab_max", "work_dtype", "normalize",
        "has_s", "has_p", "has_d",
        "sp_s", "sp_p", "sp_d",
        "n_sh_s", "n_sh_p", "n_sh_d",
    ),
)
def _direct_3c_rc_scan_gpu(
    l_ab_max: int,
    work_dtype: jnp.dtype,
    normalize: bool,
    has_s: bool, has_p: bool, has_d: bool,
    sp_s: bool, sp_p: bool, sp_d: bool,
    n_sh_s: int, n_sh_p: int, n_sh_d: int,
    p_packed: jax.Array,
    p_pos_ch: jax.Array,
    p_exp_ch: jax.Array,
    e_ab_ch: jax.Array,
    kk_ch: jax.Array,
    rc_s: jax.Array, g_s: jax.Array, cc_s: jax.Array, psh_s: jax.Array,
    rc_p: jax.Array, g_p: jax.Array, cc_p: jax.Array, psh_p: jax.Array,
    rc_d: jax.Array, g_d: jax.Array, cc_d: jax.Array, psh_d: jax.Array,
) -> jax.Array:
    """Matrix-free mixed-precision forward contraction `rc[k] = sum_{ab} (ab|k) * p_packed[ab]`."""
    tuv_list = _TUV_LIST_BY_L[l_ab_max]
    scales_d = _comp_axial_scales(2, normalize)
    md_s = n_sh_s if has_s else 0
    md_p = 3 * n_sh_p if has_p else 0
    md_d = 6 * n_sh_d if has_d else 0
    rc_init = jnp.zeros((md_s + md_p + md_d,), dtype=jnp.float64)
    p_w = p_packed.astype(work_dtype)
    pi5_w = jnp.asarray(PI5, dtype=work_dtype)
    rc_sw, g_sw, cc_sw = rc_s.astype(work_dtype), g_s.astype(work_dtype), cc_s.astype(work_dtype)
    rc_pw, g_pw, cc_pw = rc_p.astype(work_dtype), g_p.astype(work_dtype), cc_p.astype(work_dtype)
    rc_dw, g_dw, cc_dw = rc_d.astype(work_dtype), g_d.astype(work_dtype), cc_d.astype(work_dtype)

    def _finish_vec(raw_v: jax.Array, sp_c: bool, n_sh_c: int, psh_c: jax.Array, deg_c: int) -> jax.Array:
        raw_64 = raw_v.astype(jnp.float64)
        if sp_c:
            return raw_64.reshape(n_sh_c * deg_c)
        sh_buf = jnp.zeros((n_sh_c, deg_c), dtype=jnp.float64)
        sh_buf = sh_buf.at[psh_c, :].add(raw_64)
        return sh_buf.reshape(n_sh_c * deg_c)

    def body_fn(rc_acc: jax.Array, xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
        p_pos, p_exp, e_ab, kk_ab = xs
        p_pos = p_pos.astype(work_dtype)
        p_exp = p_exp.astype(work_dtype)
        e_ab = e_ab.astype(work_dtype)
        p_vals = jnp.where(kk_ab >= 0, p_w[jnp.maximum(kk_ab, 0)], jnp.asarray(0.0, dtype=work_dtype))
        w_tuv = jnp.einsum("bq,bqm->bm", p_vals, e_ab, precision=jax.lax.Precision.HIGHEST)
        w_sc = (pi5_w / p_exp)[:, None] * w_tuv
        parts: list[jax.Array] = []

        if has_s:
            p_plus_g = p_exp[:, None] + g_sw[None, :]
            eta = (p_exp[:, None] * g_sw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max, eta, p_pos[:, None, 0] - rc_sw[None, :, 0],
                p_pos[:, None, 1] - rc_sw[None, :, 1], p_pos[:, None, 2] - rc_sw[None, :, 2],
            )
            inv_sq = jnp.asarray(1.0, dtype=work_dtype) / jnp.sqrt(p_plus_g)
            acc_bk = jnp.zeros_like(inv_sq)
            for idx_tuv, tuv in enumerate(tuv_list):
                acc_bk = acc_bk + w_sc[:, idx_tuv : idx_tuv + 1] * r_tab[tuv]
            acc_s = jnp.sum(acc_bk * inv_sq, axis=0)
            raw_s = (acc_s * (cc_sw / g_sw))[:, None]
            parts.append(_finish_vec(raw_s, sp_s, n_sh_s, psh_s, 1))

        if has_p:
            p_plus_g = p_exp[:, None] + g_pw[None, :]
            eta = (p_exp[:, None] * g_pw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max + 1, eta, p_pos[:, None, 0] - rc_pw[None, :, 0],
                p_pos[:, None, 1] - rc_pw[None, :, 1], p_pos[:, None, 2] - rc_pw[None, :, 2],
            )
            inv_sq = jnp.asarray(1.0, dtype=work_dtype) / jnp.sqrt(p_plus_g)
            acc_px_bk = jnp.zeros_like(inv_sq)
            acc_py_bk = jnp.zeros_like(inv_sq)
            acc_pz_bk = jnp.zeros_like(inv_sq)
            for idx_tuv, (t, u, v) in enumerate(tuv_list):
                wi = w_sc[:, idx_tuv : idx_tuv + 1]
                acc_px_bk = acc_px_bk + wi * r_tab[(t + 1, u, v)]
                acc_py_bk = acc_py_bk + wi * r_tab[(t, u + 1, v)]
                acc_pz_bk = acc_pz_bk + wi * r_tab[(t, u, v + 1)]
            acc_px = jnp.sum(acc_px_bk * inv_sq, axis=0)
            acc_py = jnp.sum(acc_py_bk * inv_sq, axis=0)
            acc_pz = jnp.sum(acc_pz_bk * inv_sq, axis=0)
            c_p = -(jnp.asarray(0.5, dtype=work_dtype) * cc_pw / (g_pw * g_pw))
            raw_p = jnp.stack([acc_px * c_p, acc_py * c_p, acc_pz * c_p], axis=-1)
            parts.append(_finish_vec(raw_p, sp_p, n_sh_p, psh_p, 3))

        if has_d:
            p_plus_g = p_exp[:, None] + g_dw[None, :]
            eta = (p_exp[:, None] * g_dw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max + 2, eta, p_pos[:, None, 0] - rc_dw[None, :, 0],
                p_pos[:, None, 1] - rc_dw[None, :, 1], p_pos[:, None, 2] - rc_dw[None, :, 2],
            )
            inv_sq = jnp.asarray(1.0, dtype=work_dtype) / jnp.sqrt(p_plus_g)
            acc_0_bk = jnp.zeros_like(inv_sq)
            acc_2_bk = [jnp.zeros_like(inv_sq) for _ in range(6)]
            for idx_tuv, (t, u, v) in enumerate(tuv_list):
                wi = w_sc[:, idx_tuv : idx_tuv + 1]
                acc_0_bk = acc_0_bk + wi * r_tab[(t, u, v)]
                acc_2_bk[0] = acc_2_bk[0] + wi * r_tab[(t + 2, u, v)]
                acc_2_bk[1] = acc_2_bk[1] + wi * r_tab[(t, u + 2, v)]
                acc_2_bk[2] = acc_2_bk[2] + wi * r_tab[(t, u, v + 2)]
                acc_2_bk[3] = acc_2_bk[3] + wi * r_tab[(t + 1, u + 1, v)]
                acc_2_bk[4] = acc_2_bk[4] + wi * r_tab[(t + 1, u, v + 1)]
                acc_2_bk[5] = acc_2_bk[5] + wi * r_tab[(t, u + 1, v + 1)]
            acc_0 = jnp.sum(acc_0_bk * inv_sq, axis=0)
            acc_2 = [jnp.sum(abk * inv_sq, axis=0) for abk in acc_2_bk]
            c_d0 = jnp.asarray(0.5, dtype=work_dtype) * cc_dw / (g_dw * g_dw)
            c_d2 = jnp.asarray(0.25, dtype=work_dtype) * cc_dw / (g_dw * g_dw * g_dw)
            cols = []
            for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[2]):
                sc = jnp.asarray(scales_d[idx_c], dtype=work_dtype)
                if kx == 2 or ky == 2 or kz == 2:
                    c_idx = 0 if kx == 2 else (1 if ky == 2 else 2)
                    cols.append(sc * (c_d0 * acc_0 + c_d2 * acc_2[c_idx]))
                else:
                    c_idx = 3 if (kx == 1 and ky == 1) else (4 if (kx == 1 and kz == 1) else 5)
                    cols.append(sc * (c_d2 * acc_2[c_idx]))
            raw_d = jnp.stack(cols, axis=-1)
            parts.append(_finish_vec(raw_d, sp_d, n_sh_d, psh_d, 6))

        rc_step = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
        return rc_acc + rc_step, None

    rc_out, _ = jax.lax.scan(body_fn, rc_init, (p_pos_ch, p_exp_ch, e_ab_ch, kk_ch))
    return rc_out


@partial(
    jax.jit,
    static_argnames=(
        "l_ab_max", "work_dtype", "normalize",
        "has_s", "has_p", "has_d",
        "sp_s", "sp_p", "sp_d",
        "n_sh_s", "n_sh_p", "n_sh_d",
    ),
    donate_argnames=("f_acc",),
)
def _direct_3c_fock_scan_gpu(
    l_ab_max: int,
    work_dtype: jnp.dtype,
    normalize: bool,
    has_s: bool, has_p: bool, has_d: bool,
    sp_s: bool, sp_p: bool, sp_d: bool,
    n_sh_s: int, n_sh_p: int, n_sh_d: int,
    f_acc: jax.Array,
    af: jax.Array,
    p_pos_ch: jax.Array,
    p_exp_ch: jax.Array,
    e_ab_ch: jax.Array,
    kk_ch: jax.Array,
    rc_s: jax.Array, g_s: jax.Array, cc_s: jax.Array, psh_s: jax.Array,
    rc_p: jax.Array, g_p: jax.Array, cc_p: jax.Array, psh_p: jax.Array,
    rc_d: jax.Array, g_d: jax.Array, cc_d: jax.Array, psh_d: jax.Array,
) -> jax.Array:
    """Matrix-free mixed-precision backward contraction `f_acc[ab] += sum_k (ab|k) * af[k]`."""
    tuv_list = _TUV_LIST_BY_L[l_ab_max]
    n_tuv = len(tuv_list)
    scales_d = _comp_axial_scales(2, normalize)
    n_packed = f_acc.shape[0] - 1
    pi5_w = jnp.asarray(PI5, dtype=work_dtype)
    rc_sw, g_sw = rc_s.astype(work_dtype), g_s.astype(work_dtype)
    rc_pw, g_pw = rc_p.astype(work_dtype), g_p.astype(work_dtype)
    rc_dw, g_dw = rc_d.astype(work_dtype), g_d.astype(work_dtype)

    off = 0
    if has_s:
        af_s_sh = af[off : off + n_sh_s]
        off += n_sh_s
        af_s_pr = ((af_s_sh if sp_s else af_s_sh[psh_s]) * (cc_s / g_s)).astype(work_dtype)
    if has_p:
        af_p_sh = af[off : off + 3 * n_sh_p].reshape(n_sh_p, 3)
        off += 3 * n_sh_p
        af_p_pr = ((af_p_sh if sp_p else af_p_sh[psh_p, :]) * (-(0.5 * cc_p / (g_p * g_p)))[:, None]).astype(work_dtype)
    if has_d:
        af_d_sh = af[off : off + 6 * n_sh_d].reshape(n_sh_d, 6)
        af_d_pr = (af_d_sh if sp_d else af_d_sh[psh_d, :]) * jnp.asarray(scales_d, dtype=jnp.float64)[None, :]
        c_d0 = 0.5 * cc_d / (g_d * g_d)
        c_d2 = 0.25 * cc_d / (g_d * g_d * g_d)
        diag_idx = [i for i, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[2]) if kx == 2 or ky == 2 or kz == 2]
        af_d0 = ((af_d_pr[:, diag_idx[0]] + af_d_pr[:, diag_idx[1]] + af_d_pr[:, diag_idx[2]]) * c_d0).astype(work_dtype)
        idx_map = {}
        for i, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[2]):
            if kx == 2:
                idx_map[0] = i
            elif ky == 2:
                idx_map[1] = i
            elif kz == 2:
                idx_map[2] = i
            elif kx == 1 and ky == 1:
                idx_map[3] = i
            elif kx == 1 and kz == 1:
                idx_map[4] = i
            else:
                idx_map[5] = i
        af_d2 = [(af_d_pr[:, idx_map[k]] * c_d2).astype(work_dtype) for k in range(6)]

    def body_fn(f_buf: jax.Array, xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
        p_pos, p_exp, e_ab, kk_ab = xs
        p_pos = p_pos.astype(work_dtype)
        p_exp = p_exp.astype(work_dtype)
        e_ab = e_ab.astype(work_dtype)
        b_len = p_pos.shape[0]
        v_list = [jnp.zeros((b_len,), dtype=work_dtype) for _ in range(n_tuv)]

        if has_s:
            p_plus_g = p_exp[:, None] + g_sw[None, :]
            eta = (p_exp[:, None] * g_sw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max, eta, p_pos[:, None, 0] - rc_sw[None, :, 0],
                p_pos[:, None, 1] - rc_sw[None, :, 1], p_pos[:, None, 2] - rc_sw[None, :, 2],
            )
            w_s = (jnp.asarray(1.0, dtype=work_dtype) / jnp.sqrt(p_plus_g)) * af_s_pr[None, :]
            for idx_tuv, tuv in enumerate(tuv_list):
                v_list[idx_tuv] = v_list[idx_tuv] + jnp.sum(r_tab[tuv] * w_s, axis=1)

        if has_p:
            p_plus_g = p_exp[:, None] + g_pw[None, :]
            eta = (p_exp[:, None] * g_pw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max + 1, eta, p_pos[:, None, 0] - rc_pw[None, :, 0],
                p_pos[:, None, 1] - rc_pw[None, :, 1], p_pos[:, None, 2] - rc_pw[None, :, 2],
            )
            inv_sq = jnp.asarray(1.0, dtype=work_dtype) / jnp.sqrt(p_plus_g)
            wx, wy, wz = inv_sq * af_p_pr[None, :, 0], inv_sq * af_p_pr[None, :, 1], inv_sq * af_p_pr[None, :, 2]
            for idx_tuv, (t, u, v) in enumerate(tuv_list):
                v_list[idx_tuv] = v_list[idx_tuv] + jnp.sum(
                    r_tab[(t + 1, u, v)] * wx
                    + r_tab[(t, u + 1, v)] * wy
                    + r_tab[(t, u, v + 1)] * wz,
                    axis=1,
                )

        if has_d:
            p_plus_g = p_exp[:, None] + g_dw[None, :]
            eta = (p_exp[:, None] * g_dw[None, :]) / p_plus_g
            r_tab = hermite_r_3d(
                l_ab_max + 2, eta, p_pos[:, None, 0] - rc_dw[None, :, 0],
                p_pos[:, None, 1] - rc_dw[None, :, 1], p_pos[:, None, 2] - rc_dw[None, :, 2],
            )
            inv_sq = jnp.asarray(1.0, dtype=work_dtype) / jnp.sqrt(p_plus_g)
            w0 = inv_sq * af_d0[None, :]
            w2 = [inv_sq * af_d2[k][None, :] for k in range(6)]
            for idx_tuv, (t, u, v) in enumerate(tuv_list):
                v_list[idx_tuv] = v_list[idx_tuv] + jnp.sum(
                    r_tab[(t, u, v)] * w0
                    + r_tab[(t + 2, u, v)] * w2[0]
                    + r_tab[(t, u + 2, v)] * w2[1]
                    + r_tab[(t, u, v + 2)] * w2[2]
                    + r_tab[(t + 1, u + 1, v)] * w2[3]
                    + r_tab[(t + 1, u, v + 1)] * w2[4]
                    + r_tab[(t, u + 1, v + 1)] * w2[5],
                    axis=1,
                )

        v_tuv = jnp.stack(v_list, axis=1) * (pi5_w / p_exp)[:, None]
        j_bq = jnp.einsum("bqm,bm->bq", e_ab, v_tuv, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
        dst = jnp.where(kk_ab >= 0, kk_ab, n_packed)
        val = jnp.where(kk_ab >= 0, j_bq, 0.0)
        f_buf = f_buf.at[dst].add(val)
        return f_buf, None

    f_out, _ = jax.lax.scan(body_fn, f_acc, (p_pos_ch, p_exp_ch, e_ab_ch, kk_ch))
    return f_out


@jax.jit
def _compute_coulomb_rc_precomputed(coulomb: CoulombFitData, p_packed: jax.Array) -> jax.Array:
    """JIT-fused auxiliary Coulomb projection `rc[k] = sum_{ab} (ab|k) P_{ab}`."""
    if coulomb.is_dense_ordered:
        return jnp.dot(coulomb.cool_d, p_packed)
    rc = jnp.zeros((coulomb.md,), dtype=jnp.float64)
    if coulomb.kkind_d.shape[0] > 0:
        rc = rc + jnp.dot(coulomb.cool_d, p_packed[coulomb.kkind_d])
    if coulomb.kkind_s.shape[0] > 0:
        rc = rc + jnp.dot(
            coulomb.cool_s, p_packed[coulomb.kkind_s].astype(jnp.float32), precision=jax.lax.Precision.HIGHEST
        ).astype(jnp.float64)
    return rc


def compute_coulomb_rc(
    coulomb: CoulombFitData,
    p_packed: jax.Array,
    *,
    force_f64_tight: bool = True,
) -> jax.Array:
    """Compute auxiliary Coulomb projection `rc[k] = sum_{ab} (ab|k) P_{ab}` (precomputed, hybrid, or direct)."""
    rc = _compute_coulomb_rc_precomputed(coulomb, p_packed)
    if coulomb.direct is None:
        return rc

    d = coulomb.direct
    if d.cuda_aux is not None:
        assert d.cuda_rqm is not None
        from .cuda_ffi import direct_3c_rc_cuda

        if d.cuda_tight_pairs is not None:
            rc = rc + direct_3c_rc_cuda(
                d.cuda_rqm, p_packed, *d.cuda_tight_pairs, *d.cuda_aux,
                m_funcs=coulomb.m, md=coulomb.md, normalize=d.normalize, use_f64=force_f64_tight,
            )
        if d.cuda_loose_pairs is not None:
            rc = rc + direct_3c_rc_cuda(
                d.cuda_rqm, p_packed, *d.cuda_loose_pairs, *d.cuda_aux,
                m_funcs=coulomb.m, md=coulomb.md, normalize=d.normalize, use_f64=False,
            )
        return rc

    for l_ab_max, target_dt, on_gpu, super_chunks in d.buckets:
        eff_dt = target_dt if force_f64_tight else jnp.float32
        for p_pos_sc, p_exp_sc, e_ab_sc, kk_sc in super_chunks:
            if not on_gpu:
                p_pos_sc = jnp.asarray(p_pos_sc, dtype=eff_dt)
                p_exp_sc = jnp.asarray(p_exp_sc, dtype=eff_dt)
                e_ab_sc = jnp.asarray(e_ab_sc, dtype=eff_dt)
                kk_sc = jnp.asarray(kk_sc, dtype=jnp.int32)
            rc = rc + _direct_3c_rc_scan_gpu(
                l_ab_max, eff_dt, d.normalize,
                d.has_s, d.has_p, d.has_d, d.sp_s, d.sp_p, d.sp_d, d.n_sh_s, d.n_sh_p, d.n_sh_d,
                p_packed, p_pos_sc, p_exp_sc, e_ab_sc, kk_sc,
                d.rc_s, d.g_s, d.cc_s, d.psh_s,
                d.rc_p, d.g_p, d.cc_p, d.psh_p,
                d.rc_d, d.g_d, d.cc_d, d.psh_d,
            )
    return rc


def solve_g_metric(coulomb: CoulombFitData, rhs: jax.Array) -> jax.Array:
    """Solve `G @ af = rhs` via Cholesky triangular solve (large `Md`) or precomputed `G^-1 @ rhs`."""
    if coulomb.g_cho_cpu is not None:
        return jnp.asarray(
            cho_solve(coulomb.g_cho_cpu, np.asarray(rhs, dtype=np.float64), check_finite=False),
            dtype=jnp.float64,
        )
    if coulomb.use_cholesky_g:
        return jax.scipy.linalg.cho_solve((coulomb.g_mat, True), rhs)
    return jnp.matmul(coulomb.g_inv, rhs)


@partial(jax.jit, static_argnames=("energy_only",))
def _solve_coulomb_ri_j_precomputed(
    coulomb: CoulombFitData,
    p_packed: jax.Array,
    h_packed: jax.Array,
    energy_only: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Dunlap variational Coulomb fit using precomputed transposed `(Md, N)` GPU tensors."""
    dense_full = coulomb.is_dense_ordered
    if dense_full:
        rc = jnp.dot(coulomb.cool_d, p_packed)
    else:
        rc = jnp.zeros((coulomb.md,), dtype=jnp.float64)
        if coulomb.kkind_d.shape[0] > 0:
            p_d = p_packed[coulomb.kkind_d]
            rc = rc + jnp.dot(coulomb.cool_d, p_d)
        if coulomb.kkind_s.shape[0] > 0:
            p_s = p_packed[coulomb.kkind_s].astype(jnp.float32)
            rc = rc + jnp.dot(coulomb.cool_s, p_s, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)

    af = solve_g_metric(coulomb, rc)
    if coulomb.use_cholesky_g:
        e2 = 0.5 * jnp.dot(af, rc)
    else:
        ea = jnp.dot(af, rc)
        eb = jnp.dot(af, jnp.dot(coulomb.g_mat, af))
        e2 = ea - 0.5 * eb

    if energy_only:
        return e2, h_packed

    if dense_full:
        return e2, h_packed + jnp.dot(af, coulomb.cool_d)

    f_hj = h_packed
    if coulomb.kkind_d.shape[0] > 0:
        j_d = jnp.dot(af, coulomb.cool_d)
        f_hj = f_hj.at[coulomb.kkind_d].add(j_d)
    if coulomb.kkind_s.shape[0] > 0:
        j_s = jnp.dot(af.astype(jnp.float32), coulomb.cool_s, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
        f_hj = f_hj.at[coulomb.kkind_s].add(j_s)

    return e2, f_hj


def solve_coulomb_ri_j(
    coulomb: CoulombFitData,
    p_packed: jax.Array,
    h_packed: jax.Array,
    energy_only: bool = False,
    *,
    force_f64_tight: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Dunlap variational Coulomb fit (precomputed GPU tensors or matrix-free direct 3c)."""
    if coulomb.direct is None:
        return _solve_coulomb_ri_j_precomputed(coulomb, p_packed, h_packed, energy_only=energy_only)

    rc = compute_coulomb_rc(coulomb, p_packed, force_f64_tight=force_f64_tight)
    af = solve_g_metric(coulomb, rc)
    if coulomb.use_cholesky_g:
        e2 = 0.5 * jnp.dot(af, rc)
    else:
        ea = jnp.dot(af, rc)
        eb = jnp.dot(af, jnp.dot(coulomb.g_mat, af))
        e2 = ea - 0.5 * eb
    if energy_only:
        return e2, h_packed

    f_hj = h_packed
    if coulomb.kkind_d.shape[0] > 0:
        f_hj = f_hj.at[coulomb.kkind_d].add(jnp.dot(af, coulomb.cool_d))
    if coulomb.kkind_s.shape[0] > 0:
        f_hj = f_hj.at[coulomb.kkind_s].add(
            jnp.dot(af.astype(jnp.float32), coulomb.cool_s, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
        )

    d = coulomb.direct
    if d.cuda_aux is not None:
        assert d.cuda_rqm is not None
        from .cuda_ffi import direct_3c_fock_cuda

        mm = (coulomb.m * (coulomb.m + 1)) // 2
        if d.cuda_tight_pairs is not None:
            f_hj = f_hj + direct_3c_fock_cuda(
                d.cuda_rqm, af, *d.cuda_tight_pairs, *d.cuda_aux,
                m_funcs=coulomb.m, mm=mm, normalize=d.normalize, use_f64=force_f64_tight,
            )
        if d.cuda_loose_pairs is not None:
            f_hj = f_hj + direct_3c_fock_cuda(
                d.cuda_rqm, af, *d.cuda_loose_pairs, *d.cuda_aux,
                m_funcs=coulomb.m, mm=mm, normalize=d.normalize, use_f64=False,
            )
        return e2, f_hj


def solve_coulomb_ri_j_incremental(
    coulomb: CoulombFitData,
    p_packed: jax.Array,
    h_packed: jax.Array,
    *,
    force_f64_tight: bool = True,
    inc_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None]:
    """Incremental direct-3c Dunlap RI-J using `ΔP` and `Δaf` with automatic full-build fallback."""
    if (coulomb.direct is None) or (coulomb.direct.cuda_aux is None):
        e2, f_hj = solve_coulomb_ri_j(
            coulomb, p_packed, h_packed, energy_only=False, force_f64_tight=force_f64_tight
        )
        return e2, f_hj, None

    d = coulomb.direct
    assert d.cuda_rqm is not None
    from .cuda_ffi import direct_3c_fock_cuda

    mm = (coulomb.m * (coulomb.m + 1)) // 2
    if inc_state is None:
        rc = compute_coulomb_rc(coulomb, p_packed, force_f64_tight=force_f64_tight)
        af = solve_g_metric(coulomb, rc)
        j_pk = jnp.zeros_like(h_packed)
        if coulomb.kkind_d.shape[0] > 0:
            j_pk = j_pk.at[coulomb.kkind_d].add(jnp.dot(af, coulomb.cool_d))
        if coulomb.kkind_s.shape[0] > 0:
            j_pk = j_pk.at[coulomb.kkind_s].add(
                jnp.dot(af.astype(jnp.float32), coulomb.cool_s, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
            )
        if d.cuda_tight_pairs is not None:
            j_pk = j_pk + direct_3c_fock_cuda(
                d.cuda_rqm, af, *d.cuda_tight_pairs, *d.cuda_aux,
                m_funcs=coulomb.m, mm=mm, normalize=d.normalize, use_f64=force_f64_tight,
            )
        if d.cuda_loose_pairs is not None:
            j_pk = j_pk + direct_3c_fock_cuda(
                d.cuda_rqm, af, *d.cuda_loose_pairs, *d.cuda_aux,
                m_funcs=coulomb.m, mm=mm, normalize=d.normalize, use_f64=False,
            )
    else:
        p_prev, rc_prev, af_prev, j_prev = inc_state
        dp = p_packed - p_prev
        drc = compute_coulomb_rc(coulomb, dp, force_f64_tight=force_f64_tight)
        rc = rc_prev + drc
        af = solve_g_metric(coulomb, rc)
        daf = af - af_prev
        j_pk = j_prev
        if coulomb.kkind_d.shape[0] > 0:
            j_pk = j_pk.at[coulomb.kkind_d].add(jnp.dot(daf, coulomb.cool_d))
        if coulomb.kkind_s.shape[0] > 0:
            j_pk = j_pk.at[coulomb.kkind_s].add(
                jnp.dot(daf.astype(jnp.float32), coulomb.cool_s, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)
            )
        if d.cuda_tight_pairs is not None:
            j_pk = j_pk + direct_3c_fock_cuda(
                d.cuda_rqm, daf, *d.cuda_tight_pairs, *d.cuda_aux,
                m_funcs=coulomb.m, mm=mm, normalize=d.normalize, use_f64=force_f64_tight,
            )
        if d.cuda_loose_pairs is not None:
            j_pk = j_pk + direct_3c_fock_cuda(
                d.cuda_rqm, daf, *d.cuda_loose_pairs, *d.cuda_aux,
                m_funcs=coulomb.m, mm=mm, normalize=d.normalize, use_f64=False,
            )

    if coulomb.use_cholesky_g:
        e2 = 0.5 * jnp.dot(af, rc)
    else:
        ea = jnp.dot(af, rc)
        eb = jnp.dot(af, jnp.dot(coulomb.g_mat, af))
        e2 = ea - 0.5 * eb
    return e2, h_packed + j_pk, (p_packed, rc, af, j_pk)

    f_acc = jnp.concatenate([f_hj, jnp.zeros((1,), dtype=jnp.float64)], axis=0)
    for l_ab_max, target_dt, on_gpu, super_chunks in d.buckets:
        eff_dt = target_dt if force_f64_tight else jnp.float32
        for p_pos_sc, p_exp_sc, e_ab_sc, kk_sc in super_chunks:
            if not on_gpu:
                p_pos_sc = jnp.asarray(p_pos_sc, dtype=eff_dt)
                p_exp_sc = jnp.asarray(p_exp_sc, dtype=eff_dt)
                e_ab_sc = jnp.asarray(e_ab_sc, dtype=eff_dt)
                kk_sc = jnp.asarray(kk_sc, dtype=jnp.int32)
            f_acc = _direct_3c_fock_scan_gpu(
                l_ab_max, eff_dt, d.normalize,
                d.has_s, d.has_p, d.has_d, d.sp_s, d.sp_p, d.sp_d, d.n_sh_s, d.n_sh_p, d.n_sh_d,
                f_acc, af, p_pos_sc, p_exp_sc, e_ab_sc, kk_sc,
                d.rc_s, d.g_s, d.cc_s, d.psh_s,
                d.rc_p, d.g_p, d.cc_p, d.psh_p,
                d.rc_d, d.g_d, d.cc_d, d.psh_d,
            )
    return e2, f_acc[:-1]


# ---------------------------------------------------------------------------
# GPU Range-Separated / Global Exact Exchange via Attenuated RI-K
# ---------------------------------------------------------------------------

def build_screened_ao_pairs_cuda(
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    rmax: float = 16.0,
) -> tuple[jax.Array, ...]:
    """Build GPU-resident flat screened AO primitive pair arrays (`rexp < rmax`, `s/p/6d`)."""
    ao_grps = _shell_prims_by_l(ao_basis, rqm)
    diff_at = rqm[:, None, :] - rqm[None, :, :]
    d2_at = np.sum(diff_at * diff_at, axis=-1)
    atmin = ao_basis.atmin
    mu_at = (atmin[:, None] * atmin[None, :]) / (atmin[:, None] + atmin[None, :])
    neighbor_atoms = (mu_at * d2_at) < rmax

    f_at_a, f_at_b, f_la, f_lb, f_fa0, f_fb0, f_same, f_al, f_be, f_cacb = (
        [], [], [], [], [], [], [], [], [], []
    )
    for l_a in range(ao_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = ao_grps[l_a], ao_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            na, nb = ga["num_shells"], gb["num_shells"]
            ia, ib = (
                np.tril_indices(na)
                if same_l
                else tuple(x.ravel() for x in np.meshgrid(np.arange(na), np.arange(nb), indexing="ij"))
            )
            keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
            allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
            if len(allowed_sp) == 0:
                continue
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(
                ga, gb, same_l, allowed_shell_pairs=allowed_sp
            )
            ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
            al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
            rab = ra_all - rb_all
            rexp = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
            sel = np.where(rexp < rmax)[0]
            if len(sel) == 0:
                continue
            sp_sel = sp_id[sel]
            f_at_a.append(ga["shell_atom"][sh_a][sp_sel].astype(np.int32))
            f_at_b.append(gb["shell_atom"][sh_b][sp_sel].astype(np.int32))
            f_la.append(np.full(len(sel), l_a, dtype=np.int32))
            f_lb.append(np.full(len(sel), l_b, dtype=np.int32))
            f_fa0.append(ga["shell_func_start"][sh_a][sp_sel].astype(np.int32))
            f_fb0.append(gb["shell_func_start"][sh_b][sp_sel].astype(np.int32))
            same_sh = (sh_a[sp_sel] == sh_b[sp_sel]) if same_l else np.zeros(len(sel), dtype=bool)
            f_same.append(same_sh.astype(np.int32))
            f_al.append(al_all[sel].astype(np.float64))
            f_be.append(be_all[sel].astype(np.float64))
            f_cacb.append((ga["prim_coef"][pa_idx[sel]] * gb["prim_coef"][pb_idx[sel]]).astype(np.float64))

    def _cat_i32(parts: list[np.ndarray]) -> jax.Array:
        return jnp.asarray(np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.int32), dtype=jnp.int32)

    def _cat_f64(parts: list[np.ndarray]) -> jax.Array:
        return jnp.asarray(np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.float64), dtype=jnp.float64)

    return (
        _cat_i32(f_at_a), _cat_i32(f_at_b), _cat_i32(f_la), _cat_i32(f_lb),
        _cat_i32(f_fa0), _cat_i32(f_fb0), _cat_i32(f_same),
        _cat_f64(f_al), _cat_f64(f_be), _cat_f64(f_cacb),
    )


def build_aux_shell_blocks_cuda(
    aux_basis: BasisSetData,
    max_p: int,
) -> tuple[tuple[tuple[int, int, tuple[jax.Array, ...]], ...], int]:
    """Partition auxiliary shells into contiguous whole-shell blocks padded to fixed `(p_blk, k_aux)`."""
    sh_order = np.argsort(aux_basis.shell_func_start)
    raw_blocks: list[tuple[int, int, list[int]]] = []
    cur_shells: list[int] = []
    cur_p0 = 0
    cur_p1 = 0
    for s_raw in sh_order:
        s_i = int(s_raw)
        fs = int(aux_basis.shell_func_start[s_i])
        fe = fs + ANG_DEG[int(aux_basis.shell_l[s_i])]
        if not cur_shells:
            cur_shells = [s_i]
            cur_p0 = fs
            cur_p1 = fe
        elif (fe - cur_p0) <= max_p:
            cur_shells.append(s_i)
            cur_p1 = fe
        else:
            raw_blocks.append((cur_p0, cur_p1, cur_shells))
            cur_shells = [s_i]
            cur_p0 = fs
            cur_p1 = fe
    if cur_shells:
        raw_blocks.append((cur_p0, cur_p1, cur_shells))

    p_blk_fixed = max((p1 - p0 for p0, p1, _ in raw_blocks), default=1)
    unpadded: list[tuple[int, int, list[int], list[int], list[int], list[float], list[float]]] = []
    max_k = 1
    for p0, p1, sh_list in raw_blocks:
        x_at_c, x_lc, x_fc_loc, x_gam, x_ccg = [], [], [], [], []
        for s_i in sh_list:
            n_pr = int(aux_basis.shell_nprim[s_i])
            at_s = int(aux_basis.shell_atom[s_i])
            lc_s = int(aux_basis.shell_l[s_i])
            fc_loc = int(aux_basis.shell_func_start[s_i]) - p0
            for kp in range(n_pr):
                ex_v = float(aux_basis.shell_exps[s_i, kp])
                co_v = float(aux_basis.shell_coefs[s_i, kp])
                x_at_c.append(at_s)
                x_lc.append(lc_s)
                x_fc_loc.append(fc_loc)
                x_gam.append(ex_v)
                x_ccg.append(co_v / ex_v)
        max_k = max(max_k, len(x_at_c))
        unpadded.append((p0, p1, x_at_c, x_lc, x_fc_loc, x_gam, x_ccg))

    gpu_blocks: list[tuple[int, int, tuple[jax.Array, ...]]] = []
    for p0, p1, x_at_c, x_lc, x_fc_loc, x_gam, x_ccg in unpadded:
        pad = max_k - len(x_at_c)
        if pad > 0:
            x_at_c = x_at_c + [0] * pad
            x_lc = x_lc + [0] * pad
            x_fc_loc = x_fc_loc + [0] * pad
            x_gam = x_gam + [1.0] * pad
            x_ccg = x_ccg + [0.0] * pad
        gpu_blocks.append((
            p0,
            p1,
            (
                jnp.asarray(x_at_c, dtype=jnp.int32),
                jnp.asarray(x_lc, dtype=jnp.int32),
                jnp.asarray(x_fc_loc, dtype=jnp.int32),
                jnp.asarray(x_gam, dtype=jnp.float64),
                jnp.asarray(x_ccg, dtype=jnp.float64),
            ),
        ))
    return tuple(gpu_blocks), p_blk_fixed


@dataclass(eq=False)
class ExchangeLRFitData:
    """Variationally-bounded Coulomb-metric RI-K tensor `B_p[mu, nu]` for `erf(omega*r)/r` or `1/r`.

    Factorizes the long-range operator using the strictly SPD Coulomb metric `G_J = (P | 1/r | Q)`:
      `(mu nu | w | lam sig) ~= (mu nu | 1/r | P) G_J^{-1}_{PQ} (Q | w | R) G_J^{-1}_{RS} (S | 1/r | lam sig)`
      `= sum_{p=0}^{n_eff-1} B[p, mu, nu] B[p, lam, sig]`
    where `W_tilde = L_J^{-1} W L_J^{-T} = U Lambda U^T` has ALL eigenvalues strictly in `[0, 1]`,
    guaranteeing zero singular-value amplification, zero variational collapse, and zero extra 3c integrals!
    """

    m: int
    n_eff: int
    omega: float
    b_packed: np.ndarray | jax.Array  # (n_eff, MM) float64 or float32 (CPU or GPU)
    on_gpu: bool
    iu_j: jax.Array                   # (MM,) int32 row indices (iu <= ju)
    ju_j: jax.Array                   # (MM,) int32 col indices (ju >= iu)
    work_dtype: jnp.dtype
    w_mat_2c: np.ndarray | None = None  # (Md, Md) FP64 2-center operator matrix (P | w | Q)
    # Direct aux-blocked / MO-projected CUDA RI-K fields (avoids 16+ GB AO b_packed tensor!)
    direct_mode: bool = False
    md: int = 0
    direct_rqm: jax.Array | None = None
    direct_ao_pairs: tuple[jax.Array, ...] | None = None
    direct_aux_blocks: tuple[tuple[int, int, tuple[jax.Array, ...]], ...] | None = None
    direct_p_blk: int = 0
    direct_m_fac: jax.Array | np.ndarray | None = None
    direct_m_fac_on_gpu: bool = False
    direct_normalize: bool = True
    cosx_data: Any = None


def build_lr_exchange_fit_data(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    rqm: np.ndarray,
    *,
    omega: float = 0.40,
    coulomb_reuse: CoulombFitData | None = None,
    rmax: float = 16.0,
    rmaxs: float = 5.0,
    normalize: bool = True,
    eig_tol: float = 1e-8,
    gpu_budget_bytes: int = 512 * 1024 * 1024,
    iz: np.ndarray | None = None,
    s_mat: np.ndarray | None = None,
) -> ExchangeLRFitData:
    """Build variationally-safe Coulomb-metric RI-K tensor `B = Lambda^{1/2} U^T L_J^{-1} J_3c`."""
    m = ao_basis.num_functions
    md = aux_basis.num_functions
    mm = (m * (m + 1)) // 2
    if coulomb_reuse is not None:
        coul_j = coulomb_reuse
    else:
        coul_j = build_coulomb_fit_data(
            ao_basis, aux_basis, rqm, rmax=rmax, rmaxs=rmaxs, normalize=normalize, omega=0.0
        )

    from .cuda_ffi import cuda_ffi_available

    # Native CUDA O(N) Seminumerical Exchange (COSX / sn-K) for large direct-3c hybrid DFT (M >= 512):
    # avoids O(N^4) aux-blocked RI-K projection & 16+ GB tensors while matching exact 4c exchange!
    if (
        (coul_j.direct is not None)
        and (m >= 512)
        and (iz is not None)
        and (s_mat is not None)
        and cuda_ffi_available()
        and (ao_basis.max_l <= 2)
    ):
        from .cosx import build_cosx_data

        iu_np, ju_np = np.triu_indices(m)
        cosx = build_cosx_data(
            ao_basis, iz, rqm, s_mat, omega=omega, rmax=rmax, normalize=normalize
        )
        return ExchangeLRFitData(
            m=m,
            n_eff=0,
            omega=float(omega),
            b_packed=np.zeros((0, 0), dtype=np.float32),
            on_gpu=False,
            iu_j=jnp.asarray(iu_np, dtype=jnp.int32),
            ju_j=jnp.asarray(ju_np, dtype=jnp.int32),
            work_dtype=jnp.float32,
            direct_mode=True,
            md=md,
            direct_normalize=normalize,
            cosx_data=cosx,
        )

    # Extract exact Cholesky factor L_J (L_J L_J^T = G_J) of the strictly SPD 1/r Coulomb metric
    if coul_j.use_cholesky_g:
        l_j = np.asarray(coul_j.g_cho_cpu[0] if coul_j.g_cho_cpu is not None else coul_j.g_mat, dtype=np.float64)
        l_j = np.tril(l_j)
    else:
        g_j = np.asarray(coul_j.g_mat, dtype=np.float64)
        g_j = 0.5 * (g_j + g_j.T)
        l_j, _ = cho_factor(g_j, lower=True, check_finite=False)
        l_j = np.tril(l_j)

    if omega > 0.0:
        # Only 2-center (Md, Md) attenuated metric needed! All eigenvalues of W_tilde lie in [0, 1]!
        w_mat = compute_two_center_metric_np(aux_basis, rqm, normalize=normalize, omega=omega)
        tmp = sp_solve_triangular(l_j, w_mat, lower=True, check_finite=False)
        w_tilde = sp_solve_triangular(l_j, tmp.T, lower=True, check_finite=False).T
        w_tilde = 0.5 * (w_tilde + w_tilde.T)
        evals, evecs = np.linalg.eigh(w_tilde)
        tol_eff = max(float(eig_tol), 1e-4) if (coul_j.direct is not None and m > 1024) else float(eig_tol)
        keep = evals > tol_eff
        if not np.any(keep):
            keep[int(np.argmax(evals))] = True
        u_scaled = evecs[:, keep] * np.sqrt(np.maximum(evals[keep], 0.0))[None, :]
        # M_fac = (U_scaled^T) L_J^{-1} -> shape (n_eff, Md)
        m_fac = sp_solve_triangular(l_j, u_scaled, lower=True, trans="T", check_finite=False).T
    else:
        w_mat = l_j @ l_j.T
        eye_md = np.eye(l_j.shape[0], dtype=np.float64)
        m_fac = sp_solve_triangular(l_j, eye_md, lower=True, check_finite=False)

    n_eff = int(m_fac.shape[0])
    use_f32 = m > 128
    np_dt = np.float32 if use_f32 else np.float64
    j_dt = jnp.float32 if use_f32 else jnp.float64
    iu_np, ju_np = np.triu_indices(m)

    from .cuda_ffi import cuda_ffi_available

    if (
        (coul_j.direct is not None)
        and cuda_ffi_available()
        and (ao_basis.max_l <= 2)
        and (aux_basis.max_l <= 2)
    ):
        # Matrix-free aux-blocked / MO-projected CUDA RI-K:
        # Eliminates the 16.8 GB AO `b_packed` tensor and 4,602-iter Python precalc loop!
        max_p = max(16, min(64, (384 * 1024 * 1024) // max(m * m * 4, 1)))
        ao_pairs_gpu = build_screened_ao_pairs_cuda(ao_basis, rqm, rmax=rmax)
        aux_blocks_gpu, p_blk_fixed = build_aux_shell_blocks_cuda(aux_basis, max_p)
        diag_l = np.abs(np.diag(l_j))
        cond_l = float(diag_l.max() / max(float(diag_l.min()), 1e-30))
        m_fac_f64 = cond_l > 5.0e3
        m_fac_np = np.ascontiguousarray(m_fac, dtype=np.float64 if m_fac_f64 else np.float32)
        m_fac_on_gpu = m_fac_np.nbytes <= gpu_budget_bytes
        m_fac_store: jax.Array | np.ndarray = (
            jnp.asarray(m_fac_np, dtype=jnp.float64 if m_fac_f64 else jnp.float32)
            if m_fac_on_gpu
            else m_fac_np
        )
        return ExchangeLRFitData(
            m=m,
            n_eff=n_eff,
            omega=float(omega),
            b_packed=np.zeros((0, 0), dtype=np_dt),
            on_gpu=False,
            iu_j=jnp.asarray(iu_np, dtype=jnp.int32),
            ju_j=jnp.asarray(ju_np, dtype=jnp.int32),
            work_dtype=jnp.float32,
            w_mat_2c=w_mat,
            direct_mode=True,
            md=md,
            direct_rqm=jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64),
            direct_ao_pairs=ao_pairs_gpu,
            direct_aux_blocks=aux_blocks_gpu,
            direct_p_blk=p_blk_fixed,
            direct_m_fac=m_fac_store,
            direct_m_fac_on_gpu=m_fac_on_gpu,
            direct_normalize=normalize,
        )

    # Transform B = M_fac @ J_3c in FP64 column blocks before optional FP32 storage
    kk_d = np.asarray(coul_j.kkind_d, dtype=np.int32)
    kk_s = np.asarray(coul_j.kkind_s, dtype=np.int32)
    b_packed = np.zeros((n_eff, mm), dtype=np_dt)
    blk_cols = 65536
    if kk_d.size > 0:
        cd_np = np.asarray(coul_j.cool_d, dtype=np.float64)
        for c0 in range(0, kk_d.size, blk_cols):
            c1 = min(kk_d.size, c0 + blk_cols)
            b_packed[:, kk_d[c0:c1]] += (m_fac @ cd_np[:, c0:c1]).astype(np_dt, copy=False)
        del cd_np
    if kk_s.size > 0:
        cs_np = np.asarray(coul_j.cool_s, dtype=np.float64)
        for c0 in range(0, kk_s.size, blk_cols):
            c1 = min(kk_s.size, c0 + blk_cols)
            b_packed[:, kk_s[c0:c1]] += (m_fac @ cs_np[:, c0:c1]).astype(np_dt, copy=False)
        del cs_np
    if coul_j.direct is not None:
        # Matrix-free GPU direct 3c contraction for each low-rank exchange mode `m_fac[p]`
        d = coul_j.direct
        for p_i in range(n_eff):
            af_p = jnp.asarray(m_fac[p_i], dtype=jnp.float64)
            f_acc = jnp.zeros((mm + 1,), dtype=jnp.float64)
            for l_ab_max, target_dt, on_gpu, super_chunks in d.buckets:
                eff_dt = jnp.float32 if use_f32 else target_dt
                for p_pos_sc, p_exp_sc, e_ab_sc, kk_sc in super_chunks:
                    if not on_gpu:
                        p_pos_sc = jnp.asarray(p_pos_sc, dtype=eff_dt)
                        p_exp_sc = jnp.asarray(p_exp_sc, dtype=eff_dt)
                        e_ab_sc = jnp.asarray(e_ab_sc, dtype=eff_dt)
                        kk_sc = jnp.asarray(kk_sc, dtype=jnp.int32)
                    f_acc = _direct_3c_fock_scan_gpu(
                        l_ab_max, eff_dt, d.normalize,
                        d.has_s, d.has_p, d.has_d, d.sp_s, d.sp_p, d.sp_d, d.n_sh_s, d.n_sh_p, d.n_sh_d,
                        f_acc, af_p, p_pos_sc, p_exp_sc, e_ab_sc, kk_sc,
                        d.rc_s, d.g_s, d.cc_s, d.psh_s,
                        d.rc_p, d.g_p, d.cc_p, d.psh_p,
                        d.rc_d, d.g_d, d.cc_d, d.psh_d,
                    )
            b_packed[p_i] += np.asarray(f_acc[:-1], dtype=np_dt)

    on_gpu = b_packed.nbytes <= gpu_budget_bytes
    b_store: np.ndarray | jax.Array = jnp.asarray(b_packed, dtype=j_dt) if on_gpu else b_packed
    return ExchangeLRFitData(
        m=m,
        n_eff=n_eff,
        omega=float(omega),
        b_packed=b_store,
        on_gpu=on_gpu,
        iu_j=jnp.asarray(iu_np, dtype=jnp.int32),
        ju_j=jnp.asarray(ju_np, dtype=jnp.int32),
        work_dtype=j_dt,
        w_mat_2c=w_mat,
        md=md,
    )


@partial(jax.jit, static_argnames=("m",))
def _ri_k_chunk_mo_gpu(
    b_pk_blk: jax.Array,  # (C, MM)
    c_occ: jax.Array,     # (M, N_occ)
    iu: jax.Array,
    ju: jax.Array,
    m: int,
) -> jax.Array:
    """Compute exact symmetric RI-K contribution `sum_c (B_c C_occ) (B_c C_occ)^T` for one aux chunk."""
    c_len = b_pk_blk.shape[0]
    b_mat = jnp.zeros((c_len, m, m), dtype=b_pk_blk.dtype)
    b_mat = b_mat.at[:, ju, iu].set(b_pk_blk)
    b_mat = b_mat.at[:, iu, ju].set(b_pk_blk)
    x = jnp.matmul(b_mat, c_occ.astype(b_pk_blk.dtype), precision=jax.lax.Precision.HIGHEST)  # (C, M, N_occ)
    x_2d = jnp.transpose(x, (1, 0, 2)).reshape(m, -1)  # (M, C * N_occ)
    k_blk = jnp.matmul(x_2d, x_2d.T, precision=jax.lax.Precision.HIGHEST)
    return k_blk.astype(jnp.float64)


@partial(jax.jit, static_argnames=("m",), donate_argnums=(0,))
def _direct_rik_half_proj_scatter_gpu(
    x_half_f32: jax.Array,  # (Md + P_fix, M, K_pad) float32 (donated in-place!)
    j_blk_f32: jax.Array,   # (P_fix, MM) float32
    c_occ_f32: jax.Array,   # (M, K_pad) float32
    iu: jax.Array,
    ju: jax.Array,
    p0: jax.Array,          # scalar int32 start row
    m: int,
) -> jax.Array:
    """Unpack one FP32 3c aux block, project onto occupied MOs, and write in-place into `x_half_f32`."""
    p_len = j_blk_f32.shape[0]
    j_mat = jnp.zeros((p_len, m, m), dtype=jnp.float32)
    j_mat = j_mat.at[:, ju, iu].set(j_blk_f32)
    j_mat = j_mat.at[:, iu, ju].set(j_blk_f32)
    x_blk = jnp.matmul(j_mat, c_occ_f32, precision=jax.lax.Precision.HIGHEST)
    return jax.lax.dynamic_update_slice(x_half_f32, x_blk, (p0, jnp.int32(0), jnp.int32(0)))


@partial(jax.jit, static_argnames=("m", "md", "k_sub"))
def _direct_rik_transform_slice_gpu(
    m_fac_j: jax.Array,     # (n_eff_blk, Md) float32 or float64
    x_half_f32: jax.Array,  # (Md + P_fix, M, K_pad) float32
    i0: jax.Array,          # scalar int32 MO offset
    m: int,
    md: int,
    k_sub: int,
) -> jax.Array:
    """Slice `x_half[:md, :, i0:i0+k_sub]`, transform `B = M_fac @ X`, and accumulate `B B^T` (FP64)."""
    x_sub = jax.lax.dynamic_slice(x_half_f32, (jnp.int32(0), jnp.int32(0), i0), (md, m, k_sub)).reshape(md, m * k_sub)
    b_sub = jnp.matmul(m_fac_j, x_sub.astype(m_fac_j.dtype), precision=jax.lax.Precision.HIGHEST)
    b_3d = b_sub.reshape(m_fac_j.shape[0], m, k_sub)
    b_2d = jnp.transpose(b_3d, (1, 0, 2)).reshape(m, -1)
    return jnp.matmul(b_2d, b_2d.T, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)


@partial(jax.jit, static_argnames=("m",))
def _direct_rik_half_proj_gpu(
    j_blk_f32: jax.Array,  # (P_fix, MM) float32
    c_occ_f32: jax.Array,  # (M, K_sb) float32
    iu: jax.Array,
    ju: jax.Array,
    m: int,
) -> jax.Array:
    """Unpack one FP32 3c aux block and project onto occupied MOs -> `(P_fix, M, K_sb)` FP32."""
    p_len = j_blk_f32.shape[0]
    j_mat = jnp.zeros((p_len, m, m), dtype=jnp.float32)
    j_mat = j_mat.at[:, ju, iu].set(j_blk_f32)
    j_mat = j_mat.at[:, iu, ju].set(j_blk_f32)
    return jnp.matmul(j_mat, c_occ_f32, precision=jax.lax.Precision.HIGHEST)


@partial(jax.jit, static_argnames=("m",))
def _direct_rik_transform_accum_gpu(
    m_fac_j: jax.Array,    # (n_eff_blk, Md) float32 or float64
    x_sub_f32: jax.Array,  # (Md, M * k_sub) float32
    m: int,
) -> jax.Array:
    """Transform `B = M_fac @ X_half` and accumulate `K_blk = sum_{p,i} B_{p,.,i} B_{p,.,i}^T` (FP64)."""
    b_sub = jnp.matmul(m_fac_j, x_sub_f32.astype(m_fac_j.dtype), precision=jax.lax.Precision.HIGHEST)
    b_3d = b_sub.reshape(m_fac_j.shape[0], m, -1)
    b_2d = jnp.transpose(b_3d, (1, 0, 2)).reshape(m, -1)
    return jnp.matmul(b_2d, b_2d.T, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)


def _compute_exchange_ri_k_direct_mo(
    exch_fit: ExchangeLRFitData,
    c_occ: jax.Array | np.ndarray,
) -> jax.Array:
    """Matrix-free aux-blocked / MO-projected CUDA RI-K for arbitrary `c_occ (M, K)`."""
    from .cuda_ffi import eval_3c_aux_block_cuda

    assert exch_fit.direct_rqm is not None
    assert exch_fit.direct_ao_pairs is not None
    assert exch_fit.direct_aux_blocks is not None
    assert exch_fit.direct_m_fac is not None

    m = exch_fit.m
    md = exch_fit.md
    mm = (m * (m + 1)) // 2
    p_blk_fixed = exch_fit.direct_p_blk
    c_np = np.asarray(c_occ, dtype=np.float32)
    k_tot = int(c_np.shape[1])
    if k_tot == 0:
        return jnp.zeros((m, m), dtype=jnp.float64)

    # Choose fixed sub-chunk k_sub (<= 256 MiB per transform GEMM) and GPU-resident MO super-batch (<= 2.0 GiB VRAM)
    k_sub = max(1, min(16, (256 * 1024 * 1024) // max(md * m * 4, 1)))
    k_sub = min(k_sub, k_tot)
    gpu_x_budget = 2 * 1024 * 1024 * 1024
    k_gpu_raw = gpu_x_budget // max((md + p_blk_fixed) * m * 4, 1)
    keep_x_on_gpu = k_gpu_raw >= k_sub
    if keep_x_on_gpu:
        k_super = min(k_tot, max(k_sub, (k_gpu_raw // k_sub) * k_sub))
    else:
        k_super_raw = max(k_sub, (4 * 1024 * 1024 * 1024) // max(md * m * 4, 1))
        k_super = min(k_tot, max(k_sub, (k_super_raw // k_sub) * k_sub))

    m_fac_src = exch_fit.direct_m_fac
    m_fac_on_gpu = exch_fit.direct_m_fac_on_gpu
    n_eff = exch_fit.n_eff
    m_fac_row_blk = max(256, min(n_eff, (256 * 1024 * 1024) // max(md * (8 if m_fac_src.dtype == np.float64 else 4), 1)))

    k_acc = jnp.zeros((m, m), dtype=jnp.float64)
    for s0 in range(0, k_tot, k_super):
        s1 = min(k_tot, s0 + k_super)
        k_cur = s1 - s0
        # Pad super-batch to fixed multiple of k_sub (exact k_super if > 1 batch) so JIT compiles ONCE!
        k_pad = k_super if (k_tot > k_super) else (((k_cur + k_sub - 1) // k_sub) * k_sub)
        if k_pad == k_cur:
            c_sb_j = jnp.asarray(c_np[:, s0:s1], dtype=jnp.float32)
        else:
            c_pad_np = np.zeros((m, k_pad), dtype=np.float32)
            c_pad_np[:, :k_cur] = c_np[:, s0:s1]
            c_sb_j = jnp.asarray(c_pad_np, dtype=jnp.float32)

        if keep_x_on_gpu:
            # In-place donated GPU accumulator: zero host RAM, zero PCIe, zero page faults!
            x_half_j = jnp.zeros((md + p_blk_fixed, m, k_pad), dtype=jnp.float32)
            for p0, _p1, aux_blk_arrs in exch_fit.direct_aux_blocks:
                j_blk = eval_3c_aux_block_cuda(
                    exch_fit.direct_rqm, *exch_fit.direct_ao_pairs, *aux_blk_arrs,
                    m_funcs=m, mm=mm, p_blk=p_blk_fixed, normalize=exch_fit.direct_normalize,
                )
                x_half_j = _direct_rik_half_proj_scatter_gpu(
                    x_half_j, j_blk, c_sb_j, exch_fit.iu_j, exch_fit.ju_j, jnp.asarray(p0, dtype=jnp.int32), m
                )
            for i0 in range(0, k_cur, k_sub):
                i0_j = jnp.asarray(i0, dtype=jnp.int32)
                if m_fac_on_gpu:
                    assert isinstance(m_fac_src, jax.Array)
                    k_acc = k_acc + _direct_rik_transform_slice_gpu(m_fac_src, x_half_j, i0_j, m, md, k_sub)
                else:
                    for r0 in range(0, n_eff, m_fac_row_blk):
                        r1 = min(n_eff, r0 + m_fac_row_blk)
                        k_acc = k_acc + _direct_rik_transform_slice_gpu(
                            jnp.asarray(m_fac_src[r0:r1]), x_half_j, i0_j, m, md, k_sub
                        )
            del x_half_j
        else:
            n_subs = k_pad // k_sub
            x_subs_np = [np.zeros((md, m, k_sub), dtype=np.float32) for _ in range(n_subs)]
            for p0, p1, aux_blk_arrs in exch_fit.direct_aux_blocks:
                j_blk = eval_3c_aux_block_cuda(
                    exch_fit.direct_rqm, *exch_fit.direct_ao_pairs, *aux_blk_arrs,
                    m_funcs=m, mm=mm, p_blk=p_blk_fixed, normalize=exch_fit.direct_normalize,
                )
                x_blk_np = np.asarray(
                    jax.device_get(_direct_rik_half_proj_gpu(j_blk, c_sb_j, exch_fit.iu_j, exch_fit.ju_j, m)),
                    dtype=np.float32,
                )[: p1 - p0]
                for b_idx in range(n_subs):
                    x_subs_np[b_idx][p0:p1] = x_blk_np[:, :, b_idx * k_sub : (b_idx + 1) * k_sub]
            for b_idx in range(n_subs):
                if b_idx * k_sub >= k_cur:
                    break
                x_2d_j = jnp.asarray(x_subs_np[b_idx].reshape(md, m * k_sub), dtype=jnp.float32)
                if m_fac_on_gpu:
                    assert isinstance(m_fac_src, jax.Array)
                    k_acc = k_acc + _direct_rik_transform_accum_gpu(m_fac_src, x_2d_j, m)
                else:
                    for r0 in range(0, n_eff, m_fac_row_blk):
                        r1 = min(n_eff, r0 + m_fac_row_blk)
                        k_acc = k_acc + _direct_rik_transform_accum_gpu(jnp.asarray(m_fac_src[r0:r1]), x_2d_j, m)
            del x_subs_np

    return 0.5 * (k_acc + k_acc.T)


@partial(jax.jit, static_argnames=("m",))
def _ri_k_chunk_rho_gpu(
    b_pk_blk: jax.Array,  # (C, MM)
    rho_s: jax.Array,     # (M, M) real or complex spin density P_sigma
    iu: jax.Array,
    ju: jax.Array,
    m: int,
) -> jax.Array:
    """Compute exact RI-K contribution `sum_c B_c rho_s B_c` for arbitrary density matrix `rho_s`."""
    c_len = b_pk_blk.shape[0]
    b_mat = jnp.zeros((c_len, m, m), dtype=b_pk_blk.dtype)
    b_mat = b_mat.at[:, ju, iu].set(b_pk_blk)
    b_mat = b_mat.at[:, iu, ju].set(b_pk_blk)
    bp = jnp.matmul(b_mat, rho_s.astype(b_pk_blk.dtype if jnp.isrealobj(rho_s) else (jnp.complex64 if b_pk_blk.dtype == jnp.float32 else jnp.complex128)), precision=jax.lax.Precision.HIGHEST)
    k_blk = jnp.einsum("cmk,ckn->mn", bp, b_mat, precision=jax.lax.Precision.HIGHEST)
    return k_blk.astype(jnp.float64 if jnp.isrealobj(rho_s) else jnp.complex128)


def compute_exchange_ri_k(
    exch_fit: ExchangeLRFitData,
    *,
    c_occ: jax.Array | np.ndarray | None = None,
    rho_s: jax.Array | np.ndarray | None = None,
    chunk_p: int = 64,
) -> jax.Array:
    """Evaluate exact positive-semidefinite RI-K AO exchange matrix `K_sigma (M, M)` in FP64.

    Pass unscaled orthonormal occupied MOs `c_occ (M, N_occ)` (`P_sigma = c_occ @ c_occ.T`) for
    the fast `O(N_eff M^2 N_occ)` GPU GEMM path, or arbitrary `rho_s (M, M)` (real or complex)
    for general density contraction `sum_p B_p rho_s B_p`.
    """
    m = exch_fit.m
    n_eff = exch_fit.n_eff
    if c_occ is None and rho_s is None:
        raise ValueError("Provide either `c_occ` or `rho_s` to compute_exchange_ri_k.")

    if exch_fit.cosx_data is not None:
        from .cosx import evaluate_cosx_exchange

        if rho_s is not None:
            r_in = jnp.asarray(rho_s)
            if jnp.isrealobj(r_in):
                return evaluate_cosx_exchange(exch_fit.cosx_data, r_in)  # type: ignore[return-value]
            k_re = evaluate_cosx_exchange(exch_fit.cosx_data, r_in.real)
            return jnp.asarray(k_re, dtype=jnp.complex128)
        assert c_occ is not None
        c32 = jnp.asarray(c_occ, dtype=jnp.float32)
        d_mat = jnp.matmul(c32, c32.T, precision=jax.lax.Precision.HIGHEST)
        return evaluate_cosx_exchange(exch_fit.cosx_data, d_mat)  # type: ignore[return-value]

    use_mo = (c_occ is not None) and (c_occ.shape[1] > 0)
    if exch_fit.direct_mode:
        if use_mo:
            assert c_occ is not None
            return _compute_exchange_ri_k_direct_mo(exch_fit, c_occ)
        assert rho_s is not None
        r_np = np.asarray(rho_s)
        if np.isrealobj(r_np):
            r_sym = 0.5 * (r_np + r_np.T)
            evals, evecs = np.linalg.eigh(r_sym)
            pos = evals > 1e-12
            neg = evals < -1e-12
            k_tot = jnp.zeros((m, m), dtype=jnp.float64)
            if np.any(pos):
                c_pos = evecs[:, pos] * np.sqrt(evals[pos])[None, :]
                k_tot = k_tot + _compute_exchange_ri_k_direct_mo(exch_fit, c_pos)
            if np.any(neg):
                c_neg = evecs[:, neg] * np.sqrt(-evals[neg])[None, :]
                k_tot = k_tot - _compute_exchange_ri_k_direct_mo(exch_fit, c_neg)
            return 0.5 * (k_tot + k_tot.T)
        # Complex Hermitian fallback via real symmetric Re(rho) + skew-symmetric Im(rho)
        re_s = 0.5 * (r_np.real + r_np.real.T)
        im_s = 0.5 * (r_np.imag - r_np.imag.T)
        k_re = compute_exchange_ri_k(exch_fit, rho_s=re_s)
        if np.max(np.abs(im_s)) <= 1e-14:
            return k_re.astype(jnp.complex128)
        # Anti-symmetric real matrix Im(rho) = U Sigma V^T via Hermitian i*Im(rho)
        evals_i, evecs_i = np.linalg.eigh(1j * im_s)
        k_im = jnp.zeros((m, m), dtype=jnp.complex128)
        for mask, sgn in ((evals_i > 1e-12, -1j), (evals_i < -1e-12, 1j)):
            if np.any(mask):
                v_c = evecs_i[:, mask] * np.sqrt(np.abs(evals_i[mask]))[None, :]
                vr, vi = v_c.real, v_c.imag
                # sum B (vr + i vi)(vr - i vi)^T B = B(vr vr^T + vi vi^T)B + i B(vi vr^T - vr vi^T)B
                # Note B(vi vr^T - vr vi^T)B is recovered via (vr+vi)(vr+vi)^T etc.; for Hermitian rho_s,
                # direct Re(B v) + i Im(B v) uses exact linearity on (vr, vi)
                k_rr = _compute_exchange_ri_k_direct_mo(exch_fit, vr)
                k_ii = _compute_exchange_ri_k_direct_mo(exch_fit, vi)
                k_im = k_im + sgn * (k_rr + k_ii)
        return k_re.astype(jnp.complex128) + k_im

    if use_mo:
        assert c_occ is not None
        c_j = jnp.asarray(c_occ, dtype=exch_fit.work_dtype)
        k_acc = jnp.zeros((m, m), dtype=jnp.float64)
        for p0 in range(0, n_eff, chunk_p):
            p1 = min(n_eff, p0 + chunk_p)
            blk = exch_fit.b_packed[p0:p1] if exch_fit.on_gpu else jnp.asarray(exch_fit.b_packed[p0:p1], dtype=exch_fit.work_dtype)
            k_acc = k_acc + _ri_k_chunk_mo_gpu(blk, c_j, exch_fit.iu_j, exch_fit.ju_j, m)
        return 0.5 * (k_acc + k_acc.T)

    assert rho_s is not None
    r_j = jnp.asarray(rho_s)
    is_real = jnp.isrealobj(r_j)
    k_acc = jnp.zeros((m, m), dtype=jnp.float64 if is_real else jnp.complex128)
    for p0 in range(0, n_eff, chunk_p):
        p1 = min(n_eff, p0 + chunk_p)
        blk = exch_fit.b_packed[p0:p1] if exch_fit.on_gpu else jnp.asarray(exch_fit.b_packed[p0:p1], dtype=exch_fit.work_dtype)
        k_acc = k_acc + _ri_k_chunk_rho_gpu(blk, r_j, exch_fit.iu_j, exch_fit.ju_j, m)
    return 0.5 * (k_acc + jnp.conj(k_acc.T)) if not is_real else 0.5 * (k_acc + k_acc.T)
