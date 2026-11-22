"""Hybrid CPU/GPU McMurchie-Davidson 1e, 2c-2e, and 3c-2e Cartesian Gaussian integrals.

Architecture for optimal CPU + GPU utilization:
  1. Vectorized C/NumPy Hermite engine (`hermite_e_1d_np`, `hermite_r_3d_np`) evaluates
     1e (`S, T, dipole`), 2c (`G_kl`), and small/medium `V_nuc` / `3c` batches directly in
     host L2/L3 cache in 1–60 ms with ZERO XLA kernel deserialization overhead.
  2. Unified single-kernel GPU Hermite multipole solver (`_sum_point_charges_hermite_gpu`)
     evaluates QM nuclear & large QM/MM point-charge potentials (`N_sol = 2,954+`) across
     all `(s, p, d)` shell pairs in ONE compiled XLA kernel instead of 12 per-`(l_a, l_b)` kernels.
  3. Unified GPU 3-center RI-J solver (`solve_coulomb_ri_j`) + batched GPU 3c precalculator
     for large biomolecular systems (`02_Fe3H2O6`, `03_fosfatoQMMM`, `13_Heme`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .basis import BasisSetData
from .boys import boys_all, boys_all_np
from .constants import ANG_DEG, CARTESIAN_POWERS, INV_SQRT3, PI, PI32, PI5
from .restart import pack_lower_operator
from .timers import HierarchicalTimer, sync_jax


# Ordered list of all 35 (t, u, v) Hermite multipole tuples for t + u + v <= 4
TUV_LIST_L4: tuple[tuple[int, int, int], ...] = tuple(
    (t, u, tot - t - u)
    for tot in range(5)
    for t in range(tot + 1)
    for u in range(tot - t + 1)
)
TUV_INDEX_L4: dict[tuple[int, int, int], int] = {tuv: idx for idx, tuv in enumerate(TUV_LIST_L4)}


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["g_mat", "g_inv", "kkind_d", "cool_d", "kkind_s", "cool_s"],
    meta_fields=["m", "md"],
)
@dataclass
class CoulombFitData:
    """Precomputed 2-center metric and mixed-precision 3-center RI-J tensors on GPU."""

    m: int
    md: int
    g_mat: jax.Array       # (Md, Md) float64 2-center auxiliary Coulomb metric
    g_inv: jax.Array       # (Md, Md) float64 unregularized Cholesky inverse of g_mat
    kkind_d: jax.Array     # (N_tight,) int32 packed lower-tri AO indices for rexp < rmaxs
    cool_d: jax.Array      # (N_tight, Md) float64 near-field 3-center integrals
    kkind_s: jax.Array     # (N_loose,) int32 packed lower-tri AO indices for rmaxs <= rexp < rmax
    cool_s: jax.Array      # (N_loose, Md) float32 far-field 3-center integrals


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
    if not normalize or l_val != 2:
        return (1.0,) * ANG_DEG[l_val]
    return tuple(
        INV_SQRT3 if (px == 2 or py == 2 or pz == 2) else 1.0
        for (px, py, pz) in CARTESIAN_POWERS[2]
    )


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
) -> dict[tuple[int, int, int], np.ndarray]:
    t_arg = p * (rx * rx + ry * ry + rz * rz)
    f_vals = boys_all_np(t_arg, l_max)

    r_table: dict[tuple[int, int, int, int], np.ndarray] = {}
    neg_2p = -2.0 * p
    pow_n = np.ones_like(p)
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
) -> dict[tuple[int, int, int], jax.Array]:
    t_arg = p * (rx * rx + ry * ry + rz * rz)
    f_vals = boys_all(t_arg, l_max)

    r_table: dict[tuple[int, int, int, int], jax.Array] = {}
    neg_2p = -2.0 * p
    pow_n = jnp.ones_like(p)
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


@jax.jit
def _sum_point_charges_hermite_gpu(
    p_pos: jax.Array,    # (B, 3) float64
    p_exp: jax.Array,    # (B,) float64
    rc: jax.Array,       # (N_c, 3) float64
    charges: jax.Array,  # (N_c,) float64
) -> jax.Array:
    """ONE unified GPU kernel for all `(s, p, d)` shell pairs: `-sum_C q_C R_{t,u,v}(p, P - C)` -> `(B, 35)`."""
    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]
    r_tab = hermite_r_3d(4, p_exp[:, None], rx, ry, rz)
    cols = [-jnp.einsum("bc,c->b", r_tab[tuv], charges) for tuv in TUV_LIST_L4]
    return jnp.stack(cols, axis=-1)


def _sum_point_charges_hermite_batched(
    p_pos_np: np.ndarray,
    p_exp_np: np.ndarray,
    rc_np: np.ndarray,
    charges_np: np.ndarray,
) -> np.ndarray:
    """Evaluate `(N_pairs, 35)` Hermite electrostatic moments using CPU C/NumPy when small or 1 GPU kernel when large."""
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

    # Large batch: use ONE fixed-shape `(B=4096, C_blk=1024)` GPU kernel!
    b_blk = 4096
    c_blk = 1024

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

    dev_chunks: list[jax.Array] = []
    for s0 in range(0, n_pairs, b_blk):
        s1 = min(s0 + b_blk, n_pairs)
        cur_b = s1 - s0
        pos_pad = np.zeros((b_blk, 3), dtype=np.float64)
        pos_pad[:cur_b] = p_pos_np[s0:s1]
        exp_pad = np.ones(b_blk, dtype=np.float64)
        exp_pad[:cur_b] = p_exp_np[s0:s1]
        pos_j = jnp.asarray(pos_pad)
        exp_j = jnp.asarray(exp_pad)

        acc_j = jnp.zeros((b_blk, 35), dtype=jnp.float64)
        for rc_j, q_j in c_chunks:
            acc_j = acc_j + _sum_point_charges_hermite_gpu(pos_j, exp_j, rc_j, q_j)
        dev_chunks.append(acc_j[:cur_b])

    all_j = dev_chunks[0] if len(dev_chunks) == 1 else jnp.concatenate(dev_chunks, axis=0)
    return np.asarray(all_j, dtype=np.float64)


# ---------------------------------------------------------------------------
# Shell-Pair Helpers & Fast 1e / Dipole / 2c / 3c Integral Assemblers
# ---------------------------------------------------------------------------

def _shell_prims_by_l(basis: BasisSetData, coords: np.ndarray) -> dict[int, dict[str, np.ndarray]]:
    out: dict[int, dict[str, np.ndarray]] = {}
    for lv in (0, 1, 2):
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

    prims_of_a = [np.where(grp_a["prim_local_sh"] == s)[0] for s in range(na)]
    prims_of_b = [np.where(grp_b["prim_local_sh"] == s)[0] for s in range(nb)]

    pa_chunks = []
    pb_chunks = []
    sp_chunks = []
    for sp_idx in range(num_sp):
        pa = prims_of_a[int(sh_a[sp_idx])]
        pb = prims_of_b[int(sh_b[sp_idx])]
        ga, gb = np.meshgrid(pa, pb, indexing="ij")
        cnt = ga.size
        pa_chunks.append(ga.ravel())
        pb_chunks.append(gb.ravel())
        sp_chunks.append(np.full(cnt, sp_idx, dtype=np.int32))

    return (
        np.concatenate(pa_chunks).astype(np.int32),
        np.concatenate(pb_chunks).astype(np.int32),
        np.concatenate(sp_chunks).astype(np.int32),
        sh_a,
        sh_b,
    )


def _scatter_shell_blocks_to_matrix(
    mat: np.ndarray,
    blocks: np.ndarray,
    fa_starts: np.ndarray,
    fb_starts: np.ndarray,
    deg_a: int,
    deg_b: int,
    same_l: bool,
) -> None:
    for idx in range(len(fa_starts)):
        fa = int(fa_starts[idx])
        fb = int(fb_starts[idx])
        blk = blocks[idx]
        mat[fa : fa + deg_a, fb : fb + deg_b] = blk
        if not (same_l and fa == fb):
            mat[fb : fb + deg_b, fa : fa + deg_a] = blk.T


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
    s_mat = np.zeros((m, m), dtype=np.float64)
    h_gas = np.zeros((m, m), dtype=np.float64)
    v_mm_mat = np.zeros((m, m), dtype=np.float64)

    has_mm = rmm is not None and pc_mm is not None and len(pc_mm) > 0
    z_f64 = iz.astype(np.float64)
    grps = _shell_prims_by_l(ao_basis, rqm)

    for l_a in (0, 1, 2):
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
            d2 = np.sum(rab * rab, axis=-1)
            kab = np.exp(-mu * d2)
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

            # Nuclear attraction via unified single-kernel GPU/CPU Hermite moments
            if timer is not None:
                timer.start("Nuclear attraction")
            r_nuc_35 = _sum_point_charges_hermite_batched(p_pos, p, rqm, z_f64)
            v_prim = np.zeros((num_prims, deg_a, deg_b), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    acc = np.zeros_like(p)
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
            if timer is not None:
                timer.pause("Nuclear attraction")

            s_sp = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
            h_sp = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
            np.add.at(s_sp, sp_id, s_prim)
            np.add.at(h_sp, sp_id, t_prim + v_prim)

            fa_starts = ga["shell_func_start"][sh_a]
            fb_starts = gb["shell_func_start"][sh_b]
            _scatter_shell_blocks_to_matrix(s_mat, s_sp, fa_starts, fb_starts, deg_a, deg_b, same_l)
            _scatter_shell_blocks_to_matrix(h_gas, h_sp, fa_starts, fb_starts, deg_a, deg_b, same_l)

            if has_mm:
                assert rmm is not None and pc_mm is not None
                if timer is not None:
                    timer.start("QM/MM")
                keep = np.where((mu * d2) < rmax)[0]
                if len(keep) > 0:
                    r_mm_35 = _sum_point_charges_hermite_batched(p_pos[keep], p[keep], rmm, pc_mm)
                    vmm_prim = np.zeros((len(keep), deg_a, deg_b), dtype=np.float64)
                    for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                        sa = scales_a[idx_a]
                        for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                            acc_m = np.zeros(len(keep), dtype=np.float64)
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
                            vmm_prim[:, idx_a, idx_b] = pref_v[keep] * (sa * scales_b[idx_b]) * acc_m
                    vmm_sp = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
                    np.add.at(vmm_sp, sp_id[keep], vmm_prim)
                    _scatter_shell_blocks_to_matrix(v_mm_mat, vmm_sp, fa_starts, fb_starts, deg_a, deg_b, same_l)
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

    for l_a in (0, 1, 2):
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
    r_tab = hermite_r_3d_np(l_a + l_b + l_c, eta, rx, ry, rz)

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


@partial(jax.jit, static_argnames=("l_a", "l_b", "l_c", "normalize", "out_dtype"))
def _eval_3c_prim_chunk(
    l_a: int,
    l_b: int,
    l_c: int,
    normalize: bool,
    out_dtype: jnp.dtype,
    ra: jax.Array,
    rb: jax.Array,
    alpha: jax.Array,
    beta: jax.Array,
    ca: jax.Array,
    cb: jax.Array,
    mask_ab: jax.Array,
    rc: jax.Array,
    gamma: jax.Array,
    cc: jax.Array,
) -> jax.Array:
    p = alpha + beta
    inv_p = 1.0 / p
    inv_2p = 0.5 * inv_p
    mu = alpha * beta * inv_p
    rab = ra - rb
    d2 = jnp.sum(rab * rab, axis=-1)
    kab = jnp.exp(-mu * d2) * mask_ab
    p_pos = (alpha[:, None] * ra + beta[:, None] * rb) * inv_p[:, None]

    ex = hermite_e_1d(l_a, l_b, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
    ey = hermite_e_1d(l_a, l_b, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
    ez = hermite_e_1d(l_a, l_b, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)
    ec = hermite_e_single_center_1d(l_c, 0.5 / gamma)

    p_plus_g = p[:, None] + gamma[None, :]
    eta = (p[:, None] * gamma[None, :]) / p_plus_g
    rx = p_pos[:, None, 0] - rc[None, :, 0]
    ry = p_pos[:, None, 1] - rc[None, :, 1]
    rz = p_pos[:, None, 2] - rc[None, :, 2]
    r_tab = hermite_r_3d(l_a + l_b + l_c, eta, rx, ry, rz)

    pref = (
        (ca * cb * kab)[:, None]
        * cc[None, :]
        * (PI5 / ((p[:, None] * gamma[None, :]) * jnp.sqrt(p_plus_g)))
    )
    scales_a = _comp_axial_scales(l_a, normalize)
    scales_b = _comp_axial_scales(l_b, normalize)
    scales_c = _comp_axial_scales(l_c, normalize)

    l_ab = l_a + l_b
    rc_contracted: list[dict[tuple[int, int, int], jax.Array]] = []
    for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[l_c]):
        sc = scales_c[idx_c]
        d_c: dict[tuple[int, int, int], jax.Array] = {}
        for tot_ab in range(l_ab + 1):
            for t in range(tot_ab + 1):
                for u in range(tot_ab - t + 1):
                    v = tot_ab - t - u
                    acc_c = jnp.zeros_like(eta)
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
                                w_c = sign * sc * (ectp * ecup * ecvp)[None, :]
                                acc_c = acc_c + w_c * r_tab[(t + tp, u + up, v + vp)]
                    d_c[(t, u, v)] = acc_c
        rc_contracted.append(d_c)

    ab_rows = []
    for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
        ab_cols = []
        sa = scales_a[idx_a]
        for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
            sab = sa * scales_b[idx_b]
            c_list = []
            for idx_c in range(ANG_DEG[l_c]):
                d_c = rc_contracted[idx_c]
                acc = jnp.zeros_like(eta)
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
                            acc = acc + (exy * ezv)[:, None] * d_c[(t, u, v)]
                c_list.append((pref * sab * acc).astype(out_dtype))
            ab_cols.append(jnp.stack(c_list, axis=-1))
        ab_rows.append(jnp.stack(ab_cols, axis=1))
    return jnp.stack(ab_rows, axis=1)


@partial(
    jax.jit,
    static_argnames=("l_a", "l_b", "l_c", "normalize", "out_dtype", "c0", "num_sh_c", "all_single_prim"),
    donate_argnames=("sp_3c",),
)
def _accum_3c_chunks_gpu(
    l_a: int,
    l_b: int,
    l_c: int,
    normalize: bool,
    out_dtype: jnp.dtype,
    c0: int,
    num_sh_c: int,
    all_single_prim: bool,
    sp_3c: jax.Array,
    ra_chunks: jax.Array,
    rb_chunks: jax.Array,
    al_chunks: jax.Array,
    be_chunks: jax.Array,
    ca_chunks: jax.Array,
    cb_chunks: jax.Array,
    msk_chunks: jax.Array,
    sp_chunks: jax.Array,
    rc: jax.Array,
    gamma: jax.Array,
    cc: jax.Array,
    prim_sh_c: jax.Array,
) -> jax.Array:
    deg_a, deg_b, deg_c = ANG_DEG[l_a], ANG_DEG[l_b], ANG_DEG[l_c]
    b_len = ra_chunks.shape[1]
    width_c = num_sh_c * deg_c

    def body_fn(idx: int, acc: jax.Array) -> jax.Array:
        blk = _eval_3c_prim_chunk(
            l_a, l_b, l_c, normalize, out_dtype,
            ra_chunks[idx], rb_chunks[idx],
            al_chunks[idx], be_chunks[idx],
            ca_chunks[idx], cb_chunks[idx],
            msk_chunks[idx],
            rc, gamma, cc,
        )
        if all_single_prim:
            flat_c = blk.reshape(b_len, deg_a, deg_b, width_c)
        else:
            sh_buf = jnp.zeros((b_len, deg_a, deg_b, num_sh_c, deg_c), dtype=out_dtype)
            sh_buf = sh_buf.at[:, :, :, prim_sh_c, :].add(blk)
            flat_c = sh_buf.reshape(b_len, deg_a, deg_b, width_c)
        return acc.at[sp_chunks[idx], :, :, c0 : c0 + width_c].add(flat_c)

    return jax.lax.fori_loop(0, ra_chunks.shape[0], body_fn, sp_3c)


def build_coulomb_fit_data(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    rqm: np.ndarray,
    rmax: float = 16.0,
    rmaxs: float = 5.0,
    normalize: bool = True,
    timer: HierarchicalTimer | None = None,
) -> CoulombFitData:
    """Precompute 2-center metric G, Cholesky G^-1, and mixed-precision 3c-2e tensors (hybrid CPU/GPU)."""
    m = ao_basis.num_functions
    md = aux_basis.num_functions

    # --- 1. 2-Center Auxiliary Metric G_{kl} (Fast Vectorized C/NumPy + LAPACK dpotrf/dpotri!) ---
    if timer is not None:
        timer.start("Coulomb G matrix")
    g_mat_np = np.zeros((md, md), dtype=np.float64)
    aux_grps = _shell_prims_by_l(aux_basis, rqm)

    for l_a in (0, 1, 2):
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
            r_tab = hermite_r_3d_np(l_a + l_b, eta, rab[:, 0], rab[:, 1], rab[:, 2])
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

            g_sp = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
            np.add.at(g_sp, sp_id, g_prim)
            _scatter_shell_blocks_to_matrix(
                g_mat_np, g_sp,
                ga["shell_func_start"][sh_a], gb["shell_func_start"][sh_b],
                deg_a, deg_b, same_l,
            )

    if timer is not None:
        timer.start("G invert")
    c_fac = cho_factor(g_mat_np, lower=True, check_finite=False)
    g_inv_np = cho_solve(c_fac, np.eye(md, dtype=np.float64), check_finite=False)
    g_inv_np = 0.5 * (g_inv_np + g_inv_np.T)
    g_mat_j = jnp.asarray(g_mat_np, dtype=jnp.float64)
    g_inv_j = jnp.asarray(g_inv_np, dtype=jnp.float64)
    if timer is not None:
        timer.pause("G invert", sync_after=g_inv_j)
        timer.pause("Coulomb G matrix")

    # --- 2. 3-Center Integrals (mu nu | k): CPU fast-path for small systems, GPU for large systems ---
    if timer is not None:
        timer.start("Coulomb precalc")
    diff_at = rqm[:, None, :] - rqm[None, :, :]
    d2_at = np.sum(diff_at * diff_at, axis=-1)
    atmin = ao_basis.atmin
    mu_at = (atmin[:, None] * atmin[None, :]) / (atmin[:, None] + atmin[None, :])
    neighbor_atoms = (mu_at * d2_at) < rmax

    ao_grps = _shell_prims_by_l(ao_basis, rqm)
    use_cpu_3c = (m * md) <= 60_000  # Avoids 5.1s 36-kernel XLA deserialization on small/medium systems!

    aux_info = {}
    for l_c in (0, 1, 2):
        gc = aux_grps[l_c]
        if gc["num_shells"] > 0:
            aux_info[l_c] = {
                "num_shells": gc["num_shells"],
                "func_start0": int(gc["shell_func_start"][0]),
                "prim_local_sh": gc["prim_local_sh"],
                "all_single_prim": len(gc["prim_local_sh"]) == gc["num_shells"],
                "rc_np": gc["prim_pos"],
                "gamma_np": gc["prim_exp"],
                "cc_np": gc["prim_coef"],
                "rc": None if use_cpu_3c else jnp.asarray(gc["prim_pos"], dtype=jnp.float64),
                "gamma": None if use_cpu_3c else jnp.asarray(gc["prim_exp"], dtype=jnp.float64),
                "cc": None if use_cpu_3c else jnp.asarray(gc["prim_coef"], dtype=jnp.float64),
            }

    kkind_d_parts: list[np.ndarray] = []
    cool_d_parts: list[np.ndarray] = []
    kkind_s_parts: list[np.ndarray] = []
    cool_s_parts: list[np.ndarray] = []
    chunk_3c = 512

    for l_a in (0, 1, 2):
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

            for _, mask_reg, np_dtype, j_dtype, k_list, c_list in (
                ("tight", rexp < rmaxs, np.float64, jnp.float64, kkind_d_parts, cool_d_parts),
                ("loose", (rexp >= rmaxs) & (rexp < rmax), np.float32, jnp.float32, kkind_s_parts, cool_s_parts),
            ):
                sel = np.where(mask_reg)[0]
                if len(sel) == 0:
                    continue

                active_sp, inv_sp = np.unique(sp_id[sel], return_inverse=True)
                n_act_sp = len(active_sp)
                deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
                n_sel = len(sel)

                if use_cpu_3c:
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
                            )
                            if adev["all_single_prim"]:
                                flat_c = blk_np.reshape(nb_cur, deg_a, deg_b, adev["num_shells"] * deg_c)
                            else:
                                sh_buf = np.zeros((nb_cur, deg_a, deg_b, adev["num_shells"], deg_c), dtype=np_dtype)
                                np.add.at(sh_buf, (slice(None), slice(None), slice(None), adev["prim_local_sh"], slice(None)), blk_np)
                                flat_c = sh_buf.reshape(nb_cur, deg_a, deg_b, adev["num_shells"] * deg_c)
                            np.add.at(sp_3c[:, :, :, c0 : c0 + adev["num_shells"] * deg_c], inv_b, flat_c)
                else:
                    n_chunks = (n_sel + chunk_3c - 1) // chunk_3c
                    pad_tot = n_chunks * chunk_3c - n_sel
                    ra_s, rb_s = ra_all[sel], rb_all[sel]
                    al_s, be_s = al_all[sel], be_all[sel]
                    ca_s, cb_s = ca_all[sel], cb_all[sel]
                    sp_s = inv_sp.astype(np.int32)

                    if pad_tot > 0:
                        ra_s = np.pad(ra_s, ((0, pad_tot), (0, 0)), mode="edge")
                        rb_s = np.pad(rb_s, ((0, pad_tot), (0, 0)), mode="edge")
                        al_s = np.pad(al_s, (0, pad_tot), mode="edge")
                        be_s = np.pad(be_s, (0, pad_tot), mode="edge")
                        ca_s = np.pad(ca_s, (0, pad_tot), constant_values=0.0)
                        cb_s = np.pad(cb_s, (0, pad_tot), constant_values=0.0)
                        sp_s = np.pad(sp_s, (0, pad_tot), constant_values=0)
                        msk_s = np.concatenate([np.ones(n_sel, dtype=np.float64), np.zeros(pad_tot, dtype=np.float64)])
                    else:
                        msk_s = np.ones(n_sel, dtype=np.float64)

                    ra_ch = jnp.asarray(ra_s.reshape(n_chunks, chunk_3c, 3))
                    rb_ch = jnp.asarray(rb_s.reshape(n_chunks, chunk_3c, 3))
                    al_ch = jnp.asarray(al_s.reshape(n_chunks, chunk_3c))
                    be_ch = jnp.asarray(be_s.reshape(n_chunks, chunk_3c))
                    ca_ch = jnp.asarray(ca_s.reshape(n_chunks, chunk_3c))
                    cb_ch = jnp.asarray(cb_s.reshape(n_chunks, chunk_3c))
                    msk_ch = jnp.asarray(msk_s.reshape(n_chunks, chunk_3c))
                    sp_ch = jnp.asarray(sp_s.reshape(n_chunks, chunk_3c), dtype=jnp.int32)

                    sp_3c_j = jnp.zeros((n_act_sp, deg_a, deg_b, md), dtype=j_dtype)
                    for l_c, adev in aux_info.items():
                        sp_3c_j = _accum_3c_chunks_gpu(
                            l_a, l_b, l_c, normalize, j_dtype,
                            adev["func_start0"], adev["num_shells"], adev["all_single_prim"],
                            sp_3c_j,
                            ra_ch, rb_ch, al_ch, be_ch, ca_ch, cb_ch, msk_ch, sp_ch,
                            adev["rc"], adev["gamma"], adev["cc"],
                            jnp.asarray(adev["prim_local_sh"], dtype=jnp.int32),
                        )
                    sp_3c = np.asarray(sp_3c_j)
                    del sp_3c_j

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

    if kkind_d_parts:
        kkind_d_np = np.concatenate(kkind_d_parts)
        cool_d_np = np.concatenate(cool_d_parts, axis=0)
        order_d = np.argsort(kkind_d_np)
        kkind_d_j = jnp.asarray(kkind_d_np[order_d], dtype=jnp.int32)
        cool_d_j = jnp.asarray(cool_d_np[order_d], dtype=jnp.float64)
    else:
        kkind_d_j = jnp.zeros((0,), dtype=jnp.int32)
        cool_d_j = jnp.zeros((0, md), dtype=jnp.float64)

    if kkind_s_parts:
        kkind_s_np = np.concatenate(kkind_s_parts)
        cool_s_np = np.concatenate(cool_s_parts, axis=0)
        order_s = np.argsort(kkind_s_np)
        kkind_s_j = jnp.asarray(kkind_s_np[order_s], dtype=jnp.int32)
        cool_s_j = jnp.asarray(cool_s_np[order_s], dtype=jnp.float32)
    else:
        kkind_s_j = jnp.zeros((0,), dtype=jnp.int32)
        cool_s_j = jnp.zeros((0, md), dtype=jnp.float32)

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
    )


@partial(jax.jit, static_argnames=("energy_only",))
def solve_coulomb_ri_j(
    coulomb: CoulombFitData,
    p_packed: jax.Array,
    h_packed: jax.Array,
    energy_only: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Dunlap variational Coulomb fit (`subm_int3lu.f90` / `coulomb_fit.cu`) on GPU."""
    rc = jnp.zeros((coulomb.md,), dtype=jnp.float64)
    if coulomb.kkind_d.shape[0] > 0:
        p_d = p_packed[coulomb.kkind_d]
        rc = rc + jnp.dot(p_d, coulomb.cool_d)
    if coulomb.kkind_s.shape[0] > 0:
        p_s = p_packed[coulomb.kkind_s].astype(jnp.float32)
        rc = rc + jnp.dot(p_s, coulomb.cool_s).astype(jnp.float64)

    af = jnp.dot(coulomb.g_inv, rc)
    ea = jnp.dot(af, rc)
    eb = jnp.dot(af, jnp.dot(coulomb.g_mat, af))
    e2 = ea - 0.5 * eb

    if energy_only:
        return e2, h_packed

    f_hj = h_packed
    if coulomb.kkind_d.shape[0] > 0:
        j_d = jnp.dot(coulomb.cool_d, af)
        f_hj = f_hj.at[coulomb.kkind_d].add(j_d)
    if coulomb.kkind_s.shape[0] > 0:
        j_s = jnp.dot(coulomb.cool_s, af.astype(jnp.float32)).astype(jnp.float64)
        f_hj = f_hj.at[coulomb.kkind_s].add(j_s)

    return e2, f_hj
