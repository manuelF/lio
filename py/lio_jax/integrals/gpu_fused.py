"""Fused Pure-GPU 1e, 2c, 3c RI-J & Analytical QM/MM Force Engine (`s, p, 6d`).

Eliminates all per-step Python shell-pair expansion loops, dict lookups, and
host-device round-trips for persistent MD/AMBER/NEB/IRC trajectories by:
  1. Caching static basis-pair topology (`GPUIntegralTopology`) ONCE per basis set.
  2. Computing `S, T, V_nuc, V_mm, G, (ab|k)` in ONE fused `@jax.jit` GPU pass,
     sharing `E^{ij}_t` across 1e and 3c integrals, pre-scaling Boys `F_n`, and
     batching all auxiliary shells into a single `einsum` + row scatter per `(l_a, l_b)`.
  3. Computing all non-XC analytical forces (`dE_nuc, dS, dT, dV_nuc, dV_mm, dG, d3c`)
     in ONE fused `@jax.jit` GPU pass using batched cuBLAS GEMMs for `V_nuc`, `V_mm`,
     and 3-center RI-J gradients.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import DTypeLike as NpDTypeLike
import scipy.linalg

from lio_jax.backends.cuda_ffi import (
    cuda_ffi_available,
    eval_1e_2c_3c_cuda,
    eval_frc_vmm_fmm_far_cuda,
    eval_nonxc_forces_cuda,
    eval_vmm_fmm_far_cuda,
)
from lio_jax.core.basis import BasisSetData
from lio_jax.core.constants import ANG_DEG, CARTESIAN_POWERS, PI, PI5, PI32
from lio_jax.core.runtime import BoundedCache
from lio_jax.integrals.boys import boys_all
from lio_jax.integrals.coulomb_ri import CoulombFitData
from lio_jax.integrals.fmm_mm import build_mm_fmm_partition, compute_ens_far_np
from lio_jax.integrals.hermite import hermite_e_1d, hermite_e_single_center_1d, hermite_r_3d
from lio_jax.integrals.shell_pairs import (
    comp_axial_scales,
    expand_shell_pair_primitives,
    shell_prims_by_l,
)

__all__ = [
    "GPUIntegralTopology",
    "can_use_gpu_integrals",
    "eval_1e_and_coulomb_fused_gpu",
    "eval_nonxc_forces_fused_gpu",
    "finish_1e_and_coulomb_fused_gpu",
    "get_gpu_integral_topology",
    "launch_1e_and_coulomb_fused_gpu",
    "pack_mm_chunks",
    "pack_mm_flat",
]

MAX_GPU_FUSED_PRIM_PAIRS: int = 65_536
MAX_GPU_DENSE_COOL_BYTES: int = 256 * 1024 * 1024
MM_CHUNK_SIZE: int = 512
CPU_CHOLESKY_MD_CUTOFF: int = 512


@dataclass(frozen=True)
class _AOPairBlock:
    l_a: int
    l_b: int
    same_l: bool
    n_chunks: int
    b_blk: int
    at_a: jax.Array      # (n_chunks, b_blk) int32
    at_b: jax.Array      # (n_chunks, b_blk) int32
    al: jax.Array        # (n_chunks, b_blk) float64
    be: jax.Array        # (n_chunks, b_blk) float64
    p: jax.Array         # (n_chunks, b_blk) float64
    inv_p: jax.Array     # (n_chunks, b_blk) float64
    inv_2p: jax.Array    # (n_chunks, b_blk) float64
    mu: jax.Array        # (n_chunks, b_blk) float64
    ca_cb: jax.Array     # (n_chunks, b_blk) float64 (0 on padded rows)
    kk_mat: jax.Array    # (n_chunks, b_blk, deg_a*deg_b) int32 (mm sentinel on upper-tri diag / pad)
    fa_mat: jax.Array    # (n_chunks, b_blk, deg_a*deg_b) int32
    fb_mat: jax.Array    # (n_chunks, b_blk, deg_a*deg_b) int32
    sym_fac: jax.Array   # (n_chunks, b_blk) float64 (1.0 on same-shell diag, 2.0 off-diag, 0.0 pad)


@dataclass(frozen=True)
class _Aux2cBlock:
    l_a: int
    l_b: int
    same_l: bool
    at_a: jax.Array      # (N_cd,) int32
    at_b: jax.Array      # (N_cd,) int32
    al: jax.Array        # (N_cd,) float64
    be: jax.Array        # (N_cd,) float64
    eta: jax.Array       # (N_cd,) float64
    pref: jax.Array      # (N_cd,) float64
    fa_mat: jax.Array    # (N_cd, deg_a*deg_b) int32
    fb_mat: jax.Array    # (N_cd, deg_a*deg_b) int32
    sym_fac: jax.Array   # (N_cd,) float64 (1.0 same-shell, 2.0 off-diag)
    mask_scatter: jax.Array  # (N_cd, deg_a*deg_b) bool (True iff lower-tri or off-diag shell)


@dataclass(frozen=True)
class _Aux1cBlock:
    l_c: int
    at_c: jax.Array      # (K_c,) int32
    gamma: jax.Array     # (K_c,) float64
    cc: jax.Array        # (K_c,) float64
    cc_over_g: jax.Array # (K_c,) float64
    fc_mat: jax.Array    # (K_c, deg_c) int32


@dataclass(frozen=True)
class GPUIntegralTopology:
    """Static GPU basis-pair topology computed once per `(ao_basis, aux_basis, normalize)`."""

    m: int
    mm: int
    md: int
    normalize: bool
    ao_blocks: tuple[_AOPairBlock, ...]
    aux_2c_blocks: tuple[_Aux2cBlock, ...]
    aux_1c_blocks: tuple[_Aux1cBlock, ...]
    fc_all: jax.Array          # (F_tot,) int32 concatenated aux function indices across aux_1c_blocks
    aux_is_perm: bool          # True iff F_tot == md and fc_all is a bijection [0..md-1]
    aux_inv_perm: jax.Array | None  # (md,) int32 argsort(fc_all) when aux_is_perm
    tril_i: jax.Array          # (MM,) int32
    tril_j: jax.Array          # (MM,) int32
    kkind_full: jax.Array      # (MM,) int32 = arange(MM)
    cuda_flat: tuple[jax.Array, ...] | None = None  # 25 flat arrays for native CUDA FFI kernels


_TOPO_CACHE: BoundedCache[
    tuple[int, int, bool], tuple[BasisSetData, BasisSetData, GPUIntegralTopology]
] = BoundedCache(maxsize=16)


def can_use_gpu_integrals(ao_basis: BasisSetData, aux_basis: BasisSetData) -> bool:
    """Return True if the fused pure-GPU 1e/2c/3c/forces engine supports this basis pair."""
    if ao_basis.max_l > 2 or aux_basis.max_l > 2:
        return False
    m = ao_basis.num_functions
    md = aux_basis.num_functions
    mm = (m * (m + 1)) // 2
    if md * mm * 8 > MAX_GPU_DENSE_COOL_BYTES:
        return False
    n_p = int(ao_basis.shell_nprim.sum())
    if (n_p * (n_p + 1)) // 2 > MAX_GPU_FUSED_PRIM_PAIRS:
        return False
    devs = jax.devices()
    return bool(devs and devs[0].platform == "gpu")


def get_gpu_integral_topology(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    normalize: bool = True,
) -> GPUIntegralTopology:
    """Build or retrieve cached static `GPUIntegralTopology` for `(ao_basis, aux_basis, normalize)`."""
    key = (id(ao_basis), id(aux_basis), bool(normalize))
    cached = _TOPO_CACHE.get(key)
    if cached is not None and cached[0] is ao_basis and cached[1] is aux_basis:
        return cached[2]

    m = ao_basis.num_functions
    mm = (m * (m + 1)) // 2
    md = aux_basis.num_functions

    n_dummy = max(int(ao_basis.shell_atom.max()) + 1, int(aux_basis.shell_atom.max()) + 1)
    r_dummy = np.zeros((n_dummy, 3), dtype=np.float64)
    ao_grps = shell_prims_by_l(ao_basis, r_dummy)
    aux_grps = shell_prims_by_l(aux_basis, r_dummy)

    ao_blocks: list[_AOPairBlock] = []
    use_cuda_ffi = cuda_ffi_available()
    f_ao_at_a, f_ao_at_b, f_ao_la, f_ao_lb = [], [], [], []
    f_ao_fa0, f_ao_fb0, f_ao_same, f_ao_al, f_ao_be, f_ao_cacb = [], [], [], [], [], []
    for l_a in range(ao_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = ao_grps[l_a], ao_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = expand_shell_pair_primitives(ga, gb, same_l)
            n_tot = len(pa_idx)
            if n_tot == 0:
                continue

            at_a = ga["shell_atom"][sh_a][sp_id].astype(np.int32)
            at_b = gb["shell_atom"][sh_b][sp_id].astype(np.int32)
            al = ga["prim_exp"][pa_idx].astype(np.float64)
            be = gb["prim_exp"][pb_idx].astype(np.float64)
            ca_cb = (ga["prim_coef"][pa_idx] * gb["prim_coef"][pb_idx]).astype(np.float64)
            fa0 = ga["shell_func_start"][sh_a][sp_id].astype(np.int32)
            fb0 = gb["shell_func_start"][sh_b][sp_id].astype(np.int32)
            same_sh = (sh_a[sp_id] == sh_b[sp_id]) if same_l else np.zeros(n_tot, dtype=bool)

            if use_cuda_ffi:
                f_ao_at_a.append(at_a)
                f_ao_at_b.append(at_b)
                f_ao_la.append(np.full(n_tot, l_a, dtype=np.int32))
                f_ao_lb.append(np.full(n_tot, l_b, dtype=np.int32))
                f_ao_fa0.append(fa0)
                f_ao_fb0.append(fb0)
                f_ao_same.append(same_sh.astype(np.int32))
                f_ao_al.append(al)
                f_ao_be.append(be)
                f_ao_cacb.append(ca_cb)
                continue

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            q_dim = deg_a * deg_b
            p = al + be
            inv_p = 1.0 / p
            inv_2p = 0.5 * inv_p
            mu = al * be * inv_p
            sym_fac = np.where(same_sh, 1.0, 2.0).astype(np.float64)

            kk_mat = np.full((n_tot, q_dim), mm, dtype=np.int32)
            fa_mat = np.empty((n_tot, q_dim), dtype=np.int32)
            fb_mat = np.empty((n_tot, q_dim), dtype=np.int32)
            q_i = 0
            for ia in range(deg_a):
                fa = fa0 + ia
                for ib in range(deg_b):
                    fb = fb0 + ib
                    fa_mat[:, q_i] = fa
                    fb_mat[:, q_i] = fb
                    hi = np.maximum(fa, fb)
                    lo = np.minimum(fa, fb)
                    # LIO column-major lower-triangular packing (matches restart.py:pack_lower_operator)
                    kk = (lo * (2 * m - lo - 1)) // 2 + hi
                    if same_l and ia < ib:
                        kk = np.where(same_sh, mm, kk)
                    kk_mat[:, q_i] = kk
                    q_i += 1

            # Keep small/medium QM regions single-chunk (`n_chunks=1`, zero lax.scan launch overhead)
            b_blk = 4096 if (l_a + l_b <= 1) else 1024
            if n_tot <= b_blk:
                b_blk = n_tot
                n_chunks = 1
                pad = 0
            else:
                n_chunks = (n_tot + b_blk - 1) // b_blk
                pad = n_chunks * b_blk - n_tot

            def _pad_1d(
                arr: np.ndarray,
                val: float | int,
                *,
                _pad: int = pad,
                _n_chunks: int = n_chunks,
                _b_blk: int = b_blk,
            ) -> jax.Array:
                if _pad > 0:
                    arr = np.pad(arr, (0, _pad), constant_values=val)
                return jnp.asarray(arr.reshape((_n_chunks, _b_blk)))

            def _pad_2d(
                arr: np.ndarray,
                val: int,
                *,
                _pad: int = pad,
                _n_chunks: int = n_chunks,
                _b_blk: int = b_blk,
                _q_dim: int = q_dim,
            ) -> jax.Array:
                if _pad > 0:
                    arr = np.pad(arr, ((0, _pad), (0, 0)), constant_values=val)
                return jnp.asarray(arr.reshape((_n_chunks, _b_blk, _q_dim)))

            ao_blocks.append(
                _AOPairBlock(
                    l_a=l_a,
                    l_b=l_b,
                    same_l=same_l,
                    n_chunks=n_chunks,
                    b_blk=b_blk,
                    at_a=_pad_1d(at_a, 0),
                    at_b=_pad_1d(at_b, 0),
                    al=_pad_1d(al, 1.0),
                    be=_pad_1d(be, 1.0),
                    p=_pad_1d(p, 2.0),
                    inv_p=_pad_1d(inv_p, 0.5),
                    inv_2p=_pad_1d(inv_2p, 0.25),
                    mu=_pad_1d(mu, 0.5),
                    ca_cb=_pad_1d(ca_cb, 0.0),
                    kk_mat=_pad_2d(kk_mat, mm),
                    fa_mat=_pad_2d(fa_mat, 0),
                    fb_mat=_pad_2d(fb_mat, 0),
                    sym_fac=_pad_1d(sym_fac, 0.0),
                )
            )

    aux_2c_blocks: list[_Aux2cBlock] = []
    f_g2_at_a, f_g2_at_b, f_g2_la, f_g2_lb = [], [], [], []
    f_g2_fa0, f_g2_fb0, f_g2_same, f_g2_al, f_g2_be, f_g2_pref = [], [], [], [], [], []
    for l_a in range(aux_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = aux_grps[l_a], aux_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = expand_shell_pair_primitives(ga, gb, same_l)
            n_cd = len(pa_idx)
            if n_cd == 0:
                continue
            at_a = ga["shell_atom"][sh_a][sp_id].astype(np.int32)
            at_b = gb["shell_atom"][sh_b][sp_id].astype(np.int32)
            al = ga["prim_exp"][pa_idx].astype(np.float64)
            be = gb["prim_exp"][pb_idx].astype(np.float64)
            apb = al + be
            pref = (ga["prim_coef"][pa_idx] * gb["prim_coef"][pb_idx]) * (PI5 / (al * be * np.sqrt(apb)))
            fa0 = ga["shell_func_start"][sh_a][sp_id].astype(np.int32)
            fb0 = gb["shell_func_start"][sh_b][sp_id].astype(np.int32)
            same_sh = (sh_a[sp_id] == sh_b[sp_id]) if same_l else np.zeros(n_cd, dtype=bool)

            if use_cuda_ffi:
                f_g2_at_a.append(at_a)
                f_g2_at_b.append(at_b)
                f_g2_la.append(np.full(n_cd, l_a, dtype=np.int32))
                f_g2_lb.append(np.full(n_cd, l_b, dtype=np.int32))
                f_g2_fa0.append(fa0)
                f_g2_fb0.append(fb0)
                f_g2_same.append(same_sh.astype(np.int32))
                f_g2_al.append(al)
                f_g2_be.append(be)
                f_g2_pref.append(pref)
                continue

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            q_dim = deg_a * deg_b
            eta = (al * be) / apb
            sym_fac = np.where(same_sh, 1.0, 2.0).astype(np.float64)

            fa_mat = np.empty((n_cd, q_dim), dtype=np.int32)
            fb_mat = np.empty((n_cd, q_dim), dtype=np.int32)
            mask_sc = np.ones((n_cd, q_dim), dtype=bool)
            q_i = 0
            for ia in range(deg_a):
                for ib in range(deg_b):
                    fa_mat[:, q_i] = fa0 + ia
                    fb_mat[:, q_i] = fb0 + ib
                    if same_l and ia < ib:
                        mask_sc[:, q_i] = ~same_sh
                    q_i += 1

            aux_2c_blocks.append(
                _Aux2cBlock(
                    l_a=l_a,
                    l_b=l_b,
                    same_l=same_l,
                    at_a=jnp.asarray(at_a),
                    at_b=jnp.asarray(at_b),
                    al=jnp.asarray(al),
                    be=jnp.asarray(be),
                    eta=jnp.asarray(eta),
                    pref=jnp.asarray(pref),
                    fa_mat=jnp.asarray(fa_mat),
                    fb_mat=jnp.asarray(fb_mat),
                    sym_fac=jnp.asarray(sym_fac),
                    mask_scatter=jnp.asarray(mask_sc),
                )
            )

    aux_1c_blocks: list[_Aux1cBlock] = []
    fc_all_parts: list[np.ndarray] = []
    f_aux_at_c, f_aux_lc, f_aux_fc0, f_aux_gam, f_aux_ccg = [], [], [], [], []
    for l_c in range(aux_basis.max_l + 1):
        gc = aux_grps[l_c]
        if gc["num_shells"] == 0:
            continue
        deg_c = ANG_DEG[l_c]
        psh = gc["prim_local_sh"]
        at_c = gc["shell_atom"][psh].astype(np.int32)
        fc0 = gc["shell_func_start"][psh].astype(np.int32)
        gam_np = gc["prim_exp"].astype(np.float64)
        cc_np = gc["prim_coef"].astype(np.float64)
        if use_cuda_ffi:
            f_aux_at_c.append(at_c)
            f_aux_lc.append(np.full(len(psh), l_c, dtype=np.int32))
            f_aux_fc0.append(fc0)
            f_aux_gam.append(gam_np)
            f_aux_ccg.append(cc_np / gam_np)
            continue
        fc_mat = fc0[:, None] + np.arange(deg_c, dtype=np.int32)[None, :]
        fc_all_parts.append(fc_mat.reshape(-1))
        aux_1c_blocks.append(
            _Aux1cBlock(
                l_c=l_c,
                at_c=jnp.asarray(at_c),
                gamma=jnp.asarray(gam_np),
                cc=jnp.asarray(cc_np),
                cc_over_g=jnp.asarray(cc_np / gam_np),
                fc_mat=jnp.asarray(fc_mat),
            )
        )

    cuda_flat: tuple[jax.Array, ...] | None = None
    if use_cuda_ffi:
        def _cat(xs: list[np.ndarray], dt: NpDTypeLike) -> jax.Array:
            return jnp.asarray(np.concatenate(xs) if xs else np.zeros((0,), dtype=dt))

        cuda_flat = (
            _cat(f_ao_at_a, np.int32), _cat(f_ao_at_b, np.int32),
            _cat(f_ao_la, np.int32), _cat(f_ao_lb, np.int32),
            _cat(f_ao_fa0, np.int32), _cat(f_ao_fb0, np.int32),
            _cat(f_ao_same, np.int32),
            _cat(f_ao_al, np.float64), _cat(f_ao_be, np.float64), _cat(f_ao_cacb, np.float64),
            _cat(f_aux_at_c, np.int32), _cat(f_aux_lc, np.int32), _cat(f_aux_fc0, np.int32),
            _cat(f_aux_gam, np.float64), _cat(f_aux_ccg, np.float64),
            _cat(f_g2_at_a, np.int32), _cat(f_g2_at_b, np.int32),
            _cat(f_g2_la, np.int32), _cat(f_g2_lb, np.int32),
            _cat(f_g2_fa0, np.int32), _cat(f_g2_fb0, np.int32),
            _cat(f_g2_same, np.int32),
            _cat(f_g2_al, np.float64), _cat(f_g2_be, np.float64), _cat(f_g2_pref, np.float64),
        )

    fc_all_np = np.concatenate(fc_all_parts, axis=0) if fc_all_parts else np.zeros((0,), dtype=np.int32)
    aux_is_perm = (len(fc_all_np) == md) and (len(np.unique(fc_all_np)) == md)
    aux_inv_perm = jnp.asarray(np.argsort(fc_all_np), dtype=jnp.int32) if aux_is_perm else None

    iu, ju = np.triu_indices(m)
    topo = GPUIntegralTopology(
        m=m,
        mm=mm,
        md=md,
        normalize=bool(normalize),
        ao_blocks=tuple(ao_blocks),
        aux_2c_blocks=tuple(aux_2c_blocks),
        aux_1c_blocks=tuple(aux_1c_blocks),
        fc_all=jnp.asarray(fc_all_np, dtype=jnp.int32),
        aux_is_perm=aux_is_perm,
        aux_inv_perm=aux_inv_perm,
        tril_i=jnp.asarray(ju, dtype=jnp.int32),
        tril_j=jnp.asarray(iu, dtype=jnp.int32),
        kkind_full=jnp.arange(mm, dtype=jnp.int32),
        cuda_flat=cuda_flat,
    )

    _TOPO_CACHE[key] = (ao_basis, aux_basis, topo)
    return topo


def _mm_bucket_blocks(nsol: int, bucket: int) -> int:
    """Round MM count up to coarse bucket blocks to prevent dynamic-qmcut XLA recompiles."""
    n_raw = (nsol + bucket - 1) // bucket
    step = 1 if n_raw <= 4 else (2 if n_raw <= 12 else (4 if n_raw <= 32 else 8))
    return ((n_raw + step - 1) // step) * step


def pack_mm_chunks(
    rmm: np.ndarray | None,
    pc_mm: np.ndarray | None,
    c_blk: int = MM_CHUNK_SIZE,
) -> tuple[bool, jax.Array, jax.Array, int]:
    """Bucket-pad MM coordinates & charges into `(n_c_blk, c_blk, 3)` and `(n_c_blk, c_blk)`."""
    if rmm is None or pc_mm is None or len(pc_mm) == 0:
        return (
            False,
            jnp.zeros((1, c_blk, 3), dtype=jnp.float64),
            jnp.zeros((1, c_blk), dtype=jnp.float64),
            0,
        )
    nsol = len(pc_mm)
    n_blk = _mm_bucket_blocks(nsol, c_blk)
    n_pad = n_blk * c_blk
    r_pad = np.zeros((n_pad, 3), dtype=np.float64)
    q_pad = np.zeros(n_pad, dtype=np.float64)
    r_pad[:nsol] = rmm
    q_pad[:nsol] = pc_mm
    return (
        True,
        jnp.asarray(r_pad.reshape((n_blk, c_blk, 3)), dtype=jnp.float64),
        jnp.asarray(q_pad.reshape((n_blk, c_blk)), dtype=jnp.float64),
        nsol,
    )


def _tuv_list(l_max: int) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (t, u, tot - t - u)
        for tot in range(l_max + 1)
        for t in range(tot + 1)
        for u in range(tot - t + 1)
    )


def _da_1d_jax(
    e_tab: dict[tuple[int, int, int], jax.Array],
    al: jax.Array,
    ip: int,
    jp: int,
    t: int,
    zeros: jax.Array,
) -> jax.Array:
    res = 2.0 * al * e_tab.get((ip + 1, jp, t), zeros)
    if ip >= 1:
        res = res - float(ip) * e_tab.get((ip - 1, jp, t), zeros)
    return res


def _hermite_r_3d_scaled(
    l_max: int,
    p: jax.Array,
    rx: jax.Array,
    ry: jax.Array,
    rz: jax.Array,
    scale: jax.Array,
) -> dict[tuple[int, int, int], jax.Array]:
    """Exact McMurchie-Davidson `R_{t,u,v}` with Boys `F_n` pre-scaled by `scale`."""
    t_arg = p * (rx * rx + ry * ry + rz * rz)
    f_vals = boys_all(t_arg, l_max)
    neg_2p = jnp.asarray(-2.0, dtype=p.dtype) * p
    pow_n = scale
    r_table: dict[tuple[int, int, int, int], jax.Array] = {}
    for n in range(l_max + 1):
        r_table[(n, 0, 0, 0)] = pow_n * f_vals[..., n]
        if n < l_max:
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


def _invert_g_cpu(g_mat_np: np.ndarray) -> np.ndarray:
    """Fast CPU LAPACK Cholesky inverse of symmetric positive-definite 2c metric `G`."""
    cho = scipy.linalg.cho_factor(g_mat_np, lower=True, check_finite=False)
    g_inv_np = scipy.linalg.cho_solve(
        cho, np.eye(g_mat_np.shape[0], dtype=np.float64), check_finite=False
    )
    return 0.5 * (g_inv_np + g_inv_np.T)


def _build_1e_and_coulomb_jit(topo: GPUIntegralTopology):
    """Compile a single fused GPU function for 1e (`S, T, V_nuc, V_mm`), 2c `G`, and 3c `(ab|k)`."""
    m = topo.m
    mm = topo.mm
    md = topo.md
    normalize = topo.normalize
    do_gpu_inv = md > CPU_CHOLESKY_MD_CUTOFF

    @partial(jax.jit, static_argnames=("has_mm",))
    def _eval_fn(
        rqm: jax.Array,         # (natom, 3) float64
        iz_f64: jax.Array,      # (natom,) float64
        rmm_ch: jax.Array,      # (n_c_blk, c_blk, 3) float64
        q_ch: jax.Array,        # (n_c_blk, c_blk) float64
        has_mm: bool,
        rmax: float,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        natom = rqm.shape[0]
        # 0. Nuclear-nuclear and QM-MM nuclear repulsion energies
        if natom > 1:
            diff_nn = rqm[:, None, :] - rqm[None, :, :]
            d2_nn = jnp.sum(diff_nn * diff_nn, axis=-1)
            safe_d = jnp.where(jnp.eye(natom, dtype=bool), 1.0, jnp.sqrt(jnp.maximum(d2_nn, 1.0e-30)))
            enuc = 0.5 * jnp.sum(jnp.where(jnp.eye(natom, dtype=bool), 0.0, (iz_f64[:, None] * iz_f64[None, :]) / safe_d))
        else:
            enuc = jnp.asarray(0.0, dtype=jnp.float64)

        if has_mm:
            def _ens_body(acc, ch):
                rc_c, q_c = ch
                diff_m = rqm[:, None, :] - rc_c[None, :, :]
                dist_m = jnp.sqrt(jnp.maximum(jnp.sum(diff_m * diff_m, axis=-1), 1.0e-30))
                val = jnp.sum(jnp.where(q_c[None, :] != 0.0, (iz_f64[:, None] * q_c[None, :]) / dist_m, 0.0))
                return acc + val, None
            ens, _ = jax.lax.scan(_ens_body, jnp.asarray(0.0, dtype=jnp.float64), (rmm_ch, q_ch))
        else:
            ens = jnp.asarray(0.0, dtype=jnp.float64)

        # 1. Precompute aux 1-center Hermite coefficients (exact FP64)
        aux_rc_list = [rqm[ac.at_c] for ac in topo.aux_1c_blocks]
        aux_ec_list = [hermite_e_single_center_1d(ac.l_c, 0.5 / ac.gamma) for ac in topo.aux_1c_blocks]

        s_packed = jnp.zeros((mm + 1,), dtype=jnp.float64)
        h_gas_packed = jnp.zeros((mm + 1,), dtype=jnp.float64)
        v_mm_packed = jnp.zeros((mm + 1,), dtype=jnp.float64)
        cool_full = jnp.zeros((mm + 1, md), dtype=jnp.float64)

        # 2. Loop over AO (l_a, l_b) pair blocks
        for blk in topo.ao_blocks:
            l_a, l_b = blk.l_a, blk.l_b
            l_ab = l_a + l_b
            scales_a = comp_axial_scales(l_a, normalize)
            scales_b = comp_axial_scales(l_b, normalize)
            tuv_ab = _tuv_list(l_ab)
            tuv_idx = {k: i for i, k in enumerate(tuv_ab)}
            n_tuv = len(tuv_ab)

            def _chunk_fn(
                carry,
                ch_data,
                *,
                l_a=l_a,
                l_b=l_b,
                l_ab=l_ab,
                scales_a=scales_a,
                scales_b=scales_b,
                tuv_ab=tuv_ab,
                tuv_idx=tuv_idx,
                n_tuv=n_tuv,
            ):
                s_buf, h_buf, vmm_buf, c_buf = carry
                at_a, at_b, al, be, p, inv_p, inv_2p, mu, ca_cb, kk_mat = ch_data
                b_len = p.shape[0]

                ra = rqm[at_a]
                rb = rqm[at_b]
                rab = ra - rb
                mu_d2 = mu * jnp.sum(rab * rab, axis=-1)
                mask_45 = (ca_cb != 0.0) & (mu_d2 < 45.0)
                mask_rmax = (ca_cb != 0.0) & (mu_d2 < rmax)
                kab = jnp.where(mask_45, jnp.exp(-jnp.minimum(mu_d2, 50.0)), 0.0)
                p_pos = (al[:, None] * ra + be[:, None] * rb) * inv_p[:, None]

                ex = hermite_e_1d(l_a, l_b + 2, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
                ey = hermite_e_1d(l_a, l_b + 2, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
                ez = hermite_e_1d(l_a, l_b + 2, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)

                zeros = jnp.zeros_like(p)
                pref_st = ca_cb * kab * (PI32 / (p * jnp.sqrt(p)))
                pref_v = ca_cb * kab * (2.0 * PI * inv_p)
                pref_3c_b = jnp.where(mask_rmax, ca_cb * kab * (PI5 * inv_p), 0.0)

                # QM Nuclear Attraction R_{t,u,v} (exact FP64, single batched matmul)
                r_nuc_tab = hermite_r_3d(
                    l_ab, p[:, None],
                    p_pos[:, None, 0] - rqm[None, :, 0],
                    p_pos[:, None, 1] - rqm[None, :, 1],
                    p_pos[:, None, 2] - rqm[None, :, 2],
                )
                r_nuc_arr = jnp.stack([r_nuc_tab[tuv] for tuv in tuv_ab], axis=0)
                rn_vec = (-jnp.matmul(r_nuc_arr, iz_f64, precision=jax.lax.Precision.HIGHEST)).T

                # MM Point-Charge Attraction R_{t,u,v} (FP32 Hermite + FP64 acc, single batched matmul)
                if has_mm:
                    p_pos_f32 = p_pos.astype(jnp.float32)
                    p_f32 = p.astype(jnp.float32)[:, None]

                    def _mm_scan_body(r_acc, ch_m):
                        rc_m, q_m = ch_m
                        rc_f32 = rc_m.astype(jnp.float32)
                        q_f32 = q_m.astype(jnp.float32)
                        r_m_tab = hermite_r_3d(
                            l_ab, p_f32,
                            p_pos_f32[:, None, 0] - rc_f32[None, :, 0],
                            p_pos_f32[:, None, 1] - rc_f32[None, :, 1],
                            p_pos_f32[:, None, 2] - rc_f32[None, :, 2],
                        )
                        r_m_arr = jnp.stack([r_m_tab[tuv] for tuv in tuv_ab], axis=0)
                        rm_step = (-jnp.matmul(r_m_arr, q_f32, precision=jax.lax.Precision.HIGHEST)).T.astype(jnp.float64)
                        return r_acc + rm_step, None

                    rmm_vec, _ = jax.lax.scan(
                        _mm_scan_body,
                        jnp.zeros((b_len, n_tuv), dtype=jnp.float64),
                        (rmm_ch, q_ch),
                    )
                else:
                    rmm_vec = None

                # Build S, T, V_nuc, V_mm, and shared E_ab (B, Q, n_tuv) for 3c
                s_cols = []
                h_cols = []
                vmm_cols = []
                e_ab_q = []
                for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                    sa = scales_a[idx_a]
                    for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                        sab = sa * scales_b[idx_b]
                        w_st = pref_st * sab
                        sx = ex.get((ix, jx, 0), zeros)
                        sy = ey.get((iy, jy, 0), zeros)
                        sz = ez.get((iz_p, jz, 0), zeros)
                        s_cols.append(w_st * sx * sy * sz)

                        sx_p2 = ex.get((ix, jx + 2, 0), zeros)
                        sy_p2 = ey.get((iy, jy + 2, 0), zeros)
                        sz_p2 = ez.get((iz_p, jz + 2, 0), zeros)
                        sx_m2 = ex.get((ix, jx - 2, 0), zeros) if jx >= 2 else zeros
                        sy_m2 = ey.get((iy, jy - 2, 0), zeros) if jy >= 2 else zeros
                        sz_m2 = ez.get((iz_p, jz - 2, 0), zeros) if jz >= 2 else zeros
                        tx = be * float(2 * jx + 1) * sx - 2.0 * (be * be) * sx_p2 - 0.5 * float(jx * (jx - 1)) * sx_m2
                        ty = be * float(2 * jy + 1) * sy - 2.0 * (be * be) * sy_p2 - 0.5 * float(jy * (jy - 1)) * sy_m2
                        tz = be * float(2 * jz + 1) * sz - 2.0 * (be * be) * sz_p2 - 0.5 * float(jz * (jz - 1)) * sz_m2
                        t_val = w_st * (tx * sy * sz + sx * ty * sz + sx * sy * tz)

                        e_tuv_list = [zeros] * n_tuv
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
                                    e_tuv_list[tuv_idx[(t, u, v)]] = sab * (exy * ezv)
                        e_q = jnp.stack(e_tuv_list, axis=-1)
                        e_ab_q.append(e_q)

                        h_cols.append(t_val + pref_v * jnp.sum(e_q * rn_vec, axis=-1))
                        if has_mm:
                            assert rmm_vec is not None
                            vmm_cols.append(pref_v * jnp.sum(e_q * rmm_vec, axis=-1))

                s_buf = s_buf.at[kk_mat].add(jnp.stack(s_cols, axis=-1))
                h_buf = h_buf.at[kk_mat].add(jnp.stack(h_cols, axis=-1))
                if has_mm:
                    vmm_buf = vmm_buf.at[kk_mat].add(jnp.stack(vmm_cols, axis=-1))

                # 3-center RI-J (ab|k) in exact FP64 — batched across all aux l_c -> ONE contraction + ONE scatter!
                e_ab_arr = jnp.stack(e_ab_q, axis=1) * pref_3c_b[:, None, None]  # (B, Q, n_tuv)
                d_all_list = []
                for ac_i, ac in enumerate(topo.aux_1c_blocks):
                    l_c = ac.l_c
                    rc_c = aux_rc_list[ac_i]
                    ec = aux_ec_list[ac_i]
                    scales_c = comp_axial_scales(l_c, normalize)

                    p_plus_g = p[:, None] + ac.gamma[None, :]
                    eta = (p[:, None] * ac.gamma[None, :]) / p_plus_g
                    scale_3c = ac.cc_over_g[None, :] * jax.lax.rsqrt(p_plus_g)
                    r_3c = _hermite_r_3d_scaled(
                        l_ab + l_c, eta,
                        p_pos[:, None, 0] - rc_c[None, :, 0],
                        p_pos[:, None, 1] - rc_c[None, :, 1],
                        p_pos[:, None, 2] - rc_c[None, :, 2],
                        scale_3c,
                    )

                    dc_deg_list = []
                    for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[l_c]):
                        sc = scales_c[idx_c]
                        terms = []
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
                                    terms.append((tp, up, vp, ((sign * sc) * ectp * ecup * ecvp)[None, :]))
                        cols_m = []
                        for t, u, v in tuv_ab:
                            tp0, up0, vp0, cf0 = terms[0]
                            acc_c = cf0 * r_3c[(t + tp0, u + up0, v + vp0)]
                            for tp, up, vp, cf in terms[1:]:
                                acc_c = acc_c + cf * r_3c[(t + tp, u + up, v + vp)]
                            cols_m.append(acc_c)
                        dc_deg_list.append(jnp.stack(cols_m, axis=-1))  # (B, K_c, n_tuv)
                    d_all_list.append(jnp.stack(dc_deg_list, axis=2).reshape(b_len, -1, n_tuv))

                d_all = jnp.concatenate(d_all_list, axis=1)  # (B, F_tot, n_tuv)
                if topo.aux_is_perm and topo.aux_inv_perm is not None:
                    d_all = d_all[:, topo.aux_inv_perm, :]
                    if n_tuv == 1 and e_ab_arr.shape[1] == 1:
                        val_flat = e_ab_arr[:, 0, 0:1] * d_all[:, :, 0]
                    else:
                        val_flat = jnp.einsum(
                            "bqm,bfm->bqf", e_ab_arr, d_all, precision=jax.lax.Precision.HIGHEST
                        ).reshape(-1, md)
                    c_buf = c_buf.at[kk_mat.reshape(-1)].add(val_flat)
                else:
                    val_bqf = jnp.einsum("bqm,bfm->bqf", e_ab_arr, d_all, precision=jax.lax.Precision.HIGHEST)
                    c_buf = c_buf.at[kk_mat[:, :, None], topo.fc_all[None, None, :]].add(val_bqf)

                return (s_buf, h_buf, vmm_buf, c_buf), None

            ch_inputs = (
                blk.at_a, blk.at_b, blk.al, blk.be, blk.p, blk.inv_p,
                blk.inv_2p, blk.mu, blk.ca_cb, blk.kk_mat,
            )
            if blk.n_chunks == 1:
                (s_packed, h_gas_packed, v_mm_packed, cool_full), _ = _chunk_fn(
                    (s_packed, h_gas_packed, v_mm_packed, cool_full),
                    tuple(x[0] for x in ch_inputs),
                )
            else:
                (s_packed, h_gas_packed, v_mm_packed, cool_full), _ = jax.lax.scan(
                    _chunk_fn,
                    (s_packed, h_gas_packed, v_mm_packed, cool_full),
                    ch_inputs,
                )

        # Unpack symmetric S (M, M) from lower-tri s_packed[:mm]
        s_vec = s_packed[:mm]
        s_mat = jnp.zeros((m, m), dtype=jnp.float64)
        s_mat = s_mat.at[topo.tril_i, topo.tril_j].set(s_vec)
        s_mat = s_mat.at[topo.tril_j, topo.tril_i].set(s_vec)

        h_gas = h_gas_packed[:mm]
        h_tot = h_gas + v_mm_packed[:mm] if has_mm else h_gas
        cool_d = cool_full[:mm, :].T  # (Md, MM)

        # 3. 2-Center Auxiliary Metric G (Md, Md) in exact FP64
        g_mat = jnp.zeros((md, md), dtype=jnp.float64)
        for ab in topo.aux_2c_blocks:
            l_a, l_b = ab.l_a, ab.l_b
            rab = rqm[ab.at_a] - rqm[ab.at_b]
            ea = hermite_e_single_center_1d(l_a, 0.5 / ab.al)
            eb = hermite_e_single_center_1d(l_b, 0.5 / ab.be)
            r_tab = _hermite_r_3d_scaled(l_a + l_b, ab.eta, rab[:, 0], rab[:, 1], rab[:, 2], ab.pref)
            scales_a = comp_axial_scales(l_a, normalize)
            scales_b = comp_axial_scales(l_b, normalize)

            cols = []
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                terms_a = [
                    (t, u, v, ea[(ix, t)] * ea[(iy, u)] * ea[(iz_p, v)])
                    for t in range(ix + 1) if (ix, t) in ea
                    for u in range(iy + 1) if (iy, u) in ea
                    for v in range(iz_p + 1) if (iz_p, v) in ea
                ]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    terms_b = [
                        (tp, up, vp, (-1.0 if ((tp + up + vp) & 1) else 1.0) * eb[(jx, tp)] * eb[(jy, up)] * eb[(jz, vp)])
                        for tp in range(jx + 1) if (jx, tp) in eb
                        for up in range(jy + 1) if (jy, up) in eb
                        for vp in range(jz + 1) if (jz, vp) in eb
                    ]
                    acc = jnp.zeros_like(ab.al)
                    for t, u, v, ca in terms_a:
                        for tp, up, vp, cb in terms_b:
                            acc = acc + (ca * cb) * r_tab[(t + tp, u + up, v + vp)]
                    cols.append((sa * scales_b[idx_b]) * acc)
            g_vals = jnp.where(ab.mask_scatter, jnp.stack(cols, axis=-1), 0.0)
            g_mat = g_mat.at[ab.fa_mat, ab.fb_mat].add(g_vals)

        g_mat = jnp.tril(g_mat) + jnp.tril(g_mat, -1).T
        if do_gpu_inv:
            g_cho = jax.scipy.linalg.cho_factor(g_mat, lower=True)
            g_inv = jax.scipy.linalg.cho_solve(g_cho, jnp.eye(md, dtype=jnp.float64))
            g_inv = 0.5 * (g_inv + g_inv.T)
        else:
            g_inv = jnp.zeros((0, 0), dtype=jnp.float64)

        return enuc, ens, s_mat, h_gas, h_tot, g_mat, g_inv, cool_d

    return _eval_fn


def _build_nonxc_forces_jit(topo: GPUIntegralTopology):
    """Compile a single fused GPU function for ALL non-XC analytical QM & MM forces."""
    normalize = topo.normalize

    @partial(jax.jit, static_argnames=("has_mm",))
    def _forces_fn(
        rqm: jax.Array,         # (natom, 3) float64
        iz_f64: jax.Array,      # (natom,) float64
        rmm_ch: jax.Array,      # (n_c_blk, c_blk, 3) float64
        q_ch: jax.Array,        # (n_c_blk, c_blk) float64
        has_mm: bool,
        rho_tot: jax.Array,     # (M, M) float64
        neg_w: jax.Array,       # (M, M) float64
        af: jax.Array,          # (Md,) float64
        rmax: float,
    ) -> tuple[jax.Array, jax.Array]:
        natom = rqm.shape[0]
        dxyzqm = jnp.zeros((natom, 3), dtype=jnp.float64)
        dxyzcl_ch = jnp.zeros_like(rmm_ch)

        # 1. Nuclear-nuclear and QM-MM nuclear repulsion gradients
        if natom > 1:
            diff_nn = rqm[:, None, :] - rqm[None, :, :]
            d2_nn = jnp.sum(diff_nn * diff_nn, axis=-1)
            safe_d2 = jnp.where(jnp.eye(natom, dtype=bool), 1.0, d2_nn)
            inv_r3 = jnp.where(jnp.eye(natom, dtype=bool), 0.0, 1.0 / (safe_d2 * jnp.sqrt(safe_d2)))
            zz = iz_f64[:, None] * iz_f64[None, :]
            dxyzqm = dxyzqm - jnp.sum((zz * inv_r3)[:, :, None] * diff_nn, axis=1)

        if has_mm:
            def _nuc_mm_body(dqm_acc, ch):
                rc_c, q_c = ch
                diff_m = rqm[:, None, :] - rc_c[None, :, :]
                d2_m = jnp.maximum(jnp.sum(diff_m * diff_m, axis=-1), 1.0e-30)
                inv_r3_m = jnp.where(q_c[None, :] != 0.0, 1.0 / (d2_m * jnp.sqrt(d2_m)), 0.0)
                f_pair = (iz_f64[:, None] * q_c[None, :] * inv_r3_m)[:, :, None] * diff_m
                return dqm_acc - jnp.sum(f_pair, axis=1), jnp.sum(f_pair, axis=0)
            dxyzqm, dxyzcl_ch = jax.lax.scan(_nuc_mm_body, dxyzqm, (rmm_ch, q_ch))

        # 2. Precompute aux 1-center contracted `W_mat (K_c, M_c)` float32 (with cc/gamma absorbed!)
        aux_info = []
        for ac in topo.aux_1c_blocks:
            l_c = ac.l_c
            rc_c_f32 = rqm[ac.at_c].astype(jnp.float32)
            ec = hermite_e_single_center_1d(l_c, 0.5 / ac.gamma)
            scales_c = comp_axial_scales(l_c, normalize)
            af_c = af[ac.fc_mat]  # (K_c, deg_c)
            q_ec: dict[tuple[int, int, int], jax.Array] = {}
            for idx_c, (kx, ky, kz) in enumerate(CARTESIAN_POWERS[l_c]):
                w_c = af_c[:, idx_c] * scales_c[idx_c] * ac.cc_over_g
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
                            term = sign * w_c * ectp * ecup * ecvp
                            key_c = (tp, up, vp)
                            q_ec[key_c] = term if key_c not in q_ec else (q_ec[key_c] + term)
            c_keys = tuple(q_ec.keys())
            w_mat = jnp.stack([q_ec[k] for k in c_keys], axis=-1).astype(jnp.float32)  # (K_c, M_c)
            aux_info.append((ac, rc_c_f32, c_keys, w_mat))

        # 3. Fused S + T + V_nuc + V_mm + 3c RI-J gradients per (l_a, l_b) block!
        for blk in topo.ao_blocks:
            l_a, l_b = blk.l_a, blk.l_b
            l_ab = l_a + l_b
            scales_a = comp_axial_scales(l_a, normalize)
            scales_b = comp_axial_scales(l_b, normalize)
            tuv_lo = _tuv_list(l_ab)
            tuv_hi = _tuv_list(l_ab + 1)
            idx_lo = {k: i for i, k in enumerate(tuv_lo)}
            idx_hi = {k: i for i, k in enumerate(tuv_hi)}
            n_lo = len(tuv_lo)
            n_hi = len(tuv_hi)
            shift_x = tuple(idx_hi[(t + 1, u, v)] for (t, u, v) in tuv_lo)
            shift_y = tuple(idx_hi[(t, u + 1, v)] for (t, u, v) in tuv_lo)
            shift_z = tuple(idx_hi[(t, u, v + 1)] for (t, u, v) in tuv_lo)

            # Static gather index `(3, n_hi)` into `[0..n_lo]` (`n_lo` is padded zero column)
            l_for_hi = np.full((3, n_hi), n_lo, dtype=np.int32)
            for m_i, (t, u, v) in enumerate(tuv_lo):
                l_for_hi[0, idx_hi[(t + 1, u, v)]] = m_i
                l_for_hi[1, idx_hi[(t, u + 1, v)]] = m_i
                l_for_hi[2, idx_hi[(t, u, v + 1)]] = m_i
            l_for_hi_j = jnp.asarray(l_for_hi, dtype=jnp.int32)

            # Static index maps for each aux l_c block (zero inner Python loops inside chunk!)
            aux_maps = []
            for (ac, _, c_keys, _) in aux_info:
                tuv_r = _tuv_list(l_ab + ac.l_c + 1)
                idx_r = {k: i for i, k in enumerate(tuv_r)}
                n_r = len(tuv_r)
                m_c = len(c_keys)
                hi_map = np.empty((n_hi, m_c), dtype=np.int32)
                for h_i, (t, u, v) in enumerate(tuv_hi):
                    for mc_i, (tp, up, vp) in enumerate(c_keys):
                        hi_map[h_i, mc_i] = idx_r[(t + tp, u + up, v + vp)]
                l_map = np.full((3, m_c, n_r), n_lo, dtype=np.int32)
                for m_i, (t, u, v) in enumerate(tuv_lo):
                    for mc_i, (tp, up, vp) in enumerate(c_keys):
                        l_map[0, mc_i, idx_r[(t + tp + 1, u + up, v + vp)]] = m_i
                        l_map[1, mc_i, idx_r[(t + tp, u + up + 1, v + vp)]] = m_i
                        l_map[2, mc_i, idx_r[(t + tp, u + up, v + vp + 1)]] = m_i
                aux_maps.append((tuv_r, n_r, m_c, jnp.asarray(hi_map, dtype=jnp.int32), jnp.asarray(l_map, dtype=jnp.int32)))
            aux_maps_t = tuple(aux_maps)

            def _frc_chunk(
                carry,
                ch_data,
                *,
                l_a=l_a,
                l_b=l_b,
                l_ab=l_ab,
                scales_a=scales_a,
                scales_b=scales_b,
                tuv_hi=tuv_hi,
                idx_lo=idx_lo,
                idx_hi=idx_hi,
                n_lo=n_lo,
                n_hi=n_hi,
                shift_x=shift_x,
                shift_y=shift_y,
                shift_z=shift_z,
                l_for_hi_j=l_for_hi_j,
                aux_maps=aux_maps_t,
            ):
                dqm_buf, dcl_buf = carry
                at_a, at_b, al, be, p, inv_p, inv_2p, mu, ca_cb, fa_mat, fb_mat, sym_fac = ch_data
                b_len = p.shape[0]

                ra = rqm[at_a]
                rb = rqm[at_b]
                rab = ra - rb
                mu_d2 = mu * jnp.sum(rab * rab, axis=-1)
                mask_45 = (ca_cb != 0.0) & (mu_d2 < 45.0)
                mask_rmax = (ca_cb != 0.0) & (mu_d2 < rmax)
                kab = jnp.where(mask_45, jnp.exp(-jnp.minimum(mu_d2, 50.0)), 0.0)
                p_pos = (al[:, None] * ra + be[:, None] * rb) * inv_p[:, None]

                ex = hermite_e_1d(l_a + 1, l_b + 2, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
                ey = hermite_e_1d(l_a + 1, l_b + 2, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
                ez = hermite_e_1d(l_a + 1, l_b + 2, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)

                zeros = jnp.zeros_like(p)
                pref_st = ca_cb * kab * (PI32 / (p * jnp.sqrt(p)))
                pref_v = ca_cb * kab * (2.0 * PI * inv_p)
                p_w = rho_tot[fa_mat, fb_mat] * sym_fac[:, None]
                w_w = neg_w[fa_mat, fb_mat] * sym_fac[:, None]

                gx_st = zeros
                gy_st = zeros
                gz_st = zeros
                q_e0_l = [zeros] * n_lo
                q_dx_l = [zeros] * n_hi
                q_dy_l = [zeros] * n_hi
                q_dz_l = [zeros] * n_hi

                q_i = 0
                for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                    sa = scales_a[idx_a]
                    for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                        sab = sa * scales_b[idx_b]
                        ws = w_w[:, q_i] * pref_st * sab
                        wt = p_w[:, q_i] * pref_st * sab
                        wp = p_w[:, q_i] * sab
                        q_i += 1

                        sx = ex.get((ix, jx, 0), zeros)
                        sy = ey.get((iy, jy, 0), zeros)
                        sz = ez.get((iz_p, jz, 0), zeros)
                        dsx = _da_1d_jax(ex, al, ix, jx, 0, zeros)
                        dsy = _da_1d_jax(ey, al, iy, jy, 0, zeros)
                        dsz = _da_1d_jax(ez, al, iz_p, jz, 0, zeros)

                        sx_p2 = ex.get((ix, jx + 2, 0), zeros)
                        sy_p2 = ey.get((iy, jy + 2, 0), zeros)
                        sz_p2 = ez.get((iz_p, jz + 2, 0), zeros)
                        sx_m2 = ex.get((ix, jx - 2, 0), zeros) if jx >= 2 else zeros
                        sy_m2 = ey.get((iy, jy - 2, 0), zeros) if jy >= 2 else zeros
                        sz_m2 = ez.get((iz_p, jz - 2, 0), zeros) if jz >= 2 else zeros

                        dsx_p2 = _da_1d_jax(ex, al, ix, jx + 2, 0, zeros)
                        dsy_p2 = _da_1d_jax(ey, al, iy, jy + 2, 0, zeros)
                        dsz_p2 = _da_1d_jax(ez, al, iz_p, jz + 2, 0, zeros)
                        dsx_m2 = _da_1d_jax(ex, al, ix, jx - 2, 0, zeros) if jx >= 2 else zeros
                        dsy_m2 = _da_1d_jax(ey, al, iy, jy - 2, 0, zeros) if jy >= 2 else zeros
                        dsz_m2 = _da_1d_jax(ez, al, iz_p, jz - 2, 0, zeros) if jz >= 2 else zeros

                        tx = be * float(2 * jx + 1) * sx - 2.0 * (be * be) * sx_p2 - 0.5 * float(jx * (jx - 1)) * sx_m2
                        ty = be * float(2 * jy + 1) * sy - 2.0 * (be * be) * sy_p2 - 0.5 * float(jy * (jy - 1)) * sy_m2
                        tz = be * float(2 * jz + 1) * sz - 2.0 * (be * be) * sz_p2 - 0.5 * float(jz * (jz - 1)) * sz_m2

                        dtx = be * float(2 * jx + 1) * dsx - 2.0 * (be * be) * dsx_p2 - 0.5 * float(jx * (jx - 1)) * dsx_m2
                        dty = be * float(2 * jy + 1) * dsy - 2.0 * (be * be) * dsy_p2 - 0.5 * float(jy * (jy - 1)) * dsy_m2
                        dtz = be * float(2 * jz + 1) * dsz - 2.0 * (be * be) * dsz_p2 - 0.5 * float(jz * (jz - 1)) * dsz_m2

                        gx_st = gx_st + ws * (dsx * sy * sz) + wt * (dtx * sy * sz + dsx * ty * sz + dsx * sy * tz)
                        gy_st = gy_st + ws * (sx * dsy * sz) + wt * (tx * dsy * sz + sx * dty * sz + sx * dsy * tz)
                        gz_st = gz_st + ws * (sx * sy * dsz) + wt * (tx * sy * dsz + sx * ty * dsz + sx * sy * dtz)

                        for t in range(ix + jx + 2):
                            ex0 = ex.get((ix, jx, t), zeros)
                            dax = _da_1d_jax(ex, al, ix, jx, t, zeros)
                            for u in range(iy + jy + 2):
                                if t + u > l_ab + 1:
                                    break
                                ey0 = ey.get((iy, jy, u), zeros)
                                day = _da_1d_jax(ey, al, iy, jy, u, zeros)
                                for v in range(iz_p + jz + 2):
                                    if t + u + v > l_ab + 1:
                                        break
                                    ez0 = ez.get((iz_p, jz, v), zeros)
                                    daz = _da_1d_jax(ez, al, iz_p, jz, v, zeros)
                                    h_i = idx_hi[(t, u, v)]
                                    if t <= ix + jx and u <= iy + jy and v <= iz_p + jz:
                                        l_i = idx_lo[(t, u, v)]
                                        q_e0_l[l_i] = q_e0_l[l_i] + wp * (ex0 * ey0 * ez0)
                                    if u <= iy + jy and v <= iz_p + jz:
                                        q_dx_l[h_i] = q_dx_l[h_i] + wp * (dax * ey0 * ez0)
                                    if t <= ix + jx and v <= iz_p + jz:
                                        q_dy_l[h_i] = q_dy_l[h_i] + wp * (ex0 * day * ez0)
                                    if t <= ix + jx and u <= iy + jy:
                                        q_dz_l[h_i] = q_dz_l[h_i] + wp * (ex0 * ey0 * daz)

                gra_st = jnp.stack([gx_st, gy_st, gz_st], axis=-1)
                dqm_buf = dqm_buf.at[at_a].add(gra_st)
                dqm_buf = dqm_buf.at[at_b].add(-gra_st)

                q0_raw = jnp.stack(q_e0_l, axis=-1)   # (B, n_lo)
                qx_raw = jnp.stack(q_dx_l, axis=-1)   # (B, n_hi)
                qy_raw = jnp.stack(q_dy_l, axis=-1)   # (B, n_hi)
                qz_raw = jnp.stack(q_dz_l, axis=-1)   # (B, n_hi)

                q0_v = q0_raw * pref_v[:, None]
                qx_v = qx_raw * pref_v[:, None]
                qy_v = qy_raw * pref_v[:, None]
                qz_v = qz_raw * pref_v[:, None]

                # 3a. QM Nuclear Attraction Gradients (exact FP64, batched cuBLAS GEMMs)
                r_nuc = hermite_r_3d(
                    l_ab + 1, p[:, None],
                    p_pos[:, None, 0] - rqm[None, :, 0],
                    p_pos[:, None, 1] - rqm[None, :, 1],
                    p_pos[:, None, 2] - rqm[None, :, 2],
                )
                r_nuc_arr = jnp.stack([r_nuc[tuv] for tuv in tuv_hi], axis=0)  # (n_hi, B, natom)
                rn_sum = (-jnp.matmul(r_nuc_arr, iz_f64, precision=jax.lax.Precision.HIGHEST)).T  # (B, n_hi)
                gra_n = jnp.stack([
                    jnp.sum(qx_v * rn_sum, axis=-1),
                    jnp.sum(qy_v * rn_sum, axis=-1),
                    jnp.sum(qz_v * rn_sum, axis=-1),
                ], axis=-1)
                neg_grc_n_b = jnp.stack([
                    jnp.sum(q0_v * rn_sum[:, shift_x], axis=-1),
                    jnp.sum(q0_v * rn_sum[:, shift_y], axis=-1),
                    jnp.sum(q0_v * rn_sum[:, shift_z], axis=-1),
                ], axis=-1)
                q0_v_pad = jnp.pad(q0_v, ((0, 0), (0, 1)))
                q_sh_n = jnp.transpose(q0_v_pad[:, l_for_hi_j], (1, 2, 0)).reshape(3, n_hi * b_len)
                g_nc = jnp.matmul(
                    q_sh_n, r_nuc_arr.reshape(n_hi * b_len, natom), precision=jax.lax.Precision.HIGHEST
                ).T
                dqm_buf = dqm_buf.at[at_a].add(gra_n)
                dqm_buf = dqm_buf.at[at_b].add(-gra_n + neg_grc_n_b)
                dqm_buf = dqm_buf + iz_f64[:, None] * g_nc

                # 3b. MM Point-Charge Attraction Gradients (FP32 Hermite + FP64 acc, batched cuBLAS GEMMs)
                p_pos_f32 = p_pos.astype(jnp.float32)
                p_f32_col = p.astype(jnp.float32)[:, None]
                if has_mm:
                    q_sh_mm = q_sh_n.astype(jnp.float32)

                    def _mm_frc_body(rsum_acc, ch_m):
                        rc_m, q_m, dcl_cur = ch_m
                        rc_f32 = rc_m.astype(jnp.float32)
                        q_f32 = q_m.astype(jnp.float32)
                        c_sz = q_f32.shape[0]
                        r_m = hermite_r_3d(
                            l_ab + 1, p_f32_col,
                            p_pos_f32[:, None, 0] - rc_f32[None, :, 0],
                            p_pos_f32[:, None, 1] - rc_f32[None, :, 1],
                            p_pos_f32[:, None, 2] - rc_f32[None, :, 2],
                        )
                        r_m_arr = jnp.stack([r_m[tuv] for tuv in tuv_hi], axis=0)  # (n_hi, B, C)
                        rm_s = (-jnp.matmul(r_m_arr, q_f32, precision=jax.lax.Precision.HIGHEST)).T.astype(jnp.float64)
                        g_c = jnp.matmul(
                            q_sh_mm, r_m_arr.reshape(n_hi * b_len, c_sz), precision=jax.lax.Precision.HIGHEST
                        ).T
                        dcl_new = dcl_cur + (q_f32[:, None] * g_c).astype(jnp.float64)
                        return rsum_acc + rm_s, dcl_new

                    rmm_sum, dcl_buf = jax.lax.scan(
                        _mm_frc_body,
                        jnp.zeros((b_len, n_hi), dtype=jnp.float64),
                        (rmm_ch, q_ch, dcl_buf),
                    )
                    gra_mm = jnp.stack([
                        jnp.sum(qx_v * rmm_sum, axis=-1),
                        jnp.sum(qy_v * rmm_sum, axis=-1),
                        jnp.sum(qz_v * rmm_sum, axis=-1),
                    ], axis=-1)
                    neg_grc_mm_b = jnp.stack([
                        jnp.sum(q0_v * rmm_sum[:, shift_x], axis=-1),
                        jnp.sum(q0_v * rmm_sum[:, shift_y], axis=-1),
                        jnp.sum(q0_v * rmm_sum[:, shift_z], axis=-1),
                    ], axis=-1)
                    dqm_buf = dqm_buf.at[at_a].add(gra_mm)
                    dqm_buf = dqm_buf.at[at_b].add(-gra_mm + neg_grc_mm_b)

                # 3c. 3-Center RI-J Gradients (TWO cuBLAS GEMMs per aux l_c, ZERO inner Python loops!)
                pref_3c_b = jnp.where(mask_rmax, ca_cb * kab * (PI5 * inv_p), 0.0)
                q0_3c_f32 = (q0_raw * pref_3c_b[:, None]).astype(jnp.float32)
                qx_3c_f32 = (qx_raw * pref_3c_b[:, None]).astype(jnp.float32)
                qy_3c_f32 = (qy_raw * pref_3c_b[:, None]).astype(jnp.float32)
                qz_3c_f32 = (qz_raw * pref_3c_b[:, None]).astype(jnp.float32)
                q0_3c_pad = jnp.pad(q0_3c_f32, ((0, 0), (0, 1)))

                gra_3c = jnp.zeros((b_len, 3), dtype=jnp.float64)
                grc_b_3c = jnp.zeros((b_len, 3), dtype=jnp.float64)
                for (ac, rc_c_f32, _, w_mat), (tuv_r, n_r, m_c, hi_map_j, l_map_j) in zip(aux_info, aux_maps):
                    l_c = ac.l_c
                    k_c = ac.gamma.shape[0]
                    gam_f32 = ac.gamma.astype(jnp.float32)[None, :]
                    p_plus_g = p_f32_col + gam_f32
                    eta = (p_f32_col * gam_f32) / p_plus_g
                    r_3c = _hermite_r_3d_scaled(
                        l_ab + l_c + 1, eta,
                        p_pos_f32[:, None, 0] - rc_c_f32[None, :, 0],
                        p_pos_f32[:, None, 1] - rc_c_f32[None, :, 1],
                        p_pos_f32[:, None, 2] - rc_c_f32[None, :, 2],
                        jax.lax.rsqrt(p_plus_g),
                    )
                    r_flat = jnp.stack([r_3c[k] for k in tuv_r], axis=0).reshape(n_r * b_len, k_c)

                    # GEMM 1: (N_r*B, K_c) @ (K_c, M_c) -> (N_r, B, M_c)
                    rw = jnp.matmul(r_flat, w_mat, precision=jax.lax.Precision.HIGHEST).reshape(n_r, b_len, m_c)
                    rw_hi = rw[hi_map_j, :, jnp.arange(m_c, dtype=jnp.int32)[None, :]]  # (n_hi, M_c, B)
                    r_hi_sum = jnp.sum(rw_hi, axis=1).T  # (B, n_hi)
                    gra_3c = gra_3c + jnp.stack([
                        jnp.sum(qx_3c_f32 * r_hi_sum, axis=-1),
                        jnp.sum(qy_3c_f32 * r_hi_sum, axis=-1),
                        jnp.sum(qz_3c_f32 * r_hi_sum, axis=-1),
                    ], axis=-1).astype(jnp.float64)
                    grc_b_3c = grc_b_3c - jnp.stack([
                        jnp.sum(q0_3c_f32 * r_hi_sum[:, shift_x], axis=-1),
                        jnp.sum(q0_3c_f32 * r_hi_sum[:, shift_y], axis=-1),
                        jnp.sum(q0_3c_f32 * r_hi_sum[:, shift_z], axis=-1),
                    ], axis=-1).astype(jnp.float64)

                    # GEMM 2: (3*M_c, N_r*B) @ (N_r*B, K_c) -> (3, M_c, K_c)
                    q_c_mat = jnp.transpose(q0_3c_pad[:, l_map_j], (1, 2, 3, 0)).reshape(3 * m_c, n_r * b_len)
                    qr = jnp.matmul(q_c_mat, r_flat, precision=jax.lax.Precision.HIGHEST).reshape(3, m_c, k_c)
                    grc_c = (-jnp.einsum("dmk,km->kd", qr, w_mat, precision=jax.lax.Precision.HIGHEST)).astype(jnp.float64)
                    dqm_buf = dqm_buf.at[ac.at_c].add(grc_c)

                grb_3c = -(gra_3c + grc_b_3c)
                dqm_buf = dqm_buf.at[at_a].add(gra_3c)
                dqm_buf = dqm_buf.at[at_b].add(grb_3c)

                return (dqm_buf, dcl_buf), None

            ch_inputs = (
                blk.at_a, blk.at_b, blk.al, blk.be, blk.p, blk.inv_p,
                blk.inv_2p, blk.mu, blk.ca_cb, blk.fa_mat, blk.fb_mat, blk.sym_fac,
            )
            if blk.n_chunks == 1:
                (dxyzqm, dxyzcl_ch), _ = _frc_chunk(
                    (dxyzqm, dxyzcl_ch),
                    tuple(x[0] for x in ch_inputs),
                )
            else:
                (dxyzqm, dxyzcl_ch), _ = jax.lax.scan(
                    _frc_chunk,
                    (dxyzqm, dxyzcl_ch),
                    ch_inputs,
                )

        # 4. 2-Center Auxiliary Metric Gradient (-0.5 * af^T (dG/dR) af)
        m2c_sym = -0.5 * jnp.outer(af, af)
        for ab in topo.aux_2c_blocks:
            l_a, l_b = ab.l_a, ab.l_b
            rab = rqm[ab.at_a] - rqm[ab.at_b]
            ea = hermite_e_single_center_1d(l_a, 0.5 / ab.al)
            eb = hermite_e_single_center_1d(l_b, 0.5 / ab.be)
            r_tab = _hermite_r_3d_scaled(l_a + l_b + 1, ab.eta, rab[:, 0], rab[:, 1], rab[:, 2], ab.pref)
            scales_a = comp_axial_scales(l_a, normalize)
            scales_b = comp_axial_scales(l_b, normalize)
            m2c_w = m2c_sym[ab.fa_mat, ab.fb_mat] * ab.sym_fac[:, None]

            gx2 = jnp.zeros_like(ab.al)
            gy2 = jnp.zeros_like(ab.al)
            gz2 = jnp.zeros_like(ab.al)
            q_i = 0
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                terms_a = [
                    (t, u, v, ea[(ix, t)] * ea[(iy, u)] * ea[(iz_p, v)])
                    for t in range(ix + 1) if (ix, t) in ea
                    for u in range(iy + 1) if (iy, u) in ea
                    for v in range(iz_p + 1) if (iz_p, v) in ea
                ]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    w_ab = m2c_w[:, q_i] * (sa * scales_b[idx_b])
                    q_i += 1
                    terms_b = [
                        (tp, up, vp, (-1.0 if ((tp + up + vp) & 1) else 1.0) * eb[(jx, tp)] * eb[(jy, up)] * eb[(jz, vp)])
                        for tp in range(jx + 1) if (jx, tp) in eb
                        for up in range(jy + 1) if (jy, up) in eb
                        for vp in range(jz + 1) if (jz, vp) in eb
                    ]
                    for t, u, v, ca in terms_a:
                        for tp, up, vp, cb in terms_b:
                            wt = w_ab * (ca * cb)
                            tt, uu, vv = t + tp, u + up, v + vp
                            gx2 = gx2 + wt * r_tab[(tt + 1, uu, vv)]
                            gy2 = gy2 + wt * r_tab[(tt, uu + 1, vv)]
                            gz2 = gz2 + wt * r_tab[(tt, uu, vv + 1)]
            gra_2c = jnp.stack([gx2, gy2, gz2], axis=-1)
            dxyzqm = dxyzqm.at[ab.at_a].add(gra_2c)
            dxyzqm = dxyzqm.at[ab.at_b].add(-gra_2c)

        return dxyzqm, dxyzcl_ch

    return _forces_fn


def pack_mm_flat(
    rmm: np.ndarray | None,
    pc_mm: np.ndarray | None,
    bucket: int = 256,
) -> tuple[bool, jax.Array, jax.Array, int]:
    """Bucket-pad MM coordinates & charges into flat `(n_pad, 3)` / `(n_pad,)` for CUDA FFI."""
    if rmm is None or pc_mm is None or len(pc_mm) == 0:
        return (
            False,
            jnp.zeros((0, 3), dtype=jnp.float64),
            jnp.zeros((0,), dtype=jnp.float64),
            0,
        )
    nsol = len(pc_mm)
    n_pad = _mm_bucket_blocks(nsol, bucket) * bucket
    if n_pad == nsol:
        return (
            True,
            jnp.asarray(rmm, dtype=jnp.float64),
            jnp.asarray(pc_mm, dtype=jnp.float64),
            nsol,
        )
    r_pad = np.zeros((n_pad, 3), dtype=np.float64)
    q_pad = np.zeros(n_pad, dtype=np.float64)
    r_pad[:nsol] = rmm
    q_pad[:nsol] = pc_mm
    return (
        True,
        jnp.asarray(r_pad, dtype=jnp.float64),
        jnp.asarray(q_pad, dtype=jnp.float64),
        nsol,
    )


def _build_1e_and_coulomb_cuda_jit(topo: GPUIntegralTopology):
    """Zero-compile-overhead native CUDA FFI wrapper for 1e + 2c `G` + exact FP64 3c `(ab|k)`."""
    assert topo.cuda_flat is not None
    flat_args = topo.cuda_flat
    m = topo.m
    mm = topo.mm
    md = topo.md
    normalize = topo.normalize
    do_gpu_inv = md > CPU_CHOLESKY_MD_CUTOFF

    @partial(jax.jit, static_argnames=("rmax",))
    def _eval_cuda_fn(
        rqm: jax.Array,
        iz_f64: jax.Array,
        rmm_flat: jax.Array,
        q_flat: jax.Array,
        rmax: float,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        enuc_1, ens_1, s_mat, h_gas, h_tot, g_mat, cool_d = eval_1e_2c_3c_cuda(
            rqm, iz_f64, rmm_flat, q_flat, *flat_args,
            m_funcs=m, mm=mm, md=md, normalize=normalize, rmax=rmax,
        )
        if do_gpu_inv:
            g_cho = jax.scipy.linalg.cho_factor(g_mat, lower=True)
            g_inv = jax.scipy.linalg.cho_solve(g_cho, jnp.eye(md, dtype=jnp.float64))
            g_inv = 0.5 * (g_inv + g_inv.T)
        else:
            g_inv = jnp.zeros((0, 0), dtype=jnp.float64)
        return enuc_1[0], ens_1[0], s_mat, h_gas, h_tot, g_mat, g_inv, cool_d

    return _eval_cuda_fn


def _build_nonxc_forces_cuda_jit(topo: GPUIntegralTopology):
    """Zero-compile-overhead native CUDA FFI wrapper for ALL non-XC analytical QM & MM forces."""
    assert topo.cuda_flat is not None
    flat_args = topo.cuda_flat
    m = topo.m
    normalize = topo.normalize

    @partial(jax.jit, static_argnames=("rmax",))
    def _forces_cuda_fn(
        rqm: jax.Array,
        iz_f64: jax.Array,
        rmm_flat: jax.Array,
        q_flat: jax.Array,
        rho_tot: jax.Array,
        neg_w: jax.Array,
        af: jax.Array,
        rmax: float,
    ) -> tuple[jax.Array, jax.Array]:
        return eval_nonxc_forces_cuda(
            rqm, iz_f64, rmm_flat, q_flat, rho_tot, neg_w, af, *flat_args,
            m_funcs=m, normalize=normalize, rmax=rmax,
        )

    return _forces_cuda_fn


_EVAL_JIT_CACHE: BoundedCache[int, Callable[..., tuple[jax.Array, ...]]] = BoundedCache(maxsize=16)
_FORCES_JIT_CACHE: BoundedCache[int, Callable[..., tuple[jax.Array, jax.Array]]] = BoundedCache(maxsize=16)


def launch_1e_and_coulomb_fused_gpu(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    iz: np.ndarray,
    rqm: np.ndarray,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
    rmax: float = 16.0,
    normalize: bool = True,
) -> tuple[GPUIntegralTopology, tuple[jax.Array, ...]]:
    """Asynchronously enqueue fused GPU 1e + 2c `G` + 3c `(ab|k)` kernel (returns device futures)."""
    topo = get_gpu_integral_topology(ao_basis, aux_basis, normalize=normalize)
    fn = _EVAL_JIT_CACHE.get(id(topo))
    if fn is None:
        fn = _build_1e_and_coulomb_cuda_jit(topo) if topo.cuda_flat is not None else _build_1e_and_coulomb_jit(topo)
        _EVAL_JIT_CACHE[id(topo)] = fn

    if topo.cuda_flat is not None:
        rqm_j = jnp.asarray(rqm, dtype=jnp.float64)
        iz_j = jnp.asarray(iz, dtype=jnp.float64)
        fmm_part = None
        if rmm is not None and pc_mm is not None and len(pc_mm) >= 4096:
            ao_flat = topo.cuda_flat[:10]
            fmm_part = build_mm_fmm_partition(
                rqm, rmm, pc_mm, ao_flat[0], ao_flat[1], ao_flat[7], ao_flat[8],
                atmin=ao_basis.atmin,
            )
        if fmm_part is not None:
            _, rmm_flat, q_flat, _ = pack_mm_flat(fmm_part.rmm_near, fmm_part.qmm_near)
            outputs = fn(rqm_j, iz_j, rmm_flat, q_flat, float(rmax))
            ht_far_j = eval_vmm_fmm_far_cuda(
                rqm_j,
                jnp.asarray(fmm_part.rmm_far, dtype=jnp.float64),
                jnp.asarray(fmm_part.qmm_far, dtype=jnp.float64),
                fmm_part.cell_centers_j,
                fmm_part.grid_to_cell_j,
                *topo.cuda_flat[:10],
                m_funcs=topo.m,
                mm=topo.mm,
                normalize=topo.normalize,
                rmax=float(rmax),
                qmin=fmm_part.qmin,
                inv_h=fmm_part.inv_h,
                grid_shape=fmm_part.grid_shape,
            )
            ens_far = compute_ens_far_np(iz, rqm, fmm_part.rmm_far, fmm_part.qmm_far)
            enuc_j, ens_j, s_j, h_gas_j, h_tot_j, g_mat_j, g_inv_j, cool_d_j = outputs
            return topo, (enuc_j, ens_j + jnp.asarray(ens_far, dtype=jnp.float64), s_j, h_gas_j, h_tot_j + ht_far_j, g_mat_j, g_inv_j, cool_d_j)

        _, rmm_flat, q_flat, _ = pack_mm_flat(rmm, pc_mm)
        outputs = fn(
            rqm_j,
            iz_j,
            rmm_flat,
            q_flat,
            float(rmax),
        )
        return topo, outputs

    has_mm, rmm_ch, q_ch, _ = pack_mm_chunks(rmm, pc_mm)
    outputs = fn(
        jnp.asarray(rqm, dtype=jnp.float64),
        jnp.asarray(iz, dtype=jnp.float64),
        rmm_ch,
        q_ch,
        has_mm,
        float(rmax),
    )
    return topo, outputs


def finish_1e_and_coulomb_fused_gpu(
    topo: GPUIntegralTopology,
    outputs: tuple[jax.Array, ...],
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, CoulombFitData]:
    """Fetch scalar/1e/G arrays from GPU and compute fast CPU LAPACK `G^-1` when `Md <= 512`."""
    enuc_j, ens_j, s_j, h_gas_j, h_tot_j, g_mat_j, g_inv_j, cool_d_j = outputs
    if topo.md <= CPU_CHOLESKY_MD_CUTOFF:
        enuc_np, ens_np, s_np, h_gas_np, h_tot_np, g_mat_np = jax.device_get(
            (enuc_j, ens_j, s_j, h_gas_j, h_tot_j, g_mat_j)
        )
        g_inv_np = _invert_g_cpu(np.asarray(g_mat_np, dtype=np.float64))
        g_inv_j = jnp.asarray(g_inv_np, dtype=jnp.float64)
    else:
        enuc_np, ens_np, s_np, h_gas_np, h_tot_np = jax.device_get(
            (enuc_j, ens_j, s_j, h_gas_j, h_tot_j)
        )

    coulomb = CoulombFitData(
        m=topo.m,
        md=topo.md,
        g_mat=g_mat_j,
        g_inv=g_inv_j,
        kkind_d=topo.kkind_full,
        cool_d=cool_d_j,
        kkind_s=jnp.zeros((0,), dtype=jnp.int32),
        cool_s=jnp.zeros((topo.md, 0), dtype=jnp.float32),
        direct=None,
        use_cholesky_g=False,
        g_cho_cpu=None,
        is_dense_ordered=True,
    )
    return (
        float(enuc_np),
        float(ens_np),
        np.array(s_np, dtype=np.float64, copy=True),
        np.array(h_gas_np, dtype=np.float64, copy=True),
        np.array(h_tot_np, dtype=np.float64, copy=True),
        coulomb,
    )


def eval_1e_and_coulomb_fused_gpu(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    iz: np.ndarray,
    rqm: np.ndarray,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
    rmax: float = 16.0,
    normalize: bool = True,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, CoulombFitData]:
    """Fused GPU 1e (`S, H_gas, H_tot`), nuclear repulsion, 2c metric `G`, and 3c RI-J."""
    topo, outputs = launch_1e_and_coulomb_fused_gpu(
        ao_basis, aux_basis, iz, rqm, rmm=rmm, pc_mm=pc_mm, rmax=rmax, normalize=normalize
    )
    return finish_1e_and_coulomb_fused_gpu(topo, outputs)


def eval_nonxc_forces_fused_gpu(
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    iz: np.ndarray,
    rqm: np.ndarray,
    rho_tot: np.ndarray,
    neg_w: np.ndarray,
    af: np.ndarray | jax.Array,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
    rmax: float = 16.0,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fused GPU evaluation of ALL non-XC analytical forces `(dxyzqm, dxyzcl)` in Hartree/Bohr."""
    topo = get_gpu_integral_topology(ao_basis, aux_basis, normalize=normalize)
    fn = _FORCES_JIT_CACHE.get(id(topo))
    if fn is None:
        fn = _build_nonxc_forces_cuda_jit(topo) if topo.cuda_flat is not None else _build_nonxc_forces_jit(topo)
        _FORCES_JIT_CACHE[id(topo)] = fn

    if topo.cuda_flat is not None:
        rqm_j = jnp.asarray(rqm, dtype=jnp.float64)
        iz_j = jnp.asarray(iz, dtype=jnp.float64)
        rho_j = jnp.asarray(rho_tot, dtype=jnp.float64)
        neg_w_j = jnp.asarray(neg_w, dtype=jnp.float64)
        af_j = jnp.asarray(af, dtype=jnp.float64)
        fmm_part = None
        if rmm is not None and pc_mm is not None and len(pc_mm) >= 4096:
            ao_flat = topo.cuda_flat[:10]
            fmm_part = build_mm_fmm_partition(
                rqm, rmm, pc_mm, ao_flat[0], ao_flat[1], ao_flat[7], ao_flat[8],
                atmin=ao_basis.atmin,
            )
        if fmm_part is not None:
            _, rmm_near_flat, q_near_flat, n_near = pack_mm_flat(fmm_part.rmm_near, fmm_part.qmm_near)
            dqm_near_j, dcl_near_flat_j = fn(
                rqm_j, iz_j, rmm_near_flat, q_near_flat, rho_j, neg_w_j, af_j, float(rmax),
            )
            dqm_far_j, dcl_far_j = eval_frc_vmm_fmm_far_cuda(
                rqm_j,
                iz_j,
                jnp.asarray(fmm_part.rmm_far, dtype=jnp.float64),
                jnp.asarray(fmm_part.qmm_far, dtype=jnp.float64),
                rho_j,
                fmm_part.cell_centers_j,
                fmm_part.grid_to_cell_j,
                *topo.cuda_flat[:10],
                m_funcs=topo.m,
                normalize=topo.normalize,
                qmin=fmm_part.qmin,
                inv_h=fmm_part.inv_h,
                grid_shape=fmm_part.grid_shape,
            )
            dqm_np, dcl_near_np, dcl_far_np = jax.device_get((dqm_near_j + dqm_far_j, dcl_near_flat_j, dcl_far_j))
            assert pc_mm is not None
            dcl_full = np.empty((len(pc_mm), 3), dtype=np.float64)
            if n_near > 0:
                dcl_full[fmm_part.near_idx] = np.asarray(dcl_near_np, dtype=np.float64)[:n_near]
            dcl_full[fmm_part.far_idx] = np.asarray(dcl_far_np, dtype=np.float64)
            return np.array(dqm_np, dtype=np.float64, copy=True), dcl_full

        has_mm, rmm_flat, q_flat, nsol = pack_mm_flat(rmm, pc_mm)
        dqm_j, dcl_flat_j = fn(
            rqm_j,
            iz_j,
            rmm_flat,
            q_flat,
            rho_j,
            neg_w_j,
            af_j,
            float(rmax),
        )
        if has_mm:
            dqm_np, dcl_flat_np = jax.device_get((dqm_j, dcl_flat_j))
            dcl_np = np.asarray(dcl_flat_np, dtype=np.float64)[:nsol].copy()
        else:
            dqm_np = np.asarray(jax.device_get(dqm_j), dtype=np.float64)
            dcl_np = np.zeros((0, 3), dtype=np.float64)
        return np.array(dqm_np, dtype=np.float64, copy=True), dcl_np

    has_mm, rmm_ch, q_ch, nsol = pack_mm_chunks(rmm, pc_mm)
    dqm_j, dcl_ch_j = fn(
        jnp.asarray(rqm, dtype=jnp.float64),
        jnp.asarray(iz, dtype=jnp.float64),
        rmm_ch,
        q_ch,
        has_mm,
        jnp.asarray(rho_tot, dtype=jnp.float64),
        jnp.asarray(neg_w, dtype=jnp.float64),
        jnp.asarray(af, dtype=jnp.float64),
        float(rmax),
    )
    if has_mm:
        dqm_np, dcl_ch_np = jax.device_get((dqm_j, dcl_ch_j))
        dcl_np = np.asarray(dcl_ch_np, dtype=np.float64).reshape(-1, 3)[:nsol].copy()
    else:
        dqm_np = np.asarray(jax.device_get(dqm_j), dtype=np.float64)
        dcl_np = np.zeros((0, 3), dtype=np.float64)
    return np.array(dqm_np, dtype=np.float64, copy=True), dcl_np
