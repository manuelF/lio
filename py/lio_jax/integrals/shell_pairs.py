"""Shared Gaussian shell-pair grouping, primitive expansion, and matrix scatter utilities.

Consolidates shell-pair operations previously duplicated or privately imported
across `integrals`, `gpu_integrals`, `forces`, `solvation`, `polarizable_mm`,
and `qmmm_env`.
"""

from __future__ import annotations

from functools import partial
from typing import TypedDict

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.basis import BasisSetData, cartesian_axial_scale
from lio_jax.core.constants import ANG_DEG, CARTESIAN_POWERS

__all__ = [
    "ShellGroup",
    "comp_axial_scales",
    "expand_shell_pair_primitives",
    "extract_shell_pair_weights",
    "proj_3c_vbv_chunk_gpu",
    "scatter_shell_blocks_to_matrix",
    "shell_prims_by_l",
]


class ShellGroup(TypedDict):
    """Per-angular-momentum grouped Gaussian shells and flattened primitives."""

    num_shells: int
    shell_func_start: np.ndarray
    shell_atom: np.ndarray
    prim_local_sh: np.ndarray
    prim_pos: np.ndarray
    prim_exp: np.ndarray
    prim_coef: np.ndarray


def comp_axial_scales(l_val: int, normalize: bool = True) -> tuple[float, ...]:
    """Returns per-component Cartesian axial normalization scales for angular momentum `l_val`.

    For `l_val >= 2` with `normalize=True`, axial components carry the LIO
    normalization factor `1 / sqrt((2i-1)!! (2j-1)!! (2k-1)!!)` (e.g., `1/sqrt(3)`
    for `d_xx`, `d_yy`, `d_zz`).

    Args:
      l_val: Shell angular momentum (`0=s, 1=p, 2=d, 3=f`).
      normalize: Whether LIO axial Cartesian normalization is active.

    Returns:
      Tuple of `ANG_DEG[l_val]` `float` scale factors in `CARTESIAN_POWERS[l_val]` order.
    """
    if not normalize or l_val < 2:
        return (1.0,) * ANG_DEG[l_val]
    return tuple(cartesian_axial_scale(p) for p in CARTESIAN_POWERS[l_val])


def shell_prims_by_l(
    basis: BasisSetData,
    coords: np.ndarray,
) -> dict[int, ShellGroup]:
    """Groups basis shells and flattened primitives by angular momentum `l = 0..max_l`.

    Args:
      basis: Contracted Gaussian basis set metadata (`BasisSetData`).
      coords: Atomic Cartesian coordinates of shape `(natom, 3)`, dtype `float64`,
        in Bohr.

    Returns:
      Mapping `{l: group_dict}` where each `group_dict` contains `num_shells`,
      `shell_func_start`, `shell_atom`, `prim_local_sh`, `prim_pos` `(N_p, 3)`,
      `prim_exp` `(N_p,)`, and `prim_coef` `(N_p,)`.
    """
    out: dict[int, ShellGroup] = {}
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


def expand_shell_pair_primitives(
    grp_a: ShellGroup,
    grp_b: ShellGroup,
    same_l: bool,
    allowed_shell_pairs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expands contracted shell pairs `(sh_a, sh_b)` into flat primitive-pair index arrays.

    Args:
      grp_a: Shell group dictionary for bra angular momentum `l_a`.
      grp_b: Shell group dictionary for ket angular momentum `l_b`.
      same_l: If `True` and `allowed_shell_pairs` is `None`, restricts to unique
        lower-triangular shell pairs `ia >= ib`.
      allowed_shell_pairs: Optional pre-screened `(N_sp, 2)` integer array of
        allowed `(sh_a, sh_b)` pairs.

    Returns:
      A 5-tuple `(pa_idx, pb_idx, sp_id, sh_a, sh_b)` of `int32` arrays mapping
      each primitive pair to its bra primitive, ket primitive, and parent shell pair.
    """
    na = grp_a["num_shells"]
    nb = grp_b["num_shells"]
    if allowed_shell_pairs is not None:
        sh_a = allowed_shell_pairs[:, 0]
        sh_b = allowed_shell_pairs[:, 1]
    elif same_l:
        ia, ib = np.tril_indices(na)
        sh_a, sh_b = ia.astype(np.int32), ib.astype(np.int32)
    else:
        ia_g, ib_g = np.meshgrid(
            np.arange(na, dtype=np.int32), np.arange(nb, dtype=np.int32), indexing="ij"
        )
        sh_a, sh_b = ia_g.ravel(), ib_g.ravel()

    num_sp = len(sh_a)
    if num_sp == 0:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i, empty_i, sh_a, sh_b

    # Fast path for uncontracted shells (1 primitive per shell, e.g., LIO aux bases).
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


def scatter_shell_blocks_to_matrix(
    mat: np.ndarray,
    blocks: np.ndarray,
    fa_starts: np.ndarray,
    fb_starts: np.ndarray,
    deg_a: int,
    deg_b: int,
    same_l: bool,
) -> None:
    """Scatters contracted shell-pair blocks symmetrically into a dense `(M, M)` matrix in place.

    Args:
      mat: Destination symmetric matrix of shape `(M, M)`, modified in place.
      blocks: Shell-pair integral blocks of shape `(N_sp, deg_a, deg_b)`.
      fa_starts: Starting AO function index for each bra shell, shape `(N_sp,)`.
      fb_starts: Starting AO function index for each ket shell, shape `(N_sp,)`.
      deg_a: Number of Cartesian components in bra shell (`ANG_DEG[l_a]`).
      deg_b: Number of Cartesian components in ket shell (`ANG_DEG[l_b]`).
      same_l: Whether `l_a == l_b` (avoids overwriting diagonal blocks twice).
    """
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


def extract_shell_pair_weights(
    sym_mat: np.ndarray,
    sh_a: np.ndarray,
    sh_b: np.ndarray,
    fa_starts: np.ndarray,
    fb_starts: np.ndarray,
    deg_a: int,
    deg_b: int,
    same_l: bool,
) -> np.ndarray:
    """Extracts symmetry-weighted shell-pair blocks from a symmetric `(M, M)` matrix.

    Off-diagonal shell pairs (`sh_a != sh_b`, or whenever `not same_l`) are
    multiplied by `2.0` to account for iterating only unique unordered shell pairs.

    Args:
      sym_mat: Symmetric AO matrix (e.g., density `P` or energy-weighted `W`),
        shape `(M, M)`.
      sh_a: Bra shell indices, shape `(N_sp,)`.
      sh_b: Ket shell indices, shape `(N_sp,)`.
      fa_starts: Bra starting AO function indices, shape `(N_sp,)`.
      fb_starts: Ket starting AO function indices, shape `(N_sp,)`.
      deg_a: Cartesian degree of bra shells.
      deg_b: Cartesian degree of ket shells.
      same_l: Whether `l_a == l_b`.

    Returns:
      Symmetry-weighted blocks of shape `(N_sp, deg_a, deg_b)`, dtype `float64`.
    """
    if len(sh_a) == 0:
        return np.empty((0, deg_a, deg_b), dtype=np.float64)
    ia = fa_starts[:, None, None] + np.arange(deg_a, dtype=np.int32)[None, :, None]
    ib = fb_starts[:, None, None] + np.arange(deg_b, dtype=np.int32)[None, None, :]
    out = sym_mat[ia, ib]
    factors = np.where(sh_a == sh_b, 1.0, 2.0)[:, None, None] if same_l else 2.0
    return out * factors


@partial(jax.jit, static_argnames=("m",))
def proj_3c_vbv_chunk_gpu(
    j_blk: jax.Array,
    v_mat: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
    pi_idx: jax.Array,
    pj_idx: jax.Array,
    m: int,
) -> jax.Array:
    """Projects a chunk of packed 3-center integrals `(C, MM)` into MO-pair space `(C, n_pairs)`.

    Args:
      j_blk: Packed symmetric 3-center integral chunk of shape `(C, MM)`.
      v_mat: Orbital coefficient matrix of shape `(M, K)`.
      iu: Upper-triangular row indices of shape `(MM,)`.
      ju: Upper-triangular column indices of shape `(MM,)`.
      pi_idx: First MO index of each requested pair, shape `(n_pairs,)`.
      pj_idx: Second MO index of each requested pair, shape `(n_pairs,)`.
      m: AO basis dimension `M`.

    Returns:
      Projected MO-pair 3-center integrals of shape `(C, n_pairs)`, dtype `float64`.
    """
    c_len = j_blk.shape[0]
    dt = j_blk.dtype
    v_dt = v_mat.astype(dt)
    mat_ao = jnp.zeros((c_len, m, m), dtype=dt)
    mat_ao = mat_ao.at[:, ju, iu].set(j_blk)
    mat_ao = mat_ao.at[:, iu, ju].set(j_blk)
    bv = jnp.matmul(mat_ao, v_dt, precision=jax.lax.Precision.HIGHEST)
    vbv = jnp.matmul(v_dt.T[None, :, :], bv, precision=jax.lax.Precision.HIGHEST)
    return vbv[:, pi_idx, pj_idx].astype(jnp.float64)
