"""LIO DFT numerical integration grid, PointGroup spatial partitioning, and Becke weights.

Replicates `lioamber/grid.f90`, `g2g/init.cpp`, `g2g/regenerate_partition.cpp`,
`g2g/classify_functions.cpp`, `g2g/partition.cpp`, and `g2g/cpu/weight.cpp` / `g2g/cuda/kernels/weight.h`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os

import jax
import jax.numpy as jnp
import numpy as np

from .basis import BasisSetData
from .constants import ANG_DEG, BOHR, PI


# Slater radii Rm2t(0:54) in Angstrom (lioamber/grid.f90:19-23)
RM2T_ANGSTROM: tuple[float, ...] = (
    1.00, 0.35, 0.93, 1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 0.71,
    3.60, 1.50, 1.25, 1.10, 1.00, 1.00, 1.00, 2.00, 2.20, 1.80, 1.60,
    1.40, 1.35, 1.40, 1.40, 1.40, 1.35, 1.35, 1.35, 1.35, 1.30, 1.25,
    1.15, 1.15, 1.15, 1.15, 2.35, 2.00, 1.80, 1.55, 1.45, 1.45, 1.35,
    1.30, 1.35, 1.40, 1.60, 1.55, 1.55, 1.45, 1.45, 1.40, 1.40, 1.31,
)

# Radial shell counts Nrt(0:54) and Nr2t(0:54) (lioamber/grid.f90:26-34)
NRT_TABLE: tuple[int, ...] = (
    20, 20, 20, 25, 25, 25, 25, 25, 25, 25, 25, 30, 30, 30, 30, 30,
    30, 30, 30, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35,
    35, 35, 35, 35, 35, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
    40, 40, 40, 40, 40, 40, 40,
)

NR2T_TABLE: tuple[int, ...] = (
    30, 30, 30, 35, 35, 35, 35, 35, 35, 35, 35, 40, 40, 40, 40, 40,
    40, 40, 40, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45,
    45, 45, 45, 45, 45, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50,
    50, 50, 50, 50, 50, 50, 50,
)


@dataclass
class GridGroup:
    """Single spatial PointGroup (cube or atom-centered sphere) with local basis & Becke weights."""

    points: np.ndarray        # (npts, 3) float64 in Bohr
    weights: np.ndarray       # (npts,) float64 quadrature * Becke weight
    func_indices: np.ndarray  # (m_grp,) int32 global AO indices [0..M-1]
    shell_indices: np.ndarray # (n_sh_grp,) int32 global AO shell indices
    local_nuclei: np.ndarray  # (n_nuc_grp,) int32 unique atom indices owning local functions
    is_gpu_group: bool
    point_atom: np.ndarray | None = None        # (npts,) int32 parent atom owning each grid point
    raw_quad_weights: np.ndarray | None = None  # (npts,) float64 w_rad * w_ang before Becke weight
    rm_atom: np.ndarray | None = None           # (natom,) float64 atomic Bragg-Slater radii used for Becke


# ---------------------------------------------------------------------------
# Lebedev Angular Grids (50, 116, 194) matching lioamber/grid.f90:51-479
# ---------------------------------------------------------------------------

def _orbit_a6() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )


def _orbit_b12() -> np.ndarray:
    sq2 = math.sqrt(0.5)
    return np.array(
        [
            [sq2, sq2, 0.0], [sq2, -sq2, 0.0], [-sq2, -sq2, 0.0], [-sq2, sq2, 0.0],
            [sq2, 0.0, sq2], [sq2, 0.0, -sq2], [-sq2, 0.0, -sq2], [-sq2, 0.0, sq2],
            [0.0, sq2, sq2], [0.0, sq2, -sq2], [0.0, -sq2, -sq2], [0.0, -sq2, sq2],
        ],
        dtype=np.float64,
    )


def _orbit_c8() -> np.ndarray:
    s = 1.0 / math.sqrt(3.0)
    return np.array(
        [
            [s, s, s], [-s, s, s], [-s, -s, s], [-s, -s, -s],
            [s, -s, -s], [s, -s, s], [s, s, -s], [-s, s, -s],
        ],
        dtype=np.float64,
    )


def _orbit_d24(el: float, em: float) -> np.ndarray:
    signs = [
        (1, 1, 1), (-1, 1, 1), (-1, -1, 1), (-1, -1, -1),
        (1, -1, -1), (1, -1, 1), (1, 1, -1), (-1, 1, -1),
    ]
    pts = []
    for sx, sy, sz in signs:
        pts.append([sx * el, sy * el, sz * em])
    for sx, sy, sz in signs:
        pts.append([sx * el, sy * em, sz * el])
    for sx, sy, sz in signs:
        pts.append([sx * em, sy * el, sz * el])
    return np.array(pts, dtype=np.float64)


def _orbit_e24(p1: float, q1: float) -> np.ndarray:
    pts = []
    for a, b in ((p1, q1), (q1, p1)):
        pts.extend([
            [a, b, 0.0], [a, -b, 0.0], [-a, -b, 0.0], [-a, b, 0.0],
            [a, 0.0, b], [a, 0.0, -b], [-a, 0.0, -b], [-a, 0.0, b],
            [0.0, a, b], [0.0, a, -b], [0.0, -a, -b], [0.0, -a, b],
        ])
    return np.array(pts, dtype=np.float64)


def _orbit_f48(r1: float, u1: float, w1: float) -> np.ndarray:
    signs = [
        (1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1),
        (1, -1, -1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1),
    ]
    perms = [
        (r1, u1, w1), (r1, w1, u1),
        (u1, r1, w1), (u1, w1, r1),
        (w1, u1, r1), (w1, r1, u1),
    ]
    pts = []
    for a, b, c in perms:
        for sx, sy, sz in signs:
            pts.append([sx * a, sy * b, sz * c])
    return np.array(pts, dtype=np.float64)


def build_lebedev_grid(n_ang: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(e_xyz[n_ang, 3], wang[n_ang])` matching `lioamber/grid.f90` bit-for-bit."""
    pi4 = 4.0 * PI
    if n_ang == 50:
        e = np.concatenate([
            _orbit_a6(),
            _orbit_b12(),
            _orbit_c8(),
            _orbit_d24(0.301511344578, 0.904534033733),
        ], axis=0)
        w = np.concatenate([
            np.full(6, 0.0126984126985),
            np.full(12, 0.0225749559083),
            np.full(8, 0.02109375),
            np.full(24, 0.0201733355379),
        ]) * pi4
        return e, w

    if n_ang == 116:
        e = np.concatenate([
            _orbit_b12(),
            _orbit_c8(),
            _orbit_d24(0.162263300152, 0.973314565209),
            _orbit_d24(0.383386152638, 0.840255982384),
            _orbit_d24(0.686647945709, 0.238807866929),
            _orbit_e24(0.878158910604, 0.478369028812),
        ], axis=0)
        w = np.concatenate([
            np.full(12, 0.00200918797730),
            np.full(8, 0.00988550016044),
            np.full(24, 0.00844068048232),
            np.full(24, 0.00987390742389),
            np.full(24, 0.0093573216900),
            np.full(24, 0.00969499636166),
        ]) * pi4
        return e, w

    if n_ang == 194:
        e = np.concatenate([
            _orbit_a6(),
            _orbit_b12(),
            _orbit_c8(),
            _orbit_d24(0.444693317871, 0.777493219315),
            _orbit_d24(0.289246562758, 0.912509096867),
            _orbit_d24(0.671297344270, 0.314196994183),
            _orbit_d24(0.129933544765, 0.982972302707),
            _orbit_e24(0.938319218138, 0.345770219761),
            _orbit_f48(0.836036015482, 0.159041710538, 0.525118572443),
        ], axis=0)
        w = np.concatenate([
            np.full(6, 0.00178234044724),
            np.full(12, 0.00571690594988),
            np.full(8, 0.00557338317884),
            np.full(24, 0.00551877146727),
            np.full(24, 0.00515823771181),
            np.full(24, 0.00560870408259),
            np.full(24, 0.00410677702817),
            np.full(24, 0.00505184606462),
            np.full(48, 0.00553024891623),
        ]) * pi4
        return e, w

    raise ValueError(f"Unsupported angular grid size {n_ang}")


# ---------------------------------------------------------------------------
# Basis Function Significance & Becke Weight Partitioning
# ---------------------------------------------------------------------------

def _shell_cutoff_radius_sq(l_val: int, min_exp: float, max_func_exp: int) -> float:
    """Exact cutoff distance squared d2_max from `PointGroup::is_significative` (partition.cpp:221)."""
    if l_val == 0:
        rhs = max_func_exp - math.log((2.0 * min_exp / math.pi) ** 3) / 4.0
        return max(0.0, rhs / min_exp)

    x = 1.0
    factor = (2.0 * min_exp / math.pi) ** 3
    factor = math.sqrt(factor * 4.0 * min_exp)
    norm = math.sqrt(factor) if l_val == 1 else abs(factor)
    for _ in range(1000):
        div = math.log(max(x, 1e-300)) if l_val == 1 else 2.0 * math.log(max(x, 1e-300))
        arg = (max_func_exp - math.log(norm) + div) / min_exp
        if arg <= 0.0:
            return 0.0
        x1 = math.sqrt(arg)
        delta = abs(x - x1)
        x = x1
        if delta <= 0.1:
            break
    return x * x


@jax.jit
def _compute_becke_weights_unified_gpu(
    points: jax.Array,      # (B, P_blk, 3) float32
    home_atoms: jax.Array,  # (B, P_blk) int32
    loc_mask: jax.Array,    # (B, N_all) bool — active local2global_nuc per chunk
    all_pos: jax.Array,     # (N_all, 3) float32
    all_rm: jax.Array,      # (N_all,) float32
) -> jax.Array:
    """Single-kernel batched GPU Becke weights across all groups (`weight.h:4`, zero bucket explosion)."""
    n_all = all_pos.shape[0]
    diff_aa = all_pos[:, None, :] - all_pos[None, :, :]
    dist_aa = jnp.linalg.norm(diff_aa, axis=-1)
    safe_aa = jnp.where(jnp.eye(n_all, dtype=bool) | (dist_aa == 0.0), jnp.ones_like(dist_aa), dist_aa)

    chi = all_rm[:, None] / all_rm[None, :]
    u_ij = (chi - 1.0) / (chi + 1.0)
    a_ij = u_ij / (u_ij * u_ij - 1.0)
    eye_mask = jnp.eye(n_all, dtype=bool)[None, :, :]

    def poly3(x: jax.Array) -> jax.Array:
        x = 1.5 * x - 0.5 * x * x * x
        x = 1.5 * x - 0.5 * x * x * x
        x = 1.5 * x - 0.5 * x * x * x
        return 0.5 * (1.0 - x)

    def _chunk_fn(carry, xs):
        pts_c, home_c, lmask_c = xs  # (P, 3), (P,), (N_all,)
        diff_pa = pts_c[:, None, :] - all_pos[None, :, :]
        dist_pa = jnp.linalg.norm(diff_pa, axis=-1)  # (P, N_all)

        mu = (dist_pa[:, :, None] - dist_pa[:, None, :]) / safe_aa[None, :, :]
        nu = mu + a_ij[None, :, :] * (1.0 - mu * mu)
        s_ij = poly3(nu)
        skip_j = eye_mask | (~lmask_c[None, None, :])
        s_ij = jnp.where(skip_j, 1.0, s_ij)
        p_all = jnp.prod(s_ij, axis=-1)  # (P, N_all) — note: for i not in lmask_c, j!=i covers all lmask_c (`p_own_out`!)

        p_cells = jnp.where(lmask_c[None, :], p_all, 0.0)
        p_tot = jnp.sum(p_cells, axis=-1)
        p_own = jnp.take_along_axis(p_all, home_c[:, None], axis=-1)[:, 0]
        bw = jnp.where(p_tot == 0.0, 0.0, p_own / p_tot)
        return carry, bw

    _, bw_all = jax.lax.scan(_chunk_fn, None, (points, home_atoms, loc_mask))
    return bw_all


@jax.jit
def _compute_becke_weights_local_gpu(
    points: jax.Array,      # (B, P_blk, 3) float32
    home_atoms: jax.Array,  # (B, P_blk) int32
    loc_gidx: jax.Array,    # (B, K_loc) int32 (-1 for padding)
    all_pos: jax.Array,     # (N_all, 3) float32
    all_rm: jax.Array,      # (N_all,) float32
) -> jax.Array:
    """Memory-bounded batched GPU Becke weights using per-group local nuclei `(P, K_loc, K_loc)`."""
    k_loc = loc_gidx.shape[1]
    eye_l = jnp.eye(k_loc, dtype=bool)

    def poly3(x: jax.Array) -> jax.Array:
        x = 1.5 * x - 0.5 * x * x * x
        x = 1.5 * x - 0.5 * x * x * x
        x = 1.5 * x - 0.5 * x * x * x
        return 0.5 * (1.0 - x)

    def _chunk_fn(carry, xs):
        pts_c, home_c, lg_c = xs  # (P, 3), (P,), (K_loc,)
        valid_l = lg_c >= 0
        safe_lg = jnp.maximum(lg_c, 0)
        loc_pos = all_pos[safe_lg]  # (K_loc, 3)
        loc_rm = all_rm[safe_lg]    # (K_loc,)

        diff_pl = pts_c[:, None, :] - loc_pos[None, :, :]
        dist_pl = jnp.linalg.norm(diff_pl, axis=-1)  # (P, K_loc)

        diff_ll = loc_pos[:, None, :] - loc_pos[None, :, :]
        dist_ll = jnp.linalg.norm(diff_ll, axis=-1)  # (K_loc, K_loc)
        safe_ll = jnp.where(eye_l | (dist_ll == 0.0), jnp.ones_like(dist_ll), dist_ll)

        chi = loc_rm[:, None] / loc_rm[None, :]
        u_ij = (chi - 1.0) / (chi + 1.0)
        a_ij = u_ij / (u_ij * u_ij - 1.0)

        mu = (dist_pl[:, :, None] - dist_pl[:, None, :]) / safe_ll[None, :, :]
        nu = mu + a_ij[None, :, :] * (1.0 - mu * mu)
        s_ij = poly3(nu)
        skip_j = eye_l[None, :, :] | (~valid_l[None, None, :])
        s_ij = jnp.where(skip_j, 1.0, s_ij)
        p_cells = jnp.where(valid_l[None, :], jnp.prod(s_ij, axis=-1), 0.0)  # (P, K_loc)
        p_total = jnp.sum(p_cells, axis=-1)  # (P,)

        match = (home_c[:, None] == lg_c[None, :]) & valid_l[None, :]
        has_own = jnp.any(match, axis=-1)
        p_in = jnp.sum(jnp.where(match, p_cells, 0.0), axis=-1)

        # Fallback for points whose home atom is outside local nuclei (`p_own_out`)
        h_pos = all_pos[home_c]  # (P, 3)
        h_rm = all_rm[home_c]    # (P,)
        d_ph = jnp.linalg.norm(pts_c - h_pos, axis=-1)  # (P,)
        d_hl = jnp.linalg.norm(h_pos[:, None, :] - loc_pos[None, :, :], axis=-1)  # (P, K_loc)
        s_hl = jnp.where(d_hl > 0.0, d_hl, 1.0)
        chi_h = h_rm[:, None] / loc_rm[None, :]
        u_h = (chi_h - 1.0) / (chi_h + 1.0)
        a_h = u_h / (u_h * u_h - 1.0)
        mu_h = (d_ph[:, None] - dist_pl) / s_hl
        nu_h = mu_h + a_h * (1.0 - mu_h * mu_h)
        s_h = jnp.where(valid_l[None, :], poly3(nu_h), 1.0)
        p_out = jnp.prod(s_h, axis=-1)

        p_own = jnp.where(has_own, p_in, p_out)
        bw = jnp.where(p_total == 0.0, 0.0, p_own / p_total)
        return carry, bw

    _, bw_all = jax.lax.scan(_chunk_fn, None, (points, home_atoms, loc_gidx))
    return bw_all


def _compute_becke_group_cpu(
    pts_g: np.ndarray,
    home_g: np.ndarray,
    nuc_g: np.ndarray,
    rqm: np.ndarray,
    rm_atom: np.ndarray,
    use_f32: bool,
) -> np.ndarray:
    """Fast vectorized CPU C/NumPy Becke weights for small grids (`< 5 ms` total, zero XLA load)."""
    dt = np.float32 if use_f32 else np.float64
    pts = pts_g.astype(dt)
    loc_pos = rqm[nuc_g].astype(dt)
    loc_rm = rm_atom[nuc_g].astype(dt)
    n_loc = len(nuc_g)

    diff_pl = pts[:, None, :] - loc_pos[None, :, :]
    dist_pl = np.linalg.norm(diff_pl, axis=-1)

    diff_ll = loc_pos[:, None, :] - loc_pos[None, :, :]
    dist_ll = np.linalg.norm(diff_ll, axis=-1)
    eye_l = np.eye(n_loc, dtype=bool)
    safe_ll = np.where(eye_l | (dist_ll == 0.0), np.ones_like(dist_ll), dist_ll)

    chi = loc_rm[:, None] / loc_rm[None, :]
    u_ij = (chi - 1.0) / (chi + 1.0)
    a_ij = u_ij / (u_ij * u_ij - 1.0)

    mu = (dist_pl[:, :, None] - dist_pl[:, None, :]) / safe_ll[None, :, :]
    nu = mu + a_ij[None, :, :] * (1.0 - mu * mu)
    x = nu
    for _ in range(3):
        x = 1.5 * x - 0.5 * x * x * x
    s_ij = np.where(eye_l[None, :, :], 1.0, 0.5 * (1.0 - x))
    p_cells = np.prod(s_ij, axis=-1)
    p_total = np.sum(p_cells, axis=-1)

    match = home_g[:, None] == nuc_g[None, :]
    has_own = np.any(match, axis=-1)
    p_atom = np.sum(np.where(match, p_cells, 0.0), axis=-1)

    if not np.all(has_own):
        miss = ~has_own
        pts_m = pts[miss]
        h_idx = home_g[miss]
        h_pos = rqm[h_idx].astype(dt)
        h_rm = rm_atom[h_idx].astype(dt)
        d_ph = np.linalg.norm(pts_m - h_pos, axis=-1)
        d_hl = np.linalg.norm(h_pos[:, None, :] - loc_pos[None, :, :], axis=-1)
        s_hl = np.where(d_hl > 0.0, d_hl, 1.0)
        chi_h = h_rm[:, None] / loc_rm[None, :]
        u_h = (chi_h - 1.0) / (chi_h + 1.0)
        a_h = u_h / (u_h * u_h - 1.0)
        mu_h = (d_ph[:, None] - dist_pl[miss]) / s_hl
        nu_h = mu_h + a_h * (1.0 - mu_h * mu_h)
        xh = nu_h
        for _ in range(3):
            xh = 1.5 * xh - 0.5 * xh * xh * xh
        p_atom[miss] = np.prod(0.5 * (1.0 - xh), axis=-1)

    out = np.zeros(len(pts_g), dtype=dt)
    nz = p_total != 0.0
    out[nz] = p_atom[nz] / p_total[nz]
    return out.astype(np.float64)


def build_dft_grid(
    iz: np.ndarray,
    rqm: np.ndarray,
    ao_basis: BasisSetData,
    igrid: int = 2,
    little_cube_size: float = 8.0,
    sphere_radius: float = 0.6,
    max_function_exponent: int = 10,
    min_points_per_cube: int = 1,
    assign_all_functions: bool = False,
    remove_zero_weights: bool = True,
    gpu_float32_becke: bool = True,
) -> list[GridGroup]:
    """Construct LIO's partitioned numerical integration grid with exact Becke weights."""
    natom = len(iz)

    # Grid parameters per atom (g2g/init.cpp:325-382)
    if igrid == 0:
        n_ang = 50
        shells_per_atom = np.array([NRT_TABLE[int(z)] for z in iz], dtype=np.int32)
        rm_scale = 1.0
    elif igrid == 1:
        n_ang = 116
        shells_per_atom = np.array([NR2T_TABLE[int(z)] for z in iz], dtype=np.int32)
        rm_scale = 1.0
    elif igrid == 2:
        n_ang = 194
        shells_per_atom = np.array([NR2T_TABLE[int(z)] for z in iz], dtype=np.int32)
        rm_scale = 1.0
    elif igrid == 3:
        n_ang = 194
        shells_per_atom = np.array([2 * NR2T_TABLE[int(z)] for z in iz], dtype=np.int32)
        rm_scale = 0.5
    elif igrid == 4:
        n_ang = 194
        shells_per_atom = np.array([4 * NR2T_TABLE[int(z)] for z in iz], dtype=np.int32)
        rm_scale = 0.25
    else:
        raise ValueError(f"Unsupported igrid={igrid}")

    rm_base = np.array([RM2T_ANGSTROM[int(z)] / (2.0 * BOHR) for z in iz], dtype=np.float64)
    rm_atom = rm_base * rm_scale
    e_ang, w_ang = build_lebedev_grid(n_ang)

    # Minimum exponent per element type & per shell (regenerate_partition.cpp:341-362)
    num_shells = ao_basis.num_shells
    shell_min_exp = np.array(
        [
            float(np.min(ao_basis.shell_exps[s, : ao_basis.shell_nprim[s]]))
            for s in range(num_shells)
        ],
        dtype=np.float64,
    )
    elem_min_exp: dict[int, float] = {}
    for s in range(num_shells):
        z_s = int(iz[ao_basis.shell_atom[s]])
        elem_min_exp[z_s] = min(elem_min_exp.get(z_s, float("inf")), float(shell_min_exp[s]))

    atom_max_radius = np.array(
        [2.0 * math.sqrt(max_function_exponent / elem_min_exp[int(z)]) for z in iz],
        dtype=np.float64,
    )
    x0 = np.min(rqm - atom_max_radius[:, None], axis=0)
    x1 = np.max(rqm + atom_max_radius[:, None], axis=0)

    prism_size = np.ceil((x1 - x0) / little_cube_size).astype(np.int32)
    prism_size = np.maximum(prism_size, 1)

    # Precompute shell cutoff d2_max for each shell (depends only on shell l and min_exp!)
    shell_d2_cut = np.array(
        [
            _shell_cutoff_radius_sq(int(ao_basis.shell_l[s]), float(shell_min_exp[s]), max_function_exponent)
            for s in range(num_shells)
        ],
        dtype=np.float64,
    )

    # Generate all candidate points vectorized per atom
    sphere_pts_list: list[np.ndarray] = []
    sphere_w_list: list[np.ndarray] = []
    sphere_home_list: list[np.ndarray] = []
    sphere_radii = np.zeros(natom, dtype=np.float64)

    cube_pts_all: list[np.ndarray] = []
    cube_w_all: list[np.ndarray] = []
    cube_home_all: list[np.ndarray] = []
    cube_idx_all: list[np.ndarray] = []

    for a in range(natom):
        nr = int(shells_per_atom[a])
        rm = float(rm_atom[a])
        inc_shells = math.ceil(sphere_radius * nr) if sphere_radius > 0.0 else 0
        if inc_shells > 0:
            x_sph = math.cos((math.pi / (nr + 1)) * (nr - inc_shells + 1))
            sphere_radii[a] = rm * (1.0 + x_sph) / (1.0 - x_sph)

        shells_idx = np.arange(nr, dtype=np.int32)
        t0 = math.pi / (nr + 1)
        t1 = t0 * (shells_idx + 1)
        x_r = np.cos(t1)
        w_r = t0 * np.abs(np.sin(t1))
        r1 = rm * (1.0 + x_r) / (1.0 - x_r)
        wrad = w_r * (r1 * r1) * rm * 2.0 / ((1.0 - x_r) ** 2)

        # (nr, n_ang, 3)
        pts_a = rqm[a][None, None, :] + r1[:, None, None] * e_ang[None, :, :]
        w0_a = wrad[:, None] * w_ang[None, :]
        in_prism = np.all((pts_a >= x0[None, None, :]) & (pts_a <= x1[None, None, :]), axis=-1)

        sph_shell_start = nr - inc_shells
        if inc_shells > 0:
            sph_mask = in_prism[sph_shell_start:, :]
            pts_sph = pts_a[sph_shell_start:, :][sph_mask]
            w_sph = w0_a[sph_shell_start:, :][sph_mask]
            sphere_pts_list.append(pts_sph)
            sphere_w_list.append(w_sph)
            sphere_home_list.append(np.full(len(pts_sph), a, dtype=np.int32))
        else:
            sphere_pts_list.append(np.empty((0, 3), dtype=np.float64))
            sphere_w_list.append(np.empty(0, dtype=np.float64))
            sphere_home_list.append(np.empty(0, dtype=np.int32))

        if sph_shell_start > 0:
            cub_mask = in_prism[:sph_shell_start, :]
            pts_cub = pts_a[:sph_shell_start, :][cub_mask]
            w_cub = w0_a[:sph_shell_start, :][cub_mask]
            if len(pts_cub) > 0:
                c_ijk = np.floor((pts_cub - x0[None, :]) / little_cube_size).astype(np.int32)
                c_ijk = np.clip(c_ijk, 0, prism_size[None, :] - 1)
                lin_idx = (c_ijk[:, 0] * prism_size[1] + c_ijk[:, 1]) * prism_size[2] + c_ijk[:, 2]
                cube_pts_all.append(pts_cub)
                cube_w_all.append(w_cub)
                cube_home_all.append(np.full(len(pts_cub), a, dtype=np.int32))
                cube_idx_all.append(lin_idx)

    split_points = int(os.environ.get("LIO_SPLIT_POINTS", "200"))

    def _assign_shells(atom_d2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if assign_all_functions:
            kept_shells = np.arange(num_shells, dtype=np.int32)
        else:
            sh_d2 = atom_d2[ao_basis.shell_atom]
            kept_shells = np.where(sh_d2 < shell_d2_cut)[0].astype(np.int32)
        if len(kept_shells) == 0:
            empty_i = np.empty(0, dtype=np.int32)
            return empty_i, empty_i, empty_i
        loc_nuc = np.unique(ao_basis.shell_atom[kept_shells]).astype(np.int32)
        func_chunks = [
            np.arange(
                int(ao_basis.shell_func_start[s]),
                int(ao_basis.shell_func_start[s]) + ANG_DEG[int(ao_basis.shell_l[s])],
                dtype=np.int32,
            )
            for s in kept_shells
        ]
        return kept_shells, np.concatenate(func_chunks), loc_nuc

    raw_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    # 1. Cube groups (regenerate_partition.cpp:552-595)
    if cube_pts_all:
        c_pts = np.concatenate(cube_pts_all, axis=0)
        c_w = np.concatenate(cube_w_all, axis=0)
        c_home = np.concatenate(cube_home_all, axis=0)
        c_lin = np.concatenate(cube_idx_all, axis=0)

        order = np.argsort(c_lin, kind="stable")
        c_pts = c_pts[order]
        c_w = c_w[order]
        c_home = c_home[order]
        c_lin = c_lin[order]

        uniq_lin, starts, counts = np.unique(c_lin, return_index=True, return_counts=True)
        py_sz, pz_sz = int(prism_size[1]), int(prism_size[2])

        for u_lin, st, cnt in zip(uniq_lin, starts, counts):
            if cnt < min_points_per_cube:
                continue
            ci = int(u_lin) // (py_sz * pz_sz)
            rem = int(u_lin) % (py_sz * pz_sz)
            cj = rem // pz_sz
            ck = rem % pz_sz
            cube_origin = x0 + np.array([ci, cj, ck], dtype=np.float64) * little_cube_size
            cube_upper = cube_origin + little_cube_size
            dist_vec = np.maximum(0.0, np.maximum(cube_origin[None, :] - rqm, rqm - cube_upper[None, :]))
            atom_d2 = np.sum(dist_vec * dist_vec, axis=-1)
            kept_sh, kept_fn, loc_nuc = _assign_shells(atom_d2)
            if len(kept_sh) == 0:
                continue
            raw_groups.append((
                c_pts[st : st + cnt],
                c_w[st : st + cnt],
                c_home[st : st + cnt],
                kept_sh,
                kept_fn,
                loc_nuc,
            ))

    # 2. Sphere groups (regenerate_partition.cpp:598-635)
    if sphere_radius > 0.0:
        for a in range(natom):
            pts_s = sphere_pts_list[a]
            if len(pts_s) == 0:
                continue
            rad = sphere_radii[a]
            dist_to_a = np.linalg.norm(rqm - rqm[a][None, :], axis=-1)
            d_surf = np.maximum(0.0, dist_to_a - rad)
            atom_d2 = d_surf * d_surf
            atom_d2[a] = 0.0
            kept_sh, kept_fn, loc_nuc = _assign_shells(atom_d2)
            if len(kept_sh) == 0:
                continue
            raw_groups.append((
                pts_s,
                sphere_w_list[a],
                sphere_home_list[a],
                kept_sh,
                kept_fn,
                loc_nuc,
            ))

    # 3. Hybrid CPU/GPU Becke Weights:
    #    - Small total grids (`<= 32,768` pts) & small CPU groups (`<= 200` pts): fast C/NumPy (0 XLA load!)
    #    - Large GPU groups: ONE single batched `_compute_becke_weights_unified_gpu` launch (`P_BLK = 2048`)!
    total_raw_pts = sum(len(g[0]) for g in raw_groups)
    use_batched_gpu = gpu_float32_becke and (total_raw_pts > 32768)

    gpu_bw_by_group: dict[int, np.ndarray] = {}
    if use_batched_gpu and (natom <= 160):
        p_blk = 2048
        pts_chunks: list[np.ndarray] = []
        home_chunks: list[np.ndarray] = []
        lmask_chunks: list[np.ndarray] = []
        # Pack ALL groups (including small groups <= split_points) grouped by exact local nuclei mask
        # into contiguous p_blk=2048 chunks so zero groups fall back to slow CPU Becke!
        by_nuc: dict[tuple[int, ...], list[int]] = {}
        for g_idx, (pts_g, _, _, _, _, nuc_g) in enumerate(raw_groups):
            if len(pts_g) == 0:
                continue
            by_nuc.setdefault(tuple(nuc_g.tolist()), []).append(g_idx)

        grp_slices: list[tuple[int, int, int, int]] = []  # (grp_idx, chunk_start, offset_in_flat, n_pts)
        for nuc_key, g_indices in by_nuc.items():
            lmask = np.zeros(natom, dtype=bool)
            lmask[list(nuc_key)] = True
            cat_pts = np.concatenate([raw_groups[gi][0] for gi in g_indices], axis=0).astype(np.float32, copy=False)
            cat_home = np.concatenate([raw_groups[gi][2] for gi in g_indices], axis=0).astype(np.int32, copy=False)
            tot_n = len(cat_pts)
            c_start = len(pts_chunks)
            for s0 in range(0, tot_n, p_blk):
                s1 = min(s0 + p_blk, tot_n)
                cur = s1 - s0
                p_pad = np.zeros((p_blk, 3), dtype=np.float32)
                p_pad[:cur] = cat_pts[s0:s1]
                h_pad = np.zeros(p_blk, dtype=np.int32)
                h_pad[:cur] = cat_home[s0:s1]
                pts_chunks.append(p_pad)
                home_chunks.append(h_pad)
                lmask_chunks.append(lmask)
            off = 0
            for gi in g_indices:
                n_g = len(raw_groups[gi][0])
                grp_slices.append((gi, c_start, off, n_g))
                off += n_g

        if pts_chunks:
            # Bucket-pad batch count to a multiple of 8 so MD/NEB grid jitter avoids XLA recompilation!
            n_ch_raw = len(pts_chunks)
            n_ch_pad = ((n_ch_raw + 7) // 8) * 8
            if n_ch_pad > n_ch_raw:
                dummy_pts = np.zeros((p_blk, 3), dtype=np.float32)
                dummy_home = np.zeros(p_blk, dtype=np.int32)
                dummy_mask = np.zeros(natom, dtype=bool)
                dummy_mask[0] = True
                for _ in range(n_ch_pad - n_ch_raw):
                    pts_chunks.append(dummy_pts)
                    home_chunks.append(dummy_home)
                    lmask_chunks.append(dummy_mask)
            bw_batched = np.asarray(
                _compute_becke_weights_unified_gpu(
                    jnp.asarray(np.stack(pts_chunks, axis=0), dtype=jnp.float32),
                    jnp.asarray(np.stack(home_chunks, axis=0), dtype=jnp.int32),
                    jnp.asarray(np.stack(lmask_chunks, axis=0), dtype=bool),
                    jnp.asarray(rqm, dtype=jnp.float32),
                    jnp.asarray(rm_atom, dtype=jnp.float32),
                ),
                dtype=np.float64,
            )
            flat_bw = bw_batched.reshape(-1)
            for g_idx, c_start, off, n_pts in grp_slices:
                base = c_start * p_blk + off
                gpu_bw_by_group[g_idx] = flat_bw[base : base + n_pts]
    elif use_batched_gpu:
        # Large systems (`natom > 160`): bucket by local-nuclei count so `(P_blk, K_loc, K_loc)` stays <= 64 MiB!
        rqm_j = jnp.asarray(rqm, dtype=jnp.float32)
        rm_j = jnp.asarray(rm_atom, dtype=jnp.float32)
        by_k: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = {}
        for g_idx, (pts_g, _, home_g, _, _, nuc_g) in enumerate(raw_groups):
            if len(pts_g) <= split_points:
                continue
            n_loc = len(nuc_g)
            k_cap = 64 if n_loc <= 64 else (128 if n_loc <= 128 else ((n_loc + 63) // 64) * 64)
            by_k.setdefault(k_cap, []).append((g_idx, pts_g, home_g, nuc_g))

        for k_cap, g_list in by_k.items():
            p_blk = 2048
            while p_blk > 128 and (p_blk * k_cap * k_cap * 4 > 64 * 1024 * 1024):
                p_blk //= 2
            pts_chunks = []
            home_chunks = []
            lg_chunks = []
            grp_slices = []
            for g_idx, pts_g, home_g, nuc_g in g_list:
                n_pts = len(pts_g)
                lg_pad = np.full(k_cap, -1, dtype=np.int32)
                lg_pad[: len(nuc_g)] = nuc_g
                c_start = len(pts_chunks)
                for s0 in range(0, n_pts, p_blk):
                    s1 = min(s0 + p_blk, n_pts)
                    cur = s1 - s0
                    p_pad = np.zeros((p_blk, 3), dtype=np.float32)
                    p_pad[:cur] = pts_g[s0:s1].astype(np.float32)
                    h_pad = np.zeros(p_blk, dtype=np.int32)
                    h_pad[:cur] = home_g[s0:s1]
                    pts_chunks.append(p_pad)
                    home_chunks.append(h_pad)
                    lg_chunks.append(lg_pad)
                grp_slices.append((g_idx, c_start, n_pts))

            if pts_chunks:
                bw_batched = np.asarray(
                    _compute_becke_weights_local_gpu(
                        jnp.asarray(np.stack(pts_chunks, axis=0), dtype=jnp.float32),
                        jnp.asarray(np.stack(home_chunks, axis=0), dtype=jnp.int32),
                        jnp.asarray(np.stack(lg_chunks, axis=0), dtype=jnp.int32),
                        rqm_j,
                        rm_j,
                    ),
                    dtype=np.float64,
                )
                for g_idx, c_start, n_pts in grp_slices:
                    n_ch = (n_pts + p_blk - 1) // p_blk
                    gpu_bw_by_group[g_idx] = bw_batched[c_start : c_start + n_ch].reshape(-1)[:n_pts]

    groups: list[GridGroup] = []
    for g_idx, (pts_g, w0_g, home_g, sh_g, fn_g, nuc_g) in enumerate(raw_groups):
        n_pts = len(pts_g)
        is_gpu = n_pts > split_points
        use_f32 = gpu_float32_becke and is_gpu

        if g_idx in gpu_bw_by_group:
            bw = gpu_bw_by_group[g_idx]
        else:
            bw = _compute_becke_group_cpu(pts_g, home_g, nuc_g, rqm, rm_atom, use_f32)

        w_final = w0_g * bw
        if (not use_f32) and remove_zero_weights:
            nz = w_final != 0.0
            pts_g = pts_g[nz]
            w_final = w_final[nz]
            w0_g = w0_g[nz]
            home_g = home_g[nz]

        if len(pts_g) == 0:
            continue

        groups.append(
            GridGroup(
                points=pts_g,
                weights=w_final,
                func_indices=fn_g,
                shell_indices=sh_g,
                local_nuclei=nuc_g,
                is_gpu_group=is_gpu,
                point_atom=np.ascontiguousarray(home_g, dtype=np.int32),
                raw_quad_weights=np.ascontiguousarray(w0_g, dtype=np.float64),
                rm_atom=rm_atom,
            )
        )

    return groups


@jax.jit
def _becke_weight_grad_chunk_gpu(
    u_rel: jax.Array,      # (P, 3) float64 fixed offset r_p - R_{home(p)}
    home_c: jax.Array,     # (P,) int32 home atom index
    weight_e: jax.Array,   # (P,) float64 w_rad * w_ang * e_xc(r_p) (0 on padded rows)
    loc_gidx: jax.Array,   # (K_loc,) int32 local nuclei indices (-1 on padded cols)
    all_pos: jax.Array,    # (N_atom, 3) float64 nuclear coordinates
    all_rm: jax.Array,     # (N_atom,) float64 atomic Becke radii
) -> jax.Array:
    """Exact VJP gradient `sum_p weight_e[p] * d(w_Becke(R_{home(p)} + u_p; R)) / dR` -> `(N_atom, 3)`."""
    valid_l = loc_gidx >= 0
    safe_lg = jnp.where(valid_l, loc_gidx, 0)
    k_loc = loc_gidx.shape[0]
    eye_l = jnp.eye(k_loc, dtype=bool)
    loc_rm = all_rm[safe_lg]
    chi = loc_rm[:, None] / loc_rm[None, :]
    u_ij = (chi - 1.0) / (chi + 1.0)
    a_ij = u_ij / (u_ij * u_ij - 1.0)

    h_rm = all_rm[home_c]
    chi_h = h_rm[:, None] / loc_rm[None, :]
    u_h = (chi_h - 1.0) / (chi_h + 1.0)
    a_h = u_h / (u_h * u_h - 1.0)

    def _poly3(x: jax.Array) -> jax.Array:
        x1 = 1.5 * x - 0.5 * x * x * x
        x2 = 1.5 * x1 - 0.5 * x1 * x1 * x1
        x3 = 1.5 * x2 - 0.5 * x2 * x2 * x2
        return 0.5 * (1.0 - x3)

    def _safe_norm(v: jax.Array) -> jax.Array:
        d2 = jnp.sum(v * v, axis=-1)
        return jnp.where(d2 > 1e-28, jnp.sqrt(jnp.where(d2 > 1e-28, d2, 1.0)), 0.0)

    def _scalar_becke_energy(pos: jax.Array) -> jax.Array:
        pts = pos[home_c] + u_rel                           # (P, 3) moves rigidly with home atom!
        loc_pos = pos[safe_lg]                              # (K_loc, 3)
        dist_pl = _safe_norm(pts[:, None, :] - loc_pos[None, :, :])  # (P, K_loc)
        dist_ll = _safe_norm(loc_pos[:, None, :] - loc_pos[None, :, :])  # (K_loc, K_loc)
        safe_ll = jnp.where(eye_l | (dist_ll <= 1e-14), 1.0, dist_ll)

        mu = (dist_pl[:, :, None] - dist_pl[:, None, :]) / safe_ll[None, :, :]
        nu = mu + a_ij[None, :, :] * (1.0 - mu * mu)
        s_ij = jnp.where(eye_l[None, :, :] | (~valid_l[None, None, :]), 1.0, _poly3(nu))
        p_cells = jnp.where(valid_l[None, :], jnp.prod(s_ij, axis=-1), 0.0)  # (P, K_loc)
        p_total = jnp.sum(p_cells, axis=-1)

        match = (home_c[:, None] == loc_gidx[None, :]) & valid_l[None, :]
        has_own = jnp.any(match, axis=-1)
        p_in = jnp.sum(jnp.where(match, p_cells, 0.0), axis=-1)

        # Fallback if home atom not in loc_gidx
        h_pos = pos[home_c]
        d_ph = _safe_norm(u_rel)  # |pts - h_pos| == |u_rel| (constant!)
        d_hl = _safe_norm(h_pos[:, None, :] - loc_pos[None, :, :])
        s_hl = jnp.where(d_hl > 1e-14, d_hl, 1.0)
        mu_h = (d_ph[:, None] - dist_pl) / s_hl
        nu_h = mu_h + a_h * (1.0 - mu_h * mu_h)
        s_h = jnp.where(valid_l[None, :], _poly3(nu_h), 1.0)
        p_out = jnp.prod(s_h, axis=-1)

        p_own = jnp.where(has_own, p_in, p_out)
        bw = jnp.where(p_total > 1e-30, p_own / jnp.where(p_total > 1e-30, p_total, 1.0), 0.0)
        return jnp.sum(weight_e * bw)

    return jax.grad(_scalar_becke_energy)(all_pos)


def compute_becke_weight_gradient(
    groups: list[GridGroup],
    rqm: np.ndarray,
    eps_xc_per_group: list[np.ndarray],
) -> np.ndarray:
    """Compute exact analytical Becke partition-weight gradient `sum_p w_0 e_xc d(w_Becke)/dR (natom, 3)`."""
    natom = len(rqm)
    if natom <= 1 or not groups:
        return np.zeros((natom, 3), dtype=np.float64)

    rm_atom = groups[0].rm_atom
    assert rm_atom is not None, "GridGroup missing rm_atom metadata for Becke gradient."
    rqm_j = jnp.asarray(rqm, dtype=jnp.float64)
    rm_j = jnp.asarray(rm_atom, dtype=jnp.float64)
    grad_acc = jnp.zeros((natom, 3), dtype=jnp.float64)

    # Bucket groups by local-nuclei capacity to minimize XLA recompilations and bound VRAM <= 64 MiB
    by_k: dict[int, list[tuple[GridGroup, np.ndarray]]] = {}
    for g, e_xc in zip(groups, eps_xc_per_group):
        if len(g.points) == 0 or g.point_atom is None or g.raw_quad_weights is None:
            continue
        n_loc = len(g.local_nuclei)
        k_cap = 16 if n_loc <= 16 else (32 if n_loc <= 32 else (64 if n_loc <= 64 else ((n_loc + 63) // 64) * 64))
        by_k.setdefault(k_cap, []).append((g, e_xc))

    for k_cap, items in by_k.items():
        p_blk = 2048
        while p_blk > 128 and (p_blk * k_cap * k_cap * 8 > 48 * 1024 * 1024):
            p_blk //= 2
        for g, e_xc in items:
            assert g.point_atom is not None and g.raw_quad_weights is not None
            n_pts = len(g.points)
            u_rel_g = g.points - rqm[g.point_atom]
            w_e_g = g.raw_quad_weights * e_xc
            lg_pad = np.full((k_cap,), -1, dtype=np.int32)
            lg_pad[: len(g.local_nuclei)] = g.local_nuclei
            lg_j = jnp.asarray(lg_pad, dtype=jnp.int32)
            for s0 in range(0, n_pts, p_blk):
                s1 = min(s0 + p_blk, n_pts)
                cur = s1 - s0
                u_pad = np.zeros((p_blk, 3), dtype=np.float64)
                u_pad[:cur] = u_rel_g[s0:s1]
                h_pad = np.zeros((p_blk,), dtype=np.int32)
                h_pad[:cur] = g.point_atom[s0:s1]
                we_pad = np.zeros((p_blk,), dtype=np.float64)
                we_pad[:cur] = w_e_g[s0:s1]
                grad_acc = grad_acc + _becke_weight_grad_chunk_gpu(
                    jnp.asarray(u_pad), jnp.asarray(h_pad), jnp.asarray(we_pad), lg_j, rqm_j, rm_j
                )

    return np.asarray(grad_acc, dtype=np.float64)
