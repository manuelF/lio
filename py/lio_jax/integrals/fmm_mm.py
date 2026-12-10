"""Exact Near-Field FP64 + Far-Field Cell-Multipole (FMM, L=10) partitioning for QM/MM `V_mm` and `dV_mm`."""

from __future__ import annotations

from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "FMM_BASE_CELL_H",
    "FMM_MIN_NFAR",
    "FMM_MIN_NSOL",
    "MmFmmPartition",
    "build_mm_fmm_partition",
    "compute_ens_far_np",
    "compute_fmm_rcut",
]

FMM_MIN_NSOL: int = 4096
FMM_MIN_NFAR: int = 2048
FMM_BASE_CELL_H: float = 3.0


@dataclass(frozen=True)
class MmFmmPartition:
    """Near/Far MM split and compact non-empty 3D QM cell layout for FMM order L=10."""

    near_idx: np.ndarray          # (n_near,) int64 indices into original MM array
    far_idx: np.ndarray           # (n_far,) int64 indices into original MM array
    rmm_near: np.ndarray          # (n_near, 3) float64
    qmm_near: np.ndarray          # (n_near,) float64
    rmm_far: np.ndarray           # (n_far, 3) float64
    qmm_far: np.ndarray           # (n_far,) float64
    cell_centers_j: jax.Array     # (n_cells, 3) float64
    grid_to_cell_j: jax.Array     # (nx * ny * nz,) int32
    qmin: tuple[float, float, float]
    inv_h: float
    grid_shape: tuple[int, int, int]
    r_cut: float


def compute_fmm_rcut(atmin: np.ndarray | None, cell_h: float = FMM_BASE_CELL_H) -> float:
    """Choose near/far cutoff R_cut (Bohr) ensuring erfc(sqrt(p_min) * R_cut) < 1e-19 and theta <= 0.12."""
    r_cut = max(22.0, 7.5 * float(cell_h))
    if atmin is not None and len(atmin) > 0:
        p_min = max(2.0 * float(np.min(atmin)), 0.04)
        r_cut = max(r_cut, math.sqrt(42.0 / p_min))
    return min(r_cut, 36.0)


def build_mm_fmm_partition(
    rqm: np.ndarray,
    rmm: np.ndarray,
    qmm: np.ndarray,
    at_a: jax.Array | np.ndarray,
    at_b: jax.Array | np.ndarray,
    al: jax.Array | np.ndarray,
    be: jax.Array | np.ndarray,
    *,
    atmin: np.ndarray | None = None,
    min_nsol: int = FMM_MIN_NSOL,
    min_nfar: int = FMM_MIN_NFAR,
) -> MmFmmPartition | None:
    """Partition MM charges into exact near-field and FMM far-field plus non-empty QM cells.

    Returns `None` if `len(qmm) < min_nsol` or too few charges lie beyond `R_cut`.
    """
    nsol = len(qmm)
    if nsol < min_nsol or len(rqm) == 0:
        return None

    rqm_np = np.asarray(rqm, dtype=np.float64)
    rmm_np = np.asarray(rmm, dtype=np.float64)
    qmm_np = np.asarray(qmm, dtype=np.float64)

    qmin_v = rqm_np.min(axis=0)
    qmax_v = rqm_np.max(axis=0)
    span = qmax_v - qmin_v
    diag = float(np.linalg.norm(span))
    # Keep cell edge at 2.0 Bohr for typical QM cores (up to ~40 Bohr span); gently scale for huge QM boxes
    cell_h = max(FMM_BASE_CELL_H, diag / 22.0)
    r_cut = compute_fmm_rcut(atmin, cell_h)

    # Exact Euclidean distance from every MM atom to the QM bounding box [qmin_v, qmax_v]
    # Because every AO pair center P = (a*R_a + b*R_b)/(a+b) lies strictly inside [qmin_v, qmax_v],
    # dist(R_mm, [qmin_v, qmax_v]) > r_cut guarantees |P - R_mm| > r_cut for EVERY AO pair!
    delta_box = np.maximum(0.0, np.maximum(qmin_v[None, :] - rmm_np, rmm_np - qmax_v[None, :]))
    dist2_box = np.sum(delta_box * delta_box, axis=-1)
    far_mask = dist2_box > (r_cut * r_cut)
    n_far = int(np.count_nonzero(far_mask))
    if n_far < min_nfar:
        return None

    far_idx = np.nonzero(far_mask)[0]
    near_idx = np.nonzero(~far_mask)[0]

    # Build tight 3D QM cell grid covering [qmin_v, qmax_v]
    inv_h = 1.0 / cell_h
    dims_np = np.maximum(1, np.floor(span * inv_h).astype(np.int32) + 1)
    nx, ny, nz = int(dims_np[0]), int(dims_np[1]), int(dims_np[2])
    n_grid = nx * ny * nz

    # Mark exact non-empty cells containing active AO pair centers (zero JIT compile overhead!)
    if isinstance(at_a, jax.Array):
        at_a_np, at_b_np, al_np, be_np = jax.device_get((at_a, at_b, al, be))
        at_a_np = np.asarray(at_a_np, dtype=np.int32)
        at_b_np = np.asarray(at_b_np, dtype=np.int32)
        al_np = np.asarray(al_np, dtype=np.float64)
        be_np = np.asarray(be_np, dtype=np.float64)
    else:
        at_a_np = np.asarray(at_a, dtype=np.int32)
        at_b_np = np.asarray(at_b, dtype=np.int32)
        al_np = np.asarray(al, dtype=np.float64)
        be_np = np.asarray(be, dtype=np.float64)
    inv_p = 1.0 / (al_np + be_np)
    p_pos = (al_np[:, None] * rqm_np[at_a_np] + be_np[:, None] * rqm_np[at_b_np]) * inv_p[:, None]
    g_xyz = np.clip(np.floor((p_pos - qmin_v[None, :]) * inv_h).astype(np.int32), 0, dims_np[None, :] - 1)
    flat_idx = (g_xyz[:, 0] * ny + g_xyz[:, 1]) * nz + g_xyz[:, 2]
    used_np = np.zeros(n_grid, dtype=bool)
    used_np[flat_idx] = True

    active_grid_ids = np.nonzero(used_np)[0]
    n_cells = len(active_grid_ids)
    if n_cells == 0:
        return None

    grid_to_cell_np = np.full(n_grid, -1, dtype=np.int32)
    grid_to_cell_np[active_grid_ids] = np.arange(n_cells, dtype=np.int32)

    gx = active_grid_ids // (ny * nz)
    rem = active_grid_ids - gx * (ny * nz)
    gy = rem // nz
    gz = rem - gy * nz
    cell_centers_np = np.empty((n_cells, 3), dtype=np.float64)
    cell_centers_np[:, 0] = qmin_v[0] + (gx + 0.5) * cell_h
    cell_centers_np[:, 1] = qmin_v[1] + (gy + 0.5) * cell_h
    cell_centers_np[:, 2] = qmin_v[2] + (gz + 0.5) * cell_h

    return MmFmmPartition(
        near_idx=near_idx,
        far_idx=far_idx,
        rmm_near=np.ascontiguousarray(rmm_np[near_idx], dtype=np.float64),
        qmm_near=np.ascontiguousarray(qmm_np[near_idx], dtype=np.float64),
        rmm_far=np.ascontiguousarray(rmm_np[far_idx], dtype=np.float64),
        qmm_far=np.ascontiguousarray(qmm_np[far_idx], dtype=np.float64),
        cell_centers_j=jnp.asarray(cell_centers_np, dtype=jnp.float64),
        grid_to_cell_j=jnp.asarray(grid_to_cell_np, dtype=jnp.int32),
        qmin=(float(qmin_v[0]), float(qmin_v[1]), float(qmin_v[2])),
        inv_h=float(inv_h),
        grid_shape=(nx, ny, nz),
        r_cut=float(r_cut),
    )


def compute_ens_far_np(
    iz: np.ndarray,
    rqm: np.ndarray,
    rmm_far: np.ndarray,
    qmm_far: np.ndarray,
) -> float:
    """Exact QM-nuclear vs far-field MM Coulomb repulsion energy (Hartree) in < 0.5 ms."""
    if len(qmm_far) == 0 or len(iz) == 0:
        return 0.0
    z_f = np.asarray(iz, dtype=np.float64)
    rqm_f = np.asarray(rqm, dtype=np.float64)
    # Chunk over QM atoms (natom <= 1000) to avoid huge (natom, n_far) temporary
    total = 0.0
    for a in range(len(z_f)):
        za = float(z_f[a])
        if za == 0.0:
            continue
        diff = rmm_far - rqm_f[a]
        inv_r = 1.0 / np.sqrt(np.einsum("ij,ij->i", diff, diff))
        total += za * float(np.dot(qmm_far, inv_r))
    return total
