"""Eckart translational-rotational projection basis for vibrational & TS analysis."""

from __future__ import annotations

import numpy as np

__all__ = ["build_eckart_tr_basis"]


def build_eckart_tr_basis(
    coords_bohr: np.ndarray,
    masses_amu: np.ndarray,
    tol: float = 1e-8,
) -> np.ndarray:
    """Construct orthonormal mass-weighted translation & rotation basis.

    Builds the 3 translational and 3 principal-axis rotational displacement
    vectors in mass-weighted Cartesian coordinates and orthonormalizes them via
    SVD, automatically dropping the degenerate rotational axis for linear
    molecules (returning 5 columns instead of 6).

    Args:
        coords_bohr: Nuclear Cartesian coordinates ``(N, 3)`` in Bohr.
        masses_amu: Atomic masses ``(N,)`` in atomic mass units (amu).
        tol: Singular-value cutoff below which rotational modes are dropped.

    Returns:
        Orthonormal basis matrix of shape ``(3*N, n_tr)`` (``float64``), where
        ``n_tr`` is 5 for linear molecules, 6 for nonlinear molecules, or 3 for a
        single atom.
    """
    natom = len(masses_amu)
    m_tot = float(np.sum(masses_amu))
    com = np.sum(masses_amu[:, None] * coords_bohr, axis=0) / m_tot
    rel = coords_bohr - com[None, :]
    sqrt_m = np.sqrt(masses_amu)

    vecs: list[np.ndarray] = []
    # 3 translations in mass-weighted coordinates.
    for axis in range(3):
        v = np.zeros((natom, 3), dtype=np.float64)
        v[:, axis] = sqrt_m
        vecs.append(v.ravel())

    # 3 rotations around principal axes of inertia.
    inertia = np.zeros((3, 3), dtype=np.float64)
    for a in range(natom):
        r = rel[a]
        inertia += masses_amu[a] * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    _, axes = np.linalg.eigh(inertia)
    for k in range(3):
        ax = axes[:, k]
        # Cross product ax x r_a for each atom.
        v = np.cross(ax[None, :], rel) * sqrt_m[:, None]
        vecs.append(v.ravel())

    mat = np.column_stack(vecs)  # (3N, 6)
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    keep = s > tol
    return u[:, keep]
