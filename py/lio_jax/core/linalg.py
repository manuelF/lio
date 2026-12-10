"""Shared host-side numerical linear algebra utilities (LAPACK eigh and Pulay DIIS)."""

from __future__ import annotations

import numpy as np
from scipy import linalg as sp_linalg
from scipy.linalg import lapack as sp_lapack

__all__ = [
    "diag_symmetric_cpu",
    "solve_pulay_diis_weights",
]


def diag_symmetric_cpu(f_on_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Diagonalizes a symmetric FP64 matrix on CPU via LAPACK divide-and-conquer `dsyevd`.

    Preferred over GPU `cusolverDnDsyevd` for small-to-medium matrices (`M < 450`),
    where host LAPACK avoids GPU dispatch latency.

    Args:
      f_on_np: Symmetric real matrix of shape `(M, M)`, dtype `float64`.

    Returns:
      A 2-tuple `(evals, evecs)` where `evals` has shape `(M,)` in ascending order
      and `evecs` has shape `(M, M)` with orthonormal eigenvector columns.
    """
    f_sym = 0.5 * (f_on_np + f_on_np.T)
    return sp_linalg.eigh(f_sym, check_finite=False, driver="evd")


def solve_pulay_diis_weights(emat: np.ndarray) -> np.ndarray:
    """Solves the constrained Pulay DIIS linear system via LAPACK `dgels`.

    Solves the `(n + 1) x (n + 1)` augmented system:
      `[[B, -1], [-1^T, 0]] [c, lambda]^T = [0, -1]^T`
    subject to `sum_i c_i = 1`, falling back to SVD least-squares if `dgels`
    reports rank deficiency.

    Args:
      emat: Symmetric DIIS error overlap matrix `B_{ij} = <e_i | e_j>` of shape
        `(n, n)`, dtype `float64`.

    Returns:
      Extrapolation coefficient vector `c` of shape `(n,)`, dtype `float64`.
    """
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
