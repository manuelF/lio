"""Shared symmetric packed-storage utilities matching LIO's column-major convention.

LIO packs symmetric `(M, M)` operators and densities into 1D vectors of length
`MM = M * (M + 1) // 2` storing the Fortran column-major lower triangle
(equivalent to `mat[ju, iu]` where `iu, ju = np.triu_indices(M)`). Density
vectors store doubled off-diagonal entries so that `Tr(P @ O) == dot(p_pack, o_pack)`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "pack_lower_density",
    "pack_lower_operator",
    "pack_real_density_jnp",
    "unpack_lower_density",
    "unpack_lower_operator",
    "unpack_op_jnp",
]


def pack_lower_operator(mat: np.ndarray) -> np.ndarray:
    """Packs a symmetric `(M, M)` NumPy operator matrix into length `M*(M+1)//2`.

    Args:
      mat: Symmetric 2D matrix of shape `(M, M)`.

    Returns:
      Packed 1D `float64` array of shape `(M*(M+1)//2,)` in column-major lower
      triangular order.
    """
    m = mat.shape[0]
    iu, ju = np.triu_indices(m)
    return np.asarray(mat[ju, iu], dtype=np.float64)


def unpack_lower_operator(vec: np.ndarray, m: int) -> np.ndarray:
    """Unpacks a column-major lower-triangular operator vector into `(M, M)`.

    Args:
      vec: Packed 1D operator vector of shape `(M*(M+1)//2,)`.
      m: Matrix dimension `M`.

    Returns:
      Dense symmetric `float64` array of shape `(M, M)`.
    """
    mat = np.zeros((m, m), dtype=np.float64)
    iu, ju = np.triu_indices(m)
    mat[ju, iu] = vec
    mat[iu, ju] = vec
    return mat


def pack_lower_density(rho: np.ndarray) -> np.ndarray:
    """Packs a true symmetric density matrix into LIO's doubled-off-diagonal layout.

    Off-diagonal entries are multiplied by 2 so that `np.dot(pack_lower_density(P),
    pack_lower_operator(H)) == np.sum(P * H)` without rescaling.

    Args:
      rho: Symmetric density matrix of shape `(M, M)`.

    Returns:
      Packed 1D `float64` density vector of shape `(M*(M+1)//2,)`.
    """
    m = rho.shape[0]
    doubled = rho * 2.0
    doubled[np.diag_indices(m)] = np.diag(rho)
    iu, ju = np.triu_indices(m)
    return np.asarray(doubled[ju, iu], dtype=np.float64)


def unpack_lower_density(vec: np.ndarray, m: int) -> np.ndarray:
    """Unpacks LIO's doubled-off-diagonal density vector into a true symmetric `(M, M)` matrix.

    Args:
      vec: Packed 1D doubled-off-diagonal density vector of shape `(M*(M+1)//2,)`.
      m: Matrix dimension `M`.

    Returns:
      Dense symmetric `float64` density matrix of shape `(M, M)`.
    """
    mat = unpack_lower_operator(vec, m)
    diag = np.diag(mat).copy()
    mat *= 0.5
    mat[np.diag_indices(m)] = diag
    return mat


def pack_real_density_jnp(
    rho_real: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
) -> jax.Array:
    """Packs a real symmetric JAX density matrix into LIO's doubled-off-diagonal layout.

    Args:
      rho_real: Real symmetric density matrix of shape `(M, M)`.
      iu: Row indices from `np.triu_indices(M)` of shape `(MM,)`.
      ju: Column indices from `np.triu_indices(M)` of shape `(MM,)`.

    Returns:
      Packed 1D JAX array of shape `(MM,)`.
    """
    m = rho_real.shape[0]
    doubled = rho_real * 2.0
    doubled = doubled.at[jnp.diag_indices(m)].set(jnp.diag(rho_real))
    return doubled[ju, iu]


def unpack_op_jnp(
    vec: jax.Array,
    iu: jax.Array,
    ju: jax.Array,
    m: int,
) -> jax.Array:
    """Unpacks a packed 1D JAX operator vector into a symmetric `(M, M)` matrix.

    Args:
      vec: Packed 1D operator vector of shape `(M*(M+1)//2,)`.
      iu: Row indices from `np.triu_indices(M)` of shape `(MM,)`.
      ju: Column indices from `np.triu_indices(M)` of shape `(MM,)`.
      m: Matrix dimension `M`.

    Returns:
      Dense symmetric `float64` JAX array of shape `(M, M)`.
    """
    mat = jnp.zeros((m, m), dtype=jnp.float64)
    mat = mat.at[ju, iu].set(vec)
    mat = mat.at[iu, ju].set(vec)
    return mat
