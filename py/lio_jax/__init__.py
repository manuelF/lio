"""LIO-JAX: Pure JAX/Python GPU-accelerated DFT and QM/MM engine for LIO."""

from __future__ import annotations

from lio_jax.core import runtime as _runtime

_runtime.configure_jax_runtime()

__version__ = "0.1.0"

__all__ = [
    "__version__",
]
