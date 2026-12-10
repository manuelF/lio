"""LIO-JAX: GPU-accelerated JAX/CUDA DFT, RT-TDDFT, and QM/MM quantum chemistry engine."""

from __future__ import annotations

from lio_jax.core import runtime as _runtime

_runtime.configure_jax_runtime()

__version__ = "0.1.0"

__all__ = ["__version__"]
