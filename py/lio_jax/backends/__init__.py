"""Layer-1 hardware-accelerated backends (native CUDA XLA FFI and Tensor-Core FP64 linalg)."""

from __future__ import annotations

from lio_jax.backends import cuda_ffi, tc_linalg
from lio_jax.backends.cuda_ffi import cuda_ffi_available
from lio_jax.backends.tc_linalg import (
    tc_eigh_occupied_f64_gpu,
    tc_matmul_f64,
    tc_matmul_f64_jit,
)

__all__ = [
    "cuda_ffi",
    "cuda_ffi_available",
    "tc_eigh_occupied_f64_gpu",
    "tc_linalg",
    "tc_matmul_f64",
    "tc_matmul_f64_jit",
]
