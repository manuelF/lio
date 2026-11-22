"""LIO-JAX: Pure JAX/Python GPU-accelerated DFT & QM/MM engine for LIO."""

import os as _os
from jax import config as _jax_config

# Enable float64 support and enforce true IEEE FP32 (disable silent Ampere TF32
# truncation, which shifts chaotic transition-metal SCF like 13_Heme by ~260 uHa;
# see research/gpu/tensor_core_feasibility_2026_05_31.md).
_jax_config.update("jax_enable_x64", True)
_jax_config.update("jax_default_matmul_precision", "highest")

# Persist ALL XLA-compiled GPU kernels (including sub-second kernels) across CLI runs
_cache_dir = _os.environ.get("JAX_COMPILATION_CACHE_DIR")
if _cache_dir:
    _jax_config.update("jax_compilation_cache_dir", _cache_dir)
    _jax_config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    _jax_config.update("jax_persistent_cache_min_entry_size_bytes", -1)

__version__ = "0.1.0"
