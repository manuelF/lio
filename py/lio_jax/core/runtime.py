"""JAX runtime configuration and bounded cache utilities.

Centralizes JAX float64/precision initialization and provides an encapsulated
FIFO-bounded cache container so modules avoid unbounded raw global dicts.
"""

from __future__ import annotations

from collections import OrderedDict
import os
from typing import Generic, TypeVar

from jax import config as jax_config

__all__ = [
    "BoundedCache",
    "configure_jax_runtime",
]

_K = TypeVar("_K")
_V = TypeVar("_V")

_RUNTIME_CONFIGURED: bool = False


def configure_jax_runtime() -> None:
    """Configures JAX for exact FP64 DFT and disables silent TF32 truncation.

    Idempotent; invoked once when importing `lio_jax`. Disabling silent Ampere
    TF32 (`jax_default_matmul_precision = "highest"`) is required to prevent
    ~260 uHa shifts in chaotic transition-metal SCF such as `13_Heme`
    (see `research/gpu/tensor_core_feasibility_2026_05_31.md`). Also configures
    JAX's persistent compilation cache when `JAX_COMPILATION_CACHE_DIR` is set.
    """
    global _RUNTIME_CONFIGURED
    if _RUNTIME_CONFIGURED:
        return
    jax_config.update("jax_enable_x64", True)
    jax_config.update("jax_default_matmul_precision", "highest")

    cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if cache_dir:
        jax_config.update("jax_compilation_cache_dir", cache_dir)
        jax_config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        jax_config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    _RUNTIME_CONFIGURED = True


class BoundedCache(Generic[_K, _V]):
    """Encapsulated LRU/FIFO-bounded dictionary for compiled kernels and topology state.

    Replaces ad-hoc module-level mutable `dict` caches so memory footprint stays
    strictly bounded across multi-molecule sessions and test suites can invoke
    `.clear()` deterministically.
    """

    def __init__(self, maxsize: int = 16) -> None:
        """Initializes an empty bounded cache.

        Args:
          maxsize: Maximum number of entries retained before evicting oldest.
        """
        if maxsize <= 0:
            raise ValueError(f"maxsize must be positive, got {maxsize}")
        self._maxsize = int(maxsize)
        self._store: OrderedDict[_K, _V] = OrderedDict()

    def get(self, key: _K, default: _V | None = None) -> _V | None:
        """Returns cached value for `key` (refreshing recency), or `default`."""
        if key not in self._store:
            return default
        self._store.move_to_end(key)
        return self._store[key]

    def __contains__(self, key: object) -> bool:
        return key in self._store

    def __len__(self) -> int:
        return len(self._store)

    def __getitem__(self, key: _K) -> _V:
        self._store.move_to_end(key)
        return self._store[key]

    def __setitem__(self, key: _K, value: _V) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = value
        while len(self._store) > self._maxsize:
            self._store.popitem(last=False)

    def clear(self) -> None:
        """Evicts all cached entries."""
        self._store.clear()
