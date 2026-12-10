"""Layer-3 Kohn-Sham DFT Self-Consistent Field (SCF) solver subpackage."""

from __future__ import annotations

from lio_jax.scf import diag, diis, driver, exchange, gdm, guess, init, types
from lio_jax.scf.diag import (
    build_orthogonalizer,
    build_orthogonalizer_cpu,
    build_orthogonalizer_gpu,
    purify_density_in_metric,
)
from lio_jax.scf.driver import run_broken_symmetry_scf, run_scf
from lio_jax.scf.exchange import (
    eval_hf_exchange_closed_gpu,
    eval_hf_exchange_open_gpu,
)
from lio_jax.scf.gdm import (
    gdm_geodesic_rotate_gpu,
    gdm_geodesic_rotate_open_gpu,
    gdm_pseudo_canon_gpu,
)
from lio_jax.scf.guess import (
    build_initial_density,
    build_sad_initial_density,
)
from lio_jax.scf.init import build_scf_shared_init
from lio_jax.scf.types import (
    CPU_LINALG_M_CUTOFF,
    GPU_EIGH_M_CROSSOVER,
    SCFResult,
    SCFSharedInit,
    SCFStepLog,
    get_electron_counts,
)

__all__ = [
    "CPU_LINALG_M_CUTOFF",
    "GPU_EIGH_M_CROSSOVER",
    "SCFResult",
    "SCFSharedInit",
    "SCFStepLog",
    "build_initial_density",
    "build_orthogonalizer",
    "build_orthogonalizer_cpu",
    "build_orthogonalizer_gpu",
    "build_sad_initial_density",
    "build_scf_shared_init",
    "diag",
    "diis",
    "driver",
    "eval_hf_exchange_closed_gpu",
    "eval_hf_exchange_open_gpu",
    "exchange",
    "gdm",
    "gdm_geodesic_rotate_gpu",
    "gdm_geodesic_rotate_open_gpu",
    "gdm_pseudo_canon_gpu",
    "get_electron_counts",
    "guess",
    "init",
    "purify_density_in_metric",
    "run_broken_symmetry_scf",
    "run_scf",
    "types",
]
