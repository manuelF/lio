"""Core SCF configuration constants, convergence records, and result containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax
import numpy as np

from lio_jax.core.timers import HierarchicalTimer, IterTimingRecord
from lio_jax.integrals.coulomb_ri import CoulombFitData
from lio_jax.integrals.exchange_ri import ExchangeLRFitData
from lio_jax.xc import XCCache

if TYPE_CHECKING:
    from lio_jax.env.dftu import HubbardUSpec
    from lio_jax.env.polarizable_mm import PolarizableMMData
    from lio_jax.env.solvation import PCMCavityData
    from lio_jax.xc.grid import GridGroup

__all__ = [
    "CPU_LINALG_M_CUTOFF",
    "GPU_EIGH_M_CROSSOVER",
    "SCFResult",
    "SCFSharedInit",
    "SCFStepLog",
    "get_electron_counts",
]


CPU_LINALG_M_CUTOFF: int = 96
GPU_EIGH_M_CROSSOVER: int = 450


@dataclass
class SCFStepLog:
    step: int
    energy_iter: float
    rho_diff: float
    e_diff: float
    diis_max_a: float | None = None
    diis_avg_a: float | None = None
    diis_max_b: float | None = None
    diis_avg_b: float | None = None
    iter_timing: IterTimingRecord | None = None


@dataclass
class SCFResult:
    converged: bool
    n_iterations: int
    final_scf_energy: float
    total_energy: float
    e_one_electron: float
    e_coulomb: float
    e_nuclear: float
    e_xc: float
    e_qmmm_nuc: float
    e_qmmm_elec: float
    nco: int
    nco_b: int
    eorbs_a: np.ndarray
    eorbs_b: np.ndarray | None
    mo_a: np.ndarray
    mo_b: np.ndarray | None
    rho_a: np.ndarray
    rho_b: np.ndarray | None
    history: list[SCFStepLog]
    timer: HierarchicalTimer = field(default_factory=HierarchicalTimer)
    s_mat: np.ndarray | None = None
    coulomb: CoulombFitData | None = None
    xc_cache_final: XCCache | None = None
    e_ecp: float = 0.0
    e_dftd3: float = 0.0
    e_hf_exchange: float = 0.0
    e_dftu: float = 0.0
    e_pcm: float = 0.0
    e_pol_mm: float = 0.0
    s_squared: float = 0.0
    s_squared_ideal: float = 0.0
    lowdin_charges: np.ndarray | None = None
    lowdin_spins: np.ndarray | None = None
    hubbard_u_spec: HubbardUSpec | None = None
    pcm_cavity: PCMCavityData | None = None
    pcm_charges: np.ndarray | None = None
    polarizable_mm: PolarizableMMData | None = None
    mm_dipoles: np.ndarray | None = None
    dft_groups_scf: list[GridGroup] | None = None
    dft_groups_final: list[GridGroup] | None = None
    tbdft_state: object = None
    exch_lr_fit: ExchangeLRFitData | None = None
    exch_full_fit: ExchangeLRFitData | None = None


@dataclass
class SCFSharedInit:
    """Reusable integral, orthogonalizer, and grid setup across outer CDFT/scan loops."""

    enuc: float
    ens: float
    s_mat: np.ndarray
    h_gas_packed: np.ndarray
    h_tot_packed: np.ndarray
    x_mat_np: np.ndarray
    y_mat_np: np.ndarray
    x_mat_j: jax.Array | None
    y_mat_j: jax.Array | None
    coulomb: CoulombFitData
    dft_groups_scf: list[GridGroup] | None
    xc_cache_scf: XCCache
    exch_lr_fit: ExchangeLRFitData | None = None
    exch_full_fit: ExchangeLRFitData | None = None
    hubbard_u_spec: HubbardUSpec | None = None
    pcm_cavity: PCMCavityData | None = None
    polarizable_mm: PolarizableMMData | None = None
    xc_is_coarse: bool = False


def get_electron_counts(iz: np.ndarray, charge: int, nunp: int, open_shell: bool) -> tuple[int, int]:
    """Compute `(nco, nco_b)` matching `get_nco` (`drive.f90:213-261`)."""
    n_elec = int(np.sum(iz)) - int(charge)
    if not open_shell:
        if n_elec % 2 != 0:
            raise ValueError(f"Closed-shell calculation with odd electron count {n_elec}")
        nco = n_elec // 2
        return nco, nco
    if (n_elec - nunp) % 2 != 0 or (n_elec - nunp) < 0:
        raise ValueError(f"Incompatible n_elec={n_elec} and nunp={nunp} for open-shell")
    nco = (n_elec - nunp) // 2
    return nco, nco + nunp
