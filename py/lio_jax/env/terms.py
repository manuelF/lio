"""Pluggable HamiltonianTerm and ForceContributor adapters for LIO environment add-ons.

Wraps LIO's optional embedding and physical-correction models (Hubbard DFT+U,
Effective Core Potentials, Grimme DFT-D3 dispersion, SWIG C-PCM solvation, and
Thole Polarizable Embedding MM) behind the Layer-0 :class:`HamiltonianTerm` and
:class:`ForceContributor` protocols defined in :mod:`lio_jax.core.protocols`.

Using these protocol adapters allows :func:`lio_jax.forces.driver.compute_all_forces`
and external workflows to compose arbitrary energy/gradient contributors uniformly
without growing driver monoliths or introducing circular dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lio_jax.core.basis import BasisSetData
from lio_jax.core.protocols import ForceContributor, HamiltonianTerm
from lio_jax.core.symmetry import pack_lower_density
from lio_jax.env.dftd3 import compute_dftd3
from lio_jax.env.dftu import (
    HubbardUSpec,
    eval_dftu_closed,
    eval_dftu_open,
)
from lio_jax.env.ecp import ECPData, compute_ecp_forces
from lio_jax.env.polarizable_mm import (
    PolarizableMMData,
    compute_polarizable_mm_forces,
    eval_polarizable_mm_scf,
)
from lio_jax.env.solvation import (
    PCMCavityData,
    compute_pcm_forces,
    eval_pcm_scf,
)

__all__ = [
    "DFTD3ForceContributor",
    "ECPForceContributor",
    "HubbardUHamiltonianTerm",
    "PCMForceContributor",
    "PCMHamiltonianTerm",
    "PolarizableMMForceContributor",
    "PolarizableMMHamiltonianTerm",
]


@dataclass(frozen=True)
class HubbardUHamiltonianTerm:
    """Dudarev rotationally invariant DFT+U :class:`HamiltonianTerm` adapter.

    Attributes:
        spec: Precomputed atomic Löwdin projector specification.
    """

    spec: HubbardUSpec

    def evaluate_potential(
        self,
        rho_a: np.ndarray,
        rho_b: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray | None]:
        """Evaluate DFT+U energy (Hartree) and AO potential matrix/matrices."""
        if rho_b is None:
            e_u, v_a = eval_dftu_closed(self.spec, rho_a)
            return float(e_u), v_a, None
        e_u, v_a, v_b = eval_dftu_open(self.spec, rho_a, rho_b)
        return float(e_u), v_a, v_b


@dataclass(frozen=True)
class PCMHamiltonianTerm:
    """SWIG C-PCM / COSMO continuum solvation :class:`HamiltonianTerm` adapter.

    Attributes:
        cavity: Precomputed PCM cavity and dielectric Cholesky operator.
    """

    cavity: PCMCavityData

    def evaluate_potential(
        self,
        rho_a: np.ndarray,
        rho_b: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray | None]:
        """Evaluate PCM reaction-field energy (Hartree) and symmetric AO potential."""
        rho_tot = rho_a if rho_b is None else (rho_a + rho_b)
        e_pcm, v_pcm, _ = eval_pcm_scf(self.cavity, rho_tot)
        assert v_pcm is not None
        return float(e_pcm), v_pcm, (v_pcm if rho_b is not None else None)


@dataclass(frozen=True)
class PolarizableMMHamiltonianTerm:
    """Thole Polarizable Embedding (PE-QM/MM) :class:`HamiltonianTerm` adapter.

    Attributes:
        pe_data: Precomputed polarizable MM site data and dipole solver state.
    """

    pe_data: PolarizableMMData

    def evaluate_potential(
        self,
        rho_a: np.ndarray,
        rho_b: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray | None]:
        """Evaluate induced-dipole polarization energy (Hartree) and AO potential."""
        rho_tot = rho_a if rho_b is None else (rho_a + rho_b)
        e_pol, v_pol, _ = eval_polarizable_mm_scf(self.pe_data, rho_tot)
        assert v_pol is not None
        return float(e_pol), v_pol, (v_pol if rho_b is not None else None)


@dataclass(frozen=True)
class ECPForceContributor:
    """Effective Core Potential analytical gradient :class:`ForceContributor`."""

    ecp_data: ECPData
    ao_basis: BasisSetData
    rqm: np.ndarray
    cutecp: bool = True
    cut2_0: float = 35.0
    cut3_0: float = 45.0
    ecp_full_range: bool = False
    normalize: bool = True
    timer_label: str = "ECP_grad"

    def evaluate_forces(
        self,
        rho_a: np.ndarray,
        rho_b: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluate ECP nuclear gradients ``(natom, 3)`` in Hartree/Bohr."""
        rho_tot = rho_a if rho_b is None else (rho_a + rho_b)
        g_qm = compute_ecp_forces(
            self.ecp_data,
            self.ao_basis,
            self.rqm,
            pack_lower_density(rho_tot),
            cutecp=self.cutecp,
            cut2_0=self.cut2_0,
            cut3_0=self.cut3_0,
            full_range=self.ecp_full_range,
            normalize=self.normalize,
        )
        return g_qm, None


@dataclass(frozen=True)
class DFTD3ForceContributor:
    """Grimme DFT-D3 dispersion analytical gradient :class:`ForceContributor`."""

    iz: np.ndarray
    rqm: np.ndarray
    timer_label: str = "DFTD3 Gradients"

    def evaluate_forces(
        self,
        rho_a: np.ndarray,
        rho_b: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluate density-independent DFT-D3 nuclear gradients in Hartree/Bohr."""
        _, grad_d3 = compute_dftd3(self.iz, self.rqm, need_grad=True)
        if grad_d3 is None:
            return np.zeros_like(self.rqm, dtype=np.float64), None
        return grad_d3, None


@dataclass(frozen=True)
class PCMForceContributor:
    """SWIG C-PCM / COSMO analytical gradient :class:`ForceContributor`."""

    cavity: PCMCavityData
    ao_basis: BasisSetData
    pcm_charges: np.ndarray | None = None
    timer_label: str = "PCM Gradients"

    def evaluate_forces(
        self,
        rho_a: np.ndarray,
        rho_b: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluate PCM nuclear gradients ``(natom, 3)`` in Hartree/Bohr."""
        rho_tot = rho_a if rho_b is None else (rho_a + rho_b)
        g_qm = compute_pcm_forces(self.cavity, self.ao_basis, rho_tot, q_pcm=self.pcm_charges)
        return g_qm, None


@dataclass(frozen=True)
class PolarizableMMForceContributor:
    """Thole Polarizable Embedding (PE-QM/MM) :class:`ForceContributor`."""

    pe_data: PolarizableMMData
    ao_basis: BasisSetData
    mm_dipoles: np.ndarray | None = None
    need_mm_grad: bool = True
    timer_label: str = "PE-MM Gradients"

    def evaluate_forces(
        self,
        rho_a: np.ndarray,
        rho_b: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluate QM and MM polarizable embedding gradients in Hartree/Bohr."""
        rho_tot = rho_a if rho_b is None else (rho_a + rho_b)
        g_qm, g_mm = compute_polarizable_mm_forces(
            self.pe_data,
            self.ao_basis,
            rho_tot,
            mu_ind=self.mm_dipoles,
            need_mm_grad=self.need_mm_grad,
        )
        return g_qm, (g_mm if len(g_mm) > 0 else None)


# Runtime protocol conformance sanity checks (evaluated at import time).
_TERM_CLASSES: tuple[type[HamiltonianTerm], ...] = (
    HubbardUHamiltonianTerm,
    PCMHamiltonianTerm,
    PolarizableMMHamiltonianTerm,
)
_FORCE_CLASSES: tuple[type[ForceContributor], ...] = (
    ECPForceContributor,
    DFTD3ForceContributor,
    PCMForceContributor,
    PolarizableMMForceContributor,
)
assert all(issubclass(cls, HamiltonianTerm) for cls in _TERM_CLASSES)
assert all(issubclass(cls, ForceContributor) for cls in _FORCE_CLASSES)
