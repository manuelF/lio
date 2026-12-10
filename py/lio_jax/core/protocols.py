"""Structural typing protocols for pluggable Hamiltonian and force contributors.

These protocols define clean Layer-0 contracts so high-level embedding and
correction terms (ECP, DFT+U, DFT-D3, PCM solvation, polarizable MM, CDFT) can
plug into the SCF and gradient drivers without circular imports.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

__all__ = [
    "ForceContributor",
    "HamiltonianTerm",
]


@runtime_checkable
class HamiltonianTerm(Protocol):
    """Protocol for a density-dependent energy and Fock potential contribution."""

    def evaluate_potential(
        self,
        rho_a: np.ndarray,
        rho_b: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray | None]:
        """Evaluates energy (Hartree) and Fock matrix contribution(s) in AO basis.

        Args:
          rho_a: Alpha (or total closed-shell) AO density matrix of shape `(M, M)`.
          rho_b: Optional beta AO density matrix of shape `(M, M)` for open-shell runs.

        Returns:
          A 3-tuple `(energy_ha, v_a, v_b)` where `v_a` has shape `(M, M)` and
          `v_b` is `None` for closed-shell systems or `(M, M)` for open-shell.
        """
        ...


@runtime_checkable
class ForceContributor(Protocol):
    """Protocol for an analytical nuclear (and optional MM) gradient contributor."""

    def evaluate_forces(
        self,
        rho_a: np.ndarray,
        rho_b: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluates analytical nuclear (and optional MM) energy gradients.

        Args:
          rho_a: Alpha (or total closed-shell) AO density matrix of shape `(M, M)`.
          rho_b: Optional beta AO density matrix of shape `(M, M)`.

        Returns:
          A 2-tuple `(dxyz_qm, dxyz_mm)` in Hartree/Bohr, where `dxyz_qm` has
          shape `(natom, 3)` and `dxyz_mm` is `None` or `(nsol, 3)`.
        """
        ...
