"""Biomolecular environment parameters, solvation, and QM/MM coupling."""

from __future__ import annotations

from lio_jax.env import mm_params
from lio_jax.env.mm_params import (
    BB_CHARGES,
    DEFAULT_LJ_BY_Z,
    FF14SB_SIDECHAIN_CHARGES,
    GENERIC_HET_CHARGE_BY_Z,
    RESIDUE_FORMAL_CHARGE,
)

__all__ = [
    "mm_params",
    "DEFAULT_LJ_BY_Z",
    "BB_CHARGES",
    "RESIDUE_FORMAL_CHARGE",
    "FF14SB_SIDECHAIN_CHARGES",
    "GENERIC_HET_CHARGE_BY_Z",
]
