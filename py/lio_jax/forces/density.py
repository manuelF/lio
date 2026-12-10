"""Energy-weighted density matrix, Hermite bra derivative helper, and LIO force file writer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = [
    "deriv_hermite_e_bra",
    "build_energy_weighted_density",
    "write_forces_file",
]


def deriv_hermite_e_bra(
    e_tab: dict[tuple[int, int, int], np.ndarray],
    al: np.ndarray,
    ip: int,
    jp: int,
    t: int,
    zeros: np.ndarray,
) -> np.ndarray:
    """Exact 1D Gaussian bra center derivative `d/dA_x E^{ij}_t = 2*al*E^{i+1,j}_t - i*E^{i-1,j}_t`."""
    res = 2.0 * al * e_tab.get((ip + 1, jp, t), zeros)
    if ip >= 1:
        res = res - float(ip) * e_tab.get((ip - 1, jp, t), zeros)
    return res


def build_energy_weighted_density(
    eorbs_a: np.ndarray,
    mo_a: np.ndarray,
    nco: int,
    open_shell: bool = False,
    eorbs_b: np.ndarray | None = None,
    mo_b: np.ndarray | None = None,
    nco_b: int = 0,
) -> np.ndarray:
    if not open_shell:
        c_occ = mo_a[:, :nco]
        e_occ = eorbs_a[:nco]
        return 2.0 * (c_occ * e_occ[None, :]) @ c_occ.T
    assert eorbs_b is not None and mo_b is not None
    ca = mo_a[:, :nco]
    ea = eorbs_a[:nco]
    cb = mo_b[:, :nco_b]
    eb = eorbs_b[:nco_b]
    return (ca * ea[None, :]) @ ca.T + (cb * eb[None, :]) @ cb.T


def write_forces_file(
    path: str | Path,
    dxyzqm: np.ndarray,
    dxyzcl: np.ndarray | None = None,
) -> None:
    lines = [" # Forces QM atoms (atomic units)"]
    for idx, row in enumerate(dxyzqm, start=1):
        lines.append(f"{idx:5d}  {row[0]:10.6f}  {row[1]:10.6f}  {row[2]:10.6f}")
    if dxyzcl is not None and len(dxyzcl) > 0:
        lines.append(" # Forces MM atoms (atomic units)")
        for idx, row in enumerate(dxyzcl, start=1):
            lines.append(f"{idx:5d}  {row[0]:10.6f}  {row[1]:10.6f}  {row[2]:10.6f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
