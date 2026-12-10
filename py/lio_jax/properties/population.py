"""Post-SCF electronic properties: Dipole moment, Mulliken/Löwdin populations, and Fukui indices.

Matches exact LIO formulations and file formats in `lioamber/properties/`:
  - `dipole.f90` (`dipole_moment` file, QM-centroid origin, `(sum(Iz)+sum(pc_mm))/nElec * 2.54` Debye)
  - `mulliken.f90` & `write_population.f90` (`mulliken` & `mulliken_spin` files)
  - `lowdin.f90` (`lowdin` charges)
  - `fukui.f90` & `misc.f90` (`fukui` file, `1e-5` relative degeneracy, LIO `get_softness` convention)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lio_jax.core.basis import BasisSetData
from lio_jax.core.constants import DEBYE_LIO
from lio_jax.core.symmetry import pack_lower_density
from lio_jax.integrals import compute_dipole_integrals

__all__ = [
    "DEBYE_LIO",
    "compute_dipole_moment",
    "compute_fukui_indices",
    "compute_lowdin_charges",
    "compute_mulliken_charges",
    "write_dipole_file",
    "write_fukui_file",
    "write_mulliken_files",
]


def compute_dipole_moment(
    ao_basis: BasisSetData,
    iz: np.ndarray,
    rqm: np.ndarray,
    rho_tot: np.ndarray,
    n_elec: int,
    pc_mm: np.ndarray | None = None,
    normalize: bool = True,
    dip_packed: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Compute `(dip_xyz_debye, dip_norm_debye)` matching `dipole.f90:91-118`."""
    if dip_packed is None:
        _, dip_packed = compute_dipole_integrals(ao_basis, rqm, normalize=normalize)

    p_packed = pack_lower_density(rho_tot)
    u_elec = dip_packed @ p_packed  # shape (3,)
    u_nuc = np.sum(iz[:, None].astype(np.float64) * rqm, axis=0)

    qc = float(np.sum(iz))
    if pc_mm is not None and len(pc_mm) > 0:
        qc += float(np.sum(pc_mm))
    factor = qc / float(n_elec)

    dip = (u_nuc - factor * u_elec) * DEBYE_LIO
    u_abs = float(np.linalg.norm(dip))
    return dip, u_abs


def write_dipole_file(path: str | Path, dip: np.ndarray, u_abs: float) -> None:
    """Write `dipole_moment` matching `print_dipole` (`dipole.f90:202-206`)."""
    lines = [
        "",
        " #DIPOLE MOMENT, X Y Z COMPONENTS AND NORM (DEBYES)",
        "",
        f"  {dip[0]:13.9f}  {dip[1]:13.9f}  {dip[2]:13.9f}  {u_abs:13.9f}",
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def compute_mulliken_charges(
    ao_basis: BasisSetData,
    iz: np.ndarray,
    s_mat: np.ndarray,
    rho_a: np.ndarray,
    rho_b: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute atomic Mulliken charges `q_A` and optional open-shell spin populations `s_A`."""
    natom = len(iz)
    rho_tot = rho_a if rho_b is None else (rho_a + rho_b)
    ps_tot = np.sum(rho_tot * s_mat, axis=1)
    elec_pop = np.zeros(natom, dtype=np.float64)
    np.add.at(elec_pop, ao_basis.func_atom, ps_tot)
    charges = iz.astype(np.float64) - elec_pop

    if rho_b is None:
        return charges, None

    ps_spin = np.sum((rho_a - rho_b) * s_mat, axis=1)
    spin_pop = np.zeros(natom, dtype=np.float64)
    np.add.at(spin_pop, ao_basis.func_atom, ps_spin)
    return charges, spin_pop


def write_mulliken_files(
    workdir: str | Path,
    iz: np.ndarray,
    charges: np.ndarray,
    spin_pop: np.ndarray | None = None,
) -> None:
    """Write `mulliken` (and `mulliken_spin` if open-shell) matching `write_population.f90:41-54`."""
    wdir = Path(workdir)

    def _fmt_pop(vals: np.ndarray) -> str:
        out = [
            "",
            "# Mulliken Population Analysis",
            "# Atom   Type   Population",
        ]
        for idx, (z_val, pop_val) in enumerate(zip(iz, vals), start=1):
            out.append(f"  {idx:3d}    {int(z_val):3d}     {pop_val:10.7f}")
        out.append(f"  Total Charge = {float(np.sum(vals)):10.7f}")
        out.append("")
        return "\n".join(out) + "\n"

    (wdir / "mulliken").write_text(_fmt_pop(charges), encoding="utf-8")
    if spin_pop is not None:
        (wdir / "mulliken_spin").write_text(_fmt_pop(spin_pop), encoding="utf-8")


def compute_lowdin_charges(
    ao_basis: BasisSetData,
    iz: np.ndarray,
    s_mat: np.ndarray,
    rho_tot: np.ndarray,
) -> np.ndarray:
    """Compute symmetric-orthogonalized Löwdin charges (`lowdin.f90`)."""
    evals, evecs = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
    s_half = (evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]) @ evecs.T
    p_low = s_half @ rho_tot @ s_half
    diag_pop = np.diag(p_low)
    elec_pop = np.zeros(len(iz), dtype=np.float64)
    np.add.at(elec_pop, ao_basis.func_atom, diag_pop)
    return iz.astype(np.float64) - elec_pop


def _get_degeneration(eorbs: np.ndarray, orb_idx0: int) -> list[int]:
    """Replicate `get_degeneration` (`lioamber/properties/misc.f90:5-65`) for 0-based `orb_idx0`."""
    m = len(eorbs)
    e_ref = float(eorbs[orb_idx0])
    orbs = [orb_idx0]

    for k in range(orb_idx0 + 1, m):
        denom = abs(float(eorbs[k]) + e_ref)
        rel = 0.0 if denom == 0.0 else (2.0 * abs(float(eorbs[k]) - e_ref) / denom)
        if rel < 1.0e-5:
            orbs.append(k)
        else:
            break

    for k in range(orb_idx0 - 1, -1, -1):
        denom = abs(float(eorbs[k]) + e_ref)
        rel = 0.0 if denom == 0.0 else (2.0 * abs(float(eorbs[k]) - e_ref) / denom)
        if rel < 1.0e-5:
            orbs.append(k)
        else:
            break

    return orbs


def _orbital_shape(
    ao_basis: BasisSetData,
    natom: int,
    s_mat: np.ndarray,
    mo_coefs: np.ndarray,
    orb_indices: list[int],
) -> np.ndarray:
    c_sel = mo_coefs[:, orb_indices]  # (M, ndeg)
    sc_sel = s_mat @ c_sel
    contrib_mu = np.sum(c_sel * sc_sel, axis=1)
    shape_at = np.zeros(natom, dtype=np.float64)
    np.add.at(shape_at, ao_basis.func_atom, contrib_mu)
    return shape_at


def compute_fukui_indices(
    ao_basis: BasisSetData,
    iz: np.ndarray,
    s_mat: np.ndarray,
    eorbs_a: np.ndarray,
    mo_a: np.ndarray,
    nco: int,
    open_shell: bool = False,
    eorbs_b: np.ndarray | None = None,
    mo_b: np.ndarray | None = None,
    nco_b: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute `(fukui_neg, fukui_pos, fukui_rad, softness)` matching `fukui.f90`."""
    natom = len(iz)
    if not open_shell:
        deg_h = _get_degeneration(eorbs_a, nco - 1)
        deg_l = _get_degeneration(eorbs_a, nco)
        f_neg = _orbital_shape(ao_basis, natom, s_mat, mo_a, deg_h) / float(len(deg_h))
        f_pos = _orbital_shape(ao_basis, natom, s_mat, mo_a, deg_l) / float(len(deg_l))
        f_rad = 0.5 * (f_neg + f_pos)
        # Replicate exact `print_fukui_cs` (`fukui.f90:183-184`):
        # `call get_softness(Eorbs(nOcc-1), Eorbs(nOcc), Eorbs(nOcc-1), Eorbs(nOcc), softness)`
        e_hm1 = float(eorbs_a[nco - 2]) if nco >= 2 else 0.0
        e_h = float(eorbs_a[nco - 1])
        denom = 2.0 * (e_hm1 - e_h)
        softness = 4.0 / denom if abs(denom) > 1e-30 else 0.0
        return f_neg, f_pos, f_rad, softness

    assert eorbs_b is not None and mo_b is not None
    deg_ah = _get_degeneration(eorbs_a, nco - 1)
    deg_al = _get_degeneration(eorbs_a, nco)
    deg_bh = _get_degeneration(eorbs_b, nco_b - 1)
    deg_bl = _get_degeneration(eorbs_b, nco_b)

    f_neg = 0.5 * (
        _orbital_shape(ao_basis, natom, s_mat, mo_a, deg_ah) / float(len(deg_ah))
        + _orbital_shape(ao_basis, natom, s_mat, mo_b, deg_bh) / float(len(deg_bh))
    )
    f_pos = 0.5 * (
        _orbital_shape(ao_basis, natom, s_mat, mo_a, deg_al) / float(len(deg_al))
        + _orbital_shape(ao_basis, natom, s_mat, mo_b, deg_bl) / float(len(deg_bl))
    )
    f_rad = 0.5 * (f_neg + f_pos)
    # Replicate exact `print_fukui_os` (`fukui.f90:209-210`):
    en_ah = float(eorbs_a[nco - 2]) if nco >= 2 else 0.0
    en_al = float(eorbs_a[nco - 1])
    en_bh = float(eorbs_b[nco_b - 2]) if nco_b >= 2 else 0.0
    en_bl = float(eorbs_a[nco_b - 1])
    denom = en_ah + en_bh - en_al - en_bl
    softness = 4.0 / denom if abs(denom) > 1e-30 else 0.0
    return f_neg, f_pos, f_rad, softness


def write_fukui_file(
    path: str | Path,
    iz: np.ndarray,
    f_neg: np.ndarray,
    f_pos: np.ndarray,
    f_rad: np.ndarray,
    softness: float,
) -> None:
    """Write `fukui` matching `write_fukui_core` (`fukui.f90:236-244`)."""
    lines = [
        f"{'Condensed to Atoms Fukui Function':<33s}",
        f"{'  Global Softness (A.U.): ':<26s}{softness:14.7f}",
        f"{'  N     Fukui-       Fukui+       Fukui0    Local Softness (A.U.)':<60s}",
    ]
    for z_val, fn, fp, fr in zip(iz, f_neg, f_pos, f_rad):
        loc_s = abs(softness * float(fr))
        lines.append(f"{int(z_val):3d}  {fn:12.9f}  {fp:12.9f}  {fr:12.9f}  {loc_s:14.7f}")
    lines.append("")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
