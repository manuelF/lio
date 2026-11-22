"""Basis set and auxiliary Coulomb fitting basis parser & reordering (basis_data.f90)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path

import numpy as np

from .constants import ANG_DEG, CARTESIAN_POWERS, INV_SQRT3, PI32


@dataclass
class BasisSetData:
    """Contracted Cartesian Gaussian basis in LIO's global (s, p, d) shell order."""

    num_functions: int          # M (or Md)
    num_shells: int             # number of contracted shells
    nshell_by_l: tuple[int, int, int]  # FUNCTION counts: (n_s_funcs, n_p_funcs, n_d_funcs)

    # Per-shell arrays (length = num_shells, ordered all s-shells, then p-shells, then d-shells)
    shell_atom: np.ndarray      # (num_shells,) int32 0-based atom index
    shell_l: np.ndarray         # (num_shells,) int32 angular momentum 0, 1, 2
    shell_nprim: np.ndarray     # (num_shells,) int32 active primitive count
    shell_func_start: np.ndarray  # (num_shells,) int32 starting function index in [0, M)
    shell_exps: np.ndarray      # (num_shells, max_prim) float64 exponents (padded with 1.0)
    shell_coefs: np.ndarray     # (num_shells, max_prim) float64 stored normalized coefs (padded with 0.0)

    # Per-function arrays (length = num_functions, in LIO internal s, p, d order)
    func_atom: np.ndarray       # (M,) int32 0-based atom index (Nuc - 1)
    func_shell: np.ndarray      # (M,) int32 0-based shell index
    func_l: np.ndarray          # (M,) int32 0, 1, 2
    func_powers: np.ndarray     # (M, 3) int32 Cartesian powers (lx, ly, lz)
    func_axial_scale: np.ndarray  # (M,) float64: 1/sqrt(3) for dxx, dyy, dzz; 1.0 otherwise
    func_nprim: np.ndarray      # (M,) int32 active primitives per function
    func_exps: np.ndarray       # (M, max_prim) float64 primitive exponents
    func_coefs_raw_norm: np.ndarray  # (M, max_prim) float64 c_stored (without 1/sqrt(3) axial d)
    func_coefs_eff: np.ndarray  # (M, max_prim) float64 c_eff (with 1/sqrt(3) absorbed on dxx,dyy,dzz)

    # Permutation mapping matching Fortran's indexii(1:M) (0-based):
    # indexii[i_internal] = i_orig (pre-reorder_basis index).
    indexii: np.ndarray         # (M,) int32

    # Per-atom metadata (length = natom)
    atmin: np.ndarray           # (natom,) float64 LIO's running minimum exponent per atom
    atom_ns: np.ndarray         # (natom,) int32 s-function count per atom
    atom_np: np.ndarray         # (natom,) int32 p-function count per atom
    atom_nd: np.ndarray         # (natom,) int32 d-function count per atom


@dataclass
class ElementBasisBlock:
    z: int
    nprim_per_shell: list[int]
    l_per_shell: list[int]
    exponents: list[float]
    coefficients: list[float]


def _primitive_norm(alpha: float, l_val: int) -> float:
    """Exact LIO primitive normalization factor (basis_data.f90:646-666)."""
    base = math.sqrt(8.0 * (alpha ** 3))
    if l_val == 0:
        return math.sqrt(base / PI32)
    if l_val == 1:
        return math.sqrt((base * 4.0 * alpha) / PI32)
    if l_val == 2:
        return math.sqrt((base * 16.0 * (alpha ** 2)) / PI32)
    raise ValueError(f"Unsupported angular momentum l={l_val}; LIO supports s, p, d (0..2).")


def _parse_single_subblock(lines: list[str], pos: int) -> tuple[ElementBasisBlock, int]:
    header = lines[pos].split()
    z = int(header[0])
    nraw = int(header[1])
    ncon = int(header[2])
    pos += 1

    nprims: list[int] = []
    while len(nprims) < ncon:
        nprims.extend(int(x) for x in lines[pos].split())
        pos += 1
    nprims = nprims[:ncon]

    l_vals: list[int] = []
    while len(l_vals) < ncon:
        l_vals.extend(int(x) for x in lines[pos].split())
        pos += 1
    l_vals = l_vals[:ncon]

    if sum(nprims) != nraw:
        raise ValueError(f"Basis block for Z={z}: sum(nprims)={sum(nprims)} != nraw={nraw}")

    exps: list[float] = []
    coefs: list[float] = []
    for _ in range(nraw):
        parts = lines[pos].split()
        exps.append(float(parts[0].replace("D", "E").replace("d", "e")))
        coefs.append(float(parts[1].replace("D", "E").replace("d", "e")))
        pos += 1

    return ElementBasisBlock(z=z, nprim_per_shell=nprims, l_per_shell=l_vals,
                             exponents=exps, coefficients=coefs), pos


def _parse_internal_basis_file(path: Path) -> list[ElementBasisBlock]:
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [
        ln.strip()
        for ln in raw_lines
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    blocks: list[ElementBasisBlock] = []
    pos = 0
    while pos < len(lines):
        tag = lines[pos].lower()
        if tag.startswith("endbasis"):
            break
        if not tag.startswith("gaussian"):
            raise ValueError(f"Unexpected line '{lines[pos]}' in {path}")
        pos += 1
        blk, pos = _parse_single_subblock(lines, pos)
        blocks.append(blk)
    return blocks


def _parse_external_basis_file(path: Path) -> tuple[list[ElementBasisBlock], list[ElementBasisBlock]]:
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [
        ln.strip()
        for ln in raw_lines
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    ao_blocks: list[ElementBasisBlock] = []
    aux_blocks: list[ElementBasisBlock] = []
    pos = 0
    while pos < len(lines):
        tag = lines[pos].lower()
        if tag.startswith("endbasis"):
            break
        if not tag.startswith("gaussian"):
            raise ValueError(f"Unexpected line '{lines[pos]}' in external basis {path}")
        pos += 1
        ao_blk, pos = _parse_single_subblock(lines, pos)
        aux_blk, pos = _parse_single_subblock(lines, pos)
        ao_blocks.append(ao_blk)
        aux_blocks.append(aux_blk)
    return ao_blocks, aux_blocks


def _build_basis_data(
    blocks: list[ElementBasisBlock],
    iz: np.ndarray,
    normalize: bool = True,
) -> BasisSetData:
    """Assemble and reorder basis exactly as LIO's read_basis_* + reorder_basis."""
    natom = len(iz)
    present_z = set(int(z) for z in iz)

    # Pre-reorder shells in LIO's element-block-outer, iatom-inner order
    orig_shells: list[tuple[int, int, np.ndarray, np.ndarray, int]] = []
    orig_func_count = 0

    atmin = np.zeros(natom, dtype=np.float64)
    atom_ns = np.zeros(natom, dtype=np.int32)
    atom_np = np.zeros(natom, dtype=np.int32)
    atom_nd = np.zeros(natom, dtype=np.int32)

    # Replicate LIO's exact running `min_exp` across active element blocks (basis_data.f90:592,608-615)
    running_min_exp = float("inf")
    seen_z: set[int] = set()

    for blk in blocks:
        if blk.z not in present_z or blk.z in seen_z:
            continue
        seen_z.add(blk.z)
        blk_min = min(blk.exponents)
        if blk_min < running_min_exp:
            running_min_exp = blk_min

        # Pre-slice shell primitives for this element
        elem_shells: list[tuple[int, np.ndarray, np.ndarray]] = []
        prim_cursor = 0
        for nprim, lv in zip(blk.nprim_per_shell, blk.l_per_shell):
            if lv not in (0, 1, 2):
                raise ValueError(f"Basis block for Z={blk.z} contains unsupported l={lv}")
            exps = np.array(blk.exponents[prim_cursor : prim_cursor + nprim], dtype=np.float64)
            raw_c = np.array(blk.coefficients[prim_cursor : prim_cursor + nprim], dtype=np.float64)
            if normalize:
                norms = np.array([_primitive_norm(float(a), lv) for a in exps], dtype=np.float64)
                stored_c = raw_c * norms
            else:
                stored_c = raw_c
            elem_shells.append((lv, exps, stored_c))
            prim_cursor += nprim

        for iatom in range(natom):
            if int(iz[iatom]) != blk.z:
                continue
            atmin[iatom] = running_min_exp
            for lv, exps, stored_c in elem_shells:
                deg = ANG_DEG[lv]
                orig_shells.append((iatom, lv, exps, stored_c, orig_func_count))
                orig_func_count += deg
                if lv == 0:
                    atom_ns[iatom] += 1
                elif lv == 1:
                    atom_np[iatom] += 3
                elif lv == 2:
                    atom_nd[iatom] += 6

    missing_z = present_z - seen_z
    if missing_z:
        raise ValueError(f"Basis set missing element Z={sorted(missing_z)}")

    # Stable global partition by l = 0, then l = 1, then l = 2 (reorder_basis)
    ordered_shells: list[tuple[int, int, np.ndarray, np.ndarray, int]] = []
    nshell_funcs = [0, 0, 0]
    for target_l in (0, 1, 2):
        for sh in orig_shells:
            if sh[1] == target_l:
                ordered_shells.append(sh)
                nshell_funcs[target_l] += ANG_DEG[target_l]

    num_shells = len(ordered_shells)
    num_functions = sum(nshell_funcs)
    max_prim = max((len(sh[2]) for sh in ordered_shells), default=1)

    shell_atom = np.empty(num_shells, dtype=np.int32)
    shell_l = np.empty(num_shells, dtype=np.int32)
    shell_nprim = np.empty(num_shells, dtype=np.int32)
    shell_func_start = np.empty(num_shells, dtype=np.int32)
    shell_exps = np.ones((num_shells, max_prim), dtype=np.float64)
    shell_coefs = np.zeros((num_shells, max_prim), dtype=np.float64)

    func_atom = np.empty(num_functions, dtype=np.int32)
    func_shell = np.empty(num_functions, dtype=np.int32)
    func_l = np.empty(num_functions, dtype=np.int32)
    func_powers = np.empty((num_functions, 3), dtype=np.int32)
    func_axial_scale = np.ones(num_functions, dtype=np.float64)
    func_nprim = np.empty(num_functions, dtype=np.int32)
    func_exps = np.ones((num_functions, max_prim), dtype=np.float64)
    func_coefs_raw_norm = np.zeros((num_functions, max_prim), dtype=np.float64)
    func_coefs_eff = np.zeros((num_functions, max_prim), dtype=np.float64)
    indexii = np.empty(num_functions, dtype=np.int32)

    f_cursor = 0
    for s_idx, (iatom, lv, exps, stored_c, orig_start) in enumerate(ordered_shells):
        nprim = len(exps)
        shell_atom[s_idx] = iatom
        shell_l[s_idx] = lv
        shell_nprim[s_idx] = nprim
        shell_func_start[s_idx] = f_cursor
        shell_exps[s_idx, :nprim] = exps
        shell_coefs[s_idx, :nprim] = stored_c

        for comp_idx, powers in enumerate(CARTESIAN_POWERS[lv]):
            f_idx = f_cursor + comp_idx
            func_atom[f_idx] = iatom
            func_shell[f_idx] = s_idx
            func_l[f_idx] = lv
            func_powers[f_idx] = powers
            is_axial_d = lv == 2 and (powers[0] == 2 or powers[1] == 2 or powers[2] == 2)
            scale = INV_SQRT3 if (normalize and is_axial_d) else 1.0
            func_axial_scale[f_idx] = scale
            func_nprim[f_idx] = nprim
            func_exps[f_idx, :nprim] = exps
            func_coefs_raw_norm[f_idx, :nprim] = stored_c
            func_coefs_eff[f_idx, :nprim] = stored_c * scale
            indexii[f_idx] = orig_start + comp_idx

        f_cursor += ANG_DEG[lv]

    return BasisSetData(
        num_functions=num_functions,
        num_shells=num_shells,
        nshell_by_l=(nshell_funcs[0], nshell_funcs[1], nshell_funcs[2]),
        shell_atom=shell_atom,
        shell_l=shell_l,
        shell_nprim=shell_nprim,
        shell_func_start=shell_func_start,
        shell_exps=shell_exps,
        shell_coefs=shell_coefs,
        func_atom=func_atom,
        func_shell=func_shell,
        func_l=func_l,
        func_powers=func_powers,
        func_axial_scale=func_axial_scale,
        func_nprim=func_nprim,
        func_exps=func_exps,
        func_coefs_raw_norm=func_coefs_raw_norm,
        func_coefs_eff=func_coefs_eff,
        indexii=indexii,
        atmin=atmin,
        atom_ns=atom_ns,
        atom_np=atom_np,
        atom_nd=atom_nd,
    )


def resolve_liohome(explicit_liohome: str | Path | None = None) -> Path:
    if explicit_liohome is not None:
        return Path(explicit_liohome).resolve()
    env = os.environ.get("LIOHOME")
    if env:
        return Path(env).resolve()
    # Default: repo root (parent of py/)
    return Path(__file__).resolve().parents[2]


def load_basis_sets(
    iz: np.ndarray,
    basis_set: str = "DZVP",
    fitting_set: str = "DZVP Coulomb Fitting",
    int_basis: bool = True,
    normalize: bool = True,
    workdir: str | Path = ".",
    liohome: str | Path | None = None,
) -> tuple[BasisSetData, BasisSetData]:
    """Load orbital (AO) and auxiliary density-fitting basis sets."""
    if int_basis:
        root = resolve_liohome(liohome)
        ao_path = root / "dat" / "basis" / basis_set.strip()
        aux_path = root / "dat" / "basis" / "fitting" / fitting_set.strip()
        ao_blocks = _parse_internal_basis_file(ao_path)
        aux_blocks = _parse_internal_basis_file(aux_path)
    else:
        ext_path = Path(basis_set.strip())
        if not ext_path.is_absolute():
            ext_path = Path(workdir) / ext_path
        ao_blocks, aux_blocks = _parse_external_basis_file(ext_path)

    ao_basis = _build_basis_data(ao_blocks, iz, normalize=normalize)
    aux_basis = _build_basis_data(aux_blocks, iz, normalize=normalize)
    return ao_basis, aux_basis
