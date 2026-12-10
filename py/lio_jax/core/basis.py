"""Basis set and auxiliary Coulomb fitting basis parser & reordering (basis_data.f90)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path

import numpy as np

from lio_jax.core.constants import ANG_DEG, CARTESIAN_POWERS, INV_SQRT3, PI32, SPH_DEG, SYMBOL_TO_Z

__all__ = [
    "ANG_DEG",
    "BasisSetData",
    "CARTESIAN_POWERS",
    "ElementBasisBlock",
    "build_cart_to_sph_matrix",
    "cartesian_axial_scale",
    "get_cart_to_sph_block",
    "load_basis_sets",
    "parse_gbs_file",
    "resolve_liohome",
]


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
    atom_nf: np.ndarray | None = None  # (natom,) int32 f-function count per atom
    nf_funcs: int = 0           # total Cartesian f-function count (l = 3)
    max_l: int = 2              # highest angular momentum present (<= 3)


@dataclass
class ElementBasisBlock:
    z: int
    nprim_per_shell: list[int]
    l_per_shell: list[int]
    exponents: list[float]
    coefficients: list[float]


def _double_factorial(n: int) -> int:
    if n <= 1:
        return 1
    res = 1
    for k in range(n, 1, -2):
        res *= k
    return res


def cartesian_axial_scale(powers: tuple[int, int, int]) -> float:
    """Exact Cartesian component normalization scale `1 / sqrt((2i-1)!! (2j-1)!! (2k-1)!!)`."""
    ix, iy, iz = powers
    denom = _double_factorial(2 * ix - 1) * _double_factorial(2 * iy - 1) * _double_factorial(2 * iz - 1)
    return 1.0 / math.sqrt(float(denom))


def _primitive_norm(alpha: float, l_val: int) -> float:
    """Exact LIO primitive normalization factor (basis_data.f90:646-666, extended to l=3 f-shells)."""
    base = math.sqrt(8.0 * (alpha ** 3))
    if l_val == 0:
        return math.sqrt(base / PI32)
    if l_val == 1:
        return math.sqrt((base * 4.0 * alpha) / PI32)
    if l_val == 2:
        return math.sqrt((base * 16.0 * (alpha ** 2)) / PI32)
    if l_val == 3:
        return math.sqrt((base * 64.0 * (alpha ** 3)) / PI32)
    raise ValueError(f"Unsupported angular momentum l={l_val}; supported shells are s, p, d, f (0..3).")


# Exact unnormalized real solid harmonics r^l Y_{lm}(x, y, z) (Schlegel & Frisch 1995)
_SOLID_HARMONIC_POLYS: dict[int, tuple[dict[tuple[int, int, int], float], ...]] = {
    2: (
        {(0, 0, 2): 2.0, (2, 0, 0): -1.0, (0, 2, 0): -1.0},  # m = 0  (d_z2)
        {(1, 0, 1): 1.0},                                     # m = +1 (d_xz)
        {(0, 1, 1): 1.0},                                     # m = -1 (d_yz)
        {(2, 0, 0): 1.0, (0, 2, 0): -1.0},                    # m = +2 (d_x2-y2)
        {(1, 1, 0): 1.0},                                     # m = -2 (d_xy)
    ),
    3: (
        {(0, 0, 3): 2.0, (2, 0, 1): -3.0, (0, 2, 1): -3.0},  # m = 0
        {(1, 0, 2): 4.0, (3, 0, 0): -1.0, (1, 2, 0): -1.0},  # m = +1
        {(0, 1, 2): 4.0, (2, 1, 0): -1.0, (0, 3, 0): -1.0},  # m = -1
        {(2, 0, 1): 1.0, (0, 2, 1): -1.0},                    # m = +2
        {(1, 1, 1): 1.0},                                     # m = -2
        {(3, 0, 0): 1.0, (1, 2, 0): -3.0},                    # m = +3
        {(2, 1, 0): 3.0, (0, 3, 0): -1.0},                    # m = -3
    ),
}


def get_cart_to_sph_block(l_val: int, normalize: bool = True) -> np.ndarray:
    """Return exact Schlegel-Frisch Cartesian-to-spherical matrix `T (n_cart, 2l+1)` satisfying `T^T S_norm T = I`."""
    if l_val in (0, 1):
        return np.eye(ANG_DEG[l_val], dtype=np.float64)
    if l_val not in _SOLID_HARMONIC_POLYS:
        raise ValueError(f"Unsupported angular momentum l={l_val} for spherical harmonics.")

    pows = CARTESIAN_POWERS[l_val]
    n_c = len(pows)
    n_s = SPH_DEG[l_val]
    scales = np.array([cartesian_axial_scale(p) if normalize else 1.0 for p in pows], dtype=np.float64)

    # Exact single-shell Cartesian overlap matrix (proportional to double-factorial integrals)
    s_norm = np.zeros((n_c, n_c), dtype=np.float64)
    for a, (ia, ja, ka) in enumerate(pows):
        for b, (ib, jb, kb) in enumerate(pows):
            if ((ia + ib) & 1) == 0 and ((ja + jb) & 1) == 0 and ((ka + kb) & 1) == 0:
                val = (
                    _double_factorial(ia + ib - 1)
                    * _double_factorial(ja + jb - 1)
                    * _double_factorial(ka + kb - 1)
                )
                s_norm[a, b] = float(val) * scales[a] * scales[b]

    pow_to_idx = {p: idx for idx, p in enumerate(pows)}
    t_mat = np.zeros((n_c, n_s), dtype=np.float64)
    for m_idx, poly in enumerate(_SOLID_HARMONIC_POLYS[l_val]):
        col = np.zeros(n_c, dtype=np.float64)
        for p_key, coef in poly.items():
            a_idx = pow_to_idx[p_key]
            col[a_idx] = coef / scales[a_idx]
        norm_sq = float(col @ s_norm @ col)
        t_mat[:, m_idx] = col / math.sqrt(norm_sq)
    return t_mat


def build_cart_to_sph_matrix(ao_basis: BasisSetData, normalize: bool = True) -> np.ndarray:
    """Build block-diagonal Cartesian-to-spherical AO transformation matrix `T_c2s (M_cart, M_sph)`."""
    blocks = {lv: get_cart_to_sph_block(lv, normalize=normalize) for lv in range(ao_basis.max_l + 1)}
    m_cart = ao_basis.num_functions
    m_sph = sum(SPH_DEG[int(lv)] for lv in ao_basis.shell_l)
    t_full = np.zeros((m_cart, m_sph), dtype=np.float64)
    s_col = 0
    for sh_i in range(ao_basis.num_shells):
        lv = int(ao_basis.shell_l[sh_i])
        f0 = int(ao_basis.shell_func_start[sh_i])
        nc = ANG_DEG[lv]
        ns = SPH_DEG[lv]
        t_full[f0 : f0 + nc, s_col : s_col + ns] = blocks[lv]
        s_col += ns
    return t_full


def parse_gbs_file(path: Path) -> list[ElementBasisBlock]:
    """Parse a standard Gaussian94 `.gbs` basis set file (Basis Set Exchange format, S/P/D/F/SP shells)."""
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [
        ln.strip()
        for ln in raw_lines
        if ln.strip() and not ln.lstrip().startswith(("!", "#"))
    ]
    shell_map = {"S": 0, "P": 1, "D": 2, "F": 3}
    blocks: list[ElementBasisBlock] = []
    pos = 0
    while pos < len(lines):
        if lines[pos].startswith("****"):
            pos += 1
            continue
        hdr = lines[pos].split()
        sym = hdr[0].lstrip("-").upper()
        if sym not in SYMBOL_TO_Z:
            raise ValueError(f"Unrecognized element symbol '{hdr[0]}' in Gaussian94 .gbs file {path}")
        z = SYMBOL_TO_Z[sym]
        pos += 1

        nprims: list[int] = []
        l_vals: list[int] = []
        exps: list[float] = []
        coefs: list[float] = []

        while pos < len(lines) and not lines[pos].startswith("****"):
            sh_parts = lines[pos].split()
            sh_type = sh_parts[0].upper()
            n_p = int(sh_parts[1])
            scale = float(sh_parts[2].replace("D", "E").replace("d", "e")) if len(sh_parts) >= 3 else 1.0
            scale2 = scale * scale
            pos += 1

            if sh_type == "SP":
                e_sp, cs_sp, cp_sp = [], [], []
                for _ in range(n_p):
                    vals = lines[pos].split()
                    e_sp.append(float(vals[0].replace("D", "E").replace("d", "e")) * scale2)
                    cs_sp.append(float(vals[1].replace("D", "E").replace("d", "e")))
                    cp_sp.append(float(vals[2].replace("D", "E").replace("d", "e")))
                    pos += 1
                nprims.extend([n_p, n_p])
                l_vals.extend([0, 1])
                exps.extend(e_sp)
                coefs.extend(cs_sp)
                exps.extend(e_sp)
                coefs.extend(cp_sp)
            elif sh_type in shell_map:
                lv = shell_map[sh_type]
                nprims.append(n_p)
                l_vals.append(lv)
                for _ in range(n_p):
                    vals = lines[pos].split()
                    exps.append(float(vals[0].replace("D", "E").replace("d", "e")) * scale2)
                    coefs.append(float(vals[1].replace("D", "E").replace("d", "e")))
                    pos += 1
            else:
                raise ValueError(f"Unsupported shell type '{sh_type}' for element {sym} in {path} (supported: S,P,D,F,SP).")

        blocks.append(ElementBasisBlock(z=z, nprim_per_shell=nprims, l_per_shell=l_vals, exponents=exps, coefficients=coefs))
        if pos < len(lines) and lines[pos].startswith("****"):
            pos += 1
    return blocks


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
    atom_nf = np.zeros(natom, dtype=np.int32)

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
            if lv not in (0, 1, 2, 3):
                raise ValueError(f"Basis block for Z={blk.z} contains unsupported l={lv} (supported: 0..3)")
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
                elif lv == 3:
                    atom_nf[iatom] += 10

    missing_z = present_z - seen_z
    if missing_z:
        raise ValueError(f"Basis set missing element Z={sorted(missing_z)}")

    # Stable global partition by l = 0, 1, 2, 3 (reorder_basis)
    ordered_shells: list[tuple[int, int, np.ndarray, np.ndarray, int]] = []
    nshell_funcs = [0, 0, 0, 0]
    for target_l in (0, 1, 2, 3):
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
            scale = cartesian_axial_scale(powers) if normalize else 1.0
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
        atom_nf=atom_nf,
        nf_funcs=nshell_funcs[3],
        max_l=3 if nshell_funcs[3] > 0 else 2,
    )


def resolve_liohome(explicit_liohome: str | Path | None = None) -> Path:
    """Resolves the LIO repository root directory containing `dat/basis/`.

    Args:
      explicit_liohome: Optional explicit override path.

    Returns:
      Resolved `Path` to the LIO root directory.
    """
    if explicit_liohome is not None:
        return Path(explicit_liohome).resolve()
    env = os.environ.get("LIOHOME")
    if env:
        return Path(env).resolve()
    # Default: repo root (parent of py/, three levels above py/lio_jax/core/basis.py).
    return Path(__file__).resolve().parents[3]


def _load_blocks_from_spec(
    spec: str | Path,
    *,
    is_fitting: bool,
    workdir: str | Path,
    liohome: str | Path | None,
) -> list[ElementBasisBlock]:
    """Load element basis blocks from an internal LIO basis name, external file, or Gaussian94 `.gbs` file."""
    spec_str = str(spec).strip()
    cand_path = Path(spec_str)
    if not cand_path.is_absolute():
        cand_work = Path(workdir) / cand_path
    else:
        cand_work = cand_path

    if cand_work.is_file():
        if cand_work.suffix.lower() == ".gbs":
            return parse_gbs_file(cand_work)
        txt_head = cand_work.read_text(encoding="utf-8", errors="replace")[:512]
        if "****" in txt_head and "gaussian" not in txt_head.lower():
            return parse_gbs_file(cand_work)
        return _parse_internal_basis_file(cand_work)

    root = resolve_liohome(liohome)
    internal_path = (root / "dat" / "basis" / "fitting" / spec_str) if is_fitting else (root / "dat" / "basis" / spec_str)
    if internal_path.is_file():
        return _parse_internal_basis_file(internal_path)
    raise FileNotFoundError(f"Could not locate basis set '{spec_str}' at {cand_work} or {internal_path}")


def _resolve_mixed_blocks(
    spec: str | Path | dict[int | str, str | Path],
    iz: np.ndarray,
    *,
    is_fitting: bool,
    workdir: str | Path,
    liohome: str | Path | None,
) -> list[ElementBasisBlock]:
    """Resolve either a uniform basis spec or a mixed per-element `{Z|symbol|'default': spec}` mapping."""
    if not isinstance(spec, dict):
        return _load_blocks_from_spec(spec, is_fitting=is_fitting, workdir=workdir, liohome=liohome)

    z_map: dict[int, str | Path] = {}
    default_spec: str | Path | None = None
    for k, v in spec.items():
        if isinstance(k, str) and k.strip().lower() == "default":
            default_spec = v
        elif isinstance(k, str):
            sym = k.strip().upper()
            if sym not in SYMBOL_TO_Z:
                raise ValueError(f"Unknown element key '{k}' in mixed basis dictionary.")
            z_map[SYMBOL_TO_Z[sym]] = v
        else:
            z_map[int(k)] = v

    cache: dict[str, dict[int, ElementBasisBlock]] = {}
    selected: list[ElementBasisBlock] = []
    for z in sorted(set(int(v) for v in iz)):
        src = z_map.get(z, default_spec)
        if src is None:
            raise ValueError(f"Mixed basis dictionary has no entry or 'default' for Z={z}.")
        key = str(src)
        if key not in cache:
            blks = _load_blocks_from_spec(src, is_fitting=is_fitting, workdir=workdir, liohome=liohome)
            cache[key] = {b.z: b for b in blks}
        if z not in cache[key]:
            raise ValueError(f"Basis source '{src}' does not contain element Z={z}.")
        selected.append(cache[key][z])
    return selected


def load_basis_sets(
    iz: np.ndarray,
    basis_set: str | Path | dict[int | str, str | Path] = "DZVP",
    fitting_set: str | Path | dict[int | str, str | Path] = "DZVP Coulomb Fitting",
    int_basis: bool = True,
    normalize: bool = True,
    workdir: str | Path = ".",
    liohome: str | Path | None = None,
) -> tuple[BasisSetData, BasisSetData]:
    """Load orbital (AO) and auxiliary density-fitting basis sets (internal, `.gbs`, or mixed per-element)."""
    if int_basis or isinstance(basis_set, dict) or isinstance(fitting_set, dict) or str(basis_set).strip().lower().endswith(".gbs"):
        ao_blocks = _resolve_mixed_blocks(basis_set, iz, is_fitting=False, workdir=workdir, liohome=liohome)
        aux_blocks = _resolve_mixed_blocks(fitting_set, iz, is_fitting=True, workdir=workdir, liohome=liohome)
    else:
        ext_path = Path(str(basis_set).strip())
        if not ext_path.is_absolute():
            ext_path = Path(workdir) / ext_path
        ao_blocks, aux_blocks = _parse_external_basis_file(ext_path)

    ao_basis = _build_basis_data(ao_blocks, iz, normalize=normalize)
    aux_basis = _build_basis_data(aux_blocks, iz, normalize=normalize)
    return ao_basis, aux_basis
