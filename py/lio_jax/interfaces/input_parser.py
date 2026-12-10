"""Parser for LIO namelist files (&lio / &lionml), CLI flags, and .xyz coordinates."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np

from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.constants import BOHR, SYMBOL_TO_Z

__all__ = [
    "read_namelist_file",
    "read_xyz_coords",
]


_BOOL_TRUE = {"t", ".true.", "true", ".t."}
_BOOL_FALSE = {"f", ".false.", "false", ".f."}

# Map lowercase Fortran namelist keys to LioConfig attribute names
_KEY_ALIASES: dict[str, str] = {
    "open": "open_shell",
    "n_fields_iso": "nfields_iso",
    "n_fields_aniso": "nfields_aniso",
}


def _parse_fortran_scalar(raw: str, target_type: type | None = None) -> Any:
    val = raw.strip()
    if (val.startswith("'") and val.endswith("'")) or (
        val.startswith('"') and val.endswith('"')
    ):
        return val[1:-1]
    if target_type is str:
        return val
    low = val.lower()
    if target_type is bool or low in _BOOL_TRUE or low in _BOOL_FALSE:
        if low in _BOOL_TRUE:
            return True
        if low in _BOOL_FALSE:
            return False
    # Handle Fortran double-precision exponents like 1.0D-6, 0.0d0, 10d-3
    num_str = re.sub(r"(?<=[0-9.])([dD])(?=[+-]?[0-9])", "e", val)
    if target_type is int:
        return int(float(num_str))
    if target_type is float:
        return float(num_str)
    try:
        return int(num_str)
    except ValueError:
        pass
    try:
        return float(num_str)
    except ValueError:
        return val


def _extract_namelist_body(text: str, name: str) -> str | None:
    pattern = re.compile(
        rf"(?im)^\s*&{re.escape(name)}\b(.*?)(?:^\s*&end\b|/)",
        re.DOTALL,
    )
    m = pattern.search(text)
    return m.group(1) if m else None


def _parse_namelist_assignments(body: str) -> list[tuple[str, str]]:
    # Strip Fortran '!' comments outside quotes
    cleaned_lines: list[str] = []
    for line in body.splitlines():
        in_sq = False
        in_dq = False
        out_chars: list[str] = []
        for ch in line:
            if ch == "'" and not in_dq:
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif ch == "!" and not in_sq and not in_dq:
                break
            out_chars.append(ch)
        cleaned_lines.append("".join(out_chars))
    joined = "\n".join(cleaned_lines)

    # Match key = value pairs (supporting quoted strings, comma-lists like ZlistECP = 8,26, or whitespace separation)
    token_re = re.compile(
        r"""([A-Za-z_][A-Za-z0-9_]*)\s*=\s*('[^']*'|"[^"]*"|[^\s,='"]+(?:\s*,\s*(?![A-Za-z_][A-Za-z0-9_]*\s*=)[^\s,='"]+)*)"""
    )
    return [(m.group(1), m.group(2).strip()) for m in token_re.finditer(joined)]


def read_namelist_file(path: str | Path, config: LioConfig | None = None) -> LioConfig:
    """Parse &lio and optional &lionml namelists (plus {CDFT} marker) into LioConfig."""
    cfg = config if config is not None else LioConfig()
    p_obj = Path(path)
    cfg.input_file_path = str(p_obj.resolve())
    text = p_obj.read_text(encoding="utf-8", errors="replace")
    cfg.has_cdft = any(ln.strip() == "{CDFT}" for ln in text.splitlines())

    lio_body = _extract_namelist_body(text, "lio")
    if lio_body is None:
        raise ValueError(f"Required namelist &lio not found in {path}")

    lionml_body = _extract_namelist_body(text, "lionml")
    cfg.lionml_found = lionml_body is not None

    for body in (b for b in (lio_body, lionml_body) if b is not None):
        for raw_key, raw_val in _parse_namelist_assignments(body):
            key = _KEY_ALIASES.get(raw_key.lower(), raw_key.lower())
            if hasattr(cfg, key):
                cur = getattr(cfg, key)
                target_t = type(cur) if cur is not None else None
                setattr(cfg, key, _parse_fortran_scalar(raw_val, target_t))
            else:
                cfg.extra_options[key] = _parse_fortran_scalar(raw_val)

    cfg.reconcile()
    return cfg


def read_xyz_coords(path: str | Path, natom: int, nsol: int = 0) -> SystemGeometry:
    """Parse LIO .xyz file, convert Angstrom -> Bohr (/ BOHR), and recenter on QM centroid.

    Matches lioamber/input_read.f90:58-149:
      - Auto-detects 2-line XYZ header vs headerless coordinate list by counting
        whitespace-separated tokens on line 1 (word_count <= 2 => skip 2 header lines).
      - Reads `natom` QM lines (`Iz x y z`) followed by `nsol` MM lines (`pc x y z`).
      - Divides coordinates by `BOHR = 0.529177210903`.
      - Subtracts the unweighted QM geometric center from all QM and MM coordinates.
    """
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError(f"Coordinate file {path} is empty")

    # Replicate Fortran's header word_count logic on line 1
    first_tokens = lines[0].split()
    start_idx = 2 if len(first_tokens) <= 2 else 0

    atom_lines = [ln.strip() for ln in lines[start_idx:] if ln.strip()]
    ntatom = natom + nsol
    if len(atom_lines) < ntatom:
        raise ValueError(
            f"Expected {ntatom} atom lines ({natom} QM + {nsol} MM) in {path}, "
            f"found {len(atom_lines)}"
        )

    iz = np.empty(natom, dtype=np.int32)
    rqm_ang = np.empty((natom, 3), dtype=np.float64)
    for i in range(natom):
        parts = atom_lines[i].split()
        tok0 = parts[0]
        if tok0.lstrip("+-").isdigit():
            iz[i] = int(tok0)
        else:
            iz[i] = SYMBOL_TO_Z[tok0.upper()]
        rqm_ang[i, 0] = float(parts[1])
        rqm_ang[i, 1] = float(parts[2])
        rqm_ang[i, 2] = float(parts[3])

    rmm_ang = np.empty((nsol, 3), dtype=np.float64)
    pc_mm = np.empty(nsol, dtype=np.float64)
    for j in range(nsol):
        parts = atom_lines[natom + j].split()
        pc_mm[j] = float(parts[0])
        rmm_ang[j, 0] = float(parts[1])
        rmm_ang[j, 1] = float(parts[2])
        rmm_ang[j, 2] = float(parts[3])

    rqm = rqm_ang / BOHR
    rmm = rmm_ang / BOHR
    geom_center = np.mean(rqm, axis=0)
    rqm = rqm - geom_center[None, :]
    if nsol > 0:
        rmm = rmm - geom_center[None, :]

    return SystemGeometry(
        iz=iz,
        rqm=rqm,
        rmm=rmm,
        pc_mm=pc_mm,
        geom_center=geom_center,
        iz_orig=iz.copy(),
    )
