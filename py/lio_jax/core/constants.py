"""Exact physical, mathematical, and atomic constants matching LIO.

All numerical constants match `lioamber/constants_mod.f90` so that energies,
coordinates, and angular-momentum component ordering remain bit-compatible with
the Fortran LIO reference engine.
"""

from __future__ import annotations

import math

__all__ = [
    "ANG_DEG",
    "A_TO_BOHR",
    "BOHR",
    "CARTESIAN_POWERS",
    "DEBYE_LIO",
    "EH_TO_KJMOL",
    "H_TO_EV",
    "INV_SQRT3",
    "INV_SQRT15",
    "KJMOL_TO_EH",
    "MASSPROT_ELEC",
    "PI",
    "PI5",
    "PI32",
    "PI52",
    "RPI",
    "SPH_DEG",
    "SQRT3",
    "SYMBOL_TO_Z",
    "Z_TO_SYMBOL",
]

# Mathematical constants (matching lioamber/constants_mod.f90).
PI: float = 3.14159265358979312
PI32: float = 5.56832799683170698       # pi^(3/2)
RPI: float = 1.77245385090551588        # sqrt(pi)
PI5: float = 34.9868366552497108        # 2 * pi^(5/2)
PI52: float = 34.9868366552497108       # 2 * pi^(5/2)
SQRT3: float = math.sqrt(3.0)
INV_SQRT3: float = 1.0 / math.sqrt(3.0)
INV_SQRT15: float = 1.0 / math.sqrt(15.0)

# Physical unit conversions (lioamber/constants_mod.f90).
# Note: LIO's read_coords converts Angstrom to Bohr by dividing by BOHR
# (rather than multiplying by A_TO_BOHR), which differs in the 12th digit.
BOHR: float = 0.529177210903
A_TO_BOHR: float = 1.88972612463
MASSPROT_ELEC: float = 1822.88857149
H_TO_EV: float = 27.211396132
EH_TO_KJMOL: float = 2625.4996394799
KJMOL_TO_EH: float = 0.00038087988
DEBYE_LIO: float = 2.54  # LIO Fortran dipole.f90 conversion (au -> Debye)

# Cartesian angular momentum powers (lx, ly, lz) in LIO's internal ordering:
#   s (1): (0,0,0)
#   p (3): px, py, pz
#   d (6): dxx, dxy, dyy, dxz, dyz, dzz  (Fortran loops: l1=1..3; l2=1..l1)
#   f (10): fxxx, fxxy, fxxz, fxyy, fxyz, fxzz, fyyy, fyyz, fyzz, fzzz
CARTESIAN_POWERS: dict[int, tuple[tuple[int, int, int], ...]] = {
    0: ((0, 0, 0),),
    1: (
        (1, 0, 0),  # px
        (0, 1, 0),  # py
        (0, 0, 1),  # pz
    ),
    2: (
        (2, 0, 0),  # dxx (axial -> 1/sqrt(3) factor)
        (1, 1, 0),  # dxy
        (0, 2, 0),  # dyy (axial -> 1/sqrt(3) factor)
        (1, 0, 1),  # dxz
        (0, 1, 1),  # dyz
        (0, 0, 2),  # dzz (axial -> 1/sqrt(3) factor)
    ),
    3: (
        (3, 0, 0),  # fxxx (1/sqrt(15))
        (2, 1, 0),  # fxxy (1/sqrt(3))
        (2, 0, 1),  # fxxz (1/sqrt(3))
        (1, 2, 0),  # fxyy (1/sqrt(3))
        (1, 1, 1),  # fxyz (1.0)
        (1, 0, 2),  # fxzz (1/sqrt(3))
        (0, 3, 0),  # fyyy (1/sqrt(15))
        (0, 2, 1),  # fyyz (1/sqrt(3))
        (0, 1, 2),  # fyzz (1/sqrt(3))
        (0, 0, 3),  # fzzz (1/sqrt(15))
    ),
}

ANG_DEG: dict[int, int] = {0: 1, 1: 3, 2: 6, 3: 10}
SPH_DEG: dict[int, int] = {0: 1, 1: 3, 2: 5, 3: 7}

# Periodic table symbol <-> atomic number lookup (Z = 1..96).
SYMBOL_TO_Z: dict[str, int] = {
    "H": 1, "HE": 2, "LI": 3, "BE": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "NE": 10,
    "NA": 11, "MG": 12, "AL": 13, "SI": 14, "P": 15, "S": 16, "CL": 17, "AR": 18,
    "K": 19, "CA": 20, "SC": 21, "TI": 22, "V": 23, "CR": 24, "MN": 25, "FE": 26,
    "CO": 27, "NI": 28, "CU": 29, "ZN": 30, "GA": 31, "GE": 32, "AS": 33, "SE": 34,
    "BR": 35, "KR": 36, "RB": 37, "SR": 38, "Y": 39, "ZR": 40, "NB": 41, "MO": 42,
    "TC": 43, "RU": 44, "RH": 45, "PD": 46, "AG": 47, "CD": 48, "IN": 49, "SN": 50,
    "SB": 51, "TE": 52, "I": 53, "XE": 54, "CS": 55, "BA": 56, "LA": 57, "CE": 58,
    "PR": 59, "ND": 60, "PM": 61, "SM": 62, "EU": 63, "GD": 64, "TB": 65, "DY": 66,
    "HO": 67, "ER": 68, "TM": 69, "YB": 70, "LU": 71, "HF": 72, "TA": 73, "W": 74,
    "RE": 75, "OS": 76, "IR": 77, "PT": 78, "AU": 79, "HG": 80, "TL": 81, "PB": 82,
    "BI": 83, "PO": 84, "AT": 85, "RN": 86, "FR": 87, "RA": 88, "AC": 89, "TH": 90,
    "PA": 91, "U": 92, "NP": 93, "PU": 94, "AM": 95, "CM": 96,
}

Z_TO_SYMBOL: dict[int, str] = {z: sym for sym, z in SYMBOL_TO_Z.items()}
