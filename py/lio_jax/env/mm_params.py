"""AMBER ff14SB / GAFF / TIP3P force-field parameter tables for QM/MM environments.

Provides standard partial atomic charges (elementary charge ``e``), formal
residue charges, and Lennard-Jones ``(sigma_ang, eps_kcal_mol)`` parameters
shared by QM/MM partitioning (``qmmm_env``) and MM molecular dynamics
(``mm_md``).
"""

from __future__ import annotations

__all__ = [
    "COVALENT_RADII_ANG",
    "DEFAULT_LJ_BY_Z",
    "BB_CHARGES",
    "RESIDUE_FORMAL_CHARGE",
    "FF14SB_SIDECHAIN_CHARGES",
    "GENERIC_HET_CHARGE_BY_Z",
]

# Standard covalent radii (Angstrom) for bond inference & default link-atom lever ratios.
COVALENT_RADII_ANG: dict[int, float] = {
    1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 11: 1.66, 12: 1.41,
    15: 1.07, 16: 1.05, 17: 1.02, 19: 2.03, 20: 1.76, 25: 1.39, 26: 1.32, 29: 1.32, 30: 1.22,
}

# Standard AMBER ff14SB / GAFF / TIP3P Lennard-Jones parameters:
# atomic number Z -> (sigma_angstrom, epsilon_kcal_per_mol).
DEFAULT_LJ_BY_Z: dict[int, tuple[float, float]] = {
    1:  (2.6495, 0.0157),
    6:  (3.3997, 0.0860),
    7:  (3.2500, 0.1700),
    8:  (3.0665, 0.2104),
    9:  (3.1181, 0.0610),
    11: (2.4393, 0.0874),
    12: (1.4123, 0.8947),
    15: (3.7418, 0.2000),
    16: (3.5636, 0.2500),
    17: (4.4010, 0.1000),
    19: (3.0380, 0.1937),
    20: (3.0524, 0.4598),
    25: (2.6380, 0.0130),
    26: (2.5940, 0.0130),
    29: (2.2000, 0.0130),
    30: (1.9600, 0.0125),
}

# Standard AMBER ff14SB amino-acid backbone partial charges (elementary charge e).
BB_CHARGES: dict[str, float] = {
    "N": -0.4157,
    "H": 0.2719,
    "HN": 0.2719,
    "CA": 0.0337,
    "HA": 0.0823,
    "C": 0.5973,
    "O": -0.5679,
    "OXT": -0.8055,
}

# Formal integer charges for standard biological residues and ions.
RESIDUE_FORMAL_CHARGE: dict[str, float] = {
    "ASP": -1.0, "GLU": -1.0, "LYS": +1.0, "ARG": +1.0, "HIP": +1.0,
    "CYM": -1.0, "TYM": -1.0, "CL": -1.0, "NA": +1.0, "K": +1.0,
    "MG": +2.0, "CA": +2.0, "MN": +2.0, "FE": +2.0, "ZN": +2.0,
    "BCT": -1.0,  # bicarbonate
}

# AMBER ff14SB sidechain charges (representative atom-name charges;
# missing hydrogens are absorbed onto their heavy parent atoms).
FF14SB_SIDECHAIN_CHARGES: dict[str, dict[str, float]] = {
    "ALA": {"CB": -0.1825, "HB1": 0.0603, "HB2": 0.0603, "HB3": 0.0603},
    "GLY": {"CA": -0.0252, "HA2": 0.0698, "HA3": 0.0698},
    "PRO": {"N": -0.2548, "CA": -0.0266, "CB": -0.0070, "CG": 0.0189, "CD": 0.0192},
    "VAL": {"CB": 0.2985, "CG1": -0.3192, "CG2": -0.3192},
    "LEU": {"CB": -0.1102, "CG": 0.3531, "CD1": -0.4121, "CD2": -0.4121},
    "ILE": {"CB": 0.1303, "CG1": -0.0430, "CG2": -0.3204, "CD1": -0.0660},
    "MET": {"CB": 0.0342, "CG": 0.0018, "SD": -0.2737, "CE": -0.0536},
    "SER": {"CB": 0.2117, "OG": -0.6546, "HG": 0.4275},
    "THR": {"CB": 0.3654, "OG1": -0.6761, "HG1": 0.4102, "CG2": -0.2438},
    "CYS": {"CB": -0.1231, "SG": -0.3119, "HG": 0.1933},
    "CYM": {"CB": -0.2413, "SG": -0.8844},
    "ASN": {
        "CB": -0.2041, "CG": 0.7130, "OD1": -0.5931, "ND2": -0.9191,
        "HD21": 0.4196, "HD22": 0.4196,
    },
    "GLN": {
        "CB": -0.0036, "CG": -0.0645, "CD": 0.6951, "OE1": -0.6086,
        "NE2": -0.9407, "HE21": 0.4251, "HE22": 0.4251,
    },
    "ASP": {"CA": 0.0381, "CB": -0.0303, "CG": 0.7994, "OD1": -0.8014, "OD2": -0.8014},
    "ASH": {"CB": -0.0316, "CG": 0.6462, "OD1": -0.5554, "OD2": -0.6376, "HD2": 0.4747},
    "GLU": {
        "CA": 0.0397, "CB": 0.0560, "CG": 0.0136, "CD": 0.8054,
        "OE1": -0.8188, "OE2": -0.8188,
    },
    "GLH": {"CB": -0.0074, "CG": -0.0174, "CD": 0.6801, "OE1": -0.5838, "OE2": -0.6511, "HE2": 0.4641},
    "LYS": {
        "CA": -0.2400, "CB": -0.0094, "CG": 0.0187, "CD": -0.0479, "CE": -0.0143,
        "NZ": -0.3854, "HZ1": 0.3400, "HZ2": 0.3400, "HZ3": 0.3400,
    },
    "ARG": {
        "CA": -0.2637, "CB": -0.0007, "CG": 0.0390, "CD": 0.0486, "NE": -0.5295,
        "HE": 0.3456, "CZ": 0.8076, "NH1": -0.8627, "NH2": -0.8627,
        "HH11": 0.4478, "HH12": 0.4478, "HH21": 0.4478, "HH22": 0.4478,
    },
    "HIS": {
        "CB": -0.0462, "CG": -0.0266, "ND1": -0.3811, "HD1": 0.3649,
        "CE1": 0.2057, "NE2": -0.5727, "CD2": 0.1292,
    },
    "HID": {
        "CB": -0.0462, "CG": -0.0266, "ND1": -0.3811, "HD1": 0.3649,
        "CE1": 0.2057, "NE2": -0.5727, "CD2": 0.1292,
    },
    "HIE": {
        "CB": -0.0581, "CG": 0.1868, "ND1": -0.5432, "CE1": 0.1635,
        "NE2": -0.2795, "HE2": 0.3339, "CD2": -0.2207,
    },
    "HIP": {
        "CB": -0.0414, "CG": -0.0012, "ND1": -0.1513, "HD1": 0.3866,
        "CE1": -0.0170, "NE2": -0.1718, "HE2": 0.3911, "CD2": -0.1141,
    },
    "PHE": {
        "CB": -0.0343, "CG": 0.0118, "CD1": -0.1256, "CD2": -0.1256,
        "CE1": -0.1704, "CE2": -0.1704, "CZ": -0.1072,
    },
    "TYR": {
        "CB": -0.0152, "CG": -0.0011, "CD1": -0.1906, "CD2": -0.1906,
        "CE1": -0.2341, "CE2": -0.2341, "CZ": 0.3226, "OH": -0.5579, "HH": 0.3992,
    },
    "TYM": {
        "CB": -0.0152, "CG": -0.0500, "CD1": -0.2200, "CD2": -0.2200,
        "CE1": -0.2800, "CE2": -0.2800, "CZ": 0.4800, "OH": -0.8200,
    },
    "TRP": {
        "CB": -0.0050, "CG": -0.1415, "CD1": -0.1638, "NE1": -0.3418, "HE1": 0.3412,
        "CE2": 0.1380, "CD2": 0.1243, "CE3": -0.2387, "CZ3": -0.1972,
        "CH2": -0.1134, "CZ2": -0.2601,
    },
    "HOH": {"O": -0.8340, "OW": -0.8340, "H1": 0.4170, "H2": 0.4170, "HW1": 0.4170, "HW2": 0.4170},
    "WAT": {"O": -0.8340, "OW": -0.8340, "H1": 0.4170, "H2": 0.4170, "HW1": 0.4170, "HW2": 0.4170},
    "BCT": {"C": 0.80, "O1": -0.75, "O2": -0.75, "O3": -0.30},
}

# Electronegativity-based united-atom partial charges for unparameterized heterogens.
GENERIC_HET_CHARGE_BY_Z: dict[int, float] = {
    1: 0.12, 6: 0.04, 7: -0.35, 8: -0.45, 12: 1.20, 15: 0.90, 16: -0.20, 17: -1.0,
    19: 1.0, 11: 1.0, 20: 2.0, 25: 2.0, 26: 2.0, 30: 2.0,
}
