"""Parser for LIO namelist files (&lio / &lionml), CLI flags, and .xyz coordinates."""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from pathlib import Path
import re
from typing import Any

import numpy as np

from .constants import BOHR, SYMBOL_TO_Z


@dataclass
class LioConfig:
    """Runtime configuration matching LIO defaults (init_lio.f90, converger_data.f90)."""

    # System & theory
    natom: int = 0
    nsol: int = 0
    charge: int = 0
    open_shell: bool = False  # namelist keyword: 'open'
    nunp: int = 0
    iexch: int = 9
    omega_rs: float = 0.0   # Range-separation parameter omega (Bohr^-1); e.g. 0.40 for LC-wPBE, 0.33 for CAM-PBE
    hf_alpha: float = 0.0   # Global exact HF exchange fraction (e.g. 0.25 for PBE0, 0.19 for CAM-PBE)
    hf_beta: float = 0.0    # Long-range erf(omega*r)/r exact HF exchange fraction (e.g. 1.0 for LC-wPBE)
    hubbard_u_ev: dict[int, float] | None = None   # Dudarev DFT+U_eff (eV) keyed by atomic number Z (e.g. {25: 3.5})
    hubbard_l: int = 2                             # Angular momentum shell for Hubbard U (default 2 = d-orbitals)
    bs_spin_atoms: dict[int, float] | None = None  # Broken-symmetry UKS spin seeds {atom_idx: +up / -down}
    bs_seed_strength_ha: float = 0.30              # Local Lowdin Zeeman seed strength (Ha) on iter 0
    pcm_enable: bool = False                       # Smooth SWIG C-PCM / COSMO continuum solvation
    pcm_eps: float = 78.355                        # Static dielectric constant (78.355=water, ~4-10=protein)
    pcm_eps_opt: float = 1.778                     # Optical dielectric constant (n^2) for non-eq TD-DFT
    pcm_lebedev_n: int = 116                       # Lebedev points per atomic cavity sphere (50/116/194)
    pcm_radii_scale: float = 1.20                  # vdW cavity radius scaling factor
    pcm_cosmo_x: float = 0.0                       # Scaling shift x in f(eps)=(eps-1)/(eps+x) (0=C-PCM, 0.5=COSMO)
    use_libxc: bool = False
    ex_functional_id: int = 0
    ec_functional_id: int = 0

    # Basis & integral cutoffs
    basis_set: str = "DZVP"
    fitting_set: str = "DZVP Coulomb Fitting"
    int_basis: bool = True
    norm: bool = True
    spherical: bool = False                        # Pure spherical harmonics (5d/7f) vs Cartesian (6d/10f)
    s_eval_cut: float = 1.0e-6                     # Canonical orthogonalizer overlap eigenvalue cutoff for diffuse bases
    rmax: float = 16.0
    rmaxs: float = 5.0
    igrid: int = 2
    igrid2: int = 2
    exact_xc_grid_grad: bool = False               # Exact JGP + grid-origin shift + Becke dw/dR forces & FP64 final XC

    # Guess & Restart
    initial_guess: int = 0
    vcinp: bool = False
    frestartin: str = "restart.in"
    frestart: str = "restart.out"
    restart_freq: int = 0
    rst_dens: int = 0

    # SCF & Convergence acceleration
    nmax: int = 100
    told: float = 1.0e-6
    etold: float = 1.0e-1
    conver_method: int = 2
    diis: bool = True
    ndiis: int = 15
    gold: float = 10.0
    damping_factor: float = 10.0
    hybrid_converg: bool = False
    good_cut: float = 1.0e-3
    diis_bias: float = 1.05
    ediis_start: float = 1.0e-20
    diis_start: float = 1.0e-2
    bdiis_start: float = 1.0e-3
    level_shift: bool = False
    lvl_shift_en: float = 0.25
    lvl_shift_cut: float = 0.005
    rho_ls: int = 0

    # Grid partition & GPU options
    energy_all_iterations: bool = False
    assign_all_functions: bool = False
    remove_zero_weights: bool = True
    max_function_exponent: int = 10
    free_global_memory: float = 0.0
    sphere_radius: float = 0.6
    little_cube_size: float = 8.0
    min_points_per_cube: int = 1
    gpu_level: int = 4

    # Properties & I/O
    verbose: int = 3
    style: bool = False
    timers: int = 0
    writexyz: bool = False
    writeforces: bool = False
    dipole: bool = False
    mulliken: bool = False
    lowdin: bool = False
    becke: bool = False
    fukui: bool = False
    print_coeffs: bool = False
    dftd3: bool = False
    ecpmode: bool = False
    timedep: int = 0

    # TD-DFT & External Fields
    ntdstep: int = 0
    tdstep: float = 0.002
    propagator: int = 1
    nbch: int = 10
    tdrestart: bool = False
    td_do_pop: int = 0
    td_eu_step: int = 0
    td_rho_purify: int = 0
    field: bool = False
    a0: float = 1000.0
    epsilon: float = 1.0
    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0
    nfields_iso: int = 0
    nfields_aniso: int = 0
    field_iso_file: str = "field.in"
    field_aniso_file: str = "fieldaniso.in"

    # Fock Bias Potentials (`fockbias_subs.f90`)
    fockbias_is_active: bool = False
    fockbias_is_shaped: bool = False
    fockbias_timeamp0: float = 0.0
    fockbias_timegrow: float = 0.0
    fockbias_timefall: float = 0.0
    fockbias_readfile: str = "atombias.in"

    # Movie & CubeGen (`movieprint.f90`, `cubegen.f90`)
    movie_nfreq: int = 0
    cubegen_only: bool = False
    cube_res: int = 40
    cube_dens: bool = False
    cube_dens_file: str = "dens.cube"

    # Effective Core Potentials (`ECP_mod.f90`)
    tipeecp: str = "NOT-DEFINED"
    ecptypes: int = 0
    zlistecp: str = ""
    cutecp: bool = True
    cut2_0: float = 35.0
    cut3_0: float = 45.0
    ecp_full_range_int: bool = False
    verbose_ecp: int = 0
    fulltimer_ecp: bool = False

    # Tight-Binding DFT & Driven Liouville-von Neumann (`tbdft_data.f90`)
    tbdft_calc: int = 0
    mtb: int = 0
    n_biastb: int = 0
    alfatb: float = 0.0
    betatb: float = 0.0
    gammatb: float = 0.0
    start_tdtb: int = 0
    end_tdtb: int = 0
    driving_ratetb: float = 0.0
    tb_q_tot: int = 0
    tb_charge_ref: float = 0.0
    tb_q_told: float = 1.0e-4

    # Constrained DFT (`{CDFT} ... {END}` block in input file)
    input_file_path: str = ""
    has_cdft: bool = False

    # Bookkeeping
    lionml_found: bool = False
    extra_options: dict[str, Any] = dc_field(default_factory=dict)

    def parse_zlist_ecp(self) -> list[int]:
        if not self.zlistecp:
            return []
        toks = [t for t in str(self.zlistecp).replace(",", " ").split() if t]
        vals = [int(float(t)) for t in toks]
        return vals[: self.ecptypes] if self.ecptypes > 0 else vals

    def reconcile(self) -> None:
        """Apply LIO's converger_options_check rules (converger_commons.f90:18-54)."""
        self.damping_factor = self.gold
        if self.conver_method == 2:
            if self.hybrid_converg:
                self.conver_method = 3
            elif self.diis:
                self.conver_method = 2
            else:
                self.conver_method = 1
        if self.rho_ls > 1 and self.conver_method != 1:
            self.hybrid_converg = False
            self.diis = False
            self.conver_method = 1
        if self.conver_method in (4, 5):
            self.energy_all_iterations = True


@dataclass
class SystemGeometry:
    """QM and MM coordinates in Bohr, centered at the QM geometric centroid."""

    iz: np.ndarray          # shape (natom,), int32 effective atomic numbers (Z - Zcore if ECP)
    rqm: np.ndarray         # shape (natom, 3), float64 QM coords in Bohr (recentered)
    rmm: np.ndarray         # shape (nsol, 3), float64 MM coords in Bohr (recentered)
    pc_mm: np.ndarray       # shape (nsol,), float64 MM partial charges in a.u.
    geom_center: np.ndarray # shape (3,), float64 original QM centroid in Bohr
    iz_orig: np.ndarray | None = None  # shape (natom,), int32 original nuclear Z before ECP core removal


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
