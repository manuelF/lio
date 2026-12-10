"""Core configuration and molecular geometry data models for LIO-JAX.

All spatial coordinates in `SystemGeometry` are stored in atomic units (Bohr),
energies and convergence thresholds in `LioConfig` are in Hartree, and charges
are in elementary charge units (e).
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dc_field

import numpy as np

__all__ = [
    "LioConfig",
    "SystemGeometry",
]


@dataclass
class LioConfig:
    """Runtime simulation configuration matching LIO Fortran defaults.

    Covers electronic structure theory (DFT/hybrid/RS-DFT/DFT+U/ECP/PCM),
    basis & integral screening thresholds, SCF converger parameters,
    real-time TD-DFT / Ehrenfest propagation, TB-DFT, and Constrained DFT.
    """

    # System & theory
    natom: int = 0
    nsol: int = 0
    charge: int = 0
    open_shell: bool = False  # namelist keyword: 'open'
    nunp: int = 0
    iexch: int = 9
    omega_rs: float = 0.0   # Range-separation parameter omega (Bohr^-1)
    hf_alpha: float = 0.0   # Global exact HF exchange fraction (e.g. 0.25 for PBE0)
    hf_beta: float = 0.0    # Long-range erf(omega*r)/r exact HF exchange fraction
    hubbard_u_ev: dict[int, float] | None = None   # Dudarev DFT+U_eff (eV) keyed by Z
    hubbard_l: int = 2                             # Angular momentum shell for Hubbard U
    bs_spin_atoms: dict[int, float] | None = None  # Broken-symmetry UKS spin seeds {atom: +-1}
    bs_seed_strength_ha: float = 0.30              # Local Lowdin Zeeman seed strength (Ha)
    pcm_enable: bool = False                       # Smooth SWIG C-PCM / COSMO solvation
    pcm_eps: float = 78.355                        # Static dielectric constant
    pcm_eps_opt: float = 1.778                     # Optical dielectric constant (n^2)
    pcm_lebedev_n: int = 116                       # Lebedev points per atomic cavity sphere
    pcm_radii_scale: float = 1.20                  # vdW cavity radius scaling factor
    pcm_cosmo_x: float = 0.0                       # Scaling shift x in f(eps)=(eps-1)/(eps+x)
    use_libxc: bool = False
    ex_functional_id: int = 0
    ec_functional_id: int = 0

    # Basis & integral cutoffs
    basis_set: str = "DZVP"
    fitting_set: str = "DZVP Coulomb Fitting"
    int_basis: bool = True
    norm: bool = True
    spherical: bool = False                        # Pure spherical (5d/7f) vs Cartesian (6d/10f)
    s_eval_cut: float = 1.0e-6                     # Canonical orthogonalizer eigenvalue cutoff
    rmax: float = 16.0
    rmaxs: float = 5.0
    igrid: int = 2
    igrid2: int = 2
    exact_xc_grid_grad: bool = False               # Exact JGP + grid-shift + Becke dw/dR forces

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
    extra_options: dict[str, bool | int | float | str] = dc_field(default_factory=dict)

    def parse_zlist_ecp(self) -> list[int]:
        """Parses the `zlistecp` namelist string into atomic numbers.

        Returns:
          List of integer atomic numbers `Z` assigned Effective Core Potentials.
        """
        if not self.zlistecp:
            return []
        toks = [t for t in str(self.zlistecp).replace(",", " ").split() if t]
        vals = [int(float(t)) for t in toks]
        return vals[: self.ecptypes] if self.ecptypes > 0 else vals

    def reconcile(self) -> None:
        """Applies LIO's `converger_options_check` consistency rules in place."""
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
    """QM and MM molecular coordinates in Bohr, centered at the QM centroid.

    Attributes:
      iz: Effective nuclear charges of shape `(natom,)`, dtype `int32`
        (`Z - Z_core` when ECPs are active).
      rqm: Recentered QM Cartesian coordinates of shape `(natom, 3)`, dtype
        `float64`, in Bohr.
      rmm: Recentered MM point-charge coordinates of shape `(nsol, 3)`, dtype
        `float64`, in Bohr.
      pc_mm: MM partial charges of shape `(nsol,)`, dtype `float64`, in
        elementary charge units.
      geom_center: Original QM centroid subtracted during recentering, shape
        `(3,)`, dtype `float64`, in Bohr.
      iz_orig: Optional unmodified nuclear atomic numbers of shape `(natom,)`,
        dtype `int32`, preserved prior to ECP core subtraction.
    """

    iz: np.ndarray
    rqm: np.ndarray
    rmm: np.ndarray
    pc_mm: np.ndarray
    geom_center: np.ndarray
    iz_orig: np.ndarray | None = None
