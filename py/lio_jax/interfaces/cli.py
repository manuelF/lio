"""Drop-in CLI compatible with `liosolo` flags, timers, and `test/tests_engine/*.py` output checks."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

import jax

from lio_jax.core.basis import load_basis_sets
from lio_jax.core.config import LioConfig
from lio_jax.core.symmetry import pack_lower_density
from lio_jax.core.timers import HierarchicalTimer
from lio_jax.dynamics.tddft import run_tddft
from lio_jax.forces import build_energy_weighted_density, compute_all_forces, write_forces_file
from lio_jax.interfaces.cubegen import MovieWriter, write_density_cube
from lio_jax.interfaces.input_parser import read_namelist_file, read_xyz_coords
from lio_jax.interfaces.restart import read_restart
from lio_jax.properties import (
    compute_dipole_moment,
    compute_fukui_indices,
    compute_mulliken_charges,
    write_dipole_file,
    write_fukui_file,
    write_mulliken_files,
)
from lio_jax.scf import SCFStepLog, get_electron_counts, run_scf

__all__ = [
    "main",
]


def _fmt_f12_6(val: float) -> str:
    """Format floating-point value identically to Fortran `(F12.6)` (asterisks on width overflow)."""
    s = f"{val:12.6f}"
    return "************" if len(s) > 12 else s


def _fmt_f13_6(val: float) -> str:
    """Format floating-point value identically to Fortran `(F13.6)`."""
    s = f"{val:13.6f}"
    return "*************" if len(s) > 13 else s


def _fmt_bool(val: bool) -> str:
    return "T" if val else "F"


def _parse_liosolo_argv(argv: list[str]) -> tuple[LioConfig, str, str]:
    """Parse CLI arguments in exact `liosolo.f90:21-47` order (namelist overrides CLI)."""
    cfg = LioConfig()
    inpfile = ""
    inpcoords = ""

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "-i" and i + 1 < len(argv):
            inpfile = argv[i + 1]
            i += 2
        elif arg == "-c" and i + 1 < len(argv):
            inpcoords = argv[i + 1]
            i += 2
        elif arg == "-b" and i + 1 < len(argv):
            cfg.basis_set = argv[i + 1]
            cfg.int_basis = False
            i += 2
        elif arg == "-bs" and i + 1 < len(argv):
            cfg.basis_set = argv[i + 1]
            i += 2
        elif arg == "-fs" and i + 1 < len(argv):
            cfg.fitting_set = argv[i + 1]
            i += 2
        elif arg == "-ib":
            cfg.int_basis = True
            i += 1
        elif arg == "-v":
            cfg.verbose = 4
            i += 1
        else:
            i += 1

    if not inpfile:
        raise SystemExit("Usage: liosolo-jax -i <input.in> -c <coords.xyz> [-b <basis>] [-v]")

    cfg.writexyz = False
    cfg = read_namelist_file(inpfile, cfg)
    if not inpcoords:
        inpcoords = "qm.xyz"
    return cfg, inpfile, inpcoords


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    cfg, _, inpcoords = _parse_liosolo_argv(args)

    workdir = Path.cwd()
    geom = read_xyz_coords(inpcoords, natom=cfg.natom, nsol=cfg.nsol)
    iz_for_basis = geom.iz_orig if geom.iz_orig is not None else geom.iz
    ao_basis, aux_basis = load_basis_sets(
        iz_for_basis,
        basis_set=cfg.basis_set,
        fitting_set=cfg.fitting_set,
        int_basis=cfg.int_basis,
        normalize=cfg.norm,
        workdir=workdir,
    )

    ecp_data = None
    if cfg.ecpmode:
        from lio_jax.env.ecp import load_ecp_data

        ecp_data = load_ecp_data(
            cfg.tipeecp,
            cfg.parse_zlist_ecp(),
            iz_for_basis,
            workdir=workdir,
        )
        geom.iz = ecp_data.iz_eff

    nco, nco_b = get_electron_counts(geom.iz, cfg.charge, cfg.nunp, cfg.open_shell)

    devs = jax.devices()
    n_gpu = sum(1 for d in devs if d.platform == "gpu")

    print("WELCOME TO LIO")
    print(datetime.now().strftime("%a %b %d %H:%M:%S %Y"))
    print(f"  Using 1 CPU Threads and {n_gpu} GPU Threads. (JAX {jax.__version__})")
    print(f"  QM atoms: {cfg.natom} - MM atoms: {cfg.nsol}")
    ns0, np0, nd0 = ao_basis.nshell_by_l
    print(
        f"  Total number of basis: {ao_basis.num_functions} "
        f"(s: {ns0} p: {np0 // 3} d: {nd0 // 6})"
    )
    if cfg.open_shell:
        print(f"  Open shell calculation - Occupied MO(UP): {nco} - Occupied MO(DOWN): {nco_b}")
    else:
        print(f"  Closed shell calculation - Occupied MO: {nco}")

    nsd, npd, ndd = aux_basis.nshell_by_l
    print("AINT initialisation.")
    print(
        f"  Density basis - s: {nsd} p: {npd // 3} d: {ndd // 6} - "
        f"Total (w/contractions): {aux_basis.num_functions}"
    )
    if not cfg.lionml_found:
        print("Namelist &lionml not found.")
    print()

    if cfg.verbose > 2:
        print("LIO input variables")
        print(" ! -- General and theory level: -- !")
        print(
            f"  Natom = {cfg.natom:5d}, Nsol = {cfg.nsol:8d}, charge = {cfg.charge:5d}, "
            f"Nunp = {cfg.nunp:5d}, open =  {_fmt_bool(cfg.open_shell)},"
        )
        print(
            f"  basis_set = {cfg.basis_set:<24s} fitting_set = {cfg.fitting_set:<24s},"
        )
        print(
            f"  int_basis =  {_fmt_bool(cfg.int_basis)}, nMax = {cfg.nmax:5d}, "
            f"Told = {cfg.told:.2E}, Etold = {cfg.etold:.2E},"
        )
        print(
            f"  IExch = {cfg.iexch:3d}, rMax = {cfg.rmax:12.6f}, rMaxS = {cfg.rmaxs:12.6f}, "
            f"IGrid = {cfg.igrid:2d}, IGrid2 = {cfg.igrid2:2d}"
        )
        print(" ! -- Input and output options: -- !")
        print(
            f"  verbose = {cfg.verbose:3d}, style =  {_fmt_bool(cfg.style)}, timers = {cfg.timers:3d}"
        )
        print(
            f"  VCInp =  {_fmt_bool(cfg.vcinp)}, FRestartIn = {cfg.frestartin:<20s}, "
            f"restart_freq = {cfg.restart_freq:5d}, FRestart = {cfg.frestart:<20s}"
        )
        print()
        print("LIO initialisation.")
        print()

    if cfg.verbose >= 2:
        print("Starting SCF cycles.")
        print("  Convergence criteria are: ")
        print(
            f"  {cfg.told:.2E} in Rho mean squared difference, "
            f"{cfg.etold:.2E} Eh in energy differences."
        )

    def _on_step(log: SCFStepLog) -> None:
        if cfg.verbose > 3 and log.diis_max_a is not None and log.diis_avg_a is not None:
            print(
                f"  Max Alpha DIIS error: {log.diis_max_a:14.7E} | "
                f"Average error: {log.diis_avg_a:14.7E}"
            )
            if cfg.open_shell and log.diis_max_b is not None and log.diis_avg_b is not None:
                print(
                    f"  Max Beta  DIIS error: {log.diis_max_b:14.7E} | "
                    f"Average error: {log.diis_avg_b:14.7E}"
                )
        if cfg.verbose >= 2:
            print(
                f"  Step = {log.step:4d} |Energy = {_fmt_f13_6(log.energy_iter)} Eh |"
                f"ΔRho = {log.rho_diff:9.2E} -ΔEnergy = {log.e_diff:9.2E}"
            )
            if log.iter_timing is not None:
                print(log.iter_timing.format_iter_line())
        sys.stdout.flush()

    def _on_ls_switch(old_nmax: int) -> None:
        print(f"  No convergence achieved in {old_nmax:6d} iterations. Attepting linear search.")
        sys.stdout.flush()

    timer = HierarchicalTimer(level=cfg.timers)
    timer.start("Total")
    movie_writer = MovieWriter(workdir=workdir, movie_nfreq=cfg.movie_nfreq)

    v_ecp_packed = None
    if cfg.ecpmode and ecp_data is not None:
        from lio_jax.env.ecp import compute_ecp_integrals

        timer.start("ECP_full")
        v_ecp_packed = compute_ecp_integrals(
            ecp_data,
            ao_basis,
            geom.rqm,
            cutecp=cfg.cutecp,
            cut2_0=cfg.cut2_0,
            cut3_0=cfg.cut3_0,
            full_range=cfg.ecp_full_range_int,
            normalize=cfg.norm,
        )
        timer.pause("ECP_full")

    # Mode A: Standalone Cube Generation (`cubegen_only = T`, `liomain.f90:81-82`)
    if cfg.cubegen_only:
        rst_path = Path(cfg.frestartin.strip())
        if not rst_path.is_absolute():
            rst_path = workdir / rst_path
        pa_np, pb_np = read_restart(
            rst_path,
            m=ao_basis.num_functions,
            nco=nco,
            nunp=cfg.nunp,
            open_shell=cfg.open_shell,
            indexii=ao_basis.indexii,
            rst_dens=cfg.rst_dens,
        )
        p_packed_cube = (
            pack_lower_density(pa_np)
            if pb_np is None
            else (pack_lower_density(pa_np) + pack_lower_density(pb_np))
        )
        if cfg.cube_dens:
            cube_out = Path(cfg.cube_dens_file.strip())
            if not cube_out.is_absolute():
                cube_out = workdir / cube_out
            write_density_cube(cube_out, ao_basis, geom.iz, geom.rqm, p_packed_cube, cube_res=cfg.cube_res)
        timer.pause("Total")
        if cfg.timers >= 1:
            s_txt = timer.format_summary()
            if s_txt:
                print(s_txt)
        return 0

    # Mode B: TD-DFT from `tdrestart = T` without ground-state SCF (`16_AoD_test`, `liomain.f90:86`)
    if cfg.timedep > 0 and cfg.tdrestart:
        td_res = run_tddft(
            cfg, geom, ao_basis, aux_basis, workdir=workdir,
            scf_result=None, movie_writer=movie_writer, timer=timer,
        )
        timer.pause("Total")
        if cfg.verbose >= 3 and not cfg.style:
            print("Final Energy Contributions in A.U.")
            print(f"  Total energy = {_fmt_f12_6(td_res.total_energy)}")
            print(f"  One electron = {_fmt_f12_6(td_res.e_one_electron)}")
            print(f"  Coulomb      = {_fmt_f12_6(td_res.e_coulomb)}")
            print(f"  Nuclear      = {_fmt_f12_6(td_res.e_nuclear)}")
            print(f"  Exch. Corr.  = {_fmt_f12_6(td_res.e_xc)}")
            print(f"  Exact. Exc.  = {_fmt_f12_6(0.0)}")
            if cfg.nsol > 0:
                print(f"  QM-MM nuc.   = {_fmt_f12_6(td_res.e_qmmm_nuc)}")
                print(f"  QM-MM elec.  = {_fmt_f12_6(td_res.e_qmmm_elec)}")
            print()
        if cfg.timers >= 1:
            s_txt = timer.format_summary()
            if s_txt:
                print(s_txt)
        return 0

    # Mode C: Ground-state SCF / CDFT / TBDFT (optionally followed by properties, forces, and/or TD-DFT)
    bcache_cdft = None
    if cfg.tbdft_calc > 0:
        from lio_jax.dynamics.tbdft import run_tbdft_scf

        result = run_tbdft_scf(
            cfg,
            geom,
            ao_basis,
            aux_basis,
            workdir=workdir,
            v_ecp_packed=v_ecp_packed,
            timer=timer,
            step_callback=_on_step,
        )
    elif cfg.has_cdft:
        from lio_jax.env.cdft import run_cdft

        result, bcache_cdft = run_cdft(
            cfg,
            geom,
            ao_basis,
            aux_basis,
            workdir=workdir,
            v_ecp_packed=v_ecp_packed,
            timer=timer,
            step_callback=_on_step,
            ls_switch_callback=_on_ls_switch,
        )
    else:
        result = run_scf(
            cfg,
            geom,
            ao_basis,
            aux_basis,
            workdir=workdir,
            v_ecp_packed=v_ecp_packed,
            timer=timer,
            step_callback=_on_step,
            ls_switch_callback=_on_ls_switch,
            movie_writer=movie_writer,
        )

    rho_tot_np = result.rho_a if result.rho_b is None else (result.rho_a + result.rho_b)
    nco, nco_b = get_electron_counts(geom.iz, cfg.charge, cfg.nunp, cfg.open_shell)
    n_elec = 2 * nco if not cfg.open_shell else (nco + nco_b)

    if cfg.dipole:
        dip_vec, dip_abs = compute_dipole_moment(
            ao_basis,
            geom.iz,
            geom.rqm,
            rho_tot_np,
            n_elec=n_elec,
            pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
            normalize=cfg.norm,
        )
        write_dipole_file(workdir / "dipole_moment", dip_vec, dip_abs)

    if cfg.mulliken and result.s_mat is not None:
        timer.start("Population Analysis")
        timer.start("Mulliken")
        mull_q, mull_spin = compute_mulliken_charges(
            ao_basis, geom.iz, result.s_mat, result.rho_a, result.rho_b
        )
        write_mulliken_files(workdir, geom.iz, mull_q, mull_spin)
        timer.pause("Mulliken")
        timer.pause("Population Analysis")

    if cfg.becke:
        from lio_jax.env.cdft import (
            build_becke_grid_cache,
            compute_becke_populations,
            write_becke_files,
        )

        timer.start("Population Analysis")
        timer.start("Becke")
        if bcache_cdft is None:
            grps = result.dft_groups_final if result.dft_groups_final is not None else result.dft_groups_scf
            assert grps is not None
            bcache_cdft = build_becke_grid_cache(grps, ao_basis, geom.iz, geom.rqm, normalize=cfg.norm)
        becke_q, becke_spin = compute_becke_populations(
            bcache_cdft, geom.iz, result.rho_a, result.rho_b, n_elec=n_elec
        )
        write_becke_files(workdir, geom.iz, becke_q, becke_spin)
        timer.pause("Becke")
        timer.pause("Population Analysis")

    if cfg.fukui and result.s_mat is not None:
        timer.start("Fukui")
        fn, fp, fr, soft = compute_fukui_indices(
            ao_basis,
            geom.iz,
            result.s_mat,
            result.eorbs_a,
            result.mo_a,
            nco=nco,
            open_shell=cfg.open_shell,
            eorbs_b=result.eorbs_b,
            mo_b=result.mo_b,
            nco_b=nco_b,
        )
        write_fukui_file(workdir / "fukui", geom.iz, fn, fp, fr, soft)
        timer.pause("Fukui")

    if cfg.writeforces and result.coulomb is not None and result.xc_cache_final is not None:
        w_en = build_energy_weighted_density(
            result.eorbs_a,
            result.mo_a,
            nco=nco,
            open_shell=cfg.open_shell,
            eorbs_b=result.eorbs_b,
            mo_b=result.mo_b,
            nco_b=nco_b,
        )
        dxyzqm, dxyzcl = compute_all_forces(
            ao_basis,
            aux_basis,
            result.coulomb,
            result.xc_cache_final,
            geom.iz,
            geom.rqm,
            result.rho_a,
            result.rho_b,
            w_en,
            rmm=geom.rmm if cfg.nsol > 0 else None,
            pc_mm=geom.pc_mm if cfg.nsol > 0 else None,
            rmax=cfg.rmax,
            normalize=cfg.norm,
            ecp_data=ecp_data,
            cutecp=cfg.cutecp,
            cut2_0=cfg.cut2_0,
            cut3_0=cfg.cut3_0,
            ecp_full_range=cfg.ecp_full_range_int,
            dftd3=cfg.dftd3,
            iz_orig=geom.iz_orig,
            hubbard_u_spec=result.hubbard_u_spec,
            pcm_cavity=result.pcm_cavity,
            pcm_charges=result.pcm_charges,
            dft_groups_final=result.dft_groups_final,
            exact_xc_grid_grad=cfg.exact_xc_grid_grad,
            exch_full_fit=result.exch_full_fit,
            timer=timer,
        )
        write_forces_file(workdir / "forces", dxyzqm, dxyzcl if cfg.nsol > 0 else None)

    td_after_scf = None
    if cfg.timedep > 0:
        if cfg.tbdft_calc > 0:
            from lio_jax.dynamics.tbdft import run_tbdft_td

            td_after_scf = run_tbdft_td(
                cfg, geom, ao_basis, aux_basis, workdir=workdir,
                scf_result=result, v_ecp_packed=v_ecp_packed,
                movie_writer=movie_writer, timer=timer,
            )
        else:
            td_after_scf = run_tddft(
                cfg, geom, ao_basis, aux_basis, workdir=workdir,
                scf_result=result, movie_writer=movie_writer, timer=timer,
            )

    timer.pause("Total")

    if result.converged:
        print(
            f"  Convergence achieved in {result.n_iterations:6d} iterations. "
            f"Final energy {result.final_scf_energy:14.7f} A.U."
        )
    else:
        print(
            f"  No convergence achieved in {result.n_iterations:6d} iterations. "
            f"Final energy {result.final_scf_energy:14.7f} A.U."
        )
    print()

    if cfg.verbose >= 3 and not cfg.style:
        print("Final Energy Contributions in A.U.")
        print(f"  Total energy = {_fmt_f12_6(result.total_energy)}")
        print(f"  One electron = {_fmt_f12_6(result.e_one_electron)}")
        print(f"  Coulomb      = {_fmt_f12_6(result.e_coulomb)}")
        print(f"  Nuclear      = {_fmt_f12_6(result.e_nuclear)}")
        print(f"  Exch. Corr.  = {_fmt_f12_6(result.e_xc)}")
        print(f"  Exact. Exc.  = {_fmt_f12_6(0.0)}")
        if cfg.nsol > 0:
            print(f"  QM-MM nuc.   = {_fmt_f12_6(result.e_qmmm_nuc)}")
            print(f"  QM-MM elec.  = {_fmt_f12_6(result.e_qmmm_elec)}")
        if cfg.ecpmode:
            print(f"  ECP energy   = {_fmt_f12_6(result.e_ecp)}")
        if abs(result.e_dftd3) > 0.0:
            print(f"  DFTD3 Energy = {_fmt_f12_6(result.e_dftd3)}")
        print()

    if td_after_scf is not None and cfg.verbose >= 3 and not cfg.style:
        print("Final Energy Contributions in A.U.")
        print(f"  Total energy = {_fmt_f12_6(td_after_scf.total_energy)}")
        print(f"  One electron = {_fmt_f12_6(td_after_scf.e_one_electron)}")
        print(f"  Coulomb      = {_fmt_f12_6(td_after_scf.e_coulomb)}")
        print(f"  Nuclear      = {_fmt_f12_6(td_after_scf.e_nuclear)}")
        print(f"  Exch. Corr.  = {_fmt_f12_6(td_after_scf.e_xc)}")
        print(f"  Exact. Exc.  = {_fmt_f12_6(0.0)}")
        if cfg.nsol > 0:
            print(f"  QM-MM nuc.   = {_fmt_f12_6(td_after_scf.e_qmmm_nuc)}")
            print(f"  QM-MM elec.  = {_fmt_f12_6(td_after_scf.e_qmmm_elec)}")
        print()

    if cfg.timers >= 1:
        summary_txt = timer.format_summary()
        if summary_txt:
            print(summary_txt)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
