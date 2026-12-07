!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
!%% LIO_AMBER_SHIM.F90 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
! Drop-in Fortran ABI shim (`liblio-g2g.so`) for AMBER `sander`'s native       !
! `qm2_extern_lio_module.F90`, forwarding calls via `iso_c_binding` to the     !
! persistent `lio_jax.amber_server` GPU worker (`lio_jax_ipc.c`).              !
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!

module lio_jax_ipc_iface
   use iso_c_binding, only: c_char, c_double, c_int32_t, c_null_char
   implicit none

   interface
      subroutine c_lio_jax_init_amber( &
         natom, iz, nclatom, charge, basis, fcoord, fmulliken, &
         frestart, frestartin, verbose, open_shell, nmax, nunp, &
         vcinp, gold, told, rmax, rmaxs, writexyz, diis, ndiis, iexch, &
         igrid, igrid2, timedep, tdstep, ntdstep, field, a0, epsilon, &
         fx, fy, fz, nbch, propagator, writedens, tdrestart) &
         bind(C, name="c_lio_jax_init_amber")
         import :: c_char, c_double, c_int32_t
         integer(c_int32_t), value, intent(in) :: natom, nclatom, charge
         integer(c_int32_t), intent(in)        :: iz(*)
         character(kind=c_char), intent(in)    :: basis(*), fcoord(*), fmulliken(*)
         character(kind=c_char), intent(in)    :: frestart(*), frestartin(*)
         integer(c_int32_t), value, intent(in) :: verbose, open_shell, nmax, nunp, vcinp
         real(c_double), value, intent(in)     :: gold, told, rmax, rmaxs
         integer(c_int32_t), value, intent(in) :: writexyz, diis, ndiis, iexch
         integer(c_int32_t), value, intent(in) :: igrid, igrid2, timedep
         real(c_double), value, intent(in)     :: tdstep
         integer(c_int32_t), value, intent(in) :: ntdstep, field
         real(c_double), value, intent(in)     :: a0, epsilon, fx, fy, fz
         integer(c_int32_t), value, intent(in) :: nbch, propagator, writedens, tdrestart
      end subroutine c_lio_jax_init_amber

      subroutine c_lio_jax_scf_in(energy_out, qmcoords, clcoords, nsolin, dipxyz_out) &
         bind(C, name="c_lio_jax_scf_in")
         import :: c_double, c_int32_t
         real(c_double), intent(out)           :: energy_out
         real(c_double), intent(in)            :: qmcoords(*), clcoords(*)
         integer(c_int32_t), value, intent(in) :: nsolin
         real(c_double), intent(out)           :: dipxyz_out(3)
      end subroutine c_lio_jax_scf_in

      subroutine c_lio_jax_qm_forces(dxyzqm) bind(C, name="c_lio_jax_qm_forces")
         import :: c_double
         real(c_double), intent(out) :: dxyzqm(*)
      end subroutine c_lio_jax_qm_forces

      subroutine c_lio_jax_mm_forces(dxyzcl) bind(C, name="c_lio_jax_mm_forces")
         import :: c_double
         real(c_double), intent(out) :: dxyzcl(*)
      end subroutine c_lio_jax_mm_forces

      subroutine c_lio_jax_finalize() bind(C, name="c_lio_jax_finalize")
      end subroutine c_lio_jax_finalize
   end interface

contains

   pure integer(c_int32_t) function f2c_bool(flag)
      logical, intent(in) :: flag
      if (flag) then
         f2c_bool = 1_c_int32_t
      else
         f2c_bool = 0_c_int32_t
      end if
   end function f2c_bool

end module lio_jax_ipc_iface


! Exact 45-argument AMBER signature matching qm2_extern_lio_module.F90:107-118
subroutine init_lio_amber(natomin, Izin, nclatom, charge_i, basis_i, output_i, &
                          fcoord_i, fmulliken_i, frestart_i, frestartin_i,     &
                          verbose_i, OPEN_i, NMAX_i, NUNP_i, VCINP_i, GOLD_i,  &
                          told_i, rmax_i, rmaxs_i, predcoef_i, idip_i,         &
                          writexyz_i, intsoldouble_i, DIIS_i, ndiis_i,         &
                          dgtrig_i, Iexch_i, integ_i, DENS_i, IGRID_i,         &
                          IGRID2_i, timedep_i, tdstep_i, ntdstep_i, field_i,   &
                          exter_i, a0_i, epsilon_i, Fx_i, Fy_i, Fz_i, NBCH_i,  &
                          propagator_i, writedens_i, tdrestart_i)
   use iso_c_binding, only: c_double, c_int32_t, c_null_char
   use lio_jax_ipc_iface, only: c_lio_jax_init_amber, f2c_bool
   implicit none

   character(len=20), intent(in)    :: basis_i, fcoord_i, fmulliken_i, frestart_i, frestartin_i
   character(len=20), intent(inout) :: output_i
   integer, intent(in)              :: charge_i, nclatom, natomin, Izin(natomin)
   integer, intent(in)              :: NMAX_i, NUNP_i, ndiis_i, Iexch_i, IGRID_i, IGRID2_i
   integer, intent(in)              :: timedep_i, ntdstep_i, NBCH_i, propagator_i
   integer, intent(inout)           :: idip_i
   logical, intent(in)              :: verbose_i, OPEN_i, VCINP_i, writexyz_i, DIIS_i
   logical, intent(in)              :: field_i, writedens_i, tdrestart_i
   logical, intent(inout)           :: predcoef_i, intsoldouble_i, integ_i, DENS_i, exter_i
   real(8), intent(in)              :: GOLD_i, told_i, rmax_i, rmaxs_i, tdstep_i
   real(8), intent(in)              :: a0_i, epsilon_i, Fx_i, Fy_i, Fz_i
   real(8), intent(inout)           :: dgtrig_i

   integer(c_int32_t), allocatable :: iz_c(:)

   allocate(iz_c(natomin))
   iz_c = int(Izin, c_int32_t)

   call c_lio_jax_init_amber( &
      int(natomin, c_int32_t), iz_c, int(nclatom, c_int32_t), int(charge_i, c_int32_t), &
      trim(adjustl(basis_i))      // c_null_char, &
      trim(adjustl(fcoord_i))     // c_null_char, &
      trim(adjustl(fmulliken_i))  // c_null_char, &
      trim(adjustl(frestart_i))   // c_null_char, &
      trim(adjustl(frestartin_i)) // c_null_char, &
      f2c_bool(verbose_i), f2c_bool(OPEN_i), int(NMAX_i, c_int32_t), int(NUNP_i, c_int32_t), &
      f2c_bool(VCINP_i), real(GOLD_i, c_double), real(told_i, c_double), &
      real(rmax_i, c_double), real(rmaxs_i, c_double), f2c_bool(writexyz_i), &
      f2c_bool(DIIS_i), int(ndiis_i, c_int32_t), int(Iexch_i, c_int32_t), &
      int(IGRID_i, c_int32_t), int(IGRID2_i, c_int32_t), int(timedep_i, c_int32_t), &
      real(tdstep_i, c_double), int(ntdstep_i, c_int32_t), f2c_bool(field_i), &
      real(a0_i, c_double), real(epsilon_i, c_double), &
      real(Fx_i, c_double), real(Fy_i, c_double), real(Fz_i, c_double), &
      int(NBCH_i, c_int32_t), int(propagator_i, c_int32_t), &
      f2c_bool(writedens_i), f2c_bool(tdrestart_i))

   deallocate(iz_c)
end subroutine init_lio_amber


subroutine scf_in(E, qmcoords, clcoords, nsolin, dipxyz)
   use iso_c_binding, only: c_double, c_int32_t
   use lio_jax_ipc_iface, only: c_lio_jax_scf_in
   implicit none
   integer, intent(in)    :: nsolin
   real(8), intent(in)    :: qmcoords(3, *), clcoords(4, *)
   real(8), intent(inout) :: E, dipxyz(3)

   call c_lio_jax_scf_in(E, qmcoords, clcoords, int(nsolin, c_int32_t), dipxyz)
end subroutine scf_in


subroutine dft_get_qm_forces(dxyzqm)
   use lio_jax_ipc_iface, only: c_lio_jax_qm_forces
   implicit none
   real(8), intent(out) :: dxyzqm(3, *)

   ! Writes total QM gradient (including QM-MM electrostatic contribution on QM atoms)
   call c_lio_jax_qm_forces(dxyzqm)
end subroutine dft_get_qm_forces


subroutine dft_get_mm_forces(dxyzcl, dxyzqm)
   use lio_jax_ipc_iface, only: c_lio_jax_mm_forces
   implicit none
   real(8), intent(inout) :: dxyzcl(3, *), dxyzqm(3, *)

   ! Writes MM gradient into dxyzcl; dxyzqm already includes QM-MM terms from dft_get_qm_forces
   call c_lio_jax_mm_forces(dxyzcl)
end subroutine dft_get_mm_forces


subroutine lio_finalize()
   use lio_jax_ipc_iface, only: c_lio_jax_finalize
   implicit none

   call c_lio_jax_finalize()
end subroutine lio_finalize
