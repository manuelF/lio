subroutine diis_init(M_in, OPshell)
   use converger_data, only: fockm, FP_PFm, conver_method, bcoef, &
                             ndiis, EMAT, energy_list, diis_head
   implicit none
   integer, intent(in) :: M_in
   logical, intent(in) :: OPshell

   if (conver_method < 1) return

   if (.not. allocated(bcoef)) allocate(bcoef(ndiis+1) )
   if (.not. allocated(EMAT )) allocate(EMAT (ndiis,ndiis))

   if (OPshell) then
      if (.not. allocated(fockm) ) allocate(fockm (M_in, M_in, ndiis, 2))
      if (.not. allocated(FP_PFm)) allocate(FP_PFm(M_in, M_in, ndiis, 2))
   else
      if (.not. allocated(fockm) ) allocate(fockm (M_in, M_in, ndiis, 1))
      if (.not. allocated(FP_PFm)) allocate(FP_PFm(M_in, M_in, ndiis, 1))
   end if
   fockm    = 0.0D0
   FP_PFm   = 0.0D0
   bcoef    = 0.0D0
   EMAT     = 0.0D0
   diis_head = 0

   if (conver_method > 3) then
      if (.not. allocated(energy_list)) allocate(energy_list(ndiis))
      energy_list = 0.0D0
   endif
end subroutine diis_init

! Maps the legacy "newest at index ndiis, oldest at ndiis-ndiist+1" addressing
! into the circular-buffer slot index. Requires diis_head to point at the slot
! holding the newest entry (1..ndiis).
pure integer function diis_slot_index(jj_legacy)
   use converger_data, only: ndiis, diis_head
   integer, intent(in) :: jj_legacy
   diis_slot_index = mod(diis_head + jj_legacy - 1, ndiis) + 1
end function diis_slot_index

subroutine diis_finalise()
   use converger_data, only: fockm, FP_PFm, conver_method, bcoef, &
                             EMAT, energy_list

   if (conver_method < 1) return

   if (allocated(fockm) )    deallocate(fockm )
   if (allocated(FP_PFm))    deallocate(FP_PFm)
   if (allocated(bcoef) )    deallocate(bcoef )
   if (allocated(EMAT ) )    deallocate(EMAT  )
   if ((conver_method > 3) .and. allocated(energy_list)) deallocate(energy_list)

end subroutine diis_finalise

subroutine diis_fock_commut(dens_op, fock_op, M_in, spin)
   use converger_data  , only: fockm, FP_PFm, ndiis, diis_head, &
                               have_c_on_occ, n_occ_on, f_occ_on, C_on_occ
   use typedef_operator, only: operator

   implicit none
   integer       , intent(in)    :: M_in, spin
   type(operator), intent(inout) :: dens_op, fock_op

   integer :: head_slot
   LIODBLE, allocatable :: dens(:,:)

   ! Circular-buffer layout: the alpha leg of each SCF iteration advances
   ! diis_head once; the beta leg (open-shell) reuses the same slot so both
   ! spin channels stay aligned within the same physical iteration.
   if (spin == 1) diis_head = mod(diis_head, ndiis) + 1
   head_slot = diis_head

   if (have_c_on_occ .and. (2 * n_occ_on(spin) < M_in)) then
      call fock_op%Commut_data_lowrank_r(C_on_occ(:, 1:n_occ_on(spin), spin), &
                                         n_occ_on(spin), f_occ_on,            &
                                         FP_PFm(:,:,head_slot,spin), M_in)
   else
      allocate(dens(M_in, M_in))
      call dens_op%Gets_data_ON(dens)
      call fock_op%Commut_data_r(dens, FP_PFm(:,:,head_slot,spin), M_in)
      deallocate(dens)
   endif
   call fock_op%Gets_data_ON( fockm(:,:,head_slot,spin) )

end subroutine diis_fock_commut

subroutine diis_get_error(M_in, spin, verbose)
   use converger_data, only: FP_PFm, diis_error, diis_error_spin, diis_head
   integer, intent(in)  :: M_in, spin, verbose

   integer :: ii, jj, head_slot
   LIODBLE :: max_error, avg_error, val

   head_slot = diis_head
   ! FP_PFm is exact antisymmetric (A(ii,jj) == -A(jj,ii), diagonal == 0), so
   ! scanning only the strict lower triangle column-by-column computes both
   ! max|A| and ||A||_F in one stride-1 OpenMP pass (vs the old row-major scan).
   max_error = 0.0D0
   avg_error = 0.0D0
   if (verbose > 3) then
      !$omp parallel do default(none) &
      !$omp shared(M_in, head_slot, spin, FP_PFm) &
      !$omp private(jj, ii, val) reduction(max:max_error) &
      !$omp reduction(+:avg_error) schedule(guided) if(M_in >= 128)
      do jj = 1, M_in - 1
         do ii = jj + 1, M_in
            val = FP_PFm(ii, jj, head_slot, spin)
            if (abs(val) > max_error) max_error = abs(val)
            avg_error = avg_error + val * val
         enddo
      enddo
      !$omp end parallel do
      diis_error_spin(spin) = max_error
      avg_error = sqrt(2.0D0 * avg_error / M_in)

      if (spin == 1) write(*,'(2x,A22,ES14.7,A18,ES14.7)')        &
                           "Max Alpha DIIS error: ", max_error, &
                           " | Average error: ", avg_error
      if (spin == 2) write(*,'(2x,A22,ES14.7,A18,ES14.7)')        &
                           "Max Beta  DIIS error: ", max_error, &
                           " | Average error: ", avg_error
   else
      !$omp parallel do default(none) &
      !$omp shared(M_in, head_slot, spin, FP_PFm) &
      !$omp private(jj, ii, val) reduction(max:max_error) &
      !$omp schedule(guided) if(M_in >= 128)
      do jj = 1, M_in - 1
         do ii = jj + 1, M_in
            val = abs(FP_PFm(ii, jj, head_slot, spin))
            if (val > max_error) max_error = val
         enddo
      enddo
      !$omp end parallel do
      diis_error_spin(spin) = max_error
   endif

   ! Updates DIIS error with the greatest value for alpha or beta.
   if (spin == 1) then
      diis_error = max_error
   else if (max_error > diis_error) then
      diis_error = max_error
   endif

end subroutine diis_get_error

subroutine diis_update_energy(energy)
   use converger_data, only: energy_list, ndiis
   implicit none
   LIODBLE, intent(in) :: energy
   integer :: ii

   do ii = 1, ndiis -1
      energy_list(ii) = energy_list(ii+1)
   enddo

   energy_list(ndiis) = energy
end subroutine diis_update_energy

subroutine diis_update_emat(niter, ndiist, M_in, open_shell)
   use converger_data, only: EMAT, ndiis, FP_PFm, diis_head

   implicit none
   integer     , intent(in)  :: niter, ndiist, M_in
   logical     , intent(in)  :: open_shell

   integer                   :: ii, jj, kk, k_ind, head_slot, k_slot
   LIODBLE                   :: tr

   ! Before ndiis iterations, we just start from the old EMAT
   ! After ndiis iterations, we start shifting the oldest iteration stored
   if (niter > ndiis) then
      do jj = 1, ndiist-1
      do ii = 1, ndiist-1
         EMAT(ii,jj) = EMAT(ii+1,jj+1)
      enddo
      enddo
   endif

   head_slot = diis_head
   ! Commut_data_r builds FP_PFm as exact antisymmetric (A(k,j) == -A(j,k)
   ! bit-for-bit, A(k,k) == 0), so tr(A * B) = -2 * sum_{k<j} A(j,k) * B(j,k).
   ! Reading only the strict lower triangle halves memory traffic and FLOPs.
   !$omp parallel do default(none) &
   !$omp shared(ndiist, ndiis, diis_head, head_slot, M_in, open_shell, FP_PFm, EMAT) &
   !$omp private(ii, k_ind, k_slot, tr, kk, jj) if(M_in >= 128 .and. ndiist >= 2)
   do ii = 1, ndiist
      k_ind  = ii + (ndiis - ndiist)
      k_slot = mod(diis_head + k_ind - 1, ndiis) + 1
      tr = 0.0d0
      do kk = 1, M_in - 1
         do jj = kk + 1, M_in
            tr = tr + FP_PFm(jj,kk,head_slot,1) * FP_PFm(jj,kk,k_slot,1)
         enddo
      enddo
      if (open_shell) then
         do kk = 1, M_in - 1
            do jj = kk + 1, M_in
               tr = tr + FP_PFm(jj,kk,head_slot,2) * FP_PFm(jj,kk,k_slot,2)
            enddo
         enddo
      endif
      EMAT(ndiist,ii) = -2.0d0 * tr
      EMAT(ii,ndiist) = -2.0d0 * tr
   enddo
   !$omp end parallel do

end subroutine diis_update_emat

subroutine diis_get_new_fock(fock, ndiist, M_in, spin, bdiis_on)
   use converger_data, only: EMAT, ndiis, bcoef, fockm, diis_head, &
                             energy_list, DIIS_bias
   implicit none
   integer     , intent(in)  :: ndiist, M_in, spin
   logical     , intent(in)  :: bdiis_on
   LIODBLE, intent(out) :: fock(:,:)

   integer :: ii, jj, kk, kknew, k_slot, LWORK, INFO, ib, iend, Emin_index
   integer :: slots(ndiist)
   logical :: use_diag_scale
   LIODBLE :: bc, d_max, border_alpha, emat_scale
   LIODBLE, allocatable :: work(:), EMAT_aux(:,:), EMAT_work(:,:), dscale(:)


   ! First call to this routines gets DIIS coefficients.
   if (spin == 1) then
      allocate(EMAT_aux(ndiist+1,ndiist+1), EMAT_work(ndiist,ndiist), dscale(ndiist))
      do jj = 1, ndiist
         do ii = 1, ndiist
            EMAT_work(ii,jj) = EMAT(ii,jj)
         enddo
      enddo

      ! Biased DIIS: penalize diagonals of non-lowest-energy iterates on the
      ! temporary working copy ONLY (never mutate persistent EMAT in place,
      ! which previously compounded DIIS_bias^k across iterations).
      if (bdiis_on .and. allocated(energy_list)) then
         Emin_index = minloc(energy_list((ndiis - ndiist + 1):ndiis), 1)
         do ii = 1, ndiist
            if (ii /= Emin_index) then
               EMAT_work(ii,ii) = EMAT_work(ii,ii) * DIIS_bias
            endif
         enddo
      endif

      ! Exact symmetric diagonal equilibration of the DIIS system:
      !   (D B D) c_tilde - (alpha D 1) lambda_tilde = 0
      !   -(alpha D 1)^T c_tilde                     = -1
      ! where D_ii = 1/sqrt(|B_ii|), alpha = 1/max(D_ii), and c = alpha*D*c_tilde.
      ! Mathematically identical to the unscaled Pulay system (zero bias), while
      ! placing every diagonal at -1, every off-diagonal in [-1, 1], and the
      ! Lagrange border in [-1, 0), eliminating 10^10+ scaling distortion in DGELS.
      use_diag_scale = .true.
      d_max = 0.0D0
      do ii = 1, ndiist
         if (abs(EMAT_work(ii,ii)) > 1.0D-300) then
            dscale(ii) = 1.0D0 / sqrt(abs(EMAT_work(ii,ii)))
            if (dscale(ii) > d_max) d_max = dscale(ii)
         else
            use_diag_scale = .false.
            exit
         endif
      enddo

      if (use_diag_scale .and. d_max > 0.0D0) then
         border_alpha = 1.0D0 / d_max
         do jj = 1, ndiist
            do ii = 1, ndiist
               EMAT_aux(ii,jj) = dscale(ii) * EMAT_work(ii,jj) * dscale(jj)
            enddo
            EMAT_aux(jj,ndiist+1) = -border_alpha * dscale(jj)
            EMAT_aux(ndiist+1,jj) = -border_alpha * dscale(jj)
         enddo
         EMAT_aux(ndiist+1, ndiist+1) = 0.0D0
      else
         emat_scale = maxval(abs(EMAT_work(1:ndiist, 1:ndiist)))
         if (emat_scale > 1.0D-300) then
            do jj = 1, ndiist
               do ii = 1, ndiist
                  EMAT_aux(ii,jj) = EMAT_work(ii,jj) / emat_scale
               enddo
               EMAT_aux(jj,ndiist+1) = -1.0D0
               EMAT_aux(ndiist+1,jj) = -1.0D0
            enddo
            EMAT_aux(ndiist+1, ndiist+1) = 0.0D0
         else
            ! All error vectors identically zero: keep the newest Fock matrix.
            bcoef(1:ndiist) = 0.0D0
            bcoef(ndiist)   = 1.0D0
            deallocate(EMAT_aux, EMAT_work, dscale)
            goto 100
         endif
      endif

      do ii = 1, ndiist
         bcoef(ii) = 0.0d0
      enddo
      bcoef(ndiist+1) = -1.0d0

      ! First call to DGELS sets optimal WORK size. Second call solves the
      ! A*X = B (EMAT * Ci = bCoef) problem, with bCoef also storing the
      ! result.
      allocate(work(1000))
      LWORK = -1
      CALL DGELS('No transpose',ndiist+1, ndiist+1, 1, EMAT_aux, ndiist+1, &
                 bcoef, ndiist+1, WORK, LWORK, INFO )

      LWORK = MIN( 1000, INT( WORK( 1 ) ) )
      CALL DGELS('No transpose',ndiist+1, ndiist+1, 1, EMAT_aux, ndiist+1, &
                 bcoef, ndiist+1, WORK, LWORK, INFO )

      if (INFO == 0) then
         if (use_diag_scale .and. d_max > 0.0D0) then
            do ii = 1, ndiist
               bcoef(ii) = border_alpha * dscale(ii) * bcoef(ii)
            enddo
         endif
      else
         bcoef(1:ndiist) = 0.0D0
         bcoef(ndiist)   = 1.0D0
      endif
      deallocate (work, EMAT_aux, EMAT_work, dscale)
   endif
100 continue

   ! Build new symmetric Fock as an extrapolation of previous steps.
   ! Compute only the lower triangle (ii >= jj) in 256-row L1-resident chunks
   ! (halving DRAM reads of the ndiis history matrices) and mirror into the
   ! upper triangle. Per-element kk = 1..ndiist sum order on the lower triangle
   ! (the exact triangle read by DSYEVD('V','L')) is 100% preserved.
   do kk = 1, ndiist
      kknew = kk + (ndiis - ndiist)
      slots(kk) = mod(diis_head + kknew - 1, ndiis) + 1
   enddo

   !$omp parallel do default(none) &
   !$omp shared(M_in, ndiist, spin, slots, bcoef, fockm, fock) &
   !$omp private(jj, ib, iend, kk, k_slot, bc, ii) schedule(guided) if(M_in >= 128)
   do jj = 1, M_in
      do ib = jj, M_in, 256
         iend = min(ib + 255, M_in)
         do ii = ib, iend
            fock(ii,jj) = 0.0D0
         enddo
         do kk = 1, ndiist
            k_slot = slots(kk)
            bc     = bcoef(kk)
            do ii = ib, iend
               fock(ii,jj) = fock(ii,jj) + bc * fockm(ii,jj,k_slot,spin)
            enddo
         enddo
      enddo
   enddo
   !$omp end parallel do

   !$omp parallel do default(none) shared(M_in, fock) &
   !$omp private(jj, ii) schedule(guided) if(M_in >= 128)
   do jj = 2, M_in
      do ii = 1, jj - 1
         fock(ii, jj) = fock(jj, ii)
      enddo
   enddo
   !$omp end parallel do

end subroutine diis_get_new_fock
