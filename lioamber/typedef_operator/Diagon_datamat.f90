!carlos: this subroutine diagonalises the matrix stored in this.
subroutine Diagon_datamat (this, eigen_vecs, eigen_vals)
   use linear_algebra, only: matrix_diagon

   implicit none
   class(operator), intent(in) :: this
   LIODBLE, intent(out) :: eigen_vecs(:,:)
   LIODBLE, intent(out) :: eigen_vals(:)

   ! matrix_diagon copies input to eigen_vecs internally before calling
   ! DSYEVD (which overwrites its input). Pass data_ON directly.
   call matrix_diagon( this%data_ON, eigen_vecs, eigen_vals )

end subroutine Diagon_datamat

! Exact-orthogonal Active-Window Woodbury-Cayley occupied-virtual
! pseudo-diagonalization (Stewart 1982 O-V annihilation + exact unitary Cayley
! update Q^T Q = I + exact small DSYEVD over any near-degenerate frontier band):
!   1. Identifies any frontier window A = [n_occ - p + 1, n_occ + q] of orbitals
!      within win_cut of the HOMO/LUMO gap (W = 0 for gapped systems).
!   2. Exactly diagonalizes the tiny W x W projected Fock block F_AA so any
!      near-degeneracies or frontier level crossings are resolved identically to
!      full DSYEVD, leaving F_vo(A_v, A_o) = 0.
!   3. Annihilates all remaining well-separated O-V couplings F_vo(a,i) via 2x2
!      Jacobi-Cayley tangents X_ai and updates BOTH C_o and C_v orthogonally:
!        A = (C_o + C_v X) (I + X^T X)^(-1)
!        C_o <- 2 A - C_o,   C_v <- C_v - 2 A X^T
! Cost: ~4*M*N_o*N_v FLOPs per sweep (~3-6x faster than DSYEVD when N_o/M ~ 0.25).
! Automatically aborts (used_pseudo = .false.) if the active window exceeds
! max_win, any non-active O-V gap collapses, or any rotation angle is large,
! letting the caller fall back seamlessly to full DSYEVD.
subroutine Pseudo_diagon_datamat(this, eigen_vecs, eigen_vals, M, n_occ, &
                                 diis_err, used_pseudo)
   use linear_algebra, only: matrix_diagon

   implicit none
   class(operator), intent(in)    :: this
   integer,         intent(in)    :: M, n_occ
   LIODBLE,         intent(inout) :: eigen_vecs(M, M)
   LIODBLE,         intent(inout) :: eigen_vals(M)
   LIODBLE,         intent(in)    :: diis_err
   logical,         intent(out)   :: used_pseudo

   integer :: n_virt, ii, aa, sweep, info
   integer :: p_act, q_act, i_lo, i_hi, n_win, n_cols
   LIODBLE :: delta, fval, xval, max_x, max_fvo, e_occ, e_homo, e_lumo
   LIODBLE, parameter :: win_cut       = 5.0D-2
   LIODBLE, parameter :: win_err_cut   = 1.5D-2
   LIODBLE, parameter :: min_gap       = 1.5D-2
   LIODBLE, parameter :: max_step      = 8.0D-2
   integer, parameter :: max_win       = 48
   LIODBLE, allocatable :: T(:,:), Fvo(:,:), X(:,:), Z(:,:), G(:,:)
   LIODBLE, allocatable :: Faa(:,:), Ua(:,:), ea(:), Wbuf(:,:)

   used_pseudo = .false.
   n_virt = M - n_occ
   if (n_occ < 1 .or. n_virt < 1 .or. (2 * n_occ > M)) return

   ! Determine frontier active window A = [i_lo, i_hi] around HOMO/LUMO.
   e_homo = eigen_vals(n_occ)
   e_lumo = eigen_vals(n_occ + 1)
   if (e_lumo - e_homo >= win_cut) then
      p_act = 0
      q_act = 0
   else
      ! For near-degenerate frontier spectra, only engage once the Fock change
      ! is small enough that 1-3 Jacobi-Cayley sweeps reach < 1e-6 density error.
      if (diis_err > win_err_cut) return
      p_act = 1
      do ii = n_occ - 1, 1, -1
         if (e_lumo - eigen_vals(ii) < win_cut) then
            p_act = p_act + 1
         else
            exit
         endif
      enddo
      q_act = 1
      do aa = n_occ + 2, M
         if (eigen_vals(aa) - e_homo < win_cut) then
            q_act = q_act + 1
         else
            exit
         endif
      enddo
   endif

   n_win = p_act + q_act
   if (n_win > max_win) return
   if (n_win > 0 .and. (p_act >= n_occ .or. q_act >= n_virt)) return

   i_lo   = n_occ - p_act + 1
   i_hi   = n_occ + q_act
   n_cols = n_occ + q_act

   allocate(T(M, n_cols), Fvo(n_virt, n_occ), X(n_virt, n_occ), &
            Z(M, n_occ), G(n_occ, n_occ))
   if (n_win > 0) then
      allocate(Faa(n_win, n_win), Ua(n_win, n_win), ea(n_win), Wbuf(M, n_win))
   endif

   do sweep = 1, 3
      ! 1. T = F' * C(:, 1:n_occ+q_act)  (M x n_cols)
      call DGEMM('N', 'N', M, n_cols, M, 1.0D0, this%data_ON, M, &
                 eigen_vecs(1, 1), M, 0.0D0, T, M)

      ! 1b. Exact diagonalization of the tiny W x W frontier active block F_AA.
      if (n_win > 0) then
         call DGEMM('T', 'N', n_win, n_win, M, 1.0D0, eigen_vecs(1, i_lo), M, &
                    T(1, i_lo), M, 0.0D0, Faa, n_win)
         call matrix_diagon(Faa, Ua, ea)
         call DGEMM('N', 'N', M, n_win, n_win, 1.0D0, eigen_vecs(1, i_lo), M, &
                    Ua, n_win, 0.0D0, Wbuf, M)
         eigen_vecs(:, i_lo:i_hi) = Wbuf
         call DGEMM('N', 'N', M, n_win, n_win, 1.0D0, T(1, i_lo), M, &
                    Ua, n_win, 0.0D0, Wbuf, M)
         T(:, i_lo:i_hi) = Wbuf
         eigen_vals(i_lo:i_hi) = ea
      endif

      ! Update deep-occupied diagonal Rayleigh quotients e_i = c_i^T F' c_i.
      do ii = 1, n_occ - p_act
         e_occ = 0.0D0
         do aa = 1, M
            e_occ = e_occ + eigen_vecs(aa, ii) * T(aa, ii)
         enddo
         eigen_vals(ii) = e_occ
      enddo

      ! 2. F_vo = C_v^T * T_o (n_virt x n_occ)
      call DGEMM('T', 'N', n_virt, n_occ, M, 1.0D0, eigen_vecs(1, n_occ + 1), M, &
                 T, M, 0.0D0, Fvo, n_virt)
      if (n_win > 0) then
         Fvo(1:q_act, n_occ - p_act + 1:n_occ) = 0.0D0
      endif

      max_fvo = maxval(abs(Fvo))
      if (max_fvo < 1.0D-11) then
         used_pseudo = .true.
         goto 99
      endif

      ! 3. Exact 2x2 Jacobi-Cayley generator X (n_virt x n_occ)
      max_x = 0.0D0
      do ii = 1, n_occ
         e_occ = eigen_vals(ii)
         do aa = 1, n_virt
            if (n_win > 0 .and. aa <= q_act .and. ii > n_occ - p_act) then
               X(aa, ii) = 0.0D0
               cycle
            endif
            delta = eigen_vals(n_occ + aa) - e_occ
            if (delta <= min_gap) goto 99
            fval = Fvo(aa, ii)
            xval = -fval / (delta + sqrt(delta * delta + 4.0D0 * fval * fval))
            X(aa, ii) = xval
            if (abs(xval) > max_x) max_x = abs(xval)
         enddo
      enddo

      ! Strict residual / contraction gates: fall back to exact DSYEVD whenever
      ! the rotation is too large to keep density error below ~1e-6.
      if (sweep == 1 .and. max_x > max_step) goto 99
      if (sweep == 2) then
         if (n_win > 0  .and. max_x > 3.0D-3) goto 99
         if (n_win == 0 .and. max_x > 1.5D-2) goto 99
      endif
      if (sweep == 3 .and. max_x > 5.0D-4) goto 99

      ! 4. Exact Woodbury-Cayley orthogonal rotation of [C_o, C_v]:
      !    Z = C_o + C_v * X,  G = I + X^T X = U^T U,  A = Z * G^(-1)
      Z = eigen_vecs(:, 1:n_occ)
      call DGEMM('N', 'N', M, n_occ, n_virt, 1.0D0, eigen_vecs(1, n_occ + 1), M, &
                 X, n_virt, 1.0D0, Z, M)

      call DSYRK('U', 'T', n_occ, n_virt, 1.0D0, X, n_virt, 0.0D0, G, n_occ)
      do ii = 1, n_occ
         G(ii, ii) = G(ii, ii) + 1.0D0
      enddo
      call DPOTRF('U', n_occ, G, n_occ, info)
      if (info /= 0) goto 99

      ! Solve A * (U^T U) = Z  =>  Z <- Z * U^(-1) * U^(-T)
      call DTRSM('R', 'U', 'N', 'N', M, n_occ, 1.0D0, G, n_occ, Z, M)
      call DTRSM('R', 'U', 'T', 'N', M, n_occ, 1.0D0, G, n_occ, Z, M)

      ! C_o <- 2*A - C_o,  C_v <- C_v - 2*A*X^T  (exact Q^T Q = I_M)
      eigen_vecs(:, 1:n_occ) = 2.0D0 * Z - eigen_vecs(:, 1:n_occ)
      call DGEMM('N', 'T', M, n_virt, n_occ, -2.0D0, Z, M, X, n_virt, &
                 1.0D0, eigen_vecs(1, n_occ + 1), M)

      ! Adaptive exit once this sweep's rotation was already tiny (residual ~ O(max_x^2)).
      if (sweep == 1) then
         if (n_win == 0 .and. max_x < 5.0D-4) exit
         if (n_win > 0  .and. max_x < 2.0D-4) exit
      else if (sweep == 2) then
         if (n_win == 0 .and. max_x < 1.5D-3) exit
         if (n_win > 0  .and. max_x < 5.0D-4) exit
      endif
   enddo

   ! Final trailing W x W diagonalization on the rotated frontier subspace so
   ! near-degenerate frontier eigenpairs and HOMO-LUMO ordering are exact.
   if (n_win > 0) then
      call DGEMM('N', 'N', M, n_win, M, 1.0D0, this%data_ON, M, &
                 eigen_vecs(1, i_lo), M, 0.0D0, Wbuf, M)
      call DGEMM('T', 'N', n_win, n_win, M, 1.0D0, eigen_vecs(1, i_lo), M, &
                 Wbuf, M, 0.0D0, Faa, n_win)
      call matrix_diagon(Faa, Ua, ea)
      call DGEMM('N', 'N', M, n_win, n_win, 1.0D0, eigen_vecs(1, i_lo), M, &
                 Ua, n_win, 0.0D0, Wbuf, M)
      eigen_vecs(:, i_lo:i_hi) = Wbuf
      eigen_vals(i_lo:i_hi) = ea
   endif

   used_pseudo = .true.

99 continue
   deallocate(T, Fvo, X, Z, G)
   if (allocated(Faa)) deallocate(Faa, Ua, ea, Wbuf)
end subroutine Pseudo_diagon_datamat
