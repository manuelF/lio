!#############################################################################!
! EDIIS and ADIIS convergence acceleration routines.                          !
!                                                                             !
! Both EDIIS and ADIIS are expressed in the unified quadratic form over the   !
! unit simplex {c_i >= 0, sum_i c_i = 1}:                                     !
!     min_c  f(c) = g^T c + 0.5 * c^T H c,   grad f(c) = g + H c              !
!                                                                             !
! In LIO's density convention (P = 2 C_occ C_occ^T for closed shell;          !
! P_a, P_b = C_occ C_occ^T for open shell), dE = <F, dP> (summed over spins   !
! without an extra factor of 2):                                              !
!   * EDIIS (Kudin et al., JCP 116, 8255 (2002)):                             !
!       g_i = E_i,   H_ij = -0.5 * <D_i - D_j, F_i - F_j>   (H_ii = 0)        !
!   * ADIIS (Hu & Yang, JCP 132, 054109 (2010)):                              !
!       g_i = <D_i - D_n, F_n>,                                               !
!       H_ij = 0.5 * (<D_i - D_n, F_j - F_n> + <D_j - D_n, F_i - F_n>)        !
!                                                                             !
! Externally called subroutines (from converger_commons):                     !
!   * ediis_init                                                              !
!   * ediis_finalise                                                          !
!   * ediis_update_energy_fock_rho                                            !
!   * ediis_update_bmat                                                       !
!   * ediis_get_new_fock                                                      !
!#############################################################################!
subroutine ediis_init(M_in, open_shell)
   use converger_data, only: nediis, ediis_head, ediis_fock, ediis_dens, BMAT, &
                             EDIIS_E, conver_method, EDIIS_coef
   implicit none
   logical, intent(in) :: open_shell
   integer, intent(in) :: M_in

   if (conver_method < 6) return
   if (.not. allocated(BMAT))       allocate(BMAT(nediis, nediis))
   if (.not. allocated(EDIIS_E))    allocate(EDIIS_E(nediis))
   if (.not. allocated(EDIIS_coef)) allocate(EDIIS_coef(nediis))
   if (.not. open_shell) then
      if (.not. allocated(ediis_fock)) allocate(ediis_fock(M_in, M_in, nediis, 1))
      if (.not. allocated(ediis_dens)) allocate(ediis_dens(M_in, M_in, nediis, 1))
   else
      if (.not. allocated(ediis_fock)) allocate(ediis_fock(M_in, M_in, nediis, 2))
      if (.not. allocated(ediis_dens)) allocate(ediis_dens(M_in, M_in, nediis, 2))
   endif

   BMAT       = 0.0D0
   ediis_fock = 0.0D0
   ediis_dens = 0.0D0
   EDIIS_E    = 0.0D0
   EDIIS_coef = 0.0D0
   ediis_head = 0
end subroutine ediis_init

! Maps logical index idx in [1..nlast] (1 = oldest, nlast = newest) to its
! physical slot in the circular buffer ediis_fock / ediis_dens.
pure integer function ediis_slot_index(idx, nlast)
   use converger_data, only: nediis, ediis_head
   integer, intent(in) :: idx, nlast
   ediis_slot_index = mod(ediis_head - (nlast - idx) - 1 + nediis, nediis) + 1
end function ediis_slot_index

subroutine ediis_finalise()
   use converger_data, only: ediis_fock, ediis_dens, BMAT, EDIIS_E, &
                             conver_method, EDIIS_coef
   implicit none

   if (conver_method < 6) return
   if (allocated(EDIIS_E)   ) deallocate(EDIIS_E)
   if (allocated(EDIIS_coef)) deallocate(EDIIS_coef)
   if (allocated(ediis_fock)) deallocate(ediis_fock)
   if (allocated(ediis_dens)) deallocate(ediis_dens)
   if (allocated(BMAT)      ) deallocate(BMAT)
end subroutine ediis_finalise

subroutine ediis_update_energy_fock_rho(fock_op, dens_op, spin)
   use converger_data  , only: ediis_fock, ediis_dens, nediis, ediis_head
   use typedef_operator, only: operator
   implicit none
   integer       , intent(in) :: spin
   type(operator), intent(in) :: fock_op, dens_op

   if (spin == 1) ediis_head = mod(ediis_head, nediis) + 1
   call fock_op%Gets_data_ON(ediis_fock(:,:,ediis_head,spin))
   call dens_op%Gets_data_ON(ediis_dens(:,:,ediis_head,spin))
end subroutine ediis_update_energy_fock_rho

subroutine ediis_update_bmat(energy, nlast, niter, M_in, open_shell)
   use converger_data, only: nediis, ediis_head, ediis_fock, ediis_dens, BMAT, &
                             EDIIS_E, EDIIS_not_ADIIS
   implicit none
   integer, intent(in) :: niter, nlast, M_in
   logical, intent(in) :: open_shell
   LIODBLE, intent(in) :: energy

   integer :: ii, jj, si, sj, slast
   LIODBLE :: tr_a, tr_b, tr_ij, tr_ji

   slast = ediis_head

   if (EDIIS_not_ADIIS) then
      ! EDIIS: g_i = E_i, H_ij = -0.5 * <D_i - D_j, F_i - F_j>
      if (niter > nediis) then
         do jj = 1, nlast - 1
            EDIIS_E(jj) = EDIIS_E(jj + 1)
            do ii = 1, nlast - 1
               BMAT(ii, jj) = BMAT(ii + 1, jj + 1)
            enddo
         enddo
      endif

      EDIIS_E(nlast)     = energy
      BMAT(nlast, nlast) = 0.0D0
      do ii = 1, nlast - 1
         si = ediis_slot_index(ii, nlast)
         call sym_trace_diff(ediis_dens(:,:,si,1), ediis_dens(:,:,slast,1), &
                             ediis_fock(:,:,si,1), ediis_fock(:,:,slast,1), &
                             M_in, tr_a)
         tr_b = 0.0D0
         if (open_shell) then
            call sym_trace_diff(ediis_dens(:,:,si,2), ediis_dens(:,:,slast,2), &
                                ediis_fock(:,:,si,2), ediis_fock(:,:,slast,2), &
                                M_in, tr_b)
         endif
         BMAT(ii, nlast) = -0.5D0 * (tr_a + tr_b)
         BMAT(nlast, ii) = BMAT(ii, nlast)
      enddo
   else
      ! ADIIS: g_i = <D_i - D_n, F_n>,
      !        H_ij = 0.5 * (<D_i - D_n, F_j - F_n> + <D_j - D_n, F_i - F_n>)
      ! Note: g_n = 0 and H_in = H_ni = 0 by construction.
      EDIIS_E(1:nlast)       = 0.0D0
      BMAT(1:nlast, 1:nlast) = 0.0D0

      do ii = 1, nlast - 1
         si = ediis_slot_index(ii, nlast)
         call sym_trace_diff_r(ediis_dens(:,:,si,1), ediis_dens(:,:,slast,1), &
                               ediis_fock(:,:,slast,1), M_in, tr_a)
         tr_b = 0.0D0
         if (open_shell) then
            call sym_trace_diff_r(ediis_dens(:,:,si,2), ediis_dens(:,:,slast,2), &
                                  ediis_fock(:,:,slast,2), M_in, tr_b)
         endif
         EDIIS_E(ii) = tr_a + tr_b

         do jj = ii, nlast - 1
            sj = ediis_slot_index(jj, nlast)
            call sym_trace_diff(ediis_dens(:,:,si,1), ediis_dens(:,:,slast,1), &
                                ediis_fock(:,:,sj,1), ediis_fock(:,:,slast,1), &
                                M_in, tr_a)
            tr_b = 0.0D0
            if (open_shell) then
               call sym_trace_diff(ediis_dens(:,:,si,2), ediis_dens(:,:,slast,2), &
                                   ediis_fock(:,:,sj,2), ediis_fock(:,:,slast,2), &
                                   M_in, tr_b)
            endif
            tr_ij = tr_a + tr_b

            if (jj == ii) then
               BMAT(ii, ii) = tr_ij
            else
               call sym_trace_diff(ediis_dens(:,:,sj,1), ediis_dens(:,:,slast,1), &
                                   ediis_fock(:,:,si,1), ediis_fock(:,:,slast,1), &
                                   M_in, tr_a)
               tr_b = 0.0D0
               if (open_shell) then
                  call sym_trace_diff(ediis_dens(:,:,sj,2), ediis_dens(:,:,slast,2), &
                                      ediis_fock(:,:,si,2), ediis_fock(:,:,slast,2), &
                                      M_in, tr_b)
               endif
               tr_ji = tr_a + tr_b
               BMAT(ii, jj) = 0.5D0 * (tr_ij + tr_ji)
               BMAT(jj, ii) = BMAT(ii, jj)
            endif
         enddo
      enddo
   endif
end subroutine ediis_update_bmat

subroutine ediis_get_new_fock(fock, position, spin)
   use converger_data, only: EDIIS_E, ediis_fock, BMAT, EDIIS_coef
   implicit none
   integer, intent(in)  :: position, spin
   LIODBLE, intent(out) :: fock(:,:)
   integer :: ii, si

   if (spin == 1) then
      if (position <= 1) then
         EDIIS_coef(1) = 1.0D0
      else
         call solve_simplex_qp(EDIIS_coef(1:position), EDIIS_E(1:position), &
                               BMAT(1:position, 1:position), position)
      endif
   endif

   fock = 0.0D0
   do ii = 1, position
      if (EDIIS_coef(ii) > 0.0D0) then
         si = ediis_slot_index(ii, position)
         fock(:,:) = fock(:,:) + EDIIS_coef(ii) * ediis_fock(:,:,si,spin)
      endif
   enddo
end subroutine ediis_get_new_fock

!#############################################################################!
! Computes Tr((A1 - A2) * (B1 - B2)) for symmetric matrices (lower triangle +
! diagonal only, halving memory traffic & FLOPs).
subroutine sym_trace_diff(A1, A2, B1, B2, M_in, trace)
   implicit none
   integer, intent(in)  :: M_in
   LIODBLE, intent(in)  :: A1(M_in, M_in), A2(M_in, M_in), &
                           B1(M_in, M_in), B2(M_in, M_in)
   LIODBLE, intent(out) :: trace
   integer :: ii, jj
   LIODBLE :: off_sum, diag_sum

   diag_sum = 0.0D0
   off_sum  = 0.0D0
   do jj = 1, M_in
      diag_sum = diag_sum + (A1(jj,jj) - A2(jj,jj)) * (B1(jj,jj) - B2(jj,jj))
      do ii = jj + 1, M_in
         off_sum = off_sum + (A1(ii,jj) - A2(ii,jj)) * (B1(ii,jj) - B2(ii,jj))
      enddo
   enddo
   trace = diag_sum + 2.0D0 * off_sum
end subroutine sym_trace_diff

! Computes Tr((A1 - A2) * B) for symmetric matrices (stride-1 order).
subroutine sym_trace_diff_r(A1, A2, B, M_in, trace)
   implicit none
   integer, intent(in)  :: M_in
   LIODBLE, intent(in)  :: A1(M_in, M_in), A2(M_in, M_in), B(M_in, M_in)
   LIODBLE, intent(out) :: trace
   integer :: ii, jj

   trace = 0.0D0
   do jj = 1, M_in
      do ii = 1, M_in
         trace = trace + (A1(ii,jj) - A2(ii,jj)) * B(ii,jj)
      enddo
   enddo
end subroutine sym_trace_diff_r

! Euclidean projection of vector v onto the unit simplex {c >= 0, sum(c) = 1}
! (Duchi et al., ICML 2008). Exact in O(n^2) for small n (n <= nediis ~ 15).
subroutine project_simplex(v, c, ndim)
   implicit none
   integer, intent(in)  :: ndim
   LIODBLE, intent(in)  :: v(ndim)
   LIODBLE, intent(out) :: c(ndim)

   integer :: ii, jj
   LIODBLE :: u(ndim), key, cssv, tau, csum

   ! Sort u = v in descending order (insertion sort).
   u = v
   do ii = 2, ndim
      key = u(ii)
      jj  = ii - 1
      do while (jj >= 1)
         if (u(jj) >= key) exit
         u(jj + 1) = u(jj)
         jj = jj - 1
      enddo
      u(jj + 1) = key
   enddo

   cssv = 0.0D0
   tau  = 1.0D0 - u(1)
   do ii = 1, ndim
      cssv = cssv + u(ii)
      if (u(ii) + (1.0D0 - cssv) / dble(ii) > 0.0D0) then
         tau = (1.0D0 - cssv) / dble(ii)
      endif
   enddo

   csum = 0.0D0
   do ii = 1, ndim
      c(ii) = max(v(ii) + tau, 0.0D0)
      csum  = csum + c(ii)
   enddo
   if (csum > 0.0D0) then
      c = c / csum
   else
      c       = 0.0D0
      c(ndim) = 1.0D0
   endif
end subroutine project_simplex

! Minimizes f(c) = g^T c + 0.5 * c^T H c over the unit simplex {c >= 0, sum c = 1}
! where H is symmetric (possibly indefinite). Uses multi-start initialization
! over vertices/edges followed by Barzilai-Borwein spectral projected gradient
! with exact 1D quadratic line search (strictly monotone descent on the simplex).
subroutine solve_simplex_qp(coef, g, H, ndim)
   implicit none
   integer, intent(in)  :: ndim
   LIODBLE, intent(in)  :: g(ndim), H(ndim, ndim)
   LIODBLE, intent(out) :: coef(ndim)

   integer, parameter :: max_qp_iter = 500
   integer :: ii, jj, iter, best_v, min_g_idx
   LIODBLE :: g_loc(ndim)
   LIODBLE :: grad(ndim), grad_prev(ndim), c_prev(ndim), c_trial(ndim)
   LIODBLE :: dir(ndim), Hdir(ndim), dc(ndim), dg(ndim)
   LIODBLE :: f_best, f_try, slope, curv, t_star, gap, tol, scale_val
   LIODBLE :: alpha, num_bb, den_bb, csum, f_e1, h_12, g_min

   ! Shift g by its minimum (adds a constant to g^T c since sum c = 1) to avoid
   ! catastrophic cancellation when total energies are O(-10^3..-10^4) Eh.
   g_min = minval(g)
   g_loc = g - g_min

   ! 1. Multi-start initialization: best vertex, all edges from best vertex,
   !    and uniform barycenter (robust even when H is indefinite).
   best_v = 1
   f_best = g_loc(1) + 0.5D0 * H(1, 1)
   do ii = 2, ndim
      f_try = g_loc(ii) + 0.5D0 * H(ii, ii)
      if (f_try < f_best) then
         f_best = f_try
         best_v = ii
      endif
   enddo
   coef         = 0.0D0
   coef(best_v) = 1.0D0

   ! Check exact 1D optimum along every edge (1-t)*e_{best_v} + t*e_jj.
   f_e1 = g_loc(best_v) + 0.5D0 * H(best_v, best_v)
   do jj = 1, ndim
      if (jj == best_v) cycle
      h_12  = H(best_v, jj)
      slope = (g_loc(jj) - g_loc(best_v)) + (h_12 - H(best_v, best_v))
      curv  = H(best_v, best_v) + H(jj, jj) - 2.0D0 * h_12
      if (curv > 1.0D-15) then
         t_star = min(1.0D0, max(0.0D0, -slope / curv))
      else if (slope < 0.0D0) then
         t_star = 1.0D0
      else
         t_star = 0.0D0
      endif
      f_try = f_e1 + t_star * slope + 0.5D0 * t_star * t_star * curv
      if (f_try < f_best) then
         f_best       = f_try
         coef         = 0.0D0
         coef(best_v) = 1.0D0 - t_star
         coef(jj)     = t_star
      endif
   enddo

   ! Also check uniform barycenter.
   c_trial = 1.0D0 / dble(ndim)
   f_try   = 0.0D0
   do jj = 1, ndim
      f_try = f_try + g_loc(jj) * c_trial(jj)
      do ii = 1, ndim
         f_try = f_try + 0.5D0 * H(ii, jj) * c_trial(ii) * c_trial(jj)
      enddo
   enddo
   if (f_try < f_best) then
      f_best = f_try
      coef   = c_trial
   endif

   ! Problem scale for KKT stopping tolerance and initial step size.
   scale_val = max(maxval(abs(g_loc)), maxval(abs(H)))
   scale_val = max(scale_val, 1.0D-12)
   tol       = 1.0D-11 * scale_val
   alpha     = 1.0D0 / max(maxval(abs(H)), 1.0D-6)

   ! Initial gradient: grad = g_loc + H * coef.
   do ii = 1, ndim
      grad(ii) = g_loc(ii)
   enddo
   do jj = 1, ndim
      do ii = 1, ndim
         grad(ii) = grad(ii) + H(ii, jj) * coef(jj)
      enddo
   enddo

   ! 2. Barzilai-Borwein Spectral Projected Gradient with exact quadratic LS.
   do iter = 1, max_qp_iter
      min_g_idx = 1
      do ii = 2, ndim
         if (grad(ii) < grad(min_g_idx)) min_g_idx = ii
      enddo
      ! Frank-Wolfe KKT duality gap on the simplex: gap == 0 iff exact KKT.
      gap = dot_product(coef, grad) - grad(min_g_idx)
      if (gap <= tol) exit

      call project_simplex(coef - alpha * grad, c_trial, ndim)
      dir = c_trial - coef
      if (maxval(abs(dir)) <= 1.0D-14) then
         ! Fallback to Frank-Wolfe vertex direction if BB step was too tiny.
         dir            = -coef
         dir(min_g_idx) = 1.0D0 - coef(min_g_idx)
      endif

      ! Exact 1D minimization of f(coef + t*dir) on t in [0, 1].
      slope = dot_product(grad, dir)
      if (slope >= 0.0D0) exit

      Hdir = 0.0D0
      do jj = 1, ndim
         do ii = 1, ndim
            Hdir(ii) = Hdir(ii) + H(ii, jj) * dir(jj)
         enddo
      enddo
      curv = dot_product(dir, Hdir)
      if (curv > 1.0D-15) then
         t_star = min(1.0D0, -slope / curv)
      else
         t_star = 1.0D0
      endif

      c_prev    = coef
      grad_prev = grad
      coef      = coef + t_star * dir
      grad      = grad + t_star * Hdir

      ! Barzilai-Borwein step length for next iteration.
      dc     = coef - c_prev
      dg     = grad - grad_prev
      num_bb = dot_product(dc, dc)
      den_bb = dot_product(dc, dg)
      if (den_bb > 1.0D-15 * num_bb) then
         alpha = min(1.0D6, max(1.0D-6, num_bb / den_bb))
      else
         alpha = 1.0D0 / max(maxval(abs(H)), 1.0D-6)
      endif
   enddo

   ! Clean up tiny negative roundoff and renormalize linearly (never square).
   csum = 0.0D0
   do ii = 1, ndim
      if (coef(ii) < 0.0D0) coef(ii) = 0.0D0
      csum = csum + coef(ii)
   enddo
   if (csum > 0.0D0) then
      coef = coef / csum
   else
      coef       = 0.0D0
      coef(ndim) = 1.0D0
   endif
end subroutine solve_simplex_qp
!#############################################################################!
