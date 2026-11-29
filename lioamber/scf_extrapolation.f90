#include "datatypes/datatypes.fh"
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
! SCF_EXTRAPOLATION                                                            !
!                                                                              !
! Metric-invariant cross-step density extrapolation for the SCF starting guess !
! (Kolafa 2004, "Always Stable Predictor-Corrector", ASPC, performed in the    !
! symmetric Lowdin orthonormal basis P_sym = S^(1/2) P S^(1/2)).               !
!                                                                              !
! Why symmetric Lowdin space instead of raw AO matrices:                       !
!   * When nuclei move between MD / geometry-optimization steps, the AO        !
!     overlap matrix S(t) changes, so a raw AO linear combination violates     !
!     electron conservation Tr(P_pred S(t+1)) /= N.                            !
!   * S^(1/2) is a unique, smooth, gauge-invariant function of S(R) (no        !
!     eigenvector sign-flip or degenerate-subspace ambiguity). Storing         !
!     P_sym(t) = S(t)^(1/2) P(t) S(t)^(1/2), extrapolating with Kolafa         !
!     stabilized ASPC weights (sum_i B_i = 1), and back-transforming via       !
!     P_pred = S(t+1)^(-1/2) P_sym_pred S(t+1)^(-1/2) satisfies                !
!       Tr(P_pred S(t+1)) = Tr(P_sym_pred) = sum_i B_i Tr(P_sym(t+1-i)) = N    !
!     EXACTLY at the new nuclear geometry.                                     !
!   * Kolafa stabilized ASPC coefficients (e.g. [2.8, -2.8, 1.2, -0.2],        !
!     L1 norm = 7.0) halve noise amplification compared to raw Lagrange        !
!     [4, -6, 4, -1] (L1 norm = 15.0).                                         !
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
module scf_extrapolation
   use linalg_interface        , only: dgemm
   use packed_storage_interface, only: spunpack_rho, spunpack, sprepack
   implicit none
   private
   public :: scf_extrap_predict, scf_extrap_store, scf_extrap_reset

   integer, parameter :: max_order = 4
   logical, parameter :: enabled   = .true.

   integer :: stored    = 0       ! number of valid history entries
   integer :: head      = 0       ! ring slot of newest entry (1..max_order)
   integer :: vlen      = 0       ! packed length MM = M*(M+1)/2
   logical :: hist_open = .false. ! spin layout of stored history

   LIODBLE :: geo_fp_last = 0.0D0
   logical :: have_geo_fp = .false.

   ! Ring buffers of packed lower-triangular symmetric Lowdin densities
   ! P_sym = S^(1/2) P S^(1/2) (normal symmetric storage, no 2x off-diagonal).
   LIODBLE, allocatable :: hist_t(:,:)
   LIODBLE, allocatable :: hist_a(:,:)
   LIODBLE, allocatable :: hist_b(:,:)

contains

pure function geo_fingerprint(r, ntatom) result(fp)
   implicit none
   integer, intent(in) :: ntatom
   LIODBLE, intent(in) :: r(ntatom, 3)
   LIODBLE :: fp
   integer :: i, k

   fp = 0.0D0
   do k = 1, 3
      do i = 1, ntatom
         fp = fp + r(i, k) * dble(3 * i + k)
      enddo
   enddo
end function geo_fingerprint

pure integer function ring_slot(offset) result(slot)
   implicit none
   integer, intent(in) :: offset
   slot = mod(head - (offset - 1) - 1 + max_order, max_order) + 1
end function ring_slot

subroutine scf_extrap_reset()
   implicit none
   stored = 0
   head   = 0
end subroutine scf_extrap_reset

! Transforms a packed AO density vector (with LIO's 2x off-diagonal convention)
! into packed lower-triangular orthonormal space: P_on = Y^T * P_ao * Y
! (exact for both symmetric Lowdin Y = S^(1/2) and unique Cholesky Y = L).
subroutine ao_vec_to_lowdin_vec(M, MM, Pvec_ao, Ymat, Pvec_sym)
   implicit none
   integer, intent(in)  :: M, MM
   LIODBLE, intent(in)  :: Pvec_ao(:), Ymat(M, M)
   LIODBLE, intent(out) :: Pvec_sym(MM)

   LIODBLE, allocatable :: P_ao(:,:), tmp(:,:), P_sym(:,:)

   allocate(P_ao(M, M), tmp(M, M), P_sym(M, M))
   call spunpack_rho('L', M, Pvec_ao(1:MM), P_ao)
   call dgemm('T', 'N', M, M, M, 1.0D0, Ymat, M, P_ao, M, 0.0D0, tmp,   M)
   call dgemm('N', 'N', M, M, M, 1.0D0, tmp,  M, Ymat, M, 0.0D0, P_sym, M)
   call sprepack('L', M, Pvec_sym, P_sym)
   deallocate(P_ao, tmp, P_sym)
end subroutine ao_vec_to_lowdin_vec

! Transforms a packed lower-triangular orthonormal density back to a packed AO
! density vector (with LIO's 2x off-diagonal convention):
!   P_ao = X * P_on * X^T  (exact for both Lowdin X = S^(-1/2) and Cholesky X = L^(-T)).
subroutine lowdin_vec_to_ao_vec(M, MM, Pvec_sym, Xmat, Pvec_ao)
   implicit none
   integer, intent(in)  :: M, MM
   LIODBLE, intent(in)  :: Pvec_sym(MM), Xmat(M, M)
   LIODBLE, intent(out) :: Pvec_ao(:)

   integer :: ii, jj, base
   LIODBLE, allocatable :: P_sym(:,:), tmp(:,:), P_ao(:,:)

   allocate(P_sym(M, M), tmp(M, M), P_ao(M, M))
   call spunpack('L', M, Pvec_sym, P_sym)
   call dgemm('N', 'N', M, M, M, 1.0D0, Xmat, M, P_sym, M, 0.0D0, tmp,  M)
   call dgemm('N', 'T', M, M, M, 1.0D0, tmp,  M, Xmat,  M, 0.0D0, P_ao, M)

   ! Pack lower triangle with symmetrized 2x off-diagonals (LIO RMM convention).
   do jj = 1, M
      base = (2 * M - jj) * (jj - 1) / 2
      Pvec_ao(base + jj) = P_ao(jj, jj)
      do ii = jj + 1, M
         Pvec_ao(base + ii) = P_ao(ii, jj) + P_ao(jj, ii)
      enddo
   enddo
   deallocate(P_sym, tmp, P_ao)
end subroutine lowdin_vec_to_ao_vec

! Builds the metric-consistent predicted guess density from the Lowdin-space
! history and overwrites Pmat (closed) or rhoalpha/rhobeta + Pmat (open).
subroutine scf_extrap_predict(M, MM, Pmat, rhoalpha, rhobeta, openshell, &
                              r, ntatom, sqsm_inv)
   implicit none
   integer, intent(in)    :: M, MM, ntatom
   logical, intent(in)    :: openshell
   LIODBLE, intent(inout) :: Pmat(MM), rhoalpha(:), rhobeta(:)
   LIODBLE, intent(in)    :: r(ntatom, 3), sqsm_inv(M, M)

   integer :: order, ii, slot
   LIODBLE :: coef(max_order), fp
   LIODBLE, allocatable :: pred_sym(:)

   if (.not. enabled)              return
   if (vlen /= MM)                 return
   if (hist_open .neqv. openshell) return
   if (stored < 1)                 return

   fp = geo_fingerprint(r, ntatom)
   if (.not. have_geo_fp)          return
   if (transfer(fp, 0_8) == transfer(geo_fp_last, 0_8)) return

   order = min(stored, max_order)
   call aspc_coeffs(order, coef)

   allocate(pred_sym(MM))
   if (openshell) then
      pred_sym = 0.0D0
      do ii = 1, order
         slot     = ring_slot(ii)
         pred_sym = pred_sym + coef(ii) * hist_a(:, slot)
      enddo
      call lowdin_vec_to_ao_vec(M, MM, pred_sym, sqsm_inv, rhoalpha)

      pred_sym = 0.0D0
      do ii = 1, order
         slot     = ring_slot(ii)
         pred_sym = pred_sym + coef(ii) * hist_b(:, slot)
      enddo
      call lowdin_vec_to_ao_vec(M, MM, pred_sym, sqsm_inv, rhobeta)

      Pmat(1:MM) = rhoalpha(1:MM) + rhobeta(1:MM)
   else
      pred_sym = 0.0D0
      do ii = 1, order
         slot     = ring_slot(ii)
         pred_sym = pred_sym + coef(ii) * hist_t(:, slot)
      enddo
      call lowdin_vec_to_ao_vec(M, MM, pred_sym, sqsm_inv, Pmat)
   endif
   deallocate(pred_sym)
end subroutine scf_extrap_predict

! Pushes the converged density (transformed to Lowdin space S^(1/2) P S^(1/2))
! onto the history ring buffer.
subroutine scf_extrap_store(M, MM, Pmat, rhoalpha, rhobeta, openshell, &
                            r, ntatom, sqsm)
   implicit none
   integer, intent(in) :: M, MM, ntatom
   logical, intent(in) :: openshell
   LIODBLE, intent(in) :: Pmat(MM), rhoalpha(:), rhobeta(:)
   LIODBLE, intent(in) :: r(ntatom, 3), sqsm(M, M)

   if (.not. enabled) return

   if (vlen /= MM .or. (hist_open .neqv. openshell) .or. .not. allocated(hist_t)) then
      if (allocated(hist_t)) deallocate(hist_t)
      if (allocated(hist_a)) deallocate(hist_a)
      if (allocated(hist_b)) deallocate(hist_b)
      allocate(hist_t(MM, max_order))
      if (openshell) allocate(hist_a(MM, max_order), hist_b(MM, max_order))
      vlen      = MM
      hist_open = openshell
      call scf_extrap_reset()
   endif

   head = mod(head, max_order) + 1
   if (openshell) then
      call ao_vec_to_lowdin_vec(M, MM, rhoalpha, sqsm, hist_a(:, head))
      call ao_vec_to_lowdin_vec(M, MM, rhobeta,  sqsm, hist_b(:, head))
      hist_t(:, head) = hist_a(:, head) + hist_b(:, head)
   else
      call ao_vec_to_lowdin_vec(M, MM, Pmat, sqsm, hist_t(:, head))
   endif
   stored = min(stored + 1, max_order)

   geo_fp_last = geo_fingerprint(r, ntatom)
   have_geo_fp = .true.
end subroutine scf_extrap_store

! Kolafa (2004) stabilized ASPC predictor coefficients:
!   B_j = (-1)^(j+1) * j * C(2*K, K-j) / C(2*K-2, K-1),   j = 1..K.
! Satisfy sum_j B_j = 1 (exact electron count) and exact linear extrapolation,
! with half the L1 noise amplification of raw Lagrange extrapolation:
!   K=2: [ 2.0, -1.0 ]                      (L1 = 3.0)
!   K=3: [ 2.5, -2.0,  0.5 ]                (L1 = 5.0 vs 7.0 Lagrange)
!   K=4: [ 2.8, -2.8,  1.2, -0.2 ]          (L1 = 7.0 vs 15.0 Lagrange)
pure subroutine aspc_coeffs(order, coef)
   implicit none
   integer, intent(in)  :: order
   LIODBLE, intent(out) :: coef(:)

   select case (order)
      case (1)
         coef(1) = 1.0D0
      case (2)
         coef(1) =  2.0D0
         coef(2) = -1.0D0
      case (3)
         coef(1) =  2.5D0
         coef(2) = -2.0D0
         coef(3) =  0.5D0
      case default
         coef(1) =  2.8D0
         coef(2) = -2.8D0
         coef(3) =  1.2D0
         coef(4) = -0.2D0
   end select
end subroutine aspc_coeffs

end module scf_extrapolation
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
