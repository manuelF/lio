!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
subroutine Gets_orthog_2m( this, method_id, maxval_ld, Xmat, Ymat )
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!

   use liosubs_math, only: purge_zeros_m
   implicit none
   class(sop), intent(in)  :: this
   integer   , intent(in)  :: method_id
   LIODBLE    , intent(in)  :: maxval_ld
   LIODBLE    , intent(out) :: Xmat(:,:)
   LIODBLE    , intent(out) :: Ymat(:,:)

   LIODBLE    , allocatable :: Gmat_li(:,:), Ginv_li(:,:), Wmat(:,:)
   logical                 :: error_found
   integer                 :: N, jj


!  Checks and preps
!------------------------------------------------------------------------------!
   if ( this%Nbasis <= 0 ) then
      print*, "ERROR INSIDE Gets_orthog_2m: overlap matrix was never set"
      print*, "ABORTING RUN"; stop
   endif

   N = this%Nbasis
   error_found = .false.
   error_found = (error_found).or.( N /= size(Xmat,1) )
   error_found = (error_found).or.( N /= size(Xmat,2) )
   error_found = (error_found).or.( N /= size(Ymat,1) )
   error_found = (error_found).or.( N /= size(Ymat,2) )

   allocate( Gmat_li(N, N), Ginv_li(N, N) )

   Gmat_li = this%Gmat
   Ginv_li = this%Ginv
   call this%Drop_ldvals( maxval_ld, Gmat_li, Ginv_li )


!  Returns the appropriate basis matrix (note: Ytrp = Xinv).
!  Gmat_li and Ginv_li are diagonal: scale columns of Umat in O(N^2) and finish
!  with a single BLAS-3 DGEMM instead of two full N^3 matmuls.
!------------------------------------------------------------------------------!
   select case (method_id)
      case (0)
!        Use last method saved inside the object
         Xmat = this%Xmat
         Ymat = this%Ymat

      case (1)
!        Cholesky Decomposition: S = Y * Yt = L * Lt
         allocate( Wmat(N, N) )
         do jj = 1, N
            Wmat(:, jj) = this%Umat(:, jj) * Ginv_li(jj, jj)
         enddo
         call dgemm('N', 'N', N, N, N, 1.0d0, Wmat, N, this%Vtrp, N, &
                    0.0d0, Xmat, N)
         do jj = 1, N
            Wmat(:, jj) = this%Umat(:, jj) * Gmat_li(jj, jj)
         enddo
         call dgemm('N', 'N', N, N, N, 1.0d0, Wmat, N, this%Vtrp, N, &
                    0.0d0, Ymat, N)
         deallocate( Wmat )

      case (2)
!        Symmetric/Lowdin Orthogonalization: S = Y * Yt = (U*sq*Ut)*(U*sq*Ut)
         allocate( Wmat(N, N) )
         do jj = 1, N
            Wmat(:, jj) = this%Umat(:, jj) * Ginv_li(jj, jj)
         enddo
         call dgemm('N', 'T', N, N, N, 1.0d0, Wmat, N, this%Umat, N, &
                    0.0d0, Xmat, N)
         do jj = 1, N
            Wmat(:, jj) = this%Umat(:, jj) * Gmat_li(jj, jj)
         enddo
         call dgemm('N', 'T', N, N, N, 1.0d0, Wmat, N, this%Umat, N, &
                    0.0d0, Ymat, N)
         deallocate( Wmat )

      case (3)
!        Canonical Orthogonalization: S = Y * Yt = (U*sq)*(sq*Ut)
         do jj = 1, N
            Xmat(:, jj) = this%Umat(:, jj) * Ginv_li(jj, jj)
            Ymat(:, jj) = this%Umat(:, jj) * Gmat_li(jj, jj)
         enddo

      case default
         print*,"ERROR INSIDE Gets_orthog_2m: wrong method_id=", method_id
         print*,"ABORTING RUN"; stop

   end select

   call purge_zeros_m( 1.0d-10, Xmat )
   call purge_zeros_m( 1.0d-10, Ymat )

end subroutine Gets_orthog_2m
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
! Fast direct Cholesky orthogonalization (S = L * L^T, Y = L lower triangular,
! X = L^(-T) upper triangular) via DPOTRF + DTRTRI. Avoids the full O(M^3)
! DGESDD SVD and avoids allocating the 8 internal M x M matrices in `sop`.
! Falls back (ok = .false.) if S is numerically rank-deficient / not SPD.
subroutine Gets_cholesky_2m( this, Smat, Xmat, Ymat, ok )
   use liosubs_math, only: purge_zeros_m
   implicit none
   class(sop), intent(inout) :: this
   LIODBLE   , intent(in)    :: Smat(:,:)
   LIODBLE   , intent(out)   :: Xmat(:,:)
   LIODBLE   , intent(out)   :: Ymat(:,:)
   logical   , intent(out)   :: ok

   integer :: N, ii, jj, info

   N = size(Smat, 1)
   ok = .false.
   if (N <= 0) return

   ! Copy lower triangle of Smat into Ymat, zero strict upper triangle.
   !$omp parallel do default(none) shared(N, Smat, Ymat) private(ii, jj) &
   !$omp schedule(guided) if(N >= 256)
   do jj = 1, N
      do ii = 1, jj - 1
         Ymat(ii, jj) = 0.0d0
      enddo
      do ii = jj, N
         Ymat(ii, jj) = Smat(ii, jj)
      enddo
   enddo
   !$omp end parallel do

   call dpotrf('L', N, Ymat, N, info)
   if (info /= 0) return

   ! Copy lower triangle L into Xmat and invert in-place via DTRTRI -> L^(-1).
   !$omp parallel do default(none) shared(N, Xmat, Ymat) private(ii, jj) &
   !$omp schedule(guided) if(N >= 256)
   do jj = 1, N
      do ii = 1, jj - 1
         Xmat(ii, jj) = 0.0d0
      enddo
      do ii = jj, N
         Xmat(ii, jj) = Ymat(ii, jj)
      enddo
   enddo
   !$omp end parallel do

   call dtrtri('L', 'N', N, Xmat, N, info)
   if (info /= 0) return

   ! Transpose lower-triangular L^(-1) to upper-triangular Xmat = L^(-T)
   ! and zero strict lower triangle.
   !$omp parallel do default(none) shared(N, Xmat) private(ii, jj) &
   !$omp schedule(guided) if(N >= 256)
   do jj = 1, N
      do ii = jj + 1, N
         Xmat(jj, ii) = Xmat(ii, jj)
         Xmat(ii, jj) = 0.0d0
      enddo
   enddo
   !$omp end parallel do

   call purge_zeros_m( 1.0d-10, Xmat )
   call purge_zeros_m( 1.0d-10, Ymat )
   this%Nbasis = N
   ok = .true.
end subroutine Gets_cholesky_2m

!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
! Fast direct symmetric Lowdin orthogonalization (S = U * Lambda * U^T,
! X = S^(-1/2) = U * Lambda^(-1/2) * U^T, Y = S^(1/2) = U * Lambda^(1/2) * U^T)
! using symmetric DSYEVD instead of DPOTRF + full DGESDD SVD (~6-15x faster).
subroutine Gets_lowdin_2m( this, Smat, Xmat, Ymat )
   use linear_algebra, only: matrix_diagon
   use liosubs_math  , only: purge_zeros_m
   implicit none
   class(sop), intent(inout) :: this
   LIODBLE   , intent(in)    :: Smat(:,:)
   LIODBLE   , intent(out)   :: Xmat(:,:)
   LIODBLE   , intent(out)   :: Ymat(:,:)

   integer :: N, jj
   LIODBLE :: s_val, inv_s
   LIODBLE, allocatable :: Umat(:,:), Wmat(:,:), evals(:)

   N = size(Smat, 1)
   allocate(Umat(N, N), Wmat(N, N), evals(N))
   call matrix_diagon(Smat, Umat, evals)

   do jj = 1, N
      if (evals(jj) > 0.0d0) then
         s_val = sqrt(evals(jj))
         inv_s = 1.0d0 / s_val
      else
         s_val = 0.0d0
         inv_s = 0.0d0
      endif
      Wmat(:, jj) = Umat(:, jj) * inv_s
   enddo
   call dgemm('N', 'T', N, N, N, 1.0d0, Wmat, N, Umat, N, 0.0d0, Xmat, N)

   do jj = 1, N
      if (evals(jj) > 0.0d0) then
         s_val = sqrt(evals(jj))
      else
         s_val = 0.0d0
      endif
      Wmat(:, jj) = Umat(:, jj) * s_val
   enddo
   call dgemm('N', 'T', N, N, N, 1.0d0, Wmat, N, Umat, N, 0.0d0, Ymat, N)

   deallocate(Umat, Wmat, evals)
   call purge_zeros_m( 1.0d-10, Xmat )
   call purge_zeros_m( 1.0d-10, Ymat )
   this%Nbasis = N
end subroutine Gets_lowdin_2m

!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
subroutine Destroy_sop( this )
   implicit none
   class(sop), intent(inout) :: this

   if (allocated(this%Smat)) deallocate(this%Smat)
   if (allocated(this%Lmat)) deallocate(this%Lmat)
   if (allocated(this%Umat)) deallocate(this%Umat)
   if (allocated(this%Utrp)) deallocate(this%Utrp)
   if (allocated(this%Vmat)) deallocate(this%Vmat)
   if (allocated(this%Vtrp)) deallocate(this%Vtrp)
   if (allocated(this%Gmat)) deallocate(this%Gmat)
   if (allocated(this%Ginv)) deallocate(this%Ginv)
   if (allocated(this%Xmat)) deallocate(this%Xmat)
   if (allocated(this%Xtrp)) deallocate(this%Xtrp)
   if (allocated(this%Ymat)) deallocate(this%Ymat)
   if (allocated(this%Ytrp)) deallocate(this%Ytrp)
   this%Nbasis    = 0
   this%method_id = 0
end subroutine Destroy_sop
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
