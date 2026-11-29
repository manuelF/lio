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
