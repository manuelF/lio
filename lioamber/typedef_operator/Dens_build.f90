!carlos: this subroutine builds the density matrix.
subroutine Dens_build(this, Msize, Nocup, Focup, coef_mat)
   implicit none
   class(operator), intent(inout) :: this
   integer, intent(in)            :: Msize
   integer, intent(in)            :: Nocup
   LIODBLE , intent(in)            :: Focup
   LIODBLE , intent(in)            :: coef_mat(Msize, Msize)

   integer, parameter :: TILE = 32
   integer :: ii, jj, ib, jb, iend, jend

   !  Obtains symmetric data_AO = Focup * C(:,1:Nocup) * C(:,1:Nocup)^T using
   !  DSYRK on the lower triangle (half the FLOPs of DGEMM) followed by a
   !  cache-tiled mirror into the upper triangle.
   call DSYRK('L', 'N', Msize, Nocup, Focup, coef_mat, Msize, &
              0.0D0, this%data_AO, Msize)

   if (Msize < 128) then
      do jj = 1, Msize
         do ii = 1, jj - 1
            this%data_AO(ii, jj) = this%data_AO(jj, ii)
         enddo
      enddo
   else
      !$omp parallel do default(none) shared(Msize, this) &
      !$omp private(jb, ib, jend, iend, jj, ii) schedule(guided)
      do jb = 1, Msize, TILE
         jend = min(jb + TILE - 1, Msize)
         do ib = 1, jb - 1, TILE
            iend = min(ib + TILE - 1, Msize)
            do jj = jb, jend
               do ii = ib, iend
                  this%data_AO(ii, jj) = this%data_AO(jj, ii)
               enddo
            enddo
         enddo
         do jj = jb, jend
            do ii = jb, jj - 1
               this%data_AO(ii, jj) = this%data_AO(jj, ii)
            enddo
         enddo
      enddo
      !$omp end parallel do
   endif

end subroutine Dens_build

! Builds symmetric ON-basis density data_ON = Focup * C_on(:,1:Nocup) * C_on^T
! directly via DSYRK (exact identity Y^T (X C C^T X^T) Y = C C^T since Y^T X = I,
! ~8x fewer FLOPs than BChange_AOtoON).
subroutine Dens_build_ON(this, Msize, Nocup, Focup, coef_mat)
   implicit none
   class(operator), intent(inout) :: this
   integer, intent(in)            :: Msize
   integer, intent(in)            :: Nocup
   LIODBLE, intent(in)            :: Focup
   LIODBLE, intent(in)            :: coef_mat(Msize, *)

   integer, parameter :: TILE = 32
   integer :: ii, jj, ib, jb, iend, jend

   if (allocated(this%data_ON)) then
      if (size(this%data_ON, 1) /= Msize .or. size(this%data_ON, 2) /= Msize) then
         deallocate(this%data_ON)
         allocate(this%data_ON(Msize, Msize))
      endif
   else
      allocate(this%data_ON(Msize, Msize))
   endif

   if (Nocup <= 0) then
      this%data_ON = 0.0D0
      return
   endif

   call DSYRK('L', 'N', Msize, Nocup, Focup, coef_mat, Msize, &
              0.0D0, this%data_ON, Msize)

   if (Msize < 128) then
      do jj = 1, Msize
         do ii = 1, jj - 1
            this%data_ON(ii, jj) = this%data_ON(jj, ii)
         enddo
      enddo
   else
      !$omp parallel do default(none) shared(Msize, this) &
      !$omp private(jb, ib, jend, iend, jj, ii) schedule(guided)
      do jb = 1, Msize, TILE
         jend = min(jb + TILE - 1, Msize)
         do ib = 1, jb - 1, TILE
            iend = min(ib + TILE - 1, Msize)
            do jj = jb, jend
               do ii = ib, iend
                  this%data_ON(ii, jj) = this%data_ON(jj, ii)
               enddo
            enddo
         enddo
         do jj = jb, jend
            do ii = jb, jj - 1
               this%data_ON(ii, jj) = this%data_ON(jj, ii)
            enddo
         enddo
      enddo
      !$omp end parallel do
   endif
end subroutine Dens_build_ON
