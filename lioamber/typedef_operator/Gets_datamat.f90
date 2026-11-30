!carlos: these subroutines extract matrices from operator.
subroutine Gets_data_AO (this, Dmat)

   implicit none
   class(operator), intent(in) :: this
   LIODBLE, intent(out)         :: Dmat(:,:)

   Dmat=this%data_AO

end subroutine Gets_data_AO
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%5%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
subroutine Gets_data_ON (this, Dmat)

   implicit none
   class(operator), intent(in) :: this
   LIODBLE, intent(out)         :: Dmat(:,:)

   Dmat=this%data_ON

end subroutine Gets_data_ON
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
subroutine Gets_data_ON_packed (this, packed_lower, Nsize)

   implicit none
   class(operator), intent(in)  :: this
   integer,         intent(in)  :: Nsize
   LIODBLE,         intent(out) :: packed_lower(:)

   integer :: jj, ii
   integer(kind=8) :: col_off, n8

   n8 = int(Nsize, 8)
   !$omp parallel do default(none) shared(Nsize, n8, this, packed_lower) &
   !$omp private(jj, ii, col_off) schedule(guided) if(Nsize >= 128)
   do jj = 1, Nsize
      col_off = int(jj - 1, 8) * (2_8 * n8 - int(jj, 8)) / 2_8
      do ii = jj, Nsize
         packed_lower(col_off + int(ii, 8)) = this%data_ON(ii, jj)
      enddo
   enddo
   !$omp end parallel do

end subroutine Gets_data_ON_packed
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
subroutine Gets_dataC_AO (this, Dmat)

   implicit none
   class(operator), intent(in)  :: this
   TDCOMPLEX, intent(out)       :: Dmat(:,:)

   Dmat=this%dataC_AO

end subroutine Gets_dataC_AO
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
subroutine Gets_dataC_ON (this, Dmat)

   implicit none
   class(operator), intent(in) :: this
   TDCOMPLEX, intent(out)       :: Dmat(:,:)

   Dmat=this%dataC_ON

end subroutine Gets_dataC_ON
