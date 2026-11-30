!carlos: for the moment these subroutines only conmut the ON and real type matrix
subroutine Commut_data_r(this, Bmat, AB_BAmat, Nsize)

#ifdef CUBLAS
   use cublasmath, only : commutator_cublas
#endif

   implicit none
   class(operator), intent(inout) :: this
   integer, intent(in)            :: Nsize
   LIODBLE, intent(in)             :: Bmat(Nsize,Nsize)
   LIODBLE, intent(inout)           :: AB_BAmat(Nsize,Nsize)

#ifdef CUBLAS
   LIODBLE, allocatable :: Amat(:,:)
   allocate(Amat(Nsize,Nsize))
   Amat = this%data_ON
   AB_BAmat = commutator_cublas(Amat, Bmat)
#else
   ! AB_BAmat = A*B - B*A with A = F'(ON), B = P'(ON), both symmetric in the
   ! orthonormal basis. Since B*A = (A*B)^T for symmetric A,B, the second
   ! (full M^3) DGEMM is replaced by an O(M^2) antisymmetrization of the first
   ! product: AB_BAmat = AB - AB^T. Halves the commutator's BLAS-3 work.
   ! NOTE: A,B are symmetric only up to the ulp-level asymmetry left by their
   ! DGEMM base changes, so this is not bit-identical to the 2-DGEMM form.
   integer :: ii, jj
   LIODBLE :: aij, aji
   call DGEMM('N','N',Nsize,Nsize,Nsize, 1.0d0, this%data_ON, Nsize, &
              Bmat, Nsize, 0.0d0, AB_BAmat, Nsize)
   do jj = 1, Nsize
      AB_BAmat(jj,jj) = 0.0d0
      do ii = jj+1, Nsize
         aij = AB_BAmat(ii,jj)
         aji = AB_BAmat(jj,ii)
         AB_BAmat(ii,jj) = aij - aji
         AB_BAmat(jj,ii) = aji - aij
      enddo
   enddo
#endif

end subroutine Commut_data_r

! Low-rank ON-basis commutator [F', P'] for P' = Focup * C_occ * C_occ^T.
! Computes T = F' * C_occ (M x n_occ) and AB = Focup * T * C_occ^T (M x M),
! then antisymmetrizes AB - AB^T. Uses 2*n_occ/M of full DGEMM FLOPs (~2.2x
! faster on heme/fosfato) and eliminates building P'(ON) = Y^T P(AO) Y.
subroutine Commut_data_lowrank_r(this, C_occ, n_occ, Focup, AB_BAmat, Nsize)
   implicit none
   class(operator), intent(in)    :: this
   integer,         intent(in)    :: Nsize, n_occ
   LIODBLE,         intent(in)    :: Focup
   LIODBLE,         intent(in)    :: C_occ(Nsize, n_occ)
   LIODBLE,         intent(inout) :: AB_BAmat(Nsize, Nsize)

   integer :: ii, jj
   LIODBLE :: aij, aji
   LIODBLE, allocatable :: Tmat(:,:)

   if (n_occ <= 0) then
      AB_BAmat = 0.0D0
      return
   endif

   allocate(Tmat(Nsize, n_occ))
   call DGEMM('N', 'N', Nsize, n_occ, Nsize, 1.0D0, this%data_ON, Nsize, &
              C_occ, Nsize, 0.0D0, Tmat, Nsize)
   call DGEMM('N', 'T', Nsize, Nsize, n_occ, Focup, Tmat, Nsize, &
              C_occ, Nsize, 0.0D0, AB_BAmat, Nsize)
   deallocate(Tmat)

   do jj = 1, Nsize
      AB_BAmat(jj, jj) = 0.0D0
      do ii = jj + 1, Nsize
         aij = AB_BAmat(ii, jj)
         aji = AB_BAmat(jj, ii)
         AB_BAmat(ii, jj) = aij - aji
         AB_BAmat(jj, ii) = aji - aij
      enddo
   enddo
end subroutine Commut_data_lowrank_r

! Packs the strict lower triangle of AB - AB^T into packed_strict(1:N*(N-1)/2)
! using 64x64 cache blocks (OpenMP parallel over column blocks) to eliminate
! stride-M TLB/L1 misses on large basis sets.
subroutine pack_antisym_lower(Nsize, ABmat, packed_strict)
   implicit none
   integer, intent(in)  :: Nsize
   LIODBLE, intent(in)  :: ABmat(Nsize, Nsize)
   LIODBLE, intent(out) :: packed_strict(:)

   integer, parameter :: BS = 64
   integer :: jb, ib, jend, iend, jj, ii
   integer(kind=8) :: col_off, n8

   if (Nsize <= 1) return
   n8 = int(Nsize, 8)
   !$omp parallel do default(none) shared(Nsize, n8, ABmat, packed_strict) &
   !$omp private(jb, jend, ib, iend, jj, ii, col_off) schedule(guided) if(Nsize >= 128)
   do jb = 1, Nsize - 1, BS
      jend = min(jb + BS - 1, Nsize - 1)
      iend = min(jb + BS - 1, Nsize)
      do jj = jb, jend
         col_off = int(jj - 1, 8) * (2_8 * n8 - int(jj, 8) - 2_8) / 2_8
         do ii = jj + 1, iend
            packed_strict(col_off + int(ii - 1, 8)) = ABmat(ii, jj) - ABmat(jj, ii)
         enddo
      enddo
      do ib = jb + BS, Nsize, BS
         iend = min(ib + BS - 1, Nsize)
         do jj = jb, jend
            col_off = int(jj - 1, 8) * (2_8 * n8 - int(jj, 8) - 2_8) / 2_8
            do ii = ib, iend
               packed_strict(col_off + int(ii - 1, 8)) = ABmat(ii, jj) - ABmat(jj, ii)
            enddo
         enddo
      enddo
   enddo
   !$omp end parallel do
end subroutine pack_antisym_lower

! Packed strict-lower-triangle commutator [F', P'] using caller-supplied M x M
! scratch AB_work so DIIS history stores only N*(N-1)/2 entries per slot.
subroutine Commut_data_packed_r(this, Bmat, AB_work, packed_strict, Nsize)
   implicit none
   class(operator), intent(in)    :: this
   integer,         intent(in)    :: Nsize
   LIODBLE,         intent(in)    :: Bmat(Nsize, Nsize)
   LIODBLE,         intent(inout) :: AB_work(Nsize, Nsize)
   LIODBLE,         intent(out)   :: packed_strict(:)

   call DGEMM('N', 'N', Nsize, Nsize, Nsize, 1.0D0, this%data_ON, Nsize, &
              Bmat, Nsize, 0.0D0, AB_work, Nsize)
   call pack_antisym_lower(Nsize, AB_work, packed_strict)
end subroutine Commut_data_packed_r

! Low-rank packed strict-lower-triangle commutator [F', P'] for
! P' = Focup * C_occ * C_occ^T, writing directly into packed_strict.
subroutine Commut_data_lowrank_packed_r(this, C_occ, n_occ, Focup, AB_work, &
                                        packed_strict, Nsize)
   implicit none
   class(operator), intent(in)    :: this
   integer,         intent(in)    :: Nsize, n_occ
   LIODBLE,         intent(in)    :: Focup
   LIODBLE,         intent(in)    :: C_occ(Nsize, n_occ)
   LIODBLE,         intent(inout) :: AB_work(Nsize, Nsize)
   LIODBLE,         intent(out)   :: packed_strict(:)

   LIODBLE, allocatable :: Tmat(:,:)

   if (n_occ <= 0) then
      packed_strict = 0.0D0
      return
   endif

   allocate(Tmat(Nsize, n_occ))
   call DGEMM('N', 'N', Nsize, n_occ, Nsize, 1.0D0, this%data_ON, Nsize, &
              C_occ, Nsize, 0.0D0, Tmat, Nsize)
   call DGEMM('N', 'T', Nsize, Nsize, n_occ, Focup, Tmat, Nsize, &
              C_occ, Nsize, 0.0D0, AB_work, Nsize)
   deallocate(Tmat)

   call pack_antisym_lower(Nsize, AB_work, packed_strict)
end subroutine Commut_data_lowrank_packed_r

subroutine Commut_data_c(this, Bmat, AB_BAmat, Nsize)

#ifdef CUBLAS
   use cublasmath, only : commutator_cublas
#else
   use mathsubs,   only: commutator
#endif

   implicit none
   class(operator), intent(inout) :: this
   integer, intent(in)            :: Nsize

   TDCOMPLEX, intent(in)       :: Bmat(Nsize,Nsize)
   TDCOMPLEX, intent(out)      :: AB_BAmat(Nsize,Nsize)
   TDCOMPLEX, allocatable      :: ABmat(:,:)
   TDCOMPLEX, allocatable      :: BAmat(:,:)

   LIODBLE, allocatable :: Amat(:,:)

   allocate(Amat(Nsize,Nsize), ABmat(Nsize,Nsize), BAmat(Nsize,Nsize))

   Amat=this%data_ON

#ifdef CUBLAS
      AB_BAmat = commutator_cublas(Amat, Bmat)
#else
      AB_BAmat = commutator (Amat, Bmat)
#endif

end subroutine Commut_data_c
