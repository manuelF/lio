!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
! BASECHANGE - manual version -
! BASETRANSFORM PROCEDURES
!
! (1) Initialization of Matm(nnd,ndd) and Mato(nii,ndd)
! (2) First Product Mati(nni,nnd)*Umat(nnd,ndd)
! (3) Second Product Utrp(nii,nni)*Matm(nni,ndd)
!
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
function basechange_d_gemm(M,Mati,Umat,mode) result(Mato)
   implicit none
   integer         , intent(in)  :: M
   character(len=3), intent(in)  :: mode
   LIODBLE    , intent(in)  :: Umat(M,M)
   LIODBLE    , intent(in)  :: Mati(M,M)
   LIODBLE    , allocatable :: Mato(:,:)

   ! Persistent intermediate scratch. Avoids two M*M allocate/deallocate calls
   ! per invocation; Reallocated only when M grows.
   LIODBLE, allocatable, save :: Matm(:,:)
   integer,             save :: cached_M = 0

   if (cached_M /= M) then
      if (allocated(Matm)) deallocate(Matm)
      allocate(Matm(M,M))
      cached_M = M
   endif
   allocate(Mato(M,M))
   ! No zero-init needed: both DGEMMs below use beta=0 and overwrite the
   ! destination outright.

   if (mode == 'inv') then
      call DGEMM('N','N',M,M,M,1.0D0,Umat,M,Mati,M,0.0D0,Matm,M)
      call DGEMM('N','T',M,M,M,1.0D0,Matm,M,Umat,M,0.0D0,Mato,M)
   else
      call DGEMM('T','N',M,M,M,1.0D0,Umat,M,Mati,M,0.0D0,Matm,M)
      call DGEMM('N','N',M,M,M,1.0D0,Matm,M,Umat,M,0.0D0,Mato,M)
   endif
end function

!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
! In-place congruence transform: Mat <- Umat^T * Mat * Umat ('dir')
! or Mat <- Umat * Mat * Umat^T ('inv'). Bit-identical to basechange_d_gemm
! (same two DGEMM calls, same order) but writes the result straight back into
! Mat, avoiding the allocatable function-result `Mato` (one M*M allocation +
! one M*M copy at the call site) on every invocation. Valid because the second
! DGEMM's destination (Mat) is not one of its operands — A=Matm, B=Umat — so
! overwriting Mat in place cannot corrupt the product.
subroutine basechange_d_gemm_inplace(M, Mat, Umat, mode)
   implicit none
   integer         , intent(in)    :: M
   character(len=3), intent(in)    :: mode
   LIODBLE    , intent(in)    :: Umat(M,M)
   LIODBLE    , intent(inout) :: Mat(M,M)

   ! Persistent intermediate scratch, shared shape-cache with the functional
   ! form's pattern. Reallocated only when M grows.
   LIODBLE, allocatable, save :: Matm(:,:)
   integer,             save :: cached_M = 0

   if (cached_M /= M) then
      if (allocated(Matm)) deallocate(Matm)
      allocate(Matm(M,M))
      cached_M = M
   endif

   if (mode == 'inv') then
      call DGEMM('N','N',M,M,M,1.0D0,Umat,M,Mat ,M,0.0D0,Matm,M)
      call DGEMM('N','T',M,M,M,1.0D0,Matm,M,Umat,M,0.0D0,Mat ,M)
   else
      call DGEMM('T','N',M,M,M,1.0D0,Umat,M,Mat ,M,0.0D0,Matm,M)
      call DGEMM('N','N',M,M,M,1.0D0,Matm,M,Umat,M,0.0D0,Mat ,M)
   endif
end subroutine

!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
! In-place triangular congruence transform when Umat is upper ('U') or
! lower ('L') triangular (e.g. Cholesky X = L^(-T), the default in LIO).
! Computes Mat <- Umat^T * Mat * Umat ('dir') or Umat * Mat * Umat^T ('inv')
! via two in-place BLAS-3 DTRMM calls: half the FLOPs of two DGEMMs and
! zero intermediate scratch buffer.
subroutine basechange_d_trmm_inplace(M, Mat, Umat, uplo, mode)
   implicit none
   integer         , intent(in)    :: M
   character(len=1), intent(in)    :: uplo
   character(len=3), intent(in)    :: mode
   LIODBLE         , intent(in)    :: Umat(M,M)
   LIODBLE         , intent(inout) :: Mat(M,M)

   if (mode == 'inv') then
      call DTRMM('L', uplo, 'N', 'N', M, M, 1.0D0, Umat, M, Mat, M)
      call DTRMM('R', uplo, 'T', 'N', M, M, 1.0D0, Umat, M, Mat, M)
   else
      call DTRMM('L', uplo, 'T', 'N', M, M, 1.0D0, Umat, M, Mat, M)
      call DTRMM('R', uplo, 'N', 'N', M, M, 1.0D0, Umat, M, Mat, M)
   endif
end subroutine

!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
function basechange_cc_gemm(M,Mati,Umat,mode) result(Mato)
   implicit none
   integer         , intent(in)  :: M
   character(len=3), intent(in)  :: mode
   complex(kind=4) , intent(in)  :: Umat(M,M)
   complex(kind=4) , intent(in)  :: Mati(M,M)
   complex(kind=4) , allocatable :: Matm(:,:)
   complex(kind=4) , allocatable :: Mato(:,:)
   complex(kind=4)               :: alpha, beta

   allocate(Matm(M,M),Mato(M,M))
   Matm  = cmplx(0.0E0,0.0E0)
   Mato  = cmplx(0.0E0,0.0E0)
   alpha = cmplx(1.0E0,0.0E0)
   beta  = cmplx(0.0E0,0.0E0)
   if (mode == 'inv') then
      call CGEMM('N','N',M,M,M,alpha,Umat,M,Mati,M,beta,Matm,M)
      call CGEMM('N','T',M,M,M,alpha,Matm,M,Umat,M,beta,Mato,M)
   else
      call CGEMM('T','N',M,M,M,alpha,Umat,M,Mati,M,beta,Matm,M)
      call CGEMM('N','N',M,M,M,alpha,Matm,M,Umat,M,beta,Mato,M)
   endif
   deallocate(Matm)
end function

!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
function basechange_zz_gemm(M, Mati, Umat, mode) result(Mato)
   implicit none
   integer         , intent(in)  :: M
   character(len=3), intent(in)  :: mode
   complex(kind=8) , intent(in)  :: Umat(M,M)
   complex(kind=8) , intent(in)  :: Mati(M,M)
   complex(kind=8) , allocatable :: Matm(:,:)
   complex(kind=8) , allocatable :: Mato(:,:)
   complex(kind=8)               :: alpha, beta

   allocate(Matm(M,M),Mato(M,M))
   Matm  = dcmplx(0.0D0,0.0D0)
   Mato  = dcmplx(0.0D0,0.0D0)
   alpha = dcmplx(1.0D0,0.0D0)
   beta  = dcmplx(0.0D0,0.0D0)

   if (mode == 'inv') then
      call ZGEMM('N','N',M,M,M,alpha,Umat,M,Mati,M,beta,Matm,M)
      call ZGEMM('N','T',M,M,M,alpha,Matm,M,Umat,M,beta,Mato,M)
   else
      call ZGEMM('T','N',M,M,M,alpha,Umat,M,Mati,M,beta,Matm,M)
      call ZGEMM('N','N',M,M,M,alpha,Matm,M,Umat,M,beta,Mato,M)
   endif
   deallocate(Matm)
end function

!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
! In-place complex congruences (general complex Umat) with persistent scratch.
subroutine basechange_cc_gemm_inplace(M, Mat, Umat, mode)
   implicit none
   integer         , intent(in)    :: M
   character(len=3), intent(in)    :: mode
   complex(kind=4) , intent(in)    :: Umat(M,M)
   complex(kind=4) , intent(inout) :: Mat(M,M)
   complex(kind=4)                 :: alpha, beta

   complex(kind=4), allocatable, save :: Matm(:,:)
   integer,                      save :: cached_M = 0

   if (cached_M /= M) then
      if (allocated(Matm)) deallocate(Matm)
      allocate(Matm(M,M))
      cached_M = M
   endif
   alpha = cmplx(1.0E0, 0.0E0)
   beta  = cmplx(0.0E0, 0.0E0)

   if (mode == 'inv') then
      call CGEMM('N','N',M,M,M,alpha,Umat,M,Mat ,M,beta,Matm,M)
      call CGEMM('N','T',M,M,M,alpha,Matm,M,Umat,M,beta,Mat ,M)
   else
      call CGEMM('T','N',M,M,M,alpha,Umat,M,Mat ,M,beta,Matm,M)
      call CGEMM('N','N',M,M,M,alpha,Matm,M,Umat,M,beta,Mat ,M)
   endif
end subroutine

subroutine basechange_zz_gemm_inplace(M, Mat, Umat, mode)
   implicit none
   integer         , intent(in)    :: M
   character(len=3), intent(in)    :: mode
   complex(kind=8) , intent(in)    :: Umat(M,M)
   complex(kind=8) , intent(inout) :: Mat(M,M)
   complex(kind=8)                 :: alpha, beta

   complex(kind=8), allocatable, save :: Matm(:,:)
   integer,                      save :: cached_M = 0

   if (cached_M /= M) then
      if (allocated(Matm)) deallocate(Matm)
      allocate(Matm(M,M))
      cached_M = M
   endif
   alpha = dcmplx(1.0D0, 0.0D0)
   beta  = dcmplx(0.0D0, 0.0D0)

   if (mode == 'inv') then
      call ZGEMM('N','N',M,M,M,alpha,Umat,M,Mat ,M,beta,Matm,M)
      call ZGEMM('N','T',M,M,M,alpha,Matm,M,Umat,M,beta,Mat ,M)
   else
      call ZGEMM('T','N',M,M,M,alpha,Umat,M,Mat ,M,beta,Matm,M)
      call ZGEMM('N','N',M,M,M,alpha,Matm,M,Umat,M,beta,Mat ,M)
   endif
end subroutine

!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
! In-place complex congruences with purely REAL transformation matrix Umat_r:
!   Mat = R + i*I  ->  U^T*(R + i*I)*U ('dir') or U*(R + i*I)*U^T ('inv').
! Uses two real GEMMs of shapes (M,M)*(M,2*M) and (2*M,M)*(M,M) instead of
! two complex GEMMs (4x fewer FLOPs) with persistent scratch (0 heap churn).
subroutine basechange_cr_gemm_inplace(M, Mat, Umat_r, mode)
   implicit none
   integer         , intent(in)    :: M
   character(len=3), intent(in)    :: mode
   real(kind=4)    , intent(in)    :: Umat_r(M,M)
   complex(kind=4) , intent(inout) :: Mat(M,M)

   real(kind=4), allocatable, save :: B_h(:,:), T_h(:,:), T_v(:,:), O_v(:,:)
   integer,                   save :: cached_M = 0
   integer :: ii, jj

   if (cached_M /= M) then
      if (allocated(B_h)) deallocate(B_h, T_h, T_v, O_v)
      allocate(B_h(M, 2*M), T_h(M, 2*M), T_v(2*M, M), O_v(2*M, M))
      cached_M = M
   endif

   do jj = 1, M
      do ii = 1, M
         B_h(ii, jj)   = real(Mat(ii, jj))
         B_h(ii, M+jj) = aimag(Mat(ii, jj))
      enddo
   enddo

   if (mode == 'inv') then
      call SGEMM('N','N',M,2*M,M,1.0E0,Umat_r,M,B_h,M,0.0E0,T_h,M)
      do jj = 1, M
         do ii = 1, M
            T_v(ii,   jj) = T_h(ii, jj)
            T_v(M+ii, jj) = T_h(ii, M+jj)
         enddo
      enddo
      call SGEMM('N','T',2*M,M,M,1.0E0,T_v,2*M,Umat_r,M,0.0E0,O_v,2*M)
   else
      call SGEMM('T','N',M,2*M,M,1.0E0,Umat_r,M,B_h,M,0.0E0,T_h,M)
      do jj = 1, M
         do ii = 1, M
            T_v(ii,   jj) = T_h(ii, jj)
            T_v(M+ii, jj) = T_h(ii, M+jj)
         enddo
      enddo
      call SGEMM('N','N',2*M,M,M,1.0E0,T_v,2*M,Umat_r,M,0.0E0,O_v,2*M)
   endif

   do jj = 1, M
      do ii = 1, M
         Mat(ii, jj) = cmplx(O_v(ii, jj), O_v(M+ii, jj), kind=4)
      enddo
   enddo
end subroutine

subroutine basechange_zr_gemm_inplace(M, Mat, Umat_r, mode)
   implicit none
   integer         , intent(in)    :: M
   character(len=3), intent(in)    :: mode
   real(kind=8)    , intent(in)    :: Umat_r(M,M)
   complex(kind=8) , intent(inout) :: Mat(M,M)

   real(kind=8), allocatable, save :: B_h(:,:), T_h(:,:), T_v(:,:), O_v(:,:)
   integer,                   save :: cached_M = 0
   integer :: ii, jj

   if (cached_M /= M) then
      if (allocated(B_h)) deallocate(B_h, T_h, T_v, O_v)
      allocate(B_h(M, 2*M), T_h(M, 2*M), T_v(2*M, M), O_v(2*M, M))
      cached_M = M
   endif

   do jj = 1, M
      do ii = 1, M
         B_h(ii, jj)   = dble(Mat(ii, jj))
         B_h(ii, M+jj) = aimag(Mat(ii, jj))
      enddo
   enddo

   if (mode == 'inv') then
      call DGEMM('N','N',M,2*M,M,1.0D0,Umat_r,M,B_h,M,0.0D0,T_h,M)
      do jj = 1, M
         do ii = 1, M
            T_v(ii,   jj) = T_h(ii, jj)
            T_v(M+ii, jj) = T_h(ii, M+jj)
         enddo
      enddo
      call DGEMM('N','T',2*M,M,M,1.0D0,T_v,2*M,Umat_r,M,0.0D0,O_v,2*M)
   else
      call DGEMM('T','N',M,2*M,M,1.0D0,Umat_r,M,B_h,M,0.0D0,T_h,M)
      do jj = 1, M
         do ii = 1, M
            T_v(ii,   jj) = T_h(ii, jj)
            T_v(M+ii, jj) = T_h(ii, M+jj)
         enddo
      enddo
      call DGEMM('N','N',2*M,M,M,1.0D0,T_v,2*M,Umat_r,M,0.0D0,O_v,2*M)
   endif

   do jj = 1, M
      do ii = 1, M
         Mat(ii, jj) = dcmplx(O_v(ii, jj), O_v(M+ii, jj))
      enddo
   enddo
end subroutine
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
