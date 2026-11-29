! Changes the base of the input matrix, using the cumat object as the
! basechange matrix. Mode indicates whether the change is direct (dir)
! or inverse (inv).
subroutine change_base_rr(this, input_matrix, mode)
#ifdef CUBLAS
   use cublasmath, only: basechange_cublas
#else
   use mathsubs  , only: basechange_d_gemm_inplace, basechange_d_trmm_inplace
#endif
   use liosubs_math
   implicit none
   class(cumat_r)  , intent(in)    :: this
   character(len=3), intent(in)    :: mode
   LIODBLE    , intent(inout) :: input_matrix(:,:)

#ifdef CUBLAS
   input_matrix = basechange_cublas(size(input_matrix,1), input_matrix, &
                                    this%cu_pointer, mode)
#else
   ! In-place congruence (bit-identical to basechange_gemm) — avoids the
   ! allocatable function-result temporary and its copy-back on every call.
   ! When this%matrix is triangular (Cholesky X = L^(-T) / Y = L, the default
   ! orthogonalizer), two in-place DTRMMs halve the FLOPs and need no scratch.
   if (this%is_upper_tri) then
      call basechange_d_trmm_inplace(size(input_matrix,1), input_matrix, &
                                     this%matrix, 'U', mode)
   else if (this%is_lower_tri) then
      call basechange_d_trmm_inplace(size(input_matrix,1), input_matrix, &
                                     this%matrix, 'L', mode)
   else
      call basechange_d_gemm_inplace(size(input_matrix,1), input_matrix, &
                                     this%matrix, mode)
   endif
#endif

end subroutine change_base_rr

subroutine change_base_xx(this, input_matrix, mode)
#ifdef CUBLAS
   use cublasmath, only: basechange_cublas
#else
   use mathsubs  , only: basechange_gemm_inplace
#endif
   implicit none
   class(cumat_x)  , intent(in)    :: this
   character(len=3), intent(in)    :: mode
   TDCOMPLEX       , intent(inout) :: input_matrix(:,:)

#ifdef CUBLAS
   input_matrix = basechange_cublas(size(input_matrix,1), input_matrix, &
                                    this%cu_pointer, mode)
#else
   if (this%is_real) then
      call basechange_gemm_inplace(size(input_matrix,1), input_matrix, &
                                   this%matrix_r, mode)
   else
      call basechange_gemm_inplace(size(input_matrix,1), input_matrix, &
                                   this%matrix, mode)
   endif
#endif

end subroutine change_base_xx