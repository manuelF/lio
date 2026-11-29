! Grabs an input matrix (CPU) and multiplies with current cumat
! storing the result in mat_result.
subroutine multiply_r(this, output_matrix, input_matrix)
#ifdef CUBLAS
   use cublasmath, only: cumxp_r
#endif
   
   implicit none
   class(cumat_r), intent(in)    :: this
   LIODBLE  , intent(in)    :: input_matrix(:,:)
   LIODBLE  , intent(inout) :: output_matrix(:,:)

   integer :: mat_size1, mat_size2
   
   mat_size1 = size(input_matrix,1)
   mat_size2 = size(input_matrix,2)
   
#ifdef CUBLAS
   if (mat_size2 == mat_size1) then
      call cumxp_r(input_matrix, this%cu_pointer, output_matrix, mat_size1)
   else
      call DGEMM('N','N', mat_size1, mat_size2, mat_size1, 1.0d0, &
                 this%matrix, mat_size1, input_matrix, mat_size1, &
                 0.0d0, output_matrix, mat_size1)
   endif
#else
   ! DTRMM when triangular (Cholesky X = L^(-T), 2x fewer FLOPs), otherwise
   ! DGEMM (beats gfortran's internal matmul by 3-5x at SCF/TD sizes).
   if (this%is_upper_tri) then
      output_matrix = input_matrix
      call DTRMM('L', 'U', 'N', 'N', mat_size1, mat_size2, 1.0d0, &
                 this%matrix, mat_size1, output_matrix, mat_size1)
   else if (this%is_lower_tri) then
      output_matrix = input_matrix
      call DTRMM('L', 'L', 'N', 'N', mat_size1, mat_size2, 1.0d0, &
                 this%matrix, mat_size1, output_matrix, mat_size1)
   else
      call DGEMM('N','N', mat_size1, mat_size2, mat_size1, 1.0d0, &
                 this%matrix, mat_size1, input_matrix, mat_size1, &
                 0.0d0, output_matrix, mat_size1)
   endif
#endif

end subroutine multiply_r

subroutine multiply_x(this, output_matrix, input_matrix)
#ifdef CUBLAS
   use cublasmath, only: cumxp
#endif
      
   implicit none
   class(cumat_x), intent(in)    :: this
   TDCOMPLEX     , intent(in)    :: input_matrix(:,:)
   TDCOMPLEX     , intent(inout) :: output_matrix(:,:)

   integer :: mat_size1, mat_size2
   
   mat_size1 = size(input_matrix,1)
   mat_size2 = size(input_matrix,2)

#ifdef CUBLAS
   call cumxp(input_matrix, this%cu_pointer, output_matrix, mat_size1)
#else
   output_matrix = matmul(this%matrix, input_matrix)
#endif

end subroutine multiply_x