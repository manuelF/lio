! These subroutines set matrix values or export matrix values from
! input/output arrays.
! REAL
subroutine set_r(this, matrix_in, stat)
   implicit none
   LIODBLE  , intent(in)              :: matrix_in(:,:)
   class(cumat_r), intent(inout)           :: this
   integer       , intent(inout), optional :: stat

   integer :: my_stat, ii, jj
   my_stat = 0

   if (.not. this%allocated) call this%allocate(size(matrix_in,1))

#ifdef CUBLAS
   my_stat = cublas_set_matrix(this%mat_size, this%mat_size, REAL_SIZE,   &
                               matrix_in, this%mat_size, this%cu_pointer, &
                               this%mat_size)
   if ( my_stat /= 0 ) then
      write(*,'(A)') "  ERROR - CUMATRIX_R%SET: CUBLAS set matrix failed."
      call cublas_shutdown()
   endif

   if (.not. this%gpu_only ) this%matrix = matrix_in
   this%is_upper_tri = .false.
   this%is_lower_tri = .false.
#else
   this%matrix = matrix_in
   this%is_upper_tri = .true.
   do jj = 1, this%mat_size
      do ii = jj + 1, this%mat_size
         if (abs(this%matrix(ii, jj)) > 0.0D0) then
            this%is_upper_tri = .false.
            exit
         endif
      enddo
      if (.not. this%is_upper_tri) exit
   enddo
   this%is_lower_tri = .true.
   do jj = 2, this%mat_size
      do ii = 1, jj - 1
         if (abs(this%matrix(ii, jj)) > 0.0D0) then
            this%is_lower_tri = .false.
            exit
         endif
      enddo
      if (.not. this%is_lower_tri) exit
   enddo
#endif

   if (present(stat)) stat = my_stat
end subroutine set_r

subroutine set_rp(this, pointer_in, size_in, gpu_only_in, stat)
   implicit none
   CUDAPTR, intent(in)              :: pointer_in
   integer        , intent(in)              :: size_in
   logical        , intent(in)   , optional :: gpu_only_in
   class(cumat_r) , intent(inout)           :: this
   integer        , intent(inout), optional :: stat

   integer :: my_stat

   my_stat           = 0
   this%cu_pointer   = pointer_in
   this%mat_size     = size_in
   this%gpu_only     = .true.
   this%is_upper_tri = .false.
   this%is_lower_tri = .false.
   if (present(gpu_only_in)) this%gpu_only = gpu_only_in

#ifdef CUBLAS
   if (.not. this%gpu_only) then
      if (.not. allocated(this%matrix)) allocate(this%matrix(size_in,size_in))
      my_stat = cublas_get_matrix(size_in, size_in, REAL_SIZE,           &
                                  this%cu_pointer, size_in, this%matrix, &
                                  size_in)
      if ( my_stat /= 0 ) then
         write(*,'(A)') "  ERROR - CUMATRIX_RP%SET: CUBLAS get matrix failed."
         call cublas_shutdown()
      endif
   endif
#endif

   if (present(stat)) stat = my_stat
end subroutine set_rp

! COMPLEX
subroutine set_x(this, matrix_in, stat)
   implicit none
   TDCOMPLEX     , intent(in)              :: matrix_in(:,:)
   class(cumat_x), intent(inout)           :: this
   integer       , intent(inout), optional :: stat

   integer :: my_stat
   my_stat = 0

   if (.not. this%allocated) call this%allocate(size(matrix_in,1))

#ifdef CUBLAS
   my_stat = cublas_set_matrix(this%mat_size, this%mat_size, COMPLEX_SIZE, &
                               matrix_in, this%mat_size, this%cu_pointer,  &
                               this%mat_size)
   if ( my_stat /= 0 ) then
      write(*,'(A)') "  ERROR - CUMATRIX_X%SET: CUBLAS set matrix failed."
      call cublas_shutdown()
   endif

   if (.not. this%gpu_only ) this%matrix = matrix_in
#else
   this%matrix = matrix_in
   if (maxval(abs(aimag(matrix_in))) <= real(0.0D0, COMPLEX_SIZE/2)) then
      if (.not. allocated(this%matrix_r)) then
         allocate(this%matrix_r(this%mat_size, this%mat_size))
      endif
      this%matrix_r = real(matrix_in, COMPLEX_SIZE/2)
      this%is_real  = .true.
   else
      this%is_real  = .false.
   endif
#endif

   if (present(stat)) stat = my_stat
end subroutine set_x

subroutine set_xp(this, pointer_in, size_in, gpu_only_in, stat)
   implicit none
   CUDAPTR, intent(in)              :: pointer_in
   integer        , intent(in)              :: size_in
   logical        , intent(in)   , optional :: gpu_only_in
   class(cumat_x) , intent(inout)           :: this
   integer        , intent(inout), optional :: stat

   integer :: my_stat

   my_stat         = 0
   this%cu_pointer = pointer_in
   this%mat_size   = size_in
   this%gpu_only   = .true.
   if (present(gpu_only_in)) this%gpu_only = gpu_only_in

#ifdef CUBLAS
   if (.not. this%gpu_only) then
      if (.not. allocated(this%matrix)) allocate(this%matrix(size_in,size_in))
      my_stat = cublas_get_matrix(size_in, size_in, COMPLEX_SIZE,        &
                                  this%cu_pointer, size_in, this%matrix, &
                                  size_in)
      if ( my_stat /= 0 ) then
         write(*,'(A)') "  ERROR - CUMATRIX_XP%SET: CUBLAS get matrix failed."
         call cublas_shutdown()
      endif
   endif
#endif

   if (present(stat)) stat = my_stat
end subroutine set_xp