!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
 interface basechange_gemm
    module procedure basechange_d_gemm
    module procedure basechange_cc_gemm
    module procedure basechange_zz_gemm
 end interface

 interface basechange_gemm_inplace
    module procedure basechange_d_gemm_inplace
    module procedure basechange_cc_gemm_inplace
    module procedure basechange_zz_gemm_inplace
    module procedure basechange_cr_gemm_inplace
    module procedure basechange_zr_gemm_inplace
 end interface
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
