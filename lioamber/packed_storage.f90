#include "datatypes/datatypes.fh"
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
!%% PACKED_STORAGE.F90 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
! This two subroutines are intended to facilitate the passage from a matrix and!
! a vector with the same information (the vector has it in what is known as    !
! "packed storage" or SP). The matrix must be symetric for packed storage to   !
! be used, and this routines only support real values.                         !
! Subroutines included are:                                                    !
! * spunpack                                                                   !
! * spunpack_rho                                                               !
! * sprepack                                                                   !
! * spunpack_rtc                                                               !
! * sprepack_ctr                                                               !
!                                                                              !
! NOTE: If Vector is originally of size > NM*(NM+1)/2, then calling the        !
! subroutine with "Vector(i0)" will make it work with the positions of the     !
! original vector that go from i0 to i0+NM*(NM+1)/2-1. (something similar may  !
! work with the variable 'Matrix' but it will probably be more intrincated).   !
!                                                                              !
! STORAGE SCHEME UPLO=U                                                        !
!  | 1  7  8 |                                                                 !
!  |(7) 2  9 |   <=>   ( 1 , 7 , 2 , 8 , 9 , 3 )                               !
!  |(8)(9) 3 |                                                                 !
! STORAGE SCHEME UPLO=L                                                        !
!  | 1 (7)(8)|                                                                 !
!  | 7  2 (9)|   <=>   ( 1 , 7 , 8 , 2 , 9 , 3 )                               !
!  | 8  9  3 |                                                                 !
!                                                                              !
! For more information, visit:                                                 !
!   (*) http://www.netlib.org/lapack/lug/node123.html                          !
!   (*) http://www.netlib.org/lapack/lug/node24.html                           !
! 04/2014 || F.F.R                                                             !
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!

subroutine spunpack(UPLO, NM, Vector, Matrix)
    use lio_interface
    implicit none
    character(len=1)    :: UPLO
    integer,intent(in)  :: NM
    LIODBLE ,intent(in)  :: Vector(NM*(NM+1)/2)
    LIODBLE ,intent(out) :: Matrix(NM,NM)
    integer, parameter  :: TILE = 32
    integer             :: ii, jj, idx, base, ib, jb, iend, jend

    if (UPLO.eq.'U') then
        do jj = 1, NM
        do ii = 1, jj
            idx = ii + (jj*(jj-1)/2)
            Matrix(ii,jj) = Vector(idx)
            Matrix(jj,ii) = Vector(idx)
        enddo
        enddo

    else if (UPLO.eq.'L') then
        if (NM < 128) then
            do jj = 1, NM
                base = (2*NM - jj) * (jj - 1) / 2
                Matrix(jj, jj) = Vector(base + jj)
                do ii = jj + 1, NM
                    Matrix(ii, jj) = Vector(base + ii)
                    Matrix(jj, ii) = Vector(base + ii)
                enddo
            enddo
        else
            ! Pass 1: stride-1 read of Vector and stride-1 write of lower triangle.
            !$omp parallel do default(none) shared(NM, Vector, Matrix) &
            !$omp private(jj, ii, base) schedule(guided)
            do jj = 1, NM
                base = (2*NM - jj) * (jj - 1) / 2
                do ii = jj, NM
                    Matrix(ii, jj) = Vector(base + ii)
                enddo
            enddo
            !$omp end parallel do

            ! Pass 2: cache-tiled mirror of lower triangle into upper triangle.
            !$omp parallel do default(none) shared(NM, Matrix) &
            !$omp private(jb, ib, jend, iend, jj, ii) schedule(guided)
            do jb = 1, NM, TILE
                jend = min(jb + TILE - 1, NM)
                do ib = 1, jb - 1, TILE
                    iend = min(ib + TILE - 1, NM)
                    do jj = jb, jend
                        do ii = ib, iend
                            Matrix(ii, jj) = Matrix(jj, ii)
                        enddo
                    enddo
                enddo
                do jj = jb, jend
                    do ii = jb, jj - 1
                        Matrix(ii, jj) = Matrix(jj, ii)
                    enddo
                enddo
            enddo
            !$omp end parallel do
        endif

    else
        write(*,*) 'spunpack: Wrong value in UPLO.'
    endif

    return
end subroutine spunpack

subroutine spunpack_rho(UPLO, NM, Vector, Matrix)
    use lio_interface
    implicit none
    character(len=1)     :: UPLO
    integer, intent(in)  :: NM
    LIODBLE , intent(in)  :: Vector(NM*(NM+1)/2)
    LIODBLE , intent(out) :: Matrix(NM,NM)
    integer, parameter   :: TILE = 32
    integer              :: ii, jj, idx, base, ib, jb, iend, jend

    if (UPLO.eq.'U') then
        do jj = 1, NM
            do ii = 1, jj - 1
               idx = ii + (jj*(jj-1)/2)
               Matrix(ii,jj) = Vector(idx)/2
               Matrix(jj,ii) = Vector(idx)/2
            enddo
               idx = jj + (jj*(jj-1)/2)
               Matrix(jj,jj) = Vector(idx)
        enddo
    else if (UPLO.eq.'L') then
        if (NM < 128) then
            do jj = 1, NM
                base = (2*NM - jj) * (jj - 1) / 2
                Matrix(jj, jj) = Vector(base + jj)
                do ii = jj + 1, NM
                    Matrix(ii, jj) = Vector(base + ii) * 0.5D0
                    Matrix(jj, ii) = Matrix(ii, jj)
                enddo
            enddo
        else
            ! Pass 1: stride-1 unpack of lower triangle (off-diagonals halved).
            !$omp parallel do default(none) shared(NM, Vector, Matrix) &
            !$omp private(jj, ii, base) schedule(guided)
            do jj = 1, NM
                base = (2*NM - jj) * (jj - 1) / 2
                Matrix(jj, jj) = Vector(base + jj)
                do ii = jj + 1, NM
                    Matrix(ii, jj) = Vector(base + ii) * 0.5D0
                enddo
            enddo
            !$omp end parallel do

            ! Pass 2: cache-tiled mirror of lower triangle into upper triangle.
            !$omp parallel do default(none) shared(NM, Matrix) &
            !$omp private(jb, ib, jend, iend, jj, ii) schedule(guided)
            do jb = 1, NM, TILE
                jend = min(jb + TILE - 1, NM)
                do ib = 1, jb - 1, TILE
                    iend = min(ib + TILE - 1, NM)
                    do jj = jb, jend
                        do ii = ib, iend
                            Matrix(ii, jj) = Matrix(jj, ii)
                        enddo
                    enddo
                enddo
                do jj = jb, jend
                    do ii = jb, jj - 1
                        Matrix(ii, jj) = Matrix(jj, ii)
                    enddo
                enddo
            enddo
            !$omp end parallel do
        endif
    else
        write(*,*) 'spunpack_rho: Wrong value in UPLO.'
    endif

    return
end subroutine spunpack_rho

subroutine sprepack(UPLO, NM, Vector, Matrix)
    use lio_interface
    implicit none
    character(len=1)    :: UPLO
    integer,intent(in)  :: NM
    LIODBLE ,intent(in)  :: Matrix(NM, NM)
    LIODBLE ,intent(out) :: Vector(NM*(NM+1)/2)
    integer             :: ii, jj, idx, base

    if (UPLO.eq.'U') then
        do jj = 1, NM
        do ii = 1, jj
            idx = ii + (jj*(jj-1)/2)
            Vector(idx) = Matrix(ii,jj)
        enddo
        enddo
    else if (UPLO.eq.'L') then
        if (NM < 128) then
            do jj = 1, NM
                base = (2*NM - jj) * (jj - 1) / 2
                do ii = jj, NM
                    Vector(base + ii) = Matrix(ii, jj)
                enddo
            enddo
        else
            !$omp parallel do default(none) shared(NM, Vector, Matrix) &
            !$omp private(jj, ii, base) schedule(guided)
            do jj = 1, NM
                base = (2*NM - jj) * (jj - 1) / 2
                do ii = jj, NM
                    Vector(base + ii) = Matrix(ii, jj)
                enddo
            enddo
            !$omp end parallel do
        endif
    else
         write(*,*) 'sprepack: Wrong value in UPLO.'
    endif

    return
end subroutine sprepack

subroutine spunpack_rtc(UPLO, NM, Vector, Matrix)
    use lio_interface
    implicit none
    character(len=1)        :: UPLO
    integer   , intent(in)  :: NM
    LIODBLE    , intent(in)  :: Vector(NM*(NM+1)/2)
    TDCOMPLEX , intent(out) :: Matrix(NM,NM)
    integer   :: ii, jj, idx, base

    if (UPLO.eq.'U') then
        do jj = 1, NM
            do ii = 1, jj - 1
                idx = ii + (jj*(jj-1)/2)
                Matrix(ii,jj) = liocmplx(Vector(idx),0.0D0)
                Matrix(ii,jj) = Matrix(ii,jj)*real(0.5D0,COMPLEX_SIZE/2)
                Matrix(jj,ii) = Matrix(ii,jj)
            enddo
            idx = ii + (ii*(ii-1)/2)
            Matrix(ii,ii) = liocmplx(Vector(idx),0.0D0)
        enddo
    else if (UPLO.eq.'L') then
        do jj = 1, NM
            base = (2*NM - jj) * (jj - 1) / 2
            Matrix(jj, jj) = liocmplx(Vector(base + jj), 0.0D0)
            do ii = jj + 1, NM
                Matrix(ii, jj) = liocmplx(Vector(base + ii) * 0.5D0, 0.0D0)
            enddo
        enddo
        do jj = 1, NM
            do ii = 1, jj - 1
                Matrix(ii, jj) = Matrix(jj, ii)
            enddo
        enddo
    else
        write(*,*) 'spunpack_rtc: Wrong value in UPLO.'
    endif
end subroutine spunpack_rtc

subroutine sprepack_ctr(UPLO,NM,Vector,Matrix)
    use lio_interface
    implicit none
    character(len=1)        :: UPLO
    integer   ,intent(in)   :: NM
    LIODBLE    , intent(out) :: Vector(NM*(NM+1)/2)
    TDCOMPLEX , intent(in)  :: Matrix(NM,NM)
    integer                 :: ii, jj, idx, base

    if (UPLO.eq.'U') then
        do jj = 1, NM
        do ii = 1, jj
           idx = ii + (jj*(jj-1)/2)
           if(ii.eq.jj) then
              Vector(idx) = real(Matrix(ii,jj))
           else
              Vector(idx) = real(Matrix(ii,jj))
              Vector(idx) = Vector(idx)*2.0D0
           endif
        enddo
        enddo
    else if (UPLO.eq.'L') then
        if (NM < 128) then
            do jj = 1, NM
                base = (2*NM - jj) * (jj - 1) / 2
                Vector(base + jj) = real(Matrix(jj, jj))
                do ii = jj + 1, NM
                    Vector(base + ii) = real(Matrix(ii, jj)) * 2.0D0
                enddo
            enddo
        else
            !$omp parallel do default(none) shared(NM, Vector, Matrix) &
            !$omp private(jj, ii, base) schedule(guided)
            do jj = 1, NM
                base = (2*NM - jj) * (jj - 1) / 2
                Vector(base + jj) = real(Matrix(jj, jj))
                do ii = jj + 1, NM
                    Vector(base + ii) = real(Matrix(ii, jj)) * 2.0D0
                enddo
            enddo
            !$omp end parallel do
        endif
    else
        write(*,*) 'spunpack_rtc: Wrong value in UPLO.'
    endif

    return
end subroutine sprepack_ctr
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
