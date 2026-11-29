!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
!%% INT2 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
! 2e integrals subroutine, 2 indexes: density fitting functions.               !
!                                                                              !
! EXTERNAL INPUT: system information.                                          !
!   · ntatom: total number of atoms (QM+MM)                                    !
!   · r(ntatom,3): atoms' coordinates.                                         !
!   · d(natom,natom): distances between QM atoms.                              !
!   · rho(M,M): density matrix.                                                !
!                                                                              !
! INTERNAL INPUT: basis set information.                                       !
!   · M: number of basis functions (without contractions)                      !
!   · Md: number of auxiliary basis functions (without contractions)           !
!   · ncontd(Md): number of contractions per auxiliary function.               !
!   · ad(Md,nl): auxiliary basis function exponents.                           !
!   · cd(Md,nl): auxiliary basis function coefficients.                        !
!   · nshelld(0:3): number of auxiliary basis functions per shell (s,p,d).     !
!   · Nucd(M): atomic index corresponding to auxiliary function i.             !
!   · NORM: use custom normalization (now default and deprecated option)       !
!                                                                              !
! OUTPUTS:                                                                     !
!   · Gmat(M,M): Coulomb G matrix.                                             !
!   · Ginv(M,M): Inverted coulomb G matrix.                                    !
!                                                                              !
! Original and debugged (or supposed to): Dario Estrin Jul/1992                !
! Refactored:                             Federico Pedron Sep/2018             !
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
#include "../datatypes/datatypes.fh"
module subm_int2
   use gpu_interface
   use gpu_timers_interface
   use linalg_interface
contains
subroutine int2(Gmat, Ginv, r, d, ntatom)
   use basis_data   , only: Md, nshelld, ncontd, ad, cd, norm, Nucd, Gchol
   use liosubs_math , only: FUNCT
   use constants_mod, only: pi5

   implicit none
   integer         , intent(in) :: ntatom
   LIODBLE, intent(in) :: d(:,:), r(ntatom,3)
   LIODBLE, intent(inout) :: Gmat(:), Ginv(:)

   ! Internal variables
   LIODBLE :: Q(3), ccoef, f1, f2, sq3, uf, Z2, za, zc, Zij, t0, t1,  &
                       t2, t3, t4, t5, t6, ti, tj, tn, s0s, s1s, s2s, s3s, s4s,&
                       ps, pjs, pjp, pj2s, pis, pip, pi2s, pi3s, d1s, d2s, dd, &
                       dp, ds
   integer          :: i_ind, j_ind, ifunct, jfunct, nci, ncj, nsd, npd,&
                       ndd, l12, l34, l1, l2, l3, l4, lij, lk, Md2
   integer(kind=8)  :: k_ind, n_packed
   ! Variables for Lapack
   integer                       :: LA_INFO

   sq3 = 1.D0
   if (NORM) sq3 = sqrt(3.D0)
   nsd = nshelld(0); npd = nshelld(1); ndd = nshelld(2)
   Md2 = 2*Md
   n_packed = int(Md, 8) * int(Md + 1, 8) / 2_8

   ! Ginv is retained in the signature for compatibility; all consumers now
   ! solve directly against Gchol via dtrsv.
   if (size(Ginv) > 0) Ginv(1) = 0.0D0

   !$omp parallel do default(none) shared(n_packed, Gmat) private(k_ind)
   do k_ind = 1, n_packed
      Gmat(k_ind) = 0.0D0
   enddo
   !$omp end parallel do

   ! 2 index electron repulsion for density basis set.
   ! Distinct ifunct iterations write strictly disjoint row blocks of Gmat.
   ! First loop - (s|s)
   !$omp parallel do default(none) &
   !$omp shared(nsd, d, Nucd, ncontd, ad, cd, Gmat, Md2) &
   !$omp private(ifunct, jfunct, dd, nci, ncj, Zij, t0, t1, uf, ccoef, s0s, &
   !$omp         k_ind) schedule(guided)
   do ifunct = 1, nsd
   do jfunct = 1, ifunct
      dd = d(Nucd(ifunct), Nucd(jfunct))

      do nci = 1, ncontd(ifunct)
      do ncj = 1, ncontd(jfunct)
         Zij = ad(ifunct,nci) + ad(jfunct,ncj)
         t0  = ad(ifunct,nci) * ad(jfunct,ncj)
         t1  = sqrt(Zij) * t0

         uf    = t0 * dd / Zij
         ccoef = cd(ifunct,nci) * cd(jfunct,ncj)
         s0s   = pi5 / t1 * FUNCT(0,uf)

         k_ind = int(ifunct, 8) + int(Md2 - jfunct, 8) * int(jfunct - 1, 8) / 2_8
         Gmat(k_ind) = Gmat(k_ind) + ccoef * s0s
      enddo
      enddo
   enddo
   enddo
   !$omp end parallel do

   ! Second loop - (p|s)
   !$omp parallel do default(none) &
   !$omp shared(nsd, npd, d, r, Nucd, ncontd, ad, cd, Gmat, Md2) &
   !$omp private(ifunct, jfunct, dd, nci, ncj, Zij, t0, t1, t2, Q, uf, s1s, &
   !$omp         ccoef, l1, tn, i_ind, k_ind) schedule(guided)
   do ifunct = nsd+1, nsd+npd, 3
   do jfunct = 1    , nsd
      dd = d(Nucd(ifunct), Nucd(jfunct))

      do nci = 1, ncontd(ifunct)
      do ncj = 1, ncontd(jfunct)
         Zij = ad(ifunct,nci) + ad(jfunct,ncj)
         t0  = ad(ifunct,nci) * ad(jfunct,ncj)
         t1  = sqrt(Zij) * t0
         t2  = pi5 / t1

         Q(1) = (ad(ifunct,nci) * r(Nucd(ifunct),1) + &
                 ad(jfunct,ncj) * r(Nucd(jfunct),1)) / Zij
         Q(2) = (ad(ifunct,nci) * r(Nucd(ifunct),2) + &
                 ad(jfunct,ncj) * r(Nucd(jfunct),2)) / Zij
         Q(3) = (ad(ifunct,nci) * r(Nucd(ifunct),3) + &
                 ad(jfunct,ncj) * r(Nucd(jfunct),3)) / Zij

         uf    = t0 * dd / Zij
         s1s   = t2 * FUNCT(1,uf)
         ccoef = cd(ifunct,nci) * cd(jfunct,ncj)

         ! l1: different p in the p shell (x,y,z, respectively)
         do l1 = 1, 3
            t1 = Q(l1) - r(Nucd(ifunct),l1)
            tn = t1 * s1s

            i_ind = ifunct + l1 -1
            k_ind = int(i_ind, 8) + int(Md2 - jfunct, 8) * int(jfunct - 1, 8) / 2_8
            Gmat(k_ind) = Gmat(k_ind) + tn * ccoef
         enddo
      enddo
      enddo
   enddo
   enddo
   !$omp end parallel do

   ! Third loop - (p|p)
   !$omp parallel do default(none) &
   !$omp shared(nsd, npd, d, r, Nucd, ncontd, ad, cd, Gmat, Md2) &
   !$omp private(ifunct, jfunct, dd, nci, ncj, Zij, Z2, t0, t1, t2, Q, uf, &
   !$omp         s1s, s2s, ccoef, l1, ps, l2, tn, i_ind, j_ind, k_ind) &
   !$omp schedule(guided)
   do ifunct = nsd+1, nsd+npd, 3
   do jfunct = nsd+1, ifunct , 3
      dd = d(Nucd(ifunct), Nucd(jfunct))

      do nci = 1, ncontd(ifunct)
      do ncj = 1, ncontd(jfunct)
         Zij = ad(ifunct,nci) + ad(jfunct,ncj)
         Z2  = 2.D0 * Zij
         t0  = ad(ifunct,nci) * ad(jfunct,ncj)
         t1  = sqrt(Zij) * t0
         t2  = pi5 / t1

         Q(1) = (ad(ifunct,nci) * r(Nucd(ifunct),1) + &
                 ad(jfunct,ncj) * r(Nucd(jfunct),1)) / Zij
         Q(2) = (ad(ifunct,nci) * r(Nucd(ifunct),2) + &
                 ad(jfunct,ncj) * r(Nucd(jfunct),2)) / Zij
         Q(3) = (ad(ifunct,nci) * r(Nucd(ifunct),3) + &
                 ad(jfunct,ncj) * r(Nucd(jfunct),3)) / Zij

         uf    = t0 * dd / Zij
         s1s   = t2 * FUNCT(1,uf)
         s2s   = t2 * FUNCT(2,uf)
         ccoef = cd(ifunct,nci) * cd(jfunct,ncj)

         do l1 = 1, 3
            t1 = Q(l1) - r(Nucd(ifunct),l1)
            ps = t1 * s2s

            do l2 = 1, 3
               t1 = Q(l2) - r(Nucd(jfunct),l2)
               tn = t1 * ps
               if (l1 .eq. l2) then
                  tn = tn + s1s / Z2
               endif

               i_ind = ifunct + l1 -1
               j_ind = jfunct + l2 -1
               if (i_ind .ge. j_ind) then
                  k_ind = int(i_ind, 8) + int(Md2 - j_ind, 8) * int(j_ind - 1, 8) / 2_8
                  Gmat(k_ind) = Gmat(k_ind) + tn * ccoef
               endif
            enddo
         enddo
      enddo
      enddo
   enddo
   enddo
   !$omp end parallel do

   ! Fourth loop - (d|s)
   !$omp parallel do default(none) &
   !$omp shared(nsd, npd, Md, d, r, Nucd, ncontd, ad, cd, Gmat, Md2, sq3) &
   !$omp private(ifunct, jfunct, dd, nci, ncj, Zij, t0, t1, t2, Q, uf, s0s, &
   !$omp         s1s, s2s, ccoef, l1, ps, l2, tn, f1, l12, i_ind, k_ind) &
   !$omp schedule(guided)
   do ifunct = nsd+npd+1, Md, 6
   do jfunct = 1        , nsd
      dd = d(Nucd(ifunct), Nucd(jfunct))

      do nci = 1, ncontd(ifunct)
      do ncj = 1, ncontd(jfunct)
         Zij = ad(ifunct,nci) + ad(jfunct,ncj)
         t0  = ad(ifunct,nci) * ad(jfunct,ncj)
         t1  = sqrt(Zij) * t0
         t2  = pi5 / t1

         Q(1) = (ad(ifunct,nci) * r(Nucd(ifunct),1) + &
                 ad(jfunct,ncj) * r(Nucd(jfunct),1)) / Zij
         Q(2) = (ad(ifunct,nci) * r(Nucd(ifunct),2) + &
                 ad(jfunct,ncj) * r(Nucd(jfunct),2)) / Zij
         Q(3) = (ad(ifunct,nci) * r(Nucd(ifunct),3) + &
                 ad(jfunct,ncj) * r(Nucd(jfunct),3)) / Zij

         uf    = t0 * dd / Zij
         s0s   = t2 * FUNCT(0,uf)
         s1s   = t2 * FUNCT(1,uf) * ad(jfunct,ncj) / Zij
         s2s   = t2 * FUNCT(2,uf)
         ccoef = cd(ifunct,nci) * cd(jfunct,ncj)

         do l1 = 1, 3
            t1 = Q(l1) - r(Nucd(ifunct),l1)
            ps = t1 * s2s

            do l2 = 1, l1
               t1 = Q(l2) - r(Nucd(ifunct),l2)
               tn = t1 * ps
               f1 = 1.0D0
               if (l1 .eq. l2) then
                  tn = tn + (s0s - s1s) / (2.D0 * ad(ifunct,nci))
                  f1 = sq3
               endif

               l12   = l1 * (l1-1)/2 + l2
               i_ind = ifunct + l12 -1
               k_ind = int(i_ind, 8) + int(Md2 - jfunct, 8) * int(jfunct - 1, 8) / 2_8
               Gmat(k_ind) = Gmat(k_ind) + tn * ccoef / f1
            enddo
         enddo
      enddo
      enddo
   enddo
   enddo
   !$omp end parallel do

   ! Fifth loop - (d|p)
   !$omp parallel do default(none) &
   !$omp shared(nsd, npd, Md, d, r, Nucd, ncontd, ad, cd, Gmat, Md2, sq3) &
   !$omp private(ifunct, jfunct, dd, nci, ncj, Zij, Z2, t0, t1, t2, t3, Q, uf, &
   !$omp         s1s, s2s, s3s, ccoef, l1, pis, pi2s, l2, pjs, ds, f1, l3, &
   !$omp         tn, l12, i_ind, j_ind, k_ind) schedule(guided)
   do ifunct = nsd+npd+1, Md     , 6
   do jfunct = nsd+1    , nsd+npd, 3
      dd = d(Nucd(ifunct), Nucd(jfunct))

      do nci = 1, ncontd(ifunct)
      do ncj = 1, ncontd(jfunct)
         Zij = ad(ifunct,nci) + ad(jfunct,ncj)
         Z2  = 2.D0 * Zij
         t0  = ad(ifunct,nci) * ad(jfunct,ncj)
         t1  = sqrt(Zij) * t0
         t2  = pi5 / t1
         t3  = t0  / Zij

         Q(1) = (ad(ifunct,nci) * r(Nucd(ifunct),1) + &
                 ad(jfunct,ncj) * r(Nucd(jfunct),1)) / Zij
         Q(2) = (ad(ifunct,nci) * r(Nucd(ifunct),2) + &
                 ad(jfunct,ncj) * r(Nucd(jfunct),2)) / Zij
         Q(3) = (ad(ifunct,nci) * r(Nucd(ifunct),3) + &
                 ad(jfunct,ncj) * r(Nucd(jfunct),3)) / Zij

         uf    = t0 * dd / Zij
         s1s   = t2 * FUNCT(1,uf)
         s2s   = t2 * FUNCT(2,uf)
         s3s   = t2 * FUNCT(3,uf)
         ccoef = cd(ifunct,nci) * cd(jfunct,ncj)

         do l1 = 1, 3
            t1   = Q(l1) - r(Nucd(ifunct),l1)
            pis  = t1 * s2s
            pi2s = t1 * s3s

            do l2 = 1, l1
               t1  = Q(l2) - r(Nucd(ifunct),l2)
               pjs = t1 * s2s
               ds  = t1 * pi2s
               f1  = 1.D0

               if (l1 .eq. l2) then
                  f1 = sq3
                  ds = ds + (s1s - t3 * s2s / ad(ifunct,nci)) / &
                            (2.D0 * ad(ifunct,nci))
               endif
               ! Index of p
               do l3 = 1, 3
                  t0 = Q(l3) - r(Nucd(jfunct),l3)
                  tn = t0 * ds

                  if (l1 .eq. l3) then
                     tn = tn + pjs / Z2
                  endif
                  if (l2 .eq. l3) then
                     tn = tn + pis / Z2
                  endif
                  l12   = l1 * (l1-1)/2 + l2
                  i_ind = ifunct + l12 -1
                  j_ind = jfunct + l3  -1

                  k_ind = int(i_ind, 8) + int(Md2 - j_ind, 8) * int(j_ind - 1, 8) / 2_8
                  Gmat(k_ind) = Gmat(k_ind) + tn * ccoef / f1
               enddo
            enddo
         enddo
      enddo
      enddo
   enddo
   enddo
   !$omp end parallel do

   ! Sixth and final loop - (d|d)
   !$omp parallel do default(none) &
   !$omp shared(nsd, npd, Md, d, r, Nucd, ncontd, ad, cd, Gmat, Md2, sq3) &
   !$omp private(ifunct, jfunct, dd, nci, ncj, Zij, Z2, za, zc, t0, t1, t2, &
   !$omp         ti, tj, Q, uf, s0s, s1s, s2s, s3s, s4s, t3, t4, t5, ccoef, &
   !$omp         l1, pis, pi2s, pi3s, l2, pj2s, ds, d1s, d2s, f1, t6, lij, &
   !$omp         l3, dp, pip, pjp, lk, l4, tn, f2, l12, l34, i_ind, j_ind, &
   !$omp         k_ind) schedule(guided)
   do ifunct = nsd+npd+1, Md    , 6
   do jfunct = nsd+npd+1, ifunct, 6
      dd = d(Nucd(ifunct), Nucd(jfunct))

      do nci = 1, ncontd(ifunct)
      do ncj = 1, ncontd(jfunct)
         Zij = ad(ifunct,nci) + ad(jfunct,ncj)
         Z2  = 2.D0 * Zij
         za  = 2.D0 * ad(ifunct,nci)
         zc  = 2.D0 * ad(jfunct,ncj)
         t0  = ad(ifunct,nci) * ad(jfunct,ncj)
         t1  = sqrt(Zij) * t0
         t2  = pi5 / t1
         ti  = ad(ifunct,nci) / Zij
         tj  = ad(jfunct,ncj) / Zij

         Q(1) = ti * r(Nucd(ifunct),1) + tj * r(Nucd(jfunct),1)
         Q(2) = ti * r(Nucd(ifunct),2) + tj * r(Nucd(jfunct),2)
         Q(3) = ti * r(Nucd(ifunct),3) + tj * r(Nucd(jfunct),3)

         uf  = t0 * dd / Zij
         s0s = t2 * FUNCT(0,uf)
         s1s = t2 * FUNCT(1,uf)
         s2s = t2 * FUNCT(2,uf)
         s3s = t2 * FUNCT(3,uf)
         s4s = t2 * FUNCT(4,uf)

         t3    = (s0s - tj * s1s) / za
         t4    = (s1s - tj * s2s) / za
         t5    = (s2s - tj * s3s) / za
         ccoef = cd(ifunct,nci) * cd(jfunct,ncj)
         do l1 = 1, 3
            t1   = Q(l1) - r(Nucd(ifunct),l1)
            pis  = t1 * s2s
            pi2s = t1 * s3s
            pi3s = t1 * s4s

            do l2 = 1, l1
               t1   = Q(l2) - r(Nucd(ifunct),l2)
               pj2s = t1 * s3s
               ds   = t1 * pis
               d1s  = t1 * pi2s
               d2s  = t1 * pi3s
               f1   = 1.D0

               if (l1 .eq. l2) then
                  ds  = ds  + t3
                  d1s = d1s + t4
                  d2s = d2s + t5
                  f1  = sq3
               endif
               t6 = (ds - ti * d1s) / zc

               lij = 3
               if (ifunct .eq. jfunct) then
                  lij = l1
               endif
               do l3 = 1, lij
                  t0  = Q(l3) - r(Nucd(jfunct),l3)
                  dp  = t0 * d2s
                  pip = t0 * pi2s
                  pjp = t0 * pj2s

                  if (l1 .eq. l3) then
                     dp  = dp  + pj2s / Z2
                     pip = pip + s2s  / Z2
                  endif
                  if (l2 .eq. l3) then
                     dp  = dp  + pi2s / Z2
                     pjp = pjp + s2s  / Z2
                  endif

                  if (ifunct .eq. jfunct) then
                     lk = l1 * (l1-1)/2 - l3 * (l3-1)/2 + l2
                     lk = min(l3, lk)
                  else
                     lk = l3
                  endif
                  do l4 = 1, lk
                     t0 = Q(l4) - r(Nucd(jfunct),l4)
                     tn = t0 * dp

                     if (l1 .eq. l4) then
                        tn = tn + pjp / Z2
                     endif
                     if (l2 .eq. l4) then
                        tn = tn + pip / Z2
                     endif
                     f2 = 1.D0
                     if (l3 .eq. l4) then
                        tn = tn + t6
                        f2 = sq3
                     endif

                     l12 = l1 * (l1-1)/2 + l2
                     l34 = l3 * (l3-1)/2 + l4
                     i_ind = ifunct + l12 -1
                     j_ind = jfunct + l34 -1
                     k_ind = int(i_ind, 8) + int(Md2 - j_ind, 8) * int(j_ind - 1, 8) / 2_8
                     Gmat(k_ind) = Gmat(k_ind) + tn * ccoef / (f1 * f2)
                  enddo
               enddo
            enddo
         enddo
      enddo
      enddo
   enddo
   enddo
   !$omp end parallel do

   ! Factor G = U^T U in place directly inside Gchol (upper triangle only).
   ! Avoids allocating a second Md x Md scratch matrix and skips dpotri since
   ! all consumers (int3lu MEMO/non-MEMO and COUgradcalc) solve against Gchol
   ! directly via dtrsv.
   call g2g_timer_sum_start('G invert')
   if (allocated(Gchol)) then
      if (size(Gchol, 1) /= Md .or. size(Gchol, 2) /= Md) deallocate(Gchol)
   endif
   if (.not. allocated(Gchol)) allocate(Gchol(Md, Md))

   !$omp parallel do default(none) shared(Md, Md2, Gmat, Gchol) &
   !$omp private(ifunct, jfunct, k_ind) schedule(guided)
   do ifunct = 1, Md
      do jfunct = 1, ifunct
         k_ind = int(ifunct, 8) + int(Md2 - jfunct, 8) * int(jfunct - 1, 8) / 2_8
         Gchol(jfunct, ifunct) = Gmat(k_ind)
      enddo
   enddo
   !$omp end parallel do

   call dpotrf('U', Md, Gchol, Md, LA_INFO)
   if (LA_INFO /= 0) then
      write(*,*) 'int2: Cholesky factorization of G failed, INFO=', LA_INFO
      stop 1
   endif

   call g2g_timer_sum_stop('G invert')
   return
end subroutine
end module subm_int2
!%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%!
