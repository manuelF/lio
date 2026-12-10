#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "lio_boys_hermite.cuh"
#include "lio_fmm_mm.cuh"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using namespace lio_cuda;

namespace {

constexpr int kMmFrcTile = 128;
constexpr int kNucFrcTile = 64;
constexpr int kAuxFrcTile = 64;
constexpr int kAux2cFrcTile = 64;
constexpr int kMpStride = 208;  // [px, py, pz, p, flags, q0(35), qx(56), qy(56), qz(56)] -> 5+35+168 = 208 floats!
// Exact ratio pref_3c / pref_v = (2 * pi^(5/2) / p) / (2 * pi / p) = pi^(3/2) = kPi32!

// 1a. QM-QM nuclear repulsion gradient
__global__ void k_frc_enuc(
    int natom,
    const double* __restrict__ rqm,
    const double* __restrict__ iz,
    double* __restrict__ dxyzqm) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= natom) return;
  double xi = rqm[3 * i + 0], yi = rqm[3 * i + 1], zi = rqm[3 * i + 2];
  double z_i = iz[i];
  double gx = 0.0, gy = 0.0, gz = 0.0;
  for (int j = 0; j < natom; ++j) {
    if (j == i) continue;
    double dx = xi - rqm[3 * j + 0];
    double dy = yi - rqm[3 * j + 1];
    double dz = zi - rqm[3 * j + 2];
    double d2 = dx * dx + dy * dy + dz * dz;
    double fac = (z_i * iz[j]) / (d2 * sqrt(d2));
    gx -= fac * dx;
    gy -= fac * dy;
    gz -= fac * dz;
  }
  atomicAdd(&dxyzqm[3 * i + 0], gx);
  atomicAdd(&dxyzqm[3 * i + 1], gy);
  atomicAdd(&dxyzqm[3 * i + 2], gz);
}

// 1b. QM-MM nuclear repulsion gradient (1 thread per MM atom!)
__global__ void k_frc_ens(
    int natom,
    int nsol,
    const double* __restrict__ rqm,
    const double* __restrict__ iz,
    const double* __restrict__ rmm,
    const double* __restrict__ qmm,
    double* __restrict__ dxyzqm,
    double* __restrict__ dxyzcl) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= nsol) return;
  double q = qmm[c];
  if (q == 0.0) return;
  double cx = rmm[3 * c + 0], cy = rmm[3 * c + 1], cz = rmm[3 * c + 2];
  double clx = 0.0, cly = 0.0, clz = 0.0;
  for (int a = 0; a < natom; ++a) {
    double dx = rqm[3 * a + 0] - cx;
    double dy = rqm[3 * a + 1] - cy;
    double dz = rqm[3 * a + 2] - cz;
    double d2 = fmax(dx * dx + dy * dy + dz * dz, 1.0e-30);
    double fac = (iz[a] * q) / (d2 * sqrt(d2));
    double fx = fac * dx, fy = fac * dy, fz = fac * dz;
    atomicAdd(&dxyzqm[3 * a + 0], -fx);
    atomicAdd(&dxyzqm[3 * a + 1], -fy);
    atomicAdd(&dxyzqm[3 * a + 2], -fz);
    clx += fx;
    cly += fy;
    clz += fz;
  }
  dxyzcl[3 * c + 0] = clx;
  dxyzcl[3 * c + 1] = cly;
  dxyzcl[3 * c + 2] = clz;
}

// 2. 2-Center Auxiliary Metric Gradient (-0.5 * af^T (dG/dR) af) in exact FP64
__global__ void k_frc_aux_2c(
    int n_cd,
    int normalize,
    const double* __restrict__ rqm,
    const double* __restrict__ af,
    const int32_t* __restrict__ at_a,
    const int32_t* __restrict__ at_b,
    const int32_t* __restrict__ la_arr,
    const int32_t* __restrict__ lb_arr,
    const int32_t* __restrict__ fa0_arr,
    const int32_t* __restrict__ fb0_arr,
    const int32_t* __restrict__ same_sh_arr,
    const double* __restrict__ al_arr,
    const double* __restrict__ be_arr,
    const double* __restrict__ pref_arr,
    double* __restrict__ dxyzqm) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_cd) return;

  const int aa = at_a[idx];
  const int ab = at_b[idx];
  if (aa == ab) return;  // Same-atom 2c pair gradient cancels identically (dA + dB = 0)!

  const int la = la_arr[idx];
  const int lb = lb_arr[idx];
  const int fa0 = fa0_arr[idx];
  const int fb0 = fb0_arr[idx];
  const double sym_fac = same_sh_arr[idx] ? 1.0 : 2.0;
  const double al = al_arr[idx];
  const double be = be_arr[idx];
  const double pref = pref_arr[idx];
  const double eta = (al * be) / (al + be);

  const double rx = rqm[3 * aa + 0] - rqm[3 * ab + 0];
  const double ry = rqm[3 * aa + 1] - rqm[3 * ab + 1];
  const double rz = rqm[3 * aa + 2] - rqm[3 * ab + 2];

  double r_tab[56];
  hermite_r_3d_f64(la + lb + 1, eta, rx, ry, rz, pref, r_tab);

  const double inv_2a = 0.5 / al;
  const double inv_2b = 0.5 / be;
  const int deg_a = kAngDeg[la];
  const int deg_b = kAngDeg[lb];
  double gx = 0.0, gy = 0.0, gz = 0.0;

  for (int ia = 0; ia < deg_a; ++ia) {
    int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
    double sa = comp_axial_scale(la, ia, normalize);
    double af_a = af[fa0 + ia];
    int tax[2], tay[2], taz[2];
    double cax[2], cay[2], caz[2];
    int nax = sc_terms_1d(ix, inv_2a, tax, cax);
    int nay = sc_terms_1d(iy, inv_2a, tay, cay);
    int naz = sc_terms_1d(izp, inv_2a, taz, caz);

    for (int ib = 0; ib < deg_b; ++ib) {
      int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
      double w_ab = -0.5 * af_a * af[fb0 + ib] * sym_fac * (sa * comp_axial_scale(lb, ib, normalize));
      if (w_ab == 0.0) continue;
      int tbx[2], tby[2], tbz[2];
      double cbx[2], cby[2], cbz[2];
      int nbx = sc_terms_1d(jx, inv_2b, tbx, cbx);
      int nby = sc_terms_1d(jy, inv_2b, tby, cby);
      int nbz = sc_terms_1d(jz, inv_2b, tbz, cbz);

      for (int ax = 0; ax < nax; ++ax) {
        for (int ay = 0; ay < nay; ++ay) {
          for (int az = 0; az < naz; ++az) {
            double ca = w_ab * cax[ax] * cay[ay] * caz[az];
            for (int bx = 0; bx < nbx; ++bx) {
              for (int by = 0; by < nby; ++by) {
                for (int bz = 0; bz < nbz; ++bz) {
                  int tp = tbx[bx], up = tby[by], vp = tbz[bz];
                  double sign = ((tp + up + vp) & 1) ? -1.0 : 1.0;
                  double wt = ca * sign * cbx[bx] * cby[by] * cbz[bz];
                  int tt = tax[ax] + tp, uu = tay[ay] + up, vv = taz[az] + vp;
                  gx += wt * r_tab[tuv_idx(tt + 1, uu, vv)];
                  gy += wt * r_tab[tuv_idx(tt, uu + 1, vv)];
                  gz += wt * r_tab[tuv_idx(tt, uu, vv + 1)];
                }
              }
            }
          }
        }
      }
    }
  }

  atomicAdd(&dxyzqm[3 * aa + 0], gx);
  atomicAdd(&dxyzqm[3 * aa + 1], gy);
  atomicAdd(&dxyzqm[3 * aa + 2], gz);
  atomicAdd(&dxyzqm[3 * ab + 0], -gx);
  atomicAdd(&dxyzqm[3 * ab + 1], -gy);
  atomicAdd(&dxyzqm[3 * ab + 2], -gz);
}

// 2b. Direct 2D Auxiliary 2-Center Metric Gradient (-sum_{i in A} sum_{j not in A} af_i af_j dG_ij/dR_i) in exact FP64!
// Requires ZERO g2_* pair lists (scales effortlessly to 642+ atoms / 25,000+ aux prims with < 8 KB shared mem).
__global__ void __launch_bounds__(128)
k_frc_aux_2c_direct(
    int k_aux,
    int normalize,
    const double* __restrict__ rqm,
    const double* __restrict__ af,
    const int32_t* __restrict__ aux_at_c,
    const int32_t* __restrict__ aux_lc,
    const int32_t* __restrict__ aux_fc0,
    const double* __restrict__ aux_gamma,
    const double* __restrict__ aux_cc_over_g,
    double* __restrict__ dxyzqm) {
  __shared__ double s_rx[kAux2cFrcTile];
  __shared__ double s_ry[kAux2cFrcTile];
  __shared__ double s_rz[kAux2cFrcTile];
  __shared__ double s_gam[kAux2cFrcTile];
  __shared__ int32_t s_at[kAux2cFrcTile];
  __shared__ int32_t s_lc[kAux2cFrcTile];
  __shared__ double s_qec[kAux2cFrcTile][10];

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  bool active = false;
  int aa = 0, la = 0;
  double al = 1.0, rax = 0.0, ray = 0.0, raz = 0.0;
  double qa[10];
  #pragma unroll
  for (int q = 0; q < 10; ++q) qa[q] = 0.0;

  if (i < k_aux) {
    aa = aux_at_c[i];
    la = aux_lc[i];
    const int fa0 = aux_fc0[i];
    al = aux_gamma[i];
    // Include -1.0 (from -0.5 * 2 for ordered pairs) * kPi5 * (ca / al) in bra moments (bra sign +1)!
    const double fac_a = -kPi5 * aux_cc_over_g[i];
    const double inv_2a = 0.5 / al;
    rax = rqm[3 * aa + 0];
    ray = rqm[3 * aa + 1];
    raz = rqm[3 * aa + 2];

    if (la == 0) {
      qa[0] = af[fa0] * fac_a;
      active = (qa[0] != 0.0);
    } else if (la == 1) {
      const double f = inv_2a * fac_a;  // Bra sign is (+1)^1 = +1
      qa[3] = af[fa0 + 0] * f;
      qa[2] = af[fa0 + 1] * f;
      qa[1] = af[fa0 + 2] * f;
      active = (qa[1] != 0.0 || qa[2] != 0.0 || qa[3] != 0.0);
    } else {
      const double i2a2 = inv_2a * inv_2a;
      const double sc_ax = normalize ? kInvSqrt3 : 1.0;
      const double w0 = af[fa0 + 0] * sc_ax * fac_a;
      const double w1 = af[fa0 + 1] * fac_a;
      const double w2 = af[fa0 + 2] * sc_ax * fac_a;
      const double w3 = af[fa0 + 3] * fac_a;
      const double w4 = af[fa0 + 4] * fac_a;
      const double w5 = af[fa0 + 5] * sc_ax * fac_a;
      qa[0] = (w0 + w2 + w5) * inv_2a;
      qa[9] = w0 * i2a2;
      qa[8] = w1 * i2a2;
      qa[6] = w2 * i2a2;
      qa[7] = w3 * i2a2;
      qa[5] = w4 * i2a2;
      qa[4] = w5 * i2a2;
      active = (w0 != 0.0 || w1 != 0.0 || w2 != 0.0 || w3 != 0.0 || w4 != 0.0 || w5 != 0.0);
    }
  }

  double gx = 0.0, gy = 0.0, gz = 0.0;
  const int n_a_hi = active ? tuv_offset(la + 2) : 0;

  for (int j0 = 0; j0 < k_aux; j0 += kAux2cFrcTile) {
    int tile_n = k_aux - j0;
    if (tile_n > kAux2cFrcTile) tile_n = kAux2cFrcTile;

    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int j = j0 + t;
      int ab = aux_at_c[j];
      int lb = aux_lc[j];
      int fb0 = aux_fc0[j];
      double be = aux_gamma[j];
      double cb_g = aux_cc_over_g[j];
      s_at[t] = ab;
      s_lc[t] = lb;
      s_gam[t] = be;
      s_rx[t] = rqm[3 * ab + 0];
      s_ry[t] = rqm[3 * ab + 1];
      s_rz[t] = rqm[3 * ab + 2];
      #pragma unroll
      for (int q = 0; q < 10; ++q) s_qec[t][q] = 0.0;
      const double inv_2b = 0.5 / be;
      if (lb == 0) {
        s_qec[t][0] = af[fb0] * cb_g;
      } else if (lb == 1) {
        const double f = -inv_2b * cb_g;  // Ket sign is (-1)^1 = -1
        s_qec[t][3] = af[fb0 + 0] * f;
        s_qec[t][2] = af[fb0 + 1] * f;
        s_qec[t][1] = af[fb0 + 2] * f;
      } else {
        const double i2b2 = inv_2b * inv_2b;
        const double sc_ax = normalize ? kInvSqrt3 : 1.0;
        const double w0 = af[fb0 + 0] * sc_ax * cb_g;
        const double w1 = af[fb0 + 1] * cb_g;
        const double w2 = af[fb0 + 2] * sc_ax * cb_g;
        const double w3 = af[fb0 + 3] * cb_g;
        const double w4 = af[fb0 + 4] * cb_g;
        const double w5 = af[fb0 + 5] * sc_ax * cb_g;
        s_qec[t][0] = (w0 + w2 + w5) * inv_2b;
        s_qec[t][9] = w0 * i2b2;
        s_qec[t][8] = w1 * i2b2;
        s_qec[t][6] = w2 * i2b2;
        s_qec[t][7] = w3 * i2b2;
        s_qec[t][5] = w4 * i2b2;
        s_qec[t][4] = w5 * i2b2;
      }
    }
    __syncthreads();

    if (active) {
      double r_tab[56];
      double rb[20];
      for (int t = 0; t < tile_n; ++t) {
        if (s_at[t] == aa) continue;
        const int lb = s_lc[t];
        if (lb == 0 && s_qec[t][0] == 0.0) continue;
        const double be = s_gam[t];
        const double apb = al + be;
        const double eta = (al * be) / apb;
        const double inv_sq = rsqrt(apb);
        hermite_r_3d_f64(
            la + lb + 1, eta,
            rax - s_rx[t], ray - s_ry[t], raz - s_rz[t],
            inv_sq, r_tab);

        if (lb == 0) {
          const double w0 = s_qec[t][0];
          for (int k = 0; k < n_a_hi; ++k) rb[k] = w0 * r_tab[k];
        } else if (lb == 1) {
          const double w1 = s_qec[t][1], w2 = s_qec[t][2], w3 = s_qec[t][3];
          int h_i = 0;
          for (int tot = 0; tot <= la + 1; ++tot) {
            for (int ti = 0; ti <= tot; ++ti) {
              for (int ui = 0; ui <= tot - ti; ++ui) {
                const int vi = tot - ti - ui;
                rb[h_i++] = w1 * r_tab[tuv_idx(ti, ui, vi + 1)]
                          + w2 * r_tab[tuv_idx(ti, ui + 1, vi)]
                          + w3 * r_tab[tuv_idx(ti + 1, ui, vi)];
              }
            }
          }
        } else {
          const double w0 = s_qec[t][0], w4 = s_qec[t][4], w5 = s_qec[t][5], w6 = s_qec[t][6];
          const double w7 = s_qec[t][7], w8 = s_qec[t][8], w9 = s_qec[t][9];
          int h_i = 0;
          for (int tot = 0; tot <= la + 1; ++tot) {
            for (int ti = 0; ti <= tot; ++ti) {
              for (int ui = 0; ui <= tot - ti; ++ui) {
                const int vi = tot - ti - ui;
                rb[h_i++] = w0 * r_tab[tuv_idx(ti, ui, vi)]
                          + w4 * r_tab[tuv_idx(ti, ui, vi + 2)]
                          + w5 * r_tab[tuv_idx(ti, ui + 1, vi + 1)]
                          + w6 * r_tab[tuv_idx(ti, ui + 2, vi)]
                          + w7 * r_tab[tuv_idx(ti + 1, ui, vi + 1)]
                          + w8 * r_tab[tuv_idx(ti + 1, ui + 1, vi)]
                          + w9 * r_tab[tuv_idx(ti + 2, ui, vi)];
              }
            }
          }
        }

        if (la == 0) {
          gx += qa[0] * rb[3];
          gy += qa[0] * rb[2];
          gz += qa[0] * rb[1];
        } else if (la == 1) {
          gx += qa[3] * rb[9] + qa[2] * rb[8] + qa[1] * rb[7];
          gy += qa[3] * rb[8] + qa[2] * rb[6] + qa[1] * rb[5];
          gz += qa[3] * rb[7] + qa[2] * rb[5] + qa[1] * rb[4];
        } else {
          // 7 nonzero Hermite moments of la == 2: (0,0,0), (0,0,2), (0,1,1), (0,2,0), (1,0,1), (1,1,0), (2,0,0)
          gx += qa[0] * rb[tuv_idx(1, 0, 0)]
              + qa[4] * rb[tuv_idx(1, 0, 2)]
              + qa[5] * rb[tuv_idx(1, 1, 1)]
              + qa[6] * rb[tuv_idx(1, 2, 0)]
              + qa[7] * rb[tuv_idx(2, 0, 1)]
              + qa[8] * rb[tuv_idx(2, 1, 0)]
              + qa[9] * rb[tuv_idx(3, 0, 0)];
          gy += qa[0] * rb[tuv_idx(0, 1, 0)]
              + qa[4] * rb[tuv_idx(0, 1, 2)]
              + qa[5] * rb[tuv_idx(0, 2, 1)]
              + qa[6] * rb[tuv_idx(0, 3, 0)]
              + qa[7] * rb[tuv_idx(1, 1, 1)]
              + qa[8] * rb[tuv_idx(1, 2, 0)]
              + qa[9] * rb[tuv_idx(2, 1, 0)];
          gz += qa[0] * rb[tuv_idx(0, 0, 1)]
              + qa[4] * rb[tuv_idx(0, 0, 3)]
              + qa[5] * rb[tuv_idx(0, 1, 2)]
              + qa[6] * rb[tuv_idx(0, 2, 1)]
              + qa[7] * rb[tuv_idx(1, 0, 2)]
              + qa[8] * rb[tuv_idx(1, 1, 1)]
              + qa[9] * rb[tuv_idx(2, 0, 1)];
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    atomicAdd(&dxyzqm[3 * aa + 0], gx);
    atomicAdd(&dxyzqm[3 * aa + 1], gy);
    atomicAdd(&dxyzqm[3 * aa + 2], gz);
  }
}

// Helper: build density-contracted Hermite multipoles (Q_e0, Q_dx, Q_dy, Q_dz) for one AO pair!
__device__ __forceinline__ void build_pair_multipoles(
    int la, int lb, int fa0, int fb0, int m_funcs, int normalize,
    double al, double be, double sym_fac, double pref_st,
    const double* __restrict__ ex,
    const double* __restrict__ ey,
    const double* __restrict__ ez,
    const double* __restrict__ rho_tot,
    const double* __restrict__ neg_w,
    bool do_st,
    double& gx_st, double& gy_st, double& gz_st,
    double* __restrict__ q0,
    double* __restrict__ qx,
    double* __restrict__ qy,
    double* __restrict__ qz) {
  const int l_ab = la + lb;
  const int n_lo = tuv_offset(l_ab + 1);
  const int n_hi = tuv_offset(l_ab + 2);
  for (int i = 0; i < n_lo; ++i) q0[i] = 0.0;
  for (int i = 0; i < n_hi; ++i) { qx[i] = 0.0; qy[i] = 0.0; qz[i] = 0.0; }
  gx_st = 0.0; gy_st = 0.0; gz_st = 0.0;

  const int deg_a = kAngDeg[la];
  const int deg_b = kAngDeg[lb];
  const double be2 = be * be;

  for (int ia = 0; ia < deg_a; ++ia) {
    int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
    double sa = comp_axial_scale(la, ia, normalize);
    int fa = fa0 + ia;

    for (int ib = 0; ib < deg_b; ++ib) {
      int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
      double sab = sa * comp_axial_scale(lb, ib, normalize);
      int fb = fb0 + ib;

      double pw = rho_tot[fa * m_funcs + fb] * sym_fac;
      double wp = pw * sab;

      if (do_st) {
        double ww = neg_w[fa * m_funcs + fb] * sym_fac;
        double ws = ww * pref_st * sab;
        double wt = pw * pref_st * sab;

        double sx = ex[e1d_idx(ix, jx, 0)];
        double sy = ey[e1d_idx(iy, jy, 0)];
        double sz = ez[e1d_idx(izp, jz, 0)];
        double dsx = da_e1d(ex, al, ix, jx, 0);
        double dsy = da_e1d(ey, al, iy, jy, 0);
        double dsz = da_e1d(ez, al, izp, jz, 0);

        double sx_p2 = ex[e1d_idx(ix, jx + 2, 0)];
        double sy_p2 = ey[e1d_idx(iy, jy + 2, 0)];
        double sz_p2 = ez[e1d_idx(izp, jz + 2, 0)];
        double sx_m2 = (jx >= 2) ? ex[e1d_idx(ix, jx - 2, 0)] : 0.0;
        double sy_m2 = (jy >= 2) ? ey[e1d_idx(iy, jy - 2, 0)] : 0.0;
        double sz_m2 = (jz >= 2) ? ez[e1d_idx(izp, jz - 2, 0)] : 0.0;

        double dsx_p2 = da_e1d(ex, al, ix, jx + 2, 0);
        double dsy_p2 = da_e1d(ey, al, iy, jy + 2, 0);
        double dsz_p2 = da_e1d(ez, al, izp, jz + 2, 0);
        double dsx_m2 = (jx >= 2) ? da_e1d(ex, al, ix, jx - 2, 0) : 0.0;
        double dsy_m2 = (jy >= 2) ? da_e1d(ey, al, iy, jy - 2, 0) : 0.0;
        double dsz_m2 = (jz >= 2) ? da_e1d(ez, al, izp, jz - 2, 0) : 0.0;

        double tx = be * (double)(2 * jx + 1) * sx - 2.0 * be2 * sx_p2 - 0.5 * (double)(jx * (jx - 1)) * sx_m2;
        double ty = be * (double)(2 * jy + 1) * sy - 2.0 * be2 * sy_p2 - 0.5 * (double)(jy * (jy - 1)) * sy_m2;
        double tz = be * (double)(2 * jz + 1) * sz - 2.0 * be2 * sz_p2 - 0.5 * (double)(jz * (jz - 1)) * sz_m2;

        double dtx = be * (double)(2 * jx + 1) * dsx - 2.0 * be2 * dsx_p2 - 0.5 * (double)(jx * (jx - 1)) * dsx_m2;
        double dty = be * (double)(2 * jy + 1) * dsy - 2.0 * be2 * dsy_p2 - 0.5 * (double)(jy * (jy - 1)) * dsy_m2;
        double dtz = be * (double)(2 * jz + 1) * dsz - 2.0 * be2 * dsz_p2 - 0.5 * (double)(jz * (jz - 1)) * dsz_m2;

        gx_st += ws * (dsx * sy * sz) + wt * (dtx * sy * sz + dsx * ty * sz + dsx * sy * tz);
        gy_st += ws * (sx * dsy * sz) + wt * (tx * dsy * sz + sx * dty * sz + sx * dsy * tz);
        gz_st += ws * (sx * sy * dsz) + wt * (tx * sy * dsz + sx * ty * dsz + sx * sy * dtz);
      }

      if (wp == 0.0) continue;

      for (int t = 0; t <= ix + jx + 1; ++t) {
        double ex0 = (t <= ix + jx) ? ex[e1d_idx(ix, jx, t)] : 0.0;
        double dax = da_e1d(ex, al, ix, jx, t);
        for (int u = 0; u <= iy + jy + 1; ++u) {
          if (t + u > l_ab + 1) break;
          double ey0 = (u <= iy + jy) ? ey[e1d_idx(iy, jy, u)] : 0.0;
          double day = da_e1d(ey, al, iy, jy, u);
          for (int v = 0; v <= izp + jz + 1; ++v) {
            if (t + u + v > l_ab + 1) break;
            double ez0 = (v <= izp + jz) ? ez[e1d_idx(izp, jz, v)] : 0.0;
            double daz = da_e1d(ez, al, izp, jz, v);
            int hi_i = tuv_idx(t, u, v);
            if (t <= ix + jx && u <= iy + jy && v <= izp + jz) {
              q0[hi_i] += wp * (ex0 * ey0 * ez0);
            }
            if (u <= iy + jy && v <= izp + jz) {
              qx[hi_i] += wp * (dax * ey0 * ez0);
            }
            if (t <= ix + jx && v <= izp + jz) {
              qy[hi_i] += wp * (ex0 * day * ez0);
            }
            if (t <= ix + jx && u <= iy + jy) {
              qz[hi_i] += wp * (ex0 * ey0 * daz);
            }
          }
        }
      }
    }
  }
}

// 3a. Exact FP64 1e Gradients (dS, dT, dV_nuc) + Single-Pass Pair Multipole Cache!
// Computes hermite_e_1d_f64 + build_pair_multipoles ONCE per pair and writes compact FP32
// multipoles to `mp_buf` (fits in L2 cache!) so k_frc_ao_vmm & k_frc_ao_3c do ZERO E_1d work!
__global__ void __launch_bounds__(128)
k_frc_ao_st_vnuc(
    int n_pairs,
    int natom,
    int m_funcs,
    int normalize,
    double rmax,
    const double* __restrict__ rqm,
    const double* __restrict__ iz,
    const double* __restrict__ rho_tot,
    const double* __restrict__ neg_w,
    const int32_t* __restrict__ at_a_arr,
    const int32_t* __restrict__ at_b_arr,
    const int32_t* __restrict__ la_arr,
    const int32_t* __restrict__ lb_arr,
    const int32_t* __restrict__ fa0_arr,
    const int32_t* __restrict__ fb0_arr,
    const int32_t* __restrict__ same_sh_arr,
    const double* __restrict__ al_arr,
    const double* __restrict__ be_arr,
    const double* __restrict__ cacb_arr,
    double* __restrict__ dxyzqm,
    float* __restrict__ mp_buf) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;

  __shared__ double s_nx[kNucFrcTile];
  __shared__ double s_ny[kNucFrcTile];
  __shared__ double s_nz[kNucFrcTile];
  __shared__ double s_iz[kNucFrcTile];
  __shared__ double s_gnx[kNucFrcTile];
  __shared__ double s_gny[kNucFrcTile];
  __shared__ double s_gnz[kNucFrcTile];

  bool active_vnuc = false;
  int aa = 0, ab = 0, l_ab = 0, n_hi = 0;
  double p = 1.0, px = 0.0, py = 0.0, pz = 0.0;
  double q0_v[35], qx_v[56], qy_v[56], qz_v[56];

  if (idx < n_pairs) {
    float* mp = mp_buf + (size_t)idx * kMpStride;
    const double cacb = cacb_arr[idx];
    if (cacb == 0.0) {
      mp[4] = 0.0f;
    } else {
      aa = at_a_arr[idx];
      ab = at_b_arr[idx];
      const double al = al_arr[idx];
      const double be = be_arr[idx];
      p = al + be;
      const double inv_p = 1.0 / p;
      const double inv_2p = 0.5 * inv_p;
      const double rax = rqm[3 * aa + 0], ray = rqm[3 * aa + 1], raz = rqm[3 * aa + 2];
      const double rbx = rqm[3 * ab + 0], rby = rqm[3 * ab + 1], rbz = rqm[3 * ab + 2];
      const double dx = rax - rbx, dy = ray - rby, dz = raz - rbz;
      const double mu_d2 = (al * be * inv_p) * (dx * dx + dy * dy + dz * dz);
      const int fl_vmm = (mu_d2 < 45.0) ? 1 : 0;
      const int fl_3c = (mu_d2 < rmax) ? 2 : 0;
      int flags = fl_vmm | fl_3c;
      if (flags == 0) {
        mp[4] = 0.0f;
      } else {
        const int la = la_arr[idx];
        const int lb = lb_arr[idx];
        l_ab = la + lb;
        const int fa0 = fa0_arr[idx];
        const int fb0 = fb0_arr[idx];
        const double sym_fac = same_sh_arr[idx] ? 1.0 : 2.0;
        const double kab = exp(-mu_d2);
        px = (al * rax + be * rbx) * inv_p;
        py = (al * ray + be * rby) * inv_p;
        pz = (al * raz + be * rbz) * inv_p;
        const double pref_st = cacb * kab * (kPi32 / (p * sqrt(p)));
        const double pref_v = cacb * kab * (2.0 * kPi * inv_p);

        double ex[160], ey[160], ez[160];
        hermite_e_1d_f64(la + 1, lb + 2, px - rax, px - rbx, inv_2p, ex);
        hermite_e_1d_f64(la + 1, lb + 2, py - ray, py - rby, inv_2p, ey);
        hermite_e_1d_f64(la + 1, lb + 2, pz - raz, pz - rbz, inv_2p, ez);

        double gx_st, gy_st, gz_st;
        build_pair_multipoles(
            la, lb, fa0, fb0, m_funcs, normalize, al, be, sym_fac, pref_st,
            ex, ey, ez, rho_tot, neg_w, (fl_vmm && (aa != ab)),
            gx_st, gy_st, gz_st, q0_v, qx_v, qy_v, qz_v);

        if (fl_vmm && (aa != ab)) {
          atomicAdd(&dxyzqm[3 * aa + 0], gx_st);
          atomicAdd(&dxyzqm[3 * aa + 1], gy_st);
          atomicAdd(&dxyzqm[3 * aa + 2], gz_st);
          atomicAdd(&dxyzqm[3 * ab + 0], -gx_st);
          atomicAdd(&dxyzqm[3 * ab + 1], -gy_st);
          atomicAdd(&dxyzqm[3 * ab + 2], -gz_st);
        }

        const int n_lo = tuv_offset(l_ab + 1);
        n_hi = tuv_offset(l_ab + 2);
        double qmax = 0.0;
        for (int i = 0; i < n_lo; ++i) {
          q0_v[i] *= pref_v;
          qmax = fmax(qmax, fabs(q0_v[i]));
          mp[5 + i] = (float)q0_v[i];
        }
        for (int i = 0; i < n_hi; ++i) {
          qx_v[i] *= pref_v;
          qy_v[i] *= pref_v;
          qz_v[i] *= pref_v;
          qmax = fmax(qmax, fmax(fabs(qx_v[i]), fmax(fabs(qy_v[i]), fabs(qz_v[i]))));
          mp[40 + i] = (float)qx_v[i];
          mp[96 + i] = (float)qy_v[i];
          mp[152 + i] = (float)qz_v[i];
        }
        if (qmax < 1.0e-14) {
          flags = 0;
        }
        mp[0] = (float)px;
        mp[1] = (float)py;
        mp[2] = (float)pz;
        mp[3] = (float)p;
        mp[4] = (float)flags;
        active_vnuc = (flags & 1) != 0;
      }
    }
  }

  double rn_sum[56];
  if (active_vnuc) {
    for (int i = 0; i < n_hi; ++i) rn_sum[i] = 0.0;
  }

  // Shared-memory tiled nuclear loop: eliminates global FP64 atomic contention on large natom (642+ atoms)!
  for (int a0 = 0; a0 < natom; a0 += kNucFrcTile) {
    int tile_n = natom - a0;
    if (tile_n > kNucFrcTile) tile_n = kNucFrcTile;
    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int a = a0 + t;
      s_nx[t] = rqm[3 * a + 0];
      s_ny[t] = rqm[3 * a + 1];
      s_nz[t] = rqm[3 * a + 2];
      s_iz[t] = iz[a];
      s_gnx[t] = 0.0;
      s_gny[t] = 0.0;
      s_gnz[t] = 0.0;
    }
    __syncthreads();

    if (active_vnuc) {
      double r_nuc[56];
      const int start_off = threadIdx.x % tile_n;
      for (int step = 0; step < tile_n; ++step) {
        int tl = start_off + step;
        if (tl >= tile_n) tl -= tile_n;
        double z = s_iz[tl];
        if (z == 0.0) continue;
        hermite_r_3d_f64(l_ab + 1, p, px - s_nx[tl], py - s_ny[tl], pz - s_nz[tl], 1.0, r_nuc);
        for (int i = 0; i < n_hi; ++i) rn_sum[i] -= z * r_nuc[i];
        double gnx = 0.0, gny = 0.0, gnz = 0.0;
        int m_i = 0;
        for (int tot = 0; tot <= l_ab; ++tot) {
          for (int t = 0; t <= tot; ++t) {
            for (int u = 0; u <= tot - t; ++u) {
              int v = tot - t - u;
              double qm = q0_v[m_i++];
              gnx += qm * r_nuc[tuv_idx(t + 1, u, v)];
              gny += qm * r_nuc[tuv_idx(t, u + 1, v)];
              gnz += qm * r_nuc[tuv_idx(t, u, v + 1)];
            }
          }
        }
        atomicAdd(&s_gnx[tl], z * gnx);
        atomicAdd(&s_gny[tl], z * gny);
        atomicAdd(&s_gnz[tl], z * gnz);
      }
    }
    __syncthreads();

    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int a = a0 + t;
      if (s_gnx[t] != 0.0) atomicAdd(&dxyzqm[3 * a + 0], s_gnx[t]);
      if (s_gny[t] != 0.0) atomicAdd(&dxyzqm[3 * a + 1], s_gny[t]);
      if (s_gnz[t] != 0.0) atomicAdd(&dxyzqm[3 * a + 2], s_gnz[t]);
    }
    __syncthreads();
  }

  if (active_vnuc) {
    double gax = 0.0, gay = 0.0, gaz = 0.0;
    for (int i = 0; i < n_hi; ++i) {
      gax += qx_v[i] * rn_sum[i];
      gay += qy_v[i] * rn_sum[i];
      gaz += qz_v[i] * rn_sum[i];
    }
    double ngcx = 0.0, ngcy = 0.0, ngcz = 0.0;
    int m_i = 0;
    for (int tot = 0; tot <= l_ab; ++tot) {
      for (int t = 0; t <= tot; ++t) {
        for (int u = 0; u <= tot - t; ++u) {
          int v = tot - t - u;
          double qm = q0_v[m_i++];
          ngcx += qm * rn_sum[tuv_idx(t + 1, u, v)];
          ngcy += qm * rn_sum[tuv_idx(t, u + 1, v)];
          ngcz += qm * rn_sum[tuv_idx(t, u, v + 1)];
        }
      }
    }
    atomicAdd(&dxyzqm[3 * aa + 0], gax);
    atomicAdd(&dxyzqm[3 * aa + 1], gay);
    atomicAdd(&dxyzqm[3 * aa + 2], gaz);
    atomicAdd(&dxyzqm[3 * ab + 0], -gax + ngcx);
    atomicAdd(&dxyzqm[3 * ab + 1], -gay + ngcy);
    atomicAdd(&dxyzqm[3 * ab + 2], -gaz + ngcz);
  }
}

// Compile-time register-only helper for dV_mm across one shared-memory MM tile!
template <int L_AB>
__device__ __forceinline__ void accum_frc_vmm_tile_t(
    int tile_n, int start_off, float pf, float pxf, float pyf, float pzf,
    const float* __restrict__ sx, const float* __restrict__ sy,
    const float* __restrict__ sz, const float* __restrict__ sq,
    const float* __restrict__ q0_f,
    double* __restrict__ rmm_sum,
    float* __restrict__ s_dcl_x, float* __restrict__ s_dcl_y, float* __restrict__ s_dcl_z) {
  constexpr int N_HI = tuv_offset(L_AB + 2);
  float acc_r[N_HI];
  #pragma unroll
  for (int i = 0; i < N_HI; ++i) acc_r[i] = 0.0f;

  for (int step = 0; step < tile_n; ++step) {
    int tl = start_off + step;
    if (tl >= tile_n) tl -= tile_n;
    float q = sq[tl];
    if (q == 0.0f) continue;
    float r_m[N_HI];
    hermite_r_3d_f32_t<L_AB + 1>(pf, pxf - sx[tl], pyf - sy[tl], pzf - sz[tl], 1.0f, r_m);
    #pragma unroll
    for (int i = 0; i < N_HI; ++i) acc_r[i] -= q * r_m[i];

    float gcx = 0.0f, gcy = 0.0f, gcz = 0.0f;
    int m_i = 0;
    #pragma unroll
    for (int tot = 0; tot <= L_AB; ++tot) {
      #pragma unroll
      for (int t = 0; t <= tot; ++t) {
        #pragma unroll
        for (int u = 0; u <= tot - t; ++u) {
          const int v = tot - t - u;
          float qm = q0_f[m_i++];
          gcx = fmaf(qm, r_m[tuv_idx(t + 1, u, v)], gcx);
          gcy = fmaf(qm, r_m[tuv_idx(t, u + 1, v)], gcy);
          gcz = fmaf(qm, r_m[tuv_idx(t, u, v + 1)], gcz);
        }
      }
    }
    atomicAdd(&s_dcl_x[tl], q * gcx);
    atomicAdd(&s_dcl_y[tl], q * gcy);
    atomicAdd(&s_dcl_z[tl], q * gcz);
  }
  #pragma unroll
  for (int i = 0; i < N_HI; ++i) rmm_sum[i] += (double)acc_r[i];
}

// 3b. Ultra-fast 2D-split register-only MM Point-Charge Gradient Kernel!
// Reads precomputed multipoles from L2-cached `mp_buf` -> ZERO E_1d, ZERO rho_tot reads!
__global__ void __launch_bounds__(128)
k_frc_ao_vmm(
    int n_pairs,
    int nsol,
    int n_splits,
    const double* __restrict__ rmm,
    const double* __restrict__ qmm,
    const int32_t* __restrict__ at_a_arr,
    const int32_t* __restrict__ at_b_arr,
    const int32_t* __restrict__ la_arr,
    const int32_t* __restrict__ lb_arr,
    const float* __restrict__ mp_buf,
    double* __restrict__ dxyzqm,
    double* __restrict__ dxyzcl) {
  __shared__ float s_mm_x[kMmFrcTile];
  __shared__ float s_mm_y[kMmFrcTile];
  __shared__ float s_mm_z[kMmFrcTile];
  __shared__ float s_mm_q[kMmFrcTile];
  __shared__ float s_dcl_x[kMmFrcTile];
  __shared__ float s_dcl_y[kMmFrcTile];
  __shared__ float s_dcl_z[kMmFrcTile];

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int split = blockIdx.y;
  const int chunk = (nsol + n_splits - 1) / n_splits;
  const int m_begin = split * chunk;
  int m_end = m_begin + chunk;
  if (m_end > nsol) m_end = nsol;
  if (m_begin >= m_end) return;

  bool active = false;
  int aa = 0, ab = 0, l_ab = 0;
  float pf = 2.0f, pxf = 0.0f, pyf = 0.0f, pzf = 0.0f;
  float q0_f32[35];
  const float* mp = (idx < n_pairs) ? (mp_buf + (size_t)idx * kMpStride) : nullptr;

  if (idx < n_pairs) {
    int flags = (int)mp[4];
    if (flags & 1) {
      active = true;
      aa = at_a_arr[idx];
      ab = at_b_arr[idx];
      l_ab = la_arr[idx] + lb_arr[idx];
      pxf = mp[0]; pyf = mp[1]; pzf = mp[2]; pf = mp[3];
      int n_lo = tuv_offset(l_ab + 1);
      for (int i = 0; i < n_lo; ++i) q0_f32[i] = mp[5 + i];
    }
  }

  const int n_hi = active ? tuv_offset(l_ab + 2) : 0;
  double rmm_sum[56];
  for (int i = 0; i < n_hi; ++i) rmm_sum[i] = 0.0;

  for (int m0 = m_begin; m0 < m_end; m0 += kMmFrcTile) {
    int tile_n = m_end - m0;
    if (tile_n > kMmFrcTile) tile_n = kMmFrcTile;
    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int c = m0 + t;
      s_mm_x[t] = (float)rmm[3 * c + 0];
      s_mm_y[t] = (float)rmm[3 * c + 1];
      s_mm_z[t] = (float)rmm[3 * c + 2];
      s_mm_q[t] = (float)qmm[c];
      s_dcl_x[t] = 0.0f;
      s_dcl_y[t] = 0.0f;
      s_dcl_z[t] = 0.0f;
    }
    __syncthreads();

    if (active) {
      int start_off = threadIdx.x % tile_n;
      switch (l_ab) {
        case 0: accum_frc_vmm_tile_t<0>(tile_n, start_off, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, q0_f32, rmm_sum, s_dcl_x, s_dcl_y, s_dcl_z); break;
        case 1: accum_frc_vmm_tile_t<1>(tile_n, start_off, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, q0_f32, rmm_sum, s_dcl_x, s_dcl_y, s_dcl_z); break;
        case 2: accum_frc_vmm_tile_t<2>(tile_n, start_off, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, q0_f32, rmm_sum, s_dcl_x, s_dcl_y, s_dcl_z); break;
        case 3: accum_frc_vmm_tile_t<3>(tile_n, start_off, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, q0_f32, rmm_sum, s_dcl_x, s_dcl_y, s_dcl_z); break;
        default: accum_frc_vmm_tile_t<4>(tile_n, start_off, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, q0_f32, rmm_sum, s_dcl_x, s_dcl_y, s_dcl_z); break;
      }
    }
    __syncthreads();

    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int c = m0 + t;
      if (s_dcl_x[t] != 0.0f) atomicAdd(&dxyzcl[3 * c + 0], (double)s_dcl_x[t]);
      if (s_dcl_y[t] != 0.0f) atomicAdd(&dxyzcl[3 * c + 1], (double)s_dcl_y[t]);
      if (s_dcl_z[t] != 0.0f) atomicAdd(&dxyzcl[3 * c + 2], (double)s_dcl_z[t]);
    }
    __syncthreads();
  }

  if (active) {
    double gax = 0.0, gay = 0.0, gaz = 0.0;
    for (int i = 0; i < n_hi; ++i) {
      gax += (double)mp[40 + i] * rmm_sum[i];
      gay += (double)mp[96 + i] * rmm_sum[i];
      gaz += (double)mp[152 + i] * rmm_sum[i];
    }
    double ngcx = 0.0, ngcy = 0.0, ngcz = 0.0;
    int m_i = 0;
    for (int tot = 0; tot <= l_ab; ++tot) {
      for (int t = 0; t <= tot; ++t) {
        for (int u = 0; u <= tot - t; ++u) {
          int v = tot - t - u;
          double qm = (double)q0_f32[m_i++];
          ngcx += qm * rmm_sum[tuv_idx(t + 1, u, v)];
          ngcy += qm * rmm_sum[tuv_idx(t, u + 1, v)];
          ngcz += qm * rmm_sum[tuv_idx(t, u, v + 1)];
        }
      }
    }
    atomicAdd(&dxyzqm[3 * aa + 0], gax);
    atomicAdd(&dxyzqm[3 * aa + 1], gay);
    atomicAdd(&dxyzqm[3 * aa + 2], gaz);
    atomicAdd(&dxyzqm[3 * ab + 0], -gax + ngcx);
    atomicAdd(&dxyzqm[3 * ab + 1], -gay + ngcy);
    atomicAdd(&dxyzqm[3 * ab + 2], -gaz + ngcz);
  }
}

// 4. 3-Center RI-J Gradients (reads precomputed multipoles from `mp_buf` -> ZERO E_1d!)
__global__ void __launch_bounds__(128)
k_frc_ao_3c(
    int n_pairs,
    int n_splits,
    int k_aux,
    int normalize,
    const double* __restrict__ rqm,
    const double* __restrict__ af,
    const int32_t* __restrict__ at_a_arr,
    const int32_t* __restrict__ at_b_arr,
    const int32_t* __restrict__ la_arr,
    const int32_t* __restrict__ lb_arr,
    const float* __restrict__ mp_buf,
    const int32_t* __restrict__ aux_at_c,
    const int32_t* __restrict__ aux_lc,
    const int32_t* __restrict__ aux_fc0,
    const double* __restrict__ aux_gamma,
    const double* __restrict__ aux_cc_over_g,
    double* __restrict__ dxyzqm) {
  __shared__ float s_rc_x[kAuxFrcTile];
  __shared__ float s_rc_y[kAuxFrcTile];
  __shared__ float s_rc_z[kAuxFrcTile];
  __shared__ float s_gam[kAuxFrcTile];
  __shared__ int32_t s_atc[kAuxFrcTile];
  __shared__ int32_t s_lc[kAuxFrcTile];
  __shared__ float s_qec[kAuxFrcTile][10];
  __shared__ float s_gcx[kAuxFrcTile];
  __shared__ float s_gcy[kAuxFrcTile];
  __shared__ float s_gcz[kAuxFrcTile];

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int split = blockIdx.y;
  const int k_chunk = (k_aux + n_splits - 1) / n_splits;
  const int k_begin = split * k_chunk;
  int k_end = k_begin + k_chunk;
  if (k_end > k_aux) k_end = k_aux;
  if (k_begin >= k_end) return;

  bool active = false;
  int aa = 0, ab = 0, l_ab = 0;
  float pf = 1.0f, pxf = 0.0f, pyf = 0.0f, pzf = 0.0f;
  float q0_3[35], qx_3[56], qy_3[56], qz_3[56];

  if (idx < n_pairs) {
    const float* mp = mp_buf + (size_t)idx * kMpStride;
    int flags = (int)mp[4];
    if (flags & 2) {
      active = true;
      aa = at_a_arr[idx];
      ab = at_b_arr[idx];
      l_ab = la_arr[idx] + lb_arr[idx];
      pxf = mp[0]; pyf = mp[1]; pzf = mp[2]; pf = mp[3];
      const float scale_3c = (float)kPi32;
      int n_lo = tuv_offset(l_ab + 1);
      int n_hi = tuv_offset(l_ab + 2);
      for (int i = 0; i < n_lo; ++i) q0_3[i] = mp[5 + i] * scale_3c;
      for (int i = 0; i < n_hi; ++i) {
        qx_3[i] = mp[40 + i] * scale_3c;
        qy_3[i] = mp[96 + i] * scale_3c;
        qz_3[i] = mp[152 + i] * scale_3c;
      }
    }
  }

  double gra_x = 0.0, gra_y = 0.0, gra_z = 0.0;
  double grcb_x = 0.0, grcb_y = 0.0, grcb_z = 0.0;

  for (int k0 = k_begin; k0 < k_end; k0 += kAuxFrcTile) {
    int tile_n = k_end - k0;
    if (tile_n > kAuxFrcTile) tile_n = kAuxFrcTile;

    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int k = k0 + t;
      int ac = aux_at_c[k];
      int lc = aux_lc[k];
      int fc0 = aux_fc0[k];
      double gam = aux_gamma[k];
      double cc_g = aux_cc_over_g[k];
      s_atc[t] = ac;
      s_lc[t] = lc;
      s_gam[t] = (float)gam;
      s_rc_x[t] = (float)rqm[3 * ac + 0];
      s_rc_y[t] = (float)rqm[3 * ac + 1];
      s_rc_z[t] = (float)rqm[3 * ac + 2];
      s_gcx[t] = 0.0f;
      s_gcy[t] = 0.0f;
      s_gcz[t] = 0.0f;

      double qec[10];
      for (int i = 0; i < 10; ++i) qec[i] = 0.0;
      double inv_2g = 0.5 / gam;
      if (lc == 0) {
        qec[0] = af[fc0] * cc_g;
      } else if (lc == 1) {
        double f = -inv_2g * cc_g;
        qec[3] = af[fc0 + 0] * f;
        qec[2] = af[fc0 + 1] * f;
        qec[1] = af[fc0 + 2] * f;
      } else {
        double i2g2 = inv_2g * inv_2g;
        double sc_ax = normalize ? kInvSqrt3 : 1.0;
        double w0 = af[fc0 + 0] * sc_ax * cc_g;
        double w1 = af[fc0 + 1] * cc_g;
        double w2 = af[fc0 + 2] * sc_ax * cc_g;
        double w3 = af[fc0 + 3] * cc_g;
        double w4 = af[fc0 + 4] * cc_g;
        double w5 = af[fc0 + 5] * sc_ax * cc_g;
        qec[0] = (w0 + w2 + w5) * inv_2g;
        qec[9] = w0 * i2g2;
        qec[8] = w1 * i2g2;
        qec[6] = w2 * i2g2;
        qec[7] = w3 * i2g2;
        qec[5] = w4 * i2g2;
        qec[4] = w5 * i2g2;
      }
      for (int i = 0; i < 10; ++i) s_qec[t][i] = (float)qec[i];
    }
    __syncthreads();

    if (active) {
      float r_3c[120];
      const int n_hi = tuv_offset(l_ab + 2);
      const int start_off = threadIdx.x % tile_n;
      for (int step = 0; step < tile_n; ++step) {
        int t = start_off + step;
        if (t >= tile_n) t -= tile_n;
        const int lc = s_lc[t];
        if (lc == 0 && s_qec[t][0] == 0.0f) continue;
        const float gam = s_gam[t];
        const float p_plus_g = pf + gam;
        const float eta = (pf * gam) / p_plus_g;
        const float scale = rsqrtf(p_plus_g);
        const float rx = pxf - s_rc_x[t];
        const float ry = pyf - s_rc_y[t];
        const float rz = pzf - s_rc_z[t];

        hermite_r_3d_f32(l_ab + lc + 1, eta, rx, ry, rz, scale, r_3c);

        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        float gcx = 0.0f, gcy = 0.0f, gcz = 0.0f;
        if (lc == 0) {
          // Fast path (50%+ of aux prims): skip r_hi[56] temporary completely!
          const float w0 = s_qec[t][0];
          for (int i = 0; i < n_hi; ++i) {
            float rv = r_3c[i];
            gx = fmaf(qx_3[i], rv, gx);
            gy = fmaf(qy_3[i], rv, gy);
            gz = fmaf(qz_3[i], rv, gz);
          }
          gx *= w0;
          gy *= w0;
          gz *= w0;
          int m_i = 0;
          for (int tot = 0; tot <= l_ab; ++tot) {
            for (int ti = 0; ti <= tot; ++ti) {
              for (int ui = 0; ui <= tot - ti; ++ui) {
                int vi = tot - ti - ui;
                float qm = q0_3[m_i++];
                gcx = fmaf(-qm, r_3c[tuv_idx(ti + 1, ui, vi)], gcx);
                gcy = fmaf(-qm, r_3c[tuv_idx(ti, ui + 1, vi)], gcy);
                gcz = fmaf(-qm, r_3c[tuv_idx(ti, ui, vi + 1)], gcz);
              }
            }
          }
          gcx *= w0;
          gcy *= w0;
          gcz *= w0;
        } else {
          float r_hi[56];
          if (lc == 1) {
            float w1 = s_qec[t][1], w2 = s_qec[t][2], w3 = s_qec[t][3];
            int h_i = 0;
            for (int tot = 0; tot <= l_ab + 1; ++tot) {
              for (int ti = 0; ti <= tot; ++ti) {
                for (int ui = 0; ui <= tot - ti; ++ui) {
                  int vi = tot - ti - ui;
                  r_hi[h_i++] = w1 * r_3c[tuv_idx(ti, ui, vi + 1)]
                              + w2 * r_3c[tuv_idx(ti, ui + 1, vi)]
                              + w3 * r_3c[tuv_idx(ti + 1, ui, vi)];
                }
              }
            }
          } else {
            float w0 = s_qec[t][0], w4 = s_qec[t][4], w5 = s_qec[t][5], w6 = s_qec[t][6];
            float w7 = s_qec[t][7], w8 = s_qec[t][8], w9 = s_qec[t][9];
            int h_i = 0;
            for (int tot = 0; tot <= l_ab + 1; ++tot) {
              for (int ti = 0; ti <= tot; ++ti) {
                for (int ui = 0; ui <= tot - ti; ++ui) {
                  int vi = tot - ti - ui;
                  r_hi[h_i++] = w0 * r_3c[tuv_idx(ti, ui, vi)]
                              + w4 * r_3c[tuv_idx(ti, ui, vi + 2)]
                              + w5 * r_3c[tuv_idx(ti, ui + 1, vi + 1)]
                              + w6 * r_3c[tuv_idx(ti, ui + 2, vi)]
                              + w7 * r_3c[tuv_idx(ti + 1, ui, vi + 1)]
                              + w8 * r_3c[tuv_idx(ti + 1, ui + 1, vi)]
                              + w9 * r_3c[tuv_idx(ti + 2, ui, vi)];
                }
              }
            }
          }
          for (int i = 0; i < n_hi; ++i) {
            gx = fmaf(qx_3[i], r_hi[i], gx);
            gy = fmaf(qy_3[i], r_hi[i], gy);
            gz = fmaf(qz_3[i], r_hi[i], gz);
          }
          int m_i = 0;
          for (int tot = 0; tot <= l_ab; ++tot) {
            for (int ti = 0; ti <= tot; ++ti) {
              for (int ui = 0; ui <= tot - ti; ++ui) {
                int vi = tot - ti - ui;
                float qm = q0_3[m_i++];
                gcx = fmaf(-qm, r_hi[tuv_idx(ti + 1, ui, vi)], gcx);
                gcy = fmaf(-qm, r_hi[tuv_idx(ti, ui + 1, vi)], gcy);
                gcz = fmaf(-qm, r_hi[tuv_idx(ti, ui, vi + 1)], gcz);
              }
            }
          }
        }
        gra_x += (double)gx;
        gra_y += (double)gy;
        gra_z += (double)gz;
        grcb_x += (double)gcx;
        grcb_y += (double)gcy;
        grcb_z += (double)gcz;

        atomicAdd(&s_gcx[t], gcx);
        atomicAdd(&s_gcy[t], gcy);
        atomicAdd(&s_gcz[t], gcz);
      }
    }
    __syncthreads();

    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int ac = s_atc[t];
      if (s_gcx[t] != 0.0f) atomicAdd(&dxyzqm[3 * ac + 0], (double)s_gcx[t]);
      if (s_gcy[t] != 0.0f) atomicAdd(&dxyzqm[3 * ac + 1], (double)s_gcy[t]);
      if (s_gcz[t] != 0.0f) atomicAdd(&dxyzqm[3 * ac + 2], (double)s_gcz[t]);
    }
    __syncthreads();
  }

  if (active) {
    atomicAdd(&dxyzqm[3 * aa + 0], gra_x);
    atomicAdd(&dxyzqm[3 * aa + 1], gra_y);
    atomicAdd(&dxyzqm[3 * aa + 2], gra_z);
    atomicAdd(&dxyzqm[3 * ab + 0], -(gra_x + grcb_x));
    atomicAdd(&dxyzqm[3 * ab + 1], -(gra_y + grcb_y));
    atomicAdd(&dxyzqm[3 * ab + 2], -(gra_z + grcb_z));
  }
}

ffi::Error EvalNonxcForcesImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> rqm,
    ffi::Buffer<ffi::F64> iz,
    ffi::Buffer<ffi::F64> rmm,
    ffi::Buffer<ffi::F64> qmm,
    ffi::Buffer<ffi::F64> rho_tot,
    ffi::Buffer<ffi::F64> neg_w,
    ffi::Buffer<ffi::F64> af,
    ffi::Buffer<ffi::S32> ao_at_a,
    ffi::Buffer<ffi::S32> ao_at_b,
    ffi::Buffer<ffi::S32> ao_la,
    ffi::Buffer<ffi::S32> ao_lb,
    ffi::Buffer<ffi::S32> ao_fa0,
    ffi::Buffer<ffi::S32> ao_fb0,
    ffi::Buffer<ffi::S32> ao_same_sh,
    ffi::Buffer<ffi::F64> ao_al,
    ffi::Buffer<ffi::F64> ao_be,
    ffi::Buffer<ffi::F64> ao_cacb,
    ffi::Buffer<ffi::S32> aux_at_c,
    ffi::Buffer<ffi::S32> aux_lc,
    ffi::Buffer<ffi::S32> aux_fc0,
    ffi::Buffer<ffi::F64> aux_gamma,
    ffi::Buffer<ffi::F64> aux_cc_over_g,
    ffi::Buffer<ffi::S32> g2_at_a,
    ffi::Buffer<ffi::S32> g2_at_b,
    ffi::Buffer<ffi::S32> g2_la,
    ffi::Buffer<ffi::S32> g2_lb,
    ffi::Buffer<ffi::S32> g2_fa0,
    ffi::Buffer<ffi::S32> g2_fb0,
    ffi::Buffer<ffi::S32> g2_same_sh,
    ffi::Buffer<ffi::F64> g2_al,
    ffi::Buffer<ffi::F64> g2_be,
    ffi::Buffer<ffi::F64> g2_pref,
    ffi::ResultBuffer<ffi::F64> dxyzqm_out,
    ffi::ResultBuffer<ffi::F64> dxyzcl_out,
    ffi::ResultBuffer<ffi::F32> mp_scratch,
    int64_t m_funcs,
    int64_t normalize,
    double rmax) {
  const int natom = (int)rqm.dimensions()[0];
  const int nsol = (int)qmm.dimensions()[0];
  const int n_pairs = (int)ao_at_a.dimensions()[0];
  const int k_aux = (int)aux_at_c.dimensions()[0];
  const int n_cd = (int)g2_at_a.dimensions()[0];

  cudaMemsetAsync(dxyzqm_out->typed_data(), 0, (size_t)natom * 3 * sizeof(double), stream);
  if (nsol > 0) {
    cudaMemsetAsync(dxyzcl_out->typed_data(), 0, (size_t)nsol * 3 * sizeof(double), stream);
  }

  if (natom > 1) {
    int blk_n = (natom + 63) / 64;
    k_frc_enuc<<<blk_n, 64, 0, stream>>>(natom, rqm.typed_data(), iz.typed_data(), dxyzqm_out->typed_data());
  }
  if (nsol > 0) {
    int blk_m = (nsol + 127) / 128;
    k_frc_ens<<<blk_m, 128, 0, stream>>>(
        natom, nsol, rqm.typed_data(), iz.typed_data(),
        rmm.typed_data(), qmm.typed_data(),
        dxyzqm_out->typed_data(), dxyzcl_out->typed_data());
  }
  if (n_cd > 0) {
    int blk_g = (n_cd + 127) / 128;
    k_frc_aux_2c<<<blk_g, 128, 0, stream>>>(
        n_cd, (int)normalize, rqm.typed_data(), af.typed_data(),
        g2_at_a.typed_data(), g2_at_b.typed_data(), g2_la.typed_data(), g2_lb.typed_data(),
        g2_fa0.typed_data(), g2_fb0.typed_data(), g2_same_sh.typed_data(),
        g2_al.typed_data(), g2_be.typed_data(), g2_pref.typed_data(),
        dxyzqm_out->typed_data());
  } else if (k_aux > 0) {
    int blk_g = (k_aux + 127) / 128;
    k_frc_aux_2c_direct<<<blk_g, 128, 0, stream>>>(
        k_aux, (int)normalize, rqm.typed_data(), af.typed_data(),
        aux_at_c.typed_data(), aux_lc.typed_data(), aux_fc0.typed_data(),
        aux_gamma.typed_data(), aux_cc_over_g.typed_data(),
        dxyzqm_out->typed_data());
  }
  if (n_pairs > 0) {
    int max_chunk = (int)(mp_scratch->element_count() / kMpStride);
    if (max_chunk < 1) max_chunk = 1;
    for (int p0 = 0; p0 < n_pairs; p0 += max_chunk) {
      int chunk_n = n_pairs - p0;
      if (chunk_n > max_chunk) chunk_n = max_chunk;
      int blk_1e = (chunk_n + 127) / 128;
      k_frc_ao_st_vnuc<<<blk_1e, 128, 0, stream>>>(
          chunk_n, natom, (int)m_funcs, (int)normalize, rmax,
          rqm.typed_data(), iz.typed_data(), rho_tot.typed_data(), neg_w.typed_data(),
          ao_at_a.typed_data() + p0, ao_at_b.typed_data() + p0,
          ao_la.typed_data() + p0, ao_lb.typed_data() + p0,
          ao_fa0.typed_data() + p0, ao_fb0.typed_data() + p0,
          ao_same_sh.typed_data() + p0,
          ao_al.typed_data() + p0, ao_be.typed_data() + p0, ao_cacb.typed_data() + p0,
          dxyzqm_out->typed_data(), mp_scratch->typed_data());

      if (nsol > 0) {
        int n_mm_splits = (nsol + 127) / 128;
        if (n_mm_splits > 16) n_mm_splits = 16;
        if (n_mm_splits < 1) n_mm_splits = 1;
        dim3 grid_vmm(blk_1e, n_mm_splits);
        k_frc_ao_vmm<<<grid_vmm, 128, 0, stream>>>(
            chunk_n, nsol, n_mm_splits,
            rmm.typed_data(), qmm.typed_data(),
            ao_at_a.typed_data() + p0, ao_at_b.typed_data() + p0,
            ao_la.typed_data() + p0, ao_lb.typed_data() + p0,
            mp_scratch->typed_data(),
            dxyzqm_out->typed_data(), dxyzcl_out->typed_data());
      }

      if (k_aux > 0) {
        int n_splits = (chunk_n < 16384 && k_aux >= 64) ? 8 : ((chunk_n < 16384 && k_aux >= 32) ? 4 : 1);
        dim3 grid_3c(blk_1e, n_splits);
        k_frc_ao_3c<<<grid_3c, 128, 0, stream>>>(
            chunk_n, n_splits, k_aux, (int)normalize,
            rqm.typed_data(), af.typed_data(),
            ao_at_a.typed_data() + p0, ao_at_b.typed_data() + p0,
            ao_la.typed_data() + p0, ao_lb.typed_data() + p0,
            mp_scratch->typed_data(),
            aux_at_c.typed_data(), aux_lc.typed_data(), aux_fc0.typed_data(),
            aux_gamma.typed_data(), aux_cc_over_g.typed_data(),
            dxyzqm_out->typed_data());
      }
    }
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

// 5. Standalone Point-Charge Hermite Moments R_56 + Charge Gradient grad_rc for ANY M & ANY N_mm!
__global__ void __launch_bounds__(128)
k_pc_moments_56_grad(
    int n_pairs,
    int n_charges,
    int n_splits,
    const double* __restrict__ p_pos,     // (N_p, 3)
    const double* __restrict__ p_exp,     // (N_p,)
    const double* __restrict__ q_mult35,  // (N_p, 35)
    const int32_t* __restrict__ l_ab_arr, // (N_p,)
    const double* __restrict__ rc,        // (N_c, 3)
    const double* __restrict__ charges,   // (N_c,)
    double* __restrict__ r_sum_56,        // (N_p, 56)
    double* __restrict__ grad_rc          // (N_c, 3)
) {
  __shared__ float s_mm_x[kMmFrcTile];
  __shared__ float s_mm_y[kMmFrcTile];
  __shared__ float s_mm_z[kMmFrcTile];
  __shared__ float s_mm_q[kMmFrcTile];
  __shared__ float s_dcl_x[kMmFrcTile];
  __shared__ float s_dcl_y[kMmFrcTile];
  __shared__ float s_dcl_z[kMmFrcTile];

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int split = blockIdx.y;
  const int chunk = (n_charges + n_splits - 1) / n_splits;
  const int c_begin = split * chunk;
  int c_end = c_begin + chunk;
  if (c_end > n_charges) c_end = n_charges;
  if (c_begin >= c_end) return;

  const bool active = (idx < n_pairs);
  int l_ab = 0;
  float pf = 2.0f, pxf = 0.0f, pyf = 0.0f, pzf = 0.0f;
  float q0_f32[35];
  if (active) {
    l_ab = l_ab_arr[idx];
    if (l_ab < 0) l_ab = 0;
    if (l_ab > 4) l_ab = 4;
    pxf = (float)p_pos[3 * idx + 0];
    pyf = (float)p_pos[3 * idx + 1];
    pzf = (float)p_pos[3 * idx + 2];
    pf = (float)p_exp[idx];
    int n_lo = tuv_offset(l_ab + 1);
    const double* qsrc = q_mult35 + (size_t)idx * 35;
    for (int i = 0; i < n_lo; ++i) q0_f32[i] = (float)qsrc[i];
  }

  const int n_hi = active ? tuv_offset(l_ab + 2) : 0;
  double rmm_sum[56];
  for (int i = 0; i < n_hi; ++i) rmm_sum[i] = 0.0;

  for (int c0 = c_begin; c0 < c_end; c0 += kMmFrcTile) {
    int tile_n = c_end - c0;
    if (tile_n > kMmFrcTile) tile_n = kMmFrcTile;
    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int c = c0 + t;
      s_mm_x[t] = (float)rc[3 * c + 0];
      s_mm_y[t] = (float)rc[3 * c + 1];
      s_mm_z[t] = (float)rc[3 * c + 2];
      s_mm_q[t] = (float)charges[c];
      s_dcl_x[t] = 0.0f;
      s_dcl_y[t] = 0.0f;
      s_dcl_z[t] = 0.0f;
    }
    __syncthreads();

    if (active) {
      int start_off = threadIdx.x % tile_n;
      switch (l_ab) {
        case 0: accum_frc_vmm_tile_t<0>(tile_n, start_off, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, q0_f32, rmm_sum, s_dcl_x, s_dcl_y, s_dcl_z); break;
        case 1: accum_frc_vmm_tile_t<1>(tile_n, start_off, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, q0_f32, rmm_sum, s_dcl_x, s_dcl_y, s_dcl_z); break;
        case 2: accum_frc_vmm_tile_t<2>(tile_n, start_off, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, q0_f32, rmm_sum, s_dcl_x, s_dcl_y, s_dcl_z); break;
        case 3: accum_frc_vmm_tile_t<3>(tile_n, start_off, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, q0_f32, rmm_sum, s_dcl_x, s_dcl_y, s_dcl_z); break;
        default: accum_frc_vmm_tile_t<4>(tile_n, start_off, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, q0_f32, rmm_sum, s_dcl_x, s_dcl_y, s_dcl_z); break;
      }
    }
    __syncthreads();

    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int c = c0 + t;
      if (s_dcl_x[t] != 0.0f) atomicAdd(&grad_rc[3 * c + 0], (double)s_dcl_x[t]);
      if (s_dcl_y[t] != 0.0f) atomicAdd(&grad_rc[3 * c + 1], (double)s_dcl_y[t]);
      if (s_dcl_z[t] != 0.0f) atomicAdd(&grad_rc[3 * c + 2], (double)s_dcl_z[t]);
    }
    __syncthreads();
  }

  if (!active) return;
  double* dst = r_sum_56 + (size_t)idx * 56;
  if (n_splits == 1) {
    for (int i = 0; i < n_hi; ++i) dst[i] = rmm_sum[i];
  } else {
    for (int i = 0; i < n_hi; ++i) {
      if (rmm_sum[i] != 0.0) atomicAdd(&dst[i], rmm_sum[i]);
    }
  }
}

ffi::Error EvalPcGradImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> p_pos,
    ffi::Buffer<ffi::F64> p_exp,
    ffi::Buffer<ffi::F64> q_mult35,
    ffi::Buffer<ffi::S32> l_ab,
    ffi::Buffer<ffi::F64> rc,
    ffi::Buffer<ffi::F64> charges,
    ffi::ResultBuffer<ffi::F64> r_sum_56,
    ffi::ResultBuffer<ffi::F64> grad_rc) {
  const int n_pairs = (int)p_exp.dimensions()[0];
  const int n_charges = (int)charges.dimensions()[0];
  cudaMemsetAsync(r_sum_56->typed_data(), 0, (size_t)n_pairs * 56 * sizeof(double), stream);
  cudaMemsetAsync(grad_rc->typed_data(), 0, (size_t)n_charges * 3 * sizeof(double), stream);

  if (n_pairs > 0 && n_charges > 0) {
    int blk_p = (n_pairs + 127) / 128;
    int n_splits = (n_charges + 255) / 256;
    if (n_splits > 32) n_splits = 32;
    if (n_splits < 1) n_splits = 1;
    if (blk_p >= 256 && n_splits > 8) n_splits = 8;
    if (blk_p >= 1024 && n_splits > 4) n_splits = 4;
    dim3 grid(blk_p, n_splits);
    k_pc_moments_56_grad<<<grid, 128, 0, stream>>>(
        n_pairs, n_charges, n_splits,
        p_pos.typed_data(), p_exp.typed_data(), q_mult35.typed_data(), l_ab.typed_data(),
        rc.typed_data(), charges.typed_data(),
        r_sum_56->typed_data(), grad_rc->typed_data());
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

// 6. Native CUDA 3-Center RI-K Exchange Gradient Kernel (Exact FP64, supports in-core & chunked direct-3c!)
// Contracts pre-formed exact 3-index exchange pair-density `gamma_3c (MM, P_blk)` (FP64) against
// exact analytical `d(mu nu | 1/r | P)/dR` in a single fused kernel per P-block.
__global__ void __launch_bounds__(128)
k_frc_ao_3c_rik(
    int n_pairs,
    int n_splits,
    int k_aux,
    int m_funcs,
    int p_blk,
    int normalize,
    double rmax,
    const double* __restrict__ rqm,
    const int32_t* __restrict__ at_a_arr,
    const int32_t* __restrict__ at_b_arr,
    const int32_t* __restrict__ la_arr,
    const int32_t* __restrict__ lb_arr,
    const int32_t* __restrict__ fa0_arr,
    const int32_t* __restrict__ fb0_arr,
    const int32_t* __restrict__ same_sh_arr,
    const double* __restrict__ al_arr,
    const double* __restrict__ be_arr,
    const double* __restrict__ cacb_arr,
    const int32_t* __restrict__ aux_at_c,
    const int32_t* __restrict__ aux_lc,
    const int32_t* __restrict__ aux_fc_loc,
    const double* __restrict__ aux_gamma,
    const double* __restrict__ aux_cc_over_g,
    const double* __restrict__ gamma_3c,  // (MM, p_blk) row-major FP64
    double* __restrict__ dxyzqm           // (natom, 3)
) {
  __shared__ int s_atc[kAuxFrcTile];
  __shared__ int s_lc[kAuxFrcTile];
  __shared__ int s_fcloc[kAuxFrcTile];
  __shared__ double s_gam[kAuxFrcTile];
  __shared__ double s_rc_x[kAuxFrcTile];
  __shared__ double s_rc_y[kAuxFrcTile];
  __shared__ double s_rc_z[kAuxFrcTile];
  __shared__ double s_c0[kAuxFrcTile];
  __shared__ double s_c1[kAuxFrcTile];
  __shared__ double s_c2[kAuxFrcTile];
  __shared__ double s_c2_ax[kAuxFrcTile];
  __shared__ double s_gcx[kAuxFrcTile];
  __shared__ double s_gcy[kAuxFrcTile];
  __shared__ double s_gcz[kAuxFrcTile];

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int split = blockIdx.y;
  const int k_chunk = (k_aux + n_splits - 1) / n_splits;
  const int k_begin = split * k_chunk;
  int k_end = k_begin + k_chunk;
  if (k_end > k_aux) k_end = k_aux;
  if (k_begin >= k_end) return;

  bool active = false;
  int aa = 0, ab = 0, la = 0, lb = 0, l_ab = 0, deg_a = 0, deg_b = 0;
  double pd = 2.0, pxd = 0.0, pyd = 0.0, pzd = 0.0;
  int kk_ab[36];
  double scale_ab[36];
  // Compact 1D Hermite & derivative tables in FP64: (i * 3 + j) * 6 + t -> 54 doubles each
  double ex_d[54], ey_d[54], ez_d[54];
  double dax_d[54], day_d[54], daz_d[54];

  if (idx < n_pairs) {
    const double cacb = cacb_arr[idx];
    if (cacb != 0.0) {
      aa = at_a_arr[idx];
      ab = at_b_arr[idx];
      const double al = al_arr[idx];
      const double be = be_arr[idx];
      const double p = al + be;
      const double inv_p = 1.0 / p;
      const double rax = rqm[3 * aa + 0], ray = rqm[3 * aa + 1], raz = rqm[3 * aa + 2];
      const double rbx = rqm[3 * ab + 0], rby = rqm[3 * ab + 1], rbz = rqm[3 * ab + 2];
      const double dx = rax - rbx, dy = ray - rby, dz = raz - rbz;
      const double mu_d2 = (al * be * inv_p) * (dx * dx + dy * dy + dz * dz);
      if (mu_d2 < rmax) {
        active = true;
        la = la_arr[idx];
        lb = lb_arr[idx];
        l_ab = la + lb;
        deg_a = kAngDeg[la];
        deg_b = kAngDeg[lb];
        const int fa0 = fa0_arr[idx];
        const int fb0 = fb0_arr[idx];
        const int same_sh = same_sh_arr[idx];
        const double px = (al * rax + be * rbx) * inv_p;
        const double py = (al * ray + be * rby) * inv_p;
        const double pz = (al * raz + be * rbz) * inv_p;
        pd = p;
        pxd = px;
        pyd = py;
        pzd = pz;
        const double pref_b = cacb * exp(-mu_d2) * (kPi5 * inv_p);

        for (int ia = 0; ia < deg_a; ++ia) {
          double sa = comp_axial_scale(la, ia, normalize);
          int fa = fa0 + ia;
          for (int ib = 0; ib < deg_b; ++ib) {
            int ab_i = ia * deg_b + ib;
            if (same_sh && ia < ib) {
              kk_ab[ab_i] = -1;
              scale_ab[ab_i] = 0.0;
              continue;
            }
            int fb = fb0 + ib;
            int hi = (fa >= fb) ? fa : fb;
            int lo = (fa >= fb) ? fb : fa;
            kk_ab[ab_i] = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
            double sym = (same_sh && ia == ib) ? 1.0 : 2.0;
            scale_ab[ab_i] = pref_b * sym * sa * comp_axial_scale(lb, ib, normalize);
          }
        }

        double ex[160], ey[160], ez[160];
        const double inv_2p = 0.5 * inv_p;
        hermite_e_1d_f64(la + 1, lb, px - rax, px - rbx, inv_2p, ex);
        hermite_e_1d_f64(la + 1, lb, py - ray, py - rby, inv_2p, ey);
        hermite_e_1d_f64(la + 1, lb, pz - raz, pz - rbz, inv_2p, ez);
        for (int i = 0; i <= la; ++i) {
          for (int j = 0; j <= lb; ++j) {
            int base = (i * 3 + j) * 6;
            for (int t = 0; t <= i + j + 1; ++t) {
              ex_d[base + t] = (t <= i + j) ? ex[e1d_idx(i, j, t)] : 0.0;
              ey_d[base + t] = (t <= i + j) ? ey[e1d_idx(i, j, t)] : 0.0;
              ez_d[base + t] = (t <= i + j) ? ez[e1d_idx(i, j, t)] : 0.0;
              dax_d[base + t] = da_e1d(ex, al, i, j, t);
              day_d[base + t] = da_e1d(ey, al, i, j, t);
              daz_d[base + t] = da_e1d(ez, al, i, j, t);
            }
          }
        }
      }
    }
  }

  double gra_x = 0.0, gra_y = 0.0, gra_z = 0.0;
  double grcb_x = 0.0, grcb_y = 0.0, grcb_z = 0.0;
  const int n_hi = active ? tuv_offset(l_ab + 2) : 0;

  for (int k0 = k_begin; k0 < k_end; k0 += kAuxFrcTile) {
    int tile_n = k_end - k0;
    if (tile_n > kAuxFrcTile) tile_n = kAuxFrcTile;

    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int k = k0 + t;
      int ac = aux_at_c[k];
      int lc = aux_lc[k];
      double gam = aux_gamma[k];
      double cc_g = aux_cc_over_g[k];
      double inv_2g = 0.5 / gam;
      double sc_ax = normalize ? kInvSqrt3 : 1.0;
      s_atc[t] = ac;
      s_lc[t] = lc;
      s_fcloc[t] = aux_fc_loc[k];
      s_gam[t] = gam;
      s_rc_x[t] = rqm[3 * ac + 0];
      s_rc_y[t] = rqm[3 * ac + 1];
      s_rc_z[t] = rqm[3 * ac + 2];
      s_c0[t] = (lc == 0) ? cc_g : (sc_ax * inv_2g * cc_g);
      s_c1[t] = -inv_2g * cc_g;
      s_c2[t] = inv_2g * inv_2g * cc_g;
      s_c2_ax[t] = sc_ax * inv_2g * inv_2g * cc_g;
      s_gcx[t] = 0.0;
      s_gcy[t] = 0.0;
      s_gcz[t] = 0.0;
    }
    __syncthreads();

    if (active) {
      double r_3c[120];
      double r_hi[56];
      const int start_off = threadIdx.x % tile_n;
      for (int step = 0; step < tile_n; ++step) {
        int t = start_off + step;
        if (t >= tile_n) t -= tile_n;
        const int lc = s_lc[t];
        const int fc0 = s_fcloc[t];
        const int deg_c = kAngDeg[lc];

        // Quick sparsity check: skip Boys/Hermite entirely if all weights for this (pair, aux_shell) vanish
        bool any_nz = false;
        for (int ab_i = 0; ab_i < deg_a * deg_b && !any_nz; ++ab_i) {
          int kk = kk_ab[ab_i];
          if (kk < 0) continue;
          const double* grow = gamma_3c + (size_t)kk * (size_t)p_blk + fc0;
          for (int ic = 0; ic < deg_c; ++ic) {
            if (fabs(grow[ic]) > 1.0e-18) {
              any_nz = true;
              break;
            }
          }
        }
        if (!any_nz) continue;

        const double gam = s_gam[t];
        const double p_plus_g = pd + gam;
        const double eta = (pd * gam) / p_plus_g;
        const double scale = rsqrt(p_plus_g);
        const double rx = pxd - s_rc_x[t];
        const double ry = pyd - s_rc_y[t];
        const double rz = pzd - s_rc_z[t];

        hermite_r_3d_f64(l_ab + lc + 1, eta, rx, ry, rz, scale, r_3c);

        double gcx_t = 0.0, gcy_t = 0.0, gcz_t = 0.0;
        for (int ic = 0; ic < deg_c; ++ic) {
          if (lc == 0) {
            double c0 = s_c0[t];
            for (int h = 0; h < n_hi; ++h) r_hi[h] = c0 * r_3c[h];
          } else if (lc == 1) {
            double c1 = s_c1[t];
            int dx_c = (ic == 0) ? 1 : 0;
            int dy_c = (ic == 1) ? 1 : 0;
            int dz_c = (ic == 2) ? 1 : 0;
            int h = 0;
            for (int tot = 0; tot <= l_ab + 1; ++tot) {
              for (int ti = 0; ti <= tot; ++ti) {
                for (int ui = 0; ui <= tot - ti; ++ui) {
                  int vi = tot - ti - ui;
                  r_hi[h++] = c1 * r_3c[tuv_idx(ti + dx_c, ui + dy_c, vi + dz_c)];
                }
              }
            }
          } else {
            int dx_c = kCartPx[2][ic], dy_c = kCartPy[2][ic], dz_c = kCartPz[2][ic];
            bool is_diag = (ic == 0 || ic == 2 || ic == 5);
            double c0 = is_diag ? s_c0[t] : 0.0;
            double c2 = is_diag ? s_c2_ax[t] : s_c2[t];
            int h = 0;
            for (int tot = 0; tot <= l_ab + 1; ++tot) {
              for (int ti = 0; ti <= tot; ++ti) {
                for (int ui = 0; ui <= tot - ti; ++ui) {
                  int vi = tot - ti - ui;
                  double v = c2 * r_3c[tuv_idx(ti + dx_c, ui + dy_c, vi + dz_c)];
                  if (is_diag) v = fma(c0, r_3c[h], v);
                  r_hi[h++] = v;
                }
              }
            }
          }

          const int fc = fc0 + ic;
          for (int ia = 0; ia < deg_a; ++ia) {
            int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
            for (int ib = 0; ib < deg_b; ++ib) {
              int ab_i = ia * deg_b + ib;
              int kk = kk_ab[ab_i];
              if (kk < 0) continue;
              double w = scale_ab[ab_i] * gamma_3c[(size_t)kk * (size_t)p_blk + fc];
              if (fabs(w) < 1.0e-20) continue;

              int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
              int bx = (ix * 3 + jx) * 6;
              int by = (iy * 3 + jy) * 6;
              int bz = (izp * 3 + jz) * 6;

              double gx = 0.0, gy = 0.0, gz = 0.0;
              double cx = 0.0, cy = 0.0, cz = 0.0;
              for (int ti = 0; ti <= ix + jx + 1; ++ti) {
                double ex0 = ex_d[bx + ti];
                double dax = dax_d[bx + ti];
                for (int ui = 0; ui <= iy + jy + 1; ++ui) {
                  if (ti + ui > l_ab + 1) break;
                  double ey0 = ey_d[by + ui];
                  double day = day_d[by + ui];
                  double ex0_ey0 = ex0 * ey0;
                  double dax_ey0 = dax * ey0;
                  double ex0_day = ex0 * day;
                  for (int vi = 0; vi <= izp + jz + 1; ++vi) {
                    if (ti + ui + vi > l_ab + 1) break;
                    double ez0 = ez_d[bz + vi];
                    double daz = daz_d[bz + vi];
                    double rv = r_hi[tuv_idx(ti, ui, vi)];
                    if (ui <= iy + jy && vi <= izp + jz) gx = fma(dax_ey0 * ez0, rv, gx);
                    if (ti <= ix + jx && vi <= izp + jz) gy = fma(ex0_day * ez0, rv, gy);
                    if (ti <= ix + jx && ui <= iy + jy) gz = fma(ex0_ey0 * daz, rv, gz);
                    if (ti <= ix + jx && ui <= iy + jy && vi <= izp + jz) {
                      double e3 = ex0_ey0 * ez0;
                      cx = fma(-e3, r_hi[tuv_idx(ti + 1, ui, vi)], cx);
                      cy = fma(-e3, r_hi[tuv_idx(ti, ui + 1, vi)], cy);
                      cz = fma(-e3, r_hi[tuv_idx(ti, ui, vi + 1)], cz);
                    }
                  }
                }
              }
              gra_x = fma(w, gx, gra_x);
              gra_y = fma(w, gy, gra_y);
              gra_z = fma(w, gz, gra_z);
              gcx_t = fma(w, cx, gcx_t);
              gcy_t = fma(w, cy, gcy_t);
              gcz_t = fma(w, cz, gcz_t);
            }
          }
        }
        grcb_x += gcx_t;
        grcb_y += gcy_t;
        grcb_z += gcz_t;
        if (gcx_t != 0.0) atomicAdd(&s_gcx[t], gcx_t);
        if (gcy_t != 0.0) atomicAdd(&s_gcy[t], gcy_t);
        if (gcz_t != 0.0) atomicAdd(&s_gcz[t], gcz_t);
      }
    }
    __syncthreads();

    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int ac = s_atc[t];
      if (s_gcx[t] != 0.0) atomicAdd(&dxyzqm[3 * ac + 0], s_gcx[t]);
      if (s_gcy[t] != 0.0) atomicAdd(&dxyzqm[3 * ac + 1], s_gcy[t]);
      if (s_gcz[t] != 0.0) atomicAdd(&dxyzqm[3 * ac + 2], s_gcz[t]);
    }
    __syncthreads();
  }

  if (active) {
    atomicAdd(&dxyzqm[3 * aa + 0], gra_x);
    atomicAdd(&dxyzqm[3 * aa + 1], gra_y);
    atomicAdd(&dxyzqm[3 * aa + 2], gra_z);
    atomicAdd(&dxyzqm[3 * ab + 0], -(gra_x + grcb_x));
    atomicAdd(&dxyzqm[3 * ab + 1], -(gra_y + grcb_y));
    atomicAdd(&dxyzqm[3 * ab + 2], -(gra_z + grcb_z));
  }
}

ffi::Error EvalRik3cForcesImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> rqm,
    ffi::Buffer<ffi::S32> ao_at_a,
    ffi::Buffer<ffi::S32> ao_at_b,
    ffi::Buffer<ffi::S32> ao_la,
    ffi::Buffer<ffi::S32> ao_lb,
    ffi::Buffer<ffi::S32> ao_fa0,
    ffi::Buffer<ffi::S32> ao_fb0,
    ffi::Buffer<ffi::S32> ao_same_sh,
    ffi::Buffer<ffi::F64> ao_al,
    ffi::Buffer<ffi::F64> ao_be,
    ffi::Buffer<ffi::F64> ao_cacb,
    ffi::Buffer<ffi::S32> aux_at_c,
    ffi::Buffer<ffi::S32> aux_lc,
    ffi::Buffer<ffi::S32> aux_fc_loc,
    ffi::Buffer<ffi::F64> aux_gamma,
    ffi::Buffer<ffi::F64> aux_cc_over_g,
    ffi::Buffer<ffi::F64> gamma_3c,
    ffi::ResultBuffer<ffi::F64> dxyzqm_out,
    int64_t m_funcs,
    int64_t normalize,
    double rmax) {
  const int natom = (int)rqm.dimensions()[0];
  const int n_pairs = (int)ao_at_a.dimensions()[0];
  const int k_aux = (int)aux_at_c.dimensions()[0];
  const int p_blk = (int)gamma_3c.dimensions()[1];

  cudaMemsetAsync(dxyzqm_out->typed_data(), 0, (size_t)natom * 3 * sizeof(double), stream);
  if (n_pairs > 0 && k_aux > 0 && p_blk > 0) {
    int blk_p = (n_pairs + 127) / 128;
    int n_splits = (n_pairs < 16384 && k_aux >= 64) ? 8 : ((n_pairs < 16384 && k_aux >= 32) ? 4 : 1);
    dim3 grid(blk_p, n_splits);
    k_frc_ao_3c_rik<<<grid, 128, 0, stream>>>(
        n_pairs, n_splits, k_aux, (int)m_funcs, p_blk, (int)normalize, rmax,
        rqm.typed_data(),
        ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
        ao_fa0.typed_data(), ao_fb0.typed_data(), ao_same_sh.typed_data(),
        ao_al.typed_data(), ao_be.typed_data(), ao_cacb.typed_data(),
        aux_at_c.typed_data(), aux_lc.typed_data(), aux_fc_loc.typed_data(),
        aux_gamma.typed_data(), aux_cc_over_g.typed_data(),
        gamma_3c.typed_data(),
        dxyzqm_out->typed_data());
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

// ---------------------------------------------------------------------------
// 5. Exact Analytical COSX Nuclear Forces v2 — Zero-Spill (LA, LB)-Specialized!
//    - Geometry-precomputed float4 pair tables (p4, a4, b4, al); ZERO double[160] stack, ZERO s_ex smem!
//    - Warp-compacted kCosxFrcBatch=32 active pairs + compile-time unrolled closed-form 1D E & dA_E!
// ---------------------------------------------------------------------------

constexpr int kCosxFrcBatch = 32;

template <int LA, int LB, int N_SPINS>
__device__ __forceinline__ void cosx_forces_seg_t(
    int p_begin,
    int p_end,
    int n_pts,
    size_t spin_stride,
    int g,
    bool pt_active,
    float gx, float gy, float gz,
    float wg_f,
    float fm_a,
    int normalize,
    int include_grid_shift,
    const float* __restrict__ f_mat,
    const float* __restrict__ ft_mat,
    const float* __restrict__ f_max_blk,
    const int32_t* __restrict__ pr_fb0,
    const float4* __restrict__ pr_p4,
    const float4* __restrict__ pr_a4,
    const float4* __restrict__ pr_b4,
    const float* __restrict__ pr_al,
    const float* __restrict__ s_box,
    float4* __restrict__ s_p4,
    float4* __restrict__ s_a4,
    float4* __restrict__ s_b4,
    float* __restrict__ s_al,
    int32_t* __restrict__ s_fb0,
    int32_t& s_n_act,
    const float fav[N_SPINS][kAngDegC[LA]],
    const float ftav[N_SPINS][kAngDegC[LA]],
    double& gra_x, double& gra_y, double& gra_z,
    double& grg_x, double& grg_y, double& grg_z) {
  constexpr int DEG_A = kAngDegC[LA];
  constexpr int DEG_B = kAngDegC[LB];
  constexpr int L_AB = LA + LB;
  constexpr int N_TUV = tuv_offset(L_AB + 2);

  for (int p0 = p_begin; p0 < p_end; p0 += kCosxFrcBatch) {
    const int bn = (p_end - p0 < kCosxFrcBatch) ? (p_end - p0) : kCosxFrcBatch;
    if (threadIdx.x < 32) {
      bool act = false;
      int fb0 = 0;
      float4 p4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 a4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 b4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float al_v = 0.0f;
      if (threadIdx.x < bn) {
        const int pidx = p0 + threadIdx.x;
        fb0 = pr_fb0[pidx];
        float fm_b = f_max_blk[fb0];
        #pragma unroll
        for (int ib = 1; ib < DEG_B; ++ib) fm_b = fmaxf(fm_b, f_max_blk[fb0 + ib]);
        if (fm_b >= 1.0e-10f) {
          a4 = pr_a4[pidx];
          if (fabsf(a4.w) * fm_a * fm_b >= 1.0e-11f) {
            p4 = pr_p4[pidx];
            const float bx_d = fmaxf(0.0f, fmaxf(s_box[0] - p4.x, p4.x - s_box[3]));
            const float by_d = fmaxf(0.0f, fmaxf(s_box[1] - p4.y, p4.y - s_box[4]));
            const float bz_d = fmaxf(0.0f, fmaxf(s_box[2] - p4.z, p4.z - s_box[5]));
            const float r_min = sqrtf(bx_d * bx_d + by_d * by_d + bz_d * bz_d);
            if (fabsf(a4.w) * fm_a * fm_b >= 1.0e-11f * fmaxf(r_min, 1.0f)) {
              act = true;
              b4 = pr_b4[pidx];
              al_v = pr_al[pidx];
            }
          }
        }
      }
      const unsigned mask = __ballot_sync(0xFFFFFFFFu, act);
      if (threadIdx.x == 0) s_n_act = __popc(mask);
      if (act) {
        const int slot = __popc(mask & ((1u << threadIdx.x) - 1u));
        s_p4[slot] = p4;
        s_a4[slot] = a4;
        s_b4[slot] = b4;
        s_al[slot] = al_v;
        s_fb0[slot] = fb0;
      }
    }
    __syncthreads();

    const int n_act = s_n_act;
    if (pt_active && n_act > 0) {
      for (int b = 0; b < n_act; ++b) {
        const int fb0 = s_fb0[b];
        const float4 p4 = s_p4[b];
        const float4 a4 = s_a4[b];
        const float4 b4 = s_b4[b];
        const float pref_f = a4.w;
        const float al_f = s_al[b];
        const float i2p = b4.w;

        if constexpr (LA == 0 && LB == 0) {
          float w_sym = 0.0f;
          const size_t ob = (size_t)fb0 * (size_t)n_pts + (size_t)g;
          w_sym = fmaf(ftav[0][0], f_mat[ob], fmaf(ft_mat[ob], fav[0][0], w_sym));
          if constexpr (N_SPINS == 2) {
            const size_t o1 = spin_stride + ob;
            w_sym = fmaf(ftav[1][0], f_mat[o1], fmaf(ft_mat[o1], fav[1][0], w_sym));
          }
          w_sym *= wg_f;
          if (fabsf(w_sym * pref_f) < 1.0e-12f) continue;
          float r1[4];
          hermite_r_3d_f32_t<1>(p4.w, p4.x - gx, p4.y - gy, p4.z - gz, pref_f, r1);
          const float two_al = 2.0f * al_f;
          gra_x += (double)(w_sym * (two_al * fmaf(a4.x, r1[0], i2p * r1[3])));
          gra_y += (double)(w_sym * (two_al * fmaf(a4.y, r1[0], i2p * r1[2])));
          gra_z += (double)(w_sym * (two_al * fmaf(a4.z, r1[0], i2p * r1[1])));
          if (include_grid_shift) {
            const float w_half = 0.5f * w_sym;
            grg_x -= (double)(w_half * r1[3]);
            grg_y -= (double)(w_half * r1[2]);
            grg_z -= (double)(w_half * r1[1]);
          }
        } else {
          float fbv[N_SPINS][DEG_B], ftbv[N_SPINS][DEG_B];
          float fmx = 0.0f;
          #pragma unroll
          for (int ib = 0; ib < DEG_B; ++ib) {
            const float scb = (LB == 2 && normalize && (ib == 0 || ib == 2 || ib == 5))
                ? (float)kInvSqrt3 : 1.0f;
            const size_t ob = (size_t)(fb0 + ib) * (size_t)n_pts + (size_t)g;
            fbv[0][ib] = scb * f_mat[ob];
            ftbv[0][ib] = scb * ft_mat[ob];
            fmx = fmaxf(fmx, fabsf(fbv[0][ib]) + fabsf(ftbv[0][ib]));
            if constexpr (N_SPINS == 2) {
              const size_t o1 = spin_stride + ob;
              fbv[1][ib] = scb * f_mat[o1];
              ftbv[1][ib] = scb * ft_mat[o1];
              fmx = fmaxf(fmx, fabsf(fbv[1][ib]) + fabsf(ftbv[1][ib]));
            }
          }
          if (fabsf(wg_f * pref_f) * fmx < 1.0e-12f) continue;

          float r_tab[N_TUV];
          hermite_r_3d_f32_t<L_AB + 1>(p4.w, p4.x - gx, p4.y - gy, p4.z - gz, pref_f, r_tab);

          float l_ax = 0.0f, l_ay = 0.0f, l_az = 0.0f;
          float l_gx = 0.0f, l_gy = 0.0f, l_gz = 0.0f;
          unroll_c<0, DEG_A>([&](auto ia_c) {
            constexpr int ia = decltype(ia_c)::value;
            constexpr int ix = kCartPxC[LA][ia];
            constexpr int iy = kCartPyC[LA][ia];
            constexpr int izp = kCartPzC[LA][ia];
            unroll_c<0, DEG_B>([&](auto ib_c) {
              constexpr int ib = decltype(ib_c)::value;
              float w_sym = fmaf(ftav[0][ia], fbv[0][ib], ftbv[0][ib] * fav[0][ia]);
              if constexpr (N_SPINS == 2) {
                w_sym = fmaf(ftav[1][ia], fbv[1][ib], fmaf(ftbv[1][ib], fav[1][ia], w_sym));
              }
              w_sym *= wg_f;
              if (fabsf(w_sym) < 1.0e-13f) return;

              constexpr int jx = kCartPxC[LB][ib];
              constexpr int jy = kCartPyC[LB][ib];
              constexpr int jz = kCartPzC[LB][ib];

              float ex[ix + jx + 1], ey[iy + jy + 1], ez[izp + jz + 1];
              float dax[ix + jx + 2], day[iy + jy + 2], daz[izp + jz + 2];
              e1d_row_f32_t<ix, jx>(a4.x, b4.x, i2p, ex);
              e1d_row_f32_t<iy, jy>(a4.y, b4.y, i2p, ey);
              e1d_row_f32_t<izp, jz>(a4.z, b4.z, i2p, ez);
              da_e1d_row_f32_t<ix, jx>(al_f, a4.x, b4.x, i2p, dax);
              da_e1d_row_f32_t<iy, jy>(al_f, a4.y, b4.y, i2p, day);
              da_e1d_row_f32_t<izp, jz>(al_f, a4.z, b4.z, i2p, daz);

              float ax_v = 0.0f;
              #pragma unroll
              for (int tx = 0; tx <= ix + jx + 1; ++tx) {
                #pragma unroll
                for (int uy = 0; uy <= iy + jy; ++uy) {
                  const float exy = dax[tx] * ey[uy];
                  #pragma unroll
                  for (int vz = 0; vz <= izp + jz; ++vz) {
                    ax_v = fmaf(exy * ez[vz], r_tab[tuv_idx(tx, uy, vz)], ax_v);
                  }
                }
              }
              float ay_v = 0.0f;
              #pragma unroll
              for (int tx = 0; tx <= ix + jx; ++tx) {
                #pragma unroll
                for (int uy = 0; uy <= iy + jy + 1; ++uy) {
                  const float exy = ex[tx] * day[uy];
                  #pragma unroll
                  for (int vz = 0; vz <= izp + jz; ++vz) {
                    ay_v = fmaf(exy * ez[vz], r_tab[tuv_idx(tx, uy, vz)], ay_v);
                  }
                }
              }
              float az_v = 0.0f;
              #pragma unroll
              for (int tx = 0; tx <= ix + jx; ++tx) {
                #pragma unroll
                for (int uy = 0; uy <= iy + jy; ++uy) {
                  const float e0xy = ex[tx] * ey[uy];
                  #pragma unroll
                  for (int vz = 0; vz <= izp + jz + 1; ++vz) {
                    az_v = fmaf(e0xy * daz[vz], r_tab[tuv_idx(tx, uy, vz)], az_v);
                  }
                }
              }
              l_ax = fmaf(w_sym, ax_v, l_ax);
              l_ay = fmaf(w_sym, ay_v, l_ay);
              l_az = fmaf(w_sym, az_v, l_az);

              if (include_grid_shift) {
                float gx_v = 0.0f, gy_v = 0.0f, gz_v = 0.0f;
                #pragma unroll
                for (int tx = 0; tx <= ix + jx; ++tx) {
                  #pragma unroll
                  for (int uy = 0; uy <= iy + jy; ++uy) {
                    const float e0xy = ex[tx] * ey[uy];
                    #pragma unroll
                    for (int vz = 0; vz <= izp + jz; ++vz) {
                      const float e0 = e0xy * ez[vz];
                      gx_v = fmaf(-e0, r_tab[tuv_idx(tx + 1, uy, vz)], gx_v);
                      gy_v = fmaf(-e0, r_tab[tuv_idx(tx, uy + 1, vz)], gy_v);
                      gz_v = fmaf(-e0, r_tab[tuv_idx(tx, uy, vz + 1)], gz_v);
                    }
                  }
                }
                const float w_half = 0.5f * w_sym;
                l_gx = fmaf(w_half, gx_v, l_gx);
                l_gy = fmaf(w_half, gy_v, l_gy);
                l_gz = fmaf(w_half, gz_v, l_gz);
              }
            });
          });
          gra_x += (double)l_ax;
          gra_y += (double)l_ay;
          gra_z += (double)l_az;
          grg_x += (double)l_gx;
          grg_y += (double)l_gy;
          grg_z += (double)l_gz;
        }
      }
    }
    __syncthreads();
  }
}

template <int LA, int N_SPINS>
__global__ void __launch_bounds__(128)
k_cosx_forces_la_t(
    int sh_offset,
    int n_pts,
    int m_funcs,
    int fmax_stride,
    int normalize,
    int include_grid_shift,
    const double* __restrict__ grid_pts,    // (n_pts, 3)
    const double* __restrict__ grid_w,      // (n_pts,) pre-multiplied by (-c_s)
    const int32_t* __restrict__ grid_atom,  // (n_pts,) parent atom index
    const float* __restrict__ f_mat,        // (n_spins, m_funcs, n_pts)
    const float* __restrict__ ft_mat,       // (n_spins, m_funcs, n_pts)
    const float* __restrict__ f_max,        // (n_blk, m_funcs) or (m_funcs,)
    const int32_t* __restrict__ sh_seg_ptr, // (n_sh, 4)
    const int32_t* __restrict__ sh_at_a,    // (n_sh,)
    const int32_t* __restrict__ sh_fa0,     // (n_sh,)
    const int32_t* __restrict__ pr_fb0,     // (n_dir_pairs,)
    const float4* __restrict__ pr_p4,       // (n_dir_pairs,)
    const float4* __restrict__ pr_a4,       // (n_dir_pairs,)
    const float4* __restrict__ pr_b4,       // (n_dir_pairs,)
    const float* __restrict__ pr_al,        // (n_dir_pairs,)
    double* __restrict__ dxyzqm             // (natom, 3)
) {
  constexpr int DEG_A = kAngDegC[LA];
  __shared__ float4 s_p4[kCosxFrcBatch];
  __shared__ float4 s_a4[kCosxFrcBatch];
  __shared__ float4 s_b4[kCosxFrcBatch];
  __shared__ float s_al[kCosxFrcBatch];
  __shared__ int32_t s_fb0[kCosxFrcBatch];
  __shared__ int32_t s_n_act;
  __shared__ float s_bmin[3][4];
  __shared__ float s_bmax[3][4];
  __shared__ float s_box[6];
  __shared__ double s_red[3][128];

  const int g = blockIdx.x * 128 + threadIdx.x;
  const bool g_valid = (g < n_pts);
  const int sh_a = sh_offset + blockIdx.y;

  const int seg0 = sh_seg_ptr[4 * sh_a + 0];
  const int seg1 = sh_seg_ptr[4 * sh_a + 1];
  const int seg2 = sh_seg_ptr[4 * sh_a + 2];
  const int seg3 = sh_seg_ptr[4 * sh_a + 3];
  const int aa = sh_at_a[sh_a];
  const int fa0 = sh_fa0[sh_a];

  const float* __restrict__ f_max_blk = f_max + (size_t)blockIdx.x * (size_t)fmax_stride;
  float fm_a = f_max_blk[fa0];
  #pragma unroll
  for (int ia = 1; ia < DEG_A; ++ia) fm_a = fmaxf(fm_a, f_max_blk[fa0 + ia]);
  if (fm_a < 1.0e-8f || seg0 >= seg3) return;

  float gx = 0.0f, gy = 0.0f, gz = 0.0f, wg_f = 0.0f;
  int ga_pt = -1;
  float fav[N_SPINS][DEG_A], ftav[N_SPINS][DEG_A];
  const size_t spin_stride = (size_t)m_funcs * (size_t)n_pts;
  bool pt_active = false;
  if (g_valid) {
    const double wg = grid_w[g];
    if (wg != 0.0) {
      pt_active = true;
      wg_f = (float)wg;
      gx = (float)grid_pts[3 * g + 0];
      gy = (float)grid_pts[3 * g + 1];
      gz = (float)grid_pts[3 * g + 2];
      ga_pt = grid_atom[g];
      #pragma unroll
      for (int s = 0; s < N_SPINS; ++s) {
        const size_t sb = (size_t)s * spin_stride + (size_t)g;
        #pragma unroll
        for (int ia = 0; ia < DEG_A; ++ia) {
          const float sa = (LA == 2 && normalize && (ia == 0 || ia == 2 || ia == 5))
              ? (float)kInvSqrt3 : 1.0f;
          const size_t oa = sb + (size_t)(fa0 + ia) * (size_t)n_pts;
          fav[s][ia] = sa * f_mat[oa];
          ftav[s][ia] = sa * ft_mat[oa];
        }
      }
    }
  }

  // Exact spatial bounding box of active points in this 128-pt block
  {
    float mn_x = pt_active ? gx : 1.0e30f;
    float mx_x = pt_active ? gx : -1.0e30f;
    float mn_y = pt_active ? gy : 1.0e30f;
    float mx_y = pt_active ? gy : -1.0e30f;
    float mn_z = pt_active ? gz : 1.0e30f;
    float mx_z = pt_active ? gz : -1.0e30f;
    for (int off = 16; off > 0; off >>= 1) {
      mn_x = fminf(mn_x, __shfl_down_sync(0xFFFFFFFFu, mn_x, off));
      mx_x = fmaxf(mx_x, __shfl_down_sync(0xFFFFFFFFu, mx_x, off));
      mn_y = fminf(mn_y, __shfl_down_sync(0xFFFFFFFFu, mn_y, off));
      mx_y = fmaxf(mx_y, __shfl_down_sync(0xFFFFFFFFu, mx_y, off));
      mn_z = fminf(mn_z, __shfl_down_sync(0xFFFFFFFFu, mn_z, off));
      mx_z = fmaxf(mx_z, __shfl_down_sync(0xFFFFFFFFu, mx_z, off));
    }
    const int warp_id = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
      s_bmin[0][warp_id] = mn_x; s_bmax[0][warp_id] = mx_x;
      s_bmin[1][warp_id] = mn_y; s_bmax[1][warp_id] = mx_y;
      s_bmin[2][warp_id] = mn_z; s_bmax[2][warp_id] = mx_z;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      for (int c = 0; c < 3; ++c) {
        s_box[c] = fminf(fminf(s_bmin[c][0], s_bmin[c][1]), fminf(s_bmin[c][2], s_bmin[c][3]));
        s_box[c + 3] = fmaxf(fmaxf(s_bmax[c][0], s_bmax[c][1]), fmaxf(s_bmax[c][2], s_bmax[c][3]));
      }
      s_n_act = (s_box[0] <= s_box[3]) ? 1 : 0;
    }
    __syncthreads();
    if (!s_n_act) return;
  }

  double gra_x = 0.0, gra_y = 0.0, gra_z = 0.0;
  double grg_x = 0.0, grg_y = 0.0, grg_z = 0.0;

  if (seg0 < seg1) {
    cosx_forces_seg_t<LA, 0, N_SPINS>(
        seg0, seg1, n_pts, spin_stride, g, pt_active, gx, gy, gz, wg_f, fm_a,
        normalize, include_grid_shift, f_mat, ft_mat, f_max_blk,
        pr_fb0, pr_p4, pr_a4, pr_b4, pr_al,
        s_box, s_p4, s_a4, s_b4, s_al, s_fb0, s_n_act,
        fav, ftav, gra_x, gra_y, gra_z, grg_x, grg_y, grg_z);
  }
  if (seg1 < seg2) {
    cosx_forces_seg_t<LA, 1, N_SPINS>(
        seg1, seg2, n_pts, spin_stride, g, pt_active, gx, gy, gz, wg_f, fm_a,
        normalize, include_grid_shift, f_mat, ft_mat, f_max_blk,
        pr_fb0, pr_p4, pr_a4, pr_b4, pr_al,
        s_box, s_p4, s_a4, s_b4, s_al, s_fb0, s_n_act,
        fav, ftav, gra_x, gra_y, gra_z, grg_x, grg_y, grg_z);
  }
  if (seg2 < seg3) {
    cosx_forces_seg_t<LA, 2, N_SPINS>(
        seg2, seg3, n_pts, spin_stride, g, pt_active, gx, gy, gz, wg_f, fm_a,
        normalize, include_grid_shift, f_mat, ft_mat, f_max_blk,
        pr_fb0, pr_p4, pr_a4, pr_b4, pr_al,
        s_box, s_p4, s_a4, s_b4, s_al, s_fb0, s_n_act,
        fav, ftav, gra_x, gra_y, gra_z, grg_x, grg_y, grg_z);
  }

  // Block-reduce gra across all 128 grid points -> ONE atomicAdd per block to dxyzqm[aa]!
  s_red[0][threadIdx.x] = gra_x;
  s_red[1][threadIdx.x] = gra_y;
  s_red[2][threadIdx.x] = gra_z;
  __syncthreads();
  for (int stride = 64; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_red[0][threadIdx.x] += s_red[0][threadIdx.x + stride];
      s_red[1][threadIdx.x] += s_red[1][threadIdx.x + stride];
      s_red[2][threadIdx.x] += s_red[2][threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (s_red[0][0] != 0.0) atomicAdd(&dxyzqm[3 * aa + 0], s_red[0][0]);
    if (s_red[1][0] != 0.0) atomicAdd(&dxyzqm[3 * aa + 1], s_red[1][0]);
    if (s_red[2][0] != 0.0) atomicAdd(&dxyzqm[3 * aa + 2], s_red[2][0]);
  }
  if (include_grid_shift && pt_active && ga_pt >= 0) {
    if (grg_x != 0.0) atomicAdd(&dxyzqm[3 * ga_pt + 0], grg_x);
    if (grg_y != 0.0) atomicAdd(&dxyzqm[3 * ga_pt + 1], grg_y);
    if (grg_z != 0.0) atomicAdd(&dxyzqm[3 * ga_pt + 2], grg_z);
  }
}

ffi::Error EvalCosxForcesImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> grid_pts,
    ffi::Buffer<ffi::F64> grid_w,
    ffi::Buffer<ffi::S32> grid_atom,
    ffi::Buffer<ffi::F32> f_mat,
    ffi::Buffer<ffi::F32> ft_mat,
    ffi::Buffer<ffi::F32> f_max,
    ffi::Buffer<ffi::S32> sh_seg_ptr,
    ffi::Buffer<ffi::S32> sh_at_a,
    ffi::Buffer<ffi::S32> sh_fa0,
    ffi::Buffer<ffi::S32> pr_fb0,
    ffi::Buffer<ffi::F32> pr_p4,
    ffi::Buffer<ffi::F32> pr_a4,
    ffi::Buffer<ffi::F32> pr_b4,
    ffi::Buffer<ffi::F32> pr_al,
    ffi::ResultBuffer<ffi::F64> dxyzqm_out,
    int64_t natom,
    int64_t m_funcs,
    int64_t normalize,
    int64_t include_grid_shift,
    int64_t n_sh_s,
    int64_t n_sh_p,
    int64_t n_sh_d) {
  const int n_pts = (int)grid_pts.dimensions()[0];
  const int n_spins = (int)f_mat.dimensions()[0];
  const int n_sh = (int)(n_sh_s + n_sh_p + n_sh_d);
  const int fmax_stride = (f_max.dimensions().size() >= 2) ? (int)m_funcs : 0;

  cudaMemsetAsync(dxyzqm_out->typed_data(), 0, (size_t)natom * 3 * sizeof(double), stream);
  if (n_sh > 0 && n_pts > 0 && n_spins > 0) {
    const int n_blk = (n_pts + 127) / 128;
    const float4* p4 = reinterpret_cast<const float4*>(pr_p4.typed_data());
    const float4* a4 = reinterpret_cast<const float4*>(pr_a4.typed_data());
    const float4* b4 = reinterpret_cast<const float4*>(pr_b4.typed_data());
    if (n_spins == 1) {
      if (n_sh_s > 0) {
        k_cosx_forces_la_t<0, 1><<<dim3(n_blk, (int)n_sh_s), 128, 0, stream>>>(
            0, n_pts, (int)m_funcs, fmax_stride, (int)normalize, (int)include_grid_shift,
            grid_pts.typed_data(), grid_w.typed_data(), grid_atom.typed_data(),
            f_mat.typed_data(), ft_mat.typed_data(), f_max.typed_data(),
            sh_seg_ptr.typed_data(), sh_at_a.typed_data(), sh_fa0.typed_data(),
            pr_fb0.typed_data(), p4, a4, b4, pr_al.typed_data(), dxyzqm_out->typed_data());
      }
      if (n_sh_p > 0) {
        k_cosx_forces_la_t<1, 1><<<dim3(n_blk, (int)n_sh_p), 128, 0, stream>>>(
            (int)n_sh_s, n_pts, (int)m_funcs, fmax_stride, (int)normalize, (int)include_grid_shift,
            grid_pts.typed_data(), grid_w.typed_data(), grid_atom.typed_data(),
            f_mat.typed_data(), ft_mat.typed_data(), f_max.typed_data(),
            sh_seg_ptr.typed_data(), sh_at_a.typed_data(), sh_fa0.typed_data(),
            pr_fb0.typed_data(), p4, a4, b4, pr_al.typed_data(), dxyzqm_out->typed_data());
      }
      if (n_sh_d > 0) {
        k_cosx_forces_la_t<2, 1><<<dim3(n_blk, (int)n_sh_d), 128, 0, stream>>>(
            (int)(n_sh_s + n_sh_p), n_pts, (int)m_funcs, fmax_stride, (int)normalize, (int)include_grid_shift,
            grid_pts.typed_data(), grid_w.typed_data(), grid_atom.typed_data(),
            f_mat.typed_data(), ft_mat.typed_data(), f_max.typed_data(),
            sh_seg_ptr.typed_data(), sh_at_a.typed_data(), sh_fa0.typed_data(),
            pr_fb0.typed_data(), p4, a4, b4, pr_al.typed_data(), dxyzqm_out->typed_data());
      }
    } else {
      if (n_sh_s > 0) {
        k_cosx_forces_la_t<0, 2><<<dim3(n_blk, (int)n_sh_s), 128, 0, stream>>>(
            0, n_pts, (int)m_funcs, fmax_stride, (int)normalize, (int)include_grid_shift,
            grid_pts.typed_data(), grid_w.typed_data(), grid_atom.typed_data(),
            f_mat.typed_data(), ft_mat.typed_data(), f_max.typed_data(),
            sh_seg_ptr.typed_data(), sh_at_a.typed_data(), sh_fa0.typed_data(),
            pr_fb0.typed_data(), p4, a4, b4, pr_al.typed_data(), dxyzqm_out->typed_data());
      }
      if (n_sh_p > 0) {
        k_cosx_forces_la_t<1, 2><<<dim3(n_blk, (int)n_sh_p), 128, 0, stream>>>(
            (int)n_sh_s, n_pts, (int)m_funcs, fmax_stride, (int)normalize, (int)include_grid_shift,
            grid_pts.typed_data(), grid_w.typed_data(), grid_atom.typed_data(),
            f_mat.typed_data(), ft_mat.typed_data(), f_max.typed_data(),
            sh_seg_ptr.typed_data(), sh_at_a.typed_data(), sh_fa0.typed_data(),
            pr_fb0.typed_data(), p4, a4, b4, pr_al.typed_data(), dxyzqm_out->typed_data());
      }
      if (n_sh_d > 0) {
        k_cosx_forces_la_t<2, 2><<<dim3(n_blk, (int)n_sh_d), 128, 0, stream>>>(
            (int)(n_sh_s + n_sh_p), n_pts, (int)m_funcs, fmax_stride, (int)normalize, (int)include_grid_shift,
            grid_pts.typed_data(), grid_w.typed_data(), grid_atom.typed_data(),
            f_mat.typed_data(), ft_mat.typed_data(), f_max.typed_data(),
            sh_seg_ptr.typed_data(), sh_at_a.typed_data(), sh_fa0.typed_data(),
            pr_fb0.typed_data(), p4, a4, b4, pr_al.typed_data(), dxyzqm_out->typed_data());
      }
    }
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

// 9. Exact FP64 Far-Field Cell-Multipole (FMM, L=10) Fused L2P + P2M Forces Kernel!
// In ONE pass over AO pairs:
//   - L2P shifts L_full[cell] -> exact FP64 rmm_sum[0..55] -> exact dV_mm/dR_qm!
//   - P2M shifts q0_scaled[0..34] -> M_cell[cell, 0..219] -> feeds M2P exact dV_mm/dR_mm!
__global__ void __launch_bounds__(128)
k_fmm_l2p_p2m_frc_f64(
    int n_pairs,
    int m_funcs,
    int normalize,
    double qmin_x,
    double qmin_y,
    double qmin_z,
    double inv_h,
    int nx,
    int ny,
    int nz,
    const double* __restrict__ rqm,
    const double* __restrict__ rho_tot,
    const double* __restrict__ cell_centers,
    const int32_t* __restrict__ grid_to_cell,
    const double* __restrict__ l_full,
    const int32_t* __restrict__ at_a_arr,
    const int32_t* __restrict__ at_b_arr,
    const int32_t* __restrict__ la_arr,
    const int32_t* __restrict__ lb_arr,
    const int32_t* __restrict__ fa0_arr,
    const int32_t* __restrict__ fb0_arr,
    const int32_t* __restrict__ same_sh_arr,
    const double* __restrict__ al_arr,
    const double* __restrict__ be_arr,
    const double* __restrict__ cacb_arr,
    double* __restrict__ dxyzqm_far,
    double* __restrict__ m_cell_out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_pairs) return;

  const double cacb = cacb_arr[idx];
  if (cacb == 0.0) return;

  const int aa = at_a_arr[idx];
  const int ab = at_b_arr[idx];
  const double al = al_arr[idx];
  const double be = be_arr[idx];
  const double p = al + be;
  const double inv_p = 1.0 / p;
  const double inv_2p = 0.5 * inv_p;

  const double rax = rqm[3 * aa + 0], ray = rqm[3 * aa + 1], raz = rqm[3 * aa + 2];
  const double rbx = rqm[3 * ab + 0], rby = rqm[3 * ab + 1], rbz = rqm[3 * ab + 2];
  const double dx_ab = rax - rbx, dy_ab = ray - rby, dz_ab = raz - rbz;
  const double mu_d2 = (al * be * inv_p) * (dx_ab * dx_ab + dy_ab * dy_ab + dz_ab * dz_ab);
  if (mu_d2 >= 45.0) return;

  const int la = la_arr[idx];
  const int lb = lb_arr[idx];
  const int l_ab = la + lb;
  const int fa0 = fa0_arr[idx];
  const int fb0 = fb0_arr[idx];
  const double sym_fac = same_sh_arr[idx] ? 1.0 : 2.0;
  const double kab = exp(-mu_d2);
  const double px = (al * rax + be * rbx) * inv_p;
  const double py = (al * ray + be * rby) * inv_p;
  const double pz = (al * raz + be * rbz) * inv_p;
  const double pref_v = cacb * kab * (2.0 * kPi * inv_p);

  const int cell = fmm_lookup_cell(px, py, pz, qmin_x, qmin_y, qmin_z, inv_h, nx, ny, nz, grid_to_cell);
  if (cell < 0) return;

  double ex[160], ey[160], ez[160];
  hermite_e_1d_f64(la + 1, lb + 2, px - rax, px - rbx, inv_2p, ex);
  hermite_e_1d_f64(la + 1, lb + 2, py - ray, py - rby, inv_2p, ey);
  hermite_e_1d_f64(la + 1, lb + 2, pz - raz, pz - rbz, inv_2p, ez);

  double gx_st, gy_st, gz_st;
  double q0_v[35], qx_v[56], qy_v[56], qz_v[56];
  build_pair_multipoles(
      la, lb, fa0, fb0, m_funcs, normalize, al, be, sym_fac, 0.0,
      ex, ey, ez, rho_tot, nullptr, false,
      gx_st, gy_st, gz_st, q0_v, qx_v, qy_v, qz_v);

  const int n_lo = tuv_offset(l_ab + 1);
  const int n_hi = tuv_offset(l_ab + 2);
  double qmax = 0.0;
  for (int i = 0; i < n_lo; ++i) {
    q0_v[i] *= pref_v;
    qmax = fmax(qmax, fabs(q0_v[i]));
  }
  for (int i = 0; i < n_hi; ++i) {
    qx_v[i] *= pref_v;
    qy_v[i] *= pref_v;
    qz_v[i] *= pref_v;
    qmax = fmax(qmax, fmax(fabs(qx_v[i]), fmax(fabs(qy_v[i]), fabs(qz_v[i]))));
  }
  if (qmax < 1.0e-14) return;

  const double dcx = px - cell_centers[3 * cell + 0];
  const double dcy = py - cell_centers[3 * cell + 1];
  const double dcz = pz - cell_centers[3 * cell + 2];
  const double scale_p = 0.5 * sqrt(kPi * inv_p);

  // 1. L2P: exact far-field QM gradient dV_mm/dR_qm
  double rmm_sum[56];
  fmm_l2p_shift_f64(l_full + (size_t)cell * kFmmCart, dcx, dcy, dcz, l_ab + 1, scale_p, rmm_sum);

  double gax = 0.0, gay = 0.0, gaz = 0.0;
  for (int i = 0; i < n_hi; ++i) {
    gax = fma(qx_v[i], rmm_sum[i], gax);
    gay = fma(qy_v[i], rmm_sum[i], gay);
    gaz = fma(qz_v[i], rmm_sum[i], gaz);
  }
  double ngcx = 0.0, ngcy = 0.0, ngcz = 0.0;
  int m_i = 0;
  for (int tot = 0; tot <= l_ab; ++tot) {
    for (int t = 0; t <= tot; ++t) {
      for (int u = 0; u <= tot - t; ++u) {
        int v = tot - t - u;
        double qm = q0_v[m_i++];
        ngcx = fma(qm, rmm_sum[tuv_idx(t + 1, u, v)], ngcx);
        ngcy = fma(qm, rmm_sum[tuv_idx(t, u + 1, v)], ngcy);
        ngcz = fma(qm, rmm_sum[tuv_idx(t, u, v + 1)], ngcz);
      }
    }
  }
  atomicAdd(&dxyzqm_far[3 * aa + 0], gax);
  atomicAdd(&dxyzqm_far[3 * aa + 1], gay);
  atomicAdd(&dxyzqm_far[3 * aa + 2], gaz);
  atomicAdd(&dxyzqm_far[3 * ab + 0], -gax + ngcx);
  atomicAdd(&dxyzqm_far[3 * ab + 1], -gay + ngcy);
  atomicAdd(&dxyzqm_far[3 * ab + 2], -gaz + ngcz);

  // 2. P2M: accumulate shifted cell multipole M_cell[cell, 0..219] for exact far-field dV_mm/dR_mm
  double q0_sc[35];
  for (int i = 0; i < n_lo; ++i) q0_sc[i] = q0_v[i] * scale_p;
  fmm_p2m_shift_add_f64(q0_sc, l_ab, dcx, dcy, dcz, m_cell_out + (size_t)cell * kFmmCartM);
}

ffi::Error EvalFrcVmmFmmFarImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> rqm,
    ffi::Buffer<ffi::F64> iz,
    ffi::Buffer<ffi::F64> rmm_far,
    ffi::Buffer<ffi::F64> qmm_far,
    ffi::Buffer<ffi::F64> rho_tot,
    ffi::Buffer<ffi::F64> cell_centers,
    ffi::Buffer<ffi::S32> grid_to_cell,
    ffi::Buffer<ffi::S32> ao_at_a,
    ffi::Buffer<ffi::S32> ao_at_b,
    ffi::Buffer<ffi::S32> ao_la,
    ffi::Buffer<ffi::S32> ao_lb,
    ffi::Buffer<ffi::S32> ao_fa0,
    ffi::Buffer<ffi::S32> ao_fb0,
    ffi::Buffer<ffi::S32> ao_same_sh,
    ffi::Buffer<ffi::F64> ao_al,
    ffi::Buffer<ffi::F64> ao_be,
    ffi::Buffer<ffi::F64> ao_cacb,
    ffi::ResultBuffer<ffi::F64> dxyzqm_far_out,
    ffi::ResultBuffer<ffi::F64> dxyzcl_far_out,
    ffi::ResultBuffer<ffi::F64> l_red_scratch,
    ffi::ResultBuffer<ffi::F64> l_full_scratch,
    ffi::ResultBuffer<ffi::F64> m_cell_scratch,
    ffi::ResultBuffer<ffi::F64> m_grad_red_scratch,
    int64_t m_funcs,
    int64_t normalize,
    double qmin_x,
    double qmin_y,
    double qmin_z,
    double inv_h,
    int64_t nx,
    int64_t ny,
    int64_t nz) {
  const int natom = (int)rqm.dimensions()[0];
  const int nsol_far = (int)qmm_far.dimensions()[0];
  const int n_cells = (int)cell_centers.dimensions()[0];
  const int n_pairs = (int)ao_at_a.dimensions()[0];

  cudaMemsetAsync(dxyzqm_far_out->typed_data(), 0, (size_t)natom * 3 * sizeof(double), stream);
  if (nsol_far > 0) {
    cudaMemsetAsync(dxyzcl_far_out->typed_data(), 0, (size_t)nsol_far * 3 * sizeof(double), stream);
    int blk_nm = (nsol_far + 127) / 128;
    k_frc_ens<<<blk_nm, 128, 0, stream>>>(
        natom, nsol_far, rqm.typed_data(), iz.typed_data(),
        rmm_far.typed_data(), qmm_far.typed_data(),
        dxyzqm_far_out->typed_data(), dxyzcl_far_out->typed_data());
  }

  if (n_cells > 0 && nsol_far > 0 && n_pairs > 0) {
    cudaMemsetAsync(l_red_scratch->typed_data(), 0, (size_t)n_cells * kFmmRed * sizeof(double), stream);
    cudaMemsetAsync(m_cell_scratch->typed_data(), 0, (size_t)n_cells * kFmmCartM * sizeof(double), stream);

    int target_splits = (320 + n_cells - 1) / n_cells;
    int max_splits = (nsol_far + 1023) / 1024;
    if (max_splits < 1) max_splits = 1;
    if (max_splits > 32) max_splits = 32;
    int n_splits = target_splits < max_splits ? target_splits : max_splits;
    if (n_splits < 1) n_splits = 1;

    dim3 grid_p2l(n_cells, n_splits);
    k_fmm_far_p2l_f64<<<grid_p2l, 128, 0, stream>>>(
        n_cells, nsol_far, n_splits,
        cell_centers.typed_data(), rmm_far.typed_data(), qmm_far.typed_data(),
        l_red_scratch->typed_data());

    int blk_exp = (n_cells + 63) / 64;
    k_fmm_expand_l_red_to_full_f64<<<blk_exp, 64, 0, stream>>>(
        n_cells, l_red_scratch->typed_data(), l_full_scratch->typed_data());

    int blk_l2p = (n_pairs + 127) / 128;
    k_fmm_l2p_p2m_frc_f64<<<blk_l2p, 128, 0, stream>>>(
        n_pairs, (int)m_funcs, (int)normalize,
        qmin_x, qmin_y, qmin_z, inv_h, (int)nx, (int)ny, (int)nz,
        rqm.typed_data(), rho_tot.typed_data(),
        cell_centers.typed_data(), grid_to_cell.typed_data(),
        l_full_scratch->typed_data(),
        ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
        ao_fa0.typed_data(), ao_fb0.typed_data(), ao_same_sh.typed_data(),
        ao_al.typed_data(), ao_be.typed_data(), ao_cacb.typed_data(),
        dxyzqm_far_out->typed_data(), m_cell_scratch->typed_data());

    int blk_red = (3 * n_cells + 63) / 64;
    k_fmm_reduce_m_to_grad_red_f64<<<blk_red, 64, 0, stream>>>(
        n_cells, m_cell_scratch->typed_data(), m_grad_red_scratch->typed_data());

    int blk_m2p = (nsol_far + 127) / 128;
    k_fmm_m2p_dcl_f32<<<blk_m2p, 128, 0, stream>>>(
        n_cells, nsol_far, cell_centers.typed_data(), m_grad_red_scratch->typed_data(),
        rmm_far.typed_data(), qmm_far.typed_data(), dxyzcl_far_out->typed_data());
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LioFrcVmmFmmFarF64,
    EvalFrcVmmFmmFarImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()   // rqm
        .Arg<ffi::Buffer<ffi::F64>>()   // iz
        .Arg<ffi::Buffer<ffi::F64>>()   // rmm_far
        .Arg<ffi::Buffer<ffi::F64>>()   // qmm_far
        .Arg<ffi::Buffer<ffi::F64>>()   // rho_tot
        .Arg<ffi::Buffer<ffi::F64>>()   // cell_centers
        .Arg<ffi::Buffer<ffi::S32>>()   // grid_to_cell
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_at_a
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_at_b
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_la
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_lb
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_fa0
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_fb0
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_same_sh
        .Arg<ffi::Buffer<ffi::F64>>()   // ao_al
        .Arg<ffi::Buffer<ffi::F64>>()   // ao_be
        .Arg<ffi::Buffer<ffi::F64>>()   // ao_cacb
        .Ret<ffi::Buffer<ffi::F64>>()   // dxyzqm_far
        .Ret<ffi::Buffer<ffi::F64>>()   // dxyzcl_far
        .Ret<ffi::Buffer<ffi::F64>>()   // l_red_scratch
        .Ret<ffi::Buffer<ffi::F64>>()   // l_full_scratch
        .Ret<ffi::Buffer<ffi::F64>>()   // m_cell_scratch
        .Ret<ffi::Buffer<ffi::F64>>()   // m_grad_red_scratch
        .Attr<int64_t>("m_funcs")
        .Attr<int64_t>("normalize")
        .Attr<double>("qmin_x")
        .Attr<double>("qmin_y")
        .Attr<double>("qmin_z")
        .Attr<double>("inv_h")
        .Attr<int64_t>("nx")
        .Attr<int64_t>("ny")
        .Attr<int64_t>("nz"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LioEvalPcGradF64,
    EvalPcGradImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()   // p_pos
        .Arg<ffi::Buffer<ffi::F64>>()   // p_exp
        .Arg<ffi::Buffer<ffi::F64>>()   // q_mult35
        .Arg<ffi::Buffer<ffi::S32>>()   // l_ab
        .Arg<ffi::Buffer<ffi::F64>>()   // rc
        .Arg<ffi::Buffer<ffi::F64>>()   // charges
        .Ret<ffi::Buffer<ffi::F64>>()   // r_sum_56
        .Ret<ffi::Buffer<ffi::F64>>()); // grad_rc

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LioEvalRik3cForcesF64,
    EvalRik3cForcesImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()   // rqm
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_at_a
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_at_b
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_la
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_lb
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_fa0
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_fb0
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_same_sh
        .Arg<ffi::Buffer<ffi::F64>>()   // ao_al
        .Arg<ffi::Buffer<ffi::F64>>()   // ao_be
        .Arg<ffi::Buffer<ffi::F64>>()   // ao_cacb
        .Arg<ffi::Buffer<ffi::S32>>()   // aux_at_c
        .Arg<ffi::Buffer<ffi::S32>>()   // aux_lc
        .Arg<ffi::Buffer<ffi::S32>>()   // aux_fc_loc
        .Arg<ffi::Buffer<ffi::F64>>()   // aux_gamma
        .Arg<ffi::Buffer<ffi::F64>>()   // aux_cc_over_g
        .Arg<ffi::Buffer<ffi::F64>>()   // gamma_3c
        .Ret<ffi::Buffer<ffi::F64>>()   // dxyzqm
        .Attr<int64_t>("m_funcs")
        .Attr<int64_t>("normalize")
        .Attr<double>("rmax"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LioCosxForcesF64,
    EvalCosxForcesImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()   // grid_pts
        .Arg<ffi::Buffer<ffi::F64>>()   // grid_w
        .Arg<ffi::Buffer<ffi::S32>>()   // grid_atom
        .Arg<ffi::Buffer<ffi::F32>>()   // f_mat
        .Arg<ffi::Buffer<ffi::F32>>()   // ft_mat
        .Arg<ffi::Buffer<ffi::F32>>()   // f_max
        .Arg<ffi::Buffer<ffi::S32>>()   // sh_seg_ptr
        .Arg<ffi::Buffer<ffi::S32>>()   // sh_at_a
        .Arg<ffi::Buffer<ffi::S32>>()   // sh_fa0
        .Arg<ffi::Buffer<ffi::S32>>()   // pr_fb0
        .Arg<ffi::Buffer<ffi::F32>>()   // pr_p4
        .Arg<ffi::Buffer<ffi::F32>>()   // pr_a4
        .Arg<ffi::Buffer<ffi::F32>>()   // pr_b4
        .Arg<ffi::Buffer<ffi::F32>>()   // pr_al
        .Ret<ffi::Buffer<ffi::F64>>()   // dxyzqm
        .Attr<int64_t>("natom")
        .Attr<int64_t>("m_funcs")
        .Attr<int64_t>("normalize")
        .Attr<int64_t>("include_grid_shift")
        .Attr<int64_t>("n_sh_s")
        .Attr<int64_t>("n_sh_p")
        .Attr<int64_t>("n_sh_d"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LioEvalNonxcForcesF64,
    EvalNonxcForcesImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()   // rqm
        .Arg<ffi::Buffer<ffi::F64>>()   // iz
        .Arg<ffi::Buffer<ffi::F64>>()   // rmm
        .Arg<ffi::Buffer<ffi::F64>>()   // qmm
        .Arg<ffi::Buffer<ffi::F64>>()   // rho_tot
        .Arg<ffi::Buffer<ffi::F64>>()   // neg_w
        .Arg<ffi::Buffer<ffi::F64>>()   // af
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_at_a
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_at_b
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_la
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_lb
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_fa0
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_fb0
        .Arg<ffi::Buffer<ffi::S32>>()   // ao_same_sh
        .Arg<ffi::Buffer<ffi::F64>>()   // ao_al
        .Arg<ffi::Buffer<ffi::F64>>()   // ao_be
        .Arg<ffi::Buffer<ffi::F64>>()   // ao_cacb
        .Arg<ffi::Buffer<ffi::S32>>()   // aux_at_c
        .Arg<ffi::Buffer<ffi::S32>>()   // aux_lc
        .Arg<ffi::Buffer<ffi::S32>>()   // aux_fc0
        .Arg<ffi::Buffer<ffi::F64>>()   // aux_gamma
        .Arg<ffi::Buffer<ffi::F64>>()   // aux_cc_over_g
        .Arg<ffi::Buffer<ffi::S32>>()   // g2_at_a
        .Arg<ffi::Buffer<ffi::S32>>()   // g2_at_b
        .Arg<ffi::Buffer<ffi::S32>>()   // g2_la
        .Arg<ffi::Buffer<ffi::S32>>()   // g2_lb
        .Arg<ffi::Buffer<ffi::S32>>()   // g2_fa0
        .Arg<ffi::Buffer<ffi::S32>>()   // g2_fb0
        .Arg<ffi::Buffer<ffi::S32>>()   // g2_same_sh
        .Arg<ffi::Buffer<ffi::F64>>()   // g2_al
        .Arg<ffi::Buffer<ffi::F64>>()   // g2_be
        .Arg<ffi::Buffer<ffi::F64>>()   // g2_pref
        .Ret<ffi::Buffer<ffi::F64>>()   // dxyzqm
        .Ret<ffi::Buffer<ffi::F64>>()   // dxyzcl
        .Ret<ffi::Buffer<ffi::F32>>()   // mp_scratch (n_pairs * 208)
        .Attr<int64_t>("m_funcs")
        .Attr<int64_t>("normalize")
        .Attr<double>("rmax"));
