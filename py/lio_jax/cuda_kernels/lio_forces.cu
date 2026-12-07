#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "lio_boys_hermite.cuh"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using namespace lio_cuda;

namespace {

constexpr int kMmFrcTile = 128;
constexpr int kAuxFrcTile = 64;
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
  if (idx >= n_pairs) return;

  float* mp = mp_buf + (size_t)idx * kMpStride;
  const double cacb = cacb_arr[idx];
  if (cacb == 0.0) {
    mp[4] = 0.0f;
    return;
  }

  const int aa = at_a_arr[idx];
  const int ab = at_b_arr[idx];
  const double al = al_arr[idx];
  const double be = be_arr[idx];
  const double p = al + be;
  const double inv_p = 1.0 / p;
  const double inv_2p = 0.5 * inv_p;
  const double rax = rqm[3 * aa + 0], ray = rqm[3 * aa + 1], raz = rqm[3 * aa + 2];
  const double rbx = rqm[3 * ab + 0], rby = rqm[3 * ab + 1], rbz = rqm[3 * ab + 2];
  const double dx = rax - rbx, dy = ray - rby, dz = raz - rbz;
  const double mu_d2 = (al * be * inv_p) * (dx * dx + dy * dy + dz * dz);
  const int fl_vmm = (mu_d2 < 45.0) ? 1 : 0;
  const int fl_3c = (mu_d2 < rmax) ? 2 : 0;
  const int flags = fl_vmm | fl_3c;
  if (flags == 0) {
    mp[4] = 0.0f;
    return;
  }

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
  const double pref_st = cacb * kab * (kPi32 / (p * sqrt(p)));
  const double pref_v = cacb * kab * (2.0 * kPi * inv_p);

  double ex[160], ey[160], ez[160];
  hermite_e_1d_f64(la + 1, lb + 2, px - rax, px - rbx, inv_2p, ex);
  hermite_e_1d_f64(la + 1, lb + 2, py - ray, py - rby, inv_2p, ey);
  hermite_e_1d_f64(la + 1, lb + 2, pz - raz, pz - rbz, inv_2p, ez);

  double q0_v[35], qx_v[56], qy_v[56], qz_v[56];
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
  const int n_hi = tuv_offset(l_ab + 2);
  mp[0] = (float)px;
  mp[1] = (float)py;
  mp[2] = (float)pz;
  mp[3] = (float)p;
  mp[4] = (float)flags;
  for (int i = 0; i < n_lo; ++i) {
    q0_v[i] *= pref_v;
    mp[5 + i] = (float)q0_v[i];
  }
  for (int i = 0; i < n_hi; ++i) {
    qx_v[i] *= pref_v;
    qy_v[i] *= pref_v;
    qz_v[i] *= pref_v;
    mp[40 + i] = (float)qx_v[i];
    mp[96 + i] = (float)qy_v[i];
    mp[152 + i] = (float)qz_v[i];
  }

  if (!fl_vmm) return;

  double rn_sum[56];
  for (int i = 0; i < n_hi; ++i) rn_sum[i] = 0.0;
  double r_nuc[56];
  for (int a = 0; a < natom; ++a) {
    double z = iz[a];
    if (z == 0.0) continue;
    hermite_r_3d_f64(l_ab + 1, p, px - rqm[3 * a + 0], py - rqm[3 * a + 1], pz - rqm[3 * a + 2], 1.0, r_nuc);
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
    atomicAdd(&dxyzqm[3 * a + 0], z * gnx);
    atomicAdd(&dxyzqm[3 * a + 1], z * gny);
    atomicAdd(&dxyzqm[3 * a + 2], z * gnz);
  }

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
        const float gam = s_gam[t];
        const float p_plus_g = pf + gam;
        const float eta = (pf * gam) / p_plus_g;
        const float scale = rsqrtf(p_plus_g);
        const float rx = pxf - s_rc_x[t];
        const float ry = pyf - s_rc_y[t];
        const float rz = pzf - s_rc_z[t];

        hermite_r_3d_f32(l_ab + lc + 1, eta, rx, ry, rz, scale, r_3c);

        float r_hi[56];
        if (lc == 0) {
          float w0 = s_qec[t][0];
          for (int i = 0; i < n_hi; ++i) r_hi[i] = w0 * r_3c[i];
        } else if (lc == 1) {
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

        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        for (int i = 0; i < n_hi; ++i) {
          gx = fmaf(qx_3[i], r_hi[i], gx);
          gy = fmaf(qy_3[i], r_hi[i], gy);
          gz = fmaf(qz_3[i], r_hi[i], gz);
        }
        gra_x += (double)gx;
        gra_y += (double)gy;
        gra_z += (double)gz;

        float gcx = 0.0f, gcy = 0.0f, gcz = 0.0f;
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
  }
  if (n_pairs > 0) {
    int blk_1e = (n_pairs + 127) / 128;
    k_frc_ao_st_vnuc<<<blk_1e, 128, 0, stream>>>(
        n_pairs, natom, (int)m_funcs, (int)normalize, rmax,
        rqm.typed_data(), iz.typed_data(), rho_tot.typed_data(), neg_w.typed_data(),
        ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
        ao_fa0.typed_data(), ao_fb0.typed_data(), ao_same_sh.typed_data(),
        ao_al.typed_data(), ao_be.typed_data(), ao_cacb.typed_data(),
        dxyzqm_out->typed_data(), mp_scratch->typed_data());

    if (nsol > 0) {
      int n_mm_splits = (nsol + 127) / 128;
      if (n_mm_splits > 16) n_mm_splits = 16;
      if (n_mm_splits < 1) n_mm_splits = 1;
      dim3 grid_vmm(blk_1e, n_mm_splits);
      k_frc_ao_vmm<<<grid_vmm, 128, 0, stream>>>(
          n_pairs, nsol, n_mm_splits,
          rmm.typed_data(), qmm.typed_data(),
          ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
          mp_scratch->typed_data(),
          dxyzqm_out->typed_data(), dxyzcl_out->typed_data());
    }

    if (k_aux > 0) {
      int n_splits = (n_pairs < 16384 && k_aux >= 64) ? 8 : ((n_pairs < 16384 && k_aux >= 32) ? 4 : 1);
      dim3 grid_3c(blk_1e, n_splits);
      k_frc_ao_3c<<<grid_3c, 128, 0, stream>>>(
          n_pairs, n_splits, k_aux, (int)normalize,
          rqm.typed_data(), af.typed_data(),
          ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
          mp_scratch->typed_data(),
          aux_at_c.typed_data(), aux_lc.typed_data(), aux_fc0.typed_data(),
          aux_gamma.typed_data(), aux_cc_over_g.typed_data(),
          dxyzqm_out->typed_data());
    }
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

}  // namespace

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
