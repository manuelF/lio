#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "lio_boys_hermite.cuh"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using namespace lio_cuda;

namespace {

constexpr int kMmTile = 128;
constexpr int kAux3cTile = 64;

// 1. Nuclear-nuclear (enuc) and QM-MM nuclear repulsion (ens)
__global__ void k_enuc(
    int natom,
    const double* __restrict__ rqm,
    const double* __restrict__ iz,
    double* __restrict__ enuc_out) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = natom * natom;
  double acc = 0.0;
  for (int k = idx; k < total; k += gridDim.x * blockDim.x) {
    int i = k / natom;
    int j = k - i * natom;
    if (j > i) {
      double dx = rqm[3 * i + 0] - rqm[3 * j + 0];
      double dy = rqm[3 * i + 1] - rqm[3 * j + 1];
      double dz = rqm[3 * i + 2] - rqm[3 * j + 2];
      double d = sqrt(fmax(dx * dx + dy * dy + dz * dz, 1.0e-30));
      acc += (iz[i] * iz[j]) / d;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffff, acc, off);
  }
  if ((threadIdx.x & 31) == 0 && acc != 0.0) {
    atomicAdd(enuc_out, acc);
  }
}

__global__ void k_ens(
    int natom,
    int nsol,
    const double* __restrict__ rqm,
    const double* __restrict__ iz,
    const double* __restrict__ rmm,
    const double* __restrict__ qmm,
    double* __restrict__ ens_out) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  double acc = 0.0;
  if (c < nsol) {
    double q = qmm[c];
    if (q != 0.0) {
      double cx = rmm[3 * c + 0];
      double cy = rmm[3 * c + 1];
      double cz = rmm[3 * c + 2];
      for (int a = 0; a < natom; ++a) {
        double dx = rqm[3 * a + 0] - cx;
        double dy = rqm[3 * a + 1] - cy;
        double dz = rqm[3 * a + 2] - cz;
        double d = sqrt(fmax(dx * dx + dy * dy + dz * dz, 1.0e-30));
        acc += (iz[a] * q) / d;
      }
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffff, acc, off);
  }
  if ((threadIdx.x & 31) == 0 && acc != 0.0) {
    atomicAdd(ens_out, acc);
  }
}

// 2. 2-Center Auxiliary Metric G (Md, Md) in exact FP64 (1 thread per aux pair)
__global__ void k_aux_2c_g(
    int n_cd,
    int md,
    int normalize,
    const double* __restrict__ rqm,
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
    double* __restrict__ g_mat) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_cd) return;

  const int aa = at_a[idx];
  const int ab = at_b[idx];
  const int la = la_arr[idx];
  const int lb = lb_arr[idx];
  const int fa0 = fa0_arr[idx];
  const int fb0 = fb0_arr[idx];
  const int same_sh = same_sh_arr[idx];
  const double al = al_arr[idx];
  const double be = be_arr[idx];
  const double pref = pref_arr[idx];
  const double eta = (al * be) / (al + be);

  const double rx = rqm[3 * aa + 0] - rqm[3 * ab + 0];
  const double ry = rqm[3 * aa + 1] - rqm[3 * ab + 1];
  const double rz = rqm[3 * aa + 2] - rqm[3 * ab + 2];

  double r_tab[35];
  hermite_r_3d_f64(la + lb, eta, rx, ry, rz, pref, r_tab);

  const double inv_2a = 0.5 / al;
  const double inv_2b = 0.5 / be;
  const int deg_a = kAngDeg[la];
  const int deg_b = kAngDeg[lb];

  for (int ia = 0; ia < deg_a; ++ia) {
    int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
    double sa = comp_axial_scale(la, ia, normalize);
    int tax[2], tay[2], taz[2];
    double cax[2], cay[2], caz[2];
    int nax = sc_terms_1d(ix, inv_2a, tax, cax);
    int nay = sc_terms_1d(iy, inv_2a, tay, cay);
    int naz = sc_terms_1d(izp, inv_2a, taz, caz);

    for (int ib = 0; ib < deg_b; ++ib) {
      if (same_sh && ia < ib) continue;
      int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
      double sab = sa * comp_axial_scale(lb, ib, normalize);
      int tbx[2], tby[2], tbz[2];
      double cbx[2], cby[2], cbz[2];
      int nbx = sc_terms_1d(jx, inv_2b, tbx, cbx);
      int nby = sc_terms_1d(jy, inv_2b, tby, cby);
      int nbz = sc_terms_1d(jz, inv_2b, tbz, cbz);

      double acc = 0.0;
      for (int ax = 0; ax < nax; ++ax) {
        for (int ay = 0; ay < nay; ++ay) {
          for (int az = 0; az < naz; ++az) {
            double ca = cax[ax] * cay[ay] * caz[az];
            for (int bx = 0; bx < nbx; ++bx) {
              for (int by = 0; by < nby; ++by) {
                for (int bz = 0; bz < nbz; ++bz) {
                  int tp = tbx[bx], up = tby[by], vp = tbz[bz];
                  double sign = ((tp + up + vp) & 1) ? -1.0 : 1.0;
                  double cb = sign * cbx[bx] * cby[by] * cbz[bz];
                  acc += (ca * cb) * r_tab[tuv_idx(tax[ax] + tp, tay[ay] + up, taz[az] + vp)];
                }
              }
            }
          }
        }
      }

      int fa = fa0 + ia;
      int fb = fb0 + ib;
      int hi = (fa >= fb) ? fa : fb;
      int lo = (fa >= fb) ? fb : fa;
      atomicAdd(&g_mat[hi * md + lo], sab * acc);
    }
  }
}

__global__ void k_symmetrize_lower_to_full(int n, double* __restrict__ mat) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n * n;
  if (idx >= total) return;
  int r = idx / n;
  int c = idx - r * n;
  if (c > r) {
    mat[r * n + c] = mat[c * n + r];
  }
}

// 3a. Exact FP64 1e (S, T, V_nuc) — zero MM loop, low stack, high occupancy!
__global__ void __launch_bounds__(128)
k_ao_1e_st_vnuc(
    int n_pairs,
    int natom,
    int m_funcs,
    int normalize,
    const double* __restrict__ rqm,
    const double* __restrict__ iz,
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
    double* __restrict__ s_mat,     // (M, M) lower-tri filled then symmetrized
    double* __restrict__ h_gas,     // (MM,)
    double* __restrict__ h_tot      // (MM,) also receives h_gas
) {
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
  const double dx = rax - rbx, dy = ray - rby, dz = raz - rbz;
  const double mu_d2 = (al * be * inv_p) * (dx * dx + dy * dy + dz * dz);
  if (mu_d2 >= 45.0) return;

  const int la = la_arr[idx];
  const int lb = lb_arr[idx];
  const int l_ab = la + lb;
  const int fa0 = fa0_arr[idx];
  const int fb0 = fb0_arr[idx];
  const int same_sh = same_sh_arr[idx];
  const double kab = exp(-mu_d2);
  const double px = (al * rax + be * rbx) * inv_p;
  const double py = (al * ray + be * rby) * inv_p;
  const double pz = (al * raz + be * rbz) * inv_p;
  const double pref_st = cacb * kab * (kPi32 / (p * sqrt(p)));
  const double pref_v = cacb * kab * (2.0 * kPi * inv_p);

  const int n_tuv = tuv_offset(l_ab + 1);
  double rn_vec[35];
  for (int m = 0; m < n_tuv; ++m) rn_vec[m] = 0.0;
  {
    double r_tab[35];
    for (int a = 0; a < natom; ++a) {
      double z = iz[a];
      if (z == 0.0) continue;
      hermite_r_3d_f64(l_ab, p, px - rqm[3 * a + 0], py - rqm[3 * a + 1], pz - rqm[3 * a + 2], -z, r_tab);
      for (int m = 0; m < n_tuv; ++m) rn_vec[m] += r_tab[m];
    }
  }

  // 1D Hermite E_x, E_y, E_z (la <= 2, lb + 2 <= 4)
  double ex[160], ey[160], ez[160];
  hermite_e_1d_f64(la, lb + 2, px - rax, px - rbx, inv_2p, ex);
  hermite_e_1d_f64(la, lb + 2, py - ray, py - rby, inv_2p, ey);
  hermite_e_1d_f64(la, lb + 2, pz - raz, pz - rbz, inv_2p, ez);

  const int deg_a = kAngDeg[la];
  const int deg_b = kAngDeg[lb];
  const double be2 = 4.0 * be * be;

  for (int ia = 0; ia < deg_a; ++ia) {
    int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
    double sa = comp_axial_scale(la, ia, normalize);
    int fa = fa0 + ia;

    for (int ib = 0; ib < deg_b; ++ib) {
      if (same_sh && ia < ib) continue;
      int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
      double sab = sa * comp_axial_scale(lb, ib, normalize);
      int fb = fb0 + ib;

      double sx0 = ex[e1d_idx(ix, jx, 0)];
      double sy0 = ey[e1d_idx(iy, jy, 0)];
      double sz0 = ez[e1d_idx(izp, jz, 0)];
      double s_val = (sab * pref_st) * (sx0 * sy0 * sz0);

      double tx = -0.5 * (
          be2 * ex[e1d_idx(ix, jx + 2, 0)]
          - 2.0 * be * (double)(2 * jx + 1) * sx0
          + ((jx >= 2) ? (double)(jx * (jx - 1)) * ex[e1d_idx(ix, jx - 2, 0)] : 0.0));
      double ty = -0.5 * (
          be2 * ey[e1d_idx(iy, jy + 2, 0)]
          - 2.0 * be * (double)(2 * jy + 1) * sy0
          + ((jy >= 2) ? (double)(jy * (jy - 1)) * ey[e1d_idx(iy, jy - 2, 0)] : 0.0));
      double tz = -0.5 * (
          be2 * ez[e1d_idx(izp, jz + 2, 0)]
          - 2.0 * be * (double)(2 * jz + 1) * sz0
          + ((jz >= 2) ? (double)(jz * (jz - 1)) * ez[e1d_idx(izp, jz - 2, 0)] : 0.0));
      double t_val = (sab * pref_st) * (tx * sy0 * sz0 + sx0 * ty * sz0 + sx0 * sy0 * tz);

      double vn_val = 0.0;
      for (int t = 0; t <= ix + jx; ++t) {
        double ext = ex[e1d_idx(ix, jx, t)];
        for (int u = 0; u <= iy + jy; ++u) {
          double exy = ext * ey[e1d_idx(iy, jy, u)];
          for (int v = 0; v <= izp + jz; ++v) {
            double e3 = exy * ez[e1d_idx(izp, jz, v)];
            vn_val += e3 * rn_vec[tuv_idx(t, u, v)];
          }
        }
      }
      vn_val *= (sab * pref_v);

      int hi = (fa >= fb) ? fa : fb;
      int lo = (fa >= fb) ? fb : fa;
      int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;

      atomicAdd(&s_mat[hi * m_funcs + lo], s_val);
      double h_g = t_val + vn_val;
      atomicAdd(&h_gas[kk], h_g);
      atomicAdd(&h_tot[kk], h_g);
    }
  }
}

// Helper for compile-time register-only V_mm accumulation across one shared-memory tile
template <int L_AB>
__device__ __forceinline__ void accum_vmm_tile_t(
    int tile_n, float pf, float pxf, float pyf, float pzf,
    const float* __restrict__ sx, const float* __restrict__ sy,
    const float* __restrict__ sz, const float* __restrict__ sq,
    double* __restrict__ rmm_out) {
  constexpr int N_TUV = tuv_offset(L_AB + 1);
  float acc[N_TUV];
  #pragma unroll
  for (int m = 0; m < N_TUV; ++m) acc[m] = 0.0f;

  for (int t = 0; t < tile_n; ++t) {
    float q = sq[t];
    if (q == 0.0f) continue;
    float r_tab[N_TUV];
    hermite_r_3d_f32_t<L_AB>(pf, pxf - sx[t], pyf - sy[t], pzf - sz[t], -q, r_tab);
    #pragma unroll
    for (int m = 0; m < N_TUV; ++m) acc[m] += r_tab[m];
  }
  #pragma unroll
  for (int m = 0; m < N_TUV; ++m) rmm_out[m] += (double)acc[m];
}

// 3b. Ultra-fast 2D-split register-only V_mm kernel (FP32 Hermite + FP64 acc)
// Grid: (ceil(n_pairs / 128), n_mm_splits) -> saturates ALL 80 SMs!
__global__ void __launch_bounds__(128)
k_ao_vmm(
    int n_pairs,
    int nsol,
    int n_splits,
    int m_funcs,
    int normalize,
    const double* __restrict__ rqm,
    const double* __restrict__ rmm,
    const double* __restrict__ qmm,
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
    double* __restrict__ h_tot      // (MM,)
) {
  __shared__ float s_mm_x[kMmTile];
  __shared__ float s_mm_y[kMmTile];
  __shared__ float s_mm_z[kMmTile];
  __shared__ float s_mm_q[kMmTile];

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int split = blockIdx.y;
  const int chunk = (nsol + n_splits - 1) / n_splits;
  const int m_begin = split * chunk;
  int m_end = m_begin + chunk;
  if (m_end > nsol) m_end = nsol;
  if (m_begin >= m_end) return;

  bool active = false;
  int la = 0, lb = 0, l_ab = 0, fa0 = 0, fb0 = 0, same_sh = 0;
  double inv_2p = 0.25;
  double rax = 0.0, ray = 0.0, raz = 0.0;
  double rbx = 0.0, rby = 0.0, rbz = 0.0;
  double px = 0.0, py = 0.0, pz = 0.0, pref_v = 0.0;
  float pf = 2.0f, pxf = 0.0f, pyf = 0.0f, pzf = 0.0f;

  if (idx < n_pairs) {
    const double cacb = cacb_arr[idx];
    if (cacb != 0.0) {
      int aa = at_a_arr[idx];
      int ab = at_b_arr[idx];
      double al = al_arr[idx];
      double be = be_arr[idx];
      double p = al + be;
      double inv_p = 1.0 / p;
      inv_2p = 0.5 * inv_p;
      rax = rqm[3 * aa + 0]; ray = rqm[3 * aa + 1]; raz = rqm[3 * aa + 2];
      rbx = rqm[3 * ab + 0]; rby = rqm[3 * ab + 1]; rbz = rqm[3 * ab + 2];
      double dx = rax - rbx, dy = ray - rby, dz = raz - rbz;
      double mu_d2 = (al * be * inv_p) * (dx * dx + dy * dy + dz * dz);
      if (mu_d2 < 45.0) {
        active = true;
        la = la_arr[idx];
        lb = lb_arr[idx];
        l_ab = la + lb;
        fa0 = fa0_arr[idx];
        fb0 = fb0_arr[idx];
        same_sh = same_sh_arr[idx];
        double kab = exp(-mu_d2);
        px = (al * rax + be * rbx) * inv_p;
        py = (al * ray + be * rby) * inv_p;
        pz = (al * raz + be * rbz) * inv_p;
        pf = (float)p;
        pxf = (float)px;
        pyf = (float)py;
        pzf = (float)pz;
        pref_v = cacb * kab * (2.0 * kPi * inv_p);
      }
    }
  }

  double rmm_vec[35];
  const int n_tuv = active ? tuv_offset(l_ab + 1) : 0;
  for (int m = 0; m < n_tuv; ++m) rmm_vec[m] = 0.0;

  for (int m0 = m_begin; m0 < m_end; m0 += kMmTile) {
    int tile_n = m_end - m0;
    if (tile_n > kMmTile) tile_n = kMmTile;
    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int c = m0 + t;
      s_mm_x[t] = (float)rmm[3 * c + 0];
      s_mm_y[t] = (float)rmm[3 * c + 1];
      s_mm_z[t] = (float)rmm[3 * c + 2];
      s_mm_q[t] = (float)qmm[c];
    }
    __syncthreads();

    if (active) {
      switch (l_ab) {
        case 0: accum_vmm_tile_t<0>(tile_n, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, rmm_vec); break;
        case 1: accum_vmm_tile_t<1>(tile_n, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, rmm_vec); break;
        case 2: accum_vmm_tile_t<2>(tile_n, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, rmm_vec); break;
        case 3: accum_vmm_tile_t<3>(tile_n, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, rmm_vec); break;
        default: accum_vmm_tile_t<4>(tile_n, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, rmm_vec); break;
      }
    }
    __syncthreads();
  }

  if (!active) return;

  if (l_ab == 0) {
    int hi = (fa0 >= fb0) ? fa0 : fb0;
    int lo = (fa0 >= fb0) ? fb0 : fa0;
    int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
    atomicAdd(&h_tot[kk], pref_v * rmm_vec[0]);
    return;
  }

  double ex[45], ey[45], ez[45];
  hermite_e_1d_small_f64(la, lb, px - rax, px - rbx, inv_2p, ex);
  hermite_e_1d_small_f64(la, lb, py - ray, py - rby, inv_2p, ey);
  hermite_e_1d_small_f64(la, lb, pz - raz, pz - rbz, inv_2p, ez);

  const int deg_a = kAngDeg[la];
  const int deg_b = kAngDeg[lb];
  for (int ia = 0; ia < deg_a; ++ia) {
    int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
    double sa = comp_axial_scale(la, ia, normalize);
    int fa = fa0 + ia;
    for (int ib = 0; ib < deg_b; ++ib) {
      if (same_sh && ia < ib) continue;
      int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
      double sab = sa * comp_axial_scale(lb, ib, normalize);
      int fb = fb0 + ib;

      double vm_val = 0.0;
      for (int t = 0; t <= ix + jx; ++t) {
        double ext = ex[e1d_s_idx(ix, jx, t)];
        for (int u = 0; u <= iy + jy; ++u) {
          double exy = ext * ey[e1d_s_idx(iy, jy, u)];
          for (int v = 0; v <= izp + jz; ++v) {
            vm_val += (exy * ez[e1d_s_idx(izp, jz, v)]) * rmm_vec[tuv_idx(t, u, v)];
          }
        }
      }
      int hi = (fa >= fb) ? fa : fb;
      int lo = (fa >= fb) ? fb : fa;
      int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
      atomicAdd(&h_tot[kk], (sab * pref_v) * vm_val);
    }
  }
}

// 4. Exact FP64 3-Center RI-J Integrals cool_d (Md, MM)
// Shared-memory tiled aux prims, table Boys, compact E[45], direct lc=0/1/2 (zero dc[35]!), 2D split!
__global__ void __launch_bounds__(128)
k_ao_3c_f64(
    int n_pairs,
    int n_splits,
    int k_aux,
    int m_funcs,
    int mm,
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
    const int32_t* __restrict__ aux_fc0,
    const double* __restrict__ aux_gamma,
    const double* __restrict__ aux_cc_over_g,
    double* __restrict__ cool_d      // (Md, MM)
) {
  __shared__ int s_lc[kAux3cTile];
  __shared__ int s_fc0[kAux3cTile];
  __shared__ double s_gam[kAux3cTile];
  __shared__ double s_ccg[kAux3cTile];
  __shared__ double s_rcx[kAux3cTile];
  __shared__ double s_rcy[kAux3cTile];
  __shared__ double s_rcz[kAux3cTile];

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int split = blockIdx.y;
  const int k_chunk = (k_aux + n_splits - 1) / n_splits;
  const int k_begin = split * k_chunk;
  int k_end = k_begin + k_chunk;
  if (k_end > k_aux) k_end = k_aux;
  if (k_begin >= k_end) return;

  bool active = false;
  int la = 0, lb = 0, l_ab = 0, fa0 = 0, fb0 = 0, same_sh = 0;
  double p = 2.0, px = 0.0, py = 0.0, pz = 0.0, pref_b = 0.0;
  double ex[45], ey[45], ez[45];

  if (idx < n_pairs) {
    const double cacb = cacb_arr[idx];
    if (cacb != 0.0) {
      int aa = at_a_arr[idx];
      int ab = at_b_arr[idx];
      double al = al_arr[idx];
      double be = be_arr[idx];
      p = al + be;
      double inv_p = 1.0 / p;
      double rax = rqm[3 * aa + 0], ray = rqm[3 * aa + 1], raz = rqm[3 * aa + 2];
      double rbx = rqm[3 * ab + 0], rby = rqm[3 * ab + 1], rbz = rqm[3 * ab + 2];
      double dx = rax - rbx, dy = ray - rby, dz = raz - rbz;
      double mu_d2 = (al * be * inv_p) * (dx * dx + dy * dy + dz * dz);
      if (mu_d2 < rmax) {
        active = true;
        la = la_arr[idx];
        lb = lb_arr[idx];
        l_ab = la + lb;
        fa0 = fa0_arr[idx];
        fb0 = fb0_arr[idx];
        same_sh = same_sh_arr[idx];
        px = (al * rax + be * rbx) * inv_p;
        py = (al * ray + be * rby) * inv_p;
        pz = (al * raz + be * rbz) * inv_p;
        pref_b = cacb * exp(-mu_d2) * (kPi5 * inv_p);
        if (l_ab > 0) {
          double inv_2p = 0.5 * inv_p;
          hermite_e_1d_small_f64(la, lb, px - rax, px - rbx, inv_2p, ex);
          hermite_e_1d_small_f64(la, lb, py - ray, py - rby, inv_2p, ey);
          hermite_e_1d_small_f64(la, lb, pz - raz, pz - rbz, inv_2p, ez);
        }
      }
    }
  }

  const int deg_a = active ? kAngDeg[la] : 0;
  const int deg_b = active ? kAngDeg[lb] : 0;
  const double sc_ax = normalize ? kInvSqrt3 : 1.0;
  const int ss_kk = (active && l_ab == 0)
      ? (((fa0 >= fb0) ? fb0 : fa0) * (2 * m_funcs - ((fa0 >= fb0) ? fb0 : fa0) - 1)) / 2
            + ((fa0 >= fb0) ? fa0 : fb0)
      : 0;

  for (int k0 = k_begin; k0 < k_end; k0 += kAux3cTile) {
    int tile_n = k_end - k0;
    if (tile_n > kAux3cTile) tile_n = kAux3cTile;
    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int k = k0 + t;
      int ac = aux_at_c[k];
      s_lc[t] = aux_lc[k];
      s_fc0[t] = aux_fc0[k];
      s_gam[t] = aux_gamma[k];
      s_ccg[t] = aux_cc_over_g[k];
      s_rcx[t] = rqm[3 * ac + 0];
      s_rcy[t] = rqm[3 * ac + 1];
      s_rcz[t] = rqm[3 * ac + 2];
    }
    __syncthreads();

    if (active) {
      if (l_ab == 0) {
        double r_tab[10];
        for (int tk = 0; tk < tile_n; ++tk) {
          int lc = s_lc[tk];
          int fc0 = s_fc0[tk];
          double gam = s_gam[tk];
          double p_plus_g = p + gam;
          double eta = (p * gam) / p_plus_g;
          double scale = pref_b * s_ccg[tk] * rsqrt(p_plus_g);
          double rx = px - s_rcx[tk];
          double ry = py - s_rcy[tk];
          double rz = pz - s_rcz[tk];

          if (lc == 0) {
            hermite_r_3d_f64_t<0>(eta, rx, ry, rz, scale, r_tab);
            atomicAdd(&cool_d[(size_t)fc0 * (size_t)mm + (size_t)ss_kk], r_tab[0]);
          } else if (lc == 1) {
            hermite_r_3d_f64_t<1>(eta, rx, ry, rz, scale, r_tab);
            double neg_i2g = -0.5 / gam;
            atomicAdd(&cool_d[(size_t)(fc0 + 0) * (size_t)mm + (size_t)ss_kk], neg_i2g * r_tab[3]);
            atomicAdd(&cool_d[(size_t)(fc0 + 1) * (size_t)mm + (size_t)ss_kk], neg_i2g * r_tab[2]);
            atomicAdd(&cool_d[(size_t)(fc0 + 2) * (size_t)mm + (size_t)ss_kk], neg_i2g * r_tab[1]);
          } else {
            hermite_r_3d_f64_t<2>(eta, rx, ry, rz, scale, r_tab);
            double i2g = 0.5 / gam;
            double i2g2 = i2g * i2g;
            double r0 = i2g * r_tab[0];
            atomicAdd(&cool_d[(size_t)(fc0 + 0) * (size_t)mm + (size_t)ss_kk], sc_ax * (r0 + i2g2 * r_tab[9]));
            atomicAdd(&cool_d[(size_t)(fc0 + 1) * (size_t)mm + (size_t)ss_kk], i2g2 * r_tab[8]);
            atomicAdd(&cool_d[(size_t)(fc0 + 2) * (size_t)mm + (size_t)ss_kk], sc_ax * (r0 + i2g2 * r_tab[6]));
            atomicAdd(&cool_d[(size_t)(fc0 + 3) * (size_t)mm + (size_t)ss_kk], i2g2 * r_tab[7]);
            atomicAdd(&cool_d[(size_t)(fc0 + 4) * (size_t)mm + (size_t)ss_kk], i2g2 * r_tab[5]);
            atomicAdd(&cool_d[(size_t)(fc0 + 5) * (size_t)mm + (size_t)ss_kk], sc_ax * (r0 + i2g2 * r_tab[4]));
          }
        }
      } else {
        double r_tab[84];
        for (int tk = 0; tk < tile_n; ++tk) {
          int lc = s_lc[tk];
          int fc0 = s_fc0[tk];
          double gam = s_gam[tk];
          double p_plus_g = p + gam;
          double eta = (p * gam) / p_plus_g;
          double scale = pref_b * s_ccg[tk] * rsqrt(p_plus_g);
          double rx = px - s_rcx[tk];
          double ry = py - s_rcy[tk];
          double rz = pz - s_rcz[tk];

          hermite_r_3d_f64(l_ab + lc, eta, rx, ry, rz, scale, r_tab);

          if (lc == 0) {
            size_t row0 = (size_t)fc0 * (size_t)mm;
            for (int ia = 0; ia < deg_a; ++ia) {
              int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
              double sa = comp_axial_scale(la, ia, normalize);
              int fa = fa0 + ia;
              for (int ib = 0; ib < deg_b; ++ib) {
                if (same_sh && ia < ib) continue;
                int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
                double sab = sa * comp_axial_scale(lb, ib, normalize);
                int fb = fb0 + ib;
                double v0 = 0.0;
                for (int t = 0; t <= ix + jx; ++t) {
                  double ext = ex[e1d_s_idx(ix, jx, t)];
                  for (int u = 0; u <= iy + jy; ++u) {
                    double exy = ext * ey[e1d_s_idx(iy, jy, u)];
                    for (int v = 0; v <= izp + jz; ++v) {
                      v0 += (exy * ez[e1d_s_idx(izp, jz, v)]) * r_tab[tuv_idx(t, u, v)];
                    }
                  }
                }
                int hi = (fa >= fb) ? fa : fb;
                int lo = (fa >= fb) ? fb : fa;
                int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
                atomicAdd(&cool_d[row0 + (size_t)kk], sab * v0);
              }
            }
          } else if (lc == 1) {
            double neg_i2g = -0.5 / gam;
            size_t row0 = (size_t)(fc0 + 0) * (size_t)mm;
            size_t row1 = (size_t)(fc0 + 1) * (size_t)mm;
            size_t row2 = (size_t)(fc0 + 2) * (size_t)mm;
            for (int ia = 0; ia < deg_a; ++ia) {
              int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
              double sa = comp_axial_scale(la, ia, normalize);
              int fa = fa0 + ia;
              for (int ib = 0; ib < deg_b; ++ib) {
                if (same_sh && ia < ib) continue;
                int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
                double sab = sa * comp_axial_scale(lb, ib, normalize) * neg_i2g;
                int fb = fb0 + ib;
                double vx = 0.0, vy = 0.0, vz = 0.0;
                for (int t = 0; t <= ix + jx; ++t) {
                  double ext = ex[e1d_s_idx(ix, jx, t)];
                  for (int u = 0; u <= iy + jy; ++u) {
                    double exy = ext * ey[e1d_s_idx(iy, jy, u)];
                    for (int v = 0; v <= izp + jz; ++v) {
                      double e3 = exy * ez[e1d_s_idx(izp, jz, v)];
                      vx += e3 * r_tab[tuv_idx(t + 1, u, v)];
                      vy += e3 * r_tab[tuv_idx(t, u + 1, v)];
                      vz += e3 * r_tab[tuv_idx(t, u, v + 1)];
                    }
                  }
                }
                int hi = (fa >= fb) ? fa : fb;
                int lo = (fa >= fb) ? fb : fa;
                int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
                atomicAdd(&cool_d[row0 + (size_t)kk], sab * vx);
                atomicAdd(&cool_d[row1 + (size_t)kk], sab * vy);
                atomicAdd(&cool_d[row2 + (size_t)kk], sab * vz);
              }
            }
          } else {
            double i2g = 0.5 / gam;
            double i2g2 = i2g * i2g;
            size_t row0 = (size_t)(fc0 + 0) * (size_t)mm;
            size_t row1 = (size_t)(fc0 + 1) * (size_t)mm;
            size_t row2 = (size_t)(fc0 + 2) * (size_t)mm;
            size_t row3 = (size_t)(fc0 + 3) * (size_t)mm;
            size_t row4 = (size_t)(fc0 + 4) * (size_t)mm;
            size_t row5 = (size_t)(fc0 + 5) * (size_t)mm;
            for (int ia = 0; ia < deg_a; ++ia) {
              int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
              double sa = comp_axial_scale(la, ia, normalize);
              int fa = fa0 + ia;
              for (int ib = 0; ib < deg_b; ++ib) {
                if (same_sh && ia < ib) continue;
                int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
                double sab = sa * comp_axial_scale(lb, ib, normalize);
                int fb = fb0 + ib;
                double v000 = 0.0, v200 = 0.0, v110 = 0.0, v020 = 0.0, v101 = 0.0, v011 = 0.0, v002 = 0.0;
                for (int t = 0; t <= ix + jx; ++t) {
                  double ext = ex[e1d_s_idx(ix, jx, t)];
                  for (int u = 0; u <= iy + jy; ++u) {
                    double exy = ext * ey[e1d_s_idx(iy, jy, u)];
                    for (int v = 0; v <= izp + jz; ++v) {
                      double e3 = exy * ez[e1d_s_idx(izp, jz, v)];
                      v000 += e3 * r_tab[tuv_idx(t, u, v)];
                      v200 += e3 * r_tab[tuv_idx(t + 2, u, v)];
                      v110 += e3 * r_tab[tuv_idx(t + 1, u + 1, v)];
                      v020 += e3 * r_tab[tuv_idx(t, u + 2, v)];
                      v101 += e3 * r_tab[tuv_idx(t + 1, u, v + 1)];
                      v011 += e3 * r_tab[tuv_idx(t, u + 1, v + 1)];
                      v002 += e3 * r_tab[tuv_idx(t, u, v + 2)];
                    }
                  }
                }
                int hi = (fa >= fb) ? fa : fb;
                int lo = (fa >= fb) ? fb : fa;
                int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
                double r0_part = i2g * v000;
                double s_ax = sab * sc_ax;
                double s_off = sab * i2g2;
                atomicAdd(&cool_d[row0 + (size_t)kk], s_ax * (r0_part + i2g2 * v200));
                atomicAdd(&cool_d[row1 + (size_t)kk], s_off * v110);
                atomicAdd(&cool_d[row2 + (size_t)kk], s_ax * (r0_part + i2g2 * v020));
                atomicAdd(&cool_d[row3 + (size_t)kk], s_off * v101);
                atomicAdd(&cool_d[row4 + (size_t)kk], s_off * v011);
                atomicAdd(&cool_d[row5 + (size_t)kk], s_ax * (r0_part + i2g2 * v002));
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

ffi::Error Eval1e2c3cImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> rqm,
    ffi::Buffer<ffi::F64> iz,
    ffi::Buffer<ffi::F64> rmm,
    ffi::Buffer<ffi::F64> qmm,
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
    ffi::ResultBuffer<ffi::F64> enuc_out,
    ffi::ResultBuffer<ffi::F64> ens_out,
    ffi::ResultBuffer<ffi::F64> s_mat_out,
    ffi::ResultBuffer<ffi::F64> h_gas_out,
    ffi::ResultBuffer<ffi::F64> h_tot_out,
    ffi::ResultBuffer<ffi::F64> g_mat_out,
    ffi::ResultBuffer<ffi::F64> cool_d_out,
    int64_t m_funcs,
    int64_t mm,
    int64_t md,
    int64_t normalize,
    double rmax) {
  const int natom = (int)rqm.dimensions()[0];
  const int nsol = (int)qmm.dimensions()[0];
  const int n_pairs = (int)ao_at_a.dimensions()[0];
  const int k_aux = (int)aux_at_c.dimensions()[0];
  const int n_cd = (int)g2_at_a.dimensions()[0];

  cudaMemsetAsync(enuc_out->typed_data(), 0, sizeof(double), stream);
  cudaMemsetAsync(ens_out->typed_data(), 0, sizeof(double), stream);
  cudaMemsetAsync(s_mat_out->typed_data(), 0, (size_t)m_funcs * (size_t)m_funcs * sizeof(double), stream);
  cudaMemsetAsync(h_gas_out->typed_data(), 0, (size_t)mm * sizeof(double), stream);
  cudaMemsetAsync(h_tot_out->typed_data(), 0, (size_t)mm * sizeof(double), stream);
  cudaMemsetAsync(g_mat_out->typed_data(), 0, (size_t)md * (size_t)md * sizeof(double), stream);
  cudaMemsetAsync(cool_d_out->typed_data(), 0, (size_t)md * (size_t)mm * sizeof(double), stream);

  if (natom > 1) {
    int blk_n = ((natom * natom) + 127) / 128;
    if (blk_n > 64) blk_n = 64;
    k_enuc<<<blk_n, 128, 0, stream>>>(natom, rqm.typed_data(), iz.typed_data(), enuc_out->typed_data());
  }
  if (nsol > 0) {
    int blk_m = (nsol + 127) / 128;
    k_ens<<<blk_m, 128, 0, stream>>>(
        natom, nsol, rqm.typed_data(), iz.typed_data(),
        rmm.typed_data(), qmm.typed_data(), ens_out->typed_data());
  }

  if (n_cd > 0) {
    int blk_g = (n_cd + 127) / 128;
    k_aux_2c_g<<<blk_g, 128, 0, stream>>>(
        n_cd, (int)md, (int)normalize, rqm.typed_data(),
        g2_at_a.typed_data(), g2_at_b.typed_data(), g2_la.typed_data(), g2_lb.typed_data(),
        g2_fa0.typed_data(), g2_fb0.typed_data(), g2_same_sh.typed_data(),
        g2_al.typed_data(), g2_be.typed_data(), g2_pref.typed_data(),
        g_mat_out->typed_data());
    int blk_sg = ((int)(md * md) + 255) / 256;
    k_symmetrize_lower_to_full<<<blk_sg, 256, 0, stream>>>((int)md, g_mat_out->typed_data());
  }

  if (n_pairs > 0) {
    int blk_1e = (n_pairs + 127) / 128;
    k_ao_1e_st_vnuc<<<blk_1e, 128, 0, stream>>>(
        n_pairs, natom, (int)m_funcs, (int)normalize,
        rqm.typed_data(), iz.typed_data(),
        ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
        ao_fa0.typed_data(), ao_fb0.typed_data(), ao_same_sh.typed_data(),
        ao_al.typed_data(), ao_be.typed_data(), ao_cacb.typed_data(),
        s_mat_out->typed_data(), h_gas_out->typed_data(), h_tot_out->typed_data());
    int blk_ss = ((int)(m_funcs * m_funcs) + 255) / 256;
    k_symmetrize_lower_to_full<<<blk_ss, 256, 0, stream>>>((int)m_funcs, s_mat_out->typed_data());

    if (nsol > 0) {
      int n_mm_splits = (nsol + 127) / 128;
      if (n_mm_splits > 16) n_mm_splits = 16;
      if (n_mm_splits < 1) n_mm_splits = 1;
      dim3 grid_vmm(blk_1e, n_mm_splits);
      k_ao_vmm<<<grid_vmm, 128, 0, stream>>>(
          n_pairs, nsol, n_mm_splits, (int)m_funcs, (int)normalize,
          rqm.typed_data(), rmm.typed_data(), qmm.typed_data(),
          ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
          ao_fa0.typed_data(), ao_fb0.typed_data(), ao_same_sh.typed_data(),
          ao_al.typed_data(), ao_be.typed_data(), ao_cacb.typed_data(),
          h_tot_out->typed_data());
    }

    if (k_aux > 0) {
      int n_splits = (n_pairs < 16384 && k_aux >= 64) ? 8 : ((n_pairs < 16384 && k_aux >= 32) ? 4 : 1);
      dim3 grid_3c(blk_1e, n_splits);
      k_ao_3c_f64<<<grid_3c, 128, 0, stream>>>(
          n_pairs, n_splits, k_aux, (int)m_funcs, (int)mm, (int)normalize, rmax,
          rqm.typed_data(),
          ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
          ao_fa0.typed_data(), ao_fb0.typed_data(), ao_same_sh.typed_data(),
          ao_al.typed_data(), ao_be.typed_data(), ao_cacb.typed_data(),
          aux_at_c.typed_data(), aux_lc.typed_data(), aux_fc0.typed_data(),
          aux_gamma.typed_data(), aux_cc_over_g.typed_data(),
          cool_d_out->typed_data());
    }
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

// 5. Standalone Point-Charge Hermite Moments R_35 (N_p, 35) for ANY M & ANY N_mm!
// Directly replaces the Python chunk loop in `_sum_point_charges_hermite_batched`
// with a single-launch shared-memory-tiled register-only CUDA kernel.
__global__ void __launch_bounds__(128)
k_pc_moments_35(
    int n_pairs,
    int n_charges,
    int n_splits,
    const double* __restrict__ p_pos,    // (N_p, 3)
    const double* __restrict__ p_exp,    // (N_p,)
    const int32_t* __restrict__ l_ab_arr, // (N_p,)
    const double* __restrict__ rc,       // (N_c, 3)
    const double* __restrict__ charges,  // (N_c,)
    double* __restrict__ r_sum_35        // (N_p, 35)
) {
  __shared__ float s_mm_x[kMmTile];
  __shared__ float s_mm_y[kMmTile];
  __shared__ float s_mm_z[kMmTile];
  __shared__ float s_mm_q[kMmTile];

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
  if (active) {
    l_ab = l_ab_arr[idx];
    if (l_ab < 0) l_ab = 0;
    if (l_ab > 4) l_ab = 4;
    pxf = (float)p_pos[3 * idx + 0];
    pyf = (float)p_pos[3 * idx + 1];
    pzf = (float)p_pos[3 * idx + 2];
    pf = (float)p_exp[idx];
  }

  const int n_tuv = active ? tuv_offset(l_ab + 1) : 0;
  double r_vec[35];
  for (int m = 0; m < n_tuv; ++m) r_vec[m] = 0.0;

  for (int c0 = c_begin; c0 < c_end; c0 += kMmTile) {
    int tile_n = c_end - c0;
    if (tile_n > kMmTile) tile_n = kMmTile;
    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int c = c0 + t;
      s_mm_x[t] = (float)rc[3 * c + 0];
      s_mm_y[t] = (float)rc[3 * c + 1];
      s_mm_z[t] = (float)rc[3 * c + 2];
      s_mm_q[t] = (float)charges[c];
    }
    __syncthreads();

    if (active) {
      switch (l_ab) {
        case 0: accum_vmm_tile_t<0>(tile_n, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, r_vec); break;
        case 1: accum_vmm_tile_t<1>(tile_n, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, r_vec); break;
        case 2: accum_vmm_tile_t<2>(tile_n, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, r_vec); break;
        case 3: accum_vmm_tile_t<3>(tile_n, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, r_vec); break;
        default: accum_vmm_tile_t<4>(tile_n, pf, pxf, pyf, pzf, s_mm_x, s_mm_y, s_mm_z, s_mm_q, r_vec); break;
      }
    }
    __syncthreads();
  }

  if (!active) return;
  double* dst = r_sum_35 + (size_t)idx * 35;
  if (n_splits == 1) {
    for (int m = 0; m < n_tuv; ++m) dst[m] = r_vec[m];
  } else {
    for (int m = 0; m < n_tuv; ++m) {
      if (r_vec[m] != 0.0) atomicAdd(&dst[m], r_vec[m]);
    }
  }
}

ffi::Error EvalPcMomentsImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> p_pos,
    ffi::Buffer<ffi::F64> p_exp,
    ffi::Buffer<ffi::S32> l_ab,
    ffi::Buffer<ffi::F64> rc,
    ffi::Buffer<ffi::F64> charges,
    ffi::ResultBuffer<ffi::F64> r_sum_35) {
  const int n_pairs = (int)p_exp.dimensions()[0];
  const int n_charges = (int)charges.dimensions()[0];
  cudaMemsetAsync(r_sum_35->typed_data(), 0, (size_t)n_pairs * 35 * sizeof(double), stream);

  if (n_pairs > 0 && n_charges > 0) {
    int blk_p = (n_pairs + 127) / 128;
    int n_splits = (n_charges + 255) / 256;
    if (n_splits > 32) n_splits = 32;
    if (n_splits < 1) n_splits = 1;
    // If many pairs already saturate SMs, cap splits to minimize atomicAdd overhead
    if (blk_p >= 256 && n_splits > 8) n_splits = 8;
    if (blk_p >= 1024 && n_splits > 4) n_splits = 4;
    dim3 grid(blk_p, n_splits);
    k_pc_moments_35<<<grid, 128, 0, stream>>>(
        n_pairs, n_charges, n_splits,
        p_pos.typed_data(), p_exp.typed_data(), l_ab.typed_data(),
        rc.typed_data(), charges.typed_data(),
        r_sum_35->typed_data());
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

// ---------------------------------------------------------------------------
// 6. Native CUDA Direct-3c RI-J Contraction Kernels (FP32 / FP64 Templated)
//    - LioDirect3cRcF64:   rc[k] = sum_{pair} (ab|k) * p_packed[ab]
//    - LioDirect3cFockF64: j_packed[ab] = sum_k (ab|k) * af[k]
// ---------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ T rsqrt_t(T x) {
  if constexpr (sizeof(T) == 8) {
    return rsqrt(x);
  } else {
    return rsqrtf(x);
  }
}

template <typename T>
__device__ __forceinline__ T fma_t(T a, T b, T c) {
  if constexpr (sizeof(T) == 8) {
    return fma(a, b, c);
  } else {
    return fmaf(a, b, c);
  }
}

template <typename T, int L_MAX>
__device__ __forceinline__ void hermite_r_3d_dispatch(
    T p, T rx, T ry, T rz, T scale, T* __restrict__ r_out) {
  if constexpr (sizeof(T) == 8) {
    hermite_r_3d_f64_t<L_MAX>(p, rx, ry, rz, scale, r_out);
  } else {
    hermite_r_3d_f32_t<L_MAX>(p, rx, ry, rz, scale, r_out);
  }
}

template <typename T, int L_AB>
__device__ __forceinline__ void accum_direct_rc_tile_t(
    int tile_n,
    int start_off,
    T pt, T pxt, T pyt, T pzt,
    T sc_ax,
    const T* __restrict__ w_t,
    const T* __restrict__ s_rcx,
    const T* __restrict__ s_rcy,
    const T* __restrict__ s_rcz,
    const T* __restrict__ s_gam,
    const T* __restrict__ s_ccg,
    const int32_t* __restrict__ s_lc,
    T (*s_acc)[6]) {
  constexpr int N_TUV = tuv_offset(L_AB + 1);
  for (int step = 0; step < tile_n; ++step) {
    int tk = start_off + step;
    if (tk >= tile_n) tk -= tile_n;
    const int lc = s_lc[tk];
    const T gam = s_gam[tk];
    const T p_plus_g = pt + gam;
    const T eta = (pt * gam) / p_plus_g;
    const T scale = s_ccg[tk] * rsqrt_t(p_plus_g);
    const T rx = pxt - s_rcx[tk];
    const T ry = pyt - s_rcy[tk];
    const T rz = pzt - s_rcz[tk];

    if (lc == 0) {
      T r_tab[N_TUV];
      hermite_r_3d_dispatch<T, L_AB>(eta, rx, ry, rz, scale, r_tab);
      T v0 = (T)0;
      #pragma unroll
      for (int m = 0; m < N_TUV; ++m) v0 = fma_t(w_t[m], r_tab[m], v0);
      atomicAdd(&s_acc[tk][0], v0);
    } else if (lc == 1) {
      T r_tab[tuv_offset(L_AB + 2)];
      hermite_r_3d_dispatch<T, L_AB + 1>(eta, rx, ry, rz, scale, r_tab);
      const T neg_i2g = ((T)-0.5) / gam;
      T vx = (T)0, vy = (T)0, vz = (T)0;
      int m_i = 0;
      #pragma unroll
      for (int tot = 0; tot <= L_AB; ++tot) {
        #pragma unroll
        for (int t = 0; t <= tot; ++t) {
          #pragma unroll
          for (int u = 0; u <= tot - t; ++u) {
            const int v = tot - t - u;
            const T wm = w_t[m_i++];
            vx = fma_t(wm, r_tab[tuv_idx(t + 1, u, v)], vx);
            vy = fma_t(wm, r_tab[tuv_idx(t, u + 1, v)], vy);
            vz = fma_t(wm, r_tab[tuv_idx(t, u, v + 1)], vz);
          }
        }
      }
      atomicAdd(&s_acc[tk][0], neg_i2g * vx);
      atomicAdd(&s_acc[tk][1], neg_i2g * vy);
      atomicAdd(&s_acc[tk][2], neg_i2g * vz);
    } else {
      T r_tab[tuv_offset(L_AB + 3)];
      hermite_r_3d_dispatch<T, L_AB + 2>(eta, rx, ry, rz, scale, r_tab);
      const T i2g = ((T)0.5) / gam;
      const T i2g2 = i2g * i2g;
      T v000 = (T)0, v200 = (T)0, v110 = (T)0, v020 = (T)0;
      T v101 = (T)0, v011 = (T)0, v002 = (T)0;
      int m_i = 0;
      #pragma unroll
      for (int tot = 0; tot <= L_AB; ++tot) {
        #pragma unroll
        for (int t = 0; t <= tot; ++t) {
          #pragma unroll
          for (int u = 0; u <= tot - t; ++u) {
            const int v = tot - t - u;
            const T wm = w_t[m_i++];
            v000 = fma_t(wm, r_tab[tuv_idx(t, u, v)], v000);
            v200 = fma_t(wm, r_tab[tuv_idx(t + 2, u, v)], v200);
            v110 = fma_t(wm, r_tab[tuv_idx(t + 1, u + 1, v)], v110);
            v020 = fma_t(wm, r_tab[tuv_idx(t, u + 2, v)], v020);
            v101 = fma_t(wm, r_tab[tuv_idx(t + 1, u, v + 1)], v101);
            v011 = fma_t(wm, r_tab[tuv_idx(t, u + 1, v + 1)], v011);
            v002 = fma_t(wm, r_tab[tuv_idx(t, u, v + 2)], v002);
          }
        }
      }
      const T r0 = i2g * v000;
      atomicAdd(&s_acc[tk][0], sc_ax * (r0 + i2g2 * v200));
      atomicAdd(&s_acc[tk][1], i2g2 * v110);
      atomicAdd(&s_acc[tk][2], sc_ax * (r0 + i2g2 * v020));
      atomicAdd(&s_acc[tk][3], i2g2 * v101);
      atomicAdd(&s_acc[tk][4], i2g2 * v011);
      atomicAdd(&s_acc[tk][5], sc_ax * (r0 + i2g2 * v002));
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(128)
k_direct_3c_rc_t(
    int n_pairs,
    int n_splits,
    int k_aux,
    int m_funcs,
    int normalize,
    const double* __restrict__ rqm,
    const double* __restrict__ p_packed,
    const int32_t* __restrict__ ao_at_a,
    const int32_t* __restrict__ ao_at_b,
    const int32_t* __restrict__ ao_la,
    const int32_t* __restrict__ ao_lb,
    const int32_t* __restrict__ ao_fa0,
    const int32_t* __restrict__ ao_fb0,
    const int32_t* __restrict__ ao_same_sh,
    const double* __restrict__ ao_al,
    const double* __restrict__ ao_be,
    const double* __restrict__ ao_cacb,
    const int32_t* __restrict__ aux_at_c,
    const int32_t* __restrict__ aux_lc,
    const int32_t* __restrict__ aux_fc0,
    const double* __restrict__ aux_gamma,
    const double* __restrict__ aux_cc_over_g,
    double* __restrict__ rc_out) {
  __shared__ T s_rcx[kAux3cTile];
  __shared__ T s_rcy[kAux3cTile];
  __shared__ T s_rcz[kAux3cTile];
  __shared__ T s_gam[kAux3cTile];
  __shared__ T s_ccg[kAux3cTile];
  __shared__ int32_t s_lc[kAux3cTile];
  __shared__ int32_t s_fc0[kAux3cTile];
  __shared__ T s_acc[kAux3cTile][6];

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int split = blockIdx.y;
  const int k_chunk = (k_aux + n_splits - 1) / n_splits;
  const int k_begin = split * k_chunk;
  int k_end = k_begin + k_chunk;
  if (k_end > k_aux) k_end = k_aux;
  if (k_begin >= k_end) return;

  bool active = false;
  int l_ab = 0;
  T pt = (T)1, pxt = (T)0, pyt = (T)0, pzt = (T)0;
  T w_t[35];

  if (idx < n_pairs) {
    const double cacb = ao_cacb[idx];
    if (cacb != 0.0) {
      const int aa = ao_at_a[idx];
      const int ab = ao_at_b[idx];
      const double al = ao_al[idx];
      const double be = ao_be[idx];
      const double p = al + be;
      const double inv_p = 1.0 / p;
      const double rax = rqm[3 * aa + 0], ray = rqm[3 * aa + 1], raz = rqm[3 * aa + 2];
      const double rbx = rqm[3 * ab + 0], rby = rqm[3 * ab + 1], rbz = rqm[3 * ab + 2];
      const double dx = rax - rbx, dy = ray - rby, dz = raz - rbz;
      const double mu_d2 = (al * be * inv_p) * (dx * dx + dy * dy + dz * dz);
      const double px = (al * rax + be * rbx) * inv_p;
      const double py = (al * ray + be * rby) * inv_p;
      const double pz = (al * raz + be * rbz) * inv_p;
      const double pref_b = cacb * exp(-mu_d2) * (kPi5 * inv_p);

      const int la = ao_la[idx];
      const int lb = ao_lb[idx];
      l_ab = la + lb;
      const int fa0 = ao_fa0[idx];
      const int fb0 = ao_fb0[idx];
      const int same_sh = ao_same_sh[idx];

      double w_d[35];
      const int n_tuv = tuv_offset(l_ab + 1);
      for (int m = 0; m < n_tuv; ++m) w_d[m] = 0.0;

      if (l_ab == 0) {
        const int hi = (fa0 >= fb0) ? fa0 : fb0;
        const int lo = (fa0 >= fb0) ? fb0 : fa0;
        const int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
        w_d[0] = p_packed[kk] * pref_b;
      } else {
        double ex[45], ey[45], ez[45];
        const double inv_2p = 0.5 * inv_p;
        hermite_e_1d_small_f64(la, lb, px - rax, px - rbx, inv_2p, ex);
        hermite_e_1d_small_f64(la, lb, py - ray, py - rby, inv_2p, ey);
        hermite_e_1d_small_f64(la, lb, pz - raz, pz - rbz, inv_2p, ez);

        const int deg_a = kAngDeg[la];
        const int deg_b = kAngDeg[lb];
        for (int ia = 0; ia < deg_a; ++ia) {
          const int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
          const double sa = comp_axial_scale(la, ia, normalize);
          const int fa = fa0 + ia;
          for (int ib = 0; ib < deg_b; ++ib) {
            if (same_sh && ia < ib) continue;
            const int fb = fb0 + ib;
            const int hi = (fa >= fb) ? fa : fb;
            const int lo = (fa >= fb) ? fb : fa;
            const int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
            const double wp = p_packed[kk] * pref_b * (sa * comp_axial_scale(lb, ib, normalize));
            if (wp == 0.0) continue;
            const int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
            for (int t = 0; t <= ix + jx; ++t) {
              const double ext = wp * ex[e1d_s_idx(ix, jx, t)];
              for (int u = 0; u <= iy + jy; ++u) {
                const double exy = ext * ey[e1d_s_idx(iy, jy, u)];
                for (int v = 0; v <= izp + jz; ++v) {
                  w_d[tuv_idx(t, u, v)] += exy * ez[e1d_s_idx(izp, jz, v)];
                }
              }
            }
          }
        }
      }

      double w_max = 0.0;
      for (int m = 0; m < n_tuv; ++m) w_max = fmax(w_max, fabs(w_d[m]));
      if (w_max >= 1.0e-14) {
        active = true;
        pt = (T)p;
        pxt = (T)px;
        pyt = (T)py;
        pzt = (T)pz;
        for (int m = 0; m < n_tuv; ++m) w_t[m] = (T)w_d[m];
      }
    }
  }

  const T sc_ax = normalize ? (T)kInvSqrt3 : (T)1.0;

  for (int k0 = k_begin; k0 < k_end; k0 += kAux3cTile) {
    int tile_n = k_end - k0;
    if (tile_n > kAux3cTile) tile_n = kAux3cTile;
    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int k = k0 + t;
      int ac = aux_at_c[k];
      s_lc[t] = aux_lc[k];
      s_fc0[t] = aux_fc0[k];
      s_gam[t] = (T)aux_gamma[k];
      s_ccg[t] = (T)aux_cc_over_g[k];
      s_rcx[t] = (T)rqm[3 * ac + 0];
      s_rcy[t] = (T)rqm[3 * ac + 1];
      s_rcz[t] = (T)rqm[3 * ac + 2];
      #pragma unroll
      for (int q = 0; q < 6; ++q) s_acc[t][q] = (T)0;
    }
    __syncthreads();

    if (active) {
      const int start_off = threadIdx.x % tile_n;
      switch (l_ab) {
        case 0: accum_direct_rc_tile_t<T, 0>(tile_n, start_off, pt, pxt, pyt, pzt, sc_ax, w_t, s_rcx, s_rcy, s_rcz, s_gam, s_ccg, s_lc, s_acc); break;
        case 1: accum_direct_rc_tile_t<T, 1>(tile_n, start_off, pt, pxt, pyt, pzt, sc_ax, w_t, s_rcx, s_rcy, s_rcz, s_gam, s_ccg, s_lc, s_acc); break;
        case 2: accum_direct_rc_tile_t<T, 2>(tile_n, start_off, pt, pxt, pyt, pzt, sc_ax, w_t, s_rcx, s_rcy, s_rcz, s_gam, s_ccg, s_lc, s_acc); break;
        case 3: accum_direct_rc_tile_t<T, 3>(tile_n, start_off, pt, pxt, pyt, pzt, sc_ax, w_t, s_rcx, s_rcy, s_rcz, s_gam, s_ccg, s_lc, s_acc); break;
        default: accum_direct_rc_tile_t<T, 4>(tile_n, start_off, pt, pxt, pyt, pzt, sc_ax, w_t, s_rcx, s_rcy, s_rcz, s_gam, s_ccg, s_lc, s_acc); break;
      }
    }
    __syncthreads();

    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int deg_c = kAngDeg[s_lc[t]];
      int fc0 = s_fc0[t];
      for (int q = 0; q < deg_c; ++q) {
        double v = (double)s_acc[t][q];
        if (v != 0.0) atomicAdd(&rc_out[fc0 + q], v);
      }
    }
    __syncthreads();
  }
}

template <typename T, int L_AB>
__device__ __forceinline__ void accum_direct_fock_tile_t(
    int tile_n,
    T pt, T pxt, T pyt, T pzt,
    const T* __restrict__ s_rcx,
    const T* __restrict__ s_rcy,
    const T* __restrict__ s_rcz,
    const T* __restrict__ s_gam,
    const int32_t* __restrict__ s_lc,
    const T (*s_qec)[10],
    double* __restrict__ v_acc) {
  constexpr int N_TUV = tuv_offset(L_AB + 1);
  T v_tile[N_TUV];
  #pragma unroll
  for (int m = 0; m < N_TUV; ++m) v_tile[m] = (T)0;

  for (int tk = 0; tk < tile_n; ++tk) {
    const int lc = s_lc[tk];
    if (lc == 0 && s_qec[tk][0] == (T)0) continue;
    const T gam = s_gam[tk];
    const T p_plus_g = pt + gam;
    const T eta = (pt * gam) / p_plus_g;
    const T inv_sq = rsqrt_t(p_plus_g);
    const T rx = pxt - s_rcx[tk];
    const T ry = pyt - s_rcy[tk];
    const T rz = pzt - s_rcz[tk];

    if (lc == 0) {
      T r_tab[N_TUV];
      hermite_r_3d_dispatch<T, L_AB>(eta, rx, ry, rz, inv_sq * s_qec[tk][0], r_tab);
      #pragma unroll
      for (int m = 0; m < N_TUV; ++m) v_tile[m] += r_tab[m];
    } else if (lc == 1) {
      T r_tab[tuv_offset(L_AB + 2)];
      hermite_r_3d_dispatch<T, L_AB + 1>(eta, rx, ry, rz, inv_sq, r_tab);
      const T w1 = s_qec[tk][1], w2 = s_qec[tk][2], w3 = s_qec[tk][3];
      int m_i = 0;
      #pragma unroll
      for (int tot = 0; tot <= L_AB; ++tot) {
        #pragma unroll
        for (int t = 0; t <= tot; ++t) {
          #pragma unroll
          for (int u = 0; u <= tot - t; ++u) {
            const int v = tot - t - u;
            T val = w1 * r_tab[tuv_idx(t, u, v + 1)];
            val = fma_t(w2, r_tab[tuv_idx(t, u + 1, v)], val);
            val = fma_t(w3, r_tab[tuv_idx(t + 1, u, v)], val);
            v_tile[m_i++] += val;
          }
        }
      }
    } else {
      T r_tab[tuv_offset(L_AB + 3)];
      hermite_r_3d_dispatch<T, L_AB + 2>(eta, rx, ry, rz, inv_sq, r_tab);
      const T w0 = s_qec[tk][0], w4 = s_qec[tk][4], w5 = s_qec[tk][5], w6 = s_qec[tk][6];
      const T w7 = s_qec[tk][7], w8 = s_qec[tk][8], w9 = s_qec[tk][9];
      int m_i = 0;
      #pragma unroll
      for (int tot = 0; tot <= L_AB; ++tot) {
        #pragma unroll
        for (int t = 0; t <= tot; ++t) {
          #pragma unroll
          for (int u = 0; u <= tot - t; ++u) {
            const int v = tot - t - u;
            T val = w0 * r_tab[tuv_idx(t, u, v)];
            val = fma_t(w4, r_tab[tuv_idx(t, u, v + 2)], val);
            val = fma_t(w5, r_tab[tuv_idx(t, u + 1, v + 1)], val);
            val = fma_t(w6, r_tab[tuv_idx(t, u + 2, v)], val);
            val = fma_t(w7, r_tab[tuv_idx(t + 1, u, v + 1)], val);
            val = fma_t(w8, r_tab[tuv_idx(t + 1, u + 1, v)], val);
            val = fma_t(w9, r_tab[tuv_idx(t + 2, u, v)], val);
            v_tile[m_i++] += val;
          }
        }
      }
    }
  }
  #pragma unroll
  for (int m = 0; m < N_TUV; ++m) v_acc[m] += (double)v_tile[m];
}

template <typename T>
__global__ void __launch_bounds__(128)
k_direct_3c_fock_t(
    int n_pairs,
    int n_splits,
    int k_aux,
    int m_funcs,
    int normalize,
    const double* __restrict__ rqm,
    const double* __restrict__ af,
    const int32_t* __restrict__ ao_at_a,
    const int32_t* __restrict__ ao_at_b,
    const int32_t* __restrict__ ao_la,
    const int32_t* __restrict__ ao_lb,
    const int32_t* __restrict__ ao_fa0,
    const int32_t* __restrict__ ao_fb0,
    const int32_t* __restrict__ ao_same_sh,
    const double* __restrict__ ao_al,
    const double* __restrict__ ao_be,
    const double* __restrict__ ao_cacb,
    const int32_t* __restrict__ aux_at_c,
    const int32_t* __restrict__ aux_lc,
    const int32_t* __restrict__ aux_fc0,
    const double* __restrict__ aux_gamma,
    const double* __restrict__ aux_cc_over_g,
    double* __restrict__ j_packed_out) {
  __shared__ T s_rcx[kAux3cTile];
  __shared__ T s_rcy[kAux3cTile];
  __shared__ T s_rcz[kAux3cTile];
  __shared__ T s_gam[kAux3cTile];
  __shared__ int32_t s_lc[kAux3cTile];
  __shared__ T s_qec[kAux3cTile][10];

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int split = blockIdx.y;
  const int k_chunk = (k_aux + n_splits - 1) / n_splits;
  const int k_begin = split * k_chunk;
  int k_end = k_begin + k_chunk;
  if (k_end > k_aux) k_end = k_aux;
  if (k_begin >= k_end) return;

  bool active = false;
  int l_ab = 0;
  T pt = (T)1, pxt = (T)0, pyt = (T)0, pzt = (T)0;
  double v_acc[35];

  if (idx < n_pairs && ao_cacb[idx] != 0.0) {
    active = true;
    const int aa = ao_at_a[idx];
    const int ab = ao_at_b[idx];
    const double al = ao_al[idx];
    const double be = ao_be[idx];
    const double p = al + be;
    const double inv_p = 1.0 / p;
    l_ab = ao_la[idx] + ao_lb[idx];
    pt = (T)p;
    pxt = (T)((al * rqm[3 * aa + 0] + be * rqm[3 * ab + 0]) * inv_p);
    pyt = (T)((al * rqm[3 * aa + 1] + be * rqm[3 * ab + 1]) * inv_p);
    pzt = (T)((al * rqm[3 * aa + 2] + be * rqm[3 * ab + 2]) * inv_p);
    const int n_tuv = tuv_offset(l_ab + 1);
    for (int m = 0; m < n_tuv; ++m) v_acc[m] = 0.0;
  }

  for (int k0 = k_begin; k0 < k_end; k0 += kAux3cTile) {
    int tile_n = k_end - k0;
    if (tile_n > kAux3cTile) tile_n = kAux3cTile;
    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int k = k0 + t;
      int ac = aux_at_c[k];
      int lc = aux_lc[k];
      int fc0 = aux_fc0[k];
      double gam = aux_gamma[k];
      double cc_g = aux_cc_over_g[k];
      s_lc[t] = lc;
      s_gam[t] = (T)gam;
      s_rcx[t] = (T)rqm[3 * ac + 0];
      s_rcy[t] = (T)rqm[3 * ac + 1];
      s_rcz[t] = (T)rqm[3 * ac + 2];

      double qec[10];
      #pragma unroll
      for (int q = 0; q < 10; ++q) qec[q] = 0.0;
      const double inv_2g = 0.5 / gam;
      if (lc == 0) {
        qec[0] = af[fc0] * cc_g;
      } else if (lc == 1) {
        const double f = -inv_2g * cc_g;
        qec[3] = af[fc0 + 0] * f;
        qec[2] = af[fc0 + 1] * f;
        qec[1] = af[fc0 + 2] * f;
      } else {
        const double i2g2 = inv_2g * inv_2g;
        const double sc_ax = normalize ? kInvSqrt3 : 1.0;
        const double w0 = af[fc0 + 0] * sc_ax * cc_g;
        const double w1 = af[fc0 + 1] * cc_g;
        const double w2 = af[fc0 + 2] * sc_ax * cc_g;
        const double w3 = af[fc0 + 3] * cc_g;
        const double w4 = af[fc0 + 4] * cc_g;
        const double w5 = af[fc0 + 5] * sc_ax * cc_g;
        qec[0] = (w0 + w2 + w5) * inv_2g;
        qec[9] = w0 * i2g2;
        qec[8] = w1 * i2g2;
        qec[6] = w2 * i2g2;
        qec[7] = w3 * i2g2;
        qec[5] = w4 * i2g2;
        qec[4] = w5 * i2g2;
      }
      #pragma unroll
      for (int q = 0; q < 10; ++q) s_qec[t][q] = (T)qec[q];
    }
    __syncthreads();

    if (active) {
      switch (l_ab) {
        case 0: accum_direct_fock_tile_t<T, 0>(tile_n, pt, pxt, pyt, pzt, s_rcx, s_rcy, s_rcz, s_gam, s_lc, s_qec, v_acc); break;
        case 1: accum_direct_fock_tile_t<T, 1>(tile_n, pt, pxt, pyt, pzt, s_rcx, s_rcy, s_rcz, s_gam, s_lc, s_qec, v_acc); break;
        case 2: accum_direct_fock_tile_t<T, 2>(tile_n, pt, pxt, pyt, pzt, s_rcx, s_rcy, s_rcz, s_gam, s_lc, s_qec, v_acc); break;
        case 3: accum_direct_fock_tile_t<T, 3>(tile_n, pt, pxt, pyt, pzt, s_rcx, s_rcy, s_rcz, s_gam, s_lc, s_qec, v_acc); break;
        default: accum_direct_fock_tile_t<T, 4>(tile_n, pt, pxt, pyt, pzt, s_rcx, s_rcy, s_rcz, s_gam, s_lc, s_qec, v_acc); break;
      }
    }
    __syncthreads();
  }

  if (!active) return;

  // Contract accumulated v_acc[0..n_tuv-1] with exact FP64 E^{ij}_t ONCE per pair!
  const int aa = ao_at_a[idx];
  const int ab = ao_at_b[idx];
  const double al = ao_al[idx];
  const double be = ao_be[idx];
  const double p = al + be;
  const double inv_p = 1.0 / p;
  const double rax = rqm[3 * aa + 0], ray = rqm[3 * aa + 1], raz = rqm[3 * aa + 2];
  const double rbx = rqm[3 * ab + 0], rby = rqm[3 * ab + 1], rbz = rqm[3 * ab + 2];
  const double dx = rax - rbx, dy = ray - rby, dz = raz - rbz;
  const double mu_d2 = (al * be * inv_p) * (dx * dx + dy * dy + dz * dz);
  const double pref_b = ao_cacb[idx] * exp(-mu_d2) * (kPi5 * inv_p);

  const int la = ao_la[idx];
  const int lb = ao_lb[idx];
  const int fa0 = ao_fa0[idx];
  const int fb0 = ao_fb0[idx];
  const int same_sh = ao_same_sh[idx];

  if (l_ab == 0) {
    const int hi = (fa0 >= fb0) ? fa0 : fb0;
    const int lo = (fa0 >= fb0) ? fb0 : fa0;
    const int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
    atomicAdd(&j_packed_out[kk], pref_b * v_acc[0]);
    return;
  }

  const int n_tuv = tuv_offset(l_ab + 1);
  for (int m = 0; m < n_tuv; ++m) v_acc[m] *= pref_b;

  const double px = (al * rax + be * rbx) * inv_p;
  const double py = (al * ray + be * rby) * inv_p;
  const double pz = (al * raz + be * rbz) * inv_p;
  const double inv_2p = 0.5 * inv_p;
  double ex[45], ey[45], ez[45];
  hermite_e_1d_small_f64(la, lb, px - rax, px - rbx, inv_2p, ex);
  hermite_e_1d_small_f64(la, lb, py - ray, py - rby, inv_2p, ey);
  hermite_e_1d_small_f64(la, lb, pz - raz, pz - rbz, inv_2p, ez);

  const int deg_a = kAngDeg[la];
  const int deg_b = kAngDeg[lb];
  for (int ia = 0; ia < deg_a; ++ia) {
    const int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
    const double sa = comp_axial_scale(la, ia, normalize);
    const int fa = fa0 + ia;
    for (int ib = 0; ib < deg_b; ++ib) {
      if (same_sh && ia < ib) continue;
      const int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
      const double sab = sa * comp_axial_scale(lb, ib, normalize);
      const int fb = fb0 + ib;
      double val = 0.0;
      for (int t = 0; t <= ix + jx; ++t) {
        const double ext = ex[e1d_s_idx(ix, jx, t)];
        for (int u = 0; u <= iy + jy; ++u) {
          const double exy = ext * ey[e1d_s_idx(iy, jy, u)];
          for (int v = 0; v <= izp + jz; ++v) {
            val += (exy * ez[e1d_s_idx(izp, jz, v)]) * v_acc[tuv_idx(t, u, v)];
          }
        }
      }
      const int hi = (fa >= fb) ? fa : fb;
      const int lo = (fa >= fb) ? fb : fa;
      const int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
      atomicAdd(&j_packed_out[kk], sab * val);
    }
  }
}

ffi::Error Direct3cRcImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> rqm,
    ffi::Buffer<ffi::F64> p_packed,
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
    ffi::ResultBuffer<ffi::F64> rc_out,
    int64_t m_funcs,
    int64_t md,
    int64_t normalize,
    int64_t use_f64) {
  const int n_pairs = (int)ao_at_a.dimensions()[0];
  const int k_aux = (int)aux_at_c.dimensions()[0];
  cudaMemsetAsync(rc_out->typed_data(), 0, (size_t)md * sizeof(double), stream);

  if (n_pairs > 0 && k_aux > 0) {
    int blk_p = (n_pairs + 127) / 128;
    int n_splits = (n_pairs < 16384 && k_aux >= 64) ? 8 : ((n_pairs < 16384 && k_aux >= 32) ? 4 : 1);
    dim3 grid(blk_p, n_splits);
    if (use_f64) {
      k_direct_3c_rc_t<double><<<grid, 128, 0, stream>>>(
          n_pairs, n_splits, k_aux, (int)m_funcs, (int)normalize,
          rqm.typed_data(), p_packed.typed_data(),
          ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
          ao_fa0.typed_data(), ao_fb0.typed_data(), ao_same_sh.typed_data(),
          ao_al.typed_data(), ao_be.typed_data(), ao_cacb.typed_data(),
          aux_at_c.typed_data(), aux_lc.typed_data(), aux_fc0.typed_data(),
          aux_gamma.typed_data(), aux_cc_over_g.typed_data(),
          rc_out->typed_data());
    } else {
      k_direct_3c_rc_t<float><<<grid, 128, 0, stream>>>(
          n_pairs, n_splits, k_aux, (int)m_funcs, (int)normalize,
          rqm.typed_data(), p_packed.typed_data(),
          ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
          ao_fa0.typed_data(), ao_fb0.typed_data(), ao_same_sh.typed_data(),
          ao_al.typed_data(), ao_be.typed_data(), ao_cacb.typed_data(),
          aux_at_c.typed_data(), aux_lc.typed_data(), aux_fc0.typed_data(),
          aux_gamma.typed_data(), aux_cc_over_g.typed_data(),
          rc_out->typed_data());
    }
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

ffi::Error Direct3cFockImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> rqm,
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
    ffi::ResultBuffer<ffi::F64> j_packed_out,
    int64_t m_funcs,
    int64_t mm,
    int64_t normalize,
    int64_t use_f64) {
  const int n_pairs = (int)ao_at_a.dimensions()[0];
  const int k_aux = (int)aux_at_c.dimensions()[0];
  cudaMemsetAsync(j_packed_out->typed_data(), 0, (size_t)mm * sizeof(double), stream);

  if (n_pairs > 0 && k_aux > 0) {
    int blk_p = (n_pairs + 127) / 128;
    int n_splits = (n_pairs < 16384 && k_aux >= 64) ? 8 : ((n_pairs < 16384 && k_aux >= 32) ? 4 : 1);
    dim3 grid(blk_p, n_splits);
    if (use_f64) {
      k_direct_3c_fock_t<double><<<grid, 128, 0, stream>>>(
          n_pairs, n_splits, k_aux, (int)m_funcs, (int)normalize,
          rqm.typed_data(), af.typed_data(),
          ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
          ao_fa0.typed_data(), ao_fb0.typed_data(), ao_same_sh.typed_data(),
          ao_al.typed_data(), ao_be.typed_data(), ao_cacb.typed_data(),
          aux_at_c.typed_data(), aux_lc.typed_data(), aux_fc0.typed_data(),
          aux_gamma.typed_data(), aux_cc_over_g.typed_data(),
          j_packed_out->typed_data());
    } else {
      k_direct_3c_fock_t<float><<<grid, 128, 0, stream>>>(
          n_pairs, n_splits, k_aux, (int)m_funcs, (int)normalize,
          rqm.typed_data(), af.typed_data(),
          ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
          ao_fa0.typed_data(), ao_fb0.typed_data(), ao_same_sh.typed_data(),
          ao_al.typed_data(), ao_be.typed_data(), ao_cacb.typed_data(),
          aux_at_c.typed_data(), aux_lc.typed_data(), aux_fc0.typed_data(),
          aux_gamma.typed_data(), aux_cc_over_g.typed_data(),
          j_packed_out->typed_data());
    }
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

// ---------------------------------------------------------------------------
// 7. Aux-Blocked FP32 3-Center Integral Evaluator (Direct MO-Projected RI-K)
//    Evaluates J_3c_blk (p_blk, MM) in FP32 for ONE whole-shell aux block!
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128)
k_ao_3c_aux_blk_f32(
    int n_pairs,
    int n_splits,
    int k_aux_blk,
    int m_funcs,
    int mm,
    int normalize,
    const double* __restrict__ rqm,
    const int32_t* __restrict__ ao_at_a,
    const int32_t* __restrict__ ao_at_b,
    const int32_t* __restrict__ ao_la,
    const int32_t* __restrict__ ao_lb,
    const int32_t* __restrict__ ao_fa0,
    const int32_t* __restrict__ ao_fb0,
    const int32_t* __restrict__ ao_same_sh,
    const double* __restrict__ ao_al,
    const double* __restrict__ ao_be,
    const double* __restrict__ ao_cacb,
    const int32_t* __restrict__ aux_at_c,
    const int32_t* __restrict__ aux_lc,
    const int32_t* __restrict__ aux_fc_loc,
    const double* __restrict__ aux_gamma,
    const double* __restrict__ aux_cc_over_g,
    float* __restrict__ j3c_blk) {
  __shared__ float s_rcx[kAux3cTile];
  __shared__ float s_rcy[kAux3cTile];
  __shared__ float s_rcz[kAux3cTile];
  __shared__ float s_gam[kAux3cTile];
  __shared__ float s_ccg[kAux3cTile];
  __shared__ int32_t s_lc[kAux3cTile];
  __shared__ int32_t s_fcl[kAux3cTile];

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int split = blockIdx.y;
  const int k_chunk = (k_aux_blk + n_splits - 1) / n_splits;
  const int k_begin = split * k_chunk;
  int k_end = k_begin + k_chunk;
  if (k_end > k_aux_blk) k_end = k_aux_blk;
  if (k_begin >= k_end) return;

  bool active = false;
  int la = 0, lb = 0, l_ab = 0, fa0 = 0, fb0 = 0, same_sh = 0, deg_a = 1, deg_b = 1, ss_kk = 0;
  float pf = 1.0f, pxf = 0.0f, pyf = 0.0f, pzf = 0.0f, pref_bf = 0.0f;
  float exf[45], eyf[45], ezf[45];

  if (idx < n_pairs && ao_cacb[idx] != 0.0) {
    const int aa = ao_at_a[idx];
    const int ab = ao_at_b[idx];
    const double al = ao_al[idx];
    const double be = ao_be[idx];
    const double p = al + be;
    const double inv_p = 1.0 / p;
    const double rax = rqm[3 * aa + 0], ray = rqm[3 * aa + 1], raz = rqm[3 * aa + 2];
    const double rbx = rqm[3 * ab + 0], rby = rqm[3 * ab + 1], rbz = rqm[3 * ab + 2];
    const double dx = rax - rbx, dy = ray - rby, dz = raz - rbz;
    const double mu_d2 = (al * be * inv_p) * (dx * dx + dy * dy + dz * dz);
    const double px = (al * rax + be * rbx) * inv_p;
    const double py = (al * ray + be * rby) * inv_p;
    const double pz = (al * raz + be * rbz) * inv_p;
    const double pref_b = ao_cacb[idx] * exp(-mu_d2) * (kPi5 * inv_p);

    active = true;
    la = ao_la[idx];
    lb = ao_lb[idx];
    l_ab = la + lb;
    fa0 = ao_fa0[idx];
    fb0 = ao_fb0[idx];
    same_sh = ao_same_sh[idx];
    deg_a = kAngDeg[la];
    deg_b = kAngDeg[lb];
    pf = (float)p;
    pxf = (float)px;
    pyf = (float)py;
    pzf = (float)pz;
    pref_bf = (float)pref_b;

    if (l_ab == 0) {
      const int hi = (fa0 >= fb0) ? fa0 : fb0;
      const int lo = (fa0 >= fb0) ? fb0 : fa0;
      ss_kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
    } else {
      double ex[45], ey[45], ez[45];
      const double inv_2p = 0.5 * inv_p;
      hermite_e_1d_small_f64(la, lb, px - rax, px - rbx, inv_2p, ex);
      hermite_e_1d_small_f64(la, lb, py - ray, py - rby, inv_2p, ey);
      hermite_e_1d_small_f64(la, lb, pz - raz, pz - rbz, inv_2p, ez);
      for (int q = 0; q < 45; ++q) {
        exf[q] = (float)ex[q];
        eyf[q] = (float)ey[q];
        ezf[q] = (float)ez[q];
      }
    }
  }

  const float sc_ax = normalize ? (float)kInvSqrt3 : 1.0f;

  for (int k0 = k_begin; k0 < k_end; k0 += kAux3cTile) {
    int tile_n = k_end - k0;
    if (tile_n > kAux3cTile) tile_n = kAux3cTile;
    for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
      int k = k0 + t;
      int ac = aux_at_c[k];
      s_lc[t] = aux_lc[k];
      s_fcl[t] = aux_fc_loc[k];
      s_gam[t] = (float)aux_gamma[k];
      s_ccg[t] = (float)aux_cc_over_g[k];
      s_rcx[t] = (float)rqm[3 * ac + 0];
      s_rcy[t] = (float)rqm[3 * ac + 1];
      s_rcz[t] = (float)rqm[3 * ac + 2];
    }
    __syncthreads();

    if (active) {
      if (l_ab == 0) {
        float r_tab[10];
        for (int tk = 0; tk < tile_n; ++tk) {
          const int lc = s_lc[tk];
          const int fcl = s_fcl[tk];
          const float gam = s_gam[tk];
          const float p_plus_g = pf + gam;
          const float eta = (pf * gam) / p_plus_g;
          const float scale = pref_bf * s_ccg[tk] * rsqrtf(p_plus_g);
          const float rx = pxf - s_rcx[tk];
          const float ry = pyf - s_rcy[tk];
          const float rz = pzf - s_rcz[tk];

          if (lc == 0) {
            hermite_r_3d_f32_t<0>(eta, rx, ry, rz, scale, r_tab);
            atomicAdd(&j3c_blk[(size_t)fcl * (size_t)mm + (size_t)ss_kk], r_tab[0]);
          } else if (lc == 1) {
            hermite_r_3d_f32_t<1>(eta, rx, ry, rz, scale, r_tab);
            const float neg_i2g = -0.5f / gam;
            atomicAdd(&j3c_blk[(size_t)(fcl + 0) * (size_t)mm + (size_t)ss_kk], neg_i2g * r_tab[3]);
            atomicAdd(&j3c_blk[(size_t)(fcl + 1) * (size_t)mm + (size_t)ss_kk], neg_i2g * r_tab[2]);
            atomicAdd(&j3c_blk[(size_t)(fcl + 2) * (size_t)mm + (size_t)ss_kk], neg_i2g * r_tab[1]);
          } else {
            hermite_r_3d_f32_t<2>(eta, rx, ry, rz, scale, r_tab);
            const float i2g = 0.5f / gam;
            const float i2g2 = i2g * i2g;
            const float r0 = i2g * r_tab[0];
            atomicAdd(&j3c_blk[(size_t)(fcl + 0) * (size_t)mm + (size_t)ss_kk], sc_ax * (r0 + i2g2 * r_tab[9]));
            atomicAdd(&j3c_blk[(size_t)(fcl + 1) * (size_t)mm + (size_t)ss_kk], i2g2 * r_tab[8]);
            atomicAdd(&j3c_blk[(size_t)(fcl + 2) * (size_t)mm + (size_t)ss_kk], sc_ax * (r0 + i2g2 * r_tab[6]));
            atomicAdd(&j3c_blk[(size_t)(fcl + 3) * (size_t)mm + (size_t)ss_kk], i2g2 * r_tab[7]);
            atomicAdd(&j3c_blk[(size_t)(fcl + 4) * (size_t)mm + (size_t)ss_kk], i2g2 * r_tab[5]);
            atomicAdd(&j3c_blk[(size_t)(fcl + 5) * (size_t)mm + (size_t)ss_kk], sc_ax * (r0 + i2g2 * r_tab[4]));
          }
        }
      } else {
        float r_tab[84];
        for (int tk = 0; tk < tile_n; ++tk) {
          const int lc = s_lc[tk];
          const int fcl = s_fcl[tk];
          const float gam = s_gam[tk];
          const float p_plus_g = pf + gam;
          const float eta = (pf * gam) / p_plus_g;
          const float scale = pref_bf * s_ccg[tk] * rsqrtf(p_plus_g);
          const float rx = pxf - s_rcx[tk];
          const float ry = pyf - s_rcy[tk];
          const float rz = pzf - s_rcz[tk];

          hermite_r_3d_f32(l_ab + lc, eta, rx, ry, rz, scale, r_tab);

          if (lc == 0) {
            const size_t row0 = (size_t)fcl * (size_t)mm;
            for (int ia = 0; ia < deg_a; ++ia) {
              const int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
              const float sa = (float)comp_axial_scale(la, ia, normalize);
              const int fa = fa0 + ia;
              for (int ib = 0; ib < deg_b; ++ib) {
                if (same_sh && ia < ib) continue;
                const int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
                const float sab = sa * (float)comp_axial_scale(lb, ib, normalize);
                const int fb = fb0 + ib;
                float v0 = 0.0f;
                for (int t = 0; t <= ix + jx; ++t) {
                  const float ext = exf[e1d_s_idx(ix, jx, t)];
                  for (int u = 0; u <= iy + jy; ++u) {
                    const float exy = ext * eyf[e1d_s_idx(iy, jy, u)];
                    for (int v = 0; v <= izp + jz; ++v) {
                      v0 = fmaf(exy * ezf[e1d_s_idx(izp, jz, v)], r_tab[tuv_idx(t, u, v)], v0);
                    }
                  }
                }
                const int hi = (fa >= fb) ? fa : fb;
                const int lo = (fa >= fb) ? fb : fa;
                const int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
                atomicAdd(&j3c_blk[row0 + (size_t)kk], sab * v0);
              }
            }
          } else if (lc == 1) {
            const float neg_i2g = -0.5f / gam;
            const size_t row0 = (size_t)(fcl + 0) * (size_t)mm;
            const size_t row1 = (size_t)(fcl + 1) * (size_t)mm;
            const size_t row2 = (size_t)(fcl + 2) * (size_t)mm;
            for (int ia = 0; ia < deg_a; ++ia) {
              const int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
              const float sa = (float)comp_axial_scale(la, ia, normalize);
              const int fa = fa0 + ia;
              for (int ib = 0; ib < deg_b; ++ib) {
                if (same_sh && ia < ib) continue;
                const int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
                const float sab = sa * (float)comp_axial_scale(lb, ib, normalize) * neg_i2g;
                const int fb = fb0 + ib;
                float vx = 0.0f, vy = 0.0f, vz = 0.0f;
                for (int t = 0; t <= ix + jx; ++t) {
                  const float ext = exf[e1d_s_idx(ix, jx, t)];
                  for (int u = 0; u <= iy + jy; ++u) {
                    const float exy = ext * eyf[e1d_s_idx(iy, jy, u)];
                    for (int v = 0; v <= izp + jz; ++v) {
                      const float e3 = exy * ezf[e1d_s_idx(izp, jz, v)];
                      vx = fmaf(e3, r_tab[tuv_idx(t + 1, u, v)], vx);
                      vy = fmaf(e3, r_tab[tuv_idx(t, u + 1, v)], vy);
                      vz = fmaf(e3, r_tab[tuv_idx(t, u, v + 1)], vz);
                    }
                  }
                }
                const int hi = (fa >= fb) ? fa : fb;
                const int lo = (fa >= fb) ? fb : fa;
                const int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
                atomicAdd(&j3c_blk[row0 + (size_t)kk], sab * vx);
                atomicAdd(&j3c_blk[row1 + (size_t)kk], sab * vy);
                atomicAdd(&j3c_blk[row2 + (size_t)kk], sab * vz);
              }
            }
          } else {
            const float i2g = 0.5f / gam;
            const float i2g2 = i2g * i2g;
            const size_t row0 = (size_t)(fcl + 0) * (size_t)mm;
            const size_t row1 = (size_t)(fcl + 1) * (size_t)mm;
            const size_t row2 = (size_t)(fcl + 2) * (size_t)mm;
            const size_t row3 = (size_t)(fcl + 3) * (size_t)mm;
            const size_t row4 = (size_t)(fcl + 4) * (size_t)mm;
            const size_t row5 = (size_t)(fcl + 5) * (size_t)mm;
            for (int ia = 0; ia < deg_a; ++ia) {
              const int ix = kCartPx[la][ia], iy = kCartPy[la][ia], izp = kCartPz[la][ia];
              const float sa = (float)comp_axial_scale(la, ia, normalize);
              const int fa = fa0 + ia;
              for (int ib = 0; ib < deg_b; ++ib) {
                if (same_sh && ia < ib) continue;
                const int jx = kCartPx[lb][ib], jy = kCartPy[lb][ib], jz = kCartPz[lb][ib];
                const float sab = sa * (float)comp_axial_scale(lb, ib, normalize);
                const int fb = fb0 + ib;
                float v000 = 0.0f, v200 = 0.0f, v110 = 0.0f, v020 = 0.0f;
                float v101 = 0.0f, v011 = 0.0f, v002 = 0.0f;
                for (int t = 0; t <= ix + jx; ++t) {
                  const float ext = exf[e1d_s_idx(ix, jx, t)];
                  for (int u = 0; u <= iy + jy; ++u) {
                    const float exy = ext * eyf[e1d_s_idx(iy, jy, u)];
                    for (int v = 0; v <= izp + jz; ++v) {
                      const float e3 = exy * ezf[e1d_s_idx(izp, jz, v)];
                      v000 = fmaf(e3, r_tab[tuv_idx(t, u, v)], v000);
                      v200 = fmaf(e3, r_tab[tuv_idx(t + 2, u, v)], v200);
                      v110 = fmaf(e3, r_tab[tuv_idx(t + 1, u + 1, v)], v110);
                      v020 = fmaf(e3, r_tab[tuv_idx(t, u + 2, v)], v020);
                      v101 = fmaf(e3, r_tab[tuv_idx(t + 1, u, v + 1)], v101);
                      v011 = fmaf(e3, r_tab[tuv_idx(t, u + 1, v + 1)], v011);
                      v002 = fmaf(e3, r_tab[tuv_idx(t, u, v + 2)], v002);
                    }
                  }
                }
                const int hi = (fa >= fb) ? fa : fb;
                const int lo = (fa >= fb) ? fb : fa;
                const int kk = (lo * (2 * m_funcs - lo - 1)) / 2 + hi;
                const float r0_part = i2g * v000;
                const float s_ax = sab * sc_ax;
                const float s_off = sab * i2g2;
                atomicAdd(&j3c_blk[row0 + (size_t)kk], s_ax * (r0_part + i2g2 * v200));
                atomicAdd(&j3c_blk[row1 + (size_t)kk], s_off * v110);
                atomicAdd(&j3c_blk[row2 + (size_t)kk], s_ax * (r0_part + i2g2 * v020));
                atomicAdd(&j3c_blk[row3 + (size_t)kk], s_off * v101);
                atomicAdd(&j3c_blk[row4 + (size_t)kk], s_off * v011);
                atomicAdd(&j3c_blk[row5 + (size_t)kk], s_ax * (r0_part + i2g2 * v002));
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

ffi::Error Eval3cAuxBlockImpl(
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
    ffi::ResultBuffer<ffi::F32> j3c_blk_out,
    int64_t m_funcs,
    int64_t mm,
    int64_t p_blk,
    int64_t normalize) {
  const int n_pairs = (int)ao_at_a.dimensions()[0];
  const int k_aux_blk = (int)aux_at_c.dimensions()[0];
  cudaMemsetAsync(j3c_blk_out->typed_data(), 0, (size_t)p_blk * (size_t)mm * sizeof(float), stream);

  if (n_pairs > 0 && k_aux_blk > 0) {
    int blk_p = (n_pairs + 127) / 128;
    int n_splits = (n_pairs < 16384 && k_aux_blk >= 32) ? 4 : 1;
    dim3 grid(blk_p, n_splits);
    k_ao_3c_aux_blk_f32<<<grid, 128, 0, stream>>>(
        n_pairs, n_splits, k_aux_blk, (int)m_funcs, (int)mm, (int)normalize,
        rqm.typed_data(),
        ao_at_a.typed_data(), ao_at_b.typed_data(), ao_la.typed_data(), ao_lb.typed_data(),
        ao_fa0.typed_data(), ao_fb0.typed_data(), ao_same_sh.typed_data(),
        ao_al.typed_data(), ao_be.typed_data(), ao_cacb.typed_data(),
        aux_at_c.typed_data(), aux_lc.typed_data(), aux_fc_loc.typed_data(),
        aux_gamma.typed_data(), aux_cc_over_g.typed_data(),
        j3c_blk_out->typed_data());
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LioDirect3cRcF64,
    Direct3cRcImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()   // rqm
        .Arg<ffi::Buffer<ffi::F64>>()   // p_packed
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
        .Ret<ffi::Buffer<ffi::F64>>()   // rc_out
        .Attr<int64_t>("m_funcs")
        .Attr<int64_t>("md")
        .Attr<int64_t>("normalize")
        .Attr<int64_t>("use_f64"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LioDirect3cFockF64,
    Direct3cFockImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()   // rqm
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
        .Ret<ffi::Buffer<ffi::F64>>()   // j_packed_out
        .Attr<int64_t>("m_funcs")
        .Attr<int64_t>("mm")
        .Attr<int64_t>("normalize")
        .Attr<int64_t>("use_f64"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LioEval3cAuxBlockF32,
    Eval3cAuxBlockImpl,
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
        .Ret<ffi::Buffer<ffi::F32>>()   // j3c_blk_out
        .Attr<int64_t>("m_funcs")
        .Attr<int64_t>("mm")
        .Attr<int64_t>("p_blk")
        .Attr<int64_t>("normalize"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LioEvalPcMomentsF64,
    EvalPcMomentsImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()   // p_pos
        .Arg<ffi::Buffer<ffi::F64>>()   // p_exp
        .Arg<ffi::Buffer<ffi::S32>>()   // l_ab
        .Arg<ffi::Buffer<ffi::F64>>()   // rc
        .Arg<ffi::Buffer<ffi::F64>>()   // charges
        .Ret<ffi::Buffer<ffi::F64>>()); // r_sum_35

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LioEval1e2c3cF64,
    Eval1e2c3cImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()   // rqm
        .Arg<ffi::Buffer<ffi::F64>>()   // iz
        .Arg<ffi::Buffer<ffi::F64>>()   // rmm
        .Arg<ffi::Buffer<ffi::F64>>()   // qmm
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
        .Ret<ffi::Buffer<ffi::F64>>()   // enuc
        .Ret<ffi::Buffer<ffi::F64>>()   // ens
        .Ret<ffi::Buffer<ffi::F64>>()   // s_mat
        .Ret<ffi::Buffer<ffi::F64>>()   // h_gas
        .Ret<ffi::Buffer<ffi::F64>>()   // h_tot
        .Ret<ffi::Buffer<ffi::F64>>()   // g_mat
        .Ret<ffi::Buffer<ffi::F64>>()   // cool_d
        .Attr<int64_t>("m_funcs")
        .Attr<int64_t>("mm")
        .Attr<int64_t>("md")
        .Attr<int64_t>("normalize")
        .Attr<double>("rmax"));
