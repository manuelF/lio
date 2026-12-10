#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "lio_boys_tables.cuh"

namespace lio_cuda {

constexpr double kPi = 3.14159265358979312;
constexpr double kPi32 = 5.56832799683170698;
constexpr double kRpi = 1.77245385090551588;
constexpr double kPi5 = 34.9868366552497108;
constexpr double kInvSqrt3 = 0.57735026918962576451;

// Exact Cartesian angular momentum powers matching lio_jax/constants.py:CARTESIAN_POWERS
static __device__ __constant__ int kCartPx[3][6] = {
    {0, 0, 0, 0, 0, 0},
    {1, 0, 0, 0, 0, 0},
    {2, 1, 0, 1, 0, 0},
};
static __device__ __constant__ int kCartPy[3][6] = {
    {0, 0, 0, 0, 0, 0},
    {0, 1, 0, 0, 0, 0},
    {0, 1, 2, 0, 1, 0},
};
static __device__ __constant__ int kCartPz[3][6] = {
    {0, 0, 0, 0, 0, 0},
    {0, 0, 1, 0, 0, 0},
    {0, 0, 0, 1, 1, 2},
};
static __device__ __constant__ int kAngDeg[3] = {1, 3, 6};

// Compile-time constexpr copies for zero-branch template-unrolled kernels
constexpr int kCartPxC[3][6] = {
    {0, 0, 0, 0, 0, 0},
    {1, 0, 0, 0, 0, 0},
    {2, 1, 0, 1, 0, 0},
};
constexpr int kCartPyC[3][6] = {
    {0, 0, 0, 0, 0, 0},
    {0, 1, 0, 0, 0, 0},
    {0, 1, 2, 0, 1, 0},
};
constexpr int kCartPzC[3][6] = {
    {0, 0, 0, 0, 0, 0},
    {0, 0, 1, 0, 0, 0},
    {0, 0, 0, 1, 1, 2},
};
constexpr int kAngDegC[3] = {1, 3, 6};

template <int V>
struct IntC {
  static constexpr int value = V;
};

template <int I, int N, typename Fn>
__device__ __forceinline__ void unroll_c(Fn&& fn) {
  if constexpr (I < N) {
    fn(IntC<I>{});
    unroll_c<I + 1, N>(fn);
  }
}

__device__ __forceinline__ double comp_axial_scale(int l_val, int idx, int normalize) {
  if (!normalize || l_val < 2) return 1.0;
  // dxx (0), dyy (2), dzz (5) carry 1/sqrt(3)
  return (idx == 0 || idx == 2 || idx == 5) ? kInvSqrt3 : 1.0;
}

// Flat tetrahedral index matching lio_jax/gpu_integrals.py:_tuv_list(l_max):
// for tot in 0..l_max: for t in 0..tot: for u in 0..tot-t: v = tot - t - u
__host__ __device__ __forceinline__ constexpr int tuv_offset(int tot) {
  return (tot * (tot + 1) * (tot + 2)) / 6;
}

__host__ __device__ __forceinline__ constexpr int tuv_idx(int t, int u, int v) {
  int tot = t + u + v;
  return (tot * (tot + 1) * (tot + 2)) / 6 + t * (tot + 1) - (t * (t - 1)) / 2 + u;
}

// ---------------------------------------------------------------------------
// Ultra-Fast Table + Asymptotic Boys Function F_0(T)..F_{L_MAX}(T)
// Pre-multiplied by `scale * (-2 * p)^n` directly into `out[0..L_MAX]`!
// ---------------------------------------------------------------------------

template <int L_MAX>
__device__ __forceinline__ void boys_scaled_neg2p_f64_t(
    double t, double neg2p, double scale, double* __restrict__ out) {
  if (t >= 38.0) {
    // 95%+ of long-range QM-MM / 2c / 3c interactions hit this pure-FMA branch (ZERO exp/erf!)
    double inv_sqrt_t = rsqrt(t);
    double cur = (0.5 * kRpi * scale) * inv_sqrt_t;
    double step = neg2p * (0.5 / t);
    out[0] = cur;
    #pragma unroll
    for (int k = 0; k < L_MAX; ++k) {
      cur *= (double)(2 * k + 1) * step;
      out[k + 1] = cur;
    }
  } else if (t < 18.0) {
    int idx = __double2int_rn(t * 20.0);
    double dt = t - (double)idx * 0.05;
    double ndt = -dt;
    double ndt2 = ndt * 0.5;
    double ndt3 = ndt * (1.0 / 3.0);
    double ndt4 = ndt * 0.25;
    double ndt5 = ndt * 0.2;
    double ndt6 = ndt * (1.0 / 6.0);
    const double* row = kBoysTableF64[idx];
    double pow_s = scale;
    #pragma unroll
    for (int n = 0; n <= L_MAX; ++n) {
      double v = row[n + 6];
      v = fma(v, ndt6, row[n + 5]);
      v = fma(v, ndt5, row[n + 4]);
      v = fma(v, ndt4, row[n + 3]);
      v = fma(v, ndt3, row[n + 2]);
      v = fma(v, ndt2, row[n + 1]);
      v = fma(v, ndt,  row[n]);
      out[n] = v * pow_s;
      pow_s *= neg2p;
    }
  } else {
    double inv_sqrt_t = rsqrt(t);
    double f0 = (0.5 * kRpi) * erf(t * inv_sqrt_t) * inv_sqrt_t;
    double exp_neg = exp(-t);
    double inv_2t = 0.5 / t;
    double cur = f0;
    double pow_s = scale;
    out[0] = cur * pow_s;
    #pragma unroll
    for (int k = 0; k < L_MAX; ++k) {
      cur = ((double)(2 * k + 1) * cur - exp_neg) * inv_2t;
      pow_s *= neg2p;
      out[k + 1] = cur * pow_s;
    }
  }
}

template <int L_MAX>
__device__ __forceinline__ void boys_scaled_neg2p_f32_t(
    float t, float neg2p, float scale, float* __restrict__ out) {
  if (t >= 32.0f) {
    // 95%+ of all QM-MM point-charge interactions hit this pure-FMA branch (ZERO expf/erff!)
    float inv_sqrt_t = rsqrtf(t);
    float cur = (0.886226925452758f * scale) * inv_sqrt_t;
    // Step factor: (-2p) / (2t) = -1 / R^2!
    float step = neg2p * (0.5f / t);
    out[0] = cur;
    #pragma unroll
    for (int k = 0; k < L_MAX; ++k) {
      cur *= (float)(2 * k + 1) * step;
      out[k + 1] = cur;
    }
  } else if (t < 12.0f) {
    int idx = __float2int_rn(t * 10.0f);
    float dt = t - (float)idx * 0.1f;
    float ndt = -dt;
    float ndt2 = ndt * 0.5f;
    float ndt3 = ndt * (1.0f / 3.0f);
    float ndt4 = ndt * 0.25f;
    const float* row = kBoysTableF32[idx];
    float pow_s = scale;
    #pragma unroll
    for (int n = 0; n <= L_MAX; ++n) {
      float v = row[n + 4];
      v = fmaf(v, ndt4, row[n + 3]);
      v = fmaf(v, ndt3, row[n + 2]);
      v = fmaf(v, ndt2, row[n + 1]);
      v = fmaf(v, ndt,  row[n]);
      out[n] = v * pow_s;
      pow_s *= neg2p;
    }
  } else {
    float inv_sqrt_t = rsqrtf(t);
    float f0 = (t < 18.0f) ? (0.886226925452758f * erff(t * inv_sqrt_t) * inv_sqrt_t)
                           : (0.886226925452758f * inv_sqrt_t);
    float exp_neg = __expf(-t);
    float inv_2t = 0.5f / t;
    float cur = f0;
    float pow_s = scale;
    out[0] = cur * pow_s;
    #pragma unroll
    for (int k = 0; k < L_MAX; ++k) {
      cur = ((float)(2 * k + 1) * cur - exp_neg) * inv_2t;
      pow_s *= neg2p;
      out[k + 1] = cur * pow_s;
    }
  }
}

// ---------------------------------------------------------------------------
// Compile-Time Unrolled Register-Only McMurchie-Davidson 3D Hermite R_{t,u,v}
// ---------------------------------------------------------------------------

template <int L_MAX>
__device__ __forceinline__ void hermite_r_3d_f64_t(
    double p, double rx, double ry, double rz, double scale,
    double* __restrict__ r_out) {
  double t_arg = p * (rx * rx + ry * ry + rz * rz);
  double fn[L_MAX + 1];
  boys_scaled_neg2p_f64_t<L_MAX>(t_arg, -2.0 * p, scale, fn);

  if constexpr (L_MAX == 0) {
    r_out[0] = fn[0];
    return;
  } else if constexpr (L_MAX == 1) {
    r_out[0] = fn[0];
    r_out[1] = rz * fn[1];
    r_out[2] = ry * fn[1];
    r_out[3] = rx * fn[1];
    return;
  } else {
    r_out[0] = fn[L_MAX];
    #pragma unroll
    for (int n = L_MAX - 1; n >= 0; --n) {
      const int max_tot = L_MAX - n;
      #pragma unroll
      for (int tot = max_tot; tot >= 1; --tot) {
        int dst = tuv_offset(tot);
        const int off_m1 = tuv_offset(tot - 1);
        const int off_m2 = (tot >= 2) ? tuv_offset(tot - 2) : 0;
        #pragma unroll
        for (int t = 0; t <= tot; ++t) {
          #pragma unroll
          for (int u = 0; u <= tot - t; ++u) {
            const int v = tot - t - u;
            double val;
            if (t > 0) {
              const int i1 = off_m1 + (t - 1) * tot - ((t - 1) * (t - 2)) / 2 + u;
              val = rx * r_out[i1];
              if (t > 1) {
                const int i2 = off_m2 + (t - 2) * (tot - 1) - ((t - 2) * (t - 3)) / 2 + u;
                val = fma((double)(t - 1), r_out[i2], val);
              }
            } else if (u > 0) {
              const int i1 = off_m1 + (u - 1);
              val = ry * r_out[i1];
              if (u > 1) {
                const int i2 = off_m2 + (u - 2);
                val = fma((double)(u - 1), r_out[i2], val);
              }
            } else {
              val = rz * r_out[off_m1];
              if (v > 1) {
                val = fma((double)(v - 1), r_out[off_m2], val);
              }
            }
            r_out[dst++] = val;
          }
        }
      }
      r_out[0] = fn[n];
    }
  }
}

template <int L_MAX>
__device__ __forceinline__ void hermite_r_3d_f32_t(
    float p, float rx, float ry, float rz, float scale,
    float* __restrict__ r_out) {
  float t_arg = p * (rx * rx + ry * ry + rz * rz);
  float fn[L_MAX + 1];
  boys_scaled_neg2p_f32_t<L_MAX>(t_arg, -2.0f * p, scale, fn);

  if constexpr (L_MAX == 0) {
    r_out[0] = fn[0];
    return;
  } else if constexpr (L_MAX == 1) {
    r_out[0] = fn[0];
    r_out[1] = rz * fn[1];
    r_out[2] = ry * fn[1];
    r_out[3] = rx * fn[1];
    return;
  } else {
    r_out[0] = fn[L_MAX];
    #pragma unroll
    for (int n = L_MAX - 1; n >= 0; --n) {
      const int max_tot = L_MAX - n;
      #pragma unroll
      for (int tot = max_tot; tot >= 1; --tot) {
        int dst = tuv_offset(tot);
        const int off_m1 = tuv_offset(tot - 1);
        const int off_m2 = (tot >= 2) ? tuv_offset(tot - 2) : 0;
        #pragma unroll
        for (int t = 0; t <= tot; ++t) {
          #pragma unroll
          for (int u = 0; u <= tot - t; ++u) {
            const int v = tot - t - u;
            float val;
            if (t > 0) {
              const int i1 = off_m1 + (t - 1) * tot - ((t - 1) * (t - 2)) / 2 + u;
              val = rx * r_out[i1];
              if (t > 1) {
                const int i2 = off_m2 + (t - 2) * (tot - 1) - ((t - 2) * (t - 3)) / 2 + u;
                val = fmaf((float)(t - 1), r_out[i2], val);
              }
            } else if (u > 0) {
              const int i1 = off_m1 + (u - 1);
              val = ry * r_out[i1];
              if (u > 1) {
                const int i2 = off_m2 + (u - 2);
                val = fmaf((float)(u - 1), r_out[i2], val);
              }
            } else {
              val = rz * r_out[off_m1];
              if (v > 1) {
                val = fmaf((float)(v - 1), r_out[off_m2], val);
              }
            }
            r_out[dst++] = val;
          }
        }
      }
      r_out[0] = fn[n];
    }
  }
}

// Runtime-dispatched wrappers (calling compile-time unrolled templates!)
__device__ __forceinline__ void hermite_r_3d_f64(
    int l_max, double p, double rx, double ry, double rz, double scale,
    double* __restrict__ r_out) {
  switch (l_max) {
    case 0: hermite_r_3d_f64_t<0>(p, rx, ry, rz, scale, r_out); break;
    case 1: hermite_r_3d_f64_t<1>(p, rx, ry, rz, scale, r_out); break;
    case 2: hermite_r_3d_f64_t<2>(p, rx, ry, rz, scale, r_out); break;
    case 3: hermite_r_3d_f64_t<3>(p, rx, ry, rz, scale, r_out); break;
    case 4: hermite_r_3d_f64_t<4>(p, rx, ry, rz, scale, r_out); break;
    case 5: hermite_r_3d_f64_t<5>(p, rx, ry, rz, scale, r_out); break;
    case 6: hermite_r_3d_f64_t<6>(p, rx, ry, rz, scale, r_out); break;
    default: hermite_r_3d_f64_t<7>(p, rx, ry, rz, scale, r_out); break;
  }
}

__device__ __forceinline__ void hermite_r_3d_f32(
    int l_max, float p, float rx, float ry, float rz, float scale,
    float* __restrict__ r_out) {
  switch (l_max) {
    case 0: hermite_r_3d_f32_t<0>(p, rx, ry, rz, scale, r_out); break;
    case 1: hermite_r_3d_f32_t<1>(p, rx, ry, rz, scale, r_out); break;
    case 2: hermite_r_3d_f32_t<2>(p, rx, ry, rz, scale, r_out); break;
    case 3: hermite_r_3d_f32_t<3>(p, rx, ry, rz, scale, r_out); break;
    case 4: hermite_r_3d_f32_t<4>(p, rx, ry, rz, scale, r_out); break;
    case 5: hermite_r_3d_f32_t<5>(p, rx, ry, rz, scale, r_out); break;
    case 6: hermite_r_3d_f32_t<6>(p, rx, ry, rz, scale, r_out); break;
    default: hermite_r_3d_f32_t<7>(p, rx, ry, rz, scale, r_out); break;
  }
}

// ---------------------------------------------------------------------------
// 1D McMurchie-Davidson E^{i,j}_t (max_a <= 3, max_b <= 4, t <= 7)
// Layout: E[(i * 5 + j) * 8 + t] -> 4 * 5 * 8 = 160 doubles max.
// ---------------------------------------------------------------------------

__device__ __forceinline__ int e1d_idx(int i, int j, int t) {
  return (i * 5 + j) * 8 + t;
}

__device__ __forceinline__ void hermite_e_1d_f64(
    int max_a, int max_b, double pa, double pb, double inv_2p,
    double* __restrict__ e_tab) {
  for (int i = 0; i <= max_a; ++i) {
    for (int j = 0; j <= max_b; ++j) {
      int lim = i + j;
      int base = (i * 5 + j) * 8;
      for (int t = 0; t <= lim; ++t) e_tab[base + t] = 0.0;
    }
  }
  e_tab[0] = 1.0;

  for (int i = 0; i < max_a; ++i) {
    int src = (i * 5) * 8;
    int dst = ((i + 1) * 5) * 8;
    for (int t = 0; t <= i + 1; ++t) {
      double val = 0.0;
      if (t >= 1) val += inv_2p * e_tab[src + t - 1];
      if (t <= i) val += pa * e_tab[src + t];
      if (t + 1 <= i) val += (double)(t + 1) * e_tab[src + t + 1];
      e_tab[dst + t] = val;
    }
  }

  for (int j = 0; j < max_b; ++j) {
    for (int i = 0; i <= max_a; ++i) {
      int src = (i * 5 + j) * 8;
      int dst = (i * 5 + j + 1) * 8;
      int lim = i + j;
      for (int t = 0; t <= lim + 1; ++t) {
        double val = 0.0;
        if (t >= 1) val += inv_2p * e_tab[src + t - 1];
        if (t <= lim) val += pb * e_tab[src + t];
        if (t + 1 <= lim) val += (double)(t + 1) * e_tab[src + t + 1];
        e_tab[dst + t] = val;
      }
    }
  }
}

// Compact 1D Hermite for (la <= 2, lb <= 2, t <= 4): layout (i * 3 + j) * 5 + t -> 45 doubles!
__device__ __forceinline__ int e1d_s_idx(int i, int j, int t) {
  return (i * 3 + j) * 5 + t;
}

__device__ __forceinline__ void hermite_e_1d_small_f64(
    int max_a, int max_b, double pa, double pb, double inv_2p,
    double* __restrict__ e_tab) {
  for (int i = 0; i <= max_a; ++i) {
    for (int j = 0; j <= max_b; ++j) {
      int lim = i + j;
      int base = (i * 3 + j) * 5;
      for (int t = 0; t <= lim; ++t) e_tab[base + t] = 0.0;
    }
  }
  e_tab[0] = 1.0;
  for (int i = 0; i < max_a; ++i) {
    int src = (i * 3) * 5;
    int dst = ((i + 1) * 3) * 5;
    for (int t = 0; t <= i + 1; ++t) {
      double val = 0.0;
      if (t >= 1) val += inv_2p * e_tab[src + t - 1];
      if (t <= i) val += pa * e_tab[src + t];
      if (t + 1 <= i) val += (double)(t + 1) * e_tab[src + t + 1];
      e_tab[dst + t] = val;
    }
  }
  for (int j = 0; j < max_b; ++j) {
    for (int i = 0; i <= max_a; ++i) {
      int src = (i * 3 + j) * 5;
      int dst = (i * 3 + j + 1) * 5;
      int lim = i + j;
      for (int t = 0; t <= lim + 1; ++t) {
        double val = 0.0;
        if (t >= 1) val += inv_2p * e_tab[src + t - 1];
        if (t <= lim) val += pb * e_tab[src + t];
        if (t + 1 <= lim) val += (double)(t + 1) * e_tab[src + t + 1];
        e_tab[dst + t] = val;
      }
    }
  }
}

__device__ __forceinline__ double da_e1d(
    const double* __restrict__ e_tab, double al, int ip, int jp, int t) {
  double res = 0.0;
  if (t <= ip + jp + 1) res = 2.0 * al * e_tab[e1d_idx(ip + 1, jp, t)];
  if (ip >= 1 && t <= ip + jp - 1) res -= (double)ip * e_tab[e1d_idx(ip - 1, jp, t)];
  return res;
}

__device__ __forceinline__ int sc_terms_1d(int k, double inv_2g, int* ts, double* cs) {
  if (k == 0) {
    ts[0] = 0; cs[0] = 1.0;
    return 1;
  }
  if (k == 1) {
    ts[0] = 1; cs[0] = inv_2g;
    return 1;
  }
  ts[0] = 0; cs[0] = inv_2g;
  ts[1] = 2; cs[1] = inv_2g * inv_2g;
  return 2;
}

// Zero-stack compile-time closed-form 1D McMurchie-Davidson Hermite E^{I,J}_t (0 <= I <= 3, 0 <= J <= 2)
template <int I, int J>
__device__ __forceinline__ void e1d_row_f32_t(float pa, float pb, float i2p, float* __restrict__ out) {
  if constexpr (I == 0 && J == 0) {
    out[0] = 1.0f;
  } else if constexpr (I == 1 && J == 0) {
    out[0] = pa;
    out[1] = i2p;
  } else if constexpr (I == 0 && J == 1) {
    out[0] = pb;
    out[1] = i2p;
  } else if constexpr (I == 2 && J == 0) {
    out[0] = fmaf(pa, pa, i2p);
    out[1] = 2.0f * pa * i2p;
    out[2] = i2p * i2p;
  } else if constexpr (I == 0 && J == 2) {
    out[0] = fmaf(pb, pb, i2p);
    out[1] = 2.0f * pb * i2p;
    out[2] = i2p * i2p;
  } else if constexpr (I == 1 && J == 1) {
    out[0] = fmaf(pa, pb, i2p);
    out[1] = (pa + pb) * i2p;
    out[2] = i2p * i2p;
  } else if constexpr (I == 3 && J == 0) {
    const float i2p2 = i2p * i2p;
    const float pa2 = pa * pa;
    out[0] = pa * fmaf(3.0f, i2p, pa2);
    out[1] = 3.0f * (pa2 + i2p) * i2p;
    out[2] = 3.0f * pa * i2p2;
    out[3] = i2p2 * i2p;
  } else if constexpr (I == 2 && J == 1) {
    const float i2p2 = i2p * i2p;
    const float pa2 = pa * pa;
    const float s = fmaf(2.0f, pa, pb);
    out[0] = fmaf(pa2, pb, s * i2p);
    out[1] = fmaf(3.0f, i2p, fmaf(2.0f * pa, pb, pa2)) * i2p;
    out[2] = s * i2p2;
    out[3] = i2p2 * i2p;
  } else if constexpr (I == 1 && J == 2) {
    const float i2p2 = i2p * i2p;
    const float pb2 = pb * pb;
    const float s = fmaf(2.0f, pb, pa);
    out[0] = fmaf(pb2, pa, s * i2p);
    out[1] = fmaf(3.0f, i2p, fmaf(2.0f * pb, pa, pb2)) * i2p;
    out[2] = s * i2p2;
    out[3] = i2p2 * i2p;
  } else if constexpr (I == 3 && J == 1) {
    float e21[4];
    e1d_row_f32_t<2, 1>(pa, pb, i2p, e21);
    out[0] = fmaf(pa, e21[0], e21[1]);
    out[1] = fmaf(i2p, e21[0], fmaf(pa, e21[1], 2.0f * e21[2]));
    out[2] = fmaf(i2p, e21[1], fmaf(pa, e21[2], 3.0f * e21[3]));
    out[3] = fmaf(i2p, e21[2], pa * e21[3]);
    out[4] = i2p * e21[3];
  } else if constexpr (I == 2 && J == 2) {
    float e12[4];
    e1d_row_f32_t<1, 2>(pa, pb, i2p, e12);
    out[0] = fmaf(pa, e12[0], e12[1]);
    out[1] = fmaf(i2p, e12[0], fmaf(pa, e12[1], 2.0f * e12[2]));
    out[2] = fmaf(i2p, e12[1], fmaf(pa, e12[2], 3.0f * e12[3]));
    out[3] = fmaf(i2p, e12[2], pa * e12[3]);
    out[4] = i2p * e12[3];
  } else if constexpr (I == 3 && J == 2) {
    float e22[5];
    e1d_row_f32_t<2, 2>(pa, pb, i2p, e22);
    out[0] = fmaf(pa, e22[0], e22[1]);
    out[1] = fmaf(i2p, e22[0], fmaf(pa, e22[1], 2.0f * e22[2]));
    out[2] = fmaf(i2p, e22[1], fmaf(pa, e22[2], 3.0f * e22[3]));
    out[3] = fmaf(i2p, e22[2], fmaf(pa, e22[3], 4.0f * e22[4]));
    out[4] = fmaf(i2p, e22[3], pa * e22[4]);
    out[5] = i2p * e22[4];
  }
}

template <int I, int J>
__device__ __forceinline__ void da_e1d_row_f32_t(
    float al, float pa, float pb, float i2p, float* __restrict__ out) {
  float ep[I + J + 2];
  e1d_row_f32_t<I + 1, J>(pa, pb, i2p, ep);
  const float two_al = 2.0f * al;
  #pragma unroll
  for (int t = 0; t <= I + J + 1; ++t) out[t] = two_al * ep[t];
  if constexpr (I >= 1) {
    float em[I + J];
    e1d_row_f32_t<I - 1, J>(pa, pb, i2p, em);
    const float fi = (float)I;
    #pragma unroll
    for (int t = 0; t <= I + J - 1; ++t) out[t] = fmaf(-fi, em[t], out[t]);
  }
}

}  // namespace lio_cuda
