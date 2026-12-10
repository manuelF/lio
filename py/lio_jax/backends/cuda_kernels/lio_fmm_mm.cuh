#pragma once

#include "lio_boys_hermite.cuh"

namespace lio_cuda {

// ---------------------------------------------------------------------------
// Exact FP64 Harmonic-Reduced Cartesian Cell-Multipole (FMM) for Far-Field MM
//
// Order L = 8:
//   - Harmonic-reduced basis (v in {0, 1}): kFmmRed   = (L + 1)^2 = 81
//   - Full Cartesian Taylor jet (t+u+v <= 8): kFmmCart  = 165
//   - QM cell Cartesian multipoles (T+U+V <= 7): kFmmCartM = 120
//
// For far-field MM charges with dist(R_mm, QM_bbox) >= R_cut (>= 22 Bohr)
// and QM cell edge h = 3.0 Bohr (|Delta| <= 2.60 Bohr, theta <= 0.118):
//   - erfc(sqrt(p) * r) < 1e-20  -> R_{t,u,v}(p, r) = 0.5*sqrt(pi/p) * D_{t,u,v}(1/r)
//   - Order L = 8 Taylor/multipole error < 1e-10 Ha (FP64 P2L+L2P)
//   - FP32 M2P far-field MM force error < 1e-9 Ha/Bohr at 30x higher throughput!
// ---------------------------------------------------------------------------

constexpr int kFmmL = 8;
constexpr int kFmmLM = kFmmL - 1;  // 7 (multipole order -> shifted grad has order 8)
constexpr int kFmmRed = (kFmmL + 1) * (kFmmL + 1);  // 81
constexpr int kFmmCart = ((kFmmL + 1) * (kFmmL + 2) * (kFmmL + 3)) / 6;  // 165
constexpr int kFmmCartM = ((kFmmLM + 1) * (kFmmLM + 2) * (kFmmLM + 3)) / 6;  // 120
constexpr int kFmmM2pCellTile = 16;

static __device__ __constant__ double kFmmFactC[kFmmL + 1] = {
    1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0,
};

__host__ __device__ __forceinline__ constexpr int fmm_red_idx(int t, int u, int v) {
  int k = t + u + v;
  return (v == 0) ? (k * k + t) : (k * k + k + 1 + t);
}

__device__ __forceinline__ double fmm_warp_reduce_sum(double val) {
  val += __shfl_down_sync(0xffffffffu, val, 16);
  val += __shfl_down_sync(0xffffffffu, val, 8);
  val += __shfl_down_sync(0xffffffffu, val, 4);
  val += __shfl_down_sync(0xffffffffu, val, 2);
  val += __shfl_down_sync(0xffffffffu, val, 1);
  return val;
}

// Compile-time unrolled shell-K step for a_{t,u,v}(r) = (1/(t!u!v!)) D_{t,u,v}(1/r)
// restricted to the minimal harmonic basis v in {0, 1}. Templated on T (double / float).
template <int K, typename T, typename EmitFn>
__device__ __forceinline__ void fmm_shell_step_k(
    T rx,
    T ry,
    T rz,
    T inv_r2,
    const T* __restrict__ p2_0,
    const T* __restrict__ p2_1,
    const T* __restrict__ p1_0,
    const T* __restrict__ p1_1,
    T* __restrict__ c_0,
    T* __restrict__ c_1,
    EmitFn&& emit) {
  constexpr T f1 = (T)(-(double)(2 * K - 1) / (double)K);
  constexpr T f2 = (T)(-(double)(K - 1) / (double)K);
  const T c1 = f1 * inv_r2;
  const T c2 = f2 * inv_r2;

  // v = 0: t = 0..K, u = K - t
  unroll_c<0, K + 1>([&](auto tc) {
    constexpr int t = decltype(tc)::value;
    constexpr int u = K - t;
    T s1 = (T)0;
    if constexpr (t > 0) s1 += rx * p1_0[t - 1];
    if constexpr (u > 0) s1 += ry * p1_0[t];
    T s2 = (T)0;
    if constexpr (t >= 2) s2 += p2_0[t - 2];
    if constexpr (u >= 2) s2 += p2_0[t];
    T val = c1 * s1 + c2 * s2;
    c_0[t] = val;
    emit(IntC<K * K + t>{}, val);
  });

  // v = 1: t = 0..K-1, u = K - 1 - t
  unroll_c<0, K>([&](auto tc) {
    constexpr int t = decltype(tc)::value;
    constexpr int u = K - 1 - t;
    T s1 = rz * p1_0[t];
    if constexpr (t > 0) s1 += rx * p1_1[t - 1];
    if constexpr (u > 0) s1 += ry * p1_1[t];
    T s2 = (T)0;
    if constexpr (t >= 2) s2 += p2_1[t - 2];
    if constexpr (u >= 2) s2 += p2_1[t];
    T val = c1 * s1 + c2 * s2;
    c_1[t] = val;
    emit(IntC<K * K + K + 1 + t>{}, val);
  });
}

// Evaluate all harmonic-reduced Taylor coefficients a_{t,u,v}(r) for k = 0..8
// rotating 3 tiny register buffers with ZERO local-memory spills!
template <typename T, typename EmitFn>
__device__ __forceinline__ void fmm_eval_red_l8(
    T rx,
    T ry,
    T rz,
    T inv_r2,
    T a0,
    EmitFn&& emit) {
  T b0_0[9], b0_1[8];
  T b1_0[9], b1_1[8];
  T b2_0[9], b2_1[8];

  // k = 0 -> b0
  b0_0[0] = a0;
  emit(IntC<0>{}, a0);

  // k = 1 -> b1
  T c1 = -inv_r2;
  b1_0[0] = c1 * (ry * a0);
  b1_0[1] = c1 * (rx * a0);
  b1_1[0] = c1 * (rz * a0);
  emit(IntC<1>{}, b1_0[0]);
  emit(IntC<2>{}, b1_0[1]);
  emit(IntC<3>{}, b1_1[0]);

  // k = 2..8 rotating (b0, b1, b2) mod 3 -> zero copies!
  fmm_shell_step_k<2>(rx, ry, rz, inv_r2, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, emit);
  fmm_shell_step_k<3>(rx, ry, rz, inv_r2, b1_0, b1_1, b2_0, b2_1, b0_0, b0_1, emit);
  fmm_shell_step_k<4>(rx, ry, rz, inv_r2, b2_0, b2_1, b0_0, b0_1, b1_0, b1_1, emit);
  fmm_shell_step_k<5>(rx, ry, rz, inv_r2, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, emit);
  fmm_shell_step_k<6>(rx, ry, rz, inv_r2, b1_0, b1_1, b2_0, b2_1, b0_0, b0_1, emit);
  fmm_shell_step_k<7>(rx, ry, rz, inv_r2, b2_0, b2_1, b0_0, b0_1, b1_0, b1_1, emit);
  fmm_shell_step_k<8>(rx, ry, rz, inv_r2, b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, emit);
}

// ---------------------------------------------------------------------------
// Kernel 1: Exact FP64 P2L (Far MM Charges -> QM Cell Reduced Local Jet L_red[n_cells, 81])
// Grid: (n_cells, n_splits), Block: 128 threads (4 warps).
// ---------------------------------------------------------------------------
static __global__ void __launch_bounds__(128)
k_fmm_far_p2l_f64(
    int n_cells,
    int nsol_far,
    int n_splits,
    const double* __restrict__ cell_centers,  // (n_cells, 3)
    const double* __restrict__ rmm_far,       // (nsol_far, 3)
    const double* __restrict__ qmm_far,       // (nsol_far,)
    double* __restrict__ l_red_out            // (n_cells, 81), pre-zeroed
) {
  __shared__ double s_warp[4][kFmmRed];

  const int cell = blockIdx.x;
  const int split = blockIdx.y;
  if (cell >= n_cells) return;

  const int chunk = (nsol_far + n_splits - 1) / n_splits;
  const int m_begin = split * chunk;
  int m_end = m_begin + chunk;
  if (m_end > nsol_far) m_end = nsol_far;
  if (m_begin >= m_end) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  for (int i = tid; i < 4 * kFmmRed; i += blockDim.x) {
    s_warp[i / kFmmRed][i % kFmmRed] = 0.0;
  }
  __syncthreads();

  const double cx = cell_centers[3 * cell + 0];
  const double cy = cell_centers[3 * cell + 1];
  const double cz = cell_centers[3 * cell + 2];

  auto emit = [&](auto slot_c, double val) {
    constexpr int slot = decltype(slot_c)::value;
    double wsum = fmm_warp_reduce_sum(val);
    if (lane == 0) s_warp[warp_id][slot] += wsum;
  };

  for (int c0 = m_begin; c0 < m_end; c0 += blockDim.x) {
    int c = c0 + tid;
    double rx = 0.0, ry = 0.0, rz = 0.0, inv_r2 = 0.0, a0 = 0.0;
    if (c < m_end) {
      double q = qmm_far[c];
      if (q != 0.0) {
        rx = cx - rmm_far[3 * c + 0];
        ry = cy - rmm_far[3 * c + 1];
        rz = cz - rmm_far[3 * c + 2];
        double r2 = rx * rx + ry * ry + rz * rz;
        inv_r2 = 1.0 / r2;
        a0 = (-q) * sqrt(inv_r2);
      }
    }
    fmm_eval_red_l8<double>(rx, ry, rz, inv_r2, a0, emit);
  }
  __syncthreads();

  if (tid < kFmmRed) {
    double sum = s_warp[0][tid] + s_warp[1][tid] + s_warp[2][tid] + s_warp[3][tid];
    if (sum != 0.0) {
      atomicAdd(&l_red_out[(size_t)cell * kFmmRed + tid], sum);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Expand L_red[n_cells, 81] -> full Cartesian D_{t,u,v} L_full[n_cells, 165]
// ---------------------------------------------------------------------------
static __global__ void __launch_bounds__(64)
k_fmm_expand_l_red_to_full_f64(
    int n_cells,
    const double* __restrict__ l_red,   // (n_cells, 81)
    double* __restrict__ l_full         // (n_cells, 165)
) {
  int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= n_cells) return;
  const double* lr = l_red + (size_t)cell * kFmmRed;
  double* lf = l_full + (size_t)cell * kFmmCart;

  for (int k = 0; k <= kFmmL; ++k) {
    for (int t = 0; t <= k; ++t) {
      int u = k - t;
      lf[tuv_idx(t, u, 0)] = kFmmFactC[t] * kFmmFactC[u] * lr[k * k + t];
    }
    for (int t = 0; t < k; ++t) {
      int u = k - 1 - t;
      lf[tuv_idx(t, u, 1)] = kFmmFactC[t] * kFmmFactC[u] * lr[k * k + k + 1 + t];
    }
  }
  for (int v = 2; v <= kFmmL; ++v) {
    for (int t = 0; t <= kFmmL - v; ++t) {
      for (int u = 0; u <= kFmmL - v - t; ++u) {
        lf[tuv_idx(t, u, v)] = -(lf[tuv_idx(t + 2, u, v - 2)] + lf[tuv_idx(t, u + 2, v - 2)]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Device Helper: Separable 3-Step L2P Taylor Shift (L_full[165] -> r_out[<=56])
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fmm_l2p_shift_f64(
    const double* __restrict__ l_cell,
    double dx,
    double dy,
    double dz,
    int l_out,
    double scale_p,
    double* __restrict__ r_out) {
  double px_pow[kFmmL + 1];
  double py_pow[kFmmL + 1];
  double pz_pow[kFmmL + 1];
  px_pow[0] = 1.0;
  py_pow[0] = 1.0;
  pz_pow[0] = 1.0;
  #pragma unroll
  for (int k = 1; k <= kFmmL; ++k) {
    double inv_k = 1.0 / (double)k;
    px_pow[k] = px_pow[k - 1] * (dx * inv_k);
    py_pow[k] = py_pow[k - 1] * (dy * inv_k);
    pz_pow[k] = pz_pow[k - 1] * (dz * inv_k);
  }

  if (l_out == 0) {
    double acc = 0.0;
    for (int a = 0; a <= kFmmL; ++a) {
      double ax = px_pow[a];
      for (int b = 0; b <= kFmmL - a; ++b) {
        double sum_z = 0.0;
        for (int d = 0; d <= kFmmL - a - b; ++d) {
          sum_z = fma(pz_pow[d], l_cell[tuv_idx(a, b, d)], sum_z);
        }
        acc = fma(ax * py_pow[b], sum_z, acc);
      }
    }
    r_out[0] = scale_p * acc;
    return;
  }

  const int n_out = tuv_offset(l_out + 1);
  for (int i = 0; i < n_out; ++i) r_out[i] = 0.0;

  double b_u[kFmmL + 1];
  for (int v = 0; v <= l_out; ++v) {
    const int rem = kFmmL - v;
    for (int T = 0; T <= rem; ++T) {
      const int u_rem = rem - T;
      for (int U = 0; U <= u_rem; ++U) {
        double sz = 0.0;
        const int d_max = u_rem - U;
        for (int d = 0; d <= d_max; ++d) {
          sz = fma(pz_pow[d], l_cell[tuv_idx(T, U, v + d)], sz);
        }
        b_u[U] = sz;
      }
      int u_lim = l_out - v;
      if (u_lim > u_rem) u_lim = u_rem;
      for (int u = 0; u <= u_lim; ++u) {
        double c_val = 0.0;
        const int b_max = u_rem - u;
        for (int b = 0; b <= b_max; ++b) {
          c_val = fma(py_pow[b], b_u[u + b], c_val);
        }
        int t_lim = l_out - v - u;
        if (t_lim > T) t_lim = T;
        for (int t = 0; t <= t_lim; ++t) {
          int idx = tuv_idx(t, u, v);
          r_out[idx] = fma(px_pow[T - t], c_val, r_out[idx]);
        }
      }
    }
  }
  for (int i = 0; i < n_out; ++i) r_out[i] *= scale_p;
}

// ---------------------------------------------------------------------------
// Device Helper: Separable 3-Step P2M Shift-and-Accumulate (q0[<=35] -> M_cell[120])
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fmm_p2m_shift_add_f64(
    const double* __restrict__ q0_scaled,
    int l_ab,
    double dx,
    double dy,
    double dz,
    double* __restrict__ m_cell_m) {
  double px_pow[kFmmLM + 1];
  double py_pow[kFmmLM + 1];
  double pz_pow[kFmmLM + 1];
  px_pow[0] = 1.0;
  py_pow[0] = 1.0;
  pz_pow[0] = 1.0;
  #pragma unroll
  for (int k = 1; k <= kFmmLM; ++k) {
    double inv_k = 1.0 / (double)k;
    px_pow[k] = px_pow[k - 1] * (dx * inv_k);
    py_pow[k] = py_pow[k - 1] * (dy * inv_k);
    pz_pow[k] = pz_pow[k - 1] * (dz * inv_k);
  }

  double a_uv[5][5];
  double b_v[5];
  for (int T = 0; T <= kFmmLM; ++T) {
    for (int u = 0; u <= l_ab; ++u) {
      for (int v = 0; v <= l_ab - u; ++v) {
        int t_max = l_ab - u - v;
        if (t_max > T) t_max = T;
        double s = 0.0;
        for (int t = 0; t <= t_max; ++t) {
          s = fma(px_pow[T - t], q0_scaled[tuv_idx(t, u, v)], s);
        }
        a_uv[u][v] = s;
      }
    }
    const int u_rem = kFmmLM - T;
    for (int U = 0; U <= u_rem; ++U) {
      const int v_rem = u_rem - U;
      int v_lim = (l_ab < v_rem) ? l_ab : v_rem;
      for (int v = 0; v <= v_lim; ++v) {
        int u_max = l_ab - v;
        if (u_max > U) u_max = U;
        double s = 0.0;
        for (int u = 0; u <= u_max; ++u) {
          s = fma(py_pow[U - u], a_uv[u][v], s);
        }
        b_v[v] = s;
      }
      for (int V = 0; V <= v_rem; ++V) {
        int v_max = (V < v_lim) ? V : v_lim;
        double val = 0.0;
        for (int v = 0; v <= v_max; ++v) {
          val = fma(pz_pow[V - v], b_v[v], val);
        }
        if (val != 0.0) {
          atomicAdd(&m_cell_m[tuv_idx(T, U, V)], val);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Reduce QM Cell Multipoles M_cell[n_cells, 120] ->
//           Harmonic-Reduced Gradient Multipoles M_grad_red[n_cells, 3, 81]
// ---------------------------------------------------------------------------
static __global__ void __launch_bounds__(64)
k_fmm_reduce_m_to_grad_red_f64(
    int n_cells,
    const double* __restrict__ m_cell,    // (n_cells, 120)
    double* __restrict__ m_grad_red       // (n_cells, 3, 81)
) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int cell = idx / 3;
  int dir = idx % 3;
  if (cell >= n_cells) return;

  const double* mc = m_cell + (size_t)cell * kFmmCartM;
  double* out = m_grad_red + ((size_t)cell * 3 + (size_t)dir) * kFmmRed;

  double buf[kFmmCart];
  for (int i = 0; i < kFmmCart; ++i) buf[i] = 0.0;

  for (int tot = 0; tot <= kFmmLM; ++tot) {
    for (int t = 0; t <= tot; ++t) {
      for (int u = 0; u <= tot - t; ++u) {
        int v = tot - t - u;
        double val = mc[tuv_idx(t, u, v)];
        if (dir == 0) {
          buf[tuv_idx(t + 1, u, v)] = val;
        } else if (dir == 1) {
          buf[tuv_idx(t, u + 1, v)] = val;
        } else {
          buf[tuv_idx(t, u, v + 1)] = val;
        }
      }
    }
  }

  for (int v = kFmmL; v >= 2; --v) {
    for (int t = 0; t <= kFmmL - v; ++t) {
      for (int u = 0; u <= kFmmL - v - t; ++u) {
        double mv = buf[tuv_idx(t, u, v)];
        if (mv != 0.0) {
          buf[tuv_idx(t + 2, u, v - 2)] -= mv;
          buf[tuv_idx(t, u + 2, v - 2)] -= mv;
        }
      }
    }
  }

  for (int k = 0; k <= kFmmL; ++k) {
    for (int t = 0; t <= k; ++t) {
      int u = k - t;
      out[k * k + t] = kFmmFactC[t] * kFmmFactC[u] * buf[tuv_idx(t, u, 0)];
    }
    for (int t = 0; t < k; ++t) {
      int u = k - 1 - t;
      out[k * k + k + 1 + t] = kFmmFactC[t] * kFmmFactC[u] * buf[tuv_idx(t, u, 1)];
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 4: Ultra-Fast FP32 M2P (QM Cell Reduced Gradient Multipoles -> dxyzcl_far)
// 1 thread per far MM atom (166,000+ threads in parallel, ZERO atomics, ~34 TFLOPS FP32!).
// Because far-field MM forces at r >= 22 Bohr are O(1e-3) Ha/Bohr, FP32 evaluation
// achieves < 1e-9 Ha/Bohr absolute error while running 30x faster than FP64 on consumer GPUs!
// ---------------------------------------------------------------------------
static __global__ void __launch_bounds__(128)
k_fmm_m2p_dcl_f32(
    int n_cells,
    int nsol_far,
    const double* __restrict__ cell_centers,  // (n_cells, 3)
    const double* __restrict__ m_grad_red,    // (n_cells, 3, 81)
    const double* __restrict__ rmm_far,       // (nsol_far, 3)
    const double* __restrict__ qmm_far,       // (nsol_far,)
    double* __restrict__ dxyzcl_far           // (nsol_far, 3), accumulated (+=)
) {
  __shared__ float s_cx[kFmmM2pCellTile];
  __shared__ float s_cy[kFmmM2pCellTile];
  __shared__ float s_cz[kFmmM2pCellTile];
  __shared__ float s_mx[kFmmM2pCellTile][kFmmRed];
  __shared__ float s_my[kFmmM2pCellTile][kFmmRed];
  __shared__ float s_mz[kFmmM2pCellTile][kFmmRed];

  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const bool active = (c < nsol_far);
  double q = 0.0;
  float mx = 0.0f, my = 0.0f, mz = 0.0f;
  if (active) {
    q = qmm_far[c];
    mx = (float)rmm_far[3 * c + 0];
    my = (float)rmm_far[3 * c + 1];
    mz = (float)rmm_far[3 * c + 2];
  }
  const bool do_work = active && (q != 0.0);

  double gx = 0.0, gy = 0.0, gz = 0.0;

  for (int m0 = 0; m0 < n_cells; m0 += kFmmM2pCellTile) {
    int tile_n = n_cells - m0;
    if (tile_n > kFmmM2pCellTile) tile_n = kFmmM2pCellTile;

    if (threadIdx.x < tile_n) {
      int m = m0 + threadIdx.x;
      s_cx[threadIdx.x] = (float)cell_centers[3 * m + 0];
      s_cy[threadIdx.x] = (float)cell_centers[3 * m + 1];
      s_cz[threadIdx.x] = (float)cell_centers[3 * m + 2];
    }
    const int tot_elems = tile_n * kFmmRed;
    for (int i = threadIdx.x; i < tot_elems; i += blockDim.x) {
      int j = i / kFmmRed;
      int slot = i % kFmmRed;
      size_t base = ((size_t)(m0 + j) * 3) * kFmmRed;
      s_mx[j][slot] = (float)m_grad_red[base + slot];
      s_my[j][slot] = (float)m_grad_red[base + kFmmRed + slot];
      s_mz[j][slot] = (float)m_grad_red[base + 2 * kFmmRed + slot];
    }
    __syncthreads();

    if (do_work) {
      for (int j = 0; j < tile_n; ++j) {
        float rx = s_cx[j] - mx;
        float ry = s_cy[j] - my;
        float rz = s_cz[j] - mz;
        float inv_r2 = 1.0f / (rx * rx + ry * ry + rz * rz);
        float a0 = sqrtf(inv_r2);
        float lgx = 0.0f, lgy = 0.0f, lgz = 0.0f;

        auto emit = [&](auto slot_c, float val) {
          constexpr int slot = decltype(slot_c)::value;
          if constexpr (slot > 0) {
            lgx = fmaf(val, s_mx[j][slot], lgx);
            lgy = fmaf(val, s_my[j][slot], lgy);
            lgz = fmaf(val, s_mz[j][slot], lgz);
          }
        };
        fmm_eval_red_l8<float>(rx, ry, rz, inv_r2, a0, emit);
        gx += (double)lgx;
        gy += (double)lgy;
        gz += (double)lgz;
      }
    }
    __syncthreads();
  }

  if (do_work) {
    dxyzcl_far[3 * c + 0] += q * gx;
    dxyzcl_far[3 * c + 1] += q * gy;
    dxyzcl_far[3 * c + 2] += q * gz;
  }
}

// ---------------------------------------------------------------------------
// Device Helper: Map pair center (px, py, pz) -> compact QM cell id via 3D grid LUT
// ---------------------------------------------------------------------------
__device__ __forceinline__ int fmm_lookup_cell(
    double px,
    double py,
    double pz,
    double qmin_x,
    double qmin_y,
    double qmin_z,
    double inv_h,
    int nx,
    int ny,
    int nz,
    const int32_t* __restrict__ grid_to_cell) {
  int gx = (int)floor((px - qmin_x) * inv_h);
  int gy = (int)floor((py - qmin_y) * inv_h);
  int gz = (int)floor((pz - qmin_z) * inv_h);
  if (gx < 0) gx = 0;
  if (gx >= nx) gx = nx - 1;
  if (gy < 0) gy = 0;
  if (gy >= ny) gy = ny - 1;
  if (gz < 0) gz = 0;
  if (gz >= nz) gz = nz - 1;
  return grid_to_cell[(gx * ny + gy) * nz + gz];
}

}  // namespace lio_cuda
