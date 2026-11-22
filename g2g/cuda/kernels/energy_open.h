#if FULL_DOUBLE
/*
static __inline__ __device__ double fetch_double(cudaTextureObject_t t, float x,
float y)
{
   int2 v = tex2D<int2>(t,x,y);
   return __hiloint2double(v.y, v.x);
}*/
#define fetch(t, x, y) fetch_double(t, x, y)
#else
#define fetch(t, x, y) tex2D<float>(t, x, y)
#endif

// As with gpu_compute_density, point_weights and the compute_* template flags
// were never referenced in the body — only out_partial_density_*/dxyz_*/dd*
// are written. Collapses 3 identical specializations into 1.
//
// `single_pointer=true` is a host-side hint that block_height==1 (i.e.
// group_m <= 2*DENSITY_BLOCK_SIZE), in which case the second basis-row
// pointer (i2 = i + DENSITY_BLOCK_SIZE) is guaranteed to fall past m for
// every thread (valid_thread2 == false) and the entire i2 accumulation
// branch is dead code. Templating on this lets the compiler eliminate the
// dead branch's registers (w2_*, w32_*, ww12_*, ww22_*, Fi2/Fgi2/Fhi*2),
// dropping observed reg-pressure from 80 → ~50 and lifting theoretical
// occupancy on Ampere from 50% → ~75%. Bit-exact: the i2 branch was
// already runtime-dead at block_height==1, the template just lets ptxas
// see it.
template <class scalar_type, bool lda, bool single_pointer>
__launch_bounds__(DENSITY_BLOCK_SIZE, 14) __global__ void gpu_compute_density_opened(
    cudaTextureObject_t rmm_input_gpu_tex,
    cudaTextureObject_t rmm_input_gpu_tex2, uint points,
    const scalar_type* __restrict__ function_values,
    const vec_type<scalar_type, 4>* __restrict__ gradient_values,
    const vec_type<scalar_type, 4>* __restrict__ hessian_values, uint m,
    scalar_type* __restrict__ out_partial_density_a,
    vec_type<scalar_type, 4>* __restrict__ out_dxyz_a,
    vec_type<scalar_type, 4>* __restrict__ out_dd1_a,
    vec_type<scalar_type, 4>* __restrict__ out_dd2_a,
    scalar_type* __restrict__ out_partial_density_b,
    vec_type<scalar_type, 4>* __restrict__ out_dxyz_b,
    vec_type<scalar_type, 4>* __restrict__ out_dd1_b,
    vec_type<scalar_type, 4>* __restrict__ out_dd2_b) {
  uint point = blockIdx.x;
  uint i = threadIdx.x + blockIdx.y * 2 * DENSITY_BLOCK_SIZE;
  uint i2 = i + DENSITY_BLOCK_SIZE;
  uint min_i = blockIdx.y * 2 * DENSITY_BLOCK_SIZE + DENSITY_BLOCK_SIZE;

  scalar_type partial_density_a(0.0f);
  scalar_type partial_density_b(0.0f);

  vec_type<scalar_type, 3> dxyz_a, dd1_a, dd2_a;
  vec_type<scalar_type, 3> dxyz_b, dd1_b, dd2_b;
  dxyz_a = dd1_a = dd2_a = vec_type<scalar_type, 3>(0.0f, 0.0f, 0.0f);
  dxyz_b = dd1_b = dd2_b = vec_type<scalar_type, 3>(0.0f, 0.0f, 0.0f);

  bool valid_thread = (i < m);
  bool valid_thread2 = single_pointer ? false : (i2 < m);

  scalar_type w_a = 0.0f;
  scalar_type w_b = 0.0f;
  scalar_type w2_a = 0.0f;
  scalar_type w2_b = 0.0f;
  vec_type<scalar_type, 3> w3_a, ww1_a, ww2_a;
  vec_type<scalar_type, 3> w3_b, ww1_b, ww2_b;
  vec_type<scalar_type, 3> w32_a, ww12_a, ww22_a;
  vec_type<scalar_type, 3> w32_b, ww12_b, ww22_b;

  if (!lda) {
    w3_a = ww1_a = ww2_a = vec_type<scalar_type, 3>(0.0f, 0.0f, 0.0f);
    w3_b = ww1_b = ww2_b = vec_type<scalar_type, 3>(0.0f, 0.0f, 0.0f);
    if (!single_pointer) {
      w32_a = ww12_a = ww22_a = vec_type<scalar_type, 3>(0.0f, 0.0f, 0.0f);
      w32_b = ww12_b = ww22_b = vec_type<scalar_type, 3>(0.0f, 0.0f, 0.0f);
    }
  }

  int position = threadIdx.x;

  // 4-wide shared tiles: the inner loop is LSU-bound, so each j-iteration
  // must load these with LDS.128 instead of scalar loads (see energy.h).
  __shared__ scalar_type fj_sh[DENSITY_BLOCK_SIZE];
  __shared__ vec_type<scalar_type, 4> fgj_sh[DENSITY_BLOCK_SIZE];
  __shared__ vec_type<scalar_type, 4> fh1j_sh[DENSITY_BLOCK_SIZE];
  __shared__ vec_type<scalar_type, 4> fh2j_sh[DENSITY_BLOCK_SIZE];

  // Si nos vamos a pasar del bloque con el segundo puntero, hacemos que haga la
  // misma cuenta
  if (min_i > m) {
    min_i = min_i - DENSITY_BLOCK_SIZE;
  }

  for (int bj = 0; bj <= min_i; bj += DENSITY_BLOCK_SIZE) {
    // Density deberia ser GET_DENSITY_BLOCK_SIZE

    __syncthreads();
    if (bj + position < m) {
      if (lda) {
        fj_sh[position] = function_values[(m)*point + (bj + position)];
      } else {
        // Pack fj into the (unused) w lane of the gradient tile: the GGA
        // inner loop then needs only 3 LDS.128 per j instead of 3 + LDS.32.
        vec_type<scalar_type, 4> fgj4 =
            gradient_values[(m)*point + (bj + position)];
        fgj4.w = function_values[(m)*point + (bj + position)];
        fgj_sh[position] = fgj4;
        fh1j_sh[position] =
            hessian_values[(m) * 2 * point + (2 * (bj + position) + 0)];
        fh2j_sh[position] =
            hessian_values[(m) * 2 * point + (2 * (bj + position) + 1)];
      }
    }

    __syncthreads();
    scalar_type fjreg = 0.0f;
    vec_type<scalar_type, 3> fgjreg =
        vec_type<scalar_type, 3>(0.0f, 0.0f, 0.0f);
    vec_type<scalar_type, 3> fh1jreg =
        vec_type<scalar_type, 3>(0.0f, 0.0f, 0.0f);
    vec_type<scalar_type, 3> fh2jreg =
        vec_type<scalar_type, 3>(0.0f, 0.0f, 0.0f);

    // Tighter loop bound for small groups: the shared fj_sh/fgj_sh/fh1j_sh/
    // fh2j_sh slots past index (m-bj-1) are never populated (the shared store
    // is gated by `bj+position < m`), and the guarded fetches inside this
    // loop short-circuit anyway. For small group_m the original 64-trip loop wastes 
    // 40+ iterations doing dead shared loads + branch evaluation. 
    // Uniform across the block (no divergence). Bit-exact
    // — only skips iterations that were already no-ops.
    int j_max = (int)m - bj;
    if (j_max > DENSITY_BLOCK_SIZE) j_max = DENSITY_BLOCK_SIZE;
    if (valid_thread) {
      for (int j = 0; j < j_max; j++) {
        if (lda) {
          fjreg = fj_sh[j];
        } else {
          // Full 4-wide struct copies so the compiler emits LDS.128.
          const vec_type<scalar_type, 4> fgj4 = fgj_sh[j];
          const vec_type<scalar_type, 4> fh1j4 = fh1j_sh[j];
          const vec_type<scalar_type, 4> fh2j4 = fh2j_sh[j];
          fjreg = fgj4.w;
          fgjreg = vec_type<scalar_type, 3>(fgj4.x, fgj4.y, fgj4.z);
          fh1jreg = vec_type<scalar_type, 3>(fh1j4.x, fh1j4.y, fh1j4.z);
          fh2jreg = vec_type<scalar_type, 3>(fh2j4.x, fh2j4.y, fh2j4.z);
        }

        if ((bj + j) <= i) {
          // Fetch is a  macro for tex2D
          scalar_type rdm_this_thread_a =
              fetch(rmm_input_gpu_tex, (float)(bj + j), (float)i);
          scalar_type rdm_this_thread_b =
              fetch(rmm_input_gpu_tex2, (float)(bj + j), (float)i);

          w_a += rdm_this_thread_a * fjreg;
          w_b += rdm_this_thread_b * fjreg;

          if (!lda) {
            w3_a += fgjreg * rdm_this_thread_a;
            ww1_a += fh1jreg * rdm_this_thread_a;
            ww2_a += fh2jreg * rdm_this_thread_a;

            w3_b += fgjreg * rdm_this_thread_b;
            ww1_b += fh1jreg * rdm_this_thread_b;
            ww2_b += fh2jreg * rdm_this_thread_b;
          }
        }

        if (!single_pointer && valid_thread2 && ((bj + j) <= i2)) {
          scalar_type rdm_this_thread2_a =
              fetch(rmm_input_gpu_tex, (float)(bj + j), (float)i2);
          scalar_type rdm_this_thread2_b =
              fetch(rmm_input_gpu_tex2, (float)(bj + j), (float)i2);
          w2_a += rdm_this_thread2_a * fjreg;
          w2_b += rdm_this_thread2_b * fjreg;
          if (!lda) {
            w32_a += fgjreg * rdm_this_thread2_a;
            ww12_a += fh1jreg * rdm_this_thread2_a;
            ww22_a += fh2jreg * rdm_this_thread2_a;

            w32_b += fgjreg * rdm_this_thread2_b;
            ww12_b += fh1jreg * rdm_this_thread2_b;
            ww22_b += fh2jreg * rdm_this_thread2_b;
          }
        }
      }
    }
  }
  if (valid_thread) {
    // Loads relocated to after the bj loop (mirrors closed-shell energy.h):
    // these registers are not consumed inside the loop, so holding them live
    // across it was inflating register pressure (96 -> ~56 regs target).
    scalar_type Fi = function_values[(m)*point + i];
    vec_type<scalar_type, 3> Fgi, Fhi1, Fhi2;
    if (!lda) {
      Fgi = vec_type<scalar_type, 3>(gradient_values[(m)*point + i]);
      Fhi1 = vec_type<scalar_type, 3>(
          hessian_values[(m) * 2 * point + (2 * i + 0)]);
      Fhi2 = vec_type<scalar_type, 3>(
          hessian_values[(m) * 2 * point + (2 * i + 1)]);
    }

    partial_density_a = Fi * w_a;
    partial_density_b = Fi * w_b;
    if (!lda) {
      dxyz_a = Fgi * w_a + w3_a * Fi;
      dd1_a = Fgi * w3_a * 2.0f + Fhi1 * w_a + ww1_a * Fi;

      dxyz_b = Fgi * w_b + w3_b * Fi;
      dd1_b = Fgi * w3_b * 2.0f + Fhi1 * w_b + ww1_b * Fi;

      vec_type<scalar_type, 3> FgXXY(Fgi.x, Fgi.x, Fgi.y);
      vec_type<scalar_type, 3> w3YZZ_a(w3_a.y, w3_a.z, w3_a.z);
      vec_type<scalar_type, 3> w3YZZ_b(w3_b.y, w3_b.z, w3_b.z);
      vec_type<scalar_type, 3> FgiYZZ(Fgi.y, Fgi.z, Fgi.z);
      vec_type<scalar_type, 3> w3XXY_a(w3_a.x, w3_a.x, w3_a.y);
      vec_type<scalar_type, 3> w3XXY_b(w3_b.x, w3_b.x, w3_b.y);

      dd2_a = FgXXY * w3YZZ_a + FgiYZZ * w3XXY_a + Fhi2 * w_a + ww2_a * Fi;
      dd2_b = FgXXY * w3YZZ_b + FgiYZZ * w3XXY_b + Fhi2 * w_b + ww2_b * Fi;
    }
  }
  if (!single_pointer && valid_thread2) {
    scalar_type Fi2 = function_values[(m)*point + i2];
    vec_type<scalar_type, 3> Fgi2, Fhi12, Fhi22;
    if (!lda) {
      Fgi2 = vec_type<scalar_type, 3>(gradient_values[(m)*point + i2]);
      Fhi12 = vec_type<scalar_type, 3>(
          hessian_values[(m) * 2 * point + (2 * i2 + 0)]);
      Fhi22 = vec_type<scalar_type, 3>(
          hessian_values[(m) * 2 * point + (2 * i2 + 1)]);
    }

    partial_density_a += Fi2 * w2_a;
    partial_density_b += Fi2 * w2_b;
    if (!lda) {
      dxyz_a += Fgi2 * w2_a + w32_a * Fi2;
      dd1_a += Fgi2 * w32_a * 2.0f + Fhi12 * w2_a + ww12_a * Fi2;
      dxyz_b += Fgi2 * w2_b + w32_b * Fi2;
      dd1_b += Fgi2 * w32_b * 2.0f + Fhi12 * w2_b + ww12_b * Fi2;

      vec_type<scalar_type, 3> FgXXY(Fgi2.x, Fgi2.x, Fgi2.y);
      vec_type<scalar_type, 3> w3YZZ_a(w32_a.y, w32_a.z, w32_a.z);
      vec_type<scalar_type, 3> w3YZZ_b(w32_b.y, w32_b.z, w32_b.z);
      vec_type<scalar_type, 3> FgiYZZ(Fgi2.y, Fgi2.z, Fgi2.z);
      vec_type<scalar_type, 3> w3XXY_a(w32_a.x, w32_a.x, w32_a.y);
      vec_type<scalar_type, 3> w3XXY_b(w32_b.x, w32_b.x, w32_b.y);

      dd2_a += FgXXY * w3YZZ_a + FgiYZZ * w3XXY_a + Fhi22 * w2_a + ww22_a * Fi2;
      dd2_b += FgXXY * w3YZZ_b + FgiYZZ * w3XXY_b + Fhi22 * w2_b + ww22_b * Fi2;
    }
  }

  // Block reduction, bit-exact replacement of the two sequential 6-step
  // shared-memory trees (alpha then beta): identical addition pairs in
  // identical order, but the two spins now reduce concurrently — warp 0
  // folds alpha while warp 1 folds beta — with the five intra-warp steps on
  // register shuffles (~16 __syncthreads -> 2). Each warp publishes the half
  // the *other* warp needs through shared memory once: warp 1 stores its
  // alpha partials at slots 32..63, warp 0 stores its beta partials at slots
  // 0..31 (disjoint). partial_density rides in the w lane of the dxyz
  // accumulator. Invalid threads contribute exact zeros, as before.
  static_assert(DENSITY_BLOCK_SIZE == 64,
                "reduction epilogue assumes 2 warps of 32 threads");
  const bool warp0 = (position < WARP_SIZE);
  vec_type<scalar_type, 4> rA, rB, rC;
  if (warp0) {
    rA = vec_type<scalar_type, 4>(dxyz_a.x, dxyz_a.y, dxyz_a.z,
                                  partial_density_a);
    rB = vec_type<scalar_type, 4>(dd1_a.x, dd1_a.y, dd1_a.z,
                                  scalar_type(0.0f));
    rC = vec_type<scalar_type, 4>(dd2_a.x, dd2_a.y, dd2_a.z,
                                  scalar_type(0.0f));
  } else {
    rA = vec_type<scalar_type, 4>(dxyz_b.x, dxyz_b.y, dxyz_b.z,
                                  partial_density_b);
    rB = vec_type<scalar_type, 4>(dd1_b.x, dd1_b.y, dd1_b.z,
                                  scalar_type(0.0f));
    rC = vec_type<scalar_type, 4>(dd2_b.x, dd2_b.y, dd2_b.z,
                                  scalar_type(0.0f));
  }

  __syncthreads();  // tile arrays are being reused below
  if (warp0) {
    // Publish warp 0's beta partials for warp 1.
    fgj_sh[position] = vec_type<scalar_type, 4>(dxyz_b.x, dxyz_b.y, dxyz_b.z,
                                                partial_density_b);
    fh1j_sh[position] = vec_type<scalar_type, 4>(dd1_b.x, dd1_b.y, dd1_b.z,
                                                 scalar_type(0.0f));
    fh2j_sh[position] = vec_type<scalar_type, 4>(dd2_b.x, dd2_b.y, dd2_b.z,
                                                 scalar_type(0.0f));
  } else {
    // Publish warp 1's alpha partials for warp 0.
    fgj_sh[position] = vec_type<scalar_type, 4>(dxyz_a.x, dxyz_a.y, dxyz_a.z,
                                                partial_density_a);
    fh1j_sh[position] = vec_type<scalar_type, 4>(dd1_a.x, dd1_a.y, dd1_a.z,
                                                 scalar_type(0.0f));
    fh2j_sh[position] = vec_type<scalar_type, 4>(dd2_a.x, dd2_a.y, dd2_a.z,
                                                 scalar_type(0.0f));
  }
  __syncthreads();

  // Cross-warp step: pairs (p, p+32) with the warp-0 operand on the left,
  // exactly like the old trees' first iteration (for both spins).
  {
    const int other = warp0 ? position + WARP_SIZE : position - WARP_SIZE;
    const vec_type<scalar_type, 4> oA = fgj_sh[other];
    const vec_type<scalar_type, 4> oB = fh1j_sh[other];
    const vec_type<scalar_type, 4> oC = fh2j_sh[other];
    if (warp0) {
      rA.x += oA.x; rA.y += oA.y; rA.z += oA.z; rA.w += oA.w;
      rB.x += oB.x; rB.y += oB.y; rB.z += oB.z;
      rC.x += oC.x; rC.y += oC.y; rC.z += oC.z;
    } else {
      // Warp 1 folds beta: left operand is warp 0's published value.
      rA.x = oA.x + rA.x; rA.y = oA.y + rA.y; rA.z = oA.z + rA.z;
      rA.w = oA.w + rA.w;
      rB.x = oB.x + rB.x; rB.y = oB.y + rB.y; rB.z = oB.z + rB.z;
      rC.x = oC.x + rC.x; rC.y = oC.y + rC.y; rC.z = oC.z + rC.z;
    }
  }

#pragma unroll
  for (int delta = WARP_SIZE / 2; delta >= 1; delta >>= 1) {
    rA.x += __shfl_down_sync(0xffffffffu, rA.x, delta);
    rA.y += __shfl_down_sync(0xffffffffu, rA.y, delta);
    rA.z += __shfl_down_sync(0xffffffffu, rA.z, delta);
    rA.w += __shfl_down_sync(0xffffffffu, rA.w, delta);
    rB.x += __shfl_down_sync(0xffffffffu, rB.x, delta);
    rB.y += __shfl_down_sync(0xffffffffu, rB.y, delta);
    rB.z += __shfl_down_sync(0xffffffffu, rB.z, delta);
    rC.x += __shfl_down_sync(0xffffffffu, rC.x, delta);
    rC.y += __shfl_down_sync(0xffffffffu, rC.y, delta);
    rC.z += __shfl_down_sync(0xffffffffu, rC.z, delta);
  }

  if (position == 0) {
    const int myPoint = blockIdx.y * points + blockIdx.x;
    out_partial_density_a[myPoint] = rA.w;
    out_dxyz_a[myPoint] =
        vec_type<scalar_type, 4>(rA.x, rA.y, rA.z, scalar_type(0.0f));
    out_dd1_a[myPoint] =
        vec_type<scalar_type, 4>(rB.x, rB.y, rB.z, scalar_type(0.0f));
    out_dd2_a[myPoint] =
        vec_type<scalar_type, 4>(rC.x, rC.y, rC.z, scalar_type(0.0f));
  } else if (position == WARP_SIZE) {
    const int myPoint = blockIdx.y * points + blockIdx.x;
    out_partial_density_b[myPoint] = rA.w;
    out_dxyz_b[myPoint] =
        vec_type<scalar_type, 4>(rA.x, rA.y, rA.z, scalar_type(0.0f));
    out_dd1_b[myPoint] =
        vec_type<scalar_type, 4>(rB.x, rB.y, rB.z, scalar_type(0.0f));
    out_dd2_b[myPoint] =
        vec_type<scalar_type, 4>(rC.x, rC.y, rC.z, scalar_type(0.0f));
  }
}

// Warp-per-point symmetric open-shell density kernel for small groups
// (m <= WARP_SIZE).
//
// Key algorithmic & architectural improvements over the 64-thread kernel:
//  1. 1 warp per point (DENSITY_OPEN_WARPS_PER_BLOCK points/block): eliminates
//     all dead warps and all CTA __syncthreads() (single-warp __syncwarp only).
//  2. Exploits symmetry of S_ij = S_ji (true symmetric density matrix, with
//     off-diagonal 2*P_ij halved in gpu_gather_rdm_open_vec2):
//       V_i   = sum_j S_ij F_j
//       G_i   = sum_j S_ij grad(F_j)
//       rho   = sum_i F_i * V_i
//       dxyz  = 2 * sum_i grad(F_i) * V_i
//       dd1   = 2 * sum_i (grad(F_i) * G_i + hess1(F_i) * V_i)
//       dd2   = 2 * sum_i (grad_xxy(F_i) * G_yzz_i + hess2(F_i) * V_i)
//     This COMPLETELY eliminates the O(m^2) Hessian contractions (ww1, ww2):
//     - Inner loop drops from 3 LDS.128 -> 1 LDS.128 per j (3x less MIO/LSU!).
//     - Inner loop drops from 20 FMAs -> 8 FMAs per j (2.5x fewer FLOPs!).
//     - Shared memory drops 3x (2 KB/block for 4 warps -> 100% occ on SM 6.0+).
//     - Live accumulators drop from 20 -> 8 floats -> ~40 regs (100% occ!).
//     - Unbranched full j = 0..m-1 loop: zero triangular warp divergence.
//  3. Reads fused (alpha, beta) S_ab[j * WARP_SIZE + lane] as a single
//     coalesced LDG.64 (float2) / LDG.128 (double2) from L1 cache.
#define DENSITY_OPEN_WARPS_PER_BLOCK 4
template <class scalar_type, bool lda>
__launch_bounds__(DENSITY_OPEN_WARPS_PER_BLOCK * WARP_SIZE, 12)
__global__ void gpu_compute_density_opened_warp(
    const vec_type<scalar_type, 2>* __restrict__ rdm_ab, uint points,
    const scalar_type* __restrict__ function_values,
    const vec_type<scalar_type, 4>* __restrict__ gradient_values,
    const vec_type<scalar_type, 4>* __restrict__ hessian_values, uint m,
    scalar_type* __restrict__ out_partial_density_a,
    vec_type<scalar_type, 4>* __restrict__ out_dxyz_a,
    vec_type<scalar_type, 4>* __restrict__ out_dd1_a,
    vec_type<scalar_type, 4>* __restrict__ out_dd2_a,
    scalar_type* __restrict__ out_partial_density_b,
    vec_type<scalar_type, 4>* __restrict__ out_dxyz_b,
    vec_type<scalar_type, 4>* __restrict__ out_dd1_b,
    vec_type<scalar_type, 4>* __restrict__ out_dd2_b) {
  const uint warp_id = threadIdx.x >> 5;
  const uint lane = threadIdx.x & (WARP_SIZE - 1);
  const uint point = blockIdx.x * DENSITY_OPEN_WARPS_PER_BLOCK + warp_id;
  if (point >= points) return;

  __shared__ scalar_type fj_sh[DENSITY_OPEN_WARPS_PER_BLOCK][WARP_SIZE];
  __shared__ vec_type<scalar_type, 4> fgj_sh[DENSITY_OPEN_WARPS_PER_BLOCK][WARP_SIZE];

  const bool valid_lane = (lane < m);
  const size_t base = (size_t)m * point;
  if (valid_lane) {
    if (lda) {
      fj_sh[warp_id][lane] = function_values[base + lane];
    } else {
      vec_type<scalar_type, 4> fgj4 = gradient_values[base + lane];
      fgj4.w = function_values[base + lane];
      fgj_sh[warp_id][lane] = fgj4;
    }
  }
  __syncwarp();

  scalar_type partial_density_a(0.0f);
  scalar_type partial_density_b(0.0f);
  vec_type<scalar_type, 3> dxyz_a(0.0f, 0.0f, 0.0f);
  vec_type<scalar_type, 3> dd1_a(0.0f, 0.0f, 0.0f);
  vec_type<scalar_type, 3> dd2_a(0.0f, 0.0f, 0.0f);
  vec_type<scalar_type, 3> dxyz_b(0.0f, 0.0f, 0.0f);
  vec_type<scalar_type, 3> dd1_b(0.0f, 0.0f, 0.0f);
  vec_type<scalar_type, 3> dd2_b(0.0f, 0.0f, 0.0f);

  if (valid_lane) {
    scalar_type V_a = 0.0f;
    scalar_type V_b = 0.0f;
    vec_type<scalar_type, 3> G_a(0.0f, 0.0f, 0.0f);
    vec_type<scalar_type, 3> G_b(0.0f, 0.0f, 0.0f);

    const int m_int = (int)m;
    for (int j = 0; j < m_int; j++) {
      // Symmetric S_ab: row = j (uniform across warp), col = lane
      // (contiguous across warp -> 1 coalesced L1 cache line per j).
      const vec_type<scalar_type, 2> s = rdm_ab[j * WARP_SIZE + lane];
      const scalar_type sa = s.x;
      const scalar_type sb = s.y;
      if (lda) {
        const scalar_type fjreg = fj_sh[warp_id][j];
        V_a += sa * fjreg;
        V_b += sb * fjreg;
      } else {
        const vec_type<scalar_type, 4> fgj4 = fgj_sh[warp_id][j];
        V_a += sa * fgj4.w;
        V_b += sb * fgj4.w;
        G_a.x += sa * fgj4.x;
        G_a.y += sa * fgj4.y;
        G_a.z += sa * fgj4.z;
        G_b.x += sb * fgj4.x;
        G_b.y += sb * fgj4.y;
        G_b.z += sb * fgj4.z;
      }
    }

    if (lda) {
      const scalar_type Fi = fj_sh[warp_id][lane];
      partial_density_a = Fi * V_a;
      partial_density_b = Fi * V_b;
    } else {
      // Reuse F/grad F from shared memory; load Hessian ONCE per lane here.
      const vec_type<scalar_type, 4> fgi4 = fgj_sh[warp_id][lane];
      const vec_type<scalar_type, 4> fhi14 = hessian_values[base * 2 + (2 * lane + 0)];
      const vec_type<scalar_type, 4> fhi24 = hessian_values[base * 2 + (2 * lane + 1)];
      const scalar_type Fi = fgi4.w;
      const vec_type<scalar_type, 3> Fgi(fgi4.x, fgi4.y, fgi4.z);
      const vec_type<scalar_type, 3> Fhi1(fhi14.x, fhi14.y, fhi14.z);
      const vec_type<scalar_type, 3> Fhi2(fhi24.x, fhi24.y, fhi24.z);

      partial_density_a = Fi * V_a;
      partial_density_b = Fi * V_b;

      // Factor of 2 applied once on lane 0 after the warp reduction.
      dxyz_a = Fgi * V_a;
      dxyz_b = Fgi * V_b;

      dd1_a = Fgi * G_a + Fhi1 * V_a;
      dd1_b = Fgi * G_b + Fhi1 * V_b;

      dd2_a.x = Fgi.x * G_a.y + Fhi2.x * V_a;
      dd2_a.y = Fgi.x * G_a.z + Fhi2.y * V_a;
      dd2_a.z = Fgi.y * G_a.z + Fhi2.z * V_a;

      dd2_b.x = Fgi.x * G_b.y + Fhi2.x * V_b;
      dd2_b.y = Fgi.x * G_b.z + Fhi2.y * V_b;
      dd2_b.z = Fgi.y * G_b.z + Fhi2.z * V_b;
    }
  }

  // 8-way butterfly reduce-scatter across the 32 lanes of the warp.
  // Replaces 100 sequential __shfl_down_sync MIO ops (20 floats x 5 steps)
  // with 25 ops (10 + 6 + 3 + 3 + 3), cutting MIO queue stalls by ~4x and
  // letting 8 distinct lanes issue the 8 global stores concurrently.
  if (lda) {
    const bool is_alpha = (lane < 16);
    scalar_type v = (is_alpha ? partial_density_a : partial_density_b) +
                    __shfl_xor_sync(0xffffffffu,
                                    is_alpha ? partial_density_b : partial_density_a,
                                    16);
#pragma unroll
    for (int delta = 8; delta >= 1; delta >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, delta);
    }
    if (lane == 0) {
      out_partial_density_a[point] = v;
      out_dxyz_a[point] = vec_type<scalar_type, 4>(0.0f, 0.0f, 0.0f, 0.0f);
      out_dd1_a[point]  = vec_type<scalar_type, 4>(0.0f, 0.0f, 0.0f, 0.0f);
      out_dd2_a[point]  = vec_type<scalar_type, 4>(0.0f, 0.0f, 0.0f, 0.0f);
    } else if (lane == 16) {
      out_partial_density_b[point] = v;
      out_dxyz_b[point] = vec_type<scalar_type, 4>(0.0f, 0.0f, 0.0f, 0.0f);
      out_dd1_b[point]  = vec_type<scalar_type, 4>(0.0f, 0.0f, 0.0f, 0.0f);
      out_dd2_b[point]  = vec_type<scalar_type, 4>(0.0f, 0.0f, 0.0f, 0.0f);
    }
  } else {
    // Step 1 (delta=16, 10 SHFLs): lanes 0..15 own alpha, lanes 16..31 own beta.
    const bool is_alpha = (lane < 16);
    const scalar_type s_dx  = (is_alpha ? dxyz_a.x : dxyz_b.x) +
                              __shfl_xor_sync(0xffffffffu, is_alpha ? dxyz_b.x : dxyz_a.x, 16);
    const scalar_type s_dy  = (is_alpha ? dxyz_a.y : dxyz_b.y) +
                              __shfl_xor_sync(0xffffffffu, is_alpha ? dxyz_b.y : dxyz_a.y, 16);
    const scalar_type s_dz  = (is_alpha ? dxyz_a.z : dxyz_b.z) +
                              __shfl_xor_sync(0xffffffffu, is_alpha ? dxyz_b.z : dxyz_a.z, 16);
    const scalar_type s_pd  = (is_alpha ? partial_density_a : partial_density_b) +
                              __shfl_xor_sync(0xffffffffu, is_alpha ? partial_density_b : partial_density_a, 16);
    const scalar_type s_h1x = (is_alpha ? dd1_a.x : dd1_b.x) +
                              __shfl_xor_sync(0xffffffffu, is_alpha ? dd1_b.x : dd1_a.x, 16);
    const scalar_type s_h1y = (is_alpha ? dd1_a.y : dd1_b.y) +
                              __shfl_xor_sync(0xffffffffu, is_alpha ? dd1_b.y : dd1_a.y, 16);
    const scalar_type s_h1z = (is_alpha ? dd1_a.z : dd1_b.z) +
                              __shfl_xor_sync(0xffffffffu, is_alpha ? dd1_b.z : dd1_a.z, 16);
    const scalar_type s_h2x = (is_alpha ? dd2_a.x : dd2_b.x) +
                              __shfl_xor_sync(0xffffffffu, is_alpha ? dd2_b.x : dd2_a.x, 16);
    const scalar_type s_h2y = (is_alpha ? dd2_a.y : dd2_b.y) +
                              __shfl_xor_sync(0xffffffffu, is_alpha ? dd2_b.y : dd2_a.y, 16);
    const scalar_type s_h2z = (is_alpha ? dd2_a.z : dd2_b.z) +
                              __shfl_xor_sync(0xffffffffu, is_alpha ? dd2_b.z : dd2_a.z, 16);

    // Step 2 (delta=8, 6 SHFLs):
    //   lo8 (lanes 0..7, 16..23)  -> (dxyz.xyz, pd)
    //   hi8 (lanes 8..15, 24..31) -> (dd1.xyz, dd2.xyz)
    const bool is_lo8 = ((lane & 8) == 0);
    const scalar_type q0 = (is_lo8 ? s_dx : s_h1x) +
                           __shfl_xor_sync(0xffffffffu, is_lo8 ? s_h1x : s_dx, 8);
    const scalar_type q1 = (is_lo8 ? s_dy : s_h1y) +
                           __shfl_xor_sync(0xffffffffu, is_lo8 ? s_h1y : s_dy, 8);
    const scalar_type q2 = (is_lo8 ? s_dz : s_h1z) +
                           __shfl_xor_sync(0xffffffffu, is_lo8 ? s_h1z : s_dz, 8);
    const scalar_type q3 = (is_lo8 ? s_pd : s_h2x) +
                           __shfl_xor_sync(0xffffffffu, is_lo8 ? s_h2x : s_pd, 8);
    const scalar_type q4 = (is_lo8 ? scalar_type(0.0f) : s_h2y) +
                           __shfl_xor_sync(0xffffffffu, is_lo8 ? s_h2y : scalar_type(0.0f), 8);
    const scalar_type q5 = (is_lo8 ? scalar_type(0.0f) : s_h2z) +
                           __shfl_xor_sync(0xffffffffu, is_lo8 ? s_h2z : scalar_type(0.0f), 8);

    // Step 3 (delta=4, 3 SHFLs): split into 8 groups of 4 lanes, <=3 floats each.
    const bool is_lo4 = ((lane & 4) == 0);
    scalar_type v0 = (is_lo4 ? q0 : q3) +
                     __shfl_xor_sync(0xffffffffu, is_lo4 ? q3 : q0, 4);
    scalar_type v1 = (is_lo4 ? q1 : q4) +
                     __shfl_xor_sync(0xffffffffu, is_lo4 ? q4 : q1, 4);
    scalar_type v2 = (is_lo4 ? q2 : q5) +
                     __shfl_xor_sync(0xffffffffu, is_lo4 ? q5 : q2, 4);

    // Steps 4 & 5 (delta=2, 1; 6 SHFLs total): finish all 8 groups concurrently.
    v0 += __shfl_down_sync(0xffffffffu, v0, 2);
    v1 += __shfl_down_sync(0xffffffffu, v1, 2);
    v2 += __shfl_down_sync(0xffffffffu, v2, 2);
    v0 += __shfl_down_sync(0xffffffffu, v0, 1);
    v1 += __shfl_down_sync(0xffffffffu, v1, 1);
    v2 += __shfl_down_sync(0xffffffffu, v2, 1);

    const scalar_type two = (scalar_type)2.0;
    if ((lane & 3) == 0) {
      switch (lane >> 2) {
        case 0:
          out_dxyz_a[point] = vec_type<scalar_type, 4>(two * v0, two * v1, two * v2, scalar_type(0.0f));
          break;
        case 1:
          out_partial_density_a[point] = v0;
          break;
        case 2:
          out_dd1_a[point] = vec_type<scalar_type, 4>(two * v0, two * v1, two * v2, scalar_type(0.0f));
          break;
        case 3:
          out_dd2_a[point] = vec_type<scalar_type, 4>(two * v0, two * v1, two * v2, scalar_type(0.0f));
          break;
        case 4:
          out_dxyz_b[point] = vec_type<scalar_type, 4>(two * v0, two * v1, two * v2, scalar_type(0.0f));
          break;
        case 5:
          out_partial_density_b[point] = v0;
          break;
        case 6:
          out_dd1_b[point] = vec_type<scalar_type, 4>(two * v0, two * v1, two * v2, scalar_type(0.0f));
          break;
        case 7:
          out_dd2_b[point] = vec_type<scalar_type, 4>(two * v0, two * v1, two * v2, scalar_type(0.0f));
          break;
      }
    }
  }
}

// Packs function_values[i * lda_p + p] into the unused .w lane of
// gradient_values[i * lda_p + p] once in compute_functions(). This makes
// gradient_values directly usable as the column-major (4*points x group_m)
// matrix B = [gx, gy, gz, F] for the cuBLAS GEMM open-shell density path with
// zero extra memory and zero transpose kernels.
template <class scalar_type>
__global__ void gpu_pack_f_into_grad_w(
    vec_type<scalar_type, 4>* __restrict__ gradient_values,
    const scalar_type* __restrict__ function_values,
    size_t total_elems) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < total_elems) {
    gradient_values[idx].w = function_values[idx];
  }
}

// Coalesced O(M * P) contraction epilogue for the cuBLAS GEMM open-shell
// density path (group_m > WARP_SIZE, !compute_forces, GGA).
//
// cuBLAS computes C = B * [S_a | S_b] for a chunk of `chunk_pts` points
// starting at `p_start`:
//   - B (gradient_values) has column-major shape (4*points x group_m) with
//     vec4 elements {gx, gy, gz, F}(p, i) at index [i * lda_p + p].
//   - C_a (columns [0..group_m)) has vec4 elements {G_ax, G_ay, G_az, V_a}
//     at index [i * ldc_pts + t], where t = p - p_start.
//   - C_b (columns [group_m..2*group_m)) has vec4 elements {G_bx, G_by, G_bz, V_b}
//     at index [(group_m + i) * ldc_pts + t].
//   - hessian_values is kept un-transposed: h1 at [(2*i+0)*lda_p + p],
//     h2 at [(2*i+1)*lda_p + p].
//
// Every load across a warp of 32 consecutive points is a 100% coalesced
// LDG.128. When `split_m > 1`, blockIdx.y splits the basis loop [0..m) into
// `split_m` disjoint slices writing to rows [0..split_m) of the output arrays,
// which gpu_accumulate_point_open sums for free with zero atomics and full SM
// saturation even for small point chunks.
template <class scalar_type>
__global__ void gpu_contract_density_opened_gemm(
    const vec_type<scalar_type, 4>* __restrict__ grad_f,
    const vec_type<scalar_type, 4>* __restrict__ hessian_untransposed,
    const vec_type<scalar_type, 4>* __restrict__ gemm_c,
    uint points, uint p_start, uint chunk_pts, uint lda_p, uint ldc_pts,
    uint m, uint split_m,
    scalar_type* __restrict__ out_partial_density_a,
    vec_type<scalar_type, 4>* __restrict__ out_dxyz_a,
    vec_type<scalar_type, 4>* __restrict__ out_dd1_a,
    vec_type<scalar_type, 4>* __restrict__ out_dd2_a,
    scalar_type* __restrict__ out_partial_density_b,
    vec_type<scalar_type, 4>* __restrict__ out_dxyz_b,
    vec_type<scalar_type, 4>* __restrict__ out_dd1_b,
    vec_type<scalar_type, 4>* __restrict__ out_dd2_b) {
  const uint t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= chunk_pts) return;
  const uint p = p_start + t;
  const uint by = blockIdx.y;

  const uint slice = (m + split_m - 1u) / split_m;
  const uint i_begin = by * slice;
  uint i_end = i_begin + slice;
  if (i_end > m) i_end = m;

  scalar_type rho_a(0.0f), rho_b(0.0f);
  vec_type<scalar_type, 3> dxyz_a(0.0f, 0.0f, 0.0f), dxyz_b(0.0f, 0.0f, 0.0f);
  vec_type<scalar_type, 3> dd1_a(0.0f, 0.0f, 0.0f), dd1_b(0.0f, 0.0f, 0.0f);
  vec_type<scalar_type, 3> dd2_a(0.0f, 0.0f, 0.0f), dd2_b(0.0f, 0.0f, 0.0f);

  const vec_type<scalar_type, 4>* __restrict__ c_a = gemm_c;
  const vec_type<scalar_type, 4>* __restrict__ c_b = gemm_c + (size_t)m * ldc_pts;

  for (uint i = i_begin; i < i_end; ++i) {
    const size_t idx_p = (size_t)i * lda_p + p;
    const size_t idx_c = (size_t)i * ldc_pts + t;
    const vec_type<scalar_type, 4> g4 = grad_f[idx_p];
    const vec_type<scalar_type, 4> ca = c_a[idx_c];
    const vec_type<scalar_type, 4> cb = c_b[idx_c];
    const vec_type<scalar_type, 4> h1 =
        hessian_untransposed[(size_t)(2u * i + 0u) * lda_p + p];
    const vec_type<scalar_type, 4> h2 =
        hessian_untransposed[(size_t)(2u * i + 1u) * lda_p + p];

    rho_a += g4.w * ca.w;
    rho_b += g4.w * cb.w;

    dxyz_a.x += g4.x * ca.w;
    dxyz_a.y += g4.y * ca.w;
    dxyz_a.z += g4.z * ca.w;
    dxyz_b.x += g4.x * cb.w;
    dxyz_b.y += g4.y * cb.w;
    dxyz_b.z += g4.z * cb.w;

    dd1_a.x += g4.x * ca.x + h1.x * ca.w;
    dd1_a.y += g4.y * ca.y + h1.y * ca.w;
    dd1_a.z += g4.z * ca.z + h1.z * ca.w;
    dd1_b.x += g4.x * cb.x + h1.x * cb.w;
    dd1_b.y += g4.y * cb.y + h1.y * cb.w;
    dd1_b.z += g4.z * cb.z + h1.z * cb.w;

    dd2_a.x += g4.x * ca.y + h2.x * ca.w;
    dd2_a.y += g4.x * ca.z + h2.y * ca.w;
    dd2_a.z += g4.y * ca.z + h2.z * ca.w;
    dd2_b.x += g4.x * cb.y + h2.x * cb.w;
    dd2_b.y += g4.x * cb.z + h2.y * cb.w;
    dd2_b.z += g4.y * cb.z + h2.z * cb.w;
  }

  const scalar_type two = (scalar_type)2.0;
  const size_t myPoint = (size_t)by * points + p;
  out_partial_density_a[myPoint] = rho_a;
  out_partial_density_b[myPoint] = rho_b;
  out_dxyz_a[myPoint] =
      vec_type<scalar_type, 4>(two * dxyz_a.x, two * dxyz_a.y, two * dxyz_a.z,
                               scalar_type(0.0f));
  out_dd1_a[myPoint] =
      vec_type<scalar_type, 4>(two * dd1_a.x, two * dd1_a.y, two * dd1_a.z,
                               scalar_type(0.0f));
  out_dd2_a[myPoint] =
      vec_type<scalar_type, 4>(two * dd2_a.x, two * dd2_a.y, two * dd2_a.z,
                               scalar_type(0.0f));
  out_dxyz_b[myPoint] =
      vec_type<scalar_type, 4>(two * dxyz_b.x, two * dxyz_b.y, two * dxyz_b.z,
                               scalar_type(0.0f));
  out_dd1_b[myPoint] =
      vec_type<scalar_type, 4>(two * dd1_b.x, two * dd1_b.y, two * dd1_b.z,
                               scalar_type(0.0f));
  out_dd2_b[myPoint] =
      vec_type<scalar_type, 4>(two * dd2_b.x, two * dd2_b.y, two * dd2_b.z,
                               scalar_type(0.0f));
}
