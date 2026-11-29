#define WIDTH 4

// Block-wide FP64 energy reduction across DENSITY_ACCUM_BLOCK_SIZE (128)
// threads into a single global device accumulator. Eliminates per-group
// per-point energy_gpu allocations, D2H array copies, and host sync stalls.
// Every thread in the block MUST execute this call (invalid tail threads pass
// pt_e = 0.0) so warp shuffles and __syncthreads() remain convergent.
static __forceinline__ __device__ void reduce_and_add_block_energy(
    double pt_e, double* __restrict__ global_energy_out) {
  static_assert(DENSITY_ACCUM_BLOCK_SIZE == 128,
                "energy block reduction assumes 4 warps of 32 threads");
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    pt_e += __shfl_down_sync(0xffffffffu, pt_e, offset);
  }
  __shared__ double warp_sums[4];
  const uint lane = threadIdx.x & 31u;
  const uint warp = threadIdx.x >> 5;
  if (lane == 0u) {
    warp_sums[warp] = pt_e;
  }
  __syncthreads();
  if (threadIdx.x == 0u) {
    const double block_e =
        (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
    atomicAdd(global_energy_out, block_e);
  }
}

// OPEN SHELL CASE
template <class scalar_type, bool compute_energy, bool compute_factor, bool lda>
__global__ void gpu_accumulate_point_open(
    double* __restrict__ const global_energy_out,
    scalar_type* __restrict__ const factor_a,
    scalar_type* __restrict__ const factor_b,
    const scalar_type* __restrict__ const point_weights,
    uint points, int block_height,
    const scalar_type* __restrict__ partial_density_a,
    const vec_type<scalar_type, WIDTH>* __restrict__ dxyz_a,
    const vec_type<scalar_type, WIDTH>* __restrict__ dd1_a,
    const vec_type<scalar_type, WIDTH>* __restrict__ dd2_a,
    const scalar_type* __restrict__ partial_density_b,
    const vec_type<scalar_type, WIDTH>* __restrict__ dxyz_b,
    const vec_type<scalar_type, WIDTH>* __restrict__ dd1_b,
    const vec_type<scalar_type, WIDTH>* __restrict__ dd2_b, double fexc) {
  const uint point = blockIdx.x * DENSITY_ACCUM_BLOCK_SIZE + threadIdx.x;
  const bool valid_thread = (point < points);
  double pt_e = 0.0;

  if (valid_thread) {
    const scalar_type point_weight = point_weights[point];
    scalar_type exc_corr, v_a, v_b, exc, corr, corr1, corr2;
    exc_corr = v_a = v_b = exc = corr = corr1 = corr2 = 0.0f;

    scalar_type _partial_density_a(0.0f), _partial_density_b(0.0f);
    vec_type<scalar_type, WIDTH> _dxyz_a, _dd1_a, _dd2_a, _dxyz_b, _dd1_b, _dd2_b;
    _dxyz_a = _dd1_a = _dd2_a = _dxyz_b = _dd1_b = _dd2_b =
        vec_type<scalar_type, WIDTH>(0.0f, 0.0f, 0.0f, 0.0f);

    for (int j = 0; j < block_height; j++) {
      const int this_row = j * points + point;
      _partial_density_a += partial_density_a[this_row];
      _partial_density_b += partial_density_b[this_row];
      _dxyz_a += dxyz_a[this_row];
      _dxyz_b += dxyz_b[this_row];
      _dd1_a += dd1_a[this_row];
      _dd1_b += dd1_b[this_row];
      _dd2_a += dd2_a[this_row];
      _dd2_b += dd2_b[this_row];
    }
    calc_ggaOS<scalar_type, WIDTH>(
        _partial_density_a, _partial_density_b, _dxyz_a, _dxyz_b, _dd1_a, _dd1_b,
        _dd2_a, _dd2_b, exc_corr, exc, corr, corr1, corr2, v_a, v_b, 9, fexc);

    if (compute_energy) {
      pt_e = (double)(((_partial_density_a + _partial_density_b) * point_weight) *
                      exc_corr);
    }

    if (compute_factor) {
      factor_a[point] = point_weight * v_a;
      factor_b[point] = point_weight * v_b;
    }
  }

  if (compute_energy) {
    reduce_and_add_block_energy(pt_e, global_energy_out);
  }
}

template <class scalar_type, bool compute_energy, bool compute_factor, bool lda>
__global__ void gpu_accumulate_point(
    double* __restrict__ const global_energy_out, scalar_type* const factor,
    const scalar_type* const point_weights, uint points, int block_height,
    scalar_type* partial_density, vec_type<scalar_type, WIDTH>* dxyz,
    vec_type<scalar_type, WIDTH>* dd1, vec_type<scalar_type, WIDTH>* dd2,
    double fexc) {
  const uint point = blockIdx.x * DENSITY_ACCUM_BLOCK_SIZE + threadIdx.x;
  const bool valid_thread = (point < points);
  double pt_e = 0.0;

  if (valid_thread) {
    const scalar_type point_weight = point_weights[point];
    scalar_type y2a, exc_corr, exc_c, exc_x;
    scalar_type _partial_density(0.0f);
    vec_type<scalar_type, WIDTH> _dxyz, _dd1, _dd2;
    _dxyz = _dd1 = _dd2 = vec_type<scalar_type, WIDTH>(0.0f, 0.0f, 0.0f, 0.0f);

    for (int j = 0; j < block_height; j++) {
      const int this_row = j * points + point;

      _partial_density += partial_density[this_row];
      _dxyz += dxyz[this_row];
      _dd1 += dd1[this_row];
      _dd2 += dd2[this_row];
    }

    calc_ggaCS_in<scalar_type, 4>(_partial_density, _dxyz, _dd1, _dd2, exc_x,
                                  exc_c, y2a, 9, fexc);

    if (compute_energy) {
      exc_corr = exc_x + exc_c;
      pt_e = (double)((_partial_density * point_weight) * exc_corr);
    }

    if (compute_factor) {
      factor[point] = point_weight * y2a;
    }
  }

  if (compute_energy) {
    reduce_and_add_block_energy(pt_e, global_energy_out);
  }
}
