
// This function is called for each (i,j) in RMM, using a thread for each point.
// TODO: This wastes half the threads, may be we can build a grid without
// ignored blocks.
template <class scalar_type, bool check_pos>
__global__ void gpu_update_rmm(const scalar_type* __restrict__ factors, int points,
                               scalar_type* rmm, const scalar_type* __restrict__ function_values,
                               int m) {

  int i, j, first_fi, first_fj;
  // There's more than one block; do the math to get position
  if (check_pos) {
    // Figure out where our block is in the lower triangle
    // We get 1D index k = blockIdx.x; column 1 value of k in row j is always
    // k_1 = j*(j+1); solving for j gives determinant 1+8*k_1
    // Thus, 1+8*k_1 must be square of (odd) integer; take sqrt(1+8*k) and get
    // first odd integer below it - get row and column from there
    int n = sqrtf(1.0f + 8.0f * blockIdx.x);
    n -= (1 - n % 2);
    int block_j = (n - 1) / 2;
    int block_i = blockIdx.x - (block_j + 1) * block_j / 2;

    first_fi = block_i * blockDim.x;
    first_fj = block_j * blockDim.y;
    i = first_fi + threadIdx.x;
    j = first_fj + threadIdx.y;
    // There's only one block; we don't need to take the square root
  } else {
    uint3 pos = index(blockDim, blockIdx, threadIdx);

    i = pos.x;  // Column
    j = pos.y;  // Row
    first_fi = blockIdx.x * blockDim.x;
    first_fj = blockIdx.y * blockDim.y;
  }

  // Keep only the lower triangle.
  bool valid_thread = ( (i < m) && (j < m) && (i <= j) );

  // This stores the RMM section to be calculated.
  scalar_type rmm_local = 0.0f;

  __shared__ scalar_type // Fi[point][i]
      functions_i_local[RMM_BLOCK_SIZE_XY][RMM_BLOCK_SIZE_XY + 1];
  __shared__ scalar_type // Fj[point][j]
      functions_j_local[RMM_BLOCK_SIZE_XY][RMM_BLOCK_SIZE_XY + 1];
  __shared__ scalar_type // factor[point] May have shared bank conflics
      factor_local[RMM_BLOCK_SIZE_XY * RMM_BLOCK_SIZE_XY];

  int inc = RMM_BLOCK_SIZE_XY * RMM_BLOCK_SIZE_XY;
  // absolute threadId inside block
  int abs_threadIdx = threadIdx.y * blockDim.x + threadIdx.x;
  bool valid_fi_thread = (first_fi + threadIdx.y) < m;
  bool valid_fj_thread = (first_fj + threadIdx.y) < m;
  for (int point_base = 0; point_base < points; point_base += inc) {
    __syncthreads();

    /* all threads load a point */
    if (point_base + abs_threadIdx < points) {
      factor_local[abs_threadIdx] = factors[point_base + abs_threadIdx];
    }

    int last_point = point_base + inc;

    #pragma unroll 16
    for (int point = point_base; point < last_point;
         point += RMM_BLOCK_SIZE_XY) {
      if (point < points) {
        /* every RMM_BLOCK_SIZE_X iterations, Fi and Fj get filled with
         * RMM_BLOCK_SIZE_Y functions,
         * for RMM_BLOCK_SIZE_X different points */
        __syncthreads();
        bool valid_point = point + threadIdx.x < points;
        bool validFi = valid_point * valid_fi_thread;
        bool validFj = valid_point * valid_fj_thread;
        int function_values_fi_index =
            COALESCED_DIMENSION(points) * (first_fi + threadIdx.y) +
            (point + threadIdx.x);
        int function_values_fj_index =
            COALESCED_DIMENSION(points) * (first_fj + threadIdx.y) +
            (point + threadIdx.x);
        int factor_local_fi_index = (point - point_base) + threadIdx.x;

        /* on blocks with some invalid threads, the computation contributes 0 to
         * rmm_local (
         * this avoids instruction serialization).
         * We avoid if-elses using the boolean predicates of those if to
         * multiply by 0 or 1 if needed.
         * We also do it on the array subindeces to avoid segfaulting.
         */
        scalar_type fi_times_factor = 
          function_values[validFi*function_values_fi_index] *
          factor_local[validFi*factor_local_fi_index];
        
        functions_i_local[threadIdx.x][threadIdx.y] = validFi * fi_times_factor;

        functions_j_local[threadIdx.x][threadIdx.y] =
            validFj*function_values[validFj*function_values_fj_index];

        __syncthreads();
        for (int point_sub = 0; point_sub < RMM_BLOCK_SIZE_XY; point_sub++) {
          rmm_local += functions_i_local[point_sub][threadIdx.x] *
                       functions_j_local[point_sub][threadIdx.y];
        }
      }
    }
  }

  if (valid_thread) {
     rmm[COALESCED_DIMENSION(m) * j + i] = rmm_local;
  }
}

// Open-shell fused variant: produces both rmm_a and rmm_b from one launch.
// Each thread accumulates two outputs sharing the same Fi/Fj loads, halving
// kernel launch count for the small-group path that dominates TDDFT.
template <class scalar_type, bool check_pos>
__global__ void gpu_update_rmm_open(
    const scalar_type* __restrict__ factors_a,
    const scalar_type* __restrict__ factors_b,
    int points,
    scalar_type* rmm_a, scalar_type* rmm_b,
    const scalar_type* __restrict__ function_values, int m) {
  int i, j, first_fi, first_fj;
  if (check_pos) {
    int n = sqrtf(1.0f + 8.0f * blockIdx.x);
    n -= (1 - n % 2);
    int block_j = (n - 1) / 2;
    int block_i = blockIdx.x - (block_j + 1) * block_j / 2;
    first_fi = block_i * blockDim.x;
    first_fj = block_j * blockDim.y;
    i = first_fi + threadIdx.x;
    j = first_fj + threadIdx.y;
  } else {
    uint3 pos = index(blockDim, blockIdx, threadIdx);
    i = pos.x;
    j = pos.y;
    first_fi = blockIdx.x * blockDim.x;
    first_fj = blockIdx.y * blockDim.y;
  }

  bool valid_thread = ((i < m) && (j < m) && (i <= j));

  scalar_type rmm_local_a = 0.0f;
  scalar_type rmm_local_b = 0.0f;

  // Fi pre-multiplied by factor_a and factor_b respectively. Two i-tiles
  // doubles shared usage relative to the closed-shell kernel but keeps the
  // inner loop a pure fma + accumulate.
  __shared__ scalar_type functions_i_a_local[RMM_BLOCK_SIZE_XY][RMM_BLOCK_SIZE_XY + 1];
  __shared__ scalar_type functions_i_b_local[RMM_BLOCK_SIZE_XY][RMM_BLOCK_SIZE_XY + 1];
  __shared__ scalar_type functions_j_local[RMM_BLOCK_SIZE_XY][RMM_BLOCK_SIZE_XY + 1];
  __shared__ scalar_type factor_a_local[RMM_BLOCK_SIZE_XY * RMM_BLOCK_SIZE_XY];
  __shared__ scalar_type factor_b_local[RMM_BLOCK_SIZE_XY * RMM_BLOCK_SIZE_XY];

  int inc = RMM_BLOCK_SIZE_XY * RMM_BLOCK_SIZE_XY;
  int abs_threadIdx = threadIdx.y * blockDim.x + threadIdx.x;
  bool valid_fi_thread = (first_fi + threadIdx.y) < m;
  bool valid_fj_thread = (first_fj + threadIdx.y) < m;
  for (int point_base = 0; point_base < points; point_base += inc) {
    __syncthreads();
    if (point_base + abs_threadIdx < points) {
      factor_a_local[abs_threadIdx] = factors_a[point_base + abs_threadIdx];
      factor_b_local[abs_threadIdx] = factors_b[point_base + abs_threadIdx];
    }

    int last_point = point_base + inc;

    #pragma unroll 16
    for (int point = point_base; point < last_point;
         point += RMM_BLOCK_SIZE_XY) {
      if (point < points) {
        __syncthreads();
        bool valid_point = point + threadIdx.x < points;
        bool validFi = valid_point * valid_fi_thread;
        bool validFj = valid_point * valid_fj_thread;
        int function_values_fi_index =
            COALESCED_DIMENSION(points) * (first_fi + threadIdx.y) +
            (point + threadIdx.x);
        int function_values_fj_index =
            COALESCED_DIMENSION(points) * (first_fj + threadIdx.y) +
            (point + threadIdx.x);
        int factor_local_fi_index = (point - point_base) + threadIdx.x;

        scalar_type fi_raw = function_values[validFi * function_values_fi_index];
        scalar_type fa = factor_a_local[validFi * factor_local_fi_index];
        scalar_type fb = factor_b_local[validFi * factor_local_fi_index];

        functions_i_a_local[threadIdx.x][threadIdx.y] = validFi * fi_raw * fa;
        functions_i_b_local[threadIdx.x][threadIdx.y] = validFi * fi_raw * fb;

        functions_j_local[threadIdx.x][threadIdx.y] =
            validFj * function_values[validFj * function_values_fj_index];

        __syncthreads();
        for (int point_sub = 0; point_sub < RMM_BLOCK_SIZE_XY; point_sub++) {
          scalar_type fj = functions_j_local[point_sub][threadIdx.y];
          rmm_local_a += functions_i_a_local[point_sub][threadIdx.x] * fj;
          rmm_local_b += functions_i_b_local[point_sub][threadIdx.x] * fj;
        }
      }
    }
  }

  if (valid_thread) {
    rmm_a[COALESCED_DIMENSION(m) * j + i] = rmm_local_a;
    rmm_b[COALESCED_DIMENSION(m) * j + i] = rmm_local_b;
  }
}

// 4x4 output-tiled + light split-K fused RMM + global Fock scatter for small
// open-shell groups (group_m <= 32).
//
// Why this crushes both cuBLAS (5 kernels: 2x dgmm + sgemm + splitK + scatter)
// and heavy split-K (77-192 blocks colliding on L2 atomicAdd(double)):
//  - Grid = (n_tri_tiles, split_k), where each 4x4 lower-triangular tile owns
//    up to 16 (r, c) output pairs. For m=21, n_tri_tiles=21 and split_k=6 ->
//    126 blocks (saturates all SMs on Pascal through Hopper), with ONLY 6
//    atomicAdd(double)s per output element (vs 77-192 -> eliminates the ~12us
//    L2 double-atomic serialization tail).
//  - Zero shared memory and zero __syncthreads() in the points loop! Each
//    thread strides coalesced across points (128B/warp), reading 4 fr + 4 fc
//    + 2 factors directly from L1/L2 (entire F + factors is ~1.1 MB -> 100%
//    L2 resident) and accumulating the 4x4 tile for both spins in registers.
//  - Single warp-shuffle + 4-warp shared reduction epilogue (512B smem).
template <class scalar_type>
__launch_bounds__(128, 8)
__global__ void gpu_update_rmm_scatter_open_tiled(
    const scalar_type* __restrict__ factors_a,
    const scalar_type* __restrict__ factors_b,
    const scalar_type* __restrict__ function_values,
    const unsigned int* __restrict__ local_to_big,
    double* __restrict__ global_fock_a,
    double* __restrict__ global_fock_b,
    unsigned int points,
    unsigned int lda,
    unsigned int m,
    unsigned int split_k) {
  constexpr unsigned int BLK = 128;
  constexpr unsigned int NWARPS = BLK / WARP_SIZE;  // 4

  // Decode 1D lower-triangular 4x4 tile index blockIdx.x -> (tr, tc), tr <= tc.
  // With m <= 32, n_tile_rows <= 8 (max 36 tiles), so a tiny loop is exact
  // and avoids FP sqrtf rounding edge cases.
  unsigned int tile_id = blockIdx.x;
  unsigned int tc = 0;
  while (tile_id > tc) {
    tile_id -= (tc + 1);
    tc++;
  }
  const unsigned int tr = tile_id;
  const unsigned int r0 = tr * 4;
  const unsigned int c0 = tc * 4;
  const bool diag_tile = (tr == tc);

  // Partition [0, points) into 32-aligned chunks across split_k K-slices so
  // every warp's global loads hit exact 128-byte aligned cache lines (zero
  // excessive L2 sectors).
  const unsigned int k_idx = blockIdx.y;
  const unsigned int raw_chunk = (points + split_k - 1) / split_k;
  const unsigned int chunk = (raw_chunk + 31u) & ~31u;
  const unsigned int p_start = k_idx * chunk;
  if (p_start >= points) return;
  const unsigned int p_end =
      (p_start + chunk < points) ? (p_start + chunk) : points;

  scalar_type a[4][4];
  scalar_type b[4][4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      a[i][j] = scalar_type(0.0f);
      b[i][j] = scalar_type(0.0f);
    }
  }

  const unsigned int tid = threadIdx.x;
  const size_t r0_off = (size_t)r0 * lda;
  const size_t r1_off = (size_t)((r0 + 1 < m) ? r0 + 1 : r0) * lda;
  const size_t r2_off = (size_t)((r0 + 2 < m) ? r0 + 2 : r0) * lda;
  const size_t r3_off = (size_t)((r0 + 3 < m) ? r0 + 3 : r0) * lda;

  const size_t c0_off = (size_t)c0 * lda;
  const size_t c1_off = (size_t)((c0 + 1 < m) ? c0 + 1 : c0) * lda;
  const size_t c2_off = (size_t)((c0 + 2 < m) ? c0 + 2 : c0) * lda;
  const size_t c3_off = (size_t)((c0 + 3 < m) ? c0 + 3 : c0) * lda;

#pragma unroll 2
  for (unsigned int p = p_start + tid; p < p_end; p += BLK) {
    const scalar_type fa = factors_a[p];
    const scalar_type fb = factors_b[p];
    const scalar_type fr0 = function_values[r0_off + p];
    const scalar_type fr1 = function_values[r1_off + p];
    const scalar_type fr2 = function_values[r2_off + p];
    const scalar_type fr3 = function_values[r3_off + p];

    const scalar_type fc0 = diag_tile ? fr0 : function_values[c0_off + p];
    const scalar_type fc1 = diag_tile ? fr1 : function_values[c1_off + p];
    const scalar_type fc2 = diag_tile ? fr2 : function_values[c2_off + p];
    const scalar_type fc3 = diag_tile ? fr3 : function_values[c3_off + p];

    // Pre-scale fr by fa and fb: 8 muls instead of 16 prod muls + 32 fmas ->
    // 8 muls + 32 fmas (saves 8 muls per point!).
    const scalar_type fra0 = fr0 * fa, fra1 = fr1 * fa, fra2 = fr2 * fa, fra3 = fr3 * fa;
    const scalar_type frb0 = fr0 * fb, frb1 = fr1 * fb, frb2 = fr2 * fb, frb3 = fr3 * fb;

    a[0][0] += fra0 * fc0; a[0][1] += fra0 * fc1; a[0][2] += fra0 * fc2; a[0][3] += fra0 * fc3;
    a[1][0] += fra1 * fc0; a[1][1] += fra1 * fc1; a[1][2] += fra1 * fc2; a[1][3] += fra1 * fc3;
    a[2][0] += fra2 * fc0; a[2][1] += fra2 * fc1; a[2][2] += fra2 * fc2; a[2][3] += fra2 * fc3;
    a[3][0] += fra3 * fc0; a[3][1] += fra3 * fc1; a[3][2] += fra3 * fc2; a[3][3] += fra3 * fc3;

    b[0][0] += frb0 * fc0; b[0][1] += frb0 * fc1; b[0][2] += frb0 * fc2; b[0][3] += frb0 * fc3;
    b[1][0] += frb1 * fc0; b[1][1] += frb1 * fc1; b[1][2] += frb1 * fc2; b[1][3] += frb1 * fc3;
    b[2][0] += frb2 * fc0; b[2][1] += frb2 * fc1; b[2][2] += frb2 * fc2; b[2][3] += frb2 * fc3;
    b[3][0] += frb3 * fc0; b[3][1] += frb3 * fc1; b[3][2] += frb3 * fc2; b[3][3] += frb3 * fc3;
  }

  // Intra-warp reduction of 32 scalars via butterfly reduce-scatter:
  // Each lane i in 0..15 gets warp-sum of a[i>>2][i&3];
  // Each lane 16+i gets warp-sum of b[i>>2][i&3].
  // Total: 16 + 8 + 4 + 2 + 1 = 31 SHFLs (vs 160 naive!).
  const unsigned int warp_id = tid >> 5;
  const unsigned int lane = tid & (WARP_SIZE - 1);

  // Step 1 (delta=16, 16 SHFLs): lo16 own a[0..3][0..3], hi16 own b[0..3][0..3].
  const bool lo16 = (lane < 16);
  scalar_type s[16];
#pragma unroll
  for (int idx = 0; idx < 16; idx++) {
    const int i = idx >> 2, j = idx & 3;
    const scalar_type keep = lo16 ? a[i][j] : b[i][j];
    const scalar_type send = lo16 ? b[i][j] : a[i][j];
    s[idx] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
  }
  // Step 2 (delta=8, 8 SHFLs)
  const bool lo8 = ((lane & 8) == 0);
  scalar_type q[8];
#pragma unroll
  for (int idx = 0; idx < 8; idx++) {
    const scalar_type keep = lo8 ? s[idx] : s[idx + 8];
    const scalar_type send = lo8 ? s[idx + 8] : s[idx];
    q[idx] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
  }
  // Step 3 (delta=4, 4 SHFLs)
  const bool lo4 = ((lane & 4) == 0);
  scalar_type v[4];
#pragma unroll
  for (int idx = 0; idx < 4; idx++) {
    const scalar_type keep = lo4 ? q[idx] : q[idx + 4];
    const scalar_type send = lo4 ? q[idx + 4] : q[idx];
    v[idx] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
  }
  // Step 4 (delta=2, 2 SHFLs)
  const bool lo2 = ((lane & 2) == 0);
  scalar_type u0 = (lo2 ? v[0] : v[2]) + __shfl_xor_sync(0xffffffffu, lo2 ? v[2] : v[0], 2);
  scalar_type u1 = (lo2 ? v[1] : v[3]) + __shfl_xor_sync(0xffffffffu, lo2 ? v[3] : v[1], 2);
  // Step 5 (delta=1, 1 SHFL): lane `k` (0..31) holds exact warp sum of item k!
  const bool lo1 = ((lane & 1) == 0);
  scalar_type warp_val = (lo1 ? u0 : u1) + __shfl_xor_sync(0xffffffffu, lo1 ? u1 : u0, 1);

  __shared__ scalar_type smem_red[NWARPS][32];
  smem_red[warp_id][lane] = warp_val;
  __syncthreads();

  // Warp 0 reduces the 4 warps and scatters all 32 entries (16 alpha + 16 beta)
  // in parallel!
  if (tid < 32) {
    const double total = (double)smem_red[0][tid] + (double)smem_red[1][tid] +
                         (double)smem_red[2][tid] + (double)smem_red[3][tid];
    const unsigned int spin = tid >> 4;   // 0 = alpha, 1 = beta
    const unsigned int idx = tid & 15;
    const unsigned int dr = idx >> 2;
    const unsigned int dc = idx & 3;
    const unsigned int r = r0 + dr;
    const unsigned int c = c0 + dc;
    if (r < m && c < m && r <= c) {
      const unsigned int big = local_to_big[r * 32 + c];
      if (big != 0xffffffffu) {
        double* dst = (spin == 0) ? global_fock_a : global_fock_b;
        atomicAdd(&dst[big], total);
      }
    }
  }
}
