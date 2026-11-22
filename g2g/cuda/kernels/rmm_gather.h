// -*- mode: c -*-

/**
 * @file rmm_gather.h
 * @brief CUDA kernel for gathering a group-local RMM input (density)
 *        submatrix from the global packed-triangular P matrix on the GPU.
 *
 * Replaces the per-group CPU pack (`get_rmm_input` O(group_m²) loop) and the
 * Host→Array `cudaMemcpy2DToArrayAsync` that fed the density-kernel texture.
 * The global P buffer is uploaded once per Partition::solve() via
 * `gpu_upload_global_rdm`; each group's gather runs on-device using the
 * `rmm_bigs/rows/cols` index tables that already exist for the scatter side.
 *
 * Output layout matches the legacy CPU pack: a (height × width) matrix with
 * width = COALESCED_DIMENSION(group_m), height = group_m + DENSITY_BLOCK_SIZE.
 * We write the symmetric (group_m × group_m) block via the index tables; the
 * padding rows/cols past group_m stay zeroed (one-shot memset by caller on
 * first allocation).
 */

#ifndef G2G_KERNELS_RMM_GATHER_H
#define G2G_KERNELS_RMM_GATHER_H

template <class scalar_type>
__global__ void gpu_gather_rdm(
    const double* __restrict__ global_rdm,
    const unsigned int* __restrict__ bigs,
    const unsigned int* __restrict__ rows,
    const unsigned int* __restrict__ cols,
    scalar_type* __restrict__ local_rdm,
    unsigned int n_indexes,
    unsigned int rmm_width) {
  unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_indexes) return;
  unsigned int r = rows[k];
  unsigned int c = cols[k];
  scalar_type val = (scalar_type)global_rdm[bigs[k]];
  // Symmetric write. The density kernel only reads the lower triangle but
  // density_derivs (forces) consumes the full symmetric matrix; writing
  // both keeps the output identical to the legacy CPU pack and avoids
  // forking on compute_forces. compute_indexes() guarantees rows[k] ≤
  // cols[k]; on the diagonal both writes land on the same address.
  local_rdm[(size_t)c * rmm_width + r] = val;  // row=c, col=r
  local_rdm[(size_t)r * rmm_width + c] = val;  // row=r, col=c
}

/**
 * @brief Open-shell variant: gather alpha and beta P submatrices in a single
 *        launch. Shares the index-table loads across both spins, halving
 *        launch overhead vs. two separate kernels.
 */
template <class scalar_type>
__global__ void gpu_gather_rdm_open(
    const double* __restrict__ global_rdm_a,
    const double* __restrict__ global_rdm_b,
    const unsigned int* __restrict__ bigs,
    const unsigned int* __restrict__ rows,
    const unsigned int* __restrict__ cols,
    scalar_type* __restrict__ local_rdm_a,
    scalar_type* __restrict__ local_rdm_b,
    unsigned int n_indexes,
    unsigned int rmm_width) {
  unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_indexes) return;
  unsigned int r = rows[k];
  unsigned int c = cols[k];
  unsigned int big = bigs[k];
  size_t idx_lo = (size_t)c * rmm_width + r;  // row=c, col=r (lower)
  size_t idx_up = (size_t)r * rmm_width + c;  // row=r, col=c (upper / symmetric)
  scalar_type val_a = (scalar_type)global_rdm_a[big];
  scalar_type val_b = (scalar_type)global_rdm_b[big];
  local_rdm_a[idx_lo] = val_a;
  local_rdm_a[idx_up] = val_a;
  local_rdm_b[idx_lo] = val_b;
  local_rdm_b[idx_up] = val_b;
}

/**
 * @brief Open-shell fused vec2 gather for the symmetric warp-per-point density
 *        kernel (group_m <= WARP_SIZE). Packs true symmetric (alpha, beta)
 *        density matrix entries S_ij into an interleaved vec_type<scalar_type,2>
 *        matrix with row stride `rmm_width` (= 32): Fortran stores 2*P_ij for
 *        off-diagonals (r != c) and P_ii on the diagonal (r == c), so scaling
 *        off-diagonals by 0.5 yields the true symmetric matrix S_ij = S_ji.
 *        This lets the warp density kernel run a full unbranched j=0..m-1 row
 *        contraction on ONLY (F, grad F) — eliminating the O(m^2) Hessian
 *        contractions (ww1, ww2) by symmetry of S_ij.
 */
template <class scalar_type, bool zero_fock = false>
__global__ void gpu_gather_rdm_open_vec2(
    const double* __restrict__ global_rdm_a,
    const double* __restrict__ global_rdm_b,
    const unsigned int* __restrict__ bigs,
    const unsigned int* __restrict__ rows,
    const unsigned int* __restrict__ cols,
    vec_type<scalar_type, 2>* __restrict__ local_rdm_ab,
    unsigned int n_indexes,
    unsigned int rmm_width,
    double* __restrict__ global_fock_a = nullptr,
    double* __restrict__ global_fock_b = nullptr,
    unsigned int rmm_global_size = 0) {
  unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (zero_fock && k < rmm_global_size) {
    global_fock_a[k] = 0.0;
    global_fock_b[k] = 0.0;
  }
  if (k >= n_indexes) return;
  unsigned int r = rows[k];
  unsigned int c = cols[k];
  unsigned int big = bigs[k];
  const double scale = (r == c) ? 1.0 : 0.5;
  vec_type<scalar_type, 2> val((scalar_type)(global_rdm_a[big] * scale),
                               (scalar_type)(global_rdm_b[big] * scale));
  local_rdm_ab[(size_t)c * rmm_width + r] = val;
  local_rdm_ab[(size_t)r * rmm_width + c] = val;
}

/**
 * @brief Open-shell symmetric column-major [S_a | S_b] gather for the cuBLAS
 *        GEMM density path (group_m > WARP_SIZE, !compute_forces). Packs true
 *        symmetric S_ij = S_ji (halving Fortran's off-diagonal 2*P_ij factor)
 *        into two side-by-side column-major (rmm_width x group_m) blocks:
 *        columns [0..group_m) hold S_a, columns [group_m..2*group_m) hold S_b.
 */
template <class scalar_type>
__global__ void gpu_gather_rdm_open_sym(
    const double* __restrict__ global_rdm_a,
    const double* __restrict__ global_rdm_b,
    const unsigned int* __restrict__ bigs,
    const unsigned int* __restrict__ rows,
    const unsigned int* __restrict__ cols,
    scalar_type* __restrict__ local_rdm_ab,
    unsigned int n_indexes,
    unsigned int rmm_width,
    unsigned int group_m) {
  unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_indexes) return;
  unsigned int r = rows[k];
  unsigned int c = cols[k];
  unsigned int big = bigs[k];
  const double scale = (r == c) ? 1.0 : 0.5;
  const scalar_type va = (scalar_type)(global_rdm_a[big] * scale);
  const scalar_type vb = (scalar_type)(global_rdm_b[big] * scale);
  const size_t spin_stride = (size_t)rmm_width * group_m;
  const size_t idx_lo = (size_t)c * rmm_width + r;
  const size_t idx_up = (size_t)r * rmm_width + c;
  local_rdm_ab[idx_lo] = va;
  local_rdm_ab[idx_up] = va;
  local_rdm_ab[spin_stride + idx_lo] = vb;
  local_rdm_ab[spin_stride + idx_up] = vb;
}

#endif  // G2G_KERNELS_RMM_GATHER_H
