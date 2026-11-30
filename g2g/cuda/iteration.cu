/* -*- mode: c -*- */
#include <cassert>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <math_constants.h>
#include <mutex>
#include <string>
#include <vector>
#include <cublas_v2.h>

#include "../common.h"
#include "../init.h"
#include "cuda_extra.h"
#include "../matrix.h"
#include "../timer.h"
#include "../partition.h"
#include "../scalar_vector_types.h"
#include "../global_memory_pool.h"

#include "../pointxc/calc_ggaCS.h"
#include "../pointxc/calc_ggaOS.h"
#include "../pointxc/calc_ldaCS.h"

#if USE_LIBXC
#include "../libxc/libxc_accumulate_point.h"
#endif

namespace G2G {
/** KERNELS **/
#include "gpu_variables.h"
#include "kernels/accumulate_point.h"
#include "kernels/energy.h"
#include "kernels/energy_open.h"
#include "kernels/energy_derivs.h"
#include "kernels/rmm.h"
#include "kernels/weight.h"
#include "kernels/functions.h"
#include "kernels/force.h"
#include "kernels/transpose.h"
#include "kernels/becke.h"
#include "kernels/rmm_scatter.h"
#include "kernels/rmm_gather.h"

using std::cout;
using std::vector;
using std::endl;

// GPU-side packed Fock buffers shared across all GPU groups within a single
// Partition::solve() call. Open-shell alpha and beta are packed contiguously
// in s_global_fock_ab_dev ([0..N) = alpha, [N..2N) = beta) so zeroing and
// downloading are single API calls instead of two round-trips.
static CudaMatrix<double> s_global_fock_dev;
static CudaMatrix<double> s_global_fock_ab_dev;

// Single-double GPU scalar accumulator for XC energy across all GPU groups in
// a Partition::solve() call (zeroed once before the group loop, reduced via
// warp/block reduction + atomicAdd inside gpu_accumulate_point[_open], and
// downloaded once as 8 bytes after the loop).
static CudaMatrix<double> s_global_energy_dev;

// GPU-side packed-triangular P (density) buffers: uploaded once per
// Partition::solve() before the parallel region. Open-shell alpha and beta
// are packed contiguously in s_global_rdm_ab_dev ([0..N) = alpha, [N..2N) = beta).
static CudaMatrix<double> s_global_rdm_dev;
static CudaMatrix<double> s_global_rdm_ab_dev;

// Persistent pinned host staging buffers for small/medium DMA transfers
// (rmm_global_size <= kPinnedStagingMaxElems): avoids per-call driver staging
// and merges open-shell alpha+beta transfers into one PCIe transaction.
// Freed in g2g_destroy_cublas().
static HostMatrix<double> s_pinned_fock_host(HostMatrix<double>::Pinned);
static HostMatrix<double> s_pinned_fock_ab_host(HostMatrix<double>::Pinned);
static HostMatrix<double> s_pinned_rdm_ab_host(HostMatrix<double>::Pinned);

// Zero-copy mapped pinned host buffer for tiny single-group open-shell RDM
// uploads (rmm_global_size <= 1024, e.g. RT-TDDFT merged cubes). Letting
// gpu_gather_rdm_open_vec2 read directly from mapped host memory AND zero
// s_global_fock_ab_dev in the same launch eliminates both cudaMemsetAsync and
// cudaMemcpyAsync H2D (~12us of DMA-to-compute handoff bubbles per step).
struct MappedHostDoubleBuf {
  double* host_ptr = nullptr;
  double* dev_ptr = nullptr;
  unsigned int count = 0;
  bool ensure(unsigned int n) {
    if (host_ptr && count == n) return true;
    deallocate();
    if (cudaHostAlloc(&host_ptr, (size_t)n * sizeof(double),
                      cudaHostAllocMapped | cudaHostAllocWriteCombined) !=
        cudaSuccess) {
      host_ptr = nullptr;
      return false;
    }
    if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) != cudaSuccess) {
      cudaFreeHost(host_ptr);
      host_ptr = nullptr;
      dev_ptr = nullptr;
      return false;
    }
    count = n;
    return true;
  }
  void deallocate() {
    if (host_ptr) {
      cudaFreeHost(host_ptr);
      host_ptr = nullptr;
      dev_ptr = nullptr;
      count = 0;
    }
  }
};
static MappedHostDoubleBuf s_mapped_rdm_ab;
// Set for the duration of a single-group open-shell fast-path solve to tell
// solve_opened() to read RDM from s_mapped_rdm_ab.dev_ptr and fuse zeroing of
// s_global_fock_ab_dev into gpu_gather_rdm_open_vec2.
static bool s_fused_zero_and_mapped_rdm = false;

bool gpu_prepare_fused_open_step(const double* h_rdm_a, const double* h_rdm_b,
                                 unsigned int rmm_global_size) {
  const unsigned int total = 2 * rmm_global_size;
  if (!s_mapped_rdm_ab.ensure(total)) return false;
  if (!s_global_fock_ab_dev.is_allocated() ||
      s_global_fock_ab_dev.width != total) {
    s_global_fock_ab_dev.resize(total, 1);
  }
  const size_t half_bytes = (size_t)rmm_global_size * sizeof(double);
  memcpy(s_mapped_rdm_ab.host_ptr, h_rdm_a, half_bytes);
  memcpy(s_mapped_rdm_ab.host_ptr + rmm_global_size, h_rdm_b, half_bytes);
  s_fused_zero_and_mapped_rdm = true;
  return true;
}

void gpu_clear_fused_open_step() {
  s_fused_zero_and_mapped_rdm = false;
}

// Per-GPU-device shared transient scratch for XC density / RMM kernels.
// Only one group runs at a time per GPU device, so sharing these transient
// buffers per device instead of per PointGroupGPU eliminates O(#groups)
// duplication (gigabytes of VRAM on large systems like Crambin) while
// monotonic growth keeps zero cudaMallocAsync/cudaFreeAsync churn per iter.
template <class scalar_type>
struct GpuDeviceScratch {
  typedef vec_type<scalar_type, 4> vec_type4;
  CudaMatrix<scalar_type> partial_densities_a;
  CudaMatrix<scalar_type> partial_densities_b;
  CudaMatrix<vec_type4>   dxyz_a;
  CudaMatrix<vec_type4>   dd1_a;
  CudaMatrix<vec_type4>   dd2_a;
  CudaMatrix<vec_type4>   dxyz_b;
  CudaMatrix<vec_type4>   dd1_b;
  CudaMatrix<vec_type4>   dd2_b;
  CudaMatrix<scalar_type> factors_a;
  CudaMatrix<scalar_type> factors_b;
  CudaMatrix<scalar_type> energy;
  CudaMatrix<scalar_type> rmm_output;
  CudaMatrix<scalar_type> rmm_output_ab;
  CudaMatrix<scalar_type> rmm_scaled_scratch;
  // Shared transient inputs for compute_functions() so long-lived inGlobal
  // allocations in cudaMemPool are never interleaved with short-lived buffers.
  CudaMatrix<vec_type4> cf_points_position;
  CudaMatrix<vec_type<scalar_type, 2> > cf_factor_ac;
  CudaMatrixUInt cf_nuc;
  CudaMatrixUInt cf_contractions;

  // Shared buffers for PointGroupGPU::compute_weights(): avoids re-uploading
  // atom_position_rm and cudaMallocAsync/cudaFreeAsync churn for every group.
  CudaMatrix<vec_type4> cw_atom_position_rm;
  CudaMatrix<vec_type4> cw_point_positions;
  CudaMatrixUInt cw_nucleii;
  CudaMatrix<scalar_type> cw_weights;
  unsigned long long cw_atom_gen = 0;

  void deallocate() {
    partial_densities_a.deallocate();
    partial_densities_b.deallocate();
    dxyz_a.deallocate();
    dd1_a.deallocate();
    dd2_a.deallocate();
    dxyz_b.deallocate();
    dd1_b.deallocate();
    dd2_b.deallocate();
    factors_a.deallocate();
    factors_b.deallocate();
    energy.deallocate();
    rmm_output.deallocate();
    rmm_output_ab.deallocate();
    rmm_scaled_scratch.deallocate();
    cf_points_position.deallocate();
    cf_factor_ac.deallocate();
    cf_nuc.deallocate();
    cf_contractions.deallocate();
    cw_atom_position_rm.deallocate();
    cw_point_positions.deallocate();
    cw_nucleii.deallocate();
    cw_weights.deallocate();
    cw_atom_gen = 0;
  }
};

static unsigned long long s_atom_pos_gen = 1;

static std::mutex s_device_scratch_mutex;
static std::vector<GpuDeviceScratch<base_scalar_type>*> s_device_scratch;

static GpuDeviceScratch<base_scalar_type>& get_device_scratch(int device) {
  if (device < 0) device = 0;
  std::lock_guard<std::mutex> lock(s_device_scratch_mutex);
  if (static_cast<size_t>(device) >= s_device_scratch.size()) {
    s_device_scratch.resize(static_cast<size_t>(device) + 1, nullptr);
  }
  if (s_device_scratch[device] == nullptr) {
    s_device_scratch[device] = new GpuDeviceScratch<base_scalar_type>();
  }
  return *s_device_scratch[device];
}

template <class T>
static inline void ensure_scratch_elems(CudaMatrix<T>& buf, size_t need) {
  if (need == 0) return;
  const size_t have = static_cast<size_t>(buf.width) * buf.height;
  if (buf.data == nullptr || have < need) {
    const size_t kMax1D =
        static_cast<size_t>(std::numeric_limits<unsigned int>::max());
    if (need <= kMax1D) {
      buf.resize(static_cast<unsigned int>(need), 1);
    } else {
      const unsigned int w = (1u << 24);
      const unsigned int h = static_cast<unsigned int>((need + w - 1) / w);
      buf.resize(w, h);
    }
  }
}

void gpu_clear_device_scratch() {
  std::lock_guard<std::mutex> lock(s_device_scratch_mutex);
  int prev_dev = 0;
  CUDA_CHECK(cudaGetDevice(&prev_dev));
  for (size_t d = 0; d < s_device_scratch.size(); d++) {
    if (s_device_scratch[d] != nullptr) {
      if (static_cast<int>(d) != prev_dev) cudaSetDevice(static_cast<int>(d));
      s_device_scratch[d]->deallocate();
    }
  }
  CUDA_CHECK(cudaSetDevice(prev_dev));
}

// CUDA Graph cache for the single-GPU-bin small-m open-shell fast path
// (e.g. RT-TDDFT merged cube): captures the 4-kernel sequence
//   gpu_gather_rdm_open_vec2<true> -> gpu_compute_density_opened_warp ->
//   gpu_accumulate_point_open -> gpu_update_rmm_scatter_open_tiled
// plus the D2H cudaMemcpyAsync into s_pinned_fock_ab_host as one executable
// graph on a dedicated non-blocking stream, eliminating per-step host launch
// and D2H enqueue overhead across tens of thousands of steps.
struct TdOpenGraphCache {
  cudaStream_t stream = nullptr;
  cudaGraphExec_t exec = nullptr;
  const void* group_ptr = nullptr;
  const void* func_t_ptr = nullptr;
  const void* grad_t_ptr = nullptr;
  const void* hess_t_ptr = nullptr;
  const void* rdm_dev_ptr = nullptr;
  const void* fock_dev_ptr = nullptr;
  const void* fock_host_ptr = nullptr;
  const void* scratch_pd_a_ptr = nullptr;
  const void* scratch_fac_a_ptr = nullptr;
  unsigned int rmm_global_size = 0;
  unsigned int npoints = 0;
  unsigned int group_m = 0;
  double fexc = 0.0;

  void invalidate() {
    if (exec) {
      cudaGraphExecDestroy(exec);
      exec = nullptr;
    }
    group_ptr = nullptr;
    func_t_ptr = nullptr;
    grad_t_ptr = nullptr;
    hess_t_ptr = nullptr;
    rdm_dev_ptr = nullptr;
    fock_dev_ptr = nullptr;
    fock_host_ptr = nullptr;
    scratch_pd_a_ptr = nullptr;
    scratch_fac_a_ptr = nullptr;
    rmm_global_size = 0;
    npoints = 0;
    group_m = 0;
  }

  void destroy() {
    invalidate();
    if (stream) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }
};
static TdOpenGraphCache s_td_open_graph;

void gpu_invalidate_td_graph() {
  s_td_open_graph.invalidate();
}

bool gpu_try_solve_opened_single_graph(
    PointGroupGPU<base_scalar_type>* grp,
    const double* h_rdm_a, const double* h_rdm_b,
    double* dst_fock_a, double* dst_fock_b,
    unsigned int rmm_global_size, bool lda) {
  typedef base_scalar_type scalar_type;
  if (!grp || lda || rmm_global_size == 0 || rmm_global_size > 1024u)
    return false;
  const unsigned int group_m = grp->total_functions();
  const unsigned int n_indexes = grp->rmm_bigs.size();
  if (group_m == 0 || group_m > (unsigned int)WARP_SIZE || n_indexes == 0)
    return false;

  int cur_dev = 0;
  CUDA_CHECK(cudaGetDevice(&cur_dev));
  GpuDeviceScratch<base_scalar_type>& scratch = get_device_scratch(cur_dev);

  // Require all per-group caches and device scratch to be initialized (step 1
  // populates them via solve_opened; step 2+ captures and replays the graph).
  if (!grp->inGlobal ||
      grp->function_values.data == nullptr ||
      grp->function_values_transposed_cached.data == nullptr ||
      grp->gradient_values_transposed_cached.data == nullptr ||
      grp->hessian_values_transposed.data == nullptr ||
      grp->point_weights_gpu_cached.data == nullptr ||
      grp->point_weights_gpu_cached.width != grp->number_of_points ||
      grp->rmm_bigs_gpu.data == nullptr ||
      grp->rmm_local_to_big_gpu.data == nullptr ||
      grp->rdm_local_dev_ab_cached.data == nullptr ||
      grp->rdm_local_dev_ab_cached.width != (unsigned int)WARP_SIZE ||
      grp->rdm_local_dev_ab_cached.height != group_m ||
      scratch.partial_densities_a.data == nullptr ||
      scratch.partial_densities_b.data == nullptr ||
      scratch.dxyz_a.data == nullptr ||
      scratch.dxyz_b.data == nullptr ||
      scratch.dd1_a.data == nullptr ||
      scratch.dd1_b.data == nullptr ||
      scratch.dd2_a.data == nullptr ||
      scratch.dd2_b.data == nullptr ||
      scratch.factors_a.data == nullptr ||
      scratch.factors_b.data == nullptr) {
    return false;
  }

  const unsigned int total = 2u * rmm_global_size;
  if (!s_mapped_rdm_ab.ensure(total)) return false;
  if (!s_global_fock_ab_dev.is_allocated() ||
      s_global_fock_ab_dev.width != total) {
    s_global_fock_ab_dev.resize(total, 1);
  }
  if (!s_pinned_fock_ab_host.is_allocated() ||
      s_pinned_fock_ab_host.width != total) {
    s_pinned_fock_ab_host.resize(total, 1);
  }

  const size_t half_bytes = (size_t)rmm_global_size * sizeof(double);
  const void* func_t_ptr = grp->function_values_transposed_cached.data;
  const void* grad_t_ptr = grp->gradient_values_transposed_cached.data;
  const void* hess_t_ptr = grp->hessian_values_transposed.data;
  const void* rdm_dev_ptr = s_mapped_rdm_ab.dev_ptr;
  const void* fock_dev_ptr = s_global_fock_ab_dev.data;
  const void* fock_host_ptr = s_pinned_fock_ab_host.data;
  const void* scratch_pd_a_ptr = scratch.partial_densities_a.data;
  const void* scratch_fac_a_ptr = scratch.factors_a.data;

  const bool cache_hit =
      (s_td_open_graph.exec != nullptr &&
       s_td_open_graph.group_ptr == grp &&
       s_td_open_graph.func_t_ptr == func_t_ptr &&
       s_td_open_graph.grad_t_ptr == grad_t_ptr &&
       s_td_open_graph.hess_t_ptr == hess_t_ptr &&
       s_td_open_graph.rdm_dev_ptr == rdm_dev_ptr &&
       s_td_open_graph.fock_dev_ptr == fock_dev_ptr &&
       s_td_open_graph.fock_host_ptr == fock_host_ptr &&
       s_td_open_graph.scratch_pd_a_ptr == scratch_pd_a_ptr &&
       s_td_open_graph.scratch_fac_a_ptr == scratch_fac_a_ptr &&
       s_td_open_graph.rmm_global_size == rmm_global_size &&
       s_td_open_graph.npoints == grp->number_of_points &&
       s_td_open_graph.group_m == group_m &&
       s_td_open_graph.fexc == fortran_vars.fexc);

  if (!cache_hit) {
    s_td_open_graph.invalidate();
    if (!s_td_open_graph.stream) {
      if (cudaStreamCreateWithFlags(&s_td_open_graph.stream,
                                    cudaStreamNonBlocking) != cudaSuccess) {
        return false;
      }
    }
    // Establish happens-before between any stream-0 cudaMallocAsync pool
    // allocations (grp caches, s_global_fock_ab_dev) and our non-blocking
    // graph stream (one-time cost on graph capture).
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaStream_t st = s_td_open_graph.stream;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) !=
        cudaSuccess) {
      return false;
    }

    const unsigned int max_work =
        (rmm_global_size > n_indexes) ? rmm_global_size : n_indexes;
    const dim3 gather_block(256);
    const dim3 gather_grid((max_work + 255u) / 256u);
    gpu_gather_rdm_open_vec2<scalar_type, true><<<gather_grid, gather_block, 0, st>>>(
        s_mapped_rdm_ab.dev_ptr,
        s_mapped_rdm_ab.dev_ptr + rmm_global_size,
        grp->rmm_bigs_gpu.data, grp->rmm_rows_gpu.data, grp->rmm_cols_gpu.data,
        grp->rdm_local_dev_ab_cached.data,
        n_indexes, WARP_SIZE,
        s_global_fock_ab_dev.data,
        s_global_fock_ab_dev.data + rmm_global_size,
        rmm_global_size);

    const dim3 warp_block(DENSITY_OPEN_WARPS_PER_BLOCK * WARP_SIZE, 1, 1);
    const dim3 warp_grid(divUp(grp->number_of_points, (uint)DENSITY_OPEN_WARPS_PER_BLOCK), 1, 1);
    gpu_compute_density_opened_warp<scalar_type, false><<<warp_grid, warp_block, 0, st>>>(
        grp->rdm_local_dev_ab_cached.data,
        grp->number_of_points,
        grp->function_values_transposed_cached.data,
        grp->gradient_values_transposed_cached.data,
        grp->hessian_values_transposed.data,
        group_m,
        scratch.partial_densities_a.data, scratch.dxyz_a.data,
        scratch.dd1_a.data, scratch.dd2_a.data,
        scratch.partial_densities_b.data, scratch.dxyz_b.data,
        scratch.dd1_b.data, scratch.dd2_b.data);

    const dim3 accum_block(DENSITY_ACCUM_BLOCK_SIZE, 1, 1);
    const dim3 accum_grid(divUp(grp->number_of_points, DENSITY_ACCUM_BLOCK_SIZE), 1, 1);
    gpu_accumulate_point_open<scalar_type, false, true, false><<<accum_grid, accum_block, 0, st>>>(
        NULL,
        scratch.factors_a.data, scratch.factors_b.data,
        grp->point_weights_gpu_cached.data, grp->number_of_points, 1,
        scratch.partial_densities_a.data, scratch.dxyz_a.data,
        scratch.dd1_a.data, scratch.dd2_a.data,
        scratch.partial_densities_b.data, scratch.dxyz_b.data,
        scratch.dd1_b.data, scratch.dd2_b.data,
        fortran_vars.fexc);

    const unsigned int lda_f = COALESCED_DIMENSION(grp->number_of_points);
    const unsigned int n_tile_rows = divUp(group_m, 4u);
    const unsigned int n_tri_tiles = n_tile_rows * (n_tile_rows + 1u) / 2u;
    unsigned int split_k = divUp(240u, n_tri_tiles);
    const unsigned int max_k_by_pts =
        (grp->number_of_points >= 512u) ? (grp->number_of_points / 256u) : 1u;
    if (split_k > 16u) split_k = 16u;
    if (split_k > max_k_by_pts) split_k = max_k_by_pts;
    if (split_k < 1u) split_k = 1u;
    const dim3 tiled_grid(n_tri_tiles, split_k, 1);
    const dim3 tiled_block(128, 1, 1);
    gpu_update_rmm_scatter_open_tiled<scalar_type><<<tiled_grid, tiled_block, 0, st>>>(
        scratch.factors_a.data, scratch.factors_b.data,
        grp->function_values.data, grp->rmm_local_to_big_gpu.data,
        s_global_fock_ab_dev.data,
        s_global_fock_ab_dev.data + rmm_global_size,
        grp->number_of_points, lda_f, group_m, split_k);

    CUDA_CHECK(cudaMemcpyAsync(s_pinned_fock_ab_host.data, s_global_fock_ab_dev.data,
                    2u * half_bytes, cudaMemcpyDeviceToHost, st));

    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(st, &graph) != cudaSuccess || !graph) {
      return false;
    }
#if CUDART_VERSION >= 12000
    cudaError_t inst_err = cudaGraphInstantiate(&s_td_open_graph.exec, graph, 0);
#else
    cudaError_t inst_err =
        CUDA_CHECK(cudaGraphInstantiate(&s_td_open_graph.exec, graph, nullptr, nullptr, 0));
#endif
    cudaGraphDestroy(graph);
    if (inst_err != cudaSuccess) {
      s_td_open_graph.exec = nullptr;
      return false;
    }

    s_td_open_graph.group_ptr = grp;
    s_td_open_graph.func_t_ptr = func_t_ptr;
    s_td_open_graph.grad_t_ptr = grad_t_ptr;
    s_td_open_graph.hess_t_ptr = hess_t_ptr;
    s_td_open_graph.rdm_dev_ptr = rdm_dev_ptr;
    s_td_open_graph.fock_dev_ptr = fock_dev_ptr;
    s_td_open_graph.fock_host_ptr = fock_host_ptr;
    s_td_open_graph.scratch_pd_a_ptr = scratch_pd_a_ptr;
    s_td_open_graph.scratch_fac_a_ptr = scratch_fac_a_ptr;
    s_td_open_graph.rmm_global_size = rmm_global_size;
    s_td_open_graph.npoints = grp->number_of_points;
    s_td_open_graph.group_m = group_m;
    s_td_open_graph.fexc = fortran_vars.fexc;
  }

  memcpy(s_mapped_rdm_ab.host_ptr, h_rdm_a, half_bytes);
  memcpy(s_mapped_rdm_ab.host_ptr + rmm_global_size, h_rdm_b, half_bytes);
  CUDA_CHECK(cudaGraphLaunch(s_td_open_graph.exec, s_td_open_graph.stream));
  CUDA_CHECK(cudaStreamSynchronize(s_td_open_graph.stream));

  const double* src_a = s_pinned_fock_ab_host.data;
  const double* src_b = s_pinned_fock_ab_host.data + rmm_global_size;
  for (unsigned int i = 0; i < rmm_global_size; i++) {
    dst_fock_a[i] += src_a[i];
    dst_fock_b[i] += src_b[i];
  }
  return true;
}

// cuBLAS handle used for the GEMM path that replaces the gpu_update_rmm
// kernel on multi-block (larger group_m) groups. The kernel computes
// rmm[i,j] = sum_p factors[p] * f[i,p] * f[j,p] which is A^T * diag(d) * A.
// Implemented as cublas?dgmm (column scale) + cublas?gemm: the bare
// triangular form (?syrkx) picks tiles that fill only 1-2 SMs at our
// problem sizes, so dense GEMM (full m*m output, half of which is unused)
// wins by ~3x on the heuristic search.
static cublasHandle_t s_cublas_handle = nullptr;
static std::once_flag s_cublas_init_flag;
// Shared scratch buffer for the cuBLAS GEMM open-shell density path
// (holds C = B * [S_a | S_b] for one chunk of points, capped at ~32 MB).
static CudaMatrix<base_scalar_type> s_density_gemm_scratch;
static cublasHandle_t get_cublas_handle() {
  std::call_once(s_cublas_init_flag, []() {
    CUBLAS_CHECK(cublasCreate(&s_cublas_handle));
    CUBLAS_CHECK(cublasSetPointerMode(s_cublas_handle, CUBLAS_POINTER_MODE_HOST));
  });
  return s_cublas_handle;
}
extern "C" void g2g_destroy_cublas() {
  s_td_open_graph.destroy();
  if (s_cublas_handle) {
    cublasDestroy(s_cublas_handle);
    s_cublas_handle = nullptr;
  }
  gpu_clear_device_scratch();
  {
    std::lock_guard<std::mutex> lock(s_device_scratch_mutex);
    for (size_t d = 0; d < s_device_scratch.size(); d++) {
      delete s_device_scratch[d];
    }
    s_device_scratch.clear();
  }
  s_mapped_rdm_ab.deallocate();
  if (s_density_gemm_scratch.is_allocated()) s_density_gemm_scratch.deallocate();
  if (s_pinned_fock_host.is_allocated()) s_pinned_fock_host.deallocate();
  if (s_pinned_fock_ab_host.is_allocated()) s_pinned_fock_ab_host.deallocate();
  if (s_pinned_rdm_ab_host.is_allocated()) s_pinned_rdm_ab_host.deallocate();
  if (s_global_energy_dev.is_allocated()) s_global_energy_dev.deallocate();
  if (s_global_fock_dev.is_allocated()) s_global_fock_dev.deallocate();
  if (s_global_fock_ab_dev.is_allocated()) s_global_fock_ab_dev.deallocate();
  if (s_global_rdm_dev.is_allocated()) s_global_rdm_dev.deallocate();
  if (s_global_rdm_ab_dev.is_allocated()) s_global_rdm_ab_dev.deallocate();
}

// dgmm(LEFT) wrapper: B[r,c] = d[r] * A[r,c]. Column-major view, lda>=m.
#if FULL_DOUBLE
static inline cublasStatus_t cublas_dgmm_left(cublasHandle_t h, int m, int n,
                                              const double* A, int lda,
                                              const double* d, double* B, int ldb) {
  return cublasDdgmm(h, CUBLAS_SIDE_LEFT, m, n, A, lda, d, 1, B, ldb);
}
static inline cublasStatus_t cublas_gemm(cublasHandle_t h,
                                         cublasOperation_t transa, cublasOperation_t transb,
                                         int m, int n, int k,
                                         const double* alpha,
                                         const double* A, int lda,
                                         const double* B, int ldb,
                                         const double* beta,
                                         double* C, int ldc) {
  return cublasDgemm(h, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
#else
static inline cublasStatus_t cublas_dgmm_left(cublasHandle_t h, int m, int n,
                                              const float* A, int lda,
                                              const float* d, float* B, int ldb) {
  return cublasSdgmm(h, CUBLAS_SIDE_LEFT, m, n, A, lda, d, 1, B, ldb);
}
static inline cublasStatus_t cublas_gemm(cublasHandle_t h,
                                         cublasOperation_t transa, cublasOperation_t transb,
                                         int m, int n, int k,
                                         const float* alpha,
                                         const float* A, int lda,
                                         const float* B, int ldb,
                                         const float* beta,
                                         float* C, int ldc) {
  return cublasSgemm(h, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
#endif

// Replacement for the multi-block gpu_update_rmm kernel using cuBLAS.
// function_values is laid out as m rows of COALESCED_DIM(points) cols
// (function-major, point-inner). Viewed in column-major as a (lda x m)
// matrix with lda = COALESCED_DIM(points). With trans=T and k=points,
// cuBLAS only iterates the first `points` entries per column, so padding
// is automatically skipped.
//
// The cached scaled scratch buffer is allocated per group (lazily) and reused
// across iterations — sized lda*m which is the same footprint as
// function_values itself. The CudaMatrix uses the cudaMallocAsync pool so
// growing the high-water-mark only costs in the first few iterations.
template <class scalar_type>
static void gpu_update_rmm_cublas(const scalar_type* factors, int points,
                                  scalar_type* rmm_out, const scalar_type* function_values,
                                  int group_m, int lda, int ldc,
                                  CudaMatrix<scalar_type>& scaled_scratch) {
  cublasHandle_t h = get_cublas_handle();
  // scaled = diag(factors) * function_values (column-major view)
  ensure_scratch_elems(scaled_scratch, static_cast<size_t>(lda) * group_m);
  cublas_dgmm_left(h, points, group_m, function_values, lda, factors,
                   scaled_scratch.data, lda);
  const scalar_type alpha = (scalar_type)1.0;
  const scalar_type beta = (scalar_type)0.0;
  // C = function_values^T * scaled (column-major m x m).
  // C[i,j] = sum_p f[p,i] * factor[p]*f[p,j] = sum_p f[i,p]*factor[p]*f[j,p].
  // Scatter only reads the (i <= j) entries — UPPER in column-major — so the
  // duplicate writes to the strictly-lower triangle are harmless.
  cublas_gemm(h, CUBLAS_OP_T, CUBLAS_OP_N, group_m, group_m, points,
              &alpha, function_values, lda,
              scaled_scratch.data, lda, &beta, rmm_out, ldc);
}

// Open-shell fused variant: produces both rmm_a and rmm_b in one larger GEMM.
// Layout: column-major scratch [scaled_a | scaled_b] of size (lda x 2*group_m)
// and column-major output [rmm_a | rmm_b] of size (ldc x 2*group_m). The
// output's first group_m columns hold rmm_a; the next group_m columns hold
// rmm_b. One gemm with n=2*group_m roughly doubles the tile count, which at
// our group sizes (a few SMs' worth of tiles per call) actually helps —
// versus two separate small GEMMs each spawning 1-2 SMs of tiles.
template <class scalar_type>
static void gpu_update_rmm_cublas_open(
    const scalar_type* factors_a, const scalar_type* factors_b, int points,
    scalar_type* rmm_out_combined, const scalar_type* function_values,
    int group_m, int lda, int ldc,
    CudaMatrix<scalar_type>& scaled_scratch_combined) {
  cublasHandle_t h = get_cublas_handle();
  ensure_scratch_elems(scaled_scratch_combined,
                       static_cast<size_t>(lda) * 2 * group_m);
  // First half: scaled_a = diag(factors_a) * function_values
  cublas_dgmm_left(h, points, group_m, function_values, lda, factors_a,
                   scaled_scratch_combined.data, lda);
  // Second half: scaled_b = diag(factors_b) * function_values
  cublas_dgmm_left(h, points, group_m, function_values, lda, factors_b,
                   scaled_scratch_combined.data + (size_t)lda * group_m, lda);
  const scalar_type alpha = (scalar_type)1.0;
  const scalar_type beta = (scalar_type)0.0;
  cublas_gemm(h, CUBLAS_OP_T, CUBLAS_OP_N, group_m, 2 * group_m, points,
              &alpha, function_values, lda,
              scaled_scratch_combined.data, lda, &beta,
              rmm_out_combined, ldc);
}

// Upload the global packed-triangular P matrix (size m*(m+1)/2 doubles) to
// the device once per Partition::solve(). For closed shell pass open=false
// and the *_a/_b pointers as nullptr. For open shell pass open=true and both
// alpha/beta host pointers. Uses cudaMemcpyAsync on stream 0; for closed-shell
// the source is host-pinned via cudaHostRegister in g2g_init_, so this is a
// pure DMA enqueue. Open-shell host buffers are not pinned (registering past
// the Fortran-side allocation broke open-shell SCF — see init.cpp), so the
// driver stages through its pinned buffer once, still a one-shot cost.
// Pinned staging buffers pay off for small/medium matrices (m <= ~360, e.g.
// RT-TDDFT and fosfato) where PCIe launch latency dominates and cudaMallocHost
// is <0.2 ms, but hurt large matrices (e.g. multiZn m=2600, 54 MB a+b) where
// cudaMallocHost costs ~50 ms and synchronous CPU memcpy adds ~5 ms/call.
static constexpr unsigned int kPinnedStagingMaxElems = 65536u;

void gpu_upload_global_rdm(const double* h_rdm,
                           const double* h_rdm_a,
                           const double* h_rdm_b,
                           unsigned int rmm_global_size,
                           bool open) {
  if (!open) {
    if (!s_global_rdm_dev.is_allocated() ||
        s_global_rdm_dev.width != rmm_global_size) {
      s_global_rdm_dev.resize(rmm_global_size, 1);
    }
    CUDA_CHECK(cudaMemcpyAsync(s_global_rdm_dev.data, h_rdm,
                    rmm_global_size * sizeof(double),
                    cudaMemcpyHostToDevice, 0));
  } else {
    const unsigned int total = 2 * rmm_global_size;
    if (!s_global_rdm_ab_dev.is_allocated() ||
        s_global_rdm_ab_dev.width != total) {
      s_global_rdm_ab_dev.resize(total, 1);
    }
    const size_t half_bytes = (size_t)rmm_global_size * sizeof(double);
    if (rmm_global_size <= kPinnedStagingMaxElems) {
      if (!s_pinned_rdm_ab_host.is_allocated() ||
          s_pinned_rdm_ab_host.width != total) {
        s_pinned_rdm_ab_host.resize(total, 1);
      }
      memcpy(s_pinned_rdm_ab_host.data, h_rdm_a, half_bytes);
      memcpy(s_pinned_rdm_ab_host.data + rmm_global_size, h_rdm_b, half_bytes);
      CUDA_CHECK(cudaMemcpyAsync(s_global_rdm_ab_dev.data, s_pinned_rdm_ab_host.data,
                      2 * half_bytes, cudaMemcpyHostToDevice, 0));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(s_global_rdm_ab_dev.data, h_rdm_a,
                      half_bytes, cudaMemcpyHostToDevice, 0));
      CUDA_CHECK(cudaMemcpyAsync(s_global_rdm_ab_dev.data + rmm_global_size, h_rdm_b,
                      half_bytes, cudaMemcpyHostToDevice, 0));
    }
  }
}

void gpu_zero_global_energy() {
  if (!s_global_energy_dev.is_allocated() || s_global_energy_dev.width != 1) {
    s_global_energy_dev.resize(1, 1);
  }
  CUDA_CHECK(cudaMemsetAsync(s_global_energy_dev.data, 0, sizeof(double), 0));
}

double gpu_download_global_energy() {
  if (!s_global_energy_dev.is_allocated()) return 0.0;
  double val = 0.0;
  CUDA_CHECK(cudaMemcpy(&val, s_global_energy_dev.data, sizeof(double),
             cudaMemcpyDeviceToHost));
  return val;
}

void gpu_scatter_zero_global_fock(unsigned int rmm_global_size, bool open) {
  if (!open) {
    if (!s_global_fock_dev.is_allocated() ||
        s_global_fock_dev.width != rmm_global_size) {
      s_global_fock_dev.resize(rmm_global_size, 1);
    }
    CUDA_CHECK(cudaMemsetAsync(s_global_fock_dev.data, 0,
                    rmm_global_size * sizeof(double), 0));
  } else {
    const unsigned int total = 2 * rmm_global_size;
    if (!s_global_fock_ab_dev.is_allocated() ||
        s_global_fock_ab_dev.width != total) {
      s_global_fock_ab_dev.resize(total, 1);
    }
    CUDA_CHECK(cudaMemsetAsync(s_global_fock_ab_dev.data, 0,
                    (size_t)total * sizeof(double), 0));
  }
}

void gpu_scatter_download_global_fock(double* host_dst,
                                      unsigned int rmm_global_size) {
  if (!s_global_fock_dev.is_allocated()) return;
  const size_t nbytes = (size_t)rmm_global_size * sizeof(double);
  if (rmm_global_size <= kPinnedStagingMaxElems) {
    if (!s_pinned_fock_host.is_allocated() ||
        s_pinned_fock_host.width != rmm_global_size) {
      s_pinned_fock_host.resize(rmm_global_size, 1);
    }
    CUDA_CHECK(cudaMemcpy(s_pinned_fock_host.data, s_global_fock_dev.data,
               nbytes, cudaMemcpyDeviceToHost));
    memcpy(host_dst, s_pinned_fock_host.data, nbytes);
  } else {
    CUDA_CHECK(cudaMemcpy(host_dst, s_global_fock_dev.data,
               nbytes, cudaMemcpyDeviceToHost));
  }
}

// Free the per-PointGroupGPU cudaTextureObject cache. Called from
// PointGroupGPU::deallocate() in partition.cpp via an opaque interface so
// partition.cpp does not need to include CUDA runtime headers.
void gpu_release_group_rmm_texture(unsigned long long& tex_handle,
                                   void*& tex_src) {
  if (tex_handle) {
    cudaDestroyTextureObject(static_cast<cudaTextureObject_t>(tex_handle));
    tex_handle = 0;
  }
  tex_src = nullptr;
}


void gpu_scatter_download_global_fock_open(double* host_dst_a,
                                           double* host_dst_b,
                                           unsigned int rmm_global_size) {
  if (!s_global_fock_ab_dev.is_allocated()) return;
  const unsigned int total = 2 * rmm_global_size;
  const size_t half_bytes = (size_t)rmm_global_size * sizeof(double);
  if (rmm_global_size <= kPinnedStagingMaxElems) {
    if (!s_pinned_fock_ab_host.is_allocated() ||
        s_pinned_fock_ab_host.width != total) {
      s_pinned_fock_ab_host.resize(total, 1);
    }
    CUDA_CHECK(cudaMemcpy(s_pinned_fock_ab_host.data, s_global_fock_ab_dev.data,
               2 * half_bytes, cudaMemcpyDeviceToHost));
    memcpy(host_dst_a, s_pinned_fock_ab_host.data, half_bytes);
    memcpy(host_dst_b, s_pinned_fock_ab_host.data + rmm_global_size, half_bytes);
  } else {
    CUDA_CHECK(cudaMemcpy(host_dst_a, s_global_fock_ab_dev.data,
               half_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host_dst_b, s_global_fock_ab_dev.data + rmm_global_size,
               half_bytes, cudaMemcpyDeviceToHost));
  }
}

void gpu_scatter_download_and_add_global_fock_open(
    double* dst_fock_a, double* dst_fock_b, unsigned int rmm_global_size) {
  if (!s_global_fock_ab_dev.is_allocated()) return;
  const unsigned int total = 2 * rmm_global_size;
  const size_t half_bytes = (size_t)rmm_global_size * sizeof(double);
  if (rmm_global_size <= kPinnedStagingMaxElems) {
    if (!s_pinned_fock_ab_host.is_allocated() ||
        s_pinned_fock_ab_host.width != total) {
      s_pinned_fock_ab_host.resize(total, 1);
    }
    CUDA_CHECK(cudaMemcpy(s_pinned_fock_ab_host.data, s_global_fock_ab_dev.data,
               2 * half_bytes, cudaMemcpyDeviceToHost));
    const double* src_a = s_pinned_fock_ab_host.data;
    const double* src_b = s_pinned_fock_ab_host.data + rmm_global_size;
    for (unsigned int i = 0; i < rmm_global_size; i++) {
      dst_fock_a[i] += src_a[i];
      dst_fock_b[i] += src_b[i];
    }
  } else {
    std::vector<double> tmp(total);
    CUDA_CHECK(cudaMemcpy(tmp.data(), s_global_fock_ab_dev.data,
               2 * half_bytes, cudaMemcpyDeviceToHost));
    const double* src_a = tmp.data();
    const double* src_b = tmp.data() + rmm_global_size;
    for (unsigned int i = 0; i < rmm_global_size; i++) {
      dst_fock_a[i] += src_a[i];
      dst_fock_b[i] += src_b[i];
    }
  }
}

//extern "C" void g2g_timer_sum_start_(const char* timer_name, unsigned int length_arg);
//extern "C" void g2g_timer_sum_stop_(const char* timer_name, unsigned int length_arg);
//extern "C" void g2g_timer_sum_pause_(const char* timer_name, unsigned int length_arg);

void gpu_set_variables(void) {
  int previous_device; cudaGetDevice(&previous_device);
  int gpu_devices = cudaGetGPUCount();
  for(int i = 0; i < gpu_devices; i++) {
    if(cudaSetDevice(i) != cudaSuccess)
      std::cout << "Error: can't set the device " << i << std::endl;
    CUDA_CHECK(cudaMemcpyToSymbol(gpu_normalization_factor, &fortran_vars.normalization_factor, sizeof(fortran_vars.normalization_factor), 0, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(gpu_atoms, &fortran_vars.atoms, sizeof(fortran_vars.atoms), 0, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(gpu_Iexch, &fortran_vars.iexch, sizeof(fortran_vars.iexch), 0, cudaMemcpyHostToDevice));
  }
  CUDA_CHECK(cudaSetDevice(previous_device));
  cudaAssertNoError("set_gpu_variables");
}

template<class T> void gpu_set_atom_positions(const HostMatrix<T>& m) {
  ++s_atom_pos_gen;
  int previous_device; cudaGetDevice(&previous_device);
  int gpu_devices = cudaGetGPUCount();
  for(int i = 0; i < gpu_devices; i++) {
    if(cudaSetDevice(i) != cudaSuccess)
      std::cout << "Error: can't set the device " << i << std::endl;
    CUDA_CHECK(cudaMemcpyToSymbol(gpu_atom_positions, m.data, m.bytes(), 0, cudaMemcpyHostToDevice));
  }
  CUDA_CHECK(cudaSetDevice(previous_device));
}

#if FULL_DOUBLE
template void gpu_set_atom_positions<double3>(const HostMatrix<double3>& m);
#else
template void gpu_set_atom_positions<float3>(const HostMatrix<float3>& m);
#endif

template<class scalar_type>
void PointGroupGPU<scalar_type>::solve_closed(
    Timers& timers,
    bool compute_rmm, bool lda, bool compute_forces, bool compute_energy,
    double& energy,    HostMatrix<double>& fort_forces_ms,
    int inner_threads, HostMatrix<double>& rmm_output_local,
    HostMatrix<double>& becke_dens, CDFTVars& my_cdft_vars){

  int device;
  CUDA_CHECK(cudaGetDevice(&device));
  current_device = device;

  /*** Computo sobre cada cubo ****/
  /** Compute this group's functions **/
  timers.functions.start_and_sync();
  compute_functions(compute_forces, !lda);
  timers.functions.pause_and_sync();

  uint group_m = this->total_functions();

  timers.density.start_and_sync();
  /** Load points from group (one-time upload — points[].weight is constant
   ** across all SCF iterations). **/
  if (!this->point_weights_gpu_cached.is_allocated() ||
      this->point_weights_gpu_cached.width != this->number_of_points) {
    HostMatrix<scalar_type> point_weights_cpu(this->number_of_points, 1);
    for (uint pi = 0; pi < this->number_of_points; ++pi) {
      point_weights_cpu(pi) = this->points[pi].weight;
    }
    this->point_weights_gpu_cached = point_weights_cpu;
  }
  CudaMatrix<scalar_type>& point_weights_gpu = this->point_weights_gpu_cached;

  dim3 threadBlock, threadGrid;
  /* compute density/factors */

  const int block_height= divUp(group_m, 2*DENSITY_BLOCK_SIZE);

  threadBlock = dim3(DENSITY_BLOCK_SIZE,1,1); // Hay que asegurarse que la cantidad de funciones este en rango
  threadGrid = dim3(this->number_of_points,block_height,1);

  // Reuse shared per-GPU-device scratch (monotonically sized so zero
  // per-group duplication and zero per-iter malloc/free churn).
  GpuDeviceScratch<base_scalar_type>& scratch = get_device_scratch(device);
  CudaMatrix<scalar_type>&               partial_densities_gpu = scratch.partial_densities_a;
  CudaMatrix< vec_type<scalar_type,4> >& dxyz_gpu              = scratch.dxyz_a;
  CudaMatrix< vec_type<scalar_type,4> >& dd1_gpu               = scratch.dd1_a;
  CudaMatrix< vec_type<scalar_type,4> >& dd2_gpu               = scratch.dd2_a;

  const size_t pd_elems =
      static_cast<size_t>(COALESCED_DIMENSION(this->number_of_points)) *
      static_cast<size_t>(block_height);
  ensure_scratch_elems(partial_densities_gpu, pd_elems);
  ensure_scratch_elems(dxyz_gpu, pd_elems);
  ensure_scratch_elems(dd1_gpu, pd_elems);
  ensure_scratch_elems(dd2_gpu, pd_elems);

#if USE_LIBXC
  CudaMatrix<scalar_type> accumulated_densities_gpu;
  CudaMatrix< vec_type<scalar_type,4> > dxyz_accum_gpu;
  CudaMatrix< vec_type<scalar_type,4> > dd1_accum_gpu;
  CudaMatrix< vec_type<scalar_type,4> > dd2_accum_gpu;

  accumulated_densities_gpu.resize(COALESCED_DIMENSION(this->number_of_points));
  dxyz_accum_gpu.resize(COALESCED_DIMENSION(this->number_of_points));
  dd1_accum_gpu.resize(COALESCED_DIMENSION(this->number_of_points));
  dd2_accum_gpu.resize(COALESCED_DIMENSION(this->number_of_points));
#endif

  //TODO: que libxc_gpu reciba estos datos para los kernels, asi todos usan lo mismo.
  const dim3 threadGrid_accumulate(divUp(this->number_of_points,DENSITY_ACCUM_BLOCK_SIZE),1,1);
  const dim3 threadBlock_accumulate(DENSITY_ACCUM_BLOCK_SIZE,1,1);

  CudaMatrix<scalar_type>& factors_gpu = scratch.factors_a;
  if (compute_rmm || compute_forces) {
    // gpu_accumulate_point unconditionally writes every factor[0..points-1]
    // (and the Libxc path writes every element via exchange_correlation +
    // accumulate_energy_and_forces), so pre-zeroing is dead work.
    ensure_scratch_elems(factors_gpu, this->number_of_points);
  }

  int transposed_width = COALESCED_DIMENSION(this->number_of_points);
  #define BLOCK_DIM 16
  dim3 transpose_grid(transposed_width / BLOCK_DIM, divUp((group_m),BLOCK_DIM), 1);
  dim3 transpose_threads(BLOCK_DIM, BLOCK_DIM, 1);

  // Reuse the per-group cached transposed buffers populated once in
  // compute_functions() when inGlobal. Otherwise (group too large for the
  // cache budget) fall back to a per-iter local transpose.
  CudaMatrix<scalar_type> function_values_transposed_local;
  CudaMatrix<vec_type<scalar_type,4> > gradient_values_transposed_local;
  scalar_type*   function_values_transposed_ptr;
  vec_type<scalar_type,4>* gradient_values_transposed_ptr = NULL;

  if (this->inGlobal && this->function_values_transposed_cached.is_allocated()) {
    function_values_transposed_ptr = this->function_values_transposed_cached.data;
    if (fortran_vars.do_forces || fortran_vars.gga) {
      gradient_values_transposed_ptr = this->gradient_values_transposed_cached.data;
    }
  } else {
    function_values_transposed_local.resize(group_m, COALESCED_DIMENSION(this->number_of_points));
    transpose<<<transpose_grid, transpose_threads>>> (function_values_transposed_local.data,
        function_values.data, COALESCED_DIMENSION(this->number_of_points), group_m);
    function_values_transposed_ptr = function_values_transposed_local.data;
    if (fortran_vars.do_forces || fortran_vars.gga) {
      gradient_values_transposed_local.resize( group_m,COALESCED_DIMENSION(this->number_of_points));
      transpose<<<transpose_grid, transpose_threads>>> (gradient_values_transposed_local.data,
          gradient_values.data, COALESCED_DIMENSION(this->number_of_points), group_m );
      gradient_values_transposed_ptr = gradient_values_transposed_local.data;
    }
  }
  
  // GPU-side gather of this group's local P from the once-per-solve global
  // packed-triangular buffer (s_global_rdm_dev). Replaces the CPU pack +
  // Host→Array round-trip. Layout: width = COALESCED_DIM(group_m), height =
  // group_m + DENSITY_BLOCK_SIZE; the gather writes only the symmetric
  // (group_m × group_m) block — padding rows/cols past group_m stay zero
  // after the one-shot memset on first allocation. The density kernel's
  // `i < m` + `(bj+j) ≤ i` guards keep it inside that block; the padding is
  // kept zeroed for the forces path (density_derivs), which is less strictly
  // guarded.
  const unsigned int rmm_width = COALESCED_DIMENSION(group_m);
  const unsigned int rmm_height = group_m + DENSITY_BLOCK_SIZE;
  CudaMatrix<scalar_type>& rdm_local_dev = this->rdm_local_dev_a_cached;
  if (!rdm_local_dev.is_allocated() ||
      rdm_local_dev.width != rmm_width || rdm_local_dev.height != rmm_height) {
    rdm_local_dev.resize(rmm_width, rmm_height);
    CUDA_CHECK(cudaMemsetAsync(rdm_local_dev.data, 0,
                    sizeof(scalar_type) * rmm_width * rmm_height, 0));
  }
  // Lazy upload of per-group bigs/rows/cols index tables (shared with the
  // scatter side further below).
  const unsigned int n_indexes = this->rmm_bigs.size();
  if (!this->rmm_bigs_gpu.is_allocated() && n_indexes > 0) {
    this->rmm_bigs_gpu.resize(n_indexes, 1);
    this->rmm_rows_gpu.resize(n_indexes, 1);
    this->rmm_cols_gpu.resize(n_indexes, 1);
    CUDA_CHECK(cudaMemcpy(this->rmm_bigs_gpu.data, this->rmm_bigs.data(),
               n_indexes * sizeof(unsigned int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(this->rmm_rows_gpu.data, this->rmm_rows.data(),
               n_indexes * sizeof(unsigned int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(this->rmm_cols_gpu.data, this->rmm_cols.data(),
               n_indexes * sizeof(unsigned int), cudaMemcpyHostToDevice));
  }
  if (n_indexes > 0) {
    dim3 gather_block(256);
    dim3 gather_grid((n_indexes + 255) / 256);
    gpu_gather_rdm<scalar_type><<<gather_grid, gather_block>>>(
        s_global_rdm_dev.data, this->rmm_bigs_gpu.data,
        this->rmm_rows_gpu.data, this->rmm_cols_gpu.data,
        rdm_local_dev.data, n_indexes, rmm_width);
    cudaAssertNoError("gpu_gather_rdm");
  }

  /*
   **********************************************************************
   * Pasando RDM (rmm) a texturas
   **********************************************************************
   */

  // Bind a cudaTextureObject_t directly to the gather output buffer via
  // cudaResourceTypePitch2D. Rebuilt only when the buffer pointer or
  // dimensions change (cudaMallocAsync may return a new ptr on resize).
  void* src = static_cast<void*>(rdm_local_dev.data);
  if (this->cached_tex == 0 ||
      this->cached_tex_src != src ||
      this->cached_rmm_w != rmm_width ||
      this->cached_rmm_h != rmm_height) {
    if (this->cached_tex) {
      cudaDestroyTextureObject(static_cast<cudaTextureObject_t>(this->cached_tex));
      this->cached_tex = 0;
    }
    cudaChannelFormatDesc channelDesc;
#if FULL_DOUBLE
    channelDesc = cudaCreateChannelDesc<int2>();
#else
    channelDesc = cudaCreateChannelDesc<float>();
#endif
    cudaResourceDesc resDesc{};
    resDesc.resType = cudaResourceTypePitch2D;
    resDesc.res.pitch2D.devPtr = src;
    resDesc.res.pitch2D.desc   = channelDesc;
    resDesc.res.pitch2D.width  = rmm_width;
    resDesc.res.pitch2D.height = rmm_height;
    resDesc.res.pitch2D.pitchInBytes = sizeof(scalar_type) * rmm_width;

    cudaTextureDesc texDesc{};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = 0;

    cudaTextureObject_t tex = 0;
    CUDA_CHECK(cudaCreateTextureObject(&tex, &resDesc, &texDesc, NULL));
    this->cached_tex     = static_cast<unsigned long long>(tex);
    this->cached_tex_src = src;
    this->cached_rmm_w = rmm_width;
    this->cached_rmm_h = rmm_height;
  }
  cudaTextureObject_t rmm_input_gpu_tex =
      static_cast<cudaTextureObject_t>(this->cached_tex);

#if USE_LIBXC
  fortran_vars.fexc = fortran_vars.func_coef[0];
#define libxc_init_param \
  fortran_vars.func_id, fortran_vars.func_coef, fortran_vars.nx_func, \
  fortran_vars.nc_func, fortran_vars.nsr_id, fortran_vars.screen, \
  XC_UNPOLARIZED
  LibxcProxy_cuda<scalar_type,4> libxcProxy_cuda(libxc_init_param);
#undef libxc_init_param
#endif

  // For CDFT and becke partitioning. Becke atomic densities are only read
  // after energy-only/force solves (never during SCF Fock builds).
  const bool do_becke = (fortran_vars.becke && compute_energy && !compute_rmm);
  CudaMatrix<scalar_type> becke_w_gpu;
  CudaMatrix<scalar_type> cdft_factors_gpu;
  if (((my_cdft_vars.do_chrg || my_cdft_vars.do_spin) && compute_rmm) ||
       do_becke) {
    becke_w_gpu.resize(fortran_vars.atoms * this->number_of_points);
    HostMatrix<scalar_type> becke_w_cpu(fortran_vars.atoms * this->number_of_points);

    for (unsigned int jpoint = 0; jpoint < this->number_of_points; jpoint++) {
      for (unsigned int iatom = 0; iatom < fortran_vars.atoms; iatom++) {
        becke_w_cpu(jpoint * fortran_vars.atoms + iatom) =
                          (scalar_type) this->points[jpoint].atom_weights(iatom);
     }
    }
    becke_w_gpu = becke_w_cpu;
  }

  if (compute_energy) {
#if USE_LIBXC
    CudaMatrix<scalar_type>& energy_gpu = scratch.energy;
    if (fortran_vars.use_libxc) {
      energy_gpu.resize(this->number_of_points);
    }
#endif

#define compute_parameters \
    rmm_input_gpu_tex, this->number_of_points, function_values_transposed_ptr, \
    gradient_values_transposed_ptr, hessian_values_transposed.data, group_m, partial_densities_gpu.data, dxyz_gpu.data, \
    dd1_gpu.data,dd2_gpu.data

#define accumulate_parameters \
    s_global_energy_dev.data, factors_gpu.data, point_weights_gpu.data, this->number_of_points, block_height, \
    partial_densities_gpu.data, dxyz_gpu.data, dd1_gpu.data, dd2_gpu.data, fortran_vars.fexc

    if (compute_forces || compute_rmm) {
      if (lda) {
        gpu_compute_density<scalar_type, true><<<threadGrid, threadBlock>>>(compute_parameters);
        gpu_accumulate_point<scalar_type, true, true, true><<<threadGrid_accumulate, threadBlock_accumulate>>> (accumulate_parameters);
      } else {
        gpu_compute_density<scalar_type, false><<<threadGrid, threadBlock>>>(compute_parameters);
#if USE_LIBXC
	      if (fortran_vars.use_libxc) {
	        // Accumulate the data for libxc
	        gpu_accumulate_point_for_libxc<scalar_type, true, true, false><<<threadGrid_accumulate, threadBlock_accumulate>>> (
		          point_weights_gpu.data, this->number_of_points, block_height,
		          partial_densities_gpu.data, dxyz_gpu.data, dd1_gpu.data, dd2_gpu.data,
		          accumulated_densities_gpu.data, dxyz_accum_gpu.data, dd1_accum_gpu.data, dd2_accum_gpu.data);

	        // Compute exc_corr and y2a with libxc GPU version.
	        libxc_exchange_correlation_gpu<scalar_type, true, true, false> (&libxcProxy_cuda,
	          	energy_gpu.data, factors_gpu.data, this->number_of_points,
	        	  accumulated_densities_gpu.data, dxyz_accum_gpu.data, dd1_accum_gpu.data, dd2_accum_gpu.data);

	        // Merge the results.
	        gpu_accumulate_energy_and_forces_from_libxc<scalar_type, true, true, false><<<threadGrid_accumulate, threadBlock_accumulate>>> (
	          	energy_gpu.data, factors_gpu.data, point_weights_gpu.data, this->number_of_points, accumulated_densities_gpu.data);
	      } else {
          gpu_accumulate_point<scalar_type, true, true, false><<<threadGrid_accumulate, threadBlock_accumulate>>> (accumulate_parameters);
	      }
#else
	      gpu_accumulate_point<scalar_type, true, true, false><<<threadGrid_accumulate, threadBlock_accumulate>>> (accumulate_parameters);
#endif
      }

      // Constrained DFT accumulation.
      if (my_cdft_vars.do_chrg) {
        cdft_factors_gpu.resize(my_cdft_vars.regions * this->number_of_points);
        cdft_factors_gpu.zero();

        CudaMatrix<uint> cdft_atoms(my_cdft_vars.atoms);
        CudaMatrix<uint> cdft_natom(my_cdft_vars.natom);

        gpu_cdft_factors<scalar_type><<<threadGrid_accumulate, threadBlock_accumulate>>>(
                                            cdft_factors_gpu.data, cdft_natom.data, 
                                            cdft_atoms.data,  point_weights_gpu.data,
                                            becke_w_gpu.data, this->number_of_points,
                                            fortran_vars.atoms, my_cdft_vars.regions, my_cdft_vars.max_nat);
      }
    } else {
      if (lda) {
        gpu_compute_density<scalar_type, true><<<threadGrid, threadBlock>>>(compute_parameters);
        gpu_accumulate_point<scalar_type, true, false, true><<<threadGrid_accumulate, threadBlock_accumulate>>> (accumulate_parameters);
      } else {
        gpu_compute_density<scalar_type, false><<<threadGrid, threadBlock>>>(compute_parameters);
#if USE_LIBXC
        if (fortran_vars.use_libxc) {
      	  // Accumulate the data.
	        gpu_accumulate_point_for_libxc<scalar_type, true, false, false><<<threadGrid_accumulate, threadBlock_accumulate>>> (
              point_weights_gpu.data, this->number_of_points, block_height, partial_densities_gpu.data,
              dxyz_gpu.data, dd1_gpu.data, dd2_gpu.data, accumulated_densities_gpu.data,
              dxyz_accum_gpu.data, dd1_accum_gpu.data, dd2_accum_gpu.data);
              
	        // Compute exc_corr and y2a with libxc GPU version.
	        libxc_exchange_correlation_gpu<scalar_type, true, true, false> (&libxcProxy_cuda,
            energy_gpu.data, factors_gpu.data, this->number_of_points, accumulated_densities_gpu.data,
            dxyz_accum_gpu.data, dd1_accum_gpu.data, dd2_accum_gpu.data);
	        // Merge the results.
	        gpu_accumulate_energy_and_forces_from_libxc<scalar_type, true, true, false><<<threadGrid_accumulate, threadBlock_accumulate>>> (
	          energy_gpu.data, factors_gpu.data, point_weights_gpu.data, this->number_of_points, accumulated_densities_gpu.data);
	      } else {
          gpu_accumulate_point<scalar_type, true, false, false><<<threadGrid_accumulate, threadBlock_accumulate>>>(accumulate_parameters);
        }
#else
        gpu_accumulate_point<scalar_type, true, false, false><<<threadGrid_accumulate, threadBlock_accumulate>>> (accumulate_parameters);
#endif
      }
    }
    cudaAssertNoError("compute_density");

#if USE_LIBXC
    if (fortran_vars.use_libxc) {
      HostMatrix<scalar_type> energy_cpu(energy_gpu);
      for (uint i = 0; i < this->number_of_points; i++) {
        energy += energy_cpu(i);
      }
    }
#else
    (void)energy;
#endif

    // Becke partitioning.
    if (do_becke) {
      CudaMatrix<scalar_type> becke_dens_gpu(fortran_vars.atoms * this->number_of_points);
      becke_dens_gpu.zero();
      gpu_compute_becke_cs<scalar_type><<<threadGrid_accumulate, threadBlock_accumulate>>>(becke_dens_gpu.data,
                                          partial_densities_gpu.data, point_weights_gpu.data, becke_w_gpu.data,
                                          this->number_of_points, fortran_vars.atoms, block_height);

      HostMatrix<scalar_type> becke_dens_cpu(becke_dens_gpu);
      for (unsigned int jpoint = 0; jpoint < this->number_of_points; jpoint++) {
        for (unsigned int iatom = 0; iatom < fortran_vars.atoms; iatom++) {
          becke_dens(iatom) += (double) becke_dens_cpu(jpoint * fortran_vars.atoms + iatom);
        }
      }
    }
  } else {
#undef compute_parameters
#undef accumulate_parameters

#define compute_parameters \
    rmm_input_gpu_tex,this->number_of_points,function_values_transposed_ptr,gradient_values_transposed_ptr,hessian_values_transposed.data,group_m,partial_densities_gpu.data,dxyz_gpu.data,dd1_gpu.data,dd2_gpu.data
#define accumulate_parameters \
    NULL,factors_gpu.data,point_weights_gpu.data,this->number_of_points,block_height,partial_densities_gpu.data,dxyz_gpu.data,dd1_gpu.data,dd2_gpu.data, fortran_vars.fexc
    if (lda)
    {
        gpu_compute_density<scalar_type, true><<<threadGrid, threadBlock>>>(compute_parameters);
        gpu_accumulate_point<scalar_type, false, true, true><<<threadGrid_accumulate, threadBlock_accumulate>>>(accumulate_parameters);
    }
    else
    {
        gpu_compute_density<scalar_type, false><<<threadGrid, threadBlock>>>(compute_parameters);
#if USE_LIBXC
        if (fortran_vars.use_libxc) {
	  // Accumulate the data.
	  gpu_accumulate_point_for_libxc<scalar_type, false, true, false><<<threadGrid_accumulate, threadBlock_accumulate>>> (point_weights_gpu.data,
            this->number_of_points, block_height,
	    partial_densities_gpu.data, dxyz_gpu.data, dd1_gpu.data, dd2_gpu.data,
	    accumulated_densities_gpu.data, dxyz_accum_gpu.data, dd1_accum_gpu.data, dd2_accum_gpu.data);

	  // Compute exc_corr and y2a with libxc GPU version.
	  libxc_exchange_correlation_gpu<scalar_type, false, true, false> (&libxcProxy_cuda,
	    NULL, factors_gpu.data, this->number_of_points,
	    accumulated_densities_gpu.data, dxyz_accum_gpu.data, dd1_accum_gpu.data, dd2_accum_gpu.data);

	  // Merge the results.
	  gpu_accumulate_energy_and_forces_from_libxc<scalar_type, false, true, false><<<threadGrid_accumulate, threadBlock_accumulate>>> (
	    NULL,factors_gpu.data, point_weights_gpu.data, this->number_of_points, accumulated_densities_gpu.data);
	} else {
    	  gpu_accumulate_point<scalar_type, false, true, false><<<threadGrid_accumulate, threadBlock_accumulate>>>(accumulate_parameters);
	}
#else
        gpu_accumulate_point<scalar_type, false, true, false><<<threadGrid_accumulate, threadBlock_accumulate>>>(accumulate_parameters);
#endif
    }
    if (my_cdft_vars.do_chrg) {
      cdft_factors_gpu.resize(my_cdft_vars.regions * this->number_of_points);
      cdft_factors_gpu.zero();

      CudaMatrix<uint> cdft_atoms(my_cdft_vars.atoms);
      CudaMatrix<uint> cdft_natom(my_cdft_vars.natom);    

      gpu_cdft_factors<scalar_type><<<threadGrid_accumulate, threadBlock_accumulate>>>(
                                          cdft_factors_gpu.data, cdft_natom.data, 
                                          cdft_atoms.data,  point_weights_gpu.data,
                                          becke_w_gpu.data, this->number_of_points,
                                          fortran_vars.atoms, my_cdft_vars.regions, my_cdft_vars.max_nat);
    }    
    cudaAssertNoError("compute_density");
  }
#undef compute_parameters
#undef accumulate_parameters

  timers.density.pause_and_sync();
  // Release local streaming transposes before forces/RMM allocate their own
  // buffers (reduces streaming peak VRAM by 5x single_matrix_cost).
  function_values_transposed_local.deallocate();
  gradient_values_transposed_local.deallocate();
  /* compute forces */
  if (compute_forces) {
    // The gather kernel wrote a symmetric buffer, so the cuArray copy made
    // above is already in the form density_derivs expects — no re-pack /
    // re-upload needed.

    timers.density_derivs.start_and_sync();
    const uint pts = this->number_of_points;
    CudaMatrixUInt nuc_gpu(this->func2local_nuc);  // TODO: esto en realidad se podria guardar una sola vez durante su construccion
    CudaMatrix<vec_type4> forces_gpu(this->total_nucleii());
    forces_gpu.zero();

    // Large groups: compute the diagonal-doubled weighting matrix W = F * RDM''
    // as one dense cuBLAS GEMM (full-GPU tiled, reads F once), then a single
    // fused per-basis-function reduction scatters straight into the nuclear
    // force with no [nuc x points] dd intermediate. Small groups stay on the
    // hand kernels below, where cuBLAS/launch overhead would lose.
    if (pts >= 1024 && group_m >= 32) {
      const int ld = COALESCED_DIMENSION(pts);
      CudaMatrix<scalar_type> rdmpp(group_m, group_m);
      CudaMatrix<scalar_type> wmat(ld, group_m);

      dim3 build_block(16, 16);
      dim3 build_grid(divUp((uint)group_m, 16u), divUp((uint)group_m, 16u));
      gpu_build_rdm_doubled_diag<scalar_type><<<build_grid, build_block>>>(
          rdm_local_dev.data, rdmpp.data, group_m, rmm_width);

      const scalar_type alpha = (scalar_type)1.0;
      const scalar_type beta = (scalar_type)0.0;
      // W[point, i] = sum_j F[point, j] * RDM''[j, i]   (points x m)
      cublas_gemm(get_cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                  (int)pts, (int)group_m, (int)group_m, &alpha,
                  function_values.data, ld, rdmpp.data, (int)group_m,
                  &beta, wmat.data, ld);

      // One block per basis function; reduces over points and atomic-scatters
      // -G_i into forces[nuc_i]. FORCE_BLOCK_SIZE is a power of two.
      gpu_forces_fused_gemm<scalar_type><<<group_m, FORCE_BLOCK_SIZE>>>(
          wmat.data, gradient_values.data, factors_gpu.data, nuc_gpu.data,
          forces_gpu.data, pts, group_m);
      cudaAssertNoError("forces_fused");
      timers.density_derivs.pause_and_sync();
    } else {
      dim3 threads = dim3(pts);
      threadBlock = dim3(DENSITY_DERIV_BLOCK_SIZE);
      threadGrid = divUp(threads, threadBlock);

      CudaMatrix<vec_type4> dd_gpu(COALESCED_DIMENSION(pts), this->total_nucleii()); dd_gpu.zero();
      gpu_compute_density_derivs<<<threadGrid, threadBlock>>>(
          rmm_input_gpu_tex, function_values.data, gradient_values.data, nuc_gpu.data, dd_gpu.data, pts, group_m, this->total_nucleii());
      cudaAssertNoError("density_derivs");
      timers.density_derivs.pause_and_sync();

      timers.forces.start_and_sync();
      threads = dim3(this->total_nucleii());
      threadBlock = dim3(FORCE_BLOCK_SIZE);
      threadGrid = divUp(threads, threadBlock);
      gpu_compute_forces<<<threadGrid, threadBlock>>>(
          pts, factors_gpu.data, dd_gpu.data, forces_gpu.data, this->total_nucleii());
      cudaAssertNoError("forces");
      timers.forces.pause_and_sync();
    }

    HostMatrix<vec_type4> forces_cpu(forces_gpu);

    for (uint i = 0; i < this->total_nucleii(); ++i) {
      vec_type4 atom_force = forces_cpu(i);
      uint global_nuc = this->local2global_nuc[i];
      fort_forces_ms(global_nuc, 0) += atom_force.x;
      fort_forces_ms(global_nuc, 1) += atom_force.y;
      fort_forces_ms(global_nuc, 2) += atom_force.z;

    }
  }

  timers.rmm.start_and_sync();
  /* compute RMM */
  if (compute_rmm) {
    threadBlock = dim3(RMM_BLOCK_SIZE_XY, RMM_BLOCK_SIZE_XY);
    uint blocksPerRow = divUp(group_m, RMM_BLOCK_SIZE_XY);
    // Only use enough blocks for lower triangle
    threadGrid = dim3(blocksPerRow*(blocksPerRow+1)/2);

    CudaMatrix<scalar_type>& rmm_output_gpu = scratch.rmm_output;
    ensure_scratch_elems(
        rmm_output_gpu,
        static_cast<size_t>(COALESCED_DIMENSION(group_m)) * group_m);
    // Both gpu_update_rmm and cublas_gemm (beta=0) overwrite all entries read
    // by gpu_scatter_rmm, so pre-zeroing is dead work.


    // Adds CDFT terms to RMM factors.
    CudaMatrix<scalar_type> cdft_Vc;
    if (my_cdft_vars.do_chrg) {
      HostMatrix<scalar_type> cdft_Vc_cpu(my_cdft_vars.regions);

      cdft_Vc.resize(my_cdft_vars.regions);
      for (unsigned int i = 0; i < my_cdft_vars.regions; i++) {
        cdft_Vc_cpu(i) = (scalar_type) my_cdft_vars.Vc(i);
      }
      cdft_Vc = cdft_Vc_cpu;
   
      gpu_cdft_factors_accum<scalar_type><<<threadGrid_accumulate, threadBlock_accumulate>>>(
                                                  cdft_factors_gpu.data, this->number_of_points,
                                                  my_cdft_vars.regions, cdft_Vc.data, factors_gpu.data);
    }


    // For calls with a single block (pretty common with cubes) don't bother doing the arithmetic to get block position in the matrix
    if (blocksPerRow > 1) {
      static const char* off = getenv("LIO_RMM_CUBLAS");
      if (off && off[0] == '0') {
        gpu_update_rmm<scalar_type,true><<<threadGrid, threadBlock>>>(factors_gpu.data, this->number_of_points,
                                                                      rmm_output_gpu.data, function_values.data,
                                                                      group_m);
      } else {
        gpu_update_rmm_cublas<scalar_type>(factors_gpu.data, this->number_of_points,
                                           rmm_output_gpu.data, function_values.data,
                                           group_m, COALESCED_DIMENSION(this->number_of_points),
                                           COALESCED_DIMENSION(group_m),
                                           scratch.rmm_scaled_scratch);
      }
    } else {
        gpu_update_rmm<scalar_type,false><<<threadGrid, threadBlock>>>(factors_gpu.data, this->number_of_points,
                                                                       rmm_output_gpu.data, function_values.data,
                                                                       group_m);
    }

    cudaAssertNoError("update_rmm");

    /*** Scatter local Fock to global packed Fock on GPU. Index tables
     *** (bigs/rows/cols) were already uploaded by the gather block above. */
    if (n_indexes > 0) {
      dim3 scatter_block(256);
      dim3 scatter_grid((n_indexes + 255) / 256);
      gpu_scatter_rmm<scalar_type><<<scatter_grid, scatter_block>>>(
          rmm_output_gpu.data, this->rmm_bigs_gpu.data,
          this->rmm_rows_gpu.data, this->rmm_cols_gpu.data,
          s_global_fock_dev.data, n_indexes, rmm_width);
      cudaAssertNoError("gpu_scatter_rmm");
    }
  }
  timers.rmm.pause_and_sync();

  /* clear per-group buffers when not cached in global memory */
  if (!(this->inGlobal)) {
    function_values.deallocate();
    gradient_values.deallocate();
    hessian_values_transposed.deallocate();
    rmm_bigs_gpu.deallocate();
    rmm_rows_gpu.deallocate();
    rmm_cols_gpu.deallocate();
    point_weights_gpu_cached.deallocate();
    gpu_release_group_rmm_texture(this->cached_tex, this->cached_tex_src);
    this->cached_rmm_w = 0;
    this->cached_rmm_h = 0;
    rdm_local_dev_a_cached.deallocate();
    this->open_gemm_layout = false;
  }
}

//======================
// OPENSHELL
//======================

template<class scalar_type>
void PointGroupGPU<scalar_type>::solve_opened(
    Timers& timers, bool compute_rmm, bool lda, bool compute_forces,
    bool compute_energy, double& energy,
    HostMatrix<double>& fort_forces_ms, HostMatrix<double>& rmm_output_local_a,
    HostMatrix<double>& rmm_output_local_b, HostMatrix<double>& becke_dens,
    HostMatrix<double>& becke_spin, CDFTVars& my_cdft_vars){

  int device;
  CUDA_CHECK(cudaGetDevice(&device));
  current_device = device;

  /*** Computo sobre cada cubo ****/
  /** Compute this group's functions **/
  timers.functions.start_and_sync();
  compute_functions(compute_forces, !lda);
  timers.functions.pause_and_sync();

  uint group_m = this->total_functions();

  timers.density.start_and_sync();
  /** Load points from group (one-time upload — points[].weight is constant
   ** across all SCF iterations). **/
  if (!this->point_weights_gpu_cached.is_allocated() ||
      this->point_weights_gpu_cached.width != this->number_of_points) {
    HostMatrix<scalar_type> point_weights_cpu(this->number_of_points, 1);
    for (uint pi = 0; pi < this->number_of_points; ++pi) {
      point_weights_cpu(pi) = this->points[pi].weight;
    }
    this->point_weights_gpu_cached = point_weights_cpu;
  }
  CudaMatrix<scalar_type>& point_weights_gpu = this->point_weights_gpu_cached;

  dim3 threadBlock, threadGrid;
  const int block_height= divUp(group_m,2*DENSITY_BLOCK_SIZE);

  // This makes sure the amount of functions fits within range.
  threadBlock = dim3(DENSITY_BLOCK_SIZE,1,1);
  threadGrid = dim3(this->number_of_points,block_height,1);

  // Reuse shared per-GPU-device scratch (closed-shell mirror — see solve_closed).
  GpuDeviceScratch<base_scalar_type>& scratch = get_device_scratch(device);
  CudaMatrix<scalar_type>& factors_a_gpu = scratch.factors_a;
  CudaMatrix<scalar_type>& factors_b_gpu = scratch.factors_b;

  // Gradients (dxyz) and Hessians (dd1,dd2) for alpha/beta.
  CudaMatrix<scalar_type>&              partial_densities_a_gpu = scratch.partial_densities_a;
  CudaMatrix<vec_type<scalar_type,4> >& dxyz_a_gpu              = scratch.dxyz_a;
  CudaMatrix<vec_type<scalar_type,4> >& dd1_a_gpu               = scratch.dd1_a;
  CudaMatrix<vec_type<scalar_type,4> >& dd2_a_gpu               = scratch.dd2_a;

  CudaMatrix<scalar_type>&              partial_densities_b_gpu = scratch.partial_densities_b;
  CudaMatrix<vec_type<scalar_type,4> >& dxyz_b_gpu              = scratch.dxyz_b;
  CudaMatrix<vec_type<scalar_type,4> >& dd1_b_gpu               = scratch.dd1_b;
  CudaMatrix<vec_type<scalar_type,4> >& dd2_b_gpu               = scratch.dd2_b;

  const bool use_gemm_density = this->open_gemm_layout;
  const bool use_warp_density = (!use_gemm_density && group_m <= (uint)WARP_SIZE && !compute_forces);

  // Matrix transpose is only needed by the warp / legacy density kernels; the
  // cuBLAS GEMM open-shell density path consumes un-transposed gradient_values
  // (with F packed into .w) and un-transposed hessian_values directly.
  CudaMatrix<scalar_type> function_values_transposed_local;
  CudaMatrix<vec_type<scalar_type,4> > gradient_values_transposed_local;
  scalar_type*   function_values_transposed_ptr = NULL;
  vec_type<scalar_type,4>* gradient_values_transposed_ptr = NULL;

  const unsigned int lda_p = COALESCED_DIMENSION(this->number_of_points);
  if (!use_gemm_density) {
    int transposed_width = (int)lda_p;
    #ifndef BLOCK_DIM
    #define BLOCK_DIM 16
    #endif
    dim3 transpose_grid(transposed_width / BLOCK_DIM, divUp((group_m),BLOCK_DIM));
    dim3 transpose_threads(BLOCK_DIM, BLOCK_DIM, 1);

    if (this->inGlobal && this->function_values_transposed_cached.is_allocated()) {
      function_values_transposed_ptr = this->function_values_transposed_cached.data;
      if (fortran_vars.do_forces || fortran_vars.gga) {
        gradient_values_transposed_ptr = this->gradient_values_transposed_cached.data;
      }
    } else {
      function_values_transposed_local.resize(group_m, lda_p);
      transpose<<<transpose_grid, transpose_threads>>> (function_values_transposed_local.data, function_values.data, lda_p, group_m);
      function_values_transposed_ptr = function_values_transposed_local.data;
      if (fortran_vars.do_forces || fortran_vars.gga) {
        gradient_values_transposed_local.resize(group_m, lda_p);
        transpose<<<transpose_grid, transpose_threads>>> (gradient_values_transposed_local.data, gradient_values.data, lda_p, group_m);
        gradient_values_transposed_ptr = gradient_values_transposed_local.data;
      }
    }
  }

  // For the GEMM density path, chunk over points to bound scratch to ~32 MB,
  // and split the basis contraction loop across `eff_block_height` rows so
  // small chunks still saturate all SMs (gpu_accumulate_point_open sums them
  // for free).
  unsigned int gemm_p_chunk = this->number_of_points;
  int eff_block_height = block_height;
  if (use_gemm_density) {
    const unsigned int max_scratch_bytes = 32u * 1024u * 1024u;
    unsigned int p_cap = max_scratch_bytes / (8u * group_m * (unsigned int)sizeof(scalar_type));
    p_cap &= ~31u;
    if (p_cap < 128u) p_cap = 128u;
    gemm_p_chunk = p_cap;
    const unsigned int p_nom =
        (this->number_of_points < gemm_p_chunk) ? this->number_of_points : gemm_p_chunk;
    unsigned int split_m = divUp(240u, divUp(p_nom, 64u));
    const unsigned int max_split_m = divUp(group_m, 32u);
    if (split_m > 8u) split_m = 8u;
    if (split_m > max_split_m) split_m = max_split_m;
    if (split_m < 1u) split_m = 1u;
    eff_block_height = (int)split_m;
  }

  const size_t pd_elems =
      static_cast<size_t>(lda_p) * static_cast<size_t>(eff_block_height);
  ensure_scratch_elems(partial_densities_a_gpu, pd_elems);
  ensure_scratch_elems(dxyz_a_gpu, pd_elems);
  ensure_scratch_elems(dd1_a_gpu, pd_elems);
  ensure_scratch_elems(dd2_a_gpu, pd_elems);

  ensure_scratch_elems(partial_densities_b_gpu, pd_elems);
  ensure_scratch_elems(dxyz_b_gpu, pd_elems);
  ensure_scratch_elems(dd1_b_gpu, pd_elems);
  ensure_scratch_elems(dd2_b_gpu, pd_elems);

  const dim3 threadGrid_accumulate(divUp(this->number_of_points,DENSITY_ACCUM_BLOCK_SIZE),1,1);
  const dim3 threadBlock_accumulate(DENSITY_ACCUM_BLOCK_SIZE,1,1);

  if (compute_rmm || compute_forces) {
    // gpu_accumulate_point_open unconditionally writes every
    // factor_a/b[0..points-1], so pre-zeroing is dead work.
    ensure_scratch_elems(factors_a_gpu, this->number_of_points);
    ensure_scratch_elems(factors_b_gpu, this->number_of_points);
  }

  // GPU-side fused alpha+beta gather from the once-per-solve global P
  // buffers (see s_global_rdm_ab_dev):
  //  - use_warp_density (m <= 32, !forces): interleaved symmetric vec2
  //  - use_gemm_density (m >  32, !forces, GGA): column-major [S_a | S_b]
  //  - else (forces / LDA): separate buffers + texture objects
  const unsigned int rmm_width = COALESCED_DIMENSION(group_m);
  const unsigned int rmm_height = group_m + DENSITY_BLOCK_SIZE;
  const unsigned int n_indexes = this->rmm_bigs.size();
  if (!this->rmm_bigs_gpu.is_allocated() && n_indexes > 0) {
    this->rmm_bigs_gpu.resize(n_indexes, 1);
    this->rmm_rows_gpu.resize(n_indexes, 1);
    this->rmm_cols_gpu.resize(n_indexes, 1);
    CUDA_CHECK(cudaMemcpy(this->rmm_bigs_gpu.data, this->rmm_bigs.data(),
               n_indexes * sizeof(unsigned int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(this->rmm_rows_gpu.data, this->rmm_rows.data(),
               n_indexes * sizeof(unsigned int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(this->rmm_cols_gpu.data, this->rmm_cols.data(),
               n_indexes * sizeof(unsigned int), cudaMemcpyHostToDevice));
  }

  CudaMatrix< vec_type<scalar_type, 2> >& rdm_local_dev_ab =
      this->rdm_local_dev_ab_cached;
  CudaMatrix<scalar_type>& rdm_local_dev_a = this->rdm_local_dev_a_cached;
  cudaTextureObject_t rmm_input_gpu_tex = 0;
  cudaTextureObject_t rmm_input_gpu_tex2 = 0;
  const unsigned int rmm_global_size =
      fortran_vars.m * (fortran_vars.m + 1) / 2;

  if (use_warp_density) {
    if (!rdm_local_dev_ab.is_allocated() ||
        rdm_local_dev_ab.width != WARP_SIZE ||
        rdm_local_dev_ab.height != group_m) {
      rdm_local_dev_ab.resize(WARP_SIZE, group_m);
      CUDA_CHECK(cudaMemsetAsync(rdm_local_dev_ab.data, 0,
                      sizeof(vec_type<scalar_type, 2>) * (size_t)WARP_SIZE * group_m, 0));
    }
    if (n_indexes > 0) {
      dim3 gather_block(256);
      if (s_fused_zero_and_mapped_rdm) {
        const unsigned int max_work =
            (rmm_global_size > n_indexes) ? rmm_global_size : n_indexes;
        dim3 gather_grid((max_work + 255) / 256);
        gpu_gather_rdm_open_vec2<scalar_type, true><<<gather_grid, gather_block>>>(
            s_mapped_rdm_ab.dev_ptr,
            s_mapped_rdm_ab.dev_ptr + rmm_global_size,
            this->rmm_bigs_gpu.data, this->rmm_rows_gpu.data,
            this->rmm_cols_gpu.data,
            rdm_local_dev_ab.data,
            n_indexes, WARP_SIZE,
            s_global_fock_ab_dev.data,
            s_global_fock_ab_dev.data + rmm_global_size,
            rmm_global_size);
        s_fused_zero_and_mapped_rdm = false;
      } else {
        dim3 gather_grid((n_indexes + 255) / 256);
        gpu_gather_rdm_open_vec2<scalar_type, false><<<gather_grid, gather_block>>>(
            s_global_rdm_ab_dev.data,
            s_global_rdm_ab_dev.data + rmm_global_size,
            this->rmm_bigs_gpu.data, this->rmm_rows_gpu.data,
            this->rmm_cols_gpu.data,
            rdm_local_dev_ab.data,
            n_indexes, WARP_SIZE);
      }
      cudaAssertNoError("gpu_gather_rdm_open_vec2");
    }
  } else if (use_gemm_density) {
    // Reuse rdm_local_dev_a_cached to hold column-major [S_a | S_b] of shape
    // (rmm_width x 2*group_m).
    if (!rdm_local_dev_a.is_allocated() ||
        rdm_local_dev_a.width != rmm_width ||
        rdm_local_dev_a.height != 2 * group_m) {
      rdm_local_dev_a.resize(rmm_width, 2 * group_m);
      CUDA_CHECK(cudaMemsetAsync(rdm_local_dev_a.data, 0,
                      sizeof(scalar_type) * (size_t)rmm_width * 2 * group_m, 0));
    }
    if (n_indexes > 0) {
      dim3 gather_block(256);
      dim3 gather_grid((n_indexes + 255) / 256);
      gpu_gather_rdm_open_sym<scalar_type><<<gather_grid, gather_block>>>(
          s_global_rdm_ab_dev.data,
          s_global_rdm_ab_dev.data + rmm_global_size,
          this->rmm_bigs_gpu.data, this->rmm_rows_gpu.data,
          this->rmm_cols_gpu.data,
          rdm_local_dev_a.data,
          n_indexes, rmm_width, group_m);
      cudaAssertNoError("gpu_gather_rdm_open_sym");
    }
  } else {
    CudaMatrix<scalar_type>& rdm_local_dev_b = this->rdm_local_dev_b_cached;
    if (!rdm_local_dev_a.is_allocated() ||
        rdm_local_dev_a.width != rmm_width || rdm_local_dev_a.height != rmm_height) {
      rdm_local_dev_a.resize(rmm_width, rmm_height);
      CUDA_CHECK(cudaMemsetAsync(rdm_local_dev_a.data, 0,
                      sizeof(scalar_type) * rmm_width * rmm_height, 0));
    }
    if (!rdm_local_dev_b.is_allocated() ||
        rdm_local_dev_b.width != rmm_width || rdm_local_dev_b.height != rmm_height) {
      rdm_local_dev_b.resize(rmm_width, rmm_height);
      CUDA_CHECK(cudaMemsetAsync(rdm_local_dev_b.data, 0,
                      sizeof(scalar_type) * rmm_width * rmm_height, 0));
    }
    if (n_indexes > 0) {
      dim3 gather_block(256);
      dim3 gather_grid((n_indexes + 255) / 256);
      gpu_gather_rdm_open<scalar_type><<<gather_grid, gather_block>>>(
          s_global_rdm_ab_dev.data,
          s_global_rdm_ab_dev.data + rmm_global_size,
          this->rmm_bigs_gpu.data, this->rmm_rows_gpu.data,
          this->rmm_cols_gpu.data,
          rdm_local_dev_a.data, rdm_local_dev_b.data,
          n_indexes, rmm_width);
      cudaAssertNoError("gpu_gather_rdm_open");
    }

    // Bind cudaTextureObject_ts directly to the gather output buffers via
    // cudaResourceTypePitch2D. Rebuilt only when a buffer pointer or the
    // dimensions change (cudaMallocAsync may return a new ptr on resize).
    void* src_a = static_cast<void*>(rdm_local_dev_a.data);
    void* src_b = static_cast<void*>(rdm_local_dev_b.data);
    if (this->cached_tex == 0 || this->cached_tex_b == 0 ||
        this->cached_tex_src   != src_a ||
        this->cached_tex_src_b != src_b ||
        this->cached_rmm_w != rmm_width ||
        this->cached_rmm_h != rmm_height) {
      if (this->cached_tex) {
        cudaDestroyTextureObject(static_cast<cudaTextureObject_t>(this->cached_tex));
        this->cached_tex = 0;
      }
      if (this->cached_tex_b) {
        cudaDestroyTextureObject(static_cast<cudaTextureObject_t>(this->cached_tex_b));
        this->cached_tex_b = 0;
      }

      cudaChannelFormatDesc channelDesc;
#if FULL_DOUBLE
      channelDesc = cudaCreateChannelDesc<int2>();
#else
      channelDesc = cudaCreateChannelDesc<float>();
#endif
      cudaResourceDesc resDesc1{}, resDesc2{};
      resDesc1.resType = cudaResourceTypePitch2D;
      resDesc1.res.pitch2D.devPtr = src_a;
      resDesc1.res.pitch2D.desc   = channelDesc;
      resDesc1.res.pitch2D.width  = rmm_width;
      resDesc1.res.pitch2D.height = rmm_height;
      resDesc1.res.pitch2D.pitchInBytes = sizeof(scalar_type) * rmm_width;
      resDesc2 = resDesc1;
      resDesc2.res.pitch2D.devPtr = src_b;

      cudaTextureDesc texDesc{};
      texDesc.addressMode[0] = cudaAddressModeClamp;
      texDesc.addressMode[1] = cudaAddressModeClamp;
      texDesc.filterMode = cudaFilterModePoint;
      texDesc.readMode = cudaReadModeElementType;
      texDesc.normalizedCoords = 0;

      cudaTextureObject_t tex_a = 0, tex_b = 0;
      CUDA_CHECK(cudaCreateTextureObject(&tex_a, &resDesc1, &texDesc, NULL));
      CUDA_CHECK(cudaCreateTextureObject(&tex_b, &resDesc2, &texDesc, NULL));
      this->cached_tex       = static_cast<unsigned long long>(tex_a);
      this->cached_tex_b     = static_cast<unsigned long long>(tex_b);
      this->cached_tex_src   = src_a;
      this->cached_tex_src_b = src_b;
      this->cached_rmm_w = rmm_width;
      this->cached_rmm_h = rmm_height;
    }
    rmm_input_gpu_tex  = static_cast<cudaTextureObject_t>(this->cached_tex);
    rmm_input_gpu_tex2 = static_cast<cudaTextureObject_t>(this->cached_tex_b);
  }

  // For CDFT and becke partitioning. Becke atomic densities are only read
  // after energy-only/force solves (never during SCF Fock builds).
  const bool do_becke = (fortran_vars.becke && compute_energy && !compute_rmm);
  CudaMatrix<scalar_type> becke_w_gpu;
  CudaMatrix<scalar_type> cdft_factors_gpu;
  if (((my_cdft_vars.do_chrg || my_cdft_vars.do_spin) && compute_rmm) ||
      do_becke) {
    becke_w_gpu.resize(fortran_vars.atoms * this->number_of_points);
    HostMatrix<scalar_type> becke_w_cpu(fortran_vars.atoms * this->number_of_points);

    for (unsigned int jpoint = 0; jpoint < this->number_of_points; jpoint++) {
      for (unsigned int iatom = 0; iatom < fortran_vars.atoms; iatom++) {
        becke_w_cpu(jpoint * fortran_vars.atoms + iatom) =
                          (scalar_type) this->points[jpoint].atom_weights(iatom);
    }
    }
    becke_w_gpu = becke_w_cpu;
  }

  auto launch_density_opened = [&]() {
    if (use_warp_density) {
      dim3 warp_block(DENSITY_OPEN_WARPS_PER_BLOCK * WARP_SIZE, 1, 1);
      dim3 warp_grid(divUp(this->number_of_points, (uint)DENSITY_OPEN_WARPS_PER_BLOCK), 1, 1);
      gpu_compute_density_opened_warp<scalar_type, false><<<warp_grid, warp_block>>>(
          rdm_local_dev_ab.data,
          this->number_of_points, function_values_transposed_ptr,
          gradient_values_transposed_ptr, hessian_values_transposed.data, group_m,
          partial_densities_a_gpu.data, dxyz_a_gpu.data, dd1_a_gpu.data, dd2_a_gpu.data,
          partial_densities_b_gpu.data, dxyz_b_gpu.data, dd1_b_gpu.data, dd2_b_gpu.data);
    } else if (use_gemm_density) {
      cublasHandle_t h = get_cublas_handle();
      const scalar_type alpha = (scalar_type)1.0;
      const scalar_type beta = (scalar_type)0.0;
      const scalar_type* B_base =
          reinterpret_cast<const scalar_type*>(gradient_values.data);
      const unsigned int ldb = 4u * lda_p;
      for (unsigned int p_start = 0; p_start < this->number_of_points;
           p_start += gemm_p_chunk) {
        unsigned int chunk_pts = this->number_of_points - p_start;
        if (chunk_pts > gemm_p_chunk) chunk_pts = gemm_p_chunk;
        const unsigned int ldc_pts = COALESCED_DIMENSION(chunk_pts);
        const size_t need_elems = (size_t)4u * ldc_pts * 2u * group_m;
        if (!s_density_gemm_scratch.is_allocated() ||
            s_density_gemm_scratch.elements() < need_elems) {
          s_density_gemm_scratch.resize((unsigned int)need_elems, 1);
        }
        cublas_gemm(h, CUBLAS_OP_N, CUBLAS_OP_N,
                    (int)(4u * chunk_pts), (int)(2u * group_m), (int)group_m,
                    &alpha,
                    B_base + (size_t)4u * p_start, (int)ldb,
                    rdm_local_dev_a.data, (int)rmm_width,
                    &beta,
                    s_density_gemm_scratch.data, (int)(4u * ldc_pts));
        const dim3 cblock(64, 1, 1);
        const dim3 cgrid(divUp(chunk_pts, 64u), (unsigned int)eff_block_height, 1);
        gpu_contract_density_opened_gemm<scalar_type><<<cgrid, cblock>>>(
            gradient_values.data,
            hessian_values_transposed.data,
            reinterpret_cast<const vec_type<scalar_type, 4>*>(s_density_gemm_scratch.data),
            this->number_of_points, p_start, chunk_pts, lda_p, ldc_pts,
            group_m, (unsigned int)eff_block_height,
            partial_densities_a_gpu.data, dxyz_a_gpu.data, dd1_a_gpu.data, dd2_a_gpu.data,
            partial_densities_b_gpu.data, dxyz_b_gpu.data, dd1_b_gpu.data, dd2_b_gpu.data);
      }
    } else if (group_m <= (uint)DENSITY_BLOCK_SIZE) {
      gpu_compute_density_opened<scalar_type, false, true><<<threadGrid, threadBlock>>>(
          rmm_input_gpu_tex, rmm_input_gpu_tex2,
          this->number_of_points, function_values_transposed_ptr,
          gradient_values_transposed_ptr, hessian_values_transposed.data, group_m,
          partial_densities_a_gpu.data, dxyz_a_gpu.data, dd1_a_gpu.data, dd2_a_gpu.data,
          partial_densities_b_gpu.data, dxyz_b_gpu.data, dd1_b_gpu.data, dd2_b_gpu.data);
    } else {
      gpu_compute_density_opened<scalar_type, false, false><<<threadGrid, threadBlock>>>(
          rmm_input_gpu_tex, rmm_input_gpu_tex2,
          this->number_of_points, function_values_transposed_ptr,
          gradient_values_transposed_ptr, hessian_values_transposed.data, group_m,
          partial_densities_a_gpu.data, dxyz_a_gpu.data, dd1_a_gpu.data, dd2_a_gpu.data,
          partial_densities_b_gpu.data, dxyz_b_gpu.data, dd1_b_gpu.data, dd2_b_gpu.data);
    }
  };

  if (compute_energy) {
    (void)energy;
    if (compute_forces || compute_rmm) {
      launch_density_opened();
      gpu_accumulate_point_open<scalar_type, true, true, false><<<threadGrid_accumulate, threadBlock_accumulate>>> (
             s_global_energy_dev.data,
             factors_a_gpu.data, factors_b_gpu.data, point_weights_gpu.data,this->number_of_points,eff_block_height,
             partial_densities_a_gpu.data, dxyz_a_gpu.data, dd1_a_gpu.data, dd2_a_gpu.data,
             partial_densities_b_gpu.data, dxyz_b_gpu.data, dd1_b_gpu.data, dd2_b_gpu.data, fortran_vars.fexc);
      if (my_cdft_vars.do_chrg || my_cdft_vars.do_spin ) {        
        cdft_factors_gpu.resize(my_cdft_vars.regions * this->number_of_points);
        cdft_factors_gpu.zero();

        CudaMatrix<uint> cdft_atoms(my_cdft_vars.atoms);
        CudaMatrix<uint> cdft_natom(my_cdft_vars.natom);    

        gpu_cdft_factors<scalar_type><<<threadGrid_accumulate, threadBlock_accumulate>>>(
                                            cdft_factors_gpu.data, cdft_natom.data, 
                                            cdft_atoms.data,  point_weights_gpu.data,
                                            becke_w_gpu.data, this->number_of_points,
                                            fortran_vars.atoms, my_cdft_vars.regions, my_cdft_vars.max_nat);
      }
    } else {
      launch_density_opened();
      gpu_accumulate_point_open<scalar_type, true, false, false><<<threadGrid_accumulate, threadBlock_accumulate>>> (
             s_global_energy_dev.data, NULL, NULL, point_weights_gpu.data,
             this->number_of_points, eff_block_height,
             partial_densities_a_gpu.data, dxyz_a_gpu.data, dd1_a_gpu.data, dd2_a_gpu.data,
             partial_densities_b_gpu.data, dxyz_b_gpu.data, dd1_b_gpu.data, dd2_b_gpu.data, fortran_vars.fexc);
    }
    cudaAssertNoError("compute_density");

     // Becke partitioning.
     if (do_becke) {   
      CudaMatrix<scalar_type> becke_dens_gpu(fortran_vars.atoms * this->number_of_points);
      CudaMatrix<scalar_type> becke_spin_gpu(fortran_vars.atoms * this->number_of_points);
      becke_dens_gpu.zero();
      becke_spin_gpu.zero();
      gpu_compute_becke_os<scalar_type><<<threadGrid_accumulate, threadBlock_accumulate>>>
                          (becke_dens_gpu.data, becke_spin_gpu.data, partial_densities_a_gpu.data,
                           partial_densities_b_gpu.data, point_weights_gpu.data, becke_w_gpu.data,
                           this->number_of_points, fortran_vars.atoms, eff_block_height);

      HostMatrix<scalar_type> becke_dens_cpu(becke_dens_gpu);
      HostMatrix<scalar_type> becke_spin_cpu(becke_spin_gpu);
      for (unsigned int jpoint = 0; jpoint < this->number_of_points; jpoint++) {
        for (unsigned int iatom = 0; iatom < fortran_vars.atoms; iatom++) {
          becke_dens(iatom) += (double) becke_dens_cpu(jpoint * fortran_vars.atoms + iatom);
          becke_spin(iatom) += (double) becke_spin_cpu(jpoint * fortran_vars.atoms + iatom);
        }
      }
    }
  } else {
    launch_density_opened();
    gpu_accumulate_point_open<scalar_type, false, true, false><<<threadGrid_accumulate, threadBlock_accumulate>>> (
           NULL,
           factors_a_gpu.data, factors_b_gpu.data, point_weights_gpu.data,this->number_of_points,eff_block_height,
           partial_densities_a_gpu.data, dxyz_a_gpu.data, dd1_a_gpu.data, dd2_a_gpu.data,
           partial_densities_b_gpu.data, dxyz_b_gpu.data, dd1_b_gpu.data, dd2_b_gpu.data, fortran_vars.fexc);

    if (my_cdft_vars.do_chrg || my_cdft_vars.do_spin ) {           
      cdft_factors_gpu.resize(my_cdft_vars.regions * this->number_of_points);
      cdft_factors_gpu.zero();

      CudaMatrix<uint> cdft_atoms(my_cdft_vars.atoms);
      CudaMatrix<uint> cdft_natom(my_cdft_vars.natom);    

      gpu_cdft_factors<scalar_type><<<threadGrid_accumulate, threadBlock_accumulate>>>(
                                          cdft_factors_gpu.data, cdft_natom.data, 
                                          cdft_atoms.data,  point_weights_gpu.data,
                                          becke_w_gpu.data, this->number_of_points,
                                          fortran_vars.atoms, my_cdft_vars.regions, my_cdft_vars.max_nat);
    }
    cudaAssertNoError("compute_density");
  }

  timers.density.pause_and_sync();
  // Release local streaming transposes before forces/RMM allocate their own
  // buffers (reduces streaming peak VRAM by 5x single_matrix_cost).
  function_values_transposed_local.deallocate();
  gradient_values_transposed_local.deallocate();


  /* compute forces */
  if (compute_forces) {
    if (use_gemm_density) {
      // Open-shell GEMM forces path: rdm_local_dev_a already holds true
      // symmetric [S_a | S_b] = [P_a | P_b] of shape (rmm_width x 2*group_m).
      // Since RDM'' = 2 * P, compute W_ab = 2 * F * [S_a | S_b] in point chunks
      // bounded to <= 32 MB scratch and scatter alpha+beta in one fused pass.
      timers.density_derivs.start_and_sync();
      const uint pts = this->number_of_points;
      CudaMatrixUInt nuc_gpu(this->func2local_nuc);
      CudaMatrix<vec_type4> forces_gpu(this->total_nucleii());
      forces_gpu.zero();

      cublasHandle_t h = get_cublas_handle();
      const scalar_type alpha2 = (scalar_type)2.0;
      const scalar_type beta = (scalar_type)0.0;
      const unsigned int max_scratch_bytes = 32u * 1024u * 1024u;
      unsigned int f_p_chunk =
          max_scratch_bytes / (2u * group_m * (unsigned int)sizeof(scalar_type));
      f_p_chunk &= ~31u;
      if (f_p_chunk < 128u) f_p_chunk = 128u;

      for (unsigned int p_start = 0; p_start < pts; p_start += f_p_chunk) {
        unsigned int chunk_pts = pts - p_start;
        if (chunk_pts > f_p_chunk) chunk_pts = f_p_chunk;
        const unsigned int ldc_pts = COALESCED_DIMENSION(chunk_pts);
        const size_t need_elems = (size_t)ldc_pts * 2u * group_m;
        if (!s_density_gemm_scratch.is_allocated() ||
            s_density_gemm_scratch.elements() < need_elems) {
          s_density_gemm_scratch.resize((unsigned int)need_elems, 1);
        }
        cublas_gemm(h, CUBLAS_OP_N, CUBLAS_OP_N,
                    (int)chunk_pts, (int)(2u * group_m), (int)group_m,
                    &alpha2,
                    function_values.data + p_start, (int)lda_p,
                    rdm_local_dev_a.data, (int)rmm_width,
                    &beta,
                    s_density_gemm_scratch.data, (int)ldc_pts);
        gpu_forces_fused_gemm_open<scalar_type><<<group_m, FORCE_BLOCK_SIZE>>>(
            s_density_gemm_scratch.data, gradient_values.data,
            factors_a_gpu.data, factors_b_gpu.data,
            nuc_gpu.data, forces_gpu.data,
            p_start, chunk_pts, lda_p, ldc_pts, group_m);
      }
      cudaAssertNoError("forces_fused_open");
      timers.density_derivs.pause_and_sync();

      timers.forces.start_and_sync();
      HostMatrix<vec_type4> forces_cpu(forces_gpu);
      for (uint i = 0; i < this->total_nucleii(); ++i) {
        vec_type4 atom_force = forces_cpu(i);
        uint global_nuc = this->local2global_nuc[i];
        fort_forces_ms(global_nuc, 0) += atom_force.x;
        fort_forces_ms(global_nuc, 1) += atom_force.y;
        fort_forces_ms(global_nuc, 2) += atom_force.z;
      }
      timers.forces.pause_and_sync();
    } else {
      // The open-shell gather kernel wrote symmetric buffers and the cuArrays
      // are populated above via D2D — no re-pack / re-upload needed for
      // density_derivs.

      dim3 threads;
      timers.density_derivs.start_and_sync();
      threads = dim3(this->number_of_points);
      threadBlock = dim3(DENSITY_DERIV_BLOCK_SIZE);
      threadGrid = divUp(threads, threadBlock);

      CudaMatrix<vec_type4> dd_gpu_a(COALESCED_DIMENSION(this->number_of_points), this->total_nucleii());
      CudaMatrix<vec_type4> dd_gpu_b(COALESCED_DIMENSION(this->number_of_points), this->total_nucleii());
      dd_gpu_a.zero();
      dd_gpu_b.zero();
      CudaMatrixUInt nuc_gpu(this->func2local_nuc);

      // Kernel
      gpu_compute_density_derivs_open<<<threadGrid, threadBlock>>>(rmm_input_gpu_tex, rmm_input_gpu_tex2, function_values.data, gradient_values.data, nuc_gpu.data, dd_gpu_a.data, dd_gpu_b.data, this->number_of_points, group_m, this->total_nucleii());

      cudaAssertNoError("density_derivs");
      timers.density_derivs.pause_and_sync();

      timers.forces.start_and_sync();
      CudaMatrix<vec_type4> forces_gpu_a(this->total_nucleii());
      CudaMatrix<vec_type4> forces_gpu_b(this->total_nucleii());
      forces_gpu_a.zero();
      forces_gpu_b.zero();

      threads = dim3(this->total_nucleii());
      threadBlock = dim3(FORCE_BLOCK_SIZE);
      threadGrid = divUp(threads, threadBlock);
      // Kernel
      gpu_compute_forces<<<threadGrid, threadBlock>>>(this->number_of_points, factors_a_gpu.data, dd_gpu_a.data, forces_gpu_a.data, this->total_nucleii());
      gpu_compute_forces<<<threadGrid, threadBlock>>>(this->number_of_points, factors_b_gpu.data, dd_gpu_b.data, forces_gpu_b.data, this->total_nucleii());

      cudaAssertNoError("forces");

      HostMatrix<vec_type4> forces_cpu_a(forces_gpu_a);
      HostMatrix<vec_type4> forces_cpu_b(forces_gpu_b);

      for (uint i = 0; i < this->total_nucleii(); ++i) {
        vec_type4 atom_force_a = forces_cpu_a(i);
        vec_type4 atom_force_b = forces_cpu_b(i);
        uint global_nuc = this->local2global_nuc[i];

        fort_forces_ms(global_nuc, 0) += atom_force_a.x + atom_force_b.x;
        fort_forces_ms(global_nuc, 1) += atom_force_a.y + atom_force_b.y;
        fort_forces_ms(global_nuc, 2) += atom_force_a.z + atom_force_b.z;
      }

      timers.forces.pause_and_sync();
    }
  }

  /* compute RMM */
  timers.rmm.start_and_sync();
  if (compute_rmm) {
    // Adds CDFT terms to RMM factors.
    CudaMatrix<scalar_type> cdft_Vc;
    CudaMatrix<scalar_type> cdft_Vs_a;
    CudaMatrix<scalar_type> cdft_Vs_b;
    if (my_cdft_vars.do_chrg) {
      HostMatrix<scalar_type> cdft_Vc_cpu(my_cdft_vars.regions);
      cdft_Vc.resize(my_cdft_vars.regions);
      for (unsigned int i = 0; i < my_cdft_vars.regions; i++) {
        cdft_Vc_cpu(i) = (scalar_type) my_cdft_vars.Vc(i);
      }
      cdft_Vc = cdft_Vc_cpu;
      gpu_cdft_factors_accum<scalar_type><<<threadGrid_accumulate, threadBlock_accumulate>>>(
                                                  cdft_factors_gpu.data, this->number_of_points,
                                                  my_cdft_vars.regions, cdft_Vc.data, factors_a_gpu.data);
      gpu_cdft_factors_accum<scalar_type><<<threadGrid_accumulate, threadBlock_accumulate>>>(
                                                  cdft_factors_gpu.data, this->number_of_points,
                                                  my_cdft_vars.regions, cdft_Vc.data, factors_b_gpu.data);
    }

    if (my_cdft_vars.do_spin) {
      HostMatrix<scalar_type> cdft_Vs_cpu(my_cdft_vars.regions);
      cdft_Vs_a.resize(my_cdft_vars.regions);
      cdft_Vs_b.resize(my_cdft_vars.regions);
      for (unsigned int i = 0; i < my_cdft_vars.regions; i++) {
        cdft_Vs_cpu(i) = (scalar_type) my_cdft_vars.Vs(i);
      }
      cdft_Vs_b = cdft_Vs_cpu;

      for (unsigned int i = 0; i < my_cdft_vars.regions; i++) {
        cdft_Vs_cpu(i) = - (scalar_type) my_cdft_vars.Vs(i);
      }
      cdft_Vs_a = cdft_Vs_cpu;

      gpu_cdft_factors_accum<scalar_type><<<threadGrid_accumulate, threadBlock_accumulate>>>(
                                                  cdft_factors_gpu.data, this->number_of_points,
                                                  my_cdft_vars.regions, cdft_Vs_a.data, factors_a_gpu.data);
      gpu_cdft_factors_accum<scalar_type><<<threadGrid_accumulate, threadBlock_accumulate>>>(
                                                  cdft_factors_gpu.data, this->number_of_points,
                                                  my_cdft_vars.regions, cdft_Vs_b.data, factors_b_gpu.data);
    }

    if (group_m <= (uint)WARP_SIZE && n_indexes > 0) {
      // Lazily build and upload the 32x32 (local_r, local_c) -> global_big
      // lookup table once per group (4 KB).
      if (!this->rmm_local_to_big_gpu.is_allocated()) {
        std::vector<unsigned int> tbl(32 * 32, 0xffffffffu);
        for (unsigned int k = 0; k < n_indexes; k++) {
          tbl[this->rmm_rows[k] * 32 + this->rmm_cols[k]] = this->rmm_bigs[k];
        }
        this->rmm_local_to_big_gpu.resize(32 * 32, 1);
        CUDA_CHECK(cudaMemcpy(this->rmm_local_to_big_gpu.data, tbl.data(),
                   32 * 32 * sizeof(unsigned int), cudaMemcpyHostToDevice));
      }

      // 4x4 output-tiled + light split-K fused RMM + global Fock scatter:
      // replaces 2x dgmm + sgemm + splitKreduce + scatter with ONE launch,
      // zero intermediate buffers, and only split_k (<= 16) atomics per entry.
      const unsigned int lda_f = COALESCED_DIMENSION(this->number_of_points);
      const unsigned int n_tile_rows = divUp(group_m, 4u);
      const unsigned int n_tri_tiles = n_tile_rows * (n_tile_rows + 1) / 2;
      unsigned int split_k = divUp(240u, n_tri_tiles);
      const unsigned int max_k_by_pts =
          (this->number_of_points >= 512u) ? (this->number_of_points / 256u) : 1u;
      if (split_k > 16u) split_k = 16u;
      if (split_k > max_k_by_pts) split_k = max_k_by_pts;
      if (split_k < 1u) split_k = 1u;

      const dim3 tiled_grid(n_tri_tiles, split_k, 1);
      const dim3 tiled_block(128, 1, 1);
      gpu_update_rmm_scatter_open_tiled<scalar_type><<<tiled_grid, tiled_block>>>(
          factors_a_gpu.data, factors_b_gpu.data, function_values.data,
          this->rmm_local_to_big_gpu.data,
          s_global_fock_ab_dev.data,
          s_global_fock_ab_dev.data + rmm_global_size,
          this->number_of_points, lda_f, group_m, split_k);
      cudaAssertNoError("gpu_update_rmm_scatter_open_tiled");
    } else {
      threadBlock = dim3(RMM_BLOCK_SIZE_XY, RMM_BLOCK_SIZE_XY);
      uint blocksPerRow = divUp(group_m, RMM_BLOCK_SIZE_XY);

      // Only use enough blocks for lower triangle
      threadGrid = dim3(blocksPerRow*(blocksPerRow+1)/2);

      // Combined alpha+beta output: columns [0..group_m) hold rmm_a,
      // columns [group_m..2*group_m) hold rmm_b.
      const unsigned int ldc_out = COALESCED_DIMENSION(group_m);
      CudaMatrix<scalar_type>& rmm_output_ab_gpu = scratch.rmm_output_ab;
      ensure_scratch_elems(rmm_output_ab_gpu,
                           static_cast<size_t>(ldc_out) * 2 * group_m);
      scalar_type* const rmm_out_a_ptr = rmm_output_ab_gpu.data;
      scalar_type* const rmm_out_b_ptr =
          rmm_output_ab_gpu.data + (size_t)ldc_out * group_m;

      if (blocksPerRow > 1) {
        static const char* off = getenv("LIO_RMM_CUBLAS");
        if (off && off[0] == '0') {
          gpu_update_rmm_open<scalar_type,true><<<threadGrid, threadBlock>>>(
              factors_a_gpu.data, factors_b_gpu.data, this->number_of_points,
              rmm_out_a_ptr, rmm_out_b_ptr, function_values.data, group_m);
        } else {
          gpu_update_rmm_cublas_open<scalar_type>(
              factors_a_gpu.data, factors_b_gpu.data, this->number_of_points,
              rmm_out_a_ptr, function_values.data,
              group_m, COALESCED_DIMENSION(this->number_of_points), ldc_out,
              scratch.rmm_scaled_scratch);
        }
      } else {
        gpu_update_rmm_open<scalar_type,false><<<threadGrid, threadBlock>>>(
            factors_a_gpu.data, factors_b_gpu.data, this->number_of_points,
            rmm_out_a_ptr, rmm_out_b_ptr, function_values.data, group_m);
      }

      cudaAssertNoError("update_rmm");

      if (n_indexes > 0) {
        dim3 scatter_block(256);
        dim3 scatter_grid((n_indexes + 255) / 256);
        gpu_scatter_rmm_open<scalar_type><<<scatter_grid, scatter_block>>>(
            rmm_out_a_ptr, rmm_out_b_ptr,
            this->rmm_bigs_gpu.data,
            this->rmm_rows_gpu.data, this->rmm_cols_gpu.data,
            s_global_fock_ab_dev.data,
            s_global_fock_ab_dev.data + rmm_global_size,
            n_indexes, ldc_out);
        cudaAssertNoError("gpu_scatter_rmm_open");
      }
    }
  }
  timers.rmm.pause_and_sync();

  /* clear per-group buffers when not cached in global memory */
  if (!(this->inGlobal)) {
    function_values.deallocate();
    gradient_values.deallocate();
    hessian_values_transposed.deallocate();
    rmm_bigs_gpu.deallocate();
    rmm_rows_gpu.deallocate();
    rmm_cols_gpu.deallocate();
    rmm_local_to_big_gpu.deallocate();
    point_weights_gpu_cached.deallocate();
    gpu_release_group_rmm_texture(this->cached_tex, this->cached_tex_src);
    gpu_release_group_rmm_texture(this->cached_tex_b, this->cached_tex_src_b);
    this->cached_rmm_w = 0;
    this->cached_rmm_h = 0;
    rdm_local_dev_a_cached.deallocate();
    rdm_local_dev_b_cached.deallocate();
    rdm_local_dev_ab_cached.deallocate();
    this->open_gemm_layout = false;
  }
  // cuArrays + textureObjects are cached on the group; freed in dtor.

  //uint free_memory, total_memory;
  //cudaGetMemoryInfo(free_memory, total_memory);
  //cout << "Maximum used memory: " << (double)max_used_memory / (1024 * 1024) << "MB (" << ((double)max_used_memory / total_memory) * 100.0 << "%)" << endl;
  //cudaPrintMemoryInfo();
}



/*******************************
 * Cube Functions
 *******************************/

template<class scalar_type>
void PointGroupGPU<scalar_type>::compute_functions(bool forces, bool gga)
{
  if(this->inGlobal) //Ya las tengo en memoria? entonces salgo porque ya estan las 3 calculadas
    return;

  const size_t cache_bytes = this->size_in_gpu();
  if (0 == GlobalMemoryPool::tryAlloc(cache_bytes)) {  // 1 if error, 0 if reserved
    this->inGlobal = true;
    this->cached_gpu_bytes = cache_bytes;
  }
  GpuDeviceScratch<base_scalar_type>& scratch =
      get_device_scratch(this->current_device);
  CudaMatrix<vec_type4>& points_position_gpu = scratch.cf_points_position;
  CudaMatrix<vec_type2>& factor_ac_gpu = scratch.cf_factor_ac;
  CudaMatrixUInt& nuc_gpu = scratch.cf_nuc;
  CudaMatrixUInt& contractions_gpu = scratch.cf_contractions;

  /** Load points from group **/
  {
    HostMatrix<vec_type4> points_position_cpu(this->number_of_points, 1);
    uint i = 0;
    for (vector<Point>::const_iterator p = this->points.begin(); p != this->points.end(); ++p, ++i) {
      points_position_cpu(i) = vec_type4(p->position.x, p->position.y, p->position.z, 0);
    }
    ensure_scratch_elems(points_position_gpu, this->number_of_points);
    CUDA_CHECK(cudaMemcpy(points_position_gpu.data, points_position_cpu.data,
               static_cast<size_t>(this->number_of_points) * sizeof(vec_type4),
               cudaMemcpyHostToDevice));
  }
  /* Load group functions */
  uint group_m = this->s_functions + this->p_functions * 3 + this->d_functions * 6;
  uint4 group_functions = make_uint4(this->s_functions, this->p_functions, this->d_functions, group_m);
  HostMatrix<vec_type2> factor_ac_cpu(COALESCED_DIMENSION(group_m), MAX_CONTRACTIONS);
  HostMatrixUInt nuc_cpu(group_m, 1), contractions_cpu(group_m, 1);

  // TODO: hacer que functions.h itere por total_small_functions()... asi puedo hacer que
  // func2global_nuc sea de tamaño total_functions() y directamente copio esa matriz aca y en otros lados

  uint ii = 0;
  for (uint i = 0; i < this->total_functions_simple(); ++i) {
    uint inc = this->small_function_type(i);

    uint func = this->local2global_func[i];
    uint this_nuc = this->func2global_nuc(i);
    uint this_cont = fortran_vars.contractions(func);

    for (uint j = 0; j < inc; j++) {
      nuc_cpu(ii) = this_nuc;
      contractions_cpu(ii) = this_cont;
      for (unsigned int k = 0; k < this_cont; k++)
        factor_ac_cpu(ii, k) = vec_type2(fortran_vars.a_values(func, k), fortran_vars.c_values(func, k));
      ii++;
    }
  }
  const size_t fac_elems =
      static_cast<size_t>(COALESCED_DIMENSION(group_m)) * MAX_CONTRACTIONS;
  ensure_scratch_elems(factor_ac_gpu, fac_elems);
  if (factor_ac_cpu.stride != factor_ac_cpu.width) {
    CUDA_CHECK(cudaMemcpy2D(factor_ac_gpu.data,
                 static_cast<size_t>(factor_ac_cpu.width) * sizeof(vec_type2),
                 factor_ac_cpu.data,
                 static_cast<size_t>(factor_ac_cpu.stride) * sizeof(vec_type2),
                 static_cast<size_t>(factor_ac_cpu.width) * sizeof(vec_type2),
                 factor_ac_cpu.height, cudaMemcpyHostToDevice));
  } else {
    CUDA_CHECK(cudaMemcpy(factor_ac_gpu.data, factor_ac_cpu.data,
               fac_elems * sizeof(vec_type2), cudaMemcpyHostToDevice));
  }
  ensure_scratch_elems(nuc_gpu, group_m);
  CUDA_CHECK(cudaMemcpy(nuc_gpu.data, nuc_cpu.data,
             static_cast<size_t>(group_m) * sizeof(uint),
             cudaMemcpyHostToDevice));
  ensure_scratch_elems(contractions_gpu, group_m);
  CUDA_CHECK(cudaMemcpy(contractions_gpu.data, contractions_cpu.data,
             static_cast<size_t>(group_m) * sizeof(uint),
             cudaMemcpyHostToDevice));

  const bool want_open_gemm =
      (fortran_vars.OPEN && fortran_vars.gga && group_m > (uint)WARP_SIZE);
  this->open_gemm_layout = want_open_gemm;

  // For inGlobal groups, allocate temporary untransposed hessian_values via
  // synchronous cudaMalloc/cudaFree instead of the stream-ordered cudaMemPool
  // so it never punches large fragmented holes between long-lived cached
  // matrices. Streaming groups keep cudaMallocAsync for low per-iter overhead.
  CudaMatrix<vec_type<scalar_type,4> > hessian_values;
  vec_type<scalar_type,4>* hessian_raw_ptr = NULL;
  vec_type<scalar_type,4>* hessian_out_ptr = NULL;
  const unsigned int lda_p = COALESCED_DIMENSION(this->number_of_points);
  /** Compute Functions **/
  function_values.resize(lda_p, group_functions.w);
  function_values.zero();
  if (fortran_vars.do_forces || fortran_vars.gga) {
      gradient_values.resize(lda_p, group_functions.w);
      gradient_values.zero();
  }
  if (fortran_vars.gga) {
    if (want_open_gemm) {
      // Keep Hessians in un-transposed (lda_p x 2*group_m) layout directly in
      // hessian_values_transposed: avoids allocating a separate temporary and
      // skips the 2*group_m transpose kernel completely.
      hessian_values_transposed.resize(lda_p, (group_functions.w) * 2);
      hessian_values_transposed.zero();
      hessian_out_ptr = hessian_values_transposed.data;
    } else if (this->inGlobal) {
      const size_t hbytes = static_cast<size_t>(lda_p) *
                            static_cast<size_t>(group_functions.w * 2u) *
                            sizeof(vec_type<scalar_type, 4>);
      GlobalMemoryPool::ensureDriverFreeVRAM(hbytes, this->current_device);
      cudaAssertAlloc(cudaMalloc(reinterpret_cast<void**>(&hessian_raw_ptr),
                                 hbytes),
                      "hessian_values temp alloc", hbytes);
      CUDA_CHECK(cudaMemsetAsync(hessian_raw_ptr, 0, hbytes, 0));
      hessian_out_ptr = hessian_raw_ptr;
    } else {
      hessian_values.resize(lda_p, (group_functions.w) * 2);
      hessian_values.zero();
      hessian_out_ptr = hessian_values.data;
    }
  }
  
  dim3 threads(this->number_of_points);
  dim3 threadBlock(FUNCTIONS_BLOCK_SIZE);
  dim3 threadGrid = divUp(threads, threadBlock);

#define compute_functions_parameters \
  points_position_gpu.data,this->number_of_points,contractions_gpu.data,factor_ac_gpu.data,nuc_gpu.data,function_values.data,gradient_values.data,hessian_out_ptr,group_functions
  if (forces) {
    if (gga)
      gpu_compute_functions<scalar_type, true, true><<<threadGrid, threadBlock>>>(compute_functions_parameters);
    else
      gpu_compute_functions<scalar_type, true, false><<<threadGrid, threadBlock>>>(compute_functions_parameters);
  }
  else {
    if (gga)
      gpu_compute_functions<scalar_type, false, true><<<threadGrid, threadBlock>>>(compute_functions_parameters);
    else
      gpu_compute_functions<scalar_type, false, false><<<threadGrid, threadBlock>>>(compute_functions_parameters);
  }

  CUDA_CHECK(cudaDeviceSynchronize());

  if (want_open_gemm) {
    // Pack function_values into gradient_values.w so gradient_values serves
    // directly as the column-major (4*points x group_m) B matrix for cuBLAS.
    const size_t total_elems = (size_t)lda_p * group_m;
    const dim3 pack_block(256, 1, 1);
    const dim3 pack_grid((unsigned int)((total_elems + 255) / 256), 1, 1);
    gpu_pack_f_into_grad_w<scalar_type><<<pack_grid, pack_block>>>(
        gradient_values.data, function_values.data, total_elems);
  } else {
    if (fortran_vars.gga) {
      int transposed_width = (int)lda_p;
      #define BLOCK_DIM 16
      dim3 transpose_threads(BLOCK_DIM, BLOCK_DIM, 1);
      dim3 transpose_grid=dim3(transposed_width / BLOCK_DIM, divUp((group_m)*2, BLOCK_DIM), 1);
      hessian_values_transposed.resize((group_m) * 2, lda_p);
      transpose<<<transpose_grid, transpose_threads>>> (hessian_values_transposed.data,
          hessian_out_ptr, lda_p, (group_m)*2);
      if (hessian_raw_ptr != NULL) {
        CUDA_CHECK(cudaStreamSynchronize(0));
        cudaFree(hessian_raw_ptr);
        hessian_raw_ptr = NULL;
      } else {
        // Stream-ordered free immediately returns hessian_values (8x
        // single_matrix_cost) to the cudaMallocAsync pool so subsequent
        // allocations reuse it instead of inflating peak VRAM to 26x.
        hessian_values.deallocate();
      }
    }

    // Populate cached transposes of function_values / gradient_values when this
    // group's basis caches live across iterations. These outputs feed
    // gpu_compute_density on every subsequent SCF iteration unchanged, so we
    // pay the transpose cost once instead of every iter.
    if (this->inGlobal) {
      int transposed_width = (int)lda_p;
      #ifndef BLOCK_DIM
      #define BLOCK_DIM 16
      #endif
      dim3 transpose_threads(BLOCK_DIM, BLOCK_DIM, 1);
      dim3 transpose_grid_m(transposed_width / BLOCK_DIM, divUp(group_m, BLOCK_DIM), 1);

      function_values_transposed_cached.resize(group_m, lda_p);
      transpose<<<transpose_grid_m, transpose_threads>>>(
          function_values_transposed_cached.data, function_values.data,
          lda_p, group_m);

      if (fortran_vars.do_forces || fortran_vars.gga) {
        gradient_values_transposed_cached.resize(group_m, lda_p);
        transpose<<<transpose_grid_m, transpose_threads>>>(
            gradient_values_transposed_cached.data, gradient_values.data,
            lda_p, group_m);
      }
    }
  }

  cudaAssertNoError("compute_functions");
}

/*******************************
 * Cube Weights
 *******************************/
template<class scalar_type>
void PointGroupGPU<scalar_type>::compute_weights(void)
{
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  GpuDeviceScratch<base_scalar_type>& scratch = get_device_scratch(device);

  // Upload atom_position_rm once per geometry step rather than once per group.
  if (scratch.cw_atom_gen != s_atom_pos_gen ||
      scratch.cw_atom_position_rm.data == nullptr ||
      scratch.cw_atom_position_rm.width < fortran_vars.atoms) {
    HostMatrix<vec_type4> atom_position_rm_cpu(fortran_vars.atoms, 1);
    for (uint i = 0; i < fortran_vars.atoms; i++) {
      double3 atom_pos = fortran_vars.atom_positions(i);
      atom_position_rm_cpu(i) =
          vec_type4(atom_pos.x, atom_pos.y, atom_pos.z, fortran_vars.rm(i));
    }
    ensure_scratch_elems(scratch.cw_atom_position_rm, fortran_vars.atoms);
    CUDA_CHECK(cudaMemcpy(scratch.cw_atom_position_rm.data, atom_position_rm_cpu.data,
               static_cast<size_t>(fortran_vars.atoms) * sizeof(vec_type4),
               cudaMemcpyHostToDevice));
    scratch.cw_atom_gen = s_atom_pos_gen;
  }

  HostMatrix<vec_type4> points_positions_cpu(this->number_of_points, 1);
  {
    uint i = 0;
    for (vector<Point>::const_iterator p = this->points.begin();
         p != this->points.end(); ++p, ++i) {
      points_positions_cpu(i) =
          vec_type4(p->position.x, p->position.y, p->position.z, p->atom);
    }
  }
  ensure_scratch_elems(scratch.cw_point_positions, this->number_of_points);
  CUDA_CHECK(cudaMemcpy(scratch.cw_point_positions.data, points_positions_cpu.data,
             static_cast<size_t>(this->number_of_points) * sizeof(vec_type4),
             cudaMemcpyHostToDevice));

  const uint nuc_cnt = this->total_nucleii();
  ensure_scratch_elems(scratch.cw_nucleii, nuc_cnt);
  if (nuc_cnt > 0) {
    CUDA_CHECK(cudaMemcpy(scratch.cw_nucleii.data, this->local2global_nuc.data(),
               static_cast<size_t>(nuc_cnt) * sizeof(uint),
               cudaMemcpyHostToDevice));
  }

  ensure_scratch_elems(scratch.cw_weights, this->number_of_points);
  dim3 threads(this->number_of_points);
  dim3 blockSize(WEIGHT_BLOCK_SIZE);
  dim3 gridSize = divUp(threads, blockSize);
  gpu_compute_weights<scalar_type><<<gridSize, blockSize>>>(
      this->number_of_points, scratch.cw_point_positions.data,
      scratch.cw_atom_position_rm.data, scratch.cw_weights.data,
      scratch.cw_nucleii.data, nuc_cnt);
  cudaAssertNoError("compute_weights");

  HostMatrix<scalar_type> weights_cpu(this->number_of_points, 1);
  CUDA_CHECK(cudaMemcpy(weights_cpu.data, scratch.cw_weights.data,
             static_cast<size_t>(this->number_of_points) * sizeof(scalar_type),
             cudaMemcpyDeviceToHost));
  uint i = 0;
  for (vector<Point>::iterator p = this->points.begin(); p != this->points.end();
       ++p, ++i) {
    p->weight *= weights_cpu(i);
  }
}

#if FULL_DOUBLE
template class PointGroup<double>;
template class PointGroupGPU<double>;
#else
template class PointGroup<float>;
template class PointGroupGPU<float>;
#endif

}
