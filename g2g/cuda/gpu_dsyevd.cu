/* GPU-accelerated symmetric eigensolver (cuSOLVER DSYEVD) for large basis sets.
 *
 * Called from Fortran matrix_diagon_dsyevd when M >= 1024 (above the crossover
 * where cusolverDnDsyevd beats multi-core CPU OpenBLAS DSYEVD, e.g. 2.0s vs
 * 5.6s at M=5559 on RTX 3080 Ti). Device memory is allocated only for the
 * duration of the call and freed before returning so XC/Coulomb keep full VRAM.
 * On any CUDA/cuSOLVER error or insufficient free VRAM, *ok is left at 0 and
 * the caller transparently falls back to CPU DSYEVD.
 */
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cstddef>

#include "../global_memory_pool.h"

namespace {

const int GPU_DSYEVD_MIN_N = 1024;
const size_t VRAM_HEADROOM = 64 * 1024 * 1024;
cusolverDnHandle_t g_cusolver_handle = nullptr;
bool g_cusolver_failed = false;

bool ensure_handle() {
  if (g_cusolver_handle != nullptr) return true;
  if (g_cusolver_failed) return false;
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    g_cusolver_failed = true;
    return false;
  }
  if (cusolverDnCreate(&g_cusolver_handle) != CUSOLVER_STATUS_SUCCESS) {
    g_cusolver_handle = nullptr;
    g_cusolver_failed = true;
    return false;
  }
  return true;
}

}  // namespace

extern "C" size_t g2g_gpu_dsyevd_workspace_bytes(int n) {
  if (n < GPU_DSYEVD_MIN_N) return 0;
  const size_t n_sz = static_cast<size_t>(n);
  const size_t mat_bytes = n_sz * n_sz * sizeof(double);
  // Conservative estimate covering d_a (n^2), d_work (~1.5-2.0 * n^2 in
  // cusolverDnDsyevd), d_w, and cuSOLVER handle scratch.
  return mat_bytes * 3 + n_sz * sizeof(double) + VRAM_HEADROOM;
}

extern "C" void g2g_gpu_dsyevd_finalize_(void) {
  if (g_cusolver_handle != nullptr) {
    cusolverDnDestroy(g_cusolver_handle);
    g_cusolver_handle = nullptr;
  }
  g_cusolver_failed = false;
}

extern "C" void g2g_gpu_dsyevd_(int* n_ptr, double* a, double* w, int* ok) {
  *ok = 0;
  if (n_ptr == nullptr || a == nullptr || w == nullptr) return;
  const int n = *n_ptr;
  if (n <= 0) return;

  if (!ensure_handle()) return;

  const size_t n_sz = static_cast<size_t>(n);
  const size_t mat_bytes = n_sz * n_sz * sizeof(double);
  const size_t vec_bytes = n_sz * sizeof(double);

  // Reclaim blocks cached in the stream-ordered cudaMemPool (from streaming
  // XC groups) if driver-level free VRAM looks short for synchronous cudaMalloc.
  const size_t min_initial_need = mat_bytes * 2 + vec_bytes + VRAM_HEADROOM;
  size_t free_mem = GlobalMemoryPool::ensureDriverFreeVRAM(min_initial_need);
  if (min_initial_need > free_mem) return;

  double* d_a = nullptr;
  double* d_w = nullptr;
  double* d_work = nullptr;
  int* d_info = nullptr;
  int lwork = 0;

  auto cleanup = [&]() {
    if (d_work) cudaFree(d_work);
    if (d_info) cudaFree(d_info);
    if (d_w) cudaFree(d_w);
    if (d_a) cudaFree(d_a);
  };

  if (cudaMalloc(&d_a, mat_bytes) != cudaSuccess ||
      cudaMalloc(&d_w, vec_bytes) != cudaSuccess ||
      cudaMalloc(&d_info, sizeof(int)) != cudaSuccess) {
    cleanup();
    cudaGetLastError();  // clear sticky OOM before CPU fallback
    return;
  }

  if (cusolverDnDsyevd_bufferSize(g_cusolver_handle, CUSOLVER_EIG_MODE_VECTOR,
                                  CUBLAS_FILL_MODE_LOWER, n, d_a, n, d_w,
                                  &lwork) != CUSOLVER_STATUS_SUCCESS ||
      lwork <= 0) {
    cleanup();
    return;
  }

  const size_t work_bytes = static_cast<size_t>(lwork) * sizeof(double);
  free_mem =
      GlobalMemoryPool::ensureDriverFreeVRAM(work_bytes + VRAM_HEADROOM);
  if (work_bytes + VRAM_HEADROOM > free_mem) {
    cleanup();
    return;
  }

  if (cudaMalloc(&d_work, work_bytes) != cudaSuccess) {
    cleanup();
    cudaGetLastError();
    return;
  }

  if (cudaMemcpy(d_a, a, mat_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    cleanup();
    return;
  }

  cusolverStatus_t stat = cusolverDnDsyevd(
      g_cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n,
      d_a, n, d_w, d_work, lwork, d_info);

  int h_info = -1;
  if (stat == CUSOLVER_STATUS_SUCCESS &&
      cudaMemcpy(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost) ==
          cudaSuccess &&
      h_info == 0) {
    if (cudaMemcpy(a, d_a, mat_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(w, d_w, vec_bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
      *ok = 1;
    }
  }

  cleanup();
}
