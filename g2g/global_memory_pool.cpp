#include "global_memory_pool.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <iostream>

// Only include it to cudaMemGetInfo / cudaMemPool APIs to accurately measure
// device memory.
#include "cuda_includes.h"

namespace {

inline size_t computeCushion(size_t total_memory) {
  const size_t kDefaultCushion = 384ULL * 1024 * 1024;
  if (total_memory == 0) return kDefaultCushion;
  return std::min(kDefaultCushion, total_memory / 8);
}

#if GPU_KERNELS
struct ScopedDevice {
  int prev_device = 0;
  bool switched = false;
  explicit ScopedDevice(int target_device) {
    if (cudaGetDevice(&prev_device) == cudaSuccess &&
        target_device >= 0 && target_device != prev_device) {
      if (cudaSetDevice(target_device) == cudaSuccess) {
        switched = true;
      }
    }
  }
  ~ScopedDevice() {
    if (switched) {
      cudaSetDevice(prev_device);
    }
  }
};
#endif

}  // namespace

size_t GlobalMemoryPool::queryActualFreeVRAMLocked(int device,
                                                   bool trim_pool) {
#if GPU_KERNELS
  ScopedDevice guard(device);
  if (trim_pool) {
    // Drain stream 0 and trim genuinely empty cudaMallocAsync chunks back to
    // the CUDA driver. Pinned/fragmented holes inside chunks that still hold
    // long-lived cached arrays are NOT returned, so cudaMemGetInfo reports
    // strictly honest, contiguous, allocatable VRAM.
    cudaStreamSynchronize(0);
    cudaMemPool_t mempool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&mempool, device) == cudaSuccess &&
        mempool != nullptr) {
      cudaMemPoolTrimTo(mempool, 0);
    }
  }
  size_t live_free = 0, live_total = 0;
  if (cudaMemGetInfo(&live_free, &live_total) != cudaSuccess) {
    return 0;
  }
  return live_free;
#else
  (void)device;
  (void)trim_pool;
  return 0;
#endif
}

size_t GlobalMemoryPool::ensureDriverFreeVRAMLocked(size_t needed_bytes,
                                                    int device) {
#if GPU_KERNELS
  ScopedDevice guard(device);
  size_t live_free = 0, live_total = 0;
  if (cudaMemGetInfo(&live_free, &live_total) != cudaSuccess) {
    return 0;
  }
  if (live_free >= needed_bytes) {
    return live_free;
  }
  // Driver-level free VRAM looks short; drain stream 0 and trim cached
  // cudaMallocAsync pool blocks back to the CUDA driver so synchronous
  // cudaMalloc callers (cuSOLVER DSYEVD, int3lu_gpu_prefetch) can use them.
  cudaStreamSynchronize(0);
  cudaMemPool_t mempool = nullptr;
  if (cudaDeviceGetDefaultMemPool(&mempool, device) == cudaSuccess &&
      mempool != nullptr) {
    cudaMemPoolTrimTo(mempool, 0);
  }
  if (cudaMemGetInfo(&live_free, &live_total) != cudaSuccess) {
    return 0;
  }
  return live_free;
#else
  (void)needed_bytes;
  (void)device;
  return 0;
#endif
}

// TryAlloc return 1 if error, 0 if success
int GlobalMemoryPool::tryAlloc(size_t size) {
  std::lock_guard<std::mutex> lock(_mutex);
  if (!_init) initLocked(0.0, 0, 0, 0);
  int current_device = 0;
#if GPU_KERNELS
  cudaGetDevice(&current_device);
#endif
  if (current_device < 0 ||
      current_device >= static_cast<int>(_freeGlobalMemory.size())) {
    return 1;
  }
  if (_freeGlobalMemory[current_device] < size) return 1;
#if GPU_KERNELS
  // Guard against uncounted GPU allocations (cuBLAS/cuSOLVER workspaces,
  // worst-case non-cached XC group transient buffers, forces, fragmentation)
  // so caching gracefully falls back to streaming instead of CUDA OOM.
  const size_t headroom = _minHeadroom[current_device];
  size_t actual_free = queryActualFreeVRAMLocked(current_device, false);
  if (actual_free < size + headroom) {
    // Drain pending stream-0 frees and trim truly empty mempool chunks once
    // before re-checking honest driver-level free VRAM.
    actual_free = queryActualFreeVRAMLocked(current_device, true);
    if (actual_free < size + headroom) {
      // Tighten the remaining logical budget to the honest physical ceiling so
      // streaming groups on subsequent iterations short-circuit in O(1) without
      // repeatedly calling cudaStreamSynchronize + cudaMemPoolTrimTo.
      const size_t max_possible =
          (actual_free > headroom) ? (actual_free - headroom) : 0;
      if (_freeGlobalMemory[current_device] > max_possible) {
        _freeGlobalMemory[current_device] = max_possible;
      }
      return 1;
    }
  }
#endif
  _freeGlobalMemory[current_device] -= size;
  return 0;
}

void GlobalMemoryPool::dealloc(size_t size, int device) {
  std::lock_guard<std::mutex> lock(_mutex);
  if (!_init) initLocked(0.0, 0, 0, 0);
  if (size == 0) return;
  if (device < 0 || device >= static_cast<int>(_freeGlobalMemory.size())) {
    std::cerr << "GlobalMemoryPool::dealloc: device " << device
              << " out of range (have " << _freeGlobalMemory.size() << ")\n";
    abort();
  }
  _freeGlobalMemory[device] += size;
  // Freed budget must never exceed the device total (alloc/dealloc drift).
  if (_totalGlobalMemory[device] > 0 &&
      _freeGlobalMemory[device] > _totalGlobalMemory[device]) {
    std::cerr << "GlobalMemoryPool::dealloc: budget overflow on device "
              << device << " (" << _freeGlobalMemory[device] << " > "
              << _totalGlobalMemory[device] << ")\n";
    abort();
  }
}

void GlobalMemoryPool::dealloc(size_t size) {
  int current_device = 0;
#if GPU_KERNELS
  cudaGetDevice(&current_device);
#endif
  dealloc(size, current_device);
}

size_t GlobalMemoryPool::accountExternalAlloc(size_t allocated_bytes,
                                              int device,
                                              uint64_t& out_generation) {
  std::lock_guard<std::mutex> lock(_mutex);
  if (!_init) initLocked(0.0, 0, 0, 0);
  out_generation = _generation;
  if (allocated_bytes == 0 || device < 0 ||
      device >= static_cast<int>(_freeGlobalMemory.size())) {
    return 0;
  }
#if GPU_KERNELS
  if (_freeGlobalMemory[device] == 0) {
    return 0;
  }
  // `allocated_bytes` was just allocated on the device, so actual_free
  // already reflects it. Trim the remaining XC cache budget only by the
  // shortfall needed so remaining_budget + headroom <= actual_free.
  const size_t actual_free = queryActualFreeVRAMLocked(device, false);
  const size_t headroom = _minHeadroom[device];
  const size_t max_safe =
      (actual_free > headroom) ? (actual_free - headroom) : 0;
  if (_freeGlobalMemory[device] > max_safe) {
    const size_t carved = _freeGlobalMemory[device] - max_safe;
    _freeGlobalMemory[device] = max_safe;
    return carved;
  }
#endif
  return 0;
}

int GlobalMemoryPool::tryReserveExternal(size_t size, int device,
                                         uint64_t& out_generation) {
  std::lock_guard<std::mutex> lock(_mutex);
  if (!_init) initLocked(0.0, 0, 0, 0);
  out_generation = _generation;
  if (size == 0) return 0;
  if (device < 0 || device >= static_cast<int>(_freeGlobalMemory.size())) {
    return 1;
  }
  if (_freeGlobalMemory[device] < size) return 1;
#if GPU_KERNELS
  const size_t headroom = _minHeadroom[device];
  size_t actual_free = queryActualFreeVRAMLocked(device, false);
  if (actual_free < size + headroom) {
    actual_free = queryActualFreeVRAMLocked(device, true);
    if (actual_free < size + headroom) return 1;
  }
#endif
  _freeGlobalMemory[device] -= size;
  return 0;
}

void GlobalMemoryPool::releaseExternalAlloc(size_t reserved, int device,
                                            uint64_t generation) {
  std::lock_guard<std::mutex> lock(_mutex);
  if (!_init) return;
  if (device < 0 || device >= static_cast<int>(_freeGlobalMemory.size())) {
    return;
  }
  if (generation == _generation) {
    if (reserved == 0) return;
    const size_t updated = _freeGlobalMemory[device] + reserved;
    const size_t cap = _desiredBudget[device];
    _freeGlobalMemory[device] = std::min(updated, cap);
  } else {
    // A fresh init() already ran while this external allocation was still
    // live (e.g. step N+1 Partition::regenerate() before step N+1
    // aint_new_step() cleared step N's OSIntegral). Recompute the safe
    // ceiling from live VRAM up to _desiredBudget without overflowing.
#if GPU_KERNELS
    if (_desiredBudget[device] == 0) return;
    const size_t actual_free = queryActualFreeVRAMLocked(device, false);
    const size_t headroom = _minHeadroom[device];
    const size_t max_safe =
        (actual_free > headroom) ? (actual_free - headroom) : 0;
    const size_t target = std::min(_desiredBudget[device], max_safe);
    if (target > _freeGlobalMemory[device]) {
      _freeGlobalMemory[device] = target;
    }
#endif
  }
}

void GlobalMemoryPool::initLocked(double free_global_memory,
                                  size_t total_cache_need,
                                  size_t runtime_headroom,
                                  size_t extra_init_reserve) {
  // Re-apply the budget on every call, not just the first: each partition
  // rebuild computes fresh group footprints and headroom, and pinning to the
  // first (SCF) partition starves later ones (e.g. TD merged cube). Safe
  // because init() runs after Partition::clear() and before any new tryAlloc.
  _generation++;
#if GPU_KERNELS
  int previous_device = 0;
  cudaGetDevice(&previous_device);
  int gpu_count = cudaGetGPUCount();
  if (!_init) {
    _freeGlobalMemory.assign(gpu_count, 0);
    _totalGlobalMemory.assign(gpu_count, 0);
    _desiredBudget.assign(gpu_count, 0);
    _minHeadroom.assign(gpu_count, 0);
  }
  for (int i = 0; i < gpu_count; i++) {
    cudaSetDevice(i);
    cudaDeviceSynchronize();
    // Trim cached cudaMallocAsync blocks from any prior Partition::clear() so
    // cudaMemGetInfo reports true physical free VRAM.
    cudaMemPool_t mempool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&mempool, i) == cudaSuccess &&
        mempool != nullptr) {
      cudaMemPoolTrimTo(mempool, 0);
    }
    size_t free_memory = 0, total_memory = 0;
    cudaGetMemoryInfo(free_memory, total_memory);

    const size_t cushion = computeCushion(total_memory);
    const size_t min_headroom =
        (runtime_headroom > 0)
            ? (runtime_headroom + cushion)
            : std::max(cushion, total_memory / 10);
    const size_t init_headroom = min_headroom + extra_init_reserve;
    const size_t safe_usable =
        (free_memory > init_headroom) ? (free_memory - init_headroom) : 0;

    size_t desired_cap = 0;
    size_t budget = 0;
    if (free_global_memory == 0.0) {
      _freeFactor = 0.0f;
      desired_cap = 0;
      budget = 0;
    } else if (free_global_memory < 0.0) {
      // Auto-detect: cache everything if it fits with full safety headroom;
      // otherwise use the maximum safe usable budget (partial caching).
      desired_cap =
          (total_cache_need > 0) ? total_cache_need : total_memory;
      budget = std::min(desired_cap, safe_usable);
      _freeFactor = (free_memory > 0)
                        ? static_cast<float>(static_cast<double>(budget) /
                                             static_cast<double>(free_memory))
                        : 0.0f;
    } else {
      double frac = free_global_memory;
      if (frac > 1.0) frac = 1.0;
      _freeFactor = static_cast<float>(frac);
      const size_t requested =
          static_cast<size_t>(static_cast<double>(free_memory) * frac);
      desired_cap = requested;
      // Always honor safety headroom even when the user specifies a large
      // fraction (e.g. 0.99 or 1.0) so non-cached groups and workspaces
      // never OOM.
      budget = std::min(requested, safe_usable);
    }

    _totalGlobalMemory[i] = total_memory;
    _minHeadroom[i] = min_headroom;
    _desiredBudget[i] = desired_cap;
    _freeGlobalMemory[i] = budget;
  }
  cudaSetDevice(previous_device);
#else
  (void)free_global_memory;
  (void)total_cache_need;
  (void)runtime_headroom;
  (void)extra_init_reserve;
  if (!_init) {
    _totalGlobalMemory.push_back(0);
    _freeGlobalMemory.push_back(0);
    _desiredBudget.push_back(0);
    _minHeadroom.push_back(0);
  }
  _freeFactor = 0.0f;
#endif
  _init = true;
}

void GlobalMemoryPool::init(double free_global_memory, size_t total_cache_need,
                            size_t runtime_headroom,
                            size_t extra_init_reserve) {
  std::lock_guard<std::mutex> lock(_mutex);
  initLocked(free_global_memory, total_cache_need, runtime_headroom,
             extra_init_reserve);
}

size_t GlobalMemoryPool::getFreeMemory() {
  std::lock_guard<std::mutex> lock(_mutex);
  if (!_init) initLocked(0.0, 0, 0, 0);
  size_t free_memory = 0;
#if GPU_KERNELS
  int current_device = 0;
  cudaGetDevice(&current_device);
  if (current_device >= 0 &&
      current_device < static_cast<int>(_freeGlobalMemory.size())) {
    free_memory = _freeGlobalMemory[current_device];
  }
#endif
  return free_memory;
}

size_t GlobalMemoryPool::getMinHeadroom(int device) {
  std::lock_guard<std::mutex> lock(_mutex);
  if (!_init) initLocked(0.0, 0, 0, 0);
  if (device >= 0 && device < static_cast<int>(_minHeadroom.size())) {
    return _minHeadroom[device];
  }
  return 0;
}

size_t GlobalMemoryPool::getMinHeadroom() {
  int current_device = 0;
#if GPU_KERNELS
  cudaGetDevice(&current_device);
#endif
  return getMinHeadroom(current_device);
}

size_t GlobalMemoryPool::getActualFreeVRAM(int device) {
  std::lock_guard<std::mutex> lock(_mutex);
  return queryActualFreeVRAMLocked(device, true);
}

size_t GlobalMemoryPool::getActualFreeVRAM() {
  int current_device = 0;
#if GPU_KERNELS
  cudaGetDevice(&current_device);
#endif
  return getActualFreeVRAM(current_device);
}

size_t GlobalMemoryPool::ensureDriverFreeVRAM(size_t needed_bytes, int device) {
  std::lock_guard<std::mutex> lock(_mutex);
  return ensureDriverFreeVRAMLocked(needed_bytes, device);
}

size_t GlobalMemoryPool::ensureDriverFreeVRAM(size_t needed_bytes) {
  int current_device = 0;
#if GPU_KERNELS
  cudaGetDevice(&current_device);
#endif
  return ensureDriverFreeVRAM(needed_bytes, current_device);
}

std::mutex GlobalMemoryPool::_mutex;
std::vector<size_t> GlobalMemoryPool::_freeGlobalMemory;
std::vector<size_t> GlobalMemoryPool::_totalGlobalMemory;
std::vector<size_t> GlobalMemoryPool::_desiredBudget;
std::vector<size_t> GlobalMemoryPool::_minHeadroom;
float GlobalMemoryPool::_freeFactor = 0.8f;
uint64_t GlobalMemoryPool::_generation = 0;
bool GlobalMemoryPool::_init = false;
