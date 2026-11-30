#ifndef __GLOBAL_MEMORY_POOL
#define __GLOBAL_MEMORY_POOL

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <vector>
#include "cuda/cuda_extra.h"

class GlobalMemoryPool {
 public:
  // Initialize or re-initialize the per-device XC cache budget.
  // - free_global_memory == 0.0 : disable persistent XC caching (budget = 0).
  // - free_global_memory <  0.0 : auto-detect safe budget up to total_cache_need
  //                               while always preserving runtime_headroom +
  //                               extra_init_reserve.
  // - free_global_memory >  0.0 : cap at min(fraction * free_vram, safe_usable),
  //                               clamping fraction to [0.0, 1.0].
  static void init(double free_global_memory = 0.0,
                   size_t total_cache_need = 0,
                   size_t runtime_headroom = 0,
                   size_t extra_init_reserve = 0);

  // Reserve `size` bytes from the XC cache budget on the current device.
  // Returns 0 on success, 1 on failure (insufficient budget or live VRAM).
  static int tryAlloc(size_t size);

  // Release `size` bytes previously reserved via tryAlloc on `device`.
  static void dealloc(size_t size, int device);
  static void dealloc(size_t size);

  // Account for a mandatory external GPU allocation (e.g. AINT OS/Coulomb)
  // that already occurred after init(). Never fails due to a small XC budget;
  // clamps the remaining XC budget only by whatever shortfall is needed to keep
  // remaining_budget + min_headroom <= actual_free_vram, and returns the exact
  // carved bytes and pool generation for releaseExternalAlloc().
  static size_t accountExternalAlloc(size_t allocated_bytes, int device,
                                     uint64_t& out_generation);

  // Optionally reserve `size` bytes out of the XC cache budget on `device`
  // (e.g. int3lu_gpu_prefetch). Returns 0 on success (setting out_generation),
  // 1 if the budget or live VRAM cannot accommodate the reservation.
  static int tryReserveExternal(size_t size, int device,
                                uint64_t& out_generation);

  // Release bytes previously carved by accountExternalAlloc / tryReserveExternal.
  // Generation-aware so multi-step MD/Ehrenfest/TD rebuilds never overflow or
  // double-count across Partition::regenerate() boundaries.
  static void releaseExternalAlloc(size_t reserved, int device,
                                   uint64_t generation);

  // Remaining XC cache budget on the current device.
  static size_t getFreeMemory();

  // Configured safety headroom (largest transient XC group + cuSOLVER + cushion)
  // on the current device (or explicit `device`).
  static size_t getMinHeadroom();
  static size_t getMinHeadroom(int device);

  // Current physical free VRAM + stream-ordered cudaMemPool cached-free bytes.
  static size_t getActualFreeVRAM(int device);
  static size_t getActualFreeVRAM();

  // Ensure driver-level free VRAM (for synchronous cudaMalloc callers such as
  // cuSOLVER DSYEVD or int3lu_gpu_prefetch) by trimming the default cudaMemPool
  // only when cudaMemGetInfo reports less than `needed_bytes`. Returns live
  // driver-level free VRAM after any trim.
  static size_t ensureDriverFreeVRAM(size_t needed_bytes, int device);
  static size_t ensureDriverFreeVRAM(size_t needed_bytes);

 private:
  static size_t queryActualFreeVRAMLocked(int device, bool sync_stream);
  static size_t ensureDriverFreeVRAMLocked(size_t needed_bytes, int device);
  static void initLocked(double free_global_memory, size_t total_cache_need,
                         size_t runtime_headroom, size_t extra_init_reserve);

  static std::mutex _mutex;
  static std::vector<size_t> _totalGlobalMemory;
  static std::vector<size_t> _freeGlobalMemory;
  static std::vector<size_t> _desiredBudget;
  static std::vector<size_t> _minHeadroom;
  static float _freeFactor;
  static uint64_t _generation;
  static bool _init;
};
#endif
