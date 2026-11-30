# Large-System Scaling: `21_Crambin` Profile, Optimizations & Roadmap (2026-11-29)

## 1. Benchmark Hardware & Test Suite

- **Hardware:** AMD Ryzen 7 5800X3D (8 physical cores / 16 threads), 78 GiB RAM, NVIDIA RTX 3080 Ti (12 GiB VRAM, SM 8.6 Ampere, 1:64 FP64:FP32 throughput), CUDA 12.0 (`nvcc`).
- **Large benchmark suite (`b8fb98db`):**
  - `17_GFP77_QMMM`: 84 QM + 28,188 MM atoms, `M=688, Md=1536` (`gpu_level=4`, converged)
  - `18_CBD_PHY_QMMM`: 68 QM + 167,858 MM atoms, `M=591, Md=1322` (`gpu_level=4`, converged)
  - `19_Valinomycin`: 168 QM atoms, `M=1350, NCO=300, Md=3012` (`gpu_level=4` MEMO, converged)
  - `20_Olestra`: 453 QM atoms, `M=3181, NCO=683, Md=7062` (`gpu_level=4` MEMO, `nmax=5`)
  - `21_Crambin`: 642 QM atoms, `M=5559, NCO=1260, Md=12444` (`gpu_level=5` on-the-fly GPU Coulomb, `free_global_memory=0.0`, `nmax=5` [6 iters], `writeforces=t`, `mulliken=t`)

## 2. `21_Crambin` Before vs. After Profile

| Phase / Sub-timer | Before (`b8fb98db`) | After | Speedup |
|---|---:|---:|---:|
| **Total time** | **155.703 s** | **60.793 s** | **2.56× (−94.9 s)** |
| **Initialize SCF** | **53.513 s** | **8.621 s** | **6.21× (−44.9 s)** |
| ↳ Overlap diagonalization | 33.479 s | 0.907 s | **36.9×** |
| ↳ initial guess | 8.361 s | 3.147 s | **2.66×** |
| ↳ Coulomb G matrix (`G invert`) | 7.088 s (`5.056 s`) | 1.755 s (`1.607 s`) | **4.04×** (`3.15×`) |
| ↳ Exchange-correlation grid setup | 1.799 s | 1.790 s | 1.01× |
| ↳ 1-e Fock | 0.938 s | 0.933 s | 1.01× |
| **Iteration (6 iters)** | **83.877 s** (`13.98 s/it`) | **40.972 s** (`6.83 s/it`) | **2.05× (−42.9 s)** |
| ↳ SCF - Fock Diagonalization (sum) | 33.662 s (`5.61 s/it`) | 11.412 s (`1.90 s/it`) | **2.95×** |
| ↳ Coulomb fit + Fock (`gpu_level=5`) | 24.282 s (`4.05 s/it`) | 6.057 s (`1.01 s/it`) | **4.01×** |
| ↳ Exchange-correlation Fock | 9.985 s (`1.66 s/it`) | 9.780 s (`1.63 s/it`) | 1.02× |
| ↳ SCF acceleration setup | 10.031 s | 9.358 s | 1.07× |
| ↳ SCF acceleration | 1.983 s | 1.562 s | 1.27× |
| ↳ Density build | 1.097 s | 1.013 s | 1.08× |
| ↳ Rho update & check | 1.149 s | 0.135 s | **8.50×** |
| **Finalize SCF** | **7.040 s** | **2.765 s** | **2.55× (−4.28 s)** |
| **Forces** | **6.669 s** | **3.970 s** | **1.68× (−2.70 s)** |
| ↳ Coulomb gradients (`gpu_coulomb_forces`) | 2.130 s | 0.408 s | **5.22×** |
| ↳ 2-center Coulomb grad (`int2G`) | ~1.05 s | ~0.11 s | **~9.5×** |
| **GPU VRAM (`Ginv_dev` eliminated)** | `Ginv_dev = 1.24 GB` | `0 B` | **−1.24 GB VRAM** |
| **Peak Host RAM (RSS)** | `~18.5 GB` (`Ginv_h+aux_mat`) | `16.27 GB` | **−2.2 GB RAM** |

### Large Suite (`17`–`20`) Summary

- `17_GFP77_QMMM`: `4.08 s → 4.22 s`, `E = -1941.723039` vs `-1941.723039` (`Energy/Mulliken/Dipole: OK`).
- `18_CBD_PHY_QMMM`: `E = -1492.622017` vs `-1492.622017` (6-decimal match, matches HEAD).
- `19_Valinomycin`: `22.57 s → 20.83 s` (`gpu_level=4`, `Energy/Forces/Mulliken/Dipole: OK`, `E = -3790.064639` vs `-3790.064642`); with `gpu_level=5`, **`19.74 s` and `1.47 GB` RSS** (vs `5.61 GB` MEMO, **3.8× less RAM**).
- `20_Olestra`: `37.34 s → 29.50 s` (`gpu_level=4` MEMO, `19.8 GB` RSS); with `gpu_level=5`, **`16.15 s` (2.31× faster) and `5.75 GB` RSS (3.46× less RAM, −14.1 GB!)**.

## 3. Optimizations Implemented

1. **Direct Cholesky (`DPOTRF+DTRTRI`) & DSYEVD Löwdin overlap orthogonalization (`Gets_orthog_2m.f90`, `typedef_sop.f90`, `SCF.f90`, `scf_extrapolation.f90`)**
   - Replaced `DPOTRF + DGESDD SVD` + 8 internal $M \times M$ matrices in `sop` with direct `DPOTRF('L') + DTRTRI('L')` (`Gets_cholesky_2m`), dropping `Overlap diagonalization` from `33.48 s → 0.91 s` (**36.9×**) and freeing ~2.5 GB host RAM (`overop%Destroy()`, dead `X_min_trans`/`Y_min_trans`, conditional `sqsm`).
   - Generalized `scf_extrapolation.f90` to $Y^T P Y$ / $X P X^T$ (exact for both Löwdin and Cholesky).
   - Skipped redundant `int1` in `Finalize SCF` when `nsol == 0 .and. .not. ecpmode`.
2. **Triangular / occupied-only `initial_guess` (`initial_guess.f90`, `Makefile.depends`)**
   - In-place `2×DTRMM` for upper-triangular `Xmat`, delegates to `matrix_diagon` (inherits GPU cuSOLVER), back-transforms only `1:NCO` columns (`4.4×` fewer columns on Crambin), forms packed density directly via `DSYRK('L')` reusing `fmat` (peak RAM `1.5 GB → 0.3 GB`), diagonalizes once for open-shell, and stores `initial_guess_aufbau` as 1D diagonal (44 KB vs 740 MB).
3. **Cholesky `Gchol` across `int2` / `int3lu` (non-MEMO) / `coulomb.cu` / `COUgradcalc.f90`**
   - OpenMP-parallelized the 6 disjoint shell-pair loops in `subm_int2.f90`, unpacked `Gmat` directly into `Gchol` upper triangle (eliminating `aux_mat`, −1.24 GB RAM), and removed `dpotri(Md)` (−3.5 s) after updating `COUgradcalc.f90` (`varcoef_calc`) and non-MEMO `subm_int3lu.f90` to solve via `Gchol` `dtrsv`.
   - Split `aint_coulomb_fock` into `aint_coulomb_rc` (99 KB D2H) + CPU `Gchol` `dtrsv` + `aint_coulomb_set_af` (50 KB H2D) + `aint_coulomb_fock_only` — eliminating `Ginv_h`/`Ginv_dev` (**−1.24 GB GPU VRAM + −1.24 GB host RAM**), eliminating the single-threaded stride-`Md` `Eb` loop, and honoring `energy_only = .true.` in `Finalize SCF` (−2.1 s).
   - Fixed the 2D `zero_fock` launch bug in `coulomb.cu` (`100B` dummy threads → `2M` threads, >100× faster).
4. **Fix accidental FP64 inner loop in `AINT` FP32 Coulomb kernels (`coulomb_fit.h`, `coulomb_energy.h`, `coulomb_forces.h`, `os_util.h`)**
   - `cuobjdump -sass` exposed 9 FP64 divisions + 1 FP64 `sqrt` (45 `CALL.ABS` to `__cuda_sm20_div_f64_slowpath_v2`) inside the `Md=12,444` inner `j`-loop of the `AINT_MP=1` `float` kernels.
   - Replaced with `scalar_type` IEEE-accurate `os_rsqrt` (1-step NR FMA) + `os_rcp` (`__frcp_rn`) and algebraically cancellation-free `WmP = -rho_zeta * PmQ`, `WmQ = +rho_eta * PmQ`, keeping outer pair setup and `my_fock`/`rc_sh` accumulation in `double`. Kept `lio_gamma` untouched to preserve bit-exact `qmmm.cu` parity across all `gpu_level=4` tests.
   - Cut `Coulomb fit + Fock` **4.01×** (`24.28 s → 6.06 s`) and `Coulomb gradients` **5.22×** (`2.13 s → 0.41 s`). Verified 0 errors / 0 hazards under `compute-sanitizer` (`memcheck` & `racecheck`).
5. **GPU `cuSOLVER` `DSYEVD` offload for `M >= 1024` (`g2g/cuda/gpu_dsyevd.cu`, `g2g/gpu_dsyevd_stub.cpp`, `matrix_diagon_dsyevd.f90`)**
   - Measured crossover: GPU beats 8-core CPU from `M >= 1024` (`1.40×–1.90×` at `M=1024..3181`, **`2.80×`** at `M=5559`: `2.00 s vs 5.61 s`), exact to $1.4 \times 10^{-14}$. Allocates VRAM transiently with `cudaMemGetInfo` headroom and falls back cleanly to CPU `dsyevd` on OOM or CPU-only builds.
   - Cut Crambin `SCF - Fock Diagonalization` **2.95×** (`33.66 s → 11.41 s`) and avoided allocating the 310 MB host `work` array.
6. **Large-`M` SCF bookkeeping & `int2G` OpenMP (`converger_diis.f90`, `converger_commons.f90`, `SCF.f90`, `SCF_aux.f90`, `subm_int2G.f90`)**
   - Fixed stride-`M` row-major scans in `diis_get_error` and `converger_check` (`Rho update & check`: `1.15 s → 0.14 s`, **8.5×**), removed per-iteration 247 MB `rho`/`fock`/`xnano` allocate+page-fault churn, OpenMP-parallelized `messup_densmat`, and OpenMP-parallelized `subm_int2G.f90` (`1.05 s → 0.11 s`, **~9.5×**).
7. **Precise `GlobalMemoryPool` / `free_global_memory` VRAM accounting & per-device XC scratch (`global_memory_pool.{h,cpp}`, `partition.{h,cpp}`, `regenerate_partition.cpp`, `cuda/iteration.cu`, `cuda/coulomb_fit.cu`, `cuda/gpu_dsyevd.cu`, `analytic_integral/cuda/{os_common,coulomb}.cu`)**
   - Fixed seven compounding VRAM accounting bugs that caused `21_Crambin` (`free_global_memory = -1`) to crash in iter 1 with `CUDA ALLOC ERROR: out of memory (537349120 bytes)` and aborted `AINT` when `free_global_memory` was small (`0.05`):
     1. Moved 13 per-group pure-scratch `CudaMatrix` buffers (`rmm_scaled_scratch`, `rmm_output[_ab]`, `partial_densities`, `dxyz`, `dd1`, `dd2`, `factors`, `energy`, plus `compute_functions` inputs) to per-device `GpuDeviceScratch`, eliminating O(#groups) scratch duplication while preserving the RT-TDDFT CUDA Graph fast path.
     2. Updated `PointGroup::size_in_gpu()` to count 100% of persistent per-group GPU arrays (`point_weights`, `rmm_bigs/rows/cols_gpu`, `rdm_local_dev`, exact `open_gemm_layout` transposes) and added `PointGroup::transient_work_in_gpu()` to compute exact worst-case streaming + Forces headroom (`1,420.3 MB` on Crambin) plus `g2g_gpu_dsyevd_workspace_bytes(M)` (`771.3 MB` on Crambin).
     3. Eliminated `cudaMemPool` Swiss-cheese fragmentation by allocating temporary `hessian_values` for `inGlobal` groups via synchronous `cudaMalloc`/`cudaFree`, immediately releasing `hessian_values` and `*_transposed_local` buffers, and checking honest driver-level free VRAM (trimming empty pool chunks once on miss and tightening the logical ceiling to avoid repeated per-iter trims).
     4. Made `GlobalMemoryPool` thread-safe (`std::mutex`) and generation-tracked across `Partition::regenerate()` boundaries; replaced broken `tryAlloc(...) && G2G::free_global_memory > 0.0` guards in `os_common.cu`/`coulomb.cu` with mandatory VRAM checks + `accountExternalAlloc`/`releaseExternalAlloc` (fixing 32-bit byte-count overflows and leaks under `fgm = -1`); integrated `ensureDriverFreeVRAM` in `gpu_dsyevd.cu` and `coulomb_fit.cu`.
   - **Verified:** `21_Crambin` now completes cleanly with zero OOM across `fgm = -1` (**`60.50 s`**, `0.58 s` faster than `fgm = 0.0` [`61.08 s`], with GPU `DSYEVD` remaining on GPU at `11.39 s`), `0.05` (no longer aborts AINT), `0.50`, and `20.0` (safely clamped to `0.755`). Zero regressions across 12/12 GPU-native tests, `13_Heme` OMP `{1,4,6,8}`, `17`–`20` (`19_Valinomycin` `20.85 s`, `20_Olestra` `28.72 s`), `cuda=0`, and `compute-sanitizer` (`memcheck` & `racecheck`: 0 errors / 0 hazards).

## 4. Remaining Bottlenecks & Prioritized Roadmap for 500–2,000+ Atom Systems

After cutting `21_Crambin` from `155.7 s → 60.5 s` (`fgm = -1`), the remaining per-iteration cost is cleanly split across four buckets:

| Remaining Bottleneck (`21_Crambin`, 6 iters) | Time | % of Iter | Recommended Next Step | Est. Gain |
|---|---:|---:|---|---|
| **1. `SCF - Fock Diagonalization`** (`cuSOLVER`) | 11.39 s | 28.0% | **Subspace / Density-Matrix Purification (SP2 / TC2) or FP32-assisted / multi-GPU eigensolve**, plus enabling active-window pseudo-diag once SCF converges past `diis_err < 1e-2`. | 2×–4× on converged tail |
| **2. `Exchange-correlation Fock`** (`g2g`, `gpu_compute_density` = 6.8 s) | 9.52 s | 23.4% | **Sparse / AO-screened `gpu_compute_density`** (`cut_m` locality) + **IBP GGA** (eliminates Hessian `8×` arrays, halving XC VRAM & FLOPs so far more of Crambin's 90.6 GB grid fits in VRAM). *(Note: `free_global_memory = -1` VRAM accounting OOM is now resolved.)* | 1.5×–3× XC |
| **3. `SCF acceleration setup`** (`BChange` 5.89 s + `DIIS commut` 3.34 s) | 9.36 s | 22.8% | **GPU cuBLAS offload** for `BChange_AOtoON` (`2×DTRMM`) + low-rank `DIIS commut` (`DGEMM(M, NCO, M)` + `DSYR2K`) when `M >= 2048` — keep `Xmat`/`F'` resident on GPU across `BChange → commut → DIIS → cuSOLVER` to also remove H2D/D2H transfers! | 1.5×–2.5× accel setup |
| **4. `Coulomb fit + Fock`** (`gpu_level=5`) | 6.06 s | 14.8% | **(a)** Eliminate `my_fock[]` local-memory spilling (`ld.local.f64` observed in PTX due to dynamic loop index `j` at block-reduction tail in `coulomb_energy.h`) via compile-time unroll/register promotion. **(b)** Schwarz / multipole far-field screening of `(uv|P)` pairs (`O(N^2)` → `O(N log N)` for >500 atoms). **(c)** Auto-switch `MEMO = .false.` (`gpu_level=5`) when estimated `cool/cools` exceeds host RAM budget (on `20_Olestra`, drops RAM `19.9 GB → 5.75 GB` and time `29.5 s → 16.15 s`). | 1.5×–3× Coulomb |
| **5. Host RAM (`16.3 GB` on Crambin)** | — | — | **Packed symmetric/antisymmetric DIIS history (`fockm`/`FP_PFm`)**: currently `2 × 15 × 247 MB = 7.42 GB` full square storage; packed triangles halve it (`−3.71 GB`) and halve DRAM traffic. Also stop allocating unused `Ginv_vec(MMd)` (`−619 MB`) and `Gmat_vec(MMd)` (`−619 MB`). | **−5.0 GB RAM** |
| **6. SCF Convergence on 600+ Atom Proteins** | — | — | `initial_guess=0` (`H_core`) starts Crambin at `+46,281 Eh`; `initial_guess=1` (aufbau) starts at `-341 Eh` (`0.007 s`) but still swings `+29,562 Eh` on Step 2 due to unscreened non-idempotent diagonal occupations. Implementing a **Superposition of Atomic Potentials (SAP)** or **SAD** initial guess + **ADIIS/EDIIS** early-stage damping (`conver_method=6`) is the key to converging Crambin-class proteins in <40 steps. | **Converges huge proteins** |
