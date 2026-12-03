# research/tddft — RT-TDDFT / Ehrenfest dynamics

Optimization research for the time-dependent propagation path (driven from
`lioamber/TD.f90` + `lioamber/propagators.f90`). Benchmark workload:
`07_TDDFTHCL/chloride.in` (open shell, propagator=2). **Always benchmark TD on
the long input (ntdstep=50000), never the short one** — per-step overheads are
invisible at a few hundred steps.

| File | Status | Impact | Summary |
|---|---|---|---|
| [xc_launch_overhead_group_merge_2026_06_16](xc_launch_overhead_group_merge_2026_06_16.md) | DONE | high | Predictor XC Fock build is host-launch-bound (GPU 18% util, 58 launches/step). TD-only single-cube grid merge + GlobalMemoryPool re-init fix → **-18.4% wall**. Not bit-exact (FP32 reorder). |
| [td_merge_cpu_disable_2026_06_18](td_merge_cpu_disable_2026_06_18.md) | DONE | high (CPU) | The single-cube merge above is GPU-only: on a CPU build the merged group runs serially on 1 core (`Partition::solve` gives each group `inner_threads==1`). Gated the merge on `gpu_threads>0` → CPU keeps the multi-group partition. **chloride.in 50000 steps 380→128.5 s (−66%)**, dipole test PASS (matches pre-merge `.ok`). SCF untouched (never merges). Remaining CPU lever: within-group point parallelism (risky, shared w/ SCF) or finer TD-CPU cube size. |
| [inter_step_gap_2026_05_21](inter_step_gap_2026_05_21.md) | PARTIAL | medium | Inter-step GPU idle pool; magnus host-buffer caching landed (-2.9%). Vector 4 (BLAS thread crank) DEAD; vector 1 (GPU propagator) dead for small M. |
| [multi_stream_gpu_workers_2026_05_21](multi_stream_gpu_workers_2026_05_21.md) | REJECTED | — | `LIO_GPU_THREADS=2` is 3× slower on TDDFT (host driver/cuBLAS/OMP contention). Kept opt-in, default 1. |
| [neural_unitary_tddft_plan_2026_12_02](neural_unitary_tddft_plan_2026_12_02.md) | DONE | high | Research plan & mathematical derivation for interaction-picture Lie-group unitary neural macro-step RT-TDDFT (`GL4-HybridRIJ-XC`) + checkpointed differentiable exact RT-TDDFT & laser-pulse optimal control in `py/lio_jax/neural_tddft/`. |
| [neural_unitary_tddft_results_2026_12_02](neural_unitary_tddft_results_2026_12_02.md) | DONE | high | **Full experimental validation across 7 LIO molecules (`M=19..688`, up to 28,272-atom QM/MM):** `9.97e-8` (RKS) & `2.99e-7` (UKS) exact AD parity (`xc.py` `sqrt(0)` backward fix); `1,173x` laser QOC gain (`0.161%` neural-to-exact transfer); `0.32%–1.86%` full-virtual OOD error (`r>=0.9996`, `0.000 eV` peak error) across `03_fosfatoQMMM`, `15_TrpDFTD`, and **28,272-atom `22_GFP77_TDDFT_QMMM` (`M=688, Md=1,536, R=648`)** — where packed upper-triangle `Q_rij(fp32)` + fused Hartree/AuxXC + `fp32_ns64` + streaming Filon delivers **`63.5x–129.6x` steady speedup** over Fortran+CUDA `liosolo` (`94.26 ms/step`), **`0.0347` direct NRMSE vs Fortran `.td` (`r=0.99942, 0.000 eV`)**, break-even at **`2,337–2,395` steps**, and **cold-start net speedups of `4.1x–4.2x` (10k 1-traj), `10.9x–12.0x` (10k 3-axis spectrum), `16.1x–18.5x` (50k 1-traj), and `32.1x–43.1x` (50k 3-axis UV-Vis: `3.94 hr -> 5.5–7.4 min`, `fp32_ns64` `idem=6.9e-9`)**. |
