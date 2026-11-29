# SCF & Simulation Step-Count Reduction — New Approaches (2026-11-29)

**Status:** IN PROGRESS — **Phase 1 (RC-4 bug fixes + Strategy 2) & SCF Algebra/Pseudo-Diag Wave (Strategy 6B + ON-basis algebraic reductions + triangular `DTRMM`) IMPLEMENTED & VERIFIED**; Phase 2 smearing / spin-decoupled DIIS / always-on EDIIS blend in `conver_method=2` **TESTED & REJECTED** (data in §5); Phases 3–4 (`g2g` IBP GGA, grid slicing, `Rho_LS`) queued.
**Companion to:** [`scf_iteration_reduction_strategies_2026_06_14.md`](scf_iteration_reduction_strategies_2026_06_14.md) (the earlier 18-item master catalogue).

Per-iteration BLAS/LAPACK and CUDA kernels are now near their hardware floors (10–20× faster than baseline), leaving **iteration count** and **algorithmic reformulation** as the dominant remaining levers. This document records four structural root causes discovered directly in `lioamber/` and `g2g/` traces, followed by **8 original approaches** spanning precision, convergence criteria, slicing mechanisms (grid, operator, orbital subspace, basis, spectral time-step), and electronic-structure physics.

---

## 0. Constraints & Evaluation Protocol

Every change is governed by LIO's established rules:
- **Correctness is primary:** All e2e tests (`make check` / `cd test && ./new_tests.py`) must pass within energy/force/dipole tolerances; kernel changes verified with `compute-sanitizer --tool racecheck` on `test/unit_tests/kernels/`.
- **Heme (`13_Heme`) Lyapunov-chaos discipline:** Always benchmark on the **median iteration count across `OPENBLAS_NUM_THREADS ∈ {1, 4, 6, 8}`** (plus default auto-tune), and verify basin stability (`E = -2829.6326 ± 10 µHa` for partial energy / `-3139.2122 ± 10 µHa` for full `E_KS`). Never judge a change on a single lucky OMP run.
- **Fosfato (`03_fosfatoQMMM`) bistability guard:** Validate deterministic closed-shell accuracy/iters carefully (`-2148.6509` basin; beware `free_global_memory=-1` rebalancer nondeterminism documented in `research/cpu/density_blas3_dead_end_2026_06_19.md`).
- **No-toggle rule:** Optimizations ship unconditionally or stay out—no new `LIO_*` env levers.

---

## 1. Four Structural Root Causes Found Directly in the Code

### RC-1. Heme's ~200-iteration limit cycle (`DIIS_err ≈ 0.03–0.05`)
Trace inspection of `test/LIO_test/13_Heme/output` shows that on a 288-iteration run, heme drops to `E ≈ -2829.60` by iter 36, then spends **~220 consecutive iterations (iters 35–260)** trapped oscillating between `-2829.48` and `-2829.65` with `DIIS_err` pinned at `0.02–0.05`. Once numerical drift ejects it around iter 265, it converges in **~23 steps**. Breaking this Fe-$3d$ limit cycle is the primary 2×–5× lever on hard transition-metal SCF.

### RC-2. Non-variational explicit-Laplacian GGA & FP32 noise amplification (`g2g/`)
`g2g/pointxc/calc_ggaOS.h`, `pbeOS_main.h`, `pbeOS_corr.h`, `calc_ggaCS.h`, and `pbeCS.h` implement the 1996 Burke explicit-Laplacian/Hessian formula (`rlap`, `delgrad = g^T H g / |g|`, 2nd XC derivatives `Fss`, `hTT`, `hBT`) in FP32 (`float`):
- On a finite Lebedev/Becke quadrature grid, $\sum_p w_p v_{\text{xc}}^{\text{Laplacian}} \phi_\mu \phi_\nu \neq \partial E_{\text{xc}}^{\text{grid}} / \partial P_{\mu\nu}$ (integration by parts is only exact in the continuum). The Fock operator has a non-variational curl component that destabilizes DIIS and breaks gradient consistency for EDIIS/ODA/line search.
- `calc_ggaOS.h` (lines 70–103) divides by `dgrad_a`, `dgrad_b`, `dgrad` **without** the `grad2 < MIN_PRECISION` floor present in `calc_ggaCS.h:56`. Evaluating `1/|g|`, `t^6`, `Q8`, and `hTT` in 24-bit float injects pointwise potential noise near nuclei and density tails.

### RC-3. Missing $E_{\text{xc}}$ during SCF makes $\Delta E$ first-order ($O(\|\delta P\|)$) instead of variational ($O(\|\delta P\|^2)$)
By default `energy_all_iterations = .false.` (`lioamber/init_lio.f90:85`), so `SCF.f90:542–670` sets `Exc = 0.0D0` on every SCF iteration and evaluates `E = E1 + E2 + En` (missing `-309.6 Eh` on heme!).
- At the KS stationary point, $\delta(E_1 + E_2 + E_{\text{xc}}) = 0$ (quadratic $O(\|\delta P\|^2)$), whereas $\delta(E_1 + E_2) = -\delta E_{\text{xc}} \approx -\mathrm{Tr}(V_{\text{xc}}\,\delta P) = O(\|\delta P\|)$—**100× larger**!
- In `test/LIO_test/13_Heme/output.ok` (iters 126–133), `diis_err < 1e-4` and `ΔRho < 5e-6` hold for **8 consecutive iterations**, yet `ΔEnergy` bounces at `5e-5`–`1.4e-4`, preventing the shipped E1 stop criterion (`conv_ediff_tol = 5e-6`) from firing.
- The same partial energy feeds DIIS rollback (`converger_commons.f90:396`) and EDIIS (`converger_commons.f90:53` only enables `energ_all_iter` for `conver_method = 4, 5`, omitting `6`).

### RC-4. Seven concrete bugs + drag mechanisms in `converger_subs/`, `SCF.f90`, and `scf_extrapolation.f90`
1. **Open-shell EDIIS overwrites beta with alpha:** `converger_commons.f90:174–175` passes `(fock_op, dens_op)` instead of `(fock_opb, dens_opb)` for `spin = 2`.
2. **EDIIS never receives $E_{\text{xc}}$:** `converger_commons.f90:53` forces `energ_all_iter = .true.` only for `conver_method == 4 .or. 5`, not `6`.
3. **ADIIS `BMAT` mathematically wrong:** `converger_ediis.f90:153` adds the linear term `trace1 + trace2` into the quadratic matrix `BMAT(ii,jj)` and omits `nlast` from the loop.
4. **EDIIS objective vs gradient factor-of-2 mismatch:** `converger_ediis.f90:118–131, 567–573, 610–611` drops the `0.5` in `f(c) = Σ c_i E_i - ½ Σ c_i c_j B_ij` and drops the `2` when differentiating `c^T B c`.
5. **EDIIS/ADIIS solvers destroy the simplex optimum:** Both `get_coefs_dfp` (`:332–339`) and `get_coefs_charly` (`:464–471`) square every optimal coefficient (`coef = coef**2 / sum(coef**2)`) after solving on the simplex!
6. **EDIIS DFP convergence check inverted:** `converger_ediis.f90:270, 282` tests `if (check_val > 1.0D-7) exit`, aborting on iteration 1 whenever *unconverged*. Also `EDIIS_start = 1D-20` (`converger_data.f90:29`) prevents activation.
7. **Stale `fock_damped` on DIIS rollback:** `converger_commons.f90:220–234` only updates `fock_damped` on damping iterations; if rollback triggers at iter $k > 2$, it mixes 91% of the **iter-2 Fock matrix** into iter $k$.
8. **Forced heavy iter-2 damping drag on warm starts:** `converger_commons.f90:292–293` forces `damping_factor = 10` (only 9.1% new Fock) at `niter = 2` even when ASPC / `VCINP` starts near convergence.
9. **Cross-spin `HL_gap` bug:** `SCF.f90:807–809` computes `abs(min(LUMO_a, LUMO_b) - max(HOMO_a, HOMO_b))` instead of true per-spin gaps `min(Δ_α, Δ_β)`.
10. **Unscaled Lagrange border in DIIS:** `converger_diis.f90:211–246` pairs `EMAT ~ 1e-9` with border `-1.0D0`, creating an artificial $10^{10}$ scaling imbalance in `DGELS`.
11. **Moving-basis metric error in ASPC:** `scf_extrapolation.f90:15–18, 195–212` extrapolates raw AO `P` with Lagrange weights `[4, -6, 4, -1]` (L1 noise gain = 15×), violating $\mathrm{Tr}(P_{\text{pred}} S(t+1)) = N$ when nuclei move.
12. **Redundant `DSPMV` in `int3lu`:** `subm_int3lu.f90:189–191` computes `Eb = af^T Gmat af` via `DSPMV` even though `af = Ginv * Rc` with exact Cholesky inverse (`subm_int2.f90:422–427`), so $a_f^T G a_f = a_f^T R_c = E_a$ to machine precision (`E2 = 0.5 * Ea`).

---

## 2. Eight Original Approaches (Estimates, Potential Improvements & File Changes)

### Strategy 1 — Variational Integration-by-Parts GGA (Pople–Gill–Johnson) + Selective FP64 Point-XC
- **Category:** Precision architecture & variational physics (`g2g/`).
- **Mechanism:**
  - **Stage 1A (bug fix + selective FP64):** Guard `grad2 < MIN_PRECISION` in `calc_ggaOS.h`, and promote only the point-XC functional evaluation (`gpu_accumulate_point[_open]` + `calc_ggaOS`/`calc_ggaCS`, ~4% of GPU time) to FP64 while keeping the $O(P M^2)$ density contraction in FP32.
  - **Stage 1B (structural reformulation):** Replace the explicit-Laplacian GGA potential with Pople–Gill–Johnson (1992) integration by parts:
    $$V^{\text{IBP}}_{\mu\nu} = \sum_p w_p \left[ \frac{\partial f}{\partial \rho}\,\phi_\mu \phi_\nu + 2 \frac{\partial f}{\partial \gamma}\,(\nabla\rho) \cdot (\phi_\mu \nabla\phi_\nu + \phi_\nu \nabla\phi_\mu) \right]$$
    Eliminates all 6 basis-function Hessian channels, $\nabla^2\rho$, $1/|\nabla\rho|$, and 2nd XC derivatives (`hTT`, `hBT`, `Fss`), making $V_{\text{xc}} = \partial E_{\text{xc}}^{\text{grid}}/\partial P$ exact on any finite grid.
- **Estimated improvements:**
  - *Stage 1A:* Per-step wall time: ~neutral (+0.5–1.5 ms GPU, mostly hidden under `int3lu` overlap); iteration count: cuts FP32 XC noise floor and stabilizes open-shell gradient tails (est. −5% to −15% median heme iters + eliminates `0/0` NaN hazard).
  - *Stage 1B:* Per-step wall time: **−30% to −50% `g2g` GPU/CPU time** (drops 60% of density/function FLOPs and >50% GPU VRAM cache: heme `5.9 GB → ~2.3 GB`); iteration count: eliminates non-variational curl noise, enabling exact EDIIS/ODA/grid slicing (est. −10% to −25% iters on noisy/hard grids).
- **Planned file changes:**
  - *Stage 1A:* `g2g/pointxc/calc_ggaOS.h`, `g2g/pointxc/calc_ggaCS.h`, `g2g/cuda/kernels/accumulate_point.h`, `g2g/cpu/iteration.cpp`.
  - *Stage 1B:* `g2g/pointxc/pbeCS.h`, `g2g/pointxc/pbeOS_main.h`, `g2g/pointxc/pbeOS_corr.h`, `g2g/pointxc/pbeOS_exch.h`, `g2g/cuda/kernels/energy.h`, `g2g/cuda/kernels/energy_open.h`, `g2g/cuda/kernels/rmm.h`, `g2g/cuda/kernels/functions.h`, `g2g/cuda/iteration.cu`, `g2g/cpu/iteration.cpp`, `g2g/cpu/functions.cpp`, `g2g/partition.h`, `g2g/partition.cpp`.

---

### Strategy 2 — Free GPU-Reduced Variational $E_{\text{KS}}$ + Harris–Foulkes Bracketing Criterion
- **Category:** Convergence criteria & zero-cost GPU scalar reduction (`g2g/` + `lioamber/`).
- **Mechanism:**
  - `calc_ggaOS`/`calc_ggaCS` already computes `exc_corr` at every grid point every iteration; add a warp/block reduction inside `gpu_accumulate_point[_open]` into a single device `double` accumulator (`atomicAdd`, 8 bytes D2H—eliminating the per-point `energy_gpu` array D2H copy and CPU loop in `iteration.cu:1754`).
  - Always feed true variational $E_{\text{KS}} = E_1 + E_2 + E_n + E_{\text{xc}}$ into `SCF.f90` on every iteration (so `e_diff = |ΔE_KS|` scales as $O(\|\delta P\|^2)$ instead of $O(\|\delta P\|)$).
  - Compute the Harris–Foulkes energy $E_{\text{HF}}$ from eigenvalues (`Eorbs`) + $E_2, E_{\text{xc}}, \mathrm{Tr}(V_{\text{xc}} P)$, and use `|ΔE_KS| < conv_ediff_tol` (or `|E_KS - E_HF|`) in `converger_check`.
  - Simultaneously fix `fock_damped` (`converger_commons.f90`) so rollback damps against the *previous* iteration's Fock instead of iter 2's stale Fock, and make rollback check true $\Delta E_{\text{KS}}$.
- **Estimated improvements:**
  - Per-step wall time: **~0 ms overhead** on default runs; **−2 to −5 ms/iter** when `energy_all_iterations=t` (eliminates per-group D2H point-energy copy & sync).
  - Iteration count: **−5 to −8 iterations** off the heme noise tail (`13_Heme`: ~5–8% reduction alone, zero trajectory risk); **−1 to −2 iterations** on fosfato/closed-shell tails.
- **Planned file changes:**
  - `g2g/cuda/kernels/accumulate_point.h`, `g2g/cuda/iteration.cu`, `g2g/partition.cpp`, `g2g/cpu/iteration.cpp`, `g2g/init.cpp` (scalar energy reduction fast path).
  - `lioamber/SCF.f90`, `lioamber/converger_data.f90`, `lioamber/converger_subs/converger_commons.f90`.

---

### Strategy 3 — In-Place Multi-Resolution Grid Slicing (Nested SG-1 Pruning + Coarse→Fine Prefix Launch)
- **Category:** Spatial/quadrature slicing (`g2g/` + `lioamber/SCF.f90`).
- **Mechanism:**
  - **Radial-dependent SG-1 angular pruning:** Use 50 angular points on innermost core and outermost asymptotic shells, 116 on transition shells, and 194 on valence bonding shells in `regenerate_partition.cpp` (cuts grid points ~35–45% everywhere with <10 µHa energy shift).
  - **Zero-repartition nested prefix slicing:** Sort points within each `PointGroup` into `[0 .. n_coarse)` (every 2nd radial shell with doubled weights) + `[n_coarse .. n_full)` (complement). During early SCF (`diis_error > 5e-3`), launch GPU/CPU XC kernels with `npoints_active = n_coarse` on the exact same cached buffers (zero `partition.regenerate()` cost). When `diis_error < 5e-3`, flip to `n_full` and flush DIIS history once for 4–6 exact-grid polishing iterations.
- **Estimated improvements:**
  - Per-step wall time: **−35% to −50% XC cost** (SG-1 pruning on every iter; nested coarse prefix gives **−65% to −75% XC cost** during early/wild iters).
  - Iteration count: neutral to −5% (coarse phase avoids early fine-grid noise; clean DIIS flush prevents poisoning).
- **Planned file changes:**
  - `g2g/regenerate_partition.cpp`, `g2g/partition.h`, `g2g/partition.cpp`, `g2g/cuda/iteration.cu`, `g2g/cpu/iteration.cpp`, `g2g/init.cpp`, `lioamber/SCF.f90`, `lioamber/gpu_interface.f90`.

---

### Strategy 4 — Bug-Fixed Smooth ADIIS↔CDIIS Blending + Exact `EMAT` Equilibration + Spin-Decoupled Open-Shell DIIS
- **Category:** SCF accelerator algebra & bug remediation (`lioamber/converger_subs/`).
- **Mechanism:**
  1. **Exact `EMAT_aux` equilibration:** Normalize the $B$-block by `s = max|EMAT|` before `DGELS` so the Lagrange border `-1.0` matches the matrix scale (exact mathematical identity, zero bias, eliminates $10^{10}$ artificial scaling mismatch).
  2. **Fix all 7 bugs in `converger_ediis.f90` & `converger_commons.f90`:** Fix spin=2 alpha-overwrite, enable `energ_all_iter` for EDIIS, fix ADIIS `BMAT` formula, fix EDIIS `0.5`/`2` factors, replace broken DFP/Charly solvers with a clean active-set / projected-gradient simplex QP solver without coefficient squaring.
  3. **Smooth ADIIS+CDIIS convex blending (Garza & Scuseria 2012):** Blend $F_{\text{new}} = (1-\alpha) F_{\text{ADIIS}} + \alpha F_{\text{CDIIS}}$ smoothly with $\alpha \in [0, 1]$ mapped across `diis_error ∈ [1e-3, 5e-2]` (zero extra Fock/energy builds; guarantees downhill progress out of heme's `0.03–0.05` limit cycle without discontinuous switching shocks).
  4. **Spin-decoupled / spin-normalized open-shell DIIS:** Evaluate independent $\alpha/\beta$ DIIS weights (or scale-normalized spin blocks) so high-spin Fe(II)'s stiff filled $d^5$ channel is not destabilized by the soft $d^1$ minority channel.
- **Estimated improvements:**
  - Per-step wall time: ~neutral (<0.2 ms for 15×15 QP).
  - Iteration count: **−40% to −70% median heme iterations** (target: breaking the 220-iter limit cycle from median ~142 down to ~40–70 iters) and **−10% to −20% on fosfato** (eliminating early wild overshoots).
- **Planned file changes:**
  - `lioamber/converger_data.f90`, `lioamber/converger_subs/converger_commons.f90`, `lioamber/converger_subs/converger_diis.f90`, `lioamber/converger_subs/converger_ediis.f90`.

---

### Strategy 5 — Residual-Driven Dynamic Smearing (FON-DFT / Mermin Free-Energy Annealing on Per-Spin Gaps)
- **Category:** Electronic-structure physics (`lioamber/`).
- **Mechanism:**
  - Fix `HL_gap` in `SCF.f90:807–809` to compute true per-spin gaps $\Delta_\alpha, \Delta_\beta$.
  - Apply Fermi–Dirac fractional occupations $f_i^\sigma = [1 + \exp((\varepsilon_i^\sigma - \mu_\sigma)/k_B T_\sigma)]^{-1}$ inside `Dens_build.f90` with electronic temperature dynamically tied to the residual: $k_B T_\sigma = \min(T_{\max}, \gamma \cdot \|[F_\sigma, P_\sigma]\|)$ gated on small spin gap ($\Delta_\sigma < 0.15$ Eh) and `diis_error > 1e-3`, automatically annealing to exact $T = 0$ (integer occupation) below `1e-3`.
  - Operates purely on the current iteration's eigenvalues (no inter-iter MO alignment assumption like the rejected Saunders–Hillier shift) and is an automatic bit-identical no-op on well-gapped closed-shell systems.
- **Estimated improvements:**
  - Per-step wall time: **0 ms overhead** (20-line bisection for $\mu_\sigma$ + column scaling before existing `DSYRK`).
  - Iteration count: **−50% to −75% on heme and small-gap transition metals** (target: 142 → 35–60 iters, collapsing OMP spread); 0 regression on closed-shell benchmarks.
- **Planned file changes:**
  - `lioamber/SCF.f90`, `lioamber/typedef_operator/Dens_build.f90`, `lioamber/typedef_operator/typedef_operator.f90`, `lioamber/converger_data.f90`.

---

### Strategy 6 — Dual-Scale Slicing: (6A) Frozen-XC / Coulomb-Inner Micro-Iterations & (6B) Frontier Active-Space Diag + Cayley Outer Rotation
- **Category:** Operator & orbital-subspace slicing (`lioamber/`).
- **Mechanism:**
  - **6A (Coulomb-inner / XC-outer):** On heme, `g2g` XC (47 ms) is **9.2×** more expensive than GPU `int3lu` Coulomb (5.1 ms); on CPU builds `g2g` is 88% of wall time. Hold $V_{\text{xc}}$ frozen for $m = 2\text{–}4$ inner Hartree-only iterations during early charge-sloshing phases (`rho_diff > 1e-3`), relaxing violent $4\pi/q^2$ Coulomb oscillations before paying for the next grid XC integration.
  - **6B (Frontier diag + perturbative/Cayley outer coupling):** Transform $F'$ to the previous MO basis; diagonalize *only* a tiny active frontier window ($n_{\text{act}} \approx 24\text{–}40$ orbitals around HOMO/LUMO) and apply a clamped first-order rotation $X_{ia} = \mathrm{clamp}(F^{\text{MO}}_{ia}/(\varepsilon_i-\varepsilon_a), -\theta_{\max}, \theta_{\max})$ + Cholesky-QR retraction to update $C_{\text{occ}}$ without full $M \times M$ `DSYEVD` once `diis_error < 1e-2` (one final `DSYEVD` at convergence for canonical `Eorbs`).
- **Estimated improvements:**
  - Per-step wall time: **−30% to −50% outer XC calls** (6A, biggest on CPU/large grids); **−50% to −70% diagonalization wall time** on late iters (6B, cutting the 35% heme / 50% `multiZn` `DSYEVD` pole).
  - Iteration count: 6A cuts outer SCF cycles by **−25% to −40%** in early charge-sloshing regimes; 6B's clamped $\theta_{\max}$ acts as an orbital-rotation trust region stabilizing near-degenerate steps.
- **Planned file changes:**
  - *6A:* `lioamber/SCF.f90`, `lioamber/converger_subs/converger_commons.f90`.
  - *6B:* `lioamber/SCF.f90`, `lioamber/typedef_operator/Diagon_datamat.f90` (new `Pseudo_diagon_frontier` helper).

---

### Strategy 7 — Metric-Invariant Geometry-Weighted Extrapolation + Dropping Iter-2 Drag + Analytic-$E_2$ GPU ODA / Line Search
- **Category:** Trajectory, CDFT, geometry-opt & line-search slicing (`lioamber/` + `g2g/`).
- **Mechanism:**
  1. **Metric-consistent extrapolation:** Extrapolate $P'_{\text{sym}} = S^{1/2} P S^{1/2}$ (or Fock $F$) in Löwdin basis with Pulay–Fogarasi coordinate-space weights ($\min_c \|\mathbf{R}_{\text{new}} - \sum c_i \mathbf{R}_i\|^2$) instead of raw AO Lagrange `[4, -6, 4, -1]`, preserving $\mathrm{Tr}(P_{\text{pred}} S(t+1)) = N$ exactly and supporting variable geometry-opt steps. Extend to CDFT constraint-potential space + hoist fixed-geometry setup out of `cdft_main.f90`.
  2. **Remove forced iter-2 heavy damping on warm starts:** When `diis_error(1) < 0.05` (ASPC / `VCINP` / CDFT), engage DIIS at `niter = 2` instead of forcing `damping_factor = 10` (9.1% step).
  3. **Analytic-quadratic $E_2(\lambda)$ + Hermite cubic `Rho_LS` / GPU ODA:** Exploit $E_1(\lambda)$ exact-linear and $E_2(\lambda) = (1-\lambda)^2 E_2(0) + \lambda(1-\lambda) a_f(0)^T R_c(1) + \lambda^2 E_2(1)$ exact-quadratic (0 `int3lu` calls inside the $\lambda$ loop!) + GPU endpoint-density reuse (`rho_ls_density_reuse_2026_06_01.md`) + Hermite cubic interpolation using free $E'(0) = \mathrm{Tr}(F_0 \Delta P)$. Shrinks `Rho_LS` from 11–66 evals/step to 2–3 scalar evals (<0.5 ms on GPU), making **ODA** cost <5% of an iteration instead of 200–400%!
  4. **L-BFGS geometry optimizer:** Replace steepest descent + 5-point brute-force scan in `geometry_optim.f90` with L-BFGS + Wolfe backtracking.
- **Estimated improvements:**
  - Per-step wall time: `int3lu` skip inside `Rho_LS` + GPU endpoint reuse gives **~8×–12× faster `11_LinearSearchRho`**; hoisting CDFT init cuts fixed-geometry init overhead ~10×.
  - Iteration count: BOMD/ASPC **−25% to −40% further** (`4–5 → 2–3` iters/step); geometry optimization **5×–10× fewer SCF calls**; CDFT **−30% to −50% total SCF iters**.
- **Planned file changes:**
  - `lioamber/scf_extrapolation.f90`, `lioamber/converger_subs/converger_commons.f90`, `lioamber/converger_subs/converger_ls.f90`, `lioamber/faint_cpu/subm_int3lu.f90`, `lioamber/cdft/cdft_main.f90`, `lioamber/geometry_optim.f90`, `g2g/cuda/iteration.cu`, `g2g/partition.cpp`.

---

### Strategy 8 — Minimal-Basis Projection Warm-Start (`MINAO`→Target) + Interaction-Picture RT-TDDFT Time-Step Slicing
- **Category:** Basis-space & spectral time-step slicing (`lioamber/`).
- **Mechanism:**
  - **8A (`MINAO`→Target basis projection):** Solve a cheap minimal-basis SCF ($M_{\text{min}} \approx 0.4 M$, $10\times\text{–}25\times$ cheaper/iter) that includes full QM/MM point charges, molecular charge state, and metal ligand-field splitting; project $C_{\text{occ}}^{\text{proj}} = S_{\text{target}}^{-1} S_{\text{target,min}} C_{\text{occ}}^{\text{min}}$ + Löwdin orthonormalize as the target-basis guess.
  - **8B (Interaction-picture RT-TDDFT):** Diagonalize static ground-state $F_0$ once at $t=0$ and propagate $\tilde{\rho}(t) = e^{i F_0 t} \rho(t) e^{-i F_0 t}$ under only the perturbation $\Delta F(t) = F(t) - F_0$, propagating stiff $-100$ to $-260$ Eh $1s$ core oscillations analytically via elementwise phase factors $e^{\pm i(\varepsilon_p-\varepsilon_q)\Delta t}$.
- **Estimated improvements:**
  - *8A:* Fresh single-points (`fosfato`, `multiZn`, fresh TM): **25 → ~8–10 target-basis iters (−50% to −65% wall time)**; zero effect on converged result.
  - *8B:* RT-TDDFT (`05_TDDFTField`, `07_TDDFTHCL`): **5×–10× larger `tdstep`** (50,000 → 5,000–10,000 steps) + BCH order `10 → 2–4` (**−60% to −85% total TD wall time**).
- **Planned file changes:**
  - *8A:* `lioamber/initial_guess.f90`, `lioamber/basis_data.f90`, `lioamber/SCF.f90`, `dat/` (minimal basis tables).
  - *8B:* `lioamber/TD.f90`, `lioamber/propagators.f90`.

---

## 3. Summary Table & Phased Rollout Plan

| Phase | Items | Target Impact (Iters) | Target Impact (Time/Step) | Risk |
|-------|-------|----------------------|--------------------------|------|
| **Phase 1 (Bug Fixes & Low-Risk Foundations)** | RC-4 fixes (`fock_damped`, `HL_gap`, `EMAT` equilibration, `calc_ggaOS` grad guard, `int3lu` redundant `DSPMV`, iter-2 warm-start drag, EDIIS/ADIIS 7 bugs) + **Strategy 2** (free GPU scalar $E_{\text{KS}}$ + variational `e_diff` / Harris–Foulkes) | −10% to −30% (tail + warm-start + rollback) | −2% to −8% (skip redundant `DSPMV` + scalar energy reduction) | **Very Low** |
| **Phase 2 (Heme Limit-Cycle Strike)** | **Strategy 4** (smooth ADIIS↔CDIIS + spin-decoupled DIIS) + **Strategy 5** (residual-driven per-spin smearing) + **Strategy 1A** (FP64 point-XC) | **−50% to −70% on heme**; −10% to −20% on fosfato | ~neutral | Low–Med |
| **Phase 3 (Production MD / LS / CDFT)** | **Strategy 7** (Löwdin/geo-weighted ASPC, analytic-$E_2$ GPU ODA/`Rho_LS`, CDFT hoisting, L-BFGS geom-opt) | MD: **−25% to −40%**; geom-opt: **5–10×** | `Rho_LS`: **8–12×**; CDFT: **2–3×** | Low–Med |
| **Phase 4 (Engine Slicing & Reformulation)** | **Strategy 1B** (Pople–Gill–Johnson IBP GGA) + **Strategy 3** (nested grid slicing + SG-1) + **Strategy 6** (frozen-XC / frontier diag) + **Strategy 8** (`MINAO` projection + interaction-picture TD-DFT) | Fresh SCF: **−50% to −65%**; TD-DFT: **5–10× fewer steps** | **−35% to −60% per-step XC & diag** | Med–High |

---

## 4. Phase 1 Measured Results (Before vs After Bug Fixes & Foundations)

All RC-4 bug fixes plus Strategy 2 (free GPU scalar-reduced variational $E_{\text{KS}}$ via `COMPUTE_RMM_ENERGY = 4`), backward-stable Cholesky `dtrsv` in `int2`/`int3lu`, once-per-SCF physical-core SMT thread cap (when `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS` are unset), and metric-invariant Löwdin ASPC (`scf_extrapolation.f90`) were implemented and profiled on RTX 3080 Ti (SM 8.6) with CUDA (`make cuda=1 liosolo`).

### Additional Bugs Discovered & Fixed During Phase 1
1. **`Finalize SCF` cross-density mismatch (`SCF.f90`):** Final `Total energy` previously combined `E1(P_{n-1}) + E2(P_{n-1})` with `Exc(P_n)` (causing +26 µHa bias on `03_fosfatoQMMM` and +135 µHa error on `02_Fe3H2O6`). Now recomputes `E1` and `E2` on `P_final` (matching `03_fosfatoQMMM` tight `told=1e-8` reference `-2341.457279` to all 6 decimal places).
2. **`bDIIS` persistent `EMAT` corruption (`converger_diis.f90`):** `diis_emat_bias` previously multiplied `EMAT(ii,ii)` in place by `DIIS_bias = 1.05` every iteration (compounding $1.05^k$ and destroying `conver_method = 4, 5, 6`). Now applied only to a temporary `EMAT_work` copy.
3. **1-iteration-late DIIS rollback & open-shell spin-2 race (`converger_commons.f90`, `converger_data.f90`):**
   - `scf_prev_energy_rise` was previously updated in `converger_check` *after* `converger_fock`, firing 1 iter late. Now computed in `converger_setup` before `converger_fock`.
   - `converger_fock` previously mutated `scf_prev_was_diis` at the end of `spin == 1` *before* `spin == 2` called `select_methods`, causing alpha to roll back while beta ran DIIS with stale `bcoef`. Split into `scf_curr_was_diis` promoted once per iteration in `converger_setup`.
   - `fock_damped` is now maintained as a smooth exponentially-damped AO shadow and restored cleanly on rollback (healing heme's Step-4 +23.5 Eh blowup in 1 iteration instead of contaminating `EMAT`).
4. **Tight-`told` bypass in `converger_check` (`converger_commons.f90`):** Disabled relaxed E1 shortcut when `told < 1e-6` and bounded relaxed `rho_diff` by `min(conv_rho_relax, 5*told)`.
5. **UTF-8 truncation in `converger_ls.f90`:** `"Step n°"` in `A7` split the 2-byte UTF-8 `°` (`0xc2 0xb0`), emitting invalid `0xc2` bytes; fixed to `"Step # "`.
6. **Dunlap `E2 = 0.5*Ea` correction:** Direct measurement showed `|Ea - Eb| = 9.73 µHa` on `13_Heme` with `Ginv = dpotri` due to $O(\kappa(G) u)$ inversion error. Replaced naive `0.5*Ea` with exact Cholesky `dtrsv` solves ($U^T y = R_c$, $E_2 = \frac{1}{2} y^T y$, $U a_f = y$) from `dpotrf` — 2× fewer FLOPs/memory traffic AND $O(\sqrt{\kappa(G)} u) < 10^{-11}$ Eh accuracy (`coul` drops `5.35 → 4.98–5.08 ms/it` on heme).

### Before vs After Summary (`baseline_omp.json` vs `after_final.json`)

| Benchmark | BEFORE (Iters / ms·it⁻¹ / Wall) | AFTER (Iters / ms·it⁻¹ / Wall) | Δ Iters | Δ Time/Step | Δ Wall | Correctness |
|-----------|---------------------------------|--------------------------------|---------|-------------|--------|-------------|
| **`03_fosfatoQMMM` default** | 24 it / 75.9–81.7 ms (clean: 26.3–30.5) / 3.70–3.74s | **23 it** / **22.3–23.8 ms** / **1.18–1.78s** | **−4.2%** | **−71%** (vs default) / **−18%** (vs clean) | **2.1–3.1×** | **PASS** (exact `-2341.457279`) |
| **`13_Heme` default** | 133 it / 294.1 ms / 40.83s | **72 it** / **146.7 ms** / **12.23s** | **−45.9%** | **−50.1%** | **3.34×** | `-3139.212185` (within 1 µHa) |
| **`13_Heme` std OMP `{1,4,6,8}`** | `[148,185,112,138]` **MED=143.0** (`coul=5.31 ms`) | **`[112,118,74,89]` MED=100.5** (`coul=5.03 ms`; fresh `/tmp`: `[82,104,75,76]` MED=79.0) | **−30% to −45%** | `coul` **−5% to −8%** | **1.4–1.8×** | `-3139.212184` (±0 µHa across OMP!) |
| **`13_Heme` ov1 OMP `{1,4,6,8}`** | `[148,100,90,216]` **MED=124.0** (spread 90–216) | **`[112,158,104,99]` MED=108.0** (spread 99–158) | **−12.9%** | neutral | **1.15×** | `-3139.212181..85` |
| **`13_Heme` `conver_method=6` (EDIIS)** | Broken (EDIIS inactive, bDIIS diverged at step 60) | **`[83,84,99,78]` MED=83.5** (150 ms/it, circular buffer) | **−41.6%** (vs m2 base) | — | **1.7×** | `-3139.212182..85` |
| **`02_Fe3H2O6` default** | 10 it / 1.22s (clean 0.72s) | **5 it** / **0.52s** | **−50.0%** | — | **2.35×** | **PASS** (`-1720.356092`) |
| **`11_LinearSearchRho` default** | 50 it / 79.8 ms / 4.37s | **48 it** / **47.9 ms** / **2.67s** | **−4.0%** | **−40.0%** | **1.64×** | Clean UTF-8 (`-1720.356073`) |
| **`00_agua` 5-step geom-opt (Löwdin ASPC)** | Raw AO Lagrange (`stored>=2`), SCF#2 = 14 it | Metric-invariant Löwdin ASPC (`stored>=1`), SCF#2 = **8 it**, avg **7.46 it/SCF** | **−43% on step 2** | — | — | Smooth monotone descent |

All 12 GPU-native e2e tests (`00_agua`, `01_OxyMol`, `02_Fe3H2O6`, `03_fosfatoQMMM`, `04_2_ECP`, `04_ECP`, `05_TDDFTField`, `06_QMinPcharges`, `07_TDDFTHCL`, `09_TBDFT`, `15_TrpDFTD`, `16_AoD_test`) PASS 100%.

---

## 5. SCF Algebra & Active-Window Pseudo-Diagonalization Wave (Measured Results & Rejected Heuristics)

Building on top of Phase 1 (`ce24c9b2`), we systematically targeted every remaining CPU-SCF bottleneck (`diag`, `BChange AOtoON`, `DIIS commut`, `EMAT`, `DIIS_build`, `MOC base change`, `Overlap diagonalization`) and tested the Phase 2 convergence heuristics on the strict `OMP ∈ {1,4,6,8}` heme protocol.

### 5.1 Shipped Unconditional SCF Improvements (All Verified, Zero Toggles)

1. **Eliminate redundant `dens_op%BChange_AOtoON(Ymat)` + $O(M^2 N_{\text{occ}})$ low-rank DIIS commutator (`SCF.f90`, `Commut_data.f90`, `Dens_build.f90`, `converger_commons.f90`, `converger_diis.f90`, `converger_data.f90`):**
   - Since $Y^T X \equiv I$ across all orthogonalization modes, $P'_{\text{ON}} = Y^T P_{\text{AO}} Y \equiv f \, C'_{\text{occ}} C'^{\,T}_{\text{occ}}$. Caching `C_on_occ` ($M \times N_{\text{occ}}$) drops the entire $4 M^3$ `dens_op%BChange_AOtoON` congruence and evaluates $[F', P'] = f[(F' C'_o) C'^{\,T}_o - C'_o (F' C'_o)^T]$ in $4 M^2 N_{\text{occ}}$ FLOPs (vs $2 M^3$ full `DGEMM`; $N_{\text{occ}}/M = 0.228$ on heme, $0.275$ on fosfato). Safely invalidated on `niter == 1`, `tbdft_calc /= 0`, and after `do_rho_ls`.
2. **Triangular `DTRMM` congruence & multiplication for Cholesky `Xmat = L^{-T}` (`typedef_cumat/*`, `basechange_gemm.f90`, `linalg_interface.f90`, `BChange_data.f90`):**
   - Default non-Löwdin orthogonalization (`method_id = 1`) produces strictly upper-triangular $X = L^{-T}$ and lower-triangular $Y = L$. Detecting `is_upper_tri` / `is_lower_tri` once in `cumat_r%set` dispatches `change_base` to two in-place BLAS-3 `DTRMM` calls (`basechange_d_trmm_inplace`: 2× fewer FLOPs, zero scratch buffer) and `multiply` to `DTRMM`. Also fixed latent Fortran implied-`SAVE` on `mode` in `BChange_data.f90`.
   - Combined with (1), `Conv setup - BChange AOtoON` drops **3.3×–4.0×** (`18.59 → 5.70 ms/it` on heme OMP=6, `85.05 → 24.46 ms/it` on heme OMP=1, `1.77–2.23 → 0.55–0.58 ms/it` on fosfato).
3. **Occupied-only `MOC base change` during SCF + single post-SCF full transform (`SCF.f90`, `cumat_multiply.f90`):**
   - Transforms only `1:NCO` columns inside the SCF loop (`C_ao(:, 1:NCO) = X * C_on(:, 1:NCO)` via triangular `DTRMM`), deferring the full $M \times M$ transform and `standard_coefs` once to `Finalize SCF`. Cuts `MOC base change` **4.1×–6.9×** (`5.44 → 1.08 ms/it` heme median, `21.16 → 3.07 ms/it` OMP=1, `0.44 → 0.11 ms/it` fosfato).
4. **Half-bandwidth symmetric/antisymmetric DIIS & EDIIS kernels (`converger_diis.f90`, `converger_ediis.f90`):**
   - `diis_update_emat` sums only the strict lower triangle (`-2 * sum`); `diis_get_new_fock` accumulates the lower triangle in 256-row L1 tiles and mirrors to the upper triangle; `sym_trace_diff` sums lower triangle + diagonal. Cuts `DIIS update_emat` and `DIIS_build` **~1.35×–2.0×**.
5. **Fast `Overlap diagonalization` (`Gets_orthog_2m.f90`, `typedef_sop.f90`, `SCF.f90`, `Makefile.depends`):**
   - Replaced two slow gfortran `matmul`s in `matmul3` with $O(M^2)$ diagonal column scaling + single BLAS-3 `DGEMM`, and reused `X_min, Y_min` in `SCF.f90` when `do_lowdin()` is true.
6. **Active-Window Woodbury–Cayley O–V Pseudo-Diagonalization (Strategy 6B — `Diagon_datamat.f90`, `typedef_operator.f90`, `SCF.f90`):**
   - `13_Heme`'s converged spectrum has near-degenerate frontier orbitals (`gapA = 0.56 mHa`, `gapB = 2.81 mHa`) surrounded by large gaps (`36–72 mHa`) — only `W = 12` (alpha) and `W = 6` (beta) orbitals fall within `win_cut = 0.05 Ha` of the Fermi level (`W = 0` on gapped `03_fosfatoQMMM`, `gap = 176 mHa`).
   - `Pseudo_diagon_datamat` exactly diagonalizes the tiny $W \times W$ projected frontier block $F_{AA}$ via `DSYEVD(W)` (resolving near-degeneracies and level crossings identically to full `DSYEVD`), annihilates all remaining well-separated O–V couplings via 2×2 Jacobi–Cayley tangents, and applies the exact unitary Woodbury–Cayley update ($Q^T Q = I_M$) to both $C_o$ and $C_v$ in $O(M N_o N_v)$ FLOPs (`DPOTRF` + `2×DTRSM` + `DGEMM`s).
   - **Critical residual discipline:** Accepting loose `max_x <= 2.5e-2` at `diis_err < 5e-2` polluted DIIS on `13_Heme` (OMP median regressed `86 → 125`, `ov1` `108 → 182.5`). Tightening to `diis_err <= 1.5e-2` when `n_win > 0` with strict adaptive 1–3 sweep contraction gates (`sweep 2: max_x <= 3e-3`, `sweep 3: max_x <= 5e-4`, plus trailing $W \times W$ cleanup and one canonical `DSYEVD` in `Finalize SCF`) keeps density error $< 10^{-6}$ and **cuts `diag` 1.42×–1.75×** while improving `13_Heme` std OMP median from `95.5` down to `70.5`.
   - Also benchmarked `cusolverDnDsyevd` (26.9 ms at $M=685$ on consumer FP64 RTX 3080 Ti vs 22.5 ms CPU `DSYEVD` and 5.7 ms CPU Woodbury–Cayley) and OpenBLAS `DSYEVR(1..N_o+1)` (42.9 ms vs 40.4 ms `DSYEVD`), confirming CPU Active-Window Woodbury–Cayley is the fastest exact-orthogonal eigensolver on this hardware.

### 5.2 Before (`ce24c9b2`) vs After SCF Wave (`before_scf_opt.json` vs `after_scf_opt.json`)

| Benchmark | Metric | BEFORE (`ce24c9b2`) | AFTER (SCF Wave) | Speedup / Δ |
|-----------|--------|---------------------|------------------|-------------|
| **`03_fosfatoQMMM` default** (3 runs, all PASS) | Iters / `ms/it` | 23–24 it / `22.29` med | **23 it** (3/3) / **`18.13`** med | **−18.7%** total `ms/it` |
| | CPU-SCF / `diag` / `acc` / `MOC` | `10.42` / `6.25` / `3.21` / `0.44` ms | **`6.46`** / **`4.41`** / **`1.44`** / **`0.11`** ms | **1.61×** / **1.42×** / **2.24×** / **4.09×** |
| | Wall time (median) | `1.57 s` | **`1.09 s`** | **1.45×** |
| **`03_fosfatoQMMM` overlap=1** (2 runs, all PASS) | `ms/it` / CPU-SCF / Wall | `23.68` / `12.27` ms / `1.72 s` | **`18.17`** / **`6.84`** ms / **`1.12 s`** | **−23.3%** / **1.79×** / **1.53×** |
| **`13_Heme` std OMP `{1,4,6,8}`** | Iters (MED / spread) | `[112, 65, 131, 79]` (**95.5**, 65–131) | **`[67, 74, 74, 64]` (70.5, 64–74)** | **−26.2%** median iters |
| | Total `ms/it` (MED; OMP=1,6) | `156.66` (`296.1`, `147.8`) | **`106.75`** (**`171.8`**, **`102.4`**) | **−31.9%** (**−42.0%** OMP=1) |
| | CPU-SCF `ms/it` (MED; OMP=1,6) | `102.62` (`243.4`, `93.9`) | **`53.97`** (**`119.2`**, **`49.8`**) | **1.90×** (**2.04×** OMP=1) |
| | `diag` / `acc` / `MOC` (MED) | `47.98` / `43.71` / `5.44` ms | **`27.41`** / **`20.70`** / **`1.08`** ms | **1.75×** / **2.11×** / **5.02×** |
| | Wall time (MED; default) | `17.34 s` (default `20.63 s`) | **`9.60 s`** (default **`9.03 s`**) | **1.81×** (default **2.29×**) |
| **`13_Heme` ov1 OMP `{1,4,6,8}`** | Iters / `ms/it` / Wall (MED) | `108.0` / `154.06` ms / `25.49 s` | `109.0` / **`109.69`** ms / **`15.43 s`** | **−28.8%** `ms/it`, **1.65×** wall |

All 12 GPU-native e2e tests pass 100%; all 9 `13_Heme` runs converge cleanly to `-3139.212184 ± 2 µHa`.

### 5.3 Phase-2 Heuristics Rigorously Tested & REJECTED (Do Not Retry)

1. **Strategy 5 — Residual-driven dynamic per-spin Fermi–Dirac smearing (FON-DFT) — REJECTED:**
   - Non-monotone $k_B T$ drove heme to `DIIS_err = 7.7e-4` in 18 steps, then locked into an infinite period-2 bang-bang cycle ($k_B T = 0.020 \leftrightarrow 0$) because turning off smearing jumped `DIIS_err` back to `0.05`.
   - Strictly monotone cooling (`smear_cool = 0.85`, `kT_max = 0.012`, `gap_cut = 0.08`) severely regressed convergence: `13_Heme` std OMP `{1,4,6,8}` median jumped `86 → 200.5` (`[312, 201, 159, 200]`), ov1 median jumped `108 → 259.0`, `heme_omp=4` trapped in a **wrong excited basin (`-3139.211495`, +690 µHa error)**, and `03_fosfatoQMMM` regressed `23 → 33 iters`. Root cause: finite-$T$ smearing relaxes into an excited Fe-$3d$ mixture (`-3139.14`) and drops the trajectory onto the wrong side of the basin boundary when cooled.
2. **Strategy 4 (part 4) — Spin-decoupled open-shell DIIS (`EMAT(:,:,2)` independent $c_\alpha \neq c_\beta$) — REJECTED:**
   - `13_Heme` oscillated past 363 iterations at `E ≈ -3139.04`, `DIIS_err ~ 0.05`. Root cause: in UKS, Coulomb $J[P_\alpha + P_\beta]$ strongly couples $\alpha$ and $\beta$; independent weights break total charge consistency between the extrapolated $\alpha$ and $\beta$ Fock matrices.
3. **Strategy 4 (part 3) — Always-on Garza–Scuseria smooth EDIIS↔CDIIS blend in default `conver_method = 2` (`e_hi = 0.10, e_lo = 1e-3`) — REJECTED:**
   - `13_Heme` std OMP median moved marginally `86.0 → 80.5`, but building `Dens_build_ON + BMAT` added `+8.5 ms/it` (`acc: 23.2 → 32.0 ms/it`), leaving net wall time flat (`11.0 s` vs `10.9 s`), while `heme_ov1` worsened `108 → 116` and `03_fosfatoQMMM` regressed `23 → 24–25 iters` and `21.5 → 23.5 ms/it`. Reverted from `conver_method = 2` (fast lower-triangle `sym_trace_diff` retained for explicit `conver_method = 6`).
