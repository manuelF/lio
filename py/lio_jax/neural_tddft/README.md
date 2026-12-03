# `lio_jax.neural_tddft` — Interaction-Picture Unitary Neural RT-TDDFT & Differentiable Quantum Control

`py/lio_jax/neural_tddft/` implements two physics-preserving real-time TD-DFT capabilities on top of `lio_jax`:

1. **Pillar A — Exact Checkpointed Differentiable RT-TDDFT & Laser-Pulse Optimal Control (`diff_tddft.py`, `optimal_control.py`):** Exact reverse-mode `jax.grad` through full Dunlap RI-J + White–Bird PBE XC + unitary Magnus propagation (both closed-shell RKS and open-shell UKS) for direct laser-pulse shaping.
2. **Pillar B — 4th-Order Gauss–Legendre Interaction-Picture Unitary Neural RT-TDDFT (`GL4-HybridRIJ-XC`, `model.py`, `train.py`):** A structure-preserving Lie-group neural macro-step propagator that solves free evolution, external laser fields, and Dunlap RI-J Hartree electrostatics analytically/exactly while learning only the grid-free exchange–correlation operator $\Delta\mathbf{V}_{\text{xc}}^\theta(\operatorname{Re}\Delta\boldsymbol{\rho})$.

For the mathematical derivation and complete 8-system quantitative evaluation, see:
- **Research Plan:** [`../../../research/tddft/neural_unitary_tddft_plan_2026_12_02.md`](../../../research/tddft/neural_unitary_tddft_plan_2026_12_02.md)
- **Full Benchmark & Validation Report:** [`../../../research/tddft/neural_unitary_tddft_results_2026_12_02.md`](../../../research/tddft/neural_unitary_tddft_results_2026_12_02.md)

---

## 1. What It Does

- **Accelerates long-horizon RT-TDDFT by `30×–250×` steady-state (`10×–43×` cold-start amortized net on 10k–50k-step 3-axis UV-Vis spectra)** against both legacy Fortran+CUDA `liosolo` and exact `lio_jax`, while keeping held-out OOD dipole error at **`1.2%–1.9%`** (`r >= 0.9998`, `spec_r >= 0.99997`, `0.000 eV` peak error).
- **Handles closed-shell RKS, open-shell spin-polarized UKS (`S = 2`), heavy transition metals (`264 Ha` Fe $1s$ stiffness), and large QM/MM biomolecular pockets** (validated up to `28,272`-atom GFP77 `M = 688, R = 648` and `64`-atom high-spin Fe(II) Heme `M = 685, R = 639`).
- **Preserves exact quantum invariants over `50,000+` steps without drift:**
  - Strict Lie-group unitarity ($\boldsymbol{\rho}_{n+1} = \mathbf{U}_n \boldsymbol{\rho}_n \mathbf{U}_n^\dagger$) preserves Hermiticity, trace ($\operatorname{Tr}\boldsymbol{\rho} = N_e$), idempotency ($\boldsymbol{\rho}^2 = s\boldsymbol{\rho}$), and Pauli bounds ($\lambda_k \in [0, s]$).
  - Bias-free architecture guarantees exact equilibrium stationarity ($\Delta\mathbf{V}_{\text{xc}}^\theta(\mathbf{0}) \equiv \mathbf{0}$).
  - SCF-subspace canonicalization preserves $\boldsymbol{\rho}_0^{\text{AO}} = \boldsymbol{\rho}_{\text{SCF}}$ even on near-degenerate `0.016 eV`-gap transition metals.
  - Mixed-precision `fp32_ns64` (FP32 GL4 + 1-step FP64 Newton–Schulz polar polish) locks 50,000-step trace/idempotency drift to `~1e-8 / ~1e-9` on consumer GPUs while bypassing 64:1 gaming-GPU FP64 throttling.
- **Generalizes zero-shot across unseen laser shapes, chirps, polarizations, and macro-step sizes `K`:**
  - External fields $\mathbf{V}_{\text{ext}}(t)$ are integrated analytically via alias-free piecewise-linear Filon quadrature (zero learned field parameters).
  - Stage-0 direct $\Delta\mathbf{V}_{\text{xc}}$ supervision trains a timestep-agnostic operator in `3–62 s`, allowing zero-shot transfer across `K ∈ {10, 20, 25, 50, 100}`.
- **Streams `50,000+`-step rollouts in constant $O(R^2)$ VRAM** (`< 4 GB` on RTX 3080 Ti at `R = 648` / `S = 2, R = 639`) via `rollout_unitary_streaming_field` and packed upper-triangle `q_rij(fp32)`.
- **Optimizes ultrafast laser pulses end-to-end via exact reverse-mode AD** (`optimize_laser_pulse` / `optimize_laser_pulse_neural`), with verified `~1e-7` finite-difference gradient parity on both RKS and UKS.

---

## 2. What It Does NOT Do (Honest Scope & Limitations)

- **Not geometry-transferable yet (fixed-nuclei scope):** Each trained checkpoint is bound to a single molecular geometry / QM/MM configuration. It does **not** currently perform coupled nuclear–electron Ehrenfest MD across changing nuclear coordinates (that requires an $E(3)$-equivariant geometry-conditioned auxiliary XC model).
- **Not faster for a single ultra-short cold-start run (`< ~2,400–2,900` exact steps):** Generating the short exact training trajectories (`1,680–1,800` exact steps) plus SCF, `Q_rij`, and Stage-0 training takes `~219 s` on GFP77 and `~525 s` on open-shell Heme. Exact DFT (`liosolo` / `lio_jax`) is faster if you only ever need one short trajectory below the break-even horizon.
- **Does not replace ground-state SCF:** Ground-state SCF still runs first in `lio_jax` to obtain converged canonical MOs $(\mathbf{C}_0, \boldsymbol{\varepsilon}_0)$ and the Dunlap RI-J Coulomb fit data.
- **Inherits the training functional's physics ceiling:** When trained on LIO's adiabatic TD-PBE snapshots, predictions match adiabatic TD-PBE (including PBE's known charge-transfer / Rydberg limitations). Reaching hybrid-DFT or non-adiabatic accuracy requires training $\Delta\mathbf{V}_{\text{xc}}^\theta$ on hybrid or correlated reference snapshots.
- **Not validated for extreme strong-field ionization / continuum dissociation:** Validation covers linear response through moderately strong nonlinear resonant/chirped driving (`2.5×` amplitude). Intense tunneling ionization where electrons leave the Gaussian AO basis is outside the training distribution.
- **Pure `fp32` slowly accumulates rounding drift over 50k steps:** Pure `precision="fp32"` reaches `trace_err ~ 1e-2` and `idempotency ~ 2e-3` by `50,000` steps. Always use **`precision="fp32_ns64"`** (consumer GPUs) or **`precision="fp64"`** (datacenter A100/H100 or `R <= 160`) for long production rollouts.
- **Very large `M > 1,000` full-virtual `q_rij` exceeds 12 GB VRAM:** At `M = 1,350` (`19_Valinomycin`), packed `fp32` `q_rij` is `~10.3 GB`; systems above `M ~ 900` on a 12 GB card require either an active energy window (`R < M`) or a higher-VRAM GPU (24–80 GB).

---

## 3. Architecture & File Map

| File | Responsibility |
|---|---|
| [`physics.py`](physics.py) | `prepare_tddft_system` (with SCF-subspace canonicalization), `PulseParams`, `eval_pulse_waveform`, alias-free `compute_filon_field_matrix`, `expm_unitary_ps12`, `expm_orbital_action`, `expm_unitary_pade6`, `unitary_newton_schulz_polish`, `compute_quantum_invariants`, `compute_absorption_spectrum` |
| [`diff_tddft.py`](diff_tddft.py) | Checkpointed exact MO-basis unitary Magnus `propagate_exact_tddft`, plus IPA (`propagate_ipa`) and naive macro-step Magnus (`propagate_naive_macro_magnus`) controls |
| [`optimal_control.py`](optimal_control.py) | Reverse-mode AD finite-difference verifier (`verify_tddft_gradients`) and laser-pulse optimal control (`optimize_laser_pulse`, `optimize_laser_pulse_neural`) |
| [`model.py`](model.py) | `ActiveSpaceSpec` (packed upper-triangle `q_rij` in `fp64`/`fp32`/row-scaled `fp16` + `optimization_barrier` RI-J projection/lift + orbital helpers), `ModelConfig`, fused single-pass Hartree + Neural XC (`eval_neural_xc_potential`), `GL4-IP` density & rank-$N_{\text{occ}}$ orbital steps (`unitary_step`, `unitary_step_orbital`, `orbital_newton_schulz_polish`), `rollout_unitary_neural_tddft`, `rollout_unitary_streaming_field`, `propagate_hartree_rpa`, `rollout_unconstrained_ode`, checkpoint I/O |
| [`data.py`](data.py) | Multi-regime training/OOD pulse builders (`build_training_pulses`, `build_ood_test_pulses`), exact trajectory & $\Delta\mathbf{V}_{\text{xc}}$ snapshot generation (`generate_trajectory`, `compute_exact_dvxc_targets`) |
| [`train.py`](train.py) | AdamW Stage-0 direct $\Delta\mathbf{V}_{\text{xc}}$ operator training + optional curriculum BPTT (`train_unitary_neural_tddft`, `train_unconstrained_ode`) |
| [`benchmark.py`](benchmark.py) | CLI validation & proof runner (`--suite {qoc,hcl,agua_ablation,open_shell,large_bio,large_bio_fullvirt,gfp77_proof,heme_proof}`) |
| [`animate.py`](animate.py) | Two-stage real-time TD-DFT charge & quantum electron-density animator (`--mode simulate` on GPU via `GL4-HybridRIJ-XC` `fp32_psi64` + `--q-dtype {fp32,fp16}` + `--mode render` via multiprocess `matplotlib`/`ffmpeg` to 1280×720 MP4, GIF, and PNG keyframes) |
| [`../../tests/test_neural_tddft.py`](../../tests/test_neural_tddft.py) | Automated `10`-test pytest suite covering unitarity, Filon exactness, exact parity vs `05_TDDFTField`, RKS+UKS AD gradients, packed `q_rij` algebra & gradients, invariants, checkpoints, OOD training, QOC, mixed-precision streaming, `fp32_psi64` orbital propagation, `expm_orbital_action`, and row-scaled `fp16` `q_rij` |

---

## 4. Build & Environment Setup

All commands below are run from the **repository root** (`/path/to/lio`).

### 4.1 Python / JAX GPU Environment (Required)

```bash
# 1. Create the virtual environment and install lio_jax + CUDA JAX + pytest
uv venv py/.venv
uv pip install --python py/.venv/bin/python -e "py/[dev]" "jax[cuda12]"

# 2. Load LIO environment variables (sets LIOHOME and library paths; do NOT use `set -u` before sourcing)
source liohome.sh
export PYTHONPATH="$(pwd)/py"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$(pwd)/py/.jax-cache"
```

> **Note for large `S = 2` open-shell systems (`23_Heme_TDDFT`) on 12 GB GPUs:** Set `XLA_PYTHON_CLIENT_ALLOCATOR=platform` so exact XC caches freed before neural training are immediately returned to CUDA instead of held in JAX's BFC pool.

### 4.2 Legacy Fortran+CUDA `liosolo` Build (Optional — Only for Head-to-Head Proof Benchmarks)

If you want `gfp77_proof` and `heme_proof` to run live head-to-head timings and dipole comparisons against legacy Fortran+CUDA `liosolo/liosolo`:

```bash
# Build g2g (CUDA), liblio (Fortran), and liosolo/liosolo in parallel
make -j liosolo
```

(If `liosolo/liosolo` is already built, no rebuild is needed; if absent, the proof suites still run exact `lio_jax` vs `GL4-HybridRIJ-XC` cleanly.)

---

## 5. How to Run Tests & Examples

### 5.1 Automated Verification Suite (`9/9` Tests, ~25–50 s)

```bash
source liohome.sh
PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/pytest -v py/tests/test_neural_tddft.py
```

### 5.2 Reproducing All Validation & Proof Suites

All suites write raw JSON results into `py/neural_tddft_artifacts/` (override with `--out-dir`):

```bash
# Suite 1: RKS + UKS AD gradient checks & exact vs neural Quantum Optimal Control (~2 min)
PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/python -m lio_jax.neural_tddft.benchmark --suite qoc

# Suite 2: 05_TDDFTField (HCl, 105 Ha) 6-way OOD + 100,000-step zero-shot K={10,25,50,100} (~3 min)
PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/python -m lio_jax.neural_tddft.benchmark --suite hcl

# Suite 3: 00_agua 12-way architectural ablation matrix (~4 min)
PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/python -m lio_jax.neural_tddft.benchmark --suite agua_ablation

# Suite 4: Open-shell UKS (07_TDDFTHCL + 261 Ha 02_Fe3H2O6) (~6 min)
PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/python -m lio_jax.neural_tddft.benchmark --suite open_shell

# Suite 5: Large biomolecules (15_TrpDFTD + 03_fosfatoQMMM 2,954 MM) — active window & full valence+virtual (~8 min)
PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/python -m lio_jax.neural_tddft.benchmark --suite large_bio
PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/python -m lio_jax.neural_tddft.benchmark --suite large_bio_fullvirt

# Suite 6: 22_GFP77_TDDFT_QMMM (28,272 atoms, M=688, R=648, 10k-50k live proof vs Fortran+CUDA, ~14 min)
source liohome.sh && PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/python -m lio_jax.neural_tddft.benchmark --suite gfp77_proof

# Suite 7: 23_Heme_TDDFT (64-at open-shell Fe(II) Heme, S=2, 264 Ha, M=685, R=639, 10k-50k proof, ~25 min)
source liohome.sh && PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
  JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/python -m lio_jax.neural_tddft.benchmark --suite heme_proof
```

### 5.3 Standalone Exact Fortran+CUDA / `liosolo_jax` Benchmark Runs

Both new large-molecule TDDFT cases can also be executed standalone with `liosolo` or `py/liosolo_jax` (warning: full 10,000 exact steps takes ~16 min on GFP77 and ~31 min on Heme):

```bash
# GFP77 (28,272 atoms, 10,000 Magnus steps)
(cd test/LIO_test/22_GFP77_TDDFT_QMMM && OMP_NUM_THREADS=6 ./run_bench.sh output_fortran)
(cd test/LIO_test/22_GFP77_TDDFT_QMMM && LIOBIN=../../../py/liosolo_jax OMP_NUM_THREADS=6 ./run_bench.sh output_jax)

# Open-shell Fe(II) Heme (64 atoms, UKS nunp=4, 10,000 Magnus steps)
(cd test/LIO_test/23_Heme_TDDFT && OMP_NUM_THREADS=6 ./run_bench.sh output_fortran)
(cd test/LIO_test/23_Heme_TDDFT && LIOBIN=../../../py/liosolo_jax OMP_NUM_THREADS=6 ./run_bench.sh output_jax)
```

### 5.4 Real-Time Charge, Electron-Density & 10× Long-Horizon UV-Vis Animations (`animate.py`)

Generates synchronized 1280×720 30 fps MP4 + looping GIF animations showing 7-plane column-integrated quantum $\Delta\rho(\mathbf{r}, t)$, pulsing Mulliken atomic charge halos $\Delta q_A(t)$, live laser field $\mathbf{E}(t)$, induced dipole $\Delta\boldsymbol{\mu}(t)$, and fragment charge/spin transfer (`Fe`, `Porphyrin`, `Axial NO`, `Axial His` on Heme; chromophore + catalytic pocket on GFP77). For long horizons (`T >= 8 fs`, `--pulse long_pump`), Panel 1 automatically switches to a **live sharpening UV-Vis absorption spectrum $S(\omega, t)$** comparing the blurry `2.4 fs` (`~1.7 eV`) spectrum against the sharpening `23–24 fs` (`0.17–0.18 eV`) spectrum:

```bash
# 100x Sub-Picosecond Heme: 2,400,000 exact steps = 232.21 fs (47.4 min neural vs 5.05 days Fortran+CUDA, 153.6x!)
source liohome.sh && PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
  JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/python -m lio_jax.neural_tddft.animate \
  --mode simulate --case heme --pulse long_pump --n-exact-steps 2400000 --macro-k 50 --n-frames 400 --out-name anim_heme_100x_data
PYTHONPATH=py python3 py/lio_jax/neural_tddft/animate.py --mode render \
  --data py/neural_tddft_artifacts/anim_heme_100x_data.npz --out py/neural_tddft_artifacts/anim_heme_100x_tddft --fps 30 --workers 6

# 100x Sub-Picosecond GFP77 QM/MM: 1,000,000 exact steps = 241.89 fs (24.8 min neural vs 26.2 hr Fortran+CUDA, 63.4x!)
source liohome.sh && PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
  JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/python -m lio_jax.neural_tddft.animate \
  --mode simulate --case gfp77 --pulse long_pump --n-exact-steps 1000000 --macro-k 20 --n-frames 400 --out-name anim_gfp77_100x_data
PYTHONPATH=py python3 py/lio_jax/neural_tddft/animate.py --mode render \
  --data py/neural_tddft_artifacts/anim_gfp77_100x_data.npz --out py/neural_tddft_artifacts/anim_gfp77_100x_tddft --fps 30 --workers 6

# 100x Direct 1M-Step Ground-Truth Validation on HCl (07_TDDFTHCL): 1,000,000 exact steps = 96.76 fs (4.7 s steady vs 121 s Fortran / 180 s Exact JAX!)
source liohome.sh && PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
  JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/python -m lio_jax.neural_tddft.animate \
  --mode simulate --case hcl --pulse kick --n-exact-steps 1000000 --macro-k 50 --n-frames 400 --out-name anim_hcl_100x_data
PYTHONPATH=py python3 py/lio_jax/neural_tddft/animate.py --mode render \
  --data py/neural_tddft_artifacts/anim_hcl_100x_data.npz --out py/neural_tddft_artifacts/anim_hcl_100x_tddft --fps 30 --workers 6

# 10x Long-Horizon (23-24 fs): use --n-exact-steps 240000 (heme, 5.2 min) / 100000 (gfp77, 2.7 min) / 100000 (hcl, 2.5 s)
# 1x Short Baseline: use --pulse soret_laser --n-exact-steps 24000 (heme) / 10000 (gfp77), or --pulse kick --n-exact-steps 10000 (hcl)
```

*(For horizons `> 8,000` macro-steps, `animate.py` automatically engages its bit-exact two-phase chunked propagator: exact Filon quadrature during the 2 fs pump followed by zero-field `v_pack=None` chunks with live progress logging and 10× lower peak VRAM. Open `py/neural_tddft_artifacts/tddft_animations.html` in a browser to compare `100× (240 fs)` ↔ `10× (24 fs)` ↔ `1× (2.4 fs)` interactively.)*

---

## 6. Python API Quickstart

### A. Train `GL4-HybridRIJ-XC` & Run a 10,000-Step Streaming Rollout

```python
from pathlib import Path
import dataclasses
import jax
import numpy as np

from lio_jax.neural_tddft import (
    ActiveSpaceSpec,
    ModelConfig,
    PulseParams,
    build_streaming_field_nodes,
    build_training_pulses,
    compute_absorption_spectrum,
    generate_trajectory,
    load_checkpoint,
    prepare_tddft_system,
    rollout_unitary_streaming_field,
    save_checkpoint,
    train_unitary_neural_tddft,
)

# 1. Converge ground-state SCF and canonicalize MOs
case_dir = Path("test/LIO_test/00_agua")
sys = prepare_tddft_system(case_dir, "agua.in", "agua.xyz", basis_file="basis", xc_float32=True)

# 2. Freeze deep < -5 Ha cores (keeps 100% valence + virtual polarizability) & build packed RI-J
dt_fine, macro_k = 0.004, 25
dt_macro = dt_fine * macro_k  # 0.10 a.u.
n_core = int(np.sum(np.asarray(sys.eps_a) < -5.0))
space = ActiveSpaceSpec.from_system(sys, dt_macro, active_window=(n_core, sys.m), build_rij=True, q_float32=True)

# 3. Generate short exact trajectories with exact Delta V_xc targets
pulses = build_training_pulses(sys, t_total=40 * dt_macro, n_pulses=6)
train_data = [
    generate_trajectory(sys, space, name, pulse, n_macro=40, macro_k=macro_k, dt_fine=dt_fine,
                        compute_xc_targets=True, compute_vpack=False)
    for name, pulse in pulses
]

# 4. Train via Stage-0 direct Delta V_xc supervision (fast & timestep-agnostic)
cfg = ModelConfig(
    n_spin=space.n_spin, r_dim=space.r_dim, dt_macro=dt_macro, sign=sys.sign,
    md_aux=space.md_aux, k_modes=24, d_hidden=96, n_bilinear=0, n_lie=0, d_mem=0,
    use_exact_hartree=True, use_gl4=True, use_aux_xc=True, use_nonlinear=True,
    aux_xc_rank=64, factored_rank=8, n_sq=3, precision="fp32_ns64",
)
result = train_unitary_neural_tddft(cfg, space, train_data, stages=[], op_pretrain_steps=500)
save_checkpoint("py/neural_tddft_artifacts/my_model.npz", cfg, result.params)

# 5. Zero-shot 10,000-step rollout on any unseen pulse (even at 2x larger K=50!)
cfg_l, params_l, _ = load_checkpoint("py/neural_tddft_artifacts/my_model.npz")
cfg_k50 = dataclasses.replace(cfg_l, dt_macro=50 * dt_fine)
space_k50 = space.with_dt(cfg_k50.dt_macro, sys.sign)
unseen_pulse = PulseParams.gaussian_kick((0.01, -0.015, 0.012), t0=0.2, sigma=0.015, windowed=False)

ef, ec1, ec12 = build_streaming_field_nodes(unseen_pulse, n_macro=200, dt_macro=cfg_k50.dt_macro, q_sub=50)
out = jax.jit(lambda p, a, b, c: rollout_unitary_streaming_field(p, cfg_k50, space_k50, a, b, c))(
    params_l, ef, ec1, ec12
)
ev, spec = compute_absorption_spectrum(np.asarray(out["dipoles"]), dt_au=cfg_k50.dt_macro)
print("Max trace err:", float(out["trace_err_max"]), "Max idempotency:", float(out["idempotency_max"]))
```

### B. Differentiable Laser-Pulse Optimal Control

```python
from pathlib import Path
from lio_jax.neural_tddft import optimize_laser_pulse, prepare_tddft_system, verify_tddft_gradients

sys = prepare_tddft_system(Path("test/LIO_test/00_agua"), "agua.in", "agua.xyz", basis_file="basis", xc_float32=False)
print("AD vs FD grad check:", verify_tddft_gradients(sys, n_steps=16, dt_au=0.02))

qoc = optimize_laser_pulse(
    sys, objective="homo_lumo_excitation", n_steps=120, dt_au=0.02,
    n_basis=12, max_amp=0.06, fluence_weight=0.02, n_iters=25, lr=0.03,
)
print(f"HOMO->LUMO excitation: {qoc.initial_metric:.5f} -> {qoc.final_metric:.5f} e")
```

---

## 7. Headline Measured Results (RTX 3080 Ti, `fp32_ns64` Recommended Mode)

| Benchmark System | Regime & Size | OOD `dip_NRMSE` (`dip_corr`) | Direct vs Fortran `.td` | Steady Speedup (Fort / JAX) | Cold-Start Break-Even | **50k 3-Axis UV-Vis Cold-Start Net** | 50k Max Idempotency |
|---|---|---:|---:|---:|---:|---:|---:|
| **`22_GFP77_TDDFT_QMMM`** | 84 QM + 28,188 MM (RKS, `M=688, R=648, 23 Ha`) | `0.0129–0.0186` (`0.99983–0.99992`) | `0.0347` (`0.000 eV`) | **`63.5× / 65.5×`** (`K=20`) | `2,356` steps | **`32.1×`** (`3.94 hr → 7.4 min`) | **`6.9e-9`** |
| **`23_Heme_TDDFT`** | 64-at Fe(II) Heme (**UKS `S=2`**, `M=685, R=639, 264 Ha`) | `0.0177–0.0178` (`0.99984–0.99987`) | `0.0256` (`0.000 eV`) | **`155.2× / 204.0×`** (`K=50`) | `2,903` steps | **`39.1×`** (`7.61 hr → 11.7 min`) | **`7.0e-10`** |
| **`03_fosfatoQMMM`** | 34 QM + 2,954 MM (RKS, `M=364, R=340`, `fp64`) | `0.0032–0.0145` (`0.99990–1.00000`) | — | **`15.0×`** (`fp64`) / `137×` (active) | — | — | `4.7e-12` |
| **`05_TDDFTField`** | HCl (`M=21, 105 Ha`, 100k-step zero-shot `K=100`, `fp64`) | `0.0219–0.0800` (20k) | `0.1988` (100k, `spec_r=0.99984`) | **`17.1× / 19.3×`** (100k `fp64`) | — | — | `1.8e-12` |

---

## 8. GPU Roofline Optimizations (`fp32_psi64` + `expm_orbital_action` + Row-Scaled `fp16` `q_rij`)

Four `nsys`-guided optimizations push `GL4-HybridRIJ-XC` to **`70%–72%`** of RTX 3080 Ti's `912 GB/s` GDDR6X hardware ceiling (lossless `q_dtype="fp32"`) and **`3.87×–3.91×` faster** than baseline `fp32_ns64` (opt-in `q_dtype="fp16"`), while tightening quantum invariants by **100×–1000×** to machine epsilon (`~10^-14`):

1. **Cycle 1 (`jax.lax.optimization_barrier` in `ActiveSpaceSpec.project_rij`):** Stops XLA multi-consumer fusion from duplicating the `2.51 GB` `q_rij` DRAM read on open-shell (`S = 2`) Heme (`57.70 → 48.14 ms/step`, `1.20×`, zero numerical change).
2. **Cycle 2 (`precision="fp32_psi64"` rank-$N_{\text{occ}}$ orbital propagation):** Propagates occupied Slater orbitals $\mathbf{\Psi} \in \mathbb{C}^{S \times R \times N_{\text{occ}}}$ (`N_occ = 112–113` vs `R = 639–648`) with $O(R N_{\text{occ}}^2)$ FP64 polar Newton–Schulz orthonormalization instead of `4` full $R \times R$ FP64 `zgemm`s (`48.14 → 27.46 ms` Heme, `29.71 → 15.18 ms` GFP77).
3. **Cycle 3 (opt-in `q_dtype="fp16"` row-scaled packed `q_rij`):** Per-auxiliary-row `float32` scaling (`max |Q_k| / 32768`) with fused `fp16 → fp32` loads and FP32 accumulation halves GDDR6X bandwidth (`2.51 → 1.26 GB` Heme, `1.29 → 0.65 GB` GFP77) with `0.026%` relative Hartree error and zero subnormals.
4. **Cycle 4 (`expm_orbital_action` + Hermitian commutator halving):** Replaces 3 dense $R \times R$ `expm_unitary_ps12` calls + FP64 `U_64 @ Psi_64` with scaling-and-Horner skinny `(R, R) @ (R, N_occ)` actions + FP64 residual accumulation (`Psi_64 + Delta Psi`), plus exact `G2 G1 - (G2 G1)^H` (`1` `cgemm` instead of `2`).

| System (RTX 3080 Ti, `dt_macro=0.20`, `v_pack=None`) | Baseline `fp32_ns64` | Lossless `fp32_psi64` (`q=fp32`) | Max-Speed `fp32_psi64` (`q=fp16`) | Speedup vs Baseline | Speedup vs Fortran+CUDA | Same-SCF 50k-Step Dipole `r` (`NRMSE`) | Max `tr / idem` Drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| **64-at Heme (`S=2, R=639, N_occ=112, K=50`)** | `57.70 ms` | **`22.88 ms`** (`72.3%` DRAM ceil) | **`14.76 ms`** | **`2.52×` / `3.91×`** | **`397×` / `616×`** | `1.00000000` (`5.3e-5`) / `0.99999996` (`3.0e-4`) | `0.0e+0 / 1.9e-14` |
| **77-at GFP77 (`S=1, R=648, N_occ=113, K=20`)** | `29.71 ms` | **`12.05 ms`** (`70.5%` DRAM ceil) | **`7.68 ms`** | **`2.47×` / `3.87×`** | **`157×` / `246×`** | `0.9994` (`0.000 eV` @ 24 fs) | `0.0e+0 / 4.1e-14` |
| **HCl (`S=2, R=16, N_occ=4, K=50`)** | `0.259 ms` | **`0.245 ms`** (`B=256 vmap`: **`2.79 us/pulse`**) | `0.253 ms` | `1.06×` (`92.9×` batched) | `24.8×` (`2,170×` batched) | `spec_r=0.9942` @ 1M exact | `8.9e-16 / 1.0e-15` |
