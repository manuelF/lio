# `lio_jax` (`py/`) — Hybrid CPU + GPU JAX/Python Implementation of LIO

`py/` contains **`lio_jax`**, a complete Phase 1–4 hybrid CPU + GPU JAX/Python implementation of LIO designed as a drop-in replacement for the standalone Fortran/C++/CUDA executable (`liosolo/liosolo`).

For detailed architecture, LIO domain-convention notes, 18-case parity tables, and `OMP = {1, 4, 6, 8}` profiling benchmarks, see [`../research/py/jax_migration_report_2026_11_22.md`](../research/py/jax_migration_report_2026_11_22.md) (index: [`../research/py/INDEX.md`](../research/py/INDEX.md)).

---

## 1. Environment Setup

From the repository root (`/path/to/lio`):

```bash
# 1. Create the virtual environment and install dependencies (CUDA 12/13 JAX + NumPy + SciPy + pytest)
uv venv py/.venv
uv pip install --python py/.venv/bin/python -e "py/[dev]" "jax[cuda12]"

# 2. Recommended runtime environment variables:
#    - LIOHOME: points to repo root (for dat/basis/ and dat/ECP/)
#    - XLA_PYTHON_CLIENT_PREALLOCATE=false: avoids grabbing 75% VRAM up front
#    - JAX_COMPILATION_CACHE_DIR: persists compiled XLA GPU executables across CLI runs
source liohome.sh
export PYTHONPATH="$(pwd)/py"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$(pwd)/py/.jax-cache"
```

---

## 2. Running the Tests & Benchmarks

### A. Full Automated `pytest` Suite (`24/24` Unit + Phase 1–4 E2E Tests)
Runs all core numerical unit tests, Phase 4 physical/GPU-parity tests (`08_CDFT`, `10_TB-DLVN`, `DFT-D3`, `ECP`), and all 15 `.ok`-validated `test/LIO_test/` cases in isolated temporary directories:

```bash
PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/pytest -v py/tests/
```

Run targeted subsets with `-k`:

```bash
# Core Boys, Lebedev grid, PBE functional, and Fe(H2O)6 basis/nuclear unit tests (~2s)
py/.venv/bin/pytest -v py/tests/test_unit_core.py

# Phase 4 unit & CUDA-parity tests (DFT-D3 grad, Cl2 ECP forces, 08_CDFT, 10_TB-DLVN)
py/.venv/bin/pytest -v py/tests/test_phase4.py

# Specific e2e cases by folder name
py/.venv/bin/pytest -v py/tests/test_e2e_heme.py -k "00_agua or 02_Fe3H2O6 or 04_ECP or 13_Heme"
```

### B. Isolated Regex E2E Runner (`py/run_tests.py`)
Copies/symlinks `test/LIO_test/<case>` into a clean temporary directory so runs never collide with concurrent jobs or leave artifacts in `test/LIO_test/`:

```bash
# Run any regex of LIO_test folders (pass --keep to inspect the temporary run directory)
PYTHONPATH=py XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=py/.jax-cache \
  py/.venv/bin/python py/run_tests.py --filter_rx "00_agua|03_fosfatoQMMM|04_2_ECP|09_TBDFT|15_TrpDFTD"
```

### C. Drop-In Override via Legacy LIO's Test Harness (`test/new_tests.py`)
`py/liosolo_jax` accepts the exact same CLI flags (`-i`, `-b`, `-c`, `-v`, etc.) and writes identical output/property files as `liosolo/liosolo`:

```bash
cd test && LIOBIN="$(pwd)/../py/liosolo_jax" ./new_tests.py --filter_rx "00_agua|02_Fe3H2O6|04_ECP|09_TBDFT|15_TrpDFTD"
```

### D. Head-to-Head Section Timing & Iteration-Count Profiler (`py/compare_benchmarks.py`)
Runs both `liosolo/liosolo` and `py/liosolo_jax` with `timers = 2` across `OMP_NUM_THREADS = {1, 4, 6, 8}` (per the Heme Lyapunov-chaos rule in `CLAUDE.md`) and compares SCF iteration counts, total wall times, initialization/finalization sections, and `[iter]` steady-state medians:

```bash
# Compare specific cases across OMP={1, 4, 6, 8} and save full JSON breakdown
py/.venv/bin/python py/compare_benchmarks.py \
  --cases 02_Fe3H2O6 03_fosfatoQMMM 13_Heme \
  --omp 1 4 6 8 --jax-omp 1 4 6 8 \
  --out py/benchmark_custom.json
```

---

## 3. Navigating the Codebase

### Directory Layout

```text
py/
├── liosolo_jax               # Executable CLI wrapper -> lio_jax.cli:main
├── pyproject.toml            # Package metadata, dependencies & pytest config
├── run_tests.py              # Parallel-safe isolated e2e runner for test/LIO_test/
├── compare_benchmarks.py     # OMP={1,4,6,8} head-to-head profiler (liosolo vs liosolo_jax)
├── benchmark_*.json          # Saved Phase 1–4 & Stage-4 hybrid profiling baselines
├── lio_jax/                  # Main Python/JAX package
│   ├── cli.py                # Top-level driver & LIO-compatible output formatter
│   ├── input_parser.py       # &lio / &lionml namelist parser + .xyz reader
│   ├── constants.py          # Physical constants (BOHR, PI5, Z=1..96) & (s,p,6d) tables
│   ├── basis.py              # Basis/fitting loader & global (s, p, d) shell reorderer
│   ├── restart.py            # Packed density utilities & restart.in / restart.out I/O
│   ├── timers.py             # GPU-synced HierarchicalTimer (timers = 0|1|2) & [iter] logs
│   ├── boys.py               # Vectorized C/SciPy & differentiable FP64 JAX Boys F_n(T)
│   ├── integrals.py          # Hybrid CPU/GPU 1e, 2c metric G, 3c (ij|k) & Dunlap RI-J
│   ├── grid.py               # Chebyshev-Lebedev PointGroup partitioner & Becke weights
│   ├── xc.py                 # Tier-1 Eager, Tier-2 Pallas & Sparse+Core PBE XC + forces
│   ├── xc_pallas.py          # Unified Pallas Triton block-sparse GPU XC & force kernels
│   ├── scf.py                # Cooperative CPU+GPU RKS/UKS SCF (DIIS, damping, Rho_LS)
│   ├── forces.py             # Closed-form Hermite shift QM & QM/MM analytical gradients
│   ├── properties.py         # Mulliken, Löwdin, condensed Fukui & permanent dipole (2.54 D)
│   ├── tddft.py              # Fused GPU lax.scan RT-TDDFT (Verlet, Magnus, fields, McWeeny)
│   ├── cubegen.py            # Gaussian .cube density/orbital writer & MovieWriter
│   ├── dftd3.py              # Grimme DFT-D3(0) dispersion energy & jax.grad forces
│   ├── ecp.py                # Shell-batched SBKJC/user ECP integrals & nuclear forces
│   ├── cdft.py               # Slater-Bragg Becke populations & Newton-Raphson CDFT
│   └── tbdft.py              # Chimera Tight-Binding SCF & GPU lax.scan Magnus/DLVN TD
└── tests/
    ├── test_unit_core.py     # Boys, Lebedev quadrature, PBE CS/OS & Fe(H2O)6 unit tests
    ├── test_phase4.py        # DFT-D3 grad, Cl2 ECP forces, 08_CDFT & 10_TB-DLVN parity
    └── test_e2e_heme.py      # Parametrized e2e suite across all 15 .ok LIO_test cases
```

### Execution Flow (Start Here: `lio_jax/cli.py:main`)

1. **Frontend & Basis Initialization (`cli.py` → `input_parser.py`, `basis.py`, `ecp.py`)**:
   - `parse_namelist()` reads `&lio` / `&lionml` into `LioConfig`; `read_xyz_coords()` loads QM (`Natom`) + MM (`Nsol`) coordinates into `SystemGeometry` (preserving original `iz_orig`).
   - `load_basis_sets()` loads orbital + auxiliary fitting sets (`BasisSetData`) using `iz_orig` and reorders shells globally into `(s, p, 6d)`.
   - When `ecpmode = T`, `load_ecp_data()` reassigns `geom.iz = iz_orig - zcore` and `compute_ecp_integrals()` builds packed `V_ecp = VAAA + VAAB + VBAC`.
2. **Mode Dispatch (`cli.py`)**:
   - **Mode A (`cubegen_only = T`)** → `cubegen.py:write_density_cube`.
   - **Mode B (`timedep > 0, tdrestart = T`, skip SCF)** → `tddft.py:run_tddft`.
   - **Mode C (`tbdft_calc >= 1`)** → `tbdft.py:run_tbdft_scf` (`M_tot = MTB + M` Chimera SCF), followed by `tbdft.py:run_tbdft_td` (`tbdft_calc = 1` bias ramp or `3` DLVN).
   - **Mode D (`{CDFT}` block present)** → `cdft.py:run_cdft` (outer Newton-Raphson updating region potentials `(V_c, V_s)` around warm-started `scf.py:run_scf` sharing a single `SCFSharedInit`).
   - **Mode E (Standard RKS/UKS SCF)** → `scf.py:run_scf` (overlaps CPU `grid.py:build_dft_grid` on a background thread with `integrals.py` 1e/2c/3c setup, builds Tier-1 Eager, Tier-2 Pallas block-sparse, or fallback Sparse+Core `XCCache` in `xc.py`/`xc_pallas.py`, and dispatches `M <= 96` host LAPACK, `96 < M < 450` hybrid `cuBLAS` + `dsyevd`, or `M >= 450` full-GPU `cuSolver`), optionally followed by `tddft.py:run_tddft` (`timedep > 0`).
3. **Post-SCF Dispersion, Properties & Analytical Forces (`cli.py` → `dftd3.py`, `properties.py`, `cdft.py`, `forces.py`, `cubegen.py`)**:
   - Evaluates `dftd3.py:compute_dftd3` (`dftd3 = T`), writes Mulliken/Löwdin/Fukui/permanent dipole (`properties.py`) and Slater-Bragg `becke`/`becke_spin` (`cdft.py`), writes `.cube` files (`cubegen.py`), and computes `+dE/dR` QM + MM analytical forces (`forces.py:compute_forces` combining Hermite-shift 1e/2c/3c/QM-MM gradients, fixed-grid XC gradients, ECP forces, and `jax.grad` DFT-D3 gradients).

### Legacy Fortran / C++ / CUDA ↔ `lio_jax` Cross-Reference

| Legacy LIO Files | `lio_jax` Equivalent | Key Data Structures / Entry Points |
|---|---|---|
| `liosolo/`, `lioamber/liomain.f90` | `liosolo_jax`, `lio_jax/cli.py` | `main()`, `HierarchicalTimer` |
| `lioamber/init_lio.f90`, `lionml_subs.f90` | `lio_jax/input_parser.py` | `LioConfig`, `SystemGeometry` |
| `lioamber/basis_data.f90`, `reord.f` | `lio_jax/basis.py` | `BasisSetData`, `load_basis_sets()` |
| `lioamber/faint_cpu/`, `g2g/analytic_integral/` | `lio_jax/integrals.py`, `forces.py` | `CoulombData`, `compute_forces()` |
| `g2g/partition.cpp`, `regenerate_partition.cpp` | `lio_jax/grid.py` | `GridGroup`, `build_dft_grid()` |
| `g2g/cuda/kernels/pbe*.h`, `iteration.cu` | `lio_jax/xc.py` | `XCCache`, `evaluate_xc_closed/open()` |
| `lioamber/SCF.f90`, `diis_subs.f90`, ` lineal.f90` | `lio_jax/scf.py` | `SCFSharedInit`, `SCFResult`, `run_scf()` |
| `lioamber/properties.f90`, `fukui.f90`, `dipole_subs.f90` | `lio_jax/properties.py` | `compute_mulliken()`, `compute_fukui_*()` |
| `lioamber/TD.f90`, `propagators.f90`, `field_subs.f90` | `lio_jax/tddft.py` | `TDDFTResult`, `run_tddft()` |
| `lioamber/cubegen.f90`, `ehrensubs/MovieCube.f90` | `lio_jax/cubegen.py` | `write_density_cube()`, `MovieWriter` |
| `lioamber/dftd3/` | `lio_jax/dftd3.py` | `compute_dftd3()` |
| `lioamber/generalECP.f90`, `faint_cpu/subm_intECP*.f90` | `lio_jax/ecp.py` | `ECPData`, `compute_ecp_integrals/forces()` |
| `lioamber/cdft/`, `g2g/cuda/kernels/becke.h` | `lio_jax/cdft.py` | `CDFTConfig`, `run_cdft()`, `write_becke_files()` |
| `lioamber/tbdft_subs.f90` | `lio_jax/tbdft.py` | `TBDFTSetup`, `run_tbdft_scf()`, `run_tbdft_td()` |

---

## 5. ML RT-TDDFT Surrogates, Excited-State Dynamics & Visualization (`lio_jax.ml`, `lio_jax.dynamics`, `lio_jax.viz`)

For the interaction-picture Lie-group unitary neural RT-TDDFT accelerator (`GL4-HybridRIJ-XC`, `30×–249×` steady / `32×–43×` cold-start 50k 3-axis UV-Vis net speedups on `28,272`-atom GFP77 and open-shell Fe(II) Heme) and exact differentiable laser-pulse optimal control, see [`lio_jax/neural_tddft/README.md`](lio_jax/neural_tddft/README.md).
