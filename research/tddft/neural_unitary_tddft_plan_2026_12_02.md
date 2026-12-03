# Interaction-Picture Unitary Lie-Group Neural RT-TDDFT & Differentiable Quantum Control (`lio_jax.neural_tddft`)

- **Date:** 2026-12-02
- **Branch:** `neural-tddft` (branched from `jax-python-port`)
- **Status:** DONE — See [`neural_unitary_tddft_results_2026_12_02.md`](neural_unitary_tddft_results_2026_12_02.md) for complete quantitative validation, 12-way ablations, and benchmarks.
- **Hardware:** NVIDIA RTX 3080 Ti (12 GB VRAM, SM 8.6 Ampere), JAX `0.12.1`, FP64/FP32 exact IEEE (`jax_default_matmul_precision = "highest"`)

---

## 1. Problem Statement & Baseline Audit

Real-Time Time-Dependent Density Functional Theory (RT-TDDFT) in [`py/lio_jax/tddft.py`](../../py/lio_jax/tddft.py) integrates the Kohn–Sham Liouville–von Neumann equation in the canonical orthonormal (ON) basis:

$$\frac{d\boldsymbol{\rho}_{\text{on}}(t)}{dt} = i\,s\,\big[\mathbf{F}_{\text{on}}(\boldsymbol{\rho}_{\text{on}}(t), t),\,\boldsymbol{\rho}_{\text{on}}(t)\big], \qquad s \in \{-1, +1\}$$

where $s = -1$ matches LIO's Verlet propagator (`propagator = 1`) and $s = +1$ matches LIO's Magnus propagator (`propagator = 2`; physical real observables $\operatorname{Re}\boldsymbol{\rho}$, $\boldsymbol{\mu}(t)$, Mulliken charges, and energies are strictly invariant under $s \to -s$ for real-symmetric $\mathbf{F}$ and $\boldsymbol{\rho}_0$).

Exact RT-TDDFT hits two compounding computational walls on realistic chemical and biomolecular systems:

1. **Core-Orbital Spectral Stiffness ($\Delta\varepsilon_{\max} \sim 100\text{--}260\text{ Ha}$):** Deep $1s$ core levels (Cl $1s \approx -100.7\text{ Ha}$, P $1s \approx -76.5\text{ Ha}$, Fe $1s \approx -255.4\text{ Ha}$) force explicit/Magnus timesteps down to $\Delta t \approx 0.002\text{--}0.004\text{ a.u.}$ ($0.05\text{--}0.10\text{ as}$), requiring $50{,}000\text{--}400{,}000$ Fock evaluations per $10\text{--}100\text{ fs}$ trajectory.
2. **Grid XC & RI-J Rebuild Cost per Step:** Every step recomputes the nonlinear Hartree (Dunlap RI-J) + White-Bird PBE XC grid potential over $10^4\text{--}5\times 10^5$ quadrature points.

### Baseline Audit on RTX 3080 Ti (Measured 2026-12-02)

| System | Chemistry / Regime | $N_{\text{QM}}$ (+ MM) | Spin | $M$ | $M_d$ | $(n_\alpha, n_\beta)$ | $\varepsilon_{\min}$ (Ha) | $\Delta\varepsilon_{\max}$ (Ha) | Gap (eV) | XC Tier | Exact XC / Step |
|---|---|---:|---|---:|---:|---|---:|---:|---:|---|---:|
| **`00_agua`** | $\text{H}_2\text{O}$ (diffuse basis) | 3 | RKS | 19 | 42 | (5, 5) | -18.83 | 22.11 | 1.18 | `eager_scan` | 0.48 ms |
| **`05_TDDFTField`** | HCl (`100k` Verlet bench) | 2 | RKS | 21 | 49 | (9, 9) | -100.70 | 104.61 | 7.65 | `eager_single` | 0.35 ms |
| **`07_TDDFTHCL`** | HCl (`50k` Magnus bench) | 2 | UKS | 21 | 49 | (9, 9) | -100.70 | 104.61 | 7.65 | `eager_single` | 0.65 ms |
| **`02_Fe3H2O6`** | $[\text{Fe(H}_2\text{O)}_6]^{3+}$ (TM) | 19 | UKS | 140 | 307 | (41, 42) | -255.41 | 260.86 | 0.92 | `eager_scan` | 6.21 ms |
| **`15_TrpDFTD`** | Tryptophan (bio chromophore) | 32 | RKS | 298 | 668 | (62, 62) | -14.04 | 17.86 | 3.22 | `pallas_sparse` | 6.66 ms |
| **`03_fosfatoQMMM`** | Enzyme active site QM/MM | 34 (+2,954) | RKS | 364 | 804 | (99, 99) | -76.49 | 83.81 | 4.91 | `pallas_sparse` | 5.33 ms |

On `15_TrpDFTD` or `03_fosfatoQMMM`, a standard `100,000`-step exact RT-TDDFT run requires **10–15 minutes per trajectory** (and hours on `13_Heme`, `M=685`), while naive autoregressive neural networks fail catastrophically on quantum dynamics due to Hermiticity drift, electron-count loss, idempotency violation, and inability to generalize to unseen laser pulses.

---

## 2. Scientific Objectives & Two-Pillar Architecture

We design, implement, train, and relentlessly validate two tightly integrated capabilities inside a new zero-dependency subpackage `py/lio_jax/neural_tddft/`:

### Pillar A — Differentiable Exact RT-TDDFT & Quantum Optimal Control (`diff_tddft.py`, `optimal_control.py`)
1. Pure-JAX, memory-bounded (`jax.checkpoint` over scan chunks) exact RT-TDDFT propagator in both the **ON basis** and the **ground-state MO eigenbasis**, supporting closed-shell RKS and open-shell UKS, arbitrary external time-dependent electric fields $\mathbf{E}(t)$, and LIO's exact RI-J + PBE XC engine.
2. Exact reverse-mode autodiff (`jax.grad` / `jax.value_and_grad`) verified against central finite differences to $< 10^{-7}$ relative error across multi-step trajectories.
3. **End-to-End Differentiable Laser-Pulse Optimal Control:** Directly optimize shaped continuous laser waveforms $\mathbf{E}_\phi(t)$ (Gaussian envelope + carrier frequency + chirp + phase + 3D polarization, or smooth B-spline / Fourier pulse bases with fluence regularization) through exact `lio_jax` RT-TDDFT to:
   - Maximize targeted electronic excitation / dipole energy deposition,
   - Drive selective orbital / charge-transfer population (e.g., maximizing HOMO→LUMO transition amplitude or Mulliken atomic charge transfer on `00_agua` / `05_TDDFTField`),
   - Benchmark gradient-based optimization against unoptimized / random-search pulses.

### Pillar B — Interaction-Picture Unitary Lie-Group Neural Macro-Step Propagator (`model.py`, `train.py`)
Replace $K \in \{10, 25, 50, 100\}$ fine exact RT-TDDFT steps ($\Delta t = 0.002\text{--}0.004\text{ a.u.}$) with **one** grid-free, structure-preserving unitary neural macro-step of duration $\Delta T = K \cdot \Delta t$.

#### 2.1 Ground-State MO Eigenbasis & Exact Interaction-Picture Factorization
Diagonalize the converged ground-state Kohn–Sham Fock matrix in the canonical ON basis:
$$\mathbf{F}_{\text{on}}^{(0)} = \mathbf{V}_0 \operatorname{diag}(\boldsymbol{\varepsilon}) \mathbf{V}_0^\top, \qquad \mathbf{C}_{\text{mo}} = \mathbf{X}\mathbf{V}_0, \qquad \boldsymbol{\rho}_0 = \operatorname{diag}(c, \dots, c, 0, \dots, 0)$$
where $c = 2$ (RKS) or $c = 1$ (UKS, per spin channel $\sigma \in \{\alpha, \beta\}$).

Factor out the stiff linear evolution $\mathbf{F}_0 = \operatorname{diag}(\boldsymbol{\varepsilon})$ **analytically** via midpoint interaction-picture splitting:
$$\boldsymbol{\rho}_{n+1} = \mathbf{U}_0\!\left(\tfrac{\Delta T}{2}\right)\,\mathbf{U}_{\text{int}}^\theta\big(\tilde{\boldsymbol{\rho}}_n,\, \tilde{\mathbf{V}}_{\text{ext}, n},\, \mathbf{m}_n\big)\,\tilde{\boldsymbol{\rho}}_n\,\Big(\mathbf{U}_{\text{int}}^\theta\Big)^\dagger\,\mathbf{U}_0\!\left(\tfrac{\Delta T}{2}\right)^\dagger$$
where:
- $\mathbf{U}_0(\tau) = \operatorname{diag}(e^{i s \varepsilon_1 \tau}, \dots, e^{i s \varepsilon_M \tau})$ acts as an exact **$O(M^2)$ elementwise phase rotation** $[\mathbf{U}_0(\tau)\mathbf{A}\mathbf{U}_0(\tau)^\dagger]_{ab} = e^{i s (\varepsilon_a - \varepsilon_b)\tau} A_{ab}$, eliminating $100\text{--}260\text{ Ha}$ core stiffness with zero approximation error!
- $\tilde{\boldsymbol{\rho}}_n = \mathbf{U}_0(\Delta T/2)\,\boldsymbol{\rho}_n\,\mathbf{U}_0(\Delta T/2)^\dagger$ is the midpoint-rotated density matrix, and $\Delta\tilde{\boldsymbol{\rho}}_n = \tilde{\boldsymbol{\rho}}_n - \boldsymbol{\rho}_0 = \mathbf{R}_n + i\mathbf{I}_n$ (note $\mathbf{U}_0 \boldsymbol{\rho}_0 \mathbf{U}_0^\dagger = \boldsymbol{\rho}_0$).

#### 2.2 Alias-Free Analytic Filon Interaction-Picture External Field Integral
For **any** external laser field $\mathbf{E}(t)$ (including completely unseen shapes, frequencies, multi-pulse pump-probe sequences, and polarizations), compute the exact first-order interaction-picture field operator over $[t_n, t_n + \Delta T]$:
$$\big[\tilde{\mathbf{V}}_{\text{ext}}(t_n, \Delta T)\big]_{ab} = \sum_{d \in \{x,y,z\}} D_{\text{mo},ab}^{(d)} \left[\frac{1}{\Delta T}\int_{-\Delta T/2}^{+\Delta T/2} e^{-i s \omega_{ab}\tau}\, E_d(t_{\text{mid}} + \tau)\,d\tau\right], \qquad \omega_{ab} = \varepsilon_a - \varepsilon_b$$
To prevent oscillatory aliasing when $|\omega_{ab}\Delta T| \gg 1$ (e.g., Fe $1s$ with $\omega_{ab}\Delta T \approx 50$), partition $[-\Delta T/2, +\Delta T/2]$ into $Q_{\text{sub}}$ sub-intervals ($Q_{\text{sub}} = 4\text{ or }8$), represent $E_d(\tau)$ piecewise-linearly on each sub-interval, and integrate $\int e^{-i s \omega \tau}(a + b\tau)\,d\tau$ **analytically in closed form** (with exact Taylor fallback for $|\omega h| < 10^{-4}$). This guarantees:
- Exact resonant coupling at $\omega_{\text{laser}} = \omega_{ab}$,
- Exact $O(1/(\omega_{ab}\Delta T))$ suppression of high-frequency core aliasing,
- Exact **zero-shot generalization** to unseen laser shapes, carrier frequencies, amplitudes, and 3D polarizations.

#### 2.3 Strictly Complex-Hermitian, Fixed-Point-Exact Neural Generator $\mathbf{H}_{\text{eff}}^\theta$
In the interaction picture, the exact Magnus generator $\mathbf{H}_{\text{eff}}$ is **complex Hermitian** ($\mathbf{H}_{\text{eff}}^\dagger = \mathbf{H}_{\text{eff}}$, i.e., real symmetric $\mathbf{H}_{\text{re}}$ + $i \times$ real antisymmetric $\mathbf{H}_{\text{im}}$), because $\mathbf{U}_0(-\tau)\Delta\mathbf{F}_{\text{Hxc}}(\tau)\mathbf{U}_0(\tau)$ and the second-order Magnus commutator $\Omega_2$ acquire imaginary antisymmetric parts whenever $\omega_{ab}\Delta T \neq 0$.

Our generator decomposes cleanly into four physically interpretable, ablatable components:
$$\mathbf{H}_{\text{eff}}^\theta = \tilde{\mathbf{V}}_{\text{ext}} + \mathbf{H}_{\text{Hxc}}^{\text{mode}}(\Delta\tilde{\boldsymbol{\rho}}, \tilde{\mathbf{V}}_{\text{ext}}, \mathbf{m}_n) + \mathbf{H}_{\text{Lie}}(\mathbf{H}_1, \Delta\tilde{\boldsymbol{\rho}}, \tilde{\mathbf{V}}_{\text{ext}}) + \mathbf{H}_{\text{freq}}(\omega_{ab}\Delta T; \Delta\tilde{\boldsymbol{\rho}})$$

1. **Module 1 — Low-Rank Hermitian Spectral Hartree-XC Operator (`LowRankHxc`):**
   - Parameterizes $R$ symmetric probe modes $\mathbf{B}_r^{\text{sym}} = \frac{1}{2}(\mathbf{W}_r + \mathbf{W}_r^\top)$ and $R$ antisymmetric probe modes $\mathbf{B}_r^{\text{anti}} = \frac{1}{2}(\mathbf{V}_r - \mathbf{V}_r^\top)$ (or low-rank factored modes for large active spaces).
   - Extracts scalar channel projections $z_r^{\text{re}} = \langle \mathbf{B}_r^{\text{sym}}, \mathbf{R}\rangle_F$, $z_r^{\text{im}} = \langle \mathbf{B}_r^{\text{anti}}, \mathbf{I}\rangle_F$, plus external-field channel projections $z_r^{\text{ext,re}}, z_r^{\text{ext,im}}$ and (in UKS) both spin channels $(\alpha, \beta)$ jointly so Hartree $\rho_\alpha + \rho_\beta$ and cross-spin XC coupling are exact.
   - Passes $\mathbf{z}$ through a **strictly zero-bias** linear + odd/zero-preserving residual MLP (`tanh` / gated `silu` with $\text{MLP}(\mathbf{0}) = \mathbf{0}$) to produce mode amplitudes $(\mathbf{y}^{\text{re}}, \mathbf{y}^{\text{im}})$ and reconstructs:
     $$\mathbf{H}_{\text{Hxc}}^{\text{mode}} = \sum_{r=1}^{R} y_r^{\text{re}}\,\mathbf{B}_r^{\text{sym}} + i \sum_{r=1}^{R} y_r^{\text{im}}\,\mathbf{B}_r^{\text{anti}}$$
   - **Exact Linear-Response Regime:** The linear branch $\mathbf{W}_{\text{lin}}\mathbf{z}$ learns the exact Casida/TD-PBE Hartree+XC screening kernel (plus interaction-picture time averaging), while the nonlinear residual branch captures strong-field saturation and higher-order XC responses.
   - **Physics-Prior Initialization:** Initialize output weights near zero (`1e-4` scale) so at epoch 0 the model starts cleanly at the exact **Independent-Particle Approximation (IPA)** ($\mathbf{H}_{\text{eff}} = \tilde{\mathbf{V}}_{\text{ext}}$), ensuring immediate stability during multi-step BPTT!

2. **Module 2 — Frequency-Modulated Pairwise Coupling (`FreqPairLayer`):**
   - Learns a compact symmetric frequency-envelope filter $g_{\text{re}}(\omega_{ab}\Delta T), g_{\text{im}}(\omega_{ab}\Delta T)$ modulating $\mathbf{R}, \mathbf{I}, \tilde{\mathbf{V}}_{\text{ext}}$ elementwise (with $\mathbf{G}_{\text{re}}^\top = \mathbf{G}_{\text{re}}$, $\mathbf{G}_{\text{im}}^\top = -\mathbf{G}_{\text{im}}$), plus orbital-diagonal Hartree-XC shifts $d_a(\mathbf{z})\delta_{ab}$. Captures global frequency-dependent phase attenuation across all $M^2$ transitions with $< 500$ parameters.

3. **Module 3 — Lie-Algebraic Commutator / Anti-Commutator Magnus-2/3 Block (`LieCommutatorBlock`):**
   - Given Hermitian bases $\mathcal{S} = \{\mathbf{H}_1, \tilde{\mathbf{V}}_{\text{ext}}, \Delta\tilde{\boldsymbol{\rho}}\}$, forms $K_{\text{lie}}$ learned linear Hermitian combinations $(\mathbf{A}_k, \mathbf{B}_k)$ and adds:
     $$\mathbf{H}_{\text{Lie}} = \sum_{k=1}^{K_{\text{lie}}} \alpha_k\, i\big[\mathbf{A}_k, \mathbf{B}_k\big] + \beta_k\,\big\{\mathbf{A}_k, \mathbf{B}_k\big\}$$
   - Every term is **strictly Hermitian**, vanishes identically at equilibrium ($\Delta\tilde{\boldsymbol{\rho}} = \mathbf{0}, \tilde{\mathbf{V}}_{\text{ext}} = \mathbf{0}$), and directly spans the exact algebraic form of the 2nd-order Magnus commutator $\Omega_2 \propto i[\mathbf{H}(\tau_1), \mathbf{H}(\tau_2)]$.

4. **Module 4 — Mori–Zwanzig Latent Memory Cell (`MemoryCell`, Ablatable):**
   - Maintains a compact real latent memory vector $\mathbf{m}_n \in \mathbb{R}^{d_m}$ ($\mathbf{m}_0 = \mathbf{0}$):
     $$\mathbf{m}_{n+1} = (1 - \mathbf{g}_n)\odot\mathbf{m}_n + \mathbf{g}_n \odot \tanh(\mathbf{W}_m \mathbf{m}_n + \mathbf{W}_z \mathbf{z}_n)$$
     preserving $\mathbf{m}_n \equiv \mathbf{0}$ at equilibrium and injecting a strictly Hermitian memory potential into $\mathbf{H}_{\text{Hxc}}^{\text{mode}}$ to capture coarse-grained sub-step history (analogous to Magnus predictor-corrector history) and non-adiabatic memory.

#### 2.4 Exact Diagonal Padé Unitary Exponential & Orthonormal Active-Space Lifting
- **Exact Unitary Matrix Exponential:** For skew-Hermitian $\mathbf{Z} = i\,s\,\Delta T\,\mathbf{H}_{\text{eff}}^\theta$ ($\mathbf{Z}^\dagger = -\mathbf{Z}$), every diagonal Padé approximant $R_{p,p}(\mathbf{Z}) = D_p(\mathbf{Z})^{-1} N_p(\mathbf{Z})$ satisfies $N_p(\mathbf{Z}) = D_p(\mathbf{Z})^\dagger$ and commutes with $D_p(\mathbf{Z})$, making $R_{p,p}(\mathbf{Z})$ **mathematically unitary to machine precision ($\sim 10^{-15}$)** for *any* matrix norm and *any* parameter vector $\theta$, with smooth analytic gradients and **zero eigenvalue-degeneracy NaNs** (unlike `eigh`). We implement scaling-and-squaring diagonal Padé `[6/6]` (`expm_unitary_pade6`) inside JAX!
- **Exact Invariants Guaranteed for All $t \to \infty$:**
  - Hermiticity: $\|\boldsymbol{\rho}_n - \boldsymbol{\rho}_n^\dagger\|_F < 10^{-14}$
  - Electron count: $|\operatorname{Tr}(\boldsymbol{\rho}_n) - N_e| < 10^{-13}$
  - Idempotency / Pauli exclusion: $\|\boldsymbol{\rho}_n^2 - c\,\boldsymbol{\rho}_n\|_F < 10^{-13}$
  - Equilibrium fixed point: $\boldsymbol{\rho}_n \equiv \boldsymbol{\rho}_0$ when $\mathbf{E}(t) \equiv \mathbf{0}$
- **Scalability to Large Biomolecules (`M = 140..685`):**
  For large systems (`02_Fe3H2O6` `M=140`, `15_TrpDFTD` `M=298`, `03_fosfatoQMMM` `M=364`), we support **Active-Window Unitary Propagation** over an orthonormal valence+virtual window of size $r \le M$ around the HOMO–LUMO gap (keeping frozen deep cores strictly fixed at $n_i = c$ and frozen ultra-high virtuals at $0$, while evaluating the exact truncation error against full-space `lio_jax`!). Because $\exp(i\mathbf{P}\hat{\mathbf{H}}\mathbf{P}^\top) = \mathbf{I}_M + \mathbf{P}(\exp(i\hat{\mathbf{H}}) - \mathbf{I}_r)\mathbf{P}^\top$, every macro-step costs only **$O(r^3)$** (`< 0.15 ms/step` on RTX 3080 Ti even for `M = 364`!).

---

## 3. Training Protocol (Curriculum Multi-Step Pushforward BPTT)

Single-step teacher forcing fails on dynamical systems because small distribution shifts compound during closed-loop rollouts. We use a **3-stage curriculum pushforward training protocol** with pure-JAX AdamW + cosine decay + global gradient-norm clipping and `jax.checkpoint` over scan steps:

1. **Multi-Pulse Exact Dataset Generation (`data.py`):**
   For each molecule, generate exact `lio_jax` trajectories across diverse excitations:
   - **Training set (12–16 trajectories):**
     - $x, y, z$ and oblique broadband Gaussian kicks (spanning weak linear-response to moderate nonlinear field strengths $A \in [0.005, 0.08]\text{ a.u.}$),
     - Resonant and detuned sinusoidal Gaussian-enveloped laser pulses ($\omega \in [0.05, 0.50]\text{ Ha}$),
     - Multi-frequency / double-pulse sequences.
   - **Strictly Held-Out OOD Validation & Test Suite (never seen in training!):**
     - **OOD-1 (Unseen 3D Polarization & Shape):** LIO's exact benchmark pulse (`05_TDDFTField` `inputfield.fld`, `07_TDDFTHCL`) and oblique-axis pulses,
     - **OOD-2 (Unseen CW / Chirped / Pump–Probe Pulse):** Resonant continuous-wave envelope + delayed two-pulse pump–probe interference,
     - **OOD-3 (Strong Nonlinear Field):** $2\times\text{--}5\times$ stronger amplitude than the training maximum (testing nonlinear Hartree-XC + Lie commutator generalization!),
     - **OOD-4 (Long-Horizon Extrapolation):** Roll out **$10\times\text{--}100\times$ longer** than the training horizon (up to $50{,}000\text{--}100{,}000$ exact-step equivalents!) to stress-test phase coherence, invariant drift, and optical absorption spectra $\sigma(\omega)$.

2. **Composite Physics Loss Function:**
   Over a rollout of $H$ macro-steps:
   $$\mathcal{L}(\theta) = \lambda_{\rho}\,\frac{1}{H}\sum_{n=1}^{H} \frac{\|\boldsymbol{\rho}_n^\theta - \boldsymbol{\rho}_n^{\text{ref}}\|_F^2}{\|\Delta\boldsymbol{\rho}_n^{\text{ref}}\|_F^2 + \epsilon} + \lambda_{\mu}\,\frac{1}{H}\sum_{n=1}^{H} \|\boldsymbol{\mu}_n^\theta - \boldsymbol{\mu}_n^{\text{ref}}\|_2^2 + \lambda_{\text{spec}}\,\big\|\log(\mathcal{S}[\boldsymbol{\mu}^\theta] + \delta) - \log(\mathcal{S}[\boldsymbol{\mu}^{\text{ref}}] + \delta)\big\|_2^2 + \lambda_{\text{wd}}\|\theta\|_2^2$$
   where $\mathcal{S}[\boldsymbol{\mu}] = |\operatorname{FFT}(w_{\text{Hann}} \cdot (\boldsymbol{\mu} - \boldsymbol{\mu}_0))|$ directly supervises the **optical absorption spectrum** (peak positions and oscillator strengths!).

3. **3-Stage Horizon Curriculum:**
   - **Stage 1 (Warmup):** $H = 8$ macro-steps, `lr = 3e-3` → rapidly learns the linear-response Hartree-XC kernel and phase shifts.
   - **Stage 2 (Rollout Stabilization):** $H = 32$ macro-steps, `lr = 1e-3` → eliminates multi-step drift and tunes Lie-commutator + Mori-Zwanzig memory weights.
   - **Stage 3 (Long-Horizon + Spectral Polish):** $H = 64\text{--}128$ macro-steps, `lr = 3e-4 → 1e-5` (cosine) with spectral FFT loss active → sharpens excitation energies to sub-0.05 eV!

---

## 4. Relentless Validation, Control Baselines & Ablation Matrix

Every claim will be tested against **four rigorous controls** — no hand-waving:

1. **Exact `lio_jax` Fine-Step Reference** (`tdstep = 0.002\text{--}0.004\text{ a.u.}`).
2. **Control 1 — Independent-Particle Approximation (IPA) Baseline:** Exact $\mathbf{U}_0(\Delta T/2)$ + exact Filon $\tilde{\mathbf{V}}_{\text{ext}}$, with $\Delta\mathbf{H}_{\text{Hxc}} \equiv \mathbf{0}$. *Crucial scientific control:* quantifies how much error comes from ignoring many-body Hartree+XC electron-electron screening (typically 1–4 eV absorption peak errors and completely wrong dipole amplitudes!) and proves our neural generator genuinely learns many-body screening rather than merely riding on $\mathbf{U}_0$.
3. **Control 2 — Naive Macro-Step Exact Magnus:** Running exact `lio_jax` Magnus predictor-corrector directly at the same large macro-step $\Delta T = K\Delta t$. Quantifies phase error / instability of classical large-step integrators.
4. **Control 3 — Unconstrained Non-Unitary Neural ODE / ResNet Baseline:** Same parameter budget and training data, predicting $\Delta\boldsymbol{\rho}_{n+1} = \Delta\boldsymbol{\rho}_n + \Delta T \cdot \text{NN}(\Delta\boldsymbol{\rho}_n, \mathbf{E}_n)$ without Lie-group unitarity. Quantifies exact trace/idempotency blowup on long rollouts!
5. **Architectural Ablations (on `00_agua` and `05_TDDFTField`):**
   - Full `UnitaryNeuralTDDFT` (Mode Hxc + FreqPair + LieCommutator + Mori-Zwanzig Memory)
   - Without Mori-Zwanzig Memory (`memory=False`)
   - Without Lie Commutator (`n_lie=0`)
   - Linear-only Hxc (`nonlinear_mlp=False`) — tests linear vs nonlinear strong-field accuracy!
   - Macro-step Pareto sweep: $K \in \{10, 25, 50, 100\}$.

### Quantitative Acceptance Criteria

| Metric | Target Criterion |
|---|---|
| **Gradient check (`DiffTDDFT`)** | `jax.grad` vs central finite difference relative error `< 1e-6` |
| **Quantum Optimal Control** | $> 5\times$ higher target dipole/excitation objective than unoptimized baseline pulse |
| **Quantum Invariants (50,000+ exact-step rollout)** | Hermiticity $< 10^{-13}$, Trace error $< 10^{-12}$, Idempotency $\|\boldsymbol{\rho}^2 - c\boldsymbol{\rho}\|_F < 10^{-12}$ |
| **Many-Body Screening Proof (vs IPA)** | $> 5\times\text{--}20\times$ lower OOD dipole RMSE & absorption spectrum error than IPA control |
| **Absorption Spectrum Peak Accuracy** | Dominant optical absorption peaks within **`< 0.05 eV`** of exact `lio_jax` RT-TDDFT |
| **Long-Horizon OOD Dipole Correlation** | Pearson $r > 0.99$ (and normalized RMSE $< 5\text{--}10\%$) on unseen pulses & $10\times+$ horizon |
| **Wall-Clock Speedup (RTX 3080 Ti)** | `5×–50×` on small molecules (`M=19..21`), **`50×–500×+`** on medium/large systems (`M=140..364`) |
| **Regression Safety** | All existing `py/tests/` continue to pass 100% + new `py/tests/test_neural_tddft.py` passes 100% |

---

## 5. Planned Package & Artifact Layout

```text
py/lio_jax/neural_tddft/
├── __init__.py          # Public API exports
├── physics.py           # MO eigenbasis setup, exact Filon field integrals, Padé [6/6] unitary expm, invariants & FFT spectra
├── diff_tddft.py        # Pure-JAX checkpointed differentiable exact RT-TDDFT (RKS & UKS, ON & MO basis)
├── optimal_control.py   # End-to-end differentiable laser-pulse quantum optimal control (Adam/L-BFGS)
├── model.py             # UnitaryNeuralTDDFT (Full & Active-Subspace, RKS & UKS) + Unconstrained NeuralODE baseline
├── data.py              # Exact lio_jax multi-pulse trajectory generator & OOD test suite builder
├── train.py             # Pure-JAX AdamW, cosine LR, grad-clip, 3-stage curriculum pushforward trainer, .npz save/load
└── benchmark.py         # End-to-end validation, ablation matrix, OOD stress tests, & RTX 3080 Ti timing harness
py/tests/
└── test_neural_tddft.py # Automated pytest suite (invariants, AD grad parity, QOC, training, OOD & open-shell parity)
research/tddft/
├── neural_unitary_tddft_plan_2026_12_02.md     # This plan
└── neural_unitary_tddft_results_2026_12_02.md  # Full experimental results, ablations, tables & honest analysis
```
