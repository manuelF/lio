# Foundations of Molecular Modeling: Chemistry, Practical QC & The Basis of QM/MM

**Course Level:** Introductory & Conceptual Bridge Course (Zero Chemistry & Zero Quantum Mechanics Background Assumed!)  
**Format:** **18 Airy, Visual Classes** (~27 Marp slides & 4 Python-computed SVG diagrams per class; ~486 slides total)  
**Purpose:** Build complete, joyful physical and conceptual mastery of **Molecular Mechanics**, **Practical Quantum Chemistry**, and **Hybrid QM/MM Methods** *before* diving into the deep numerical & GPU engineering of LIO in [`classes/intro/`](../intro/SYLLABUS.md)

---

## Who Is This Course For?

If you looked at [`classes/intro/`](../intro/SYLLABUS.md) and thought *"Wait — I want a much gentler, intuition-first buildup of basis sets, SCF, functionals, transition states, link atoms, solvation, and QM/MM free energy before diving into LIO's internal math!"*, **this 18-class course is built right in that sweet spot.**

This course assumes only:
- Basic first-year calculus (derivatives & slopes) and vectors/matrices
- Basic comfort reading short Python/NumPy code (10–25 lines)
- **ZERO** prior chemistry, **ZERO** prior quantum mechanics, **ZERO** heavy functional analysis

Our rule throughout all 18 classes: **Pictures and physical intuition first, minimal math second, runnable toy code third.**

---

## 18-Class Progressive Syllabus

### Part I: Chemical Modeling & Classical Molecular Mechanics (Classes 01–04)
| # | Marp Deck & Rendered PDF | Core Ideas You Will Master | Hands-On Concept / Mini-Code |
|---|---|---|---|
| **01** | [01_molecules_and_energy_landscapes.md](01_molecules_and_energy_landscapes.md) · [PDF](pdf/01_molecules_and_energy_landscapes.pdf) | Atoms & bonds in 3D; `.xyz` coordinates; intuitive units ($\text{Å}$, kcal/mol, $k_B T \approx 0.6\text{ kcal/mol}$); the **Potential Energy Surface (PES)** as a mountain landscape where force = downhill slope | Reading `.xyz` files & computing bond lengths/angles in Python |
| **02** | [02_molecular_mechanics_force_fields.md](02_molecular_mechanics_force_fields.md) · [PDF](pdf/02_molecular_mechanics_force_fields.pdf) | **Balls-and-Springs Molecular Mechanics (AMBER/CHARMM):** bond springs, angle hinges, torsion twisting, Lennard-Jones steric wall + stickiness, Coulomb partial charges; the **3 walls where MM breaks** | Inspecting real AMBER water (`TIP3P`) & hydrocarbon parameters |
| **03** | [03_mm_implementation_basics.md](03_mm_implementation_basics.md) · [PDF](pdf/03_mm_implementation_basics.pdf) | Coding a real MM engine from scratch: analytical pair forces & Newton's 3rd law, **Geometry Optimization** (Steepest Descent vs. Conjugate Gradient), cutoffs, neighbor lists, and **Periodic Boundary Conditions (PBC)** | Complete ~30-line Python/NumPy Lennard-Jones + spring minimizer |
| **04** | [04_molecular_dynamics_basics.md](04_molecular_dynamics_basics.md) · [PDF](pdf/04_molecular_dynamics_basics.pdf) | **Making Molecules Move (MD):** why Euler explodes, why **Velocity Verlet** conserves energy, why timesteps are $1\text{ fs}$, temperature & thermostats (NVE vs. NVT), Boltzmann sampling | Complete ~25-line Python Velocity Verlet MD simulator |

### Part II: Minimal Quantum Mechanics & First Look at QM/MM (Classes 05–08)
| # | Marp Deck & Rendered PDF | Core Ideas You Will Master | Hands-On Concept / Mini-Code |
|---|---|---|---|
| **05** | [05_minimal_qm_waves_and_boxes.md](05_minimal_qm_waves_and_boxes.md) · [PDF](pdf/05_minimal_qm_waves_and_boxes.pdf) | Why classical physics breaks at the atomic scale; electrons as **standing waves** (guitar-string analogy); $\lvert\psi(x)\rvert^2$ as probability; $\hat{H}\psi = E\psi$ demystified as an ordinary matrix eigenvalue problem! | 12-line Python `np.linalg.eigh` 1D quantum box solver |
| **06** | [06_orbitals_spin_and_bonds.md](06_orbitals_spin_and_bonds.md) · [PDF](pdf/06_orbitals_spin_and_bonds.pdf) | 3D **$s, p, d$ orbital shapes** (not mini planets!); **Electron Spin & Pauli Exclusion** (2 electrons/orbital $\implies$ Periodic Table); **Bonding vs. Antibonding MOs**; **HOMO, LUMO**, closed-shell vs. open-shell | Building $\text{H}_2$ bonding/antibonding waves visually |
| **07** | [07_many_electrons_and_dft_intuition.md](07_many_electrons_and_dft_intuition.md) · [PDF](pdf/07_many_electrons_and_dft_intuition.pdf) | Why 2+ electrons become hard (mutual repulsion & the $3N_e$ wall); **Self-Consistent Field (SCF)** mean-field loop; **DFT in One Picture** (3D electron cloud $\rho(\mathbf{r})$ + Exchange-Correlation recipe + Gaussian blobs) | Conceptual SCF loop & mapping terms to intuition |
| **08** | [08_qmmm_and_bridge_to_lio.md](08_qmmm_and_bridge_to_lio.md) · [PDF](pdf/08_qmmm_and_bridge_to_lio.pdf) | **First Look at Hybrid QM/MM ("Zoom Lens")** for enzymes in water; walking through real LIO inputs (`00_agua`, `03_fosfatoQMMM`) before diving deeper into QC & QM/MM foundations | Reading a real LIO `.in` + `.xyz` input & output file |

### Part III: Practical Quantum Chemistry Concepts (Classes 09–13)
| # | Marp Deck & Rendered PDF | Core Ideas You Will Master | Hands-On Concept / Mini-Code |
|---|---|---|---|
| **09** | [09_basis_sets_and_building_blocks.md](09_basis_sets_and_building_blocks.md) · [PDF](pdf/09_basis_sets_and_building_blocks.pdf) | **Building Orbitals from LEGO Bricks:** LCAO, Slater vs. Gaussian blobs, decoding `STO-3G`, `6-31G*`, `DZVP`, `def2-TZVP`, polarization (`*`), diffuse (`+`) functions, and **BSSE** ("borrowing your neighbor's LEGOs") | Fitting $e^{-r}$ with 1 vs. 3 Gaussians in Python |
| **10** | [10_scf_dance_and_convergence_intuition.md](10_scf_dance_and_convergence_intuition.md) · [PDF](pdf/10_scf_dance_and_convergence_intuition.pdf) | **The SCF Dance:** chicken-and-egg electron repulsion, initial guesses (Core vs. SAD), **charge sloshing** in small-gap molecules, damping vs. DIIS intuition, level shifting, and reading SCF logs like a pro | 1D fixed-point map: oscillation vs. damped SCF convergence |
| **11** | [11_dft_recipes_ladder_and_dispersion.md](11_dft_recipes_ladder_and_dispersion.md) · [PDF](pdf/11_dft_recipes_ladder_and_dispersion.pdf) | **Choosing a DFT Recipe:** Perdew's **Jacob's Ladder** (LDA → GGA → meta-GGA → Hybrids), **Self-Interaction Error**, why standard DFT misses van der Waals attraction, and **DFT-D3** ("Molecular Velcro") | Repulsive GGA curve vs. GGA + damped $-C_6/R^6$ dimer well |
| **12** | [12_properties_charges_dipoles_and_vibrations.md](12_properties_charges_dipoles_and_vibrations.md) · [PDF](pdf/12_properties_charges_dipoles_and_vibrations.pdf) | **From Electron Clouds to Chemistry:** Partial charges (**Mulliken vs. Löwdin vs. ESP/RESP**), dipole moments & ESP maps, normal-mode **IR vibrations**, Zero-Point Energy, and imaginary frequencies | Water dipole in Debye & O–H vs. O–D isotope frequency shift |
| **13** | [13_chemical_reactions_and_transition_states.md](13_chemical_reactions_and_transition_states.md) · [PDF](pdf/13_chemical_reactions_and_transition_states.pdf) | **Chemical Reactions on the PES:** Saddle points & Transition States ($\text{S}_\text{N}2$), thermodynamics vs. kinetics, the **$1.4\text{ kcal/mol} \to 10\times$ Eyring rule**, relaxed scans, **NEB**, and **IRC** checks | Eyring reaction-rate & half-life calculator at $300\text{ K}$ |

### Part IV: The Basis of QM/MM Methods & Biomolecular Modeling (Classes 14–18)
| # | Marp Deck & Rendered PDF | Core Ideas You Will Master | Hands-On Concept / Mini-Code |
|---|---|---|---|
| **14** | [14_qmmm_energy_and_embedding.md](14_qmmm_energy_and_embedding.md) · [PDF](pdf/14_qmmm_energy_and_embedding.pdf) | **QM/MM Foundations I — Partitioning & Embedding:** Additive vs. Subtractive (**ONIOM**), **Mechanical vs. Electrostatic vs. Polarizable Embedding**, why QM atoms still need Lennard-Jones radii (preventing **electron spill-out**!) | Polarizing a toy QM electron cloud with an MM point charge |
| **15** | [15_qmmm_covalent_boundaries.md](15_qmmm_covalent_boundaries.md) · [PDF](pdf/15_qmmm_covalent_boundaries.pdf) | **QM/MM Foundations II — Cutting Covalent Bonds:** The 4 Golden Rules of where to cut, **Link Atoms (H-caps)** & force projection, **M1 overpolarization** fixes (`Z1/Z2`, Charge Shifting, **RCD**, blurring), **LSCF/GHO** & **Pseudobonds** | Placing a 3D H-link atom & conserving projected QM/MM forces |
| **16** | [16_solvation_and_electrostatic_environments.md](16_solvation_and_electrostatic_environments.md) · [PDF](pdf/16_solvation_and_electrostatic_environments.pdf) | **QM/MM Foundations III — Solvation & Electrostatics:** Why vacuum lies (glycine zwitterion!), **Implicit Continuum (PCM/SMD)** vs. **Explicit Water Boxes**, droplets vs. **PBC**, **Ewald/PME** intuition, and neutralizing ions | Born solvation energy of $\text{Na}^+$ in hexane vs. water |
| **17** | [17_qmmm_md_free_energy_and_sampling.md](17_qmmm_md_free_energy_and_sampling.md) · [PDF](pdf/17_qmmm_md_free_energy_and_sampling.pdf) | **QM/MM Foundations IV — Free Energy & Rare Events:** $\Delta E$ vs. $\Delta G = \Delta H - T\Delta S$, **PMFs**, the QM/MM timescale wall, **Umbrella Sampling + WHAM**, **Steered MD**, **Metadynamics**, and the real AMBER+LIO pipeline | 1D double-well Boltzmann probability vs. harmonic umbrella bias |
| **18** | [18_excited_states_photochemistry_and_qmmm_design.md](18_excited_states_photochemistry_and_qmmm_design.md) · [PDF](pdf/18_excited_states_photochemistry_and_qmmm_design.pdf) | **Excited States & Designing a Trustworthy QM/MM Study:** **Franck–Condon** vertical jumps, **Jablonski diagrams** & **Conical Intersections** (DNA, Rhodopsin), **TD-DFT** & **Solvatochromism** (GFP), QM region convergence checklist & launchpad into `classes/intro/` | Converting excitation energies (eV) into wavelengths (nm) & colors |

---

## Visual Roadmap: From Zero Background to LIO Mastery

```
  [Part I: Classes 01–04]             [Part II: Classes 05–08]
  Molecules → Force Fields →          Waves → Orbitals → DFT Intuition →
  MM Code → Velocity Verlet MD        First Peek at QM/MM & LIO
                │                                    │
                └──────────────────┬─────────────────┘
                                   ▼
  [Part III: Classes 09–13 — Practical Quantum Chemistry]
  Basis Sets → SCF Dance → DFT Ladder & D3 → Properties/IR → Reactions & TS
                                   │
                                   ▼
  [Part IV: Classes 14–18 — The Basis of QM/MM Methods]
  Embedding → Covalent Boundaries → Solvation & PME → Free Energy MD → Photochemistry & Design
                                   │
                                   ▼
  [Advanced Course: classes/intro/ Lectures 01–10]
  (Inside LIO's Engine: Variational DFT, RI-J, Becke Grids, DIIS, Forces, TD-DFT, CDFT & GPU Co-Design)
```

---

## Rendering All 18 PDFs with `make` (Marp CLI)

```bash
cd classes/foundations
make          # build any out-of-date PDFs into pdf/
make rebuild  # regenerate all 18 PDFs in one parallel pass
make check    # verify page counts and zero LaTeX/HTML leaks
```
