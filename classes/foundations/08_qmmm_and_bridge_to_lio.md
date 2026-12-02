---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 08: Hybrid QM/MM & First Look at LIO"
footer: "Foundations of Molecular Modeling | End of Part II — Next: Part III (Classes 09–18)"
style: |
  section {
    font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif;
    font-size: 22px;
    line-height: 1.38;
    color: #2E2D29;
    background-color: #FFFFFF;
    padding: 44px 54px 50px 54px;
  }
  section.lead {
    background: linear-gradient(135deg, #005A64 0%, #00353B 100%);
    color: #FFFFFF;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  section.lead h1 { color: #FFFFFF; font-size: 2.05em; border: none; margin-bottom: 0.25em; }
  section.lead h2 { color: #D8F0F2; font-size: 1.1em; font-weight: 400; border: none; margin-top: 0; }
  section.lead p  { color: #C4E3E6; font-size: 0.9em; }
  section.part {
    background: #F4F9F9;
    border-left: 16px solid #005A64;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  section.part h1 { color: #005A64; font-size: 1.9em; border: none; margin-bottom: 0.2em; }
  section.part h2 { color: #2E2D29; font-size: 1.15em; font-weight: 500; border: none; margin-top: 0; }
  section.part p  { color: #5B6B6D; font-size: 0.92em; }
  h1, h2 { color: #005A64; font-weight: 700; }
  h2 { border-bottom: 2px solid #D5E6E8; padding-bottom: 6px; margin-top: 0; margin-bottom: 14px; font-size: 1.28em; }
  h3 { color: #005A64; font-size: 1.0em; margin: 8px 0 5px 0; }
  blockquote {
    border-left: 5px solid #005A64;
    background: #F4F9F9;
    padding: 10px 16px;
    margin: 12px 0;
    border-radius: 0 6px 6px 0;
    color: #2E2D29;
    font-size: 0.94em;
  }
  .gold {
    border-left: 5px solid #B8860B;
    background: #FDF9EE;
    padding: 10px 16px;
    margin: 12px 0;
    border-radius: 0 6px 6px 0;
    font-size: 0.94em;
  }
  .warn {
    border-left: 5px solid #8C1515;
    background: #FDF4F4;
    padding: 10px 16px;
    margin: 12px 0;
    border-radius: 0 6px 6px 0;
    font-size: 0.94em;
  }
  code { background: #EEF5F6; color: #005A64; padding: 1px 5px; border-radius: 4px; font-size: 0.86em; }
  pre code { display: block; padding: 10px 14px; font-size: 0.77em; line-height: 1.32; color: #2E2D29; background: #F4F9F9; border-radius: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.81em; margin: 8px 0; }
  th { background: #005A64; color: #FFFFFF; padding: 6px 9px; text-align: left; }
  td { padding: 5px 9px; border-bottom: 1px solid #D5E6E8; }
  tr:nth-child(even) td { background: #F4F9F9; }
  .columns { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; align-items: start; }
  header, footer { color: #6E7E80; font-size: 13px; }
---

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

# Class 08
## Putting It All Together: A First Look at Hybrid QM/MM & LIO

**Foundations of Molecular Modeling** · End of Part II (Gateway to Parts III–IV)

*From Enzymes in Water to Real LIO Input Files (`00_agua`, `03_fosfatoQMMM`) — Before Going Deeper!*

---

## Today's Finale: Connecting Both Worlds

Across Classes 01–07, you built **two complete mental toolkits**:

- **Classes 01–04 (Classical MM & MD):** Fast balls-and-springs, Lennard-Jones walls, Coulomb charges, and Velocity Verlet motion.
- **Classes 05–07 (Minimal QM & DFT):** Standing waves, orbitals, spin, the SCF loop, and the 3D electron cloud $\rho(\mathbf{r})$.

Today we snap those two halves together:

1. **Hybrid QM/MM:** Why enzymes need *both* worlds at the same time.
2. **Meet LIO:** What LIO is and the 4-step lifecycle of any simulation.
3. **Real LIO Files:** Line-by-line tour of `00_agua` and `03_fosfatoQMMM`.
4. **Your Bridge Map:** How every class here unlocks `classes/intro/` (Lectures 01–10)!

---

<!-- _class: part -->

# Part 1
## The Biomolecular Dilemma & Hybrid QM/MM

*How do you simulate a chemical reaction inside a 50,000-atom enzyme?*

---

## The Biomolecular Dilemma (50,000 Atoms!)

Suppose you want to watch an enzyme split an ATP phosphate bond inside a box of liquid water (**~50,000 atoms total**):

<div class="columns">
<div>

### All-MM (Classes 02–04)
- Runs **blazingly fast** — nanoseconds per day!
- Models protein folding and water swirling effortlessly.
- **Fatal Wall:** Harmonic springs **cannot break or form chemical bonds!**

</div>
<div>

### All-QM / DFT (Class 07)
- Breaks bonds, shifts charges, and captures quantum reactions accurately!
- **Fatal Wall:** Cost scales roughly as $O(N^3)$ — 50,000 atoms would take **centuries!**

</div>
</div>

<div class="warn">

**The Dilemma:** You need quantum accuracy at the reactive bond, *and* classical speed for the 49,970 surrounding protein and water atoms!

</div>

---

## The Solution: Hybrid QM/MM (2013 Nobel Prize!)

Martin Karplus, Michael Levitt, and Arieh Warshel solved this with a brilliant multiscale idea — **"The Computational Zoom Lens"**:

- Draw a small spotlight around the **~30–100 reactive atoms** (the **QM region**):
  - Solved with **DFT** by **LIO**! Bonds break, electrons rearrange, charges flow.
- Keep the remaining **49,970 protein & water atoms** in the **MM region**:
  - Solved as classical **balls-and-springs** by **AMBER** or **GROMACS**!

> **Core insight:** Chemistry happens locally in the active site, while the huge protein + water environment shapes the pocket and steers it electrically!

---

## Inside a Hybrid QM/MM Simulation

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="14" y="10" width="792" height="230" rx="12" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="34" y="34" font-size="14" font-weight="700" fill="#005A64">MM Environment (49,970 Protein + Water Atoms — AMBER / GROMACS)</text>
  <circle cx="88" cy="82" r="9" fill="#7FAFB5"/>
  <circle cx="72" cy="96" r="5" fill="#B8D4D8"/>
  <circle cx="104" cy="96" r="5" fill="#B8D4D8"/>
  <text x="88" y="66" font-size="11" fill="#5B6B6D" text-anchor="middle">q = -0.83</text>
  <circle cx="135" cy="175" r="9" fill="#7FAFB5"/>
  <circle cx="121" cy="190" r="5" fill="#B8D4D8"/>
  <circle cx="151" cy="186" r="5" fill="#B8D4D8"/>
  <circle cx="708" cy="84" r="9" fill="#7FAFB5"/>
  <circle cx="694" cy="98" r="5" fill="#B8D4D8"/>
  <circle cx="724" cy="98" r="5" fill="#B8D4D8"/>
  <text x="708" y="68" font-size="11" fill="#5B6B6D" text-anchor="middle">q = +0.42</text>
  <circle cx="695" cy="178" r="9" fill="#7FAFB5"/>
  <circle cx="680" cy="191" r="5" fill="#B8D4D8"/>
  <circle cx="711" cy="191" r="5" fill="#B8D4D8"/>
  <polyline points="175,92 215,112 248,96" fill="none" stroke="#5B6B6D" stroke-width="3"/>
  <circle cx="175" cy="92" r="7" fill="#5B6B6D"/>
  <circle cx="215" cy="112" r="7" fill="#5B6B6D"/>
  <polyline points="575,152 612,135 648,155" fill="none" stroke="#5B6B6D" stroke-width="3"/>
  <circle cx="612" cy="135" r="7" fill="#5B6B6D"/>
  <circle cx="648" cy="155" r="7" fill="#5B6B6D"/>
  <ellipse cx="410" cy="128" rx="166" ry="86" fill="#FDF9EE" stroke="#B8860B" stroke-width="3" stroke-dasharray="8,5"/>
  <ellipse cx="410" cy="128" rx="112" ry="52" fill="#005A64" opacity="0.16"/>
  <text x="410" y="66" font-size="13.5" font-weight="700" fill="#B8860B" text-anchor="middle">QM Active Site (~30–100 Atoms — LIO DFT)</text>
  <line x1="340" y1="128" x2="405" y2="128" stroke="#005A64" stroke-width="4"/>
  <line x1="405" y1="128" x2="475" y2="128" stroke="#8C1515" stroke-width="3" stroke-dasharray="5,4"/>
  <circle cx="340" cy="128" r="12" fill="#005A64"/>
  <circle cx="405" cy="128" r="14" fill="#B8860B"/>
  <circle cx="475" cy="128" r="12" fill="#8C1515"/>
  <text x="340" y="132" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">O</text>
  <text x="405" y="132" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">P</text>
  <text x="475" y="132" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">O</text>
  <text x="442" y="156" font-size="11.5" font-weight="700" fill="#8C1515" text-anchor="middle">bond breaking!</text>
  <text x="410" y="196" font-size="12" font-weight="600" fill="#005A64" text-anchor="middle">Polarized 3D electron cloud ρ(r)</text>
  <line x1="120" y1="90" x2="236" y2="112" stroke="#8C1515" stroke-width="1.8" stroke-dasharray="4,3"/>
  <line x1="676" y1="92" x2="582" y2="112" stroke="#8C1515" stroke-width="1.8" stroke-dasharray="4,3"/>
  <text x="160" y="140" font-size="11" font-weight="700" fill="#8C1515" text-anchor="middle">MM electric field</text>
  <text x="662" y="140" font-size="11" font-weight="700" fill="#8C1515" text-anchor="middle">exact 3rd-law push</text>
</svg>

---

## How QM and MM Talk to Each Other (3 Simple Rules)

The QM active site does **not** float in an empty vacuum! It talks to the MM surroundings through **3 simple physical rules**:

- **Rule 1 — Electrostatic Embedding (MM $\to$ QM):**
  Every MM partial charge $q_j$ pulls or pushes the QM electron cloud, bending and **polarizing** $\rho(\mathbf{r})$!

$$V_{\text{QM/MM}}(\mathbf{r}) = -\sum_{j \in \text{MM}} \frac{q_j}{\lvert\mathbf{r} - \mathbf{R}_j\rvert}$$

- **Rule 2 — Exact Newton's 3rd Law Push-Back (QM $\to$ MM):**
  The QM nuclei *and* the polarized electron cloud push back on every single MM water & protein atom with equal and opposite electrostatic forces!

---

## Rule 3 & The Link Atom Trick

- **Rule 3 — Classical Lennard-Jones Steric Bumpers:**
  MM point charges have no electron cloud of their own, so classical **Lennard-Jones walls** (Class 02!) keep MM atoms from crashing right into QM nuclei.

- **What if the QM/MM boundary cuts across a covalent protein bond?**
  Slicing a $\text{C}_{\text{QM}}\text{—}\text{C}_{\text{MM}}$ bond leaves a broken dangling orbital on the QM side!
  - **The Fix (Link Atom):** Cap that severed QM bond with a tiny **Hydrogen link atom** ($\text{H}_{\text{link}}$) sitting along the bond line!

<svg viewBox="0 0 820 140" style="width:100%; max-height:145px; display:block; margin:6px auto;">
  <rect x="14" y="10" width="370" height="120" rx="8" fill="#FDF4F4" stroke="#8C1515" stroke-width="1.6"/>
  <text x="199" y="34" font-size="13.5" font-weight="700" fill="#8C1515" text-anchor="middle">1. Boundary Cuts a Protein Bond</text>
  <line x1="125" y1="80" x2="275" y2="80" stroke="#2E2D29" stroke-width="4"/>
  <line x1="200" y1="46" x2="200" y2="116" stroke="#B8860B" stroke-width="2.5" stroke-dasharray="6,4"/>
  <circle cx="125" cy="80" r="16" fill="#005A64"/>
  <text x="125" y="85" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">C_QM</text>
  <circle cx="275" cy="80" r="16" fill="#5B6B6D"/>
  <text x="275" y="85" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">C_MM</text>
  <text x="200" y="124" font-size="11" font-weight="700" fill="#8C1515" text-anchor="middle">dangling radical if uncapped!</text>
  <text x="410" y="78" font-size="26" font-weight="700" fill="#005A64" text-anchor="middle">→</text>
  <rect x="436" y="10" width="370" height="120" rx="8" fill="#F4F9F9" stroke="#005A64" stroke-width="1.8"/>
  <text x="621" y="34" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">2. Cap QM Side with H_link</text>
  <line x1="535" y1="80" x2="605" y2="80" stroke="#005A64" stroke-width="4"/>
  <line x1="636" y1="46" x2="636" y2="116" stroke="#B8860B" stroke-width="2.5" stroke-dasharray="6,4"/>
  <circle cx="535" cy="80" r="16" fill="#005A64"/>
  <text x="535" y="85" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">C_QM</text>
  <circle cx="605" cy="80" r="12" fill="#B8860B"/>
  <text x="605" y="84" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">H</text>
  <circle cx="708" cy="80" r="16" fill="#5B6B6D"/>
  <text x="708" y="85" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">C_MM</text>
  <text x="621" y="122" font-size="11" font-weight="600" fill="#005A64" text-anchor="middle">Happy closed-shell QM region! (Seen in 03_fosfatoQMMM!)</text>
</svg>

---

## Quick Check #1 (Pause & Think)

<div class="gold">

**Question:** Suppose you set up a QM/MM simulation of a reaction inside an enzyme surrounded by 3,000 water molecules, and by mistake you set every MM water partial charge to `q = 0`. What important physics disappears?

</div>

**Think for 10 seconds!**

- The Lennard-Jones bumpers still keep water from crashing into the active site, **but Electrostatic Embedding vanishes!**
- Without MM charges, the QM electron cloud behaves almost as if it were floating in empty gas — missing the strong polar electric field of water and charged amino acids that often lowers enzyme barriers by **10–20 kcal/mol**!

---

<!-- _class: part -->

# Part 2
## Meet LIO: Architecture & 4-Step Lifecycle

*What lives inside this repository — and what happens every time you hit Run?*

---

## What Is LIO?

**LIO** (*Lio Is Orbital-based* / DFT-GPU engine developed at UBA & CONICET, Argentina) is a high-speed **GPU-accelerated DFT, RT-TDDFT, and QM/MM engine** designed to plug straight into **AMBER** or **GROMACS** — or run standalone (`liosolo`).

Inside the LIO repository, you'll see **three clean layers**:

| Folder | Language | Role in LIO |
|---|---|---|
| **`lioamber/`** | Fortran 90 | Main SCF loop, nuclear & Coulomb integrals, forces, TD-DFT, AMBER/GROMACS hook |
| **`g2g/`** | C++ & CUDA | GPU-accelerated 3D dot-grid Exchange–Correlation (`E_xc`) & Coulomb kernels |
| **`py/lio_jax/`** | Python & JAX | Readable, differentiable Python/JAX mirror — awesome for learning & prototyping! |

---

## The 4-Step Lifecycle of Any LIO Job

Every time LIO runs — standalone or inside an AMBER QM/MM MD trajectory — it executes the same clean 4-step pipeline:

<svg viewBox="0 0 820 245" style="width:100%; max-height:250px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrT" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#005A64"/>
    </marker>
    <marker id="arrG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#B8860B"/>
    </marker>
  </defs>
  <rect x="16" y="34" width="174" height="106" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="103" y="60" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">1. Read Inputs</text>
  <text x="103" y="84" font-size="11.5" fill="#2E2D29" text-anchor="middle">.in keywords</text>
  <text x="103" y="102" font-size="11.5" fill="#2E2D29" text-anchor="middle">.xyz QM + MM coords</text>
  <text x="103" y="120" font-size="11.5" fill="#5B6B6D" text-anchor="middle">DZVP Gaussian blobs</text>
  <line x1="190" y1="87" x2="218" y2="87" stroke="#005A64" stroke-width="2.4" marker-end="url(#arrT)"/>
  <rect x="222" y="34" width="178" height="106" rx="10" fill="#FDF9EE" stroke="#B8860B" stroke-width="2.2"/>
  <text x="311" y="60" font-size="13.5" font-weight="700" fill="#B8860B" text-anchor="middle">2. Converge SCF</text>
  <text x="311" y="84" font-size="11.5" fill="#2E2D29" text-anchor="middle">Iterate ρ(r) + DIIS</text>
  <text x="311" y="102" font-size="11.5" fill="#2E2D29" text-anchor="middle">GPU dot-grid E_xc</text>
  <text x="311" y="120" font-size="11.5" fill="#5B6B6D" text-anchor="middle">+ MM electric field</text>
  <line x1="400" y1="87" x2="428" y2="87" stroke="#005A64" stroke-width="2.4" marker-end="url(#arrT)"/>
  <rect x="432" y="34" width="174" height="106" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="519" y="60" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">3. Forces &amp; Props</text>
  <text x="519" y="84" font-size="11.5" fill="#2E2D29" text-anchor="middle">Total energy E</text>
  <text x="519" y="102" font-size="11.5" fill="#2E2D29" text-anchor="middle">QM &amp; MM forces F_i</text>
  <text x="519" y="120" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Mulliken, dipole</text>
  <line x1="606" y1="87" x2="634" y2="87" stroke="#005A64" stroke-width="2.4" marker-end="url(#arrT)"/>
  <rect x="638" y="34" width="166" height="106" rx="10" fill="#E6F2F3" stroke="#005A64" stroke-width="2"/>
  <text x="721" y="60" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">4. Move Forward</text>
  <text x="721" y="84" font-size="11.5" fill="#2E2D29" text-anchor="middle">Verlet MD step</text>
  <text x="721" y="102" font-size="11.5" fill="#2E2D29" text-anchor="middle">(AMBER/GROMACS)</text>
  <text x="721" y="120" font-size="11.5" fill="#8C1515" text-anchor="middle">or RT-TDDFT laser!</text>
  <polyline points="721,140 721,206 311,206 311,146" fill="none" stroke="#B8860B" stroke-width="2.4" stroke-dasharray="6,4" marker-end="url(#arrG)"/>
  <text x="516" y="196" font-size="12.5" font-weight="700" fill="#B8860B" text-anchor="middle">QM/MM MD Loop: nuclei move 1 fs → repeat SCF for new geometry!</text>
</svg>

---

<!-- _class: part -->

# Part 3
## Hands-On Guided Tour of Real LIO Files

*Reading authentic `00_agua` and `03_fosfatoQMMM` inputs & outputs line by line!*

---

## Real Example 1: Single Water (`test/LIO_test/00_agua/`)

Here are the **exact, unmodified input files** sitting in `test/LIO_test/00_agua/`:

<div class="columns">
<div>

### `agua.in` (Settings)
```fortran
&lio
natom       = 3      ! 3 QM atoms (O, H, H)
charge      = 0      ! neutral molecule
writeforces = t      ! save forces on atoms
mulliken    = t      ! atomic partial charges
dipole      = t      ! electric dipole moment
fukui       = t      ! reactivity indices

little_cube_size = 15.5  ! GPU grid box size
sphere_radius    = 0.5   ! inner grid sphere
timers = 2
&end
```

</div>
<div>

### `agua.xyz` (Coordinates in $\text{Å}$)
```text
8   71.762448    35.512769     96.172805
1   70.885172    36.746272     95.119946
1   73.544272    35.969662     96.043066
```

- Column 1 is the **atomic number**: `8` = Oxygen, `1` = Hydrogen.
- Columns 2–4 are $(x, y, z)$ in **Angstroms** (LIO auto-converts to Bohr!).
- Run command (`run.sh`):
  `liosolo -i agua.in -b basis -c agua.xyz -v > output`

</div>
</div>

---

## Demystifying Key LIO Keywords (Your Cheat Sheet)

Even if you omit a keyword in `.in`, LIO fills in sensible defaults and prints them in `output`:

| Keyword | Default | Plain-English Meaning (Connected to Classes 05–08!) |
|---|---|---|
| `natom` | `0` | Number of **QM atoms** solved with DFT (`3` in `00_agua`, `34` in `03_fosfatoQMMM`) |
| `nsol` | `0` | Number of classical **MM point charges** (`0` in `00_agua`, `2954` in `03_fosfatoQMMM`) |
| `charge` | `0` | Total net electric charge of the QM region (`0` neutral, `-1` one extra electron) |
| `basis` (`-b`) | `DZVP` | File listing the **Gaussian bell-curve blobs** for each element (Class 07) |
| `iexch` | `9` | Which **XC recipe** to use — `9` is **PBE (GGA)**, LIO's trusty workhorse! |
| `ndiis` | `15` | How many past electron clouds the **DIIS smart mixer** remembers during SCF |
| `timedep` | `0` | `0` = Static Ground-State DFT · `1` = **Real-Time TD-DFT** (electron sloshing!) |

---

## Reading Real LIO Output (`00_agua/output.ok`)

Look how clearly every Class 07 concept shows up verbatim in LIO's real output:

```text
  QM atoms: 3 - MM atoms: 0
  Total number of basis: 19 (s: 7 p: 2 d: 1)    <-- 19 Gaussian blobs!
  Closed shell calculation - Occupied MO: 5     <-- 10 electrons = 5 pairs!
  ...
  Step =  1 | Energy = -57.997222 Eh | ΔRho = 1.35E+00
  Step = 14 | Energy = -67.236589 Eh | ΔRho = 6.71E-07  <-- Converged!

Final Energy Contributions in A.U. (Hartrees):
  Total energy =   -76.066854
  One electron =  -114.406140   <-- Orbital Kinetic (T_s) + Nuclear Pull (E_ne)
  Coulomb      =    42.396584   <-- Classical Cloud-Cloud Repulsion (E_J)
  Nuclear      =     4.772967   <-- Nucleus-Nucleus Repulsion (E_nn)
  Exch. Corr.  =    -8.830265   <-- Secret Quantum Sauce (E_xc, PBE!)
```

- Plus physical outputs in `mulliken.ok` (`O = -0.40`, `H = +0.20`) and `dipole_moment.ok` (**`1.99 Debye`**)!

---

## Real Example 2: Phosphate QM/MM (`test/LIO_test/03_fosfatoQMMM/`)

Now scale up to a **real biomolecular QM/MM active site**: triphosphate + $\text{Mg}^{2+}$ + enzyme side chains + **2,954 MM protein/water charges**!

<div class="columns">
<div>

### `fos.in` (Real QM/MM Input)
```fortran
&lio
 nsol        = 2954   ! 2,954 MM charges!
 natom       = 34     ! 34 QM atoms
 charge      = -1     ! anionic active site
 writeforces = t
 mulliken    = t
 dipole      = t
 nmax        = 100
 little_cube_size = 8  ! GPU grid cubes
 sphere_radius    = 0.6
 ! (+ GPU memory & timer flags)
&end
```

</div>
<div>

### `fos.xyz` (2,988 Lines = 34 QM + 2,954 MM!)
```text
# Lines 1–34: QM atoms (Z, x, y, z)
15   -0.844658    0.613974   -0.867373  # P atom
12   -2.198009   -1.611688    1.418302  # Mg2+ ion
 1    3.343988   -2.531839   -4.375463  # H_link (#34)
# Lines 35–2988: MM point charges (q_j, x, y, z)
 0.339999   -4.795873    1.218377   17.748434
-0.319201   -4.013316   17.124092   10.492049
```

- Notice lines 32–34 are **3 capping H link atoms** (`Z = 1`) sealing cut protein bonds!

</div>
</div>

---

## Reading Real QM/MM Output (`03_fosfatoQMMM/output.ok`)

With 34 QM atoms (198 electrons, 99 occupied MOs, 364 Gaussian blobs) feeling 2,954 MM charges, LIO converges in **27 SCF iterations**:

```text
Final Energy Contributions in A.U. (Hartrees):
  Total energy = -2341.457156
  One electron = -8417.914644
  Coulomb      =  3711.393677
  Nuclear      =  2587.358700
  Exch. Corr.  =  -221.250564
  QM-MM nuc.   =    28.444289   <-- MM charges pushing/pulling QM nuclei!
  QM-MM elec.  =   -29.488614   <-- MM charges stabilizing the QM electron cloud!
```

> **Verify it yourself!** Add those 6 numbers together:
> `-8417.914644 + 3711.393677 + 2587.358700 - 221.250564 + 28.444289 - 29.488614 = -2341.457156` — exact to all 6 digits!

---

## Quick Check #2 (Pause & Think)

<div class="gold">

**Question:** Look back at `03_fosfatoQMMM`:
<ol>
  <li>Why does `fos.xyz` contain exactly **2,988 lines** when `natom = 34` and `nsol = 2954`?</li>
  <li>If someone hands you a random LIO `.xyz` file without its `.in` file, how can you spot the exact line where QM ends and MM begins?</li>
</ol>

</div>

**Think for 10 seconds!**

- **1.** $34\text{ QM atoms} + 2,954\text{ MM point charges} = 2,988\text{ lines}$!
- **2.** Column 1 switches from **integer atomic numbers** (`6, 7, 8, 12, 15, 1`) to **decimal partial charges** (`0.339999, -0.319201, ...`)!

---

<!-- _class: part -->

# Part 4
## Your Bridge Map into `classes/intro/`

*How everything you learned in Foundations 01–08 directly unlocks the advanced course!*

---

## Visual Bridge: Foundations 01–08 $\longrightarrow$ `classes/intro/`

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrBridge" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#005A64"/>
    </marker>
  </defs>
  <text x="155" y="24" font-size="14" font-weight="700" fill="#005A64" text-anchor="middle">Foundations (Classes 01–08)</text>
  <text x="615" y="24" font-size="14" font-weight="700" fill="#8C1515" text-anchor="middle">Advanced Course (classes/intro/ L01–L10)</text>
  <rect x="20" y="38" width="270" height="58" rx="8" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="155" y="62" font-size="13" font-weight="700" fill="#005A64" text-anchor="middle">Classes 01–04: Classical MM &amp; MD</text>
  <text x="155" y="82" font-size="11.5" fill="#5B6B6D" text-anchor="middle">PES, Forces, Minimizers, Verlet MD</text>
  <rect x="20" y="108" width="270" height="58" rx="8" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="155" y="132" font-size="13" font-weight="700" fill="#005A64" text-anchor="middle">Classes 05–06: Minimal QM</text>
  <text x="155" y="152" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Waves, eigh, s/p/d Orbitals, Spin, Bonds</text>
  <rect x="20" y="178" width="270" height="58" rx="8" fill="#FDF9EE" stroke="#B8860B" stroke-width="2.2"/>
  <text x="155" y="202" font-size="13" font-weight="700" fill="#B8860B" text-anchor="middle">Classes 07–08: DFT &amp; QM/MM</text>
  <text x="155" y="222" font-size="11.5" fill="#5B6B6D" text-anchor="middle">SCF, E_xc, Blobs/Grids, LIO Tour</text>
  <rect x="430" y="36" width="370" height="44" rx="7" fill="#FAF7F5" stroke="#8C1515" stroke-width="1.6"/>
  <text x="615" y="55" font-size="12.5" font-weight="700" fill="#8C1515" text-anchor="middle">L01–L04: Kohn–Sham Math, GTOs &amp; RI-J</text>
  <text x="615" y="72" font-size="11" fill="#5B6B6D" text-anchor="middle">Variational DFT, basis matrices, analytic integrals</text>
  <rect x="430" y="88" width="370" height="44" rx="7" fill="#FAF7F5" stroke="#8C1515" stroke-width="1.6"/>
  <text x="615" y="107" font-size="12.5" font-weight="700" fill="#8C1515" text-anchor="middle">L05–L07: Grids, PBE XC &amp; DIIS SCF</text>
  <text x="615" y="124" font-size="11" fill="#5B6B6D" text-anchor="middle">Becke-Lebedev quadrature, PBE, Pulay DIIS</text>
  <rect x="430" y="140" width="370" height="44" rx="7" fill="#FAF7F5" stroke="#8C1515" stroke-width="1.6"/>
  <text x="615" y="159" font-size="12.5" font-weight="700" fill="#8C1515" text-anchor="middle">L08: Analytical Forces, QM/MM, ECP &amp; D3</text>
  <text x="615" y="176" font-size="11" fill="#5B6B6D" text-anchor="middle">Pulay gradients, AMBER coupling, dispersion</text>
  <rect x="430" y="192" width="370" height="44" rx="7" fill="#FAF7F5" stroke="#8C1515" stroke-width="1.6"/>
  <text x="615" y="211" font-size="12.5" font-weight="700" fill="#8C1515" text-anchor="middle">L09–L10: RT-TDDFT, Ehrenfest, CDFT &amp; GPU</text>
  <text x="615" y="228" font-size="11" fill="#5B6B6D" text-anchor="middle">Laser dynamics, electron transport, JAX co-design</text>
  <line x1="290" y1="67" x2="424" y2="160" stroke="#005A64" stroke-width="1.8" marker-end="url(#arrBridge)"/>
  <line x1="290" y1="137" x2="424" y2="58" stroke="#005A64" stroke-width="1.8" marker-end="url(#arrBridge)"/>
  <line x1="290" y1="207" x2="424" y2="110" stroke="#005A64" stroke-width="1.8" marker-end="url(#arrBridge)"/>
  <line x1="290" y1="207" x2="424" y2="164" stroke="#005A64" stroke-width="1.8" marker-end="url(#arrBridge)"/>
  <line x1="290" y1="207" x2="424" y2="214" stroke="#005A64" stroke-width="1.8" marker-end="url(#arrBridge)"/>
</svg>

---

## Exact Bridge Table — Part A (`classes/intro/` Lectures 01–05)

Every advanced lecture in `classes/intro/` now maps straight back to an idea you already own:

| Advanced Lecture (`classes/intro/`) | Unlocked By Foundations | What New Math You'll Learn There |
|---|---|---|
| **L01: Many-Body to Kohn–Sham** | Classes 05, 06, 07 | Rigorous HK proof, Levy–Lieb, Slater determinants, KS PDEs |
| **L02: Gaussian Basis & LinAlg** | Classes 05, 06, 07 | Cartesian $(s,p,6d)$ blobs, overlap $\mathbf{S}$, Cholesky/Löwdin orthogonalization |
| **L03: Analytic Integrals** | Class 07 (Gaussian blobs) | Gaussian Product Theorem, Boys function, Obara–Saika recurrences |
| **L04: Density Fitting (RI-J)** | Class 07 (Cloud repulsion) | Breaking $O(M^4)$ scaling using an auxiliary fitting basis (`DZVP Coulomb Fitting`) |
| **L05: Molecular Quadrature** | Class 07 (3D dot-grid) | Becke fuzzy Voronoi cells, Lebedev spheres, GPU `little_cube_size` pruning |

---

## Exact Bridge Table — Part B (`classes/intro/` Lectures 06–10)

| Advanced Lecture (`classes/intro/`) | Unlocked By Foundations | What New Math You'll Learn There |
|---|---|---|
| **L06: Exchange–Correlation** | Class 07 ($E_{\text{xc}}$ menu) | Exact PBE derivation, spin scaling, GPU FP32 XC kernels (`g2g/`) |
| **L07: SCF & DIIS Optimization** | Classes 03, 07 (SCF + opt) | Charge sloshing, Pulay DIIS KKT system (`ndiis = 15`), EDIIS/ADIIS |
| **L08: Forces, QM/MM, ECP & D3** | Classes 01–04, 08 (QM/MM) | Hellmann–Feynman & Pulay forces, AMBER embedding, dispersion D3 |
| **L09: TD-DFT & Ehrenfest** | Classes 04, 07 (MD + TD) | Magnus–BCH electron propagation (`timedep = 1`), absorption spectra |
| **L10: CDFT, TB-DFT & Co-Design** | Classes 07, 08 (LIO stack) | Constrained DFT, charge transport, Mulliken/Fukui, `lio_jax` GPU design |

---

## Full Course Recap: What You Mastered in 8 Classes

<div class="columns">
<div>

### Part I: Classical World (01–04)
- Molecules live on a **Potential Energy Surface (PES)** where force = downhill slope.
- **Force fields (AMBER)** model bonds as springs, steric clashes with LJ, and polarity with partial charges.
- **Minimizers** find valleys; **Velocity Verlet MD** moves atoms cleanly in $1\text{ fs}$ steps.

</div>
<div>

### Part II: Quantum World & LIO (05–08)
- Electrons are **3D standing waves** ($s, p, d$ orbitals) filling 2 per level (**Pauli spin**).
- **Kohn–Sham DFT** sidesteps the $10^{3N_e}$ wall via the 3D cloud $\rho(\mathbf{r})$, the **SCF loop**, and $E_{\text{xc}}$.
- **Hybrid QM/MM** zooms DFT into an enzyme active site while MM handles the surroundings — just like LIO!

</div>
</div>

---

## Self-Assessment: "Am I Ready for `classes/intro/`?"

Check how many of these you can now explain to a friend in 2 plain-English sentences:

- [ ] **PES & Forces:** What a Potential Energy Surface is and why force points downhill.
- [ ] **Classical Limits:** Why AMBER balls-and-springs cannot simulate a bond breaking.
- [ ] **Quantum Waves:** Why an orbital is a 3D probability cloud (not a planetary orbit) and what HOMO/LUMO mean.
- [ ] **DFT & SCF:** Why DFT works with $\rho(\mathbf{r})$ instead of $\Psi$, how the SCF loop converges, and what $E_{\text{xc}}$ does.
- [ ] **Hybrid QM/MM:** How Electrostatic Embedding and Link Atoms couple QM and MM.
- [ ] **Real LIO Files:** What `natom`, `nsol`, `charge`, `iexch`, and `QM-MM elec.` mean in `00_agua` and `03_fosfatoQMMM`.

> **Scored 5 or 6 out of 6?** You are **100% ready** for **Part III (Classes 09–13: Practical QC)** and **Part IV (Classes 14–18: Deep Foundations of QM/MM)** — before diving under the hood in `classes/intro/`!

---

## Hands-On Capstone Lab: Explore Real LIO Files!

Try these 3 quick, zero-setup explorations right inside the LIO repository:

1. **Inspect & Verify `00_agua` in Python:**
   Read `test/LIO_test/00_agua/agua.xyz` and compute the two O–H distances and H–O–H angle (using your Class 01 script!). Then open `output.ok` and verify that the 4 energy terms add up to `-76.066854` Eh.
2. **Audit the QM/MM Split in `03_fosfatoQMMM`:**
   Write a 10-line Python script to read `test/LIO_test/03_fosfatoQMMM/fos.xyz`, count lines 1–34 (QM atoms) vs. lines 35–2988 (MM point charges), and sum all 2,954 MM partial charges (`np.sum(q_mm)`). What is the net charge of the MM environment?
3. **Run Your First Real LIO Job (Optional!):**
   If `liosolo` or `py/lio_jax` is built on your machine, run `00_agua/run.sh` (or `python -m py.lio_jax.cli ...`) and watch the 14 SCF steps converge live!

> **Great work completing Parts I & II!** Continue straight into **Class 09 (`09_basis_sets_and_building_blocks.md`)** to build your complete practical QC & QM/MM toolkit!
