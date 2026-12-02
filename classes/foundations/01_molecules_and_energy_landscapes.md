---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 01: Molecules & Energy Landscapes"
footer: "Foundations of Molecular Modeling | Bridge Course to LIO"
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
    background: linear-gradient(135deg, #005A64 0%, #003840 100%);
    color: #FFFFFF;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  section.lead h1 { color: #FFFFFF; font-size: 2.05em; border: none; margin-bottom: 0.25em; }
  section.lead h2 { color: #F5DFAA; font-size: 1.08em; font-weight: 400; border: none; margin-top: 0; }
  section.lead p  { color: #DCEEEF; font-size: 0.90em; }
  section.part {
    background: #F4F9F9;
    border-left: 16px solid #005A64;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  section.part h1 { color: #005A64; font-size: 1.85em; border: none; margin-bottom: 0.2em; }
  section.part h2 { color: #2E2D29; font-size: 1.15em; font-weight: 500; border: none; margin-top: 0; }
  section.part p  { color: #5C6F72; font-size: 0.92em; }
  h1, h2 { color: #005A64; font-weight: 700; }
  h2 { border-bottom: 2px solid #D9E8EA; padding-bottom: 6px; margin-top: 0; margin-bottom: 14px; font-size: 1.28em; }
  h3 { color: #B8860B; font-size: 1.0em; margin: 8px 0 5px 0; }
  blockquote {
    border-left: 5px solid #005A64;
    background: #F4F9F9;
    padding: 10px 16px;
    margin: 12px 0;
    border-radius: 0 6px 6px 0;
    color: #2E2D29;
    font-size: 0.92em;
  }
  .check {
    border-left: 5px solid #B8860B;
    background: #FDF9EE;
    padding: 10px 16px;
    margin: 12px 0;
    border-radius: 0 6px 6px 0;
    font-size: 0.92em;
  }
  .warn {
    border-left: 5px solid #8C1515;
    background: #FDF4F4;
    padding: 10px 16px;
    margin: 12px 0;
    border-radius: 0 6px 6px 0;
    font-size: 0.92em;
  }
  code { background: #EEF5F6; color: #005A64; padding: 1px 6px; border-radius: 3px; font-size: 0.86em; }
  pre code { display: block; padding: 12px 16px; font-size: 0.80em; line-height: 1.36; color: #2E2D29; background: #F4F9F9; border: 1px solid #D9E8EA; border-radius: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.84em; margin: 10px 0; }
  th { background: #005A64; color: #FFFFFF; padding: 7px 10px; text-align: left; }
  td { padding: 6px 10px; border-bottom: 1px solid #D9E8EA; }
  tr:nth-child(even) td { background: #F4F9F9; }
  .columns { display: grid; grid-template-columns: 1fr 1fr; gap: 26px; align-items: start; }
  .small { font-size: 0.84em; }
  header, footer { color: #6E7E80; font-size: 13px; }
---

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

# Class 01
## Molecules, Coordinates & Energy Landscapes

**Foundations of Molecular Modeling**

*Zero prior chemistry or quantum mechanics assumed · Pictures first, light math second, tiny Python third*

---

## Welcome! How This Course Works

If you know basic vectors, slopes, and a little Python — you have **everything you need**.

- **Part I (Classes 01–04):** The Classical World
  Molecules in 3D, balls-and-springs force fields, coding an engine, making atoms move.
- **Part II (Classes 05–07):** Minimal Quantum Mechanics
  Standing waves, orbitals, chemical bonds, and Density Functional Theory (DFT) intuition.
- **Class 08:** Hybrid QM/MM & Guided Tour of **LIO**
  Connecting everything directly into the advanced LIO codebase.

> **Our Golden Rule:** Every concept starts with an everyday picture before we ever write down an equation.

---

## Why Simulate Molecules on a Computer?

Almost every modern technology comes down to **how atoms arrange and rearrange**:

- **Life-Saving Drugs:** Designing HIV and COVID-19 antivirals by testing how candidate molecules fit inside viral protein pockets.
- **Biological Enzymes:** Watching how proteins speed up chemical reactions by factors of $10^{12}$ inside living cells.
- **EV Batteries:** Screening new liquid and solid electrolytes that shuttle lithium ions faster without catching fire.
- **Clean Energy & Displays:** Tuning organic molecules for brighter OLED screens and cheaper solar cells.

> Synthesizing one new molecule in a wet lab can take **weeks**. Testing it on a computer can take **seconds**.

---

## A Virtual Microscope That Slows Down Time

Real molecules vibrate on the **femtosecond** timescale ($10^{-15}\text{ s}$ — a millionth of a billionth of a second).

No camera can directly film two atoms forming or breaking a chemical bond inside a living enzyme.

A molecular simulation lets us:
1. **See** every atom's exact 3D position frame by frame.
2. **Measure** which shapes are stable and which reactions are fast.
3. **Ask "What if?"** — swap one atom for another and re-run before ever buying chemicals.

---

<!-- _class: part -->

# Part 1: What Is a Molecule?
## Nuclei, Electrons & Chemical Bonds

*How nature builds everything from water to DNA out of just two ingredients*

---

## Inside an Atom: Bowling Balls & Clouds of Bees

Every atom has just two parts with wildly different weights and sizes:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="cloudGrad" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#005A64" stop-opacity="0.34"/>
      <stop offset="65%" stop-color="#008B99" stop-opacity="0.14"/>
      <stop offset="100%" stop-color="#008B99" stop-opacity="0.0"/>
    </radialGradient>
  </defs>
  <rect x="10" y="10" width="800" height="230" rx="10" fill="#F9FCFC" stroke="#D9E8EA" stroke-width="1.5"/>
  <circle cx="200" cy="125" r="95" fill="url(#cloudGrad)" stroke="#005A64" stroke-dasharray="5,5" stroke-width="1.5"/>
  <circle cx="152" cy="82" r="5" fill="#005A64"/>
  <circle cx="255" cy="95" r="5" fill="#005A64"/>
  <circle cx="145" cy="160" r="5" fill="#005A64"/>
  <circle cx="248" cy="168" r="5" fill="#005A64"/>
  <circle cx="215" cy="52" r="5" fill="#005A64"/>
  <circle cx="182" cy="195" r="5" fill="#005A64"/>
  <circle cx="200" cy="125" r="14" fill="#8C1515"/>
  <text x="200" y="130" text-anchor="middle" fill="#FFFFFF" font-size="13" font-weight="700">+Z</text>
  <line x1="214" y1="125" x2="345" y2="90" stroke="#8C1515" stroke-width="1.8"/>
  <text x="355" y="84" fill="#8C1515" font-size="16" font-weight="700">Nucleus (Protons + Neutrons)</text>
  <text x="355" y="104" fill="#2E2D29" font-size="14">Heavy "bowling ball": ~99.95% of the mass</text>
  <text x="355" y="122" fill="#5C6F72" font-size="13">Tiny size: 100,000x smaller than the atom!</text>
  <line x1="260" y1="168" x2="345" y2="172" stroke="#005A64" stroke-width="1.8"/>
  <text x="355" y="168" fill="#005A64" font-size="16" font-weight="700">Electron Cloud (Charge -1 each)</text>
  <text x="355" y="188" fill="#2E2D29" font-size="14">Fast "cloud of bees": ~2,000x lighter than a proton</text>
  <text x="355" y="206" fill="#5C6F72" font-size="13">Defines the atom's volume and forms all chemical bonds</text>
</svg>

- Because electrons are **thousands of times lighter**, they adjust almost instantly whenever heavy nuclei move!

---

## Atomic Number $Z$: The Only ID Card That Matters

The number of **protons** in the nucleus — called the **atomic number $Z$** — completely defines which chemical element an atom is.

| Element | Symbol | Protons ($Z$) | Typical Bonds | Where You See It |
|---|---:|---:|---:|---|
| Hydrogen | `H` | 1 | 1 | Water, fuels, proteins |
| Carbon | `C` | 6 | 4 | Backbone of all organic life |
| Nitrogen | `N` | 7 | 3 | DNA bases, amino acids, air |
| Oxygen | `O` | 8 | 2 | Water, breathing, sugars |
| Phosphorus | `P` | 15 | 5 | DNA backbone, ATP energy |
| Iron | `Fe` | 26 | 4–6 | Hemoglobin carrying $\text{O}_2$ in blood |

> A neutral atom always carries **$Z$ protons** and **$Z$ electrons**.

---

## How Atoms Stick Together: Chemical Bonds

When two atoms get close, their buzzing electron clouds can **overlap and share electrons**.

- That shared negative cloud sits between the two positive nuclei and **glues them together** — a **covalent bond**.
- Sharing **1, 2, or 3 pairs** of electrons gives a **single, double, or triple bond**:
  - Single bond (`C–C`): longest (~$1.54\text{ Å}$), freely twists.
  - Double bond (`C=C`): shorter (~$1.34\text{ Å}$), stiffer and flat.
  - Triple bond (`C≡C`): shortest (~$1.20\text{ Å}$), rigid and linear.

> A **molecule** is simply a stable 3D cluster of nuclei held together by a shared electron cloud.

---

## Quick Check #1: Nuclei vs. Electrons

<div class="check">

**Question:** A single carbon atom moves slightly to the left inside a protein. Which statement is true?

- **A.** The electrons lag far behind because they are heavier than the nucleus.
- **B.** The light electron cloud adjusts almost instantaneously to the new nuclear position.
- **C.** Moving the atom changes its atomic number $Z$.

</div>

**Answer: B.** Electrons are ~2,000× lighter than even a single proton (and ~22,000× lighter than a carbon nucleus!). This huge speed gap lets us think of energy purely as a function of nuclear positions.

---

<!-- _class: part -->

# Part 2: How Computers Store a Molecule
## `.xyz` Files, Cartesian & Internal Coordinates

*Turning 3D chemistry into plain arrays of numbers*

---

## The Simplest File Format in Chemistry: `.xyz`

To put a molecule in a computer, we just list every atom's element and $(x, y, z)$ position in **Ångströms** ($\text{Å}$):

```text
3
Water molecule (H2O)
O    0.000    0.000    0.117
H    0.000    0.757   -0.469
H    0.000   -0.757   -0.469
```

- **Line 1:** Total number of atoms $N$ (`3`).
- **Line 2:** Free-text comment / title.
- **Lines 3+:** `Element   x   y   z` — one line per atom!

> Almost every chemistry program on Earth — including **LIO** — can read and write `.xyz` files.

---

## Cartesian $(x, y, z)$ vs. Internal Coordinates

Computers and chemists prefer two different ways to describe the exact same 3D shape:

<div class="columns">
<div>

### Cartesian Coordinates
- Store $(x_i, y_i, z_i)$ for all $N$ atoms $\implies 3N$ numbers.
- **Pros:** Super easy for arrays, distances, and GPU math.
- **Cons:** Moving or rotating the whole molecule changes every number even though the molecule's shape did not change!

</div>
<div>

### Internal Coordinates
- Describe shape using **bond lengths ($r$)**, **bond angles ($\theta$)**, and **dihedral twists ($\phi$)**.
- **Pros:** Automatically ignores rigid shifts (3) and rotations (3)!
- Leaves **$3N - 6$** true shape coordinates (e.g., $3(3)-6 = 3$ for water: two O–H lengths + one H–O–H angle).

</div>
</div>

---

## Visualizing Internal Coordinates

Every molecular shape is built from just **three geometric measurements**:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="10" width="250" height="230" rx="10" fill="#F9FCFC" stroke="#D9E8EA" stroke-width="1.5"/>
  <text x="135" y="38" text-anchor="middle" fill="#005A64" font-size="16" font-weight="700">1. Bond Length (r)</text>
  <line x1="75" y1="130" x2="195" y2="130" stroke="#2E2D29" stroke-width="6" stroke-linecap="round"/>
  <circle cx="75" cy="130" r="22" fill="#005A64"/>
  <circle cx="195" cy="130" r="16" fill="#B8860B"/>
  <text x="75" y="135" text-anchor="middle" fill="#FFFFFF" font-size="15" font-weight="700">O</text>
  <text x="195" y="135" text-anchor="middle" fill="#FFFFFF" font-size="14" font-weight="700">H</text>
  <line x1="75" y1="175" x2="195" y2="175" stroke="#8C1515" stroke-width="2"/>
  <line x1="75" y1="168" x2="75" y2="182" stroke="#8C1515" stroke-width="2"/>
  <line x1="195" y1="168" x2="195" y2="182" stroke="#8C1515" stroke-width="2"/>
  <text x="135" y="198" text-anchor="middle" fill="#8C1515" font-size="14" font-weight="700">r = 0.96 Å (2 atoms)</text>
  <rect x="285" y="10" width="250" height="230" rx="10" fill="#F9FCFC" stroke="#D9E8EA" stroke-width="1.5"/>
  <text x="410" y="38" text-anchor="middle" fill="#005A64" font-size="16" font-weight="700">2. Bond Angle (θ)</text>
  <line x1="410" y1="95" x2="340" y2="165" stroke="#2E2D29" stroke-width="5"/>
  <line x1="410" y1="95" x2="480" y2="165" stroke="#2E2D29" stroke-width="5"/>
  <path d="M 382 123 A 40 40 0 0 0 438 123" fill="none" stroke="#8C1515" stroke-width="2.5"/>
  <circle cx="410" cy="95" r="22" fill="#005A64"/>
  <circle cx="340" cy="165" r="15" fill="#B8860B"/>
  <circle cx="480" cy="165" r="15" fill="#B8860B"/>
  <text x="410" y="100" text-anchor="middle" fill="#FFFFFF" font-size="15" font-weight="700">O</text>
  <text x="340" y="170" text-anchor="middle" fill="#FFFFFF" font-size="13" font-weight="700">H</text>
  <text x="480" y="170" text-anchor="middle" fill="#FFFFFF" font-size="13" font-weight="700">H</text>
  <text x="410" y="152" text-anchor="middle" fill="#8C1515" font-size="15" font-weight="700">θ</text>
  <text x="410" y="210" text-anchor="middle" fill="#8C1515" font-size="14" font-weight="700">θ = 104.5° (3 atoms)</text>
  <rect x="560" y="10" width="250" height="230" rx="10" fill="#F9FCFC" stroke="#D9E8EA" stroke-width="1.5"/>
  <text x="685" y="38" text-anchor="middle" fill="#005A64" font-size="16" font-weight="700">3. Dihedral / Torsion (φ)</text>
  <polygon points="595,88 665,120 665,165 595,133" fill="#005A64" fill-opacity="0.12" stroke="#005A64" stroke-dasharray="3,3" stroke-width="1.2"/>
  <polygon points="710,120 775,92 775,137 710,165" fill="#B8860B" fill-opacity="0.14" stroke="#B8860B" stroke-dasharray="3,3" stroke-width="1.2"/>
  <line x1="608" y1="88" x2="665" y2="140" stroke="#2E2D29" stroke-width="4.5"/>
  <line x1="665" y1="140" x2="718" y2="140" stroke="#8C1515" stroke-width="5.5"/>
  <line x1="718" y1="140" x2="770" y2="100" stroke="#2E2D29" stroke-width="4.5"/>
  <circle cx="608" cy="88" r="13" fill="#B8860B"/>
  <circle cx="665" cy="140" r="15" fill="#005A64"/>
  <circle cx="718" cy="140" r="15" fill="#005A64"/>
  <circle cx="770" cy="100" r="13" fill="#B8860B"/>
  <text x="608" y="92" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="700">1</text>
  <text x="665" y="144" text-anchor="middle" fill="#FFFFFF" font-size="12" font-weight="700">2</text>
  <text x="718" y="144" text-anchor="middle" fill="#FFFFFF" font-size="12" font-weight="700">3</text>
  <text x="770" y="104" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="700">4</text>
  <path d="M 685 110 A 18 28 0 0 1 702 162" fill="none" stroke="#8C1515" stroke-width="2.2" stroke-dasharray="4,2"/>
  <text x="692" y="100" text-anchor="middle" fill="#8C1515" font-size="15" font-weight="700">φ</text>
  <text x="685" y="210" text-anchor="middle" fill="#8C1515" font-size="14" font-weight="700">Twist around 2–3 (4 atoms)</text>
</svg>

---

## Hands-On Python: Measuring Water from `.xyz`

With 10 lines of NumPy, we turn raw Cartesian coordinates into chemical geometry:

```python
import numpy as np

O  = np.array([0.000,  0.000,  0.117])   # Ångströms
H1 = np.array([0.000,  0.757, -0.469])
H2 = np.array([0.000, -0.757, -0.469])

v1, v2 = H1 - O, H2 - O                  # bond vectors from O to H
r_OH = np.linalg.norm(v1)
cos_th = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
angle = np.degrees(np.arccos(cos_th))

print(f"O-H bond = {r_OH:.3f} Å,  H-O-H angle = {angle:.1f}°")
# Output: O-H bond = 0.957 Å,  H-O-H angle = 104.5°
```

> Just vector length and dot product — no magic!

---

<!-- _class: part -->

# Part 3: Molecular Units & Thermal Energy
## The Ruler and Thermometer of the Atomic World

*How big is an atom, and how much energy does room temperature give it?*

---

## Length Scales: Why Ångströms Rule Chemistry

Meters are hilariously huge for atoms, so chemists use the **Ångström** ($\text{Å}$) — and quantum codes often use the **Bohr** ($a_0$):

| Object | Typical Size | In Ångströms ($\text{Å}$) |
|---|---:|---:|
| Atomic nucleus | $10^{-15}\text{ m}$ | $0.00001\text{ Å}$ |
| 1 Bohr ($a_0$, hydrogen radius) | $0.529 \times 10^{-10}\text{ m}$ | $0.529\text{ Å}$ |
| Water O–H bond | $0.96 \times 10^{-10}\text{ m}$ | **$0.96\text{ Å}$** |
| Carbon–Carbon single bond | $1.54 \times 10^{-10}\text{ m}$ | **$1.54\text{ Å}$** |
| Small folded protein | $4 \times 10^{-9}\text{ m}$ | $40\text{ Å}$ |
| Width of a human hair | $7 \times 10^{-5}\text{ m}$ | $700,000\text{ Å}$ |

> **Easy anchor:** $1\text{ Å} = 10^{-10}\text{ m} \approx$ the length of one O–H bond!

---

## Energy Units Without the Headache

Different fields of science grew up using different energy currencies. Here is the entire cheat sheet:

| Unit | Who Uses It? | Conversion to `kcal/mol` | Everyday Anchor |
|---|---|---:|---|
| **`kcal/mol`** | Biochemists & MM (AMBER) | $1$ | Hydrogen bond $\approx 5\text{ kcal/mol}$ |
| **`kJ/mol`** | European & GROMACS users | $1\text{ kcal/mol} = 4.184\text{ kJ/mol}$ | Same, just metric calories |
| **`eV`** | Physicists & materials | $1\text{ eV} \approx 23.06\text{ kcal/mol}$ | Visible blue photon $\approx 2.7\text{ eV}$ |
| **`Hartree` ($E_h$)** | Quantum codes (**LIO!**) | $1\text{ }E_h \approx 627.5\text{ kcal/mol}$ | Breaking a C–C bond $\approx 0.14\text{ }E_h$ |

> **Rule of thumb:** Strong covalent bonds cost **$80\text{–}120\text{ kcal/mol}$** to break. Gentle non-covalent interactions cost **$1\text{–}5\text{ kcal/mol}$**.

---

## The Most Useful Number in Chemistry: $k_B T \approx 0.6\text{ kcal/mol}$

At room temperature ($T = 298\text{ K} \approx 25^\circ\text{C}$), every molecule constantly gets bumped by thermal motion.

$$k_B T \approx 0.593\text{ kcal/mol} \approx 0.6\text{ kcal/mol}$$

Think of $k_B T$ as the **free spending cash** a molecule has in its pocket at room temperature:

- **Cost $\lesssim 1\text{ kcal/mol}$:** Happens effortlessly all the time (bond twists, water tumbling).
- **Cost $\approx 5\text{ kcal/mol}$:** Happens slowly or occasionally (breaking a hydrogen bond).
- **Cost $\ge 25\text{ kcal/mol}$:** Practically **frozen** without a catalyst or high heat!

---

## Why $1.4\text{ kcal/mol}$ Changes a Reaction Rate by $10\times$

The probability that thermal jiggling overcomes an energy barrier $\Delta E$ drops **exponentially** as $e^{-\Delta E / k_B T}$:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="10" width="800" height="230" rx="10" fill="#F9FCFC" stroke="#D9E8EA" stroke-width="1.5"/>
  <line x1="100" y1="205" x2="700" y2="205" stroke="#2E2D29" stroke-width="2"/>
  <line x1="100" y1="205" x2="100" y2="35" stroke="#2E2D29" stroke-width="2"/>
  <text x="400" y="232" text-anchor="middle" fill="#2E2D29" font-size="14" font-weight="600">Extra Barrier Height ΔE (kcal/mol) at Room Temperature (298 K)</text>
  <text x="36" y="125" text-anchor="middle" fill="#2E2D29" font-size="14" font-weight="600" transform="rotate(-90 36 125)">Relative Rate</text>
  <text x="90" y="50" text-anchor="end" fill="#5C6F72" font-size="12">1.0x</text>
  <text x="90" y="128" text-anchor="end" fill="#5C6F72" font-size="12">0.5x</text>
  <text x="90" y="209" text-anchor="end" fill="#5C6F72" font-size="12">0.0x</text>
  <text x="100" y="219" text-anchor="middle" fill="#5C6F72" font-size="12">0</text>
  <text x="287" y="219" text-anchor="middle" fill="#5C6F72" font-size="12">1.0</text>
  <text x="473" y="219" text-anchor="middle" fill="#5C6F72" font-size="12">2.0</text>
  <text x="660" y="219" text-anchor="middle" fill="#5C6F72" font-size="12">3.0</text>
  <polyline fill="none" stroke="#005A64" stroke-width="3.5" points="100.0,45.0 109.3,57.9 118.7,69.8 128.0,80.8 137.3,90.8 146.7,100.1 156.0,108.6 165.3,116.4 174.7,123.5 184.0,130.1 193.3,136.2 202.7,141.8 212.0,146.9 221.3,151.6 230.7,155.9 240.0,159.9 249.3,163.5 258.7,166.9 268.0,170.0 277.3,172.8 286.7,175.4 296.0,177.8 305.3,180.0 314.7,182.0 324.0,183.9 333.3,185.6 342.7,187.2 352.0,188.6 361.3,189.9 370.7,191.2 380.0,192.3 389.3,193.3 398.7,194.3 408.0,195.1 417.3,195.9 426.7,196.7 436.0,197.3 445.3,198.0 454.7,198.5 464.0,199.0 473.3,199.5 482.7,200.0 492.0,200.4 501.3,200.8 510.7,201.1 520.0,201.4 529.3,201.7 538.7,202.0 548.0,202.2 557.3,202.4 566.7,202.6 576.0,202.8 585.3,203.0 594.7,203.2 604.0,203.3 613.3,203.5 622.7,203.6 632.0,203.7 641.3,203.8 650.7,203.9 660.0,204.0"/>
  <line x1="212.0" y1="146.9" x2="212.0" y2="205" stroke="#B8860B" stroke-dasharray="4,3" stroke-width="1.6"/>
  <circle cx="212.0" cy="146.9" r="5.5" fill="#B8860B"/>
  <text x="224" y="132" fill="#B8860B" font-size="13" font-weight="700">0.6 kcal/mol (1 kT): 0.36x</text>
  <line x1="354.6" y1="189.0" x2="354.6" y2="205" stroke="#8C1515" stroke-dasharray="4,3" stroke-width="1.6"/>
  <circle cx="354.6" cy="189.0" r="6" fill="#8C1515"/>
  <line x1="354.6" y1="189.0" x2="405" y2="145" stroke="#8C1515" stroke-width="1.5"/>
  <text x="412" y="142" fill="#8C1515" font-size="14" font-weight="700">1.36 kcal/mol -> 10x slower!</text>
  <line x1="609.2" y1="203.4" x2="609.2" y2="178" stroke="#005A64" stroke-width="1.5"/>
  <circle cx="609.2" cy="203.4" r="5" fill="#005A64"/>
  <text x="610" y="172" text-anchor="middle" fill="#005A64" font-size="13" font-weight="700">2.73 kcal/mol -> 100x slower!</text>
</svg>

> That is why chemists chase **"chemical accuracy"** ($\pm 1\text{ kcal/mol}$) — even a tiny error in energy means a $10\times$ error in reaction speed!

---

## Quick Check #2: Thermal Energy & Barriers

<div class="check">

**Question:** At room temperature ($k_B T \approx 0.6\text{ kcal/mol}$), compare two molecular motions:
1. Twisting a flexible drug tail over a **$0.8\text{ kcal/mol}$** bump.
2. Breaking a strong chemical bond over a **$35\text{ kcal/mol}$** mountain.

Which happens easily at room temperature, and which stays frozen?

</div>

- **Twisting ($0.8\text{ kcal/mol} \approx 1.3\,k_B T$):** Happens billions of times per second!
- **Bond breaking ($35\text{ kcal/mol} \approx 58\,k_B T$):** Practically **never** happens spontaneously ($e^{-58} \approx 10^{-25}$)! You need an enzyme or high heat to lower the barrier.

---

<!-- _class: part -->

# Part 4: The Potential Energy Surface (PES)
## Chemistry as a Mountain Landscape

*The single most important mental model in all of molecular modeling*

---

## The Mountain Landscape Analogy

For any 3D arrangement of atoms $\mathbf{R}$, nature assigns a single number: its **Potential Energy $E(\mathbf{R})$**.

Imagine a giant topographic mountain map:
- **Horizontal position** = the molecule's 3D shape (bond lengths, angles, twists).
- **Elevation (height)** = the potential energy $E$.
- **Valleys (Local Minima)** = stable shapes (conformers, reactants, products) where the molecule likes to rest.
- **Mountain Passes (Transition States)** = the lowest ridge connecting two valleys — the **bottleneck of a chemical reaction**!

---

## Anatomy of a Potential Energy Surface

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="10" width="800" height="230" rx="10" fill="#F9FCFC" stroke="#D9E8EA" stroke-width="1.5"/>
  <line x1="85" y1="215" x2="755" y2="215" stroke="#2E2D29" stroke-width="2"/>
  <line x1="85" y1="215" x2="85" y2="28" stroke="#2E2D29" stroke-width="2"/>
  <text x="420" y="236" text-anchor="middle" fill="#2E2D29" font-size="14" font-weight="600">Molecular Shape / Reaction Coordinate</text>
  <text x="38" y="122" text-anchor="middle" fill="#2E2D29" font-size="14" font-weight="600" transform="rotate(-90 38 122)">Potential Energy E</text>
  <polyline fill="none" stroke="#005A64" stroke-width="4" points="97.3,27.1 104.5,46.0 111.6,63.0 118.8,78.0 126.0,91.2 133.2,102.7 140.3,112.6 147.5,121.0 154.7,128.0 161.9,133.6 169.0,138.1 176.2,141.5 183.4,143.8 190.5,145.2 197.7,145.7 204.9,145.4 212.1,144.5 219.2,142.9 226.4,140.8 233.6,138.2 240.7,135.2 247.9,131.9 255.1,128.2 262.3,124.4 269.4,120.4 276.6,116.3 283.8,112.1 290.9,107.9 298.1,103.8 305.3,99.7 312.5,95.8 319.6,92.0 326.8,88.4 334.0,85.1 341.2,82.0 348.3,79.2 355.5,76.8 362.7,74.6 369.8,72.8 377.0,71.4 384.2,70.4 391.4,69.8 398.5,69.6 405.7,69.8 412.9,70.4 420.0,71.4 427.2,72.9 434.4,74.7 441.6,77.0 448.7,79.7 455.9,82.7 463.1,86.1 470.3,89.9 477.4,94.0 484.6,98.3 491.8,103.0 498.9,107.9 506.1,113.1 513.3,118.4 520.5,123.8 527.6,129.4 534.8,135.1 542.0,140.7 549.1,146.3 556.3,151.9 563.5,157.3 570.7,162.5 577.8,167.5 585.0,172.2 592.2,176.5 599.3,180.4 606.5,183.7 613.7,186.5 620.9,188.7 628.0,190.1 635.2,190.7 642.4,190.4 649.6,189.1 656.7,186.7 663.9,183.2 671.1,178.5 678.2,172.4 685.4,164.9 692.6,155.8 699.8,145.1 706.9,132.6 714.1,118.2 721.3,101.9 728.4,83.4 735.6,62.8"/>
  <circle cx="198.9" cy="145.7" r="7" fill="#005A64"/>
  <text x="199" y="172" text-anchor="middle" fill="#005A64" font-size="13" font-weight="700">Reactant Valley</text>
  <text x="199" y="188" text-anchor="middle" fill="#5C6F72" font-size="12">(Local Minimum)</text>
  <circle cx="398.7" cy="69.6" r="7" fill="#8C1515"/>
  <text x="399" y="46" text-anchor="middle" fill="#8C1515" font-size="13" font-weight="700">Transition State (Pass)</text>
  <circle cx="636.5" cy="190.7" r="7" fill="#005A64"/>
  <text x="636" y="210" text-anchor="middle" fill="#005A64" font-size="13" font-weight="700">Product Valley (Global Min)</text>
  <line x1="199" y1="145.7" x2="365" y2="145.7" stroke="#B8860B" stroke-dasharray="4,3" stroke-width="1.5"/>
  <line x1="348" y1="145.7" x2="348" y2="69.6" stroke="#B8860B" stroke-width="2.2"/>
  <text x="338" y="114" text-anchor="end" fill="#B8860B" font-size="13" font-weight="700">Barrier ΔE‡</text>
  <line x1="287" y1="100" x2="245" y2="122" stroke="#8C1515" stroke-width="2.8"/>
  <polygon points="245,122 256,121 251,112" fill="#8C1515"/>
  <text x="278" y="92" text-anchor="middle" fill="#8C1515" font-size="12" font-weight="700">Force rolls downhill</text>
</svg>

---

## Force Is Just the Downhill Slope

Place a marble anywhere on this mountain landscape — which way does it roll? **Straight downhill!**

$$\mathbf{F} = -\nabla E(\mathbf{R})$$

- **Slope $\nabla E$** points **uphill**; the minus sign makes the force **$\mathbf{F}$** point **downhill**.
- **Steep cliff** $\implies$ huge force pushing atoms back toward comfort.
- **Bottom of a valley** $\implies$ slope is zero ($\mathbf{F} = \mathbf{0}$), so the molecule sits happily at rest!

> **Every molecular simulator** does just two things: (1) evaluate the height $E$ and downhill slope $\mathbf{F}$, and (2) move atoms accordingly.

---

## Preview: Two Ways to Compute the Energy Map $E(\mathbf{R})$

How do we actually calculate the height $E(\mathbf{R})$ for any 3D molecular shape? Two big toolboxes:

| Feature | Classical Molecular Mechanics (MM) | Quantum Mechanics (QM / DFT) |
|---|---|---|
| **Core Model** | Atoms as balls, springs & magnets | Explicit electron clouds (waves) |
| **Speed** | Ultra-fast (microseconds/step) | Much slower (seconds/step) |
| **System Size** | $100,000+$ atoms (whole proteins!) | $10\text{–}300$ atoms |
| **Chemical Reactions?** | No (springs cannot break) | **Yes!** Bonds form & break naturally |
| **Where We Cover It** | **Classes 02–04** | **Classes 05–07** (+ **Hybrid QM/MM** in Class 08!) |

> In **Class 08**, we combine both (**QM/MM**) inside **LIO** — zoom lens on the active site, fast springs everywhere else!

---

## Quick Check #3: Reading a Molecular Map

<div class="check">

**Question:** A simulation places a stretched water molecule on the side of a steep valley where the slope $\frac{dE}{dr}$ is **positive** (energy increases as the bond stretches).

1. Which direction does the force $F = -\frac{dE}{dr}$ point?
2. When the molecule reaches the very bottom of the valley, what is the force on the atoms?

</div>

- **1.** $F < 0$ — the force pulls the bond **shorter** (back downhill toward equilibrium)!
- **2.** At the bottom of the valley, the slope is flat, so **$F = 0$** (a stable minimum).

---

## Recap & Light Beginner Exercises

### 5 Big Ideas from Class 01
1. Molecules = heavy **nuclei** (bowling balls) glued by light **electron clouds** (clouds of bees).
2. Computers store 3D molecules in `.xyz` files; humans read bond lengths ($r$), angles ($\theta$), and dihedrals ($\phi$).
3. Key anchors: **$1\text{ Å} \approx$ O–H bond**, and room-temperature thermal cash **$k_B T \approx 0.6\text{ kcal/mol}$**.
4. A $1.4\text{ kcal/mol}$ barrier shift changes a reaction rate by **$10\times$**.
5. The **Potential Energy Surface** is a mountain map where valleys are stable molecules and force is the downhill slope ($\mathbf{F} = -\nabla E$).

### Try It Yourself (5–10 min)
1. **Python:** Modify the water `.xyz` script to stretch `H1` by $+0.2\text{ Å}$ along $y$ and recompute the new O–H length and H–O–H angle.
2. **Back-of-the-envelope:** How many internal shape coordinates ($3N - 6$) does methane ($\text{CH}_4$, 5 atoms) have?
3. **Next up — Class 02:** Building our first energy map using **balls, springs, and magnets** (Molecular Mechanics Force Fields)!
