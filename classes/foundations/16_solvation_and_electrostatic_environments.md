---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 16: Solvation & Electrostatic Environments"
footer: "Foundations of Molecular Modeling | Part IV: The Basis of QM/MM Methods"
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

# Class 16
## QM/MM Foundations III: Solvation, Water Boxes & Long-Range Electrostatics

**Foundations of Molecular Modeling** · Part IV: The Basis of QM/MM Methods

*Why Vacuum Lies, Implicit Baths vs. Explicit Water, Periodic Boxes & Ewald/PME Intuition*

---

## Today's Roadmap: Chemistry Never Happens in Empty Space!

In Class 15 we mastered cutting covalent bonds cleanly. Today we zoom out to the **surrounding solvent and long-range electrostatics** that steer every real chemical reaction:

1. **Why Gas-Phase Chemistry Lies:** How water flips Glycine from neutral to zwitterion by $> 50\text{ kcal/mol}$!
2. **Approach A — Implicit Solvation (PCM / COSMO / SMD):** Fast dielectric bathtubs and where they shine (or fail).
3. **Approach B — Explicit Water Boxes & Cluster-Continuum:** Real TIP3P hydrogen bonds, cages, and best-of-both-worlds hybrids.
4. **Long-Range $1/r$ Electrostatics + Mini Python Lab:** Water droplets, Periodic Boundary Conditions (PBC), Ewald/PME intuition, counterions, and Born solvation of $\text{Na}^+$!

---

<!-- _class: part -->

# Part 1
## Why Gas-Phase Chemistry Lies

*Never trust a vacuum calculation for a polar reaction in water!*

---

## The Glycine Paradox: Vacuum vs. Liquid Water

Consider the simplest amino acid in biology — **Glycine**:

<div class="columns">
<div>

### In Vacuum (Gas Phase)
- Formula: neutral $\text{NH}_2\text{CH}_2\text{COOH}$.
- Pulling a proton from $-\text{COOH}$ onto $-\text{NH}_2$ separates a $+$ and $-$ charge with **nothing around to shield them**!
- Neutral Glycine wins by $\sim 20\text{ kcal/mol}$!

</div>
<div>

### In Liquid Water
- Formula: **zwitterion** $^+\text{NH}_3\text{CH}_2\text{COO}^-$.
- Polar water molecules swarm around both charged ends and hug them tightly!
- Water stabilizes the separated charges by **$> 50\text{ kcal/mol}$** — flipping the winner completely!

</div>
</div>

> **Lesson #1:** Leaving out the solvent doesn't just nudge energies by 1–2 kcal/mol — it can predict the **exact wrong molecule and the exact wrong reaction mechanism!**

---

## Visualizing Why Water Flips the Chemistry

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="14" y="12" width="376" height="226" rx="10" fill="#FAF9F5" stroke="#5B6B6D" stroke-width="1.8"/>
  <text x="202" y="38" font-size="14" font-weight="700" fill="#5B6B6D" text-anchor="middle">In Empty Vacuum (ε = 1.0)</text>
  <line x1="118" y1="126" x2="202" y2="126" stroke="#2E2D29" stroke-width="4"/>
  <line x1="202" y1="126" x2="286" y2="126" stroke="#2E2D29" stroke-width="4"/>
  <circle cx="118" cy="126" r="24" fill="#006B76"/>
  <text x="118" y="131" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">NH2</text>
  <circle cx="202" cy="126" r="22" fill="#5B6B6D"/>
  <text x="202" y="131" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">CH2</text>
  <circle cx="286" cy="126" r="26" fill="#B8860B"/>
  <text x="286" y="131" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">COOH</text>
  <text x="202" y="188" font-size="12.5" font-weight="700" fill="#2E2D29" text-anchor="middle">Neutral Glycine Wins!</text>
  <text x="202" y="210" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Unshielded +/− charges cost too much energy</text>
  <rect x="412" y="12" width="394" height="226" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="609" y="38" font-size="14" font-weight="700" fill="#005A64" text-anchor="middle">In Liquid Water (ε = 78.4)</text>
  <line x1="524" y1="126" x2="608" y2="126" stroke="#2E2D29" stroke-width="4"/>
  <line x1="608" y1="126" x2="694" y2="126" stroke="#2E2D29" stroke-width="4"/>
  <circle cx="524" cy="126" r="25" fill="#005A64"/>
  <text x="524" y="131" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">+NH3</text>
  <circle cx="608" cy="126" r="22" fill="#5B6B6D"/>
  <text x="608" y="131" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">CH2</text>
  <circle cx="694" cy="126" r="26" fill="#8C1515"/>
  <text x="694" y="131" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">COO−</text>
  <circle cx="464" cy="96" r="10" fill="#8C1515"/>
  <circle cx="450" cy="88" r="5" fill="#D5E6E8" stroke="#005A64" stroke-width="1"/>
  <circle cx="450" cy="106" r="5" fill="#D5E6E8" stroke="#005A64" stroke-width="1"/>
  <line x1="476" y1="103" x2="498" y2="115" stroke="#005A64" stroke-width="1.8" stroke-dasharray="3,3"/>
  <circle cx="466" cy="158" r="10" fill="#8C1515"/>
  <circle cx="452" cy="150" r="5" fill="#D5E6E8" stroke="#005A64" stroke-width="1"/>
  <circle cx="452" cy="168" r="5" fill="#D5E6E8" stroke="#005A64" stroke-width="1"/>
  <line x1="478" y1="150" x2="499" y2="138" stroke="#005A64" stroke-width="1.8" stroke-dasharray="3,3"/>
  <text x="456" y="74" font-size="10.5" font-weight="700" fill="#8C1515" text-anchor="middle">δ− O hugs +</text>
  <circle cx="758" cy="94" r="10" fill="#8C1515"/>
  <circle cx="744" cy="103" r="5" fill="#D5E6E8" stroke="#005A64" stroke-width="1"/>
  <circle cx="764" cy="108" r="5" fill="#D5E6E8" stroke="#005A64" stroke-width="1"/>
  <line x1="738" y1="106" x2="720" y2="116" stroke="#B8860B" stroke-width="1.8" stroke-dasharray="3,3"/>
  <circle cx="758" cy="160" r="10" fill="#8C1515"/>
  <circle cx="744" cy="151" r="5" fill="#D5E6E8" stroke="#005A64" stroke-width="1"/>
  <circle cx="764" cy="146" r="5" fill="#D5E6E8" stroke="#005A64" stroke-width="1"/>
  <line x1="738" y1="148" x2="720" y2="137" stroke="#B8860B" stroke-width="1.8" stroke-dasharray="3,3"/>
  <text x="752" y="74" font-size="10.5" font-weight="700" fill="#B8860B" text-anchor="middle">δ+ H hugs −</text>
  <text x="609" y="196" font-size="12.5" font-weight="700" fill="#005A64" text-anchor="middle">Zwitterion Dominates 100%!</text>
  <text x="609" y="216" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="middle">Water stabilizes separated charges by &gt; 50 kcal/mol</text>
</svg>

---

## Dielectric Constant ($\varepsilon$): A Solvent's Screening Power

How strongly does a liquid shield two electric charges from each other? That single number is the **dielectric constant** $\varepsilon$:

$$V(r) = \frac{q_1 q_2}{\varepsilon\, r}$$

| Environment | Dielectric $\varepsilon$ | Screening Feel |
|---|---|---|
| **Vacuum (gas phase)** | `1.0` | Zero shielding — charges scream at full volume! |
| **Hexane / Cooking Oil** | `2.0` | Weak shielding — ions refuse to separate! |
| **Protein Interior** | `4 – 10` | Mildly polar — tuned by local dipoles & pockets |
| **Ethanol** | `24.5` | Polar alcohol — decent ion stabilizer |
| **Liquid Water** | `78.4` | **Super-shield!** Cuts raw Coulomb pull nearly 80×! |

---

## Quick Check #1 (Pause & Think)

<div class="gold">

**Question:** Suppose a chemical reaction starts from two **neutral** molecules and passes through a **highly charged transition state** (with $+1$ on one side and $-1$ on the other).

1. If you run the calculation in **vacuum** instead of **water**, will your predicted energy barrier be **too high** or **too low**?
2. Why?

</div>

**Think for 10 seconds!**

- **1.** The vacuum barrier will be **way too high** (often by 15–30 kcal/mol!).
- **2.** Water stabilizes the strongly charged transition state *far more* than the neutral reactants — lowering the hill dramatically! Vacuum misses all of that stabilization.

---

<!-- _class: part -->

# Part 2
## Approach A: Implicit (Continuum) Solvation

*Carving a molecule-shaped bubble inside a smooth dielectric bathtub (PCM / COSMO / SMD)*

---

## Implicit Solvation: The Dielectric Bathtub

What if you don't want to simulate 3,000 jiggling water molecules? **Implicit (continuum) solvation** uses a clever shortcut:

- Carve a **molecule-shaped cavity (bubble)** out of a smooth, structureless **dielectric medium** ($\varepsilon = 78.4$ for water, $2.0$ for hexane).
- Your solute's electric field polarizes the dielectric wall, inducing gentle **surface charges** on the cavity boundary!
- Those surface charges send a stabilizing **reaction field** straight back into the QM electron cloud during every SCF step!

> **Popular acronyms you'll see in papers:** **PCM** (Polarizable Continuum Model), **COSMO** (Conductor-like Screening Model), and **SMD** (Solvation Model based on Density).

---

## How the Cavity Wall Pushes Back (Reaction Field)

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrRF" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#B8860B"/>
    </marker>
  </defs>
  <rect x="14" y="10" width="792" height="230" rx="12" fill="#E6F2F3" stroke="#005A64" stroke-width="2"/>
  <text x="36" y="34" font-size="13.5" font-weight="700" fill="#005A64">Smooth Dielectric Bathtub (e.g., Water ε = 78.4 — Zero Explicit Atoms!)</text>
  <polygon points="576.0,134.0 575.1,138.3 572.6,142.6 568.3,147.0 562.6,151.5 555.4,156.1 547.0,160.9 537.5,165.8 527.1,170.7 516.1,175.6 504.5,180.4 492.6,185.0 480.5,189.2 468.2,193.0 455.9,196.3 443.6,198.9 431.4,200.7 419.2,201.8 406.9,202.0 394.7,201.3 382.5,199.9 370.2,197.7 357.9,194.7 345.6,191.2 333.4,187.2 321.4,182.7 309.7,178.0 298.3,173.2 287.6,168.2 277.7,163.3 268.7,158.5 260.9,153.8 254.4,149.2 249.4,144.7 245.9,140.4 244.2,136.1 244.2,131.9 245.9,127.6 249.4,123.3 254.4,118.8 260.9,114.2 268.7,109.5 277.7,104.7 287.6,99.8 298.3,94.8 309.7,90.0 321.4,85.3 333.4,80.8 345.6,76.8 357.9,73.3 370.2,70.3 382.5,68.1 394.7,66.7 406.9,66.0 419.2,66.2 431.4,67.3 443.6,69.1 455.9,71.7 468.2,75.0 480.5,78.8 492.6,83.0 504.5,87.6 516.1,92.4 527.1,97.3 537.5,102.2 547.0,107.1 555.4,111.9 562.6,116.5 568.3,121.0 572.6,125.4 575.1,129.7 576.0,134.0" fill="#FFFFFF" stroke="#005A64" stroke-width="2.5"/>
  <text x="410" y="92" font-size="12" font-weight="700" fill="#5B6B6D" text-anchor="middle">Molecule-Shaped Cavity (ε = 1 inside)</text>
  <line x1="340" y1="138" x2="480" y2="138" stroke="#2E2D29" stroke-width="5"/>
  <circle cx="340" cy="138" r="24" fill="#005A64"/>
  <text x="340" y="144" font-size="14" font-weight="700" fill="#FFFFFF" text-anchor="middle">δ+</text>
  <circle cx="480" cy="138" r="24" fill="#8C1515"/>
  <text x="480" y="144" font-size="14" font-weight="700" fill="#FFFFFF" text-anchor="middle">δ−</text>
  <text x="410" y="182" font-size="12" font-weight="700" fill="#2E2D29" text-anchor="middle">QM Solute</text>
  <circle cx="226" cy="138" r="11" fill="#8C1515"/>
  <text x="226" y="142" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">−</text>
  <circle cx="248" cy="102" r="11" fill="#8C1515"/>
  <text x="248" y="106" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">−</text>
  <circle cx="266" cy="175" r="11" fill="#8C1515"/>
  <text x="266" y="179" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">−</text>
  <circle cx="594" cy="138" r="11" fill="#005A64"/>
  <text x="594" y="142" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">+</text>
  <circle cx="572" cy="102" r="11" fill="#005A64"/>
  <text x="572" y="106" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">+</text>
  <circle cx="554" cy="175" r="11" fill="#005A64"/>
  <text x="554" y="179" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">+</text>
  <line x1="252" y1="138" x2="306" y2="138" stroke="#B8860B" stroke-width="2.5" stroke-dasharray="4,3" marker-end="url(#arrRF)"/>
  <line x1="568" y1="138" x2="514" y2="138" stroke="#B8860B" stroke-width="2.5" stroke-dasharray="4,3" marker-end="url(#arrRF)"/>
  <text x="118" y="128" font-size="12" font-weight="700" fill="#8C1515" text-anchor="middle">Induced σ− charges</text>
  <text x="118" y="146" font-size="11" fill="#2E2D29" text-anchor="middle">on cavity wall</text>
  <text x="702" y="128" font-size="12" font-weight="700" fill="#005A64" text-anchor="middle">Induced σ+ charges</text>
  <text x="702" y="146" font-size="11" fill="#2E2D29" text-anchor="middle">on cavity wall</text>
  <text x="410" y="226" font-size="12" font-weight="700" fill="#B8860B" text-anchor="middle">Reaction field pushes back smoothly onto the QM electron cloud during SCF!</text>
</svg>

---

## Implicit Solvation: Superpowers vs. Blind Spots

Why do chemists love PCM/SMD — and when does it break down?

<div class="columns">
<div>

### Superpowers (Pros)
- **Blazingly fast:** adds only ~5–10% overhead over a gas-phase DFT run!
- **Silky-smooth PES:** easy to optimize geometries and find exact transition states.
- **Zero sampling noise:** represents an instant thermal average over solvent positions!

</div>
<div>

### Blind Spots (Cons)
- **No directional hydrogen bonds!** A smooth continuum cannot form a specific $1.8\text{ Å}$ $\text{O}-\text{H}\cdots\text{O}$ bond.
- **No chemical water:** cannot donate or shuttle a proton in a water-wire relay!
- **Blind to tight pockets:** treats an enzyme active site like bulk ocean water.

</div>
</div>

---

<!-- _class: part -->

# Part 3
## Approach B: Explicit Water & Best of Both Worlds

*Real TIP3P water molecules, hydrogen-bond networks, and cluster-continuum hybrids*

---

## Explicit Solvation: Real Water Molecules in QM/MM

When hydrogen bonds, solvent cages, or enzyme pockets matter, we switch to **Explicit Solvation**:

- Surround your QM solute with hundreds or thousands of real classical **TIP3P** or **SPC** water molecules!
- Every water oxygen ($q \approx -0.83\,e$) and hydrogen ($q \approx +0.42\,e$) polarizes the QM electron cloud directly (Class 14's Electrostatic Embedding!).
- **Captures real physics:** directional H-bond networks, hydrophobic pockets, and slow water reorganization during a reaction!
- **The Price:** because waters constantly jiggle and swap partners, a single frozen snapshot is noisy — you must run **Molecular Dynamics** and average over many snapshots!

---

## Best of Both Worlds: Comparing the 3 Solvation Strategies

You don't always have to pick one extreme! Look at the three practical tiers:

| Strategy | How Solvent Is Modeled | Speed | H-Bonds & Relays? | Best Use Case |
|---|---|---|---|---|
| **1. Pure Implicit (PCM / SMD)** | Smooth dielectric bath ($\varepsilon$) | Fastest | No | Quick spectra, nonpolar solutes, fast screening |
| **2. Cluster-Continuum** | QM + **1st water shell** (3–8 $\text{H}_2\text{O}$) + PCM outside! | Fast | **Yes (local!)** | Small organic reactions with 1–2 catalytic waters |
| **3. Explicit QM/MM Box** | QM + **thousands** of MM waters (AMBER / LIO) | Heavy (needs MD) | **Yes (full!)** | Enzymes, proteins, solvation dynamics & free energy |

> **Pro tip:** Cluster-continuum is a brilliant middle ground when 2 or 3 waters actively assist a reaction, while full **QM/MM in explicit water** is the gold standard for real proteins!

---

## Quick Check #2 (Pause & Think)

<div class="gold">

**Question:** Match each chemical task to the smartest solvation model (**Pure Implicit PCM**, **Cluster-Continuum**, or **Explicit QM/MM Water Box**):

1. Optimizing the shape of a neutral, nonpolar drug molecule dissolved in liquid hexane ($\varepsilon = 2.0$).
2. Simulating a proton hopping across 2 bridging water molecules inside a 40,000-atom enzyme active site.

</div>

**Think for 10 seconds!**

- **1.** **Pure Implicit (PCM/SMD)** — hexane forms no H-bonds and has weak polarity, so a smooth $\varepsilon = 2.0$ bath is fast and spot-on!
- **2.** **Explicit QM/MM Water Box** (with the 2 bridging waters inside the QM region!) — you need real quantum protons *and* the exact protein + water pocket shaping the reaction!

---

<!-- _class: part -->

# Part 4
## Long-Range $1/r$ Electrostatics, PBC & Ewald/PME

*Why chopping off $1/r$ breaks physics — and how infinite boxes stay fast and exact!*

---

## The $1/r$ Problem: Why Hard Cutoffs Break Physics

Once you put 5,000 explicit waters around your QM region, how far away do you compute Coulomb interactions?

- Remember **Lennard-Jones dispersion** decays as $1/r^6$ — by $10\text{ Å}$, it is practically **zero!**
- **Coulomb electrostatics** decay painfully slowly as **$1/r$** — charges $15\text{ Å}$ away still pull strongly!
- If you naively chop off Coulomb at a hard sphere (e.g., $r_{\text{cut}} = 10\text{ Å}$):
  - Every time a water crosses $10.00\text{ Å}$, the energy **jumps discontinuously** — breaking energy conservation in MD!
  - Waters pile up into fake oriented shells along the cutoff sphere!

<div class="warn">

**Golden Warning:** Never use a raw, abrupt spherical cutoff for Coulomb charges in a polar liquid!

</div>

---

## Containing Explicit Water: Droplet vs. Periodic Box (PBC)

How do we stop 5,000 water molecules from simply evaporating into empty space? Two classic setups:

<div class="columns">
<div>

### Spherical Water Droplet
*(Stochastic Boundary)*
- Put a $20\text{–}30\text{ Å}$ water sphere centered on the enzyme active site.
- Add a soft restraining wall at the outer shell to stop evaporation.
- **Pros:** simple, fast, zero periodic artifacts.
- **Cons:** fake outer edge/surface tension; best for localized pockets.

</div>
<div>

### Periodic Boundary Conditions
*(PBC — Infinite 3D Wallpaper!)*
- Pack your protein + water into a central box and tile identical copies infinitely in all 3D directions!
- **Pros:** zero air–water surface, true bulk liquid density!
- **Cons:** requires a smart sum (**Ewald / PME**) to handle infinite $1/r$ copies!

</div>
</div>

---

## Visualizing PBC: The Infinite 3D Wallpaper of Boxes

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrPBC" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#8C1515"/>
    </marker>
  </defs>
  <rect x="14" y="10" width="792" height="230" rx="10" fill="#FFFFFF" stroke="#D5E6E8" stroke-width="1.6"/>
  <rect x="44" y="26" width="136" height="62" fill="#F4F9F9" stroke="#B8D4D8" stroke-width="1.4" stroke-dasharray="4,3"/>
  <rect x="180" y="26" width="136" height="62" fill="#F4F9F9" stroke="#B8D4D8" stroke-width="1.4" stroke-dasharray="4,3"/>
  <rect x="316" y="26" width="136" height="62" fill="#F4F9F9" stroke="#B8D4D8" stroke-width="1.4" stroke-dasharray="4,3"/>
  <rect x="44" y="88" width="136" height="72" fill="#F4F9F9" stroke="#B8D4D8" stroke-width="1.4" stroke-dasharray="4,3"/>
  <rect x="316" y="88" width="136" height="72" fill="#F4F9F9" stroke="#B8D4D8" stroke-width="1.4" stroke-dasharray="4,3"/>
  <rect x="44" y="160" width="136" height="62" fill="#F4F9F9" stroke="#B8D4D8" stroke-width="1.4" stroke-dasharray="4,3"/>
  <rect x="180" y="160" width="136" height="62" fill="#F4F9F9" stroke="#B8D4D8" stroke-width="1.4" stroke-dasharray="4,3"/>
  <rect x="316" y="160" width="136" height="62" fill="#F4F9F9" stroke="#B8D4D8" stroke-width="1.4" stroke-dasharray="4,3"/>
  <circle cx="112" cy="57" r="11" fill="#B8D4D8"/>
  <circle cx="248" cy="57" r="11" fill="#B8D4D8"/>
  <circle cx="384" cy="57" r="11" fill="#B8D4D8"/>
  <circle cx="112" cy="124" r="11" fill="#B8D4D8"/>
  <circle cx="384" cy="124" r="11" fill="#B8D4D8"/>
  <circle cx="112" cy="191" r="11" fill="#B8D4D8"/>
  <circle cx="248" cy="191" r="11" fill="#B8D4D8"/>
  <circle cx="384" cy="191" r="11" fill="#B8D4D8"/>
  <rect x="180" y="88" width="136" height="72" fill="#FDF9EE" stroke="#005A64" stroke-width="3"/>
  <circle cx="248" cy="124" r="15" fill="#005A64"/>
  <text x="248" y="128" font-size="10.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">QM</text>
  <circle cx="298" cy="108" r="6" fill="#8C1515"/>
  <line x1="305" y1="108" x2="328" y2="108" stroke="#8C1515" stroke-width="2.2" marker-end="url(#arrPBC)"/>
  <circle cx="196" cy="108" r="6" fill="#8C1515"/>
  <line x1="168" y1="108" x2="188" y2="108" stroke="#8C1515" stroke-width="2.2" marker-end="url(#arrPBC)"/>
  <text x="248" y="152" font-size="10.5" font-weight="700" fill="#005A64" text-anchor="middle">Central Box</text>
  <rect x="484" y="34" width="302" height="184" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="1.6"/>
  <text x="635" y="60" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">How PBC Works (Pac-Man Rules!)</text>
  <text x="502" y="88" font-size="12" fill="#2E2D29">• Central box is surrounded by identical</text>
  <text x="514" y="106" font-size="12" fill="#2E2D29">periodic copies in x, y, and z.</text>
  <text x="502" y="132" font-size="12" fill="#8C1515" font-weight="700">• Water leaving the right wall re-enters</text>
  <text x="514" y="150" font-size="12" fill="#8C1515" font-weight="700">smoothly from the left wall!</text>
  <text x="502" y="176" font-size="12" fill="#2E2D29">• Make the box wide enough (&gt; 20 Å)</text>
  <text x="514" y="194" font-size="12" fill="#2E2D29">so QM never feels its own mirror copy!</text>
</svg>

---

## QM/MM Ewald & PME Intuition: Split the $1/r$ Sum!

How do AMBER and GROMACS sum $1/r$ across an infinite wallpaper of periodic boxes without taking forever? **Ewald / Particle Mesh Ewald (PME)** uses one genius identity:

$$\frac{1}{r} = \underbrace{\frac{\text{erfc}(\alpha r)}{r}}_{\text{Short-range (Direct Sum)}} + \underbrace{\frac{\text{erf}(\alpha r)}{r}}_{\text{Long-range (Smooth Periodic Grid)}}$$

- **Short-Range Piece ($\text{erfc}(\alpha r)/r$):** keeps the sharp short-range spike but plunges rapidly to zero — safely summed inside a small **$8\text{–}10\text{ Å}$ cutoff**!
- **Long-Range Piece ($\text{erf}(\alpha r)/r$):** has **zero singularity** at $r = 0$ and ripples super smoothly — summed lightning-fast over the infinite lattice using a **3D FFT grid**!

> **Result:** Exact, energy-conserving, infinite-range electrostatics in nearly $O(N \log N)$ time — keeping salty biomolecules completely happy!

---

## Inside the Ewald Split: Sharp Short-Range + Smooth Long-Range

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="14" y="10" width="792" height="230" rx="10" fill="#FFFFFF" stroke="#D5E6E8" stroke-width="1.6"/>
  <text x="430" y="30" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">The Ewald Splitting Identity: 1/r = erfc(αr)/r  +  erf(αr)/r</text>
  <line x1="95" y1="205" x2="768" y2="205" stroke="#2E2D29" stroke-width="1.8"/>
  <line x1="95" y1="36" x2="95" y2="205" stroke="#2E2D29" stroke-width="1.8"/>
  <line x1="490.8" y1="40" x2="490.8" y2="205" stroke="#B8860B" stroke-width="2" stroke-dasharray="5,4"/>
  <text x="500" y="156" font-size="11" font-weight="700" fill="#B8860B">Direct cutoff r_cut</text>
  <text x="500" y="170" font-size="10.5" fill="#5B6B6D">(short-range ≈ 0 here!)</text>
  <polyline points="95.0,39.3 103.4,64.3 111.8,82.7 120.3,96.8 128.7,108.0 137.1,117.2 145.5,124.7 153.9,131.0 162.3,136.5 170.8,141.2 179.2,145.2 187.6,148.8 196.0,152.0 204.4,154.8 212.8,157.4 221.3,159.7 229.7,161.8 238.1,163.7 246.5,165.5 254.9,167.1 263.4,168.5 271.8,169.9 280.2,171.2 288.6,172.4 297.0,173.5 305.4,174.5 313.9,175.5 322.3,176.4 330.7,177.2 339.1,178.0 347.5,178.8 355.9,179.5 364.4,180.2 372.8,180.8 381.2,181.4 389.6,182.0 398.0,182.5 406.5,183.1 414.9,183.6 423.3,184.1 431.7,184.5 440.1,185.0 448.5,185.4 457.0,185.8 465.4,186.2 473.8,186.5 482.2,186.9 490.6,187.2 499.1,187.6 507.5,187.9 515.9,188.2 524.3,188.5 532.7,188.8 541.1,189.1 549.6,189.3 558.0,189.6 566.4,189.8 574.8,190.1 583.2,190.3 591.6,190.5 600.1,190.8 608.5,191.0 616.9,191.2 625.3,191.4 633.7,191.6 642.2,191.8 650.6,191.9 659.0,192.1 667.4,192.3 675.8,192.5 684.2,192.6 692.7,192.8 701.1,193.0 709.5,193.1 717.9,193.3 726.3,193.4 734.7,193.5 743.2,193.7 751.6,193.8 760.0,194.0" fill="none" stroke="#2E2D29" stroke-width="2.6" stroke-dasharray="6,4"/>
  <polyline points="95.0,80.7 103.4,105.4 111.8,123.5 120.3,137.3 128.7,148.1 137.1,156.8 145.5,163.9 153.9,169.8 162.3,174.7 170.8,178.9 179.2,182.4 187.6,185.5 196.0,188.1 204.4,190.3 212.8,192.2 221.3,193.9 229.7,195.4 238.1,196.7 246.5,197.8 254.9,198.8 263.4,199.6 271.8,200.3 280.2,201.0 288.6,201.5 297.0,202.0 305.4,202.4 313.9,202.8 322.3,203.1 330.7,203.4 339.1,203.6 347.5,203.8 355.9,204.0 364.4,204.2 372.8,204.3 381.2,204.4 389.6,204.5 398.0,204.6 406.5,204.6 414.9,204.7 423.3,204.8 431.7,204.8 440.1,204.8 448.5,204.9 457.0,204.9 465.4,204.9 473.8,204.9 482.2,204.9 490.6,204.9 499.1,205.0 507.5,205.0 515.9,205.0 524.3,205.0 532.7,205.0 541.1,205.0 549.6,205.0 558.0,205.0 566.4,205.0 574.8,205.0 583.2,205.0 591.6,205.0 600.1,205.0 608.5,205.0 616.9,205.0 625.3,205.0 633.7,205.0 642.2,205.0 650.6,205.0 659.0,205.0 667.4,205.0 675.8,205.0 684.2,205.0 692.7,205.0 701.1,205.0 709.5,205.0 717.9,205.0 726.3,205.0 734.7,205.0 743.2,205.0 751.6,205.0 760.0,205.0" fill="none" stroke="#8C1515" stroke-width="3.2"/>
  <polyline points="95.0,163.6 103.4,163.9 111.8,164.2 120.3,164.5 128.7,164.9 137.1,165.3 145.5,165.8 153.9,166.2 162.3,166.7 170.8,167.3 179.2,167.8 187.6,168.4 196.0,169.0 204.4,169.6 212.8,170.2 221.3,170.8 229.7,171.4 238.1,172.0 246.5,172.7 254.9,173.3 263.4,173.9 271.8,174.6 280.2,175.2 288.6,175.8 297.0,176.4 305.4,177.1 313.9,177.7 322.3,178.2 330.7,178.8 339.1,179.4 347.5,179.9 355.9,180.5 364.4,181.0 372.8,181.5 381.2,182.0 389.6,182.5 398.0,183.0 406.5,183.4 414.9,183.9 423.3,184.3 431.7,184.7 440.1,185.1 448.5,185.5 457.0,185.9 465.4,186.3 473.8,186.6 482.2,187.0 490.6,187.3 499.1,187.6 507.5,187.9 515.9,188.2 524.3,188.5 532.7,188.8 541.1,189.1 549.6,189.3 558.0,189.6 566.4,189.8 574.8,190.1 583.2,190.3 591.6,190.5 600.1,190.8 608.5,191.0 616.9,191.2 625.3,191.4 633.7,191.6 642.2,191.8 650.6,192.0 659.0,192.1 667.4,192.3 675.8,192.5 684.2,192.6 692.7,192.8 701.1,193.0 709.5,193.1 717.9,193.3 726.3,193.4 734.7,193.5 743.2,193.7 751.6,193.8 760.0,194.0" fill="none" stroke="#005A64" stroke-width="3.2"/>
  <rect x="442" y="46" width="308" height="84" rx="8" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.4"/>
  <line x1="458" y1="65" x2="494" y2="65" stroke="#2E2D29" stroke-width="2.6" stroke-dasharray="6,4"/>
  <text x="504" y="69" font-size="11.5" font-weight="700" fill="#2E2D29">Total exact 1/r (slow tail)</text>
  <line x1="458" y1="88" x2="494" y2="88" stroke="#8C1515" stroke-width="3.2"/>
  <text x="504" y="92" font-size="11.5" font-weight="700" fill="#8C1515">Short-range erfc(αr)/r (dies fast!)</text>
  <line x1="458" y1="111" x2="494" y2="111" stroke="#005A64" stroke-width="3.2"/>
  <text x="504" y="115" font-size="11.5" font-weight="700" fill="#005A64">Long-range erf(αr)/r (smooth grid!)</text>
  <text x="126.7" y="222" font-size="11" fill="#5B6B6D" text-anchor="middle">0.5</text>
  <text x="205.8" y="222" font-size="11" fill="#5B6B6D" text-anchor="middle">1.0</text>
  <text x="364.2" y="222" font-size="11" fill="#5B6B6D" text-anchor="middle">2.0</text>
  <text x="522.5" y="222" font-size="11" fill="#5B6B6D" text-anchor="middle">3.0</text>
  <text x="680.8" y="222" font-size="11" fill="#5B6B6D" text-anchor="middle">4.0</text>
  <text x="430" y="236" font-size="11.5" font-weight="700" fill="#2E2D29" text-anchor="middle">Interatomic distance r (Å)</text>
  <text x="86" y="209" font-size="11" fill="#5B6B6D" text-anchor="end">0</text>
  <text x="86" y="159" font-size="11" fill="#5B6B6D" text-anchor="end">1</text>
  <text x="86" y="109" font-size="11" fill="#5B6B6D" text-anchor="end">2</text>
  <text x="86" y="59" font-size="11" fill="#5B6B6D" text-anchor="end">3</text>
  <text x="44" y="122" font-size="11.5" font-weight="700" fill="#2E2D29" text-anchor="middle" transform="rotate(-90 44 122)">Potential (1/Å)</text>
</svg>

---

## The Net Charge Trap in Periodic Boxes!

Watch out for one famous bug when running a charged QM/MM system inside a Periodic Boundary box:

- Suppose your protein + QM active site has a total net charge of **$-2\,e$** and you forget to add counterions.
- In an infinite PBC wallpaper, **infinitely many $-2\,e$ boxes** repel each other — the raw Coulomb energy diverges to $+\infty$!
- PME prevents a crash by silently smearing a fake uniform neutralizing background ("jellium") across the box — which can introduce artifacts if the box is small or charges change!

<div class="warn">

**Golden Practice:** Always neutralize your periodic QM/MM simulation box by adding physiological counterions ($\text{Na}^+$ or $\text{Cl}^-$) far from the active site!

</div>

---

## Quick Check #3 (Pause & Think)

<div class="gold">

**Question:** Why does a simple $10\text{ Å}$ spherical cutoff work reasonably well for Lennard-Jones van der Waals interactions ($1/r^6$), yet fail badly for Coulomb electrostatics ($1/r$)?

1. Compare how fast $1/r^6$ vs. $1/r$ drops off as $r$ grows from $2\text{ Å}$ to $10\text{ Å}$.
2. How does Ewald / PME let us keep a fast short cutoff *without* losing the long-range tail?

</div>

**Think for 10 seconds!**

- **1.** Going from $2\text{ Å}$ to $10\text{ Å}$ ($5\times$ farther), $1/r^6$ shrinks by **$15,625\times$** (vanished!), whereas $1/r$ shrinks by only **$5\times$** (still huge!).
- **2.** Ewald/PME splits $1/r$ into a fast-dying short-range piece (cut off safely at $\sim 10\text{ Å}$) plus a silky-smooth long-range piece summed cleanly across the whole infinite box via FFT!

---

## Mini Python Demo: Born Solvation of $\text{Na}^+$ (Oil vs. Water!)

The classic **Born model** estimates the solvation free energy of a spherical ion of charge $q$ and radius $a$ inside a dielectric $\varepsilon$:

$$\Delta G_{\text{Born}} = -\frac{332.06\,q^2}{2\,a}\left(1 - \frac{1}{\varepsilon}\right) \quad [\text{kcal/mol}]$$

<div class="columns">
<div>

```python
K = 332.0637       # kcal*Å/(mol*e^2)
q, a_Na = 1.0, 1.68
solvents = [
    ("Vacuum", 1.0), ("Hexane", 2.0),
    ("Protein", 4.0), ("Ethanol", 24.5),
    ("Water", 78.4),
]
for name, eps in solvents:
    dG = -(K*q**2/(2*a_Na))*(1 - 1/eps) + 0.0
    print(f"{name:8s} ({eps:4.1f}): {dG:6.1f} kcal/mol")
```

</div>
<div>

**Verified Output:**

```text
Vacuum   ( 1.0):    0.0 kcal/mol
Hexane   ( 2.0):  -49.4 kcal/mol
Protein  ( 4.0):  -74.1 kcal/mol
Ethanol  (24.5):  -94.8 kcal/mol
Water    (78.4):  -97.6 kcal/mol
```

> Water beats oil (Hexane) by **48.2 kcal/mol** for $\text{Na}^+$ alone — that's why table salt dissolves in water and *never* in oil!

</div>
</div>

---

## How AMBER + LIO Handle Solvent in Real QM/MM Runs

Everything you learned today connects straight to real LIO simulations like `test/LIO_test/03_fosfatoQMMM/`:

- **Pre-equilibrate in Classical MM First!** Run nanoseconds of fast AMBER + TIP3P + PME dynamics (with $\text{Na}^+/\text{Cl}^-$ counterions!) so the water network relaxes naturally around the protein.
- **Turn on LIO QM/MM:** AMBER hands LIO the QM coordinates + link atoms + surrounding MM water/protein point charges (like the **2,954 MM charges** in `fos.xyz`!).
- **Long-Range Consistency:** Modern QM/MM workflows combine short-range QM–MM direct embedding with smooth long-range PME/Ewald or large neutralized solvent shells so forces stay rock-solid across picoseconds of QM/MM MD!

---

## Class 16 Cheat Sheet & Big Takeaways

<div class="columns">
<div>

### Solvation Models
- **Vacuum lies!** Polar water stabilizes separated charges by $> 50\text{ kcal/mol}$ (Glycine zwitterion, $\text{Na}^+$ ions).
- **Implicit (PCM/SMD):** fast smooth dielectric bathtub — misses H-bonds and proton wires.
- **Explicit QM/MM Water:** real TIP3P H-bonds & cages — requires MD sampling.
- **Cluster-Continuum:** smart middle ground (QM + 1st water shell + PCM).

</div>
<div>

### Long-Range Electrostatics
- Never chop off $1/r$ with a raw hard cutoff — energy conservation breaks!
- **Droplet** vs. **PBC** (infinite 3D wallpaper with zero surface artifacts).
- **Ewald / PME** splits $1/r$ into fast-dying $\text{erfc}(\alpha r)/r$ + smooth grid $\text{erf}(\alpha r)/r$.
- Always neutralize PBC boxes with $\text{Na}^+/\text{Cl}^-$ counterions!

</div>
</div>

---

## Part IV Complete: Your QM/MM Conceptual Toolkit!

Look at the complete **3-class QM/MM foundation** you just mastered in Part IV:

1. **Class 14 — QM/MM Foundations I:** Subtractive vs. Additive energy, Mechanical vs. Electrostatic Embedding, and exact Newton's 3rd-law forces.
2. **Class 15 — QM/MM Foundations II:** The 4 Golden Cutting Rules, Link Atoms (`L`), force projection, and fixing the `M1` overpolarization bug.
3. **Class 16 — QM/MM Foundations III:** Why gas phase lies, implicit vs. explicit solvation, PBC, Ewald/PME intuition, and counterions!

> **You now speak the full language of modern biomolecular QM/MM!** Ready to put these foundations to work in real reactions and LIO simulations!
