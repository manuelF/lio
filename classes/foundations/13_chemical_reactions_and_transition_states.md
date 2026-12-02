---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 13: Chemical Reactions & Transition States"
footer: "Foundations of Molecular Modeling | Part III: Practical Quantum Chemistry"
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

# Class 13
## Chemical Reactions: Pathways, Barriers & Transition States

**Foundations of Molecular Modeling** · Part III: Practical Quantum Chemistry

*From Stable Valleys to Mountain Passes, Reaction Rates & Finding Transition States*

---

## Today's Roadmap: Watching Bonds Break & Form

Back in **Class 03**, geometry optimization walked downhill into stable molecular **valleys**. Today we climb **between** valleys to watch real chemistry happen!

1. **Mountain Passes & Transition States:** What a first-order saddle point looks like (with the classic $\text{S}_\text{N}2$ umbrella flip).
2. **Thermodynamics vs. Kinetics:** Why downhill reactions can still take billions of years.
3. **The Magic "$1.4\text{ kcal/mol}$ Rule":** Turning barrier heights into reaction half-lives — and why enzymes feel like magic.
4. **How Computers Find Passes:** Scans, Nudged Elastic Band (NEB), imaginary frequencies, and IRC verification.

---

<!-- _class: part -->

# Part 1
## From Valleys to Mountain Passes

*Chemistry happens at the lowest ridge connecting Reactant and Product*

---

## Valleys Are Only Half the Story

In **Class 03**, we minimized energy by rolling downhill along the negative gradient — landing safely in a **local minimum** (a valley):

- **Reactants** live comfortably at the bottom of one valley.
- **Products** live comfortably at the bottom of another valley.
- Between them sits a **mountain range** of high-energy stretched and distorted bonds!

> **Hiking intuition:** Just like hikers crossing from one alpine valley to the next, molecules almost never climb the tallest summit — they funnel over the **lowest mountain pass**!

---

## Visual: 2D Energy Landscape & 1D Reaction Profile

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="14" y="10" width="382" height="230" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="1.8"/>
  <text x="205" y="32" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">2D Potential Energy Surface (Top View)</text>
  <ellipse cx="96" cy="186" rx="58" ry="34" fill="#D5E6E8" stroke="#006B76" stroke-width="1.2"/>
  <ellipse cx="96" cy="186" rx="34" ry="20" fill="#B8D4D8" stroke="#005A64" stroke-width="1.2"/>
  <ellipse cx="316" cy="74" rx="58" ry="32" fill="#D5E6E8" stroke="#006B76" stroke-width="1.2"/>
  <ellipse cx="316" cy="74" rx="34" ry="18" fill="#B8D4D8" stroke="#005A64" stroke-width="1.2"/>
  <ellipse cx="122" cy="86" rx="52" ry="34" fill="#FDF4F4" stroke="#8C1515" stroke-width="1.2" stroke-dasharray="4,3"/>
  <ellipse cx="122" cy="86" rx="28" ry="18" fill="#F7DADA" stroke="#8C1515" stroke-width="1.2"/>
  <text x="122" y="90" font-size="11" font-weight="700" fill="#8C1515" text-anchor="middle">High Peak</text>
  <ellipse cx="294" cy="184" rx="52" ry="34" fill="#FDF4F4" stroke="#8C1515" stroke-width="1.2" stroke-dasharray="4,3"/>
  <ellipse cx="294" cy="184" rx="28" ry="18" fill="#F7DADA" stroke="#8C1515" stroke-width="1.2"/>
  <text x="294" y="188" font-size="11" font-weight="700" fill="#8C1515" text-anchor="middle">High Peak</text>
  <polyline points="70.0,192.0 82.7,190.1 95.3,188.2 107.5,186.1 119.3,183.9 130.5,181.5 140.9,178.7 150.6,175.7 159.4,172.3 167.4,168.6 174.4,164.6 180.6,160.2 186.0,155.5 190.8,150.6 194.9,145.4 198.5,140.0 201.8,134.5 205.0,129.0 208.2,123.5 211.5,118.0 215.1,112.6 219.2,107.4 224.0,102.5 229.4,97.8 235.6,93.4 242.6,89.4 250.6,85.7 259.4,82.3 269.1,79.3 279.5,76.5 290.7,74.1 302.5,71.9 314.7,69.8 327.3,67.9 340.0,66.0" fill="none" stroke="#005A64" stroke-width="3.2"/>
  <circle cx="96" cy="188" r="6" fill="#005A64"/>
  <text x="96" y="213" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">Reactant Valley</text>
  <circle cx="316" cy="70" r="6" fill="#005A64"/>
  <text x="316" y="54" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">Product Valley</text>
  <circle cx="205" cy="129" r="7.5" fill="#B8860B" stroke="#FFFFFF" stroke-width="1.8"/>
  <text x="205" y="152" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="middle">Mountain Pass (TS ‡)</text>
  <rect x="424" y="10" width="382" height="230" rx="10" fill="#FFFFFF" stroke="#005A64" stroke-width="1.8"/>
  <text x="615" y="32" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">1D Slice Along the Reaction Coordinate</text>
  <line x1="452" y1="214" x2="788" y2="214" stroke="#2E2D29" stroke-width="1.5"/>
  <line x1="452" y1="214" x2="452" y2="48" stroke="#2E2D29" stroke-width="1.5"/>
  <text x="620" y="232" font-size="11.5" fill="#2E2D29" text-anchor="middle">Reaction Coordinate</text>
  <text x="441" y="132" font-size="11.5" fill="#2E2D29" text-anchor="middle" transform="rotate(-90 441 132)">Energy E</text>
  <polyline points="455.0,163.4 460.6,165.4 466.2,167.5 471.8,169.5 477.4,171.5 483.0,173.2 488.6,174.5 494.2,175.3 499.7,175.4 505.3,174.7 510.9,173.2 516.5,170.9 522.1,167.7 527.7,163.6 533.3,158.7 538.9,152.9 544.5,146.4 550.1,139.2 555.7,131.5 561.3,123.3 566.9,114.8 572.5,106.3 578.1,98.1 583.6,90.3 589.2,83.3 594.8,77.5 600.4,73.1 606.0,70.4 611.6,69.4 617.2,70.3 622.8,73.1 628.4,77.6 634.0,83.7 639.6,91.0 645.2,99.3 650.8,108.3 656.4,117.5 661.9,126.8 667.5,135.9 673.1,144.6 678.7,152.8 684.3,160.3 689.9,167.1 695.5,173.3 701.1,178.8 706.7,183.6 712.3,187.9 717.9,191.5 723.5,194.5 729.1,196.8 734.7,198.6 740.3,199.9 745.8,200.6 751.4,200.8 757.0,200.7 762.6,200.3 768.2,199.7 773.8,199.1 779.4,198.5 785.0,197.9" fill="none" stroke="#005A64" stroke-width="3"/>
  <line x1="500" y1="175" x2="774" y2="175" stroke="#6E7E80" stroke-width="1.2" stroke-dasharray="4,3"/>
  <line x1="612" y1="69" x2="612" y2="175" stroke="#8C1515" stroke-width="2" stroke-dasharray="3,2"/>
  <text x="620" y="128" font-size="12" font-weight="700" fill="#8C1515">ΔE‡ (Barrier)</text>
  <line x1="751" y1="175" x2="751" y2="201" stroke="#006B76" stroke-width="2.2"/>
  <text x="720" y="166" font-size="11.5" font-weight="700" fill="#006B76" text-anchor="middle">ΔE (Reaction)</text>
  <circle cx="500" cy="175" r="5.5" fill="#005A64"/>
  <text x="500" y="196" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">Reactant</text>
  <circle cx="612" cy="69" r="6.5" fill="#B8860B" stroke="#FFFFFF" stroke-width="1.5"/>
  <text x="612" y="57" font-size="12" font-weight="700" fill="#B8860B" text-anchor="middle">TS (‡)</text>
  <circle cx="751" cy="201" r="5.5" fill="#005A64"/>
  <text x="751" y="192" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">Product</text>
</svg>

---

## What Is a Transition State (TS)?

A Transition State is **not** a hilltop (maximum in every direction) — it is a **first-order saddle point**!

- **Along 1 direction** (the **reaction coordinate**): it is a **peak** — stepping forward rolls down to Product; stepping backward rolls down to Reactant.
- **Along every other direction** (all remaining bond stretches & bends): it is a **valley** — the molecule sits in a stable groove!
- **Forces are zero** ($\mathbf{F} = \mathbf{0}$), just like a minimum — imagine balancing a marble right at the center of a **Pringle chip** or a horse saddle!

> **Key idea:** A mountain pass is the *highest* point along the hiking trail, yet the *lowest* point between the two mountains flanking it!

---

## Classic Example: The $\text{S}_\text{N}2$ Umbrella Flip

Watch a chloride ion attack methyl chloride: $\text{Cl}^- + \text{CH}_3\text{Cl} \to \text{ClCH}_3 + \text{Cl}^-$:

- **Reactant:** Tetrahedral $\text{CH}_3\text{Cl}$ ($\text{C}\text{—}\text{Cl} \approx 1.78\text{ Å}$), with the three $\text{H}$ atoms pointing left like an open umbrella.
- **Transition State ($\ddagger$):** The central carbon flattens into a **trigonal planar** disc! Both chlorines sit symmetrically on opposite sides at **stretched half-bonds** ($\text{C}\cdots\text{Cl} \approx 2.3\text{ Å}$).
- **Product:** The left $\text{C}\text{—}\text{Cl}$ bond snaps shut, the right $\text{Cl}^-$ departs, and the three $\text{H}$ atoms flip right — like an umbrella turning inside out in a gust of wind!

---

## Visual: The $\text{S}_\text{N}2$ Umbrella Flip Along the Path

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="14" y="10" width="792" height="230" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="1.6"/>
  <polyline points="80.0,211.7 89.6,212.7 99.1,213.6 108.7,214.3 118.3,214.9 127.8,215.4 137.4,215.7 147.0,215.9 156.5,216.0 166.1,215.9 175.7,215.7 185.2,215.2 194.8,214.5 204.3,213.5 213.9,212.2 223.5,210.5 233.0,208.4 242.6,205.8 252.2,202.6 261.7,198.7 271.3,194.3 280.9,189.2 290.4,183.4 300.0,177.1 309.6,170.2 319.1,163.0 328.7,155.6 338.3,148.1 347.8,140.8 357.4,134.0 367.0,127.8 376.5,122.5 386.1,118.3 395.7,115.5 405.2,114.0 414.8,114.0 424.3,115.5 433.9,118.3 443.5,122.5 453.0,127.8 462.6,134.0 472.2,140.8 481.7,148.1 491.3,155.6 500.9,163.0 510.4,170.2 520.0,177.1 529.6,183.4 539.1,189.2 548.7,194.3 558.3,198.7 567.8,202.6 577.4,205.8 587.0,208.4 596.5,210.5 606.1,212.2 615.7,213.5 625.2,214.5 634.8,215.2 644.3,215.7 653.9,215.9 663.5,216.0 673.0,215.9 682.6,215.7 692.2,215.4 701.7,214.9 711.3,214.3 720.9,213.6 730.4,212.7 740.0,211.7" fill="none" stroke="#005A64" stroke-width="3.2"/>
  <circle cx="156.5" cy="216" r="5.5" fill="#005A64"/>
  <circle cx="410" cy="114" r="6.5" fill="#B8860B" stroke="#FFFFFF" stroke-width="1.6"/>
  <circle cx="663.5" cy="216" r="5.5" fill="#005A64"/>
  <rect x="44" y="88" width="224" height="92" rx="8" fill="#FFFFFF" stroke="#D5E6E8" stroke-width="1.5"/>
  <text x="156" y="106" font-size="12" font-weight="700" fill="#005A64" text-anchor="middle">Reactant: Cl⁻ + CH₃Cl</text>
  <circle cx="80" cy="142" r="14" fill="#006B76"/>
  <text x="80" y="146" font-size="10.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Cl⁻</text>
  <line x1="164" y1="142" x2="216" y2="142" stroke="#2E2D29" stroke-width="3.5"/>
  <line x1="164" y1="142" x2="144" y2="119" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="164" y1="142" x2="142" y2="164" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="164" y1="142" x2="152" y2="154" stroke="#2E2D29" stroke-width="2.2"/>
  <circle cx="164" cy="142" r="11" fill="#2E2D29"/>
  <text x="164" y="146" font-size="10" font-weight="700" fill="#FFFFFF" text-anchor="middle">C</text>
  <circle cx="144" cy="119" r="6" fill="#B8D4D8" stroke="#005A64" stroke-width="1"/>
  <circle cx="142" cy="164" r="6" fill="#B8D4D8" stroke="#005A64" stroke-width="1"/>
  <circle cx="152" cy="154" r="6" fill="#B8D4D8" stroke="#005A64" stroke-width="1"/>
  <circle cx="222" cy="142" r="14" fill="#005A64"/>
  <text x="222" y="146" font-size="10.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Cl</text>
  <rect x="284" y="20" width="252" height="84" rx="8" fill="#FDF9EE" stroke="#B8860B" stroke-width="1.8"/>
  <text x="410" y="38" font-size="12" font-weight="700" fill="#B8860B" text-anchor="middle">Transition State (‡): Flat Umbrella</text>
  <line x1="340" y1="68" x2="410" y2="68" stroke="#8C1515" stroke-width="2.6" stroke-dasharray="5,4"/>
  <line x1="410" y1="68" x2="480" y2="68" stroke="#8C1515" stroke-width="2.6" stroke-dasharray="5,4"/>
  <line x1="410" y1="47" x2="410" y2="89" stroke="#2E2D29" stroke-width="2.2"/>
  <circle cx="332" cy="68" r="13" fill="#006B76"/>
  <text x="332" y="72" font-size="10" font-weight="700" fill="#FFFFFF" text-anchor="middle">Cl</text>
  <circle cx="488" cy="68" r="13" fill="#005A64"/>
  <text x="488" y="72" font-size="10" font-weight="700" fill="#FFFFFF" text-anchor="middle">Cl</text>
  <circle cx="410" cy="68" r="11" fill="#2E2D29"/>
  <text x="410" y="72" font-size="10" font-weight="700" fill="#FFFFFF" text-anchor="middle">C</text>
  <circle cx="410" cy="47" r="5.5" fill="#B8D4D8" stroke="#005A64" stroke-width="1"/>
  <circle cx="410" cy="89" r="5.5" fill="#B8D4D8" stroke="#005A64" stroke-width="1"/>
  <text x="372" y="88" font-size="10.5" font-weight="700" fill="#8C1515" text-anchor="middle">2.3 Å</text>
  <text x="448" y="88" font-size="10.5" font-weight="700" fill="#8C1515" text-anchor="middle">2.3 Å</text>
  <rect x="552" y="88" width="224" height="92" rx="8" fill="#FFFFFF" stroke="#D5E6E8" stroke-width="1.5"/>
  <text x="664" y="106" font-size="12" font-weight="700" fill="#005A64" text-anchor="middle">Product: ClCH₃ + Cl⁻</text>
  <line x1="598" y1="142" x2="652" y2="142" stroke="#2E2D29" stroke-width="3.5"/>
  <line x1="652" y1="142" x2="672" y2="119" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="652" y1="142" x2="674" y2="164" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="652" y1="142" x2="664" y2="154" stroke="#2E2D29" stroke-width="2.2"/>
  <circle cx="592" cy="142" r="14" fill="#006B76"/>
  <text x="592" y="146" font-size="10.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Cl</text>
  <circle cx="652" cy="142" r="11" fill="#2E2D29"/>
  <text x="652" y="146" font-size="10" font-weight="700" fill="#FFFFFF" text-anchor="middle">C</text>
  <circle cx="672" cy="119" r="6" fill="#B8D4D8" stroke="#005A64" stroke-width="1"/>
  <circle cx="674" cy="164" r="6" fill="#B8D4D8" stroke="#005A64" stroke-width="1"/>
  <circle cx="664" cy="154" r="6" fill="#B8D4D8" stroke="#005A64" stroke-width="1"/>
  <circle cx="734" cy="142" r="14" fill="#005A64"/>
  <text x="734" y="146" font-size="10.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Cl⁻</text>
  <text x="410" y="233" font-size="11.5" font-weight="600" fill="#2E2D29" text-anchor="middle">Reaction Coordinate: forming left C—Cl while breaking right C—Cl</text>
</svg>

---

## Quick Check #1 (Pause & Think)

<div class="gold">

**Question:** Imagine placing a molecule right at a true Transition State (first-order saddle point) and running a standard downhill **geometry optimization** (Class 03):

1. What happens if you nudge the atoms slightly **along** the reaction coordinate?
2. What happens if you nudge the atoms slightly **perpendicular** to the reaction coordinate?

</div>

- **Along the reaction coordinate:** The TS is a peak, so the optimizer rolls straight downhill into either the **Reactant** or **Product** valley!
- **Perpendicular to the reaction coordinate:** The TS is a valley along every other direction, so the optimizer slides right **back** onto the ridge!

---

<!-- _class: part -->

# Part 2
## Thermodynamics vs. Kinetics

*Will a reaction go downhill — and will we still be alive to see it?*

---

## Two Very Different Questions: $\Delta E$ vs. $\Delta E^\ddagger$

Always separate **where the valleys sit** from **how tall the mountain pass is**:

<div class="columns">
<div>

### Thermodynamics ($\Delta E$ or $\Delta G$)
- Compares **Product minus Reactant**: $\Delta E = E_{\text{prod}} - E_{\text{react}}$.
- Asks: *"Is the product valley lower and more stable?"*
- Controls the **equilibrium ratio** if you wait long enough.

</div>
<div>

### Kinetics ($\Delta E^\ddagger$ or $\Delta G^\ddagger$)
- Compares **TS minus Reactant**: $\Delta E^\ddagger = E_{\text{TS}} - E_{\text{react}}$.
- Asks: *"How tall is the barrier to climb over the pass?"*
- Controls **how fast** the reaction actually happens!

</div>
</div>

> **Golden rule:** Knowing a reaction is downhill ($\Delta E < 0$) tells you **nothing** about its speed until you compute the barrier $\Delta E^\ddagger$!

---

## Why Diamonds Last Forever!

Consider turning a sparkling diamond into everyday pencil graphite:

- **Thermodynamics:** Graphite is *lower* in energy than diamond ($\Delta G \approx -0.7\text{ kcal/mol}$) — the reaction is genuinely **downhill**!
- **Kinetics:** Rearranging diamond's rigid 3D lattice of strong $\text{C}\text{—}\text{C}$ bonds requires climbing a colossal activation barrier ($\Delta G^\ddagger > 100\text{ kcal/mol}$)!
- **Result:** At room temperature, a diamond ring is **kinetically trapped** — it would take longer than the age of the universe to crumble into graphite!

<div class="warn">

**Everyday takeaway:** Wood + oxygen, sugar + oxygen, and diamond $\to$ graphite are all downhill — we only exist because high activation barriers keep molecules from reacting instantaneously!

</div>

---

## Eyring's Equation: From Barrier Height to Speed

Transition State Theory (Eyring, 1935) converts a free-energy barrier $\Delta G^\ddagger$ directly into a reaction rate constant $k$:

$$k = \frac{k_B T}{h} \exp\!\left(-\frac{\Delta G^\ddagger}{R T}\right)$$

- **Attempt frequency ($\frac{k_B T}{h}$):** At room temperature ($300\text{ K}$), molecules rattle against the barrier roughly **$6.25 \times 10^{12}$ times per second**!
- **Boltzmann success fraction ($\exp(-\Delta G^\ddagger / RT)$):** Because $\Delta G^\ddagger$ sits inside a **negative exponential**, even tiny changes in barrier height cause **enormous** swings in speed!

---

## The Magic "$1.4\text{ kcal/mol}$ Rule"

At room temperature ($298\text{–}300\text{ K}$), $R T \ln(10) \approx 1.36\text{–}1.37\text{ kcal/mol}$ (often remembered as the **"$1.4\text{ kcal/mol}$ rule"**):

> **Every $1.36\text{ kcal/mol}$ change in barrier height changes the reaction speed by $10\times$!**

| Activation Barrier $\Delta G^\ddagger$ | Approx. Half-Life at $300\text{ K}$ | Everyday Timescale |
| :--- | :--- | :--- |
| **$15\text{ kcal/mol}$** | $\sim 9\text{ ms}$ | Blink of an eye — instant! |
| **$20\text{ kcal/mol}$** | $\sim 41\text{ seconds}$ | Fast lab reaction — grab a coffee |
| **$25\text{ kcal/mol}$** | $\sim 50\text{ hours}$ ($\sim 2\text{ days}$) | Slow — needs gentle heating |
| **$30\text{ kcal/mol}$** | $\sim 25\text{ years}$ | Effectively frozen at room temperature! |

---

## Visual: Exponential Sensitivity & Enzyme Magic

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="14" y="10" width="792" height="230" rx="10" fill="#FFFFFF" stroke="#005A64" stroke-width="1.6"/>
  <text x="430" y="28" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">Reaction Half-Life vs. Activation Barrier at T = 300 K (Eyring Law)</text>
  <line x1="92" y1="173.8" x2="770" y2="173.8" stroke="#D5E6E8" stroke-width="1.2" stroke-dasharray="4,3"/>
  <text x="84" y="177.5" font-size="11" fill="#5B6B6D" text-anchor="end">1 ms</text>
  <line x1="92" y1="141.5" x2="770" y2="141.5" stroke="#D5E6E8" stroke-width="1.2" stroke-dasharray="4,3"/>
  <text x="84" y="145.5" font-size="11" fill="#5B6B6D" text-anchor="end">1 s</text>
  <line x1="92" y1="103.3" x2="770" y2="103.3" stroke="#D5E6E8" stroke-width="1.2" stroke-dasharray="4,3"/>
  <text x="84" y="107.3" font-size="11" fill="#5B6B6D" text-anchor="end">1 hr</text>
  <line x1="92" y1="60.9" x2="770" y2="60.9" stroke="#D5E6E8" stroke-width="1.2" stroke-dasharray="4,3"/>
  <text x="84" y="64.9" font-size="11" fill="#5B6B6D" text-anchor="end">1 yr</text>
  <line x1="92" y1="206" x2="770" y2="206" stroke="#2E2D29" stroke-width="1.6"/>
  <line x1="92" y1="206" x2="92" y2="34" stroke="#2E2D29" stroke-width="1.6"/>
  <text x="431" y="233" font-size="12" font-weight="600" fill="#2E2D29" text-anchor="middle">Activation Barrier ΔG‡ (kcal/mol)</text>
  <text x="32" y="122" font-size="12" font-weight="600" fill="#2E2D29" text-anchor="middle" transform="rotate(-90 32 122)">Half-Life t₁/₂ (log scale)</text>
  <text x="246" y="220" font-size="11" fill="#2E2D29" text-anchor="middle">15</text>
  <text x="400" y="220" font-size="11" fill="#2E2D29" text-anchor="middle">20</text>
  <text x="554" y="220" font-size="11" fill="#2E2D29" text-anchor="middle">25</text>
  <text x="708" y="220" font-size="11" fill="#2E2D29" text-anchor="middle">30</text>
  <polyline points="92.0,202.5 107.4,198.5 122.8,194.6 138.2,190.7 153.6,186.8 169.0,182.9 184.5,179.0 199.9,175.0 215.3,171.1 230.7,167.2 246.1,163.3 261.5,159.4 276.9,155.5 292.3,151.6 307.7,147.6 323.1,143.7 338.5,139.8 354.0,135.9 369.4,132.0 384.8,128.1 400.2,124.1 415.6,120.2 431.0,116.3 446.4,112.4 461.8,108.5 477.2,104.6 492.6,100.6 508.0,96.7 523.5,92.8 538.9,88.9 554.3,85.0 569.7,81.1 585.1,77.2 600.5,73.2 615.9,69.3 631.3,65.4 646.7,61.5 662.1,57.6 677.5,53.7 693.0,49.7 708.4,45.8 723.8,41.9 739.2,38.0 754.6,34.1 770.0,30.2" fill="none" stroke="#005A64" stroke-width="3.2"/>
  <circle cx="246.1" cy="163.3" r="5" fill="#005A64"/>
  <circle cx="400.2" cy="124.1" r="5" fill="#005A64"/>
  <circle cx="554.3" cy="85.0" r="5" fill="#005A64"/>
  <circle cx="708.4" cy="45.8" r="5" fill="#005A64"/>
  <circle cx="585.1" cy="77.2" r="6.5" fill="#8C1515"/>
  <circle cx="276.9" cy="155.5" r="6.5" fill="#B8860B"/>
  <line x1="585.1" y1="77.2" x2="585.1" y2="155.5" stroke="#B8860B" stroke-width="2.4" stroke-dasharray="5,3"/>
  <line x1="585.1" y1="155.5" x2="290" y2="155.5" stroke="#B8860B" stroke-width="2.6"/>
  <polygon points="286,155.5 297,150.5 297,160.5" fill="#B8860B"/>
  <rect x="444" y="164" width="308" height="34" rx="6" fill="#FDF9EE" stroke="#B8860B" stroke-width="1.5"/>
  <text x="598" y="185" font-size="12" font-weight="700" fill="#B8860B" text-anchor="middle">Enzyme cuts ΔG‡ by 10 kcal/mol → ~10⁷× faster!</text>
  <text x="645" y="75" font-size="11.5" font-weight="700" fill="#8C1515">Uncatalyzed (26)</text>
  <text x="224" y="148" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="middle">Enzyme (16)</text>
</svg>

---

## Why Enzymes Are Biological Superheroes

Because the Eyring law is exponential, a modest energy push transforms biological timescales:

- **Uncatalyzed water reaction:** $\Delta G^\ddagger \approx 26\text{ kcal/mol}$ $\to$ half-life of **~11 days** — way too slow for a living cell!
- **Inside an enzyme active site:** Polar residues, H-bonds, and metal ions hug and stabilize the Transition State, lowering $\Delta G^\ddagger$ by **$10\text{ kcal/mol}$** (down to $16\text{ kcal/mol}$).
- **Speedup:** $10 \div 1.37 \approx 7.3$ orders of magnitude — roughly **$2 \times 10^7\times$ faster** (down to **milliseconds**)!

> **Why DFT accuracy matters:** A $2\text{ kcal/mol}$ error in your computed barrier is already a **$30\times$** error in predicted speed — which is why picking the right functional, basis set, and environment (Class 14!) is essential!

---

## Quick Check #2 (Pause & Think)

<div class="gold">

**Question:** Two computational chemists calculate the barrier for the same room-temperature reaction using two different DFT functionals:

- Functional A predicts $\Delta G^\ddagger = 18.0\text{ kcal/mol}$.
- Functional B predicts $\Delta G^\ddagger = 20.7\text{ kcal/mol}$.

Using the magic **$1.36\text{ kcal/mol}$ rule**, roughly how many times faster does Functional A predict the reaction to be?

</div>

- Difference: $20.7 - 18.0 = 2.7\text{ kcal/mol} \approx 2 \times 1.36\text{ kcal/mol}$.
- Every $1.36\text{ kcal/mol}$ gives a factor of $10\times$, so two steps give **$10^2 = 100\times$ faster**!

---

<!-- _class: part -->

# Part 3
## How Computers Find Mountain Passes

*Three practical tools: Scans, Nudged Elastic Band (NEB), and TS Verification*

---

## Method 1: Relaxed Coordinate Scan

The simplest way to locate a pass is to **push one bond length inch by inch**:

1. Pick an intuitive reaction coordinate — for example, stretching a breaking $\text{C}\text{—}\text{Cl}$ bond from $1.8\text{ Å}$ to $3.0\text{ Å}$ in steps of $0.1\text{ Å}$.
2. At each step, **freeze** that one distance and let **all other atoms relax** to their lowest energy.
3. Plot energy vs. distance: the **highest point** along the scan gives a great starting guess for the Transition State!

<div class="warn">

**Watch out:** Scans work wonderfully for single-bond stretches, but if *two or three* bonds rearrange simultaneously, a 1D scan can jump abruptly or climb the wrong hillside!

</div>

---

## Method 2: Nudged Elastic Band (NEB)

What if you know **Reactant** and **Product**, and want the computer to discover the curved mountain pass *automatically*? Enter **Nudged Elastic Band (NEB)**!

- Create a chain of **8–12 molecular snapshots** ("mountain climbers") connecting Reactant to Product.
- Tie neighboring snapshots together with gentle **virtual springs** so they stay evenly spaced instead of all sliding down into the two valleys.
- Let every snapshot slide **sideways** (perpendicular to the path) down the steep canyon walls until the entire chain drapes smoothly over the **lowest pass**!

> **Climbing-Image NEB (CI-NEB):** Turn off the springs on the highest climber and push it *uphill* along the path — it parks right on the exact saddle point!

---

## Visual: Nudged Elastic Band (NEB) Finding the Pass

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="14" y="10" width="546" height="230" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="1.8"/>
  <text x="287" y="32" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">NEB Chain Relaxing Off a High Ridge Into the Lowest Pass</text>
  <ellipse cx="286" cy="184" rx="105" ry="44" fill="#FDF4F4" stroke="#8C1515" stroke-width="1.2" stroke-dasharray="4,3"/>
  <ellipse cx="286" cy="184" rx="64" ry="26" fill="#F7DADA" stroke="#8C1515" stroke-width="1.2"/>
  <text x="286" y="206" font-size="11" font-weight="700" fill="#8C1515" text-anchor="middle">High Mountain Peak</text>
  <line x1="78" y1="178" x2="494" y2="178" stroke="#8C1515" stroke-width="2" stroke-dasharray="6,4"/>
  <circle cx="130" cy="178" r="5" fill="#FFFFFF" stroke="#8C1515" stroke-width="2"/>
  <circle cx="182" cy="178" r="5" fill="#FFFFFF" stroke="#8C1515" stroke-width="2"/>
  <circle cx="234" cy="178" r="5" fill="#FFFFFF" stroke="#8C1515" stroke-width="2"/>
  <circle cx="286" cy="178" r="5" fill="#FFFFFF" stroke="#8C1515" stroke-width="2"/>
  <circle cx="338" cy="178" r="5" fill="#FFFFFF" stroke="#8C1515" stroke-width="2"/>
  <circle cx="390" cy="178" r="5" fill="#FFFFFF" stroke="#8C1515" stroke-width="2"/>
  <circle cx="442" cy="178" r="5" fill="#FFFFFF" stroke="#8C1515" stroke-width="2"/>
  <line x1="182" y1="168" x2="182" y2="132" stroke="#B8860B" stroke-width="2"/>
  <polygon points="182,127 177,136 187,136" fill="#B8860B"/>
  <line x1="286" y1="168" x2="286" y2="99" stroke="#B8860B" stroke-width="2"/>
  <polygon points="286,94 281,103 291,103" fill="#B8860B"/>
  <line x1="390" y1="168" x2="390" y2="132" stroke="#B8860B" stroke-width="2"/>
  <polygon points="390,127 385,136 395,136" fill="#B8860B"/>
  <polyline points="78.0,178.0 88.4,175.0 98.8,170.3 109.2,164.8 119.6,158.7 130.0,152.3 140.4,145.6 150.8,138.9 161.2,132.1 171.6,125.5 182.0,119.1 192.4,113.1 202.8,107.4 213.2,102.2 223.6,97.6 234.0,93.5 244.4,90.2 254.8,87.5 265.2,85.6 275.6,84.4 286.0,84.0 296.4,84.4 306.8,85.6 317.2,87.5 327.6,90.2 338.0,93.5 348.4,97.6 358.8,102.2 369.2,107.4 379.6,113.1 390.0,119.1 400.4,125.5 410.8,132.1 421.2,138.9 431.6,145.6 442.0,152.3 452.4,158.7 462.8,164.8 473.2,170.3 483.6,175.0 494.0,178.0" fill="none" stroke="#005A64" stroke-width="3"/>
  <circle cx="130" cy="152.3" r="5.5" fill="#005A64"/>
  <circle cx="182" cy="119.1" r="5.5" fill="#005A64"/>
  <circle cx="234" cy="93.5" r="5.5" fill="#005A64"/>
  <circle cx="286" cy="84.0" r="7.5" fill="#B8860B" stroke="#FFFFFF" stroke-width="1.8"/>
  <circle cx="338" cy="93.5" r="5.5" fill="#005A64"/>
  <circle cx="390" cy="119.1" r="5.5" fill="#005A64"/>
  <circle cx="442" cy="152.3" r="5.5" fill="#005A64"/>
  <circle cx="78" cy="178" r="9" fill="#005A64"/>
  <text x="78" y="182" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">R</text>
  <circle cx="494" cy="178" r="9" fill="#005A64"/>
  <text x="494" y="182" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">P</text>
  <text x="286" y="70" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="middle">Climbing Image (TS ‡)</text>
  <rect x="574" y="10" width="232" height="230" rx="10" fill="#FFFFFF" stroke="#D5E6E8" stroke-width="1.6"/>
  <text x="690" y="34" font-size="13" font-weight="700" fill="#005A64" text-anchor="middle">How NEB Works</text>
  <circle cx="596" cy="66" r="5" fill="#FFFFFF" stroke="#8C1515" stroke-width="2"/>
  <text x="610" y="70" font-size="11.5" font-weight="700" fill="#8C1515">Initial linear guess</text>
  <text x="610" y="86" font-size="10.5" fill="#5B6B6D">Climbs over high peak</text>
  <line x1="590" y1="115" x2="602" y2="115" stroke="#B8860B" stroke-width="2.4"/>
  <text x="610" y="119" font-size="11.5" font-weight="700" fill="#B8860B">Perpendicular forces</text>
  <text x="610" y="135" font-size="10.5" fill="#5B6B6D">Slide chain off ridge</text>
  <circle cx="596" cy="166" r="5.5" fill="#005A64"/>
  <text x="610" y="170" font-size="11.5" font-weight="700" fill="#005A64">Converged NEB band</text>
  <text x="610" y="186" font-size="10.5" fill="#5B6B6D">Springs keep spacing</text>
  <circle cx="596" cy="214" r="6.5" fill="#B8860B"/>
  <text x="610" y="218" font-size="11.5" font-weight="700" fill="#B8860B">Climbing image = TS!</text>
</svg>

---

## Method 3: Verifying a True Transition State

Never trust a Transition State geometry until it passes **two mandatory checks**:

1. **The Frequency Test (Exactly 1 Imaginary Frequency):**
   - Compute vibrational frequencies at the TS. A minimum has **0** imaginary frequencies; a true TS has **exact 1** (printed as a negative number, e.g., `-450 cm⁻¹`).
   - Animate that one mode in your viewer: the atoms **must** rock directly along the bond being broken and formed!
2. **The IRC Check (Intrinsic Reaction Coordinate):**
   - Step gently downhill from the TS in **both** forward and backward directions.
   - Confirm the two downhill tracks genuinely land in your intended **Reactant** and **Product** valleys — not some surprise side reaction!

---

## Common TS Pitfalls (And How to Dodge Them)

Even experienced modelers hit snags on rugged landscapes — here is your field troubleshooting guide:

- **Zero imaginary frequencies:** Your optimizer slipped off the pass and fell into a nearby **valley**! Start closer to the ridge from a scan or NEB.
- **Two (or more) imaginary frequencies:** You landed on a higher-order **hilltop** (e.g., an extra rotating methyl group). Nudge slightly along the tiny unwanted mode and re-optimize.
- **Wrong IRC endpoints:** Your TS is real, but connects a *different* conformer or side reaction! Always run an IRC before publishing a barrier.
- **Missing environment:** A reaction in water or an enzyme can have a wildly different barrier than in gas-phase vacuum (our exact topic in **Class 14**!).

---

## Quick Check #3 (Pause & Think)

<div class="gold">

**Question:** You finish a Transition State optimization for an $\text{S}_\text{N}2$ reaction and run a vibrational frequency calculation. The output lists **two** imaginary frequencies: `-520 cm⁻¹` (along the $\text{Cl}\cdots\text{C}\cdots\text{Cl}$ stretch) and `-38 cm⁻¹` (a soft methyl twist).

1. Have you found a valid Transition State yet?
2. What should you do next?

</div>

- **Not yet!** A true first-order Transition State must have **exact 1** imaginary frequency — two means you are on a second-order saddle point.
- **Next step:** Displace the geometry slightly along the unwanted `-38 cm⁻¹` mode and re-run the TS optimization until only the `-520 cm⁻¹` reaction mode remains, then verify with an **IRC**!

---

## Mini Python Demo: Eyring Reaction Rate Calculator

Let's turn Eyring's equation into 16 lines of NumPy and watch barrier heights span **10 orders of magnitude** at $T = 300\text{ K}$:

```python
import numpy as np

T = 300.0                  # Room temperature (K)
kB_h = 2.08366e10 * T      # Attempt frequency kB*T/h (s^-1)
RT = 1.9872e-3 * T         # Thermal energy R*T (kcal/mol)

barriers = np.array([12.0, 18.0, 22.0, 26.0])
rates = kB_h * np.exp(-barriers / RT)
half_lives = np.log(2) / rates

def fmt_time(t):
    for unit, s in [("days", 86400), ("hours", 3600), ("min", 60), ("s", 1), ("ms", 1e-3), ("us", 1e-6)]:
        if t >= s: return f"{t/s:5.1f} {unit}"
    return f"{t*1e9:5.1f} ns"

print(f"T = {T:.0f} K  |  10x speed rule = {RT*np.log(10):.2f} kcal/mol")
for dG, k, t in zip(barriers, rates, half_lives):
    print(f"dG‡ = {dG:4.1f} kcal/mol  ->  k = {k:8.2e} s^-1  |  t_1/2 = {fmt_time(t)}")
```

---

## Verified Output: Every Single kcal/mol Counts!

Running that exact script produces:

```text
T = 300 K  |  10x speed rule = 1.37 kcal/mol
dG‡ = 12.0 kcal/mol  ->  k = 1.13e+04 s^-1  |  t_1/2 =  61.2 us
dG‡ = 18.0 kcal/mol  ->  k = 4.82e-01 s^-1  |  t_1/2 =   1.4 s
dG‡ = 22.0 kcal/mol  ->  k = 5.88e-04 s^-1  |  t_1/2 =  19.7 min
dG‡ = 26.0 kcal/mol  ->  k = 7.17e-07 s^-1  |  t_1/2 =  11.2 days
```

- **From $12$ to $26\text{ kcal/mol}$** (just $+14\text{ kcal/mol}$!), the reaction slows down from **microseconds** to **weeks** — a factor of over **$10^{10}$**!
- **Takeaway for modeling:** This is why chemists care so deeply about accurately capturing every hydrogen bond, solvent dipole, and enzyme charge around the Transition State!

---

## Key Takeaways & Bridge to Class 14

- **Transition States are mountain passes:** First-order saddle points — a maximum along **1** reaction coordinate, and a minimum along all other directions.
- **Thermodynamics ($\Delta E$) $\ne$ Kinetics ($\Delta E^\ddagger$):** Downhill reactions stay frozen if their barrier is high (diamond $\to$ graphite).
- **The "$1.4\text{ kcal/mol}$ Rule":** Every $1.36\text{ kcal/mol}$ at room temperature shifts speed by **$10\times$** — letting enzymes accelerate life by $10^7\times$!
- **Find & Verify:** Use **Relaxed Scans** or **NEB** to locate the pass, then always verify **1 imaginary frequency** + **IRC** downhill to both valleys!

> **Up next in Class 14:** Most real reactions happen inside 50,000-atom enzymes and liquid water — how do we combine quantum accuracy with classical speed using **QM/MM Partitioning & Embedding**?
