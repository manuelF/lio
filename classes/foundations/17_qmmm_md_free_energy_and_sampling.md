---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 17: QM/MM MD, Free Energy & Enhanced Sampling"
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

# Class 17
## QM/MM Foundations IV: Free Energy, QM/MM MD & Rare Events

**Foundations of Molecular Modeling** · Part IV: The Basis of QM/MM Methods

*From Frozen 0 K Snapshots to Living 300 K Enzymes, PMFs & Enhanced Sampling*

---

## Today's Roadmap: Bringing Enzymes to Life

In earlier classes we minimized geometries and traced static reaction paths on a single frozen landscape. Today we turn the heat up to **$300\text{ K}$**!

1. **0 K Energy vs. 300 K Free Energy ($\Delta G$):** Why thermal wiggling and roominess (entropy) can flip which state wins.
2. **The QM/MM Timescale Wall:** Why waiting for an enzyme reaction in unbiased QM/MM MD would take **thousands of years**.
3. **Three Enhanced Sampling Tricks:** Umbrella Sampling + WHAM, Steered MD, and Metadynamics — pure visual intuition!
4. **The Production AMBER + LIO Pipeline & Mini Python Lab:** How real papers compute $\Delta G^\ddagger$ and a 16-line NumPy demo.

---

<!-- _class: part -->

# Part 1
## 0 K Potential Energy vs. 300 K Free Energy ($\Delta G$)

*Why a single frozen protein snapshot never tells the whole chemical story.*

---

## The Frozen-Snapshot Trap

Suppose you take one X-ray crystal structure of an enzyme, optimize its geometry at $0\text{ K}$, and find a barrier of $\Delta E^\ddagger = 12.0\text{ kcal/mol}$.

What did that single frozen snapshot miss?

- **Thermal motion:** At $300\text{ K}$, thousands of water molecules and protein side chains are constantly jittering, colliding, and swapping hydrogen bonds.
- **Multiple conformations:** A single frozen water molecule stuck near the active site can shift a static barrier by **$5\text{–}10\text{ kcal/mol}$**!
- **Roominess (Entropy):** Real reactions happen in a bustling crowd at room temperature, not in an empty deep-freeze.

> **Golden Rule:** At $0\text{ K}$ molecules care only about **potential energy** ($\Delta E$). At $300\text{ K}$ they obey **free energy** ($\Delta G$)!

---

## Deep Narrow Canyon vs. Wide Roomy Valley

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="20" y="12" width="780" height="226" rx="10" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.5"/>
  <line x1="60" y1="215" x2="765" y2="215" stroke="#2E2D29" stroke-width="1.8"/>
  <line x1="60" y1="215" x2="60" y2="30" stroke="#2E2D29" stroke-width="1.8"/>
  <text x="38" y="42" font-size="13" font-weight="700" fill="#2E2D29" text-anchor="middle">E</text>
  <text x="748" y="232" font-size="12" fill="#5B6B6D" text-anchor="end">Molecular Shape / Coordinates</text>
  <line x1="165" y1="150" x2="610" y2="150" stroke="#B8860B" stroke-width="1.5" stroke-dasharray="6,4"/>
  <text x="620" y="154" font-size="12" font-weight="700" fill="#B8860B">300 K thermal wiggle (k_B T)</text>
  <polyline fill="none" stroke="#005A64" stroke-width="3.2" points="70.0,58.9 81.4,58.9 92.9,59.0 104.3,59.4 115.7,61.0 127.1,65.5 138.6,76.4 150.0,97.6 161.4,130.0 172.9,167.2 184.3,196.1 195.7,203.2 207.1,184.9 218.6,150.3 230.0,114.0 241.4,86.5 252.9,70.4 264.3,62.9 275.7,60.0 287.1,59.2 298.6,59.0 310.0,59.0 321.4,59.4 332.9,60.5 344.3,63.2 355.7,68.5 367.1,77.2 378.6,89.4 390.0,104.1 401.4,119.7 412.9,134.3 424.3,146.5 435.7,155.9 447.1,162.2 458.6,166.1 470.0,168.2 481.4,169.0 492.9,169.3 504.3,169.3 515.7,169.3 527.1,169.3 538.6,169.0 550.0,168.1 561.4,165.9 572.9,161.9 584.3,155.4 595.7,145.9 607.1,133.4 618.6,118.7 630.0,103.2 641.4,88.6 652.9,76.6 664.3,68.1 675.7,62.9 687.1,60.4 698.6,59.3 710.0,59.0 721.4,58.9 732.9,58.9 744.3,58.9"/>
  <circle cx="195" cy="192" r="5" fill="#8C1515"/>
  <circle cx="195" cy="176" r="5" fill="#8C1515" fill-opacity="0.65"/>
  <circle cx="445" cy="158" r="5" fill="#006B76"/>
  <circle cx="472" cy="160" r="5" fill="#006B76"/>
  <circle cx="500" cy="160" r="5" fill="#006B76"/>
  <circle cx="528" cy="160" r="5" fill="#006B76"/>
  <circle cx="556" cy="158" r="5" fill="#006B76"/>
  <circle cx="486" cy="144" r="5" fill="#006B76" fill-opacity="0.6"/>
  <circle cx="515" cy="144" r="5" fill="#006B76" fill-opacity="0.6"/>
  <circle cx="542" cy="145" r="5" fill="#006B76" fill-opacity="0.6"/>
  <rect x="85" y="20" width="215" height="32" rx="6" fill="#FDF4F4" stroke="#8C1515" stroke-width="1.3"/>
  <text x="192" y="40" font-size="12.5" font-weight="700" fill="#8C1515" text-anchor="middle">Deep, Cramped Canyon (Low S)</text>
  <rect x="385" y="20" width="265" height="32" rx="6" fill="#FFFFFF" stroke="#005A64" stroke-width="1.5"/>
  <text x="517" y="40" font-size="12.5" font-weight="700" fill="#005A64" text-anchor="middle">Wide, Roomy Valley (High S — Wins!)</text>
  <text x="195" y="232" font-size="12" font-weight="700" fill="#8C1515" text-anchor="middle">Lowest E at 0 K</text>
  <text x="510" y="196" font-size="12.5" font-weight="700" fill="#005A64" text-anchor="middle">Many microstates fit here!</text>
</svg>

- Even if the left canyon has a slightly **lower floor** at $0\text{ K}$, molecules spend far more time in the **wide right valley** at $300\text{ K}$ — there are simply way more places to wiggle!

---

## Free Energy ($\Delta G$) in Plain English

Nature balances two competing wishes at temperature $T$:

$$\Delta G = \Delta H - T\Delta S$$

- **$\Delta H$ (Enthalpy $\approx$ Average Potential Energy):** *"I want strong bonds, happy H-bonds, and low energy."*
- **$-T\Delta S$ (Entropy = Roominess / Freedom):** *"I want lots of wiggle room and flexible water/protein conformations!"*
- **At $T = 0\text{ K}$:** The $-T\Delta S$ term vanishes, so only the deepest floor wins.
- **At $T = 300\text{ K}$:** Roominess matters! That is why ice melts and why **rigidly locking** a flexible ligand costs free energy.

> **Mental Anchor:** Think of **$\Delta G$** as the *true score* of a chemical state after averaging over all thermal wiggling and solvent rearrangements.

---

## Collapsing 50,000 Coordinates onto ONE Coordinate ($\xi$)

A solvated enzyme has $\sim 50{,}000$ atoms $\implies 150{,}000$ coordinates! Nobody can visualize a $150{,}000$-dimensional mountain range.

Instead, we pick **one intuitive reaction coordinate** (or collective variable, **CV**) called $\xi$:

<div class="columns">
<div>

### Bond Breaking & Forming
$$\xi = d_{\text{break}} - d_{\text{form}}$$
- **Reactant:** breaking bond is short ($1.5\text{ Å}$), forming bond is long ($3.0\text{ Å}$) $\implies \xi = -1.5\text{ Å}$.
- **Product:** breaking bond is long ($3.0\text{ Å}$), forming bond is short ($1.5\text{ Å}$) $\implies \xi = +1.5\text{ Å}$.

</div>
<div>

### Other Everyday CVs ($\xi$)
- **Ligand unbinding:** Distance between drug and active-site center of mass.
- **Proton transfer:** $d(\text{O}_1\text{–H}) - d(\text{O}_2\text{–H})$.
- **Ring flip / loop opening:** A key backbone dihedral angle $\phi$.

</div>
</div>

---

## The Potential of Mean Force (PMF)

Once we choose $\xi$, we let all other $149{,}999$ coordinates wiggle freely at $300\text{ K}$ and ask: **how often does the system visit each value of $\xi$?**

$$F(\xi) = -k_B T \ln P(\xi)$$

- **$P(\xi)$:** The equilibrium probability of observing reaction coordinate $\xi$ at $300\text{ K}$.
- **$F(\xi)$ (the PMF):** The **free-energy profile** along $\xi$ — it automatically includes the thermal average and entropy of every water molecule and protein loop!
- **High probability $P(\xi)$** $\implies$ **deep free-energy valley** (stable reactant or product).
- **Tiny probability $P(\xi)$** $\implies$ **tall mountain pass** ($\Delta G^\ddagger$, the *real* barrier at $300\text{ K}$!).

> **Why "Mean Force"?** The negative slope $-dF/d\xi$ is literally the *average (mean) force* along $\xi$ after averaging over all wiggling solvent!

---

## Quick Check #1: Pause & Think!

<div class="gold">

**Test your free-energy intuition before moving on:**

1. Conformation **A** sits in a very steep, narrow canyon at $E_A = 0.0\text{ kcal/mol}$. Conformation **B** sits in a wide, flat valley at $E_B = +0.5\text{ kcal/mol}$. Which one can have the **higher population** at $300\text{ K}$, and why?
2. During a proton transfer $\text{O}_1\text{–H} \cdots \text{O}_2 \to \text{O}_1 \cdots \text{H–O}_2$ with $\xi = d(\text{O}_1\text{–H}) - d(\text{O}_2\text{–H})$, roughly what value of $\xi$ marks the **transition state** (proton halfway between both oxygens)?

</div>

**Take 10 seconds!**

- **1.** **Conformation B!** Its wider floor holds many more thermal microstates (larger entropy $S$), so $-T\Delta S$ can easily overcome a tiny $0.5\text{ kcal/mol}$ energy penalty!
- **2.** **$\xi \approx 0.0\text{ Å}$** — when the proton is equidistant from both oxygens, $d(\text{O}_1\text{–H}) \approx d(\text{O}_2\text{–H})$.

---

<!-- _class: part -->

# Part 2
## The QM/MM Timescale Wall

*Why even the fastest GPU on Earth cannot wait for an enzyme reaction by brute force.*

---

## Why MD Takes Tiny $0.5\text{–}1\text{ fs}$ Steps

Remember Velocity Verlet from Class 04? Your timestep $\Delta t$ must be **much smaller than the fastest wiggle** in the molecule, or the simulation explodes!

- **Fastest motion in biology:** Light hydrogen atoms stretching in $\text{O–H}$ and $\text{N–H}$ bonds vibrate back and forth once every **$\sim 10\text{ fs}$** ($10^{-14}\text{ s}$)!
- **Classical MM trick:** Freeze $\text{X–H}$ bond lengths with **SHAKE** so you can take $\Delta t = 2\text{ fs}$.
- **QM/MM reality:** If a hydrogen is *breaking or forming a bond* in the QM active site, you **cannot** freeze it! You must take **$\Delta t = 0.5\text{–}1.0\text{ fs}$**.

> **Scale check:** Just **$1\text{ nanosecond}$** ($10^{-9}\text{ s}$) already requires **$1{,}000{,}000\text{ to }2{,}000{,}000$ consecutive QM SCF steps!**

---

## The Brutal Speed Gap: Classical MM vs. DFT QM/MM

Every single MD step requires recomputing all atomic forces from scratch:

| Method (50,000-Atom Solvated Enzyme) | Typical Timestep | Cost per MD Step (Modern GPU) | Realistic Throughput per Day |
|---|---|---|---|
| **Pure Classical MM (AMBER)** | $2.0\text{ fs}$ (SHAKE) | $\sim 0.1\text{ ms}$ | **$100\text{–}500\text{ ns/day}$** |
| **Semiempirical QM/MM (DFTB/PM6)** | $1.0\text{ fs}$ | $\sim 5\text{–}20\text{ ms}$ | **$1\text{–}5\text{ ns/day}$** |
| **DFT QM/MM (PBE-D3 in LIO/AMBER)** | $0.5\text{–}1.0\text{ fs}$ | $\sim 100\text{–}500\text{ ms}$ | **$10\text{–}100\text{ ps/day}$** |
| **Hybrid DFT QM/MM (B3LYP-D3)** | $0.5\text{–}1.0\text{ fs}$ | $\sim 2\text{–}10\text{ s}$ | **$1\text{–}5\text{ ps/day}$** |

- Solving Kohn–Sham DFT every femtosecond is **~10,000× slower** than classical balls-and-springs — even with GPU acceleration!

---

## The Rare-Event Wall: Exponentially Worse Barriers!

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="95" y="182.6" width="665" height="29.4" fill="#F4F9F9"/>
  <rect x="95" y="34" width="665" height="148.6" fill="#FDF4F4" fill-opacity="0.45"/>
  <line x1="95" y1="212" x2="765" y2="212" stroke="#2E2D29" stroke-width="1.8"/>
  <line x1="95" y1="212" x2="95" y2="32" stroke="#2E2D29" stroke-width="1.8"/>
  <line x1="95" y1="201.1" x2="760" y2="201.1" stroke="#D5E6E8" stroke-width="1"/>
  <line x1="95" y1="168.5" x2="760" y2="168.5" stroke="#D5E6E8" stroke-width="1"/>
  <line x1="95" y1="135.9" x2="760" y2="135.9" stroke="#D5E6E8" stroke-width="1"/>
  <line x1="95" y1="103.2" x2="760" y2="103.2" stroke="#D5E6E8" stroke-width="1"/>
  <line x1="95" y1="70.6" x2="760" y2="70.6" stroke="#D5E6E8" stroke-width="1"/>
  <line x1="95" y1="38.0" x2="760" y2="38.0" stroke="#D5E6E8" stroke-width="1"/>
  <text x="86" y="205" font-size="11.5" fill="#2E2D29" text-anchor="end">1 ps</text>
  <text x="86" y="172" font-size="11.5" fill="#2E2D29" text-anchor="end">1 ns</text>
  <text x="86" y="140" font-size="11.5" fill="#2E2D29" text-anchor="end">1 us</text>
  <text x="86" y="107" font-size="11.5" fill="#2E2D29" text-anchor="end">1 ms</text>
  <text x="86" y="74" font-size="11.5" fill="#2E2D29" text-anchor="end">1 s</text>
  <text x="86" y="42" font-size="11.5" fill="#2E2D29" text-anchor="end">1000 s</text>
  <text x="95" y="229" font-size="11.5" fill="#2E2D29" text-anchor="middle">0</text>
  <text x="261" y="229" font-size="11.5" fill="#2E2D29" text-anchor="middle">5</text>
  <text x="427" y="229" font-size="11.5" fill="#2E2D29" text-anchor="middle">10</text>
  <text x="594" y="229" font-size="11.5" fill="#2E2D29" text-anchor="middle">15</text>
  <text x="760" y="229" font-size="11.5" fill="#2E2D29" text-anchor="middle">20</text>
  <text x="427" y="245" font-size="12.5" font-weight="700" fill="#2E2D29" text-anchor="middle">Free-Energy Barrier Height (kcal/mol) at 300 K</text>
  <line x1="95" y1="182.6" x2="760" y2="182.6" stroke="#005A64" stroke-width="2" stroke-dasharray="7,4"/>
  <text x="752" y="199" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="end">1 Day of GPU QM/MM MD (~50 ps) — Reachable Zone</text>
  <polyline fill="none" stroke="#8C1515" stroke-width="3.2" points="95.0,209.8 111.6,205.8 128.2,201.9 144.9,197.9 161.5,193.9 178.1,190.0 194.8,186.0 211.4,182.0 228.0,178.1 244.6,174.1 261.2,170.2 277.9,166.2 294.5,162.2 311.1,158.3 327.8,154.3 344.4,150.3 361.0,146.4 377.6,142.4 394.2,138.5 410.9,134.5 427.5,130.5 444.1,126.6 460.8,122.6 477.4,118.6 494.0,114.7 510.6,110.7 527.2,106.8 543.9,102.8 560.5,98.8 577.1,94.9 593.8,90.9 610.4,87.0 627.0,83.0 643.6,79.0 660.2,75.1 676.9,71.1 693.5,67.1 710.1,63.2 726.8,59.2 743.4,55.3 760.0,51.3"/>
  <circle cx="194.8" cy="186.0" r="5.5" fill="#005A64"/>
  <text x="195" y="174" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">3 kcal/mol (~25 ps)</text>
  <circle cx="361.0" cy="146.4" r="5.5" fill="#B8860B"/>
  <text x="355" y="132" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="end">8 kcal/mol (~0.1 us)</text>
  <circle cx="593.8" cy="90.9" r="6" fill="#8C1515"/>
  <rect x="408" y="54" width="235" height="28" rx="6" fill="#FFFFFF" stroke="#8C1515" stroke-width="1.3"/>
  <text x="525" y="72" font-size="12" font-weight="700" fill="#8C1515" text-anchor="middle">15 kcal/mol: ~14 ms (Enzyme!)</text>
  <circle cx="760.0" cy="51.3" r="5.5" fill="#8C1515"/>
  <text x="748" y="42" font-size="11.5" font-weight="700" fill="#8C1515" text-anchor="end">20 kcal/mol (~1 min)</text>
</svg>

- Every extra **$1.4\text{ kcal/mol}$** of barrier slows a reaction down by **$\mathbf{10\times}$** at $300\text{ K}$!

---

## Why Brute-Force Waiting Never Works

Let's do the back-of-the-envelope calculation for a typical enzyme reaction ($\Delta G^\ddagger = 15\text{ kcal/mol}$):

- **Average waiting time for ONE reactive crossing:** $\sim 14\text{ milliseconds}$ ($1.4 \times 10^{10}\text{ ps}$).
- **Your GPU QM/MM MD speed:** $\sim 50\text{ ps/day}$.
- **How long to wait for a SINGLE reaction event?**
  - $1.4 \times 10^{10}\text{ ps} \div 50\text{ ps/day} \approx 2.8 \times 10^{8}\text{ days} \approx$ **750,000 years!**

<div class="warn">

**The Rare-Event Paradox:** A reaction crossing itself lasts only **~50 femtoseconds**, yet the molecule spends **99.999999999% of its life** peacefully vibrating in the reactant valley waiting for a lucky thermal kick!

</div>

We don't need a million-year computer — we need **Enhanced Sampling**!

---

<!-- _class: part -->

# Part 3
## Three Ingenious Enhanced Sampling Tricks

*How to map a mountain pass without waiting 750,000 years!*

---

## Trick 1: Umbrella Sampling (Harmonic "Hammocks")

If the molecule refuses to visit the top of the mountain pass on its own, **gently pin it there with a soft virtual spring!**

$$V_i(\xi) = \frac{1}{2}\,k\,(\xi - \xi_i)^2$$

- Choose **15–30 evenly spaced anchor points** $\xi_1, \xi_2, \dots, \xi_N$ stretching from Reactant $\to$ Transition State $\to$ Product.
- In window $i$, run a short ($10\text{–}20\text{ ps}$) QM/MM MD simulation while the quadratic spring $V_i(\xi)$ acts like a cozy **hammock** holding $\xi$ near $\xi_i$.
- **Bonus:** All 20 windows are completely independent — run all 20 **in parallel** on 20 GPUs at once!

> **Crucial detail:** Neighboring hammocks must **overlap** so you know how their relative heights connect.

---

## Umbrella Sampling + WHAM in One Picture

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="35" y="14" width="750" height="226" rx="10" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.5"/>
  <line x1="70" y1="218" x2="760" y2="218" stroke="#2E2D29" stroke-width="1.6"/>
  <line x1="70" y1="218" x2="70" y2="26" stroke="#2E2D29" stroke-width="1.6"/>
  <text x="52" y="88" font-size="12" font-weight="700" fill="#005A64" text-anchor="middle">PMF</text>
  <text x="52" y="103" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">F(xi)</text>
  <text x="52" y="192" font-size="11" fill="#5B6B6D" text-anchor="middle">Hist.</text>
  <text x="415" y="236" font-size="12" font-weight="700" fill="#2E2D29" text-anchor="middle">Reaction Coordinate (xi)</text>
  <polyline fill="none" stroke="#005A64" stroke-width="3.2" points="90.0,65.7 104.4,89.1 118.8,107.3 133.1,121.0 147.5,130.5 161.9,136.6 176.3,139.6 190.7,140.0 205.1,138.3 219.4,134.9 233.8,130.1 248.2,124.3 262.6,117.9 277.0,111.1 291.3,104.2 305.7,97.4 320.1,91.0 334.5,85.1 348.9,80.0 363.3,75.6 377.6,72.2 392.0,69.9 406.4,68.6 420.8,68.3 435.2,69.2 449.6,71.1 463.9,73.9 478.3,77.7 492.7,82.2 507.1,87.4 521.5,93.0 535.8,98.9 550.2,104.8 564.6,110.4 579.0,115.6 593.4,119.9 607.8,123.0 622.1,124.6 636.5,124.3 650.9,121.7 665.3,116.2 679.7,107.5 694.0,94.9 708.4,78.1 722.8,56.3"/>
  <polyline fill="none" stroke="#B8860B" stroke-width="2.2" stroke-dasharray="5,3" points="310.7,42.0 319.0,47.8 327.2,53.0 335.5,57.8 343.8,62.0 352.1,65.8 360.3,69.0 368.6,71.8 376.9,74.0 385.2,75.8 393.4,77.0 401.7,77.8 410.0,78.0 418.3,77.8 426.6,77.0 434.8,75.8 443.1,74.0 451.4,71.8 459.7,69.0 467.9,65.8 476.2,62.0 484.5,57.8 492.8,53.0 501.0,47.8 509.3,42.0"/>
  <text x="410" y="34" font-size="12" font-weight="700" fill="#B8860B" text-anchor="middle">Harmonic Hammock V_3(xi) pins molecule at pass!</text>
  <line x1="189.3" y1="142" x2="189.3" y2="164" stroke="#005A64" stroke-width="1.2" stroke-dasharray="3,3"/>
  <line x1="299.7" y1="100" x2="299.7" y2="164" stroke="#006B76" stroke-width="1.2" stroke-dasharray="3,3"/>
  <line x1="410.0" y1="70" x2="410.0" y2="164" stroke="#B8860B" stroke-width="1.2" stroke-dasharray="3,3"/>
  <line x1="520.3" y1="94" x2="520.3" y2="164" stroke="#8C1515" stroke-width="1.2" stroke-dasharray="3,3"/>
  <line x1="630.7" y1="126" x2="630.7" y2="164" stroke="#005A64" stroke-width="1.2" stroke-dasharray="3,3"/>
  <polygon fill="#005A64" fill-opacity="0.22" stroke="#005A64" stroke-width="1.8" points="67.9,218.0 67.9,216.8 75.1,216.1 82.2,215.2 89.4,213.8 96.5,212.1 103.6,209.8 110.8,206.9 117.9,203.4 125.1,199.3 132.2,194.6 139.3,189.6 146.5,184.3 153.6,179.1 160.8,174.2 167.9,170.0 175.0,166.8 182.2,164.7 189.3,164.0 196.5,164.7 203.6,166.8 210.7,170.0 217.9,174.2 225.0,179.1 232.2,184.3 239.3,189.6 246.4,194.6 253.6,199.3 260.7,203.4 267.8,206.9 275.0,209.8 282.1,212.1 289.3,213.8 296.4,215.2 303.5,216.1 310.7,216.8 310.7,218.0"/>
  <polygon fill="#006B76" fill-opacity="0.22" stroke="#006B76" stroke-width="1.8" points="178.3,218.0 178.3,216.8 185.4,216.1 192.6,215.2 199.7,213.8 206.8,212.1 214.0,209.8 221.1,206.9 228.3,203.4 235.4,199.3 242.5,194.6 249.7,189.6 256.8,184.3 264.0,179.1 271.1,174.2 278.2,170.0 285.4,166.8 292.5,164.7 299.7,164.0 306.8,164.7 313.9,166.8 321.1,170.0 328.2,174.2 335.4,179.1 342.5,184.3 349.6,189.6 356.8,194.6 363.9,199.3 371.1,203.4 378.2,206.9 385.3,209.8 392.5,212.1 399.6,213.8 406.8,215.2 413.9,216.1 421.0,216.8 421.0,218.0"/>
  <polygon fill="#B8860B" fill-opacity="0.24" stroke="#B8860B" stroke-width="1.8" points="288.6,218.0 288.6,216.8 295.8,216.1 302.9,215.2 310.0,213.8 317.2,212.1 324.3,209.8 331.5,206.9 338.6,203.4 345.7,199.3 352.9,194.6 360.0,189.6 367.2,184.3 374.3,179.1 381.4,174.2 388.6,170.0 395.7,166.8 402.9,164.7 410.0,164.0 417.1,164.7 424.3,166.8 431.4,170.0 438.6,174.2 445.7,179.1 452.8,184.3 460.0,189.6 467.1,194.6 474.3,199.3 481.4,203.4 488.5,206.9 495.7,209.8 502.8,212.1 510.0,213.8 517.1,215.2 524.2,216.1 531.4,216.8 531.4,218.0"/>
  <polygon fill="#8C1515" fill-opacity="0.20" stroke="#8C1515" stroke-width="1.8" points="399.0,218.0 399.0,216.8 406.1,216.1 413.2,215.2 420.4,213.8 427.5,212.1 434.7,209.8 441.8,206.9 448.9,203.4 456.1,199.3 463.2,194.6 470.4,189.6 477.5,184.3 484.6,179.1 491.8,174.2 498.9,170.0 506.1,166.8 513.2,164.7 520.3,164.0 527.5,164.7 534.6,166.8 541.8,170.0 548.9,174.2 556.0,179.1 563.2,184.3 570.3,189.6 577.5,194.6 584.6,199.3 591.7,203.4 598.9,206.9 606.0,209.8 613.2,212.1 620.3,213.8 627.4,215.2 634.6,216.1 641.7,216.8 641.7,218.0"/>
  <polygon fill="#005A64" fill-opacity="0.22" stroke="#005A64" stroke-width="1.8" points="509.3,218.0 509.3,216.8 516.5,216.1 523.6,215.2 530.7,213.8 537.9,212.1 545.0,209.8 552.2,206.9 559.3,203.4 566.4,199.3 573.6,194.6 580.7,189.6 587.8,184.3 595.0,179.1 602.1,174.2 609.3,170.0 616.4,166.8 623.5,164.7 630.7,164.0 637.8,164.7 645.0,166.8 652.1,170.0 659.2,174.2 666.4,179.1 673.5,184.3 680.7,189.6 687.8,194.6 694.9,199.3 702.1,203.4 709.2,206.9 716.4,209.8 723.5,212.1 730.6,213.8 737.8,215.2 744.9,216.1 752.1,216.8 752.1,218.0"/>
  <text x="189" y="196" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">W1</text>
  <text x="300" y="196" font-size="11.5" font-weight="700" fill="#006B76" text-anchor="middle">W2</text>
  <text x="410" y="196" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="middle">W3</text>
  <text x="520" y="196" font-size="11.5" font-weight="700" fill="#8C1515" text-anchor="middle">W4</text>
  <text x="631" y="196" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">W5</text>
  <text x="189" y="128" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">Reactant</text>
  <text x="631" y="112" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">Product</text>
</svg>

- **WHAM** (*Weighted Histogram Analysis Method*): Mathematically **subtracts** each known spring $V_i(\xi)$ and stitches the overlapping histograms into one smooth, unbiased PMF $F(\xi)$!

---

## Trick 2: Steered MD (SMD) — Pulling with a Virtual Spring

What if you don't even know the reaction pathway yet, or want to pull a drug out of a binding pocket?

- Attach a virtual spring whose anchor **moves smoothly at constant speed** $v$: $\xi_0(t) = \xi_{\text{init}} + v t$.
- Just like **atomic-force microscopy (AFM)** or optical tweezers, measure the pulling force $f(t)$ and total work $W$ done as the bond stretches or ligand exits!
- **Jarzynski's magic:** Repeating many gentle pulls lets you recover $\Delta G$ from the non-equilibrium work $W$.

<div class="warn">

**Watch out for pulling too fast!** Yank a ligand out in $10\text{ ps}$ and you drag surrounding protein loops violently — producing huge frictional work that overestimates $\Delta G$. Always pull gently, or use SMD just to generate clean **starting frames for Umbrella Sampling**!

</div>

---

## Trick 3: Metadynamics — Filling the Valley with Sand!

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrMeta" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#005A64"/>
    </marker>
  </defs>
  <rect x="25" y="14" width="372" height="224" rx="10" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.5"/>
  <text x="211" y="34" font-size="13" font-weight="700" fill="#005A64" text-anchor="middle">1. Pour Gaussian Sand Until Basin Overflows</text>
  <polygon fill="#B8860B" fill-opacity="0.18" stroke="#B8860B" stroke-width="1.2" points="55.6,104.4 64.1,131.4 72.5,151.2 81.0,164.6 89.4,172.5 97.9,175.9 106.3,175.5 114.7,172.1 123.2,166.4 131.6,159.1 140.1,150.6 148.5,141.7 157.0,132.7 165.4,124.1 173.9,116.2 182.3,109.4 190.8,103.9 199.2,99.9 202.0,98.9 193.6,96.7 185.1,95.6 176.7,98.3 168.2,98.1 159.8,95.5 151.3,96.9 142.9,98.8 134.5,96.5 126.0,95.7 117.6,98.4 109.1,97.9 100.7,95.4 92.2,97.1 83.8,98.8 75.3,96.3 66.9,95.8 58.4,98.5"/>
  <polygon fill="#B8860B" fill-opacity="0.28" stroke="#B8860B" stroke-width="1.2" points="64.1,131.4 72.5,151.2 81.0,164.6 89.4,172.5 97.9,175.9 106.3,175.5 114.7,172.1 123.2,166.4 131.6,159.1 140.1,150.6 148.5,141.7 157.0,132.7 159.8,127.8 151.3,124.4 142.9,127.3 134.5,125.3 126.0,126.2 117.6,126.5 109.1,125.0 100.7,127.5 92.2,124.3 83.8,127.8 75.3,124.6 66.9,127.1"/>
  <polygon fill="#B8860B" fill-opacity="0.40" stroke="#B8860B" stroke-width="1.2" points="75.3,156.3 83.8,167.8 92.2,174.1 100.7,176.1 109.1,174.6 117.6,170.4 126.0,164.1 134.5,156.3 134.5,154.1 126.0,152.0 117.6,150.8 109.1,153.5 100.7,153.5 92.2,150.8 83.8,152.0 75.3,154.1"/>
  <polyline fill="none" stroke="#005A64" stroke-width="3" points="50.0,81.7 58.4,114.3 66.9,138.8 75.3,156.3 83.8,167.8 92.2,174.1 100.7,176.1 109.1,174.6 117.6,170.4 126.0,164.1 134.5,156.3 142.9,147.7 151.3,138.7 159.8,129.8 168.2,121.4 176.7,113.8 185.1,107.4 193.6,102.4 202.0,98.9 210.5,97.2 218.9,97.2 227.4,99.0 235.8,102.6 244.2,107.9 252.7,114.6 261.1,122.7 269.6,131.8 278.0,141.7 286.5,152.0 294.9,162.2 303.4,171.8 311.8,180.4 320.3,187.4 328.7,192.0 337.1,193.7 345.6,191.6 354.0,184.9 362.5,172.7 370.9,154.3 379.4,128.4"/>
  <circle cx="212" cy="87" r="6.5" fill="#8C1515"/>
  <path d="M 222 87 Q 252 86 276 112" fill="none" stroke="#8C1515" stroke-width="2" stroke-dasharray="4,3"/>
  <text x="128" y="84" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="middle">Gaussian sand</text>
  <text x="295" y="92" font-size="11.5" font-weight="700" fill="#8C1515" text-anchor="middle">Spills over!</text>
  <text x="211" y="222" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Each visit drops a tiny repulsive Gaussian hill</text>
  <line x1="402" y1="126" x2="424" y2="126" stroke="#005A64" stroke-width="2.5" marker-end="url(#arrMeta)"/>
  <rect x="430" y="14" width="368" height="224" rx="10" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.5"/>
  <text x="614" y="34" font-size="13" font-weight="700" fill="#005A64" text-anchor="middle">2. Invert Total Sand = Exact PMF!</text>
  <line x1="448" y1="130" x2="778" y2="130" stroke="#5B6B6D" stroke-width="1.2" stroke-dasharray="5,4"/>
  <polyline fill="none" stroke="#B8860B" stroke-width="2.8" points="445.0,125.0 453.5,115.0 462.0,97.2 470.4,84.3 478.9,75.7 487.4,70.6 495.9,68.6 504.4,69.0 512.8,71.4 521.3,75.2 529.8,80.1 538.3,85.6 546.8,91.4 555.3,97.2 563.7,102.7 572.2,107.6 580.7,111.8 589.2,115.0 597.7,117.3 606.1,118.3 614.6,118.2 623.1,116.9 631.6,114.5 640.1,110.9 648.5,106.4 657.0,101.0 665.5,94.9 674.0,88.5 682.5,81.8 690.9,75.3 699.4,69.2 707.9,64.0 716.4,60.0 724.9,57.7 733.4,57.7 741.8,60.3 750.3,66.3 758.8,76.2 767.3,90.6 775.8,110.2"/>
  <polyline fill="none" stroke="#005A64" stroke-width="3" points="445.0,135.0 453.5,145.0 462.0,162.8 470.4,175.7 478.9,184.3 487.4,189.4 495.9,191.4 504.4,191.0 512.8,188.6 521.3,184.8 529.8,179.9 538.3,174.4 546.8,168.6 555.3,162.8 563.7,157.3 572.2,152.4 580.7,148.2 589.2,145.0 597.7,142.7 606.1,141.7 614.6,141.8 623.1,143.1 631.6,145.5 640.1,149.1 648.5,153.6 657.0,159.0 665.5,165.1 674.0,171.5 682.5,178.2 690.9,184.7 699.4,190.8 707.9,196.0 716.4,200.0 724.9,202.3 733.4,202.3 741.8,199.7 750.3,193.7 758.8,183.8 767.3,169.4 775.8,149.8"/>
  <text x="614" y="53" font-size="12" font-weight="700" fill="#B8860B" text-anchor="middle">Total Sand Pile: V_bias(xi)</text>
  <text x="614" y="222" font-size="12" font-weight="700" fill="#005A64" text-anchor="middle">Recovered PMF: F(xi) = -V_bias(xi)</text>
</svg>

- **Beautiful idea:** Drop tiny Gaussian sand piles wherever the molecule lingers — it gets bored, climbs out of the valley, and the **mold of all the sand** IS the exact free-energy surface!

---

## Comparing the Three Enhanced Sampling Tricks

| Method | Analogy | Biggest Strength | Watch-Out! |
|---|---|---|---|
| **Umbrella Sampling + WHAM** | Overlapping hammocks across a pass | **Embarrassingly parallel** (run 20 windows at once!) & rock-solid error bars | You must pick a good $\xi$ upfront & ensure smooth window overlap |
| **Steered MD (SMD)** | Towing with a moving spring / AFM | Fast exploratory paths for unbinding or bond cleavage | Pulling too fast creates frictional **hysteresis** (inflated barriers) |
| **Metadynamics** | Filling valleys with Gaussian sand | Discovers unexpected valleys & works nicely in **2D** ($\xi_1, \xi_2$) | Sand hills too tall/frequent can push the molecule into crazy high-energy states |

> **Pro Tip:** In real enzyme QM/MM projects, **Umbrella Sampling + WHAM** is the #1 workhorse because running 20 short parallel windows fits GPU clusters perfectly!

---

## Quick Check #2: Pause & Think!

<div class="gold">

**Spot the sampling bug in these two real-world scenarios:**

1. You run 15 Umbrella Sampling windows along a C–O bond distance from $1.4\text{ Å}$ to $3.0\text{ Å}$. When you plot the histograms, Window 7 peaks at $2.0\text{ Å}$ and Window 8 peaks at $2.4\text{ Å}$ with **zero overlap** between them. Can WHAM give you a trustworthy barrier height $\Delta G^\ddagger$?
2. In Metadynamics, you drop giant Gaussian hills of height **$5\text{ kcal/mol}$** every $10\text{ fs}$. What goes wrong with the resulting free-energy profile?

</div>

**Think for 10 seconds!**

- **1.** **No!** Without overlap between Window 7 and Window 8, WHAM has no bridge to align their vertical offsets — fix it by inserting an extra window at $2.2\text{ Å}$ (or softening $k$ slightly).
- **2.** Giant, rapid hills make the bias **coarse and choppy** (missing fine barrier details) and can slam the molecule into unnatural bond-breaking regions! Small, gentle hills (or *Well-Tempered Metadynamics*) converge smoothly.

---

<!-- _class: part -->

# Part 4
## The Production QM/MM MD Pipeline & Python Lab

*How real AMBER + LIO simulations compute enzyme free-energy barriers from start to finish.*

---

## The Standard Production QM/MM Pipeline (AMBER + LIO)

Never jump straight into QM/MM from a raw crystal structure! Follow this 4-stage workflow:

1. **Prepare & Protonate:** Take the X-ray/cryo-EM structure, set **pH 7 protonation states** (especially His, Asp, Glu!), add a water box ($10\text{–}12\text{ Å}$ buffer), and neutralize with $\text{Na}^+/\text{Cl}^-$ ions.
2. **Equilibrate with Fast Classical MM (50–100 ns):** Run pure AMBER MD so protein loops, water networks, and salt bridges relax completely — cheap and fast!
3. **Switch On QM/MM (LIO) & Gently Warm Up (2–5 ps):** Turn on DFT (`PBE-D3`) for the active site, keep $\Delta t = 0.5\text{–}1.0\text{ fs}$, and let QM bonds relax smoothly to their true quantum lengths.
4. **Run Umbrella Sampling (e.g., 20 Windows × 10–20 ps):** Use SMD or a static reaction path to seed 20 windows across $\xi$, collect $\xi(t)$ histograms, and run **WHAM** to extract $\Delta G^\ddagger$!

> **Why Stage 2 matters:** A $10\text{ ps}$ QM/MM run cannot fix a misfolded protein loop — let $100\text{ ns}$ of fast MM do the heavy conformational relaxing first!

---

## Three Sanity Checks Before Trusting Any PMF

Before you put a free-energy barrier $\Delta G^\ddagger$ into a paper or thesis, always run these three checks:

- **1. Histogram Overlap Check:** Plot all window histograms $P_i(\xi)$ together — every neighboring pair should overlap cleanly (like our SVG on Slide 17!).
- **2. Time-Convergence Check:** Compute the PMF using the first $5\text{ ps}$ vs. $10\text{ ps}$ vs. $20\text{ ps}$ of each window. If $\Delta G^\ddagger$ is still drifting by $> 1\text{ kcal/mol}$, keep sampling!
- **3. Forward vs. Backward Check:** Compare a PMF seeded from Reactant $\to$ Product against one seeded from Product $\to$ Reactant. Large gaps (**hysteresis**) mean a slow solvent or protein motion was left out of $\xi$!

> **Bonus realism check:** Remember that **$1.4\text{ kcal/mol} \approx 10\times$ change in rate** — getting $\Delta G^\ddagger$ within $\pm 1\text{–}2\text{ kcal/mol}$ of experiment is a major triumph!

---

## Mini Python/NumPy Demo: Sampling the Unreachable Barrier!

Let's see the **magic of an umbrella hammock** in 16 lines of pure NumPy on a $10\text{ kcal/mol}$ double well:

<div class="columns">
<div>

```python
import numpy as np

kT = 0.596  # kcal/mol at 300 K
xi = np.linspace(-1.5, 1.5, 301)
dxi = xi[1] - xi[0]
F_free = 10.0 * (xi**2 - 1.0)**2

P_raw = np.exp(-F_free / kT)
P_free = P_raw / (P_raw.sum() * dxi)

V_umb = 0.5 * 45.0 * xi**2  # hammock
F_bias = F_free + V_umb
P_b = np.exp(-(F_bias - F_bias.min()) / kT)
P_bias = P_b / (P_b.sum() * dxi)

m = len(xi) // 2
print(f"Unbiased P(0) = {P_free[m]:.2e}")
print(f"Umbrella P(0) = {P_bias[m]:.2f}")
print(f"Boost at pass = {P_bias[m]/P_free[m]:.1e}x")
```

</div>
<div>

**Verified Output:**

```text
Unbiased P(0) = 1.18e-07
Umbrella P(0) = 1.49
Boost at pass = 1.3e+07x
```

> One simple harmonic spring turns a **1-in-10-million** rare mountain pass into the *most visited spot* in the window!

</div>
</div>

---

## Quick Check #3: Reading Your Python Output!

<div class="gold">

**Look closely at that verified Python output:**

1. In the unbiased simulation, $P(0) = 1.18 \times 10^{-7}$ — even with a modest $10\text{ kcal/mol}$ barrier, the pass is visited only ~1 time in 10 million! Why did adding `V_umb = 0.5 * 45.0 * xi**2` boost sampling at the top of the pass by **$1.3 \times 10^{7}\times$**?
2. After running MD on `F_bias`, how do you recover the true unbiased curve `F_free` from your biased simulation histogram `P_bias`?

</div>

**Take 10 seconds!**

- **1.** Because `V_umb` adds strong upward curvature ($+45$) that overwhelms the barrier's downward curvature ($-40$), turning the mountain pass into a comfortable **local valley** right at $\xi = 0$!
- **2.** Compute $-k_B T \ln P_{\text{bias}}(\xi)$ and **subtract the known bias** $V_{\text{umb}}(\xi)$ (plus a constant offset) — that exact subtraction is the heart of **WHAM**!

---

## Class 17 Takeaways & Preview of the Finale!

### What You Mastered Today
- **Free Energy ($\Delta G = \Delta H - T\Delta S$):** Roomy valleys beat cramped canyons at $300\text{ K}$, and the **PMF** $F(\xi) = -k_B T \ln P(\xi)$ captures solvent & entropy automatically.
- **The Timescale Wall:** $0.5\text{–}1\text{ fs}$ steps + DFT cost = $10\text{–}100\text{ ps/day}$, making $15\text{ kcal/mol}$ reactions impossible by brute force.
- **Enhanced Sampling:** **Umbrella Sampling + WHAM**, **Steered MD**, and **Metadynamics** map rare barriers cleanly inside a 4-stage **AMBER + LIO** pipeline!

### Coming Up Next — Class 18 (Grand Finale!):
- **Light, Excited States & Photochemistry:** Why leaves are green, why fireflies glow, how **TD-DFT** predicts color, your **QM/MM Design Checklist**, and your **Grand Graduation** into `classes/intro/`!
