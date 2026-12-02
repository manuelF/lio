---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 02: Molecular Mechanics & Force Fields"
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

# Class 02
## Molecular Mechanics & Force Fields

**Foundations of Molecular Modeling**

*Modeling 100,000 atoms as billiard balls, springs, hinges & tiny magnets — and discovering where the shortcut breaks*

---

## The 100,000-Atom Problem

Suppose you want to simulate a single human protein floating in a box of water:
- **Atoms:** ~100,000 atoms (protein + ~30,000 water molecules).
- **Electrons:** ~400,000 buzzing electrons!

Solving quantum mechanics for 400,000 electrons takes longer than the **age of the universe** on today's supercomputers.

> **The Molecular Mechanics (MM) shortcut:** Delete the electrons explicitly! Approximate the energy landscape $E(\mathbf{R})$ with simple, fast mechanical formulas built from balls, springs, and point charges.

---

## The Core Idea: Billiard Balls, Springs & Magnets

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="10" width="355" height="230" rx="10" fill="#F9FCFC" stroke="#D9E8EA" stroke-width="1.5"/>
  <text x="187" y="38" text-anchor="middle" fill="#005A64" font-size="16" font-weight="700">Reality: Quantum Molecule</text>
  <ellipse cx="187" cy="128" rx="115" ry="72" fill="#005A64" fill-opacity="0.16" stroke="#005A64" stroke-dasharray="5,4" stroke-width="1.5"/>
  <circle cx="187" cy="98" r="14" fill="#8C1515"/>
  <circle cx="122" cy="156" r="10" fill="#B8860B"/>
  <circle cx="252" cy="156" r="10" fill="#B8860B"/>
  <text x="187" y="103" text-anchor="middle" fill="#FFFFFF" font-size="12" font-weight="700">O</text>
  <text x="122" y="160" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="700">H</text>
  <text x="252" y="160" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="700">H</text>
  <text x="187" y="220" text-anchor="middle" fill="#5C6F72" font-size="13">10 electrons + 3 nuclei (slow to solve)</text>
  <line x1="378" y1="125" x2="438" y2="125" stroke="#B8860B" stroke-width="4"/>
  <polygon points="444,125 432,117 432,133" fill="#B8860B"/>
  <text x="410" y="108" text-anchor="middle" fill="#B8860B" font-size="13" font-weight="700">MM</text>
  <rect x="455" y="10" width="355" height="230" rx="10" fill="#F9FCFC" stroke="#D9E8EA" stroke-width="1.5"/>
  <text x="632" y="38" text-anchor="middle" fill="#005A64" font-size="16" font-weight="700">Force Field: Balls &amp; Springs</text>
  <polyline fill="none" stroke="#2E2D29" stroke-width="3" points="632,96 616,105 621,116 602,122 607,133 588,139 593,150 568,158"/>
  <polyline fill="none" stroke="#2E2D29" stroke-width="3" points="632,96 648,105 643,116 662,122 657,133 676,139 671,150 696,158"/>
  <path d="M 604 128 A 38 38 0 0 0 660 128" fill="none" stroke="#8C1515" stroke-width="2.5" stroke-dasharray="4,2"/>
  <circle cx="632" cy="96" r="21" fill="#005A64"/>
  <circle cx="568" cy="158" r="16" fill="#B8860B"/>
  <circle cx="696" cy="158" r="16" fill="#B8860B"/>
  <text x="632" y="101" text-anchor="middle" fill="#FFFFFF" font-size="13" font-weight="700">-0.83</text>
  <text x="568" y="163" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="700">+0.42</text>
  <text x="696" y="163" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="700">+0.42</text>
  <text x="632" y="152" text-anchor="middle" fill="#8C1515" font-size="13" font-weight="700">hinge θ0</text>
  <text x="632" y="220" text-anchor="middle" fill="#5C6F72" font-size="13">Fixed charges + springs (microseconds!)</text>
</svg>

- This collection of formulas plus fitted stiffness/size numbers is called a **Force Field**.

---

## 70 Years of Force Fields in One Slide

Molecular Mechanics was built step by step by chemists who wanted practical answers:

- **1946 — Frank Westheimer:** First hand-calculated "steric hindrance" using simple spring equations on a mechanical calculator!
- **1960s–70s — Norman Allinger & Shneior Lifson:** Built systematic organic force fields (`MM2`) and consistent protein energy rules.
- **1980s — Martin Karplus (`CHARMM`) & Peter Kollman (`AMBER`):** Created the legendary biomolecular force fields still powering drug discovery and **LIO's** MM partner!
- **2013 — Nobel Prize in Chemistry:** Awarded to **Karplus, Levitt, and Warshel** for multiscale molecular modeling (MM + QM/MM).

---

## The Master Recipe: Just 5 Intuitive Energy Terms

An AMBER-style force field adds up **five simple physical pieces**:

| Group | Term | Everyday Analogy | Depends On |
|---|---|---|---|
| **Bonded** | 1. Bond Stretching | Metal coil spring | 2 bonded atoms ($r$) |
| **Bonded** | 2. Angle Bending | Door hinge with spring | 3 bonded atoms ($\theta$) |
| **Bonded** | 3. Dihedral Twisting | Propeller with bumpy bearings | 4-atom chain ($\phi$) |
| **Non-Bonded** | 4. Van der Waals (LJ) | Personal space + gentle Velcro | Any distant pair ($r_{ij}$) |
| **Non-Bonded** | 5. Electrostatics | Tiny positive/negative magnets | Any distant pair ($r_{ij}$) |

> Let's meet each of the 5 terms one by one — no giant scary equations!

---

<!-- _class: part -->

# Part 1: The Bonded Terms
## Springs, Hinges & Propellers

*How a force field keeps a molecule's skeleton in shape*

---

## Term 1 — Bond Stretching (Hooke's Law Spring)

Every chemical bond acts like a stiff metal spring with a preferred rest length $r_0$:

$$E_{\text{bond}}(r) = k_b (r - r_0)^2$$

- **$r_0$ (Equilibrium length):** The comfortable length where $E_{\text{bond}} = 0$.
- **$k_b$ (Stiffness):** How hard the bond fights back if you stretch or squish it.
- **Real AMBER numbers:**
  - `C–C` single bond: $r_0 = 1.53\text{ Å}$, $k_b = 310\text{ kcal/(mol}\cdot\text{Å}^2)$
  - `O–H` bond in water: $r_0 = 0.96\text{ Å}$, $k_b = 450\text{ kcal/(mol}\cdot\text{Å}^2)$

> Stretching an `O–H` bond by just **$0.1\text{ Å}$** costs $450 \times (0.1)^2 = \mathbf{4.5\text{ kcal/mol}}$ ($\approx 7.5\,k_B T$)! Bonds barely stretch at room temperature.

---

## Term 2 — Angle Bending (The Hinge Spring)

Three connected atoms `A–B–C` act like a spring-loaded door hinge with a favorite angle $\theta_0$:

$$E_{\text{angle}}(\theta) = k_\theta (\theta - \theta_0)^2$$

- **$\theta_0$ (Equilibrium angle):**
  - Water (`H–O–H`): $\theta_0 = 104.5^\circ$
  - Methane (`H–C–H`): $\theta_0 = 109.5^\circ$ (tetrahedron)
  - Benzene (`C–C–C`): $\theta_0 = 120.0^\circ$ (flat hexagon)
- **Stiffness $k_\theta$:** Usually **$5\text{–}10\times$ softer** than bond stretching!

> Because angles are softer than bonds, molecules **bend** much more easily than they **stretch**.

---

## Term 3 — Dihedral Twisting (The Propeller)

Look down a single bond (`C–C` in ethane, $\text{H}_3\text{C–CH}_3$): the two ends can **rotate** around the bond axis by a dihedral angle $\phi$:

$$E_{\text{dih}}(\phi) = \frac{V_n}{2}\bigl[1 + \cos(n\phi - \gamma)\bigr]$$

- **Why a cosine wave?** Rotating by $360^\circ$ brings you right back to the exact same shape!
- **Periodicity $n$:** Ethane has 3 hydrogens on each carbon, so $n = 3$ (3 valleys and 3 bumps per full spin).
  - **Staggered** ($\phi = 60^\circ, 180^\circ, 300^\circ$): Hydrogens stay out of each other's way (**valley**, $0\text{ kcal/mol}$).
  - **Eclipsed** ($\phi = 0^\circ, 120^\circ, 240^\circ$): Hydrogens clash head-on (**bump**, $3.0\text{ kcal/mol}$).

> Dihedrals are the **softest** bonded motions — they let proteins fold and drugs flex!

---

## Visualizing Bonded Motion: Stiff Spring vs. Soft Twist

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="10" width="390" height="230" rx="10" fill="#F9FCFC" stroke="#D9E8EA" stroke-width="1.5"/>
  <text x="205" y="34" text-anchor="middle" fill="#005A64" font-size="15" font-weight="700">Bond Spring: O–H Stretch (Stiff!)</text>
  <line x1="65" y1="205" x2="375" y2="205" stroke="#2E2D29" stroke-width="1.8"/>
  <line x1="65" y1="205" x2="65" y2="48" stroke="#2E2D29" stroke-width="1.8"/>
  <polyline fill="none" stroke="#005A64" stroke-width="3.2" points="89.6,65.9 94.5,76.4 99.4,86.5 104.4,96.2 109.3,105.4 114.2,114.3 119.1,122.7 124.0,130.7 129.0,138.3 133.9,145.5 138.8,152.3 143.7,158.7 148.7,164.7 153.6,170.2 158.5,175.4 163.4,180.1 168.3,184.4 173.3,188.3 178.2,191.8 183.1,194.9 188.0,197.6 192.9,199.9 197.9,201.7 202.8,203.1 207.7,204.2 212.6,204.8 217.5,205.0 222.5,204.8 227.4,204.2 232.3,203.1 237.2,201.7 242.1,199.9 247.1,197.6 252.0,194.9 256.9,191.8 261.8,188.3 266.7,184.4 271.7,180.1 276.6,175.4 281.5,170.2 286.4,164.7 291.3,158.7 296.3,152.3 301.2,145.5 306.1,138.3 311.0,130.7 316.0,122.7 320.9,114.3 325.8,105.4 330.7,96.2 335.6,86.5 340.6,76.4 345.5,65.9"/>
  <circle cx="217.5" cy="205.0" r="5.5" fill="#B8860B"/>
  <text x="217" y="224" text-anchor="middle" fill="#B8860B" font-size="13" font-weight="700">r0 = 0.96 Å</text>
  <circle cx="266.7" cy="184.4" r="5" fill="#8C1515"/>
  <text x="275" y="176" fill="#8C1515" font-size="12" font-weight="700">+0.1 Å -> 4.5 kcal/mol</text>
  <text x="58" y="65" text-anchor="end" fill="#5C6F72" font-size="11">30</text>
  <text x="58" y="208" text-anchor="end" fill="#5C6F72" font-size="11">0</text>
  <text x="28" y="130" text-anchor="middle" fill="#2E2D29" font-size="12" transform="rotate(-90 28 130)">E (kcal/mol)</text>
  <rect x="420" y="10" width="390" height="230" rx="10" fill="#F9FCFC" stroke="#D9E8EA" stroke-width="1.5"/>
  <text x="615" y="34" text-anchor="middle" fill="#005A64" font-size="15" font-weight="700">Dihedral Twist: Ethane C–C (Soft!)</text>
  <line x1="465" y1="205" x2="790" y2="205" stroke="#2E2D29" stroke-width="1.8"/>
  <line x1="465" y1="205" x2="465" y2="48" stroke="#2E2D29" stroke-width="1.8"/>
  <polyline fill="none" stroke="#B8860B" stroke-width="3.2" points="465.0,71.7 469.4,73.9 473.9,80.6 478.3,91.2 482.8,105.0 487.2,121.1 491.7,138.3 496.1,155.6 500.6,171.7 505.0,185.5 509.4,196.1 513.9,202.7 518.3,205.0 522.8,202.7 527.2,196.1 531.7,185.5 536.1,171.7 540.6,155.6 545.0,138.3 549.4,121.1 553.9,105.0 558.3,91.2 562.8,80.6 567.2,73.9 571.7,71.7 576.1,73.9 580.6,80.6 585.0,91.2 589.4,105.0 593.9,121.1 598.3,138.3 602.8,155.6 607.2,171.7 611.7,185.5 616.1,196.1 620.6,202.7 625.0,205.0 629.4,202.7 633.9,196.1 638.3,185.5 642.8,171.7 647.2,155.6 651.7,138.3 656.1,121.1 660.6,105.0 665.0,91.2 669.4,80.6 673.9,73.9 678.3,71.7 682.8,73.9 687.2,80.6 691.7,91.2 696.1,105.0 700.6,121.1 705.0,138.3 709.4,155.6 713.9,171.7 718.3,185.5 722.8,196.1 727.2,202.7 731.7,205.0 736.1,202.7 740.6,196.1 745.0,185.5 749.4,171.7 753.9,155.6 758.3,138.3 762.8,121.1 767.2,105.0 771.7,91.2 776.1,80.6 780.6,73.9 785.0,71.7"/>
  <circle cx="571.7" cy="71.7" r="5" fill="#8C1515"/>
  <text x="572" y="61" text-anchor="middle" fill="#8C1515" font-size="12" font-weight="700">Eclipsed (3.0 kcal/mol)</text>
  <circle cx="625.0" cy="205.0" r="5.5" fill="#005A64"/>
  <text x="625" y="224" text-anchor="middle" fill="#005A64" font-size="12" font-weight="700">Staggered (180°)</text>
  <text x="458" y="75" text-anchor="end" fill="#5C6F72" font-size="11">3.0</text>
  <text x="458" y="208" text-anchor="end" fill="#5C6F72" font-size="11">0</text>
  <text x="465" y="224" text-anchor="middle" fill="#5C6F72" font-size="11">0°</text>
  <text x="785" y="224" text-anchor="middle" fill="#5C6F72" font-size="11">360°</text>
</svg>

---

## Quick Check #1: Stiff Springs vs. Soft Twists

<div class="check">

**Question:** A protein folds into a completely new 3D shape at room temperature ($k_B T \approx 0.6\text{ kcal/mol}$). Which coordinates change the **most** during folding, and which stay nearly **frozen**?

- **A.** Bond lengths stretch by $2\text{ Å}$, while dihedrals stay frozen.
- **B.** Dihedral angles rotate by $100^\circ+$, while bond lengths barely wiggle by $0.03\text{ Å}$.
- **C.** All three move by equal amounts.

</div>

**Answer: B!** Bond springs are super stiff, while dihedral barriers are only a few `kcal/mol` — so proteins fold almost entirely by **twisting their dihedral hinges**!

---

<!-- _class: part -->

# Part 2: The Non-Bonded Terms
## Personal Space & Tiny Magnets

*How atoms feel each other across empty space — even in different molecules*

---

## Term 4 — Van der Waals: Personal Space & Stickiness

Even completely **neutral** atoms (like two Helium or Argon atoms) still interact when they approach:
1. **Too close:** Their electron clouds refuse to overlap — a **brick wall of personal space** ($\propto 1/r^{12}$).
2. **Just right:** Fluctuating electron clouds gently attract each other like **weak Velcro** ($\propto -1/r^6$).

The famous **Lennard-Jones (12–6)** formula captures both in two numbers:

$$E_{\text{LJ}}(r) = 4\epsilon \left[ \left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6} \right]$$

- **$\sigma$ ("Size"):** Distance where repulsion and attraction cancel ($E = 0$).
- **$\epsilon$ ("Stickiness"):** Depth of the comfy attractive well!

---

## Reading the Lennard-Jones Curve

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="10" width="800" height="230" rx="10" fill="#F9FCFC" stroke="#D9E8EA" stroke-width="1.5"/>
  <line x1="100" y1="150.7" x2="740" y2="150.7" stroke="#99AEB0" stroke-dasharray="5,4" stroke-width="1.5"/>
  <line x1="100" y1="218" x2="740" y2="218" stroke="#2E2D29" stroke-width="2"/>
  <line x1="100" y1="218" x2="100" y2="30" stroke="#2E2D29" stroke-width="2"/>
  <text x="420" y="236" text-anchor="middle" fill="#2E2D29" font-size="14" font-weight="600">Distance Between Two Atoms (r / σ)</text>
  <text x="38" y="124" text-anchor="middle" fill="#2E2D29" font-size="14" font-weight="600" transform="rotate(-90 38 124)">Energy E / ε</text>
  <text x="90" y="155" text-anchor="end" fill="#5C6F72" font-size="12">0</text>
  <text x="90" y="206" text-anchor="end" fill="#5C6F72" font-size="12">-ε</text>
  <polyline fill="none" stroke="#005A64" stroke-width="3.8" points="169.5,36.0 172.4,60.5 178.4,102.1 184.3,132.9 190.3,155.5 196.3,171.9 202.3,183.5 208.3,191.5 214.2,196.8 220.2,200.0 226.2,201.6 232.2,202.1 238.1,201.8 244.1,200.8 250.1,199.5 256.1,197.8 262.0,195.9 268.0,193.9 274.0,191.8 280.0,189.7 285.9,187.7 291.9,185.7 297.9,183.7 303.9,181.9 309.9,180.1 315.8,178.4 321.8,176.8 327.8,175.2 333.8,173.8 339.7,172.4 345.7,171.1 351.7,169.9 357.7,168.8 363.6,167.7 369.6,166.7 375.6,165.8 381.6,164.9 387.5,164.1 393.5,163.3 399.5,162.6 405.5,161.9 411.5,161.2 417.4,160.6 423.4,160.1 429.4,159.6 435.4,159.1 441.3,158.6 447.3,158.2 453.3,157.8 459.3,157.4 465.2,157.0 471.2,156.7 477.2,156.4 483.2,156.1 489.1,155.8 495.1,155.5 501.1,155.3 507.1,155.1 513.0,154.8 519.0,154.6 525.0,154.4 531.0,154.3 537.0,154.1 542.9,153.9 548.9,153.8 554.9,153.6 560.9,153.5 566.8,153.3 572.8,153.2 578.8,153.1 584.8,153.0 590.7,152.9 596.7,152.8 602.7,152.7 608.7,152.6 614.6,152.5 620.6,152.4 626.6,152.4 632.6,152.3 638.6,152.2 644.5,152.2 650.5,152.1 656.5,152.0 662.5,152.0 668.4,151.9 674.4,151.9 680.4,151.8 686.4,151.8 692.3,151.7 698.3,151.7 704.3,151.7 710.3,151.6 716.2,151.6 722.2,151.6"/>
  <circle cx="188.9" cy="150.7" r="5.5" fill="#B8860B"/>
  <text x="150" y="144" text-anchor="end" fill="#B8860B" font-size="13" font-weight="700">r = σ (E = 0)</text>
  <circle cx="232.4" cy="202.1" r="6" fill="#005A64"/>
  <line x1="232.4" y1="150.7" x2="232.4" y2="202.1" stroke="#005A64" stroke-dasharray="3,3" stroke-width="1.8"/>
  <text x="246" y="182" fill="#005A64" font-size="13" font-weight="700">Well depth -ε</text>
  <text x="330" y="211" fill="#005A64" font-size="13" font-weight="700">r_min = 1.12 σ (best contact)</text>
  <text x="205" y="65" fill="#8C1515" font-size="14" font-weight="700">Steep 1/r¹² Wall ("Personal Space!")</text>
  <text x="485" y="135" fill="#005A64" font-size="14" font-weight="700">Gentle -1/r⁶ Tail ("Sticky Attraction")</text>
</svg>

> Notice how quickly Lennard-Jones fades to zero past $r \approx 2.5\sigma$ — atoms mostly feel their nearby neighbors!

---

## Term 5 — Electrostatics: Partial Charges & Tiny Magnets

Atoms in a molecule do not always share electrons equally:
- **Oxygen** is greedy for electrons $\implies$ carries a slight **negative** partial charge ($q_{\text{O}} \approx -0.83\,e$).
- **Hydrogens** lose a bit of cloud $\implies$ carry slight **positive** partial charges ($q_{\text{H}} \approx +0.42\,e$).

Every non-bonded pair $(i, j)$ attracts or repels via **Coulomb's Law**:

$$E_{\text{elec}}(r_{ij}) = k_e \frac{q_i q_j}{r_{ij}}$$

- Opposite charges ($+ / -$) **pull together** ($E < 0$) $\implies$ this is what creates **hydrogen bonds** and makes water liquid at room temperature!
- Unlike Lennard-Jones ($1/r^6$), Coulomb ($1/r$) is **long-ranged** — atoms feel charges far across the box!

---

## Putting All 5 Terms Together: The AMBER Force Field

Every step of a classical simulation simply sums these 5 terms:

| Term | Formula | Typical Energy Scale | Number of Pairs |
|---|---|---:|---:|
| **Bonds** | $k_b (r - r_0)^2$ | Very high (stiff) | $O(N)$ |
| **Angles** | $k_\theta (\theta - \theta_0)^2$ | High | $O(N)$ |
| **Dihedrals** | $\frac{V_n}{2}[1 + \cos(n\phi - \gamma)]$ | Low ($1\text{–}5\text{ kcal/mol}$) | $O(N)$ |
| **Lennard-Jones** | $4\epsilon[(\sigma/r)^{12} - (\sigma/r)^6]$ | Low ($0.1\text{–}1\text{ kcal/mol}$) | $O(N^2)$ (short range) |
| **Electrostatics** | $k_e\, q_i q_j / r_{ij}$ | Medium ($2\text{–}10\text{ kcal/mol}$) | $O(N^2)$ (long range!) |

> **Engineering insight:** Over **95% of CPU/GPU time** in MM is spent on the two non-bonded $O(N^2)$ loops — which we will optimize in **Class 03**!

---

<!-- _class: part -->

# Part 3: Inside a Real Force Field
## Exclusions, Atom Types & Real Water Numbers

*The practical engineering rules that make AMBER actually work*

---

## Who Talks to Whom? 1–2, 1–3 & 1–4 Exclusions

Wait — if `O` has charge $-0.83$ and `H` has charge $+0.42$, why don't they slam together via Coulomb's law inside the **same** water molecule?

Because a force field uses **exclusion rules** to avoid double-counting:

- **1–2 pairs (directly bonded):** Already governed by the **bond spring** $\implies$ **SKIP** LJ & Coulomb!
- **1–3 pairs (separated by 2 bonds, e.g. `H–O–H`):** Already governed by the **angle hinge** $\implies$ **SKIP** LJ & Coulomb!
- **1–4 pairs (ends of a dihedral `1–2–3–4`):** Kept, but **scaled down** in AMBER (Coulomb $\div 1.2$, LJ $\div 2.0$).
- **All farther pairs (and different molecules):** Full LJ + Full Coulomb!

---

## Atom Types: Why Not All Carbons Are Equal

A periodic table symbol (`C`) is **not enough** for a force field — chemical context changes every spring and charge!

| Molecule | AMBER Atom Type | Geometry | Preferred Angle $\theta_0$ | Why Different? |
|---|---|---|---|---|
| Methane ($\text{CH}_4$) | `CT` | 4 single bonds (3D) | $109.5^\circ$ | Tetrahedral carbon |
| Benzene ($\text{C}_6\text{H}_6$) | `CA` | Flat aromatic ring | $120.0^\circ$ | Shared ring electrons |
| Peptide `C=O` | `C` | Double bond to O | $120.0^\circ$ | Strongly positive charge ($q \approx +0.6\,e$) |

> Choosing the right **atom types** and fitting their $(r_0, k_b, q, \sigma, \epsilon)$ parameters is called **parametrization**.

---

## Real Numbers: The Famous `TIP3P` Water Model

Here are the actual AMBER `TIP3P` water parameters used in millions of simulations (including **LIO's QM/MM water solvent**!):

- **Geometry:** $r_0(\text{O–H}) = 0.9572\text{ Å}$, $\quad \theta_0(\text{H–O–H}) = 104.52^\circ$
- **Partial charges:** $q_{\text{O}} = -0.834\,e$, $\quad q_{\text{H}} = +0.417\,e$ (sum $= 0.000$!)
- **Lennard-Jones:** Oxygen $\sigma = 3.15\text{ Å}$, $\epsilon = 0.152\text{ kcal/mol}$ (Hydrogen LJ $= 0$)

```python
k_e = 332.06                        # kcal·Å / (mol·e^2)
q_O, q_H = -0.834, 0.417            # TIP3P charges (on two DIFFERENT waters!)
r_Hbond = 1.85                      # typical O···H hydrogen-bond distance (Å)
E_coul = k_e * q_O * q_H / r_Hbond
print(f"O···H Coulomb pull = {E_coul:.2f} kcal/mol")
# Output: O···H Coulomb pull = -62.42 kcal/mol  (balanced by O···O & H···H repulsion!)
```

---

## Quick Check #2: Exclusions & Partial Charges

<div class="check">

**Question:** Look at a single `TIP3P` water molecule ($q_{\text{O}} = -0.834\,e$, $q_{\text{H}} = +0.417\,e$):
1. What is the **total** electrical charge of one water molecule?
2. Why does the force field **not** evaluate Coulomb attraction between `O` and `H1` inside the *same* water molecule?

</div>

- **1.** $-0.834 + 0.417 + 0.417 = \mathbf{0.000\,e}$ — neutral overall, just polarized!
- **2.** `O` and `H1` are a **1–2 bonded pair** — their interaction is already completely represented by the bond spring (exclusion rule!).

---

<!-- _class: part -->

# Part 4: Where MM Shines — and Where It Breaks
## The 3 Brick Walls of Molecular Mechanics

*Knowing a tool's limits is just as important as knowing how to use it*

---

## Where Molecular Mechanics Succeeds Brilliantly

Whenever **no covalent bonds break or form** and electrons stay calmly in their ground state, MM is a superpower:

- **Protein Folding & Conformational Motions:** Watching enzymes open and close over microseconds.
- **Drug Docking & Binding Affinity:** Screening how snugly drug candidates fit into a protein pocket.
- **Solvents & Cell Membranes:** Simulating 100,000+ water molecules and lipid bilayers at realistic temperature and pressure.
- **Materials & Polymers:** Predicting liquid density, diffusion, and viscosity.

> **Why?** Because springs, Lennard-Jones spheres, and partial charges capture 99% of the physics of non-reactive motion!

---

## Wall #1 — Breaking & Forming Chemical Bonds

A Hooke's law spring says $E_{\text{bond}} = k_b(r - r_0)^2$. What happens if you try to pull two bonded atoms far apart?

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="10" width="800" height="230" rx="10" fill="#F9FCFC" stroke="#D9E8EA" stroke-width="1.5"/>
  <line x1="100" y1="205" x2="745" y2="205" stroke="#2E2D29" stroke-width="2"/>
  <line x1="100" y1="205" x2="100" y2="30" stroke="#2E2D29" stroke-width="2"/>
  <text x="422" y="232" text-anchor="middle" fill="#2E2D29" font-size="14" font-weight="600">Bond Distance r (Å)</text>
  <text x="40" y="118" text-anchor="middle" fill="#2E2D29" font-size="14" font-weight="600" transform="rotate(-90 40 118)">Energy (kcal/mol)</text>
  <line x1="100" y1="105.0" x2="735" y2="105.0" stroke="#B8860B" stroke-dasharray="5,4" stroke-width="1.6"/>
  <text x="730" y="96" text-anchor="end" fill="#B8860B" font-size="13" font-weight="700">Bond broken! (Dissociation energy De)</text>
  <polyline fill="none" stroke="#8C1515" stroke-width="3.2" stroke-dasharray="7,4" points="122.9,124.0 127.3,130.9 131.8,137.4 136.2,143.7 140.7,149.6 145.1,155.3 149.6,160.6 154.0,165.7 158.5,170.4 163.0,174.8 167.4,179.0 171.9,182.8 176.3,186.3 180.8,189.5 185.2,192.5 189.7,195.1 194.1,197.4 198.6,199.4 203.1,201.1 207.5,202.5 212.0,203.6 216.4,204.3 220.9,204.8 225.3,205.0 229.8,204.9 234.2,204.4 238.7,203.7 243.1,202.7 247.6,201.3 252.1,199.7 256.5,197.7 261.0,195.5 265.4,192.9 269.9,190.1 274.3,186.9 278.8,183.4 283.2,179.7 287.7,175.6 292.2,171.2 296.6,166.5 301.1,161.5 305.5,156.2 310.0,150.6 314.4,144.7 318.9,138.5 323.3,132.0 327.8,125.2 332.3,118.1 336.7,110.7 341.2,103.0 345.6,94.9 350.1,86.6 354.5,78.0 359.0,69.0 363.4,59.8 367.9,50.2 372.3,40.4"/>
  <polyline fill="none" stroke="#005A64" stroke-width="3.8" points="132.2,44.7 139.2,76.7 146.1,103.6 153.0,126.0 160.0,144.5 166.9,159.7 173.8,172.0 180.8,181.8 187.7,189.4 194.6,195.2 201.6,199.5 208.5,202.4 215.4,204.1 222.4,204.9 229.3,204.9 236.2,204.2 243.2,203.0 250.1,201.3 257.0,199.3 264.0,196.9 270.9,194.3 277.8,191.6 284.8,188.7 291.7,185.8 298.7,182.7 305.6,179.7 312.5,176.7 319.5,173.7 326.4,170.7 333.3,167.8 340.3,164.9 347.2,162.2 354.1,159.5 361.1,156.8 368.0,154.3 374.9,151.9 381.9,149.5 388.8,147.2 395.7,145.1 402.7,143.0 409.6,141.0 416.5,139.1 423.5,137.3 430.4,135.6 437.3,133.9 444.3,132.4 451.2,130.9 458.1,129.5 465.1,128.1 472.0,126.8 478.9,125.6 485.9,124.5 492.8,123.4 499.7,122.4 506.7,121.4 513.6,120.5 520.5,119.6 527.5,118.8 534.4,118.0 541.3,117.2 548.3,116.5 555.2,115.9 562.2,115.3 569.1,114.7 576.0,114.1 583.0,113.6 589.9,113.1 596.8,112.6 603.8,112.2 610.7,111.8 617.6,111.4 624.6,111.0 631.5,110.7 638.4,110.3 645.4,110.0 652.3,109.7 659.2,109.5 666.2,109.2 673.1,108.9 680.0,108.7 687.0,108.5 693.9,108.3 700.8,108.1 707.8,107.9 714.7,107.8 721.6,107.6 728.6,107.4"/>
  <circle cx="225.7" cy="205.0" r="5.5" fill="#005A64"/>
  <text x="226" y="220" text-anchor="middle" fill="#005A64" font-size="12" font-weight="700">r0</text>
  <text x="385" y="54" fill="#8C1515" font-size="14" font-weight="700">MM Spring -> shoots to +∞ (NEVER breaks!)</text>
  <text x="480" y="156" fill="#005A64" font-size="14" font-weight="700">Real Bond (Morse) -> flattens &amp; dissociates</text>
</svg>

> Because the list of springs is hard-coded at the start, **standard MM can never simulate chemical reactions!**

---

## Walls #2 & #3 — Transition Metals & Light

<div class="warn">

**Wall #2 — Transition Metals (e.g., Iron in Hemoglobin / Heme):**
- Iron can rapidly switch electrical charge ($\text{Fe}^{2+} \leftrightarrow \text{Fe}^{3+}$) and magnetic spin state when $\text{O}_2$ binds!
- Complex $d$-electron clouds reshape dynamically — fixed point charges and rigid springs simply cannot keep up.

</div>

<div class="warn">

**Wall #3 — Light Absorption, Color & Excited Electrons:**
- When a molecule absorbs sunlight (vision, photosynthesis, solar cells, OLEDs), an **electron jumps** to a higher energy level.
- MM deleted electrons altogether — so MM is completely blind to color, lasers, and photochemistry!

</div>

> **All 3 walls** are the exact reasons we need **Quantum Mechanics** (Classes 05–07) and **LIO** (Class 08)!

---

## Quick Check #3: Can MM Simulate This?

<div class="check">

**Question:** Decide whether standard **Molecular Mechanics (MM)** is enough, or if you need **Quantum Mechanics (QM)**:

1. Watching a drug molecule dock snugly into a protein binding pocket (no bonds break).
2. Watching an enzyme snip a phosphate bond in ATP.
3. Computing how tightly Iron in heme binds an oxygen ($\text{O}_2$) molecule.
4. Predicting the color of a new blue OLED dye.

</div>

- **1. MM!** (Non-covalent shape fit + hydrogen bonds + LJ — MM's sweet spot!)
- **2, 3, 4. QM (or Hybrid QM/MM)!** (Wall #1 bond breaking, Wall #2 transition metal, Wall #3 light absorption!)

---

## Recap & Light Beginner Exercises

### 5 Big Ideas from Class 02
1. **Molecular Mechanics** trades explicit electrons for fast balls, springs, hinges, and partial charges.
2. **3 Bonded terms:** stiff bond springs ($r$), softer angle hinges ($\theta$), and soft periodic dihedrals ($\phi$).
3. **2 Non-Bonded terms:** Lennard-Jones ($1/r^{12}$ wall + $-1/r^6$ stickiness) and long-range Coulomb ($q_i q_j / r_{ij}$).
4. **Exclusions** skip 1–2 and 1–3 pairs; **atom types** capture chemical environment (`CT` vs. `CA`).
5. **The 3 Walls of MM:** bond breaking/forming, transition metals (heme!), and light/excited electrons.

### Try It Yourself (5–10 min)
1. **Quick math:** If a `C–C` bond has $k_b = 310\text{ kcal/(mol}\cdot\text{Å}^2)$, how much energy does stretching it by $0.2\text{ Å}$ cost? Compare to $k_B T \approx 0.6\text{ kcal/mol}$.
2. **Python:** Write 5 lines of Python to evaluate $E_{\text{LJ}}(r)$ for two Argon atoms ($\sigma = 3.4\text{ Å}$, $\epsilon = 0.24\text{ kcal/mol}$) at $r = 3.4\text{ Å}$, $3.82\text{ Å}$, and $6.0\text{ Å}$.
3. **Next up — Class 03:** Coding our own working **MM Engine & Geometry Optimizer** from scratch in ~30 lines of Python!
