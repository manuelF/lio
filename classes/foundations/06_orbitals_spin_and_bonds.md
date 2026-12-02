---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 06: Minimal QM II (Orbitals, Spin & Bonds)"
footer: "Foundations of Molecular Modeling | Bridge Course for LIO"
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
  section.lead h2 { color: #D7F0F2; font-size: 1.08em; font-weight: 400; border: none; margin-top: 0; }
  section.lead p  { color: #CBE6E8; font-size: 0.90em; }
  section.part {
    background: #F4F9F9;
    border-left: 16px solid #005A64;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  section.part h1 { color: #005A64; font-size: 1.85em; border: none; margin-bottom: 0.2em; }
  section.part h2 { color: #2E2D29; font-size: 1.15em; font-weight: 500; border: none; margin-top: 0; }
  section.part p  { color: #5C6B6D; font-size: 0.92em; }
  h1, h2 { color: #005A64; font-weight: 700; }
  h2 { border-bottom: 2px solid #D5E6E8; padding-bottom: 6px; margin-top: 0; margin-bottom: 16px; font-size: 1.28em; }
  h3 { color: #005A64; font-size: 1.02em; margin: 10px 0 6px 0; }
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
  code { background: #EEF6F7; color: #005A64; padding: 1px 5px; border-radius: 3px; font-size: 0.86em; }
  pre code { display: block; padding: 12px 16px; font-size: 0.80em; line-height: 1.36; color: #2E2D29; background: #F4F9F9; border-radius: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.84em; margin: 10px 0; }
  th { background: #005A64; color: #FFFFFF; padding: 7px 10px; text-align: left; }
  td { padding: 6px 10px; border-bottom: 1px solid #D5E6E8; }
  tr:nth-child(even) td { background: #F4F9F9; }
  .columns { display: grid; grid-template-columns: 1fr 1fr; gap: 28px; align-items: start; }
  .small { font-size: 0.86em; }
  header, footer { color: #6C7A7C; font-size: 13px; }
---

r<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

# Class 06
## Minimal Quantum Mechanics II: Atomic Orbitals, Spin & Chemical Bonding

**Foundations of Molecular Modeling** · Part II: Minimal Quantum Mechanics

*From 3D standing waves to the Periodic Table, chemical bonds, and LIO's essential vocabulary*

---

## From a 1D Box to Real 3D Chemistry

In **Class 05**, we saw that trapping an electron in a 1D box creates discrete standing waves. Today we scale that exact same idea up to **real 3D molecules**!

Four big questions we will answer clearly today:

1. What do **3D electron standing waves** (*orbitals*) actually look like?
2. Why don't all electrons pile into the lowest level? (**Spin & Pauli Exclusion**)
3. How do overlapping waves create a **chemical bond**?
4. What do **HOMO, LUMO, Occupied/Virtual, RKS, and UKS** mean in LIO?

---

<!-- _class: part -->

# Part 1
## From a 1D Box to a 3D Atom (Atomic Orbitals)

*Destroying the cartoon "mini solar system" myth once and for all*

---

## Forget the "Mini Solar System" Cartoon!

High-school logos love drawing atoms as tiny balls zipping around flat elliptical rings. **Delete that image from your brain!**

- An electron trapped around a $+Z$ nucleus is a **3D standing wave** — a fuzzy cloud filling 3D space around the nucleus.
- We call each allowed 3D standing-wave pattern an **Atomic Orbital**.
- Just like in our 1D box, $\psi(x, y, z)$ has $+$ and $-$ regions, and $\lvert\psi(x, y, z)\rvert^2$ is the **3D electron probability cloud**!

> **Plain English:** An **orbital** is NOT a circular track — it is simply a **3D standing-wave shape** (an eigenstate of the atom's Hamiltonian).

---

## The Three Simple Labels of an Atomic Orbital

In a 1D box, we only needed **one** integer ($n = 1, 2, 3\dots$) to name a wave. In 3D space, each atomic orbital needs **three** simple address labels:

| Label | Name | Everyday Meaning | Values |
|---|---|---|---|
| **$n$** | **Shell** | Overall **size** and **energy** | $1, 2, 3, \dots$ |
| **$\ell$** | **Subshell (Shape)** | **3D shape** (number of angular nodal planes) | $s$ (sphere), $p$ (dumbbell), $d$ (clover) |
| **$m$** | **Orientation** | Which **direction** it points in 3D | e.g., $p_x, p_y, p_z$ |

> **Example:** "$2p_z$" simply means: Shell $2$ (medium size), dumbbell shape ($p$), pointing along the $z$-axis!

---

## Meet the Shapes: $s$, $p$, and $d$ Orbitals

Just like a 1D box gains nodes as energy climbs, 3D orbitals gain **nodal planes** where $\psi = 0$ and the wave flips sign ($+$ teal vs. $-$ gold):

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="sGrad" cx="38%" cy="35%" r="65%">
      <stop offset="0%" stop-color="#8FD3D9"/>
      <stop offset="70%" stop-color="#007A87"/>
      <stop offset="100%" stop-color="#005A64"/>
    </radialGradient>
  </defs>
  <rect x="14" y="10" width="215" height="230" rx="10" fill="#F4F9F9" stroke="#C7DFE2"/>
  <text x="121" y="34" text-anchor="middle" font-size="15" font-weight="700" fill="#005A64">s Orbital (1 shape)</text>
  <line x1="56" y1="125" x2="186" y2="125" stroke="#B7CED1" stroke-width="1.2"/>
  <line x1="121" y1="60" x2="121" y2="190" stroke="#B7CED1" stroke-width="1.2"/>
  <circle cx="121" cy="125" r="48" fill="url(#sGrad)" fill-opacity="0.86" stroke="#005A64" stroke-width="2"/>
  <text x="121" y="131" text-anchor="middle" font-size="18" font-weight="700" fill="#FFFFFF">+</text>
  <text x="121" y="210" text-anchor="middle" font-size="12" fill="#4D4F53">Sphere &#183; 0 angular nodes</text>
  <text x="121" y="227" text-anchor="middle" font-size="11.5" fill="#5C6B6D">Same in every direction</text>
  <rect x="245" y="10" width="320" height="230" rx="10" fill="#F4F9F9" stroke="#C7DFE2"/>
  <text x="405" y="34" text-anchor="middle" font-size="15" font-weight="700" fill="#005A64">p Orbitals (3 shapes: x, y, z)</text>
  <line x1="370" y1="68" x2="370" y2="182" stroke="#8C1515" stroke-width="1.3" stroke-dasharray="4,3"/>
  <polygon points="370.0,125.0 370.0,124.6 370.3,123.4 370.8,121.6 372.0,119.1 373.7,116.2 376.2,113.1 379.5,110.0 383.4,107.1 388.1,104.6 393.3,102.7 398.8,101.5 404.6,101.1 410.3,101.8 415.7,103.3 420.7,105.8 424.9,109.1 428.3,113.1 430.7,117.6 431.8,122.5 431.8,127.5 430.7,132.4 428.3,136.9 424.9,140.9 420.7,144.2 415.7,146.7 410.3,148.2 404.6,148.9 398.8,148.5 393.3,147.3 388.1,145.4 383.4,142.9 379.5,140.0 376.2,136.9 373.7,133.8 372.0,130.9 370.8,128.4 370.3,126.6 370.0,125.4 370.0,125.0" fill="#007A87" fill-opacity="0.78" stroke="#005A64" stroke-width="1.8"/>
  <polygon points="370.0,125.0 370.0,125.4 369.7,126.6 369.2,128.4 368.0,130.9 366.3,133.8 363.8,136.9 360.5,140.0 356.6,142.9 351.9,145.4 346.7,147.3 341.2,148.5 335.4,148.9 329.7,148.2 324.3,146.7 319.3,144.2 315.1,140.9 311.7,136.9 309.3,132.4 308.2,127.5 308.2,122.5 309.3,117.6 311.7,113.1 315.1,109.1 319.3,105.8 324.3,103.3 329.7,101.8 335.4,101.1 341.2,101.5 346.7,102.7 351.9,104.6 356.6,107.1 360.5,110.0 363.8,113.1 366.3,116.2 368.0,119.1 369.2,121.6 369.7,123.4 370.0,124.6 370.0,125.0" fill="#B8860B" fill-opacity="0.72" stroke="#8A6300" stroke-width="1.8"/>
  <text x="404" y="130" text-anchor="middle" font-size="15" font-weight="700" fill="#FFFFFF">+</text>
  <text x="336" y="130" text-anchor="middle" font-size="16" font-weight="700" fill="#FFFFFF">&#8722;</text>
  <text x="370" y="196" text-anchor="middle" font-size="12" font-weight="700" fill="#005A64">p&#8339;</text>
  <line x1="452" y1="125" x2="538" y2="125" stroke="#8C1515" stroke-width="1.3" stroke-dasharray="4,3"/>
  <polygon points="495.0,125.0 494.6,125.0 493.4,124.7 491.6,124.2 489.1,123.0 486.2,121.3 483.1,118.8 480.0,115.5 477.1,111.6 474.6,106.9 472.7,101.7 471.5,96.2 471.1,90.4 471.8,84.7 473.3,79.3 475.8,74.3 479.1,70.1 483.1,66.7 487.6,64.3 492.5,63.2 497.5,63.2 502.4,64.3 506.9,66.7 510.9,70.1 514.2,74.3 516.7,79.3 518.2,84.7 518.9,90.4 518.5,96.2 517.3,101.7 515.4,106.9 512.9,111.6 510.0,115.5 506.9,118.8 503.8,121.3 500.9,123.0 498.4,124.2 496.6,124.7 495.4,125.0 495.0,125.0" fill="#007A87" fill-opacity="0.78" stroke="#005A64" stroke-width="1.8"/>
  <polygon points="495.0,125.0 495.4,125.0 496.6,125.3 498.4,125.8 500.9,127.0 503.8,128.7 506.9,131.2 510.0,134.5 512.9,138.4 515.4,143.1 517.3,148.3 518.5,153.8 518.9,159.6 518.2,165.3 516.7,170.7 514.2,175.7 510.9,179.9 506.9,183.3 502.4,185.7 497.5,186.8 492.5,186.8 487.6,185.7 483.1,183.3 479.1,179.9 475.8,175.7 473.3,170.7 471.8,165.3 471.1,159.6 471.5,153.8 472.7,148.3 474.6,143.1 477.1,138.4 480.0,134.5 483.1,131.2 486.2,128.7 489.1,127.0 491.6,125.8 493.4,125.3 494.6,125.0 495.0,125.0" fill="#B8860B" fill-opacity="0.72" stroke="#8A6300" stroke-width="1.8"/>
  <text x="495" y="96" text-anchor="middle" font-size="15" font-weight="700" fill="#FFFFFF">+</text>
  <text x="495" y="164" text-anchor="middle" font-size="16" font-weight="700" fill="#FFFFFF">&#8722;</text>
  <text x="495" y="196" text-anchor="middle" font-size="12" font-weight="700" fill="#005A64">p&#7825; (+ p&#7527;)</text>
  <text x="405" y="218" text-anchor="middle" font-size="12" fill="#4D4F53">Dumbbells &#183; 1 nodal plane (dashed)</text>
  <text x="405" y="233" text-anchor="middle" font-size="11.5" fill="#8C1515">Opposite colors = opposite wave sign!</text>
  <rect x="581" y="10" width="225" height="230" rx="10" fill="#F4F9F9" stroke="#C7DFE2"/>
  <text x="693" y="34" text-anchor="middle" font-size="15" font-weight="700" fill="#005A64">d Orbitals (5 shapes)</text>
  <line x1="635" y1="125" x2="755" y2="125" stroke="#8C1515" stroke-width="1.2" stroke-dasharray="4,3"/>
  <line x1="695" y1="65" x2="695" y2="185" stroke="#8C1515" stroke-width="1.2" stroke-dasharray="4,3"/>
  <polygon points="695.0,125.0 694.7,124.7 694.1,123.7 693.2,122.0 692.2,119.4 691.4,116.2 691.0,112.2 691.1,107.7 691.9,102.8 693.4,97.8 695.6,92.8 698.7,88.0 702.6,83.7 707.0,80.1 712.0,77.3 717.2,75.6 722.6,74.9 727.8,75.3 732.7,76.9 737.0,79.5 740.5,83.0 743.1,87.3 744.7,92.2 745.1,97.4 744.4,102.8 742.7,108.0 739.9,113.0 736.3,117.4 732.0,121.3 727.2,124.4 722.2,126.6 717.2,128.1 712.3,128.9 707.8,129.0 703.8,128.6 700.6,127.8 698.0,126.8 696.3,125.9 695.3,125.3 695.0,125.0" fill="#007A87" fill-opacity="0.78" stroke="#005A64" stroke-width="1.8"/>
  <polygon points="695.0,125.0 695.3,125.3 695.9,126.3 696.8,128.0 697.8,130.6 698.6,133.8 699.0,137.8 698.9,142.3 698.1,147.2 696.6,152.2 694.4,157.2 691.3,162.0 687.4,166.3 683.0,169.9 678.0,172.7 672.8,174.4 667.4,175.1 662.2,174.7 657.3,173.1 653.0,170.5 649.5,167.0 646.9,162.7 645.3,157.8 644.9,152.6 645.6,147.2 647.3,142.0 650.1,137.0 653.7,132.6 658.0,128.7 662.8,125.6 667.8,123.4 672.8,121.9 677.7,121.1 682.2,121.0 686.2,121.4 689.4,122.2 692.0,123.2 693.7,124.1 694.7,124.7 695.0,125.0" fill="#007A87" fill-opacity="0.78" stroke="#005A64" stroke-width="1.8"/>
  <polygon points="695.0,125.0 695.3,124.7 696.3,124.1 698.0,123.2 700.6,122.2 703.8,121.4 707.8,121.0 712.3,121.1 717.2,121.9 722.2,123.4 727.2,125.6 732.0,128.7 736.3,132.6 739.9,137.0 742.7,142.0 744.4,147.2 745.1,152.6 744.7,157.8 743.1,162.7 740.5,167.0 737.0,170.5 732.7,173.1 727.8,174.7 722.6,175.1 717.2,174.4 712.0,172.7 707.0,169.9 702.6,166.3 698.7,162.0 695.6,157.2 693.4,152.2 691.9,147.2 691.1,142.3 691.0,137.8 691.4,133.8 692.2,130.6 693.2,128.0 694.1,126.3 694.7,125.3 695.0,125.0" fill="#B8860B" fill-opacity="0.72" stroke="#8A6300" stroke-width="1.8"/>
  <polygon points="695.0,125.0 694.7,125.3 693.7,125.9 692.0,126.8 689.4,127.8 686.2,128.6 682.2,129.0 677.7,128.9 672.8,128.1 667.8,126.6 662.8,124.4 658.0,121.3 653.7,117.4 650.1,113.0 647.3,108.0 645.6,102.8 644.9,97.4 645.3,92.2 646.9,87.3 649.5,83.0 653.0,79.5 657.3,76.9 662.2,75.3 667.4,74.9 672.8,75.6 678.0,77.3 683.0,80.1 687.4,83.7 691.3,88.0 694.4,92.8 696.6,97.8 698.1,102.8 698.9,107.7 699.0,112.2 698.6,116.2 697.8,119.4 696.8,122.0 695.9,123.7 695.3,124.7 695.0,125.0" fill="#B8860B" fill-opacity="0.72" stroke="#8A6300" stroke-width="1.8"/>
  <text x="723" y="103" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF">+</text>
  <text x="667" y="157" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF">+</text>
  <text x="723" y="157" text-anchor="middle" font-size="14" font-weight="700" fill="#FFFFFF">&#8722;</text>
  <text x="667" y="103" text-anchor="middle" font-size="14" font-weight="700" fill="#FFFFFF">&#8722;</text>
  <text x="693" y="210" text-anchor="middle" font-size="12" fill="#4D4F53">4-leaf clovers &#183; 2 nodes</text>
  <text x="693" y="227" text-anchor="middle" font-size="11.5" fill="#5C6B6D">Key for Iron &amp; transition metals</text>
</svg>

- **$s$ (1 shape):** Spherical cloud. **$p$ (3 shapes):** Point along $x, y, z$ (creates 3D bond angles!).
- **$d$ (5 shapes):** Cloverleaves — why transition metals like **Iron in Heme** have rich 3D chemistry!

---

## Shells, Energy Order & Capacity

Larger shell number $n$ means a **bigger cloud** sitting farther from the nucleus and at **higher energy**:

$$1s \;<\; 2s \;<\; 2p \;<\; 3s \;<\; 3p \;<\; 4s \approx 3d \;<\; \dots$$

| Shell $n$ | Available Subshells | Spatial Orbitals | Max Electrons ($2 \times \text{orbitals}$) |
|---|---|---|---|
| **$n = 1$** | $1s$ | $1$ | **$2$** |
| **$n = 2$** | $2s,\; 2p$ | $1 + 3 = 4$ | **$8$** |
| **$n = 3$** | $3s,\; 3p,\; 3d$ | $1 + 3 + 5 = 9$ | **$18$** |

> **Wait:** Why is "Max Electrons" always **$2 \times$** the number of spatial orbitals? Let's meet **Electron Spin**!

---

## Quick Check #1: Reading Orbital Pictures

Look back at the $p_x$ orbital drawn on Slide 6 (one teal lobe labeled $+$ and one gold lobe labeled $-$, meeting at the nucleus).

**Questions:**
1. How many distinct $2p$ orbitals exist in Shell $2$?
2. Does the $-$ lobe mean "negative electric charge" while the $+$ lobe means "positive charge"?

<div class="gold">

**Answer:**

1. **Three**: $2p_x$, $2p_y$, and $2p_z$ (pointing along the three 3D axes).

2. **NO!** The entire electron is always negatively charged! The `+` and `&minus;` are simply the **sign (phase) of the wave $\psi$** — just like the crest and trough of a guitar string.

</div>

---

<!-- _class: part -->

# Part 2
## Electron Spin & the Pauli Exclusion Principle

*One single binary rule that generates the entire Periodic Table*

---

## Electron Spin: An Intrinsic Binary Tag

Experiments in the 1920s (passing silver atoms through a magnet) revealed a surprise: every electron behaves like a tiny built-in magnet with **exactly two possible states**.

- Physicists named this internal 1-bit property **Spin**:
  - **Spin-up:** written **$\alpha$** or **$\uparrow$** ($m_s = +\tfrac{1}{2}$)
  - **Spin-down:** written **$\beta$** or **$\downarrow$** ($m_s = -\tfrac{1}{2}$)

<div class="warn">

**Don't overthink the word "spin"!** An electron is not literally a tiny spinning basketball. Just treat spin as a permanent **binary label** (`alpha` or `beta`) carried by every electron.

</div>

---

## Pauli's Exclusion Principle (The Rule That Built Chemistry)

In 1925, Wolfgang Pauli discovered the master rule governing all electrons in the universe:

> **Pauli Exclusion Principle (Plain English):** No two electrons in the same atom or molecule can share the **exact same orbital** *and* the **exact same spin**.

What does that imply immediately?

- Each spatial orbital (like $1s$ or $2p_x$) has only **two spin slots** ($\uparrow$ and $\downarrow$).
- Therefore, **at most 2 opposite-spin electrons ($\uparrow\downarrow$) can fit in any spatial orbital!**
- Once a low-energy orbital is full, the next electron is **forced** to climb up to a higher-energy orbital!

---

## Building the Periodic Table One Electron at a Time

Fill orbitals from the bottom up (lowest energy first). When equal-energy orbitals like the three $2p$'s are open, electrons spread out singly first (**Hund's "empty bus seat" rule** — avoids repulsion!):

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <text x="20" y="203" font-size="13" font-weight="700" fill="#005A64">1s</text>
  <text x="20" y="143" font-size="13" font-weight="700" fill="#005A64">2s</text>
  <text x="20" y="83" font-size="13" font-weight="700" fill="#005A64">2p</text>
  <line x1="48" y1="220" x2="48" y2="38" stroke="#005A64" stroke-width="2"/>
  <polygon points="48,30 43,42 53,42" fill="#005A64"/>
  <text x="36" y="26" font-size="11.5" font-weight="700" fill="#005A64">Energy</text>
  <rect x="63.0" y="22" width="104" height="218" rx="8" fill="#F4F9F9" stroke="#D0E3E5" stroke-width="1.3"/>
  <text x="115" y="42" text-anchor="middle" font-size="13.5" font-weight="700" fill="#005A64">H (1e⁻)</text>
  <line x1="97.0" y1="200" x2="133.0" y2="200" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="115.0" y1="197" x2="115.0" y2="178" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="115.0,174 111.5,181 118.5,181" fill="#005A64"/>
  <line x1="97.0" y1="140" x2="133.0" y2="140" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="71.0" y1="82" x2="95.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="103.0" y1="82" x2="127.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="135.0" y1="82" x2="159.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <text x="115" y="228" text-anchor="middle" font-size="11" font-weight="600" fill="#5C6B6D">1 valence</text>
  <rect x="180.0" y="22" width="104" height="218" rx="8" fill="#FDF9EE" stroke="#D8B962" stroke-width="1.3"/>
  <text x="232" y="42" text-anchor="middle" font-size="13.5" font-weight="700" fill="#005A64">He (2e⁻)</text>
  <line x1="214.0" y1="200" x2="250.0" y2="200" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="227.0" y1="197" x2="227.0" y2="178" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="227.0,174 223.5,181 230.5,181" fill="#005A64"/>
  <line x1="237.0" y1="176" x2="237.0" y2="195" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="237.0,198 233.5,191 240.5,191" fill="#8C1515"/>
  <line x1="214.0" y1="140" x2="250.0" y2="140" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="188.0" y1="82" x2="212.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="220.0" y1="82" x2="244.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="252.0" y1="82" x2="276.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <text x="232" y="228" text-anchor="middle" font-size="11" font-weight="600" fill="#B8860B">Full shell!</text>
  <rect x="297.0" y="22" width="104" height="218" rx="8" fill="#F4F9F9" stroke="#D0E3E5" stroke-width="1.3"/>
  <text x="349" y="42" text-anchor="middle" font-size="13.5" font-weight="700" fill="#005A64">Li (3e⁻)</text>
  <line x1="331.0" y1="200" x2="367.0" y2="200" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="344.0" y1="197" x2="344.0" y2="178" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="344.0,174 340.5,181 347.5,181" fill="#005A64"/>
  <line x1="354.0" y1="176" x2="354.0" y2="195" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="354.0,198 350.5,191 357.5,191" fill="#8C1515"/>
  <line x1="331.0" y1="140" x2="367.0" y2="140" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="349.0" y1="137" x2="349.0" y2="118" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="349.0,114 345.5,121 352.5,121" fill="#005A64"/>
  <line x1="305.0" y1="82" x2="329.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="337.0" y1="82" x2="361.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="369.0" y1="82" x2="393.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <text x="349" y="228" text-anchor="middle" font-size="11" font-weight="600" fill="#5C6B6D">1 valence</text>
  <rect x="417.0" y="22" width="118" height="218" rx="8" fill="#F4F9F9" stroke="#D0E3E5" stroke-width="1.3"/>
  <text x="476" y="42" text-anchor="middle" font-size="13.5" font-weight="700" fill="#005A64">C (6e⁻)</text>
  <line x1="458.0" y1="200" x2="494.0" y2="200" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="471.0" y1="197" x2="471.0" y2="178" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="471.0,174 467.5,181 474.5,181" fill="#005A64"/>
  <line x1="481.0" y1="176" x2="481.0" y2="195" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="481.0,198 477.5,191 484.5,191" fill="#8C1515"/>
  <line x1="458.0" y1="140" x2="494.0" y2="140" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="471.0" y1="137" x2="471.0" y2="118" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="471.0,114 467.5,121 474.5,121" fill="#005A64"/>
  <line x1="481.0" y1="116" x2="481.0" y2="135" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="481.0,138 477.5,131 484.5,131" fill="#8C1515"/>
  <line x1="432.0" y1="82" x2="456.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="444.0" y1="79" x2="444.0" y2="60" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="444.0,56 440.5,63 447.5,63" fill="#005A64"/>
  <line x1="464.0" y1="82" x2="488.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="476.0" y1="79" x2="476.0" y2="60" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="476.0,56 472.5,63 479.5,63" fill="#005A64"/>
  <line x1="496.0" y1="82" x2="520.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <text x="476" y="228" text-anchor="middle" font-size="11" font-weight="600" fill="#5C6B6D">2 unpaired</text>
  <rect x="551.0" y="22" width="118" height="218" rx="8" fill="#F4F9F9" stroke="#D0E3E5" stroke-width="1.3"/>
  <text x="610" y="42" text-anchor="middle" font-size="13.5" font-weight="700" fill="#005A64">O (8e⁻)</text>
  <line x1="592.0" y1="200" x2="628.0" y2="200" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="605.0" y1="197" x2="605.0" y2="178" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="605.0,174 601.5,181 608.5,181" fill="#005A64"/>
  <line x1="615.0" y1="176" x2="615.0" y2="195" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="615.0,198 611.5,191 618.5,191" fill="#8C1515"/>
  <line x1="592.0" y1="140" x2="628.0" y2="140" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="605.0" y1="137" x2="605.0" y2="118" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="605.0,114 601.5,121 608.5,121" fill="#005A64"/>
  <line x1="615.0" y1="116" x2="615.0" y2="135" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="615.0,138 611.5,131 618.5,131" fill="#8C1515"/>
  <line x1="566.0" y1="82" x2="590.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="573.0" y1="79" x2="573.0" y2="60" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="573.0,56 569.5,63 576.5,63" fill="#005A64"/>
  <line x1="583.0" y1="58" x2="583.0" y2="77" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="583.0,80 579.5,73 586.5,73" fill="#8C1515"/>
  <line x1="598.0" y1="82" x2="622.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="610.0" y1="79" x2="610.0" y2="60" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="610.0,56 606.5,63 613.5,63" fill="#005A64"/>
  <line x1="630.0" y1="82" x2="654.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="642.0" y1="79" x2="642.0" y2="60" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="642.0,56 638.5,63 645.5,63" fill="#005A64"/>
  <text x="610" y="228" text-anchor="middle" font-size="11" font-weight="600" fill="#5C6B6D">2 unpaired</text>
  <rect x="685.0" y="22" width="118" height="218" rx="8" fill="#FDF9EE" stroke="#D8B962" stroke-width="1.3"/>
  <text x="744" y="42" text-anchor="middle" font-size="13.5" font-weight="700" fill="#005A64">Ne (10e⁻)</text>
  <line x1="726.0" y1="200" x2="762.0" y2="200" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="739.0" y1="197" x2="739.0" y2="178" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="739.0,174 735.5,181 742.5,181" fill="#005A64"/>
  <line x1="749.0" y1="176" x2="749.0" y2="195" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="749.0,198 745.5,191 752.5,191" fill="#8C1515"/>
  <line x1="726.0" y1="140" x2="762.0" y2="140" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="739.0" y1="137" x2="739.0" y2="118" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="739.0,114 735.5,121 742.5,121" fill="#005A64"/>
  <line x1="749.0" y1="116" x2="749.0" y2="135" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="749.0,138 745.5,131 752.5,131" fill="#8C1515"/>
  <line x1="700.0" y1="82" x2="724.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="707.0" y1="79" x2="707.0" y2="60" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="707.0,56 703.5,63 710.5,63" fill="#005A64"/>
  <line x1="717.0" y1="58" x2="717.0" y2="77" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="717.0,80 713.5,73 720.5,73" fill="#8C1515"/>
  <line x1="732.0" y1="82" x2="756.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="739.0" y1="79" x2="739.0" y2="60" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="739.0,56 735.5,63 742.5,63" fill="#005A64"/>
  <line x1="749.0" y1="58" x2="749.0" y2="77" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="749.0,80 745.5,73 752.5,73" fill="#8C1515"/>
  <line x1="764.0" y1="82" x2="788.0" y2="82" stroke="#2E2D29" stroke-width="2.2"/>
  <line x1="771.0" y1="79" x2="771.0" y2="60" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="771.0,56 767.5,63 774.5,63" fill="#005A64"/>
  <line x1="781.0" y1="58" x2="781.0" y2="77" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="781.0,80 777.5,73 784.5,73" fill="#8C1515"/>
  <text x="744" y="228" text-anchor="middle" font-size="11" font-weight="600" fill="#B8860B">Full shell!</text>
</svg>

- **Inner filled shells** ($1s^2$) are tightly buried **core electrons**; the outermost layer are **valence electrons** (which do all the chemistry!).

---

## Why This One Rule Explains All of Chemistry

Imagine a universe *without* the Pauli Exclusion Principle:

- All $6$ electrons in Carbon — and all $79$ in Gold — would collapse into the tiny $1s$ sphere!
- Every atom would be a dead, tiny, inert marble. No DNA, no proteins, no water!

**With Pauli Exclusion:**
- **Filled shells** (**He**, **Ne**) have a huge energy jump to the next empty orbital $\implies$ super stable **noble gases**.
- **Unfinished outer shells** (**Li**, **C**, **O**) want to share, give, or grab electrons to reach a filled shell $\implies$ **chemical bonding!**

---

## Quick Check #2: Noble Gases vs. Reactive Atoms

Look at the energy-level ladders for **Helium ($2e^-$)** and **Lithium ($3e^-$)** on Slide 12.

**Question:** Helium and Lithium differ by only **one electron**. Why is Helium completely unreactive, while Lithium metal explodes on contact with water?

<div class="gold">

**Answer:**

Helium's two electrons completely fill the deep, tightly held $1s$ orbital ($\uparrow\downarrow$). In Lithium, Pauli Exclusion forces the 3rd electron up into the much higher, loosely bound $2s$ orbital — so Lithium eagerly hands that lone $2s$ electron away!

</div>

---

<!-- _class: part -->

# Part 3
## How Chemical Bonds Actually Work (Wave Interference!)

*Why two Hydrogen atoms glue together — and two Helium atoms bounce apart*

---

## Bringing Two Hydrogen Atoms Together

What actually happens when two Hydrogen atoms (A and B) drift close enough for their $1s$ electron waves $\phi_A$ and $\phi_B$ to overlap?

Remember **Class 05**: wavefunctions have **$+$ and $-$ signs**, so overlapping waves can **interfere** in two ways:

1. **In-phase addition** ($\phi_A + \phi_B$): waves **reinforce** each other between the nuclei $\implies$ **Bonding Molecular Orbital ($\sigma$)**.
2. **Out-of-phase subtraction** ($\phi_A - \phi_B$): waves **cancel** between the nuclei $\implies$ **Antibonding Molecular Orbital ($\sigma^*$)**.

> **Key idea:** Two atomic orbitals combine to form **two** molecule-wide standing waves (**Molecular Orbitals**, or **MOs**)!

---

## Constructive vs. Destructive Interference in $\text{H}_2$

Look at what squaring the combined wave ($\lvert\psi\rvert^2$) does to the electron cloud between the two $+1$ nuclei:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="14" y="8" width="382" height="234" rx="10" fill="#F4F9F9" stroke="#B7D7DA" stroke-width="1.5"/>
  <text x="205" y="30" text-anchor="middle" font-size="14" font-weight="700" fill="#005A64">Bonding &#963; = &#966;&#8336; + &#966;&#7470;  (In-Phase)</text>
  <line x1="36" y1="100" x2="374" y2="100" stroke="#C5D9DC" stroke-dasharray="3,3"/>
  <polyline points="36.8,97.2 39.7,97.0 42.6,96.9 45.5,96.7 48.4,96.4 51.3,96.2 54.2,96.0 57.1,95.7 60.0,95.4 62.9,95.1 65.8,94.8 68.7,94.5 71.6,94.1 74.5,93.7 77.4,93.3 80.3,92.9 83.2,92.5 86.1,92.0 89.0,91.4 91.9,90.9 94.8,90.3 97.7,89.7 100.6,89.0 103.5,88.3 106.4,87.6 109.3,86.8 112.2,85.9 115.1,85.0 118.0,84.0 120.9,83.0 123.8,81.9 126.7,80.7 129.6,79.5 132.5,78.2 135.4,76.8 138.3,75.3 141.2,73.7 144.1,72.0 147.0,70.2 149.9,68.2 152.8,66.2 155.7,64.0 158.6,66.2 161.5,68.2 164.4,70.2 167.3,72.0 170.2,73.7 173.1,75.3 176.0,76.8 178.9,78.2 181.8,79.5 184.7,80.7 187.6,81.9 190.5,83.0 193.4,84.0 196.3,85.0 199.2,85.9 202.1,86.8 205.0,87.6 207.9,88.3 210.8,89.0 213.7,89.7 216.6,90.3 219.5,90.9 222.4,91.4 225.3,92.0 228.2,92.5 231.1,92.9 234.0,93.3 236.9,93.7 239.8,94.1 242.7,94.5 245.6,94.8 248.5,95.1 251.4,95.4 254.3,95.7 257.2,96.0 260.1,96.2 263.0,96.4 265.9,96.7 268.8,96.9 271.7,97.0 274.6,97.2 277.5,97.4 280.4,97.6 283.3,97.7 286.2,97.8 289.1,98.0 292.0,98.1 294.9,98.2 297.8,98.3 300.7,98.4 303.6,98.5 306.5,98.6 309.4,98.7 312.3,98.8 315.2,98.8 318.1,98.9 321.0,99.0 323.9,99.0 326.8,99.1 329.7,99.2 332.6,99.2 335.5,99.3 338.4,99.3 341.3,99.3 344.2,99.4 347.1,99.4 350.0,99.5 352.9,99.5 355.8,99.5 358.7,99.5 361.6,99.6 364.5,99.6 367.4,99.6 370.3,99.6 373.2,99.7" fill="none" stroke="#85A7AC" stroke-width="1.5" stroke-dasharray="4,3"/>
  <polyline points="36.8,99.7 39.7,99.6 42.6,99.6 45.5,99.6 48.4,99.6 51.3,99.5 54.2,99.5 57.1,99.5 60.0,99.5 62.9,99.4 65.8,99.4 68.7,99.3 71.6,99.3 74.5,99.3 77.4,99.2 80.3,99.2 83.2,99.1 86.1,99.0 89.0,99.0 91.9,98.9 94.8,98.8 97.7,98.8 100.6,98.7 103.5,98.6 106.4,98.5 109.3,98.4 112.2,98.3 115.1,98.2 118.0,98.1 120.9,98.0 123.8,97.8 126.7,97.7 129.6,97.6 132.5,97.4 135.4,97.2 138.3,97.0 141.2,96.9 144.1,96.7 147.0,96.4 149.9,96.2 152.8,96.0 155.7,95.7 158.6,95.4 161.5,95.1 164.4,94.8 167.3,94.5 170.2,94.1 173.1,93.7 176.0,93.3 178.9,92.9 181.8,92.5 184.7,92.0 187.6,91.4 190.5,90.9 193.4,90.3 196.3,89.7 199.2,89.0 202.1,88.3 205.0,87.6 207.9,86.8 210.8,85.9 213.7,85.0 216.6,84.0 219.5,83.0 222.4,81.9 225.3,80.7 228.2,79.5 231.1,78.2 234.0,76.8 236.9,75.3 239.8,73.7 242.7,72.0 245.6,70.2 248.5,68.2 251.4,66.2 254.3,64.0 257.2,66.2 260.1,68.2 263.0,70.2 265.9,72.0 268.8,73.7 271.7,75.3 274.6,76.8 277.5,78.2 280.4,79.5 283.3,80.7 286.2,81.9 289.1,83.0 292.0,84.0 294.9,85.0 297.8,85.9 300.7,86.8 303.6,87.6 306.5,88.3 309.4,89.0 312.3,89.7 315.2,90.3 318.1,90.9 321.0,91.4 323.9,92.0 326.8,92.5 329.7,92.9 332.6,93.3 335.5,93.7 338.4,94.1 341.3,94.5 344.2,94.8 347.1,95.1 350.0,95.4 352.9,95.7 355.8,96.0 358.7,96.2 361.6,96.4 364.5,96.7 367.4,96.9 370.3,97.0 373.2,97.2" fill="none" stroke="#85A7AC" stroke-width="1.5" stroke-dasharray="4,3"/>
  <polyline points="36.8,96.1 39.7,95.9 42.6,95.6 45.5,95.3 48.4,95.0 51.3,94.7 54.2,94.4 57.1,94.0 60.0,93.6 62.9,93.2 65.8,92.8 68.7,92.3 71.6,91.8 74.5,91.3 77.4,90.8 80.3,90.2 83.2,89.5 86.1,88.8 89.0,88.1 91.9,87.4 94.8,86.5 97.7,85.7 100.6,84.8 103.5,83.8 106.4,82.7 109.3,81.6 112.2,80.4 115.1,79.2 118.0,77.8 120.9,76.4 123.8,74.9 126.7,73.2 129.6,71.5 132.5,69.7 135.4,67.7 138.3,65.6 141.2,63.4 144.1,61.1 147.0,58.5 149.9,55.9 152.8,53.0 155.7,50.0 158.6,52.4 161.5,54.5 164.4,56.5 167.3,58.4 170.2,60.0 173.1,61.5 176.0,62.9 178.9,64.1 181.8,65.2 184.7,66.1 187.6,66.9 190.5,67.6 193.4,68.2 196.3,68.6 199.2,68.9 202.1,69.1 205.0,69.1 207.9,69.1 210.8,68.9 213.7,68.6 216.6,68.2 219.5,67.6 222.4,66.9 225.3,66.1 228.2,65.2 231.1,64.1 234.0,62.9 236.9,61.5 239.8,60.0 242.7,58.4 245.6,56.5 248.5,54.5 251.4,52.4 254.3,50.0 257.2,53.0 260.1,55.9 263.0,58.5 265.9,61.1 268.8,63.4 271.7,65.6 274.6,67.7 277.5,69.7 280.4,71.5 283.3,73.2 286.2,74.9 289.1,76.4 292.0,77.8 294.9,79.2 297.8,80.4 300.7,81.6 303.6,82.7 306.5,83.8 309.4,84.8 312.3,85.7 315.2,86.5 318.1,87.4 321.0,88.1 323.9,88.8 326.8,89.5 329.7,90.2 332.6,90.8 335.5,91.3 338.4,91.8 341.3,92.3 344.2,92.8 347.1,93.2 350.0,93.6 352.9,94.0 355.8,94.4 358.7,94.7 361.6,95.0 364.5,95.3 367.4,95.6 370.3,95.9 373.2,96.1" fill="none" stroke="#005A64" stroke-width="3"/>
  <text x="36" y="54" font-size="11.5" font-weight="600" fill="#005A64">&#968;(x)</text>
  <line x1="36" y1="214" x2="374" y2="214" stroke="#B7CED1"/>
  <polygon points="36.8,214.0 36.8,213.7 39.7,213.6 42.6,213.6 45.5,213.5 48.4,213.5 51.3,213.4 54.2,213.3 57.1,213.2 60.0,213.1 62.9,213.0 65.8,212.8 68.7,212.7 71.6,212.5 74.5,212.3 77.4,212.1 80.3,211.8 83.2,211.5 86.1,211.2 89.0,210.8 91.9,210.4 94.8,209.9 97.7,209.4 100.6,208.8 103.5,208.1 106.4,207.3 109.3,206.4 112.2,205.4 115.1,204.3 118.0,203.0 120.9,201.5 123.8,199.8 126.7,198.0 129.6,195.8 132.5,193.4 135.4,190.7 138.3,187.5 141.2,184.0 144.1,180.0 147.0,175.5 149.9,170.4 152.8,164.6 155.7,158.0 158.6,163.2 161.5,167.7 164.4,171.7 167.3,175.2 170.2,178.2 173.1,180.9 176.0,183.2 178.9,185.2 181.8,186.9 184.7,188.3 187.6,189.5 190.5,190.5 193.4,191.3 196.3,191.9 199.2,192.3 202.1,192.6 205.0,192.7 207.9,192.6 210.8,192.3 213.7,191.9 216.6,191.3 219.5,190.5 222.4,189.5 225.3,188.3 228.2,186.9 231.1,185.2 234.0,183.2 236.9,180.9 239.8,178.2 242.7,175.2 245.6,171.7 248.5,167.7 251.4,163.2 254.3,158.0 257.2,164.6 260.1,170.4 263.0,175.5 265.9,180.0 268.8,184.0 271.7,187.5 274.6,190.7 277.5,193.4 280.4,195.8 283.3,198.0 286.2,199.8 289.1,201.5 292.0,203.0 294.9,204.3 297.8,205.4 300.7,206.4 303.6,207.3 306.5,208.1 309.4,208.8 312.3,209.4 315.2,209.9 318.1,210.4 321.0,210.8 323.9,211.2 326.8,211.5 329.7,211.8 332.6,212.1 335.5,212.3 338.4,212.5 341.3,212.7 344.2,212.8 347.1,213.0 350.0,213.1 352.9,213.2 355.8,213.3 358.7,213.4 361.6,213.5 364.5,213.5 367.4,213.6 370.3,213.6 373.2,213.7 373.2,214.0" fill="#007A87" fill-opacity="0.25"/>
  <polyline points="36.8,213.7 39.7,213.6 42.6,213.6 45.5,213.5 48.4,213.5 51.3,213.4 54.2,213.3 57.1,213.2 60.0,213.1 62.9,213.0 65.8,212.8 68.7,212.7 71.6,212.5 74.5,212.3 77.4,212.1 80.3,211.8 83.2,211.5 86.1,211.2 89.0,210.8 91.9,210.4 94.8,209.9 97.7,209.4 100.6,208.8 103.5,208.1 106.4,207.3 109.3,206.4 112.2,205.4 115.1,204.3 118.0,203.0 120.9,201.5 123.8,199.8 126.7,198.0 129.6,195.8 132.5,193.4 135.4,190.7 138.3,187.5 141.2,184.0 144.1,180.0 147.0,175.5 149.9,170.4 152.8,164.6 155.7,158.0 158.6,163.2 161.5,167.7 164.4,171.7 167.3,175.2 170.2,178.2 173.1,180.9 176.0,183.2 178.9,185.2 181.8,186.9 184.7,188.3 187.6,189.5 190.5,190.5 193.4,191.3 196.3,191.9 199.2,192.3 202.1,192.6 205.0,192.7 207.9,192.6 210.8,192.3 213.7,191.9 216.6,191.3 219.5,190.5 222.4,189.5 225.3,188.3 228.2,186.9 231.1,185.2 234.0,183.2 236.9,180.9 239.8,178.2 242.7,175.2 245.6,171.7 248.5,167.7 251.4,163.2 254.3,158.0 257.2,164.6 260.1,170.4 263.0,175.5 265.9,180.0 268.8,184.0 271.7,187.5 274.6,190.7 277.5,193.4 280.4,195.8 283.3,198.0 286.2,199.8 289.1,201.5 292.0,203.0 294.9,204.3 297.8,205.4 300.7,206.4 303.6,207.3 306.5,208.1 309.4,208.8 312.3,209.4 315.2,209.9 318.1,210.4 321.0,210.8 323.9,211.2 326.8,211.5 329.7,211.8 332.6,212.1 335.5,212.3 338.4,212.5 341.3,212.7 344.2,212.8 347.1,213.0 350.0,213.1 352.9,213.2 355.8,213.3 358.7,213.4 361.6,213.5 364.5,213.5 367.4,213.6 370.3,213.6 373.2,213.7" fill="none" stroke="#005A64" stroke-width="2.6"/>
  <circle cx="155.7" cy="214" r="6" fill="#005A64"/>
  <circle cx="254.3" cy="214" r="6" fill="#005A64"/>
  <text x="155.7" y="218" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFFFF">+</text>
  <text x="254.3" y="218" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFFFF">+</text>
  <text x="36" y="168" font-size="11.5" font-weight="600" fill="#005A64">|&#968;|&#178;</text>
  <text x="205" y="196" text-anchor="middle" font-size="11.5" font-weight="700" fill="#005A64">Glue piles up!</text>
  <text x="205" y="234" text-anchor="middle" font-size="11.5" fill="#005A64">Lower energy &#8594; holds nuclei together</text>
  <rect x="424" y="8" width="382" height="234" rx="10" fill="#FDF4F4" stroke="#E5C5C5" stroke-width="1.5"/>
  <text x="615" y="30" text-anchor="middle" font-size="14" font-weight="700" fill="#8C1515">Antibonding &#963;* = &#966;&#8336; &#8722; &#966;&#7470;  (Out-of-Phase)</text>
  <line x1="446" y1="100" x2="784" y2="100" stroke="#DFC0C0" stroke-dasharray="3,3"/>
  <line x1="615" y1="45" x2="615" y2="218" stroke="#8C1515" stroke-width="1.4" stroke-dasharray="4,3"/>
  <polyline points="446.8,96.5 449.7,96.2 452.6,96.0 455.5,95.7 458.4,95.4 461.3,95.2 464.2,94.8 467.1,94.5 470.0,94.2 472.9,93.8 475.8,93.4 478.7,92.9 481.6,92.5 484.5,92.0 487.4,91.5 490.3,90.9 493.2,90.4 496.1,89.7 499.0,89.1 501.9,88.4 504.8,87.6 507.7,86.8 510.6,86.0 513.5,85.1 516.4,84.1 519.3,83.1 522.2,82.0 525.1,80.8 528.0,79.6 530.9,78.3 533.8,76.9 536.7,75.4 539.6,73.8 542.5,72.1 545.4,70.3 548.3,68.4 551.2,66.3 554.1,64.2 557.0,61.9 559.9,59.4 562.8,56.8 565.7,54.0 568.6,57.6 571.5,61.0 574.4,64.2 577.3,67.3 580.2,70.3 583.1,73.2 586.0,75.9 588.9,78.6 591.8,81.2 594.7,83.7 597.6,86.1 600.5,88.5 603.4,90.9 606.3,93.2 609.2,95.5 612.1,97.7 615.0,100.0 617.9,102.3 620.8,104.5 623.7,106.8 626.6,109.1 629.5,111.5 632.4,113.9 635.3,116.3 638.2,118.8 641.1,121.4 644.0,124.1 646.9,126.8 649.8,129.7 652.7,132.7 655.6,135.8 658.5,139.0 661.4,142.4 664.3,146.0 667.2,143.2 670.1,140.6 673.0,138.1 675.9,135.8 678.8,133.7 681.7,131.6 684.6,129.7 687.5,127.9 690.4,126.2 693.3,124.6 696.2,123.1 699.1,121.7 702.0,120.4 704.9,119.2 707.8,118.0 710.7,116.9 713.6,115.9 716.5,114.9 719.4,114.0 722.3,113.2 725.2,112.4 728.1,111.6 731.0,110.9 733.9,110.3 736.8,109.6 739.7,109.1 742.6,108.5 745.5,108.0 748.4,107.5 751.3,107.1 754.2,106.6 757.1,106.2 760.0,105.8 762.9,105.5 765.8,105.2 768.7,104.8 771.6,104.6 774.5,104.3 777.4,104.0 780.3,103.8 783.2,103.5" fill="none" stroke="#8C1515" stroke-width="3"/>
  <text x="446" y="54" font-size="11.5" font-weight="600" fill="#8C1515">&#968;*(x)</text>
  <line x1="446" y1="214" x2="784" y2="214" stroke="#DFC0C0"/>
  <polygon points="446.8,214.0 446.8,213.7 449.7,213.6 452.6,213.6 455.5,213.5 458.4,213.5 461.3,213.4 464.2,213.3 467.1,213.2 470.0,213.1 472.9,213.0 475.8,212.8 478.7,212.7 481.6,212.5 484.5,212.3 487.4,212.1 490.3,211.8 493.2,211.5 496.1,211.2 499.0,210.8 501.9,210.4 504.8,209.9 507.7,209.4 510.6,208.8 513.5,208.1 516.4,207.3 519.3,206.4 522.2,205.4 525.1,204.3 528.0,203.0 530.9,201.5 533.8,199.8 536.7,198.0 539.6,195.8 542.5,193.4 545.4,190.7 548.3,187.5 551.2,184.0 554.1,180.0 557.0,175.5 559.9,170.4 562.8,164.6 565.7,158.0 568.6,166.3 571.5,173.7 574.4,180.1 577.3,185.7 580.2,190.7 583.1,195.0 586.0,198.7 588.9,201.9 591.8,204.6 594.7,207.0 597.6,208.9 600.5,210.5 603.4,211.8 606.3,212.8 609.2,213.5 612.1,213.9 615.0,214.0 617.9,213.9 620.8,213.5 623.7,212.8 626.6,211.8 629.5,210.5 632.4,208.9 635.3,207.0 638.2,204.6 641.1,201.9 644.0,198.7 646.9,195.0 649.8,190.7 652.7,185.7 655.6,180.1 658.5,173.7 661.4,166.3 664.3,158.0 667.2,164.6 670.1,170.4 673.0,175.5 675.9,180.0 678.8,184.0 681.7,187.5 684.6,190.7 687.5,193.4 690.4,195.8 693.3,198.0 696.2,199.8 699.1,201.5 702.0,203.0 704.9,204.3 707.8,205.4 710.7,206.4 713.6,207.3 716.5,208.1 719.4,208.8 722.3,209.4 725.2,209.9 728.1,210.4 731.0,210.8 733.9,211.2 736.8,211.5 739.7,211.8 742.6,212.1 745.5,212.3 748.4,212.5 751.3,212.7 754.2,212.8 757.1,213.0 760.0,213.1 762.9,213.2 765.8,213.3 768.7,213.4 771.6,213.5 774.5,213.5 777.4,213.6 780.3,213.6 783.2,213.7 783.2,214.0" fill="#8C1515" fill-opacity="0.20"/>
  <polyline points="446.8,213.7 449.7,213.6 452.6,213.6 455.5,213.5 458.4,213.5 461.3,213.4 464.2,213.3 467.1,213.2 470.0,213.1 472.9,213.0 475.8,212.8 478.7,212.7 481.6,212.5 484.5,212.3 487.4,212.1 490.3,211.8 493.2,211.5 496.1,211.2 499.0,210.8 501.9,210.4 504.8,209.9 507.7,209.4 510.6,208.8 513.5,208.1 516.4,207.3 519.3,206.4 522.2,205.4 525.1,204.3 528.0,203.0 530.9,201.5 533.8,199.8 536.7,198.0 539.6,195.8 542.5,193.4 545.4,190.7 548.3,187.5 551.2,184.0 554.1,180.0 557.0,175.5 559.9,170.4 562.8,164.6 565.7,158.0 568.6,166.3 571.5,173.7 574.4,180.1 577.3,185.7 580.2,190.7 583.1,195.0 586.0,198.7 588.9,201.9 591.8,204.6 594.7,207.0 597.6,208.9 600.5,210.5 603.4,211.8 606.3,212.8 609.2,213.5 612.1,213.9 615.0,214.0 617.9,213.9 620.8,213.5 623.7,212.8 626.6,211.8 629.5,210.5 632.4,208.9 635.3,207.0 638.2,204.6 641.1,201.9 644.0,198.7 646.9,195.0 649.8,190.7 652.7,185.7 655.6,180.1 658.5,173.7 661.4,166.3 664.3,158.0 667.2,164.6 670.1,170.4 673.0,175.5 675.9,180.0 678.8,184.0 681.7,187.5 684.6,190.7 687.5,193.4 690.4,195.8 693.3,198.0 696.2,199.8 699.1,201.5 702.0,203.0 704.9,204.3 707.8,205.4 710.7,206.4 713.6,207.3 716.5,208.1 719.4,208.8 722.3,209.4 725.2,209.9 728.1,210.4 731.0,210.8 733.9,211.2 736.8,211.5 739.7,211.8 742.6,212.1 745.5,212.3 748.4,212.5 751.3,212.7 754.2,212.8 757.1,213.0 760.0,213.1 762.9,213.2 765.8,213.3 768.7,213.4 771.6,213.5 774.5,213.5 777.4,213.6 780.3,213.6 783.2,213.7" fill="none" stroke="#8C1515" stroke-width="2.6"/>
  <circle cx="565.7" cy="214" r="6" fill="#005A64"/>
  <circle cx="664.3" cy="214" r="6" fill="#005A64"/>
  <text x="565.7" y="218" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFFFF">+</text>
  <text x="664.3" y="218" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFFFF">+</text>
  <circle cx="615" cy="214" r="4.5" fill="#8C1515"/>
  <text x="446" y="168" font-size="11.5" font-weight="600" fill="#8C1515">|&#968;*|&#178;</text>
  <text x="615" y="182" text-anchor="middle" font-size="11.5" font-weight="700" fill="#8C1515">Zero node!</text>
  <text x="615" y="234" text-anchor="middle" font-size="11.5" fill="#8C1515">Higher energy &#8594; pushes nuclei apart</text>
</svg>

- **Bonding ($\sigma$):** Smooth arch (less wiggly!) + negative cloud piles up **between** the two $+$ nuclei $\implies$ **electrostatic glue + lower energy!**
- **Antibonding ($\sigma^*$):** Sharp kink (node!) between nuclei $\implies$ nuclei see each other unshielded and repel $\implies$ **higher energy!**

---

## Why $\text{H}_2$ Bonds — and $\text{He}_2$ Falls Apart!

Pour each molecule's electrons into our two Molecular Orbitals ($\sigma$ below, $\sigma^*$ above) using **Pauli Exclusion**:

| Molecule | Total $e^-$ | Bonding $\sigma$ | Antibonding $\sigma^*$ | Bond Order | Result |
|---|---|---|---|---|---|
| **$\text{H}_2$** | $2$ | $2$ ($\uparrow\downarrow$) | $0$ (empty!) | **$1$** | Strong covalent bond! |
| **$\text{He}_2$** | $4$ | $2$ ($\uparrow\downarrow$) | $2$ ($\uparrow\downarrow$) | **$0$** | Glue cancels $\implies$ **no bond!** |

> **Simple shortcut:** $\text{Bond Order} = \tfrac{1}{2}(\text{bonding } e^- - \text{antibonding } e^-)$. Pauli Exclusion forces $\text{He}_2$'s extra electrons into $\sigma^*$, erasing the bond!

---

## From $\text{H}_2$ to Every Molecule in LIO (LCAO)

That $\phi_A \pm \phi_B$ trick isn't just a toy for $\text{H}_2$ — it is literally how **every quantum chemistry code (including LIO)** represents molecules!

- Start with a library of atom-centered building-block waves $\phi_1, \phi_2, \dots, \phi_M$ (called a **basis set**).
- Build every **Molecular Orbital** $\psi_i(\mathbf{r})$ as a weighted sum:

$$\psi_i(\mathbf{r}) = \sum_{\mu=1}^{M} C_{\mu i}\,\phi_\mu(\mathbf{r})$$

> **Sneak peek into LIO:** Finding the best mixing weights $C_{\mu i}$ is just solving a matrix eigenvalue equation — the 3D cousin of our 12-line NumPy box solver!

---

## Quick Check #3: Breaking a Bond with Light!

Suppose an $\text{H}_2$ molecule sits happily in its ground state (2 electrons in bonding $\sigma$). You zap it with high-energy UV light that kicks **1 electron** from $\sigma$ up into antibonding $\sigma^*$.

**Question:** What is the new Bond Order, and what happens to the $\text{H}_2$ molecule?

<div class="gold">

**Answer:**

Now there is $1$ bonding electron and $1$ antibonding electron: $\text{Bond Order} = \tfrac{1}{2}(1 - 1) = \mathbf{0}$! The chemical glue vanishes and the two Hydrogen atoms fly apart (**photodissociation** — the reason UV light damages molecules and causes sunburns!).

</div>

---

<!-- _class: part -->

# Part 4
## The 4 Essential Vocabulary Words You Will See Everywhere in LIO

*Occupied vs. Virtual · HOMO & LUMO · Closed-Shell (RKS) vs. Open-Shell (UKS)*

---

## Words 1 & 2: Occupied vs. Virtual, HOMO & LUMO

When LIO finishes a calculation on a molecule, it prints a sorted ladder of Molecular Orbital energies $\varepsilon_1 \le \varepsilon_2 \le \dots \le \varepsilon_M$:

- **Occupied orbitals:** The lower-energy MOs currently holding electrons.
- **Virtual orbitals:** The higher-energy empty MOs above them.
- **HOMO** (*Highest Occupied MO*): The top filled orbital — where the **most easily donated** electrons live!
- **LUMO** (*Lowest Unoccupied MO*): The bottom empty orbital — the **easiest parking spot** for an incoming electron!

> **Chemical intuition:** Almost every chemical reaction happens between one molecule's **HOMO** and another molecule's **LUMO**!

---

## Visualizing the HOMO–LUMO Gap, RKS & UKS

The energy distance $\Delta E = \varepsilon_{\text{LUMO}} - \varepsilon_{\text{HOMO}}$ is the **HOMO–LUMO gap**:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="14" y="10" width="382" height="230" rx="10" fill="#F4F9F9" stroke="#B7D7DA" stroke-width="1.5"/>
  <text x="205" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#005A64">Closed-Shell (RKS) &#8212; e.g. H&#8322;O</text>
  <line x1="115" y1="68" x2="215" y2="68" stroke="#7A979B" stroke-width="2.2" stroke-dasharray="5,3"/>
  <line x1="115" y1="100" x2="215" y2="100" stroke="#B8860B" stroke-width="2.8" stroke-dasharray="6,3"/>
  <line x1="115" y1="168" x2="215" y2="168" stroke="#005A64" stroke-width="3"/>
  <line x1="115" y1="204" x2="215" y2="204" stroke="#005A64" stroke-width="2.4"/>
  <line x1="155" y1="166" x2="155" y2="146" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="155,142 151.5,149 158.5,149" fill="#005A64"/>
  <line x1="175" y1="144" x2="175" y2="164" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="175,167 171.5,160 178.5,160" fill="#8C1515"/>
  <line x1="155" y1="202" x2="155" y2="182" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="155,178 151.5,185 158.5,185" fill="#005A64"/>
  <line x1="175" y1="180" x2="175" y2="200" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="175,203 171.5,196 178.5,196" fill="#8C1515"/>
  <text x="228" y="72" font-size="12" fill="#5C6B6D">Virtual (empty)</text>
  <text x="228" y="104" font-size="12.5" font-weight="700" fill="#B8860B">LUMO (lowest empty)</text>
  <text x="228" y="172" font-size="12.5" font-weight="700" fill="#005A64">HOMO (highest filled)</text>
  <text x="228" y="208" font-size="12" fill="#5C6B6D">Occupied (paired)</text>
  <line x1="165" y1="106" x2="165" y2="160" stroke="#B8860B" stroke-width="2"/>
  <polygon points="165,103 161,111 169,111" fill="#B8860B"/>
  <polygon points="165,163 161,155 169,155" fill="#B8860B"/>
  <text x="58" y="138" text-anchor="middle" font-size="11.5" font-weight="700" fill="#B8860B">HOMO&#8211;LUMO</text>
  <text x="58" y="152" text-anchor="middle" font-size="11.5" font-weight="700" fill="#B8860B">Gap (&#916;E)</text>
  <text x="205" y="230" text-anchor="middle" font-size="11.5" fill="#4D4F53">All electrons paired &#8594; OPEN = .false. in LIO</text>
  <rect x="424" y="10" width="382" height="230" rx="10" fill="#FDF9EE" stroke="#DFC882" stroke-width="1.5"/>
  <text x="615" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#8A6300">Open-Shell (UKS) &#8212; e.g. O&#8322; / Iron</text>
  <text x="528" y="56" text-anchor="middle" font-size="12.5" font-weight="700" fill="#005A64">&#945; (spin-up)</text>
  <text x="702" y="56" text-anchor="middle" font-size="12.5" font-weight="700" fill="#8C1515">&#946; (spin-down)</text>
  <line x1="482" y1="84" x2="574" y2="84" stroke="#7A979B" stroke-width="2" stroke-dasharray="5,3"/>
  <line x1="482" y1="126" x2="574" y2="126" stroke="#005A64" stroke-width="2.8"/>
  <line x1="482" y1="164" x2="574" y2="164" stroke="#005A64" stroke-width="2.8"/>
  <line x1="482" y1="204" x2="574" y2="204" stroke="#005A64" stroke-width="2.4"/>
  <line x1="528" y1="124" x2="528" y2="104" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="528,100 524.5,107 531.5,107" fill="#005A64"/>
  <line x1="528" y1="162" x2="528" y2="142" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="528,138 524.5,145 531.5,145" fill="#005A64"/>
  <line x1="528" y1="202" x2="528" y2="182" stroke="#005A64" stroke-width="2.2"/>
  <polygon points="528,178 524.5,185 531.5,185" fill="#005A64"/>
  <line x1="656" y1="90" x2="748" y2="90" stroke="#7A979B" stroke-width="2" stroke-dasharray="5,3"/>
  <line x1="656" y1="132" x2="748" y2="132" stroke="#B8860B" stroke-width="2.4" stroke-dasharray="5,3"/>
  <line x1="656" y1="170" x2="748" y2="170" stroke="#B8860B" stroke-width="2.4" stroke-dasharray="5,3"/>
  <line x1="656" y1="204" x2="748" y2="204" stroke="#8C1515" stroke-width="2.4"/>
  <line x1="702" y1="180" x2="702" y2="200" stroke="#8C1515" stroke-width="2.2"/>
  <polygon points="702,203 698.5,196 705.5,196" fill="#8C1515"/>
  <text x="615" y="148" text-anchor="middle" font-size="11.5" font-weight="700" fill="#8C1515">2 unpaired</text>
  <text x="615" y="163" text-anchor="middle" font-size="11.5" font-weight="700" fill="#8C1515">&#945; electrons!</text>
  <text x="615" y="230" text-anchor="middle" font-size="11.5" fill="#4D4F53">Separate &#945; &amp; &#946; ladders &#8594; OPEN = .true. in LIO</text>
</svg>

- **Huge gap** (water, glass): visible light can't kick an electron across $\implies$ **transparent & unreactive**!
- **Small gap** (dyes, chlorophyll, conjugated rings): absorbs visible light $\implies$ **vivid colors & active chemistry**!

---

## Words 3 & 4: Closed-Shell (RKS) vs. Open-Shell (UKS)

When you write a LIO input file, one of the very first choices you make is whether the molecule is **Closed-Shell** or **Open-Shell**:

| Feature | Closed-Shell (**RKS**) | Open-Shell (**UKS**) |
|---|---|---|
| **Electrons** | Every occupied MO has a paired $\uparrow\downarrow$ couple | At least one **unpaired** electron |
| **$\alpha$ vs. $\beta$ Orbitals** | Identical spatial orbitals (solve 1 matrix!) | Separate $\alpha$ and $\beta$ orbital ladders (2 matrices!) |
| **LIO Flag** | `OPEN = .false.` (default, faster) | `OPEN = .true.`, `NUNP = ...` |
| **Famous Examples** | $\text{H}_2\text{O}$, $\text{CH}_4$, ethanol, most organic molecules | $\text{O}_2$ ($2$ unpaired!), radicals, **Iron in Heme** |

> **Fun fact:** Liquid oxygen ($\text{O}_2$) sticks to a strong magnet precisely because it is **open-shell** with 2 unpaired electrons!

---

## Quick Check #4: Match the System to Its LIO Concept

Match each real-world molecule to the right concept (**RKS**, **UKS**, or **small HOMO–LUMO gap**):

1. A **water molecule** ($\text{H}_2\text{O}$, $10$ electrons, all paired, colorless).
2. An **Iron-Heme active site** in hemoglobin with $4$ unpaired $d$ electrons.
3. **$\beta$-carotene** (the pigment that makes carrots bright orange).

<div class="gold">

**Answers:**

1. $\text{H}_2\text{O}$ $\longrightarrow$ **Closed-Shell (RKS)** (`OPEN = .false.`), large HOMO–LUMO gap.

2. Iron-Heme $\longrightarrow$ **Open-Shell (UKS)** (`OPEN = .true.`, `NUNP = 4`).

3. $\beta$-carotene $\longrightarrow$ **Small HOMO–LUMO gap** (absorbs blue light, reflects orange!).

</div>

---

## Recap: Your Class 06 Minimal QM Cheat Sheet

| Term | Plain-English Translation | Why It Matters in LIO |
|---|---|---|
| **Atomic Orbital ($s, p, d$)** | 3D standing-wave cloud around an atom | Building blocks (basis functions) |
| **Spin ($\alpha/\uparrow$, $\beta/\downarrow$)** | Intrinsic 1-bit magnetic tag per electron | Gives $2$ slots per spatial orbital |
| **Pauli Exclusion** | Max $2$ opposite-spin $e^-$ per orbital | Prevents collapse; creates shells |
| **Bonding / Antibonding** | In-phase glue ($\sigma$) vs. out-of-phase node ($\sigma^*$) | Explains why bonds form or break |
| **HOMO / LUMO** | Top filled MO / bottom empty MO | Governs color & chemical reactivity |
| **RKS vs. UKS** | All paired (`OPEN=.false.`) vs. unpaired (`OPEN=.true.`) | Core LIO simulation mode switch |

---

## Light Exercises & Next Up (Class 07)

Try these three quick checks to lock in today's intuition:

1. **Paper check:** Using the $\sigma / \sigma^*$ bonding picture, predict the bond order of $\text{H}_2^+$ (1 electron) and $\text{He}_2^+$ (3 electrons). Should either hold together weakly?
2. **10-line NumPy visual:** On `x = np.linspace(-4, 4, 200)`, plot `phiA = np.exp(-np.abs(x + 0.7))` and `phiB = np.exp(-np.abs(x - 0.7))`. Plot `(phiA + phiB)**2` vs. `(phiA - phiB)**2` and spot the bonding glue vs. the antibonding node!
3. **LIO settings:** If you simulate a single neutral Nitrogen atom ($7$ electrons: $1s^2 2s^2 2p^3$), should you pick `OPEN = .false.` or `OPEN = .true.`? How many unpaired electrons (`NUNP`)?

> **Coming up in Class 07:** We solved **1 electron** easily — why do **2+ electrons** suddenly explode in difficulty, and how does **Density Functional Theory (DFT)** rescue us?
