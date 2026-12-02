---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 05: Minimal QM I (Waves & Boxes)"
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

# Class 05
## Minimal Quantum Mechanics I: Waves, Quantization & the Particle in a Box

**Foundations of Molecular Modeling** · Part II: Minimal Quantum Mechanics

*Zero prior physics required — just guitar strings, probability, and 12 lines of NumPy*

---

## Where We Are — and Today's Promise

In **Classes 01–04**, classical balls-and-springs worked wonderfully for vibrations and diffusion — until a chemical bond breaks or electrons move!

To understand chemical reactions (and what **LIO** actually computes), we need just **three small ideas** from Quantum Mechanics:

1. **Confinement makes waves discrete** (like a guitar string)
2. **Wave squared = probability** (where the electron hangs out)
3. **The Schrödinger equation is just `np.linalg.eigh(H)`**

> **No physics gatekeeping:** We will translate every scary word (*wavefunction*, *Hamiltonian*, *eigenstate*) into plain pictures and ordinary linear algebra.

---

<!-- _class: part -->

# Part 1
## Why Classical Physics Crashed at the Atomic Scale

*Two simple experiments around 1900 that broke Newton's mechanics forever*

---

## Mystery 1: Why Don't Atoms Instantly Collapse?

Suppose you try to model a Hydrogen atom using classical physics: a tiny negative electron orbiting a positive nucleus like Earth around the Sun.

- In classical electromagnetism, **any accelerating charge radiates light** and loses energy.
- Moving in a circle *is* continuous acceleration!
- So a classical electron should radiate away all its energy and **spiral straight into the nucleus in $10^{-11}\text{ s}$**.

<div class="warn">

**The paradox:** Classical physics predicts that every atom in your chair should vanish in a flash of light in one hundred-billionth of a second. Clearly, electrons do *not* behave like tiny classical marbles!

</div>

---

## Mystery 2: The Atomic Barcode

Heat up Hydrogen or Neon gas in a glass tube and look through a prism: you do **not** see a smooth rainbow — you see a razor-sharp **barcode** of exact colors!

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="rainbow" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#6B21A8"/>
      <stop offset="22%" stop-color="#2563EB"/>
      <stop offset="45%" stop-color="#06B6D4"/>
      <stop offset="68%" stop-color="#22C55E"/>
      <stop offset="85%" stop-color="#F59E0B"/>
      <stop offset="100%" stop-color="#DC2626"/>
    </linearGradient>
  </defs>
  <rect x="12" y="10" width="325" height="230" rx="10" fill="#FDF4F4" stroke="#E7C5C5" stroke-width="1.5"/>
  <text x="175" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#8C1515">Mystery 1: Classical Collapse</text>
  <polyline points="247.0,138.0 246.3,144.5 245.1,150.9 243.2,157.1 240.9,163.1 238.0,168.8 234.6,174.2 230.8,179.2 226.5,183.9 221.9,188.1 216.9,191.8 211.7,195.1 206.2,197.8 200.5,200.1 194.6,201.8 188.7,202.9 182.7,203.5 176.7,203.6 170.8,203.1 164.9,202.0 159.2,200.5 153.8,198.5 148.5,195.9 143.6,193.0 138.9,189.6 134.6,185.8 130.7,181.7 127.2,177.2 124.2,172.5 121.6,167.6 119.5,162.5 117.8,157.2 116.7,151.8 116.1,146.4 115.9,141.0 116.3,135.7 117.1,130.4 118.4,125.3 120.1,120.3 122.3,115.5 124.9,111.0 127.9,106.8 131.2,102.9 134.8,99.3 138.8,96.1 142.9,93.3 147.3,90.9 151.9,88.9 156.5,87.4 161.3,86.3 166.1,85.6 170.9,85.4 175.7,85.6 180.4,86.3 185.0,87.4 189.5,88.8 193.7,90.7 197.8,92.9 201.6,95.5 205.1,98.4 208.3,101.6 211.2,105.0 213.7,108.7 215.9,112.5 217.7,116.5 219.2,120.6 220.2,124.8 220.8,129.0 221.1,133.2 221.0,137.5 220.4,141.6 219.6,145.6 218.3,149.6 216.7,153.3 214.8,156.9 212.6,160.2 210.1,163.3 207.4,166.2 204.5,168.7 201.3,171.0 198.0,172.9 194.6,174.5 191.0,175.8 187.4,176.7 183.8,177.3 180.1,177.6 176.5,177.5 172.9,177.1 169.4,176.4 166.1,175.4 162.8,174.0 159.8,172.4 156.9,170.6 154.2,168.5 151.8,166.2 149.6,163.7 147.6,161.0 146.0,158.2 144.6,155.3 143.5,152.3 142.7,149.3 142.1,146.2 141.9,143.1 141.9,140.1 142.3,137.1 142.8,134.2 143.7,131.3 144.8,128.6 146.1,126.1 147.7,123.7 149.4,121.5 151.3,119.4 153.3,117.6 155.5,116.0 157.8,114.7 160.2,113.5 162.7,112.6 165.1,112.0 167.7,111.5 170.2,111.3 172.6,111.4 175.1,111.7 177.4,112.1 179.7,112.8 181.8,113.7 183.9,114.8 185.8,116.1 187.5,117.4 189.1,119.0 190.5,120.6 191.8,122.3 192.8,124.2 193.7,126.0 194.4,128.0 194.8,129.9 195.1,131.9 195.2,133.8 195.2,135.7 194.9,137.5 194.5,139.3 193.9,141.0 193.2,142.6 192.4,144.1 191.4,145.5 190.3,146.8 189.1,147.9 187.9,148.9 186.6,149.8 185.2,150.5 183.8,151.1 182.4,151.5 181.0,151.8 179.6,151.9 178.3,151.9 176.9,151.8 175.7,151.5 174.5,151.1 173.3,150.6 172.3,150.1 171.3,149.4" fill="none" stroke="#8C1515" stroke-width="2" stroke-dasharray="5,3"/>
  <circle cx="175" cy="138" r="11" fill="#005A64"/>
  <text x="175" y="143" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF">+</text>
  <circle cx="247.0" cy="138.0" r="7" fill="#B8860B"/>
  <text x="261.0" y="142.0" font-size="12" font-weight="700" fill="#B8860B">e&#8315;</text>
  <text x="175" y="226" text-anchor="middle" font-size="12" fill="#5A2A2A">Classical math: crash in 10&#8315;&#185;&#185; s!</text>
  <rect x="358" y="10" width="450" height="230" rx="10" fill="#F4F9F9" stroke="#C7DFE2" stroke-width="1.5"/>
  <text x="583" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#005A64">Mystery 2: Hydrogen&#39;s Sharp "Barcode"</text>
  <text x="380" y="64" font-size="12" font-weight="600" fill="#4D4F53">Classical expectation (smooth rainbow):</text>
  <rect x="380" y="72" width="406" height="36" rx="4" fill="url(#rainbow)"/>
  <text x="380" y="136" font-size="12" font-weight="600" fill="#005A64">Real Hydrogen gas (only exact colors!):</text>
  <rect x="380" y="144" width="406" height="44" rx="4" fill="#151B1E"/>
  <line x1="422" y1="145" x2="422" y2="187" stroke="#8B5CF6" stroke-width="3.5"/>
  <line x1="458" y1="145" x2="458" y2="187" stroke="#3B82F6" stroke-width="3.5"/>
  <line x1="538" y1="145" x2="538" y2="187" stroke="#06B6D4" stroke-width="4"/>
  <line x1="726" y1="145" x2="726" y2="187" stroke="#EF4444" stroke-width="4.5"/>
  <text x="422" y="205" text-anchor="middle" font-size="11" fill="#5C6B6D">410 nm</text>
  <text x="458" y="205" text-anchor="middle" font-size="11" fill="#5C6B6D">434</text>
  <text x="538" y="205" text-anchor="middle" font-size="11" fill="#5C6B6D">486 nm</text>
  <text x="726" y="205" text-anchor="middle" font-size="11" fill="#5C6B6D">656 nm</text>
  <text x="583" y="226" text-anchor="middle" font-size="12" fill="#005A64">Discrete colors &#8658; only discrete energies allowed!</text>
</svg>

- Every element has its own unique color barcode (how astronomers identify stars!).
- If electrons could orbit at *any* energy, atoms would glow with *every* color smoothly.

---

## Quick Check #1: Reading the Atomic Barcode

Hot Hydrogen gas emits bright red light at $656\text{ nm}$ and cyan light at $486\text{ nm}$, with **complete darkness** in between.

**Question:** What does this single observation tell us about the energies an electron is allowed to have inside an atom?

<div class="gold">

**Think first, then check:**

Each photon of light carries away the energy difference when an electron drops from a higher state to a lower state. Because only *specific* colors appear, electrons can only occupy **discrete, stepped energy levels** — never in between!

</div>

---

<!-- _class: part -->

# Part 2
## Big Idea #1 — Electrons Behave Like Standing Waves

*Why tying down a wave automatically creates discrete numbers*

---

## The Guitar String Analogy

Imagine plucking a guitar string clamped firmly at both ends ($x = 0$ and $x = L$).

- Because the ends **cannot move**, the wave amplitude must be **zero at both walls**.
- A random sloppy wiggle hits the wall out of sync and instantly cancels itself out!
- Only clean **standing waves** that fit an exact integer number of half-wavelengths survive:

$$L = n \cdot \frac{\lambda_n}{2}, \qquad n = 1, 2, 3, \dots$$

> **The Big Insight:** **Confinement automatically creates quantization!** Nobody had to "invent" discrete integers $n$ — the walls forced them.

---

## A Trapped Electron in a 1D Box

Now put a single electron inside a tiny 1D box with impenetrable walls at $x = 0$ and $x = L$ (our "Particle in a Box"). Its allowed wave patterns look **identical** to a guitar string!

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="120" y="18" width="500" height="214" fill="#F4F9F9"/>
  <rect x="108" y="18" width="12" height="214" fill="#005A64"/>
  <rect x="620" y="18" width="12" height="214" fill="#005A64"/>
  <text x="114" y="246" text-anchor="middle" font-size="12" font-weight="700" fill="#005A64">x = 0</text>
  <text x="626" y="246" text-anchor="middle" font-size="12" font-weight="700" fill="#005A64">x = L</text>
  <line x1="120" y1="198" x2="620" y2="198" stroke="#BDD6D9" stroke-width="1.2" stroke-dasharray="4,4"/>
  <line x1="120" y1="128" x2="620" y2="128" stroke="#BDD6D9" stroke-width="1.2" stroke-dasharray="4,4"/>
  <line x1="120" y1="58" x2="620" y2="58" stroke="#BDD6D9" stroke-width="1.2" stroke-dasharray="4,4"/>
  <polyline points="120.0,198.0 125.6,197.1 131.2,196.2 136.9,195.4 142.5,194.5 148.1,193.6 153.7,192.7 159.3,191.9 164.9,191.0 170.6,190.2 176.2,189.4 181.8,188.5 187.4,187.7 193.0,186.9 198.7,186.1 204.3,185.4 209.9,184.6 215.5,183.9 221.1,183.2 226.7,182.5 232.4,181.8 238.0,181.1 243.6,180.5 249.2,179.9 254.8,179.3 260.4,178.7 266.1,178.1 271.7,177.6 277.3,177.1 282.9,176.6 288.5,176.2 294.2,175.8 299.8,175.4 305.4,175.0 311.0,174.7 316.6,174.4 322.2,174.1 327.9,173.9 333.5,173.7 339.1,173.5 344.7,173.3 350.3,173.2 356.0,173.1 361.6,173.0 367.2,173.0 372.8,173.0 378.4,173.0 384.0,173.1 389.7,173.2 395.3,173.3 400.9,173.5 406.5,173.7 412.1,173.9 417.8,174.1 423.4,174.4 429.0,174.7 434.6,175.0 440.2,175.4 445.8,175.8 451.5,176.2 457.1,176.6 462.7,177.1 468.3,177.6 473.9,178.1 479.6,178.7 485.2,179.3 490.8,179.9 496.4,180.5 502.0,181.1 507.6,181.8 513.3,182.5 518.9,183.2 524.5,183.9 530.1,184.6 535.7,185.4 541.3,186.1 547.0,186.9 552.6,187.7 558.2,188.5 563.8,189.4 569.4,190.2 575.1,191.0 580.7,191.9 586.3,192.7 591.9,193.6 597.5,194.5 603.1,195.4 608.8,196.2 614.4,197.1 620.0,198.0" fill="none" stroke="#005A64" stroke-width="3.2"/>
  <polyline points="120.0,128.0 125.6,126.2 131.2,124.5 136.9,122.7 142.5,121.0 148.1,119.4 153.7,117.7 159.3,116.1 164.9,114.6 170.6,113.2 176.2,111.8 181.8,110.5 187.4,109.3 193.0,108.1 198.7,107.1 204.3,106.2 209.9,105.4 215.5,104.7 221.1,104.1 226.7,103.7 232.4,103.3 238.0,103.1 243.6,103.0 249.2,103.0 254.8,103.2 260.4,103.5 266.1,103.9 271.7,104.4 277.3,105.0 282.9,105.8 288.5,106.6 294.2,107.6 299.8,108.7 305.4,109.9 311.0,111.1 316.6,112.5 322.2,113.9 327.9,115.4 333.5,116.9 339.1,118.5 344.7,120.2 350.3,121.9 356.0,123.6 361.6,125.4 367.2,127.1 372.8,128.9 378.4,130.6 384.0,132.4 389.7,134.1 395.3,135.8 400.9,137.5 406.5,139.1 412.1,140.6 417.8,142.1 423.4,143.5 429.0,144.9 434.6,146.1 440.2,147.3 445.8,148.4 451.5,149.4 457.1,150.2 462.7,151.0 468.3,151.6 473.9,152.1 479.6,152.5 485.2,152.8 490.8,153.0 496.4,153.0 502.0,152.9 507.6,152.7 513.3,152.3 518.9,151.9 524.5,151.3 530.1,150.6 535.7,149.8 541.3,148.9 547.0,147.9 552.6,146.7 558.2,145.5 563.8,144.2 569.4,142.8 575.1,141.4 580.7,139.9 586.3,138.3 591.9,136.6 597.5,135.0 603.1,133.3 608.8,131.5 614.4,129.8 620.0,128.0" fill="none" stroke="#007A87" stroke-width="3.2"/>
  <polyline points="120.0,58.0 125.6,55.4 131.2,52.7 136.9,50.2 142.5,47.7 148.1,45.4 153.7,43.2 159.3,41.1 164.9,39.3 170.6,37.6 176.2,36.2 181.8,35.0 187.4,34.1 193.0,33.5 198.7,33.1 204.3,33.0 209.9,33.2 215.5,33.7 221.1,34.4 226.7,35.4 232.4,36.6 238.0,38.1 243.6,39.9 249.2,41.8 254.8,43.9 260.4,46.1 266.1,48.5 271.7,51.0 277.3,53.6 282.9,56.2 288.5,58.9 294.2,61.5 299.8,64.1 305.4,66.6 311.0,69.1 316.6,71.4 322.2,73.5 327.9,75.5 333.5,77.3 339.1,78.9 344.7,80.2 350.3,81.3 356.0,82.1 361.6,82.7 367.2,83.0 372.8,83.0 378.4,82.7 384.0,82.1 389.7,81.3 395.3,80.2 400.9,78.9 406.5,77.3 412.1,75.5 417.8,73.5 423.4,71.4 429.0,69.1 434.6,66.6 440.2,64.1 445.8,61.5 451.5,58.9 457.1,56.2 462.7,53.6 468.3,51.0 473.9,48.5 479.6,46.1 485.2,43.9 490.8,41.8 496.4,39.9 502.0,38.1 507.6,36.6 513.3,35.4 518.9,34.4 524.5,33.7 530.1,33.2 535.7,33.0 541.3,33.1 547.0,33.5 552.6,34.1 558.2,35.0 563.8,36.2 569.4,37.6 575.1,39.3 580.7,41.1 586.3,43.2 591.9,45.4 597.5,47.7 603.1,50.2 608.8,52.7 614.4,55.4 620.0,58.0" fill="none" stroke="#B8860B" stroke-width="3.2"/>
  <circle cx="370.0" cy="128" r="4.5" fill="#8C1515"/>
  <circle cx="286.7" cy="58" r="4.5" fill="#8C1515"/>
  <circle cx="453.3" cy="58" r="4.5" fill="#8C1515"/>
  <text x="20" y="203" font-size="14" font-weight="700" fill="#005A64">n = 1</text>
  <text x="20" y="133" font-size="14" font-weight="700" fill="#007A87">n = 2</text>
  <text x="20" y="63" font-size="14" font-weight="700" fill="#B8860B">n = 3</text>
  <text x="646" y="194" font-size="13" font-weight="700" fill="#005A64">E = E&#8321;</text>
  <text x="646" y="210" font-size="11.5" fill="#5C6B6D">0 interior nodes</text>
  <text x="646" y="124" font-size="13" font-weight="700" fill="#007A87">E = 4 E&#8321;</text>
  <text x="646" y="140" font-size="11.5" fill="#8C1515">1 node (red dot)</text>
  <text x="646" y="54" font-size="13" font-weight="700" fill="#B8860B">E = 9 E&#8321;</text>
  <text x="646" y="70" font-size="11.5" fill="#8C1515">2 nodes (red dots)</text>
  <text x="370" y="246" text-anchor="middle" font-size="12" fill="#4D4F53">Pinned ends force &#955;&#8345; = 2L / n &#8594; only integer n fit!</text>
</svg>

- **$n = 1$** (ground state): one smooth arch, zero interior crossings (**nodes**).
- **$n = 2, 3, \dots$** (excited states): more wiggles, more nodes, and sharply higher energy!

---

## Standing Waves Solve Both Mysteries at Once!

Look how cleanly one single idea fixes both classical disasters:

| Classical Mystery | Standing-Wave Explanation |
|---|---|
| **Why don't atoms collapse?** | There is a lowest standing wave ($n = 1$) with a finite size — there is **no smaller wave** to spiral down into! |
| **Why sharp barcode colors?** | Electrons can only jump between discrete patterns $n_{\text{high}} \to n_{\text{low}}$, emitting one exact energy packet: $\Delta E = E_{\text{high}} - E_{\text{low}}$. |

> **Remember this:** At the atomic scale, electrons are not tiny marbles buzzing along tracks — they are **confined standing waves**.

---

<!-- _class: part -->

# Part 3
## Big Idea #2 — What IS the Wavefunction $\psi(x)$?

*Zero mysticism: just a wave height whose square is a probability distribution*

---

## Demystifying $\psi(x)$: Forget the Sci-Fi Mysticism

You will see the Greek letter $\psi(x)$ (*psi*, called the **wavefunction**) on almost every page of quantum chemistry. What *is* it?

- At every point $x$, $\psi(x)$ is just a **number** — the height of the standing wave.
- Just like a guitar string can swing up or down, $\psi(x)$ can be **positive ($+$) or negative ($-$)**.
- **Max Born's Rule (1926):** Square it to get the **probability density** of finding the electron near $x$:

$$P(x) = \lvert\psi(x)\rvert^2$$

> **Why keep the sign of $\psi(x)$ if we square it?** Because when two waves overlap (like two atoms forming a chemical bond in Class 06!), $+$ and $-$ signs can **add** or **cancel**!

---

## Wave Amplitude $\psi_n(x)$ vs. Probability $\lvert\psi_n(x)\rvert^2$

Notice how squaring turns every negative trough into a positive probability peak — while places where $\psi_n(x) = 0$ stay **zero-probability nodes**:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <text x="210" y="22" text-anchor="middle" font-size="14" font-weight="700" fill="#005A64">Wave Amplitude &#968;&#8345;(x)  (+ and &#8722;)</text>
  <text x="610" y="22" text-anchor="middle" font-size="14" font-weight="700" fill="#B8860B">Probability Density |&#968;&#8345;(x)|&#178;  (&#8805; 0)</text>
  <line x1="55" y1="32" x2="55" y2="232" stroke="#005A64" stroke-width="2.5"/>
  <line x1="365" y1="32" x2="365" y2="232" stroke="#005A64" stroke-width="2.5"/>
  <line x1="455" y1="32" x2="455" y2="232" stroke="#005A64" stroke-width="2.5"/>
  <line x1="765" y1="32" x2="765" y2="232" stroke="#005A64" stroke-width="2.5"/>
  <line x1="55" y1="206" x2="365" y2="206" stroke="#C5D9DC" stroke-dasharray="3,3"/>
  <line x1="55" y1="134" x2="365" y2="134" stroke="#C5D9DC" stroke-dasharray="3,3"/>
  <line x1="55" y1="62" x2="365" y2="62" stroke="#C5D9DC" stroke-dasharray="3,3"/>
  <line x1="455" y1="224" x2="765" y2="224" stroke="#C5D9DC"/>
  <line x1="455" y1="152" x2="765" y2="152" stroke="#C5D9DC"/>
  <line x1="455" y1="80" x2="765" y2="80" stroke="#C5D9DC"/>
  <polyline points="55.0,206.0 58.5,205.2 62.0,204.4 65.4,203.7 68.9,202.9 72.4,202.1 75.9,201.4 79.4,200.6 82.9,199.9 86.3,199.1 89.8,198.4 93.3,197.7 96.8,197.0 100.3,196.3 103.8,195.6 107.2,194.9 110.7,194.2 114.2,193.6 117.7,192.9 121.2,192.3 124.7,191.7 128.1,191.1 131.6,190.6 135.1,190.0 138.6,189.5 142.1,189.0 145.6,188.5 149.0,188.1 152.5,187.6 156.0,187.2 159.5,186.8 163.0,186.5 166.5,186.1 169.9,185.8 173.4,185.5 176.9,185.2 180.4,185.0 183.9,184.8 187.4,184.6 190.8,184.4 194.3,184.3 197.8,184.2 201.3,184.1 204.8,184.0 208.3,184.0 211.7,184.0 215.2,184.0 218.7,184.1 222.2,184.2 225.7,184.3 229.2,184.4 232.6,184.6 236.1,184.8 239.6,185.0 243.1,185.2 246.6,185.5 250.1,185.8 253.5,186.1 257.0,186.5 260.5,186.8 264.0,187.2 267.5,187.6 271.0,188.1 274.4,188.5 277.9,189.0 281.4,189.5 284.9,190.0 288.4,190.6 291.9,191.1 295.3,191.7 298.8,192.3 302.3,192.9 305.8,193.6 309.3,194.2 312.8,194.9 316.2,195.6 319.7,196.3 323.2,197.0 326.7,197.7 330.2,198.4 333.7,199.1 337.1,199.9 340.6,200.6 344.1,201.4 347.6,202.1 351.1,202.9 354.6,203.7 358.0,204.4 361.5,205.2 365.0,206.0" fill="none" stroke="#005A64" stroke-width="2.8"/>
  <polyline points="55.0,134.0 58.5,132.4 62.0,130.9 65.4,129.4 68.9,127.9 72.4,126.4 75.9,125.0 79.4,123.6 82.9,122.2 86.3,120.9 89.8,119.7 93.3,118.6 96.8,117.5 100.3,116.5 103.8,115.6 107.2,114.8 110.7,114.1 114.2,113.5 117.7,113.0 121.2,112.6 124.7,112.3 128.1,112.1 131.6,112.0 135.1,112.0 138.6,112.2 142.1,112.4 145.6,112.8 149.0,113.2 152.5,113.8 156.0,114.5 159.5,115.2 163.0,116.1 166.5,117.0 169.9,118.0 173.4,119.1 176.9,120.3 180.4,121.6 183.9,122.9 187.4,124.3 190.8,125.7 194.3,127.1 197.8,128.6 201.3,130.1 204.8,131.7 208.3,133.2 211.7,134.8 215.2,136.3 218.7,137.9 222.2,139.4 225.7,140.9 229.2,142.3 232.6,143.7 236.1,145.1 239.6,146.4 243.1,147.7 246.6,148.9 250.1,150.0 253.5,151.0 257.0,151.9 260.5,152.8 264.0,153.5 267.5,154.2 271.0,154.8 274.4,155.2 277.9,155.6 281.4,155.8 284.9,156.0 288.4,156.0 291.9,155.9 295.3,155.7 298.8,155.4 302.3,155.0 305.8,154.5 309.3,153.9 312.8,153.2 316.2,152.4 319.7,151.5 323.2,150.5 326.7,149.4 330.2,148.3 333.7,147.1 337.1,145.8 340.6,144.4 344.1,143.0 347.6,141.6 351.1,140.1 354.6,138.6 358.0,137.1 361.5,135.6 365.0,134.0" fill="none" stroke="#005A64" stroke-width="2.8"/>
  <polyline points="55.0,62.0 58.5,59.7 62.0,57.4 65.4,55.1 68.9,53.0 72.4,50.9 75.9,48.9 79.4,47.1 82.9,45.5 86.3,44.1 89.8,42.8 93.3,41.8 96.8,41.0 100.3,40.4 103.8,40.1 107.2,40.0 110.7,40.2 114.2,40.6 117.7,41.2 121.2,42.1 124.7,43.2 128.1,44.5 131.6,46.0 135.1,47.7 138.6,49.6 142.1,51.6 145.6,53.7 149.0,55.9 152.5,58.1 156.0,60.4 159.5,62.8 163.0,65.1 166.5,67.4 169.9,69.6 173.4,71.7 176.9,73.8 180.4,75.7 183.9,77.4 187.4,79.0 190.8,80.4 194.3,81.5 197.8,82.5 201.3,83.2 204.8,83.7 208.3,84.0 211.7,84.0 215.2,83.7 218.7,83.2 222.2,82.5 225.7,81.5 229.2,80.4 232.6,79.0 236.1,77.4 239.6,75.7 243.1,73.8 246.6,71.7 250.1,69.6 253.5,67.4 257.0,65.1 260.5,62.8 264.0,60.4 267.5,58.1 271.0,55.9 274.4,53.7 277.9,51.6 281.4,49.6 284.9,47.7 288.4,46.0 291.9,44.5 295.3,43.2 298.8,42.1 302.3,41.2 305.8,40.6 309.3,40.2 312.8,40.0 316.2,40.1 319.7,40.4 323.2,41.0 326.7,41.8 330.2,42.8 333.7,44.1 337.1,45.5 340.6,47.1 344.1,48.9 347.6,50.9 351.1,53.0 354.6,55.1 358.0,57.4 361.5,59.7 365.0,62.0" fill="none" stroke="#005A64" stroke-width="2.8"/>
  <polygon points="455.0,224.0 455.0,224.0 458.5,224.0 462.0,223.8 465.4,223.6 468.9,223.2 472.4,222.8 475.9,222.3 479.4,221.7 482.9,221.0 486.3,220.3 489.8,219.5 493.3,218.6 496.8,217.6 500.3,216.5 503.8,215.5 507.2,214.3 510.7,213.1 514.2,211.9 517.7,210.6 521.2,209.3 524.7,208.0 528.1,206.7 531.6,205.3 535.1,204.0 538.6,202.7 542.1,201.3 545.6,200.0 549.0,198.7 552.5,197.5 556.0,196.3 559.5,195.1 563.0,194.0 566.5,192.9 569.9,191.9 573.4,191.0 576.9,190.1 580.4,189.3 583.9,188.6 587.4,188.0 590.8,187.4 594.3,187.0 597.8,186.6 601.3,186.3 604.8,186.1 608.3,186.0 611.7,186.0 615.2,186.1 618.7,186.3 622.2,186.6 625.7,187.0 629.2,187.4 632.6,188.0 636.1,188.6 639.6,189.3 643.1,190.1 646.6,191.0 650.1,191.9 653.5,192.9 657.0,194.0 660.5,195.1 664.0,196.3 667.5,197.5 671.0,198.7 674.4,200.0 677.9,201.3 681.4,202.7 684.9,204.0 688.4,205.3 691.9,206.7 695.3,208.0 698.8,209.3 702.3,210.6 705.8,211.9 709.3,213.1 712.8,214.3 716.2,215.5 719.7,216.5 723.2,217.6 726.7,218.6 730.2,219.5 733.7,220.3 737.1,221.0 740.6,221.7 744.1,222.3 747.6,222.8 751.1,223.2 754.6,223.6 758.0,223.8 761.5,224.0 765.0,224.0 765.0,224.0" fill="#B8860B" fill-opacity="0.22"/>
  <polyline points="455.0,224.0 458.5,224.0 462.0,223.8 465.4,223.6 468.9,223.2 472.4,222.8 475.9,222.3 479.4,221.7 482.9,221.0 486.3,220.3 489.8,219.5 493.3,218.6 496.8,217.6 500.3,216.5 503.8,215.5 507.2,214.3 510.7,213.1 514.2,211.9 517.7,210.6 521.2,209.3 524.7,208.0 528.1,206.7 531.6,205.3 535.1,204.0 538.6,202.7 542.1,201.3 545.6,200.0 549.0,198.7 552.5,197.5 556.0,196.3 559.5,195.1 563.0,194.0 566.5,192.9 569.9,191.9 573.4,191.0 576.9,190.1 580.4,189.3 583.9,188.6 587.4,188.0 590.8,187.4 594.3,187.0 597.8,186.6 601.3,186.3 604.8,186.1 608.3,186.0 611.7,186.0 615.2,186.1 618.7,186.3 622.2,186.6 625.7,187.0 629.2,187.4 632.6,188.0 636.1,188.6 639.6,189.3 643.1,190.1 646.6,191.0 650.1,191.9 653.5,192.9 657.0,194.0 660.5,195.1 664.0,196.3 667.5,197.5 671.0,198.7 674.4,200.0 677.9,201.3 681.4,202.7 684.9,204.0 688.4,205.3 691.9,206.7 695.3,208.0 698.8,209.3 702.3,210.6 705.8,211.9 709.3,213.1 712.8,214.3 716.2,215.5 719.7,216.5 723.2,217.6 726.7,218.6 730.2,219.5 733.7,220.3 737.1,221.0 740.6,221.7 744.1,222.3 747.6,222.8 751.1,223.2 754.6,223.6 758.0,223.8 761.5,224.0 765.0,224.0" fill="none" stroke="#B8860B" stroke-width="2.8"/>
  <polygon points="455.0,152.0 455.0,152.0 458.5,151.8 462.0,151.2 465.4,150.3 468.9,149.0 472.4,147.5 475.9,145.6 479.4,143.5 482.9,141.1 486.3,138.6 489.8,136.0 493.3,133.3 496.8,130.7 500.3,128.0 503.8,125.5 507.2,123.1 510.7,120.9 514.2,119.0 517.7,117.3 521.2,116.0 524.7,115.0 528.1,114.3 531.6,114.0 535.1,114.1 538.6,114.6 542.1,115.4 545.6,116.6 549.0,118.1 552.5,119.9 556.0,122.0 559.5,124.3 563.0,126.7 566.5,129.3 569.9,132.0 573.4,134.7 576.9,137.3 580.4,139.9 583.9,142.3 587.4,144.5 590.8,146.6 594.3,148.3 597.8,149.7 601.3,150.8 604.8,151.6 608.3,152.0 611.7,152.0 615.2,151.6 618.7,150.8 622.2,149.7 625.7,148.3 629.2,146.6 632.6,144.5 636.1,142.3 639.6,139.9 643.1,137.3 646.6,134.7 650.1,132.0 653.5,129.3 657.0,126.7 660.5,124.3 664.0,122.0 667.5,119.9 671.0,118.1 674.4,116.6 677.9,115.4 681.4,114.6 684.9,114.1 688.4,114.0 691.9,114.3 695.3,115.0 698.8,116.0 702.3,117.3 705.8,119.0 709.3,120.9 712.8,123.1 716.2,125.5 719.7,128.0 723.2,130.7 726.7,133.3 730.2,136.0 733.7,138.6 737.1,141.1 740.6,143.5 744.1,145.6 747.6,147.5 751.1,149.0 754.6,150.3 758.0,151.2 761.5,151.8 765.0,152.0 765.0,152.0" fill="#B8860B" fill-opacity="0.22"/>
  <polyline points="455.0,152.0 458.5,151.8 462.0,151.2 465.4,150.3 468.9,149.0 472.4,147.5 475.9,145.6 479.4,143.5 482.9,141.1 486.3,138.6 489.8,136.0 493.3,133.3 496.8,130.7 500.3,128.0 503.8,125.5 507.2,123.1 510.7,120.9 514.2,119.0 517.7,117.3 521.2,116.0 524.7,115.0 528.1,114.3 531.6,114.0 535.1,114.1 538.6,114.6 542.1,115.4 545.6,116.6 549.0,118.1 552.5,119.9 556.0,122.0 559.5,124.3 563.0,126.7 566.5,129.3 569.9,132.0 573.4,134.7 576.9,137.3 580.4,139.9 583.9,142.3 587.4,144.5 590.8,146.6 594.3,148.3 597.8,149.7 601.3,150.8 604.8,151.6 608.3,152.0 611.7,152.0 615.2,151.6 618.7,150.8 622.2,149.7 625.7,148.3 629.2,146.6 632.6,144.5 636.1,142.3 639.6,139.9 643.1,137.3 646.6,134.7 650.1,132.0 653.5,129.3 657.0,126.7 660.5,124.3 664.0,122.0 667.5,119.9 671.0,118.1 674.4,116.6 677.9,115.4 681.4,114.6 684.9,114.1 688.4,114.0 691.9,114.3 695.3,115.0 698.8,116.0 702.3,117.3 705.8,119.0 709.3,120.9 712.8,123.1 716.2,125.5 719.7,128.0 723.2,130.7 726.7,133.3 730.2,136.0 733.7,138.6 737.1,141.1 740.6,143.5 744.1,145.6 747.6,147.5 751.1,149.0 754.6,150.3 758.0,151.2 761.5,151.8 765.0,152.0" fill="none" stroke="#B8860B" stroke-width="2.8"/>
  <polygon points="455.0,80.0 455.0,80.0 458.5,79.6 462.0,78.3 465.4,76.3 468.9,73.6 472.4,70.3 475.9,66.6 479.4,62.7 482.9,58.7 486.3,54.7 489.8,51.1 493.3,47.9 496.8,45.3 500.3,43.4 503.8,42.3 507.2,42.0 510.7,42.6 514.2,44.0 517.7,46.1 521.2,48.9 524.7,52.3 528.1,56.0 531.6,60.0 535.1,64.0 538.6,67.9 542.1,71.5 545.6,74.6 549.0,77.0 552.5,78.8 556.0,79.8 559.5,80.0 563.0,79.2 566.5,77.7 569.9,75.5 573.4,72.5 576.9,69.1 580.4,65.3 583.9,61.3 587.4,57.3 590.8,53.5 594.3,50.0 597.8,47.0 601.3,44.6 604.8,43.0 608.3,42.1 611.7,42.1 615.2,43.0 618.7,44.6 622.2,47.0 625.7,50.0 629.2,53.5 632.6,57.3 636.1,61.3 639.6,65.3 643.1,69.1 646.6,72.5 650.1,75.5 653.5,77.7 657.0,79.2 660.5,80.0 664.0,79.8 667.5,78.8 671.0,77.0 674.4,74.6 677.9,71.5 681.4,67.9 684.9,64.0 688.4,60.0 691.9,56.0 695.3,52.3 698.8,48.9 702.3,46.1 705.8,44.0 709.3,42.6 712.8,42.0 716.2,42.3 719.7,43.4 723.2,45.3 726.7,47.9 730.2,51.1 733.7,54.7 737.1,58.7 740.6,62.7 744.1,66.6 747.6,70.3 751.1,73.6 754.6,76.3 758.0,78.3 761.5,79.6 765.0,80.0 765.0,80.0" fill="#B8860B" fill-opacity="0.22"/>
  <polyline points="455.0,80.0 458.5,79.6 462.0,78.3 465.4,76.3 468.9,73.6 472.4,70.3 475.9,66.6 479.4,62.7 482.9,58.7 486.3,54.7 489.8,51.1 493.3,47.9 496.8,45.3 500.3,43.4 503.8,42.3 507.2,42.0 510.7,42.6 514.2,44.0 517.7,46.1 521.2,48.9 524.7,52.3 528.1,56.0 531.6,60.0 535.1,64.0 538.6,67.9 542.1,71.5 545.6,74.6 549.0,77.0 552.5,78.8 556.0,79.8 559.5,80.0 563.0,79.2 566.5,77.7 569.9,75.5 573.4,72.5 576.9,69.1 580.4,65.3 583.9,61.3 587.4,57.3 590.8,53.5 594.3,50.0 597.8,47.0 601.3,44.6 604.8,43.0 608.3,42.1 611.7,42.1 615.2,43.0 618.7,44.6 622.2,47.0 625.7,50.0 629.2,53.5 632.6,57.3 636.1,61.3 639.6,65.3 643.1,69.1 646.6,72.5 650.1,75.5 653.5,77.7 657.0,79.2 660.5,80.0 664.0,79.8 667.5,78.8 671.0,77.0 674.4,74.6 677.9,71.5 681.4,67.9 684.9,64.0 688.4,60.0 691.9,56.0 695.3,52.3 698.8,48.9 702.3,46.1 705.8,44.0 709.3,42.6 712.8,42.0 716.2,42.3 719.7,43.4 723.2,45.3 726.7,47.9 730.2,51.1 733.7,54.7 737.1,58.7 740.6,62.7 744.1,66.6 747.6,70.3 751.1,73.6 754.6,76.3 758.0,78.3 761.5,79.6 765.0,80.0" fill="none" stroke="#B8860B" stroke-width="2.8"/>
  <circle cx="610" cy="152" r="4.5" fill="#8C1515"/>
  <circle cx="558.3" cy="80" r="4.5" fill="#8C1515"/>
  <circle cx="661.7" cy="80" r="4.5" fill="#8C1515"/>
  <text x="135" y="123" font-size="13" font-weight="700" fill="#005A64">+</text>
  <text x="285" y="152" font-size="14" font-weight="700" fill="#8C1515">&#8722;</text>
  <text x="16" y="210" font-size="13" font-weight="700" fill="#005A64">n=1</text>
  <text x="16" y="138" font-size="13" font-weight="700" fill="#005A64">n=2</text>
  <text x="16" y="66" font-size="13" font-weight="700" fill="#005A64">n=3</text>
  <text x="410" y="138" text-anchor="middle" font-size="22" font-weight="700" fill="#5C6B6D">&#8594;</text>
  <text x="610" y="245" text-anchor="middle" font-size="11.5" fill="#8C1515">Red dots = nodes (0% chance of finding electron there!)</text>
</svg>

- For $n = 1$, the electron is most likely right in the **middle** of the box.
- For $n = 2$, the electron is **never** found at the exact center ($x = L/2$)!

---

## Normalization: The Electron Has to Be *Somewhere*

If $\lvert\psi(x)\rvert^2$ is a probability density, then adding up the probability over the entire box must equal **100% (i.e., $1$)**:

$$\int_0^L \lvert\psi(x)\rvert^2\,dx = 1$$

For our 1D box, this simply fixes the wave's vertical scale factor: $\psi_n(x) = \sqrt{\frac{2}{L}}\sin\!\left(\frac{n\pi x}{L}\right)$.

- **In Python / NumPy** on a discrete grid with spacing `dx`, normalization is literally one line:
  `psi = psi / np.sqrt(np.sum(psi**2) * dx)`

> **Linear algebra translation:** A normalized wavefunction is just a **unit vector** ($\|\mathbf{v}\|_2 = 1$)!

---

## Quick Check #2: Where Is the Electron?

Consider an electron in the **$n = 2$** standing wave inside a box from $x = 0$ to $x = 10\text{ Å}$.

**Questions:**
1. At which positions $x$ are you **most likely** to detect the electron?
2. What is the probability density right at the center, $x = 5\text{ Å}$?

<div class="gold">

**Answer:**

1. Most likely at the two peaks: $x = 2.5\text{ Å}$ and $x = 7.5\text{ Å}$ (equally likely — squaring erases the minus sign!).

2. Exactly **zero**! $x = 5\text{ Å}$ is a **node** where $\psi_2(5) = 0$.

</div>

---

<!-- _class: part -->

# Part 4
## Big Idea #3 — Energy = Wiggliness + Height

*Demystifying the Schrödinger equation into plain calculus and matrices*

---

## Kinetic Energy = "Wiggliness" (Curvature)

How do we read the **Kinetic Energy** (motion energy) straight off a wave's shape?

- Look at $\psi_1, \psi_2, \psi_3$: higher-energy waves bend much more sharply!
- From first-year calculus, how sharply a curve bends is measured by its **second derivative**, $\psi''(x) = \frac{d^2\psi}{dx^2}$.
- In **atomic units** ($\hbar = m_e = 1$, used throughout LIO!), the kinetic energy recipe is simply:

$$\hat{T}\psi(x) = -\frac{1}{2}\,\psi''(x)$$

> **Why the minus sign?** At the top of a hill ($\psi > 0$), a curve bends downward ($\psi'' < 0$), so $-\frac{1}{2}\psi''$ is **positive**! More wiggles = bigger positive kinetic energy.

---

## Potential Energy + The "Hamiltonian"

Real electrons don't just live in empty flat boxes — they feel a **potential energy landscape** $V(x)$ (such as the deep pit pulling them toward a positive nucleus).

- **Potential Energy** simply multiplies the wave by the landscape height at each point: $\hat{V}\psi(x) = V(x)\,\psi(x)$.
- **Total Energy = Kinetic + Potential.** Physicists give this combined machine a fancy name — the **Hamiltonian** $\hat{H}$:

$$\hat{H}\psi(x) = -\frac{1}{2}\psi''(x) + V(x)\,\psi(x)$$

> **De-jargoning:** Whenever you hear *"build the Hamiltonian"*, just translate it in your head as: *"build the Total Energy matrix `H = T + V`."*

---

## The Schrödinger Equation Demystified!

Here is the most famous equation in all of quantum mechanics: **$\hat{H}\psi = E\psi$**.

Strip away the Greek letters and look at what it actually says:

$$\underbrace{\text{Energy Matrix}}_{\mathbf{H}} \;\times\; \underbrace{\text{Allowed Wave Pattern}}_{\mathbf{v}} \;=\; \underbrace{\text{Energy Number}}_{\lambda} \;\times\; \underbrace{\text{Same Wave Pattern}}_{\mathbf{v}}$$

- It is literally the ordinary **eigenvalue problem** $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ from linear algebra!
- Each eigenvector $\psi_n$ (**eigenstate**) is a standing wave; its eigenvalue $E_n$ is its allowed energy!

---

## Checking Our Box Formula in Two Lines of Calculus

Inside a flat box ($V(x) = 0$), plug our guitar-string wave $\psi_n(x) = \sin\!\left(\frac{n\pi x}{L}\right)$ into $\hat{H}\psi_n = -\frac{1}{2}\psi_n''$:

- Taking two derivatives of $\sin(kx)$ brings down $-k^2$ and gives back the **exact same** $\sin(kx)$!
- With $k = \frac{n\pi}{L}$, the eigenvalue pops right out:

$$E_n = \frac{\pi^2}{2 L^2}\,n^2 \quad \Longrightarrow \quad E_1,\; 4E_1,\; 9E_1,\; 16E_1, \dots$$

<div class="gold">

**Two huge physical lessons in one formula:**

1. Double the wiggles ($n \to 2n$) $\implies$ **4× the kinetic energy**.

2. Squeeze the box smaller ($L \to L/2$) $\implies$ **4× higher energy**! Confining electrons costs kinetic energy.

</div>

---

<!-- _class: part -->

# Part 5
## Zero-Mystery Python Demo: Solving QM in 12 Lines

*Watch quantized energies $1, 4, 9, 16$ pop straight out of `np.linalg.eigh`*

---

## Turning $\hat{H}\psi = E\psi$ into an Ordinary Matrix

How does a computer solve $\hat{H}\psi = E\psi$ without doing symbolic calculus?

1. Chop the box $[0, L]$ into $N = 50$ evenly spaced grid points separated by step $h$.
2. Store the wavefunction $\psi(x)$ as a plain NumPy 1D array `psi` of length $50$.
3. Replace the second derivative $\psi''(x_i)$ with the simple neighbor difference:

$$-\psi''(x_i) \approx \frac{-\psi_{i-1} + 2\psi_i - \psi_{i+1}}{h^2}$$

- That builds a tiny $50 \times 50$ **tridiagonal matrix** `T` ($2$ on the diagonal, $-1$ on its immediate neighbors), plus `np.diag(V)` for any landscape $V(x)$!

---

## Complete 1D Quantum Mechanics Solver (12 Lines of NumPy!)

```python
import numpy as np

N, L = 50, 1.0
x = np.linspace(0, L, N + 2)[1:-1]        # 50 interior grid points (ends pinned to 0)
h = x[1] - x[0]

diag = np.full(N, 2.0)
off  = np.full(N - 1, -1.0)
T = (np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)) / (2 * h**2)
V = np.zeros(N)                            # Flat box! Change V(x) to ANY shape!
H = T + np.diag(V)

evals, evecs = np.linalg.eigh(H)           # Solve H psi = E psi!
print("E / E1 =", np.round(evals[:4] / evals[0], 2))
# Output: E / E1 = [ 1.    4.    8.98 15.92]
```

> **Magic demystified:** `evals` are the quantized energies ($1, 4, 9, 16$), and column `evecs[:, 0]` is $\sin(\pi x / L)$!

---

## Beyond Flat Boxes: Bowls, Nuclei & Zero-Point Energy

Change that single line `V = ...` in our code and the exact same solver models springs and atoms!

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="14" y="10" width="248" height="230" rx="8" fill="#F4F9F9" stroke="#C7DFE2"/>
  <text x="138" y="32" text-anchor="middle" font-size="13.5" font-weight="700" fill="#005A64">1D Box (Flat Floor)</text>
  <polyline points="55,48 55,212 221,212 221,48" fill="none" stroke="#005A64" stroke-width="3"/>
  <line x1="58" y1="196" x2="218" y2="196" stroke="#B8860B" stroke-width="2.5"/>
  <line x1="58" y1="150" x2="218" y2="150" stroke="#007A87" stroke-width="2"/>
  <line x1="58" y1="74" x2="218" y2="74" stroke="#007A87" stroke-width="2"/>
  <text x="226" y="200" font-size="11" font-weight="700" fill="#B8860B">E&#8321;</text>
  <text x="226" y="154" font-size="11" fill="#007A87">4E&#8321;</text>
  <text x="226" y="78" font-size="11" fill="#007A87">9E&#8321;</text>
  <text x="138" y="232" text-anchor="middle" font-size="11.5" fill="#4D4F53">Gaps grow: E &#8733; n&#178;</text>
  <rect x="286" y="10" width="248" height="230" rx="8" fill="#F4F9F9" stroke="#C7DFE2"/>
  <text x="410" y="32" text-anchor="middle" font-size="13.5" font-weight="700" fill="#005A64">Harmonic Bowl (Spring)</text>
  <polyline points="318.0,52.0 320.7,61.1 323.3,70.0 326.0,78.6 328.7,87.0 331.3,95.0 334.0,102.8 336.7,110.3 339.3,117.6 342.0,124.6 344.7,131.3 347.3,137.8 350.0,143.9 352.7,149.9 355.3,155.5 358.0,160.9 360.7,166.0 363.3,170.8 366.0,175.4 368.7,179.7 371.3,183.7 374.0,187.5 376.7,191.0 379.3,194.2 382.0,197.2 384.7,199.9 387.3,202.3 390.0,204.4 392.7,206.3 395.3,207.9 398.0,209.3 400.7,210.4 403.3,211.2 406.0,211.7 408.7,212.0 411.3,212.0 414.0,211.7 416.7,211.2 419.3,210.4 422.0,209.3 424.7,207.9 427.3,206.3 430.0,204.4 432.7,202.3 435.3,199.9 438.0,197.2 440.7,194.2 443.3,191.0 446.0,187.5 448.7,183.7 451.3,179.7 454.0,175.4 456.7,170.8 459.3,166.0 462.0,160.9 464.7,155.5 467.3,149.9 470.0,143.9 472.7,137.8 475.3,131.3 478.0,124.6 480.7,117.6 483.3,110.3 486.0,102.8 488.7,95.0 491.3,87.0 494.0,78.6 496.7,70.0 499.3,61.1 502.0,52.0" fill="none" stroke="#005A64" stroke-width="3"/>
  <line x1="365" y1="184" x2="455" y2="184" stroke="#B8860B" stroke-width="2.5"/>
  <polyline points="358.0,183.6 360.1,183.4 362.2,183.2 364.4,183.0 366.5,182.7 368.6,182.4 370.7,181.9 372.9,181.5 375.0,180.9 377.1,180.2 379.2,179.5 381.3,178.6 383.5,177.7 385.6,176.8 387.7,175.7 389.8,174.7 392.0,173.6 394.1,172.6 396.2,171.6 398.3,170.7 400.4,169.8 402.6,169.1 404.7,168.6 406.8,168.2 408.9,168.0 411.1,168.0 413.2,168.2 415.3,168.6 417.4,169.1 419.6,169.8 421.7,170.7 423.8,171.6 425.9,172.6 428.0,173.6 430.2,174.7 432.3,175.7 434.4,176.8 436.5,177.7 438.7,178.6 440.8,179.5 442.9,180.2 445.0,180.9 447.1,181.5 449.3,181.9 451.4,182.4 453.5,182.7 455.6,183.0 457.8,183.2 459.9,183.4 462.0,183.6" fill="none" stroke="#B8860B" stroke-width="1.8"/>
  <line x1="348" y1="146" x2="472" y2="146" stroke="#007A87" stroke-width="2"/>
  <line x1="335" y1="108" x2="485" y2="108" stroke="#007A87" stroke-width="2"/>
  <line x1="324" y1="70" x2="496" y2="70" stroke="#007A87" stroke-width="2"/>
  <text x="410" y="205" text-anchor="middle" font-size="10.5" font-weight="700" fill="#8C1515">ZPE &gt; 0!</text>
  <text x="410" y="232" text-anchor="middle" font-size="11.5" fill="#4D4F53">Evenly spaced steps</text>
  <rect x="558" y="10" width="248" height="230" rx="8" fill="#F4F9F9" stroke="#C7DFE2"/>
  <text x="682" y="32" text-anchor="middle" font-size="13.5" font-weight="700" fill="#005A64">Atom Well (&#8722;1/r)</text>
  <rect x="572" y="42" width="222" height="32" fill="#E6F2F3"/>
  <text x="682" y="62" text-anchor="middle" font-size="11" font-weight="600" fill="#005A64">Free electron (E &gt; 0)</text>
  <line x1="572" y1="74" x2="794" y2="74" stroke="#5C6B6D" stroke-width="1.4" stroke-dasharray="4,3"/>
  <polyline points="585.0,217.6 588.2,205.0 591.4,194.4 594.6,185.5 597.8,177.7 601.0,171.0 604.2,165.1 607.4,159.9 610.6,155.2 613.8,151.0 617.0,147.3 620.2,143.8 623.4,140.7 626.6,137.9 629.8,135.3 633.0,132.8 636.2,130.6 639.5,128.6 642.7,126.6 645.9,124.8 649.1,123.2 652.3,121.6 655.5,120.1 658.7,118.8 661.9,117.5 665.1,116.2 668.3,115.1 671.5,114.0 674.7,112.9 677.9,111.9 681.1,111.0 684.3,110.1 687.5,109.3 690.7,108.5 693.9,107.7 697.1,106.9 700.3,106.2 703.5,105.5 706.7,104.9 709.9,104.3 713.1,103.7 716.3,103.1 719.5,102.5 722.7,102.0 725.9,101.5 729.1,101.0 732.3,100.5 735.5,100.1 738.8,99.6 742.0,99.2 745.2,98.8 748.4,98.4 751.6,98.0 754.8,97.6 758.0,97.2 761.2,96.9 764.4,96.5 767.6,96.2 770.8,95.9 774.0,95.5 777.2,95.2 780.4,94.9 783.6,94.7 786.8,94.4 790.0,94.1" fill="none" stroke="#005A64" stroke-width="3"/>
  <line x1="598" y1="194" x2="655" y2="194" stroke="#B8860B" stroke-width="2.5"/>
  <line x1="615" y1="126" x2="725" y2="126" stroke="#007A87" stroke-width="2"/>
  <line x1="628" y1="98" x2="765" y2="98" stroke="#007A87" stroke-width="1.8"/>
  <line x1="636" y1="86" x2="782" y2="86" stroke="#007A87" stroke-width="1.4"/>
  <text x="662" y="198" font-size="11" font-weight="700" fill="#B8860B">n=1</text>
  <text x="732" y="130" font-size="11" fill="#007A87">n=2</text>
  <text x="682" y="232" text-anchor="middle" font-size="11.5" fill="#4D4F53">Bound (E &lt; 0) crowd at 0</text>
</svg>

- **Zero-Point Energy (ZPE):** In *every* trap, the lowest state $E_1$ sits **above** the floor $V_{\min}$! A confined wave must bend to fit, so an electron can **never** sit completely still.
- **Bound vs. Free:** Near an atom ($-1/r$), states with $E < 0$ are trapped (**discrete**); above $E = 0$ the electron escapes (**continuous**).

---

## Quick Check #3: Why Can't a Trapped Electron Ever Freeze Still?

Classically, if you cool a ball in a bowl down to absolute zero ($0\text{ K}$), it stops dead at the bottom with **zero kinetic energy** ($E = 0$).

**Question:** Why is $E = 0$ impossible for a quantum electron inside a box?

<div class="gold">

**Answer:**

Zero kinetic energy means zero curvature ($\psi'' = 0$ everywhere), which forces $\psi(x)$ to be a flat line. Since the walls pin $\psi(0) = \psi(L) = 0$, the only flat line is $\psi(x) \equiv 0$ — meaning **no electron in the box at all!** To exist in a finite space, the wave must arch, giving it a non-zero **Zero-Point Energy** $E_1 > 0$.

</div>

---

## Recap: Minimal QM I Jargon Translator

Keep this 5-row dictionary handy — you now know the core engine of quantum mechanics!

| Scary Physics Word | Plain-English Meaning | NumPy Equivalent |
|---|---|---|
| **Wavefunction** $\psi(x)$ | Standing-wave amplitude ($+$ or $-$) | Unit vector `evecs[:, n]` |
| **Probability density** $\lvert\psi\rvert^2$ | Likelihood of finding electron near $x$ | `psi**2` (sums to $1$) |
| **Node** | Spot where $\psi(x) = 0$ (0% chance!) | Sign-change crossing |
| **Hamiltonian** $\hat{H} = \hat{T} + \hat{V}$ | Total energy operator (wiggliness + height) | Symmetric matrix `H = T + np.diag(V)` |
| **Eigenstate & Energy** | Allowed standing wave & its energy level | `evals, evecs = np.linalg.eigh(H)` |

---

## Hands-On Python Lab & Next Up (Class 06)

Take the 12-line NumPy script from Slide 23 and experiment for 5 minutes:

1. **Plot the waves:** Plot `evecs[:, 0]` and `evecs[:, 0]**2` vs. `x`. Verify the nodes match $n - 1$!
2. **Harmonic bowl:** Set `V = 5000 * (x - 0.5)**2`. Check that energy gaps `np.diff(evals[:5])` become **nearly equal** ($\approx 99$)!
3. **Quantum Tunneling (Double Well!):** Set `V = 60000 * ((x - 0.5)**2 - 0.04)**2` (two valleys split by a central hill of height $96$). Check that $E_0 \approx 55.5 < 96$, yet `evecs[:, 0]**2` is **non-zero right through the hill**!

> **Coming up in Class 06:** What happens when we go from a 1D box to **3D atoms** ($s, p, d$ orbitals), add **electron spin**, and glue two atoms into a **chemical bond**?
