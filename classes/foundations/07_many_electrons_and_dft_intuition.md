---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 07: Many Electrons & DFT Intuition"
footer: "Foundations of Molecular Modeling | Part II: Minimal Quantum Mechanics"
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
  pre code { display: block; padding: 11px 15px; font-size: 0.8em; line-height: 1.35; color: #2E2D29; background: #F4F9F9; border-radius: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.84em; margin: 10px 0; }
  th { background: #005A64; color: #FFFFFF; padding: 7px 10px; text-align: left; }
  td { padding: 6px 10px; border-bottom: 1px solid #D5E6E8; }
  tr:nth-child(even) td { background: #F4F9F9; }
  .columns { display: grid; grid-template-columns: 1fr 1fr; gap: 26px; align-items: start; }
  header, footer { color: #6E7E80; font-size: 13px; }
---

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

# Class 07
## Many Electrons & Why DFT Exists (Without Heavy Math)

**Foundations of Molecular Modeling** · Part II: Minimal Quantum Mechanics

*From the Exponential Wall to the 3D Electron Cloud, the SCF Loop & Gaussian Blobs*

---

## Where We Are & Today's Big Questions

In Classes 05–06, you learned how **one** electron behaves as a 3D standing wave ($s, p, d$ orbitals) and how spin fills orbitals two at a time.

Today we unlock the real-world engine behind modern chemistry — **Density Functional Theory (DFT)** — by answering four plain-English questions:

1. **Why do 2+ electrons suddenly make quantum mechanics impossibly huge?**
2. **How does the "crowd-averaging" SCF loop tame many electrons?**
3. **What is DFT's big Nobel-winning shortcut (and what is an XC functional)?**
4. **How does a computer actually draw orbitals and watch electrons move?**

> **Math promise:** Zero heavy proofs today — just clear pictures, everyday analogies, and big-picture intuition!

---

<!-- _class: part -->

# Part 1
## The Twist When We Leave Hydrogen

*What happens the moment you add just ONE extra electron?*

---

## Hydrogen Was Easy: One Electron Alone

For a single Hydrogen atom ($N_e = 1$), life is peaceful:

- One positively charged nucleus sits at the center.
- One lonely electron feels only that nucleus pulling it inward.
- Its wave $\psi(x, y, z)$ depends on just **3 coordinates** — an ordinary 3D picture!

We already know the exact standing-wave shapes ($1s, 2s, 2p, 3d$) and exact energies.

> **Why was Hydrogen solvable?** Because the electron has **nobody else to bump into or repel!**

---

## Add Just ONE More Electron — Helium ($N_e = 2$)

Now move one step right on the Periodic Table to **Helium** (2 electrons):

- Electron 1 is pulled toward the nucleus.
- Electron 2 is pulled toward the nucleus.
- **The Twist:** Electron 1 and Electron 2 are both negatively charged — they **repel each other**!

$$V_{ee} = +\frac{1}{r_{12}}$$

- Here $r_{12}$ is the instantaneous distance between the two electrons.
- You **cannot** know the energy of electron 1 without knowing *exactly where electron 2 is right now*!

---

## Why We Can't Solve Each Electron Separately

Think of two people trying to stay as far apart as possible inside a small room:

- Whenever Person 1 steps left, Person 2 reacts and drifts right.
- Whenever Person 2 moves, Person 1's best spot changes too.
- Their positions are **coupled together** — you can't describe one without the other!

Because of $1/r_{12}$, a 2-electron wavefunction isn't two separate 3D waves — it is ONE joint 6D wave $\Psi(x_1, y_1, z_1, x_2, y_2, z_2)$!

<div class="warn">

**The Catch:** Each new electron adds **3 more dimensions** to the joint wavefunction.

</div>

---

## The Exponential Wall (Visual Intuition)

Suppose we store a wavefunction on a super coarse grid of just **10 points** along each $x, y, z$ axis ($10^3 = 1,000$ numbers per electron):

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="10" y="8" width="800" height="234" rx="10" fill="#F8FBFB" stroke="#D5E6E8" stroke-width="1.5"/>
  <text x="235" y="34" font-size="15" font-weight="700" fill="#8C1515" text-anchor="middle">Full Wavefunction Ψ (needs 10^(3Ne) numbers!)</text>
  <line x1="485" y1="20" x2="485" y2="230" stroke="#D5E6E8" stroke-width="2" stroke-dasharray="6,4"/>
  <text x="650" y="34" font-size="15" font-weight="700" fill="#005A64" text-anchor="middle">3D Electron Cloud ρ(x,y,z)</text>
  <text x="120" y="72" font-size="13" font-weight="600" fill="#2E2D29" text-anchor="end">H (1 e⁻, 3D)</text>
  <rect x="130" y="56" width="12" height="22" rx="3" fill="#005A64"/>
  <text x="150" y="72" font-size="12" fill="#2E2D29">10³ (1 KB)</text>
  <text x="120" y="112" font-size="13" font-weight="600" fill="#2E2D29" text-anchor="end">He (2 e⁻, 6D)</text>
  <rect x="130" y="96" width="26" height="22" rx="3" fill="#B8860B"/>
  <text x="164" y="112" font-size="12" fill="#2E2D29">10⁶ (8 MB)</text>
  <text x="120" y="152" font-size="13" font-weight="600" fill="#2E2D29" text-anchor="end">H₂O (10 e⁻, 30D)</text>
  <rect x="130" y="136" width="135" height="22" rx="3" fill="#B8860B"/>
  <text x="273" y="152" font-size="12" font-weight="700" fill="#8C1515">10³⁰ (impossible!)</text>
  <text x="120" y="192" font-size="13" font-weight="600" fill="#2E2D29" text-anchor="end">Heme (340 e⁻, 1020D)</text>
  <rect x="130" y="176" width="330" height="22" rx="3" fill="#8C1515"/>
  <text x="295" y="192" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">10¹⁰²⁰ (&gt;&gt; atoms in universe!)</text>
  <text x="255" y="224" font-size="11.5" fill="#6E7E80" text-anchor="middle">Bar widths shown on log scale — real growth is unimaginably steeper</text>
  <ellipse cx="650" cy="126" rx="88" ry="52" fill="#005A64" opacity="0.16" stroke="#005A64" stroke-width="2"/>
  <ellipse cx="650" cy="126" rx="52" ry="30" fill="#005A64" opacity="0.28"/>
  <circle cx="622" cy="126" r="10" fill="#8C1515"/>
  <circle cx="678" cy="126" r="10" fill="#8C1515"/>
  <text x="650" y="198" font-size="13" font-weight="700" fill="#005A64" text-anchor="middle">ALWAYS just 3 coordinates (x, y, z)!</text>
  <text x="650" y="218" font-size="12" fill="#5B6B6D" text-anchor="middle">Same 3D cloud for H₂O or Heme (~MBs)</text>
</svg>

> **The Exponential Wall:** Storing $\Psi$ directly is physically impossible for even a single drop of water — let alone a protein!

---

## Even One Small Molecule Breaks the Universe

Let's put those numbers into perspective with just 10 grid points per axis:

| Molecule | Electrons ($N_e$) | Wavefunction Dimensions ($3N_e$) | Grid Values ($10^{3N_e}$) |
|---|---:|---:|---|
| **Hydrogen (H)** | 1 | 3D | $10^{3}$ (fits on a sticky note) |
| **Helium (He)** | 2 | 6D | $10^{6}$ (1 smartphone photo) |
| **Water ($\text{H}_2\text{O}$)** | 10 | 30D | $10^{30}$ (more bytes than all hard drives on Earth) |
| **Caffeine ($\text{C}_8\text{H}_{10}\text{N}_4\text{O}_2$)** | 102 | 306D | $10^{306}$ ($10^{226}\times$ all atoms in the universe!) |
| **Heme active site** | ~340 | ~1,020D | $10^{1020}$ (completely beyond physics) |

**Lesson:** We *never* store $\Psi(\mathbf{r}_1, \dots, \mathbf{r}_{N_e})$ in real chemistry software!

---

## Quick Check #1 (Pause & Think)

<div class="gold">

**Question:** A single Carbon atom has **6 electrons**.
<ol>
  <li>How many spatial coordinates does its exact wavefunction need?</li>
  <li>If you saved a coarse 10-point grid per coordinate as 8-byte floats in NumPy, roughly how much RAM would it take?</li>
</ol>

</div>

**Think for 10 seconds before reading below!**

- **1.** $3 \times 6 = 18$ spatial coordinates (an 18-dimensional array!).
- **2.** $10^{18}$ floats $\times 8\text{ bytes} = 8\text{ exabytes}$ — more memory than the largest supercomputer on Earth, just for **one single Carbon atom**!

---

<!-- _class: part -->

# Part 2
## Mean-Field Intuition & The SCF Loop

*How do you survive a crowd without tracking every single person?*

---

## The Stadium Crowd Trick (Mean-Field Idea)

Imagine walking across a packed 50,000-person stadium concourse:

- You do **not** predict the exact path of all 49,999 individuals simultaneously!
- Instead, you look at the **average crowd density** — thick near the exits, thin near the corners — and pick your path through that smooth average field.

Quantum physicists stole this exact trick — called the **Mean-Field Approximation**:

- Each electron moves independently in the **average electric field** created by the nuclei plus the smooth **average cloud** of all the other electrons!
- That turns one impossible $3N_e$-dimensional problem into $N_e$ manageable **3D orbital problems**!

---

## Wait — That Creates a Chicken-and-Egg Loop!

There is one tiny catch with the crowd-averaging trick:

- To find each electron's orbital $\psi_i(\mathbf{r})$, you need to know the **average electron cloud** $\rho(\mathbf{r})$.
- To compute the average electron cloud $\rho(\mathbf{r})$, you need to know all the **orbitals** $\psi_i(\mathbf{r})$!

How do computer scientists solve a circular dependency like `A depends on B` and `B depends on A`?

> **Iterate until it stops changing!** Make a reasonable first guess, compute the updated cloud, feed it back in, and repeat until `cloud_in == cloud_out` (**Self-Consistent!**).

---

## The Self-Consistent Field (SCF) Loop

This iconic loop is the beating heart of **every** DFT code — including LIO:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#005A64"/>
    </marker>
    <marker id="arrGold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#B8860B"/>
    </marker>
  </defs>
  <rect x="18" y="24" width="150" height="62" rx="8" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="93" y="50" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">1. Guess Cloud</text>
  <text x="93" y="70" font-size="12" fill="#5B6B6D" text-anchor="middle">initial ρ_in(r)</text>
  <line x1="168" y1="55" x2="210" y2="55" stroke="#005A64" stroke-width="2.2" marker-end="url(#arrTeal)"/>
  <rect x="215" y="24" width="175" height="62" rx="8" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="302" y="50" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">2. Build Field</text>
  <text x="302" y="70" font-size="12" fill="#5B6B6D" text-anchor="middle">effective V_eff(r)</text>
  <line x1="390" y1="55" x2="432" y2="55" stroke="#005A64" stroke-width="2.2" marker-end="url(#arrTeal)"/>
  <rect x="437" y="24" width="175" height="62" rx="8" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="524" y="50" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">3. Solve Orbitals</text>
  <text x="524" y="70" font-size="12" fill="#5B6B6D" text-anchor="middle">1-electron waves ψ_i</text>
  <line x1="612" y1="55" x2="652" y2="55" stroke="#005A64" stroke-width="2.2" marker-end="url(#arrTeal)"/>
  <rect x="657" y="24" width="146" height="62" rx="8" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="730" y="50" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">4. New Cloud</text>
  <text x="730" y="70" font-size="12" fill="#5B6B6D" text-anchor="middle">ρ_out = Σ 2|ψ_i|²</text>
  <line x1="730" y1="86" x2="730" y2="128" stroke="#005A64" stroke-width="2.2" marker-end="url(#arrTeal)"/>
  <polygon points="730,132 802,170 730,208 658,170" fill="#FDF9EE" stroke="#B8860B" stroke-width="2.2"/>
  <text x="730" y="166" font-size="12.5" font-weight="700" fill="#2E2D29" text-anchor="middle">Did ρ stop</text>
  <text x="730" y="183" font-size="12.5" font-weight="700" fill="#2E2D29" text-anchor="middle">changing?</text>
  <line x1="730" y1="208" x2="730" y2="236" stroke="#005A64" stroke-width="2.2"/>
  <text x="646" y="247" text-anchor="middle" font-size="12.5" font-weight="700" fill="#005A64">YES → Done! Compute Energy &amp; Forces</text>
  <line x1="658" y1="170" x2="435" y2="170" stroke="#B8860B" stroke-width="2.2" marker-end="url(#arrGold)"/>
  <text x="550" y="161" font-size="12" font-weight="700" fill="#8C1515" text-anchor="middle">NO (Δρ &gt; tolerance)</text>
  <rect x="215" y="142" width="215" height="56" rx="8" fill="#FDF9EE" stroke="#B8860B" stroke-width="2"/>
  <text x="322" y="167" font-size="13" font-weight="700" fill="#B8860B" text-anchor="middle">Smart Mixer (DIIS)</text>
  <text x="322" y="185" font-size="11.5" fill="#5B6B6D" text-anchor="middle">blend past clouds smoothly</text>
  <polyline points="215,170 93,170 93,92" fill="none" stroke="#B8860B" stroke-width="2.2" marker-end="url(#arrGold)"/>
</svg>

- Typically converges in **10–30 cycles** (you will see LIO do Water in 14 steps in Class 08!).

---

## The SCF Loop in 10 Lines of Pseudocode

From a software engineer's point of view, SCF is just a clean `for`-loop:

```python
rho = initial_guess(atoms)                 # 1. Start with overlapping atomic clouds

for step in range(max_steps):
    V_eff    = build_potential(atoms, rho) # 2. Nuclear pull + cloud repulsion + quantum XC
    orbitals = solve_eigenproblem(V_eff)   # 3. Ordinary matrix eigh (Class 05!)
    rho_new  = fill_lowest_orbitals(orbitals, n_electrons)  # 4. 2 electrons per orbital

    if difference(rho_new, rho) < 1e-6:    # Did the electron cloud stop moving?
        break                              # Self-consistent! Ready for energy & forces

    rho = smart_mix(rho, rho_new)          # Blend old + new (DIIS avoids wild oscillations)
```

> **Notice:** Line 5 is the *exact same* matrix eigenvalue call (`np.linalg.eigh`) you already wrote in Class 05!

---

<!-- _class: part -->

# Part 3
## Density Functional Theory (DFT) in One Simple Picture

*How a 1964 theorem replaced a 1,000-dimensional monster with a 3D cloud.*

---

## The Hohenberg–Kohn Big Idea (1964 · Nobel Prize 1998)

For decades, chemists assumed dropping the $3N_e$-dimensional wavefunction $\Psi$ meant throwing away exact physics forever.

Then Pierre Hohenberg and Walter Kohn proved a jaw-dropping theorem:

> **Hohenberg–Kohn Theorem (Plain English):**
> The humble **3D electron density cloud** $\rho(x, y, z)$ — just a single 3D map of *"how many electrons are at point $(x,y,z)$"* — **uniquely determines EVERYTHING** about the molecule's ground state!

- Same 3 variables $(x, y, z)$ whether you simulate **Hydrogen** (1 electron) or **Hemoglobin** (10,000+ electrons)!
- The 1,000-dimensional wavefunction $\Psi$ is no longer required as the main variable.

---

## Wait — What Even IS a "Functional"? (CS Analogy)

The word **functional** sounds intimidating, but every programmer already uses them!

| Concept | Input | Output | Python Signature |
|---|---|---|---|
| **Ordinary Function** $f(x)$ | One number `x` | One number | `def f(x: float) -> float` |
| **Functional** $E[\rho]$ | An **entire 3D map** `rho(x,y,z)` | One number (Total Energy!) | `def E(rho: Callable) -> float` |

Think of a **functional** like a higher-order function that scores an entire image:

- Hand it a 3D electron cloud picture $\rho$ $\longrightarrow$ it returns one number: the molecule's **energy** $E[\rho]$.
- **Density Functional Theory** literally means: *"Find the 3D electron density cloud $\rho$ that gives the lowest total energy $E[\rho]$!"*

---

## Kohn–Sham's Clever Trick (1965): Split the Energy!

Hohenberg & Kohn proved an exact energy recipe $E[\rho]$ *exists* — but didn't know how to write it down! A year later, Kohn and Sham split the energy into **easy exact pieces** plus **one sneaky quantum box**:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="14" y="18" width="792" height="214" rx="10" fill="#F8FBFB" stroke="#D5E6E8" stroke-width="1.5"/>
  <text x="410" y="48" font-size="16" font-weight="700" fill="#005A64" text-anchor="middle">Total Energy  E[ρ]  =  4 Easy Exact Terms  +  1 Secret Quantum Sauce</text>
  <rect x="34" y="72" width="150" height="104" rx="8" fill="#E6F2F3" stroke="#005A64" stroke-width="2"/>
  <text x="109" y="102" font-size="15" font-weight="700" fill="#005A64" text-anchor="middle">T_s</text>
  <text x="109" y="124" font-size="12.5" font-weight="600" fill="#2E2D29" text-anchor="middle">Orbital Kinetic</text>
  <text x="109" y="143" font-size="11.5" fill="#5B6B6D" text-anchor="middle">wiggliness of ψ_i</text>
  <text x="109" y="162" font-size="11" font-weight="700" fill="#005A64" text-anchor="middle">Exact!</text>
  <text x="196" y="130" font-size="18" font-weight="700" fill="#005A64" text-anchor="middle">+</text>
  <rect x="208" y="72" width="150" height="104" rx="8" fill="#E6F2F3" stroke="#005A64" stroke-width="2"/>
  <text x="283" y="102" font-size="15" font-weight="700" fill="#005A64" text-anchor="middle">E_ne</text>
  <text x="283" y="124" font-size="12.5" font-weight="600" fill="#2E2D29" text-anchor="middle">Nucleus Pull</text>
  <text x="283" y="143" font-size="11.5" fill="#5B6B6D" text-anchor="middle">cloud attracted to +Z</text>
  <text x="283" y="162" font-size="11" font-weight="700" fill="#005A64" text-anchor="middle">Exact!</text>
  <text x="370" y="130" font-size="18" font-weight="700" fill="#005A64" text-anchor="middle">+</text>
  <rect x="382" y="72" width="150" height="104" rx="8" fill="#E6F2F3" stroke="#005A64" stroke-width="2"/>
  <text x="457" y="102" font-size="15" font-weight="700" fill="#005A64" text-anchor="middle">E_J  +  E_nn</text>
  <text x="457" y="124" font-size="12.5" font-weight="600" fill="#2E2D29" text-anchor="middle">Classical Push</text>
  <text x="457" y="143" font-size="11.5" fill="#5B6B6D" text-anchor="middle">cloud-cloud + nuc-nuc</text>
  <text x="457" y="162" font-size="11" font-weight="700" fill="#005A64" text-anchor="middle">Exact!</text>
  <text x="544" y="130" font-size="18" font-weight="700" fill="#B8860B" text-anchor="middle">+</text>
  <rect x="556" y="66" width="230" height="116" rx="10" fill="#FDF9EE" stroke="#B8860B" stroke-width="2.5"/>
  <text x="671" y="96" font-size="16" font-weight="700" fill="#8C1515" text-anchor="middle">E_xc[ρ]</text>
  <text x="671" y="119" font-size="13" font-weight="700" fill="#2E2D29" text-anchor="middle">Exchange–Correlation</text>
  <text x="671" y="140" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Pauli avoidance + electron dodging</text>
  <text x="671" y="163" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="middle">Only piece we approximate!</text>
  <text x="410" y="212" font-size="13" fill="#2E2D29" text-anchor="middle">Because ~90–95% of the energy is computed EXACTLY, even a simple E_xc recipe is remarkably accurate!</text>
</svg>

---

## What's Inside the Secret Sauce $E_{\text{xc}}[\rho]$?

The classical cloud repulsion $E_J$ treats electrons like featureless blurred jelly. $E_{\text{xc}}$ fixes the **two sneaky quantum behaviors** that classical jelly misses:

1. **Exchange (Pauli Personal Space):**
   - Remember Class 06? Two **same-spin** electrons refuse to sit at the same point!
   - That automatic spacing lowers their repulsion energy compared to smeared jelly.
2. **Correlation (Active Electron Dodging):**
   - Even **opposite-spin** electrons actively swerve away from each other in real time!
   - A smooth static cloud ignores this synchronized dodging; correlation puts it back in.

> **Think of $E_{\text{xc}}$ as:** *"The quantum discount you get because real electrons politely stay out of each other's way!"*

---

## Choosing an XC Recipe ("The Food Menu" of DFT)

Chemists organize $E_{\text{xc}}$ approximations into a ladder of recipes — trading **speed** vs. **accuracy** (often called *Jacob's Ladder*):

| Menu Tier | What It Looks At | Classic Example | Speed & Accuracy Vibe |
|---|---|---|---|
| **1. LDA** *(Local Density)* | Just cloud height $\rho(\mathbf{r})$ at each point *(treats molecule like uniform metal soup)* | VWN / Slater | Super fast, but makes chemical bonds a bit **too short & tight** |
| **2. GGA** *(Generalized Gradient)* | Cloud height $\rho(\mathbf{r})$ **AND how steeply it slopes** $\lvert\nabla\rho\rvert$ | **PBE** *(LIO's default! `iexch = 9`)* | **Sweet spot!** Great bond lengths & barriers, blazing fast on GPUs |
| **3. Hybrids** *(Mix Exact Exchange)* | Adds a ~20–25% slice of exact orbital exchange | **B3LYP**, PBE0 | Higher accuracy for reaction barriers, but **10–50× slower!** |

<div class="gold">

**Why LIO Loves PBE (GGA):** For large enzyme active sites and real-time laser dynamics, PBE gives strong chemical accuracy while keeping GPU runtime fast enough for thousands of steps!

</div>

---

## Quick Check #2 (Pause & Think)

<div class="gold">

**Question:** Wait a minute! If the Hohenberg–Kohn theorem says the 3D electron cloud $\rho(\mathbf{r})$ already contains all ground-state information, why does Kohn–Sham DFT still bother computing individual 1-electron orbitals $\psi_i(\mathbf{r})$ inside the SCF loop?

</div>

**Think for 10 seconds!**

- Computing the **kinetic energy** accurately from $\rho(\mathbf{r})$ alone is notoriously hard (pure density formulas miss atomic shells!).
- Computing kinetic energy from simple 1-electron orbitals $\psi_i$ is **easy and super accurate** — and we get $\rho(\mathbf{r})$ right back by squaring and summing them!

---

<!-- _class: part -->

# Part 4
## How Computers Draw Orbitals & Watch Them Move

*Gaussian bell-curve blobs, smart 3D dot-grids, and real-time laser pulses.*

---

## How a Computer Draws Orbitals: Gaussian Blobs!

How do we store a smooth 3D orbital $\psi_i(x, y, z)$ inside a computer?

- **Naive idea:** Use a giant uniform 3D voxel cube (like Minecraft!). Problem: tiny regions near nuclei need razor-sharp detail, requiring millions of voxels!
- **Quantum chemistry's superpower:** Build every orbital as a weighted sum of smooth, atom-centered **Gaussian bell-curve blobs** ($\phi \sim e^{-\alpha r^2}$)!

$$\psi_i(\mathbf{r}) = \sum_{\mu} C_{\mu i}\,\phi_\mu(\mathbf{r})$$

- **Why Gaussians?** The product of two Gaussians is *another Gaussian* — so computers have exact, closed-form formulas for kinetic, nuclear, and cloud-repulsion integrals!

---

## Gaussian Blobs + Smart 3D Dot-Grid (The Best of Both Worlds)

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="8" y="8" width="405" height="234" rx="10" fill="#F8FBFB" stroke="#D5E6E8" stroke-width="1.5"/>
  <text x="210" y="32" font-size="14" font-weight="700" fill="#005A64" text-anchor="middle">Building a 1s Orbital from 3 Gaussian Blobs</text>
  <line x1="42" y1="205" x2="394" y2="205" stroke="#6E7E80" stroke-width="1.5"/>
  <line x1="218" y1="48" x2="218" y2="210" stroke="#D5E6E8" stroke-width="1.2" stroke-dasharray="4,3"/>
  <polyline points="48.0,205.0 54.1,205.0 60.1,205.0 66.2,205.0 72.3,205.0 78.4,205.0 84.4,205.0 90.5,205.0 96.6,205.0 102.6,205.0 108.7,205.0 114.8,205.0 120.9,205.0 126.9,205.0 133.0,204.9 139.1,204.8 145.1,204.6 151.2,204.2 157.3,203.4 163.4,201.9 169.4,199.4 175.5,195.7 181.6,190.5 187.6,183.9 193.7,176.2 199.8,168.4 205.9,161.6 211.9,156.9 218.0,155.2 224.1,156.9 230.1,161.6 236.2,168.4 242.3,176.2 248.4,183.9 254.4,190.5 260.5,195.7 266.6,199.4 272.6,201.9 278.7,203.4 284.8,204.2 290.9,204.6 296.9,204.8 303.0,204.9 309.1,205.0 315.1,205.0 321.2,205.0 327.3,205.0 333.4,205.0 339.4,205.0 345.5,205.0 351.6,205.0 357.6,205.0 363.7,205.0 369.8,205.0 375.9,205.0 381.9,205.0 388.0,205.0" fill="none" stroke="#B8860B" stroke-width="1.3" stroke-dasharray="3,3"/>
  <polyline points="48.0,204.6 54.1,204.5 60.1,204.3 66.2,204.0 72.3,203.7 78.4,203.2 84.4,202.7 90.5,201.9 96.6,201.0 102.6,199.9 108.7,198.6 114.8,197.1 120.9,195.3 126.9,193.2 133.0,190.8 139.1,188.2 145.1,185.4 151.2,182.4 157.3,179.2 163.4,176.0 169.4,172.7 175.5,169.5 181.6,166.5 187.6,163.8 193.7,161.4 199.8,159.5 205.9,158.1 211.9,157.2 218.0,156.9 224.1,157.2 230.1,158.1 236.2,159.5 242.3,161.4 248.4,163.8 254.4,166.5 260.5,169.5 266.6,172.7 272.6,176.0 278.7,179.2 284.8,182.4 290.9,185.4 296.9,188.2 303.0,190.8 309.1,193.2 315.1,195.3 321.2,197.1 327.3,198.6 333.4,199.9 339.4,201.0 345.5,201.9 351.6,202.7 357.6,203.2 363.7,203.7 369.8,204.0 375.9,204.3 381.9,204.5 388.0,204.6" fill="none" stroke="#B8860B" stroke-width="1.3" stroke-dasharray="3,3"/>
  <polyline points="48.0,201.0 54.1,200.6 60.1,200.2 66.2,199.8 72.3,199.3 78.4,198.9 84.4,198.4 90.5,197.9 96.6,197.4 102.6,196.8 108.7,196.3 114.8,195.8 120.9,195.3 126.9,194.7 133.0,194.2 139.1,193.7 145.1,193.2 151.2,192.8 157.3,192.3 163.4,191.9 169.4,191.5 175.5,191.2 181.6,190.9 187.6,190.6 193.7,190.4 199.8,190.2 205.9,190.1 211.9,190.0 218.0,190.0 224.1,190.0 230.1,190.1 236.2,190.2 242.3,190.4 248.4,190.6 254.4,190.9 260.5,191.2 266.6,191.5 272.6,191.9 278.7,192.3 284.8,192.8 290.9,193.2 296.9,193.7 303.0,194.2 309.1,194.7 315.1,195.3 321.2,195.8 327.3,196.3 333.4,196.8 339.4,197.4 345.5,197.9 351.6,198.4 357.6,198.9 363.7,199.3 369.8,199.8 375.9,200.2 381.9,200.6 388.0,201.0" fill="none" stroke="#B8860B" stroke-width="1.3" stroke-dasharray="3,3"/>
  <polyline points="48.0,200.7 54.1,200.1 60.1,199.4 66.2,198.7 72.3,197.9 78.4,196.9 84.4,195.9 90.5,194.6 96.6,193.3 102.6,191.7 108.7,190.0 114.8,188.0 120.9,185.7 126.9,183.2 133.0,180.3 139.1,177.1 145.1,173.4 151.2,169.2 157.3,164.5 163.4,159.1 169.4,153.1 175.5,146.2 181.6,138.5 187.6,129.7 193.7,119.7 199.8,108.5 205.9,95.7 211.9,81.3 218.0,65.0 224.1,81.3 230.1,95.7 236.2,108.5 242.3,119.7 248.4,129.7 254.4,138.5 260.5,146.2 266.6,153.1 272.6,159.1 278.7,164.5 284.8,169.2 290.9,173.4 296.9,177.1 303.0,180.3 309.1,183.2 315.1,185.7 321.2,188.0 327.3,190.0 333.4,191.7 339.4,193.3 345.5,194.6 351.6,195.9 357.6,196.9 363.7,197.9 369.8,198.7 375.9,199.4 381.9,200.1 388.0,200.7" fill="none" stroke="#8C1515" stroke-width="2" stroke-dasharray="6,3"/>
  <polyline points="48.0,200.6 54.1,200.1 60.1,199.5 66.2,198.8 72.3,198.0 78.4,197.1 84.4,196.0 90.5,194.8 96.6,193.4 102.6,191.8 108.7,189.9 114.8,187.9 120.9,185.5 126.9,182.9 133.0,180.0 139.1,176.8 145.1,173.3 151.2,169.4 157.3,164.9 163.4,159.8 169.4,153.7 175.5,146.4 181.6,137.9 187.6,128.3 193.7,118.1 199.8,108.2 205.9,99.8 211.9,94.1 218.0,92.1 224.1,94.1 230.1,99.8 236.2,108.2 242.3,118.1 248.4,128.3 254.4,137.9 260.5,146.4 266.6,153.7 272.6,159.8 278.7,164.9 284.8,169.4 290.9,173.3 296.9,176.8 303.0,180.0 309.1,182.9 315.1,185.5 321.2,187.9 327.3,189.9 333.4,191.8 339.4,193.4 345.5,194.8 351.6,196.0 357.6,197.1 363.7,198.0 369.8,198.8 375.9,199.5 381.9,200.1 388.0,200.6" fill="none" stroke="#005A64" stroke-width="2.6"/>
  <line x1="255" y1="62" x2="282" y2="62" stroke="#8C1515" stroke-width="2" stroke-dasharray="5,3"/>
  <text x="288" y="66" font-size="11.5" fill="#8C1515">Exact sharp wave</text>
  <line x1="255" y1="80" x2="282" y2="80" stroke="#005A64" stroke-width="2.6"/>
  <text x="288" y="84" font-size="11.5" font-weight="700" fill="#005A64">Sum of 3 Gaussians</text>
  <line x1="255" y1="98" x2="282" y2="98" stroke="#B8860B" stroke-width="1.5" stroke-dasharray="3,3"/>
  <text x="288" y="102" font-size="11.5" fill="#B8860B">Individual blobs</text>
  <text x="218" y="226" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Distance from nucleus (fast exact integrals!)</text>
  <rect x="430" y="8" width="382" height="234" rx="10" fill="#F8FBFB" stroke="#D5E6E8" stroke-width="1.5"/>
  <text x="621" y="32" font-size="14" font-weight="700" fill="#005A64" text-anchor="middle">Smart 3D Dot-Grid (ONLY for E_xc!)</text>
  <circle cx="580.0" cy="132.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="572.5" cy="145.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="557.5" cy="145.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="550.0" cy="132.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="557.5" cy="119.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="572.5" cy="119.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="595.6" cy="141.5" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="584.2" cy="157.6" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="565.5" cy="164.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="546.6" cy="158.2" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="534.7" cy="142.3" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="534.4" cy="122.5" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="545.8" cy="106.4" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="564.5" cy="100.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="583.4" cy="105.8" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="595.3" cy="121.7" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="619.0" cy="132.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="611.8" cy="159.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="592.0" cy="178.8" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="565.0" cy="186.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="538.0" cy="178.8" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="518.2" cy="159.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="511.0" cy="132.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="518.2" cy="105.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="538.0" cy="85.2" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="565.0" cy="78.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="592.0" cy="85.2" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="611.8" cy="105.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="700.0" cy="132.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="692.5" cy="145.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="677.5" cy="145.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="670.0" cy="132.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="677.5" cy="119.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="692.5" cy="119.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="715.6" cy="141.5" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="704.2" cy="157.6" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="685.5" cy="164.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="666.6" cy="158.2" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="654.7" cy="142.3" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="654.4" cy="122.5" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="665.8" cy="106.4" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="684.5" cy="100.0" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="703.4" cy="105.8" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="715.3" cy="121.7" r="2.3" fill="#005A64" opacity="0.65"/>
  <circle cx="739.0" cy="132.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="731.8" cy="159.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="712.0" cy="178.8" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="685.0" cy="186.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="658.0" cy="178.8" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="638.2" cy="159.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="631.0" cy="132.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="638.2" cy="105.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="658.0" cy="85.2" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="685.0" cy="78.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="712.0" cy="85.2" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="731.8" cy="105.0" r="1.8" fill="#005A64" opacity="0.65"/>
  <circle cx="565" cy="132" r="8" fill="#8C1515"/>
  <circle cx="685" cy="132" r="8" fill="#8C1515"/>
  <text x="625" y="218" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Dense shells near nuclei, sparse far away</text>
  <text x="625" y="233" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="middle">Embarrassingly parallel on LIO's GPU!</text>
</svg>

---

## Why LIO Uses Both Blobs AND a Smart Dot-Grid

Every term in Kohn–Sham DFT goes to the tool that computes it fastest:

- **Gaussian Blobs (Basis Set):** Handle kinetic energy, nuclear attraction, and classical cloud repulsion **analytically** — zero 3D grid needed!
  - In LIO, the default basis file is **DZVP** (a compact, well-balanced set of $s, p, d$ blobs on every atom).
- **Atom-Centered 3D Dot-Grid:** Because $E_{\text{xc}}[\rho]$ involves messy nonlinear powers like $\rho^{4/3}$, there is no closed-form integral.
  - So LIO sprinkles spherical shells of sample dots around each nucleus and sums $E_{\text{xc}}$ across thousands of dots **in parallel on the GPU** (`g2g/`)!

> **Takeaway:** Blobs for exact algebra, smart dot-grids for the XC secret sauce!

---

## What About Time? Static DFT vs. Real-Time TD-DFT

So far we assumed the molecule sits peacefully in its lowest energy valley. What if you **shine a laser** on it?

<div class="columns">
<div>

### Static Ground-State DFT
- Electron cloud settles to its **calmest, lowest-energy shape** via the SCF loop.
- **Answers:** Bond lengths, reaction barriers, dipoles, atomic forces for MD.
- **Analogy:** Taking a sharp studio photograph of a molecule at rest.

</div>
<div>

### Real-Time TD-DFT (`timedep = 1`)
- Hit the converged cloud with a **femtosecond electric pulse** and step the cloud forward in time!
- **Answers:** What color a dye absorbs, light-driven charge transfer, solar cells.
- **Analogy:** Filming the electron cloud **sloshing back and forth** in slow motion!

</div>
</div>

> **LIO Superpower:** Real-Time TD-DFT on GPUs is one of LIO's signature capabilities (covered deeply in `classes/intro/` Lecture 09!).

---

## Quick Check #3 & Class 07 Recap

<div class="gold">

**Quick Check (True or False?):**
<ol>
  <li>DFT avoids the 10^(3Ne) exponential wall by focusing on the 3D electron cloud ρ(x, y, z).</li>
  <li>PBE (GGA) uses only the value of ρ at a point and ignores how steeply ρ changes.</li>
</ol>

</div>

*(Answers: **1. True!** — **2. False!** LDA uses only $\rho$; GGA/PBE also checks the slope $\lvert\nabla\rho\rvert$.)*

### 4 Big Ideas You Now Own
1. **Mutual $1/r_{12}$ repulsion** couples all electrons, creating an unsolvable $3N_e$-dimensional wall.
2. **SCF Loop:** Guess $\rho \to$ build field $\to$ solve 1-electron orbitals $\to$ update $\rho \to$ repeat until self-consistent.
3. **Kohn–Sham DFT:** Compute kinetic, nuclear, and classical cloud terms exactly; pack Pauli exchange + electron dodging into $E_{\text{xc}}[\rho]$.
4. **Gaussian blobs + GPU dot-grid:** Fast exact integrals plus parallel XC summation!

---

## Light Conceptual Exercises (No Heavy Math!)

1. **Feel the Exponential Wall:**
   In Python, compute the number of spatial dimensions $3N_e$ for **Ethanol** ($\text{C}_2\text{H}_6\text{O}$, 26 electrons) and **Glucose** ($\text{C}_6\text{H}_{12}\text{O}_6$, 96 electrons). How many zeros are in $10^{3N_e}$?
2. **Build a 5-Line "Mini-SCF" Toy Loop:**
   Solve the self-consistent equation `x = 0.5 * math.cos(x)` in Python starting from `x = 1.0`. Print `step`, `x_new`, and `abs(x_new - x)` until the change is below `1e-6`. Notice how simple fixed-point iteration works — and try `x = 1.5 * math.cos(x)` to see why SCF needs a **smart mixer (DIIS)**!
3. **Picking Your XC Recipe:**
   You need to run 5,000 steps of molecular dynamics on a 40-atom enzyme active site. Would you pick **LDA**, **PBE (GGA)**, or **B3LYP (Hybrid)**? Explain your tradeoff in 2 sentences.

> **Next Up — Class 08 (Grand Finale!):** Combine Classical MM (Classes 01–04) + Quantum DFT (Class 07) into **Hybrid QM/MM**, tour **real LIO input/output files**, and unlock your roadmap into `classes/intro/`!
