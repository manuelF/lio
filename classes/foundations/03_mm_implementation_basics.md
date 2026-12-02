---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 03: Building a Basic MM Engine"
footer: "Foundations of Molecular Modeling · Classical MM & MD | LIO Bridge Course"
style: |
  section {
    font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif;
    font-size: 22px;
    line-height: 1.38;
    color: #243033;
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
  section.lead h2 { color: #E2F2F3; font-size: 1.08em; font-weight: 400; border: none; margin-top: 0; }
  section.lead p  { color: #CBE6E8; font-size: 0.90em; }
  section.part {
    background: #F4F9F9;
    border-left: 16px solid #005A64;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  section.part h1 { color: #005A64; font-size: 1.85em; border: none; margin-bottom: 0.2em; }
  section.part h2 { color: #243033; font-size: 1.15em; font-weight: 500; border: none; margin-top: 0; }
  section.part p  { color: #546A6E; font-size: 0.92em; }
  h1, h2 { color: #005A64; font-weight: 700; }
  h2 { border-bottom: 2px solid #D9ECEE; padding-bottom: 6px; margin-top: 0; margin-bottom: 14px; font-size: 1.28em; }
  h3 { color: #365257; font-size: 1.0em; margin: 8px 0 5px 0; }
  blockquote {
    border-left: 5px solid #005A64;
    background: #F4F9F9;
    padding: 10px 16px;
    margin: 10px 0;
    border-radius: 0 6px 6px 0;
    color: #243033;
    font-size: 0.93em;
  }
  .gold {
    border-left: 5px solid #B8860B;
    background: #FDF9EE;
    padding: 10px 16px;
    margin: 10px 0;
    border-radius: 0 6px 6px 0;
    font-size: 0.93em;
  }
  .warn {
    border-left: 5px solid #8C1515;
    background: #FDF3F3;
    padding: 10px 16px;
    margin: 10px 0;
    border-radius: 0 6px 6px 0;
    font-size: 0.93em;
  }
  code { background: #EEF6F7; color: #005A64; padding: 1px 5px; border-radius: 3px; font-size: 0.85em; }
  pre { background: #F7FAFA; border: 1px solid #D9ECEE; border-radius: 6px; margin: 8px 0; }
  pre code { display: block; padding: 11px 14px; font-size: 0.78em; line-height: 1.34; color: #1E2A2D; background: transparent; }
  table { width: 100%; border-collapse: collapse; font-size: 0.84em; margin: 10px 0; }
  th { background: #005A64; color: #FFFFFF; padding: 7px 10px; text-align: left; }
  td { padding: 6px 10px; border-bottom: 1px solid #D9ECEE; }
  tr:nth-child(even) td { background: #F4F9F9; }
  .columns { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; align-items: start; }
  header, footer { color: #647B80; font-size: 13px; }
---

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

# Class 03
## Building a Basic MM Engine from Scratch

**Foundations of Molecular Modeling** · Part I: Classical Molecular Mechanics

*Forces · Sanity Checks · Geometry Optimization · Cutoffs, Neighbor Lists & Periodic Boxes*

---

## Where We Are & Today's Goal

In **Class 02**, we learned the Molecular Mechanics energy recipe: springs for bonds, hinges for angles, and Lennard-Jones + Coulomb for non-bonded pairs.

Today, we turn those formulas into **real working Python software**:

1. **Compute atomic forces** from the energy function (and catch bugs with a 10-line check!).
2. **Minimize energy** so badly clashing molecules relax smoothly into stable shapes.
3. **Scale up to 100,000 atoms** using cutoffs, neighbor lists, and periodic water boxes.
4. **Run a complete 25-line Python MM minimizer** on a 4-atom Argon cluster!

> **Design rule:** No heavy algebra — just clean geometry, intuitive pictures, and short runnable NumPy code.

---

<!-- _class: part -->

# Part I
## From Energy Formula to Atomic Forces

*Turning a scalar number $E$ into a 3D push on every atom*

---

## What Goes Into an MM Engine — and What Comes Out?

An MM engine is just a **pure function** that takes atomic positions and returns energy + forces:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#005A64"/>
    </marker>
    <marker id="arrGold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#B8860B"/>
    </marker>
  </defs>
  <rect x="20" y="26" width="230" height="88" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="2.2"/>
  <text x="135" y="54" text-anchor="middle" font-size="16" font-weight="700" fill="#005A64">1. Coordinates R</text>
  <text x="135" y="78" text-anchor="middle" font-size="13.5" fill="#243033">NumPy array shape (N, 3)</text>
  <text x="135" y="99" text-anchor="middle" font-size="12.5" fill="#546A6E">(x, y, z) in Angstroms</text>
  <rect x="20" y="136" width="230" height="88" rx="10" fill="#FDF9EE" stroke="#B8860B" stroke-width="2.2"/>
  <text x="135" y="164" text-anchor="middle" font-size="16" font-weight="700" fill="#8A6400">2. Topology &amp; Params</text>
  <text x="135" y="188" text-anchor="middle" font-size="13.5" fill="#243033">Bond list + (k, r0)</text>
  <text x="135" y="209" text-anchor="middle" font-size="12.5" fill="#546A6E">Atom types: eps, sigma, q</text>
  <line x1="252" y1="70" x2="310" y2="108" stroke="#005A64" stroke-width="2.6" marker-end="url(#arrTeal)"/>
  <line x1="252" y1="180" x2="310" y2="142" stroke="#B8860B" stroke-width="2.6" marker-end="url(#arrGold)"/>
  <rect x="316" y="60" width="190" height="130" rx="14" fill="#005A64"/>
  <text x="411" y="108" text-anchor="middle" font-size="19" font-weight="700" fill="#FFFFFF">MM Engine</text>
  <text x="411" y="134" text-anchor="middle" font-size="13.5" fill="#D9ECEE">Sum bonds, angles,</text>
  <text x="411" y="155" text-anchor="middle" font-size="13.5" fill="#D9ECEE">LJ &amp; Coulomb</text>
  <text x="411" y="176" text-anchor="middle" font-size="12.5" fill="#F6D88C">energy_and_forces()</text>
  <line x1="508" y1="108" x2="564" y2="70" stroke="#005A64" stroke-width="2.6" marker-end="url(#arrTeal)"/>
  <line x1="508" y1="142" x2="564" y2="180" stroke="#005A64" stroke-width="2.6" marker-end="url(#arrTeal)"/>
  <rect x="570" y="26" width="230" height="88" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="2.2"/>
  <text x="685" y="54" text-anchor="middle" font-size="16" font-weight="700" fill="#005A64">Total Energy E</text>
  <text x="685" y="78" text-anchor="middle" font-size="13.5" fill="#243033">Single scalar float</text>
  <text x="685" y="99" text-anchor="middle" font-size="12.5" fill="#546A6E">How happy is this shape?</text>
  <rect x="570" y="136" width="230" height="88" rx="10" fill="#FDF3F3" stroke="#8C1515" stroke-width="2.2"/>
  <text x="685" y="164" text-anchor="middle" font-size="16" font-weight="700" fill="#8C1515">Atomic Forces F</text>
  <text x="685" y="188" text-anchor="middle" font-size="13.5" fill="#243033">NumPy array shape (N, 3)</text>
  <text x="685" y="209" text-anchor="middle" font-size="12.5" fill="#546A6E">Downhill push (Fx, Fy, Fz)</text>
</svg>

- Notice how clean this interface is: **energy minimizers** (today) and **MD simulators** (Class 04) both just call this single function!

---

## Force = Negative Slope (In 3D!)

In Class 01, we pictured the Potential Energy Surface $E(\mathbf{R})$ as a mountain landscape.

The force on atom $i$ is simply the **steepest downhill direction** at its current position:

$$\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E = \left(-\frac{\partial E}{\partial x_i},\; -\frac{\partial E}{\partial y_i},\; -\frac{\partial E}{\partial z_i}\right)$$

- If nudging atom $i$ toward $+x$ **raises** the energy, the force pushes it toward **$-x$**.
- At the exact bottom of a valley, the slope is zero $\implies$ **every force vector is $\mathbf{0}$**.
- Because $E$ is a sum of simple terms (bonds + angles + pairs), we compute each term's force and **add them up** into `F[i]`.

---

## Worked Example: A 2-Atom Spring by Hand

Take two atoms at $\mathbf{r}_1$ and $\mathbf{r}_2$ joined by a harmonic bond spring:

$$U(r) = \frac{1}{2} k (r - r_0)^2, \qquad \mathbf{d} = \mathbf{r}_2 - \mathbf{r}_1, \qquad r = \|\mathbf{d}\|$$

Let's find the force in **3 intuitive steps** (no messy coordinates!):

1. **Direction:** Let $\hat{\mathbf{u}} = \mathbf{d} / r$ be the unit vector pointing **from atom 1 to atom 2**.
2. **Pull strength:** Slope of the spring is $\frac{dU}{dr} = k(r - r_0)$.
   - If stretched ($r > r_0$), atom 1 is pulled *toward* atom 2 (along $+\hat{\mathbf{u}}$).
   - If compressed ($r < r_0$), atom 1 is pushed *away* from atom 2 (along $-\hat{\mathbf{u}}$).
3. **Final vector forces:** $\mathbf{F}_1 = +k(r - r_0)\hat{\mathbf{u}}$ and $\mathbf{F}_2 = -k(r - r_0)\hat{\mathbf{u}}$.

---

## Newton's 3rd Law: Your Best Free Unit Test!

Look at what popped out automatically from our 2-atom spring:

$$\mathbf{F}_2 = -\mathbf{F}_1 \qquad \Longrightarrow \qquad \sum_{i=1}^{N} \mathbf{F}_i = \mathbf{0}$$

Every internal pair interaction (bond, Lennard-Jones, Coulomb) pushes atom $i$ and atom $j$ with **equal and opposite forces**.

<div class="gold">

**Software Engineering Gold:** In any MM engine with no external walls or fields, the vector sum of all forces across all atoms must equal `[0.0, 0.0, 0.0]` to machine precision (`1e-12`). Put `assert np.allclose(F.sum(axis=0), 0.0)` in your test suite on Day 1!

</div>

- It also saves **50% of your compute time**: loop only over pairs `j > i`, compute `f_vec` once, then do `F[i] += f_vec` and `F[j] -= f_vec`!

---

## Lennard-Jones Pair Force in 3 Simple Lines

The exact same chain rule works for **any** distance-only potential $U(r)$:

1. Vector from $i$ to $j$: $\mathbf{d} = \mathbf{r}_j - \mathbf{r}_i$, squared distance $r^2 = \mathbf{d} \cdot \mathbf{d}$.
2. Chain rule gives $\mathbf{F}_i = \left(\frac{1}{r}\frac{dU}{dr}\right)\mathbf{d}$ and $\mathbf{F}_j = -\mathbf{F}_i$ — notice **we never even need `sqrt(r2)`!**
3. For Lennard-Jones $U(r) = 4\varepsilon(s^2 - s)$ with $s = (\sigma^2 / r^2)^3$:

$$\mathbf{F}_i = -\frac{24\varepsilon}{r^2}\bigl(2s^2 - s\bigr)\mathbf{d}, \qquad \mathbf{F}_j = -\mathbf{F}_i$$

- **Sanity check on the sign!** When atoms are too close ($r < \sigma$), $s > 1 \implies 2s^2 - s > 0 \implies \mathbf{F}_i$ points along $-\mathbf{d}$ (**away** from atom $j$ — strong repulsion!).
- When atoms are slightly apart ($r > 2^{1/6}\sigma$), $2s^2 - s < 0 \implies \mathbf{F}_i$ points along $+\mathbf{d}$ (**toward** atom $j$ — gentle attraction!).

---

## Coding Lennard-Jones Energy & Forces (15 Lines of NumPy)

Here is a complete, bug-free Lennard-Jones engine you can paste straight into Python:

```python
import numpy as np

def lj_energy_and_forces(coords, eps=1.0, sigma=1.0):
    N = len(coords)
    E = 0.0
    F = np.zeros_like(coords)
    for i in range(N):
        for j in range(i + 1, N):
            d = coords[j] - coords[i]                 # vector i -> j
            r2 = np.dot(d, d)                         # squared distance (no sqrt!)
            sr6 = (sigma * sigma / r2) ** 3           # (sigma / r)^6
            E += 4.0 * eps * (sr6 * sr6 - sr6)        # pair potential energy
            f_vec = (-24.0 * eps / r2) * (2.0 * sr6 * sr6 - sr6) * d
            F[i] += f_vec                             # Newton's 3rd law:
            F[j] -= f_vec                             # equal and opposite!
    return E, F
```

---

## How Do You Know Your Force Code Has No Bugs?

A single flipped minus sign in a force formula can ruin an entire week of simulations.

How do computational chemists catch force bugs in **10 seconds**? The **Finite-Difference Check**!

$$F_{i,x}^{\text{num}} \approx -\frac{E(x_i + h) - E(x_i - h)}{2h}, \qquad h = 10^{-5}\text{ Å}$$

- **Idea:** Nudge one coordinate forward by a tiny step $+h$, measure $E$; nudge backward by $-h$, measure $E$; compute the rise-over-run slope!
- Compare your analytical force `F_analytic` against `F_num` for every atom and every $(x, y, z)$ axis.
- If they agree to **6–9 decimal places**, your derivative code is **100% mathematically right**.

---

## 10-Line Force-Check Script in Python

Every time you add a new energy term (bond, angle, torsion, LJ, or even quantum DFT!), run this test:

```python
E0, F_analytic = lj_energy_and_forces(coords)
F_num = np.zeros_like(coords)
h = 1e-5

for i in range(len(coords)):
    for k in range(3):                                # k = 0(x), 1(y), 2(z)
        c_plus  = coords.copy(); c_plus[i, k]  += h
        c_minus = coords.copy(); c_minus[i, k] -= h
        E_plus,  _ = lj_energy_and_forces(c_plus)
        E_minus, _ = lj_energy_and_forces(c_minus)
        F_num[i, k] = -(E_plus - E_minus) / (2.0 * h)

print("Max error:", np.max(np.abs(F_analytic - F_num)))   # ~ 8.7e-10!
assert np.allclose(F_analytic, F_num, atol=1e-5)
```

> **Pro tip:** If `F_analytic == -F_num`, you forgot the minus sign in $\mathbf{F} = -\nabla E$. If they differ by a factor of `2`, check your chain rule!

---

## Quick Check #1: Forces & Unit Tests

<div class="gold">

**Question 1:** You code a 10-atom Lennard-Jones cluster and find `F.sum(axis=0) = [0.42, -0.11, 0.03]`. Can your force function be correct?

</div>

<div class="gold">

**Question 2:** Why did our `lj_energy_and_forces` loop run `for j in range(i + 1, N)` instead of looping over all `j != i`?

</div>

**Answers:**
1. **No — definite bug!** With no external walls or fields, Newton's 3rd law guarantees $\sum_i \mathbf{F}_i = \mathbf{0}$. A nonzero sum usually means you forgot `F[j] -= f_vec` or double-counted a pair.
2. **Two reasons:** It avoids **double-counting** each pair's energy $E_{ij}$, and it cuts the math in **half** by reusing `f_vec` with opposite signs on `i` and `j`.

---

<!-- _class: part -->

# Part II
## Geometry Optimization (Energy Minimization)

*Rolling a clashing molecule safely downhill into the nearest valley*

---

## Why Raw Molecules Explode Without Minimization

Suppose you draw a molecule in a 3D editor or download a protein from an X-ray database.

- Two atoms might accidentally sit $1.5\text{ Å}$ apart instead of $3.4\text{ Å}$.
- Because Lennard-Jones repulsion scales as $(\sigma / r)^{12}$, being **half** too close multiplies the energy by $2^{12} = 4{,}096\times$!
- Huge energy $\implies$ astronomical forces $\implies$ any dynamics simulation explodes on Step 1!

<div class="warn">

**Rule #1 of Molecular Simulation:** Always run **Geometry Optimization (Energy Minimization)** first! Gently slide atoms downhill until clashes vanish and all forces shrink close to zero.

</div>

---

## Steepest Descent: Follow the Force Downhill

The simplest optimizer on Earth literally walks in the direction of the force:

$$\mathbf{R}_{\text{new}} = \mathbf{R}_{\text{old}} + \alpha\,\mathbf{F}(\mathbf{R}_{\text{old}})$$

- $\alpha$ is a small **step size** (learning rate in machine learning!).
- **Safety clamp:** If two atoms clash and $\|\mathbf{F}\| = 10^8$, clip the move so no atom jumps more than `0.05` $\text{Å}$ in a single step.
- **Pros:** Dead simple (3 lines of code!), rock-solid even when starting from terrible clashes.
- **Con:** Painfully slow in narrow valleys — it **zig-zags** back and forth across the canyon walls!

---

## Visual: Steepest Descent vs. Conjugate Gradient

Why does Steepest Descent take 15 tiny steps while Conjugate Gradient hits the bottom in 2?

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="20" y="16" width="380" height="222" rx="10" fill="#FDF3F3" stroke="#E8C6C6" stroke-width="1.5"/>
  <text x="210" y="40" text-anchor="middle" font-size="15.5" font-weight="700" fill="#8C1515">Steepest Descent (Zig-Zags!)</text>
  <ellipse cx="210" cy="136" rx="161.5" ry="75.3" fill="none" stroke="#D8BABA" stroke-width="1.2"/>
  <ellipse cx="210" cy="136" rx="136.8" ry="63.8" fill="none" stroke="#D8BABA" stroke-width="1.2"/>
  <ellipse cx="210" cy="136" rx="102.6" ry="47.8" fill="none" stroke="#D8BABA" stroke-width="1.2"/>
  <ellipse cx="210" cy="136" rx="68.4" ry="31.9" fill="none" stroke="#D8BABA" stroke-width="1.2"/>
  <ellipse cx="210" cy="136" rx="34.2" ry="15.9" fill="none" stroke="#D8BABA" stroke-width="1.2"/>
  <polyline points="96.0,82.8 108.4,140.7 164.3,114.7 169.3,137.9 191.7,127.5 193.7,136.8 202.7,132.6 203.5,136.3 207.1,134.6 207.4,136.1 208.8,135.5 209.0,136.0 209.5,135.8 209.6,136.0 209.8,135.9" fill="none" stroke="#8C1515" stroke-width="2.6" stroke-linejoin="round"/>
  <circle cx="96.0" cy="82.8" r="5" fill="#B8860B"/>
  <text x="90" y="72" text-anchor="end" font-size="12" font-weight="700" fill="#8A6400">Start</text>
  <circle cx="210" cy="136" r="4.5" fill="#005A64"/>
  <text x="210" y="226" text-anchor="middle" font-size="12.5" fill="#546A6E">Each new step is 90° to the last — bounces wall to wall</text>
  <rect x="420" y="16" width="380" height="222" rx="10" fill="#F4F9F9" stroke="#C4DFE2" stroke-width="1.5"/>
  <text x="610" y="40" text-anchor="middle" font-size="15.5" font-weight="700" fill="#005A64">Conjugate Gradient (Smart Memory)</text>
  <ellipse cx="610" cy="136" rx="161.5" ry="75.3" fill="none" stroke="#B6D6D9" stroke-width="1.2"/>
  <ellipse cx="610" cy="136" rx="136.8" ry="63.8" fill="none" stroke="#B6D6D9" stroke-width="1.2"/>
  <ellipse cx="610" cy="136" rx="102.6" ry="47.8" fill="none" stroke="#B6D6D9" stroke-width="1.2"/>
  <ellipse cx="610" cy="136" rx="68.4" ry="31.9" fill="none" stroke="#B6D6D9" stroke-width="1.2"/>
  <ellipse cx="610" cy="136" rx="34.2" ry="15.9" fill="none" stroke="#B6D6D9" stroke-width="1.2"/>
  <polyline points="496.0,82.8 508.4,140.7 610.0,136.0" fill="none" stroke="#005A64" stroke-width="3.0" stroke-linejoin="round"/>
  <circle cx="496.0" cy="82.8" r="5" fill="#B8860B"/>
  <text x="490" y="72" text-anchor="end" font-size="12" font-weight="700" fill="#8A6400">Start</text>
  <circle cx="610" cy="136" r="5" fill="#005A64"/>
  <text x="630" y="140" font-size="12" font-weight="700" fill="#005A64">Min!</text>
  <text x="610" y="226" text-anchor="middle" font-size="12.5" fill="#546A6E">Blends current force + previous direction — aims straight down valley</text>
</svg>

- Real molecules are **always** narrow valleys: stiff bonds (steep walls) + soft torsions (flat canyon floor)!

---

## Conjugate Gradient & L-BFGS (Intuition Only)

You don't need heavy linear algebra to understand modern minimizers — think about **memory**:

| Optimizer | Memory | Behavior | Best Used For |
|---|---|---|---|
| **Steepest Descent** | None ("goldfish") | Follows current force only; zig-zags | First ~200 steps to fix terrible clashes |
| **Conjugate Gradient** | Last 1 direction | Cancels previous zig-zag automatically | Smooth relaxation of large proteins |
| **L-BFGS** | Last ~10 steps | Estimates valley curvature on the fly | Fast, high-precision convergence (`scipy.optimize`) |

> **Real-world recipe (AMBER / GROMACS):** Run **500 steps of Steepest Descent** to remove giant clashes safely, then switch to **Conjugate Gradient or L-BFGS** to finish fast!

---

<!-- _class: part -->

# Part III
## Scaling MM to 100,000 Atoms

*Cutoffs, Neighbor Lists & Periodic Boundary Conditions*

---

## The $O(N^2)$ Pair Wall

Our naive double loop `for i in range(N): for j in range(i+1, N):` checks every pair of atoms.

The number of pairs grows as $N(N - 1)/2 \approx N^2 / 2$:

| System | Atoms $N$ | Pairs per Step | Naive Cost |
|---|---|---|---|
| Small organic drug | $50$ | $1{,}225$ | Instant ($\mu\text{s}$) |
| Tiny water box | $3{,}000$ | $4{,}500{,}000$ | Noticeable |
| Typical solvated protein | $100{,}000$ | **$5{,}000{,}000{,}000$** | **Too slow!** |

- Remember: a real simulation runs **millions of steps**! Checking 5 billion pairs every single step is impossible without three clever CS tricks.

---

## Trick #1: The Cutoff Radius ($r_{\text{cut}}$)

Lennard-Jones attraction dies off super fast — like $1/r^6$!

- At $r = 2.5\sigma$ ($\approx 9\text{–}10\text{ Å}$), the LJ interaction is **less than 1.6%** of the well depth.
- **Cutoff trick:** Simply ignore Lennard-Jones pairs farther apart than $r_{\text{cut}} \approx 10\text{ Å}$!
- Inside a sphere of radius $10\text{ Å}$, an atom only ever has **~150–400 neighbors** — even if the box holds 1,000,000 atoms!
- **Result:** Computing non-bonded forces drops from $O(N^2)$ to **$O(N)$**!

<div class="warn">

**Watch out for Coulomb!** Electrostatic $1/r$ decays much more slowly than $1/r^6$. Real engines like AMBER/GROMACS split Coulomb into a short-range cutoff part + a fast FFT grid part (called **PME**).

</div>

---

## Trick #2: Verlet Neighbor Lists

Wait: even with a cutoff, checking *all* pairs just to ask `"is r < r_cut?"` still costs $O(N^2)$!

**Solution (Lou Verlet, 1967):** Keep a cached list of nearby atoms using a slightly bigger **skin radius**:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <circle cx="240" cy="128" r="106" fill="#FDF9EE" stroke="#B8860B" stroke-width="2.2" stroke-dasharray="7,5"/>
  <circle cx="240" cy="128" r="72" fill="#E6F3F5" stroke="#005A64" stroke-width="2.6"/>
  <circle cx="240" cy="128" r="11" fill="#005A64"/>
  <text x="240" y="132" text-anchor="middle" font-size="12" font-weight="700" fill="#FFFFFF">i</text>
  <circle cx="204" cy="96" r="7" fill="#005A64"/>
  <circle cx="278" cy="108" r="7" fill="#005A64"/>
  <circle cx="226" cy="172" r="7" fill="#005A64"/>
  <circle cx="272" cy="162" r="7" fill="#005A64"/>
  <circle cx="154" cy="105" r="7" fill="#B8860B"/>
  <circle cx="318" cy="150" r="7" fill="#B8860B"/>
  <circle cx="250" cy="36" r="7" fill="#B8860B"/>
  <circle cx="110" cy="58" r="7" fill="#9EB0B4"/>
  <circle cx="366" cy="82" r="7" fill="#9EB0B4"/>
  <circle cx="122" cy="204" r="7" fill="#9EB0B4"/>
  <circle cx="362" cy="202" r="7" fill="#9EB0B4"/>
  <line x1="240" y1="128" x2="312" y2="128" stroke="#005A64" stroke-width="2"/>
  <text x="276" y="122" text-anchor="middle" font-size="12" font-weight="700" fill="#005A64">r_cut</text>
  <line x1="240" y1="128" x2="173" y2="210" stroke="#B8860B" stroke-width="2"/>
  <text x="166" y="182" text-anchor="middle" font-size="12" font-weight="700" fill="#8A6400">r_list</text>
  <rect x="425" y="24" width="375" height="202" rx="10" fill="#F4F9F9" stroke="#C4DFE2" stroke-width="1.6"/>
  <text x="446" y="54" font-size="16" font-weight="700" fill="#005A64">How the Skin Saves 10x-20x Time</text>
  <circle cx="452" cy="84" r="6" fill="#005A64"/>
  <text x="468" y="89" font-size="13.5" fill="#243033">Inside r_cut (10 A): compute LJ force now</text>
  <circle cx="452" cy="116" r="6" fill="#B8860B"/>
  <text x="468" y="121" font-size="13.5" fill="#243033">In skin (10-12 A): stored in list just in case</text>
  <circle cx="452" cy="148" r="6" fill="#9EB0B4"/>
  <text x="468" y="153" font-size="13.5" fill="#243033">Outside r_list: completely ignored!</text>
  <text x="446" y="186" font-size="13.5" font-weight="700" fill="#005A64">Rebuild list only once every ~10-20 steps</text>
  <text x="446" y="208" font-size="13" fill="#546A6E">(Atoms move &lt; 0.05 A/step; none can sneak across skin!)</text>
</svg>

- Paired with a 3D spatial grid (**cell lists**), even building the neighbor list is $O(N)$!

---

## Trick #3: Periodic Boundary Conditions (The "Pac-Man" Box)

If you drop a protein + 10,000 water molecules in empty vacuum, the water **evaporates** into space!

Instead, we tile our simulation box infinitely in 3D like a classic arcade screen:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arrRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#8C1515"/>
    </marker>
    <marker id="arrTeal2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#005A64"/>
    </marker>
  </defs>
  <rect x="65" y="18" width="90" height="70" fill="#F4F9F9" stroke="#B6D6D9" stroke-width="1.4"/>
  <rect x="155" y="18" width="90" height="70" fill="#F4F9F9" stroke="#B6D6D9" stroke-width="1.4"/>
  <rect x="245" y="18" width="90" height="70" fill="#F4F9F9" stroke="#B6D6D9" stroke-width="1.4"/>
  <rect x="65" y="88" width="90" height="70" fill="#F4F9F9" stroke="#B6D6D9" stroke-width="1.4"/>
  <rect x="155" y="88" width="90" height="70" fill="#E1F2F4" stroke="#005A64" stroke-width="2.8"/>
  <rect x="245" y="88" width="90" height="70" fill="#F4F9F9" stroke="#B6D6D9" stroke-width="1.4"/>
  <rect x="65" y="158" width="90" height="70" fill="#F4F9F9" stroke="#B6D6D9" stroke-width="1.4"/>
  <rect x="155" y="158" width="90" height="70" fill="#F4F9F9" stroke="#B6D6D9" stroke-width="1.4"/>
  <rect x="245" y="158" width="90" height="70" fill="#F4F9F9" stroke="#B6D6D9" stroke-width="1.4"/>
  <text x="200" y="106" text-anchor="middle" font-size="11.5" font-weight="700" fill="#005A64">Real Box (L)</text>
  <circle cx="232" cy="126" r="7" fill="#8C1515"/>
  <line x1="239" y1="126" x2="258" y2="126" stroke="#8C1515" stroke-width="2.2" marker-end="url(#arrRed)"/>
  <circle cx="142" cy="126" r="6" fill="#D59595"/>
  <line x1="148" y1="126" x2="168" y2="126" stroke="#8C1515" stroke-width="2.2" stroke-dasharray="4,3" marker-end="url(#arrRed)"/>
  <circle cx="170" cy="144" r="6.5" fill="#005A64"/>
  <circle cx="260" cy="144" r="6.5" fill="#7AB3B9"/>
  <line x1="232" y1="129" x2="255" y2="141" stroke="#005A64" stroke-width="2.2" marker-end="url(#arrTeal2)"/>
  <text x="200" y="244" text-anchor="middle" font-size="12.5" fill="#546A6E">Leave right wall -> re-enter left wall!</text>
  <rect x="385" y="24" width="415" height="202" rx="10" fill="#F4F9F9" stroke="#C4DFE2" stroke-width="1.6"/>
  <text x="406" y="54" font-size="16" font-weight="700" fill="#005A64">Minimum Image Convention (1 Line!)</text>
  <text x="406" y="82" font-size="13.5" fill="#243033">An atom near the right wall is actually right next</text>
  <text x="406" y="103" font-size="13.5" fill="#243033">to an atom near the left wall (via its periodic copy)!</text>
  <rect x="406" y="118" width="372" height="44" rx="6" fill="#FFFFFF" stroke="#005A64" stroke-width="1.4"/>
  <text x="420" y="145" font-family="monospace" font-size="14" font-weight="700" fill="#005A64">d -= box * np.round(d / box)</text>
  <text x="406" y="186" font-size="13" fill="#546A6E">Always picks the shortest distance across periodic</text>
  <text x="406" y="206" font-size="13" fill="#546A6E">boundaries (requires cutoff r_cut &lt; box / 2).</text>
</svg>

---

## Quick Check #2: Optimization & Scaling

<div class="gold">

**Question 1:** Why do real simulation protocols run ~200 steps of Steepest Descent *before* switching to L-BFGS?

</div>

<div class="gold">

**Question 2:** Suppose your cubic periodic water box has side length $L = 30\text{ Å}$. What is the largest valid Lennard-Jones cutoff radius $r_{\text{cut}}$?

</div>

**Answers:**
1. **Stability:** When atoms start with huge clashes, the curvature estimate inside L-BFGS can blow up. Steepest Descent (with a max-step cap) safely pulls clashing atoms apart first; then L-BFGS polishes the minimum fast!
2. **$r_{\text{cut}} < L / 2 = 15\text{ Å}$.** If $r_{\text{cut}} \ge L/2$, an atom could interact with *two* periodic copies of the same neighbor (or even with itself!).

---

<!-- _class: part -->

# Part IV
## Complete 25-Line Python MM Minimizer

*Watching 4 Argon atoms collapse into a perfect tetrahedron*

---

## Complete Python Minimizer — Part 1: Cluster & Engine

Let's start 4 Lennard-Jones Argon atoms (reduced units $\varepsilon = 1, \sigma = 1$) in a sloppy, stretched 3D shape:

```python
import numpy as np

def lj_energy_and_forces(coords, eps=1.0, sigma=1.0):
    N = len(coords)
    E, F = 0.0, np.zeros_like(coords)
    for i in range(N):
        for j in range(i + 1, N):
            d = coords[j] - coords[i]
            r2 = np.dot(d, d)
            sr6 = (sigma * sigma / r2) ** 3
            E += 4.0 * eps * (sr6 * sr6 - sr6)
            f_vec = (-24.0 * eps / r2) * (2.0 * sr6 * sr6 - sr6) * d
            F[i] += f_vec
            F[j] -= f_vec
    return E, F
```

- Notice: 4 atoms have $\binom{4}{2} = 6$ pairs. The lowest possible energy of one LJ pair is $-\varepsilon = -1.0$, so the **theoretical global minimum** is a regular tetrahedron with $E = -6.0000$!

---

## Complete Python Minimizer — Part 2: Steepest Descent Loop

Now add 10 lines of steepest descent with a safety clamp — copy, paste, and run!

<div class="columns">
<div>

```python
coords = np.array([
    [0.0, 0.0, 0.0], [1.3, 0.0, 0.0],
    [0.6, 1.2, 0.1], [0.5, 0.4, 1.3],
])
alpha = 0.004
for step in range(101):
    E, F = lj_energy_and_forces(coords)
    if step in (0, 20, 50, 100):
        print(f"step {step:3d} | E={E:7.4f} | "
              f"max|F|={np.max(np.abs(F)):6.4f}")
    coords += np.clip(alpha * F, -0.05, 0.05)
```

</div>
<div>

**Actual Python output:**

```text
step   0 | E=-2.7084 | max|F|=4.0404
step  20 | E=-5.9754 | max|F|=0.9973
step  50 | E=-6.0000 | max|F|=0.0004
step 100 | E=-6.0000 | max|F|=0.0000
```

> In just **100 steps**, the sloppy cluster snaps into a perfect tetrahedron ($E = -6.0000$, zero force)!

</div>
</div>

---

## Recap & Hands-On Lab

### What You Built Today
- **Forces = downhill slope** ($\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$) with Newton's 3rd law ($\sum \mathbf{F}_i = \mathbf{0}$) as a built-in unit test.
- **Finite-difference check** catches derivative bugs in 10 lines before you waste compute time.
- **Minimization** (Steepest Descent $\to$ CG / L-BFGS) removes bad clashes and drops molecules into valleys.
- **Cutoffs + Verlet neighbor lists + PBC** turn $O(N^2)$ into $O(N)$ for 100,000-atom systems.

### 15-Minute Hands-On Lab
1. **Run the 25-line minimizer** above and print all 6 final pair distances — verify every pair equals $r_{\min} = 2^{1/6} \approx 1.1225$!
2. **Break your own force code:** Flip one minus sign in `f_vec` and watch the finite-difference script catch it immediately.
3. **Add PBC:** Put 10 atoms in a cubic box `box = 5.0` and insert `d -= box * np.round(d / box)`.

> **Next in Class 04:** Our molecule sits peacefully at $T = 0\text{ K}$. Let's warm it up to room temperature ($300\text{ K}$) and make it **move** with Molecular Dynamics!
