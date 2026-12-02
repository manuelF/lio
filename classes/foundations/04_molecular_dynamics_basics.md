---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 04: Molecular Dynamics Basics"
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

# Class 04
## Molecular Dynamics: Making Molecules Move

**Foundations of Molecular Modeling** · Part I: Classical Molecular Mechanics

*Newton's Laws · Velocity Verlet · Femtosecond Timesteps · Temperature & Trajectories*

---

## Why Energy Minimization Isn't Enough

At the end of **Class 03**, our Argon cluster sat motionless at the bottom of an energy valley.

That is a **frozen snapshot at absolute zero ($T = 0\text{ K}$)** — real chemistry doesn't look like that!

- At room temperature ($300\text{ K}$), thermal energy ($k_B T \approx 0.6\text{ kcal/mol}$) keeps every atom constantly alive:
  - Bonds **vibrate** trillions of times per second.
  - Water molecules **tumble and collide** like a crowded dance floor.
  - Proteins **breathe, flex, unfold**, and open pockets for drugs to bind!

> **Molecular Dynamics (MD)** turns a static 3D photo into a **physics-accurate molecular movie**.

---

<!-- _class: part -->

# Part I
## Newton's Second Law on a Computer

*Stepping atoms forward in time — without blowing up the universe*

---

## The Core Idea of Molecular Dynamics (MD)

Give every atom $i$ a **position** $\mathbf{r}_i(t)$ and a **velocity** $\mathbf{v}_i(t)$. Then obey Isaac Newton:

$$\mathbf{a}_i(t) = \frac{\mathbf{F}_i(\mathbf{R}(t))}{m_i}$$

That gives us the entire MD engine loop in **4 repeatable steps**:

1. **Compute forces** $\mathbf{F}_i$ from current positions $\mathbf{R}(t)$ (using our Class 03 MM engine!).
2. **Divide by atomic mass** $m_i$ to get each atom's acceleration $\mathbf{a}_i$.
3. **Nudge positions and velocities** forward by a tiny time step $\Delta t$.
4. **Repeat millions of times**, saving snapshots along the way!

---

## Attempt #1: Naive Forward Euler

From first-year calculus, the most obvious way to step forward by $\Delta t$ is **Forward Euler**:

$$\mathbf{r}(t + \Delta t) = \mathbf{r}(t) + \mathbf{v}(t)\,\Delta t, \qquad \mathbf{v}(t + \Delta t) = \mathbf{v}(t) + \mathbf{a}(t)\,\Delta t$$

- It takes 2 lines of code and looks completely reasonable.
- **Hidden disaster:** Forward Euler always overshoots curved orbits outward!
- Every single vibration **injects fake energy** into the system — even with zero external heat!
- Within a few hundred steps, the bonds stretch wildly and your simulated molecule **literally explodes**.

---

## Why Forward Euler Explodes! (Exact Python Simulation)

A simple 1D harmonic spring ($k=1, m=1, \Delta t = 0.22$) simulated for 45 steps:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="20" y="14" width="350" height="224" rx="10" fill="#F9FCFC" stroke="#D9ECEE" stroke-width="1.5"/>
  <text x="195" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#005A64">Phase Space: Position x vs Velocity v</text>
  <line x1="45" y1="134" x2="345" y2="134" stroke="#CBDCE0" stroke-width="1.2"/>
  <line x1="195" y1="48" x2="195" y2="220" stroke="#CBDCE0" stroke-width="1.2"/>
  <polyline points="227.0,134.0 227.0,141.0 225.5,148.1 222.4,154.8 217.8,160.8 211.9,165.8 204.9,169.5 197.1,171.7 188.8,172.2 180.4,170.8 172.3,167.6 164.9,162.6 158.6,156.0 153.8,148.0 150.7,138.9 149.6,129.1 150.7,119.2 154.0,109.4 159.4,100.4 166.8,92.6 175.9,86.4 186.4,82.1 197.8,80.3 209.6,80.9 221.3,84.1 232.3,89.9 242.0,98.1 249.9,108.4 255.5,120.5 258.5,133.8 258.5,147.8 255.5,161.7 249.4,175.1 240.4,187.0 228.7,197.0 214.9,204.4 199.4,208.8 182.9,209.8 166.2,207.1 150.2,200.8 135.5,190.9 122.9,177.8 113.3,162.0 107.2,144.0 105.0,124.7 107.0,104.8 113.4,85.5 124.1,67.5" fill="none" stroke="#8C1515" stroke-width="2.2"/>
  <polyline points="227.0,134.0 226.2,141.0 223.9,147.6 220.3,153.5 215.3,158.6 209.5,162.4 202.9,164.8 195.9,165.8 188.9,165.2 182.2,163.1 176.1,159.6 170.9,154.9 166.9,149.1 164.2,142.7 163.0,135.8 163.4,128.8 165.3,122.0 168.7,115.9 173.3,110.6 179.0,106.5 185.4,103.6 192.3,102.3 199.4,102.5 206.2,104.2 212.5,107.4 217.9,111.8 222.3,117.3 225.3,123.7 226.8,130.5 226.8,137.5 225.3,144.3 222.3,150.6 217.9,156.2 212.5,160.6 206.2,163.8" fill="none" stroke="#005A64" stroke-width="2.8"/>
  <circle cx="227.0" cy="134.0" r="4.5" fill="#B8860B"/>
  <text x="108" y="64" font-size="12" font-weight="700" fill="#8C1515">Euler spirals out!</text>
  <text x="195" y="139" text-anchor="middle" font-size="11.5" font-weight="700" fill="#005A64">Verlet</text>
  <text x="195" y="230" text-anchor="middle" font-size="12" fill="#546A6E">Exact orbit is a closed circle</text>
  <rect x="400" y="14" width="400" height="224" rx="10" fill="#F9FCFC" stroke="#D9ECEE" stroke-width="1.5"/>
  <text x="600" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#005A64">Total Energy E(t) = K + U vs Time</text>
  <line x1="450" y1="215" x2="782" y2="215" stroke="#546A6E" stroke-width="1.5"/>
  <line x1="450" y1="45" x2="450" y2="215" stroke="#546A6E" stroke-width="1.5"/>
  <polyline points="450.0,195.0 457.3,194.0 464.7,193.0 472.0,192.0 479.3,190.8 486.7,189.7 494.0,188.4 501.3,187.2 508.7,185.8 516.0,184.4 523.3,182.9 530.7,181.4 538.0,179.7 545.3,178.0 552.7,176.2 560.0,174.4 567.3,172.4 574.7,170.3 582.0,168.2 589.3,165.9 596.7,163.5 604.0,161.0 611.3,158.4 618.7,155.7 626.0,152.8 633.3,149.8 640.7,146.7 648.0,143.3 655.3,139.9 662.7,136.2 670.0,132.4 677.3,128.4 684.7,124.2 692.0,119.8 699.3,115.2 706.7,110.4 714.0,105.4 721.3,100.0 728.7,94.5 736.0,88.6 743.3,82.5 750.7,76.1 758.0,69.4 765.3,62.4 772.7,55.0 780.0,47.2" fill="none" stroke="#8C1515" stroke-width="2.6"/>
  <polyline points="450.0,195.0 457.3,195.0 464.7,195.0 472.0,195.1 479.3,195.1 486.7,195.2 494.0,195.2 501.3,195.2 508.7,195.2 516.0,195.2 523.3,195.2 530.7,195.1 538.0,195.1 545.3,195.0 552.7,195.0 560.0,195.0 567.3,195.0 574.7,195.1 582.0,195.1 589.3,195.2 596.7,195.2 604.0,195.2 611.3,195.2 618.7,195.2 626.0,195.2 633.3,195.1 640.7,195.1 648.0,195.0 655.3,195.0 662.7,195.0 670.0,195.0 677.3,195.1 684.7,195.1 692.0,195.2 699.3,195.2 706.7,195.2 714.0,195.2 721.3,195.2 728.7,195.2 736.0,195.1 743.3,195.1 750.7,195.0 758.0,195.0 765.3,195.0 772.7,195.0 780.0,195.1" fill="none" stroke="#005A64" stroke-width="2.8"/>
  <text x="560" y="80" font-size="12.5" font-weight="700" fill="#8C1515">Forward Euler (8x energy!)</text>
  <text x="615" y="185" font-size="12.5" font-weight="700" fill="#005A64">Velocity Verlet (flat!)</text>
  <text x="615" y="232" text-anchor="middle" font-size="12" fill="#546A6E">MD step number</text>
</svg>

---

## Velocity Verlet — The Workhorse of MD

Almost every MD engine on Earth (AMBER, GROMACS, LAMMPS, OpenMM) uses **Velocity Verlet**.

It fixes Euler with a symmetric **3-step Kick – Drift – Kick** dance:

1. **Half-kick velocity** using current acceleration: $\mathbf{v}\!\left(t + \tfrac{\Delta t}{2}\right) = \mathbf{v}(t) + \tfrac{1}{2}\mathbf{a}(t)\Delta t$
2. **Drift positions** a full step: $\mathbf{r}(t + \Delta t) = \mathbf{r}(t) + \mathbf{v}\!\left(t + \tfrac{\Delta t}{2}\right)\Delta t$
3. **Recompute forces** $\mathbf{F}(t + \Delta t) \to \mathbf{a}(t + \Delta t)$, then finish the **second half-kick**:
   $\mathbf{v}(t + \Delta t) = \mathbf{v}\!\left(t + \tfrac{\Delta t}{2}\right) + \tfrac{1}{2}\mathbf{a}(t + \Delta t)\Delta t$

> **Intuition:** Instead of accelerating blindly using the *old* slope, Velocity Verlet averages the slope at the **start** and **end** of the step!

---

## Why Does Velocity Verlet Work So Well?

Four remarkable properties explain why this 3-line algorithm has ruled physics for 50+ years:

- **Time-reversible:** Flip all velocities $\mathbf{v} \to -\mathbf{v}$ and run backward — you retrace your exact steps!
- **Zero long-term energy drift:** Instead of spiraling away, total energy $E = K + U$ only wiggles gently around a constant even after **billions** of steps!
- **Cheap:** Requires only **1 force evaluation per step** (unlike 4th-order Runge-Kutta, which needs 4!).
- **Exact positions & velocities together:** Easy to compute kinetic energy and temperature at every single step.

> **Fun fact:** Higher-order textbook ODE solvers (like RK4) are *worse* than Velocity Verlet for long MD runs because they slowly bleed or gain energy over millions of steps!

---

## Complete 20-Line Python Velocity Verlet Simulator

Watch a Lennard-Jones dimer vibrate while total energy $E_{\text{tot}} = K + U$ stays rock-solid:

```python
def dimer_energy_force(r, eps=1.0, sigma=1.0):
    sr6 = (sigma / r) ** 6
    U = 4.0 * eps * (sr6 * sr6 - sr6)
    F = 24.0 * eps / r * (2.0 * sr6 * sr6 - sr6)      # F = -dU/dr
    return U, F

r, v, m, dt = 1.02, 0.0, 1.0, 0.01                    # compressed dimer, starts at rest
U, F = dimer_energy_force(r)
a = F / m

for step in range(101):
    K = 0.5 * m * v * v
    if step in (0, 20, 40, 80, 100):
        print(f"t={step*dt:.2f} | r={r:.4f} | K={K:.4f} | U={U:.4f} | E={K+U:.4f}")
    v_half = v + 0.5 * a * dt                         # 1. Half-kick
    r = r + v_half * dt                               # 2. Drift
    U, F = dimer_energy_force(r)                      #    Recompute force
    a = F / m
    v = v_half + 0.5 * a * dt                         # 3. Second half-kick
```

- Output: `E` starts at `-0.3979`, stays `-0.3990` while $K$ and $U$ trade $0.51$ units of energy back and forth!

---

## Quick Check #1: Integrators

<div class="gold">

**Question 1:** Velocity Verlet updates velocities *twice* per step (two half-kicks). Why does it still need only **one** force calculation per step?

</div>

<div class="gold">

**Question 2:** You run an isolated Velocity Verlet simulation (no thermostat) and notice total energy $E_{\text{tot}}$ steadily climbing upward. What are the two most likely bugs?

</div>

**Answers:**
1. **Force reuse!** The acceleration $\mathbf{a}(t + \Delta t)$ computed at the end of Step $n$ is **already** the starting acceleration for Step $n + 1$ — no need to compute it twice!
2. **(a) Time step $\Delta t$ is too large** for the fastest bond vibration, OR **(b) a bug in your analytical force** (run the Class 03 finite-difference check — a wrong force never conserves energy!).

---

<!-- _class: part -->

# Part II
## The Femtosecond Time-Step Wall

*Why simulating 1 millisecond of protein folding takes a supercomputer*

---

## How Big Can $\Delta t$ Be?

To track a vibrating bond accurately, you need **~10 MD steps per oscillation period**.

- In organic molecules and water, the lightest atom is **Hydrogen** ($m_{\text{H}} = 1\text{ Da}$).
- Light mass + stiff covalent spring $\implies$ O–H and C–H bonds vibrate wildly with a period of just **$10\text{ fs}$**!
- One **femtosecond** is absurdly tiny:

$$1\text{ fs} = 10^{-15}\text{ seconds}$$

- To resolve a $10\text{ fs}$ wobble safely, we are forced to choose **$\Delta t \approx 1\text{ fs}$**!
- For scale: there are as many femtoseconds in **1 second** as there are seconds in **31 million years**!

---

## The Timescale Ladder of Molecular Events

Because $\Delta t = 1\text{ fs}$, reaching biological timescales requires staggering step counts:

| Physical Event | Real Duration | MD Steps ($\Delta t = 1\text{ fs}$) | Hardware Needed |
|---|---|---|---|
| O–H bond vibration | $10\text{ fs}$ | $10$ | Laptop (microseconds) |
| Water molecule tumbles | $1\text{ ps}$ ($10^{-12}\text{ s}$) | $1{,}000$ | Laptop (seconds) |
| Protein loop flexes | $10\text{ ns}$ ($10^{-8}\text{ s}$) | $10^{7}$ | Single GPU (hours) |
| Fast small-protein folding | $10\text{ }\mu\text{s}$ ($10^{-5}\text{ s}$) | $10^{10}$ | GPU cluster (weeks) |
| Slow enzyme catalysis | $1\text{ ms}$ ($10^{-3}\text{ s}$) | **$10^{12}$** | Special-purpose / enhanced sampling |

---

## Visual: The Femtosecond Bottleneck & The SHAKE Trick

Do we really care about tracking every tiny O–H wiggle at $1\text{ fs}$? Usually **no**!

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="20" y="14" width="380" height="224" rx="10" fill="#FDF3F3" stroke="#E8C6C6" stroke-width="1.5"/>
  <text x="210" y="38" text-anchor="middle" font-size="15" font-weight="700" fill="#8C1515">Free O-H Bond (Period = 10 fs)</text>
  <line x1="55" y1="132" x2="385" y2="132" stroke="#D8BABA" stroke-width="1.2" stroke-dasharray="4,4"/>
  <polyline points="55.0,132.0 60.5,121.6 66.0,111.7 71.5,102.6 77.0,94.8 82.5,88.7 88.0,84.4 93.5,82.3 99.0,82.3 104.5,84.4 110.0,88.7 115.5,94.8 121.0,102.6 126.5,111.7 132.0,121.6 137.5,132.0 143.0,142.4 148.5,152.3 154.0,161.4 159.5,169.2 165.0,175.3 170.5,179.6 176.0,181.7 181.5,181.7 187.0,179.6 192.5,175.3 198.0,169.2 203.5,161.4 209.0,152.3 214.5,142.4 220.0,132.0 225.5,121.6 231.0,111.7 236.5,102.6 242.0,94.8 247.5,88.7 253.0,84.4 258.5,82.3 264.0,82.3 269.5,84.4 275.0,88.7 280.5,94.8 286.0,102.6 291.5,111.7 297.0,121.6 302.5,132.0 308.0,142.4 313.5,152.3 319.0,161.4 324.5,169.2 330.0,175.3 335.5,179.6 341.0,181.7 346.5,181.7 352.0,179.6 357.5,175.3 363.0,169.2 368.5,161.4 374.0,152.3 379.5,142.4 385.0,132.0" fill="none" stroke="#8C1515" stroke-width="2.4"/>
  <circle cx="55.0" cy="132.0" r="3.5" fill="#8C1515"/>
  <circle cx="71.5" cy="102.6" r="3.5" fill="#8C1515"/>
  <circle cx="88.0" cy="84.4" r="3.5" fill="#8C1515"/>
  <circle cx="104.5" cy="84.4" r="3.5" fill="#8C1515"/>
  <circle cx="121.0" cy="102.6" r="3.5" fill="#8C1515"/>
  <circle cx="137.5" cy="132.0" r="3.5" fill="#8C1515"/>
  <circle cx="154.0" cy="161.4" r="3.5" fill="#8C1515"/>
  <circle cx="170.5" cy="179.6" r="3.5" fill="#8C1515"/>
  <circle cx="187.0" cy="179.6" r="3.5" fill="#8C1515"/>
  <circle cx="203.5" cy="161.4" r="3.5" fill="#8C1515"/>
  <circle cx="220.0" cy="132.0" r="3.5" fill="#8C1515"/>
  <circle cx="253.0" cy="84.4" r="3.5" fill="#8C1515"/>
  <circle cx="302.5" cy="132.0" r="3.5" fill="#8C1515"/>
  <circle cx="352.0" cy="179.6" r="3.5" fill="#8C1515"/>
  <text x="210" y="210" text-anchor="middle" font-size="13.5" font-weight="700" fill="#8C1515">Must use dt = 1 fs (20 steps for 20 fs)</text>
  <text x="210" y="229" text-anchor="middle" font-size="12" fill="#546A6E">Step any bigger -&gt; misses peaks -&gt; explodes</text>
  <rect x="420" y="14" width="380" height="224" rx="10" fill="#F4F9F9" stroke="#C4DFE2" stroke-width="1.5"/>
  <text x="610" y="38" text-anchor="middle" font-size="15" font-weight="700" fill="#005A64">With SHAKE / RATTLE (Freeze H-Bonds)</text>
  <line x1="455" y1="132" x2="785" y2="132" stroke="#B6D6D9" stroke-width="1.2" stroke-dasharray="4,4"/>
  <polyline points="455.0,132.0 460.5,128.3 466.0,124.7 471.5,121.1 477.0,117.6 482.5,114.3 488.0,111.0 493.5,107.9 499.0,105.0 504.5,102.3 510.0,99.8 515.5,97.6 521.0,95.6 526.5,93.9 532.0,92.5 537.5,91.4 543.0,90.6 548.5,90.2 554.0,90.0 559.5,90.2 565.0,90.6 570.5,91.4 576.0,92.5 581.5,93.9 587.0,95.6 592.5,97.6 598.0,99.8 603.5,102.3 609.0,105.0 614.5,107.9 620.0,111.0 625.5,114.3 631.0,117.6 636.5,121.1 642.0,124.7 647.5,128.3 653.0,132.0 658.5,135.7 664.0,139.3 669.5,142.9 675.0,146.4 680.5,149.7 686.0,153.0 691.5,156.1 697.0,159.0 702.5,161.7 708.0,164.2 713.5,166.4 719.0,168.4 724.5,170.1 730.0,171.5 735.5,172.6 741.0,173.4 746.5,173.8 752.0,174.0 757.5,173.8 763.0,173.4 768.5,172.6 774.0,171.5 779.5,170.1 785.0,168.4" fill="none" stroke="#005A64" stroke-width="2.8"/>
  <circle cx="455.0" cy="132.0" r="4.5" fill="#B8860B"/>
  <circle cx="488.0" cy="111.0" r="4.5" fill="#B8860B"/>
  <circle cx="521.0" cy="95.6" r="4.5" fill="#B8860B"/>
  <circle cx="554.0" cy="90.0" r="4.5" fill="#B8860B"/>
  <circle cx="587.0" cy="95.6" r="4.5" fill="#B8860B"/>
  <circle cx="620.0" cy="111.0" r="4.5" fill="#B8860B"/>
  <circle cx="653.0" cy="132.0" r="4.5" fill="#B8860B"/>
  <circle cx="686.0" cy="153.0" r="4.5" fill="#B8860B"/>
  <circle cx="719.0" cy="168.4" r="4.5" fill="#B8860B"/>
  <circle cx="752.0" cy="174.0" r="4.5" fill="#B8860B"/>
  <circle cx="785.0" cy="168.4" r="4.5" fill="#B8860B"/>
  <text x="610" y="210" text-anchor="middle" font-size="13.5" font-weight="700" fill="#005A64">Safe to use dt = 2 fs (2x faster!)</text>
  <text x="610" y="229" text-anchor="middle" font-size="12" fill="#546A6E">Heavy-atom bends are 2-3x slower -&gt; half the steps</text>
</svg>

- **SHAKE / RATTLE** locks every X–H bond at its equilibrium length — instant **$2\times$ speedup** used in almost all biomolecular MD!

---

<!-- _class: part -->

# Part III
## Temperature, Ensembles & Thermostats

*How a simulation box knows it is at $300\text{ K}$*

---

## What Is Temperature at the Atomic Scale?

Temperature isn't magic — it is simply the **average kinetic energy (jiggling speed)** of the atoms!

The **Equipartition Theorem** connects atomic velocities directly to Kelvin:

$$K = \frac{1}{2}\sum_{i=1}^{N} m_i v_i^2 = \frac{3}{2}\,N\,k_B T$$

- Every atom has **3** directions to move ($x, y, z$), and each direction gets an average of $\frac{1}{2}k_B T$ of kinetic energy.
- **Hot ($600\text{ K}$):** Atoms zoom around fast.
- **Cold ($10\text{ K}$):** Atoms barely crawl.
- **Starting an MD run:** Draw random initial velocities from a Gaussian bell curve (Maxwell-Boltzmann) whose average matches $300\text{ K}$!

---

## NVE vs. NVT: Isolated Box vs. Lab Bench

Depending on what we hold constant, we get different statistical **ensembles**:

| Ensemble | Held Constant | Physical Picture | When You Use It |
|---|---|---|---|
| **NVE** (Microcanonical) | Atoms $N$, Volume $V$, **Energy $E$** | Sealed thermos in outer space | Debugging forces & checking Verlet stability! |
| **NVT** (Canonical) | Atoms $N$, Volume $V$, **Temp $T$** | Beaker sitting in a $300\text{ K}$ water bath | Realistic room-temperature chemistry |
| **NPT** (Isothermal-Isobaric) | Atoms $N$, **Pressure $P$**, **Temp $T$** | Open beaker at $300\text{ K}$ and $1\text{ atm}$ | Matching real lab density (uses a *barostat*) |

- Plain Velocity Verlet naturally simulates **NVE**. To get **NVT**, we add a **thermostat**!

---

## How Do Thermostats Control Temperature?

Think of a thermostat as gently coupling your box to an invisible room-temperature heat bath:

1. **Velocity Rescaling (e.g., Berendsen / Bussi):**
   - Measure current temperature $T$ from kinetic energy.
   - Too hot ($T > 300\text{ K}$)? Gently multiply all velocities by $\lambda < 1$ (e.g. `0.995`).
   - Too cold ($T < 300\text{ K}$)? Gently multiply by $\lambda > 1$ (e.g. `1.005`).
2. **Langevin Thermostat (Friction + Random Kicks):**
   - Add tiny drag force ($-\gamma \mathbf{v}_i$) to slow hot atoms down, plus tiny random thermal kicks to warm cold atoms up — exactly like colliding with invisible solvent molecules!

> **Modern favorite:** **Langevin** and **Bussi (v-rescale)** thermostats give the exact right thermal fluctuations at $300\text{ K}$!

---

## Visual: NVE Energy Conservation vs. NVT Temperature

What healthy MD output plots actually look like (computed directly from Python!):

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="20" y="14" width="380" height="224" rx="10" fill="#F9FCFC" stroke="#D9ECEE" stroke-width="1.5"/>
  <text x="210" y="37" text-anchor="middle" font-size="14.5" font-weight="700" fill="#005A64">NVE Run: K and U Trade, E_tot Stays Flat</text>
  <line x1="50" y1="215" x2="378" y2="215" stroke="#546A6E" stroke-width="1.4"/>
  <line x1="50" y1="48" x2="50" y2="215" stroke="#546A6E" stroke-width="1.4"/>
  <polyline points="50.0,134.3 54.1,126.8 58.2,111.3 62.3,98.6 66.4,92.9 70.4,92.7 74.5,95.7 78.6,100.1 82.7,104.7 86.8,109.2 90.9,113.2 95.0,116.7 99.1,119.8 103.1,122.5 107.2,124.8 111.3,126.7 115.4,128.3 119.5,129.7 123.6,130.9 127.7,131.9 131.8,132.6 135.8,133.3 139.9,133.7 144.0,134.0 148.1,134.2 152.2,134.3 156.3,134.2 160.4,133.9 164.5,133.6 168.6,133.0 172.6,132.4 176.7,131.5 180.8,130.5 184.9,129.2 189.0,127.7 193.1,126.0 197.2,123.9 201.3,121.5 205.3,118.7 209.4,115.4 213.5,111.7 217.6,107.5 221.7,102.9 225.8,98.3 229.9,94.3 234.0,92.3 238.1,94.3 242.1,102.8 246.2,117.5 250.3,131.3 254.4,133.0 258.5,121.0 262.6,105.6 266.7,95.5 270.8,92.3 274.8,93.6 278.9,97.4 283.0,101.9 287.1,106.5 291.2,110.8 295.3,114.6 299.4,118.0 303.5,120.9 307.5,123.4 311.6,125.6 315.7,127.4 319.8,128.9 323.9,130.2 328.0,131.3 332.1,132.2 336.2,132.9 340.3,133.5 344.3,133.9 348.4,134.1 352.5,134.2 356.6,134.2 360.7,134.1 364.8,133.8 368.9,133.4 373.0,132.8" fill="none" stroke="#B8860B" stroke-width="2.2"/>
  <polyline points="50.0,162.2 54.1,169.8 58.2,185.5 62.3,198.2 66.4,203.9 70.4,204.0 74.5,200.9 78.6,196.5 82.7,191.9 86.8,187.4 90.9,183.4 95.0,179.9 99.1,176.8 103.1,174.1 107.2,171.9 111.3,169.9 115.4,168.3 119.5,166.9 123.6,165.7 127.7,164.8 131.8,164.0 135.8,163.4 139.9,162.9 144.0,162.6 148.1,162.4 152.2,162.4 156.3,162.5 160.4,162.7 164.5,163.1 168.6,163.6 172.6,164.3 176.7,165.1 180.8,166.1 184.9,167.4 189.0,168.9 193.1,170.6 197.2,172.7 201.3,175.1 205.3,177.9 209.4,181.2 213.5,184.9 217.6,189.1 221.7,193.7 225.8,198.3 229.9,202.3 234.0,204.4 238.1,202.5 242.1,194.0 246.2,179.2 250.3,165.2 254.4,163.4 258.5,175.6 262.6,191.2 266.7,201.2 270.8,204.4 274.8,203.0 278.9,199.3 283.0,194.7 287.1,190.1 291.2,185.8 295.3,182.0 299.4,178.6 303.5,175.7 307.5,173.2 311.6,171.1 315.7,169.2 319.8,167.7 323.9,166.4 328.0,165.3 332.1,164.4 336.2,163.7 340.3,163.2 344.3,162.8 348.4,162.5 352.5,162.4 356.6,162.4 360.7,162.5 364.8,162.8 368.9,163.2 373.0,163.8" fill="none" stroke="#548B94" stroke-width="2.2"/>
  <polyline points="50.0,162.2 54.1,162.3 58.2,162.5 62.3,162.5 66.4,162.5 70.4,162.4 74.5,162.4 78.6,162.4 82.7,162.4 86.8,162.4 90.9,162.4 95.0,162.4 99.1,162.4 103.1,162.4 107.2,162.4 111.3,162.4 115.4,162.4 119.5,162.4 123.6,162.4 127.7,162.4 131.8,162.4 135.8,162.4 139.9,162.4 144.0,162.4 148.1,162.4 152.2,162.4 156.3,162.4 160.4,162.4 164.5,162.4 168.6,162.4 172.6,162.4 176.7,162.4 180.8,162.4 184.9,162.4 189.0,162.4 193.1,162.4 197.2,162.4 201.3,162.4 205.3,162.4 209.4,162.4 213.5,162.4 217.6,162.4 221.7,162.4 225.8,162.4 229.9,162.4 234.0,162.5 238.1,162.5 242.1,162.5 246.2,162.4 250.3,162.2 254.4,162.2 258.5,162.4 262.6,162.5 266.7,162.5 270.8,162.5 274.8,162.4 278.9,162.4 283.0,162.4 287.1,162.4 291.2,162.4 295.3,162.4 299.4,162.4 303.5,162.4 307.5,162.4 311.6,162.4 315.7,162.4 319.8,162.4 323.9,162.4 328.0,162.4 332.1,162.4 336.2,162.4 340.3,162.4 344.3,162.4 348.4,162.4 352.5,162.4 356.6,162.4 360.7,162.4 364.8,162.4 368.9,162.4 373.0,162.4" fill="none" stroke="#005A64" stroke-width="2.8"/>
  <text x="95" y="84" font-size="12" font-weight="700" fill="#B8860B">Kinetic K(t)</text>
  <text x="110" y="206" font-size="12" font-weight="700" fill="#548B94">Potential U(t)</text>
  <text x="315" y="154" font-size="12" font-weight="700" fill="#005A64">E_tot</text>
  <text x="210" y="232" text-anchor="middle" font-size="12" fill="#546A6E">Time</text>
  <rect x="420" y="14" width="380" height="224" rx="10" fill="#F9FCFC" stroke="#D9ECEE" stroke-width="1.5"/>
  <text x="610" y="37" text-anchor="middle" font-size="14.5" font-weight="700" fill="#005A64">NVT Run: Warming &amp; Holding 300 K</text>
  <line x1="450" y1="215" x2="785" y2="215" stroke="#546A6E" stroke-width="1.4"/>
  <line x1="450" y1="48" x2="450" y2="215" stroke="#546A6E" stroke-width="1.4"/>
  <line x1="450" y1="97.1" x2="785" y2="97.1" stroke="#8C1515" stroke-width="1.8" stroke-dasharray="6,4"/>
  <text x="456" y="89" font-size="11.5" font-weight="700" fill="#8C1515">Target T = 300 K</text>
  <polyline points="450.0,175.7 455.6,153.6 461.3,145.1 466.9,140.2 472.5,121.3 478.2,120.8 483.8,110.3 489.4,111.5 495.0,104.1 500.7,111.2 506.3,123.6 511.9,126.7 517.6,123.5 523.2,116.9 528.8,126.6 534.5,118.6 540.1,122.9 545.7,125.2 551.3,117.3 557.0,107.4 562.6,108.1 568.2,104.4 573.9,107.9 579.5,107.1 585.1,99.8 590.8,91.2 596.4,95.7 602.0,92.6 607.6,90.9 613.3,89.2 618.9,88.2 624.5,92.1 630.2,99.3 635.8,102.6 641.4,90.6 647.1,102.9 652.7,109.3 658.3,108.9 663.9,96.1 669.6,99.9 675.2,92.0 680.8,97.0 686.5,96.1 692.1,103.4 697.7,104.3 703.4,93.3 709.0,90.7 714.6,88.2 720.3,87.4 725.9,94.1 731.5,114.1 737.1,116.1 742.8,98.0 748.4,105.2 754.0,99.4 759.7,100.8 765.3,93.6 770.9,99.9 776.6,104.8 782.2,106.3" fill="none" stroke="#005A64" stroke-width="2.4"/>
  <text x="615" y="232" text-anchor="middle" font-size="12" fill="#546A6E">Time (natural fluctuations around 300 K!)</text>
</svg>

---

## Quick Check #2: Timesteps & Thermostats

<div class="gold">

**Question 1:** You run a 200-atom NVT simulation at $T_{\text{target}} = 300\text{ K}$ and see instantaneous temperature bouncing between $280\text{ K}$ and $320\text{ K}$. Is your thermostat broken?

</div>

<div class="gold">

**Question 2:** With SHAKE enabled ($\Delta t = 2\text{ fs}$), how many Velocity Verlet steps do you need to simulate $100\text{ ns}$ ($10^{-7}\text{ s}$)?

</div>

**Answers:**
1. **No — that is completely normal and physically required!** Small systems have natural thermal fluctuations of size $\Delta T / T \sim 1/\sqrt{N}$. Only the *time average* equals $300\text{ K}$!
2. **$50{,}000{,}000$ steps!** Since $1\text{ ns} = 10^6\text{ fs}$, $100\text{ ns} = 10^8\text{ fs}$, and $10^8\text{ fs} / 2\text{ fs} = 5 \times 10^7$ steps.

---

<!-- _class: part -->

# Part IV
## From Trajectories to Real Science (and LIO!)

*Turning millions of frames into chemical predictions*

---

## What Comes Out of an MD Simulation?

As the MD loop runs, we save snapshots of all atomic coordinates every ~500–1,000 steps.

This sequence of frames $\mathbf{R}(t_0), \mathbf{R}(t_1), \mathbf{R}(t_2), \dots$ is called a **trajectory**:

- **File formats:** Text `.xyz` (tiny systems) or compact binary `.dcd` / `.xtc` / `.nc` (gigabytes of protein movies!).
- **Viewers:** Open them in **VMD**, **PyMOL**, or **ChimeraX** to literally watch a drug bind or a water shell rearrange.
- **Golden rule of analysis:** Never trust a single snapshot! Real lab measurements (NMR, X-ray, calorimetry) measure **averages over billions of configurations** — so we compute averages across our trajectory!

---

## Boltzmann Probability: Why Low-Energy Valleys Win

During an NVT simulation at temperature $T$, how often does the molecule visit a configuration $\mathbf{R}$?

Nature obeys the **Boltzmann distribution**:

$$p(\mathbf{R}) \propto e^{-E(\mathbf{R}) / (k_B T)}$$

- **Intuition:** Low-energy valleys are visited exponentially **more often** than high-energy hills!
- At room temperature ($k_B T \approx 0.6\text{ kcal/mol}$):
  - Two shapes separated by $0.6\text{ kcal/mol}$ $\implies$ ratio $\approx 2.7 : 1$.
  - Separated by **$1.4\text{ kcal/mol}$** $\implies$ lower valley is visited **$10\times$ more often**!
  - Separated by **$6\text{ kcal/mol}$** $\implies$ lower valley wins **$22{,}000 : 1$**!

---

## Example Observable: Liquid Water Structure $g(r)$

How do we check if our water simulation matches real laboratory X-ray experiments?

Compute the **Radial Distribution Function $g(r)$**: *"Given one oxygen atom, how likely is another oxygen at distance $r$?"*

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;" xmlns="http://www.w3.org/2000/svg">
  <rect x="20" y="12" width="780" height="226" rx="10" fill="#F9FCFC" stroke="#D9ECEE" stroke-width="1.5"/>
  <line x1="75" y1="212" x2="770" y2="212" stroke="#546A6E" stroke-width="1.6"/>
  <line x1="75" y1="30" x2="75" y2="212" stroke="#546A6E" stroke-width="1.6"/>
  <line x1="75" y1="157" x2="770" y2="157" stroke="#B8860B" stroke-width="1.5" stroke-dasharray="6,4"/>
  <text x="695" y="149" font-size="12" font-weight="700" fill="#8A6400">Bulk liquid = 1.0</text>
  <polyline points="75.0,212.0 83.6,212.0 92.1,212.0 100.7,212.0 109.2,212.0 117.8,212.0 126.4,212.0 134.9,212.0 143.5,212.0 152.1,212.0 160.6,212.0 169.2,212.0 177.8,212.0 186.3,212.0 194.9,212.0 203.4,212.0 212.0,212.0 220.6,212.0 229.1,212.0 237.7,212.0 246.2,212.0 254.8,212.0 263.4,212.0 271.9,212.0 280.5,204.7 289.1,182.7 297.6,132.2 306.2,80.1 314.8,58.1 323.3,69.6 331.9,101.4 340.4,134.7 349.0,158.0 357.6,169.9 366.1,174.2 374.7,174.1 383.2,171.7 391.8,168.0 400.4,163.5 408.9,159.0 417.5,154.9 426.1,151.4 434.6,148.8 443.2,146.9 451.8,145.9 460.3,145.6 468.9,145.9 477.4,146.9 486.0,148.4 494.6,150.2 503.1,152.1 511.7,154.1 520.2,155.9 528.8,157.5 537.4,158.7 545.9,159.6 554.5,160.1 563.1,160.3 571.6,160.2 580.2,159.9 588.8,159.4 597.3,158.7 605.9,158.0 614.4,157.2 623.0,156.5 631.6,155.9 640.1,155.4 648.7,155.0 657.3,154.7 665.8,154.6 674.4,154.6 682.9,154.7 691.5,154.9 700.1,155.1 708.6,155.4 717.2,155.6 725.8,155.9 734.3,156.1 742.9,156.3 751.4,156.5 760.0,156.6" fill="none" stroke="#005A64" stroke-width="3.0"/>
  <text x="172" y="198" text-anchor="middle" font-size="12.5" font-weight="700" fill="#8C1515">Excluded volume</text>
  <text x="172" y="209" text-anchor="middle" font-size="11" fill="#8C1515">(LJ steric wall!)</text>
  <circle cx="314.8" cy="58.1" r="4.5" fill="#005A64"/>
  <text x="330" y="54" font-size="13" font-weight="700" fill="#005A64">1st Hydration Shell (2.8 A)</text>
  <text x="330" y="71" font-size="12" fill="#546A6E">~4 H-bonded neighbors</text>
  <circle cx="460.3" cy="145.6" r="4" fill="#005A64"/>
  <text x="462" y="128" text-anchor="middle" font-size="12.5" font-weight="700" fill="#005A64">2nd Shell (4.5 A)</text>
  <text x="75" y="230" text-anchor="middle" font-size="11.5" fill="#546A6E">0 A</text>
  <text x="246" y="230" text-anchor="middle" font-size="11.5" fill="#546A6E">2 A</text>
  <text x="417" y="230" text-anchor="middle" font-size="11.5" fill="#546A6E">4 A</text>
  <text x="589" y="230" text-anchor="middle" font-size="11.5" fill="#546A6E">6 A</text>
  <text x="760" y="230" text-anchor="middle" font-size="11.5" fill="#546A6E">8 A</text>
  <text x="42" y="125" text-anchor="middle" font-size="13" font-weight="700" fill="#005A64" transform="rotate(-90,42,125)">g(r)</text>
</svg>

---

## How Real MD Engines (AMBER / GROMACS) Talk to LIO

Now you know the exact architecture behind real **QM/MM Molecular Dynamics** with **LIO**!

1. **AMBER / GROMACS** owns the main **Velocity Verlet MD loop**, periodic water box, thermostat, and 50,000 classical MM atoms.
2. At **every single $1\text{ fs}$ step**, AMBER sends the reactive active-site coordinates (say, 40 atoms where a chemical bond is breaking!) + surrounding MM water point charges to **LIO**.
3. **LIO** runs GPU-accelerated quantum mechanics (DFT) and hands back exact quantum forces $\mathbf{F}_{\text{QM}}$.
4. **AMBER** combines $\mathbf{F}_{\text{QM}} + \mathbf{F}_{\text{MM}}$ and takes the next Velocity Verlet step!

> Everything you learned in Classes 01–04 is **literally the outer engine** that drives LIO in real research!

---

## End of Part I — What You Mastered (Classes 01–04)

| Class | Core Superpower You Now Have |
|---|---|
| **01** | Read 3D `.xyz` molecules, convert energy scales ($k_B T \approx 0.6\text{ kcal/mol}$), picture the PES |
| **02** | Understand AMBER/CHARMM balls-and-springs force fields — and the 3 walls where MM breaks |
| **03** | Code pair forces, finite-difference tests, steepest descent, cutoffs, neighbor lists & PBC |
| **04** | Run Velocity Verlet MD, respect the $1\text{ fs}$ wall, control temperature ($T$), analyze $g(r)$ |

<div class="gold">

**Coming Up in Part II (Classes 05–08):** Classical springs can't break chemical bonds or move electrons. In **Class 05**, we open the quantum box with zero intimidation — starting with electrons as standing waves on a guitar string!

</div>

---

## Recap & Hands-On Lab

### What You Mastered Today
- **Forward Euler explodes** because it injects fake energy; **Velocity Verlet** (Kick–Drift–Kick) is time-reversible and conserves energy over billions of steps.
- **Femtosecond wall:** Fast H-bond stretches force $\Delta t \approx 1\text{ fs}$ (or $2\text{ fs}$ with **SHAKE**).
- **Temperature = average kinetic energy** ($K = \frac{3}{2} N k_B T$); **NVE** tests conservation, **NVT** (thermostats) matches real $300\text{ K}$ lab conditions.
- **Trajectories** sample the Boltzmann distribution $p \propto e^{-E/k_B T}$ to predict real lab observables like $g(r)$.

### 15-Minute Hands-On Lab
1. **Run the 20-line Velocity Verlet dimer** for `500` steps with `dt = 0.01`, then try `dt = 0.08` — find the exact time step where energy conservation breaks!
2. **Watch Euler blow up:** Replace the 3 Verlet lines with `r += v * dt; v += a * dt` and watch `E = K + U` climb every single oscillation.
3. **Add a 2-line thermostat:** After each step, scale velocity gently (`v *= 0.995`) to simulate friction and watch the vibrating dimer cool down to the bottom of the well!
