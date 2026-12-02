---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 10: The Self-Consistent Field (SCF) Dance"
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

# Class 10
## The Self-Consistent Field (SCF) Dance & Electron Density

**Foundations of Molecular Modeling** · Part III: Practical Quantum Chemistry

*The Chicken-and-Egg Loop, Charge Sloshing, Damping, DIIS Intuition & Reading Real SCF Logs*

---

## Today's Big Question

In Class 09, we packed our box of Gaussian LEGO bricks. Now comes the moment of truth: **how does the computer find the exact 3D electron cloud $\rho(\mathbf{r})$?**

1. **The Chicken-and-Egg Loop:** Why you can't solve for electrons in one shot.
2. **Initial Guesses & Charge Sloshing:** Why naive updates ping-pong wildly!
3. **Taming the Dance:** Linear damping, **DIIS** extrapolation, level shifting & smearing.
4. **Reading Real SCF Logs:** Spotting healthy vs. sick runs + a live Python demo!

---

<!-- _class: part -->

# Part 1
## The Chicken-and-Egg Loop

*Why quantum chemistry solves molecules by dancing in a circle until everything agrees!*

---

## The Chicken-and-Egg Puzzle

Suppose you want to know where the 10 electrons of a water molecule sit:

- To find an electron's orbital, you need the **electric landscape $V_{\text{eff}}$** it feels.
- That landscape includes the **repulsion from all the other 9 electrons**!
- **The Catch:** You don't know where the other 9 electrons are sitting until you solve for *their* orbitals!

> **The Self-Consistent Field (SCF) idea:** Make an educated guess for the cloud $\rho$, build the electric field it creates, solve for the new cloud, and repeat until **input cloud = output cloud**!

---

## Everyday Analogy: Quiet Seats in a Movie Theater

Imagine 200 people entering a movie theater who all want to sit **as far from the crowd as possible**:

- **Round 1:** Everyone guesses the front rows are empty and rushes to the front!
- **Round 2:** Now the front is packed and the back is empty — so everyone rushes to the back!
- **Round 3+:** If people adjust *gently* instead of all jumping at once, they gradually spread evenly across the whole theater.
- **Self-Consistency:** Nobody wants to switch seats anymore! The seating pattern matches the exact quietness everyone expected!

---

## Visual: One Complete SCF Cycle Step-by-Step

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#005A64"/></marker>
    <marker id="arrGold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#B8860B"/></marker>
    <marker id="arrRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#8C1515"/></marker>
  </defs>
  <rect x="14" y="20" width="166" height="66" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="97" y="45" font-size="12.5" font-weight="700" fill="#005A64" text-anchor="middle">1. Initial Guess</text>
  <text x="97" y="65" font-size="11.5" fill="#5B6B6D" text-anchor="middle">SAD / H_core → ρ₀</text>
  <line x1="180" y1="53" x2="216" y2="53" stroke="#005A64" stroke-width="2.2" marker-end="url(#arrTeal)"/>
  <rect x="220" y="20" width="176" height="66" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="308" y="45" font-size="12.5" font-weight="700" fill="#005A64" text-anchor="middle">2. Build Field V_eff</text>
  <text x="308" y="65" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Nuclei + repulsion + XC</text>
  <line x1="396" y1="53" x2="432" y2="53" stroke="#005A64" stroke-width="2.2" marker-end="url(#arrTeal)"/>
  <rect x="436" y="20" width="176" height="66" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="524" y="45" font-size="12.5" font-weight="700" fill="#005A64" text-anchor="middle">3. Solve Orbitals</text>
  <text x="524" y="65" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Diagonalize → ψ_i, ε_i</text>
  <line x1="612" y1="53" x2="646" y2="53" stroke="#005A64" stroke-width="2.2" marker-end="url(#arrTeal)"/>
  <rect x="650" y="20" width="156" height="66" rx="10" fill="#FDF9EE" stroke="#B8860B" stroke-width="2"/>
  <text x="728" y="45" font-size="12.5" font-weight="700" fill="#B8860B" text-anchor="middle">4. Fill Lowest</text>
  <text x="728" y="65" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Aufbau (2 e⁻ / level)</text>
  <line x1="728" y1="86" x2="728" y2="146" stroke="#005A64" stroke-width="2.2" marker-end="url(#arrTeal)"/>
  <rect x="614" y="150" width="192" height="68" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="710" y="176" font-size="12.5" font-weight="700" fill="#005A64" text-anchor="middle">5. New Cloud ρ_new</text>
  <text x="710" y="196" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Sum |ψ_i|² over occ.</text>
  <line x1="614" y1="184" x2="554" y2="184" stroke="#005A64" stroke-width="2.2" marker-end="url(#arrTeal)"/>
  <rect x="334" y="150" width="216" height="68" rx="10" fill="#FDF9EE" stroke="#B8860B" stroke-width="2.2"/>
  <text x="442" y="175" font-size="12.5" font-weight="700" fill="#B8860B" text-anchor="middle">6. Stopped Changing?</text>
  <text x="442" y="196" font-size="11.5" fill="#2E2D29" text-anchor="middle">|ΔE| &lt; 10⁻⁶ &amp; |ΔP| small?</text>
  <line x1="334" y1="184" x2="210" y2="184" stroke="#005A64" stroke-width="2.4" marker-end="url(#arrTeal)"/>
  <text x="272" y="175" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">YES!</text>
  <rect x="14" y="150" width="192" height="68" rx="10" fill="#005A64" stroke="#005A64" stroke-width="2"/>
  <text x="110" y="176" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">CONVERGED!</text>
  <text x="110" y="197" font-size="11" fill="#D8F0F2" text-anchor="middle">Read Energy &amp; Forces</text>
  <polyline points="442,150 442,120 308,120 308,90" fill="none" stroke="#8C1515" stroke-width="2.2" stroke-dasharray="6,3" marker-end="url(#arrRed)"/>
  <rect x="316" y="106" width="218" height="24" rx="5" fill="#FDF4F4" stroke="#8C1515" stroke-width="1.2"/>
  <text x="425" y="122" font-size="11.2" font-weight="700" fill="#8C1515" text-anchor="middle">NO → Mix ρ_old &amp; ρ_new (DIIS)</text>
  <text x="410" y="241" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Self-Consistent = the output cloud ρ_new creates the exact same field V_eff that produced it!</text>
</svg>

---

## Filling Orbitals & Building the New Cloud

Inside each SCF cycle, once the computer solves for the molecular orbitals $\psi_i(\mathbf{r})$ and their energies $\varepsilon_i$:

- **Step 4 — Aufbau Filling:** Pour electrons into the **lowest-energy orbitals first** (2 electrons per orbital in a closed-shell molecule: spin-up + spin-down).
- **Step 5 — New Electron Density:** Add up the probability clouds of every occupied orbital:

$$\rho_{\text{new}}(\mathbf{r}) = \sum_{i=1}^{N_{\text{occ}}} n_i\,\lvert\psi_i(\mathbf{r})\rvert^2$$

- If $\rho_{\text{new}}$ matches $\rho_{\text{old}}$ (and the total energy stops changing), the dance is **converged**!

---

## Where Does the Initial Guess $\rho_0$ Come From?

A good starting guess cuts SCF time in half — a terrible guess can send the dance spinning! Codes use **three classic guesses**:

| Guess Method | How It Works | Verdict |
|---|---|---|
| **Core Hamiltonian (`H_core`)** | Ignores electron–electron repulsion completely on step 0 | Fast but **crude** — packs electrons way too tightly onto heavy nuclei |
| **SAD (Superposition of Atomic Densities)** | Glues pre-solved neutral spherical atom clouds together | **Awesome default!** Already 95% of the way to the real molecule |
| **Previous Geometry Restart** | Reuses the converged density from the last MD or opt step | **Blazingly fast!** Often converges in just **3–5 SCF cycles** |

---

## Quick Check #1 (Pause & Think)

<div class="gold">

**Question:** During a molecular dynamics (MD) simulation, atoms move by only ~0.01 Å per femtosecond step. Why does restarting SCF from the previous step's electron density converge in ~4 cycles, whereas starting fresh from `H_core` might take 25 cycles?

</div>

**Think for 10 seconds!**

- Because moving nuclei by 0.01 Å barely shifts the true 3D electron cloud $\rho(\mathbf{r})$!
- Starting from the previous step drops you right on the doorstep of self-consistency, while `H_core` starts far away with zero electron–electron repulsion!

---

<!-- _class: part -->

# Part 2
## When SCF Goes Wild: Charge Sloshing!

*What happens when electrons keep overshooting each other like a broken thermostat?*

---

## Naive Updates Can Ping-Pong Forever!

What if you throw away $\rho_{\text{old}}$ completely and jump 100% to $\rho_{\text{new}}$ every single cycle?

- **Cycle 1:** Atom A looks slightly welcoming $\to$ too much negative charge piles onto Atom A!
- **Cycle 2:** Now Atom A is super crowded and repulsive $\to$ all that charge flees across the molecule to Atom B!
- **Cycle 3:** Atom B is now overcrowded $\to$ everything slams right back onto Atom A!

<div class="warn">

**Charge Sloshing:** Just like water sloshing back and forth in a bathtub, naive SCF updates can **oscillate forever** without ever settling down!

</div>

---

## Visual: Charge Sloshing vs. Damping vs. DIIS

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="8" y="6" width="804" height="238" rx="10" fill="#FFFFFF" stroke="#D5E6E8" stroke-width="1.5"/>
  <line x1="70" y1="208" x2="564" y2="208" stroke="#2E2D29" stroke-width="1.5"/>
  <line x1="70" y1="30" x2="70" y2="208" stroke="#2E2D29" stroke-width="1.5"/>
  <line x1="70" y1="124.0" x2="564" y2="124.0" stroke="#2E2D29" stroke-width="1.4" stroke-dasharray="6,4"/>
  <text x="558" y="117.0" font-size="11" font-weight="700" fill="#2E2D29" text-anchor="end">True target q* = 0.50</text>
  <line x1="70.0" y1="208" x2="70.0" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="70.0" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">0</text>
  <line x1="140.0" y1="208" x2="140.0" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="140.0" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">2</text>
  <line x1="210.0" y1="208" x2="210.0" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="210.0" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">4</text>
  <line x1="280.0" y1="208" x2="280.0" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="280.0" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">6</text>
  <line x1="350.0" y1="208" x2="350.0" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="350.0" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">8</text>
  <line x1="420.0" y1="208" x2="420.0" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="420.0" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">10</text>
  <line x1="490.0" y1="208" x2="490.0" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="490.0" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">12</text>
  <line x1="560.0" y1="208" x2="560.0" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="560.0" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">14</text>
  <line x1="65" y1="208.0" x2="70" y2="208.0" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="59" y="212.0" font-size="11" fill="#5B6B6D" text-anchor="end">0.0</text>
  <line x1="65" y1="124.0" x2="70" y2="124.0" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="59" y="128.0" font-size="11" fill="#5B6B6D" text-anchor="end">0.5</text>
  <line x1="65" y1="40.0" x2="70" y2="40.0" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="59" y="44.0" font-size="11" fill="#5B6B6D" text-anchor="end">1.0</text>
  <text x="317" y="241" font-size="11.5" font-weight="600" fill="#2E2D29" text-anchor="middle">SCF Iteration</text>
  <text x="22" y="122" font-size="11.5" font-weight="600" fill="#2E2D29" text-anchor="middle" transform="rotate(-90 22 122)">Charge q on Atom A</text>
  <polyline points="70.0,182.8 105.0,48.2 140.0,204.5 175.0,42.8 210.0,205.3 245.0,42.7 280.0,205.3 315.0,42.7 350.0,205.3 385.0,42.7 420.0,205.3 455.0,42.7 490.0,205.3 525.0,42.7 560.0,205.3" fill="none" stroke="#8C1515" stroke-width="2.1" stroke-dasharray="5,3"/>
  <polyline points="70.0,182.8 105.0,128.9 140.0,122.8 175.0,124.3 210.0,123.9 245.0,124.0 280.0,124.0 315.0,124.0 350.0,124.0 385.0,124.0 420.0,124.0 455.0,124.0 490.0,124.0 525.0,124.0 560.0,124.0" fill="none" stroke="#005A64" stroke-width="2.8"/>
  <polyline points="70.0,182.8 105.0,128.9 140.0,122.0 175.0,124.0 210.0,124.0 245.0,124.0 280.0,124.0 315.0,124.0 350.0,124.0 385.0,124.0 420.0,124.0 455.0,124.0 490.0,124.0 525.0,124.0 560.0,124.0" fill="none" stroke="#B8860B" stroke-width="2.5"/>
  <circle cx="70.0" cy="182.8" r="3.2" fill="#005A64"/>
  <circle cx="105.0" cy="128.9" r="3.2" fill="#005A64"/>
  <circle cx="140.0" cy="122.8" r="3.2" fill="#005A64"/>
  <circle cx="175.0" cy="124.3" r="3.2" fill="#005A64"/>
  <circle cx="210.0" cy="123.9" r="3.2" fill="#005A64"/>
  <circle cx="280.0" cy="124.0" r="3.2" fill="#005A64"/>
  <circle cx="420.0" cy="124.0" r="3.2" fill="#005A64"/>
  <circle cx="105.0" cy="48.2" r="3.0" fill="#8C1515"/>
  <circle cx="140.0" cy="204.5" r="3.0" fill="#8C1515"/>
  <circle cx="175.0" cy="42.8" r="3.0" fill="#8C1515"/>
  <circle cx="210.0" cy="205.3" r="3.0" fill="#8C1515"/>
  <rect x="578" y="28" width="222" height="178" rx="8" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.4"/>
  <text x="689" y="50" font-size="12.5" font-weight="700" fill="#005A64" text-anchor="middle">Update Strategy</text>
  <line x1="592" y1="78" x2="624" y2="78" stroke="#8C1515" stroke-width="2.2" stroke-dasharray="5,3"/>
  <text x="632" y="82" font-size="11.5" font-weight="700" fill="#8C1515">Naive (α = 1.0)</text>
  <text x="632" y="97" font-size="10.5" fill="#5B6B6D">Sloshes forever!</text>
  <line x1="592" y1="124" x2="624" y2="124" stroke="#005A64" stroke-width="2.8"/>
  <text x="632" y="128" font-size="11.5" font-weight="700" fill="#005A64">Damped (α = 0.4)</text>
  <text x="632" y="143" font-size="10.5" fill="#5B6B6D">Smooth in ~10 steps</text>
  <line x1="592" y1="170" x2="624" y2="170" stroke="#B8860B" stroke-width="2.5"/>
  <text x="632" y="174" font-size="11.5" font-weight="700" fill="#B8860B">DIIS Extrapolation</text>
  <text x="632" y="189" font-size="10.5" fill="#5B6B6D">Snaps to q* in ~4!</text>
</svg>

---

## Famous SCF Troublemakers in Real Chemistry

Some molecules converge effortlessly in 8 cycles (like water or methane). Others are notorious for wild charge sloshing:

- **Transition-metal complexes:** e.g., **Iron (Fe) in Heme / hemoglobin** — crowded $3d$ orbitals sit almost on top of each other in energy!
- **Stretched or breaking bonds:** Pulling a covalent bond apart pushes its bonding and antibonding orbitals right together.
- **Metals & long conjugated wires:** Electrons glide freely from one end to the other with almost zero energy penalty!

> **What do all three troublemakers share?** A **tiny HOMO–LUMO energy gap!**

---

## Why a Tiny HOMO–LUMO Gap Causes Flip-Flopping

Remember **HOMO** (highest occupied orbital) and **LUMO** (lowest empty orbital) from Class 06!

- **Big gap (e.g., water, ~7 eV):** The occupied orbitals sit far below the empty ones. Small field changes never reshuffle which orbitals get filled — SCF glides straight home!
- **Tiny gap (e.g., Fe–Heme, < 0.2 eV):** The HOMO and LUMO are practically tied in energy!
  - On **odd steps**, Orbital A dips 0.01 eV lower and grabs 2 electrons.
  - On **even steps**, filling A pushes A up, so Orbital B grabs the 2 electrons instead!
  - Result: endless orbital **flip-flopping**!

---

<!-- _class: part -->

# Part 3
## Taming the Dance: Three Clever Tricks

*How modern DFT codes (including LIO!) turn wild oscillations into crisp convergence!*

---

## Trick 1 — Linear Mixing (Damping): Take Smaller Steps!

If jumping 100% to $\rho_{\text{new}}$ overshoots the target, simply step **partway** there:

$$\rho_{\text{next}} = (1 - \alpha)\,\rho_{\text{old}} + \alpha\,\rho_{\text{new}}$$

- Choose a gentle mixing fraction like **$\alpha = 0.2$ to $0.4$** (keep 60–80% of the old cloud, blend in 20–40% of the new cloud).
- **Pros:** Dead simple, rock-solid, immediately kills violent ping-ponging!
- **Cons:** Plays it *too* safe — can crawl along for 40–100 iterations when far from convergence.

---

## Trick 2 — DIIS Extrapolation: Canceling Out the Wobble!

In 1980, Peter Pulay invented **DIIS** (*Direct Inversion in the Iterative Subspace*) — the workhorse accelerator inside almost every quantum code today (including **LIO**, where `ndiis = 15`!).

Forget scary linear algebra — here is the **pure visual intuition**:

- Instead of throwing away your history, remember your **last 5 to 15 wobbly steps** and how wrong each step was (its error arrow).
- When SCF wobbles around the answer, those error arrows point in **opposing directions**!
- DIIS asks: *"What weighted blend of my recent guesses makes their error arrows **cancel out to zero**?"* — and leaps straight to the bullseye!

---

## Visual: DIIS Polygon Intuition (Zero Proofs!)

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrDiisRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#8C1515"/></marker>
    <marker id="arrDiisGold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#B8860B"/></marker>
  </defs>
  <rect x="10" y="8" width="496" height="234" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="1.8"/>
  <text x="258" y="30" font-size="13" font-weight="700" fill="#005A64" text-anchor="middle">DIIS Looks at Your Last Wobbly Steps Together</text>
  <polyline points="423.0,128.0 422.6,133.8 421.5,139.5 419.5,145.2 416.9,150.8 413.4,156.3 409.3,161.7 404.5,166.9 398.9,171.9 392.8,176.7 386.0,181.2 378.6,185.5 370.6,189.5 362.2,193.1 353.3,196.5 343.9,199.5 334.2,202.1 324.1,204.4 313.8,206.3 303.3,207.9 292.5,209.0 281.7,209.7 270.7,210.0 259.8,209.9 248.9,209.4 238.1,208.5 227.4,207.1 217.0,205.4 206.8,203.3 196.9,200.9 187.4,198.0 178.2,194.8 169.5,191.3 161.3,187.5 153.7,183.4 146.6,179.0 140.1,174.3 134.2,169.4 129.0,164.3 124.5,159.0 120.8,153.6 117.7,148.1 115.4,142.4 113.9,136.7 113.1,130.9 113.1,125.1 113.9,119.3 115.4,113.6 117.7,107.9 120.8,102.4 124.5,97.0 129.0,91.7 134.2,86.6 140.1,81.7 146.6,77.0 153.7,72.6 161.3,68.5 169.5,64.7 178.2,61.2 187.4,58.0 196.9,55.1 206.8,52.7 217.0,50.6 227.4,48.9 238.1,47.5 248.9,46.6 259.8,46.1 270.7,46.0 281.7,46.3 292.5,47.0 303.3,48.1 313.8,49.7 324.1,51.6 334.2,53.9 343.9,56.5 353.3,59.5 362.2,62.9 370.6,66.5 378.6,70.5 386.0,74.8 392.8,79.3 398.9,84.1 404.5,89.1 409.3,94.3 413.4,99.7 416.9,105.2 419.5,110.8 421.5,116.5 422.6,122.2 423.0,128.0" fill="none" stroke="#006B76" stroke-width="1.2" stroke-dasharray="4,4" opacity="0.35"/>
  <polyline points="373.0,128.0 372.7,132.0 372.0,135.9 370.7,139.8 368.8,143.6 366.5,147.4 363.7,151.0 360.4,154.6 356.7,158.0 352.5,161.2 347.9,164.3 342.9,167.2 337.5,170.0 331.8,172.5 325.8,174.8 319.4,176.8 312.8,178.6 306.0,180.2 299.0,181.5 291.9,182.5 284.6,183.3 277.3,183.8 269.9,184.0 262.4,183.9 255.1,183.6 247.7,182.9 240.5,182.0 233.4,180.9 226.5,179.4 219.8,177.8 213.4,175.8 207.2,173.7 201.3,171.2 195.7,168.6 190.6,165.8 185.7,162.8 181.3,159.6 177.4,156.3 173.9,152.8 170.8,149.2 168.3,145.5 166.2,141.7 164.6,137.8 163.6,133.9 163.1,130.0 163.1,126.0 163.6,122.1 164.6,118.2 166.2,114.3 168.3,110.5 170.8,106.8 173.9,103.2 177.4,99.7 181.3,96.4 185.7,93.2 190.6,90.2 195.7,87.4 201.3,84.8 207.2,82.3 213.4,80.2 219.8,78.2 226.5,76.6 233.4,75.1 240.5,74.0 247.7,73.1 255.1,72.4 262.4,72.1 269.9,72.0 277.3,72.2 284.6,72.7 291.9,73.5 299.0,74.5 306.0,75.8 312.8,77.4 319.4,79.2 325.8,81.2 331.8,83.5 337.5,86.0 342.9,88.8 347.9,91.7 352.5,94.8 356.7,98.0 360.4,101.4 363.7,105.0 366.5,108.6 368.8,112.4 370.7,116.2 372.0,120.1 372.7,124.0 373.0,128.0" fill="none" stroke="#006B76" stroke-width="1.2" stroke-dasharray="4,4" opacity="0.45"/>
  <polyline points="324.0,128.0 323.9,130.1 323.4,132.2 322.7,134.3 321.8,136.4 320.5,138.4 319.1,140.3 317.3,142.2 315.3,144.1 313.1,145.8 310.6,147.5 307.9,149.0 305.1,150.5 302.0,151.8 298.8,153.1 295.4,154.2 291.9,155.1 288.3,156.0 284.6,156.7 280.7,157.2 276.9,157.6 272.9,157.9 269.0,158.0 265.0,158.0 261.1,157.8 257.2,157.4 253.3,157.0 249.6,156.3 245.9,155.6 242.3,154.7 238.9,153.6 235.6,152.5 232.4,151.2 229.5,149.8 226.7,148.3 224.1,146.6 221.8,144.9 219.7,143.2 217.8,141.3 216.2,139.4 214.8,137.4 213.7,135.3 212.9,133.3 212.3,131.2 212.0,129.1 212.0,126.9 212.3,124.8 212.9,122.7 213.7,120.7 214.8,118.6 216.2,116.6 217.8,114.7 219.7,112.8 221.8,111.1 224.1,109.4 226.7,107.7 229.5,106.2 232.4,104.8 235.6,103.5 238.9,102.4 242.3,101.3 245.9,100.4 249.6,99.7 253.3,99.0 257.2,98.6 261.1,98.2 265.0,98.0 269.0,98.0 272.9,98.1 276.9,98.4 280.7,98.8 284.6,99.3 288.3,100.0 291.9,100.9 295.4,101.8 298.8,102.9 302.0,104.2 305.1,105.5 307.9,107.0 310.6,108.5 313.1,110.2 315.3,111.9 317.3,113.8 319.1,115.7 320.5,117.6 321.8,119.6 322.7,121.7 323.4,123.8 323.9,125.9 324.0,128.0" fill="none" stroke="#006B76" stroke-width="1.2" stroke-dasharray="4,4" opacity="0.55"/>
  <polygon points="114.0,168.0 264.0,56.0 416.0,164.0" fill="#B8860B" opacity="0.13" stroke="#B8860B" stroke-width="1.8" stroke-dasharray="5,4"/>
  <line x1="114.0" y1="168.0" x2="164" y2="155" stroke="#8C1515" stroke-width="2.2" marker-end="url(#arrDiisRed)"/>
  <text x="142" y="146" font-size="11.5" font-weight="700" fill="#8C1515">e₁</text>
  <line x1="264.0" y1="56.0" x2="266" y2="94" stroke="#8C1515" stroke-width="2.2" marker-end="url(#arrDiisRed)"/>
  <text x="282" y="82" font-size="11.5" font-weight="700" fill="#8C1515">e₂</text>
  <line x1="416.0" y1="164.0" x2="366" y2="152" stroke="#8C1515" stroke-width="2.2" marker-end="url(#arrDiisRed)"/>
  <text x="386" y="142" font-size="11.5" font-weight="700" fill="#8C1515">e₃</text>
  <circle cx="114.0" cy="168.0" r="6.5" fill="#005A64"/>
  <text x="90" y="192" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">Step 1 (ρ₁)</text>
  <circle cx="264.0" cy="56.0" r="6.5" fill="#005A64"/>
  <text x="320" y="56" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">Step 2 (ρ₂)</text>
  <circle cx="416.0" cy="164.0" r="6.5" fill="#005A64"/>
  <text x="424" y="192" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">Step 3 (ρ₃)</text>
  <circle cx="268.0" cy="128.0" r="10" fill="#FDF9EE" stroke="#B8860B" stroke-width="2.6"/>
  <circle cx="268.0" cy="128.0" r="4.5" fill="#B8860B"/>
  <text x="268.0" y="155.0" font-size="12" font-weight="700" fill="#B8860B" text-anchor="middle">DIIS Jump (ρ*)</text>
  <text x="258" y="232" font-size="11" fill="#5B6B6D" text-anchor="middle">Errors point in opposing directions → their weighted blend cancels out!</text>
  <rect x="522" y="8" width="288" height="234" rx="10" fill="#FDF9EE" stroke="#B8860B" stroke-width="1.8"/>
  <text x="666" y="34" font-size="13.5" font-weight="700" fill="#B8860B" text-anchor="middle">How DIIS Works (Zero Proofs!)</text>
  <text x="540" y="68" font-size="12" font-weight="700" fill="#005A64">1. Keep a short memory</text>
  <text x="540" y="86" font-size="11.2" fill="#2E2D29">Save the last 5–15 guesses and</text>
  <text x="540" y="102" font-size="11.2" fill="#2E2D29">their error arrows (e₁, e₂, e₃...).</text>
  <text x="540" y="134" font-size="12" font-weight="700" fill="#005A64">2. Cancel the wobble</text>
  <text x="540" y="152" font-size="11.2" fill="#2E2D29">Pick blend weights (c₁ + c₂ + c₃ = 1)</text>
  <text x="540" y="168" font-size="11.2" fill="#2E2D29">that make c₁e₁ + c₂e₂ + c₃e₃ ≈ 0.</text>
  <text x="540" y="200" font-size="12" font-weight="700" fill="#B8860B">3. Jump straight to the center!</text>
  <text x="540" y="218" font-size="11.2" fill="#2E2D29">Use c₁ρ₁ + c₂ρ₂ + c₃ρ₃ as next guess!</text>
</svg>

---

## Trick 3 — Level Shifting & Electronic Smearing

When a **tiny HOMO–LUMO gap** makes orbitals trade places even with DIIS, quantum chemists pull out two surgical tools:

<div class="columns">
<div>

### Level Shifting
- Temporarily **push all empty (virtual) orbitals upward** in energy by a small shift (e.g., $+0.3\text{ Eh}$).
- Widens the artificial gap so occupied and empty orbitals **stop swapping seats**!
- The shift vanishes automatically once converged — leaving the exact physical answer untouched!

</div>
<div>

### Electronic Smearing
- Instead of a harsh **2-or-0 cliff** at the HOMO–LUMO border, imagine warming the electrons gently (Fermi–Dirac curve).
- Near-degenerate orbitals smoothly share **fractional occupations** (e.g., $1.1$ and $0.9$ electrons instead of abruptly flipping $2 \leftrightarrow 0$).
- Standard lifesaver for metals & open-shell transition metals!

</div>
</div>

---

## Quick Check #2 (Pause & Think)

<div class="gold">

**Question:** You are running a DFT calculation on an **iron–porphyrin (Heme)** active site. With default settings, the SCF energy bounces wildly up and down by $0.05\text{ Eh}$ every iteration and never converges.

Name **two** practical knobs you could turn to calm the dance down!

</div>

**Think for 10 seconds!**

- **Knob 1 — Stronger damping** (lower linear mixing $\alpha$, e.g., $0.2$) during the early steps before turning DIIS on.
- **Knob 2 — Level shifting** (pushing virtual $d$ orbitals up temporarily) or **electronic smearing** to stop near-degenerate iron $d$ orbitals from flip-flopping!

---

<!-- _class: part -->

# Part 4
## Reading Real SCF Logs & Live Python Lab

*How to read a real quantum chemistry output file like a seasoned pro!*

---

## Reading a Real SCF Convergence Log Like a Pro

Every DFT code prints an iteration table like this (modeled directly on LIO's `00_agua` water log):

| `Iter` | `E_tot (Eh)` | `dE (Eh)` | `dP (RMS density)` | What's Happening? |
|---:|---:|---:|---:|---|
| 1 | `-75.412800` | — | `2.8e-01` | Initial guess (`SAD` / `H_core`) |
| 2 | `-76.021450` | `-6.1e-01` | `9.4e-02` | Huge initial energy drop |
| 4 | `-76.065910` | `-8.3e-03` | `1.5e-02` | **DIIS kicks in!** Error plunges |
| 7 | `-76.066848` | `-4.2e-05` | `8.1e-04` | Approaching self-consistency |
| 10 | `-76.066854` | `-3.1e-07` | `4.6e-06` | **Converged!** ($\lvert\Delta E\rvert < 10^{-6}$, `dP` tiny) |

> **The 4 vital columns:** `Iter` (cycle #), `E_tot` (total energy in Hartree), `dE` (energy change from last step), and `dP` (how much the electron cloud $\rho$ still moved!).

---

## Visual: Spotting Healthy vs. Sick SCF Logs

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="8" y="6" width="804" height="238" rx="10" fill="#FFFFFF" stroke="#D5E6E8" stroke-width="1.5"/>
  <line x1="74" y1="208" x2="562" y2="208" stroke="#2E2D29" stroke-width="1.5"/>
  <line x1="74" y1="30" x2="74" y2="208" stroke="#2E2D29" stroke-width="1.5"/>
  <line x1="74" y1="149.3" x2="562" y2="149.3" stroke="#005A64" stroke-width="1.6" stroke-dasharray="6,4"/>
  <text x="556" y="142.3" font-size="11" font-weight="700" fill="#005A64" text-anchor="end">Target threshold: |ΔE| &lt; 10⁻⁶ Eh</text>
  <line x1="74.0" y1="208" x2="74.0" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="74.0" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">1</text>
  <line x1="158.2" y1="208" x2="158.2" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="158.2" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">5</text>
  <line x1="263.4" y1="208" x2="263.4" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="263.4" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">10</text>
  <line x1="368.6" y1="208" x2="368.6" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="368.6" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">15</text>
  <line x1="473.8" y1="208" x2="473.8" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="473.8" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">20</text>
  <line x1="558.0" y1="208" x2="558.0" y2="213" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="558.0" y="226" font-size="11" fill="#5B6B6D" text-anchor="middle">24</text>
  <line x1="69" y1="32.0" x2="74" y2="32.0" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="64" y="36.0" font-size="11" fill="#5B6B6D" text-anchor="end">10⁰</text>
  <line x1="69" y1="90.7" x2="74" y2="90.7" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="64" y="94.7" font-size="11" fill="#5B6B6D" text-anchor="end">10⁻³</text>
  <line x1="69" y1="149.3" x2="74" y2="149.3" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="64" y="153.3" font-size="11" fill="#5B6B6D" text-anchor="end">10⁻⁶</text>
  <line x1="69" y1="208.0" x2="74" y2="208.0" stroke="#2E2D29" stroke-width="1.2"/>
  <text x="64" y="212.0" font-size="11" fill="#5B6B6D" text-anchor="end">10⁻⁹</text>
  <text x="318" y="241" font-size="11.5" font-weight="600" fill="#2E2D29" text-anchor="middle">SCF Iteration</text>
  <text x="22" y="120" font-size="11.5" font-weight="600" fill="#2E2D29" text-anchor="middle" transform="rotate(-90 22 120)">Energy Change |ΔE| (Eh)</text>
  <polyline points="74.0,41.8 95.0,53.5 116.1,63.3 137.1,69.2 158.2,59.4 179.2,71.1 200.3,57.4 221.3,69.2 242.3,59.4 263.4,71.1 284.4,57.4 305.5,69.2 326.5,59.4 347.6,71.1 368.6,57.4 389.7,69.2 410.7,59.4 431.7,71.1 452.8,57.4 473.8,69.2 494.9,59.4 515.9,71.1 537.0,57.4 558.0,69.2" fill="none" stroke="#8C1515" stroke-width="2.2"/>
  <polyline points="74.0,39.8 95.0,45.1 116.1,50.4 137.1,55.7 158.2,60.9 179.2,66.2 200.3,71.5 221.3,76.8 242.3,82.1 263.4,87.3 284.4,92.6 305.5,97.9 326.5,103.2 347.6,108.5 368.6,113.7 389.7,119.0 410.7,124.3 431.7,129.6 452.8,134.9 473.8,140.1 494.9,145.4 515.9,150.7 537.0,156.0 558.0,161.3" fill="none" stroke="#B8860B" stroke-width="2.4" stroke-dasharray="6,3"/>
  <polyline points="74.0,41.8 95.0,51.6 116.1,61.3 137.1,73.1 158.2,86.8 179.2,100.4 200.3,118.0 221.3,135.6 242.3,153.2 263.4,172.8 284.4,190.4 305.5,202.1" fill="none" stroke="#005A64" stroke-width="3.0"/>
  <circle cx="242.3" cy="153.2" r="5" fill="#005A64"/>
  <text x="252.3" y="171.2" font-size="11" font-weight="700" fill="#005A64">Converged (iter 9)!</text>
  <rect x="576" y="26" width="224" height="184" rx="8" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.4"/>
  <text x="688" y="48" font-size="12.5" font-weight="700" fill="#005A64" text-anchor="middle">Log Diagnosis</text>
  <line x1="590" y1="74" x2="622" y2="74" stroke="#005A64" stroke-width="3.0"/>
  <text x="630" y="78" font-size="11.5" font-weight="700" fill="#005A64">Healthy DIIS</text>
  <text x="630" y="93" font-size="10.5" fill="#5B6B6D">Plummets past 10⁻⁶!</text>
  <line x1="590" y1="122" x2="622" y2="122" stroke="#B8860B" stroke-width="2.4" stroke-dasharray="6,3"/>
  <text x="630" y="126" font-size="11.5" font-weight="700" fill="#B8860B">Damping Only</text>
  <text x="630" y="141" font-size="10.5" fill="#5B6B6D">Safe crawl (~22 iters)</text>
  <line x1="590" y1="170" x2="622" y2="170" stroke="#8C1515" stroke-width="2.2"/>
  <text x="630" y="174" font-size="11.5" font-weight="700" fill="#8C1515">Sloshing / Stuck</text>
  <text x="630" y="189" font-size="10.5" fill="#5B6B6D">Turn on damping/shift!</text>
</svg>

---

## Convergence Thresholds & One Golden Rule

How tight does "converged" need to be? It depends on what you want to compute next:

| Goal | Typical $\lvert\Delta E\rvert$ Threshold | Typical `dP` Threshold | Why? |
|---|---|---|---|
| **Quick screening** | `1e-5 Eh` (~0.006 kcal/mol) | `1e-4` | Rough energy check only |
| **Standard single-point** | **`1e-6 Eh`** | **`1e-5`** | Reliable reaction energies & charges |
| **Forces / MD / Frequencies** | **`1e-8 Eh`** | **`1e-6` to `1e-7`** | Sloppy density creates noisy forces & energy drift! |

<div class="warn">

**Golden Rule:** Always check for `"SCF CONVERGED"` at the bottom of your log! **Never** trust energies, charges, or forces from a job that hit `maxiter` without converging!

</div>

---

## Mini Python Lab: Taming a 1D SCF Oscillation!

```python
import numpy as np

# Toy 1D SCF map: electron charge q repels itself! True answer: q* = 0.5
def scf_map(q):
    return 1.0 / (1.0 + np.exp(8.5 * (q - 0.5)))

for name, alpha in [("Naive (alpha=1.0)", 1.0), ("Damped (alpha=0.4)", 0.4)]:
    q = 0.15  # initial guess
    print(f"\n{name}:")
    for it in range(1, 13):
        q_new = scf_map(q)
        dq = abs(q_new - q)
        q = (1 - alpha) * q + alpha * q_new
        if it in (1, 2, 3, 6, 10, 12):
            print(f"  iter {it:2d}: q = {q:.6f}, |dq| = {dq:.2e}")
```

**Verified Output:**
```text
Naive (alpha=1.0):                         Damped (alpha=0.4):
  iter  1: q = 0.951432, |dq| = 8.01e-01     iter  1: q = 0.470573, |dq| = 8.01e-01
  iter  2: q = 0.021100, |dq| = 9.30e-01     iter  2: q = 0.507227, |dq| = 9.16e-02
  iter  3: q = 0.983220, |dq| = 9.62e-01     iter  3: q = 0.498195, |dq| = 2.26e-02
  iter  6: q = 0.016094, |dq| = 9.68e-01     iter  6: q = 0.500028, |dq| = 3.52e-04
  iter 10: q = 0.016092, |dq| = 9.68e-01     iter 10: q = 0.500000, |dq| = 1.38e-06
  iter 12: q = 0.016092, |dq| = 9.68e-01     iter 12: q = 0.500000, |dq| = 8.61e-08
```

---

## Quick Check #3 (Pause & Think)

<div class="gold">

**Question:** You check an SCF log and see `dE = 1.2e-7 Eh` (super tiny!), **but** `dP = 3.5e-2` (the electron cloud is still shifting hugely!).

Is this calculation truly converged? Why do DFT codes check **both** `dE` and `dP`?

</div>

**Think for 10 seconds!**

- **No — not converged!** Because energy sits at a flat bowl bottom (variational minimum), a *noticeable* error in the electron density $\rho$ can produce a deceptively *tiny* error in $E$!
- Even if $E$ looks steady, **forces, dipole moments, and partial charges** depend directly on $\rho$ — so requiring small `dP` guarantees the electron cloud itself has truly stopped moving!

---

## Key Takeaways & Your Practical QM Toolkit

Together, **Class 09** and **Class 10** demystified the engine room of every modern DFT & LIO run:

1. **Self-Consistency:** Electrons and their electric field must agree (`ρ_in = ρ_out`), found iteratively via the 6-step SCF cycle.
2. **Good Guesses Save Time:** `SAD` starts near the answer; previous-step restarts make MD fly in ~4 iterations.
3. **Taming Sloshing:** Tiny HOMO–LUMO gaps trigger oscillations — cure them with **damping**, **DIIS** (error cancellation), **level shifting**, or **smearing**.
4. **Always Audit the Log:** Check *both* `dE` and `dP` before trusting energies or forces!

> **Ready to peek under the hood?** Whenever you want the exact linear algebra behind Gaussian integrals, Pulay DIIS KKT matrices, and GPU grids, `classes/intro/` (Lectures 02–07) awaits!
