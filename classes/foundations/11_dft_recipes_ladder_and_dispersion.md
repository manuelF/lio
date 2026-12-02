---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 11: DFT Recipes, Jacob's Ladder & Dispersion"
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

# Class 11
## Choosing a DFT Recipe: Jacob's Ladder, Pitfalls & Dispersion Glue

**Foundations of Molecular Modeling** · Part III: Practical Quantum Chemistry

*Why 200+ Functionals Exist, Two Famous Blind Spots & How DFT-D3 Rescues Biomolecules*

---

## Today's Big Questions

Open any quantum chemistry program and you will face a giant menu of cryptic acronyms: **LDA, PBE, BLYP, SCAN, B3LYP, PBE0, $\omega$B97X-D...**

Today we turn that alphabet soup into crystal-clear intuition:

1. **Why are there 200+ DFT "functionals"** instead of just one?
2. **How does Jacob's Ladder organize them** from fast to ultra-accurate?
3. **What are DFT's two famous blind spots** — and when do they bite?
4. **How does DFT-D3 ("molecular Velcro")** fix non-covalent sticking at almost zero cost?

> **Math promise:** No functional derivatives or messy enhancement formulas — pure chemical intuition and practical recipes!

---

<!-- _class: part -->

# Part 1
## Why Are There 200+ DFT Functionals?

*One unknown universal recipe — and a clever ladder to climb toward it*

---

## The Missing Ingredient: Exchange–Correlation ($E_{\text{xc}}$)

Remember our Nobel-winning DFT shortcut from Class 07: we know exact formulas for almost every piece of the energy **except one** — the **Exchange–Correlation** term, $E_{\text{xc}}[\rho]$.

- **Nature has an exact universal recipe** that turns any 3D electron cloud $\rho(\mathbf{r})$ into the exact quantum energy.
- **The catch:** Nobody has ever written down its closed-form equation — it is the "secret sauce" of the quantum world!
- **The response:** Over 50 years, physicists and chemists designed **200+ clever physical approximations** ("functionals"), each balancing speed and accuracy in a different way.

> **Kitchen analogy:** Every chef wants the exact flavor of a mystery dish — some build a 5-minute everyday recipe, others spend hours simmering a gourmet version.

---

## Why No Single Recipe Wins Everything

If a newer functional is more accurate, why don't we delete all the older ones?

<div class="columns">
<div>

### Fast Everyday Recipes
- Look only at **local** properties of the electron cloud $\rho(\mathbf{r})$.
- Run **5–20× faster** per SCF step!
- Essential when you need **100,000 MD steps** inside a huge QM/MM enzyme simulation.

</div>
<div>

### Heavyweight Gourmet Recipes
- Mix in expensive **non-local** orbital physics.
- Nail tricky **reaction barriers** and **electronic gaps**.
- Too slow for long MD, but ideal for final single-point energies!

</div>
</div>

<div class="gold">

**Good news:** You don't need to memorize 200 names — **95% of real-world chemistry** uses just 4 rungs of one famous ladder!

</div>

---

## John Perdew's Jacob's Ladder (Earth to "Chemical Heaven")

Physicist John Perdew organized DFT recipes as a ladder climbing from the simple Hartree world up toward exact **"Chemical Heaven"**:

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrUpT" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#005A64"/>
    </marker>
    <marker id="arrUpR" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#8C1515"/>
    </marker>
  </defs>
  <ellipse cx="410" cy="24" rx="195" ry="17" fill="#FDF9EE" stroke="#B8860B" stroke-width="2" stroke-dasharray="6,3"/>
  <text x="410" y="29" font-size="13.5" font-weight="700" fill="#B8860B" text-anchor="middle">Chemical Heaven (Exact Universal E_xc)</text>
  <line x1="215" y1="44" x2="215" y2="232" stroke="#005A64" stroke-width="5"/>
  <line x1="605" y1="44" x2="605" y2="232" stroke="#005A64" stroke-width="5"/>
  <rect x="225" y="54" width="370" height="36" rx="7" fill="#FDF4F4" stroke="#8C1515" stroke-width="2"/>
  <text x="410" y="70" font-size="13" font-weight="700" fill="#8C1515" text-anchor="middle">Rung 4: Hybrids (B3LYP, PBE0, ωB97X-D)</text>
  <text x="410" y="85" font-size="11" fill="#2E2D29" text-anchor="middle">Mixes 20–25% exact Hartree–Fock exchange</text>
  <rect x="225" y="100" width="370" height="36" rx="7" fill="#F4F9F9" stroke="#006B76" stroke-width="1.8"/>
  <text x="410" y="116" font-size="13" font-weight="700" fill="#006B76" text-anchor="middle">Rung 3: meta-GGA (SCAN, TPSS, M06-L)</text>
  <text x="410" y="131" font-size="11" fill="#2E2D29" text-anchor="middle">Adds local curvature / kinetic energy density</text>
  <rect x="225" y="146" width="370" height="38" rx="7" fill="#FDF9EE" stroke="#B8860B" stroke-width="2.6"/>
  <text x="410" y="163" font-size="13" font-weight="700" fill="#005A64" text-anchor="middle">Rung 2: GGA (PBE, BLYP)  ★ LIO Speed Champion</text>
  <text x="410" y="178" font-size="11" fill="#2E2D29" text-anchor="middle">Looks at cloud density ρ AND its slope |∇ρ|</text>
  <rect x="225" y="194" width="370" height="34" rx="7" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="2"/>
  <text x="410" y="210" font-size="13" font-weight="700" fill="#2E2D29" text-anchor="middle">Rung 1: LDA (SVWN) — "Uniform Fog"</text>
  <text x="410" y="224" font-size="11" fill="#5B6B6D" text-anchor="middle">Looks ONLY at local density ρ(r)</text>
  <line x1="92" y1="224" x2="92" y2="54" stroke="#005A64" stroke-width="3" marker-end="url(#arrUpT)"/>
  <text x="92" y="242" font-size="12" font-weight="700" fill="#005A64" text-anchor="middle">Better Physics</text>
  <text x="46" y="142" font-size="11.5" font-weight="600" fill="#005A64" text-anchor="middle" transform="rotate(-90 46 142)">Accuracy ↑</text>
  <line x1="728" y1="224" x2="728" y2="54" stroke="#8C1515" stroke-width="3" marker-end="url(#arrUpR)"/>
  <text x="728" y="242" font-size="12" font-weight="700" fill="#8C1515" text-anchor="middle">Higher Cost</text>
  <text x="774" y="142" font-size="11.5" font-weight="600" fill="#8C1515" text-anchor="middle" transform="rotate(-90 774 142)">Time / Step ↑</text>
</svg>

---

## Rung 1: LDA — The "Uniform Fog" Approximation

**Local Density Approximation (LDA)** is the simplest possible recipe: at each 3D grid point, it asks only **"how thick is the electron cloud $\rho(\mathbf{r})$ right here?"**

- **Where it shines:** Exact for an infinite, perfectly uniform sea of electrons — so it works surprisingly well for simple bulk **metals**.
- **Where it struggles:** Real molecules are *not* uniform fog — density spikes sharply at nuclei and fades between atoms!
- **Classic symptom:** LDA systematically **overbinds** molecules — bond lengths come out slightly too short, and bond energies too strong (often by **20–40 kcal/mol**!).

> **Verdict:** Historic foundation and great physics lesson, but rarely used for modern organic or biomolecular reactions.

---

## Rung 2: GGA — Checking the Slope (`PBE`, `BLYP`)

**Generalized Gradient Approximation (GGA)** takes one huge leap upward: at every grid point it inspects **both** the density $\rho(\mathbf{r})$ **and how fast the cloud is changing** (its slope $\lvert\nabla\rho(\mathbf{r})\rvert$).

- **Huge accuracy jump:** Cuts LDA's overbinding errors by **3–5×**, giving reliable molecular geometries and hydrogen bonds!
- **Blazingly fast on GPUs:** Purely local on the 3D dot-grid — no expensive orbital-pair exchange loops!
- **LIO's speed champion:** In LIO (`iexch = 9`), **PBE** is the daily workhorse for **QM/MM Molecular Dynamics** and real-time TD-DFT!

> **Mental image:** LDA checks only your altitude; GGA checks your altitude *and* whether you are standing on a flat plain or a steep cliff!

---

## Rung 3: meta-GGA — Checking the Curvature (`SCAN`, `TPSS`)

**meta-GGA** functionals add a third local ingredient: the **local kinetic energy density** (intuitively, how tightly curved or "wiggly" the orbitals are at that point).

- **What it unlocks:** Tells the functional the difference between a **single covalent bond**, a **lone pair**, and **empty space** between molecules!
- **Famous stars:** **TPSS** (gentle, smooth) and **SCAN** (obeys all 17 known exact constraints — strong for hydrogen-bonded water and solids!).
- **The trade-off:** Slightly costlier than GGA and needs a **finer 3D dot-grid** because curvature wiggles more rapidly in space.

---

## Rung 4: Hybrids — Mixing Exact Exchange (`B3LYP`, `PBE0`)

**Hybrid functionals** step beyond purely local grid recipes by mixing in **20–25% exact Hartree–Fock exchange** directly from the occupied orbitals.

- **Why chemists love them:** Dramatically improves **reaction barriers**, **thermochemistry**, and **HOMO–LUMO gaps**!
- **Most famous names in chemistry:**
  - **B3LYP** (20% exact exchange): the most cited DFT recipe in history for organic molecules.
  - **PBE0** (25% exact exchange): a clean, parameter-free hybrid cousin of PBE.
  - **$\omega$B97X-D**: a modern "range-separated" hybrid with built-in dispersion!
- **The cost catch:** Computing exact exchange scales much more steeply — typically **5–20× slower** than pure GGA in QM/MM MD!

---

## At a Glance: The Four Main Rungs of Jacob's Ladder

| Rung | Family | Sees at Each Point | Famous Examples | Speed | Best Everyday Use |
|---|---|---|---|---|---|
| **1** | **LDA** | $\rho$ | SVWN | Fastest | Simple metals, teaching |
| **2** | **GGA** | $\rho$, $\lvert\nabla\rho\rvert$ | **PBE**, BLYP | Very fast | Geometries, **LIO QM/MM MD** |
| **3** | **meta-GGA** | $\rho$, $\lvert\nabla\rho\rvert$, curvature | **SCAN**, TPSS | Fast–Med | Water, H-bonds, solids |
| **4** | **Hybrid** | GGA + 20–25% HF | **B3LYP**, PBE0, $\omega$B97X-D | Slow (5–20×) | Reaction barriers, gaps, single points |

> **Remember:** Climbing the ladder usually improves accuracy — *but* even Rung 4 still needs one extra trick for van der Waals glue!

---

## Quick Check #1 (Pause & Think)

<div class="gold">

**Question:** You want to run a **50,000-step QM/MM Molecular Dynamics** trajectory of an enzyme active site in LIO (about 60 QM atoms + 15,000 MM water atoms). Why do computational chemists usually pick **PBE (Rung 2 GGA)** for the MD run instead of **B3LYP (Rung 4 Hybrid)**?

</div>

**Think for 10 seconds!**

- Every single MD timestep ($1\text{ fs}$) requires a full SCF calculation — 50,000 steps means **50,000 SCF runs!**
- **PBE** uses purely local 3D grid operations that fly on GPUs (like LIO's `g2g/` kernels), while **B3LYP**'s exact-exchange step would turn a **1-day** trajectory into a **2-week** wait — for nearly identical geometries!

---

<!-- _class: part -->

# Part 2
## Two Famous DFT Blind Spots

*Even great approximations have predictable quirks — learn to spot them in seconds!*

---

## Blind Spot #1: Self-Interaction Error (SIE)

In the real universe, **an electron never repels itself!** In exact quantum mechanics, the spurious self-repulsion inside the cloud energy $E_{\text{J}}$ is canceled **100% exactly** by exchange.

- In **approximate** LDA and GGA functionals, that cancellation is **incomplete**!
- **Plain-English picture:** An electron accidentally feels a tiny ghost of its *own* electrostatic repulsion — like hearing an annoying echo of your own voice!
- **How the electron reacts:** To escape its own fake repulsion, the electron **smears itself out too widely** across neighboring atoms (*delocalization error*).

<div class="warn">

**Three classic symptoms of SIE in pure GGA:**
1. **Reaction barriers come out too low** (stretched bonds in a Transition State are artificially over-stabilized!).
2. **HOMO–LUMO band gaps come out too small** (occupied orbitals get pushed upward!).
3. **Excess charges spread too thinly** across distant molecules (e.g., stretched $\text{H}_2^+$).

</div>

---

## Seeing Self-Interaction Error on a Reaction & Orbital Gap

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrSIE" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#B8860B"/>
    </marker>
  </defs>
  <rect x="14" y="10" width="388" height="230" rx="10" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.8"/>
  <text x="208" y="34" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">1. Underestimated Reaction Barrier</text>
  <line x1="52" y1="214" x2="386" y2="214" stroke="#2E2D29" stroke-width="1.5"/>
  <line x1="52" y1="48" x2="52" y2="214" stroke="#2E2D29" stroke-width="1.5"/>
  <text x="34" y="132" font-size="11.5" fill="#2E2D29" text-anchor="middle" transform="rotate(-90 34 132)">Energy</text>
  <text x="219" y="232" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Reaction Progress (Reactant → TS → Product)</text>
  <polyline points="60.0,171.2 66.5,172.0 73.1,172.7 79.6,173.4 86.1,174.0 92.7,174.6 99.2,174.9 105.7,175.1 112.2,174.9 118.8,174.2 125.3,172.9 131.8,170.6 138.4,167.3 144.9,162.6 151.4,156.4 158.0,148.7 164.5,139.4 171.0,128.7 177.6,117.0 184.1,105.0 190.6,93.2 197.1,82.6 203.7,73.9 210.2,67.8 216.7,65.1 223.3,65.8 229.8,70.1 236.3,77.7 242.9,87.9 249.4,100.1 255.9,113.4 262.4,127.0 269.0,140.2 275.5,152.4 282.0,163.2 288.6,172.5 295.1,180.2 301.6,186.4 308.2,191.3 314.7,195.1 321.2,197.9 327.8,200.2 334.3,201.9 340.8,203.3 347.3,204.4 353.9,205.4 360.4,206.3 366.9,207.1 373.5,207.9 380.0,208.7" fill="none" stroke="#005A64" stroke-width="3"/>
  <polyline points="60.0,171.2 66.5,171.9 73.1,172.6 79.6,173.2 86.1,173.7 92.7,174.2 99.2,174.4 105.7,174.5 112.2,174.2 118.8,173.6 125.3,172.5 131.8,170.8 138.4,168.5 144.9,165.4 151.4,161.6 158.0,157.1 164.5,152.0 171.0,146.4 177.6,140.5 184.1,134.6 190.6,129.2 197.1,124.4 203.7,120.6 210.2,118.2 216.7,117.3 223.3,118.1 229.8,120.5 236.3,124.5 242.9,129.7 249.4,136.0 255.9,143.1 262.4,150.4 269.0,157.9 275.5,165.0 282.0,171.7 288.6,177.7 295.1,183.0 301.6,187.6 308.2,191.5 314.7,194.7 321.2,197.3 327.8,199.5 334.3,201.3 340.8,202.8 347.3,204.0 353.9,205.1 360.4,206.1 366.9,207.0 373.5,207.9 380.0,208.7" fill="none" stroke="#8C1515" stroke-width="2.6" stroke-dasharray="7,4"/>
  <text x="116" y="64" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">True / Hybrid</text>
  <text x="320" y="138" font-size="11.5" font-weight="700" fill="#8C1515" text-anchor="middle">Pure GGA (SIE)</text>
  <line x1="219" y1="71" x2="219" y2="112" stroke="#B8860B" stroke-width="2.2" marker-start="url(#arrSIE)" marker-end="url(#arrSIE)"/>
  <text x="304" y="94" font-size="11" font-weight="700" fill="#B8860B" text-anchor="middle">Barrier too low!</text>
  <rect x="418" y="10" width="388" height="230" rx="10" fill="#FDF9EE" stroke="#D5E6E8" stroke-width="1.8"/>
  <text x="612" y="34" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">2. Shrunken HOMO–LUMO Gap</text>
  <text x="515" y="60" font-size="12" font-weight="700" fill="#005A64" text-anchor="middle">Exact / Hybrid</text>
  <line x1="468" y1="84" x2="562" y2="84" stroke="#B8860B" stroke-width="4"/>
  <text x="515" y="77" font-size="11" font-weight="700" fill="#B8860B" text-anchor="middle">LUMO (empty)</text>
  <line x1="468" y1="186" x2="562" y2="186" stroke="#005A64" stroke-width="4"/>
  <text x="515" y="204" font-size="11" font-weight="700" fill="#005A64" text-anchor="middle">HOMO (filled)</text>
  <line x1="515" y1="92" x2="515" y2="178" stroke="#005A64" stroke-width="2" stroke-dasharray="4,3"/>
  <text x="515" y="140" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">Wide Gap</text>
  <text x="708" y="60" font-size="12" font-weight="700" fill="#8C1515" text-anchor="middle">Pure GGA (SIE)</text>
  <line x1="661" y1="92" x2="755" y2="92" stroke="#B8860B" stroke-width="4"/>
  <text x="708" y="85" font-size="11" font-weight="700" fill="#B8860B" text-anchor="middle">LUMO</text>
  <line x1="661" y1="142" x2="755" y2="142" stroke="#8C1515" stroke-width="4"/>
  <text x="708" y="160" font-size="11" font-weight="700" fill="#8C1515" text-anchor="middle">HOMO pushed up!</text>
  <line x1="708" y1="98" x2="708" y2="136" stroke="#8C1515" stroke-width="2" stroke-dasharray="4,3"/>
  <text x="708" y="122" font-size="11.5" font-weight="700" fill="#8C1515" text-anchor="middle">Too Small</text>
  <text x="612" y="226" font-size="11.5" fill="#2E2D29" text-anchor="middle">Mixing ~25% exact HF exchange (Hybrids) cancels much of SIE!</text>
</svg>

---

## Blind Spot #2: Missing Dispersion (van der Waals Glue)

Take two neutral Argon atoms sitting $4\text{ Å}$ apart. Neither atom has a permanent charge or dipole — yet in nature, **they attract each other!**

- **Why they attract (London Dispersion):** Each electron cloud flickers randomly from side to side. A momentary shift on Atom A induces a synchronized shift on Atom B — like **two synchronized dancers** creating a gentle $-C_6/R^6$ pull!
- **Why standard LDA & GGA miss it:** Local functionals are **"nearsighted"** — they only inspect $\rho(\mathbf{r})$ and $\lvert\nabla\rho(\mathbf{r})\rvert$ at a *single point*!
- Where the two clouds **do not overlap**, a local functional cannot tell that Atom A and Atom B are flickering in sync — so the attraction **vanishes completely!**

> **Analogy:** Looking at the ocean through a tiny pinhole shows you wave height right under your eye, never two ships bobbing in rhythm 100 meters apart.

---

## Where Missing Dispersion Hurts Real Chemistry

London dispersion sounds tiny per atom pair (~$0.2$–$0.5\text{ kcal/mol}$), **but in large molecules thousands of pairs add up fast!**

<div class="columns">
<div>

### Biomolecules & Soft Matter
- **DNA base stacking:** $\pi$-stacked rungs hold the double helix together!
- **Protein hydrophobic cores:** Greasy side chains pack tightly via dispersion.
- **Drug–enzyme binding:** Aromatic rings cling to binding pockets.

</div>
<div>

### What Plain BLYP / PBE Predicts
- Two **Argon** or **methane** molecules simply push apart!
- Stacked **benzene** or **DNA bases** drift apart instead of sticking!
- Folded peptides look artificially unfolded in vacuum.

</div>
</div>

<div class="warn">

**Important:** Even Rung 4 **plain B3LYP** is still missing long-range dispersion! Climbing to a Hybrid fixes SIE, **not** dispersion!

</div>

---

## Quick Check #2 (Pause & Think)

<div class="gold">

**Question:** A student runs **plain BLYP** (without dispersion) on two flat benzene rings stacked $3.5\text{ Å}$ apart like pancakes. Each benzene ring gets a great C–C bond length ($1.40\text{ Å}$), yet the two rings drift away from each other! **Why did BLYP nail the bonds inside each ring but fail to hold the stack together?**

</div>

**Think for 10 seconds!**

- Inside each benzene ring, electron clouds **overlap strongly** — local GGA ($\rho$ and $\lvert\nabla\rho\rvert$) describes covalent bonds very well!
- *Between* the two stacked rings, the glue is **long-range correlated cloud flickering (London dispersion)** across non-overlapping space — which a nearsighted local GGA simply cannot see!

---

<!-- _class: part -->

# Part 3
## The Simple Fix: DFT-D3 ("Molecular Velcro")

*Almost zero extra compute cost — massive leap in biomolecular accuracy!*

---

## Grimme's DFT-D3: Pairwise Velcro Added on Top

Stefan Grimme asked a wonderfully practical question: *"Since standard DFT already gets the short-range covalent chemistry right, why not simply add the missing long-range $-C_6/R^6$ attraction as a lightweight pairwise correction?"*

$$E_{\text{DFT-D3}} = E_{\text{DFT}} - \sum_{A < B} f_{\text{damp}}(R_{AB})\,\frac{C_6^{AB}}{R_{AB}^6}$$

- **Pairwise $-C_6/R^6$ pull:** Every pair of atoms $(A, B)$ feels a gentle London attraction tuned to its local chemical environment!
- **Smooth short-range switch $f_{\text{damp}}(R_{AB})$:** Gently turns dispersion **off** at short covalent bond distances so it never double-counts or blows up as $R \to 0$!
- **Speed:** Evaluates in **microseconds** — essentially **free** compared to the SCF loop!

> **Modern rule of thumb:** In 2026, almost nobody runs bare `PBE` or `B3LYP` for biomolecules — you add `-D3` (or `-D4`) almost **automatically**!

---

## Seeing D3 Rescue an Unbound Argon Dimer

Watch what happens when we add smoothly damped **D3 Velcro** to a purely repulsive GGA dimer curve (exact curves from our next slide's Python script!):

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="14" y="10" width="792" height="230" rx="10" fill="#FFFFFF" stroke="#D5E6E8" stroke-width="1.6"/>
  <line x1="78" y1="210" x2="776" y2="210" stroke="#2E2D29" stroke-width="1.5"/>
  <line x1="78" y1="30" x2="78" y2="210" stroke="#2E2D29" stroke-width="1.5"/>
  <line x1="78" y1="131.5" x2="776" y2="131.5" stroke="#5B6B6D" stroke-width="1.2" stroke-dasharray="4,4"/>
  <text x="72" y="135" font-size="11" fill="#5B6B6D" text-anchor="end">0.0</text>
  <text x="72" y="44" font-size="11" fill="#5B6B6D" text-anchor="end">+0.5</text>
  <text x="72" y="198" font-size="11" fill="#5B6B6D" text-anchor="end">-0.4</text>
  <text x="32" y="122" font-size="12" font-weight="700" fill="#2E2D29" text-anchor="middle" transform="rotate(-90 32 122)">Energy (kcal/mol)</text>
  <text x="427" y="234" font-size="12" font-weight="700" fill="#2E2D29" text-anchor="middle">Ar—Ar Distance R (Å)</text>
  <text x="124" y="224" font-size="11" fill="#5B6B6D" text-anchor="middle">3.2</text>
  <text x="261" y="224" font-size="11" fill="#5B6B6D" text-anchor="middle">3.8</text>
  <text x="422" y="224" font-size="11" fill="#5B6B6D" text-anchor="middle">4.5</text>
  <text x="651" y="224" font-size="11" fill="#5B6B6D" text-anchor="middle">5.5</text>
  <polyline points="112.3,38.0 123.4,51.0 134.5,63.2 145.5,73.5 156.6,82.3 167.7,89.8 178.7,96.1 189.8,101.5 200.8,106.0 211.9,109.9 223.0,113.1 234.0,115.9 245.1,118.3 256.2,120.3 267.2,122.0 278.3,123.4 289.3,124.6 300.4,125.7 311.5,126.6 322.5,127.3 333.6,127.9 344.6,128.5 355.7,128.9 366.8,129.3 377.8,129.7 388.9,129.9 400.0,130.2 411.0,130.4 422.1,130.5 433.1,130.7 444.2,130.8 455.3,130.9 466.3,131.0 477.4,131.1 488.5,131.1 499.5,131.2 510.6,131.2 521.6,131.3 532.7,131.3 543.8,131.3 554.8,131.4 565.9,131.4 576.9,131.4 588.0,131.4 599.1,131.4 610.1,131.4 621.2,131.5 632.3,131.5 643.3,131.5 654.4,131.5 665.4,131.5 676.5,131.5 687.6,131.5 698.6,131.5 709.7,131.5 720.8,131.5 731.8,131.5 742.9,131.5 753.9,131.5 765.0,131.5" fill="none" stroke="#8C1515" stroke-width="2.6" stroke-dasharray="7,4"/>
  <polyline points="112.3,172.0 123.4,175.5 134.5,178.8 145.5,182.0 156.6,184.8 167.7,187.3 178.7,189.3 189.8,190.7 200.8,191.7 211.9,192.1 223.0,192.0 234.0,191.3 245.1,190.3 256.2,188.8 267.2,187.1 278.3,185.2 289.3,183.0 300.4,180.8 311.5,178.5 322.5,176.2 333.6,173.9 344.6,171.6 355.7,169.5 366.8,167.3 377.8,165.3 388.9,163.4 400.0,161.6 411.0,159.8 422.1,158.2 433.1,156.6 444.2,155.2 455.3,153.8 466.3,152.5 477.4,151.3 488.5,150.2 499.5,149.1 510.6,148.1 521.6,147.2 532.7,146.3 543.8,145.5 554.8,144.7 565.9,144.0 576.9,143.3 588.0,142.7 599.1,142.1 610.1,141.5 621.2,141.0 632.3,140.5 643.3,140.1 654.4,139.6 665.4,139.2 676.5,138.8 687.6,138.5 698.6,138.1 709.7,137.8 720.8,137.5 731.8,137.2 742.9,136.9 753.9,136.7 765.0,136.4" fill="none" stroke="#B8860B" stroke-width="2.4" stroke-dasharray="3,4"/>
  <polyline points="112.3,77.2 123.4,95.0 134.5,110.5 145.5,124.0 156.6,135.6 167.7,145.5 178.7,153.8 189.8,160.7 200.8,166.2 211.9,170.5 223.0,173.6 234.0,175.8 245.1,177.1 256.2,177.6 267.2,177.6 278.3,177.1 289.3,176.2 300.4,175.0 311.5,173.6 322.5,172.0 333.6,170.3 344.6,168.6 355.7,166.9 366.8,165.2 377.8,163.5 388.9,161.8 400.0,160.2 411.0,158.7 422.1,157.2 433.1,155.8 444.2,154.5 455.3,153.2 466.3,152.0 477.4,150.9 488.5,149.8 499.5,148.8 510.6,147.9 521.6,147.0 532.7,146.1 543.8,145.4 554.8,144.6 565.9,143.9 576.9,143.2 588.0,142.6 599.1,142.0 610.1,141.5 621.2,141.0 632.3,140.5 643.3,140.0 654.4,139.6 665.4,139.2 676.5,138.8 687.6,138.4 698.6,138.1 709.7,137.8 720.8,137.5 731.8,137.2 742.9,136.9 753.9,136.7 765.0,136.4" fill="none" stroke="#005A64" stroke-width="3.4"/>
  <circle cx="256.2" cy="177.6" r="6" fill="#005A64" stroke="#FFFFFF" stroke-width="2"/>
  <line x1="256.2" y1="131.5" x2="256.2" y2="171.6" stroke="#005A64" stroke-width="1.6" stroke-dasharray="3,2"/>
  <rect x="442" y="34" width="330" height="72" rx="8" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.4"/>
  <line x1="458" y1="52" x2="494" y2="52" stroke="#8C1515" stroke-width="2.6" stroke-dasharray="7,4"/>
  <text x="504" y="56" font-size="11.5" font-weight="700" fill="#8C1515">Plain GGA (purely repulsive — unbound!)</text>
  <line x1="458" y1="71" x2="494" y2="71" stroke="#B8860B" stroke-width="2.4" stroke-dasharray="3,4"/>
  <text x="504" y="75" font-size="11.5" font-weight="700" fill="#B8860B">Damped D3 glue (-f_damp · C6 / R^6)</text>
  <line x1="458" y1="90" x2="494" y2="90" stroke="#005A64" stroke-width="3.4"/>
  <text x="504" y="94" font-size="11.5" font-weight="700" fill="#005A64">GGA + D3 Total (bound well appears!)</text>
  <text x="395" y="198" font-size="12" font-weight="700" fill="#005A64" text-anchor="middle">Equilibrium well: R = 3.80 Å, E = -0.27 kcal/mol</text>
</svg>

---

## Mini Python Demo: Rescuing a Dimer with D3 Glue

In **15 lines of NumPy**, watch a purely repulsive GGA Argon dimer gain a realistic van der Waals well (experiment: $3.76\text{ Å}$, $-0.28\text{ kcal/mol}$):

<div class="columns">
<div>

```python
import numpy as np

R = np.linspace(3.1, 6.0, 59)  # Å
E_gga = 2.5e4 * np.exp(-3.40 * R)
C6, R0 = 1350.0, 3.10
damp = 1.0 / (1.0 + 6.0*(R/R0)**(-14))
E_disp = -damp * C6 / R**6
E_tot = E_gga + E_disp

idx = np.argmin(E_tot)
print(f"GGA min: {E_gga.min():+.3f} at {R[np.argmin(E_gga)]:.2f} Å")
print(f"GGA+D3 : {E_tot[idx]:+.3f} at {R[idx]:.2f} Å")
for rv in [3.20, 3.80, 4.50, 5.50]:
    k = np.argmin(np.abs(R - rv))
    print(f"R={R[k]:.2f} | GGA={E_gga[k]:+.3f} | D3={E_disp[k]:+.3f} | Tot={E_tot[k]:+.3f}")
```

</div>
<div>

**Verified Output (`kcal/mol`):**

```text
GGA min: +0.000 at 6.00 Å
GGA+D3 : -0.272 at 3.80 Å
R=3.20 | GGA=+0.471 | D3=-0.259 | Tot=+0.211
R=3.80 | GGA=+0.061 | D3=-0.333 | Tot=-0.272
R=4.50 | GGA=+0.006 | D3=-0.157 | Tot=-0.152
R=5.50 | GGA=+0.000 | D3=-0.049 | Tot=-0.048
```

> Just 3 extra lines of pairwise math turn an unbound GGA gas into a bound van der Waals dimer!

</div>
</div>

---

<!-- _class: part -->

# Part 4
## Your Practical DFT Selection Guide

*Stop guessing acronyms — pick the right recipe for your job in 10 seconds!*

---

## The Accuracy vs. Cost Landscape

Notice how adding **`-D3`** shoots you straight upward in accuracy at **nearly zero horizontal cost**!

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrD3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#B8860B"/>
    </marker>
  </defs>
  <rect x="14" y="10" width="792" height="230" rx="10" fill="#FFFFFF" stroke="#D5E6E8" stroke-width="1.6"/>
  <rect x="195" y="112" width="165" height="58" rx="10" fill="#FDF9EE" stroke="#B8860B" stroke-width="1.6" stroke-dasharray="5,3"/>
  <text x="277" y="164" font-size="11" font-weight="700" fill="#B8860B" text-anchor="middle">LIO QM/MM MD Sweet Spot</text>
  <rect x="520" y="34" width="235" height="62" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="1.6" stroke-dasharray="5,3"/>
  <text x="637" y="90" font-size="11" font-weight="700" fill="#005A64" text-anchor="middle">High-Accuracy Single-Point Zone</text>
  <line x1="88" y1="208" x2="774" y2="208" stroke="#2E2D29" stroke-width="1.6"/>
  <line x1="88" y1="28" x2="88" y2="208" stroke="#2E2D29" stroke-width="1.6"/>
  <text x="431" y="232" font-size="12" font-weight="700" fill="#2E2D29" text-anchor="middle">Relative Compute Cost (Fast GGA → Expensive Hybrid)</text>
  <text x="36" y="118" font-size="12" font-weight="700" fill="#2E2D29" text-anchor="middle" transform="rotate(-90 36 118)">Chemical Accuracy</text>
  <polyline points="115.0,192.0 130.5,180.5 146.0,169.9 161.5,160.2 177.1,151.2 192.6,142.9 208.1,135.3 223.6,128.2 239.1,121.8 254.6,115.8 270.1,110.3 285.6,105.2 301.2,100.6 316.7,96.3 332.2,92.3 347.7,88.7 363.2,85.3 378.7,82.2 394.2,79.4 409.7,76.8 425.3,74.3 440.8,72.1 456.3,70.1 471.8,68.2 487.3,66.4 502.8,64.8 518.3,63.3 533.8,62.0 549.4,60.7 564.9,59.6 580.4,58.5 595.9,57.5 611.4,56.6 626.9,55.8 642.4,55.0 657.9,54.3 673.5,53.7 689.0,53.1 704.5,52.5 720.0,52.0" fill="none" stroke="#D5E6E8" stroke-width="3"/>
  <circle cx="132" cy="186" r="7" fill="#5B6B6D"/>
  <text x="148" y="191" font-size="12" font-weight="700" fill="#5B6B6D">LDA</text>
  <circle cx="242" cy="176" r="7" fill="#8C1515"/>
  <text x="257" y="184" font-size="12" font-weight="700" fill="#8C1515">PBE (no D3)</text>
  <line x1="242" y1="168" x2="242" y2="145" stroke="#B8860B" stroke-width="2.4" marker-end="url(#arrD3)"/>
  <text x="192" y="159" font-size="10.5" font-weight="700" fill="#B8860B">+D3 free!</text>
  <circle cx="242" cy="134" r="9" fill="#005A64" stroke="#B8860B" stroke-width="2.5"/>
  <text x="260" y="138" font-size="12.5" font-weight="700" fill="#005A64">PBE-D3</text>
  <circle cx="388" cy="100" r="7.5" fill="#006B76"/>
  <text x="404" y="104" font-size="12" font-weight="700" fill="#006B76">SCAN-D3</text>
  <circle cx="572" cy="64" r="8" fill="#005A64"/>
  <text x="588" y="68" font-size="12" font-weight="700" fill="#005A64">B3LYP-D3</text>
  <circle cx="712" cy="50" r="8" fill="#005A64"/>
  <text x="712" y="72" font-size="12" font-weight="700" fill="#005A64" text-anchor="middle">ωB97X-D</text>
</svg>

---

## Practical Cheat Sheet: Which Recipe Should I Pick?

| Chemical Task | Go-To Recipe | Why It Works Best |
|---|---|---|
| **QM/MM MD & dynamics in LIO** | **PBE-D3** (GGA + D3) | GPU-fast, great geometries, captures pocket packing |
| **Structure / geometry optimization** | **PBE-D3** or **B3LYP-D3** | Geometries converge fast and vary very little across rungs |
| **Reaction barriers & TS energies** | **B3LYP-D3** or **$\omega$B97X-D** | Hybrid exchange cuts Self-Interaction Error dramatically |
| **Non-covalent binding / DNA stacks** | **Any functional + D3!** | Never skip dispersion when molecules touch without bonds |

> **The Pro 2-Step Workflow ("Optimize cheap, refine accurate"):**
> Optimize the geometry (or sample snapshots in MD) with fast **PBE-D3**, then run **one** accurate **$\omega$B97X-D** or **B3LYP-D3** single-point energy on the final snapshot!

---

## Quick Check #3 (Pause & Think)

<div class="gold">

**Question:** You are studying a drug molecule that docks via $\pi$-stacking inside an enzyme and then reacts to form a covalent bond. You need **both** a 10,000-step QM/MM MD simulation *and* an accurate reaction barrier height ($\pm 1\text{–}2\text{ kcal/mol}$). Which **two-step recipe** should you use?

</div>

**Think for 10 seconds!**

- **Step 1 (Sampling / MD in LIO):** Use **PBE-D3** — fast enough for 10,000 GPU steps, and `-D3` keeps the drug's $\pi$-stacking realistic inside the pocket!
- **Step 2 (Barrier Refinement):** Take the key reactant and Transition State structures and compute single-point energies with a **Hybrid + D3** functional (like **B3LYP-D3** or **$\omega$B97X-D**) to eliminate GGA's Self-Interaction barrier drop!

---

## Class 11 Recap & Next Up: Class 12!

Today you tamed the DFT functional zoo with **four clean rules**:

- **Jacob's Ladder:** LDA ($\rho$) $\to$ **GGA** ($\rho, \lvert\nabla\rho\rvert$, LIO's fast MD champion) $\to$ meta-GGA (curvature) $\to$ **Hybrids** (20–25% exact HF exchange for barriers & gaps).
- **Self-Interaction Error (SIE):** Approximate electrons repel themselves slightly $\to$ pure GGA underestimates reaction barriers and HOMO–LUMO gaps.
- **Missing Dispersion:** Local functionals are nearsighted $\to$ non-overlapping clouds lose London attraction.
- **DFT-D3 Velcro:** Pairwise damped $-C_6/R^6$ attraction restores van der Waals wells at almost zero extra cost!

> **Next in Class 12:** Once SCF finishes and you hold the electron cloud $\rho(\mathbf{r})$, how do we turn it into **partial charges, ESP maps, dipoles, and infrared molecular music**?
