---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 18: Excited States, Photochemistry & QM/MM Design"
footer: "Foundations of Molecular Modeling | Course Finale & Launchpad into classes/intro/"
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

# Class 18
## Light, Excited States & Designing a Real QM/MM Study

**Foundations of Molecular Modeling** · Course Finale & Launchpad into `classes/intro/`

*Why Leaves Are Green, How Fireflies Glow, Your QM/MM Playbook & Grand Graduation!*

---

## Course Finale Roadmap: Light, Design & Graduation

Welcome to the grand finale of **Foundations of Molecular Modeling**! Today we bring light into our molecules and tie all 18 classes together:

1. **How Molecules See Light:** Photons, HOMO $\to$ LUMO jumps, the Franck–Condon principle, fluorescence, and **Conical Intersections**!
2. **Predicting Color with QM/MM & TD-DFT:** How **TD-DFT** rings the electron bell and how protein pockets tune color (**Solvatochromism**) — plus a 15-line rainbow Python demo!
3. **The Practical QM/MM Design Checklist:** Your step-by-step playbook before launching any real research job.
4. **Grand Graduation:** Your complete visual map from all 18 Foundations classes straight into **`classes/intro/`** (Lectures 01–10)!

---

<!-- _class: part -->

# Part 1
## How Molecules See Light

*Why leaves are green, why fireflies glow, and how DNA survives sunlight!*

---

## Photons as Energy Packets: The HOMO $\to$ LUMO Jump

When a beam of light hits a molecule, a **photon** can kick an electron from an occupied orbital (**HOMO**) up into an empty orbital (**LUMO**) — *only* if its energy matches the gap:

$$\Delta E = h\nu = \frac{hc}{\lambda} \approx \frac{1240\text{ eV}\cdot\text{nm}}{\lambda}$$

- **UV photon ($\lambda \approx 310\text{ nm}$):** Big punch ($\Delta E \approx 4.0\text{ eV}$) — excites small molecules like water or DNA bases.
- **Blue photon ($\lambda \approx 440\text{ nm}$):** Medium punch ($\Delta E \approx 2.8\text{ eV}$) — absorbed by yellow/orange pigments (like carrots!).
- **Red photon ($\lambda \approx 690\text{ nm}$):** Gentle punch ($\Delta E \approx 1.8\text{ eV}$) — absorbed by green **chlorophyll** in plant leaves!

> **Why leaves are green:** Chlorophyll gobbles up **red** and **blue** photons to power photosynthesis, leaving **green** light to bounce straight into your eyes!

---

## The Franck–Condon Principle: Vertical Jumps!

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrAbs" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#8C1515"/>
    </marker>
    <marker id="arrRel" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#B8860B"/>
    </marker>
    <marker id="arrFl" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#006B76"/>
    </marker>
  </defs>
  <rect x="20" y="14" width="525" height="224" rx="10" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.5"/>
  <line x1="65" y1="216" x2="528" y2="216" stroke="#2E2D29" stroke-width="1.6"/>
  <line x1="65" y1="216" x2="65" y2="28" stroke="#2E2D29" stroke-width="1.6"/>
  <text x="45" y="42" font-size="13" font-weight="700" fill="#2E2D29" text-anchor="middle">E</text>
  <text x="520" y="232" font-size="11.5" fill="#5B6B6D" text-anchor="end">Nuclear Geometry (Bond Length)</text>
  <polyline fill="none" stroke="#005A64" stroke-width="3.2" points="75.0,102.7 84.0,121.2 93.0,137.3 102.0,151.0 111.0,162.8 119.9,172.8 128.9,181.1 137.9,188.0 146.9,193.7 155.9,198.2 164.9,201.7 173.9,204.4 182.9,206.2 191.9,207.4 200.9,207.9 209.8,208.0 218.8,207.5 227.8,206.7 236.8,205.5 245.8,204.1 254.8,202.4 263.8,200.4 272.8,198.4 281.8,196.1 290.8,193.8 299.7,191.3 308.7,188.8 317.7,186.2 326.7,183.6 335.7,181.0 344.7,178.4 353.7,175.8 362.7,173.1 371.7,170.6 380.7,168.0 389.6,165.5 398.6,163.0 407.6,160.6 416.6,158.2 425.6,155.9 434.6,153.6 443.6,151.4 452.6,149.3 461.6,147.2 470.6,145.2 479.5,143.2 488.5,141.3 497.5,139.4 506.5,137.7 515.5,135.9"/>
  <polyline fill="none" stroke="#8C1515" stroke-width="3.2" points="187.4,36.3 196.4,51.1 205.4,63.9 214.3,75.1 223.3,84.7 232.3,93.0 241.3,100.1 250.3,106.0 259.3,110.9 268.3,115.0 277.3,118.2 286.3,120.7 295.3,122.6 304.2,123.9 313.2,124.8 322.2,125.1 331.2,125.1 340.2,124.8 349.2,124.1 358.2,123.2 367.2,122.0 376.2,120.7 385.2,119.2 394.1,117.5 403.1,115.7 412.1,113.8 421.1,111.9 430.1,109.9 439.1,107.8 448.1,105.7 457.1,103.6 466.1,101.4 475.1,99.3 484.0,97.1 493.0,95.0 502.0,92.8 511.0,90.7 520.0,88.7"/>
  <text x="488" y="80" font-size="13" font-weight="700" fill="#8C1515" text-anchor="middle">Excited S1</text>
  <text x="488" y="160" font-size="13" font-weight="700" fill="#005A64" text-anchor="middle">Ground S0</text>
  <line x1="206" y1="205" x2="206" y2="70" stroke="#8C1515" stroke-width="2.8" marker-end="url(#arrAbs)"/>
  <text x="196" y="138" font-size="11.5" font-weight="700" fill="#8C1515" text-anchor="end">1. Absorption</text>
  <text x="196" y="153" font-size="10.5" fill="#8C1515" text-anchor="end">(Vertical!)</text>
  <path d="M 218 68 Q 260 112 316 118" fill="none" stroke="#B8860B" stroke-width="2.3" stroke-dasharray="5,3" marker-end="url(#arrRel)"/>
  <text x="292" y="82" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="middle">2. Nuclei relax (ps)</text>
  <line x1="326" y1="128" x2="326" y2="178" stroke="#006B76" stroke-width="2.8" marker-end="url(#arrFl)"/>
  <text x="336" y="152" font-size="11.5" font-weight="700" fill="#006B76" text-anchor="start">3. Fluorescence</text>
  <text x="336" y="166" font-size="10.5" fill="#006B76" text-anchor="start">(Lower energy!)</text>
  <rect x="560" y="26" width="242" height="200" rx="10" fill="#FDF9EE" stroke="#B8860B" stroke-width="1.8"/>
  <text x="681" y="54" font-size="13.5" font-weight="700" fill="#B8860B" text-anchor="middle">Why the Arrow Is Vertical</text>
  <text x="681" y="82" font-size="11.8" fill="#2E2D29" text-anchor="middle">Electrons jump in ~1 fs</text>
  <text x="681" y="100" font-size="11.8" fill="#2E2D29" text-anchor="middle">(1000x lighter than nuclei!)</text>
  <line x1="585" y1="118" x2="777" y2="118" stroke="#D5E6E8" stroke-width="1.5"/>
  <text x="681" y="142" font-size="12.5" font-weight="700" fill="#005A64" text-anchor="middle">The Stokes Shift</text>
  <text x="681" y="165" font-size="11.5" fill="#2E2D29" text-anchor="middle">Some energy is lost as heat</text>
  <text x="681" y="183" font-size="11.5" fill="#2E2D29" text-anchor="middle">during Step 2 relaxation, so</text>
  <text x="681" y="203" font-size="12" font-weight="700" fill="#006B76" text-anchor="middle">Emitted light is ALWAYS redder!</text>
</svg>

- **Franck–Condon Rule:** Heavy nuclei are frozen during the electronic jump — they slide downhill on $S_1$ **after** the photon lands!

---

## The Jablonski Roadmap: After the Photon Lands

Once a molecule sits up on the excited surface $S_1$, it faces a fast race between **three fates**:

- **1. Vibrational Relaxation ($\sim 1\text{ ps}$):** Excess jiggling energy drains into surrounding water/protein as gentle heat until the molecule reaches the bottom of $S_1$.
- **2. Fluorescence ($\sim 1\text{–}10\text{ ns}$):** The electron drops back to $S_0$ and spits out a glowing photon! That is how **GFP (Green Fluorescent Protein)** and **fireflies** shine!
- **3. Ultrafast Non-Radiative Decay ($\sim 50\text{–}500\text{ fs}$):** No light emitted at all! The molecule dives straight back to $S_0$ through a **Conical Intersection** — turning light into heat or a chemical twist!

> **Fun fact:** Fireflies don't even need sunlight — a chemical reaction (**luciferin + ATP**) births the molecule directly in $S_1$, so it glows in the dark!

---

## Conical Intersections: Nature's Quantum Funnels!

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrCI1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#B8860B"/>
    </marker>
    <marker id="arrCI2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#005A64"/>
    </marker>
  </defs>
  <rect x="20" y="14" width="470" height="224" rx="10" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.5"/>
  <polygon fill="#8C1515" fill-opacity="0.10" points="150.0,52.0 410.0,52.0 280.0,128.0"/>
  <polygon fill="#005A64" fill-opacity="0.10" points="280.0,128.0 145.0,204.0 415.0,204.0"/>
  <line x1="150" y1="52" x2="280" y2="128" stroke="#8C1515" stroke-width="2.2"/>
  <line x1="410" y1="52" x2="280" y2="128" stroke="#8C1515" stroke-width="2.2"/>
  <line x1="145" y1="204" x2="280" y2="128" stroke="#005A64" stroke-width="2.2"/>
  <line x1="415" y1="204" x2="280" y2="128" stroke="#005A64" stroke-width="2.2"/>
  <polyline fill="#FDF4F4" fill-opacity="0.6" stroke="#8C1515" stroke-width="2" points="410.0,52.0 407.2,56.6 398.8,60.9 385.2,64.9 367.0,68.3 345.0,71.1 320.2,72.9 293.6,73.9 266.4,73.9 239.8,72.9 215.0,71.1 193.0,68.3 174.8,64.9 161.2,60.9 152.8,56.6 150.0,52.0 152.8,47.4 161.2,43.1 174.8,39.1 193.0,35.7 215.0,32.9 239.8,31.1 266.4,30.1 293.6,30.1 320.2,31.1 345.0,32.9 367.0,35.7 385.2,39.1 398.8,43.1 407.2,47.4 410.0,52.0"/>
  <polyline fill="none" stroke="#8C1515" stroke-width="1.2" stroke-dasharray="4,3" points="345.0,90.0 341.8,93.4 332.6,96.5 318.2,98.9 300.1,100.5 280.0,101.0 259.9,100.5 241.8,98.9 227.4,96.5 218.2,93.4 215.0,90.0 218.2,86.6 227.4,83.5 241.8,81.1 259.9,79.5 280.0,79.0 300.1,79.5 318.2,81.1 332.6,83.5 341.8,86.6 345.0,90.0"/>
  <polyline fill="#F4F9F9" fill-opacity="0.55" stroke="#005A64" stroke-width="2" points="415.0,204.0 412.0,208.6 403.3,212.9 389.2,216.9 370.3,220.3 347.5,223.1 321.7,224.9 294.1,225.9 265.9,225.9 238.3,224.9 212.5,223.1 189.7,220.3 170.8,216.9 156.7,212.9 148.0,208.6 145.0,204.0 148.0,199.4 156.7,195.1 170.8,191.1 189.7,187.7 212.5,184.9 238.3,183.1 265.9,182.1 294.1,182.1 321.7,183.1 347.5,184.9 370.3,187.7 389.2,191.1 403.3,195.1 412.0,199.4 415.0,204.0"/>
  <polyline fill="none" stroke="#005A64" stroke-width="1.2" stroke-dasharray="4,3" points="348.0,166.0 344.7,169.4 335.0,172.5 320.0,174.9 301.0,176.5 280.0,177.0 259.0,176.5 240.0,174.9 225.0,172.5 215.3,169.4 212.0,166.0 215.3,162.6 225.0,159.5 240.0,157.1 259.0,155.5 280.0,155.0 301.0,155.5 320.0,157.1 335.0,159.5 344.7,162.6 348.0,166.0"/>
  <polyline fill="none" stroke="#B8860B" stroke-width="3" marker-end="url(#arrCI1)" points="185.0,56.0 192.9,60.4 200.8,64.5 208.4,68.5 215.8,72.4 223.0,76.3 229.8,80.1 236.3,83.9 242.3,87.7 248.0,91.4 253.2,95.1 258.0,98.8 262.3,102.5 266.2,106.2 269.7,109.9 272.7,113.5 275.3,117.2 277.5,120.8 279.2,124.4 280.0,128.0"/>
  <polyline fill="none" stroke="#005A64" stroke-width="3" marker-end="url(#arrCI2)" points="280.0,128.0 283.5,132.1 287.4,136.0 291.6,139.8 295.9,143.5 300.3,147.1 304.8,150.7 309.3,154.3 314.0,157.9 318.7,161.4 323.4,165.0 328.2,168.5 333.1,171.9 338.0,175.4 342.9,178.9 347.9,182.3 352.8,185.8 357.9,189.2 362.9,192.6 368.0,196.0"/>
  <circle cx="280" cy="128" r="7" fill="#B8860B" stroke="#FFFFFF" stroke-width="2"/>
  <text x="115" y="55" font-size="13" font-weight="700" fill="#8C1515" text-anchor="end">Excited S1</text>
  <text x="115" y="205" font-size="13" font-weight="700" fill="#005A64" text-anchor="end">Ground S0</text>
  <text x="355" y="124" font-size="12" font-weight="700" fill="#B8860B" text-anchor="start">Conical Intersection</text>
  <text x="355" y="139" font-size="11" fill="#5B6B6D" text-anchor="start">(Funnel: &lt; 200 fs!)</text>
  <rect x="510" y="24" width="290" height="92" rx="8" fill="#FDF4F4" stroke="#8C1515" stroke-width="1.6"/>
  <text x="655" y="48" font-size="13" font-weight="700" fill="#8C1515" text-anchor="middle">1. DNA UV Sunburn Shield</text>
  <text x="655" y="70" font-size="11.5" fill="#2E2D29" text-anchor="middle">DNA bases drop through a CI in ~200 fs,</text>
  <text x="655" y="88" font-size="11.5" fill="#2E2D29" text-anchor="middle">dumping harmful UV photons as safe heat</text>
  <text x="655" y="105" font-size="11.5" fill="#2E2D29" text-anchor="middle">before bonds can break or mutate!</text>
  <rect x="510" y="134" width="290" height="92" rx="8" fill="#F4F9F9" stroke="#005A64" stroke-width="1.6"/>
  <text x="655" y="158" font-size="13" font-weight="700" fill="#005A64" text-anchor="middle">2. Rhodopsin: How Your Eyes See!</text>
  <text x="655" y="180" font-size="11.5" fill="#2E2D29" text-anchor="middle">A single photon twists Retinal (cis to trans)</text>
  <text x="655" y="198" font-size="11.5" fill="#2E2D29" text-anchor="middle">straight through a CI in 200 fs — triggering</text>
  <text x="655" y="215" font-size="11.5" fill="#2E2D29" text-anchor="middle">the nerve impulse to your visual cortex!</text>
</svg>

- Where $S_1$ and $S_0$ touch at a single double-cone point, Born–Oppenheimer breaks down and molecules funnel straight to $S_0$ in **femtoseconds**!

---

## Quick Check #1: Pause & Think!

<div class="gold">

**Check your light & photochemistry intuition:**

1. A highlighter dye absorbs bright **blue** light ($\lambda = 450\text{ nm}$). Because of the **Stokes shift**, will its fluorescence glow at a **shorter** wavelength (like $400\text{ nm}$ violet) or a **longer** wavelength (like $520\text{ nm}$ neon green)?
2. Why does a Conical Intersection protect DNA so much better than slow nanosecond fluorescence?

</div>

**Think for 10 seconds!**

- **1.** **Longer wavelength ($520\text{ nm}$ green)!** Vibrational relaxation loses a bit of energy as heat on $S_1$, so the emitted photon has **lower energy $\implies$ longer wavelength**!
- **2.** Because a CI empties the reactive excited state in **~200 femtoseconds** ($10{,}000\times$ faster than fluorescence!), giving destructive photochemical reactions almost zero time to happen!

---

<!-- _class: part -->

# Part 2
## Predicting Color with QM/MM & TD-DFT

*How LIO rings the electron cloud like a bell — and how proteins tune colors by 100 nm!*

---

## Why Ground-State DFT Cannot Predict Color Alone

Ordinary Kohn–Sham DFT (Classes 07–16) is a **ground-state theory** — it only finds the lowest-energy electronic state $S_0$.

- *"Wait — can't I just subtract $\varepsilon_{\text{LUMO}} - \varepsilon_{\text{HOMO}}$ from a ground-state calculation?"*
- **Almost, but not quite!** When an electron jumps up, it leaves behind a positively charged **hole**. The excited electron and hole attract each other and reshape the rest of the cloud!
- Raw $\varepsilon_{\text{LUMO}} - \varepsilon_{\text{HOMO}}$ routinely misses experimental absorption peaks by **$0.5\text{–}1.5\text{ eV}$** (hundreds of nanometers!).

> **Solution:** We need **Time-Dependent DFT (TD-DFT)** — the excited-state cousin of DFT that tracks how the whole electron cloud responds to light!

---

## TD-DFT Intuition: "Ringing the Electron Bell"

There are two famous ways TD-DFT predicts a molecule's UV–Vis spectrum:

<div class="columns">
<div>

### 1. Linear-Response (Casida) TD-DFT
- Analogy: **Solving the normal modes of a guitar string.**
- Asks directly: *"At which exact frequencies $\omega$ does the electron density resonate?"*
- Great for getting the first 5–10 excited states ($S_1, S_2, \dots$) cleanly.

</div>
<div>

### 2. Real-Time TD-DFT (Inside LIO!)
- Analogy: **Strike a bell once & listen!**
- Give the electron cloud a tiny electric-field **delta-kick** at $t = 0$, propagate $\rho(\mathbf{r}, t)$ in attosecond steps (`timedep = 1` in LIO!), and record the oscillating dipole $\mu(t)$.
- Take a **Fourier Transform (FFT)** of $\mu(t)$ $\implies$ the entire UV–Vis spectrum pops out at once!

</div>
</div>

> **Sneak peek:** You will derive and code *both* Casida and Real-Time TD-DFT in **`classes/intro/` Lecture 09**!

---

## Solvatochromism: Same Molecule, Different Colors!

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrShift" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2E2D29"/>
    </marker>
  </defs>
  <rect x="28" y="12" width="764" height="228" rx="10" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.5"/>
  <rect x="85" y="196" width="95" height="9" fill="#5B2C83" fill-opacity="0.75"/>
  <rect x="180" y="196" width="120" height="9" fill="#005A64" fill-opacity="0.80"/>
  <rect x="300" y="196" width="110" height="9" fill="#008080" fill-opacity="0.75"/>
  <rect x="410" y="196" width="130" height="9" fill="#2E8B57" fill-opacity="0.75"/>
  <rect x="540" y="196" width="85" height="9" fill="#D4A017" fill-opacity="0.85"/>
  <rect x="625" y="196" width="130" height="9" fill="#8C1515" fill-opacity="0.82"/>
  <line x1="85" y1="195" x2="762" y2="195" stroke="#2E2D29" stroke-width="1.6"/>
  <line x1="85" y1="195" x2="85" y2="28" stroke="#2E2D29" stroke-width="1.6"/>
  <text x="58" y="114" font-size="12" font-weight="700" fill="#2E2D29" text-anchor="middle">Abs.</text>
  <text x="132.9" y="220" font-size="11.5" fill="#2E2D29" text-anchor="middle">380</text>
  <text x="228.6" y="220" font-size="11.5" fill="#2E2D29" text-anchor="middle">420</text>
  <text x="324.3" y="220" font-size="11.5" fill="#2E2D29" text-anchor="middle">460</text>
  <text x="420.0" y="220" font-size="11.5" fill="#2E2D29" text-anchor="middle">500</text>
  <text x="515.7" y="220" font-size="11.5" fill="#2E2D29" text-anchor="middle">540</text>
  <text x="611.4" y="220" font-size="11.5" fill="#2E2D29" text-anchor="middle">580</text>
  <text x="707.1" y="220" font-size="11.5" fill="#2E2D29" text-anchor="middle">620</text>
  <text x="420" y="236" font-size="12" font-weight="700" fill="#2E2D29" text-anchor="middle">Absorption Wavelength (nm) — Identical Retinal Chromophore in 3 Human Eye Proteins!</text>
  <polygon fill="#005A64" fill-opacity="0.24" stroke="#005A64" stroke-width="2.5" points="85.0,195.0 85.0,186.4 94.6,182.9 104.1,178.3 113.7,172.6 123.3,165.6 132.9,157.3 142.4,147.8 152.0,137.2 161.6,126.0 171.1,114.5 180.7,103.4 190.3,93.1 199.9,84.2 209.4,77.5 219.0,73.2 228.6,71.8 238.1,73.2 247.7,77.5 257.3,84.2 266.9,93.1 276.4,103.4 286.0,114.5 295.6,126.0 305.1,137.2 314.7,147.8 324.3,157.3 333.9,165.6 343.4,172.6 353.0,178.3 362.6,182.9 372.1,186.4 381.7,189.0 391.3,191.0 400.9,192.3 405.6,195.0"/>
  <polygon fill="#006B76" fill-opacity="0.22" stroke="#006B76" stroke-width="2.5" points="286.0,195.0 286.0,192.8 295.6,191.9 305.1,190.5 314.7,188.7 324.3,186.4 333.9,183.3 343.4,179.4 353.0,174.7 362.6,169.0 372.1,162.2 381.7,154.4 391.3,145.6 400.9,136.0 410.4,125.8 420.0,115.2 429.6,104.6 439.1,94.4 448.7,85.1 458.3,77.0 467.9,70.5 477.4,66.0 487.0,63.7 496.6,63.7 506.1,66.0 515.7,70.5 525.3,77.0 534.9,85.1 544.4,94.4 554.0,104.6 563.6,115.2 573.1,125.8 582.7,136.0 592.3,145.6 601.9,154.4 611.4,162.2 621.0,169.0 630.6,174.7 640.1,179.4 649.7,183.3 659.3,186.4 668.9,188.7 678.4,190.5 688.0,191.9 697.6,192.8 697.6,195.0"/>
  <polygon fill="#8C1515" fill-opacity="0.22" stroke="#8C1515" stroke-width="2.5" points="386.5,195.0 386.5,192.8 396.1,191.7 405.6,190.3 415.2,188.3 424.8,185.6 434.4,182.2 443.9,177.9 453.5,172.6 463.1,166.3 472.6,158.8 482.2,150.4 491.8,141.2 501.4,131.3 510.9,121.1 520.5,111.1 530.1,101.6 539.6,93.1 549.2,86.1 558.8,81.0 568.4,78.1 577.9,77.5 587.5,79.3 597.1,83.3 606.6,89.4 616.2,97.2 625.8,106.2 635.4,116.1 644.9,126.2 654.5,136.3 664.1,145.9 673.6,154.7 683.2,162.7 692.8,169.6 702.4,175.4 711.9,180.2 721.5,184.0 731.1,187.1 740.6,189.4 750.2,191.1 755.0,195.0"/>
  <text x="228" y="61" font-size="12" font-weight="700" fill="#005A64" text-anchor="middle">Blue Opsin (420 nm)</text>
  <text x="485" y="53" font-size="12" font-weight="700" fill="#006B76" text-anchor="middle">Green Opsin (530 nm)</text>
  <text x="652" y="74" font-size="12" font-weight="700" fill="#8C1515" text-anchor="middle">Red Opsin (565 nm)</text>
  <line x1="242" y1="34" x2="562" y2="34" stroke="#2E2D29" stroke-width="1.8" marker-start="url(#arrShift)" marker-end="url(#arrShift)"/>
  <rect x="296" y="21" width="212" height="23" rx="5" fill="#FDF9EE" stroke="#B8860B" stroke-width="1.2"/>
  <text x="402" y="37" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="middle">MM Pocket Charges Shift &gt;140 nm!</text>
</svg>

- Your eyes use **one exact chromophore (Retinal)** for blue, green, *and* red vision — QM/MM **Electrostatic Embedding** captures how surrounding MM protein charges shift its color!

---

## Mini Python/NumPy Demo: Energy (eV) $\to$ Rainbow Color!

Let's convert four TD-DFT excitation energies (`1.9, 2.3, 2.7, 3.5 eV`) into wavelengths and visible colors in 15 lines of Python:

<div class="columns">
<div>

```python
import numpy as np

energies_eV = np.array([1.9, 2.3, 2.7, 3.5])
hc = 1239.84  # eV * nm

def color_of(lam):
    if lam < 380: return ("UV",     "Colorless")
    if lam < 450: return ("Violet", "Yel-Grn")
    if lam < 495: return ("Blue",   "Orange")
    if lam < 570: return ("Green",  "Magenta")
    if lam < 620: return ("Orange", "Blue")
    return               ("Red",    "Green")

for dE in energies_eV:
    lam = hc / dE
    a, s = color_of(lam)
    print(f"{dE:.1f}eV->{lam:5.1f}nm | Abs:{a:6s} | Seen:{s}")
```

</div>
<div>

**Verified Output:**

```text
1.9eV->652.5nm | Abs:Red    | Seen:Green
2.3eV->539.1nm | Abs:Green  | Seen:Magenta
2.7eV->459.2nm | Abs:Blue   | Seen:Orange
3.5eV->354.2nm | Abs:UV     | Seen:Colorless
```

> Notice the complementary color wheel: chlorophyll absorbs **Red** ($\sim 660\text{ nm}$) and **Blue** — so leaves look **Green**!

</div>
</div>

---

## Quick Check #2: Pause & Think!

<div class="gold">

**Put on your computational photochemist hat:**

1. Suppose a polar water solvent stabilizes the excited state $S_1$ **more strongly** than the ground state $S_0$ (shrinking the gap $\Delta E = E(S_1) - E(S_0)$). Does the absorption wavelength $\lambda$ shift to the **red** (longer $\lambda$) or to the **blue** (shorter $\lambda$)?
2. Why would **Mechanical Embedding** (turning off MM point charges in the QM Hamiltonian!) completely fail to predict the color difference between Blue, Green, and Red Opsin?

</div>

**Take 10 seconds!**

- **1.** **Red-shift (longer $\lambda$)!** Since $\lambda = hc / \Delta E$, a smaller energy gap $\Delta E$ always means a **longer** (redder) wavelength!
- **2.** Because without **Electrostatic Embedding**, the QM retinal chromophore cannot *feel* the electric field of the surrounding protein amino acids — all three opsins would predict nearly the same color!

---

<!-- _class: part -->

# Part 3
## The Practical QM/MM Design Checklist

*Your 4-step field playbook before launching any real QM/MM simulation!*

---

## Step 1: The QM Region Size Convergence Test

Never guess your QM region size and hope for the best — **test it systematically!**

- **Minimal QM shell (~30–50 atoms):** Reacting substrate + catalytic residues directly making/breaking bonds (or the chromophore itself).
- **Medium QM shell (~80–120 atoms):** Add the **1st shell of direct hydrogen-bond partners** and any coordinated metal ions ($\text{Mg}^{2+}, \text{Zn}^{2+}, \text{Fe}$).
- **Large QM shell (~150–250 atoms):** Add key **2nd-shell** charged side chains and check if your target observable ($\Delta E^\ddagger$ or $\lambda_{\max}$) stops changing!

> **Convergence Rule of Thumb:** Once adding the next shell of residues shifts your barrier by **$< 1\text{ kcal/mol}$** (or $\lambda_{\max}$ by **$< 0.05\text{ eV}$**), your QM region is converged!

---

## Step 2: Sanity-Check Your Chemistry Before Running!

Nine out of ten "mystery SCF failures" come from simple chemical setup mistakes:

- **Protonation states at pH 7:** Check every **Histidine** (`HID`/`HIE`/`HIP`), **Asp/Glu**, and **Lys/Arg** near the active site (use PROPKA or experimental pKa values!).
- **Total charge & spin multiplicity:** Count every electron carefully! An odd number of electrons **cannot** be a closed-shell singlet ($2S+1 = 1$) — check metal oxidation states (e.g., $\text{Fe}^{2+}$ vs. $\text{Fe}^{3+}$)!
- **Clean link-atom cuts:** Always cut **nonpolar single $\text{C–C}$ bonds** (like $\text{C}_\alpha\text{–C}_\beta$), far from the reacting atoms — **never** cut a double bond, aromatic ring, or polar peptide $\text{C–N}$ bond!

> **30-Second Habit:** Always open your `.xyz` QM region in a 3D viewer (VMD / PyMOL / Avogadro) *before* burning GPU hours!

---

## Step 3: Choosing Your Method & Speed–Accuracy Budget

Match the quantum recipe to the stage of your study (smart **multi-level** strategy!):

| Stage of Study | Recommended QM Method | Why It Wins |
|---|---|---|
| **QM/MM MD & Umbrella Sampling** | **GGA + D3** (e.g., `PBE-D3` in LIO/AMBER) | Fast enough for **20 windows × 15 ps** on GPUs with solid geometries & sampling |
| **Accurate Barrier Refinement** | **Hybrid + D3** (e.g., `B3LYP-D3`, `PBE0-D3`, `wB97X-D`) | Fixes GGA's habit of underestimating reaction barriers by $2\text{–}5\text{ kcal/mol}$! |
| **Excited States / UV–Vis Color** | **Range-Separated Hybrid TD-DFT** (`CAM-B3LYP`, `wB97X-D`) | Avoids spurious charge-transfer errors in chromophores & proteins |

- **Non-negotiable rule:** Always include **dispersion (`-D3`)**! Without it, aromatic rings and active-site pockets lose sticky van der Waals attractions!

---

## Step 4: Validate Against Experimental Reality!

A simulation is only as trustworthy as its connection to real laboratory measurements:

- **Structure Check:** Do your QM/MM active-site bond lengths and H-bond distances match the **X-ray or cryo-EM structure** (within $\sim 0.05\text{–}0.1\text{ Å}$)?
- **Spectroscopy Check:** Does your TD-DFT absorption peak $\lambda_{\max}$ (or IR stretching shift) match **experimental UV–Vis / IR spectra**?
- **Kinetics Check:** Convert experimental enzyme turnover rate $k_{\text{cat}}$ into an experimental barrier $\Delta G^\ddagger_{\text{exp}}$ (remember: $\pm 1.4\text{ kcal/mol} \approx 10\times$ in rate!).
- **Mutant Control (Gold Standard!):** Mutate a key active-site residue (e.g., Asp $\to$ Asn) in your simulation and verify that your predicted **$\Delta\Delta G^\ddagger$** matches the lab mutant!

---

## Five Classic QM/MM Traps (and How to Dodge Them!)

| Classic Trap | What Goes Wrong | Instant Fix |
|---|---|---|
| **1. Cutting a peptide bond** | Link-atom H breaks amide resonance & ruins electrostatics | Cut only nonpolar single $\text{C}_\alpha\text{–C}_\beta$ bonds |
| **2. Over-polarized link neighbor** | Nearby MM charge pulls QM electron cloud unnaturally | Zero/redistribute the closest MM bond charges (`Z1`/`Z2` scheme) |
| **3. Zero MM equilibration** | Trapped crystal artifacts bias the entire QM/MM PMF | Always relax for **50–100 ns** with classical MM first |
| **4. Forgetting D3 dispersion** | Active-site substrates drift apart or barriers skew | Turn on Grimme **DFT-D3** every time |
| **5. Single-snapshot heroics** | One static $0\text{ K}$ barrier ignores entropy & water flips | Sample multiple conformations or compute a **$300\text{ K}$ PMF** |

---

## Quick Check #3: Design a Real QM/MM Study!

<div class="gold">

**Scenario:** Your advisor asks you to compute the fluorescence color ($\lambda_{\max}$) of **Green Fluorescent Protein (GFP)** in water using QM/MM. Make 3 quick design choices:

1. **QM Region:** Should you include *only* the GFP chromophore ring, or also test adding its immediate **1st-shell H-bond partners** (like Glu222 and a bridging water)?
2. **Embedding:** Mechanical Embedding or **Electrostatic Embedding**?
3. **Sampling:** Should you compute TD-DFT on **1 frozen crystal snapshot**, or average over **20–50 snapshots** pulled from a $300\text{ K}$ MD trajectory?

</div>

**Take 10 seconds!**

- **1.** Start with the chromophore, then **definitely test +1st-shell H-bond partners** — H-bonding strongly shifts GFP's absorption/emission!
- **2.** **Electrostatic Embedding** — you need the protein pocket's electric field to polarize the chromophore!
- **3.** **Average over 20–50 thermal snapshots!** That naturally produces the realistic broadened absorption band shape at $300\text{ K}$!

---

<!-- _class: part -->

# Part 4
## Grand Graduation & Launchpad into `classes/intro/`

*Look how far you have come across all 18 classes — you are ready for the deep dive!*

---

## Your Complete 18-Class Journey $\longrightarrow$ `classes/intro/`

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrGrad" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#005A64"/>
    </marker>
  </defs>
  <text x="172" y="21" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">Foundations Course (Classes 01–18)</text>
  <text x="625" y="21" font-size="13.5" font-weight="700" fill="#8C1515" text-anchor="middle">Advanced LIO Course (classes/intro/ L01–L10)</text>
  <rect x="20" y="32" width="304" height="46" rx="7" fill="#F4F9F9" stroke="#005A64" stroke-width="1.8"/>
  <text x="172" y="51" font-size="12.5" font-weight="700" fill="#005A64" text-anchor="middle">Part I (01–04): Classical MM &amp; MD</text>
  <text x="172" y="68" font-size="11" fill="#5B6B6D" text-anchor="middle">PES, Force Fields, Minimizers, Verlet MD</text>
  <rect x="20" y="86" width="304" height="46" rx="7" fill="#F4F9F9" stroke="#005A64" stroke-width="1.8"/>
  <text x="172" y="105" font-size="12.5" font-weight="700" fill="#005A64" text-anchor="middle">Part II (05–08): Minimal QM &amp; LIO Intro</text>
  <text x="172" y="122" font-size="11" fill="#5B6B6D" text-anchor="middle">Waves, Orbitals, Spin, DFT Intuition, LIO Files</text>
  <rect x="20" y="140" width="304" height="46" rx="7" fill="#F4F9F9" stroke="#006B76" stroke-width="1.8"/>
  <text x="172" y="159" font-size="12.5" font-weight="700" fill="#006B76" text-anchor="middle">Part III (09–13): Practical QC &amp; Reactions</text>
  <text x="172" y="176" font-size="11" fill="#5B6B6D" text-anchor="middle">Basis Sets, SCF, DFT-D3, IR &amp; Reactions</text>
  <rect x="20" y="194" width="304" height="46" rx="7" fill="#FDF9EE" stroke="#B8860B" stroke-width="2.2"/>
  <text x="172" y="213" font-size="12.5" font-weight="700" fill="#B8860B" text-anchor="middle">Part IV (14–18): QM/MM Mastery</text>
  <text x="172" y="230" font-size="11" fill="#5B6B6D" text-anchor="middle">Embedding, Links, Solvation, PMF &amp; TD-DFT</text>
  <rect x="450" y="32" width="350" height="46" rx="7" fill="#FDF4F4" stroke="#8C1515" stroke-width="1.6"/>
  <text x="625" y="51" font-size="12.5" font-weight="700" fill="#8C1515" text-anchor="middle">L01–L04: Kohn–Sham, GTOs, Integrals &amp; RI-J</text>
  <text x="625" y="68" font-size="11" fill="#5B6B6D" text-anchor="middle">Variational DFT, Cartesian basis, Obara–Saika, GPU RI-J</text>
  <rect x="450" y="86" width="350" height="46" rx="7" fill="#FDF4F4" stroke="#8C1515" stroke-width="1.6"/>
  <text x="625" y="105" font-size="12.5" font-weight="700" fill="#8C1515" text-anchor="middle">L05–L07: Grids, PBE XC &amp; DIIS SCF</text>
  <text x="625" y="122" font-size="11" fill="#5B6B6D" text-anchor="middle">Becke–Lebedev quadrature, PBE, Pulay DIIS &amp; EDIIS</text>
  <rect x="450" y="140" width="350" height="46" rx="7" fill="#FDF4F4" stroke="#8C1515" stroke-width="1.6"/>
  <text x="625" y="159" font-size="12.5" font-weight="700" fill="#8C1515" text-anchor="middle">L08: Analytical Forces, QM/MM, ECP &amp; D3</text>
  <text x="625" y="176" font-size="11" fill="#5B6B6D" text-anchor="middle">Pulay gradients, AMBER electrostatic coupling, DFT-D3</text>
  <rect x="450" y="194" width="350" height="46" rx="7" fill="#FDF4F4" stroke="#8C1515" stroke-width="1.6"/>
  <text x="625" y="213" font-size="12.5" font-weight="700" fill="#8C1515" text-anchor="middle">L09–L10: TD-DFT, Ehrenfest, CDFT &amp; GPU/JAX</text>
  <text x="625" y="230" font-size="11" fill="#5B6B6D" text-anchor="middle">Delta-kick spectra, Casida, Marcus ET &amp; lio_jax design</text>
  <line x1="324" y1="55" x2="444" y2="158" stroke="#005A64" stroke-width="1.7" marker-end="url(#arrGrad)"/>
  <line x1="324" y1="109" x2="444" y2="55" stroke="#005A64" stroke-width="1.7" marker-end="url(#arrGrad)"/>
  <line x1="324" y1="163" x2="444" y2="109" stroke="#005A64" stroke-width="1.7" marker-end="url(#arrGrad)"/>
  <line x1="324" y1="217" x2="444" y2="165" stroke="#005A64" stroke-width="1.7" marker-end="url(#arrGrad)"/>
  <line x1="324" y1="217" x2="444" y2="217" stroke="#005A64" stroke-width="1.7" marker-end="url(#arrGrad)"/>
</svg>

---

## Bridge Table A: Foundations $\longrightarrow$ `classes/intro/` (L01–L05)

Every single mathematical lecture in `classes/intro/` now connects straight to physical intuition you already own:

| Advanced Lecture (`classes/intro/`) | Unlocked By Foundations | Exact LIO Math & GPU Code Waiting for You |
|---|---|---|
| **L01: Many-Body to Kohn–Sham** | Parts II–III (Waves, Spin, DFT) | Hohenberg–Kohn proof, Slater determinants, RKS/UKS (`SCF.f90`) |
| **L02: Gaussian Basis & LinAlg** | Parts II–III (Orbitals & Basis) | Cartesian $(s,p,6d)$ basis, Cholesky/Löwdin orthogonalization |
| **L03: Analytic Integrals** | Part III (Gaussian blobs) | Gaussian Product Theorem, Boys $F_m(T)$, Obara–Saika recurrences |
| **L04: Density Fitting (RI-J)** | Part II–III (Cloud repulsion) | Breaking $O(M^4)$ via auxiliary fitting basis & GPU VRAM streaming |
| **L05: Molecular Quadrature** | Part II–III (3D XC grid) | Becke fuzzy cells, Lebedev spheres, GPU `8.0 Bohr` cube pruning |

---

## Bridge Table B: Foundations $\longrightarrow$ `classes/intro/` (L06–L10)

| Advanced Lecture (`classes/intro/`) | Unlocked By Foundations | Exact LIO Math & GPU Code Waiting for You |
|---|---|---|
| **L06: Exchange–Correlation** | Part III (DFT Ladder) | Exact PBE derivation, spin scaling, FP32 CUDA kernels (`g2g/`) |
| **L07: SCF & DIIS Optimization** | Parts I–III (Opt & SCF) | Charge sloshing, Pulay DIIS (`ndiis = 15`), EDIIS/ADIIS, ASPC |
| **L08: Forces, QM/MM, ECP & D3** | Parts I & IV (MM + QM/MM) | Hellmann–Feynman & Pulay forces, AMBER embedding, Grimme D3 |
| **L09: TD-DFT & Ehrenfest** | Parts I & IV (MD + Class 18!) | Magnus–BCH electron propagation (`timedep = 1`), delta-kick UV–Vis |
| **L10: CDFT, TB-DFT & Co-Design** | Parts II–IV (Full LIO stack) | Constrained DFT, electron transport, Mulliken/Fukui, `py/lio_jax/` |

---

## Graduation Self-Check: Are You Ready for `classes/intro/`?

Check how many of these you can now explain to a friend over coffee in 2 plain-English sentences:

- [ ] **Classical World:** How a Potential Energy Surface, AMBER force field, and Velocity Verlet MD work together.
- [ ] **Quantum & DFT:** What orbitals, HOMO/LUMO, the SCF loop, and the DFT exchange–correlation recipe really do.
- [ ] **Hybrid QM/MM:** Why Electrostatic Embedding, Link Atoms, and QM-size convergence tests are essential for enzymes.
- [ ] **Free Energy & Rare Events:** Why $300\text{ K}$ PMFs differ from $0\text{ K}$ energies, and how Umbrella Sampling + WHAM conquer the timescale wall.
- [ ] **Light & Color:** What the Franck–Condon vertical jump, Conical Intersections, TD-DFT, and Solvatochromism mean.
- [ ] **Study Design:** How to design, sanity-check, and validate a real AMBER + LIO QM/MM calculation!

> **Checked 5 or 6 boxes?** You have officially graduated from *Foundations of Molecular Modeling*!

---

## Congratulations, Graduate! Your Next Steps in LIO

You started with zero chemistry and zero quantum mechanics — and now you speak the full language of **modern computational chemistry, QM/MM, free energy, and photochemistry!**

### Ready to Dive Under the Hood?
1. **Open the Advanced Course:** Start with `classes/intro/01_many_body_to_kohn_sham.md` (same airy, visual style — now with the exact derivations and CUDA/JAX code inside LIO!).
2. **Try Your First Hands-On LIO Test:** Inspect `test/LIO_test/00_agua/` and `test/LIO_test/03_fosfatoQMMM/` — every flag (`natom`, `nsol`, `charge`, `iexch`, `timedep`) now makes total sense!
3. **Keep Building Intuition:** Whenever a matrix equation looks dense in `classes/intro/`, jump back to the matching Foundations picture — the physics never changes!

> **Welcome to `classes/intro/` — Lecture 01!** Happy simulating!
