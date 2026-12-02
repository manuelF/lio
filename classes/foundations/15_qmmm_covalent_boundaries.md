---
marp: true
theme: default
paginate: true
math: mathjax
size: 16:9
header: "Foundations of Molecular Modeling — Class 15: QM/MM Covalent Boundaries & Link Atoms"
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

# Class 15
## QM/MM Foundations II: Cutting Across Covalent Bonds

**Foundations of Molecular Modeling** · Part IV: The Basis of QM/MM Methods

*Golden Cutting Rules, Link Atoms, Force Projection & Fixing the M1 Overpolarization Bug*

---

## Today's Roadmap: Surgical Precision at the QM/MM Seam

In Class 14 we learned how QM and MM talk across empty space. Today we tackle the trickiest real-world problem in enzyme modeling: **cutting right through a covalent bond!**

1. **The Surgical Dilemma & 4 Golden Rules:** Which protein bonds are safe to slice — and which are forbidden!
2. **The Link-Atom Method (AMBER & LIO):** Capping the cut with a dummy Hydrogen (`L`) and projecting forces cleanly with zero extra coordinates.
3. **The #1 Boundary Bug (Overpolarization):** Why `M1`'s point charge acts like a giant magnet — and 3 clever ways to tame it.
4. **Beyond Link Atoms + Mini Python Lab:** Frozen orbitals, pseudobonds, and a 16-line NumPy check of link-atom forces!

---

<!-- _class: part -->

# Part 1
## The Surgical Dilemma & The 4 Golden Rules

*When your reactive amino acid is covalently glued to a 50,000-atom protein!*

---

## The Surgical Dilemma: Enzymes Are Covalently Glued!

Imagine modeling a catalytic **Serine** or **Histidine** inside an enzyme active site:

- The reacting side chain sits right in the spotlight — it **must** be inside the **QM region**.
- Yet that side chain is **covalently bolted** to the protein backbone, which belongs to the huge **MM region**!
- You cannot put the entire 400-residue protein into DFT — so you have no choice: **your QM/MM border must slice right across a covalent bond!**

<div class="warn">

**The Danger:** If you simply chop a $\text{C}-\text{C}$ bond in half and walk away, the QM carbon is left with a severed, unpaired electron — an angry **free radical** with totally fake chemistry!

</div>

---

## Naive Cut vs. Cleanly Capped QM/MM Boundary

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="14" y="12" width="382" height="226" rx="10" fill="#FDF4F4" stroke="#8C1515" stroke-width="2"/>
  <text x="205" y="38" font-size="14" font-weight="700" fill="#8C1515" text-anchor="middle">Naive Uncapped Cut (Disaster!)</text>
  <rect x="34" y="56" width="170" height="112" rx="8" fill="#FFFFFF" stroke="#005A64" stroke-width="1.6" stroke-dasharray="6,4"/>
  <text x="119" y="76" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">QM Side Chain</text>
  <rect x="226" y="56" width="152" height="112" rx="8" fill="#F4F9F9" stroke="#5B6B6D" stroke-width="1.6"/>
  <text x="302" y="76" font-size="11.5" font-weight="700" fill="#5B6B6D" text-anchor="middle">MM Backbone</text>
  <line x1="68" y1="124" x2="146" y2="124" stroke="#005A64" stroke-width="4"/>
  <line x1="276" y1="124" x2="348" y2="124" stroke="#5B6B6D" stroke-width="4"/>
  <line x1="215" y1="52" x2="215" y2="174" stroke="#8C1515" stroke-width="2.2" stroke-dasharray="5,4"/>
  <circle cx="68" cy="124" r="15" fill="#006B76"/>
  <text x="68" y="128" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">OH</text>
  <circle cx="146" cy="124" r="17" fill="#005A64"/>
  <text x="146" y="129" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Cβ</text>
  <circle cx="176" cy="116" r="5" fill="#8C1515"/>
  <text x="176" y="148" font-size="10.5" font-weight="700" fill="#8C1515" text-anchor="middle">radical!</text>
  <circle cx="276" cy="124" r="17" fill="#5B6B6D"/>
  <text x="276" y="129" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Cα</text>
  <circle cx="348" cy="124" r="14" fill="#5B6B6D"/>
  <text x="348" y="128" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">N</text>
  <text x="205" y="198" font-size="12" font-weight="700" fill="#8C1515" text-anchor="middle">Dangling unpaired electron (wrong spin!)</text>
  <text x="205" y="218" font-size="11.5" fill="#2E2D29" text-anchor="middle">SCF fights to converge &amp; active site reacts wrongly</text>
  <rect x="424" y="12" width="382" height="226" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="2"/>
  <text x="615" y="38" font-size="14" font-weight="700" fill="#005A64" text-anchor="middle">Cleanly Capped Cut (Happy QM!)</text>
  <rect x="444" y="56" width="188" height="112" rx="8" fill="#FDF9EE" stroke="#B8860B" stroke-width="1.8" stroke-dasharray="6,4"/>
  <text x="538" y="76" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="middle">Closed-Shell QM Region</text>
  <rect x="652" y="56" width="136" height="112" rx="8" fill="#FFFFFF" stroke="#5B6B6D" stroke-width="1.6"/>
  <text x="720" y="76" font-size="11.5" font-weight="700" fill="#5B6B6D" text-anchor="middle">MM Backbone</text>
  <line x1="478" y1="124" x2="544" y2="124" stroke="#005A64" stroke-width="4"/>
  <line x1="544" y1="124" x2="604" y2="124" stroke="#B8860B" stroke-width="4"/>
  <line x1="604" y1="124" x2="692" y2="124" stroke="#5B6B6D" stroke-width="2.5" stroke-dasharray="4,4"/>
  <line x1="692" y1="124" x2="758" y2="124" stroke="#5B6B6D" stroke-width="4"/>
  <circle cx="478" cy="124" r="15" fill="#006B76"/>
  <text x="478" y="128" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">OH</text>
  <circle cx="544" cy="124" r="17" fill="#005A64"/>
  <text x="544" y="129" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Cβ</text>
  <circle cx="604" cy="124" r="13" fill="#B8860B"/>
  <text x="604" y="128" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">L</text>
  <circle cx="692" cy="124" r="17" fill="#5B6B6D"/>
  <text x="692" y="129" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Cα</text>
  <circle cx="758" cy="124" r="14" fill="#5B6B6D"/>
  <text x="758" y="128" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">N</text>
  <text x="615" y="198" font-size="12" font-weight="700" fill="#005A64" text-anchor="middle">Dummy H cap (L) restores a clean closed shell!</text>
  <text x="615" y="218" font-size="11.5" fill="#2E2D29" text-anchor="middle">Side chain stays electronically natural &amp; stable</text>
</svg>

---

## The 4 Golden Rules of Where to Cut (Rules 1 & 2)

Before capping any bond, you must choose **where to place the scissors**. Follow these first two golden rules strictly:

- **Golden Rule 1 — Cut ONLY nonpolar single $\text{C}-\text{C}$ bonds!**
  - Classic favorite in proteins: the aliphatic $\text{C}_\alpha-\text{C}_\beta$ single bond separating the backbone from an amino acid side chain.
  - Because both carbons have similar electronegativity, replacing $\text{C}_\alpha$ with an H cap barely perturbs the local bond polarity.

- **Golden Rule 2 — NEVER cut double bonds, aromatic rings, or conjugated $\pi$ systems!**
  - Delocalized $\pi$ electrons flow across the entire ring or double bond (like Histidine, Tyrosine, or heme) — slicing them breaks resonance everywhere!

---

## The 4 Golden Rules of Where to Cut (Rules 3 & 4)

The next two golden rules protect the chemistry of your active site and keep DFT happy:

- **Golden Rule 3 — NEVER cut polar peptide bonds ($\text{C}-\text{N}$) or bonds right next to the reacting atom!**
  - Peptide amide bonds carry partial double-bond character and strong dipoles.
  - Keep every boundary cut at least **2–3 covalent bonds away** from any bond that is breaking or forming!

- **Golden Rule 4 — Keep the QM region chemically sensible!**
  - Verify that the capped QM atoms have a clean **integer total charge** (e.g., `0`, `-1`, `+1`) and a realistic **closed-shell (or known open-shell) spin state**.

> **Rule of thumb:** Treat your QM region as a real standalone molecule — if it would look bizarre in an organic chemistry textbook, move the cut!

---

## Amino Acid Anatomy: Good Cuts vs. Forbidden Cuts

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="14" y="10" width="792" height="230" rx="10" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.8"/>
  <text x="410" y="34" font-size="14" font-weight="700" fill="#005A64" text-anchor="middle">Peptide Backbone + Serine Side Chain: Where Do the Scissors Go?</text>
  <line x1="76" y1="176" x2="154" y2="176" stroke="#5B6B6D" stroke-width="4"/>
  <line x1="154" y1="176" x2="246" y2="176" stroke="#8C1515" stroke-width="4"/>
  <line x1="246" y1="176" x2="346" y2="176" stroke="#5B6B6D" stroke-width="4"/>
  <line x1="346" y1="176" x2="450" y2="176" stroke="#5B6B6D" stroke-width="4"/>
  <line x1="450" y1="172" x2="450" y2="112" stroke="#8C1515" stroke-width="3.2"/>
  <line x1="458" y1="172" x2="458" y2="112" stroke="#8C1515" stroke-width="3.2"/>
  <line x1="454" y1="176" x2="554" y2="176" stroke="#8C1515" stroke-width="4"/>
  <line x1="554" y1="176" x2="640" y2="176" stroke="#5B6B6D" stroke-width="4"/>
  <line x1="346" y1="176" x2="346" y2="96" stroke="#005A64" stroke-width="4.5"/>
  <line x1="346" y1="96" x2="262" y2="70" stroke="#8C1515" stroke-width="4"/>
  <line x1="262" y1="70" x2="196" y2="70" stroke="#006B76" stroke-width="3.5"/>
  <circle cx="154" cy="176" r="16" fill="#5B6B6D"/>
  <text x="154" y="181" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">C</text>
  <circle cx="246" cy="176" r="16" fill="#5B6B6D"/>
  <text x="246" y="181" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">N</text>
  <circle cx="346" cy="176" r="18" fill="#5B6B6D"/>
  <text x="346" y="181" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Cα</text>
  <circle cx="454" cy="176" r="16" fill="#5B6B6D"/>
  <text x="454" y="181" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">C</text>
  <circle cx="454" cy="100" r="15" fill="#8C1515"/>
  <text x="454" y="105" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">O</text>
  <circle cx="554" cy="176" r="16" fill="#5B6B6D"/>
  <text x="554" y="181" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">N</text>
  <circle cx="346" cy="96" r="18" fill="#005A64"/>
  <text x="346" y="101" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Cβ</text>
  <circle cx="262" cy="70" r="16" fill="#006B76"/>
  <text x="262" y="75" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Oγ</text>
  <circle cx="196" cy="70" r="12" fill="#B8860B"/>
  <text x="196" y="74" font-size="10.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">H</text>
  <line x1="308" y1="138" x2="386" y2="138" stroke="#005A64" stroke-width="3" stroke-dasharray="6,4"/>
  <rect x="394" y="125" width="132" height="26" rx="5" fill="#005A64"/>
  <text x="460" y="142" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">GOOD CUT (Cα–Cβ)</text>
  <text x="200" y="162" font-size="15" font-weight="700" fill="#8C1515" text-anchor="middle">✕</text>
  <text x="200" y="214" font-size="11" font-weight="700" fill="#8C1515" text-anchor="middle">NO: polar peptide C–N</text>
  <text x="504" y="162" font-size="15" font-weight="700" fill="#8C1515" text-anchor="middle">✕</text>
  <text x="512" y="214" font-size="11" font-weight="700" fill="#8C1515" text-anchor="middle">NO: polar peptide C–N</text>
  <text x="492" y="104" font-size="11" font-weight="700" fill="#8C1515">✕ NO: C=O double bond</text>
  <text x="304" y="64" font-size="15" font-weight="700" fill="#8C1515" text-anchor="middle">✕</text>
  <text x="128" y="105" font-size="11" font-weight="700" fill="#8C1515" text-anchor="middle">NO: polar &amp; too close</text>
  <text x="128" y="119" font-size="11" font-weight="700" fill="#8C1515" text-anchor="middle">to reacting O–H!</text>
  <rect x="650" y="64" width="140" height="72" rx="8" fill="#FDF9EE" stroke="#B8860B" stroke-width="1.6"/>
  <text x="720" y="86" font-size="11.5" font-weight="700" fill="#B8860B" text-anchor="middle">Active Site Tip</text>
  <text x="720" y="105" font-size="11" fill="#2E2D29" text-anchor="middle">Cut Cα–Cβ turns</text>
  <text x="720" y="122" font-size="11" fill="#2E2D29" text-anchor="middle">Serine into CH3OH!</text>
</svg>

---

## Quick Check #1 (Pause & Think)

<div class="gold">

**Question:** You are modeling a catalytic **Histidine** residue whose aromatic imidazole ring abstracts a proton during an enzyme reaction. Which bond should you cut?

1. The backbone peptide $\text{C}-\text{N}$ bond next to Histidine.
2. One of the $\text{C}=\text{C}$ bonds inside the imidazole ring.
3. The nonpolar $\text{C}_\alpha-\text{C}_\beta$ single bond linking the side chain to the backbone.

</div>

**Think for 10 seconds!**

- **Option 3 ($\text{C}_\alpha-\text{C}_\beta$) is the clear winner!**
- Option 1 slices a polar amide bond (Rule 3), and Option 2 destroys the aromatic $\pi$ ring right at the reaction center (Rule 2). Cutting $\text{C}_\alpha-\text{C}_\beta$ turns the capped QM Histidine into clean, happy **4-methylimidazole**!

---

<!-- _class: part -->

# Part 2
## Solution #1: The Link-Atom Method

*Used every day in AMBER, GROMACS, and LIO (`03_fosfatoQMMM`!)*

---

## Meet the Link Atom (`L`): A Tiny Hydrogen Cap

Let's name the four characters right at the covalent boundary:

- **`Q1`:** The last **QM** atom before the cut (e.g., $\text{C}_\beta$).
- **`M1`:** The first **MM** atom just across the cut (e.g., $\text{C}_\alpha$).
- **`M2`:** The **MM** neighbors bonded to `M1`.
- **`L`:** A dummy **Hydrogen link atom** placed straight along the `Q1`–`M1` bond vector at a fixed fraction $g \approx 0.72$:

$$\mathbf{R}_L = \mathbf{R}_{Q1} + g\,(\mathbf{R}_{M1} - \mathbf{R}_{Q1})$$

> Since a typical $\text{C}-\text{C}$ bond is $1.53\text{ Å}$ and $0.72 \times 1.53 \approx 1.10\text{ Å}$, the H cap `L` sits at the exact natural length of a $\text{C}-\text{H}$ bond!

---

## Zero Extra Degrees of Freedom: Force Projection!

Wait — if we add a dummy Hydrogen atom `L`, did we just invent a fake extra atom that can bounce around during Molecular Dynamics?

- **No!** Because $\mathbf{R}_L$ is locked geometrically to `Q1` and `M1`, `L` has **zero independent degrees of freedom** (no mass and no velocity of its own!).
- During the QM step, DFT computes a real quantum force $\mathbf{F}_L$ on `L`.
- By the elementary **chain rule**, that force splits cleanly onto real `Q1` and real `M1`:

$$\mathbf{F}_{Q1}^{\text{add}} = (1 - g)\,\mathbf{F}_L, \qquad \mathbf{F}_{M1}^{\text{add}} = g\,\mathbf{F}_L$$

- Notice $(1 - g)\mathbf{F}_L + g\mathbf{F}_L = \mathbf{F}_L$: **total force and momentum are conserved 100%!**

---

## Visualizing Link-Atom Placement & Force Projection

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <defs>
    <marker id="arrTeal15" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#005A64"/>
    </marker>
    <marker id="arrGold15" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#B8860B"/>
    </marker>
    <marker id="arrRed15" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#8C1515"/>
    </marker>
  </defs>
  <rect x="14" y="10" width="792" height="230" rx="10" fill="#FFFFFF" stroke="#D5E6E8" stroke-width="1.8"/>
  <rect x="28" y="24" width="430" height="202" rx="10" fill="#F4F9F9" stroke="#005A64" stroke-width="1.6" stroke-dasharray="7,4"/>
  <text x="118" y="46" font-size="12.5" font-weight="700" fill="#005A64">QM Region (DFT)</text>
  <rect x="476" y="24" width="316" height="202" rx="10" fill="#FAF9F5" stroke="#5B6B6D" stroke-width="1.5"/>
  <text x="708" y="46" font-size="12.5" font-weight="700" fill="#5B6B6D">MM Region</text>
  <line x1="92" y1="142" x2="210" y2="142" stroke="#005A64" stroke-width="4.5"/>
  <line x1="210" y1="142" x2="426" y2="142" stroke="#B8860B" stroke-width="4.5"/>
  <line x1="426" y1="142" x2="510" y2="142" stroke="#8C1515" stroke-width="3" stroke-dasharray="5,4"/>
  <line x1="510" y1="142" x2="646" y2="112" stroke="#5B6B6D" stroke-width="4"/>
  <line x1="510" y1="142" x2="646" y2="174" stroke="#5B6B6D" stroke-width="4"/>
  <circle cx="92" cy="142" r="18" fill="#006B76"/>
  <text x="92" y="147" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">Q2</text>
  <circle cx="210" cy="142" r="20" fill="#005A64"/>
  <text x="210" y="147" font-size="12.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">Q1</text>
  <circle cx="426" cy="142" r="15" fill="#B8860B"/>
  <text x="426" y="147" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">L</text>
  <circle cx="510" cy="142" r="20" fill="#5B6B6D"/>
  <text x="510" y="147" font-size="12.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">M1</text>
  <circle cx="646" cy="112" r="17" fill="#5B6B6D"/>
  <text x="646" y="117" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">M2</text>
  <circle cx="646" cy="174" r="17" fill="#5B6B6D"/>
  <text x="646" y="179" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">M2</text>
  <line x1="426" y1="122" x2="426" y2="54" stroke="#B8860B" stroke-width="3.2" marker-end="url(#arrGold15)"/>
  <text x="404" y="76" font-size="12.5" font-weight="700" fill="#B8860B" text-anchor="end">F_L (100%)</text>
  <line x1="210" y1="118" x2="210" y2="86" stroke="#005A64" stroke-width="3" marker-end="url(#arrTeal15)"/>
  <text x="210" y="76" font-size="12" font-weight="700" fill="#005A64" text-anchor="middle">(1 − g) F_L = 28%</text>
  <line x1="510" y1="118" x2="510" y2="66" stroke="#8C1515" stroke-width="3" marker-end="url(#arrRed15)"/>
  <text x="546" y="76" font-size="12" font-weight="700" fill="#8C1515" text-anchor="start">g F_L = 72%</text>
  <line x1="210" y1="186" x2="426" y2="186" stroke="#005A64" stroke-width="1.6"/>
  <text x="318" y="204" font-size="11.5" font-weight="700" fill="#005A64" text-anchor="middle">R(Q1–L) ≈ 1.10 Å  (g = 0.72)</text>
  <line x1="426" y1="186" x2="510" y2="186" stroke="#8C1515" stroke-width="1.8"/>
  <text x="468" y="204" font-size="11.5" font-weight="700" fill="#8C1515" text-anchor="middle">0.43 Å!</text>
  <text x="720" y="150" font-size="11.5" fill="#5B6B6D" text-anchor="middle">Total C–C</text>
  <text x="720" y="166" font-size="11.5" font-weight="700" fill="#2E2D29" text-anchor="middle">1.53 Å</text>
</svg>

---

## Which MM Bonded Terms Stay vs. Go Across the Border?

To avoid **double counting** (or leaving a floppy broken hinge!), additive QM/MM follows one clean rule: **keep every classical MM spring that touches at least one MM atom!**

| Bonded Term | Example Atoms | Kept in MM Force Field? | Who Controls It? |
|---|---|---|---|
| **Pure QM bond / angle** | `Q2–Q1`, `Q3–Q2–Q1` | **No (deleted!)** | Pure **QM (DFT)** handles it! |
| **Boundary bond** | `Q1–M1` | **Yes (kept!)** | Classical MM spring holds `Q1`–`M1` at $1.53\text{ Å}$ |
| **Boundary angles** | `Q2–Q1–M1`, `Q1–M1–M2` | **Yes (kept!)** | Keeps the side chain bent naturally |
| **Boundary dihedrals** | `Q2–Q1–M1–M2` | **Yes (kept!)** | Controls side-chain rotation cleanly |
| **Pure MM terms** | `M1–M2`, `M2–M1–M2` | **Yes (kept!)** | Pure **MM (AMBER)** as usual |

> **Remember:** The dummy link atom `L` has **zero** MM bonded terms — it exists *only* inside the QM calculation!

---

## Quick Check #2 (Pause & Think)

<div class="gold">

**Question:** Suppose your link atom sits at $g = 0.72$ along a `Q1`–`M1` bond, and DFT reports a quantum force $\mathbf{F}_L = (10, 0, 0)\text{ kcal/(mol·Å)}$ on `L`.

1. How much projected force gets added to `Q1` vs. `M1`?
2. Why does `M1` receive the *larger* share of the force even though `L` is chemically bonded to `Q1`?

</div>

**Think for 10 seconds!**

- **1.** `Q1` gets $(1 - 0.72) \times 10 = \mathbf{2.8}\text{ kcal/(mol·Å)}$, and `M1` gets $0.72 \times 10 = \mathbf{7.2}\text{ kcal/(mol·Å)}$! (Sum = $10.0$ — exact!)
- **2.** Picture a **seesaw / lever arm**: `L` sits much closer to `M1` ($0.43\text{ Å}$) than to `Q1` ($1.10\text{ Å}$), so moving `M1` moves `L` more strongly than moving `Q1` does!

---

<!-- _class: part -->

# Part 3
## The #1 Boundary Bug: Overpolarization by `M1`!

*Why a single MM partial charge 0.43 Å away can wreck your entire QM active site*

---

## Danger at 0.43 Å: The Overpolarization Trap

Look back at the geometry we just drew for `Q1`–`L`---`M1`:

- The real `Q1`–`M1` carbon bond is $1.53\text{ Å}$, and the H cap `L` sits $1.10\text{ Å}$ from `Q1`.
- That puts the QM link atom `L` **only $0.43\text{ Å}$ away from `M1`**!
- In Electrostatic Embedding (Class 14), `M1` carries a bare MM point charge $q_{M1}$ — and Coulomb's $1/r$ potential **explodes** at $r = 0.43\text{ Å}$!

<div class="warn">

**The Bug:** `M1`'s bare point charge acts like a giant magnet sitting practically *inside* the QM electron cloud — yanking electrons artificially onto `L` (or pushing them away) and distorting reaction barriers by **5–15 kcal/mol**!

</div>

---

## Why Bare Point Charges Spike at Short Range

<svg viewBox="0 0 820 250" style="width:100%; max-height:255px; display:block; margin:8px auto;">
  <rect x="14" y="10" width="792" height="230" rx="10" fill="#FFFFFF" stroke="#D5E6E8" stroke-width="1.6"/>
  <text x="430" y="30" font-size="13.5" font-weight="700" fill="#005A64" text-anchor="middle">Electrostatic Potential Near M1: Bare Point Charge vs. Gaussian-Blurred Charge</text>
  <line x1="95" y1="205" x2="768" y2="205" stroke="#2E2D29" stroke-width="1.8"/>
  <line x1="95" y1="36" x2="95" y2="205" stroke="#2E2D29" stroke-width="1.8"/>
  <line x1="149.6" y1="38" x2="149.6" y2="205" stroke="#B8860B" stroke-width="2" stroke-dasharray="5,4"/>
  <rect x="155" y="42" width="176" height="24" rx="4" fill="#FDF9EE" stroke="#B8860B" stroke-width="1.2"/>
  <text x="243" y="58" font-size="11" font-weight="700" fill="#B8860B" text-anchor="middle">Link atom L sits here (0.43 Å!)</text>
  <polyline points="95.0,36.0 104.0,62.9 113.0,82.4 122.0,97.2 130.9,108.8 139.9,118.2 148.9,125.8 157.9,132.3 166.9,137.8 175.9,142.5 184.9,146.6 193.9,150.1 202.8,153.3 211.8,156.1 220.8,158.7 229.8,161.0 238.8,163.0 247.8,164.9 256.8,166.6 265.7,168.2 274.7,169.7 283.7,171.0 292.7,172.3 301.7,173.4 310.7,174.5 319.7,175.5 328.6,176.4 337.6,177.3 346.6,178.2 355.6,178.9 364.6,179.7 373.6,180.4 382.6,181.0 391.6,181.7 400.5,182.3 409.5,182.8 418.5,183.4 427.5,183.9 436.5,184.4 445.5,184.8 454.5,185.3 463.4,185.7 472.4,186.1 481.4,186.5 490.4,186.9 499.4,187.2 508.4,187.6 517.4,187.9 526.4,188.2 535.3,188.5 544.3,188.8 553.3,189.1 562.3,189.4 571.3,189.7 580.3,189.9 589.3,190.2 598.2,190.4 607.2,190.7 616.2,190.9 625.2,191.1 634.2,191.3 643.2,191.5 652.2,191.7 661.1,191.9 670.1,192.1 679.1,192.3 688.1,192.5 697.1,192.6 706.1,192.8 715.1,193.0 724.1,193.1 733.0,193.3 742.0,193.4 751.0,193.6 760.0,193.7" fill="none" stroke="#8C1515" stroke-width="3.2"/>
  <polyline points="95.0,160.9 104.0,161.3 113.0,161.7 122.0,162.1 130.9,162.6 139.9,163.1 148.9,163.6 157.9,164.2 166.9,164.9 175.9,165.5 184.9,166.2 193.9,166.9 202.8,167.6 211.8,168.3 220.8,169.1 229.8,169.8 238.8,170.6 247.8,171.4 256.8,172.1 265.7,172.9 274.7,173.6 283.7,174.3 292.7,175.1 301.7,175.8 310.7,176.5 319.7,177.2 328.6,177.8 337.6,178.5 346.6,179.1 355.6,179.8 364.6,180.4 373.6,180.9 382.6,181.5 391.6,182.0 400.5,182.6 409.5,183.1 418.5,183.6 427.5,184.0 436.5,184.5 445.5,184.9 454.5,185.4 463.4,185.8 472.4,186.2 481.4,186.5 490.4,186.9 499.4,187.3 508.4,187.6 517.4,187.9 526.4,188.2 535.3,188.6 544.3,188.9 553.3,189.1 562.3,189.4 571.3,189.7 580.3,189.9 589.3,190.2 598.2,190.4 607.2,190.7 616.2,190.9 625.2,191.1 634.2,191.3 643.2,191.5 652.2,191.7 661.1,191.9 670.1,192.1 679.1,192.3 688.1,192.5 697.1,192.6 706.1,192.8 715.1,193.0 724.1,193.1 733.0,193.3 742.0,193.4 751.0,193.6 760.0,193.7" fill="none" stroke="#005A64" stroke-width="3.2"/>
  <circle cx="149.6" cy="126.4" r="5.5" fill="#8C1515"/>
  <circle cx="149.6" cy="163.7" r="5.5" fill="#005A64"/>
  <rect x="442" y="54" width="302" height="62" rx="8" fill="#F4F9F9" stroke="#D5E6E8" stroke-width="1.4"/>
  <line x1="458" y1="74" x2="494" y2="74" stroke="#8C1515" stroke-width="3.2"/>
  <text x="504" y="78" font-size="12" font-weight="700" fill="#8C1515">Bare point charge: 1/r (huge spike!)</text>
  <line x1="458" y1="98" x2="494" y2="98" stroke="#005A64" stroke-width="3.2"/>
  <text x="504" y="102" font-size="12" font-weight="700" fill="#005A64">Gaussian-blurred: erf(r/σ)/r (gentle!)</text>
  <text x="166.2" y="222" font-size="11" fill="#5B6B6D" text-anchor="middle">0.5</text>
  <text x="285.0" y="222" font-size="11" fill="#5B6B6D" text-anchor="middle">1.0</text>
  <text x="403.8" y="222" font-size="11" fill="#5B6B6D" text-anchor="middle">1.5</text>
  <text x="522.5" y="222" font-size="11" fill="#5B6B6D" text-anchor="middle">2.0</text>
  <text x="641.2" y="222" font-size="11" fill="#5B6B6D" text-anchor="middle">2.5</text>
  <text x="760.0" y="222" font-size="11" fill="#5B6B6D" text-anchor="middle">3.0</text>
  <text x="430" y="236" font-size="11.5" font-weight="700" fill="#2E2D29" text-anchor="middle">Distance r from MM boundary atom M1 (Å)</text>
  <text x="86" y="209" font-size="11" fill="#5B6B6D" text-anchor="end">0</text>
  <text x="86" y="139" font-size="11" fill="#5B6B6D" text-anchor="end">2</text>
  <text x="86" y="72" font-size="11" fill="#5B6B6D" text-anchor="end">4</text>
  <text x="44" y="122" font-size="11.5" font-weight="700" fill="#2E2D29" text-anchor="middle" transform="rotate(-90 44 122)">|V(r)| (arb. units)</text>
</svg>

---

## Three Clever Fixes for the `M1` Charge Bug

Computational chemists invented **three clean ways** to stop `M1` from overpolarizing `L`:

1. **Charge Elimination (`Z1` / `Z2`):**
   - Simply zero out $q_{M1}$ (and sometimes $q_{M2}$) inside the QM Hamiltonian!
   - Super simple — *caveat:* dropping $q_{M1}$ slightly alters the net system charge unless you rebalance it.

2. **Charge Shifting (CS) & Redistributed Charge & Dipole (RCD):**
   - **CS:** zero out $q_{M1}$ and split its charge equally onto its neighboring `M2` atoms — **total charge stays exact!**
   - **RCD:** place shifted charges at the `M1–M2` midpoints *and* adjust `M2` so **both total charge AND local dipole stay exact!**

3. **Gaussian Blurring:**
   - Replace `M1`'s razor-sharp point charge with a soft fuzzy Gaussian cloud ($\text{erf}(r/\sigma)/r$) — long-range physics stays identical while the $0.43\text{ Å}$ spike vanishes!

---

## Comparing the Boundary Charge Schemes

How do the four classic boundary-charge fixes stack up in everyday QM/MM software?

| Scheme | Total Charge Conserved? | Local Dipole Preserved? | Typical Accuracy & Usage |
|---|---|---|---|
| **Charge Zeroing (`Z1`)** | No (slight drift) | No | Simplest quick fix; needs charge rebalancing |
| **Charge Shifting (CS)** | **Yes (exact)** | Approximate | Very popular default (e.g., ChemShell, CHARMM) |
| **RCD (Charge & Dipole)** | **Yes (exact)** | **Yes (exact)** | High accuracy for polar protein backbones |
| **Gaussian Blurring** | **Yes (exact)** | **Yes (exact)** | Very smooth forces; common in AMBER/DFT codes |

> **Bottom line:** Never leave a raw, unmodified MM point charge sitting $0.43\text{ Å}$ from your link atom — even simple Charge Shifting eliminates most of the error!

---

<!-- _class: part -->

# Part 4
## Beyond Link Atoms & Hands-On Python Lab

*Are dummy Hydrogens the only game in town? Plus our 16-line NumPy verifier!*

---

## Beyond Link Atoms: A Friendly Peek at Alternatives

Link atoms dominate biomolecular QM/MM, yet two elegant **no-dummy-atom** ideas exist too:

<div class="columns">
<div>

### Localized Orbitals (LSCF / GHO)
- Place a **frozen $sp^3$ hybrid orbital** right on the boundary atom pointing across the cut.
- **No dummy Hydrogen needed!**
- Preserves the true covalent directionality — but requires special frozen-orbital code inside the SCF solver.

</div>
<div>

### Pseudobonds
- Replace `M1` with a **one-valence-electron "designer atom"** using a tuned **Effective Core Potential (ECP)** (a custom Fluorine-like core).
- Mimics a real $\text{C}-\text{C}$ bond length and polarity directly!
- Great accuracy — but must be re-parameterized for every new DFT functional or basis set.

</div>
</div>

---

## Which Boundary Method Should You Use?

| Method | Dummy Atom? | Extra Parameterization? | Where You'll See It |
|---|---|---|---|
| **Link Atom + CS / RCD / Blur** | Yes (`L` = H) | **Minimal** (just ratio $g$) | **AMBER, LIO, GROMACS, ORCA** (>80% of papers!) |
| **Localized Orbitals (LSCF / GHO)** | **No** | Moderate (frozen hybrids) | CHARMM, specialized academic codes |
| **Pseudobonds (Tuned ECP)** | **No** | Heavy (per basis/functional) | High-precision enzyme benchmarks |

> **Why AMBER & LIO love Link Atoms:** Zero custom ECPs, works out of the box with any DFT functional (`PBE`, `B3LYP`, etc.) and any Gaussian basis (`DZVP`), and scales effortlessly on GPUs!

---

## Quick Check #3 (Pause & Think)

<div class="gold">

**Question:** Suppose your MM boundary atom `M1` carries a partial charge $q_{M1} = +0.25\,e$, and you decide to fix overpolarization by simply setting $q_{M1} = 0$ (`Z1` zeroing) without touching any other atom.

1. What happens to the total net electric charge of your enzyme?
2. How does **Charge Shifting (CS)** fix that problem cleanly?

</div>

**Think for 10 seconds!**

- **1.** You silently deleted $+0.25\,e$, leaving the enzyme with a **non-integer, fake net charge** of $-0.25\,e$ (which breaks long-range electrostatics and periodic boxes!).
- **2.** **Charge Shifting** divides $+0.25\,e$ evenly across `M1`'s bonded `M2` neighbors (e.g., $+0.083\,e$ to each of 3 `M2` atoms) — moving the charge farther from `L` while keeping the total charge **100% unchanged**!

---

## Mini Python Demo: Link-Atom Placement & Force Split

Run this 16-line NumPy check to place `L` along a 3D `Q1`–`M1` bond and verify exact force conservation:

```python
import numpy as np

R_Q1 = np.array([1.00, 0.50, 0.20])    # QM carbon C_beta (Å)
R_M1 = np.array([2.20, 1.30, 0.71])    # MM carbon C_alpha (Å, 1.53 Å away)
g = 0.72                               # fixed H-cap ratio (C-H / C-C)

R_L = R_Q1 + g * (R_M1 - R_Q1)         # place H link atom L along 3D bond
d_Q1L = np.linalg.norm(R_L - R_Q1)
d_LM1 = np.linalg.norm(R_M1 - R_L)

F_L = np.array([12.0, -4.0, 2.0])      # QM force on L (kcal/(mol*Å))
F_Q1_add = (1.0 - g) * F_L             # chain-rule share onto Q1
F_M1_add = g * F_L                     # chain-rule share onto M1

print(f"R_L = {R_L.round(3)} Å")
print(f"d(Q1-L) = {d_Q1L:.2f} Å | d(L-M1) = {d_LM1:.2f} Å (dangerously close!)")
print(f"F_Q1_add = {F_Q1_add.round(2)} | F_M1_add = {F_M1_add.round(2)}")
print(f"Total force conserved? {np.allclose(F_Q1_add + F_M1_add, F_L)}")
```

```text
R_L = [1.864 1.076 0.567] Å
d(Q1-L) = 1.10 Å | d(L-M1) = 0.43 Å (dangerously close!)
F_Q1_add = [ 3.36 -1.12  0.56] | F_M1_add = [ 8.64 -2.88  1.44]
Total force conserved? True
```

---

## Class 15 Cheat Sheet & Big Takeaways

<div class="columns">
<div>

### Where to Cut (4 Golden Rules)
- Cut **only** nonpolar single $\text{C}-\text{C}$ bonds (like $\text{C}_\alpha-\text{C}_\beta$).
- **Never** cut double bonds, aromatic rings, or conjugated $\pi$ systems.
- **Never** cut polar peptide $\text{C}-\text{N}$ bonds or bonds $< 2\text{–}3$ bonds from the reaction.
- Keep the QM region chemically sensible (integer charge & clean spin).

</div>
<div>

### Link Atoms & Boundary Hygiene
- Place `L` along `Q1`–`M1` at $g \approx 0.72$ ($R_{\text{Q1-L}} \approx 1.10\text{ Å}$).
- Project $\mathbf{F}_L$ via $(1-g)$ on `Q1` and $g$ on `M1` — **zero extra coordinates!**
- Keep all MM bonded terms touching an MM atom.
- Tame `M1` overpolarization at $0.43\text{ Å}$ via **Charge Shifting, RCD, or Gaussian Blurring**!

</div>
</div>

---

## Up Next: Class 16 — Solvation & Long-Range Electrostatics

You now know how to cut cleanly across covalent protein bonds without breaking quantum mechanics!

Next, in **Class 16**, we zoom out from the active site to the **entire solvent & electrostatic environment**:

- **Why gas-phase chemistry lies** (Glycine flips from neutral to zwitterion in water by $> 50\text{ kcal/mol}$!).
- **Implicit dielectric bathtubs (PCM/SMD)** vs. **explicit TIP3P water boxes** vs. **cluster-continuum**.
- **Periodic Boundary Conditions (PBC)**, **QM/MM Ewald / PME intuition**, and the **Net Charge Trap**!

> **See you in Class 16 — *Solvation, Water Boxes & Long-Range Electrostatics*!**
