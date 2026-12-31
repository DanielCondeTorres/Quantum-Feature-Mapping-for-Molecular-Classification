# Pharmacophore Slot Embedding for Blood–Brain Barrier Permeability

**What a fixed-width quantum molecular feature map actually encodes — and how to repair it.**

Branch `analysis_features`. Python 3.13 · RDKit 2025.09.6 · scikit-learn · NumPy. No quantum
hardware is required: the 12-qubit circuit is simulated exactly by statevector evolution.

---

## Summary

The published **10+2 feature map** gives ten qubits to the *first ten atoms* of a molecule and two
qubits to a summary of everything else. This repository shows, with experiments rather than
argument, that the "first ten atoms" rule makes the representation **a function of the file, not of
the molecule** — renumber the atoms and 31 % of predictions change class — and that essentially all
of its measured signal therefore comes from the two order-independent summary qubits.

It then proposes a repair. **Pharmacophore Slot Embedding (PSE)** gives each qubit a fixed, named
chemical *role* instead of a position in a list. `q0` always carries the basic amine nitrogen,
`q7` always carries the halogen, and so on. The representation becomes exactly permutation
invariant, the ten structural qubits go from 0.744 to **0.828 AUC**, and for the first time the
full map beats its own summary qubits.

The repair fixes the mechanism. It does **not** overturn the conclusion, and the decisive control
is the one in [§4.5](#45-does-the-circuit-add-anything-at-all): hand a classical model the **same 57
gate parameters** the circuit is given, with no circuit at all, and it scores **0.8949** against the
circuit's 0.8453. The quantum evolution is lossy here — it subtracts information rather than adding
it. Richer readouts do not rescue it: a ladder up to the **fidelity kernel**, which discards
nothing, still fails to reach that number ([§4.6](#46-does-a-less-lossy-readout-close-the-gap)), so
the deficit is in the map, not in the measurement. Nor does scarce data rescue it: learning curves
from 50 to 1500 training molecules show **no crossover at any size**, and the quantum gap is widest
exactly where data is scarcest ([§4.7](#47-does-scarce-data-favour-the-fixed-quantum-map-no)). PSE
is best described as a good *classical* pharmacophore descriptor. Enriching the rotation angle with
each role's own chemistry — the obvious remaining objection to the method — raises the angle
resolution from ten distinct values to 2081 and still does not close the gap
([§4.8](#48-does-a-richer-rotation-angle-change-the-verdict-no)). We report that plainly.

| | AUC | balanced accuracy | permutation invariant |
|---|---:|---:|:---:|
| 10+2, atoms in deposited file order | 0.80 | 0.74 | **no** — 31 % of calls flip |
| 10+2, atoms in canonical order | 0.8009 | 0.744 | yes |
| 10+2, connected backbone (CBE) | 0.8348 | 0.781 | yes |
| **PSE — qubits are chemical roles** | **0.8453** | **0.787** | **yes** (2×10⁻¹⁷) |
| **PSE's own 57 gate angles, no circuit** | **0.8949** | — | **yes** |
| MACCS 167 + random forest | 0.9122 | 0.834 | yes |

---

## 1. The problem, in one picture

![Figure 11 — the alignment problem, the fix, and the result](results/paper/fig11_alignment.png)

Feature *k* of the readout is the measurement on qubit *k*, and qubit *k* holds "the *k*-th atom".
Across four common drugs, qubit 3 holds a nitrogen in propranolol and an oxygen in aspirin,
caffeine and diazepam. **Column 3 means a different physical quantity in every row of the design
matrix.** No classifier can learn from a column like that.

This is also why the earlier ablation was so lopsided: the two summary qubits are *aggregates*,
and an aggregate does not depend on atom ordering, so they were the only part of the readout that
meant the same thing in every molecule.

---

## 2. What the model actually sees

This section answers the question directly: **which numbers decide whether a molecule is called
permeable?**

### 2.1 The circuit

Twelve qubits. Ten carry one heavy atom each; two summarise all remaining heavy atoms.

| gate | original 10+2 map (the authors' notebook) | PSE | changed? |
|---|---|---|:---:|
| which atom lands on qubit *k* | the *k*-th atom in the file | the atom playing chemical role *k* | **yes** |
| single-qubit rotation `Ry(θ)` | θ = 0.1 · χ², χ = Pauling electronegativity; **ten elements, every other element gets χ = 1.0** | θ = 0.1 · χ², χ = Pauling electronegativity, every element listed | no (see note) |
| entangling rotation `Rxx(φ)` | φ = bond order / 2 for each bond between two backbone atoms; **a bond to a tail atom drives both q10 and q11**, a tail–tail bond is dropped | φ = 1 / (1 + topological distance), for **every** pair of filled roles | **yes** |
| summary qubits `q10`, `q11` | (α/2)·Σχ over the **even-indexed** tail atoms (q10) and the **odd-indexed** ones (q11) | chemical and structural digest of the remaining atoms | **yes** |
| readout | all **4096 basis probabilities** → RBF-SVM (C = 10) | 12 ⟨Z_i⟩ + 66 ⟨Z_i Z_j⟩ = **78 features** → RBF-SVM (C = 10) | **yes** |

> **What the paper's baseline arms are.** The `canonical` and `source` arms keep the authors' atom
> selection (first ten atoms in parse order) but use the *summary* tail of the repaired maps, and
> read 78 moments for every arm. That is a **stronger baseline than the circuit above**. Run exactly
> as the notebook builds it (`python -m analysis_features faithful-original`):
>
> | atom order | authors' circuit | summary tail (the paper's arm) | PSE |
> |---|---:|---:|---:|
> | canonical | 0.7491 ± 0.0080 | 0.8009 ± 0.0104 | 0.8453 ± 0.0041 |
> | deposited (leak) | 0.8544 ± 0.0061 | 0.8893 ± 0.0065 | — |
>
> Against the authors' own circuit PSE leads by 0.096 AUC, not 0.037. One consequence: with the
> authors' tail the **summary block alone scores 0.6299** against 0.7491 for the full map, so
> "two summary qubits reproduce the whole map" (§4.2) is a property of the summary tail, not of the
> circuit as published.

**So yes — the per-atom number is still Pauling electronegativity.** PSE does not change the number written on a qubit; it changes *which atom that number is
describing*. That alone is worth +0.084 AUC on the structural block.

### 2.2 The per-atom angle is coarse, and this is a known limitation

Across all 1955 molecules the ten backbone qubits take only **ten distinct rotation angles**,
because there are only ten elements in the dataset:

| θ = 0.1 · χ² | 0.416 | 0.480 | 0.650 | 0.666 | 0.708 | 0.876 | 0.924 | 0.999 | 1.183 | 1.584 |
|---|---|---|---|---|---|---|---|---|---|---|
| element | B | P | **C** | S | I | Br | **N** | Cl | **O** | F |
| occupied slots | 1 | 11 | 6987 | 383 | 5 | 43 | 2776 | 487 | 3497 | 336 |

93 % of occupied slots are C, N or O, i.e. **three distinct values**. Every richer piece of
chemistry PSE uses — Crippen log P, per-atom TPSA, H-bond donor and acceptor patterns, aromatic
ring systems, amide detection, graph centrality — enters the circuit *only* through which atom wins
which slot, and is then collapsed onto one of those ten numbers. Replacing χ² with the property
that defines each role is the obvious next experiment and is not done here.

### 2.3 The ten roles

| qubit | role | how the atom is chosen | present in |
|---|---|---|---:|
| q0 | basic amine N | non-amide, non-aromatic nitrogen, most basic | 65.7 % |
| q1 | H-bond donor | strongest donor (N–H / O–H) | 73.5 % |
| q2 | H-bond acceptor | strongest acceptor by per-atom TPSA | 85.8 % |
| q3 | most lipophilic atom | maximum Crippen log P contribution | 100 % |
| q4 | most polar atom | maximum per-atom TPSA | 99.9 % |
| q5 | main aromatic system | largest aromatic ring system, its central atom | 78.9 % |
| q6 | second aromatic system | next largest, disjoint from q5 | 41.2 % |
| q7 | halogen | F / Cl / Br / I, heaviest first | 32.1 % |
| q8 | acyl centre | carbonyl or sulfonyl carbon | 66.3 % |
| q9 | topological centre | minimises eccentricity in the heavy-atom graph | 99.6 % |

A molecule fills **7.43 roles out of 10** on average. An absent role leaves its qubit in `|0⟩`,
which is a chemical statement ("this molecule has no basic nitrogen"), not a missing value.

Roles claim their atom in a **fill order** that is deliberately *not* the qubit order: rare,
specific roles get first refusal. Without it, the generic "most lipophilic atom" slot swallows
diazepam's chlorine and the halogen qubit sits empty on a molecule that plainly has a halogen.
Fixing this raised halogen occupancy from 15.2 % to 32.1 % and full-map AUC from 0.8361 to 0.8453.

Nothing in the role definitions is fitted to the labels. They come from blood–brain barrier
permeation chemistry (Lipinski 1997; Hitchcock & Pennington 2006; Wager CNS-MPO 2010).

---

## 3. Which chemistry actually decides the call

![Figure 14 — group permutation importance by chemical role](results/paper/fig14_role_importance.png)

Fit the model exactly as in the benchmark, then — in the held-out fold only — scramble every
feature belonging to one qubit across molecules and measure how far the AUC falls. A role the model
ignores costs nothing when it is destroyed.

| rank | qubit | role | AUC lost |
|---:|---|---|---:|
| 1 | q9 | topological centre | 0.127 |
| 2 | q1 | H-bond donor | 0.122 |
| 3 | q10 | chemical summary of the remaining atoms | 0.109 |
| 4 | q8 | carbonyl / sulfonyl centre | 0.082 |
| 5 | q3 | most lipophilic atom | 0.076 |
| 6 | q2 | H-bond acceptor | 0.050 |
| 7 | q11 | structural summary of the remaining atoms | 0.048 |
| 8 | q7 | halogen | 0.045 |
| 9 | q5 | main aromatic system | 0.044 |
| 10 | q4 | most polar atom | 0.044 |
| 11 | q0 | basic amine N | 0.039 |
| 12 | q6 | second aromatic system | 0.025 |

Two things to read here. First, **every role contributes** — the structural qubits are no longer
dead weight, which is the whole point of the repair. Second, the ranking is chemically sensible for
passive permeation: H-bond donors and the carbonyl centre are the classic penalties, lipophilicity
the classic reward, and the topological centre acts as a scaffold-shape and size channel.

Groups overlap, because a pairwise moment ⟨Z_a Z_b⟩ belongs to both of its qubits. The number is
therefore "AUC lost if this qubit's whole contribution is scrambled", not an additive share.

---

## 4. Results

All numbers are out of fold: a molecule is always predicted by a model that never saw it **or any
molecule sharing its Bemis–Murcko scaffold**. `StratifiedGroupKFold`, 5 folds, repeated over 5 fold
seeds (42, 7, 13, 2024, 99). `StandardScaler` is fitted inside each training fold.

### 4.1 Permutation invariance — the decisive test

![Figure 7 — invariance under atom renumbering](results/paper/fig7_invariance.png)

300 molecules, 12 random renumberings each.

| atom-ordering rule | readout identical across renumberings | mean deviation | predicted class changes |
|---|---:|---:|---:|
| deposited file order (as published) | **0 %** | 0.0874 | **31.3 %** |
| canonical order | 100 % | 0.0000 | 0 % |
| connected backbone (CBE) | 100 % | 0.0000 | 0 % |
| scaffold core | 100 % | 0.0000 | 0 % |
| **PSE (chemical roles)** | **100 %** | **2.28 × 10⁻¹⁷** | 0 % |

The published encoding is not a function of the molecule. This independently reproduces a finding
in the collaborators' `molecular_encoding/` tree, where the same test gives a 67 % flip rate.

### 4.2 Where the signal lives

![Figure 8 — backbone qubits against summary qubits](results/paper/fig8_signal_location.png)

The 78-feature readout splits cleanly into 55 backbone-only features and 23 features touching a
summary qubit. Train on each block alone:

| encoding | backbone alone (55) | summary alone (23) | full map (78) | full − summary |
|---|---:|---:|---:|---:|
| canonical | 0.7444 | 0.7845 | 0.8009 | +0.0164 |
| CBE | 0.8051 | **0.8368** | 0.8348 | **−0.0020** |
| **PSE** | **0.8281** | 0.8211 | **0.8453** | **+0.0242** |

> **Scope of this table.** The `canonical` row uses the summary tail of the repaired maps, not the
> authors' even/odd χ-sum tail (§2.1). With the authors' own tail the same blocks score 0.7346
> (backbone), **0.6299** (summary) and 0.7491 (full): there the summary qubits do *not* reproduce the
> map. The "summary qubits are the model" reading holds for the summary tail, not for the circuit as
> published.

Under CBE the summary qubits alone *beat* the whole circuit: the ten structural qubits were adding
noise. Under PSE the structural block becomes the stronger half and the full map finally exceeds it.

A control rules out the trivial explanation: the ten role-presence bits on their own reach only
0.585 (SVM) / 0.747 (RF), and adding them to PSE does not improve it. PSE's gain is not "which
roles exist", it is "what those roles look like and how far apart they sit".

### 4.3 Confusion matrices

![Figure 12 — confusion matrices at two operating points](results/paper/fig12_confusion.png)

BBBP is 76.4 % permeable (1494 BBB+ against 461 BBB−), so **accuracy is close to meaningless**: a
model that answers "permeable" to everything scores 0.764 while being useless for the only question
a medicinal chemist asks, which is whether a candidate will *fail* to reach the brain. Each arm is
therefore reported at its native threshold (SVM decision function at 0, RF at 0.5) and at the
balanced threshold (Youden's J). Cells are counts averaged over the five fold seeds.

PSE at the balanced threshold:

|  | predicted BBB− | predicted BBB+ |
|---|---:|---:|
| **true BBB−** (461) | **335** | 126 |
| **true BBB+** (1494) | 227 | **1267** |

sensitivity 0.85 · specificity 0.73 · balanced accuracy 0.787 · MCC 0.54

![Figure 13 — sensitivity against specificity, arm by arm](results/paper/fig13_operating_point.png)

| arm | sens | spec | balanced acc | MCC |
|---|---:|---:|---:|---:|
| ECFP 2048 + RF | 0.90 | 0.75 | 0.825 | 0.64 |
| MACCS 167 + RF | 0.83 | 0.83 | 0.834 | 0.61 |
| 10+2 CBE order | 0.89 | 0.67 | 0.781 | 0.56 |
| **PSE (chemical roles)** | 0.85 | 0.73 | **0.787** | 0.54 |
| PSE backbone only (10 qubits) | 0.86 | 0.68 | 0.770 | 0.52 |
| PSE summary only (2 qubits) | 0.85 | 0.67 | 0.759 | 0.50 |
| 8 trivial counts + RF | 0.78 | 0.77 | 0.778 | 0.49 |
| 10+2 canonical order | 0.82 | 0.67 | 0.744 | 0.45 |
| always predict BBB+ | 1.00 | 0.00 | 0.500 | 0.00 |

### 4.4 Classical baselines

![Figure 10 — classical baselines](results/paper/fig10_baselines.png)

| representation | model | AUC |
|---|---|---:|
| MACCS keys (167) | RF | **0.9122 ± 0.0010** |
| ECFP, 2048 bits, r = 3 | RF | 0.8824 ± 0.0053 |
| RDKit descriptors (12) | RF | 0.8712 ± 0.0025 |
| **the circuit's own 78 gate angles** | RF | **0.8826** |
| 8 hand-countable counts | RF | 0.8495 ± 0.0031 |
| 8 hand-countable counts | SVM | 0.8243 ± 0.0037 |
| PSE readout (78) | SVM | 0.8453 |
| 10+2 CBE readout (78) | SVM | 0.8348 |
| 10+2 canonical readout (78) | SVM | 0.8009 |

The gate-angle control is the one that matters for a quantum claim: hand a classical model exactly
the 78 numbers that parameterise the circuit, without running the circuit. It scores **0.8826**,
above every quantum arm. On this dataset, with this map, evolving the state does not add information
that the angles did not already contain.

### 4.5 Does the circuit add anything at all?

![Figure 15 — the classical control on PSE's own input](results/paper/fig15_pse_control.png)

This is the control a reviewer will ask for next, so we ran it.

PSE builds, per molecule, a completely explicit object of **57 numbers**: 10 rotation angles (one
per chemical role, 0.0 when the role is absent), 45 coupling angles `1/(1 + topological distance)`
for every pair of filled roles, and 2 aggregate tail angles. The circuit never sees anything else.
It loads those 57 numbers as gate parameters, evolves a 12-qubit state, and reports 78 Pauli
moments. So: **hand the same 57 numbers straight to a classical model and see what is lost.**

| what the classifier is given | features | model | AUC | Δ vs the published arm |
|---|---:|---|---:|---|
| circuit → 78 Pauli moments | 78 | SVM | 0.8453 ± 0.0041 | reference |
| circuit → 78 Pauli moments | 78 | RF | 0.8802 ± 0.0042 | +0.035 [+0.019, +0.051] |
| **the 57 gate angles, no circuit** | 57 | **RF** | **0.8949 ± 0.0037** | **+0.054 [+0.038, +0.070]** |
| the 57 gate angles, no circuit | 57 | SVM | 0.8368 ± 0.0051 | −0.009 [−0.024, +0.010], *n.s.* |
| 10 role angles + 2 aggregates | 12 | RF | 0.8823 ± 0.0055 | +0.037 [+0.018, +0.055] |
| 45 role–role distances alone | 45 | RF | 0.8775 ± 0.0028 | +0.034 [+0.016, +0.053] |
| 10 role angles alone | 10 | RF | 0.7979 ± 0.0045 | −0.050 [−0.072, −0.028] |
| 10 occupancy bits alone | 10 | RF | 0.7592 ± 0.0035 | −0.086 [−0.110, −0.062] |
| 2 aggregate tails alone | 2 | RF | 0.7492 ± 0.0043 | −0.093 [−0.121, −0.067] |

Paired bootstrap over 2000 molecule-level resamples, one shared fold seed, so both score vectors
cover the same held-out molecules.

**The circuit is lossy.** Its 78 outputs score *below* its own 57 inputs, and the gap clears zero
by a wide margin. Twelve of those numbers — ten role angles plus two aggregates, with the entire
pharmacophore geometry deleted — already reach 0.8823, above the published quantum arm. The
Z-basis moments of this state simply cannot recover the 45 coupling angles that went in.

Two things are *not* true, and the floors in the table are what rule them out. The signal is not
merely "which functional groups exist": ten occupancy bits reach only 0.7592, and the circuit beats
them decisively. Nor is it merely molecular size: the two aggregate tails alone reach 0.7492. The
role **chemistry** and the role **geometry** each carry real, separable information — 0.7979 and
0.8775 on their own, 0.8949 together.

The honest conclusion is therefore not that PSE fails. It is that **PSE is a good classical
pharmacophore descriptor** — 57 interpretable numbers reaching 0.8949, within 0.017 of MACCS's 167
substructure keys — and that the quantum evolution on top of it currently subtracts rather than
adds. Any claim of quantum advantage for this family of maps has to clear this control first.

### 4.6 Does a less lossy readout close the gap?

![Figure 16 — richer readouts on PSE](results/paper/fig16_pse_quantum.png)

Section 4.5 left an obvious hypothesis on the table. The circuit might be losing only because of
**compression**: a 12-qubit state has 4096 complex amplitudes, and 12 `⟨Z_i⟩` plus 66 `⟨Z_iZ_j⟩`
cannot recover the 45 coupling angles that were loaded, because Z-basis moments are blind to the
phases the `Rxx` gates create. If that were the whole story, a readout that keeps more of the state
should close the gap.

We tested it with a ladder of readouts over **the same PSE states**, ending with one that discards
nothing at all.

| readout | what survives | model | AUC | Δ vs the control |
|---|---|---|---:|---|
| 78 `⟨Z⟩`, `⟨ZZ⟩` *(published)* | Z basis, 78 numbers | SVM | 0.8453 ± 0.0041 | −0.053 [−0.070, −0.037] |
| 300 Pauli moments | + X and Y phases | SVM | 0.8310 ± 0.0039 | −0.070 [−0.087, −0.055] |
| **300 Pauli moments** | + X and Y phases | **RF** | **0.8853 ± 0.0039** | **−0.012 [−0.020, −0.004]** |
| 4096 basis probabilities | every Z-basis outcome | SVM | 0.7927 ± 0.0081 | −0.113 [−0.136, −0.092] |
| fidelity kernel | **every amplitude** | SVC | 0.8397 ± 0.0055 | −0.050 [−0.064, −0.037] |
| fidelity kernel, centered | every amplitude | SVC | 0.8397 ± 0.0055 | −0.051 [−0.065, −0.037] |
| **the 57 gate parameters, no circuit** | — | RF | **0.8949 ± 0.0037** | reference |

The 300 Pauli moments are `⟨X_i⟩`, `⟨Y_i⟩`, `⟨Z_i⟩` and `⟨X_iX_j⟩`, `⟨Y_iY_j⟩`, `⟨Z_iZ_j⟩`,
`⟨X_iY_j⟩` — 36 single-qubit and 264 pair terms. The fidelity kernel is
`K_ij = |⟨ψ_i|ψ_j⟩|²` over all 4096 amplitudes, fed to `SVC(kernel="precomputed")`; it compresses
nothing and is the strongest form the quantum arm can take.

**The hypothesis is wrong.** No readout reaches the control. The best, 300 Pauli moments with a
random forest, still sits 0.012 below it (p = 0.003), and the fidelity kernel — the one that throws
nothing away — scores **below the published 78-moment readout**. Compression was not the problem.

Three details are worth recording, because each rules out an easy excuse:

- **The phases do carry something, just not enough.** 300 Pauli moments with a random forest
  (0.8853) beat 78 Z moments with the same forest (0.8802). The X and Y terms are real information
  — about +0.005 of it.
- **This is not the usual quantum-kernel pathology.** Fidelity kernels often fail by *exponential
  concentration*, every off-diagonal entry collapsing toward zero as the register grows. Ours does
  not: off-diagonal fidelity has mean 0.284, minimum 0.0005 and maximum 1.0. The kernel is
  well-spread and still loses. Centering changes nothing, as expected for an SVC with a bias term.
- **More Z-basis detail actively hurts.** The full 4096-outcome distribution is the worst arm in the
  study at 0.7927. Most of those outcomes are near-empty and contribute noise, not signal.

So the deficit is not in the measurement. It is in the map: a **fixed, non-adaptive** state
preparation whose similarity structure happens to suit this task less well than what a random forest
infers directly from the same 57 numbers. Nothing here is specific to simulation — the fidelity
kernel is exactly what hardware would estimate, and shot noise could only lower it further.

### 4.7 Does scarce data favour the fixed quantum map? No.

![Figure 17 — learning curves](results/paper/fig17_learning_curves.png)

Every number above was measured at full data, with roughly 1564 molecules in each training fold —
the regime where a random forest has ample room to learn which of 167 MACCS bits matter. One regime
was left where a fixed map could still genuinely win, and it is the opposite one.

PSE's feature map has **no parameters to fit**. The role assignment is chemistry, the angles are a
lookup table, the couplings are topological distances. Nothing in the encoding is estimated from the
training set, so nothing in the encoding can overfit it. A fingerprint model must learn from the
labels alone which sparse bits carry permeability; a fixed chemical map arrives already knowing.
If that argument holds, the prediction is a **crossover**: the fixed map ahead at small training
sizes, the fingerprint overtaking it as data accumulates.

For each of the five fold seeds one scaffold-grouped fold is held out as a **fixed test set** and
never touched. Training subsets are drawn from the remaining pool at each size, stratified by label,
and the **same molecule indices are handed to every arm** — the arms differ only in their features,
never in which molecules they saw. Three draws per (seed, size), so every point is a mean over
fifteen fits.

AUC on the held-out fold, by number of training molecules:

| arm | 50 | 100 | 200 | 400 | 800 | 1200 | 1500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MACCS 167 + RF | **0.8334** | **0.8612** | **0.8804** | **0.8961** | **0.9087** | **0.9170** | **0.9194** |
| PSE's 57 parameters, no circuit + RF | 0.7871 | 0.8196 | 0.8437 | 0.8662 | 0.8914 | 0.8954 | 0.8991 |
| ECFP 2048 + RF | 0.7988 | 0.8247 | 0.8320 | 0.8486 | 0.8668 | 0.8758 | 0.8791 |
| 8 trivial counts + RF | 0.7694 | 0.8022 | 0.8208 | 0.8442 | 0.8592 | 0.8658 | 0.8667 |
| PSE circuit, 78 moments + RF | 0.7355 | 0.7575 | 0.7986 | 0.8279 | 0.8536 | 0.8624 | 0.8656 |
| PSE circuit, 78 moments + SVM | 0.7314 | 0.7489 | 0.7797 | 0.8011 | 0.8292 | 0.8400 | 0.8508 |

**There is no crossover.** MACCS leads at all seven sizes, and the ranking is stable throughout —
across the whole sweep exactly one pair swaps places (the 57-parameter control overtakes ECFP
between 100 and 200 molecules). The quantum arms are last at every size.

The direction of the trend is the opposite of the prediction. The PSE gaps are **widest where data
is scarcest**: the published circuit is −0.102 behind MACCS at 50 molecules and −0.069 behind at
1500. Scarcity hurts the fixed map more than it hurts the model that has to learn.

Read as data efficiency, with MACCS at 50 molecules (0.8334) as the target:

| arm | molecules needed to reach it |
|---|---:|
| MACCS 167 + RF | 50 |
| PSE's 57 parameters, no circuit + RF | ~149 (3×) |
| ECFP 2048 + RF | ~212 (4×) |
| 8 trivial counts + RF | ~290 (6×) |
| PSE circuit, 78 moments + RF | ~464 (9×) |
| PSE circuit, 78 moments + SVM | ~935 (19×) |

**The honest control matters here.** Low-dimensional dense features could beat high-dimensional
sparse ones at small *n* for reasons with nothing to do with quantum mechanics, so the sweep
includes **eight trivial counts** — the lowest-dimensional arm in the study. It is fourth at 50
molecules, behind MACCS's 167 bits and ECFP's 2048. Dimensionality is not an advantage on this task
at any size, which is why PSE could not have won this way either.

This closes the last open direction. The low-data regime was the remaining place where a fixed,
parameter-free quantum map had a principled reason to come out ahead, and on BBBP it does not.

### 4.8 Does a richer rotation angle change the verdict? No.

![Figure 18 — per-role rotation angles](results/paper/fig18_role_angles.png)

PSE aligns the qubits but not the numbers. The rotation stayed θ = 0.1·χ² with χ the Pauling
electronegativity, exactly as published — which takes **ten distinct values** across the dataset,
three of them covering 93 % of occupied slots. The chemistry used to *select* each role was thrown
away the moment the slot was filled. That was the most visible objection left in the method, so we
closed it: each role's angle now carries **the property that defines that role**.

| qubit | role | property now in the angle | fixed range |
|---|---|---|---|
| q0 | basic amine | Gasteiger partial charge | (−0.60, 0.45) |
| q1 | H-bond donor | per-atom TPSA | (0, 30) |
| q2 | H-bond acceptor | per-atom TPSA | (0, 30) |
| q3 | most lipophilic | Crippen logP contribution | (−1.5, 1.0) |
| q4 | most polar | per-atom TPSA | (0, 30) |
| q5 | aromatic system 1 | size of the fused system | (5, 16) |
| q6 | aromatic system 2 | size of the fused system | (5, 16) |
| q7 | halogen | Pauling electronegativity (unchanged) | (2.0, 4.0) |
| q8 | acyl centre | Gasteiger partial charge | (−0.60, 0.45) |
| q9 | topological centre | eccentricity ÷ graph diameter | (0.4, 1.0) |

Every range is a **fixed constant** from the parameter tables (Ertl for TPSA, Wildman–Crippen for
logP) and standard chemistry — never a min–max over BBBP. A dataset normalisation would have
quietly broken the claim in §4.7 that the encoding has no parameters estimated from data. Angles
land in [0.35, 1.55], mirroring the span the Pauling rule occupies; the floor is well above zero so
a present role is never confusable with an absent one, which stays at exactly 0.0.

Two design notes. Per-atom TPSA puts its contribution on the **oxygen**, so a carbonyl *carbon*
scores 0.0 — the acyl channel would have been constant, and uses partial charge instead. And q9 is
*relative* eccentricity: the raw value grows with the molecule, which would have handed the map an
explicit size channel, the very thing this study criticises it for proxying.

**The limitation is closed as stated.** Distinct rotation angles produced across the 1955 molecules:

| role | Pauling | per-role property |
|---|---:|---:|
| basic amine | 1 | **1001** |
| acyl centre | 2 | **985** |
| topological centre | 5 | 36 |
| most lipophilic | 9 | 28 |
| most polar | 6 | 19 |
| aromatic system 1 | 3 | 10 |
| H-bond donor | 3 | 7 |
| H-bond acceptor | 3 | 5 |
| aromatic system 2 | 4 | 4 |
| halogen | 4 | 4 |
| **all slots pooled** | **10** | **2081** |

The gain is not uniform, and that is worth knowing: the two partial-charge channels become
effectively continuous, while the TPSA channels barely move because Ertl's table is itself
discrete. The halogen channel is unchanged by design — electronegativity already *was* its defining
property.

**And the verdict does not move.** Only the ten backbone rotations differ between the two rules;
assignment, couplings, tails, readout, folds, seeds and estimators are identical.

| arm | Pauling angles | per-role angles |
|---|---:|---:|
| circuit, 78 moments + SVM | 0.8453 ± 0.0041 | 0.8423 ± 0.0081 |
| circuit, 78 moments + RF | 0.8802 ± 0.0042 | 0.8695 ± 0.0034 |
| **backbone block only, 55 features + SVM** | 0.8281 ± 0.0042 | **0.8339 ± 0.0052** |
| **57 parameters + RF (no circuit)** | 0.8949 ± 0.0037 | **0.8982 ± 0.0028** |

Three things happen, and only one of them is good news:

- **The structural block improves**, 0.8281 → 0.8339. This is the arm the angle actually lives in,
  and it is the only one that gains. Against the published full map it goes from −0.0144 (p = 0.050)
  to −0.0025 (p = 0.771): the ten role qubits alone are now statistically indistinguishable from the
  whole twelve-qubit published encoding.
- **The full circuit does not improve.** 0.8453 → 0.8423, a paired difference of −0.0003
  [−0.0132, +0.0117], p = 0.966 — indistinguishable. With a random forest it is actively worse
  (0.8802 → 0.8695): the near-continuous charge channels add variance the Z-basis readout cannot
  turn into signal.
- **The classical control improves too**, 0.8949 → 0.8982, which is exactly the point. The 57 gate
  parameters are the circuit's entire input, so a richer angle enriches the control by the same
  amount it enriches the circuit.

So the decisive quantity is unchanged:

| rotation rule | control − circuit | 95 % CI | p |
|---|---:|---|---:|
| Pauling, θ = 0.1·χ² | +0.0531 | [+0.0366, +0.0694] | 0.000 |
| per-role property | **+0.0583** | [+0.0429, +0.0748] | 0.000 |

The gap does not close. It widens slightly. This is the result we expected and said so before
running it — a better angle cannot separate the circuit from its own input, because it is *part of*
that input. The experiment removes an objection to the method without changing a single conclusion,
which is why it is reported here and not promoted to the headline.

### 4.9 Size dependence (Reviewer 2's request)

![Figure 9 — AUC by molecular size](results/paper/fig9_size_dependence.png)

| heavy atoms | n | BBB− | 10+2 canonical | 10+2 CBE | MACCS RF |
|---|---:|---:|---:|---:|---:|
| ≤ 10 (summary qubits unused) | 104 | 7 | 0.441 | 0.268 | 0.780 |
| 11–12 | 62 | 14 | 0.526 | 0.699 | 0.823 |
| 13–20 | 550 | 77 | 0.692 | 0.720 | 0.835 |
| 21–30 | 883 | 194 | 0.807 | 0.852 | 0.917 |
| > 30 | 356 | 169 | 0.857 | 0.875 | 0.935 |

The reviewer expected the truncation to *degrade* performance on large molecules. The opposite
happens: the quantum arms are **worst on small molecules**, precisely where no truncation occurs
and the summary qubits are idle. Molecular size itself is part of what the map encodes — the 78
features predict heavy-atom count with R² = 0.54 (canonical) / 0.62 (CBE). Real signal does survive
inside narrow size bands (0.63 → 0.89 from the 13–17 band to the 28–34 band), so size is not the
whole story, but it is a large part of it.

### 4.10 Do PSE and the original map classify differently?

The narrow question, with nothing else varying: the published 10+2 map (atoms in the order the
SMILES string lists them) against PSE (each qubit a chemical role). Same 1955 molecules, same
scaffold-grouped folds, same SVM (C = 10), same 78-moment readout.

![Figure 19 — where PSE and the original map disagree](results/paper/fig19_method_comparison.png)

The original is two different things, so there are two baselines. Applied to **canonical** SMILES its
atom order is a function of the molecule. Applied to the SMILES **as deposited** it partly measures
the file: the row index alone separates the classes, which is why the paper reports that arm as a leak.

| PSE against | alone right (PSE / original) | McNemar p, fold seed 42 | below 0.05 over 5 seeds | Δ AUC, 95 % interval resampling scaffolds |
|---|---:|---:|---:|---|
| original, **canonical** order | 177 / 120 | 0.0011 | **5 of 5** | **+0.037** [+0.003, +0.069], p = 0.032 |
| original, **deposited** order (leak) | 135 / 164 | 0.1052 | 2 of 5 | −0.047 [−0.085, −0.008], p = 0.016 |

Accuracy at the SVM's own threshold is 0.850 for PSE against 0.821 for the canonical original.

**Read it this way.** Against the leak-free baseline PSE classifies differently and better. Against the
original as deposited, PSE is *worse*, and that is the leak, not a property of the molecules: a score
that depends on how the file was sorted is a score for the file. The defensible claim is the first row.

**The tests.** *McNemar, exact*, because the molecules are the same students sitting two exams: only
the molecules one method gets right and the other wrong carry information, and it assumes nothing about
the shape of any distribution. *A paired bootstrap of the AUC difference that resamples whole scaffolds*,
because molecules of one scaffold are alike and drawing them as if independent narrows the interval. Resampling
molecules instead, as the rest of this study does, gives [+0.011, +0.063] for the first row: the
interval the scaffold-aware version adds is the cost of that assumption, and it moves the lower
end from +0.011 to +0.003.

**What it does not show.** McNemar here also treats molecules as independent, so its p-value is somewhat
optimistic for the same reason. The five fold seeds reuse the same molecules, so their p-values are five
looks at one sample and are not combined. The AUC p-values are Monte Carlo (5000 resamples); a value near
0.03 moves in the second decimal between runs. Accuracy is a weak metric on a 76 % majority class, which
is why the AUC difference sits beside it and not behind it.

The Bland–Altman panels are descriptive. The two SVMs share `C` and the kernel width, so their decision
scores share a scale; they are margins, not calibrated probabilities. PSE scores molecules about 0.1
higher on average (the bias line), but the 95 % limits sit near ±1.9 on scores that mostly span −2 to 2:
the two maps disagree by a lot on individual molecules even where they agree on the total.

---

### 4.11 Invariant circuits and classical baselines on one protocol

![Figure 20 — PSE against every other invariant method](results/paper/fig20_invariant_comparison.png)

The question: once an encoding no longer depends on how the file was written, which ones classify
better, and is the difference bigger than the noise? Fifteen methods, **all measured for invariance**
(each is re-run on the same molecules with their atoms renumbered; the largest change is ≤ 1.2e-15
for all fifteen, and the deposited-order circuit, run through the same check as a negative control,
moves by 0.82, so the check can fail). Everything else is held fixed: the 1955 molecules, scaffold-grouped
5-fold CV, five fold seeds, and two classifiers declared in advance and both reported (RBF-SVM, C = 10,
scaler inside each fold; 500-tree random forest).

| method | family | AUC, SVM / RF | PSE − method, SVM | PSE − method, RF |
|---|---|---|---|---|
| ECFP 256 bits (authors') | classical | 0.888 / 0.894 | -0.057 [-0.089, -0.026] ★ | -0.022 [-0.043, -0.001] |
| MACCS keys | classical | 0.882 / 0.912 | -0.042 [-0.067, -0.017] ★ | -0.037 [-0.057, -0.016] ★ |
| ECFP 2048 bits | classical | 0.873 / 0.882 | -0.038 [-0.069, -0.005] | -0.013 [-0.031, +0.008] |
| RDKit descriptors (12) | classical | 0.855 / 0.871 | -0.019 [-0.049, +0.014] | +0.004 [-0.015, +0.024] |
| ECFP 78 bits (width-matched) | classical | 0.850 / 0.855 | -0.011 [-0.041, +0.023] | +0.018 [-0.005, +0.042] |
| control: PSE 57 parameters | control | 0.837 / 0.895 | +0.009 [-0.009, +0.025] | -0.018 [-0.033, -0.005] ★ |
| circuit: CBE | circuit | 0.835 / 0.881 | +0.013 [-0.013, +0.037] | -0.004 [-0.023, +0.016] |
| circuit: scaffold core | circuit | 0.829 / 0.857 | +0.012 [-0.012, +0.036] | +0.022 [+0.000, +0.046] |
| 8 counts | classical | 0.824 / 0.850 | +0.022 [-0.011, +0.052] | +0.027 [+0.005, +0.050] |
| circuit: connected TPSA | circuit | 0.816 / 0.857 | +0.024 [-0.002, +0.051] | +0.018 [-0.002, +0.040] |
| circuit: canonical order, summary tail | circuit | 0.801 / 0.845 | +0.037 [+0.006, +0.070] | +0.022 [+0.001, +0.042] |
| control: canonical gate angles | control | 0.798 / 0.847 | +0.033 [-0.000, +0.066] | +0.025 [+0.004, +0.049] |
| circuit: central atoms | circuit | 0.783 / 0.841 | +0.067 [+0.036, +0.097] ★ | +0.037 [+0.018, +0.056] ★ |
| circuit: authors', canonical order | circuit | 0.749 / 0.775 | +0.089 [+0.052, +0.126] ★ | +0.093 [+0.057, +0.128] ★ |

PSE itself scores **0.845 (SVM) and 0.880 (RF)**. Differences are PSE's AUC minus the method's, with the
95 % interval from resampling whole scaffolds (fold seed 42); **★ = still significant after Holm
correction** across the 14 comparisons in that column.

**Read it this way.**

- **PSE beats the circuit the authors actually ran** by +0.09 AUC with either classifier, and the
  "central atoms" selector by +0.04 to +0.07. Both survive correction.
- **PSE is not distinguishable from the other connected invariant selectors** (CBE, scaffold core,
  connected TPSA): every interval includes zero or touches it. The circuit rows are not a ranking.
- **The +0.037 over canonical order with the summary tail does not survive correction** (Holm p = 0.19
  for the SVM, 0.34 for the forest). It was p = 0.032 as a single comparison in §4.10; with 14 comparisons
  on the table, that is not enough.
- **The authors' own classical baseline is ahead of PSE**: a 256-bit radius-2 fingerprint scores 0.888
  with the same SVM, −0.057 against PSE and significant. MACCS keys are ahead with both classifiers.
- **Width-matched classical features are not distinguishable from PSE.** A 78-bit fingerprint, twelve
  RDKit descriptors and eight counts are all within noise of the 78-moment circuit.
- **With the forest, PSE's own 57 parameters beat PSE's circuit** (−0.018, Holm p = 0.022). With the SVM
  there is no difference.

**The tests.** A Friedman test over the 25 (seed, fold) AUCs says the fifteen methods are not all alike
(p ≈ 1e-44 for both classifiers). Pairwise, the table uses the scaffold bootstrap; a Wilcoxon signed-rank
test on the same 25 fold AUCs, also Holm-corrected, is in `invariant_comparison_tests.csv`. **The Wilcoxon
and Friedman p-values are optimistic**: the 25 blocks share training molecules, and the five seeds share
all molecules. They call many small differences significant that the bootstrap does not, for example PSE
against canonical order with the summary tail (Wilcoxon Holm p < 1e-4, bootstrap 0.19). Believe a
difference when both agree.

**What it does not show.** The reference is PSE because it is the proposal; that is a choice of what to
compare against, not a ranking of the other fourteen. Intervals use one fold seed. A larger or different
dataset could move any of this, and nothing here is evidence about hardware.

## 5. Limitations, stated plainly

1. **PSE is still below every strong classical baseline.** 0.845 against MACCS 0.912 and ECFP 0.882.
2. **The circuit loses to its own input.** A classical model given PSE's own 57 gate parameters
   scores 0.8949 against the circuit's 0.8453 (§4.5), and the 10+2 gate-angle control scores 0.8826.
   Running the circuit currently subtracts information rather than adding it. This is the control
   any quantum-advantage claim for this family of maps must clear first, and no readout we tried
   clears it — including the fidelity kernel, which compresses nothing (§4.6).
3. **The low-data regime does not help either.** A fixed, parameter-free map should degrade more
   slowly than a model that must learn its features. It does not: across 50 to 1500 training
   molecules there is no crossover, and the PSE gap to MACCS is widest at the smallest size (§4.7).
4. **Everything is noiseless simulation.** Shot noise and hardware error act against the quantum
   arms, never for them. No hardware numbers are claimed here.
5. **A richer rotation angle does not rescue it.** The published rotation collapses each role onto
   one of ten electronegativity values. Carrying each role's *defining* property into its angle
   instead raises the resolution to 2081 distinct values and does improve the structural block
   (0.8281 → 0.8339), but leaves the full circuit unchanged (p = 0.97) and **widens** the gap to
   its own input, from +0.053 to +0.058 (§4.8). A better angle feeds the control as much as the
   circuit.
6. **The labels have an irreducible ceiling.** BBBP mixes passive diffusion with active transport
   (L-DOPA crosses via LAT1, not by partitioning) and retains a handful of contradictory
   tautomer pairs. See [`docs/WORKING_LOG.md`](docs/WORKING_LOG.md) §1.3 and §1.5.
7. **Role assignment is greedy**, not a global optimum, and depends on a canonical tie-break.
   It is deterministic and permutation invariant, but it is not proven optimal.

---

## 6. Dataset

Full BBBP, cleaned from the raw CSV rather than from the 250-molecule balanced subset.

| stage | molecules |
|---|---:|
| raw rows | 2050 |
| parsed by RDKit | 2039 (11 failures, all one valence pattern) |
| after salt/solvent stripping, standardisation, canonicalisation | 2039 |
| after removing duplicates and label conflicts | **1955** |
| Bemis–Murcko scaffolds | 1016 |
| BBB+ / BBB− | 1494 / 461 |

Salt stripping matters for this circuit specifically: propranolol is deposited as
`[Cl].CC(C)NCC(O)COc1cccc2ccccc12`, so without it a chloride counter-ion would occupy qubit 0.

The 11 parse failures are not random — they share one pattern (nitrogen written with explicit
valence 4) and one pharmacological family (H2 antagonists and guanidines), so losing them is a
*systematic* loss. An opt-in repair (`--repair-valence`) recovers all 11.

Full cleaning audit, the chemical review, the stereochemistry recommendation and the list of every
removed molecule are in [`docs/WORKING_LOG.md`](docs/WORKING_LOG.md).

---

## 7. Reproducing every number and figure

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```bash
# rebuild the cleaned dataset from the raw CSV
python -m analysis_features clean
```

```bash
# 35 sanity checks over the cleaned data
python -m analysis_features verify
```

```bash
# invariance, size split, classical baselines, block ablation  (Figures 7-10)
python -m analysis_features reviewer-response
python -m analysis_features reviewer-figures
```

```bash
# the chemical-role encoding  (Figure 11)
python -m analysis_features pharmacophore
```

```bash
# confusion matrices  (Figures 12-13)
python -m analysis_features confusion
python -m analysis_features confusion-figures
```

```bash
# does the circuit add anything to its own input?  (Figure 15)
python -m analysis_features pse-control
```

```bash
# richer readouts: Pauli-300 and the fidelity kernel  (Figure 16)
python -m analysis_features pse-quantum
```

```bash
# learning curves: 50 to 1500 training molecules  (Figure 17)
python -m analysis_features learning-curves
```

```bash
# each role's own chemistry in its rotation angle  (Figure 18)
python -m analysis_features role-angles
```

```bash
# do PSE and the original map classify differently?  (Figure 19)
python -m analysis_features method-comparison
```

```bash
# the authors' circuit exactly as their notebook builds it, against the paper's baseline
python -m analysis_features faithful-original
```

```bash
# invariant circuits and classical baselines, one protocol, with tests  (Figure 20)
python -m analysis_features invariant-comparison
```

```bash
# which role decides the call  (Figure 14)
python -m analysis_features role-importance
```

```bash
# 350 tests
pytest tests/ -q
```

Every figure is written to `results/paper/` as both `.png` (300 dpi) and `.pdf`; every table is
written beside it as `.csv`.

---

## 8. Two standalone files, for sharing

`analysis_features/` is a package: handing one module to a colleague will not run,
because it imports from four others. These two files are self-contained, and between
them they take you from a SMILES string to the paper's AUC with nothing but a
`pip install`.

| file | needs | what it does |
|---|---|---|
| [`pse_standalone.py`](pse_standalone.py) | `numpy rdkit` | the PSE encoding: SMILES to 78 features |
| [`pse_evaluate.py`](pse_evaluate.py) | `+ scikit-learn pandas` | the evaluation protocol: features to AUC |

```bash
python pse_standalone.py
```

Encodes four drugs, prints them role by role, then measures the invariance property
over 12 random renumberings each and reports `0.00e+00`.

```bash
python pse_evaluate.py --csv data/processed/BBBP_clean_full.csv \
                       --order-csv data/processed/BBBP_clean_audit.csv
```

Reproduces the method end to end and prints it against the published value:
`PSE circuit, 78 moments + SVM  0.8453 ± 0.0041`. Takes about a minute;
`--limit 300` gives a quick look (a seeded random sample) that is explicitly *not*
the published number.

`--arms` adds the other three — the circuit with a forest, the 57 gate parameters
with the circuit deleted, and MACCS — and that comparison is the paper's actual
result. A lone 0.8453 does not say whether 0.8453 is any good, which is the
criticism §4 makes of the original work, so the script says as much after a
one-arm run:

```bash
python pse_evaluate.py --csv ... --order-csv ... --arms pse_svm maccs_rf
```

**`--order-csv` is not optional if you want the published figures.**
`StratifiedGroupKFold(shuffle=True)` walks the groups in the order it meets them, so
the same molecules in a different row order land in different folds. The paper's rows
are in the order of the original MoleculeNet table, which lives in the audit CSV;
`BBBP_clean_full.csv` is sorted by `mol_id`, a content hash. Reading it as it stands
gives 0.8943 ± 0.0035 for the 57-parameter control against the published 0.8949 ±
0.0037 — equally valid, but not the same number. Without the flag the script says so
instead of printing a figure that cannot match.

**Why two files and not one.** An AUC is not a property of an encoding. It is a
property of the encoding, the dataset, the splitting rule and the classifier
together, and three of those four live in `pse_evaluate.py`. Give the same 78
features a random split instead of a scaffold-grouped one and the number moves by
more than every effect this paper reports, because near-duplicate molecules land on
both sides and the model is scored on compounds it has effectively already seen.
Keeping the protocol in its own file, written out rather than left to a default, is
the point rather than an inconvenience.

`pse_standalone.py` was checked against the package implementation on 400 molecules
drawn at random from the curated set: identical slot assignments, and maximum
absolute difference exactly `0.0` for both the 78 features and the 57 parameters.

One behavioural difference from the original circuit is deliberate. The
electronegativity table **raises** on an unknown element instead of silently
returning 1.0. BBBP contains boron, bromine, iodine and phosphorus, and the original
table covered only boron, so those four were being encoded with roughly carbon's
angle without any warning.

---

## 9. The paper

The manuscript lives in [`paper/`](paper/) in IEEE conference format, ready for
submission. It is built from the figures in `results/paper/` directly, so a figure can
never drift out of step with the paper that cites it.

```bash
cd paper && make
```

That produces **two** PDFs:

| file | pages | what it is |
|---|---:|---|
| `paper/main.pdf` | 10 | the paper, body and references |
| `paper/supplement.pdf` | 5 | the eight supplementary figures |

The paper is capped at **10 pages**, so the supplementary figures ship as their own
document rather than as an appendix. Both read the same
`paper/supplementary-figures.tex`, so they cannot drift apart; `main.tex` can also
absorb them as an appendix by setting `\appendixtrue`, which is the right form for
arXiv.

```bash
cd paper && make bundle   # -> submission.zip, self-contained for Overleaf
```

```bash
cd paper && make pages    # page count of both documents
```

| file | what it is |
|---|---|
| `paper/main.tex` | the manuscript, IEEEtran two-column |
| `paper/supplement.tex` | the supplementary figures as their own document |
| `paper/supplementary-figures.tex` | the eight figures, shared by both |
| `paper/refs.bib` | bibliography |
| `paper/Makefile` | `make`, `make pages`, `make bundle`, `make check`, `make check-refs` |

**Build order matters.** `supplement.tex` pulls its table and section numbers out of
`main.aux` with the `xr` package, so the paper must be built first. A missing
`main.aux` does not fail the build — every reference silently prints as `??` — so
`make` enforces the order and `make check-refs` fails loudly if anything did not
resolve. On Overleaf, compile `main.tex` before `supplement.tex`.

**Before submitting**, two things are deliberately blank and marked `TODO` in the
source: the author block (in both `main.tex` and `supplement.tex` — keep them in
step) and the repository URL. `make check` verifies that every cited figure exists
and `make check-refs` that every cross-reference resolved; neither checks the
bibliography, which still needs a human.

**Figure placement.** Five figures carry the argument and sit in the paper: the
circuit (Fig. 1), Control 1 (Fig. 2), the alignment problem and its fix (Fig. 3),
Control 3 (Fig. 4) and the learning curves (Fig. 5). The remaining eight restate
tables that are already in the main text, and go in the supplement. Every result
appears as a table regardless, so no cut to the figure budget removes a number.

---

## 10. Figure index

| file | what it shows |
|---|---|
| `fig1_method.png` | the 10+2 circuit on propranolol |
| `fig2_connectivity.png` | backbone connectivity by ordering rule |
| `fig3_benchmark.png` | all encoding arms, AUC |
| `fig4_classical_control.png` | the gate-angle control |
| `fig5_roc.png` | ROC curves |
| `fig6_coverage.png` | atom coverage by rule |
| `fig7_invariance.png` | invariance under renumbering |
| `fig8_signal_location.png` | backbone block against summary block |
| `fig9_size_dependence.png` | AUC by molecular size |
| `fig10_baselines.png` | classical baselines |
| `fig11_alignment.png` | the alignment problem, the fix, the result |
| `fig12_confusion.png` | confusion matrices, two operating points |
| `fig13_operating_point.png` | sensitivity against specificity by arm |
| `fig14_role_importance.png` | which chemical role the classifier leans on |
| `fig15_pse_control.png` | the classical control on PSE's own 57 gate parameters |
| `fig16_pse_quantum.png` | richer readouts: 300 Pauli moments and the fidelity kernel |
| `fig17_learning_curves.png` | AUC against training-set size, and the gap that never closes |
| `fig18_role_angles.png` | per-role rotation angles against the published Pauling rule |
| `fig19_method_comparison.png` | where PSE and the original map disagree, molecule by molecule |
| `fig20_invariant_comparison.png` | PSE against fourteen other invariant methods, with intervals |

---

## 11. Repository map

```
analysis_features/        cleaning, encodings, experiments, figures
  cleaning.py             the BBBP pipeline
  standardize.py          salt stripping and parent selection
  repair.py               opt-in valence repair
  embedding.py            the 10+2 feature map
  connected_order.py      connected-backbone orderings (CBE)
  quotient_embedding.py   ring-aware graph contraction
  pharmacophore_embedding.py   PSE - qubits as chemical roles
  reviewer_response.py    invariance, size split, baselines, ablation
  confusion.py            confusion matrices for every arm
  role_importance.py      group permutation importance
  pse_control.py          the classical control on PSE's own gate parameters
  pse_quantum.py          Pauli-300 readout and the fidelity kernel on PSE
  learning_curves.py      AUC against training-set size, every arm on shared draws
  role_angles.py          per-role rotation angles and their fixed scaling
  role_angle_benchmark.py the per-role angle against the published rule
  method_comparison.py    McNemar and scaffold bootstrap: PSE against the original map
  faithful_original.py    the authors' circuit as their notebook builds it (checked against Qiskit)
  invariant_comparison.py Friedman, scaffold bootstrap, Wilcoxon and Holm over fifteen invariant methods
  invariant_comparison_figure.py  Figure 20
  paper_figures.py        Figures 1-6
  reviewer_figures.py     Figures 7-11
  confusion_figures.py    Figures 12-13
  pse_control_figure.py   Figure 15
  pse_quantum_figure.py   Figure 16
  learning_curves_figure.py    Figure 17
  role_angle_figure.py    Figure 18
  method_comparison_figure.py  Figure 19
pse_standalone.py         the PSE encoding in one shareable file
pse_evaluate.py           the evaluation protocol in one shareable file
data/processed/           cleaned CSVs, audit trail, stage log
results/paper/            every figure and table in this README
paper/                    the manuscript in IEEE conference format
  main.tex                the paper, IEEEtran two-column (10 pages)
  supplement.tex          the supplementary figures (5 pages)
  supplementary-figures.tex   the eight figures, shared by both
  refs.bib                bibliography
  Makefile                make / make bundle / make check / make check-refs
docs/PAPER_DRAFT.md       the long-form draft the manuscript is cut from
docs/WORKING_LOG.md       full cleaning audit and decision log
molecular_encoding/       collaborators' independent encoding study
tests/                    350 tests
```

---

## 12. License

MIT, see [`LICENSE`](LICENSE). BBBP is from MoleculeNet (Wu et al., 2018), originally
Martins et al., 2012.
