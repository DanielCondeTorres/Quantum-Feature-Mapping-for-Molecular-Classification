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

The repair fixes the mechanism. It does **not** overturn the conclusion: PSE at 0.845 AUC still
sits below MACCS keys with a random forest at 0.912, and below a classical control fed the circuit's
own gate angles at 0.883. We report that plainly.

| | AUC | balanced accuracy | permutation invariant |
|---|---:|---:|:---:|
| 10+2, atoms in deposited file order | 0.80 | 0.74 | **no** — 31 % of calls flip |
| 10+2, atoms in canonical order | 0.8009 | 0.744 | yes |
| 10+2, connected backbone (CBE) | 0.8348 | 0.781 | yes |
| **PSE — qubits are chemical roles** | **0.8453** | **0.787** | **yes** (2×10⁻¹⁷) |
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

| gate | original 10+2 map | PSE | changed? |
|---|---|---|:---:|
| which atom lands on qubit *k* | the *k*-th atom in the file | the atom playing chemical role *k* | **yes** |
| single-qubit rotation `Ry(θ)` | θ = 0.1 · χ², χ = **Pauling electronegativity** | θ = 0.1 · χ², χ = **Pauling electronegativity** | no |
| entangling rotation `Rxx(φ)` | φ = bond order / 2, **only if both atoms are on backbone qubits** | φ = 1 / (1 + topological distance), for **every** pair of filled roles | **yes** |
| summary qubits `q10`, `q11` | chemical and structural digest of the remaining atoms | unchanged | no |
| readout | 12 ⟨Z_i⟩ + 66 ⟨Z_i Z_j⟩ = **78 features** → RBF-SVM (C = 10) | unchanged | no |

**So yes — the per-atom number is still Pauling electronegativity, exactly as in the original
work.** PSE does not change the number written on a qubit; it changes *which atom that number is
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

### 4.5 Size dependence (Reviewer 2's request)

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

---

## 5. Limitations, stated plainly

1. **PSE is still below every strong classical baseline.** 0.845 against MACCS 0.912 and ECFP 0.882.
2. **The gate-angle control beats it.** 0.883 from a classical model given the circuit's own
   parameters. Running the circuit currently subtracts information rather than adding it.
3. **Everything is noiseless simulation.** Shot noise and hardware error act against the quantum
   arms, never for them. No hardware numbers are claimed here.
4. **The per-atom angle takes ten values.** See §2.2 — the role-selection chemistry is richer than
   the number it is collapsed onto.
5. **The labels have an irreducible ceiling.** BBBP mixes passive diffusion with active transport
   (L-DOPA crosses via LAT1, not by partitioning) and retains a handful of contradictory
   tautomer pairs. See [`docs/WORKING_LOG.md`](docs/WORKING_LOG.md) §1.3 and §1.5.
6. **Role assignment is greedy**, not a global optimum, and depends on a canonical tie-break.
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
# which role decides the call  (Figure 14)
python -m analysis_features role-importance
```

```bash
# 201 tests
pytest tests/ -q
```

Every figure is written to `results/paper/` as both `.png` (300 dpi) and `.pdf`; every table is
written beside it as `.csv`.

---

## 8. Figure index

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

---

## 9. Repository map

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
  paper_figures.py        Figures 1-6
  reviewer_figures.py     Figures 7-11
  confusion_figures.py    Figures 12-13
data/processed/           cleaned CSVs, audit trail, stage log
results/paper/            every figure and table in this README
docs/PAPER_DRAFT.md       the paper this repository supports
docs/WORKING_LOG.md       full cleaning audit and decision log
molecular_encoding/       collaborators' independent encoding study
tests/                    201 tests
```

---

## 10. License

MIT, see [`LICENSE`](LICENSE). BBBP is from MoleculeNet (Wu et al., 2018), originally
Martins et al., 2012.
