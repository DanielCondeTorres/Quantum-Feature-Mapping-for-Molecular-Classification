# What does a fixed-width quantum molecular feature map encode?
## Three controls, and what they reveal on blood–brain barrier permeability

Draft methods and results. Every number in this document is produced by a
command in §13 and is committed under `results/paper/` as a CSV.

> **This is the long-form draft, not the submission.** The manuscript in IEEE
> conference format is `paper/main.tex`, cut from this document. Numbers,
> claims and section order match; the manuscript is shorter and carries five
> of the twelve figures in its body. When a result changes, change it here
> first, then carry it across -- this document explains the reasoning, the
> manuscript only states it.

> **Note for the team.** This draft is a full rewrite. The earlier version was
> organised as an improvement to the 10+2 feature map, with the controls added
> afterwards as responses to reviewers. The experiments reversed that order of
> importance: the controls are the result, and the improvement is the evidence
> that the diagnosis they produce is correct. The document is now organised that
> way. No number has changed; §10 states what we claim and what we do not.

---

## Abstract

Fixed-width quantum feature maps encode a molecule by giving individual qubits
to a handful of its atoms. Reported performance for such maps is usually a
single cross-validated score against a classical baseline, which cannot
distinguish an encoding that represents molecular structure from one that
proxies size and composition. We propose **three controls** that can, and apply
them to the 10+2 map on blood–brain barrier permeability (BBBP, 1955 curated
molecules, scaffold-grouped splits).

**Control 1 — is the representation a function of the molecule?** The published
map assigns qubits in SMILES-parse order, so re-writing the same molecule with
its atoms renumbered — a transformation no chemist would call a change —
produces a different feature vector. On held-out molecules **31.3 %** change
their predicted class. Any score obtained this way is partly a score for the
file format. The fix is free: select atoms by a rule that depends only on the
graph. Two such rules, canonical ordering and a new **Connected Backbone
Embedding (CBE)**, are exactly invariant.

**Control 2 — does the structure-preserving part carry the signal?** The
78-feature readout splits into 55 features over the ten atom-carrying qubits and
23 over the two aggregate "summary" qubits, introduced in the original design as
dimensionality management. Under CBE the summary qubits alone score **0.8368**
and the full twelve-qubit map **0.8348**: the structural half adds nothing.
Corroborating this, accuracy rises monotonically with molecular size and falls
to chance on molecules the map encodes *exactly*, with no truncation.

We diagnose the cause as **alignment**: feature *k* is the moment on qubit *k*,
and qubit *k* holds "the k-th atom", which is a different kind of atom in every
molecule. The diagnosis makes a testable prediction, and we test it.
**Pharmacophore Slot Embedding (PSE)** gives each qubit a fixed named chemical
role instead of a position. It is exactly invariant, and the structural block
rises from 0.7444 to **0.8281**, exceeding its own summary qubits for the first
time. The diagnosis is correct and the encoding gains a defensible chemical
basis.

**Control 3 — does the circuit beat its own input?** PSE is parameterised by 57
explicit numbers, so we hand those same numbers to a classical model and delete
the circuit. It scores **0.8949** against the circuit's 0.8453, a paired
difference of +0.054 [+0.038, +0.070]. The evolution is lossy. We close the two
natural escape routes: a ladder of richer readouts up to the fidelity kernel
K_ij = |⟨ψ_i|ψ_j⟩|², which compresses nothing, never reaches the control, so the
deficit lies in the state preparation rather than the measurement; and learning
curves from 50 to 1500 training molecules show no crossover at any size, with
the gap **widest where data is scarcest**.

We do not read this as a verdict on quantum feature maps in general. We read it
as evidence that a benchmark of this kind cannot, on its own, distinguish a
structural encoding from a composition proxy, and that three cheap controls
would have caught it. We propose them as minimal requirements for this family of
maps, and we report a strong negative result on BBBP against them.

---

## 1. What this paper contributes

Three things, in order of importance.

1. **A diagnostic protocol.** Three controls — invariance under renumbering, the
   block ablation, and the circuit against its own gate parameters — each of
   which is cheap and each of which a published result in this area can fail.
   The published 10+2 map fails the first two; our own repaired map, PSE, passes
   those two and fails the third. §4, §6, §8.
2. **A diagnosis, confirmed by construction.** The structural qubits are inert
   because they are *misaligned*, not because atom-level chemistry is
   uninformative. We confirm this by repairing the alignment (PSE, §7) and
   watching the structural block come alive. A diagnosis that predicts a
   successful repair is stronger than one that only explains a failure.
3. **A negative result, stated completely.** On BBBP at this scale there is no
   quantum advantage for this family of maps, and we close the escape routes
   rather than leaving them open (§9).

Two secondary contributions follow from the first: **CBE**, an invariant
atom-selection rule that also explains why chemically-motivated selectors fail
(§5), and **PSE**, which stands on its own as a competitive *classical*
pharmacophore descriptor — 57 interpretable numbers within 0.017 of a 167-bit
MACCS key.

---

## 2. Dataset, encoding and protocol

### 2.1 Dataset

The full MoleculeNet BBBP table (2050 rows) was curated with RDKit: 11
structures fail sanitisation, 105 are multi-fragment and reduced to the largest
carbon-containing parent, 22 rows across 11 structures carry contradictory
labels and are excluded, and 62 are duplicates. **1955 unique structures**
remain, 1494 permeable and 461 not. Curation, the chemical audit and 35
automated checks are documented in README §6 and `docs/WORKING_LOG.md`.

Two properties of the curated set matter throughout. The median molecule has 23
heavy atoms, so a ten-atom encoding resolves a median of **43 %** of each
molecule individually. And in the raw table the deposited row index alone
separates the classes; curation removes that, but any arm that reads the
deposited SMILES string inherits part of it — which is why the deposited-order
arm (AUC 0.8893) is reported throughout as a leak, not as a result.

### 2.2 The encoding under study

**The authors' circuit.** Twelve qubits. The first ten heavy atoms in RDKit parse
order each carry `Ry(0.1 χ²)` for Pauling electronegativity χ; the authors' table
lists ten elements and every other element (Br, I and P among them) silently gets
χ = 1. The remaining atoms form a tail: qubit 10 carries `(α/2)·Σχ` over the
even-indexed tail atoms and qubit 11 over the odd-indexed ones. Each bond
contributes `Rxx(bond order / 2)`; a bond from a backbone atom to a tail atom
drives **both** summary qubits, and a tail–tail bond is dropped. The authors read
out all 4096 basis probabilities. We hold the readout at 78 Pauli moments (12
⟨Z_i⟩ and 66 ⟨Z_i Z_j⟩) for every arm, so arms differ only in the encoding, and
classify with an RBF-SVM.

**What our baseline arms are.** The canonical and deposited-order arms keep the
authors' atom selection but replace the tail with two summary angles, one
chemical and one structural, and drive only qubit 11 from backbone–tail bonds.
That is a stronger baseline than the circuit above. Run exactly as the authors
build it, the canonical arm scores 0.7491 and the deposited arm 0.8544
(supplement), against the 0.8009 and 0.8893 used throughout, so every comparison
with PSE is made against the stronger of the two. The same holds for Control 2:
with the authors' own tail the summary block alone scores 0.6299 against 0.7491
for the full map, and the equivalence of §4.2 is a property of the summary tail
used here.

### 2.3 Protocol, identical for every arm

1955 molecules, 1016 Murcko scaffolds, stratified group 5-fold cross-validation
so that no scaffold spans the train/test boundary, repeated over five fold seeds
(42, 7, 13, 2024, 99). SVM with fixed `C = 10` and a `StandardScaler` fitted
inside each training fold; random forests use 500 trees. Nothing is tuned on a
test fold. Reported uncertainty is the standard deviation across fold seeds.
Paired significance uses a molecule-level bootstrap with 2000 resamples on a
shared fold seed, so compared arms are scored on the same held-out molecules.

---

## 3. The classical landscape (Reviewer 1)

Reviewer 1 objected that the original comparison used only a truncated ECFP.
Establishing the landscape first makes every later number readable.

| representation | model | AUC |
|---|---|---:|
| MACCS, 167 bits | RF | **0.9122 ± 0.0010** |
| **10+2 gate angles, no circuit (CBE)** | RF | **0.8826 ± 0.0038** |
| ECFP, 2048 bits, radius 3 | RF | 0.8824 ± 0.0053 |
| RDKit descriptors (12) | RF | 0.8712 ± 0.0025 |
| 10+2 gate angles, no circuit (CBE) | SVM | 0.8509 ± 0.0070 |
| **8 hand-countable counts** | RF | **0.8495 ± 0.0031** |
| quantum 10+2, CBE order | SVM | 0.8348 ± 0.0049 |
| 8 hand-countable counts | SVM | 0.8243 ± 0.0037 |
| quantum 10+2, canonical order | SVM | 0.8009 ± 0.0093 |

(Figure 10.) The **gate-angle** rows are the first form of Control 3: the 78
raw angles the circuit is about to load, handed to a classical model with the
circuit deleted. A random forest on them reaches 0.8826 against 0.8348 for
running the circuit. §8 makes this control exact using PSE, whose parameter set
is closed and countable.

The **eight counts** are heavy atoms, bonds, heteroatoms, rings, aromatic atoms,
Σχ, mean χ and formal charge — quantities a student computes by hand. They beat
the twelve-qubit map. A standard 167-bit substructure key beats it by 0.077, and
so does the circuit's own input.

The majority class is 76.4 % permeable, so accuracy alone is uninformative; a
constant "permeable" answer scores 0.764 accuracy at specificity 0. We report
AUC throughout and confusion matrices in §7.3.

---

## 4. Control 1 — Is the representation a function of the molecule? (Reviewer 3)

A molecule is a graph; the numbering of its atoms is a property of the file, not
of the compound. A representation that changes under renumbering is ill-posed,
and no amount of cross-validation will reveal it, because the benchmark presents
each molecule in one fixed numbering.

**The test.** Renumber each molecule's atoms at random, re-write the SMILES,
re-encode, and compare both the features and the predictions.

300 molecules, 12 random renumberings each.

| atom-to-qubit rule | identical across renumberings | mean deviation | predicted class changes |
|---|---:|---:|---:|
| **deposited parse order** (published) | **0 %** | 0.0874 | **31.3 %** |
| canonical ordering | 100 % | 2.4 × 10⁻¹⁷ | 0 % |
| CBE | 100 % | 2.0 × 10⁻¹⁷ | 0 % |
| CBE, scaffold-seeded | 100 % | 1.8 × 10⁻¹⁷ | 0 % |
| PSE, chemical roles (§7) | 100 % | 2.3 × 10⁻¹⁷ | 0 % |

(Figure 7. Deviation is the mean absolute departure of the 78 Pauli moments,
which lie in [−1, 1]. The non-zero entries are floating-point noise, not a
representational difference.)

**Reading.** Nearly one prediction in three is an artifact of how the structure
was typed. This is not a small-ε effect and it is not noise: it is the same
compound receiving a different answer. Any score obtained under parse order is
partly a score for the file format.

**The fix costs nothing.** Both invariant rules are deterministic functions of
the graph with canonical-rank tie-breaking. Every arm reported after this
section uses an invariant rule. This is the cheapest of the three controls and
the one we would most expect published work in this area to fail.

---

## 5. Connectivity and the entangling layer

Before asking what the map encodes, one mechanism has to be understood, because
it silently governs the comparison between atom-selection rules.

**The mechanism.** An `Rxx` gate is emitted only when **both** bonded atoms sit
on backbone qubits. A selector that ranks atoms independently by chemical
importance picks roughly five disconnected fragments, and the entangling layer
degenerates to almost nothing:

| atom ordering | backbone is one fragment | mean internal bonds | AUC |
|---|---:|---:|---:|
| canonical traversal | 100.0 % | 9.14 | 0.8009 |
| chemical coverage (prior work) | 34.4 % | 7.77 | 0.7695 |
| importance ranking | 8.3 % | 5.26 | 0.8013 |
| random permutation | 5.3 % | 4.37 | 0.7448 |

The canonical baseline is connected only because a SMILES traversal *is* a walk
— a property of the notation, not a chemical insight. Prior work that selected
atoms by chemical coverage was therefore handicapped by a mechanism unrelated to
its chemistry.

**CBE.** Given a per-atom score s(a): seed at the highest-scoring heavy atom;
repeatedly add the highest-scoring atom *bonded to the current set*; stop at
ten. The backbone is connected by construction, the qubit order is the discovery
order, and ties break on canonical index, so CBE is deterministic and invariant
(§4). Scores are fixed RDKit descriptors — per-atom TPSA, Crippen logP and MR,
donor/acceptor roles, Gasteiger charge, heteroatom and aromatic flags — and
nothing is fitted to labels.

**Result.** CBE raises AUC from 0.8009 to **0.8348 ± 0.0049**, winning in all
five fold seeds with roughly half the seed-to-seed spread. The paired bootstrap
gives Δ = +0.0243, 95 % CI [−0.0030, +0.0507], **p = 0.074** — consistent but
not formally significant, and reported as such.

**Both ingredients are necessary.** A connected walk with no atom chemistry is
significantly *worse* than the baseline (0.7825, Δ = −0.0302, p = 0.046);
chemistry without connectivity matches it exactly (0.8013, p = 0.150). Only the
combination improves it.

**A quotient map** that contracts the molecular graph to ten connected groups,
never splitting a fused ring system, lets 100 % of heavy atoms reach a qubit. It
beats the baseline (0.8239) but does not reach a well-chosen connected backbone:
contraction trades truncation loss for contrast loss.

CBE is a real improvement to the representation. §6 shows it is not a quantum
result.

---

## 6. Control 2 — Does the structure-preserving part carry the signal?

### 6.1 The block ablation

The 78-dimensional readout splits cleanly and without overlap: 55 features
involve only the ten structural qubits (10 singles and 45 pairs), and 23 involve
at least one of the two aggregate summary qubits (2 singles and 21 pairs). Train
a classifier on each block alone, under the same protocol.

| feature block | features | canonical | CBE |
|---|---:|---:|---:|
| structural backbone alone | 55 | 0.7444 | 0.8051 |
| **summary qubits alone** | **23** | **0.7845** | **0.8368** |
| full 10+2 map | 78 | 0.8009 | 0.8348 |

(Figure 8.) Under CBE, **two aggregate qubits alone (0.8368 ± 0.0019) match the
full twelve-qubit map (0.8348 ± 0.0049)**, and in fact edge past it. The ten
qubits that encode atom identity and bond topology — the entire
structure-preserving claim — add nothing on top of them. The summary qubits were
introduced as dimensionality management; they are in fact the model.

Note what this does to §5. CBE improves the full map, but the improvement is
collected by the aggregate block (0.7845 → 0.8368), not by the structural block
in any way that survives combination. A better atom-selection rule produces a
better aggregate, which is a representation result, not a quantum one.

### 6.2 Corroboration: the map is weakest where it is most faithful (Reviewer 2)

Reviewer 2 asked for a size-stratified evaluation, expecting degradation on
large molecules where atoms are lumped into the summary qubits. The result is
the opposite, and it is the independent corroboration of §6.1.

| heavy atoms | n | negatives | quantum canonical | quantum CBE | MACCS + RF |
|---|---:|---:|---:|---:|---:|
| ≤ 10 — **no truncation at all** | 104 | 7 | 0.441 | 0.268 | 0.780 |
| 11–12 | 62 | 14 | 0.526 | 0.699 | 0.823 |
| 13–20 | 550 | 77 | 0.692 | 0.720 | 0.835 |
| 21–30 | 883 | 194 | 0.807 | 0.852 | 0.917 |
| > 30 | 356 | 169 | 0.857 | 0.875 | 0.935 |

(Figure 9.) Performance rises monotonically with molecular size and reaches
chance on molecules with ten or fewer heavy atoms — precisely the case the
encoding represents *perfectly*, one atom per qubit, nothing discarded. A
classical reference holds 0.780 on those same molecules, so the task is
learnable there; the failure is specific to this map.

The first band has only seven negatives and must not be read as a point
estimate. The **trend across all five bands** is the finding, and it says the
same thing as §6.1 from a different direction: the more atoms are crushed into
the two summary qubits, the better the map does, because those qubits are where
the signal is.

### 6.3 The diagnosis: alignment

Why are the structural qubits inert? Not because atom-level chemistry is
uninformative — §3 shows that eight hand-counted descriptors reach 0.8495.

Feature *k* of the readout is the moment on qubit *k*, and qubit *k* holds "the
k-th atom" under whatever ordering was chosen. The third atom of aspirin and the
third atom of morphine have nothing in common, so feature 3 is **not a
comparable quantity across molecules**: the classifier is handed a column that
means something different in every row. The two summary qubits escape this
entirely, because an aggregate does not depend on any ordering — which is
exactly why they carry the signal.

This diagnosis makes a prediction: align the qubits to something chemically
stable and the structural block should come alive. §7 tests it.

---

## 7. The repair: Pharmacophore Slot Embedding (PSE)

### 7.1 Design

Each of the ten structural qubits is a named chemical **role** drawn from
passive-permeation chemistry, and always holds the atom playing that role:

| qubit | role | qubit | role |
|---|---|---|---|
| q0 | basic amine nitrogen | q5 | largest aromatic system |
| q1 | strongest H-bond donor | q6 | second aromatic system |
| q2 | strongest H-bond acceptor | q7 | halogen |
| q3 | most lipophilic atom | q8 | carbonyl / sulfonyl centre |
| q4 | most polar atom | q9 | topological centre |

Roles claim their atom in a **priority order distinct from the qubit order** —
rare, specific roles first — so a generic slot cannot swallow a halogen that the
halogen qubit should hold. Every rule is a function of the graph with
canonical-rank tie-breaking, so PSE is **exactly permutation-invariant** — see
the last row of the §4 table, measured under the same protocol as every other
rule there.

An absent role leaves its qubit in |0⟩, which is a chemical statement rather
than a missing value. Molecules fill 7.43 of 10 roles on average; occupancy
ranges from 100 % (most lipophilic atom) to 32.1 % (halogen).

Entanglement follows pharmacophore geometry: φ_ij = 1/(1 + d_ij) for the graph
distance between two role atoms, so two bonded roles receive exactly the
single-bond angle of the original map and the coupling decays with separation.

### 7.2 Result: the structural block comes alive

The block ablation of §6.1, repeated for all three encodings:

| encoding | backbone alone (55) | summary alone (23) | full map (78) | backbone gain |
|---|---:|---:|---:|---:|
| canonical | 0.7444 | 0.7845 | 0.8009 | +0.0164 |
| CBE | 0.8051 | **0.8368** | 0.8348 | **−0.0020** |
| **PSE** | **0.8281** | 0.8211 | **0.8453** | **+0.0242** |

(Figure 11.) The ten structural qubits go from 0.7444 to **0.8281** on their
own, and for the first time the full map clearly exceeds its own summary qubits.
PSE is the strongest quantum arm we measure, at 0.8453.

**The diagnosis of §6.3 is therefore confirmed by construction.** The structural
qubits were not inert because per-atom chemistry is uninformative; they were
inert because the columns were not comparable across molecules. Making them
comparable repairs the block, with no change to the circuit, the readout, the
estimator or the protocol.

**What this does not show.** PSE remains below every strong classical baseline
in §3 — MACCS 0.9122, ECFP 0.8824, and the gate-angle control at 0.8826 — and
below eight hand-countable counts with a random forest (0.8495). PSE repairs the
mechanism; it does not reverse the conclusion.

### 7.3 What the models actually call, and what the roles are worth

AUC is a ranking score and says nothing about the calls a deployed model would
make. We report confusion matrices at two operating points: the native threshold
(SVM decision function at 0, random forest at 0.5) and the balanced threshold
(Youden's J on the out-of-fold scores), averaged over the five fold seeds
(Figure 12).

At the balanced threshold (Figure 13):

| arm | sensitivity | specificity | balanced accuracy | MCC |
|---|---:|---:|---:|---:|
| MACCS 167 + RF | 0.834 | 0.834 | 0.834 | 0.607 |
| ECFP 2048 + RF | 0.901 | 0.749 | 0.825 | **0.635** |
| **PSE (chemical roles)** | 0.848 | 0.726 | 0.787 | 0.539 |
| 10+2, CBE order | 0.892 | 0.671 | 0.781 | 0.558 |
| 10+2, canonical order | 0.821 | 0.666 | 0.744 | 0.455 |
| always predict BBB+ | 1.000 | 0.000 | 0.500 | 0.000 |

The ordering by MCC matches the ordering by AUC with one exception: ECFP
overtakes MACCS once the threshold is tuned.

Group permutation importance on the PSE readout — shuffling one qubit's features
inside the held-out fold only — attributes the score to named chemistry
(Figure 14):

| role | qubit | AUC cost | occupancy |
|---|---:|---:|---:|
| topological centre | q9 | 0.127 | 99.6 % |
| H-bond donor | q1 | 0.122 | 73.5 % |
| summary | q10 | 0.109 | 100 % |
| acyl centre | q8 | 0.082 | 66.3 % |
| most lipophilic | q3 | 0.076 | 100 % |
| H-bond acceptor | q2 | 0.050 | 85.8 % |
| summary | q11 | 0.048 | 100 % |
| halogen | q7 | 0.045 | 32.1 % |
| aromatic 1 | q5 | 0.044 | 78.9 % |
| most polar | q4 | 0.044 | 99.9 % |
| basic amine | q0 | 0.039 | 65.7 % |
| aromatic 2 | q6 | 0.025 | 41.2 % |

Every role contributes, which is the direct counterpart of §6.1: under the
positional encodings the structural qubits were inert, and under PSE they are
not. The ranking is chemically unsurprising for passive permeation — donors and
the acyl centre as penalties, lipophilicity as a reward, the topological centre
as a shape-and-size channel.

**A limitation sits underneath all of this.** PSE changes **which** atom occupies
a qubit, not the number written there: the single-qubit angle remains
θ = 0.1 χ² with χ the Pauling electronegativity, exactly as published. Across
the 1955 molecules that angle takes only **ten distinct values**, and 93 % of
occupied slots carry C, N or O — three values. The richer per-atom chemistry
used to *select* the role (Crippen logP, per-atom TPSA, donor and acceptor
patterns, aromatic systems, graph centrality) is discarded once the slot is
assigned. Section 7.4 carries it through instead.

---

### 7.4 Carrying each role's chemistry into its angle

The objection in §7.3 is the most visible one left in the method, so we close
it. Each role's rotation now encodes **the property that defines that role**:

| qubit | role | property in the angle | fixed range |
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

Every range is a fixed constant taken from the parameter tables (Ertl 2000 for
TPSA, Wildman & Crippen 1999 for logP) and from standard chemistry, **not a
min–max over BBBP**. This matters beyond tidiness: a dataset normalisation
would have made the encoding depend on data and invalidated the parameter-free
premise of §9.2. Angles occupy [0.35, 1.55], mirroring the span the Pauling
rule actually takes, with the floor well clear of zero so that a present role is
never confusable with an absent one. The assignment, the 45 couplings, the two
tails, the readout, the folds, the seeds and the estimators are untouched, so
any difference is attributable to the rotation rule alone.

Two choices are worth recording. Ertl's per-atom TPSA places its contribution
on the **oxygen**, so a carbonyl *carbon* scores 0.0 and that channel would have
been constant; the acyl centre therefore carries partial charge. And q9 uses
*relative* eccentricity, because the raw value grows with the molecule and would
have handed the map an explicit size channel — precisely the proxy this study
accuses it of exploiting.

**The stated limitation is removed.** Distinct rotation angles across the 1955
molecules rise from **10 to 2081**. The gain is not uniform, which is itself
informative: the two partial-charge channels become effectively continuous
(1 → 1001 for the basic amine, 2 → 985 for the acyl centre), while the
TPSA-based channels barely move (3 → 7, 3 → 5) because Ertl's table is itself
discrete, and the halogen channel is unchanged by design.

**The verdict is not.**

| arm | Pauling angles | per-role angles |
|---|---:|---:|
| circuit, 78 moments + SVM | 0.8453 ± 0.0041 | 0.8423 ± 0.0081 |
| circuit, 78 moments + RF | 0.8802 ± 0.0042 | 0.8695 ± 0.0034 |
| **backbone block only, 55 features + SVM** | 0.8281 ± 0.0042 | **0.8339 ± 0.0052** |
| **57 parameters + RF (no circuit)** | 0.8949 ± 0.0037 | **0.8982 ± 0.0028** |

(Figure 18.) Three things happen. The **structural block improves**, 0.8281 →
0.8339; it is the arm the angle lives in and the only one that gains, and
against the published full map it moves from −0.0144 (p = 0.050) to −0.0025
(p = 0.771), so the ten role qubits alone become statistically indistinguishable
from the whole published twelve-qubit encoding. The **full circuit does not
improve**: −0.0003 [−0.0132, +0.0117], p = 0.966, and with a random forest it is
actively worse, the near-continuous charge channels adding variance the Z-basis
readout cannot use. And the **classical control improves as well**, 0.8949 →
0.8982.

That last point is the structural reason this experiment could not have gone
otherwise, and we state it as a prediction made before the measurement: the 57
gate parameters are the circuit's entire input, so a richer angle enriches the
control by the same amount it enriches the circuit. The decisive quantity is
therefore unchanged:

| rotation rule | control − circuit | 95 % CI | p |
|---|---:|---|---:|
| Pauling, θ = 0.1·χ² | +0.0531 | [+0.0366, +0.0694] | 0.000 |
| per-role property | **+0.0583** | [+0.0429, +0.0748] | 0.000 |

The gap does not close; it widens slightly. We report this as a closed
objection rather than a finding: the method is now free of the criticism that
it discards the chemistry it selects on, and no conclusion in this paper
changes.

## 8. Control 3 — Does the circuit beat its own input?

This is the control we consider decisive, and PSE is what makes it exact.

PSE produces, per molecule, **57 explicit numbers** — 10 role rotation angles
(0.0 where the role is absent, which is the identity rotation the circuit itself
applies), 45 coupling angles 1/(1+d) over every pair of filled roles, and 2
aggregate tail angles — and the circuit sees nothing else. It loads them as gate
parameters, evolves a 12-qubit state and returns 78 Pauli moments. The control
hands the same 57 numbers to a classical model directly. Protocol, folds, seeds
and estimators are unchanged; **only the circuit is removed**, so any difference
is attributable to the evolution alone.

| given to the classifier | features | model | AUC | Δ vs the quantum arm |
|---|---:|---|---:|---|
| circuit, 78 Pauli moments | 78 | SVM | 0.8453 ± 0.0041 | reference |
| circuit, 78 Pauli moments | 78 | RF | 0.8802 ± 0.0042 | +0.035 [+0.019, +0.051] |
| **the 57 gate parameters** | 57 | **RF** | **0.8949 ± 0.0037** | **+0.054 [+0.038, +0.070]** |
| the 57 gate parameters | 57 | SVM | 0.8368 ± 0.0051 | −0.009 [−0.024, +0.010] n.s. |
| 10 role angles + 2 aggregates | 12 | RF | 0.8823 ± 0.0055 | +0.037 [+0.018, +0.055] |
| 45 role–role distances | 45 | RF | 0.8775 ± 0.0028 | +0.034 [+0.016, +0.053] |
| 10 role angles | 10 | RF | 0.7979 ± 0.0045 | −0.050 [−0.072, −0.028] |
| 10 occupancy bits | 10 | RF | 0.7592 ± 0.0035 | −0.086 [−0.110, −0.062] |
| 2 aggregate tails | 2 | RF | 0.7492 ± 0.0043 | −0.093 [−0.121, −0.067] |

(Figure 15. Paired bootstrap, 2000 molecule-level resamples, one shared fold
seed.)

**The circuit is lossy.** Its 78 outputs score below its own 57 inputs by
+0.054 [+0.038, +0.070]. Twelve numbers with the entire pharmacophore geometry
deleted already reach 0.8823. Z-basis moments of this state cannot recover the
45 coupling angles that parameterised it.

**The two floors rule out the deflationary readings.** The signal is not merely
which functional groups are present (occupancy alone, 0.7592) and not merely
molecular size (the aggregate tails alone, 0.7492); the circuit beats both
decisively. Role chemistry (0.7979) and role geometry (0.8775) carry separable
information and combine to 0.8949.

We state the result as follows. **PSE is a competitive classical pharmacophore
descriptor** — 57 interpretable numbers within 0.017 of a 167-bit MACCS key —
and the quantum evolution placed on top of it subtracts rather than adds.

Until a quantum arm beats a classical model fed its own circuit parameters,
nothing in its score is attributable to the evolution. We propose this as the
third minimal control.

---

## 9. Two escape routes, closed

A negative result is only as good as the alternatives it rules out. Two
hypotheses would rescue the map; we tested both and both fail.

### 9.1 Compression is not the cause

Z-basis moments are blind to the phases the `Rxx` layer creates, so the circuit
may lose only because 78 numbers cannot carry a 4096-amplitude state. We built a
ladder of readouts over the same PSE states, ending with one that compresses
nothing.

| readout | what survives | model | AUC | Δ vs the control |
|---|---|---|---:|---|
| 78 ⟨Z⟩, ⟨ZZ⟩ (published) | Z basis | SVM | 0.8453 ± 0.0041 | −0.053 [−0.070, −0.037] |
| 300 Pauli moments | + X, Y phases | SVM | 0.8310 ± 0.0039 | −0.070 [−0.087, −0.055] |
| **300 Pauli moments** | + X, Y phases | **RF** | **0.8853 ± 0.0039** | **−0.012 [−0.020, −0.004]** |
| 4096 basis probabilities | all Z outcomes | SVM | 0.7927 ± 0.0081 | −0.113 [−0.136, −0.092] |
| fidelity kernel | **all amplitudes** | SVC | 0.8397 ± 0.0055 | −0.050 [−0.064, −0.037] |
| fidelity kernel, centered | all amplitudes | SVC | 0.8397 ± 0.0055 | −0.051 [−0.065, −0.037] |
| the 57 gate parameters, no circuit | — | RF | 0.8949 ± 0.0037 | reference |

(Figure 16.) The Pauli set is ⟨X_i⟩, ⟨Y_i⟩, ⟨Z_i⟩ and ⟨X_iX_j⟩, ⟨Y_iY_j⟩,
⟨Z_iZ_j⟩, ⟨X_iY_j⟩ (36 single-qubit, 264 pair). The kernel is
K_ij = |⟨ψ_i|ψ_j⟩|² over all 4096 amplitudes with `SVC(kernel="precomputed")`.

**The hypothesis is refuted.** No readout reaches the control. The best, 300
Pauli moments with a random forest, remains 0.012 below it (p = 0.003), and the
fidelity kernel scores *below* the published 78-moment readout. Three
observations close the obvious objections:

1. The phases are real information but small: 300 Pauli moments with a random
   forest (0.8853) beat 78 Z moments with the same forest (0.8802), +0.005.
2. The failure is **not** exponential kernel concentration, the standard
   pathology for fidelity kernels. Off-diagonal fidelity has mean 0.284,
   minimum 0.0005 and maximum 1.0: the kernel is well-spread and still loses.
   Centering leaves it unchanged, as expected for an SVC with a bias term.
3. More Z-basis resolution actively hurts. The full 4096-outcome distribution is
   the weakest arm in the study (0.7927); most outcomes are near-empty and
   contribute variance.

The deficit therefore lies in the **state preparation**, not the measurement.
This conclusion is not an artefact of simulation: the fidelity kernel is
precisely the quantity hardware would estimate, and finite sampling could only
degrade it.

### 9.2 Scarcity does not favour the fixed map

PSE's feature map has **no parameters fitted to data**. Role assignment is a
chemical rule, the angles are a lookup table, the couplings are topological
distances. Nothing in the encoding is estimated from the training set, so
nothing in it can overfit that set. A fingerprint model, by contrast, must learn
from labels alone which of its sparse bits carry permeability. The standard
argument from this asymmetry predicts a **crossover**: the fixed map ahead when
data is scarce, the learned model overtaking it as data accumulates.

For each of the five fold seeds, one scaffold-grouped fold is held out as a
**fixed test set** and never touched. Training subsets are drawn from the
remaining pool at each size, stratified by label, and **the same molecule
indices are given to every arm**, so arms differ only in their features. Three
draws per (seed, size); each point is a mean over fifteen fits.

| arm | 50 | 100 | 200 | 400 | 800 | 1200 | 1500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MACCS 167 + RF | **0.8334** | **0.8612** | **0.8804** | **0.8961** | **0.9087** | **0.9170** | **0.9194** |
| PSE 57 parameters, no circuit + RF | 0.7871 | 0.8196 | 0.8437 | 0.8662 | 0.8914 | 0.8954 | 0.8991 |
| ECFP 2048 + RF | 0.7988 | 0.8247 | 0.8320 | 0.8486 | 0.8668 | 0.8758 | 0.8791 |
| 8 trivial counts + RF | 0.7694 | 0.8022 | 0.8208 | 0.8442 | 0.8592 | 0.8658 | 0.8667 |
| PSE circuit, 78 moments + RF | 0.7355 | 0.7575 | 0.7986 | 0.8279 | 0.8536 | 0.8624 | 0.8656 |
| PSE circuit, 78 moments + SVM | 0.7314 | 0.7489 | 0.7797 | 0.8011 | 0.8292 | 0.8400 | 0.8508 |

(Figure 17.) **There is no crossover at any size.** MACCS leads at all seven
sizes and the ordering is stable: across the whole sweep exactly one pair
exchanges places. The trend runs opposite to the prediction — the PSE gap to
MACCS is **largest where data is scarcest**, −0.102 at 50 training molecules
against −0.069 at 1500. Expressed as data efficiency against MACCS at 50
molecules (AUC 0.8334), the published circuit requires approximately 935
molecules to match it, a factor of nineteen.

Because low-dimensional dense features may be favoured at small *n* for reasons
unrelated to quantum mechanics, the sweep includes **eight hand-counted
descriptors** as a dimensionality control. It is the lowest-dimensional arm in
the study and it places fourth at 50 molecules, behind both fingerprints.
Dimensionality confers no advantage on this task at any size, so the absence of
a crossover for PSE is not explained by its feature count.

One cross-reference, to avoid confusion. The 57-parameter control reads 0.8991
in the last column here and 0.8949 in §8. The two are different estimators of
the same quantity: §8 is full 5-fold cross-validation over all 1955 molecules
averaged across five fold seeds, whereas this column is a single held-out fold
trained on 1500 molecules. Nothing in either section depends on the difference.

---

## 10. Discussion

### 10.1 What we claim

1. **The published 10+2 map is ill-posed.** It is not a function of the
   molecule, and 31.3 % of its predictions change when the same compound is
   written differently (§4). This should be fixed before any other claim about
   it is evaluated, and the fix is free.
2. **The structure-preserving claim is not supported as published.** Two
   aggregate qubits reproduce the whole positional map; it performs best where
   it discards the most and fails where it discards nothing (§6).
3. **The cause is alignment, and we demonstrate it by repair.** Aligning qubits
   to chemical roles raises the structural block from 0.7444 to 0.8281 and lets
   the full map exceed its own summary qubits for the first time (§7). A
   diagnosis that predicts a working repair is more than an explanation of a
   failure.
4. **CBE is a genuine improvement to the representation, and not a quantum
   result.** It raises the quantum map by +0.024 and a classical model on the
   same inputs by +0.035 — the gain belongs to the atom-selection rule, and both
   model families collect it (§5, §3).
5. **The circuit does not clear the control on its own input.** A classical model
   given the 57 gate parameters PSE loads scores 0.8949 against the circuit's
   0.8453 (§8). The evolution subtracts information.
6. **The cause is the map, not the readout.** A ladder of readouts up to the
   fidelity kernel, which compresses nothing, never reaches the control (§9.1).
   Work on this family of maps should go into the state preparation and the
   chemistry it encodes, not into richer measurement.
7. **The low-data regime closes rather than opens.** No crossover appears between
   50 and 1500 training molecules, and the gap is widest at the smallest size
   (§9.2).
8. **There is no quantum advantage here on BBBP.** The original "competitive with
   random forest" finding reflects a weak classical baseline; against MACCS the
   gap is 0.077 in the classical direction (§3).

### 10.2 What we do not claim

We do not read this as a verdict on quantum feature maps generally. Our evidence
is one map family, one task, one scale, and noiseless simulation. We read it as
evidence that a benchmark of this kind, reported as a single cross-validated
score, **cannot distinguish a structural encoding from a size-and-composition
proxy**, and that three cheap controls can:

- the **invariance test** (§4) — is the representation a function of the
  molecule at all?
- the **block ablation** (§6) — does the structure-preserving part carry signal
  over the aggregate part?
- the **parameter control** (§8) — does the circuit beat a classical model given
  its own gate parameters?

We propose all three as minimal requirements for future work in this area. The
first is structural and applies to any dataset; the second and third are
empirical and should be repeated elsewhere. We note that a map can pass all
three and still be uninteresting, and that failing any one of them is sufficient
to invalidate a quantum-advantage claim.

### 10.3 Where we would look next

The deficit is located in the state preparation (§9.1), so that is where work
should go — but not, on this evidence, by enriching what each qubit carries. We
tried the obvious version of that in §7.4 and it moved the structural block
without moving the verdict, for a structural reason that generalises: anything
added to the gate parameters is added to the classical control at the same time.

Two directions remain. First, the *entanglement* rather than the rotations: the
coupling rule here is a fixed function of graph distance, and the control shows
that the 45 coupling angles already carry most of what the map has (0.8775 on
their own). Whether a circuit can extract more from them than a forest does is
an open question that §8's control would decide cleanly. Second, every arm here
is a *fixed* map; a trainable encoding is a different object and is not tested
by these results, though it would still have to clear the control of §8.

---

## 11. Limitations

- **Simulation only.** All results are exact state-vector simulation. Shot noise
  and hardware error are not modelled; both act against the quantum arms, so the
  comparison is generous to them.
- **One task, one scale.** Conclusions are for BBBP at 1955 molecules. The
  invariance defect in §4 is structural and dataset-independent; everything in
  §6–§9 is empirical.
- **CBE's gain is suggestive, not significant** (p = 0.074).
- **The ≤10-atom band has seven negatives.** It is reported as part of a
  five-band trend, never alone.
- **Enriching the rotation angle does not help** (§7.4). Per-role properties
  raise the angle resolution from 10 distinct values to 2081 and improve the
  structural block, but leave the full circuit unchanged (p = 0.97) and widen
  its gap to its own input. We report the published Pauling rule as the primary
  encoding throughout for that reason.
- **Role assignment is greedy**, not a global optimum, and depends on a canonical
  tie-break. It is deterministic and invariant, but not proven optimal.
- **Label ceiling.** BBBP mixes passive permeability with carrier-mediated
  transport (L-DOPA crosses via LAT1). No feature map over the heavy-atom graph
  can represent carrier recognition, which bounds every arm, classical ones
  included.
- **Residual label noise.** Four tautomer groups (eight rows) carry contradictory
  labels; they are flagged, not removed.

---

## 12. Figure captions

**Figure 7 — The encoding is not a function of the molecule.** (A) Propranolol
written with eight random atom numberings. The canonical and CBE curves are
eight identical lines; the deposited-order curves are eight different molecules
as far as the model is concerned. (B) Fraction of held-out molecules whose
predicted class changes under renumbering, by atom-selection rule.

**Figure 8 — Where the signal lives.** AUC for the structural block (55
features), the summary block (23 features) and the full readout (78), for the
canonical and CBE orderings. Under CBE the summary block alone matches the full
map.

**Figure 9 — AUC by molecular size.** Five heavy-atom bands. The quantum arms
rise monotonically with size and fall to chance in the ≤10 band, where the
encoding is exact; a classical reference holds 0.78 there.

**Figure 10 — Classical baselines the original comparison omitted.** Bars are
mean AUC over five fold seeds with the seed-to-seed standard deviation; the
leaky deposited-order arm is drawn in neutral grey and excluded from the
comparison.

**Figure 11 — The alignment problem and the chemical fix.** (A) Under positional
encoding, qubit 3 holds a different kind of atom in every molecule. (B) Under
PSE it always holds the same chemical role. (C) The block ablation for all three
encodings; only PSE's structural block exceeds its own summary qubits.

**Figure 12 — What each model actually calls.** Confusion matrices out of 1955
molecules, averaged over five fold seeds, at the native and balanced thresholds.

**Figure 13 — Sensitivity against specificity at a fair operating point.**
Every arm at Youden's J, with MCC printed beside each bar.

**Figure 14 — What the classifier leans on, role by role.** Group permutation
importance on the PSE readout: the AUC lost when one qubit's features are
shuffled inside the held-out fold. Role occupancy across the dataset is printed
beside each bar.

**Figure 15 — The classical control on PSE's own input.** Panel A: out-of-fold
AUC for the circuit, for the 57 gate parameters handed over directly, and for
each block of those parameters in isolation. Panel B: the paired bootstrap
difference against the published quantum arm with its 95 % interval; an interval
clearing zero on the right means the circuit loses to that representation.

**Figure 16 — Richer readouts do not close the gap.** The same PSE states read
out with increasing fidelity: 78 Z-basis moments, 300 Pauli moments, the full
4096-outcome distribution, and the fidelity kernel, which discards nothing. The
dashed line is the classical control of §8. Panel B gives the paired bootstrap
difference against that control; every interval lies left of zero.

**Figure 17 — Learning curves on a fixed held-out fold.** 50 to 1500 training
molecules, five fold seeds by three draws per point, with every arm given
identical training subsets. Panel A: AUC against training-set size on a
logarithmic axis; the dotted line marks what the MACCS baseline already reaches
with 50 molecules. Panel B: the same data as a difference against that baseline.
No curve crosses zero at any size, and the PSE gaps are widest at the smallest
training sets.

**Figure 18 — A richer rotation angle, and a verdict that does not move.**
Panel A is a slope chart: each row is one arm, with its score under the
published Pauling rotation and under the per-role property joined by a line, so
the shift is read directly. Colour and marker shape both encode the rotation
rule. Panel B is the quantity the experiment exists for — the distance between
the circuit and a classical model given the circuit's own input — under each
rule, with 95 % paired-bootstrap intervals.

Figures 1–6 (method schematic, connectivity diagnostic, main benchmark,
gate-angle control, ROC, atom coverage) are described in `docs/WORKING_LOG.md`.

---

## 13. Reproducing

```bash
python -m analysis_features clean               # curated dataset + audit
python -m analysis_features verify              # 35 checks on the deliverable
python -m analysis_features paper-experiments   # the 14 benchmark arms
python -m analysis_features paper-figures       # Figures 1-6
python -m analysis_features reviewer-response   # invariance, baselines, ablation
python -m analysis_features pharmacophore       # PSE block ablation
python -m analysis_features reviewer-figures    # Figures 7-11
python -m analysis_features confusion           # confusion matrices, all arms
python -m analysis_features confusion-figures   # Figures 12-13
python -m analysis_features role-importance     # Figure 14
python -m analysis_features pse-control         # Figure 15  (Control 3)
python -m analysis_features pse-quantum         # Figure 16
python -m analysis_features learning-curves     # Figure 17
python -m analysis_features role-angles         # Figure 18
pytest tests/ -q                                # 350 tests
```

Outputs: `results/paper/{invariance,prediction_stability,baselines,size_split,
size_bands,qubit_ablation,pharmacophore_blocks,pharmacophore_occupancy,
confusion,role_importance,pse_control,pse_quantum,learning_curves,role_angles,
role_angle_gaps,angle_resolution}.csv` and `fig7`–`fig18` as PNG and PDF.
