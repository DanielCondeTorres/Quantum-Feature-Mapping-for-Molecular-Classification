# What does a fixed-width quantum molecular feature map encode?
## A diagnostic study of the 10+2 map on blood–brain barrier permeability

Draft methods and results. Every number is produced by a command in §7 and
committed under `results/paper/`.

> **Status.** This draft replaces an earlier version that framed the work as an
> improvement to the 10+2 feature map. The experiments requested by the QCE26
> reviewers changed the conclusion; the improvement is real but is not the
> result. The honest result is a diagnosis. See §6.

---

## Abstract (draft)

Fixed-width quantum feature maps encode a molecule by giving individual qubits
to a handful of its atoms. We study the 10+2 map on blood–brain barrier
permeability (BBBP) and report five findings that bear on how such maps should
be evaluated.

**First, the published map is not a function of the molecule.** It assigns
qubits in SMILES-parse order, so re-writing the same molecule with its atoms
renumbered — a transformation no chemist would call a change — produces a
different feature vector. On held-out molecules, **31.3 %** change their
predicted class under re-writing. We give a drop-in fix: select the encoded
atoms by a rule that depends only on the molecular graph. Two such rules,
canonical ordering and a new **Connected Backbone Embedding (CBE)**, are exactly
invariant, with a 0 % flip rate.

**Second, a connected backbone matters, and we explain why.** The entangling
layer emits a gate per bond only when both of its atoms occupy resolved qubits,
so a chemically motivated but scattered atom selection silently deletes most of
the entanglement. CBE grows the encoded region as a connected walk and raises
AUC from 0.801 to 0.835.

**Third, and decisively, the structure-preserving part of the map carries
almost none of the signal.** Discarding all ten backbone qubits and keeping only
the two aggregate "summary" qubits — 23 of 78 features, described in the
original design as dimensionality management — gives **0.837**, matching the
full twelve-qubit map (0.835). Consistent with this, the map's accuracy rises
monotonically with molecular size and falls to chance on the molecules it
encodes *exactly*, with no truncation. Eight hand-countable descriptors reach
0.850 and a 167-bit MACCS key reaches 0.912.

**Fourth, the circuit loses to its own input.** We repair the alignment with
**Pharmacophore Slot Embedding (PSE)**, in which each qubit holds a fixed named
chemical role rather than a position; this is exactly invariant and raises the
structural block from 0.744 to 0.828. PSE then admits an exact control: the
circuit is parameterised by 57 explicit numbers, so we hand those same 57
numbers to a classical model and remove the circuit. It scores **0.8949**
against the circuit's 0.8453, a paired difference of +0.054 [+0.038, +0.070].
The evolution is lossy. A ladder of richer readouts, up to the fidelity kernel
K_ij = |⟨ψ_i|ψ_j⟩|² which compresses nothing, fails to reach that number as
well, so the deficit lies in the state preparation rather than in the
measurement. PSE is best described as a competitive classical pharmacophore
descriptor.

**Fifth, scarcity does not favour the fixed map either.** A parameter-free
encoding should in principle degrade more slowly than a model that must learn
its features, which predicts a crossover at small training sets. We measure
learning curves from 50 to 1500 training molecules on a fixed scaffold-disjoint
test fold, handing every arm identical training subsets. There is no crossover
at any size: MACCS leads throughout, and the PSE gap is **widest at the smallest
training set** (−0.102 at 50 molecules against −0.069 at 1500). A
lowest-dimensional control of eight hand-counted descriptors is likewise not
favoured by scarcity, so the result is not an artefact of feature dimension.

We conclude that reported performance for this family of maps is attributable to
aggregate composition, not to the encoded molecular structure, and we propose
three minimal controls for future work: the invariance test, the backbone
ablation, and the circuit against its own gate parameters.

---

## 1. Dataset

The full MoleculeNet BBBP table (2050 rows) was curated with RDKit: 11
structures fail sanitisation, 105 are multi-fragment and reduced to the largest
carbon-containing parent, 22 rows across 11 structures carry contradictory
labels and are excluded, and 62 are duplicates. **1955 unique structures**
remain (1494 permeable, 461 not). Curation, the chemical audit and 35 automated
checks are documented in README §1.

Two properties matter here. The median molecule has 23 heavy atoms, so a
ten-atom encoding resolves a median of **43 %** of each molecule individually.
And in the raw table the deposited row index alone separates the classes;
curation removes that, but any arm reading the deposited SMILES string inherits
part of it.

## 2. The encoding under study

Twelve qubits. Ten carry one heavy atom each via `Ry(0.1 χ²)` for Pauling
electronegativity χ; two carry aggregate rotations over all remaining atoms.
Each bond contributes `Rxx(bond order / 2)`. Readout is 78 Pauli moments
(12 ⟨Z_i⟩ and 66 ⟨Z_i Z_j⟩), classified by an RBF-SVM. The published
implementation assigns atoms to qubits in RDKit SMILES-parse order.

**Protocol, identical for every arm.** 1955 molecules, 1016 Murcko scaffolds,
stratified group 5-fold cross-validation so no scaffold spans the train/test
boundary, repeated over five fold seeds (42, 7, 13, 2024, 99). SVM with fixed
`C = 10` and a `StandardScaler` fitted inside each training fold; random forests
use 500 trees. Nothing is tuned on a test fold. Paired significance uses a
molecule-level bootstrap (2000 resamples).

## 3. Is the map a function of the molecule? (Reviewer 3)

A molecule is a graph; the numbering of its atoms is a property of the file, not
of the compound. A representation that changes under renumbering is ill-posed.

We renumber each molecule's atoms at random, re-write the SMILES, and re-encode.

| atom-to-qubit rule | feature vector identical across 12 renumberings | mean deviation | predicted class changes |
|---|---:|---:|---:|
| **deposited parse order** (published) | **0 %** | 0.087 | **31.3 %** |
| canonical ordering | 100 % | 0.000 | 0 % |
| CBE | 100 % | 0.000 | 0 % |
| CBE, scaffold-seeded | 100 % | 0.000 | 0 % |

(Figure 7. Deviation is the mean absolute departure of the 78 Pauli moments,
which lie in [−1, 1].)

Nearly one prediction in three is an artifact of how the structure was typed.
This is not a small-ε effect and it is not noise: it is the same molecule
receiving a different answer. **Any score obtained under parse order is partly a
score for the file format.** The fix costs nothing — both invariant rules are
deterministic functions of the graph — and we use invariant rules everywhere
below.

## 4. A connected backbone (CBE)

**The mechanism.** An Rxx gate is emitted only when both bonded atoms sit on
backbone qubits. Selectors that rank atoms independently by chemical importance
pick roughly five disconnected fragments, and the entangling layer degenerates:

| atom ordering | backbone is one fragment | mean internal bonds | AUC |
|---|---:|---:|---:|
| canonical traversal | 100.0 % | 9.14 | 0.801 |
| chemical coverage | 34.4 % | 7.77 | 0.770 |
| importance ranking | 8.3 % | 5.26 | 0.801 |
| random permutation | 5.3 % | 4.37 | 0.745 |

The canonical baseline is connected only because a SMILES traversal is a walk —
a property of the notation, not a chemical insight.

**The method.** Given a per-atom score s(a): seed at the highest-scoring heavy
atom; repeatedly add the highest-scoring atom *bonded to the current set*; stop
at ten. The backbone is connected by construction and the qubit order is the
discovery order. Ties break on canonical index, so CBE is deterministic and
invariant (§3). Scores are fixed RDKit descriptors (per-atom TPSA, Crippen
logP and MR, donor/acceptor roles, Gasteiger charge, heteroatom and aromatic
flags); nothing is fitted to labels.

**The result.** CBE raises AUC from 0.801 to **0.835 ± 0.005**, winning in all
five fold seeds with roughly half the seed-to-seed spread. The paired bootstrap
gives Δ = +0.024, 95 % CI [−0.003, +0.051], **p = 0.074** — consistent but not
formally significant, and reported as such.

**Both ingredients are needed.** A connected walk with no atom chemistry is
significantly *worse* than the baseline (0.783, Δ = −0.030, p = 0.046);
chemistry without connectivity matches it exactly (0.801). Only the combination
improves it.

We also report a **quotient map** that contracts the molecular graph to ten
connected groups, never splitting a fused ring system, so that 100 % of heavy
atoms reach a qubit. It beats the baseline (0.824) but does not reach a
well-chosen connected backbone: contraction trades truncation loss for contrast
loss.

## 5. What the map actually encodes

Sections 3 and 4 fix and then improve the encoding. This section asks whether
the improved thing is doing what it claims.

### 5.1 The backbone contributes nothing over the summary qubits

The 78-dimensional readout splits cleanly: 55 features involve only the ten
structural qubits, 23 involve the two aggregate summary qubits. Train on each
block alone.

| feature block | features | canonical | CBE |
|---|---:|---:|---:|
| structural backbone alone | 55 | 0.744 | 0.805 |
| **summary qubits alone** | **23** | **0.784** | **0.837** |
| full 10+2 map | 78 | 0.801 | 0.835 |

(Figure 8.) Under CBE, **two aggregate qubits alone (0.8368 ± 0.0019) match the
full twelve-qubit map (0.8348 ± 0.0049)**. The ten qubits that encode atom
identity and bond topology — the entire structure-preserving claim — add
nothing on top of them. The summary qubits were introduced as dimensionality
management; they are in fact the model.

### 5.2 The map is weakest where it is most faithful (Reviewer 2)

Reviewer 2 asked for a size-stratified evaluation, expecting degradation on
large molecules where atoms are lumped together. The result is the opposite.

| heavy atoms | n | negatives | quantum canonical | quantum CBE | MACCS + RF |
|---|---:|---:|---:|---:|---:|
| ≤ 10 — **no truncation at all** | 104 | 7 | 0.44 | 0.27 | 0.78 |
| 11–12 | 62 | 14 | 0.53 | 0.70 | 0.82 |
| 13–20 | 550 | 77 | 0.69 | 0.72 | 0.84 |
| 21–30 | 883 | 194 | 0.81 | 0.85 | 0.92 |
| > 30 | 356 | 169 | 0.86 | 0.88 | 0.94 |

(Figure 9.) Performance rises monotonically with molecular size and reaches
chance on molecules with ten or fewer heavy atoms — precisely the case the
encoding represents *perfectly*, one atom per qubit, nothing discarded. A
classical reference holds 0.78 on those same molecules, so the task is learnable
there; the failure is specific to this map.

The first band has only seven negatives and must not be read as a point
estimate; the **trend across all five bands** is the finding, and it is
consistent with §5.1. The more atoms are crushed into the two summary qubits,
the better the map does, because those qubits are where the signal is.

### 5.3 Trivial and standard baselines (Reviewer 1)

Reviewer 1 objected that the original comparison used only a truncated ECFP.

| representation | model | AUC |
|---|---|---:|
| MACCS, 167 bits | RF | **0.912 ± 0.001** |
| ECFP, 2048 bits, radius 3 | RF | 0.882 ± 0.005 |
| RDKit descriptors (12) | RF | 0.871 ± 0.003 |
| **8 hand-countable counts** | RF | **0.850 ± 0.003** |
| quantum 10+2, CBE order | SVM | 0.835 ± 0.005 |
| 8 hand-countable counts | SVM | 0.824 ± 0.004 |
| quantum 10+2, canonical order | SVM | 0.801 ± 0.009 |

(Figure 10.) The eight counts are heavy atoms, bonds, heteroatoms, rings,
aromatic atoms, Σχ, mean χ and formal charge — quantities a student computes by
hand. They beat the twelve-qubit map. A standard 167-bit substructure key beats
it by 0.077.

A separate control, reported in full in README §1.7, parameterises the circuit
by its own 78 gate angles and hands them to a classical model: 0.883 with a
random forest, against 0.835 for running the circuit. The circuit does not add
information beyond its own inputs.

### 5.4 A chemical fix: Pharmacophore Slot Embedding (PSE)

Sections 5.1–5.3 say the structural qubits are idle. This section asks *why*,
and proposes a fix that follows from the answer.

**The diagnosis is alignment, not chemistry.** Feature *k* of the readout is the
moment on qubit *k*, and qubit *k* holds "the k-th atom". The third atom of
aspirin and the third atom of morphine have nothing in common, so feature 3 is
not a comparable quantity across molecules — the classifier is handed a column
that means something different in every row. The two summary qubits escape this
because an aggregate does not depend on any ordering, which is exactly why they
carry the signal.

**PSE assigns qubits to chemical roles instead of positions.** Each of the ten
qubits is a named role drawn from passive-permeation chemistry, and always
holds the atom playing it:

| qubit | role | qubit | role |
|---|---|---|---|
| q0 | basic amine nitrogen | q5 | largest aromatic system |
| q1 | strongest H-bond donor | q6 | second aromatic system |
| q2 | strongest H-bond acceptor | q7 | halogen |
| q3 | most lipophilic atom | q8 | carbonyl / sulfonyl centre |
| q4 | most polar atom | q9 | topological centre |

Roles claim their atom in priority order — rare, specific roles first — so a
generic slot cannot swallow a halogen that the halogen qubit should hold. Every
rule is a function of the graph with canonical-rank tie-breaking, so PSE is
**exactly permutation-invariant** (verified: deviation 2 × 10⁻¹⁷ over eight
renumberings). An absent role leaves its qubit in |0⟩, which is a chemical
statement rather than a missing value; molecules fill 7.4 of 10 roles on
average. Entanglement follows pharmacophore geometry: φ_ij = 1/(1 + d_ij) for
the graph distance between two role atoms, so bonded roles receive exactly the
single-bond angle of the original map.

**Result.** The block ablation of §5.1, repeated for all three encodings:

| encoding | backbone alone (55) | summary alone (23) | full map (78) | backbone gain |
|---|---:|---:|---:|---:|
| canonical | 0.744 | 0.784 | 0.801 | +0.016 |
| CBE | 0.805 | **0.837** | 0.835 | **−0.002** |
| **PSE** | **0.828** | 0.821 | **0.845** | **+0.024** |

(Figure 11.) The ten structural qubits go from 0.744 to **0.828** on their own,
and for the first time the full map clearly exceeds its own summary qubits.
PSE is the strongest quantum arm we measure (0.845).

**What this does not show.** The gain is not explained away by role presence —
the ten present/absent bits alone reach only 0.585 (SVM) — but PSE still sits
below the classical baselines of §5.3 (MACCS 0.912, ECFP 0.882, gate-angle RF
0.883) and below eight hand-countable counts with a random forest (0.850). PSE
repairs the mechanism; it does not reverse the conclusion.

### 5.5 What the models actually call, and what the roles are worth

AUC is a ranking score and says nothing about the calls a deployed model would
make. BBBP is 76.4 % permeable, so a classifier that answers "permeable" to
everything already scores 0.764 accuracy with specificity 0. We therefore
report confusion matrices at two operating points: the native threshold (SVM
decision function at 0, random forest at 0.5) and the balanced threshold
(Youden's J on the out-of-fold scores). Counts are averaged over the five fold
seeds (Figure 12).

At the balanced threshold PSE reaches sensitivity 0.848, specificity 0.726,
balanced accuracy 0.787 and MCC 0.539, against 0.834 / 0.607 for MACCS with a
random forest and 0.744 / 0.455 for the canonical 10+2 map (Figure 13). The
ordering by MCC matches the ordering by AUC with one exception: ECFP overtakes
MACCS once the threshold is tuned.

Group permutation importance on the PSE readout (Figure 14) attributes the
score to named chemistry. Scrambling the topological-centre qubit costs 0.127
AUC, the H-bond donor qubit 0.122 and the chemical summary qubit 0.109; the
weakest, the second aromatic system, still costs 0.025. Every role contributes,
which is the direct counterpart of the block ablation in §5.1: under the
positional encodings the structural qubits were inert, and under PSE they are
not. The ranking is also chemically unsurprising for passive permeation —
donors and the acyl centre as penalties, lipophilicity as a reward, the
topological centre as a shape-and-size channel.

A limitation sits underneath all of this. PSE changes **which** atom occupies a
qubit, not the number written there: the single-qubit angle remains
theta = 0.1 chi^2 with chi the Pauling electronegativity, exactly as published.
Across the 1955 molecules that angle takes only ten distinct values, and 93 %
of occupied slots carry C, N or O, i.e. three values. The richer per-atom
chemistry used to *select* the role (Crippen log P, per-atom TPSA, donor and
acceptor patterns, aromatic systems, graph centrality) is discarded once the
slot is assigned. Carrying the role-defining property into the angle is the
obvious next experiment and is not attempted here.

### 5.6 The decisive control: the circuit against its own input

PSE produces, per molecule, 57 explicit numbers — 10 role rotation angles
(0.0 where the role is absent), 45 coupling angles 1/(1+d) over every pair of
filled roles, and 2 aggregate tail angles — and the circuit sees nothing else.
It loads them as gate parameters, evolves a 12-qubit state and returns 78 Pauli
moments. The control hands the same 57 numbers to a classical model directly.
Protocol, folds, seeds and estimators are unchanged; only the circuit is removed.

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

Paired bootstrap, 2000 molecule-level resamples, one shared fold seed.

The circuit is **lossy**: its 78 outputs score below its own 57 inputs by
+0.054 [+0.038, +0.070]. Twelve numbers with the entire pharmacophore geometry
deleted already reach 0.8823. Z-basis moments of this state cannot recover the
45 coupling angles that parameterised it.

The two floors rule out the deflationary readings. The signal is not merely
which functional groups are present (occupancy alone, 0.7592) and not merely
molecular size (the aggregate tails alone, 0.7492); the circuit beats both
decisively. Role chemistry (0.7979) and role geometry (0.8775) carry separable
information and combine to 0.8949.

We therefore state the result as follows. PSE is a competitive **classical**
pharmacophore descriptor — 57 interpretable numbers within 0.017 of a 167-bit
MACCS key — and the quantum evolution placed on top of it subtracts rather than
adds. We propose this control, the circuit against its own gate parameters, as
a third minimal requirement alongside the invariance test and the block
ablation.

### 5.7 Compression is not the cause: richer readouts do not close the gap

Section 5.6 leaves a natural hypothesis. Z-basis moments are blind to the
phases the Rxx layer creates, so the circuit may lose only because 78 numbers
cannot carry a 4096-amplitude state. We tested that directly with a ladder of
readouts over the same PSE states, ending with one that compresses nothing.

| readout | what survives | model | AUC | Δ vs the control |
|---|---|---|---:|---|
| 78 ⟨Z⟩, ⟨ZZ⟩ (published) | Z basis | SVM | 0.8453 ± 0.0041 | −0.053 [−0.070, −0.037] |
| 300 Pauli moments | + X, Y phases | SVM | 0.8310 ± 0.0039 | −0.070 [−0.087, −0.055] |
| **300 Pauli moments** | + X, Y phases | **RF** | **0.8853 ± 0.0039** | **−0.012 [−0.020, −0.004]** |
| 4096 basis probabilities | all Z outcomes | SVM | 0.7927 ± 0.0081 | −0.113 [−0.136, −0.092] |
| fidelity kernel | **all amplitudes** | SVC | 0.8397 ± 0.0055 | −0.050 [−0.064, −0.037] |
| fidelity kernel, centered | all amplitudes | SVC | 0.8397 ± 0.0055 | −0.051 [−0.065, −0.037] |
| the 57 gate parameters, no circuit | — | RF | 0.8949 ± 0.0037 | reference |

The Pauli set is ⟨X_i⟩, ⟨Y_i⟩, ⟨Z_i⟩ and ⟨X_iX_j⟩, ⟨Y_iY_j⟩, ⟨Z_iZ_j⟩,
⟨X_iY_j⟩ (36 single-qubit, 264 pair). The kernel is K_ij = |⟨ψ_i|ψ_j⟩|² over
all 4096 amplitudes with SVC(kernel="precomputed").

**The hypothesis is refuted.** No readout reaches the control. The best, 300
Pauli moments with a random forest, remains 0.012 below it (p = 0.003), and the
fidelity kernel scores *below* the published 78-moment readout.

Three observations close the obvious escape routes.

1. The phases are real information but small: 300 Pauli moments with a random
   forest (0.8853) beat 78 Z moments with the same forest (0.8802), +0.005.
2. The failure is **not** exponential kernel concentration, the standard
   pathology for fidelity kernels. Off-diagonal fidelity has mean 0.284,
   minimum 0.0005, maximum 1.0: the kernel is well-spread and still loses.
   Centering leaves it unchanged, as expected for an SVC with a bias term.
3. More Z-basis resolution actively hurts. The full 4096-outcome distribution
   is the weakest arm in the study (0.7927); most outcomes are near-empty and
   contribute variance.

We therefore locate the deficit in the state preparation, not in the
measurement. The map is fixed and non-adaptive, and the similarity structure it
induces suits this task less well than what a random forest infers from the
same 57 parameters. This conclusion is not an artefact of simulation: the
fidelity kernel is precisely the quantity hardware would estimate, and finite
sampling could only degrade it.

### 5.8 Scarcity does not favour the fixed map

Every result above was measured at full data, with roughly 1564 molecules per
training fold. One regime remained in which a fixed map had a principled reason
to win, and it is the opposite one.

PSE's feature map has no parameters fitted to data. Role assignment is a
chemical rule, the rotation angles are a lookup table, and the couplings are
topological distances. Nothing in the encoding is estimated from the training
set, so nothing in it can overfit that set. A fingerprint model, by contrast,
must learn from labels alone which of its sparse bits carry permeability. The
standard argument from this asymmetry predicts a **crossover**: the fixed map
ahead when data is scarce, the learned model overtaking it as data accumulates.

We test it directly. For each of the five fold seeds, one scaffold-grouped fold
is held out as a fixed test set and never touched; training subsets are drawn
from the remaining pool at each size, stratified by label, and **the same
molecule indices are given to every arm**, so the arms differ only in their
features. Three draws per (seed, size); each point is a mean over fifteen fits.

| arm | 50 | 100 | 200 | 400 | 800 | 1200 | 1500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MACCS 167 + RF | 0.8334 | 0.8612 | 0.8804 | 0.8961 | 0.9087 | 0.9170 | 0.9194 |
| PSE 57 parameters + RF | 0.7871 | 0.8196 | 0.8437 | 0.8662 | 0.8914 | 0.8954 | 0.8991 |
| ECFP 2048 + RF | 0.7988 | 0.8247 | 0.8320 | 0.8486 | 0.8668 | 0.8758 | 0.8791 |
| 8 trivial counts + RF | 0.7694 | 0.8022 | 0.8208 | 0.8442 | 0.8592 | 0.8658 | 0.8667 |
| PSE circuit, 78 moments + RF | 0.7355 | 0.7575 | 0.7986 | 0.8279 | 0.8536 | 0.8624 | 0.8656 |
| PSE circuit, 78 moments + SVM | 0.7314 | 0.7489 | 0.7797 | 0.8011 | 0.8292 | 0.8400 | 0.8508 |

There is no crossover at any size, and the ordering is stable: across the whole
sweep exactly one pair exchanges places. The trend runs opposite to the
prediction — the PSE gap to MACCS is largest where data is scarcest, −0.102 at
50 training molecules against −0.069 at 1500. Expressed as data efficiency
against MACCS at 50 molecules (AUC 0.8334), the published circuit requires
approximately 935 molecules to match it, a factor of nineteen.

Because low-dimensional dense features may be favoured at small *n* for reasons
unrelated to quantum mechanics, the sweep includes eight hand-counted
descriptors as a dimensionality control. It is the lowest-dimensional arm and it
places fourth at 50 molecules, behind both fingerprints. Dimensionality confers
no advantage on this task at any size, so the absence of a crossover for PSE is
not explained by its feature count.

## 6. Reading of the results

1. **The published 10+2 map is ill-posed.** It is not a function of the
   molecule, and 31.3 % of its predictions change when the same molecule is
   written differently. This should be fixed before any other claim is
   evaluated, and the fix is cheap.
2. **CBE is a genuine improvement to the representation, and not a quantum
   result.** It raises the quantum map by +0.034 and a classical model on the
   same inputs by +0.035 — the gain belongs to the atom-selection rule, and both
   model families collect it equally.
3. **The structure-preserving claim is not supported as published.** Two
   aggregate qubits reproduce the whole positional map; it performs best where
   it discards the most and fails where it discards nothing. The cause is
   alignment: a qubit indexed by position holds a different kind of atom in
   every molecule. Aligning qubits to chemical roles (PSE, §5.4) repairs this —
   the structural block rises from 0.744 to 0.828 and finally adds to the
   summary qubits — which supports the diagnosis and gives the encoding a
   defensible chemical basis.
4. **There is no quantum advantage here on BBBP**, and the original
   "competitive with random forest" finding reflects a weak classical baseline.
   Against MACCS the gap is 0.077 in the classical direction.
5. **The circuit does not clear the control on its own input (§5.6).** A
   classical model given the 57 gate parameters PSE loads scores 0.8949 against
   the circuit's 0.8453. Until a quantum arm beats a classical model fed its own
   circuit parameters, nothing in its score is attributable to the evolution.
6. **The cause is the map, not the readout (§5.7).** A ladder of readouts up to
   the fidelity kernel, which compresses nothing, fails to reach the control.
   Work on this family of maps should therefore go into the state preparation
   and the chemistry it encodes, not into richer measurement.
7. **The low-data regime closes rather than opens (§5.8).** The parameter-free
   character of the map predicts an advantage when training data is scarce. No
   crossover appears between 50 and 1500 training molecules, and the gap is
   widest at the smallest size, so this avenue does not rescue the map either.

We do not read this as a verdict on quantum feature maps generally. We read it
as evidence that this benchmark, at this scale, cannot distinguish a structural
encoding from a size-and-composition proxy, and that three controls would have
caught it: the **invariance test** (§3), the **block ablation** (§5.1) and the
**parameter control** (§5.6). We propose all three as minimal requirements for
future work in this area.

## 7. Limitations

- **Simulation only.** All results are exact state-vector simulation. Shot noise
  and hardware error are not modelled; both would act against the quantum arms,
  so the comparison is generous to them.
- **The ≤10-atom band has seven negatives.** It is reported as part of a
  five-band trend, never alone.
- **CBE's gain is suggestive, not significant** (p ≈ 0.07).
- **Label ceiling.** BBBP mixes passive permeability with carrier-mediated
  transport (L-DOPA crosses via LAT1). No feature map over the heavy-atom graph
  can represent carrier recognition, which bounds every arm.
- **Residual label noise.** Four tautomer groups (eight rows) carry
  contradictory labels; they are flagged, not removed.
- **One task.** Conclusions are for BBBP. The invariance defect in §3 is
  structural and applies to any dataset; §5 is empirical and should be repeated
  elsewhere.

## 8. Figure captions

**Figure 7 — The encoding is not a function of the molecule.** (A) Propranolol
written with eight random atom numberings. The canonical and CBE curves are
eight identical lines; the deposited-order curves are eight different molecules
as far as the model is concerned. (B) Fraction of held-out molecules whose
predicted class changes when the same molecule is re-written.

**Figure 8 — Removing the ten structural qubits costs nothing.** AUC from the
backbone block alone (55 features), the summary-qubit block alone (23), and the
full map (78), for both invariant orderings. Error bars span five fold seeds.

**Figure 9 — The map is weakest where it is most faithful.** AUC by molecular
size. The shaded band is encoded with no truncation at all. Read the trend, not
the first point (seven negatives).

**Figure 10 — Classical baselines the original comparison omitted.** Bars are
measured from chance (0.5).

**Figure 11 — The alignment problem and the chemical fix.** (A) Under the
published rule, qubit q3 holds a carbon in one molecule and an oxygen in the
next, so the corresponding feature is not comparable across rows. (B) Under
PSE, each qubit holds a named chemical role, or a dot where the molecule has
none. (C) The block ablation: the ten structural qubits alone reach 0.744 when
they hold whatever atom came first and 0.828 when they hold chemical roles.

**Figure 12 — What each model actually calls.** Confusion matrices out of
fold, counts averaged over five scaffold-grouped 5-fold splits, shading by row
rate. Columns: the majority-class baseline, the published 10+2 encoding, PSE,
and MACCS with a random forest. Top row at the native threshold, bottom row at
Youden's J. At the native threshold every arm inherits the majority class and
misses most BBB− molecules.

**Figure 13 — Sensitivity against specificity at a fair operating point.**
Youden's J on the out-of-fold scores, arms ordered by Matthews correlation,
with MCC printed per arm. A model that always answers BBB+ sits at specificity
0.

**Figure 14 — What the classifier leans on, role by role.** Group permutation
importance on the PSE readout: AUC lost when every feature belonging to one
qubit is shuffled across molecules in the held-out fold, five fold seeds by
five shuffles. Groups overlap, since a pairwise moment belongs to both of its
qubits. Role occupancy across the dataset is printed beside each bar.

**Figure 16.** Richer readouts on the same PSE states, ordered by how much of
the 12-qubit state survives: 78 Z-basis moments, 300 Pauli moments, the full
4096-outcome distribution, and the fidelity kernel, which discards nothing. The
dashed line is the classical control of §5.6. Panel B gives the paired
bootstrap difference against that control; every interval lies left of zero.

**Figure 15.** The classical control on PSE's own input. Panel A: out-of-fold
AUC for the circuit, for the 57 gate parameters handed over directly, and for
each block of those parameters in isolation. Panel B: the paired bootstrap
difference against the published quantum arm with its 95 % interval; an interval
clearing zero on the right means the circuit loses to that representation.

**Figure 17.** Learning curves on a fixed scaffold-disjoint test fold, 50 to
1500 training molecules, five fold seeds by three draws per point, with every
arm given identical training subsets. Panel A: AUC against training-set size on
a logarithmic axis; the dotted line marks what the MACCS baseline already
reaches with 50 molecules. Panel B: the same data as a difference against that
baseline. No curve crosses zero at any size, and the PSE gaps are widest at the
smallest training sets.

Figures 1–6 (method schematic, connectivity diagnostic, main benchmark,
gate-angle control, ROC, atom coverage) are described in the working log.

## 9. Reproducing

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
python -m analysis_features pse-control         # Figure 15
python -m analysis_features pse-quantum         # Figure 16
python -m analysis_features learning-curves     # Figure 17
```

Outputs: `results/paper/{invariance,prediction_stability,baselines,size_split,
size_bands,qubit_ablation,pharmacophore_blocks,pharmacophore_occupancy,
confusion,role_importance,pse_control,pse_quantum,learning_curves}.csv` and
`fig7`–`fig17` as PNG and PDF.
