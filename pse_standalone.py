"""Pharmacophore Slot Embedding (PSE): a 12-qubit feature map for molecules.

THE ONE-PARAGRAPH VERSION
-------------------------
A quantum feature map needs to say "this atom goes on that qubit". The map this
file replaces says it by *position in the SMILES string*: qubit 0 gets the first
atom written, qubit 1 the second, and so on. But the order atoms are written in
is an accident of the file, not chemistry, so qubit 3 means "an oxygen" in one
molecule and "a ring carbon" in the next, and writing the SAME molecule with its
atoms renumbered flips 31.3 % of the model's predictions.

PSE gives every qubit a fixed CHEMICAL JOB instead. Qubit 0 is always "the basic
amine", qubit 7 is always "the halogen", and so on. Each molecule is asked, for
each job: "which of your atoms does this best?" and that atom goes on the qubit.
If the molecule has no such atom (no halogen, say) the qubit is simply left
alone. Nothing depends on the order the atoms were written in.

THE TWELVE QUBITS
-----------------
    q0  basic amine        q3  lipophilic       q6  aromatic ring 2
    q1  H-bond donor       q4  polar            q7  halogen
    q2  H-bond acceptor    q5  aromatic ring 1  q8  acyl centre (C=O or S=O)
                                                q9  topological centre

    q10 summary, chemical     } NOT atoms: two numbers describing everything the
    q11 summary, structural   } ten roles did not pick (the "tail")

That is the "10+2" layout of the original map, kept as is: 10 qubits that each
carry one chosen atom, plus 2 that carry an aggregate of the rest.

THE THREE STEPS (each is one function below; read them in this order)
---------------------------------------------------------------------
  1. choose_atoms   which atom does each role pick?          -> 10 atoms (or gaps)
  2. build_state    turn the choices into a quantum state    -> 4096 amplitudes
       2a. one Ry rotation per picked atom   (angle = 0.1 * electronegativity^2)
       2b. one Rxx coupling per PAIR of picked atoms  (angle = 1 / (1 + distance))
       2c. one Ry rotation per summary qubit
  3. read_out       measure <Z_i> and <Z_i Z_j>              -> 78 numbers

The circuit is simulated exactly with numpy (no quantum SDK, no noise, no shots),
so the result is deterministic.

A WORKED EXAMPLE: propranolol  CC(C)NCC(O)COc1cccc2ccccc12
---------------------------------------------------------
    q0  basic amine       N3   the only non-amide, non-aromatic nitrogen
    q1  H-bond donor      O6   the OH. The NH is also a donor, but N3 is taken
    q2  H-bond acceptor   O8   the ether O. The OH (O6) accepts too, but is taken
    q3  lipophilic        C9   the carbon with the greasiest Crippen logP
    q4  polar             C0   every N and O is already taken, so every atom
                               left scores 0 polarity and the tie goes to the
                               lowest canonical rank
    q5  aromatic ring 1   C15  the naphthalene (the biggest ring system)
    q6  aromatic ring 2   --   only one ring system -> empty
    q7  halogen           --   no halogen -> empty
    q8  acyl centre       --   no C=O -> empty
    q9  centre            C7   the atom nearest the middle of the molecule

An empty qubit gets angle exactly 0.0 and stays |0>. That is a chemical
statement ("no halogen here"), not a missing value. 7 of the 10 roles are
filled; the 12 atoms that got no qubit are folded into q10 and q11.

WHAT COMES OUT (three numbers for one circuit; people mix them up)
------------------------------------------------------------------
    12  qubits
    57  circuit parameters  = 10 role angles + 45 pair couplings + 2 summary
    78  features            = 12 <Z_i> + 66 <Z_i Z_j>     (what the classifier sees)

USAGE
-----
    from pse_standalone import encode, pse_embed
    X = np.vstack([encode(s) for s in smiles])      # (n_molecules, 78)
    print(pse_embed("CC(=O)Oc1ccccc1C(=O)O").describe())   # what went where

`python pse_standalone.py` prints four worked molecules, shows the roles claiming
their atoms for diazepam, and runs the self-test: the features must not change
when the atoms are renumbered (they do not: the difference is 0.0).

Needs numpy and rdkit, nothing else.

TWO THINGS TO KNOW BEFORE YOU BUILD ON THIS
-------------------------------------------
  * What PSE buys you is INVARIANCE and chemical meaning, not a quantum
    advantage. In our evaluation the 57 circuit parameters fed straight to a
    classical SVM (circuit deleted) score higher than the 78 circuit features,
    and a plain fingerprint random forest scores higher still. The circuit here
    is a faithful, reproducible encoding, not evidence that evolving the state
    helps.
  * Every number marked "a choice" below (which roles, their fill order, the
    0.1 scale, the 1/(1+d) coupling) was fixed up front, not tuned per dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from typing import Callable

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures, rdMolDescriptors

__all__ = ["encode", "pse_embed", "Encoding", "Slot", "ROLES",
           "SUMMARY_QUBITS", "FILL_ORDER",
           "choose_atoms", "build_state", "read_out", "Molecule"]

N_BACKBONE = 10                   # qubits holding one atom each (q0 .. q9)
N_QUBITS = 12                     # plus two summary qubits       (q10, q11)
ALPHA = 0.1                       # a choice: rotation = ALPHA * chi^2
TAIL_MARGIN = 0.05                # summary angles stay inside [0.05, pi - 0.05]

# Pauling electronegativity (chi). It sets how far an atom's qubit is rotated:
# carbon 2.55 -> 0.650 rad, nitrogen -> 0.924, oxygen -> 1.183, chlorine -> 0.999.
# The squaring spreads heavy atoms apart so an O and a C are easy to tell apart.
PAULING = {
    "H": 2.20, "Li": 0.98, "Be": 1.57, "B": 2.04, "C": 2.55, "N": 3.04,
    "O": 3.44, "F": 3.98, "Na": 0.93, "Mg": 1.31, "Al": 1.61, "Si": 1.90,
    "P": 2.19, "S": 2.58, "Cl": 3.16, "K": 0.82, "Ca": 1.00, "Fe": 1.83,
    "Cu": 1.90, "Zn": 1.65, "Se": 2.55, "Br": 2.96, "I": 2.66,
}


# ===========================================================================
#  PART 0 -- Molecule: the chemistry every rule draws on
# ===========================================================================
#
#  A role needs two things from a molecule:
#     CANDIDATES  "which atoms are even allowed to apply?"  (e.g. only halogens)
#     SCORE       "among those, who wins?"                  (e.g. most electronegative)
#
#  This class is the shelf where both kinds of function live. Everything is
#  worked out once per molecule, up front, from the molecular GRAPH. Nothing
#  here can see the order the atoms were written in, and that is the whole
#  reason the encoding is permutation invariant.

class Molecule:
    """One molecule, with its per-atom chemistry worked out up front.

    `rank` is the one place order could leak in. It is RDKit's canonical rank:
    a number per atom that depends only on the graph, so it is itself
    order-independent. It is used ONLY to break exact ties.
    """

    _factory = None            # RDKit's pharmacophore definitions, loaded once

    def __init__(self, mol: Chem.Mol):
        self.mol = mol
        # Heavy atoms only (atomic number > 1): hydrogens never get a qubit.
        self.heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        # A unique, order-independent number for each atom. Used for tie-breaks.
        self.rank = dict(enumerate(Chem.CanonicalRankAtoms(mol, breakTies=True)))
        # distance[i][j] = number of bonds on the shortest path from atom i to j.
        self.distance = Chem.GetDistanceMatrix(mol)
        # Ertl's per-atom polar surface area, and Wildman-Crippen per-atom logP.
        self._tpsa = _contributions(rdMolDescriptors._CalcTPSAContribs, mol)
        self._logp = _contributions(rdMolDescriptors._CalcCrippenContribs, mol,
                                    first=True)
        # RDKit's own definition of which atoms can donate / accept an H-bond.
        self.donors, self.acceptors = self._pharmacophore_features()

    # -- small helpers ------------------------------------------------------

    def symbol(self, i: int) -> str:
        return self.mol.GetAtomWithIdx(i).GetSymbol()

    def atom(self, i: int) -> Chem.Atom:
        return self.mol.GetAtomWithIdx(i)

    def _pharmacophore_features(self) -> tuple[set[int], set[int]]:
        if Molecule._factory is None:
            from pathlib import Path
            Molecule._factory = ChemicalFeatures.BuildFeatureFactory(
                str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"))
        donors: set[int] = set()
        acceptors: set[int] = set()
        n = self.mol.GetNumAtoms()
        # Hydrogens are added so that N-H and O-H groups are recognised as donors;
        # the explicit H atoms (index >= n) are then thrown away again.
        for feature in Molecule._factory.GetFeaturesForMol(Chem.AddHs(self.mol)):
            ids = {i for i in feature.GetAtomIds() if i < n}
            if feature.GetFamily() == "Donor":
                donors |= ids
            elif feature.GetFamily() == "Acceptor":
                acceptors |= ids
        return donors, acceptors

    # -- CANDIDATES: which atoms may apply for a role -----------------------

    def all_heavy(self) -> list[int]:
        """Everyone. Used by the three 'generalist' roles (lipophilic, polar,
        centre), which then pick the best atom by their score."""
        return self.heavy

    def basic_nitrogens(self) -> list[int]:
        """Nitrogen that is actually basic: not aromatic, not an amide.

        An amide N is not protonated at pH 7.4, so letting it in would mix two
        different chemistries on the same qubit.
        """
        return [i for i in self.heavy
                if self.symbol(i) == "N"
                and not self.atom(i).GetIsAromatic()
                and not self._is_amide(i)]

    def halogens(self) -> list[int]:
        return [i for i in self.heavy if self.symbol(i) in {"F", "Cl", "Br", "I"}]

    def acyl_centres(self) -> list[int]:
        """C or S carrying a double bond to oxygen (a C=O or S=O centre)."""
        return [i for i in self.heavy
                if self.symbol(i) in {"C", "S"} and self._has_double_bond_to_O(i)]

    def donor_atoms(self) -> list[int]:
        return [i for i in self.heavy if i in self.donors]

    def acceptor_atoms(self) -> list[int]:
        return [i for i in self.heavy if i in self.acceptors]

    def largest_ring_system(self) -> list[int]:
        systems = self.aromatic_systems()
        return systems[0] if systems else []

    def second_ring_system(self) -> list[int]:
        systems = self.aromatic_systems()
        return systems[1] if len(systems) > 1 else []

    # -- SCORES: which applicant wins -------------------------------------
    # Higher is better. Ties are broken by canonical rank in choose_atoms().

    def prefers_sp3(self, i: int) -> float:
        """1.0 for an sp3 atom (an aliphatic amine), 0.0 otherwise."""
        return 1.0 if self.atom(i).GetHybridization() == \
            Chem.HybridizationType.SP3 else 0.0

    def electronegativity(self, i: int) -> float:
        """Pauling value, or raise.

        The map this replaces carries ten elements (H, Li, Be, B, C, N, O, F,
        S, Cl) and defaults the rest to chi = 1.0, so bromine, iodine and
        phosphorus all rotate by 0.1 * 1.0^2 = 0.1 rad. Carbon rotates by
        0.65 and an empty qubit by 0.0, so the default puts a heavy halogen
        nearer "no atom here" than "an atom". Raising is the honest option:
        add the element.
        """
        symbol = self.symbol(i)
        try:
            return PAULING[symbol]
        except KeyError:
            raise KeyError(
                f"No Pauling electronegativity for {symbol!r}. Add it to "
                "PAULING explicitly rather than defaulting silently."
            ) from None

    def polarity(self, i: int) -> float:
        """Per-atom TPSA. Note Ertl's scheme puts a carbonyl's contribution on
        the OXYGEN, so a carbonyl carbon scores 0.0."""
        return self._tpsa.get(i, 0.0)

    def greasiness(self, i: int) -> float:
        """Wildman-Crippen per-atom logP contribution."""
        return self._logp.get(i, 0.0)

    def centrality(self, i: int) -> float:
        """Negative eccentricity: highest for the atom whose farthest
        neighbour is nearest, i.e. the middle of the molecule."""
        return -float(max(self.distance[i][j] for j in self.heavy))

    def canonical_order(self, i: int) -> float:
        """Prefer the LOWEST canonical rank. Used where the rule has no
        chemical preference and any deterministic pick will do."""
        return -float(self.rank[i])

    # -- the bits of graph work the rules above need ------------------------

    def _is_amide(self, i: int) -> bool:
        """Is this atom bonded to a C or S that carries a C=O / S=O?"""
        for neighbour in self.atom(i).GetNeighbors():
            if neighbour.GetSymbol() in {"C", "S"} and any(
                    b.GetBondType() == Chem.BondType.DOUBLE
                    and b.GetOtherAtom(neighbour).GetSymbol() == "O"
                    for b in neighbour.GetBonds()):
                return True
        return False

    def _has_double_bond_to_O(self, i: int) -> bool:
        return any(b.GetBondType() == Chem.BondType.DOUBLE
                   and b.GetOtherAtom(self.atom(i)).GetSymbol() == "O"
                   for b in self.atom(i).GetBonds())

    def aromatic_systems(self) -> list[list[int]]:
        """Fused aromatic ring systems, largest first.

        Two aromatic rings that share atoms (naphthalene) count as ONE system;
        two rings joined by a single bond (biphenyl) count as two. Ties in size
        are broken by canonical rank, so the order never depends on the file.
        """
        rings = [set(r) for r in self.mol.GetRingInfo().AtomRings()
                 if all(self.atom(i).GetIsAromatic() for i in r)]
        merged: list[set[int]] = []
        for ring in rings:
            touching = [s for s in merged if s & ring]
            combined = set(ring)
            for piece in touching:
                combined |= piece
                merged.remove(piece)
            merged.append(combined)
        return [sorted(s, key=lambda i: self.rank[i])
                for s in sorted(merged,
                                key=lambda s: (-len(s),
                                               min(self.rank[i] for i in s)))]


def _contributions(function, mol, first: bool = False) -> dict[int, float]:
    try:
        values = function(mol)
    except (AttributeError, RuntimeError, ValueError):
        return {}
    return {i: float(v[0] if first else v) for i, v in enumerate(values)}


# ===========================================================================
#  PART 1 -- The ten roles, as a table  (THIS IS THE DESIGN; edit it here)
# ===========================================================================
#
#  Each row: qubit number, a name, who may apply, who wins.
#  Reading the first row aloud: "Qubit 0 is the basic amine. Candidates are the
#  basic nitrogens. The winner is the one that prefers sp3."

@dataclass(frozen=True)
class Role:
    qubit: int
    name: str
    candidates: Callable[[Molecule], list[int]]   # who may apply
    score: Callable[[Molecule, int], float]       # who wins


ROLES: tuple[Role, ...] = (
    Role(0, "basic_amine",        Molecule.basic_nitrogens,     Molecule.prefers_sp3),
    Role(1, "hbond_donor",        Molecule.donor_atoms,         Molecule.polarity),
    Role(2, "hbond_acceptor",     Molecule.acceptor_atoms,      Molecule.polarity),
    Role(3, "lipophilic",         Molecule.all_heavy,           Molecule.greasiness),
    Role(4, "polar",              Molecule.all_heavy,           Molecule.polarity),
    Role(5, "aromatic_1",         Molecule.largest_ring_system, Molecule.canonical_order),
    Role(6, "aromatic_2",         Molecule.second_ring_system,  Molecule.canonical_order),
    Role(7, "halogen",            Molecule.halogens,            Molecule.electronegativity),
    Role(8, "acyl_centre",        Molecule.acyl_centres,        Molecule.polarity),
    Role(9, "topological_centre", Molecule.all_heavy,           Molecule.centrality),
)

ROLE_NAMES = tuple(role.name for role in ROLES)

# The roles do NOT claim their atoms in qubit order (0, 1, 2, ...). One atom can
# serve only one role, so whoever goes first gets first refusal, and that matters.
# Roles 3, 4 and 9 accept ANY heavy atom, so if they went first they would take
# everything: the lipophilic slot would swallow diazepam's chlorine and the
# halogen qubit would sit empty on a molecule that plainly has one. So the rare,
# specific roles go first (amine, halogen, acyl) and the generalists go last.
# Fixing this moved the map from 0.8361 to 0.8453 AUC and halogen occupancy
# from 15.2 % to 32.1 %.
#
#     FILL_ORDER = (0, 7, 8, 1, 2, 5, 6, 3, 4, 9)
#                   amine, halogen, acyl, donor, acceptor, rings, generalists
FILL_ORDER: tuple[int, ...] = (0, 7, 8, 1, 2, 5, 6, 3, 4, 9)

assert len(ROLES) == N_BACKBONE
assert sorted(FILL_ORDER) == list(range(N_BACKBONE))


# The remaining two qubits are NOT roles, which is why they are not in ROLES:
# no atom is selected for them. Ten atoms get a qubit each; everything else in
# the molecule -- the "tail" -- is crushed into these two aggregate rotations,
# computed by summary_angles() below. That is the 10+2 of the original map and
# we did not change it.
#
# They matter more than their number suggests. In the published positional
# encoding these two qubits alone scored 0.8368 against 0.8348 for all twelve:
# the ten structure-carrying qubits were adding nothing on top of them. An
# aggregate is comparable across molecules whatever order the atoms came in,
# which is exactly why they worked while the other ten did not.
SUMMARY_QUBITS: tuple[tuple[int, str, str], ...] = (
    (10, "summary_chemical",   "how much of the molecule is left over, "
                               "and how polar it is"),
    (11, "summary_structural", "how connected the leftovers are, to each "
                               "other and to the backbone"),
)

assert len(ROLES) + len(SUMMARY_QUBITS) == N_QUBITS
assert [q for q, _, _ in SUMMARY_QUBITS] == [N_BACKBONE, N_BACKBONE + 1]


# ===========================================================================
#  PART 2 -- STEP 1: which atom goes on which qubit
# ===========================================================================

def choose_atoms(m: Molecule) -> list[int | None]:
    """One atom per role, or None where the molecule has no such atom.

    Returns a list of length 10 indexed by qubit, though it is filled in
    FILL_ORDER. An atom is used at most once.

    For each role, in FILL_ORDER:
        1. take its candidates that nobody has claimed yet  ("free")
        2. none free?  -> the role is ABSENT, the qubit stays in |0>
        3. otherwise the highest score wins; an exact tie goes to the lowest
           canonical rank (that is the `-m.rank[i]` in the key)
    """
    chosen: list[int | None] = [None] * N_BACKBONE
    taken: set[int] = set()

    for qubit in FILL_ORDER:
        role = ROLES[qubit]
        free = [i for i in role.candidates(m) if i not in taken]
        if not free:
            continue                       # role absent: qubit stays in |0>
        winner = max(free, key=lambda i: (role.score(m, i), -m.rank[i]))
        chosen[qubit] = winner
        taken.add(winner)

    return chosen


def role_angle(m: Molecule, atom: int | None) -> float:
    """The Ry rotation for one role qubit: 0.1 * chi^2 for the chosen atom.

    An absent role gives exactly 0.0, which is the identity rotation --
    a chemical statement ("no halogen here"), not a missing value."""
    return 0.0 if atom is None else ALPHA * m.electronegativity(atom) ** 2


def summary_angles(m: Molecule, backbone: list[int]) -> tuple[float, float]:
    """The two aggregate qubits, over every atom that did not get one.

    q10, chemical:   how much of the molecule is left over, and how polar it is
    q11, structural: how connected the leftovers are, to each other and to the
                     backbone

    Each is a number between 0 and 1, then stretched onto [0.05, pi - 0.05] so
    the rotation is never exactly 0 or pi (where the qubit would be pinned).
    """
    heavy = set(m.heavy)
    tail = heavy - (set(backbone) & heavy)      # atoms with no qubit of their own
    if not tail:
        return 0.0, 0.0

    # Count bonds inside the tail, and bonds that join the tail to the backbone.
    internal = interface = 0
    for bond in m.mol.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if left in tail and right in tail:
            internal += 1
        elif (left in tail) != (right in tail) and (left in heavy and right in heavy):
            interface += 1

    def fraction_with(role: str) -> float:
        """Share of tail atoms that are: a heteroatom / charged / donor / acceptor."""
        if role == "charged":
            hits = sum(m.atom(i).GetFormalCharge() != 0 for i in tail)
        elif role == "heteroatom":
            hits = sum(m.atom(i).GetAtomicNum() != 6 for i in tail)
        elif role == "donor":
            hits = sum(i in m.donors for i in tail)
        else:
            hits = sum(i in m.acceptors for i in tail)
        return hits / len(tail)

    # q10: 25 % "how big is the tail" + 75 % "how chemically interesting is it"
    chemistry = sum(fraction_with(r) for r in
                    ("heteroatom", "charged", "donor", "acceptor")) / 4.0
    chemical = 0.25 * (len(tail) / len(heavy)) + 0.75 * chemistry
    # q11: half "bonds inside the tail per tail atom", half "bonds to the backbone"
    structural = 0.5 * (min(internal / len(tail), 1.0)
                        + min(interface / len(tail), 1.0))

    squash = lambda v: TAIL_MARGIN + v * (pi - 2.0 * TAIL_MARGIN)
    return squash(chemical), squash(structural)


# ===========================================================================
#  PART 3 -- STEP 2: the circuit. Exact simulation, little-endian (Qiskit).
# ===========================================================================
#
#  The state of 12 qubits is a vector of 2^12 = 4096 complex amplitudes, one for
#  each bit-string 000000000000 ... 111111111111. "Little-endian" means qubit k
#  is bit k of the index (qubit 0 is the lowest bit), as in Qiskit.
#
#  Only two gates are needed, and both are written out by hand:
#     Ry(theta) on one qubit      rotates it by theta (a "dial" for one atom)
#     Rxx(theta) on a qubit pair  entangles the two (a "bond" between two atoms)

def _ry(state: np.ndarray, theta: float, qubit: int) -> None:
    """Rotate one qubit about Y, in place. Amplitudes where that qubit is 0 mix
    with the ones where it is 1, through a 2x2 rotation."""
    index = np.arange(state.size)
    zero = index[(index & (1 << qubit)) == 0]    # indices with that bit = 0
    one = zero | (1 << qubit)                    # the same indices with it = 1
    a0, a1 = state[zero].copy(), state[one].copy()
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    state[zero], state[one] = c * a0 - s * a1, s * a0 + c * a1


def _rxx(state: np.ndarray, theta: float, p: int, q: int) -> None:
    """Entangle qubits p and q, in place. Rxx pairs each basis state with the
    one that has BOTH bits flipped (the XOR below)."""
    partner = np.arange(state.size) ^ (1 << p) ^ (1 << q)
    state[:] = (np.cos(theta / 2.0) * state
                - 1j * np.sin(theta / 2.0) * state[partner])


def build_state(m: Molecule, chosen: list[int | None]):
    """Evolve |0...0> through the circuit. Returns (state, angles, summary, gates).

    Three stages:
      1. Ry(0.1 * chi^2) on each filled role qubit.
      2. Rxx(1 / (1 + d)) between EVERY PAIR of filled roles, d = graph
         distance. The original map emits a gate only where a BOND joins two
         backbone atoms, so a scattered backbone starves its entangling layer;
         here every pair always couples. Two bonded roles get d = 1 -> 0.5,
         exactly the original's single-bond angle, so the two agree where they
         overlap. Farther apart means a weaker coupling: d = 2 -> 0.33,
         d = 5 -> 0.17.
      3. Ry on the two summary qubits.
    """
    state = np.zeros(1 << N_QUBITS, dtype=np.complex128)
    state[0] = 1.0                                # start in |000000000000>

    # stage 1: one dial per picked atom
    angles = [role_angle(m, atom) for atom in chosen]
    for qubit, angle in enumerate(angles):
        if angle:                                 # absent role: angle 0, skip
            _ry(state, angle, qubit)

    # stage 2: couple every pair of picked atoms, by how far apart they are
    gates: list[tuple[int, int, float]] = []
    for left in range(N_BACKBONE):
        for right in range(left + 1, N_BACKBONE):
            a, b = chosen[left], chosen[right]
            if a is None or b is None:
                continue                          # no atom on one end: no gate
            theta = 1.0 / (1.0 + float(m.distance[a][b]))
            _rxx(state, theta, left, right)
            gates.append((left, right, theta))

    # stage 3: the two summary dials
    summary = summary_angles(m, [i for i in chosen if i is not None])
    for (qubit, _, _), angle in zip(SUMMARY_QUBITS, summary):
        if angle:
            _ry(state, angle, qubit)          # q10 and q11

    return state, angles, summary, gates


# ===========================================================================
#  PART 4 -- STEP 3: the readout (what the classifier gets to see)
# ===========================================================================
#
#  Measuring a qubit gives +1 (if it is 0) or -1 (if it is 1). Its average over
#  many measurements is <Z_i>. For a PAIR the average of the product is <Z_i Z_j>
#  and says whether the two qubits tend to agree. 12 + 66 = 78 numbers.

PAIRS = [(i, j) for i in range(N_QUBITS) for j in range(i + 1, N_QUBITS)]


def read_out(state: np.ndarray) -> np.ndarray:
    """12 <Z_i> then 66 <Z_i Z_j>: 78 features.

    Computed exactly from the 4096 probabilities, so there is no shot noise.
    """
    probability = np.abs(state) ** 2              # chance of each bit-string
    probability /= probability.sum()
    basis = np.arange(1 << N_QUBITS)
    # +1 where bit q of the index is 0, -1 where it is 1
    single = np.column_stack([1 - 2 * ((basis >> q) & 1) for q in range(N_QUBITS)])
    # +1 where bits i and j agree, -1 where they differ
    double = np.column_stack(
        [1 - 2 * (((basis >> i) ^ (basis >> j)) & 1) for i, j in PAIRS])
    return np.concatenate((probability @ single, probability @ double))


# ===========================================================================
#  Entry points
# ===========================================================================

@dataclass(frozen=True)
class Slot:
    """What one role picked: which atom, which element, what angle."""
    qubit: int
    role: str
    atom: int | None
    element: str | None
    angle: float

    def __str__(self) -> str:
        if self.atom is None:
            return f"q{self.qubit:<2} {self.role:<20} -- absent"
        return (f"q{self.qubit:<2} {self.role:<20} atom {self.atom:>2} = "
                f"{self.element:<2} theta = {self.angle:.3f}")


@dataclass(frozen=True)
class Encoding:
    features: np.ndarray                   # (78,) the readout
    parameters: np.ndarray                 # (57,) the circuit's whole input
    slots: list[Slot]
    summary: tuple[float, float]
    gates: list[tuple[int, int, float]]

    @property
    def filled_roles(self) -> int:
        return sum(1 for s in self.slots if s.atom is not None)

    def describe(self) -> str:
        lines = [str(s) for s in self.slots]
        lines += [f"q{qubit:<2} {name:<20} theta = {angle:.3f}   ({what})"
                  for (qubit, name, what), angle
                  in zip(SUMMARY_QUBITS, self.summary)]
        lines.append(f"{self.filled_roles}/10 roles filled, "
                     f"{len(self.gates)} Rxx gates emitted")
        return "\n".join(lines)


def encode(smiles: str) -> np.ndarray:
    """SMILES -> 78 features. This is the whole interface most callers need."""
    return pse_embed(smiles).features


def pse_embed(smiles: str) -> Encoding:
    """SMILES -> everything: features, gate parameters, and what went where."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"RDKit could not parse {smiles!r}")

    m = Molecule(mol)                                  # chemistry of each atom
    chosen = choose_atoms(m)                           # step 1: roles pick atoms
    state, angles, summary, gates = build_state(m, chosen)   # step 2: circuit

    # The 57 numbers the circuit loads, and the only thing it ever sees:
    # 10 role angles, 45 pairwise couplings, 2 summary angles. Handing these
    # straight to a classical model, circuit deleted, is the control that
    # decides whether the evolution adds anything. It does not: 0.8949 for the
    # parameters against 0.8453 for the circuit.
    coupling = {(i, j): theta for i, j, theta in gates}
    parameters = np.concatenate((
        np.array(angles, dtype=float),
        np.array([coupling.get((i, j), 0.0) for i, j in
                  ((a, b) for a in range(N_BACKBONE)
                   for b in range(a + 1, N_BACKBONE))], dtype=float),
        np.array(summary, dtype=float),
    ))

    return Encoding(
        features=read_out(state),                      # step 3: measure
        parameters=parameters,
        slots=[Slot(qubit=role.qubit, role=role.name, atom=chosen[role.qubit],
                    element=None if chosen[role.qubit] is None
                    else m.symbol(chosen[role.qubit]),
                    angle=angles[role.qubit]) for role in ROLES],
        summary=summary,
        gates=gates,
    )


# ===========================================================================
#  Demonstration and self-test
# ===========================================================================

DEMO = {
    "propranolol": "CC(C)NCC(O)COc1cccc2ccccc12",
    "diazepam":    "CN1c2ccc(Cl)cc2C(=NCC1=O)c1ccccc1",
    "caffeine":    "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "aspirin":     "CC(=O)Oc1ccccc1C(=O)O",
}


def trace(smiles: str) -> None:
    """Show the ten roles claiming their atoms, in the order they claim them."""
    m = Molecule(Chem.MolFromSmiles(smiles))
    print(f"{'#':<3}{'role (qubit)':<28}{'free':<7}{'winner'}")
    print("-" * 64)
    taken: set[int] = set()
    for step, qubit in enumerate(FILL_ORDER, start=1):
        role = ROLES[qubit]
        free = [i for i in role.candidates(m) if i not in taken]
        label = f"{role.name} (q{qubit})"
        if not free:
            print(f"{step:<3}{label:<28}{0:<7}-- ABSENT")
            continue
        winner = max(free, key=lambda i: (role.score(m, i), -m.rank[i]))
        taken.add(winner)
        print(f"{step:<3}{label:<28}{len(free):<7}{m.symbol(winner)}{winner}")


def self_test() -> None:
    """The property the whole design exists for: rewrite each molecule with its
    atoms shuffled into a different order, and check the 78 features do not move."""
    print("\nSELF-TEST -- permutation invariance")
    print("-" * 64)
    worst = 0.0
    for name, smiles in DEMO.items():
        reference = encode(smiles)
        mol = Chem.MolFromSmiles(smiles)
        for seed in range(12):
            order = list(range(mol.GetNumAtoms()))
            np.random.default_rng(seed).shuffle(order)
            rewritten = Chem.MolToSmiles(
                Chem.RenumberAtoms(mol, [int(i) for i in order]), canonical=False)
            worst = max(worst, float(np.abs(encode(rewritten) - reference).max()))
        print(f"  {name:<14} 12 renumberings  max |difference| = {worst:.2e}")
    assert worst < 1e-12, f"NOT INVARIANT: {worst}"
    print(f"\n  PASS -- worst case {worst:.2e}. Renumbering the atoms does not")
    print("  change the features. The map this replaces changes 31.3 % of its")
    print("  predicted classes under exactly this test.")


if __name__ == "__main__":
    print("Pharmacophore Slot Embedding -- each qubit is a chemical role")
    print("=" * 64)
    for name, smiles in DEMO.items():
        print(f"\n{name}   {smiles}")
        print("-" * 64)
        print(pse_embed(smiles).describe())

    print(f"\n\nHow the roles claim their atoms -- diazepam")
    print("=" * 64)
    trace(DEMO["diazepam"])
    self_test()
