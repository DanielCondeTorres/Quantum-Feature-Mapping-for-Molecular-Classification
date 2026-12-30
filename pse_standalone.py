"""Pharmacophore Slot Embedding (PSE) -- a single self-contained file.

WHAT THIS IS
------------
A 12-qubit quantum feature map for molecules in which **each qubit is a named
chemical role, not a position in the file**.

The map it replaces (the "10+2" map) gives qubit k to "the k-th atom" of the
molecule as written. The k-th atom of aspirin and the k-th atom of morphine
have nothing in common, so feature k is not a comparable quantity across
molecules -- the classifier is handed a column that means something different
in every row. Worse, re-writing the same molecule with its atoms renumbered,
which is not a chemical change at all, produces a different feature vector:
31.3 % of held-out predictions flip.

PSE fixes the alignment. Qubit 0 is always the basic amine nitrogen, qubit 7 is
always the halogen, and so on. Every selection rule is a function of the
molecular graph with canonical-rank tie-breaking, so the encoding is **exactly
permutation invariant**: renumber the atoms however you like and the 78
features come back bit-identical.

    q0  basic amine nitrogen        q5  largest aromatic system
    q1  strongest H-bond donor      q6  second aromatic system
    q2  strongest H-bond acceptor   q7  halogen
    q3  most lipophilic atom        q8  carbonyl / sulfonyl centre
    q4  most polar atom             q9  topological centre
    q10, q11  aggregate summaries of every atom that did not get a qubit

Nothing here is fitted to labels. The roles come from passive blood-brain
barrier permeation chemistry (Lipinski 1997; Hitchcock & Pennington 2006;
Wager CNS-MPO 2010) and every per-atom number is RDKit's own.

HOW TO USE IT
-------------
    from pse_standalone import pse_embed

    result = pse_embed("CC(C)NCC(O)COc1cccc2ccccc12")   # propranolol
    result.features          # (78,) float64 -- feed this to any classifier
    result.slots             # which atom landed on which qubit, and why
    result.parameters        # the 57 gate parameters the circuit actually loads

Run it directly for a demonstration and a self-test:

    python pse_standalone.py

REQUIREMENTS
------------
    numpy, rdkit        (pip install numpy rdkit)

Nothing else -- no project checkout, no quantum SDK. The circuit is simulated
exactly with a 4096-amplitude state vector, which is small enough to be
instant.

SCOPE
-----
This file is the published Pauling rotation, theta = 0.1 * chi^2, which is the
primary encoding reported in the paper. A variant that writes each role's own
defining property into its angle lives in the full project
(`analysis_features/role_angles.py`); it raises the angle resolution from 10
distinct values to 2081 but does not change any conclusion, so it is left out
here to keep this file to one page of concepts.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures, rdMolDescriptors

__all__ = ["pse_embed", "PSEResult", "SlotAssignment", "assign_slots",
           "pse_statevector", "SLOT_NAMES", "FILL_ORDER"]

# ---------------------------------------------------------------------------
# Constants -- identical to the published map, so the two agree where they
# overlap and any difference is attributable to the slot assignment alone.
# ---------------------------------------------------------------------------

N_BACKBONE = 10      # qubits that each carry one atom
N_TAIL = 2           # aggregate summary qubits
N_QUBITS = N_BACKBONE + N_TAIL
ALPHA = 0.1          # theta_atom = ALPHA * electronegativity ** 2
TAIL_MARGIN = 0.05   # summary angles live in [margin, pi - margin]

# Pauling electronegativities. Deliberately explicit: the original circuit used
# `EN_MAP.get(symbol, 1.0)`, so any element outside its short table silently
# received the same angle as carbon. Here an unknown element raises.
PAULING_EN: dict[str, float] = {
    "H": 2.20, "Li": 0.98, "Be": 1.57, "B": 2.04, "C": 2.55, "N": 3.04,
    "O": 3.44, "F": 3.98, "Na": 0.93, "Mg": 1.31, "Al": 1.61, "Si": 1.90,
    "P": 2.19, "S": 2.58, "Cl": 3.16, "K": 0.82, "Ca": 1.00, "Fe": 1.83,
    "Cu": 1.90, "Zn": 1.65, "Se": 2.55, "Br": 2.96, "I": 2.66,
}

HALOGENS = {"F", "Cl", "Br", "I"}

SLOT_NAMES = (
    "basic_amine", "hbond_donor", "hbond_acceptor", "lipophilic", "polar",
    "aromatic_1", "aromatic_2", "halogen", "acyl_centre", "topological_centre",
)

# Slots claim their atom in THIS order, which is NOT the qubit order. A rare,
# specific role must get first refusal: the last three rules accept any heavy
# atom, so if the generic "most lipophilic atom" slot went first it would
# swallow diazepam's chlorine and leave the halogen qubit empty on a molecule
# that plainly has a halogen. This is not hypothetical -- fixing it moved the
# full map from 0.8361 to 0.8453 AUC and halogen occupancy from 15.2 % to
# 32.1 %.
FILL_ORDER = (
    "basic_amine", "halogen", "acyl_centre", "hbond_donor", "hbond_acceptor",
    "aromatic_1", "aromatic_2", "lipophilic", "polar", "topological_centre",
)

assert len(SLOT_NAMES) == N_BACKBONE
assert set(FILL_ORDER) == set(SLOT_NAMES)


def electronegativity(symbol: str) -> float:
    """Pauling value, or raise. A silent numeric default is not allowed."""
    try:
        return PAULING_EN[symbol]
    except KeyError:
        raise KeyError(
            f"No Pauling electronegativity for {symbol!r}. Add it to "
            "PAULING_EN explicitly; a silent default would hand this element "
            "the same angle as carbon without telling you."
        ) from None


# ---------------------------------------------------------------------------
# Per-atom chemistry, all of it straight from RDKit
# ---------------------------------------------------------------------------

_FACTORY = None


def _feature_factory():
    """RDKit's pharmacophore feature factory, built once and reused."""
    global _FACTORY
    if _FACTORY is None:
        from pathlib import Path
        definition = Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"
        _FACTORY = ChemicalFeatures.BuildFeatureFactory(str(definition))
    return _FACTORY


def heavy_atom_indices(mol: Chem.Mol) -> list[int]:
    """Indices of non-hydrogen atoms."""
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]


def canonical_ranks(mol: Chem.Mol) -> dict[int, int]:
    """Input-order-independent atom ranks. Every tie below breaks on these,
    which is the single reason the whole encoding is permutation invariant."""
    return {
        idx: rank
        for idx, rank in enumerate(Chem.CanonicalRankAtoms(mol, breakTies=True))
    }


def role_tokens(mol: Chem.Mol) -> dict[int, set[str]]:
    """Per-atom tokens: donor, acceptor, heteroatom, charged.

    Donors and acceptors come from RDKit's own pharmacophore definitions,
    evaluated on the molecule with explicit hydrogens added.
    """
    donors: set[int] = set()
    acceptors: set[int] = set()
    for feature in _feature_factory().GetFeaturesForMol(Chem.AddHs(mol)):
        atom_ids = {i for i in feature.GetAtomIds() if i < mol.GetNumAtoms()}
        if feature.GetFamily() == "Donor":
            donors.update(atom_ids)
        elif feature.GetFamily() == "Acceptor":
            acceptors.update(atom_ids)

    tokens: dict[int, set[str]] = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        idx = atom.GetIdx()
        roles: set[str] = set()
        if atom.GetFormalCharge() != 0:
            roles.add("charged")
        if idx in donors:
            roles.add("donor")
        if idx in acceptors:
            roles.add("acceptor")
        if atom.GetAtomicNum() != 6:
            roles.add("heteroatom")
        tokens[idx] = roles
    return tokens


def per_atom_tpsa(mol: Chem.Mol) -> dict[int, float]:
    """RDKit's per-atom topological polar surface contribution, in A^2.

    Note for anyone extending this: Ertl's scheme places a carbonyl's polar
    contribution on the OXYGEN, so a carbonyl CARBON scores 0.0. That is why
    the acyl-centre slot is scored by TPSA for *selection* but would need a
    different property if you ever wrote it into the rotation angle.
    """
    try:
        contributions = rdMolDescriptors._CalcTPSAContribs(mol)
    except (AttributeError, RuntimeError, ValueError):
        contributions = ()
    return {
        idx: float(contributions[idx])
        for idx in range(mol.GetNumAtoms())
        if idx < len(contributions)
    }


def per_atom_logp(mol: Chem.Mol) -> dict[int, float]:
    """Wildman-Crippen per-atom logP contributions."""
    try:
        contributions = rdMolDescriptors._CalcCrippenContribs(mol)
    except (AttributeError, RuntimeError, ValueError):
        return {}
    return {idx: float(value[0]) for idx, value in enumerate(contributions)}


def _is_amide_nitrogen(atom: Chem.Atom) -> bool:
    """N bonded to a C=O or S(=O). Not protonated at pH 7.4, so not basic --
    letting amides into the q0 role would mix two different chemistries."""
    for neighbour in atom.GetNeighbors():
        if neighbour.GetSymbol() not in {"C", "S"}:
            continue
        for bond in neighbour.GetBonds():
            other = bond.GetOtherAtom(neighbour)
            if (bond.GetBondType() == Chem.BondType.DOUBLE
                    and other.GetSymbol() == "O"):
                return True
    return False


def _aromatic_systems(mol: Chem.Mol) -> list[list[int]]:
    """Fused aromatic ring systems, largest first, deterministically ordered."""
    rings = [
        set(ring) for ring in mol.GetRingInfo().AtomRings()
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
    ]
    systems: list[set[int]] = []
    for ring in rings:
        touching = [s for s in systems if s & ring]
        combined = set(ring)
        for piece in touching:
            combined |= piece
            systems.remove(piece)
        systems.append(combined)

    ranks = canonical_ranks(mol)
    return [
        sorted(system, key=lambda i: ranks[i])
        for system in sorted(systems,
                             key=lambda s: (-len(s), min(ranks[i] for i in s)))
    ]


# ---------------------------------------------------------------------------
# Step 1 of the encoding: which atom goes on which qubit
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SlotAssignment:
    """One qubit's chemical role and the atom that filled it, if any."""

    qubit: int
    role: str
    atom_index: int | None
    element: str | None
    angle: float

    def __str__(self) -> str:
        if self.atom_index is None:
            return f"q{self.qubit:<2} {self.role:<20} -- absent"
        return (f"q{self.qubit:<2} {self.role:<20} "
                f"atom {self.atom_index:>2} = {self.element:<2} "
                f"theta = {self.angle:.3f}")


def assign_slots(mol: Chem.Mol) -> list[int | None]:
    """Pick one atom per chemical role, or None where the role is absent.

    Each rule is a pair (candidates, score); the highest score wins and the
    canonical rank breaks every tie. An atom is used at most once, so the
    result is ten distinct atoms exactly as the original backbone has.

    Returns a list of length 10 indexed by QUBIT (the SLOT_NAMES order), even
    though the slots are filled in FILL_ORDER.
    """
    heavy = heavy_atom_indices(mol)
    ranks = canonical_ranks(mol)
    roles = role_tokens(mol)
    tpsa = per_atom_tpsa(mol)
    logp = per_atom_logp(mol)
    systems = _aromatic_systems(mol)
    distances = Chem.GetDistanceMatrix(mol)

    taken: set[int] = set()

    def best(candidates, score) -> int | None:
        free = [i for i in candidates if i not in taken]
        if not free:
            return None
        chosen = max(free, key=lambda i: (score(i), -ranks[i]))
        taken.add(chosen)
        return chosen

    def by_rank(i):
        return -ranks[i]

    rules = {
        # Non-aromatic, non-amide nitrogen; sp3 preferred over sp2.
        "basic_amine": (
            [i for i in heavy
             if mol.GetAtomWithIdx(i).GetSymbol() == "N"
             and not mol.GetAtomWithIdx(i).GetIsAromatic()
             and not _is_amide_nitrogen(mol.GetAtomWithIdx(i))],
            lambda i: 1.0 if mol.GetAtomWithIdx(i).GetHybridization()
            == Chem.HybridizationType.SP3 else 0.0,
        ),
        # F > Cl > Br > I, by electronegativity.
        "halogen": (
            [i for i in heavy
             if mol.GetAtomWithIdx(i).GetSymbol() in HALOGENS],
            lambda i: electronegativity(mol.GetAtomWithIdx(i).GetSymbol()),
        ),
        # C or S carrying a double bond to oxygen.
        "acyl_centre": (
            [i for i in heavy
             if mol.GetAtomWithIdx(i).GetSymbol() in {"C", "S"}
             and any(b.GetBondType() == Chem.BondType.DOUBLE
                     and b.GetOtherAtom(mol.GetAtomWithIdx(i)).GetSymbol() == "O"
                     for b in mol.GetAtomWithIdx(i).GetBonds())],
            lambda i: tpsa.get(i, 0.0),
        ),
        "hbond_donor": (
            [i for i in heavy if "donor" in roles.get(i, set())],
            lambda i: tpsa.get(i, 0.0),
        ),
        "hbond_acceptor": (
            [i for i in heavy if "acceptor" in roles.get(i, set())],
            lambda i: tpsa.get(i, 0.0),
        ),
        "aromatic_1": (systems[0] if len(systems) > 0 else [], by_rank),
        "aromatic_2": (systems[1] if len(systems) > 1 else [], by_rank),
        "lipophilic": (heavy, lambda i: logp.get(i, 0.0)),
        "polar": (heavy, lambda i: tpsa.get(i, 0.0)),
        # Lowest eccentricity: the atom whose farthest neighbour is nearest.
        "topological_centre": (
            heavy,
            lambda i: -float(max(distances[i][j] for j in heavy)),
        ),
    }

    chosen: dict[str, int | None] = {}
    for role in FILL_ORDER:
        candidates, score = rules[role]
        chosen[role] = best(candidates, score)
    return [chosen[role] for role in SLOT_NAMES]


def slot_angle(mol: Chem.Mol, atom_index: int | None) -> float:
    """The published rotation. An absent role leaves its qubit in |0>, which is
    a chemical statement ("no halogen here"), not a missing value."""
    if atom_index is None:
        return 0.0
    return ALPHA * electronegativity(
        mol.GetAtomWithIdx(atom_index).GetSymbol()) ** 2


def summary_angles(mol: Chem.Mol, backbone: list[int]) -> tuple[float, float]:
    """The two aggregate qubits (q10, q11) over every atom without a qubit.

    Chemical channel: size fraction plus heteroatom/charge/donor/acceptor
    prevalence. Structural channel: internal tail bonds and tail-backbone
    bonds. Both are squashed into [TAIL_MARGIN, pi - TAIL_MARGIN].
    """
    heavy = set(heavy_atom_indices(mol))
    backbone_set = set(backbone) & heavy
    tail = heavy - backbone_set
    if not tail:
        return 0.0, 0.0

    internal = interface = 0
    for bond in mol.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if left in tail and right in tail:
            internal += 1
        elif (left in tail and right in backbone_set) or (
                right in tail and left in backbone_set):
            interface += 1

    roles = role_tokens(mol)
    role_fraction_mean = sum(
        sum(role in roles.get(idx, set()) for idx in tail) / len(tail)
        for role in ("heteroatom", "charged", "donor", "acceptor")
    ) / 4.0
    size_fraction = len(tail) / max(1, len(heavy))

    chemical = 0.25 * size_fraction + 0.75 * role_fraction_mean
    structural = 0.5 * (min(internal / len(tail), 1.0)
                        + min(interface / len(tail), 1.0))

    def to_angle(value: float) -> float:
        return TAIL_MARGIN + value * (pi - 2.0 * TAIL_MARGIN)

    return to_angle(chemical), to_angle(structural)


# ---------------------------------------------------------------------------
# Step 2: the circuit. Exact state-vector simulation, little-endian (Qiskit).
# ---------------------------------------------------------------------------

def _apply_ry(state: np.ndarray, theta: float, qubit: int) -> None:
    indices = np.arange(state.size)
    zero = indices[(indices & (1 << qubit)) == 0]
    one = zero | (1 << qubit)
    a0, a1 = state[zero].copy(), state[one].copy()
    cosine, sine = np.cos(theta / 2.0), np.sin(theta / 2.0)
    state[zero] = cosine * a0 - sine * a1
    state[one] = sine * a0 + cosine * a1


def _apply_rxx(state: np.ndarray, theta: float, q1: int, q2: int) -> None:
    indices = np.arange(state.size)
    partner = indices ^ (1 << q1) ^ (1 << q2)
    state[:] = (np.cos(theta / 2.0) * state
                - 1j * np.sin(theta / 2.0) * state[partner])


def pse_statevector(mol: Chem.Mol):
    """Evolve |0...0> through the role-aligned circuit.

    Returns (state, slots, summary_angles, gates).

    Three stages:

      1. Ry(0.1 * chi^2) on each filled role qubit. Absent role -> no gate.
      2. Rxx(1 / (1 + d)) between EVERY PAIR of filled roles, where d is the
         graph distance between their atoms. Note the difference from the
         original map, which emits a gate only where a BOND joins two backbone
         atoms: a scattered backbone there starves the entangling layer, while
         here every pair always couples. Two bonded roles get d = 1 -> theta =
         0.5, exactly the single-bond angle of the original, so the two
         encodings agree where they overlap.
      3. Ry on the two summary qubits.
    """
    assignment = assign_slots(mol)
    distances = Chem.GetDistanceMatrix(mol)

    state = np.zeros(1 << N_QUBITS, dtype=np.complex128)
    state[0] = 1.0

    slots: list[SlotAssignment] = []
    for qubit, atom_index in enumerate(assignment):
        angle = slot_angle(mol, atom_index)
        if angle:
            _apply_ry(state, angle, qubit)
        slots.append(SlotAssignment(
            qubit=qubit,
            role=SLOT_NAMES[qubit],
            atom_index=atom_index,
            element=None if atom_index is None
            else mol.GetAtomWithIdx(atom_index).GetSymbol(),
            angle=angle,
        ))

    gates: list[tuple[int, int, float]] = []
    for left in range(N_BACKBONE):
        for right in range(left + 1, N_BACKBONE):
            a, b = assignment[left], assignment[right]
            if a is None or b is None:
                continue
            theta = 1.0 / (1.0 + float(distances[a][b]))
            _apply_rxx(state, theta, left, right)
            gates.append((left, right, theta))

    backbone = [i for i in assignment if i is not None]
    tails = summary_angles(mol, backbone)
    for offset, angle in enumerate(tails):
        if angle:
            _apply_ry(state, angle, N_BACKBONE + offset)

    return state, slots, tails, gates


# ---------------------------------------------------------------------------
# Step 3: the readout
# ---------------------------------------------------------------------------

PAIRS = [(i, j) for i in range(N_QUBITS) for j in range(i + 1, N_QUBITS)]


def pauli_z_moments(state: np.ndarray) -> np.ndarray:
    """12 <Z_i> and 66 <Z_i Z_j>, in that order: 78 features."""
    probability = np.abs(state) ** 2
    probability = probability / probability.sum()
    basis = np.arange(1 << N_QUBITS)
    single = np.column_stack(
        [1 - 2 * ((basis >> q) & 1) for q in range(N_QUBITS)])
    double = np.column_stack(
        [1 - 2 * (((basis >> i) ^ (basis >> j)) & 1) for i, j in PAIRS])
    return np.concatenate((probability @ single, probability @ double))


@dataclass(frozen=True)
class PSEResult:
    features: np.ndarray                     # (78,) the readout
    slots: list[SlotAssignment]              # what sits on q0..q9
    summary: tuple[float, float]             # the q10, q11 angles
    gates: list[tuple[int, int, float]]      # (qubit, qubit, theta)
    parameters: np.ndarray                   # (57,) the circuit's whole input
    filled_roles: int

    def describe(self) -> str:
        lines = [str(slot) for slot in self.slots]
        lines.append(f"q10 summary (chemical)   theta = {self.summary[0]:.3f}")
        lines.append(f"q11 summary (structural) theta = {self.summary[1]:.3f}")
        lines.append(f"{self.filled_roles}/10 roles filled, "
                     f"{len(self.gates)} Rxx gates emitted")
        return "\n".join(lines)


def gate_parameters(slots, summary, gates) -> np.ndarray:
    """The 57 numbers the circuit loads, and the only thing it ever sees:
    10 role angles, 45 pairwise couplings, 2 summary angles.

    Handing these straight to a classical model, with the circuit deleted, is
    the control that decides whether the evolution adds anything. In the paper
    it does not: 0.8949 for the parameters against 0.8453 for the circuit.
    """
    angles = np.array([slot.angle for slot in slots], dtype=float)
    coupling = {(i, j): theta for i, j, theta in gates}
    pairs = np.array(
        [coupling.get((i, j), 0.0)
         for i in range(N_BACKBONE) for j in range(i + 1, N_BACKBONE)],
        dtype=float)
    return np.concatenate((angles, pairs, np.asarray(summary, dtype=float)))


def pse_embed(smiles: str) -> PSEResult:
    """Encode one SMILES. Raises ValueError if RDKit cannot parse it."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"RDKit could not parse {smiles!r}")

    state, slots, summary, gates = pse_statevector(mol)
    return PSEResult(
        features=pauli_z_moments(state),
        slots=slots,
        summary=summary,
        gates=gates,
        parameters=gate_parameters(slots, summary, gates),
        filled_roles=sum(1 for s in slots if s.atom_index is not None),
    )


# ---------------------------------------------------------------------------
# Demonstration and self-test
# ---------------------------------------------------------------------------

def _renumbered(smiles: str, seed: int) -> str:
    """Re-write a SMILES with its atoms in a different order. Same molecule."""
    mol = Chem.MolFromSmiles(smiles)
    order = list(range(mol.GetNumAtoms()))
    np.random.default_rng(seed).shuffle(order)
    return Chem.MolToSmiles(Chem.RenumberAtoms(mol, [int(i) for i in order]),
                            canonical=False)


def _self_test() -> None:
    """The property the whole design exists for: the encoding is a function of
    the molecule, not of the file it was written in."""
    print("\nSELF-TEST -- permutation invariance")
    print("-" * 68)
    worst = 0.0
    for name, smiles in _DEMO.items():
        reference = pse_embed(smiles).features
        deviations = [
            float(np.abs(pse_embed(_renumbered(smiles, seed)).features
                         - reference).max())
            for seed in range(12)
        ]
        worst = max(worst, max(deviations))
        print(f"  {name:<14} 12 renumberings, max |difference| = "
              f"{max(deviations):.2e}")
    assert worst < 1e-12, f"NOT INVARIANT: {worst}"
    note = ("exactly zero" if worst == 0.0
            else "floating-point noise, not a representational difference")
    print(f"\n  worst case over all molecules: {worst:.2e}  ({note})")
    print("  PASS -- renumbering the atoms does not change the features.")
    print("\n  For contrast, the map this replaces changes 31.3 % of its")
    print("  predicted classes under exactly this test.")


_DEMO = {
    "propranolol": "CC(C)NCC(O)COc1cccc2ccccc12",
    "diazepam":    "CN1c2ccc(Cl)cc2C(=NCC1=O)c1ccccc1",
    "caffeine":    "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "aspirin":     "CC(=O)Oc1ccccc1C(=O)O",
}

if __name__ == "__main__":
    print("Pharmacophore Slot Embedding -- 12 qubits, each one a chemical role")
    print("=" * 68)
    for name, smiles in _DEMO.items():
        result = pse_embed(smiles)
        print(f"\n{name}   {smiles}")
        print("-" * 68)
        print(result.describe())
        print(f"features {result.features.shape}, "
              f"gate parameters {result.parameters.shape}")
    _self_test()
