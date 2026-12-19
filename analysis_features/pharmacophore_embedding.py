"""Pharmacophore Slot Embedding (PSE): qubits are chemical roles, not positions.

Why this exists
---------------
In the 10+2 map, feature *k* of the readout is the moment on qubit *k*, and
qubit *k* holds "the k-th atom". The k-th atom of aspirin and the k-th atom of
morphine have nothing chemically in common, so feature *k* is not a comparable
quantity across molecules. The classifier sees a column that means something
different in every row.

That is the alignment problem, and it explains the diagnosis in the paper
draft: the ten structural qubits carry almost no usable signal while the two
aggregate summary qubits carry it all. Aggregates are comparable across
molecules precisely because they do not depend on any atom ordering.

PSE fixes the alignment instead of the ordering. Each qubit is assigned a
**named chemical role**, chosen for passive blood-brain barrier permeation, and
always holds the atom playing that role:

    q0  the basic amine nitrogen          q5  largest aromatic system
    q1  the strongest H-bond donor        q6  second aromatic system
    q2  the strongest H-bond acceptor     q7  the halogen
    q3  the most lipophilic atom          q8  the carbonyl / sulfonyl centre
    q4  the most polar atom               q9  the topological centre

Now ``<Z_0>`` means "the environment of the basic nitrogen" in every molecule.
A molecule with no basic nitrogen leaves q0 in |0>, which is itself a chemical
statement rather than a missing value.

Entanglement follows the pharmacophore's geometry rather than bonds alone:
roles that sit close together in the molecular graph entangle strongly, roles
far apart weakly. A pair of bonded roles receives exactly the single-bond angle
of the original map, so the two schemes agree where they overlap.

Nothing here is fitted to labels. The roles come from BBB permeation chemistry
(Lipinski 1997; Hitchcock & Pennington 2006; Wager CNS-MPO 2010) and the
per-atom numbers are RDKit's own contributions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .atom_order import atom_role_tokens, per_atom_tpsa
from .config import ALPHA, N_BACKBONE, N_QUBITS
from .elements import electronegativity
from .embedding import (
    _apply_rxx,
    _apply_ry,
    global_tail_angles,
    heavy_atom_indices,
    pauli_z_moments,
    probabilities,
)

SLOT_NAMES = (
    "basic_amine", "hbond_donor", "hbond_acceptor", "lipophilic", "polar",
    "aromatic_1", "aromatic_2", "halogen", "acyl_centre", "topological_centre",
)
assert len(SLOT_NAMES) == N_BACKBONE

HALOGENS = {"F", "Cl", "Br", "I"}

# Slots claim their atom in this order, which is NOT the qubit order. A rare,
# specific role must get first refusal: otherwise the generic "most lipophilic
# atom" slot swallows diazepam's chlorine and the halogen qubit sits empty on a
# molecule that plainly has a halogen.
FILL_ORDER = (
    "basic_amine", "halogen", "acyl_centre", "hbond_donor", "hbond_acceptor",
    "aromatic_1", "aromatic_2", "lipophilic", "polar", "topological_centre",
)
assert set(FILL_ORDER) == set(SLOT_NAMES)


@dataclass(frozen=True)
class SlotAssignment:
    """One qubit's chemical role and the atom that filled it (or none)."""

    qubit: int
    role: str
    atom_index: int | None
    element: str | None
    angle: float


def _canonical_ranks(mol: Chem.Mol) -> dict[int, int]:
    """Input-order-independent atom ranks, used to break every tie."""
    return {
        idx: rank
        for idx, rank in enumerate(Chem.CanonicalRankAtoms(mol, breakTies=True))
    }


def _crippen_logp(mol: Chem.Mol) -> dict[int, float]:
    try:
        contributions = rdMolDescriptors._CalcCrippenContribs(mol)
    except (AttributeError, RuntimeError, ValueError):
        return {}
    return {idx: float(value[0]) for idx, value in enumerate(contributions)}


def _is_amide_nitrogen(atom: Chem.Atom) -> bool:
    """N bonded to a C=O or S(=O): not basic, so not the q0 role."""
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
        merged = [s for s in systems if s & ring]
        combined = set(ring)
        for piece in merged:
            combined |= piece
            systems.remove(piece)
        systems.append(combined)
    ranks = _canonical_ranks(mol)
    return [
        sorted(system, key=lambda i: ranks[i])
        for system in sorted(
            systems,
            key=lambda s: (-len(s), min(ranks[i] for i in s)),
        )
    ]


def assign_slots(mol: Chem.Mol) -> list[int | None]:
    """Pick one atom per chemical role, or None where the role is absent.

    Slots are filled in order and an atom is used at most once, so the result
    is ten distinct atoms exactly as the original backbone has. Every rule is a
    function of the molecular graph with canonical-rank tie-breaking, so the
    assignment does not depend on how the SMILES was written.
    """
    heavy = heavy_atom_indices(mol)
    ranks = _canonical_ranks(mol)
    roles = atom_role_tokens(mol)
    tpsa = per_atom_tpsa(mol)
    logp = _crippen_logp(mol)
    systems = _aromatic_systems(mol)
    distances = Chem.GetDistanceMatrix(mol)

    taken: set[int] = set()

    def best(candidates, score) -> int | None:
        """Highest score wins; canonical rank breaks every tie."""
        free = [i for i in candidates if i not in taken]
        if not free:
            return None
        chosen = max(free, key=lambda i: (score(i), -ranks[i]))
        taken.add(chosen)
        return chosen

    def by_rank(i):
        return -ranks[i]

    rules = {
        # Basic amine: non-aromatic, non-amide nitrogen; sp3 preferred.
        "basic_amine": (
            [i for i in heavy
             if mol.GetAtomWithIdx(i).GetSymbol() == "N"
             and not mol.GetAtomWithIdx(i).GetIsAromatic()
             and not _is_amide_nitrogen(mol.GetAtomWithIdx(i))],
            lambda i: 1.0 if mol.GetAtomWithIdx(i).GetHybridization()
            == Chem.HybridizationType.SP3 else 0.0,
        ),
        "halogen": (
            [i for i in heavy
             if mol.GetAtomWithIdx(i).GetSymbol() in HALOGENS],
            lambda i: electronegativity(mol.GetAtomWithIdx(i).GetSymbol()),
        ),
        "acyl_centre": (
            [i for i in heavy
             if mol.GetAtomWithIdx(i).GetSymbol() in {"C", "S"}
             and any(b.GetBondType() == Chem.BondType.DOUBLE
                     and b.GetOtherAtom(
                         mol.GetAtomWithIdx(i)).GetSymbol() == "O"
                     for b in mol.GetAtomWithIdx(i).GetBonds())],
            lambda i: tpsa.get(i, 0.0),
        ),
        "hbond_donor": (
            [i for i in heavy if "role:donor" in roles.get(i, ())],
            lambda i: tpsa.get(i, 0.0),
        ),
        "hbond_acceptor": (
            [i for i in heavy if "role:acceptor" in roles.get(i, ())],
            lambda i: tpsa.get(i, 0.0),
        ),
        "aromatic_1": (systems[0] if len(systems) > 0 else [], by_rank),
        "aromatic_2": (systems[1] if len(systems) > 1 else [], by_rank),
        "lipophilic": (heavy, lambda i: logp.get(i, 0.0)),
        "polar": (heavy, lambda i: tpsa.get(i, 0.0)),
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
    """Same rotation as the original map; an empty role leaves the qubit at |0>."""
    if atom_index is None:
        return 0.0
    symbol = mol.GetAtomWithIdx(atom_index).GetSymbol()
    return ALPHA * electronegativity(symbol) ** 2


def pharmacophore_statevector(mol: Chem.Mol, angle_mode: str = "pauling"):
    """Evolve |0...0> through the role-aligned circuit.

    ``angle_mode="pauling"`` is the published rotation, theta = ALPHA * chi^2.
    ``angle_mode="role"`` instead writes the property that *defines* each role
    into its own angle; see :mod:`analysis_features.role_angles`. Only the ten
    backbone rotations change - the slot assignment, the couplings, the tails,
    the readout and the estimator are identical, so the two can be compared
    with nothing else moving.
    """
    from .role_angles import role_angles as _role_angles

    assignment = assign_slots(mol)
    distances = Chem.GetDistanceMatrix(mol)
    angles = _role_angles(mol, assignment, angle_mode)

    state = np.zeros(1 << N_QUBITS, dtype=np.complex128)
    state[0] = 1.0

    slots: list[SlotAssignment] = []
    for qubit, atom_index in enumerate(assignment):
        angle = angles[qubit]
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

    # Entangle every pair of filled roles by how close they sit in the graph.
    # Bonded roles (distance 1) receive 0.5, exactly the single-bond angle of
    # the original map, so the two encodings agree where they overlap.
    gates: list[tuple[int, int, float]] = []
    for left in range(N_BACKBONE):
        for right in range(left + 1, N_BACKBONE):
            a, b = assignment[left], assignment[right]
            if a is None or b is None:
                continue
            separation = float(distances[a][b])
            theta = 1.0 / (1.0 + separation)
            _apply_rxx(state, theta, left, right)
            gates.append((left, right, theta))

    backbone = [i for i in assignment if i is not None]
    tail_angles = global_tail_angles(mol, backbone)
    for offset, angle in enumerate(tail_angles):
        if angle:
            _apply_ry(state, angle, N_BACKBONE + offset)
    return state, slots, tail_angles, gates


@dataclass(frozen=True)
class PharmacophoreResult:
    features: np.ndarray
    slots: list[SlotAssignment]
    tail_angles: tuple[float, float]
    gates: list[tuple[int, int, float]]
    filled_roles: int


def pharmacophore_embed(smiles: str, readout: str = "moments",
                        angle_mode: str = "pauling") -> PharmacophoreResult:
    from .standardize import parse

    mol = parse(smiles)
    if mol is None:
        raise ValueError(f"could not parse {smiles!r}")
    state, slots, tail_angles, gates = pharmacophore_statevector(
        mol, angle_mode)
    distribution = probabilities(state)
    features = (pauli_z_moments(distribution) if readout == "moments"
                else distribution)
    return PharmacophoreResult(
        features=features,
        slots=slots,
        tail_angles=tail_angles,
        gates=gates,
        filled_roles=sum(1 for s in slots if s.atom_index is not None),
    )


# ---------------------------------------------------------------------------
# Benchmark: does role alignment make the structural block matter?
# ---------------------------------------------------------------------------

def run_benchmark(outdir=None) -> "pd.DataFrame":
    """Compare PSE against the positional encodings, block by block.

    The question is not only which encoding scores highest. It is whether the
    ten structural qubits carry anything the two aggregate qubits do not, which
    is the defect diagnosed for the positional encodings.
    """
    import pandas as pd

    from .benchmark import Arm, build_features, load_frame, scaffold_groups
    from .paper_experiments import PAPER_DIR
    from .reviewer_response import _auc_over_seeds, feature_masks

    outdir = PAPER_DIR if outdir is None else outdir
    outdir.mkdir(parents=True, exist_ok=True)

    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    smiles = list(frame["canonical_smiles"])

    results = [pharmacophore_embed(s) for s in smiles]
    encodings = {
        "canonical": build_features(
            frame, Arm("c", "canonical", strip_salts=True, tail_mode="global")),
        "CBE": build_features(
            frame, Arm("b", "connected_importance", strip_salts=True,
                       tail_mode="global")),
        "PSE (chemical roles)": np.asarray([r.features for r in results]),
    }
    masks = feature_masks()

    rows = []
    for name, X in encodings.items():
        full, full_sd, _ = _auc_over_seeds(X, y, groups, "svm")
        backbone, backbone_sd, _ = _auc_over_seeds(
            X[:, masks["backbone only (10 qubits)"]], y, groups, "svm")
        summary, summary_sd, _ = _auc_over_seeds(
            X[:, masks["summary qubits only (2 qubits)"]], y, groups, "svm")
        rows.append({
            "encoding": name,
            "auc_full": full, "sd_full": full_sd,
            "auc_backbone": backbone, "sd_backbone": backbone_sd,
            "auc_summary": summary, "sd_summary": summary_sd,
            "backbone_gain_over_summary": full - summary,
        })
        print(f"  {name:22s} full={full:.4f}  backbone={backbone:.4f}  "
              f"summary={summary:.4f}  gain={full - summary:+.4f}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(outdir / "pharmacophore_blocks.csv", index=False)

    filled = np.asarray([r.filled_roles for r in results])
    occupancy = pd.DataFrame([{
        "role": SLOT_NAMES[q],
        "qubit": q,
        "molecules_with_role": int(sum(
            1 for r in results if r.slots[q].atom_index is not None)),
        "fraction": float(np.mean([
            r.slots[q].atom_index is not None for r in results])),
    } for q in range(N_BACKBONE)])
    occupancy.to_csv(outdir / "pharmacophore_occupancy.csv", index=False)
    print(f"\n  roles filled per molecule: mean {filled.mean():.2f}/10", flush=True)
    print(occupancy.to_string(index=False), flush=True)
    return table
