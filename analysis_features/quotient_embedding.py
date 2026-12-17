"""A quotient-graph feature map: every atom reaches a qubit.

Motivation
----------
The published 10+2 map resolves the first ten heavy atoms individually and
compresses everything else into two summary qubits. On cleaned BBBP that is the
normal case, not the exception: the median molecule has 23 heavy atoms and
94.7 % have a tail, so the map discards most of each molecule before the
entangling layer runs. The largest molecule puts 132 atoms behind 10 qubits.

That truncation also makes the map representation-dependent: *which* ten atoms
survive is decided by RDKit's canonical ranking, which is a graph invariant,
not a statement about permeability.

This module replaces truncation with coarse-graining. The heavy-atom graph is
contracted to exactly ``n_groups`` connected groups; each qubit carries one
group, and a bond between two groups becomes an Rxx between their qubits.
No atom is dropped and no atom is privileged by parse order.

Chemistry of the contraction
----------------------------
Ring systems are never split: a fused ring system is one rigid unit and is
seeded as a single group. Acyclic atoms start alone and are merged into their
smallest neighbouring group, smallest-first, until the target count is reached.
The result is close to a chemist's reading of a molecule as a scaffold plus
substituents.

Encoding
--------
Per group, the Ry angle keeps the paper's form ``ALPHA * chi**2`` applied to
the group's mean Pauling electronegativity, so a single-atom group reproduces
the published angle exactly. Group size enters through two optional global
qubits rather than by rescaling the angle, which keeps all angles comparable.
A bond between groups contributes ``bond_order / 2`` as in the paper; parallel
bonds between the same pair of groups add up, which is how a fused bond between
two ring systems stays distinguishable from a single linker bond.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from rdkit import Chem

from .atom_order import heavy_indices
from .config import ALPHA, N_QUBITS, TAIL_MARGIN
from .elements import electronegativity
from .embedding import _apply_rxx, _apply_ry, pauli_z_moments, probabilities
from .standardize import canonical_smiles, choose_parent, parse


@dataclass(frozen=True)
class GroupInfo:
    """What sits on one group qubit."""

    qubit: int
    atoms: tuple[int, ...]
    elements: tuple[str, ...]
    angle: float


@dataclass(frozen=True)
class QuotientEmbedding:
    """One molecule's coarse-grained circuit and feature vector."""

    input_smiles: str
    parent_smiles: str
    n_groups: int
    groups: tuple[GroupInfo, ...]
    global_angles: tuple[float, ...]
    bond_gates: tuple[tuple[int, int, float], ...]
    features: np.ndarray
    atoms_covered: int
    heavy_atoms: int

    @property
    def covers_every_atom(self) -> bool:
        return self.atoms_covered == self.heavy_atoms


def _ring_system_groups(mol: Chem.Mol) -> list[set[int]]:
    """Seed groups: each fused ring system together, each acyclic atom alone."""
    heavy = set(heavy_indices(mol))
    systems: list[set[int]] = []
    for ring in mol.GetRingInfo().AtomRings():
        current = set(ring) & heavy
        if not current:
            continue
        merged = [current]
        rest = []
        for system in systems:
            (merged if system & current else rest).append(system)
        combined: set[int] = set()
        for part in merged:
            combined |= part
        systems = rest + [combined]

    grouped: set[int] = set()
    for system in systems:
        grouped |= system
    return systems + [{idx} for idx in sorted(heavy - grouped)]


def _group_adjacency(
    mol: Chem.Mol, groups: list[set[int]]
) -> dict[tuple[int, int], float]:
    """Summed bond order between every pair of distinct groups."""
    owner = {atom: gid for gid, group in enumerate(groups) for atom in group}
    weights: dict[tuple[int, int], float] = {}
    for bond in mol.GetBonds():
        left = owner.get(bond.GetBeginAtomIdx())
        right = owner.get(bond.GetEndAtomIdx())
        if left is None or right is None or left == right:
            continue
        key = (min(left, right), max(left, right))
        weights[key] = weights.get(key, 0.0) + bond.GetBondTypeAsDouble()
    return weights


def contract_to_groups(mol: Chem.Mol, n_groups: int) -> list[tuple[int, ...]]:
    """Contract the heavy-atom graph to at most ``n_groups`` connected groups.

    Smallest-group-first merging keeps large rigid systems intact and absorbs
    loose substituent atoms, which is both chemically sensible and stable: the
    merge order depends on group sizes and canonical atom indices, never on the
    parse order of the SMILES string.
    """
    groups = _ring_system_groups(mol)
    if not groups:
        return []

    while len(groups) > n_groups:
        weights = _group_adjacency(mol, groups)
        if not weights:
            break
        # Merge the smallest group into its smallest neighbour; ties resolve on
        # the lowest atom index so the contraction is deterministic.
        order = sorted(
            range(len(groups)), key=lambda gid: (len(groups[gid]), min(groups[gid]))
        )
        merged = False
        for gid in order:
            neighbours = [
                other
                for (a, b) in weights
                for other in ((b,) if a == gid else (a,) if b == gid else ())
            ]
            if not neighbours:
                continue
            partner = min(
                neighbours, key=lambda o: (len(groups[o]), min(groups[o]))
            )
            groups[gid] |= groups[partner]
            groups.pop(partner)
            merged = True
            break
        if not merged:
            break

    # Report groups in a canonical order: by their lowest atom index.
    return [tuple(sorted(group)) for group in sorted(groups, key=min)]


def _global_angles(mol: Chem.Mol, groups: list[tuple[int, ...]]) -> tuple[float, float]:
    """Two bounded whole-molecule channels: size and group-size imbalance.

    Coarse-graining hides how much each qubit stands for, so size is restored
    here instead of being folded into the rotation angles.
    """
    heavy = heavy_indices(mol)
    if not heavy or not groups:
        return 0.0, 0.0
    sizes = np.asarray([len(g) for g in groups], dtype=float)
    # Saturating size channel: 40 heavy atoms maps to the top of the range.
    size = min(len(heavy) / 40.0, 1.0)
    imbalance = float(sizes.std() / sizes.mean()) if sizes.mean() else 0.0
    imbalance = min(imbalance, 1.0)

    def to_angle(value: float) -> float:
        return TAIL_MARGIN + value * (pi - 2.0 * TAIL_MARGIN)

    return to_angle(size), to_angle(imbalance)


def group_angle(symbols: tuple[str, ...], mode: str = "mean") -> float:
    """Ry angle for one group.

    ``mean`` keeps the paper's form on the group's mean electronegativity, so a
    single-atom group reproduces the published angle exactly. It has a known
    weakness: averaging over six carbons looks the same as one carbon, so large
    groups lose contrast. ``max`` instead takes the most electronegative atom,
    which is usually the pharmacophoric one; ``polar`` adds the heteroatom
    fraction so composition survives contraction.
    """
    values = [electronegativity(s) for s in symbols]
    if mode == "mean":
        return ALPHA * float(np.mean(values)) ** 2
    if mode == "max":
        return ALPHA * float(np.max(values)) ** 2
    if mode == "polar":
        hetero = sum(1 for s in symbols if s != "C") / len(symbols)
        chi = float(np.mean(values)) * (1.0 + hetero)
        return ALPHA * chi**2
    raise ValueError("mode must be 'mean', 'max' or 'polar'")


def build_quotient_statevector(
    mol: Chem.Mol, n_groups: int, use_global_qubits: bool, angle_mode: str = "mean"
) -> tuple[np.ndarray, list[GroupInfo], tuple[float, ...], list[tuple[int, int, float]]]:
    """Evolve |0...0> through the coarse-grained circuit."""
    groups = contract_to_groups(mol, n_groups)

    state = np.zeros(1 << N_QUBITS, dtype=np.complex128)
    state[0] = 1.0

    infos: list[GroupInfo] = []
    for qubit, atoms in enumerate(groups):
        symbols = tuple(mol.GetAtomWithIdx(i).GetSymbol() for i in atoms)
        angle = group_angle(symbols, angle_mode)
        _apply_ry(state, angle, qubit)
        infos.append(GroupInfo(qubit=qubit, atoms=atoms, elements=symbols, angle=angle))

    global_angles: tuple[float, ...] = ()
    if use_global_qubits:
        global_angles = _global_angles(mol, groups)
        for offset, angle in enumerate(global_angles):
            _apply_ry(state, angle, n_groups + offset)

    bond_gates: list[tuple[int, int, float]] = []
    for (left, right), total_order in sorted(_group_adjacency(mol, [set(g) for g in groups]).items()):
        if left >= n_groups or right >= n_groups:
            continue
        theta = total_order / 2.0
        _apply_rxx(state, theta, left, right)
        bond_gates.append((left, right, theta))

    return state, infos, global_angles, bond_gates


def quotient_embed(
    smiles: str,
    *,
    n_groups: int = 10,
    use_global_qubits: bool = True,
    readout: str = "z_zz",
    strip_salts: bool = True,
    angle_mode: str = "mean",
) -> QuotientEmbedding:
    """Build the coarse-grained circuit and feature vector for one molecule."""
    if not 1 <= n_groups <= N_QUBITS:
        raise ValueError(f"n_groups must be in 1..{N_QUBITS}")
    if use_global_qubits and n_groups > N_QUBITS - 2:
        raise ValueError("two qubits must stay free for the global channels")
    if readout not in {"z_zz", "full"}:
        raise ValueError("readout must be 'z_zz' or 'full'")

    original = parse(smiles)
    if original is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    parent = choose_parent(original).parent if strip_salts else original
    parent = parse(canonical_smiles(parent))

    state, infos, global_angles, gates = build_quotient_statevector(
        parent, n_groups, use_global_qubits, angle_mode
    )
    vector = probabilities(state)
    features = vector if readout == "full" else pauli_z_moments(vector)

    return QuotientEmbedding(
        input_smiles=smiles,
        parent_smiles=canonical_smiles(parent),
        n_groups=n_groups,
        groups=tuple(infos),
        global_angles=global_angles,
        bond_gates=tuple(gates),
        features=features,
        atoms_covered=sum(len(g.atoms) for g in infos),
        heavy_atoms=len(heavy_indices(parent)),
    )
