"""Connected atom selectors for the ten backbone qubits.

The diagnostic that motivates this module: across every ordering already in
the repository, the fraction of molecules whose ten backbone atoms form a
*connected* subgraph tracks the AUC almost exactly.

    order                 connected   AUC
    source                   99.8 %   0.880
    canonical               100.0 %   0.801
    chemical                 33.8 %   0.766
    canonical_permuted        5.2 %   0.760

The reason is mechanical. The circuit applies one Rxx per bond, but a bond
only produces a gate when *both* of its atoms sit on backbone qubits. A
scattered selection has few internal bonds, so the entangling layer encodes
almost no substructure and the state collapses towards a product of ten
single-qubit rotations.

The existing chemical selectors (``importance``, ``community_importance``,
``property_*``) rank atoms independently and therefore pick roughly five
disconnected pieces per molecule. They buy chemistry at the cost of the only
thing the entangling layer can represent.

Every selector here keeps the backbone connected *by construction* and spends
its freedom on which connected region to take. Returned atoms are in discovery
order, so q0 is the seed and neighbours occupy adjacent qubits.
"""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from .atom_order import heavy_indices, importance_scores, per_atom_tpsa
from .config import N_BACKBONE


def _heavy_adjacency(mol: Chem.Mol) -> dict[int, list[int]]:
    """Neighbour lists restricted to heavy atoms."""
    heavy = set(heavy_indices(mol))
    adjacency: dict[int, list[int]] = {idx: [] for idx in heavy}
    for bond in mol.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if left in heavy and right in heavy:
            adjacency[left].append(right)
            adjacency[right].append(left)
    return adjacency


def _grow_connected(
    mol: Chem.Mol,
    scores: dict[int, float],
    seeds: list[int],
    n_backbone: int,
) -> tuple[int, ...]:
    """Grow a connected set from ``seeds``, always taking the best neighbour.

    Ties break on the atom index so the result is deterministic. If the
    molecule is smaller than ``n_backbone`` the whole molecule is returned; if
    the seed component is exhausted first, the next-best unused atom starts a
    new component (only possible for disconnected input, which cleaning has
    already removed).
    """
    adjacency = _heavy_adjacency(mol)
    heavy = list(adjacency)
    if not heavy:
        return ()

    def best(candidates) -> int:
        return max(candidates, key=lambda idx: (scores.get(idx, 0.0), -idx))

    chosen: list[int] = []
    taken: set[int] = set()
    frontier: set[int] = set()

    for seed in seeds:
        if seed in adjacency and seed not in taken:
            chosen.append(seed)
            taken.add(seed)
            frontier.update(n for n in adjacency[seed] if n not in taken)
            break
    if not chosen:
        seed = best(heavy)
        chosen.append(seed)
        taken.add(seed)
        frontier.update(adjacency[seed])

    while len(chosen) < n_backbone:
        frontier -= taken
        if not frontier:
            remaining = [idx for idx in heavy if idx not in taken]
            if not remaining:
                break
            nxt = best(remaining)
        else:
            nxt = best(frontier)
        chosen.append(nxt)
        taken.add(nxt)
        frontier.update(n for n in adjacency[nxt] if n not in taken)

    return tuple(chosen[:n_backbone])


def connected_importance_backbone(
    mol: Chem.Mol,
    n_backbone: int = N_BACKBONE,
    weights: dict[str, float] | None = None,
) -> tuple[int, ...]:
    """Grow from the most important atom, always adding the best neighbour.

    Same per-atom chemistry as ``importance``, but the walk may only step to a
    bonded atom, so the ten qubits always carry one connected fragment.
    """
    scores = importance_scores(mol, weights)
    seeds = sorted(scores, key=lambda idx: (-scores[idx], idx))
    return _grow_connected(mol, scores, seeds, n_backbone)


def connected_tpsa_backbone(
    mol: Chem.Mol, n_backbone: int = N_BACKBONE
) -> tuple[int, ...]:
    """Grow from the most polar atom outwards.

    Polar surface area is the single descriptor most associated with passive
    BBB permeability, so this asks whether a polarity-anchored fragment beats
    an arbitrary canonical one.
    """
    tpsa = per_atom_tpsa(mol)
    scores = {idx: tpsa.get(idx, 0.0) for idx in heavy_indices(mol)}
    seeds = sorted(scores, key=lambda idx: (-scores[idx], idx))
    return _grow_connected(mol, scores, seeds, n_backbone)


def scaffold_core_backbone(
    mol: Chem.Mol,
    n_backbone: int = N_BACKBONE,
    weights: dict[str, float] | None = None,
) -> tuple[int, ...]:
    """Prefer the Murcko scaffold, then grow into the substituents.

    The scaffold is the rigid core that carries most of a drug's permeability
    behaviour, and it is connected by definition. When the scaffold is larger
    than ten atoms the walk stays inside it; when it is smaller, the remaining
    qubits extend into the side chains by importance.
    """
    scores = importance_scores(mol, weights)
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        match = mol.GetSubstructMatch(scaffold) if scaffold.GetNumAtoms() else ()
    except (ValueError, RuntimeError):
        match = ()

    core = set(match) & set(heavy_indices(mol))
    if not core:
        return connected_importance_backbone(mol, n_backbone, weights)

    # Inside the core, prefer core atoms: a large bonus keeps the walk on the
    # scaffold until it is exhausted, after which ordinary scores take over.
    bonus = max(scores.values(), default=0.0) + 1.0
    biased = {
        idx: scores.get(idx, 0.0) + (bonus if idx in core else 0.0)
        for idx in heavy_indices(mol)
    }
    seeds = sorted(core, key=lambda idx: (-scores.get(idx, 0.0), idx))
    return _grow_connected(mol, biased, seeds, n_backbone)


def central_backbone(
    mol: Chem.Mol, n_backbone: int = N_BACKBONE
) -> tuple[int, ...]:
    """Grow from the topological centre of the molecule.

    A purely structural control for the chemical selectors: it uses no atom
    properties at all, only distance, so it isolates how much of any gain comes
    from connectivity rather than from chemistry.
    """
    from rdkit.Chem import rdmolops

    heavy = heavy_indices(mol)
    if not heavy:
        return ()
    distances = rdmolops.GetDistanceMatrix(mol)
    eccentricity = {
        idx: max(distances[idx][j] for j in heavy) for idx in heavy
    }
    scores = {idx: -eccentricity[idx] for idx in heavy}
    seeds = sorted(heavy, key=lambda idx: (eccentricity[idx], idx))
    return _grow_connected(mol, scores, seeds, n_backbone)
