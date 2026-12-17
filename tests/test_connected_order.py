"""Connected selectors must stay connected; that is their whole point."""

from __future__ import annotations

import networkx as nx
import pytest

from analysis_features.connected_order import (
    central_backbone,
    connected_importance_backbone,
    connected_tpsa_backbone,
    scaffold_core_backbone,
)
from analysis_features.config import N_BACKBONE
from analysis_features.embedding import embed, heavy_atom_indices
from analysis_features.standardize import parse

SELECTORS = (
    connected_importance_backbone,
    connected_tpsa_backbone,
    scaffold_core_backbone,
    central_backbone,
)

MOLECULES = [
    "CC(C)NCC(O)COc1cccc2ccccc12",          # propranolol
    "CC(=O)Oc1ccccc1C(=O)O",                 # aspirin
    "Cn1c(=O)c2[nH]cnc2n(C)c1=O",            # theophylline
    "CCO",                                   # smaller than the backbone
    "C1CCN(CC1)Cc1cccc(c1)OCCCNC(=O)C",
    "Clc1ccc(COC(Cn2ccnc2)c2ccc(Cl)cc2Cl)c(Cl)c1",
]


def _is_connected(mol, atoms) -> bool:
    graph = nx.Graph()
    graph.add_nodes_from(atoms)
    chosen = set(atoms)
    for bond in mol.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if left in chosen and right in chosen:
            graph.add_edge(left, right)
    return graph.number_of_nodes() > 0 and nx.is_connected(graph)


@pytest.mark.parametrize("smiles", MOLECULES)
@pytest.mark.parametrize("selector", SELECTORS)
def test_backbone_is_a_connected_fragment(selector, smiles: str) -> None:
    mol = parse(smiles)
    atoms = selector(mol)
    assert _is_connected(mol, atoms)


@pytest.mark.parametrize("smiles", MOLECULES)
@pytest.mark.parametrize("selector", SELECTORS)
def test_backbone_size_and_uniqueness(selector, smiles: str) -> None:
    mol = parse(smiles)
    atoms = selector(mol)
    heavy = heavy_atom_indices(mol)
    assert len(atoms) == min(N_BACKBONE, len(heavy))
    assert len(set(atoms)) == len(atoms)
    assert set(atoms) <= set(heavy)


@pytest.mark.parametrize("selector", SELECTORS)
def test_selection_is_deterministic(selector) -> None:
    mol = parse(MOLECULES[0])
    assert selector(mol) == selector(parse(MOLECULES[0]))


@pytest.mark.parametrize(
    "order",
    ["connected_importance", "connected_tpsa", "scaffold_core", "central"],
)
def test_orders_are_reachable_through_embed(order: str) -> None:
    result = embed(MOLECULES[0], order=order, tail_mode="global")
    assert result.order == order
    assert result.features.shape == (78,)
    assert len(result.backbone_atoms) == N_BACKBONE


def test_connected_order_beats_scattered_on_internal_bonds() -> None:
    """The design claim: connected selection yields more Rxx gates in-backbone."""
    mol = parse(MOLECULES[5])
    connected = set(connected_importance_backbone(mol))
    scattered = set(
        __import__(
            "analysis_features.atom_order", fromlist=["importance_backbone"]
        ).importance_backbone(mol)
    )

    def internal_bonds(atoms):
        return sum(
            1
            for bond in mol.GetBonds()
            if bond.GetBeginAtomIdx() in atoms and bond.GetEndAtomIdx() in atoms
        )

    assert internal_bonds(connected) > internal_bonds(scattered)
