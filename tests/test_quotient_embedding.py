"""The quotient map's defining property: no atom is dropped."""

from __future__ import annotations

import networkx as nx
import pytest

from analysis_features.config import N_QUBITS
from analysis_features.quotient_embedding import (
    contract_to_groups,
    group_angle,
    quotient_embed,
)
from analysis_features.standardize import parse

MOLECULES = [
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CCO",
    "C=C",
    "Clc1ccc(COC(Cn2ccnc2)c2ccc(Cl)cc2Cl)c(Cl)c1",
    "CC(C)(C)NC(=O)C1CC2CCCCC2CN1CC(O)C(Cc1ccccc1)NC(=O)C(CC(N)=O)NC(=O)c1ccc2ccccc2n1",
]


@pytest.mark.parametrize("smiles", MOLECULES)
def test_every_heavy_atom_reaches_a_qubit(smiles: str) -> None:
    result = quotient_embed(smiles, n_groups=10)
    assert result.covers_every_atom
    assert result.atoms_covered == result.heavy_atoms


@pytest.mark.parametrize("smiles", MOLECULES)
def test_groups_are_disjoint_and_connected(smiles: str) -> None:
    mol = parse(smiles)
    groups = contract_to_groups(mol, 10)
    seen: set[int] = set()
    for atoms in groups:
        assert not (seen & set(atoms)), "groups must not overlap"
        seen |= set(atoms)
        graph = nx.Graph()
        graph.add_nodes_from(atoms)
        for bond in mol.GetBonds():
            left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if left in set(atoms) and right in set(atoms):
                graph.add_edge(left, right)
        assert nx.is_connected(graph), "each group must be one fragment"


@pytest.mark.parametrize("smiles", MOLECULES)
def test_never_more_groups_than_requested(smiles: str) -> None:
    assert len(contract_to_groups(parse(smiles), 10)) <= 10


def test_single_atom_group_reproduces_the_published_angle() -> None:
    """A group of one atom must give exactly ALPHA * chi**2."""
    from analysis_features.config import ALPHA
    from analysis_features.elements import electronegativity

    for symbol in ("C", "N", "O", "Cl"):
        expected = ALPHA * electronegativity(symbol) ** 2
        assert group_angle((symbol,), "mean") == pytest.approx(expected)
        assert group_angle((symbol,), "max") == pytest.approx(expected)


def test_angle_modes_differ_on_mixed_groups() -> None:
    mixed = ("C", "C", "O")
    assert group_angle(mixed, "max") > group_angle(mixed, "mean")


def test_ring_systems_are_not_split() -> None:
    """A benzene ring must land on one qubit, never be torn apart."""
    mol = parse("CC(=O)Oc1ccccc1C(=O)O")
    ring = set(mol.GetRingInfo().AtomRings()[0])
    groups = [set(g) for g in contract_to_groups(mol, 10)]
    assert any(ring <= group for group in groups)


def test_feature_vector_shape_and_validation() -> None:
    result = quotient_embed(MOLECULES[0], n_groups=10)
    assert result.features.shape == (78,)
    assert quotient_embed(MOLECULES[0], readout="full").features.shape == (1 << N_QUBITS,)
    with pytest.raises(ValueError):
        quotient_embed(MOLECULES[0], n_groups=11, use_global_qubits=True)
    with pytest.raises(ValueError):
        quotient_embed(MOLECULES[0], readout="bogus")
