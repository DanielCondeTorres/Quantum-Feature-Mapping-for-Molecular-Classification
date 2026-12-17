"""The experiments answering the QCE26 reviews."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest
from rdkit import Chem

from analysis_features.embedding import embed
from analysis_features.reviewer_response import (
    QUBIT_PAIR_LIST,
    RDKIT_DESCRIPTORS,
    TRIVIAL_NAMES,
    ecfp,
    feature_masks,
    maccs,
    rdkit_descriptors,
    renumbered_smiles,
    trivial_descriptors,
)
from analysis_features.standardize import canonical_smiles, parse

PROPRANOLOL = "CC(C)NCC(O)COc1cccc2ccccc12"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


def test_renumbering_preserves_the_molecule() -> None:
    """The test is only meaningful if re-writing changes nothing chemically."""
    mol = parse(PROPRANOLOL)
    reference = canonical_smiles(mol)
    for seed in range(8):
        variant = renumbered_smiles(mol, seed)
        assert canonical_smiles(parse(variant)) == reference


def test_renumbering_actually_reorders_the_atoms() -> None:
    mol = parse(PROPRANOLOL)
    variants = {renumbered_smiles(mol, seed) for seed in range(8)}
    assert len(variants) > 1


@pytest.mark.parametrize("order", ["canonical", "connected_importance",
                                   "scaffold_core"])
def test_graph_based_orders_are_permutation_invariant(order: str) -> None:
    """A representation of a graph must not depend on how it was numbered."""
    mol = parse(PROPRANOLOL)
    vectors = [
        embed(renumbered_smiles(mol, seed), order=order, strip_salts=True,
              tail_mode="global").features
        for seed in range(8)
    ]
    for vector in vectors[1:]:
        assert np.allclose(vector, vectors[0], atol=1e-9)


def test_parse_order_is_not_invariant() -> None:
    """The defect the fix addresses; if this ever passes, §3 is obsolete."""
    mol = parse(PROPRANOLOL)
    vectors = [
        embed(renumbered_smiles(mol, seed), order="source", strip_salts=False,
              tail_mode="global").features
        for seed in range(8)
    ]
    assert not all(np.allclose(v, vectors[0], atol=1e-9) for v in vectors[1:])


def test_feature_masks_partition_the_readout() -> None:
    """Backbone and summary blocks must tile the 78 features exactly once."""
    masks = feature_masks()
    backbone = set(masks["backbone only (10 qubits)"])
    summary = set(masks["summary qubits only (2 qubits)"])
    assert len(backbone) == 55
    assert len(summary) == 23
    assert backbone.isdisjoint(summary)
    assert backbone | summary == set(range(78))
    assert sorted(masks["full 10+2"]) == list(range(78))


def test_summary_block_holds_exactly_the_tail_qubits() -> None:
    masks = feature_masks()
    summary = set(masks["summary qubits only (2 qubits)"])
    assert {10, 11} <= summary
    for position, (left, right) in enumerate(QUBIT_PAIR_LIST):
        touches_tail = left in (10, 11) or right in (10, 11)
        assert ((12 + position) in summary) == touches_tail


def test_trivial_descriptors_are_what_they_claim() -> None:
    values = trivial_descriptors(ASPIRIN)
    assert values.shape == (len(TRIVIAL_NAMES),) == (8,)
    named = dict(zip(TRIVIAL_NAMES, values))
    assert named["heavy_atoms"] == 13          # aspirin, hydrogens excluded
    assert named["rings"] == 1
    assert named["aromatic_atoms"] == 6
    assert named["heteroatoms"] == 4
    assert named["formal_charge"] == 0
    assert named["mean_electronegativity"] == pytest.approx(
        named["sum_electronegativity"] / named["heavy_atoms"]
    )


def test_fingerprints_have_the_advertised_width() -> None:
    assert ecfp(ASPIRIN).shape == (2048,)
    assert ecfp(ASPIRIN, bits=1024).shape == (1024,)
    assert maccs(ASPIRIN).shape == (167,)
    assert rdkit_descriptors(ASPIRIN).shape == (len(RDKIT_DESCRIPTORS),)
    assert ecfp(ASPIRIN).sum() > 0
    assert maccs(ASPIRIN).sum() > 0


def test_classical_descriptors_are_also_invariant() -> None:
    """The baselines must not inherit the defect they are compared against."""
    mol = parse(ASPIRIN)
    for featuriser in (ecfp, maccs, rdkit_descriptors):
        reference = featuriser(renumbered_smiles(mol, 0))
        for seed in range(1, 5):
            assert np.allclose(featuriser(renumbered_smiles(mol, seed)),
                               reference)
