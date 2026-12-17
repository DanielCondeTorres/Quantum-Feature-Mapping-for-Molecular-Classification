"""Pharmacophore Slot Embedding: qubits carry chemical roles, not positions."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem

from analysis_features.config import N_BACKBONE
from analysis_features.pharmacophore_embedding import (
    SLOT_NAMES,
    assign_slots,
    pharmacophore_embed,
    slot_angle,
)
from analysis_features.reviewer_response import renumbered_smiles
from analysis_features.standardize import parse

PROPRANOLOL = "CC(C)NCC(O)COc1cccc2ccccc12"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
DIAZEPAM = "CN1c2ccc(Cl)cc2C(=Nc3ccccc3)CC1=O"


def test_there_is_one_slot_per_backbone_qubit() -> None:
    assert len(SLOT_NAMES) == N_BACKBONE == 10
    assert len(set(SLOT_NAMES)) == len(SLOT_NAMES)
    assert len(assign_slots(parse(ASPIRIN))) == N_BACKBONE


def test_slots_hold_distinct_atoms() -> None:
    """Ten roles must not collapse onto the same atom twice."""
    for smiles in (PROPRANOLOL, ASPIRIN, DIAZEPAM):
        filled = [a for a in assign_slots(parse(smiles)) if a is not None]
        assert len(filled) == len(set(filled))


def test_the_roles_find_the_right_chemistry() -> None:
    """Spot checks a chemist can verify by eye."""
    mol = parse(PROPRANOLOL)
    slots = assign_slots(mol)
    # Propranolol's secondary amine is the feature that carries it into the CNS.
    assert mol.GetAtomWithIdx(slots[0]).GetSymbol() == "N"
    assert not mol.GetAtomWithIdx(slots[0]).GetIsAromatic()

    # Aspirin has no basic nitrogen at all, but does have an acyl centre.
    aspirin = assign_slots(parse(ASPIRIN))
    assert aspirin[SLOT_NAMES.index("basic_amine")] is None
    assert aspirin[SLOT_NAMES.index("acyl_centre")] is not None

    # Diazepam is the halogen case.
    diazepam = parse(DIAZEPAM)
    halogen = assign_slots(diazepam)[SLOT_NAMES.index("halogen")]
    assert diazepam.GetAtomWithIdx(halogen).GetSymbol() == "Cl"


def test_absent_roles_leave_the_qubit_alone() -> None:
    """An empty role must be |0>, not an arbitrary filler atom."""
    assert slot_angle(parse(ASPIRIN), None) == 0.0
    result = pharmacophore_embed(ASPIRIN)
    empty = [s for s in result.slots if s.atom_index is None]
    assert empty, "aspirin should leave at least one role unfilled"
    for slot in empty:
        assert slot.angle == 0.0
        assert slot.element is None


def test_no_gate_is_emitted_for_an_empty_role() -> None:
    result = pharmacophore_embed(ASPIRIN)
    filled = {s.qubit for s in result.slots if s.atom_index is not None}
    for left, right, _ in result.gates:
        assert left in filled and right in filled


def test_bonded_roles_get_the_single_bond_angle() -> None:
    """Where PSE and the original map overlap, they must agree."""
    result = pharmacophore_embed(PROPRANOLOL)
    mol = parse(PROPRANOLOL)
    slots = assign_slots(mol)
    distances = Chem.GetDistanceMatrix(mol)
    for left, right, theta in result.gates:
        separation = distances[slots[left]][slots[right]]
        assert theta == pytest.approx(1.0 / (1.0 + separation))
        if separation == 1:
            assert theta == pytest.approx(0.5)


@pytest.mark.parametrize("smiles", [PROPRANOLOL, ASPIRIN, DIAZEPAM])
def test_the_encoding_is_permutation_invariant(smiles: str) -> None:
    """The whole point: a role is a property of the molecule, not the file."""
    mol = parse(smiles)
    vectors = [
        pharmacophore_embed(renumbered_smiles(mol, seed)).features
        for seed in range(8)
    ]
    for vector in vectors[1:]:
        assert np.allclose(vector, vectors[0], atol=1e-9)


def test_readout_width_matches_the_other_encodings() -> None:
    assert pharmacophore_embed(ASPIRIN).features.shape == (78,)
    assert pharmacophore_embed(ASPIRIN, readout="full").features.shape == (4096,)
