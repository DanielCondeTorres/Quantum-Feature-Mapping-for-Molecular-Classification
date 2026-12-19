"""The classical control must carry exactly the circuit's input, no more."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem

from analysis_features.config import N_BACKBONE
from analysis_features.pharmacophore_embedding import (
    assign_slots,
    pharmacophore_embed,
    slot_angle,
)
from analysis_features.pse_control import (
    ANGLE_BLOCK,
    DISTANCE_BLOCK,
    N_PARAMETERS,
    ROLE_PAIRS,
    TAIL_BLOCK,
    occupancy_vector,
    pse_parameters,
)
from analysis_features.reviewer_response import renumbered_smiles
from analysis_features.standardize import parse

PROPRANOLOL = "CC(C)NCC(O)COc1cccc2ccccc12"
DIAZEPAM = "CN1c2ccc(Cl)cc2C(=Nc3ccccc3)CC1=O"
ETHANOL = "CCO"


def test_vector_length_matches_the_gate_count():
    assert N_PARAMETERS == N_BACKBONE + len(ROLE_PAIRS) + 2 == 57
    assert len(pse_parameters(PROPRANOLOL)) == N_PARAMETERS


def test_blocks_partition_every_column():
    blocks = ANGLE_BLOCK + DISTANCE_BLOCK + TAIL_BLOCK
    assert sorted(blocks) == list(range(N_PARAMETERS))
    assert len(set(blocks)) == N_PARAMETERS


@pytest.mark.parametrize("smiles", [PROPRANOLOL, DIAZEPAM, ETHANOL])
def test_angles_are_the_circuit_rotations(smiles):
    """The angle block must be the Ry parameters, not a recomputation."""
    mol = parse(smiles)
    expected = [slot_angle(mol, idx) for idx in assign_slots(mol)]
    assert pse_parameters(smiles)[ANGLE_BLOCK] == pytest.approx(expected)


@pytest.mark.parametrize("smiles", [PROPRANOLOL, DIAZEPAM, ETHANOL])
def test_tails_cannot_drift_from_the_circuit(smiles):
    """Both paths must call the same aggregate helper on the same backbone."""
    circuit_tails = pharmacophore_embed(smiles).tail_angles
    assert pse_parameters(smiles)[TAIL_BLOCK] == pytest.approx(circuit_tails)


def test_absent_role_zeroes_its_angle_and_every_coupling():
    """Ethanol has no halogen, so q7 and all 9 of its pairs stay at identity."""
    vector = pse_parameters(ETHANOL)
    halogen = 7
    assert vector[ANGLE_BLOCK[halogen]] == 0.0
    touching = [
        DISTANCE_BLOCK[position]
        for position, pair in enumerate(ROLE_PAIRS)
        if halogen in pair
    ]
    assert len(touching) == N_BACKBONE - 1
    assert np.all(vector[touching] == 0.0)


def test_couplings_stay_in_the_bonded_range():
    """theta = 1/(1+d) with d >= 1, so a filled pair sits in (0, 0.5]."""
    filled = pse_parameters(DIAZEPAM)[DISTANCE_BLOCK]
    present = filled[filled > 0.0]
    assert present.size > 0
    assert present.max() <= 0.5 + 1e-12
    assert present.min() > 0.0


def test_a_bonded_role_pair_gets_exactly_the_single_bond_angle():
    """Where PSE and the original map overlap they must agree: theta = 0.5."""
    mol = parse(PROPRANOLOL)
    assignment = assign_slots(mol)
    distances = Chem.GetDistanceMatrix(mol)
    vector = pse_parameters(PROPRANOLOL)

    bonded = [
        position
        for position, (left, right) in enumerate(ROLE_PAIRS)
        if assignment[left] is not None
        and assignment[right] is not None
        and distances[assignment[left]][assignment[right]] == 1.0
    ]
    assert bonded, "expected at least one pair of bonded roles"
    for position in bonded:
        assert vector[DISTANCE_BLOCK[position]] == pytest.approx(0.5)


@pytest.mark.parametrize("smiles", [PROPRANOLOL, DIAZEPAM])
def test_the_control_is_permutation_invariant(smiles):
    """A control that moved under renumbering would not be a fair control."""
    reference = pse_parameters(smiles)
    mol = parse(smiles)
    for seed in range(6):
        shuffled = pse_parameters(renumbered_smiles(mol, seed))
        assert shuffled == pytest.approx(reference, abs=1e-12)


def test_occupancy_marks_exactly_the_filled_roles():
    mol = parse(DIAZEPAM)
    expected = [0.0 if idx is None else 1.0 for idx in assign_slots(mol)]
    occupancy = occupancy_vector(DIAZEPAM)
    assert len(occupancy) == N_BACKBONE
    assert occupancy == pytest.approx(expected)
    # Diazepam plainly has a chlorine; the halogen role must not be empty.
    assert occupancy[7] == 1.0
