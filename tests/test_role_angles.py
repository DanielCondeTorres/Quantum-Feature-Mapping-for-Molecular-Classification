"""Per-role angles must add chemistry without breaking anything that worked.

Two properties carry the whole experiment. The published rotation must still be
reproducible bit for bit, or every committed number silently changes; and the
new rotation must stay permutation invariant, or it forfeits the one result
this project actually established.
"""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem

from analysis_features.config import ALPHA, N_BACKBONE
from analysis_features.elements import electronegativity
from analysis_features.pharmacophore_embedding import (
    SLOT_NAMES,
    assign_slots,
    pharmacophore_embed,
    slot_angle,
)
from analysis_features.pse_control import N_PARAMETERS, pse_parameters
from analysis_features.reviewer_response import renumbered_smiles
from analysis_features.role_angles import (
    ANGLE_HI,
    ANGLE_LO,
    ANGLE_MODES,
    PROPERTY_RANGE,
    ROLE_PROPERTY,
    property_tables,
    role_angles,
    scale,
)
from analysis_features.standardize import parse

PROPRANOLOL = "CC(C)NCC(O)COc1cccc2ccccc12"
DIAZEPAM = "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"
PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
MOLECULES = [PROPRANOLOL, DIAZEPAM, PARACETAMOL, CAFFEINE, ASPIRIN]


# ---------------------------------------------------------------------------
# The published rotation must survive untouched
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("smiles", MOLECULES)
def test_pauling_mode_reproduces_the_published_angle_exactly(smiles):
    """Not "close to": identical. Every committed result depends on it."""
    mol = parse(smiles)
    assignment = assign_slots(mol)
    published = [slot_angle(mol, idx) for idx in assignment]
    assert role_angles(mol, assignment, "pauling") == published


@pytest.mark.parametrize("smiles", MOLECULES)
def test_the_default_embedding_is_still_the_published_one(smiles):
    assert np.array_equal(
        pharmacophore_embed(smiles).features,
        pharmacophore_embed(smiles, angle_mode="pauling").features,
    )


@pytest.mark.parametrize("smiles", MOLECULES)
def test_the_default_control_is_still_the_published_one(smiles):
    assert np.array_equal(pse_parameters(smiles),
                          pse_parameters(smiles, "pauling"))


# ---------------------------------------------------------------------------
# Invariance - the result the whole project rests on
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("smiles", MOLECULES)
def test_role_angles_are_permutation_invariant(smiles):
    """Gasteiger charges are iterative; this is where invariance could break."""
    mol = parse(smiles)
    base = role_angles(mol, assign_slots(mol), "role")
    for seed in range(8):
        other = parse(renumbered_smiles(mol, seed))
        assert np.allclose(
            role_angles(other, assign_slots(other), "role"), base, atol=1e-9
        )


@pytest.mark.parametrize("smiles", MOLECULES)
def test_the_role_mode_readout_is_permutation_invariant(smiles):
    mol = parse(smiles)
    base = pharmacophore_embed(smiles, angle_mode="role").features
    for seed in range(8):
        renumbered = renumbered_smiles(mol, seed)
        assert np.allclose(
            pharmacophore_embed(renumbered, angle_mode="role").features,
            base, atol=1e-9,
        )


# ---------------------------------------------------------------------------
# An absent role must stay distinguishable from a present one
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("smiles", MOLECULES)
def test_absent_roles_are_zero_and_present_roles_are_not(smiles):
    mol = parse(smiles)
    assignment = assign_slots(mol)
    angles = role_angles(mol, assignment, "role")
    for qubit, atom_index in enumerate(assignment):
        if atom_index is None:
            assert angles[qubit] == 0.0
        else:
            assert angles[qubit] >= ANGLE_LO


def test_propranolol_has_no_halogen_and_no_acyl_centre():
    """A fixture guard: the test above is vacuous without an absent role."""
    mol = parse(PROPRANOLOL)
    assignment = assign_slots(mol)
    assert assignment[SLOT_NAMES.index("halogen")] is None
    assert assignment[SLOT_NAMES.index("acyl_centre")] is None


@pytest.mark.parametrize("smiles", MOLECULES)
def test_every_angle_stays_inside_the_band(smiles):
    mol = parse(smiles)
    for angle in role_angles(mol, assign_slots(mol), "role"):
        assert angle == 0.0 or ANGLE_LO <= angle <= ANGLE_HI


# ---------------------------------------------------------------------------
# The scaling
# ---------------------------------------------------------------------------

def test_scale_spans_the_band_and_clamps_outliers():
    low, high = PROPERTY_RANGE["tpsa"]
    assert scale(low, "tpsa") == pytest.approx(ANGLE_LO)
    assert scale(high, "tpsa") == pytest.approx(ANGLE_HI)
    assert scale(low - 1000, "tpsa") == pytest.approx(ANGLE_LO)
    assert scale(high + 1000, "tpsa") == pytest.approx(ANGLE_HI)


def test_scale_is_monotone():
    values = np.linspace(*PROPERTY_RANGE["crippen_logp"], 25)
    angles = [scale(v, "crippen_logp") for v in values]
    assert all(b >= a for a, b in zip(angles, angles[1:]))


def test_every_role_has_a_property_and_every_property_has_a_range():
    assert set(ROLE_PROPERTY) == set(SLOT_NAMES)
    assert len(ROLE_PROPERTY) == N_BACKBONE
    for property_name in ROLE_PROPERTY.values():
        assert property_name in PROPERTY_RANGE
    for low, high in PROPERTY_RANGE.values():
        assert low < high


def test_unknown_mode_is_rejected():
    mol = parse(ASPIRIN)
    with pytest.raises(ValueError, match="unknown angle mode"):
        role_angles(mol, assign_slots(mol), "electronegativity")
    assert ANGLE_MODES == ("pauling", "role")


def test_a_wrong_sized_assignment_is_rejected():
    mol = parse(ASPIRIN)
    with pytest.raises(ValueError, match="expected 10 slots"):
        role_angles(mol, [None] * 3, "role")


# ---------------------------------------------------------------------------
# The chemistry actually arrives
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("smiles", MOLECULES)
def test_every_property_table_is_finite(smiles):
    for name, table in property_tables(parse(smiles)).items():
        assert all(np.isfinite(v) for v in table.values()), name


def test_the_halogen_slot_still_ranks_by_electronegativity():
    """The one role whose defining property was already the published one."""
    angles = {}
    for symbol, smiles in (("F", "Fc1ccc(CCN)cc1"), ("Cl", "Clc1ccc(CCN)cc1"),
                           ("Br", "Brc1ccc(CCN)cc1"), ("I", "Ic1ccc(CCN)cc1")):
        mol = parse(smiles)
        assignment = assign_slots(mol)
        qubit = SLOT_NAMES.index("halogen")
        assert mol.GetAtomWithIdx(assignment[qubit]).GetSymbol() == symbol
        angles[symbol] = role_angles(mol, assignment, "role")[qubit]
    assert angles["F"] > angles["Cl"] > angles["Br"] > angles["I"]
    assert (electronegativity("F") > electronegativity("Cl")
            > electronegativity("Br") > electronegativity("I"))


def test_the_acyl_centre_is_not_a_constant_channel():
    """Per-atom TPSA puts its contribution on the oxygen, so a carbonyl carbon
    scores 0.0 and that channel would carry nothing. Gasteiger charge varies.
    """
    qubit = SLOT_NAMES.index("acyl_centre")
    seen = set()
    for smiles in (ASPIRIN, PARACETAMOL, CAFFEINE, DIAZEPAM):
        mol = parse(smiles)
        assignment = assign_slots(mol)
        assert assignment[qubit] is not None, smiles
        seen.add(round(role_angles(mol, assignment, "role")[qubit], 6))
    assert len(seen) > 1


def test_role_angles_resolve_far_more_states_than_pauling():
    """The limitation being closed: ten distinct values across the dataset."""
    pauling, role = set(), set()
    for smiles in MOLECULES:
        mol = parse(smiles)
        assignment = assign_slots(mol)
        pauling |= {round(a, 9) for a in role_angles(mol, assignment, "pauling") if a}
        role |= {round(a, 9) for a in role_angles(mol, assignment, "role") if a}
    assert len(pauling) <= 6          # C, N, O, Cl and little else
    assert len(role) > 4 * len(pauling)


def test_the_two_modes_give_different_readouts():
    for smiles in MOLECULES:
        assert not np.allclose(
            pharmacophore_embed(smiles, angle_mode="pauling").features,
            pharmacophore_embed(smiles, angle_mode="role").features,
        )


# ---------------------------------------------------------------------------
# The control tracks the circuit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("smiles", MOLECULES)
def test_the_control_carries_the_same_role_angles_as_the_circuit(smiles):
    mol = parse(smiles)
    expected = role_angles(mol, assign_slots(mol), "role")
    parameters = pse_parameters(smiles, "role")
    assert len(parameters) == N_PARAMETERS
    assert np.allclose(parameters[:N_BACKBONE], expected)


@pytest.mark.parametrize("smiles", MOLECULES)
def test_only_the_angle_block_changes_between_modes(smiles):
    """Couplings and tails are geometry and aggregates: the mode must not move
    them, or the comparison would confound the angle with something else."""
    pauling = pse_parameters(smiles, "pauling")
    role = pse_parameters(smiles, "role")
    assert np.array_equal(pauling[N_BACKBONE:], role[N_BACKBONE:])
