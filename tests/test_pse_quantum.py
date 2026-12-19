"""The richer readouts must agree with the published one where they overlap."""

from __future__ import annotations

import numpy as np
import pytest

from analysis_features.config import N_QUBITS
from analysis_features.embedding import pauli_z_moments
from analysis_features.pse_quantum import (
    N_PAULI,
    QUBIT_PAIRS,
    _out_of_fold_kernel,
    basis_probabilities,
    fidelity_kernel,
    pauli_expectation,
    pauli_feature_matrix,
    pse_states,
)
from analysis_features.reviewer_response import renumbered_smiles
from analysis_features.standardize import parse

PROPRANOLOL = "CC(C)NCC(O)COc1cccc2ccccc12"
DIAZEPAM = "CN1c2ccc(Cl)cc2C(=Nc3ccccc3)CC1=O"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
SAMPLE = [PROPRANOLOL, DIAZEPAM, CAFFEINE]


@pytest.fixture(scope="module")
def states():
    return pse_states(SAMPLE)


def test_states_are_normalised(states):
    assert np.allclose(np.linalg.norm(states, axis=1), 1.0, atol=1e-12)


def test_z_strings_reproduce_the_published_readout(states):
    """The bit convention must match, or every comparison here is meaningless."""
    probabilities = basis_probabilities(states)
    reference = np.asarray([pauli_z_moments(row) for row in probabilities])

    singles = np.column_stack(
        [pauli_expectation(states, {q: "Z"}) for q in range(N_QUBITS)])
    doubles = np.column_stack(
        [pauli_expectation(states, {i: "Z", j: "Z"}) for i, j in QUBIT_PAIRS])

    assert singles == pytest.approx(reference[:, :N_QUBITS], abs=1e-12)
    assert doubles == pytest.approx(reference[:, N_QUBITS:], abs=1e-12)


def test_the_matrix_has_the_promised_300_columns(states):
    matrix, labels = pauli_feature_matrix(states)
    assert matrix.shape == (len(SAMPLE), N_PAULI) == (len(SAMPLE), 300)
    assert len(set(labels)) == N_PAULI
    assert labels[:3] == ["X0", "Y0", "Z0"]
    assert labels[N_QUBITS * 3: N_QUBITS * 3 + 4] == ["X0X1", "Y0Y1", "Z0Z1",
                                                      "X0Y1"]


def test_expectations_are_real_and_bounded(states):
    matrix, _ = pauli_feature_matrix(states)
    assert np.isfinite(matrix).all()
    assert np.abs(matrix).max() <= 1.0 + 1e-12


def test_the_y_moments_are_not_all_zero(states):
    """The point of the 300-readout: Rxx makes the state complex.

    With Ry rotations alone the amplitudes are real and every <Y> vanishes, so
    a non-zero <Y> is the evidence that this readout sees phase information a
    Z-basis measurement cannot report.
    """
    y_terms = np.column_stack(
        [pauli_expectation(states, {q: "Y"}) for q in range(N_QUBITS)])
    assert np.abs(y_terms).max() > 1e-6


def test_fidelity_kernel_is_a_kernel(states):
    kernel = fidelity_kernel(states)
    assert np.allclose(np.diag(kernel), 1.0, atol=1e-12)
    assert np.allclose(kernel, kernel.T, atol=1e-12)
    assert kernel.min() >= -1e-12 and kernel.max() <= 1.0 + 1e-12
    assert np.linalg.eigvalsh(kernel).min() > -1e-9


def test_identical_molecules_have_fidelity_one():
    """A molecule rewritten with shuffled atoms must give the same state."""
    mol = parse(DIAZEPAM)
    rewritten = [DIAZEPAM] + [renumbered_smiles(mol, seed) for seed in range(3)]
    kernel = fidelity_kernel(pse_states(rewritten))
    assert kernel == pytest.approx(np.ones_like(kernel), abs=1e-10)


def test_centering_changes_the_kernel(states):
    raw = fidelity_kernel(states)
    centered = fidelity_kernel(states, center=True)
    assert not np.allclose(raw, centered)
    assert np.allclose(centered.sum(axis=0), 0.0, atol=1e-10)


@pytest.mark.parametrize("operators", [{0: "Q"}, {N_QUBITS: "Z"}, {-1: "X"}])
def test_bad_operators_are_rejected(states, operators):
    with pytest.raises(ValueError):
        pauli_expectation(states, operators)


def test_precomputed_folds_separate_the_classes():
    """A kernel that encodes the labels must score perfectly out of fold."""
    y = np.array([0] * 30 + [1] * 30)
    groups = np.arange(len(y))
    block = y.reshape(-1, 1)
    kernel = (block == block.T).astype(float)
    scores = _out_of_fold_kernel(kernel, y, groups, seed=42)
    assert scores.shape == y.shape
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, scores) == pytest.approx(1.0)
