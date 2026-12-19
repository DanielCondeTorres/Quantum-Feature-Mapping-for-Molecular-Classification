"""The learning-curve protocol must be fair before its numbers mean anything.

The claim the curves are meant to support is a comparison *between arms* at a
fixed amount of data. That only holds if the test set never moves, the training
pool never leaks scaffolds into it, the subsample keeps the class balance, and
every arm is handed the identical molecule indices. These tests pin all four.
"""

from __future__ import annotations

import numpy as np
import pytest

from analysis_features.benchmark import load_frame, scaffold_groups
from analysis_features.connected_benchmark import FOLD_SEEDS, N_FOLDS
from analysis_features.learning_curves import (
    REFERENCE_ARM,
    REPEATS,
    SIZES,
    build_arms,
    fit_score,
    outer_splits,
    subsample,
)


@pytest.fixture(scope="module")
def dataset():
    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    return frame, y, groups


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------

def test_one_split_per_fold_seed(dataset):
    _, y, groups = dataset
    assert len(outer_splits(y, groups)) == len(FOLD_SEEDS)


def test_pool_and_test_set_never_overlap(dataset):
    _, y, groups = dataset
    for pool, test in outer_splits(y, groups):
        assert set(pool).isdisjoint(set(test))
        assert len(pool) + len(test) == len(y)


def test_scaffolds_do_not_leak_into_the_test_set(dataset):
    """A molecule in the test set must share no scaffold with the pool."""
    _, y, groups = dataset
    for pool, test in outer_splits(y, groups):
        assert set(groups[pool]).isdisjoint(set(groups[test]))


def test_the_test_set_is_a_whole_fold(dataset):
    """It must be about 1/5 of the data, so the curves have a stable target."""
    _, y, groups = dataset
    expected = len(y) / N_FOLDS
    for _, test in outer_splits(y, groups):
        assert 0.8 * expected < len(test) < 1.2 * expected


def test_the_pool_is_large_enough_for_the_biggest_size(dataset):
    _, y, groups = dataset
    for pool, _ in outer_splits(y, groups):
        assert len(pool) >= max(SIZES)


# ---------------------------------------------------------------------------
# The subsample
# ---------------------------------------------------------------------------

def test_subsample_has_the_requested_size(dataset):
    _, y, groups = dataset
    pool, _ = outer_splits(y, groups)[0]
    for size in SIZES:
        drawn = subsample(pool, y, size, np.random.default_rng(0))
        assert len(drawn) == size


def test_subsample_stays_inside_the_pool(dataset):
    _, y, groups = dataset
    pool, test = outer_splits(y, groups)[0]
    drawn = subsample(pool, y, 200, np.random.default_rng(1))
    assert set(drawn).issubset(set(pool))
    assert set(drawn).isdisjoint(set(test))


def test_subsample_never_repeats_a_molecule(dataset):
    _, y, groups = dataset
    pool, _ = outer_splits(y, groups)[0]
    drawn = subsample(pool, y, 400, np.random.default_rng(2))
    assert len(set(drawn)) == len(drawn)


def test_subsample_preserves_the_class_balance(dataset):
    """At every size the positive share must track the pool's, not drift."""
    _, y, groups = dataset
    pool, _ = outer_splits(y, groups)[0]
    pool_share = y[pool].mean()
    for size in SIZES:
        drawn = subsample(pool, y, size, np.random.default_rng(3))
        assert abs(y[drawn].mean() - pool_share) < 0.02


def test_the_smallest_size_still_holds_both_classes(dataset):
    """50 molecules from a 76 % positive pool must not come out all-positive."""
    _, y, groups = dataset
    pool, _ = outer_splits(y, groups)[0]
    for seed in range(20):
        drawn = subsample(pool, y, min(SIZES), np.random.default_rng(seed))
        assert len(np.unique(y[drawn])) == 2


def test_a_size_at_or_above_the_pool_returns_the_whole_pool(dataset):
    _, y, groups = dataset
    pool, _ = outer_splits(y, groups)[0]
    assert np.array_equal(
        subsample(pool, y, len(pool) + 10, np.random.default_rng(4)), pool
    )


def test_draws_are_reproducible_and_shared_across_arms(dataset):
    """Two arms must see byte-identical training indices, not just equal sizes.

    The benchmark gets this by drawing once per (seed, size, draw) and reusing
    the indices; this pins the rng key that makes that reuse reproducible.
    """
    _, y, groups = dataset
    pool, _ = outer_splits(y, groups)[0]
    key = (0, 200, 1)
    first = subsample(pool, y, 200, np.random.default_rng(key))
    second = subsample(pool, y, 200, np.random.default_rng(key))
    assert np.array_equal(first, second)


def test_different_draws_give_different_subsets(dataset):
    """Otherwise the three repeats would be one repeat counted three times."""
    _, y, groups = dataset
    pool, _ = outer_splits(y, groups)[0]
    subsets = [
        frozenset(subsample(pool, y, 200, np.random.default_rng((0, 200, d))))
        for d in range(REPEATS)
    ]
    assert len(set(subsets)) == REPEATS


# ---------------------------------------------------------------------------
# The estimators
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["svm", "rf"])
def test_fit_score_returns_one_score_per_test_molecule(model):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(120, 6))
    y = (X[:, 0] > 0).astype(int)
    train, test = np.arange(80), np.arange(80, 120)
    assert fit_score(X, y, train, test, model).shape == (40,)


@pytest.mark.parametrize("model", ["svm", "rf"])
def test_fit_score_recovers_a_separable_signal(model):
    """A feature that encodes the label must score a perfect AUC."""
    from sklearn.metrics import roc_auc_score

    y = np.tile([0, 1], 60)
    X = np.column_stack([y.astype(float), np.zeros(len(y))])
    train, test = np.arange(80), np.arange(80, 120)
    scores = fit_score(X, y, train, test, model)
    assert roc_auc_score(y[test], scores) == 1.0


# ---------------------------------------------------------------------------
# The arms
# ---------------------------------------------------------------------------

def test_every_arm_covers_every_molecule_with_finite_features():
    smiles = [
        "CC(C)NCC(O)COc1cccc2ccccc12",          # propranolol
        "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",  # diazepam
        "CC(=O)Nc1ccc(O)cc1",                   # paracetamol
        "c1ccccc1",                             # benzene
    ]
    arms = build_arms(smiles)
    assert REFERENCE_ARM in arms
    for name, (X, model) in arms.items():
        assert X.shape[0] == len(smiles), name
        assert np.isfinite(X).all(), name
        assert model in {"svm", "rf"}, name


def test_the_circuit_and_its_own_input_are_both_present():
    """The point of the figure is the pair, so neither may go missing."""
    smiles = ["CC(C)NCC(O)COc1cccc2ccccc12", "c1ccccc1"]
    arms = build_arms(smiles)
    assert arms["PSE circuit, 78 moments + SVM"][0].shape[1] == 78
    assert arms["PSE parameters, 57 raw + RF"][0].shape[1] == 57
