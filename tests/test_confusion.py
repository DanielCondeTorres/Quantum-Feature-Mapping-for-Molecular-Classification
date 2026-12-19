"""The confusion-matrix layer: counts, thresholds and the majority-class floor."""

from __future__ import annotations

import numpy as np
import pytest

from analysis_features.confusion import (
    _constant_result,
    _metrics,
    _stack,
    _youden_threshold,
    confusion_for,
)


def test_metrics_match_their_textbook_definitions():
    # 40 true negatives, 10 false positives, 20 false negatives, 80 true positives.
    m = _metrics(40, 10, 20, 80)
    assert m["accuracy"] == pytest.approx(120 / 150)
    assert m["sensitivity"] == pytest.approx(80 / 100)
    assert m["specificity"] == pytest.approx(40 / 50)
    assert m["precision"] == pytest.approx(80 / 90)
    assert m["npv"] == pytest.approx(40 / 60)
    assert m["balanced_accuracy"] == pytest.approx(0.5 * (0.8 + 0.8))
    assert m["mcc"] == pytest.approx(
        (80 * 40 - 10 * 20) / np.sqrt(90 * 100 * 50 * 60))


def test_a_perfect_split_scores_one_and_an_inverted_one_scores_minus_one():
    assert _metrics(50, 0, 0, 50)["mcc"] == pytest.approx(1.0)
    assert _metrics(0, 50, 50, 0)["mcc"] == pytest.approx(-1.0)


def test_degenerate_cells_do_not_divide_by_zero():
    m = _metrics(0, 0, 0, 10)
    assert m["specificity"] == 0.0
    assert m["mcc"] == 0.0


def test_youden_threshold_lands_between_the_two_classes():
    y = np.array([0] * 20 + [1] * 20)
    scores = np.concatenate([np.full(20, -1.0), np.full(20, 1.0)])
    cut = _youden_threshold(y, scores)
    assert -1.0 < cut <= 1.0
    predicted = (scores >= cut).astype(int)
    assert np.array_equal(predicted, y)


def test_the_majority_class_baseline_calls_everything_positive():
    y = np.array([0] * 30 + [1] * 70)
    native, balanced = _constant_result(y)
    for result in (native, balanced):
        assert result.tp == 70 and result.fp == 30
        assert result.tn == 0 and result.fn == 0
        assert result.metrics["sensitivity"] == 1.0
        assert result.metrics["specificity"] == 0.0
        # Accuracy flatters it; MCC does not. That is why both are reported.
        assert result.metrics["accuracy"] == pytest.approx(0.70)
        assert result.metrics["mcc"] == 0.0


def test_confusion_counts_add_up_to_the_dataset():
    rng = np.random.default_rng(0)
    n = 160
    y = np.array([0, 1] * (n // 2))
    X = rng.normal(size=(n, 4)) + y[:, None]
    groups = np.arange(n) // 2          # two molecules per scaffold group
    results = confusion_for(X, y, groups, "toy", model="svm")

    assert {r.threshold_rule for r in results} == {"native", "balanced"}
    for result in results:
        assert result.matrix.sum() == pytest.approx(n)
        assert result.tn + result.fp == pytest.approx(int((y == 0).sum()))
        assert result.fn + result.tp == pytest.approx(int((y == 1).sum()))
    # A separable toy problem should be well above chance.
    assert results[0].auc > 0.8


def test_stack_turns_per_molecule_featurizers_into_a_block():
    block = _stack(lambda s: np.array([len(s), 1.0]), ["CCO", "c1ccccc1"])
    assert block.shape == (2, 2)
    assert block[0, 0] == 3.0
