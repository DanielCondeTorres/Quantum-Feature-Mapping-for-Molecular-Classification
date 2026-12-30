"""The paired tests must be right where the answer can be worked out by hand."""

from __future__ import annotations

import numpy as np
import pytest

from analysis_features.cli import build_parser
from analysis_features.connected_benchmark import BOOTSTRAP, _paired_delta
from analysis_features.method_comparison import (
    bland_altman,
    mcnemar_exact,
    paired_auc_bootstrap,
)


def _disagreeing(only_a: int, only_b: int, both_right: int = 0):
    """Scores where exactly this many molecules separate the two methods."""
    n = only_a + only_b + both_right
    y = np.ones(n, dtype=int)
    score_a = np.full(n, -1.0)
    score_b = np.full(n, -1.0)
    score_a[:only_a] = 1.0                              # a right, b wrong
    score_b[only_a:only_a + only_b] = 1.0               # b right, a wrong
    score_a[only_a + only_b:] = 1.0                     # both right
    score_b[only_a + only_b:] = 1.0
    return y, score_a, score_b


def test_mcnemar_matches_the_exact_binomial_by_hand():
    """8 against 2 out of 10 discordant: 2 * P(X <= 2) = 112 / 1024."""
    y, a, b = _disagreeing(only_a=8, only_b=2)
    result = mcnemar_exact(y, a, b)
    assert (result["only_a"], result["only_b"], result["discordant"]) == (8, 2, 10)
    assert result["p"] == pytest.approx(112 / 1024)


def test_agreeing_molecules_carry_no_information():
    """Adding molecules both methods get right must not move the p-value."""
    bare = mcnemar_exact(*_disagreeing(8, 2))
    padded = mcnemar_exact(*_disagreeing(8, 2, both_right=500))
    assert padded["p"] == pytest.approx(bare["p"])
    assert padded["discordant"] == bare["discordant"]


def test_mcnemar_is_symmetric_in_the_two_methods():
    y, a, b = _disagreeing(11, 4)
    forward, backward = mcnemar_exact(y, a, b), mcnemar_exact(y, b, a)
    assert forward["p"] == pytest.approx(backward["p"])
    assert forward["only_a"] == backward["only_b"]


def test_identical_methods_are_not_different():
    y, a, _ = _disagreeing(0, 0, both_right=50)
    result = mcnemar_exact(y, a, a)
    assert result["discordant"] == 0
    assert result["p"] == 1.0


def test_mcnemar_calls_positive_above_zero_like_svc_predict():
    """A score of exactly 0 is the negative class, as in SVC.predict."""
    y = np.array([0, 0, 1])
    zero = np.array([0.0, 0.0, 0.0])
    result = mcnemar_exact(y, zero, np.array([1.0, 1.0, 1.0]))
    assert result["accuracy_a"] == pytest.approx(2 / 3)
    assert result["accuracy_b"] == pytest.approx(1 / 3)


def test_bootstrap_by_singletons_is_the_molecule_bootstrap_the_paper_used():
    """With one molecule per unit the cluster bootstrap must reduce to it.

    Same generator seed, same number of resamples, so the two intervals have
    to agree exactly. This pins the new function to the old one.
    """
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, size=120)
    candidate = y + rng.normal(0, 1.0, size=120)
    reference = y + rng.normal(0, 1.4, size=120)

    old = _paired_delta(y, reference, candidate, np.random.default_rng(7))
    new = paired_auc_bootstrap(y, candidate, reference, np.arange(len(y)),
                               np.random.default_rng(7), n_boot=BOOTSTRAP)
    assert new["ci_low"] == pytest.approx(old[1])
    assert new["ci_high"] == pytest.approx(old[2])
    assert new["p"] == pytest.approx(old[3])


def test_bootstrap_of_a_method_against_itself_is_exactly_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=80)
    score = rng.normal(size=80)
    result = paired_auc_bootstrap(y, score, score, np.arange(80),
                                  np.random.default_rng(1), n_boot=200)
    assert result["delta"] == 0.0
    assert (result["ci_low"], result["ci_high"]) == (0.0, 0.0)
    assert result["p"] == 1.0


def test_a_clearly_better_method_has_an_interval_above_zero():
    rng = np.random.default_rng(2)
    y = np.tile([0, 1], 100)
    perfect = y.astype(float)
    noise = rng.normal(size=200)
    result = paired_auc_bootstrap(y, perfect, noise, np.arange(200),
                                  np.random.default_rng(1), n_boot=300)
    assert result["delta"] > 0.3
    assert result["ci_low"] > 0.0


def test_resampling_scaffolds_keeps_each_scaffold_whole(monkeypatch):
    """Every resample holds each cluster a whole number of times, intact.

    Clusters have different sizes (1..6) so that a molecule-level bootstrap,
    which draws members independently, breaks the property almost surely. The
    labels handed to the AUC are molecule ids, which lets the spy see exactly
    which molecules each resample contained.
    """
    sizes = [1, 2, 3, 4, 5, 6]
    units = np.repeat(np.arange(len(sizes)), sizes)
    ids = np.arange(units.size)
    seen = []

    def spy(y_true, score):
        seen.append(np.asarray(y_true))
        return 0.5

    import analysis_features.method_comparison as module
    monkeypatch.setattr(module, "roc_auc_score", spy)
    paired_auc_bootstrap(ids, np.zeros(units.size), np.zeros(units.size),
                         units, np.random.default_rng(0), n_boot=200)

    assert len(seen) > 100
    for sample in seen:
        counts = np.bincount(sample, minlength=units.size)
        for cluster, size in enumerate(sizes):
            members = counts[units == cluster]
            assert len(set(members)) == 1, "cluster was split"


def test_the_whole_cluster_check_would_catch_a_molecule_bootstrap():
    """Guard the guard: independent draws really do split clusters."""
    sizes = [1, 2, 3, 4, 5, 6]
    units = np.repeat(np.arange(len(sizes)), sizes)
    rng = np.random.default_rng(0)
    split = 0
    for _ in range(50):
        sample = rng.integers(0, units.size, size=units.size)
        counts = np.bincount(sample, minlength=units.size)
        if any(len(set(counts[units == c])) > 1 for c in range(len(sizes))):
            split += 1
    assert split > 40


def test_bland_altman_bias_and_limits():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([0.0, 2.5, 2.0, 5.0])
    out = bland_altman(a, b)
    assert out["bias"] == pytest.approx(np.mean(a - b))
    spread = 1.96 * np.std(a - b, ddof=1)
    assert out["lower"] == pytest.approx(out["bias"] - spread)
    assert out["upper"] == pytest.approx(out["bias"] + spread)
    assert out["mean"] == pytest.approx((a + b) / 2)


def test_bland_altman_of_identical_scores_has_no_disagreement():
    score = np.array([0.3, -1.0, 2.0])
    out = bland_altman(score, score)
    assert out["bias"] == 0.0
    assert out["lower"] == out["upper"] == 0.0


def test_command_is_registered():
    args = build_parser().parse_args(["method-comparison", "--figure-only"])
    assert args.func.__name__ == "_method_comparison"
    assert args.figure_only is True
