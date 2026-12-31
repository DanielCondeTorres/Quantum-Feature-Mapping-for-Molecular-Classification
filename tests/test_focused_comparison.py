"""The focused comparison keeps the right methods and the default behaviour of the helpers."""
import numpy as np
import pandas as pd

from analysis_features import cli
from analysis_features.focused_comparison import FOCUSED, KEPT_CIRCUITS
from analysis_features.invariant_comparison import METHODS, REFERENCE, compare_to_reference, omnibus


def test_focused_set_is_pse_two_circuits_and_all_classical():
    names = {m.name for m in FOCUSED}
    assert REFERENCE in names
    assert set(KEPT_CIRCUITS) <= names
    classical = {m.name for m in METHODS if m.family == "classical"}
    assert classical <= names
    assert len(FOCUSED) == len(classical) + len(KEPT_CIRCUITS)
    assert not any(m.family == "control" for m in FOCUSED)


def test_focused_methods_are_the_same_objects_as_the_full_comparison():
    full = {m.name: m for m in METHODS}
    assert all(full[m.name] is m for m in FOCUSED)


def _fake(names, rng):
    y = np.repeat([0, 1], 150)
    groups = np.arange(300) // 3
    auc, scores = {}, {}
    for k, n in enumerate(names):
        s = y * (0.2 + 0.1 * (k == 0)) + rng.normal(size=300)
        scores[(n, "svm")] = {42: s}
        auc[(n, "svm")] = np.array([0.7 + 0.01 * k] * 25)
    return y, groups, auc, scores


def test_subset_changes_the_number_of_comparisons_and_default_is_unchanged():
    rng = np.random.default_rng(0)
    names = [m.name for m in METHODS]
    y, groups, auc, scores = _fake(names, rng)
    full = compare_to_reference(y, groups, auc, scores, "svm", np.random.default_rng(1))
    part = compare_to_reference(y, groups, auc, scores, "svm", np.random.default_rng(1), FOCUSED)
    assert len(full) == len(METHODS) - 1
    assert len(part) == len(FOCUSED) - 1
    assert set(part.method) <= set(full.method)


def test_omnibus_accepts_a_subset():
    rng = np.random.default_rng(0)
    names = [m.name for m in METHODS]
    _, _, auc, _ = _fake(names, rng)
    for k, n in enumerate(names):
        auc[(n, "svm")] = auc[(n, "svm")] + rng.normal(0, 0.01, 25)
    assert omnibus(auc, "svm", FOCUSED)["methods"] == len(FOCUSED)


def test_cli_registers_the_subcommand():
    parser = cli.build_parser() if hasattr(cli, "build_parser") else None
    assert parser is not None
    assert parser.parse_args(["focused-comparison"]).func is cli._focused_comparison


def test_bland_altman_bias_and_limits():
    from analysis_features.focused_comparison import bland_altman

    a = np.array([0.80, 0.82, 0.84, 0.86])
    b = np.array([0.78, 0.78, 0.80, 0.80])           # differences 0.02, 0.04, 0.04, 0.06
    r = bland_altman(a, b)
    assert abs(r["bias"] - 0.04) < 1e-12
    sd = np.std([0.02, 0.04, 0.04, 0.06], ddof=1)
    assert abs(r["loa_high"] - (0.04 + 1.96 * sd)) < 1e-12
    assert abs(r["loa_low"] - (0.04 - 1.96 * sd)) < 1e-12
    assert r["share_a_better"] == 1.0


def test_bland_altman_identical_methods_have_zero_bias():
    from analysis_features.focused_comparison import bland_altman

    x = np.linspace(0.7, 0.9, 25)
    r = bland_altman(x, x)
    assert r["bias"] == 0 and r["loa_low"] == 0 and r["loa_high"] == 0 and r["share_a_better"] == 0
