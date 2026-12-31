import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from analysis_features import invariant_comparison as ic
from analysis_features.connected_benchmark import FOLD_SEEDS
from analysis_features.reviewer_response import _out_of_fold

SMILES = ["CC(C)NCC(O)COc1cccc2ccccc12", "CN1c2ccc(Cl)cc2C(=NCC1=O)c1ccccc1",
          "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "CC(=O)Oc1ccccc1C(=O)O"]


def test_holm_worked_by_hand():
    # m = 3. Sorted: 0.01*3 = 0.03; 0.03*2 = 0.06; 0.04*1 = 0.04 -> raised to 0.06.
    assert np.allclose(ic.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_holm_never_lowers_a_p_value_and_caps_at_one():
    raw = np.array([0.2, 0.5, 0.9, 0.001, 0.04])
    adjusted = ic.holm(raw)
    assert (adjusted >= raw).all() and (adjusted <= 1.0).all()
    assert ic.holm([0.6, 0.7])[0] == 1.0


def test_holm_is_monotone_in_the_raw_order():
    raw = np.array([0.001, 0.01, 0.02, 0.2, 0.3])
    assert (np.diff(ic.holm(raw)) >= 0).all()


def test_signed_rank_identical_is_one_and_a_clear_shift_is_small():
    a = np.linspace(0.7, 0.8, 25)
    assert ic.signed_rank_p(a, a) == 1.0
    assert ic.signed_rank_p(a + 0.02, a) < 1e-6


def test_out_of_fold_matches_the_reference_implementation_and_covers_each_molecule_once():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 6))
    y = (X[:, 0] + 0.5 * rng.normal(size=120) > 0).astype(int)
    groups = np.repeat(np.arange(40), 3)
    scores, folds = ic.out_of_fold(X, y, groups, 42, "svm")
    assert np.allclose(scores, _out_of_fold(X, y, groups, 42, "svm"))
    assert set(folds) == set(range(ic.N_FOLDS))
    for g in set(groups):                         # a scaffold is never split
        assert len(set(folds[groups == g])) == 1


def test_fold_aucs_returns_one_value_per_seed_and_fold():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(150, 4))
    y = (X[:, 0] > 0).astype(int)
    groups = np.repeat(np.arange(50), 3)
    scores, folds = {}, {}
    for seed in FOLD_SEEDS:
        scores[seed], folds[seed] = ic.out_of_fold(X, y, groups, seed, "svm")
    values = ic.fold_aucs(y, scores, folds)
    assert values.shape == (len(FOLD_SEEDS) * ic.N_FOLDS,)
    assert (values > 0.5).all()


def test_registry_is_well_formed():
    names = [m.name for m in ic.METHODS]
    assert len(names) == len(set(names))
    assert ic.REFERENCE in names
    assert {m.family for m in ic.METHODS} == {"circuit", "classical", "control"}


@pytest.mark.parametrize("name", ["ECFP 256 bits (authors')", "MACCS keys", "PSE",
                                  "circuit: CBE", "circuit: authors', canonical order"])
def test_invariant_methods_do_not_move_under_renumbering(name):
    method = next(m for m in ic.METHODS if m.name == name)
    assert ic.invariance_gap(method, SMILES) < ic.INVARIANT_BELOW


def test_the_negative_control_fails_so_the_check_can_fail():
    assert ic.invariance_gap(ic.NEGATIVE_CONTROL, SMILES) > 1e-3


def test_an_order_dependent_feature_is_caught():
    first_atom = ic.Method("first atom", "classical",
                           lambda s: np.array([float(__import__("rdkit.Chem", fromlist=["x"])
                                                     .MolFromSmiles(s).GetAtomWithIdx(0).GetAtomicNum())]))
    assert ic.invariance_gap(first_atom, SMILES) > 0.1


def _synthetic(monkeypatch, better_than: str):
    monkeypatch.setattr(ic, "N_BOOT", 150)
    rng = np.random.default_rng(3)
    y = np.tile([0, 1], 90)
    groups = np.repeat(np.arange(60), 3)
    truth = y + 0.0
    scores, auc = {}, {}
    for m in ic.METHODS:
        noise = 0.4 if m.name == ic.REFERENCE else (3.0 if m.name == better_than else 0.8)
        for model in ic.MODELS:
            per_seed = {s: truth + rng.normal(scale=noise, size=len(y)) for s in FOLD_SEEDS}
            scores[(m.name, model)] = per_seed
            auc[(m.name, model)] = np.asarray(
                [roc_auc_score(y, per_seed[s]) for s in FOLD_SEEDS for _ in range(ic.N_FOLDS)])
    return y, groups, auc, scores


def test_compare_flags_the_clearly_worse_method_and_corrects_p_values(monkeypatch):
    worse = "ECFP 78 bits (width-matched)"
    y, groups, auc, scores = _synthetic(monkeypatch, worse)
    table = ic.compare_to_reference(y, groups, auc, scores, "svm", np.random.default_rng(0))
    assert len(table) == len(ic.METHODS) - 1
    row = table.set_index("method").loc[worse]
    assert row["delta_pooled_auc"] > 0.1 and row["ci_low"] > 0
    assert (table["p_bootstrap_holm"] >= table["p_bootstrap"] - 1e-12).all()
    assert (table["p_wilcoxon_holm"] >= table["p_wilcoxon"] - 1e-12).all()


def test_omnibus_reports_the_best_mean_rank(monkeypatch):
    _, _, auc, _ = _synthetic(monkeypatch, "MACCS keys")
    result = ic.omnibus(auc, "svm")
    assert result["best_mean_rank"] == ic.REFERENCE
    assert 0.0 <= result["p"] <= 1.0 and result["methods"] == len(ic.METHODS)


def test_cli_command_is_registered():
    from analysis_features.cli import build_parser

    args = build_parser().parse_args(["invariant-comparison", "--figure-only"])
    assert args.figure_only and callable(args.func)
