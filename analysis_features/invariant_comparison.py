"""Invariant encodings, quantum and classical, on one protocol, with tests.

    python -m analysis_features invariant-comparison

The question
------------
Once an encoding is a function of the molecule and not of how its file was
written, which ones classify better, and are the differences larger than the
noise? The comparison is only meaningful if everything but the representation
is held fixed, so it is.

Held fixed for every method
---------------------------
1955 molecules, scaffold-grouped stratified 5-fold CV, five fold seeds
(42, 7, 13, 2024, 99). Two classifiers, both declared in advance and both
reported, never picked per method: an RBF-SVM (C = 10, standard scaler fitted
inside each training fold) and a 500-tree random forest (random_state = 0).
Nothing is tuned on a test fold.

The methods
-----------
circuit    12-qubit maps, exact simulation, 78 Pauli moments:
           the authors' circuit on canonical order, the same selection with the
           summary tail used in the paper, four graph-based selectors (CBE and
           three siblings), and PSE.
classical  width-matched ECFP (78 bits), the authors' ECFP (256 bits), a
           full ECFP (2048 bits, radius 3), MACCS keys, RDKit descriptors and
           eight hand-countable counts.
control    the circuit's own gate angles handed to a classical model, with no
           circuit (canonical order, and PSE's 57 parameters).

Invariance is MEASURED, not assumed: each method is applied to the same
molecules written with their atoms renumbered, and the largest change in its
feature vector is reported. The deposited-order circuit is run through the same
check as a negative control; it must fail, which shows the check can.

The tests (reference = PSE; one family of comparisons per classifier)
-----------------------------------------------------------------------
Friedman    omnibus: do the methods differ at all? Blocks are the 25
            (seed, fold) AUCs.
Bootstrap   difference in pooled out-of-fold AUC on the primary seed, resampling
            whole scaffolds, paired. Gives the interval.
Wilcoxon    signed-rank on the 25 paired fold AUCs. Non-parametric, as asked.
Holm        both sets of p-values are corrected across the comparisons.

The folds of one seed share training molecules and the five seeds share all of
them, so the 25 blocks are not independent. The Wilcoxon and Friedman p-values
are therefore optimistic; the scaffold bootstrap is the more honest interval,
and a difference should be believed when both agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .benchmark import load_frame, scaffold_groups
from .connected_benchmark import FOLD_SEEDS, circuit_parameters
from .embedding import embed
from .faithful_original import notebook_features
from .method_comparison import paired_auc_bootstrap
from .paper_experiments import PAPER_DIR
from .pharmacophore_embedding import pharmacophore_embed
from .reviewer_response import (
    ecfp,
    maccs,
    rdkit_descriptors,
    renumbered_smiles,
    trivial_descriptors,
)
from .standardize import canonical_parent

N_FOLDS = 5
SVM_C = 10.0
N_BOOT = 2000
PRIMARY_SEED = FOLD_SEEDS[0]
REFERENCE = "PSE"
MODELS = ("svm", "rf")
INVARIANT_BELOW = 1e-8
INVARIANCE_MOLECULES = 60
INVARIANCE_RENUMBERINGS = 3


@dataclass(frozen=True)
class Method:
    name: str
    family: str                                   # circuit | classical | control
    build: Callable[[str], np.ndarray]            # SMILES -> feature vector


def _circuit(order: str, tail: str) -> Callable[[str], np.ndarray]:
    return lambda s: embed(s, order=order, strip_salts=True, tail_mode=tail).features


def _authors_circuit(smiles: str) -> np.ndarray:
    """The notebook's circuit applied to the canonical string of the parent."""
    return notebook_features(canonical_parent(smiles))


def _pse_parameters(smiles: str) -> np.ndarray:
    from pse_standalone import pse_embed

    return pse_embed(canonical_parent(smiles)).parameters


METHODS: tuple[Method, ...] = (
    Method("circuit: authors', canonical order", "circuit", _authors_circuit),
    Method("circuit: canonical order, summary tail", "circuit", _circuit("canonical", "global")),
    Method("circuit: CBE", "circuit", _circuit("connected_importance", "global")),
    Method("circuit: scaffold core", "circuit", _circuit("scaffold_core", "global")),
    Method("circuit: central atoms", "circuit", _circuit("central", "global")),
    Method("circuit: connected TPSA", "circuit", _circuit("connected_tpsa", "global")),
    Method(REFERENCE, "circuit", lambda s: pharmacophore_embed(s).features),
    Method("ECFP 78 bits (width-matched)", "classical", lambda s: ecfp(s, bits=78, radius=2)),
    Method("ECFP 256 bits (authors')", "classical", lambda s: ecfp(s, bits=256, radius=2)),
    Method("ECFP 2048 bits", "classical", lambda s: ecfp(s, bits=2048, radius=3)),
    Method("MACCS keys", "classical", maccs),
    Method("RDKit descriptors (12)", "classical", rdkit_descriptors),
    Method("8 counts", "classical", trivial_descriptors),
    Method("control: canonical gate angles", "control", lambda s: circuit_parameters(s, "canonical")),
    Method("control: PSE 57 parameters", "control", _pse_parameters),
)

# Fails the invariance check by construction: the deposited order.
NEGATIVE_CONTROL = Method(
    "deposited order (negative control)", "circuit",
    lambda s: embed(s, order="source", strip_salts=False, tail_mode="global").features,
)


# ---------------------------------------------------------------------------
# Invariance, measured
# ---------------------------------------------------------------------------

def invariance_gap(method: Method, smiles: list[str], seed: int = 0) -> float:
    """Largest relative change of the feature vector under atom renumbering."""
    worst = 0.0
    for text in smiles:
        reference = np.asarray(method.build(text), dtype=float)
        mol = Chem.MolFromSmiles(text)
        for k in range(INVARIANCE_RENUMBERINGS):
            other = np.asarray(method.build(renumbered_smiles(mol, seed + k)), dtype=float)
            gap = np.abs(other - reference) / (1.0 + np.abs(reference))
            worst = max(worst, float(gap.max()))
    return worst


def invariance_table(frame: pd.DataFrame, methods: tuple = None) -> pd.DataFrame:
    methods = METHODS if methods is None else methods
    rng = np.random.default_rng(0)
    pick = rng.choice(len(frame), size=INVARIANCE_MOLECULES, replace=False)
    smiles = [frame["canonical_smiles"].iloc[i] for i in pick]
    rows = []
    for method in (*methods, NEGATIVE_CONTROL):
        gap = invariance_gap(method, smiles)
        rows.append({"method": method.name, "family": method.family,
                     "max_relative_change": gap, "invariant": gap < INVARIANT_BELOW})
        print(f"  invariance  {method.name:<42} {gap:.2e}  "
              f"{'yes' if gap < INVARIANT_BELOW else 'NO'}", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Out-of-fold scores
# ---------------------------------------------------------------------------

def out_of_fold(X, y, groups, seed: int, model: str):
    """Scores for every molecule and the fold each one was held out in."""
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    scores = np.zeros(len(y))
    folds = np.zeros(len(y), dtype=int)
    for k, (train, test) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
        if model == "svm":
            estimator = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=SVM_C))
            estimator.fit(X[train], y[train])
            scores[test] = estimator.decision_function(X[test])
        else:
            estimator = RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1)
            estimator.fit(X[train], y[train])
            scores[test] = estimator.predict_proba(X[test])[:, 1]
        folds[test] = k
    return scores, folds


def fold_aucs(y, scores: dict[int, np.ndarray], folds: dict[int, np.ndarray]) -> np.ndarray:
    """The 25 (seed, fold) AUCs, in a fixed order."""
    return np.asarray([
        roc_auc_score(y[folds[s] == k], scores[s][folds[s] == k])
        for s in FOLD_SEEDS for k in range(N_FOLDS)
    ])


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def holm(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def signed_rank_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p; 1.0 when the two are identical."""
    difference = np.asarray(a) - np.asarray(b)
    if not np.any(difference):
        return 1.0
    return float(wilcoxon(difference, zero_method="wilcox").pvalue)


def compare_to_reference(y, groups, auc: dict, scores: dict, model: str,
                         rng: np.random.Generator, methods: tuple = None) -> pd.DataFrame:
    methods = METHODS if methods is None else methods
    names = [m.name for m in methods if m.name != REFERENCE]
    rows = []
    for name in names:
        boot = paired_auc_bootstrap(
            y, scores[(REFERENCE, model)][PRIMARY_SEED], scores[(name, model)][PRIMARY_SEED],
            groups, rng, N_BOOT)
        rows.append({
            "model": model, "method": name,
            "auc_reference": float(auc[(REFERENCE, model)].mean()),
            "auc_method": float(auc[(name, model)].mean()),
            "delta_mean_fold_auc": float((auc[(REFERENCE, model)] - auc[(name, model)]).mean()),
            "delta_pooled_auc": boot["delta"], "ci_low": boot["ci_low"],
            "ci_high": boot["ci_high"], "p_bootstrap": boot["p"],
            "p_wilcoxon": signed_rank_p(auc[(REFERENCE, model)], auc[(name, model)]),
        })
    table = pd.DataFrame(rows)
    table["p_bootstrap_holm"] = holm(table["p_bootstrap"])
    table["p_wilcoxon_holm"] = holm(table["p_wilcoxon"])
    return table


def omnibus(auc: dict, model: str, methods: tuple = None) -> dict:
    methods = METHODS if methods is None else methods
    names = [m.name for m in methods]
    blocks = np.column_stack([auc[(n, model)] for n in names])
    statistic, p = friedmanchisquare(*blocks.T)
    ranks = pd.DataFrame(blocks, columns=names).rank(axis=1, ascending=False).mean()
    return {"model": model, "friedman_chi2": float(statistic), "p": float(p),
            "blocks": int(blocks.shape[0]), "methods": len(names),
            "best_mean_rank": ranks.idxmin(), "mean_ranks": ranks.round(2).to_dict()}


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def run(outdir: Path = PAPER_DIR) -> dict[str, pd.DataFrame]:
    outdir.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    smiles = list(frame["canonical_smiles"])
    print(f"{len(y)} molecules, {len(set(groups))} scaffolds, "
          f"{len(FOLD_SEEDS)} fold seeds, {len(METHODS)} methods", flush=True)

    print("\ninvariance under atom renumbering", flush=True)
    invariance = invariance_table(frame)

    auc, scores, summary = {}, {}, []
    for method in METHODS:
        X = np.asarray([method.build(s) for s in smiles], dtype=float)
        for model in MODELS:
            per_seed, folds = {}, {}
            for seed in FOLD_SEEDS:
                per_seed[seed], folds[seed] = out_of_fold(X, y, groups, seed, model)
            scores[(method.name, model)] = per_seed
            auc[(method.name, model)] = fold_aucs(y, per_seed, folds)
            pooled = [roc_auc_score(y, per_seed[s]) for s in FOLD_SEEDS]
            summary.append({"method": method.name, "family": method.family,
                            "model": model, "n_features": X.shape[1],
                            "auc_mean": float(np.mean(pooled)),
                            "auc_sd": float(np.std(pooled, ddof=1))})
            print(f"  {method.name:<42} {model:<4} {np.mean(pooled):.4f} "
                  f"+- {np.std(pooled, ddof=1):.4f}", flush=True)

    rng = np.random.default_rng(0)
    tests = pd.concat([compare_to_reference(y, groups, auc, scores, m, rng)
                       for m in MODELS], ignore_index=True)
    omnibus_rows = [omnibus(auc, m) for m in MODELS]

    print("\nFriedman omnibus", flush=True)
    for row in omnibus_rows:
        print(f"  {row['model']:<4} chi2 = {row['friedman_chi2']:.1f}  p = {row['p']:.2e}  "
              f"best mean rank: {row['best_mean_rank']}", flush=True)

    tables = {
        "auc": pd.DataFrame(summary),
        "tests": tests,
        "invariance": invariance,
        "omnibus": pd.DataFrame([{k: v for k, v in r.items() if k != "mean_ranks"}
                                 for r in omnibus_rows]),
    }
    for name, table in tables.items():
        table.to_csv(outdir / f"invariant_comparison_{name}.csv", index=False,
                     float_format="%.6g")
    print(f"\nwrote invariant_comparison_*.csv to {outdir}", flush=True)
    return tables
