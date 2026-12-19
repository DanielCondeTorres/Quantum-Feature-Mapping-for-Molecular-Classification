"""Learning curves: does a fixed quantum map win when data is scarce?

    python -m analysis_features learning-curves

The last open question
----------------------
Two experiments have already closed the obvious doors. The classical control
showed that handing PSE's own 57 gate parameters straight to a random forest
beats the circuit that consumes them (0.8949 against 0.8453). The readout
ladder showed that the loss is not compression: a fidelity kernel, which
discards nothing at all, scores 0.8397 — below the published 78-moment
readout. The deficit lives in the state preparation, not the measurement.

All of that was measured at full data: 1955 molecules, roughly 1564 of them in
each training fold. That is the regime where a random forest with 500 trees has
plenty of room to learn which of 167 MACCS bits matter.

The one regime left where a fixed map could genuinely win is the opposite one.
PSE's feature map has **no parameters to fit**. The role assignment is chemistry,
the angles are a lookup table, the couplings are topological distances. Nothing
in the encoding is estimated from the training set, so nothing in the encoding
can overfit it. A fingerprint model must learn, from the labels alone, which
sparse bits carry permeability; a fixed chemical map arrives already knowing.

The prediction, if that argument holds, is a **crossover**: at small training
sizes the fixed map should sit above the fingerprint, and the fingerprint should
overtake it as data accumulates.

The honest control
------------------
There is a cheap way to be fooled here. Low-dimensional dense features beat
high-dimensional sparse ones at small n for reasons that have nothing to do
with quantum mechanics — 78 dense columns are simply easier to fit from 50
examples than 2048 sparse bits. So the arm list includes **eight trivial
counts** (heavy atoms, rings, donors, acceptors, and so on). If PSE overtakes
MACCS at small n but eight hand-counted descriptors overtake it too, then the
effect is dimensionality, not the circuit, and the paper must say so.

Protocol
--------
For each of the five fold seeds, one scaffold-grouped fold is held out as a
**fixed test set** and never touched again. The training pool is the rest.
Training subsets are drawn from that pool at each size, stratified by label so
the class balance never drifts, and the same subset indices are handed to every
arm — the arms differ only in their features, never in which molecules they
saw. Three draws per (seed, size), so each point is a mean over up to fifteen
fits with a standard deviation across them.

Because the test set is fixed per seed and the scaffolds are disjoint from the
pool, a curve measures what it claims to measure: the same held-out chemistry,
scored by models that differ only in how much they were allowed to learn from.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .benchmark import SVM_C
from .connected_benchmark import FOLD_SEEDS, N_FOLDS
from .paper_experiments import PAPER_DIR
from .pharmacophore_embedding import pharmacophore_embed
from .pse_control import pse_parameters
from .reviewer_response import ecfp, maccs, trivial_descriptors

RDLogger.DisableLog("rdApp.*")

# Training-set sizes. The pool is 4/5 of 1955, so 1500 is very nearly all of it.
SIZES = (50, 100, 200, 400, 800, 1200, 1500)
REPEATS = 3
REFERENCE_ARM = "MACCS 167 bits + RF"


# ---------------------------------------------------------------------------
# Splitting and subsampling
# ---------------------------------------------------------------------------

def outer_splits(y: np.ndarray, groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """One scaffold-disjoint (training pool, fixed test set) pair per seed.

    The test set is a whole fold, so it is the same ~391 molecules for every
    training size in that seed. Only the pool is subsampled.
    """
    splits = []
    for seed in FOLD_SEEDS:
        splitter = StratifiedGroupKFold(
            n_splits=N_FOLDS, shuffle=True, random_state=seed
        )
        train_idx, test_idx = next(
            iter(splitter.split(np.zeros(len(y)), y, groups))
        )
        splits.append((np.asarray(train_idx), np.asarray(test_idx)))
    return splits


def subsample(pool: np.ndarray, y: np.ndarray, size: int,
              rng: np.random.Generator) -> np.ndarray:
    """A label-stratified draw of `size` molecules from the training pool.

    Stratifying matters most at the small end: an unstratified draw of 50 from
    a 76 % positive pool lands on four or five negatives often enough to turn
    the curve into noise about sampling rather than about learning.
    """
    if size >= len(pool):
        return pool

    positive = pool[y[pool] == 1]
    negative = pool[y[pool] == 0]
    share = len(positive) / len(pool)
    n_positive = int(round(size * share))
    # Keep at least one of each class, and never ask for more than exist.
    n_positive = max(1, min(n_positive, len(positive), size - 1))
    n_negative = size - n_positive
    if n_negative > len(negative):
        n_negative = len(negative)
        n_positive = size - n_negative

    drawn = np.concatenate([
        rng.choice(positive, size=n_positive, replace=False),
        rng.choice(negative, size=n_negative, replace=False),
    ])
    rng.shuffle(drawn)
    return drawn


def fit_score(X: np.ndarray, y: np.ndarray, train: np.ndarray,
              test: np.ndarray, model: str) -> np.ndarray:
    """The same two estimators the rest of the paper uses, unchanged."""
    if model == "svm":
        estimator = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=SVM_C))
        estimator.fit(X[train], y[train])
        return estimator.decision_function(X[test])
    estimator = RandomForestClassifier(
        n_estimators=500, random_state=0, n_jobs=-1
    )
    estimator.fit(X[train], y[train])
    return estimator.predict_proba(X[test])[:, 1]


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------

def _stack(fn, smiles: list[str]) -> np.ndarray:
    return np.asarray([fn(s) for s in smiles], dtype=float)


def build_arms(smiles: list[str]) -> dict[str, tuple[np.ndarray, str]]:
    """Every arm as (feature block, estimator).

    Two quantum readouts, the classical control on the circuit's own input, two
    fingerprint baselines, and the dimensionality control.
    """
    moments = _stack(lambda s: pharmacophore_embed(s).features, smiles)
    parameters = _stack(pse_parameters, smiles)

    return {
        "PSE circuit, 78 moments + SVM": (moments, "svm"),
        "PSE circuit, 78 moments + RF": (moments, "rf"),
        "PSE parameters, 57 raw + RF": (parameters, "rf"),
        REFERENCE_ARM: (_stack(maccs, smiles), "rf"),
        "ECFP 2048 bits + RF": (_stack(ecfp, smiles), "rf"),
        "8 trivial counts + RF": (_stack(trivial_descriptors, smiles), "rf"),
    }


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def run(outdir: Path | None = None) -> pd.DataFrame:
    from .benchmark import load_frame, scaffold_groups

    outdir = PAPER_DIR if outdir is None else outdir
    outdir.mkdir(parents=True, exist_ok=True)

    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    smiles = list(frame["canonical_smiles"])

    splits = outer_splits(y, groups)
    pool_sizes = [len(train) for train, _ in splits]
    test_sizes = [len(test) for _, test in splits]
    print(f"{len(smiles)} molecules, {len(set(groups))} scaffolds", flush=True)
    print(f"training pools {min(pool_sizes)}-{max(pool_sizes)}, "
          f"fixed test sets {min(test_sizes)}-{max(test_sizes)}", flush=True)
    print(f"sizes {SIZES}, {REPEATS} draws per (seed, size)\n", flush=True)

    arms = build_arms(smiles)

    # The molecule indices are drawn ONCE per (seed, size, draw) and reused by
    # every arm, so the arms are compared on identical training sets.
    draws: dict[tuple[int, int], list[np.ndarray]] = {}
    for split_position, (pool, _) in enumerate(splits):
        for size in SIZES:
            repeats = 1 if size >= len(pool) else REPEATS
            draws[(split_position, size)] = [
                subsample(pool, y, size,
                          np.random.default_rng((split_position, size, draw)))
                for draw in range(repeats)
            ]

    rows = []
    for name, (X, model) in arms.items():
        print(f"{name}  ({X.shape[1]} features, {model})", flush=True)
        for size in SIZES:
            aucs = []
            for split_position, (_, test) in enumerate(splits):
                for train in draws[(split_position, size)]:
                    scores = fit_score(X, y, train, test, model)
                    aucs.append(float(roc_auc_score(y[test], scores)))
            rows.append({
                "arm": name, "model": model, "n_features": X.shape[1],
                "train_size": size, "n_fits": len(aucs),
                "auc_mean": float(np.mean(aucs)),
                "auc_sd": float(np.std(aucs)),
            })
            print(f"    n={size:5d}  AUC={np.mean(aucs):.4f} "
                  f"± {np.std(aucs):.4f}  ({len(aucs)} fits)", flush=True)
        print(flush=True)

    table = pd.DataFrame(rows)

    # Gap to the strongest classical baseline at every size. A positive gap at
    # small n and a negative one at large n is the crossover the experiment
    # was built to look for.
    reference = table[table["arm"] == REFERENCE_ARM].set_index("train_size")
    table["delta_vs_maccs"] = [
        row.auc_mean - float(reference.loc[row.train_size, "auc_mean"])
        for row in table.itertuples()
    ]

    table.to_csv(outdir / "learning_curves.csv", index=False)
    print(f"wrote {outdir / 'learning_curves.csv'}\n", flush=True)

    print(f"gap to {REFERENCE_ARM} (positive = the arm is ahead)", flush=True)
    for name in arms:
        if name == REFERENCE_ARM:
            continue
        deltas = table[table["arm"] == name].set_index("train_size")
        cells = "  ".join(
            f"n={size}: {deltas.loc[size, 'delta_vs_maccs']:+.4f}"
            for size in SIZES
        )
        print(f"  {name:32s} {cells}", flush=True)

    return table
