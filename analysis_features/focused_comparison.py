"""PSE against three families of rivals, on the 1955 cleaned molecules.

    python -m analysis_features focused-comparison

A narrower version of ``invariant-comparison`` for the question the team
actually asks: does the chemistry-ordered circuit (PSE) beat

  * the plain canonical-order circuit with the summary tail,
  * the circuit that picks atoms by connected TPSA, and
  * the classical encodings (ECFP 78/256/2048, MACCS, RDKit descriptors, counts)?

Everything is held fixed exactly as in ``invariant_comparison`` (1955 molecules
from ``load_frame()``, scaffold-grouped 5-fold CV, five fold seeds, an RBF-SVM
and a 500-tree random forest, both always reported). What changes is the
*number of comparisons*: 8 rivals instead of 14, so Holm's correction is
milder. The methods are the very objects of ``invariant_comparison.METHODS``,
so the features are identical and so are the AUCs.

It also writes the 25 per-split AUCs of every method and a Bland--Altman
summary of PSE against each rival (see ``bland_altman``).

Writes ``results/paper/focused_comparison_{auc,tests,invariance,fold_auc,bland_altman}.csv``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .benchmark import load_frame, scaffold_groups
from .connected_benchmark import FOLD_SEEDS
from .invariant_comparison import (MODELS, REFERENCE, METHODS, compare_to_reference,
                                   fold_aucs, invariance_table, out_of_fold)

PAPER_DIR = Path(__file__).resolve().parent.parent / "results" / "paper"

KEPT_CIRCUITS = ("circuit: canonical order, summary tail", "circuit: connected TPSA", REFERENCE)
FOCUSED = tuple(m for m in METHODS if m.family == "classical" or m.name in KEPT_CIRCUITS)


LIMIT_Z = 1.96   # limits of agreement = bias +- 1.96 SD of the differences


def bland_altman(a: np.ndarray, b: np.ndarray) -> dict:
    """Bland--Altman agreement between two methods measured on the same splits.

    ``a`` and ``b`` hold one AUC per (seed, fold) split, in the same order.
    The x-axis of the plot is the mean of the pair, the y-axis the difference
    a - b. ``bias`` is the average difference; the *limits of agreement*
    (bias +- 1.96 SD) bracket where 95 % of single splits are expected to fall.
    They describe split-to-split scatter, not a confidence interval, because
    the 25 splits share molecules and are not independent.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    bias = float(diff.mean())
    sd = float(diff.std(ddof=1))
    return {"bias": bias, "sd_diff": sd, "loa_low": bias - LIMIT_Z * sd,
            "loa_high": bias + LIMIT_Z * sd,
            "share_a_better": float((diff > 0).mean())}


def run(outdir: Path = PAPER_DIR) -> dict[str, pd.DataFrame]:
    outdir.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    smiles = list(frame["canonical_smiles"])
    print(f"{len(y)} molecules, {len(set(groups))} scaffolds, {len(FOCUSED)} methods "
          f"({len(FOCUSED) - 1} rivals)", flush=True)

    invariance = invariance_table(frame, FOCUSED)
    auc, scores, summary = {}, {}, []
    for method in FOCUSED:
        X = np.asarray([method.build(s) for s in smiles], dtype=float)
        for model in MODELS:
            per_seed, folds = {}, {}
            for seed in FOLD_SEEDS:
                per_seed[seed], folds[seed] = out_of_fold(X, y, groups, seed, model)
            scores[(method.name, model)] = per_seed
            auc[(method.name, model)] = fold_aucs(y, per_seed, folds)
            pooled = [roc_auc_score(y, per_seed[s]) for s in FOLD_SEEDS]
            summary.append({"method": method.name, "family": method.family, "model": model,
                            "n_features": X.shape[1], "auc_mean": float(np.mean(pooled)),
                            "auc_sd": float(np.std(pooled, ddof=1))})
            print(f"  {method.name:<42} {model:<4} {np.mean(pooled):.4f}", flush=True)

    rng = np.random.default_rng(0)
    tests = pd.concat([compare_to_reference(y, groups, auc, scores, m, rng, FOCUSED)
                       for m in MODELS], ignore_index=True)
    fold_rows, ba_rows = [], []
    for (name, model), values in auc.items():
        fold_rows += [{"method": name, "model": model, "split": i, "auc": float(v)}
                      for i, v in enumerate(values)]
    for model in MODELS:
        for method in FOCUSED:
            if method.name != REFERENCE:
                ba_rows.append({"model": model, "method": method.name,
                                **bland_altman(auc[(REFERENCE, model)], auc[(method.name, model)])})
    tables = {"auc": pd.DataFrame(summary), "tests": tests, "invariance": invariance,
              "fold_auc": pd.DataFrame(fold_rows), "bland_altman": pd.DataFrame(ba_rows)}
    for name, table in tables.items():
        table.to_csv(outdir / f"focused_comparison_{name}.csv", index=False, float_format="%.6g")
    print(f"wrote focused_comparison_*.csv to {outdir}", flush=True)
    return tables
