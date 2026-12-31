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

Writes ``results/paper/focused_comparison_{auc,tests,invariance}.csv``.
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
    tables = {"auc": pd.DataFrame(summary), "tests": tests, "invariance": invariance}
    for name, table in tables.items():
        table.to_csv(outdir / f"focused_comparison_{name}.csv", index=False, float_format="%.6g")
    print(f"wrote focused_comparison_*.csv to {outdir}", flush=True)
    return tables
