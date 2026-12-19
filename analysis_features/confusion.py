"""Confusion matrices for every arm, out of fold.

    python -m analysis_features confusion

An AUC is a ranking score: it never says what the model would actually *call*
a molecule. A confusion matrix does, and on BBBP that matters, because the
dataset is 76 % permeable (1494 BBB+ against 461 BBB-). A classifier that
answers "permeable" every single time already scores 76 % accuracy while being
useless for the only question a medicinal chemist asks, which is whether a
candidate will *fail* to reach the brain.

So each arm is reported twice:

* at its **native threshold** - SVM decision function at 0, random forest at
  probability 0.5 - which is what the model does if you deploy it as is;
* at the **balanced threshold** - Youden's J, the point of the ROC curve
  furthest from chance - which is what the model can do once the operating
  point is tuned for the minority class.

Everything is out of fold: predictions for a molecule always come from a model
that never saw it, nor any molecule sharing its Murcko scaffold. Counts are
averaged over the five fold seeds, so a cell is a mean over five independent
splits rather than one lucky partition.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from .benchmark import Arm, build_features, load_frame, scaffold_groups
from .reviewer_response import (
    FOLD_SEEDS,
    _out_of_fold,
    ecfp,
    feature_masks,
    maccs,
    trivial_descriptors,
)

POSITIVE_LABEL = "BBB+ (permeable)"
NEGATIVE_LABEL = "BBB- (not permeable)"


@dataclass(frozen=True)
class ConfusionResult:
    """Mean confusion counts and metrics for one arm, over the fold seeds."""

    arm: str
    threshold_rule: str
    tn: float
    fp: float
    fn: float
    tp: float
    auc: float
    metrics: dict = field(default_factory=dict)

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.tn, self.fp], [self.fn, self.tp]], dtype=float)


def _metrics(tn: float, fp: float, fn: float, tp: float) -> dict:
    total = tn + fp + fn + tp
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    npv = tn / (tn + fn) if tn + fn else 0.0
    f1 = (2 * precision * sensitivity / (precision + sensitivity)
          if precision + sensitivity else 0.0)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denom) if denom else 0.0
    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "balanced_accuracy": 0.5 * (sensitivity + specificity),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "npv": npv,
        "f1": f1,
        "mcc": float(mcc),
    }


def _youden_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, cuts = roc_curve(y, scores)
    return float(cuts[int(np.argmax(tpr - fpr))])


def confusion_for(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                  arm: str, model: str = "svm") -> list[ConfusionResult]:
    """Out-of-fold confusion matrices at the native and balanced thresholds."""
    native_cut = 0.0 if model == "svm" else 0.5
    per_rule: dict[str, list[np.ndarray]] = {"native": [], "balanced": []}
    aucs = []
    for seed in FOLD_SEEDS:
        scores = _out_of_fold(X, y, groups, seed, model)
        aucs.append(float(roc_auc_score(y, scores)))
        cuts = {"native": native_cut, "balanced": _youden_threshold(y, scores)}
        for rule, cut in cuts.items():
            predicted = (scores >= cut).astype(int)
            per_rule[rule].append(np.array([
                float(np.sum((y == 0) & (predicted == 0))),
                float(np.sum((y == 0) & (predicted == 1))),
                float(np.sum((y == 1) & (predicted == 0))),
                float(np.sum((y == 1) & (predicted == 1))),
            ]))
    auc = float(np.mean(aucs))
    out = []
    for rule, counts in per_rule.items():
        tn, fp, fn, tp = np.mean(np.vstack(counts), axis=0)
        out.append(ConfusionResult(
            arm=arm, threshold_rule=rule, tn=tn, fp=fp, fn=fn, tp=tp,
            auc=auc, metrics=_metrics(tn, fp, fn, tp)))
    return out


def _stack(featurizer, smiles: list[str]) -> np.ndarray:
    """The classical featurizers are per-molecule; the classifiers want a block."""
    return np.asarray([featurizer(s) for s in smiles], dtype=float)


def arm_features(frame: pd.DataFrame) -> dict[str, tuple[np.ndarray, str]]:
    """Every arm that gets a confusion matrix, as (features, model)."""
    from .pharmacophore_embedding import pharmacophore_embed

    smiles = list(frame["canonical_smiles"])
    pse = np.asarray([pharmacophore_embed(s).features for s in smiles])
    masks = feature_masks()
    canonical = build_features(
        frame, Arm("c", "canonical", strip_salts=True, tail_mode="global"))
    cbe = build_features(
        frame, Arm("b", "connected_importance", strip_salts=True,
                   tail_mode="global"))
    return {
        "10+2 canonical order": (canonical, "svm"),
        "10+2 CBE order": (cbe, "svm"),
        "PSE (chemical roles)": (pse, "svm"),
        "PSE backbone only (10 qubits)": (
            pse[:, masks["backbone only (10 qubits)"]], "svm"),
        "PSE summary only (2 qubits)": (
            pse[:, masks["summary qubits only (2 qubits)"]], "svm"),
        "MACCS 167 + RF": (_stack(maccs, smiles), "rf"),
        "ECFP 2048 + RF": (_stack(ecfp, smiles), "rf"),
        "8 trivial counts + RF": (_stack(trivial_descriptors, smiles), "rf"),
        "always predict BBB+": (np.zeros((len(smiles), 1)), "constant"),
    }


def _constant_result(y: np.ndarray) -> list[ConfusionResult]:
    """The baseline every accuracy number on this dataset has to beat."""
    tp = float(np.sum(y == 1))
    fp = float(np.sum(y == 0))
    rows = []
    for rule in ("native", "balanced"):
        rows.append(ConfusionResult(
            arm="always predict BBB+", threshold_rule=rule,
            tn=0.0, fp=fp, fn=0.0, tp=tp, auc=0.5,
            metrics=_metrics(0.0, fp, 0.0, tp)))
    return rows


def run(outdir=None) -> pd.DataFrame:
    from .paper_experiments import PAPER_DIR

    outdir = PAPER_DIR if outdir is None else outdir
    outdir.mkdir(parents=True, exist_ok=True)

    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    print(f"  {len(y)} molecules: {int((y == 1).sum())} BBB+, "
          f"{int((y == 0).sum())} BBB-  "
          f"(majority class = {(y == 1).mean():.1%})\n", flush=True)

    rows = []
    for arm, (X, model) in arm_features(frame).items():
        results = (_constant_result(y) if model == "constant"
                   else confusion_for(X, y, groups, arm, model))
        for result in results:
            rows.append({
                "arm": result.arm, "threshold": result.threshold_rule,
                "tn": result.tn, "fp": result.fp,
                "fn": result.fn, "tp": result.tp,
                "auc": result.auc, **result.metrics,
            })
        native = next(r for r in results if r.threshold_rule == "native")
        balanced = next(r for r in results if r.threshold_rule == "balanced")
        print(f"  {arm:32s} auc={native.auc:.4f}  "
              f"acc={native.metrics['accuracy']:.3f}  "
              f"spec={native.metrics['specificity']:.3f}  "
              f"balanced-acc@J={balanced.metrics['balanced_accuracy']:.3f}",
              flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(outdir / "confusion.csv", index=False)
    print(f"\n  wrote {outdir / 'confusion.csv'}", flush=True)
    return table
