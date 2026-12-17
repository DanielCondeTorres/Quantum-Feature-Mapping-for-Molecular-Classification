"""Connected atom orders, the quotient map, and the classical control.

Run from the repository root::

    python -m analysis_features connected-benchmark

Three questions, one protocol (1955 cleaned molecules, scaffold-grouped
5-fold CV repeated over five fold seeds, fixed SVM ``C=10``):

1. Does keeping the ten backbone atoms *connected* improve the feature map?
2. Does coarse-graining the graph, so every atom reaches a qubit, do better
   than truncating to ten atoms?
3. Does the circuit add anything over its own 78 input angles?

Question 3 is the control the comparison needs. The 10+2 circuit is fully
parameterised by 78 numbers (12 Ry angles and 66 pairwise Rxx angles), so
handing those numbers to a classical model asks whether running the circuit
buys anything the parameters do not already contain.

Outputs land in ``results/``:

``connected_order_benchmark.csv``
    One row per arm: mean AUC over the fold seeds, its spread, and the paired
    difference against the canonical baseline.
``connected_order_benchmark.json``
    The same numbers plus per-seed AUCs and the run configuration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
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

from .benchmark import Arm, build_features, load_frame, scaffold_groups, SVM_C
from .config import N_QUBITS, REPO_ROOT
from .embedding import embed
from .quotient_embedding import quotient_embed

RDLogger.DisableLog("rdApp.*")

RESULTS_DIR = REPO_ROOT / "results"
FOLD_SEEDS = (42, 7, 13, 2024, 99)
N_FOLDS = 5
BOOTSTRAP = 2000
QUBIT_PAIRS = [(i, j) for i in range(N_QUBITS) for j in range(i + 1, N_QUBITS)]


@dataclass
class ArmScore:
    name: str
    family: str
    description: str
    auc_mean: float
    auc_sd: float
    per_seed: list[float] = field(default_factory=list)
    delta_vs_canonical: float | None = None
    delta_ci_low: float | None = None
    delta_ci_high: float | None = None
    delta_p: float | None = None


def circuit_parameters(smiles: str, order: str) -> np.ndarray:
    """The circuit's own 78 gate angles, with no circuit run.

    Layout matches the Pauli readout: twelve Ry angles, then one summed Rxx
    angle per qubit pair (zero where the pair carries no bond).
    """
    result = embed(smiles, order=order, strip_salts=True, tail_mode="global")
    ry = np.zeros(N_QUBITS)
    for info in result.qubits:
        ry[info.qubit] = info.angle
    ry[10], ry[11] = result.tail_angles
    rxx: dict[tuple[int, int], float] = {}
    for left, right, theta in result.bond_gates:
        key = (min(left, right), max(left, right))
        rxx[key] = rxx.get(key, 0.0) + theta
    return np.concatenate(
        [ry, np.asarray([rxx.get(pair, 0.0) for pair in QUBIT_PAIRS])]
    )


def _out_of_fold(X, y, groups, seed, model):
    splitter = StratifiedGroupKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=seed
    )
    scores = np.zeros(len(y))
    for train_idx, test_idx in splitter.split(np.zeros(len(y)), y, groups):
        if model == "svm":
            estimator = make_pipeline(
                StandardScaler(), SVC(kernel="rbf", C=SVM_C)
            )
            estimator.fit(X[train_idx], y[train_idx])
            scores[test_idx] = estimator.decision_function(X[test_idx])
        else:
            estimator = RandomForestClassifier(
                n_estimators=500, random_state=0, n_jobs=-1
            )
            estimator.fit(X[train_idx], y[train_idx])
            scores[test_idx] = estimator.predict_proba(X[test_idx])[:, 1]
    return scores


def _paired_delta(y, reference, candidate, rng):
    """Bootstrap the AUC difference over molecules, keeping the pairing."""
    deltas = []
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(
            roc_auc_score(y[idx], candidate[idx])
            - roc_auc_score(y[idx], reference[idx])
        )
    deltas = np.asarray(deltas)
    low, high = np.percentile(deltas, [2.5, 97.5])
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return float(deltas.mean()), float(low), float(high), float(min(p, 1.0))


def run(outdir: Path = RESULTS_DIR) -> pd.DataFrame:
    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    smiles = list(frame["canonical_smiles"])

    def quantum(order):
        return build_features(
            frame, Arm(order, order, strip_salts=True, tail_mode="global")
        )

    arms: list[tuple[str, str, str, np.ndarray, str]] = [
        ("canonical", "BASELINE",
         "first ten heavy atoms of the canonical SMILES traversal",
         quantum("canonical"), "svm"),
        ("central", "CONTROL",
         "connected walk from the topological centre; no atom chemistry",
         quantum("central"), "svm"),
        ("importance", "CONTROL",
         "ten highest-importance atoms, connectivity ignored",
         quantum("importance"), "svm"),
        ("connected_importance", "CONNECTED",
         "connected walk from the most important atom, best neighbour first",
         quantum("connected_importance"), "svm"),
        ("scaffold_core", "CONNECTED",
         "Murcko scaffold first, then outwards by importance",
         quantum("scaffold_core"), "svm"),
        ("connected_tpsa", "CONNECTED",
         "connected walk from the most polar atom",
         quantum("connected_tpsa"), "svm"),
        ("quotient10_mean", "QUOTIENT",
         "graph contracted to ten connected groups; every atom encoded",
         np.asarray([quotient_embed(s, n_groups=10, angle_mode="mean").features
                     for s in smiles]), "svm"),
        ("quotient10_max", "QUOTIENT",
         "same contraction, angle from the most electronegative atom per group",
         np.asarray([quotient_embed(s, n_groups=10, angle_mode="max").features
                     for s in smiles]), "svm"),
        ("canonical_angles_svm", "CLASSICAL",
         "the circuit's own 78 gate angles, same SVM, no circuit",
         np.asarray([circuit_parameters(s, "canonical") for s in smiles]), "svm"),
        ("canonical_angles_rf", "CLASSICAL",
         "the circuit's own 78 gate angles, random forest",
         np.asarray([circuit_parameters(s, "canonical") for s in smiles]), "rf"),
        ("connected_angles_rf", "CLASSICAL",
         "connected-order gate angles, random forest",
         np.asarray([circuit_parameters(s, "connected_importance") for s in smiles]),
         "rf"),
    ]

    reference_scores = None
    results: list[ArmScore] = []
    rng = np.random.default_rng(0)
    for name, family, description, X, model in arms:
        per_seed = [
            float(roc_auc_score(y, _out_of_fold(X, y, groups, seed, model)))
            for seed in FOLD_SEEDS
        ]
        score = ArmScore(
            name=name,
            family=family,
            description=description,
            auc_mean=float(np.mean(per_seed)),
            auc_sd=float(np.std(per_seed)),
            per_seed=per_seed,
        )
        primary = _out_of_fold(X, y, groups, FOLD_SEEDS[0], model)
        if name == "canonical":
            reference_scores = primary
        else:
            delta, low, high, p = _paired_delta(y, reference_scores, primary, rng)
            score.delta_vs_canonical, score.delta_ci_low = delta, low
            score.delta_ci_high, score.delta_p = high, p
        results.append(score)
        print(
            f"  {name:24s} AUC={score.auc_mean:.4f} (sd {score.auc_sd:.4f})",
            flush=True,
        )

    outdir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([
        {
            "arm": r.name,
            "family": r.family,
            "auc_mean": r.auc_mean,
            "auc_sd": r.auc_sd,
            "delta_vs_canonical": r.delta_vs_canonical,
            "delta_ci_low": r.delta_ci_low,
            "delta_ci_high": r.delta_ci_high,
            "delta_p": r.delta_p,
            "description": r.description,
        }
        for r in results
    ])
    table.to_csv(outdir / "connected_order_benchmark.csv", index=False)
    (outdir / "connected_order_benchmark.json").write_text(
        json.dumps(
            {
                "molecules": int(len(frame)),
                "scaffolds": int(len(set(groups))),
                "folds": N_FOLDS,
                "fold_seeds": list(FOLD_SEEDS),
                "svm_C": SVM_C,
                "bootstrap": BOOTSTRAP,
                "arms": [
                    {
                        "arm": r.name,
                        "family": r.family,
                        "description": r.description,
                        "auc_mean": r.auc_mean,
                        "auc_sd": r.auc_sd,
                        "per_seed": r.per_seed,
                        "delta_vs_canonical": r.delta_vs_canonical,
                        "delta_ci": [r.delta_ci_low, r.delta_ci_high],
                        "delta_p": r.delta_p,
                    }
                    for r in results
                ],
            },
            indent=2,
        )
        + "\n"
    )
    return table
