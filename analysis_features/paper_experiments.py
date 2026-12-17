"""Everything the paper figures need, computed once and cached.

    python -m analysis_features paper-experiments

Writes ``results/paper/experiments.npz`` (out-of-fold scores, connectivity
diagnostics, atom-coverage distributions) and ``results/paper/arms.csv``.
Figures read the cache, so they can be restyled without recomputing.

Protocol, identical for every arm: the 1955 cleaned molecules, Murcko-scaffold
groups, 5-fold stratified group CV repeated over five fold seeds, fixed
SVM ``C=10``. Nothing is tuned on a test fold.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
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
from .config import N_BACKBONE, REPO_ROOT
from .connected_benchmark import FOLD_SEEDS, N_FOLDS, circuit_parameters
from .embedding import embed, heavy_atom_indices
from .quotient_embedding import quotient_embed
from .standardize import parse

RDLogger.DisableLog("rdApp.*")

PAPER_DIR = REPO_ROOT / "results" / "paper"


@dataclass(frozen=True)
class PaperArm:
    """One row of the paper's main table."""

    key: str
    label: str
    family: str
    kind: str          # "quantum", "classical" or "quantum-quotient"
    order: str = ""
    model: str = "svm"
    strip_salts: bool = True
    angle_mode: str = "mean"


ARMS: tuple[PaperArm, ...] = (
    # Representation-dependent reference, kept to show the leak, never as a target.
    PaperArm("source", "Deposited SMILES order", "LEAK", "quantum",
             order="source", strip_salts=False),
    # Published baseline.
    PaperArm("canonical", "Canonical traversal (baseline)", "BASELINE", "quantum",
             order="canonical"),
    # Ablations that isolate the two ingredients.
    PaperArm("central", "Connected, no chemistry", "ABLATION", "quantum",
             order="central"),
    PaperArm("importance", "Chemistry, not connected", "ABLATION", "quantum",
             order="importance"),
    PaperArm("chemical", "Chemical coverage (prior work)", "ABLATION", "quantum",
             order="chemical"),
    # This paper's selectors.
    PaperArm("connected_importance", "CBE: importance walk", "CBE", "quantum",
             order="connected_importance"),
    PaperArm("scaffold_core", "CBE: scaffold core", "CBE", "quantum",
             order="scaffold_core"),
    PaperArm("connected_tpsa", "CBE: polarity walk", "CBE", "quantum",
             order="connected_tpsa"),
    # Coarse-grained map: no truncation at all.
    PaperArm("quotient10_mean", "Quotient map (mean χ)", "QUOTIENT",
             "quantum-quotient", angle_mode="mean"),
    PaperArm("quotient10_max", "Quotient map (max χ)", "QUOTIENT",
             "quantum-quotient", angle_mode="max"),
    # The control: the circuit's own parameters, no circuit.
    PaperArm("canonical_angles_svm", "Gate angles, SVM (canonical)", "CLASSICAL",
             "classical", order="canonical", model="svm"),
    PaperArm("canonical_angles_rf", "Gate angles, RF (canonical)", "CLASSICAL",
             "classical", order="canonical", model="rf"),
    PaperArm("connected_angles_svm", "Gate angles, SVM (CBE)", "CLASSICAL",
             "classical", order="connected_importance", model="svm"),
    PaperArm("connected_angles_rf", "Gate angles, RF (CBE)", "CLASSICAL",
             "classical", order="connected_importance", model="rf"),
)

# Orders whose backbone connectivity enters the diagnostic figure.
DIAGNOSTIC_ORDERS = (
    "source", "canonical", "chemical", "central", "importance",
    "connected_importance", "scaffold_core", "connected_tpsa",
    "canonical_permuted",
)


def _features(frame: pd.DataFrame, arm: PaperArm) -> np.ndarray:
    smiles = list(frame["canonical_smiles"])
    if arm.kind == "quantum-quotient":
        return np.asarray([
            quotient_embed(s, n_groups=N_BACKBONE, angle_mode=arm.angle_mode).features
            for s in smiles
        ])
    if arm.kind == "classical":
        return np.asarray([circuit_parameters(s, arm.order) for s in smiles])
    return build_features(
        frame,
        Arm(arm.key, arm.order, strip_salts=arm.strip_salts, tail_mode="global"),
    )


def _out_of_fold(X, y, groups, seed, model):
    splitter = StratifiedGroupKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=seed
    )
    scores = np.zeros(len(y))
    for train_idx, test_idx in splitter.split(np.zeros(len(y)), y, groups):
        if model == "svm":
            estimator = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=SVM_C))
            estimator.fit(X[train_idx], y[train_idx])
            scores[test_idx] = estimator.decision_function(X[test_idx])
        else:
            estimator = RandomForestClassifier(
                n_estimators=500, random_state=0, n_jobs=-1
            )
            estimator.fit(X[train_idx], y[train_idx])
            scores[test_idx] = estimator.predict_proba(X[test_idx])[:, 1]
    return scores


def backbone_connectivity(frame: pd.DataFrame, order: str) -> dict[str, float]:
    """Fraction of molecules whose backbone is a single connected fragment."""
    strip = order != "source"
    connected, internal_edges = [], []
    for source_smiles, canonical in zip(
        frame["source_smiles"], frame["canonical_smiles"]
    ):
        smiles = source_smiles if order.startswith("source") else canonical
        result = embed(
            smiles, order=order, strip_salts=strip, tail_mode="global", random_seed=0
        )
        mol = parse(result.parent_smiles)
        chosen = set(result.backbone_atoms)
        graph = nx.Graph()
        graph.add_nodes_from(chosen)
        count = 0
        for bond in mol.GetBonds():
            left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if left in chosen and right in chosen:
                graph.add_edge(left, right)
                count += 1
        connected.append(
            graph.number_of_nodes() > 0 and nx.is_connected(graph)
        )
        internal_edges.append(count)
    return {
        "fraction_connected": float(np.mean(connected)),
        "mean_internal_edges": float(np.mean(internal_edges)),
    }


def atom_coverage(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """What fraction of each molecule each map resolves individually."""
    truncation, quotient, heavy_counts = [], [], []
    for smiles in frame["canonical_smiles"]:
        mol = parse(smiles)
        heavy = len(heavy_atom_indices(mol))
        heavy_counts.append(heavy)
        truncation.append(min(N_BACKBONE, heavy) / heavy)
        result = quotient_embed(smiles, n_groups=N_BACKBONE)
        quotient.append(result.atoms_covered / result.heavy_atoms)
    return {
        "truncation_coverage": np.asarray(truncation),
        "quotient_coverage": np.asarray(quotient),
        "heavy_atoms": np.asarray(heavy_counts),
    }


def run(outdir: Path = PAPER_DIR) -> pd.DataFrame:
    outdir.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    print(f"{len(frame)} molecules, {len(set(groups))} scaffolds", flush=True)

    rows, cache = [], {"y": y}
    for arm in ARMS:
        X = _features(frame, arm)
        per_seed = []
        for seed in FOLD_SEEDS:
            scores = _out_of_fold(X, y, groups, seed, arm.model)
            per_seed.append(float(roc_auc_score(y, scores)))
            if seed == FOLD_SEEDS[0]:
                cache[f"scores__{arm.key}"] = scores
        rows.append({
            "arm": arm.key,
            "label": arm.label,
            "family": arm.family,
            "kind": arm.kind,
            "model": arm.model,
            "auc_mean": float(np.mean(per_seed)),
            "auc_sd": float(np.std(per_seed)),
            "auc_min": float(np.min(per_seed)),
            "auc_max": float(np.max(per_seed)),
        })
        cache[f"per_seed__{arm.key}"] = np.asarray(per_seed)
        print(f"  {arm.key:24s} AUC={rows[-1]['auc_mean']:.4f}", flush=True)

    print("connectivity diagnostic...", flush=True)
    diagnostics = []
    table = pd.DataFrame(rows).set_index("arm")
    for order in DIAGNOSTIC_ORDERS:
        stats = backbone_connectivity(frame, order)
        auc = float(table.loc[order, "auc_mean"]) if order in table.index else np.nan
        if np.isnan(auc):
            X = build_features(
                frame,
                Arm(order, order, strip_salts=order != "source", tail_mode="global"),
            )
            auc = float(np.mean([
                roc_auc_score(y, _out_of_fold(X, y, groups, s, "svm"))
                for s in FOLD_SEEDS
            ]))
        diagnostics.append({"order": order, "auc_mean": auc, **stats})
        print(f"  {order:24s} connected={stats['fraction_connected']:.3f} "
              f"AUC={auc:.4f}", flush=True)

    print("atom coverage...", flush=True)
    coverage = atom_coverage(frame)
    cache.update(coverage)

    np.savez_compressed(outdir / "experiments.npz", **cache)
    arms_table = pd.DataFrame(rows)
    arms_table.to_csv(outdir / "arms.csv", index=False)
    diag_table = pd.DataFrame(diagnostics)
    diag_table.to_csv(outdir / "connectivity.csv", index=False)
    (outdir / "settings.json").write_text(json.dumps({
        "molecules": int(len(frame)),
        "scaffolds": int(len(set(groups))),
        "folds": N_FOLDS,
        "fold_seeds": list(FOLD_SEEDS),
        "svm_C": SVM_C,
        "random_forest_trees": 500,
        "readout": "78 Pauli moments (12 <Z_i>, 66 <Z_iZ_j>)",
    }, indent=2) + "\n")
    return arms_table
