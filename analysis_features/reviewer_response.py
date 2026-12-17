"""Experiments answering the three QCE26 reviews.

    python -m analysis_features reviewer-response

Reviewer 3 asked for the decisive one: "the molecules do not have a well-defined
'first ten atoms', nor is there an attempt to show that different orderings of
a molecular structure encode the same information."

That is a question about **permutation invariance**. A molecule is a graph; the
numbering of its atoms is arbitrary. A representation that changes when the
atoms are renumbered is not a function of the molecule at all, and any score it
obtains is partly a score for how the file was written.

Reviewer 2 asked for a size split (<=12 heavy atoms vs more), expecting the
truncation to show up as degradation on the larger set.

Reviewer 1 asked for classical baselines beyond a truncated ECFP.

The fourth experiment is ours: how much of the quantum arm's score survives if
the circuit is replaced by a handful of trivial whole-molecule counts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .benchmark import Arm, build_features, load_frame, scaffold_groups, SVM_C
from .config import N_BACKBONE, REPO_ROOT
from .connected_benchmark import FOLD_SEEDS, N_FOLDS
from .elements import electronegativity
from .embedding import embed, heavy_atom_indices
from .paper_experiments import PAPER_DIR
from .standardize import parse

RDLogger.DisableLog("rdApp.*")

RENUMBERINGS = 12
INVARIANCE_SAMPLE = 300


# ---------------------------------------------------------------------------
# Reviewer 3: is the encoding a function of the molecule?
# ---------------------------------------------------------------------------

def renumbered_smiles(mol: Chem.Mol, seed: int) -> str:
    """The same molecule, written with its atoms in a shuffled order.

    ``canonical=False`` keeps the shuffled traversal in the output string, which
    is exactly what a differently-prepared source file would contain.
    """
    order = list(range(mol.GetNumAtoms()))
    np.random.default_rng(seed).shuffle(order)
    return Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False)


def invariance(frame: pd.DataFrame, orders: tuple[str, ...]) -> pd.DataFrame:
    """Feature-vector spread over random renumberings of each molecule."""
    sample = frame.sample(INVARIANCE_SAMPLE, random_state=0)
    rows = []
    for order in orders:
        strip = order != "source"
        deviations, exact = [], []
        for smiles in sample["canonical_smiles"]:
            mol = parse(smiles)
            variants = [renumbered_smiles(mol, seed) for seed in range(RENUMBERINGS)]
            vectors = np.asarray([
                embed(v, order=order, strip_salts=strip,
                      tail_mode="global").features
                for v in variants
            ])
            deviations.append(float(np.abs(vectors - vectors.mean(0)).mean()))
            exact.append(bool(np.allclose(vectors, vectors[0], atol=1e-9)))
        rows.append({
            "order": order,
            "mean_abs_deviation": float(np.mean(deviations)),
            "max_abs_deviation": float(np.max(deviations)),
            "fraction_invariant": float(np.mean(exact)),
        })
    return pd.DataFrame(rows)


def prediction_stability(frame, y, groups, order: str) -> dict:
    """How often does a re-written molecule change its own prediction?

    The model is trained once on the committed canonical strings, then asked to
    score renumbered copies of the held-out molecules. For a well-posed
    encoding the score is identical; otherwise the same molecule crosses the
    decision boundary depending on how it was typed.
    """
    strip = order != "source"
    X = build_features(frame, Arm(order, order, strip_salts=strip,
                                  tail_mode="global"))
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                                    random_state=FOLD_SEEDS[0])
    train_idx, test_idx = next(iter(splitter.split(np.zeros(len(y)), y, groups)))
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=SVM_C))
    model.fit(X[train_idx], y[train_idx])

    held = frame.iloc[test_idx]
    flips, spreads = [], []
    for smiles in held["canonical_smiles"].head(150):
        mol = parse(smiles)
        variants = [renumbered_smiles(mol, seed) for seed in range(6)]
        vectors = np.asarray([
            embed(v, order=order, strip_salts=strip, tail_mode="global").features
            for v in variants
        ])
        scores = model.decision_function(vectors)
        flips.append(bool(len(set(scores > 0)) > 1))
        spreads.append(float(scores.max() - scores.min()))
    return {
        "order": order,
        "prediction_flip_rate": float(np.mean(flips)),
        "mean_score_range": float(np.mean(spreads)),
    }


# ---------------------------------------------------------------------------
# Our own control: what does the circuit actually encode?
# ---------------------------------------------------------------------------

TRIVIAL_NAMES = (
    "heavy_atoms", "bonds", "heteroatoms", "rings", "aromatic_atoms",
    "sum_electronegativity", "mean_electronegativity", "formal_charge",
)


def trivial_descriptors(smiles: str) -> np.ndarray:
    """Eight counts a first-year student could compute by hand.

    Deliberately crude: no fingerprint, no learned feature, nothing the circuit
    could not also see. If this matches the quantum arm, the circuit's score is
    not evidence of structural expressivity.
    """
    mol = parse(smiles)
    heavy = heavy_atom_indices(mol)
    chis = [electronegativity(mol.GetAtomWithIdx(i).GetSymbol()) for i in heavy]
    return np.asarray([
        len(heavy),
        sum(1 for b in mol.GetBonds()
            if b.GetBeginAtom().GetAtomicNum() > 1
            and b.GetEndAtom().GetAtomicNum() > 1),
        sum(1 for i in heavy if mol.GetAtomWithIdx(i).GetAtomicNum() != 6),
        mol.GetRingInfo().NumRings(),
        sum(1 for i in heavy if mol.GetAtomWithIdx(i).GetIsAromatic()),
        float(np.sum(chis)),
        float(np.mean(chis)) if chis else 0.0,
        Chem.GetFormalCharge(mol),
    ], dtype=float)


# ---------------------------------------------------------------------------
# Reviewer 1: real classical baselines
# ---------------------------------------------------------------------------

def ecfp(smiles: str, bits: int = 2048, radius: int = 3) -> np.ndarray:
    """Full-size extended-connectivity fingerprint, as the reviewer asked."""
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=bits
    )
    array = np.zeros((bits,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(generator.GetFingerprint(parse(smiles)), array)
    return array


def maccs(smiles: str) -> np.ndarray:
    array = np.zeros((167,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(parse(smiles)), array)
    return array


RDKIT_DESCRIPTORS = (
    "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "RingCount", "FractionCSP3", "HeavyAtomCount",
    "NumAromaticRings", "BertzCT", "LabuteASA",
)


def rdkit_descriptors(smiles: str) -> np.ndarray:
    mol = parse(smiles)
    table = dict(Descriptors.descList)
    return np.asarray([float(table[name](mol)) for name in RDKIT_DESCRIPTORS])


# ---------------------------------------------------------------------------
# Evaluation shared by every arm below
# ---------------------------------------------------------------------------

def _out_of_fold(X, y, groups, seed, model):
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                                    random_state=seed)
    scores = np.zeros(len(y))
    for train_idx, test_idx in splitter.split(np.zeros(len(y)), y, groups):
        if model == "svm":
            estimator = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=SVM_C))
            estimator.fit(X[train_idx], y[train_idx])
            scores[test_idx] = estimator.decision_function(X[test_idx])
        else:
            estimator = RandomForestClassifier(n_estimators=500, random_state=0,
                                               n_jobs=-1)
            estimator.fit(X[train_idx], y[train_idx])
            scores[test_idx] = estimator.predict_proba(X[test_idx])[:, 1]
    return scores


def _auc_over_seeds(X, y, groups, model="svm"):
    per_seed = [
        float(roc_auc_score(y, _out_of_fold(X, y, groups, seed, model)))
        for seed in FOLD_SEEDS
    ]
    return float(np.mean(per_seed)), float(np.std(per_seed)), per_seed


def _size_split(X, y, groups, heavy, model="svm"):
    """Reviewer 2: score set A (<=12 heavy atoms) and set B (>12) separately.

    Both sets are scored from the *same* out-of-fold predictions, so the model
    is identical and only the evaluation subset changes.
    """
    small = heavy <= 12
    out = {}
    for name, mask in (("A_le12", small), ("B_gt12", ~small)):
        per_seed = []
        for seed in FOLD_SEEDS:
            scores = _out_of_fold(X, y, groups, seed, model)
            if len(np.unique(y[mask])) < 2:
                continue
            per_seed.append(float(roc_auc_score(y[mask], scores[mask])))
        out[name] = (float(np.mean(per_seed)), float(np.std(per_seed)),
                     int(mask.sum()))
    return out


def run(outdir: Path = PAPER_DIR) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    smiles = list(frame["canonical_smiles"])
    heavy = np.asarray([
        len(heavy_atom_indices(parse(s))) for s in smiles
    ])
    print(f"{len(frame)} molecules; {int((heavy <= 12).sum())} with <=12 heavy "
          f"atoms, {int((heavy > 12).sum())} larger", flush=True)

    # --- Reviewer 3 -------------------------------------------------------
    print("\n[R3] permutation invariance", flush=True)
    orders = ("source", "canonical", "connected_importance", "scaffold_core")
    inv = invariance(frame, orders)
    print(inv.to_string(index=False, float_format=lambda v: f"{v:.5f}"),
          flush=True)
    inv.to_csv(outdir / "invariance.csv", index=False)

    print("\n[R3] prediction stability under re-writing", flush=True)
    stability = pd.DataFrame([
        prediction_stability(frame, y, groups, order)
        for order in ("source", "canonical", "connected_importance")
    ])
    print(stability.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
          flush=True)
    stability.to_csv(outdir / "prediction_stability.csv", index=False)

    # --- Feature sets for the remaining questions -------------------------
    print("\nbuilding feature sets...", flush=True)
    feature_sets: dict[str, tuple[np.ndarray, str, str]] = {
        "quantum canonical": (
            build_features(frame, Arm("canonical", "canonical",
                                      strip_salts=True, tail_mode="global")),
            "svm", "QUANTUM"),
        "quantum CBE": (
            build_features(frame, Arm("cbe", "connected_importance",
                                      strip_salts=True, tail_mode="global")),
            "svm", "QUANTUM"),
        "8 trivial counts, SVM": (
            np.asarray([trivial_descriptors(s) for s in smiles]), "svm",
            "TRIVIAL"),
        "8 trivial counts, RF": (
            np.asarray([trivial_descriptors(s) for s in smiles]), "rf",
            "TRIVIAL"),
        "ECFP 2048 r3, RF": (
            np.asarray([ecfp(s) for s in smiles]), "rf", "CLASSICAL"),
        "MACCS 167, RF": (
            np.asarray([maccs(s) for s in smiles]), "rf", "CLASSICAL"),
        "RDKit descriptors, RF": (
            np.asarray([rdkit_descriptors(s) for s in smiles]), "rf",
            "CLASSICAL"),
    }

    print("\n[R1 + control] baselines and the trivial-descriptor check",
          flush=True)
    rows, splits = [], []
    for name, (X, model, family) in feature_sets.items():
        mean, sd, per_seed = _auc_over_seeds(X, y, groups, model)
        rows.append({"arm": name, "family": family, "model": model,
                     "auc_mean": mean, "auc_sd": sd})
        print(f"  {name:26s} AUC={mean:.4f} ± {sd:.4f}", flush=True)
        sizes = _size_split(X, y, groups, heavy, model)
        splits.append({
            "arm": name, "family": family,
            "auc_A_le12": sizes["A_le12"][0], "sd_A": sizes["A_le12"][1],
            "n_A": sizes["A_le12"][2],
            "auc_B_gt12": sizes["B_gt12"][0], "sd_B": sizes["B_gt12"][1],
            "n_B": sizes["B_gt12"][2],
            "delta_B_minus_A": sizes["B_gt12"][0] - sizes["A_le12"][0],
        })

    baselines = pd.DataFrame(rows)
    baselines.to_csv(outdir / "baselines.csv", index=False)

    print("\n[R2] size split: A (<=12 heavy atoms) vs B (>12)", flush=True)
    size_table = pd.DataFrame(splits)
    print(size_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
          flush=True)
    size_table.to_csv(outdir / "size_split.csv", index=False)

    (outdir / "reviewer_settings.json").write_text(json.dumps({
        "renumberings_per_molecule": RENUMBERINGS,
        "invariance_sample": INVARIANCE_SAMPLE,
        "fold_seeds": list(FOLD_SEEDS),
        "size_split_threshold_heavy_atoms": 12,
        "ecfp": {"bits": 2048, "radius": 3},
        "trivial_descriptors": list(TRIVIAL_NAMES),
    }, indent=2) + "\n")


# ---------------------------------------------------------------------------
# Where does the signal actually live?
# ---------------------------------------------------------------------------

import itertools

QUBIT_PAIR_LIST = list(itertools.combinations(range(12), 2))
TAIL_QUBITS = {10, 11}

SIZE_BANDS = (
    ("<=10 (no tail)", 0, 10),
    ("11-12", 11, 12),
    ("13-20", 13, 20),
    ("21-30", 21, 30),
    (">30", 31, 10_000),
)


def feature_masks() -> dict[str, list[int]]:
    """Split the 78-vector into the structural backbone and the summary qubits.

    Layout is twelve single-qubit moments followed by the 66 pairwise moments,
    in ``itertools.combinations`` order.
    """
    singles_backbone = [i for i in range(12) if i not in TAIL_QUBITS]
    singles_tail = [i for i in range(12) if i in TAIL_QUBITS]
    pairs_backbone = [
        12 + k for k, (a, b) in enumerate(QUBIT_PAIR_LIST)
        if a not in TAIL_QUBITS and b not in TAIL_QUBITS
    ]
    pairs_tail = [
        12 + k for k, (a, b) in enumerate(QUBIT_PAIR_LIST)
        if a in TAIL_QUBITS or b in TAIL_QUBITS
    ]
    return {
        "full 10+2": singles_backbone + singles_tail + pairs_backbone + pairs_tail,
        "backbone only (10 qubits)": singles_backbone + pairs_backbone,
        "summary qubits only (2 qubits)": singles_tail + pairs_tail,
    }


def qubit_ablation(frame, y, groups, heavy) -> pd.DataFrame:
    """Does the structure-preserving backbone add anything over the "+2" tail?"""
    rows = []
    for label, order in (("canonical", "canonical"), ("CBE", "connected_importance")):
        X = build_features(frame, Arm("a", order, strip_salts=True,
                                      tail_mode="global"))
        for name, idx in feature_masks().items():
            mean, sd, _ = _auc_over_seeds(X[:, idx], y, groups, "svm")
            rows.append({"order": label, "block": name, "n_features": len(idx),
                         "auc_mean": mean, "auc_sd": sd})
            print(f"  {label:9s} {name:32s} {len(idx):3d} feat  "
                  f"AUC={mean:.4f} ± {sd:.4f}", flush=True)
    return pd.DataFrame(rows)


def size_bands(frame, y, groups, heavy) -> pd.DataFrame:
    """AUC by molecular size, for the quantum map and a classical reference.

    The encoding is *exact* in the first band: every heavy atom has its own
    qubit and nothing is truncated. If the map preserved structure, that is
    where it should be strongest.
    """
    arms = {
        "quantum canonical": (
            build_features(frame, Arm("c", "canonical", strip_salts=True,
                                      tail_mode="global")), "svm"),
        "quantum CBE": (
            build_features(frame, Arm("b", "connected_importance",
                                      strip_salts=True, tail_mode="global")),
            "svm"),
        "MACCS 167, RF": (
            np.asarray([maccs(s) for s in frame["canonical_smiles"]]), "rf"),
    }
    oof = {name: [_out_of_fold(X, y, groups, seed, model) for seed in FOLD_SEEDS]
           for name, (X, model) in arms.items()}
    rows = []
    for label, low, high in SIZE_BANDS:
        mask = (heavy >= low) & (heavy <= high)
        if mask.sum() == 0 or len(np.unique(y[mask])) < 2:
            continue
        row = {"band": label, "n": int(mask.sum()),
               "n_positive": int(y[mask].sum()),
               "n_negative": int((1 - y[mask]).sum()),
               "median_heavy": float(np.median(heavy[mask]))}
        for name, score_list in oof.items():
            per_seed = [roc_auc_score(y[mask], s[mask]) for s in score_list]
            row[name] = float(np.mean(per_seed))
        rows.append(row)
    return pd.DataFrame(rows)


def run_mechanism(outdir: Path = PAPER_DIR) -> None:
    """The second half of the reviewer response: where the signal lives."""
    outdir.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    heavy = np.asarray([
        len(heavy_atom_indices(parse(s))) for s in frame["canonical_smiles"]
    ])

    print("\n[mechanism] backbone vs summary qubits", flush=True)
    ablation = qubit_ablation(frame, y, groups, heavy)
    ablation.to_csv(outdir / "qubit_ablation.csv", index=False)

    print("\n[R2] AUC by molecular size", flush=True)
    bands = size_bands(frame, y, groups, heavy)
    print(bands.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
          flush=True)
    bands.to_csv(outdir / "size_bands.csv", index=False)
