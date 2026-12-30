"""Reproduce the paper's AUC numbers from scratch, in one file.

WHY THIS IS SEPARATE FROM pse_standalone.py
-------------------------------------------
`pse_standalone.py` turns a molecule into 78 numbers. That is the encoding,
and it is all the encoding is.

An AUC is not a property of an encoding. It is a property of

    (encoding) x (dataset) x (how you split it) x (classifier)

and three of those four live here, not there. Hand the same 78 features to a
random split instead of a scaffold-grouped one and the number moves by more
than every effect this paper reports, because near-duplicate molecules land on
both sides of the split and the model is scored on compounds it has effectively
already seen. That is the single most common way a molecular benchmark
overstates itself, so the splitting rule is written out explicitly below rather
than left to a default.

WHAT IT REPRODUCES
------------------
By default one arm: the method, scored exactly as published.

    PSE circuit, 78 Pauli moments  + SVM   0.8453 +/- 0.0041

`--arms` adds the other three. The comparison between them is the paper's
central result, and a score on its own cannot stand in for it:

    PSE circuit, 78 Pauli moments  + SVM   0.8453 +/- 0.0041
    PSE circuit, 78 Pauli moments  + RF    0.8802 +/- 0.0042
    PSE 57 gate parameters, NO circuit + RF    0.8949 +/- 0.0037
    MACCS, 167 bits                + RF    0.9122 +/- 0.0010

Read those four lines in order. The circuit's own input, handed straight to a
random forest with the quantum evolution deleted, beats the circuit by 0.054.
And a 1990s substructure key beats everything. That is the finding.

THE PROTOCOL, WHICH IS THE POINT
--------------------------------
  * 1955 curated molecules, 1016 Bemis-Murcko scaffolds.
  * StratifiedGroupKFold, 5 folds, grouped by scaffold, so no scaffold ever
    spans the train/test boundary.
  * Repeated over five fold seeds (42, 7, 13, 2024, 99). Reported uncertainty
    is the standard deviation across those seeds, not across folds.
  * SVM: StandardScaler + SVC(rbf, C=10), scored by decision_function.
    The scaler is fitted INSIDE each training fold, never on the full set.
  * RF: 500 trees, random_state=0, scored by predict_proba.
  * Nothing is tuned on a test fold. There is no hyperparameter search.

USAGE
-----
    pip install numpy rdkit scikit-learn pandas
    python pse_evaluate.py --csv BBBP_clean_full.csv

    python pse_evaluate.py --csv ... --arms pse_svm pse_param_rf   # a subset
    python pse_evaluate.py --csv ... --limit 300                   # quick look

The CSV needs a SMILES column and a 0/1 label column; `--smiles-col` and
`--label-col` override the autodetection. The curated file used in the paper is
`data/processed/BBBP_clean_full.csv` in the project repository.

ROW ORDER CHANGES THE FOLDS
---------------------------
`StratifiedGroupKFold(shuffle=True)` walks the groups in the order it meets
them, so the SAME molecules in a different row order land in different folds
and the AUC moves in the fourth decimal. This is easy to miss, and it is worth
stating plainly: row order is part of the protocol whether you chose it or not.

The published numbers were produced with the rows in the order of the original
MoleculeNet table. `BBBP_clean_full.csv` is sorted by `mol_id`, which is a
content hash, so reading it as it stands gives a slightly different -- equally
valid -- answer:

    57 gate parameters + RF, rows as published     0.8949 +/- 0.0037
    57 gate parameters + RF, rows by mol_id hash   0.8943 +/- 0.0035

Pass `--order-csv data/processed/BBBP_clean_audit.csv` to restore the published
order and reproduce the paper exactly. Without it the script says so rather
than quietly reporting a number that will not match. Neither order is more
correct; the 0.0006 between them is simply how much the fold assignment itself
is worth, and it is smaller than the seed-to-seed spread the paper already
reports.

Expect a few minutes: 1955 state vectors, then 100 model fits.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pse_standalone import pse_embed

# --- the protocol, as constants so it cannot drift silently ----------------
FOLD_SEEDS = (42, 7, 13, 2024, 99)
N_FOLDS = 5
SVM_C = 10.0
RF_TREES = 500
RF_SEED = 0

# Running one arm answers "what does our encoding score". Running it next to
# maccs_rf answers "is that any good", which is a different question and the
# one a reader actually has. See the note printed at the end of a one-arm run.
DEFAULT_ARM = "pse_svm"

EXPECTED = {
    "pse_svm":      ("PSE circuit, 78 moments + SVM",          0.8453, 0.0041),
    "pse_rf":       ("PSE circuit, 78 moments + RF",           0.8802, 0.0042),
    "pse_param_rf": ("PSE 57 gate parameters, no circuit + RF", 0.8949, 0.0037),
    "maccs_rf":     ("MACCS 167 bits + RF",                    0.9122, 0.0010),
}


def scaffold_groups(smiles) -> np.ndarray:
    """Bemis-Murcko scaffold per molecule; acyclic compounds share one group."""
    groups = []
    for value in smiles:
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=value)
        except Exception:
            scaffold = ""
        groups.append(scaffold or "<ACYCLIC>")
    return np.asarray(groups)


def out_of_fold(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                seed: int, model: str) -> np.ndarray:
    """One out-of-fold score per molecule, from models that never saw it --
    nor any molecule sharing its scaffold."""
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                                    random_state=seed)
    scores = np.zeros(len(y))
    for train_idx, test_idx in splitter.split(np.zeros(len(y)), y, groups):
        if model == "svm":
            estimator = make_pipeline(StandardScaler(),
                                      SVC(kernel="rbf", C=SVM_C))
            estimator.fit(X[train_idx], y[train_idx])
            scores[test_idx] = estimator.decision_function(X[test_idx])
        else:
            estimator = RandomForestClassifier(n_estimators=RF_TREES,
                                               random_state=RF_SEED, n_jobs=-1)
            estimator.fit(X[train_idx], y[train_idx])
            scores[test_idx] = estimator.predict_proba(X[test_idx])[:, 1]
    return scores


def auc_over_seeds(X, y, groups, model):
    """Mean and standard deviation of out-of-fold AUC across the fold seeds."""
    values = [roc_auc_score(y, out_of_fold(X, y, groups, seed, model))
              for seed in FOLD_SEEDS]
    return float(np.mean(values)), float(np.std(values)), values


def maccs_matrix(smiles) -> np.ndarray:
    rows = []
    for value in smiles:
        mol = Chem.MolFromSmiles(value)
        rows.append(np.array(rdMolDescriptors.GetMACCSKeysFingerprint(mol),
                             dtype=float))
    return np.vstack(rows)


def encode(smiles) -> tuple[np.ndarray, np.ndarray]:
    """Run PSE over every molecule once: the 78 moments and the 57 parameters."""
    features, parameters = [], []
    started = time.time()
    for position, value in enumerate(smiles, start=1):
        result = pse_embed(value)
        features.append(result.features)
        parameters.append(result.parameters)
        if position % 200 == 0 or position == len(smiles):
            print(f"\r  encoded {position}/{len(smiles)} molecules "
                  f"({time.time() - started:.0f}s)".ljust(60),
                  end="", flush=True)
    print()
    return np.vstack(features), np.vstack(parameters)


def apply_source_order(frame: pd.DataFrame, order_csv: str | None):
    """Restore the published row order, and say whether it worked.

    Returns (frame, ordered). `ordered` is False when the rows are left as
    they came, which is reported alongside the results so a number that cannot
    match the paper is never presented as though it should.
    """
    if order_csv is None:
        return frame, False
    if "mol_id" not in frame.columns:
        raise SystemExit("--order-csv needs a 'mol_id' column in the main CSV")

    audit = pd.read_csv(order_csv)
    missing = {"mol_id", "source_num"} - set(audit.columns)
    if missing:
        raise SystemExit(f"{order_csv} lacks {sorted(missing)}")
    if "excluded_reason" in audit.columns:
        audit = audit[audit["excluded_reason"] == "included"]

    merged = frame.merge(audit[["mol_id", "source_num"]], on="mol_id", how="inner")
    if len(merged) != len(frame):
        raise SystemExit(
            f"--order-csv covers {len(merged)} of {len(frame)} molecules; "
            "the two files do not describe the same dataset")
    if merged["mol_id"].duplicated().any():
        raise SystemExit("--order-csv produced duplicate molecules")

    print(f"  row order restored from {order_csv} (publication order)")
    return merged.sort_values("source_num").reset_index(drop=True), True


def load(path: str, smiles_col: str | None, label_col: str | None,
         limit: int | None, order_csv: str | None):
    frame = pd.read_csv(path)
    frame, ordered = apply_source_order(frame, order_csv)

    if smiles_col is None:
        candidates = [c for c in frame.columns if "smiles" in c.lower()]
        if not candidates:
            raise SystemExit(f"No SMILES column in {path}; pass --smiles-col")
        smiles_col = "canonical_smiles" if "canonical_smiles" in candidates \
            else candidates[0]
    if label_col is None:
        candidates = [c for c in frame.columns
                      if c.lower() in {"label", "p_np", "y", "target", "class"}]
        if not candidates:
            raise SystemExit(f"No label column in {path}; pass --label-col")
        label_col = candidates[0]

    frame = frame[[smiles_col, label_col]].dropna()
    if limit and limit < len(frame):
        # A seeded random sample, not the first N rows: in publication order
        # the head of the table is not a representative subset, and a quick
        # look that is quietly biased is worse than no quick look.
        frame = frame.sample(n=limit, random_state=0).sort_index()
    smiles = frame[smiles_col].astype(str).tolist()
    y = frame[label_col].astype(int).to_numpy()
    if set(np.unique(y)) - {0, 1}:
        raise SystemExit(f"Column {label_col!r} is not 0/1: {np.unique(y)[:5]}")
    print(f"  {smiles_col!r} / {label_col!r}: {len(y)} molecules, "
          f"{int(y.sum())} positive, {int((1 - y).sum())} negative "
          f"({y.mean():.1%} majority class)")
    return smiles, y, ordered


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--csv", required=True, help="curated BBBP CSV")
    parser.add_argument("--smiles-col", default=None)
    parser.add_argument("--label-col", default=None)
    parser.add_argument("--order-csv", default=None,
                        help="CSV with mol_id and source_num (the clean-audit "
                             "file). Restores the publication row order, "
                             "without which the folds -- and the fourth "
                             "decimal -- differ.")
    parser.add_argument("--limit", type=int, default=None,
                        help="use only the first N molecules (a quick look; "
                             "the published numbers need all of them)")
    parser.add_argument("--arms", nargs="+", default=[DEFAULT_ARM],
                        choices=list(EXPECTED),
                        help=f"default: {DEFAULT_ARM}, the method scored "
                             "exactly as published. Add maccs_rf for the "
                             "classical baseline, pse_param_rf for the "
                             "control, or pass all four.")
    args = parser.parse_args(argv)

    RDLogger.DisableLog("rdApp.*")

    print("Reproducing the PSE evaluation")
    print("=" * 74)
    smiles, y, ordered = load(args.csv, args.smiles_col, args.label_col,
                              args.limit, args.order_csv)

    groups = scaffold_groups(smiles)
    print(f"  {len(set(groups))} distinct Murcko scaffolds -> "
          f"no scaffold spans a train/test boundary")

    need_pse = any(a.startswith("pse") for a in args.arms)
    features = parameters = None
    if need_pse:
        print("\nEncoding with PSE")
        features, parameters = encode(smiles)
        print(f"  features {features.shape}, gate parameters {parameters.shape}")

    data = {
        "pse_svm":      (lambda: features,   "svm"),
        "pse_rf":       (lambda: features,   "rf"),
        "pse_param_rf": (lambda: parameters, "rf"),
        "maccs_rf":     (lambda: maccs_matrix(smiles), "rf"),
    }

    print(f"\nScoring: {N_FOLDS}-fold scaffold-grouped CV x "
          f"{len(FOLD_SEEDS)} fold seeds {FOLD_SEEDS}")
    print("-" * 74)
    print(f"{'arm':<42}{'AUC':>16}{'paper':>9}")
    print("-" * 74)

    results = {}
    for arm in args.arms:
        matrix, model = data[arm]
        X = matrix()
        mean, sd, _ = auc_over_seeds(X, y, groups, model)
        results[arm] = (mean, sd)
        label, expected_mean, expected_sd = EXPECTED[arm]
        if args.limit or not ordered:
            # Without the publication row order the folds differ, so a
            # mismatch in the fourth decimal is expected and comparing would
            # be misleading.
            verdict = "--"
        else:
            verdict = "ok" if abs(mean - expected_mean) <= 2 * expected_sd \
                else "DIFFERS"
        print(f"{label:<42}{mean:>8.4f} +/-{sd:<5.4f}{expected_mean:>9.4f}  {verdict}")

    print("-" * 74)

    if {"pse_svm", "pse_param_rf"} <= set(results):
        circuit = results["pse_svm"][0]
        control = results["pse_param_rf"][0]
        print(f"\nControl 3: the circuit against its own input")
        print(f"  circuit, 78 Pauli moments               {circuit:.4f}")
        print(f"  its own 57 gate parameters, no circuit  {control:.4f}")
        print(f"  difference of means                     {control - circuit:+.4f} AUC")
        print("  The paper reports +0.054 for this gap, which is the PAIRED")
        print("  bootstrap over molecules on one shared fold seed, not the")
        print("  difference of the two seed-averaged means printed here. The")
        print("  two estimate the same quantity and are not interchangeable;")
        print("  the paired version is the one with a confidence interval.")

    if len(args.arms) == 1:
        other = "maccs_rf" if args.arms[0] != "maccs_rf" else DEFAULT_ARM
        print(f"\nOne arm on its own does not say whether {mean:.4f} is good. "
              f"For the comparison:\n      --arms {args.arms[0]} {other}"
              "          (or pass all four)")

    if args.limit:
        print(f"\nNOTE: --limit {args.limit} was used, so these are NOT the "
              "published numbers.\n      Drop --limit to reproduce them.")
    elif not ordered:
        print("\nNOTE: rows were used in the order they appear in the CSV, "
              "which is not the\n      publication order, so the folds differ "
              "and these numbers will not match\n      the paper exactly. The "
              "gap is about 0.0006, well under the seed-to-seed\n      spread. "
              "Pass --order-csv <clean-audit CSV> to reproduce exactly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
