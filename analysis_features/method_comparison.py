"""Do the two atom-to-qubit rules classify differently?

    python -m analysis_features method-comparison

The question is narrow: PSE (each qubit a chemical role) against the published
10+2 map (atoms in the order the SMILES string lists them). Same molecules,
same scaffold-grouped folds, same SVM (C = 10), same 78-moment readout. The
only thing that changes is which atom goes on which qubit.

Two baselines, because the original is two different things:

    canonical   the original rule applied to canonical SMILES. Atom order is a
                function of the molecule, so a score here is about chemistry.
    source      the original rule applied to the SMILES exactly as deposited.
                The paper reports it as a leak (the row index alone separates
                the classes), so a score here partly measures the file.

Comparing against ``canonical`` is the defensible claim. Comparing against
``source`` is reported because leaving it out would be a choice of baseline.

Tests, both paired, neither assuming normality
----------------------------------------------
McNemar, exact. The molecules are the students and the two methods are two
exams. Only students who pass one and fail the other carry information: if PSE
is right where the original is wrong as often as the reverse, there is no
difference. It tests the error rate at the SVM's own threshold. Accuracy is a
weak metric on a 76 % majority class, so it is never reported alone.

Paired bootstrap of the AUC difference, resampling *scaffolds* rather than
molecules. Folds are scaffold-grouped because molecules of one scaffold are
alike; resampling them as if independent understates the variance. The
molecule-level interval is computed beside it so the cost of that assumption is
visible rather than argued.

What this does not do
---------------------
McNemar here treats molecules as independent, so its p-value is somewhat
optimistic for the same reason. The five fold seeds reuse the same molecules, so
their p-values are five looks at one sample and are not combined. Both are
stated beside the numbers, not hidden in a docstring.

Bland-Altman
------------
:func:`bland_altman` is descriptive, not a test: where, and in which direction,
the two methods disagree on a molecule's score. The two SVMs share ``C`` and
the kernel width (the features are standardised and both have 78 columns), so
their decision scores share a scale. They are margins, not calibrated
probabilities, and the figure says so.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from .benchmark import ARMS, Arm, build_features, load_frame, scaffold_groups
from .connected_benchmark import FOLD_SEEDS
from .paper_experiments import PAPER_DIR
from .pharmacophore_embedding import pharmacophore_embed
from .reviewer_response import _out_of_fold

N_BOOT = 5000
PRIMARY_SEED = FOLD_SEEDS[0]
LIMITS_OF_AGREEMENT = 1.96

# Published values, so a run that has drifted says so instead of continuing.
PUBLISHED_AUC = {"PSE": 0.8453, "canonical": 0.8009, "source": 0.8893}
TOLERANCE = 5e-4

BASELINES = {
    "canonical": "original, canonical order",
    "source": "original, deposited order (leak)",
}


# ---------------------------------------------------------------------------
# The two tests
# ---------------------------------------------------------------------------

def mcnemar_exact(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> dict:
    """Exact McNemar for two classifiers scored on the same molecules.

    ``score_*`` are SVM decision values; a molecule is called positive above 0,
    which is exactly what ``SVC.predict`` does. ``a`` is the method under test.
    """
    right_a = (score_a > 0).astype(int) == y
    right_b = (score_b > 0).astype(int) == y
    only_a = int((right_a & ~right_b).sum())
    only_b = int((~right_a & right_b).sum())
    discordant = only_a + only_b
    p = float(binomtest(only_a, discordant, 0.5).pvalue) if discordant else 1.0
    return {
        "only_a": only_a,
        "only_b": only_b,
        "discordant": discordant,
        "p": p,
        "accuracy_a": float(right_a.mean()),
        "accuracy_b": float(right_b.mean()),
    }


def paired_auc_bootstrap(
    y: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    units: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict:
    """AUC(a) - AUC(b), resampling whole ``units`` with replacement.

    ``units`` is a label per molecule: its scaffold for the cluster bootstrap,
    ``np.arange(len(y))`` for the plain molecule-level one. Every resample keeps
    the pairing, so a and b are always scored on the same molecules.
    """
    _, inverse = np.unique(units, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)]

    deltas = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), size=len(members))
        idx = np.concatenate([members[k] for k in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(roc_auc_score(y[idx], score_a[idx])
                      - roc_auc_score(y[idx], score_b[idx]))

    deltas = np.asarray(deltas)
    low, high = np.percentile(deltas, [2.5, 97.5])
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return {
        "delta": float(roc_auc_score(y, score_a) - roc_auc_score(y, score_b)),
        "ci_low": float(low),
        "ci_high": float(high),
        "p": float(min(p, 1.0)),
        "resamples": int(len(deltas)),
    }


def bland_altman(score_a: np.ndarray, score_b: np.ndarray) -> dict:
    """Mean and difference per molecule, plus the bias and its 95 % limits."""
    difference = score_a - score_b
    bias = float(difference.mean())
    spread = LIMITS_OF_AGREEMENT * float(difference.std(ddof=1))
    return {
        "mean": (score_a + score_b) / 2.0,
        "difference": difference,
        "bias": bias,
        "lower": bias - spread,
        "upper": bias + spread,
    }


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

def _features(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    smiles = list(frame["canonical_smiles"])
    return {
        "PSE": np.asarray([pharmacophore_embed(s).features for s in smiles]),
        "canonical": build_features(frame, Arm("canonical", "canonical")),
        "source": build_features(frame, next(a for a in ARMS if a.name == "source")),
    }


def run(outdir: Path = PAPER_DIR) -> dict[str, pd.DataFrame]:
    outdir.mkdir(parents=True, exist_ok=True)

    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    print(f"{len(y)} molecules, {len(set(groups))} scaffolds, "
          f"{len(FOLD_SEEDS)} fold seeds", flush=True)

    features = _features(frame)
    scores = {name: {seed: _out_of_fold(X, y, groups, seed, "svm")
                     for seed in FOLD_SEEDS}
              for name, X in features.items()}

    # Gate: if these three do not reproduce the paper, nothing below is the
    # paper's comparison, so say so before printing a p-value.
    print("\nreproduction check (mean AUC over fold seeds)")
    for name, per_seed in scores.items():
        auc = float(np.mean([roc_auc_score(y, s) for s in per_seed.values()]))
        flag = "ok" if abs(auc - PUBLISHED_AUC[name]) <= TOLERANCE else "MISMATCH"
        print(f"  {name:10s} {auc:.4f}   paper {PUBLISHED_AUC[name]:.4f}   {flag}")

    mcnemar_rows = []
    for baseline in BASELINES:
        for seed in FOLD_SEEDS:
            result = mcnemar_exact(y, scores["PSE"][seed], scores[baseline][seed])
            mcnemar_rows.append({
                "baseline": baseline, "fold_seed": seed,
                "pse_only_right": result["only_a"],
                "baseline_only_right": result["only_b"],
                "discordant": result["discordant"],
                "p": result["p"],
                "accuracy_pse": result["accuracy_a"],
                "accuracy_baseline": result["accuracy_b"],
                "auc_pse": roc_auc_score(y, scores["PSE"][seed]),
                "auc_baseline": roc_auc_score(y, scores[baseline][seed]),
            })
    mcnemar = pd.DataFrame(mcnemar_rows)

    rng = np.random.default_rng(0)
    auc_rows = []
    for baseline in BASELINES:
        for unit, units in (("scaffold", groups), ("molecule", np.arange(len(y)))):
            result = paired_auc_bootstrap(
                y, scores["PSE"][PRIMARY_SEED], scores[baseline][PRIMARY_SEED],
                units, rng)
            auc_rows.append({"baseline": baseline, "resampled_unit": unit,
                             "fold_seed": PRIMARY_SEED, **result})
    auc = pd.DataFrame(auc_rows)

    detail = pd.DataFrame({
        "mol_id": frame["mol_id"], "label": y,
        **{name: scores[name][PRIMARY_SEED] for name in features},
    })

    mcnemar.to_csv(outdir / "method_comparison_mcnemar.csv", index=False)
    auc.to_csv(outdir / "method_comparison_auc.csv", index=False)
    detail.to_csv(outdir / "method_comparison_scores.csv", index=False)

    for baseline, label in BASELINES.items():
        sub = mcnemar[mcnemar["baseline"] == baseline]
        row = sub[sub["fold_seed"] == PRIMARY_SEED].iloc[0]
        print(f"\nPSE against the {label}")
        print(f"  McNemar (seed {PRIMARY_SEED}): PSE alone right on "
              f"{int(row['pse_only_right'])}, the original alone on "
              f"{int(row['baseline_only_right'])}, p = {row['p']:.4f}")
        print(f"  p across the five fold seeds: {sub['p'].min():.4f} to "
              f"{sub['p'].max():.4f}; {int((sub['p'] < 0.05).sum())} of "
              f"{len(sub)} below 0.05 (same molecules each time, not combined)")
        for _, r in auc[auc["baseline"] == baseline].iterrows():
            print(f"  AUC difference, resampling {r['resampled_unit']}s: "
                  f"{r['delta']:+.4f}  95% [{r['ci_low']:+.4f}, "
                  f"{r['ci_high']:+.4f}]  p = {r['p']:.4f}")

    return {"mcnemar": mcnemar, "auc": auc, "scores": detail}
