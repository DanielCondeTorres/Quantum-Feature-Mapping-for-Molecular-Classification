"""Which chemical role is the classifier actually leaning on?

    python -m analysis_features role-importance

The readout is 78 numbers and the classifier is an RBF-SVM, so neither the
feature vector nor the model says in plain terms what decides a call. Group
permutation importance does: fit the model exactly as in the benchmark, then,
in the held-out fold only, shuffle every feature belonging to one qubit across
molecules and see how far the AUC falls. A role the model ignores costs
nothing when it is destroyed.

The groups overlap, because a pairwise moment <Z_a Z_b> belongs to both qubit a
and qubit b. That is a property of the readout, not a flaw in the measurement:
the number for a role is "how much is lost if this qubit's whole contribution
is scrambled", not an additive share of a fixed total.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .benchmark import SVM_C, load_frame, scaffold_groups
from .config import N_BACKBONE, N_QUBITS
from .pharmacophore_embedding import SLOT_NAMES, pharmacophore_embed
from .reviewer_response import FOLD_SEEDS, N_FOLDS

REPEATS = 5
QUBIT_PAIR_LIST = list(itertools.combinations(range(N_QUBITS), 2))


def qubit_groups() -> dict[str, list[int]]:
    """Feature columns belonging to each qubit: its moment plus its pairs."""
    groups: dict[str, list[int]] = {}
    for qubit in range(N_QUBITS):
        columns = [qubit]
        columns += [N_QUBITS + k for k, (a, b) in enumerate(QUBIT_PAIR_LIST)
                    if qubit in (a, b)]
        name = (SLOT_NAMES[qubit] if qubit < N_BACKBONE
                else f"summary q{qubit}")
        groups[name] = columns
    return groups


def group_importance(X, y, groups_vector, seed: int,
                     column_groups: dict[str, list[int]]) -> dict[str, float]:
    """AUC lost when each group is scrambled inside the held-out fold."""
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                                    random_state=seed)
    baseline = np.zeros(len(y))
    shuffled = {name: np.zeros((REPEATS, len(y)))
                for name in column_groups}
    rng = np.random.default_rng(seed)

    for train_idx, test_idx in splitter.split(np.zeros(len(y)), y, groups_vector):
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=SVM_C))
        model.fit(X[train_idx], y[train_idx])
        baseline[test_idx] = model.decision_function(X[test_idx])
        for name, columns in column_groups.items():
            for repeat in range(REPEATS):
                block = X[test_idx].copy()
                block[:, columns] = block[rng.permutation(len(test_idx))][:, columns]
                shuffled[name][repeat, test_idx] = model.decision_function(block)

    base_auc = float(roc_auc_score(y, baseline))
    return {name: base_auc - float(np.mean([
        roc_auc_score(y, shuffled[name][repeat]) for repeat in range(REPEATS)
    ])) for name in column_groups}


def run(outdir=None) -> pd.DataFrame:
    from .paper_experiments import PAPER_DIR

    outdir = PAPER_DIR if outdir is None else outdir
    outdir.mkdir(parents=True, exist_ok=True)

    frame = load_frame()
    y = frame["label"].to_numpy()
    groups_vector = scaffold_groups(frame["canonical_smiles"])
    results = [pharmacophore_embed(s) for s in frame["canonical_smiles"]]
    X = np.asarray([r.features for r in results])

    column_groups = qubit_groups()
    per_seed = [group_importance(X, y, groups_vector, seed, column_groups)
                for seed in FOLD_SEEDS]

    occupancy = {
        SLOT_NAMES[q]: float(np.mean([
            r.slots[q].atom_index is not None for r in results]))
        for q in range(N_BACKBONE)
    }

    rows = []
    for name in column_groups:
        drops = [seed_result[name] for seed_result in per_seed]
        rows.append({
            "role": name,
            "qubit": next(q for q in range(N_QUBITS)
                          if (SLOT_NAMES[q] if q < N_BACKBONE
                              else f"summary q{q}") == name),
            "auc_drop": float(np.mean(drops)),
            "sd": float(np.std(drops)),
            "occupancy": occupancy.get(name, 1.0),
        })
    table = pd.DataFrame(rows).sort_values("auc_drop", ascending=False)
    table.to_csv(outdir / "role_importance.csv", index=False)
    print(table.to_string(index=False), flush=True)
    print(f"\n  wrote {outdir / 'role_importance.csv'}", flush=True)
    return table


ROLE_LABEL = {
    "basic_amine": "q0  basic amine N",
    "hbond_donor": "q1  H-bond donor",
    "hbond_acceptor": "q2  H-bond acceptor",
    "lipophilic": "q3  most lipophilic atom",
    "polar": "q4  most polar atom",
    "aromatic_1": "q5  main aromatic system",
    "aromatic_2": "q6  second aromatic system",
    "halogen": "q7  halogen",
    "acyl_centre": "q8  carbonyl / sulfonyl C",
    "topological_centre": "q9  topological centre",
    "summary q10": "q10  chemical summary of the rest",
    "summary q11": "q11  structural summary of the rest",
}


def figure(outdir=None) -> None:
    """Figure 14 - the AUC each role is worth."""
    import matplotlib.pyplot as plt

    from . import paper_style
    from .paper_figures import _save
    from .paper_experiments import PAPER_DIR

    outdir = PAPER_DIR if outdir is None else outdir
    table = pd.read_csv(outdir / "role_importance.csv")
    table = table.sort_values("auc_drop")
    paper_style.apply()

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    y = np.arange(len(table))
    colors = [paper_style.SERIES["orange"] if row.qubit >= N_BACKBONE
              else paper_style.SERIES["blue"] for row in table.itertuples()]
    ax.barh(y, table["auc_drop"], height=0.62, color=colors,
            xerr=table["sd"], error_kw={"ecolor": paper_style.TEXT_SECONDARY,
                                        "elinewidth": 1.0, "capsize": 2.5},
            zorder=3)

    for yi, row in zip(y, table.itertuples()):
        ax.text(row.auc_drop + row.sd + 0.004, yi, f"{row.auc_drop:.3f}",
                va="center", ha="left", fontsize=8,
                color=paper_style.TEXT_PRIMARY)
        if row.qubit < N_BACKBONE:
            ax.text(0.213, yi, f"role present in {row.occupancy:.0%} "
                    "of molecules",
                    va="center", ha="right", fontsize=7.5,
                    color=paper_style.TEXT_SECONDARY)

    ax.set_yticks(y)
    ax.set_yticklabels([ROLE_LABEL[r] for r in table["role"]], fontsize=8.5,
                       color=paper_style.TEXT_PRIMARY)
    ax.set_xlim(0.0, 0.215)
    ax.set_xticks(np.arange(0.0, 0.141, 0.02))
    ax.set_xlabel("AUC lost when this qubit's features are scrambled")
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=paper_style.SERIES["blue"]),
        plt.Rectangle((0, 0), 1, 1, color=paper_style.SERIES["orange"]),
    ]
    ax.legend(handles, ["chemical-role qubit", "summary qubit"],
              loc="lower right", bbox_to_anchor=(1.0, -0.20), ncol=2)

    ax.set_title("Figure 14  What the classifier leans on, role by role",
                 pad=34, loc="left", fontsize=11.5)
    ax.text(0.0, 1.035,
            "Group permutation importance on the PSE readout, out of fold,\n"
            "five fold seeds x five shuffles. Groups overlap: a pairwise "
            "moment belongs to both of its qubits.",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5,
            color=paper_style.TEXT_SECONDARY)

    _save(fig, outdir, "fig14_role_importance")
