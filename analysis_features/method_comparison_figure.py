"""Figure 19: where PSE and the original map disagree, molecule by molecule.

    python -m analysis_features method-comparison-figure

Bland-Altman plots of the two SVM decision scores. Horizontal axis: the mean of
the two scores for a molecule (how permeable the pair of methods together think
it is). Vertical axis: PSE minus the original (which way, and by how much, they
disagree). The solid line is the average disagreement; the dashed lines are the
95 % limits of agreement.

This is descriptive. The tests are in ``method_comparison.py`` and their result
is printed on each panel so the picture and the p-value cannot drift apart.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from .method_comparison import BASELINES, PRIMARY_SEED, bland_altman
from .paper_experiments import PAPER_DIR
from .paper_figures import _save
from .paper_style import NEUTRAL, SERIES, TEXT_PRIMARY, TEXT_SECONDARY, apply

CLASS_COLOR = {1: SERIES["blue"], 0: SERIES["orange"]}
CLASS_NAME = {1: "permeable", 0: "not permeable"}
TITLE = {
    "canonical": "A  PSE against the original, canonical order",
    "source": "B  PSE against the original, deposited order (leak)",
}


def _panel(ax, scores: pd.DataFrame, baseline: str, test: pd.Series) -> None:
    agreement = bland_altman(scores["PSE"].to_numpy(), scores[baseline].to_numpy())
    mean, difference = agreement["mean"], agreement["difference"]
    label = scores["label"].to_numpy()

    # Minority class last, so the 461 non-permeable points are not buried
    # under 1494 permeable ones.
    for cls in (1, 0):
        pick = label == cls
        ax.scatter(mean[pick], difference[pick], s=9, alpha=0.5, linewidths=0,
                   color=CLASS_COLOR[cls], zorder=2)

    ax.axhline(0.0, color=NEUTRAL, linewidth=1.0, linestyle=":", zorder=1)
    ax.axvline(0.0, color=NEUTRAL, linewidth=1.0, linestyle=":", zorder=1)
    ax.axhline(agreement["bias"], color=TEXT_PRIMARY, linewidth=1.4, zorder=3)
    for edge in ("lower", "upper"):
        ax.axhline(agreement[edge], color=TEXT_SECONDARY, linewidth=1.0,
                   linestyle="--", zorder=3)

    right = ax.get_xlim()[1]
    for value, name in ((agreement["upper"], "+1.96 SD"),
                        (agreement["bias"], "bias"),
                        (agreement["lower"], "−1.96 SD")):
        # A white plate keeps the label legible over the densest cloud.
        ax.text(right, value, f"{name}  {value:+.2f}", fontsize=7.5,
                color=TEXT_PRIMARY, ha="right", va="bottom", zorder=4,
                bbox={"boxstyle": "square,pad=0.15", "facecolor": "#ffffff",
                      "edgecolor": "none", "alpha": 0.9})

    ax.text(0.02, 0.97,
            f"PSE alone right on {int(test['pse_only_right'])}\n"
            f"the original alone on {int(test['baseline_only_right'])}\n"
            f"McNemar p = {test['p']:.4f}",
            transform=ax.transAxes, fontsize=8, color=TEXT_PRIMARY,
            va="top", ha="left",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ffffff",
                  "edgecolor": "#e4e4e4", "linewidth": 0.8})

    ax.set_xlabel("mean of the two SVM scores")
    ax.set_title(TITLE[baseline], loc="left", pad=10)


def figure(outdir: Path | None = None) -> None:
    outdir = PAPER_DIR if outdir is None else outdir
    scores = pd.read_csv(outdir / "method_comparison_scores.csv")
    mcnemar = pd.read_csv(outdir / "method_comparison_mcnemar.csv")

    apply()
    fig, axes = plt.subplots(1, len(BASELINES), figsize=(10.4, 4.6),
                             sharey=True)
    for ax, baseline in zip(axes, BASELINES):
        row = mcnemar[(mcnemar["baseline"] == baseline)
                      & (mcnemar["fold_seed"] == PRIMARY_SEED)].iloc[0]
        _panel(ax, scores, baseline, row)
    axes[0].set_ylabel("PSE score − original score")

    handles = [Line2D([0], [0], marker="o", linestyle="none", markersize=6,
                      color=CLASS_COLOR[c], label=CLASS_NAME[c])
               for c in (1, 0)]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.05))

    fig.suptitle(
        "Where the two atom-to-qubit rules disagree on a molecule's score",
        fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY, y=0.99)
    fig.text(0.5, 0.012,
             f"SVM margins, fold seed {PRIMARY_SEED}; both SVMs share C and kernel "
             "width, so the scores share a scale. Not calibrated probabilities.",
             fontsize=7.5, color=TEXT_SECONDARY, ha="center")
    fig.subplots_adjust(wspace=0.06, top=0.86, bottom=0.25)
    _save(fig, outdir, "fig19_method_comparison")
    print(f"wrote {outdir / 'fig19_method_comparison.png'}", flush=True)
