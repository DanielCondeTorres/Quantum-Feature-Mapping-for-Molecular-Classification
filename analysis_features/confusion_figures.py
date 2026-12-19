"""Figures 12 and 13: what each model actually calls, not just how it ranks.

    python -m analysis_features confusion-figures

Figure 12 is the grid of confusion matrices. Figure 13 is the metric that the
grid makes visible: sensitivity against specificity, arm by arm, at the
operating point where the minority class is given a fair chance.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import paper_style
from .paper_figures import _save
from .paper_experiments import PAPER_DIR

# Sequential ramp: one hue, light to dark. A confusion matrix encodes magnitude,
# so it takes a sequential scale, never a categorical one and never a rainbow.
RATE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "bbb_blue", ["#f2f7fd", "#9dc4f0", "#257de0", "#14406f"])

# The four arms worth putting side by side: the floor, the published encoding,
# the chemical-role encoding, and the strongest classical reference.
GRID_ARMS = (
    "always predict BBB+",
    "10+2 canonical order",
    "PSE (chemical roles)",
    "MACCS 167 + RF",
)

THRESHOLD_TITLE = {
    "native": "Native threshold (as deployed)",
    "balanced": "Balanced threshold (Youden's J)",
}

CLASS_SHORT = ("BBB−", "BBB+")


def _matrix_panel(ax, row: pd.Series, title: str | None, show_ylabels: bool,
                  show_xlabels: bool) -> None:
    counts = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
    rates = counts / counts.sum(axis=1, keepdims=True)

    ax.imshow(rates, cmap=RATE_CMAP, vmin=0.0, vmax=1.0, aspect="equal")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(2):
        for j in range(2):
            rate = rates[i, j]
            ink = "#ffffff" if rate > 0.55 else paper_style.TEXT_PRIMARY
            ax.text(j, i - 0.13, f"{counts[i, j]:.0f}", ha="center",
                    va="center", color=ink, fontsize=13, fontweight="bold")
            ax.text(j, i + 0.22, f"{rate:.0%} of row", ha="center",
                    va="center", color=ink, fontsize=7.5)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_SHORT if show_xlabels else ["", ""])
    ax.set_yticklabels(CLASS_SHORT if show_ylabels else ["", ""])
    ax.tick_params(length=0, labelsize=8.5)
    if show_xlabels:
        ax.set_xlabel("predicted", fontsize=8.5,
                      color=paper_style.TEXT_SECONDARY)
    if show_ylabels:
        ax.set_ylabel("true", fontsize=8.5, color=paper_style.TEXT_SECONDARY)
    if title is not None:
        ax.set_title(title, pad=9, fontsize=9.5)

    # The axes box shrinks to a square under aspect="equal", so the metric
    # line is parked just below it: lower when the tick labels take the room.
    ax.text(0.5, -0.46 if show_xlabels else -0.16,
            f"sens {row['sensitivity']:.2f}   spec {row['specificity']:.2f}   "
            f"MCC {row['mcc']:.2f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=8,
            color=paper_style.TEXT_PRIMARY)


def figure_confusion_grid(table: pd.DataFrame, outdir: Path) -> None:
    """Figure 12 - the same four models, at two operating points."""
    paper_style.apply()
    fig, axes = plt.subplots(2, len(GRID_ARMS), figsize=(11.2, 6.2))

    for r, rule in enumerate(("native", "balanced")):
        for c, arm in enumerate(GRID_ARMS):
            row = table[(table["arm"] == arm)
                        & (table["threshold"] == rule)].iloc[0]
            _matrix_panel(
                axes[r, c], row,
                title=arm if r == 0 else None,
                show_ylabels=(c == 0),
                show_xlabels=(r == 1),
            )
        axes[r, 0].text(
            -0.62, 0.5, THRESHOLD_TITLE[rule], transform=axes[r, 0].transAxes,
            rotation=90, ha="center", va="center", fontsize=9.5,
            fontweight="bold", color=paper_style.TEXT_PRIMARY)

    fig.suptitle(
        "Figure 12  What each model actually calls, out of fold",
        x=0.065, y=0.975, ha="left", fontsize=12, fontweight="bold",
        color=paper_style.TEXT_PRIMARY)
    fig.text(
        0.065, 0.925,
        "1955 molecules, 76.4 % of them BBB+. Cells are counts averaged over "
        "five scaffold-grouped 5-fold splits; shading is the row rate.\n"
        "Top row: every model inherits the majority class and misses most "
        "BBB− molecules. Bottom row: at a fair operating point the "
        "encodings separate.",
        ha="left", va="top", fontsize=8.5, color=paper_style.TEXT_SECONDARY)

    axes[1, 0].text(0.5, -0.63, "(no threshold to tune)",
                    transform=axes[1, 0].transAxes, ha="center", va="top",
                    fontsize=7.5, color=paper_style.TEXT_SECONDARY)

    fig.subplots_adjust(top=0.80, bottom=0.11, hspace=0.26, wspace=0.30)
    _save(fig, outdir, "fig12_confusion")


def figure_operating_point(table: pd.DataFrame, outdir: Path) -> None:
    """Figure 13 - sensitivity against specificity, arm by arm."""
    paper_style.apply()
    balanced = table[table["threshold"] == "balanced"].copy()
    balanced = balanced.sort_values("mcc")
    arms = list(balanced["arm"])

    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    y = np.arange(len(arms))
    height = 0.36
    series = (
        ("sensitivity", "BBB+ found (sensitivity)", paper_style.SERIES["blue"]),
        ("specificity", "BBB− found (specificity)",
         paper_style.SERIES["orange"]),
    )
    for k, (column, label, color) in enumerate(series):
        offset = (0.5 - k) * (height + 0.02)
        values = balanced[column].to_numpy()
        ax.barh(y + offset, values, height=height, color=color, label=label,
                zorder=3)
        for yi, value in zip(y + offset, values):
            # A bar of length zero draws nothing, which reads as a broken
            # panel rather than as the result it is.
            if value == 0.0:
                ax.plot([0.0], [yi], marker="|", markersize=9, color=color,
                        markeredgewidth=2.5, zorder=4)
            ax.text(value + 0.012, yi, f"{value:.2f}", va="center",
                    ha="left", fontsize=8, color=paper_style.TEXT_PRIMARY)

    ax.set_yticks(y)
    ax.set_yticklabels(arms, fontsize=8.5, color=paper_style.TEXT_PRIMARY)
    ax.set_xlim(0.0, 1.30)
    ax.set_xticks(np.arange(0.0, 1.01, 0.2))
    ax.set_xlabel("fraction of that class identified correctly")
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, -0.17), ncol=2)

    for yi, mcc in zip(y, balanced["mcc"]):
        ax.text(1.285, yi, f"MCC {mcc:.2f}", va="center", ha="right",
                fontsize=8, color=paper_style.TEXT_SECONDARY)

    ax.set_title(
        "Figure 13  At a fair operating point, sensitivity and specificity "
        "by arm", pad=28, loc="left", fontsize=11.5)
    ax.text(0.0, 1.045,
            "Youden's J on the out-of-fold scores; rows ordered by Matthews "
            "correlation. A model that always answers BBB+ sits at "
            "specificity 0.",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5,
            color=paper_style.TEXT_SECONDARY)

    _save(fig, outdir, "fig13_operating_point")


def run(outdir: Path | None = None) -> None:
    outdir = PAPER_DIR if outdir is None else outdir
    table = pd.read_csv(outdir / "confusion.csv")
    figure_confusion_grid(table, outdir)
    figure_operating_point(table, outdir)
