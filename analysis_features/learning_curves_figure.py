"""Figure 17: learning curves, and the gap that never closes.

Panel A is the curves themselves - AUC on a fixed, scaffold-disjoint test set
against the number of training molecules, on a log axis because the interesting
behaviour is at the small end. Panel B is the same data read as a difference
against the strongest classical baseline, where the crossover would show up as
a curve crossing from above zero to below it.

Colour follows the arm, in the same fixed assignment the rest of the paper uses:
the circuit is blue, the classical control on the circuit's own input is orange.
Every series also carries its own marker shape, so identity never rests on
colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .learning_curves import REFERENCE_ARM, SIZES
from .paper_experiments import PAPER_DIR
from .paper_figures import _save
from .paper_style import SERIES, TEXT_PRIMARY, TEXT_SECONDARY, apply

# Fixed, never cycled. Blue = the published circuit, orange = its own input
# handed over classically, to match Figures 15 and 16.
ARM_STYLE = {
    "PSE circuit, 78 moments + SVM": (SERIES["blue"], "o"),
    "PSE circuit, 78 moments + RF": (SERIES["aqua"], "^"),
    "PSE parameters, 57 raw + RF": (SERIES["orange"], "s"),
    REFERENCE_ARM: (SERIES["green"], "D"),
    "ECFP 2048 bits + RF": (SERIES["yellow"], "v"),
    "8 trivial counts + RF": (SERIES["magenta"], "P"),
}

# Short names for the legend; the long ones do not fit twice.
SHORT = {
    "PSE circuit, 78 moments + SVM": "PSE circuit, 78 moments + SVM",
    "PSE circuit, 78 moments + RF": "PSE circuit, 78 moments + RF",
    "PSE parameters, 57 raw + RF": "PSE's 57 parameters, no circuit + RF",
    REFERENCE_ARM: "MACCS 167 bits + RF",
    "ECFP 2048 bits + RF": "ECFP 2048 bits + RF",
    "8 trivial counts + RF": "8 trivial counts + RF",
}


def _series(table: pd.DataFrame, arm: str) -> pd.DataFrame:
    return (table[table["arm"] == arm]
            .set_index("train_size")
            .reindex(SIZES)
            .reset_index())


def _axis(ax) -> None:
    ax.set_xscale("log")
    # 1200 and 1500 overlap on a log axis, so only a readable subset is ticked;
    # every size in SIZES is still plotted.
    ticks = [size for size in SIZES if size != 1200]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(size) for size in ticks])
    ax.minorticks_off()
    ax.set_xlabel("training molecules")
    ax.grid(axis="both", alpha=0.9)


def _curve_panel(ax, table: pd.DataFrame) -> None:
    for arm, (colour, marker) in ARM_STYLE.items():
        block = _series(table, arm)
        ax.errorbar(
            block["train_size"], block["auc_mean"], yerr=block["auc_sd"],
            color=colour, marker=marker, markersize=6.5, linewidth=2.0,
            elinewidth=0.9, capsize=0, label=SHORT[arm], zorder=3,
            markeredgecolor="white", markeredgewidth=0.8,
        )

    # What the baseline already achieves with fifty molecules. Where a curve
    # crosses this line is how much data that arm needs to catch up.
    target = float(_series(table, REFERENCE_ARM)["auc_mean"].iloc[0])
    ax.axhline(target, color=ARM_STYLE[REFERENCE_ARM][0], linestyle=":",
               linewidth=1.2, zorder=1)
    _axis(ax)
    ax.set_ylabel("AUC on the held-out fold")
    ax.set_title("A  The baseline leads at every size; no curve crosses it",
                 loc="left", color=TEXT_PRIMARY)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=ARM_STYLE[REFERENCE_ARM][0],
                          linestyle=":", linewidth=1.2))
    labels.append(f"what MACCS reaches with 50 molecules ({target:.3f})")
    ax.legend(handles, labels, loc="lower right", handlelength=1.8,
              labelspacing=0.45, borderpad=0.6)


def _delta_panel(ax, table: pd.DataFrame) -> None:
    reference_colour = ARM_STYLE[REFERENCE_ARM][0]
    for arm, (colour, marker) in ARM_STYLE.items():
        if arm == REFERENCE_ARM:
            continue
        block = _series(table, arm)
        ax.plot(block["train_size"], block["delta_vs_maccs"], color=colour,
                marker=marker, markersize=6.5, linewidth=2.0, zorder=3,
                markeredgecolor="white", markeredgewidth=0.8)

    ax.axhline(0.0, color=reference_colour, linestyle="--", linewidth=1.4,
               zorder=2)
    ax.text(SIZES[0] * 0.93, 0.004, SHORT[REFERENCE_ARM], ha="left",
            va="bottom", fontsize=8, color=reference_colour, fontweight="bold")

    _axis(ax)
    ax.set_ylabel("AUC minus the MACCS baseline")
    ax.set_title("B  The PSE gaps are WIDEST at small n, not narrowest",
                 loc="left", color=TEXT_PRIMARY)
    ax.set_ylim(-0.128, 0.018)
    ax.set_yticks(np.arange(-0.12, 0.011, 0.02))


def figure(outdir: Path | None = None) -> None:
    outdir = PAPER_DIR if outdir is None else outdir
    table = pd.read_csv(outdir / "learning_curves.csv")

    apply()
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    _curve_panel(left, table)
    _delta_panel(right, table)

    fig.suptitle(
        "Scarce data does not favour the fixed quantum map: there is no "
        "crossover at any training size\n"
        "Fixed scaffold-disjoint test fold, 5 seeds x 3 draws per point; the "
        "PSE circuit needs ~935 molecules to match MACCS at 50",
        x=0.5, y=0.99, fontsize=10.5, fontweight="bold",
        color=TEXT_PRIMARY, ha="center",
    )
    fig.subplots_adjust(wspace=0.22, top=0.80, bottom=0.12)
    _save(fig, outdir, "fig17_learning_curves")
