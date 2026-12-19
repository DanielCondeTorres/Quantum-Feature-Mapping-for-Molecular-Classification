"""Figure 15: the classical control on PSE's own 57 gate parameters.

    python -m analysis_features pse-control-figure

Two panels sharing one row of arms. Left: out-of-fold AUC. Right: the paired
bootstrap difference against the published quantum arm, with its 95 % interval.
A bar whose interval clears zero on the right says the circuit is losing to its
own input.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .paper_experiments import PAPER_DIR
from .paper_figures import _save
from .paper_style import NEUTRAL, SERIES, TEXT_PRIMARY, TEXT_SECONDARY, apply
from .pse_control import REFERENCE_ARM

# Chance and the strongest classical fingerprint in the study, for context.
CHANCE = 0.5
MACCS_RF = 0.9122

# Three families, three validated slots in fixed order. Never cycled.
FAMILY = {
    "PSE circuit, 78 moments + SVM": "with the circuit",
    "PSE circuit, 78 moments + RF": "with the circuit",
    "PSE parameters, 57 raw + SVM": "same input, no circuit",
    "PSE parameters, 57 raw + RF": "same input, no circuit",
    "role angles + tails, 12 + RF": "part of the input",
    "role angles only, 10 + RF": "part of the input",
    "role distances only, 45 + RF": "part of the input",
    "role occupancy only, 10 bits + RF": "part of the input",
    "aggregate tails only, 2 + RF": "part of the input",
}
FAMILY_COLOR = {
    "with the circuit": SERIES["blue"],
    "same input, no circuit": SERIES["orange"],
    "part of the input": SERIES["aqua"],
}
FAMILY_ORDER = ("with the circuit", "same input, no circuit", "part of the input")

# Shorter labels for the axis; the long names stay in the CSV.
LABEL = {
    "PSE circuit, 78 moments + SVM":
        "circuit, 78 Pauli moments + SVM\n(the published protocol)",
    "PSE circuit, 78 moments + RF": "circuit, 78 Pauli moments + RF",
    "PSE parameters, 57 raw + SVM": "the 57 gate angles + SVM",
    "PSE parameters, 57 raw + RF": "the 57 gate angles + RF",
    "role angles + tails, 12 + RF": "10 role angles + 2 aggregates",
    "role angles only, 10 + RF": "10 role angles alone",
    "role distances only, 45 + RF": "45 role–role distances alone",
    "role occupancy only, 10 bits + RF": "10 occupancy bits alone",
    "aggregate tails only, 2 + RF": "2 aggregates alone",
}


def _rows(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table["family"] = table["arm"].map(FAMILY)
    table["label"] = table["arm"].map(LABEL)
    table["order"] = table["family"].map(FAMILY_ORDER.index)
    # Families grouped, and inside a family the strongest arm on top.
    table = table.sort_values(["order", "auc_mean"], ascending=[False, True])
    return table.reset_index(drop=True)


def _auc_panel(ax, table: pd.DataFrame) -> None:
    y = np.arange(len(table))
    colors = [FAMILY_COLOR[f] for f in table["family"]]
    ax.barh(y, table["auc_mean"], xerr=table["auc_sd"], height=0.62,
            color=colors, error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1.0,
                                    "capsize": 2.5})
    for index, row in table.iterrows():
        weight = "bold" if row["arm"] == REFERENCE_ARM else "normal"
        ax.text(row["auc_mean"] + row["auc_sd"] + 0.009, index,
                f"{row['auc_mean']:.4f}", va="center", fontsize=8,
                color=TEXT_PRIMARY, fontweight=weight)

    ax.axvline(CHANCE, color=NEUTRAL, linewidth=1.0, linestyle=":", zorder=1)
    ax.text(CHANCE + 0.004, len(table) - 0.35, "chance", fontsize=7.5,
            color=TEXT_SECONDARY, va="center")
    ax.axvline(MACCS_RF, color=TEXT_SECONDARY, linewidth=1.0,
               linestyle="--", zorder=1)
    ax.text(MACCS_RF - 0.006, -0.72, f"MACCS 167 + RF  {MACCS_RF:.4f}",
            fontsize=7.5, color=TEXT_SECONDARY, va="center", ha="right")

    ax.set_yticks(y)
    ax.set_yticklabels(table["label"], fontsize=8, color=TEXT_PRIMARY)
    ax.set_xlim(0.48, 1.02)
    ax.set_xticks(np.arange(0.5, 1.01, 0.1))
    ax.set_xlabel("Out-of-fold ROC AUC  (scaffold split, mean of 5 fold seeds)")
    ax.set_title("A  What each representation scores", loc="left", pad=10)
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    ax.set_ylim(-1.1, len(table) - 0.4)


def _delta_panel(ax, table: pd.DataFrame) -> None:
    y = np.arange(len(table))
    ax.axvline(0.0, color=TEXT_SECONDARY, linewidth=1.0, zorder=1)

    for index, row in table.iterrows():
        if row["arm"] == REFERENCE_ARM:
            ax.plot([0.0], [index], marker="|", markersize=11,
                    color=TEXT_SECONDARY, zorder=3)
            ax.text(0.012, index, "reference", va="center", fontsize=7.5,
                    color=TEXT_SECONDARY, style="italic")
            continue
        color = FAMILY_COLOR[row["family"]]
        ax.plot([row["ci_low"], row["ci_high"]], [index, index],
                color=color, linewidth=2.0, solid_capstyle="round", zorder=2)
        ax.plot([row["delta_vs_circuit"]], [index], marker="o", markersize=7,
                color=color, markeredgecolor="#ffffff", markeredgewidth=2.0,
                zorder=3)
        side = 0.012 if row["delta_vs_circuit"] >= 0 else -0.012
        ax.text(row["ci_high"] + 0.012 if row["delta_vs_circuit"] >= 0
                else row["ci_low"] - 0.012, index,
                f"{row['delta_vs_circuit']:+.3f}", va="center", fontsize=8,
                ha="left" if side > 0 else "right", color=TEXT_PRIMARY)

    top = len(table) - 0.62
    ax.text(0.006, top, "circuit loses", fontsize=7.5,
            color=TEXT_SECONDARY, ha="left", va="center", style="italic")
    ax.text(-0.006, top, "circuit wins", fontsize=7.5,
            color=TEXT_SECONDARY, ha="right", va="center", style="italic")

    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(-0.17, 0.13)
    ax.set_xticks(np.arange(-0.15, 0.11, 0.05))
    ax.set_xlabel("Δ AUC against the published arm\n"
                  "(paired bootstrap, 2000 resamples, 95 % interval)")
    ax.set_title("B  Is the difference real?", loc="left", pad=10)
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    ax.set_ylim(-1.1, len(table) - 0.4)


def figure(outdir: Path | None = None) -> None:
    outdir = PAPER_DIR if outdir is None else outdir
    table = _rows(pd.read_csv(outdir / "pse_control.csv"))

    apply()
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.6, 5.0), gridspec_kw={"width_ratios": [1.52, 1.0]})
    _auc_panel(left, table)
    _delta_panel(right, table)

    handles = [
        Line2D([0], [0], marker="s", linestyle="none", markersize=8,
               color=FAMILY_COLOR[name], label=name)
        for name in FAMILY_ORDER
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.045))

    fig.suptitle(
        "The quantum circuit is handed 57 numbers and returns 78. "
        "Giving a classical model the same 57 numbers scores higher.",
        fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY, y=0.99)
    fig.subplots_adjust(wspace=0.08, top=0.855, bottom=0.21)
    _save(fig, outdir, "fig15_pse_control")
    print(f"wrote {outdir / 'fig15_pse_control.png'}", flush=True)
