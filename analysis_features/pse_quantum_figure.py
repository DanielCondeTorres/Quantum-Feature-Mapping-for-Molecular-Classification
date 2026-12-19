"""Figure 16: does a less lossy readout let the circuit reach its own input?

    python -m analysis_features pse-quantum --figure-only

Arms are ordered by how much of the 12-qubit state survives the readout, from
78 Z-basis moments up to the fidelity kernel, which discards nothing. The
dashed line is the number they are all chasing: PSE's own 57 gate parameters
handed to a classical model with the circuit removed.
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
from .pse_quantum import CLASSICAL_CONTROL, REFERENCE_ARM

CHANCE = 0.5

# Bottom to top: increasing fidelity of the readout, control last.
DISPLAY_ORDER = (
    REFERENCE_ARM,
    "300 Pauli moments + SVM",
    "300 Pauli moments + RF",
    "4096 basis probabilities + SVM",
    "fidelity kernel + SVC",
    "fidelity kernel, centered + SVC",
    CLASSICAL_CONTROL,
)

LABEL = {
    REFERENCE_ARM: "78 $\\langle Z \\rangle$, $\\langle ZZ \\rangle$ + SVM\n"
                   "(the published readout)",
    "300 Pauli moments + SVM": "300 Pauli moments + SVM",
    "300 Pauli moments + RF": "300 Pauli moments + RF",
    "4096 basis probabilities + SVM": "4096 basis probabilities + SVM",
    "fidelity kernel + SVC": "fidelity kernel + SVC",
    "fidelity kernel, centered + SVC": "fidelity kernel, centered + SVC",
    CLASSICAL_CONTROL: "the 57 gate parameters + RF\n(no circuit at all)",
}

FAMILY_COLOR = {
    "quantum readout": SERIES["blue"],
    "classical control, no circuit": SERIES["orange"],
}


def _rows(table: pd.DataFrame) -> pd.DataFrame:
    table = table.set_index("arm").loc[list(DISPLAY_ORDER)].reset_index()
    table["label"] = table["arm"].map(LABEL)
    table["family"] = np.where(table["arm"] == CLASSICAL_CONTROL,
                               "classical control, no circuit",
                               "quantum readout")
    return table


def _auc_panel(ax, table: pd.DataFrame, target: float) -> None:
    y = np.arange(len(table))
    colors = [FAMILY_COLOR[f] for f in table["family"]]
    ax.barh(y, table["auc_mean"], xerr=table["auc_sd"], height=0.62,
            color=colors, error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1.0,
                                    "capsize": 2.5})
    for index, row in table.iterrows():
        weight = "bold" if row["arm"] == CLASSICAL_CONTROL else "normal"
        ax.text(row["auc_mean"] + row["auc_sd"] + 0.012, index,
                f"{row['auc_mean']:.4f}", va="center", fontsize=8,
                color=TEXT_PRIMARY, fontweight=weight)

    ax.axvline(CHANCE, color=NEUTRAL, linewidth=1.0, linestyle=":", zorder=1)
    ax.text(CHANCE + 0.004, len(table) - 0.3, "chance", fontsize=7.5,
            color=TEXT_SECONDARY, va="center")
    ax.axvline(target, color=SERIES["orange"], linewidth=1.2,
               linestyle="--", zorder=1)
    ax.text(target - 0.007, -0.78, f"the number to beat  {target:.4f}",
            fontsize=7.5, color=SERIES["orange"], va="center", ha="right")

    ax.set_yticks(y)
    ax.set_yticklabels(table["label"], fontsize=8, color=TEXT_PRIMARY)
    ax.set_xlim(0.48, 1.0)
    ax.set_xticks(np.arange(0.5, 0.96, 0.1))
    ax.set_xlabel("Out-of-fold ROC AUC  (scaffold split, mean of 5 fold seeds)")
    ax.set_title("A  More of the state kept, same chemistry in",
                 loc="left", pad=10)
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    ax.set_ylim(-1.15, len(table) - 0.4)


def _delta_panel(ax, table: pd.DataFrame) -> None:
    y = np.arange(len(table))
    ax.axvline(0.0, color=SERIES["orange"], linewidth=1.2, zorder=1)

    for index, row in table.iterrows():
        if row["arm"] == CLASSICAL_CONTROL:
            ax.plot([0.0], [index], marker="|", markersize=11,
                    color=SERIES["orange"], zorder=3)
            ax.text(0.008, index, "the control", va="center", fontsize=7.5,
                    color=SERIES["orange"], style="italic")
            continue
        color = FAMILY_COLOR[row["family"]]
        ax.plot([row["ci_low"], row["ci_high"]], [index, index],
                color=color, linewidth=2.0, solid_capstyle="round", zorder=2)
        ax.plot([row["delta_vs_control"]], [index], marker="o", markersize=7,
                color=color, markeredgecolor="#ffffff", markeredgewidth=2.0,
                zorder=3)
        right = row["delta_vs_control"] >= 0
        ax.text(row["ci_high"] + 0.008 if right else row["ci_low"] - 0.008,
                index, f"{row['delta_vs_control']:+.3f}", va="center",
                fontsize=8, ha="left" if right else "right",
                color=TEXT_PRIMARY)

    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("Δ AUC against the classical control\n"
                  "(paired bootstrap, 2000 resamples, 95 % interval)")
    ax.set_title("B  Does any readout close the gap?", loc="left", pad=10)
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    ax.set_ylim(-1.15, len(table) - 0.4)


def figure(outdir: Path | None = None) -> None:
    outdir = PAPER_DIR if outdir is None else outdir
    table = _rows(pd.read_csv(outdir / "pse_quantum.csv"))
    target = float(
        table.loc[table["arm"] == CLASSICAL_CONTROL, "auc_mean"].iloc[0])

    apply()
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1.72, 1.0]})
    _auc_panel(left, table, target)
    _delta_panel(right, table)

    handles = [
        Line2D([0], [0], marker="s", linestyle="none", markersize=8,
               color=color, label=name)
        for name, color in FAMILY_COLOR.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(
        "Keeping more of the quantum state does not help. No readout reaches "
        "the circuit's own input \u2014 not even the fidelity kernel, "
        "which discards nothing.",
        fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY, y=0.99)
    fig.subplots_adjust(wspace=0.10, top=0.825, bottom=0.235)
    _save(fig, outdir, "fig16_pse_quantum")
    print(f"wrote {outdir / 'fig16_pse_quantum.png'}", flush=True)
