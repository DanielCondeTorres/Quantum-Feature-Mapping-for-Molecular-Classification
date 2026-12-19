"""Figure 18: a richer angle moves every arm, and moves the gap not at all.

Panel A is a slope chart rather than grouped bars, because the question is not
what each arm scores but how each arm *moves* when the rotation rule changes.
Pairs are drawn on one row so the shift is read directly, and the two rules are
separated by colour and by marker shape, never by colour alone.

Panel B is the quantity the experiment exists for: the distance between the
circuit and a classical model given the circuit's own input, under each
rotation rule. The richer angle feeds both sides equally, so this is where it
would have to show up.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .paper_experiments import PAPER_DIR
from .paper_figures import _save
from .paper_style import SERIES, TEXT_PRIMARY, TEXT_SECONDARY, apply
from .role_angle_benchmark import (
    PAULING_CONTROL,
    PUBLISHED_ARM,
    ROLE_CIRCUIT_ARM,
    ROLE_CONTROL,
)

MACCS = 0.9122

# Colour means the rotation rule in this figure, and only here.
RULE_COLOUR = {"Pauling": SERIES["blue"], "role": SERIES["orange"]}
RULE_MARKER = {"Pauling": "o", "role": "s"}

# Each row of panel A: label, the Pauling arm, the role arm.
PAIRS = (
    ("PSE's 57 parameters + RF\n(no circuit)", PAULING_CONTROL, ROLE_CONTROL),
    ("circuit, 78 moments + RF", "circuit, Pauling angles + RF",
     "circuit, role angles + RF"),
    ("circuit, 78 moments + SVM\n(the published arm)", PUBLISHED_ARM,
     ROLE_CIRCUIT_ARM),
    ("backbone block only, 55\nfeatures + SVM",
     "backbone block only, Pauling angles + SVM",
     "backbone block only, role angles + SVM"),
)


def _auc(table: pd.DataFrame, arm: str) -> float:
    return float(table.loc[table["arm"] == arm, "auc_mean"].iloc[0])


def _slope_panel(ax, table: pd.DataFrame) -> None:
    for row, (label, pauling_arm, role_arm) in enumerate(reversed(PAIRS)):
        pauling, role = _auc(table, pauling_arm), _auc(table, role_arm)
        ax.plot([pauling, role], [row, row], color=TEXT_SECONDARY,
                linewidth=1.4, zorder=2, solid_capstyle="round")
        for value, rule in ((pauling, "Pauling"), (role, "role")):
            ax.plot(value, row, marker=RULE_MARKER[rule], markersize=9,
                    color=RULE_COLOUR[rule], markeredgecolor="white",
                    markeredgewidth=1.2, zorder=3, linestyle="none")
        # Label each end on the side it points away from, so the two never
        # collide however small the shift is.
        left, right = min(pauling, role), max(pauling, role)
        ax.text(left - 0.0035, row, f"{left:.4f}", ha="right", va="center",
                fontsize=8, color=TEXT_PRIMARY)
        ax.text(right + 0.0035, row, f"{right:.4f}", ha="left", va="center",
                fontsize=8, color=TEXT_PRIMARY)

    ax.axvline(MACCS, color=SERIES["green"], linestyle="--", linewidth=1.3,
               zorder=1)
    ax.text(MACCS - 0.003, len(PAIRS) - 0.45, f"MACCS 167 + RF  {MACCS:.4f}",
            ha="right", va="center", fontsize=8, color=SERIES["green"],
            fontweight="bold")

    ax.set_yticks(range(len(PAIRS)))
    ax.set_yticklabels([label for label, _, _ in reversed(PAIRS)])
    ax.set_ylim(-0.6, len(PAIRS) - 0.25)
    ax.set_xlim(0.805, 0.935)
    ax.set_xlabel("AUC, scaffold-grouped cross-validation")
    ax.grid(axis="y", visible=False)
    ax.set_title("A  Every arm moves; none of them changes places",
                 loc="left", color=TEXT_PRIMARY)
    ax.legend(
        handles=[
            Line2D([0], [0], marker=RULE_MARKER[rule], color=RULE_COLOUR[rule],
                   linestyle="none", markersize=9, markeredgecolor="white",
                   markeredgewidth=1.2, label=label)
            for rule, label in (
                ("Pauling", r"$\theta = 0.1\,\chi^2$  (published)"),
                ("role", "the role's own property"))
        ],
        loc="upper left", handlelength=1.0, borderpad=0.6,
    )


def _gap_panel(ax, gaps: pd.DataFrame) -> None:
    for row, record in enumerate(reversed(list(gaps.itertuples()))):
        colour = RULE_COLOUR[record.rule]
        ax.plot([record.ci_low, record.ci_high], [row, row], color=colour,
                linewidth=2.4, solid_capstyle="round", zorder=2)
        ax.plot(record.delta, row, marker=RULE_MARKER[record.rule],
                markersize=9, color=colour, markeredgecolor="white",
                markeredgewidth=1.2, zorder=3, linestyle="none")
        ax.text(record.ci_high + 0.004, row,
                f"{record.delta:+.4f}   p={record.p_value:.3f}",
                ha="left", va="center", fontsize=8, color=TEXT_PRIMARY)

    ax.axvline(0.0, color=TEXT_SECONDARY, linestyle="--", linewidth=1.3,
               zorder=1)
    ax.set_yticks(range(len(gaps)))
    ax.set_yticklabels([f"{record.rule} angles"
                        for record in reversed(list(gaps.itertuples()))])
    ax.set_ylim(-0.55, len(gaps) - 0.18)
    ax.set_xlim(-0.012, 0.105)
    ax.set_xlabel("control minus circuit  (AUC)")
    ax.grid(axis="y", visible=False)
    ax.set_title("B  The circuit still loses to its own input, by the same margin",
                 loc="left", color=TEXT_PRIMARY)
    ax.text(0.0 - 0.0035, len(gaps) - 0.42, "circuit wins", ha="right",
            va="center", fontsize=8, color=TEXT_SECONDARY)
    ax.text(0.0 + 0.0035, len(gaps) - 0.42, "circuit loses", ha="left",
            va="center", fontsize=8, color=TEXT_SECONDARY)


def figure(outdir: Path | None = None) -> None:
    outdir = PAPER_DIR if outdir is None else outdir
    table = pd.read_csv(outdir / "role_angles.csv")
    gaps = pd.read_csv(outdir / "role_angle_gaps.csv")
    resolution = pd.read_csv(outdir / "angle_resolution.csv")
    pooled = resolution[resolution["qubit"] == -1].iloc[0]

    apply()
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.6, 3.9), gridspec_kw={"width_ratios": [1.5, 1.0]}
    )
    _slope_panel(left, table)
    _gap_panel(right, gaps)

    fig.suptitle(
        "Carrying each role's own chemistry into its rotation angle: "
        f"{pooled.distinct_pauling} distinct angles become "
        f"{pooled.distinct_role}, and the conclusion does not move\n"
        "Only the ten backbone rotations differ between the two rules; "
        "assignment, couplings, tails, readout, folds and estimators are "
        "identical",
        x=0.5, y=0.99, fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY,
        ha="center",
    )
    fig.subplots_adjust(wspace=0.30, top=0.775, bottom=0.155)
    _save(fig, outdir, "fig18_role_angles")
