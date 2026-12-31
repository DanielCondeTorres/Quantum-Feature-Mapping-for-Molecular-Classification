"""Figure 20: PSE against every other invariant method, with its interval.

    python -m analysis_features invariant-comparison --figure-only

One row per method, one panel per classifier. The dot is PSE's AUC minus the
method's; the bar is the 95 % interval from resampling whole scaffolds. To the
right of zero PSE is ahead, to the left it is behind. A filled dot means the
difference survives Holm correction across the comparisons in that panel; a
hollow dot means it does not.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from .invariant_comparison import REFERENCE
from .paper_experiments import PAPER_DIR
from .paper_figures import _save
from .paper_style import NEUTRAL, SERIES, TEXT_PRIMARY, TEXT_SECONDARY, apply

FAMILY_COLOR = {"circuit": SERIES["blue"], "classical": SERIES["orange"],
                "control": SERIES["aqua"]}
FAMILY_NAME = {"circuit": "circuit (78 moments)", "classical": "classical fingerprint / descriptors",
               "control": "circuit inputs, no circuit"}
PANEL = {"svm": "A  RBF-SVM", "rf": "B  random forest"}
ALPHA = 0.05


def figure(outdir: Path = PAPER_DIR) -> None:
    apply()
    tests = pd.read_csv(outdir / "invariant_comparison_tests.csv")
    auc = pd.read_csv(outdir / "invariant_comparison_auc.csv")
    family = auc.drop_duplicates("method").set_index("method")["family"]

    order = (auc[(auc["model"] == "svm") & (auc["method"] != REFERENCE)]
             .sort_values("auc_mean")["method"].tolist())
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.6), sharey=True)
    for ax, model in zip(axes, ("svm", "rf")):
        rows = tests[tests["model"] == model].set_index("method").loc[order]
        scores = auc[auc["model"] == model].set_index("method")["auc_mean"]
        for y, (name, row) in enumerate(rows.iterrows()):
            color = FAMILY_COLOR[family[name]]
            significant = row["p_bootstrap_holm"] < ALPHA
            ax.plot([row["ci_low"], row["ci_high"]], [y, y], color=color,
                    lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot(row["delta_pooled_auc"], y, "o", ms=7.5, zorder=3,
                    markerfacecolor=color if significant else "white",
                    markeredgecolor=color, markeredgewidth=1.6)
        ax.axvline(0, color=NEUTRAL, lw=1.0, zorder=1)
        both = auc.pivot(index="method", columns="model", values="auc_mean")
        ax.set_yticks(range(len(order)),
                      [f"{n}    {both.loc[n, 'svm']:.3f} / {both.loc[n, 'rf']:.3f}"
                       for n in order], fontsize=8.5)
        ax.set_title(f"{PANEL[model]}   (PSE = {scores[REFERENCE]:.3f})", loc="left",
                     fontsize=9.5, color=TEXT_PRIMARY)
        ax.set_xlabel("AUC of PSE minus AUC of the method")
        ax.grid(axis="y", visible=False)

    axes[0].text(-0.02, 1.012, "method    AUC: SVM / RF", transform=axes[0].transAxes,
                 ha="right", va="bottom", fontsize=8, color=TEXT_SECONDARY)
    handles = [Line2D([], [], marker="o", ls="", color=FAMILY_COLOR[f], label=FAMILY_NAME[f])
               for f in FAMILY_COLOR]
    handles += [Line2D([], [], marker="o", ls="", markerfacecolor=TEXT_SECONDARY,
                       markeredgecolor=TEXT_SECONDARY, color=TEXT_SECONDARY,
                       label="Holm p < 0.05"),
                Line2D([], [], marker="o", ls="", markerfacecolor="white",
                       markeredgecolor=TEXT_SECONDARY, color=TEXT_SECONDARY,
                       label="not significant")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.045))
    fig.text(0.5, 0.012,
             "Right of zero: PSE ahead. Bars: 95 % interval, scaffold bootstrap, fold seed 42. "
             "Same 1955 molecules, folds and classifier settings for every row.",
             ha="center", fontsize=8, color=TEXT_SECONDARY)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.93, bottom=0.2, wspace=0.12)
    _save(fig, outdir, "fig20_invariant_comparison")
