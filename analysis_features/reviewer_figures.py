"""Figures 7-9: the answer to the three QCE26 reviews.

    python -m analysis_features reviewer-figures
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem

from .embedding import embed
from .paper_figures import _save
from .paper_experiments import PAPER_DIR
from .paper_style import GRID, NEUTRAL, SERIES, TEXT_PRIMARY, TEXT_SECONDARY, apply
from .reviewer_response import renumbered_smiles
from .standardize import parse

PROPRANOLOL = "CC(C)NCC(O)COc1cccc2ccccc12"


def figure_invariance(outdir: Path) -> None:
    """Reviewer 3: do different orderings encode the same information?"""
    stability = pd.read_csv(outdir / "prediction_stability.csv")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.0, 3.9), gridspec_kw={"width_ratios": [1.35, 1]}
    )

    # --- A: the same molecule, eight ways of writing it -------------------
    mol = parse(PROPRANOLOL)
    variants = [renumbered_smiles(mol, seed) for seed in range(8)]
    for name, order, colour, style in (
        ("deposited order", "source", NEUTRAL, "-"),
        ("canonical / CBE", "canonical", SERIES["blue"], "-"),
    ):
        vectors = np.asarray([
            embed(v, order=order, strip_salts=order != "source",
                  tail_mode="global").features[:12]
            for v in variants
        ])
        for row, vector in enumerate(vectors):
            left.plot(range(12), vector, style, color=colour, linewidth=1.4,
                      alpha=0.85 if order == "source" else 1.0,
                      label=name if row == 0 else None,
                      marker="o", markersize=3.2,
                      markeredgecolor="white", markeredgewidth=0.6)
    left.set_xlabel("qubit")
    left.set_ylabel(r"$\langle Z_i \rangle$")
    left.set_xticks(range(12))
    left.set_title("A  One molecule, eight atom numberings", loc="left")
    left.legend(frameon=False, loc="lower left", fontsize=8)
    left.text(
        0.5, -0.30,
        "Propranolol. The canonical and CBE curves are eight identical lines; "
        "the deposited-order curves are eight different molecules as far as "
        "the model is concerned.",
        transform=left.transAxes, ha="center", va="top",
        fontsize=7.6, color=TEXT_SECONDARY, wrap=True,
    )

    # --- B: how often the prediction changes ------------------------------
    labels = {"source": "deposited order\n(published map)",
              "canonical": "canonical", "connected_importance": "CBE"}
    colours = {"source": NEUTRAL, "canonical": SERIES["blue"],
               "connected_importance": SERIES["aqua"]}
    names = [labels[o] for o in stability["order"]]
    values = stability["prediction_flip_rate"].to_numpy() * 100
    bars = right.barh(names, values,
                      color=[colours[o] for o in stability["order"]],
                      height=0.46)
    for bar, value, order in zip(bars, values, stability["order"]):
        centre = bar.get_y() + bar.get_height() / 2
        if value == 0:
            # A zero-length bar is invisible; mark it so "exactly zero" reads
            # as a measurement rather than a missing series.
            right.plot([0], [centre], marker="|", markersize=13,
                       markeredgewidth=2.4, color=colours[order])
            right.text(1.1, centre, "0.0%  (identical every time)",
                       va="center", ha="left", fontsize=8.6,
                       color=TEXT_PRIMARY, fontweight="bold")
        else:
            right.text(value + 1.1, centre, f"{value:.1f}%", va="center",
                       ha="left", fontsize=9, color=TEXT_PRIMARY,
                       fontweight="bold")
    right.set_ylim(2.75, -0.75)
    right.set_xlim(0, 42)
    right.set_xlabel("held-out molecules whose predicted class changes\n"
                     "when the same molecule is re-written (%)")
    right.set_title("B  Predictions that depend on the file, not the molecule",
                    loc="left")
    right.grid(axis="y", visible=False)
    _save(fig, outdir, "fig7_invariance")
    plt.close(fig)


def figure_signal_location(outdir: Path) -> None:
    """Where does the score come from: the backbone, or the two summary qubits?"""
    ablation = pd.read_csv(outdir / "qubit_ablation.csv")
    fig, axes = plt.subplots(figsize=(8.4, 4.1))

    blocks = ["backbone only (10 qubits)", "summary qubits only (2 qubits)",
              "full 10+2"]
    short = ["structural backbone\nalone (55 feat.)",
             "summary qubits\nalone (23 feat.)",
             "full 10+2 map\n(78 feat.)"]
    colours = [SERIES["orange"], SERIES["magenta"], SERIES["blue"]]
    width, offsets = 0.36, {"canonical": -0.19, "CBE": 0.19}
    hatches = {"canonical": None, "CBE": "///"}

    for order in ("canonical", "CBE"):
        sub = ablation[ablation["order"] == order].set_index("block")
        values = [sub.loc[b, "auc_mean"] for b in blocks]
        errors = [sub.loc[b, "auc_sd"] for b in blocks]
        positions = np.arange(len(blocks)) + offsets[order]
        axes.bar(positions, values, width, yerr=errors, capsize=2.5,
                 color=colours, edgecolor="white", linewidth=1.2,
                 hatch=hatches[order], alpha=1.0 if order == "canonical" else 0.92,
                 error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 0.9})
        for x, value, err in zip(positions, values, errors):
            axes.text(x, value + err + 0.006, f"{value:.3f}", ha="center",
                      va="bottom", fontsize=8.4, color=TEXT_PRIMARY,
                      fontweight="bold")

    axes.set_xticks(np.arange(len(blocks)))
    axes.set_xticklabels(short)
    axes.set_ylim(0.70, 0.885)
    axes.set_ylabel("AUC (mean of five fold seeds)")
    axes.set_title("Removing the ten structural qubits costs nothing",
                   loc="left")
    axes.grid(axis="x", visible=False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=TEXT_SECONDARY, alpha=0.35),
        plt.Rectangle((0, 0), 1, 1, facecolor=TEXT_SECONDARY, alpha=0.35,
                      hatch="///"),
    ]
    axes.legend(handles, ["canonical order", "CBE order"], frameon=False,
                loc="upper left", fontsize=8.4)
    summary_cbe = float(
        ablation[(ablation["order"] == "CBE")
                 & (ablation["block"] == "summary qubits only (2 qubits)")]
        ["auc_mean"].iloc[0]
    )
    axes.plot([1.19, 2.40], [summary_cbe, summary_cbe], linestyle="--",
              color=TEXT_SECONDARY, linewidth=1.0, zorder=1)
    axes.text(2.40, summary_cbe + 0.004,
              "two aggregate qubits, level with the whole map",
              ha="right", va="bottom", fontsize=8, color=TEXT_PRIMARY)
    axes.text(
        0.0, -0.21,
        "The \"+2\" qubits are described in the original map as dimensionality "
        "management. They carry the signal; the structure-preserving backbone "
        "adds nothing on top of them.",
        transform=axes.transAxes, ha="left", va="top",
        fontsize=7.6, color=TEXT_SECONDARY,
    )
    _save(fig, outdir, "fig8_signal_location")
    plt.close(fig)


def figure_size_dependence(outdir: Path) -> None:
    """Reviewer 2's split, with the opposite of the expected answer."""
    bands = pd.read_csv(outdir / "size_bands.csv")
    fig, axes = plt.subplots(figsize=(8.6, 4.3))

    x = np.arange(len(bands))
    series = (
        ("MACCS 167, RF", SERIES["magenta"], "o", "classical reference"),
        ("quantum CBE", SERIES["aqua"], "s", "quantum, CBE order"),
        ("quantum canonical", SERIES["blue"], "^", "quantum, canonical order"),
    )
    for column, colour, marker, label in series:
        axes.plot(x, bands[column], marker=marker, color=colour, linewidth=2.0,
                  markersize=7.5, markeredgecolor="white", markeredgewidth=1.4,
                  label=label)
    axes.axhline(0.5, color=TEXT_SECONDARY, linestyle=":", linewidth=1.0)
    axes.text(len(bands) - 0.55, 0.512, "chance", fontsize=7.6,
              color=TEXT_SECONDARY, ha="right")

    axes.axvspan(-0.35, 0.35, color=GRID, alpha=0.65, zorder=0)
    axes.text(0.0, 0.955, "encoded\nexactly", ha="center", va="top",
              fontsize=7.6, color=TEXT_SECONDARY)

    # Canonical runs just under CBE on the right-hand bands, so its labels go
    # below the marker and the two stop overprinting each other.
    label_offset = {"MACCS 167, RF": 0.028, "quantum CBE": 0.028,
                    "quantum canonical": -0.045}
    for column, colour, _, _ in series:
        offset = label_offset[column]
        for xi, value in zip(x, bands[column]):
            axes.text(xi, value + offset, f"{value:.2f}", ha="center",
                      va="bottom" if offset > 0 else "top",
                      fontsize=7.6, color=colour, fontweight="bold")

    axes.set_xticks(x)
    axes.set_xticklabels([
        f"{row.band}\nn={row.n}  ({row.n_negative} neg.)"
        for row in bands.itertuples()
    ], fontsize=8)
    axes.set_xlabel("heavy atoms per molecule")
    axes.set_ylabel("AUC")
    axes.set_ylim(0.22, 1.0)
    axes.set_title("The quantum map is weakest where it is most faithful",
                   loc="left")
    axes.legend(frameon=False, loc="lower right", fontsize=8.4)
    axes.grid(axis="x", visible=False)
    axes.text(
        0.0, -0.30,
        "Molecules with ten or fewer heavy atoms are encoded with no truncation "
        "at all, one atom per qubit. That band has only seven negatives, so read "
        "the trend rather than the single point.",
        transform=axes.transAxes, ha="left", va="top",
        fontsize=7.6, color=TEXT_SECONDARY,
    )
    _save(fig, outdir, "fig9_size_dependence")
    plt.close(fig)


def figure_baselines(outdir: Path) -> None:
    """Reviewer 1: classical representations beyond a truncated ECFP."""
    frame = pd.read_csv(outdir / "baselines.csv").sort_values("auc_mean")
    fig, axes = plt.subplots(figsize=(8.2, 4.2))
    colour_of = {"QUANTUM": SERIES["blue"], "TRIVIAL": SERIES["orange"],
                 "CLASSICAL": SERIES["magenta"]}
    colours = [colour_of[f] for f in frame["family"]]
    bars = axes.barh(frame["arm"], frame["auc_mean"],
                     xerr=frame["auc_sd"], color=colours, height=0.58,
                     capsize=2.5,
                     error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 0.9})
    for bar, value, err in zip(bars, frame["auc_mean"], frame["auc_sd"]):
        axes.text(value + err + 0.006, bar.get_y() + bar.get_height() / 2,
                  f"{value:.3f}", va="center", fontsize=8.6,
                  color=TEXT_PRIMARY, fontweight="bold")
    # AUC bars start at chance: a bar chart cropped at an arbitrary baseline
    # exaggerates every difference along it.
    axes.set_xlim(0.5, 0.95)
    axes.axvline(0.5, color=TEXT_SECONDARY, linewidth=0.8)
    axes.set_xlabel("AUC (mean of five fold seeds, scaffold-grouped)")
    axes.set_title("Classical baselines the original comparison omitted",
                   loc="left")
    axes.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colour_of[f])
               for f in ("QUANTUM", "TRIVIAL", "CLASSICAL")]
    axes.legend(handles,
                ["12-qubit feature map", "8 hand-countable numbers",
                 "standard cheminformatics"],
                frameon=False, loc="lower right", fontsize=8.2)
    _save(fig, outdir, "fig10_baselines")
    plt.close(fig)


def run(outdir: Path = PAPER_DIR) -> None:
    apply()
    figure_invariance(outdir)
    figure_signal_location(outdir)
    figure_size_dependence(outdir)
    figure_baselines(outdir)
