"""Publication figures for the Connected Backbone Embedding paper.

    python -m analysis_features paper-figures

Reads the cache written by ``paper-experiments`` and renders into
``results/paper/``. Figures are static, light-mode PNG plus PDF: no hover layer
and no table view, so axis ticks and direct value labels carry the numbers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch
from sklearn.metrics import roc_curve

from .embedding import heavy_atom_indices
from .paper_experiments import PAPER_DIR
from .standardize import parse
from .paper_style import (
    FAMILY_COLOR,
    GRID,
    NEUTRAL,
    SERIES,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    apply,
)


def _load(outdir: Path):
    cache = np.load(outdir / "experiments.npz")
    arms = pd.read_csv(outdir / "arms.csv")
    connectivity = pd.read_csv(outdir / "connectivity.csv")
    return cache, arms, connectivity


MAX_INCHES = 24.0


def _save(fig, outdir: Path, name: str) -> None:
    # Measured before writing: savefig(bbox_inches="tight") computes the crop at
    # save time and never changes fig.get_size_inches(), so checking the figure
    # size afterwards silently passes while a 300-megapixel file is written.
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    if max(bbox.width, bbox.height) > MAX_INCHES:
        plt.close(fig)
        raise ValueError(
            f"{name}: canvas grew to {bbox.width:.0f}x{bbox.height:.0f} in. "
            "An artist sits far outside the axes — usually data coordinates "
            "passed to transAxes."
        )
    for suffix in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{suffix}")
    plt.close(fig)
    print(f"  wrote {name}.png / .pdf", flush=True)


# ---------------------------------------------------------------------------
# Figure 1 - the method
# ---------------------------------------------------------------------------

METHOD_SMILES = "CC(C)NCC(O)COc1cccc2ccccc12"   # propranolol, 19 heavy atoms


def figure_method(outdir: Path) -> None:
    """Molecule -> connected backbone -> 10+2 circuit -> Pauli readout -> SVM."""
    import networkx as nx

    from .connected_order import connected_importance_backbone

    mol = parse(METHOD_SMILES)
    backbone = list(connected_importance_backbone(mol))
    rank = {atom: position for position, atom in enumerate(backbone)}
    heavy = heavy_atom_indices(mol)

    graph = nx.Graph()
    graph.add_nodes_from(heavy)
    for bond in mol.GetBonds():
        left_atom, right_atom = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if left_atom in set(heavy) and right_atom in set(heavy):
            graph.add_edge(left_atom, right_atom)
    layout = nx.kamada_kawai_layout(graph)

    fig = plt.figure(figsize=(11.0, 4.2))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.25, 0.72], wspace=0.22)
    panel_a = fig.add_subplot(grid[0, 0])
    panel_b = fig.add_subplot(grid[0, 1])
    panel_c = fig.add_subplot(grid[0, 2])

    # --- A: the molecular graph and the grown fragment --------------------
    nx.draw_networkx_edges(graph, layout, ax=panel_a, edge_color="#c9c9c9",
                           width=1.6)
    inside = [a for a in heavy if a in rank]
    outside = [a for a in heavy if a not in rank]
    nx.draw_networkx_nodes(graph, layout, nodelist=outside, ax=panel_a,
                           node_color="#ededed", node_size=300,
                           edgecolors="#cfcfcf", linewidths=1.2)
    nx.draw_networkx_nodes(graph, layout, nodelist=inside, ax=panel_a,
                           node_color=SERIES["aqua"], node_size=340,
                           edgecolors="white", linewidths=1.8)
    # The seed is the highest-importance atom; q0 sits there.
    nx.draw_networkx_nodes(graph, layout, nodelist=[backbone[0]], ax=panel_a,
                           node_color=SERIES["orange"], node_size=460,
                           edgecolors="white", linewidths=2.0)
    labels = {a: (f"q{rank[a]}" if a in rank else "") for a in heavy}
    nx.draw_networkx_labels(graph, layout, labels, ax=panel_a, font_size=6.5,
                            font_color="white", font_weight="bold")
    panel_a.set_title("A  Grow a connected backbone", loc="left")
    panel_a.axis("off")
    panel_a.text(0.0, -0.04,
                 "seed = most important atom (orange); each step adds the\n"
                 "best-scoring bonded neighbour. Grey atoms form the tail.",
                 transform=panel_a.transAxes, fontsize=7.5,
                 color=TEXT_SECONDARY, va="top", linespacing=1.4)

    # --- B: the circuit ---------------------------------------------------
    panel_b.set_xlim(0, 10.4)
    panel_b.set_ylim(-1.3, 12.6)
    panel_b.axis("off")
    panel_b.set_title("B  Encode it as the 10+2 circuit", loc="left")

    wire_y = {q: 11.4 - q for q in range(12)}
    for qubit in range(12):
        y = wire_y[qubit]
        is_tail = qubit >= 10
        panel_b.plot([1.15, 9.6], [y, y], color="#d6d6d6", linewidth=1.0,
                     zorder=1)
        panel_b.text(1.0, y, f"q{qubit}", ha="right", va="center", fontsize=7,
                     color=TEXT_SECONDARY)
        colour = SERIES["yellow"] if is_tail else SERIES["aqua"]
        box = FancyBboxPatch((1.5, y - 0.3), 1.25, 0.6,
                             boxstyle="round,pad=0.02,rounding_size=0.1",
                             facecolor=colour, edgecolor="white",
                             linewidth=1.2, zorder=3)
        panel_b.add_patch(box)
        text = "Ry(θ)" if not is_tail else "Ry(g)"
        panel_b.text(2.125, y, text, ha="center", va="center", fontsize=6.5,
                     color="white", fontweight="bold", zorder=4)

    # Rxx gates: one per bond whose two atoms both sit on backbone qubits.
    pairs = []
    for bond in mol.GetBonds():
        left_atom, right_atom = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if left_atom in rank and right_atom in rank:
            pairs.append((rank[left_atom], rank[right_atom]))
    for index, (q_left, q_right) in enumerate(pairs):
        x = 3.4 + index * 0.52
        top, bottom = wire_y[q_left], wire_y[q_right]
        panel_b.plot([x, x], [top, bottom], color=SERIES["blue"],
                     linewidth=1.6, zorder=2)
        for y in (top, bottom):
            panel_b.add_patch(Circle((x, y), 0.17, facecolor=SERIES["blue"],
                                     edgecolor="white", linewidth=1.0,
                                     zorder=4))
    panel_b.text(5.3, -0.25,
                 f"{len(pairs)} Rxx gates — one per bond inside the backbone",
                 ha="center", fontsize=7.5, color=SERIES["blue"])
    panel_b.text(5.3, -0.78, "q10/q11 carry two whole-molecule channels",
                 ha="center", fontsize=7.5, color="#b87a00")
    panel_b.text(2.125, 12.25, "one rotation per atom", ha="center",
                 fontsize=7.5, color=TEXT_SECONDARY)
    panel_b.text(9.0, 12.25, "measure", ha="center", fontsize=7.5,
                 color=TEXT_SECONDARY)
    panel_b.plot([9.3, 9.3], [wire_y[11] - 0.45, wire_y[0] + 0.45],
                 color="#d6d6d6", linewidth=1.0)


    # --- C: readout and classifier ---------------------------------------
    panel_c.set_xlim(0, 1)
    panel_c.set_ylim(0, 1)
    panel_c.axis("off")
    panel_c.set_title("C  Read out and classify", loc="left")
    steps = [
        (0.80, "78 Pauli moments",
         r"12 $\langle Z_i \rangle$ + 66 $\langle Z_i Z_j \rangle$",
         SERIES["blue"]),
        (0.52, "RBF-SVM", "fixed C = 10", SERIES["magenta"]),
        (0.24, "BBB permeable?", "scaffold-grouped folds", SERIES["aqua"]),
    ]
    for y, title, subtitle, colour in steps:
        box = FancyBboxPatch((0.08, y - 0.085), 0.84, 0.17,
                             boxstyle="round,pad=0.01,rounding_size=0.03",
                             facecolor=colour, edgecolor="white",
                             linewidth=1.5)
        panel_c.add_patch(box)
        panel_c.text(0.5, y + 0.028, title, ha="center", va="center",
                     fontsize=8.5, color="white", fontweight="bold")
        panel_c.text(0.5, y - 0.042, subtitle, ha="center", va="center",
                     fontsize=7, color="white")
    for y in (0.695, 0.415):
        panel_c.annotate("", xy=(0.5, y - 0.04), xytext=(0.5, y + 0.04),
                         arrowprops=dict(arrowstyle="-|>", color=TEXT_SECONDARY,
                                         linewidth=1.2))

    _save(fig, outdir, "fig1_method")


# ---------------------------------------------------------------------------
# Figure 2 - why the backbone must stay connected
# ---------------------------------------------------------------------------

def figure_connectivity(outdir: Path, arms: pd.DataFrame, conn: pd.DataFrame) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.0),
                                      gridspec_kw={"width_ratios": [1.25, 1]})

    cbe = {"connected_importance", "scaffold_core", "connected_tpsa"}
    nice = {
        "source": "deposited order\n(leak)", "canonical": "canonical",
        "chemical": "chemical coverage", "central": "connected,\nno chemistry",
        "importance": "chemistry,\nnot connected",
        "connected_importance": "CBE importance",
        "scaffold_core": "CBE scaffold", "connected_tpsa": "CBE polarity",
        "canonical_permuted": "permuted",
    }
    # Six orders pile up at ~100 % connected. Their labels are parked at fixed,
    # well-separated heights to the left of the cluster and joined to their
    # point by a hairline, so no label can be read against the wrong marker.
    parked = {
        "source": 0.889, "connected_importance": 0.846, "scaffold_core": 0.828,
        "connected_tpsa": 0.812, "canonical": 0.797, "central": 0.780,
    }
    for _, row in conn.iterrows():
        order = row["order"]
        colour = SERIES["aqua"] if order in cbe else (
            NEUTRAL if order == "source" else SERIES["blue"]
        )
        x = row["fraction_connected"] * 100
        y = row["auc_mean"]
        left.scatter(x, y, s=90, color=colour, zorder=4,
                     edgecolor="white", linewidth=1.6)
        if order in parked:
            label_y = parked[order]
            left.annotate(
                nice[order], xy=(x - 1.5, y), xytext=(74, label_y),
                textcoords="data", ha="right", va="center", fontsize=7,
                color=TEXT_SECONDARY, linespacing=1.15,
                arrowprops=dict(arrowstyle="-", color=GRID, linewidth=0.8,
                                shrinkA=2, shrinkB=2),
            )
        else:
            left.annotate(
                nice[order], (x, y), textcoords="offset points",
                xytext=(11, 0), ha="left", va="center", fontsize=7,
                color=TEXT_SECONDARY, linespacing=1.15,
            )

    left.set_xlabel("Molecules whose ten backbone atoms form one fragment (%)")
    left.set_ylabel("AUC (mean of five fold seeds)")
    left.set_title("A  Connectivity is necessary, not sufficient", loc="left")
    left.set_xlim(-6, 116)
    left.set_ylim(0.72, 0.92)

    # The ingredient ablation: each bar turns one ingredient on.
    order_keys = ["central", "importance", "canonical", "connected_importance"]
    labels = ["connectivity\nonly", "chemistry\nonly", "canonical\nbaseline",
              "both\n(CBE)"]
    indexed = arms.set_index("arm")
    values = [indexed.loc[k, "auc_mean"] for k in order_keys]
    errs = [indexed.loc[k, "auc_sd"] for k in order_keys]
    colours = [SERIES["orange"], SERIES["orange"], SERIES["blue"], SERIES["aqua"]]

    bars = right.bar(range(len(values)), values, color=colours, width=0.62,
                     zorder=3)
    right.errorbar(range(len(values)), values, yerr=errs, fmt="none",
                   ecolor=TEXT_SECONDARY, elinewidth=1.1, capsize=3, zorder=4)
    for bar, value in zip(bars, values):
        right.text(bar.get_x() + bar.get_width() / 2, value + 0.009,
                   f"{value:.3f}", ha="center", fontsize=8,
                   color=TEXT_PRIMARY, fontweight="bold")
    right.set_xticks(range(len(values)))
    right.set_xticklabels(labels, fontsize=8)
    right.set_ylim(0.74, 0.87)
    right.set_ylabel("AUC")
    right.set_title("B  Both ingredients are required", loc="left")
    right.grid(axis="x", visible=False)

    fig.suptitle(
        "An Rxx gate fires only when both of its atoms sit on backbone qubits",
        fontsize=9, color=TEXT_SECONDARY, y=1.02, x=0.02, ha="left",
    )
    _save(fig, outdir, "fig2_connectivity")


# ---------------------------------------------------------------------------
# Figure 3 - the main benchmark
# ---------------------------------------------------------------------------

def figure_benchmark(outdir: Path, arms: pd.DataFrame) -> None:
    table = arms.sort_values("auc_mean").reset_index(drop=True)
    fig, axes = plt.subplots(figsize=(8.4, 5.6))

    positions = np.arange(len(table))
    colours = [FAMILY_COLOR[f] for f in table["family"]]
    bars = axes.barh(positions, table["auc_mean"], color=colours, height=0.66,
                     zorder=3)
    for bar, row in zip(bars, table.itertuples()):
        if row.family == "LEAK":
            bar.set_hatch("///")
            bar.set_edgecolor("white")
            bar.set_linewidth(0)

    axes.errorbar(table["auc_mean"], positions,
                  xerr=[table["auc_mean"] - table["auc_min"],
                        table["auc_max"] - table["auc_mean"]],
                  fmt="none", ecolor=TEXT_SECONDARY, elinewidth=1.1,
                  capsize=2.5, zorder=4)
    for position, row in zip(positions, table.itertuples()):
        axes.text(row.auc_max + 0.0035, position, f"{row.auc_mean:.3f}",
                  va="center", fontsize=8, color=TEXT_PRIMARY,
                  fontweight="bold")

    axes.set_yticks(positions)
    axes.set_yticklabels(table["label"], fontsize=8)
    axes.set_xlim(0.72, 0.93)
    axes.set_xlabel("AUC — mean of five fold seeds, whiskers span the seeds")
    axes.set_title(
        "Blood–brain barrier penetration, 1955 molecules, scaffold-grouped folds",
        loc="left",
    )
    axes.grid(axis="y", visible=False)

    baseline = float(arms.set_index("arm").loc["canonical", "auc_mean"])
    axes.axvline(baseline, color=TEXT_SECONDARY, linestyle=(0, (4, 3)),
                 linewidth=1.0, zorder=2)
    axes.text(baseline - 0.004, len(table) - 0.4, "canonical baseline",
              rotation=90, va="top", ha="right", fontsize=7.5,
              color=TEXT_SECONDARY)

    handles = [
        Line2D([], [], marker="s", linestyle="none", markersize=8,
               markerfacecolor=FAMILY_COLOR[f], markeredgecolor="none", label=name)
        for f, name in [
            ("CBE", "This work: connected backbone"),
            ("QUOTIENT", "This work: quotient map"),
            ("BASELINE", "Published baseline"),
            ("ABLATION", "Ablation"),
            ("CLASSICAL", "Classical control (same 78 angles)"),
            ("LEAK", "Representation leak — not a target"),
        ]
    ]
    axes.legend(handles=handles, loc="lower right", ncol=1, fontsize=7.5,
                handletextpad=0.6, labelspacing=0.5)
    _save(fig, outdir, "fig3_benchmark")


# ---------------------------------------------------------------------------
# Figure 4 - what the circuit adds over its own parameters
# ---------------------------------------------------------------------------

def figure_control(outdir: Path, arms: pd.DataFrame) -> None:
    indexed = arms.set_index("arm")
    groups = [
        ("Canonical order", "canonical", "canonical_angles_svm",
         "canonical_angles_rf"),
        ("CBE order", "connected_importance", "connected_angles_svm",
         "connected_angles_rf"),
    ]
    fig, axes = plt.subplots(figsize=(7.6, 4.2))

    width = 0.26
    centres = np.arange(len(groups))
    legend_done = set()
    for gi, (name, quantum, angles_svm, angles_rf) in enumerate(groups):
        entries = [
            ("Circuit run (78 Pauli moments)", quantum, SERIES["blue"]),
            ("Same 78 gate angles, SVM", angles_svm, SERIES["orange"]),
            ("Same 78 gate angles, RF", angles_rf, SERIES["magenta"]),
        ]
        for ei, (label, key, colour) in enumerate(entries):
            if key is None:
                continue
            value = float(indexed.loc[key, "auc_mean"])
            err = float(indexed.loc[key, "auc_sd"])
            offset = (ei - 1) * width
            axes.bar(centres[gi] + offset, value, width=width * 0.92,
                     color=colour, zorder=3,
                     label=label if label not in legend_done else None)
            legend_done.add(label)
            axes.errorbar(centres[gi] + offset, value, yerr=err, fmt="none",
                          ecolor=TEXT_SECONDARY, elinewidth=1.0, capsize=2.5,
                          zorder=4)
            axes.text(centres[gi] + offset, value + err + 0.004,
                      f"{value:.3f}", ha="center", fontsize=8,
                      color=TEXT_PRIMARY, fontweight="bold")

    axes.set_xticks(centres)
    axes.set_xticklabels([g[0] for g in groups])
    axes.set_ylim(0.76, 0.92)
    axes.set_ylabel("AUC")
    axes.set_title(
        "The circuit is fully described by 78 angles — does running it help?",
        loc="left",
    )
    axes.grid(axis="x", visible=False)
    axes.legend(loc="upper left", fontsize=7.5)
    fig.text(0.012, -0.03,
             "A classical model on the circuit's own inputs wins in both orders; "
             "the quantum map adds no information beyond its parameters.",
             fontsize=7.5, color=TEXT_SECONDARY)
    _save(fig, outdir, "fig4_classical_control")


# ---------------------------------------------------------------------------
# Figure 5 - ROC curves
# ---------------------------------------------------------------------------

def figure_roc(outdir: Path, cache, arms: pd.DataFrame) -> None:
    y = cache["y"]
    indexed = arms.set_index("arm")
    selected = [
        ("connected_angles_rf", "Gate angles, RF (CBE)", SERIES["magenta"]),
        ("connected_importance", "CBE: importance walk", SERIES["aqua"]),
        ("quotient10_max", "Quotient map", SERIES["yellow"]),
        ("canonical", "Canonical baseline", SERIES["blue"]),
    ]
    fig, axes = plt.subplots(figsize=(5.4, 5.2))
    axes.plot([0, 1], [0, 1], color=GRID, linewidth=1.2, linestyle=(0, (4, 3)),
              zorder=1)

    for key, label, colour in selected:
        scores = cache[f"scores__{key}"]
        fpr, tpr, _ = roc_curve(y, scores)
        auc = float(indexed.loc[key, "auc_mean"])
        axes.plot(fpr, tpr, color=colour, zorder=3,
                  label=f"{label} — {auc:.3f}")

    axes.set_xlabel("False positive rate")
    axes.set_ylabel("True positive rate")
    axes.set_title("Out-of-fold ROC, scaffold-grouped folds", loc="left")
    axes.set_xlim(-0.01, 1.01)
    axes.set_ylim(-0.01, 1.01)
    axes.set_aspect("equal")
    axes.legend(loc="lower right", fontsize=7.5)
    _save(fig, outdir, "fig5_roc")


# ---------------------------------------------------------------------------
# Figure 6 - how much of each molecule the map actually sees
# ---------------------------------------------------------------------------

def figure_coverage(outdir: Path, cache) -> None:
    truncation = cache["truncation_coverage"] * 100
    heavy = cache["heavy_atoms"]
    median = float(np.median(truncation))
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 3.5))

    left.hist(truncation, bins=np.linspace(0, 100, 26), color=SERIES["blue"],
              zorder=3)
    left.axvline(median, color=TEXT_PRIMARY, linewidth=1.4,
                 linestyle=(0, (4, 3)), zorder=4)
    # Axes fractions only: mixing data values into transAxes blows up the canvas.
    left.text(median / 100 + 0.03, 0.92, f"median {median:.0f}%",
              transform=left.transAxes, fontsize=8, color=TEXT_PRIMARY,
              fontweight="bold")
    left.text(0.04, 0.62, "quotient map:\n100% for every\nmolecule",
              transform=left.transAxes, fontsize=8, color=SERIES["aqua"],
              fontweight="bold", va="top", linespacing=1.3)
    left.set_xlabel("Heavy atoms resolved on their own qubit (%)")
    left.set_ylabel("Molecules")
    left.set_title("A  The 10+2 map truncates most molecules", loc="left")
    left.grid(axis="x", visible=False)

    right.scatter(heavy, truncation, s=11, color=SERIES["blue"], alpha=0.4,
                  edgecolor="none", zorder=3)
    right.axhline(100, color=SERIES["aqua"], linewidth=2.0, zorder=4)
    right.text(0.97, 0.94, "quotient map", transform=right.transAxes,
               fontsize=8, color=SERIES["aqua"], fontweight="bold", ha="right")
    right.set_xlabel("Heavy atoms in the molecule")
    right.set_ylabel("Resolved individually (%)")
    right.set_title("B  The gap grows with molecular size", loc="left")
    right.set_xlim(0, 90)
    right.set_ylim(0, 112)
    _save(fig, outdir, "fig6_coverage")


def run(outdir: Path = PAPER_DIR) -> None:
    apply()
    outdir.mkdir(parents=True, exist_ok=True)
    cache, arms, connectivity = _load(outdir)
    figure_method(outdir)
    figure_connectivity(outdir, arms, connectivity)
    figure_benchmark(outdir, arms)
    figure_control(outdir, arms)
    figure_roc(outdir, cache, arms)
    figure_coverage(outdir, cache)
