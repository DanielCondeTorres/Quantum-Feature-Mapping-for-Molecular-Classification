"""Shared figure style for the paper.

Colours come from a validated categorical palette; slots are assigned to
families in fixed order and never cycled. Four of the light-mode slots sit
below 3:1 contrast on white, so every chart that uses them carries visible
direct labels (the relief rule) — in practice each bar prints its own value.
"""

from __future__ import annotations

import matplotlib as mpl

# Validated categorical slots, light mode, in fixed order.
SERIES = {
    "blue": "#257de0",
    "orange": "#f47230",
    "aqua": "#00b894",
    "yellow": "#f2a600",
    "magenta": "#ee7fac",
    "green": "#008a17",
}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
SURFACE = "#ffffff"
GRID = "#e4e4e4"
NEUTRAL = "#9c9c9c"      # reserved for the leaky reference arm

# Family -> hue, fixed assignment.
FAMILY_COLOR = {
    "LEAK": NEUTRAL,
    "BASELINE": SERIES["blue"],
    "ABLATION": SERIES["orange"],
    "CBE": SERIES["aqua"],
    "QUOTIENT": SERIES["yellow"],
    "CLASSICAL": SERIES["magenta"],
}


def apply() -> None:
    """Install the paper's rcParams. Recessive grid, no box, real typography."""
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
    })
