"""Figures and table for the short English comparison paper (report/comparison.tex).

Reads results/paper/*.csv, writes report/pfigs/*.pdf and report/ptable.tex.
Usage:  .venv/bin/python report/make_paper_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "paper"
HERE = Path(__file__).resolve().parent
OUT = HERE / "pfigs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, GREY, GREEN, RED = "#0072B2", "#D55E00", "#7F7F7F", "#009E73", "#B2182B"
INK, MUTED = "#222222", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "pdf.fonttype": 42,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})

NAMES = {
    "circuit: authors', canonical order": "Authors' circuit",
    "circuit: canonical order, summary tail": "Canonical + summary tail",
    "circuit: CBE": "CBE",
    "circuit: scaffold core": "Scaffold core",
    "circuit: central atoms": "Central atoms",
    "circuit: connected TPSA": "Connected TPSA",
    "PSE": "PSE (ours)",
    "ECFP 78 bits (width-matched)": "ECFP 78 bits",
    "ECFP 256 bits (authors')": "ECFP 256 bits",
    "ECFP 2048 bits": "ECFP 2048 bits",
    "MACCS keys": "MACCS",
    "RDKit descriptors (12)": "12 RDKit descriptors",
    "8 counts": "8 simple counts",
    "control: canonical gate angles": "Gate angles, no circuit",
    "control: PSE 57 parameters": "PSE 57 params, no circuit",
}
FAM = {"circuit": (BLUE, "o"), "classical": (ORANGE, "s"), "control": (GREY, "D")}

auc = pd.read_csv(RES / "invariant_comparison_auc.csv")
tests = pd.read_csv(RES / "invariant_comparison_tests.csv")
faith = pd.read_csv(RES / "faithful_original.csv")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_leak():
    f = faith[faith.block == "full 78"].set_index(["order", "variant"]).auc_mean
    pse = auc[(auc.method == "PSE") & (auc.model == "svm")].auc_mean.iloc[0]
    rows = [("Authors' circuit", f[("canonical", "notebook")], "ok"),
            ("Canonical + summary tail", f[("canonical", "global")], "ok"),
            ("PSE", pse, "pse"),
            ("Authors' circuit", f[("source", "notebook")], "leak"),
            ("Summary tail", f[("source", "global")], "leak")]
    ys = [5.4, 4.4, 3.4, 1.4, 0.4]
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for y, (lab, v, k) in zip(ys, rows):
        if k == "leak":
            ax.barh(y, v, height=0.62, color="white", edgecolor=GREY, hatch="////", lw=0.8)
        else:
            ax.barh(y, v, height=0.62, color=GREEN if k == "pse" else BLUE)
        ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontweight="bold" if k == "pse" else None)
    ax.axhline(2.4, color="#CCCCCC", lw=0.8)
    ax.text(0.505, 6.15, "Canonical atom order (valid)", color=MUTED, fontweight="bold", fontsize=7)
    ax.text(0.505, 2.15, "Deposited CSV order (label leak)", color=GREY, fontweight="bold", fontsize=7, va="center")
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0.5, 0.96); ax.set_ylim(0, 6.5)
    ax.set_xlabel("AUC (SVM, scaffold folds)")
    save(fig, "leak")


def fig_rank():
    w = auc.pivot(index="method", columns="model", values="auc_mean")
    fam = auc.drop_duplicates("method").set_index("method").family
    order = w.mean(axis=1).sort_values().index
    fig, ax = plt.subplots(figsize=(3.4, 3.5))
    for i, m in enumerate(order):
        c, mk = FAM[fam[m]]
        if m == "PSE":
            c = GREEN
            ax.axhspan(i - 0.45, i + 0.45, color="#E6F4EE", zorder=0)
        ax.plot([w.loc[m, "svm"], w.loc[m, "rf"]], [i, i], color=c, lw=1.1, alpha=0.6)
        ax.scatter(w.loc[m, "svm"], i, s=22, marker=mk, facecolor="white", edgecolor=c, lw=1.2, zorder=3)
        ax.scatter(w.loc[m, "rf"], i, s=22, marker=mk, color=c, zorder=3)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    for lab, m in zip(ax.get_yticklabels(), order):
        if m == "PSE":
            lab.set_fontweight("bold")
    ax.set_xlim(0.72, 0.93)
    ax.grid(axis="x", color="#E8E8E8", lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("AUC (open = SVM, filled = random forest)")
    hs = [plt.Line2D([], [], marker="o", color=BLUE, ls="", label="quantum circuit"),
          plt.Line2D([], [], marker="s", color=ORANGE, ls="", label="classical"),
          plt.Line2D([], [], marker="D", color=GREY, ls="", label="control")]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.35, -0.2), ncol=3, frameon=False, fontsize=6.5,
              handletextpad=0.2, columnspacing=0.8)
    save(fig, "ranking")


def fig_forest():
    base = tests[tests.model == "svm"].set_index("method").delta_pooled_auc.sort_values()
    order = list(base.index)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, (model, title) in zip(axes, [("svm", "SVM"), ("rf", "Random forest")]):
        t = tests[tests.model == model].set_index("method")
        for i, m in enumerate(order):
            r = t.loc[m]
            sig = r.p_bootstrap_holm < 0.05
            c = (GREEN if r.delta_pooled_auc > 0 else ORANGE) if sig else GREY
            ax.plot([r.ci_low, r.ci_high], [i, i], color=c, lw=1.4)
            ax.scatter(r.delta_pooled_auc, i, s=24, color=c if sig else "white", edgecolor=c, lw=1.3, zorder=3)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlim(-0.11, 0.15)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8)
        ax.grid(axis="x", color="#E8E8E8", lw=0.6); ax.set_axisbelow(True)
        ax.set_xlabel("AUC(PSE) $-$ AUC(method)")
        ax.text(0.99, 0.01, "PSE better $\\rightarrow$", transform=ax.transAxes, ha="right", va="bottom",
                color=GREEN, fontsize=6.5)
        ax.text(0.01, 0.01, "$\\leftarrow$ other better", transform=ax.transAxes, ha="left", va="bottom",
                color=ORANGE, fontsize=6.5)
    axes[0].set_yticks(range(len(order)), [NAMES[m] for m in order]); axes[0].set_ylim(-1.2, len(order) - 0.4)
    fig.tight_layout()
    save(fig, "forest")


def table():
    w = auc.pivot(index="method", columns="model", values="auc_mean")
    sd = auc.pivot(index="method", columns="model", values="auc_sd")
    fam = auc.drop_duplicates("method").set_index("method")
    T = {m: tests[tests.model == m].set_index("method") for m in ("svm", "rf")}

    def verdict(model, m):
        if m == "PSE":
            return "--"
        r = T[model].loc[m]
        if r.p_bootstrap_holm >= 0.05:
            return "tie"
        return "PSE" if r.delta_pooled_auc > 0 else "\\textbf{other}"

    fn = {"circuit": "circuit", "classical": "classical", "control": "control"}
    rows = []
    for m in w.mean(axis=1).sort_values(ascending=False).index:
        nm = NAMES[m].replace("(ours)", "").strip()
        nm = "\\textbf{PSE}" if m == "PSE" else nm
        rows.append(f"{nm} & {fn[fam.family[m]]} & {w.loc[m,'svm']:.3f} & {w.loc[m,'rf']:.3f} & "
                    f"{verdict('svm', m)} & {verdict('rf', m)} \\\\")
    head = ("\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n & & \\multicolumn{2}{c}{AUC} & \\multicolumn{2}{c}{vs PSE} \\\\\n"
            "\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\nMethod & type & SVM & RF & SVM & RF \\\\\n\\midrule\n")
    (HERE / "ptable.tex").write_text(head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


fig_leak(); fig_rank(); fig_forest(); table()
print("ok")
