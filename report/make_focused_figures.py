"""Figures and table for report/enfocado.tex (focused comparison, Spanish).

Reads results/paper/focused_comparison_*.csv; writes report/ffigs/*.pdf and
report/ftable.tex.   Usage:  .venv/bin/python report/make_focused_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results" / "paper"
OUT = HERE / "ffigs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, GREY, GREEN = "#0072B2", "#D55E00", "#7F7F7F", "#009E73"
INK, MUTED = "#222222", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "pdf.fonttype": 42,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})

NAMES = {
    "circuit: canonical order, summary tail": "Canónico + cola resumen",
    "circuit: connected TPSA": "TPSA conectado",
    "PSE": "PSE",
    "ECFP 78 bits (width-matched)": "ECFP 78 bits",
    "ECFP 256 bits (authors')": "ECFP 256 bits",
    "ECFP 2048 bits": "ECFP 2048 bits",
    "MACCS keys": "MACCS",
    "RDKit descriptors (12)": "12 descriptores RDKit",
    "8 counts": "8 conteos simples",
}
FAM = {"circuit": (BLUE, "o"), "classical": (ORANGE, "s")}

auc = pd.read_csv(RES / "focused_comparison_auc.csv")
tests = pd.read_csv(RES / "focused_comparison_tests.csv")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_rank():
    w = auc.pivot(index="method", columns="model", values="auc_mean")
    fam = auc.drop_duplicates("method").set_index("method").family
    order = w.mean(axis=1).sort_values().index
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for i, m in enumerate(order):
        c, mk = FAM[fam[m]]
        if m == "PSE":
            c = GREEN
            ax.axhspan(i - 0.45, i + 0.45, color="#E6F4EE", zorder=0)
        ax.plot([w.loc[m, "svm"], w.loc[m, "rf"]], [i, i], color=c, lw=1.1, alpha=0.6)
        ax.scatter(w.loc[m, "svm"], i, s=24, marker=mk, facecolor="white", edgecolor=c, lw=1.2, zorder=3)
        ax.scatter(w.loc[m, "rf"], i, s=24, marker=mk, color=c, zorder=3)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    for lab, m in zip(ax.get_yticklabels(), order):
        if m == "PSE":
            lab.set_fontweight("bold")
    ax.set_xlim(0.78, 0.93)
    ax.grid(axis="x", color="#E8E8E8", lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("AUC (hueco = SVM, lleno = random forest)")
    hs = [plt.Line2D([], [], marker="o", color=BLUE, ls="", label="circuito de 12 qubits"),
          plt.Line2D([], [], marker="s", color=ORANGE, ls="", label="clásico (sin circuito)")]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.35, -0.22), ncol=2, frameon=False,
              fontsize=6.5, handletextpad=0.2, columnspacing=1.0)
    save(fig, "ranking")


def fig_forest():
    base = tests[tests.model == "svm"].set_index("method").delta_pooled_auc.sort_values()
    order = list(base.index)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
    for ax, (model, title) in zip(axes, [("svm", "SVM"), ("rf", "Random forest")]):
        t = tests[tests.model == model].set_index("method")
        for i, m in enumerate(order):
            r = t.loc[m]
            sig = r.p_bootstrap_holm < 0.05
            c = (GREEN if r.delta_pooled_auc > 0 else ORANGE) if sig else GREY
            ax.plot([r.ci_low, r.ci_high], [i, i], color=c, lw=1.5)
            ax.scatter(r.delta_pooled_auc, i, s=26, color=c if sig else "white", edgecolor=c, lw=1.3, zorder=3)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlim(-0.11, 0.11)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8)
        ax.grid(axis="x", color="#E8E8E8", lw=0.6); ax.set_axisbelow(True)
        ax.set_xlabel("AUC(PSE) $-$ AUC(método)")
        ax.text(0.99, 0.01, "PSE mejor $\\rightarrow$", transform=ax.transAxes, ha="right", va="bottom",
                color=GREEN, fontsize=6.5)
        ax.text(0.01, 0.01, "$\\leftarrow$ el otro mejor", transform=ax.transAxes, ha="left", va="bottom",
                color=ORANGE, fontsize=6.5)
    axes[0].set_yticks(range(len(order)), [NAMES[m] for m in order])
    axes[0].set_ylim(-1.2, len(order) - 0.4)
    fig.tight_layout()
    save(fig, "forest")


def table():
    w = auc.pivot(index="method", columns="model", values="auc_mean")
    sd = auc.pivot(index="method", columns="model", values="auc_sd")
    fam = auc.drop_duplicates("method").set_index("method")
    T = {m: tests[tests.model == m].set_index("method") for m in ("svm", "rf")}
    fmt = lambda v: f"{v:.3f}".replace(".", ",")

    def verdict(model, m):
        if m == "PSE":
            return "--"
        r = T[model].loc[m]
        d = f"{r.delta_pooled_auc:+.3f}".replace(".", ",").replace("-", "$-$")
        if r.p_bootstrap_holm >= 0.05:
            return f"empate ({d})"
        return f"\\textbf{{PSE gana}} ({d})" if r.delta_pooled_auc > 0 else f"\\textbf{{gana el otro}} ({d})"

    rows = []
    for m in w.mean(axis=1).sort_values(ascending=False).index:
        nm = "\\textbf{PSE}" if m == "PSE" else NAMES[m]
        rows.append(f"{nm} & {'circuito' if fam.family[m] == 'circuit' else 'clásico'} & {fam.n_features[m]} & "
                    f"{fmt(w.loc[m,'svm'])} & {fmt(w.loc[m,'rf'])} & {verdict('svm', m)} & {verdict('rf', m)} \\\\")
    head = ("\\begin{tabular}{@{}llrcccc@{}}\n\\toprule\n & & & \\multicolumn{2}{c}{AUC} & "
            "\\multicolumn{2}{c}{PSE frente al método} \\\\\n\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\n"
            "Método & tipo & col. & SVM & RF & SVM & RF \\\\\n\\midrule\n")
    (HERE / "ftable.tex").write_text(head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


fig_rank(); fig_forest(); table()
print("ok")
