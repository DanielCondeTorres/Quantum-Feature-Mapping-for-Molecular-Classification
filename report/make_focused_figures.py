"""Figures and tables for report/focused.tex (English).

Reads results/paper/focused_comparison_*.csv; writes report/ffigs/*.pdf and
report/ftable.tex, report/batable.tex.
Usage:  .venv/bin/python report/make_focused_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results" / "paper"
OUT = HERE / "ffigs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, GREY, GREEN = "#0072B2", "#D55E00", "#7F7F7F", "#009E73"
LBLUE, LORANGE = "#E3F0F8", "#FBEADF"
INK, MUTED = "#222222", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "pdf.fonttype": 42,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})

NAMES = {
    "circuit: canonical order, summary tail": "Canonical + summary tail",
    "circuit: connected TPSA": "Connected TPSA",
    "PSE": "PSE",
    "ECFP 78 bits (width-matched)": "ECFP 78 bits",
    "ECFP 256 bits (authors')": "ECFP 256 bits",
    "ECFP 2048 bits": "ECFP 2048 bits",
    "MACCS keys": "MACCS",
    "RDKit descriptors (12)": "12 RDKit descriptors",
    "8 counts": "8 simple counts",
}
auc = pd.read_csv(RES / "focused_comparison_auc.csv")
tests = pd.read_csv(RES / "focused_comparison_tests.csv")
folds = pd.read_csv(RES / "focused_comparison_fold_auc.csv")
ba = pd.read_csv(RES / "focused_comparison_bland_altman.csv")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def box(ax, cx, cy, w, h, text, edge, fill, bold=False, size=7.2):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=2",
                                fc=fill, ec=edge, lw=1.1))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else None, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=MUTED):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, shrinkA=0, shrinkB=0))


def panel_project(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 116); ax.axis("off")
    ax.set_title("(a) What is compared", loc="left", fontweight="bold", fontsize=8)
    box(ax, 50, 106, 62, 13, "1955 cleaned molecules\n(BBB permeable: yes / no)", GREY, "#F2F2F2", bold=True)
    arrow(ax, 38, 99, 28, 96, BLUE); arrow(ax, 62, 99, 72, 96, ORANGE)
    box(ax, 25, 80, 46, 22, "12-qubit circuit\nPSE, canonical,\nTPSA", BLUE, LBLUE)
    box(ax, 75, 80, 46, 22, "Classical encoding\nECFP, MACCS,\ndescriptors", ORANGE, LORANGE)
    ax.text(25, 92.8, "QUANTUM", ha="center", fontsize=6.5, color=BLUE, fontweight="bold")
    ax.text(75, 92.8, "CLASSICAL", ha="center", fontsize=6.5, color=ORANGE, fontweight="bold")
    arrow(ax, 25, 69, 25, 62, BLUE); arrow(ax, 75, 69, 75, 62, ORANGE)
    box(ax, 25, 54, 46, 14, "78 numbers\n(12 $\\langle Z\\rangle$ + 66 $\\langle ZZ\\rangle$)", BLUE, "white")
    box(ax, 75, 54, 46, 14, "8 to 2048 numbers\n(bits or counts)", ORANGE, "white")
    ax.plot([50, 50], [92, 40], color="#BBBBBB", lw=1.0, ls=(0, (4, 3)))
    arrow(ax, 25, 47, 41, 36, BLUE); arrow(ax, 75, 47, 59, 36, ORANGE)
    box(ax, 50, 29, 62, 14, "SAME classifier for all\nSVM or random forest", GREY, "#F2F2F2", bold=True)
    arrow(ax, 50, 22, 50, 15)
    box(ax, 50, 8, 84, 12, "AUC on scaffold folds, 5 seeds\n+ paired tests (bootstrap, Holm)", GREY, "#F2F2F2")


def panel_ranking(ax):
    w = auc.pivot(index="method", columns="model", values="auc_mean")
    fam = auc.drop_duplicates("method").set_index("method").family
    mean = w.mean(axis=1)
    quantum = [m for m in mean.sort_values(ascending=False).index if fam[m] == "circuit"]
    classic = [m for m in mean.sort_values(ascending=False).index if fam[m] == "classical"]
    ys, order = [], []
    y = 0.0
    for m in reversed(classic):      # bottom group
        ys.append(y); order.append(m); y += 1
    sep = y + 0.15
    y += 1.3
    for m in reversed(quantum):
        ys.append(y); order.append(m); y += 1
    for yy, m in zip(ys, order):
        c, mk = (GREEN if m == "PSE" else (BLUE if fam[m] == "circuit" else ORANGE)), ("o" if fam[m] == "circuit" else "s")
        if m == "PSE":
            ax.axhspan(yy - 0.45, yy + 0.45, color="#E6F4EE", zorder=0)
        ax.plot([w.loc[m, "svm"], w.loc[m, "rf"]], [yy, yy], color=c, lw=1.2, alpha=0.6)
        ax.scatter(w.loc[m, "svm"], yy, s=26, marker=mk, facecolor="white", edgecolor=c, lw=1.3, zorder=3)
        ax.scatter(w.loc[m, "rf"], yy, s=26, marker=mk, color=c, zorder=3)
    ax.set_yticks(ys, [NAMES[m] for m in order])
    for lab, m in zip(ax.get_yticklabels(), order):
        if m == "PSE":
            lab.set_fontweight("bold")
    ax.axhline(sep, color=INK, lw=1.2)
    ax.set_xlim(0.78, 0.93)
    ax.set_ylim(-0.7, y - 0.3)
    xl = ax.get_xlim()
    ax.text(0.9285, sep + 0.35, "QUANTUM CIRCUIT  ▲", ha="right", va="bottom", color=BLUE, fontsize=7, fontweight="bold")
    ax.text(0.9285, sep - 0.25, "CLASSICAL, no circuit  ▼", ha="right", va="top", color=ORANGE, fontsize=7, fontweight="bold")
    ax.grid(axis="x", color="#E8E8E8", lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("AUC  (open = SVM, filled = random forest)")
    ax.set_title("(b) Results", loc="left", fontweight="bold", fontsize=8)


def fig_overview():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.7), gridspec_kw={"width_ratios": [1.0, 1.1]})
    panel_project(a); panel_ranking(b)
    fig.tight_layout(w_pad=1.5)
    save(fig, "overview")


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
        ax.set_xlabel("AUC(PSE) $-$ AUC(method)")
        ax.text(0.99, 0.01, "PSE better $\\rightarrow$", transform=ax.transAxes, ha="right", va="bottom",
                color=GREEN, fontsize=6.5)
        ax.text(0.01, 0.01, "$\\leftarrow$ other better", transform=ax.transAxes, ha="left", va="bottom",
                color=ORANGE, fontsize=6.5)
    axes[0].set_yticks(range(len(order)), [NAMES[m] for m in order])
    axes[0].set_ylim(-1.2, len(order) - 0.4)
    fig.tight_layout()
    save(fig, "forest")


def fig_ba(model, name):
    methods = [m for m in tests[tests.model == model].sort_values("delta_pooled_auc", ascending=False).method]
    f = folds[folds.model == model].pivot(index="split", columns="method", values="auc")
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.8), sharey=True)
    ylim = 0.115
    for ax, m in zip(axes.ravel(), methods):
        mean = (f["PSE"] + f[m]) / 2
        diff = f["PSE"] - f[m]
        r = ba[(ba.model == model) & (ba.method == m)].iloc[0]
        ax.scatter(mean, diff, s=9, color=BLUE, alpha=0.7, edgecolor="none")
        ax.axhline(0, color=INK, lw=0.8)
        ax.axhline(r.bias, color=GREEN if r.bias > 0 else ORANGE, lw=1.4)
        for lim in (r.loa_low, r.loa_high):
            ax.axhline(lim, color=GREY, lw=0.9, ls="--")
        short = NAMES[m].replace("Canonical + summary tail", "Canon.+tail").replace("12 RDKit descriptors", "12 descriptors")
        ax.set_title(f"vs {short}\nbias {r.bias:+.3f}".replace("-", "\u2212"), loc="left", fontsize=6.8,
                     fontweight="bold", color=GREEN if r.bias > 0 else ORANGE)
        ax.set_ylim(-ylim, ylim)
        ax.grid(color="#EEEEEE", lw=0.5); ax.set_axisbelow(True)
        ax.tick_params(labelsize=6)
    for ax in axes[:, 0]:
        ax.set_ylabel("PSE $-$ method (AUC)", fontsize=6.8)
    for ax in axes[1]:
        ax.set_xlabel("mean AUC of the pair", fontsize=6.8)
    fig.tight_layout(h_pad=0.8, w_pad=0.4)
    save(fig, name)


def tables():
    w = auc.pivot(index="method", columns="model", values="auc_mean")
    fam = auc.drop_duplicates("method").set_index("method")
    T = {m: tests[tests.model == m].set_index("method") for m in ("svm", "rf")}

    def verdict(model, m):
        if m == "PSE":
            return "--"
        r = T[model].loc[m]
        d = f"{r.delta_pooled_auc:+.3f}".replace("-", "$-$")
        if r.p_bootstrap_holm >= 0.05:
            return f"tie ({d})"
        return f"\\textbf{{PSE wins}} ({d})" if r.delta_pooled_auc > 0 else f"\\textbf{{other wins}} ({d})"

    quantum = [m for m in w.mean(axis=1).sort_values(ascending=False).index if fam.family[m] == "circuit"]
    classic = [m for m in w.mean(axis=1).sort_values(ascending=False).index if fam.family[m] == "classical"]
    rows = []

    def row(m, kind):
        nm = "\\textbf{PSE}" if m == "PSE" else NAMES[m]
        rows.append(f"{nm} & {kind} & {fam.n_features[m]} & {w.loc[m,'svm']:.3f} & {w.loc[m,'rf']:.3f} & "
                    f"{verdict('svm', m)} & {verdict('rf', m)} \\\\")
    for m in quantum:
        row(m, "quantum")
    rows.append("\\midrule")
    for m in classic:
        row(m, "classical")
    head = ("\\begin{tabular}{@{}llrcccc@{}}\n\\toprule\n & & & \\multicolumn{2}{c}{AUC} & "
            "\\multicolumn{2}{c}{PSE against the method} \\\\\n\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\n"
            "Method & type & feat. & SVM & RF & SVM & RF \\\\\n\\midrule\n")
    (HERE / "ftable.tex").write_text(head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # Bland-Altman summary (trend r = correlation of pair mean with difference, from the fold CSV)
    rows = []
    order = tests[tests.model == "svm"].sort_values("delta_pooled_auc", ascending=False).method
    piv = {m: folds[folds.model == m].pivot(index="split", columns="method", values="auc") for m in ("svm", "rf")}

    def sgn(v, d=3):
        return f"{v:+.{d}f}".replace("-", "$-$")

    for m in order:
        cells = []
        for model in ("svm", "rf"):
            r = ba[(ba.model == model) & (ba.method == m)].iloc[0]
            p = piv[model]
            trend = float(((p["PSE"] + p[m]) / 2).corr(p["PSE"] - p[m]))
            cells.append(f"{sgn(r.bias)} & [{sgn(r.loa_low)}, {sgn(r.loa_high)}] & {100*r.share_a_better:.0f}\\% & {sgn(trend, 2)}")
        rows.append(NAMES[m] + " & " + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{@{}lrcrrrcrr@{}}\n\\toprule\n & \\multicolumn{4}{c}{SVM} & \\multicolumn{4}{c}{Random forest} \\\\\n"
            "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}\nPSE $-$ method & bias & 95\\% limits & PSE$>$ & $r$ & bias & 95\\% limits & PSE$>$ & $r$ \\\\\n\\midrule\n")
    (HERE / "batable.tex").write_text(head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


fig_overview(); fig_forest(); fig_ba("svm", "ba_svm"); fig_ba("rf", "ba_rf"); tables()
print("ok")
