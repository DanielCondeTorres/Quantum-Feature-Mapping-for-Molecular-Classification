"""Figuras del informe explicativo (report/informe.tex).

Lee solo los CSV de results/paper/ y escribe PDF vectoriales en report/figs/.
Uso:  PYTHONPATH=. .venv/bin/python report/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "paper"
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)

# Paleta Okabe-Ito (segura para daltonismo); la familia tambien va en la forma.
BLUE, ORANGE, GREY, GREEN, RED = "#0072B2", "#D55E00", "#7F7F7F", "#009E73", "#B2182B"
INK, MUTED = "#222222", "#666666"
FAMILY = {"circuit": (BLUE, "o", "Circuito cuántico (78 momentos)"),
          "classical": (ORANGE, "s", "Clásico"),
          "control": (GREY, "D", "Control (parámetros sin circuito)")}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#999999",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.titleweight": "bold", "axes.titlesize": 10, "axes.titlelocation": "left",
    "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("ok", name)


NAMES = {  # nombres cortos en castellano
    "circuit: authors', canonical order": "Circuito de los autores (orden canónico)",
    "circuit: canonical order, summary tail": "Canónico + cola resumen",
    "circuit: CBE": "CBE (esqueleto conectado)",
    "circuit: scaffold core": "Núcleo del scaffold",
    "circuit: central atoms": "Átomos centrales",
    "circuit: connected TPSA": "TPSA conectado",
    "PSE": "PSE (propuesta)",
    "ECFP 78 bits (width-matched)": "ECFP 78 bits (mismo ancho)",
    "ECFP 256 bits (authors')": "ECFP 256 bits (clásico de los autores)",
    "ECFP 2048 bits": "ECFP 2048 bits",
    "MACCS keys": "MACCS",
    "RDKit descriptors (12)": "12 descriptores RDKit",
    "8 counts": "8 conteos simples",
    "control: canonical gate angles": "Ángulos canónicos sin circuito",
    "control: PSE 57 parameters": "57 parámetros de PSE sin circuito",
}

auc = pd.read_csv(RES / "invariant_comparison_auc.csv")
tests = pd.read_csv(RES / "invariant_comparison_tests.csv")
inv = pd.read_csv(RES / "invariant_comparison_invariance.csv")
faith = pd.read_csv(RES / "faithful_original.csv")


# --- 1. Embudo de limpieza ---------------------------------------------------
def fig_funnel():
    steps = [("Filas del CSV original", 2050, ""),
             ("Tras quitar 11 SMILES inválidos", 2039, "−11"),
             ("Tras quitar 22 filas con etiquetas contradictorias", 2017, "−22"),
             ("Tras quitar 62 duplicados", 1955, "−62")]
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    ys = np.arange(len(steps))[::-1]
    for y, (lab, n, d) in zip(ys, steps):
        ax.barh(y, n, color=BLUE if n == 1955 else "#9CC3DD", height=0.62)
        ax.text(n - 25, y, f"{n}", va="center", ha="right", color="white" if n == 1955 else INK,
                fontweight="bold")
        if d:
            ax.text(n + 20, y, d, va="center", ha="left", color=RED, fontweight="bold")
    ax.set_yticks(ys, [s[0] for s in steps])
    ax.set_xlim(0, 2250)
    ax.set_xlabel("moléculas")
    ax.text(1955 / 2, ys[-1] - 0.62, "1955 moléculas finales: 1494 permeables (76 %) y 461 no permeables (24 %)",
            ha="center", va="top", fontsize=8, color=MUTED)
    ax.set_ylim(-1.1, 3.5)
    save(fig, "f1_limpieza")


# --- 2. El orden del SMILES (la fuga) ---------------------------------------
def fig_order():
    f = faith[faith.block == "full 78"].set_index(["order", "variant"]).auc_mean
    pse = 0.8453
    rows = [  # (etiqueta, auc, tipo)
        ("Circuito de los autores", f[("canonical", "notebook")], "honest"),
        ("Autores con cola resumen", f[("canonical", "global")], "honest"),
        ("PSE (propuesta)", pse, "pse"),
        ("Circuito de los autores", f[("source", "notebook")], "leak"),
        ("Autores con cola resumen", f[("source", "global")], "leak"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ys = [5.6, 4.6, 3.6, 1.6, 0.6]
    for y, (lab, v, kind) in zip(ys, rows):
        if kind == "leak":
            ax.barh(y, v, color="white", edgecolor=GREY, hatch="////", height=0.6, linewidth=1)
        else:
            ax.barh(y, v, color=GREEN if kind == "pse" else BLUE, height=0.6)
        ax.text(v + 0.004, y, f"{v:.3f}", va="center", color=INK, fontweight="bold" if kind == "pse" else None)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0.5, 0.95)
    ax.set_xlabel("AUC (SVM, folds por scaffold, media de 5 semillas)")
    ax.axhline(2.6, color="#CCCCCC", lw=1)
    ax.text(0.505, 6.35, "Átomos en orden canónico (válido)", fontsize=8, color=MUTED, fontweight="bold")
    ax.text(0.505, 2.35, "Átomos en el orden del CSV depositado (fuga de etiquetas)", fontsize=8, color=GREY,
            fontweight="bold", va="center")
    ax.set_ylim(0, 6.7)
    save(fig, "f2_orden")


# --- 3. Ranking de 15 metodos -------------------------------------------------
def fig_ranking():
    w = auc.pivot(index="method", columns="model", values="auc_mean")
    fam = auc.drop_duplicates("method").set_index("method").family
    order = w.mean(axis=1).sort_values().index
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for i, m in enumerate(order):
        c, mk, _ = FAMILY[fam[m]]
        if m == "PSE":
            c = GREEN
            ax.axhspan(i - 0.45, i + 0.45, color="#E6F4EE", zorder=0)
        ax.plot([w.loc[m, "svm"], w.loc[m, "rf"]], [i, i], color=c, lw=1.4, alpha=0.6, zorder=1)
        ax.scatter(w.loc[m, "svm"], i, s=42, marker=mk, facecolor="white", edgecolor=c, linewidth=1.6, zorder=2)
        ax.scatter(w.loc[m, "rf"], i, s=42, marker=mk, color=c, zorder=3)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    for lab, m in zip(ax.get_yticklabels(), order):
        if m == "PSE":
            lab.set_fontweight("bold")
    ax.set_xlim(0.72, 0.93)
    ax.set_xlabel("AUC (folds por scaffold, 5 semillas)")
    ax.grid(axis="x", color="#E5E5E5", lw=0.7)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", color=GREY, mfc="white", ls="", mew=1.5, label="SVM (hueco)"),
               plt.Line2D([], [], marker="o", color=GREY, ls="", label="Random forest (lleno)")]
    handles += [plt.Line2D([], [], marker=v[1], color=GREEN if k == "circuit" and False else v[0], ls="",
                           label=v[2]) for k, v in FAMILY.items()]
    handles.append(plt.Line2D([], [], marker="o", color=GREEN, ls="", label="PSE"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=3, fontsize=7.5, frameon=False)
    save(fig, "f3_ranking")


# --- 4. Diferencias frente a PSE (bosque) -----------------------------------
def fig_forest():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.6), sharey=True)
    base = tests[tests.model == "svm"].set_index("method").delta_pooled_auc.sort_values()
    order = [m for m in base.index]
    for ax, (model, title) in zip(axes, [("svm", "SVM"), ("rf", "Random forest")]):
        t = tests[tests.model == model].set_index("method")
        for i, m in enumerate(order):
            r = t.loc[m]
            sig = r.p_bootstrap_holm < 0.05
            c = GREEN if r.delta_pooled_auc > 0 else ORANGE
            if not sig:
                c = GREY
            ax.plot([r.ci_low, r.ci_high], [i, i], color=c, lw=1.6)
            ax.scatter(r.delta_pooled_auc, i, s=38, color=c if sig else "white", edgecolor=c, linewidth=1.5, zorder=3)
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_title(title)
        ax.set_xlim(-0.11, 0.15)
        ax.grid(axis="x", color="#E5E5E5", lw=0.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("AUC(PSE) − AUC(método)", labelpad=2)
        ax.text(0.99, -0.2, "PSE mejor →", ha="right", fontsize=7.5, color=GREEN, va="top", transform=ax.transAxes)
        ax.text(0.01, -0.2, "← el otro mejor", ha="left", fontsize=7.5, color=ORANGE, va="top", transform=ax.transAxes)
    axes[0].set_yticks(range(len(order)), [NAMES[m] for m in order])
    axes[0].set_ylim(-0.7, len(order) - 0.4)
    fig.text(0.5, -0.09, "Punto relleno = diferencia significativa (bootstrap por scaffolds, Holm p < 0,05). "
             "Hueco gris = no se distingue de PSE.", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, "f4_bosque")


# --- 5. Dos tests que no coinciden --------------------------------------------
def fig_pvalues():
    fig, ax = plt.subplots(figsize=(4.9, 4.3))
    floor, yfloor = 1e-6, 5e-4   # el bootstrap con 2000 remuestreos no resuelve p < 1/2000
    for model, mk in [("svm", "o"), ("rf", "^")]:
        t = tests[tests.model == model]
        x = np.clip(t.p_wilcoxon_holm, floor, 1)
        y = np.clip(t.p_bootstrap_holm, yfloor, 1)
        ax.scatter(x, y, marker=mk, s=34, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.5,
                   label={"svm": "SVM", "rf": "Random forest"}[model])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(floor / 2, 2); ax.set_ylim(yfloor / 2, 12)
    ax.plot([yfloor, 1], [yfloor, 1], color=GREY, lw=0.8, ls="--")
    ax.axhline(0.05, color=RED, lw=0.8); ax.axvline(0.05, color=RED, lw=0.8)
    ax.fill_between([floor / 2, 0.05], 0.05, 12, color="#FBE9E7", zorder=0)
    ax.text(floor, 4.5, "Wilcoxon: «significativo»\nBootstrap: «no se puede decir»", fontsize=8, color=RED, va="center")
    ax.set_xlabel("p de Wilcoxon (25 folds, corregido Holm)")
    ax.set_ylabel("p del bootstrap por scaffolds (Holm)\n(suelo = «menor que 0,0005»)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, fontsize=8)
    ax.set_title("Wilcoxon es optimista")
    save(fig, "f5_p_valores")


# --- 6. Invarianza ----------------------------------------------------------------
def fig_invariance():
    d = inv.copy()
    d["name"] = d.method.map(lambda m: NAMES.get(m, "Orden del CSV depositado (control negativo)"))
    d = d.sort_values("max_relative_change")
    floor = 1e-17
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (_, r) in enumerate(d.iterrows()):
        v = max(r.max_relative_change, floor)
        c = GREEN if r.invariant else RED
        ax.scatter(v, i, s=40, color=c, zorder=3)
        ax.plot([floor, v], [i, i], color=c, lw=0.8, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlim(floor / 3, 3)
    ax.set_yticks(range(len(d)), d.name)
    ax.axvline(1e-8, color=INK, lw=0.8, ls="--")
    ax.text(1e-8, len(d) - 0.2, " umbral 1e-8", fontsize=7.5, color=MUTED, va="bottom")
    ax.set_xticks([1e-17, 1e-14, 1e-11, 1e-8, 1e-5, 1e-2, 1])
    ax.set_xticklabels(["0 exacto", "1e-14", "1e-11", "1e-8", "1e-5", "1e-2", "1"])
    ax.set_xlabel("máximo cambio relativo de las features al renumerar los átomos")
    ax.grid(axis="x", color="#E5E5E5", lw=0.7); ax.set_axisbelow(True)
    save(fig, "f6_invarianza")


# --- 7. Que bloque aporta (con la cola del autor y con la cola resumen) --------
def fig_blocks():
    f = faith[faith.order == "canonical"]
    blocks = ["full 78", "backbone 55", "summary 23"]
    labels = ["Los 78 momentos", "Solo el esqueleto (55)", "Solo los 2 qubits resumen (23)"]
    variants = [("notebook", "Cola del circuito de los autores", BLUE), ("global", "Cola resumen (la de este trabajo)", GREEN)]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    h = 0.36
    for j, (v, vl, c) in enumerate(variants):
        for i, b in enumerate(blocks):
            val = f[(f.variant == v) & (f.block == b)].auc_mean.iloc[0]
            y = i + (j - 0.5) * h * -1
            ax.barh(y, val, height=h * 0.92, color=c, label=vl if i == 0 else None)
            ax.text(val + 0.004, y, f"{val:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(3), labels)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 0.86)
    ax.set_xlabel("AUC (SVM, orden canónico)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=8)
    save(fig, "f7_bloques")


# --- 8. Veredicto en una pasada ---------------------------------------------------
def fig_verdict():
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    t = tests.copy()
    meths = list(tests[tests.model == "svm"].sort_values("delta_pooled_auc").method)
    for j, model in enumerate(["svm", "rf"]):
        tt = t[t.model == model].set_index("method")
        for i, m in enumerate(meths):
            r = tt.loc[m]
            sig = r.p_bootstrap_holm < 0.05
            if sig and r.delta_pooled_auc > 0:
                col, txt = GREEN, "PSE gana"
            elif sig:
                col, txt = ORANGE, "Gana el otro"
            else:
                col, txt = "#EEEEEE", "sin diferencia"
            ax.add_patch(plt.Rectangle((j, i - 0.42), 0.94, 0.84, color=col))
            ax.text(j + 0.47, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if col != "#EEEEEE" else MUTED, fontweight="bold" if col != "#EEEEEE" else None)
    ax.set_xlim(0, 2); ax.set_ylim(-0.6, len(meths) - 0.4)
    ax.set_yticks(range(len(meths)), [NAMES[m] for m in meths])
    ax.set_xticks([0.47, 1.47], ["SVM", "Random forest"])
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, "f8_veredicto")


for fn in (fig_funnel, fig_order, fig_ranking, fig_forest, fig_pvalues, fig_invariance, fig_blocks, fig_verdict):
    fn()


# --- Tabla LaTeX con los AUC --------------------------------------------------
def table_auc():
    w = auc.pivot(index="method", columns="model", values="auc_mean")
    sd = auc.pivot(index="method", columns="model", values="auc_sd")
    fam = auc.drop_duplicates("method").set_index("method")
    nf = fam.n_features
    order = w.mean(axis=1).sort_values(ascending=False).index
    famname = {"circuit": "circuito", "classical": "clásico", "control": "control"}
    lines = []
    for m in order:
        name = NAMES[m]
        if m == "PSE":
            name = r"\textbf{PSE (propuesta)}"
        nums = (f"{w.loc[m, 'svm']:.3f} $\\pm$ {sd.loc[m, 'svm']:.3f} & "
                f"{w.loc[m, 'rf']:.3f} $\\pm$ {sd.loc[m, 'rf']:.3f} \\\\").replace(".", ",")
        lines.append(f"{name} & {famname[fam.family[m]]} & {nf[m]} & {nums}")
    head = ("\\begin{tabular}{llrcc}\n\\toprule\n"
            "Método & tipo & columnas & SVM & Random forest \\\\\n\\midrule\n")
    (Path(__file__).resolve().parent / "tabla_auc.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    print("ok tabla_auc")


table_auc()
