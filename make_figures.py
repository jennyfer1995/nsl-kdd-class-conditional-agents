"""Draw Figures 2 and 3 of the paper from the CSV files written by run_experiments.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path(".")
plt.rcParams.update({"font.family": "serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
INK, MUTE, BLUE, LIGHT = "#222222", "#6b6b6b", "#2a5d9f", "#dfe8f3"


def fig_jaccard():
    jac = pd.read_csv(RES / "table2_jaccard.csv").set_index("pair").jaccard
    lab = ["DoS", "Probe", "R2L", "U2R", "Global"]
    M = np.ones((5, 5))
    for i, a in enumerate(lab):
        for j, b in enumerate(lab):
            if i != j:
                key = f"{a} vs. {b}" if f"{a} vs. {b}" in jac else f"{b} vs. {a}"
                M[i, j] = jac[key]
    fig, ax = plt.subplots(figsize=(3.9, 3.3))
    im = ax.imshow(np.ma.array(M, mask=np.eye(5, dtype=bool)), cmap="Blues", vmin=0.45, vmax=0.9)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, "—" if i == j else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color=MUTE if i == j else ("white" if M[i, j] > 0.74 else INK))
    ax.set_xticks(range(5), lab)
    ax.set_yticks(range(5), lab)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, fraction=0.046, pad=0.04)
    cb.set_label("Jaccard similarity (k = 35)")
    cb.outline.set_visible(False)
    fig.savefig(RES / "fig2_jaccard.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_results():
    t4 = pd.read_csv(RES / "table4_architecture_progression.csv")
    t5 = pd.read_csv(RES / "table5_bootstrap.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.0, 3.0), gridspec_kw={"width_ratios": [1.2, 1]})
    vals = t4.macro_f1.to_numpy()
    names = ["Tier 1 best", "Flat\nensemble", "Agentic v1\n(narrow)", "Hybrid v2"]
    a.bar(range(len(vals)), vals, color=["#9a9a9a", "#c8c8c8", LIGHT, BLUE], edgecolor=INK, lw=0.6, width=0.62)
    for i, v in enumerate(vals):
        a.text(i, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    a.set_xticks(range(len(vals)), names, fontsize=7.5)
    lo = np.floor((vals.min() - 0.02) * 100) / 100
    a.set_ylim(lo, vals.max() + 0.012)
    a.set_ylabel("5-class macro-F1 (KDDTest+)")
    a.yaxis.grid(True, color="#e6e6e6", lw=0.6)
    a.set_axisbelow(True)
    a.set_title("(a) Architecture comparison", fontsize=9, loc="left")
    for i, r in t5.iterrows():
        b.plot([r.ci_low, r.ci_high], [i, i], color=INK, lw=1.4)
        b.plot(r.mean_delta, i, "o", color=BLUE, ms=7, mec="white", mew=1.5)
        b.text(r.mean_delta, i + 0.22, f"{r.mean_delta:+.4f}  [{r.ci_low:+.3f}, {r.ci_high:+.3f}]", ha="center", fontsize=7.5)
    b.axvline(0, color=MUTE, lw=0.8, ls="--")
    b.set_yticks(range(len(t5)), [c.replace(" vs. ", " - ") for c in t5.comparison], fontsize=8)
    b.set_ylim(-0.6, len(t5) - 0.4)
    b.set_xlabel("Δ macro-F1 (mean, 95% bootstrap CI, n = 500)")
    b.set_title("(b) Paired bootstrap on KDDTest+", fontsize=9, loc="left")
    b.xaxis.grid(True, color="#e6e6e6", lw=0.6)
    b.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RES / "fig3_results.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_jaccard()
    fig_results()
    print("Figures written to the repository folder.")
