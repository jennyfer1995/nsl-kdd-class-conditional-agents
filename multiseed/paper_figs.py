"""Figures for the IJIT manuscript (vector PDF). Usage: python paper_figs.py OUTDIR FIGDIR"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import confusion_matrix, f1_score

o, fd = Path(sys.argv[1]), Path(sys.argv[2]); fd.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9, "savefig.bbox": "tight"})
CL = ["Normal", "DoS", "Probe", "R2L", "U2R"]; SEEDS = [42, 1, 2, 3, 4]
DARK, MID, LIGHT, RUST, GREY = "#0C447C", "#378ADD", "#B5D4F4", "#993C1D", "#888780"

# ---- Fig 1 architecture
fig, ax = plt.subplots(figsize=(7.4, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(-1, 49); ax.axis("off")
def box(x, y, w, h, txt, fc="white", fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0", fc=fc, ec="#2C2C2A", lw=.7))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, linespacing=1.25)
def arr(x1, y1, x2, y2, c="#2C2C2A"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=.7, color=c, shrinkA=0, shrinkB=0, mutation_scale=7))
box(0.5, 19, 13.5, 12, "NSL-KDD\nKDDTrain+\none-hot +\nmin-max scaled")
box(17.5, 19, 18, 12, "Feature Reasoning\nAgent\nper-class MI,\ntop-$k$ features\n($k$ chosen\non validation)", fc="#E6F1FB", fs=6.3)
ys = [43, 35, 27, 19, 11]
for c, y in zip(CL, ys):
    box(40, y - 3, 21, 6, f"{c} agent\nOvR XGBoost on $F_{{\\mathrm{{{c}}}}}$")
    arr(35.9, 25, 39.6, y); arr(61.4, y, 66.6, 25)
box(40, -0.5, 21, 6, "Global XGBoost\n(all features)", fc="#F1EFE8")
ax.plot([7.25, 7.25], [18.6, 2.3], color=GREY, lw=.7); arr(7.25, 2.3, 39.6, 2.3, GREY); arr(61.4, 2.3, 74, 17.6)
box(67, 18, 18, 14, "Decision Agent\n$p_{hyb}=\\alpha\\,\\tilde{p}_{narrow}$\n$+\\,(1-\\alpha)\\,p_{global}$\n($\\alpha$ chosen\non validation)", fc="#E6F1FB")
box(88.5, 19, 11, 12, "Predicted\nclass +\nclass-specific\nrationale")
arr(14.4, 25, 17.6, 25); arr(85.4, 25, 88.1, 25)
fig.savefig(fd / "fig1_architecture.pdf"); plt.close(fig)

# ---- Fig 2 Jaccard heatmap
J = pd.read_csv(o / "T8_jaccard_k35.csv", index_col=0)
fig, ax = plt.subplots(figsize=(3.6, 3.1))
im = ax.imshow(J.values, cmap="Blues", vmin=0.4, vmax=1)
ax.set_xticks(range(6), J.columns, rotation=40, ha="right"); ax.set_yticks(range(6), J.index)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{J.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if J.values[i, j] > .8 else "black")
fig.colorbar(im, ax=ax, fraction=.046, pad=.04, label="Jaccard similarity")
fig.savefig(fd / "fig2_jaccard.pdf"); plt.close(fig)

# ---- per-seed macro-F1 for all models incl. flat ensemble and validation-selected hybrid
def scores(split):
    rec = {}
    for s in SEEDS:
        z = np.load(o / f"proba_t5_s{s}.npz"); y = z["y_test" if split == "test" else "y_21"]
        for m in [k.split("__")[0] for k in z.files if k.endswith("__" + split)]:
            rec.setdefault(m, []).append(f1_score(y, z[f"{m}__{split}"].argmax(1), average="macro"))
        fe = np.mean([z[f"{m}__{split}"] for m in ("DecisionTree", "RandomForest", "XGBoost")], 0).argmax(1)
        rec.setdefault("Flat ensemble", []).append(f1_score(y, fe, average="macro"))
        ks = json.load(open(o / f"ksel_s{s}.json"))["k_selected"]
        zk = np.load(o / f"proba_k{ks}_s{s}.npz")
        rec.setdefault("Hybrid (val.-selected $k$)", []).append(f1_score(zk["y_test" if split == "test" else "y_21"], zk["hyb_" + split].argmax(1), average="macro"))
    return rec
S_te, S_21 = scores("test"), scores("21")
names = {"GaussianNB": "Gaussian NB", "LinearSVM": "Linear SVM", "KNN": "k-NN", "DecisionTree": "Decision Tree", "RandomForest": "Random Forest",
         "LightGBM": "LightGBM", "XGBoost": "XGBoost", "XGBoost-W": "XGBoost (weighted)", "Flat ensemble": "Flat ensemble",
         "Agentic v1": "Agentic v1 ($k$=35)", "Hybrid v2": "Hybrid ($k$=35)", "Hybrid (val.-selected $k$)": "Hybrid (val.-selected $k$)"}
order = list(names)
fig, ax = plt.subplots(figsize=(7.2, 3.0)); x = np.arange(len(order)); w = .38
for off, S, lab, col in [(-w / 2, S_te, "KDDTest+", DARK), (w / 2, S_21, "KDDTest-21", LIGHT)]:
    ax.bar(x + off, [np.mean(S[m]) for m in order], w, yerr=[np.std(S[m], ddof=1) if len(S[m]) > 1 else 0 for m in order],
           capsize=2, color=col, label=lab, ecolor="#2C2C2A", error_kw=dict(lw=.6))
ax.axhline(np.mean(S_te["XGBoost"]), color=RUST, ls=":", lw=.8)
ax.set_xticks(x, [names[m] for m in order], rotation=35, ha="right"); ax.set_ylabel("Five-class macro-F1"); ax.set_ylim(.25, .6)
ax.legend(frameon=False, ncol=2, loc="upper left"); ax.grid(axis="y", alpha=.3)
fig.savefig(fd / "fig3_macro_f1.pdf"); plt.close(fig)
json.dump({k: [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0] for k, v in {**{"te:" + a: b for a, b in S_te.items()}, **{"21:" + a: b for a, b in S_21.items()}}.items()},
          open(fd / "fig3_values.json", "w"), indent=1)

# ---- Fig 4 feature width
t = pd.read_csv(o / "T11_feature_width_sweep.csv"); x = np.arange(len(t))
fig, ax = plt.subplots(figsize=(3.6, 2.6))
ax.plot(x, t.hybrid_test, "o-", color=DARK, label="Hybrid")
ax.plot(x, t.agentic_v1_test, "s--", color=MID, label="Agentic v1")
ax.axhline(t.xgboost_test[0], color=RUST, ls=":", label="XGBoost")
ax.set_xticks(x, ["10", "20", "35", "50", "all\n(122)"]); ax.set_xlabel("Features per class agent ($k$)"); ax.set_ylabel("Macro-F1, KDDTest+")
ax.legend(frameon=False, fontsize=7); ax.grid(alpha=.3)
fig.savefig(fd / "fig4_feature_width.pdf"); plt.close(fig)

# ---- Fig 5 per-class F1
pc = pd.read_csv(o / "T2b_per_class_F1_wide.csv", index_col=0); kv = pd.read_csv(o / "T15_kselect_per_class_F1.csv", index_col=0)
ser = [("XGBoost", pc.loc["XGBoost", CL], RUST), ("Hybrid ($k$=35)", pc.loc["Hybrid v2", CL], LIGHT),
       ("Hybrid (val.-selected $k$)", kv.loc["Hybrid (k selected on validation)", CL], DARK)]
fig, ax = plt.subplots(figsize=(5.2, 2.6)); x = np.arange(5); w = .27
for i, (lab, v, c) in enumerate(ser):
    b = ax.bar(x + (i - 1) * w, v, w, label=lab, color=c)
ax.set_xticks(x, CL); ax.set_ylabel("F1 (mean of 5 seeds)"); ax.legend(frameon=False, fontsize=7); ax.grid(axis="y", alpha=.3)
fig.savefig(fd / "fig5_per_class_f1.pdf"); plt.close(fig)

# ---- Fig 6 confusion matrices (seed 42)
z = np.load(o / "proba_t5_s42.npz"); y = z["y_test"]; zk = np.load(o / "proba_k122_s42.npz")
mats = [("XGBoost", z["XGBoost__test"].argmax(1)), ("Hybrid ($k$=35)", z["Hybrid v2__test"].argmax(1)), ("Hybrid (val.-selected $k$=122)", zk["hyb_test"].argmax(1))]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
for axx, (nm, p) in zip(axes, mats):
    cm = confusion_matrix(y, p, labels=range(5)); cmn = cm / cm.sum(1, keepdims=True)
    axx.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            axx.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if cmn[i, j] > .6 else "black")
    axx.set_xticks(range(5), CL, rotation=40, fontsize=7); axx.set_yticks(range(5), CL if axx is axes[0] else [""] * 5, fontsize=7)
    axx.set_title(nm, fontsize=8); axx.set_xlabel("Predicted", fontsize=7)
axes[0].set_ylabel("True", fontsize=7)
fig.savefig(fd / "fig6_confusion.pdf"); plt.close(fig)
print("figures written")
