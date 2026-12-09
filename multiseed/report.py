"""Aggregate core results into paper-ready tables and figures. Usage: python report.py OUTDIR"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)
from statsmodels.stats.contingency_tables import mcnemar

out = Path(sys.argv[1])
plt.rcParams.update({"font.family": "serif", "font.size": 10, "savefig.dpi": 300})
CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
SEEDS = [42, 1, 2, 3, 4]
ORDER = ["GaussianNB", "LinearSVM", "KNN", "DecisionTree", "RandomForest", "LightGBM", "XGBoost", "XGBoost-W", "Agentic v1", "Hybrid v2"]


def load(task, seed):
    z = np.load(out / f"proba_t{task}_s{seed}.npz")
    models = sorted({k.split("__")[0] for k in z.files if "__" in k})
    return z, models


def metric_row(y, p, proba, task):
    r = dict(accuracy=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"),
             weighted_f1=f1_score(y, p, average="weighted"), mcc=matthews_corrcoef(y, p))
    pr, rc, _, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    r.update(macro_precision=pr, macro_recall=rc)
    neg = y == 0
    r["fpr"] = np.sum(neg & (p != 0)) / neg.sum()
    if task == 2:
        r["detection_rate"] = np.sum((y == 1) & (p == 1)) / (y == 1).sum()
        r["auc"] = roc_auc_score(y, proba[:, 1])
    return r


def table(task, split):
    recs = []
    for s in SEEDS:
        z, models = load(task, s)
        y = z["y_test" if split == "test" else "y_21"]
        for m in models:
            pb = z[f"{m}__{split}"]
            recs.append(dict(model=m, seed=s, **metric_row(y, pb.argmax(1), pb, task)))
    df = pd.DataFrame(recs)
    g = df.groupby("model")
    mean, sd, n = g.mean(numeric_only=True).drop(columns="seed"), g.std(numeric_only=True).drop(columns="seed"), g.size()
    fmt = mean.copy().astype(object)
    for c in mean.columns:
        for m in mean.index:
            fmt.loc[m, c] = f"{mean.loc[m, c]:.4f}" + (f" ± {sd.loc[m, c]:.4f}" if n[m] > 1 else " (det.)")
    fmt.insert(0, "runs", n)
    fmt = fmt.loc[[m for m in ORDER if m in fmt.index]]
    return df, fmt, mean


# ---------- T1 / T3 / T4 main tables
paths = {}
for task, split, name in [(5, "test", "T1_main_5class_KDDTest+"), (2, "test", "T3_binary_KDDTest+"),
                          (5, "21", "T4a_5class_KDDTest-21"), (2, "21", "T4b_binary_KDDTest-21")]:
    raw, fmt, mean = table(task, split)
    raw.round(5).to_csv(out / f"{name}_per_seed.csv", index=False)
    fmt.to_csv(out / f"{name}.csv")
    paths[name] = mean

# ---------- T2 per-class P/R/F1 (5-class, KDDTest+), mean over seeds
rows = []
for s in SEEDS:
    z, models = load(5, s)
    y = z["y_test"]
    for m in models:
        p = z[f"{m}__test"].argmax(1)
        pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(5), zero_division=0)
        for c in range(5):
            rows.append(dict(model=m, seed=s, cls=CLASSES[c], precision=pr[c], recall=rc[c], f1=f1[c], support=sup[c]))
pc = pd.DataFrame(rows).groupby(["model", "cls"]).mean(numeric_only=True).drop(columns="seed").reset_index()
pc["cls"] = pd.Categorical(pc["cls"], CLASSES); pc = pc.sort_values(["model", "cls"])
pc.round(4).to_csv(out / "T2_per_class_5class_KDDTest+.csv", index=False)
wide = pc.pivot(index="model", columns="cls", values="f1")[CLASSES]
wide.loc[[m for m in ORDER if m in wide.index]].round(4).to_csv(out / "T2b_per_class_F1_wide.csv")

# ---------- T5 significance: seed 42 paired bootstrap (2000) + McNemar; and across-seed paired deltas
def boot(y, a, b, n=2000, seed=42):
    rng = np.random.default_rng(seed); N = len(y); d = np.empty(n)
    for i in range(n):
        ix = rng.integers(0, N, N)
        d[i] = f1_score(y[ix], a[ix], average="macro") - f1_score(y[ix], b[ix], average="macro")
    return d

sig = []
for task, split in [(5, "test"), (5, "21"), (2, "test")]:
    z, _ = load(task, 42)
    y = z["y_test" if split == "test" else "y_21"]
    for a, b in [("Hybrid v2", "XGBoost"), ("Hybrid v2", "XGBoost-W"), ("Hybrid v2", "Agentic v1"), ("Hybrid v2", "RandomForest"), ("Hybrid v2", "LightGBM")]:
        pa, pb = z[f"{a}__{split}"].argmax(1), z[f"{b}__{split}"].argmax(1)
        d = boot(y, pa, pb)
        ca, cb = pa == y, pb == y
        tab = [[np.sum(ca & cb), np.sum(ca & ~cb)], [np.sum(~ca & cb), np.sum(~ca & ~cb)]]
        mc = mcnemar(tab, exact=False, correction=True)
        deltas = []
        for s in SEEDS:
            zs, _ = load(task, s); ys = zs["y_test" if split == "test" else "y_21"]
            deltas.append(f1_score(ys, zs[f"{a}__{split}"].argmax(1), average="macro") - f1_score(ys, zs[f"{b}__{split}"].argmax(1), average="macro"))
        sig.append(dict(task="5-class" if task == 5 else "binary", test_set="KDDTest+" if split == "test" else "KDDTest-21",
                        comparison=f"{a} vs {b}", delta_macro_f1_seed42=d.mean(), ci95_low=np.percentile(d, 2.5), ci95_high=np.percentile(d, 97.5),
                        bootstrap_p_two_sided=min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))),
                        mcnemar_chi2=mc.statistic, mcnemar_p=mc.pvalue,
                        delta_mean_5_seeds=np.mean(deltas), delta_sd_5_seeds=np.std(deltas, ddof=1), seeds_a_better=int(np.sum(np.array(deltas) > 0))))
pd.DataFrame(sig).round(5).to_csv(out / "T5_significance.csv", index=False)

# ---------- F6 confusion matrices (seed 42, row-normalised)
z, _ = load(5, 42); y = z["y_test"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for axx, m in zip(axes, ["XGBoost", "Agentic v1", "Hybrid v2"]):
    cm = confusion_matrix(y, z[f"{m}__test"].argmax(1), labels=range(5)); cmn = cm / cm.sum(1, keepdims=True)
    axx.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            axx.text(j, i, f"{cmn[i,j]:.2f}\n({cm[i,j]})", ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > .6 else "black")
    axx.set_xticks(range(5), CLASSES, rotation=30); axx.set_yticks(range(5), CLASSES); axx.set_title(m)
    axx.set_xlabel("Predicted"); axx.set_ylabel("True")
fig.suptitle("Row-normalised confusion matrices on KDDTest+ (5-class, seed 42)")
fig.tight_layout(); fig.savefig(out / "F6_confusion_matrices.png"); plt.close(fig)

# ---------- F1 bar chart of macro-F1 (mean ± SD) on KDDTest+ and KDDTest-21
raw5, _, _ = table(5, "test"); raw21, _, _ = table(5, "21")
ms = [m for m in ORDER if m in raw5.model.unique()]
fig, ax = plt.subplots(figsize=(9, 3.8)); x = np.arange(len(ms)); w = .38
for off, df, lab, col in [(-w/2, raw5, "KDDTest+", "#185FA5"), (w/2, raw21, "KDDTest-21", "#85B7EB")]:
    g = df.groupby("model").macro_f1
    ax.bar(x + off, g.mean()[ms], w, yerr=g.std().reindex(ms).fillna(0), capsize=2, label=lab, color=col)
ax.set_xticks(x, ms, rotation=30, ha="right"); ax.set_ylabel("Macro-F1 (5-class)"); ax.legend(frameon=False)
ax.set_ylim(0, .65); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(out / "F1_macro_f1_comparison.png"); plt.close(fig)

# ---------- T13 timing (seed 42, 5-class) and T14 validation-vs-test gap
meta = json.load(open(out / "meta_t5_s42.json"))
pd.DataFrame(meta["times"]).T.round(2).to_csv(out / "T13_timing_seconds.csv")
gap = []
for s in SEEDS:
    m = json.load(open(out / f"meta_t5_s{s}.json")); z, _ = load(5, s); y = z["y_test"]
    gap.append(dict(seed=s, alpha_selected=m["alpha"], val_macro_f1_xgboost=m["val_macro_f1_xgb"], test_macro_f1_xgboost=f1_score(y, z["XGBoost__test"].argmax(1), average="macro"),
                    val_macro_f1_hybrid=m["val_macro_f1_hybrid"], test_macro_f1_hybrid=f1_score(y, z["Hybrid v2__test"].argmax(1), average="macro")))
pd.DataFrame(gap).round(4).to_csv(out / "T14_validation_vs_test_gap.csv", index=False)
print("report done")
