import json, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score, matthews_corrcoef
from statsmodels.stats.contingency_tables import mcnemar
out = sys.argv[1]; SEEDS = [42, 1, 2, 3, 4]; CL = ["Normal", "DoS", "Probe", "R2L", "U2R"]
mf = lambda y, p: f1_score(y, p, average="macro")
rows, pcs, sig = [], [], []
def boot(y, a, b, n=2000):
    rng = np.random.default_rng(42); d = np.empty(n)
    for i in range(n):
        ix = rng.integers(0, len(y), len(y)); d[i] = mf(y[ix], a[ix]) - mf(y[ix], b[ix])
    return d
for s in SEEDS:
    r = json.load(open(f"{out}/ksel_s{s}.json")); ks = r["k_selected"]
    base = np.load(f"{out}/proba_t5_s{s}.npz")
    for variant, k in (("Hybrid (k selected on validation)", ks), ("Hybrid (k = all features)", 122), ("Agentic v1 (k = all features)", 122)):
        z = np.load(f"{out}/proba_k{k}_s{s}.npz")
        for split in ("test", "21"):
            y = z["y_test" if split == "test" else "y_21"]
            p = z[("v1_" if variant.startswith("Agentic") else "hyb_") + split].argmax(1)
            px = base[f"XGBoost__{split}"].argmax(1)
            rows.append(dict(variant=variant, seed=s, k=k, test_set="KDDTest+" if split == "test" else "KDDTest-21",
                             accuracy=accuracy_score(y, p), macro_f1=mf(y, p), mcc=matthews_corrcoef(y, p),
                             xgboost_macro_f1=mf(y, px), delta_vs_xgboost=mf(y, p) - mf(y, px)))
            if split == "test":
                f = precision_recall_fscore_support(y, p, labels=range(5), zero_division=0)
                for c in range(5):
                    pcs.append(dict(variant=variant, seed=s, cls=CL[c], precision=f[0][c], recall=f[1][c], f1=f[2][c]))
            if s == 42:
                d = boot(y, p, px); ca, cb = p == y, px == y
                mc = mcnemar([[np.sum(ca & cb), np.sum(ca & ~cb)], [np.sum(~ca & cb), np.sum(~ca & ~cb)]], exact=False, correction=True)
                sig.append(dict(variant=variant, test_set="KDDTest+" if split == "test" else "KDDTest-21", delta_seed42=d.mean(),
                                ci95_low=np.percentile(d, 2.5), ci95_high=np.percentile(d, 97.5),
                                bootstrap_p_two_sided=min(1, 2 * min(np.mean(d <= 0), np.mean(d >= 0))), mcnemar_p=mc.pvalue))
df = pd.DataFrame(rows); df.round(5).to_csv(f"{out}/T15_kselect_per_seed.csv", index=False)
g = df.groupby(["variant", "test_set"]).agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
    accuracy_mean=("accuracy", "mean"), mcc_mean=("mcc", "mean"), delta_vs_xgb_mean=("delta_vs_xgboost", "mean"),
    delta_vs_xgb_sd=("delta_vs_xgboost", "std"), seeds_better_than_xgb=("delta_vs_xgboost", lambda x: int((x > 0).sum())))
from scipy import stats
tt = df.groupby(["variant", "test_set"]).apply(lambda x: stats.ttest_rel(x.macro_f1, x.xgboost_macro_f1).pvalue)
g["paired_t_p_5seeds"] = tt
g.round(4).to_csv(f"{out}/T15_kselect_summary.csv"); print(g.round(4).to_string())
pc = pd.DataFrame(pcs).groupby(["variant", "cls"]).mean(numeric_only=True).drop(columns="seed").reset_index()
pc.pivot(index="variant", columns="cls", values="f1")[CL].round(4).to_csv(f"{out}/T15_kselect_per_class_F1.csv")
print(pc.pivot(index="variant", columns="cls", values="f1")[CL].round(4).to_string())
pd.DataFrame(sig).round(5).to_csv(f"{out}/T15_kselect_significance_seed42.csv", index=False); print(pd.DataFrame(sig).round(4).to_string())
