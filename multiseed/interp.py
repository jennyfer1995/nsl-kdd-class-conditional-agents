"""Interpretability (items 7-10) and robustness (items 11-12) for seed 42, 5-class.
Usage: python interp.py REPO DATA OUTDIR"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

repo, data, outdir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, repo)
import models as M  # noqa: E402
SEED = M.SEED = 42
from dataset import COLUMNS, CLASSES, preprocess  # noqa: E402
from models import ClassConditionalAgents, FeatureReasoningAgent, fit_model, make_baselines, jaccard  # noqa: E402
import shap  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

t0 = time.time()
log = lambda m: print(f"[interp {time.time()-t0:5.0f}s] {m}", flush=True)
outdir.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 10, "savefig.dpi": 300})
mf = lambda y, p: f1_score(y, p, average="macro")
NC, K = 5, 35
ALPHAS = np.round(np.arange(0, 1.01, 0.1), 1)

tr = pd.read_csv(data / "KDDTrain+.txt", header=None, names=COLUMNS)
te = pd.read_csv(data / "KDDTest+.txt", header=None, names=COLUMNS)
d = preprocess(tr, te)
Xtr, Xte, ytr, yte = d["X_train"], d["X_test"], d["y5_train"], d["y5_test"]

log("fit MI + agents + global")
fa = FeatureReasoningAgent(k=K, random_state=SEED).fit(Xtr, ytr, NC)
G = fit_model("XGBoost", make_baselines(NC)["XGBoost"], Xtr, ytr)
ag = ClassConditionalAgents(fa.subsets(NC, K), NC).fit(Xtr, ytr, global_model=G)
meta = json.load(open(outdir / "meta_t5_s42.json"))
alpha = meta["alpha"]
pn, pg = ag.narrow_proba(Xte), G.predict_proba(Xte)
ph = alpha * pn + (1 - alpha) * pg
pred = ph.argmax(1)

# ---- 7. top-10 MI features per class
rows = []
for c in range(NC):
    order = np.argsort(-fa.mi_[c])[:10]
    for r, i in enumerate(order, 1):
        rows.append(dict(cls=CLASSES[c], rank=r, feature=fa.feature_names[i], mi=round(float(fa.mi_[c][i]), 4)))
top10 = pd.DataFrame(rows)
top10.to_csv(outdir / "T7_top10_features_per_class.csv", index=False)
wide = top10.pivot(index="rank", columns="cls", values="feature")[CLASSES]
wide.to_csv(outdir / "T7_top10_features_per_class_wide.csv")

# ---- 8. Jaccard heatmap (k=35, classes + global)
keys = list(range(NC)) + ["global"]
names = CLASSES + ["Global"]
S = fa.subsets(NC, K)
J = np.array([[jaccard(S[a], S[b]) for b in keys] for a in keys])
pd.DataFrame(J, index=names, columns=names).round(3).to_csv(outdir / "T8_jaccard_k35.csv")
fig, ax = plt.subplots(figsize=(4.6, 3.9))
im = ax.imshow(J, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(names)), names, rotation=45, ha="right"); ax.set_yticks(range(len(names)), names)
for i in range(len(names)):
    for j in range(len(names)):
        ax.text(j, i, f"{J[i,j]:.2f}", ha="center", va="center", fontsize=8, color="white" if J[i, j] > .6 else "black")
fig.colorbar(im, ax=ax, fraction=.046, pad=.04, label="Jaccard similarity")
ax.set_title(f"Overlap of class-specific feature subsets (k={K})")
fig.tight_layout(); fig.savefig(outdir / "F8_jaccard_heatmap.png"); plt.close(fig)
log("jaccard done")

# ---- 9. SHAP of the global XGBoost vs agent subsets
rng = np.random.RandomState(SEED)
idx = np.concatenate([rng.choice(np.where(yte == c)[0], min(600, (yte == c).sum()), replace=False) for c in range(NC)])
expl = shap.TreeExplainer(G)
sv = np.asarray(expl.shap_values(Xte.iloc[idx]))
if sv.ndim == 3 and sv.shape[0] == NC:  # (C, n, f) -> (n, f, C)
    sv = np.transpose(sv, (1, 2, 0))
fn = np.asarray(Xte.columns)
rows = []
for c in range(NC):
    rows_c = yte[idx] == c
    imp = np.abs(sv[rows_c, :, c]).mean(0)
    shap_top = list(fn[np.argsort(-imp)[:10]])
    mi_top = list(top10[top10.cls == CLASSES[c]].feature)
    rows.append(dict(cls=CLASSES[c], global_shap_top10=", ".join(shap_top), agent_mi_top10=", ".join(mi_top),
                     overlap_top10=len(set(shap_top) & set(mi_top)),
                     agent_subset_k35_covers_shap_top10=len(set(shap_top) & set(S[c]))))
pd.DataFrame(rows).to_csv(outdir / "T9_global_shap_vs_agent_features.csv", index=False)
fig, axes = plt.subplots(1, NC, figsize=(16, 3.6))
for c, axx in enumerate(axes):
    imp = np.abs(sv[yte[idx] == c, :, c]).mean(0); o = np.argsort(-imp)[:8][::-1]
    axx.barh(fn[o], imp[o], color="#185FA5"); axx.set_title(CLASSES[c]); axx.tick_params(labelsize=7)
axes[0].set_xlabel("mean |SHAP|")
fig.suptitle("Global XGBoost: top features per class (mean |SHAP| on records of that class)")
fig.tight_layout(); fig.savefig(outdir / "F9_global_shap_per_class.png"); plt.close(fig)
log("shap done")

def fmt(raw, enc, col):
    """Raw (unscaled) value for numeric features; 1/0 for one-hot category columns."""
    if col in raw.index:
        return f"{raw[col]:.4g}"
    return f"{int(round(enc[col]))}"

# ---- 10. worked examples: correctly detected U2R and R2L records, explained by their own agent
ex_rows = []
for c in (4, 3):
    hits = np.where((yte == c) & (pred == c))[0]
    if len(hits) == 0:
        continue
    i = hits[np.argmax(ph[hits, c])]
    agent = ag.agents[c]; cols = S[c]
    e = shap.TreeExplainer(agent).shap_values(Xte.iloc[[i]][cols])
    e = np.asarray(e).reshape(-1)[-len(cols):]
    top = np.argsort(-np.abs(e))[:5]
    raw = te.iloc[i]
    ex_rows.append(dict(
        test_index=int(i), raw_label=raw["label"], true_class=CLASSES[c], predicted=CLASSES[pred[i]],
        hybrid_probs="; ".join(f"{CLASSES[k]}={ph[i,k]:.3f}" for k in range(NC)),
        agent_score=round(float(agent.predict_proba(Xte.iloc[[i]][cols])[0, 1]), 4),
        rationale="; ".join(f"{cols[j]}={fmt(raw, Xte.iloc[i], cols[j])} (SHAP {e[j]:+.3f})" for j in top)))
pd.DataFrame(ex_rows).to_csv(outdir / "T10_worked_examples.csv", index=False)
log("examples done")

# ---- 11. feature-width sweep (alpha re-selected on validation for each k)
itr, iva = train_test_split(np.arange(len(ytr)), test_size=0.2, stratify=ytr, random_state=SEED)
Xa, Xv = Xtr.iloc[itr].reset_index(drop=True), Xtr.iloc[iva].reset_index(drop=True)
ya, yv = ytr[itr], ytr[iva]
fa_v = FeatureReasoningAgent(k=K, random_state=SEED).fit(Xa, ya, NC)
gv = fit_model("XGBoost", make_baselines(NC)["XGBoost"], Xa, ya); pgv = gv.predict_proba(Xv)
nf = Xtr.shape[1]
rows = []
for k in [10, 20, 35, 50, nf]:
    agv = ClassConditionalAgents(fa_v.subsets(NC, k), NC).fit(Xa, ya, global_model=gv); pnv = agv.narrow_proba(Xv)
    a = max(ALPHAS, key=lambda a: (mf(yv, (a * pnv + (1 - a) * pgv).argmax(1)), -abs(a - .5)))
    agk = ClassConditionalAgents(fa.subsets(NC, k), NC).fit(Xtr, ytr, global_model=G); pnk = agk.narrow_proba(Xte)
    rows.append(dict(k=k if k < nf else f"all ({nf})", alpha_val=float(a),
                     agentic_v1_test=mf(yte, pnk.argmax(1)), hybrid_test=mf(yte, (a * pnk + (1 - a) * pg).argmax(1)),
                     xgboost_test=mf(yte, pg.argmax(1))))
    log(f"k={k} done")
pd.DataFrame(rows).round(4).to_csv(outdir / "T11_feature_width_sweep.csv", index=False)

# ---- 12. alpha curve: validation (used for selection) vs test (reported only, not used)
test_curve = {float(a): mf(yte, (a * pn + (1 - a) * pg).argmax(1)) for a in ALPHAS}
pd.DataFrame(dict(alpha=ALPHAS, val_macro_f1=[meta["val_curve"][str(float(a))] for a in ALPHAS],
                  test_macro_f1=[test_curve[float(a)] for a in ALPHAS])).round(4).to_csv(outdir / "T12_alpha_curve.csv", index=False)
log("ALL DONE")
