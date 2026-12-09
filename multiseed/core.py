"""Core results for one seed and one task (5-class or binary).

Protocol (no test-set tuning):
  * Hybrid alpha is chosen on an 80/20 stratified split of KDDTrain+ only.
  * All final models are refit on the full KDDTrain+ and scored once on KDDTest+ and KDDTest-21.
Usage: python core.py REPO DATA SEED TASK(5|2) OUTDIR
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

repo, data, seed, task, outdir = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
sys.path.insert(0, repo)
import models as M  # noqa: E402
M.SEED = seed
from dataset import COLUMNS, preprocess  # noqa: E402
from models import ClassConditionalAgents, FeatureReasoningAgent, fit_model, make_baselines  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

t0 = time.time()
log = lambda m: print(f"[seed {seed} task {task} {time.time()-t0:5.0f}s] {m}", flush=True)
ONCE = seed == 42  # deterministic models (NB, KNN, SVM) only once
K, ALPHAS = 35, np.round(np.arange(0, 1.01, 0.1), 1)

tr = pd.read_csv(data / "KDDTrain+.txt", header=None, names=COLUMNS)
te = pd.read_csv(data / "KDDTest+.txt", header=None, names=COLUMNS)
t21 = pd.read_csv(data / "KDDTest-21.txt", header=None, names=COLUMNS)
d = preprocess(tr, pd.concat([te, t21], ignore_index=True))  # same vocab; scaler fit on train only
nte = len(te)
Xtr = d["X_train"]
Xall = d["X_test"]
ytr = d["y5_train"] if task == 5 else d["y2_train"]
yall = d["y5_test"] if task == 5 else d["y2_test"]
Xte, X21 = Xall.iloc[:nte].reset_index(drop=True), Xall.iloc[nte:].reset_index(drop=True)
yte, y21 = yall[:nte], yall[nte:]
NC = task

def lgbm():
    return LGBMClassifier(n_estimators=200, num_leaves=63, random_state=seed, n_jobs=-1, verbose=-1,
                          class_weight="balanced")

times, P = {}, {}
def run(name, model, weighted=False, fit_name=None):
    t = time.time()
    fit_model(fit_name or name, model, Xtr, ytr, weighted_xgb=weighted)
    ft = time.time() - t; t = time.time()
    P[name] = (model.predict_proba(Xte), model.predict_proba(X21))
    times[name] = dict(fit_s=ft, predict_s_test=time.time() - t)
    log(f"{name} done ({ft:.0f}s)")
    return model

B = make_baselines(NC)
run("DecisionTree", B["DecisionTree"])
run("RandomForest", B["RandomForest"])
run("LightGBM", lgbm())
G = run("XGBoost", B["XGBoost"])
run("XGBoost-W", make_baselines(NC)["XGBoost"], weighted=True, fit_name="XGBoost")
if ONCE:
    run("GaussianNB", B["GaussianNB"])
    run("KNN", B["KNN"])
    run("LinearSVM", B["LinearSVM"])

# ---- Hybrid: alpha selected on a validation split of KDDTrain+ only
itr, iva = train_test_split(np.arange(len(ytr)), test_size=0.2, stratify=ytr, random_state=seed)
Xa, Xv = Xtr.iloc[itr].reset_index(drop=True), Xtr.iloc[iva].reset_index(drop=True)
ya, yv = ytr[itr], ytr[iva]
fa_v = FeatureReasoningAgent(k=K, random_state=seed).fit(Xa, ya, NC)
gv = fit_model("XGBoost", make_baselines(NC)["XGBoost"], Xa, ya)
agv = ClassConditionalAgents(fa_v.subsets(NC, K), NC).fit(Xa, ya, global_model=gv)
pnv, pgv = agv.narrow_proba(Xv), gv.predict_proba(Xv)
mf = lambda y, p: f1_score(y, p, average="macro")
val_curve = {float(a): mf(yv, (a * pnv + (1 - a) * pgv).argmax(1)) for a in ALPHAS}
alpha = max(ALPHAS, key=lambda a: (val_curve[float(a)], -abs(a - .5)))
log(f"alpha={alpha} val curve={ {k: round(v,4) for k,v in val_curve.items()} }")

t = time.time()
fa = FeatureReasoningAgent(k=K, random_state=seed).fit(Xtr, ytr, NC)
mi_t = time.time() - t; t = time.time()
ag = ClassConditionalAgents(fa.subsets(NC, K), NC).fit(Xtr, ytr, global_model=G)
ag_t = time.time() - t; t = time.time()
pn_te, pn_21 = ag.narrow_proba(Xte), ag.narrow_proba(X21)
pr_t = time.time() - t
P["Agentic v1"] = (pn_te, pn_21)
P["Hybrid v2"] = (alpha * pn_te + (1 - alpha) * P["XGBoost"][0], alpha * pn_21 + (1 - alpha) * P["XGBoost"][1])
times["Agentic v1"] = dict(fit_s=mi_t + ag_t, mi_s=mi_t, predict_s_test=pr_t)
times["Hybrid v2"] = dict(fit_s=mi_t + ag_t + times["XGBoost"]["fit_s"], predict_s_test=pr_t + times["XGBoost"]["predict_s_test"])

outdir.mkdir(parents=True, exist_ok=True)
tag = f"t{task}_s{seed}"
np.savez_compressed(outdir / f"proba_{tag}.npz", y_test=yte, y_21=y21,
                    **{f"{k}__test": v[0] for k, v in P.items()}, **{f"{k}__21": v[1] for k, v in P.items()})
json.dump(dict(seed=seed, task=task, alpha=float(alpha), val_curve=val_curve,
               val_macro_f1_xgb=mf(yv, pgv.argmax(1)), val_macro_f1_hybrid=val_curve[float(alpha)],
               times=times, subsets={str(k): v for k, v in fa.subsets(NC, K).items()},
               mi={str(k): v.tolist() for k, v in fa.mi_.items()}, feature_names=list(fa.feature_names)),
          open(outdir / f"meta_{tag}.json", "w"))
for k, v in P.items():
    log(f"{k:14s} test macroF1={mf(yte, v[0].argmax(1)):.4f}  test21 macroF1={mf(y21, v[1].argmax(1)):.4f}")
