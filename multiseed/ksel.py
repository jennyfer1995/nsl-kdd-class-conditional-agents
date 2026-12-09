"""Select feature width k on the validation split only (KDDTrain+ 80/20), then report test once.
Usage: python ksel.py REPO DATA SEED OUTDIR"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

repo, data, seed, outdir = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, repo)
import models as M  # noqa: E402
M.SEED = seed
from dataset import COLUMNS, preprocess  # noqa: E402
from models import ClassConditionalAgents, FeatureReasoningAgent, fit_model, make_baselines  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

t0 = time.time(); NC = 5
mf = lambda y, p: f1_score(y, p, average="macro")
ALPHAS = np.round(np.arange(0, 1.01, 0.1), 1)
tr = pd.read_csv(data / "KDDTrain+.txt", header=None, names=COLUMNS)
te = pd.read_csv(data / "KDDTest+.txt", header=None, names=COLUMNS)
t21 = pd.read_csv(data / "KDDTest-21.txt", header=None, names=COLUMNS)
d = preprocess(tr, pd.concat([te, t21], ignore_index=True)); nte = len(te)
Xtr, ytr = d["X_train"], d["y5_train"]
Xte, X21 = d["X_test"].iloc[:nte].reset_index(drop=True), d["X_test"].iloc[nte:].reset_index(drop=True)
yte, y21 = d["y5_test"][:nte], d["y5_test"][nte:]
nf = Xtr.shape[1]

itr, iva = train_test_split(np.arange(len(ytr)), test_size=0.2, stratify=ytr, random_state=seed)
Xa, Xv = Xtr.iloc[itr].reset_index(drop=True), Xtr.iloc[iva].reset_index(drop=True)
ya, yv = ytr[itr], ytr[iva]
fa_v = FeatureReasoningAgent(k=35, random_state=seed).fit(Xa, ya, NC)
gv = fit_model("XGBoost", make_baselines(NC)["XGBoost"], Xa, ya); pgv = gv.predict_proba(Xv)
val = {}
for k in [10, 20, 35, 50, nf]:
    agv = ClassConditionalAgents(fa_v.subsets(NC, k), NC).fit(Xa, ya, global_model=gv); pnv = agv.narrow_proba(Xv)
    best = max(ALPHAS, key=lambda a: (mf(yv, (a * pnv + (1 - a) * pgv).argmax(1)), -abs(a - .5)))
    val[k] = (float(best), mf(yv, (best * pnv + (1 - best) * pgv).argmax(1)), mf(yv, pnv.argmax(1)))
    print(f"[seed {seed} {time.time()-t0:4.0f}s] k={k} alpha={best} val_hybrid={val[k][1]:.4f} val_v1={val[k][2]:.4f}", flush=True)
kbest = max(val, key=lambda k: (round(val[k][1], 4), -k))  # ties -> smaller k (more interpretable)
alpha = val[kbest][0]

# final: refit on full train at selected k, and also at k=all, score once
fa = FeatureReasoningAgent(k=35, random_state=seed).fit(Xtr, ytr, NC)
G = fit_model("XGBoost", make_baselines(NC)["XGBoost"], Xtr, ytr)
res = dict(seed=seed, val=val, k_selected=int(kbest), alpha_selected=alpha)
for k in sorted({kbest, nf}):
    a = val[k][0]
    ag = ClassConditionalAgents(fa.subsets(NC, k), NC).fit(Xtr, ytr, global_model=G)
    out = {}
    for nm, X in (("test", Xte), ("21", X21)):
        pn, pg = ag.narrow_proba(X), G.predict_proba(X)
        out[nm] = (a * pn + (1 - a) * pg, pn)
    np.savez_compressed(outdir / f"proba_k{k}_s{seed}.npz", y_test=yte, y_21=y21,
                        hyb_test=out["test"][0], v1_test=out["test"][1], hyb_21=out["21"][0], v1_21=out["21"][1])
    res[f"k{k}"] = dict(alpha=a, hybrid_test=mf(yte, out["test"][0].argmax(1)), v1_test=mf(yte, out["test"][1].argmax(1)),
                        hybrid_21=mf(y21, out["21"][0].argmax(1)), v1_21=mf(y21, out["21"][1].argmax(1)))
json.dump(res, open(outdir / f"ksel_s{seed}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
