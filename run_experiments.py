"""Reproduce all experiments in the paper.

Usage:
    python scripts/download_data.py        # fetch KDDTrain+.txt / KDDTest+.txt into data/
    python run_experiments.py              # main results (Tables 1-5)
    python run_experiments.py --cv         # also run 5-fold in-distribution CV (slow)

All outputs are written to the repository folder.
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from dataset import CLASSES, load_raw, preprocess
from evaluation import macro_f1, metrics, paired_bootstrap, paired_ttest
from models import (SEED, ClassConditionalAgents, FeatureReasoningAgent, FlatEnsemble,
                        fit_model, jaccard, make_baselines)

RES = Path(".")  # all outputs are written next to the code
RES.mkdir(exist_ok=True)
ALPHAS = np.round(np.arange(0, 1.01, 0.1), 1)
K_FINAL, K_ABLATION = 35, [15, 25, 35]
ENSEMBLE_MEMBERS = ["DecisionTree", "RandomForest", "XGBoost"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(obj, name):
    (RES / name).write_text(json.dumps(obj, indent=2))


def feature_agent(X, y, tag):
    """Fit (or load cached) mutual-information scores."""
    cache = RES / f"mi_cache_{tag}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    fa = FeatureReasoningAgent(k=K_FINAL).fit(X, y, len(CLASSES))
    cache.write_bytes(pickle.dumps(fa))
    return fa


def main(run_cv):
    np.random.seed(SEED)
    log("Loading and preprocessing NSL-KDD")
    d = preprocess(*load_raw())
    save_json(d["report"], "dataset_report.json")
    Xtr, Xte = d["X_train"], d["X_test"]
    y5tr, y5te, y2tr, y2te = d["y5_train"], d["y5_test"], d["y2_train"], d["y2_test"]

    # ------------------------------------------------ Tier 1 baselines + Tier 2 flat ensemble
    preds, fitted, rows = {}, {}, []
    for task, ytr, yte, nc in [("binary", y2tr, y2te, 2), ("5class", y5tr, y5te, 5)]:
        fitted[task] = {}
        for name, model in make_baselines(nc).items():
            log(f"Tier 1 {task}: {name}")
            m = fit_model(name, model, Xtr, ytr)
            fitted[task][name] = m
            pr = m.predict_proba(Xte)
            preds[(task, name)] = pr.argmax(1)
            rows.append(dict(task=task, model=name, **metrics(yte, pr.argmax(1), pr)))
        ens = FlatEnsemble([fitted[task][n] for n in ENSEMBLE_MEMBERS])
        pr = ens.predict_proba(Xte)
        preds[(task, "FlatEnsemble")] = pr.argmax(1)
        rows.append(dict(task=task, model="FlatEnsemble", **metrics(yte, pr.argmax(1), pr)))
    tier = pd.DataFrame(rows)
    tier.to_csv(RES / "table3_baselines_and_flat_ensemble.csv", index=False)
    best = {t: tier[(tier.task == t) & (tier.model != "FlatEnsemble")]
            .sort_values("macro_f1", ascending=False).iloc[0].model for t in ["binary", "5class"]}
    log(f"Best single models: {best}")

    # ------------------------------------------------ Feature Reasoning Agent (full training set)
    log("Feature Reasoning Agent: mutual information on KDDTrain+ (cached after first run)")
    fa = feature_agent(Xtr, y5tr, "full")
    subsets = fa.subsets(len(CLASSES), K_FINAL)
    names = {i: c for i, c in enumerate(CLASSES)} | {"global": "Global"}
    attack = [1, 2, 3, 4]
    jac = []
    for i, a in enumerate(attack):
        for b in attack[i + 1:]:
            jac.append(dict(pair=f"{names[a]} vs. {names[b]}", jaccard=round(jaccard(subsets[a], subsets[b]), 2)))
    for a in attack:
        jac.append(dict(pair=f"{names[a]} vs. Global", jaccard=round(jaccard(subsets[a], subsets["global"]), 2)))
    pd.DataFrame(jac).to_csv(RES / "table2_jaccard.csv", index=False)
    top = {names[c]: [f for f in fa.subset(c, 10)] for c in subsets}
    save_json(top, "top10_features_per_class.json")
    save_json({names[c]: s for c, s in subsets.items()}, "feature_subsets_k35.json")

    # ------------------------------------------------ alpha tuning on a held-out validation split
    log("Tuning alpha on an 80/20 stratified validation split of KDDTrain+")
    idx_tr, idx_va = train_test_split(np.arange(len(y5tr)), test_size=0.2, stratify=y5tr, random_state=SEED)
    fa_sub = feature_agent(Xtr.iloc[idx_tr].reset_index(drop=True), y5tr[idx_tr], "train80")
    sub80 = fa_sub.subsets(len(CLASSES), K_FINAL)
    agents_va = ClassConditionalAgents(sub80, len(CLASSES)).fit(
        Xtr.iloc[idx_tr].reset_index(drop=True), y5tr[idx_tr])
    Xva = Xtr.iloc[idx_va].reset_index(drop=True)
    cache = (agents_va.narrow_proba(Xva), agents_va.global_model.predict_proba(Xva))
    alpha_scores = {float(a): macro_f1(y5tr[idx_va], agents_va.predict(Xva, a, cache)) for a in ALPHAS}
    best_alpha = max(alpha_scores, key=lambda a: (alpha_scores[a], -abs(a - 0.5)))
    save_json(dict(scores=alpha_scores, selected_alpha=best_alpha), "alpha_tuning.json")
    log(f"Selected alpha = {best_alpha}")

    # ------------------------------------------------ final agentic models + width ablation
    global_xgb = fitted["5class"]["XGBoost"]
    prog, abl = [], []
    for k in K_ABLATION:
        log(f"Class-conditional agents, k = {k}")
        ag = ClassConditionalAgents(fa.subsets(len(CLASSES), k), len(CLASSES), best_alpha).fit(
            Xtr, y5tr, global_model=global_xgb)
        cache = (ag.narrow_proba(Xte), global_xgb.predict_proba(Xte))
        for variant, a in [("Agentic v1 (narrow only)", 1.0), ("Hybrid v2 (narrow + global)", best_alpha)]:
            pr = ag.proba(Xte, a, cache)
            r = dict(k=k, architecture=variant, alpha=a, **metrics(y5te, pr.argmax(1), pr))
            abl.append(r)
            if k == K_FINAL:
                preds[("5class", variant)] = pr.argmax(1)
    pd.DataFrame(abl).to_csv(RES / "ablation_feature_width.csv", index=False)

    t1 = tier[(tier.task == "5class") & (tier.model == best["5class"])].macro_f1.item()
    fe = tier[(tier.task == "5class") & (tier.model == "FlatEnsemble")].macro_f1.item()
    rows = [("Tier 1 best (%s)" % best["5class"], t1), ("Flat ensemble (soft voting)", fe)]
    rows += [(r["architecture"], r["macro_f1"]) for r in abl if r["k"] == K_FINAL]
    pd.DataFrame([dict(architecture=a, macro_f1=round(s, 4), delta_vs_tier1=round(s - t1, 4),
                       delta_vs_flat=round(s - fe, 4)) for a, s in rows]) \
        .to_csv(RES / "table4_architecture_progression.csv", index=False)

    # ------------------------------------------------ paired bootstrap on KDDTest+
    log("Paired bootstrap on KDDTest+ (B = 500)")
    hyb = preds[("5class", "Hybrid v2 (narrow + global)")]
    boot = {
        "Hybrid v2 vs. flat ensemble": paired_bootstrap(y5te, hyb, preds[("5class", "FlatEnsemble")]),
        f"Hybrid v2 vs. Tier 1 best ({best['5class']})": paired_bootstrap(y5te, hyb, preds[("5class", best["5class"])]),
    }
    pd.DataFrame([dict(comparison=k, **v) for k, v in boot.items()]).to_csv(RES / "table5_bootstrap.csv", index=False)
    np.savez_compressed(RES / "test_predictions_5class.npz", y_true=y5te,
                        **{k[1].replace(" ", "_"): v for k, v in preds.items() if k[0] == "5class"})

    # ------------------------------------------------ optional: in-distribution 5-fold CV
    if run_cv:
        log("5-fold stratified CV on KDDTrain+ (in-distribution)")
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
        cv = {"Tier1_" + best["5class"]: [], "FlatEnsemble": [], "HybridV2": []}
        for f, (a, b) in enumerate(skf.split(Xtr, y5tr)):
            log(f"  fold {f + 1}/5")
            Xa, Xb = Xtr.iloc[a].reset_index(drop=True), Xtr.iloc[b].reset_index(drop=True)
            ms = {n: fit_model(n, make_baselines(5)[n], Xa, y5tr[a]) for n in ENSEMBLE_MEMBERS}
            if best["5class"] not in ms:
                ms[best["5class"]] = fit_model(best["5class"], make_baselines(5)[best["5class"]], Xa, y5tr[a])
            cv["Tier1_" + best["5class"]].append(macro_f1(y5tr[b], ms[best["5class"]].predict(Xb)))
            cv["FlatEnsemble"].append(macro_f1(y5tr[b], FlatEnsemble([ms[n] for n in ENSEMBLE_MEMBERS]).predict(Xb)))
            ag = ClassConditionalAgents(subsets, 5, best_alpha).fit(Xa, y5tr[a], global_model=ms["XGBoost"])
            cv["HybridV2"].append(macro_f1(y5tr[b], ag.predict(Xb)))
        keys = list(cv)
        tests = {f"{keys[i]} vs {keys[j]}": paired_ttest(cv[keys[i]], cv[keys[j]])
                 for i in range(3) for j in range(i + 1, 3)}
        save_json(dict(fold_scores=cv, paired_t_tests=tests), "cv_in_distribution.json")

    log("Done. Results are in the repository folder.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true", help="also run the 5-fold in-distribution CV")
    main(ap.parse_args().cv)
