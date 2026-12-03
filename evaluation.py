"""Metrics and statistical validation (Sections 3.7-3.8)."""
import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

SEED = 42


def metrics(y_true, y_pred, proba=None, normal_label=0):
    """Accuracy, macro P/R/F1, OvR macro AUC and FPR (normal = negative class)."""
    neg = y_true == normal_label
    fp = np.sum(neg & (y_pred != normal_label))
    tn = np.sum(neg & (y_pred == normal_label))
    out = dict(
        accuracy=accuracy_score(y_true, y_pred),
        macro_precision=precision_score(y_true, y_pred, average="macro", zero_division=0),
        macro_recall=recall_score(y_true, y_pred, average="macro", zero_division=0),
        macro_f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
        fpr=fp / max(fp + tn, 1),
    )
    if proba is not None:
        try:
            if proba.shape[1] == 2:
                out["auc"] = roc_auc_score(y_true, proba[:, 1])
            else:
                out["auc"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro",
                                           labels=np.arange(proba.shape[1]))
        except ValueError:
            out["auc"] = np.nan
    return {k: float(v) for k, v in out.items()}


def macro_f1(y, p):
    return f1_score(y, p, average="macro", zero_division=0)


def paired_bootstrap(y_true, pred_a, pred_b, n_boot=500, seed=SEED):
    """Paired bootstrap of macro-F1(a) - macro-F1(b) on the same resampled test indices.

    Returns the mean difference, 95% percentile CI, and a one-sided p-value: the share of
    resamples in which the observed direction of the difference is reversed or erased.
    With n_boot = 500 the smallest resolvable non-zero p is 0.002.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[b] = macro_f1(y_true[idx], pred_a[idx]) - macro_f1(y_true[idx], pred_b[idx])
    mean = deltas.mean()
    p = np.mean(np.sign(deltas) != np.sign(mean))  # includes deltas == 0
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return dict(mean_delta=float(mean), ci_low=float(lo), ci_high=float(hi), p_value=float(p),
                p_report=("< %.3f" % (1 / n_boot)) if p == 0 else "%.3f" % p, n_boot=n_boot)


def paired_ttest(scores_a, scores_b):
    t, p = stats.ttest_rel(scores_a, scores_b)
    return dict(t=float(t), p_value=float(p))
