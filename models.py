"""Baselines, flat ensemble, and the class-conditional agentic architecture (Sections 3.4-3.6)."""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SEED = 42


# ---------------------------------------------------------------- Tier 1 baselines
def make_baselines(n_classes):
    # Settings follow the original experiment notebook: 200 trees, depth 6, no sample weighting.
    xgb_kw = dict(n_estimators=200, max_depth=6, random_state=SEED, n_jobs=-1, tree_method="hist",
                  eval_metric="logloss")
    if n_classes > 2:
        xgb_kw.update(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss")
    return {
        "DecisionTree": DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                               n_jobs=-1, random_state=SEED),
        "GaussianNB": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "LinearSVM": CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", random_state=SEED, max_iter=5000),
            method="sigmoid", cv=3),
        "XGBoost": XGBClassifier(**xgb_kw),
    }


def fit_model(name, model, X, y, weighted_xgb=False):
    """Fit a baseline. As in the original notebook, XGBoost is trained without class weights
    unless weighted_xgb=True (sklearn models use class_weight="balanced")."""
    if name == "XGBoost" and weighted_xgb:
        model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(X, y)
    return model


class FlatEnsemble:
    """Tier 2 control: soft voting (mean predicted probability) over fitted full-feature models."""

    def __init__(self, models):
        self.models = models

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


# ---------------------------------------------------------------- Feature Reasoning Agent
class FeatureReasoningAgent:
    """Selects a top-k mutual-information feature subset per class (one-vs-rest),
    plus a global subset ranked against the full multiclass label."""

    def __init__(self, k=35, random_state=SEED, sample_size=15000, rare_threshold=200):
        self.k, self.random_state = k, random_state
        self.sample_size, self.rare_threshold = sample_size, rare_threshold

    def _subsample(self, X, y):
        """Stratified subsample for MI estimation (k-NN MI scales poorly). Classes with fewer than
        rare_threshold rows (U2R) are kept in full; others are sampled at sample_size / N."""
        if self.sample_size is None or len(y) <= self.sample_size:
            return X, y
        rng = np.random.RandomState(self.random_state)
        frac = self.sample_size / len(y)
        keep = []
        for c in np.unique(y):
            idx = np.where(y == c)[0]
            keep.append(idx if len(idx) < self.rare_threshold
                        else rng.choice(idx, int(round(len(idx) * frac)), replace=False))
        keep = np.sort(np.concatenate(keep))
        return X.iloc[keep].reset_index(drop=True), y[keep]

    def fit(self, X, y, n_classes):
        self.feature_names = np.asarray(X.columns)
        X, y = self._subsample(X, np.asarray(y))
        self.n_mi_rows_ = len(y)
        self.mi_ = {}
        for c in range(n_classes):
            self.mi_[c] = mutual_info_classif(X, (y == c).astype(int), random_state=self.random_state)
        self.mi_["global"] = mutual_info_classif(X, y, random_state=self.random_state)
        return self

    def subset(self, c, k=None):
        k = k or self.k
        return list(self.feature_names[np.argsort(-self.mi_[c])[:k]])

    def subsets(self, n_classes, k=None):
        return {c: self.subset(c, k) for c in list(range(n_classes)) + ["global"]}


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------- Classification + Decision Agents
class ClassConditionalAgents:
    """Agentic v1 (alpha = 1) and Hybrid v2 (0 <= alpha < 1).

    One one-vs-rest XGBoost Classification Agent per class, trained on that class's feature
    subset with scale_pos_weight = n_neg / n_pos. The Decision Agent row-normalizes the OvR
    scores and blends them with a full-feature global XGBoost model:
        p_hyb = alpha * p_narrow + (1 - alpha) * p_global
    """

    def __init__(self, subsets, n_classes, alpha=0.6):
        self.subsets, self.n_classes, self.alpha = subsets, n_classes, alpha

    def fit(self, X, y, global_model=None):
        self.agents = {}
        for c in range(self.n_classes):
            yc = (y == c).astype(int)
            spw = (len(yc) - yc.sum()) / max(yc.sum(), 1)
            m = XGBClassifier(n_estimators=150, max_depth=5, random_state=SEED, n_jobs=-1,
                              tree_method="hist", eval_metric="logloss", scale_pos_weight=spw)
            m.fit(X[self.subsets[c]], yc)
            self.agents[c] = m
        if global_model is None:
            global_model = fit_model("XGBoost", make_baselines(self.n_classes)["XGBoost"], X, y)
        self.global_model = global_model
        return self

    def narrow_proba(self, X):
        s = np.column_stack([self.agents[c].predict_proba(X[self.subsets[c]])[:, 1]
                             for c in range(self.n_classes)])
        return s / np.clip(s.sum(1, keepdims=True), 1e-12, None)

    def proba(self, X, alpha=None, cache=None):
        a = self.alpha if alpha is None else alpha
        pn, pg = cache if cache is not None else (self.narrow_proba(X), self.global_model.predict_proba(X))
        return a * pn + (1 - a) * pg

    def predict(self, X, alpha=None, cache=None):
        return self.proba(X, alpha, cache).argmax(1)

    def rationale(self, X):
        """Predicted class with the class-specific feature subset that supports it."""
        pred = self.predict(X)
        return [(int(c), self.subsets[int(c)]) for c in pred]
