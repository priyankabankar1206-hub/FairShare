"""
Early-warning model: will this team end the project imbalanced?

Three scorers are compared by lead_time_at_precision (research question RQ3):
  persistence  the team's current Gini, no learning ('alert when it is already unbalanced')
  logistic     regularised logistic regression on the weekly features (the default model)
  gb           gradient boosting (overfits with few teams; kept for comparison)
On 60 simulated teams (8 weeks) persistence and logistic both alert about 6 weeks ahead at precision
0.8 and gb alerts about half as early with a quarter of the recall: a learned forecaster is only
worth shipping if it beats persistence on real student teams.
"""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fairshare_ml.early_warning.features import FEATURE_NAMES, feature_matrix
from fairshare_ml.inference import gini_coefficient

FINAL_GINI_LABEL = 0.40  # 'at risk' cut-off from the project documentation (placeholder)


def final_label(snapshots: list[dict], threshold: float = FINAL_GINI_LABEL) -> int:
    """1 if the last snapshot's Gini is above threshold (team ended imbalanced), else 0."""
    return int(gini_coefficient([m["share"] for m in snapshots[-1]["members"]]) > threshold)


def build_dataset(teams: list[list[dict]], threshold: float = FINAL_GINI_LABEL):
    """
    Stack every team's weekly rows.

    teams: one list of weekly snapshots per team.
    Returns X (rows x features), y (final label repeated per row), groups (team index),
    week (week number per row).
    """
    X, y, g, w = [], [], [], []
    for t, snaps in enumerate(teams):
        rows = feature_matrix(snaps)
        label = final_label(snaps, threshold)
        X.append(rows)
        y += [label] * len(rows)
        g += [t] * len(rows)
        w += [s["week"] for s in snaps]
    return np.vstack(X), np.array(y), np.array(g), np.array(w)


def make_model(seed: int = 0, kind: str = "logistic"):
    """'logistic' (standardised features, C = 0.1) or 'gb' (150 shallow trees). The data is a few hundred rows."""
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, random_state=seed))
    if kind == "gb":
        return GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=seed)
    raise ValueError(f"unknown model kind {kind!r}; use 'logistic' or 'gb'")


def persistence_scores(X) -> np.ndarray:
    """The no-learning baseline: each row scored by the team's current Gini (column 'gini_now')."""
    return np.asarray(X)[:, FEATURE_NAMES.index("gini_now")]


def out_of_fold_probabilities(X, y, groups, folds: int = 5, seed: int = 0, kind: str = "logistic") -> np.ndarray:
    """Probability of 'ends imbalanced' for every row, always from a model that never saw that team."""
    proba = np.zeros(len(y))
    n_folds = min(folds, len(set(groups)))
    for train, test in GroupKFold(n_splits=n_folds).split(X, y, groups):
        if len(set(y[train])) < 2:
            proba[test] = float(y[train][0])
            continue
        proba[test] = make_model(seed, kind).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return proba


def lead_time_at_precision(proba, y, groups, weeks, min_precision: float = 0.8, project_weeks=None):
    """
    Weeks of warning at a fixed precision (research question RQ3).

    A team 'alerts' in the first week its probability reaches the threshold. We pick the
    LOWEST threshold whose team-level precision (alerted teams that truly end imbalanced /
    alerted teams) is at least min_precision, so recall and lead time are as high as that
    allows. Lead time of a true positive = last week of its project - first alert week.

    Returns dict: threshold (None if no threshold reaches the precision), precision, recall,
    mean_lead_weeks (over true positives), n_alerted.
    """
    teams = sorted(set(groups))
    last_week = {t: weeks[groups == t].max() for t in teams}
    truth = {t: int(y[groups == t][0]) for t in teams}
    positives = sum(truth.values())

    def first_alert(t, thr):
        rows = (groups == t) & (proba >= thr)
        return weeks[rows].min() if rows.any() else None

    for thr in sorted(set(np.round(proba, 6))):
        alerts = {t: first_alert(t, thr) for t in teams}
        alerted = [t for t, w in alerts.items() if w is not None]
        if not alerted:
            continue
        tp = [t for t in alerted if truth[t]]
        precision = len(tp) / len(alerted)
        if precision >= min_precision:
            leads = [last_week[t] - alerts[t] for t in tp]
            return {
                "threshold": float(thr), "precision": precision,
                "recall": len(tp) / positives if positives else 0.0,
                "mean_lead_weeks": float(np.mean(leads)) if leads else 0.0,
                "n_alerted": len(alerted),
            }
    return {"threshold": None, "precision": 0.0, "recall": 0.0, "mean_lead_weeks": 0.0, "n_alerted": 0}


def feature_importance(model) -> dict:
    """Which features the trained model relies on, largest first (tree importances, or |coefficients| scaled to sum to 1)."""
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        values = np.abs(model[-1].coef_[0])
        values = values / values.sum() if values.sum() else values
    return dict(sorted(zip(FEATURE_NAMES, map(float, values)), key=lambda kv: -kv[1]))
