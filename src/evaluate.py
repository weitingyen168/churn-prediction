"""Evaluation helpers: ROC AUC, PR AUC, confusion matrix, classification report."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


@dataclass
class Metrics:
    """Container for the headline classification metrics."""

    roc_auc: float
    pr_auc: float
    f1: float
    confusion: np.ndarray = field(repr=False)
    report: str = field(repr=False)

    def as_row(self) -> dict[str, float]:
        return {
            "roc_auc": round(self.roc_auc, 4),
            "pr_auc": round(self.pr_auc, 4),
            "f1": round(self.f1, 4),
        }


def _positive_scores(estimator, X) -> np.ndarray:
    """Get probability-like scores for the positive class, robustly.

    Falls back to ``decision_function`` and finally to hard predictions so a
    baseline classifier without ``predict_proba`` still yields a ROC AUC.
    """
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    return estimator.predict(X).astype(float)


def evaluate(estimator, X, y_true) -> Metrics:
    """Compute headline metrics for a fitted estimator on (X, y_true)."""
    scores = _positive_scores(estimator, X)
    y_pred = estimator.predict(X)

    return Metrics(
        roc_auc=float(roc_auc_score(y_true, scores)),
        pr_auc=float(average_precision_score(y_true, scores)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        confusion=confusion_matrix(y_true, y_pred),
        report=classification_report(y_true, y_pred, zero_division=0),
    )
