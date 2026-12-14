import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def metric(y, score, threshold=0.5):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    return {
        "aupr": float(average_precision_score(y, score)),
        "auc": float(roc_auc_score(y, score)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, score)),
    }


def choose_threshold(y, score):
    precision, recall, thresholds = precision_recall_curve(
        np.asarray(y, int), np.asarray(score, float)
    )
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(thresholds),
        where=(precision[:-1] + recall[:-1]) > 0,
    )
    best = np.nanmax(f1)
    tied = np.flatnonzero(np.isclose(f1, best, rtol=0, atol=1e-12))
    idx = tied[np.argmax(thresholds[tied])]
    return float(thresholds[idx]), float(f1[idx])
