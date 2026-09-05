"""Probability metrics and explicit exploratory threshold selection."""
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, recall_score, roc_auc_score, roc_curve)


def validate_probabilities(y, probabilities):
    y, p = np.asarray(y), np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Labels and probabilities must be aligned nonempty vectors")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Labels must be binary")
    return y, p


def metrics(y, probabilities, threshold=0.5):
    y, p = validate_probabilities(y, probabilities)
    if len(np.unique(y)) != 2 or not 0 <= threshold <= 1:
        raise ValueError("Both classes and a threshold in [0, 1] are required")
    pred = p >= threshold
    fpr, tpr, _ = roc_curve(y, p)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"roc_auc": float(roc_auc_score(y, p)),
            "pr_auc_average_precision": float(average_precision_score(y, p)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "ks": float(np.max(tpr - fpr)), "brier": float(brier_score_loss(y, p)),
            "threshold": float(threshold),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def select_threshold(y, probabilities, fp_cost=1.0, fn_cost=1.0):
    y, p = validate_probabilities(y, probabilities)
    if not np.isfinite([fp_cost, fn_cost]).all() or min(fp_cost, fn_cost) < 0 or fp_cost + fn_cost == 0:
        raise ValueError("Costs must be finite, nonnegative, and not both zero")
    # A documented 0.01 grid; ties choose the smallest threshold.
    curve = []
    for t in np.linspace(0, 1, 101):
        pred = p >= t
        cost = fp_cost * np.sum(pred & (y == 0)) + fn_cost * np.sum(~pred & (y == 1))
        curve.append({"threshold": float(t), "mean_cost": float(cost / len(y))})
    best = min(curve, key=lambda row: row["mean_cost"])
    return {**best, "fp_cost": fp_cost, "fn_cost": fn_cost, "curve": curve,
            "status": "Exploratory: selected on OOF labels, requires independent validation"}
