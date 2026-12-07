"""Metric definitions used everywhere (paper Section II-E).

  sensitivity (recall) = TP / (TP + FN)      specificity = TN / (TN + FP)
  precision = TP / (TP + FP)                 F1 = 2 * precision * recall / (precision + recall)
  accuracy = (TP + TN) / N                   ROC-AUC = P(score(sick) > score(healthy))
  Brier score = mean((p - y)^2)  (lower = better calibrated)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return {"auc": float(roc_auc_score(y_true, proba)), "sensitivity": float(sens),
            "specificity": float(spec), "precision": float(prec), "f1": float(f1),
            "accuracy": float((tp + tn) / len(y_true)), "brier": float(brier_score_loss(y_true, proba)),
            "threshold": float(threshold), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}
