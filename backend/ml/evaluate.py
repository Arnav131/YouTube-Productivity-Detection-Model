"""
Evaluation metrics helper for multi-class content classification.

Selects models by Macro F1 (not accuracy alone) and computes per-class precision,
recall, F1, confusion matrix, and probability log-loss when calibrated probs exist.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

LABEL_NAMES = {
    0: "technical_education",
    1: "other_educational",
    2: "entertainment",
}
LABELS = [0, 1, 2]
TARGET_NAMES = [LABEL_NAMES[i] for i in LABELS]


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_proba: np.ndarray | None = None,
) -> dict:
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=LABELS,
        target_names=TARGET_NAMES,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": round(float(report[name]["precision"]), 4),
            "recall": round(float(report[name]["recall"]), 4),
            "f1": round(float(report[name]["f1-score"]), 4),
            "support": int(report[name]["support"]),
        }
        for name in TARGET_NAMES
    }

    metrics: dict = {
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "macro_f1": round(float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr, labels=LABELS).tolist(),
        "labels": TARGET_NAMES,
    }
    if y_proba is not None:
        clipped = np.clip(y_proba, 1e-12, 1.0)
        clipped = clipped / clipped.sum(axis=1, keepdims=True)
        metrics["log_loss"] = round(float(log_loss(y_true_arr, clipped, labels=LABELS)), 4)
    return metrics
