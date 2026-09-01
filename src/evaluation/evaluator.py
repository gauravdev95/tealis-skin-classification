"""Evaluation utilities.

Macro-averaged F1 is the main metric here because the classes are very
imbalanced. A model that just guesses the biggest class can get high accuracy
but near-zero F1 on the rare, important classes, so we also report per-class
recall.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def compute_metrics(logits_or_probs, y_true, class_names=None):
    """Metrics from model outputs (logits or probs) plus true labels."""
    y_pred = np.argmax(np.asarray(logits_or_probs), axis=1)
    return evaluate_predictions(y_true, y_pred, class_names=class_names)


def evaluate_predictions(y_true, y_pred, class_names=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))

    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0,
    )

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "per_class_precision": prec.tolist(),
        "per_class_recall": rec.tolist(),
        "per_class_f1": f1.tolist(),
        "class_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
