"""Model evaluation and error analysis module for ticket classification."""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def evaluate_classifier(
    model: Any,
    X_test: Sequence[str],
    y_test: Sequence[str],
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Calculate comprehensive classification metrics for a trained model.

    Args:
        model: Trained scikit-learn Pipeline or estimator.
        X_test: Sequence of input text strings.
        y_test: Sequence of ground-truth category strings.
        labels: Optional explicit ordering of class labels.

    Returns:
        Dict containing accuracy, macro precision/recall/F1, per-category breakdown,
        ordered class labels, and confusion matrix.
    """
    y_pred = model.predict(X_test)

    if labels is None:
        if hasattr(model, "classes_"):
            labels = list(model.classes_)
        else:
            labels = sorted(list(set(y_test)))

    acc = float(accuracy_score(y_test, y_pred))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )

    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, average=None, zero_division=0
    )

    per_category: Dict[str, Dict[str, Any]] = {}
    for idx, cat in enumerate(labels):
        per_category[cat] = {
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1": round(float(per_f1[idx]), 4),
            "support": int(per_sup[idx]),
        }

    cm = confusion_matrix(y_test, y_pred, labels=labels)

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "labels": labels,
        "per_category": per_category,
        "confusion_matrix": cm.tolist(),
    }


def get_misclassifications(
    model: Any,
    texts: Sequence[str],
    y_true: Sequence[str],
    max_examples: int = 10,
) -> List[Dict[str, Any]]:
    """Identify sample mistakes made by the model for error analysis.

    Args:
        model: Trained scikit-learn Pipeline or estimator.
        texts: Input ticket texts.
        y_true: Ground truth labels.
        max_examples: Maximum number of misclassified cases to return.

    Returns:
        List of dicts representing misclassified tickets with probabilities.
    """
    y_pred = model.predict(texts)
    has_proba = hasattr(model, "predict_proba")
    if has_proba:
        probas = model.predict_proba(texts)
        classes = list(model.classes_)
    else:
        probas = None
        classes = []

    mistakes: List[Dict[str, Any]] = []

    for idx, (text, true_lbl, pred_lbl) in enumerate(zip(texts, y_true, y_pred)):
        if true_lbl != pred_lbl:
            item: Dict[str, Any] = {
                "sample_index": idx,
                "text_snippet": (text[:180] + "...") if len(text) > 180 else text,
                "true_category": true_lbl,
                "predicted_category": pred_lbl,
            }

            if has_proba and probas is not None:
                row_proba = probas[idx]
                top_indices = np.argsort(row_proba)[::-1][:3]
                item["confidence"] = round(float(row_proba[top_indices[0]]), 4)
                item["top3"] = [
                    {"category": classes[i], "probability": round(float(row_proba[i]), 4)}
                    for i in top_indices
                ]

            mistakes.append(item)
            if len(mistakes) >= max_examples:
                break

    return mistakes
