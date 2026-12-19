"""Measuring the detector on labelled test images."""
import numpy as np

GOOD = "good"


def roc_auc(labels, scores) -> float:
    """Probability that a random defective part (label 1) scores above a random good one; ties count half."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    defective, good = scores[labels == 1], scores[labels == 0]
    if not len(defective) or not len(good):
        raise ValueError("AUROC needs both good and defective images")
    difference = defective[:, None] - good[None, :]
    return float(((difference > 0) + 0.5 * (difference == 0)).mean())


def detection_report(labels, scores, limit: float) -> dict:
    """Accuracy, precision and recall for defects when scores above `limit` are flagged."""
    labels, flagged = np.asarray(labels), np.asarray(scores) > limit
    tp, fp = int((flagged & (labels == 1)).sum()), int((flagged & (labels == 0)).sum())
    fn = int((~flagged & (labels == 1)).sum())
    return {"accuracy": float((flagged == (labels == 1)).mean()),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0}
