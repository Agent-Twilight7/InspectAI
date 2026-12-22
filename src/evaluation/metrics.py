"""Image- and pixel-level metrics with explicit handling of degenerate cases."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def _single_class(y_true: np.ndarray) -> bool:
    return np.unique(y_true).size < 2


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """AUROC, or ``None`` when only one class is present (AUROC is undefined)."""
    y_true = np.asarray(y_true).ravel()
    if _single_class(y_true):
        return None
    return float(roc_auc_score(y_true, np.asarray(y_score).ravel()))


def roc_points(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """``(fpr, tpr)`` for plotting, or ``None`` for a single-class input."""
    if _single_class(np.asarray(y_true)):
        return None
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return fpr, tpr


def _ratio(num: float, den: float) -> float | None:
    return float(num / den) if den else None


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Confusion-matrix based metrics; undefined ratios are reported as ``None``."""
    y_true = np.asarray(y_true).astype(bool).ravel()
    y_pred = np.asarray(y_pred).astype(bool).ravel()
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": _ratio(fp, fp + tn),
        "fnr": _ratio(fn, fn + tp),
        "accuracy": _ratio(tp + tn, tp + tn + fp + fn),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],  # rows: actual normal/anomalous
    }


def image_level_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    """AUROC (threshold-free) plus thresholded classification metrics."""
    scores = np.asarray(scores)
    return {"auroc": safe_auroc(labels, scores), "threshold": float(threshold),
            **binary_metrics(labels, scores > threshold)}


def pixel_level_metrics(masks: np.ndarray, maps: np.ndarray, threshold: float) -> dict[str, Any]:
    """Pixel AUROC (threshold-free) plus precision/recall/F1 at ``threshold``."""
    flat_masks = np.asarray(masks).ravel()
    flat_maps = np.asarray(maps).ravel()
    result = binary_metrics(flat_masks, flat_maps >= threshold)
    result.pop("confusion_matrix")
    return {"auroc": safe_auroc(flat_masks, flat_maps), "threshold": float(threshold), **result}


def mask_iou(mask: np.ndarray, prediction: np.ndarray) -> float | None:
    """Intersection-over-union of two binary masks (``None`` if both are empty)."""
    mask, prediction = mask.astype(bool), prediction.astype(bool)
    union = np.sum(mask | prediction)
    return float(np.sum(mask & prediction) / union) if union else None
