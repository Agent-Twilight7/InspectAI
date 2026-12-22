"""Common evaluator: identical test images, metrics and outputs for every backbone."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.anomaly.detector import AnomalyDetector
from src.data.dataset import Sample
from src.data.transforms import load_mask
from src.data.visualization import plot_confusion_matrix, plot_roc_curves
from src.evaluation.metrics import (
    image_level_metrics,
    mask_iou,
    pixel_level_metrics,
    roc_points,
    safe_auroc,
)
from src.utils.config import PROJECT_ROOT
from src.utils.logging import get_logger

MAPS_FILE = "test_maps.npz"
log = get_logger(__name__)


@dataclass
class EvaluationResult:
    """Everything produced by evaluating one detector on the test set."""

    backbone: str
    metrics: dict[str, Any]
    per_image: pd.DataFrame
    per_defect: pd.DataFrame
    sensitivity: pd.DataFrame
    maps: np.ndarray       # (N, S, S) float32 anomaly maps
    masks: np.ndarray      # (N, S, S) uint8 ground truth
    roc: tuple[np.ndarray, np.ndarray] | None


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def run_test_inference(
    detector: AnomalyDetector, samples: list[Sample], map_size: int, warmup: int = 3
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, float | None]:
    """Predict every test image one at a time (batch size 1, realistic latency)."""
    device = detector.extractor.device
    for sample in samples[:warmup]:  # CUDA kernels / allocator warm-up, not timed
        detector.predict(sample.image_path, output_hw=(map_size, map_size))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rows, maps, masks = [], [], []
    for sample in samples:
        pred = detector.predict(sample.image_path, output_hw=(map_size, map_size))
        mask = load_mask(sample.mask_path, map_size)
        maps.append(pred.anomaly_map)
        masks.append(mask)
        rows.append({
            "image": sample.name,
            "image_path": _relative(sample.image_path),
            "defect_type": sample.defect_type,
            "label": sample.label,
            "score": pred.score,
            "predicted": int(bool(pred.is_anomalous)),
            "mask_area_fraction": float(mask.mean()),
            **{f"{k}_ms": v for k, v in pred.timings_ms.items()},
        })
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    return pd.DataFrame(rows), np.stack(maps).astype(np.float32), np.stack(masks), peak


def _per_image_localization(df: pd.DataFrame, maps: np.ndarray, masks: np.ndarray, threshold: float) -> None:
    """Add per-image pixel recall and IoU (defective images only)."""
    recalls, ious = [], []
    for amap, mask, label in zip(maps, masks, df["label"]):
        pred = amap >= threshold
        if label == 1 and mask.any():
            recalls.append(float(pred[mask.astype(bool)].mean()))
            ious.append(mask_iou(mask, pred))
        else:
            recalls.append(np.nan)
            ious.append(np.nan)
    df["pixel_recall"] = recalls
    df["iou"] = ious
    df["flagged_area_fraction"] = (maps >= threshold).mean(axis=(1, 2))


def _per_defect_table(df: pd.DataFrame, maps: np.ndarray, masks: np.ndarray, pixel_threshold: float) -> pd.DataFrame:
    """Detection and localization broken down by defect type."""
    good = df["label"] == 0
    rows = []
    for defect, group in df[~good].groupby("defect_type"):
        idx = group.index.to_numpy()
        pix = pixel_level_metrics(masks[idx], maps[idx], pixel_threshold)
        both = df[good | (df["defect_type"] == defect)]
        rows.append({
            "defect_type": defect,
            "n_images": len(group),
            "detected": int(group["predicted"].sum()),
            "image_recall": float(group["predicted"].mean()),
            "image_auroc_vs_good": safe_auroc(both["label"], both["score"]),
            "mean_score": float(group["score"].mean()),
            "mean_mask_area_pct": float(group["mask_area_fraction"].mean() * 100),
            "pixel_auroc": pix["auroc"],
            "pixel_recall": pix["recall"],
            "pixel_precision": pix["precision"],
            "pixel_f1": pix["f1"],
            "mean_iou": float(group["iou"].mean()),
        })
    return pd.DataFrame(rows)


def _sensitivity_table(df: pd.DataFrame, calibration: dict[str, Any], maps, masks) -> pd.DataFrame:
    """Image and pixel metrics at every calibrated percentile threshold."""
    rows = []
    for key, image_thr in calibration["image_thresholds"].items():
        img = image_level_metrics(df["label"].to_numpy(), df["score"].to_numpy(), image_thr)
        pix = pixel_level_metrics(masks, maps, calibration["pixel_thresholds"][key])
        rows.append({"percentile": key, "image_threshold": image_thr, "image_precision": img["precision"],
                     "image_recall": img["recall"], "image_f1": img["f1"], "image_fpr": img["fpr"],
                     "image_fnr": img["fnr"], "pixel_threshold": pix["threshold"],
                     "pixel_precision": pix["precision"], "pixel_recall": pix["recall"], "pixel_f1": pix["f1"]})
    return pd.DataFrame(rows)


def _latency_summary(df: pd.DataFrame) -> dict[str, float]:
    summary = {}
    for column in ("total", "preprocess", "feature_extraction", "nn_search", "postprocess"):
        values = df[f"{column}_ms"]
        summary[f"{column}_mean"] = float(values.mean())
    summary["total_median"] = float(df["total_ms"].median())
    summary["total_p95"] = float(df["total_ms"].quantile(0.95))
    return summary


def evaluate_detector(detector: AnomalyDetector, samples: list[Sample], map_size: int) -> EvaluationResult:
    """Run the full evaluation for one calibrated detector."""
    if detector.calibration is None:
        raise ValueError("detector is not calibrated; build the artifact first")
    meta = detector.memory_bank.metadata
    df, maps, masks, peak_mb = run_test_inference(detector, samples, map_size)
    image_thr, pixel_thr = detector.image_threshold, detector.pixel_threshold
    _per_image_localization(df, maps, masks, pixel_thr)
    labels, scores = df["label"].to_numpy(), df["score"].to_numpy()

    metrics = {
        "backbone": meta["backbone"],
        "category": meta["category"],
        "device": str(detector.extractor.device),
        "num_test_images": len(df),
        "num_normal": int((labels == 0).sum()),
        "num_anomalous": int((labels == 1).sum()),
        "num_validation_images": detector.calibration["num_validation_images"],
        "image_threshold_percentile": detector.image_percentile,
        "pixel_threshold_percentile": detector.pixel_percentile,
        "map_size": map_size,
        "image": image_level_metrics(labels, scores, image_thr),
        "pixel": pixel_level_metrics(masks, maps, pixel_thr),
        "latency_ms": _latency_summary(df),
        "peak_gpu_memory_mb_inference": round(peak_mb, 1) if peak_mb is not None else None,
        "memory_bank": {
            "num_patches": meta["num_patches"],
            "feature_dim": meta["feature_dim"],
            "size_mb": round(meta["size_bytes"] / 2**20, 2),
            "grid_size": meta["grid_size"],
            "input_size": meta["preprocessing"]["image_size"],
            "num_source_images": meta["sampling"]["num_source_images"],
            "build_feature_extraction_s": meta["feature_extraction_s"],
        },
        "display_range": list(detector.display_range),
    }
    log.info("Evaluated", extra={"fields": {
        "backbone": meta["backbone"], "image_auroc": metrics["image"]["auroc"],
        "pixel_auroc": metrics["pixel"]["auroc"], "f1": metrics["image"]["f1"],
        "latency_ms": round(metrics["latency_ms"]["total_mean"], 1)}})
    return EvaluationResult(
        backbone=meta["backbone"], metrics=metrics, per_image=df,
        per_defect=_per_defect_table(df, maps, masks, pixel_thr),
        sensitivity=_sensitivity_table(df, detector.calibration, maps, masks),
        maps=maps, masks=masks, roc=roc_points(labels, scores),
    )


def save_result(result: EvaluationResult, results_dir: Path, figures_dir: Path | None, maps_dir: Path | None) -> None:
    """Persist metrics (JSON/CSV), optional figures and the raw maps (for error analysis)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")
    result.per_image.to_csv(results_dir / "per_image.csv", index=False, float_format="%.6g")
    result.per_defect.to_csv(results_dir / "per_defect.csv", index=False, float_format="%.4f")
    result.sensitivity.to_csv(results_dir / "threshold_sensitivity.csv", index=False, float_format="%.4f")
    if maps_dir is not None:
        maps_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(maps_dir / MAPS_FILE, maps=result.maps.astype(np.float16), masks=result.masks)
    if figures_dir is not None:
        name = result.backbone
        if result.roc is not None:
            plot_roc_curves({name: (*result.roc, result.metrics["image"]["auroc"])},
                            figures_dir / "roc.png", f"Image-level ROC: {name}")
        plot_confusion_matrix(np.array(result.metrics["image"]["confusion_matrix"]),
                              figures_dir / "confusion_matrix.png", f"{name} @ p{result.metrics['image_threshold_percentile']:g}")


def load_maps(maps_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load anomaly maps and masks saved by :func:`save_result`."""
    data = np.load(maps_dir / MAPS_FILE)
    return data["maps"].astype(np.float32), data["masks"]


def image_rgb(path: str, size: int) -> np.ndarray:
    """Load a stored (project-relative) image path as a square RGB array."""
    full = Path(path) if Path(path).is_absolute() else PROJECT_ROOT / path
    return np.asarray(Image.open(full).convert("RGB").resize((size, size), Image.BILINEAR))
