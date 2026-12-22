"""Backbone-agnostic nearest-neighbour anomaly detector and threshold calibration."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image

from src.anomaly.memory_bank import MemoryBank
from src.anomaly.postprocessing import anomaly_map, binarize, image_score
from src.data.transforms import load_rgb
from src.models.base import FeatureExtractor
from src.utils.device import synchronize


def percentile_key(percentile: float) -> str:
    """Stable dictionary key for a percentile, e.g. 97.5 -> 'p97.5'."""
    return f"p{float(percentile):g}"


@dataclass
class Prediction:
    """Result of inspecting one image."""

    score: float
    is_anomalous: bool | None          # None when the detector is not calibrated
    image_threshold: float | None
    anomaly_map: np.ndarray            # (H, W) float32 at the requested output size
    mask: np.ndarray | None            # (H, W) uint8 0/1, thresholded with the pixel threshold
    distance_grid: np.ndarray          # (h, w) raw patch distances
    timings_ms: dict[str, float]


class AnomalyDetector:
    """Scores images by cosine distance to the nearest normal patch.

    Works with any :class:`FeatureExtractor`; the backbone only influences
    the embeddings it produces.
    """

    def __init__(
        self,
        extractor: FeatureExtractor,
        memory_bank: MemoryBank,
        transform: Callable[[Image.Image], torch.Tensor],
        top_k_percent: float = 1.0,
        gaussian_sigma: float = 4.0,
        calibration: dict[str, Any] | None = None,
        image_percentile: float = 99.0,
        pixel_percentile: float = 99.0,
    ) -> None:
        self.extractor = extractor
        self.memory_bank = memory_bank
        self.transform = transform
        self.top_k_percent = top_k_percent
        self.gaussian_sigma = gaussian_sigma
        self.calibration = calibration
        self.image_percentile = image_percentile
        self.pixel_percentile = pixel_percentile

    # ------------------------------------------------------------ thresholds --

    @property
    def image_threshold(self) -> float | None:
        if not self.calibration:
            return None
        return float(self.calibration["image_thresholds"][percentile_key(self.image_percentile)])

    @property
    def pixel_threshold(self) -> float | None:
        if not self.calibration:
            return None
        return float(self.calibration["pixel_thresholds"][percentile_key(self.pixel_percentile)])

    @property
    def display_range(self) -> tuple[float, float]:
        """Fixed heatmap colour range: normal median -> blue, pixel threshold -> mid-scale."""
        if not self.calibration:
            return 0.0, 1.0
        low = float(self.calibration["pixel_median"])
        high = low + 2.0 * (self.pixel_threshold - low)
        return low, high

    # ------------------------------------------------------------- inference --

    def distance_grids(self, batch: torch.Tensor) -> tuple[np.ndarray, float, float]:
        """Patch distances ``(B, h, w)`` plus feature-extraction and NN-search time (ms)."""
        device = self.extractor.device
        start = time.perf_counter()
        features = self.extractor.extract_features(batch)
        synchronize(device)
        extracted = time.perf_counter()
        b, h, w, c = features.shape
        distances = self.memory_bank.query(features.reshape(-1, c).cpu().numpy())
        searched = time.perf_counter()
        return distances.reshape(b, h, w), (extracted - start) * 1e3, (searched - extracted) * 1e3

    def predict(self, image: Image.Image | Any, output_hw: tuple[int, int] | None = None) -> Prediction:
        """Inspect one image. ``output_hw`` defaults to the original image size."""
        start = time.perf_counter()
        rgb = load_rgb(image)
        batch = self.transform(rgb).unsqueeze(0)
        preprocessed = time.perf_counter()
        grids, feature_ms, search_ms = self.distance_grids(batch)
        post_start = time.perf_counter()
        grid = grids[0]
        score = image_score(grid, self.top_k_percent)
        size = output_hw or (rgb.height, rgb.width)
        amap = anomaly_map(grid, size, self.gaussian_sigma)
        threshold, pixel_threshold = self.image_threshold, self.pixel_threshold
        mask = binarize(amap, pixel_threshold) if pixel_threshold is not None else None
        end = time.perf_counter()
        timings = {
            "preprocess": (preprocessed - start) * 1e3,
            "feature_extraction": feature_ms,
            "nn_search": search_ms,
            "postprocess": (end - post_start) * 1e3,
            "total": (end - start) * 1e3,
        }
        return Prediction(
            score=score,
            is_anomalous=None if threshold is None else bool(score > threshold),
            image_threshold=threshold,
            anomaly_map=amap,
            mask=mask,
            distance_grid=grid,
            timings_ms=timings,
        )


def calibrate(val_scores: np.ndarray, val_maps: np.ndarray, percentiles: list[float]) -> dict[str, Any]:
    """Thresholds from NORMAL validation data only.

    Image thresholds are percentiles of the validation image scores; pixel
    thresholds are percentiles of every validation pixel score. The two are
    calibrated independently.
    """
    val_scores = np.asarray(val_scores, dtype=np.float64)
    pixels = np.asarray(val_maps, dtype=np.float64).ravel()
    return {
        "num_validation_images": int(len(val_scores)),
        "image_thresholds": {percentile_key(p): float(np.percentile(val_scores, p)) for p in percentiles},
        "pixel_thresholds": {percentile_key(p): float(np.percentile(pixels, p)) for p in percentiles},
        "pixel_median": float(np.median(pixels)),
        "val_score_stats": {
            "min": float(val_scores.min()),
            "mean": float(val_scores.mean()),
            "max": float(val_scores.max()),
        },
    }
