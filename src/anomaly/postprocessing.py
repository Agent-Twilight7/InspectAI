"""Turn patch distances into image scores, pixel maps and binary masks."""

from __future__ import annotations

import math

import cv2
import numpy as np

SIGMA_REFERENCE_SIZE = 256  # gaussian_sigma in the config is expressed at this map size


def image_score(distance_grid: np.ndarray, top_k_percent: float) -> float:
    """Mean of the highest ``top_k_percent`` % patch distances (at least one patch)."""
    if not 0 < top_k_percent <= 100:
        raise ValueError("top_k_percent must be in (0, 100]")
    flat = np.sort(distance_grid.ravel())[::-1]
    k = max(1, math.ceil(flat.size * top_k_percent / 100.0))
    return float(flat[:k].mean())


def anomaly_map(distance_grid: np.ndarray, output_hw: tuple[int, int], sigma: float) -> np.ndarray:
    """Bilinearly upsample a ``(h, w)`` distance grid to ``output_hw`` and smooth it.

    ``sigma`` is defined for a 256-px map and is scaled with the output size
    so the smoothing footprint is resolution independent.
    """
    height, width = output_hw
    upsampled = cv2.resize(distance_grid.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    if sigma > 0:
        scaled = sigma * max(height, width) / SIGMA_REFERENCE_SIZE
        upsampled = cv2.GaussianBlur(upsampled, (0, 0), sigmaX=scaled, sigmaY=scaled)
    return upsampled


def binarize(anomaly_map_: np.ndarray, threshold: float) -> np.ndarray:
    """Binary anomaly mask (uint8 0/1)."""
    return (anomaly_map_ >= threshold).astype(np.uint8)
