"""Inference service shared by the FastAPI app and the Gradio demo.

Detectors are loaded once (at start-up) and reused for every request.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.anomaly.detector import AnomalyDetector
from src.data.visualization import colorize, overlay
from src.models import BACKBONES
from src.pipeline import load_detector
from src.utils.config import load_config, resolve_path
from src.utils.device import device_info, resolve_device
from src.utils.logging import get_logger

log = get_logger(__name__)


class UnknownBackboneError(KeyError):
    """Requested backbone is not loaded."""


@dataclass
class InspectionResult:
    backbone: str
    score: float
    threshold: float
    is_anomalous: bool
    latency_ms: float
    timings_ms: dict[str, float]
    image_size: tuple[int, int]      # (width, height)
    heatmap_rgb: np.ndarray          # (H, W, 3) uint8
    overlay_rgb: np.ndarray          # (H, W, 3) uint8
    mask: np.ndarray | None          # (H, W) uint8 0/1

    def summary(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone,
            "score": round(self.score, 6),
            "threshold": round(self.threshold, 6),
            "is_anomalous": self.is_anomalous,
            "decision": "anomalous" if self.is_anomalous else "normal",
            "inference_ms": round(self.latency_ms, 2),
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "image_size": {"width": self.image_size[0], "height": self.image_size[1]},
        }


class InspectionService:
    """Holds one calibrated detector per backbone."""

    def __init__(self, detectors: dict[str, AnomalyDetector], device_description: dict[str, Any]) -> None:
        self.detectors = detectors
        self.device_description = device_description

    @classmethod
    def from_config(cls, config_path: str | None = None) -> "InspectionService":
        """Load every backbone whose artifact exists.

        ``INSPECTAI_ARTIFACTS_DIR`` (optional) overrides the artifact root, so
        a Docker volume can be mounted anywhere; artifact sub-folders keep the
        names from the config (``cnn``, ``vit``).
        """
        cfg = load_config(config_path)
        device = resolve_device(cfg["runtime"]["device"])
        root = os.environ.get("INSPECTAI_ARTIFACTS_DIR")
        detectors: dict[str, AnomalyDetector] = {}
        for name in BACKBONES:
            relative = Path(cfg["models"][name]["artifact_dir"])
            artifact_dir = Path(root) / relative.name if root else resolve_path(relative)
            try:
                detectors[name] = load_detector(artifact_dir, device)
                log.info("Loaded detector", extra={"fields": {"backbone": name, "dir": str(artifact_dir)}})
            except FileNotFoundError as exc:
                log.warning("Skipping backbone: %s", exc)
        service = cls(detectors, device_info(device))
        service.warm_up()
        return service

    def warm_up(self, size: int = 1024, repeats: int = 2) -> None:
        """Run dummy inferences so the first real request does not pay CUDA start-up cost."""
        dummy = Image.fromarray(np.full((size, size, 3), 128, dtype=np.uint8))
        for detector in self.detectors.values():
            for _ in range(repeats):
                detector.predict(dummy)

    @property
    def backbones(self) -> list[str]:
        return list(self.detectors)

    def describe(self) -> list[dict[str, Any]]:
        out = []
        for name, det in self.detectors.items():
            meta = det.memory_bank.metadata
            out.append({"name": name, "category": meta.get("category"), "grid_size": meta.get("grid_size"),
                        "feature_dim": meta.get("feature_dim"), "memory_bank_patches": meta.get("num_patches"),
                        "image_threshold": det.image_threshold,
                        "image_threshold_percentile": det.image_percentile})
        return out

    def predict(self, image: Image.Image, backbone: str) -> InspectionResult:
        if backbone not in self.detectors:
            raise UnknownBackboneError(backbone)
        detector = self.detectors[backbone]
        rgb = image.convert("RGB")
        pred = detector.predict(rgb)
        heat = colorize(pred.anomaly_map, *detector.display_range)
        return InspectionResult(
            backbone=backbone,
            score=pred.score,
            threshold=float(pred.image_threshold),
            is_anomalous=bool(pred.is_anomalous),
            latency_ms=pred.timings_ms["total"],
            timings_ms=pred.timings_ms,
            image_size=rgb.size,
            heatmap_rgb=heat,
            overlay_rgb=overlay(np.asarray(rgb), heat),
            mask=pred.mask,
        )
