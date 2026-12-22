"""End-to-end orchestration shared by scripts, experiments, the API and the demo.

* :func:`build_artifact` - normal-only memory bank + threshold calibration.
* :func:`load_detector`  - rebuild a detector from a self-describing artifact.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.anomaly.detector import AnomalyDetector, calibrate
from src.anomaly.memory_bank import METADATA_FILE, MemoryBank
from src.data.dataset import MVTecDataset, Sample, load_or_create_split
from src.data.transforms import transform_from_config
from src.models import build_extractor
from src.models.base import FeatureExtractor
from src.utils.config import resolve_path, save_config
from src.utils.device import resolve_device, set_seed, synchronize
from src.utils.logging import get_logger

CALIBRATION_FILE = "calibration.json"
log = get_logger(__name__)


def extract_patch_sets(
    extractor: FeatureExtractor, samples: list[Sample], transform, batch_size: int
) -> tuple[list[np.ndarray], float]:
    """Per-image ``(h*w, C)`` embeddings and the total feature-extraction time (s)."""
    loader = DataLoader(MVTecDataset(samples, transform), batch_size=batch_size, shuffle=False, num_workers=0)
    patch_sets: list[np.ndarray] = []
    elapsed = 0.0
    for images, _, _, _ in loader:
        start = time.perf_counter()
        feats = extractor.extract_features(images)
        synchronize(extractor.device)
        elapsed += time.perf_counter() - start
        flat = feats.reshape(feats.shape[0], -1, feats.shape[-1]).cpu().numpy()
        patch_sets.extend(flat)
    return patch_sets, elapsed


def score_samples(detector: AnomalyDetector, samples: list[Sample], map_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Image scores ``(N,)`` and anomaly maps ``(N, map_size, map_size)``."""
    scores, maps = [], []
    for sample in samples:
        pred = detector.predict(sample.image_path, output_hw=(map_size, map_size))
        scores.append(pred.score)
        maps.append(pred.anomaly_map)
    return np.asarray(scores), np.stack(maps).astype(np.float32)


def build_artifact(cfg: dict[str, Any], backbone: str, artifact_dir: Path | None = None) -> Path:
    """Build a normal-only memory bank for ``backbone`` and calibrate thresholds.

    Only ``train/good`` images are used: the memory-bank split for fitting
    and the held-out validation split for thresholds. Test data is untouched.
    """
    set_seed(cfg["seed"])
    device = resolve_device(cfg["runtime"]["device"])
    model_cfg = cfg["models"][backbone]
    out_dir = artifact_dir or resolve_path(model_cfg["artifact_dir"])
    data_cfg = cfg["data"]
    split = load_or_create_split(resolve_path(data_cfg["root"]), data_cfg["category"],
                                 resolve_path(data_cfg["split_dir"]), data_cfg["val_fraction"], cfg["seed"])

    extractor = build_extractor(backbone, model_cfg, device)
    transform = transform_from_config(cfg["preprocessing"])
    image_size = cfg["preprocessing"]["image_size"]
    grid = extractor.grid_size(image_size)
    log.info("Building memory bank", extra={"fields": {
        "backbone": backbone, "device": str(device), "memory_bank_images": len(split["train"]),
        "validation_images": len(split["val"]), "input": f"{image_size}x{image_size}",
        "grid": f"{grid[0]}x{grid[1]}", "feature_dim": extractor.feature_dim}})

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    patch_sets, extract_s = extract_patch_sets(extractor, split["train"], transform, cfg["runtime"]["batch_size"])
    observed = (patch_sets[0].shape[0], patch_sets[0].shape[1])
    if observed != (grid[0] * grid[1], extractor.feature_dim):
        raise RuntimeError(f"unexpected patch embedding shape {observed}")

    fit_start = time.perf_counter()
    bank = MemoryBank.from_patches(patch_sets, cfg["memory_bank"]["max_patches"], cfg["seed"], metadata={
        "category": data_cfg["category"],
        "backbone": backbone,
        "model_config": model_cfg,
        "preprocessing": cfg["preprocessing"],
        "anomaly": cfg["anomaly"],
        "threshold": cfg["threshold"],
        "grid_size": list(grid),
        "split_file": str(Path(data_cfg["split_dir"]) / f"{data_cfg['category']}.json"),
        "memory_bank_images": len(split["train"]),
        "feature_extraction_s": round(extract_s, 3),
        "device": str(device),
    })
    bank.metadata["index_fit_s"] = round(time.perf_counter() - fit_start, 3)
    if device.type == "cuda":
        bank.metadata["peak_gpu_memory_mb_build"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
    bank.save(out_dir)
    log.info("Memory bank saved", extra={"fields": {"dir": str(out_dir), **bank.metadata["sampling"]}})

    detector = _make_detector(extractor, bank, cfg, calibration=None)
    val_scores, val_maps = score_samples(detector, split["val"], cfg["evaluation"]["map_size"])
    thr = cfg["threshold"]
    percentiles = sorted({*thr["sensitivity_percentiles"], thr["image_percentile"], thr["pixel_percentile"]})
    calibration = calibrate(val_scores, val_maps, percentiles)
    calibration["validation_images"] = [s.image_path.name for s in split["val"]]
    calibration["validation_scores"] = [float(s) for s in val_scores]
    (out_dir / CALIBRATION_FILE).write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    save_config(cfg, out_dir / "config.yaml")
    log.info("Calibrated thresholds", extra={"fields": {
        "image_thresholds": calibration["image_thresholds"], "pixel_thresholds": calibration["pixel_thresholds"]}})
    return out_dir


def _make_detector(extractor, bank: MemoryBank, cfg: dict[str, Any], calibration) -> AnomalyDetector:
    return AnomalyDetector(
        extractor=extractor,
        memory_bank=bank,
        transform=transform_from_config(cfg["preprocessing"]),
        top_k_percent=cfg["anomaly"]["top_k_percent"],
        gaussian_sigma=cfg["anomaly"]["gaussian_sigma"],
        calibration=calibration,
        image_percentile=cfg["threshold"]["image_percentile"],
        pixel_percentile=cfg["threshold"]["pixel_percentile"],
    )


def load_detector(
    artifact_dir: Path, device: torch.device | str | None = None, pretrained: bool = True
) -> AnomalyDetector:
    """Recreate a calibrated detector from ``artifact_dir`` (metadata drives everything)."""
    if not (artifact_dir / METADATA_FILE).exists():
        raise FileNotFoundError(f"no memory bank in {artifact_dir}; run scripts/build_memory_bank.py first")
    bank = MemoryBank.load(artifact_dir)
    meta = bank.metadata
    device = device if isinstance(device, torch.device) else resolve_device(device)
    extractor = build_extractor(meta["backbone"], meta["model_config"], device, pretrained=pretrained)
    calibration_path = artifact_dir / CALIBRATION_FILE
    calibration = json.loads(calibration_path.read_text(encoding="utf-8")) if calibration_path.exists() else None
    cfg = {key: meta[key] for key in ("preprocessing", "anomaly", "threshold")}
    return _make_detector(extractor, bank, cfg, calibration)
