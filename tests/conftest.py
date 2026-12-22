"""Shared fixtures: a tiny synthetic MVTec-style category (no real data needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

CATEGORY = "widget"


def _write_image(path: Path, rng: np.random.Generator, defect: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = (np.full((64, 64, 3), 120) + rng.integers(0, 10, (64, 64, 3))).astype(np.uint8)
    if defect:
        image[20:30, 20:30] = 255
    Image.fromarray(image).save(path)


def _write_mask(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[20:30, 20:30] = 255
    Image.fromarray(mask).save(path)


@pytest.fixture()
def mvtec_root(tmp_path: Path) -> Path:
    """Create ``<tmp>/widget`` with 10 train, 3 good test and 2 'scratch' test images."""
    rng = np.random.default_rng(0)
    base = tmp_path / CATEGORY
    for i in range(10):
        _write_image(base / "train" / "good" / f"{i:03d}.png", rng)
    for i in range(3):
        _write_image(base / "test" / "good" / f"{i:03d}.png", rng)
    for i in range(2):
        _write_image(base / "test" / "scratch" / f"{i:03d}.png", rng, defect=True)
        _write_mask(base / "ground_truth" / "scratch" / f"{i:03d}_mask.png")
    return tmp_path
