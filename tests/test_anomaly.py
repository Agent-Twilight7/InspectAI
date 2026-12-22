"""Memory bank construction, scoring, heatmaps and the detector end to end."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from src.anomaly.detector import AnomalyDetector, calibrate, percentile_key
from src.anomaly.memory_bank import MemoryBank, allocate_quotas, sample_patches
from src.anomaly.postprocessing import anomaly_map, binarize, image_score
from src.data.transforms import build_image_transform
from src.models.base import FeatureExtractor


def _unit(rng, n, c=8):
    x = rng.normal(size=(n, c)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class PixelExtractor(FeatureExtractor):
    """Tiny deterministic 'backbone': 4x4 average-pooled RGB plus a bias channel."""

    name = "pixel"
    feature_dim = 4

    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.freeze()

    def _forward_features(self, images):
        pooled = torch.nn.functional.avg_pool2d(images, 4)  # (B,3,h,w)
        bias = torch.ones_like(pooled[:, :1])
        return torch.cat([pooled, bias], 1).permute(0, 2, 3, 1)

    def grid_size(self, image_size):
        return image_size // 4, image_size // 4


# ------------------------------------------------------------ memory bank --


def test_quotas_spread_evenly_and_respect_cap():
    rng = np.random.default_rng(0)
    quotas = allocate_quotas([100] * 7, 50, rng)
    assert quotas.sum() == 50 and quotas.max() - quotas.min() <= 1
    assert allocate_quotas([3, 100], 50, np.random.default_rng(0)).tolist() == [3, 47]
    assert allocate_quotas([5, 5], 50, rng).tolist() == [5, 5]  # nothing to drop


def test_sampling_is_deterministic_and_records_sources():
    rng = np.random.default_rng(1)
    per_image = [_unit(rng, 30) for _ in range(5)]
    a, stats = sample_patches(per_image, 40, seed=7)
    b, _ = sample_patches(per_image, 40, seed=7)
    c, _ = sample_patches(per_image, 40, seed=8)
    assert a.shape == (40, 8) and np.array_equal(a, b) and not np.array_equal(a, c)
    assert stats["num_source_images"] == 5 and stats["available_patches"] == 150
    _, few = sample_patches(per_image, 3, seed=7)
    assert few["num_source_images"] == 3


def test_memory_bank_query_and_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    bank = MemoryBank.from_patches([_unit(rng, 50)], max_patches=50, seed=0, metadata={"backbone": "x"})
    assert np.allclose(np.linalg.norm(bank.embeddings, axis=1), 1.0, atol=1e-5)
    assert np.allclose(bank.query(bank.embeddings[:5]), 0.0, atol=1e-5)
    single = MemoryBank(np.array([[1.0, 0, 0]], dtype=np.float32))
    assert single.query(np.array([[-2.0, 0, 0]]))[0] == pytest.approx(2.0)  # opposite direction
    assert single.query(np.array([[0, 3.0, 0]]))[0] == pytest.approx(1.0)   # orthogonal
    bank.save(tmp_path)
    loaded = MemoryBank.load(tmp_path)
    assert loaded.metadata["sampling"]["num_patches"] == 50
    assert np.allclose(loaded.query(bank.embeddings[5:9]), 0.0, atol=1e-5)
    with pytest.raises(ValueError):
        bank.query(np.zeros((2, 3), dtype=np.float32))


# --------------------------------------------------------- postprocessing --


def test_image_score_is_mean_of_top_k_percent():
    grid = np.arange(100, dtype=np.float32).reshape(10, 10)
    assert image_score(grid, 1.0) == 99.0
    assert image_score(grid, 5.0) == pytest.approx(np.mean([95, 96, 97, 98, 99]))
    assert image_score(np.zeros((2, 2)), 1.0) == 0.0  # at least one patch
    with pytest.raises(ValueError):
        image_score(grid, 0)


def test_anomaly_map_dimensions_and_mask():
    grid = np.zeros((16, 16), dtype=np.float32)
    grid[8, 8] = 1.0
    amap = anomaly_map(grid, (300, 200), sigma=4.0)
    assert amap.shape == (300, 200) and amap.dtype == np.float32
    peak = np.unravel_index(amap.argmax(), amap.shape)
    assert abs(peak[0] - 159) < 15 and abs(peak[1] - 106) < 15
    mask = binarize(amap, amap.max() / 2)
    assert mask.shape == amap.shape and set(np.unique(mask)) <= {0, 1}


def test_calibration_uses_percentiles_of_normal_data():
    scores = np.linspace(0, 1, 101)
    maps = np.linspace(0, 2, 101 * 4).reshape(101, 2, 2)
    cal = calibrate(scores, maps, [95.0, 99.0])
    assert cal["image_thresholds"][percentile_key(95)] == pytest.approx(0.95)
    assert cal["pixel_thresholds"]["p99"] == pytest.approx(np.percentile(maps, 99))
    assert cal["num_validation_images"] == 101


# --------------------------------------------------------------- detector --


def test_detector_flags_synthetic_defect():
    rng = np.random.default_rng(3)
    extractor = PixelExtractor()
    transform = build_image_transform(32, [0.5] * 3, [0.5] * 3)

    def normal_image():
        return Image.fromarray((100 + rng.integers(0, 5, (48, 48, 3))).astype(np.uint8))

    normals = [normal_image() for _ in range(6)]
    patches = [extractor.extract_features(transform(im).unsqueeze(0))[0].reshape(-1, 4).numpy() for im in normals]
    bank = MemoryBank.from_patches(patches, max_patches=200, seed=0)
    detector = AnomalyDetector(extractor, bank, transform, top_k_percent=5, gaussian_sigma=2)

    defect = np.asarray(normal_image()).copy()
    defect[10:22, 10:22] = [250, 10, 10]
    normal_pred = detector.predict(normal_image())
    defect_pred = detector.predict(Image.fromarray(defect))
    assert defect_pred.score > normal_pred.score * 5
    assert defect_pred.anomaly_map.shape == (48, 48)  # original size by default
    assert detector.predict(Image.fromarray(defect), output_hw=(20, 30)).anomaly_map.shape == (20, 30)
    assert defect_pred.is_anomalous is None and defect_pred.mask is None  # uncalibrated
    assert set(defect_pred.timings_ms) >= {"feature_extraction", "nn_search", "total"}

    detector.calibration = calibrate(np.array([normal_pred.score] * 3),
                                     normal_pred.anomaly_map[None], [99.0])
    calibrated = detector.predict(Image.fromarray(defect))
    assert calibrated.is_anomalous is True and calibrated.mask.any()
