"""API tests with an in-memory detector (no dataset, no pretrained weights)."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.anomaly.detector import AnomalyDetector, calibrate
from src.anomaly.memory_bank import MemoryBank
from src.api.main import create_app
from src.api.service import InspectionService
from src.data.transforms import build_image_transform
from tests.test_anomaly import PixelExtractor


def _png(size=(40, 30), value=120) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.full((size[1], size[0], 3), value, np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture()
def client():
    extractor = PixelExtractor()
    transform = build_image_transform(32, [0.5] * 3, [0.5] * 3)
    normal = transform(Image.open(io.BytesIO(_png()))).unsqueeze(0)
    patches = extractor.extract_features(normal)[0].reshape(-1, 4).numpy()
    bank = MemoryBank.from_patches([patches], 100, 0, metadata={"backbone": "pixel", "category": "test"})
    detector = AnomalyDetector(extractor, bank, transform, top_k_percent=1, gaussian_sigma=1)
    detector.calibration = calibrate(np.array([0.01, 0.02]), np.zeros((2, 4, 4)) + 0.01, [99.0])
    service = InspectionService({"pixel": detector}, {"device": "cpu"})
    with TestClient(create_app(service)) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok" and response.json()["models_loaded"] == ["pixel"]


def test_models(client):
    models = client.get("/models").json()["models"]
    assert models[0]["name"] == "pixel"


def test_predict_returns_score_and_heatmap(client):
    response = client.post("/predict", files={"file": ("a.png", _png(value=250), "image/png")},
                           data={"backbone": "pixel", "include_mask": "true"})
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "anomalous" and body["score"] > body["threshold"]
    heatmap = Image.open(io.BytesIO(base64.b64decode(body["heatmap_png_base64"])))
    assert heatmap.size == (40, 30)  # original image size
    assert "mask_png_base64" in body and body["inference_ms"] > 0


@pytest.mark.parametrize("payload", [b"", b"not an image at all", _png()[:50]])
def test_invalid_image_is_rejected(client, payload):
    response = client.post("/predict", files={"file": ("x.png", payload, "image/png")}, data={"backbone": "pixel"})
    assert response.status_code == 400


def test_unknown_backbone(client):
    response = client.post("/predict", files={"file": ("a.png", _png(), "image/png")}, data={"backbone": "nope"})
    assert response.status_code == 400 and "Available" in response.json()["detail"]


def test_no_models_loaded_returns_503():
    with TestClient(create_app(InspectionService({}, {"device": "cpu"}))) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", files={"file": ("a.png", _png(), "image/png")}).status_code == 503
