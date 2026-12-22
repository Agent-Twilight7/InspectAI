"""Feature-extractor shapes, normalization and freezing (no pretrained downloads)."""

from __future__ import annotations

import pytest
import torch
from transformers import Dinov2Config

from src.models.dinov2 import DINOv2Extractor
from src.models.resnet import ResNet18Extractor


@pytest.fixture(scope="module")
def resnet() -> ResNet18Extractor:
    return ResNet18Extractor(layer="layer2", pretrained=False)


@pytest.fixture(scope="module")
def dino() -> DINOv2Extractor:
    config = Dinov2Config(hidden_size=48, num_hidden_layers=1, num_attention_heads=4,
                          intermediate_size=96, patch_size=14, image_size=224)
    return DINOv2Extractor(pretrained=False, config=config)


@pytest.mark.parametrize("size,grid", [(224, 28), (280, 35)])
def test_resnet_layer2_shape(resnet, size, grid):
    feats = resnet.extract_features(torch.randn(2, 3, size, size))
    assert feats.shape == (2, grid, grid, 128)
    assert resnet.grid_size(size) == (grid, grid)


@pytest.mark.parametrize("size,grid", [(224, 16), (280, 20)])
def test_dino_patch_grid_excludes_cls(dino, size, grid):
    feats = dino.extract_features(torch.randn(2, 3, size, size))
    assert feats.shape == (2, grid, grid, 48)  # grid*grid tokens, CLS removed


def test_dino_rejects_size_not_divisible_by_patch(dino):
    with pytest.raises(ValueError):
        dino.extract_features(torch.randn(1, 3, 225, 225))


@pytest.mark.parametrize("name", ["resnet", "dino"])
def test_features_are_l2_normalized_and_frozen(request, name):
    model = request.getfixturevalue(name)
    feats = model.extract_features(torch.randn(1, 3, 224, 224))
    norms = feats.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    assert not feats.requires_grad
    assert all(not p.requires_grad for p in model.parameters())
    model.train()
    assert not model.training


def test_rejects_bad_input_shape(resnet):
    with pytest.raises(ValueError):
        resnet.extract_features(torch.randn(3, 224, 224))
