"""Backbone registry: build a frozen feature extractor by name."""

from __future__ import annotations

from typing import Any

import torch

from src.models.base import FeatureExtractor

BACKBONES = ("resnet18", "dinov2_small")


def build_extractor(
    name: str, model_cfg: dict[str, Any], device: torch.device, pretrained: bool = True
) -> FeatureExtractor:
    """Instantiate a backbone from its config block and move it to ``device``."""
    if name == "resnet18":
        from src.models.resnet import ResNet18Extractor

        extractor: FeatureExtractor = ResNet18Extractor(layer=model_cfg.get("layer", "layer2"), pretrained=pretrained)
    elif name == "dinov2_small":
        from src.models.dinov2 import DINOv2Extractor

        extractor = DINOv2Extractor(hf_name=model_cfg.get("hf_name", "facebook/dinov2-small"), pretrained=pretrained)
    else:
        raise ValueError(f"unknown backbone '{name}'; choose from {BACKBONES}")
    return extractor.to(device)
