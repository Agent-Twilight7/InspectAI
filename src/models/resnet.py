"""ResNet-18 (ImageNet) intermediate-layer feature extractor."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.models.base import FeatureExtractor

_LAYER_DIMS = {"layer1": 64, "layer2": 128, "layer3": 256}
_LAYER_DOWNSAMPLES = {"layer1": 2, "layer2": 3, "layer3": 4}  # stride-2 stages after the stem conv


def _conv_out(size: int) -> int:
    """Output size of a 3x3/7x7 stride-2 conv or pool with 'same'-style padding."""
    return (size - 1) // 2 + 1


class ResNet18Extractor(FeatureExtractor):
    """Spatial features from a frozen ResNet-18 ``layer1``/``layer2``/``layer3``.

    The fully connected head and deeper layers are discarded. With a 224x224
    input, ``layer2`` yields a 28x28 grid of 128-d embeddings (stride 8).
    """

    name = "resnet18"

    def __init__(self, layer: str = "layer2", pretrained: bool = True) -> None:
        super().__init__()
        if layer not in _LAYER_DIMS:
            raise ValueError(f"layer must be one of {sorted(_LAYER_DIMS)}")
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        stages = [net.layer1, net.layer2, net.layer3]
        depth = list(_LAYER_DIMS).index(layer) + 1
        self.body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, *stages[:depth])
        self.layer = layer
        self.feature_dim = _LAYER_DIMS[layer]
        self.freeze()

    def _forward_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.body(images).permute(0, 2, 3, 1)  # (B,C,h,w) -> (B,h,w,C)

    def grid_size(self, image_size: int) -> tuple[int, int]:
        size = _conv_out(image_size)  # conv1 stride 2
        for _ in range(_LAYER_DOWNSAMPLES[self.layer] - 1):
            size = _conv_out(size)  # maxpool, then each later stride-2 stage
        return size, size
