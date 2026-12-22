"""Common interface for frozen spatial feature extractors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch import nn


class FeatureExtractor(nn.Module, ABC):
    """Frozen backbone that maps images to L2-normalized patch embeddings.

    ``extract_features(images[B,3,H,W]) -> embeddings[B,h,w,C]`` is the only
    method the anomaly pipeline relies on; it never needs to know which
    backbone produced the features.
    """

    name: str = "base"
    feature_dim: int = 0

    @abstractmethod
    def _forward_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return raw (unnormalized) features shaped ``(B, h, w, C)``."""

    @abstractmethod
    def grid_size(self, image_size: int) -> tuple[int, int]:
        """Spatial grid ``(h, w)`` produced for a square ``image_size`` input."""

    def freeze(self) -> None:
        """Disable gradients and switch to evaluation mode permanently."""
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> "FeatureExtractor":
        """Backbones are frozen: training mode is never enabled."""
        return super().train(False)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @torch.inference_mode()
    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract L2-normalized spatial patch embeddings ``(B, h, w, C)``."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"expected images shaped (B,3,H,W), got {tuple(images.shape)}")
        features = self._forward_features(images.to(self.device, non_blocking=True))
        expected = (images.shape[0], *self.grid_size(images.shape[-1]), self.feature_dim)
        if tuple(features.shape) != expected:
            raise RuntimeError(f"{self.name}: feature shape {tuple(features.shape)} != expected {expected}")
        return F.normalize(features.float(), p=2, dim=-1)
