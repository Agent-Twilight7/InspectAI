"""DINOv2 ViT-S/14 patch-token feature extractor (Hugging Face Transformers)."""

from __future__ import annotations

import torch
from transformers import Dinov2Config, Dinov2Model

from src.models.base import FeatureExtractor


class DINOv2Extractor(FeatureExtractor):
    """Spatial patch tokens from the last hidden state of a frozen DINOv2.

    The CLS token (index 0) is dropped; the remaining ``(H/14)*(W/14)`` tokens
    are reshaped row-major back into their 2D grid. A 224x224 input yields a
    16x16 grid of 384-d embeddings. Position embeddings are interpolated by
    the model itself for inputs other than its 518 px pre-training size.
    """

    name = "dinov2_small"

    def __init__(
        self,
        hf_name: str = "facebook/dinov2-small",
        pretrained: bool = True,
        config: Dinov2Config | None = None,
    ) -> None:
        super().__init__()
        if pretrained:
            self.model = Dinov2Model.from_pretrained(hf_name)
        else:  # randomly initialised; used by tests so no download is needed
            self.model = Dinov2Model(config or Dinov2Config(num_hidden_layers=2))
        self.patch_size = int(self.model.config.patch_size)
        self.feature_dim = int(self.model.config.hidden_size)
        self.num_prefix_tokens = 1 + int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.freeze()

    def _forward_features(self, images: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = images.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(f"input {height}x{width} is not divisible by patch size {self.patch_size}")
        hidden = self.model(pixel_values=images).last_hidden_state  # (B, 1+N, C)
        patches = hidden[:, self.num_prefix_tokens:, :]              # drop CLS (and registers)
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        if patches.shape[1] != grid_h * grid_w:
            raise RuntimeError(f"got {patches.shape[1]} patch tokens, expected {grid_h * grid_w}")
        return patches.reshape(batch, grid_h, grid_w, self.feature_dim)

    def grid_size(self, image_size: int) -> tuple[int, int]:
        return image_size // self.patch_size, image_size // self.patch_size
