"""Explicit preprocessing shared by every backbone.

Both models receive exactly the same tensor: RGB, resized (no crop) to a
square ``image_size``, scaled to [0, 1] and normalized with ImageNet
statistics (which both ResNet-18 and DINOv2 were trained with).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T


def build_image_transform(
    image_size: int, mean: Sequence[float], std: Sequence[float]
) -> T.Compose:
    """Return the image pipeline: resize -> tensor -> normalize."""
    return T.Compose(
        [
            T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
            T.ToTensor(),
            T.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def transform_from_config(preprocessing: dict[str, Any]) -> T.Compose:
    """Build the image transform from the ``preprocessing`` config block."""
    return build_image_transform(
        preprocessing["image_size"], preprocessing["mean"], preprocessing["std"]
    )


def load_rgb(path_or_image: Any) -> Image.Image:
    """Open an image (path or PIL) as RGB; grayscale categories are replicated to 3 channels."""
    image = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    return image.convert("RGB")


def load_mask(path: Any | None, size: int) -> np.ndarray:
    """Load a binary ground-truth mask resized (nearest) to ``size`` x ``size``.

    ``path=None`` denotes a defect-free image and yields an all-zero mask.
    """
    if path is None:
        return np.zeros((size, size), dtype=np.uint8)
    mask = Image.open(path).convert("L").resize((size, size), Image.NEAREST)
    return (np.asarray(mask) > 127).astype(np.uint8)


def denormalize(tensor: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """Invert normalization for display: (3,H,W) tensor -> (H,W,3) uint8."""
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    image = (tensor.cpu() * std_t + mean_t).clamp(0, 1)
    return (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
