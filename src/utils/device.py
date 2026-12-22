"""Device selection and reproducibility helpers."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def resolve_device(preference: str | None = "auto") -> torch.device:
    """Pick a torch device.

    ``auto`` (or ``None``) selects CUDA when available, else CPU. The
    ``INSPECTAI_DEVICE`` environment variable overrides ``auto``.
    """
    pref = (preference or "auto").lower()
    if pref == "auto":
        pref = os.environ.get("INSPECTAI_DEVICE", "auto").lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{pref}' requested but CUDA is not available.")
    return torch.device(pref)


def device_info(device: torch.device) -> dict[str, Any]:
    """Describe the active device for logging and the health endpoint."""
    info: dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            gpu_name=props.name,
            gpu_total_memory_mb=round(props.total_memory / 2**20),
            cuda_version=torch.version.cuda,
        )
    return info


def synchronize(device: torch.device) -> None:
    """Block until queued CUDA work finishes so timings are accurate."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch and request deterministic cuDNN kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
