"""Configuration loading and project-relative path resolution."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``base`` with ``updates`` merged in recursively."""
    merged = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(
    path: str | Path | None = None, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Load a YAML config.

    Resolution order for the file: explicit ``path``, the ``INSPECTAI_CONFIG``
    environment variable, then ``configs/default.yaml``.
    """
    chosen = path or os.environ.get("INSPECTAI_CONFIG") or DEFAULT_CONFIG_PATH
    config_path = resolve_path(chosen)
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if overrides:
        config = deep_update(config, overrides)
    return config


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the project root unless it is absolute."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def save_config(config: dict[str, Any], path: Path) -> None:
    """Write a config snapshot as YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
