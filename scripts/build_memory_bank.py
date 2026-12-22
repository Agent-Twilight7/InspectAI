"""Build normal-only memory banks and calibrate thresholds.

Usage:
    python scripts/build_memory_bank.py                       # both backbones
    python scripts/build_memory_bank.py --backbone resnet18
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from src.models import BACKBONES
from src.pipeline import build_artifact
from src.utils.config import load_config
from src.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--backbone", choices=BACKBONES, action="append",
                        help="repeatable; defaults to all backbones")
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    for backbone in args.backbone or BACKBONES:
        build_artifact(cfg, backbone)


if __name__ == "__main__":
    main()
