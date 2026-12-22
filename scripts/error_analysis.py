"""Re-run error analysis from saved evaluation outputs (no model inference).

Requires scripts/evaluate.py to have run first (it caches anomaly maps in the
artifact folders and writes per-image results).

Usage:
    python scripts/error_analysis.py [--backbone dinov2_small]
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from src.evaluation.error_analysis import run_error_analysis
from src.models import BACKBONES
from src.utils.config import load_config, resolve_path
from src.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--backbone", choices=BACKBONES, action="append")
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    category = cfg["data"]["category"]
    for backbone in args.backbone or BACKBONES:
        summary = run_error_analysis(
            resolve_path(cfg["evaluation"]["results_dir"]) / category / backbone,
            resolve_path(cfg["models"][backbone]["artifact_dir"]),
            resolve_path(cfg["evaluation"]["figures_dir"]) / category / backbone,
            cfg["evaluation"]["num_examples"],
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
