"""Evaluate calibrated detectors on the untouched test set and compare backbones.

Writes per backbone:  reports/results/<category>/<backbone>/{metrics.json, per_image.csv, ...}
                      reports/figures/<category>/<backbone>/{roc.png, confusion_matrix.png, <failure groups>/}
Writes comparison:    reports/results/<category>/comparison.{csv,md}, cross_model_errors.csv
                      reports/figures/<category>/roc_comparison.png, side_by_side/

Usage:
    python scripts/evaluate.py [--backbone resnet18] [--skip-error-analysis]
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import pandas as pd

from src.data.dataset import load_or_create_split
from src.data.visualization import plot_roc_curves
from src.evaluation.comparison import comparison_table, plot_side_by_side, to_markdown
from src.evaluation.error_analysis import cross_model_table, run_error_analysis
from src.evaluation.evaluator import evaluate_detector, save_result
from src.models import BACKBONES
from src.pipeline import load_detector
from src.utils.config import load_config, resolve_path
from src.utils.device import set_seed
from src.utils.logging import get_logger, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--backbone", choices=BACKBONES, action="append")
    parser.add_argument("--skip-error-analysis", action="store_true")
    args = parser.parse_args()
    setup_logging()
    log = get_logger("evaluate")
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    data = cfg["data"]
    category = data["category"]
    split = load_or_create_split(resolve_path(data["root"]), category, resolve_path(data["split_dir"]),
                                 data["val_fraction"], cfg["seed"])
    results_root = resolve_path(cfg["evaluation"]["results_dir"]) / category
    figures_root = resolve_path(cfg["evaluation"]["figures_dir"]) / category
    map_size = cfg["evaluation"]["map_size"]

    # Inference (and its timing) for every backbone first; plotting afterwards.
    backbones = args.backbone or BACKBONES
    results = {}
    for backbone in backbones:
        detector = load_detector(resolve_path(cfg["models"][backbone]["artifact_dir"]), cfg["runtime"]["device"])
        results[backbone] = evaluate_detector(detector, split["test"], map_size)
        del detector

    for backbone, result in results.items():
        artifact_dir = resolve_path(cfg["models"][backbone]["artifact_dir"])
        save_result(result, results_root / backbone, figures_root / backbone, artifact_dir)
        if not args.skip_error_analysis:
            summary = run_error_analysis(results_root / backbone, artifact_dir, figures_root / backbone,
                                         cfg["evaluation"]["num_examples"])
            log.info("Error analysis", extra={"fields": {k: summary[k] for k in ("false_positives", "false_negatives")}})

    if len(results) > 1:
        table = comparison_table({name: r.metrics for name, r in results.items()})
        table.to_csv(results_root / "comparison.csv")
        (results_root / "comparison.md").write_text(to_markdown(table), encoding="utf-8")
        print(table.to_string())
        plot_roc_curves({n: (*r.roc, r.metrics["image"]["auroc"]) for n, r in results.items() if r.roc},
                        figures_root / "roc_comparison.png", f"{category}: image-level ROC")
        cross = cross_model_table({n: r.per_image for n, r in results.items()})
        cross.to_csv(results_root / "cross_model_errors.csv", index=False, float_format="%.5f")
        plot_side_by_side(results, split["test"], figures_root / "side_by_side")
        (results_root / "split_info.json").write_text(json.dumps({
            "memory_bank_images": len(split["train"]), "validation_images": len(split["val"]),
            "test_images": len(split["test"]), "split_file": f"{data['split_dir']}/{category}.json"}, indent=2))


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
