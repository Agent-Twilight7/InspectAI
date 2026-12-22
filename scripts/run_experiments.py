"""Controlled experiments (Section 9). Only one factor changes per run.

Exp 1  CNN vs ViT       : the baseline from scripts/evaluate.py (both backbones, default config).
Exp 2  memory-bank size : max_patches in {1000, 5000, 10000} (+ an uncapped reference).
Exp 3  input resolution : image_size in {224, 280} (280 = 20 x 14, divisible by the ViT patch size).

Every run rebuilds a memory bank from the same split, recalibrates on the same
validation images and evaluates on the same test images. Each run saves its
effective config and its metrics under reports/results/<category>/experiments/.

Usage:
    python scripts/run_experiments.py [--only memory_bank|resolution]
"""

from __future__ import annotations

import argparse
import json
import shutil

import _bootstrap  # noqa: F401
import pandas as pd

from src.data.dataset import load_or_create_split
from src.evaluation.comparison import to_markdown
from src.evaluation.evaluator import evaluate_detector, save_result
from src.models import BACKBONES
from src.pipeline import build_artifact, load_detector
from src.utils.config import deep_update, load_config, resolve_path, save_config
from src.utils.logging import get_logger, setup_logging

EXPERIMENTS = {
    "memory_bank": [("patches_1000", {"memory_bank": {"max_patches": 1000}}),
                    ("patches_5000", {"memory_bank": {"max_patches": 5000}}),
                    ("patches_10000", {"memory_bank": {"max_patches": 10000}}),
                    ("patches_all_reference", {"memory_bank": {"max_patches": 10**9}})],
    "resolution": [("size_224", {"preprocessing": {"image_size": 224}}),
                   ("size_280", {"preprocessing": {"image_size": 280}})],
}
log = get_logger("experiments")


def summary_row(experiment: str, setting: str, metrics: dict) -> dict:
    lat, bank = metrics["latency_ms"], metrics["memory_bank"]
    return {
        "experiment": experiment, "setting": setting, "backbone": metrics["backbone"],
        "input": bank["input_size"], "grid": "x".join(map(str, bank["grid_size"])),
        "bank_patches": bank["num_patches"], "bank_mb": bank["size_mb"],
        "image_auroc": metrics["image"]["auroc"], "image_f1": metrics["image"]["f1"],
        "image_recall": metrics["image"]["recall"], "image_fpr": metrics["image"]["fpr"],
        "pixel_auroc": metrics["pixel"]["auroc"], "pixel_f1": metrics["pixel"]["f1"],
        "latency_ms": lat["total_mean"], "feature_ms": lat["feature_extraction_mean"],
        "nn_search_ms": lat["nn_search_mean"], "peak_gpu_mb": metrics["peak_gpu_memory_mb_inference"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--only", choices=list(EXPERIMENTS))
    args = parser.parse_args()
    setup_logging()
    base = load_config(args.config)
    data = base["data"]
    category = data["category"]
    test = load_or_create_split(resolve_path(data["root"]), category, resolve_path(data["split_dir"]),
                                data["val_fraction"], base["seed"])["test"]
    out_root = resolve_path(base["evaluation"]["results_dir"]) / category / "experiments"

    rows = []
    for experiment, settings in EXPERIMENTS.items():
        if args.only and experiment != args.only:
            continue
        for setting, override in settings:
            cfg = deep_update(base, override)
            for backbone in BACKBONES:
                artifact_dir = resolve_path("artifacts/experiments") / experiment / setting / backbone
                run_dir = out_root / experiment / setting / backbone
                log.info("Run", extra={"fields": {"experiment": experiment, "setting": setting, "backbone": backbone}})
                build_artifact(cfg, backbone, artifact_dir)
                detector = load_detector(artifact_dir, cfg["runtime"]["device"])
                result = evaluate_detector(detector, test, cfg["evaluation"]["map_size"])
                save_result(result, run_dir, figures_dir=None, maps_dir=None)
                save_config(cfg, run_dir / "config.yaml")
                shutil.copy(artifact_dir / "metadata.json", run_dir / "memory_bank_metadata.json")
                rows.append(summary_row(experiment, setting, result.metrics))

    table = pd.DataFrame(rows)
    suffix = f"_{args.only}" if args.only else ""
    table.to_csv(out_root / f"summary{suffix}.csv", index=False, float_format="%.4f")
    (out_root / f"summary{suffix}.md").write_text(to_markdown(table, index=False), encoding="utf-8")
    (out_root / f"summary{suffix}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    main()
