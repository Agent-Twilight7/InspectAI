"""Exploratory data analysis for one MVTec AD category.

Writes:
  reports/results/<category>/dataset_summary.json
  reports/figures/<category>/dataset_samples.png
  reports/figures/<category>/defect_area.png

Usage:
    python scripts/explore_data.py --category transistor
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data.dataset import discover_test, discover_train, load_or_create_split, validate_category
from src.data.visualization import plot_image_grid, save_figure, resize_rgb
from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger, setup_logging


def mask_area_table(test_samples) -> pd.DataFrame:
    """Fraction of image area covered by each ground-truth defect mask."""
    rows = []
    for s in test_samples:
        if s.mask_path is None:
            continue
        mask = np.asarray(Image.open(s.mask_path).convert("L")) > 127
        rows.append({"defect_type": s.defect_type, "image": s.image_path.name,
                     "area_fraction": float(mask.mean()), "empty_mask": bool(mask.sum() == 0)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--category", default=None)
    args = parser.parse_args()
    setup_logging()
    log = get_logger("explore_data")

    cfg = load_config(args.config)
    category = args.category or cfg["data"]["category"]
    root = resolve_path(cfg["data"]["root"])
    results_dir = resolve_path(cfg["evaluation"]["results_dir"]) / category
    figures_dir = resolve_path(cfg["evaluation"]["figures_dir"]) / category
    results_dir.mkdir(parents=True, exist_ok=True)

    report = validate_category(root, category)
    if report["errors"]:
        raise SystemExit(f"Dataset invalid: {report['errors']}")
    split = load_or_create_split(root, category, resolve_path(cfg["data"]["split_dir"]),
                                 cfg["data"]["val_fraction"], cfg["seed"])

    areas = mask_area_table(discover_test(root, category))
    area_stats = (areas.groupby("defect_type")["area_fraction"]
                  .agg(["count", "min", "median", "mean", "max"]).round(5))
    summary = {
        **report,
        "split": {"memory_bank": len(split["train"]), "validation": len(split["val"]),
                  "test": len(split["test"])},
        "mask_area_fraction_by_defect": area_stats.reset_index().to_dict(orient="records"),
        "empty_masks": int(areas["empty_mask"].sum()),
    }
    (results_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Split sizes", extra={"fields": summary["split"]})
    print(area_stats.to_string())

    # One normal training image plus up to two examples of every test type.
    train = discover_train(root, category)
    picks = [("train/good", train[0])]
    for defect in ["good"] + report["defect_types"]:
        typed = [s for s in split["test"] if s.defect_type == defect][:2]
        picks += [(f"test/{defect}", s) for s in typed]
    images, titles = [], []
    for title, s in picks:
        rgb = resize_rgb(Image.open(s.image_path), 256)
        if s.mask_path is not None:
            mask = np.asarray(Image.open(s.mask_path).convert("L").resize((256, 256))) > 127
            rgb = rgb.copy()
            edge = mask ^ np.roll(mask, 1, axis=0) | mask ^ np.roll(mask, 1, axis=1)
            rgb[edge] = [255, 0, 0]
        images.append(rgb)
        titles.append(f"{title}\n{s.image_path.name}")
    plot_image_grid(images, titles, figures_dir / "dataset_samples.png", cols=5)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    groups = [g["area_fraction"].values * 100 for _, g in areas.groupby("defect_type")]
    ax.boxplot(groups, tick_labels=sorted(areas["defect_type"].unique()))
    ax.set(ylabel="defect area (% of image)", title=f"{category}: ground-truth defect size")
    save_figure(fig, figures_dir / "defect_area.png")
    log.info("EDA written", extra={"fields": {"results": str(results_dir), "figures": str(figures_dir)}})


if __name__ == "__main__":
    main()
