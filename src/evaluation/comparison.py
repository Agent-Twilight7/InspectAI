"""Backbone comparison tables and side-by-side heatmap figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data.dataset import Sample
from src.data.visualization import colorize, overlay, resize_rgb, save_figure


def _fmt(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}" if abs(value) < 10 else f"{value:.1f}"
    return str(value)


def comparison_table(metrics: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Rows = metrics, columns = backbones."""
    rows = {
        "Feature grid": lambda m: "x".join(map(str, m["memory_bank"]["grid_size"])) + f"x{m['memory_bank']['feature_dim']}",
        "Image AUROC": lambda m: m["image"]["auroc"],
        "Image precision": lambda m: m["image"]["precision"],
        "Image recall": lambda m: m["image"]["recall"],
        "Image F1": lambda m: m["image"]["f1"],
        "Image FPR": lambda m: m["image"]["fpr"],
        "Image FNR": lambda m: m["image"]["fnr"],
        "Confusion [[TN,FP],[FN,TP]]": lambda m: str(m["image"]["confusion_matrix"]),
        "Pixel AUROC": lambda m: m["pixel"]["auroc"],
        "Pixel precision": lambda m: m["pixel"]["precision"],
        "Pixel recall": lambda m: m["pixel"]["recall"],
        "Pixel F1": lambda m: m["pixel"]["f1"],
        "Image threshold": lambda m: m["image"]["threshold"],
        "Pixel threshold": lambda m: m["pixel"]["threshold"],
        "Latency mean (ms)": lambda m: m["latency_ms"]["total_mean"],
        "Feature extraction (ms)": lambda m: m["latency_ms"]["feature_extraction_mean"],
        "NN search (ms)": lambda m: m["latency_ms"]["nn_search_mean"],
        "Peak GPU memory (MB)": lambda m: m["peak_gpu_memory_mb_inference"],
        "Memory bank patches": lambda m: m["memory_bank"]["num_patches"],
        "Memory bank size (MB)": lambda m: m["memory_bank"]["size_mb"],
    }
    table = {name: {row: _fmt(fn(m)) for row, fn in rows.items()} for name, m in metrics.items()}
    return pd.DataFrame(table)


def to_markdown(df: pd.DataFrame, index: bool = True) -> str:
    """Minimal GitHub-markdown table (avoids an extra dependency)."""
    frame = df.reset_index() if index else df
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body]) + "\n"


def plot_side_by_side(results: dict[str, Any], samples: list[Sample], out_dir: Path) -> None:
    """For one image per test type: original | GT | per-backbone overlay."""
    names = list(results)
    first = next(iter(results.values()))
    df = first.per_image
    size = first.maps.shape[-1]
    for defect, group in df.groupby("defect_type"):
        for idx in group.index[:2]:
            image = resize_rgb(Image.open(samples[idx].image_path), size)
            fig, axes = plt.subplots(1, 2 + len(names), figsize=(3.4 * (2 + len(names)), 3.6))
            axes[0].imshow(image); axes[0].set_title("Original")
            axes[1].imshow(first.masks[idx], cmap="gray", vmin=0, vmax=1); axes[1].set_title("Ground truth")
            for ax, name in zip(axes[2:], names):
                r = results[name]
                heat = colorize(r.maps[idx], *r.metrics["display_range"])
                row = r.per_image.loc[idx]
                verdict = "anomalous" if row["predicted"] else "normal"
                ax.imshow(overlay(image, heat))
                ax.set_title(f"{name}\nscore {row['score']:.3f} -> {verdict}", fontsize=9)
            for ax in axes:
                ax.axis("off")
            fig.suptitle(f"{defect} / {samples[idx].image_path.name}")
            save_figure(fig, out_dir / f"{defect}_{samples[idx].image_path.stem}.png")

