"""Failure-case mining and visualization from saved evaluation outputs.

Needs no model: it reads ``per_image.csv``, ``per_defect.csv``,
``metrics.json`` and the cached anomaly maps written by the evaluator.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.visualization import plot_inspection_panel
from src.evaluation.evaluator import image_rgb, load_maps

LABELS = {0: "normal", 1: "anomalous"}


def select_cases(df: pd.DataFrame, n: int) -> dict[str, pd.DataFrame]:
    """Pick the failure groups to inspect."""
    normal, defect = df[df["label"] == 0], df[df["label"] == 1]
    return {
        "false_positives": normal[normal["predicted"] == 1].sort_values("score", ascending=False).head(n),
        "false_negatives": defect[defect["predicted"] == 0].sort_values("score").head(n),
        "high_scoring_normals": normal.sort_values("score", ascending=False).head(n),
        "low_scoring_defects": defect.sort_values("score").head(n),
    }


def summarize(df: pd.DataFrame, per_defect: pd.DataFrame, metrics: dict[str, Any]) -> dict[str, Any]:
    """Data-driven facts that the written analysis is based on."""
    threshold = metrics["image"]["threshold"]
    defect = df[df["label"] == 1]
    normal = df[df["label"] == 0]
    fn = defect[defect["predicted"] == 0]
    detected = defect[defect["predicted"] == 1]
    return {
        "backbone": metrics["backbone"],
        "image_threshold": threshold,
        "false_positives": int(((df["label"] == 0) & (df["predicted"] == 1)).sum()),
        "false_negatives": int(len(fn)),
        "false_negatives_by_defect": fn["defect_type"].value_counts().to_dict(),
        "normal_score_max": float(normal["score"].max()),
        "defect_score_min": float(defect["score"].min()),
        "mean_mask_area_pct_missed": float(fn["mask_area_fraction"].mean() * 100) if len(fn) else None,
        "mean_mask_area_pct_detected": float(detected["mask_area_fraction"].mean() * 100) if len(detected) else None,
        "worst_localization": per_defect.sort_values("pixel_auroc")[["defect_type", "pixel_auroc", "pixel_f1", "mean_iou"]]
                                        .head(2).to_dict(orient="records"),
    }


def run_error_analysis(results_dir: Path, maps_dir: Path, figures_dir: Path, num_examples: int = 6) -> dict[str, Any]:
    """Write failure-case panels and ``error_summary.json`` for one backbone."""
    df = pd.read_csv(results_dir / "per_image.csv")
    per_defect = pd.read_csv(results_dir / "per_defect.csv")
    metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    maps, masks = load_maps(maps_dir)
    display = tuple(metrics["display_range"])
    threshold, size = metrics["image"]["threshold"], metrics["map_size"]

    for group, rows in select_cases(df, num_examples).items():
        for rank, (idx, row) in enumerate(rows.iterrows()):
            plot_inspection_panel(
                image_rgb(row["image_path"], size), masks[idx], maps[idx], display,
                row["score"], threshold, LABELS[row["label"]], LABELS[row["predicted"]],
                figures_dir / group / f"{rank:02d}_{row['image'].replace('/', '_')}.png",
                title=f"{metrics['backbone']} | {group.replace('_', ' ')} | {row['image']}",
            )
    # One correctly handled example per defect type, for reference.
    for defect, group in df[(df["label"] == 1) & (df["predicted"] == 1)].groupby("defect_type"):
        idx = group["score"].idxmax()
        row = df.loc[idx]
        plot_inspection_panel(image_rgb(row["image_path"], size), masks[idx], maps[idx], display,
                              row["score"], threshold, "anomalous", "anomalous",
                              figures_dir / "true_positives" / f"{defect}.png",
                              title=f"{metrics['backbone']} | detected {defect} | {row['image']}")

    summary = summarize(df, per_defect, metrics)
    (results_dir / "error_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def cross_model_table(per_image: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join per-image predictions of several backbones to see shared vs unique errors."""
    merged = None
    for name, df in per_image.items():
        part = df[["image", "defect_type", "label", "score", "predicted"]].rename(
            columns={"score": f"score_{name}", "predicted": f"pred_{name}"})
        merged = part if merged is None else merged.merge(part, on=["image", "defect_type", "label"])
    pred_cols = [c for c in merged.columns if c.startswith("pred_")]
    wrong = merged[pred_cols].ne(merged["label"], axis=0)
    merged["wrong_by"] = wrong.apply(lambda r: ",".join(c[5:] for c in pred_cols if r[c]), axis=1)
    return merged
