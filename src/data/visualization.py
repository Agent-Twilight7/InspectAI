"""Plotting and heatmap rendering shared by reports, the API and the demo."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

BACKBONE_COLORS = {"resnet18": "#1f77b4", "dinov2_small": "#d62728"}


# ----------------------------------------------------------- heatmap images --


def colorize(anomaly_map: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Map scores to an RGB uint8 JET heatmap using a fixed [vmin, vmax] range."""
    scale = max(vmax - vmin, 1e-8)
    normalized = np.clip((anomaly_map - vmin) / scale, 0.0, 1.0)
    bgr = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def overlay(image_rgb: np.ndarray, heatmap_rgb: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a heatmap onto an image of the same size."""
    if heatmap_rgb.shape[:2] != image_rgb.shape[:2]:
        heatmap_rgb = cv2.resize(heatmap_rgb, (image_rgb.shape[1], image_rgb.shape[0]))
    return cv2.addWeighted(image_rgb, 1 - alpha, heatmap_rgb, alpha, 0)


def resize_rgb(image: Image.Image, size: int) -> np.ndarray:
    """Square-resize a PIL image to an RGB uint8 array for side-by-side display."""
    return np.asarray(image.convert("RGB").resize((size, size), Image.BILINEAR))


# ------------------------------------------------------------ report plots --


def plot_roc_curves(curves: dict[str, tuple[np.ndarray, np.ndarray, float | None]], path: Path, title: str) -> None:
    """Plot ROC curves; ``curves[name] = (fpr, tpr, auc)``."""
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, (fpr, tpr, auc) in curves.items():
        label = f"{name} (AUROC={auc:.3f})" if auc is not None else name
        ax.plot(fpr, tpr, label=label, color=BACKBONE_COLORS.get(name), lw=2)
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title=title, xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right")
    save_figure(fig, path)


def plot_confusion_matrix(matrix: np.ndarray, path: Path, title: str) -> None:
    """2x2 confusion matrix with counts (rows = actual, columns = predicted)."""
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(matrix, cmap="Blues")
    labels = ["normal", "anomalous"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels,
           xlabel="Predicted", ylabel="Actual", title=title)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center",
                color="white" if value > matrix.max() / 2 else "black", fontsize=13)
    save_figure(fig, path)


def plot_inspection_panel(
    image_rgb: np.ndarray,
    gt_mask: np.ndarray,
    anomaly_map: np.ndarray,
    display_range: tuple[float, float],
    score: float,
    threshold: float,
    actual: str,
    predicted: str,
    path: Path,
    title: str = "",
) -> None:
    """Five-panel figure: image | GT mask | heatmap | overlay | verdict text."""
    heat = colorize(anomaly_map, *display_range)
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.8]})
    panels = [(image_rgb, "Original"), (gt_mask, "Ground-truth mask"),
              (heat, "Predicted heatmap"), (overlay(image_rgb, heat), "Overlay")]
    for ax, (data, name) in zip(axes, panels):
        ax.imshow(data, cmap="gray" if data.ndim == 2 else None, vmin=0, vmax=1 if data.ndim == 2 else None)
        ax.set_title(name)
        ax.axis("off")
    correct = actual == predicted
    axes[4].axis("off")
    axes[4].text(0.02, 0.5,
                 f"score: {score:.4f}\nthreshold: {threshold:.4f}\n\nactual: {actual}\npredicted: {predicted}\n\n"
                 + ("correct" if correct else "ERROR"),
                 fontsize=12, va="center", family="monospace", color="black" if correct else "#c00000")
    if title:
        fig.suptitle(title)
    save_figure(fig, path)


def plot_image_grid(images: Sequence[np.ndarray], titles: Sequence[str], path: Path, cols: int = 5) -> None:
    """Grid of RGB images with titles (dataset overview)."""
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.2 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, name in zip(axes.flat, images, titles):
        ax.imshow(image)
        ax.set_title(name, fontsize=9)
    save_figure(fig, path)


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
