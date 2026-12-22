"""MVTec AD discovery, validation, leakage-safe splitting and a torch Dataset.

The directory layout is discovered from disk rather than assumed:
``<root>/<category>/{train/good, test/<type>, ground_truth/<type>/<stem>_mask.png}``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.transforms import load_mask, load_rgb

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
GOOD = "good"


@dataclass(frozen=True)
class Sample:
    """One image with its label (0 normal / 1 anomalous) and optional mask path."""

    image_path: Path
    label: int
    defect_type: str
    mask_path: Path | None = None

    @property
    def name(self) -> str:
        return f"{self.defect_type}/{self.image_path.stem}"


def _images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def category_dir(root: Path, category: str) -> Path:
    """Return the category folder, raising a helpful error when absent."""
    path = root / category
    if not path.is_dir():
        raise FileNotFoundError(
            f"Category folder not found: {path}. Download MVTec AD manually and "
            f"extract it so that {path / 'train' / GOOD} exists (see README)."
        )
    return path


def mask_path_for(image_path: Path, ground_truth_dir: Path) -> Path:
    """MVTec convention: test/<type>/000.png -> ground_truth/<type>/000_mask.png."""
    return ground_truth_dir / image_path.parent.name / f"{image_path.stem}_mask.png"


def discover_train(root: Path, category: str) -> list[Sample]:
    """All defect-free training images (``train/good``)."""
    folder = category_dir(root, category) / "train" / GOOD
    return [Sample(p, 0, GOOD) for p in _images_in(folder)]


def discover_test(root: Path, category: str) -> list[Sample]:
    """All test images; defect types are read from the folder names on disk."""
    base = category_dir(root, category)
    gt_dir = base / "ground_truth"
    samples: list[Sample] = []
    for type_dir in sorted(d for d in (base / "test").iterdir() if d.is_dir()):
        for image_path in _images_in(type_dir):
            if type_dir.name == GOOD:
                samples.append(Sample(image_path, 0, GOOD))
            else:
                mask = mask_path_for(image_path, gt_dir)
                samples.append(Sample(image_path, 1, type_dir.name, mask if mask.exists() else None))
    return samples


def validate_category(root: Path, category: str, check_readable: bool = True) -> dict[str, Any]:
    """Check structure, counts, mask correspondence and readability.

    Returns a report; ``report["errors"]`` is empty when the category is valid.
    Never modifies files.
    """
    errors: list[str] = []
    base = category_dir(root, category)
    for required in ("train/good", "test", "ground_truth"):
        if not (base / required).is_dir():
            errors.append(f"missing folder: {required}")
    if errors:
        return {"category": category, "errors": errors}

    train = discover_train(root, category)
    test = discover_test(root, category)
    counts: dict[str, int] = {}
    for s in test:
        counts[s.defect_type] = counts.get(s.defect_type, 0) + 1

    missing_masks = [s.name for s in test if s.label == 1 and s.mask_path is None]
    errors += [f"missing mask for {name}" for name in missing_masks]
    defect_types = sorted(t for t in counts if t != GOOD)
    gt_types = sorted(d.name for d in (base / "ground_truth").iterdir() if d.is_dir())
    if gt_types != defect_types:
        errors.append(f"ground_truth folders {gt_types} != test defect folders {defect_types}")
    if not train:
        errors.append("train/good contains no images")

    unreadable: list[str] = []
    sizes: dict[str, int] = {}
    if check_readable:
        for s in train + test:
            for path in filter(None, (s.image_path, s.mask_path)):
                try:
                    with Image.open(path) as im:
                        im.verify()
                    with Image.open(path) as im:
                        key = f"{im.size[0]}x{im.size[1]} {im.mode}"
                        sizes[key] = sizes.get(key, 0) + 1
                except Exception as exc:  # noqa: BLE001 - report every unreadable file
                    unreadable.append(f"{path.name}: {exc}")
        errors += [f"unreadable file {u}" for u in unreadable]

    return {
        "category": category,
        "num_train_good": len(train),
        "num_test": len(test),
        "test_counts": counts,
        "defect_types": defect_types,
        "num_masks": sum(1 for s in test if s.mask_path is not None),
        "image_size_modes": sizes,
        "errors": errors,
    }


# ---------------------------------------------------------------- splitting --


def split_train_val(
    samples: list[Sample], val_fraction: float, seed: int
) -> tuple[list[Sample], list[Sample]]:
    """Deterministically split normal training images into memory-bank / validation sets."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    ordered = sorted(samples, key=lambda s: s.image_path.name)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ordered))
    n_val = max(1, int(round(len(ordered) * val_fraction)))
    val_idx = set(order[:n_val].tolist())
    train = [s for i, s in enumerate(ordered) if i not in val_idx]
    val = [s for i, s in enumerate(ordered) if i in val_idx]
    return train, val


def _list_hash(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]


def load_or_create_split(
    root: Path, category: str, split_dir: Path, val_fraction: float, seed: int
) -> dict[str, list[Sample]]:
    """Return ``{"train", "val", "test"}`` samples, persisting the train/val split.

    An existing split file is reused so every backbone and experiment sees
    identical image lists. A mismatch in seed/fraction raises instead of
    silently re-splitting.
    """
    split_path = split_dir / f"{category}.json"
    train_all = discover_train(root, category)
    by_name = {s.image_path.name: s for s in train_all}
    if split_path.exists():
        record = json.loads(split_path.read_text(encoding="utf-8"))
        if record["seed"] != seed or record["val_fraction"] != val_fraction:
            raise ValueError(
                f"{split_path} was created with seed={record['seed']}, "
                f"val_fraction={record['val_fraction']}; delete it to re-split."
            )
        train = [by_name[n] for n in record["memory_bank_images"]]
        val = [by_name[n] for n in record["validation_images"]]
    else:
        train, val = split_train_val(train_all, val_fraction, seed)
        split_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "category": category,
            "seed": seed,
            "val_fraction": val_fraction,
            "num_memory_bank": len(train),
            "num_validation": len(val),
            "memory_bank_images": [s.image_path.name for s in train],
            "validation_images": [s.image_path.name for s in val],
            "sha256_16": _list_hash([s.image_path.name for s in train + val]),
        }
        split_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return {"train": train, "val": val, "test": discover_test(root, category)}


# ------------------------------------------------------------------ dataset --


class MVTecDataset(Dataset):
    """Yields ``(image_tensor, mask_uint8[map_size, map_size], label, index)``."""

    def __init__(self, samples: list[Sample], transform: Callable, map_size: int = 256) -> None:
        self.samples = samples
        self.transform = transform
        self.map_size = map_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        sample = self.samples[index]
        image = self.transform(load_rgb(sample.image_path))
        mask = torch.from_numpy(load_mask(sample.mask_path, self.map_size))
        return image, mask, sample.label, index


def samples_to_records(samples: list[Sample]) -> list[dict[str, Any]]:
    """JSON-friendly view of samples."""
    return [{**asdict(s), "image_path": str(s.image_path), "mask_path": str(s.mask_path) if s.mask_path else None} for s in samples]
