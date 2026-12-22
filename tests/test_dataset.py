"""Dataset discovery, mask correspondence, validation and split consistency."""

from __future__ import annotations

import json

import pytest
import torch

from src.data.dataset import (
    MVTecDataset,
    discover_test,
    discover_train,
    load_or_create_split,
    split_train_val,
    validate_category,
)
from src.data.transforms import build_image_transform
from tests.conftest import CATEGORY

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def test_discovers_train_and_test(mvtec_root):
    assert len(discover_train(mvtec_root, CATEGORY)) == 10
    test = discover_test(mvtec_root, CATEGORY)
    assert sorted({s.defect_type for s in test}) == ["good", "scratch"]
    assert sum(s.label for s in test) == 2


def test_masks_correspond_to_defective_images(mvtec_root):
    for s in discover_test(mvtec_root, CATEGORY):
        if s.label == 0:
            assert s.mask_path is None
        else:
            assert s.mask_path.name == f"{s.image_path.stem}_mask.png"
            assert s.mask_path.parent.name == s.image_path.parent.name


def test_dataset_item_shapes(mvtec_root):
    ds = MVTecDataset(discover_test(mvtec_root, CATEGORY), build_image_transform(32, MEAN, STD), map_size=16)
    image, mask, label, _ = ds[len(ds) - 1]
    assert image.shape == (3, 32, 32) and image.dtype == torch.float32
    assert mask.shape == (16, 16) and set(mask.unique().tolist()) <= {0, 1}
    assert label == 1 and mask.sum() > 0
    _, good_mask, good_label, _ = ds[0]
    assert good_label == 0 and good_mask.sum() == 0


def test_validation_passes_and_detects_missing_mask(mvtec_root):
    assert validate_category(mvtec_root, CATEGORY)["errors"] == []
    (mvtec_root / CATEGORY / "ground_truth" / "scratch" / "001_mask.png").unlink()
    errors = validate_category(mvtec_root, CATEGORY)["errors"]
    assert any("missing mask" in e for e in errors)


def test_split_is_deterministic_and_disjoint(mvtec_root):
    samples = discover_train(mvtec_root, CATEGORY)
    a_train, a_val = split_train_val(samples, 0.2, seed=1)
    b_train, b_val = split_train_val(list(reversed(samples)), 0.2, seed=1)
    assert [s.image_path for s in a_val] == [s.image_path for s in b_val]
    assert len(a_val) == 2 and len(a_train) == 8
    assert not {s.image_path for s in a_train} & {s.image_path for s in a_val}


def test_split_file_is_reused_and_guards_mismatch(mvtec_root, tmp_path):
    split_dir = tmp_path / "splits"
    first = load_or_create_split(mvtec_root, CATEGORY, split_dir, 0.2, seed=3)
    record = json.loads((split_dir / f"{CATEGORY}.json").read_text())
    assert record["num_validation"] == 2
    second = load_or_create_split(mvtec_root, CATEGORY, split_dir, 0.2, seed=3)
    assert [s.image_path for s in first["val"]] == [s.image_path for s in second["val"]]
    # Test images never enter the train/val split.
    assert all(s.image_path.parent.parent.name == "train" for s in first["train"] + first["val"])
    with pytest.raises(ValueError):
        load_or_create_split(mvtec_root, CATEGORY, split_dir, 0.2, seed=4)
