"""Validate a manually downloaded MVTec AD category.

MVTec AD requires accepting the CC BY-NC-SA 4.0 license on the official
website, so this script does not download anything. It checks the extracted
folder (structure, counts, mask correspondence, readability) and never
writes inside ``data/``.

Usage:
    python scripts/download_data.py --category transistor
"""

from __future__ import annotations

import argparse
import json
import sys

import _bootstrap  # noqa: F401

from src.data.dataset import validate_category
from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger, setup_logging

INSTRUCTIONS = """
MVTec AD must be downloaded manually:
  1. Open https://www.mvtec.com/research-teaching/datasets/mvtec-ad and click Download.
  2. Accept the CC BY-NC-SA 4.0 license and download '{category}.tar.xz'.
  3. Extract it into {root} so that {root}/{category}/train/good exists:
       cd {root}
       tar -xf {category}.tar.xz
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--category", default=None)
    args = parser.parse_args()
    setup_logging()
    log = get_logger("download_data")

    cfg = load_config(args.config)
    category = args.category or cfg["data"]["category"]
    root = resolve_path(cfg["data"]["root"])
    if not (root / category / "train" / "good").is_dir():
        log.error("Dataset not found at %s", root / category)
        print(INSTRUCTIONS.format(category=category, root=root))
        return 1

    report = validate_category(root, category)
    print(json.dumps(report, indent=2))
    if report["errors"]:
        log.error("Validation failed with %d error(s)", len(report["errors"]))
        return 1
    log.info("Dataset valid", extra={"fields": {"category": category, "train": report["num_train_good"],
                                                "test": report["num_test"], "masks": report["num_masks"]}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
