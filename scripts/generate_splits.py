#!/usr/bin/env python3
"""Generate fixed train/val/test split files for the datasets with no
official split: TACO, UAVVaste, IWHR_AI_Lable_Floater_V1.

Groups images by source video/sequence/batch where that signal exists, so
near-duplicate frames never land on both sides of a split:
  - TACO: grouped by its batch_N folder (distinct upload batches).
  - UAVVaste: grouped by filename with trailing digits stripped, which
    collapses e.g. batch_s02_img_0..156 into one group, and also catches
    unprefixed bursts (GOPR0019..0056, photo_2020-10-23_14-02-00..05) that a
    naive "has a batch prefix" check would have missed and left as leaky
    singletons.
  - IWHR_AI_Lable_Floater_V1: no sequence/timestamp signal in the data at
    all (filenames are arbitrary per-package integers) - falls back to a
    plain seeded random split, one singleton group per image.

Output: data/splits/<dataset>.csv with columns (relative_path, split).
"""

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wastebench.splits import assign_splits

from wastebench.paths import SPLITS_DIR


def _write_split_csv(dataset: str, rel_paths: list[str], item_to_split: dict[str, str]):
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SPLITS_DIR / f"{dataset}.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_path", "split"])
        for rel_path in rel_paths:
            writer.writerow([rel_path, item_to_split[rel_path]])

    counts = {}
    for split in item_to_split.values():
        counts[split] = counts.get(split, 0) + 1
    print(f"[{dataset}] wrote {out_path} ({len(rel_paths)} images): {counts}")


def generate_taco():
    from wastebench.datasets import taco

    images = taco._load_all_unsplit()
    groups: dict[str, list[str]] = {}
    for img in images:
        rel = str(Path(img.image_path).relative_to(taco.DATA_ROOT))
        batch = Path(rel).parts[0]  # e.g. "batch_7"
        groups.setdefault(batch, []).append(rel)

    item_to_split = assign_splits(groups)
    _write_split_csv("taco", list(item_to_split.keys()), item_to_split)


def generate_uavvaste():
    from wastebench.datasets import uavvaste

    images = uavvaste._load_all_unsplit()
    images_root = uavvaste.DATA_ROOT / "images"
    groups: dict[str, list[str]] = {}
    for img in images:
        rel = str(Path(img.image_path).relative_to(images_root))
        stem = re.sub(r"\.(jpg|JPG|jpeg|JPEG)$", "", rel)
        key = re.sub(r"[-_]?\d+$", "", stem)
        groups.setdefault(key, []).append(rel)

    item_to_split = assign_splits(groups)
    _write_split_csv("uavvaste", list(item_to_split.keys()), item_to_split)


def generate_iwhr_floater():
    from wastebench.datasets import iwhr_floater

    images = iwhr_floater._load_all_unsplit()
    # No sequence/timestamp signal available - one singleton group per image,
    # which makes assign_splits reduce to a plain seeded random split.
    groups: dict[str, list[str]] = {}
    for img in images:
        rel = str(Path(img.image_path).relative_to(iwhr_floater.DATA_ROOT))
        groups[rel] = [rel]

    item_to_split = assign_splits(groups)
    _write_split_csv("iwhr_floater", list(item_to_split.keys()), item_to_split)


if __name__ == "__main__":
    generate_taco()
    generate_uavvaste()
    generate_iwhr_floater()
