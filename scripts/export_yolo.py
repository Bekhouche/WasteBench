#!/usr/bin/env python3
"""Export a WasteBench dataset to a YOLO-format directory (images symlinked,
labels written as normalized class-xc-yc-w-h txt files).

Supports both taxonomy levels, in separate output trees, so a dataset can be
trained either way:
  - level1 (default): the unified 6-class material taxonomy, so S1 models
    are directly reusable for S2/S3 cross-domain evaluation. Boxes mapped to
    "ignore" are dropped - no reliable material class, so they are not a
    trainable target. Single-class datasets (UAVVaste, IWHR_AI_Lable_Floater_V1)
    have ALL their boxes at level1=ignore and export with zero boxes at this
    level - this is expected, not a bug: single-class
    datasets carry no material signal. Train them at level0 instead.
  - level0: binary waste-vs-background. Every dataset has usable boxes here.

Usage:
    python3 export_yolo.py sortwaste                      # level1, default
    python3 export_yolo.py --level level0 uavvaste iwhr_floater
    python3 export_yolo.py --level level1 zerowaste warp taco
"""

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wastebench.taxonomy import LEVEL1

LEVEL1_CLASSES = [c for c in LEVEL1 if c != "ignore"]  # plastic, paper_cardboard, metal, glass, other
LEVEL0_CLASSES = ["waste"]

EXPORT_ROOT = Path(__file__).resolve().parents[1] / "yolo_exports"


def export_split(images: list, out_root: Path, split: str, level: str, class_to_id: dict):
    img_dir = out_root / "images" / split
    lbl_dir = out_root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    n_images = 0
    n_boxes = 0
    n_dropped = 0
    for img in images:
        src = Path(img.image_path)
        stem = src.stem
        # disambiguate in case two images share a stem (different dirs).
        # Must be a STABLE hash: Python's built-in hash() is randomized per
        # process (PYTHONHASHSEED), so re-running this script in a new
        # process previously produced a different suffix each time and left
        # the prior run's symlinks+labels behind as undetected duplicates
        # (caught via WaRP-D showing exactly 2x its real image/box count
        # after being re-exported individually to pick up a later fix).
        digest = hashlib.md5(str(src).encode()).hexdigest()[:8]
        link_name = f"{stem}_{digest}{src.suffix}"
        link_path = img_dir / link_name
        if not link_path.exists():
            link_path.symlink_to(src.resolve())

        lines = []
        for box in img.boxes:
            label = box.level1 if level == "level1" else box.level0
            if label not in class_to_id:
                n_dropped += 1
                continue
            class_id = class_to_id[label]
            xc = (box.x + box.w / 2) / img.width
            yc = (box.y + box.h / 2) / img.height
            w = box.w / img.width
            h = box.h / img.height
            lines.append(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
            n_boxes += 1

        (lbl_dir / f"{link_name.rsplit('.', 1)[0]}.txt").write_text("\n".join(lines))
        n_images += 1

    return n_images, n_boxes, n_dropped


def write_data_yaml(out_root: Path, splits: list, classes: list):
    lines = [f"path: {out_root}"]
    for split in splits:
        lines.append(f"{split}: images/{split}")
    if "val" not in splits:
        # Datasets with no official val split (e.g. WaRP-D: the
        # dataset table notes the released archive only has train/test)
        # reuse test as val so ultralytics training has something to
        # validate against each epoch. The final reported metric still
        # comes from a separate standalone eval on the test split.
        fallback = "test" if "test" in splits else splits[-1]
        lines.append(f"val: images/{fallback}")
    lines.append(f"nc: {len(classes)}")
    lines.append("names:")
    for i, c in enumerate(classes):
        lines.append(f"  {i}: {c}")
    (out_root / "data.yaml").write_text("\n".join(lines) + "\n")


def export_dataset(name: str, level: str):
    from wastebench.datasets import iwhr_floater, sortwaste, taco, uavvaste, warp, zerowaste

    modules = {
        "sortwaste": sortwaste, "zerowaste": zerowaste, "warp": warp,
        "taco": taco, "uavvaste": uavvaste, "iwhr_floater": iwhr_floater,
    }
    classes = LEVEL1_CLASSES if level == "level1" else LEVEL0_CLASSES
    class_to_id = {c: i for i, c in enumerate(classes)}

    module = modules[name]
    all_splits = module.load_all()

    out_root = EXPORT_ROOT / name / level
    print(f"[{name}/{level}] exporting to {out_root}")
    total_boxes = 0
    for split, images in all_splits.items():
        n_images, n_boxes, n_dropped = export_split(images, out_root, split, level, class_to_id)
        total_boxes += n_boxes
        print(f"  {split}: {n_images} images, {n_boxes} boxes, {n_dropped} dropped")

    write_data_yaml(out_root, list(all_splits.keys()), classes)
    if total_boxes == 0:
        print(f"[{name}/{level}] WARNING: zero boxes exported across all splits - "
              f"not trainable at this level, this dataset has no {level} signal")
    print(f"[{name}/{level}] done -> {out_root / 'data.yaml'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", default=["sortwaste"])
    parser.add_argument("--level", choices=["level0", "level1"], default="level1")
    args = parser.parse_args()

    for name in args.datasets:
        export_dataset(name, args.level)
