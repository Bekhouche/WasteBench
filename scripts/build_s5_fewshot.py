#!/usr/bin/env python3
"""Build S5 (few-shot) training sets: for a given dataset, level and k, pick
k images from that dataset's own train split (fixed seed, nested so k=10 is
a subset of k=50 which is a subset of k=100) and symlink just those into a
tiny YOLO export. val and test point straight at the dataset's existing full
export (yolo_exports/<dataset>/<level>/images/{val,test}) - no need to
re-symlink those, and using the full val set (not a k-shot slice of it)
keeps early-stopping/model-selection stable at small k.

Usage:
    python3 build_s5_fewshot.py level1 sortwaste
    python3 build_s5_fewshot.py level0 uavvaste iwhr_floater
"""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORT_ROOT = ROOT / "yolo_exports"
S5_ROOT = ROOT / "yolo_exports_s5"

K_VALUES = [10, 50, 100]
SEED = 42


def build_fewshot(dataset: str, level: str):
    src_img_dir = EXPORT_ROOT / dataset / level / "images" / "train"
    src_lbl_dir = EXPORT_ROOT / dataset / level / "labels" / "train"
    if not src_img_dir.exists():
        raise FileNotFoundError(f"no export for {dataset}/{level}: run export_yolo.py first")

    all_images = sorted(src_img_dir.iterdir())
    max_k = max(K_VALUES)
    if len(all_images) < max_k:
        print(f"[{dataset}/{level}] WARNING: only {len(all_images)} train images, "
              f"less than max k={max_k}; larger k values will just reuse all of them")
    # one shuffle, then take prefixes, so k=10 subset of k=50 subset of k=100
    shuffled = all_images.copy()
    random.Random(SEED).shuffle(shuffled)

    src_yaml_text = (EXPORT_ROOT / dataset / level / "data.yaml").read_text()
    # Read the dataset's own val split path rather than assuming "images/val":
    # datasets with no official val (WaRP-D) fall back to "images/test" in
    # their own export_yolo.py-generated data.yaml, not a real val folder.
    val_rel = next(
        line.split(":", 1)[1].strip()
        for line in src_yaml_text.splitlines() if line.startswith("val:")
    )
    val_dir = (EXPORT_ROOT / dataset / level / val_rel).resolve()
    test_dir = (EXPORT_ROOT / dataset / level / "images" / "test").resolve()
    # reuse the existing data.yaml's nc/names block verbatim
    names_block = src_yaml_text[src_yaml_text.index("nc:"):]

    for k in K_VALUES:
        picked = shuffled[:min(k, len(shuffled))]
        out_root = S5_ROOT / level / dataset / f"k{k}"
        img_dir = out_root / "images" / "train"
        lbl_dir = out_root / "labels" / "train"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in picked:
            dst_img = img_dir / img_path.name
            if not dst_img.exists():
                dst_img.symlink_to(img_path.resolve())
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            dst_lbl = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists() and not dst_lbl.exists():
                dst_lbl.symlink_to(lbl_path.resolve())

        data_yaml = out_root / "data.yaml"
        lines = [
            f"path: {out_root}",
            "train: images/train",
            f"val: {val_dir}",
            f"test: {test_dir}",
            names_block.strip(),
        ]
        data_yaml.write_text("\n".join(lines) + "\n")
        print(f"[{dataset}/{level}/k{k}] {len(picked)} train images -> {data_yaml}")


if __name__ == "__main__":
    level = sys.argv[1]
    datasets = sys.argv[2:]
    for name in datasets:
        build_fewshot(name, level)
