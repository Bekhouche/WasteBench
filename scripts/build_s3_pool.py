#!/usr/bin/env python3
"""Build S3 (leave-one-domain-out) pooled training sets: for a given
taxonomy level and a held-out dataset, symlink every OTHER dataset's train
and val images/labels into one pooled directory, and point data.yaml's test
split at the held-out dataset's own test set (never touched during pooling).

Filenames are prefixed with their source dataset name (the per-dataset
export digests already avoid most collisions, but a dataset-name prefix
makes uniqueness obvious and avoids ever relying on that incidentally).

Usage:
    python3 build_s3_pool.py level1 sortwaste    # pool zerowaste+warp+taco, test on sortwaste
    python3 build_s3_pool.py level0 uavvaste     # pool the other 5, test on uavvaste
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORT_ROOT = ROOT / "yolo_exports"
S3_ROOT = ROOT / "yolo_exports_s3"

LEVEL1_DATASETS = ["sortwaste", "zerowaste", "warp", "taco"]
LEVEL0_DATASETS = ["sortwaste", "zerowaste", "warp", "taco", "uavvaste", "iwhr_floater"]

LEVEL1_CLASSES = ["plastic", "paper_cardboard", "metal", "glass", "other"]
LEVEL0_CLASSES = ["waste"]


def link_split(dataset: str, level: str, split: str, out_img_dir: Path, out_lbl_dir: Path):
    src_img_dir = EXPORT_ROOT / dataset / level / "images" / split
    src_lbl_dir = EXPORT_ROOT / dataset / level / "labels" / split
    if not src_img_dir.exists():
        return 0
    n = 0
    for img_path in src_img_dir.iterdir():
        link_name = f"{dataset}_{img_path.name}"
        dst_img = out_img_dir / link_name
        if not dst_img.exists():
            dst_img.symlink_to(img_path.resolve())
        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
        dst_lbl = out_lbl_dir / f"{dataset}_{img_path.stem}.txt"
        if lbl_path.exists() and not dst_lbl.exists():
            dst_lbl.symlink_to(lbl_path.resolve())
        n += 1
    return n


def build_pool(level: str, held_out: str):
    datasets = LEVEL1_DATASETS if level == "level1" else LEVEL0_DATASETS
    classes = LEVEL1_CLASSES if level == "level1" else LEVEL0_CLASSES
    if held_out not in datasets:
        raise ValueError(f"{held_out} has no {level} signal, cannot hold it out at this level")
    pool_datasets = [d for d in datasets if d != held_out]

    out_root = S3_ROOT / level / f"loo_{held_out}"
    img_train = out_root / "images" / "train"
    img_val = out_root / "images" / "val"
    lbl_train = out_root / "labels" / "train"
    lbl_val = out_root / "labels" / "val"
    for d in (img_train, img_val, lbl_train, lbl_val):
        d.mkdir(parents=True, exist_ok=True)

    print(f"[loo_{held_out}/{level}] pooling {pool_datasets}")
    n_train = n_val = 0
    for d in pool_datasets:
        n_train += link_split(d, level, "train", img_train, lbl_train)
        # datasets with no official val (e.g. WaRP-D) fall back to test for
        # val in their own export (see export_yolo.py); reusing that same
        # fallback here only affects early-stopping/model selection within
        # the pool, never the held-out domain's own test set.
        n_val_this = link_split(d, level, "val", img_val, lbl_val)
        if n_val_this == 0:
            n_val_this = link_split(d, level, "test", img_val, lbl_val)
        n_val += n_val_this

    held_out_test_dir = EXPORT_ROOT / held_out / level / "images" / "test"
    if not held_out_test_dir.exists():
        raise FileNotFoundError(f"no test export for held-out {held_out}/{level}")

    data_yaml = out_root / "data.yaml"
    lines = [
        f"path: {out_root}",
        "train: images/train",
        "val: images/val",
        f"test: {EXPORT_ROOT / held_out / level / 'images' / 'test'}",
        f"nc: {len(classes)}",
        "names:",
    ]
    for i, c in enumerate(classes):
        lines.append(f"  {i}: {c}")
    data_yaml.write_text("\n".join(lines) + "\n")

    print(f"[loo_{held_out}/{level}] pooled train={n_train} images, val={n_val} images, "
          f"held-out test dataset={held_out} -> {data_yaml}")


if __name__ == "__main__":
    level = sys.argv[1]
    held_outs = sys.argv[2:]
    for held_out in held_outs:
        build_pool(level, held_out)
