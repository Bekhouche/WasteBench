#!/usr/bin/env python3
"""S2 cross-domain pairwise evaluation for Faster R-CNN (ResNet50-FPN-v2):
each S1 checkpoint (train_fasterrcnn_batch.py) is evaluated on every other
dataset's test split at the same taxonomy level, with the same model builder,
dataset wrapper and pycocotools evaluation as S1. No new training.

Run "diagonal" first: it re-evaluates each checkpoint on its own test split,
which must reproduce results/s1_in_domain.csv before the cross-domain
numbers can be trusted.

Usage (main environment, like train_fasterrcnn_batch.py):
    python3 scripts/eval_s2_fasterrcnn.py diagonal level0
    python3 scripts/eval_s2_fasterrcnn.py cross level0
"""

import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_fasterrcnn_batch import (
    DEVICE, LEVEL0_CLASSES, LEVEL1_CLASSES, MODEL_NAME, MODULES,
    DetectionDataset, build_model, evaluate,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s2_cross_domain_fasterrcnn.csv"
DIAGONAL_CSV = ROOT / "results" / "s2_diagonal_check_fasterrcnn.csv"

LEVEL1_DATASETS = ["sortwaste", "zerowaste", "warp", "taco"]
LEVEL0_DATASETS = ["sortwaste", "zerowaste", "warp", "taco", "uavvaste", "iwhr_floater"]


def append_csv(path: Path, header: list, row: dict):
    exists = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def already_done(path: Path, train_ds: str, test_ds: str, level: str) -> bool:
    if not path.exists():
        return False
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["train_dataset"] == train_ds and row["test_dataset"] == test_ds and row["level"] == level:
                return True
    return False


def evaluate_pair(train_ds: str, test_ds: str, level: str, out_csv: Path, test_cache: dict):
    if already_done(out_csv, train_ds, test_ds, level):
        print(f"[{train_ds}->{test_ds}/{level}] already done, skipping")
        return

    weights = ROOT / "runs" / f"{train_ds}_fasterrcnn_{level}" / "best.pt"
    if not weights.exists():
        raise FileNotFoundError(f"no S1 checkpoint: {weights}")
    classes = LEVEL1_CLASSES if level == "level1" else LEVEL0_CLASSES

    if test_ds not in test_cache:
        test_cache[test_ds] = MODULES[test_ds].load_all()["test"]
    test_images = test_cache[test_ds]

    print(f"\n{'=' * 60}\n[{train_ds}->{test_ds}/{level}] evaluating on {DEVICE}\n{'=' * 60}")
    model = build_model(len(classes))
    model.load_state_dict(torch.load(weights, map_location=DEVICE))
    stats, _ = evaluate(model, DetectionDataset(test_images, classes, level), classes, level)

    n_instances = sum(
        1 for img in test_images for box in img.boxes
        if (box.level1 if level == "level1" else box.level0) in classes and box.w > 0 and box.h > 0
    )
    row = {
        "train_dataset": train_ds, "test_dataset": test_ds, "model": MODEL_NAME, "level": level,
        "split": "test", "n_images": len(test_images), "n_instances": n_instances,
        "precision": "", "recall": round(float(stats[8]), 3) if stats is not None else 0.0,
        "map50": round(float(stats[1]), 3) if stats is not None else 0.0,
        "map50_95": round(float(stats[0]), 3) if stats is not None else 0.0,
    }
    append_csv(out_csv, list(row.keys()), row)
    print(f"[{train_ds}->{test_ds}/{level}] mAP50={row['map50']} mAP50-95={row['map50_95']}")


if __name__ == "__main__":
    mode, level = sys.argv[1], sys.argv[2]
    datasets = LEVEL1_DATASETS if level == "level1" else LEVEL0_DATASETS
    test_cache = {}
    if mode == "diagonal":
        for ds in datasets:
            evaluate_pair(ds, ds, level, DIAGONAL_CSV, test_cache)
    elif mode == "cross":
        for train_ds in datasets:
            for test_ds in datasets:
                if train_ds != test_ds:
                    evaluate_pair(train_ds, test_ds, level, RESULTS_CSV, test_cache)
    else:
        raise ValueError(f"unknown mode {mode}, expected diagonal or cross")
