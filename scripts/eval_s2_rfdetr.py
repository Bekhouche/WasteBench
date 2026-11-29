#!/usr/bin/env python3
"""S2 cross-domain pairwise evaluation for RF-DETR (small): each S1
checkpoint (train_rfdetr_batch.py) is evaluated on every other dataset's
test split at the same taxonomy level. No new training, same reasoning as
train_s2_cross_domain.py: every export shares a fixed class ordering per
level, so a checkpoint's class ids mean the same thing on any dataset.

Run "diagonal" first: it re-evaluates each checkpoint on its own test split,
which must reproduce results/s1_in_domain.csv before the cross-domain
numbers can be trusted (it also settles which saved checkpoint S1 used).

Must be run with the isolated venv's interpreter:
    envs/rfdetr/bin/python3 scripts/eval_s2_rfdetr.py diagonal level0
    envs/rfdetr/bin/python3 scripts/eval_s2_rfdetr.py cross level0
"""

import csv
import sys
from pathlib import Path

from rfdetr import RFDETRSmall

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s2_cross_domain_rfdetr.csv"
DIAGONAL_CSV = ROOT / "results" / "s2_diagonal_check_rfdetr.csv"

LEVEL1_DATASETS = ["sortwaste", "zerowaste", "warp", "taco"]
LEVEL0_DATASETS = ["sortwaste", "zerowaste", "warp", "taco", "uavvaste", "iwhr_floater"]
LEVEL1_CLASSES = ["plastic", "paper_cardboard", "metal", "glass", "other"]
LEVEL0_CLASSES = ["waste"]

MODEL_NAME = "rfdetr-small"
CHECKPOINTS = ["checkpoint_best_total.pth", "checkpoint_best_ema.pth"]


def append_csv(path: Path, header: list, row: dict):
    exists = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def already_done(path: Path, train_ds: str, test_ds: str, level: str, checkpoint: str) -> bool:
    if not path.exists():
        return False
    with open(path) as f:
        for row in csv.DictReader(f):
            if (row["train_dataset"] == train_ds and row["test_dataset"] == test_ds
                    and row["level"] == level and row["checkpoint"] == checkpoint):
                return True
    return False


def count_instances(dataset_dir: Path, split: str) -> tuple:
    labels_dir = dataset_dir / "labels" / split
    n_images = len(list((dataset_dir / "images" / split).iterdir()))
    n_boxes = sum(
        1 for f in labels_dir.glob("*.txt") for line in f.read_text().splitlines() if line.strip()
    )
    return n_images, n_boxes


def evaluate_pair(train_ds: str, test_ds: str, level: str, checkpoint: str, out_csv: Path):
    if already_done(out_csv, train_ds, test_ds, level, checkpoint):
        print(f"[{train_ds}->{test_ds}/{level}/{checkpoint}] already done, skipping")
        return

    weights = ROOT / "runs" / f"{train_ds}_rfdetr_{level}" / checkpoint
    if not weights.exists():
        raise FileNotFoundError(f"no S1 checkpoint: {weights}")
    test_dir = ROOT / "yolo_exports" / test_ds / level
    classes = LEVEL1_CLASSES if level == "level1" else LEVEL0_CLASSES

    print(f"\n{'=' * 60}\n[{train_ds}->{test_ds}/{level}] {checkpoint}\n{'=' * 60}")
    # from_checkpoint restores the trained head and resolution, not only the weights
    model = RFDETRSmall.from_checkpoint(str(weights), num_classes=len(classes))
    metrics = model.evaluate(split="test", dataset_dir=str(test_dir), device="cuda")

    n_images, n_instances = count_instances(test_dir, "test")
    row = {
        "train_dataset": train_ds, "test_dataset": test_ds, "model": MODEL_NAME, "level": level,
        "checkpoint": checkpoint, "split": "test", "n_images": n_images, "n_instances": n_instances,
        "precision": round(metrics.get("test/precision", float("nan")), 3),
        "recall": round(metrics.get("test/recall", float("nan")), 3),
        "map50": round(metrics.get("test/mAP_50", float("nan")), 3),
        "map50_95": round(metrics.get("test/mAP_50_95", float("nan")), 3),
    }
    append_csv(out_csv, list(row.keys()), row)
    print(f"[{train_ds}->{test_ds}/{level}] mAP50={row['map50']} mAP50-95={row['map50_95']}")


if __name__ == "__main__":
    mode, level = sys.argv[1], sys.argv[2]
    datasets = LEVEL1_DATASETS if level == "level1" else LEVEL0_DATASETS
    if mode == "diagonal":
        # optional 3rd arg: comma-separated checkpoint files and datasets, e.g. last_ema.pth:sortwaste,taco
        checkpoints = CHECKPOINTS
        if len(sys.argv) > 3:
            ckpt_arg, _, ds_arg = sys.argv[3].partition(":")
            checkpoints = ckpt_arg.split(",")
            datasets = ds_arg.split(",") if ds_arg else datasets
        for ds in datasets:
            for checkpoint in checkpoints:
                evaluate_pair(ds, ds, level, checkpoint, DIAGONAL_CSV)
    elif mode == "cross":
        # checkpoint chosen by the diagonal check, passed as an optional 3rd arg
        checkpoint = sys.argv[3] if len(sys.argv) > 3 else CHECKPOINTS[0]
        for train_ds in datasets:
            for test_ds in datasets:
                if train_ds != test_ds:
                    evaluate_pair(train_ds, test_ds, level, checkpoint, RESULTS_CSV)
    else:
        raise ValueError(f"unknown mode {mode}, expected diagonal or cross")
