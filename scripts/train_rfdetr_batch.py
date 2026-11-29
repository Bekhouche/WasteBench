#!/usr/bin/env python3
"""Train + evaluate RF-DETR (small) for S1 (in-domain) on a batch of
(dataset, level) pairs, sequentially, appending each result to the same
results/s1_in_domain*.csv files the YOLO26 batch writes to.

Must be run with the isolated venv's interpreter, not the main environment:
    envs/rfdetr/bin/python3 scripts/train_rfdetr_batch.py level1 zerowaste warp taco
    envs/rfdetr/bin/python3 scripts/train_rfdetr_batch.py level0 sortwaste zerowaste warp taco uavvaste iwhr_floater

Deliberately standalone: does not import the `wastebench` package (that would
pull in the main environment's dependency stack into this isolated venv,
defeating the point of isolating it). Reads only the already-exported YOLO
label files on disk for per-class instance counts.
"""

import csv
import sys
from pathlib import Path

from rfdetr import RFDETRSmall

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s1_in_domain.csv"
RESULTS_PER_CLASS_CSV = ROOT / "results" / "s1_in_domain_per_class.csv"

LEVEL1_CLASSES = ["plastic", "paper_cardboard", "metal", "glass", "other"]
LEVEL0_CLASSES = ["waste"]

MODEL_NAME = "rfdetr-small"


def append_csv(path: Path, header: list, row: dict):
    exists = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def count_instances_per_class(dataset_dir: Path, split: str, n_classes: int) -> list:
    labels_dir = dataset_dir / "labels" / split
    counts = [0] * n_classes
    for label_file in labels_dir.glob("*.txt"):
        for line in label_file.read_text().splitlines():
            if not line.strip():
                continue
            class_id = int(line.split()[0])
            counts[class_id] += 1
    return counts


def train_one(dataset: str, level: str):
    dataset_dir = ROOT / "yolo_exports" / dataset / level
    if not dataset_dir.exists():
        raise FileNotFoundError(f"no export for {dataset}/{level}: run export_yolo.py first")

    classes = LEVEL1_CLASSES if level == "level1" else LEVEL0_CLASSES
    run_name = f"{dataset}_rfdetr_{level}"
    print(f"\n{'=' * 60}\n[{run_name}] training\n{'=' * 60}")

    model = RFDETRSmall()
    model.train(
        dataset_dir=str(dataset_dir),
        dataset_file="yolo",
        epochs=100,
        batch_size=8,
        device="cuda",
        output_dir=str(ROOT / "runs" / run_name),
        class_names=classes,
        early_stopping=True,
        early_stopping_patience=30,
    )

    print(f"[{run_name}] evaluating on test split")
    metrics = model.evaluate(
        split="test",
        dataset_dir=str(dataset_dir),
        device="cuda",
        log_per_class_metrics=True,
    )

    counts = count_instances_per_class(dataset_dir, "test", len(classes))
    n_instances = sum(counts)

    row = {
        "dataset": dataset,
        "model": MODEL_NAME,
        "level": level,
        "split": "test",
        "n_instances": n_instances,
        "precision": round(metrics.get("test/precision", float("nan")), 3),
        "recall": round(metrics.get("test/recall", float("nan")), 3),
        "map50": round(metrics.get("test/mAP_50", float("nan")), 3),
        "map50_95": round(metrics.get("test/mAP_50_95", float("nan")), 3),
        "counting_mae": "",
    }
    append_csv(RESULTS_CSV, list(row.keys()), row)

    for i, cls_name in enumerate(classes):
        ap_key = f"test/AP/{cls_name}"
        per_class_row = {
            "dataset": dataset, "model": MODEL_NAME, "level": level, "split": "test",
            "class": cls_name, "n_instances": counts[i],
            "precision": "", "recall": "",
            "map50": "", "map50_95": round(metrics[ap_key], 3) if ap_key in metrics else "",
        }
        append_csv(RESULTS_PER_CLASS_CSV, list(per_class_row.keys()), per_class_row)

    print(f"[{run_name}] mAP50={row['map50']} mAP50-95={row['map50_95']}")


if __name__ == "__main__":
    level = sys.argv[1]
    datasets = sys.argv[2:]
    for name in datasets:
        train_one(name, level)
