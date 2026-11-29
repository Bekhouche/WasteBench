#!/usr/bin/env python3
"""Train + evaluate YOLO26-s for S1 (in-domain) on a batch of (dataset, level)
pairs, sequentially, appending each result to results/s1_in_domain*.csv.

Usage:
    python3 train_s1_batch.py level1 zerowaste warp taco
    python3 train_s1_batch.py level0 sortwaste zerowaste warp taco uavvaste iwhr_floater
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_CSV = RESULTS_DIR / "s1_in_domain.csv"
RESULTS_PER_CLASS_CSV = RESULTS_DIR / "s1_in_domain_per_class.csv"


def append_csv(path: Path, header: list, row: dict):
    exists = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def count_instances_per_class(data_yaml: Path, split: str, n_classes: int) -> list:
    """Count ground-truth instances per class directly from the exported YOLO
    label files. Used instead of ultralytics' validator internals, since
    `metrics.box.nt_per_class` does not exist in this version (confirmed by
    introspection: only ap_class_index/p/r/ap50/ap/mp/mr/map50/map are
    present, and those four arrays are indexed by position in
    ap_class_index, not by raw class id)."""
    labels_dir = data_yaml.parent / "labels" / split
    counts = [0] * n_classes
    for label_file in labels_dir.glob("*.txt"):
        for line in label_file.read_text().splitlines():
            if not line.strip():
                continue
            class_id = int(line.split()[0])
            counts[class_id] += 1
    return counts


def counting_mae(model, dataset: str, level: str):
    """Only meaningful for level1 single-class-per-image density comparisons
    is noisy across datasets; we only compute and report it for SortWaste,
    to avoid implying it is a core metric for every domain."""
    if dataset != "sortwaste":
        return None

    from wastebench.datasets import sortwaste
    test_images = sortwaste.load_split("test")
    errors = []
    for img in test_images:
        gt_count = len(img.boxes) if level == "level0" else sum(
            1 for b in img.boxes if b.level1 != "ignore"
        )
        result = model.predict(img.image_path, device=0, verbose=False, conf=0.25)[0]
        errors.append(abs(len(result.boxes) - gt_count))
    return sum(errors) / len(errors)


def train_one(dataset: str, level: str):
    data_yaml = ROOT / "yolo_exports" / dataset / level / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"no export for {dataset}/{level}: run export_yolo.py first")

    run_name = f"{dataset}_yolo26s_{level}"
    print(f"\n{'=' * 60}\n[{run_name}] training\n{'=' * 60}")

    model = YOLO("yolo26s.pt")
    model.train(
        data=str(data_yaml),
        epochs=100,
        imgsz=640,
        device=[0, 1],
        batch=64,
        project="runs",
        name=run_name,
        exist_ok=True,
        patience=30,
    )

    print(f"[{run_name}] evaluating on test split")
    best_weights = ROOT / "runs" / "detect" / "runs" / run_name / "weights" / "best.pt"
    eval_model = YOLO(str(best_weights))
    # Single-GPU here deliberately: a plain .val() call with a multi-GPU
    # device list hung indefinitely during testing (likely a DDP process
    # group/port conflict right after a .train() run on the same devices),
    # confirmed by GPUs sitting idle at 0% while the process never returned.
    # Evaluation is cheap enough that one GPU is plenty.
    metrics = eval_model.val(
        data=str(data_yaml), split="test", device=0,
        project="runs", name=f"{run_name}_test_eval", exist_ok=True,
    )

    mae = counting_mae(eval_model, dataset, level)

    n_classes = len(metrics.names)
    counts = count_instances_per_class(data_yaml, "test", n_classes)
    n_instances = sum(counts)

    row = {
        "dataset": dataset,
        "model": "yolo26s",
        "level": level,
        "split": "test",
        "n_instances": n_instances,
        "precision": round(float(metrics.box.mp), 3),
        "recall": round(float(metrics.box.mr), 3),
        "map50": round(float(metrics.box.map50), 3),
        "map50_95": round(float(metrics.box.map), 3),
        "counting_mae": round(mae, 3) if mae is not None else "",
    }
    append_csv(RESULTS_CSV, list(row.keys()), row)

    ap_class_index = list(metrics.box.ap_class_index)
    for i, cls_name in metrics.names.items():
        n_i = counts[i]
        if not n_i or i not in ap_class_index:
            per_class_row = {
                "dataset": dataset, "model": "yolo26s", "level": level, "split": "test",
                "class": cls_name, "n_instances": n_i,
                "precision": "", "recall": "", "map50": "", "map50_95": "",
            }
        else:
            idx = ap_class_index.index(i)
            per_class_row = {
                "dataset": dataset, "model": "yolo26s", "level": level, "split": "test",
                "class": cls_name, "n_instances": n_i,
                "precision": round(float(metrics.box.p[idx]), 3),
                "recall": round(float(metrics.box.r[idx]), 3),
                "map50": round(float(metrics.box.ap50[idx]), 3),
                "map50_95": round(float(metrics.box.ap[idx]), 3),
            }
        append_csv(RESULTS_PER_CLASS_CSV, list(per_class_row.keys()), per_class_row)

    print(f"[{run_name}] mAP50={row['map50']} mAP50-95={row['map50_95']} "
          f"counting_mae={row['counting_mae']}")


if __name__ == "__main__":
    level = sys.argv[1]
    datasets = sys.argv[2:]
    for name in datasets:
        train_one(name, level)
