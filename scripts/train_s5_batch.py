#!/usr/bin/env python3
"""Train + evaluate YOLO26-s for S5 (few-shot): starting from the S3
leave-one-domain-out checkpoint for a dataset (a model that has never seen
that dataset at all, Section S3), fine-tune on just k=10/50/100 labeled
images from that dataset's own train split (built by build_s5_fewshot.py),
then test on that dataset's own test set. Answers "how many labels does a
new site need to adapt a cross-domain-trained model", not "train from
scratch" - the S3 checkpoint is the realistic starting point for this
question. Appends each result to results/s5_few_shot.csv.

Usage:
    python3 train_s5_batch.py level1 sortwaste zerowaste warp taco
    python3 train_s5_batch.py level0 sortwaste zerowaste warp taco uavvaste iwhr_floater
"""

import csv
import sys
from pathlib import Path

import torch.multiprocessing as mp
# 'spawn', not fork - see train_s3_batch.py's module docstring: forking a
# DataLoader worker after CUDA init deadlocked workers>0 silently for hours.
mp.set_start_method("spawn", force=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

from train_s1_batch import count_instances_per_class

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s5_few_shot.csv"
S5_ROOT = ROOT / "yolo_exports_s5"
S3_CKPT_ROOT = ROOT / "runs" / "detect" / "runs"

K_VALUES = [10, 50, 100]
MAX_EPOCHS = 50
PATIENCE = 15


def append_csv(path: Path, header: list, row: dict):
    exists = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def already_done(dataset: str, level: str, k: int) -> bool:
    if not RESULTS_CSV.exists():
        return False
    with open(RESULTS_CSV) as f:
        for row in csv.DictReader(f):
            if row["dataset"] == dataset and row["level"] == level and int(row["k"]) == k:
                return True
    return False


def train_one(dataset: str, level: str, k: int):
    if already_done(dataset, level, k):
        print(f"[{dataset}/{level}/k{k}] already done, skipping")
        return

    data_yaml = S5_ROOT / level / dataset / f"k{k}" / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"no S5 few-shot set for {dataset}/{level}/k{k}: run build_s5_fewshot.py first")

    s3_ckpt = S3_CKPT_ROOT / f"s3_loo_{dataset}_{level}" / "weights" / "best.pt"
    if not s3_ckpt.exists():
        raise FileNotFoundError(f"no S3 leave-one-out checkpoint for {dataset}/{level}: {s3_ckpt}")

    run_name = f"s5_{dataset}_{level}_k{k}"
    print(f"\n{'=' * 60}\n[{run_name}] fine-tuning from S3 checkpoint {s3_ckpt}\n{'=' * 60}")

    model = YOLO(str(s3_ckpt))
    try:
        model.train(
            data=str(data_yaml),
            epochs=MAX_EPOCHS,
            imgsz=640,
            device=0,
            batch=min(k, 16),
            workers=4,
            project="runs", name=run_name, exist_ok=True,
            patience=PATIENCE,
        )
    except RuntimeError as e:
        # see train_s3_batch.py: a DataLoader worker can be killed by
        # SIGABRT during ultralytics' own post-training cleanup, after
        # training has already finished and best.pt is already written.
        if "DataLoader worker" not in str(e):
            raise
        print(f"[{run_name}] WARNING: DataLoader worker cleanup crash after training "
              f"finished ({e}); continuing to eval from the saved checkpoint")

    print(f"[{run_name}] evaluating on {dataset} test split")
    best_weights = ROOT / "runs" / "detect" / "runs" / run_name / "weights" / "best.pt"
    eval_model = YOLO(str(best_weights))
    metrics = eval_model.val(
        data=str(data_yaml), split="test", device=0, workers=4,
        project="runs", name=f"{run_name}_test_eval", exist_ok=True,
    )

    held_out_yaml = ROOT / "yolo_exports" / dataset / level / "data.yaml"
    n_classes = len(metrics.names)
    counts = count_instances_per_class(held_out_yaml, "test", n_classes)
    n_instances = sum(counts)

    row = {
        "dataset": dataset, "model": "yolo26s", "level": level, "k": k, "split": "test",
        "n_instances": n_instances,
        "precision": round(float(metrics.box.mp), 3),
        "recall": round(float(metrics.box.mr), 3),
        "map50": round(float(metrics.box.map50), 3),
        "map50_95": round(float(metrics.box.map), 3),
    }
    append_csv(RESULTS_CSV, list(row.keys()), row)
    print(f"[{run_name}] mAP50={row['map50']} mAP50-95={row['map50_95']}")


if __name__ == "__main__":
    level = sys.argv[1]
    datasets = sys.argv[2:]
    for name in datasets:
        for k in K_VALUES:
            train_one(name, level, k)
