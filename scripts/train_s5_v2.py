#!/usr/bin/env python3
"""S5 (few-shot), second protocol. Same starting checkpoints (S3), the same
nested k=10/50/100 subsets and the same full validation split as
train_s5_batch.py, with two changes:

1. AdamW at one tenth of the learning rate that ultralytics' optimizer="auto"
   picks for runs this short (0.002 * 5 / (4 + nc): 0.002 at Level 0,
   0.00111 at Level 1). At the auto rate, the first update lowered
   validation mAP50-95 on several targets and early stopping kept the
   epoch-1 weights (SortWaste k=10, UAVVaste k=10, TACO Level 0 k=50/100);
   train_s5_lowlr_check.py showed the lower rate adapts instead.
2. Up to 100 epochs with a patience of 30, the schedule of S1 and S3, since
   a lower rate needs more epochs and the first protocol already peaked
   near its 50-epoch cap on IWHR and WaRP-D.

Writes results/s5_few_shot_v2.csv; results/s5_few_shot.csv is not touched.

Usage:
    python3 train_s5_v2.py level0 sortwaste uavvaste
    python3 train_s5_v2.py level1 sortwaste
"""

import csv
import sys
from pathlib import Path

import torch.multiprocessing as mp
mp.set_start_method("spawn", force=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

from train_s1_batch import count_instances_per_class
from train_s5_batch import K_VALUES, S3_CKPT_ROOT, S5_ROOT, append_csv

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s5_few_shot_v2.csv"
LR = {"level0": 0.0002, "level1": 0.000111}
MAX_EPOCHS = 100
PATIENCE = 30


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
    s3_ckpt = S3_CKPT_ROOT / f"s3_loo_{dataset}_{level}" / "weights" / "best.pt"
    run_name = f"s5v2_{dataset}_{level}_k{k}"
    print(f"\n{'=' * 60}\n[{run_name}] AdamW lr0={LR[level]} from {s3_ckpt}\n{'=' * 60}")

    model = YOLO(str(s3_ckpt))
    try:
        model.train(
            data=str(data_yaml), epochs=MAX_EPOCHS, imgsz=640, device=0,
            batch=min(k, 16), workers=4, project="runs", name=run_name, exist_ok=True,
            patience=PATIENCE, optimizer="AdamW", lr0=LR[level],
        )
    except RuntimeError as e:
        # see train_s3_batch.py: a DataLoader worker can be killed during
        # ultralytics' own cleanup after best.pt is already written
        if "DataLoader worker" not in str(e):
            raise

    run_dir = ROOT / "runs" / "detect" / "runs" / run_name
    metrics = YOLO(str(run_dir / "weights" / "best.pt")).val(
        data=str(data_yaml), split="test", device=0, workers=4,
        project="runs", name=f"{run_name}_test_eval", exist_ok=True,
    )
    held_out_yaml = ROOT / "yolo_exports" / dataset / level / "data.yaml"
    n_instances = sum(count_instances_per_class(held_out_yaml, "test", len(metrics.names)))

    # ultralytics selects best.pt on fitness, which is mAP50-95
    with open(run_dir / "results.csv") as f:
        rows = list(csv.DictReader(f))
    key = [c for c in rows[0] if "mAP50-95(B)" in c][0]
    val = [float(r[key]) for r in rows]
    best_epoch = max(range(len(val)), key=lambda i: val[i]) + 1

    row = {
        "dataset": dataset, "model": "yolo26s", "level": level, "k": k, "split": "test",
        "n_instances": n_instances, "epochs_run": len(val), "best_epoch": best_epoch,
        "precision": round(float(metrics.box.mp), 3), "recall": round(float(metrics.box.mr), 3),
        "map50": round(float(metrics.box.map50), 3), "map50_95": round(float(metrics.box.map), 3),
    }
    append_csv(RESULTS_CSV, list(row.keys()), row)
    print(f"[{run_name}] best_epoch={best_epoch}/{len(val)} mAP50={row['map50']}")


if __name__ == "__main__":
    level = sys.argv[1]
    for name in sys.argv[2:]:
        for k in K_VALUES:
            train_one(name, level, k)
