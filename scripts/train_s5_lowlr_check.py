#!/usr/bin/env python3
"""Diagnostic for S5, not part of the S5 protocol: SortWaste k=10 kept its
S3 starting checkpoint (best epoch 1-2) at both levels, so fine-tuning with
the protocol's optimizer did not improve validation mAP at all. This reruns
those two configurations with a 10x lower learning rate to check whether the
step size, rather than the 10 images, is what prevents adaptation.

ultralytics' optimizer="auto" ignores lr0 and, for runs this short, picks
AdamW at lr = 0.002 * 5 / (4 + nc): 0.002 at Level 0 and 0.00111 at Level 1.
Here AdamW is set explicitly at one tenth of that. Results go to their own
CSV, never to results/s5_few_shot.csv.

Usage:
    python3 train_s5_lowlr_check.py level0 sortwaste 10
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
from train_s5_batch import MAX_EPOCHS, PATIENCE, S3_CKPT_ROOT, S5_ROOT, append_csv

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s5_lowlr_check.csv"
AUTO_LR = {"level0": 0.002, "level1": 0.00111}


def train_one(dataset: str, level: str, k: int):
    data_yaml = S5_ROOT / level / dataset / f"k{k}" / "data.yaml"
    s3_ckpt = S3_CKPT_ROOT / f"s3_loo_{dataset}_{level}" / "weights" / "best.pt"
    lr = AUTO_LR[level] / 10
    run_name = f"s5lowlr_{dataset}_{level}_k{k}"
    print(f"\n{'=' * 60}\n[{run_name}] AdamW lr0={lr} from {s3_ckpt}\n{'=' * 60}")

    model = YOLO(str(s3_ckpt))
    try:
        model.train(
            data=str(data_yaml), epochs=MAX_EPOCHS, imgsz=640, device=0,
            batch=min(k, 16), workers=4, project="runs", name=run_name, exist_ok=True,
            patience=PATIENCE, optimizer="AdamW", lr0=lr,
        )
    except RuntimeError as e:
        if "DataLoader worker" not in str(e):
            raise

    best_weights = ROOT / "runs" / "detect" / "runs" / run_name / "weights" / "best.pt"
    metrics = YOLO(str(best_weights)).val(
        data=str(data_yaml), split="test", device=0, workers=4,
        project="runs", name=f"{run_name}_test_eval", exist_ok=True,
    )
    held_out_yaml = ROOT / "yolo_exports" / dataset / level / "data.yaml"
    n_instances = sum(count_instances_per_class(held_out_yaml, "test", len(metrics.names)))

    with open(ROOT / "runs" / "detect" / "runs" / run_name / "results.csv") as f:
        val_map = [float(r[[c for c in r if "mAP50(B)" in c][0]]) for r in csv.DictReader(f)]
    best_epoch = max(range(len(val_map)), key=lambda i: val_map[i]) + 1

    row = {
        "dataset": dataset, "model": "yolo26s", "level": level, "k": k, "optimizer": "AdamW",
        "lr0": lr, "epochs_run": len(val_map), "best_epoch": best_epoch, "split": "test",
        "n_instances": n_instances,
        "precision": round(float(metrics.box.mp), 3), "recall": round(float(metrics.box.mr), 3),
        "map50": round(float(metrics.box.map50), 3), "map50_95": round(float(metrics.box.map), 3),
    }
    append_csv(RESULTS_CSV, list(row.keys()), row)
    print(f"[{run_name}] best_epoch={best_epoch} mAP50={row['map50']} mAP50-95={row['map50_95']}")


if __name__ == "__main__":
    level, dataset, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
    train_one(dataset, level, k)
