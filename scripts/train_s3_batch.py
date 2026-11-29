#!/usr/bin/env python3
"""Train + evaluate YOLO26-s for S3 (leave-one-domain-out): train on the
pooled union of every dataset except one, test on the held-out dataset's own
test split (never seen during pooling or training). Pools are built by
build_s3_pool.py. Appends each result to results/s3_leave_one_out.csv.

Usage:
    python3 train_s3_batch.py level1 sortwaste zerowaste warp taco
    python3 train_s3_batch.py level0 sortwaste zerowaste warp taco uavvaste iwhr_floater
"""

import csv
import sys
from pathlib import Path

import torch.multiprocessing as mp
# 'spawn', not the Linux default 'fork': forking a DataLoader worker after
# the main process has already initialized CUDA (true here, since the model
# is moved to GPU before .train()/.val() build their loaders) deadlocked
# workers>0 silently for 14+ hours with no error, confirmed unrelated to
# resource contention. 'spawn' starts clean worker processes instead, which
# fixes the deadlock and lets workers>0 (parallel data loading) work safely;
# verified by a short train+val smoke test alongside this project's live GPU
# training before being applied here.
mp.set_start_method("spawn", force=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

from train_s1_batch import count_instances_per_class

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s3_leave_one_out.csv"
S3_ROOT = ROOT / "yolo_exports_s3"


def append_csv(path: Path, header: list, row: dict):
    exists = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def already_done(held_out: str, level: str) -> bool:
    if not RESULTS_CSV.exists():
        return False
    with open(RESULTS_CSV) as f:
        for row in csv.DictReader(f):
            if row["held_out_dataset"] == held_out and row["level"] == level:
                return True
    return False


def train_one(held_out: str, level: str):
    if already_done(held_out, level):
        print(f"[loo_{held_out}/{level}] already done, skipping")
        return

    data_yaml = S3_ROOT / level / f"loo_{held_out}" / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"no S3 pool for {held_out}/{level}: run build_s3_pool.py first")

    run_name = f"s3_loo_{held_out}_{level}"
    print(f"\n{'=' * 60}\n[{run_name}] training\n{'=' * 60}")

    model = YOLO("yolo26s.pt")
    try:
        model.train(
            data=str(data_yaml),
            epochs=100,
            imgsz=640,
            device=0,
            batch=32,
            workers=4,  # safe with spawn (see module docstring/comment above)
            project="runs", name=run_name, exist_ok=True,
            patience=30,
        )
    except RuntimeError as e:
        # A DataLoader worker can be killed by SIGABRT during ultralytics'
        # own post-training cleanup (loader.close() joining persistent
        # workers) - a flaky multiprocessing-shutdown race, not a training
        # failure: it happens after _do_train() has already returned, so
        # best.pt is already written. Proceed to eval instead of losing the
        # whole batch to a crash in cleanup code that ran after the result
        # we actually need was already saved (confirmed once: s3_loo_warp_
        # level0 hit this with a fully trained, usable best.pt on disk).
        if "DataLoader worker" not in str(e):
            raise
        print(f"[{run_name}] WARNING: DataLoader worker cleanup crash after training "
              f"finished ({e}); continuing to eval from the saved checkpoint")

    print(f"[{run_name}] evaluating on held-out {held_out} test split")
    best_weights = ROOT / "runs" / "detect" / "runs" / run_name / "weights" / "best.pt"
    eval_model = YOLO(str(best_weights))
    metrics = eval_model.val(
        data=str(data_yaml), split="test", device=0, workers=4,
        project="runs", name=f"{run_name}_test_eval", exist_ok=True,
    )

    held_out_yaml = ROOT / "yolo_exports" / held_out / level / "data.yaml"
    n_classes = len(metrics.names)
    counts = count_instances_per_class(held_out_yaml, "test", n_classes)
    n_instances = sum(counts)

    row = {
        "held_out_dataset": held_out, "model": "yolo26s", "level": level, "split": "test",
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
    held_outs = sys.argv[2:]
    for held_out in held_outs:
        train_one(held_out, level)
