#!/usr/bin/env python3
"""Train + evaluate Faster R-CNN for S3 (leave-one-dataset-out), with the
training loop, schedule and evaluation of S1 (train_fasterrcnn_batch.py).
The pool is the union of the other datasets' train splits, checkpoint
selection uses the union of their val splits, and the test split is the
held-out dataset's own test split.

train_one() is reused unchanged: the held-out run is registered as a pooled
"dataset" whose load_all() returns these three splits, and the result CSVs
are redirected so results/s1_in_domain*.csv are not touched.

Usage (main environment, like train_fasterrcnn_batch.py):
    python3 train_s3_fasterrcnn.py level0 sortwaste zerowaste
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train_fasterrcnn_batch as frcnn

ROOT = Path(__file__).resolve().parents[1]
LEVEL1_DATASETS = ["sortwaste", "zerowaste", "warp", "taco"]
LEVEL0_DATASETS = ["sortwaste", "zerowaste", "warp", "taco", "uavvaste", "iwhr_floater"]

frcnn.RESULTS_CSV = ROOT / "results" / "s3_leave_one_out_fasterrcnn.csv"
frcnn.RESULTS_PER_CLASS_CSV = ROOT / "results" / "s3_leave_one_out_fasterrcnn_per_class.csv"


class PooledSplits:
    def __init__(self, held_out: str, pool: list):
        self.held_out, self.pool = held_out, pool

    def load_all(self):
        train, val = [], []
        for name in self.pool:
            splits = frcnn.MODULES[name].load_all()
            train += splits["train"]
            val += splits["val"]
        return {"train": train, "val": val, "test": frcnn.MODULES[self.held_out].load_split("test")}


def already_done(key: str) -> bool:
    if not frcnn.RESULTS_CSV.exists():
        return False
    return any(line.startswith(key + ",") for line in frcnn.RESULTS_CSV.read_text().splitlines())


if __name__ == "__main__":
    level = sys.argv[1]
    datasets = LEVEL1_DATASETS if level == "level1" else LEVEL0_DATASETS
    for held_out in sys.argv[2:]:
        key = f"s3_loo_{held_out}"
        if already_done(key):
            print(f"[{key}/{level}] already done, skipping")
            continue
        frcnn.MODULES[key] = PooledSplits(held_out, [d for d in datasets if d != held_out])
        frcnn.train_one(key, level)
