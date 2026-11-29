#!/usr/bin/env python3
"""Extra training seeds for YOLO26-s S1, with the S2 row of each checkpoint.

Same recipe as train_s1_batch.py (100 epochs, imgsz 640, batch 64 on two
GPUs, patience 30); only the seed changes. The paper's runs use the
Ultralytics default seed 0. Each checkpoint is then evaluated on every test
split of its level, which gives the S1 diagonal and the S2 row in one pass.
Results are appended to results/seeds/s1_s2_seeds.csv and finished
(seed, level, train, test) rows are skipped on restart.

Usage:
    python3 train_s1_seeds.py 1 2
"""

import csv
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "seeds"
CSV = OUT / "s1_s2_seeds.csv"
FIELDS = ["seed", "level", "train_dataset", "test_dataset", "setting", "map50", "map50_95"]

LEVELS = {
    "level1": ["sortwaste", "zerowaste", "warp", "taco"],
    "level0": ["sortwaste", "zerowaste", "warp", "taco", "uavvaste", "iwhr_floater"],
}


def done():
    if not CSV.exists():
        return set()
    with open(CSV) as f:
        return {(r["seed"], r["level"], r["train_dataset"], r["test_dataset"]) for r in csv.DictReader(f)}


def append(row):
    new = not CSV.exists()
    with open(CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def run(seed, level, train):
    names = LEVELS[level]
    finished = done()
    if all((str(seed), level, train, t) in finished for t in names):
        print(f"[seed{seed} {train}/{level}] already done")
        return
    run_name = f"{train}_yolo26s_{level}_seed{seed}"
    weights = ROOT / "runs" / "detect" / "runs" / run_name / "weights" / "best.pt"
    if not weights.exists():
        print(f"\n{'=' * 60}\n[{run_name}] training\n{'=' * 60}")
        YOLO("yolo26s.pt").train(
            data=str(ROOT / "yolo_exports" / train / level / "data.yaml"),
            epochs=100, imgsz=640, device=[0, 1], batch=64,
            project="runs", name=run_name, exist_ok=True, patience=30,
            seed=seed, deterministic=True,
        )
    model = YOLO(str(weights))
    for test in names:
        if (str(seed), level, train, test) in finished:
            continue
        # workers=0 for the same reason as train_s2_cross_domain.py (fork after CUDA init hang).
        m = model.val(data=str(ROOT / "yolo_exports" / test / level / "data.yaml"), split="test",
                      device=0, workers=0, plots=False, verbose=False,
                      project=str(OUT / "val_runs"), name=f"{run_name}_on_{test}", exist_ok=True)
        append({"seed": seed, "level": level, "train_dataset": train, "test_dataset": test,
                "setting": "s1" if test == train else "s2",
                "map50": round(float(m.box.map50), 3), "map50_95": round(float(m.box.map), 3)})
        print(f"[{run_name} on {test}] mAP50={m.box.map50:.3f}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in map(int, sys.argv[1:]):
        for level, names in LEVELS.items():
            for train in names:
                run(seed, level, train)
    print("ALL DONE")
