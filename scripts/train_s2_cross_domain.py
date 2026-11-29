#!/usr/bin/env python3
"""S2 cross-domain pairwise evaluation: for each YOLO26-s checkpoint already
trained for S1 (train_s1_batch.py), evaluate it on every OTHER dataset's test
split at the same taxonomy level. Diagonal entries (train==test) are already
in results/s1_in_domain.csv and are not recomputed here.

No new training: every dataset export shares the same fixed class ordering
per level (LEVEL1_CLASSES / LEVEL0_CLASSES, see export_yolo.py), so a
checkpoint's class ids already mean the same thing on any other dataset's
labels; cross-domain evaluation is a plain .val() against a different
data.yaml.

Usage:
    python3 train_s2_cross_domain.py level1
    python3 train_s2_cross_domain.py level0
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

from train_s1_batch import count_instances_per_class

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s2_cross_domain.csv"

LEVEL1_DATASETS = ["sortwaste", "zerowaste", "warp", "taco"]
LEVEL0_DATASETS = ["sortwaste", "zerowaste", "warp", "taco", "uavvaste", "iwhr_floater"]


def append_csv(path: Path, header: list, row: dict):
    exists = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def already_done(train_ds: str, test_ds: str, level: str) -> bool:
    if not RESULTS_CSV.exists():
        return False
    with open(RESULTS_CSV) as f:
        for row in csv.DictReader(f):
            if row["train_dataset"] == train_ds and row["test_dataset"] == test_ds and row["level"] == level:
                return True
    return False


def checkpoint_run_name(dataset: str, level: str) -> str:
    # SortWaste's level1 S1 run predates the level0/level1 suffix convention
    # (it was the very first YOLO26-s run in the project, before
    # train_s1_batch.py's run_name scheme existed) and is saved without it.
    if dataset == "sortwaste" and level == "level1":
        return "sortwaste_yolo26s"
    return f"{dataset}_yolo26s_{level}"


def evaluate_pair(train_ds: str, test_ds: str, level: str):
    if already_done(train_ds, test_ds, level):
        print(f"[{train_ds}->{test_ds}/{level}] already done, skipping")
        return

    weights = ROOT / "runs" / "detect" / "runs" / checkpoint_run_name(train_ds, level) / "weights" / "best.pt"
    if not weights.exists():
        raise FileNotFoundError(f"no S1 checkpoint for {train_ds}/{level}: {weights}")

    test_yaml = ROOT / "yolo_exports" / test_ds / level / "data.yaml"
    if not test_yaml.exists():
        raise FileNotFoundError(f"no export for {test_ds}/{level}: run export_yolo.py first")

    run_name = f"s2_{train_ds}_on_{test_ds}_{level}"
    print(f"\n{'=' * 60}\n[{run_name}] evaluating\n{'=' * 60}")

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(test_yaml), split="test", device=0, workers=0,
        # workers=0 deliberately: workers=2 (and the ultralytics default of
        # 8) deadlocked silently for 14+ hours with no error, no crash and
        # low but nonzero accumulated CPU time on a single worker - the
        # classic PyTorch DataLoader fork-after-CUDA-init hang, not resource
        # contention (confirmed separately: it recurred with memory and
        # swap both nearly idle). These eval sets are small, so synchronous,
        # single-process loading is still fast and avoids the fork entirely.
        project="runs", name=f"{run_name}_eval", exist_ok=True,
    )

    n_classes = len(metrics.names)
    counts = count_instances_per_class(test_yaml, "test", n_classes)
    n_instances = sum(counts)

    row = {
        "train_dataset": train_ds, "test_dataset": test_ds, "model": "yolo26s", "level": level,
        "split": "test", "n_instances": n_instances,
        "precision": round(float(metrics.box.mp), 3),
        "recall": round(float(metrics.box.mr), 3),
        "map50": round(float(metrics.box.map50), 3),
        "map50_95": round(float(metrics.box.map), 3),
    }
    append_csv(RESULTS_CSV, list(row.keys()), row)
    print(f"[{run_name}] mAP50={row['map50']} mAP50-95={row['map50_95']}")


if __name__ == "__main__":
    level = sys.argv[1]
    datasets = LEVEL1_DATASETS if level == "level1" else LEVEL0_DATASETS
    for train_ds in datasets:
        for test_ds in datasets:
            if train_ds == test_ds:
                continue
            evaluate_pair(train_ds, test_ds, level)
