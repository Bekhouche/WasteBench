#!/usr/bin/env python3
"""S5 (few-shot) from three starting checkpoints, so that the effect of the
starting point can be separated from the effect of the k target images:

  s3     YOLO26-s trained on the other WasteBench datasets (the S3 model)
  coco   YOLO26-s with its generic COCO weights (no waste data at all)
  yoloe  YOLOE-26s with its open-vocabulary pretraining, the model of S4;
         its class head starts from the text embeddings of the class names,
         so k=0 is the zero-shot model and the curve links S4 to S5

Every run uses the same nested k=10/50/100 subsets, the full target
validation split for checkpoint selection, and up to 100 epochs with a
patience of 30 (train_s5_v2.py). The learning rate is either "auto"
(ultralytics' optimizer=auto) or "low" (AdamW at one tenth of the auto
rate); both are run, and the analysis keeps, per configuration, the rate
with the higher best validation mAP50-95, never the test score.

Results go to results/s5_init_compare.csv (one row per run, plus a k=0 row
for yoloe). The S3 start at the low rate is train_s5_v2.py and is not rerun.

Usage:
    python3 train_s5_init.py coco auto level0 sortwaste uavvaste
    python3 train_s5_init.py yoloe low level1 taco
"""

import csv
import os
import sys
from pathlib import Path

import torch.multiprocessing as mp
mp.set_start_method("spawn", force=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO, YOLOE
from ultralytics.models.yolo.yoloe import YOLOEPETrainer

from train_s1_batch import count_instances_per_class
from train_s5_batch import K_VALUES, S3_CKPT_ROOT, S5_ROOT, append_csv

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = Path(os.environ.get("S5_INIT_CSV", ROOT / "results" / "s5_init_compare.csv"))
YOLOE_DATA_ROOT = ROOT / "yolo_exports_s5_yoloe"
MAX_EPOCHS = int(os.environ.get("S5_INIT_EPOCHS", 100))
PATIENCE = 30
LOW_LR = {"level0": 0.0002, "level1": 0.000111}

# YOLOE's head starts from these text embeddings: concrete nouns, since the
# literal taxonomy labels were poor text queries in S4
YOLOE_NAMES = {
    "level0": ["trash"],
    "level1": ["plastic", "paper", "metal", "glass", "trash"],
}


def already_done(init: str, lr: str, dataset: str, level: str, k: int) -> bool:
    if not RESULTS_CSV.exists():
        return False
    with open(RESULTS_CSV) as f:
        for row in csv.DictReader(f):
            if (row["init"] == init and row["lr"] == lr and row["dataset"] == dataset
                    and row["level"] == level and int(row["k"]) == k):
                return True
    return False


def yoloe_data_yaml(dataset: str, level: str, k: int) -> Path:
    """Copy of the S5 data.yaml with the YOLOE prompt names; same images and labels."""
    src = S5_ROOT / level / dataset / f"k{k}" / "data.yaml"
    dst = YOLOE_DATA_ROOT / level / dataset / f"k{k}" / "data.yaml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for line in src.read_text().splitlines():
        if line.startswith("names:"):
            break
        lines.append(line)
    lines.append("names:")
    lines += [f"  {i}: {n}" for i, n in enumerate(YOLOE_NAMES[level])]
    dst.write_text("\n".join(lines) + "\n")
    return dst


def build_yoloe(level: str):
    model = YOLOE("yoloe-26s.yaml").load("yoloe-26s-seg.pt")
    names = YOLOE_NAMES[level]
    model.set_classes(names, model.get_text_pe(names))
    return model


def test_metrics(model, data_yaml: Path, dataset: str, level: str, run_name: str) -> dict:
    metrics = model.val(
        data=str(data_yaml), split="test", device=0, workers=4,
        project="runs", name=f"{run_name}_test_eval", exist_ok=True,
    )
    held_out_yaml = ROOT / "yolo_exports" / dataset / level / "data.yaml"
    n_instances = sum(count_instances_per_class(held_out_yaml, "test", len(metrics.names)))
    return {
        "n_instances": n_instances,
        "precision": round(float(metrics.box.mp), 3), "recall": round(float(metrics.box.mr), 3),
        "map50": round(float(metrics.box.map50), 3), "map50_95": round(float(metrics.box.map), 3),
    }


def write_row(init, lr, dataset, level, k, epochs_run, best_epoch, val_best, test):
    row = {"init": init, "lr": lr, "dataset": dataset, "model": "yoloe26s" if init == "yoloe" else "yolo26s",
           "level": level, "k": k, "split": "test", "epochs_run": epochs_run, "best_epoch": best_epoch,
           "val_best_map50_95": val_best, **test}
    append_csv(RESULTS_CSV, list(row.keys()), row)
    print(f"[{init}/{lr}/{dataset}/{level}/k{k}] best_epoch={best_epoch} val={val_best} test mAP50={test['map50']}")


def zero_shot_yoloe(dataset: str, level: str):
    if already_done("yoloe", "none", dataset, level, 0):
        return
    data_yaml = yoloe_data_yaml(dataset, level, 10)  # any k: only the val/test paths are used
    test = test_metrics(build_yoloe(level), data_yaml, dataset, level, f"s5x_yoloe_zs_{dataset}_{level}")
    write_row("yoloe", "none", dataset, level, 0, 0, 0, "", test)


def train_one(init: str, lr: str, dataset: str, level: str, k: int):
    if already_done(init, lr, dataset, level, k):
        print(f"[{init}/{lr}/{dataset}/{level}/k{k}] already done, skipping")
        return

    run_name = f"s5x_{init}_{lr}_{dataset}_{level}_k{k}"
    train_args = dict(epochs=MAX_EPOCHS, imgsz=640, device=0, batch=min(k, 16), workers=4,
                      project="runs", name=run_name, exist_ok=True, patience=PATIENCE)
    if lr == "low":
        train_args.update(optimizer="AdamW", lr0=LOW_LR[level])

    if init == "yoloe":
        data_yaml = yoloe_data_yaml(dataset, level, k)
        model = build_yoloe(level)
        train_args["trainer"] = YOLOEPETrainer
    else:
        data_yaml = S5_ROOT / level / dataset / f"k{k}" / "data.yaml"
        weights = (S3_CKPT_ROOT / f"s3_loo_{dataset}_{level}" / "weights" / "best.pt"
                   if init == "s3" else Path("yolo26s.pt"))
        model = YOLO(str(weights))

    print(f"\n{'=' * 60}\n[{run_name}] training\n{'=' * 60}")
    try:
        model.train(data=str(data_yaml), **train_args)
    except RuntimeError as e:
        # see train_s3_batch.py: a DataLoader worker can be killed during
        # ultralytics' own cleanup after best.pt is already written
        if "DataLoader worker" not in str(e):
            raise

    run_dir = ROOT / "runs" / "detect" / "runs" / run_name
    with open(run_dir / "results.csv") as f:
        rows = list(csv.DictReader(f))
    key = [c for c in rows[0] if "mAP50-95(B)" in c][0]
    val = [float(r[key]) for r in rows]
    best_epoch = max(range(len(val)), key=lambda i: val[i]) + 1

    best = YOLO(str(run_dir / "weights" / "best.pt"))
    test = test_metrics(best, data_yaml, dataset, level, run_name)
    write_row(init, lr, dataset, level, k, len(val), best_epoch, round(max(val), 4), test)


if __name__ == "__main__":
    init, lr, level = sys.argv[1], sys.argv[2], sys.argv[3]
    assert init in ("s3", "coco", "yoloe") and lr in ("auto", "low")
    k_values = [int(k) for k in os.environ["S5_INIT_KS"].split(",")] if "S5_INIT_KS" in os.environ else K_VALUES
    for name in sys.argv[4:]:
        if init == "yoloe":
            zero_shot_yoloe(name, level)
        for k in k_values:
            train_one(init, lr, name, level, k)
