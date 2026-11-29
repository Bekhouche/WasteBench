#!/usr/bin/env python3
"""Train + evaluate RF-DETR (small) for S3 (leave-one-domain-out), with the
same training settings as S1 (train_rfdetr_batch.py), on the pools built by
build_s3_pool.py.

RF-DETR reads a YOLO dataset from dataset_dir/images/{train,val,test}, and if
it cannot resolve a test split it silently falls back to the validation split
with only a logged warning. The YOLO pools point test: at an absolute path,
so this script builds an RF-DETR view of each pool in yolo_exports_s3_rfdetr/
whose images/test and labels/test are symlinks to the held-out dataset's own
test split. After evaluation, the number of test images RF-DETR reports must
equal the held-out test size, otherwise the result is not written.

Must be run with the isolated venv's interpreter:
    envs/rfdetr/bin/python3 scripts/train_s3_rfdetr.py level0 sortwaste zerowaste
"""

import csv
import logging
import sys
from pathlib import Path

from rfdetr import RFDETRSmall

ROOT = Path(__file__).resolve().parents[1]
S3_ROOT = ROOT / "yolo_exports_s3"
RFDETR_POOL_ROOT = ROOT / "yolo_exports_s3_rfdetr"
RESULTS_CSV = ROOT / "results" / "s3_leave_one_out_rfdetr.csv"

LEVEL1_CLASSES = ["plastic", "paper_cardboard", "metal", "glass", "other"]
LEVEL0_CLASSES = ["waste"]
MODEL_NAME = "rfdetr-small"


class TestFallbackDetector(logging.Handler):
    """Records RF-DETR's warning that it could not resolve a test split and
    evaluated the val split instead (rfdetr/training/module_data.py)."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.fell_back = False

    def emit(self, record):
        if "No resolvable 'test' split" in record.getMessage():
            self.fell_back = True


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


def build_rfdetr_pool(held_out: str, level: str, classes: list) -> Path:
    yolo_pool = S3_ROOT / level / f"loo_{held_out}"
    held_out_export = ROOT / "yolo_exports" / held_out / level
    if not (yolo_pool / "data.yaml").exists():
        raise FileNotFoundError(f"no S3 pool for {held_out}/{level}: run build_s3_pool.py first")

    # Split directories must be real directories inside the pool: RF-DETR
    # ignores a declared split whose directory resolves outside dataset_dir
    # (a directory symlink does), so only the files inside are symlinked.
    pool = RFDETR_POOL_ROOT / level / f"loo_{held_out}"
    for kind in ("images", "labels"):
        sources = {
            "train": yolo_pool / kind / "train",
            "val": yolo_pool / kind / "val",
            "test": held_out_export / kind / "test",
        }
        for split, src_dir in sources.items():
            dst_dir = pool / kind / split
            if dst_dir.is_symlink():
                dst_dir.unlink()
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in src_dir.iterdir():
                dst = dst_dir / src.name
                if not dst.exists():
                    dst.symlink_to(src.resolve())

    lines = ["train: images/train", "val: images/val", "test: images/test",
             f"nc: {len(classes)}", "names:"]
    lines += [f"  {i}: {c}" for i, c in enumerate(classes)]
    (pool / "data.yaml").write_text("\n".join(lines) + "\n")
    return pool


def count_split(pool: Path, split: str) -> tuple:
    n_images = len(list((pool / "images" / split).iterdir()))
    n_boxes = sum(
        1 for f in (pool / "labels" / split).glob("*.txt")
        for line in f.read_text().splitlines() if line.strip()
    )
    return n_images, n_boxes


def train_one(held_out: str, level: str):
    if already_done(held_out, level):
        print(f"[loo_{held_out}/{level}] already done, skipping")
        return

    classes = LEVEL1_CLASSES if level == "level1" else LEVEL0_CLASSES
    pool = build_rfdetr_pool(held_out, level, classes)
    run_name = f"s3_loo_{held_out}_rfdetr_{level}"
    n_test_images, n_instances = count_split(pool, "test")
    print(f"\n{'=' * 60}\n[{run_name}] training, held-out test = {n_test_images} images\n{'=' * 60}")

    model = RFDETRSmall()
    model.train(
        dataset_dir=str(pool),
        dataset_file="yolo",
        epochs=100,
        batch_size=8,
        device="cuda",
        output_dir=str(ROOT / "runs" / run_name),
        class_names=classes,
        early_stopping=True,
        early_stopping_patience=30,
    )

    # evaluate the checkpoint selected on the pooled val split, not the weights
    # left in memory after the last epoch
    print(f"[{run_name}] evaluating best checkpoint on held-out {held_out} test split")
    best = ROOT / "runs" / run_name / "checkpoint_best_total.pth"
    model = RFDETRSmall.from_checkpoint(str(best), num_classes=len(classes))
    detector = TestFallbackDetector()
    loggers = [logging.getLogger(), logging.getLogger("rf-detr"), logging.getLogger("rfdetr")]
    for lg in loggers:
        lg.addHandler(detector)
    try:
        metrics = model.evaluate(split="test", dataset_dir=str(pool), device="cuda")
    finally:
        for lg in loggers:
            lg.removeHandler(detector)
    if detector.fell_back:
        raise RuntimeError(f"[{run_name}] RF-DETR evaluated the val split instead of the "
                           f"{n_test_images}-image held-out test split; result not written")

    row = {
        "held_out_dataset": held_out, "model": MODEL_NAME, "level": level, "split": "test",
        "n_images": n_test_images, "n_instances": n_instances,
        "precision": round(metrics.get("test/precision", float("nan")), 3),
        "recall": round(metrics.get("test/recall", float("nan")), 3),
        "map50": round(metrics.get("test/mAP_50", float("nan")), 3),
        "map50_95": round(metrics.get("test/mAP_50_95", float("nan")), 3),
    }
    append_csv(RESULTS_CSV, list(row.keys()), row)
    print(f"[{run_name}] mAP50={row['map50']} mAP50-95={row['map50_95']}")


if __name__ == "__main__":
    level = sys.argv[1]
    held_outs = sys.argv[2:]
    for held_out in held_outs:
        train_one(held_out, level)
