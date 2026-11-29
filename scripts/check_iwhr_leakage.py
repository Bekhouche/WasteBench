#!/usr/bin/env python3
"""IWHR_AI_Lable_Floater_V1 has a plain random image-level split, and
dedup_check.py finds near-duplicate (exact phash) groups that cross its
train/test boundary. This check measures whether that leakage inflates the
in-domain result: it builds a "clean" copy of the IWHR test split without the
test images that have an exact-phash twin in train or val, then
re-evaluates the existing S1 YOLO26-s checkpoint on both the full and the
clean test split. RF-DETR is evaluated on the same clean split by
eval_iwhr_clean_rfdetr.py (its own venv); two detectors are enough to see
whether the leakage moves the in-domain score.

Writes yolo_exports_iwhr_clean/level0 (symlinks), results/iwhr_leak_images.txt
and results/iwhr_leakage_check.csv.

Usage (main environment):
    python3 check_iwhr_leakage.py
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "yolo_exports" / "iwhr_floater" / "level0"
CLEAN = ROOT / "yolo_exports_iwhr_clean" / "level0"
RESULTS_CSV = ROOT / "results" / "iwhr_leakage_check.csv"
LEAK_LIST = ROOT / "results" / "iwhr_leak_images.txt"


def leaked_test_images() -> set:
    hashes = defaultdict(list)
    for split in ("train", "val", "test"):
        for img in (EXPORT / "images" / split).iterdir():
            hashes[str(imagehash.phash(Image.open(img)))].append((split, img.name))
    leaked = set()
    for items in hashes.values():
        splits = {s for s, _ in items}
        if "test" in splits and splits - {"test"}:
            leaked |= {name for s, name in items if s == "test"}
    return leaked


def build_clean_split(leaked: set):
    for kind in ("images", "labels"):
        (CLEAN / kind / "test").mkdir(parents=True, exist_ok=True)
    for img in (EXPORT / "images" / "test").iterdir():
        if img.name in leaked:
            continue
        dst = CLEAN / "images" / "test" / img.name
        if not dst.exists():
            dst.symlink_to(img.resolve())
        lbl = EXPORT / "labels" / "test" / f"{img.stem}.txt"
        dst_lbl = CLEAN / "labels" / "test" / lbl.name
        if lbl.exists() and not dst_lbl.exists():
            dst_lbl.symlink_to(lbl.resolve())
    (CLEAN / "data.yaml").write_text(
        f"path: {CLEAN}\ntrain: images/test\nval: images/test\ntest: images/test\nnc: 1\nnames:\n  0: waste\n")


def append(row):
    exists = RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    leaked = leaked_test_images()
    LEAK_LIST.write_text("\n".join(sorted(leaked)) + "\n")
    n_test = len(list((EXPORT / "images" / "test").iterdir()))
    print(f"{len(leaked)} of {n_test} IWHR test images have an exact-phash twin in train/val")
    build_clean_split(leaked)

    weights = ROOT / "runs" / "detect" / "runs" / "iwhr_floater_yolo26s_level0" / "weights" / "best.pt"
    for name, yaml in (("full", EXPORT / "data.yaml"), ("clean", CLEAN / "data.yaml")):
        m = YOLO(str(weights)).val(data=str(yaml), split="test", device=0, workers=0,
                                   project="runs", name=f"iwhr_leak_{name}", exist_ok=True)
        append({"model": "yolo26s", "test_split": name,
                "n_images": n_test if name == "full" else n_test - len(leaked),
                "map50": round(float(m.box.map50), 3), "map50_95": round(float(m.box.map), 3)})
