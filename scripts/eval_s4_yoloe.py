#!/usr/bin/env python3
"""S4 zero-shot evaluation: YOLOE (ultralytics), text-prompted with our own
class names, no training or fine-tuning, on all six WasteBench test sets at
both taxonomy levels. Appends results to results/s4_zeroshot.csv.

Usage:
    python3 eval_s4_yoloe.py level1 sortwaste zerowaste warp taco
    python3 eval_s4_yoloe.py level0 sortwaste zerowaste warp taco uavvaste iwhr_floater
"""

import csv
import sys
from pathlib import Path

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLOE

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wastebench.datasets import iwhr_floater, sortwaste, taco, uavvaste, warp, zerowaste

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s4_zeroshot.csv"

LEVEL1_CLASSES = ["plastic", "paper_cardboard", "metal", "glass", "other"]
LEVEL0_CLASSES = ["waste"]
MODEL_WEIGHTS = "yoloe-26s-seg.pt"
MODEL_NAME = "yoloe-26s-zs"

MODULES = {
    "sortwaste": sortwaste, "zerowaste": zerowaste, "warp": warp,
    "taco": taco, "uavvaste": uavvaste, "iwhr_floater": iwhr_floater,
}

DEVICE = 0 if torch.cuda.is_available() else "cpu"


def append_csv(path: Path, header: list, row: dict):
    exists = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def already_done(dataset: str, level: str) -> bool:
    if not RESULTS_CSV.exists():
        return False
    with open(RESULTS_CSV) as f:
        for row in csv.DictReader(f):
            if row["dataset"] == dataset and row["level"] == level and row["model"] == MODEL_NAME:
                return True
    return False


def build_coco_gt(images: list, classes: list, level: str) -> COCO:
    class_to_id = {c: i + 1 for i, c in enumerate(classes)}
    coco_images, annotations = [], []
    ann_id = 0
    for idx, img in enumerate(images):
        coco_images.append({"id": idx, "width": img.width, "height": img.height})
        for box in img.boxes:
            label = box.level1 if level == "level1" else box.level0
            if label not in class_to_id or box.w <= 0 or box.h <= 0:
                continue
            annotations.append({
                "id": ann_id, "image_id": idx, "category_id": class_to_id[label],
                "bbox": [box.x, box.y, box.w, box.h], "area": box.w * box.h, "iscrowd": 0,
            })
            ann_id += 1

    gt = COCO()
    gt.dataset = {
        "info": {}, "licenses": [],
        "images": coco_images, "annotations": annotations,
        "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)],
    }
    gt.createIndex()
    return gt


def run_zero_shot(model, images: list) -> list:
    detections = []
    for idx, img in enumerate(images):
        result = model.predict(img.image_path, device=DEVICE, verbose=False, conf=0.1)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy()
        for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
            detections.append({
                "image_id": idx, "category_id": int(k) + 1,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(c),
            })
    return detections


def evaluate_dataset(dataset: str, level: str):
    if already_done(dataset, level):
        print(f"[{dataset}/{level}] already done, skipping")
        return

    classes = LEVEL1_CLASSES if level == "level1" else LEVEL0_CLASSES
    module = MODULES[dataset]
    test_images = module.load_split("test")

    run_name = f"s4_{dataset}_{level}_yoloe"
    print(f"\n{'=' * 60}\n[{run_name}] zero-shot evaluating\n{'=' * 60}")

    model = YOLOE(MODEL_WEIGHTS)
    model.set_classes(classes, model.get_text_pe(classes))

    gt = build_coco_gt(test_images, classes, level)
    detections = run_zero_shot(model, test_images)

    n_instances = sum(
        1 for img in test_images for box in img.boxes
        if (box.level1 if level == "level1" else box.level0) in classes
        and box.w > 0 and box.h > 0
    )

    if not detections:
        print(f"[{run_name}] WARNING: zero detections, recording zero mAP")
        row = {
            "dataset": dataset, "model": MODEL_NAME, "level": level, "split": "test",
            "n_instances": n_instances, "precision": "", "recall": 0.0,
            "map50": 0.0, "map50_95": 0.0,
        }
        append_csv(RESULTS_CSV, list(row.keys()), row)
        return

    dt = gt.loadRes(detections)
    ev = COCOeval(gt, dt, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    row = {
        "dataset": dataset, "model": MODEL_NAME, "level": level, "split": "test",
        "n_instances": n_instances, "precision": "",
        "recall": round(float(ev.stats[8]), 3),
        "map50": round(float(ev.stats[1]), 3),
        "map50_95": round(float(ev.stats[0]), 3),
    }
    append_csv(RESULTS_CSV, list(row.keys()), row)
    print(f"[{run_name}] mAP50={row['map50']} mAP50-95={row['map50_95']}")


if __name__ == "__main__":
    level = sys.argv[1]
    datasets = sys.argv[2:]
    for name in datasets:
        evaluate_dataset(name, level)
