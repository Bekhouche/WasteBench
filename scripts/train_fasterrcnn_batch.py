#!/usr/bin/env python3
"""Train + evaluate Faster R-CNN (torchvision, ResNet50-FPN-v2, COCO-pretrained)
for S1 (in-domain) on a batch of (dataset, level) pairs, sequentially,
appending each result to the same results/s1_in_domain*.csv files the
YOLO26/RF-DETR batches write to.

Unlike the other two detectors, torchvision has no turnkey train()/val() API,
so this script implements a standard reference-style train loop and a
pycocotools-based COCO evaluation directly. Reuses the wastebench loaders
(this runs in the main environment, not an isolated venv - torchvision and
pycocotools are already present there, no new packages needed).

Usage:
    python3 train_fasterrcnn_batch.py level1 sortwaste zerowaste warp taco
    python3 train_fasterrcnn_batch.py level0 sortwaste zerowaste warp taco uavvaste iwhr_floater
"""

import csv
import sys
import time
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wastebench.datasets import iwhr_floater, sortwaste, taco, uavvaste, warp, zerowaste

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s1_in_domain.csv"
RESULTS_PER_CLASS_CSV = ROOT / "results" / "s1_in_domain_per_class.csv"

LEVEL1_CLASSES = ["plastic", "paper_cardboard", "metal", "glass", "other"]
LEVEL0_CLASSES = ["waste"]
MODEL_NAME = "fasterrcnn-r50fpn"

MODULES = {
    "sortwaste": sortwaste, "zerowaste": zerowaste, "warp": warp,
    "taco": taco, "uavvaste": uavvaste, "iwhr_floater": iwhr_floater,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_EPOCHS = 30
PATIENCE = 10  # eval rounds without mAP50-95 improvement


class DetectionDataset(Dataset):
    """Wraps wastebench UnifiedImage records as (image_tensor, target_dict)
    pairs in the format torchvision's detection models expect: absolute
    xyxy boxes, 1-indexed labels (0 is reserved for background)."""

    def __init__(self, images: list, classes: list, level: str):
        self.images = images
        self.class_to_id = {c: i + 1 for i, c in enumerate(classes)}
        self.level = level

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        pil_img = __import__("PIL.Image", fromlist=["Image"]).open(img.image_path).convert("RGB")

        boxes, labels = [], []
        for box in img.boxes:
            label = box.level1 if self.level == "level1" else box.level0
            if label not in self.class_to_id:
                continue
            if box.w <= 0 or box.h <= 0:
                # A handful of source annotations (3/23692 in IWHR floater)
                # are genuinely zero-width/zero-height; torchvision's
                # detector asserts strictly on positive box size (unlike
                # ultralytics/RF-DETR, which tolerate these silently), so
                # they must be dropped here rather than upstream in the
                # loader, which reports native annotations as-is.
                continue
            boxes.append([box.x, box.y, box.x + box.w, box.y + box.h])
            labels.append(self.class_to_id[label])

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            "image_id": idx,
        }
        return TF.to_tensor(pil_img), target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(n_classes: int):
    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, n_classes + 1)  # +1 for background
    return model.to(DEVICE)


def append_csv(path: Path, header: list, row: dict):
    exists = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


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
        "info": {},  # pycocotools' loadRes() deep-copies this key unconditionally
        "licenses": [],
        "images": coco_images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)],
    }
    gt.createIndex()
    return gt


@torch.no_grad()
def run_inference(model, dataset: DetectionDataset) -> list:
    model.eval()
    loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_fn, num_workers=4)
    detections = []
    for images, targets in loader:
        images = [img.to(DEVICE) for img in images]
        outputs = model(images)
        for target, output in zip(targets, outputs):
            image_id = target["image_id"]
            boxes = output["boxes"].cpu().numpy()
            scores = output["scores"].cpu().numpy()
            labels = output["labels"].cpu().numpy()
            for box, score, label in zip(boxes, scores, labels):
                x1, y1, x2, y2 = box
                detections.append({
                    "image_id": image_id, "category_id": int(label),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                })
    return detections


def evaluate(model, dataset: DetectionDataset, classes: list, level: str):
    gt = build_coco_gt(dataset.images, classes, level)
    detections = run_inference(model, dataset)
    if not detections:
        return None, None

    dt = gt.loadRes(detections)
    ev = COCOeval(gt, dt, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    per_class_ap = {}
    precision = ev.eval["precision"]  # [T, R, K, A, M]
    for i, cls_name in enumerate(classes):
        cls_precision = precision[:, :, i, 0, -1]  # area='all', maxDets=100
        valid = cls_precision[cls_precision > -1]
        per_class_ap[cls_name] = float(valid.mean()) if valid.size else float("nan")

    return ev.stats, per_class_ap  # stats[0]=mAP50-95, stats[1]=mAP50


def train_one(dataset: str, level: str):
    classes = LEVEL1_CLASSES if level == "level1" else LEVEL0_CLASSES
    run_name = f"{dataset}_fasterrcnn_{level}"
    print(f"\n{'=' * 60}\n[{run_name}] training on {DEVICE}\n{'=' * 60}")

    module = MODULES[dataset]
    splits = module.load_all()
    train_images = splits["train"]
    val_images = splits.get("val", splits.get("test"))
    test_images = splits["test"]

    train_ds = DetectionDataset(train_images, classes, level)
    val_ds = DetectionDataset(val_images, classes, level)
    test_ds = DetectionDataset(test_images, classes, level)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate_fn, num_workers=4)

    model = build_model(len(classes))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_map = -1.0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        for images, targets in train_loader:
            images = [img.to(DEVICE) for img in images]
            # "image_id" is a plain int (used only for COCO-eval bookkeeping,
            # never touched by the model), so it must not go through .to() -
            # only the tensor-valued keys (boxes, labels) need the device move.
            targets = [
                {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in t.items()}
                for t in targets
            ]
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
        scheduler.step()

        stats, _ = evaluate(model, val_ds, classes, level)
        val_map = stats[0] if stats is not None else 0.0
        print(f"[{run_name}] epoch {epoch + 1}/{MAX_EPOCHS} "
              f"loss={total_loss / len(train_loader):.4f} val_mAP50-95={val_map:.4f} "
              f"({time.time() - t0:.1f}s)")

        if val_map > best_map:
            best_map = val_map
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"[{run_name}] early stopping at epoch {epoch + 1} "
                      f"(no improvement for {PATIENCE} epochs)")
                break

    model.load_state_dict(best_state)
    checkpoint_dir = ROOT / "runs" / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, checkpoint_dir / "best.pt")

    print(f"[{run_name}] evaluating on test split")
    stats, per_class_ap = evaluate(model, test_ds, classes, level)

    n_instances = sum(
        1 for img in test_images for box in img.boxes
        if (box.level1 if level == "level1" else box.level0) in (LEVEL1_CLASSES if level == "level1" else LEVEL0_CLASSES)
        and box.w > 0 and box.h > 0
    )

    row = {
        "dataset": dataset, "model": MODEL_NAME, "level": level, "split": "test",
        "n_instances": n_instances,
        "precision": "", "recall": round(float(stats[8]), 3),  # AR@100 as the closest analog
        "map50": round(float(stats[1]), 3), "map50_95": round(float(stats[0]), 3),
        "counting_mae": "",
    }
    append_csv(RESULTS_CSV, list(row.keys()), row)

    for cls_name in classes:
        cls_n = sum(
            1 for img in test_images for box in img.boxes
            if (box.level1 if level == "level1" else box.level0) == cls_name
            and box.w > 0 and box.h > 0
        )
        per_class_row = {
            "dataset": dataset, "model": MODEL_NAME, "level": level, "split": "test",
            "class": cls_name, "n_instances": cls_n,
            "precision": "", "recall": "",
            "map50": "", "map50_95": round(per_class_ap[cls_name], 3) if cls_n else "",
        }
        append_csv(RESULTS_PER_CLASS_CSV, list(per_class_row.keys()), per_class_row)

    print(f"[{run_name}] mAP50={row['map50']} mAP50-95={row['map50_95']}")


if __name__ == "__main__":
    level = sys.argv[1]
    datasets = sys.argv[2:]
    for name in datasets:
        train_one(name, level)
