#!/usr/bin/env python3
"""S4 zero-shot evaluation, prompt ablation variant 2: YOLOE text-prompted
with concrete material/object nouns rather than our internal taxonomy label
names. Motivated by a direct test: the literal label "waste" (used by
eval_s4_yoloe.py's baseline run) returns zero detections across the whole
benchmark, while concrete synonyms ("trash", "plastic", "cardboard", ...)
recover real detections on the same images - our taxonomy's label strings
are a poor CLIP-style text query, not evidence that YOLOE cannot see waste
at all. Several synonym prompts can map to the same evaluation category;
model output class indices are remapped back to the category id before
scoring. Appends to the same results/s4_zeroshot.csv as the baseline run,
under a different model name.

Usage:
    python3 eval_s4_yoloe_prompt2.py level1 sortwaste zerowaste warp taco
    python3 eval_s4_yoloe_prompt2.py level0 sortwaste zerowaste warp taco uavvaste iwhr_floater
"""

import sys
from pathlib import Path

import torch
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLOE

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_s4_yoloe import MODULES, append_csv, build_coco_gt
from wastebench.datasets import iwhr_floater, sortwaste, taco, uavvaste, warp, zerowaste  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s4_zeroshot.csv"
MODEL_WEIGHTS = "yoloe-26s-seg.pt"
MODEL_NAME = "yoloe-26s-zs-prompt2"

# category name -> list of concrete synonym prompts that should all count as
# that category at scoring time. "other" has no good concrete noun (it is
# an internal catch-all, not a real-world object class) and is intentionally
# left out: a zero-shot model cannot be expected to query for a category
# with no coherent visual or textual identity.
LEVEL1_PROMPTS = {
    "plastic": ["plastic", "plastic bottle", "plastic bag"],
    "paper_cardboard": ["cardboard", "cardboard box", "paper"],
    "metal": ["metal", "metal can", "tin can"],
    "glass": ["glass", "glass bottle"],
}
LEVEL0_PROMPTS = {
    "waste": ["trash", "litter", "garbage", "debris", "plastic bottle", "cardboard box", "metal can", "glass bottle"],
}

DEVICE = 0 if torch.cuda.is_available() else "cpu"


def already_done(dataset: str, level: str) -> bool:
    if not RESULTS_CSV.exists():
        return False
    import csv
    with open(RESULTS_CSV) as f:
        for row in csv.DictReader(f):
            if row["dataset"] == dataset and row["level"] == level and row["model"] == MODEL_NAME:
                return True
    return False


def run_zero_shot(model, images: list, prompt_to_category_idx: list) -> list:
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
            category_id = prompt_to_category_idx[int(k)]
            detections.append({
                "image_id": idx, "category_id": category_id,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(c),
            })
    return detections


def evaluate_dataset(dataset: str, level: str):
    if already_done(dataset, level):
        print(f"[{dataset}/{level}] already done, skipping")
        return

    category_prompts = LEVEL1_PROMPTS if level == "level1" else LEVEL0_PROMPTS
    classes = list(category_prompts.keys())

    all_prompts = []
    prompt_to_category_idx = []  # index i -> 1-based category id matching `classes`
    for cat_idx, cat in enumerate(classes):
        for synonym in category_prompts[cat]:
            all_prompts.append(synonym)
            prompt_to_category_idx.append(cat_idx + 1)

    module = MODULES[dataset]
    test_images = module.load_split("test")

    run_name = f"s4_{dataset}_{level}_yoloe_prompt2"
    print(f"\n{'=' * 60}\n[{run_name}] zero-shot evaluating ({len(all_prompts)} synonym prompts for {len(classes)} categories)\n{'=' * 60}")

    model = YOLOE(MODEL_WEIGHTS)
    model.set_classes(all_prompts, model.get_text_pe(all_prompts))

    gt = build_coco_gt(test_images, classes, level)
    detections = run_zero_shot(model, test_images, prompt_to_category_idx)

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
