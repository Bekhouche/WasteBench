#!/usr/bin/env python3
"""S4 zero-shot evaluation: Grounding DINO (transformers), text-prompted, no
training or fine-tuning, on all six WasteBench test sets at both taxonomy
levels. Run in the isolated envs/s4 (the main environment has a pre-existing
sklearn/numpy ABI conflict that breaks transformers' generation imports; this
script's model does not need that import path either way, but the venv
avoids the whole issue and matches the YOLOE prompt-ablation result: see
eval_s4_yoloe_prompt2.py's docstring for why these prompts are concrete
synonyms rather than our internal taxonomy label strings).

Usage (run with envs/s4/bin/python3, from the repository root):
    python3 scripts/eval_s4_groundingdino.py level1 sortwaste zerowaste warp taco
    python3 scripts/eval_s4_groundingdino.py level0 sortwaste zerowaste warp taco uavvaste iwhr_floater
"""

import csv
import random
import sys
from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wastebench.datasets import iwhr_floater, sortwaste, taco, uavvaste, warp, zerowaste

ROOT = Path(__file__).resolve().parents[1]
VLM_SUBSAMPLE_N = 100
VLM_SUBSAMPLE_SEED = 42


def subsample_for_vlm(images: list) -> list:
    """Florence-2 and Qwen3-VL use slow generate()-based inference (~1-5s
    per query) rather than a detector's single forward pass; at full
    test-set scale, both VLMs combined would take 10+ hours. Fixed seed so
    both VLMs are scored on the exact same images, keeping them comparable
    to each other (the three detector-style open-vocabulary models above -
    YOLOE, Grounding DINO, OWLv2 - are fast enough to run at full scale and
    do)."""
    if len(images) <= VLM_SUBSAMPLE_N:
        return images
    return random.Random(VLM_SUBSAMPLE_SEED).sample(images, VLM_SUBSAMPLE_N)
RESULTS_CSV = ROOT / "results" / "s4_zeroshot.csv"
MODEL_ID = "IDEA-Research/grounding-dino-tiny"
MODEL_NAME = "groundingdino-tiny-zs"

MODULES = {
    "sortwaste": sortwaste, "zerowaste": zerowaste, "warp": warp,
    "taco": taco, "uavvaste": uavvaste, "iwhr_floater": iwhr_floater,
}

# Same concrete-synonym design as eval_s4_yoloe_prompt2.py's prompt2 variant,
# reused here rather than the literal taxonomy labels from the start: "other"
# is dropped (no coherent real-world query), multiple synonym phrases map
# back to one evaluation category.
LEVEL1_PROMPTS = {
    "plastic": ["plastic", "plastic bottle", "plastic bag"],
    "paper_cardboard": ["cardboard", "cardboard box", "paper"],
    "metal": ["metal", "metal can", "tin can"],
    "glass": ["glass", "glass bottle"],
}
LEVEL0_PROMPTS = {
    "waste": ["trash", "litter", "garbage", "debris", "plastic bottle", "cardboard box", "metal can", "glass bottle"],
}

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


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


def label_to_category_id(label: str, classes: list, category_prompts: dict) -> int | None:
    """Grounding DINO can return a merged label spanning several matched
    phrases (e.g. "plastic cardboard metal") when token spans overlap.
    Score it under the first of our categories whose synonym appears in the
    returned label text, rather than discarding it."""
    for i, cat in enumerate(classes):
        for synonym in category_prompts[cat]:
            if synonym in label:
                return i + 1
    return None


def run_zero_shot(model, processor, images: list, classes: list, category_prompts: dict) -> list:
    text_query = ". ".join(
        synonym for cat in classes for synonym in category_prompts[cat]
    ) + "."
    detections = []
    for idx, img in enumerate(images):
        pil_img = Image.open(img.image_path).convert("RGB")
        inputs = processor(images=pil_img, text=text_query, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model(**inputs)
        # threshold/text_threshold is a hard pre-filter here: anything scored
        # below it never reaches the detections list below, so it never
        # enters the AP computation at all, unlike a plain confidence column
        # a metrics library can still sweep over. An earlier version of this
        # script used 0.25 here while eval_s4_owlv2.py and eval_s4_yoloe.py
        # use 0.1, which silently discarded this model's 0.1-0.25-confidence
        # true positives before AP ever saw them and understated its score
        # relative to the other two open-vocabulary detectors for a reason
        # that had nothing to do with detection quality (caught via external
        # review). Matched to 0.1 here for a fair three-way comparison.
        result = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=0.1, text_threshold=0.1,
            target_sizes=[pil_img.size[::-1]],
        )[0]
        for box, score, label in zip(result["boxes"], result["scores"], result["text_labels"]):
            category_id = label_to_category_id(label, classes, category_prompts)
            if category_id is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            detections.append({
                "image_id": idx, "category_id": category_id,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(score),
            })
    return detections


def evaluate_dataset(dataset: str, level: str):
    if already_done(dataset, level):
        print(f"[{dataset}/{level}] already done, skipping")
        return

    category_prompts = LEVEL1_PROMPTS if level == "level1" else LEVEL0_PROMPTS
    classes = list(category_prompts.keys())

    module = MODULES[dataset]
    test_images = module.load_split("test")

    run_name = f"s4_{dataset}_{level}_groundingdino"
    print(f"\n{'=' * 60}\n[{run_name}] zero-shot evaluating\n{'=' * 60}")

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)
    model.eval()

    gt = build_coco_gt(test_images, classes, level)
    detections = run_zero_shot(model, processor, test_images, classes, category_prompts)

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
