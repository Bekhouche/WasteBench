#!/usr/bin/env python3
"""S4 zero-shot evaluation: OWLv2 (transformers), text-prompted, no training
or fine-tuning, on all six WasteBench test sets at both taxonomy levels. Run
in the isolated envs/s4 (see eval_s4_groundingdino.py's docstring). Same
concrete-synonym prompt design as the other S4 scripts, since the naive
taxonomy-label prompt ("waste") was shown to fail almost completely with
YOLOE (eval_s4_yoloe.py vs. eval_s4_yoloe_prompt2.py).

Usage (run with envs/s4/bin/python3, from the repository root):
    python3 scripts/eval_s4_owlv2.py level1 sortwaste zerowaste warp taco
    python3 scripts/eval_s4_owlv2.py level0 sortwaste zerowaste warp taco uavvaste iwhr_floater
"""

import sys
from pathlib import Path

import torch
from PIL import Image
from pycocotools.cocoeval import COCOeval
from transformers import Owlv2ForObjectDetection, Owlv2Processor

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_s4_groundingdino import LEVEL0_PROMPTS, LEVEL1_PROMPTS, MODULES, append_csv, build_coco_gt
from wastebench.datasets import iwhr_floater, sortwaste, taco, uavvaste, warp, zerowaste  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s4_zeroshot.csv"
MODEL_ID = "google/owlv2-base-patch16-ensemble"
MODEL_NAME = "owlv2-base-zs"

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def already_done(dataset: str, level: str) -> bool:
    if not RESULTS_CSV.exists():
        return False
    import csv
    with open(RESULTS_CSV) as f:
        for row in csv.DictReader(f):
            if row["dataset"] == dataset and row["level"] == level and row["model"] == MODEL_NAME:
                return True
    return False


def run_zero_shot(model, processor, images: list, classes: list, category_prompts: dict) -> list:
    all_prompts = []
    prompt_to_category_idx = []
    for cat_idx, cat in enumerate(classes):
        for synonym in category_prompts[cat]:
            all_prompts.append(synonym)
            prompt_to_category_idx.append(cat_idx + 1)

    detections = []
    for idx, img in enumerate(images):
        pil_img = Image.open(img.image_path).convert("RGB")
        inputs = processor(text=[all_prompts], images=pil_img, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model(**inputs)
        target_sizes = torch.tensor([pil_img.size[::-1]])
        result = processor.post_process_grounded_object_detection(
            outputs=outputs, target_sizes=target_sizes, threshold=0.1,
        )[0]
        for box, score, label_idx in zip(result["boxes"], result["scores"], result["labels"]):
            category_id = prompt_to_category_idx[int(label_idx)]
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

    run_name = f"s4_{dataset}_{level}_owlv2"
    print(f"\n{'=' * 60}\n[{run_name}] zero-shot evaluating\n{'=' * 60}")

    processor = Owlv2Processor.from_pretrained(MODEL_ID)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)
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
