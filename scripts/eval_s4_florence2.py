#!/usr/bin/env python3
"""S4 zero-shot evaluation: Florence-2 (transformers, trust_remote_code), no
training or fine-tuning, on all six WasteBench test sets at both taxonomy
levels. Run in the isolated envs/florence2 (Florence-2's HF remote code
raises AttributeErrors against transformers 5.x's modeling internals;
the paper's runs used transformers==4.49.0, see requirements-florence2.txt).

One <OPEN_VOCABULARY_DETECTION> query per category per image (not per
synonym: a generate() call per synonym was tested and found too slow to be
worth it here, unlike the detector-style models). A real, structural
limitation surfaced during setup and is disclosed rather than hidden:
Florence-2's open-vocabulary task always returns at least one box per
query, even for objects absent from the image (confirmed with nonsense
queries like "unicorn"/"spaceship" on a conveyor-belt image, both on the
base and large checkpoints) - it has no reject/absent output, unlike the
detector-style open-vocabulary models (Grounding DINO, OWLv2, YOLOE), which
threshold a real confidence score. generate() also gives no comparable
per-box confidence, so every box here is scored at 1.0; COCOeval still
produces a valid, if structurally different, mAP given this.

Usage (run with envs/florence2/bin/python3, from the repository root):
    python3 scripts/eval_s4_florence2.py level1 sortwaste zerowaste warp taco
    python3 scripts/eval_s4_florence2.py level0 sortwaste zerowaste warp taco uavvaste iwhr_floater
"""

import sys
from pathlib import Path

import torch
from PIL import Image
from pycocotools.cocoeval import COCOeval
from transformers import AutoModelForCausalLM, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_s4_groundingdino import MODULES, append_csv, build_coco_gt, subsample_for_vlm
from wastebench.datasets import iwhr_floater, sortwaste, taco, uavvaste, warp, zerowaste  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s4_zeroshot.csv"
MODEL_ID = "microsoft/Florence-2-base"
MODEL_NAME = "florence2-base-zs"
TASK = "<OPEN_VOCABULARY_DETECTION>"

# One natural-language query phrase per category (not a synonym list: each
# query here costs a full generate() call, unlike the detector-style models
# above, so this stays to one phrase per category for tractable runtime).
LEVEL1_QUERIES = {
    "plastic": "plastic",
    "paper_cardboard": "cardboard",
    "metal": "metal",
    "glass": "glass",
}
LEVEL0_QUERIES = {
    "waste": "trash",
}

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


def run_zero_shot(model, processor, images: list, classes: list, queries: dict) -> list:
    detections = []
    for idx, img in enumerate(images):
        pil_img = Image.open(img.image_path).convert("RGB")
        for cat_idx, cat in enumerate(classes):
            text = TASK + queries[cat]
            inputs = processor(text=text, images=pil_img, return_tensors="pt").to(DEVICE, torch.float16)
            with torch.no_grad():
                gen = model.generate(
                    input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                    max_new_tokens=256, num_beams=3, do_sample=False,
                )
            gen_text = processor.batch_decode(gen, skip_special_tokens=False)[0]
            parsed = processor.post_process_generation(gen_text, task=TASK, image_size=pil_img.size)
            for box in parsed[TASK]["bboxes"]:
                x1, y1, x2, y2 = box
                detections.append({
                    "image_id": idx, "category_id": cat_idx + 1,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": 1.0,
                })
    return detections


def evaluate_dataset(dataset: str, level: str):
    if already_done(dataset, level):
        print(f"[{dataset}/{level}] already done, skipping")
        return

    queries = LEVEL1_QUERIES if level == "level1" else LEVEL0_QUERIES
    classes = list(queries.keys())

    module = MODULES[dataset]
    test_images = subsample_for_vlm(module.load_split("test"))

    run_name = f"s4_{dataset}_{level}_florence2"
    print(f"\n{'=' * 60}\n[{run_name}] zero-shot evaluating ({len(test_images)} images x {len(classes)} categories)\n{'=' * 60}")

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, torch_dtype=torch.float16).to(DEVICE)
    model.eval()

    gt = build_coco_gt(test_images, classes, level)
    detections = run_zero_shot(model, processor, test_images, classes, queries)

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
