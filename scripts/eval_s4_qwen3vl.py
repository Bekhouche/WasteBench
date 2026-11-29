#!/usr/bin/env python3
"""S4 zero-shot evaluation: Qwen3-VL (transformers, native support), no
training or fine-tuning, on all six WasteBench test sets at both taxonomy
levels. Run in envs/s4 (Qwen3-VL is natively supported there; no remote
code, unlike Florence-2).

Unlike Florence-2's <OPEN_VOCABULARY_DETECTION> task (always emits at least
one box per query, confirmed with nonsense queries - see
eval_s4_florence2.py's docstring), Qwen3-VL correctly returns an empty list
for absent objects ("unicorn", "spaceship" on a conveyor-belt image both
returned []), confirmed directly before writing this script. One chat-style
query per category per image, asking for a JSON list of {bbox_2d, label}.
Qwen3-VL's bbox_2d coordinates are normalized to a 0-1000 range regardless
of native image size (confirmed empirically: a 1920x1080 image's boxes
never exceeded ~1000), converted to pixel space before scoring. generate()
gives no comparable per-box confidence, so every box is scored at 1.0, as
with Florence-2.

Usage (run with envs/s4/bin/python3, from the repository root):
    python3 scripts/eval_s4_qwen3vl.py level1 sortwaste zerowaste warp taco
    python3 scripts/eval_s4_qwen3vl.py level0 sortwaste zerowaste warp taco uavvaste iwhr_floater
"""

import json
import re
import sys
from pathlib import Path

import torch
from PIL import Image
from pycocotools.cocoeval import COCOeval
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_s4_groundingdino import MODULES, append_csv, build_coco_gt, subsample_for_vlm
from wastebench.datasets import iwhr_floater, sortwaste, taco, uavvaste, warp, zerowaste  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s4_zeroshot.csv"
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
MODEL_NAME = "qwen3vl-2b-zs"

# One representative natural-language phrase per category, consistent with
# the other S4 scripts' concrete-noun design (see eval_s4_yoloe_prompt2.py).
LEVEL1_QUERIES = {
    "plastic": "plastic",
    "paper_cardboard": "cardboard",
    "metal": "metal",
    "glass": "glass",
}
LEVEL0_QUERIES = {
    "waste": "trash or litter",
}

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
PROMPT_TEMPLATE = (
    'Detect all instances of "{query}" in the image. If none are present, '
    "output an empty JSON list []. Otherwise output a JSON list of objects, "
    "each with a bbox_2d field [x1,y1,x2,y2] and a label field."
)


def already_done(dataset: str, level: str) -> bool:
    if not RESULTS_CSV.exists():
        return False
    import csv
    with open(RESULTS_CSV) as f:
        for row in csv.DictReader(f):
            if row["dataset"] == dataset and row["level"] == level and row["model"] == MODEL_NAME:
                return True
    return False


def parse_boxes(text: str) -> list:
    """Qwen3-VL wraps its JSON in ```json ... ``` fences more often than
    not; strip them, then fall back to a regex scan for individual
    {"bbox_2d": [...], ...} objects if json.loads fails on the whole
    response (a generation can be truncated or contain trailing prose)."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
    except (json.JSONDecodeError, ValueError):
        pass

    boxes = []
    for match in re.finditer(r'"bbox_2d"\s*:\s*\[([^\]]+)\]', cleaned):
        try:
            coords = [float(x) for x in match.group(1).split(",")]
            if len(coords) == 4:
                boxes.append({"bbox_2d": coords})
        except ValueError:
            continue
    return boxes


def run_zero_shot(model, processor, images: list, classes: list, queries: dict) -> list:
    detections = []
    for idx, img in enumerate(images):
        pil_img = Image.open(img.image_path).convert("RGB")
        width, height = pil_img.size
        for cat_idx, cat in enumerate(classes):
            prompt = PROMPT_TEMPLATE.format(query=queries[cat])
            messages = [{
                "role": "user",
                "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": prompt}],
            }]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[pil_img], return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=400, do_sample=False)
            out_text = processor.batch_decode(
                gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )[0]
            for box in parse_boxes(out_text):
                x1n, y1n, x2n, y2n = box["bbox_2d"]
                x1, y1 = x1n / 1000 * width, y1n / 1000 * height
                x2, y2 = x2n / 1000 * width, y2n / 1000 * height
                if x2 <= x1 or y2 <= y1:
                    continue
                detections.append({
                    "image_id": idx, "category_id": cat_idx + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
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

    run_name = f"s4_{dataset}_{level}_qwen3vl"
    print(f"\n{'=' * 60}\n[{run_name}] zero-shot evaluating ({len(test_images)} images x {len(classes)} categories)\n{'=' * 60}")

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(DEVICE)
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
