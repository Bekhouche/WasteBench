#!/usr/bin/env python3
"""Phase 9 (failure analysis), qualitative gallery: pick one easy (mostly
detected) and one hard (mostly missed) real test image for TACO (the
dataset with the largest small-vs-large recall gap) and for WaRP-D (the one
dataset where the density-recall relationship runs the opposite direction
from every other dataset), draw ground truth (green) and missed ground
truth (red) boxes, and save real PNGs to paper/figures/ for the paper.
"""

import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
PRED_DIR = ROOT / "results" / "s9_predictions"
IOU_THRESHOLD = 0.5

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s9_analyze import iou, load_gt_boxes, match_image  # noqa: E402


def draw_example(dataset: str, filename: str, out_name: str, label: str):
    data = json.loads((PRED_DIR / f"{dataset}.json").read_text())[filename]
    width, height = data["width"], data["height"]
    gt_boxes = load_gt_boxes(dataset, filename, width, height)
    matched = match_image(gt_boxes, data["boxes"])

    img_path = ROOT / "yolo_exports" / dataset / "level0" / "images" / "test" / filename
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    for box, is_detected in zip(gt_boxes, matched):
        color = (0, 200, 0) if is_detected else (230, 0, 0)
        width_px = 3 if img.width < 1200 else 6
        draw.rectangle(box, outline=color, width=width_px)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / out_name
    img.save(out_path)
    n_detected = sum(matched)
    print(f"[{label}] {dataset}/{filename}: {n_detected}/{len(gt_boxes)} detected -> {out_path}")


def pick_example(dataset: str, want_high_recall: bool, size_filter=None, density_filter=None):
    predictions = json.loads((PRED_DIR / f"{dataset}.json").read_text())
    best = None
    for filename, data in predictions.items():
        width, height = data["width"], data["height"]
        gt_boxes = load_gt_boxes(dataset, filename, width, height)
        if len(gt_boxes) < 2:
            continue
        rel_sizes = [((b[2] - b[0]) * (b[3] - b[1])) / (width * height) for b in gt_boxes]
        avg_size = sum(rel_sizes) / len(rel_sizes)
        if size_filter == "small" and avg_size > 0.02:
            continue
        if size_filter == "large" and avg_size < 0.05:
            continue
        if density_filter == "low" and len(gt_boxes) > 4:
            continue
        if density_filter == "high" and len(gt_boxes) < 6:
            continue
        matched = match_image(gt_boxes, data["boxes"])
        recall = sum(matched) / len(matched)
        score = recall if want_high_recall else -recall
        if best is None or score > best[0]:
            best = (score, filename)
    return best[1] if best else None


if __name__ == "__main__":
    # TACO: small-object example (likely missed) vs large-object example (likely detected)
    hard = pick_example("taco", want_high_recall=False, size_filter="small")
    easy = pick_example("taco", want_high_recall=True, size_filter="large")
    if hard:
        draw_example("taco", hard, "taco_hard_small_objects.png", "TACO hard (small objects)")
    if easy:
        draw_example("taco", easy, "taco_easy_large_objects.png", "TACO easy (large objects)")

    # WaRP-D: low-density example (the anomaly's weak side) vs high-density (its strong side)
    sparse = pick_example("warp", want_high_recall=False, density_filter="low")
    dense = pick_example("warp", want_high_recall=True, density_filter="high")
    if sparse:
        draw_example("warp", sparse, "warp_sparse_low_recall.png", "WaRP-D sparse (low recall)")
    if dense:
        draw_example("warp", dense, "warp_dense_high_recall.png", "WaRP-D dense (high recall)")
