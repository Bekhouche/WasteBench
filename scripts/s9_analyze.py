#!/usr/bin/env python3
"""Phase 9 (failure analysis), analysis step: for each dataset's best S1
Level 0 model (predictions already dumped by s9_predict.py), match ground
truth boxes (read directly from the exported YOLO label files, normalized
xc/yc/w/h converted to absolute using the width/height s9_predict.py already
recorded) to predictions by greedy IoU, threshold 0.5, highest-confidence
prediction first - the standard COCO-style matching rule. Each ground-truth
box is then "detected" (matched) or a false negative ("missed").

Writes:
  - results/s9_box_records.csv: one row per ground-truth box (dataset,
    image, relative_size, n_boxes_in_image, detected) - the raw material
    for any binning.
  - results/s9_failure_analysis.csv: recall by per-dataset relative-size
    tercile and by per-dataset object-density tercile, plus an overall
    recall per dataset as a sanity check against Table tab:s1-level0.

Usage:
    python3 s9_analyze.py sortwaste zerowaste warp taco uavvaste iwhr_floater
"""

import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results" / "s9_predictions"
BOX_RECORDS_CSV = ROOT / "results" / "s9_box_records.csv"
SUMMARY_CSV = ROOT / "results" / "s9_failure_analysis.csv"
IOU_THRESHOLD = 0.5

MODEL_BY_DATASET = {
    "sortwaste": "rfdetr-small", "zerowaste": "rfdetr-small", "warp": "rfdetr-small",
    "uavvaste": "rfdetr-small", "taco": "rfdetr-small", "iwhr_floater": "yolo26s",
}


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_gt_boxes(dataset: str, filename: str, width: int, height: int) -> list:
    stem = filename.rsplit(".", 1)[0]
    label_path = ROOT / "yolo_exports" / dataset / "level0" / "labels" / "test" / f"{stem}.txt"
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        _, xc, yc, w, h = (float(v) for v in line.split())
        bw, bh = w * width, h * height
        if bw <= 0 or bh <= 0:
            continue
        x1 = xc * width - bw / 2
        y1 = yc * height - bh / 2
        boxes.append([x1, y1, x1 + bw, y1 + bh])
    return boxes


def match_image(gt_boxes: list, pred_boxes: list) -> list:
    """Returns a list of bool, one per gt_boxes entry: True if matched."""
    preds_sorted = sorted(pred_boxes, key=lambda p: -p[4])
    matched_gt = [False] * len(gt_boxes)
    used_pred = [False] * len(preds_sorted)
    for pi, pred in enumerate(preds_sorted):
        best_iou, best_gi = IOU_THRESHOLD, -1
        for gi, gt in enumerate(gt_boxes):
            if matched_gt[gi]:
                continue
            i = iou(pred[:4], gt)
            if i >= best_iou:
                best_iou, best_gi = i, gi
        if best_gi >= 0:
            matched_gt[best_gi] = True
            used_pred[pi] = True
    return matched_gt


def analyze_dataset(dataset: str, writer):
    pred_path = PRED_DIR / f"{dataset}.json"
    if not pred_path.exists():
        raise FileNotFoundError(f"no predictions for {dataset}: run s9_predict.py first")
    predictions = json.loads(pred_path.read_text())

    n_total, n_detected = 0, 0
    for filename, data in predictions.items():
        width, height = data["width"], data["height"]
        gt_boxes = load_gt_boxes(dataset, filename, width, height)
        if not gt_boxes:
            continue
        matched = match_image(gt_boxes, data["boxes"])
        n_boxes_in_image = len(gt_boxes)
        for box, is_detected in zip(gt_boxes, matched):
            x1, y1, x2, y2 = box
            relative_size = ((x2 - x1) * (y2 - y1)) / (width * height)
            writer.writerow({
                "dataset": dataset, "image": filename,
                "relative_size": round(relative_size, 6),
                "n_boxes_in_image": n_boxes_in_image,
                "detected": int(is_detected),
            })
            n_total += 1
            n_detected += int(is_detected)

    overall_recall = n_detected / n_total if n_total else float("nan")
    print(f"[{dataset}] {n_total} GT boxes, overall recall@IoU{IOU_THRESHOLD},conf0.25 = {overall_recall:.3f}")


def summarize():
    import csv as _csv
    rows = list(_csv.DictReader(open(BOX_RECORDS_CSV)))
    datasets = sorted(set(r["dataset"] for r in rows))

    summary_rows = []
    for dataset in datasets:
        drows = [r for r in rows if r["dataset"] == dataset]
        n = len(drows)
        overall_recall = sum(int(r["detected"]) for r in drows) / n
        summary_rows.append({"dataset": dataset, "bin_type": "overall", "bin": "all",
                              "recall": round(overall_recall, 3), "n_boxes": n})

        for bin_type, key in [("size", "relative_size"), ("density", "n_boxes_in_image")]:
            vals = sorted(float(r[key]) for r in drows)
            t1, t2 = vals[len(vals) // 3], vals[2 * len(vals) // 3]

            def bin_of(v):
                return "low" if v <= t1 else ("mid" if v <= t2 else "high")

            for bin_name in ["low", "mid", "high"]:
                binned = [r for r in drows if bin_of(float(r[key])) == bin_name]
                if not binned:
                    continue
                recall = sum(int(r["detected"]) for r in binned) / len(binned)
                summary_rows.append({
                    "dataset": dataset, "bin_type": bin_type, "bin": bin_name,
                    "recall": round(recall, 3), "n_boxes": len(binned),
                })

    with open(SUMMARY_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "bin_type", "bin", "recall", "n_boxes"])
        w.writeheader()
        w.writerows(summary_rows)
    print(f"wrote {len(summary_rows)} summary rows -> {SUMMARY_CSV}")


if __name__ == "__main__":
    datasets = sys.argv[1:]
    BOX_RECORDS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(BOX_RECORDS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "image", "relative_size", "n_boxes_in_image", "detected"])
        writer.writeheader()
        for dataset in datasets:
            analyze_dataset(dataset, writer)
    summarize()
