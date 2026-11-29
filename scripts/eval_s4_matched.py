#!/usr/bin/env python3
"""S4 on a matched sample: every zero-shot model, detector-style or VLM, on
the same fixed 100-image test sample per dataset (subsample_for_vlm), so the
two groups can be compared on the same images. Adds precision, recall and F1
at IoU 0.5 next to mAP: the VLMs return no confidence score (every box gets
1.0), so mAP has no ranking to integrate over for them, while P/R/F1 at one
operating point is defined for both groups. Detector-style models are read at
a confidence threshold of 0.25, the threshold of the failure analysis; the
VLMs keep every box they return.

Reuses each S4 script's model loading and inference unchanged; only the test
images (subsampled), the output CSV and the captured detections differ.
Writes results/s4_matched.csv and results/s4_matched_predictions/*.json;
results/s4_zeroshot.csv is not touched.

Run each model with the interpreter its S4 script uses:
    envs/s4/bin/python3 scripts/eval_s4_matched.py owlv2 level0 sortwaste ...
    envs/florence2/bin/python3 scripts/eval_s4_matched.py florence2 level0 ...
    python scripts/eval_s4_matched.py yoloe level0 ...
"""

import csv
import importlib
import json
import random
import sys
from pathlib import Path

from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "s4_matched.csv"
PRED_DIR = ROOT / "results" / "s4_matched_predictions"
IOU = 0.5
SCORE_THRESHOLD = 0.25
VLM_SUBSAMPLE_N = 100
VLM_SUBSAMPLE_SEED = 42

SCRIPTS = {
    "yoloe": "eval_s4_yoloe_prompt2", "groundingdino": "eval_s4_groundingdino",
    "owlv2": "eval_s4_owlv2", "florence2": "eval_s4_florence2", "qwen3vl": "eval_s4_qwen3vl",
}
VLMS = ("florence2", "qwen3vl")


def subsample(images: list) -> list:
    """Same fixed sample as subsample_for_vlm in eval_s4_groundingdino.py
    (copied, since that module's transformers imports fail in the main environment)."""
    if len(images) <= VLM_SUBSAMPLE_N:
        return images
    return random.Random(VLM_SUBSAMPLE_SEED).sample(images, VLM_SUBSAMPLE_N)


class SubsampledDataset:
    """Dataset module whose test split is the fixed VLM sample."""

    def __init__(self, module, subsample):
        self._module, self._subsample = module, subsample

    def load_split(self, split):
        images = self._module.load_split(split)
        return self._subsample(images) if split == "test" else images

    def load_all(self):
        splits = self._module.load_all()
        splits["test"] = self._subsample(splits["test"])
        return splits

    def __getattr__(self, name):
        return getattr(self._module, name)


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def prf(gt, detections, threshold):
    """Greedy one-to-one matching per image and category, highest score first."""
    dets = [d for d in detections if d["score"] >= threshold]
    tp = 0
    for img_id in gt.getImgIds():
        for cat_id in gt.getCatIds():
            gts = [a["bbox"] for a in gt.loadAnns(gt.getAnnIds(imgIds=img_id, catIds=cat_id))]
            cand = sorted((d for d in dets if d["image_id"] == img_id and d["category_id"] == cat_id),
                          key=lambda d: -d["score"])
            used = set()
            for d in cand:
                best, best_j = IOU, None
                for j, g in enumerate(gts):
                    if j not in used and iou(d["bbox"], g) >= best:
                        best, best_j = iou(d["bbox"], g), j
                if best_j is not None:
                    used.add(best_j)
                    tp += 1
    n_gt, n_det = len(gt.getAnnIds()), len(dets)
    p = tp / n_det if n_det else 0.0
    r = tp / n_gt if n_gt else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def run(model_key: str, level: str, dataset: str):
    mod = importlib.import_module(SCRIPTS[model_key])
    mod.MODULES = {k: SubsampledDataset(v, subsample) for k, v in mod.MODULES.items()}
    mod.RESULTS_CSV = ROOT / "results" / "s4_matched_scratch.csv"
    mod.already_done = lambda *a, **k: False

    captured = {}
    original_gt, original_run = mod.build_coco_gt, mod.run_zero_shot

    def build_coco_gt(*a, **k):
        captured["gt"] = original_gt(*a, **k)
        return captured["gt"]

    def run_zero_shot(*a, **k):
        captured["detections"] = original_run(*a, **k)
        return captured["detections"]

    mod.build_coco_gt, mod.run_zero_shot = build_coco_gt, run_zero_shot
    mod.evaluate_dataset(dataset, level)

    gt, detections = captured["gt"], captured.get("detections") or []
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    (PRED_DIR / f"{model_key}_{dataset}_{level}.json").write_text(json.dumps(detections))

    map50 = 0.0
    if detections:
        ev = COCOeval(gt, gt.loadRes(detections), iouType="bbox")
        ev.evaluate(); ev.accumulate(); ev.summarize()
        map50 = float(ev.stats[1])
    threshold = 0.0 if model_key in VLMS else SCORE_THRESHOLD
    p, r, f1 = prf(gt, detections, threshold)

    row = {"model": model_key, "level": level, "dataset": dataset, "n_images": len(gt.getImgIds()),
           "n_instances": len(gt.getAnnIds()), "score_threshold": threshold,
           "map50": round(map50, 3), "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}
    exists = RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)
    print(f"[{model_key}/{dataset}/{level}] mAP50={row['map50']} P={row['precision']} R={row['recall']} F1={row['f1']}")


if __name__ == "__main__":
    model_key, level = sys.argv[1], sys.argv[2]
    for dataset in sys.argv[3:]:
        run(model_key, level, dataset)
