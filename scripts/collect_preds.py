#!/usr/bin/env python3
"""Per-image predictions of RF-DETR and Faster R-CNN for every S1, S2 and S3
evaluation, so that they can be bootstrapped with the same image resamples as
YOLO26-s (bootstrap_ci.py).

The checkpoints, test images and score settings are those of the paper:
RF-DETR uses checkpoint_best_total.pth (the one behind the S2 and S3 tables),
Faster R-CNN uses best.pt with torchvision's default score threshold and
detection limit. Images are read from yolo_exports (symlinks to the original
files), so image names match the YOLO26-s per-image statistics. Boxes are
saved in pixels (xyxy), with 0-based class ids and the image size.

Usage (RF-DETR needs its own environment):
    envs/rfdetr/bin/python scripts/collect_preds.py rfdetr
    python scripts/collect_preds.py fasterrcnn        # main environment
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "bootstrap" / "per_image_preds"
LEVEL1 = ["sortwaste", "zerowaste", "warp", "taco"]
LEVEL0 = ["sortwaste", "zerowaste", "warp", "taco", "uavvaste", "iwhr_floater"]
N_CLASSES = {"level0": 1, "level1": 5}


def evaluations(model):
    """(tag, weights, test, level) for every evaluation of this model."""
    out = []
    for level, names in (("level1", LEVEL1), ("level0", LEVEL0)):
        for train in names:
            for test in names:
                setting = "s1" if train == test else "s2"
                if model == "rfdetr":
                    w = ROOT / "runs" / f"{train}_rfdetr_{level}" / "checkpoint_best_total.pth"
                else:
                    w = ROOT / "runs" / f"{train}_fasterrcnn_{level}" / "best.pt"
                out.append((f"{setting}_{train}_on_{test}_{level}", w, test, level))
        if model == "fasterrcnn" and level == "level1":
            continue
        for held in names:
            if model == "rfdetr":
                w = ROOT / "runs" / f"s3_loo_{held}_rfdetr_{level}" / "checkpoint_best_total.pth"
            else:
                w = ROOT / "runs" / f"s3_loo_{held}_fasterrcnn_{level}" / "best.pt"
            out.append((f"s3_{held}_{level}", w, held, level))
    return out


def load(model, weights, level):
    if model == "rfdetr":
        from rfdetr import RFDETRSmall
        m = RFDETRSmall.from_checkpoint(str(weights), num_classes=N_CLASSES[level])

        def predict(img):
            d = m.predict(img, threshold=0.001)
            return d.xyxy, d.confidence, d.class_id
        return predict

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from torchvision.transforms.functional import to_tensor
    from train_fasterrcnn_batch import build_model
    m = build_model(N_CLASSES[level])
    m.load_state_dict(torch.load(weights, map_location="cuda"))
    m.eval()

    @torch.no_grad()
    def predict(img):
        o = m([to_tensor(img).cuda()])[0]
        # torchvision labels are 1-based (0 is background)
        return o["boxes"].cpu().numpy(), o["scores"].cpu().numpy(), o["labels"].cpu().numpy() - 1
    return predict


def main(model):
    out_dir = OUT / model
    out_dir.mkdir(parents=True, exist_ok=True)
    for tag, weights, test, level in evaluations(model):
        target = out_dir / f"{tag}.pkl"
        if target.exists():
            continue
        if not weights.exists():
            print(f"[{tag}] MISSING {weights}", flush=True)
            continue
        predict = load(model, weights, level)
        records = []
        for p in sorted((ROOT / "yolo_exports" / test / level / "images" / "test").iterdir()):
            img = Image.open(p).convert("RGB")
            boxes, scores, cls = predict(img)
            records.append({"im_name": p.name, "size": img.size,
                            "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                            "conf": np.asarray(scores, dtype=np.float32),
                            "cls": np.asarray(cls, dtype=np.int64)})
        with open(target, "wb") as f:
            pickle.dump(records, f)
        print(f"[{tag}] {len(records)} images", flush=True)
        del predict
        torch.cuda.empty_cache()
    print(f"{model} DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
