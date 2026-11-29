#!/usr/bin/env python3
"""Phase 9 (failure analysis), prediction step: run the best S1 Level 0
checkpoint for a dataset (per Table tab:s1-comparison) over its own exported
test images, dumping raw detections to JSON. Deliberately reads only the
yolo_exports/ directory (images + nothing else needed at this step), not the
wastebench package, so this runs the same way under any of the three model
environments without import conflicts (same pattern as
train_rfdetr_batch.py).

Usage (interpreter must match the model family):
    python3 s9_predict.py yolo26s iwhr_floater runs/detect/runs/iwhr_floater_yolo26s_level0/weights/best.pt
    python3 s9_predict.py fasterrcnn taco runs/taco_fasterrcnn_level0/best.pt
    envs/rfdetr/bin/python3 s9_predict.py rfdetr sortwaste runs/sortwaste_rfdetr_level0/checkpoint_best_ema.pth
"""

import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results" / "s9_predictions"
CONF_THRESHOLD = 0.25


def predict_yolo26s(dataset: str, weights: str):
    from ultralytics import YOLO

    model = YOLO(weights)
    img_dir = ROOT / "yolo_exports" / dataset / "level0" / "images" / "test"
    out = {}
    for img_path in sorted(img_dir.iterdir()):
        result = model.predict(str(img_path), device=0, conf=CONF_THRESHOLD, verbose=False)[0]
        w, h = result.orig_shape[1], result.orig_shape[0]
        boxes = []
        if result.boxes is not None:
            for xyxy, conf in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
                boxes.append(xyxy + [conf])
        out[img_path.name] = {"width": w, "height": h, "boxes": boxes}
    return out


def predict_fasterrcnn(dataset: str, weights: str):
    import torch
    import torchvision.transforms.functional as TF
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

    model = fasterrcnn_resnet50_fpn_v2(weights=None, num_classes=2)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval().to("cuda")

    img_dir = ROOT / "yolo_exports" / dataset / "level0" / "images" / "test"
    out = {}
    with torch.no_grad():
        for img_path in sorted(img_dir.iterdir()):
            pil_img = Image.open(img_path).convert("RGB")
            t = TF.to_tensor(pil_img).to("cuda")
            pred = model([t])[0]
            boxes = []
            for box, score in zip(pred["boxes"].cpu().tolist(), pred["scores"].cpu().tolist()):
                if score >= CONF_THRESHOLD:
                    boxes.append(box + [score])
            out[img_path.name] = {"width": pil_img.width, "height": pil_img.height, "boxes": boxes}
    return out


def predict_rfdetr(dataset: str, weights: str):
    from rfdetr import RFDETRSmall

    model = RFDETRSmall(pretrain_weights=weights, trust_checkpoint=True)
    img_dir = ROOT / "yolo_exports" / dataset / "level0" / "images" / "test"
    out = {}
    for img_path in sorted(img_dir.iterdir()):
        pil_img = Image.open(img_path).convert("RGB")
        detections = model.predict(pil_img, threshold=CONF_THRESHOLD)
        boxes = []
        for xyxy, conf in zip(detections.xyxy.tolist(), detections.confidence.tolist()):
            boxes.append(list(xyxy) + [float(conf)])
        out[img_path.name] = {"width": pil_img.width, "height": pil_img.height, "boxes": boxes}
    return out


DISPATCH = {
    "yolo26s": predict_yolo26s,
    "fasterrcnn": predict_fasterrcnn,
    "rfdetr": predict_rfdetr,
}


if __name__ == "__main__":
    model_name, dataset, weights = sys.argv[1], sys.argv[2], sys.argv[3]
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PRED_DIR / f"{dataset}.json"
    print(f"[{dataset}] predicting with {model_name} ({weights})")
    predictions = DISPATCH[model_name](dataset, weights)
    out_path.write_text(json.dumps(predictions))
    n_boxes = sum(len(v["boxes"]) for v in predictions.values())
    print(f"[{dataset}] {len(predictions)} images, {n_boxes} detections >= {CONF_THRESHOLD} -> {out_path}")
