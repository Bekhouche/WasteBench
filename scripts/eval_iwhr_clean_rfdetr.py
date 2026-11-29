#!/usr/bin/env python3
"""RF-DETR half of check_iwhr_leakage.py: evaluates the S1 RF-DETR IWHR
checkpoint on the full and on the clean (leak-free) IWHR test split built by
check_iwhr_leakage.py, appending to results/iwhr_leakage_check.csv.

Must be run with the isolated venv's interpreter, after check_iwhr_leakage.py:
    envs/rfdetr/bin/python3 scripts/eval_iwhr_clean_rfdetr.py
"""

import csv
from pathlib import Path

from rfdetr import RFDETRSmall

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "iwhr_leakage_check.csv"
SPLITS = {
    "full": ROOT / "yolo_exports" / "iwhr_floater" / "level0",
    "clean": ROOT / "yolo_exports_iwhr_clean" / "level0",
}

if __name__ == "__main__":
    ckpt = ROOT / "runs" / "iwhr_floater_rfdetr_level0" / "checkpoint_best_total.pth"
    for name, dataset_dir in SPLITS.items():
        model = RFDETRSmall.from_checkpoint(str(ckpt), num_classes=1)
        metrics = model.evaluate(split="test", dataset_dir=str(dataset_dir), device="cuda")
        row = {"model": "rfdetr-small", "test_split": name,
               "n_images": len(list((dataset_dir / "images" / "test").iterdir())),
               "map50": round(metrics["test/mAP_50"], 3), "map50_95": round(metrics["test/mAP_50_95"], 3)}
        with open(RESULTS_CSV, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=list(row.keys())).writerow(row)
        print(row)
