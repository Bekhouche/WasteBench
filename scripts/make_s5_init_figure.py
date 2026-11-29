#!/usr/bin/env python3
"""S5 figure by starting point: mean mAP@0.5 as a percentage of the YOLO26-s
S1 in-domain result, against k, one line per starting checkpoint (S3,
COCO, YOLOE), one panel per taxonomy level. Reads results/s5_selected.csv
(learning rate selected per cell on validation), results/s3_leave_one_out.csv
for the S3 start at k=0 and results/s1_in_domain.csv for the reference.
The COCO start has no k=0 point: its detection head is new.

Usage (main environment):
    python3 make_s5_init_figure.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures" / "s5_starting_points.png"
FIG.parent.mkdir(parents=True, exist_ok=True)
LEVELS = {
    "level1": ["sortwaste", "zerowaste", "warp", "taco"],
    "level0": ["sortwaste", "zerowaste", "warp", "taco", "uavvaste", "iwhr_floater"],
}
STARTS = {"s3": ("YOLO26-s from S3", "#1b9e77"), "coco": ("YOLO26-s from COCO", "#7570b3"),
          "yoloe": ("YOLOE (open-vocabulary)", "#d95f02")}


def load(name):
    with open(ROOT / "results" / name) as f:
        return list(csv.DictReader(f))


s1 = {(r["dataset"], r["level"]): float(r["map50"]) for r in load("s1_in_domain.csv") if r["model"] == "yolo26s"}
s3 = {(r["held_out_dataset"], r["level"]): float(r["map50"]) for r in load("s3_leave_one_out.csv") if r["model"] == "yolo26s"}
sel = defaultdict(dict)
for r in load("s5_selected.csv"):
    sel[(r["init"], r["level"])][(r["dataset"], int(r["k"]))] = float(r["map50"])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (level, datasets) in zip(axes, LEVELS.items()):
    for start, (label, color) in STARTS.items():
        ks = [0, 10, 50, 100] if start != "coco" else [10, 50, 100]
        ys = []
        for k in ks:
            if start == "s3" and k == 0:
                vals = [s3[(d, level)] for d in datasets]
            else:
                vals = [sel[(start, level)][(d, k)] for d in datasets]
            ys.append(100 * sum(v / s1[(d, level)] for v, d in zip(vals, datasets)) / len(datasets))
        ax.plot(ks, ys, marker="o", color=color, label=label, linewidth=2)
    ax.axhline(100, color="#888", linestyle=":", linewidth=1)
    ax.set_title("Level 1 (material)" if level == "level1" else "Level 0 (waste vs. background)")
    ax.set_xlabel("$k$ (labeled images from the target dataset)")
    ax.set_xticks([0, 10, 50, 100])
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Mean mAP@0.5, % of S1 in-domain")
axes[1].legend(loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(FIG, dpi=200, bbox_inches="tight")
print(f"wrote {FIG}")
