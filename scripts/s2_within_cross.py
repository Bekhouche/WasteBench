"""S2 means split into within-domain (conveyor to conveyor) and cross-domain pairs.

The three conveyor datasets (SortWaste, ZeroWaste-f, WaRP-D) form the only
domain with more than one dataset, so within-domain pairs are the six ordered
conveyor pairs; every other off-diagonal pair is cross-domain. YOLO26-s gets
95% intervals from the paired bootstrap replicates of bootstrap_ci.py.
"""

import csv
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CONVEYOR = {"sortwaste", "zerowaste", "warp"}


def load(path, ckpt=None):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["train_dataset"] == r["test_dataset"]:
                continue
            if ckpt and r.get("checkpoint") != ckpt:
                continue
            out[(r["level"], r["train_dataset"], r["test_dataset"])] = float(r["map50"])
    return out


def kind(a, b):
    return "within" if a in CONVEYOR and b in CONVEYOR else "cross"


models = {
    "yolo26s": load(RES / "s2_cross_domain.csv"),
    "fasterrcnn": load(RES / "s2_cross_domain_fasterrcnn.csv"),
    "rfdetr_total": load(RES / "s2_cross_domain_rfdetr.csv", "checkpoint_best_total.pth"),
    "rfdetr_ema": load(RES / "s2_cross_domain_rfdetr.csv", "checkpoint_best_ema.pth"),
}
for name, d in models.items():
    groups = defaultdict(list)
    for (lvl, a, b), v in d.items():
        groups[(lvl, "all")].append(v)
        groups[(lvl, kind(a, b))].append(v)
    print(name, {f"{k[0]}/{k[1]}": (round(np.mean(v), 3), len(v)) for k, v in sorted(groups.items())})

# YOLO26-s intervals from the paired replicates.
d = pickle.load(open(RES / "bootstrap" / "replicates.pkl", "rb"))
reps = d["reps"]
for lvl in ("level1", "level0"):
    tags = [t for t in reps[0] if t.startswith("s2_") and t.endswith(lvl)]
    w = [t for t in tags if kind(*t[3:-len(lvl) - 1].split("_on_")) == "within"]
    c = [t for t in tags if t not in w]
    mw = np.array([np.mean([r[t][0] for t in w]) for r in reps])
    mc = np.array([np.mean([r[t][0] for t in c]) for r in reps])
    pct = lambda x: f"[{np.percentile(x, 2.5):.3f}, {np.percentile(x, 97.5):.3f}]"
    print(lvl, f"within n={len(w)} {pct(mw)}  cross n={len(c)} {pct(mc)}  within-cross {pct(mw - mc)}  P(within>cross)={np.mean(mw > mc):.3f}")
