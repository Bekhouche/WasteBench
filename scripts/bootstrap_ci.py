"""Bootstrap confidence intervals for the YOLO26-s S1, S2 and S3 results.

Two stages:

  collect  re-runs the Ultralytics validator on every S1, S2 and S3 test
           evaluation with the same checkpoints and data files as the paper,
           and keeps the per-image match statistics (tp, conf, pred_cls,
           target_cls) that the validator normally discards after computing
           mAP. Point estimates are checked against the paper's CSV files.

  boot     resamples test images with replacement and recomputes mAP with
           the validator's own ap_per_class, so every replicate uses exactly
           the metric reported in the paper. Each replicate draws one image
           sample per test dataset and level and applies it to every model
           evaluated on that test set, which keeps the replicates paired
           across S1, S2 and S3 (needed for ratios such as "kept").

Usage:
  python bootstrap_ci.py collect
  python bootstrap_ci.py boot [B]
"""

import csv
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "bootstrap"
STATS = OUT / "per_image_stats"

LEVEL1 = ["sortwaste", "zerowaste", "warp", "taco"]
LEVEL0 = ["sortwaste", "zerowaste", "warp", "taco", "uavvaste", "iwhr_floater"]


def s1_run(dataset, level):
    # Same exception as train_s2_cross_domain.py: the first SortWaste level1
    # run predates the level suffix.
    if dataset == "sortwaste" and level == "level1":
        return "sortwaste_yolo26s"
    return f"{dataset}_yolo26s_{level}"


def evaluations():
    """(tag, setting, train, test, level, weights, data_yaml) for every evaluation."""
    runs = ROOT / "runs" / "detect" / "runs"
    out = []
    for level, names in (("level1", LEVEL1), ("level0", LEVEL0)):
        for train in names:
            w = runs / s1_run(train, level) / "weights" / "best.pt"
            for test in names:
                setting = "s1" if train == test else "s2"
                y = ROOT / "yolo_exports" / test / level / "data.yaml"
                out.append((f"{setting}_{train}_on_{test}_{level}", setting, train, test, level, w, y))
        for held in names:
            w = runs / f"s3_loo_{held}_{level}" / "weights" / "best.pt"
            y = ROOT / "yolo_exports_s3" / level / f"loo_{held}" / "data.yaml"
            out.append((f"s3_{held}_{level}", "s3", "pool", held, level, w, y))
    return out


def reported():
    """Paper values of mAP@0.5 and mAP@[0.5:0.95], keyed by evaluation tag."""
    res = ROOT / "results"
    vals = {}
    with open(res / "s1_in_domain.csv") as f:
        for r in csv.DictReader(f):
            if r["model"] == "yolo26s":
                vals[f"s1_{r['dataset']}_on_{r['dataset']}_{r['level']}"] = (float(r["map50"]), float(r["map50_95"]))
    with open(res / "s2_cross_domain.csv") as f:
        for r in csv.DictReader(f):
            vals[f"s2_{r['train_dataset']}_on_{r['test_dataset']}_{r['level']}"] = (float(r["map50"]), float(r["map50_95"]))
    with open(res / "s3_leave_one_out.csv") as f:
        for r in csv.DictReader(f):
            if r["model"] == "yolo26s":
                vals[f"s3_{r['held_out_dataset']}_{r['level']}"] = (float(r["map50"]), float(r["map50_95"]))
    return vals


def collect():
    from ultralytics import YOLO
    from ultralytics.utils import metrics as um

    captured = []
    original = um.DetMetrics.update_stats

    def capture(self, stat):
        captured.append({k: stat[k] for k in ("tp", "conf", "pred_cls", "target_cls", "im_name")})
        original(self, stat)

    um.DetMetrics.update_stats = capture
    STATS.mkdir(parents=True, exist_ok=True)
    paper = reported()
    check = []
    for tag, setting, train, test, level, w, y in evaluations():
        target = STATS / f"{tag}.pkl"
        if target.exists():
            print(f"[{tag}] already collected")
            continue
        captured.clear()
        # workers=0 for the same reason as train_s2_cross_domain.py (fork after CUDA init hang).
        m = YOLO(str(w)).val(data=str(y), split="test", device=0, workers=0, plots=False,
                             verbose=False, project=str(OUT / "val_runs"), name=tag, exist_ok=True)
        with open(target, "wb") as f:
            pickle.dump(list(captured), f)
        ours = (round(float(m.box.map50), 3), round(float(m.box.map), 3))
        ref = paper.get(tag)
        check.append((tag, ours, ref))
        print(f"[{tag}] mAP50={ours[0]} mAP50-95={ours[1]} paper={ref}")
    with open(OUT / "collect_check.csv", "a", newline="") as f:
        wr = csv.writer(f)
        for tag, ours, ref in check:
            wr.writerow([tag, ours[0], ours[1], ref[0] if ref else "", ref[1] if ref else ""])


def load_all():
    data = {}
    for tag, setting, train, test, level, w, y in evaluations():
        with open(STATS / f"{tag}.pkl", "rb") as f:
            imgs = pickle.load(f)
        data[tag] = {d["im_name"]: d for d in imgs}
    return data


def map_of(images):
    from ultralytics.utils.metrics import ap_per_class
    tp = np.concatenate([d["tp"] for d in images], 0)
    conf = np.concatenate([d["conf"] for d in images], 0)
    pcls = np.concatenate([d["pred_cls"] for d in images], 0)
    tcls = np.concatenate([d["target_cls"] for d in images], 0)
    if len(tcls) == 0:
        return np.nan, np.nan
    if len(conf) == 0:
        return 0.0, 0.0
    ap = ap_per_class(tp, conf, pcls, tcls)[5]
    return float(ap[:, 0].mean()), float(ap.mean())


_DATA = None
_NAMES = None


def _init(data, names):
    global _DATA, _NAMES
    _DATA, _NAMES = data, names


def _replicate(b):
    """One bootstrap replicate: mAP50 and mAP50-95 for every evaluation."""
    rng = np.random.default_rng(b)
    samples = {k: rng.choice(v, size=len(v), replace=True) for k, v in sorted(_NAMES.items())}
    out = {}
    for tag, setting, train, test, level, w, y in evaluations():
        imgs = _DATA[tag]
        out[tag] = map_of([imgs[n] for n in samples[(test, level)] if n in imgs])
    return out


def boot(B):
    data = load_all()
    # Canonical image list per test set: the S1 evaluation on that test set.
    names = {}
    for tag, setting, train, test, level, w, y in evaluations():
        if setting == "s1":
            names[(test, level)] = sorted(data[tag])
    point = {tag: map_of(list(data[tag].values())) for tag in data}
    with Pool(16, initializer=_init, initargs=(data, names)) as pool:
        reps = pool.map(_replicate, range(B), chunksize=4)
    with open(OUT / "replicates.pkl", "wb") as f:
        pickle.dump({"point": point, "reps": reps, "B": B}, f)

    rows = []
    for tag, setting, train, test, level, w, y in evaluations():
        a50 = np.array([r[tag][0] for r in reps])
        a95 = np.array([r[tag][1] for r in reps])
        rows.append([tag, setting, train, test, level, round(point[tag][0], 3),
                     round(np.nanpercentile(a50, 2.5), 3), round(np.nanpercentile(a50, 97.5), 3), round(np.nanstd(a50), 3),
                     round(point[tag][1], 3),
                     round(np.nanpercentile(a95, 2.5), 3), round(np.nanpercentile(a95, 97.5), 3), round(np.nanstd(a95), 3)])
    with open(OUT / "yolo26s_ci.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["tag", "setting", "train", "test", "level", "map50", "map50_lo", "map50_hi", "map50_std",
                     "map50_95", "map50_95_lo", "map50_95_hi", "map50_95_std"])
        wr.writerows(rows)
    print(f"wrote {OUT / 'yolo26s_ci.csv'} ({B} replicates)")


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    else:
        boot(int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
