#!/usr/bin/env python3
"""Paired bootstrap of RF-DETR and Faster R-CNN against YOLO26-s.

The per-image predictions of collect_preds.py are matched to the YOLO-format
ground truth with the Ultralytics matching rule (10 IoU thresholds, class
match) and scored with ap_per_class, exactly as the YOLO26-s statistics of
bootstrap_ci.py. Replicate b draws the same image resample per test set as
replicate b of bootstrap_ci.py (same seed, same canonical image order), so
differences between models are paired.

Usage: python boot_models.py [B]
Writes results/bootstrap/models_point.csv (point estimates under this common
evaluator, next to the paper values) and results/bootstrap/model_compare.txt.
"""

import csv
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_ci import LEVEL0, LEVEL1, OUT, STATS, evaluations, map_of  # noqa: E402
from ultralytics.utils.metrics import box_iou  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREDS = OUT / "per_image_preds"
IOUV = np.linspace(0.5, 0.95, 10)
CONVEYOR = {"sortwaste", "zerowaste", "warp"}


def gt_for(test, level, name, size):
    lbl = ROOT / "yolo_exports" / test / level / "labels" / "test" / (Path(name).stem + ".txt")
    rows = [l.split() for l in lbl.read_text().splitlines() if l.strip()] if lbl.exists() else []
    if not rows:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
    a = np.array(rows, dtype=np.float32)
    w, h = size
    xc, yc, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1), a[:, 0].astype(np.int64)


def match(pred_cls, true_cls, iou):
    """Ultralytics DetectionValidator.match_predictions (non-scipy branch)."""
    correct = np.zeros((pred_cls.shape[0], len(IOUV)), dtype=bool)
    iou = iou * (true_cls[:, None] == pred_cls[None, :])
    for i, t in enumerate(IOUV):
        m = np.nonzero(iou >= t)
        m = np.array(m).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def stats_of(model, tag, test, level):
    recs = pickle.load(open(PREDS / model / f"{tag}.pkl", "rb"))
    out = {}
    for r in recs:
        gb, gc = gt_for(test, level, r["im_name"], r["size"])
        pb, pc, conf = r["boxes"], r["cls"], r["conf"]
        if len(conf) > 300:
            keep = np.argsort(-conf)[:300]
            pb, pc, conf = pb[keep], pc[keep], conf[keep]
        if len(pc) and len(gc):
            iou = box_iou(torch.from_numpy(gb), torch.from_numpy(pb)).numpy()
            tp = match(pc, gc, iou)
        else:
            tp = np.zeros((len(pc), len(IOUV)), bool)
        out[r["im_name"]] = {"tp": tp, "conf": conf, "pred_cls": pc.astype(np.float32),
                             "target_cls": gc.astype(np.float32)}
    return out


def tags(model):
    t = []
    for level, names in (("level1", LEVEL1), ("level0", LEVEL0)):
        for a in names:
            for b in names:
                t.append((f"{'s1' if a == b else 's2'}_{a}_on_{b}_{level}", a, b, level))
        if not (model == "fasterrcnn" and level == "level1"):
            for h in names:
                t.append((f"s3_{h}_{level}", "pool", h, level))
    return t


_D = _N = None


def _init(d, n):
    global _D, _N
    _D, _N = d, n


def _rep(b):
    rng = np.random.default_rng(b)
    samples = {k: rng.choice(v, size=len(v), replace=True) for k, v in sorted(_N.items())}
    res = {}
    for (model, tag), (test, level, imgs) in _D.items():
        res[(model, tag)] = map_of([imgs[n] for n in samples[(test, level)] if n in imgs])[0]
    return res


def main(B):
    data = {}
    for tag, setting, train, test, level, w, y in evaluations():
        with open(STATS / f"{tag}.pkl", "rb") as f:
            data[("yolo26s", tag)] = (test, level, {d["im_name"]: d for d in pickle.load(f)})
    names = {(k[1].split("_on_")[1].rsplit("_", 1)[0], v[1]): sorted(v[2])
             for k, v in data.items() if k[1].startswith("s1_")}
    for model in ("rfdetr", "fasterrcnn"):
        for tag, train, test, level in tags(model):
            if (PREDS / model / f"{tag}.pkl").exists():
                data[(model, tag)] = (test, level, stats_of(model, tag, test, level))
    point = {k: map_of(list(v[2].values()))[0] for k, v in data.items()}
    with Pool(16, initializer=_init, initargs=(data, names)) as pool:
        reps = pool.map(_rep, range(B), chunksize=4)
    pickle.dump({"point": point, "reps": reps}, open(OUT / "model_replicates.pkl", "wb"))

    arr = lambda k: np.array([r[k] for r in reps])
    ci = lambda x: f"[{np.nanpercentile(x, 2.5):.3f}, {np.nanpercentile(x, 97.5):.3f}]"
    lines = []
    with open(OUT / "models_point.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "tag", "map50_common_eval", "lo", "hi"])
        for k in sorted(point):
            a = arr(k)
            w.writerow([k[0], k[1], round(point[k], 3), round(np.nanpercentile(a, 2.5), 3),
                        round(np.nanpercentile(a, 97.5), 3)])
    for model in ("rfdetr", "fasterrcnn"):
        for tag in sorted(t for m, t in data if m == model):
            if ("yolo26s", tag) not in data or not (tag.startswith("s1_") or tag.startswith("s3_")):
                continue
            d = arr((model, tag)) - arr(("yolo26s", tag))
            lines.append(f"{model:10s} {tag:40s} {point[(model, tag)]:.3f} vs {point[('yolo26s', tag)]:.3f}"
                         f"  diff {point[(model, tag)] - point[('yolo26s', tag)]:+.3f} {ci(d)}  P(>0)={np.mean(d > 0):.3f}")
    # S2 means, kept and within/across splits for every model, with intervals.
    for model in ("yolo26s", "rfdetr", "fasterrcnn"):
        for level, ns in (("level1", LEVEL1), ("level0", LEVEL0)):
            s1 = [("s1_%s_on_%s_%s" % (a, a, level)) for a in ns]
            s2 = [("s2_%s_on_%s_%s" % (a, b, level)) for a in ns for b in ns if a != b]
            if any((model, t) not in data for t in s1 + s2):
                continue
            m1 = np.mean([arr((model, t)) for t in s1], 0)
            m2 = np.mean([arr((model, t)) for t in s2], 0)
            win = [t for t in s2 if all(x in CONVEYOR for x in t[3:-7].split("_on_"))]
            acr = [t for t in s2 if t not in win]
            mw = np.mean([arr((model, t)) for t in win], 0)
            ma = np.mean([arr((model, t)) for t in acr], 0)
            lines.append(f"{model:10s} {level} S1 {ci(m1)} S2 {ci(m2)} kept {ci(m2 / m1)} "
                         f"within {ci(mw)} across {ci(ma)} within-across {ci(mw - ma)}")
    print("\n".join(lines))
    open(OUT / "model_compare.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
