"""Summaries of the YOLO26-s bootstrap: per-evaluation intervals and paper aggregates."""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_ci import LEVEL0, LEVEL1, OUT, evaluations  # noqa: E402

d = pickle.load(open(OUT / "replicates.pkl", "rb"))
point, reps = d["point"], d["reps"]
ev = evaluations()


def arr(tag):
    return np.array([r[tag][0] for r in reps])


def ci(x):
    return f"[{np.nanpercentile(x, 2.5):.3f}, {np.nanpercentile(x, 97.5):.3f}]"


lines = []
for level, names in (("level1", LEVEL1), ("level0", LEVEL0)):
    s1 = [t[0] for t in ev if t[1] == "s1" and t[4] == level]
    s2 = [t[0] for t in ev if t[1] == "s2" and t[4] == level]
    s3 = [t[0] for t in ev if t[1] == "s3" and t[4] == level]
    m1 = np.mean([arr(t) for t in s1], 0)
    m2 = np.mean([arr(t) for t in s2], 0)
    m3 = np.mean([arr(t) for t in s3], 0)
    p1 = np.mean([point[t][0] for t in s1])
    p2 = np.mean([point[t][0] for t in s2])
    p3 = np.mean([point[t][0] for t in s3])
    lines.append(f"{level}: S1 mean {p1:.3f} {ci(m1)} | S2 mean {p2:.3f} {ci(m2)} | kept {p2 / p1:.3f} {ci(m2 / m1)} "
                 f"| S3 mean {p3:.3f} {ci(m3)} | S3/S2 {p3 / p2:.2f} {ci(m3 / m2)}")
    for n in names:
        a1, a3 = arr(f"s1_{n}_on_{n}_{level}"), arr(f"s3_{n}_{level}")
        q1, q3 = point[f"s1_{n}_on_{n}_{level}"][0], point[f"s3_{n}_{level}"][0]
        lines.append(f"  {n:13s} S1 {q1:.3f} {ci(a1)}  S3 {q3:.3f} {ci(a3)}  ret {q3 / q1:.2f} {ci(a3 / a1)}")
    # Source and target means of the S2 matrix (Table 6).
    for n in names:
        src = np.mean([arr(f"s2_{n}_on_{m}_{level}") for m in names if m != n], 0)
        tgt = np.mean([arr(f"s2_{m}_on_{n}_{level}") for m in names if m != n], 0)
        ps = np.mean([point[f"s2_{n}_on_{m}_{level}"][0] for m in names if m != n])
        pt = np.mean([point[f"s2_{m}_on_{n}_{level}"][0] for m in names if m != n])
        lines.append(f"  {n:13s} S2 as source {ps:.3f} {ci(src)}  as target {pt:.3f} {ci(tgt)}")

# Paired difference used in the text: TACO vs next-best source at level0.
taco = np.mean([arr(f"s2_taco_on_{m}_level0") for m in LEVEL0 if m != "taco"], 0)
iwhr = np.mean([arr(f"s2_iwhr_floater_on_{m}_level0") for m in LEVEL0 if m != "iwhr_floater"], 0)
lines.append(f"TACO minus IWHR as level0 source: {ci(taco - iwhr)}  P(TACO>IWHR)={np.mean(taco > iwhr):.3f}")
print("\n".join(lines))
open(OUT / "summary.txt", "w").write("\n".join(lines) + "\n")
