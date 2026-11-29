"""Mean and sd of YOLO26-s S1 and S2 over seeds 0, 1 and 2."""
import csv
from pathlib import Path
import statistics as st

R = str(Path(__file__).resolve().parents[1] / "results") + "/"
CONV = {"sortwaste", "zerowaste", "warp"}
v = {}
for r in csv.DictReader(open(R + "s1_in_domain.csv")):
    if r["model"] == "yolo26s" and r["split"] == "test":
        v[(0, r["level"], r["dataset"], r["dataset"])] = float(r["map50"])
for r in csv.DictReader(open(R + "s2_cross_domain.csv")):
    if r["model"] == "yolo26s" and r["split"] == "test" and r["train_dataset"] != r["test_dataset"]:
        v[(0, r["level"], r["train_dataset"], r["test_dataset"])] = float(r["map50"])
for r in csv.DictReader(open(R + "seeds/s1_s2_seeds.csv")):
    v[(int(r["seed"]), r["level"], r["train_dataset"], r["test_dataset"])] = float(r["map50"])

ms = lambda xs: "%.3f +- %.3f" % (st.mean(xs), st.stdev(xs))
for level in ("level1", "level0"):
    pairs = sorted({k[2:] for k in v if k[1] == level})
    print("==", level)
    for a, b in pairs:
        if a == b:
            xs = [v.get((s, level, a, b)) for s in range(3)]
            print("S1 %-13s" % a, xs, ms(xs), "range %.3f" % (max(xs) - min(xs)))
    agg = {}
    for s in range(3):
        s1 = [v[(s, level, a, b)] for a, b in pairs if a == b]
        s2 = [(a, b, v[(s, level, a, b)]) for a, b in pairs if a != b]
        win = [x for a, b, x in s2 if a in CONV and b in CONV]
        acr = [x for a, b, x in s2 if not (a in CONV and b in CONV)]
        m1, m2 = st.mean(s1), st.mean(x for _, _, x in s2)
        for k, x in (("S1 mean", m1), ("S2 mean", m2), ("kept", m2 / m1),
                     ("within", st.mean(win)), ("across", st.mean(acr)),
                     ("within-across", st.mean(win) - st.mean(acr))):
            agg.setdefault(k, []).append(x)
    for k, xs in agg.items():
        print("%-14s" % k, [round(x, 3) for x in xs], ms(xs))
    # largest per-pair spread across seeds
    sp = sorted(((max(xs) - min(xs), a, b) for a, b in pairs if a != b
                 for xs in [[v[(s, level, a, b)] for s in range(3)]]), reverse=True)[:3]
    print("largest S2 pair spread", [(round(d, 3), a, b) for d, a, b in sp])
