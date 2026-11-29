#!/usr/bin/env python3
"""Group-size statistics for dedup_check.py (exact phash, imagehash default 64-bit)."""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup_check import all_images

groups = defaultdict(list)
n = 0
for dataset, split, path in all_images():
    n += 1
    with Image.open(path) as im:
        groups[imagehash.phash(im)].append((dataset, split))

multi = {h: v for h, v in groups.items() if len(v) > 1}
cross_ds = [v for v in multi.values() if len({d for d, _ in v}) > 1]
within = [v for v in multi.values() if len({d for d, _ in v}) == 1]
bits = imagehash.phash(Image.new("L", (64, 64))).hash.size
print(f"images hashed: {n}, hash bits: {bits}")
print(f"cross-dataset groups: {len(cross_ds)}")
print(f"within-dataset groups: {len(within)}, images in them: {sum(len(v) for v in within)}")
print(f"group sizes: {dict(sorted(Counter(len(v) for v in within).items()))}")
for label, sel in (("cross-split", lambda v: len({s for _, s in v}) > 1),
                   ("same-split", lambda v: len({s for _, s in v}) == 1)):
    gs = [v for v in within if sel(v)]
    print(f"{label}: {len(gs)} groups, {sum(len(v) for v in gs)} images, "
          f"sizes {dict(sorted(Counter(len(v) for v in gs).items()))}, "
          f"by dataset {dict(Counter(v[0][0] for v in gs))}")
