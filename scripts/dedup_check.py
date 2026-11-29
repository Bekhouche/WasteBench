#!/usr/bin/env python3
"""Cross-dataset perceptual-hash dedup check: deduplicate
across datasets with perceptual hashing. Flags any image whose phash is
shared by more than one dataset - a sign the same photo leaked into two
domains, which would silently invalidate the cross-domain protocol.

Exact phash collisions (not a full O(n^2) near-duplicate search, which is
impractical at ~18k images in pure Python) - phash is already tolerant to
minor resizing/recompression, so this catches the realistic case the protocol
flags: the same source photo appearing in two dataset downloads.
"""

import sys
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def all_images():
    from wastebench.datasets import iwhr_floater, sortwaste, taco, uavvaste, warp, zerowaste

    loaders = {
        "sortwaste": sortwaste.load_all(),
        "zerowaste": zerowaste.load_all(),
        "taco": taco.load_all(),
        "uavvaste": uavvaste.load_all(),
        "warp": warp.load_all(),
        "iwhr_floater": iwhr_floater.load_all(),
    }
    for dataset, splits in loaders.items():
        for split, images in splits.items():
            for img in images:
                yield dataset, split, img.image_path


def main():
    hash_to_items = defaultdict(list)

    n = 0
    for dataset, split, path in all_images():
        n += 1
        try:
            with Image.open(path) as im:
                h = imagehash.phash(im)
        except Exception as e:
            print(f"[warn] could not hash {path}: {e}")
            continue
        hash_to_items[h].append((dataset, split, path))
        if n % 3000 == 0:
            print(f"...hashed {n} images")

    print(f"Hashed {n} images total.\n")

    cross_dataset = {h: items for h, items in hash_to_items.items()
                      if len({d for d, s, p in items}) > 1}
    within_dataset = {h: items for h, items in hash_to_items.items()
                       if len(items) > 1 and len({d for d, s, p in items}) == 1}
    # A within-dataset collision was originally assumed harmless on the
    # theory that "the affected datasets already use their own official
    # splits" - but an official split is not automatically duplicate-aware,
    # and WaRP-D/ZeroWaste-f/IWHR_AI_Lable_Floater_V1 each turned out to have
    # near-duplicate groups that do cross their own train/val/test boundary
    # (caught via external review, which is why this check now exists
    # instead of only the across-dataset one above).
    within_dataset_cross_split = {
        h: items for h, items in within_dataset.items()
        if len({s for d, s, p in items}) > 1
    }

    print(f"Exact-phash collisions across DIFFERENT datasets: {len(cross_dataset)}")
    for h, items in cross_dataset.items():
        print(f"  hash={h}")
        for d, s, p in items:
            print(f"    {d}/{s}: {p}")

    print(f"\nExact-phash collisions WITHIN the same dataset: {len(within_dataset)}")
    print(f"Of those, groups that also cross a train/val/test split boundary "
          f"within that same dataset: {len(within_dataset_cross_split)}")
    for h, items in within_dataset_cross_split.items():
        print(f"  hash={h}")
        for d, s, p in items:
            print(f"    {d}/{s}: {p}")

    if not cross_dataset:
        print("\nNo cross-dataset duplicate images found.")


if __name__ == "__main__":
    main()
