#!/usr/bin/env python3
"""Run each implemented loader end-to-end and confirm image/box counts match
the verified numbers of Table 1 of the paper (also in data/README.md), and that every image file
referenced actually exists on disk."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check(name: str, images, expected_count: int, expected_boxes: int | None = None):
    n = len(images)
    missing = [im.image_path for im in images if not Path(im.image_path).exists()]
    n_boxes = sum(len(im.boxes) for im in images)

    ok = n == expected_count and not missing
    if expected_boxes is not None:
        ok = ok and n_boxes == expected_boxes

    status = "OK" if ok else "MISMATCH"
    print(f"[{status}] {name}: {n} images (expected {expected_count}), "
          f"{n_boxes} boxes" + (f" (expected {expected_boxes})" if expected_boxes is not None else ""))
    if missing:
        print(f"  {len(missing)} missing image files, e.g. {missing[:3]}")
    return ok


def check_split_totals(name: str, split_dict: dict, expected_images: int, expected_boxes: int) -> bool:
    """Confirm splitting didn't drop or duplicate any image/box versus the
    known full-dataset totals."""
    n_images = sum(len(imgs) for imgs in split_dict.values())
    n_boxes = sum(len(im.boxes) for imgs in split_dict.values() for im in imgs)
    ok = n_images == expected_images and n_boxes == expected_boxes
    status = "OK" if ok else "MISMATCH"
    print(f"[{status}] {name}/TOTAL: {n_images} images (expected {expected_images}), "
          f"{n_boxes} boxes (expected {expected_boxes})")
    return ok


def main():
    from wastebench.datasets import iwhr_floater, sortwaste, taco, uavvaste, warp, zerowaste

    all_ok = True

    sw = sortwaste.load_all()
    all_ok &= check("sortwaste/train", sw["train"], 3705, 61842)
    all_ok &= check("sortwaste/val", sw["val"], 780, 13065)
    all_ok &= check("sortwaste/test", sw["test"], 776, 12618)

    tc = taco.load_all()
    all_ok &= check("taco/train", tc["train"], 1099, 3319)
    all_ok &= check("taco/val", tc["val"], 201, 814)
    all_ok &= check("taco/test", tc["test"], 200, 651)
    all_ok &= check_split_totals("taco", tc, expected_images=1500, expected_boxes=4784)

    zw = zerowaste.load_all()
    all_ok &= check("zerowaste/train", zw["train"], 3002, 18002)
    all_ok &= check("zerowaste/val", zw["val"], 572, 3687)
    all_ok &= check("zerowaste/test", zw["test"], 929, 5077)

    uav = uavvaste.load_all()
    all_ok &= check("uavvaste/train", uav["train"], 590, 2839)
    all_ok &= check("uavvaste/val", uav["val"], 94, 539)
    all_ok &= check("uavvaste/test", uav["test"], 88, 340)
    all_ok &= check_split_totals("uavvaste", uav, expected_images=772, expected_boxes=3718)

    wp = warp.load_all()
    all_ok &= check("warp/train", wp["train"], 2215, 8021)
    all_ok &= check("warp/val", wp["val"], 237, 802)      # held out from the official train split
    all_ok &= check("warp/test", wp["test"], 522, 1551)
    all_ok &= check_split_totals("warp", wp, expected_images=2974, expected_boxes=10374)

    iwhr = iwhr_floater.load_all()
    all_ok &= check("iwhr_floater/train", iwhr["train"], 2100, 16432)
    all_ok &= check("iwhr_floater/val", iwhr["val"], 450, 3674)
    all_ok &= check("iwhr_floater/test", iwhr["test"], 450, 3586)
    all_ok &= check_split_totals("iwhr_floater", iwhr, expected_images=3000, expected_boxes=23692)

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
