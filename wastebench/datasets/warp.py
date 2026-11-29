"""WaRP-D loader (industrial conveyor, second plant). YOLO-format labels,
normalized center-xywh - converted here to the unified absolute top-left
x/y/w/h. The released archive only has train/test dirs, no official val
split (a "Val 522" count sometimes quoted actually refers to this same test dir). An
earlier version of this loader exported with val falling back to the test
dir, which meant training used the test set for checkpoint selection -
caught via external review. "val" here is instead carved out of the
released train dir itself: a deterministic ~10% (hash of the filename
stem mod 10 == 0) held out as val, the rest kept as train; test is never
touched by this split and remains exactly the original 522 test images."""

import hashlib
from pathlib import Path

from PIL import Image

from wastebench.taxonomy import load_mapping
from .base import UnifiedBox, UnifiedImage

from wastebench.paths import DATA_DIR

DATA_ROOT = DATA_DIR / "warp" / "raw" / "Warp-D"

SPLITS = ("train", "val", "test")
VAL_HOLDOUT_MOD = 10  # 1 in 10 of the released train images -> our val split


def _is_val(stem: str) -> bool:
    digest = hashlib.md5(stem.encode()).hexdigest()
    return int(digest, 16) % VAL_HOLDOUT_MOD == 0


def _load_classes() -> list[str]:
    classes_path = DATA_ROOT / "classes.txt"
    with open(classes_path) as f:
        return [line.strip() for line in f if line.strip()]


def load_split(split: str) -> list[UnifiedImage]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

    classes = _load_classes()
    mapping = load_mapping("warp")
    # train and val are both carved out of the released "train" dir; test
    # is its own untouched dir and is never used for val.
    read_dir = "train" if split in ("train", "val") else split
    split_dir = DATA_ROOT / read_dir
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    images = []
    for image_path in sorted(images_dir.iterdir()):
        if split == "train" and _is_val(image_path.stem):
            continue
        if split == "val" and not _is_val(image_path.stem):
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue  # unlabeled image, skip

        with Image.open(image_path) as im:
            width, height = im.size

        boxes = []
        with open(label_path) as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                class_id, xc, yc, w, h = int(parts[0]), *map(float, parts[1:5])
                native_label = classes[class_id]
                row = mapping[native_label]

                w_abs = w * width
                h_abs = h * height
                x_abs = xc * width - w_abs / 2
                y_abs = yc * height - h_abs / 2

                boxes.append(UnifiedBox(
                    x=x_abs, y=y_abs, w=w_abs, h=h_abs,
                    native_label=native_label,
                    level0=row["level0"],
                    level1=row["level1"],
                ))

        images.append(UnifiedImage(
            dataset="warp",
            split=split,
            image_path=str(image_path),
            width=width,
            height=height,
            boxes=boxes,
        ))

    return images


def load_all() -> dict[str, list[UnifiedImage]]:
    return {split: load_split(split) for split in SPLITS}
