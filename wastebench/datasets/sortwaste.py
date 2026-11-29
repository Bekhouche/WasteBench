"""SortWaste loader (industrial conveyor, MBT plant). Official COCO splits."""

from pathlib import Path

from .base import UnifiedImage
from .coco_common import load_coco_split

from wastebench.paths import DATA_DIR

DATA_ROOT = DATA_DIR / "sortwaste" / "raw" / "dataset" / "splited_all_dataset"

SPLITS = ("train", "val", "test")


def load_split(split: str) -> list[UnifiedImage]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

    split_dir = DATA_ROOT / split
    return load_coco_split(
        dataset="sortwaste",
        json_path=split_dir / "annotations" / f"{split}_coco.json",
        images_root=split_dir / "images",
        split=split,
    )


def load_all() -> dict[str, list[UnifiedImage]]:
    return {split: load_split(split) for split in SPLITS}
