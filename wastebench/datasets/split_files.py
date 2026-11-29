"""Apply a generated data/splits/<dataset>.csv to a flat list of
UnifiedImage records (see scripts/generate_splits.py)."""

import csv
from pathlib import Path

from wastebench.paths import SPLITS_DIR


def load_split_map(dataset: str) -> dict[str, str]:
    path = SPLITS_DIR / f"{dataset}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"no split file for {dataset!r} at {path} - run scripts/generate_splits.py first"
        )
    with open(path, newline="") as f:
        return {row["relative_path"]: row["split"] for row in csv.DictReader(f)}


def apply_split_file(dataset: str, images, root: Path, split: str):
    split_map = load_split_map(dataset)
    out = []
    for img in images:
        rel = str(Path(img.image_path).relative_to(root))
        if split_map[rel] != split:
            continue
        img.split = split
        out.append(img)
    return out
