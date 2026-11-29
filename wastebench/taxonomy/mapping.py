"""Load per-dataset native-label -> WasteBench taxonomy mapping tables."""

import csv
from pathlib import Path

from wastebench.paths import MAPPINGS_DIR


def load_mapping(dataset: str) -> dict[str, dict[str, str]]:
    """Return {native_label: {"level0": ..., "level1": ..., ...}} for a dataset.

    `dataset` must match a file name under data/mappings/ (e.g. "taco" -> taco.csv).
    """
    path = MAPPINGS_DIR / f"{dataset}.csv"
    if not path.exists():
        raise FileNotFoundError(f"no mapping table for dataset={dataset!r} at {path}")

    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    return {row["native_label"]: row for row in rows}


def map_label(dataset: str, native_label: str, level: str = "level1") -> str:
    """Map one native label to a WasteBench class at the given level ('level0'/'level1')."""
    mapping = load_mapping(dataset)
    if native_label not in mapping:
        raise KeyError(f"label {native_label!r} not in mapping table for {dataset!r}")
    return mapping[native_label][level]
