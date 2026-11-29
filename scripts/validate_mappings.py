#!/usr/bin/env python3
"""Sanity-check every data/mappings/*.csv: valid level0/level1 values, no duplicate
native labels, every row has a non-empty native_label."""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wastebench.taxonomy import LEVEL0, LEVEL1

from wastebench.paths import MAPPINGS_DIR


def validate(path: Path) -> list[str]:
    errors = []
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    seen = set()
    for i, row in enumerate(rows, start=2):  # header is line 1
        label = row.get("native_label", "").strip()
        if not label:
            errors.append(f"{path.name}:{i}: empty native_label")
            continue
        if label in seen:
            errors.append(f"{path.name}:{i}: duplicate native_label {label!r}")
        seen.add(label)

        l0 = row.get("level0", "").strip()
        if l0 not in LEVEL0:
            errors.append(f"{path.name}:{i}: invalid level0 {l0!r} for {label!r}")

        l1 = row.get("level1", "").strip()
        if l1 not in LEVEL1:
            errors.append(f"{path.name}:{i}: invalid level1 {l1!r} for {label!r}")

    return errors


def main():
    all_errors = []
    for path in sorted(MAPPINGS_DIR.glob("*.csv")):
        all_errors.extend(validate(path))

    if all_errors:
        print(f"{len(all_errors)} problem(s) found:")
        for e in all_errors:
            print(" -", e)
        sys.exit(1)

    n = len(list(MAPPINGS_DIR.glob("*.csv")))
    print(f"OK: {n} mapping tables valid.")


if __name__ == "__main__":
    main()
