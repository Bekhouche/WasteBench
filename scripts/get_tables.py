#!/usr/bin/env python3
"""Download the WasteBench taxonomy tables and splits (mappings/*.csv, splits/*.csv)
from the Hugging Face dataset Bekhouche/WasteBench into the data folder
(data/ in the repository root, or $WASTEBENCH_DATA).

Usage:
    python scripts/get_tables.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wastebench.paths import DATA_DIR, MAPPINGS_DIR, SPLITS_DIR

REPO_ID = "Bekhouche/WasteBench"


def main() -> None:
    from huggingface_hub import snapshot_download

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=str(DATA_DIR),
                      allow_patterns=["mappings/*.csv", "splits/*.csv", "README.md"])
    n_map = len(list(MAPPINGS_DIR.glob("*.csv")))
    n_split = len(list(SPLITS_DIR.glob("*.csv")))
    print(f"[tables] {n_map} mapping tables and {n_split} split files in {DATA_DIR}")
    if n_map != 6 or n_split != 3:
        sys.exit("[tables] expected 6 mapping tables and 3 split files")


if __name__ == "__main__":
    main()
