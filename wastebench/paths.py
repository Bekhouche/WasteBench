"""Where WasteBench finds its data.

DATA_DIR holds the taxonomy tables and splits (mappings/, splits/, from the Hugging Face
dataset Bekhouche/WasteBench, see scripts/get_tables.py) and the source datasets
(<dataset>/raw/, see scripts/download_*.sh). It is data/ in the repository root by
default; set the WASTEBENCH_DATA environment variable to use another folder.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("WASTEBENCH_DATA", REPO_ROOT / "data")).resolve()
MAPPINGS_DIR = DATA_DIR / "mappings"
SPLITS_DIR = DATA_DIR / "splits"
