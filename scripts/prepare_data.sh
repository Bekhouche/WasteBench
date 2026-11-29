#!/usr/bin/env bash
# Prepares the six WasteBench datasets:
#   1. downloads the taxonomy tables and splits from huggingface.co/datasets/Bekhouche/WasteBench,
#   2. downloads each source dataset from its original source into data/<dataset>/raw/
#      (WaRP-D needs KAGGLE_API_TOKEN),
#   3. checks the mapping tables and the image and box counts of every split,
#   4. exports both taxonomy levels in YOLO format to yolo_exports/ (images are symlinked).
# The data folder is data/ in the repository root, or $WASTEBENCH_DATA if set.
# Run from the repository root in the main environment:
#   KAGGLE_API_TOKEN=... bash scripts/prepare_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/get_tables.py

bash scripts/download_all.sh             # SortWaste, ZeroWaste-f, TACO, UAVVaste
bash scripts/download_iwhr_floater.sh    # IWHR_AI_Lable_Floater_V1
bash scripts/download_warp.sh            # WaRP-D

python scripts/validate_mappings.py
python scripts/check_loaders.py

python scripts/export_yolo.py --level level0 sortwaste zerowaste warp taco uavvaste iwhr_floater
python scripts/export_yolo.py --level level1 sortwaste zerowaste warp taco

echo "[prepare] done: data in ${WASTEBENCH_DATA:-data}, YOLO exports in yolo_exports/"
