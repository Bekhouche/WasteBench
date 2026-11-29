#!/usr/bin/env bash
# Downloads SortWaste (industrial conveyor, MBT plant) — public, no auth.
# Source: https://sortwaste.di.ubi.pt/
set -euo pipefail

DEST="${1:-${WASTEBENCH_DATA:-$(dirname "$0")/../data}/sortwaste/raw}"
mkdir -p "$DEST"

URL="https://sortwaste.di.ubi.pt/datasets/dataset.zip"
ZIP="$DEST/dataset.zip"

echo "[sortwaste] downloading official train/val/test split (COCO+YOLO) to $ZIP"
curl -L -C - --retry 5 --retry-delay 5 -o "$ZIP" "$URL"

echo "[sortwaste] extracting"
unzip -n -q "$ZIP" -d "$DEST"
rm -f "$ZIP"

echo "[sortwaste] done. Files in $DEST"
