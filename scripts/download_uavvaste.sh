#!/usr/bin/env bash
# Downloads UAVVaste (aerial/UAV domain) from Zenodo — direct zip, Apache license.
# Source: https://zenodo.org/record/8214061
set -euo pipefail

DEST="${1:-${WASTEBENCH_DATA:-$(dirname "$0")/../data}/uavvaste/raw}"
mkdir -p "$DEST"

URL="https://zenodo.org/api/records/8214061/files/UAVVasteDataset.zip/content"
ZIP="$DEST/UAVVasteDataset.zip"

echo "[uavvaste] downloading to $ZIP"
curl -L -C - --retry 5 --retry-delay 5 -o "$ZIP" "$URL"

echo "[uavvaste] extracting"
unzip -n -q "$ZIP" -d "$DEST"
rm -f "$ZIP"

echo "[uavvaste] done. Files in $DEST"
echo "[uavvaste] annotations/COCO format also at: https://github.com/UAVVaste/UAVVaste"
