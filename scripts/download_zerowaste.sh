#!/usr/bin/env bash
# Downloads ZeroWaste-f (industrial conveyor, MRF) from Zenodo — open access.
# Source: https://doi.org/10.5281/zenodo.6412647 (CC BY-NC 4.0)
# NOTE: extracted zip is password-protected. Password published on the Zenodo
# record description: UP#1VuX409z4
set -euo pipefail

DEST="${1:-${WASTEBENCH_DATA:-$(dirname "$0")/../data}/zerowaste/raw}"
mkdir -p "$DEST"

ZIP_PASSWORD='UP#1VuX409z4'
BASE="https://zenodo.org/api/records/6412647/files"

# Only the finalized, annotated split (ZeroWaste-f) is needed for the core
# benchmark. ZeroWaste-s / ZeroWaste-aug / ZeroWaste-w are unlabeled or
# binary-only and are optional extras.
FILE="zerowaste-f-final.zip"

echo "[zerowaste] downloading $FILE"
curl -L -C - --retry 5 --retry-delay 5 -o "$DEST/$FILE" "$BASE/$FILE/content"

echo "[zerowaste] extracting (zip password required)"
unzip -n -q -P "$ZIP_PASSWORD" "$DEST/$FILE" -d "$DEST"
rm -f "$DEST/$FILE"

echo "[zerowaste] done. Files in $DEST"
echo "[zerowaste] optional extras (ZeroWaste-s / ZeroWaste-aug / ZeroWaste-w) not downloaded by default."
