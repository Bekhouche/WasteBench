#!/usr/bin/env bash
# Downloads TACO (litter in the wild) from Zenodo — direct packaged zip,
# more reliable than re-scraping Flickr via the repo's download.py.
# Source: https://doi.org/10.5281/zenodo.3587843 (CC BY 4.0)
set -euo pipefail

DEST="${1:-${WASTEBENCH_DATA:-$(dirname "$0")/../data}/taco/raw}"
mkdir -p "$DEST"

URL="https://zenodo.org/api/records/3587843/files/TACO.zip/content"
ZIP="$DEST/TACO.zip"

echo "[taco] downloading packaged dataset to $ZIP"
curl -L -C - --retry 5 --retry-delay 5 -o "$ZIP" "$URL"

echo "[taco] extracting"
unzip -n -q "$ZIP" -d "$DEST"
rm -f "$ZIP"
rm -rf "$DEST/__MACOSX"

echo "[taco] done. Files in $DEST"
echo "[taco] official repo (annotations, class list, download.py fallback): https://github.com/pedropro/TACO"
