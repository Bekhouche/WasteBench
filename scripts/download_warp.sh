#!/usr/bin/env bash
# Downloads WaRP-D/WaRP-C/WaRP-S (industrial conveyor, second plant) via the
# Kaggle REST API, using a bearer token (not the classic username+key
# kaggle.json format the `kaggle` CLI package expects).
# Source: https://www.kaggle.com/datasets/parohod/warp-waste-recycling-plant-dataset
# License: CC0 Public Domain
set -euo pipefail

# Set KAGGLE_API_TOKEN in the environment, or point TOKENS_FILE at a file
# that exports it. Never commit the token.
TOKENS_FILE="${TOKENS_FILE:-}"
if [ -n "$TOKENS_FILE" ] && [ -f "$TOKENS_FILE" ]; then
  # shellcheck disable=SC1090
  source "$TOKENS_FILE"
fi

if [ -z "${KAGGLE_API_TOKEN:-}" ]; then
  echo "[warp] KAGGLE_API_TOKEN not set (set it in the environment or via TOKENS_FILE)." >&2
  exit 1
fi

DEST="${1:-${WASTEBENCH_DATA:-$(dirname "$0")/../data}/warp/raw}"
mkdir -p "$DEST"

ZIP="$DEST/warp.zip"
echo "[warp] downloading via Kaggle API"
curl -L -C - --retry 5 --retry-delay 5 \
  -H "Authorization: Bearer ${KAGGLE_API_TOKEN}" \
  -o "$ZIP" \
  "https://www.kaggle.com/api/v1/datasets/download/parohod/warp-waste-recycling-plant-dataset"

echo "[warp] extracting"
unzip -n -q "$ZIP" -d "$DEST"
rm -f "$ZIP"

echo "[warp] done. Files in $DEST (Warp-D detection, Warp-C crops, Warp-S segmentation)"
