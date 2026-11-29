#!/usr/bin/env bash
# Downloads IWHR_AI_Lable_Floater_V1 — open fallback for the inland-water
# domain (used instead of FloW-Img, whose access is gated).
# Source: https://doi.org/10.6084/m9.figshare.27376851.v1 (Apache 2.0)
set -euo pipefail

DEST="${1:-${WASTEBENCH_DATA:-$(dirname "$0")/../data}/iwhr_floater/raw}"
mkdir -p "$DEST"

declare -A FILES=(
  ["IWHR_AI_Lable_Floater_V1-package1.zip"]="https://ndownloader.figshare.com/files/50111817"
  ["IWHR_AI_Lable_Floater_V1-package2.zip"]="https://ndownloader.figshare.com/files/50113386"
)

for name in "${!FILES[@]}"; do
  echo "[iwhr_floater] downloading $name"
  curl -L -C - --retry 5 --retry-delay 5 -o "$DEST/$name" "${FILES[$name]}"
done

echo "[iwhr_floater] extracting"
for z in "$DEST"/*.zip; do
  unzip -n -q "$z" -d "$DEST"
done
rm -f "$DEST"/*.zip

echo "[iwhr_floater] done. Files in $DEST"
echo "[iwhr_floater] baseline code (faster-rcnn/yolov5-9/ssd/centernet2) also on the figshare record if needed."
