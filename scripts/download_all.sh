#!/usr/bin/env bash
# Downloads all core WasteBench datasets that have no-auth, scriptable access.
# Datasets requiring manual steps (WaRP-D via Kaggle, StreetView-Waste via
# author-issued credentials, FloW-Img via ORCA-TECH application) are documented
# in the README and are NOT handled here.
set -euo pipefail
cd "$(dirname "$0")"

for ds in sortwaste zerowaste taco uavvaste; do
  echo "=== $ds ==="
  bash "download_${ds}.sh"
done

echo "=== all scriptable downloads complete ==="
