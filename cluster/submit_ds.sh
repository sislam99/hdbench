#!/bin/bash -l
# Depth experiment: reuse the full run's slide normalisation and StarDist nuclei, then run the thinned slide.
# usage (from hdbench/): bash cluster/submit_ds.sh <full-run workdir> <ds config>
set -euo pipefail
SRC=$1; CFG=$2
DST=$(python3 -c "import yaml,sys; print(yaml.safe_load(open('$CFG'))['workdir'])")
mkdir -p "$DST/tiles"
cp -n "$SRC/global_norm.json" "$DST/"
for t in "$SRC"/tiles/tile_*; do
  n=$(basename "$t"); mkdir -p "$DST/tiles/$n/_labels"
  cp -n "$t"/_labels/he*.npz "$DST/tiles/$n/_labels/" 2>/dev/null || true
done
bash cluster/submit.sh "$CFG"
