#!/usr/bin/env bash
# Download the 10x Visium HD human colorectal cancer (P2) example (~27 GB) and the CollecTRI network.
# usage: bash scripts/download_example.sh [target folder, default ../data]
set -euo pipefail
T=${1:-../data}; D=$T/crc; mkdir -p "$D" && cd "$D"
B=https://cf.10xgenomics.com/samples/spatial-exp/3.0.0/Visium_HD_Human_Colon_Cancer/Visium_HD_Human_Colon_Cancer
for s in _binned_outputs.tar.gz _spatial.tar.gz _tissue_image.btf; do
  wget -c "${B}${s}"                     # resumable; re-run if interrupted
done
mkdir -p Visium_HD_Human_Colon_Cancer
tar -xzf Visium_HD_Human_Colon_Cancer_binned_outputs.tar.gz -C Visium_HD_Human_Colon_Cancer
tar -xzf Visium_HD_Human_Colon_Cancer_spatial.tar.gz -C Visium_HD_Human_Colon_Cancer
cd - > /dev/null
python - "$T" <<'PY'
import sys, decoupler as dc
dc.op.collectri(organism="human").to_csv(f"{sys.argv[1]}/collectri_human.csv", index=False)
print("saved", f"{sys.argv[1]}/collectri_human.csv")
PY
echo "done: $D"
