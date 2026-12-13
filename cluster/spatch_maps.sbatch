#!/bin/bash -l
#SBATCH --job-name=hdbench_maps
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=../runs/logs/%x_%j.out
set -euo pipefail
module load python/3.11.9 && source ../venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=8
python scripts/spatch_maps_extract.py cluster/spatch_coad_wholeslide.yaml ../runs/spatch_coad_wholeslide/slide_eval/maps.parquet
