#!/bin/bash -l
#SBATCH --job-name=hdbench_seg
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=../runs/logs/%x_%j.out
set -euo pipefail
module load python/3.11.9 && source ../venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE
python scripts/segmentation_vs_manual.py cluster/spatch_coad_wholeslide.yaml ../data/spatch_coad
