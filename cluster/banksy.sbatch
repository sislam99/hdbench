#!/bin/bash -l
# usage: sbatch cluster/banksy.sbatch <config> <crc|tonsil|spatch>
#SBATCH --job-name=hdbench_banksy
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=../runs/logs/%x_%j.out
set -euo pipefail
module load python/3.11.9 && source ../venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=8
python scripts/banksy_slide.py "$1" "$2"
