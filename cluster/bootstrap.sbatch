#!/bin/bash -l
# usage: sbatch cluster/bootstrap.sbatch <config> <crc|tonsil|spatch>
#SBATCH --job-name=hdbench_boot
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=../runs/logs/%x_%j.out
set -euo pipefail
module load python/3.11.9 && source ../venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=8
python scripts/bootstrap_slide.py "$1" "$2" 1000 500
