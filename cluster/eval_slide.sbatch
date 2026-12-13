#!/bin/bash -l
# usage: sbatch cluster/eval_slide.sbatch cluster/crc_wholeslide.yaml crc   (or ... tonsil_wholeslide.yaml tonsil)
#SBATCH --job-name=hdbench_eval
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=../runs/logs/%x_%j.out
set -euo pipefail
module load python/3.11.9 && source ../venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python scripts/evaluate_slide.py "$1" "$2"
