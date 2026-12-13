#!/bin/bash -l
# One array task per tissue tile ("tile"), or the slide-level merge ("stitch").  Use cluster/submit.sh.
#SBATCH --job-name=hdbench
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=../runs/logs/%x_%A_%a.out
set -euo pipefail
eval "${ENV_ACTIVATE:-module load python/3.11.9 && source ../venv/bin/activate}"
export HDF5_USE_FILE_LOCKING=FALSE   # vast/NFS has no POSIX locks
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TF_NUM_INTRAOP_THREADS=$SLURM_CPUS_PER_TASK TF_NUM_INTEROP_THREADS=1
CFG=$1; STEP=$2
if [ "$STEP" = "tile" ]; then
  python -m hdbench tiles "$CFG" --tile "${SLURM_ARRAY_TASK_ID}"
else
  python -m hdbench stitch "$CFG"
fi
