#!/bin/bash -l
# usage: sbatch cluster/epi_edge.sbatch <config> <label>
#SBATCH --job-name=hdbench_edge
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=../runs/logs/%x_%j.out
set -euo pipefail
module load python/3.11.9 && source ../venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE
mkdir -p ../runs/edge
python scripts/epithelial_edge.py "$1" "$2" ../runs/edge/edge_$2.parquet
