#!/bin/bash -l
# usage: sbatch cluster/slide_maps.sbatch <config> <label>
#SBATCH --job-name=hdbench_slidemaps
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=../runs/logs/%x_%j.out
set -euo pipefail
module load python/3.11.9 && source ../venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE
mkdir -p ../runs/maps
python scripts/slide_maps_extract.py "$1" ../runs/maps/maps_$2.parquet
