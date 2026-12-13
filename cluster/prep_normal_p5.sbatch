#!/bin/bash -l
#SBATCH --job-name=hdbench_prep
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=../runs/logs/%x_%j.out
set -euo pipefail
module load python/3.11.9 && source ../venv/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE
D=../data/normal_p5; S=$D/Visium_HD_Human_Colon_Normal_P5
mkdir -p $S && cd $S
tar -xzf ../Visium_HD_Human_Colon_Normal_P5_spatial.tar.gz
tar -xzf ../Visium_HD_Human_Colon_Normal_P5_binned_outputs.tar.gz --wildcards \
  '*square_002um/filtered_feature_bc_matrix.h5' '*square_002um/spatial/*' '*square_008um/filtered_feature_bc_matrix.h5' '*square_008um/spatial/*'
cd - >/dev/null
python scripts/sc_reference_generic.py P5NAT $D/reference_10x/flex $D/reference_10x/SingleCell_MetaData.csv.gz \
  $D/reference_10x/sc_tf_by_type.csv ../data/collectri_human.csv
echo PREP-DONE
