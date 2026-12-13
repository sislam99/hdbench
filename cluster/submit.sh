#!/bin/bash -l
# usage (from hdbench/ on the cluster):
#   bash cluster/submit.sh cluster/crc_wholeslide.yaml
#   bash cluster/submit.sh cluster/tonsil_wholeslide.yaml
# Optional: CLUSTER=<name> (multi-cluster sites)  PARTITION=<name>  ACCOUNT=<name>  ENV_ACTIVATE="conda activate hdbench"
set -euo pipefail
CFG=$1
export ENV_ACTIVATE=${ENV_ACTIVATE:-"module load python/3.11.9 && source ../venv/bin/activate"}
eval "$ENV_ACTIVATE"
mkdir -p ../runs/logs
EXTRA=""
[ -n "${CLUSTER:-}" ] && EXTRA="-M $CLUSTER"
[ -n "${PARTITION:-}" ] && EXTRA="$EXTRA --partition=$PARTITION"
[ -n "${ACCOUNT:-}" ] && EXTRA="$EXTRA --account=$ACCOUNT"
N=$(python -m hdbench tiles "$CFG" --list | tail -1)
echo "$CFG: $N tissue tiles"
jid=$(sbatch --parsable $EXTRA --export=ALL --array=0-$((N-1))%20 cluster/run_wholeslide.sbatch "$CFG" tile | cut -d';' -f1)
sid=$(sbatch --parsable $EXTRA --export=ALL --dependency=afterok:$jid --mem=64G --cpus-per-task=8 --time=06:00:00 \
      cluster/run_wholeslide.sbatch "$CFG" stitch | cut -d';' -f1)
echo "tiles: job $jid   stitch: job $sid   (squeue -u $USER to watch; rerun this script to resume failed tiles)"
