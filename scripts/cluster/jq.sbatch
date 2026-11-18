#!/bin/bash
#SBATCH -p compute
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -o /data/vision-engine/runs/logs/%x_%j.log
#SBATCH -t 4:00:00
source /data/vision-engine/scripts/cluster/common.sh
python scripts/actquant_eval.py --threads 8 --models $MODELS --seeds $SEEDS --out ${OUT:-runs/actquant.json} ${EXTRA:-}
