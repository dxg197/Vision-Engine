#!/bin/bash
#SBATCH -p compute
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -o /data/vision-engine/runs/logs/%x_%j.log
#SBATCH -t 12:00:00
# sbatch -J ve_st_r18 --export=ALL,BACKBONE=resnet18_in,ARGS="" jstation.sbatch
source /data/vision-engine/scripts/cluster/common.sh
python scripts/station_bench.py --threads 8 --data data/visa --backbone $BACKBONE ${ARGS:-}
