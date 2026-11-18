#!/bin/bash
#SBATCH -p compute
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -o /data/vision-engine/runs/logs/%x_%j.log
#SBATCH -t 12:00:00
# Generic arm: sbatch -J NAME --export=ALL,MODELS="pure_s",SEEDS="11",OUT=runs/cifar40 jarm.sbatch
source /data/vision-engine/scripts/cluster/common.sh
VE cifar --models $MODELS --seeds $SEEDS --epochs ${EPOCHS:-40} --out ${OUT:-runs/cifar40}
