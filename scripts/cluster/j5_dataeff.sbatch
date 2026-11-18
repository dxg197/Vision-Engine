#!/bin/bash
#SBATCH -J ve_dataeff
#SBATCH -p compute
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -o /data/vision-engine/runs/logs/%x_%j.log
#SBATCH -t 10:00:00
source /data/vision-engine/scripts/cluster/common.sh
# Data efficiency: same recipe, 5% and 10% of CIFAR-10 training data.
for n in 2500 5000; do
  VE cifar --models pe_gadtrn_s cnn_w64 --seeds 11 --epochs 60 --max-train $n --out runs/dataeff_$n
done
