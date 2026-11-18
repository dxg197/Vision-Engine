#!/bin/bash
#SBATCH -J ve_cifar_norot
#SBATCH -p compute
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -o /data/vision-engine/runs/logs/%x_%j.log
#SBATCH -t 10:00:00
source /data/vision-engine/scripts/cluster/common.sh
VE cifar --models pe_gadtrn_s_norot --seeds 11 17 23 --epochs 40 --out runs/cifar40
