#!/bin/bash
#SBATCH -J ve_cifar_m
#SBATCH -p compute
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -o /data/vision-engine/runs/logs/%x_%j.log
#SBATCH -t 10:00:00
source /data/vision-engine/scripts/cluster/common.sh
VE cifar --models pe_gadtrn_m --seeds 11 --epochs 40 --out runs/cifar40
