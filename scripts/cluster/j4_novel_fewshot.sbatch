#!/bin/bash
#SBATCH -J ve_novel
#SBATCH -p compute
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -o /data/vision-engine/runs/logs/%x_%j.log
#SBATCH -t 10:00:00
source /data/vision-engine/scripts/cluster/common.sh
# Backbones see ONLY classes 0-4; few-shot is measured on the UNSEEN classes 5-9.
VE cifar --models pe_gadtrn_s cnn_w64 --seeds 11 --epochs 40 --classes 0 1 2 3 4 --out runs/novel
for bb in pe_gadtrn_s cnn_w64; do
  VE fewshot --backbone $bb --ckpt runs/novel/${bb}_seed11.pt --classes 5 6 7 8 9 \
     --shots 1 5 10 20 --episodes 10 --n-test 5000 --out runs/novel/fewshot_${bb}.json
done
