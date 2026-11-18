#!/bin/bash
#SBATCH -J ve_inspect
#SBATCH -p compute
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -o /data/vision-engine/runs/logs/%x_%j.log
#SBATCH -t 10:00:00
source /data/vision-engine/scripts/cluster/common.sh
# Inspection pipeline on the synthetic surrogate (smoke-level evidence only), random-init and CIFAR-init
VE inspect --synthetic --size 64 --max-train 40 --backbones pe_gadtrn_s cnn_w64 --methods segmenter memory --steps 1500 --out runs/inspect_synth
VE inspect --synthetic --size 64 --max-train 40 --backbones pe_gadtrn_s --methods memory --ckpt runs/cifar40/pe_gadtrn_s_seed11.pt --out runs/inspect_synth_cifarinit
VE inspect --synthetic --size 64 --max-train 40 --backbones cnn_w64 --methods memory --cnn-ckpt runs/cifar40/cnn_w64_seed11.pt --out runs/inspect_synth_cifarinit
# Deployment: export the trained model, verify NumPy parity, time the torch-free runtime
VE export --ckpt runs/cifar40/pe_gadtrn_s_seed11.pt --out runs/pe_gadtrn_s_seed11.npz
python - <<'PY'
import time, numpy as np
from vision_engine.export import NumpyPEGADTRN
rt = NumpyPEGADTRN("runs/pe_gadtrn_s_seed11.npz")
for b in (1, 64):
    x = np.random.default_rng(0).standard_normal((b, 3, 32, 32)).astype(np.float32)
    rt.logits(x); t = time.perf_counter(); [rt.logits(x) for _ in range(10)]
    print(f"numpy runtime batch={b}: {(time.perf_counter()-t)/10*1000/b:.3f} ms/image")
PY
