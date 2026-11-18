#!/bin/bash
# Shared guard for Vision Engine jobs on the `research` cluster (Slurm CR_CORE: memory is NOT scheduled).
# Hard cap: RLIMIT_AS via ulimit -v (propagates through srun); preflight refuses a squeezed node.
set -euo pipefail
VE_MEM_CAP_GB=${VE_MEM_CAP_GB:-20}
VE_MIN_AVAIL_GB=${VE_MIN_AVAIL_GB:-10}
avail_gb=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1048576 ))
echo "[$(date -Is)] host=$(hostname) MemAvailable=${avail_gb}G cap=${VE_MEM_CAP_GB}G cpus=${SLURM_CPUS_PER_TASK:-?}"
if [ "$avail_gb" -lt "$VE_MIN_AVAIL_GB" ]; then echo "PREFLIGHT FAIL: only ${avail_gb}G available"; exit 3; fi
ulimit -v $(( VE_MEM_CAP_GB * 1048576 ))
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} PYTHONUNBUFFERED=1
cd /data/vision-engine
. venv/bin/activate
VE() { python -m vision_engine.cli --threads "${SLURM_CPUS_PER_TASK:-8}" "$@"; }
