"""Summarise CIFAR run records (runs/<dir>/<name>_seed<k>.json) with their RAM footprint.

    python scripts/summarize_runs.py runs/v44pilot10 runs/cifar40

Prints one row per (model, epochs): params, peak int8 KB (footprint.peak_activation_values), peak with residual stream
(v44.peak_activation_values_resid), MMACs, best EMA accuracy mean +- sd over seeds, seeds, train seconds.

If Sensor Intelligence's arena planner is present (VE_PLANNER, default /shared/sensor_intel/code/ggsi/bench/memory.py on
`research`), two more columns: `plan` = planned peak elements of the op trace with every buffer freed after its last use
(params/buffers excluded as flash), and `plan*` = the same after `v44.fold_rotations_` (exact inference fold of the
Givens rotation into A and B; what export.py deploys). `plan*` is the RAM column to compare architectures on.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _planner():
    import importlib.util
    path = os.environ.get("VE_PLANNER", "/shared/sensor_intel/code/ggsi/bench/memory.py")
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("si_memory", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.peak_live


def planned_kb(name, peak_live):
    """(planned, planned after rotation fold) in KB at 32 px, batch 1; NaN when the planner is unavailable."""
    import torch
    from vision_engine.cli import _backbone
    from vision_engine.v44 import fold_rotations_
    if peak_live is None:
        return float("nan"), float("nan")
    m = _backbone(name, 32).eval(); x = torch.randn(1, 3, 32, 32)
    p1 = peak_live(m, x, exclude=list(m.parameters()) + list(m.buffers()))["planned_elems"]
    fold_rotations_(m)
    p2 = peak_live(m, x, exclude=list(m.parameters()) + list(m.buffers()))["planned_elems"]
    return p1 / 1024, p2 / 1024


def main(dirs):
    from vision_engine.v44 import footprint_row
    peak_live = _planner()
    groups = defaultdict(list)
    for d in dirs:
        for f in sorted(Path(d).glob("*_seed*.json")):
            try:
                r = json.loads(f.read_text())
            except Exception:
                continue
            if "best_acc" in r:
                groups[(d, r["name"], r["epochs"])].append(r)
    cache = {}
    print(f"{'dir':16s} {'model':20s} {'ep':>3s} {'params':>8s} {'KB':>5s} {'KB+res':>6s} {'plan':>5s} {'plan*':>5s} "
          f"{'MMAC':>6s} {'best acc':>16s} {'final':>7s} {'seeds':>12s} {'s/run':>6s}")
    for (d, name, ep), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        if name not in cache:
            try:
                cache[name] = footprint_row(name)
                cache[name]["plan"], cache[name]["plan_fold"] = planned_kb(name, peak_live)
            except Exception:  # unknown model name
                cache[name] = {"params": rs[0]["params"], "peak_kb": float("nan"), "peak_resid_kb": float("nan"),
                               "macs": float("nan"), "plan": float("nan"), "plan_fold": float("nan")}
        fp = cache[name]
        acc = np.array([r["best_acc"] for r in rs]) * 100
        fin = np.array([r["final"]["acc"] for r in rs]) * 100
        seeds = ",".join(str(r["seed"]) for r in rs)
        sd = f"{acc.std(ddof=1):.2f}" if len(rs) > 1 else "  -  "
        print(f"{Path(d).name:16s} {name:20s} {ep:3d} {fp['params']:8,d} {fp['peak_kb']:5.0f} {fp['peak_resid_kb']:6.0f} "
              f"{fp['plan']:5.0f} {fp['plan_fold']:5.0f} "
              f"{fp['macs'] / 1e6:6.2f} {acc.mean():8.2f} +- {sd:>5s} {fin.mean():7.2f} {seeds:>12s} "
              f"{np.mean([r['train_seconds'] for r in rs]):6.0f}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["runs/cifar40"])
