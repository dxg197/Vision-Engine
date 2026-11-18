"""Spatial core benchmark: wall time + peak RSS of one end-to-end 50k-point register, and a seeded
accuracy sweep (registration recall at stated RRE/RTE thresholds) on synthetic parts.

    python3 scripts/spatial_bench.py --trials 20 --points 50000 --out runs/spatial/bench.json

Each timing trial is a FRESH python3 process that loads two binary PLY files (source written in
millimeters, declared mm; target in meters), registers, builds and validates the result. Wall time
covers load + hash + register + result. Peak RSS is ru_maxrss at the end; "incremental" subtracts
ru_maxrss measured after imports, before loading. The worker imports vision_engine.spatial WITHOUT
running vision_engine/__init__ (which imports torch), so the numbers are the spatial core's own.

Synthetic data only: these numbers say nothing about a real scanner, a real part, or the 8 GB M1.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

WORKER = r"""
import json, resource, sys, time, types
root, src, tgt = sys.argv[1], sys.argv[2], sys.argv[3]
pkg = types.ModuleType('vision_engine'); pkg.__path__ = [root + '/vision_engine']; sys.modules['vision_engine'] = pkg
from vision_engine.spatial import load_cloud, register_clouds
import numpy, scipy.spatial
def maxrss_mib():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024.0 * 1024.0) if sys.platform == 'darwin' else r / 1024.0
base = maxrss_mib()
t0 = time.perf_counter()
s = load_cloud(src, 'mm'); t = load_cloud(tgt, 'm')
t1 = time.perf_counter()
res = register_clouds(s, t, station_id='bench', source_frame='scanner', target_frame='reference')
t2 = time.perf_counter()
print(json.dumps({'wall_s': t2 - t0, 'load_s': t1 - t0, 'register_s': t2 - t1, 'peak_rss_mib': maxrss_mib(),
                  'baseline_rss_mib': base, 'status': res['status'], 'flags': res['quality_flags'],
                  'T': res['T_source_to_target']}))
"""


def _bare_import():
    import types
    pkg = types.ModuleType("vision_engine")
    pkg.__path__ = [os.path.join(ROOT, "vision_engine")]
    sys.modules.setdefault("vision_engine", pkg)


def timing(points: int, trials: int, seed: int) -> dict:
    _bare_import()
    from vision_engine.spatial import synthetic as sy
    from vision_engine.spatial.geometry import random_rotation, rre_deg, rte_m
    from vision_engine.spatial.ingest import write_ply
    rng = np.random.default_rng(seed)
    R, t = random_rotation(rng), rng.uniform(-0.5, 0.5, 3)
    src = (sy.blob(points, seed=seed + 1) + rng.normal(scale=0.0002, size=(points, 3)) - t) @ R
    runs = []
    with tempfile.TemporaryDirectory() as d:
        write_ply(os.path.join(d, "scan_mm.ply"), src * 1000.0)
        write_ply(os.path.join(d, "ref_m.ply"), sy.blob(points, seed=seed + 2))
        for _ in range(trials):
            r = subprocess.run([sys.executable, "-c", WORKER, ROOT, os.path.join(d, "scan_mm.ply"),
                                os.path.join(d, "ref_m.ply")], capture_output=True, text=True, check=True)
            runs.append(json.loads(r.stdout.strip().splitlines()[-1]))
    w = np.array([r["wall_s"] for r in runs])
    peak = np.array([r["peak_rss_mib"] for r in runs])
    inc = np.array([r["peak_rss_mib"] - r["baseline_rss_mib"] for r in runs])
    T = np.array(runs[0]["T"]) if runs[0]["T"] is not None else None
    return {
        "points_per_cloud": points, "trials": trials,
        "wall_s_p50": float(np.percentile(w, 50)), "wall_s_p95": float(np.percentile(w, 95)),
        "wall_s_max": float(w.max()), "load_s_p50": float(np.median([r["load_s"] for r in runs])),
        "register_s_p50": float(np.median([r["register_s"] for r in runs])),
        "peak_rss_mib_max": float(peak.max()), "incremental_rss_mib_max": float(inc.max()),
        "status": sorted({r["status"] for r in runs}),
        "rre_deg": None if T is None else rre_deg(T[:3, :3], R), "rte_mm": None if T is None else 1000 * rte_m(T[:3, 3], t),
    }


def accuracy(n_seeds: int, points: int) -> dict:
    _bare_import()
    from vision_engine.spatial import synthetic as sy
    from vision_engine.spatial.geometry import random_rotation, rre_deg, rte_m
    from vision_engine.spatial.ingest import cloud_from_array
    from vision_engine.spatial.registration import register
    target = cloud_from_array(sy.blob(points, seed=1), "m")
    out = {}
    for name, keep, noise, outl in (("full_noise0.2mm", 1.0, 0.0002, 0.0),
                                    ("partial60_noise0.3mm_outliers5pct", 0.6, 0.0003, 0.05)):
        rows = []
        for s in range(n_seeds):
            rng = np.random.default_rng(1000 + s)
            R, t = random_rotation(rng), rng.uniform(-0.5, 0.5, 3)
            part = sy.blob(points, seed=100 + s)
            if keep < 1:
                part = sy.crop(part, rng.normal(size=3), keep)
            part = part + rng.normal(scale=noise, size=part.shape)
            if outl:
                lo, hi = part.min(0), part.max(0)
                part = np.vstack([part, rng.uniform(lo, hi, size=(int(len(part) * outl), 3))])
            o = register(cloud_from_array((part - t) @ R, "m"), target)
            if o.T is None:
                rows.append((o.status, None, None))
            else:
                rows.append((o.status, rre_deg(o.T[:3, :3], R), rte_m(o.T[:3, 3], t)))
        good = [r for r in rows if r[1] is not None and r[1] <= 2.0 and r[2] <= 0.005]
        wrong_ok = [r for r in rows if r[0] == "ok" and (r[1] is None or r[1] > 2.0 or r[2] > 0.005)]
        out[name] = {"seeds": n_seeds, "recall_rre2deg_rte5mm": len(good) / n_seeds,
                     "status_counts": {k: sum(1 for r in rows if r[0] == k) for k in sorted({r[0] for r in rows})},
                     "wrong_but_ok": len(wrong_ok),
                     "rre_deg_max_of_recovered": max((r[1] for r in good), default=None),
                     "rte_mm_max_of_recovered": max((1000 * r[2] for r in good), default=None)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--points", type=int, default=50000)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--accuracy-seeds", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    rep = {"machine": f"{platform.machine()} {platform.system()} {platform.release()}",
           "cpu_count": os.cpu_count(), "python": platform.python_version(), "numpy": np.__version__,
           "timing": timing(a.points, a.trials, a.seed),
           "accuracy": accuracy(a.accuracy_seeds, 20000) if a.accuracy_seeds else None,
           "note": "synthetic parts only; not the reference 8 GB M1; not a real scanner"}
    try:
        import scipy
        rep["scipy"] = scipy.__version__
    except Exception:
        pass
    txt = json.dumps(rep, indent=2)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main()
