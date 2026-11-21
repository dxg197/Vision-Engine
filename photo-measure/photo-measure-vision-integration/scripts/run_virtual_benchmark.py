"""Run the deterministic, truth-separated virtual-world measurement benchmark."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

# Bound native threading before importing numerical libraries. Callers may
# explicitly override these values; runtime identity is retained in results.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from photo_measure_vision.virtual_benchmark import DEFAULT_SCENARIOS, run_case, write_suite_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "local-output" / "virtual-world")
    parser.add_argument("--scenarios", nargs="+", choices=DEFAULT_SCENARIOS, default=list(DEFAULT_SCENARIOS))
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=426)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--camera-path", choices=("line", "handheld"), default="line")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero if any targeted case fails; retain all results")
    args = parser.parse_args()
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Each scenario may be requested only once")
    import cv2
    cv2.setNumThreads(1)
    cv2.setRNGSeed(args.seed % (2**31 - 1))
    started, cases = time.monotonic(), []
    for scenario in args.scenarios:
        print(json.dumps({"event": "starting", "scenario": scenario}), flush=True)
        case = run_case(args.output / scenario, scenario, frame_count=args.frames,
                        width=args.width, height=args.height, seed=args.seed,
                        camera_path=args.camera_path)
        cases.append(case)
        write_suite_summary(args.output, cases, total_seconds=round(time.monotonic()-started, 3))
        metrics = case["metrics"]
        print(json.dumps({"event": "evaluated", "scenario": scenario, "decision": case["decision"],
            "status": case["status"], "points": metrics["sparse_points"],
            "baseline_relative_error": metrics["baseline_relative_error"],
            "median_object_depth_error_m": metrics["object_depth_absolute_error_m"]["median"],
            "failed_checks": case["failed_checks"]}), flush=True)
    summary = write_suite_summary(args.output, cases, total_seconds=round(time.monotonic()-started, 3))
    print(json.dumps({"output": str(args.output.resolve()), "counts": summary["counts"],
                      "total_seconds": summary["total_seconds"]}), flush=True)
    return 1 if args.strict and summary["counts"]["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
