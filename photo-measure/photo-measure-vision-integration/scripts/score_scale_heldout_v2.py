"""Score the pre-registered v2 held-out test of the marker scale check (docs/PREREG_MARKER_SCALE.md, v2).

Usage: python scripts/score_scale_heldout_v2.py <run root>
<run root> holds compare_rust_native.py outputs (PM_REFERENCE=1): jitter at scale1.0, scale1.05, scale0.95,
scale1.15, scale0.85, and drift-scale1.0.
"""
from pathlib import Path
import json
import statistics
import sys

MARKER = ("baseline", "blur_noise", "low_texture", "size_outlier")


def load(root, name):
    return {r["case"]: (r["rust"].get("scale_check") or {}) for r in json.load(open(Path(root) / name / "summary.json"))}


def main(root):
    runs = {n: load(root, n) for n in ("scale1.0", "scale1.05", "scale0.95", "scale1.15", "scale0.85", "drift-scale1.0")}
    scales = {"scale1.0": 1.0, "scale1.05": 1.05, "scale0.95": 0.95, "scale1.15": 1.15, "scale0.85": 0.85}
    marker = [c for c in runs["scale1.0"] if c.split("/")[1] in MARKER]
    checked = lambda run: [c for c in marker if run[c].get("verdict") not in (None, "not_checked")]
    false_alarms = [(n, c) for n in ("scale1.0", "drift-scale1.0") for c in runs[n] if runs[n][c].get("verdict") == "inconsistent"]
    missed = [(n, c, runs[n][c].get("verdict")) for n in ("scale1.15", "scale0.85") for c in checked(runs[n])
              if runs[n][c]["verdict"] != "inconsistent"]
    covered = [(n, c, abs(runs[n][c]["ar_to_reference_ratio"] / scales[n] - 1) <= runs[n][c]["verified_within"])
               for n in ("scale1.0", "scale1.05", "scale0.95") for c in checked(runs[n])]
    missing = [c for c in runs["scale1.0"] if c.split("/")[1] == "missing_reference"]
    detected5 = [(n, c) for n in ("scale1.05", "scale0.95") for c in checked(runs[n]) if runs[n][c]["verdict"] == "inconsistent"]
    bounds = [runs["scale1.0"][c]["verified_within"] for c in checked(runs["scale1.0"])]
    checks = [
        ("T1 no false alarm at true scale (jitter and drift)", not false_alarms),
        ("T2 every checked case flagged at 1.15 and 0.85", not missed),
        ("T3 reported bound covers the true error in >=95% of checked runs at 1.00/1.05/0.95",
         bool(covered) and sum(ok for *_, ok in covered) >= 0.95 * len(covered)),
        ("T4 missing_reference is never checked", all(runs["scale1.0"][c].get("verdict") == "not_checked" for c in missing)),
        ("T5 check runs in >=80% of marker cases at true scale (jitter)", len(checked(runs["scale1.0"])) >= 0.8 * len(marker)),
    ]
    print(json.dumps({"marker_cases": len(marker), "checked_at_1.0": len(checked(runs["scale1.0"])),
                      "false_alarms": false_alarms, "missed_gross": missed,
                      "bound_not_covering": [(n, c) for n, c, ok in covered if not ok],
                      "coverage": f"{sum(ok for *_, ok in covered)}/{len(covered)}",
                      "descriptive_5pct_detected": f"{len(detected5)}/{len(checked(runs['scale1.05'])) + len(checked(runs['scale0.95']))}",
                      "median_verified_within_at_1.0": statistics.median(bounds) if bounds else None,
                      "not_checked_at_1.0": {c: runs["scale1.0"][c].get("reason") for c in marker if c not in checked(runs["scale1.0"])}},
                     indent=1))
    for label, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {label}")
    overall = all(ok for _, ok in checks)
    print(f"\nOVERALL: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
