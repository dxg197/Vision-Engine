"""Score the pre-registered held-out test of the marker scale check (docs/PREREG_MARKER_SCALE.md).

Usage: python scripts/score_scale_heldout.py <run root>
<run root> holds compare_rust_native.py outputs scale1.0, scale1.05, scale0.95 (jitter, PM_REFERENCE=1)
and, descriptive only, drift-scale1.0.
"""
from pathlib import Path
import json
import statistics
import sys

CHECKABLE = ("baseline", "blur_noise", "low_texture", "size_outlier")


def load(root, name):
    return {r["case"]: (r["rust"].get("scale_check") or {}) for r in json.load(open(Path(root) / name / "summary.json"))}


def main(root):
    true, big, small = (load(root, n) for n in ("scale1.0", "scale1.05", "scale0.95"))
    checkable = [c for c in true if c.split("/")[1] in CHECKABLE]
    missing = [c for c in true if c.split("/")[1] == "missing_reference"]
    checked = [c for c in checkable if true[c].get("verdict") != "not_checked"]
    errors = [abs(true[c]["ar_to_reference_ratio"] - 1) for c in checked]
    false_alarms = [c for c in true if true[c].get("verdict") == "inconsistent"]
    missed = [(n, c, run[c].get("verdict")) for n, run in (("1.05", big), ("0.95", small))
              for c in run if c.split("/")[1] in CHECKABLE and run[c].get("verdict") not in ("inconsistent", "not_checked")]
    checks = [
        ("S1 no false alarm at true scale", not false_alarms),
        ("S2 every checked case flagged at 1.05 and 0.95", not missed),
        ("S3 check runs in >=90% of marker cases at true scale", len(checked) >= 0.9 * len(checkable)),
        ("S4 missing_reference is never checked", all(true[c].get("verdict") == "not_checked" for c in missing)),
        ("S5 median |ratio-1| <= 0.75% at true scale", bool(errors) and statistics.median(errors) <= 0.0075),
    ]
    print(json.dumps({"checkable": len(checkable), "checked": len(checked), "false_alarms": false_alarms,
                      "missed": missed, "median_abs_error": statistics.median(errors) if errors else None,
                      "max_abs_error": max(errors) if errors else None,
                      "not_checked": {c: true[c].get("reason") for c in checkable if c not in checked}}, indent=1))
    drift = Path(root) / "drift-scale1.0" / "summary.json"
    if drift.exists():
        d = load(root, "drift-scale1.0")
        flagged = [c for c in d if d[c].get("verdict") == "inconsistent"]
        print("descriptive: drift noise at true scale flagged inconsistent:", len(flagged), flagged)
    for label, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {label}")
    overall = all(ok for _, ok in checks)
    print(f"\nOVERALL: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
