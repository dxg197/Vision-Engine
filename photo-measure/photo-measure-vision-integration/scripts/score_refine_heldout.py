"""Score the pre-registered held-out test of AR-pose refinement (docs/PREREG_POSE_REFINEMENT.md).

Usage:
  python scripts/score_refine_heldout.py <run root>

<run root> holds four compare_rust_native.py outputs, each with summary.json:
  jitter-refine, jitter-norefine, drift-refine, drift-norefine
"""
from pathlib import Path
import json
import sys

TEXTURED = ("baseline", "blur_noise", "size_outlier")
GATES = ("pure_rotation", "missing_reference")


def load(root, name):
    return {row["case"]: row["rust"] for row in json.load(open(Path(root) / name / "summary.json"))}


def pooled_off(rows):
    """Released-point-weighted share of points more than 50 mm off every true surface."""
    num = sum(r["off_surface_gt_50mm"] * r["released"] for r in rows if r.get("off_surface_gt_50mm") is not None)
    den = sum(r["released"] for r in rows if r.get("off_surface_gt_50mm") is not None)
    return num / den if den else None, den


def median(values):
    values = sorted(values)
    n = len(values)
    return None if not n else (values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2)


def main(root):
    results, verdicts = {}, []
    for noise in ("jitter", "drift"):
        on, off = load(root, f"{noise}-refine"), load(root, f"{noise}-norefine")
        assert on.keys() == off.keys(), "refine and no-refine runs cover different cases"
        textured = [c for c in on if c.split("/")[1] in TEXTURED]
        both = [c for c in textured if on[c]["status"] == off[c]["status"] == "reconstructed"]
        gates_same = all(on[c]["status"] == off[c]["status"] for c in on if c.split("/")[1] in GATES)
        status_changes = [(c, off[c]["status"], on[c]["status"]) for c in on if on[c]["status"] != off[c]["status"]]
        attempted = [c for c in on if (on[c].get("refinement") or {}).get("attempted")]
        accepted = [c for c in attempted if on[c]["refinement"].get("accepted")]
        off_on, n_on = pooled_off([on[c] for c in both])
        off_off, n_off = pooled_off([off[c] for c in both])
        med_on = median([on[c]["object_median_mm"] for c in both if on[c].get("object_median_mm") is not None])
        med_off = median([off[c]["object_median_mm"] for c in both if off[c].get("object_median_mm") is not None])
        harmed = [(c, off[c]["object_median_mm"], on[c]["object_median_mm"]) for c in both
                  if None not in (on[c].get("object_median_mm"), off[c].get("object_median_mm"))
                  and on[c]["object_median_mm"] > off[c]["object_median_mm"] + max(5.0, 0.25 * off[c]["object_median_mm"])]
        spans = [on[c]["span_error_max"] for c in both if on[c].get("span_error_max") is not None]
        results[noise] = dict(cases=len(on), textured_both_reconstructed=len(both), status_changes=status_changes,
                              gates_unchanged=gates_same, attempted=len(attempted), accepted=len(accepted),
                              pooled_off_refined=off_on, pooled_off_unrefined=off_off, points_refined=n_on,
                              points_unrefined=n_off, median_object_mm_refined=med_on,
                              median_object_mm_unrefined=med_off, harmed_cases=harmed,
                              max_span_error_refined=max(spans) if spans else None)
        r = results[noise]
        checks = [("R1 safety gates unchanged", gates_same)]
        checks.append(("R2 refinement accepted in >=90% of attempts",
                       bool(attempted) and len(accepted) >= 0.9 * len(attempted)))
        checks.append(("R5 no case harmed (object median > unrefined + max(5 mm, 25%))", not harmed))
        if noise == "jitter":
            checks.append(("R3 pooled off-surface share <= 5% and <= half of unrefined",
                           off_on is not None and off_off is not None and off_on <= 0.05 and off_on <= 0.5 * off_off))
            checks.append(("R4 median of per-case object median error <= 10 mm",
                           med_on is not None and med_on <= 10.0))
            checks.append(("R6 max visible-span relative error <= 3%",
                           r["max_span_error_refined"] is not None and r["max_span_error_refined"] <= 0.03))
        else:
            checks.append(("R7 drift: pooled off-surface share not worse by more than 1 point",
                           off_on is not None and off_off is not None and off_on <= off_off + 0.01))
        for label, ok in checks:
            verdicts.append((noise, label, ok))
    print(json.dumps(results, indent=1, default=str))
    print()
    for noise, label, ok in verdicts:
        print(f"{'PASS' if ok else 'FAIL'}  [{noise}] {label}")
    overall = all(ok for _, _, ok in verdicts)
    print(f"\nOVERALL: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
