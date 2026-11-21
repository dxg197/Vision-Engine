"""Score the pre-registered bug-fix regression test (docs/PREREG_BUGFIX_REGRESSION.md).

Usage: python scripts/score_bugfix_regression.py <run root>
<run root> holds compare_rust_native.py outputs {old,new}-{jitter,drift,none}.
"""
from pathlib import Path
import json
import sys

TEXTURED = ("baseline", "blur_noise", "size_outlier")
GATES = ("pure_rotation", "missing_reference")


def load(root, name):
    return {r["case"]: r["rust"] for r in json.load(open(Path(root) / name / "summary.json"))}


def pooled_off(rows):
    rows = [r for r in rows if r.get("off_surface_gt_50mm") is not None]
    den = sum(r["released"] for r in rows)
    return sum(r["off_surface_gt_50mm"] * r["released"] for r in rows) / den if den else None


def median(v):
    v = sorted(v)
    n = len(v)
    return None if not n else (v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2)


def main(root):
    verdicts, summary = [], {}
    for noise in ("jitter", "drift", "none"):
        old, new = load(root, f"old-{noise}"), load(root, f"new-{noise}")
        assert old.keys() == new.keys()
        gates = all(old[c]["status"] == new[c]["status"] for c in old if c.split("/")[1] in GATES)
        both = [c for c in old if c.split("/")[1] in TEXTURED and old[c]["status"] == new[c]["status"] == "reconstructed"]
        off_old, off_new = pooled_off([old[c] for c in both]), pooled_off([new[c] for c in both])
        med = lambda run: median([run[c]["object_median_mm"] for c in both if run[c].get("object_median_mm") is not None])
        m_old, m_new = med(old), med(new)
        pts_old, pts_new = sum(old[c]["released"] for c in both), sum(new[c]["released"] for c in both)
        harmed = [(c, old[c]["object_median_mm"], new[c]["object_median_mm"]) for c in both
                  if None not in (old[c].get("object_median_mm"), new[c].get("object_median_mm"))
                  and new[c]["object_median_mm"] > old[c]["object_median_mm"] + max(2.0, 0.25 * old[c]["object_median_mm"])]
        status_changes = [(c, old[c]["status"], new[c]["status"]) for c in old if old[c]["status"] != new[c]["status"]]
        summary[noise] = dict(both=len(both), off_old=off_old, off_new=off_new, median_obj_old=m_old,
                              median_obj_new=m_new, points_old=pts_old, points_new=pts_new,
                              harmed=harmed, status_changes=status_changes)
        verdicts += [
            (noise, "B1 safety gates unchanged", gates),
            (noise, "B2 pooled off-surface share not worse by > 1 point",
             None not in (off_old, off_new) and off_new <= off_old + 0.01),
            (noise, "B3 median object error <= 1.1 x old + 0.5 mm",
             None not in (m_old, m_new) and m_new <= 1.1 * m_old + 0.5),
            (noise, "B5 released points >= 90% of old", pts_new >= 0.9 * pts_old),
        ]
        if noise == "none":
            verdicts.append((noise, "B4 exact poses: no case worse by > max(2 mm, 25%)", not harmed))
    print(json.dumps(summary, indent=1, default=str))
    for noise, label, ok in verdicts:
        print(f"{'PASS' if ok else 'FAIL'}  [{noise}] {label}")
    overall = all(ok for *_, ok in verdicts)
    print(f"\nOVERALL: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
