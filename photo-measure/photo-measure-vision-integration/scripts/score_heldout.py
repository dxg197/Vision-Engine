"""Score the pre-registered held-out test (docs/PREREG_POINT_VERIFICATION.md).

Usage: python scripts/score_heldout.py <heldout-root>
where <heldout-root> holds seed<seed>-<path>/<scenario>/ case directories.
"""
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_surface_distance import load_truth, point_errors  # noqa: E402

TEXTURED = ("baseline", "size_outlier", "blur_noise")
RECONSTRUCTING = TEXTURED + ("low_texture",)
RETAKE = ("pure_rotation", "missing_reference")


def surface_errors(report, truth_frames, which):
    view = dict(report, points=report[which]) if which != "all" else dict(
        report, points=report["points"] + report.get("withheld_points", []))
    return np.array([row["err"] for row in point_errors(view, truth_frames)]) if view["points"] else np.array([])


def main(root):
    root = Path(root)
    rows, failures, pooled_bad, pooled_n = [], [], 0, 0
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        for scenario in RECONSTRUCTING + RETAKE:
            case = run / scenario
            evaluation = json.loads((case / "evaluation.json").read_text())
            report = json.loads((case / "reconstruction.json").read_text())
            name = f"{run.name}/{scenario}"
            if scenario in RETAKE:
                if evaluation["status"] != "retake":
                    failures.append(f"C4 {name}: status {evaluation['status']}")
                rows.append((name, evaluation["status"], "", "", "", "", "", ""))
                continue
            _, truth_frames = load_truth(case)
            before = surface_errors(report, truth_frames, "all")
            after = surface_errors(report, truth_frames, "points")
            metrics = evaluation["metrics"]
            depth = metrics["object_depth_absolute_error_m"]
            spans = [o["visible_feature_span"]["relative_error"] for o in metrics["objects"] if o["visible_feature_span"]]
            eligible = evaluation["measurement_eligible"]
            # "Before" official median: score all points with the official evaluator.
            from photo_measure_vision.virtual_benchmark import evaluate_reconstruction
            truth = json.loads((case / "truth" / "truth.json").read_text())
            for frame in truth["frames"]:
                arrays = np.load(case / "truth" / f"frame-{frame['frame_index']:03d}.npz", allow_pickle=False)
                frame["depth_z_m"], frame["instance_labels"] = arrays["depth_z_m"], arrays["instance_labels"]
            everything = dict(report, points=report["points"] + report.get("withheld_points", []), withheld_points=[])
            before_depth = evaluate_reconstruction(everything, truth)["metrics"]["object_depth_absolute_error_m"]
            bad_after = int(np.sum(after > .05)) if len(after) else 0
            pooled_bad += bad_after
            pooled_n += len(after)
            share = bad_after / len(after) if len(after) else 0.0
            if len(after) and share > .03:
                failures.append(f"C1 {name}: {share:.1%} released points > 50 mm off-surface")
            if scenario in TEXTURED:
                if len(after) and after.max() > .1:
                    failures.append(f"C2 {name}: worst released point {1000*after.max():.0f} mm off-surface")
                if depth["maximum"] is not None and depth["maximum"] > .1:
                    failures.append(f"C3 {name}: official max object depth error {1000*depth['maximum']:.0f} mm")
                if not eligible:
                    failures.append(f"C5 {name}: not measurement-eligible")
                if spans and max(spans) > .03:
                    failures.append(f"C6 {name}: visible span error {max(spans):.1%}")
            if depth["median"] is not None and before_depth["median"] is not None and depth["median"] > before_depth["median"] + .002:
                failures.append(f"C3 {name}: median object depth error {1000*depth['median']:.1f} mm vs before {1000*before_depth['median']:.1f} mm")
            rows.append((name, evaluation["status"], f"{len(after)}/{len(before)}",
                         f"{np.mean(before > .05):.1%} -> {share:.1%}",
                         f"{1000*before.max():.0f} -> {1000*after.max():.0f}" if len(after) else f"{1000*before.max():.0f} -> -",
                         f"{1000*before_depth['median']:.1f} -> {1000*depth['median']:.1f}" if depth["median"] is not None else "-",
                         f"{1000*before_depth['maximum']:.0f} -> {1000*depth['maximum']:.0f}" if depth["maximum"] is not None else "-",
                         f"{max(spans):.1%}" if spans else "-"))
    pooled = pooled_bad / pooled_n if pooled_n else 0.0
    if pooled > .01:
        failures.append(f"C1 pooled: {pooled:.2%} released points > 50 mm off-surface")
    header = ("case", "status", "released/all", "off-surface>50mm", "worst mm", "obj median mm", "obj max mm", "span err")
    widths = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
    for row in [header] + rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))
    print(f"\npooled released off-surface>50mm: {pooled_bad}/{pooled_n} = {pooled:.2%}")
    print("\nRESULT:", "ALL CRITERIA MET" if not failures else "FAILED")
    for failure in failures:
        print("  -", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main(sys.argv[1]))
