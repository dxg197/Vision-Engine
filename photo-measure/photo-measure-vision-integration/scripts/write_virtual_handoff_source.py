"""Create the virtual-lab handoff prose from the recorded benchmark results."""
from pathlib import Path
import argparse
import json

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/VIRTUAL_LAB_HANDOFF.md")
    args = parser.parse_args()
    summary = json.loads((args.results / "benchmark.json").read_text())
    cases = summary["cases"]
    names = {"baseline": "Equal boxes", "size_outlier": "Wider object", "blur_noise": "Blur and noise",
             "low_texture": "Low texture", "pure_rotation": "Rotation only", "missing_reference": "Missing reference"}
    rows = []
    for case in cases:
        metric = case["metrics"]
        depth = metric["object_depth_absolute_error_m"]["median"]
        baseline = metric["baseline_relative_error"]
        if case["status"] == "retake":
            finding = "Measurements withheld; " + ("expected rejection" if case["expectation"] == "retake_required" else "exploratory degradation case")
        else:
            depth_text = f"{depth*1000:.2f} mm median supported-point depth error" if depth is not None else "No supported object depth metric"
            baseline_text = f"{baseline*100:.2f}% baseline error" if baseline is not None else "baseline error unavailable"
            finding = f"{metric['registered_frames']}/{metric['input_frames']} views; {metric['sparse_points']} points; {baseline_text}; {depth_text}"
        rows.append(f"| {names[case['scenario']]} | {case['decision'].upper()}: {case['status']} | {finding} |")
    failures = [case for case in cases if case["decision"] == "fail"]
    depth_rows = []
    for case in cases:
        errors = case["metrics"]["object_depth_absolute_error_m"]
        if errors["median"] is not None:
            depth_rows.append(f"| {names[case['scenario']]} | {errors['median']*1000:.2f} / {errors['p90']*1000:.2f} / {errors['maximum']*1000:.2f} mm | {errors['count']} scored points; measurement_eligible = {case['measurement_eligible']} |")
    failure_text = ("The following development targets failed: " + "; ".join(
        f"{case['scenario']} ({', '.join(case['failed_checks'])})" for case in failures) +
        ". These failures remain in the evidence and must guide the next implementation work.") if failures else (
        "All targeted cases passed in this controlled run. The blur/noise and low-texture cases were exploratory and do not contribute a pass verdict.")
    source = """# Diamond Virtual Lab and License Handoff

Version 0.2.1 for the Diamond development team and Claude Code

## Product decision

Keep the app free for personal use and for a company's own operations. Require a separate written license when another party wants to resell it, embed its implementation in a paid product, white-label it, or sell hosted access to its measurement functionality. The proposed label is Free Personal and Internal Business Use License. Calling this only non-commercial would obscure the intended permission for company use.

This release adds a working virtual-world validation harness to the existing 3D scan development package. It retains the local reconstruction app, calibrated iOS and Android capture source, still-image modes, Vision bridge, and earlier spatial handoff. The reconstruction algorithm has not been changed to make the new benchmark pass. Native compilation, physical device measurement qualification, and the production Diamond/Vision connection remain development work.

The tests found a material accuracy weakness: the low-texture scan was accepted despite large errors, and even the baseline scene retained a few badly reconstructed points. The current measurement_eligible flag means the existing geometric checks passed; it does not establish that every point is reliable. Stronger point-level uncertainty and scan-acceptance checks are the next priority before inspection release.

## Rendering and perception

A renderer starts from a known scene and camera, then produces pixels. The measurement app starts from those pixels and calibration, estimates the camera motion, and recovers visible geometry. A virtual world is therefore a useful controlled laboratory: its true dimensions, camera path, depth, and object identities are available to an independent evaluator.

The moving-camera method still requires useful translation, overlap, stationary objects, and image features that can be tracked. One verified reference supplies scale to the connected reconstruction. Other objects may occupy different depths. Unknown and unseen surfaces remain unknown.

## Implemented virtual world

The new renderer creates three actual six-faced boxes, a floor, a back wall, and a 200 mm ArUco reference. Nominal boxes measure 220 by 300 by 180 mm and are positioned at different depths. The wider-object case changes the third box's width to 286 mm. A translating virtual camera moves through a 440 mm baseline and records eight 640 by 426 views. Camera intrinsics match those exact rasters.

The renderer applies perspective textures and a metric depth buffer. It handles visibility and occlusion between its finite surfaces. This is a controlled geometric raster simulation with simple face shading, not a photorealistic game engine. It does not simulate rolling shutter, autofocus, lens distortion, transparent materials, physically based lighting, or independently moving objects.

![Rendered inputs from two virtual scenes. Their exact geometry is retained separately for scoring; the full result figure and error tables are included in the package.](../examples/virtual_world_doc_preview.png)

## Preventing answer leakage

The exported inputs/ directory contains only RGB frames, frame indexes, timestamps, orientation flags, exact intrinsics, and the known reference specification. Ground-truth poses, metric depth maps, object labels, and dimensions are saved separately under truth/. The reconstruction entry point uses an explicit allowlist and rejects unexpected truth fields.

The benchmark completes the real RGB reconstruction before loading the truth directory. It does not provide perfect simulator poses, segmentation masks, or depth to the estimator. Such inputs would bypass parts of the system being tested. A future test of native AR pose import must be labeled as a different test path.

The evaluator measures errors directly in the reference-marker coordinate system. It performs no fitted rotation, translation, or scale alignment to the answer. This prevents a scale error from disappearing behind a favorable alignment score. True object labels are used only after inference to score observations on the visible object surfaces.

## Recorded six-scene evaluation

The following development targets were fixed before the first suite run: at least 50 reconstructed points, at least 75 percent of views registered, no more than 10 percent camera-baseline error, camera-center RMSE no more than 75 mm, and median object-point depth error no more than 25 mm with at least ten scored object points. These are deliberately initial engineering targets, not customer tolerances, an advertised accuracy specification, or release certification.

| Scene | Outcome | Observation |
| --- | --- | --- |
""" + "\n".join(rows) + "\n\n" + failure_text + f"""

The recorded suite took {summary['total_seconds']:.1f} seconds in this execution environment, including rendering and evaluation. That time is not a mobile performance measurement. Exact case timings, source/runtime identity, targets, input and truth hashes, and individual checks are in benchmark.json. The CSV and BENCHMARK.md are easier to inspect, and every case preserves its inputs, truth, reconstruction, and evaluation files.

### Error tails and acceptance weakness

| Scene | Median / 90th percentile / maximum depth error | Support and acceptance |
| --- | --- | --- |
""" + "\n".join(depth_rows) + """

The low-texture scene's median error was about 54 mm and its worst scored point exceeded 2 m, yet the app returned measurement_eligible = true. Even the baseline scene's worst scored point was about 482 mm from the true depth. Passing a median-error target therefore does not establish per-point reliability. The low-texture case was exploratory, so it is not retrospectively relabeled as a failed preregistered test; the observed acceptance weakness is nonetheless a release-relevant finding.

Add per-point uncertainty and robust outlier checks, track/coverage diagnostics, and scan-level rejection before treating measurements as inspection evidence. Freeze new acceptance criteria before the next evaluation and test them on held-out scenes and physical captures. Do not hard-code this simulator's answers or tune a point-count cutoff merely to make these six cases pass.

Depth error is evaluated only at reconstructed points that have valid visible object-surface truth. It excludes the marker, environmental surfaces, and mixed object-boundary pixels. Each point receives equal weight regardless of track length. This measures the accuracy of supported points; it does not measure unobserved surfaces or establish full object dimensions. Per-object observed-feature spans are also recorded and expressly labeled partial.

A passed rotation-only or missing-reference case means the app correctly requested a retake and withheld measurements. Low texture and blur/noise are exploratory cases without a pass threshold. They can reveal limitations even when the renderer itself is functioning correctly.

## Inspection validation

The wider-object scene checks geometric recovery. No automatic defect classifier is evaluated in this six-case suite, and simulator object labels are never substituted for actual Vision detections. To test the complete inspection product, add the actual Vision instance model, then score object detection/association and defect decisions separately from reconstruction.

Extend the virtual scenarios with missing components, deformations, scratches, acceptable manufacturing variation, shadows, partial occlusion, and multiple identical items. Reserve unseen shapes, textures, camera paths, and seeds for evaluation. Record missed defects, false alarms, object association errors, dimensional error, scan rejection, and false acceptance of invalid measurements. A whole batch sharing the same defect still needs an approved reference or explicit rule.

After the controlled renderer, use a physically based renderer such as Blender to export rendered images and separate depth/object-label passes. Preserve the same inputs/truth boundary. Blender documents depth, world position, and object-index outputs; its depth convention must be checked and converted to this benchmark's optical-axis depth when needed. This release does not install or execute Blender, Unity, Unreal, or Omniverse.

Finish with real objects of independently measured dimensions, representative phones, and repeated captures. Synthetic success cannot establish physical accuracy, reflective/transparent-surface behavior, or a validated manufacturing defect verdict.

## Run and extend

From photo-measure-vision-integration, install the existing spatial requirements and run:

```bash
python -m pip install -r requirements-spatial.txt
python scripts/run_virtual_benchmark.py --output local-output/virtual-lab
```

Add --strict to return a nonzero status when a targeted case fails, while retaining the evidence. Use --scenarios to select cases, or --seed to generate another reproducible texture/noise realization. Changed seeds are new evaluations, not permission to discard an earlier failure. The complete source archive includes the recorded six-case results and all authored runtime modules.

| Component | Responsibility |
| --- | --- |
| virtual_scene.py | Bounded virtual geometry, RGB rendering, metric truth, separate exports |
| virtual_benchmark.py | Input allowlist, real reconstruction call, independent evaluator, frozen targets |
| run_virtual_benchmark.py | Reproducible command-line suite and per-case evidence |
| test_virtual_scene.py | Geometry/depth correctness, determinism, resource bounds, truth separation |
| test_virtual_benchmark.py | Leakage prevention, metric semantics, evidence binding, rejection scoring |
| LICENSE-DRAFT.txt | Proposed operative software terms; publication fields need confirmation |
| LICENSING_POLICY.md | Business examples and release implementation guidance |

The renderer has 11 passing tests and the evaluator has 13 passing integrity tests. These tests are distinct from the actual six-scene reconstruction results above. The earlier 0.2.0 release's validation record remains in the package; it must not be confused with a fresh physical device test.

## Free-use licensing policy

The draft permits personal, educational, research, and internal business use, private internal integrations, employee/contractor operation, and free sharing with the same restrictions. A professional may use the app in paid work and deliver a report or measurement result. A customer-facing automated processing API, a paid app bundle, or an embedded engine in a product sold to others requires a separate written license.

The actual rights holder retains the ability to integrate and distribute it through Diamond or authorize commercial partners. Third-party libraries and SDKs retain their own terms. User data and outputs are not claimed by the licensor merely because the app processed them. Valid prior grants are preserved.

The licensor identity, copyright notice, and commercial licensing contact have not been supplied, so those fields are explicit in the draft. Before public release, the actual owner should obtain legal review and adopt the final text, including app-store acceptance and the narrow patent permission. The source archive remains a development handoff. A license defines authorized uses; it does not make copying impossible or give ownership of an underlying idea.

## Primary references

- [Blender render passes](https://docs.blender.org/manual/en/latest/render/layers/passes.html): rendered color, depth, world position, and object identity data for a later physically based test stage.
- [Creative Commons software guidance](https://creativecommons.org/faq/#can-i-apply-a-creative-commons-license-to-software): CC recommends software-specific licenses for software.
- [Open Source Definition](https://opensource.org/osd): open-source redistribution permits selling copies, so this restricted policy should be described as proprietary/source-available.
- [PolyForm Internal Use 1.0.0](https://polyformproject.org/licenses/internal-use/1.0.0): an established internal-use licensing model for comparison; this draft is a different original proposal.
- [U.S. Copyright Office Circular 1](https://www.copyright.gov/circs/circ01.pdf): copyright ownership, rights, and the distinction between expression and ideas or methods.

<!-- pagebreak -->

# Appendix: Proposed License Terms

"""
    source += (ROOT / "LICENSE-DRAFT.txt").read_text()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(source, encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
