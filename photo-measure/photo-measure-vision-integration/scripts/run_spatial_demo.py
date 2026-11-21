"""Regenerate the actual video-to-3D example, PLY, and review attachment."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from photo_measure_vision.spatial import analyze_spatial_video, point_cloud_ply
from examples.spatial_vision_bridge import build_review_attachment


def main():
    folder = ROOT / "examples/spatial"
    config = json.loads((folder / "config.json").read_text())
    config.update(dense=True, foreground_baseline=True)
    report = analyze_spatial_video(folder / "scene.mp4", **config)
    if report["status"] != "reconstructed" or len(report["objects"]) != 3:
        raise RuntimeError("The generated multidepth fixture did not reconstruct its three objects")
    attachment = build_review_attachment(report, business_id="synthetic-business",
        job_id="synthetic-job", attempt_id="synthetic-attempt")
    output = folder / "results"
    output.mkdir(exist_ok=True)
    (output / "scan.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "review_attachment.json").write_text(json.dumps(attachment, indent=2) + "\n")
    (output / "observed_surface.ply").write_bytes(point_cloud_ply(report))
    summary = {"validation": "synthetic_functional_only", "status": report["status"],
        "registered_views": report["quality"]["registered_frame_count"],
        "sparse_points": len(report["points"]),
        "dense_points": len(report.get("dense", {}).get("points", [])),
        "objects": len(report["objects"]),
        "processing_seconds": report["processing_seconds"],
        "recovered_baseline_m": report["quality"]["translation_baseline_m"],
        "true_baseline_m": .36,
        "median_reprojection_px": report["quality"]["median_reprojection_rmse_px"],
        "evidence_sha256": report["evidence"]["sha256"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
