"""Command line entry points for the downloadable integration kit."""
import argparse
import json
from pathlib import Path
import sys

from .pipeline import analyze_image, analyze_video
from .references import enroll_reference_bank


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def write_json(value, output):
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(str(path))
    else:
        print(text, end="")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure, compare, and inspect multiple objects locally.")
    sub = parser.add_subparsers(dest="command", required=True)
    analyze = sub.add_parser("analyze", help="Analyze a still image or short video")
    analyze.add_argument("input")
    analyze.add_argument("--mode", choices=["measure", "compare", "inspect"], default="compare")
    analyze.add_argument("--video", action="store_true", help="Use bounded FFmpeg development decoder")
    analyze.add_argument("--config", help="JSON with calibration/options/comparable_pose/synthetic")
    analyze.add_argument("--bank", help="Approved reference bank JSON for inspect mode")
    analyze.add_argument("--comparable-pose", action="store_true", help="Assert same part family, scale, pose, lighting")
    analyze.add_argument("--output", "-o")
    enroll = sub.add_parser("enroll", help="Explicitly approve selected known-good objects from a still report")
    enroll.add_argument("report")
    enroll.add_argument("--ids", nargs="+", required=True)
    enroll.add_argument("--approved-by", required=True)
    enroll.add_argument("--family", default="default")
    enroll.add_argument("--limits", help="JSON recipe dimensional limits; see examples/limits.json")
    enroll.add_argument("--comparable-pose", action="store_true", required=True)
    enroll.add_argument("--output", "-o", required=True)
    serve = sub.add_parser("serve", help="Run local development app at 127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    spatial = sub.add_parser("scan", help="Reconstruct a calibrated short clip or native capture bundle in 3D")
    spatial.add_argument("input", help="Video path, or capture directory with --native-capture")
    spatial.add_argument("--config", required=True, help="JSON with intrinsics/reference and static_scene=true")
    spatial.add_argument("--native-capture", action="store_true", help="Import a native AR bundle with accepted host-asserted poses")
    spatial.add_argument("--dense", action="store_true", help="Add bounded dense stereo surface samples")
    spatial.add_argument("--output", "-o", required=True)
    spatial.add_argument("--ply", help="Optional path for observed point cloud PLY")
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            from .server import serve as run_server
            run_server(args.port)
        elif args.command == "scan":
            from .spatial import analyze_spatial_video, analyze_spatial_capture, point_cloud_ply
            config = read_json(args.config) or {}
            allowed = {"intrinsics", "reference", "static_scene", "dense", "foreground_baseline",
                       "comparable_coverage", "relative_tolerance", "landmark_recipes", "synthetic", "detector_options"}
            if not isinstance(config, dict) or set(config) - allowed:
                raise ValueError("Unknown spatial configuration keys")
            if args.dense:
                config["dense"] = True
            if args.native_capture:
                report = analyze_spatial_capture(args.input, accept_host_asserted_poses=True, **config)
            else:
                report = analyze_spatial_video(args.input, **config)
            write_json(report, args.output)
            if args.ply:
                target = Path(args.ply)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(point_cloud_ply(report))
        elif args.command == "enroll":
            report = read_json(args.report)
            if report.get("schema_version") != "photo-measure-vision/1" or report.get("media", {}).get("kind") != "image":
                raise ValueError("Enrollment requires a Photo Measure still-image report; do not count video frames as distinct references")
            bank = enroll_reference_bank(report["objects"], approved_ids=args.ids,
                approved_by=args.approved_by, family=args.family, comparable_pose=args.comparable_pose,
                limits=read_json(args.limits))
            write_json(bank, args.output)
        else:
            config = read_json(args.config) or {}
            allowed = {"calibration", "calibrations", "options", "comparable_pose", "synthetic"}
            if set(config) - allowed:
                raise ValueError("Unknown configuration keys: " + ", ".join(sorted(set(config) - allowed)))
            if args.comparable_pose:
                config["comparable_pose"] = True
            config["mode"] = args.mode
            config["bank"] = read_json(args.bank)
            if args.video:
                if "calibration" in config:
                    raise ValueError("Video requires frame-specific calibrations, not one photo calibration")
                if "calibrations" in config:
                    config["calibrations"] = {int(k): v for k, v in config["calibrations"].items()}
                report = analyze_video(args.input, **config)
            else:
                if "calibrations" in config:
                    raise ValueError("Still images use calibration, not calibrations")
                path = Path(args.input)
                if path.stat().st_size > 25 * 1024 * 1024:
                    raise ValueError("Still image exceeds 25 MiB")
                report = analyze_image(path.read_bytes(), **config)
            write_json(report, args.output)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as error:
        parser.exit(2, f"Photo Measure: {error}\n")


if __name__ == "__main__":
    main()
