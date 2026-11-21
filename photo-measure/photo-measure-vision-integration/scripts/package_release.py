"""Bundle both source projects and the handoff, then verify every packaged hash."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "diamond-photo-measure-vision"
SKIP_PARTS = {"__pycache__", ".git", ".venv", "node_modules", "local-output", "build", "dist"}

START = """# Diamond Photo Measure and Vision handoff

This archive contains both complete source projects and the developer handoff.

- **photo-measure-vision-integration**: new multi-object Measure, Compare and Inspect SDK, local development UI, short-video pipeline, approved reference banks, and Vision/Station integration code.
- **photo-measure-app**: original Photo Measure 0.2.0 app, including photo size, distance, box and room workflows and native capture starters.
- **Diamond_Photo_Measure_Vision_Integration_Handoff.docx**: readable development and product handoff.
- **FILE_MANIFEST.json**: SHA256 hashes for all archive files except the manifest itself.

## Start the new integration

Open a terminal in photo-measure-vision-integration. Follow START_HERE.md to create a Python environment, install requirements.txt, and run:

    python3 -m photo_measure_vision serve

Open http://127.0.0.1:8765 on the same computer. Try the synthetic scene and short video. FFmpeg/ffprobe are required only for the development video-file decoder.

## Developer reading order

1. Read the Word handoff or photo-measure-vision-integration/docs/DEVELOPER_HANDOFF.md.
2. Run the three modes and the examples in that folder's README.md.
3. Review docs/STATION_INTEGRATION.md and examples/station_bridge_example.py for the actual host contract.
4. Review docs/MOBILE_INTEGRATION.md for the mobile capture and inference work.
5. Read docs/VALIDATION.md before interpreting scores or measurement accuracy.

The new integration is a development baseline, not a deployed mobile release. It uses controlled-scene detection by default and accepts real Vision instance masks through a callback. Every finding retains human review. No neural model weights are bundled. The original app is preserved as its earlier version; it is not silently replaced with a production mobile inference implementation.
"""


def allowed(path, root):
    rel = path.relative_to(root)
    return (path.is_file() and not path.is_symlink()
            and not any(part in SKIP_PARTS or part.endswith(".egg-info") for part in rel.parts)
            and path.suffix not in {".pyc", ".pyo"} and path.name != ".DS_Store")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--companion", type=Path, default=ROOT.parent / "photo-measure-app")
    parser.add_argument("--handoff", type=Path, default=ROOT.parent / "Diamond_Photo_Measure_Vision_Integration_Handoff.docx")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "Diamond_Photo_Measure_Vision_Integration_0_1_0.zip")
    args = parser.parse_args()
    if not args.companion.is_dir() or not args.handoff.is_file():
        parser.error("Both the companion source folder and the rendered final Word handoff are required")
    files = {"START_HERE.md": START.encode(), args.handoff.name: args.handoff.read_bytes()}
    for folder in (args.companion.resolve(), ROOT):
        for path in sorted(folder.rglob("*")):
            if allowed(path, folder):
                files[folder.name + "/" + path.relative_to(folder).as_posix()] = path.read_bytes()
    manifest = {"archive_version": "0.1.0", "components": {"photo-measure-app": "0.2.0", "photo-measure-vision-integration": "0.1.0"},
                "files": [{"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                          for name, data in sorted(files.items())]}
    files["FILE_MANIFEST.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(PREFIX + "/" + name, data)
    with zipfile.ZipFile(args.output) as archive:
        assert archive.testzip() is None
        for item in manifest["files"]:
            raw = archive.read(PREFIX + "/" + item["path"])
            assert len(raw) == item["bytes"] and hashlib.sha256(raw).hexdigest() == item["sha256"]
    sha = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.output.with_suffix(args.output.suffix + ".sha256").write_text(sha + "  " + args.output.name + "\n")
    print(json.dumps({"path": str(args.output.resolve()), "bytes": args.output.stat().st_size,
                      "files": len(files), "verified_hashes": len(manifest["files"]), "sha256": sha}, indent=2))


if __name__ == "__main__":
    main()
