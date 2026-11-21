"""Bundle both source projects and the handoff, then verify every packaged hash."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "diamond-photo-measure-3d-vision"
SKIP_PARTS = {"__pycache__", ".git", ".venv", "node_modules", "local-output", "build", "dist"}

START = """# Diamond Photo Measure 3D and Vision handoff

Version 0.2.0 contains both complete source projects, the spatial handoff, calibrated native capture screens, a working local 3D reconstruction app, Vision integration examples, generated data, and tests.

1. Read Diamond_Spatial_Measurement_Inspection_Handoff_0_2_0.docx.
2. Open photo-measure-vision-integration/START_HERE.md.
3. Install requirements-spatial.txt and run python -m photo_measure_vision serve.
4. Open http://127.0.0.1:8765 and try the generated 3D scene.

The new mode estimates camera poses and visible geometry from a moving camera, with a verified marker or explicitly accepted native AR poses. Quick Photo, Distance, Compare, and Inspect sources remain included.

The iOS and Android starters now have a reachable default 3D scan screen that captures and exports a calibrated folder. Reconstruction currently runs in the local Python app or a Diamond Desktop worker. Native compilation, physical accuracy testing, actual Vision model integration, and the production capture/attachment transport remain release work.

The printable marker is nominally 100 mm; check its actual printed black-square size. The synthetic example uses a 200 mm reference. Its camera profile is only for the generated clip.

Read docs/SPATIAL_VALIDATION.md for the completed tests and the remaining device/browser checks. Generated point clouds describe observed surfaces and do not establish hidden geometry, complete object dimensions, or automatic defect decisions.

FILE_MANIFEST.json contains every packaged file's SHA256 digest. All authored runtime modules and imports are included; third party dependencies are declared for installation. No neural weights, third party binaries, or private host implementation are bundled.
"""


def allowed(path, root):
    rel = path.relative_to(root)
    return (path.is_file() and not path.is_symlink()
            and not any(part in SKIP_PARTS or part.endswith(".egg-info") for part in rel.parts)
            and path.suffix not in {".pyc", ".pyo"} and path.name != ".DS_Store")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--companion", type=Path, default=ROOT.parent / "photo-measure-app")
    parser.add_argument("--handoff", type=Path, default=ROOT.parent / "Diamond_Spatial_Measurement_Inspection_Handoff_0_2_0.docx")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "Diamond_Photo_Measure_3D_Vision_0_2_0.zip")
    args = parser.parse_args()
    if not args.companion.is_dir() or not args.handoff.is_file():
        parser.error("Both the companion source folder and the rendered final Word handoff are required")
    files = {"START_HERE.md": START.encode(), args.handoff.name: args.handoff.read_bytes()}
    for folder in (args.companion.resolve(), ROOT):
        for path in sorted(folder.rglob("*")):
            if allowed(path, folder):
                files[folder.name + "/" + path.relative_to(folder).as_posix()] = path.read_bytes()
    manifest = {"archive_version": "0.2.0", "components": {"photo-measure-app": "0.2.0 with spatial capture additions", "photo-measure-vision-integration": "0.2.0"},
                "files": [{"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                          for name, data in sorted(files.items())]}
    files["FILE_MANIFEST.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(PREFIX + "/" + name)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith((".command", ".sh")) else 0o100644) << 16
            archive.writestr(info, data)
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
