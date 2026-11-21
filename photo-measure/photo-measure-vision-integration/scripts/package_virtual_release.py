"""Package both complete projects, virtual-lab evidence, and handoff documents."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

from package_spatial_release import allowed

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "diamond-photo-measure-virtual-lab"

START = """# Diamond Photo Measure - Virtual Lab 0.2.1

This is the complete source handoff with the new virtual-world benchmark and
proposed Free Personal and Internal Business Use License. It includes the
existing 3D reconstruction app, iOS and Android capture source, photo modes,
Vision integration examples, and both handoff documents.

1. Read Diamond_Virtual_Lab_and_License_Handoff_0_2_1.docx.
2. Read LICENSE-DRAFT.txt and LICENSING_POLICY.md. The actual rights holder must
   complete the publication fields and adopt final terms before public release.
3. In photo-measure-vision-integration, install requirements-spatial.txt.
4. Run python -m photo_measure_vision serve for the existing local app.
5. Run python scripts/run_virtual_benchmark.py --output local-output/virtual-lab
   to regenerate the six controlled virtual scenes and evaluate reconstruction.
6. Inspect virtual-lab-results/benchmark.json, benchmark.csv, and BENCHMARK.md for the
   recorded run. Each case contains RGB-only inputs/ and separate evaluator
   truth/ data. The estimator must never be given the truth poses/depth/labels.

The virtual lab is a deterministic geometric raster renderer, not a
photorealistic game engine or a demonstration of phone accuracy. Targets were
fixed before its first run; recorded failures are retained. A wider-object
case evaluates geometry, not automatic defect detection. Visible point spans
do not establish complete object dimensions.

Observed limitation: the low-texture scan remained measurement-eligible despite
large depth errors, and even the baseline retained some severe point outliers.
The current geometric checks do not establish per-point accuracy. Strengthen
uncertainty, outlier rejection, and scan acceptance before inspection deployment.

Native capture source still needs compilation and device testing. Reconstruction
runs in the local Python app or a Diamond Desktop worker. Production Vision
model connection, authorized capture/attachment transport, and on-phone
reconstruction remain development work. See the original spatial handoff too.

Application code is proposed as free for personal and internal business use,
including ordinary paid professional work that delivers reports. Resale, paid
product integration, and commercial hosted access require separate permission.
Third-party components keep their own terms. No public release or app-store
publication is performed by this source handoff.

All authored runtime files, imports, test generators, and actual run evidence are
included. Third-party dependencies are declared for installation; binaries,
neural weights, private Diamond host code, and platform SDKs are not bundled.
FILE_MANIFEST.json records SHA256 checksums for every other packaged file.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--companion", type=Path, default=ROOT.parent / "photo-measure-app")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--spatial-handoff", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.results.is_dir() or not args.companion.is_dir():
        parser.error("The complete results and companion source directories are required")
    files = {"START_HERE.md": START.encode()}
    for name in ("LICENSE-DRAFT.txt", "LICENSING_POLICY.md"):
        data = (ROOT / name).read_bytes()
        if data != (args.companion / name).read_bytes():
            parser.error("Both projects must carry identical license policy files")
        files[name] = data
    for doc in (args.handoff, args.spatial_handoff):
        if not doc.is_file():
            parser.error("Both rendered and reviewed handoff documents are required")
        files[doc.name] = doc.read_bytes()
    for folder, destination in ((args.companion, args.companion.name),
                                (ROOT, ROOT.name), (args.results, "virtual-lab-results")):
        for path in sorted(folder.rglob("*")):
            if allowed(path, folder):
                files[destination + "/" + path.relative_to(folder).as_posix()] = path.read_bytes()
    manifest = {"archive_version": "0.2.1", "license_status": "draft_for_owner_and_legal_review",
        "components": {"photo-measure-app": "0.2.0 with spatial capture and license-policy additions",
                       "photo-measure-vision-integration": "0.2.1"},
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
        for entry in manifest["files"]:
            data = archive.read(PREFIX + "/" + entry["path"])
            assert len(data) == entry["bytes"]
            assert hashlib.sha256(data).hexdigest() == entry["sha256"]
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.output.with_suffix(".zip.sha256").write_text(digest + "  " + args.output.name + "\n")
    print(json.dumps({"output": str(args.output.resolve()), "bytes": args.output.stat().st_size,
                      "verified_files": len(manifest["files"]), "sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
