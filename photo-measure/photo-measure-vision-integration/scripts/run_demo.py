"""Regenerate auditable synthetic example reports using the final source identity."""
from pathlib import Path
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from photo_measure_vision import analyze_image, analyze_video, enroll_reference_bank
from examples.measurement_records import measurement_attachment


def main():
    output = ROOT / "examples/results"
    output.mkdir(exist_ok=True)
    config = json.loads((ROOT / "examples/image_config.json").read_text())
    compare = analyze_image((ROOT / "examples/batch_scene.png").read_bytes(), mode="compare", **config)
    good = analyze_image((ROOT / "examples/known_good_scene.png").read_bytes(), mode="measure", **config)
    bank = enroll_reference_bank(good["objects"], approved_ids=[o["instance_id"] for o in good["objects"]],
        approved_by="synthetic-example-operator", comparable_pose=True,
        limits=json.loads((ROOT / "examples/limits.json").read_text()))
    inspect = analyze_image((ROOT / "examples/batch_scene.png").read_bytes(), mode="inspect", bank=bank, **config)
    assert compare["summary"]["status_counts"] == {"peer-consistent": 5, "different": 1}
    assert inspect["summary"]["status_counts"] == {"reference-consistent": 5, "outside-spec-estimate": 1}
    results = {"compare_report.json": compare, "reference_bank.json": bank,
               "inspection_report.json": inspect,
               "measurement_attachment.json": measurement_attachment(compare, "item-006", context={})}
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        video_config = json.loads((ROOT / "examples/video_config.json").read_text())
        results["video_report.json"] = analyze_video(ROOT / "examples/batch_video.mp4", mode="compare", **video_config)
        assert results["video_report.json"]["summary"]["provisional_track_count"] == 6
    for name, value in results.items():
        (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        print("Optional JSON Schema checks skipped; install requirements-dev.txt to enable them.")
    else:
        schema = json.loads((ROOT / "schemas/analysis.schema.json").read_text())
        validator = Draft202012Validator(schema)
        for name, value in results.items():
            if name.endswith("_report.json"):
                validator.validate(value)
        print("All analysis reports match the JSON Schema.")
    print(json.dumps({"compare": compare["summary"], "inspect": inspect["summary"],
                      "output": str(output), "files": sorted(results)}, indent=2))


if __name__ == "__main__":
    main()
