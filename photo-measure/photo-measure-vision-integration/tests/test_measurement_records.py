"""Consumer mapping tests; optional conformance uses the prior handoff validator."""
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import unittest

from PIL import Image, ImageDraw

from examples.measurement_records import measurement_attachment, measurement_record
from photo_measure_vision.pipeline import analyze_image, analyze_frames


def fixture():
    image = Image.new("RGB", (320, 180), "white")
    ImageDraw.Draw(image).rectangle((100, 65, 179, 104), fill="black")
    calibration = {"corners_px": [[10, 10], [110, 10], [110, 60], [10, 60]],
                   "width_m": 0.1, "height_m": 0.05, "image_width": 320,
                   "image_height": 180, "coplanar_asserted": True}
    out = io.BytesIO()
    image.save(out, "PNG")
    report = analyze_image(out.getvalue(), mode="measure", calibration=calibration, synthetic=True)
    return image, calibration, report


class ConsumerMappingTests(unittest.TestCase):
    def setUp(self):
        self.image, self.calibration, self.report = fixture()
        self.oid = self.report["objects"][0]["instance_id"]

    def test_maps_every_metric_without_fabricated_depth_or_capture(self):
        attached = measurement_attachment(self.report, self.oid,
                                          context={"businessId": "business-1", "workspaceId": "workspace-1",
                                                   "itemId": "chosen-item"})
        record = attached["record"]
        self.assertEqual(record["schemaVersion"], "1.0")
        self.assertEqual(record["source"], "vision")
        self.assertEqual(record["mode"], "size")
        self.assertEqual(record["validationStatus"], "synthetic")
        self.assertEqual(set(record["values"]), {"widthM", "heightM", "areaM2"})
        self.assertAlmostEqual(record["values"]["widthM"], 0.08, places=8)
        self.assertAlmostEqual(record["values"]["heightM"], 0.04, places=8)
        self.assertAlmostEqual(record["values"]["areaM2"], 0.0032, places=8)
        self.assertNotIn("sha256", record["image"])
        self.assertNotIn("capture", record)
        self.assertNotIn("uncertainty", record)
        self.assertFalse(record["calibration"]["verified"])
        self.assertEqual(attached["provenance"]["source_media_sha256"], self.report["media"]["sha256"])
        self.assertEqual(attached["provenance"]["working_rgb_sha256"], self.report["media"]["working_raster_sha256"])
        self.assertIsNone(attached["inspection_disposition"])

    def test_pixel_only_observation_cannot_be_exported_as_metric(self):
        del self.report["calibration"]
        with self.assertRaises(ValueError): measurement_record(self.report, self.oid, context={})

    def test_missing_nan_or_nonpositive_metric_is_rejected(self):
        for value in (None, float("nan"), 0, True):
            report = copy.deepcopy(self.report)
            report["objects"][0]["metrics"]["width_m"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                measurement_record(report, self.oid, context={})

    def test_failed_object_quality_is_not_a_measurement(self):
        self.report["objects"][0]["quality"]["usable"] = False
        with self.assertRaises(ValueError): measurement_record(self.report, self.oid, context={})

    def test_scope_is_host_selected_per_object_and_changes_record_identity(self):
        first = measurement_record(self.report, self.oid, context={"itemId": "part-1"})
        second = measurement_record(self.report, self.oid, context={"itemId": "part-2"})
        self.assertNotEqual(first["id"], second["id"])
        with self.assertRaises(ValueError):
            measurement_record(self.report, self.oid, context={"authority_id": "not-a-v1-context-key"})

    def test_video_requires_exact_frame_calibration_and_retains_provenance(self):
        report = analyze_frames([{"image": self.image, "timestamp_s": 0.25, "frame_index": 3,
                                  "orientation_normalized": True}], mode="measure",
                                calibrations={3: self.calibration}, synthetic=True)
        frame_oid = report["frames"][0]["objects"][0]["instance_id"]
        with self.assertRaises(ValueError): measurement_record(report, frame_oid, context={})
        attached = measurement_attachment(report, frame_oid, context={}, frame_index=3)
        self.assertEqual(attached["provenance"]["frame_index"], 3)
        self.assertEqual(attached["provenance"]["frame_timestamp_s"], 0.25)
        self.assertEqual(attached["provenance"]["evidence_role"], "derived-video-frame")
        del report["frames"][0]["calibration"]
        report["calibration"] = self.calibration  # Must not silently reuse a global calibration.
        with self.assertRaises(ValueError): measurement_record(report, frame_oid, context={}, frame_index=3)

    def test_field_validation_claim_is_not_promoted(self):
        self.report["validation_status"] = "field-validated"
        with self.assertRaises(ValueError): measurement_record(self.report, self.oid, context={})

    @unittest.skipUnless(os.environ.get("PHOTO_MEASURE_RECORD_VALIDATOR"), "Set prior handoff validator path for conformance")
    def test_prior_record_validator_accepts_actual_output(self):
        validator = str(Path(os.environ["PHOTO_MEASURE_RECORD_VALIDATOR"]).resolve())
        record = measurement_record(self.report, self.oid, context={"businessId": "business-1"})
        script = ("const fs=require('node:fs');const v=require(process.argv[1]);"
                  "const r=v.validateRecord(JSON.parse(fs.readFileSync(0,'utf8')));"
                  "process.stdout.write(JSON.stringify(r));process.exitCode=r.valid?0:1;")
        result = subprocess.run(["node", "-e", script, validator], input=json.dumps(record),
                                text=True, capture_output=True, timeout=5, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(json.loads(result.stdout)["valid"])

    @unittest.skipUnless(os.environ.get("PHOTO_MEASURE_RECORD_VALIDATOR"), "Set prior handoff path for JSON Schema conformance")
    def test_prior_json_schema_accepts_actual_output(self):
        try:
            from jsonschema import Draft202012Validator, FormatChecker
        except ImportError:
            self.skipTest("Install jsonschema for this optional conformance check")
        schema_path = Path(os.environ["PHOTO_MEASURE_RECORD_VALIDATOR"]).resolve().with_name("measurement.schema.json")
        schema = json.loads(schema_path.read_text())
        record = measurement_record(self.report, self.oid, context={"workspaceId": "workspace-1"})
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(record)


if __name__ == "__main__": unittest.main()
