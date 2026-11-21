"""Review adapter checks, plus optional conformance against the real host module.

DIAMOND_INSPECTION_SOURCE=/absolute/path/to/gg_llm/business/inspection.py
python -m unittest discover -s tests -p test_station_adapter.py -v

The optional path loads developer-selected Python code for tests only. The
integration adapter never loads code from an imported report or environment.
"""
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace
from datetime import datetime, timezone

from PIL import Image

from photo_measure_vision.station_adapter import (
    CheckBinding, EvidenceQuality, ReviewAssessment, ReviewFinding,
    StationAdapterError, run_review_attempt,
)

NOW = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
STAMP = NOW.isoformat(timespec="microseconds")
BINDING = {"business_id": "business-1", "authority_id": "authority-1"}
MODEL = {"model_id": "synthetic-evaluator", "version": "v1",
         "sha256": hashlib.sha256(b"synthetic-test-evaluator").hexdigest()}
ROUTE = {"kind": "station", "executor_id": "desktop-1"}
CHECKS = (CheckBinding("appearance", ("image-front",), ("object-1",)),)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def inputs():
    out = io.BytesIO()
    Image.new("RGB", (40, 30), "gray").save(out, "PNG")
    raw = out.getvalue()
    profile = {"schema_version": 1, "profile_id": "visual-review", "version": "v1",
               "product_family": "widget", "required_views": ["front"],
               "checks": [{"check_id": "appearance", "description": "Review visible differences"}],
               "model": copy.deepcopy(MODEL), "allowed_routes": ["station"]}
    evidence = [{"evidence_id": "image-front", "view": "front", "sha256": hashlib.sha256(raw).hexdigest(),
                 "mime_type": "image/png", "width": 40, "height": 30, "byte_count": len(raw),
                 "captured_at": STAMP, "kind": "original"}]
    subject = {"item_id": "item-1", "lot_id": None, "shipment_id": None,
               "location_id": "receiving", "product_family": "widget"}
    return {"profile": profile, "subject": subject, "evidence": evidence,
            "route": copy.deepcopy(ROUTE), "captured_at": STAMP}, raw


class MemoryStore:
    """Test double only. Actual store checks are separately exercised below."""
    def __init__(self):
        values, self.raw = inputs()
        job = {"schema_version": 1, "job_id": "job-1", "binding": copy.deepcopy(BINDING),
               "profile_digest": digest(values["profile"]), **values}
        self.state = {"job_id": "job-1", "job": job, "job_digest": digest(job), "status": "waiting",
                      "revision": 1, "attempt": {"attempt_id": "attempt-1", "expected_revision": 0,
                                                  "attempt_revision": 1, "started_at": STAMP}}
        self.recorded = []

    def get(self, _job_id):
        return copy.deepcopy(self.state)

    def rehash(self):
        self.state["job"]["profile_digest"] = digest(self.state["job"]["profile"])
        self.state["job_digest"] = digest(self.state["job"])

    def retry(self):
        self.state["revision"] = 2
        self.state["attempt"] = {"attempt_id": "attempt-2", "expected_revision": 1,
                                 "attempt_revision": 2, "started_at": STAMP}

    def record_result(self, job_id, attempt_id, result):
        if self.state["status"] != "waiting" or self.state["attempt"]["attempt_id"] != attempt_id:
            raise ValueError("Store transactional stale guard")
        self.recorded.append(copy.deepcopy(result))
        self.state["status"] = "analysis_ready"
        return {"job_id": job_id, "result_digest": digest(result), "revision": 2,
                "inventory_changed": False, "accounting_changed": False}


def assessment(request):
    return ReviewAssessment(
        request.request_token,
        {"scene-report": {"schema_version": "synthetic-adapter-test/1", "review_required": True,
                          "objects": [{"instance_id": "object-1", "estimated_length_m": 0.052}]}},
        (EvidenceQuality("image-front", "usable", "Synthetic image decoded; not field evidence"),),
        (ReviewFinding("appearance", "concern", ("image-front",),
                       "Synthetic difference candidate; operator review required"),),
        "Synthetic adapter fixture; no defect certification",
    )


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()
        self.attachments = {}
        self.calls = []

    def evaluate(self, request):
        self.calls.append(request)
        return assessment(request)

    def run_adapter(self, **changes):
        args = dict(trusted_binding=BINDING, loaded_model=MODEL, executor=ROUTE,
                    check_bindings=CHECKS, read_evidence=lambda _eid, _limit: self.store.raw,
                    evaluate=self.evaluate,
                    persist_attachment=lambda sha, raw: self.attachments.__setitem__(sha, raw),
                    clock=lambda: NOW)
        args.update(changes)
        return run_review_attempt(self.store, "job-1", "attempt-1", **args)

    def test_success_binds_report_and_leaves_human_review(self):
        receipt = self.run_adapter()
        result = self.store.recorded[0]
        raw = self.attachments[receipt["attachment_sha256"]]
        attachment = json.loads(raw)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), receipt["attachment_sha256"])
        self.assertEqual(result["outcome"], "review")
        self.assertIsNone(receipt["inspection_disposition"])
        self.assertTrue(receipt["review_required"])
        self.assertEqual(attachment["bound_to"]["subject"]["item_id"], "item-1")
        self.assertEqual(attachment["bound_to"]["check_bindings"][0]["object_ids"], ["object-1"])
        self.assertEqual(attachment["reports"]["scene-report"]["objects"][0]["estimated_length_m"], 0.052)
        self.assertIn(receipt["attachment_sha256"], result["findings"][0]["note"])
        self.assertNotIn("signature", result)
        self.assertEqual(self.calls[0].images[0].data, self.store.raw)
        def no_floats(value):
            self.assertIsNot(type(value), float)
            if isinstance(value, dict):
                for item in value.values(): no_floats(item)
            if isinstance(value, list):
                for item in value: no_floats(item)
        no_floats(result)

    def test_retake_preserves_quality_reason(self):
        def evaluate(request):
            return replace(assessment(request), quality=(EvidenceQuality("image-front", "retake", "Blurred view"),))
        self.run_adapter(evaluate=evaluate)
        self.assertEqual(self.store.recorded[0]["outcome"], "retake")

    def test_cannot_emit_clear_or_a_pass(self):
        def evaluate(request):
            return replace(assessment(request), findings=(ReviewFinding("appearance", "clear", ("image-front",), "OK"),))
        with self.assertRaises(StationAdapterError):
            self.run_adapter(evaluate=evaluate)
        self.assertFalse(self.store.recorded)

    def test_scope_model_and_executor_mismatches_stop_before_inference(self):
        for changes in ({"trusted_binding": {**BINDING, "business_id": "other"}},
                        {"trusted_binding": {**BINDING, "authority_id": "other"}},
                        {"loaded_model": {**MODEL, "version": "v2"}},
                        {"loaded_model": {**MODEL, "sha256": "a" * 64}},
                        {"executor": {**ROUTE, "executor_id": "other"}}):
            with self.subTest(changes=changes), self.assertRaises(StationAdapterError):
                self.run_adapter(**changes)
        self.assertFalse(self.calls)

    def test_hash_and_length_mismatch_stop_before_inference(self):
        for raw in (self.store.raw + b"x", bytes([self.store.raw[0] ^ 1]) + self.store.raw[1:]):
            with self.subTest(length=len(raw)), self.assertRaises(StationAdapterError):
                self.run_adapter(read_evidence=lambda _eid, _limit: raw)
        self.assertFalse(self.calls)

    def test_image_dimension_and_mime_mismatch(self):
        for field, value in (("width", 41), ("mime_type", "image/jpeg")):
            self.store = MemoryStore()
            self.store.state["job"]["evidence"][0][field] = value
            self.store.rehash()
            with self.subTest(field=field), self.assertRaises(StationAdapterError):
                self.run_adapter()
        self.assertFalse(self.calls)

    def test_derived_frames_cannot_impersonate_originals(self):
        self.store.state["job"]["evidence"][0]["kind"] = "video-frame"
        self.store.rehash()
        with self.assertRaises(StationAdapterError): self.run_adapter()

    def test_tampered_job_and_profile_digest(self):
        self.store.state["job"]["subject"]["item_id"] = "other-item"
        with self.assertRaises(StationAdapterError): self.run_adapter()
        self.store = MemoryStore()
        self.store.state["job"]["profile"]["checks"][0]["description"] = "Different criteria"
        with self.assertRaises(StationAdapterError): self.run_adapter()

    def test_wrong_request_token_rejected(self):
        with self.assertRaises(StationAdapterError):
            self.run_adapter(evaluate=lambda r: replace(assessment(r), request_token="0" * 64))
        self.assertFalse(self.attachments)

    def test_missing_or_duplicate_quality_and_checks_rejected(self):
        variants = [lambda a: replace(a, quality=()), lambda a: replace(a, quality=a.quality * 2),
                    lambda a: replace(a, findings=()), lambda a: replace(a, findings=a.findings * 2)]
        for transform in variants:
            with self.subTest(transform=transform), self.assertRaises(StationAdapterError):
                self.run_adapter(evaluate=lambda r: transform(assessment(r)))

    def test_finding_cannot_cite_another_image(self):
        def evaluate(request):
            return replace(assessment(request), findings=(ReviewFinding("appearance", "concern", ("unrelated",), "Concern"),))
        with self.assertRaises(StationAdapterError): self.run_adapter(evaluate=evaluate)

    def test_target_binding_must_be_explicit(self):
        for bindings in ((), (CheckBinding("appearance", ("image-front",)),),
                         (CheckBinding("appearance", ("unrelated",), ("object-1",)),)):
            with self.subTest(bindings=bindings), self.assertRaises(StationAdapterError):
                self.run_adapter(check_bindings=bindings)

    def test_stale_attempt_during_inference_is_not_persisted(self):
        def evaluate(request):
            self.store.retry()
            return assessment(request)
        with self.assertRaises(StationAdapterError): self.run_adapter(evaluate=evaluate)
        self.assertFalse(self.attachments)
        self.assertFalse(self.store.recorded)

    def test_stale_attempt_during_storage_leaves_only_unreferenced_attachment(self):
        def persist(sha, raw):
            self.attachments[sha] = raw
            self.store.retry()
        with self.assertRaises(StationAdapterError): self.run_adapter(persist_attachment=persist)
        self.assertEqual(len(self.attachments), 1)
        self.assertFalse(self.store.recorded)

    def test_store_transaction_is_last_stale_guard(self):
        original = self.store.record_result
        def racing_record(*args):
            self.store.retry()
            return original(*args)
        self.store.record_result = racing_record
        with self.assertRaisesRegex(ValueError, "transactional stale"):
            self.run_adapter()
        self.assertFalse(self.store.recorded)

    def test_failed_attachment_storage_prevents_result(self):
        def fail(_sha, _raw): raise OSError("fixture disk failure")
        with self.assertRaises(OSError): self.run_adapter(persist_attachment=fail)
        self.assertFalse(self.store.recorded)

    def test_nonfinite_report_and_reserved_signed_envelope_are_rejected(self):
        for report in ({"value": float("nan")}, {"schema": "gg-inspection-result/1"},
                       {"schema": "gg-spatial-result/1"}):
            with self.subTest(report=report), self.assertRaises(StationAdapterError):
                self.run_adapter(evaluate=lambda r: replace(assessment(r), reports={"bad": report}))

    def test_evaluator_cannot_mutate_request_job(self):
        def evaluate(request):
            mutable_copy = request.job
            mutable_copy["subject"]["item_id"] = "other"
            self.assertEqual(request.job["subject"]["item_id"], "item-1")
            return assessment(request)
        self.run_adapter(evaluate=evaluate)
        attachment = json.loads(next(iter(self.attachments.values())))
        self.assertEqual(attachment["bound_to"]["subject"]["item_id"], "item-1")


class PipelineHostMappingTests(unittest.TestCase):
    """Exercise the real example glue with deterministic pipeline output."""
    setUp = AdapterTests.setUp
    run_adapter = AdapterTests.run_adapter
    evaluate = AdapterTests.evaluate

    def make_bundle(self, **changes):
        from examples.station_bridge_example import build_evaluator
        args = dict(mode="compare", check_kinds={"appearance": "peer_difference"}, comparable_pose=True)
        args.update(changes)
        bundle = build_evaluator(**args)
        self.store.state["job"]["profile"]["model"] = bundle.model
        self.store.rehash()
        return bundle

    def report(self):
        from photo_measure_vision.pipeline import model_identity
        return {"schema_version": "photo-measure-vision/1", "review_required": True,
                "media": {"kind": "image", "sha256": hashlib.sha256(self.store.raw).hexdigest()},
                "model": model_identity(), "mode": "compare", "quality": {"usable": True},
                "objects": [{"instance_id": "object-1", "quality": {"usable": True},
                             "assessment": {"status": "peer-consistent"}},
                            {"instance_id": "object-2", "quality": {"usable": True},
                             "assessment": {"status": "different"}}]}

    def test_unrelated_difference_does_not_mark_selected_item(self):
        bundle = self.make_bundle()
        with patch("examples.station_bridge_example.analyze_image", return_value=self.report()):
            self.run_adapter(loaded_model=bundle.model, evaluate=bundle.evaluate)
        self.assertEqual(self.store.recorded[0]["findings"][0]["status"], "unassessable")

    def test_selected_difference_becomes_review_concern(self):
        bundle = self.make_bundle()
        with patch("examples.station_bridge_example.analyze_image", return_value=self.report()):
            self.run_adapter(loaded_model=bundle.model, evaluate=bundle.evaluate,
                             check_bindings=(CheckBinding("appearance", ("image-front",), ("object-2",)),))
        self.assertEqual(self.store.recorded[0]["findings"][0]["status"], "concern")
        self.assertEqual(self.store.recorded[0]["outcome"], "review")

    def test_report_wrong_original_is_refused(self):
        bundle = self.make_bundle()
        report = self.report()
        report["media"]["sha256"] = "0" * 64
        with patch("examples.station_bridge_example.analyze_image", return_value=report):
            with self.assertRaises(StationAdapterError):
                self.run_adapter(loaded_model=bundle.model, evaluate=bundle.evaluate)

    def test_executor_manifest_changes_when_configuration_changes(self):
        first = self.make_bundle()
        second = self.make_bundle(options={"background_threshold": 35})
        self.assertNotEqual(first.model["sha256"], second.model["sha256"])
        self.assertEqual(hashlib.sha256(first.manifest_bytes).hexdigest(), first.model["sha256"])

    def test_unimplemented_profile_check_stays_unassessable(self):
        bundle = self.make_bundle(check_kinds={"appearance": "read_barcode"})
        with patch("examples.station_bridge_example.analyze_image", return_value=self.report()):
            self.run_adapter(loaded_model=bundle.model, evaluate=bundle.evaluate,
                             check_bindings=(CheckBinding("appearance", ("image-front",), ("object-2",)),))
        self.assertEqual(self.store.recorded[0]["findings"][0]["status"], "unassessable")

    def test_real_image_pipeline_runs_in_process(self):
        bundle = self.make_bundle()
        self.run_adapter(loaded_model=bundle.model, evaluate=bundle.evaluate)
        self.assertIn(self.store.recorded[0]["outcome"], {"review", "retake"})
        attachment = json.loads(next(iter(self.attachments.values())))
        self.assertEqual(attachment["reports"]["image-front"]["schema_version"], "photo-measure-vision/1")


@unittest.skipUnless(os.environ.get("DIAMOND_INSPECTION_SOURCE"), "Set DIAMOND_INSPECTION_SOURCE for real host conformance")
class RealInspectionStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ["DIAMOND_INSPECTION_SOURCE"]).resolve()
        spec = importlib.util.spec_from_file_location("diamond_inspection_conformance", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        cls.host = module

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "inspection.sqlite3"
        self.binding = self.host.InspectionBinding(**BINDING)
        self.store = self.host.InspectionStore(self.path, self.binding, clock=lambda: NOW)
        values, self.raw = inputs()
        self.store.create_job("job-1", **values)
        self.store.start_attempt("job-1", "attempt-1", expected_revision=0)
        self.attachments = {}

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def run_adapter(self, evaluator=assessment):
        return run_review_attempt(self.store, "job-1", "attempt-1", trusted_binding=BINDING,
                                  loaded_model=MODEL, executor=ROUTE, check_bindings=CHECKS,
                                  read_evidence=lambda _id, _limit: self.raw, evaluate=evaluator,
                                  persist_attachment=lambda sha, raw: self.attachments.__setitem__(sha, raw),
                                  clock=lambda: NOW)

    def test_real_result_review_and_restart(self):
        answer = self.run_adapter()
        state = self.store.get("job-1")
        self.assertEqual(state["status"], "analysis_ready")
        self.assertEqual(state["result"]["outcome"], "review")
        receipt = self.store.review("job-1", "review-1", expected_revision=state["revision"],
                                    result_digest=state["result_digest"], decision="request_manual_review",
                                    reviewer_id="operator-1", reason="Reviewed synthetic integration fixture")
        self.assertFalse(receipt["inventory_changed"])
        self.assertFalse(receipt["accounting_changed"])
        self.assertIn(answer["attachment_sha256"], self.attachments)
        self.store.close()
        self.store = self.host.InspectionStore(self.path, self.binding, readonly=True, clock=lambda: NOW)
        self.assertEqual(self.store.get("job-1")["status"], "reviewed")

    def test_real_retry_invalidates_inflight_result(self):
        def evaluator(request):
            self.store.start_attempt("job-1", "attempt-2", expected_revision=1)
            return assessment(request)
        with self.assertRaises(StationAdapterError): self.run_adapter(evaluator)
        state = self.store.get("job-1")
        self.assertEqual(state["attempt"]["attempt_id"], "attempt-2")
        self.assertIsNone(state["result"])
        self.assertFalse(self.attachments)

    def test_real_review_cannot_turn_prototype_result_into_automatic_accept(self):
        self.run_adapter()
        state = self.store.get("job-1")
        with self.assertRaises(self.host.InspectionError):
            self.store.review("job-1", "review-1", expected_revision=state["revision"],
                              result_digest=state["result_digest"], decision="accept_checked_criteria",
                              reviewer_id="operator-1", reason="Attempted automatic acceptance")
        self.assertEqual(self.store.get("job-1")["status"], "analysis_ready")


if __name__ == "__main__":
    unittest.main()
