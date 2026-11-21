"""Real loopback HTTP checks for the spatial UI and reconstruction endpoint.

These tests exercise server handlers and a rendered-video reconstruction. They
are not browser-layout, native compilation, or physical-accuracy validation.
"""
import base64
from copy import deepcopy
import hashlib
import http.client
from http.server import HTTPServer
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import shutil
import threading
import unittest

from PIL import Image

from photo_measure_vision.server import Handler, MAX_BODY

ROOT = Path(__file__).resolve().parents[1]
SPATIAL = ROOT / "examples" / "spatial"
VIDEO_AVAILABLE = bool(shutil.which("ffmpeg") and shutil.which("ffprobe") and importlib.util.find_spec("cv2"))


class SpatialServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_port
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.config = json.loads((SPATIAL / "config.json").read_text())
        cls.clip = (SPATIAL / "scene.mp4").read_bytes()
        cls.clip_base64 = base64.b64encode(cls.clip).decode("ascii")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def post(self, request):
        status, headers, payload = self.request("POST", "/api/spatial/analyze", json.dumps(request),
            {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        return status, json.loads(payload)

    def valid_request(self):
        return {**deepcopy(self.config), "data_base64": self.clip_base64}

    def assert_error(self, request, expected_text=None):
        status, payload = self.post(request)
        self.assertGreaterEqual(status, 400, payload)
        self.assertLess(status, 500, payload)
        self.assertIn("error", payload)
        self.assertNotIn("report", payload)
        if expected_text:
            self.assertIn(expected_text.lower(), payload["error"].lower())

    def test_spatial_default_and_still_mode_routes(self):
        for route in ("/", "/3d"):
            with self.subTest(route=route):
                status, headers, body = self.request("GET", route)
                self.assertEqual(status, 200)
                self.assertIn(b"spatial.js", body)
                self.assertIn(b'id="viewer"', body)
                self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
                self.assertEqual(headers["Cache-Control"], "no-store")
        status, _, body = self.request("GET", "/photo")
        self.assertEqual(status, 200)
        self.assertIn(b"app.js", body)
        self.assertNotIn(b"spatial.js", body)
        self.assertEqual(self.request("GET", "/../photo_measure_vision/server.py")[0], 404)

    def test_spatial_assets_match_packaged_bytes(self):
        assets = {
            "/spatial.js": ROOT / "ui" / "spatial.js",
            "/spatial.css": ROOT / "ui" / "spatial.css",
            "/demo/spatial/scene.mp4": SPATIAL / "scene.mp4",
            "/demo/spatial/config.json": SPATIAL / "config.json",
            "/demo/spatial/marker.svg": SPATIAL / "marker.svg",
        }
        for route, file in assets.items():
            with self.subTest(route=route):
                status, headers, body = self.request("GET", route)
                self.assertEqual(status, 200)
                self.assertEqual(hashlib.sha256(body).digest(), hashlib.sha256(file.read_bytes()).digest())
                self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertTrue(self.config["synthetic"])
        self.assertTrue(self.config["reference"]["size_verified"])

    def test_request_boundary_rejects_invalid_origin_type_and_size(self):
        route = "/api/spatial/analyze"
        self.assertEqual(self.request("POST", route, "{}", {"Content-Type": "application/json", "Origin": "https://foreign.invalid"})[0], 403)
        self.assertEqual(self.request("POST", route, "{}", {"Content-Type": "application/json", "Host": "foreign.invalid"})[0], 403)
        self.assertEqual(self.request("POST", route, "{}", {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("POST", route, "{}", {"Content-Type": "application/json", "Content-Length": str(MAX_BODY + 1)})[0], 413)
        self.assert_error(None)
        self.assert_error({"data_base64": "not a base64 clip"})

    def test_camera_profile_is_required_before_decode(self):
        value = self.valid_request()
        del value["intrinsics"]
        self.assert_error(value, "camera profile")
        value["intrinsics"] = None
        self.assert_error(value, "camera profile")

    @unittest.skipUnless(VIDEO_AVAILABLE, "Optional spatial/video dependencies are unavailable")
    def test_reference_static_scene_and_raster_gates(self):
        value = self.valid_request()
        value["reference"]["size_verified"] = False
        self.assert_error(value, "verif")
        value = self.valid_request()
        value["static_scene"] = False
        self.assert_error(value, "stationary")
        value = self.valid_request()
        value["intrinsics"]["width"] += 1
        self.assert_error(value, "raster")
        value = self.valid_request()
        value["dense"] = "true"
        self.assert_error(value, "boolean")

    @unittest.skipUnless(VIDEO_AVAILABLE, "Optional spatial/video dependencies are unavailable")
    def test_rendered_video_reconstructs_with_source_evidence_and_previews(self):
        request = self.valid_request()
        request["foreground_baseline"] = True
        status, payload = self.post(request)
        self.assertEqual(status, 200, payload)
        report = payload["report"]
        self.assertEqual(report["schema_version"], "diamond-spatial/1")
        self.assertEqual(report["status"], "reconstructed")
        self.assertEqual(report["validation_status"], "synthetic")
        self.assertTrue(report["review_required"])
        self.assertTrue(report["quality"]["measurement_eligible"])
        self.assertFalse(report["quality"]["complete_object_coverage"])
        self.assertIsNone(report["uncertainty_m"])
        self.assertGreaterEqual(len(report["points"]), 100)
        self.assertEqual(len(report["objects"]), 3)
        self.assertGreaterEqual(sum(f["world_from_camera"] is not None for f in report["frames"]), 3)
        self.assertEqual(report["media"]["sha256"], hashlib.sha256(self.clip).hexdigest())
        self.assertEqual(report["media"]["kind"], "video")
        self.assertTrue(report["evidence"]["derived_evidence"])
        self.assertEqual(report["evidence"]["reference"], self.config["reference"])
        frames = {f["frame_id"]: f for f in report["frames"]}
        self.assertEqual({p["frame_index"] for p in payload["frame_previews"]}, set(frames))
        self.assertEqual(len(report["evidence"]["frames"]), len(frames))
        for evidence_frame in report["evidence"]["frames"]:
            self.assertEqual(len(evidence_frame["working_raster_sha256"]), 64)
            self.assertEqual(evidence_frame["intrinsics"], self.config["intrinsics"])
        for preview in payload["frame_previews"]:
            data = base64.b64decode(preview["jpeg_base64"], validate=True)
            with Image.open(BytesIO(data)) as image:
                self.assertEqual(image.format, "JPEG")
                frame = frames[preview["frame_index"]]
                # Preview is scaled for display; reconstruction keeps its own
                # exact raster coordinates. This fixture is already <=960 px.
                self.assertEqual(image.size, (frame["width"], frame["height"]))


if __name__ == "__main__":
    unittest.main()
