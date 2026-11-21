"""HTTP route integration checks using a local server in the same process.

These verify real handlers, payloads and conservative result semantics. They do
not replace browser, layout, native capture, or production deployment testing.
"""
import base64
import hashlib
import http.client
from http.server import HTTPServer
import json
from pathlib import Path
import shutil
import threading
import unittest

from photo_measure_vision.server import Handler, MAX_BODY

ROOT = Path(__file__).resolve().parents[1]


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_port
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.config = json.loads((ROOT / "examples" / "image_config.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            payload = response.read()
            return response.status, dict(response.getheaders()), payload
        finally:
            connection.close()

    def post(self, path, value):
        status, headers, body = self.request("POST", path, json.dumps(value),
                                            {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.port}"})
        return status, json.loads(body)

    def scene_request(self, name="batch_scene.png", **overrides):
        value = {"data_base64": base64.b64encode((ROOT / "examples" / name).read_bytes()).decode(),
                 "kind": "image", "mode": "compare", **self.config}
        value.update(overrides)
        return value

    def test_static_routes_and_security_headers(self):
        for path in ("/", "/app.js", "/style.css", "/health", "/demo/scene.png", "/demo/good.png", "/demo/config.json"):
            with self.subTest(path=path):
                status, headers, body = self.request("GET", path)
                self.assertEqual(status, 200)
                self.assertTrue(body)
                self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
                self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
                self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(self.request("GET", "/../README.md")[0], 404)

    def test_origin_host_content_type_and_length_gates(self):
        self.assertEqual(self.request("GET", "/health", headers={"Host": "attacker.invalid"})[0], 403)
        self.assertEqual(self.request("POST", "/api/preview", "{}", {"Content-Type": "application/json", "Origin": "https://attacker.invalid"})[0], 403)
        self.assertEqual(self.request("POST", "/api/preview", "{}", {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("POST", "/api/preview", "{}", {"Content-Type": "application/json", "Content-Length": str(MAX_BODY+1)})[0], 413)
        self.assertEqual(self.request("POST", "/api/preview", "", {"Content-Type": "application/json", "Content-Length": "0"})[0], 413)

    def test_invalid_payloads_are_errors(self):
        self.assertEqual(self.post("/api/preview", None)[0], 400)
        self.assertEqual(self.post("/api/preview", {"data_base64": "not base64"})[0], 400)
        self.assertEqual(self.post("/api/preview", {"data_base64": "YQ==", "kind": "unknown"})[0], 400)
        self.assertEqual(self.post("/api/analyze", self.scene_request(mode="unknown"))[0], 400)
        self.assertEqual(self.post("/api/missing", {})[0], 404)

    def test_preview_exact_normalized_raster(self):
        status, preview = self.post("/api/preview", self.scene_request())
        self.assertEqual(status, 200, preview)
        self.assertEqual((preview["width"], preview["height"]), (800, 480))
        self.assertTrue(preview["metadata"]["orientation_normalized"])
        source = (ROOT / "examples" / "batch_scene.png").read_bytes()
        self.assertEqual(preview["metadata"]["sha256"], hashlib.sha256(source).hexdigest())
        self.assertTrue(base64.b64decode(preview["png_base64"]).startswith(b"\x89PNG"))

    def test_compare_and_measure_routes(self):
        status, data = self.post("/api/analyze", self.scene_request())
        self.assertEqual(status, 200, data)
        self.assertEqual(data["report"]["summary"]["status_counts"], {"peer-consistent": 5, "different": 1})
        self.assertTrue(data["report"]["review_required"])
        self.assertEqual(data["report"]["validation_status"], "synthetic")
        status, data = self.post("/api/analyze", self.scene_request(mode="measure"))
        self.assertEqual(status, 200, data)
        self.assertEqual(data["report"]["summary"]["status_counts"], {"measured": 6})
        widths = [round(item["metrics"]["width_m"], 6) for item in data["report"]["objects"]]
        self.assertEqual(widths, [.1, .1, .1, .1, .1, .08])

    def test_batch_approval_and_inspection_routes(self):
        status, data = self.post("/api/analyze", self.scene_request("known_good_scene.png"))
        self.assertEqual(status, 200, data)
        approval = {"report": data["report"], "approved_ids": ["item-001", "item-002", "item-003"],
                    "approved_by": "Synthetic HTTP integration test", "family": "default", "comparable_pose": True}
        status, enrolled = self.post("/api/enroll", approval)
        self.assertEqual(status, 200, enrolled)
        self.assertEqual(enrolled["bank"]["reference_count"], 3)
        status, inspected = self.post("/api/analyze", self.scene_request(mode="inspect", bank=enrolled["bank"]))
        self.assertEqual(status, 200, inspected)
        self.assertEqual(inspected["report"]["summary"]["status_counts"], {"reference-consistent": 5, "suspected-difference": 1})
        bad_bank = dict(enrolled["bank"], bank_sha256="0" * 64)
        self.assertEqual(self.post("/api/analyze", self.scene_request(mode="inspect", bank=bad_bank))[0], 400)
        approval["report"]["media"]["kind"] = "video"
        self.assertEqual(self.post("/api/enroll", approval)[0], 400)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Optional FFmpeg video decoder is unavailable")
    def test_video_preview_analysis_and_calibration_gate(self):
        value = {"data_base64": base64.b64encode((ROOT / "examples" / "batch_video.mp4").read_bytes()).decode(),
                 "kind": "video", "mode": "compare", "comparable_pose": True, "synthetic": True}
        status, preview = self.post("/api/preview", value)
        self.assertEqual(status, 200, preview)
        self.assertEqual((preview["width"], preview["height"]), (800, 480))
        status, data = self.post("/api/analyze", value)
        self.assertEqual(status, 200, data)
        self.assertEqual(len(data["report"]["frames"]), 6)
        self.assertEqual(len(data["report"]["tracks"]), 6)
        self.assertEqual(len(data["frame_previews"]), 6)
        self.assertTrue(all(item["observations"] == 6 for item in data["report"]["tracks"]))
        self.assertEqual(data["report"]["summary"]["status_counts"], {"peer-consistent": 5, "different": 1})
        value["calibration"] = self.config["calibration"]
        self.assertEqual(self.post("/api/analyze", value)[0], 400)


if __name__ == "__main__":
    unittest.main()
