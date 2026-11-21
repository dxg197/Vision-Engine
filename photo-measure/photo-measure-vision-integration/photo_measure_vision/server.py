"""Loopback-only development UI. This is not a production Diamond network service."""
from __future__ import annotations
import base64
import binascii
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
import tempfile
import sysconfig
from urllib.parse import urlparse

from .images import load_image
from .pipeline import analyze_image, analyze_frames
from .references import enroll_reference_bank
from .video import decode_video

ROOT = Path(__file__).resolve().parent.parent
if not (ROOT / "ui/index.html").is_file():
    ROOT = Path(sysconfig.get_path("data")) / "share/photo-measure-vision"
MAX_BODY = 70 * 1024 * 1024
ASSETS = {"/": ("ui/spatial.html", "text/html; charset=utf-8"),
          "/photo": ("ui/index.html", "text/html; charset=utf-8"),
          "/3d": ("ui/spatial.html", "text/html; charset=utf-8"),
          "/spatial.js": ("ui/spatial.js", "application/javascript; charset=utf-8"),
          "/spatial.css": ("ui/spatial.css", "text/css; charset=utf-8"),
          "/app.js": ("ui/app.js", "application/javascript; charset=utf-8"),
          "/style.css": ("ui/style.css", "text/css; charset=utf-8"),
          "/demo/scene.png": ("examples/batch_scene.png", "image/png"),
          "/demo/good.png": ("examples/known_good_scene.png", "image/png"),
          "/demo/scene.mp4": ("examples/batch_video.mp4", "video/mp4"),
          "/demo/config.json": ("examples/image_config.json", "application/json"),
          "/demo/spatial/scene.mp4": ("examples/spatial/scene.mp4", "video/mp4"),
          "/demo/spatial/config.json": ("examples/spatial/config.json", "application/json"),
          "/demo/spatial/marker.svg": ("examples/spatial/marker.svg", "image/svg+xml")}


def _png(image):
    output = BytesIO()
    image.save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def _jpeg_preview(image):
    preview = image.copy()
    preview.thumbnail((960, 960))
    output = BytesIO()
    preview.save(output, format="JPEG", quality=82)
    return base64.b64encode(output.getvalue()).decode("ascii")


class Handler(BaseHTTPRequestHandler):
    server_version = "PhotoMeasureLocal/0.2"

    def log_message(self, fmt, *args):
        # No request bodies, image bytes, or reference banks enter logs.
        pass

    def send_bytes(self, payload, mime="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, value, code=200):
        self.send_bytes(json.dumps(value, allow_nan=False).encode(), code=code)

    def valid_request_origin(self):
        port = self.server.server_port
        allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host") not in allowed_hosts:
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin in {f"http://{host}" for host in allowed_hosts}

    def do_GET(self):
        if not self.valid_request_origin():
            return self.send_json({"error": "Only this loopback origin is accepted"}, 403)
        path = urlparse(self.path).path
        if path == "/health":
            return self.send_json({"ok": True, "version": "0.2.0", "deployment": "local-development"})
        if path not in ASSETS:
            return self.send_json({"error": "Not found"}, 404)
        relative, mime = ASSETS[path]
        try:
            self.send_bytes((ROOT / relative).read_bytes(), mime)
        except OSError:
            self.send_json({"error": "Demo asset unavailable; run scripts/generate_examples.py"}, 404)

    def do_POST(self):
        if not self.valid_request_origin():
            return self.send_json({"error": "Only this loopback origin is accepted"}, 403)
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.send_json({"error": "Content-Type must be application/json"}, 415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                return self.send_json({"error": "Request exceeds the local app limit"}, 413)
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict):
                raise ValueError("Request must be an object")
            path = urlparse(self.path).path
            if path == "/api/spatial/analyze":
                from .spatial import analyze_spatial_frames
                data = base64.b64decode(request["data_base64"], validate=True)
                if not 0 < len(data) <= 50 * 1024 * 1024:
                    raise ValueError("Choose a nonempty clip no larger than 50 MiB")
                if request.get("intrinsics") is None:
                    raise ValueError("A camera profile matching the decoded working raster is required")
                with tempfile.TemporaryDirectory(prefix="diamond-spatial-") as directory:
                    video_path = Path(directory) / "input.video"
                    video_path.write_bytes(data)
                    decoded = decode_video(video_path)
                    report = analyze_spatial_frames(decoded["frames"],
                        intrinsics=request["intrinsics"], reference=request.get("reference"),
                        static_scene=request.get("static_scene", False),
                        dense=request.get("dense", False),
                        foreground_baseline=request.get("foreground_baseline", False),
                        comparable_coverage=request.get("comparable_coverage", False),
                        media=decoded["metadata"], synthetic=request.get("synthetic", False))
                    previews = [{"frame_index": f["frame_index"], "jpeg_base64": _jpeg_preview(f["image"])}
                                for f in decoded["frames"]]
                    return self.send_json({"report": report, "frame_previews": previews})
            if path == "/api/enroll":
                report = request["report"]
                if report.get("schema_version") != "photo-measure-vision/1" or report.get("media", {}).get("kind") != "image":
                    raise ValueError("Enroll selected known-good items from a still image")
                bank = enroll_reference_bank(report["objects"], approved_ids=request["approved_ids"],
                    approved_by=request["approved_by"], family=request.get("family", "default"),
                    comparable_pose=request.get("comparable_pose", False), limits=request.get("limits"))
                return self.send_json({"bank": bank})
            if path not in {"/api/preview", "/api/analyze"}:
                return self.send_json({"error": "Not found"}, 404)
            data = base64.b64decode(request["data_base64"], validate=True)
            kind = request.get("kind", "image")
            if kind not in {"image", "video"}:
                raise ValueError("kind must be image or video")
            if len(data) > (50 if kind == "video" else 25) * 1024 * 1024:
                raise ValueError("File exceeds 50 MiB video or 25 MiB still limit")
            config = {"mode": request.get("mode", "compare"),
                      "comparable_pose": request.get("comparable_pose", False),
                      "options": request.get("options"), "bank": request.get("bank"),
                      "synthetic": request.get("synthetic", False)}
            if kind == "image":
                image, metadata = load_image(data)
                preview = {"png_base64": _png(image), "width": image.width,
                           "height": image.height, "metadata": metadata}
                if path == "/api/preview":
                    return self.send_json(preview)
                config["calibration"] = request.get("calibration")
                report = analyze_image(data, **config)
                return self.send_json({"report": report, "preview": preview})
            if request.get("calibration") is not None:
                raise ValueError("Video UI uses pixels; use SDK frame-specific calibration for metric video")
            # A fixed temporary filename never incorporates user-controlled paths.
            with tempfile.TemporaryDirectory(prefix="photo-measure-") as directory:
                video_path = Path(directory) / "input.video"
                video_path.write_bytes(data)
                if path == "/api/preview":
                    decoded = decode_video(video_path)
                    image = decoded["frames"][0]["image"]
                    return self.send_json({"png_base64": _png(image), "width": image.width,
                        "height": image.height, "metadata": decoded["metadata"]})
                decoded = decode_video(video_path)
                report = analyze_frames(decoded["frames"], media={**decoded["metadata"], "kind": "video"}, **config)
                previews = [{"frame_index": f["frame_index"], "jpeg_base64": _jpeg_preview(f["image"])}
                            for f in decoded["frames"]]
                return self.send_json({"report": report, "frame_previews": previews})
        except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError, binascii.Error) as error:
            self.send_json({"error": str(error)}, 400)


def serve(port=8765):
    if not isinstance(port, int) or not 1024 <= port <= 65535:
        raise ValueError("Choose a port from 1024 to 65535")
    server = HTTPServer(("127.0.0.1", port), Handler)
    server.timeout = 30
    print(f"Photo Measure local development app: http://127.0.0.1:{port}", flush=True)
    print("Images stay on this computer. Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
