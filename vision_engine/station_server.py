"""Operator UI for the Inspection Station: a local web page (stdlib http.server, no extra dependencies).

  python -m vision_engine.cli station serve --root stations/line1 --backbone resnet18_in --port 8765
  open http://localhost:8765   (camera capture works on localhost; uploads work everywhere)

Binds to 127.0.0.1 by default. There is no authentication: do not expose it beyond the station's own network.
API (JSON):  GET /api/skus   POST /api/enroll?sku=..  POST /api/changeover?sku=..  POST /api/inspect?operator=..
             POST /api/ok?result_id=..&operator=..   POST /api/defect?result_id=..&operator=..
             GET /api/results?n=50 (signed records)  GET /api/verify (walk the hash chain)  GET /api/station
             GET /api/audit?n=50 (legacy log, unchanged for Diamond)
Refuses to start on anything but loopback: there is no authentication.
Image payloads are multipart file uploads (field "images") or a raw image body.
"""
from __future__ import annotations

import base64
import io
import json
import threading
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

from .station import Station

MAX_BODY = 64 * 2 ** 20


def _decode(blob: bytes) -> torch.Tensor:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 50_000_000                      # decompression-bomb guard
    im = Image.open(io.BytesIO(blob)).convert("RGB")
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)


def _heat_png(img: torch.Tensor, heat: np.ndarray) -> str:
    """Overlay: grey image + red where heat (threshold units) exceeds 0.5, opaque at >= 1."""
    from PIL import Image
    S = heat.shape[0]
    base = torch.nn.functional.interpolate(img[None].float(), size=(S, S), mode="bilinear", align_corners=False)[0]
    g = base.mean(0).numpy()
    a = np.clip((heat - 0.5) / 0.5, 0, 1)
    rgb = np.stack([g * (1 - a) + 255 * a, g * (1 - a), g * (1 - a)], -1).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(rgb).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


PAGE = (Path(__file__).with_name("station_ui.html"))


def make_handler(st: Station):
    lock = threading.Lock()          # one inspection at a time: the backbone is shared

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj, ctype="application/json"):
            b = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def _images(self):
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_BODY:
                raise ValueError("upload too large")
            body = self.rfile.read(n)
            ctype = self.headers.get("Content-Type", "")
            if ctype.startswith("multipart/form-data"):
                msg = BytesParser(policy=email_policy).parsebytes(
                    b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
                blobs = [p.get_payload(decode=True) for p in msg.iter_parts() if p.get_filename() or
                         p.get_param("name", header="content-disposition") == "images"]
            else:
                blobs = [body]
            imgs = [_decode(b) for b in blobs if b]
            if not imgs:
                raise ValueError("no images in request")
            return imgs

        def do_GET(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            try:
                if u.path == "/":
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if u.path == "/api/skus":
                    return self._send(200, {"active": st.active.sku if st.active else None, "skus": st.table(),
                                            "backbone": st.emb.spec, "fingerprint": st.emb.fingerprint})
                if u.path == "/api/results":                     # signed gg-inspection-result/1 records
                    n = int(q.get("n", ["50"])[0])
                    return self._send(200, list(st.results.records())[-n:])
                if u.path == "/api/verify":
                    return self._send(200, st.verify_results())
                if u.path == "/api/station":
                    return self._send(200, st.identity.meta)       # public: id, signing algorithm, public key
                if u.path == "/api/audit":
                    p = st.root / "audit.jsonl"
                    lines = p.read_text().splitlines()[-int(q.get("n", ["50"])[0]):] if p.exists() else []
                    return self._send(200, [json.loads(x) for x in lines])
                self._send(404, {"error": "not found"})
            except Exception as e:
                self._send(400, {"error": str(e)})

        def do_POST(self):
            u = urlparse(self.path); q = parse_qs(u.query); sku = q.get("sku", [None])[0]
            rid, op = q.get("result_id", [None])[0] or None, q.get("operator", [None])[0] or None
            try:
                with lock:
                    if u.path == "/api/changeover":
                        return self._send(200, st.changeover(sku).summary())
                    imgs = self._images()
                    if u.path == "/api/enroll":
                        m = st.enroll(sku, imgs, bank_budget=int(q.get("budget", ["1000"])[0]))
                        return self._send(200, m.summary())
                    if u.path == "/api/inspect":
                        out = []
                        for img, v in zip(imgs, st.inspect(imgs, operator_id=op)):
                            d = v.to_dict(); d["overlay"] = _heat_png(img, v.heatmap); out.append(d)
                        return self._send(200, out)
                    if u.path == "/api/ok":
                        return self._send(200, st.mark_ok(imgs, result_id=rid, operator_id=op))
                    if u.path == "/api/defect":
                        return self._send(200, st.mark_defect(imgs, result_id=rid, operator_id=op))
                self._send(404, {"error": "not found"})
            except Exception as e:
                self._send(400, {"error": str(e)})

    return H


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def serve(st: Station, host: str = "127.0.0.1", port: int = 8765):
    if host not in LOOPBACK:   # no authentication exists, so the API must never be reachable from another machine
        raise SystemExit(f"refusing to listen on {host!r}: the station server is loopback-only (127.0.0.1 / ::1)")
    srv = ThreadingHTTPServer((host, port), make_handler(st))
    print(f"Inspection Station on http://{host}:{port}  (backbone {st.emb.spec['backbone']}, "
          f"fingerprint {st.emb.fingerprint}, {len(st.skus())} SKUs)")
    srv.serve_forever()
