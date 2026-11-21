#!/usr/bin/env python3
"""Offline/development Vision Engine caller for the shipped JavaScript geometry.

Python standard library only; Node.js must be installed. No network and no shell.
This is NOT the in-process adapter for Diamond's packaged/Mac App Store runtime.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

MAX_REQUEST_BYTES = 1024 * 1024
CLI = Path(__file__).resolve().with_name("measurement-cli.cjs")


def measure(request: dict[str, Any], *, node_binary: str | None = None) -> dict[str, Any]:
    """Return the CLI result, raising ValueError for rejected geometry/input.

    node_binary is developer configuration; never populate it from an imported file.
    Binary path, arguments, and cwd are fixed independently of measurement contents.
    """
    if not isinstance(request, dict):
        raise ValueError("Measurement request must be a dictionary.")
    payload = json.dumps(request, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(payload) > MAX_REQUEST_BYTES:
        raise ValueError("Request exceeds the 1 MiB limit.")
    node = node_binary or shutil.which("node")
    if not node:
        raise RuntimeError("Node.js is required for this offline/development bridge.")
    completed = subprocess.run(
        [node, str(CLI)], input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=10, check=False, shell=False, cwd=str(CLI.parent),
    )
    if len(completed.stdout) > 2 * MAX_REQUEST_BYTES:
        raise RuntimeError("Measurement bridge returned an oversized response.")
    try:
        response = json.loads(completed.stdout)
    except (ValueError, UnicodeDecodeError) as exc:
        raise RuntimeError("Measurement bridge did not return JSON.") from exc
    if completed.returncode != 0 or not response.get("ok"):
        raise ValueError(response.get("error", {}).get("message", "Measurement was rejected."))
    return response["result"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", nargs="?", type=Path, help="JSON request file; reads stdin when omitted")
    args = parser.parse_args()
    try:
        if args.request:
            with args.request.open("rb") as stream:
                raw = stream.read(MAX_REQUEST_BYTES + 1)
        else:
            raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError("Request exceeds the 1 MiB limit.")
        result = measure(json.loads(raw))
        print(json.dumps({"ok": True, "result": result}, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"ok": False, "error": {"code": "BRIDGE_ERROR", "message": str(exc)}}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
