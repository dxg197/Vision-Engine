"""Development-only bounded FFmpeg decoder for short local video files.

The production SDK accepts decoded frames in-process. This helper intentionally
does not hide FFmpeg subprocesses inside the Station adapter or a mobile SDK.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from PIL import Image

MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_SOURCE_PIXELS = 8_847_360


def _run(command: list[str], timeout: int) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                check=False, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("video decode exceeded its processing time limit") from exc
    except OSError as exc:
        raise ValueError("could not execute the local video decoder") from exc
    if result.returncode:
        # Do not leak filesystem paths or untrusted metadata from decoder logs.
        raise ValueError("video could not be decoded as a supported local clip")
    return result


def decode_video(path, *, sample_fps: float = 2, max_duration_s: float = 15,
                 max_frames: int = 30, max_edge: int = 1280) -> dict:
    """Read MP4/MOV/WebM clips, sampling at most 30 normalized frames.

    Timestamps identify the selected decoded source frames in a timeline whose
    first decoded frame is zero. They are not evenly spaced synthetic frames.
    ``frame_index`` is the sample sequence index, not the source codec index.
    FFmpeg applies rotation metadata before the filter/PNG output stages.
    """
    if isinstance(sample_fps, bool) or not isinstance(sample_fps, (int, float)) or not math.isfinite(sample_fps) or not 0.1 <= sample_fps <= 4:
        raise ValueError("sample_fps must be between 0.1 and 4")
    if isinstance(max_duration_s, bool) or not isinstance(max_duration_s, (int, float)) or not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 15:
        raise ValueError("max_duration_s must be greater than zero and at most 15")
    if type(max_frames) is not int or not 1 <= max_frames <= 30:
        raise ValueError("max_frames must be an integer from 1 to 30")
    if type(max_edge) is not int or not 64 <= max_edge <= 1280:
        raise ValueError("max_edge must be an integer from 64 to 1280")
    path = Path(path).resolve()
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_VIDEO_BYTES:
        raise ValueError("video must be a local regular file no larger than 100 MiB")
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise ValueError("development video decoding requires FFmpeg and ffprobe on PATH; production hosts should supply decoded frames")
    # Decode and hash one immutable local snapshot. The caller's source path
    # may be replaced while a background import runs; that must not bind a
    # report to different bytes from those actually decoded.
    with tempfile.TemporaryDirectory(prefix="photo-measure-video-") as temp:
        snapshot = Path(temp) / "clip.bin"
        copied = 0
        with path.open("rb") as source, snapshot.open("wb") as target:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                copied += len(chunk)
                if copied > MAX_VIDEO_BYTES:
                    raise ValueError("video grew beyond the 100 MiB import limit")
                target.write(chunk)
        return _decode_snapshot(snapshot, ffmpeg=ffmpeg, ffprobe=ffprobe,
                                sample_fps=sample_fps, max_duration_s=max_duration_s,
                                max_frames=max_frames, max_edge=max_edge)


def _decode_snapshot(path: Path, *, ffmpeg: str, ffprobe: str, sample_fps: float,
                     max_duration_s: float, max_frames: int, max_edge: int) -> dict:
    probe = _run([ffprobe, "-v", "error", "-protocol_whitelist", "file,pipe",
                  "-format_whitelist", "mov,matroska,webm", "-select_streams", "v:0",
                  "-show_entries", "stream=width,height,duration:format=duration,format_name",
                  "-of", "json", str(path)], 10)
    try:
        metadata = json.loads(probe.stdout)
        stream = metadata["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
        durations = [float(v) for v in
                     (stream.get("duration"), metadata.get("format", {}).get("duration"))
                     if v not in (None, "N/A")]
        duration = max(durations)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise ValueError("video must report finite dimensions and duration") from exc
    if width < 2 or height < 2 or width * height > MAX_SOURCE_PIXELS:
        raise ValueError("video source exceeds the supported pixel budget")
    if not math.isfinite(duration) or duration <= 0 or duration > max_duration_s + 0.01:
        raise ValueError(f"video must be no longer than {max_duration_s:g} seconds")
    effective_fps = min(float(sample_fps), max_frames / duration)
    interval = 1 / effective_fps
    frame_filter = ("setpts=PTS-STARTPTS,"
                    f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{interval:.12g})',"
                    f"scale=w='min({max_edge},iw)':h='min({max_edge},ih)':force_original_aspect_ratio=decrease,"
                    "showinfo")
    with tempfile.TemporaryDirectory(prefix="photo-measure-frames-") as temp:
        target = str(Path(temp) / "frame-%03d.png")
        result = _run([ffmpeg, "-hide_banner", "-nostdin", "-v", "info",
                       "-protocol_whitelist", "file,pipe", "-format_whitelist", "mov,matroska,webm",
                       "-i", str(path), "-map", "0:v:0", "-an", "-sn", "-dn",
                       "-t", str(max_duration_s), "-vf", frame_filter,
                       "-vsync", "0", "-frames:v", str(max_frames), "-threads", "1", target], 45)
        timestamps = [float(value) for value in re.findall(
            rb"\bn:\s*\d+\s+pts:\s*[-\d]+\s+pts_time:([-+\d.eE]+)", result.stderr)]
        files = sorted(Path(temp).glob("frame-*.png"))
        if not files or len(files) > max_frames or len(timestamps) < len(files):
            raise ValueError("video decoder did not produce a bounded timestamped frame sequence")
        frames, previous = [], -1.0
        for frame_index, (file, timestamp) in enumerate(zip(files, timestamps)):
            if not math.isfinite(timestamp) or timestamp < 0 or timestamp <= previous or timestamp > max_duration_s + 0.01:
                raise ValueError("video frame timestamps are not strictly increasing within the clip")
            previous = timestamp
            with Image.open(file) as decoded:
                if decoded.width > max_edge or decoded.height > max_edge:
                    raise ValueError("video output exceeded the working frame limit")
                image = decoded.convert("RGB").copy()
            frames.append({"image": image, "timestamp_s": timestamp,
                           "frame_index": frame_index, "orientation_normalized": True,
                           "working_raster_sha256": hashlib.sha256(image.tobytes()).hexdigest()})
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"metadata": {
        "kind": "video", "sha256": digest.hexdigest(),
        "byte_length": path.stat().st_size, "duration_s": duration,
        "original_width": width, "original_height": height,
        "width": frames[0]["image"].width, "height": frames[0]["image"].height,
        "orientation_normalized": True, "sampled_frames": len(frames),
        "requested_sample_fps": float(sample_fps), "effective_sample_fps": effective_fps,
        "timestamp_basis": "decoded_source_pts_relative_to_first_frame",
        "decoder": "ffmpeg-development-only", "derived_evidence": True,
    }, "frames": frames}
