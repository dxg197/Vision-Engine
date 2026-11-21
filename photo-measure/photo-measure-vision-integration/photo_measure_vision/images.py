"""Bounded still-image ingestion and a transparent controlled-scene baseline.

The foreground detector is intentionally limited: separated objects on a plain
background. Production Vision Engine instance masks can replace it in-process.
"""
from __future__ import annotations

import hashlib
import io
import math
import warnings as pywarnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import ndimage

from .geometry import calibrate_rectangle, mask_measurements

MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_SOURCE_PIXELS = 24_000_000
MAX_WORKING_PIXELS = 4_000_000


def load_image(data: bytes, max_edge: int = 1600) -> tuple[Image.Image, dict]:
    if not isinstance(data, bytes) or not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("image must be nonempty bytes no larger than 25 MiB")
    if type(max_edge) is not int or not 64 <= max_edge <= 2000:
        raise ValueError("max_edge must be an integer from 64 to 2000")
    try:
        with pywarnings.catch_warnings():
            pywarnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as original:
                if original.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("supported still formats are JPEG, PNG, and WebP")
                if getattr(original, "n_frames", 1) != 1:
                    raise ValueError("animated images must use the video/frame API")
                if original.width * original.height > MAX_SOURCE_PIXELS:
                    raise ValueError("original image exceeds the 24 megapixel limit")
                source_width, source_height, fmt = original.width, original.height, original.format
                normalized = ImageOps.exif_transpose(original)
                oriented_size = normalized.size
                # Alpha compositing is explicit and deterministic; transparent
                # pixels are not secretly treated as black foreground objects.
                if "A" in normalized.getbands() or "transparency" in normalized.info:
                    rgba = normalized.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    background.alpha_composite(rgba)
                    normalized = background.convert("RGB")
                else:
                    normalized = normalized.convert("RGB")
                normalized.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                normalized.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("invalid or excessive image") from exc
    metadata = {
        "kind": "image", "sha256": hashlib.sha256(data).hexdigest(),
        "byte_length": len(data), "mime_type": Image.MIME[fmt],
        "original_width": source_width, "original_height": source_height,
        "oriented_original_width": oriented_size[0],
        "oriented_original_height": oriented_size[1],
        "width": normalized.width, "height": normalized.height,
        "orientation_normalized": True,
        "working_raster_sha256": hashlib.sha256(normalized.tobytes()).hexdigest(),
        "resized": normalized.size != oriented_size,
    }
    return normalized, metadata


def _number_option(options: dict, name: str, default: float, low: float, high: float) -> float:
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return float(value)


def _foreground_masks(rgb: np.ndarray, options: dict) -> tuple[list[dict], list[str], bool]:
    threshold = _number_option(options, "background_threshold", 45, 3, 255)
    min_area = int(_number_option(options, "min_area_px", 100, 4, MAX_WORKING_PIXELS))
    max_objects = int(_number_option(options, "max_objects", 30, 1, 100))
    family = options.get("family", "default")
    if not isinstance(family, str) or not family or len(family) > 128:
        raise ValueError("family must be a nonempty string of at most 128 characters")
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    background = np.median(border, axis=0)
    border_distance = np.linalg.norm(border.astype(float) - background, axis=1)
    unstable_border = float(np.mean(border_distance > threshold / 2)) > 0.05
    warnings = ["Foreground baseline assumes separate objects on a plain, uniformly lit background.",
                "Verify one mask per physical item; touching items and shadows can merge into a silhouette."]
    if unstable_border:
        warnings.append("The image border is not a uniform background; use Vision masks or retake the scene.")
    distance = np.linalg.norm(rgb.astype(np.float32) - background, axis=2)
    foreground = distance > threshold
    labels, count = ndimage.label(foreground)
    objects = []
    # Use label slice bounds so extracting many small components cannot scan the
    # whole image once per isolated noise pixel.
    regions = ndimage.find_objects(labels)
    for component, region in enumerate(regions, 1):
        if region is None:
            continue
        part = labels[region] == component
        if int(part.sum()) < min_area:
            continue
        mask = np.zeros(labels.shape, dtype=bool)
        mask[region] = part
        objects.append({"mask": mask, "family": family})
        if len(objects) > max_objects:
            raise ValueError(f"more than {max_objects} foreground objects; narrow the scene or supply selected masks")
    objects.sort(key=lambda item: tuple(float(v) for v in ndimage.center_of_mass(item["mask"])))
    for index, item in enumerate(objects, 1):
        item["instance_id"] = f"item-{index:03d}"
    if not objects:
        warnings.append("No separated foreground objects were found; increase contrast or supply Vision masks.")
    return objects, warnings, not unstable_border


def _features(rgb: np.ndarray, mask: np.ndarray, bbox: list[int], metrics: dict) -> dict:
    x, y, width, height = bbox
    crop_rgb = rgb[y:y+height, x:x+width]
    crop_mask = mask[y:y+height, x:x+width]
    pixels = rgb[mask].astype(np.float64) / 255
    gray = np.dot(crop_rgb.astype(float) / 255, [0.2126, 0.7152, 0.0722])
    # Masked-out locations are fixed white. This exposes missing material/hole
    # differences while keeping background color from changing the descriptor.
    descriptor = np.where(crop_mask, gray, 1.0)
    grid = Image.fromarray(np.uint8(np.clip(descriptor * 255, 0, 255))).resize((8, 8), Image.Resampling.BOX)
    filled = ndimage.binary_fill_holes(crop_mask)
    hole_area = int(np.count_nonzero(filled & ~crop_mask))
    edge_x = np.abs(np.diff(gray, axis=1))
    edge_y = np.abs(np.diff(gray, axis=0))
    valid_x = crop_mask[:, 1:] & crop_mask[:, :-1]
    valid_y = crop_mask[1:] & crop_mask[:-1]
    edge_sum = float(edge_x[valid_x].sum() + edge_y[valid_y].sum())
    edge_count = int(valid_x.sum() + valid_y.sum())
    return {
        "aspect_ratio": float(metrics["width_px"] / metrics["height_px"]),
        "fill_ratio": float(metrics["area_px2"] / (metrics["width_px"] * metrics["height_px"])),
        "mean_rgb": [float(v) for v in pixels.mean(axis=0)],
        "gray_grid": [float(v) / 255 for v in np.asarray(grid).ravel()],
        "hole_ratio": float(hole_area / max(1, int(filled.sum()))),
        "edge_energy": edge_sum / max(1, edge_count),
    }


def extract_observations(image: Image.Image, *, calibration: dict | None = None,
                         masks: list[dict] | None = None, options: dict | None = None) -> dict:
    """Extract one observation per full-frame mask or separated foreground item.

    Caller masks must be boolean arrays, exactly the working raster shape, and
    nonoverlapping. A mask can contain holes but must represent one connected
    object. These strict checks make an accidental crop/rotation mismatch fail.
    """
    if not isinstance(image, Image.Image) or image.width < 2 or image.height < 2:
        raise ValueError("image must be a decoded PIL image of at least 2 by 2 pixels")
    if image.width * image.height > MAX_WORKING_PIXELS or max(image.size) > 4000:
        raise ValueError("working image exceeds the four megapixel or 4000 pixel edge limit")
    options = options or {}
    if not isinstance(options, dict):
        raise ValueError("options must be an object")
    rgb = np.asarray(image.convert("RGB"))
    cal = calibrate_rectangle(calibration, image.size) if calibration is not None else None
    if masks is None:
        masks, warnings, scene_usable = _foreground_masks(rgb, options)
        source = "foreground-baseline"
    else:
        if not isinstance(masks, (list, tuple)) or len(masks) > 100:
            raise ValueError("masks must be a list of at most 100 instances")
        warnings = ["Vision masks require validation for the object family, view, and lighting."]
        scene_usable, source = True, "vision-mask"
    occupied = np.zeros((image.height, image.width), dtype=bool)
    seen = set()
    observations = []
    for item in masks:
        if not isinstance(item, dict):
            raise ValueError("each mask entry must be an object")
        instance_id = item.get("instance_id")
        family = item.get("family", options.get("family", "default"))
        if not isinstance(instance_id, str) or not instance_id or len(instance_id) > 128 or instance_id in seen:
            raise ValueError("instance IDs must be nonempty, unique strings of at most 128 characters")
        if not isinstance(family, str) or not family or len(family) > 128:
            raise ValueError("family must be a nonempty string of at most 128 characters")
        seen.add(instance_id)
        mask = np.asarray(item.get("mask"))
        if mask.dtype != np.bool_ or mask.shape != occupied.shape or not mask.any():
            raise ValueError("each mask must be a nonempty full working raster boolean array")
        if np.any(occupied & mask):
            raise ValueError("instance masks overlap; resolve ownership before measurement")
        occupied |= mask
        labels, components = ndimage.label(mask)
        reasons = []
        if components != 1:
            reasons.append("mask_has_disconnected_regions")
        if not scene_usable:
            reasons.append("background_not_uniform")
        clipped = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        if clipped:
            reasons.append("object_touches_image_border")
        if mask.sum() < 16:
            reasons.append("object_too_small")
        yy, xx = np.nonzero(mask)
        bbox = [int(xx.min()), int(yy.min()), int(xx.max()-xx.min()+1), int(yy.max()-yy.min()+1)]
        metrics = mask_measurements(mask, cal)
        observations.append({
            "instance_id": instance_id, "family": family, "bbox_px": bbox,
            "centroid_px": [float(xx.mean()+0.5), float(yy.mean()+0.5)],
            "touches_border": clipped, "metrics": metrics,
            "features": _features(rgb, mask, bbox, metrics),
            "quality": {"usable": not reasons, "reasons": reasons},
            "source": source,
        })
    if cal is not None:
        warnings.extend([
            "Metric values apply only to silhouettes on the asserted reference plane.",
            "Reference calibration and segmentation accuracy have not been field validated.",
        ])
    else:
        warnings.append("No metric scale supplied; dimensions are pixels only.")
    usable = scene_usable and bool(observations) and all(o["quality"]["usable"] for o in observations)
    return {"objects": observations, "warnings": warnings,
            "quality": {"usable": usable, "usable_objects": sum(o["quality"]["usable"] for o in observations),
                        "total_objects": len(observations)}}
