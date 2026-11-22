/*
 * photo-measure-core C interface (ABI version 1).
 *
 * All results are NUL-terminated UTF-8 JSON objects owned by the library:
 *   {"ok": <result>}  or  {"error": "<message for people>"}
 * Release every returned string with pm_string_free. A NULL return means the
 * library could not allocate the result.
 *
 * pm_reconstruct runs for seconds and pm_detect_reference for tens of
 * milliseconds; call them off the UI thread. All functions
 * are safe to call from any thread; they share no mutable state.
 */
#ifndef PHOTO_MEASURE_CORE_H
#define PHOTO_MEASURE_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* {"abi": 1, "engine": "photo-measure-core/x.y.z"} */
char *pm_version(void);

/*
 * request_json: a "photo-measure-reconstruct-request/1" object (frame
 * "image" fields are ignored). frames[i] points to lengths[i] bytes of tightly
 * packed RGB8 rows (width * height * 3) for request frame i, in request order.
 * Result "ok" is a "diamond-spatial/1" report.
 */
char *pm_reconstruct(const char *request_json, const uint8_t *const *frames,
                     const size_t *lengths, size_t count);

/*
 * Quick measurement by JavaScript function name, for example
 * {"fn": "measure", "args": [calibration, a, b]}. Functions: calibrateRectangle,
 * mapPoint, measure, measureArea, polygonArea, knownTargetRange,
 * calibrateFocalFromFrontoparallel, groundRange, distance3D, boxFromEdges,
 * roomFromPoints, validateCapture.
 */
char *pm_quick(const char *call_json);

/*
 * 2D calibration from one photo with a sheet of paper in it, found
 * automatically or, with "tap", outlined at the point the user tapped.
 * rgb: length bytes of tightly packed RGB8 rows; length must equal
 * width * height * 3. Each side 16..4096 px (at most 1024 px on the longest
 * side with "profile": "diamond-mobile"); larger images are rejected with an
 * error, never truncated. options_json may be NULL or an object with optional
 * members:
 *   "profile":    "diamond-mobile"
 *   "intrinsics": {"fx","fy","cx","cy","width","height"} (pixels; scaled to
 *                 the image when only the raster size differs)
 *   "references": allowed names, default ["us_letter", "a4", "us_legal"].
 *                 ["id1_card"], ["us_banknote"] or both select the edge-based
 *                 card / banknote detector instead (a bank card 85.60 x 53.98
 *                 mm with rounded corners, a US note 155.956 x 66.294 mm);
 *                 they cannot be mixed with paper sizes, nor combined with
 *                 "tap" or "detector" (an error). They need "intrinsics":
 *                 without them the result is always {"ok": null, "reason":
 *                 "card and banknote references need camera intrinsics"}.
 *                 Nothing found: "reason" is "no card or banknote found".
 *   "detector":   detector options with the web app's names (maxSide, ...,
 *                 rejectFramed)
 *   "tap":        {"x", "y"}: outline the rectangle at this point instead of
 *                 searching the whole photo (image coordinates, pixel i covers
 *                 [i, i+1]; a tap outside 0..width x 0..height is an error).
 *                 With a tap, "detector" may only set minAreaFraction,
 *                 maxAreaFraction, minAspect, maxAspect and refine.
 * Result "ok" is
 *   {"reference", "reference_size_m": [w, h], "corners": [[x, y] x 4],
 *    "score", "aspect", "reference_score", "method": "intrinsics" |
 *    "image_aspect", "measured_aspect", "alternatives": [{"reference",
 *    "score"}], "calibration": <calibrateRectangle result> | null,
 *    "calibration_error": null | "<message>", "review_required": true,
 *    "accuracy_validated": false}
 * Corners are clockwise image coordinates (pixel i covers [i, i+1]); edge
 * corner 0 -> corner 1 is a short side and carries the reference width. When
 * no sheet is found or its size is ambiguous the result is
 *   {"ok": null, "reason", "detection": null | {"corners", "score",
 *    "aspect"}, "alternatives", "measured_aspect"}.
 * With a tap, an outline whose shape matches no allowed paper size (a screen)
 * is still returned, as "ok" with the members above plus "reason", and
 * "reference", "reference_size_m", "reference_score", "method" and
 * "calibration" null; the corners can be used with another known length. A
 * tap that outlines nothing gives {"ok": null, "reason": "nothing outlined at
 * the tap", ...}. Caution: without intrinsics a 16:9 outline is within the
 * image-aspect tolerance of US legal (1.647) and is matched as legal paper;
 * pass intrinsics or restrict "references" when the target may be a screen.
 */
char *pm_detect_reference(const uint8_t *rgb, size_t length, uint32_t width,
                          uint32_t height, const char *options_json);

void pm_string_free(char *text);

#ifdef __cplusplus
}
#endif

#endif /* PHOTO_MEASURE_CORE_H */
