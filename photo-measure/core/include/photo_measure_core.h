/*
 * photo-measure-core C interface (ABI version 1).
 *
 * All results are NUL-terminated UTF-8 JSON objects owned by the library:
 *   {"ok": <result>}  or  {"error": "<message for people>"}
 * Release every returned string with pm_string_free. A NULL return means the
 * library could not allocate the result.
 *
 * pm_reconstruct runs for seconds; call it off the UI thread. All functions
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

void pm_string_free(char *text);

#ifdef __cplusplus
}
#endif

#endif /* PHOTO_MEASURE_CORE_H */
