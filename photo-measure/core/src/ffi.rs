//! C ABI for the phone shells (Swift via a bridging header, Kotlin via a thin
//! JNI shim). Everything crosses the boundary as UTF-8 JSON plus raw RGB8
//! frame buffers; the header is `include/photo_measure_core.h`.
//!
//! Every returned string is owned by the core and must be released with
//! `pm_string_free`. Calls never unwind into the caller: a panic becomes an
//! `{"error": ...}` result. Results are always JSON objects with either an
//! `"ok"` member (the result) or an `"error"` member (a message for people).

use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

use serde::Serialize;
use serde_json::{json, Value};

use crate::quick::{self, QuickResult};
use crate::reconstruct::{Request, ENGINE};
use crate::reference::{self, ReferenceRequest};

/// Interface version; bump on any incompatible change to these functions.
pub const ABI_VERSION: u32 = 1;

fn to_c(value: Value) -> *mut c_char {
    // serde_json escapes U+0000, so the text never contains an interior NUL.
    CString::new(value.to_string()).map(CString::into_raw).unwrap_or(std::ptr::null_mut())
}

fn error(message: impl Into<String>) -> Value {
    json!({ "error": message.into() })
}

fn guarded(f: impl FnOnce() -> Value) -> *mut c_char {
    let value = catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|panic| {
        let detail = panic.downcast_ref::<&str>().map(|s| s.to_string())
            .or_else(|| panic.downcast_ref::<String>().cloned()).unwrap_or_default();
        error(format!("internal error in photo-measure-core: {detail}"))
    });
    to_c(value)
}

/// # Safety
/// `text` must be null or a valid NUL-terminated string.
unsafe fn read_str<'a>(text: *const c_char, what: &str) -> Result<&'a str, Value> {
    if text.is_null() {
        return Err(error(format!("{what} is missing")));
    }
    CStr::from_ptr(text).to_str().map_err(|_| error(format!("{what} is not UTF-8")))
}

/// `{"abi": 1, "engine": "photo-measure-core/x.y.z"}`. Free with `pm_string_free`.
#[no_mangle]
pub extern "C" fn pm_version() -> *mut c_char {
    to_c(json!({ "abi": ABI_VERSION, "engine": ENGINE }))
}

/// Reconstruct 3D points from frames with AR poses.
///
/// `request_json` is a `photo-measure-reconstruct-request/1` object (frames'
/// `image` fields are ignored). `frames[i]` points to `lengths[i]` bytes of
/// tightly packed RGB8 rows for request frame `i` (width x height x 3, the
/// sizes given by that frame's intrinsics). Returns `{"ok": <diamond-spatial/1
/// report>}` or `{"error": ...}`. Runs on the calling thread for seconds:
/// never call it on the UI thread.
///
/// # Safety
/// `request_json` must be a valid NUL-terminated string; `frames` and
/// `lengths` must each point to `count` valid entries, and every `frames[i]`
/// to `lengths[i]` readable bytes, for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn pm_reconstruct(request_json: *const c_char, frames: *const *const u8,
                                        lengths: *const usize, count: usize) -> *mut c_char {
    guarded(|| {
        let text = match read_str(request_json, "request") {
            Ok(t) => t,
            Err(e) => return e,
        };
        if count > crate::reconstruct::MAX_FRAMES {
            return error("3D capture requires 2 to 30 frames");
        }
        if count > 0 && (frames.is_null() || lengths.is_null()) {
            return error("frame buffers are missing");
        }
        let request = match Request::parse(text) {
            Ok(r) => r,
            Err(e) => return error(e.to_string()),
        };
        let mut pixels = Vec::with_capacity(count);
        for i in 0..count {
            let (ptr, len) = (*frames.add(i), *lengths.add(i));
            if ptr.is_null() {
                return error(format!("frame {i} pixels are missing"));
            }
            pixels.push(std::slice::from_raw_parts(ptr, len).to_vec());
        }
        match request.run(pixels) {
            Ok(report) => json!({ "ok": report }),
            Err(e) => error(e.to_string()),
        }
    })
}

fn quick_value<T: Serialize>(result: QuickResult<T>) -> Value {
    match result {
        Ok(v) => json!({ "ok": v }),
        Err(e) => error(e.message()),
    }
}

/// Dispatch a quick-measure call by its JavaScript name, e.g.
/// `{"fn": "measure", "args": [calibration, a, b]}`. Returns `{"ok": result}`
/// or `{"error": message}` with the same message text as the web app.
pub fn quick_call(call: &Value) -> Value {
    let name = call.get("fn").and_then(Value::as_str).unwrap_or("");
    let empty = Vec::new();
    let args = call.get("args").and_then(Value::as_array).unwrap_or(&empty);
    let null = Value::Null;
    let arg = |i: usize| args.get(i).unwrap_or(&null);
    // A missing trailing argument is JavaScript `undefined` (defaults); an
    // explicit null is passed through and rejected exactly as the web app does.
    let opt = |i: usize| args.get(i);
    use quick::json as q;
    match name {
        "calibrateRectangle" => quick_value(q::calibrate_rectangle(arg(0), arg(1), arg(2))),
        "mapPoint" => quick_value(q::map_point(arg(0), arg(1))),
        "measure" => quick_value(q::measure_with_options(arg(0), arg(1), arg(2), opt(3))),
        "measureArea" => quick_value(q::measure_area(arg(0), arg(1), opt(2))),
        "polygonArea" => quick_value(q::polygon_area(arg(0))),
        "knownTargetRange" => quick_value(q::known_target_range(arg(0))),
        "calibrateFocalFromFrontoparallel" => quick_value(q::calibrate_focal_from_frontoparallel(arg(0))),
        "groundRange" => quick_value(q::ground_range(arg(0))),
        "distance3D" => quick_value(q::distance_3d(arg(0), arg(1))),
        "boxFromEdges" => quick_value(q::box_from_edges(arg(0), arg(1), arg(2), arg(3), opt(4))),
        "roomFromPoints" => quick_value(q::room_from_points(arg(0), opt(1))),
        "validateCapture" => quick_value(quick::validate_capture(arg(0))),
        _ => error(format!("unknown quick-measure function: {name:?}")),
    }
}

/// Quick measurement (photo plane, distances, box, room). See `quick_call`.
///
/// # Safety
/// `call_json` must be a valid NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn pm_quick(call_json: *const c_char) -> *mut c_char {
    guarded(|| {
        let text = match read_str(call_json, "call") {
            Ok(t) => t,
            Err(e) => return e,
        };
        match serde_json::from_str::<Value>(text) {
            Ok(call) => quick_call(&call),
            Err(e) => error(format!("invalid call: {e}")),
        }
    })
}

/// 2D calibration: find a sheet of paper in one RGB8 photo (or outline the
/// rectangle the user tapped), decide which reference size it is, and
/// calibrate the photo plane from it.
///
/// `rgb` points to `length` bytes of tightly packed RGB8 rows; `length` must
/// equal `width * height * 3`, each side must be 16 to 4096 px (1024 px with
/// `"profile": "diamond-mobile"`); larger images are rejected, not truncated.
/// `options_json` may be null or an object with optional members `profile`,
/// `intrinsics` (`{fx, fy, cx, cy, width, height}`, scaled to the image when
/// the raster differs in size only), `references` (allowed names, default
/// `["us_letter", "a4", "us_legal"]`; `"id1_card"` and `"us_banknote"` select
/// the edge-based card and banknote detector, `reference::detect_card_or_banknote`,
/// and may not be mixed with paper sizes nor combined with `tap` or
/// `detector`; without `intrinsics` they are always refused, with reason
/// "card and banknote references need camera intrinsics"), `detector` (the JS detector options,
/// including `rejectFramed`) and `tap` (`{"x", "y"}` in image coordinates,
/// pixel `i` covering `[i, i+1]`; it must lie inside the image). With a tap the
/// rectangle at that point is outlined (`reference::detect_paper_at`) instead
/// of searching the whole photo; `detector` may then only set
/// `minAreaFraction`, `maxAreaFraction`, `minAspect`, `maxAspect` and `refine`.
///
/// Returns `{"ok": {reference, reference_size_m, corners, score, aspect,
/// reference_score, method, measured_aspect, alternatives, calibration,
/// calibration_error, review_required: true, accuracy_validated: false}}`,
/// `{"ok": null, "reason", "detection", "alternatives", "measured_aspect"}`
/// when nothing is decided, or `{"error": ...}` for invalid input. With a tap,
/// an outline whose shape matches no allowed paper size (a screen) is still
/// returned: `{"ok": {"reference": null, "reason", "corners", "score",
/// "aspect", "measured_aspect", "alternatives", "calibration": null, ...}}`
/// with the same members as a match (the reference-specific ones null); a tap
/// that outlines nothing gives `{"ok": null, "reason": "nothing outlined at
/// the tap", ...}`.
///
/// # Safety
/// `rgb` must point to `length` readable bytes (it may be null only when
/// `length` is 0, which is rejected); `options_json` must be null or a valid
/// NUL-terminated string, for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn pm_detect_reference(rgb: *const u8, length: usize, width: u32, height: u32,
                                             options_json: *const c_char) -> *mut c_char {
    guarded(|| {
        let request: ReferenceRequest = if options_json.is_null() {
            ReferenceRequest::default()
        } else {
            let text = match read_str(options_json, "options") {
                Ok(t) => t,
                Err(e) => return e,
            };
            match serde_json::from_str(text) {
                Ok(r) => r,
                Err(e) => return error(format!("invalid options: {e}")),
            }
        };
        if rgb.is_null() {
            return error("the pixel buffer is missing");
        }
        let expected = (width as u64) * (height as u64) * 3;
        if length as u64 != expected {
            return error(format!("the pixel buffer must be width x height x 3 = {expected} bytes of RGB8 (got {length})"));
        }
        let max_edge = crate::limits::reference_max_edge(request.profile);
        if width.max(height) > max_edge {
            return error(format!("the image must be at most {max_edge} pixels on its longest side (got {width}x{height}); downscale it first"));
        }
        let pixels = std::slice::from_raw_parts(rgb, length);
        match reference::detect_reference(pixels, width, height, &request) {
            Ok(outcome) => outcome.to_json(),
            Err(e) => error(e.to_string()),
        }
    })
}

/// Release a string returned by any `pm_*` function. Null is ignored.
///
/// # Safety
/// `text` must be null or a pointer returned by this library, freed once.
#[no_mangle]
pub unsafe extern "C" fn pm_string_free(text: *mut c_char) {
    if !text.is_null() {
        drop(CString::from_raw(text));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn take(p: *mut c_char) -> Value {
        let v = serde_json::from_str(CStr::from_ptr(p).to_str().unwrap()).unwrap();
        pm_string_free(p);
        v
    }

    #[test]
    fn version_and_errors_are_json() {
        unsafe {
            assert_eq!(take(pm_version())["abi"], 1);
            assert!(take(pm_quick(std::ptr::null()))["error"].is_string());
            let bad = CString::new("{not json").unwrap();
            assert!(take(pm_quick(bad.as_ptr()))["error"].as_str().unwrap().starts_with("invalid call"));
            assert!(take(pm_reconstruct(bad.as_ptr(), std::ptr::null(), std::ptr::null(), 0))["error"].is_string());
        }
    }

    #[test]
    fn quick_dispatch_matches_typed_call() {
        let call = json!({"fn": "distance3D", "args": [{"x": 0, "y": 0, "z": 0}, {"x": 3, "y": 4, "z": 0}]});
        let text = CString::new(call.to_string()).unwrap();
        let out = unsafe { take(pm_quick(text.as_ptr())) };
        assert_eq!(out["ok"], 5.0);
        let o = json!({"x": 0, "y": 0, "z": 0});
        let null_options = json!({"fn": "boxFromEdges", "args": [o, o, o, o, null]});
        assert!(quick_call(&null_options)["error"].is_string(), "null options must be rejected like JS");
        let unknown = json!({"fn": "nope", "args": []});
        assert!(quick_call(&unknown)["error"].is_string());
    }

    #[test]
    fn detect_reference_envelope_and_limits() {
        unsafe {
            let px = vec![128u8; 64 * 48 * 3];
            let none = take(pm_detect_reference(px.as_ptr(), px.len(), 64, 48, std::ptr::null()));
            assert!(none["ok"].is_null() && none["reason"].is_string(), "{none}");
            assert!(none.get("error").is_none());
            let short = take(pm_detect_reference(px.as_ptr(), px.len() - 1, 64, 48, std::ptr::null()));
            assert!(short["error"].as_str().unwrap().contains("bytes"));
            assert!(take(pm_detect_reference(std::ptr::null(), 0, 64, 48, std::ptr::null()))["error"].is_string());
            let mobile = CString::new(r#"{"profile": "diamond-mobile"}"#).unwrap();
            let wide = vec![0u8; 1025 * 16 * 3];
            let out = take(pm_detect_reference(wide.as_ptr(), wide.len(), 1025, 16, mobile.as_ptr()));
            assert!(out["error"].as_str().unwrap().contains("1024"), "{out}");
            let big = take(pm_detect_reference(px.as_ptr(), 4097 * 4097 * 3, 4097, 4097, std::ptr::null()));
            assert!(big["error"].as_str().unwrap().contains("4096"), "{big}");
            let cards = CString::new(r#"{"references": ["id1_card", "us_banknote"]}"#).unwrap();
            let none = take(pm_detect_reference(px.as_ptr(), px.len(), 64, 48, cards.as_ptr()));
            let cards_k = CString::new(r#"{"references": ["id1_card"], "intrinsics": {"fx": 60, "fy": 60, "cx": 32, "cy": 24, "width": 64, "height": 48}}"#).unwrap();
            let none_k = take(pm_detect_reference(px.as_ptr(), px.len(), 64, 48, cards_k.as_ptr()));
            if crate::reference::CARD_BANKNOTE_ENABLED {
                assert!(none["ok"].is_null() && none["reason"] == "card and banknote references need camera intrinsics", "{none}");
                assert!(none_k["ok"].is_null() && none_k["reason"] == "no card or banknote found", "{none_k}");
            } else {
                // Switched off after failing the held-out test: refused, never guessed.
                for out in [&none, &none_k] {
                    assert_eq!(out["error"], crate::reference::CARD_BANKNOTE_OFF, "{out}");
                }
            }
            for bad in [r#"{"references": ["id1_card", "a4"]}"#, r#"{"references": ["napkin"]}"#, r#"{"unknown": 1}"#,
                        r#"{"references": ["us_banknote"], "tap": {"x": 5, "y": 5}}"#,
                        r#"{"references": ["id1_card"], "detector": {"maxSide": 640}}"#,
                        r#"{"intrinsics": {"fx": 0, "fy": 0, "cx": 0, "cy": 0, "width": 64, "height": 48}}"#,
                        r#"{"detector": {"maxSide": 0}}"#, "[1]"] {
                let text = CString::new(bad).unwrap();
                let out = take(pm_detect_reference(px.as_ptr(), px.len(), 64, 48, text.as_ptr()));
                assert!(out["error"].is_string(), "{bad}: {out}");
            }
        }
    }

    #[test]
    fn detect_reference_with_a_tap() {
        // A bright letter-shaped sheet on a darker wall, tapped in its middle.
        let (w, h) = (240usize, 200usize);
        let mut px = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let inside = (70..150).contains(&x) && (45..149).contains(&y);
                let v = if inside { 232 } else { 120 + ((x * 7 + y * 3) % 9) as u8 };
                px[(y * w + x) * 3..][..3].copy_from_slice(&[v, v, v.saturating_sub(4)]);
            }
        }
        unsafe {
            let call = |opts: &str| {
                let text = CString::new(opts).unwrap();
                take(pm_detect_reference(px.as_ptr(), px.len(), w as u32, h as u32, text.as_ptr()))
            };
            let out = call(r#"{"tap": {"x": 110.5, "y": 97}}"#);
            assert_eq!(out["ok"]["reference"], "us_letter", "{out}");
            assert!(out["ok"]["calibration"].is_object(), "{out}");
            let wall = call(r#"{"tap": {"x": 20, "y": 20}}"#);
            assert!(wall["ok"].is_null() && wall["reason"] == "nothing outlined at the tap", "{wall}");
            for bad in [r#"{"tap": {"x": -1, "y": 20}}"#, r#"{"tap": {"x": 20, "y": 200.5}}"#, r#"{"tap": {"x": 20}}"#,
                        r#"{"tap": {"x": 20, "y": 20, "z": 0}}"#, r#"{"tap": null, "x": 1}"#,
                        r#"{"tap": {"x": 110, "y": 97}, "detector": {"maxSide": 800}}"#] {
                let out = call(bad);
                assert!(out["error"].is_string(), "{bad}: {out}");
            }
        }
    }

    #[test]
    fn reconstruct_rejects_mismatched_frame_count() {
        let request = json!({"schema_version": "photo-measure-reconstruct-request/1", "world_id": "w",
            "frames": [{"frame_index": 0, "timestamp_s": 0.0, "tracking_state": "normal", "world_from_camera": null,
                        "intrinsics": {"fx": 100.0, "fy": 100.0, "cx": 16.0, "cy": 16.0, "width": 32, "height": 32}}]});
        let text = CString::new(request.to_string()).unwrap();
        let out = unsafe { take(pm_reconstruct(text.as_ptr(), std::ptr::null(), std::ptr::null(), 0)) };
        assert!(out["error"].is_string(), "{out}");
    }
}
