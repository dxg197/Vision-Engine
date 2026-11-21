//! JSON-level entry points that reproduce the JavaScript core's dynamic input
//! checks exactly (same first error, same message).
//!
//! Mapping rules from JSON to the JS semantics:
//! * a missing key is JS `undefined`; optional arguments are `Option<&Value>`
//!   (`None` = `undefined`, so a default applies; `null` does not default);
//! * any non-number where a number is expected becomes NaN, which fails the
//!   same `finite`/`isInteger` checks with the same message as in JS;
//! * only JSON objects are "objects" (arrays, null and scalars are not).
//!
//! JSON cannot carry NaN or infinities, so those reach the typed API only.

use serde_json::Value;

pub use super::capture::validate_capture;
use super::measurement::{
    self, BoxMeasurement, FocalEstimate, FocalRaw, GroundRange, GroundRangeInput, Intrinsics,
    KnownTargetRange, KnownTargetRaw, Point3, RoomMeasurement,
};
use super::planar::{self, Calibration, PlanarArea, PlanarMeasurement, Point2};
use super::{fail, QuickResult};

/// A JS number from an optional JSON value (`undefined`/non-number -> NaN).
pub(crate) fn num(value: Option<&Value>) -> f64 {
    match value {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

/// `undefined` (absent) -> `None`, anything else -> `Some(number or NaN)`.
fn num_opt(value: Option<&Value>) -> Option<f64> {
    value.map(|v| num(Some(v)))
}

pub(crate) fn point3_value(value: &Value) -> Option<Point3> {
    let o = value.as_object()?;
    Some(Point3 { x: num(o.get("x")), y: num(o.get("y")), z: num(o.get("z")) })
}

fn point2_value(value: Option<&Value>) -> Option<Point2> {
    let o = value?.as_object()?;
    Some(Point2 { x: num(o.get("x")), y: num(o.get("y")) })
}

/// planar.js `point()` rejects every non-object the same way as NaN fields.
fn planar_point(value: &Value) -> Point2 {
    point2_value(Some(value)).unwrap_or(Point2 { x: f64::NAN, y: f64::NAN })
}

fn planar_points(value: &Value) -> Option<Vec<Point2>> {
    value.as_array().map(|items| items.iter().map(planar_point).collect())
}

/// A calibration as the JS reads it: a non-object, a non-array matrix or
/// corners all become empty arrays (failing the same length checks). The flag
/// is false when a corner is `null`, which crashes the JS `measure`.
fn calibration_value(value: &Value) -> (Calibration, bool) {
    let get = |key: &str| value.as_object().and_then(|o| o.get(key));
    let matrix = get("matrix")
        .and_then(Value::as_array)
        .map(|m| m.iter().map(|v| num(Some(v))).collect())
        .unwrap_or_default();
    let corner_values = get("corners").and_then(Value::as_array);
    let readable = corner_values.is_none_or(|c| c.iter().all(|v| !v.is_null()));
    let corners = corner_values.map(|c| c.iter().map(planar_point).collect()).unwrap_or_default();
    (Calibration { matrix, corners, width: num(get("width")), height: num(get("height")) }, readable)
}

fn require_object<'a>(value: &'a Value, name: &str) -> QuickResult<&'a serde_json::Map<String, Value>> {
    measurement::object(value.as_object(), name)
}

/// Options argument with a JS default of `{}` (`None` = `undefined`).
fn options_object<'a>(
    value: Option<&'a Value>,
    name: &str,
) -> QuickResult<Option<&'a serde_json::Map<String, Value>>> {
    match value {
        None => Ok(None),
        Some(v) => require_object(v, name).map(Some),
    }
}

// --------------------------------------------------------------- planar.js

/// `PhotoGeometry.calibrateRectangle(corners, width, height)`.
pub fn calibrate_rectangle(corners: &Value, width: &Value, height: &Value) -> QuickResult<Calibration> {
    // A non-array becomes an empty list, failing the same four-corner check.
    let corners = planar_points(corners).unwrap_or_default();
    planar::calibrate_rectangle(&corners, num(Some(width)), num(Some(height)))
}

/// `PhotoGeometry.mapPoint(calibration, point)`.
pub fn map_point(calibration: &Value, point: &Value) -> QuickResult<Point2> {
    planar::map_point(&calibration_value(calibration).0, planar_point(point))
}

/// `PhotoGeometry.measure(calibration, a, b)` (default tap uncertainty).
pub fn measure(calibration: &Value, a: &Value, b: &Value) -> QuickResult<PlanarMeasurement> {
    measure_with_options(calibration, a, b, None)
}

/// The `sigmaPx` option as the JS reads it: `undefined`/`null` options, a
/// non-object, or an absent key use the default; anything else present is
/// validated as a number (non-numbers fail like NaN).
fn sigma_option(options: Option<&Value>) -> Option<f64> {
    options.and_then(Value::as_object).and_then(|o| o.get("sigmaPx")).map(|v| num(Some(v)))
}

/// The `cornerSigmaPx` option (reference-corner uncertainty), read like `sigmaPx`;
/// absent means the same as `sigmaPx`.
fn corner_sigma_option(options: Option<&Value>) -> Option<f64> {
    options.and_then(Value::as_object).and_then(|o| o.get("cornerSigmaPx")).map(|v| num(Some(v)))
}

/// `PhotoGeometry.measure(calibration, a, b, options)`.
pub fn measure_with_options(
    calibration: &Value,
    a: &Value,
    b: &Value,
    options: Option<&Value>,
) -> QuickResult<PlanarMeasurement> {
    let (calibration, readable) = calibration_value(calibration);
    planar::measure_impl(&calibration, planar_point(a), planar_point(b), readable, sigma_option(options), corner_sigma_option(options))
}

/// `PhotoGeometry.measureArea(calibration, points, options)`.
pub fn measure_area(calibration: &Value, points: &Value, options: Option<&Value>) -> QuickResult<PlanarArea> {
    let Some(points) = planar_points(points) else {
        return fail("Provide the polygon points in order.");
    };
    let (calibration, readable) = calibration_value(calibration);
    planar::measure_area_impl(&calibration, &points, readable, sigma_option(options), corner_sigma_option(options))
}

/// `PhotoGeometry.polygonArea(points)`.
pub fn polygon_area(points: &Value) -> QuickResult<f64> {
    match planar_points(points) {
        Some(points) => planar::polygon_area(&points),
        None => fail("Provide the polygon points in order."),
    }
}

// ---------------------------------------------------------- measurement.js

/// `MeasurementCore.knownTargetRange(options)`.
pub fn known_target_range(options: &Value) -> QuickResult<KnownTargetRange> {
    let o = require_object(options, "Range inputs")?;
    let intrinsics = o.get("intrinsics").and_then(Value::as_object).map(|k| Intrinsics {
        fx: num(k.get("fx")),
        fy: num(k.get("fy")),
        cx: num(k.get("cx")),
        cy: num(k.get("cy")),
        width: num(k.get("width")),
        height: num(k.get("height")),
    });
    measurement::known_target_range_raw(&KnownTargetRaw {
        a: point2_value(o.get("a")),
        b: point2_value(o.get("b")),
        known_length_m: num(o.get("knownLengthM")),
        intrinsics,
        image_width: num(o.get("imageWidth")),
        image_height: num(o.get("imageHeight")),
    })
}

/// `MeasurementCore.calibrateFocalFromFrontoparallel(options)`.
pub fn calibrate_focal_from_frontoparallel(options: &Value) -> QuickResult<FocalEstimate> {
    let o = require_object(options, "Calibration inputs")?;
    measurement::calibrate_focal_raw(&FocalRaw {
        known_length_m: num(o.get("knownLengthM")),
        depth_m: num(o.get("depthM")),
        a: point2_value(o.get("a")),
        b: point2_value(o.get("b")),
        image_width: num(o.get("imageWidth")),
        image_height: num(o.get("imageHeight")),
    })
}

/// `MeasurementCore.groundRange(options)`.
pub fn ground_range(options: &Value) -> QuickResult<GroundRange> {
    let o = require_object(options, "Ground-distance inputs")?;
    measurement::ground_range(&GroundRangeInput {
        camera_height_m: num(o.get("cameraHeightM")),
        depression_deg: num(o.get("depressionDeg")),
        height_uncertainty_m: num_opt(o.get("heightUncertaintyM")),
        angle_uncertainty_deg: num_opt(o.get("angleUncertaintyDeg")),
    })
}

/// `MeasurementCore.distance3D(a, b)`.
pub fn distance_3d(a: &Value, b: &Value) -> QuickResult<f64> {
    measurement::distance_3d_raw(point3_value(a), point3_value(b))
}

/// `MeasurementCore.boxFromEdges(origin, x, y, z, options)`; `x` is the width
/// endpoint, `y` height, `z` depth (not the capture order).
pub fn box_from_edges(
    origin: &Value,
    x: &Value,
    y: &Value,
    z: &Value,
    options: Option<&Value>,
) -> QuickResult<BoxMeasurement> {
    let options = options_object(options, "Box options")?;
    measurement::box_from_edges_raw(
        point3_value(origin),
        point3_value(x),
        point3_value(y),
        point3_value(z),
        options.and_then(|o| num_opt(o.get("orthogonalityToleranceDeg"))),
    )
}

/// `MeasurementCore.roomFromPoints(points, options)`.
pub fn room_from_points(points: &Value, options: Option<&Value>) -> QuickResult<RoomMeasurement> {
    let options = options_object(options, "Room options")?;
    let points: Option<Vec<Option<Point3>>> = points.as_array().map(|p| p.iter().map(point3_value).collect());
    let level = options.and_then(|o| num_opt(o.get("levelToleranceM")));
    let height = options.and_then(|o| match o.get("heightM") {
        None | Some(Value::Null) => None,
        Some(v) => Some(num(Some(v))),
    });
    measurement::room_from_points_raw(points.as_deref(), level, height)
}

#[cfg(test)]
mod corner_sigma_tests {
    use super::*;
    use serde_json::json;

    /// Same numbers as photo-measure-app/tests/corner-sigma.test.cjs (JS reference).
    #[test]
    fn corner_sigma_matches_js() {
        let paper = json!([{"x": 1905, "y": 1417.5}, {"x": 2177.5, "y": 1405}, {"x": 2195, "y": 1747.5}, {"x": 1922.5, "y": 1757.5}]);
        let cal = serde_json::to_value(calibrate_rectangle(&paper, &json!(8.5 * 0.0254), &json!(11.0 * 0.0254)).unwrap()).unwrap();
        let (a, b) = (json!({"x": 105, "y": 710}), json!({"x": 1057.5, "y": 685}));
        let base = measure_with_options(&cal, &a, &b, None).unwrap();
        let same = measure_with_options(&cal, &a, &b, Some(&json!({"sigmaPx": 1.5, "cornerSigmaPx": 1.5}))).unwrap();
        let tight = measure_with_options(&cal, &a, &b, Some(&json!({"cornerSigmaPx": 0.6}))).unwrap();
        assert_eq!(same.uncertainty, base.uncertainty);
        assert_eq!(tight.length, base.length);
        assert_eq!(tight.uncertainty, Some(0.033837561812326847));
        assert!(measure_with_options(&cal, &a, &b, Some(&json!({"cornerSigmaPx": -1}))).is_err());
        let pts = json!([{"x": 105, "y": 710}, {"x": 1057.5, "y": 685}, {"x": 1075, "y": 1310}, {"x": 137.5, "y": 1310}]);
        let area = measure_area(&cal, &pts, Some(&json!({"cornerSigmaPx": 0.6}))).unwrap();
        assert_eq!(area.uncertainty, Some(0.026840225153444426));
    }
}

