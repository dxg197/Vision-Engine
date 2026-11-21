//! Metric distance, box and room geometry (port of `web/core/measurement.js`,
//! the `MeasurementCore` global). Capture validation is in
//! [`super::capture`].

use serde::{Deserialize, Serialize};

use super::{fail, js, QuickResult};

const DEG: f64 = std::f64::consts::PI / 180.0;
pub const MIN_DEPRESSION_DEG: f64 = 1.0;
pub const MIN_REFERENCE_SPAN_PX: f64 = 8.0;
pub const MAX_CAPTURE_POINTS: usize = 1000;

const MSG_UNBOUNDED: &str = "The supplied numbers produce an unbounded measurement. Check the inputs.";

/// A metric 3D point.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Point3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

pub use super::planar::Point2;

/// Pinhole intrinsics for one exact raster (pixels).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Intrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    /// Raster width in pixels (an integer value; kept as `f64` like the JS).
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KnownTargetInput {
    pub a: Point2,
    pub b: Point2,
    pub known_length_m: f64,
    pub intrinsics: Intrinsics,
    pub image_width: f64,
    pub image_height: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KnownTargetRange {
    pub depth_m: f64,
    pub slant_range_m: f64,
    pub midpoint_camera_m: Point3,
    /// Always `camera-x-right-y-down-z-forward`.
    pub midpoint_coordinate_system: String,
    pub assumptions: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FocalInput {
    pub known_length_m: f64,
    pub depth_m: f64,
    pub a: Point2,
    pub b: Point2,
    pub image_width: f64,
    pub image_height: f64,
}

/// Approximate intrinsics from one frontoparallel reference. Usable as
/// [`Intrinsics`] via [`FocalEstimate::intrinsics`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FocalEstimate {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: f64,
    pub height: f64,
    /// Always `single-reference-square-pixel-estimate`.
    pub method: String,
    /// Always true: this is not a camera calibration.
    pub is_approximate: bool,
    pub assumptions: Vec<String>,
}

impl FocalEstimate {
    pub fn intrinsics(&self) -> Intrinsics {
        Intrinsics { fx: self.fx, fy: self.fy, cx: self.cx, cy: self.cy, width: self.width, height: self.height }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GroundRangeInput {
    pub camera_height_m: f64,
    pub depression_deg: f64,
    /// Defaults to 0 when `None` (JS `undefined`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height_uncertainty_m: Option<f64>,
    /// Defaults to 0 when `None` (JS `undefined`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angle_uncertainty_deg: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GroundInterval {
    pub horizontal_low_m: f64,
    pub horizontal_high_m: f64,
    pub slant_low_m: f64,
    pub slant_high_m: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GroundRange {
    pub horizontal_m: f64,
    pub slant_m: f64,
    pub interval: GroundInterval,
    /// Always `deterministic-input-bounds` (not a confidence interval).
    pub interval_kind: String,
    pub assumptions: Vec<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoxOptions {
    /// Defaults to 5 degrees; must be within 0..=20.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orthogonality_tolerance_deg: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EdgeAngles {
    pub width_height: f64,
    pub width_depth: f64,
    pub height_depth: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoxMeasurement {
    pub width_m: f64,
    pub height_m: f64,
    pub depth_m: f64,
    pub volume_m3: f64,
    pub edge_angles_deg: EdgeAngles,
    pub orthogonality_max_error_deg: f64,
    pub assumptions: Vec<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoomOptions {
    /// Maximum floor-point Y spread; defaults to 0.02 m.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level_tolerance_m: Option<f64>,
    /// Constant room height; `None` (JS `undefined`/`null`) gives no volume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height_m: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoomMeasurement {
    pub floor_area_m2: f64,
    pub perimeter_m: f64,
    pub wall_lengths_m: Vec<f64>,
    /// Serialised as `null` when absent, like the JS.
    pub height_m: Option<f64>,
    pub volume_m3: Option<f64>,
    pub floor_elevation_m: f64,
    pub assumptions: Vec<String>,
}

// ---------------------------------------------------------------- validation

fn finite(value: f64, name: &str) -> QuickResult<f64> {
    if !value.is_finite() {
        return fail(format!("{name} must be a finite number."));
    }
    Ok(value)
}

fn positive(value: f64, name: &str) -> QuickResult<f64> {
    finite(value, name)?;
    if value <= 0.0 {
        return fail(format!("{name} must be greater than zero."));
    }
    Ok(value)
}

fn nonnegative(value: f64, name: &str) -> QuickResult<f64> {
    finite(value, name)?;
    if value < 0.0 {
        return fail(format!("{name} must not be negative."));
    }
    Ok(value)
}

/// `object(value, name)`: `None` stands for any non-object JS value.
pub(crate) fn object<T>(value: Option<T>, name: &str) -> QuickResult<T> {
    match value {
        Some(v) => Ok(v),
        None => fail(format!("{name} must be an object.")),
    }
}

pub(crate) fn point3(value: Option<Point3>, name: &str) -> QuickResult<Point3> {
    let p = object(value, name)?;
    Ok(Point3 {
        x: finite(p.x, &format!("{name} x"))?,
        y: finite(p.y, &format!("{name} y"))?,
        z: finite(p.z, &format!("{name} z"))?,
    })
}

fn image_size(width: f64, height: f64) -> QuickResult<()> {
    if !js::is_integer(width) || !js::is_integer(height) || width < 1.0 || height < 1.0 {
        return fail("Image width and height must be positive integer pixel dimensions.");
    }
    Ok(())
}

fn image_point(value: Option<Point2>, width: f64, height: f64, name: &str) -> QuickResult<Point2> {
    let p = object(value, name)?;
    let x = finite(p.x, &format!("{name} x"))?;
    let y = finite(p.y, &format!("{name} y"))?;
    // Coordinates describe the continuous image rectangle, including its outer edge.
    if x < 0.0 || x > width || y < 0.0 || y > height {
        return fail(format!("{name} must be inside the image."));
    }
    Ok(Point2 { x, y })
}

fn checked_output(values: &[f64]) -> QuickResult<()> {
    if !values.iter().all(|v| v.is_finite()) {
        return fail(MSG_UNBOUNDED);
    }
    Ok(())
}

fn endpoint_pair(
    a: Option<Point2>,
    b: Option<Point2>,
    width: f64,
    height: f64,
) -> QuickResult<(Point2, Point2, f64)> {
    let first = image_point(a, width, height, "First endpoint")?;
    let second = image_point(b, width, height, "Second endpoint")?;
    let pixel_span = js::hypot(&[second.x - first.x, second.y - first.y]);
    if pixel_span < MIN_REFERENCE_SPAN_PX {
        return fail("The known segment must span at least 8 image pixels. Use a closer or clearer view.");
    }
    Ok((first, second, pixel_span))
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

// ------------------------------------------------------- known-target range

/// Dynamically typed form of [`KnownTargetInput`]: `None` is a non-object.
pub(crate) struct KnownTargetRaw {
    pub a: Option<Point2>,
    pub b: Option<Point2>,
    pub known_length_m: f64,
    pub intrinsics: Option<Intrinsics>,
    pub image_width: f64,
    pub image_height: f64,
}

/// Metric range to the midpoint of a segment parallel to the camera sensor
/// (`knownTargetRange`).
pub fn known_target_range(input: &KnownTargetInput) -> QuickResult<KnownTargetRange> {
    known_target_range_raw(&KnownTargetRaw {
        a: Some(input.a),
        b: Some(input.b),
        known_length_m: input.known_length_m,
        intrinsics: Some(input.intrinsics),
        image_width: input.image_width,
        image_height: input.image_height,
    })
}

pub(crate) fn known_target_range_raw(o: &KnownTargetRaw) -> QuickResult<KnownTargetRange> {
    image_size(o.image_width, o.image_height)?;
    let known_length_m = positive(o.known_length_m, "Known length in meters")?;
    let intrinsics = object(o.intrinsics, "Camera intrinsics")?;
    image_size(intrinsics.width, intrinsics.height)?;
    if intrinsics.width != o.image_width || intrinsics.height != o.image_height {
        return fail("Camera intrinsics must match this exact image width and height, orientation, and crop.");
    }
    let fx = positive(intrinsics.fx, "Horizontal focal length in pixels")?;
    let fy = positive(intrinsics.fy, "Vertical focal length in pixels")?;
    let cx = finite(intrinsics.cx, "Principal point x")?;
    let cy = finite(intrinsics.cy, "Principal point y")?;
    let (first, second, _) = endpoint_pair(o.a, o.b, o.image_width, o.image_height)?;
    let dx = (second.x - first.x) / fx;
    let dy = (second.y - first.y) / fy;
    let normalized_span = js::hypot(&[dx, dy]);
    if !(normalized_span > 0.0) || !normalized_span.is_finite() {
        return fail("The camera calibration or selected segment is invalid.");
    }
    let depth_m = known_length_m / normalized_span;
    let mx = ((first.x + second.x) / 2.0 - cx) / fx;
    let my = ((first.y + second.y) / 2.0 - cy) / fy;
    let midpoint = Point3 { x: depth_m * mx, y: depth_m * my, z: depth_m };
    let slant_range_m = js::hypot(&[midpoint.x, midpoint.y, midpoint.z]);
    checked_output(&[depth_m, slant_range_m, midpoint.x, midpoint.y])?;
    Ok(KnownTargetRange {
        depth_m,
        slant_range_m,
        midpoint_camera_m: midpoint,
        midpoint_coordinate_system: "camera-x-right-y-down-z-forward".into(),
        assumptions: strings(&[
            "The known segment is parallel to the camera image plane; both endpoints have the same optical-axis depth.",
            "The entered physical length is the true length of that segment.",
            "Intrinsics correspond to the same lens, focal setting, orientation, crop, and pixel dimensions as the photo.",
            "Image points are undistorted, or residual lens distortion is negligible.",
            "Depth is measured along the optical axis; slant range is the straight-line distance to the segment midpoint.",
        ]),
    })
}

// ------------------------------------------------------------ focal estimate

pub(crate) struct FocalRaw {
    pub known_length_m: f64,
    pub depth_m: f64,
    pub a: Option<Point2>,
    pub b: Option<Point2>,
    pub image_width: f64,
    pub image_height: f64,
}

/// Approximate isotropic focal length from one known frontoparallel segment
/// (`calibrateFocalFromFrontoparallel`).
pub fn calibrate_focal_from_frontoparallel(input: &FocalInput) -> QuickResult<FocalEstimate> {
    calibrate_focal_raw(&FocalRaw {
        known_length_m: input.known_length_m,
        depth_m: input.depth_m,
        a: Some(input.a),
        b: Some(input.b),
        image_width: input.image_width,
        image_height: input.image_height,
    })
}

pub(crate) fn calibrate_focal_raw(o: &FocalRaw) -> QuickResult<FocalEstimate> {
    image_size(o.image_width, o.image_height)?;
    positive(o.known_length_m, "Known length in meters")?;
    positive(o.depth_m, "Optical-axis depth in meters")?;
    let (_, _, pixel_span) = endpoint_pair(o.a, o.b, o.image_width, o.image_height)?;
    let f = pixel_span * o.depth_m / o.known_length_m;
    checked_output(&[f])?;
    Ok(FocalEstimate {
        fx: f,
        fy: f,
        cx: o.image_width / 2.0,
        cy: o.image_height / 2.0,
        width: o.image_width,
        height: o.image_height,
        method: "single-reference-square-pixel-estimate".into(),
        is_approximate: true,
        assumptions: strings(&[
            "The known segment is parallel to the camera image plane.",
            "The supplied distance is optical-axis depth, not an off-axis tape distance to the segment midpoint.",
            "Pixels are square, skew is zero, and the principal point is assumed to be the image center.",
            "This single-reference estimate does not calibrate lens distortion or establish physical accuracy.",
            "Do not reuse after changing lens, zoom, focus-dependent calibration, crop, orientation, or image size.",
        ]),
    })
}

// -------------------------------------------------------------- ground range

/// Height/angle geometry on level ground, with deterministic input bounds
/// (`groundRange`).
pub fn ground_range(input: &GroundRangeInput) -> QuickResult<GroundRange> {
    let camera_height_m = positive(input.camera_height_m, "Camera height in meters")?;
    let depression_deg = finite(input.depression_deg, "Downward angle in degrees")?;
    let height_uncertainty_m =
        nonnegative(input.height_uncertainty_m.unwrap_or(0.0), "Height bound in meters")?;
    let angle_uncertainty_deg =
        nonnegative(input.angle_uncertainty_deg.unwrap_or(0.0), "Angle bound in degrees")?;
    let low_height = camera_height_m - height_uncertainty_m;
    let high_height = camera_height_m + height_uncertainty_m;
    let low_angle = depression_deg - angle_uncertainty_deg;
    let high_angle = depression_deg + angle_uncertainty_deg;
    if low_height <= 0.0 {
        return fail("The height uncertainty must leave a positive camera height.");
    }
    if low_angle <= 0.0 {
        return fail("The angle bounds cross the horizon. This distance is not bounded.");
    }
    if low_angle < MIN_DEPRESSION_DEG {
        return fail("The downward angle, including its bounds, must be at least 1 degree; closer to the horizon is too sensitive.");
    }
    if high_angle > 90.0 {
        return fail("The downward angle and its bounds must not exceed 90 degrees.");
    }
    let horizontal = |height: f64, angle: f64| if angle == 90.0 { 0.0 } else { height / (angle * DEG).tan() };
    let slant = |height: f64, angle: f64| height / (angle * DEG).sin();
    let horizontal_m = horizontal(camera_height_m, depression_deg);
    let slant_m = slant(camera_height_m, depression_deg);
    let interval = GroundInterval {
        horizontal_low_m: horizontal(low_height, high_angle),
        horizontal_high_m: horizontal(high_height, low_angle),
        slant_low_m: slant(low_height, high_angle),
        slant_high_m: slant(high_height, low_angle),
    };
    checked_output(&[
        horizontal_m,
        slant_m,
        interval.horizontal_low_m,
        interval.horizontal_high_m,
        interval.slant_low_m,
        interval.slant_high_m,
    ])?;
    Ok(GroundRange {
        horizontal_m,
        slant_m,
        interval,
        interval_kind: "deterministic-input-bounds".into(),
        assumptions: strings(&[
            "The target lies on the same horizontal ground plane from which camera height is measured.",
            "Height is measured to the camera optical center, not the top of the phone.",
            "Depression is the viewing ray angle downward from horizontal, not an uncorrected device tilt.",
            "The interval propagates the supplied height and angle bounds; it is not a statistical confidence interval.",
            "Ground slope, lens alignment error, and incorrect target placement are not automatically included.",
        ]),
    })
}

// --------------------------------------------------------------- 3D distance

fn subtract(a: Point3, b: Point3) -> Point3 {
    Point3 { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z }
}

fn norm(a: Point3) -> f64 {
    js::hypot(&[a.x, a.y, a.z])
}

fn dot(a: Point3, b: Point3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

/// Euclidean distance between two points of one metric frame (`distance3D`);
/// used for live AR camera-to-target and point-to-point distance.
pub fn distance_3d(a: Point3, b: Point3) -> QuickResult<f64> {
    distance_3d_raw(Some(a), Some(b))
}

pub(crate) fn distance_3d_raw(a: Option<Point3>, b: Option<Point3>) -> QuickResult<f64> {
    let a = point3(a, "First point")?;
    let b = point3(b, "Second point")?;
    let result = norm(subtract(a, b));
    checked_output(&[result])?;
    Ok(result)
}

// ----------------------------------------------------------------------- box

/// A rectangular box from one corner and the three adjacent corners
/// (`boxFromEdges`). Argument order is origin, **width**, **height**,
/// **depth** endpoint; captures are ordered origin, width, depth, height, so
/// adapters call `box_from_edges(p[0], p[1], p[3], p[2], ..)`.
pub fn box_from_edges(
    origin: Point3,
    x: Point3,
    y: Point3,
    z: Point3,
    options: &BoxOptions,
) -> QuickResult<BoxMeasurement> {
    box_from_edges_raw(Some(origin), Some(x), Some(y), Some(z), options.orthogonality_tolerance_deg)
}

/// Callers must have performed the `object(options, 'Box options')` check.
pub(crate) fn box_from_edges_raw(
    origin: Option<Point3>,
    x: Option<Point3>,
    y: Option<Point3>,
    z: Option<Point3>,
    tolerance: Option<f64>,
) -> QuickResult<BoxMeasurement> {
    let o = point3(origin, "Box origin")?;
    let ends = [
        point3(x, "Width endpoint")?,
        point3(y, "Height endpoint")?,
        point3(z, "Depth endpoint")?,
    ];
    let edges = ends.map(|p| subtract(p, o));
    let lengths = edges.map(norm);
    checked_output(&lengths)?;
    if lengths.iter().any(|length| *length <= 1e-9) {
        return fail("All three box edges must have distinct endpoints and positive length.");
    }
    let tolerance = match tolerance {
        None => 5.0,
        Some(t) => finite(t, "Orthogonality tolerance")?,
    };
    if !(0.0..=20.0).contains(&tolerance) {
        return fail("Orthogonality tolerance must be between 0 and 20 degrees.");
    }
    let angles = [(0usize, 1usize), (0, 2), (1, 2)].map(|(i, j)| {
        // Dot normalized vectors avoids overflow when coordinates are large.
        let u = Point3 { x: edges[i].x / lengths[i], y: edges[i].y / lengths[i], z: edges[i].z / lengths[i] };
        let v = Point3 { x: edges[j].x / lengths[j], y: edges[j].y / lengths[j], z: edges[j].z / lengths[j] };
        js::max([-1.0, js::min([1.0, dot(u, v)])]).acos() / DEG
    });
    let max_deviation = js::max(angles.iter().map(|angle| (angle - 90.0).abs()));
    if max_deviation > tolerance + 1e-9 {
        return fail(format!(
            "The selected box edges are not perpendicular within {} degrees. Select one corner and its three adjacent corners.",
            js::number_to_string(tolerance)
        ));
    }
    let volume_m3 = lengths[0] * lengths[1] * lengths[2];
    checked_output(&[volume_m3])?;
    Ok(BoxMeasurement {
        width_m: lengths[0],
        height_m: lengths[1],
        depth_m: lengths[2],
        volume_m3,
        edge_angles_deg: EdgeAngles { width_height: angles[0], width_depth: angles[1], height_depth: angles[2] },
        orthogonality_max_error_deg: max_deviation,
        assumptions: strings(&[
            "The selected edges define a rectangular box. Volume is the product of its three edge lengths.",
            "All points share one metric coordinate frame and one capture session.",
        ]),
    })
}

// ---------------------------------------------------------------------- room

fn cross2(a: Point3, b: Point3, c: Point3) -> f64 {
    (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x)
}

fn same_floor_point(a: Point3, b: Point3, epsilon: f64) -> bool {
    js::hypot(&[a.x - b.x, a.z - b.z]) <= epsilon
}

fn segments_intersect(a: Point3, b: Point3, c: Point3, d: Point3, eps_distance: f64, eps_area: f64) -> bool {
    let orient = |value: f64| if value.abs() <= eps_area { 0.0 } else { js::sign(value) };
    let p = orient(cross2(a, b, c));
    let q = orient(cross2(a, b, d));
    let r = orient(cross2(c, d, a));
    let s = orient(cross2(c, d, b));
    if p * q < 0.0 && r * s < 0.0 {
        return true;
    }
    let on_segment = |u: Point3, v: Point3, t: Point3| {
        t.x >= js::min([u.x, v.x]) - eps_distance
            && t.x <= js::max([u.x, v.x]) + eps_distance
            && t.z >= js::min([u.z, v.z]) - eps_distance
            && t.z <= js::max([u.z, v.z]) + eps_distance
    };
    (!js::truthy(p) && on_segment(a, b, c))
        || (!js::truthy(q) && on_segment(a, b, d))
        || (!js::truthy(r) && on_segment(c, d, a))
        || (!js::truthy(s) && on_segment(c, d, b))
}

/// Floor polygon on a horizontal X/Z plane in a right-handed Y-up frame
/// (`roomFromPoints`).
pub fn room_from_points(points: &[Point3], options: &RoomOptions) -> QuickResult<RoomMeasurement> {
    let points: Vec<Option<Point3>> = points.iter().copied().map(Some).collect();
    room_from_points_raw(Some(&points), options.level_tolerance_m, options.height_m)
}

/// `points` is `None` when the JS value is not an array; elements are `None`
/// when not objects. Callers must have performed the options object check.
pub(crate) fn room_from_points_raw(
    points: Option<&[Option<Point3>]>,
    level_tolerance_m: Option<f64>,
    height_m: Option<f64>,
) -> QuickResult<RoomMeasurement> {
    let points = match points {
        Some(p) if (3..=MAX_CAPTURE_POINTS).contains(&p.len()) => p,
        _ => return fail("Select between 3 and 1000 floor corners, in order around the room."),
    };
    let pts = points
        .iter()
        .enumerate()
        .map(|(i, p)| point3(*p, &format!("Floor point {}", i + 1)))
        .collect::<QuickResult<Vec<_>>>()?;
    let tolerance = match level_tolerance_m {
        None => 0.02,
        Some(t) => nonnegative(t, "Floor level tolerance")?,
    };
    let ys: Vec<f64> = pts.iter().map(|p| p.y).collect();
    if js::max(ys.iter().copied()) - js::min(ys.iter().copied()) > tolerance + 1e-12 {
        return fail("Floor points are not on one horizontal level. Select floor corners only.");
    }
    let origin = pts[0];
    let local: Vec<Point3> = pts.iter().map(|p| subtract(*p, origin)).collect();
    let n = local.len();
    let span = js::max(local.iter().map(|p| js::hypot(&[p.x, p.z])));
    if !span.is_finite() || span == 0.0 {
        return fail("The floor polygon has no measurable size.");
    }
    let eps_distance = 1e-10 * js::max([1.0, span]);
    let eps_area = eps_distance * span;
    for i in 0..n {
        for j in i + 1..n {
            if same_floor_point(local[i], local[j], eps_distance) {
                return fail("Floor corners must be distinct. Do not repeat the first corner at the end.");
            }
        }
        let previous = local[(i + n - 1) % n];
        let current = local[i];
        let next = local[(i + 1) % n];
        let turn = cross2(previous, current, next);
        let forward_dot = (current.x - previous.x) * (next.x - current.x)
            + (current.z - previous.z) * (next.z - current.z);
        if turn.abs() <= eps_area && forward_dot < 0.0 {
            return fail("The floor boundary doubles back on itself. Select corners in boundary order.");
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            if j == i + 1 || (i == 0 && j == n - 1) {
                continue;
            }
            if segments_intersect(local[i], local[(i + 1) % n], local[j], local[(j + 1) % n], eps_distance, eps_area) {
                return fail("The floor polygon crosses or touches itself. Select corners in order around the boundary.");
            }
        }
    }
    let mut twice_area = 0.0;
    let mut wall_lengths_m = Vec::with_capacity(n);
    for i in 0..n {
        let a = local[i];
        let b = local[(i + 1) % n];
        twice_area += a.x * b.z - a.z * b.x;
        wall_lengths_m.push(js::hypot(&[b.x - a.x, b.z - a.z]));
    }
    let floor_area_m2 = twice_area.abs() / 2.0;
    if !(floor_area_m2 > eps_area) {
        return fail("The floor polygon has zero or numerically unstable area.");
    }
    let perimeter_m = wall_lengths_m.iter().fold(0.0, |sum, length| sum + length);
    let height_m = match height_m {
        None => None,
        Some(h) => Some(positive(h, "Room height in meters")?),
    };
    let volume_m3 = height_m.map(|h| floor_area_m2 * h);
    let mut outputs = vec![floor_area_m2, perimeter_m];
    outputs.extend_from_slice(&wall_lengths_m);
    outputs.extend(volume_m3);
    checked_output(&outputs)?;
    let count = ys.len() as f64;
    let mut assumptions = strings(&[
        "The selected corners form one simple horizontal floor boundary in a shared metric coordinate frame.",
        "Lengths and area use the horizontal X/Z projection; small accepted Y variation is ignored.",
    ]);
    if height_m.is_some() {
        assumptions.push("Volume assumes the supplied room height is constant over the entire floor area.".into());
    }
    Ok(RoomMeasurement {
        floor_area_m2,
        perimeter_m,
        wall_lengths_m,
        height_m,
        volume_m3,
        floor_elevation_m: ys.iter().fold(0.0, |sum, value| sum + value / count),
        assumptions,
    })
}
