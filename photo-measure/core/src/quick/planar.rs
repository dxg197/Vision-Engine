//! Planar homography measurement on a known reference rectangle
//! (port of `web/core/planar.js`, the `PhotoGeometry` global).

use serde::{Deserialize, Serialize};

use super::{fail, js, QuickError, QuickResult};

pub const MIN_EDGE_PIXELS: f64 = 8.0;
pub const MIN_AREA_PIXELS: f64 = 100.0;
pub const MIN_CORNER_SINE: f64 = 0.01;
pub const HORIZON_TOLERANCE: f64 = 1e-5;
pub const MAX_POLYGON_POINTS: usize = 1000;
/// Default tap (placement) uncertainty, in image pixels, for each selected point.
pub const DEFAULT_TAP_SIGMA_PX: f64 = 1.5;

const MSG_POINT: &str = "Choose a valid point inside the photo.";
const MSG_REFERENCE: &str = "Choose a valid reference rectangle first.";

/// An image point (pixels) or a point on the reference plane (reference units).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Point2 {
    pub x: f64,
    pub y: f64,
}

/// A reference-plane calibration: the image-to-plane homography (row-major,
/// normalised so the reference centre has denominator +1), the validated
/// image corners, and the reference's physical width and height.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    pub matrix: Vec<f64>,
    pub corners: Vec<Point2>,
    pub width: f64,
    pub height: f64,
}

/// Result of [`measure`]. `extrapolated` is true when either endpoint lies
/// outside the reference quadrilateral. `uncertainty` is the first-order
/// propagation of a tap error of `sigma_px` pixels on every corner and
/// endpoint (see [`measure_with_sigma`]), with `low`/`high` the interval
/// `[max(0, length - uncertainty), length + uncertainty]`; all three are
/// `None` when a shifted input can no longer be measured (unbounded).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanarMeasurement {
    pub length: f64,
    pub extrapolated: bool,
    pub uncertainty: Option<f64>,
    pub low: Option<f64>,
    pub high: Option<f64>,
}

/// Result of [`measure_area`]: like [`PlanarMeasurement`] for an outline's
/// area on the reference plane.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanarArea {
    pub area: f64,
    pub extrapolated: bool,
    pub uncertainty: Option<f64>,
    pub low: Option<f64>,
    pub high: Option<f64>,
}

fn point(p: Point2) -> QuickResult<Point2> {
    if !p.x.is_finite() || !p.y.is_finite() {
        return fail(MSG_POINT);
    }
    Ok(p)
}

fn signed_area(points: &[Point2]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }
    // Translate before multiplying to avoid cancellation for large offsets.
    let origin = points[0];
    let mut twice_area = 0.0;
    for pair in points[1..].windows(2) {
        let (a, b) = (pair[0], pair[1]);
        twice_area += (a.x - origin.x) * (b.y - origin.y) - (a.y - origin.y) * (b.x - origin.x);
    }
    twice_area / 2.0
}

/// Shoelace area without shape checks (the reference quad is validated
/// separately).
fn shoelace_area(pts: &[Point2]) -> QuickResult<f64> {
    let result = signed_area(pts).abs();
    if !result.is_finite() {
        return fail("The polygon coordinates are too large.");
    }
    Ok(result)
}

fn cross2(a: Point2, b: Point2, c: Point2) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

/// Same test as `roomFromPoints`, on the x/y plane.
fn segments_intersect(a: Point2, b: Point2, c: Point2, d: Point2, eps_distance: f64, eps_area: f64) -> bool {
    let orient = |value: f64| if value.abs() <= eps_area { 0.0 } else { js::sign(value) };
    let p = orient(cross2(a, b, c));
    let q = orient(cross2(a, b, d));
    let r = orient(cross2(c, d, a));
    let s = orient(cross2(c, d, b));
    if p * q < 0.0 && r * s < 0.0 {
        return true;
    }
    let on_segment = |u: Point2, v: Point2, t: Point2| {
        t.x >= js::min([u.x, v.x]) - eps_distance
            && t.x <= js::max([u.x, v.x]) + eps_distance
            && t.y >= js::min([u.y, v.y]) - eps_distance
            && t.y <= js::max([u.y, v.y]) + eps_distance
    };
    (!js::truthy(p) && on_segment(a, b, c))
        || (!js::truthy(q) && on_segment(a, b, d))
        || (!js::truthy(r) && on_segment(c, d, a))
        || (!js::truthy(s) && on_segment(c, d, b))
}

/// Area of a simple polygon given in boundary order (`polygonArea`).
/// Between 3 and [`MAX_POLYGON_POINTS`] distinct corners are required;
/// repeated, folded and self-crossing outlines are rejected.
pub fn polygon_area(points: &[Point2]) -> QuickResult<f64> {
    let pts = points.iter().map(|p| point(*p)).collect::<QuickResult<Vec<_>>>()?;
    if pts.len() < 3 || pts.len() > MAX_POLYGON_POINTS {
        return fail("Select between 3 and 1000 outline corners, in order around the shape.");
    }
    let origin = pts[0];
    let local: Vec<Point2> = pts.iter().map(|p| Point2 { x: p.x - origin.x, y: p.y - origin.y }).collect();
    let span = js::max(local.iter().map(|p| js::hypot(&[p.x, p.y])));
    if !span.is_finite() {
        return fail("The polygon coordinates are too large.");
    }
    if span == 0.0 {
        return fail("The outline has no measurable size.");
    }
    let eps_distance = 1e-10 * js::max([1.0, span]);
    let eps_area = eps_distance * span;
    let n = local.len();
    for i in 0..n {
        for j in i + 1..n {
            if js::hypot(&[local[i].x - local[j].x, local[i].y - local[j].y]) <= eps_distance {
                return fail("Outline corners must be distinct. Do not repeat the first corner at the end.");
            }
        }
        let previous = local[(i + n - 1) % n];
        let current = local[i];
        let next = local[(i + 1) % n];
        let turn = cross2(previous, current, next);
        let forward_dot =
            (current.x - previous.x) * (next.x - current.x) + (current.y - previous.y) * (next.y - current.y);
        if turn.abs() <= eps_area && forward_dot < 0.0 {
            return fail("The outline doubles back on itself. Select corners in boundary order.");
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            if j == i + 1 || (i == 0 && j == n - 1) {
                continue;
            }
            if segments_intersect(local[i], local[(i + 1) % n], local[j], local[(j + 1) % n], eps_distance, eps_area) {
                return fail("The outline crosses or touches itself. Select corners in order around the boundary.");
            }
        }
    }
    let result = shoelace_area(&pts)?;
    if !(result > eps_area) {
        return fail("The outline has zero or numerically unstable area.");
    }
    Ok(result)
}

fn validate_quad(corners: &[Point2]) -> QuickResult<[Point2; 4]> {
    let Ok(raw) = <[Point2; 4]>::try_from(corners) else {
        return fail("Select all four corners of the reference, in order around its edge.");
    };
    let mut pts = raw;
    for p in pts.iter_mut() {
        *p = point(*p)?;
    }
    let mut turn_sign = 0.0f64;
    for i in 0..4 {
        let a = pts[i];
        let b = pts[(i + 1) % 4];
        let c = pts[(i + 2) % 4];
        let ux = b.x - a.x;
        let uy = b.y - a.y;
        let vx = c.x - b.x;
        let vy = c.y - b.y;
        let length_u = js::hypot(&[ux, uy]);
        let length_v = js::hypot(&[vx, vy]);
        if length_u < MIN_EDGE_PIXELS || length_v < MIN_EDGE_PIXELS {
            return fail("The reference is too small in the photo. Use a larger reference or move closer.");
        }
        let cross = ux * vy - uy * vx;
        if !cross.is_finite() || cross.abs() / (length_u * length_v) < MIN_CORNER_SINE {
            return fail("The reference corners are nearly in a line. Use a less angled photo.");
        }
        let sign = js::sign(cross);
        if js::truthy(turn_sign) && sign != turn_sign {
            return fail("The reference corners cross or fold inward. Select them in order around the rectangle.");
        }
        turn_sign = sign;
    }
    if shoelace_area(&pts)? < MIN_AREA_PIXELS {
        return fail("The reference covers too little of the photo. Use a larger reference or move closer.");
    }
    Ok(pts)
}

fn multiply3(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut result = [0.0; 9];
    for row in 0..3 {
        for col in 0..3 {
            for k in 0..3 {
                result[row * 3 + col] += a[row * 3 + k] * b[k * 3 + col];
            }
        }
    }
    result
}

/// Gaussian elimination with scaled partial pivoting, exactly as `solveLinear`.
fn solve_linear(rows: &[[f64; 8]; 8], rhs: &[f64; 8]) -> QuickResult<[f64; 8]> {
    const N: usize = 8;
    let mut a = [[0.0f64; N + 1]; N];
    for (i, row) in rows.iter().enumerate() {
        a[i][..N].copy_from_slice(row);
        a[i][N] = rhs[i];
    }
    let mut scales: [f64; N] = std::array::from_fn(|i| js::max(rows[i].iter().map(|v| v.abs())));
    for col in 0..N {
        let mut pivot = col;
        let mut best = 0.0;
        for row in col..N {
            let score = if js::truthy(scales[row]) { a[row][col].abs() / scales[row] } else { 0.0 };
            if score > best {
                best = score;
                pivot = row;
            }
        }
        // `best < 1e-12` in JS; best is never NaN here (NaN scores never win).
        if best < 1e-12 {
            return fail("This reference is too distorted to calibrate. Choose a clearer, less angled rectangle.");
        }
        a.swap(col, pivot);
        scales.swap(col, pivot);
        let divisor = a[col][col];
        for j in col..=N {
            a[col][j] /= divisor;
        }
        for row in col + 1..N {
            let factor = a[row][col];
            a[row][col] = 0.0;
            for j in col + 1..=N {
                a[row][j] -= factor * a[col][j];
            }
        }
    }
    let mut result = [0.0f64; N];
    for row in (0..N).rev() {
        let mut value = a[row][N];
        for col in row + 1..N {
            value -= a[row][col] * result[col];
        }
        result[row] = value;
    }
    Ok(result)
}

/// Calibrate the reference plane from four ordered image corners that map to
/// `(0,0)`, `(width,0)`, `(width,height)`, `(0,height)` (`calibrateRectangle`).
pub fn calibrate_rectangle(corners: &[Point2], width: f64, height: f64) -> QuickResult<Calibration> {
    if !width.is_finite() || width <= 0.0 || !height.is_finite() || height <= 0.0 {
        return fail("Enter a positive reference width and height.");
    }
    let pts = validate_quad(corners)?;
    let cx = pts.iter().fold(0.0, |sum, p| sum + p.x / 4.0);
    let cy = pts.iter().fold(0.0, |sum, p| sum + p.y / 4.0);
    let rms = pts
        .iter()
        .fold(0.0, |sum, p| {
            let dx = p.x - cx;
            let dy = p.y - cy;
            sum + (dx * dx + dy * dy) / 4.0
        })
        .sqrt();
    let scale = std::f64::consts::SQRT_2 / rms;
    let normalized = pts.map(|p| Point2 { x: (p.x - cx) * scale, y: (p.y - cy) * scale });
    // Solve in a normalized image frame and a unit square. Physical dimensions
    // enter only after solving, avoiding poor conditioning from the units.
    let targets = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let mut rows = [[0.0; 8]; 8];
    let mut rhs = [0.0; 8];
    for i in 0..4 {
        let Point2 { x, y } = normalized[i];
        let (u, v) = targets[i];
        rows[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y];
        rhs[2 * i] = u;
        rows[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y];
        rhs[2 * i + 1] = v;
    }
    let h = solve_linear(&rows, &rhs)?;
    let normalized_matrix = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0];
    let source_normalization = [scale, 0.0, -scale * cx, 0.0, scale, -scale * cy, 0.0, 0.0, 1.0];
    let target_denormalization =
        [width / 2.0, 0.0, width / 2.0, 0.0, height / 2.0, height / 2.0, 0.0, 0.0, 1.0];
    let mut matrix =
        multiply3(&target_denormalization, &multiply3(&normalized_matrix, &source_normalization));
    let center_denominator = matrix[6] * cx + matrix[7] * cy + matrix[8];
    matrix = matrix.map(|value| value / center_denominator);
    if !matrix.iter().all(|v| v.is_finite()) {
        return fail("This reference cannot be calibrated. Try a larger, clearer rectangle.");
    }
    let calibration = Calibration { matrix: matrix.to_vec(), corners: pts.to_vec(), width, height };
    let expected = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)];
    for i in 0..4 {
        let mapped = map_point(&calibration, pts[i])?;
        if (mapped.x - expected[i].0).abs() / width > 1e-6
            || (mapped.y - expected[i].1).abs() / height > 1e-6
        {
            return fail("The reference calibration is unstable. Use a larger, less angled rectangle.");
        }
    }
    Ok(calibration)
}

fn checked_matrix(calibration: &Calibration) -> QuickResult<[f64; 9]> {
    match <[f64; 9]>::try_from(calibration.matrix.as_slice()) {
        Ok(m) if m.iter().all(|v| v.is_finite()) => Ok(m),
        _ => fail(MSG_REFERENCE),
    }
}

/// Map an image point onto the reference plane (`mapPoint`). Points on or
/// beyond the perspective horizon are rejected.
pub fn map_point(calibration: &Calibration, input: Point2) -> QuickResult<Point2> {
    let p = point(input)?;
    let m = checked_matrix(calibration)?;
    let w = m[6] * p.x + m[7] * p.y + m[8];
    let denominator_scale = js::max([1.0, (m[6] * p.x).abs(), (m[7] * p.y).abs(), m[8].abs()]);
    // The calibration normalizes the center denominator to +1. A nonpositive
    // denominator is on/beyond the horizon, on the unphysical opposite branch.
    if w <= HORIZON_TOLERANCE * denominator_scale {
        return fail("This point is too close to or beyond the perspective horizon. Choose points nearer the reference.");
    }
    let x = (m[0] * p.x + m[1] * p.y + m[2]) / w;
    let y = (m[3] * p.x + m[4] * p.y + m[5]) / w;
    if !x.is_finite() || !y.is_finite() {
        return fail("This point cannot be measured reliably. Choose a point nearer the reference.");
    }
    Ok(Point2 { x, y })
}

fn inside_convex_quad(corners: &[Point2], p: Point2) -> bool {
    let sign = js::sign(signed_area(corners));
    for i in 0..corners.len() {
        let a = corners[i];
        let b = corners[(i + 1) % corners.len()];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let tolerance = 1e-7 * js::max([1.0, dx * dx + dy * dy]);
        if sign * (dx * (p.y - a.y) - dy * (p.x - a.x)) < -tolerance {
            return false;
        }
    }
    true
}

/// `tapSigma(options)`: `None` is the default.
pub(crate) fn tap_sigma(sigma_px: Option<f64>) -> QuickResult<f64> {
    let sigma = sigma_px.unwrap_or(DEFAULT_TAP_SIGMA_PX);
    if !sigma.is_finite() || sigma < 0.0 {
        return fail("Tap uncertainty must be a finite, nonnegative number of pixels.");
    }
    Ok(sigma)
}

/// `propagate`: first-order propagation of tap error. Each image coordinate
/// (the four reference corners, then each measured point) is shifted by
/// -sigma and +sigma on its own; the larger change of the result per
/// coordinate is combined in quadrature. `None` when a shifted input can no
/// longer be calibrated or measured.
fn propagate(
    calibration: &Calibration,
    points: &[Point2],
    mapped: &[Point2],
    sigma: f64,
    corner_sigma: f64,
    value: fn(&[Point2]) -> QuickResult<f64>,
    nominal: f64,
) -> Option<f64> {
    let shifted_value = |pts: &[Point2]| -> QuickResult<f64> {
        let v = value(pts)?;
        if !v.is_finite() {
            return fail("unbounded");
        }
        Ok((v - nominal).abs())
    };
    let run = || -> QuickResult<Vec<f64>> {
        let mut deviations = Vec::with_capacity(8 + 2 * points.len());
        for i in 0..4 {
            for axis in 0..2 {
                let mut worst = 0.0;
                for sign in [-1.0, 1.0] {
                    let mut corners: Vec<Point2> = calibration.corners.clone();
                    if axis == 0 {
                        corners[i].x += sign * corner_sigma;
                    } else {
                        corners[i].y += sign * corner_sigma;
                    }
                    let shifted = calibrate_rectangle(&corners, calibration.width, calibration.height)?;
                    let pts = points.iter().map(|p| map_point(&shifted, *p)).collect::<QuickResult<Vec<_>>>()?;
                    worst = js::max([worst, shifted_value(&pts)?]);
                }
                deviations.push(worst);
            }
        }
        for i in 0..points.len() {
            for axis in 0..2 {
                let mut worst = 0.0;
                for sign in [-1.0, 1.0] {
                    let mut p = points[i];
                    if axis == 0 {
                        p.x += sign * sigma;
                    } else {
                        p.y += sign * sigma;
                    }
                    let mut pts = mapped.to_vec();
                    pts[i] = map_point(calibration, p)?;
                    worst = js::max([worst, shifted_value(&pts)?]);
                }
                deviations.push(worst);
            }
        }
        Ok(deviations)
    };
    let deviations = run().ok()?;
    let uncertainty = js::hypot(&deviations);
    uncertainty.is_finite().then_some(uncertainty)
}

/// `withInterval`: `(uncertainty, low, high)`.
fn interval(value: f64, uncertainty: Option<f64>) -> (Option<f64>, Option<f64>, Option<f64>) {
    match uncertainty {
        None => (None, None, None),
        Some(u) => (Some(u), Some(js::max([0.0, value - u])), Some(value + u)),
    }
}

fn segment_length(pts: &[Point2]) -> QuickResult<f64> {
    Ok(js::hypot(&[pts[1].x - pts[0].x, pts[1].y - pts[0].y]))
}

/// Physical distance between two image points on the reference plane
/// (`measure`), with the default tap uncertainty of
/// [`DEFAULT_TAP_SIGMA_PX`] pixels.
pub fn measure(calibration: &Calibration, a: Point2, b: Point2) -> QuickResult<PlanarMeasurement> {
    measure_impl(calibration, a, b, true, None, None)
}

/// [`measure`] with an explicit tap uncertainty in pixels
/// (`measure(calibration, a, b, {sigmaPx})`).
pub fn measure_with_sigma(
    calibration: &Calibration,
    a: Point2,
    b: Point2,
    sigma_px: f64,
) -> QuickResult<PlanarMeasurement> {
    measure_impl(calibration, a, b, true, Some(sigma_px), None)
}

/// `corners_readable` is false when a JSON calibration had a `null` corner,
/// on which the JavaScript crashes with a TypeError after the length check.
pub(crate) fn measure_impl(
    calibration: &Calibration,
    a: Point2,
    b: Point2,
    corners_readable: bool,
    sigma_px: Option<f64>,
    corner_sigma_px: Option<f64>,
) -> QuickResult<PlanarMeasurement> {
    let first = map_point(calibration, a)?;
    let second = map_point(calibration, b)?;
    if calibration.corners.len() != 4 {
        return Err(QuickError::new(MSG_REFERENCE));
    }
    let length = js::hypot(&[second.x - first.x, second.y - first.y]);
    if !length.is_finite() {
        return fail("This distance cannot be measured reliably.");
    }
    if !corners_readable {
        // The JavaScript throws a TypeError reading the null corner here.
        return Err(QuickError::new(MSG_REFERENCE));
    }
    let extrapolated =
        !inside_convex_quad(&calibration.corners, a) || !inside_convex_quad(&calibration.corners, b);
    let sigma = tap_sigma(sigma_px)?;
    // Reference corners found by the detector are more precise than taps.
    let corner_sigma = match corner_sigma_px { None => sigma, Some(_) => tap_sigma(corner_sigma_px)? };
    let uncertainty = propagate(calibration, &[a, b], &[first, second], sigma, corner_sigma, segment_length, length);
    let (uncertainty, low, high) = interval(length, uncertainty);
    Ok(PlanarMeasurement { length, extrapolated, uncertainty, low, high })
}

/// Area of an image outline on the reference plane (`measureArea`), with the
/// same extrapolation flag and tap-error interval as [`measure`]. `sigma_px`
/// `None` uses [`DEFAULT_TAP_SIGMA_PX`].
pub fn measure_area(calibration: &Calibration, points: &[Point2], sigma_px: Option<f64>) -> QuickResult<PlanarArea> {
    measure_area_impl(calibration, points, true, sigma_px, None)
}

pub(crate) fn measure_area_impl(
    calibration: &Calibration,
    points: &[Point2],
    corners_readable: bool,
    sigma_px: Option<f64>,
    corner_sigma_px: Option<f64>,
) -> QuickResult<PlanarArea> {
    let pts = points.iter().map(|p| point(*p)).collect::<QuickResult<Vec<_>>>()?;
    let mapped = pts.iter().map(|p| map_point(calibration, *p)).collect::<QuickResult<Vec<_>>>()?;
    if calibration.corners.len() != 4 {
        return Err(QuickError::new(MSG_REFERENCE));
    }
    let area = polygon_area(&mapped)?;
    let sigma = tap_sigma(sigma_px)?;
    let corner_sigma = match corner_sigma_px { None => sigma, Some(_) => tap_sigma(corner_sigma_px)? };
    if !corners_readable {
        // The JavaScript throws a TypeError reading the null corner here.
        return Err(QuickError::new(MSG_REFERENCE));
    }
    let extrapolated = pts.iter().any(|p| !inside_convex_quad(&calibration.corners, *p));
    let uncertainty = propagate(calibration, &pts, &mapped, sigma, corner_sigma, shoelace_area, area);
    let (uncertainty, low, high) = interval(area, uncertainty);
    Ok(PlanarArea { area, extrapolated, uncertainty, low, high })
}
