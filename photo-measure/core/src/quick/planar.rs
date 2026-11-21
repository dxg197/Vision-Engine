//! Planar homography measurement on a known reference rectangle
//! (port of `web/core/planar.js`, the `PhotoGeometry` global).

use serde::{Deserialize, Serialize};

use super::{fail, js, QuickError, QuickResult};

pub const MIN_EDGE_PIXELS: f64 = 8.0;
pub const MIN_AREA_PIXELS: f64 = 100.0;
pub const MIN_CORNER_SINE: f64 = 0.01;
pub const HORIZON_TOLERANCE: f64 = 1e-5;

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
/// outside the reference quadrilateral; it is not an error bound.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanarMeasurement {
    pub length: f64,
    pub extrapolated: bool,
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

/// Shoelace area of an ordered polygon (`polygonArea`). Fewer than three
/// points give 0. The caller must supply a simple, correctly ordered polygon.
pub fn polygon_area(points: &[Point2]) -> QuickResult<f64> {
    let pts = points.iter().map(|p| point(*p)).collect::<QuickResult<Vec<_>>>()?;
    let result = signed_area(&pts).abs();
    if !result.is_finite() {
        return fail("The polygon coordinates are too large.");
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
    if polygon_area(&pts)? < MIN_AREA_PIXELS {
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

/// Physical distance between two image points on the reference plane
/// (`measure`).
pub fn measure(calibration: &Calibration, a: Point2, b: Point2) -> QuickResult<PlanarMeasurement> {
    measure_impl(calibration, a, b, true)
}

/// `corners_readable` is false when a JSON calibration had a `null` corner,
/// on which the JavaScript crashes with a TypeError after mapping.
pub(crate) fn measure_impl(
    calibration: &Calibration,
    a: Point2,
    b: Point2,
    corners_readable: bool,
) -> QuickResult<PlanarMeasurement> {
    let first = map_point(calibration, a)?;
    let second = map_point(calibration, b)?;
    if calibration.corners.len() != 4 || !corners_readable {
        return Err(QuickError::new(MSG_REFERENCE));
    }
    let length = js::hypot(&[second.x - first.x, second.y - first.y]);
    if !length.is_finite() {
        return fail("This distance cannot be measured reliably.");
    }
    Ok(PlanarMeasurement {
        length,
        extrapolated: !inside_convex_quad(&calibration.corners, a)
            || !inside_convex_quad(&calibration.corners, b),
    })
}
