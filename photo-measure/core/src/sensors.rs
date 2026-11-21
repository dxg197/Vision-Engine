//! Optional phone-sensor inputs (gravity, sensor depth samples, detected
//! planes) and the cross-checks reported from them.
//!
//! Diamond Mobile fills these from ARKit/ARCore; the free app sends none, and
//! without them the report is unchanged. Everything here is a check or a
//! label: points are never moved, rotated or rescaled, and no check ever
//! claims an accuracy has been verified. The results go in a top-level
//! `sensors` object (present only when an input is) plus, on released points,
//! `height_above_floor_m` / `height_relative_to_lowest_point_m` and `surface`.
//!
//! Conventions: the world frame is the request's `world_from_camera` frame
//! (OpenCV camera-to-world, metres); camera vectors use OpenCV axes of that
//! frame's raster (x right, y down, z forward); depth-sample pixel
//! coordinates put pixel i over [i, i+1] (the core's keypoints put pixel
//! centres at integers, so samples are shifted by -0.5 px internally).

use std::collections::{BTreeMap, HashMap, HashSet};

use nalgebra::{Vector2, Vector3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::geometry::{median, Intrinsics, Pose};

pub const MAX_DEPTH_SAMPLES_PER_FRAME: usize = 4096;
/// Most samples allowed in one search cell (bounds the comparison cost).
pub const MAX_DEPTH_SAMPLES_PER_CELL: usize = 64;
pub const MIN_DEPTH_M: f64 = 0.05;
pub const MAX_DEPTH_M: f64 = 20.0;
pub const MAX_PLANES: usize = 64;
pub const MAX_PLANE_ID_BYTES: usize = 64;
pub const MAX_BOUNDARY_VERTICES: usize = 64;
pub const MAX_PLANE_EXTENT_M: f64 = 50.0;
/// Accepted |norm - 1| for gravity, plane normals and plane axes.
pub const UNIT_NORM_TOLERANCE: f64 = 0.05;
/// Accepted |cos| between a plane's axis and its normal (about 2.9 degrees).
pub const AXIS_PERPENDICULAR_TOLERANCE: f64 = 0.05;
/// Accepted distance of a boundary vertex from its plane.
pub const BOUNDARY_PLANE_TOLERANCE_M: f64 = 0.02;

/// Largest angle between one frame's world gravity and the common direction.
pub const GRAVITY_SPREAD_THRESHOLD_DEG: f64 = 2.0;
/// Largest tilt of the floor plane's normal from gravity before it is flagged.
pub const FLOOR_LEVEL_TOLERANCE_DEG: f64 = 5.0;

/// Sensor samples within this many pixels of a point's observation are used.
pub const DEPTH_SEARCH_RADIUS_PX: f64 = 10.0;
/// Local samples must agree: at least half their weight within this relative
/// band of the weighted median, otherwise the point sits on a depth edge.
pub const DEPTH_EDGE_BAND: f64 = 0.05;
/// Relative depth-scale disagreement tolerated beyond the statistical bound.
pub const DEPTH_SCALE_TOLERANCE: f64 = 0.03;
pub const DEPTH_MIN_COMPARISONS: usize = 20;
pub const DEPTH_MIN_FRAME_COMPARISONS: usize = 10;
/// Above this 3-standard-error bound the depth comparison is too noisy to judge.
pub const DEPTH_MAX_VERIFIABLE_BOUND: f64 = 0.10;

/// Surface tolerance: max(this, SURFACE_SIGMA_MULTIPLIER * point sigma).
pub const SURFACE_MIN_TOLERANCE_M: f64 = 0.01;
pub const SURFACE_SIGMA_MULTIPLIER: f64 = 3.0;
/// Floor on the per-point image noise used in the point sigma.
pub const POINT_SIGMA_MIN_PX: f64 = 0.5;

/// One sensor depth sample. `depth_m` is Z along the optical axis.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DepthSample {
    pub u: f64,
    pub v: f64,
    pub depth_m: f64,
    pub confidence: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlaneClass {
    Floor,
    Wall,
    Table,
    Ceiling,
    Seat,
    Unknown,
}

impl PlaneClass {
    pub const ALL: [PlaneClass; 6] = [PlaneClass::Floor, PlaneClass::Wall, PlaneClass::Table,
                                      PlaneClass::Ceiling, PlaneClass::Seat, PlaneClass::Unknown];
    pub fn as_str(&self) -> &'static str {
        match self {
            PlaneClass::Floor => "floor",
            PlaneClass::Wall => "wall",
            PlaneClass::Table => "table",
            PlaneClass::Ceiling => "ceiling",
            PlaneClass::Seat => "seat",
            PlaneClass::Unknown => "unknown",
        }
    }
}

/// A detected plane in the request's world frame. `extent_m` are full side
/// lengths centred on `center_world`; `axis_world` is the in-plane direction
/// of `extent_m[0]`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Plane {
    pub id: String,
    pub classification: PlaneClass,
    pub center_world: [f64; 3],
    pub normal_world: [f64; 3],
    pub extent_m: [f64; 2],
    pub axis_world: [f64; 3],
    #[serde(default)]
    pub boundary_world: Option<Vec<[f64; 3]>>,
}

/// Per-frame sensor inputs, aligned with the request's frames.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameSensors {
    pub gravity_camera: Option<[f64; 3]>,
    pub depth_samples: Option<Vec<DepthSample>>,
}

impl FrameSensors {
    pub fn is_empty(&self) -> bool {
        self.gravity_camera.is_none() && self.depth_samples.is_none()
    }
}

/// All optional sensor inputs. `frames` is empty or has one entry per frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SensorInputs {
    pub frames: Vec<FrameSensors>,
    pub planes: Option<Vec<Plane>>,
}

impl SensorInputs {
    /// True when nothing was supplied: the report must then be unchanged.
    pub fn is_empty(&self) -> bool {
        self.planes.is_none() && self.frames.iter().all(FrameSensors::is_empty)
    }
}

fn finite3(v: &[f64; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn unit(v: &[f64; 3]) -> bool {
    finite3(v) && (Vector3::from(*v).norm() - 1.0).abs() <= UNIT_NORM_TOLERANCE
}

/// Validate one frame's sensors against its calibration raster.
/// `label` names the frame in error messages.
pub fn validate_frame(sensors: &FrameSensors, intrinsics: &Intrinsics, label: &str) -> Result<(), String> {
    if let Some(g) = &sensors.gravity_camera {
        if !unit(g) {
            return Err(format!("{label}: gravity_camera must be a finite unit vector (|norm - 1| <= {UNIT_NORM_TOLERANCE})"));
        }
    }
    if let Some(samples) = &sensors.depth_samples {
        if samples.len() > MAX_DEPTH_SAMPLES_PER_FRAME {
            return Err(format!("{label}: depth_samples has {} entries; at most {MAX_DEPTH_SAMPLES_PER_FRAME} are allowed",
                               samples.len()));
        }
        let (w, h) = (intrinsics.width as f64, intrinsics.height as f64);
        for (k, s) in samples.iter().enumerate() {
            if !(s.u.is_finite() && s.v.is_finite() && (0.0..=w).contains(&s.u) && (0.0..=h).contains(&s.v)) {
                return Err(format!("{label}: depth sample {k} lies outside the {w}x{h} raster"));
            }
            if !(s.depth_m.is_finite() && (MIN_DEPTH_M..=MAX_DEPTH_M).contains(&s.depth_m)) {
                return Err(format!("{label}: depth sample {k} depth_m must be from {MIN_DEPTH_M} to {MAX_DEPTH_M} metres"));
            }
            if !(s.confidence.is_finite() && (0.0..=1.0).contains(&s.confidence)) {
                return Err(format!("{label}: depth sample {k} confidence must be from 0 to 1"));
            }
        }
        // Bound the per-point search cost: samples must be spread out, not piled into
        // one spot (a 14 px grid puts about 1 sample in each 10 px cell).
        let mut counts = std::collections::HashMap::new();
        for s in samples {
            let cell = ((s.u / DEPTH_SEARCH_RADIUS_PX) as u32, (s.v / DEPTH_SEARCH_RADIUS_PX) as u32);
            let n = counts.entry(cell).or_insert(0usize);
            *n += 1;
            if *n > MAX_DEPTH_SAMPLES_PER_CELL {
                return Err(format!("{label}: depth samples are too dense: more than {MAX_DEPTH_SAMPLES_PER_CELL} within one {DEPTH_SEARCH_RADIUS_PX} px cell"));
            }
        }
    }
    Ok(())
}

pub fn validate_planes(planes: &[Plane]) -> Result<(), String> {
    if planes.len() > MAX_PLANES {
        return Err(format!("planes has {} entries; at most {MAX_PLANES} are allowed", planes.len()));
    }
    let mut ids = HashSet::new();
    for p in planes {
        if p.id.is_empty() || p.id.len() > MAX_PLANE_ID_BYTES {
            return Err(format!("plane id must be 1 to {MAX_PLANE_ID_BYTES} bytes"));
        }
        let fail = |m: &str| Err(format!("plane {:?}: {m}", p.id));
        if !ids.insert(p.id.as_str()) {
            return fail("duplicate plane id");
        }
        if !finite3(&p.center_world) {
            return fail("center_world must be finite");
        }
        if !unit(&p.normal_world) {
            return fail(&format!("normal_world must be a finite unit vector (|norm - 1| <= {UNIT_NORM_TOLERANCE})"));
        }
        if !unit(&p.axis_world) {
            return fail(&format!("axis_world must be a finite unit vector (|norm - 1| <= {UNIT_NORM_TOLERANCE})"));
        }
        let (n, a) = (Vector3::from(p.normal_world).normalize(), Vector3::from(p.axis_world).normalize());
        if n.dot(&a).abs() > AXIS_PERPENDICULAR_TOLERANCE {
            return fail(&format!("axis_world must be perpendicular to normal_world (|cos| <= {AXIS_PERPENDICULAR_TOLERANCE})"));
        }
        if !p.extent_m.iter().all(|e| e.is_finite() && *e > 0.0 && *e <= MAX_PLANE_EXTENT_M) {
            return fail(&format!("extent_m must be greater than 0 and at most {MAX_PLANE_EXTENT_M} metres"));
        }
        if let Some(boundary) = &p.boundary_world {
            if !(3..=MAX_BOUNDARY_VERTICES).contains(&boundary.len()) {
                return fail(&format!("boundary_world must have 3 to {MAX_BOUNDARY_VERTICES} vertices"));
            }
            let c = Vector3::from(p.center_world);
            for v in boundary {
                if !finite3(v) {
                    return fail("boundary_world vertices must be finite");
                }
                let d = Vector3::from(*v) - c;
                if d.dot(&n).abs() > BOUNDARY_PLANE_TOLERANCE_M {
                    return fail(&format!("boundary_world vertices must lie within {BOUNDARY_PLANE_TOLERANCE_M} m of the plane"));
                }
                if d.norm() > MAX_PLANE_EXTENT_M {
                    return fail(&format!("boundary_world vertices must lie within {MAX_PLANE_EXTENT_M} m of center_world"));
                }
            }
        }
    }
    Ok(())
}

/// A frame as seen by the sensor checks (final, reported pose).
pub struct FrameView<'a> {
    pub frame_id: i64,
    pub intrinsics: &'a Intrinsics,
    pub pose: Option<&'a Pose>,
    pub sensors: Option<&'a FrameSensors>,
}

/// A released point as seen by the sensor checks.
pub struct PointView<'a> {
    pub xyz: Vector3<f64>,
    pub observations: &'a [(i64, Vector2<f64>)],
    pub reprojection_rmse_px: f64,
    pub max_parallax_deg: f64,
}

pub struct Analysis {
    /// The top-level `sensors` report object.
    pub report: Value,
    /// Extra fields for each released point, in point order.
    pub point_fields: Vec<Map<String, Value>>,
}

fn angle_deg(a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    a.cross(b).norm().atan2(a.dot(b)).to_degrees()
}

/// Robust location and spread: (median, 1.4826 * MAD, standard error of the
/// median = 1.2533 * sigma / sqrt(n)).
fn robust(values: &[f64]) -> (f64, f64, f64) {
    let mut v = values.to_vec();
    let m = median(&mut v);
    let mut dev: Vec<f64> = values.iter().map(|x| (x - m).abs()).collect();
    let sigma = 1.4826 * median(&mut dev);
    (m, sigma, 1.2533 * sigma / (values.len() as f64).sqrt())
}

struct Gravity {
    report: Value,
    up: Option<Vector3<f64>>,
    inconsistent: bool,
}

fn gravity(frames: &[FrameView]) -> Gravity {
    let mut entries: Vec<(i64, Option<Vector3<f64>>)> = Vec::new();
    for f in frames {
        if let Some(g) = f.sensors.and_then(|s| s.gravity_camera) {
            entries.push((f.frame_id, f.pose.map(|p| p.rotation() * Vector3::from(g).normalize())));
        }
    }
    let dirs: Vec<Vector3<f64>> = entries.iter().filter_map(|e| e.1).collect();
    let mut out = json!({
        "method": "imu_gravity_rotated_through_reported_poses",
        "threshold_deg": GRAVITY_SPREAD_THRESHOLD_DEG,
        "frames_with_gravity": entries.len(), "frames_compared": dirs.len(),
    });
    if dirs.is_empty() {
        out["verdict"] = "not_checked".into();
        out["reason"] = "no_tracked_frame_with_gravity".into();
        out["up_world"] = Value::Null;
        out["spread_deg"] = Value::Null;
        out["inconsistent_frame_ids"] = json!([]);
        out["per_frame"] = entries.iter().map(|(id, _)| json!({"frame_id": id, "status": "tracking_unavailable"})).collect();
        return Gravity { report: out, up: None, inconsistent: false };
    }
    // Robust centre: the medoid frame, then the mean of frames within the threshold of it.
    let medoid = (0..dirs.len()).map(|i| (i, dirs.iter().map(|d| angle_deg(&dirs[i], d)).sum::<f64>()))
        .fold((0, f64::INFINITY), |best, c| if c.1 < best.1 { c } else { best }).0;
    let down = dirs.iter().filter(|d| angle_deg(d, &dirs[medoid]) <= GRAVITY_SPREAD_THRESHOLD_DEG)
        .sum::<Vector3<f64>>().normalize();
    let up = -down;
    let deviations: Vec<f64> = dirs.iter().map(|d| angle_deg(d, &down)).collect();
    let spread = deviations.iter().cloned().fold(0.0, f64::max);
    let rms = (deviations.iter().map(|d| d * d).sum::<f64>() / deviations.len() as f64).sqrt();
    let mut per_frame = Vec::new();
    let mut bad = Vec::new();
    let mut k = 0;
    for (id, dir) in &entries {
        match dir {
            Some(_) => {
                let dev = deviations[k];
                k += 1;
                let ok = dev <= GRAVITY_SPREAD_THRESHOLD_DEG;
                if !ok { bad.push(*id) }
                per_frame.push(json!({"frame_id": id, "status": if ok { "consistent" } else { "inconsistent" },
                                      "deviation_deg": dev}));
            }
            None => per_frame.push(json!({"frame_id": id, "status": "tracking_unavailable"})),
        }
    }
    let inconsistent = dirs.len() >= 2 && spread > GRAVITY_SPREAD_THRESHOLD_DEG;
    let (verdict, reason) = if dirs.len() < 2 {
        ("not_checked", "fewer_than_two_tracked_frames_with_gravity")
    } else if inconsistent {
        ("inconsistent", "gravity_inconsistent_with_poses")
    } else {
        ("consistent", "gravity_consistent_with_poses")
    };
    out["verdict"] = verdict.into();
    out["reason"] = reason.into();
    out["up_world"] = json!([up.x, up.y, up.z]);
    out["spread_deg"] = spread.into();
    out["rms_deviation_deg"] = rms.into();
    out["inconsistent_frame_ids"] = if dirs.len() >= 2 { json!(bad) } else { json!([]) };
    out["per_frame"] = per_frame.into();
    Gravity { report: out, up: Some(up), inconsistent }
}

/// Uniform grid of one frame's samples (core pixel convention), cell = search radius.
struct DepthGrid<'a> {
    samples: &'a [DepthSample],
    cols: usize,
    rows: usize,
    cells: Vec<Vec<u32>>,
}

impl<'a> DepthGrid<'a> {
    fn new(samples: &'a [DepthSample], intrinsics: &Intrinsics) -> Self {
        let cols = (intrinsics.width as f64 / DEPTH_SEARCH_RADIUS_PX).ceil() as usize + 1;
        let rows = (intrinsics.height as f64 / DEPTH_SEARCH_RADIUS_PX).ceil() as usize + 1;
        let mut cells = vec![Vec::new(); cols * rows];
        for (k, s) in samples.iter().enumerate() {
            let (c, r) = Self::cell(s.u, s.v);
            cells[r.min(rows - 1) * cols + c.min(cols - 1)].push(k as u32);
        }
        DepthGrid { samples, cols, rows, cells }
    }

    fn cell(u: f64, v: f64) -> (usize, usize) {
        ((u / DEPTH_SEARCH_RADIUS_PX).floor().max(0.0) as usize, (v / DEPTH_SEARCH_RADIUS_PX).floor().max(0.0) as usize)
    }

    /// (depth, weight) of positive-confidence samples within the radius of a
    /// core-convention pixel, in input order.
    fn near(&self, px: Vector2<f64>) -> Vec<(f64, f64)> {
        // Back to the [i, i+1] convention the samples use.
        let (u, v) = (px.x + 0.5, px.y + 0.5);
        let (c, r) = Self::cell(u, v);
        let mut ids = Vec::new();
        for rr in r.saturating_sub(1)..=(r + 1).min(self.rows - 1) {
            for cc in c.saturating_sub(1)..=(c + 1).min(self.cols - 1) {
                ids.extend_from_slice(&self.cells[rr * self.cols + cc]);
            }
        }
        ids.sort_unstable();
        ids.into_iter().map(|k| &self.samples[k as usize])
            .filter(|s| s.confidence > 0.0 && (s.u - u).hypot(s.v - v) <= DEPTH_SEARCH_RADIUS_PX)
            .map(|s| (s.depth_m, s.confidence)).collect()
    }
}

fn weighted_median(mut values: Vec<(f64, f64)>) -> f64 {
    values.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let total: f64 = values.iter().map(|v| v.1).sum();
    let mut acc = 0.0;
    for (z, w) in &values {
        acc += w;
        if acc >= 0.5 * total {
            return *z;
        }
    }
    values.last().map_or(f64::NAN, |v| v.0)
}

struct Depth {
    report: Value,
    disagrees: bool,
    outliers: bool,
}

fn depth(frames: &[FrameView], points: &[PointView]) -> Depth {
    let mut index: HashMap<i64, usize> = HashMap::new();
    let mut grids: Vec<Option<DepthGrid>> = Vec::new();
    let mut frame_ids = Vec::new();
    for f in frames {
        if let Some(samples) = f.sensors.and_then(|s| s.depth_samples.as_deref()) {
            index.insert(f.frame_id, grids.len());
            frame_ids.push((f.frame_id, samples.len(), f.pose));
            grids.push(f.pose.map(|_| DepthGrid::new(samples, f.intrinsics)));
        }
    }
    let mut ratios: Vec<Vec<f64>> = vec![Vec::new(); grids.len()];
    let mut skipped: BTreeMap<&'static str, usize> = BTreeMap::new();
    for p in points {
        for (fid, px) in p.observations {
            let Some(&g) = index.get(fid) else { continue };
            let (Some(grid), Some(pose)) = (&grids[g], frame_ids[g].2) else { continue };
            let z_tri = (pose.rotation().transpose() * (p.xyz - pose.center())).z;
            if !(z_tri > 0.0) {
                *skipped.entry("behind_camera").or_default() += 1;
                continue;
            }
            let near = grid.near(*px);
            if near.is_empty() {
                *skipped.entry("no_nearby_confident_sample").or_default() += 1;
                continue;
            }
            let total: f64 = near.iter().map(|s| s.1).sum();
            let z = weighted_median(near.clone());
            let agreeing: f64 = near.iter().filter(|s| (s.0 - z).abs() <= DEPTH_EDGE_BAND * z).map(|s| s.1).sum();
            if agreeing < 0.5 * total {
                *skipped.entry("depth_edge").or_default() += 1;
                continue;
            }
            ratios[g].push(z_tri / z);
        }
    }
    let all: Vec<f64> = ratios.iter().flatten().cloned().collect();
    let overall = (!all.is_empty()).then(|| robust(&all));
    let mut out = json!({
        "method": "triangulated_depth_over_confidence_weighted_median_sensor_depth",
        "search_radius_px": DEPTH_SEARCH_RADIUS_PX, "depth_edge_band": DEPTH_EDGE_BAND,
        "tolerance": DEPTH_SCALE_TOLERANCE, "minimum_comparisons": DEPTH_MIN_COMPARISONS,
        "minimum_frame_comparisons": DEPTH_MIN_FRAME_COMPARISONS,
        "frames_with_depth": grids.len(), "comparisons": all.len(), "skipped": skipped,
    });
    let mut disagrees = false;
    let (verdict, reason) = match overall {
        None => ("not_checked", "too_few_depth_comparisons"),
        Some(_) if all.len() < DEPTH_MIN_COMPARISONS => ("not_checked", "too_few_depth_comparisons"),
        Some((_, _, se)) if 3.0 * se > DEPTH_MAX_VERIFIABLE_BOUND => ("not_checked", "depth_spread_too_wide_for_scale_check"),
        Some((m, _, se)) => {
            disagrees = (m - 1.0).abs() > 3.0 * se + DEPTH_SCALE_TOLERANCE;
            if disagrees { ("inconsistent", "ar_scale_disagrees_with_depth") } else { ("consistent", "ar_scale_matches_depth") }
        }
    };
    let judged = matches!(verdict, "consistent" | "inconsistent");
    out["verdict"] = verdict.into();
    out["reason"] = reason.into();
    match overall {
        Some((m, sigma, se)) => {
            out["depth_scale_ratio"] = m.into();
            out["ratio_sigma"] = sigma.into();
            out["ratio_bound_3se"] = (3.0 * se).into();
        }
        None => {
            out["depth_scale_ratio"] = Value::Null;
            out["ratio_sigma"] = Value::Null;
            out["ratio_bound_3se"] = Value::Null;
        }
    }
    // The comparison checks the AR scale only to within this relative bound.
    out["checked_within"] = match overall {
        Some((_, _, se)) if judged => (3.0 * se + DEPTH_SCALE_TOLERANCE).into(),
        _ => Value::Null,
    };
    let mut outlier_ids = Vec::new();
    let per_frame: Vec<Value> = frame_ids.iter().zip(&ratios).map(|(&(id, n_samples, pose), r)| {
        let mut e = json!({"frame_id": id, "samples": n_samples, "comparisons": r.len()});
        if pose.is_none() {
            e["verdict"] = "not_checked".into();
            e["reason"] = "tracking_unavailable".into();
            return e;
        }
        if r.is_empty() {
            e["verdict"] = "not_checked".into();
            e["reason"] = "too_few_depth_comparisons".into();
            return e;
        }
        let (m, sigma, se) = robust(r);
        e["depth_scale_ratio"] = m.into();
        e["ratio_sigma"] = sigma.into();
        e["ratio_bound_3se"] = (3.0 * se).into();
        let (v, why) = match overall {
            _ if r.len() < DEPTH_MIN_FRAME_COMPARISONS => ("not_checked", "too_few_depth_comparisons"),
            Some((all_m, ..)) if all.len() >= DEPTH_MIN_COMPARISONS => {
                if (m - all_m).abs() > 3.0 * se + DEPTH_SCALE_TOLERANCE {
                    outlier_ids.push(id);
                    ("outlier", "frame_depth_ratio_differs_from_overall")
                } else {
                    ("consistent", "frame_depth_ratio_matches_overall")
                }
            }
            _ => ("not_checked", "too_few_depth_comparisons"),
        };
        e["verdict"] = v.into();
        e["reason"] = why.into();
        e
    }).collect();
    out["outlier_frame_ids"] = json!(outlier_ids);
    out["per_frame"] = per_frame.into();
    Depth { report: out, disagrees, outliers: !outlier_ids.is_empty() }
}

fn inside_polygon(p: Vector2<f64>, poly: &[Vector2<f64>]) -> bool {
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[j]);
        if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// A validated plane with an orthonormal in-plane basis.
struct Frame2 {
    center: Vector3<f64>,
    normal: Vector3<f64>,
    a: Vector3<f64>,
    b: Vector3<f64>,
    polygon: Option<Vec<Vector2<f64>>>,
}

impl Frame2 {
    fn new(p: &Plane) -> Self {
        let normal = Vector3::from(p.normal_world).normalize();
        let raw = Vector3::from(p.axis_world);
        let a = (raw - normal * raw.dot(&normal)).normalize();
        let b = normal.cross(&a);
        let center = Vector3::from(p.center_world);
        let polygon = p.boundary_world.as_ref().map(|vs| vs.iter().map(|v| {
            let d = Vector3::from(*v) - center;
            Vector2::new(d.dot(&a), d.dot(&b))
        }).collect());
        Frame2 { center, normal, a, b, polygon }
    }
}

/// Approximate 1-sigma position uncertainty of a triangulated point along
/// its viewing direction: range * image noise / (focal * parallax).
fn point_sigma(p: &PointView, frames: &HashMap<i64, &FrameView>) -> Option<f64> {
    let mut ranges = Vec::new();
    let mut focal: f64 = 0.0;
    for (fid, _) in p.observations {
        let f = frames.get(fid)?;
        let pose = f.pose?;
        ranges.push((p.xyz - pose.center()).norm());
        focal = focal.max(f.intrinsics.fx.max(f.intrinsics.fy));
    }
    let parallax = p.max_parallax_deg.to_radians();
    if ranges.is_empty() || !(parallax > 0.0) || !(focal > 0.0) {
        return None;
    }
    let s = median(&mut ranges) * p.reprojection_rmse_px.max(POINT_SIGMA_MIN_PX) / (focal * parallax);
    s.is_finite().then_some(s)
}

/// Run every check whose input is present. Call only when `SensorInputs` is
/// not empty; `planes` is `None` when the request carried no `planes` field.
pub fn analyze(frames: &[FrameView], points: &[PointView], planes: Option<&[Plane]>) -> Analysis {
    let mut report = Map::new();
    let mut fields = vec![Map::new(); points.len()];
    let mut flags: Vec<&str> = Vec::new();
    let by_id: HashMap<i64, &FrameView> = frames.iter().map(|f| (f.frame_id, f)).collect();

    let has_gravity = frames.iter().any(|f| f.sensors.is_some_and(|s| s.gravity_camera.is_some()));
    if has_gravity {
        let mut g = gravity(frames);
        if g.inconsistent { flags.push("gravity_inconsistent_with_poses") }
        if let (Some(up), false) = (g.up, points.is_empty()) {
            let floor = planes.unwrap_or(&[]).iter().filter(|p| p.classification == PlaneClass::Floor)
                .fold(None::<&Plane>, |best, p| match best {
                    Some(b) if b.extent_m[0] * b.extent_m[1] >= p.extent_m[0] * p.extent_m[1] => Some(b),
                    _ => Some(p),
                });
            match floor {
                Some(f) => {
                    let c = Vector3::from(f.center_world);
                    let n = Vector3::from(f.normal_world).normalize();
                    let tilt = n.dot(&up).abs().min(1.0).acos().to_degrees();
                    if tilt > FLOOR_LEVEL_TOLERANCE_DEG { flags.push("floor_plane_not_level_with_gravity") }
                    for (k, p) in points.iter().enumerate() {
                        fields[k].insert("height_above_floor_m".into(), (p.xyz - c).dot(&up).into());
                    }
                    g.report["height_reference"] = "floor_plane".into();
                    g.report["floor_plane_id"] = f.id.clone().into();
                    g.report["floor_tilt_from_gravity_deg"] = tilt.into();
                    g.report["floor_level_tolerance_deg"] = FLOOR_LEVEL_TOLERANCE_DEG.into();
                }
                None => {
                    let lowest = points.iter().map(|p| p.xyz.dot(&up)).fold(f64::INFINITY, f64::min);
                    for (k, p) in points.iter().enumerate() {
                        fields[k].insert("height_relative_to_lowest_point_m".into(), (p.xyz.dot(&up) - lowest).into());
                    }
                    g.report["height_reference"] = "lowest_released_point".into();
                }
            }
        } else {
            g.report["height_reference"] = Value::Null;
        }
        report.insert("gravity".into(), g.report);
    }

    if frames.iter().any(|f| f.sensors.is_some_and(|s| s.depth_samples.is_some())) {
        let d = depth(frames, points);
        if d.disagrees { flags.push("ar_scale_disagrees_with_depth") }
        if d.outliers { flags.push("depth_frame_outliers") }
        report.insert("depth".into(), d.report);
    }

    if let Some(planes) = planes {
        let geo: Vec<Frame2> = planes.iter().map(Frame2::new).collect();
        let mut per_plane = vec![0usize; planes.len()];
        let mut counts: BTreeMap<&str, usize> = PlaneClass::ALL.iter().map(|c| (c.as_str(), 0)).collect();
        let mut unclassified = 0usize;
        for (k, p) in points.iter().enumerate() {
            let tolerance = point_sigma(p, &by_id).map_or(SURFACE_MIN_TOLERANCE_M,
                |s| (SURFACE_SIGMA_MULTIPLIER * s).max(SURFACE_MIN_TOLERANCE_M));
            let mut best: Option<(usize, f64)> = None;
            for (i, g) in geo.iter().enumerate() {
                let d = p.xyz - g.center;
                let dist = d.dot(&g.normal);
                if dist.abs() > tolerance { continue }
                let s = Vector2::new(d.dot(&g.a), d.dot(&g.b));
                let inside = match &g.polygon {
                    Some(poly) => inside_polygon(s, poly),
                    None => s.x.abs() <= 0.5 * planes[i].extent_m[0] && s.y.abs() <= 0.5 * planes[i].extent_m[1],
                };
                if inside && best.is_none_or(|(_, bd)| dist.abs() < bd.abs()) {
                    best = Some((i, dist));
                }
            }
            match best {
                Some((i, dist)) => {
                    per_plane[i] += 1;
                    *counts.get_mut(planes[i].classification.as_str()).unwrap() += 1;
                    fields[k].insert("surface".into(), json!({"plane_id": planes[i].id,
                        "classification": planes[i].classification, "signed_distance_m": dist,
                        "tolerance_m": tolerance}));
                }
                None => unclassified += 1,
            }
        }
        report.insert("planes".into(), json!({
            "method": "point_to_plane_distance_within_boundary",
            "minimum_tolerance_m": SURFACE_MIN_TOLERANCE_M, "sigma_multiplier": SURFACE_SIGMA_MULTIPLIER,
            "point_sigma_model": "median_range_times_max_rmse_or_0.5px_over_focal_times_parallax",
            "plane_count": planes.len(),
            "planes": planes.iter().zip(&per_plane).map(|(p, n)| json!({
                "id": p.id, "classification": p.classification, "points": n})).collect::<Vec<_>>(),
            "classification_counts": counts, "unclassified_points": unclassified,
        }));
    }

    report.insert("flags".into(), json!(flags));
    report.insert("affects_measurement_eligibility".into(), false.into());
    report.insert("note".into(), "Sensor cross-checks are reported for review only. They never move, rotate or rescale points and do not establish accuracy.".into());
    Analysis { report: Value::Object(report), point_fields: fields }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn intr() -> Intrinsics {
        Intrinsics { fx: 600.0, fy: 600.0, cx: 320.0, cy: 240.0, width: 640, height: 480, distortion: vec![] }
    }

    /// World: y down (gravity +y), floor at y = 1.0, wall at z = 4.0.
    /// Cameras at height 0 move sideways along x, pitched 20 degrees down.
    fn poses() -> Vec<Pose> {
        let pitch = 20f64.to_radians();
        (0..6).map(|i| {
            let x = -0.5 + 0.2 * i as f64;
            let yaw = (-6.0 + 2.4 * i as f64).to_radians();
            let ry = nalgebra::Rotation3::from_axis_angle(&Vector3::y_axis(), yaw);
            // Positive rotation about camera x turns +z (forward) towards +y (down).
            let rx = nalgebra::Rotation3::from_axis_angle(&Vector3::x_axis(), -pitch);
            let r = (ry * rx).into_inner();
            let mut rows = [[0.0; 4]; 4];
            for a in 0..3 { for b in 0..3 { rows[a][b] = r[(a, b)] } }
            rows[0][3] = x;
            rows[3][3] = 1.0;
            Pose::from_rows(&rows).unwrap()
        }).collect()
    }

    fn project(k: &Intrinsics, pose: &Pose, x: &Vector3<f64>) -> Option<(Vector2<f64>, f64)> {
        let c = pose.rotation().transpose() * (x - pose.center());
        let px = k.project_normalized(Vector2::new(c.x / c.z, c.y / c.z));
        (c.z > 0.1 && px.x >= 0.0 && px.y >= 0.0 && px.x < k.width as f64 - 1.0 && px.y < k.height as f64 - 1.0)
            .then_some((px, c.z))
    }

    struct Scene {
        k: Intrinsics,
        poses: Vec<Pose>,
        points: Vec<Vector3<f64>>,
        obs: Vec<Vec<(i64, Vector2<f64>)>>,
    }

    fn scene() -> Scene {
        let k = intr();
        let poses = poses();
        let mut points = Vec::new();
        for i in 0..8 { for j in 0..6 {
            points.push(Vector3::new(-0.7 + 0.2 * i as f64, 1.0, 2.0 + 0.25 * j as f64)); // floor
        } }
        for i in 0..8 { for j in 0..4 {
            points.push(Vector3::new(-0.7 + 0.2 * i as f64, 0.0 + 0.2 * j as f64, 4.0)); // wall
        } }
        points.push(Vector3::new(0.1, 0.5, 2.5)); // floating: far from both planes
        points.push(Vector3::new(0.3, 0.2, 3.0));
        let obs = points.iter().map(|x| poses.iter().enumerate()
            .filter_map(|(f, p)| project(&k, p, x).map(|(px, _)| (f as i64, px))).collect()).collect();
        Scene { k, poses, points, obs }
    }

    fn views<'a>(s: &'a Scene, sensors: &'a [FrameSensors]) -> (Vec<FrameView<'a>>, Vec<PointView<'a>>) {
        let frames = s.poses.iter().enumerate().map(|(i, p)| FrameView {
            frame_id: i as i64, intrinsics: &s.k, pose: Some(p), sensors: sensors.get(i) }).collect();
        let points = s.points.iter().zip(&s.obs).map(|(x, o)| PointView {
            xyz: *x, observations: o, reprojection_rmse_px: 0.2, max_parallax_deg: 8.0 }).collect();
        (frames, points)
    }

    fn gravity_for(pose: &Pose) -> [f64; 3] {
        let g = pose.rotation().transpose() * Vector3::new(0.0, 1.0, 0.0);
        [g.x, g.y, g.z]
    }

    #[test]
    fn gravity_consistent_and_corrupted_frame_flagged() {
        let s = scene();
        let mut sensors: Vec<FrameSensors> = s.poses.iter().map(|p| FrameSensors {
            gravity_camera: Some(gravity_for(p)), depth_samples: None }).collect();
        let (f, p) = views(&s, &sensors);
        let a = analyze(&f, &p, None);
        let g = &a.report["gravity"];
        assert_eq!(g["verdict"], "consistent", "{g}");
        assert!(g["spread_deg"].as_f64().unwrap() < 1e-6);
        let up = &g["up_world"];
        assert!((up[1].as_f64().unwrap() + 1.0).abs() < 1e-9, "{up}");
        assert_eq!(a.report["flags"], json!([]));
        // Relative heights: floor points are lowest (height 0), wall points above.
        assert!(a.point_fields[0]["height_relative_to_lowest_point_m"].as_f64().unwrap().abs() < 1e-9);
        assert!((a.point_fields[48]["height_relative_to_lowest_point_m"].as_f64().unwrap() - 1.0).abs() < 1e-9);

        // Rotate frame 3's gravity by 5 degrees about its camera x (gravity
        // lies in the camera y-z plane here, so the direction moves 5 degrees).
        let g3 = Vector3::from(gravity_for(&s.poses[3]));
        let r = nalgebra::Rotation3::from_axis_angle(&Vector3::x_axis(), 5f64.to_radians());
        let bad = r * g3;
        sensors[3].gravity_camera = Some([bad.x, bad.y, bad.z]);
        let (f, p) = views(&s, &sensors);
        let a = analyze(&f, &p, None);
        let g = &a.report["gravity"];
        assert_eq!(g["verdict"], "inconsistent", "{g}");
        assert_eq!(g["inconsistent_frame_ids"], json!([3]));
        assert!((g["spread_deg"].as_f64().unwrap() - 5.0).abs() < 0.01, "{g}");
        assert_eq!(a.report["flags"], json!(["gravity_inconsistent_with_poses"]));
    }

    /// Depth samples on a 12 px grid generated from the true geometry
    /// (floor y=1, wall z=4, background at 6 m), times `scale`.
    fn depth_for(s: &Scene, pose: &Pose, scale: f64) -> Vec<DepthSample> {
        let mut out = Vec::new();
        let r = pose.rotation();
        let c = pose.center();
        let (mut v, step) = (6.0, 12.0);
        while v < s.k.height as f64 {
            let mut u = 6.0;
            while u < s.k.width as f64 {
                // [i, i+1] convention -> core pixel centre convention.
                let ray_c = Vector3::new((u - 0.5 - s.k.cx) / s.k.fx, (v - 0.5 - s.k.cy) / s.k.fy, 1.0);
                let ray_w = r * ray_c;
                let mut t = f64::INFINITY;
                if ray_w.y > 1e-9 { t = t.min((1.0 - c.y) / ray_w.y) }
                if ray_w.z > 1e-9 { t = t.min((4.0 - c.z) / ray_w.z) }
                let z = t.min(6.0); // ray_c.z == 1, so t is camera Z
                out.push(DepthSample { u, v, depth_m: z * scale, confidence: 1.0 });
                u += step;
            }
            v += step;
        }
        assert!(out.len() <= MAX_DEPTH_SAMPLES_PER_FRAME);
        out
    }

    #[test]
    fn depth_ratio_near_one_and_scaled_depth_flagged() {
        let s = scene();
        let run = |scale: f64| {
            let sensors: Vec<FrameSensors> = s.poses.iter().map(|p| FrameSensors {
                gravity_camera: None, depth_samples: Some(depth_for(&s, p, scale)) }).collect();
            let (f, p) = views(&s, &sensors);
            analyze(&f, &p, None).report
        };
        let ok = run(1.0);
        let d = &ok["depth"];
        assert_eq!(d["verdict"], "consistent", "{d}");
        assert!((d["depth_scale_ratio"].as_f64().unwrap() - 1.0).abs() < 0.01, "{d}");
        assert!(d["comparisons"].as_u64().unwrap() >= DEPTH_MIN_COMPARISONS as u64);
        assert_eq!(ok["flags"], json!([]));
        let bad = run(1.1);
        let d = &bad["depth"];
        assert_eq!(d["verdict"], "inconsistent", "{d}");
        assert!((d["depth_scale_ratio"].as_f64().unwrap() - 1.0 / 1.1).abs() < 0.01, "{d}");
        assert_eq!(bad["flags"], json!(["ar_scale_disagrees_with_depth"]));
    }

    #[test]
    fn one_frame_with_bad_depth_is_an_outlier() {
        let s = scene();
        let sensors: Vec<FrameSensors> = s.poses.iter().enumerate().map(|(i, p)| FrameSensors {
            gravity_camera: None, depth_samples: Some(depth_for(&s, p, if i == 2 { 1.2 } else { 1.0 })) }).collect();
        let (f, p) = views(&s, &sensors);
        let r = analyze(&f, &p, None).report;
        assert_eq!(r["depth"]["outlier_frame_ids"], json!([2]), "{}", r["depth"]);
        assert_eq!(r["depth"]["verdict"], "consistent");
    }

    #[test]
    fn too_few_depth_samples_is_not_checked() {
        let s = scene();
        let sensors = vec![FrameSensors { gravity_camera: None,
            depth_samples: Some(vec![DepthSample { u: 1.0, v: 1.0, depth_m: 2.0, confidence: 1.0 }]) }];
        let (f, p) = views(&s, &sensors);
        let r = analyze(&f, &p, None).report;
        assert_eq!(r["depth"]["verdict"], "not_checked");
        assert_eq!(r["depth"]["reason"], "too_few_depth_comparisons");
        assert_eq!(r["depth"]["checked_within"], Value::Null);
    }

    fn floor_and_wall() -> Vec<Plane> {
        vec![
            Plane { id: "floor-1".into(), classification: PlaneClass::Floor, center_world: [0.0, 1.0, 2.6],
                    normal_world: [0.0, -1.0, 0.0], extent_m: [2.0, 1.6], axis_world: [1.0, 0.0, 0.0], boundary_world: None },
            Plane { id: "wall-1".into(), classification: PlaneClass::Wall, center_world: [0.0, 0.3, 4.0],
                    normal_world: [0.0, 0.0, -1.0], extent_m: [2.0, 1.0], axis_world: [1.0, 0.0, 0.0],
                    boundary_world: Some(vec![[-1.0, -0.2, 4.0], [1.0, -0.2, 4.0], [1.0, 0.8, 4.0], [-1.0, 0.8, 4.0]]) },
        ]
    }

    #[test]
    fn planes_classify_points_and_leave_far_points_alone() {
        let s = scene();
        let planes = floor_and_wall();
        let sensors = vec![FrameSensors::default(); s.poses.len()];
        let (f, p) = views(&s, &sensors);
        let a = analyze(&f, &p, Some(&planes));
        for k in 0..48 {
            assert_eq!(a.point_fields[k]["surface"]["plane_id"], "floor-1", "point {k}");
            assert!(a.point_fields[k]["surface"]["signed_distance_m"].as_f64().unwrap().abs() < 1e-9);
        }
        for k in 48..80 {
            assert_eq!(a.point_fields[k]["surface"]["classification"], "wall", "point {k}");
        }
        assert!(a.point_fields[80].get("surface").is_none());
        assert!(a.point_fields[81].get("surface").is_none());
        let pl = &a.report["planes"];
        assert_eq!(pl["classification_counts"]["floor"], 48);
        assert_eq!(pl["classification_counts"]["wall"], 32);
        assert_eq!(pl["classification_counts"]["table"], 0);
        assert_eq!(pl["unclassified_points"], 2);
        // Points are never moved: no coordinates appear in the extra fields.
        assert!(a.point_fields.iter().all(|m| !m.contains_key("point_world_m")));
        // A point just outside the floor rectangle is not classified.
        let outside = [Vector3::new(1.05, 1.0, 2.6)];
        let obs = vec![(0i64, Vector2::new(1.0, 1.0))];
        let pv = [PointView { xyz: outside[0], observations: &obs, reprojection_rmse_px: 0.2, max_parallax_deg: 8.0 }];
        let a = analyze(&f, &pv, Some(&planes));
        assert!(a.point_fields[0].get("surface").is_none());
    }

    #[test]
    fn heights_above_floor_with_gravity_and_floor_plane() {
        let s = scene();
        let planes = floor_and_wall();
        let sensors: Vec<FrameSensors> = s.poses.iter().map(|p| FrameSensors {
            gravity_camera: Some(gravity_for(p)), depth_samples: None }).collect();
        let (f, p) = views(&s, &sensors);
        let a = analyze(&f, &p, Some(&planes));
        assert_eq!(a.report["gravity"]["height_reference"], "floor_plane");
        assert_eq!(a.report["gravity"]["floor_plane_id"], "floor-1");
        assert!(a.point_fields[0]["height_above_floor_m"].as_f64().unwrap().abs() < 1e-9);
        // Floating point at y = 0.5 is 0.5 m above the floor (y down).
        assert!((a.point_fields[80]["height_above_floor_m"].as_f64().unwrap() - 0.5).abs() < 1e-9);
        assert_eq!(a.report["flags"], json!([]));
    }

    fn plane_json() -> Value {
        json!({"id": "p", "classification": "floor", "center_world": [0, 1, 2], "normal_world": [0, -1, 0],
               "extent_m": [1, 1], "axis_world": [1, 0, 0]})
    }

    #[test]
    fn plane_validation() {
        let parse = |v: Value| serde_json::from_value::<Vec<Plane>>(v).map_err(|e| e.to_string())
            .and_then(|p| validate_planes(&p));
        assert!(parse(json!([plane_json()])).is_ok());
        let mut extra = plane_json();
        extra["colour"] = "red".into();
        assert!(parse(json!([extra])).unwrap_err().contains("unknown field"));
        let mut b = plane_json();
        b["classification"] = "door".into();
        assert!(parse(json!([b])).is_err());
        let mut b = plane_json();
        b["id"] = "q".into();
        assert!(parse(json!([plane_json(), plane_json()])).unwrap_err().contains("duplicate"));
        assert!(parse(json!([plane_json(), b])).is_ok());
        let many: Vec<Value> = (0..=MAX_PLANES).map(|i| { let mut p = plane_json(); p["id"] = format!("p{i}").into(); p }).collect();
        assert!(parse(Value::Array(many.clone())).unwrap_err().contains("at most 64"));
        assert!(parse(Value::Array(many[..MAX_PLANES].to_vec())).is_ok());
        let mut b = plane_json();
        b["id"] = "x".repeat(65).into();
        assert!(parse(json!([b])).is_err());
        for (field, value) in [("normal_world", json!([0, -1.2, 0])), ("axis_world", json!([0, 1, 0])),
                               ("axis_world", json!([0.9, 0.0, 0.0])), ("extent_m", json!([0, 1])),
                               ("extent_m", json!([50.5, 1])), ("extent_m", json!([1, 1, 1]))] {
            let mut b = plane_json();
            b[field] = value.clone();
            assert!(parse(json!([b])).is_err(), "{field} {value}");
        }
        let mut b = plane_json();
        b["boundary_world"] = json!([[0, 1, 2], [1, 1, 2], [1, 1, 3]]);
        assert!(parse(json!([b])).is_ok());
        b["boundary_world"] = json!([[0, 1, 2], [1, 1.1, 2], [1, 1, 3]]);
        assert!(parse(json!([b])).unwrap_err().contains("within 0.02 m"));
        b["boundary_world"] = Value::Array((0..65).map(|i| json!([i as f64 * 0.01, 1, 2])).collect());
        assert!(parse(json!([b])).is_err());
    }

    #[test]
    fn frame_sensor_validation() {
        let k = intr();
        let ok = |g: Option<[f64; 3]>, d: Option<Vec<DepthSample>>| validate_frame(
            &FrameSensors { gravity_camera: g, depth_samples: d }, &k, "frame 0");
        assert!(ok(Some([0.0, 1.0, 0.0]), None).is_ok());
        assert!(ok(Some([0.0, 1.04, 0.0]), None).is_ok());
        assert!(ok(Some([0.0, 1.06, 0.0]), None).unwrap_err().contains("unit vector"));
        assert!(ok(Some([0.0, 0.94, 0.0]), None).is_err());
        assert!(ok(Some([f64::NAN, 1.0, 0.0]), None).is_err());
        let s = |u, v, d, c| DepthSample { u, v, depth_m: d, confidence: c };
        assert!(ok(None, Some(vec![s(0.0, 0.0, 1.0, 0.5), s(640.0, 480.0, 1.0, 1.0)])).is_ok());
        assert!(ok(None, Some(vec![s(640.5, 10.0, 1.0, 1.0)])).unwrap_err().contains("outside"));
        assert!(ok(None, Some(vec![s(10.0, -0.1, 1.0, 1.0)])).unwrap_err().contains("outside"));
        assert!(ok(None, Some(vec![s(10.0, 10.0, 0.04, 1.0)])).is_err());
        assert!(ok(None, Some(vec![s(10.0, 10.0, 20.1, 1.0)])).is_err());
        assert!(ok(None, Some(vec![s(10.0, 10.0, 1.0, 1.1)])).is_err());
        assert!(ok(None, Some(vec![s(10.0, 10.0, 1.0, -0.1)])).is_err());
        // 640x480 raster: a 64x64 grid at 10 px x 7.5 px spacing spreads 4096 samples out.
        let grid = |n: usize| (0..n).map(|i| s((i % 64) as f64 * 10.0 + 0.5, (i / 64 % 64) as f64 * 7.5 + 0.5, 1.0, 1.0)).collect::<Vec<_>>();
        assert!(ok(None, Some(grid(MAX_DEPTH_SAMPLES_PER_FRAME))).is_ok());
        assert!(ok(None, Some(vec![s(1.0, 1.0, 1.0, 1.0); MAX_DEPTH_SAMPLES_PER_CELL + 1])).unwrap_err().contains("too dense"));
        assert!(ok(None, Some(vec![s(1.0, 1.0, 1.0, 1.0); MAX_DEPTH_SAMPLES_PER_FRAME + 1])).unwrap_err().contains("4096"));
        let unknown = serde_json::from_value::<DepthSample>(json!({"u": 1, "v": 1, "depth_m": 1, "confidence": 1, "x": 0}));
        assert!(unknown.is_err());
    }
}
