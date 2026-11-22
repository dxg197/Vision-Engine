//! Optional AR scale check against a printed marker of known size.
//!
//! The phone's AR session supplies metric poses. If its scale is wrong, every
//! measurement is wrong by the same factor and the images cannot reveal it.
//! When the capture includes a known marker, triangulate its four corners
//! with the (refined) AR poses and compare the measured size with the
//! printed size. The check never rescales anything: disagreement makes the
//! capture ineligible for measurement and asks for a rescan.
//!
//! Precision is limited by the AR poses, not the marker: refinement makes the
//! poses mutually consistent but their common scale stays where the AR prior
//! puts it, with uncertainty about sigma_center / sqrt(sum |C_i - C_mean|^2).
//! The check therefore reports the bound it can verify (3 sigma, at least
//! `SCALE_TOLERANCE`) and only flags disagreements beyond that bound.

use nalgebra::{Vector2, Vector3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::geometry::{triangulate_track, Intrinsics, Observation, Pose};

use crate::marker::Detection;
use crate::refine::PosePrior;

/// Relative disagreement between AR and marker scale that blocks measurement.
pub const SCALE_TOLERANCE: f64 = 0.02;
/// Largest spread of the corner distances (relative) for a usable marker solve.
pub const MAX_SHAPE_SPREAD: f64 = 0.03;
pub const MIN_MARKER_EDGE_PX: f64 = 20.0;
/// Above this verifiable bound (3 sigma) the sweep is too short to check scale.
pub const MAX_VERIFIABLE_BOUND: f64 = 0.10;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub dictionary: String,
    pub marker_id: u16,
    pub side_length_m: f64,
}

impl Reference {
    pub fn validate(&self) -> Result<(), String> {
        if self.dictionary != "DICT_4X4_50" {
            return Err("only DICT_4X4_50 reference markers are supported".into());
        }
        if self.marker_id >= 50 {
            return Err("reference marker_id must be from 0 to 49".into());
        }
        if !(self.side_length_m.is_finite() && (0.02..=2.0).contains(&self.side_length_m)) {
            return Err("reference side_length_m must be from 0.02 to 2 metres".into());
        }
        Ok(())
    }
}

pub struct View<'a> {
    pub frame_id: i64,
    pub intrinsics: &'a Intrinsics,
    pub pose: Option<&'a Pose>,
    pub detections: &'a [Detection],
}

fn edge_min(c: &[[f64; 2]; 4]) -> f64 {
    (0..4).map(|i| (c[i][0] - c[(i + 1) % 4][0]).hypot(c[i][1] - c[(i + 1) % 4][1])).fold(f64::MAX, f64::min)
}

/// One view's corners of the reference, ordered consistently across views.
type CornerView<'a> = (i64, &'a Intrinsics, &'a Pose, [[f64; 2]; 4]);

/// Returns the `scale_check` report object. `verdict` is one of
/// `consistent`, `inconsistent` (blocks measurement), or `not_checked`.
pub fn check(views: &[View], reference: &Reference, min_parallax_deg: f64) -> Value {
    let base = |verdict: &str, reason: &str| json!({
        "method": "triangulated_reference_marker", "verdict": verdict, "reason": reason,
        "reference": reference, "tolerance": SCALE_TOLERANCE,
    });
    let mut used: Vec<CornerView> = Vec::new();
    let (mut duplicated, mut too_small) = (0usize, 0usize);
    for v in views {
        let matches: Vec<&Detection> = v.detections.iter().filter(|d| d.id == reference.marker_id).collect();
        match (matches.len(), v.pose) {
            (1, Some(pose)) if edge_min(&matches[0].corners) >= MIN_MARKER_EDGE_PX => used.push((v.frame_id, v.intrinsics, pose, matches[0].corners)),
            (1, Some(_)) => too_small += 1,
            (n, _) if n > 1 => duplicated += 1,
            _ => {}
        }
    }
    if used.len() < 2 {
        let mut out = base("not_checked", if duplicated > 0 && used.is_empty() { "duplicate_reference_id" }
                                          else if too_small > 0 { "reference_too_small" }
                                          else { "reference_seen_in_fewer_than_two_tracked_views" });
        out["views"] = used.len().into();
        return out;
    }
    let side = reference.side_length_m;
    // Four sides plus both diagonals over sqrt(2): six estimates of the side.
    let shape = |p: &[Vector3<f64>]| -> (f64, f64) {
        let estimates: Vec<f64> = (0..4).map(|i| (p[i] - p[(i + 1) % 4]).norm())
            .chain([(p[0] - p[2]).norm() / 2f64.sqrt(), (p[1] - p[3]).norm() / 2f64.sqrt()]).collect();
        let mean = estimates.iter().sum::<f64>() / 6.0;
        (mean, estimates.iter().map(|e| (e / mean - 1.0).abs()).fold(0.0, f64::max))
    };
    solve_and_judge(&base, &used, min_parallax_deg, shape, |m| m / side, "measured_side_m", false)
}

/// A rectangular reference of known size (a sheet of paper, later cards and bills).
/// `width_m` is the short side, matching corner edge 1 to 2 of a detection.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SheetReference {
    pub reference: String,
    pub width_m: f64,
    pub height_m: f64,
}

pub struct SheetView<'a> {
    pub frame_id: i64,
    pub intrinsics: &'a Intrinsics,
    pub pose: Option<&'a Pose>,
    /// Detected corners in the detector's convention (pixel i covers [i, i+1]), or
    /// None when not found. Converted here to the core's integer pixel centres.
    pub corners: Option<[[f64; 2]; 4]>,
}

fn rotated(c: &[[f64; 2]; 4], k: usize) -> [[f64; 2]; 4] { std::array::from_fn(|i| c[(i + k) % 4]) }

fn project(k: &Intrinsics, pose: &Pose, p: &Vector3<f64>) -> Option<Vector2<f64>> {
    let c = pose.rotation().transpose() * (p - pose.center());
    (c.z > 1e-6).then(|| k.project_normalized(Vector2::new(c.x / c.z, c.y / c.z)))
}

/// The same check against a detected sheet. A detector orders each view's corners
/// from that image alone (its "short" edge is short in the image, which an oblique
/// view can swap), so the starting corner can differ between views: align every view
/// to the first by the cyclic shift (any of the four) that best reprojects the
/// corners triangulated so far. The first view's own ordering is then fixed so edge
/// 1 to 2 is the metric short side.
pub fn check_sheet(views: &[SheetView], reference: &SheetReference, min_parallax_deg: f64) -> Value {
    let base = |verdict: &str, reason: &str| json!({
        "method": "triangulated_reference_sheet", "verdict": verdict, "reason": reason,
        "reference": reference, "tolerance": SCALE_TOLERANCE,
    });
    let mut raw: Vec<CornerView> = views.iter().filter_map(|v| match (v.pose, v.corners) {
        (Some(pose), Some(c)) if edge_min(&c) >= MIN_MARKER_EDGE_PX => Some((v.frame_id, v.intrinsics, pose, c.map(|[x, y]| [x - 0.5, y - 0.5]))),
        _ => None,
    }).collect();
    if raw.len() < 2 {
        let mut out = base("not_checked", "reference_seen_in_fewer_than_two_tracked_views");
        out["views"] = raw.len().into();
        return out;
    }
    // Align: pick the pair (first view, best other view) and shift with the lowest
    // reprojection error, then align the rest against those corners.
    let tri = |set: &[CornerView]| -> Option<Vec<Vector3<f64>>> {
        (0..4).map(|k| {
            let obs: Vec<Observation> = set.iter().map(|(id, intr, pose, c)| Observation {
                frame_id: *id, pixel: Vector2::new(c[k][0], c[k][1]), intrinsics: intr, pose }).collect();
            triangulate_track(&obs, min_parallax_deg, 4.0, 2, 40.0).ok().map(|t| t.point)
        }).collect()
    };
    let error = |pts: &[Vector3<f64>], v: &CornerView, shift: usize| -> f64 {
        let c = rotated(&v.3, shift);
        (0..4).map(|k| project(v.1, v.2, &pts[k]).map_or(f64::INFINITY, |q| (q - Vector2::new(c[k][0], c[k][1])).norm())).sum()
    };
    let mut best: Option<(f64, usize, usize, Vec<Vector3<f64>>)> = None;
    for j in 1..raw.len() {
        for shift in 0..4 {
            let mut other = raw[j];
            other.3 = rotated(&other.3, shift);
            if let Some(pts) = tri(&[raw[0], other]) {
                let e = error(&pts, &raw[0], 0) + error(&pts, &other, 0);
                if best.as_ref().map_or(true, |b| e < b.0) { best = Some((e, j, shift, pts)); }
            }
        }
    }
    let Some((_, _, _, seed)) = best else {
        let mut out = base("not_checked", "reference_corner_not_triangulated");
        out["views"] = raw.len().into();
        return out;
    };
    for v in raw.iter_mut().skip(1) {
        let shift = (0..4).min_by(|&a, &b| error(&seed, v, a).total_cmp(&error(&seed, v, b))).unwrap_or(0);
        v.3 = rotated(&v.3, shift);
    }
    // If the seed's edge 1-2 is the metric long side, rotate every view by one.
    let side = |a: usize, b: usize| (seed[a] - seed[b]).norm();
    if side(0, 1) + side(2, 3) > side(1, 2) + side(3, 0) {
        for v in raw.iter_mut() { v.3 = rotated(&v.3, 1); }
    }
    let (w, h) = (reference.width_m, reference.height_m);
    let diagonal = w.hypot(h);
    // Each side and both diagonals over their true lengths: six estimates of the scale ratio.
    let shape = move |p: &[Vector3<f64>]| -> (f64, f64) {
        let truth = [w, h, w, h];
        let estimates: Vec<f64> = (0..4).map(|i| (p[i] - p[(i + 1) % 4]).norm() / truth[i])
            .chain([(p[0] - p[2]).norm() / diagonal, (p[1] - p[3]).norm() / diagonal]).collect();
        let mean = estimates.iter().sum::<f64>() / 6.0;
        (mean, estimates.iter().map(|e| (e / mean - 1.0).abs()).fold(0.0, f64::max))
    };
    let mut out = solve_and_judge(&base, &raw, min_parallax_deg, shape, |m| m, "measured_scale_ratio", true);
    if let Some(m) = out.get("measured_scale_ratio").and_then(Value::as_f64) {
        // The measured sheet in metres (AR scale), short side first.
        out["measured_width_m"] = (m * w).into();
        out["measured_height_m"] = (m * h).into();
    }
    out
}

/// Triangulate the four corners with the AR poses, estimate the scale ratio with
/// an AR-prior plus jackknife uncertainty, and judge it. `shape` returns the
/// size statistic and its relative spread from four 3D corners; `ratio_of` turns
/// the statistic into the AR-to-reference ratio. `list_views` adds the frame
/// ids of the views kept (`view_frame_ids`).
fn solve_and_judge(base: &dyn Fn(&str, &str) -> Value, used: &[CornerView], min_parallax_deg: f64,
                   shape: impl Fn(&[Vector3<f64>]) -> (f64, f64), ratio_of: impl Fn(f64) -> f64, size_key: &str,
                   list_views: bool) -> Value {
    type Solved = (f64, f64, f64, f64, Vec<i64>);
    let solve = |subset: &[&CornerView]| -> Result<Solved, &'static str> {
        let mut corners = Vec::with_capacity(4);
        for k in 0..4 {
            let obs: Vec<Observation> = subset.iter().map(|(id, intr, pose, c)| Observation {
                frame_id: *id, pixel: Vector2::new(c[k][0], c[k][1]),
                intrinsics: intr, pose }).collect();
            corners.push(triangulate_track(&obs, min_parallax_deg, 2.0, 2, 20.0).map_err(|e| e.as_str())?);
        }
        let p: Vec<_> = corners.iter().map(|t| t.point).collect();
        let (mean, spread) = shape(&p);
        // Views every corner's triangulation kept (outlier views are pruned).
        let kept: Vec<i64> = subset.iter().map(|(id, ..)| *id)
            .filter(|id| corners.iter().all(|t| t.frame_ids.contains(id))).collect();
        Ok((mean, spread, corners.iter().map(|t| t.max_parallax_deg).fold(f64::MAX, f64::min),
            corners.iter().map(|t| t.reprojection_rmse_px).fold(0.0, f64::max), kept))
    };
    let all: Vec<&CornerView> = used.iter().collect();
    let (mean, spread, parallax, rmse, kept) = match solve(&all) {
        Ok(v) => v,
        Err(e) => {
            let mut out = base("not_checked", "reference_corner_not_triangulated");
            out["corner_rejection"] = e.into();
            out["views"] = used.len().into();
            return out;
        }
    };
    let ratio = ratio_of(mean);
    // Uncertainty: the AR prior's common-scale term plus a leave-one-view-out
    // (jackknife) term for per-view detection and pose noise.
    let used: Vec<_> = used.iter().filter(|(id, ..)| kept.contains(id)).collect();
    let centres: Vec<_> = used.iter().map(|(_, _, pose, _)| pose.center()).collect();
    let centroid = centres.iter().sum::<nalgebra::Vector3<f64>>() / centres.len() as f64;
    let moment = centres.iter().map(|c| (c - centroid).norm_squared()).sum::<f64>().sqrt();
    let sigma_gauge = if moment > 0.0 { PosePrior::default().sigma_center_m / moment } else { f64::INFINITY };
    let n = used.len();
    let mut leave_out = Vec::new();
    if n >= 3 {
        for skip in 0..n {
            let subset: Vec<_> = used.iter().enumerate().filter(|(i, _)| *i != skip).map(|(_, u)| *u).collect();
            if let Ok((m, ..)) = solve(&subset) {
                leave_out.push(ratio_of(m));
            }
        }
    }
    // Without a complete jackknife the per-view noise is unknown; a bound from
    // the prior term alone could raise a false alarm, so do not judge.
    let jackknife_available = n >= 3 && leave_out.len() == n;
    let sigma_jackknife = if jackknife_available {
        let mean_lo = leave_out.iter().sum::<f64>() / n as f64;
        ((n - 1) as f64 / n as f64 * leave_out.iter().map(|r| (r - mean_lo).powi(2)).sum::<f64>()).sqrt()
    } else {
        f64::NAN
    };
    let sigma = (sigma_gauge.powi(2) + sigma_jackknife.powi(2)).sqrt();
    let bound = (3.0 * sigma).max(SCALE_TOLERANCE);
    let mut out = if spread > MAX_SHAPE_SPREAD {
        base("not_checked", "reference_shape_inconsistent")
    } else if !jackknife_available {
        base("not_checked", "too_few_marker_views_to_estimate_uncertainty")
    } else if bound > MAX_VERIFIABLE_BOUND {
        base("not_checked", "camera_sweep_too_short_for_scale_check")
    } else if (ratio - 1.0).abs() > bound {
        base("inconsistent", "ar_scale_disagrees_with_reference")
    } else {
        base("consistent", "ar_scale_matches_reference")
    };
    out["views"] = n.into();
    if list_views {
        out["view_frame_ids"] = kept.into();
    }
    out[size_key] = mean.into();
    out["ar_to_reference_ratio"] = ratio.into();
    out["ratio_sigma"] = sigma.into();
    out["ratio_sigma_ar_prior"] = sigma_gauge.into();
    out["ratio_sigma_jackknife"] = if jackknife_available { sigma_jackknife.into() } else { Value::Null };
    // The check verifies scale only to within this relative bound.
    out["verified_within"] = if jackknife_available { bound.into() } else { Value::Null };
    out["shape_spread"] = spread.into();
    out["corner_parallax_deg"] = parallax.into();
    out["corner_reprojection_rmse_px"] = rmse.into();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Matrix3, Vector3};

    fn intrinsics() -> Intrinsics {
        serde_json::from_value(json!({"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 213.0,
                                      "width": 640, "height": 426, "distortion": []})).unwrap()
    }

    /// Cameras on a sideways line looking down +z at a 0.2 m marker 2 m away.
    fn views_for(world_scale: f64) -> (Vec<Pose>, Vec<Vec<Detection>>) {
        let k = intrinsics();
        let half = 0.1;
        let marker = [Vector3::new(-half, -half, 2.0), Vector3::new(half, -half, 2.0),
                      Vector3::new(half, half, 2.0), Vector3::new(-half, half, 2.0)];
        let mut poses = Vec::new();
        let mut dets = Vec::new();
        for i in 0..9 {
            let x = -0.6 + 0.15 * i as f64;
            // AR reports camera centres scaled by world_scale (a pure scale error).
            let mut rows = [[0.0; 4]; 4];
            let r = Matrix3::<f64>::identity();
            for a in 0..3 {
                for b in 0..3 {
                    rows[a][b] = r[(a, b)];
                }
            }
            rows[0][3] = x * world_scale;
            rows[3][3] = 1.0;
            poses.push(Pose::from_rows(&rows).unwrap());
            let corners = marker.map(|m| {
                let c = m - Vector3::new(x, 0.0, 0.0);
                [k.fx * c.x / c.z + k.cx, k.fy * c.y / c.z + k.cy]
            });
            dets.push(vec![Detection { id: 0, corners, hamming: 0 }]);
        }
        (poses, dets)
    }

    fn run(world_scale: f64) -> Value {
        let k = intrinsics();
        let (poses, dets) = views_for(world_scale);
        let views: Vec<View> = poses.iter().zip(&dets).enumerate().map(|(i, (p, d))| View {
            frame_id: i as i64, intrinsics: &k, pose: Some(p), detections: d }).collect();
        let reference = Reference { dictionary: "DICT_4X4_50".into(), marker_id: 0, side_length_m: 0.2 };
        check(&views, &reference, 1.0)
    }

    #[test]
    fn correct_scale_is_consistent() {
        let out = run(1.0);
        assert_eq!(out["verdict"], "consistent", "{out}");
        assert!((out["ar_to_reference_ratio"].as_f64().unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn gross_scale_error_is_caught() {
        let out = run(1.15);
        assert_eq!(out["verdict"], "inconsistent", "{out}");
        assert!((out["ar_to_reference_ratio"].as_f64().unwrap() - 1.15).abs() < 1e-3);
    }

    #[test]
    fn error_inside_the_verifiable_bound_is_not_flagged() {
        // 9 views over 1.2 m (scaled by 1.022): sum |C - mean|^2 = 1.35 * 1.022^2,
        // so sigma = 0.01 / 1.187 and the bound is 3 sigma = 2.53%.
        let out = run(1.022);
        let bound = out["verified_within"].as_f64().unwrap();
        assert!((bound - 3.0 * 0.01 / (1.35f64.sqrt() * 1.022)).abs() < 1e-4, "{out}");
        assert_eq!(out["verdict"], "consistent", "{out}");
    }

    #[test]
    fn one_view_is_not_checked() {
        let k = intrinsics();
        let (poses, dets) = views_for(1.0);
        let views = [View { frame_id: 0, intrinsics: &k, pose: Some(&poses[0]), detections: &dets[0] }];
        let reference = Reference { dictionary: "DICT_4X4_50".into(), marker_id: 0, side_length_m: 0.2 };
        assert_eq!(check(&views, &reference, 1.0)["verdict"], "not_checked");
    }

    fn sheet_run(world_scale: f64) -> Value {
        let k = intrinsics();
        let (w, h) = (0.2159, 0.2794);
        // Letter sheet 1.5 m away, portrait; corners clockwise from top-left.
        let sheet = [Vector3::new(-w / 2.0, -h / 2.0, 1.5), Vector3::new(w / 2.0, -h / 2.0, 1.5),
                     Vector3::new(w / 2.0, h / 2.0, 1.5), Vector3::new(-w / 2.0, h / 2.0, 1.5)];
        let mut poses = Vec::new();
        let mut corners = Vec::new();
        for i in 0..9 {
            let x = -0.4 + 0.1 * i as f64;
            let mut rows = [[0.0; 4]; 4];
            for a in 0..3 { rows[a][a] = 1.0; }
            rows[0][3] = x * world_scale;
            rows[3][3] = 1.0;
            poses.push(Pose::from_rows(&rows).unwrap());
            let c = sheet.map(|m| { let c = m - Vector3::new(x, 0.0, 0.0); [k.fx * c.x / c.z + k.cx, k.fy * c.y / c.z + k.cy] });
            // Every third view starts from the opposite short edge, as a detector may.
            // Detector convention (pixel i covers [i, i+1]); views start at varied corners,
            // including the long edge first as an oblique view can produce.
            let c = c.map(|[x, y]| [x + 0.5, y + 0.5]);
            corners.push(rotated(&c, [0, 2, 1, 3, 0][i % 5]));
        }
        let views: Vec<SheetView> = poses.iter().zip(&corners).enumerate().map(|(i, (p, c))| SheetView {
            frame_id: i as i64, intrinsics: &k, pose: Some(p), corners: Some(*c) }).collect();
        check_sheet(&views, &SheetReference { reference: "us_letter".into(), width_m: w, height_m: h }, 1.0)
    }

    #[test]
    fn sheet_at_true_scale_is_consistent_despite_corner_order() {
        let out = sheet_run(1.0);
        assert_eq!(out["verdict"], "consistent", "{out}");
        assert!((out["ar_to_reference_ratio"].as_f64().unwrap() - 1.0).abs() < 1e-6, "{out}");
        assert!((out["measured_width_m"].as_f64().unwrap() - 0.2159).abs() < 1e-6);
        assert!(out["verified_within"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn sheet_catches_gross_scale_error() {
        let out = sheet_run(1.15);
        assert_eq!(out["verdict"], "inconsistent", "{out}");
        assert!((out["ar_to_reference_ratio"].as_f64().unwrap() - 1.15).abs() < 1e-3, "{out}");
    }

    #[test]
    fn marker_report_keeps_its_fields() {
        let out = run(1.0);
        assert!(out.get("measured_side_m").is_some() && out.get("measured_size").is_none(), "{out}");
    }
}
