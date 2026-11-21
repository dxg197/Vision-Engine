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

use nalgebra::Vector2;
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

/// Returns the `scale_check` report object. `verdict` is one of
/// `consistent`, `inconsistent` (blocks measurement), or `not_checked`.
pub fn check(views: &[View], reference: &Reference, min_parallax_deg: f64) -> Value {
    let base = |verdict: &str, reason: &str| json!({
        "method": "triangulated_reference_marker", "verdict": verdict, "reason": reason,
        "reference": reference, "tolerance": SCALE_TOLERANCE,
    });
    let mut used = Vec::new();
    let (mut duplicated, mut too_small) = (0usize, 0usize);
    for v in views {
        let matches: Vec<&Detection> = v.detections.iter().filter(|d| d.id == reference.marker_id).collect();
        match (matches.len(), v.pose) {
            (1, Some(pose)) if edge_min(&matches[0].corners) >= MIN_MARKER_EDGE_PX => used.push((v, pose, matches[0])),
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
    type Solved = (f64, f64, f64, f64, Vec<i64>);
    let solve = |subset: &[&(&View, &Pose, &Detection)]| -> Result<Solved, &'static str> {
        let mut corners = Vec::with_capacity(4);
        for k in 0..4 {
            let obs: Vec<Observation> = subset.iter().map(|(v, pose, d)| Observation {
                frame_id: v.frame_id, pixel: Vector2::new(d.corners[k][0], d.corners[k][1]),
                intrinsics: v.intrinsics, pose }).collect();
            corners.push(triangulate_track(&obs, min_parallax_deg, 2.0, 2, 20.0).map_err(|e| e.as_str())?);
        }
        let p: Vec<_> = corners.iter().map(|t| t.point).collect();
        // Four sides plus both diagonals over sqrt(2): six estimates of the side.
        let estimates: Vec<f64> = (0..4).map(|i| (p[i] - p[(i + 1) % 4]).norm())
            .chain([(p[0] - p[2]).norm() / 2f64.sqrt(), (p[1] - p[3]).norm() / 2f64.sqrt()]).collect();
        let mean = estimates.iter().sum::<f64>() / 6.0;
        let spread = estimates.iter().map(|e| (e / mean - 1.0).abs()).fold(0.0, f64::max);
        // Views every corner's triangulation kept (outlier views are pruned).
        let kept: Vec<i64> = subset.iter().map(|(v, ..)| v.frame_id)
            .filter(|id| corners.iter().all(|t| t.frame_ids.contains(id))).collect();
        Ok((mean, spread, corners.iter().map(|t| t.max_parallax_deg).fold(f64::MAX, f64::min),
            corners.iter().map(|t| t.reprojection_rmse_px).fold(0.0, f64::max), kept))
    };
    let all: Vec<&(&View, &Pose, &Detection)> = used.iter().collect();
    let (mean, spread, parallax, rmse, kept) = match solve(&all) {
        Ok(v) => v,
        Err(e) => {
            let mut out = base("not_checked", "reference_corner_not_triangulated");
            out["corner_rejection"] = e.into();
            out["views"] = used.len().into();
            return out;
        }
    };
    let ratio = mean / reference.side_length_m;
    // Uncertainty: the AR prior's common-scale term plus a leave-one-view-out
    // (jackknife) term for per-view detection and pose noise.
    let used: Vec<_> = used.iter().filter(|(v, ..)| kept.contains(&v.frame_id)).collect();
    let centres: Vec<_> = used.iter().map(|(_, pose, _)| pose.center()).collect();
    let centroid = centres.iter().sum::<nalgebra::Vector3<f64>>() / centres.len() as f64;
    let moment = centres.iter().map(|c| (c - centroid).norm_squared()).sum::<f64>().sqrt();
    let sigma_gauge = if moment > 0.0 { PosePrior::default().sigma_center_m / moment } else { f64::INFINITY };
    let n = used.len();
    let mut leave_out = Vec::new();
    if n >= 3 {
        for skip in 0..n {
            let subset: Vec<_> = used.iter().enumerate().filter(|(i, _)| *i != skip).map(|(_, u)| *u).collect();
            if let Ok((m, ..)) = solve(&subset) {
                leave_out.push(m / reference.side_length_m);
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
    out["measured_side_m"] = mean.into();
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
}
