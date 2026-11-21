//! Optional AR scale check against a printed marker of known size.
//!
//! The phone's AR session supplies metric poses. If its scale is wrong, every
//! measurement is wrong by the same factor and the images cannot reveal it.
//! When the capture includes a known marker, triangulate its four corners
//! with the (refined) AR poses and compare the measured size with the
//! printed size. The check never rescales anything: disagreement makes the
//! capture ineligible for measurement and asks for a rescan.

use nalgebra::Vector2;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::geometry::{triangulate_track, Intrinsics, Observation, Pose};
use crate::marker::Detection;

/// Relative disagreement between AR and marker scale that blocks measurement.
pub const SCALE_TOLERANCE: f64 = 0.02;
/// Largest spread of the corner distances (relative) for a usable marker solve.
pub const MAX_SHAPE_SPREAD: f64 = 0.03;
pub const MIN_MARKER_EDGE_PX: f64 = 20.0;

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
    let mut corners = Vec::with_capacity(4);
    for k in 0..4 {
        let obs: Vec<Observation> = used.iter().map(|(v, pose, d)| Observation {
            frame_id: v.frame_id, pixel: Vector2::new(d.corners[k][0], d.corners[k][1]),
            intrinsics: v.intrinsics, pose }).collect();
        match triangulate_track(&obs, min_parallax_deg, 2.0, 2, 20.0) {
            Ok(t) => corners.push(t),
            Err(e) => {
                let mut out = base("not_checked", "reference_corner_not_triangulated");
                out["corner_rejection"] = e.as_str().into();
                out["views"] = used.len().into();
                return out;
            }
        }
    }
    let p: Vec<_> = corners.iter().map(|t| t.point).collect();
    // Four sides plus both diagonals over sqrt(2): six estimates of the side.
    let estimates: Vec<f64> = (0..4).map(|i| (p[i] - p[(i + 1) % 4]).norm())
        .chain([(p[0] - p[2]).norm() / 2f64.sqrt(), (p[1] - p[3]).norm() / 2f64.sqrt()]).collect();
    let mean = estimates.iter().sum::<f64>() / 6.0;
    let spread = estimates.iter().map(|e| (e / mean - 1.0).abs()).fold(0.0, f64::max);
    let ratio = mean / reference.side_length_m;
    let mut out = if spread > MAX_SHAPE_SPREAD {
        base("not_checked", "reference_shape_inconsistent")
    } else if (ratio - 1.0).abs() > SCALE_TOLERANCE {
        base("inconsistent", "ar_scale_disagrees_with_reference")
    } else {
        base("consistent", "ar_scale_matches_reference")
    };
    out["views"] = used.len().into();
    out["measured_side_m"] = mean.into();
    out["ar_to_reference_ratio"] = ratio.into();
    out["shape_spread"] = spread.into();
    out["corner_parallax_deg"] = corners.iter().map(|t| t.max_parallax_deg).fold(f64::MAX, f64::min).into();
    out["corner_reprojection_rmse_px"] = corners.iter().map(|t| t.reprojection_rmse_px).fold(0.0, f64::max).into();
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

    /// Cameras on a sideways line looking down +z at a 0.2 m marker 1 m away.
    fn views_for(world_scale: f64) -> (Vec<Pose>, Vec<Vec<Detection>>) {
        let k = intrinsics();
        let half = 0.1;
        let marker = [Vector3::new(-half, -half, 1.0), Vector3::new(half, -half, 1.0),
                      Vector3::new(half, half, 1.0), Vector3::new(-half, half, 1.0)];
        let mut poses = Vec::new();
        let mut dets = Vec::new();
        for i in 0..5 {
            let x = -0.2 + 0.1 * i as f64;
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
    fn five_percent_scale_error_is_caught() {
        let out = run(1.05);
        assert_eq!(out["verdict"], "inconsistent", "{out}");
        assert!((out["ar_to_reference_ratio"].as_f64().unwrap() - 1.05).abs() < 1e-3);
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
