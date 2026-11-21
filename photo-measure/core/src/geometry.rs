//! Calibrated camera geometry and robust track triangulation, ported from
//! `photo_measure_vision/spatial_geometry.py` (`triangulate_track`).
//!
//! Conventions: OpenCV camera axes (x right, y down, z forward);
//! `world_from_camera` maps camera points to world points, in metres.

use nalgebra::{Matrix3, Matrix4, Vector2, Vector3};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Intrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: u32,
    pub height: u32,
    /// OpenCV order k1, k2, p1, p2[, k3[, k4, k5, k6]]; empty = pinhole.
    #[serde(default)]
    pub distortion: Vec<f64>,
}

impl Intrinsics {
    pub fn validate(&self) -> Result<(), String> {
        let finite = [self.fx, self.fy, self.cx, self.cy].iter().all(|v| v.is_finite())
            && self.distortion.iter().all(|v| v.is_finite());
        if !finite || self.fx <= 0.0 || self.fy <= 0.0 {
            return Err("intrinsics must be finite with positive focal lengths".into());
        }
        if self.width == 0 || self.height == 0 {
            return Err("intrinsics need the exact raster width and height".into());
        }
        if ![0, 4, 5, 8].contains(&self.distortion.len()) {
            return Err("distortion must have 0, 4, 5 or 8 OpenCV coefficients".into());
        }
        Ok(())
    }

    fn coefficients(&self) -> [f64; 8] {
        // `validate` allows 0, 4, 5 or 8; never panic if a caller skipped it.
        let mut k = [0.0; 8];
        let n = self.distortion.len().min(8);
        k[..n].copy_from_slice(&self.distortion[..n]);
        k
    }

    /// Normalized image coordinates -> distorted pixel.
    pub fn project_normalized(&self, n: Vector2<f64>) -> Vector2<f64> {
        let d = distort(n, &self.coefficients());
        Vector2::new(d.x * self.fx + self.cx, d.y * self.fy + self.cy)
    }

    /// Pixel -> normalized coordinates, inverting distortion iteratively
    /// (OpenCV `undistortPointsIter`), with a forward round-trip check.
    pub fn undistort(&self, pixel: Vector2<f64>) -> Option<Vector2<f64>> {
        let k = self.coefficients();
        let distorted = Vector2::new((pixel.x - self.cx) / self.fx, (pixel.y - self.cy) / self.fy);
        if k.iter().all(|&v| v == 0.0) {
            return Some(distorted);
        }
        let mut n = distorted;
        for _ in 0..50 {
            let (x, y) = (n.x, n.y);
            let r2 = x * x + y * y;
            let icdist = (1.0 + ((k[7] * r2 + k[6]) * r2 + k[5]) * r2)
                / (1.0 + ((k[4] * r2 + k[1]) * r2 + k[0]) * r2);
            if icdist < 0.0 {
                return None;
            }
            let dx = 2.0 * k[2] * x * y + k[3] * (r2 + 2.0 * x * x);
            let dy = k[2] * (r2 + 2.0 * y * y) + 2.0 * k[3] * x * y;
            let next = Vector2::new((distorted.x - dx) * icdist, (distorted.y - dy) * icdist);
            let step = (next - n).norm();
            n = next;
            if step < 1e-12 {
                break;
            }
        }
        let back = self.project_normalized(n);
        (n.iter().all(|v| v.is_finite()) && (back - pixel).norm() <= 0.05).then_some(n)
    }
}

fn distort(n: Vector2<f64>, k: &[f64; 8]) -> Vector2<f64> {
    let (x, y) = (n.x, n.y);
    let r2 = x * x + y * y;
    let (r4, r6) = (r2 * r2, r2 * r2 * r2);
    let radial = (1.0 + k[0] * r2 + k[1] * r4 + k[4] * r6) / (1.0 + k[5] * r2 + k[6] * r4 + k[7] * r6);
    Vector2::new(x * radial + 2.0 * k[2] * x * y + k[3] * (r2 + 2.0 * x * x),
                 y * radial + k[2] * (r2 + 2.0 * y * y) + 2.0 * k[3] * x * y)
}

/// A validated rigid camera pose.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub world_from_camera: Matrix4<f64>,
}

impl Pose {
    /// Accepts row-major 4x4; refuses anything that is not a right-handed rigid transform.
    pub fn from_rows(rows: &[[f64; 4]; 4]) -> Result<Pose, String> {
        let m = Matrix4::from_fn(|r, c| rows[r][c]);
        if !m.iter().all(|v| v.is_finite()) {
            return Err("pose must be finite".into());
        }
        // Element-wise tolerances, as numpy.allclose(atol=..., rtol=0) in the Python validate_pose.
        if (m.row(3) - nalgebra::RowVector4::new(0.0, 0.0, 0.0, 1.0)).abs().max() > 1e-9 {
            return Err("pose last row must be [0, 0, 0, 1]".into());
        }
        let r: Matrix3<f64> = m.fixed_view::<3, 3>(0, 0).into();
        if (r.transpose() * r - Matrix3::identity()).abs().max() > 1e-5 || (r.determinant() - 1.0).abs() > 1e-5 {
            return Err("pose rotation must be orthonormal with determinant +1".into());
        }
        Ok(Pose { world_from_camera: m })
    }

    pub fn rotation(&self) -> Matrix3<f64> {
        self.world_from_camera.fixed_view::<3, 3>(0, 0).into()
    }

    pub fn center(&self) -> Vector3<f64> {
        self.world_from_camera.fixed_view::<3, 1>(0, 3).into()
    }

    pub fn rows(&self) -> [[f64; 4]; 4] {
        let m = &self.world_from_camera;
        std::array::from_fn(|r| std::array::from_fn(|c| m[(r, c)]))
    }
}

/// One view of a tracked feature.
#[derive(Clone, Debug)]
pub struct Observation<'a> {
    pub frame_id: i64,
    pub pixel: Vector2<f64>,
    pub intrinsics: &'a Intrinsics,
    pub pose: &'a Pose,
}

struct Prepared<'a> {
    obs: &'a Observation<'a>,
    rotation_cw: Matrix3<f64>,
    center: Vector3<f64>,
    ray: Vector3<f64>,
}

#[derive(Clone, Debug)]
pub struct Triangulated {
    pub point: Vector3<f64>,
    pub frame_ids: Vec<i64>,
    pub max_parallax_deg: f64,
    pub reprojection_rmse_px: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Rejection {
    InvalidObservations,
    InsufficientViews,
    NoTranslation,
    InsufficientParallax,
    IllConditionedGeometry,
    InsufficientConsensus,
    BehindCamera,
    RangeExceeded,
    OptimizationFailed,
    ReprojectionError,
}

impl Rejection {
    pub fn as_str(&self) -> &'static str {
        match self {
            Rejection::InvalidObservations => "invalid_observations",
            Rejection::InsufficientViews => "insufficient_views",
            Rejection::NoTranslation => "no_translation",
            Rejection::InsufficientParallax => "insufficient_parallax",
            Rejection::IllConditionedGeometry => "ill_conditioned_geometry",
            Rejection::InsufficientConsensus => "insufficient_consensus",
            Rejection::BehindCamera => "behind_camera",
            Rejection::RangeExceeded => "range_exceeded",
            Rejection::OptimizationFailed => "optimization_failed",
            Rejection::ReprojectionError => "reprojection_error",
        }
    }
}

fn project(point: &Vector3<f64>, p: &Prepared) -> (Vector2<f64>, f64, f64) {
    let relative = point - p.center;
    let camera = p.rotation_cw * relative;
    let range = relative.norm();
    if camera.z.abs() < 1e-12 {
        return (Vector2::new(f64::NAN, f64::NAN), camera.z, range);
    }
    let pixel = p.obs.intrinsics.project_normalized(Vector2::new(camera.x / camera.z, camera.y / camera.z));
    (pixel, camera.z, range)
}

fn ray_intersection(views: &[&Prepared]) -> (Option<Vector3<f64>>, f64) {
    let mut a = Matrix3::zeros();
    let mut b = Vector3::zeros();
    for p in views {
        let normal = Matrix3::identity() - p.ray * p.ray.transpose();
        a += normal;
        b += normal * p.center;
    }
    let sv = a.singular_values();
    let condition = if sv.min() > 0.0 { sv.max() / sv.min() } else { f64::INFINITY };
    if !condition.is_finite() || condition > 1e9 {
        return (None, condition);
    }
    match a.lu().solve(&b) {
        Some(x) if x.iter().all(|v| v.is_finite()) => (Some(x), condition),
        _ => (None, condition),
    }
}

fn parallax_deg(views: &[&Prepared], point: Option<&Vector3<f64>>) -> f64 {
    let rays: Vec<Vector3<f64>> = views.iter().map(|p| match point {
        Some(x) => x - p.center,
        None => p.ray,
    }).collect();
    if rays.iter().any(|r| r.norm() <= 1e-12) {
        return 0.0;
    }
    let rays: Vec<Vector3<f64>> = rays.iter().map(|r| r.normalize()).collect();
    let mut min_cos = 1.0f64;
    for i in 0..rays.len() {
        for j in 0..rays.len() {
            min_cos = min_cos.min(rays[i].dot(&rays[j]).clamp(-1.0, 1.0));
        }
    }
    min_cos.acos().to_degrees()
}

/// Robust per-point refinement: Levenberg-Marquardt on pixel residuals with
/// scipy's `soft_l1` loss (IRLS weights 1/sqrt(1 + (r/f)^2)), as the Python
/// pipeline's `least_squares(..., loss="soft_l1")`.
fn refine_point(start: Vector3<f64>, views: &[&Prepared], f_scale: f64) -> Option<Vector3<f64>> {
    let residuals = |x: &Vector3<f64>| -> Option<Vec<Vector2<f64>>> {
        views.iter().map(|p| {
            let (px, _, _) = project(x, p);
            let r = px - p.obs.pixel;
            r.iter().all(|v| v.is_finite()).then_some(r)
        }).collect()
    };
    // scipy applies the loss to each raveled residual component (x and y separately).
    let cost = |rs: &[Vector2<f64>]| -> f64 {
        rs.iter().flat_map(|r| [r.x, r.y]).map(|v| {
            let z = v * v / (f_scale * f_scale);
            2.0 * ((1.0 + z).sqrt() - 1.0)
        }).sum::<f64>()
    };
    let mut x = start;
    let mut rs = residuals(&x)?;
    let mut current = cost(&rs);
    let mut lambda = 1e-3;
    for _ in 0..80 {
        // Numeric Jacobian (3 parameters; central differences are cheap).
        let mut jtj = Matrix3::zeros();
        let mut jtr = Vector3::zeros();
        let h = 1e-7 * x.norm().max(1.0);
        let mut jac: Vec<[Vector2<f64>; 3]> = vec![[Vector2::zeros(); 3]; views.len()];
        for k in 0..3 {
            let mut plus = x;
            let mut minus = x;
            plus[k] += h;
            minus[k] -= h;
            let (rp, rm) = (residuals(&plus)?, residuals(&minus)?);
            for (i, (a, b)) in rp.iter().zip(&rm).enumerate() {
                jac[i][k] = (a - b) / (2.0 * h);
            }
        }
        for (i, r) in rs.iter().enumerate() {
            let w = r.map(|v| 1.0 / (1.0 + v * v / (f_scale * f_scale)).sqrt());
            let j = nalgebra::Matrix2x3::from_columns(&jac[i]);
            let wj = nalgebra::Matrix2::from_diagonal(&w) * j;
            jtj += j.transpose() * wj;
            jtr += wj.transpose() * r;
        }
        let mut improved = false;
        for _ in 0..10 {
            let mut damped = jtj;
            for d in 0..3 {
                damped[(d, d)] += lambda * jtj[(d, d)].max(1e-12);
            }
            let Some(step) = damped.lu().solve(&(-jtr)) else { lambda *= 10.0; continue };
            let candidate = x + step;
            if let Some(cr) = residuals(&candidate) {
                let c = cost(&cr);
                if c < current {
                    let small = step.norm() <= 1e-10 * (x.norm() + 1e-10) || (current - c) <= 1e-10 * current;
                    x = candidate;
                    rs = cr;
                    current = c;
                    lambda = (lambda * 0.3).max(1e-12);
                    improved = true;
                    if small {
                        return Some(x);
                    }
                    break;
                }
            }
            lambda *= 10.0;
        }
        if !improved {
            // No downhill step at any damping: converged to numerical precision.
            return x.iter().all(|v| v.is_finite()).then_some(x);
        }
    }
    // Iteration budget exhausted without converging (scipy: success=False).
    None
}

/// Triangulate one track with the same decisions as the Python
/// `triangulate_track`: all-view solution, deterministic wide-pair hypotheses
/// when it lacks consensus, strict-majority outlier pruning, robust
/// refinement (twice at most), then parallax, conditioning and reprojection checks.
pub fn triangulate_track(observations: &[Observation], min_parallax_deg: f64, max_reprojection_px: f64,
                         min_views: usize, max_range_m: f64) -> Result<Triangulated, Rejection> {
    if observations.len() < 2 || observations.len() > 64 {
        return Err(Rejection::InvalidObservations);
    }
    let mut seen = std::collections::HashSet::new();
    let mut prepared = Vec::with_capacity(observations.len());
    for obs in observations {
        if !seen.insert(obs.frame_id) || !obs.pixel.iter().all(|v| v.is_finite())
            || obs.pixel.x < 0.0 || obs.pixel.y < 0.0
            || obs.pixel.x >= obs.intrinsics.width as f64 || obs.pixel.y >= obs.intrinsics.height as f64 {
            return Err(Rejection::InvalidObservations);
        }
        let n = obs.intrinsics.undistort(obs.pixel).ok_or(Rejection::InvalidObservations)?;
        let ray_camera = Vector3::new(n.x, n.y, 1.0).normalize();
        let rotation = obs.pose.rotation();
        prepared.push(Prepared { obs, rotation_cw: rotation.transpose(), center: obs.pose.center(),
                                 ray: (rotation * ray_camera).normalize() });
    }
    if prepared.len() < min_views {
        return Err(Rejection::InsufficientViews);
    }
    let all: Vec<&Prepared> = prepared.iter().collect();
    let baseline = all.iter().flat_map(|a| all.iter().map(move |b| (a.center - b.center).norm()))
        .fold(0.0f64, f64::max);
    if baseline <= 1e-6 {
        return Err(Rejection::NoTranslation);
    }
    if parallax_deg(&all, None) < min_parallax_deg {
        return Err(Rejection::InsufficientParallax);
    }
    let assess = |x: &Vector3<f64>| -> (Vec<bool>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut keep = Vec::new();
        let mut errors = Vec::new();
        let mut depths = Vec::new();
        let mut ranges = Vec::new();
        for p in &prepared {
            let (px, depth, range) = project(x, p);
            let e = (px - p.obs.pixel).norm();
            keep.push(e.is_finite() && e <= max_reprojection_px && depth > 1e-6 && range <= max_range_m);
            errors.push(e);
            depths.push(depth);
            ranges.push(range);
        }
        (keep, errors, depths, ranges)
    };
    let score = |keep: &[bool], errors: &[f64]| -> (usize, f64) {
        let mut kept: Vec<f64> = keep.iter().zip(errors).filter(|(k, _)| **k).map(|(_, e)| *e).collect();
        let count = kept.len();
        (count, if count > 0 { median(&mut kept) } else { f64::INFINITY })
    };
    let mut best: Option<(usize, f64, Vector3<f64>, Vec<bool>)> = None;
    if let (Some(x), _) = ray_intersection(&all) {
        let (keep, errors, _, _) = assess(&x);
        let (c, m) = score(&keep, &errors);
        best = Some((c, m, x, keep));
    }
    if best.as_ref().is_none_or(|b| b.0 < prepared.len()) {
        let mut pairs: Vec<(usize, usize)> = (0..prepared.len())
            .flat_map(|i| ((i + 1)..prepared.len()).map(move |j| (i, j))).collect();
        // Widest separation first (smallest ray dot product); stable for ties.
        pairs.sort_by(|a, b| prepared[a.0].ray.dot(&prepared[a.1].ray)
            .total_cmp(&prepared[b.0].ray.dot(&prepared[b.1].ray)));
        if pairs.len() > 128 {
            let n = pairs.len();
            pairs = (0..128).map(|k| pairs[((k as f64) * (n - 1) as f64 / 127.0) as usize]).collect();
        }
        for (i, j) in pairs {
            let (Some(candidate), _) = ray_intersection(&[&prepared[i], &prepared[j]]) else { continue };
            let (keep, errors, _, _) = assess(&candidate);
            let (c, m) = score(&keep, &errors);
            if best.as_ref().is_none_or(|b| c > b.0 || (c == b.0 && m < b.1)) {
                best = Some((c, m, candidate, keep));
            }
        }
    }
    let Some((_, _, mut point, mut retained)) = best else {
        return Err(Rejection::IllConditionedGeometry);
    };
    let total = prepared.len();
    let majority = min_views.max(3).max(total / 2 + 1);
    let count = |r: &[bool]| r.iter().filter(|k| **k).count();
    let needed = if retained.iter().all(|k| *k) { min_views } else { majority };
    if count(&retained) < needed {
        let (_, _, depths, ranges) = assess(&point);
        return Err(if depths.iter().all(|d| *d <= 1e-6) {
            Rejection::BehindCamera
        } else if ranges.iter().all(|r| *r > max_range_m) {
            Rejection::RangeExceeded
        } else {
            Rejection::InsufficientConsensus
        });
    }
    for _ in 0..2 {
        let selected: Vec<&Prepared> = prepared.iter().zip(&retained).filter(|(_, k)| **k).map(|(p, _)| p).collect();
        point = refine_point(point, &selected, max_reprojection_px / 2.0).ok_or(Rejection::OptimizationFailed)?;
        let (keep, _, _, _) = assess(&point);
        let next: Vec<bool> = retained.iter().zip(&keep).map(|(a, b)| *a && *b).collect();
        if next == retained {
            break;
        }
        retained = next;
        if count(&retained) < majority {
            return Err(Rejection::InsufficientConsensus);
        }
    }
    let selected: Vec<&Prepared> = prepared.iter().zip(&retained).filter(|(_, k)| **k).map(|(p, _)| p).collect();
    let (_, condition) = ray_intersection(&selected);
    if !condition.is_finite() || condition > 1e9 {
        return Err(Rejection::IllConditionedGeometry);
    }
    let parallax = parallax_deg(&selected, Some(&point));
    if parallax < min_parallax_deg {
        return Err(Rejection::InsufficientParallax);
    }
    let (_, errors, _, _) = assess(&point);
    let kept: Vec<f64> = errors.iter().zip(&retained).filter(|(_, k)| **k).map(|(e, _)| *e).collect();
    if kept.iter().any(|e| !e.is_finite() || *e > max_reprojection_px) {
        return Err(Rejection::ReprojectionError);
    }
    let rmse = (kept.iter().map(|e| e * e).sum::<f64>() / kept.len() as f64).sqrt();
    Ok(Triangulated {
        point,
        frame_ids: selected.iter().map(|p| p.obs.frame_id).collect(),
        max_parallax_deg: parallax,
        reprojection_rmse_px: rmse,
    })
}

/// Lower-upper average median, as numpy (mean of the two middle values).
pub fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 { values[n / 2] } else { 0.5 * (values[n / 2 - 1] + values[n / 2]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn intr() -> Intrinsics {
        Intrinsics { fx: 600.0, fy: 600.0, cx: 320.0, cy: 213.0, width: 640, height: 426, distortion: vec![] }
    }

    fn pose_at(x: f64) -> Pose {
        Pose::from_rows(&[[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]).unwrap()
    }

    fn pixel(i: &Intrinsics, pose: &Pose, x: &Vector3<f64>) -> Vector2<f64> {
        let c = pose.rotation().transpose() * (x - pose.center());
        i.project_normalized(Vector2::new(c.x / c.z, c.y / c.z))
    }

    #[test]
    fn exact_track_recovers_point() {
        let i = intr();
        let poses: Vec<Pose> = (0..4).map(|k| pose_at(k as f64 * 0.1)).collect();
        let x = Vector3::new(0.12, -0.05, 1.4);
        let obs: Vec<Observation> = poses.iter().enumerate()
            .map(|(k, p)| Observation { frame_id: k as i64, pixel: pixel(&i, p, &x), intrinsics: &i, pose: p }).collect();
        let t = triangulate_track(&obs, 1.0, 2.5, 2, 1000.0).unwrap();
        assert!((t.point - x).norm() < 1e-6, "{:?}", t.point);
        assert_eq!(t.frame_ids, vec![0, 1, 2, 3]);
        assert!(t.reprojection_rmse_px < 1e-6);
    }

    #[test]
    fn one_bad_view_of_five_is_pruned() {
        let i = intr();
        let poses: Vec<Pose> = (0..5).map(|k| pose_at(k as f64 * 0.1)).collect();
        let x = Vector3::new(0.0, 0.1, 1.5);
        let mut obs: Vec<Observation> = poses.iter().enumerate()
            .map(|(k, p)| Observation { frame_id: k as i64, pixel: pixel(&i, p, &x), intrinsics: &i, pose: p }).collect();
        obs[2].pixel.x += 25.0;
        let t = triangulate_track(&obs, 1.0, 2.5, 2, 1000.0).unwrap();
        assert_eq!(t.frame_ids, vec![0, 1, 3, 4]);
        assert!((t.point - x).norm() < 1e-6);
    }

    #[test]
    fn pure_rotation_has_no_translation() {
        let i = intr();
        let p = pose_at(0.0);
        let x = Vector3::new(0.0, 0.0, 2.0);
        let obs = vec![
            Observation { frame_id: 0, pixel: pixel(&i, &p, &x), intrinsics: &i, pose: &p },
            Observation { frame_id: 1, pixel: pixel(&i, &p, &x), intrinsics: &i, pose: &p },
        ];
        assert_eq!(triangulate_track(&obs, 1.0, 2.5, 2, 1000.0).unwrap_err(), Rejection::NoTranslation);
    }

    #[test]
    fn distortion_round_trip() {
        let mut i = intr();
        i.distortion = vec![-0.12, 0.03, 0.001, -0.0005, 0.0];
        for &(px, py) in &[(10.0, 15.0), (320.0, 213.0), (630.0, 400.0), (100.0, 380.0)] {
            let n = i.undistort(Vector2::new(px, py)).unwrap();
            let back = i.project_normalized(n);
            assert!((back - Vector2::new(px, py)).norm() < 1e-6);
        }
    }

    #[test]
    fn pose_validation_refuses_non_rigid() {
        let mut rows = pose_at(0.0).rows();
        rows[0][0] = 2.0;
        assert!(Pose::from_rows(&rows).is_err());
        let mut rows = pose_at(0.0).rows();
        rows[2][2] = -1.0;
        assert!(Pose::from_rows(&rows).is_err(), "reflection must be refused");
    }
}
