//! Pose refinement for AR-posed captures: bundle adjustment over camera poses
//! and a bounded set of points, with a weak prior tying every camera to its
//! AR pose. The AR session supplies metric scale and the gauge; the image
//! features correct per-frame pose jitter that would otherwise shift whole
//! clusters of triangulated points.
//!
//! Levenberg-Marquardt with the Schur complement (points eliminated), robust
//! soft-L1 weights on pixel residuals, analytic pinhole Jacobians (numeric
//! chain rule through lens distortion when present).

use nalgebra::{DMatrix, DVector, Matrix2x3, Matrix3, Matrix3x6, Matrix6, Rotation3, SMatrix, Vector2, Vector3, Vector6};

use crate::geometry::{Intrinsics, Pose};

/// Below this initial image error the AR poses are left as they are.
pub const MIN_INITIAL_RMSE_PX: f64 = 0.5;
/// Refinement must cut the image error by at least this fraction.
pub const MIN_RELATIVE_GAIN: f64 = 0.2;

/// AR pose uncertainty assumed by the prior. Deliberately weak: it fixes
/// scale and gauge and keeps the solution near the AR poses, while the
/// features decide the relative poses.
#[derive(Clone, Copy, Debug)]
pub struct PosePrior {
    pub sigma_center_m: f64,
    pub sigma_rotation_deg: f64,
}

impl Default for PosePrior {
    fn default() -> Self {
        PosePrior { sigma_center_m: 0.01, sigma_rotation_deg: 0.5 }
    }
}

pub struct Camera<'a> {
    pub intrinsics: &'a Intrinsics,
    pub ar_pose: Pose,
}

/// A point to refine with its observations: (camera index, pixel).
pub struct Track {
    pub xyz: Vector3<f64>,
    pub observations: Vec<(usize, Vector2<f64>)>,
}

#[derive(Clone, Debug)]
pub struct Outcome {
    pub accepted: bool,
    pub reason: &'static str,
    pub poses: Vec<Pose>,
    pub initial_rmse_px: f64,
    pub final_rmse_px: f64,
    pub iterations: usize,
    pub max_center_correction_m: f64,
    pub max_rotation_correction_deg: f64,
    pub points: usize,
    pub observations: usize,
}

const F_SCALE_PX: f64 = 1.0;
const MAX_POINTS: usize = 400;
const MAX_ITERATIONS: usize = 30;

#[derive(Clone, Copy)]
struct State {
    r: Matrix3<f64>, // camera_from_world rotation
    t: Vector3<f64>, // camera_from_world translation
}

impl State {
    fn from_pose(p: &Pose) -> State {
        let r = p.rotation().transpose();
        State { r, t: -r * p.center() }
    }
    fn center(&self) -> Vector3<f64> {
        -self.r.transpose() * self.t
    }
    fn to_pose(self) -> Pose {
        let mut m = nalgebra::Matrix4::identity();
        let rt = self.r.transpose();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&rt);
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&self.center());
        Pose { world_from_camera: m }
    }
    fn update(&self, d: &Vector6<f64>) -> State {
        let w = Vector3::new(d[0], d[1], d[2]);
        let dt = Vector3::new(d[3], d[4], d[5]);
        let e = Rotation3::new(w).into_inner();
        State { r: e * self.r, t: e * self.t + dt }
    }
}

fn skew(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Pixel residual and its Jacobians w.r.t. the camera update (2x6) and the point (2x3).
fn residual(cam: &State, intr: &Intrinsics, x: &Vector3<f64>, observed: &Vector2<f64>)
            -> Option<(Vector2<f64>, SMatrix<f64, 2, 6>, Matrix2x3<f64>)> {
    let xc = cam.r * x + cam.t;
    if xc.z <= 1e-6 {
        return None;
    }
    let n = Vector2::new(xc.x / xc.z, xc.y / xc.z);
    let pixel = intr.project_normalized(n);
    // d pixel / d normalized: analytic for pinhole, numeric through distortion.
    let dpdn = if intr.distortion.iter().all(|v| *v == 0.0) {
        nalgebra::Matrix2::new(intr.fx, 0.0, 0.0, intr.fy)
    } else {
        let h = 1e-7;
        let dx = (intr.project_normalized(n + Vector2::new(h, 0.0)) - intr.project_normalized(n - Vector2::new(h, 0.0))) / (2.0 * h);
        let dy = (intr.project_normalized(n + Vector2::new(0.0, h)) - intr.project_normalized(n - Vector2::new(0.0, h))) / (2.0 * h);
        nalgebra::Matrix2::from_columns(&[dx, dy])
    };
    let iz = 1.0 / xc.z;
    let dndxc = Matrix2x3::new(iz, 0.0, -xc.x * iz * iz, 0.0, iz, -xc.y * iz * iz);
    let dpdxc = dpdn * dndxc;
    let mut jc = SMatrix::<f64, 2, 6>::zeros();
    jc.fixed_view_mut::<2, 3>(0, 0).copy_from(&(dpdxc * (-skew(&xc))));
    jc.fixed_view_mut::<2, 3>(0, 3).copy_from(&dpdxc);
    let jp = dpdxc * cam.r;
    Some((pixel - observed, jc, jp))
}

fn soft_l1_weight(r2: f64) -> f64 {
    1.0 / (1.0 + r2 / (F_SCALE_PX * F_SCALE_PX)).sqrt()
}

fn soft_l1_cost(r2: f64) -> f64 {
    2.0 * ((1.0 + r2 / (F_SCALE_PX * F_SCALE_PX)).sqrt() - 1.0)
}

fn prior_residual(cam: &State, ar: &State, prior: &PosePrior) -> (Vector6<f64>, Matrix6<f64>) {
    let sr = prior.sigma_rotation_deg.to_radians();
    let sc = prior.sigma_center_m;
    let dr = Rotation3::from_matrix_unchecked(cam.r * ar.r.transpose()).scaled_axis();
    let dc = cam.center() - ar.center();
    let mut r = Vector6::zeros();
    r.fixed_rows_mut::<3>(0).copy_from(&(dr / sr));
    r.fixed_rows_mut::<3>(3).copy_from(&(dc / sc));
    let mut j = Matrix6::zeros();
    j.fixed_view_mut::<3, 3>(0, 0).copy_from(&(Matrix3::identity() / sr));
    j.fixed_view_mut::<3, 3>(3, 3).copy_from(&(-cam.r.transpose() / sc));
    (r, j)
}

fn total_cost(states: &[State], ars: &[State], cams: &[Camera], tracks: &[Track], xs: &[Vector3<f64>],
              prior: &PosePrior) -> Option<f64> {
    let mut cost = 0.0;
    for (track, x) in tracks.iter().zip(xs) {
        for (c, px) in &track.observations {
            let (r, _, _) = residual(&states[*c], cams[*c].intrinsics, x, px)?;
            cost += soft_l1_cost(r.norm_squared());
        }
    }
    for (s, a) in states.iter().zip(ars) {
        cost += prior_residual(s, a, prior).0.norm_squared();
    }
    Some(cost)
}

fn pixel_rmse(states: &[State], cams: &[Camera], tracks: &[Track], xs: &[Vector3<f64>]) -> f64 {
    let (mut sum, mut n) = (0.0, 0usize);
    for (track, x) in tracks.iter().zip(xs) {
        for (c, px) in &track.observations {
            if let Some((r, _, _)) = residual(&states[*c], cams[*c].intrinsics, x, px) {
                sum += r.norm_squared();
                n += 1;
            }
        }
    }
    if n == 0 { f64::INFINITY } else { (sum / n as f64).sqrt() }
}

/// Refine camera poses. `tracks` should be triangulated points with their
/// retained observations; the longest tracks (up to 400) are used.
pub fn refine_poses(cams: &[Camera], tracks: &[Track], prior: &PosePrior) -> Outcome {
    let ar: Vec<State> = cams.iter().map(|c| State::from_pose(&c.ar_pose)).collect();
    let mut order: Vec<usize> = (0..tracks.len()).filter(|&i| tracks[i].observations.len() >= 2).collect();
    order.sort_by(|&a, &b| tracks[b].observations.len().cmp(&tracks[a].observations.len()).then(a.cmp(&b)));
    order.truncate(MAX_POINTS);
    let selected: Vec<Track> = order.iter().map(|&i| Track { xyz: tracks[i].xyz, observations: tracks[i].observations.clone() }).collect();
    let n_obs: usize = selected.iter().map(|t| t.observations.len()).sum();
    let base = |reason, rmse| Outcome {
        accepted: false, reason, poses: cams.iter().map(|c| c.ar_pose).collect(),
        initial_rmse_px: rmse, final_rmse_px: rmse, iterations: 0,
        max_center_correction_m: 0.0, max_rotation_correction_deg: 0.0,
        points: selected.len(), observations: n_obs,
    };
    if selected.len() < 20 || n_obs < 60 || cams.len() < 2 {
        return base("insufficient_tracks_for_refinement", f64::NAN);
    }
    let mut states = ar.clone();
    let mut xs: Vec<Vector3<f64>> = selected.iter().map(|t| t.xyz).collect();
    let initial_rmse = pixel_rmse(&states, cams, &selected, &xs);
    let Some(mut cost) = total_cost(&states, &ar, cams, &selected, &xs, prior) else {
        return base("point_behind_camera", initial_rmse);
    };
    let nc = cams.len();
    let mut lambda = 1e-3;
    let mut iterations = 0;
    for _ in 0..MAX_ITERATIONS {
        iterations += 1;
        // Build the normal equations.
        let mut u = vec![Matrix6::<f64>::zeros(); nc];
        let mut gc = vec![Vector6::<f64>::zeros(); nc];
        let mut v = vec![Matrix3::<f64>::zeros(); xs.len()];
        let mut gp = vec![Vector3::<f64>::zeros(); xs.len()];
        let mut w: Vec<Vec<(usize, Matrix3x6<f64>)>> = vec![Vec::new(); xs.len()];
        for (p, (track, x)) in selected.iter().zip(&xs).enumerate() {
            for (c, px) in &track.observations {
                let Some((r, jc, jp)) = residual(&states[*c], cams[*c].intrinsics, x, px) else { continue };
                let wt = soft_l1_weight(r.norm_squared());
                u[*c] += wt * jc.transpose() * jc;
                gc[*c] += wt * jc.transpose() * r;
                v[p] += wt * jp.transpose() * jp;
                gp[p] += wt * jp.transpose() * r;
                w[p].push((*c, wt * jp.transpose() * jc));
            }
        }
        for c in 0..nc {
            let (r, j) = prior_residual(&states[c], &ar[c], prior);
            u[c] += j.transpose() * j;
            gc[c] += j.transpose() * r;
        }
        let mut improved = false;
        let mut converged = false;
        for _ in 0..8 {
            // Schur complement on the damped system.
            let mut s = DMatrix::<f64>::zeros(6 * nc, 6 * nc);
            let mut rhs = DVector::<f64>::zeros(6 * nc);
            for c in 0..nc {
                let mut uc = u[c];
                for d in 0..6 { uc[(d, d)] += lambda * uc[(d, d)].max(1e-9) }
                let mut block = s.fixed_view_mut::<6, 6>(6 * c, 6 * c);
                block += uc;
                let mut part = rhs.fixed_rows_mut::<6>(6 * c);
                part -= gc[c];
            }
            let mut vinv = Vec::with_capacity(xs.len());
            let mut ok = true;
            for p in 0..xs.len() {
                let mut vp = v[p];
                for d in 0..3 { vp[(d, d)] += lambda * vp[(d, d)].max(1e-9) }
                let Some(inv) = vp.try_inverse() else { ok = false; break };
                vinv.push(inv);
                for (ci, wci) in &w[p] {
                    let a = wci.transpose() * inv; // 6x3
                    for (cj, wcj) in &w[p] {
                        let mut target = s.fixed_view_mut::<6, 6>(6 * ci, 6 * cj);
                        target -= a * wcj;
                    }
                    let mut part = rhs.fixed_rows_mut::<6>(6 * ci);
                    part += a * gp[p];
                }
            }
            if !ok { lambda *= 10.0; continue }
            let Some(chol) = s.cholesky() else { lambda *= 10.0; continue };
            let dc = chol.solve(&rhs);
            let new_states: Vec<State> = (0..nc).map(|c| {
                let d = Vector6::from_iterator(dc.rows(6 * c, 6).iter().cloned());
                states[c].update(&d)
            }).collect();
            let new_xs: Vec<Vector3<f64>> = (0..xs.len()).map(|p| {
                let mut b = -gp[p];
                for (c, wc) in &w[p] {
                    b -= wc * Vector6::from_iterator(dc.rows(6 * c, 6).iter().cloned());
                }
                xs[p] + vinv[p] * b
            }).collect();
            match total_cost(&new_states, &ar, cams, &selected, &new_xs, prior) {
                Some(c) if c < cost => {
                    converged = (cost - c) <= 1e-9 * cost;
                    states = new_states;
                    xs = new_xs;
                    cost = c;
                    lambda = (lambda * 0.3).max(1e-9);
                    improved = true;
                    break;
                }
                _ => lambda *= 10.0,
            }
        }
        if !improved || converged { break }
    }
    let final_rmse = pixel_rmse(&states, cams, &selected, &xs);
    let mut max_c: f64 = 0.0;
    let mut max_r: f64 = 0.0;
    for (s, a) in states.iter().zip(&ar) {
        max_c = max_c.max((s.center() - a.center()).norm());
        max_r = max_r.max(Rotation3::from_matrix_unchecked(s.r * a.r.transpose()).angle().to_degrees());
    }
    let mut out = Outcome {
        accepted: false, reason: "refinement_did_not_improve", poses: cams.iter().map(|c| c.ar_pose).collect(),
        initial_rmse_px: initial_rmse, final_rmse_px: final_rmse, iterations,
        max_center_correction_m: max_c, max_rotation_correction_deg: max_r,
        points: selected.len(), observations: n_obs,
    };
    // Accept only a real gain: poses that already explain the images to
    // sub-pixel level are kept (a 1% "improvement" there fits noise and made
    // exact poses worse), and the error must fall by at least 20%.
    if initial_rmse < MIN_INITIAL_RMSE_PX {
        out.reason = "ar_poses_already_consistent";
        return out;
    }
    if !final_rmse.is_finite() || final_rmse > initial_rmse * (1.0 - MIN_RELATIVE_GAIN) {
        return out;
    }
    // A correction far beyond the assumed AR uncertainty means the AR poses and
    // the images disagree; keep the AR poses and say so rather than guess.
    if max_c > 8.0 * prior.sigma_center_m || max_r > 8.0 * prior.sigma_rotation_deg {
        out.reason = "correction_exceeds_ar_pose_uncertainty";
        return out;
    }
    out.accepted = true;
    out.reason = "features_refined_ar_poses";
    out.poses = states.into_iter().map(State::to_pose).collect();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn intr() -> Intrinsics {
        Intrinsics { fx: 600.0, fy: 600.0, cx: 320.0, cy: 213.0, width: 640, height: 426, distortion: vec![] }
    }

    fn look_pose(center: Vector3<f64>) -> Pose {
        // Camera looking down +z (OpenCV axes == world axes, translated).
        let mut m = nalgebra::Matrix4::identity();
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&center);
        Pose { world_from_camera: m }
    }

    fn perturb(p: &Pose, dw: Vector3<f64>, dc: Vector3<f64>) -> Pose {
        let r = Rotation3::new(dw).into_inner() * p.rotation();
        let mut m = nalgebra::Matrix4::identity();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&(p.center() + dc));
        Pose { world_from_camera: m }
    }

    #[test]
    fn jitter_is_corrected_and_scale_kept() {
        let i = intr();
        let truth: Vec<Pose> = (0..6).map(|k| look_pose(Vector3::new(k as f64 * 0.08 - 0.2, 0.0, 0.0))).collect();
        let mut points = Vec::new();
        let mut state = 7u64;
        let mut rnd = || { state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5 };
        for _ in 0..150 {
            points.push(Vector3::new(rnd() * 1.2, rnd() * 0.8, 1.2 + rnd() * 0.6));
        }
        let noisy: Vec<Pose> = truth.iter().enumerate().map(|(k, p)| if k == 0 { *p } else {
            {
            // Zero-mean jitter. (A linear drift would be a scale error, which no
            // image-only method can see; the AR prior owns scale.)
            let s = [0.0, 1.0, -1.0, 1.0, -1.0, 0.0][k];
            perturb(p, Vector3::new(0.004, -0.003, 0.002) * s, Vector3::new(0.006, -0.004, 0.003) * s)
        }
        }).collect();
        let cams: Vec<Camera> = noisy.iter().map(|p| Camera { intrinsics: &i, ar_pose: *p }).collect();
        let tracks: Vec<Track> = points.iter().map(|x| Track {
            // Start from the truth point plus a small offset; refinement must not need exact points.
            xyz: x + Vector3::new(0.003, -0.002, 0.004),
            observations: truth.iter().enumerate().filter_map(|(c, p)| {
                let xc = p.rotation().transpose() * (x - p.center());
                let px = i.project_normalized(Vector2::new(xc.x / xc.z, xc.y / xc.z));
                (px.x > 0.0 && px.x < 640.0 && px.y > 0.0 && px.y < 426.0).then_some((c, px))
            }).collect(),
        }).collect();
        let out = refine_poses(&cams, &tracks, &PosePrior::default());
        assert!(out.accepted, "{out:?}");
        assert!(out.final_rmse_px < 0.05 && out.initial_rmse_px > 1.0, "{out:?}");
        // Relative geometry restored: baseline between cameras close to truth.
        let est = (out.poses[5].center() - out.poses[0].center()).norm();
        let tru = (truth[5].center() - truth[0].center()).norm();
        assert!((est - tru).abs() < 0.004, "baseline {est} vs {tru}");
    }
}
