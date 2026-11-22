//! On-device sparse reconstruction from frames with metric AR camera poses,
//! ported from `photo_measure_vision/spatial_reconstruction.py`
//! (`reconstruct_frames(..., pose_source="native")`).
//!
//! The phone's AR session supplies metric poses in one uninterrupted world,
//! so there is no PnP here. The AR poses are refined against image features
//! (`refine.rs`, scale kept), and an optional printed marker checks the AR
//! scale (`scale.rs`).
//! Output is a `diamond-spatial/1` report. Only `points` are released for
//! measurement; `withheld_points` failed multi-view verification.

use std::collections::{BTreeMap, HashMap, HashSet};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use nalgebra::{Matrix3, Vector2, Vector3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::geometry::{median, triangulate_track, Intrinsics, Observation, Pose};
use crate::limits::Profile;
use crate::sensors::{self, DepthSample, FrameSensors, Plane, SensorInputs};
use crate::marker::{self, Detection};
use crate::scale::{self, Reference, SheetReference, SheetView};
use crate::reference as sheet_detector;
use crate::raster::{laplacian_variance, rgb_to_gray};
use crate::refine::{refine_poses, Camera, PosePrior, Track};
use crate::sift::{detect_and_compute, Features, SiftParams};

pub const SCHEMA: &str = "diamond-spatial/1";
pub const ENGINE: &str = "photo-measure-core/0.1.0";
pub const MAX_FRAMES: usize = 30;
pub const MAX_EDGE: u32 = 1600;
pub const MAX_PIXELS: u64 = 50_000_000;
pub const MAX_SECONDS: f64 = 15.0;
pub const POINT_RELATIVE_PRECISION: f64 = 0.02;
pub const POINT_MINIMUM_VIEWS: usize = 3;
pub const POINT_MINIMUM_NEIGHBOURS: usize = 3;

/// One captured frame: RGB8 pixels plus the AR session's camera state.
pub struct Frame {
    pub frame_index: i64,
    pub timestamp_s: f64,
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub intrinsics: Intrinsics,
    /// Row-major OpenCV camera-to-world pose in metres, or `None` when the AR
    /// session reported tracking as unavailable for this frame.
    pub world_from_camera: Option<[[f64; 4]; 4]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    pub max_features: usize,
    pub max_points: usize,
    pub min_parallax_deg: f64,
    pub max_reprojection_px: f64,
    pub match_ratio: f32,
    pub minimum_points: usize,
    /// Upsample before SIFT (OpenCV default). Off cuts SIFT memory ~4x.
    pub sift_upsample: bool,
    /// Bundle-adjust the AR poses against the image features (AR keeps scale).
    pub refine_poses: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { max_features: 1200, max_points: 1500, min_parallax_deg: 1.0, max_reprojection_px: 2.5,
                  match_ratio: 0.72, minimum_points: 25, sift_upsample: true,
                  refine_poses: true }
    }
}

/// The optional scale reference of a request: a printed marker (the original
/// form, `{"dictionary", "marker_id", "side_length_m"}`, unchanged) or a sheet
/// of paper of known size (`{"kind": "sheet", "reference": "us_letter"}`).
/// An object with a `kind` member is a sheet; one without is a marker. Each
/// form rejects unknown members.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum ScaleReference {
    Marker(Reference),
    Sheet(SheetRequest),
}

impl From<Reference> for ScaleReference {
    fn from(r: Reference) -> Self {
        ScaleReference::Marker(r)
    }
}

impl ScaleReference {
    pub fn validate(&self) -> Result<(), String> {
        match self {
            ScaleReference::Marker(r) => r.validate(),
            ScaleReference::Sheet(s) => s.validate(),
        }
    }
}

/// A sheet of paper used as the scale reference. Only the paper sizes the
/// detector finds (`reference::PAPER_REFERENCES`) are accepted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SheetRequest {
    pub reference: sheet_detector::Reference,
}

impl SheetRequest {
    pub fn validate(&self) -> Result<(), String> {
        if sheet_detector::PAPER_REFERENCES.contains(&self.reference) {
            Ok(())
        } else {
            Err(format!("sheet reference must be one of {}", paper_names()))
        }
    }

    /// The sheet's size in metres, short side first.
    pub fn scale_reference(&self) -> SheetReference {
        let (w, h) = self.reference.size_mm();
        SheetReference { reference: self.reference.as_str().into(), width_m: w / 1000.0, height_m: h / 1000.0 }
    }
}

fn paper_names() -> String {
    sheet_detector::PAPER_REFERENCES.iter().map(|r| format!("`{}`", r.as_str())).collect::<Vec<_>>().join(", ")
}

impl Serialize for SheetRequest {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut st = s.serialize_struct("SheetRequest", 2)?;
        st.serialize_field("kind", "sheet")?;
        st.serialize_field("reference", self.reference.as_str())?;
        st.end()
    }
}

impl<'de> Deserialize<'de> for ScaleReference {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawSheet {
            kind: String,
            reference: String,
        }
        let value = Value::deserialize(d)?;
        if !value.is_object() {
            return Err(D::Error::custom("reference must be an object"));
        }
        if value.get("kind").is_none() {
            // The original marker form, with its own unknown-field errors.
            return serde_json::from_value::<Reference>(value).map(ScaleReference::Marker)
                .map_err(|e| D::Error::custom(format!("reference (marker): {e}")));
        }
        if value["kind"] != "sheet" {
            return Err(D::Error::custom(format!(
                "reference kind must be \"sheet\" (omit kind for a printed marker), got {}", value["kind"])));
        }
        let raw: RawSheet = serde_json::from_value(value)
            .map_err(|e| D::Error::custom(format!("reference (sheet): {e}")))?;
        debug_assert_eq!(raw.kind, "sheet");
        let found = sheet_detector::PAPER_REFERENCES.iter().find(|r| r.as_str() == raw.reference);
        match found {
            Some(&reference) => Ok(ScaleReference::Sheet(SheetRequest { reference })),
            None => Err(D::Error::custom(format!(
                "reference (sheet): unknown sheet `{}`, expected one of {}", raw.reference, paper_names()))),
        }
    }
}

/// One frame's sheet detection for the scale check (pixels freed afterwards).
struct SheetSeen {
    found: bool,
    /// Detector-convention corners when the detection matched the requested sheet.
    matched: Option<[[f64; 2]; 4]>,
    refusal: Option<String>,
}

/// Find the requested sheet in one frame and decide whether it is that sheet,
/// using the frame's calibration (corners undistorted for the shape test).
fn detect_sheet(frame: &Frame, sheet: &SheetRequest) -> SheetSeen {
    let missed = |found: bool, why: String| SheetSeen { found, matched: None, refusal: Some(why) };
    let detection = match sheet_detector::detect_paper(&frame.rgb, frame.width, frame.height,
                                                       &sheet_detector::DetectOptions::default()) {
        Ok(Some(d)) => d,
        Ok(None) => return missed(false, "no_sheet_found".into()),
        Err(e) => return missed(false, e.0),
    };
    let k = &frame.intrinsics;
    let mut shape = detection.clone();
    if k.distortion.iter().any(|&v| v != 0.0) {
        for c in shape.corners.iter_mut() {
            // Detector pixel i covers [i, i+1]; the calibration's pixel centres are integers.
            let Some(n) = k.undistort(Vector2::new(c[0] - 0.5, c[1] - 0.5)) else {
                return missed(true, "corner_outside_calibration".into());
            };
            *c = [n.x * k.fx + k.cx + 0.5, n.y * k.fy + k.cy + 0.5];
        }
    }
    let camera = sheet_detector::CameraIntrinsics { fx: k.fx, fy: k.fy, cx: k.cx + 0.5, cy: k.cy + 0.5,
                                                    width: k.width as f64, height: k.height as f64 };
    match sheet_detector::match_reference_among(&shape, Some(&camera), &[sheet.reference]) {
        Ok(Ok(m)) if m.reference == sheet.reference => SheetSeen { found: true, matched: Some(detection.corners), refusal: None },
        Ok(Ok(m)) => missed(true, format!("matched {}", m.reference.as_str())),
        Ok(Err(no)) => missed(true, no.reason),
        Err(e) => missed(true, e.0),
    }
}

#[derive(Debug)]
pub struct InputError(pub String);

impl std::fmt::Display for InputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InputError {}

struct Prepared {
    frame_id: i64,
    frame: Frame,
    pose: Option<Pose>,
    keypoints: Vec<Vector2<f64>>,
    features: Features,
    sharpness: f64,
    raster_sha256: String,
    pose_refined: bool,
    markers: Vec<Detection>,
    /// Sheet detection, only with a sheet reference.
    sheet: Option<SheetSeen>,
    /// RGB at each keypoint (nearest pixel); the frame's pixels are released
    /// after preparation to bound memory on phones.
    colors: Vec<[u8; 3]>,
}

fn validate(frames: &[Frame], options: &Options) -> Result<(), InputError> {
    let fail = |m: &str| Err(InputError(m.into()));
    if !(2..=MAX_FRAMES).contains(&frames.len()) {
        return fail("3D capture requires 2 to 30 frames");
    }
    if !(100..=2500).contains(&options.max_features) || !(25..=5000).contains(&options.max_points)
        || !(5..=options.max_points).contains(&options.minimum_points)
        || !(0.5..=15.0).contains(&options.min_parallax_deg)
        || !(0.2..=5.0).contains(&options.max_reprojection_px)
        || !(0.4..=0.85).contains(&options.match_ratio) {
        return fail("reconstruction options are outside their supported ranges");
    }
    let (mut last_index, mut last_t, mut pixels) = (-1i64, -1.0f64, 0u64);
    let first_t = frames[0].timestamp_s;
    for f in frames {
        if f.frame_index <= last_index {
            return fail("frame_index must be a strictly increasing nonnegative integer");
        }
        if !f.timestamp_s.is_finite() || f.timestamp_s < 0.0 || f.timestamp_s <= last_t {
            return fail("timestamps must be finite, nonnegative and strictly increasing");
        }
        if f.timestamp_s - first_t > MAX_SECONDS + 1e-9 {
            return fail("3D frames must span no more than 15 seconds");
        }
        if f.width.min(f.height) < 32 || f.width.max(f.height) > MAX_EDGE {
            return fail("3D frames must be from 32 to 1600 pixels per side");
        }
        if f.rgb.len() != f.width as usize * f.height as usize * 3 {
            return fail("frame pixels must be RGB8 rows of exactly width x height");
        }
        pixels += f.width as u64 * f.height as u64;
        if pixels > MAX_PIXELS {
            return fail("3D capture exceeds the 50-megapixel aggregate budget");
        }
        f.intrinsics.validate().map_err(InputError)?;
        if f.intrinsics.width != f.width || f.intrinsics.height != f.height {
            return fail("every frame requires calibration for its exact working raster");
        }
        last_index = f.frame_index;
        last_t = f.timestamp_s;
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Squared L2 distance between two 128-float descriptors, written with eight
/// independent accumulators so the compiler vectorises it (NEON / SSE).
#[inline]
fn dist2(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    for (ca, cb) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for k in 0..8 {
            let e = ca[k] - cb[k];
            acc[k] += e * e;
        }
    }
    acc.iter().sum()
}

/// Best and second-best squared distances from each query row to `dst`.
fn two_nearest(src: &Features, dst: &Features) -> Vec<(usize, f32, f32)> {
    range_iter!(0..src.keypoints.len()).map(|i| {
        let q = src.descriptor(i);
        let (mut best, mut second, mut best_j) = (f32::INFINITY, f32::INFINITY, usize::MAX);
        for j in 0..dst.keypoints.len() {
            let d = dist2(q, dst.descriptor(j));
            if d < best {
                second = best;
                best = d;
                best_j = j;
            } else if d < second {
                second = d;
            }
        }
        (best_j, best, second)
    }).collect()
}

/// Brute-force L2 2-NN with Lowe's ratio test in both directions; keeps
/// mutual best matches sorted by distance (OpenCV `BFMatcher(NORM_L2).knnMatch`).
fn mutual_matches(a: &Features, b: &Features, ratio: f32) -> Vec<(usize, usize, f32)> {
    if a.keypoints.len() < 2 || b.keypoints.len() < 2 {
        return Vec::new();
    }
    let accept = |nn: Vec<(usize, f32, f32)>| -> Vec<Option<(usize, f32)>> {
        nn.into_iter().map(|(j, best, second)| {
            let (best, second) = (best.sqrt(), second.sqrt());
            (best < ratio * second).then_some((j, best))
        }).collect()
    };
    let forward = accept(two_nearest(a, b));
    let reverse = accept(two_nearest(b, a));
    let mut pairs: Vec<(usize, usize, f32)> = forward.into_iter().enumerate()
        .filter_map(|(i, m)| m.map(|(j, d)| (i, j, d)))
        .filter(|&(i, j, _)| reverse[j].is_some_and(|(back, _)| back == i))
        .collect();
    pairs.sort_by(|x, y| x.2.total_cmp(&y.2).then(x.0.cmp(&y.0)));
    pairs
}

/// Mutual matches are computed once per frame pair and shared by the
/// rotation test and track building.
struct MatchCache<'a> {
    frames: &'a [Prepared],
    ratio: f32,
    cache: std::cell::RefCell<HashMap<(usize, usize), std::rc::Rc<Vec<(usize, usize, f32)>>>>,
}

impl<'a> MatchCache<'a> {
    fn get(&self, i: usize, j: usize) -> std::rc::Rc<Vec<(usize, usize, f32)>> {
        if let Some(v) = self.cache.borrow().get(&(i, j)) {
            return v.clone();
        }
        let v = std::rc::Rc::new(mutual_matches(&self.frames[i].features, &self.frames[j].features, self.ratio));
        self.cache.borrow_mut().insert((i, j), v.clone());
        v
    }
}

fn skew(t: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -t.z, t.y, t.z, 0.0, -t.x, -t.y, t.x, 0.0)
}

fn epipolar_filter(first: &Prepared, second: &Prepared, pairs: Vec<(usize, usize, f32)>) -> Vec<(usize, usize, f32)> {
    let (Some(pa), Some(pb)) = (&first.pose, &second.pose) else { return pairs };
    let transform = pb.world_from_camera.try_inverse().unwrap() * pa.world_from_camera;
    let translation: Vector3<f64> = transform.fixed_view::<3, 1>(0, 3).into();
    if translation.norm() < 1e-6 {
        return pairs;
    }
    let rotation: Matrix3<f64> = transform.fixed_view::<3, 3>(0, 0).into();
    let essential = skew(&translation) * rotation;
    let focal_a = first.frame.intrinsics.fx.max(first.frame.intrinsics.fy);
    let focal_b = second.frame.intrinsics.fx.max(second.frame.intrinsics.fy);
    pairs.into_iter().filter(|&(i, j, _)| {
        let (Some(na), Some(nb)) = (first.frame.intrinsics.undistort(first.keypoints[i]),
                                    second.frame.intrinsics.undistort(second.keypoints[j])) else { return false };
        let ra = Vector3::new(na.x, na.y, 1.0);
        let rb = Vector3::new(nb.x, nb.y, 1.0);
        let line_b = essential * ra;
        let line_a = essential.transpose() * rb;
        let residual = rb.dot(&line_b).abs();
        let da = residual / line_a.xy().norm().max(1e-12) * focal_a;
        let db = residual / line_b.xy().norm().max(1e-12) * focal_b;
        da.max(db) <= 2.5
    }).collect()
}

/// Deterministic xorshift64* for the rotation test's random triples.
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) % n as u64) as usize
    }
    fn triple(&mut self, n: usize) -> [usize; 3] {
        loop {
            let t = [self.below(n), self.below(n), self.below(n)];
            if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                return t;
            }
        }
    }
}

/// Can the image motion between sampled frame pairs be explained by camera
/// rotation alone? Independent of the poses: translation must be visible in
/// the images themselves before any triangulation is trusted.
fn rotation_explanation(matches: &MatchCache) -> Value {
    let frames = matches.frames;
    let n = frames.len();
    let count = n.min(5);
    let mut indices: Vec<usize> = (0..count).map(|k| {
        if count == 1 { 0 } else { ((k as f64) * (n - 1) as f64 / (count - 1) as f64) as usize }
    }).collect();
    indices.dedup();
    let mut rng = Rng(71);
    let mut evaluations = Vec::new();
    for (a_pos, &ia) in indices.iter().enumerate() {
        for &ib in &indices[a_pos + 1..] {
            let (first, second) = (&frames[ia], &frames[ib]);
            let pairs = matches.get(ia, ib);
            if pairs.len() < 20 {
                continue;
            }
            let pa: Vec<Vector2<f64>> = pairs.iter().map(|p| first.keypoints[p.0]).collect();
            let pb: Vec<Vector2<f64>> = pairs.iter().map(|p| second.keypoints[p.1]).collect();
            let coverage = |pts: &[Vector2<f64>], f: &Frame| {
                let (mut lo, mut hi) = (Vector2::repeat(f64::INFINITY), Vector2::repeat(f64::NEG_INFINITY));
                for p in pts { lo = lo.inf(p); hi = hi.sup(p); }
                (hi.x - lo.x) * (hi.y - lo.y) / (f.width as f64 * f.height as f64)
            };
            let cov = coverage(&pa, &first.frame).min(coverage(&pb, &second.frame));
            if cov < 0.05 {
                continue;
            }
            let rays = |pts: &[Vector2<f64>], f: &Frame| -> Option<Vec<(Vector3<f64>, Vector2<f64>)>> {
                pts.iter().map(|p| f.intrinsics.undistort(*p).map(|nrm| (Vector3::new(nrm.x, nrm.y, 1.0).normalize(), nrm))).collect()
            };
            let (Some(ra), Some(rb)) = (rays(&pa, &first.frame), rays(&pb, &second.frame)) else { continue };
            let focal = Vector2::new(second.frame.intrinsics.fx, second.frame.intrinsics.fy);
            let fit = |chosen: &[usize], weights: Option<&[f64]>| -> Matrix3<f64> {
                let mut h = Matrix3::zeros();
                for (k, &c) in chosen.iter().enumerate() {
                    let w = weights.map_or(1.0, |w| w[k]);
                    h += ra[c].0 * (rb[c].0 * w).transpose();
                }
                let svd = h.svd(true, true);
                let (u, vt) = (svd.u.unwrap(), svd.v_t.unwrap());
                let mut adj = Matrix3::identity();
                adj[(2, 2)] = (vt.transpose() * u.transpose()).determinant();
                vt.transpose() * adj * u.transpose()
            };
            let errors = |rot: &Matrix3<f64>| -> Vec<f64> {
                ra.iter().zip(&rb).map(|((a, _), (_, nb))| {
                    let p = rot * a;
                    if p.z <= 0.0 { return 1e6 }
                    let e = ((Vector2::new(p.x / p.z, p.y / p.z) - nb).component_mul(&focal)).norm();
                    if e.is_finite() { e } else { 1e6 }
                }).collect()
            };
            let all: Vec<usize> = (0..pairs.len()).collect();
            let mut choices = vec![all.clone()];
            for _ in 0..32 {
                choices.push(rng.triple(pairs.len()).to_vec());
            }
            let mut best: Option<(Matrix3<f64>, (usize, f64))> = None;
            for chosen in &choices {
                let rot = fit(chosen, None);
                let mut e = errors(&rot);
                let inliers = e.iter().filter(|v| **v <= 1.5).count();
                let key = (inliers, -median(&mut e));
                if best.as_ref().is_none_or(|b| key.0 > b.1 .0 || (key.0 == b.1 .0 && key.1 > b.1 .1)) {
                    best = Some((rot, key));
                }
            }
            let mut rot = best.unwrap().0;
            for _ in 0..4 {
                let e = errors(&rot);
                let w: Vec<f64> = e.iter().map(|v| (1.5 / v.max(1e-8)).min(1.0)).collect();
                rot = fit(&all, Some(&w));
            }
            let mut e = errors(&rot);
            let fraction = e.iter().filter(|v| **v <= 1.5).count() as f64 / e.len() as f64;
            let med = median(&mut e);
            let p90 = percentile(&e, 90.0);
            let explains = med <= 0.7 && fraction >= 0.85 && p90 <= 2.0;
            evaluations.push(json!({
                "frame_ids": [first.frame_id, second.frame_id], "correspondences": pairs.len(),
                "image_coverage_fraction": cov, "median_rotation_residual_px": med,
                "rotation_inlier_fraction": fraction, "rotation_residual_p90_px": p90,
                "explained_by_rotation_only": explains }));
        }
    }
    let non_rotation = evaluations.iter().filter(|e| e["explained_by_rotation_only"] == false).count();
    let required = if evaluations.is_empty() { 1 } else { evaluations.len().min(2) };
    json!({
        "adequate_pair_count": evaluations.len(), "translation_evidence_pairs": non_rotation,
        "rotation_only_explains_motion": !evaluations.is_empty() && non_rotation == 0,
        "required_translation_evidence_pairs": required,
        "translation_observed": non_rotation >= required,
        "method": "robust_rotation_fit_to_calibrated_matched_rays_independent_of_marker_pose",
        "pairs": evaluations,
    })
}

/// `values` must already be sorted ascending (numpy linear percentile).
fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q / 100.0 * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// Merge mutual matches into tracks with at most one observation per frame.
fn build_tracks(matches: &MatchCache) -> (Vec<Vec<(usize, usize)>>, usize, usize) {
    let frames = matches.frames;
    let n = frames.len();
    let mut pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| ((i + 1)..n.min(i + 4)).map(move |j| (i, j))).collect();
    if n > 4 {
        pairs.extend([(0, n / 2), (0, n - 1), (n / 2, n - 1)]);
    }
    pairs.sort();
    pairs.dedup();
    let mut parent: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    let mut members: HashMap<(usize, usize), HashSet<usize>> = HashMap::new();
    fn find(parent: &mut HashMap<(usize, usize), (usize, usize)>, members: &mut HashMap<(usize, usize), HashSet<usize>>,
            node: (usize, usize)) -> (usize, usize) {
        if !parent.contains_key(&node) {
            parent.insert(node, node);
            members.insert(node, HashSet::from([node.0]));
        }
        let mut root = node;
        while parent[&root] != root {
            root = parent[&root];
        }
        let mut cur = node;
        while parent[&cur] != root {
            let next = parent[&cur];
            parent.insert(cur, root);
            cur = next;
        }
        root
    }
    let mut match_count = 0;
    for &(i, j) in &pairs {
        let filtered = epipolar_filter(&frames[i], &frames[j], matches.get(i, j).as_ref().clone());
        match_count += filtered.len();
        for (a, b, _) in filtered {
            let ra = find(&mut parent, &mut members, (i, a));
            let rb = find(&mut parent, &mut members, (j, b));
            if ra == rb || !members[&ra].is_disjoint(&members[&rb]) {
                continue;
            }
            let (big, small) = if members[&ra].len() < members[&rb].len() { (rb, ra) } else { (ra, rb) };
            parent.insert(small, big);
            let moved = members.remove(&small).unwrap();
            members.get_mut(&big).unwrap().extend(moved);
        }
    }
    let nodes: Vec<(usize, usize)> = parent.keys().cloned().collect();
    let mut groups: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    for node in nodes {
        let root = find(&mut parent, &mut members, node);
        groups.entry(root).or_default().push(node);
    }
    let mut tracks: Vec<Vec<(usize, usize)>> = groups.into_values().filter(|t| t.len() >= 2)
        .map(|mut t| { t.sort(); t }).collect();
    tracks.sort_by(|a, b| b.len().cmp(&a.len()).then(a[0].cmp(&b[0])));
    (tracks, match_count, pairs.len())
}

struct Point {
    id: String,
    xyz: Vector3<f64>,
    observations: Vec<(i64, Vector2<f64>)>,
    rmse: f64,
    parallax: f64,
    color: [u8; 3],
}

fn verify(points: Vec<Point>, frames: &HashMap<i64, &Prepared>) -> (Vec<(Point, Value)>, Vec<(Point, Value)>) {
    let (mut verified, mut withheld) = (Vec::new(), Vec::new());
    let xyz: Vec<Vector3<f64>> = points.iter().map(|p| p.xyz).collect();
    // Spatial hash for the neighbour count: cell = smallest search radius.
    let ranges: Vec<f64> = points.iter().map(|p| {
        let mut d: Vec<f64> = p.observations.iter()
            .map(|(fid, _)| (p.xyz - frames[fid].pose.as_ref().unwrap().center()).norm()).collect();
        median(&mut d)
    }).collect();
    for (k, point) in points.into_iter().enumerate() {
        let radius = POINT_RELATIVE_PRECISION * ranges[k];
        let neighbours = xyz.iter().enumerate()
            .filter(|(j, q)| *j != k && (*q - point.xyz).norm() <= radius).count();
        let focal = point.observations.iter()
            .map(|(fid, _)| { let i = &frames[fid].frame.intrinsics; i.fx.max(i.fy) })
            .fold(0.0, f64::max);
        let required = (1.0 / (focal * POINT_RELATIVE_PRECISION)).to_degrees();
        let mut reasons = Vec::new();
        if point.observations.len() < POINT_MINIMUM_VIEWS { reasons.push("fewer_than_three_views") }
        if point.parallax < required { reasons.push("parallax_below_precision_target") }
        if neighbours < POINT_MINIMUM_NEIGHBOURS { reasons.push("no_neighbouring_surface_points") }
        let support = json!({
            "views": point.observations.len(), "range_m": ranges[k], "required_parallax_deg": required,
            "neighbours_within_precision": neighbours, "relative_precision": POINT_RELATIVE_PRECISION,
            "verified": reasons.is_empty(), "withheld_reasons": reasons });
        if reasons.is_empty() { verified.push((point, support)) } else { withheld.push((point, support)) }
    }
    (verified, withheld)
}

fn point_json(p: &Point, support: Value) -> Value {
    json!({
        "point_id": p.id, "point_world_m": [p.xyz.x, p.xyz.y, p.xyz.z],
        "observations": p.observations.iter().map(|(f, px)| json!({"frame_id": f, "pixel": [px.x, px.y]})).collect::<Vec<_>>(),
        "reprojection_rmse_px": p.rmse, "max_parallax_deg": p.parallax,
        "color_rgb": p.color, "measurement_basis": "calibrated_multiview_triangulation",
        "support": support,
    })
}

fn triangulate_all(prepared: &[Prepared], tracks: &[Vec<(usize, usize)>], options: &Options)
                   -> (Vec<Point>, BTreeMap<&'static str, usize>) {
    let mut rejected: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut points = Vec::new();
    for (index, track) in tracks.iter().take(options.max_points * 3).enumerate() {
        let obs: Vec<Observation> = track.iter().filter_map(|&(fi, ki)| {
            let f = &prepared[fi];
            f.pose.as_ref().map(|pose| Observation { frame_id: f.frame_id, pixel: f.keypoints[ki],
                                                      intrinsics: &f.frame.intrinsics, pose })
        }).collect();
        if obs.len() < 2 {
            *rejected.entry("insufficient_registered_observations").or_default() += 1;
            continue;
        }
        match triangulate_track(&obs, options.min_parallax_deg, options.max_reprojection_px, 2, 1000.0) {
            Ok(t) => {
                let kept: HashSet<i64> = t.frame_ids.iter().cloned().collect();
                let mut observations = Vec::new();
                let mut colors: [Vec<f64>; 3] = Default::default();
                for &(fi, ki) in track {
                    let f = &prepared[fi];
                    if f.pose.is_none() || !kept.contains(&f.frame_id) { continue }
                    let px = f.keypoints[ki];
                    observations.push((f.frame_id, px));
                    for c in 0..3 { colors[c].push(f.colors[ki][c] as f64) }
                }
                let color = [0, 1, 2].map(|c| median(&mut colors[c]) as u8);
                points.push(Point { id: format!("p{index}"), xyz: t.point, observations,
                                    rmse: t.reprojection_rmse_px, parallax: t.max_parallax_deg, color });
                if points.len() >= options.max_points { break }
            }
            Err(r) => *rejected.entry(r.as_str()).or_default() += 1,
        }
    }
    (points, rejected)
}

/// Reconstruct visible surface points in metres from AR-posed frames.
pub fn reconstruct_native(frames: Vec<Frame>, world_id: &str, options: &Options) -> Result<Value, InputError> {
    reconstruct_native_with_reference(frames, world_id, options, None)
}

/// As `reconstruct_native`, plus an optional printed reference marker whose
/// known size checks the AR session's metric scale.
pub fn reconstruct_native_with_reference(frames: Vec<Frame>, world_id: &str, options: &Options,
                                         reference: Option<&Reference>) -> Result<Value, InputError> {
    reconstruct_native_with_inputs(frames, world_id, options, reference, &SensorInputs::default(), None)
}

/// As `reconstruct_native_with_inputs`, with either form of scale reference
/// (printed marker or sheet of paper; see [`ScaleReference`]).
pub fn reconstruct_native_with_scale_reference(frames: Vec<Frame>, world_id: &str, options: &Options,
                                               reference: Option<&ScaleReference>, sensor_inputs: &SensorInputs,
                                               profile: Option<Profile>) -> Result<Value, InputError> {
    reconstruct(frames, world_id, options, reference, sensor_inputs, profile)
}

/// Check the optional profile and sensor inputs against the frames' rasters.
/// With no profile and empty `sensors` this accepts everything.
pub fn validate_sensor_inputs(rasters: &[&Intrinsics], frame_indices: &[i64], sensors: &SensorInputs,
                              profile: Option<Profile>) -> Result<(), InputError> {
    if let Some(p) = profile {
        let dims: Vec<(u32, u32)> = rasters.iter().map(|i| (i.width, i.height)).collect();
        p.check(&dims).map_err(InputError)?;
    }
    if !sensors.frames.is_empty() && sensors.frames.len() != rasters.len() {
        return Err(InputError("sensor inputs need one entry per frame".into()));
    }
    for (k, s) in sensors.frames.iter().enumerate() {
        sensors::validate_frame(s, rasters[k], &format!("frame_index {}", frame_indices[k])).map_err(InputError)?;
    }
    if let Some(planes) = &sensors.planes {
        sensors::validate_planes(planes).map_err(InputError)?;
    }
    Ok(())
}

/// As `reconstruct_native_with_reference`, plus optional phone-sensor inputs
/// (gravity, depth samples, planes; see `sensors`) and a request profile.
/// With no profile and empty `sensors` the report is exactly the same as
/// `reconstruct_native_with_reference`'s.
pub fn reconstruct_native_with_inputs(frames: Vec<Frame>, world_id: &str, options: &Options,
                                      reference: Option<&Reference>, sensor_inputs: &SensorInputs,
                                      profile: Option<Profile>) -> Result<Value, InputError> {
    let reference = reference.cloned().map(ScaleReference::Marker);
    reconstruct(frames, world_id, options, reference.as_ref(), sensor_inputs, profile)
}

fn reconstruct(frames: Vec<Frame>, world_id: &str, options: &Options, reference: Option<&ScaleReference>,
               sensor_inputs: &SensorInputs, profile: Option<Profile>) -> Result<Value, InputError> {
    {
        let rasters: Vec<&Intrinsics> = frames.iter().map(|f| &f.intrinsics).collect();
        let indices: Vec<i64> = frames.iter().map(|f| f.frame_index).collect();
        validate_sensor_inputs(&rasters, &indices, sensor_inputs, profile)?;
    }
    validate(&frames, options)?;
    if let Some(r) = reference {
        r.validate().map_err(InputError)?;
    }
    if world_id.is_empty() || world_id.len() > 128 {
        return Err(InputError("native frames require a nonempty bounded world_id".into()));
    }
    let marker_reference = match reference { Some(ScaleReference::Marker(r)) => Some(r), _ => None };
    let sheet_reference = match reference { Some(ScaleReference::Sheet(s)) => Some(s), _ => None };
    let sift = SiftParams { n_features: options.max_features, upsample: options.sift_upsample, ..SiftParams::default() };
    let mut prepared = Vec::with_capacity(frames.len());
    for frame in frames {
        let pose = match &frame.world_from_camera {
            Some(rows) => Some(Pose::from_rows(rows).map_err(InputError)?),
            None => None,
        };
        let (w, h) = (frame.width as usize, frame.height as usize);
        let gray = rgb_to_gray(&frame.rgb, w, h);
        let features = detect_and_compute(&gray, w, h, &sift);
        let markers = if marker_reference.is_some() { marker::detect(&gray, w, h) } else { Vec::new() };
        let sharpness = laplacian_variance(&gray, w, h);
        drop(gray);
        let colors = features.keypoints.iter().map(|k| {
            let x = ((k.x as f64).round() as isize).clamp(0, w as isize - 1) as usize;
            let y = ((k.y as f64).round() as isize).clamp(0, h as isize - 1) as usize;
            let o = (y * w + x) * 3;
            [frame.rgb[o], frame.rgb[o + 1], frame.rgb[o + 2]]
        }).collect();
        let raster_sha256 = sha256_hex(&frame.rgb);
        // The sheet detector downscales internally; it runs while this frame's pixels are held.
        let sheet = sheet_reference.map(|s| detect_sheet(&frame, s));
        let mut frame = frame;
        frame.rgb = Vec::new();
        let keypoints = features.keypoints.iter().map(|k| Vector2::new(k.x as f64, k.y as f64)).collect();
        prepared.push(Prepared {
            frame_id: frame.frame_index, sharpness,
            raster_sha256, pose_refined: false, pose, keypoints, features, frame, markers, sheet, colors,
        });
    }
    let cache = MatchCache { frames: &prepared, ratio: options.match_ratio, cache: Default::default() };
    let motion = rotation_explanation(&cache);
    let (mut tracks, mut match_count, pair_count) = build_tracks(&cache);
    // Raw (pre-epipolar) matches do not depend on poses: keep them so tracks
    // can be rebuilt with refined poses without matching again.
    let raw_matches = cache.cache.into_inner();
    let mut prepared = prepared;
    let translation_observed = motion["translation_observed"] == true;
    let (mut points, mut rejected) = if translation_observed {
        triangulate_all(&prepared, &tracks, options)
    } else {
        (Vec::new(), BTreeMap::from([("no_independent_translation_evidence", tracks.len())]))
    };
    let mut refinement = json!({"attempted": false, "accepted": false,
        "reason": if options.refine_poses { "no_translation_evidence" } else { "disabled" }});
    if translation_observed && options.refine_poses {
        let registered: Vec<usize> = (0..prepared.len()).filter(|&i| prepared[i].pose.is_some()).collect();
        let slot: HashMap<i64, usize> = registered.iter().enumerate().map(|(k, &i)| (prepared[i].frame_id, k)).collect();
        let cams: Vec<Camera> = registered.iter().map(|&i| Camera {
            intrinsics: &prepared[i].frame.intrinsics, ar_pose: prepared[i].pose.unwrap() }).collect();
        let refine_tracks: Vec<Track> = points.iter().map(|p| Track { xyz: p.xyz,
            observations: p.observations.iter().map(|(f, px)| (slot[f], *px)).collect() }).collect();
        let out = refine_poses(&cams, &refine_tracks, &PosePrior::default());
        drop(cams);
        refinement = json!({"attempted": true, "accepted": out.accepted, "reason": out.reason,
            "method": "bundle_adjustment_with_ar_pose_prior",
            "prior_sigma_center_m": PosePrior::default().sigma_center_m,
            "prior_sigma_rotation_deg": PosePrior::default().sigma_rotation_deg,
            "points": out.points, "observations": out.observations, "iterations": out.iterations,
            "initial_reprojection_rmse_px": out.initial_rmse_px, "final_reprojection_rmse_px": out.final_rmse_px,
            "max_center_correction_m": out.max_center_correction_m,
            "max_rotation_correction_deg": out.max_rotation_correction_deg});
        if out.accepted {
            for (k, &i) in registered.iter().enumerate() {
                prepared[i].pose = Some(out.poses[k]);
                prepared[i].pose_refined = true;
            }
            // The epipolar gate used the unrefined AR poses (0.5 deg is ~5 px at
            // f=600, twice the gate), discarding true matches: rebuild tracks.
            let cache = MatchCache { frames: &prepared, ratio: options.match_ratio,
                                     cache: std::cell::RefCell::new(raw_matches) };
            let (rebuilt, count, _) = build_tracks(&cache);
            drop(cache);
            refinement["tracks_before_rebuild"] = tracks.len().into();
            refinement["tracks_after_rebuild"] = rebuilt.len().into();
            (tracks, match_count) = (rebuilt, count);
            (points, rejected) = triangulate_all(&prepared, &tracks, options);
        }
    }
    let triangulated = points.len();
    let by_id: HashMap<i64, &Prepared> = prepared.iter().map(|p| (p.frame_id, p)).collect();
    let (verified, withheld) = verify(points, &by_id);

    let positions: Vec<Vector3<f64>> = prepared.iter().filter_map(|p| p.pose.map(|q| q.center())).collect();
    let baseline = positions.iter().flat_map(|a| positions.iter().map(move |b| (a - b).norm())).fold(0.0, f64::max);
    let minimum_baseline = 0.01;
    let scale_check = match reference {
        Some(ScaleReference::Marker(r)) => {
            let views: Vec<scale::View> = prepared.iter().map(|p| scale::View { frame_id: p.frame_id,
                intrinsics: &p.frame.intrinsics, pose: p.pose.as_ref(), detections: &p.markers }).collect();
            scale::check(&views, r, options.min_parallax_deg)
        }
        Some(ScaleReference::Sheet(s)) => {
            let views: Vec<SheetView> = prepared.iter().map(|p| SheetView { frame_id: p.frame_id,
                intrinsics: &p.frame.intrinsics, pose: p.pose.as_ref(),
                corners: p.sheet.as_ref().and_then(|d| d.matched) }).collect();
            let mut out = scale::check_sheet(&views, &s.scale_reference(), options.min_parallax_deg);
            out["detections"] = prepared.iter().map(|p| {
                let d = p.sheet.as_ref().expect("sheet detection runs for every frame with a sheet reference");
                json!({"frame_id": p.frame_id, "found": d.found, "matched": d.matched.is_some(), "refusal": d.refusal})
            }).collect::<Vec<_>>().into();
            out
        }
        None => json!({"verdict": "not_requested"}),
    };
    let scale_disagrees = scale_check["verdict"] == "inconsistent";
    let sufficient = positions.len() >= 2 && baseline >= minimum_baseline
        && verified.len() >= options.minimum_points && translation_observed && !scale_disagrees;
    let mut reasons = Vec::new();
    if positions.len() < 2 { reasons.push("insufficient_registered_views") }
    if baseline < minimum_baseline { reasons.push("insufficient_camera_translation") }
    if triangulated < options.minimum_points { reasons.push("insufficient_triangulated_surface_points") }
    else if verified.len() < options.minimum_points { reasons.push("insufficient_verified_surface_points") }
    if motion["rotation_only_explains_motion"] == true { reasons.push("image_motion_explained_by_camera_rotation") }
    else if !translation_observed { reasons.push("insufficient_independent_translation_evidence") }
    if scale_disagrees { reasons.push("ar_scale_disagrees_with_reference") }
    let guidance = if scale_disagrees && sheet_reference.is_some() {
        "Retake: the AR session's scale disagrees with the sheet of paper. Restart tracking, move slowly, and keep the whole sheet in view."
    } else if scale_disagrees {
        "Retake: the AR session's scale disagrees with the printed marker. Restart tracking, move slowly, and keep the marker in view."
    } else if sufficient {
        "Review visible surface coverage and capture another view for any unobserved feature."
    } else {
        "Retake: move sideways around the item, keep the scene still, and include textured surfaces."
    };
    let mut withheld_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (_, s) in &withheld {
        for r in s["withheld_reasons"].as_array().unwrap() {
            *withheld_counts.entry(r.as_str().unwrap().to_string()).or_default() += 1;
        }
    }
    // Optional sensor cross-checks; absent inputs leave the report unchanged.
    let sensor_analysis = (!sensor_inputs.is_empty()).then(|| {
        let views: Vec<sensors::FrameView> = prepared.iter().enumerate().map(|(i, p)| sensors::FrameView {
            frame_id: p.frame_id, intrinsics: &p.frame.intrinsics, pose: p.pose.as_ref(),
            sensors: sensor_inputs.frames.get(i) }).collect();
        let points: Vec<sensors::PointView> = verified.iter().map(|(p, _)| sensors::PointView {
            xyz: p.xyz, observations: &p.observations, reprojection_rmse_px: p.rmse,
            max_parallax_deg: p.parallax }).collect();
        sensors::analyze(&views, &points, sensor_inputs.planes.as_deref())
    });
    let mut point_fields = sensor_analysis.as_ref().map(|a| a.point_fields.clone()).unwrap_or_default().into_iter();
    let points_json: Vec<Value> = verified.iter().map(|(p, s)| {
        let mut v = point_json(p, s.clone());
        if let (Some(extra), Value::Object(obj)) = (point_fields.next(), &mut v) {
            obj.extend(extra);
        }
        v
    }).collect();
    let mut parallax: Vec<f64> = verified.iter().map(|(p, _)| p.parallax).collect();
    let mut errors: Vec<f64> = verified.iter().map(|(p, _)| p.rmse).collect();
    let frames_json: Vec<Value> = prepared.iter().map(|p| json!({
        "frame_id": p.frame_id, "frame_index": p.frame.frame_index, "timestamp_s": p.frame.timestamp_s,
        "width": p.frame.width, "height": p.frame.height, "intrinsics": p.frame.intrinsics,
        "working_raster_sha256": p.raster_sha256,
        "pose_status": if p.pose.is_some() { "registered" } else { "tracking_unavailable" },
        "pose_source": if p.pose.is_some() { Value::from("native_metric_pose") } else { Value::Null },
        "world_from_camera": p.pose.map(|q| q.rows()), "pose_refined": p.pose_refined,
        "feature_count": p.keypoints.len(), "sharpness_variance": p.sharpness,
    })).collect();
    let mut report = json!({
        "schema_version": SCHEMA, "engine": ENGINE,
        "status": if sufficient { "reconstructed" } else { "retake" },
        "mode": "spatial_inspection", "units": "m", "world_id": world_id,
        "world_coordinate_convention": "host_world_opencv_camera_axes",
        "camera_coordinate_convention": "opencv_x_right_y_down_z_forward",
        "pose_source": "native", "reference": reference.map(|r| json!(r)).unwrap_or(Value::Null),
        "scale_source": "native_metric_pose",
        "frames": frames_json,
        "points": points_json,
        "withheld_points": withheld.into_iter().map(|(p, s)| point_json(&p, s)).collect::<Vec<_>>(),
        "quality": {
            "registered_frame_count": positions.len(), "input_frame_count": prepared.len(),
            "reference_frame_count": 0, "pnp_frame_count": 0,
            "translation_baseline_m": baseline, "minimum_translation_baseline_m": minimum_baseline,
            "triangulated_point_count": triangulated,
            "verified_point_count": parallax.len(), "withheld_point_count": triangulated - parallax.len(),
            "point_verification": {
                "method": "views_parallax_and_neighbour_support", "relative_precision": POINT_RELATIVE_PRECISION,
                "minimum_views": POINT_MINIMUM_VIEWS, "minimum_neighbours": POINT_MINIMUM_NEIGHBOURS,
                "withheld_reason_counts": withheld_counts },
            "candidate_track_count": tracks.len(), "matched_feature_pairs": match_count,
            "evaluated_frame_pairs": pair_count,
            "median_parallax_deg": if parallax.is_empty() { Value::Null } else { median(&mut parallax).into() },
            "minimum_parallax_deg": options.min_parallax_deg,
            "median_reprojection_rmse_px": if errors.is_empty() { Value::Null } else { median(&mut errors).into() },
            "rejected_tracks": rejected, "failure_reasons": reasons,
            "pose_refinement": refinement,
            "scale_check": scale_check,
            "motion_evidence": motion,
            "measurement_eligible": sufficient, "complete_object_coverage": false,
            "accuracy_verified": false, "guidance": guidance,
        },
        "review_required": true, "validation_status": "unvalidated_for_real_device_accuracy",
        "warnings": [
            "Sparse points describe observed surfaces; they do not establish full object dimensions, hidden geometry, or volume.",
            "The inspected scene must stay still while the camera moves; moving items can invalidate geometry.",
            "Reprojection and parallax checks are internal consistency checks, not a physical accuracy guarantee.",
            "Only 'points' are released for measurement; 'withheld_points' failed multi-view verification and must not be measured.",
        ],
    });
    if let Some(a) = sensor_analysis {
        report["sensors"] = a.report;
    }
    if let Some(p) = profile {
        report["profile"] = p.as_str().into();
    }
    Ok(report)
}

/// Request schema shared by the phone shells (pixels passed alongside) and
/// the command-line tool (pixels loaded from `image` paths).
pub const REQUEST_SCHEMA: &str = "photo-measure-reconstruct-request/1";
/// Capture folder manifest written by the iOS/Android shells.
pub const CAPTURE_SCHEMA: &str = "diamond-spatial-capture/1";

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: String,
    pub world_id: String,
    #[serde(default)]
    pub options: Option<Options>,
    /// Optional reference of known size for the AR scale check: a printed
    /// marker or a sheet of paper (see [`ScaleReference`]).
    #[serde(default)]
    pub reference: Option<ScaleReference>,
    /// Optional request profile; `diamond-mobile` allows 2 to 20 frames of at
    /// most 1024 px per side (see `limits`).
    #[serde(default)]
    pub profile: Option<Profile>,
    /// Optional AR-detected planes in the world_from_camera frame.
    #[serde(default)]
    pub planes: Option<Vec<Plane>>,
    pub frames: Vec<RequestFrame>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestFrame {
    pub frame_index: i64,
    pub timestamp_s: f64,
    /// File path for the command-line tool; ignored when pixels are supplied.
    #[serde(default)]
    pub image: Option<String>,
    pub intrinsics: Intrinsics,
    pub world_from_camera: Option<[[f64; 4]; 4]>,
    /// ARKit/ARCore tracking state; anything but "normal" or "tracking" drops the pose.
    pub tracking_state: String,
    /// Optional unit gravity (down) vector in this frame's OpenCV camera axes.
    #[serde(default)]
    pub gravity_camera: Option<[f64; 3]>,
    /// Optional sensor depth samples (Z along the optical axis) on this raster.
    #[serde(default)]
    pub depth_samples: Option<Vec<DepthSample>>,
}

impl Request {
    pub fn parse(json: &str) -> Result<Request, InputError> {
        let value: Value = serde_json::from_str(json).map_err(|e| InputError(format!("invalid request: {e}")))?;
        if value.get("schema_version").and_then(Value::as_str) == Some(CAPTURE_SCHEMA) {
            return Request::from_capture_manifest(&value);
        }
        let request: Request = serde_json::from_value(value).map_err(|e| InputError(format!("invalid request: {e}")))?;
        if request.schema_version != REQUEST_SCHEMA {
            return Err(InputError(format!("unsupported request schema; expected {REQUEST_SCHEMA}")));
        }
        request.validate_sensors()?;
        Ok(request)
    }

    /// The optional sensor inputs, aligned with `frames` (empty when none).
    pub fn sensor_inputs(&self) -> SensorInputs {
        let frames: Vec<FrameSensors> = self.frames.iter().map(|f| FrameSensors {
            gravity_camera: f.gravity_camera, depth_samples: f.depth_samples.clone() }).collect();
        let inputs = SensorInputs { frames, planes: self.planes.clone() };
        if inputs.is_empty() { SensorInputs::default() } else { inputs }
    }

    /// Check the profile and sensor inputs (also checked again by `run`).
    pub fn validate_sensors(&self) -> Result<(), InputError> {
        if self.profile.is_none() && self.planes.is_none()
            && self.frames.iter().all(|f| f.gravity_camera.is_none() && f.depth_samples.is_none()) {
            return Ok(());
        }
        let rasters: Vec<&Intrinsics> = self.frames.iter().map(|f| &f.intrinsics).collect();
        let indices: Vec<i64> = self.frames.iter().map(|f| f.frame_index).collect();
        validate_sensor_inputs(&rasters, &indices, &self.sensor_inputs(), self.profile)
    }

    /// Read a phone shell's capture folder manifest (`diamond-spatial-capture/1`,
    /// as checked by the Python `spatial_capture.load_capture`). Frame `file`
    /// names become `image` paths relative to the manifest; extra provenance
    /// fields are ignored here. The optional sensor fields are carried over:
    /// per frame `gravity_camera` and `depth_samples`, and at the top level
    /// `planes`, `profile` (`"diamond-mobile"`) and `reference` (a sheet or a
    /// marker), with the same validation as a request.
    pub fn from_capture_manifest(m: &Value) -> Result<Request, InputError> {
        let fail = |msg: &str| Err(InputError(format!("capture manifest: {msg}")));
        let text = |k: &str| m.get(k).and_then(Value::as_str);
        if !matches!(text("pose_source"), Some("arkit" | "arcore")) {
            return fail("pose_source must be arkit or arcore");
        }
        if text("units") != Some("m") || text("coordinate_convention") != Some("opencv_camera_to_world")
            || text("raster_orientation") != Some("native_camera_pixels") {
            return fail("expected metres, opencv_camera_to_world poses and native camera pixels");
        }
        let Some(session) = text("session_id").filter(|s| !s.is_empty() && s.len() <= 100) else {
            return fail("session_id is missing");
        };
        let Some(entries) = m.get("frames").and_then(Value::as_array) else { return fail("frames are missing") };
        let mut frames = Vec::with_capacity(entries.len());
        for e in entries {
            if e.get("orientation_normalized") != Some(&Value::Bool(true)) {
                return fail("every frame must be in native camera orientation");
            }
            let field = |k: &str| e.get(k).cloned().unwrap_or(Value::Null);
            let file = e.get("file").and_then(Value::as_str)
                .filter(|f| !f.is_empty() && !f.contains('/') && !f.contains('\\') && *f != "." && *f != "..");
            let Some(file) = file else { return fail("frame file must be a plain file name") };
            let mut frame = json!({"frame_index": field("frame_index"), "timestamp_s": field("timestamp_s"),
                "image": file, "intrinsics": field("intrinsics"), "world_from_camera": field("world_from_camera"),
                "tracking_state": field("tracking_state")});
            for k in ["gravity_camera", "depth_samples"] {
                if let Some(v) = e.get(k) {
                    frame[k] = v.clone();
                }
            }
            frames.push(serde_json::from_value::<RequestFrame>(frame)
                .map_err(|err| InputError(format!("capture manifest frame: {err}")))?);
        }
        let profile = match m.get("profile") {
            None => None,
            Some(v) => Some(serde_json::from_value::<Profile>(v.clone())
                .map_err(|err| InputError(format!("capture manifest profile: {err}")))?),
        };
        let planes = match m.get("planes") {
            None => None,
            Some(v) => Some(serde_json::from_value::<Vec<Plane>>(v.clone())
                .map_err(|err| InputError(format!("capture manifest planes: {err}")))?),
        };
        // Optional scale reference, the same shapes as a request's (sheet or marker).
        let reference = match m.get("reference") {
            None => None,
            Some(v) => Some(serde_json::from_value::<ScaleReference>(v.clone())
                .map_err(|err| InputError(format!("capture manifest reference: {err}")))?),
        };
        if let Some(r) = &reference {
            r.validate().map_err(|e| InputError(format!("capture manifest reference: {e}")))?;
        }
        let request = Request { schema_version: REQUEST_SCHEMA.into(), world_id: format!("capture:{session}"),
                                options: None, reference, profile, planes, frames };
        request.validate_sensors().map_err(|e| InputError(format!("capture manifest: {e}")))?;
        Ok(request)
    }

    /// Pair the request's frames with RGB8 pixels (same order) and run.
    pub fn run(self, pixels: Vec<Vec<u8>>) -> Result<Value, InputError> {
        if pixels.len() != self.frames.len() {
            return Err(InputError("one RGB8 buffer is required per frame".into()));
        }
        let mut sensor_frames = Vec::with_capacity(self.frames.len());
        let frames = self.frames.into_iter().zip(pixels).map(|(f, rgb)| {
            // Move (not copy) the sensor inputs out of the request.
            sensor_frames.push(FrameSensors { gravity_camera: f.gravity_camera, depth_samples: f.depth_samples });
            Frame {
                frame_index: f.frame_index, timestamp_s: f.timestamp_s,
                width: f.intrinsics.width, height: f.intrinsics.height, rgb,
                // ARKit reports "normal", ARCore "tracking" (as the Python loader accepts).
                world_from_camera: if matches!(f.tracking_state.as_str(), "normal" | "tracking") { f.world_from_camera } else { None },
                intrinsics: f.intrinsics,
            }
        }).collect();
        let mut sensor_inputs = SensorInputs { frames: sensor_frames, planes: self.planes };
        if sensor_inputs.is_empty() {
            sensor_inputs = SensorInputs::default();
        }
        reconstruct(frames, &self.world_id, &self.options.unwrap_or_default(),
                    self.reference.as_ref(), &sensor_inputs, self.profile)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(file: &str, tracking: &str) -> Value {
        json!({"schema_version": CAPTURE_SCHEMA, "session_id": "s1", "pose_source": "arkit", "units": "m",
               "coordinate_convention": "opencv_camera_to_world", "raster_orientation": "native_camera_pixels",
               "accuracy_validated": false,
               "frames": [{"file": file, "frame_index": 0, "timestamp_s": 0.5, "sha256": "ab", "camera_timestamp_s": 9.0,
                           "source_width": 1920, "source_height": 1440, "crop_left": 320, "crop_top": 80,
                           "display_rotation_degrees": 90, "orientation_normalized": true, "tracking_state": tracking,
                           "intrinsics": {"fx": 1400.0, "fy": 1400.0, "cx": 640.0, "cy": 640.0, "width": 1280, "height": 1280},
                           "world_from_camera": [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]}]})
    }

    #[test]
    fn capture_manifest_becomes_a_request() {
        let r = Request::parse(&manifest("frame-000.jpg", "normal").to_string()).unwrap();
        assert_eq!(r.world_id, "capture:s1");
        assert_eq!(r.frames[0].image.as_deref(), Some("frame-000.jpg"));
        assert_eq!(r.frames[0].intrinsics.width, 1280);
    }

    #[test]
    fn capture_manifest_carries_the_scale_reference() {
        let plain = Request::parse(&manifest("frame-000.jpg", "normal").to_string()).unwrap();
        assert!(plain.reference.is_none());
        let mut m = manifest("frame-000.jpg", "normal");
        m["reference"] = json!({"kind": "sheet", "reference": "us_letter"});
        let sheet = Request::parse(&m.to_string()).unwrap();
        assert!(matches!(sheet.reference, Some(ScaleReference::Sheet(_))), "{:?}", sheet.reference);
        m["reference"] = json!({"dictionary": "DICT_4X4_50", "marker_id": 3, "side_length_m": 0.1});
        assert!(matches!(Request::parse(&m.to_string()).unwrap().reference, Some(ScaleReference::Marker(_))));
        for bad in [json!({"kind": "sheet", "reference": "id1_card"}), json!({"kind": "sheet", "reference": "us_letter", "x": 1}),
                    json!({"dictionary": "DICT_4X4_50", "marker_id": 99, "side_length_m": 0.1}), json!("us_letter")] {
            m["reference"] = bad.clone();
            let e = Request::parse(&m.to_string()).unwrap_err().to_string();
            assert!(e.contains("capture manifest reference"), "{bad}: {e}");
        }
    }

    #[test]
    fn capture_manifest_rejects_paths_and_bad_conventions() {
        assert!(Request::parse(&manifest("../etc/passwd", "normal").to_string()).is_err());
        let mut m = manifest("f.jpg", "normal");
        m["coordinate_convention"] = "arkit".into();
        assert!(Request::parse(&m.to_string()).is_err());
    }

    fn request(frames: usize, side: u32) -> Value {
        let frames: Vec<Value> = (0..frames).map(|i| json!({"frame_index": i, "timestamp_s": i as f64 * 0.5,
            "intrinsics": {"fx": 800.0, "fy": 800.0, "cx": side as f64 / 2.0, "cy": 300.0, "width": side, "height": 600},
            "world_from_camera": [[1.0, 0.0, 0.0, i as f64 * 0.05], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            "tracking_state": "normal"})).collect();
        json!({"schema_version": REQUEST_SCHEMA, "world_id": "w", "frames": frames})
    }

    fn parse_err(v: &Value) -> String {
        Request::parse(&v.to_string()).unwrap_err().to_string()
    }

    #[test]
    fn request_without_sensor_inputs_has_none() {
        let r = Request::parse(&request(3, 800).to_string()).unwrap();
        assert!(r.sensor_inputs().is_empty());
        assert_eq!(r.sensor_inputs(), SensorInputs::default());
        assert!(r.profile.is_none());
    }

    #[test]
    fn diamond_mobile_profile_limits() {
        let mut r = request(20, 1024);
        r["profile"] = "diamond-mobile".into();
        assert_eq!(Request::parse(&r.to_string()).unwrap().profile, Some(Profile::DiamondMobile));
        let mut r = request(21, 1024);
        r["profile"] = "diamond-mobile".into();
        assert!(parse_err(&r).contains("2 to 20 frames"));
        let mut r = request(1, 1024);
        r["profile"] = "diamond-mobile".into();
        assert!(parse_err(&r).contains("2 to 20 frames"));
        let mut r = request(3, 1025);
        r["profile"] = "diamond-mobile".into();
        assert!(parse_err(&r).contains("1024 pixels"));
        // Without a profile the general limits apply.
        assert!(Request::parse(&request(21, 1600).to_string()).is_ok());
        let mut r = request(3, 800);
        r["profile"] = "free-app".into();
        assert!(parse_err(&r).contains("unknown variant"));
    }

    #[test]
    fn profile_is_enforced_by_run_too() {
        let mut r = Request::parse(&request(3, 1100).to_string()).unwrap();
        r.profile = Some(Profile::DiamondMobile);
        let pixels = vec![vec![0u8; 1100 * 600 * 3]; 3];
        assert!(r.run(pixels).unwrap_err().to_string().contains("1024 pixels"));
    }

    #[test]
    fn frame_sensor_fields_parse_and_reject() {
        let mut r = request(3, 800);
        r["frames"][0]["gravity_camera"] = json!([0.0, 1.0, 0.0]);
        r["frames"][1]["depth_samples"] = json!([{"u": 10.5, "v": 20.5, "depth_m": 1.5, "confidence": 0.8}]);
        let ok = Request::parse(&r.to_string()).unwrap();
        assert_eq!(ok.frames[0].gravity_camera, Some([0.0, 1.0, 0.0]));
        assert!(!ok.sensor_inputs().is_empty());

        let mut bad = r.clone();
        bad["frames"][0]["gravity_camera"] = json!([0.0, 1.2, 0.0]);
        assert!(parse_err(&bad).contains("frame_index 0: gravity_camera"));
        let mut bad = r.clone();
        bad["frames"][0]["gravity_camera"] = json!([0.0, 1.0]);
        assert!(parse_err(&bad).contains("invalid request"));
        let mut bad = r.clone();
        bad["frames"][1]["depth_samples"][0]["u"] = 800.5.into();
        assert!(parse_err(&bad).contains("outside"));
        let mut bad = r.clone();
        bad["frames"][1]["depth_samples"][0]["normal"] = json!([0, 0, 1]);
        assert!(parse_err(&bad).contains("unknown field"));
        let mut bad = r.clone();
        bad["frames"][1]["imu"] = json!([0, 0, 1]);
        assert!(parse_err(&bad).contains("unknown field"));
        let mut bad = r.clone();
        bad["frames"][1]["depth_samples"] = Value::Array(vec![json!({"u": 1, "v": 1, "depth_m": 1, "confidence": 1}); 4097]);
        assert!(parse_err(&bad).contains("at most 4096"));
    }

    #[test]
    fn request_planes_parse_and_reject() {
        let plane = json!({"id": "f", "classification": "floor", "center_world": [0, 1, 2], "normal_world": [0, -1, 0],
                           "extent_m": [1, 1], "axis_world": [1, 0, 0]});
        let mut r = request(3, 800);
        r["planes"] = json!([plane]);
        let ok = Request::parse(&r.to_string()).unwrap();
        assert_eq!(ok.planes.as_ref().unwrap().len(), 1);
        r["planes"] = json!([plane, plane]);
        assert!(parse_err(&r).contains("duplicate plane id"));
        r["planes"] = Value::Array((0..65).map(|i| { let mut p = plane.clone(); p["id"] = format!("p{i}").into(); p }).collect());
        assert!(parse_err(&r).contains("at most 64"));
    }

    #[test]
    fn capture_manifest_carries_sensors_and_profile() {
        let mut m = manifest("frame-000.jpg", "normal");
        m["profile"] = "diamond-mobile".into();
        m["planes"] = json!([{"id": "f", "classification": "wall", "center_world": [0, 0, 3], "normal_world": [0, 0, -1],
                              "extent_m": [2, 2], "axis_world": [1, 0, 0]}]);
        m["frames"][0]["gravity_camera"] = json!([0.0, 0.0, 1.0]);
        m["frames"][0]["depth_samples"] = json!([{"u": 1, "v": 1, "depth_m": 1, "confidence": 1}]);
        // One 1280 px frame: outside the diamond-mobile limits.
        assert!(parse_err(&m).starts_with("capture manifest: the diamond-mobile profile requires"));
        m.as_object_mut().unwrap().remove("profile");
        let r = Request::parse(&m.to_string()).unwrap();
        assert_eq!(r.frames[0].gravity_camera, Some([0.0, 0.0, 1.0]));
        assert_eq!(r.frames[0].depth_samples.as_ref().unwrap().len(), 1);
        assert_eq!(r.planes.as_ref().unwrap()[0].id, "f");
        m["frames"][0]["gravity_camera"] = json!([0.0, 0.0, 2.0]);
        assert!(parse_err(&m).starts_with("capture manifest: frame_index 0: gravity_camera"));
        m["frames"][0]["gravity_camera"] = json!([0.0, 0.0, 1.0]);
        m["profile"] = "diamond".into();
        assert!(parse_err(&m).contains("capture manifest profile"));
    }

    #[test]
    fn marker_reference_parses_as_before() {
        let mut r = request(3, 800);
        r["reference"] = json!({"dictionary": "DICT_4X4_50", "marker_id": 3, "side_length_m": 0.1});
        let ok = Request::parse(&r.to_string()).unwrap();
        let marker = Reference { dictionary: "DICT_4X4_50".into(), marker_id: 3, side_length_m: 0.1 };
        assert_eq!(ok.reference, Some(ScaleReference::Marker(marker.clone())));
        // The report echoes it byte for byte as the marker struct did.
        assert_eq!(serde_json::to_string(&ok.reference.unwrap()).unwrap(), serde_json::to_string(&marker).unwrap());
        r["reference"]["colour"] = "black".into();
        let e = parse_err(&r);
        assert!(e.contains("unknown field `colour`") && e.contains("marker_id"), "{e}");
        r["reference"] = json!({"dictionary": "DICT_4X4_50", "marker_id": 3});
        assert!(parse_err(&r).contains("missing field `side_length_m`"));
    }

    #[test]
    fn sheet_reference_parses_and_rejects() {
        let mut r = request(3, 800);
        for (name, reference) in [("us_letter", sheet_detector::Reference::UsLetter),
                                  ("a4", sheet_detector::Reference::A4),
                                  ("us_legal", sheet_detector::Reference::UsLegal)] {
            r["reference"] = json!({"kind": "sheet", "reference": name});
            let ok = Request::parse(&r.to_string()).unwrap();
            assert_eq!(ok.reference, Some(ScaleReference::Sheet(SheetRequest { reference })));
            assert_eq!(json!(ok.reference.unwrap()), json!({"kind": "sheet", "reference": name}));
        }
        let letter = SheetRequest { reference: sheet_detector::Reference::UsLetter }.scale_reference();
        assert_eq!((letter.width_m, letter.height_m), (0.2159, 0.2794));
        for (bad, needle) in [
            (json!({"kind": "sheet", "reference": "tabloid"}), "unknown sheet `tabloid`, expected one of `us_letter`, `a4`, `us_legal`"),
            (json!({"kind": "sheet", "reference": "id1_card"}), "unknown sheet `id1_card`"),
            (json!({"kind": "sheet", "reference": "us_letter", "margin_mm": 5}), "reference (sheet): unknown field `margin_mm`"),
            (json!({"kind": "sheet"}), "missing field `reference`"),
            (json!({"kind": "card", "reference": "us_letter"}), "reference kind must be \"sheet\""),
            (json!({"kind": "sheet", "reference": "us_letter", "side_length_m": 0.2}), "unknown field `side_length_m`"),
            (json!("us_letter"), "reference must be an object"),
        ] {
            r["reference"] = bad;
            let e = parse_err(&r);
            assert!(e.contains(needle), "{e}");
        }
    }

    #[test]
    fn invalid_pose_tolerance_is_element_wise_like_python() {
        // Off-diagonal 3e-6: max |R^T R - I| ~ 6e-6 < 1e-5 (accepted by numpy.allclose).
        let e = 3e-6;
        let rows = [[1.0, e, 0.0, 0.0], [e, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        assert!(Pose::from_rows(&rows).is_ok());
    }
}
