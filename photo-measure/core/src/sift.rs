//! SIFT keypoints and descriptors, following OpenCV 4.x (`sift.dispatch.cpp`,
//! `sift.simd.hpp`) step by step so the Rust and Python pipelines stay
//! comparable: 2x-upsampled base (firstOctave = -1), Gaussian/DoG pyramid,
//! 3D quadratic extremum refinement, contrast and edge rejection, 36-bin
//! orientation histogram with parabolic peaks, and the 4x4x8 descriptor
//! (clamped at 0.2, scaled by 512 and saturated to 0..255).
//!
//! Memory is bounded per octave: only one octave's Gaussian and DoG layers
//! are alive at a time, and descriptors are computed before the octave is
//! dropped.

use crate::raster::{downsample2_nearest, gaussian_blur, gray_to_raster, upsample2_linear, Raster};

const INIT_SIGMA: f64 = 0.5;
const IMG_BORDER: usize = 5;
const MAX_INTERP_STEPS: usize = 5;
const ORI_HIST_BINS: usize = 36;
const ORI_SIG_FCTR: f32 = 1.5;
const ORI_RADIUS: f32 = 3.0 * ORI_SIG_FCTR;
const ORI_PEAK_RATIO: f32 = 0.8;
const DESCR_WIDTH: usize = 4;
const DESCR_HIST_BINS: usize = 8;
const DESCR_SCL_FCTR: f32 = 3.0;
const DESCR_MAG_THR: f32 = 0.2;
const INT_DESCR_FCTR: f32 = 512.0;
pub const DESCRIPTOR_LEN: usize = DESCR_WIDTH * DESCR_WIDTH * DESCR_HIST_BINS;

/// Detector settings. Defaults are those of the Python pipeline
/// (`cv2.SIFT_create(nfeatures, contrastThreshold=0.025, edgeThreshold=12, sigma=1.2)`).
#[derive(Clone, Copy, Debug)]
pub struct SiftParams {
    pub n_features: usize,
    pub n_octave_layers: usize,
    pub contrast_threshold: f32,
    pub edge_threshold: f32,
    pub sigma: f64,
    /// OpenCV doubles the image first (firstOctave = -1). Disabling it cuts
    /// peak memory by about 4x at some cost in small-feature recall.
    pub upsample: bool,
}

impl Default for SiftParams {
    fn default() -> Self {
        SiftParams { n_features: 1200, n_octave_layers: 3, contrast_threshold: 0.025,
                     edge_threshold: 12.0, sigma: 1.2, upsample: true }
    }
}

/// A keypoint in original image pixels (OpenCV conventions: size is a
/// diameter, angle in degrees, response = |interpolated DoG contrast|).
#[derive(Clone, Copy, Debug)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub angle: f32,
    pub response: f32,
    /// Pyramid octave (0 = the base image, which is upsampled when enabled).
    octave: usize,
    layer: usize,
}

pub struct Features {
    pub keypoints: Vec<Keypoint>,
    /// Row-major, `DESCRIPTOR_LEN` values per keypoint, each 0..=255.
    pub descriptors: Vec<f32>,
}

impl Features {
    pub fn descriptor(&self, i: usize) -> &[f32] {
        &self.descriptors[i * DESCRIPTOR_LEN..(i + 1) * DESCRIPTOR_LEN]
    }
}

struct Candidate {
    kp: Keypoint,
    /// Position in its octave's pixel grid, for the descriptor.
    ox: f32,
    oy: f32,
}

/// Detect and describe SIFT features on an 8-bit grayscale image.
pub fn detect_and_compute(gray: &[u8], width: usize, height: usize, params: &SiftParams) -> Features {
    let first_octave: i32 = if params.upsample { -1 } else { 0 };
    let base = initial_image(gray, width, height, params);
    let min_side = base.width.min(base.height) as f64;
    let n_octaves = ((min_side.ln() / 2f64.ln() - 2.0).round() as i32 - first_octave).max(1) as usize;
    let layers = params.n_octave_layers;
    let sigmas = layer_sigmas(params.sigma, layers);
    let threshold = (0.5 * params.contrast_threshold / layers as f32 * 255.0).floor();

    let mut candidates: Vec<Candidate> = Vec::new();
    let mut octave_base = base;
    // Descriptors are computed per octave after the global response cut, so
    // first collect candidates with their octave images retained only while
    // that octave is processed. To apply the global n_features cut before
    // describing, keep a light record and describe in a second pass that
    // recomputes each octave (cheaper in memory than holding all octaves).
    for o in 0..n_octaves {
        if octave_base.width < 2 * IMG_BORDER + 1 || octave_base.height < 2 * IMG_BORDER + 1 {
            break;
        }
        let (gauss, dog) = octave_pyramid(octave_base, &sigmas, layers, true);
        find_extrema(o, &gauss, &dog, params, threshold, &mut candidates);
        drop(dog);
        octave_base = downsample2_nearest(&gauss[layers]);
    }

    // OpenCV: removeDuplicatedSorted, then retainBest(n_features).
    candidates.sort_by(|a, b| {
        a.kp.x.total_cmp(&b.kp.x).then(a.kp.y.total_cmp(&b.kp.y))
            .then(b.kp.size.total_cmp(&a.kp.size)).then(a.kp.angle.total_cmp(&b.kp.angle))
    });
    candidates.dedup_by(|b, a| a.kp.x == b.kp.x && a.kp.y == b.kp.y && a.kp.size == b.kp.size && a.kp.angle == b.kp.angle);
    if params.n_features > 0 && candidates.len() > params.n_features {
        // Strongest first; ties broken by position for determinism.
        candidates.sort_by(|a, b| b.kp.response.total_cmp(&a.kp.response)
            .then(a.kp.y.total_cmp(&b.kp.y)).then(a.kp.x.total_cmp(&b.kp.x)));
        // OpenCV retainBest keeps every keypoint tied with the boundary response.
        let boundary = candidates[params.n_features - 1].kp.response;
        let keep = params.n_features + candidates[params.n_features..].iter()
            .take_while(|c| c.kp.response == boundary).count();
        candidates.truncate(keep);
    }

    // Describe, octave by octave, recomputing each needed octave once.
    let needed = candidates.iter().map(|c| c.kp.octave).max().map_or(0, |m| m + 1);
    let mut descriptors = vec![0f32; candidates.len() * DESCRIPTOR_LEN];
    let mut octave_base = initial_image(gray, width, height, params);
    for o in 0..needed {
        let (gauss, _) = octave_pyramid(octave_base, &sigmas, layers, false);
        for (i, c) in candidates.iter().enumerate() {
            if c.kp.octave == o {
                // kp.size is in base-pyramid pixels; the octave grid is 2^o coarser.
                let scl = c.kp.size * 0.5 / (1u32 << o) as f32;
                let angle = 360.0 - c.kp.angle;
                let angle = if (angle - 360.0).abs() < f32::EPSILON { 0.0 } else { angle };
                describe(&gauss[c.kp.layer], c.ox, c.oy, angle, scl,
                         &mut descriptors[i * DESCRIPTOR_LEN..(i + 1) * DESCRIPTOR_LEN]);
            }
        }
        octave_base = downsample2_nearest(&gauss[layers]);
    }

    // Report positions in original image pixels.
    let scale = 2f32.powi(first_octave);
    let keypoints = candidates.into_iter().map(|c| Keypoint {
        x: c.kp.x * scale, y: c.kp.y * scale, size: c.kp.size * scale, ..c.kp
    }).collect();
    Features { keypoints, descriptors }
}

fn initial_image(gray: &[u8], width: usize, height: usize, params: &SiftParams) -> Raster {
    let image = gray_to_raster(gray, width, height);
    if params.upsample {
        let sig_diff = (params.sigma * params.sigma - INIT_SIGMA * INIT_SIGMA * 4.0).max(0.01).sqrt();
        gaussian_blur(&upsample2_linear(&image), sig_diff)
    } else {
        let sig_diff = (params.sigma * params.sigma - INIT_SIGMA * INIT_SIGMA).max(0.01).sqrt();
        gaussian_blur(&image, sig_diff)
    }
}

fn layer_sigmas(sigma: f64, layers: usize) -> Vec<f64> {
    let k = 2f64.powf(1.0 / layers as f64);
    let mut sig = vec![sigma; layers + 3];
    for (i, s) in sig.iter_mut().enumerate().skip(1) {
        let prev = k.powi(i as i32 - 1) * sigma;
        let total = prev * k;
        *s = (total * total - prev * prev).sqrt();
    }
    sig
}

/// One octave's Gaussian layers 1..=layers (index 0 and the two top layers
/// are only needed for DoG and are dropped as soon as possible) and, when
/// `with_dog`, all layers+2 DoG images. Peak memory is about 8 layers instead
/// of the 13 a naive build holds (6 Gaussians, 5 DoGs, a copied base, blur
/// scratch). `gauss[0]` is left empty.
fn octave_pyramid(base: Raster, sigmas: &[f64], layers: usize, with_dog: bool) -> (Vec<Raster>, Vec<Raster>) {
    let top = if with_dog { layers + 2 } else { layers };
    let mut gauss: Vec<Raster> = Vec::with_capacity(top + 1);
    let mut dog = Vec::with_capacity(if with_dog { layers + 2 } else { 0 });
    gauss.push(base);
    for i in 1..=top {
        let next = gaussian_blur(&gauss[i - 1], sigmas[i]);
        if with_dog {
            dog.push(subtract(&next, &gauss[i - 1]));
        }
        gauss.push(next);
        if i == 1 {
            gauss[0] = Raster::new(0, 0);
        }
        if i > layers + 1 {
            // Layers above `layers` only feed DoG; drop the one no longer needed.
            gauss[i - 1] = Raster::new(0, 0);
        }
    }
    gauss.truncate(layers + 1);
    (gauss, dog)
}

fn subtract(a: &Raster, b: &Raster) -> Raster {
    Raster { width: a.width, height: a.height,
             data: a.data.iter().zip(&b.data).map(|(x, y)| x - y).collect() }
}

fn find_extrema(o: usize, gauss: &[Raster], dog: &[Raster], params: &SiftParams, threshold: f32,
                out: &mut Vec<Candidate>) {
    let layers = params.n_octave_layers;
    let (w, h) = (dog[0].width, dog[0].height);
    for i in 1..=layers {
        let (prev, curr, next) = (&dog[i - 1], &dog[i], &dog[i + 1]);
        for r in IMG_BORDER..h - IMG_BORDER {
            for c in IMG_BORDER..w - IMG_BORDER {
                let val = curr.at(c, r);
                if val.abs() <= threshold || !is_extremum(prev, curr, next, c, r, val) {
                    continue;
                }
                let Some((mut kp, layer, rr, cc)) = adjust_local_extrema(dog, o, i, r, c, params) else {
                    continue;
                };
                let scl_octv = kp.size * 0.5 / (1u32 << o) as f32;
                let hist = orientation_histogram(&gauss[layer], cc, rr,
                    (ORI_RADIUS * scl_octv).round() as isize, ORI_SIG_FCTR * scl_octv);
                let omax = hist.iter().cloned().fold(f32::MIN, f32::max);
                let mag_thr = omax * ORI_PEAK_RATIO;
                let n = ORI_HIST_BINS;
                let (ox, oy) = (kp.x / (1u32 << o) as f32, kp.y / (1u32 << o) as f32);
                for j in 0..n {
                    let l = if j > 0 { j - 1 } else { n - 1 };
                    let r2 = if j < n - 1 { j + 1 } else { 0 };
                    if hist[j] > hist[l] && hist[j] > hist[r2] && hist[j] >= mag_thr {
                        let mut bin = j as f32 + 0.5 * (hist[l] - hist[r2]) / (hist[l] - 2.0 * hist[j] + hist[r2]);
                        if bin < 0.0 { bin += n as f32 } else if bin >= n as f32 { bin -= n as f32 }
                        let mut angle = 360.0 - (360.0 / n as f32) * bin;
                        if (angle - 360.0).abs() < f32::EPSILON { angle = 0.0 }
                        kp.angle = angle;
                        out.push(Candidate { kp, ox, oy });
                    }
                }
            }
        }
    }
}

#[inline]
fn is_extremum(prev: &Raster, curr: &Raster, next: &Raster, c: usize, r: usize, val: f32) -> bool {
    let w = curr.width;
    let idx = r * w + c;
    let offsets = [idx - w - 1, idx - w, idx - w + 1, idx - 1, idx + 1, idx + w - 1, idx + w, idx + w + 1];
    if val > 0.0 {
        offsets.iter().all(|&k| val >= curr.data[k])
            && std::iter::once(idx).chain(offsets).all(|k| val >= prev.data[k] && val >= next.data[k])
    } else {
        offsets.iter().all(|&k| val <= curr.data[k])
            && std::iter::once(idx).chain(offsets).all(|k| val <= prev.data[k] && val <= next.data[k])
    }
}

/// Returns the refined keypoint (octave-pyramid pixel coordinates scaled to
/// the octave's base: x = (c + xc) * 2^o) and its final (layer, r, c).
fn adjust_local_extrema(dog: &[Raster], o: usize, layer0: usize, r0: usize, c0: usize,
                        params: &SiftParams) -> Option<(Keypoint, usize, usize, usize)> {
    let layers = params.n_octave_layers as isize;
    let img_scale = 1.0f32 / 255.0;
    let deriv_scale = img_scale * 0.5;
    let second_scale = img_scale;
    let cross_scale = img_scale * 0.25;
    let (w, h) = (dog[0].width as isize, dog[0].height as isize);
    let (mut layer, mut r, mut c) = (layer0 as isize, r0 as isize, c0 as isize);
    let (mut xi, mut xr, mut xc) = (0f32, 0f32, 0f32);
    let mut converged = false;
    for _ in 0..MAX_INTERP_STEPS {
        let (img, prev, next) = (&dog[layer as usize], &dog[layer as usize - 1], &dog[layer as usize + 1]);
        let at = |m: &Raster, rr: isize, cc: isize| m.at(cc as usize, rr as usize);
        let d = [
            (at(img, r, c + 1) - at(img, r, c - 1)) * deriv_scale,
            (at(img, r + 1, c) - at(img, r - 1, c)) * deriv_scale,
            (at(next, r, c) - at(prev, r, c)) * deriv_scale,
        ];
        let v2 = at(img, r, c) * 2.0;
        let dxx = (at(img, r, c + 1) + at(img, r, c - 1) - v2) * second_scale;
        let dyy = (at(img, r + 1, c) + at(img, r - 1, c) - v2) * second_scale;
        let dss = (at(next, r, c) + at(prev, r, c) - v2) * second_scale;
        let dxy = (at(img, r + 1, c + 1) - at(img, r + 1, c - 1) - at(img, r - 1, c + 1) + at(img, r - 1, c - 1)) * cross_scale;
        let dxs = (at(next, r, c + 1) - at(next, r, c - 1) - at(prev, r, c + 1) + at(prev, r, c - 1)) * cross_scale;
        let dys = (at(next, r + 1, c) - at(next, r - 1, c) - at(prev, r + 1, c) + at(prev, r - 1, c)) * cross_scale;
        let hm = nalgebra::Matrix3::new(dxx as f64, dxy as f64, dxs as f64,
                                        dxy as f64, dyy as f64, dys as f64,
                                        dxs as f64, dys as f64, dss as f64);
        let x = hm.lu().solve(&nalgebra::Vector3::new(d[0] as f64, d[1] as f64, d[2] as f64))
            .unwrap_or_else(nalgebra::Vector3::zeros);
        xi = -x[2] as f32;
        xr = -x[1] as f32;
        xc = -x[0] as f32;
        if xi.abs() < 0.5 && xr.abs() < 0.5 && xc.abs() < 0.5 {
            converged = true;
            break;
        }
        let big = (i32::MAX / 3) as f32;
        if !(xi.abs() < big && xr.abs() < big && xc.abs() < big) {
            return None;
        }
        c += xc.round() as isize;
        r += xr.round() as isize;
        layer += xi.round() as isize;
        let b = IMG_BORDER as isize;
        if layer < 1 || layer > layers || c < b || c >= w - b || r < b || r >= h - b {
            return None;
        }
    }
    if !converged {
        return None;
    }
    let (img, prev, next) = (&dog[layer as usize], &dog[layer as usize - 1], &dog[layer as usize + 1]);
    let at = |m: &Raster, rr: isize, cc: isize| m.at(cc as usize, rr as usize);
    let d = [
        (at(img, r, c + 1) - at(img, r, c - 1)) * deriv_scale,
        (at(img, r + 1, c) - at(img, r - 1, c)) * deriv_scale,
        (at(next, r, c) - at(prev, r, c)) * deriv_scale,
    ];
    let t = d[0] * xc + d[1] * xr + d[2] * xi;
    let contr = at(img, r, c) * img_scale + t * 0.5;
    if contr.abs() * (layers as f32) < params.contrast_threshold {
        return None;
    }
    let v2 = at(img, r, c) * 2.0;
    let dxx = (at(img, r, c + 1) + at(img, r, c - 1) - v2) * second_scale;
    let dyy = (at(img, r + 1, c) + at(img, r - 1, c) - v2) * second_scale;
    let dxy = (at(img, r + 1, c + 1) - at(img, r + 1, c - 1) - at(img, r - 1, c + 1) + at(img, r - 1, c - 1)) * cross_scale;
    let tr = dxx + dyy;
    let det = dxx * dyy - dxy * dxy;
    let e = params.edge_threshold;
    if det <= 0.0 || tr * tr * e >= (e + 1.0) * (e + 1.0) * det {
        return None;
    }
    let s = (1u32 << o) as f32;
    let kp = Keypoint {
        x: (c as f32 + xc) * s,
        y: (r as f32 + xr) * s,
        size: (params.sigma as f32) * 2f32.powf((layer as f32 + xi) / layers as f32) * s * 2.0,
        angle: 0.0,
        response: contr.abs(),
        octave: o,
        layer: layer as usize,
    };
    Some((kp, layer as usize, r as usize, c as usize))
}

fn orientation_histogram(img: &Raster, cx: usize, cy: usize, radius: isize, sigma: f32) -> [f32; ORI_HIST_BINS] {
    let n = ORI_HIST_BINS;
    let expf_scale = -1.0 / (2.0 * sigma * sigma);
    let mut temp = [0f32; ORI_HIST_BINS];
    let (w, h) = (img.width as isize, img.height as isize);
    for i in -radius..=radius {
        let y = cy as isize + i;
        if y <= 0 || y >= h - 1 {
            continue;
        }
        for j in -radius..=radius {
            let x = cx as isize + j;
            if x <= 0 || x >= w - 1 {
                continue;
            }
            let (xu, yu) = (x as usize, y as usize);
            let dx = img.at(xu + 1, yu) - img.at(xu - 1, yu);
            let dy = img.at(xu, yu - 1) - img.at(xu, yu + 1);
            let weight = (((i * i + j * j) as f32) * expf_scale).exp();
            let mag = (dx * dx + dy * dy).sqrt();
            let ori = fast_atan2_deg(dy, dx);
            let mut bin = ((n as f32 / 360.0) * ori).round() as isize;
            if bin >= n as isize { bin -= n as isize }
            if bin < 0 { bin += n as isize }
            temp[bin as usize] += weight * mag;
        }
    }
    let mut hist = [0f32; ORI_HIST_BINS];
    for i in 0..n {
        let at = |k: isize| temp[((k + n as isize) % n as isize) as usize];
        let i = i as isize;
        hist[i as usize] = (at(i - 2) + at(i + 2)) * (1.0 / 16.0)
            + (at(i - 1) + at(i + 1)) * (4.0 / 16.0)
            + at(i) * (6.0 / 16.0);
    }
    hist
}

/// OpenCV's `fastAtan2`: a 7th-order polynomial (error up to ~0.01 degrees),
/// reproduced exactly because exact atan2 shifts descriptor bin weights.
#[inline]
fn fast_atan2_deg(y: f32, x: f32) -> f32 {
    let k = (180.0 / std::f64::consts::PI) as f32;
    let (p1, p3, p5, p7) = (0.999_787_841_279_480_7f32 * k, -0.325_808_397_464_097_5f32 * k,
                            0.155_578_651_846_328_1f32 * k, -0.044_326_555_541_281_92f32 * k);
    let (ax, ay) = (x.abs(), y.abs());
    let eps = f64::EPSILON as f32;
    let poly = |c: f32| { let c2 = c * c; (((p7 * c2 + p5) * c2 + p3) * c2 + p1) * c };
    let mut a = if ax >= ay { poly(ay / (ax + eps)) } else { 90.0 - poly(ax / (ay + eps)) };
    if x < 0.0 { a = 180.0 - a }
    if y < 0.0 { a = 360.0 - a }
    a
}

fn describe(img: &Raster, ptx: f32, pty: f32, ori: f32, scl: f32, dst: &mut [f32]) {
    let d = DESCR_WIDTH;
    let n = DESCR_HIST_BINS;
    let (px, py) = (ptx.round() as isize, pty.round() as isize);
    let (sin_t0, cos_t0) = ori.to_radians().sin_cos();
    let bins_per_rad = n as f32 / 360.0;
    let exp_scale = -1.0 / (d as f32 * d as f32 * 0.5);
    let hist_width = DESCR_SCL_FCTR * scl;
    let (w, h) = (img.width as isize, img.height as isize);
    let mut radius = (hist_width * std::f32::consts::SQRT_2 * (d as f32 + 1.0) * 0.5).round() as isize;
    radius = radius.min(((w * w + h * h) as f64).sqrt() as isize);
    let cos_t = cos_t0 / hist_width;
    let sin_t = sin_t0 / hist_width;
    let stride_o = n + 2;
    let stride_c = (d + 2) * stride_o;
    let mut hist = vec![0f32; (d + 2) * (d + 2) * (n + 2)];
    for i in -radius..=radius {
        for j in -radius..=radius {
            let c_rot = j as f32 * cos_t - i as f32 * sin_t;
            let r_rot = j as f32 * sin_t + i as f32 * cos_t;
            let rbin = r_rot + d as f32 / 2.0 - 0.5;
            let cbin = c_rot + d as f32 / 2.0 - 0.5;
            let (r, c) = (py + i, px + j);
            if !(rbin > -1.0 && rbin < d as f32 && cbin > -1.0 && cbin < d as f32 && r > 0 && r < h - 1 && c > 0 && c < w - 1) {
                continue;
            }
            let (ru, cu) = (r as usize, c as usize);
            let dx = img.at(cu + 1, ru) - img.at(cu - 1, ru);
            let dy = img.at(cu, ru - 1) - img.at(cu, ru + 1);
            let weight = ((c_rot * c_rot + r_rot * r_rot) * exp_scale).exp();
            let mag = (dx * dx + dy * dy).sqrt() * weight;
            let obin = (fast_atan2_deg(dy, dx) - ori) * bins_per_rad;
            let (r0, c0, o0) = (rbin.floor(), cbin.floor(), obin.floor());
            let (rf, cf, of) = (rbin - r0, cbin - c0, obin - o0);
            let mut o0 = o0 as isize;
            if o0 < 0 { o0 += n as isize }
            if o0 >= n as isize { o0 -= n as isize }
            let v_r1 = mag * rf;
            let v_r0 = mag - v_r1;
            let v_rc11 = v_r1 * cf;
            let v_rc10 = v_r1 - v_rc11;
            let v_rc01 = v_r0 * cf;
            let v_rc00 = v_r0 - v_rc01;
            let v_rco111 = v_rc11 * of;
            let v_rco110 = v_rc11 - v_rco111;
            let v_rco101 = v_rc10 * of;
            let v_rco100 = v_rc10 - v_rco101;
            let v_rco011 = v_rc01 * of;
            let v_rco010 = v_rc01 - v_rco011;
            let v_rco001 = v_rc00 * of;
            let v_rco000 = v_rc00 - v_rco001;
            let idx = ((r0 as isize + 1) as usize * (d + 2) + (c0 as isize + 1) as usize) * stride_o + o0 as usize;
            hist[idx] += v_rco000;
            hist[idx + 1] += v_rco001;
            hist[idx + stride_o] += v_rco010;
            hist[idx + stride_o + 1] += v_rco011;
            hist[idx + stride_c] += v_rco100;
            hist[idx + stride_c + 1] += v_rco101;
            hist[idx + stride_c + stride_o] += v_rco110;
            hist[idx + stride_c + stride_o + 1] += v_rco111;
        }
    }
    for i in 0..d {
        for j in 0..d {
            let idx = ((i + 1) * (d + 2) + (j + 1)) * stride_o;
            hist[idx] += hist[idx + n];
            hist[idx + 1] += hist[idx + n + 1];
            for k in 0..n {
                dst[(i * d + j) * n + k] = hist[idx + k];
            }
        }
    }
    let nrm: f32 = dst.iter().map(|v| v * v).sum::<f32>().sqrt();
    let thr = nrm * DESCR_MAG_THR;
    let mut nrm2 = 0f32;
    for v in dst.iter_mut() {
        *v = v.min(thr);
        nrm2 += *v * *v;
    }
    let scale = INT_DESCR_FCTR / nrm2.sqrt().max(f32::EPSILON);
    for v in dst.iter_mut() {
        *v = (*v * scale).round().clamp(0.0, 255.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob_image(w: usize, h: usize, cx: f32, cy: f32, radius: f32) -> Vec<u8> {
        let mut img = vec![40u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let d2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
                img[y * w + x] = (40.0 + 180.0 * (-d2 / (2.0 * radius * radius)).exp()) as u8;
            }
        }
        img
    }

    #[test]
    fn finds_a_blob_at_its_centre_with_matching_scale() {
        let (w, h) = (96, 96);
        let f = detect_and_compute(&blob_image(w, h, 47.0, 51.0, 4.0), w, h, &SiftParams::default());
        assert!(!f.keypoints.is_empty());
        let best = f.keypoints.iter().max_by(|a, b| a.response.total_cmp(&b.response)).unwrap();
        assert!((best.x - 47.0).abs() < 0.6 && (best.y - 51.0).abs() < 0.6, "{best:?}");
        assert!(best.size > 4.0 && best.size < 24.0, "{best:?}");
        assert_eq!(f.descriptors.len(), f.keypoints.len() * DESCRIPTOR_LEN);
        assert!(f.descriptors.iter().all(|&v| (0.0..=255.0).contains(&v) && v.fract() == 0.0));
    }

    #[test]
    fn respects_feature_budget() {
        let (w, h) = (128, 128);
        let mut img = vec![0u8; w * h];
        let mut state = 12345u32;
        for v in img.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (state >> 24) as u8;
        }
        let params = SiftParams { n_features: 50, ..SiftParams::default() };
        let f = detect_and_compute(&img, w, h, &params);
        // As OpenCV retainBest: the cap is exceeded only by keypoints tied with
        // the 50th response (extra orientations of one extremum share it).
        assert!(!f.keypoints.is_empty());
        let mut responses: Vec<f32> = f.keypoints.iter().map(|k| k.response).collect();
        responses.sort_by(|a, b| b.total_cmp(a));
        if responses.len() > 50 {
            assert!(responses[50..].iter().all(|&r| r == responses[49]), "{} keypoints", responses.len());
        }
    }

    #[test]
    fn flat_image_has_no_features() {
        let f = detect_and_compute(&vec![128u8; 64 * 64], 64, 64, &SiftParams::default());
        assert!(f.keypoints.is_empty());
    }
}
