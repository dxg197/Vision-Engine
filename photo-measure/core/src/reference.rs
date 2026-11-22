//! No-tap reference detection: find a sheet of paper in a photo, decide which
//! known reference it is, and calibrate the photo plane from it.
//!
//! [`detect_paper`] is a faithful port of the free app's JavaScript detector
//! (`photo-measure-app/web/core/paper.js`, `detectPaper`): the same working
//! image, thresholds, component analysis, scoring and sub-pixel refinement,
//! with arithmetic in the same order and the same `f32` rounding points (the
//! JS keeps its working images in `Float32Array`s). The JS takes RGBA; this
//! takes tightly packed RGB8. Parity is enforced by `tests/paper_parity.rs`
//! on fixtures from `photo-measure-app/scripts/export_paper_fixtures.mjs`.
//!
//! [`detect_paper_at`] ports `detectPaperAt` (tap-to-select: grow a region of
//! similar colour from the tap and outline it), and the frame check
//! (`rejectFramed`, [`FRAME_STEP`]) that keeps [`detect_paper`] from taking a
//! framed picture or sign for a sheet.
//!
//! Coordinates are continuous image coordinates: pixel `(i, j)` covers
//! `[i, i+1] x [j, j+1]`. Corners run clockwise on screen; edge 1->2 (corners
//! 0 and 1) is a short side of the sheet, and of the two short sides the one
//! whose first corner has the smaller `x + y` comes first. An upright
//! portrait sheet gives TL, TR, BR, BL; an upright landscape sheet BL, TL, TR, BR.
//!
//! [`match_reference`] decides between the known sheet sizes ([`Reference`]),
//! and [`detect_reference`] runs detection, matching and the planar
//! calibration (`quick::calibrate_rectangle`) behind the size limits in
//! [`crate::limits`]. A match is never a validated measurement: results carry
//! `review_required: true` and `accuracy_validated: false`.
//!
//! Serial and parallel (feature `parallel`) builds give identical results:
//! the parallel loops are order-preserving maps with no reductions.

use std::fmt;

#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::limits::{self, Profile};
use crate::quick::{self, js, Calibration, Point2};

// ===================================================================== errors

/// A rejected input (sizes, buffer length, options). Not "nothing found",
/// which is `Ok(None)` / a not-found outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceError(pub String);

impl fmt::Display for ReferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ReferenceError {}

fn err<T>(message: impl Into<String>) -> Result<T, ReferenceError> {
    Err(ReferenceError(message.into()))
}

// =================================================================== detector

/// Detector options: the JavaScript `DEFAULTS`, with the same JSON names.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct DetectOptions {
    /// Long side of the working image for the candidate search.
    pub max_side: f64,
    pub min_area_fraction: f64,
    pub max_area_fraction: f64,
    /// Long/short average image-edge ratio limits.
    pub min_aspect: f64,
    pub max_aspect: f64,
    /// Luminance levels, inside minus outside, per edge.
    pub min_edge_contrast: f64,
    pub min_score: f64,
    pub refine: bool,
    /// Skip bright panels inside a darker frame (pictures, signs); see [`FRAME_STEP`].
    pub reject_framed: bool,
}

/// Luminance levels: wall beyond the band minus the band, for `rejectFramed`.
pub const FRAME_STEP: f64 = 25.0;

impl Default for DetectOptions {
    fn default() -> Self {
        Self {
            max_side: 640.0,
            min_area_fraction: 0.003,
            max_area_fraction: 0.7,
            min_aspect: 1.05,
            max_aspect: 2.2,
            min_edge_contrast: 8.0,
            min_score: 0.35,
            refine: true,
            reject_framed: true,
        }
    }
}

impl DetectOptions {
    /// Reject option values the JavaScript would turn into NaN arithmetic or
    /// an unbounded working image. Defaults always pass.
    pub fn validate(&self) -> Result<(), ReferenceError> {
        let all = [self.max_side, self.min_area_fraction, self.max_area_fraction, self.min_aspect,
                   self.max_aspect, self.min_edge_contrast, self.min_score];
        if all.iter().any(|v| !v.is_finite()) {
            return err("detector options must be finite numbers");
        }
        // The working image bounds memory (about 9 bytes per pixel per mask, masks in parallel).
        if !(32.0..=1024.0).contains(&self.max_side) {
            return err("detector option maxSide must be between 32 and 1024");
        }
        if !(self.min_area_fraction > 0.0 && self.min_area_fraction < self.max_area_fraction && self.max_area_fraction <= 1.0) {
            return err("detector area fractions must satisfy 0 < minAreaFraction < maxAreaFraction <= 1");
        }
        if !(self.min_aspect >= 1.0 && self.min_aspect < 1.15 && self.max_aspect > 1.6) {
            return err("detector aspect limits must satisfy 1 <= minAspect < 1.15 and maxAspect > 1.6");
        }
        Ok(())
    }
}

/// A detected sheet. `score` is rounded to 3 decimals and `aspect` (long over
/// short average image-edge length) to 4, as in the JavaScript.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Detection {
    pub corners: [[f64; 2]; 4],
    pub score: f64,
    pub aspect: f64,
    /// Size of the image the corners refer to.
    pub image_width: u32,
    pub image_height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct P {
    x: f64,
    y: f64,
}

fn dist(a: P, b: P) -> f64 {
    js::hypot(&[a.x - b.x, a.y - b.y])
}

fn signed_area(p: &[P]) -> f64 {
    let mut s = 0.0;
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        s += a.x * b.y - b.x * a.y;
    }
    s / 2.0
}

fn convex_hull(points: &[P]) -> Vec<P> {
    let mut pts = points.to_vec();
    // JS comparator `a.x - b.x || a.y - b.y`; both sorts are stable.
    pts.sort_by(|a, b| {
        let d = a.x - b.x;
        let d = if d != 0.0 { d } else { a.y - b.y };
        if d < 0.0 { std::cmp::Ordering::Less } else if d > 0.0 { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal }
    });
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: P, a: P, b: P| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let mut lower: Vec<P> = Vec::new();
    let mut upper: Vec<P> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    upper.pop();
    lower.pop();
    lower.extend(upper);
    lower
}

/// Visvalingam reduction: drop the vertex spanning the smallest triangle.
fn reduce_polygon(poly: &[P], max_vertices: usize) -> Vec<P> {
    let mut p = poly.to_vec();
    let tri = |a: P, b: P, c: P| ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)).abs();
    while p.len() > max_vertices {
        let n = p.len();
        let (mut best, mut best_area) = (0, f64::INFINITY);
        for i in 0..n {
            let area = tri(p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
            if area < best_area {
                best_area = area;
                best = i;
            }
        }
        p.remove(best);
    }
    p
}

fn max_area_quad(poly: &[P]) -> Option<[P; 4]> {
    let n = poly.len();
    if n < 4 {
        return None;
    }
    let mut best = None;
    let mut best_area = -1.0;
    for a in 0..n - 3 {
        for b in a + 1..n - 2 {
            for c in b + 1..n - 1 {
                for d in c + 1..n {
                    let q = [poly[a], poly[b], poly[c], poly[d]];
                    let area = signed_area(&q).abs();
                    if area > best_area {
                        best_area = area;
                        best = Some(q);
                    }
                }
            }
        }
    }
    best
}

/// y-down: positive signed area is clockwise on screen.
fn clockwise(q: [P; 4]) -> [P; 4] {
    if signed_area(&q) < 0.0 { [q[0], q[3], q[2], q[1]] } else { q }
}

fn edge_averages(q: &[P; 4]) -> ([f64; 4], f64, f64) {
    let e = [0, 1, 2, 3].map(|i| dist(q[i], q[(i + 1) % 4]));
    (e, (e[0] + e[2]) / 2.0, (e[1] + e[3]) / 2.0)
}

fn aspect_of(q: &[P; 4]) -> f64 {
    let (_, a, b) = edge_averages(q);
    js::max([a, b]) / js::max([1e-9, js::min([a, b])])
}

fn corner_angles_ok(q: &[P; 4], min_deg: f64) -> bool {
    let min_cos = (min_deg * std::f64::consts::PI / 180.0).cos();
    for i in 0..4 {
        let (p, a, b) = (q[i], q[(i + 3) % 4], q[(i + 1) % 4]);
        let (ux, uy, vx, vy) = (a.x - p.x, a.y - p.y, b.x - p.x, b.y - p.y);
        let c = (ux * vx + uy * vy) / (js::hypot(&[ux, uy]) * js::hypot(&[vx, vy]));
        if !(c.abs() <= min_cos) {
            return false;
        }
    }
    let mut sign = 0.0;
    for i in 0..4 {
        let (a, b, c) = (q[i], q[(i + 1) % 4], q[(i + 2) % 4]);
        let z = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
        if z == 0.0 {
            return false;
        }
        if sign == 0.0 {
            sign = js::sign(z);
        } else if js::sign(z) != sign {
            return false;
        }
    }
    true
}

/// Clockwise order with edge 1->2 a short side, first corner nearest the image top-left.
fn order_corners(quad: [P; 4]) -> [P; 4] {
    let mut q = clockwise(quad);
    let (_, a, b) = edge_averages(&q);
    if a > b {
        q = [q[1], q[2], q[3], q[0]];
    }
    let alt = [q[2], q[3], q[0], q[1]];
    if alt[0].x + alt[0].y < q[0].x + q[0].y { alt } else { q }
}

/// The JavaScript corner ordering (`orderCorners`) on `[x, y]` pairs.
pub fn order_corner_pairs(quad: [[f64; 2]; 4]) -> [[f64; 2]; 4] {
    order_corners(quad.map(|[x, y]| P { x, y })).map(|p| [p.x, p.y])
}

/// `Math.round`: halves round towards +infinity.
fn js_round(x: f64) -> f64 {
    let f = x.floor();
    if x - f >= 0.5 { f + 1.0 } else { f }
}

// ------------------------------------------------------------- working image

struct Work {
    l: Vec<f32>,
    c: Vec<f32>,
    sw: usize,
    sh: usize,
}

fn downscale(rgb: &[u8], w: usize, h: usize, k: usize) -> Work {
    let (sw, sh) = (w / k, h / k);
    let inv = 1.0 / (k * k) as f64;
    // One buffer row holds the L row then the C row, so rows stay independent.
    let mut lc = vec![0f32; 2 * sw * sh];
    if sw > 0 {
        rows_mut!(&mut lc, 2 * sw).enumerate().for_each(|(sy, out)| {
            let mut acc_l = vec![0f64; sw];
            let mut acc_c = vec![0f64; sw];
            for yy in sy * k..sy * k + k {
                let mut i = yy * w * 3;
                for sx in 0..sw {
                    let (mut sl, mut sc) = (0f64, 0f64);
                    for _ in 0..k {
                        let (r, g, b) = (rgb[i], rgb[i + 1], rgb[i + 2]);
                        sl += 0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64;
                        let mx = if r > g { if r > b { r } else { b } } else if g > b { g } else { b };
                        let mn = if r < g { if r < b { r } else { b } } else if g < b { g } else { b };
                        sc += (mx - mn) as f64;
                        i += 3;
                    }
                    acc_l[sx] += sl;
                    acc_c[sx] += sc;
                }
            }
            for sx in 0..sw {
                out[sx] = (acc_l[sx] * inv) as f32;
                out[sw + sx] = (acc_c[sx] * inv) as f32;
            }
        });
    }
    let mut l = Vec::with_capacity(sw * sh);
    let mut c = Vec::with_capacity(sw * sh);
    for row in lc.chunks(2 * sw.max(1)).take(sh) {
        l.extend_from_slice(&row[..sw]);
        c.extend_from_slice(&row[sw..2 * sw]);
    }
    Work { l, c, sw, sh }
}

fn percentile<T: Copy + Into<f64>>(values: &[T], q: f64) -> f64 {
    let mut hist = [0u32; 512];
    for &v in values {
        let v = js_round(v.into()) + 256.0;
        hist[if v < 0.0 { 0 } else if v > 511.0 { 511 } else { v as usize }] += 1;
    }
    let target = q * values.len() as f64;
    let mut acc = 0u64;
    for (v, &count) in hist.iter().enumerate() {
        acc += count as u64;
        if acc as f64 >= target {
            return v as f64 - 256.0;
        }
    }
    255.0
}

/// Bilinear sample of a working image at pixel-edge coordinates.
fn bilinear(img: &[f32], w: usize, h: usize, x: f64, y: f64) -> f64 {
    let (mut fx, mut fy) = (x - 0.5, y - 0.5);
    if fx < 0.0 { fx = 0.0 } else if fx > w as f64 - 1.001 { fx = w as f64 - 1.001 }
    if fy < 0.0 { fy = 0.0 } else if fy > h as f64 - 1.001 { fy = h as f64 - 1.001 }
    let (x0, y0) = (fx as usize, fy as usize);
    let (ax, ay) = (fx - x0 as f64, fy - y0 as f64);
    let i = y0 * w + x0;
    let v = |j: usize| img[j] as f64;
    (v(i) * (1.0 - ax) + v(i + 1) * ax) * (1.0 - ay) + (v(i + w) * (1.0 - ax) + v(i + w + 1) * ax) * ay
}

// ----------------------------------------------------------- candidate search

#[derive(Clone, Copy)]
struct Component {
    label: u32,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
}

/// Label 4-connected components; return those not touching the border with
/// an area in range, in labelling order. Labels of a component never change
/// once it is complete, so analysing afterwards equals the JS callback.
fn components(mask: &[u8], sw: usize, sh: usize, min_area: f64, max_area: f64, labels: &mut [u32],
              stack: &mut [u32]) -> Vec<Component> {
    labels.fill(0);
    let mut out = Vec::new();
    let mut next = 0u32;
    for start in 0..mask.len() {
        if mask[start] == 0 || labels[start] != 0 {
            continue;
        }
        next += 1;
        let (mut top, mut area, mut border) = (0usize, 0usize, false);
        let (mut x0, mut x1, mut y0, mut y1) = (sw, 0usize, sh, 0usize);
        stack[top] = start as u32;
        top += 1;
        labels[start] = next;
        while top > 0 {
            top -= 1;
            let p = stack[top] as usize;
            let (y, x) = (p / sw, p % sw);
            area += 1;
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
            if x == 0 || y == 0 || x == sw - 1 || y == sh - 1 {
                border = true;
            }
            let mut push = |q: usize, labels: &mut [u32]| {
                if mask[q] != 0 && labels[q] == 0 {
                    labels[q] = next;
                    stack[top] = q as u32;
                    top += 1;
                }
            };
            if x > 0 { push(p - 1, labels) }
            if x < sw - 1 { push(p + 1, labels) }
            if y > 0 { push(p - sw, labels) }
            if y < sh - 1 { push(p + sw, labels) }
        }
        if !border && area as f64 >= min_area && area as f64 <= max_area {
            out.push(Component { label: next, x0, x1, y0, y1 });
        }
    }
    out
}

#[derive(Clone, Copy)]
struct Candidate {
    quad: [P; 4],
    score: f64,
    aspect: f64,
    area: f64,
}

/// `analyseComponent`: `img` is the working image the edges are measured on
/// (luminance for `detectPaper`, the colour-similarity map for a tap).
#[allow(clippy::too_many_arguments)]
fn analyse_component(comp: &Component, labels: &[u32], img: &[f32], sw: usize, sh: usize, opts: &DetectOptions,
                     image_area: f64, polarity: f64) -> Option<Candidate> {
    let Component { label, x0, x1, y0, y1 } = *comp;
    let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
    // Fill holes (printed text, glare): flood the padded bbox from its corner
    // through non-component pixels; everything not reached is the filled region.
    let w2 = bw + 2;
    let mut seen = vec![0u8; w2 * (bh + 2)];
    let mut stack = vec![0u32; w2 * (bh + 2)];
    let in_comp = |lx: usize, ly: usize| {
        lx >= 1 && ly >= 1 && lx <= bw && ly <= bh && labels[(y0 + ly - 1) * sw + x0 + lx - 1] == label
    };
    let (mut top, mut reached) = (0usize, 0usize);
    stack[top] = 0;
    top += 1;
    seen[0] = 1;
    while top > 0 {
        top -= 1;
        let p = stack[top] as usize;
        let (ly, lx) = (p / w2, p % w2);
        reached += 1;
        let nb = [(lx as i64 - 1, ly as i64), (lx as i64 + 1, ly as i64), (lx as i64, ly as i64 - 1), (lx as i64, ly as i64 + 1)];
        for (nx, ny) in nb {
            if nx < 0 || ny < 0 || nx >= w2 as i64 || ny >= (bh + 2) as i64 {
                continue;
            }
            let (nx, ny) = (nx as usize, ny as usize);
            let q = ny * w2 + nx;
            if seen[q] != 0 || in_comp(nx, ny) {
                continue;
            }
            seen[q] = 1;
            stack[top] = q as u32;
            top += 1;
        }
    }
    let filled = (w2 * (bh + 2) - reached) as f64;
    if filled > opts.max_area_fraction * image_area {
        return None;
    }
    // Hull from per-row extents, in pixel-edge coordinates.
    let mut pts = Vec::new();
    for y in y0..=y1 {
        let row = y * sw;
        let (mut mn, mut mx) = (None, 0usize);
        for x in x0..=x1 {
            if labels[row + x] == label {
                if mn.is_none() {
                    mn = Some(x);
                }
                mx = x;
            }
        }
        let Some(mn) = mn else { continue };
        let (mn, mx, y) = (mn as f64, mx as f64, y as f64);
        pts.extend([P { x: mn, y }, P { x: mn, y: y + 1.0 }, P { x: mx + 1.0, y }, P { x: mx + 1.0, y: y + 1.0 }]);
    }
    let hull = convex_hull(&pts);
    if hull.len() < 4 {
        return None;
    }
    let hull_area = signed_area(&hull).abs();
    let quad = max_area_quad(&reduce_polygon(&hull, 20))?;
    let q = clockwise(quad);
    let quad_area = signed_area(&q).abs();
    let fill = filled / quad_area;
    let hull_ratio = quad_area / hull_area;
    if fill < 0.88 || fill > 1.1 || hull_ratio < 0.9 {
        return None;
    }
    if !corner_angles_ok(&q, 35.0) {
        return None;
    }
    let aspect = aspect_of(&q);
    if aspect < opts.min_aspect || aspect > opts.max_aspect {
        return None;
    }
    let (e, _, _) = edge_averages(&q);
    if js::min(e) < 6.0 {
        return None;
    }
    // Edge contrast: inside must be brighter than outside on every edge.
    let mut contrasts = [0f64; 4];
    for i in 0..4 {
        let (a, b, len) = (q[i], q[(i + 1) % 4], e[i]);
        let (dx, dy) = ((b.x - a.x) / len, (b.y - a.y) / len);
        let (nx, ny) = (-dy, dx); // inward normal (clockwise, y-down)
        let mut diffs = Vec::with_capacity(19);
        for s in 1..20 {
            let t = 0.1 + 0.8 * s as f64 / 20.0;
            let (px, py) = (a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
            diffs.push(polarity * (bilinear(img, sw, sh, px + 2.5 * nx, py + 2.5 * ny)
                - bilinear(img, sw, sh, px - 2.5 * nx, py - 2.5 * ny)));
        }
        sort_numbers(&mut diffs);
        contrasts[i] = diffs[diffs.len() >> 1];
    }
    let min_contrast = js::min(contrasts);
    if min_contrast < opts.min_edge_contrast {
        return None;
    }
    if opts.reject_framed && framed(&q, &e, img, sw, sh, polarity) {
        return None;
    }
    let fill_score = js::max([0.0, 1.0 - (1.0 - fill).abs() / 0.12]) * js::min([1.0, (hull_ratio - 0.9) / 0.08]);
    let contrast_score = js::min([1.0, min_contrast / 30.0]);
    let aspect_score = if (1.15..=1.6).contains(&aspect) {
        1.0
    } else if aspect < 1.15 {
        0.6 + 0.4 * (aspect - opts.min_aspect) / (1.15 - opts.min_aspect)
    } else {
        0.6 + 0.4 * (opts.max_aspect - aspect) / (opts.max_aspect - 1.6)
    };
    let size_score = 0.8 + 0.2 * js::min([1.0, quad_area / (0.05 * image_area)]);
    let score = fill_score * (0.5 + 0.5 * contrast_score) * aspect_score * size_score;
    Some(Candidate { quad: q, score, aspect, area: quad_area })
}

/// A picture in a frame (`framed`): just outside the bright panel there is a
/// dark band (the frame) and beyond it the brighter wall again; a sheet taped
/// to a wall has wall right outside it. True when, on at least three edges,
/// the median over the edge of the brightest of a few samples farther out
/// exceeds the median just outside by more than [`FRAME_STEP`].
fn framed(q: &[P; 4], e: &[f64; 4], img: &[f32], sw: usize, sh: usize, polarity: f64) -> bool {
    let short = js::min(*e);
    let mut edges = 0;
    for i in 0..4 {
        let (a, b, len) = (q[i], q[(i + 1) % 4], e[i]);
        let (dx, dy) = ((b.x - a.x) / len, (b.y - a.y) / len);
        let (nx, ny) = (-dy, dx);
        let mut near = Vec::with_capacity(11);
        let mut far = Vec::with_capacity(11);
        for s in 1..12 {
            let t = 0.15 + 0.7 * s as f64 / 12.0;
            let (px, py) = (a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
            near.push(polarity * bilinear(img, sw, sh, px - 2.5 * nx, py - 2.5 * ny));
            let mut best = f64::NEG_INFINITY;
            for f in [0.08, 0.15, 0.25] {
                let o = js::max([6.0, f * short]);
                best = js::max([best, polarity * bilinear(img, sw, sh, px - o * nx, py - o * ny)]);
            }
            far.push(best);
        }
        if percentile(&far, 0.5) - percentile(&near, 0.5) > FRAME_STEP {
            edges += 1;
        }
    }
    edges >= 3
}

/// Ascending sort with the JS comparator `(u, v) => u - v` (stable; NaN never occurs).
fn sort_numbers(v: &mut [f64]) {
    v.sort_by(|a, b| a.total_cmp(b));
}

#[derive(Clone, Copy)]
enum Mask {
    White(f64),
    Luma(f64),
    Adaptive(f64),
}

fn find_candidates(work: &Work, opts: &DetectOptions) -> Vec<Candidate> {
    let (sw, sh) = (work.sw, work.sh);
    let n = sw * sh;
    let image_area = n as f64;
    let min_area = js::max([30.0, opts.min_area_fraction * image_area]);
    let max_area = opts.max_area_fraction * image_area;
    let wt: Vec<f32> = work.l.iter().zip(&work.c).map(|(&l, &c)| (l as f64 - c as f64) as f32).collect();
    let mut masks = Vec::new();
    let mut levels = |img: &[f32], count: usize, qlo: f64, qhi: f64, make: fn(f64) -> Mask| {
        let (lo, hi) = (percentile(img, qlo), percentile(img, qhi));
        if hi - lo < 4.0 {
            return;
        }
        for j in 1..=count {
            masks.push(make(lo + (hi - lo) * j as f64 / (count + 1) as f64));
        }
    };
    levels(&wt, 12, 0.05, 0.995, Mask::White);
    levels(&work.l, 6, 0.05, 0.995, Mask::Luma);
    // Adaptive: brighter than the local mean (handles vignetting and gradients).
    let r = js::max([4.0, js_round(js::max([sw as f64, sh as f64]) / 8.0)]) as usize;
    let mut integral = vec![0f64; (sw + 1) * (sh + 1)];
    for y in 0..sh {
        let mut row_sum = 0f64;
        for x in 0..sw {
            row_sum += wt[y * sw + x] as f64;
            integral[(y + 1) * (sw + 1) + x + 1] = integral[y * (sw + 1) + x + 1] + row_sum;
        }
    }
    let mut local_mean = vec![0f32; n];
    if sw > 0 {
        rows_mut!(&mut local_mean, sw).enumerate().for_each(|(y, out)| {
            let (ya, yb) = (y.saturating_sub(r), (y + r + 1).min(sh));
            for (x, o) in out.iter_mut().enumerate() {
                let (xa, xb) = (x.saturating_sub(r), (x + r + 1).min(sw));
                let s = integral[yb * (sw + 1) + xb] - integral[ya * (sw + 1) + xb] - integral[yb * (sw + 1) + xa]
                    + integral[ya * (sw + 1) + xa];
                *o = (s / ((yb - ya) * (xb - xa)) as f64) as f32;
            }
        });
    }
    for d in [8.0, 16.0, 28.0] {
        masks.push(Mask::Adaptive(d));
    }

    // Each threshold is independent; results are concatenated in mask order.
    let per_mask: Vec<Vec<Candidate>> = range_iter!(0..masks.len())
        .map(|m| {
            let mask: Vec<u8> = match masks[m] {
                Mask::White(t) => wt.iter().map(|&v| (v as f64 > t) as u8).collect(),
                Mask::Luma(t) => work.l.iter().map(|&v| (v as f64 > t) as u8).collect(),
                Mask::Adaptive(d) => wt.iter().zip(&local_mean).map(|(&v, &mean)| (v as f64 > mean as f64 + d) as u8).collect(),
            };
            let mut labels = vec![0u32; n];
            let mut stack = vec![0u32; n];
            components(&mask, sw, sh, min_area, max_area, &mut labels, &mut stack)
                .iter()
                .filter_map(|comp| analyse_component(comp, &labels, &work.l, sw, sh, opts, image_area, 1.0))
                .collect()
        })
        .collect();
    let mut candidates: Vec<Candidate> = per_mask.into_iter().flatten().collect();
    // Descending score; stable like V8's sort.
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    // Keep distinct regions only (the same sheet appears at many thresholds).
    let mut distinct: Vec<(Candidate, f64, f64)> = Vec::new();
    for c in candidates {
        let cx = c.quad.iter().fold(0.0, |s, p| s + p.x / 4.0);
        let cy = c.quad.iter().fold(0.0, |s, p| s + p.y / 4.0);
        if distinct.iter().any(|(d, dx, dy)| js::hypot(&[dx - cx, dy - cy]) < 0.25 * d.area.sqrt()) {
            continue;
        }
        distinct.push((c, cx, cy));
        if distinct.len() >= 4 {
            break;
        }
    }
    distinct.into_iter().map(|(c, _, _)| c).collect()
}

// ------------------------------------------------- full-resolution refinement

/// Similarity to a tapped colour (`sim` in `detectAtOnce`): luminance and
/// chroma of the tap (medians on the working image) and the chroma weight.
#[derive(Clone, Copy)]
struct Similarity {
    ls: f64,
    cs: f64,
    chroma_weight: f64,
}

impl Similarity {
    fn at(&self, l: f64, c: f64) -> f64 {
        js::max([0.0, 255.0 - (l - self.ls).abs() - self.chroma_weight * (c - self.cs).abs()])
    }
}

/// Full-resolution bilinear sampler of luminance (`makeSampler`) or, with
/// `sim`, of the similarity to a tapped colour (`sample` in `detectAtOnce`).
struct Sampler<'a> {
    rgb: &'a [u8],
    w: usize,
    h: usize,
    sim: Option<Similarity>,
}

impl Sampler<'_> {
    fn value(&self, i: usize) -> f64 {
        let l = 0.299 * self.rgb[i] as f64 + 0.587 * self.rgb[i + 1] as f64 + 0.114 * self.rgb[i + 2] as f64;
        match self.sim {
            None => l,
            Some(sim) => {
                let (r, g, b) = (self.rgb[i], self.rgb[i + 1], self.rgb[i + 2]);
                sim.at(l, (r.max(g).max(b) - r.min(g).min(b)) as f64)
            }
        }
    }

    fn sample(&self, x: f64, y: f64) -> f64 {
        let (w, h) = (self.w as f64, self.h as f64);
        let (mut fx, mut fy) = (x - 0.5, y - 0.5);
        if fx < 0.0 { fx = 0.0 } else if fx > w - 1.001 { fx = w - 1.001 }
        if fy < 0.0 { fy = 0.0 } else if fy > h - 1.001 { fy = h - 1.001 }
        let (x0, y0) = (fx as usize, fy as usize);
        let (ax, ay) = (fx - x0 as f64, fy - y0 as f64);
        let i = (y0 * self.w + x0) * 3;
        let j = i + self.w * 3;
        (self.value(i) * (1.0 - ax) + self.value(i + 3) * ax) * (1.0 - ay)
            + (self.value(j) * (1.0 - ax) + self.value(j + 3) * ax) * ay
    }
}

#[derive(Clone, Copy)]
struct Line {
    nx: f64,
    ny: f64,
    c: f64,
}

#[derive(Clone, Copy)]
struct EdgePoint {
    x: f64,
    y: f64,
    w: f64,
}

/// Weighted total least squares.
fn fit_line(points: &[EdgePoint]) -> Line {
    let (mut sw, mut mx, mut my) = (0.0, 0.0, 0.0);
    for p in points {
        sw += p.w;
        mx += p.w * p.x;
        my += p.w * p.y;
    }
    mx /= sw;
    my /= sw;
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    for p in points {
        let (dx, dy) = (p.x - mx, p.y - my);
        sxx += p.w * dx * dx;
        sxy += p.w * dx * dy;
        syy += p.w * dy * dy;
    }
    let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy); // direction of largest spread
    let (nx, ny) = (-theta.sin(), theta.cos());
    Line { nx, ny, c: nx * mx + ny * my }
}

fn intersect(l1: Line, l2: Line) -> Option<P> {
    let det = l1.nx * l2.ny - l1.ny * l2.nx;
    if det.abs() < 1e-9 {
        return None;
    }
    Some(P { x: (l1.c * l2.ny - l1.ny * l2.c) / det, y: (l1.nx * l2.c - l1.c * l2.nx) / det })
}

struct EdgeFit {
    line: Line,
    inlier_fraction: f64,
    rms: f64,
}

fn refine_edge(sample: &Sampler, a: P, b: P, radius: f64, polarity: f64) -> Option<EdgeFit> {
    let (w, h) = (sample.w as f64, sample.h as f64);
    let len = dist(a, b);
    let (dx, dy) = ((b.x - a.x) / len, (b.y - a.y) / len);
    let (nx, ny) = (-dy, dx);
    let count = js::max([12.0, js::min([160.0, js_round(len / 4.0)])]);
    let step = 0.5;
    let ns = js_round(radius / step) as i64;
    let mut profile = vec![0f64; (2 * ns + 1) as usize];
    let mut found: Vec<EdgePoint> = Vec::new();
    let margin = js::max([0.06 * len, radius + 2.0]);
    for s in 0..count as usize {
        let t = margin + (len - 2.0 * margin) * (s as f64 + 0.5) / count;
        let (px, py) = (a.x + dx * t, a.y + dy * t);
        for k in -ns..=ns {
            let o = k as f64 * step;
            let mut v = 0.0;
            for tt in [-1.0, 0.0, 1.0] {
                v += sample.sample(px + nx * o + dx * tt, py + ny * o + dy * tt);
            }
            profile[(k + ns) as usize] = polarity * v / 3.0;
        }
        let pr = |k: i64| profile[k as usize];
        let (mut best_k, mut best) = (-1i64, f64::NEG_INFINITY);
        for k in 2..=2 * ns - 2 {
            let d = pr(k + 2) - pr(k - 2);
            if d > best {
                best = d;
                best_k = k;
            }
        }
        if best_k < 3 || best_k > 2 * ns - 3 || best <= 0.0 {
            continue;
        }
        let dm = pr(best_k + 1) - pr(best_k - 3);
        let d0 = best;
        let dp = pr(best_k + 3) - pr(best_k - 1);
        let den = dm - 2.0 * d0 + dp;
        let off = if den < 0.0 { js::max([-1.0, js::min([1.0, 0.5 * (dm - dp) / den])]) } else { 0.0 };
        let o = ((best_k - ns) as f64 + off) * step;
        let (x, y) = (px + nx * o, py + ny * o);
        if x < 0.0 || y < 0.0 || x > w || y > h {
            continue;
        }
        found.push(EdgePoint { x, y, w: best });
    }
    if found.len() < 8 {
        return None;
    }
    let residual = |line: &Line, p: &EdgePoint| line.nx * p.x + line.ny * p.y - line.c;
    let mut pts = found.clone();
    let mut line = fit_line(&pts);
    for _ in 0..4 {
        let res: Vec<f64> = found.iter().map(|p| residual(&line, p).abs()).collect();
        let mut sorted = res.clone();
        sort_numbers(&mut sorted);
        let mad = sorted[sorted.len() >> 1] * 1.4826;
        let thr = js::max([0.6, 2.5 * mad]);
        pts = found.iter().zip(&res).filter(|(_, &r)| r <= thr).map(|(p, _)| *p).collect();
        if pts.len() < 8 {
            return None;
        }
        line = fit_line(&pts);
    }
    let mut ss = 0.0;
    for p in &pts {
        let r = residual(&line, p);
        ss += r * r;
    }
    Some(EdgeFit { line, inlier_fraction: pts.len() as f64 / count, rms: (ss / pts.len() as f64).sqrt() })
}

fn refine_quad(sample: &Sampler, quad: &[P; 4], radius: f64, polarity: f64) -> Option<([P; 4], [EdgeFit; 4])> {
    let mut edges = Vec::with_capacity(4);
    for i in 0..4 {
        edges.push(refine_edge(sample, quad[i], quad[(i + 1) % 4], radius, polarity)?);
    }
    let mut corners = [P { x: 0.0, y: 0.0 }; 4];
    for i in 0..4 {
        let p = intersect(edges[(i + 3) % 4].line, edges[i].line)?;
        if !p.x.is_finite() || !p.y.is_finite() {
            return None;
        }
        corners[i] = p;
    }
    let edges: [EdgeFit; 4] = edges.try_into().ok()?;
    Some((corners, edges))
}

fn finish(quad: [P; 4], score: f64, aspect: f64, w: usize, h: usize) -> Detection {
    Detection {
        corners: order_corners(quad).map(|p| [p.x, p.y]),
        score: js_round(score * 1000.0) / 1000.0,
        aspect: js_round(aspect * 10000.0) / 10000.0,
        image_width: w as u32,
        image_height: h as u32,
    }
}

/// Find a sheet of paper (`detectPaper`). `rgb` is `width * height * 3` bytes
/// of tightly packed RGB8 rows. Returns `Ok(None)` when nothing convincing is
/// found (a missed sheet costs the user four taps; a wrong one costs a wrong
/// measurement). Errors are invalid inputs: sides outside
/// [`limits::REFERENCE_MIN_EDGE`]..=[`limits::REFERENCE_MAX_EDGE`], a buffer of
/// the wrong length, or invalid options.
pub fn detect_paper(rgb: &[u8], width: u32, height: u32, options: &DetectOptions)
                    -> Result<Option<Detection>, ReferenceError> {
    check_image(rgb, width, height, limits::REFERENCE_MAX_EDGE)?;
    options.validate()?;
    let opts = options;
    let (w, h) = (width as usize, height as usize);
    let k = js::max([1.0, (js::max([w as f64, h as f64]) / opts.max_side).ceil()]) as usize;
    let work = downscale(rgb, w, h, k);
    let candidates = find_candidates(&work, opts);
    let sample = Sampler { rgb, w, h, sim: None };
    for cand in candidates {
        if cand.score < opts.min_score {
            break;
        }
        if let Some(found) = refine_candidate(&cand, k, &sample, opts, 1.0) {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// `refineCandidate`: scale a working-image candidate to full resolution,
/// refine its edges twice, validate and rescore it.
fn refine_candidate(cand: &Candidate, k: usize, sample: &Sampler, opts: &DetectOptions, polarity: f64)
                    -> Option<Detection> {
    let (w, h) = (sample.w, sample.h);
    let kf = k as f64;
    let quad = cand.quad.map(|p| P { x: p.x * kf, y: p.y * kf });
    if !opts.refine {
        return Some(finish(quad, cand.score, cand.aspect, w, h));
    }
    let coarse = quad;
    let (c1, _) = refine_quad(sample, &quad, js::max([4.0, 2.0 * kf + 3.0]), polarity)?;
    let (quad, edges) = refine_quad(sample, &c1, 3.0, polarity)?;
    // Validate: straight, consistent edges, close to the coarse shape.
    let shift = js::max((0..4).map(|i| dist(quad[i], coarse[i])));
    let ok = edges.iter().all(|e| e.inlier_fraction >= 0.5 && e.rms <= 1.5)
        && shift <= js::max([6.0, 3.0 * kf])
        && corner_angles_ok(&quad, 35.0)
        && quad.iter().all(|p| p.x >= 0.0 && p.y >= 0.0 && p.x <= w as f64 && p.y <= h as f64);
    if !ok {
        return None;
    }
    let aspect = aspect_of(&quad);
    if aspect < opts.min_aspect || aspect > opts.max_aspect {
        return None;
    }
    let inlier = js::min(edges.iter().map(|e| e.inlier_fraction));
    let straight = js::max(edges.iter().map(|e| e.rms));
    let score = cand.score * js::min([1.0, inlier / 0.8])
        * if straight <= 0.6 { 1.0 } else { 1.0 - 0.4 * (straight - 0.6) / 0.9 };
    if score < opts.min_score {
        return None;
    }
    Some(finish(quad, score, aspect, w, h))
}


// ============================================================== tap-to-select

/// Working-image long sides tried by [`detect_paper_at`], in order.
pub const TAP_MAX_SIDES: [f64; 3] = [800.0, 560.0, 1120.0];
/// Chroma weights of the colour similarity tried at each working size, in order.
pub const TAP_CHROMA_WEIGHTS: [f64; 3] = [2.0, 4.0, 1.0];
/// Region-growing tolerances (similarity levels below 255), in order.
const TAP_TOLERANCES: [f64; 8] = [6.0, 9.0, 13.0, 18.0, 24.0, 32.0, 42.0, 55.0];
/// [`detect_paper_at`] stops trying working sizes once its best score reaches this.
const TAP_GOOD_SCORE: f64 = 0.3;

/// The detector options the tap search sets itself (`detectPaperAt`).
fn tap_options(options: &DetectOptions) -> Result<DetectOptions, ReferenceError> {
    let d = DetectOptions::default();
    if options.max_side != d.max_side || options.min_edge_contrast != d.min_edge_contrast
        || options.min_score != d.min_score || options.reject_framed != d.reject_framed {
        return err("with a tap, the detector options maxSide, minEdgeContrast, minScore and rejectFramed are set by \
                    the tap search and must be left at their defaults");
    }
    Ok(DetectOptions { min_edge_contrast: 3.0, min_score: 0.08, reject_framed: false, ..*options })
}

/// Find the rectangle the user tapped (`detectPaperAt`). `point` is the tap in
/// image coordinates (pixel `(i, j)` covers `[i, i+1] x [j, j+1]`); it must lie
/// inside the image (`0 <= x <= width`, `0 <= y <= height`) or the call fails.
///
/// For each working size in [`TAP_MAX_SIDES`] and chroma weight in
/// [`TAP_CHROMA_WEIGHTS`], a map of similarity to the tapped colour is built
/// and a region is grown from the tap at increasing tolerances until it leaks
/// to the border; each region goes through the component analysis on the
/// similarity map (no frame check) and is refined at full resolution on the
/// same similarity. The best-scoring outline that contains the tap is kept;
/// later working sizes are skipped once the score reaches 0.3. Works for a
/// bright sheet on a light wall and for a dark screen. `Ok(None)` when nothing
/// convincing contains the tap.
///
/// `options` supplies `minAreaFraction`, `maxAreaFraction`, `minAspect`,
/// `maxAspect` and `refine`; the tap search sets `maxSide`, `minEdgeContrast`
/// (3), `minScore` (0.08) and `rejectFramed` (off) itself, and rejects options
/// whose values for those differ from the defaults. Image limits are those of
/// [`detect_paper`].
pub fn detect_paper_at(rgb: &[u8], width: u32, height: u32, point: [f64; 2], options: &DetectOptions)
                       -> Result<Option<Detection>, ReferenceError> {
    check_image(rgb, width, height, limits::REFERENCE_MAX_EDGE)?;
    options.validate()?;
    let opts = tap_options(options)?;
    let (w, h) = (width as usize, height as usize);
    let [px, py] = point;
    if !(px >= 0.0 && px <= w as f64 && py >= 0.0 && py <= h as f64) {
        return err(format!("the tap must be inside the photo (got {px}, {py} in a {width}x{height} image)"));
    }
    let mut best: Option<Detection> = None;
    let mut tried: Vec<usize> = Vec::with_capacity(TAP_MAX_SIDES.len());
    for max_side in TAP_MAX_SIDES {
        let k = js::max([1.0, (js::max([w as f64, h as f64]) / max_side).ceil()]) as usize;
        // A working size that gives the same k gives the same results, which
        // cannot replace `best` (only a strictly higher score does): skip it.
        if !tried.contains(&k) {
            tried.push(k);
            let work = downscale(rgb, w, h, k);
            let found: Vec<Option<Detection>> = range_iter!(0..TAP_CHROMA_WEIGHTS.len())
                .map(|j| detect_at_once(rgb, w, h, &work, k, point, &opts, TAP_CHROMA_WEIGHTS[j]))
                .collect();
            for f in found.into_iter().flatten() {
                if better(&best, &f) {
                    best = Some(f);
                }
            }
        }
        if best.as_ref().is_some_and(|b| b.score >= TAP_GOOD_SCORE) {
            break; // clean enough; skip the slower sizes
        }
    }
    Ok(best)
}

/// One working size and chroma weight of [`detect_paper_at`] (`detectAtOnce`).
#[allow(clippy::too_many_arguments)]
fn detect_at_once(rgb: &[u8], w: usize, h: usize, work: &Work, k: usize, point: [f64; 2], opts: &DetectOptions,
                  chroma_weight: f64) -> Option<Detection> {
    let (sw, sh) = (work.sw, work.sh);
    if sw == 0 || sh == 0 {
        return None;
    }
    let n = sw * sh;
    let kf = k as f64;
    let sx = js::min([(sw - 1) as f64, (point[0] / kf).floor()]) as usize;
    let sy = js::min([(sh - 1) as f64, (point[1] / kf).floor()]) as usize;
    let (mut around, mut around_c) = (Vec::with_capacity(25), Vec::with_capacity(25));
    for y in sy.saturating_sub(2)..=(sy + 2).min(sh - 1) {
        for x in sx.saturating_sub(2)..=(sx + 2).min(sw - 1) {
            around.push(work.l[y * sw + x]);
            around_c.push(work.c[y * sw + x]);
        }
    }
    // Similarity to the tapped colour: a white sheet on a cream wall differs
    // mostly in colour (chroma), not brightness.
    let sim = Similarity { ls: percentile(&around, 0.5), cs: percentile(&around_c, 0.5), chroma_weight };
    let s: Vec<f32> = work.l.iter().zip(&work.c).map(|(&l, &c)| sim.at(l as f64, c as f64) as f32).collect();
    let mut labels = vec![0u32; n];
    let mut stack = vec![0u32; n];
    let max_area = opts.max_area_fraction * n as f64;
    let min_count = js::max([30.0, opts.min_area_fraction * n as f64]);
    let mut results: Vec<Candidate> = Vec::new();
    let mut label = 0u32;
    for tol in TAP_TOLERANCES {
        label += 1;
        let (mut top, mut count, mut leaked) = (0usize, 0usize, false);
        let (mut x0, mut x1, mut y0, mut y1) = (sx, sx, sy, sy);
        let seed = sy * sw + sx;
        stack[top] = seed as u32;
        top += 1;
        labels[seed] = label;
        while top > 0 {
            top -= 1;
            let p = stack[top] as usize;
            let (y, x) = (p / sw, p % sw);
            count += 1;
            if x == 0 || y == 0 || x == sw - 1 || y == sh - 1 || count as f64 > max_area {
                leaked = true;
                break;
            }
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
            // Not on the border, so all four neighbours exist.
            for q in [p - 1, p + 1, p - sw, p + sw] {
                if labels[q] != label && s[q] as f64 >= 255.0 - tol {
                    labels[q] = label;
                    stack[top] = q as u32;
                    top += 1;
                }
            }
        }
        if leaked {
            break; // larger tolerances only leak further
        }
        if (count as f64) < min_count {
            continue;
        }
        let comp = Component { label, x0, x1, y0, y1 };
        if let Some(a) = analyse_component(&comp, &labels, &s, sw, sh, opts, n as f64, 1.0) {
            results.push(a);
        }
    }
    if results.is_empty() {
        return None;
    }
    let sample = Sampler { rgb, w, h, sim: Some(sim) };
    // Refine every region and keep the cleanest result that contains the tap.
    let found: Vec<Option<Detection>> = range_iter!(0..results.len())
        .map(|i| refine_candidate(&results[i], k, &sample, opts, 1.0).filter(|d| inside_quad(&d.corners, point)))
        .collect();
    let mut best: Option<Detection> = None;
    for f in found.into_iter().flatten() {
        if better(&best, &f) {
            best = Some(f);
        }
    }
    best
}

/// `!best || found.score > best.score` (rounded scores; the earlier wins a tie).
fn better(best: &Option<Detection>, found: &Detection) -> bool {
    match best {
        None => true,
        Some(b) => found.score > b.score,
    }
}

/// `insideQuad`: the point is on the inner side of (or on) every edge.
fn inside_quad(q: &[[f64; 2]; 4], p: [f64; 2]) -> bool {
    let mut sign = 0.0;
    for i in 0..4 {
        let (a, b) = (q[i], q[(i + 1) % 4]);
        let c = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
        if c != 0.0 {
            if sign != 0.0 && js::sign(c) != sign {
                return false;
            }
            sign = js::sign(c);
        }
    }
    true
}

fn check_image(rgb: &[u8], width: u32, height: u32, max_edge: u32) -> Result<(), ReferenceError> {
    let (min_edge, longest) = (limits::REFERENCE_MIN_EDGE, width.max(height));
    if width.min(height) < min_edge {
        return err(format!("the image must be at least {min_edge} pixels on each side (got {width}x{height})"));
    }
    if longest > max_edge {
        return err(format!(
            "the image must be at most {max_edge} pixels on its longest side (got {width}x{height}); downscale it first"
        ));
    }
    let expected = width as usize * height as usize * 3;
    if rgb.len() != expected {
        return err(format!(
            "the pixel buffer must be width x height x 3 = {expected} bytes of RGB8 (got {})", rgb.len()
        ));
    }
    Ok(())
}

// ============================================================ reference table

/// Known flat references. Paper sizes are found by [`detect_paper`]; the ID-1
/// card and the US banknote by the edge-based [`detect_card_or_banknote`]
/// (pre-registered test: `docs/PREREG_CARD_BILL_DETECTION.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Reference {
    UsLetter,
    A4,
    UsLegal,
    /// ISO/IEC 7810 ID-1 card (bank card): 85.60 x 53.98 mm, corners rounded at 3.18 mm.
    Id1Card,
    /// US banknote: 155.956 x 66.294 mm (6.14 x 2.61 in).
    UsBanknote,
}

/// References the paper detector can find and [`match_reference`] decides between.
pub const PAPER_REFERENCES: [Reference; 3] = [Reference::UsLetter, Reference::A4, Reference::UsLegal];

impl Reference {
    pub fn as_str(self) -> &'static str {
        match self {
            Reference::UsLetter => "us_letter",
            Reference::A4 => "a4",
            Reference::UsLegal => "us_legal",
            Reference::Id1Card => "id1_card",
            Reference::UsBanknote => "us_banknote",
        }
    }

    /// Short side and long side in millimetres.
    pub fn size_mm(self) -> (f64, f64) {
        match self {
            Reference::UsLetter => (215.9, 279.4),
            Reference::A4 => (210.0, 297.0),
            Reference::UsLegal => (215.9, 355.6),
            Reference::Id1Card => (53.98, 85.6),
            Reference::UsBanknote => (66.294, 155.956),
        }
    }

    /// Long side over short side.
    pub fn aspect(self) -> f64 {
        let (w, h) = self.size_mm();
        h / w
    }

    /// Whether a detector can find this reference: the paper sizes with
    /// [`detect_paper`], the card and the banknote with [`detect_card_or_banknote`].
    pub fn detectable(self) -> bool {
        PAPER_REFERENCES.contains(&self) || CARD_BILL_REFERENCES.contains(&self)
    }
}

// ========================================================== reference matching

/// Pinhole intrinsics in pixels for a raster of `width x height` (no skew).
/// When the detection image has a different size of the same shape, the
/// intrinsics are scaled to it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraIntrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: f64,
    pub height: f64,
}

/// With intrinsics: accept the best reference when its metric aspect is
/// within this |ln| distance (3 %) ...
pub const INTRINSICS_TOLERANCE: f64 = 0.03;
/// ... and every other allowed reference is at least this much further away.
pub const INTRINSICS_MARGIN: f64 = 0.025;
/// With intrinsics, the rectified sheet's sides must be this close to
/// perpendicular (|cos| of the angle; 0.1 is about 84 degrees), or the quad is
/// not a rectangle for this camera.
pub const MAX_ORTHOGONALITY_COS: f64 = 0.1;
/// Without intrinsics: image-aspect tolerance (|ln|, about 16 %) ...
pub const IMAGE_TOLERANCE: f64 = 0.15;
/// ... and the margin by which the runner-up must be further away.
pub const IMAGE_MARGIN: f64 = 0.04;
/// Without intrinsics the same decision must hold under each of these
/// assumed focal lengths (times the longest image side, principal point at
/// the image centre): phone main and ultra-wide cameras span about 0.5 to 1.2.
pub const ASSUMED_FOCAL_FACTORS: [f64; 4] = [0.5, 0.75, 1.0, 1.4];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchMethod {
    /// Metric aspect recovered from the homography and the camera intrinsics.
    Intrinsics,
    /// Image aspect with a wide tolerance, checked under assumed cameras.
    ImageAspect,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Alternative {
    pub reference: Reference,
    pub score: f64,
}

/// A decided reference. `corners` are the detection's corners, rotated by one
/// position (and re-ordered by the start rule) only when the metric shape
/// shows the image's average short side is really a long side.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ReferenceMatch {
    pub reference: Reference,
    pub score: f64,
    pub alternatives: Vec<Alternative>,
    pub method: MatchMethod,
    /// Long over short side of the sheet as measured (metric with
    /// intrinsics, image aspect without).
    pub measured_aspect: f64,
    pub corners: [[f64; 2]; 4],
}

/// Why no reference was decided.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NoMatch {
    pub reason: String,
    pub alternatives: Vec<Alternative>,
    pub measured_aspect: Option<f64>,
}

/// Homography columns h1, h2 of the map from the unit square
/// (0,0),(1,0),(1,1),(0,1) to the corners q0..q3 (Heckbert's closed form).
fn square_homography(q: &[[f64; 2]; 4]) -> Option<[[f64; 3]; 2]> {
    let [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = *q;
    let (sx, sy) = (x0 - x1 + x2 - x3, y0 - y1 + y2 - y3);
    let (dx1, dx2, dy1, dy2) = (x1 - x2, x3 - x2, y1 - y2, y3 - y2);
    let den = dx1 * dy2 - dx2 * dy1;
    if !den.is_finite() || den.abs() < 1e-12 {
        return None;
    }
    let g = (sx * dy2 - dx2 * sy) / den;
    let h = (dx1 * sy - sx * dy1) / den;
    Some([[x1 - x0 + g * x1, y1 - y0 + g * y1, g], [x3 - x0 + h * x3, y3 - y0 + h * y3, h]])
}

/// Rectify with K: returns (height / width, |cos| between the sheet axes),
/// with width along corners 0->1.
fn metric_shape(q: &[[f64; 2]; 4], fx: f64, fy: f64, cx: f64, cy: f64) -> Option<(f64, f64)> {
    let [h1, h2] = square_homography(q)?;
    let back = |v: [f64; 3]| [(v[0] - cx * v[2]) / fx, (v[1] - cy * v[2]) / fy, v[2]];
    let (r1, r2) = (back(h1), back(h2));
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let (n1, n2) = (norm(r1), norm(r2));
    if !(n1 > 0.0 && n2 > 0.0 && n1.is_finite() && n2.is_finite()) {
        return None;
    }
    let cos = (r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2]) / (n1 * n2);
    Some((n2 / n1, cos.abs()))
}

fn image_aspect(q: &[[f64; 2]; 4]) -> f64 {
    let e = |i: usize| {
        let (a, b) = (q[i], q[(i + 1) % 4]);
        (b[0] - a[0]).hypot(b[1] - a[1])
    };
    ((e(1) + e(3)) / 2.0) / ((e(0) + e(2)) / 2.0)
}

/// Scores of every allowed reference for a measured long/short aspect, best
/// first (ties in table order). Score = max(0, 1 - |ln(measured/ref)| / tol).
fn scored(aspect: f64, tolerance: f64, allowed: &[Reference]) -> Vec<(Reference, f64, f64)> {
    let mut out: Vec<(Reference, f64, f64)> = allowed
        .iter()
        .map(|&r| {
            let e = (aspect / r.aspect()).ln().abs();
            let e = if e.is_finite() { e } else { f64::INFINITY };
            (r, e, (1.0 - e / tolerance).max(0.0))
        })
        .collect();
    out.sort_by(|a, b| a.1.total_cmp(&b.1));
    out
}

fn decide(aspect: f64, tolerance: f64, margin: f64, allowed: &[Reference]) -> Result<(Reference, f64), String> {
    let s = scored(aspect, tolerance, allowed);
    let Some(&(best, e_best, score)) = s.first() else {
        return Err("no references are allowed".into());
    };
    if e_best > tolerance {
        return Err(format!("no allowed reference has an aspect near {aspect:.4}"));
    }
    if let Some(&(second, e_second, _)) = s.get(1) {
        if e_second - e_best < margin {
            return Err(format!(
                "ambiguous: {} and {} both fit an aspect of {aspect:.4}", best.as_str(), second.as_str()
            ));
        }
    }
    Ok((best, score))
}

fn alternatives(aspect: f64, tolerance: f64, allowed: &[Reference], skip: Option<Reference>) -> Vec<Alternative> {
    scored(aspect, tolerance, allowed)
        .into_iter()
        .filter(|(r, _, _)| Some(*r) != skip)
        .map(|(reference, _, score)| Alternative { reference, score: js_round(score * 1000.0) / 1000.0 })
        .collect()
}

/// Card and banknote references failed their pre-registered held-out test
/// (card hit rate 66.1% against an 80% bar; PREREG_CARD_BILL_DETECTION.md), so they
/// are refused unless the `experimental-cards` feature is enabled for research.
pub const CARD_BANKNOTE_ENABLED: bool = cfg!(feature = "experimental-cards");
pub const CARD_BANKNOTE_OFF: &str = "id1_card and us_banknote references are switched off: they failed their pre-registered held-out test; use a sheet of paper";

fn check_allowed(allowed: &[Reference]) -> Result<(), ReferenceError> {
    if allowed.is_empty() {
        return err("the list of allowed references is empty");
    }
    if !CARD_BANKNOTE_ENABLED && allowed.iter().any(|&r| is_card_bill(r)) {
        return err(CARD_BANKNOTE_OFF);
    }
    if let Some(r) = allowed.iter().find(|r| !r.detectable()) {
        return err(format!("reference {} is not supported by the detector yet", r.as_str()));
    }
    Ok(())
}

/// Scale intrinsics to the detection image, rejecting a different shape.
fn intrinsics_for(k: &CameraIntrinsics, width: u32, height: u32) -> Result<(f64, f64, f64, f64), ReferenceError> {
    let vals = [k.fx, k.fy, k.cx, k.cy, k.width, k.height];
    if vals.iter().any(|v| !v.is_finite()) || k.fx <= 0.0 || k.fy <= 0.0 || k.width <= 0.0 || k.height <= 0.0 {
        return err("intrinsics must be finite, with positive focal lengths and raster size");
    }
    let (sx, sy) = (width as f64 / k.width, height as f64 / k.height);
    if (sx / sy - 1.0).abs() > 0.01 {
        return err(format!(
            "the intrinsics are for a {}x{} raster, which is not the shape of the {width}x{height} image",
            k.width, k.height
        ));
    }
    let (fx, fy, cx, cy) = (k.fx * sx, k.fy * sy, k.cx * sx, k.cy * sy);
    let longest = width.max(height) as f64;
    if fx < 0.2 * longest || fx > 10.0 * longest || (fx / fy - 1.0).abs() > 0.05 {
        return err("the intrinsics are implausible for this image (focal length or pixel aspect)");
    }
    Ok((fx, fy, cx, cy))
}

/// Decide which reference a detection is, among all paper references.
/// `None` when the shape fits none of them or more than one (refusing is
/// better than a wrong match). See [`match_reference_among`].
pub fn match_reference(detection: &Detection, intrinsics: Option<&CameraIntrinsics>) -> Option<ReferenceMatch> {
    match_reference_among(detection, intrinsics, &PAPER_REFERENCES).ok()?.ok()
}

/// Decide which of `allowed` a detection is.
///
/// With intrinsics, the corners give the plane homography `H ~ K [r1 r2 t]
/// diag(w, h, 1)` from the unit square; `K^-1 h1` and `K^-1 h2` are then
/// proportional to `w r1` and `h r2`, so `h / w = |K^-1 h2| / |K^-1 h1|` is the
/// sheet's metric aspect, and the angle between them must be near 90 degrees
/// (otherwise the quad is not a rectangle under this camera, and we refuse).
/// Each reference is scored by `|ln(measured / reference aspect)|` against
/// [`INTRINSICS_TOLERANCE`] ([`CARD_INTRINSICS_TOLERANCE`] when `allowed` has a
/// card or banknote), with [`INTRINSICS_MARGIN`] to the runner-up.
///
/// Without intrinsics the image aspect is used with [`IMAGE_TOLERANCE`] and
/// [`IMAGE_MARGIN`], and the same decision must also come out for the metric
/// aspect under each of [`ASSUMED_FOCAL_FACTORS`]; a strongly tilted sheet
/// (whose shape depends on the camera) is refused. A card or banknote in
/// `allowed` is always refused without intrinsics ([`CARD_NEEDS_INTRINSICS`]).
///
/// The outer error is an invalid input; the inner `Err` is a refusal.
pub fn match_reference_among(detection: &Detection, intrinsics: Option<&CameraIntrinsics>, allowed: &[Reference])
                             -> Result<Result<ReferenceMatch, NoMatch>, ReferenceError> {
    check_allowed(allowed)?;
    let q = detection.corners;
    if q.iter().flatten().any(|v| !v.is_finite()) {
        return err("detection corners must be finite");
    }
    let refuse = |reason: String, aspect: Option<f64>, tol: f64| NoMatch {
        reason,
        alternatives: aspect.map(|a| alternatives(a, tol, allowed, None)).unwrap_or_default(),
        measured_aspect: aspect,
    };
    match intrinsics {
        Some(k) => {
            let (fx, fy, cx, cy) = intrinsics_for(k, detection.image_width, detection.image_height)?;
            // Paper keeps its tolerance; a card or banknote is measured from sharp edges and
            // a printed border inside a note changes its aspect by little, so it is tighter.
            let tol = if allowed.iter().any(|&r| is_card_bill(r)) { CARD_INTRINSICS_TOLERANCE } else { INTRINSICS_TOLERANCE };
            let Some((ratio, cos)) = metric_shape(&q, fx, fy, cx, cy) else {
                return Ok(Err(refuse("the sheet's corners are degenerate".into(), None, tol)));
            };
            if cos > MAX_ORTHOGONALITY_COS {
                return Ok(Err(refuse(
                    format!("the outline is not a rectangle for this camera (corner angle off by {:.1} degrees)",
                            90.0 - cos.acos().to_degrees()),
                    None, tol)));
            }
            // Edge 1->2 must be the metric short side.
            let (corners, aspect) = if ratio >= 1.0 {
                (q, ratio)
            } else {
                // Rotate one place so the metric short side is edge 1->2, then apply only
                // the start rule; re-ordering by image edges would undo the rotation.
                let r = [q[1], q[2], q[3], q[0]];
                let alt = [r[2], r[3], r[0], r[1]];
                (if alt[0][0] + alt[0][1] < r[0][0] + r[0][1] { alt } else { r }, 1.0 / ratio)
            };
            Ok(match decide(aspect, tol, INTRINSICS_MARGIN, allowed) {
                Ok((reference, score)) => Ok(ReferenceMatch {
                    reference,
                    score: js_round(score * 1000.0) / 1000.0,
                    alternatives: alternatives(aspect, tol, allowed, Some(reference)),
                    method: MatchMethod::Intrinsics,
                    measured_aspect: aspect,
                    corners,
                }),
                Err(reason) => Err(refuse(reason, Some(aspect), tol)),
            })
        }
        None if allowed.iter().any(|&r| is_card_bill(r)) => {
            Ok(Err(NoMatch { reason: CARD_NEEDS_INTRINSICS.into(), alternatives: Vec::new(), measured_aspect: None }))
        }
        None => {
            let (tol, margin) = (IMAGE_TOLERANCE, IMAGE_MARGIN);
            let aspect = image_aspect(&q);
            let (reference, mut score) = match decide(aspect, tol, margin, allowed) {
                Ok(v) => v,
                Err(reason) => return Ok(Err(refuse(reason, Some(aspect), tol))),
            };
            let (w, h) = (detection.image_width as f64, detection.image_height as f64);
            for factor in ASSUMED_FOCAL_FACTORS {
                let f = factor * w.max(h);
                let assumed = metric_shape(&q, f, f, w / 2.0, h / 2.0)
                    .map(|(ratio, _)| ratio)
                    .and_then(|ratio| decide(ratio, tol, margin, allowed).ok());
                match assumed {
                    Some((r, s)) if r == reference => score = score.min(s),
                    _ => {
                        return Ok(Err(refuse(
                            "the sheet is seen at too steep an angle to tell its size without camera intrinsics".into(),
                            Some(aspect), tol)));
                    }
                }
            }
            Ok(Ok(ReferenceMatch {
                reference,
                score: js_round(score * 1000.0) / 1000.0,
                alternatives: alternatives(aspect, tol, allowed, Some(reference)),
                method: MatchMethod::ImageAspect,
                measured_aspect: aspect,
                corners: q,
            }))
        }
    }
}

// ================================================ card and banknote detection

/// References found by the edge-based detector ([`detect_card_or_banknote`]).
pub const CARD_BILL_REFERENCES: [Reference; 2] = [Reference::Id1Card, Reference::UsBanknote];
/// With intrinsics, for cards and banknotes: |ln| aspect tolerance (0.8 %).
pub const CARD_INTRINSICS_TOLERANCE: f64 = 0.008;
/// Cards and banknotes are never matched without camera intrinsics: from the
/// image aspect alone a tilted card cannot be told from a business card or a
/// legal-shaped outline. This is the refusal reason.
pub const CARD_NEEDS_INTRINSICS: &str = "card and banknote references need camera intrinsics";

/// Long side of the card detector's working image.
const EDGE_MAX_SIDE: f64 = 512.0;
/// Edge pixels: colour gradient (Di Zenzo, Sobel / 8, levels per working pixel) at least this.
const EDGE_MIN_GRADIENT: f32 = 3.0;
/// Region growing: gradient directions within this of the region's (radians, 22.5 degrees).
const SEGMENT_ANGLE_TOL: f64 = 0.3927;
const SEGMENT_MIN_PIXELS: usize = 8;
const SEGMENT_MIN_LENGTH: f64 = 10.0;
const SEGMENT_MAX_RMS: f64 = 1.0;
/// Lines (merged collinear segments) kept for quad hypotheses, longest support first.
const MAX_LINES: usize = 64;
const MAX_LINES_TOTAL: usize = 400;
/// Hypotheses verified at full resolution, best coverage first.
const MAX_VERIFIED: usize = 24;
/// Fraction of each edge skipped at both ends when refining (card corners are
/// rounded over 3.18 / 53.98 = 5.9 % of the short side).
const CARD_END_MARGIN: f64 = 0.12;

fn is_card_bill(r: Reference) -> bool {
    CARD_BILL_REFERENCES.contains(&r)
}

/// Angle difference modulo pi.
fn angle_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(std::f64::consts::PI);
    d.min(std::f64::consts::PI - d)
}

struct ColorWork {
    rgb: Vec<f32>,
    sw: usize,
    sh: usize,
}

fn downscale_rgb(rgb: &[u8], w: usize, h: usize, k: usize) -> ColorWork {
    let (sw, sh) = (w / k, h / k);
    let inv = 1.0 / (k * k) as f32;
    let mut out = vec![0f32; 3 * sw * sh];
    if sw > 0 {
        rows_mut!(&mut out, 3 * sw).enumerate().for_each(|(sy, row)| {
            for yy in sy * k..sy * k + k {
                for sx in 0..sw {
                    let mut i = (yy * w + sx * k) * 3;
                    for _ in 0..k {
                        for c in 0..3 {
                            row[3 * sx + c] += rgb[i + c] as f32;
                        }
                        i += 3;
                    }
                }
            }
            for v in row.iter_mut() {
                *v *= inv;
            }
        });
    }
    ColorWork { rgb: out, sw, sh }
}

impl ColorWork {
    fn bilinear(&self, x: f64, y: f64) -> [f64; 3] {
        let (w, h) = (self.sw, self.sh);
        let (mut fx, mut fy) = (x - 0.5, y - 0.5);
        if fx < 0.0 { fx = 0.0 } else if fx > w as f64 - 1.001 { fx = w as f64 - 1.001 }
        if fy < 0.0 { fy = 0.0 } else if fy > h as f64 - 1.001 { fy = h as f64 - 1.001 }
        let (x0, y0) = (fx as usize, fy as usize);
        let (ax, ay) = (fx - x0 as f64, fy - y0 as f64);
        let i = (y0 * w + x0) * 3;
        let j = i + 3 * w;
        let v = |k: usize| self.rgb[k] as f64;
        [0, 1, 2].map(|c| {
            (v(i + c) * (1.0 - ax) + v(i + 3 + c) * ax) * (1.0 - ay) + (v(j + c) * (1.0 - ax) + v(j + 3 + c) * ax) * ay
        })
    }
}

/// Colour gradient (Di Zenzo structure tensor of per-channel Sobel), its
/// direction (radians in [0, pi)), and the thinned edge map.
struct Gradient {
    mag: Vec<f32>,
    ang: Vec<f32>,
    edge: Vec<u8>,
    sw: usize,
    sh: usize,
}

/// 3x3 binomial blur (sigma about 0.85 px) of the working image, edges clamped.
fn blur3(work: &ColorWork) -> ColorWork {
    let (sw, sh) = (work.sw, work.sh);
    let mut out = vec![0f32; work.rgb.len()];
    if sw > 0 {
        rows_mut!(&mut out, 3 * sw).enumerate().for_each(|(y, row)| {
            let ys = [y.saturating_sub(1), y, (y + 1).min(sh - 1)];
            for x in 0..sw {
                let xs = [x.saturating_sub(1), x, (x + 1).min(sw - 1)];
                for c in 0..3 {
                    let mut v = 0f32;
                    for (iy, &yy) in ys.iter().enumerate() {
                        for (ix, &xx) in xs.iter().enumerate() {
                            let wgt = [1.0, 2.0, 1.0][iy] * [1.0, 2.0, 1.0][ix];
                            v += wgt * work.rgb[(yy * sw + xx) * 3 + c];
                        }
                    }
                    row[3 * x + c] = v / 16.0;
                }
            }
        });
    }
    ColorWork { rgb: out, sw, sh }
}

fn gradient(work: &ColorWork) -> Gradient {
    let work = &blur3(work);
    let (sw, sh) = (work.sw, work.sh);
    let n = sw * sh;
    // Rows hold magnitude then angle, so rows are independent.
    let mut ma = vec![0f32; 2 * n];
    if sw >= 3 && sh >= 3 {
        rows_mut!(&mut ma, 2 * sw).enumerate().for_each(|(y, row)| {
            if y == 0 || y + 1 >= sh {
                return;
            }
            let px = |x: usize, y: usize, c: usize| work.rgb[(y * sw + x) * 3 + c];
            for x in 1..sw - 1 {
                let (mut jxx, mut jxy, mut jyy) = (0f32, 0f32, 0f32);
                for c in 0..3 {
                    let gx = (px(x + 1, y - 1, c) + 2.0 * px(x + 1, y, c) + px(x + 1, y + 1, c)
                        - px(x - 1, y - 1, c) - 2.0 * px(x - 1, y, c) - px(x - 1, y + 1, c)) / 8.0;
                    let gy = (px(x - 1, y + 1, c) + 2.0 * px(x, y + 1, c) + px(x + 1, y + 1, c)
                        - px(x - 1, y - 1, c) - 2.0 * px(x, y - 1, c) - px(x + 1, y - 1, c)) / 8.0;
                    jxx += gx * gx;
                    jxy += gx * gy;
                    jyy += gy * gy;
                }
                let tr = jxx + jyy;
                let disc = ((jxx - jyy) * (jxx - jyy) + 4.0 * jxy * jxy).sqrt();
                row[x] = (0.5 * (tr + disc)).max(0.0).sqrt();
                let a = 0.5 * (2.0 * jxy as f64).atan2((jxx - jyy) as f64);
                row[sw + x] = a.rem_euclid(std::f64::consts::PI) as f32;
            }
        });
    }
    let mut mag = Vec::with_capacity(n);
    let mut ang = Vec::with_capacity(n);
    for row in ma.chunks(2 * sw.max(1)).take(sh) {
        mag.extend_from_slice(&row[..sw]);
        ang.extend_from_slice(&row[sw..2 * sw]);
    }
    // Non-maximum suppression along the gradient direction (nearest of 8 neighbours).
    let mut edge = vec![0u8; n];
    for y in 1..sh.saturating_sub(1) {
        for x in 1..sw - 1 {
            let i = y * sw + x;
            let m = mag[i];
            if m < EDGE_MIN_GRADIENT {
                continue;
            }
            let a = ang[i] as f64;
            let (dx, dy) = (a.cos().round() as i64, a.sin().round() as i64);
            let j = ((y as i64 + dy) * sw as i64 + x as i64 + dx) as usize;
            let k = ((y as i64 - dy) * sw as i64 + x as i64 - dx) as usize;
            if m >= mag[j] && m > mag[k] {
                edge[i] = 1;
            }
        }
    }
    Gradient { mag, ang, edge, sw, sh }
}

/// A straight run of edge pixels: unit direction `(dx, dy)`, normal
/// `(nx, ny)` with `nx x + ny y = c`, extent `[t0, t1]` along the direction.
#[derive(Clone, Copy)]
struct EdgeLine {
    dx: f64,
    dy: f64,
    nx: f64,
    ny: f64,
    c: f64,
    t0: f64,
    t1: f64,
    support: f64,
}

impl EdgeLine {
    fn angle(&self) -> f64 {
        self.dy.atan2(self.dx)
    }
    fn mid(&self) -> P {
        let t = 0.5 * (self.t0 + self.t1);
        P { x: self.nx * self.c + self.dx * t, y: self.ny * self.c + self.dy * t }
    }
    fn point(&self, t: f64) -> P {
        P { x: self.nx * self.c + self.dx * t, y: self.ny * self.c + self.dy * t }
    }
}

/// Line through a grown region: a weighted principal axis, refitted once to
/// the pixels within 1.5 px of it (speckle that joined the region is
/// dropped). The line must run across the region's gradient, be at least
/// [`SEGMENT_MIN_LENGTH`] long, straight ([`SEGMENT_MAX_RMS`]) and dense (at
/// least one kept pixel per 2 px of length).
fn fit_region(g: &Gradient, region: &[u32], normal_angle: f64) -> Option<(EdgeLine, Vec<u32>)> {
    let sw = g.sw;
    let xy = |p: u32| (((p as usize) % sw) as f64 + 0.5, ((p as usize) / sw) as f64 + 0.5);
    let axis = |pts: &[u32]| {
        let (mut sw_, mut mx, mut my) = (0.0, 0.0, 0.0);
        for &p in pts {
            let ((x, y), wgt) = (xy(p), g.mag[p as usize] as f64);
            sw_ += wgt;
            mx += wgt * x;
            my += wgt * y;
        }
        mx /= sw_;
        my /= sw_;
        let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
        for &p in pts {
            let ((x, y), wgt) = (xy(p), g.mag[p as usize] as f64);
            let (ex, ey) = (x - mx, y - my);
            sxx += wgt * ex * ex;
            sxy += wgt * ex * ey;
            syy += wgt * ey * ey;
        }
        let th = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        let (dx, dy) = (th.cos(), th.sin());
        (th, dx, dy, -dy, dx, -dy * mx + dx * my)
    };
    let (_, _, _, nx, ny, c) = axis(region);
    let kept: Vec<u32> = region.iter().copied().filter(|&p| {
        let (x, y) = xy(p);
        (nx * x + ny * y - c).abs() <= 1.5
    }).collect();
    if kept.len() < SEGMENT_MIN_PIXELS {
        return None;
    }
    let (th, dx, dy, nx, ny, c) = axis(&kept);
    if angle_diff(th, normal_angle + std::f64::consts::FRAC_PI_2) > 0.5 {
        return None;
    }
    let (mut t0, mut t1, mut ss2) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
    for &p in &kept {
        let (x, y) = xy(p);
        let t = dx * x + dy * y;
        t0 = t0.min(t);
        t1 = t1.max(t);
        let r = nx * x + ny * y - c;
        ss2 += r * r;
    }
    let len = t1 - t0 + 1.0;
    if len < SEGMENT_MIN_LENGTH || (ss2 / kept.len() as f64).sqrt() > SEGMENT_MAX_RMS || (kept.len() as f64) < 0.5 * len {
        return None;
    }
    Some((EdgeLine { dx, dy, nx, ny, c, t0: t0 - 0.5, t1: t1 + 0.5, support: kept.len() as f64 }, kept))
}

/// Line segments by region growing on the edge map (in the manner of LSD),
/// merged into lines; the [`MAX_LINES`] with the most support.
fn edge_lines(g: &Gradient) -> Vec<EdgeLine> {
    let (sw, sh) = (g.sw, g.sh);
    let mut order: Vec<u32> = (0..sw * sh).filter(|&i| g.edge[i] != 0).map(|i| i as u32).collect();
    order.sort_by(|&a, &b| g.mag[b as usize].total_cmp(&g.mag[a as usize]).then(a.cmp(&b)));
    let mut used = vec![false; sw * sh];
    let mut segments: Vec<EdgeLine> = Vec::new();
    let mut region: Vec<u32> = Vec::new();
    for &seed in &order {
        if used[seed as usize] {
            continue;
        }
        used[seed as usize] = true;
        region.clear();
        region.push(seed);
        let a0 = 2.0 * g.ang[seed as usize] as f64;
        let (mut sc, mut ss) = (a0.cos(), a0.sin());
        let mut head = 0;
        while head < region.len() {
            let p = region[head] as usize;
            head += 1;
            let (x, y) = ((p % sw) as i64, (p / sw) as i64);
            let theta = 0.5 * ss.atan2(sc);
            for (ox, oy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                let (qx, qy) = (x + ox, y + oy);
                if qx < 0 || qy < 0 || qx >= sw as i64 || qy >= sh as i64 {
                    continue;
                }
                let q = (qy as usize) * sw + qx as usize;
                if g.edge[q] == 0 || used[q] || angle_diff(g.ang[q] as f64, theta) > SEGMENT_ANGLE_TOL {
                    continue;
                }
                used[q] = true;
                region.push(q as u32);
                let a = 2.0 * g.ang[q] as f64;
                sc += a.cos();
                ss += a.sin();
            }
        }
        // Pixels of a region that gives no segment, or that the segment does not keep,
        // are released for later regions (all but the seed, so every seed is tried once).
        let normal_angle = 0.5 * ss.atan2(sc);
        let fit = if region.len() >= SEGMENT_MIN_PIXELS { fit_region(g, &region, normal_angle) } else { None };
        match fit {
            Some((seg, kept)) => {
                for &p in &region[1..] {
                    used[p as usize] = false;
                }
                for &p in &kept {
                    used[p as usize] = true;
                }
                segments.push(seg);
            }
            None => {
                for &p in &region[1..] {
                    used[p as usize] = false;
                }
            }
        }
    }
    // Merge collinear segments, longest first.
    segments.sort_by(|a, b| b.support.total_cmp(&a.support));
    let mut lines: Vec<EdgeLine> = Vec::new();
    for s in segments {
        let (p0, p1) = (s.point(s.t0), s.point(s.t1));
        // Collinear and contiguous: the gap between extents at most 8 px.
        let host = lines.iter().position(|l| {
            let (a, b) = (l.dx * p0.x + l.dy * p0.y, l.dx * p1.x + l.dy * p1.y);
            let gap = 8.0;
            angle_diff(l.angle(), s.angle()) < 0.05
                && (l.nx * p0.x + l.ny * p0.y - l.c).abs() < 1.5
                && (l.nx * p1.x + l.ny * p1.y - l.c).abs() < 1.5
                && a.min(b) <= l.t1 + gap && a.max(b) >= l.t0 - gap
        });
        match host {
            Some(i) => {
                let l = &mut lines[i];
                let (a, b) = (l.dx * p0.x + l.dy * p0.y, l.dx * p1.x + l.dy * p1.y);
                l.t0 = l.t0.min(a.min(b));
                l.t1 = l.t1.max(a.max(b));
                l.support += s.support;
            }
            None if lines.len() < MAX_LINES_TOTAL => lines.push(s),
            None => {}
        }
    }
    lines.sort_by(|a, b| b.support.total_cmp(&a.support));
    lines.truncate(MAX_LINES);
    lines
}

fn line_intersection(a: &EdgeLine, b: &EdgeLine) -> Option<P> {
    let det = a.nx * b.ny - a.ny * b.nx;
    if det.abs() < 1e-6 {
        return None;
    }
    Some(P { x: (a.c * b.ny - a.ny * b.c) / det, y: (a.nx * b.c - a.c * b.nx) / det })
}

/// Fraction of samples along the middle of edge a->b with an edge pixel
/// within one pixel whose gradient is across the edge.
fn edge_coverage(g: &Gradient, a: P, b: P) -> f64 {
    let len = dist(a, b);
    let (dx, dy) = ((b.x - a.x) / len, (b.y - a.y) / len);
    let normal = dx.atan2(-dy).rem_euclid(std::f64::consts::PI);
    let count = js::max([8.0, (0.76 * len).floor()]) as usize;
    let mut hits = 0;
    for s in 0..count {
        let t = 0.12 + 0.76 * (s as f64 + 0.5) / count as f64;
        let (px, py) = (a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
        let hit = [0.0, -1.0, 1.0].iter().any(|&o| {
            let (x, y) = ((px - dy * o).floor(), (py + dx * o).floor());
            if x < 0.0 || y < 0.0 || x >= g.sw as f64 || y >= g.sh as f64 {
                return false;
            }
            let i = y as usize * g.sw + x as usize;
            g.edge[i] != 0 && angle_diff(g.ang[i] as f64, normal) <= 0.35
        });
        if hit {
            hits += 1;
        }
    }
    hits as f64 / count as f64
}

#[derive(Clone, Copy)]
struct QuadHypothesis {
    quad: [P; 4],
    score: f64,
}

/// Quadrilaterals from two pairs of roughly opposite lines whose edges are
/// covered by edge pixels; best first, at most [`MAX_VERIFIED`].
fn quad_hypotheses(g: &Gradient, lines: &[EdgeLine], aspect_range: (f64, f64)) -> Vec<QuadHypothesis> {
    let (sw, sh) = (g.sw as f64, g.sh as f64);
    let image_area = sw * sh;
    let n = lines.len();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let (a, b) = (&lines[i], &lines[j]);
            if angle_diff(a.angle(), b.angle()) > 0.7 {
                continue;
            }
            let (ma, mb) = (a.mid(), b.mid());
            if (a.nx * mb.x + a.ny * mb.y - a.c).abs() < 10.0 || (b.nx * ma.x + b.ny * ma.y - b.c).abs() < 10.0 {
                continue;
            }
            let (u0, u1) = (a.dx * b.point(b.t0).x + a.dy * b.point(b.t0).y, a.dx * b.point(b.t1).x + a.dy * b.point(b.t1).y);
            if u0.max(u1).min(a.t1) - u0.min(u1).max(a.t0) <= 0.0 {
                continue;
            }
            pairs.push((i, j));
        }
    }
    let mean_angle = |p: (usize, usize)| {
        let (a, b) = (lines[p.0].angle(), lines[p.1].angle());
        let (c, s) = ((2.0 * a).cos() + (2.0 * b).cos(), (2.0 * a).sin() + (2.0 * b).sin());
        0.5 * s.atan2(c)
    };
    let angles: Vec<f64> = pairs.iter().map(|&p| mean_angle(p)).collect();
    let mut found: Vec<QuadHypothesis> = Vec::new();
    for pa in 0..pairs.len() {
        for pb in pa + 1..pairs.len() {
            let ((a1, a2), (b1, b2)) = (pairs[pa], pairs[pb]);
            if a1 == b1 || a1 == b2 || a2 == b1 || a2 == b2 || angle_diff(angles[pa], angles[pb]) < 0.7 {
                continue;
            }
            let (la1, la2, lb1, lb2) = (&lines[a1], &lines[a2], &lines[b1], &lines[b2]);
            let (Some(c0), Some(c1), Some(c2), Some(c3)) = (line_intersection(la1, lb1), line_intersection(lb1, la2),
                                                             line_intersection(la2, lb2), line_intersection(lb2, la1))
            else {
                continue;
            };
            let q = [c0, c1, c2, c3];
            if q.iter().any(|p| p.x < 2.0 || p.y < 2.0 || p.x > sw - 2.0 || p.y > sh - 2.0) {
                continue;
            }
            if !corner_angles_ok(&q, 35.0) {
                continue;
            }
            let area = signed_area(&q).abs();
            if area < 0.015 * image_area || area > 0.6 * image_area {
                continue;
            }
            let aspect = aspect_of(&q);
            if aspect < aspect_range.0 || aspect > aspect_range.1 {
                continue;
            }
            // Each line must lie along its side, not run far past the corners.
            let sides = [(lb1, c0, c1), (la2, c1, c2), (lb2, c2, c3), (la1, c3, c0)];
            let along = sides.iter().all(|&(l, s, e)| {
                let len = dist(s, e);
                if len < 12.0 {
                    return false;
                }
                let (ux, uy) = ((e.x - s.x) / len, (e.y - s.y) / len);
                let (p0, p1) = (l.point(l.t0), l.point(l.t1));
                let u = |p: P| ((p.x - s.x) * ux + (p.y - s.y) * uy) / len;
                let (s0, s1) = (u(p0).min(u(p1)), u(p0).max(u(p1)));
                s0 >= -0.25 && s1 <= 1.25 && s1.min(1.0) - s0.max(0.0) >= 0.25
            });
            if !along {
                continue;
            }
            let qc = clockwise(q);
            let cov = [0, 1, 2, 3].map(|i| edge_coverage(g, qc[i], qc[(i + 1) % 4]));
            let (min_cov, mean_cov) = (js::min(cov), cov.iter().sum::<f64>() / 4.0);
            if min_cov < 0.4 || mean_cov < 0.6 {
                continue;
            }
            // Coverage first; among equally covered outlines the larger (a printed pattern
            // inside a card or note gives smaller ones).
            let score = mean_cov * (0.5 + 0.5 * min_cov) + 0.1 * (area / image_area).sqrt();
            found.push(QuadHypothesis { quad: qc, score });
            if found.len() > 400 {
                found.sort_by(|a, b| b.score.total_cmp(&a.score));
                found.truncate(200);
            }
        }
    }
    found.sort_by(|a, b| b.score.total_cmp(&a.score));
    // Drop near-duplicates (the same outline from slightly different lines).
    let mut out: Vec<QuadHypothesis> = Vec::new();
    for h in found {
        let dup = out.iter().any(|o| (0..4).all(|i| (0..4).any(|j| dist(o.quad[j], h.quad[i]) < 2.0)));
        if !dup {
            out.push(h);
            if out.len() >= MAX_VERIFIED {
                break;
            }
        }
    }
    out
}

/// Median size (RGB distance) of the colour step across edge a->b on the
/// working image, inside versus outside at 2.5 px.
fn edge_step(work: &ColorWork, a: P, b: P) -> f64 {
    let len = dist(a, b);
    let (dx, dy) = ((b.x - a.x) / len, (b.y - a.y) / len);
    let (nx, ny) = (-dy, dx);
    let mut steps = Vec::with_capacity(24);
    for s in 0..24 {
        let t = 0.15 + 0.7 * (s as f64 + 0.5) / 24.0;
        let (px, py) = (a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
        let i = work.bilinear(px + 2.5 * nx, py + 2.5 * ny);
        let o = work.bilinear(px - 2.5 * nx, py - 2.5 * ny);
        steps.push(js::hypot(&[i[0] - o[0], i[1] - o[1], i[2] - o[2]]));
    }
    sort_numbers(&mut steps);
    steps[steps.len() >> 1]
}

/// Minimum score of a returned outline (edge coverage, inlier fraction and
/// contrast, about 1 for a clean outline).
const CARD_MIN_SCORE: f64 = 0.5;

/// Minimum median colour step across an edge, in levels.
const CARD_MIN_STEP: f64 = 10.0;

/// Bilinear RGB at full resolution.
fn rgb_at(rgb: &[u8], w: usize, h: usize, x: f64, y: f64) -> [f64; 3] {
    let (mut fx, mut fy) = (x - 0.5, y - 0.5);
    if fx < 0.0 { fx = 0.0 } else if fx > w as f64 - 1.001 { fx = w as f64 - 1.001 }
    if fy < 0.0 { fy = 0.0 } else if fy > h as f64 - 1.001 { fy = h as f64 - 1.001 }
    let (x0, y0) = (fx as usize, fy as usize);
    let (ax, ay) = (fx - x0 as f64, fy - y0 as f64);
    let i = (y0 * w + x0) * 3;
    let j = i + 3 * w;
    let v = |k: usize| rgb[k] as f64;
    [0, 1, 2].map(|c| (v(i + c) * (1.0 - ax) + v(i + 3 + c) * ax) * (1.0 - ay) + (v(j + c) * (1.0 - ax) + v(j + 3 + c) * ax) * ay)
}

/// Mean colour on lines parallel to edge a->b, shifted outwards by
/// `0.5 * j - 2` px for `j` in `0..n` (samples over the middle 70 % of the edge).
fn parallel_profile(rgb: &[u8], w: usize, h: usize, a: P, b: P, n: usize) -> Vec<[f64; 3]> {
    let len = dist(a, b);
    let (dx, dy) = ((b.x - a.x) / len, (b.y - a.y) / len);
    let (ox, oy) = (dy, -dx);
    let count = js::max([16.0, js::min([48.0, (0.7 * len).floor()])]) as usize;
    (0..n).map(|j| {
        let d = 0.5 * j as f64 - 2.0;
        let mut m = [0.0; 3];
        for s in 0..count {
            let t = 0.15 + 0.7 * (s as f64 + 0.5) / count as f64;
            let c = rgb_at(rgb, w, h, a.x + (b.x - a.x) * t + ox * d, a.y + (b.y - a.y) * t + oy * d);
            for k in 0..3 {
                m[k] += c[k] / count as f64;
            }
        }
        m
    }).collect()
}

/// Outer edge: minimum colour gradient (levels per px) of the edge-averaged profile.
const OUTER_MIN_GRADIENT: f64 = 6.0;

/// The outer edge found at offset `d` (gradient peak `peak`) of edge a->b,
/// located on six stretches of the edge separately (so it need not be
/// exactly parallel) and fitted with a line: each stretch's averaged profile
/// must peak within 1.5 px of `d` at no less than half `peak`, and the six
/// points must lie within 0.7 px RMS of the line.
fn outer_edge_line(rgb: &[u8], w: usize, h: usize, a: P, b: P, d: f64, peak: f64) -> Option<Line> {
    let len = dist(a, b);
    let (dx, dy) = ((b.x - a.x) / len, (b.y - a.y) / len);
    let (ox, oy) = (dy, -dx);
    let mut pts = Vec::with_capacity(6);
    for c in 0..6 {
        let (t0, t1) = (0.15 + 0.7 * c as f64 / 6.0, 0.15 + 0.7 * (c + 1) as f64 / 6.0);
        let count = js::max([4.0, js::min([24.0, (len * (t1 - t0)).floor()])]) as usize;
        // Offsets d - 2.5 .. d + 2.5 in 0.25 px steps.
        let prof: Vec<[f64; 3]> = (0..21).map(|j| {
            let o = d - 2.5 + 0.25 * j as f64;
            let mut m = [0.0; 3];
            for s in 0..count {
                let t = t0 + (t1 - t0) * (s as f64 + 0.5) / count as f64;
                let c = rgb_at(rgb, w, h, a.x + (b.x - a.x) * t + ox * o, a.y + (b.y - a.y) * t + oy * o);
                for k in 0..3 {
                    m[k] += c[k] / count as f64;
                }
            }
            m
        }).collect();
        let g = |j: usize| js::hypot(&[prof[j + 2][0] - prof[j - 2][0], prof[j + 2][1] - prof[j - 2][1], prof[j + 2][2] - prof[j - 2][2]]);
        let (mut best, mut bj) = (f64::NEG_INFINITY, 0);
        for j in 4..=16 {
            let v = g(j);
            if v > best {
                best = v;
                bj = j;
            }
        }
        if best < 0.5 * peak || bj <= 4 || bj >= 16 {
            return None;
        }
        let (gm, g0, gp) = (g(bj - 1), best, g(bj + 1));
        let den = gm - 2.0 * g0 + gp;
        let off = if den < 0.0 { js::max([-1.0, js::min([1.0, 0.5 * (gm - gp) / den])]) } else { 0.0 };
        let o = d - 2.5 + 0.25 * (bj as f64 + off);
        let t = 0.5 * (t0 + t1);
        pts.push(EdgePoint { x: a.x + (b.x - a.x) * t + ox * o, y: a.y + (b.y - a.y) * t + oy * o, w: best });
    }
    let line = fit_line(&pts);
    let ss: f64 = pts.iter().map(|p| (line.nx * p.x + line.ny * p.y - line.c).powi(2)).sum();
    ((ss / pts.len() as f64).sqrt() <= 0.7).then_some(line)
}

/// Move each refined edge out to the outermost separate edge within 8 % of
/// the adjacent sides' length: a banknote's printed border band (or a printed
/// frame on a card) lies inside its true edge. The colour is averaged along
/// lines parallel to the edge (texture that is not a parallel straight edge
/// averages out) and its gradient profiled outwards; an outer edge is a peak
/// of at least [`OUTER_MIN_GRADIENT`], separated from the current edge by a
/// valley under 70 % of its height, and sharp and alone: the gradient from
/// 3 px further out to the end of the profile (at least 8 px beyond the
/// search range) stays under a third of its height (a soft shadow is not
/// sharp; speckled or grained backgrounds do not stay quiet). It is then refined to a straight
/// edge parallel to the current one.
fn push_edges_outward(rgb: &[u8], w: usize, h: usize, quad: [P; 4], fits: &[EdgeFit]) -> Option<[P; 4]> {
    let mut lines: Vec<Line> = fits.iter().map(|f| f.line).collect();
    for i in 0..4 {
        let (a, b) = (quad[i], quad[(i + 1) % 4]);
        let adjacent = 0.5 * (dist(quad[(i + 3) % 4], a) + dist(b, quad[(i + 2) % 4]));
        let reach = 0.17 * adjacent;
        if reach < 2.0 {
            continue;
        }
        // Index j is offset 0.5 j - 2 px; the gradient at j spans j-1..j+1 (1 px).
        let n = (2.0 * (reach + 10.0)).ceil() as usize + 1;
        let prof = parallel_profile(rgb, w, h, a, b, n);
        let mut g = vec![0.0; n];
        for j in 1..n - 1 {
            g[j] = js::hypot(&[prof[j + 1][0] - prof[j - 1][0], prof[j + 1][1] - prof[j - 1][1], prof[j + 1][2] - prof[j - 1][2]]);
        }
        let idx = |d: f64| (2.0 * (d + 2.0)).round() as usize;
        let base = lines[i];
        let mut j = idx(reach).min(n - 9);
        while j > idx(1.5) {
            let v = g[j];
            let peak = v >= OUTER_MIN_GRADIENT && v >= g[j - 1] && v > g[j + 1]
                && g[j + 6] < v / 3.0
                && g[j + 6..n - 1].iter().all(|&x| x < v / 3.0);
            let valley = (idx(0.0)..j).map(|k| g[k]).fold(f64::INFINITY, f64::min);
            if peak && valley < 0.7 * v {
                let d = 0.5 * j as f64 - 2.0;
                if let Some(l) = outer_edge_line(rgb, w, h, a, b, d, v) {
                    let parallel = (l.nx * base.nx + l.ny * base.ny).abs() >= (2.0f64).to_radians().cos();
                    if parallel {
                        lines[i] = l;
                        break;
                    }
                }
            }
            j -= 1;
        }
    }
    let mut corners = [P { x: 0.0, y: 0.0 }; 4];
    for i in 0..4 {
        let p = intersect(lines[(i + 3) % 4], lines[i])?;
        if !p.x.is_finite() || !p.y.is_finite() {
            return None;
        }
        corners[i] = p;
    }
    Some(corners)
}

/// Every edge of a final outline is sharp on its outer side: on the colour
/// profile averaged along the edge, the gradient 3.5-5 px outside is under
/// 55 % of its peak within 1 px of the edge (for a Gaussian-blurred step that
/// is a blur sigma under about 3.2 px). A soft shadow's boundary, which can
/// be fitted as a straight edge just outside the reference, is not.
fn edges_sharp(rgb: &[u8], w: usize, h: usize, quad: &[P; 4]) -> bool {
    (0..4).all(|i| {
        let (a, b) = (quad[i], quad[(i + 1) % 4]);
        let prof = parallel_profile(rgb, w, h, a, b, 19);
        let g = |j: usize| js::hypot(&[prof[j + 1][0] - prof[j - 1][0], prof[j + 1][1] - prof[j - 1][1], prof[j + 1][2] - prof[j - 1][2]]);
        // Index j is offset 0.5 j - 2: |d| <= 1 is j 2..=6, d in 3.5..=5 is j 11..=14.
        let peak = (2..=6).map(g).fold(0.0, f64::max);
        let outer = (11..=14).map(g).fold(0.0, f64::max);
        peak > 0.0 && outer < 0.55 * peak
    })
}

/// Fail-closed check of a final outline: beyond none of its edges (out to
/// 17 % of the adjacent sides' length) is there another sharp edge parallel
/// to it, even a weak one (a gradient peak of at least 2.5 levels per px,
/// 12 % of the edge's own and 3 times the median gradient beyond the edge, halving within 3 px further out, and found at the
/// same offset all along the edge by [`outer_edge_line`], which speckle is
/// not). Such an edge means the outline may be a printed border inside the
/// reference.
fn outermost(rgb: &[u8], w: usize, h: usize, quad: &[P; 4]) -> bool {
    (0..4).all(|i| {
        let (a, b) = (quad[i], quad[(i + 1) % 4]);
        let adjacent = 0.5 * (dist(quad[(i + 3) % 4], a) + dist(b, quad[(i + 2) % 4]));
        let reach = js::max([3.0, 0.17 * adjacent]);
        let n = (2.0 * (reach + 6.0)).ceil() as usize + 1;
        let prof = parallel_profile(rgb, w, h, a, b, n);
        let mut g = vec![0.0; n];
        for j in 1..n - 1 {
            g[j] = js::hypot(&[prof[j + 1][0] - prof[j - 1][0], prof[j + 1][1] - prof[j - 1][1], prof[j + 1][2] - prof[j - 1][2]]);
        }
        let idx = |d: f64| (2.0 * (d + 2.0)).round() as usize;
        let edge = (idx(-1.0)..=idx(1.0)).map(|j| g[j]).fold(0.0, f64::max);
        // The background's own level: the median gradient beyond the edge (speckle, grain).
        let mut beyond: Vec<f64> = g[idx(2.5)..n - 1].to_vec();
        sort_numbers(&mut beyond);
        let noise = beyond[beyond.len() >> 1];
        let floor = js::max([2.5, 0.12 * edge, 3.0 * noise]);
        !(idx(2.5)..=idx(reach).min(n - 8)).any(|j| {
            let v = g[j];
            v >= floor && v >= g[j - 1] && v > g[j + 1] && g[j + 6] < 0.5 * v
                && (idx(1.0)..j).any(|k| g[k] < 0.8 * v)
                && outer_edge_line(rgb, w, h, a, b, 0.5 * j as f64 - 2.0, v).is_some()
        })
    })
}

/// The paper detector's `refine_edge` on colour, without a polarity: each
/// sample line is averaged over +-3 px along the edge, and the edge across it
/// is where the RGB distance between the mean colours 0.5-2 px to either side
/// peaks (box windows, so speckle averages out). A printed face whose colours
/// alternate along the edge (stripes, a chip, embossing) still gives one edge.
fn refine_edge_color(rgb: &[u8], w: usize, h: usize, a: P, b: P, radius: f64, end_margin: f64) -> Option<EdgeFit> {
    let (wf, hf) = (w as f64, h as f64);
    let len = dist(a, b);
    let (dx, dy) = ((b.x - a.x) / len, (b.y - a.y) / len);
    let (nx, ny) = (-dy, dx);
    let count = js::max([12.0, js::min([160.0, js_round(len / 4.0)])]);
    let step = 0.5;
    let ns = js_round(radius / step) as i64;
    // Profile from -ns - 5 to ns + 5 half-pixel steps; index = k + ns + 5.
    let pad = 5i64;
    let mut profile = vec![[0f64; 3]; (2 * (ns + pad) + 1) as usize];
    let mut found: Vec<EdgePoint> = Vec::new();
    let margin = js::max([end_margin * len, radius + 2.0]);
    for s in 0..count as usize {
        let t = margin + (len - 2.0 * margin) * (s as f64 + 0.5) / count;
        let (px, py) = (a.x + dx * t, a.y + dy * t);
        for k in -ns - pad..=ns + pad {
            let o = k as f64 * step;
            let mut v = [0.0; 3];
            for tt in [-3.0, -1.5, 0.0, 1.5, 3.0] {
                let c = rgb_at(rgb, w, h, px + nx * o + dx * tt, py + ny * o + dy * tt);
                for ch in 0..3 {
                    v[ch] += c[ch] / 5.0;
                }
            }
            profile[(k + ns + pad) as usize] = v;
        }
        // Step at k: mean colour 0.5-2 px on one side against the other.
        let step_at = |k: i64| {
            let i = k + ns + pad;
            let mut d = [0.0; 3];
            for j in 1..=4 {
                let (p, q) = (profile[(i + j) as usize], profile[(i - j) as usize]);
                for ch in 0..3 {
                    d[ch] += (p[ch] - q[ch]) / 4.0;
                }
            }
            js::hypot(&d)
        };
        let (mut best_k, mut best) = (0i64, f64::NEG_INFINITY);
        for k in -ns..=ns {
            let d = step_at(k);
            if d > best {
                best = d;
                best_k = k;
            }
        }
        if best_k <= -ns || best_k >= ns || best <= 0.0 {
            continue;
        }
        let (dm, d0, dp) = (step_at(best_k - 1), best, step_at(best_k + 1));
        let den = dm - 2.0 * d0 + dp;
        let off = if den < 0.0 { js::max([-1.0, js::min([1.0, 0.5 * (dm - dp) / den])]) } else { 0.0 };
        let o = (best_k as f64 + off) * step;
        let (x, y) = (px + nx * o, py + ny * o);
        if x < 0.0 || y < 0.0 || x > wf || y > hf {
            continue;
        }
        found.push(EdgePoint { x, y, w: best });
    }
    if found.len() < 8 {
        return None;
    }
    let residual = |line: &Line, p: &EdgePoint| line.nx * p.x + line.ny * p.y - line.c;
    let mut pts = found.clone();
    let mut line = fit_line(&pts);
    for _ in 0..4 {
        let res: Vec<f64> = found.iter().map(|p| residual(&line, p).abs()).collect();
        let mut sorted = res.clone();
        sort_numbers(&mut sorted);
        let mad = sorted[sorted.len() >> 1] * 1.4826;
        let thr = js::max([0.6, 2.5 * mad]);
        pts = found.iter().zip(&res).filter(|(_, &r)| r <= thr).map(|(p, _)| *p).collect();
        if pts.len() < 8 {
            return None;
        }
        line = fit_line(&pts);
    }
    let mut ss = 0.0;
    for p in &pts {
        let r = residual(&line, p);
        ss += r * r;
    }
    Some(EdgeFit { line, inlier_fraction: pts.len() as f64 / count, rms: (ss / pts.len() as f64).sqrt() })
}

struct Accepted {
    detection: Detection,
    matched: ReferenceMatch,
    area: f64,
}

/// Find an ID-1 card or a US banknote (of `allowed`, which must be a subset of
/// [`CARD_BILL_REFERENCES`]) with the camera intrinsics (required; cards and
/// banknotes are never matched without them): straight edges on a
/// colour-gradient map at two scales, quads from pairs of opposite lines,
/// edges refined at full resolution on colour without a polarity (skipping
/// the rounded corners) and moved out past a printed border, sharp-edge and
/// outermost checks, a minimum score, then the metric shape decided by
/// [`match_reference_among`] with [`CARD_INTRINSICS_TOLERANCE`]. Only an
/// outline whose shape matches an allowed reference is returned; of nested
/// matching outlines the outer one. `Ok(None)` when nothing convincing is found.
pub fn detect_card_or_banknote(rgb: &[u8], width: u32, height: u32, intrinsics: &CameraIntrinsics,
                               allowed: &[Reference]) -> Result<Option<(Detection, ReferenceMatch)>, ReferenceError> {
    check_image(rgb, width, height, limits::REFERENCE_MAX_EDGE)?;
    if allowed.is_empty() || !allowed.iter().all(|&r| is_card_bill(r)) {
        return err("the card detector decides only between id1_card and us_banknote");
    }
    intrinsics_for(intrinsics, width, height)?;
    let intrinsics = Some(intrinsics);
    let (w, h) = (width as usize, height as usize);
    let k = js::max([1.0, (js::max([w as f64, h as f64]) / EDGE_MAX_SIDE).ceil()]) as usize;
    let lo = allowed.iter().map(|r| r.aspect()).fold(f64::INFINITY, f64::min);
    let hi = allowed.iter().map(|r| r.aspect()).fold(0.0, f64::max);
    // Two scales: the working image, and half of it (heavy speckle or grain averages out there).
    // Hypotheses carry full-resolution corners and the colour steps measured at their scale.
    let mut hypotheses: Vec<(QuadHypothesis, [f64; 4], f64)> = Vec::new();
    for ks in [k, 2 * k] {
        let work = downscale_rgb(rgb, w, h, ks);
        if work.sw < 16 || work.sh < 16 {
            continue;
        }
        let g = gradient(&work);
        let lines = edge_lines(&g);
        let found = quad_hypotheses(&g, &lines, (lo / 1.5, hi * 1.4));
        let kf = ks as f64;
        for hyp in found {
            let steps = [0, 1, 2, 3].map(|i| edge_step(&work, hyp.quad[i], hyp.quad[(i + 1) % 4]));
            hypotheses.push((QuadHypothesis { quad: hyp.quad.map(|p| P { x: p.x * kf, y: p.y * kf }), score: hyp.score }, steps, kf));
        }
    }
    hypotheses.sort_by(|a, b| b.0.score.total_cmp(&a.0.score));
    let tol = 2.0 * k as f64;
    let mut distinct: Vec<(QuadHypothesis, [f64; 4], f64)> = Vec::new();
    for h in hypotheses {
        if !distinct.iter().any(|o| (0..4).all(|i| (0..4).any(|j| dist(o.0.quad[j], h.0.quad[i]) < tol))) {
            distinct.push(h);
            if distinct.len() >= MAX_VERIFIED {
                break;
            }
        }
    }
    let mut accepted: Vec<Accepted> = Vec::new();
    for (hyp, steps, kf) in &distinct {
        let (steps, kf) = (*steps, *kf);
        // Once an outline is accepted, only a larger one around it can still be chosen.
        if let Some(first) = accepted.first() {
            let area = signed_area(&hyp.quad).abs();
            let c = first.detection.corners.iter().fold([0.0, 0.0], |s, p| [s[0] + p[0] / 4.0, s[1] + p[1] / 4.0]);
            let q = hyp.quad.map(|p| [p.x, p.y]);
            if area <= first.area || !inside_quad_tol(&q, c, 0.0) {
                continue;
            }
        }
        if js::min(steps) < CARD_MIN_STEP {
            continue;
        }
        let coarse = hyp.quad;
        let refine = |quad: &[P; 4], radius: f64| -> Option<([P; 4], Vec<EdgeFit>)> {
            let mut fits = Vec::with_capacity(4);
            for i in 0..4 {
                fits.push(refine_edge_color(rgb, w, h, quad[i], quad[(i + 1) % 4], radius, CARD_END_MARGIN)?);
            }
            let mut corners = [P { x: 0.0, y: 0.0 }; 4];
            for i in 0..4 {
                let p = intersect(fits[(i + 3) % 4].line, fits[i].line)?;
                if !p.x.is_finite() || !p.y.is_finite() {
                    return None;
                }
                corners[i] = p;
            }
            Some((corners, fits))
        };
        let Some((c1, _)) = refine(&coarse, js::max([4.0, 2.0 * kf + 3.0])) else { continue };
        let Some((quad, fits)) = refine(&c1, 3.0) else { continue };
        let shift = js::max((0..4).map(|i| dist(quad[i], coarse[i])));
        let valid = fits.iter().all(|e| e.inlier_fraction >= 0.6 && e.rms <= 1.0)
            && shift <= js::max([6.0, 3.0 * kf])
            && corner_angles_ok(&quad, 35.0)
            && quad.iter().all(|p| p.x >= 1.0 && p.y >= 1.0 && p.x <= w as f64 - 1.0 && p.y <= h as f64 - 1.0);
        if !valid {
            continue;
        }
        let Some(quad) = push_edges_outward(rgb, w, h, quad, &fits) else { continue };
        if !(corner_angles_ok(&quad, 35.0)
            && quad.iter().all(|p| p.x >= 1.0 && p.y >= 1.0 && p.x <= w as f64 - 1.0 && p.y <= h as f64 - 1.0)) {
            continue;
        }
        if !edges_sharp(rgb, w, h, &quad) {
            continue;
        }
        if !outermost(rgb, w, h, &quad) {
            continue;
        }
        let inlier = js::min(fits.iter().map(|e| e.inlier_fraction));
        let score = hyp.score * js::min([1.0, inlier / 0.8]) * js::min([1.0, js::min(steps) / 30.0]).sqrt();
        let detection = finish(quad, score, aspect_of(&quad), w, h);
        if score < CARD_MIN_SCORE {
            continue;
        }
        if let Ok(matched) = match_reference_among(&detection, intrinsics, allowed)? {
            let qd = detection.corners.map(|[x, y]| P { x, y });
            accepted.push(Accepted { area: signed_area(&qd).abs(), detection, matched });
        }
    }
    if accepted.is_empty() {
        return Ok(None);
    }
    // Hypotheses are in score order: the first is the best. Prefer an outline of the
    // same reference that contains it (the note's edge rather than its printed border).
    let best = &accepted[0];
    let mut pick = 0;
    for (i, a) in accepted.iter().enumerate().skip(1) {
        if a.matched.reference == best.matched.reference && a.area > accepted[pick].area && a.area <= 1.6 * best.area
            && best.detection.corners.iter().all(|&p| inside_quad_tol(&a.detection.corners, p, 1.0)) {
            pick = i;
        }
    }
    let a = accepted.swap_remove(pick);
    Ok(Some((a.detection, a.matched)))
}

/// The point is inside the clockwise quad or within `tol` of it.
fn inside_quad_tol(q: &[[f64; 2]; 4], p: [f64; 2], tol: f64) -> bool {
    let quad = clockwise(q.map(|[x, y]| P { x, y }));
    (0..4).all(|i| {
        let (a, b) = (quad[i], quad[(i + 1) % 4]);
        let len = dist(a, b);
        // Inward normal of a clockwise (y-down) quad is (-dy, dx).
        let (nx, ny) = (-(b.y - a.y) / len, (b.x - a.x) / len);
        (p[0] - a.x) * nx + (p[1] - a.y) * ny >= -tol
    })
}

// ================================================================ no-tap entry

/// Options for [`detect_reference`] (the `options_json` of
/// `pm_detect_reference`). All members are optional.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReferenceRequest {
    /// `"diamond-mobile"` limits the image to 1024 px on its longest side.
    pub profile: Option<Profile>,
    pub intrinsics: Option<CameraIntrinsics>,
    /// References to decide between; default: all paper sizes. Either paper
    /// sizes only, or `id1_card` / `us_banknote` only (the card detector).
    pub references: Option<Vec<Reference>>,
    /// Detector options (JavaScript names); default: the JS defaults.
    pub detector: Option<DetectOptions>,
    /// Tap-to-select: outline the rectangle at this point with
    /// [`detect_paper_at`] instead of searching the whole photo.
    pub tap: Option<Tap>,
}

/// A tap in image coordinates (pixel `(i, j)` covers `[i, i+1] x [j, j+1]`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tap {
    pub x: f64,
    pub y: f64,
}

/// A found and matched reference with its planar calibration.
#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceResult {
    pub detection: Detection,
    pub matched: ReferenceMatch,
    /// `calibrate_rectangle` with the reference's width (metres) on edge 1->2.
    pub calibration: Result<Calibration, String>,
}

impl ReferenceResult {
    /// The `ok` member of `pm_detect_reference`.
    pub fn to_json(&self) -> Value {
        let (calibration, calibration_error) = match &self.calibration {
            Ok(c) => (serde_json::to_value(c).unwrap_or(Value::Null), Value::Null),
            Err(e) => (Value::Null, Value::String(e.clone())),
        };
        let (w, h) = self.matched.reference.size_mm();
        json!({
            "reference": self.matched.reference,
            "reference_size_m": [w / 1000.0, h / 1000.0],
            "corners": self.matched.corners,
            "score": self.detection.score,
            "aspect": self.detection.aspect,
            "reference_score": self.matched.score,
            "method": self.matched.method,
            "measured_aspect": self.matched.measured_aspect,
            "alternatives": self.matched.alternatives,
            "calibration": calibration,
            "calibration_error": calibration_error,
            "review_required": true,
            "accuracy_validated": false,
        })
    }
}

/// Result of [`detect_reference`].
#[derive(Clone, Debug, PartialEq)]
pub enum ReferenceOutcome {
    Found(Box<ReferenceResult>),
    /// Nothing decided. `detection` is set when a sheet was found but no
    /// reference could be decided (without a tap).
    NotFound { reason: String, detection: Option<Detection>, refusal: Option<NoMatch> },
    /// With a tap only: a rectangle was outlined at the tap but its shape
    /// matches no allowed paper size (a screen, a card, a sign). The corners
    /// are still usable with a known length, e.g. a screen diagonal.
    Outlined { reason: String, detection: Detection, refusal: NoMatch },
}

impl ReferenceOutcome {
    /// The full `pm_detect_reference` envelope (`{"ok": ...}`).
    pub fn to_json(&self) -> Value {
        match self {
            ReferenceOutcome::Found(r) => json!({ "ok": r.to_json() }),
            ReferenceOutcome::NotFound { reason, detection, refusal } => json!({
                "ok": null,
                "reason": reason,
                "detection": detection.as_ref().map(|d| json!({"corners": d.corners, "score": d.score, "aspect": d.aspect})),
                "alternatives": refusal.as_ref().map(|r| r.alternatives.clone()).unwrap_or_default(),
                "measured_aspect": refusal.as_ref().and_then(|r| r.measured_aspect),
            }),
            ReferenceOutcome::Outlined { reason, detection, refusal } => json!({ "ok": {
                "reference": null,
                "reason": reason,
                "reference_size_m": null,
                "corners": detection.corners,
                "score": detection.score,
                "aspect": detection.aspect,
                "reference_score": null,
                "method": null,
                "measured_aspect": refusal.measured_aspect,
                "alternatives": refusal.alternatives,
                "calibration": null,
                "calibration_error": null,
                "review_required": true,
                "accuracy_validated": false,
            }}),
        }
    }
}

/// 2D calibration: detect a sheet (or, with `request.tap`, outline the
/// rectangle at the tap), decide which reference it is, and calibrate the
/// photo plane from its corners. Inputs over the profile's
/// limits are rejected (never truncated); the detector downscales internally.
pub fn detect_reference(rgb: &[u8], width: u32, height: u32, request: &ReferenceRequest)
                        -> Result<ReferenceOutcome, ReferenceError> {
    check_image(rgb, width, height, limits::reference_max_edge(request.profile))?;
    let allowed = request.references.as_deref().unwrap_or(&PAPER_REFERENCES);
    check_allowed(allowed)?;
    if let Some(k) = &request.intrinsics {
        intrinsics_for(k, width, height)?;
    }
    let cards = allowed.iter().filter(|&&r| is_card_bill(r)).count();
    if cards > 0 {
        if cards != allowed.len() {
            return err("references must be all paper sizes or all of id1_card / us_banknote, not a mix");
        }
        if request.tap.is_some() || request.detector.is_some() {
            return err("tap and detector options apply to paper references only");
        }
        let Some(k) = &request.intrinsics else {
            return Ok(ReferenceOutcome::NotFound { reason: CARD_NEEDS_INTRINSICS.into(), detection: None, refusal: None });
        };
        return Ok(match detect_card_or_banknote(rgb, width, height, k, allowed)? {
            Some((detection, matched)) => {
                let (w_mm, h_mm) = matched.reference.size_mm();
                let corners: Vec<Point2> = matched.corners.iter().map(|&[x, y]| Point2 { x, y }).collect();
                let calibration = quick::calibrate_rectangle(&corners, w_mm / 1000.0, h_mm / 1000.0)
                    .map_err(|e| e.message().to_string());
                ReferenceOutcome::Found(Box::new(ReferenceResult { detection, matched, calibration }))
            }
            None => ReferenceOutcome::NotFound { reason: "no card or banknote found".into(), detection: None, refusal: None },
        });
    }
    let options = request.detector.unwrap_or_default();
    let found = match request.tap {
        Some(Tap { x, y }) => detect_paper_at(rgb, width, height, [x, y], &options)?,
        None => detect_paper(rgb, width, height, &options)?,
    };
    let Some(detection) = found else {
        let reason = if request.tap.is_some() { "nothing outlined at the tap" } else { "no sheet of paper found" };
        return Ok(ReferenceOutcome::NotFound { reason: reason.into(), detection: None, refusal: None });
    };
    let matched = match match_reference_among(&detection, request.intrinsics.as_ref(), allowed)? {
        Ok(m) => m,
        Err(no) if request.tap.is_some() => {
            let reason = format!("outlined, but its shape matches no known paper size ({})", no.reason);
            return Ok(ReferenceOutcome::Outlined { reason, detection, refusal: no });
        }
        Err(no) => {
            return Ok(ReferenceOutcome::NotFound { reason: no.reason.clone(), detection: Some(detection), refusal: Some(no) });
        }
    };
    let (w_mm, h_mm) = matched.reference.size_mm();
    let corners: Vec<Point2> = matched.corners.iter().map(|&[x, y]| Point2 { x, y }).collect();
    let calibration = quick::calibrate_rectangle(&corners, w_mm / 1000.0, h_mm / 1000.0).map_err(|e| e.message().to_string());
    Ok(ReferenceOutcome::Found(Box::new(ReferenceResult { detection, matched, calibration })))
}

// ====================================================================== tests

#[cfg(test)]
mod tests {
    use super::*;

    /// Project a w x h mm sheet (corners (0,0),(w,0),(w,h),(0,h)) through
    /// K = [f 0 cx; 0 f cy] after tilt (x), pan (y) and roll (z) rotations.
    fn project(wh: (f64, f64), f: f64, size: (f64, f64), tilt: f64, pan: f64, roll: f64, d: f64) -> [[f64; 2]; 4] {
        let (a, b, c) = (tilt.to_radians(), pan.to_radians(), roll.to_radians());
        let rx = [[1.0, 0.0, 0.0], [0.0, a.cos(), -a.sin()], [0.0, a.sin(), a.cos()]];
        let ry = [[b.cos(), 0.0, b.sin()], [0.0, 1.0, 0.0], [-b.sin(), 0.0, b.cos()]];
        let rz = [[c.cos(), -c.sin(), 0.0], [c.sin(), c.cos(), 0.0], [0.0, 0.0, 1.0]];
        let mul = |m: [[f64; 3]; 3], n: [[f64; 3]; 3]| {
            let mut o = [[0.0; 3]; 3];
            for i in 0..3 { for j in 0..3 { for k in 0..3 { o[i][j] += m[i][k] * n[k][j]; } } }
            o
        };
        let r = mul(mul(rx, ry), rz);
        let (w, h) = wh;
        [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].map(|[u, v]| {
            let p = [u - w / 2.0, v - h / 2.0, 0.0];
            let x: Vec<f64> = (0..3).map(|i| r[i][0] * p[0] + r[i][1] * p[1]).collect();
            let z = x[2] + d;
            [f * x[0] / z + size.0 / 2.0, f * x[1] / z + size.1 / 2.0]
        })
    }

    fn detection(q: [[f64; 2]; 4], size: (f64, f64)) -> Detection {
        let ordered = order_corner_pairs(q);
        let quad = ordered.map(|[x, y]| P { x, y });
        Detection { corners: ordered, score: 1.0, aspect: aspect_of(&quad), image_width: size.0 as u32, image_height: size.1 as u32 }
    }

    fn intr(f: f64, size: (f64, f64)) -> CameraIntrinsics {
        CameraIntrinsics { fx: f, fy: f, cx: size.0 / 2.0, cy: size.1 / 2.0, width: size.0, height: size.1 }
    }

    const SIZE: (f64, f64) = (1024.0, 768.0);

    #[test]
    fn papers_under_moderate_perspective_match_with_intrinsics() {
        for (r, views) in [
            (Reference::UsLetter, [(28.0, -12.0, 7.0), (-20.0, 25.0, 100.0), (35.0, 0.0, -30.0)]),
            (Reference::A4, [(-24.0, 18.0, -20.0), (30.0, 10.0, 80.0), (0.0, 35.0, 5.0)]),
            (Reference::UsLegal, [(22.0, 20.0, 95.0), (-30.0, -15.0, 10.0), (15.0, 30.0, 45.0)]),
        ] {
            for (tilt, pan, roll) in views {
                let q = project(r.size_mm(), 880.0, SIZE, tilt, pan, roll, 900.0);
                let d = detection(q, SIZE);
                let m = match_reference(&d, Some(&intr(880.0, SIZE))).unwrap_or_else(|| panic!("{r:?} {tilt} {pan} {roll}"));
                assert_eq!(m.reference, r);
                assert_eq!(m.method, MatchMethod::Intrinsics);
                assert!((m.measured_aspect / r.aspect() - 1.0).abs() < 1e-9, "{}", m.measured_aspect);
                assert_eq!(m.score, 1.0);
                // Focal length 4 % off still decides the same.
                let m = match_reference(&d, Some(&intr(880.0 * 1.04, SIZE))).unwrap();
                assert_eq!(m.reference, r);
            }
        }
    }

    #[test]
    fn intrinsics_for_a_larger_raster_are_scaled() {
        let q = project(Reference::A4.size_mm(), 880.0, SIZE, 25.0, -15.0, 10.0, 800.0);
        let k = CameraIntrinsics { fx: 3520.0, fy: 3520.0, cx: 2048.0, cy: 1536.0, width: 4096.0, height: 3072.0 };
        assert_eq!(match_reference(&detection(q, SIZE), Some(&k)).unwrap().reference, Reference::A4);
        let wrong_shape = CameraIntrinsics { width: 4096.0, height: 2304.0, ..k };
        assert!(match_reference_among(&detection(q, SIZE), Some(&wrong_shape), &PAPER_REFERENCES).is_err());
    }

    #[test]
    fn ambiguous_aspect_is_refused() {
        // Exactly between letter and A4 (geometric mean of the aspects), seen frontally.
        let aspect = (Reference::UsLetter.aspect() * Reference::A4.aspect()).sqrt();
        let q = project((200.0, 200.0 * aspect), 880.0, SIZE, 0.0, 0.0, 0.0, 900.0);
        let d = detection(q, SIZE);
        assert!(match_reference(&d, Some(&intr(880.0, SIZE))).is_none());
        let refusal = match_reference_among(&d, None, &PAPER_REFERENCES).unwrap().unwrap_err();
        assert!(refusal.reason.starts_with("ambiguous"), "{}", refusal.reason);
        assert_eq!(refusal.alternatives.len(), 3);
        // Restricting the allowed references removes the ambiguity.
        let m = match_reference_among(&d, None, &[Reference::UsLetter, Reference::UsLegal]).unwrap().unwrap();
        assert_eq!(m.reference, Reference::UsLetter);
    }

    #[test]
    fn square_is_rejected() {
        // Strongly tilted square: its image aspect is sheet-like (about 1.3).
        let q = project((200.0, 200.0), 880.0, SIZE, 40.0, 5.0, 3.0, 650.0);
        let d = detection(q, SIZE);
        assert!(d.aspect > 1.2, "{}", d.aspect);
        let refusal = match_reference_among(&d, Some(&intr(880.0, SIZE)), &PAPER_REFERENCES).unwrap().unwrap_err();
        assert!((refusal.measured_aspect.unwrap() - 1.0).abs() < 1e-6);
        assert!(refusal.reason.contains("no allowed reference"), "{}", refusal.reason);
        // Without intrinsics the steep view is refused too.
        assert!(match_reference(&d, None).is_none());
    }

    #[test]
    fn frontal_sheets_match_without_intrinsics_and_steep_ones_are_refused() {
        for r in PAPER_REFERENCES {
            let q = project(r.size_mm(), 880.0, SIZE, 4.0, -3.0, 12.0, 1000.0);
            let m = match_reference(&detection(q, SIZE), None).unwrap();
            assert_eq!((m.reference, m.method), (r, MatchMethod::ImageAspect));
        }
        let q = project(Reference::UsLetter.size_mm(), 880.0, SIZE, 40.0, 0.0, 0.0, 700.0);
        assert!(match_reference(&detection(q, SIZE), None).is_none());
    }

    #[test]
    fn wrong_camera_breaks_orthogonality_and_is_refused() {
        let q = project(Reference::UsLetter.size_mm(), 880.0, SIZE, 35.0, 30.0, 0.0, 700.0);
        let d = detection(q, SIZE);
        let refusal = match_reference_among(&d, Some(&intr(300.0, SIZE)), &PAPER_REFERENCES).unwrap().unwrap_err();
        assert!(refusal.reason.contains("not a rectangle"), "{}", refusal.reason);
    }

    #[test]
    #[cfg(feature = "experimental-cards")]
    fn cards_and_bills_match_and_business_cards_do_not() {
        let k = intr(880.0, SIZE);
        for (r, views) in [
            (Reference::Id1Card, [(25.0, -10.0, 30.0), (-15.0, 30.0, 100.0), (35.0, 5.0, -60.0)]),
            (Reference::UsBanknote, [(-20.0, 15.0, 10.0), (30.0, -20.0, 80.0), (5.0, 35.0, 170.0)]),
        ] {
            for (tilt, pan, roll) in views {
                let q = project(r.size_mm(), 880.0, SIZE, tilt, pan, roll, 300.0);
                let m = match_reference_among(&detection(q, SIZE), Some(&k), &CARD_BILL_REFERENCES).unwrap().unwrap();
                assert_eq!((m.reference, m.method), (r, MatchMethod::Intrinsics));
            }
            // Without intrinsics even a frontal card or note is refused.
            let q = project(r.size_mm(), 880.0, SIZE, 0.0, 0.0, 20.0, 400.0);
            let no = match_reference_among(&detection(q, SIZE), None, &CARD_BILL_REFERENCES).unwrap().unwrap_err();
            assert_eq!(no.reason, CARD_NEEDS_INTRINSICS);
        }
        // A business card (89 x 51 mm) and a book cover (1.5) are refused with intrinsics.
        for size in [(51.0, 89.0), (152.0, 228.0)] {
            let q = project(size, 880.0, SIZE, 20.0, 10.0, 15.0, 300.0 * size.0 / 51.0);
            assert!(match_reference_among(&detection(q, SIZE), Some(&k), &CARD_BILL_REFERENCES).unwrap().is_err());
        }
        // A legal-shaped outline is not a card without intrinsics (it was within the old image-aspect tolerance).
        let q = project(Reference::UsLegal.size_mm(), 880.0, SIZE, 0.0, 0.0, 0.0, 1200.0);
        assert!(match_reference_among(&detection(q, SIZE), None, &[Reference::Id1Card]).unwrap().is_err());
        assert!(match_reference_among(&detection(q, SIZE), None, &[]).is_err());
    }

    #[test]
    #[cfg(not(feature = "experimental-cards"))]
    fn cards_and_banknotes_are_switched_off() {
        let px = vec![128u8; 64 * 48 * 3];
        for refs in [vec![Reference::Id1Card], vec![Reference::UsBanknote], vec![Reference::Id1Card, Reference::A4]] {
            let req = ReferenceRequest { references: Some(refs), ..Default::default() };
            assert_eq!(detect_reference(&px, 64, 48, &req).unwrap_err().0, CARD_BANKNOTE_OFF);
        }
    }

    #[test]
    #[cfg(feature = "experimental-cards")]
    fn mixed_reference_sets_and_card_options_are_rejected() {
        let px = vec![128u8; 64 * 48 * 3];
        let mixed = ReferenceRequest { references: Some(vec![Reference::Id1Card, Reference::A4]), ..Default::default() };
        assert!(detect_reference(&px, 64, 48, &mixed).unwrap_err().0.contains("mix"));
        let tap = ReferenceRequest { references: Some(vec![Reference::Id1Card]), tap: Some(Tap { x: 5.0, y: 5.0 }),
                                     ..Default::default() };
        assert!(detect_reference(&px, 64, 48, &tap).is_err());
        let cards = ReferenceRequest { references: Some(CARD_BILL_REFERENCES.to_vec()), ..Default::default() };
        let out = detect_reference(&px, 64, 48, &cards).unwrap();
        assert_eq!(out.to_json()["reason"], CARD_NEEDS_INTRINSICS);
        let k = CameraIntrinsics { fx: 60.0, fy: 60.0, cx: 32.0, cy: 24.0, width: 64.0, height: 48.0 };
        let with_k = ReferenceRequest { intrinsics: Some(k), ..cards };
        assert_eq!(detect_reference(&px, 64, 48, &with_k).unwrap().to_json()["reason"], "no card or banknote found");
        assert!(detect_card_or_banknote(&px, 64, 48, &k, &[Reference::A4]).is_err());
    }

    #[test]
    fn ordering_helper_matches_javascript() {
        let p = [[0.0, 0.0], [85.0, 0.0], [85.0, 110.0], [0.0, 110.0]];
        assert_eq!(order_corner_pairs([p[2], p[1], p[0], p[3]]), p);
        let l = [[0.0, 0.0], [110.0, 0.0], [110.0, 85.0], [0.0, 85.0]];
        assert_eq!(order_corner_pairs(l), [l[3], l[0], l[1], l[2]]);
    }

    #[test]
    fn js_round_matches_math_round() {
        for (x, r) in [(2.5, 3.0), (-2.5, -2.0), (-2.6, -3.0), (0.49999999999999994, 0.0), (1.4999, 1.0), (-0.4, 0.0)] {
            assert_eq!(js_round(x), r, "{x}");
        }
    }

    #[test]
    fn limits_fail_closed() {
        let opts = DetectOptions::default();
        assert!(detect_paper(&[0; 15 * 20 * 3], 15, 20, &opts).unwrap_err().0.contains("at least 16"));
        assert!(detect_paper(&[0; 32 * 32 * 3 - 1], 32, 32, &opts).unwrap_err().0.contains("bytes"));
        assert!(detect_paper(&[0; 32 * 32 * 3 + 3], 32, 32, &opts).is_err());
        let big = vec![0u8; 4097 * 16 * 3];
        assert!(detect_paper(&big, 4097, 16, &opts).unwrap_err().0.contains("4096"));
        let mobile = ReferenceRequest { profile: Some(Profile::DiamondMobile), ..Default::default() };
        let px = vec![0u8; 1025 * 16 * 3];
        assert!(detect_reference(&px, 1025, 16, &mobile).unwrap_err().0.contains("1024"));
        assert!(detect_reference(&px, 1025, 16, &ReferenceRequest::default()).is_ok());
        let bad = DetectOptions { max_side: 0.0, ..opts };
        assert!(detect_paper(&[0; 32 * 32 * 3], 32, 32, &bad).is_err());
    }

    #[test]
    fn blank_and_extreme_shapes_return_none() {
        let opts = DetectOptions::default();
        assert_eq!(detect_paper(&vec![128u8; 64 * 48 * 3], 64, 48, &opts).unwrap(), None);
        // 16 x 4096 with a 32 px working side: the working image has zero width.
        let tall = vec![200u8; 16 * 4096 * 3];
        assert_eq!(detect_paper(&tall, 16, 4096, &DetectOptions { max_side: 32.0, ..opts }).unwrap(), None);
        assert_eq!(detect_paper(&tall, 16, 4096, &opts).unwrap(), None);
    }

    /// Regression: a sheet seen obliquely enough that its metric long side is shorter in
    /// the image must come back with edge 1->2 on the metric short side.
    #[test]
    fn oblique_sheet_keeps_width_on_metric_short_side() {
        let (f, w, h) = (880.0, 1024.0, 768.0);
        let k = CameraIntrinsics { fx: f, fy: f, cx: w / 2.0, cy: h / 2.0, width: w, height: h };
        for tilt in [50.0f64, 55.0, 60.0] {
            let t = tilt.to_radians();
            // Portrait letter (0.2159 x 0.2794 m) on a plane tilted about x, 0.9 m away.
            let pts = [(-0.10795, -0.1397), (0.10795, -0.1397), (0.10795, 0.1397), (-0.10795, 0.1397)];
            let img: Vec<[f64; 2]> = pts.iter().map(|&(x, y)| {
                let (yc, zc) = (y * t.cos(), 0.9 + y * t.sin());
                [f * x / zc + w / 2.0, f * yc / zc + h / 2.0]
            }).collect();
            let quad = order_corner_pairs([img[0], img[1], img[2], img[3]]);
            let d = Detection { corners: quad, score: 0.9, aspect: 1.2, image_width: 1024, image_height: 768 };
            let m = match_reference_among(&d, Some(&k), &PAPER_REFERENCES).unwrap().expect("letter should match");
            assert_eq!(m.reference, Reference::UsLetter, "tilt {tilt}");
            let (ratio, _) = metric_shape(&m.corners, f, f, w / 2.0, h / 2.0).unwrap();
            assert!(ratio >= 1.0, "tilt {tilt}: edge 1->2 is the metric long side (h/w {ratio})");
        }
    }
}
