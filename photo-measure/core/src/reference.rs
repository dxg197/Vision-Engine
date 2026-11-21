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

/// Known flat references. Only the paper sizes are detected and matched now;
/// cards and banknotes are listed so the names are stable, and are rejected
/// until they have their own detector and held-out test.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Reference {
    UsLetter,
    A4,
    UsLegal,
    /// ISO/IEC 7810 ID-1 card (bank card): 85.60 x 53.98 mm. Not detected yet.
    Id1Card,
    /// US banknote: 155.956 x 66.294 mm (6.14 x 2.61 in). Not detected yet.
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

    /// Whether the current detector can find this reference.
    pub fn detectable(self) -> bool {
        PAPER_REFERENCES.contains(&self)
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

fn check_allowed(allowed: &[Reference]) -> Result<(), ReferenceError> {
    if allowed.is_empty() {
        return err("the list of allowed references is empty");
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
/// [`INTRINSICS_TOLERANCE`], with [`INTRINSICS_MARGIN`] to the runner-up.
///
/// Without intrinsics the image aspect is used with [`IMAGE_TOLERANCE`] and
/// [`IMAGE_MARGIN`], and the same decision must also come out for the metric
/// aspect under each of [`ASSUMED_FOCAL_FACTORS`]; a strongly tilted sheet
/// (whose shape depends on the camera) is refused.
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
            let tol = INTRINSICS_TOLERANCE;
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
        None => {
            let tol = IMAGE_TOLERANCE;
            let aspect = image_aspect(&q);
            let (reference, mut score) = match decide(aspect, tol, IMAGE_MARGIN, allowed) {
                Ok(v) => v,
                Err(reason) => return Ok(Err(refuse(reason, Some(aspect), tol))),
            };
            let (w, h) = (detection.image_width as f64, detection.image_height as f64);
            for factor in ASSUMED_FOCAL_FACTORS {
                let f = factor * w.max(h);
                let assumed = metric_shape(&q, f, f, w / 2.0, h / 2.0)
                    .map(|(ratio, _)| ratio)
                    .and_then(|ratio| decide(ratio, tol, IMAGE_MARGIN, allowed).ok());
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

// ================================================================ no-tap entry

/// Options for [`detect_reference`] (the `options_json` of
/// `pm_detect_reference`). All members are optional.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReferenceRequest {
    /// `"diamond-mobile"` limits the image to 1024 px on its longest side.
    pub profile: Option<Profile>,
    pub intrinsics: Option<CameraIntrinsics>,
    /// References to decide between; default: all paper sizes.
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
    fn cards_and_bills_are_not_matched_yet() {
        let q = project(Reference::UsLetter.size_mm(), 880.0, SIZE, 0.0, 0.0, 0.0, 900.0);
        let e = match_reference_among(&detection(q, SIZE), None, &[Reference::Id1Card]).unwrap_err();
        assert!(e.0.contains("id1_card"));
        assert!(match_reference_among(&detection(q, SIZE), None, &[]).is_err());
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
