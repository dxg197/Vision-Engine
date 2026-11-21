//! Square fiducial marker detection (ArUco DICT_4X4_50), pure Rust.
//!
//! Used only for the optional AR scale check: a printed marker of known side
//! length tells whether the phone's AR session got metric scale right. The
//! detector follows OpenCV's pipeline in outline (adaptive threshold, outer
//! contours, 4-gon approximation, bit sampling, dictionary match) and refines
//! corners by fitting lines to sub-pixel edge positions.

/// OpenCV DICT_4X4_50 codes; row-major 4x4 interior, white = 1, MSB = top-left.
pub const DICT_4X4_50: [u16; 50] = [
    0xb532, 0x0f9a, 0x332d, 0x9946, 0x549e, 0x79cd, 0x9e2e, 0xc4f2, 0xfeda, 0xcf56, 0xf991, 0x11a7, 0x0eb7,
    0x2a0f, 0x24b1, 0x263e, 0x4665, 0x6600, 0x6c5e, 0x76af, 0x868b, 0xb02b, 0xccd5, 0xdd82, 0xfe47, 0x9471,
    0xace4, 0xa554, 0x2123, 0x346f, 0x4415, 0x57b2, 0x9ecf, 0xf0cb, 0x08ae, 0x0929, 0x1875, 0x04ff, 0x0df6,
    0x1c5a, 0x1718, 0x2a28, 0x328c, 0x38b2, 0x24e8, 0x2eeb, 0x2d3f, 0x4b64, 0x502e, 0x5013,
];
const MAX_CORRECTION_BITS: u32 = 1; // OpenCV's value for DICT_4X4_50
const MAX_BORDER_ERRORS: u32 = 3; // of 20 border cells
const MIN_SIDE_PX: f64 = 12.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    pub id: u16,
    /// Marker top-left, top-right, bottom-right, bottom-left (OpenCV order), pixels.
    pub corners: [[f64; 2]; 4],
    pub hamming: u32,
}

struct Gray<'a> {
    px: &'a [u8],
    w: usize,
    h: usize,
}

impl Gray<'_> {
    fn bilinear(&self, x: f64, y: f64) -> Option<f64> {
        if !(x >= 0.0 && y >= 0.0 && x <= (self.w - 1) as f64 && y <= (self.h - 1) as f64) {
            return None;
        }
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let p = |xx: usize, yy: usize| self.px[yy * self.w + xx] as f64;
        Some((p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx) * (1.0 - fy) + (p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx) * fy)
    }
}

/// Dark-foreground mask: pixel < local mean (window `win`) - `c`.
fn adaptive_threshold(g: &Gray, win: usize, c: f64) -> Vec<bool> {
    let (w, h) = (g.w, g.h);
    let mut integral = vec![0u64; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0u64;
        for x in 0..w {
            row += g.px[y * w + x] as u64;
            integral[(y + 1) * (w + 1) + x + 1] = integral[y * (w + 1) + x + 1] + row;
        }
    }
    let r = win / 2;
    let mut mask = vec![false; w * h];
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(h));
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(w));
            let sum = integral[y1 * (w + 1) + x1] + integral[y0 * (w + 1) + x0]
                - integral[y0 * (w + 1) + x1] - integral[y1 * (w + 1) + x0];
            let mean = sum as f64 / ((y1 - y0) * (x1 - x0)) as f64;
            mask[y * w + x] = (g.px[y * w + x] as f64) < mean - c;
        }
    }
    mask
}

const DIRS: [(isize, isize); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];

/// Outer boundaries of 8-connected foreground components (Moore tracing).
fn outer_contours(mask: &[bool], w: usize, h: usize, min_bbox: usize) -> Vec<Vec<(usize, usize)>> {
    let mut label = vec![0u32; w * h];
    let mut contours = Vec::new();
    let mut next = 0u32;
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !mask[start] || label[start] != 0 {
            continue;
        }
        next += 1;
        // Flood fill to label the component and find its bounding box.
        let (mut minx, mut maxx, mut miny, mut maxy) = (usize::MAX, 0, usize::MAX, 0);
        label[start] = next;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            minx = minx.min(x);
            maxx = maxx.max(x);
            miny = miny.min(y);
            maxy = maxy.max(y);
            for (dx, dy) in DIRS {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if mask[j] && label[j] == 0 {
                    label[j] = next;
                    stack.push(j);
                }
            }
        }
        // Components touching the image edge cannot be a complete marker.
        if maxx - minx + 1 < min_bbox || maxy - miny + 1 < min_bbox
            || minx == 0 || miny == 0 || maxx == w - 1 || maxy == h - 1 {
            continue;
        }
        // `start` is the component's first pixel in raster order: topmost, then leftmost.
        let inside = |x: isize, y: isize| x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h
            && label[y as usize * w + x as usize] == next;
        let (sx, sy) = ((start % w) as isize, (start / w) as isize);
        let mut contour = vec![(sx as usize, sy as usize)];
        let (mut cx, mut cy) = (sx, sy);
        let mut dir = 7usize; // we arrived "from above-left": start search pointing up-right
        let limit = 4 * (w + h) * 4;
        // Jacob's stopping criterion: stop only when leaving the start pixel
        // in the same direction as the first move (a start pixel joining two
        // lobes is passed twice).
        let mut first_move: Option<usize> = None;
        loop {
            let Some(d) = (0..8).map(|k| (dir + 6 + k) % 8)
                .find(|&d| inside(cx + DIRS[d].0, cy + DIRS[d].1)) else { break };
            if cx == sx && cy == sy {
                match first_move {
                    Some(f) if f == d => break,
                    None => first_move = Some(d),
                    _ => {}
                }
            }
            cx += DIRS[d].0;
            cy += DIRS[d].1;
            dir = d;
            if contour.len() > limit {
                break;
            }
            if !(cx == sx && cy == sy) {
                contour.push((cx as usize, cy as usize));
            }
        }
        if contour.len() >= 4 * MIN_SIDE_PX as usize / 2 {
            contours.push(contour);
        }
    }
    contours
}

fn point_line_distance(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = (dx * dx + dy * dy).sqrt();
    if len == 0.0 {
        return ((p.0 - a.0).powi(2) + (p.1 - a.1).powi(2)).sqrt();
    }
    ((p.0 - a.0) * dy - (p.1 - a.1) * dx).abs() / len
}

fn douglas_peucker(points: &[(f64, f64)], eps: f64, out: &mut Vec<usize>, lo: usize, hi: usize) {
    let (mut best, mut index) = (0.0, lo);
    for i in lo + 1..hi {
        let d = point_line_distance(points[i], points[lo], points[hi]);
        if d > best {
            best = d;
            index = i;
        }
    }
    if best > eps {
        douglas_peucker(points, eps, out, lo, index);
        out.push(index);
        douglas_peucker(points, eps, out, index, hi);
    }
}

/// Approximate a closed contour by a polygon (OpenCV-style 3% of perimeter).
fn approximate_quad(contour: &[(usize, usize)]) -> Option<[[f64; 2]; 4]> {
    let pts: Vec<(f64, f64)> = contour.iter().map(|&(x, y)| (x as f64, y as f64)).collect();
    let n = pts.len();
    let perimeter: f64 = (0..n).map(|i| {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
    }).sum();
    // Split at the two mutually farthest contour points.
    let far = |from: usize| (0..n).max_by(|&i, &j| {
        let d = |k: usize| (pts[k].0 - pts[from].0).powi(2) + (pts[k].1 - pts[from].1).powi(2);
        d(i).total_cmp(&d(j))
    }).unwrap();
    let a = far(0);
    let b = far(a);
    let (a, b) = (a.min(b), a.max(b));
    if a == b {
        return None;
    }
    let mut rotated: Vec<(f64, f64)> = pts[a..].iter().chain(pts[..a].iter()).copied().collect();
    rotated.push(rotated[0]);
    let mid = b - a;
    let eps = 0.03 * perimeter;
    let mut keep = vec![0];
    douglas_peucker(&rotated, eps, &mut keep, 0, mid);
    keep.push(mid);
    douglas_peucker(&rotated, eps, &mut keep, mid, n);
    if keep.len() != 4 {
        return None;
    }
    let quad: Vec<[f64; 2]> = keep.iter().map(|&i| [rotated[i].0, rotated[i].1]).collect();
    // Convex, with every side long enough.
    let mut sign = 0.0;
    for i in 0..4 {
        let (p, q, r) = (quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]);
        let side = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt();
        if side < MIN_SIDE_PX {
            return None;
        }
        let cross = (q[0] - p[0]) * (r[1] - q[1]) - (q[1] - p[1]) * (r[0] - q[0]);
        if cross == 0.0 || (sign != 0.0 && cross.signum() != sign) {
            return None;
        }
        sign = cross.signum();
    }
    let mut out = [quad[0], quad[1], quad[2], quad[3]];
    // Clockwise on screen (y down) = positive cross products.
    if sign < 0.0 {
        out.swap(1, 3);
    }
    Some(out)
}

/// Refine each side to sub-pixel edge positions, then intersect adjacent lines.
fn refine_corners(g: &Gray, quad: &[[f64; 2]; 4]) -> Option<[[f64; 2]; 4]> {
    let mut lines = Vec::with_capacity(4); // (point on line, unit direction)
    for i in 0..4 {
        let (a, b) = (quad[i], quad[(i + 1) % 4]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = (dx * dx + dy * dy).sqrt();
        let (ux, uy) = (dx / len, dy / len);
        let (nx, ny) = (-uy, ux);
        let samples = ((len / 3.0) as usize).clamp(6, 60);
        let mut edge = Vec::with_capacity(samples);
        for s in 0..samples {
            let t = 0.15 + 0.7 * s as f64 / (samples - 1) as f64;
            let (px, py) = (a[0] + dx * t, a[1] + dy * t);
            // Gradient magnitude profile across the edge, 0.25 px steps over +-3 px.
            let mut profile = Vec::with_capacity(25);
            for k in -12i32..=12 {
                let o = k as f64 * 0.25;
                let f = |e: f64| g.bilinear(px + nx * (o + e), py + ny * (o + e));
                match (f(0.5), f(-0.5)) {
                    (Some(p), Some(m)) => profile.push((o, (p - m).abs())),
                    _ => break,
                }
            }
            if profile.len() < 25 {
                continue;
            }
            let k = (1..24).max_by(|&i, &j| profile[i].1.total_cmp(&profile[j].1)).unwrap();
            let (l, c, r) = (profile[k - 1].1, profile[k].1, profile[k + 1].1);
            if c < 10.0 {
                continue;
            }
            let denom = l - 2.0 * c + r;
            let shift = if denom.abs() > 1e-9 { (0.5 * (l - r) / denom).clamp(-0.5, 0.5) } else { 0.0 };
            let o = profile[k].0 + shift * 0.25;
            edge.push((px + nx * o, py + ny * o));
        }
        if edge.len() < 4 {
            return None;
        }
        lines.push(fit_line(&edge)?);
    }
    let mut out = [[0.0; 2]; 4];
    for i in 0..4 {
        // Corner i joins side i-1 (ending at i) and side i (starting at i).
        let (p, u) = lines[(i + 3) % 4];
        let (q, v) = lines[i];
        let det = u.0 * (-v.1) - u.1 * (-v.0);
        if det.abs() < 1e-6 {
            return None;
        }
        let (rx, ry) = (q.0 - p.0, q.1 - p.1);
        let t = (rx * (-v.1) - ry * (-v.0)) / det;
        out[i] = [p.0 + u.0 * t, p.1 + u.1 * t];
        if (out[i][0] - quad[i][0]).hypot(out[i][1] - quad[i][1]) > 3.0 {
            return None;
        }
    }
    Some(out)
}

/// Total-least-squares line with one round of outlier trimming.
fn fit_line(points: &[(f64, f64)]) -> Option<((f64, f64), (f64, f64))> {
    let fit = |pts: &[(f64, f64)]| {
        let n = pts.len() as f64;
        let (mx, my) = pts.iter().fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n));
        let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
        for p in pts {
            sxx += (p.0 - mx).powi(2);
            sxy += (p.0 - mx) * (p.1 - my);
            syy += (p.1 - my).powi(2);
        }
        let angle = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        ((mx, my), (angle.cos(), angle.sin()))
    };
    let (c, d) = fit(points);
    let residual = |p: &(f64, f64)| ((p.0 - c.0) * d.1 - (p.1 - c.1) * d.0).abs();
    let kept: Vec<(f64, f64)> = points.iter().copied().filter(|p| residual(p) < 0.75).collect();
    if kept.len() < 4 {
        return None;
    }
    Some(fit(&kept))
}

/// Homography mapping the unit grid square [0,1]^2 to the quad (corner 0 at (0,0), 1 at (1,0), ...).
fn square_to_quad(q: &[[f64; 2]; 4]) -> [f64; 9] {
    let (x0, y0, x1, y1, x2, y2, x3, y3) = (q[0][0], q[0][1], q[1][0], q[1][1], q[2][0], q[2][1], q[3][0], q[3][1]);
    let (dx1, dx2, dx3) = (x1 - x2, x3 - x2, x0 - x1 + x2 - x3);
    let (dy1, dy2, dy3) = (y1 - y2, y3 - y2, y0 - y1 + y2 - y3);
    let den = dx1 * dy2 - dx2 * dy1;
    let g = (dx3 * dy2 - dx2 * dy3) / den;
    let h = (dx1 * dy3 - dx3 * dy1) / den;
    [x1 - x0 + g * x1, x3 - x0 + h * x3, x0, y1 - y0 + g * y1, y3 - y0 + h * y3, y0, g, h, 1.0]
}

/// Mean intensity of each of the 6x6 cells (inner 60% of each cell).
fn sample_cells(g: &Gray, quad: &[[f64; 2]; 4]) -> Option<[f64; 36]> {
    let m = square_to_quad(quad);
    let mut cells = [0.0; 36];
    for r in 0..6 {
        for c in 0..6 {
            let mut sum = 0.0;
            for sy in 0..4 {
                for sx in 0..4 {
                    let u = (c as f64 + 0.2 + 0.6 * (sx as f64 + 0.5) / 4.0) / 6.0;
                    let v = (r as f64 + 0.2 + 0.6 * (sy as f64 + 0.5) / 4.0) / 6.0;
                    let w = m[6] * u + m[7] * v + m[8];
                    sum += g.bilinear((m[0] * u + m[1] * v + m[2]) / w, (m[3] * u + m[4] * v + m[5]) / w)?;
                }
            }
            cells[r * 6 + c] = sum / 16.0;
        }
    }
    Some(cells)
}

fn decode(cells: &[f64; 36]) -> Option<(u16, u32, usize)> {
    let (lo, hi) = cells.iter().fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
    if hi - lo < 30.0 {
        return None;
    }
    let threshold = 0.5 * (lo + hi);
    let white = |r: usize, c: usize| cells[r * 6 + c] > threshold;
    let border_errors = (0..6).flat_map(|i| [(0, i), (5, i), (i, 0), (i, 5)])
        .filter(|&(r, c)| (r == 0 || r == 5 || c == 0 || c == 5) && white(r, c)).count() as u32;
    // Corners of the ring are counted twice above; 24 visits cover 20 cells.
    if border_errors > MAX_BORDER_ERRORS {
        return None;
    }
    let mut best: Option<(u16, u32, usize)> = None;
    for rotation in 0..4 {
        // Rotation k reads the grid as if corner k were the marker's top-left.
        let mut code = 0u16;
        for r in 0..4 {
            for c in 0..4 {
                let (rr, cc) = match rotation {
                    0 => (r, c),
                    1 => (c, 3 - r),
                    2 => (3 - r, 3 - c),
                    _ => (3 - c, r),
                };
                code = (code << 1) | white(rr + 1, cc + 1) as u16;
            }
        }
        for (id, &word) in DICT_4X4_50.iter().enumerate() {
            let d = (word ^ code).count_ones();
            if d <= MAX_CORRECTION_BITS && best.map_or(true, |b| d < b.1) {
                best = Some((id as u16, d, rotation));
            }
        }
    }
    best
}

/// Detect DICT_4X4_50 markers in an 8-bit grayscale image.
pub fn detect(gray: &[u8], width: usize, height: usize) -> Vec<Detection> {
    let g = Gray { px: gray, w: width, h: height };
    let mut found: Vec<Detection> = Vec::new();
    for win in [13usize, 23, 33, 53] {
        let mask = adaptive_threshold(&g, win, 7.0);
        for contour in outer_contours(&mask, width, height, MIN_SIDE_PX as usize) {
            let Some(rough) = approximate_quad(&contour) else { continue };
            let Some(quad) = refine_corners(&g, &rough) else { continue };
            let Some(cells) = sample_cells(&g, &quad) else { continue };
            let Some((id, hamming, rotation)) = decode(&cells) else { continue };
            // Rotation k means the grid's corner k is the marker's top-left.
            let corners = [quad[rotation], quad[(rotation + 1) % 4], quad[(rotation + 2) % 4], quad[(rotation + 3) % 4]];
            let centre = |c: &[[f64; 2]; 4]| ((c[0][0] + c[2][0]) / 2.0, (c[0][1] + c[2][1]) / 2.0);
            let (cx, cy) = centre(&corners);
            let side = (corners[0][0] - corners[1][0]).hypot(corners[0][1] - corners[1][1]);
            let duplicate = found.iter().any(|d| {
                let (dx, dy) = centre(&d.corners);
                d.id == id && (dx - cx).hypot(dy - cy) < 0.25 * side
            });
            if !duplicate {
                found.push(Detection { id, corners, hamming });
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Draw marker `id` (6x6 cells incl. border) axis-aligned with a white margin.
    fn render(id: usize, cell: usize, margin: usize) -> (Vec<u8>, usize, usize) {
        let side = 6 * cell + 2 * margin;
        let mut img = vec![255u8; side * side];
        let code = DICT_4X4_50[id];
        for r in 0..6 {
            for c in 0..6 {
                let white = r > 0 && r < 5 && c > 0 && c < 5 && (code >> (15 - ((r - 1) * 4 + (c - 1)))) & 1 == 1;
                for y in 0..cell {
                    for x in 0..cell {
                        img[(margin + r * cell + y) * side + margin + c * cell + x] = if white { 255 } else { 0 };
                    }
                }
            }
        }
        (img, side, side)
    }

    #[test]
    fn detects_every_id_with_opencv_corner_order() {
        for id in 0..50 {
            let (img, w, h) = render(id, 10, 20);
            let found = detect(&img, w, h);
            assert_eq!(found.len(), 1, "id {id}");
            assert_eq!(found[0].id as usize, id);
            // Edges lie on pixel boundaries: marker spans [20, 80) -> edges at 19.5 and 79.5.
            let expect = [[19.5, 19.5], [79.5, 19.5], [79.5, 79.5], [19.5, 79.5]];
            for (c, e) in found[0].corners.iter().zip(expect) {
                assert!((c[0] - e[0]).abs() < 0.2 && (c[1] - e[1]).abs() < 0.2, "id {id}: {c:?} vs {e:?}");
            }
        }
    }

    #[test]
    fn rotated_marker_keeps_physical_top_left() {
        let (img, w, h) = render(7, 10, 20);
        // Rotate 90 degrees clockwise: (x, y) -> (h-1-y, x).
        let mut rot = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                rot[x * h + (h - 1 - y)] = img[y * w + x];
            }
        }
        let found = detect(&rot, h, w);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, 7);
        // Marker top-left (19.5, 19.5) maps to (h-1-19.5, 19.5) = (79.5, 19.5).
        let tl = found[0].corners[0];
        assert!((tl[0] - 79.5).abs() < 0.2 && (tl[1] - 19.5).abs() < 0.2, "{tl:?}");
    }

    #[test]
    fn contour_through_a_joining_start_pixel_visits_both_lobes() {
        // A "^" shape: the topmost-leftmost pixel joins two diagonal arms.
        let (w, h) = (80, 80);
        let mut mask = vec![false; w * h];
        for k in 0..30 {
            for t in 0..3 {
                mask[(10 + k) * w + 40 - k + t] = true; // left arm
                mask[(10 + k) * w + 40 + k + t] = true; // right arm
            }
        }
        let contours = outer_contours(&mask, w, h, 12);
        assert_eq!(contours.len(), 1);
        let xs: Vec<usize> = contours[0].iter().map(|p| p.0).collect();
        assert!(*xs.iter().min().unwrap() <= 12 && *xs.iter().max().unwrap() >= 68, "{:?}", (xs.iter().min(), xs.iter().max()));
    }

    #[test]
    fn blank_and_noise_images_find_nothing() {
        assert!(detect(&vec![200u8; 120 * 120], 120, 120).is_empty());
        let mut s = 1u32;
        let noise: Vec<u8> = (0..160 * 160).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s as u8 }).collect();
        assert!(detect(&noise, 160, 160).is_empty());
    }
}
