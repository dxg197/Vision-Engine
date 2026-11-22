#![cfg(feature = "experimental-cards")]
//! Card and banknote detection (`reference::detect_card_or_banknote` through
//! `detect_reference`) on small procedural scenes rendered here: a flat object
//! projected through a pinhole camera, supersampled, on a textured
//! background. The pre-registered evaluation (synthetic renders, criteria
//! C1-C6) is `photo-measure-vision-integration/scripts/render_card_bill.py`,
//! `examples/reference_eval.rs` and `scripts/score_card_bill.py`; these tests
//! only pin the behaviour of a few clear cases.

use photo_measure_core::reference::{
    detect_reference, CameraIntrinsics, Reference, ReferenceOutcome, ReferenceRequest,
};

const W: usize = 1024;
const H: usize = 768;
const F: f64 = 900.0;

type M3 = [[f64; 3]; 3];

fn mul(a: &M3, b: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                o[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    o
}

fn inverse(m: &M3) -> M3 {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]
}

/// Homography from object millimetres (centred) to image pixels: roll about
/// the normal, then tilt about the image x axis, at `dist` mm, centred on (px, py).
fn homography(roll: f64, tilt: f64, dist: f64, px: f64, py: f64) -> M3 {
    let (cr, sr) = (roll.to_radians().cos(), roll.to_radians().sin());
    let (ct, st) = (tilt.to_radians().cos(), tilt.to_radians().sin());
    let rz = [[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]];
    let rx = [[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]];
    let r = mul(&rx, &rz);
    let t = [(px - W as f64 / 2.0) / F * dist, (py - H as f64 / 2.0) / F * dist, dist];
    let k = [[F, 0.0, W as f64 / 2.0], [0.0, F, H as f64 / 2.0], [0.0, 0.0, 1.0]];
    let rt = [[r[0][0], r[0][1], t[0]], [r[1][0], r[1][1], t[1]], [r[2][0], r[2][1], t[2]]];
    mul(&k, &rt)
}

fn apply(h: &M3, x: f64, y: f64) -> [f64; 2] {
    let z = h[2][0] * x + h[2][1] * y + h[2][2];
    [(h[0][0] * x + h[0][1] * y + h[0][2]) / z, (h[1][0] * x + h[1][1] * y + h[1][2]) / z]
}

struct Object {
    long: f64,
    short: f64,
    radius: f64,
    /// Colour at object coordinates (mm from the centre), inside the outline.
    face: fn(f64, f64) -> [f64; 3],
}

fn inside(o: &Object, u: f64, v: f64) -> bool {
    let (au, av) = (u.abs(), v.abs());
    if au > o.long / 2.0 || av > o.short / 2.0 {
        return false;
    }
    let dx = (au - (o.long / 2.0 - o.radius)).max(0.0);
    let dy = (av - (o.short / 2.0 - o.radius)).max(0.0);
    o.radius == 0.0 || dx * dx + dy * dy <= o.radius * o.radius
}

/// Render the object over a speckled grey-brown background; returns RGB8 and
/// the projected straight-edge corners.
fn render(o: &Object, h: &M3) -> (Vec<u8>, Vec<[f64; 2]>) {
    let hinv = inverse(h);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut px = vec![0u8; W * H * 3];
    for y in 0..H {
        for x in 0..W {
            let shade = 0.85 + 0.15 * (x as f64 / W as f64);
            let n = 6.0 * (rnd() - 0.5);
            let mut c = [0.0; 3];
            let mut cover = 0.0;
            for sy in 0..3 {
                for sx in 0..3 {
                    let (fx, fy) = (x as f64 + (sx as f64 + 0.5) / 3.0, y as f64 + (sy as f64 + 0.5) / 3.0);
                    let [u, v] = apply(&hinv, fx, fy);
                    if inside(o, u, v) {
                        let f = (o.face)(u, v);
                        for k in 0..3 {
                            c[k] += f[k] / 9.0;
                        }
                        cover += 1.0 / 9.0;
                    }
                }
            }
            let bg = [118.0, 104.0, 92.0];
            for k in 0..3 {
                let v = (c[k] + (1.0 - cover) * bg[k]) * shade + n;
                px[(y * W + x) * 3 + k] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .iter()
        .map(|&(a, b)| apply(h, a * o.long / 2.0, b * o.short / 2.0))
        .collect();
    (px, corners)
}

fn intrinsics() -> CameraIntrinsics {
    CameraIntrinsics { fx: F, fy: F, cx: W as f64 / 2.0, cy: H as f64 / 2.0, width: W as f64, height: H as f64 }
}

fn request(k: Option<CameraIntrinsics>) -> ReferenceRequest {
    ReferenceRequest {
        references: Some(vec![Reference::Id1Card, Reference::UsBanknote]),
        intrinsics: k,
        ..Default::default()
    }
}

/// Corner RMS against the truth, over the four cyclic starts.
fn rms(found: &[[f64; 2]; 4], truth: &[[f64; 2]]) -> f64 {
    (0..4)
        .map(|s| {
            let e: f64 = (0..4)
                .map(|i| {
                    let (a, b) = (found[(i + s) % 4], truth[i]);
                    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
                })
                .sum();
            (e / 4.0).sqrt()
        })
        .fold(f64::INFINITY, f64::min)
}

fn blue_card(_: f64, v: f64) -> [f64; 3] {
    [40.0, 90.0 + v, 200.0]
}

fn note(u: f64, v: f64) -> [f64; 3] {
    // Pale green paper with a darker printed border band 2.5-6.5 mm from the edge.
    let m = (78.0 - u.abs()).min(33.15 - v.abs());
    if (2.5..6.5).contains(&m) { [96.0, 126.0, 104.0] } else { [206.0, 220.0, 198.0] }
}

fn white_card(_: f64, _: f64) -> [f64; 3] {
    [244.0, 243.0, 238.0]
}

#[test]
fn tilted_card_is_found_at_its_straight_edges() {
    let card = Object { long: 85.6, short: 53.98, radius: 3.18, face: blue_card };
    let h = homography(25.0, 22.0, 330.0, 500.0, 390.0);
    let (px, truth) = render(&card, &h);
    for k in [Some(intrinsics()), None] {
        let out = detect_reference(&px, W as u32, H as u32, &request(k)).unwrap();
        if k.is_none() {
            // Without intrinsics cards and banknotes are always refused.
            assert_eq!(out.to_json()["reason"], "card and banknote references need camera intrinsics");
            continue;
        }
        let ReferenceOutcome::Found(r) = out else { panic!("card not found: {}", out.to_json()) };
        assert_eq!(r.matched.reference, Reference::Id1Card);
        let e = rms(&r.matched.corners, &truth);
        assert!(e <= 1.0, "corner RMS {e}");
        let json = r.to_json();
        assert_eq!(json["reference"], "id1_card");
        assert_eq!((json["review_required"].clone(), json["accuracy_validated"].clone()), (true.into(), false.into()));
        assert!(r.calibration.is_ok());
    }
}

#[test]
fn banknote_is_found_at_its_edge_not_its_printed_border() {
    let bill = Object { long: 156.0, short: 66.3, radius: 0.0, face: note };
    let h = homography(-30.0, 15.0, 480.0, 520.0, 380.0);
    let (px, truth) = render(&bill, &h);
    let out = detect_reference(&px, W as u32, H as u32, &request(Some(intrinsics()))).unwrap();
    let ReferenceOutcome::Found(r) = out else { panic!("note not found: {}", out.to_json()) };
    assert_eq!(r.matched.reference, Reference::UsBanknote);
    let e = rms(&r.matched.corners, &truth);
    assert!(e <= 1.0, "corner RMS {e}");
}

#[test]
fn business_card_and_cut_off_card_are_refused() {
    let business = Object { long: 89.0, short: 51.0, radius: 0.0, face: white_card };
    let h = homography(10.0, 15.0, 330.0, 512.0, 384.0);
    let (px, _) = render(&business, &h);
    for k in [Some(intrinsics()), None] {
        let out = detect_reference(&px, W as u32, H as u32, &request(k)).unwrap();
        assert!(!matches!(out, ReferenceOutcome::Found(_)), "business card matched: {}", out.to_json());
    }
    let card = Object { long: 85.6, short: 53.98, radius: 3.18, face: blue_card };
    let h = homography(5.0, 10.0, 300.0, 40.0, 384.0);
    let (px, _) = render(&card, &h);
    for k in [Some(intrinsics()), None] {
        let out = detect_reference(&px, W as u32, H as u32, &request(k)).unwrap();
        assert!(!matches!(out, ReferenceOutcome::Found(_)), "cut-off card matched: {}", out.to_json());
    }
}
