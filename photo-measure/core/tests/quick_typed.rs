//! Typed-API checks that JSON fixtures cannot express (NaN and infinities in
//! every numeric slot), the box argument-order contract, and a no-panic sweep
//! over hostile inputs for both API layers.

use photo_measure_core::quick::{self, json, Point2, Point3};
use serde_json::{json, Value};

const NON_FINITE: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

fn p2(x: f64, y: f64) -> Point2 {
    Point2 { x, y }
}
fn p3(x: f64, y: f64, z: f64) -> Point3 {
    Point3 { x, y, z }
}

fn err<T: std::fmt::Debug>(r: quick::QuickResult<T>) -> String {
    r.expect_err("expected rejection").message().to_owned()
}

fn known_target() -> quick::KnownTargetInput {
    quick::KnownTargetInput {
        a: p2(400.0, 480.0),
        b: p2(900.0, 480.0),
        known_length_m: 1.0,
        intrinsics: quick::Intrinsics { fx: 1000.0, fy: 1000.0, cx: 640.0, cy: 480.0, width: 1280.0, height: 960.0 },
        image_width: 1280.0,
        image_height: 960.0,
    }
}

#[test]
fn readme_examples() {
    let r = quick::known_target_range(&known_target()).unwrap();
    assert_eq!(r.depth_m, 2.0);
    assert_eq!(r.midpoint_coordinate_system, "camera-x-right-y-down-z-forward");
    let f = quick::calibrate_focal_from_frontoparallel(&quick::FocalInput {
        known_length_m: 0.5,
        depth_m: 2.0,
        a: p2(400.0, 400.0),
        b: p2(650.0, 400.0),
        image_width: 1280.0,
        image_height: 960.0,
    })
    .unwrap();
    assert_eq!((f.fx, f.fy, f.cx, f.cy), (1000.0, 1000.0, 640.0, 480.0));
    assert!(f.is_approximate);
    assert_eq!(f.method, "single-reference-square-pixel-estimate");
    let g = quick::ground_range(&quick::GroundRangeInput {
        camera_height_m: 1.5,
        depression_deg: 30.0,
        height_uncertainty_m: None,
        angle_uncertainty_deg: None,
    })
    .unwrap();
    assert!((g.slant_m - 3.0).abs() < 1e-12);
    assert_eq!(g.interval_kind, "deterministic-input-bounds");
    let room = quick::room_from_points(
        &[p3(0.0, 0.0, 0.0), p3(4.0, 0.0, 0.0), p3(4.0, 0.0, 3.0), p3(0.0, 0.0, 3.0)],
        &quick::RoomOptions { height_m: Some(2.5), level_tolerance_m: None },
    )
    .unwrap();
    assert_eq!((room.floor_area_m2, room.perimeter_m, room.volume_m3), (12.0, 14.0, Some(30.0)));
    let v = serde_json::to_value(quick::room_from_points(&[p3(0.0, 0.0, 0.0), p3(4.0, 0.0, 0.0), p3(4.0, 0.0, 3.0)], &Default::default()).unwrap()).unwrap();
    assert_eq!(v["volumeM3"], Value::Null);
    assert_eq!(v["heightM"], Value::Null);
}

#[test]
fn box_argument_order_is_width_height_depth() {
    // Capture order is origin, width, depth, height (examples/core-box-capture.json).
    let capture = [p3(0.0, 0.0, 0.0), p3(0.4, 0.0, 0.0), p3(0.0, 0.0, 0.2), p3(0.0, 0.3, 0.0)];
    let b = quick::box_from_edges(capture[0], capture[1], capture[3], capture[2], &Default::default()).unwrap();
    assert_eq!((b.width_m, b.height_m, b.depth_m), (0.4, 0.3, 0.2));
}

#[test]
fn typed_api_rejects_non_finite_numbers_like_js() {
    for bad in NON_FINITE {
        // planar
        let corners = [p2(100.0, 100.0), p2(500.0, 100.0), p2(500.0, 300.0), p2(100.0, 300.0)];
        assert_eq!(err(quick::calibrate_rectangle(&corners, bad, 1.0)), "Enter a positive reference width and height.");
        assert_eq!(err(quick::calibrate_rectangle(&corners, 1.0, bad)), "Enter a positive reference width and height.");
        for i in 0..4 {
            for (x, y) in [(bad, 1.0), (1.0, bad)] {
                let mut c = corners;
                c[i] = p2(x, y);
                assert_eq!(err(quick::calibrate_rectangle(&c, 0.1, 0.05)), "Choose a valid point inside the photo.");
            }
        }
        let cal = quick::calibrate_rectangle(&corners, 0.1, 0.05).unwrap();
        assert_eq!(err(quick::map_point(&cal, p2(bad, 1.0))), "Choose a valid point inside the photo.");
        assert_eq!(err(quick::measure(&cal, p2(1.0, 1.0), p2(1.0, bad))), "Choose a valid point inside the photo.");
        for i in 0..9 {
            let mut c = cal.clone();
            c.matrix[i] = bad;
            assert_eq!(err(quick::map_point(&c, p2(1.0, 1.0))), "Choose a valid reference rectangle first.");
        }
        assert_eq!(err(quick::polygon_area(&[p2(0.0, 0.0), p2(bad, 0.0)])), "Choose a valid point inside the photo.");

        // known-target range: every numeric field
        let t = known_target();
        let cases: Vec<(quick::KnownTargetInput, &str)> = vec![
            ({ let mut m = t; m.known_length_m = bad; m }, "Known length in meters must be a finite number."),
            ({ let mut m = t; m.image_width = bad; m }, "Image width and height must be positive integer pixel dimensions."),
            ({ let mut m = t; m.intrinsics.height = bad; m }, "Image width and height must be positive integer pixel dimensions."),
            ({ let mut m = t; m.intrinsics.fx = bad; m }, "Horizontal focal length in pixels must be a finite number."),
            ({ let mut m = t; m.intrinsics.fy = bad; m }, "Vertical focal length in pixels must be a finite number."),
            ({ let mut m = t; m.intrinsics.cx = bad; m }, "Principal point x must be a finite number."),
            ({ let mut m = t; m.intrinsics.cy = bad; m }, "Principal point y must be a finite number."),
            ({ let mut m = t; m.a.x = bad; m }, "First endpoint x must be a finite number."),
            ({ let mut m = t; m.b.y = bad; m }, "Second endpoint y must be a finite number."),
        ];
        for (input, message) in cases {
            assert_eq!(err(quick::known_target_range(&input)), message);
        }

        let g = quick::GroundRangeInput { camera_height_m: 1.5, depression_deg: 30.0, height_uncertainty_m: Some(0.1), angle_uncertainty_deg: Some(1.0) };
        assert_eq!(err(quick::ground_range(&quick::GroundRangeInput { camera_height_m: bad, ..g })), "Camera height in meters must be a finite number.");
        assert_eq!(err(quick::ground_range(&quick::GroundRangeInput { depression_deg: bad, ..g })), "Downward angle in degrees must be a finite number.");
        assert_eq!(err(quick::ground_range(&quick::GroundRangeInput { height_uncertainty_m: Some(bad), ..g })), "Height bound in meters must be a finite number.");
        assert_eq!(err(quick::ground_range(&quick::GroundRangeInput { angle_uncertainty_deg: Some(bad), ..g })), "Angle bound in degrees must be a finite number.");

        assert_eq!(err(quick::distance_3d(p3(0.0, bad, 0.0), p3(0.0, 0.0, 0.0))), "First point y must be a finite number.");
        let (o, x, y, z) = (p3(0.0, 0.0, 0.0), p3(1.0, 0.0, 0.0), p3(0.0, 1.0, 0.0), p3(0.0, 0.0, 1.0));
        assert_eq!(err(quick::box_from_edges(o, x, y, p3(0.0, 0.0, bad), &Default::default())), "Depth endpoint z must be a finite number.");
        assert_eq!(
            err(quick::box_from_edges(o, x, y, z, &quick::BoxOptions { orthogonality_tolerance_deg: Some(bad) })),
            "Orthogonality tolerance must be a finite number."
        );
        let floor = [p3(0.0, 0.0, 0.0), p3(4.0, 0.0, 0.0), p3(4.0, 0.0, 3.0)];
        assert_eq!(err(quick::room_from_points(&[floor[0], floor[1], p3(4.0, bad, 3.0)], &Default::default())), "Floor point 3 y must be a finite number.");
        assert_eq!(
            err(quick::room_from_points(&floor, &quick::RoomOptions { height_m: Some(bad), level_tolerance_m: None })),
            "Room height in meters must be a finite number."
        );
        assert_eq!(
            err(quick::room_from_points(&floor, &quick::RoomOptions { height_m: None, level_tolerance_m: Some(bad) })),
            "Floor level tolerance must be a finite number."
        );
    }
}

#[test]
fn tolerance_message_uses_javascript_number_formatting() {
    let (o, x, y) = (p3(0.0, 0.0, 0.0), p3(1.0, 0.0, 0.0), p3(0.0, 1.0, 0.0));
    let z = p3(0.0, 0.1, 1.0);
    let message = err(quick::box_from_edges(o, x, y, z, &quick::BoxOptions { orthogonality_tolerance_deg: Some(1e-7) }));
    assert!(message.contains("within 1e-7 degrees"), "{message}");
}

/// Small deterministic generator for hostile inputs.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn f64(&mut self) -> f64 {
        match self.next() % 12 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => f64::MAX,
            6 => f64::MIN_POSITIVE / 3.0,
            7 => 1e300,
            _ => (self.next() as f64 / (1u64 << 31) as f64 - 0.5) * 10f64.powi((self.next() % 12) as i32),
        }
    }
    fn value(&mut self, depth: u32) -> Value {
        match self.next() % if depth > 2 { 5 } else { 8 } {
            0 => Value::Null,
            1 => json!(self.next() % 2 == 0),
            2 => json!("2026-01-01T12:00:00Z"),
            3 | 4 => serde_json::Number::from_f64(self.f64()).map(Value::Number).unwrap_or(json!(1)),
            5 | 6 => {
                let mut o = serde_json::Map::new();
                for key in ["x", "y", "z", "a", "b", "matrix", "corners", "intrinsics", "fx", "width", "height", "points", "normal", "heightM", "sessionId", "source", "timestamp"] {
                    if self.next() % 3 == 0 {
                        o.insert(key.into(), self.value(depth + 1));
                    }
                }
                Value::Object(o)
            }
            _ => Value::Array((0..self.next() % 10).map(|_| self.value(depth + 1)).collect()),
        }
    }
}

#[test]
fn hostile_inputs_never_panic() {
    let mut g = Lcg(0xD1A_2026);
    for _ in 0..20_000 {
        let v: Vec<Value> = (0..5).map(|_| g.value(0)).collect();
        let _ = json::calibrate_rectangle(&v[0], &v[1], &v[2]);
        let _ = json::map_point(&v[0], &v[1]);
        let _ = json::measure(&v[0], &v[1], &v[2]);
        let _ = json::polygon_area(&v[0]);
        let _ = json::measure_with_options(&v[0], &v[1], &v[2], Some(&v[3]));
        let _ = json::measure_area(&v[0], &v[1], Some(&v[2]));
        let _ = json::known_target_range(&v[0]);
        let _ = json::calibrate_focal_from_frontoparallel(&v[0]);
        let _ = json::ground_range(&v[0]);
        let _ = json::distance_3d(&v[0], &v[1]);
        let _ = json::box_from_edges(&v[0], &v[1], &v[2], &v[3], Some(&v[4]));
        let _ = json::room_from_points(&v[0], Some(&v[1]));
        let _ = json::validate_capture(&v[0]);

        let pts: Vec<Point2> = (0..g.next() % 6).map(|_| p2(g.f64(), g.f64())).collect();
        let w = g.f64();
        let h = g.f64();
        if let Ok(cal) = quick::calibrate_rectangle(&pts, w, h) {
            let _ = quick::measure(&cal, p2(g.f64(), g.f64()), p2(g.f64(), g.f64()));
        }
        let cal = quick::Calibration { matrix: (0..9).map(|_| g.f64()).collect(), corners: pts.clone(), width: 1.0, height: 1.0 };
        let _ = quick::measure(&cal, p2(g.f64(), g.f64()), p2(g.f64(), g.f64()));
        let _ = quick::polygon_area(&pts);
        let _ = quick::measure_area(&cal, &pts, None);
        let p: Vec<Point3> = (0..g.next() % 8).map(|_| p3(g.f64(), g.f64() * 1e-3, g.f64())).collect();
        let _ = quick::room_from_points(&p, &Default::default());
        if p.len() >= 4 {
            let _ = quick::box_from_edges(p[0], p[1], p[2], p[3], &Default::default());
        }
        let _ = quick::ground_range(&quick::GroundRangeInput { camera_height_m: g.f64(), depression_deg: g.f64(), height_uncertainty_m: Some(g.f64()), angle_uncertainty_deg: Some(g.f64()) });
    }
}

/// Floor scene from the review: 4032x3024 photo, camera 1.4 m high tilted
/// 35 degrees down, f = 3000 px, A4 reference 1 m ahead.
fn floor_scene() -> (quick::Calibration, impl Fn(f64, f64) -> Point2) {
    let (f, cx, cy, h, t) = (3000.0, 2016.0, 1512.0, 1.4, 35f64.to_radians());
    let project = move |x: f64, y: f64| {
        let zc = y * t.cos() + h * t.sin();
        let yc = -y * t.sin() + h * t.cos();
        p2(cx + f * x / zc, cy + f * yc / zc)
    };
    let (w, l) = (0.21, 0.297);
    let corners = [project(-w / 2.0, 1.0), project(w / 2.0, 1.0), project(w / 2.0, 1.0 + l), project(-w / 2.0, 1.0 + l)];
    (quick::calibrate_rectangle(&corners, w, l).unwrap(), project)
}

#[test]
fn far_planar_measurements_carry_a_wide_interval() {
    let (cal, project) = floor_scene();
    let far = quick::measure(&cal, project(-0.5, 6.0), project(0.5, 6.0)).unwrap();
    assert!((far.length - 1.0).abs() < 1e-9 && far.extrapolated);
    let u = far.uncertainty.unwrap();
    assert!(u / far.length > 0.1, "relative uncertainty {}", u / far.length);
    assert_eq!((far.low, far.high), (Some(far.length - u), Some(far.length + u)));
    let near = quick::measure(&cal, project(-0.1, 1.1), project(0.1, 1.1)).unwrap();
    assert!(near.uncertainty.unwrap() / near.length < 0.02);
    let exact = quick::measure_with_sigma(&cal, project(-0.1, 1.1), project(0.1, 1.1), 0.0).unwrap();
    assert_eq!(exact.uncertainty, Some(0.0));
    assert_eq!(err(quick::measure_with_sigma(&cal, project(0.0, 1.1), project(0.1, 1.1), -1.0)), "Tap uncertainty must be a finite, nonnegative number of pixels.");
    let area = quick::measure_area(&cal, &[project(-0.5, 5.0), project(0.5, 5.0), project(0.5, 6.0), project(-0.5, 6.0)], None).unwrap();
    assert!((area.area - 1.0).abs() < 1e-9 && area.extrapolated);
    assert!(area.uncertainty.unwrap() / area.area > 0.1);
}

#[test]
fn polygon_area_rejects_degenerate_and_crossing_outlines() {
    let pts = |c: &[(f64, f64)]| c.iter().map(|&(x, y)| p2(x, y)).collect::<Vec<_>>();
    assert_eq!(err(quick::polygon_area(&pts(&[(0.0, 0.0), (2.0, 1.0), (2.0, 0.0), (0.0, 1.0)]))), "The outline crosses or touches itself. Select corners in order around the boundary.");
    assert_eq!(err(quick::polygon_area(&pts(&[(0.0, 0.0), (1.0, 1.0)]))), "Select between 3 and 1000 outline corners, in order around the shape.");
    assert_eq!(err(quick::polygon_area(&pts(&[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)]))), "Outline corners must be distinct. Do not repeat the first corner at the end.");
    assert_eq!(err(quick::polygon_area(&pts(&[(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]))), "The outline doubles back on itself. Select corners in boundary order.");
    assert_eq!(quick::polygon_area(&pts(&[(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)])).unwrap(), 2.0);
}
