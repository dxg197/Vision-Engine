//! End-to-end sheet scale check: a US letter sheet lying on a textured table
//! is rendered into posed RGB frames, which go through the full request path
//! (`Request::parse` + `Request::run`): SIFT, pose refinement, triangulation,
//! sheet detection on each frame's pixels, and `scale::check_sheet`.
//!
//! Geometry follows the `scale.rs` sheet test: cameras on a sideways line,
//! looking down +z at the table plane 1.5 m away. A pure AR scale error is
//! simulated by scaling the reported camera centres; the images stay true.

use photo_measure_core::reconstruct::Request;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const W: usize = 640;
const H: usize = 426;
const F: f64 = 600.0;
const CX: f64 = 320.0;
const CY: f64 = 213.0;
const DEPTH: f64 = 1.5;
const SHEET: (f64, f64) = (0.2159, 0.2794);
const VIEWS: usize = 9;

fn hash(i: i64, j: i64, seed: u64) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (j as u64).wrapping_mul(0xC2B2AE3D27D4EB4F) ^ seed;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^= x >> 29;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// Smooth value noise with cells of `cell` metres.
fn noise(x: f64, y: f64, cell: f64, seed: u64) -> f64 {
    let (u, v) = (x / cell, y / cell);
    let (i, j) = (u.floor() as i64, v.floor() as i64);
    let (fu, fv) = (u - i as f64, v - j as f64);
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let (a, b) = (s(fu), s(fv));
    let top = hash(i, j, seed) * (1.0 - a) + hash(i + 1, j, seed) * a;
    let bottom = hash(i, j + 1, seed) * (1.0 - a) + hash(i + 1, j + 1, seed) * a;
    top * (1.0 - b) + bottom * b
}

/// Table texture (dark, blotchy) and the white sheet centred at the origin.
fn scene(x: f64, y: f64) -> [f64; 3] {
    if x.abs() < SHEET.0 / 2.0 && y.abs() < SHEET.1 / 2.0 {
        return [236.0, 234.0, 228.0];
    }
    let t = 0.55 * noise(x, y, 0.012, 1) + 0.3 * noise(x, y, 0.03, 2) + 0.15 * noise(x, y, 0.07, 3);
    let g = 25.0 + 130.0 * t;
    [g * 1.05, g, g * 0.9]
}

/// Render the view from a camera at (`cx`, 0, 0) with identity rotation, 3x3 supersampled.
fn render(camera_x: f64) -> Vec<u8> {
    let mut rgb = vec![0u8; W * H * 3];
    for v in 0..H {
        for u in 0..W {
            let mut acc = [0.0; 3];
            for sv in 0..3 {
                for su in 0..3 {
                    // Pixel centres are integers (OpenCV); samples spread over [u-0.5, u+0.5].
                    let pu = u as f64 + (su as f64 - 1.0) / 3.0;
                    let pv = v as f64 + (sv as f64 - 1.0) / 3.0;
                    let c = scene(camera_x + DEPTH * (pu - CX) / F, DEPTH * (pv - CY) / F);
                    for k in 0..3 { acc[k] += c[k]; }
                }
            }
            for k in 0..3 { rgb[(v * W + u) * 3 + k] = (acc[k] / 9.0).round().clamp(0.0, 255.0) as u8; }
        }
    }
    rgb
}

fn centres() -> Vec<f64> {
    (0..VIEWS).map(|i| -0.4 + 0.1 * i as f64).collect()
}

fn frames() -> Vec<Vec<u8>> {
    centres().into_iter().map(render).collect()
}

fn request(world_scale: f64, reference: Option<Value>) -> Request {
    let frames: Vec<Value> = centres().iter().enumerate().map(|(i, x)| json!({
        "frame_index": i, "timestamp_s": 0.5 * i as f64,
        "intrinsics": {"fx": F, "fy": F, "cx": CX, "cy": CY, "width": W, "height": H},
        "world_from_camera": [[1.0, 0.0, 0.0, x * world_scale], [0.0, 1.0, 0.0, 0.0],
                              [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        "tracking_state": "normal"})).collect();
    let mut r = json!({"schema_version": "photo-measure-reconstruct-request/1", "world_id": "sheet-test",
                       "options": {"sift_upsample": false, "max_features": 800}, "frames": frames});
    if let Some(reference) = reference {
        r["reference"] = reference;
    }
    Request::parse(&r.to_string()).unwrap()
}

fn letter() -> Option<Value> {
    Some(json!({"kind": "sheet", "reference": "us_letter"}))
}

fn sha(v: &Value) -> String {
    Sha256::digest(v.to_string().as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn sheet_scale_check_end_to_end() {
    let pixels = frames();

    let report = request(1.0, letter()).run(pixels.clone()).unwrap();
    let q = &report["quality"];
    let check = &q["scale_check"];
    println!("true scale: status {} reasons {} sha256 {}", report["status"], q["failure_reasons"], sha(&report));
    println!("scale_check: {check}");
    assert_eq!(report["reference"], json!({"kind": "sheet", "reference": "us_letter"}));
    assert_eq!(check["method"], "triangulated_reference_sheet");
    assert_eq!(check["verdict"], "consistent", "{check}");
    assert!((check["ar_to_reference_ratio"].as_f64().unwrap() - 1.0).abs() < 0.01, "{check}");
    assert!((check["measured_width_m"].as_f64().unwrap() - SHEET.0).abs() < 0.003, "{check}");
    let detections = check["detections"].as_array().unwrap();
    assert_eq!(detections.len(), VIEWS);
    assert!(detections.iter().all(|d| d["found"] == true && d["matched"] == true && d["refusal"].is_null()), "{check}");
    assert_eq!(check["views"].as_u64().unwrap() as usize, check["view_frame_ids"].as_array().unwrap().len());
    assert_eq!(report["status"], "reconstructed", "{q}");
    // Exact synthetic poses: refinement runs but leaves them ("ar_poses_already_consistent").
    assert!(!q["failure_reasons"].as_array().unwrap().iter().any(|r| r == "ar_scale_disagrees_with_reference"));

    // Detection only adds to the report: everything else matches a run without a reference.
    let mut plain = request(1.0, None).run(pixels.clone()).unwrap();
    assert_eq!(plain["quality"]["scale_check"], json!({"verdict": "not_requested"}));
    let mut with = report.clone();
    for r in [&mut plain, &mut with] {
        r["reference"] = Value::Null;
        r["quality"]["scale_check"] = Value::Null;
    }
    assert_eq!(plain, with);

    // AR camera centres 15 % too far apart: the sheet disagrees and blocks measurement.
    let report = request(1.15, letter()).run(pixels).unwrap();
    let q = &report["quality"];
    let check = &q["scale_check"];
    println!("scale 1.15: status {} reasons {} sha256 {}", report["status"], q["failure_reasons"], sha(&report));
    println!("scale_check: {check}");
    assert_eq!(check["verdict"], "inconsistent", "{check}");
    assert!((check["ar_to_reference_ratio"].as_f64().unwrap() - 1.15).abs() < 0.015, "{check}");
    assert_eq!(report["status"], "retake");
    assert_eq!(q["measurement_eligible"], false);
    assert!(q["failure_reasons"].as_array().unwrap().iter().any(|r| r == "ar_scale_disagrees_with_reference"), "{q}");
    assert!(q["guidance"].as_str().unwrap().contains("sheet of paper"));
}

#[test]
fn sheet_out_of_view_is_not_checked_and_does_not_block() {
    // Three frames that miss the sheet: nothing to check, and that never blocks on its own.
    let pixels: Vec<Vec<u8>> = [-0.4, -0.3, -0.2].into_iter().map(|x| render(x + 1.6)).collect();
    let mut r = request(1.0, letter());
    r.frames.truncate(3);
    let report = r.run(pixels).unwrap();
    let check = &report["quality"]["scale_check"];
    assert_eq!(check["verdict"], "not_checked", "{check}");
    assert_eq!(check["reason"], "reference_seen_in_fewer_than_two_tracked_views");
    assert!(check["detections"].as_array().unwrap().iter().all(|d| d["matched"] == false), "{check}");
    assert!(!report["quality"]["failure_reasons"].as_array().unwrap().iter().any(|r| r == "ar_scale_disagrees_with_reference"));
}
