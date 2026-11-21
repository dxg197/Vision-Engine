//! Parity of `reference::detect_paper` with the JavaScript detector
//! (`photo-measure-app/web/core/paper.js`). Fixtures are written by
//! `photo-measure-app/scripts/export_paper_fixtures.mjs`: synthetic photos
//! from the generator in `tests/paper.test.cjs` (RGB8 PNG) with the JS
//! result on the same pixels.
//!
//! Every case must reach the same found/not-found decision; found corners
//! must lie within `CORNER_TOL` px of the JS corners, and score and aspect
//! (rounded to 3 and 4 decimals by both) must be equal. The port does the
//! JS arithmetic in the same order, so the only expected differences come
//! from `atan2`/`sin`/`cos` in the line fit (V8's fdlibm vs the platform
//! libm differ by at most an ulp), i.e. ~1e-12 px.
//!
//! Set `PAPER_PARITY_DUMP=<file>` to write every Rust result bit for bit,
//! for comparing serial (`--no-default-features`) and parallel builds.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use photo_measure_core::reference::{
    detect_paper, detect_reference, match_reference, CameraIntrinsics, DetectOptions, MatchMethod, Reference,
    ReferenceOutcome, ReferenceRequest,
};
use serde_json::Value;

const CORNER_TOL: f64 = 0.05;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/paper")
}

fn load(file: &str) -> (Vec<u8>, u32, u32) {
    let img = image::open(fixtures().join(file)).expect("fixture PNG").to_rgb8();
    let (w, h) = img.dimensions();
    (img.into_raw(), w, h)
}

fn manifest() -> Vec<Value> {
    let text = fs::read_to_string(fixtures().join("manifest.json")).expect("manifest.json");
    let v: Value = serde_json::from_str(&text).unwrap();
    v["cases"].as_array().unwrap().clone()
}

#[test]
fn detector_matches_javascript_on_every_fixture() {
    let cases = manifest();
    assert!(cases.len() >= 20, "expected the full fixture set");
    let mut dump = String::new();
    let mut worst = 0f64;
    let (mut positives, mut negatives) = (0, 0);
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        let (rgb, w, h) = load(case["file"].as_str().unwrap());
        assert_eq!((w as u64, h as u64), (case["width"].as_u64().unwrap(), case["height"].as_u64().unwrap()));
        let options: DetectOptions = serde_json::from_value(case["options"].clone()).expect("options");
        let t0 = Instant::now();
        let got = detect_paper(&rgb, w, h, &options).expect("valid input");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let expected = &case["expected"];
        match (&got, expected.is_null()) {
            (None, true) => {
                negatives += 1;
                println!("{name:36} {w}x{h}: null (both) {ms:.0} ms");
                dump.push_str(&format!("{name} null\n"));
            }
            (Some(d), false) => {
                positives += 1;
                let js: Vec<[f64; 2]> = serde_json::from_value(expected["corners"].clone()).unwrap();
                let gap = d.corners.iter().zip(&js).map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1])).fold(0.0, f64::max);
                worst = worst.max(gap);
                println!("{name:36} {w}x{h}: max corner gap {gap:.2e} px, score {} / {}, aspect {} / {} {ms:.0} ms",
                         d.score, expected["score"], d.aspect, expected["aspect"]);
                assert!(gap <= CORNER_TOL, "{name}: corners {:?} vs JS {:?}", d.corners, js);
                assert_eq!(d.score, expected["score"].as_f64().unwrap(), "{name}: score");
                assert_eq!(d.aspect, expected["aspect"].as_f64().unwrap(), "{name}: aspect");
                let bits: Vec<String> = d.corners.iter().flatten().map(|v| format!("{:016x}", v.to_bits())).collect();
                dump.push_str(&format!("{name} {} {} {}\n", bits.join(" "), d.score, d.aspect));
            }
            (got, _) => panic!("{name}: decision differs from JS (Rust {got:?}, JS {expected})"),
        }
    }
    println!("{positives} found and {negatives} null in both; worst corner gap {worst:.2e} px");
    assert!(negatives >= 5 && positives >= 15);
    if let Ok(path) = std::env::var("PAPER_PARITY_DUMP") {
        fs::write(path, dump).unwrap();
    }
}

fn intrinsics(case: &Value) -> Option<CameraIntrinsics> {
    (!case["intrinsics"].is_null()).then(|| serde_json::from_value(case["intrinsics"].clone()).unwrap())
}

fn case(name: &str) -> Value {
    manifest().into_iter().find(|c| c["name"] == name).unwrap_or_else(|| panic!("no fixture {name}"))
}

#[test]
fn camera_fixtures_match_their_reference_end_to_end() {
    for (name, reference) in [
        ("camera_letter_1024", Reference::UsLetter),
        ("camera_a4_1024", Reference::A4),
        ("camera_legal_1024", Reference::UsLegal),
    ] {
        let c = case(name);
        let (rgb, w, h) = load(c["file"].as_str().unwrap());
        let k = intrinsics(&c).unwrap();
        let d = detect_paper(&rgb, w, h, &DetectOptions::default()).unwrap().unwrap();
        let m = match_reference(&d, Some(&k)).unwrap_or_else(|| panic!("{name}: no match"));
        println!("{name}: {:?} score {} measured aspect {:.4} (true {:.4}), image aspect {}",
                 m.reference, m.score, m.measured_aspect, reference.aspect(), d.aspect);
        assert_eq!((m.reference, m.method), (reference, MatchMethod::Intrinsics), "{name}");

        let request = ReferenceRequest { intrinsics: Some(k), ..Default::default() };
        let ReferenceOutcome::Found(r) = detect_reference(&rgb, w, h, &request).unwrap() else { panic!("{name}") };
        let json = r.to_json();
        println!("{name}: {json}");
        assert_eq!(json["reference"], serde_json::to_value(reference).unwrap());
        assert_eq!(json["review_required"], true);
        assert_eq!(json["accuracy_validated"], false);
        let cal = r.calibration.as_ref().expect("calibration");
        let (wm, hm) = reference.size_mm();
        assert_eq!((cal.width, cal.height), (wm / 1000.0, hm / 1000.0));
        // The calibration measures the sheet's own diagonal correctly to < 1 %.
        let p = &cal.corners;
        let diag = photo_measure_core::quick::measure(cal, p[0], p[2]).unwrap().length;
        let truth = (wm * wm + hm * hm).sqrt() / 1000.0;
        assert!((diag / truth - 1.0).abs() < 0.01, "{name}: diagonal {diag} vs {truth}");
    }
}

#[test]
fn camera_square_fixture_is_not_a_reference() {
    let c = case("camera_square_1024");
    let (rgb, w, h) = load(c["file"].as_str().unwrap());
    let request = ReferenceRequest { intrinsics: intrinsics(&c), ..Default::default() };
    match detect_reference(&rgb, w, h, &request).unwrap() {
        ReferenceOutcome::NotFound { reason, refusal, .. } => {
            println!("square: {reason}; measured {:?}", refusal.as_ref().and_then(|r| r.measured_aspect));
        }
        ReferenceOutcome::Found(r) => panic!("square matched {:?}", r.matched.reference),
    }
}

#[test]
fn negatives_report_not_found() {
    let c = case("neg_white_ellipse_1024");
    let (rgb, w, h) = load(c["file"].as_str().unwrap());
    let out = detect_reference(&rgb, w, h, &ReferenceRequest::default()).unwrap();
    let json = out.to_json();
    assert!(json["ok"].is_null() && json["detection"].is_null(), "{json}");
    assert_eq!(json["reason"], "no sheet of paper found");
}

/// Release-build timing on a 1024 px image: `cargo test --release --test
/// paper_parity -- --ignored --nocapture`.
#[test]
#[ignore]
fn timing_1024() {
    for name in ["portrait_beige_1024_realistic", "camera_letter_1024", "neg_plain_wall_1024", "portrait_beige_2000"] {
        let c = case(name);
        let (rgb, w, h) = load(c["file"].as_str().unwrap());
        let request = ReferenceRequest { intrinsics: intrinsics(&c), ..Default::default() };
        let _ = detect_reference(&rgb, w, h, &request).unwrap();
        let runs = 20;
        let mut times: Vec<f64> = (0..runs)
            .map(|_| {
                let t0 = Instant::now();
                let _ = detect_reference(&rgb, w, h, &request).unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!("{name} {w}x{h}: median {:.1} ms, min {:.1} ms, max {:.1} ms (JS {} ms)",
                 times[runs / 2], times[0], times[runs - 1], c["js_ms"]);
    }
}
