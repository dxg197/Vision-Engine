//! Evaluation driver for the reference detector (not shipped; examples are
//! not part of the library).
//!
//! `paper <out.jsonl>`: run `detect_reference` on every paper parity fixture
//! (default request, the fixture's tap if any, and with the fixture's
//! intrinsics if any) and write the JSON envelopes, one line per fixture, so
//! paper results can be compared byte for byte before and after a change (C6
//! of `docs/PREREG_CARD_BILL_DETECTION.md`).
//!
//! `renders <dir> <first_seed> <last_seed> <out.jsonl>`: run the card and
//! banknote detection on the synthetic renders `<dir>/<seed>.jpg` (truth in
//! `<dir>/<seed>.json`, written by
//! `photo-measure-vision-integration/scripts/render_card_bill.py`), with
//! references `["id1_card", "us_banknote"]` and the `diamond-mobile` profile,
//! once with the render's true intrinsics and once without. JPEG decoding
//! needs the `cli` feature: `cargo run --release --features cli --example
//! reference_eval -- renders ...`.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use photo_measure_core::limits::Profile;
use photo_measure_core::reference::{detect_reference, CameraIntrinsics, Reference, ReferenceRequest, Tap};
use serde_json::{json, Value};

fn load(path: &Path) -> (Vec<u8>, u32, u32) {
    let img = image::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).to_rgb8();
    let (w, h) = img.dimensions();
    (img.into_raw(), w, h)
}

fn run(rgb: &[u8], w: u32, h: u32, request: &ReferenceRequest) -> Value {
    match detect_reference(rgb, w, h, request) {
        Ok(outcome) => outcome.to_json(),
        Err(e) => json!({ "error": e.0 }),
    }
}

fn paper(out: &str) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/paper");
    let manifest: Value = serde_json::from_str(&fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let mut file = fs::File::create(out).unwrap();
    for case in manifest["cases"].as_array().unwrap() {
        let (rgb, w, h) = load(&dir.join(case["file"].as_str().unwrap()));
        let tap: Option<[f64; 2]> = serde_json::from_value(case["tap"].clone()).unwrap_or(None);
        let tap = tap.map(|[x, y]| Tap { x, y });
        let intrinsics: Option<CameraIntrinsics> = serde_json::from_value(case["intrinsics"].clone()).unwrap_or(None);
        let base = ReferenceRequest { tap, ..Default::default() };
        let with_k = ReferenceRequest { intrinsics, ..base.clone() };
        let line = json!({
            "name": case["name"],
            "default": run(&rgb, w, h, &base),
            "intrinsics": intrinsics.map(|_| run(&rgb, w, h, &with_k)),
        });
        writeln!(file, "{line}").unwrap();
    }
}

fn renders(dir: &str, first: u64, last: u64, out: &str) {
    let dir = PathBuf::from(dir);
    let mut file = fs::File::create(out).unwrap();
    let references = Some(vec![Reference::Id1Card, Reference::UsBanknote]);
    for seed in first..=last {
        let truth: Value = serde_json::from_str(&fs::read_to_string(dir.join(format!("{seed}.json"))).unwrap()).unwrap();
        let (rgb, w, h) = load(&dir.join(format!("{seed}.jpg")));
        let k: CameraIntrinsics = serde_json::from_value(truth["intrinsics"].clone()).unwrap();
        let base = ReferenceRequest { profile: Some(Profile::DiamondMobile), references: references.clone(), ..Default::default() };
        let t0 = Instant::now();
        let with_k = run(&rgb, w, h, &ReferenceRequest { intrinsics: Some(k), ..base.clone() });
        let ms_with = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let without = run(&rgb, w, h, &base);
        let ms_without = t0.elapsed().as_secs_f64() * 1e3;
        let line = json!({ "seed": seed, "with_intrinsics": with_k, "without_intrinsics": without,
                           "ms_with": ms_with, "ms_without": ms_without });
        writeln!(file, "{line}").unwrap();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("paper") if args.len() == 2 => paper(&args[1]),
        Some("renders") if args.len() == 5 => {
            renders(&args[1], args[2].parse().unwrap(), args[3].parse().unwrap(), &args[4])
        }
        _ => {
            eprintln!("usage: reference_eval paper <out.jsonl> | renders <dir> <first_seed> <last_seed> <out.jsonl>");
            std::process::exit(2);
        }
    }
}
