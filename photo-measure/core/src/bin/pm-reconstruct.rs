//! Command-line front end, used to validate the core against the Python pipeline.
//!
//! `pm-reconstruct run <request.json>`  prints a diamond-spatial/1 report.
//! `pm-reconstruct sift <image>`        prints SIFT keypoints and descriptors.
//! `pm-reconstruct marker <image>`      prints DICT_4X4_50 marker detections.

use photo_measure_core::raster::rgb_to_gray;
use photo_measure_core::reconstruct::Request;
use photo_measure_core::sift::{detect_and_compute, SiftParams, DESCRIPTOR_LEN};
use std::path::Path;
use std::process::ExitCode;

fn load_rgb(path: &Path) -> Result<(Vec<u8>, usize, usize), String> {
    let img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?.to_rgb8();
    let (w, h) = img.dimensions();
    Ok((img.into_raw(), w as usize, h as usize))
}

fn run(request_path: &str) -> Result<String, String> {
    let text = std::fs::read_to_string(request_path).map_err(|e| format!("{request_path}: {e}"))?;
    let request = Request::parse(&text).map_err(|e| e.to_string())?;
    let base = Path::new(request_path).parent().unwrap_or(Path::new("."));
    let mut pixels = Vec::new();
    for frame in &request.frames {
        let rel = frame.image.as_ref().ok_or("every frame needs an image path")?;
        let (rgb, w, h) = load_rgb(&base.join(rel))?;
        if (w as u32, h as u32) != (frame.intrinsics.width, frame.intrinsics.height) {
            return Err(format!("{rel}: image size differs from its calibration raster"));
        }
        pixels.push(rgb);
    }
    let report = request.run(pixels).map_err(|e| e.to_string())?;
    Ok(report.to_string())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match (args.get(1).map(String::as_str), args.len()) {
        (Some("run"), 3) => match run(&args[2]) {
            Ok(out) => { println!("{out}"); ExitCode::SUCCESS }
            Err(e) => { eprintln!("{e}"); ExitCode::from(1) }
        },
        (Some("sift"), 3) => {
            let (rgb, w, h) = match load_rgb(Path::new(&args[2])) {
                Ok(v) => v,
                Err(e) => { eprintln!("{e}"); return ExitCode::from(1) }
            };
            let gray = rgb_to_gray(&rgb, w, h);
            let f = detect_and_compute(&gray, w, h, &SiftParams::default());
            let kps: Vec<serde_json::Value> = f.keypoints.iter().enumerate().map(|(i, k)| serde_json::json!({
                "x": k.x, "y": k.y, "size": k.size, "angle": k.angle, "response": k.response,
                "descriptor": &f.descriptors[i * DESCRIPTOR_LEN..(i + 1) * DESCRIPTOR_LEN],
            })).collect();
            println!("{}", serde_json::Value::Array(kps));
            ExitCode::SUCCESS
        }
        (Some("marker"), 3) => {
            let (rgb, w, h) = match load_rgb(Path::new(&args[2])) {
                Ok(v) => v,
                Err(e) => { eprintln!("{e}"); return ExitCode::from(1) }
            };
            let found = photo_measure_core::marker::detect(&rgb_to_gray(&rgb, w, h), w, h);
            let out: Vec<serde_json::Value> = found.iter().map(|d| serde_json::json!({
                "id": d.id, "corners": d.corners, "hamming": d.hamming })).collect();
            println!("{}", serde_json::Value::Array(out));
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!("usage: pm-reconstruct run <request.json> | sift <image> | marker <image>");
            ExitCode::from(2)
        }
    }
}
