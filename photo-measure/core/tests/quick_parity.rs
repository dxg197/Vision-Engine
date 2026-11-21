//! Numerical parity of `photo_measure_core::quick` with the JavaScript web
//! core. Fixtures are produced by
//! `photo-measure-app/scripts/export_core_fixtures.mjs`, which calls the JS
//! functions and records results or thrown messages.
//!
//! Every case must reach the same accept/reject decision. Rejections must
//! carry the identical message (except where the JS crashes with a
//! `TypeError`, which only needs to be a rejection). Accepted results must
//! match field by field: strings and booleans exactly, numbers within
//! `REL_TOL` relative. The one exception is `orthogonalityMaxErrorDeg`, which
//! is `|acos(u.v)/DEG - 90|`: a value near zero obtained by cancellation
//! against 90 degrees. `acos` is only faithfully rounded and differs by an
//! ulp between libms (V8's fdlibm, built with FMA contraction on arm64, vs the
//! platform libm), and one ulp of 90 is 1.4e-14, so that field is compared
//! with an absolute tolerance of `ANGLE_ABS_TOL` degrees instead.

use std::fs;
use std::path::PathBuf;

use photo_measure_core::quick::{self, json};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{Number, Value};

const REL_TOL: f64 = 1e-9;
const ANGLE_ABS_TOL: f64 = 1e-12;

const FUNCTIONS: [&str; 12] = [
    "calibrateRectangle",
    "mapPoint",
    "measure",
    "measureArea",
    "polygonArea",
    "knownTargetRange",
    "calibrateFocalFromFrontoparallel",
    "groundRange",
    "distance3D",
    "boxFromEdges",
    "roomFromPoints",
    "validateCapture",
];

/// Decode the fixture tagging. `None` is JS `undefined`; `{"$f": "..."}` is
/// an exactly encoded non-integer number. NaN/Infinity cannot
/// be JSON numbers; they become strings, which every JSON adapter treats as a
/// non-number -> NaN, failing the same `finite` checks with the same text the
/// JS uses for NaN/Infinity (all such fixture slots are validated fields).
fn decode(v: &Value) -> Option<Value> {
    match v {
        Value::Object(o) => {
            if o.len() == 1 {
                if let Some(Value::String(text)) = o.get("$f") {
                    // Correctly rounded parse of JS's shortest round-trip decimal.
                    let f: f64 = text.parse().unwrap_or_else(|_| panic!("bad $f {text}"));
                    return Some(Value::Number(Number::from_f64(f).unwrap()));
                }
                if let Some(Value::String(tag)) = o.get("$js") {
                    return match tag.as_str() {
                        "undefined" => None,
                        "-0" => Some(Value::Number(Number::from_f64(-0.0).unwrap())),
                        other => Some(Value::String(other.to_owned())),
                    };
                }
            }
            Some(Value::Object(
                o.iter().filter_map(|(k, x)| decode(x).map(|x| (k.clone(), x))).collect(),
            ))
        }
        Value::Array(a) => Some(Value::Array(a.iter().map(|x| decode(x).unwrap_or(Value::Null)).collect())),
        other => Some(other.clone()),
    }
}

fn to_value<T: Serialize>(r: quick::QuickResult<T>) -> Result<Value, String> {
    r.map(|v| serde_json::to_value(v).expect("serialisable"))
        .map_err(|e| e.message().to_owned())
}

fn call_json(function: &str, args: &[Option<Value>]) -> Result<Value, String> {
    let null = Value::Null;
    let arg = |i: usize| args.get(i).and_then(Option::as_ref).unwrap_or(&null);
    let opt = |i: usize| args.get(i).and_then(Option::as_ref);
    match function {
        "calibrateRectangle" => to_value(json::calibrate_rectangle(arg(0), arg(1), arg(2))),
        "mapPoint" => to_value(json::map_point(arg(0), arg(1))),
        "measure" => match opt(3) {
            None => to_value(json::measure(arg(0), arg(1), arg(2))),
            options => to_value(json::measure_with_options(arg(0), arg(1), arg(2), options)),
        },
        "measureArea" => to_value(json::measure_area(arg(0), arg(1), opt(2))),
        "polygonArea" => to_value(json::polygon_area(arg(0))),
        "knownTargetRange" => to_value(json::known_target_range(arg(0))),
        "calibrateFocalFromFrontoparallel" => to_value(json::calibrate_focal_from_frontoparallel(arg(0))),
        "groundRange" => to_value(json::ground_range(arg(0))),
        "distance3D" => to_value(json::distance_3d(arg(0), arg(1))),
        "boxFromEdges" => to_value(json::box_from_edges(arg(0), arg(1), arg(2), arg(3), opt(4))),
        "roomFromPoints" => to_value(json::room_from_points(arg(0), opt(1))),
        "validateCapture" => to_value(json::validate_capture(arg(0))),
        other => panic!("unknown function {other}"),
    }
}

/// Shapes where serde's typed decoding is laxer than the JS (`null` reads as
/// `None`; a numeric array reads as a struct), so the typed path is skipped.
fn has_null_or_string_number(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Array(a) if a.len() != 9 && a.iter().all(Value::is_number) => true,
        Value::Array(a) => a.iter().any(has_null_or_string_number),
        Value::Object(o) => o.values().any(has_null_or_string_number),
        _ => false,
    }
}

fn typed<T: DeserializeOwned>(v: Option<&Value>) -> Option<T> {
    let v = v?;
    if has_null_or_string_number(v) {
        return None;
    }
    serde_json::from_value(v.clone()).ok()
}

/// The typed API, for cases whose arguments deserialize into the typed
/// inputs (well-formed shapes, numbers only). `None` = not applicable.
fn call_typed(function: &str, args: &[Option<Value>]) -> Option<Result<Value, String>> {
    let a = |i: usize| args.get(i).and_then(Option::as_ref);
    Some(match function {
        "calibrateRectangle" => {
            let corners: Vec<quick::Point2> = typed(a(0))?;
            to_value(quick::calibrate_rectangle(&corners, typed(a(1))?, typed(a(2))?))
        }
        "mapPoint" => to_value(quick::map_point(&typed(a(0))?, typed(a(1))?)),
        "measure" => match a(3) {
            None => to_value(quick::measure(&typed(a(0))?, typed(a(1))?, typed(a(2))?)),
            Some(options) => {
                let sigma: f64 = typed(options.get("sigmaPx"))?;
                to_value(quick::measure_with_sigma(&typed(a(0))?, typed(a(1))?, typed(a(2))?, sigma))
            }
        },
        "measureArea" => {
            let points: Vec<quick::Point2> = typed(a(1))?;
            let sigma: Option<f64> = match a(2) {
                None => None,
                Some(options) => Some(typed(options.get("sigmaPx"))?),
            };
            to_value(quick::measure_area(&typed(a(0))?, &points, sigma))
        }
        "polygonArea" => {
            let points: Vec<quick::Point2> = typed(a(0))?;
            to_value(quick::polygon_area(&points))
        }
        "knownTargetRange" => to_value(quick::known_target_range(&typed(a(0))?)),
        "calibrateFocalFromFrontoparallel" => to_value(quick::calibrate_focal_from_frontoparallel(&typed(a(0))?)),
        "groundRange" => to_value(quick::ground_range(&typed(a(0))?)),
        "distance3D" => to_value(quick::distance_3d(typed(a(0))?, typed(a(1))?)),
        "boxFromEdges" => {
            let options: quick::BoxOptions = match a(4) {
                None => Default::default(),
                Some(_) => typed(a(4))?,
            };
            to_value(quick::box_from_edges(typed(a(0))?, typed(a(1))?, typed(a(2))?, typed(a(3))?, &options))
        }
        "roomFromPoints" => {
            let points: Vec<quick::Point3> = typed(a(0))?;
            let options: quick::RoomOptions = match a(1) {
                None => Default::default(),
                Some(_) => typed(a(1))?,
            };
            to_value(quick::room_from_points(&points, &options))
        }
        _ => return None,
    })
}

#[derive(Default)]
struct Stats {
    numbers: usize,
    bit_exact: usize,
    max_rel: f64,
    max_abs: f64,
    max_angle_abs: f64,
}

fn compare(path: &str, expected: &Value, actual: &Value, stats: &mut Stats) -> Result<(), String> {
    match (expected, actual) {
        (Value::Number(e), Value::Number(a)) => {
            let (e, a) = (e.as_f64().unwrap(), a.as_f64().unwrap());
            stats.numbers += 1;
            if e == a {
                stats.bit_exact += 1;
                return Ok(());
            }
            let diff = (e - a).abs();
            let scale = e.abs().max(a.abs());
            let rel = diff / scale;
            let cancelled_angle = path.ends_with("orthogonalityMaxErrorDeg");
            if cancelled_angle {
                stats.max_angle_abs = stats.max_angle_abs.max(diff);
            } else {
                stats.max_abs = stats.max_abs.max(diff);
                stats.max_rel = stats.max_rel.max(rel);
            }
            if rel <= REL_TOL || (cancelled_angle && diff <= ANGLE_ABS_TOL) {
                Ok(())
            } else {
                Err(format!("{path}: expected {e:e}, got {a:e} (rel {rel:e})"))
            }
        }
        (Value::Array(e), Value::Array(a)) => {
            if e.len() != a.len() {
                return Err(format!("{path}: length {} vs {}", e.len(), a.len()));
            }
            for (i, (e, a)) in e.iter().zip(a).enumerate() {
                compare(&format!("{path}[{i}]"), e, a, stats)?;
            }
            Ok(())
        }
        (Value::Object(e), Value::Object(a)) => {
            let mut ek: Vec<_> = e.keys().collect();
            let mut ak: Vec<_> = a.keys().collect();
            ek.sort();
            ak.sort();
            if ek != ak {
                return Err(format!("{path}: keys {ek:?} vs {ak:?}"));
            }
            for (k, e) in e {
                compare(&format!("{path}.{k}"), e, &a[k], stats)?;
            }
            Ok(())
        }
        (e, a) if e == a => Ok(()),
        (e, a) => Err(format!("{path}: expected {e}, got {a}")),
    }
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/quick")
}

fn check_outcome(
    case: &Value,
    actual: &Result<Value, String>,
    stats: &mut Stats,
) -> Result<(), String> {
    let ok = case["ok"].as_bool().unwrap();
    match (ok, actual) {
        (true, Ok(value)) => compare("result", &decode(&case["result"]).unwrap(), value, stats),
        (false, Err(message)) => {
            let expected = case["error"].as_str().unwrap();
            if case["errorType"] == "TypeError" || message == expected {
                Ok(())
            } else {
                Err(format!("message mismatch:\n  js:   {expected}\n  rust: {message}"))
            }
        }
        (true, Err(message)) => Err(format!("JS accepted, Rust rejected: {message}")),
        (false, Ok(value)) => Err(format!("JS rejected ({}), Rust accepted: {value}", case["error"])),
    }
}

fn run_function(function: &str) -> (usize, usize, Stats) {
    let path = fixture_dir().join(format!("{function}.json"));
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let fixture: Value = serde_json::from_str(&text).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 300, "{function}: only {} cases", cases.len());
    let mut stats = Stats::default();
    let mut typed_count = 0;
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let args: Vec<Option<Value>> = case["args"].as_array().unwrap().iter().map(decode).collect();
        let actual = call_json(function, &args);
        if let Err(why) = check_outcome(case, &actual, &mut stats) {
            failures.push(format!("[json] {function} / {name}: {why}"));
        }
        if let Some(typed_result) = call_typed(function, &args) {
            typed_count += 1;
            if let Err(why) = check_outcome(case, &typed_result, &mut stats) {
                failures.push(format!("[typed] {function} / {name}: {why}"));
            }
        }
    }
    assert!(failures.is_empty(), "{} parity failures:\n{}", failures.len(), failures.join("\n"));
    (cases.len(), typed_count, stats)
}

#[test]
fn quick_core_matches_javascript_fixtures() {
    let mut overall_rel = 0.0f64;
    for function in FUNCTIONS {
        let (cases, typed, stats) = run_function(function);
        println!(
            "{function:34} {cases:4} cases ({typed:4} also via typed API), {:6} numbers, {:6} bit-exact, max rel diff {:.3e}, max abs diff {:.3e}, max orthogonality-error abs diff {:.3e}",
            stats.numbers, stats.bit_exact, stats.max_rel, stats.max_abs, stats.max_angle_abs
        );
        overall_rel = overall_rel.max(stats.max_rel);
    }
    println!("overall max relative difference {overall_rel:.3e}");
}
