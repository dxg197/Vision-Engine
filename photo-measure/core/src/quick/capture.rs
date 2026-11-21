//! Capture envelope validation (port of `validateCapture` in
//! `web/core/measurement.js`). The envelope arrives as untrusted JSON from the
//! native AR host or an import, so this takes a `serde_json::Value` and
//! reproduces the JavaScript's dynamic checks in the same order.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::json::point3_value;
use super::measurement::{object, point3, Point3, MAX_CAPTURE_POINTS};
use super::{fail, QuickResult};

const SOURCES: [&str; 4] = ["arkit", "arcore", "manual", "synthetic"];
const COORDINATE_SYSTEM: &str = "right-handed-y-up";

/// A validated capture point. Optional fields are present only when the input
/// carried them (they are omitted from JSON otherwise, as in the JS clone).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CapturePoint {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<Point3>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Always `normal` when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tracking: Option<String>,
}

impl CapturePoint {
    pub fn position(&self) -> Point3 {
        Point3 { x: self.x, y: self.y, z: self.z }
    }
}

/// A sanitized copy of the supported capture fields. Validation does not
/// authenticate the capture or attest its physical accuracy; `manual` and
/// `synthetic` sources stay labelled as such.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ValidatedCapture {
    pub schema_version: String,
    pub session_id: String,
    pub coordinate_system: String,
    pub units: String,
    pub tracking: String,
    pub timestamp: String,
    pub points: Vec<CapturePoint>,
    pub camera_position: Point3,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<Point3>,
}

fn session_id(value: Option<&Value>, name: &str) -> QuickResult<String> {
    // /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/
    if let Some(Value::String(s)) = value {
        let bytes = s.as_bytes();
        let valid = !bytes.is_empty()
            && bytes.len() <= 128
            && bytes[0].is_ascii_alphanumeric()
            && bytes[1..]
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'));
        if valid {
            return Ok(s.clone());
        }
    }
    fail(format!("{name} must be a nonempty session identifier of at most 128 simple characters."))
}

struct TimestampFields {
    year: u32,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
    fraction_is_zero: bool,
    offset: Option<(u32, u32)>,
}

fn digits(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    Some(bytes.iter().fold(0u32, |acc, b| acc * 10 + u32::from(b - b'0')))
}

/// Matches `^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})$`.
fn parse_timestamp(s: &str) -> Option<TimestampFields> {
    let b = s.as_bytes();
    if b.len() < 20 || b[4] != b'-' || b[7] != b'-' || b[10] != b'T' || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let year = digits(&b[0..4])?;
    let month = digits(&b[5..7])?;
    let day = digits(&b[8..10])?;
    let hour = digits(&b[11..13])?;
    let minute = digits(&b[14..16])?;
    let second = digits(&b[17..19])?;
    let mut rest = &b[19..];
    let mut fraction_is_zero = true;
    if rest.first() == Some(&b'.') {
        let count = rest[1..].iter().take_while(|c| c.is_ascii_digit()).count();
        if !(1..=9).contains(&count) {
            return None;
        }
        fraction_is_zero = rest[1..=count].iter().all(|c| *c == b'0');
        rest = &rest[1 + count..];
    }
    let offset = match rest {
        [b'Z'] => None,
        [sign, h1, h2, b':', m1, m2] if matches!(sign, b'+' | b'-') => {
            Some((digits(&[*h1, *h2])?, digits(&[*m1, *m2])?))
        }
        _ => return None,
    };
    Some(TimestampFields { year, month, day, hour, minute, second, fraction_is_zero, offset })
}

/// Whether V8's `Date.parse` yields a finite time for a string that already
/// matches the timestamp pattern (established by exhaustive probing of each
/// field in Node; see the timestamp fixtures).
fn v8_date_parse_accepts(t: &TimestampFields) -> bool {
    let time_ok = (t.hour <= 23 && t.minute <= 59 && t.second <= 59)
        || (t.hour == 24 && t.minute == 0 && t.second == 0 && t.fraction_is_zero);
    let offset_ok = t.offset.is_none_or(|(h, m)| h <= 23 && m <= 59);
    (1..=12).contains(&t.month) && (1..=31).contains(&t.day) && time_ok && offset_ok
}

fn timestamp(value: Option<&Value>, name: &str) -> QuickResult<String> {
    let parsed = match value {
        Some(Value::String(s)) => parse_timestamp(s).map(|t| (s, t)),
        _ => None,
    };
    let Some((s, t)) = parsed.filter(|(_, t)| v8_date_parse_accepts(t)) else {
        return fail(format!("{name} must be an ISO 8601 timestamp with a timezone."));
    };
    let leap = t.year % 4 == 0 && (t.year % 100 != 0 || t.year % 400 == 0);
    let days = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let month_days = days.get(t.month.wrapping_sub(1) as usize).copied().unwrap_or(0);
    if t.month < 1 || t.month > 12 || t.day < 1 || t.day > month_days || t.hour > 23 || t.minute > 59 || t.second > 59 {
        return fail(format!("{name} contains an invalid calendar date or time."));
    }
    Ok(s.clone())
}

fn optional_normal(value: Option<&Value>, name: &str) -> QuickResult<Option<Point3>> {
    let Some(value) = value else { return Ok(None) };
    let result = point3(point3_value(value), name)?;
    let length = super::js::hypot(&[result.x, result.y, result.z]);
    if !length.is_finite() || (length - 1.0).abs() > 0.05 {
        return fail(format!("{name} must be a unit surface-normal vector."));
    }
    Ok(Some(result))
}

fn str_eq(value: Option<&Value>, expected: &str) -> bool {
    matches!(value, Some(Value::String(s)) if s == expected)
}

/// Validate and clone a metric capture envelope (`validateCapture`). This
/// does not validate physical accuracy.
pub fn validate_capture(capture: &Value) -> QuickResult<ValidatedCapture> {
    let capture: &Map<String, Value> = object(capture.as_object(), "Capture")?;
    if !str_eq(capture.get("schemaVersion"), "1.0") {
        return fail("Unsupported capture schema version; expected 1.0.");
    }
    let id = session_id(capture.get("sessionId"), "Capture session ID")?;
    if !str_eq(capture.get("coordinateSystem"), COORDINATE_SYSTEM) {
        return fail("Capture coordinates must use the right-handed Y-up convention.");
    }
    if !str_eq(capture.get("units"), "m") {
        return fail("Capture coordinates must be in meters.");
    }
    if !str_eq(capture.get("tracking"), "normal") {
        return fail("Capture tracking is not normal. Rescan before measuring.");
    }
    let source = match capture.get("source") {
        Some(Value::String(s)) if SOURCES.contains(&s.as_str()) => s.clone(),
        _ => return fail("Capture source must be arkit, arcore, manual, or synthetic."),
    };
    let time = timestamp(capture.get("timestamp"), "Capture timestamp")?;
    let raw_points = match capture.get("points") {
        Some(Value::Array(p)) if !p.is_empty() && p.len() <= MAX_CAPTURE_POINTS => p,
        _ => return fail("A capture needs between 1 and 1000 points."),
    };
    let empty = Map::new();
    let mut points = Vec::with_capacity(raw_points.len());
    for (i, p) in raw_points.iter().enumerate() {
        let name = format!("Capture point {}", i + 1);
        let position = point3(point3_value(p), &name)?;
        // point3 succeeded, so `p` is an object.
        let fields = p.as_object().unwrap_or(&empty);
        for (field, expected) in [
            ("sessionId", id.as_str()),
            ("units", "m"),
            ("coordinateSystem", COORDINATE_SYSTEM),
            ("source", source.as_str()),
        ] {
            if let Some(value) = fields.get(field) {
                if !str_eq(Some(value), expected) {
                    return fail(format!(
                        "{name} mixes {field} values. Use points from one session and coordinate frame."
                    ));
                }
            }
        }
        if let Some(tracking) = fields.get("tracking") {
            if !str_eq(Some(tracking), "normal") {
                return fail(format!("{name} was acquired without normal tracking. Rescan that point."));
            }
        }
        let normal = optional_normal(fields.get("normal"), &format!("{name} normal"))?;
        let point_timestamp = match fields.get("timestamp") {
            Some(value) => Some(timestamp(Some(value), &format!("{name} timestamp"))?),
            None => None,
        };
        points.push(CapturePoint {
            x: position.x,
            y: position.y,
            z: position.z,
            normal,
            timestamp: point_timestamp,
            session_id: fields.get("sessionId").map(|_| id.clone()),
            tracking: fields.get("tracking").map(|_| "normal".to_owned()),
        });
    }
    let camera_position = point3(capture.get("cameraPosition").and_then(point3_value), "Camera position")?;
    let normal = optional_normal(capture.get("normal"), "Capture surface normal")?;
    Ok(ValidatedCapture {
        schema_version: "1.0".into(),
        session_id: id,
        coordinate_system: COORDINATE_SYSTEM.into(),
        units: "m".into(),
        tracking: "normal".into(),
        timestamp: time,
        points,
        camera_position,
        source,
        normal,
    })
}
