//! Exact reproductions of the JavaScript built-ins whose IEEE behaviour differs
//! from the Rust standard library (`Math.hypot`, `Math.max`/`Math.min` NaN
//! propagation, `Math.sign` of zero, `Number#toString`).

/// V8's `Math.hypot`: scale by the largest magnitude, then Kahan-sum the
/// squares. Bit-identical to Node for finite, infinite and NaN inputs.
pub(crate) fn hypot(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut one_is_nan = false;
    let mut max = 0.0f64;
    for &value in values {
        if value.is_nan() {
            one_is_nan = true;
        } else {
            let abs = value.abs();
            if abs > max {
                max = abs;
            }
        }
    }
    if max == f64::INFINITY {
        return f64::INFINITY;
    }
    if one_is_nan {
        return f64::NAN;
    }
    if max == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut compensation = 0.0f64;
    for &value in values {
        let n = value.abs() / max;
        let summand = n * n - compensation;
        let preliminary = sum + summand;
        compensation = (preliminary - sum) - summand;
        sum = preliminary;
    }
    sum.sqrt() * max
}

/// `Math.max(...values)`: NaN if any value is NaN, `-Infinity` when empty,
/// and `+0` preferred over `-0`.
pub(crate) fn max(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut result = f64::NEG_INFINITY;
    for value in values {
        if value.is_nan() {
            return f64::NAN;
        }
        if value > result || (value == 0.0 && result == 0.0 && result.is_sign_negative()) {
            result = value;
        }
    }
    result
}

/// `Math.min(...values)`: NaN if any value is NaN, `+Infinity` when empty,
/// and `-0` preferred over `+0`.
pub(crate) fn min(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut result = f64::INFINITY;
    for value in values {
        if value.is_nan() {
            return f64::NAN;
        }
        if value < result || (value == 0.0 && result == 0.0 && value.is_sign_negative()) {
            result = value;
        }
    }
    result
}

/// `Math.sign`: NaN stays NaN and signed zeros are returned unchanged.
pub(crate) fn sign(value: f64) -> f64 {
    if value.is_nan() || value == 0.0 {
        value
    } else if value > 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// JavaScript truthiness of a number (`!value` is false).
pub(crate) fn truthy(value: f64) -> bool {
    !(value == 0.0 || value.is_nan())
}

/// `Number.isInteger`.
pub(crate) fn is_integer(value: f64) -> bool {
    value.is_finite() && value.trunc() == value
}

/// `String(value)` for a number (ECMAScript Number::toString, radix 10).
pub(crate) fn number_to_string(value: f64) -> String {
    if value.is_nan() {
        return "NaN".into();
    }
    if value == 0.0 {
        return "0".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    let negative = value < 0.0;
    // Rust's `{:e}` yields the shortest round-tripping digits, as JS does.
    let formatted = format!("{:e}", value.abs());
    let (mantissa, exponent) = match formatted.split_once('e') {
        Some(parts) => parts,
        None => return formatted,
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let exponent: i64 = exponent.parse().unwrap_or(0);
    let k = digits.len() as i64;
    let n = exponent + 1;
    let body = if k <= n && n <= 21 {
        let mut s = digits.clone();
        s.extend(std::iter::repeat_n('0', (n - k) as usize));
        s
    } else if 0 < n && n <= 21 {
        let (int, frac) = digits.split_at(n as usize);
        format!("{int}.{frac}")
    } else if -6 < n && n <= 0 {
        let mut s = String::from("0.");
        s.extend(std::iter::repeat_n('0', (-n) as usize));
        s.push_str(&digits);
        s
    } else {
        let e = n - 1;
        let sign = if e < 0 { '-' } else { '+' };
        let (first, rest) = digits.split_at(1);
        if rest.is_empty() {
            format!("{first}e{sign}{}", e.abs())
        } else {
            format!("{first}.{rest}e{sign}{}", e.abs())
        }
    };
    if negative {
        format!("-{body}")
    } else {
        body
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_formatting_matches_javascript() {
        for (value, expected) in [
            (5.0, "5"),
            (2.5, "2.5"),
            (0.1, "0.1"),
            (1e-7, "1e-7"),
            (1.5e-7, "1.5e-7"),
            (0.000001, "0.000001"),
            (123456.789, "123456.789"),
            (1e21, "1e+21"),
            (1e20, "100000000000000000000"),
            (-0.0, "0"),
            (-3.25, "-3.25"),
            (20.000000000000004, "20.000000000000004"),
        ] {
            assert_eq!(number_to_string(value), expected);
        }
    }

    #[test]
    fn hypot_edge_cases() {
        assert_eq!(hypot(&[]), 0.0);
        assert_eq!(hypot(&[f64::NAN, f64::INFINITY]), f64::INFINITY);
        assert!(hypot(&[f64::NAN, 1.0]).is_nan());
        assert_eq!(hypot(&[3.0, 4.0]), 5.0);
        assert_eq!(hypot(&[1e300, 1e300]), 1e300 * 2f64.sqrt());
    }
}
