//! JSON text and rounding exactly as Python writes them, so recipes, results
//! and packages stay byte for byte what the Python app would have saved.
use serde_json::Value;
use std::fmt::Write as _;

/// `repr(float)`
pub fn float_repr(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    // the shortest digits that read back, and of two equally short the one
    // nearest the value, a tie going to the even digit as in Python
    let short = format!("{f:e}");
    let digits = short.split('e').next().unwrap_or("").chars().filter(char::is_ascii_digit).count();
    let near = format!("{f:.*e}", digits.saturating_sub(1));
    let sci = if near.parse() == Ok(f) { near } else { short };
    let (mant, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let e: i32 = exp.parse().unwrap_or(0);
    if f != 0.0 && !(-4..16).contains(&e) {
        return format!("{mant}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    }
    let decimals = (mant.trim_start_matches('-').len() as i32 - 2).max(0) - e;
    format!("{:.*}", decimals.max(1) as usize, f)
}

/// `round(x, n)`: to even on the exact decimal value, as Python does.
pub fn round(x: f64, n: usize) -> f64 {
    format!("{x:.n$}").parse().unwrap_or(x)
}

fn string(out: &mut String, s: &str, ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (ascii && (c as u32) > 0x7e) => {
                let mut b = [0u16; 2];
                for u in c.encode_utf16(&mut b) {
                    let _ = write!(out, "\\u{u:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn put(out: &mut String, v: &Value, indent: Option<usize>, level: usize, ascii: bool) {
    let newline = |out: &mut String, level: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * level));
        }
    };
    let comma = if indent.is_some() { "," } else { ", " };
    match v {
        Value::Number(n) if n.is_f64() => out.push_str(&float_repr(n.as_f64().unwrap_or(0.0))),
        Value::String(s) => string(out, s, ascii),
        Value::Array(a) if !a.is_empty() => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                out.push_str(if i > 0 { comma } else { "" });
                newline(out, level + 1);
                put(out, x, indent, level + 1, ascii);
            }
            newline(out, level);
            out.push(']');
        }
        Value::Object(o) if !o.is_empty() => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                out.push_str(if i > 0 { comma } else { "" });
                newline(out, level + 1);
                string(out, k, ascii);
                out.push_str(": ");
                put(out, x, indent, level + 1, ascii);
            }
            newline(out, level);
            out.push('}');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// `json.dumps(v, indent=indent)`
pub fn dumps(v: &Value, indent: Option<usize>) -> String {
    let mut out = String::new();
    put(&mut out, v, indent, 0, true);
    out
}
