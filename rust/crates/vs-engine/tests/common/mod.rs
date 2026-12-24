//! Comparing one of our answers with the recorded one.
use serde_json::Value;

/// Drawn places, in pixels: fitted shapes pass through a linear-algebra
/// library in numpy, whose last digits differ from one computer to the next.
const NEAR: f64 = 1e-3;

/// OpenCV names its own source file in an error: where it was built.
pub fn plain(s: &str) -> String {
    match (s.find("OpenCV("), s.find(" error: (")) {
        (Some(a), Some(b)) if a < b => format!("{}{}", &s[..a], &s[b..]),
        // a caption cuts it short before its end
        (Some(a), None) => s[..a].into(),
        _ => s.into(),
    }
}
/// Where two answers first differ.
pub fn differ(at: &str, py: &Value, rs: &Value, near: bool) -> Option<String> {
    let say = || Some(format!("{at}: python {} rust {}", short(py), short(rs)));
    match (py, rs) {
        (Value::Object(a), Value::Object(b)) => {
            if a.keys().ne(b.keys()) {
                return Some(format!("{at} keys: python {:?} rust {:?}", a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>()));
            }
            a.iter().find_map(|(k, v)| differ(&format!("{at}.{k}"), v, &b[k], near || k == "graphics"))
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return say();
            }
            a.iter().zip(b).enumerate().find_map(|(i, (x, y))| differ(&format!("{at}[{i}]"), x, y, near))
        }
        (Value::Number(a), Value::Number(b)) => {
            let (x, y) = (a.as_f64()?, b.as_f64()?);
            if x == y || (near && (x - y).abs() <= NEAR) { None } else { say() }
        }
        (Value::String(a), Value::String(b)) if plain(a) == plain(b) => None,
        _ if py == rs => None,
        _ => say(),
    }
}
pub fn short(v: &Value) -> String {
    v.to_string().chars().take(260).collect()
}

