//! Python's own rules where they reach a result: truth, `str()`, `int()`.
use serde_json::{Map, Value};

pub type Dict = Map<String, Value>;

/// Python truthiness.
pub fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// Python's `==`: 1, 1.0 and True are one, and a dict has no order.
pub fn equal(a: &Value, b: &Value) -> bool {
    let num = |v: &Value| match v {
        Value::Bool(b) => Some(*b as i32 as f64),
        v => v.as_f64(),
    };
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| equal(p, q)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| equal(v, w))),
        _ => a == b || matches!((num(a), num(b)), (Some(x), Some(y)) if x == y),
    }
}

/// `str(v)` for the values a recipe or a setting can hold.
pub fn to_str(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// `str(v or "")`
pub fn str_or_empty(v: Option<&Value>) -> String {
    match v {
        Some(x) if truthy(v) => to_str(x),
        _ => String::new(),
    }
}

/// `int(v or fallback)`, with Python's ValueError text for a bad string.
pub fn int_or(v: Option<&Value>, fallback: i64) -> Result<i64, String> {
    if !truthy(v) {
        return Ok(fallback);
    }
    match v {
        Some(Value::Bool(_)) => Ok(1),
        Some(Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().map(|f| f.trunc() as i64))
            .ok_or_else(|| "OverflowError: int too large".to_string()),
        Some(Value::String(s)) => s.trim().parse::<i64>().map_err(|_| {
            format!("ValueError: invalid literal for int() with base 10: '{s}'")
        }),
        _ => Err("TypeError: int() argument must be a string or a real number".into()),
    }
}

/// `str.strip()`: Python also counts the separators \x1c-\x1f as spaces.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `dict(defaults, **cfg)`
pub fn merged(defaults: &Dict, cfg: Option<&Dict>) -> Dict {
    let mut out = defaults.clone();
    for (k, v) in cfg.into_iter().flatten() {
        out.insert(k.clone(), v.clone());
    }
    out
}

pub fn get_str<'a>(d: &'a Dict, k: &str) -> &'a str {
    d.get(k).and_then(Value::as_str).unwrap_or("")
}

/// `sum(v)` of floats as Python 3.12 and later add them: what each step rounds
/// off is kept and put back at the end.
pub fn sum(v: impl IntoIterator<Item = f64>) -> f64 {
    let mut v = v.into_iter();
    let Some(mut s) = v.next() else { return 0.0 };
    let mut lost = 0.0;
    for x in v {
        let t = s + x;
        lost += if s.abs() >= x.abs() { (s - t) + x } else { (x - t) + s };
        s = t;
    }
    if lost != 0.0 && f64::is_finite(lost) { s + lost } else { s }
}

/// `"%.{n}g" % x`
pub fn g(x: f64, n: usize) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.into();
    }
    if !x.is_finite() {
        return if x.is_nan() { "nan" } else if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    let s = format!("{x:.*e}", n - 1);
    let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
    let e: i32 = e.parse().unwrap_or(0);
    let cut = |t: &str| if t.contains('.') { t.trim_end_matches('0').trim_end_matches('.').to_string() } else { t.to_string() };
    if (-4..n as i32).contains(&e) {
        cut(&format!("{x:.*}", (n as i32 - 1 - e) as usize))
    } else {
        format!("{}e{}{:02}", cut(m), if e < 0 { '-' } else { '+' }, e.abs())
    }
}
