//! Settings read as Python reads them, and errors worded as Python words
//! them: they are shown to the operator and stored with the result.
use serde_json::Value;
pub use vs_core::py::{is_space, strip, truthy, Dict};
use vs_core::pyjson;

#[derive(Debug, Clone, PartialEq)]
pub struct PyErr {
    pub ty: String,
    pub msg: String,
}
pub type PyResult<T> = Result<T, PyErr>;

impl PyErr {
    pub fn new(ty: &str, msg: impl Into<String>) -> Self {
        PyErr { ty: ty.into(), msg: msg.into() }
    }
    pub fn value(msg: impl Into<String>) -> Self {
        Self::new("ValueError", msg)
    }
    pub fn typ(msg: impl Into<String>) -> Self {
        Self::new("TypeError", msg)
    }
}
impl std::fmt::Display for PyErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.ty, self.msg)
    }
}
impl std::error::Error for PyErr {}
impl From<vs_cv::CvError> for PyErr {
    fn from(e: vs_cv::CvError) -> Self {
        Self::new("error", e.0)
    }
}

pub fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}
/// `str(v)`
pub fn str_of(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::String(s) => s.clone(),
        Value::Number(n) if n.is_f64() => float_str(n.as_f64().unwrap_or(0.0)),
        Value::Number(n) => n.to_string(),
        Value::Array(a) => format!("[{}]", a.iter().map(repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter().map(|(k, v)| format!("{}: {}", quoted(k), repr(v))).collect::<Vec<_>>().join(", ")
        ),
    }
}
pub fn float_str(f: f64) -> String {
    match pyjson::float_repr(f).as_str() {
        "NaN" => "nan".into(),
        "Infinity" => "inf".into(),
        "-Infinity" => "-inf".into(),
        s => s.into(),
    }
}
/// `repr(v)`
pub fn repr(v: &Value) -> String {
    match v {
        Value::String(s) => quoted(s),
        o => str_of(o),
    }
}
pub fn quoted(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::from(q);
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == q => {
                o.push('\\');
                o.push(c);
            }
            c => o.push(c),
        }
    }
    o.push(q);
    o
}

/// `float(v)`
pub fn float(v: &Value) -> PyResult<f64> {
    match v {
        Value::Bool(b) => Ok(*b as i32 as f64),
        Value::Number(n) => Ok(n.as_f64().unwrap_or(f64::NAN)),
        Value::String(s) => parse_float(s)
            .ok_or_else(|| PyErr::value(format!("could not convert string to float: {}", quoted(s)))),
        o => Err(PyErr::typ(format!("float() argument must be a string or a real number, not '{}'", type_name(o)))),
    }
}
/// Single underscores may stand between digits.
fn without_underscores(s: &str) -> Option<String> {
    let c: Vec<char> = s.chars().collect();
    let digit = |i: Option<&char>| i.is_some_and(char::is_ascii_digit);
    let ok = c.iter().enumerate().all(|(i, x)| {
        *x != '_' || (i > 0 && digit(c.get(i - 1)) && digit(c.get(i + 1)))
    });
    ok.then(|| s.replace('_', ""))
}
pub fn parse_float(s: &str) -> Option<f64> {
    let t = without_underscores(strip(s))?;
    // Rust reads the same forms as Python, inf and nan included
    t.parse().ok()
}
/// `int(v)`
pub fn int(v: &Value) -> PyResult<i64> {
    match v {
        Value::Bool(b) => Ok(*b as i64),
        Value::Number(n) => match n.as_i64() {
            Some(i) => Ok(i),
            None => {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if f.is_nan() { Err(PyErr::value("cannot convert float NaN to integer")) } else { Ok(f as i64) }
            }
        },
        Value::String(s) => without_underscores(strip(s))
            .and_then(|t| t.parse().ok())
            .ok_or_else(|| PyErr::value(format!("invalid literal for int() with base 10: {}", quoted(s)))),
        o => Err(PyErr::typ(format!(
            "int() argument must be a string, a bytes-like object or a real number, not '{}'",
            type_name(o)
        ))),
    }
}

/// A check's settings.
pub trait Settings {
    fn raw(&self, k: &str) -> Option<&Value>;
    /// `float(p.get(k, d))`
    fn num(&self, k: &str, d: f64) -> PyResult<f64> {
        self.raw(k).map_or(Ok(d), float)
    }
    /// `float(p.get(k, 0) or 0)`
    fn num_or0(&self, k: &str) -> PyResult<f64> {
        self.raw(k).filter(|v| truthy(Some(v))).map_or(Ok(0.0), float)
    }
    /// `int(p.get(k, d))`
    fn whole(&self, k: &str, d: i64) -> PyResult<i64> {
        self.raw(k).map_or(Ok(d), int)
    }
    fn whole_or0(&self, k: &str) -> PyResult<i64> {
        self.raw(k).filter(|v| truthy(Some(v))).map_or(Ok(0), int)
    }
    /// `p.get(k, d)` where only words mean anything
    fn word<'a>(&'a self, k: &str, d: &'a str) -> &'a str {
        match self.raw(k) {
            None => d,
            Some(v) => v.as_str().unwrap_or(""),
        }
    }
    /// `p.get(k, d)` as a yes or no
    fn yes(&self, k: &str, d: bool) -> bool {
        self.raw(k).map_or(d, |v| truthy(Some(v)))
    }
    /// `p.get(k)` when it is not None
    fn given(&self, k: &str) -> Option<&Value> {
        self.raw(k).filter(|v| !v.is_null())
    }
}
impl Settings for Dict {
    fn raw(&self, k: &str) -> Option<&Value> {
        self.get(k)
    }
}

/// `round(x, n)` as a result value; not-a-number is kept as null.
pub fn r(x: f64, n: usize) -> Value {
    if x.is_finite() { Value::from(pyjson::round(x, n)) } else { Value::Null }
}
pub fn rf(x: f64, n: usize) -> f64 {
    if x.is_finite() { pyjson::round(x, n) } else { x }
}
/// `round(x, n)` where x is a numpy float32: rounded in 32 bits.
pub fn r32(x: f32, n: i32) -> Value {
    let k = 10f32.powi(n);
    if x.is_finite() { Value::from(((x * k).round_ties_even() / k) as f64) } else { Value::Null }
}
/// `int(round(x))`
pub fn ri(x: f64) -> i64 {
    x.round_ties_even() as i64
}
/// `"%.4g" % x`
pub fn g4(x: f64) -> String {
    if x == 0.0 || !x.is_finite() {
        return if x == 0.0 { "0".into() } else { float_str(x) };
    }
    let s = format!("{x:.3e}");
    let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
    let e: i32 = e.parse().unwrap_or(0);
    let cut = |t: &str| {
        if t.contains('.') { t.trim_end_matches('0').trim_end_matches('.').to_string() } else { t.to_string() }
    };
    if (-4..4).contains(&e) {
        cut(&format!("{x:.*}", (3 - e) as usize))
    } else {
        format!("{}e{}{:02}", cut(m), if e < 0 { '-' } else { '+' }, e.abs())
    }
}
