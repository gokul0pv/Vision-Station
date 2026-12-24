//! The recording of tools/record_canvas.py, and how answers are compared.
use serde_json::Value;
use vs_cv::Mat;

pub fn path() -> String {
    std::env::var("VS_CANVAS_CASES").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../.check/canvas/canvas.json").into())
}
pub fn load() -> Value {
    let path = path();
    let s = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}. Make it with tools/record_canvas.py"));
    serde_json::from_slice(&s).expect("json")
}
/// The recorder's picture; the last ones are kept, making one is slow in a dev build.
pub fn picture(w: usize, h: usize, grey: bool, k: usize) -> Mat {
    type Kept = Vec<((usize, usize, bool, usize), Mat)>;
    thread_local!(static KEPT: std::cell::RefCell<Kept> = const { std::cell::RefCell::new(vec![]) });
    KEPT.with_borrow_mut(|v| {
        let key = (w, h, grey, k);
        if let Some((_, m)) = v.iter().find(|p| p.0 == key) {
            return m.clone();
        }
        if v.len() == 60 {
            v.remove(0);
        }
        v.push((key, made(w, h, grey, k)));
        v[v.len() - 1].1.clone()
    })
}
fn made(w: usize, h: usize, grey: bool, k: usize) -> Mat {
    let mut v = Vec::with_capacity(w * h * if grey { 1 } else { 3 });
    for y in 0..h {
        for x in 0..w {
            v.push(((x * 7 + y * 13 + k) % 256) as u8);
            if !grey {
                v.extend([((x + y * 3 + k) % 256) as u8, ((x * 5 + y) % 251) as u8]);
            }
        }
    }
    Mat::from_slice::<u8>(h, w, if grey { 1 } else { 3 }, &v)
}
pub fn same(a: &Value, b: &Value, tol: f64) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => (x.as_f64().unwrap() - y.as_f64().unwrap()).abs() <= tol,
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y, tol)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w, tol))),
        _ => a == b,
    }
}
