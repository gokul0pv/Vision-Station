//! Lines for the LineChart control.

/// `values` left to right as SVG commands on a 1000 x 1000 field, `lo` at the
/// bottom and `hi` at the top. A value that is not a number breaks the line.
pub fn line(values: &[f64], lo: f64, hi: f64) -> String {
    let (n, span) = (values.len().max(2) - 1, if hi > lo { hi - lo } else { 1.0 });
    let mut out = String::new();
    let mut open = false;
    for (i, v) in values.iter().enumerate() {
        if !v.is_finite() {
            open = false;
            continue;
        }
        let y = 1000.0 - ((v - lo) / span).clamp(0.0, 1.0) * 1000.0;
        out += &format!("{}{:.1} {:.1}", if open { 'L' } else { 'M' }, i as f64 * 1000.0 / n as f64, y);
        open = true;
    }
    out
}

/// The next 1, 2 or 5 times a power of ten: a round top for a scale.
pub fn round_up(v: f64) -> f64 {
    if v.is_nan() || v <= 0.0 {
        return 1.0;
    }
    let p = 10f64.powf(v.log10().floor());
    *[1.0, 2.0, 5.0, 10.0].iter().map(|k| k * p).collect::<Vec<_>>().iter().find(|t| **t >= v - 1e-9 * p).unwrap_or(&v)
}
