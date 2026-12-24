//! A number field as Qt keeps it: rounded to its decimals, inside its limits.
/// As a QDoubleSpinBox rounds: an exact half goes away from zero (2.25 to 2.3),
/// where Python and Rust take the even digit.
pub fn round(v: f64, decimals: usize) -> f64 {
    let all = format!("{:.60}", v.abs());
    let rest = &all[all.find('.').map_or(all.len(), |i| i + 1 + decimals)..];
    let half = rest.starts_with('5') && rest[1..].bytes().all(|b| b == b'0');
    let v = if half { f64::from_bits(v.to_bits() + 1) } else { v };
    format!("{v:.decimals$}").parse().unwrap_or(v)
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Number {
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub decimals: usize,
}
impl Number {
    pub fn new(min: f64, max: f64, decimals: usize, value: f64) -> Number {
        let mut n = Number { value, min, max, decimals };
        n.limit(min, max);
        n
    }
    fn round(&self, v: f64) -> f64 {
        round(v, self.decimals)
    }
    pub fn set(&mut self, v: f64) {
        self.value = self.round(v).clamp(self.min, self.max);
    }
    pub fn limit(&mut self, min: f64, max: f64) {
        (self.min, self.max) = (self.round(min), self.round(max).max(self.round(min)));
        self.set(self.value);
    }
}
