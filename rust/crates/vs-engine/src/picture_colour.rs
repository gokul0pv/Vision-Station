//! Clearer colour for a job's camera pictures: black and white points and a
//! colour lift, measured once and kept in the job, so the reference and every
//! run are treated alike. A camera in its raw format sends flat, greyish
//! pictures. Never measured again for each picture: a stretch that changed
//! with each board would change what the checks compare.
use crate::py::{self, rf, ri, truthy};
use crate::{PyErr, PyResult};
use serde_json::{json, Value};
use vs_cv::ops::{self, AREA};
use vs_cv::{np, Mat};

pub const SATURATION: f64 = 1.35;
/// Never more than this off the dark end, nor a white below this stretched.
const MAX_BLACK: f64 = 40.0;
const MIN_WHITE: f64 = 170.0;
/// BT.601's weights for blue, green, red.
const LUMA: [f32; 3] = [0.114, 0.587, 0.299];
/// Colour lifts tried. A contrast curve washed the chip markings out.
pub const OPTIONS: [f64; 4] = [1.0, 1.2, 1.35, 1.5];
const WEIGHTS: [(&str, f64); 2] = [("text", 0.6), ("parts", 0.4)];
/// The AI's own noise from run to run: within it the stronger lift is taken.
const TOLERANCE: f64 = 0.03;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Colour {
    pub black: i64,
    pub white: i64,
    pub saturation: f64,
}
impl Colour {
    /// As saved in a recipe; None when it says nothing or changes nothing.
    pub fn of(v: &Value) -> Option<Colour> {
        let o = v.as_object()?;
        let c = Colour {
            black: o.get("black").map_or(Ok(0), py::int).ok()?,
            white: o.get("white").map_or(Ok(255), py::int).ok()?,
            saturation: o.get("saturation").map_or(Ok(1.0), py::float).ok()?,
        };
        Some(c).filter(|c| !c.is_nothing())
    }
    pub fn json(&self) -> Value {
        json!({"black": self.black, "white": self.white, "saturation": self.saturation})
    }
    fn is_nothing(&self) -> bool {
        self.black == 0 && self.white == 255 && (self.saturation - 1.0).abs() < 1e-3
    }
    /// The one step that does it all: levels, then colour.
    pub fn matrix(&self) -> [[f32; 4]; 3] {
        let (b, w, s) = (self.black as f64, self.white as f64, self.saturation);
        let k = 255.0 / (w - b).max(1.0);
        std::array::from_fn(|y| std::array::from_fn(|x| if x == 3 { (-b * k) as f32 } else {
            ((1.0 - s) as f32 * LUMA[x] + s as f32 * f32::from(x == y)) * k as f32
        }))
    }
    pub fn apply(&self, img: &Mat) -> PyResult<Mat> {
        if self.is_nothing() || img.channels() != 3 { Ok(img.clone()) } else { Ok(ops::mix_channels(img, &self.matrix())?) }
    }
}
/// The levels of a picture, with a colour lift. None when it has no colour.
pub fn measure(img: &Mat, saturation: f64) -> PyResult<Option<Colour>> {
    if img.channels() != 3 {
        return Ok(None);
    }
    let small = if img.rows().max(img.cols()) > 1600 { ops::rescale(img, 0.25, AREA)? } else { img.clone() };
    let each = |f: fn(&[u8]) -> u8| -> Vec<u8> { (0..small.rows()).flat_map(|y| small.row::<u8>(y).chunks_exact(3).map(f).collect::<Vec<_>>()).collect() };
    // black from the darkest channel and white from the brightest: neither end
    // is pushed past what any channel reaches
    let lo = np::percentile_u8(&each(|p| p[0].min(p[1]).min(p[2])), 0.3);
    let hi = np::percentile_u8(&each(|p| p[0].max(p[1]).max(p[2])), 99.7);
    let black = ri(lo.clamp(0.0, MAX_BLACK));
    let white = ri(hi.max(MIN_WHITE).max((black + 64) as f64)).min(255);
    Ok(Some(Colour { black, white, saturation: rf(saturation, 3) }))
}
/// The colour lift the AI reads a picture best at. `judge` tells how many
/// parts and how much text it finds in one. Every lift tried comes back too.
pub fn choose(img: &Mat, mut judge: impl FnMut(&Mat) -> PyResult<Value>, stop: impl Fn() -> bool) -> PyResult<(Option<Colour>, Vec<Value>)> {
    let Some(base) = measure(img, SATURATION)? else { return Ok((None, vec![])) };
    let mut rows = vec![];
    for s in OPTIONS {
        if stop() {
            break;
        }
        let got = Colour { saturation: s, ..base }.apply(img).and_then(|m| judge(&m)).unwrap_or(Value::Null);
        rows.push(json!({"saturation": s, "parts": got.get("parts"), "parts_found": got.get("parts_found"), "text": got.get("text")}));
    }
    let top = |k: &str| rows.iter().filter_map(|r| r[k].as_f64()).fold(f64::NAN, f64::max);
    let used: Vec<(&str, f64, f64)> = WEIGHTS.iter().map(|(k, w)| (*k, *w, top(k))).filter(|u| u.2 > 0.0).collect();
    if used.is_empty() {
        return Ok((Some(base), rows));
    }
    let total: f64 = used.iter().map(|u| u.1).sum();
    let scores: Vec<f64> = rows.iter().map(|r| {
        used.iter().map(|(k, w, top)| w * r.get(k).filter(|v| truthy(Some(v))).and_then(Value::as_f64).unwrap_or(0.0) / top).sum::<f64>() / total
    }).collect();
    rows.iter_mut().zip(&scores).for_each(|(r, s)| r["score"] = json!(s));
    let best = scores.iter().copied().fold(f64::MIN, f64::max);
    let pick = OPTIONS.iter().zip(&scores).filter(|o| *o.1 >= best * (1.0 - TOLERANCE)).map(|o| *o.0).fold(f64::NAN, f64::max);
    if pick.is_nan() {
        return Err(PyErr::value("no colour could be chosen"));
    }
    Ok((Some(Colour { saturation: pick, ..base }), rows))
}
