//! Exposure: measuring it, and finding the right one.
//!
//! A clipped region holds nothing about how far past white it was: every LED
//! core of an over-exposed faceplate read as white. No correction worked out
//! from the picture can help, so the exposure is changed and looked at again.
use crate::py::r;
use crate::PyResult;
use serde_json::{json, Value};
use vs_cv::{np, Mat};

/// A pixel at or above this has lost its value.
const CLIP: u8 = 254;
/// Per cent of the region allowed to clip.
pub const TARGET: f64 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Clipping {
    pub clipped: f64,
    pub near: f64,
    pub peak: u8,
    pub median: f64,
    pub bright: f64,
}
impl Clipping {
    pub fn json(&self) -> Value {
        json!({"clipped_pct": self.clipped, "near_clipped_pct": self.near, "peak": self.peak, "median": self.median, "bright_pct": self.bright})
    }
}
/// The region of a picture, or all of it when the region lies outside.
pub(crate) fn part_of(img: &Mat, roi: Option<[f64; 4]>) -> Mat {
    let sub = roi.map(|q| {
        let [x, y, w, h] = q.map(|v| v as i64);
        let (x, y) = (x.max(0), y.max(0));
        img.slice(y, y + h.max(1), x, x + w.max(1))
    });
    sub.filter(|s| !s.is_empty()).unwrap_or_else(|| img.clone())
}
/// How much of a region has lost its colour, in per cent.
pub fn clipping(img: &Mat, roi: Option<[f64; 4]>) -> Clipping {
    let part = part_of(img, roi);
    let n = part.channels();
    let top: Vec<u8> = (0..part.rows()).flat_map(|y| part.row::<u8>(y).chunks_exact(n).map(|p| *p.iter().max().unwrap_or(&0)).collect::<Vec<_>>()).collect();
    let share = |v: u8| 100.0 * top.iter().filter(|m| **m >= v).count() as f64 / (top.len() as f64).max(1.0);
    Clipping { clipped: share(CLIP), near: share(245), peak: top.iter().copied().max().unwrap_or(0), median: np::median_u8(&top), bright: share(60) }
}
/// Whether a picture can support a check, in words. Reading an LED's colour
/// needs its core unclipped; whether it is lit does not.
pub fn advise(img: &Mat, roi: Option<[f64; 4]>, purpose: &str) -> Value {
    let c = clipping(img, roi);
    let mut ok = true;
    let (kind, text) = if purpose == "colour" && c.clipped > 2.0 {
        ok = false;
        ("bad", format!("{:.1}% of this region is clipped. LED cores read as white whatever colour they are, so colour cannot be measured here. \
                         Reduce exposure until this is under {TARGET:.2}%.", c.clipped))
    } else if purpose == "colour" && c.clipped > TARGET {
        ("warn", format!("{:.2}% clipped. Colour on the brightest features is unreliable.", c.clipped))
    } else if purpose == "colour" && c.peak < 90 {
        ("warn", format!("Nothing in this region is brighter than {}, so colour will be noisy. Increase exposure.", c.peak))
    } else if purpose != "colour" && c.bright < 0.05 {
        ("warn", "Almost nothing here is lit. If LEDs should be on, increase exposure.".into())
    } else {
        ("good", format!("Exposure looks right for {purpose}."))
    };
    json!({"metrics": c.json(), "ok": ok, "findings": [[kind, text]]})
}

/// The longest exposure that keeps a region unclipped, between `lo` and `hi`
/// milliseconds: a shorter one only makes the picture noisier. Clipping only
/// grows with exposure, so the range is halved until it is within 5 %.
/// `shot` sets an exposure and gives a picture taken with it.
pub fn find(mut shot: impl FnMut(f64) -> PyResult<Option<Mat>>, roi: Option<[f64; 4]>, lo: f64, hi: f64, target: f64, steps: usize) -> PyResult<Value> {
    let mut history = vec![];
    let mut measure = |ms: f64| -> PyResult<Option<Clipping>> {
        let Some(c) = shot(ms)?.map(|m| clipping(&m, roi)) else { return Ok(None) };
        history.push(json!({"exposure_ms": r(ms, 4), "clipped_pct": r(c.clipped, 4), "peak": c.peak}));
        Ok(Some(c))
    };
    let Some(first) = measure(lo)? else { return Ok(json!({"ok": false, "reason": "no frames from the camera", "history": history})) };
    if first.clipped > target {
        return Ok(json!({"ok": false, "exposure_ms": lo, "reason": format!(
            "clipping persists at the shortest exposure ({lo:.3} ms). Reduce gain, close the aperture, or add a filter."), "history": history}));
    }
    if let Some(c) = measure(hi)?.filter(|c| c.clipped <= target) {
        return Ok(json!({"ok": true, "exposure_ms": hi, "reason": "nothing clips even at the longest exposure tried",
                         "clipped_pct": c.clipped, "history": history}));
    }
    let (mut good, mut bad) = (lo, hi);
    for _ in 0..steps {
        let mid = (good * bad).powf(0.5); // exposure spans decades
        let Some(c) = measure(mid)? else { break };
        *if c.clipped <= target { &mut good } else { &mut bad } = mid;
        if bad / good < 1.05 {
            break;
        }
    }
    let last = measure(good)?;
    Ok(json!({"ok": true, "exposure_ms": r(good, 4), "clipped_pct": last.map(|c| r(c.clipped, 4)), "peak": last.map(|c| c.peak),
              "reason": format!("longest exposure keeping clipping under {target:.2}%"), "history": history}))
}
