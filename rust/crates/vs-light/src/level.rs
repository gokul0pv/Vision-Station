//! A picture's brightness, and the light's level that gives the one wanted.
//!
//! Brightness is the mean grey (0-1) and the share of pixels at white. The
//! level is changed until the mean meets the target without more than
//! `max_clipped` burnt out. Matching the job's teach picture keeps every
//! picture as bright as the one the checks compare against.
use serde_json::Value;
use vs_core::py::Dict;
use vs_cv::{np, ops, Mat};

pub const CLIP_GREY: u8 = 250;
/// Within 6 % of the target: left alone.
pub const DEADBAND: f64 = 0.06;
/// One run changes the level by at most 35 %.
pub const MAX_STEP: f64 = 0.35;
/// Keep adjusted moves the light only when this many of a job's runs in a row
/// ask for it, all the same way. Parts differ, one a little darker, the next
/// shinier: answered part by part, no two pictures were as bright
/// (light.log 2026-12-26: job_1 at 29, 35, 29, 35). An ageing lamp or daylight
/// asks every time.
pub const STEADY_RUNS: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measure {
    pub mean: f64,
    /// burnt out: any colour at white, as one colour can be full while the grey is not
    pub clipped: f64,
}

/// None for an empty picture. Every 4th pixel of every 4th row is looked at.
pub fn measure(img: &Mat) -> Option<Measure> {
    if img.is_empty() {
        return None;
    }
    let (n, w) = (img.channels(), img.cols().div_ceil(4));
    let mut px = Vec::with_capacity(img.rows().div_ceil(4) * w * n);
    for y in (0..img.rows()).step_by(4) {
        for p in img.row::<u8>(y).chunks_exact(n).step_by(4) {
            px.extend_from_slice(p);
        }
    }
    let small = Mat::from_slice(px.len() / (w * n), w, n, &px);
    let hot = px.chunks_exact(n).filter(|p| p.iter().take(3).any(|v| *v >= CLIP_GREY)).count();
    let grey = if n > 1 { ops::gray(&small).ok()? } else { small };
    Some(Measure { mean: np::mean_u8(&grey) / 255.0, clipped: hot as f64 / (px.len() / n) as f64 })
}

pub(crate) fn number(cfg: &Dict, key: &str, default: f64) -> f64 {
    match cfg.get(key) {
        Some(Value::String(s)) => s.trim().parse().unwrap_or(default),
        Some(Value::Bool(b)) => *b as u8 as f64,
        v => v.and_then(Value::as_f64).unwrap_or(default),
    }
}
/// Whether the job's teach picture is the target, so it has to be measured.
pub fn follows_reference(cfg: &Dict) -> bool {
    cfg.get("target").is_none_or(|t| t == "reference")
}
/// The mean grey to aim for: the teach picture's, or the fixed one.
pub fn target_of(cfg: &Dict, reference: Option<Measure>) -> f64 {
    match reference.filter(|_| follows_reference(cfg)) {
        Some(m) => m.mean,
        None => (number(cfg, "target_percent", 45.0) / 100.0).min(0.95).max(0.02),
    }
}
/// The share allowed at white: as much as the teach picture has, as a shiny
/// part is partly white whatever the light; else the setting.
pub fn clip_limit(cfg: &Dict, reference: Option<Measure>) -> f64 {
    let base = number(cfg, "max_clipped", 0.5) / 100.0;
    match reference.filter(|_| follows_reference(cfg)) {
        Some(m) => base.max(m.clipped * 1.25 + 0.002),
        None => base,
    }
}

/// How many times brighter this picture could be before more than
/// `max_clipped` of it is burnt out. At least 1.
pub fn headroom(img: &Mat, max_clipped: f64) -> f64 {
    let n = img.channels();
    let mut count = [0u64; 256];
    for y in (0..img.rows()).step_by(4) {
        for p in img.row::<u8>(y).chunks_exact(n).step_by(4) {
            count[p.iter().take(3).max().copied().unwrap_or(0) as usize] += 1;
        }
    }
    let allowed = max_clipped * count.iter().sum::<u64>() as f64;
    let mut hot = 0;
    for v in (1..256).rev() {
        hot += count[v];
        if hot as f64 > allowed {
            return ((CLIP_GREY - 1) as f64 / v as f64).max(1.0); // v and brighter must stay below white
        }
    }
    CLIP_GREY as f64
}

/// The level for the next picture, from this one: in proportion to how far the
/// mean is off, not at all within the dead band so that it does not hunt,
/// never more than `MAX_STEP`, and always down when too much is burnt out.
/// `room`: this picture's headroom; never raised past it, as a part too dark on
/// the whole and shiny in one place was turned up and down for ever.
pub fn next_level(level: i64, m: Measure, target: f64, max_clipped: f64, room: Option<f64>) -> i64 {
    let level = level.clamp(1, 255);
    if m.clipped > max_clipped {
        return (level - 1).min((level as f64 * 0.85) as i64).max(1);
    }
    if (m.mean - target).abs() <= DEADBAND * target.max(0.05) {
        return level;
    }
    let mut ratio = (target / m.mean.max(0.004)).min(1.0 + MAX_STEP).max(1.0 - MAX_STEP);
    if let Some(room) = room.filter(|r| ratio > *r) {
        if room <= 1.0 + DEADBAND {
            return level;
        }
        ratio = room;
    }
    let mut new = (level as f64 * ratio).round_ties_even() as i64;
    if new == level {
        new += if ratio > 1.0 { 1 } else { -1 };
    }
    new.clamp(1, 255)
}

/// How `auto_level` gets its pictures and tells how far it is.
pub struct Search<'a> {
    /// a picture exposed after the last change; None when the camera gave none
    pub grab: &'a mut dyn FnMut() -> Option<Mat>,
    /// done, of how many, the level and what it gave
    pub progress: &'a mut dyn FnMut(usize, usize, i64, Measure),
    pub stop: &'a dyn Fn() -> bool,
}
/// The level found, what it gave, and every try.
#[derive(Debug, Clone, PartialEq)]
pub struct Adjusted {
    pub level: i64,
    pub measure: Measure,
    pub tries: Vec<(i64, Measure)>,
}
pub const STEPS: usize = 9;

/// Finds the level now, halving 1-255 with one fresh picture each: the try
/// nearest the target that does not burn out.
pub fn auto_level(mut set: impl FnMut(i64), target: f64, max_clipped: f64, steps: usize, s: &mut Search) -> Result<Adjusted, String> {
    let (mut lo, mut hi) = (1, 255);
    let mut tries: Vec<(i64, Measure)> = vec![];
    for i in 0..steps {
        if (s.stop)() {
            break;
        }
        let mid = (lo + hi) / 2;
        set(mid);
        let m = (s.grab)().as_ref().and_then(measure).ok_or("the camera gave no picture")?;
        tries.push((mid, m));
        (s.progress)(i + 1, steps, mid, m);
        if m.clipped > max_clipped || m.mean > target {
            hi = mid;
        } else {
            lo = mid;
        }
        if hi - lo <= 1 {
            break;
        }
    }
    if tries.is_empty() {
        return Err("stopped before any picture was taken".into());
    }
    // Out of reach: every try too dark or too bright. Levels next to each other
    // often give the same grey, and the nearest one would stop short of the end.
    let dark = |m: &Measure| m.mean < target && m.clipped <= max_clipped;
    let bright = |m: &Measure| m.mean > target || m.clipped > max_clipped;
    for (end, too) in [(255, &dark as &dyn Fn(&Measure) -> bool), (1, &bright)] {
        if tries.iter().all(|t| too(&t.1)) && !tries.iter().any(|t| t.0 == end) && !(s.stop)() {
            set(end);
            if let Some(m) = (s.grab)().as_ref().and_then(measure) {
                tries.push((end, m));
            }
            if tries.iter().all(|t| too(&t.1)) {
                return Ok(Adjusted { level: end, measure: tries[tries.len() - 1].1, tries });
            }
        }
    }
    let fits: Vec<_> = tries.iter().filter(|t| t.1.clipped <= max_clipped).collect();
    let among = if fits.is_empty() { tries.iter().collect() } else { fits };
    let off = |t: &(i64, Measure)| (t.1.mean - target).abs();
    let (level, m) = among.into_iter().min_by(|a, b| off(a).total_cmp(&off(b))).copied().ok_or("stopped before any picture was taken")?;
    set(level);
    Ok(Adjusted { level, measure: m, tries })
}
