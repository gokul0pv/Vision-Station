//! The light level that gives the clearest teach picture: levels are tried,
//! and each picture is judged by measurement and by the program's own AI.
//!
//! Measurement alone always says "brighter"; the part finder likes a dark
//! picture and the text reader has a best level of its own. So a level is
//! scored on all three, each smoothed along the levels, as one picture's luck
//! must not pick the level. Of those about as good as the best the brightest
//! is taken, but below full power, so the light can be raised as the lamp ages.
use crate::part_finder::{self, Ask};
use crate::py::rf;
use crate::{reader, PyErr, PyResult};
use serde_json::{json, Value};
use std::cmp::Ordering;
use std::time::Instant;
use vs_core::py::{g, sum};
use vs_cv::ops::{self, AREA};
use vs_cv::{np, Mat};

pub const LEVELS: [i64; 7] = [32, 64, 96, 128, 176, 224, 255];
/// Then in steps of 5 up to 15 either side of the best of those.
const STEP: usize = 5;
const SPAN: i64 = 15;
const FINE: usize = 6;
/// The long side of the picture the AI looks at.
const AI_SIZE: f64 = 2400.0;
/// Scores this close to the best are as good.
const TOLERANCE: f64 = 0.03;
/// Levels at most this leave room to grow.
const HEADROOM: i64 = 230;
const CLIP_LIMIT: f64 = 0.005;
const DARK_LIMIT: f64 = 0.02;
/// Shiny metal is burnt out at any useful level.
const SHINY: f64 = 0.10;
/// Parts, text, detail. The part finder reports the most in the darkest
/// picture, so it has the least say.
const WEIGHTS: [f64; 3] = [0.2, 0.5, 0.3];
/// The camera's exposure is then tried at these shares of its setting, and
/// changed only for a picture better by this much of the best score.
pub const FACTORS: [f64; 4] = [0.5, 0.7, 1.4, 2.0];
const GAIN: f64 = 0.05;
const SHORTEST_MS: f64 = 0.1;
const LONGEST_MS: f64 = 80.0;

/// One picture taken and judged.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Try {
    pub level: i64,
    pub exposure_ms: Option<f64>,
    /// light times exposure, against the camera's own
    drive: f64,
    pub mean: f64,
    /// shares burnt out and black
    pub clip: f64,
    pub dark: f64,
    pub detail: f64,
    /// None when that AI is not there
    pub parts: Option<f64>,
    pub parts_found: usize,
    pub text: Option<f64>,
    smooth: [Option<f64>; 3],
    pub score: f64,
}
impl Try {
    pub fn json(&self) -> Value {
        json!({"level": self.level, "exposure_ms": self.exposure_ms, "mean": self.mean, "clip": self.clip, "dark": self.dark, "detail": self.detail,
               "parts": self.parts, "parts_found": self.parts_found, "text": self.text, "score": self.score})
    }
}

/// The picture in one colour channel (B, G or R), still with three, for a job
/// set to work in black and white. Never chosen by itself: a camera shows
/// white light as green until its white is balanced.
pub fn to_mono(img: &Mat, channel: &str) -> PyResult<Mat> {
    match (img.is_colour(), channel) {
        (true, "B" | "G" | "R") => part_finder::colour(&img.plane("BGR".find(channel).unwrap_or(1))),
        _ => Ok(img.clone()),
    }
}
/// Brightness, burnt-out and black shares, and detail. Burnt out and detail
/// are taken on the strongest channel: one full colour is only part-way to
/// white in grey.
pub fn measure(img: &Mat) -> PyResult<Try> {
    let small = if img.rows().max(img.cols()) > 1600 { ops::rescale(img, 0.25, AREA)? } else { img.clone() };
    let all = small.to_vec::<u8>();
    let (grey, lit, hot) = if small.is_colour() {
        let mut total = [0u64; 3];
        all.chunks_exact(3).for_each(|p| (0..3).for_each(|c| total[c] += p[c] as u64));
        let hot: Vec<u8> = all.chunks_exact(3).map(|p| p[0].max(p[1]).max(p[2])).collect();
        (ops::gray(&small)?, small.plane(np::argmax(&total)), hot)
    } else {
        (small.clone(), small, all)
    };
    let share = |v: &[u8], f: fn(u8) -> bool| v.iter().filter(|x| f(**x)).count() as f64 / v.len() as f64;
    let dark = share(&lit.to_vec::<u8>(), |v| v <= 5);
    let lit = lit.to_f32();
    let (gx, gy) = (ops::sobel(&lit, 1, 0)?.to_vec::<f32>(), ops::sobel(&lit, 0, 1)?.to_vec::<f32>());
    let edges: Vec<f32> = gx.iter().zip(&gy).map(|(x, y)| (x * x + y * y).sqrt()).collect();
    Ok(Try { mean: np::mean_u8(&grey) / 255.0, clip: share(&hot, |v| v >= 250), dark, detail: np::mean(&edges) as f64, ..Default::default() })
}
/// What the AI makes of a picture: every part and every letter weighted by
/// how sure it is.
pub fn ask_ai(img: &Mat, t: &mut Try) -> PyResult<()> {
    let f = AI_SIZE / img.rows().max(img.cols()) as f64;
    let small = if f < 1.0 { ops::rescale(img, f, AREA)? } else { img.clone() };
    if let Ok(s) = part_finder::find(&small, Ask::default(), None) {
        t.parts_found = s.parts.len();
        t.parts = Some(np::sum(&s.parts.iter().map(|p| p.score).collect::<Vec<_>>()));
    }
    if let Ok(lines) = reader::read(&small, "auto", true) {
        t.text = Some(sum(lines.iter().filter(|l| l.confidence >= 0.5).map(|l| l.text.chars().count() as f64 * l.confidence)));
    }
    Ok(())
}

/// Every try's score: each measure as a share of the best, weighted, less what
/// burnt-out white and black cost. A measure the AI could not give is left out
/// and the others carry its weight. The tries are put in order of the light.
pub fn score(tries: &mut [Try]) {
    tries.sort_by(|a, b| a.drive.total_cmp(&b.drive));
    let raw: Vec<[Option<f64>; 3]> = tries.iter().map(|t| [t.parts, t.text, Some(t.detail)]).collect();
    for (i, t) in tries.iter_mut().enumerate() {
        t.smooth = std::array::from_fn(|m| {
            raw[i][m]?;
            let near: Vec<(f64, f64)> = [(0.25, i.wrapping_sub(1)), (0.5, i), (0.25, i + 1)].into_iter()
                .filter_map(|(w, j)| Some((w, (*raw.get(j)?)[m]?))).collect();
            Some(sum(near.iter().map(|(w, v)| w * v)) / sum(near.iter().map(|n| n.0)))
        });
    }
    let top: [Option<f64>; 3] = std::array::from_fn(|m| tries.iter().filter_map(|t| t.smooth[m]).reduce(f64::max).filter(|v| *v > 0.0));
    let used: Vec<(usize, f64)> = top.iter().enumerate().filter_map(|(m, t)| Some((m, (*t)?))).collect();
    let total = Some(sum(used.iter().map(|u| WEIGHTS[u.0]))).filter(|t| *t != 0.0).unwrap_or(1.0);
    // white that is there at every level is not the light's fault
    let always = tries.iter().map(|t| t.clip).fold(f64::INFINITY, f64::min);
    let allowed = CLIP_LIMIT.max(always * 1.5).max(SHINY);
    for t in tries {
        let s = sum(used.iter().map(|(m, top)| WEIGHTS[*m] * t.smooth[*m].unwrap_or(0.0) / top)) / total;
        t.score = rf(s - (4.0 * (t.clip - allowed).max(0.0) + 2.0 * (t.dark - DARK_LIMIT).max(0.0)), 4);
    }
}
fn top_score(t: &[Try]) -> f64 {
    t.iter().map(|t| t.score).fold(f64::NEG_INFINITY, f64::max)
}
/// The brightest try about as good as the best, below full power if one is,
/// or if a slightly worse one is. An error when every picture costs more than
/// it is worth (all burnt out, or black), as in the Python app: a level must
/// not be picked from those.
pub fn choose(tries: &[Try]) -> PyResult<&Try> {
    let top = top_score(tries);
    let least = |k: f64| top * (1.0 - k * TOLERANCE);
    let brightest = |f: &dyn Fn(&&Try) -> bool| tries.iter().filter(f).reduce(|a, b| if b.level > a.level { b } else { a });
    brightest(&|t| t.score >= least(1.0) && t.level <= HEADROOM)
        .or_else(|| brightest(&|t| t.score >= least(2.0) && t.level <= HEADROOM))
        .or_else(|| brightest(&|t| t.score >= least(1.0)))
        .ok_or_else(|| PyErr::value("max() iterable argument is empty"))
}
pub fn fine_levels(best: i64, tried: &[i64]) -> Vec<i64> {
    (-SPAN..=SPAN).step_by(STEP).map(|d| best + d).filter(|l| *l != best && (1..=255).contains(l) && !tried.contains(l)).collect()
}

/// What a search came to.
#[derive(Debug, Clone, Default)]
pub struct Chosen {
    pub level: i64,
    pub exposure_ms: Option<f64>,
    pub best: Try,
    /// every picture judged, in order of the light
    pub tries: Vec<Try>,
    /// those with another exposure
    pub exposures: usize,
    pub ai: bool,
    pub seconds: f64,
    pub by_person: bool,
}
/// How the pictures are taken and judged.
pub struct Judge<'a> {
    /// a picture exposed after the last change; None when the camera gave none
    pub grab: &'a mut dyn FnMut() -> Option<Mat>,
    /// adds what the AI makes of it; None to go by measurement alone
    pub ai: Option<&'a mut dyn FnMut(&Mat, &mut Try) -> PyResult<()>>,
    /// done, of how many, and the last
    pub progress: &'a mut dyn FnMut(usize, usize, &Try),
    pub stop: &'a dyn Fn() -> bool,
}
impl Judge<'_> {
    fn take(&mut self, level: i64, ms: Option<f64>, drive: f64) -> PyResult<Try> {
        let img = (self.grab)().ok_or_else(|| PyErr::new("RuntimeError", "the camera gave no picture"))?;
        let mut t = Try { level, exposure_ms: ms, drive, ..measure(&img)? };
        if let Some(ai) = &mut self.ai {
            ai(&img, &mut t)?;
        }
        Ok(t)
    }
}
/// Tries every level, then finer ones round the best, and leaves the light at
/// the best of all.
pub fn best_level(mut set: impl FnMut(i64) -> PyResult<()>, j: &mut Judge, levels: &[i64], fine: bool) -> PyResult<Chosen> {
    let start = Instant::now();
    let total = levels.len() + if fine { FINE } else { 0 };
    let mut tries: Vec<Try> = vec![];
    let mut run = |some: &[i64], tries: &mut Vec<Try>, j: &mut Judge| -> PyResult<()> {
        for &l in some {
            if (j.stop)() {
                break;
            }
            set(l)?;
            tries.push(j.take(l, None, l as f64)?);
            (j.progress)(tries.len(), total, &tries[tries.len() - 1]);
        }
        Ok(())
    };
    run(levels, &mut tries, j)?;
    if tries.is_empty() {
        return Err(PyErr::new("RuntimeError", "stopped before any picture was taken"));
    }
    if fine && tries.len() == levels.len() {
        let mut so_far = tries.clone();
        score(&mut so_far);
        let tried: Vec<i64> = tries.iter().map(|t| t.level).collect();
        run(&fine_levels(choose(&so_far)?.level, &tried), &mut tries, j)?;
    }
    score(&mut tries);
    let best = choose(&tries)?.clone();
    set(best.level)?;
    let ai = j.ai.is_some() && tries.iter().any(|t| t.parts.is_some_and(|v| v != 0.0) || t.text.is_some_and(|v| v != 0.0));
    Ok(Chosen { level: best.level, best, tries, ai, seconds: start.elapsed().as_secs_f64(), ..Default::default() })
}
/// After `best_level`: the camera's exposure tried at the level found, as the
/// light alone can run out. `done` and `total` are for the progress of both.
pub fn best_exposure(from: Chosen, mut set: impl FnMut(f64) -> PyResult<()>, j: &mut Judge, base_ms: f64, done: usize, total: Option<usize>) -> PyResult<Chosen> {
    let start = Instant::now();
    let mut seen = vec![rf(base_ms, 3)];
    for f in FACTORS {
        let ms = rf((base_ms * f).max(SHORTEST_MS).min(LONGEST_MS), 3);
        if !seen.contains(&ms) {
            seen.push(ms);
        }
    }
    let todo = &seen[1..];
    let mut new: Vec<Try> = vec![];
    for (i, &ms) in todo.iter().enumerate() {
        if (j.stop)() {
            break;
        }
        set(ms)?;
        new.push(j.take(from.level, Some(ms), from.level as f64 * ms / base_ms)?);
        (j.progress)(done + i + 1, total.unwrap_or(done + todo.len()), &new[new.len() - 1]);
    }
    let mut out = Chosen { exposure_ms: Some(base_ms), ..from };
    if !new.is_empty() {
        let mut both: Vec<Try> = out.tries.iter().map(|t| Try { exposure_ms: Some(base_ms), drive: t.level as f64, ..t.clone() }).collect();
        both.extend(new.iter().cloned());
        score(&mut both);
        let (light, other): (Vec<Try>, Vec<Try>) = both.iter().cloned().partition(|t| t.exposure_ms == Some(base_ms));
        // the first taken wins a tie
        let order = |t: &Try| new.iter().position(|n| n.exposure_ms == t.exposure_ms);
        let best = other.iter().max_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(Ordering::Equal).then(order(b).cmp(&order(a))));
        let kept = choose(&light)?;
        out.best = match best {
            Some(b) if b.score > kept.score + GAIN * top_score(&both).max(1e-6) => {
                out.exposure_ms = b.exposure_ms;
                b.clone()
            }
            _ => kept.clone(),
        };
        out.tries = both;
        out.exposures = new.len();
    }
    out.seconds += start.elapsed().as_secs_f64();
    set(out.exposure_ms.unwrap_or(base_ms))?;
    Ok(out)
}
impl Chosen {
    /// The best settings tried, the chosen one first: the pictures offered to
    /// choose the reference from.
    pub fn top(&self, n: usize) -> Vec<Try> {
        let ms = |t: &Try| rf(t.exposure_ms.filter(|v| *v != 0.0).or(self.exposure_ms).unwrap_or(0.0), 3);
        let mut by_score: Vec<&Try> = self.tries.iter().collect();
        by_score.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut out: Vec<Try> = vec![];
        for t in std::iter::once(&self.best).chain(by_score) {
            let ms = ms(t);
            if out.len() < n && !out.iter().any(|o| (o.level, o.exposure_ms.unwrap_or(0.0)) == (t.level, ms)) {
                out.push(Try { exposure_ms: Some(ms).filter(|v| *v != 0.0), ..t.clone() });
            }
        }
        out
    }
    /// What was chosen and why, in a sentence.
    pub fn describe(&self) -> String {
        let b = &self.best;
        let mut bits = vec![format!("{:.0} % grey", 100.0 * b.mean)];
        if self.ai {
            if b.parts.is_some() {
                bits.push(format!("{} components found by the AI", b.parts_found));
            }
            if let Some(t) = b.text {
                bits.push(format!("{} characters read", t as i64));
            }
        }
        if b.clip > CLIP_LIMIT {
            bits.push(format!("{:.1} % burnt out", 100.0 * b.clip));
        }
        let mut what = format!("Light level {}", self.level);
        if self.exposures > 0 {
            what += &format!(", exposure {} ms", g(self.exposure_ms.unwrap_or(0.0), 6));
        }
        let bits = bits.join(", ");
        if self.by_person {
            return format!("{what}: the picture you chose ({bits}).");
        }
        format!("{what}: the clearest picture of {} tried ({bits}), in {:.0} s.", self.tries.len(), self.seconds)
    }
}
