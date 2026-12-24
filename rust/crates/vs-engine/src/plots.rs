//! Plots for a check's own window: brightness along a caliper with the edges
//! it found, and a histogram.
use crate::PyResult;
use vs_cv::ops::{self, Colour, IPt, LINE_4, LINE_8, LINE_AA};
use vs_cv::Mat;

const GRID: Colour = [222.0; 3];
const AXIS: Colour = [150.0; 3];
const INK: Colour = [60.0; 3];
const PROFILE: Colour = [180.0, 110.0, 40.0];
const GRADIENT: Colour = [40.0, 140.0, 230.0];
const PASS: Colour = [74.0, 158.0, 30.0];
const FAIL: Colour = [58.0, 52.0, 214.0];
const W: i32 = 720;
const H: i32 = 260;

fn look(st: &str) -> Colour {
    if st == "pass" { PASS } else { FAIL }
}
fn frame(title: &str) -> PyResult<(Mat, [i32; 4])> {
    let mut img = Mat::full(H as usize, W as usize, [246; 3]);
    let (left, right, top, bottom) = (46, 12, if title.is_empty() { 10 } else { 24 }, 24);
    for k in 1..4 {
        let y = top + (H - top - bottom) * k / 4;
        ops::line(&mut img, [left, y], [W - right, y], GRID, 1, LINE_8)?;
    }
    ops::rectangle(&mut img, [left, top], [W - right, H - bottom], AXIS, 1, LINE_8)?;
    if !title.is_empty() {
        ops::put_text(&mut img, title, [left, 16], 0.45, INK, 1)?;
    }
    Ok((img, [left, top, W - right, H - bottom]))
}
fn xmap(n: usize, b: [i32; 4]) -> impl Fn(f64) -> i32 {
    let span = (n as f64 - 1.0).max(1.0);
    move |i| (b[0] as f64 + (b[2] - b[0]) as f64 * i / span).round_ties_even() as i32
}
fn ymap(lo: f64, hi: f64, b: [i32; 4]) -> impl Fn(f64) -> i32 {
    let rng = if hi - lo == 0.0 { 1.0 } else { hi - lo };
    move |v| (b[3] as f64 - (b[3] - b[1]) as f64 * (v - lo) / rng).round_ties_even() as i32
}
fn shade(img: Mat, b: [i32; 4], x0: i32, x1: i32, st: &str) -> PyResult<Mat> {
    let mut over = img.deep();
    ops::rectangle(&mut over, [x0, b[1] + 1], [x1, b[3] - 1], look(st), -1, LINE_8)?;
    Ok(ops::add_weighted(&over, 0.12, &img, 0.88, 0.0)?)
}

/// marks: edge positions; spans: pairs shaded between two positions.
pub fn profile(prof: &[f32], grad: &[f32], marks: &[(f64, &str)], spans: &[(f64, f64)], title: &str) -> PyResult<Mat> {
    let (mut img, b) = frame(title)?;
    if prof.len() < 2 {
        return Ok(img);
    }
    let x = xmap(prof.len(), b);
    for (p, q) in spans {
        let (p, q) = (x(*p), x(*q));
        img = shade(img, b, p.min(q), p.max(q), "pass")?;
    }
    let range = |a: &[f32]| a.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), v| (l.min(*v), h.max(*v)));
    let (lo, hi) = range(prof);
    let y = ymap(lo as f64, hi as f64, b);
    let pts: Vec<IPt> = prof.iter().enumerate().map(|(i, v)| [x(i as f64), y(*v as f64)]).collect();
    ops::polylines(&mut img, &pts, false, PROFILE, 2, LINE_AA)?;
    let m = grad.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
    let m = if m == 0.0 { 1.0 } else { m };
    let yg = ymap(-m, m, b);
    ops::line(&mut img, [b[0], yg(0.0)], [b[2], yg(0.0)], AXIS, 1, LINE_4)?;
    let gp: Vec<IPt> = grad.iter().enumerate().map(|(i, v)| [x(i as f64), yg(*v as f64)]).collect();
    ops::polylines(&mut img, &gp, false, GRADIENT, 1, LINE_AA)?;
    for (at, st) in marks {
        ops::line(&mut img, [x(*at), b[1]], [x(*at), b[3]], look(st), 1, LINE_8)?;
    }
    ops::put_text(&mut img, "brightness", [b[0] + 4, b[3] - 6], 0.35, PROFILE, 1)?;
    ops::put_text(&mut img, "edge strength", [b[0] + 80, b[3] - 6], 0.35, GRADIENT, 1)?;
    ops::put_text(&mut img, "0", [b[0] - 10, H - 8], 0.35, INK, 1)?;
    ops::put_text(&mut img, &(prof.len() - 1).to_string(), [b[2] - 24, H - 8], 0.35, INK, 1)?;
    Ok(img)
}

pub fn histogram(px: &[f32], band: (i64, i64), mean: f64, status: &str, title: &str) -> PyResult<Mat> {
    let (img, b) = frame(title)?;
    if px.is_empty() {
        return Ok(img);
    }
    let mut hist = [0f32; 256];
    px.iter().for_each(|v| hist[(*v as i64).clamp(0, 255) as usize] += 1.0);
    let x = xmap(256, b);
    let y = ymap(0.0, hist.iter().fold(0f32, |m, v| m.max(*v)) as f64, b);
    let mut img = shade(img, b, x(band.0 as f64), x(band.1 as f64), status)?;
    for (g, v) in hist.iter().enumerate().filter(|(_, v)| **v > 0.0) {
        let c = x(g as f64);
        ops::line(&mut img, [c, b[3] - 1], [c, y(*v as f64)], PROFILE, 2, LINE_8)?;
    }
    let c = x(mean);
    ops::line(&mut img, [c, b[1]], [c, b[3]], look(status), 1, LINE_8)?;
    ops::put_text(&mut img, &format!("mean {mean:.1}"), [c + 3, b[1] + 12], 0.38, look(status), 1)?;
    for g in [0, 128, 255] {
        ops::put_text(&mut img, &g.to_string(), [x(g as f64) - 8, H - 8], 0.35, INK, 1)?;
    }
    Ok(img)
}
