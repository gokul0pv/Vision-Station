//! Print found in an area, on a part, or in one box.
use super::turned::{corners, View};
use super::{Part, Progress, Stop};
use crate::py::{rf, ri, strip};
use crate::reader::{self, Line};
use crate::PyResult;
use std::sync::atomic::{AtomicUsize, Ordering};
use vs_cv::{ops, Mat};

/// Smaller parts carry no print that can be read, in pixels.
const LEAST_SIDE: i64 = 20;
/// From this size faint print is tried again.
const TRY_AGAIN_SIDE: i64 = 30;

fn cut(img: &Mat, area: [f64; 4]) -> (Mat, i64, i64) {
    let [x, y, w, h] = area.map(ri);
    let (x0, y0) = (x.max(0), y.max(0));
    let (x1, y1) = ((x + w).min(img.cols() as i64).max(x0), (y + h).min(img.rows() as i64).max(y0));
    (img.slice(y0, y1, x0, x1), x0, y0)
}
fn as_part(l: &Line) -> Option<Part> {
    let text = strip(&l.text);
    (!text.is_empty()).then(|| Part { rect: l.bbox, text: Some(text.into()), score: rf(l.confidence, 3), kind: Some(0), ..Default::default() })
}

/// Every line of print in an area (None: the whole picture), in reading order.
pub fn find(img: &Mat, area: Option<[f64; 4]>, progress: Progress) -> PyResult<Vec<Part>> {
    let (seen, x0, y0) = cut(img, area.unwrap_or([0.0, 0.0, img.cols() as f64, img.rows() as f64]));
    if seen.is_empty() {
        return Ok(vec![]);
    }
    progress(0, 1);
    let mut parts: Vec<Part> = reader::read(&seen, "auto", true)?.iter().filter_map(as_part).collect();
    for p in &mut parts {
        p.rect[0] += x0;
        p.rect[1] += y0;
    }
    parts.sort_by_key(|p| (p.rect[1].div_euclid(p.rect[3].max(8)), p.rect[0]));
    progress(1, 1);
    Ok(parts)
}
/// The print in one box the user has just moved, resized or turned, and how
/// surely it was read.
pub fn in_box(img: &Mat, b: [f64; 4], angle: f64) -> PyResult<(String, f64)> {
    let [x, y, w, h] = b;
    let m = (ri(w.max(h) * 0.15) + 2) as f64;
    let wide = [x - m, y - m, w + 2.0 * m, h + 2.0 * m];
    let seen = if angle != 0.0 { View::of(img, wide, angle)?.picture } else { cut(img, wide).0 };
    let mut lines: Vec<Line> = reader::read(&seen, "auto", true)?.into_iter().filter(|l| !strip(&l.text).is_empty()).collect();
    if lines.is_empty() {
        return Ok((String::new(), 0.0));
    }
    lines.sort_by_key(|l| (l.bbox[1], l.bbox[0]));
    let text = lines.iter().map(|l| strip(&l.text)).collect::<Vec<_>>().join(" ");
    Ok((text, rf(lines.iter().map(|l| l.confidence).fold(f64::MAX, f64::min), 3)))
}
/// The print on each part, read from the part's own cut, upright to it. Over
/// the whole area at once the reader lost a board's small print.
pub fn on_parts(img: &Mat, parts: &[Part], progress: Progress, stop: Stop) -> PyResult<Vec<Part>> {
    let todo: Vec<&Part> = parts.iter().filter(|p| p.rect[2].min(p.rect[3]) >= LEAST_SIDE).collect();
    let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let read = |p: &Part| -> PyResult<Vec<Part>> {
        if stop() {
            return Ok(vec![]);
        }
        let [x, y, w, h] = p.rect;
        let m = (0.25 * w.max(h) as f64) as i64 + 4;
        let v = View::of(img, [x - m, y - m, w + 2 * m, h + 2 * m].map(|v| v as f64), p.angle)?;
        let edge = m as f64 / 2.0;
        // on the part, not the board round it
        let on = |c: f64, side: usize| edge <= c && c <= side as f64 - edge;
        let out = reader::read(&v.picture, "auto", w.min(h) >= TRY_AGAIN_SIDE)?.iter().filter_map(as_part).filter(|l| {
            let [x, y, w, h] = l.rect.map(|v| v as f64);
            on(x + w / 2.0, v.picture.cols()) && on(y + h / 2.0, v.picture.rows())
        }).map(|l| v.back(&l)).collect();
        progress(done.fetch_add(1, Ordering::SeqCst) + 1, todo.len());
        Ok(out)
    };
    let mut all: Vec<(usize, PyResult<Vec<Part>>)> = std::thread::scope(|s| {
        let work: Vec<_> = (0..todo.len().min(8)).map(|_| s.spawn(|| {
            let mut mine = vec![];
            loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                let Some(p) = todo.get(i) else { return mine };
                mine.push((i, read(p)));
            }
        })).collect();
        work.into_iter().flat_map(|w| w.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    });
    all.sort_by_key(|a| a.0);
    Ok(all.into_iter().map(|a| a.1).collect::<PyResult<Vec<_>>>()?.concat())
}
/// Each line of print goes to the smallest part its middle lies on. One on
/// bare board is no part's.
pub fn attach(parts: &mut [Part], lines: Vec<Part>) -> PyResult<()> {
    parts.iter_mut().for_each(|p| p.lines.clear());
    let shapes = parts.iter().map(|p| corners(p.rect.map(|v| v as f64), p.angle)).collect::<PyResult<Vec<_>>>()?;
    for l in lines {
        let [x, y, w, h] = l.rect.map(|v| v as f64);
        let mut best: Option<usize> = None;
        for (i, s) in shapes.iter().enumerate() {
            let size = |i: usize| parts[i].rect[2] * parts[i].rect[3];
            if ops::in_polygon(s, (x + w / 2.0) as f32, (y + h / 2.0) as f32)? && best.is_none_or(|b| size(i) < size(b)) {
                best = Some(i);
            }
        }
        if let Some(b) = best {
            parts[b].lines.push(l);
        }
    }
    Ok(())
}
