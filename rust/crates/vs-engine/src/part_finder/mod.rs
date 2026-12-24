//! Find parts: every component in an area, found by a network, so they need
//! not be boxed one at a time.
//!
//! The network proposes boxes from tiles at several sizes (`net`). Duplicates,
//! groups drawn round several parts and bare board are dropped, and what looks
//! alike becomes one type (`clean`), so twelve inductors are "type A x 12" to
//! name or drop at once. A turned area is searched in a turned copy, and more
//! of each kind is found by its look (`turned`). What the user keeps becomes
//! checks (`checks`), with the print on each part read (`print`).
pub mod checks;
pub mod clean;
pub mod net;
pub mod print;
pub mod turned;

use crate::part_library::Library;
use crate::py::{rf, ri};
use crate::PyResult;
use clean::{Board, Box4};
pub use clean::type_name;
pub use net::{available, device_name, model_name};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Instant;
use turned::{overlap, part_patch};
use vs_cv::ops::{self, GRAY2BGR};
use vs_cv::Mat;

/// x, y, width, height, in whole pixels
pub type Rect = [i64; 4];
/// Told how far a search is: done, of how many. May be called from any thread.
pub type Progress<'a> = &'a (dyn Fn(usize, usize) + Sync);
pub type Stop<'a> = &'a (dyn Fn() -> bool + Sync);

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Part {
    pub rect: Rect,
    pub score: f64,
    /// its type; None for a kind only the library knows, until it is merged
    pub kind: Option<usize>,
    /// degrees, clockwise on the screen
    pub angle: f64,
    /// a line of print is a part with a text
    pub text: Option<String>,
    /// how it was found, when the network did not
    pub how: Option<String>,
    /// the library's kind, and the name it was kept under
    pub library: Option<String>,
    pub name: String,
    /// print on the part
    pub lines: Vec<Part>,
}
impl Part {
    /// centre, size, angle
    pub fn turned_box(&self) -> [f64; 5] {
        let [x, y, w, h] = self.rect.map(|v| v as f64);
        [x + w / 2.0, y + h / 2.0, w, h, self.angle]
    }
    fn type_or_first(&self) -> usize {
        self.kind.unwrap_or(0)
    }
    pub fn json(&self) -> Value {
        let mut v = json!({"box": self.rect, "score": self.score, "type": self.kind, "angle": self.angle});
        let mut put = |k: &str, x: Value| v[k] = x;
        if let Some(t) = &self.text {
            put("text", json!(t));
        }
        if let Some(h) = &self.how {
            put("how", json!(h));
        }
        if let Some(k) = &self.library {
            put("kind", json!(k));
            put("name", json!(self.name));
        }
        if !self.lines.is_empty() {
            put("text_lines", self.lines.iter().map(Part::json).collect());
        }
        v
    }
}

#[derive(Debug, Clone)]
pub struct Found<B> {
    pub boxes: Vec<B>,
    pub scores: Vec<f32>,
}
impl<B> Default for Found<B> {
    fn default() -> Self {
        Found { boxes: vec![], scores: vec![] }
    }
}
impl<B: Copy> Found<B> {
    fn keep(&mut self, f: impl Fn(&B, f32) -> bool) {
        let at: Vec<usize> = (0..self.boxes.len()).filter(|i| f(&self.boxes[*i], self.scores[*i])).collect();
        self.pick(&at);
    }
    fn pick(&mut self, at: &[usize]) {
        self.boxes = at.iter().map(|i| self.boxes[*i]).collect();
        self.scores = at.iter().map(|i| self.scores[*i]).collect();
    }
}
/// What the network proposed for one area, before clean-up.
#[derive(Debug, Clone)]
pub enum Raw {
    Upright(Found<Box4>),
    /// centre, size, angle: from a network that turns its boxes
    Turned(Found<[f32; 5]>),
}
/// Everything one search worked out, to be given back with another
/// sensitivity: the network is not run again.
#[derive(Debug, Clone, Default)]
pub struct Candidates {
    /// for each turn of the picture
    passes: Vec<(f64, Raw)>,
    /// copies found by their look, for the parts they were found from
    more: Vec<(Vec<Key>, Vec<Part>)>,
}
type Key = (Rect, usize, i64);

#[derive(Debug, Clone, Default)]
pub struct Search {
    pub parts: Vec<Part>,
    pub types: usize,
    pub names: BTreeMap<usize, String>,
    pub ms: f64,
    pub device: &'static str,
    /// how many the network did not find
    pub more: usize,
    pub candidates: Candidates,
}

pub(crate) fn colour(m: &Mat) -> PyResult<Mat> {
    if m.is_colour() || m.is_empty() { Ok(m.clone()) } else { Ok(ops::cvt(m, GRAY2BGR)?) }
}
/// By type, then in rows of 40 pixels, then left to right.
pub(crate) fn sort(parts: &mut [Part]) {
    parts.sort_by_key(|p| (p.kind, p.rect[1].div_euclid(40), p.rect[0]));
}
fn types(parts: &[Part]) -> usize {
    parts.iter().filter_map(|p| p.kind).max().map_or(0, |t| t + 1)
}
fn group_by_look(img: &Mat, parts: &mut [Part]) -> PyResult<()> {
    let cuts = parts.iter().map(|p| part_patch(img, p)).collect::<PyResult<Vec<_>>>()?;
    let sizes: Vec<_> = parts.iter().map(|p| (p.rect[2] as f32, p.rect[3] as f32)).collect();
    parts.iter_mut().zip(clean::group(&cuts, &sizes)?).for_each(|(p, t)| p.kind = Some(t));
    Ok(())
}

/// Parts in an area of a colour picture, upright as the network sees them.
/// `sensitivity` 0 to 1: higher finds fainter parts and more clutter. `raw` is
/// what an earlier search of the same area proposed.
fn in_area(img: &Mat, area: Option<[f64; 4]>, sensitivity: f64, progress: Progress, raw: Option<Raw>) -> PyResult<(Vec<Part>, Option<Raw>)> {
    let (w, h) = (img.cols() as i64, img.rows() as i64);
    let rect = area.map(|a| {
        let [x, y, aw, ah] = a.map(ri);
        let (x, y) = (x.max(0), y.max(0));
        [x, y, aw.min(w - x), ah.min(h - y)]
    });
    let [rx, ry, rw, rh] = rect.unwrap_or([0, 0, w, h]);
    let crop = img.slice(ry, ry + rh, rx, rx + rw);
    if crop.is_empty() {
        return Ok((vec![], None));
    }
    let raw = match raw {
        Some(r) => r,
        None => net::net()?.raw(img, rect, progress)?,
    };
    let conf = (0.40 - 0.34 * sensitivity.clamp(0.0, 1.0)) as f32;
    let largest = (0.25 * rw as f64 * rh as f64) as f32;
    let parts = match &raw {
        Raw::Upright(all) => {
            let mut f = all.clone();
            f.keep(|b, s| s >= conf && (b[2] - b[0]).min(b[3] - b[1]) >= 6.0 && clean::area(b) <= largest);
            f.pick(&clean::nms(&f.boxes, &f.scores, 0.55)?);
            if !f.boxes.is_empty() {
                let board = Board::of(&crop, &f.boxes)?;
                f.keep(|b, _| board.is_part(b));
                let mut weak = all.clone();
                weak.keep(|b, s| s >= 0.06 && clean::area(b) <= largest);
                weak.pick(&clean::nms(&weak.boxes, &weak.scores, 0.6)?);
                f.pick(&clean::keep_parts(&f.boxes, &f.scores, &weak.boxes, &weak.scores));
            }
            let cuts: Vec<Mat> = f.boxes.iter().map(|b| {
                let [x1, y1, x2, y2] = b.map(|v| v as i64);
                crop.slice(y1, y2, x1, x2)
            }).collect();
            let sizes: Vec<_> = f.boxes.iter().map(|b| (b[2] - b[0], b[3] - b[1])).collect();
            let kinds = clean::group(&cuts, &sizes)?;
            f.boxes.iter().zip(&f.scores).zip(kinds).map(|((b, s), t)| {
                let [x1, y1, x2, y2] = b.map(f64::from);
                Part { rect: [ri(x1) + rx, ri(y1) + ry, ri(x2 - x1).max(1), ri(y2 - y1).max(1)], score: rf(*s as f64, 3), kind: Some(t), ..Default::default() }
            }).collect()
        }
        Raw::Turned(all) => {
            let mut f = all.clone();
            f.keep(|b, s| s >= conf && b[2].min(b[3]) >= 6.0 && b[2] * b[3] <= largest);
            f.pick(&ops::nms_boxes(&f.boxes.iter().map(|b| b.map(f64::from)).collect::<Vec<_>>(), &f.scores, 0.55)?);
            if !f.boxes.is_empty() {
                let round = |f: &Found<[f32; 5]>| f.boxes.iter().map(net::Shape::round).collect::<Vec<_>>();
                let board = Board::of(&crop, &round(&f))?;
                f.keep(|b, _| board.is_part(&net::Shape::round(b)));
                f.pick(&clean::keep_parts(&round(&f), &f.scores, &[], &[]));
            }
            let mut parts: Vec<Part> = f.boxes.iter().zip(&f.scores).map(|(b, s)| {
                let [cx, cy, w, h, a] = b.map(f64::from);
                let (w, h, a) = turned::fold(w, h, a);
                // straight parts read 1 to 3 degrees off: kept straight
                let angle = if a.abs() < 3.0 { 0.0 } else { rf(a, 2) };
                Part { rect: [ri(cx - w / 2.0) + rx, ri(cy - h / 2.0) + ry, ri(w).max(1), ri(h).max(1)], score: rf(*s as f64, 3), angle, ..Default::default() }
            }).collect();
            group_by_look(img, &mut parts)?;
            parts
        }
    };
    let mut parts = parts;
    sort(&mut parts);
    Ok((parts, Some(raw)))
}

/// The network's parts in an area turned by `angle` degrees, and with
/// `any_angle` those lying at any angle in it.
///
/// The network knows only parts square to the picture; in one turned 30
/// degrees it proposes nothing. So the picture is searched as it is, and once
/// more turned for each angle parts may lie at.
fn by_network(img: &Mat, area: Option<[f64; 4]>, angle: f64, sensitivity: f64, any_angle: bool, progress: Progress, raw: &mut Candidates) -> PyResult<Vec<Part>> {
    let given = |raw: &Candidates, t: f64| raw.passes.iter().find(|p| p.0 == t).map(|p| p.1.clone());
    let known = given(raw, 0.0);
    let turned_model = match &known {
        Some(r) => matches!(r, Raw::Turned(_)),
        None => net::net()?.turned,
    };
    let turns = if turned_model { vec![0.0] } else { turned::turns(angle, any_angle) };
    let upright = ((angle + 180.0).rem_euclid(360.0) - 180.0).abs() < 1e-6;
    if turns == [0.0] && upright {
        let (parts, r) = in_area(img, area, sensitivity, progress, known)?;
        raw.store(0.0, r);
        return Ok(parts);
    }
    let whole = area.unwrap_or([0.0, 0.0, img.cols() as f64, img.rows() as f64]);
    let poly = turned::corners(whole, angle)?;
    // the area's own turn is the user's word for how its parts lie; the others
    // must show it in the parts' edges
    let own_turns = turned::turns(angle, false);
    let mut found: Vec<(f64, Part)> = vec![];
    for (k, turn) in turns.iter().copied().enumerate() {
        let step = |i: usize, n: usize| progress(k * 100 + 100 * i / n.max(1), 100 * turns.len());
        let known = given(raw, turn);
        let (parts, r) = if turn == 0.0 {
            let side = |c: usize, f: fn(f32, f32) -> f32| poly.iter().map(|p| p[c]).reduce(f).unwrap_or(0.0);
            let (x0, y0, x1, y1) = (side(0, f32::min).floor(), side(1, f32::min).floor(), side(0, f32::max).ceil(), side(1, f32::max).ceil());
            in_area(img, Some([x0, y0, x1 - x0, y1 - y0].map(f64::from)), sensitivity, &step, known)?
        } else {
            let (view, inner) = turned::view(img, whole, angle, turn)?;
            let (parts, r) = in_area(&view.picture, Some(inner), sensitivity, &step, known)?;
            let own = k == 1 && own_turns.len() > 1 && own_turns.last() == Some(&turn);
            let mut kept = vec![];
            for p in parts {
                let p = view.back(&p);
                if if own { turned::nearer_turn(img, &p)? } else { turned::tilted(img, &p)? } {
                    kept.push(p);
                }
            }
            (kept, r)
        };
        raw.store(turn, r);
        for p in parts {
            let [x, y, w, h] = p.rect.map(|v| v as f64);
            if ops::in_polygon(&poly, (x + w / 2.0) as f32, (y + h / 2.0) as f32)? {
                // one square to the picture wins a near tie: a turned pass
                // sees it too, a little less surely
                found.push((p.score + if turn == 0.0 { 0.03 } else { 0.0 }, p));
            }
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut kept: Vec<Part> = vec![];
    for (_, p) in found {
        if !overlaps(&p, &kept, |v| v >= 0.5)? {
            kept.push(p);
        }
    }
    group_by_look(img, &mut kept)?;
    sort(&mut kept);
    Ok(kept)
}
/// Whether the part and one of `others` cover each other by as much as `much`
/// says is too much.
pub(crate) fn overlaps(p: &Part, others: &[Part], much: impl Fn(f64) -> bool) -> PyResult<bool> {
    let a = p.turned_box();
    for q in others {
        let b = q.turned_box();
        if much(overlap(&a, &b)?.max(overlap(&b, &a)?)) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The network's parts as the key of the copies found from them.
fn key(parts: &[Part]) -> Vec<Key> {
    let mut k: Vec<Key> = parts.iter().map(|p| (p.rect, p.type_or_first(), (rf(p.angle, 1) * 10.0).round() as i64)).collect();
    k.sort_unstable();
    k
}
impl Candidates {
    fn store(&mut self, turn: f64, r: Option<Raw>) {
        if let Some(r) = r {
            self.passes.retain(|p| p.0 != turn);
            self.passes.push((turn, r));
        }
    }
    /// The copies of these parts were already looked for.
    pub fn knows(&self, parts: &[Part]) -> bool {
        let k = key(parts);
        self.more.iter().any(|m| m.0 == k)
    }
}

/// How an area is searched.
#[derive(Clone, Copy)]
pub struct Ask<'a> {
    /// x, y, width, height; None for the whole picture
    pub area: Option<[f64; 4]>,
    /// the area turned, in degrees
    pub angle: f64,
    pub sensitivity: f64,
    /// parts may lie at any angle
    pub any_angle: bool,
    /// None: only what the network finds
    pub library: Option<&'a Library>,
    pub progress: Progress<'a>,
    pub stop: Stop<'a>,
}
impl Default for Ask<'_> {
    fn default() -> Self {
        Ask { area: None, angle: 0.0, sensitivity: 0.5, any_angle: false, library: None, progress: &|_, _| (), stop: &|| false }
    }
}
/// What Find parts shows: the network's parts, then more of each kind it
/// found, and the kinds kept in the library, found by their look. `before` is
/// what the last search of the same area answered: the network runs only for
/// what it has not seen, and copies are looked for again only when its parts
/// changed.
pub fn find(img: &Mat, ask: Ask, before: Option<Candidates>) -> PyResult<Search> {
    let t = Instant::now();
    let img = &colour(img)?;
    let mut known = before.unwrap_or_default();
    let parts = by_network(img, ask.area, ask.angle, ask.sensitivity, ask.any_angle, ask.progress, &mut known)?;
    let mut out = Search { types: types(&parts), parts, device: device_name(), ..Default::default() };
    if let Some(lib) = ask.library {
        let k = key(&out.parts);
        let more = match known.more.iter().find(|m| m.0 == k) {
            Some(m) => m.1.clone(),
            None => {
                // whatever happens here, the network's parts are never lost
                let more = lib.more(img, &out.parts, ask.area, ask.angle, ask.stop, true, ask.any_angle).unwrap_or_else(|e| {
                    eprintln!("[part library] {e}");
                    vec![]
                });
                if known.more.len() >= 12 {
                    known.more.remove(0);
                }
                known.more.push((k, more.clone()));
                more
            }
        };
        let mut new = vec![];
        for p in more {
            if !overlaps(&p, &out.parts, |v| v > 0.3)? {
                new.push(p);
            }
        }
        out.merge(new);
        out.more = out.parts.iter().filter(|p| p.how.is_some()).count();
    }
    out.ms = t.elapsed().as_secs_f64() * 1000.0;
    out.candidates = known;
    Ok(out)
}
impl Search {
    /// Adds what was found by its look: copies keep their kind's type, and
    /// each library kind becomes a type of its own under its name.
    pub fn merge(&mut self, found: Vec<Part>) {
        let mut next = types(&self.parts);
        let mut of: Vec<(Option<String>, usize)> = vec![];
        for mut p in found {
            if p.kind.is_none() {
                p.kind = Some(match of.iter().find(|o| o.0 == p.library) {
                    Some(o) => o.1,
                    None => {
                        of.push((p.library.clone(), next));
                        if !p.name.is_empty() {
                            self.names.insert(next, p.name.clone());
                        }
                        next += 1;
                        next - 1
                    }
                });
            }
            self.parts.push(p);
        }
        sort(&mut self.parts);
        self.types = types(&self.parts);
    }
}
