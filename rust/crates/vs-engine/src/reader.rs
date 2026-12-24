//! Finds and reads every line of print in a picture, at any angle: a network
//! marks where print is, each line is cut out along its own angle, and a
//! second network reads it, every way up it could be.
//!
//! The networks are the PP-OCR ones in models/ocr.
use crate::infer::{self, Model};
use crate::paths;
use crate::py::{is_space, ri, rf, strip, PyErr, PyResult};
use crate::base::P64;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use vs_cv::ops::{self, Pt};
use vs_cv::{np, Mat};

const DET: [&str; 4] = ["det_medium.onnx", "det_server.onnx", "det_small.onnx", "det_mobile.onnx"];
const REC: [&str; 4] = ["rec_medium.onnx", "rec_server.onnx", "rec_small.onnx", "rec_mobile.onnx"];
const TILE: usize = 1280;
/// shared between neighbouring tiles
const OVERLAP: usize = 192;
const REC_H: usize = 48;
const REC_MAX_W: f64 = 3200.0;
const REC_BATCH: usize = 16;
pub const MEAN: [f32; 3] = [0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0];
pub const STD: [f32; 3] = [0.229 * 255.0, 0.224 * 255.0, 0.225 * 255.0];

/// One line of print.
#[derive(Debug, Clone, Default)]
pub struct Line {
    pub text: String,
    pub confidence: f64,
    pub char_conf: Vec<f64>,
    /// its corners in the picture
    pub poly: Vec<P64>,
    pub bbox: [i64; 4],
    /// degrees it was turned to be read
    pub turn: i64,
    /// the text without what are probably stray marks, how surely that was
    /// read, and the surest letter left off
    pub core: Option<String>,
    pub core_confidence: f64,
    pub core_cut: f64,
}

struct Nets {
    det: Arc<Model>,
    rec: Arc<Model>,
    chars: Vec<String>,
}
#[derive(Default)]
struct State {
    nets: Option<Arc<Nets>>,
    gpu: bool,
    error: Option<String>,
}
static STATE: Mutex<State> = Mutex::new(State { nets: None, gpu: false, error: None });
fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn folder() -> PathBuf {
    std::env::var_os("VS_OCR_MODELS").map_or_else(|| paths::model("ocr"), PathBuf::from)
}
/// The best model there; on the processor alone, the smallest.
fn first(names: [&str; 4]) -> Option<PathBuf> {
    let mut names = names;
    if infer::cpu_only() {
        names.reverse();
    }
    names.iter().map(|n| folder().join(n)).find(|p| p.exists())
}
pub fn available() -> bool {
    first(DET).is_some() && first(REC).is_some()
}
fn open(gpu: bool) -> PyResult<Nets> {
    let missing = || PyErr::new("RuntimeError", "no text reader installed - put the OCR models in models/ocr");
    let (det, rec) = (first(DET).ok_or_else(missing)?, first(REC).ok_or_else(missing)?);
    let list = [rec.with_extension("txt"), folder().join("rec_dict.txt")].into_iter().find(|p| p.exists()).ok_or_else(|| {
        PyErr::new("FileNotFoundError", format!("no character dictionary beside {}", rec.file_name().unwrap_or_default().to_string_lossy()))
    })?;
    let list = std::fs::read_to_string(&list).map_err(|e| PyErr::new("OSError", e.to_string()))?;
    let mut lines: Vec<&str> = list.split('\n').map(|l| l.trim_end_matches('\r')).collect();
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    let chars = ["blank"].into_iter().chain(lines).chain([" "]).map(String::from).collect();
    Ok(Nets { det: infer::load(&det, gpu)?, rec: infer::load(&rec, gpu)?, chars })
}
/// Loaded once. A graphics card that will not start the models is tried once
/// and the processor used from then on.
fn nets() -> PyResult<Arc<Nets>> {
    let mut s = state();
    if let Some(n) = &s.nets {
        return Ok(n.clone());
    }
    let gpu = infer::best_gpu();
    let tried = open(gpu).and_then(|n| {
        let mut img = Mat::full(64, 256, [255; 3]);
        ops::put_text(&mut img, "AB12", [20, 46], 1.2, [0.0; 3], 2)?;
        recognise(&n, &[img])?;
        Ok(n)
    });
    let n = match tried {
        Ok(n) => {
            s.gpu = gpu;
            n
        }
        Err(e) if gpu => {
            s.error = Some(format!("GPU: {e}"));
            s.gpu = false;
            open(false)?
        }
        Err(e) => return Err(e),
    };
    let n = Arc::new(n);
    s.nets = Some(n.clone());
    Ok(n)
}
/// Starts the reader; what it runs on, and what went wrong on the way.
pub fn status() -> (Option<&'static str>, Option<String>) {
    let r = nets();
    let s = state();
    match r {
        Ok(_) => (Some(if s.gpu { "GPU" } else { "CPU" }), s.error.clone()),
        Err(e) => (None, Some(e.to_string())),
    }
}
/// The network files it reads with.
pub fn models() -> Vec<String> {
    [first(DET), first(REC)].iter().flatten().filter_map(|p| Some(p.file_name()?.to_string_lossy().into_owned())).collect()
}
/// The reader runs on the processor, where checks can overlap.
pub fn on_cpu() -> bool {
    let s = state();
    if s.nets.is_some() { !s.gpu } else { drop(s); !infer::best_gpu() }
}
pub fn engine_name() -> String {
    format!("pp-ocr ({})", if state().gpu { "gpu" } else { "cpu" })
}

// ---------------------------------------------------------------- where
/// A line's place. `wide`: worked out in 64 bits (a tile's own place added).
#[derive(Clone, Copy, Debug)]
pub struct Quad {
    p: [P64; 4],
    wide: bool,
}
impl Quad {
    fn narrow(p: [Pt; 4]) -> Quad {
        Quad { p: p.map(|q| q.map(f64::from)), wide: false }
    }
    fn side(&self, a: usize, b: usize) -> f64 {
        let (p, q) = (self.p[a], self.p[b]);
        if self.wide {
            np::norm(&[p[0] - q[0], p[1] - q[1]])
        } else {
            np::norm(&[p[0] as f32 - q[0] as f32, p[1] as f32 - q[1] as f32]) as f64
        }
    }
    fn short(&self) -> f64 {
        self.side(0, 3).min(self.side(0, 1))
    }
    fn f32s(&self) -> [Pt; 4] {
        self.p.map(|q| [q[0] as f32, q[1] as f32])
    }
    /// left, top, right, bottom
    fn rect(&self) -> [f64; 4] {
        let f = |k: usize, g: fn(f64, f64) -> f64| self.p.iter().map(|q| q[k]).reduce(g).unwrap_or(0.0);
        [f(0, f64::min), f(1, f64::min), f(0, f64::max), f(1, f64::max)]
    }
    fn mean(&self, k: usize) -> f64 {
        if self.wide {
            np::mean(&self.p.map(|q| q[k]))
        } else {
            np::mean(&self.p.map(|q| q[k] as f32)) as f64
        }
    }
}
type Found = Vec<(Quad, f64)>;

/// Padded to a multiple of 32 with the picture's own edge: a black margin is
/// a hard edge the network reports as print.
fn find_blob(img: &Mat) -> PyResult<([usize; 4], Vec<f32>)> {
    let (h, w) = (img.rows(), img.cols());
    let (hh, ww) = (h.div_ceil(32) * 32, w.div_ceil(32) * 32);
    let img = if (hh, ww) != (h, w) {
        ops::border(img, [0, (hh - h) as i32, 0, (ww - w) as i32], ops::BORDER_REPLICATE, 0.0)?
    } else {
        img.clone()
    };
    Ok(([1, 3, hh, ww], planes(&img, ww, |v, c| (v - MEAN[c]) / STD[c])))
}
/// A colour picture as three planes, each `width` wide, of worked-out values.
pub fn planes(img: &Mat, width: usize, f: impl Fn(f32, usize) -> f32) -> Vec<f32> {
    let (h, w) = (img.rows(), img.cols());
    let mut out = vec![0f32; 3 * h * width];
    for c in 0..3 {
        // each of the 256 levels once
        let of: Vec<f32> = (0..256).map(|v| f(v as f32, c)).collect();
        for y in 0..h {
            let row = &mut out[(c * h + y) * width..][..w];
            row.iter_mut().zip(img.row::<u8>(y).chunks_exact(3)).for_each(|(o, p)| *o = of[p[c] as usize]);
        }
    }
    out
}
/// Corners as top-left, top-right, bottom-right, bottom-left.
fn order(p: [Pt; 4]) -> [Pt; 4] {
    let mut p = p;
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    p[..2].sort_by(|a, b| a[1].total_cmp(&b[1]));
    p[2..].sort_by(|a, b| a[1].total_cmp(&b[1]));
    [p[0], p[2], p[3], p[1]]
}
/// Turned boxes from the network's map, which marks the shrunken core of each
/// line: each is grown back out.
fn boxes_from(prob: &Mat) -> PyResult<Vec<([Pt; 4], f64)>> {
    let mask = prob.map::<f32, u8>(|v| (v > 0.2) as u8);
    let mut out = vec![];
    for c in ops::contours_with(&mask, 1, 2)?.iter().take(3000) {
        let r = ops::min_area_rect(c)?;
        let [rw, rh] = [r[2] as f64, r[3] as f64];
        if rw.min(rh) < 2.0 {
            continue;
        }
        let [x, y, w, h] = ops::bounding_rect(c)?;
        let mut sub = Mat::zeros::<u8>(h as usize, w as usize, 1);
        ops::fill_poly(&mut sub, &c.iter().map(|q| [q[0] - x, q[1] - y]).collect::<Vec<_>>(), [1.0; 3])?;
        let score = ops::mean_masked(&prob.roi(x as usize, y as usize, w as usize, h as usize), &sub)?;
        if score < 0.45 {
            continue;
        }
        let grow = (rw * rh) * 1.5 / (2.0 * (rw + rh)).max(1e-6);
        let (w2, h2) = (rw + 2.0 * grow, rh + 2.0 * grow);
        if w2.min(h2) < 4.0 {
            continue;
        }
        out.push((order(ops::box_points(&[r[0], r[1], w2 as f32, h2 as f32, r[4]])?), score));
    }
    Ok(out)
}
fn detect_one(n: &Nets, img: &Mat, scale: f64) -> PyResult<Vec<([Pt; 4], f64)>> {
    let work = if scale == 1.0 { img.clone() } else {
        ops::rescale(img, scale, if scale > 1.0 { ops::CUBIC } else { ops::AREA })?
    };
    let (shape, x) = find_blob(&work)?;
    let out = n.det.run(shape, &x)?;
    let out = out.first().filter(|o| o.data.len() == shape[2] * shape[3])
        .ok_or_else(|| PyErr::value("the text detector's answer has another size than its picture"))?;
    let prob = Mat::from_slice(shape[2], shape[3], 1, &out.data).roi(0, 0, work.cols(), work.rows());
    // a plain copy: filled shapes and means read whole rows of it
    Ok(boxes_from(&prob.deep())?.into_iter().map(|(b, s)| (b.map(|p| p.map(|v| v / scale as f32)), s)).collect())
}

fn tiles(h: usize, w: usize) -> Vec<[usize; 4]> {
    let starts = |n: usize| -> Vec<usize> {
        if n <= TILE {
            return vec![0];
        }
        let mut s: Vec<usize> = (0..n - TILE).step_by(TILE - OVERLAP).chain([n - TILE]).collect();
        s.dedup();
        s
    };
    let xs = starts(w);
    starts(h).into_iter().flat_map(|y| xs.iter().map(move |x| [*x, y, TILE.min(w), TILE.min(h)])).collect()
}
/// Boxes from neighbouring tiles that are one line of print: seen twice in
/// the overlap, or cut by the seam. Two lines that merely touch stay two.
fn merge_across(items: Vec<(Quad, f64, usize)>) -> PyResult<Found> {
    let n = items.len();
    if n < 2 {
        return Ok(items.into_iter().map(|(b, s, _)| (b, s)).collect());
    }
    let rects: Vec<[f32; 4]> = items.iter().map(|i| i.0.rect().map(|v| v as f32)).collect();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let by_x = np::argsort(&rects.iter().map(|r| r[0]).collect::<Vec<_>>());
    for (pos, &i) in by_x.iter().enumerate() {
        let a = rects[i];
        let (aw, ah) = (a[2] - a[0], a[3] - a[1]);
        for &k in &by_x[pos + 1..] {
            let b = rects[k];
            if b[0] > a[2] {
                break;
            }
            if items[i].2 == items[k].2 {
                continue;
            }
            let (iw, ih) = (a[2].min(b[2]) - a[0].max(b[0]), a[3].min(b[3]) - a[1].max(b[1]));
            if iw <= 0.0 || ih <= 0.0 {
                continue;
            }
            let (bw, bh) = (b[2] - b[0], b[3] - b[1]);
            if iw * ih < 0.5 * (aw * ah).min(bw * bh) {
                // along one line: the same way, as thick, and side by side
                if (aw >= ah) != (bw >= bh) {
                    continue;
                }
                let (ta, tb, across) = if aw >= ah { (ah, bh, ih) } else { (aw, bw, iw) };
                if ta.max(tb) > 1.4 * ta.min(tb) || across < 0.7 * ta.min(tb) {
                    continue;
                }
            }
            let (ri, rk) = (find(&mut parent, i), find(&mut parent, k));
            if ri != rk {
                parent[rk] = ri;
            }
        }
    }
    let mut groups: Vec<(usize, Vec<usize>)> = vec![];
    for i in 0..n {
        let r = find(&mut parent, i);
        match groups.iter_mut().find(|g| g.0 == r) {
            Some(g) => g.1.push(i),
            None => groups.push((r, vec![i])),
        }
    }
    groups.into_iter().map(|(_, m)| {
        if let [one] = m[..] {
            return Ok((items[one].0, items[one].1));
        }
        let pts: Vec<Pt> = m.iter().flat_map(|i| items[*i].0.f32s()).collect();
        let b = order(ops::box_points(&ops::min_area_rect_f(&pts)?)?);
        Ok((Quad::narrow(b), m.iter().map(|i| items[*i].1).fold(f64::MIN, f64::max)))
    }).collect()
}

/// Every line's place. `detail`: "auto" enlarges small regions and tiles
/// large ones; "fine" tiles at twice the size, for print under about 10
/// pixels; "fast" is one pass whatever the size.
fn detect(n: &Nets, img: &Mat, detail: &str) -> PyResult<Found> {
    let narrow = |v: Vec<([Pt; 4], f64)>| -> Found { v.into_iter().map(|(b, s)| (Quad::narrow(b), s)).collect() };
    let (h, w) = (img.rows(), img.cols());
    let long = h.max(w);
    if detail == "fast" || (detail != "fine" && long <= TILE) {
        let scale = if long < 960 && detail != "fast" {
            (960.0 / long as f64).min(3.0)
        } else if long > 1600 {
            1600.0 / long as f64
        } else {
            1.0
        };
        return Ok(narrow(detect_one(n, img, scale)?));
    }
    let up = if detail == "fine" { 2.0 } else { 1.0 };
    let work = if up == 1.0 { img.clone() } else { ops::rescale(img, up, ops::CUBIC)? };
    let mut found = vec![];
    for (ti, [x, y, tw, th]) in tiles(work.rows(), work.cols()).into_iter().enumerate() {
        for (b, s) in detect_one(n, &work.roi(x, y, tw, th), 1.0)? {
            let p = b.map(|q| [(q[0] as f64 + x as f64) / up, (q[1] as f64 + y as f64) / up]);
            found.push((Quad { p, wide: true }, s, ti));
        }
    }
    let mut fine = merge_across(found)?;
    // Lettering taller than the overlap is cut up by the tiling; a coarse
    // pass sees it whole, and replaces only pieces of its own size.
    let coarse = (TILE as f64 / long as f64).min(1.0);
    for (bb, bs) in narrow(detect_one(n, img, coarse)?) {
        if bb.short() <= 0.5 * OVERLAP as f64 {
            continue;
        }
        let edge = bb.f32s();
        let inside: Vec<bool> = fine.iter().map(|(b, _)| ops::in_polygon(&edge, b.mean(0) as f32, b.mean(1) as f32))
            .collect::<Result<_, _>>()?;
        if fine.iter().zip(&inside).any(|((b, _), i)| *i && b.short() < 0.4 * bb.short()) {
            continue;
        }
        let mut i = inside.iter();
        fine.retain(|_| !i.next().is_some_and(|i| *i));
        fine.push((bb, bs));
    }
    Ok(fine)
}

// ---------------------------------------------------------------- reading
fn crop_line(img: &Mat, b: &Quad) -> PyResult<Mat> {
    let w = ri(b.side(0, 1).max(b.side(3, 2))).max(2);
    let h = ri(b.side(0, 3).max(b.side(1, 2))).max(2);
    let (r, d) = (w as f32, h as f32);
    let m = ops::perspective_from(&b.f32s(), &[[0.0, 0.0], [r, 0.0], [r, d], [0.0, d]])?;
    Ok(ops::warp_perspective(img, &m, w as i32, h as i32, ops::CUBIC, ops::BORDER_REPLICATE)?)
}
struct Read {
    text: String,
    conf: f64,
    each: Vec<f64>,
}
/// Each line's text in the order given. Lines go in batches of like shape.
fn recognise(n: &Nets, crops: &[Mat]) -> PyResult<Vec<Read>> {
    let ratio = |i: usize| crops[i].cols() as f64 / crops[i].rows() as f64;
    let mut by: Vec<usize> = (0..crops.len()).collect();
    by.sort_by(|a, b| ratio(*a).total_cmp(&ratio(*b)));
    let mut out: Vec<Option<Read>> = crops.iter().map(|_| None).collect();
    for part in by.chunks(REC_BATCH) {
        let widest = part.iter().map(|i| ratio(*i)).fold(0.0, f64::max);
        let width = ((REC_H as f64 * widest / 160.0).ceil() * 160.0).max(160.0).min(REC_MAX_W) as usize;
        let mut x = Vec::with_capacity(part.len() * 3 * REC_H * width);
        for &i in part {
            let c = &crops[i];
            let nw = ((REC_H as f64 * c.cols() as f64 / c.rows() as f64).ceil() as usize).min(width).max(8);
            let small = ops::resize(c, nw as i32, REC_H as i32, ops::LINEAR)?;
            x.extend(planes(&small, width, |v, _| (v / 255.0 - 0.5) / 0.5));
        }
        let ans = n.rec.run([part.len(), 3, REC_H, width], &x)?;
        let ans = ans.first().filter(|a| a.shape.len() == 3 && a.shape[0] == part.len())
            .ok_or_else(|| PyErr::value("the text recogniser's answer has another layout than expected"))?;
        let (steps, kinds) = (ans.shape[1], ans.shape[2]);
        for (j, &i) in part.iter().enumerate() {
            out[i] = Some(decode(&ans.data[j * steps * kinds..][..steps * kinds], kinds, &n.chars));
        }
    }
    Ok(out.into_iter().flatten().collect())
}
fn decode(probs: &[f32], kinds: usize, chars: &[String]) -> Read {
    let (mut text, mut each, mut prev) = (String::new(), vec![], 0);
    for row in probs.chunks_exact(kinds) {
        let i = np::argmax(row);
        if i != 0 && i != prev && i < chars.len() {
            text.push_str(&chars[i]);
            each.push(row[i] as f64);
        }
        prev = i;
    }
    Read { text, conf: if each.is_empty() { 0.0 } else { np::mean(&each) }, each }
}
/// How good a reading is: its confidence, and that it is letters and digits.
/// Upside-down print often reads as confident punctuation.
fn score(text: &str, conf: f64) -> f64 {
    let n = text.chars().count();
    if n == 0 {
        return 0.0;
    }
    let good = text.chars().filter(|c| c.is_alphanumeric()).count() as f64 / n as f64;
    conf * (0.5 + 0.5 * good)
}
/// The ways up a line could be, in quarter turns anticlockwise.
fn turns_for(c: &Mat) -> &'static [i32] {
    let (h, w) = (c.rows() as f64, c.cols() as f64);
    if w >= 1.5 * h {
        &[0, 2]
    } else if h >= 1.5 * w {
        &[1, 3]
    } else {
        &[0, 2, 1, 3]
    }
}
struct Way {
    turn: i32,
    text: String,
    conf: f64,
    score: f64,
    each: Vec<f64>,
}
/// The first of the best.
fn best<T>(v: &[T], f: impl Fn(&T) -> f64) -> Option<&T> {
    v.iter().reduce(|a, b| if f(b) > f(a) { b } else { a })
}
/// Reads each box every way up it could be and keeps the best. Where two
/// readings of a line are close, the way up of the rest of the print decides.
fn read_lines(n: &Nets, img: &Mat, boxes: &Found) -> PyResult<Vec<Line>> {
    let (mut jobs, mut owner) = (vec![], vec![]);
    for (i, (b, _)) in boxes.iter().enumerate() {
        let c = crop_line(img, b)?;
        for &k in turns_for(&c) {
            jobs.push(ops::rot90(&c, k)?);
            owner.push((i, k));
        }
    }
    let mut ways: Vec<Vec<Way>> = boxes.iter().map(|_| vec![]).collect();
    for ((i, turn), q) in owner.into_iter().zip(recognise(n, &jobs)?) {
        let t = strip(&q.text).to_string();
        let lead = q.text.chars().take_while(|c| is_space(*c)).count();
        let each = q.each.into_iter().skip(lead).take(t.chars().count()).collect();
        ways[i].push(Way { turn, conf: q.conf, score: score(&t, q.conf), text: t, each });
    }
    let mut votes: Vec<(i32, f64)> = vec![];
    for w in &ways {
        let mut r: Vec<&Way> = w.iter().collect();
        r.sort_by(|a, b| b.score.total_cmp(&a.score));
        let len = r.first().map_or(0, |w| w.text.chars().count());
        if r.len() < 2 || len < 3 {
            continue;
        }
        let margin = r[0].score - r[1].score;
        if margin >= 0.15 {
            let v = margin * len.min(12) as f64;
            match votes.iter_mut().find(|v| v.0 == r[0].turn) {
                Some(q) => q.1 += v,
                None => votes.push((r[0].turn, v)),
            }
        }
    }
    let common = best(&votes, |v| v.1).map(|v| v.0);
    let mut out = vec![];
    for ((b, _), w) in boxes.iter().zip(&ways) {
        let Some(mut top) = best(w, |w| w.score) else { continue };
        if let Some(same) = common.filter(|c| *c != top.turn).and_then(|c| w.iter().find(|w| w.turn == c)) {
            if !same.text.is_empty() && same.score >= top.score - 0.15 {
                top = same;
            }
        }
        if top.text.is_empty() || looks_like_a_pattern(&top.text) {
            continue;
        }
        let [x0, y0, x1, y1] = b.rect();
        out.push(Line {
            text: top.text.clone(), confidence: rf(top.conf, 4), char_conf: top.each.iter().map(|v| rf(*v, 4)).collect(),
            poly: b.p.to_vec(), bbox: [x0 as i64, y0 as i64, ri(x1 - x0), ri(y1 - y0)], turn: top.turn as i64 * 90,
            ..Default::default()
        });
    }
    Ok(out)
}
/// What a row of connector pins or a heat sink's fins reads as: one letter
/// making up most of a long line.
pub fn looks_like_a_pattern(text: &str) -> bool {
    let t: Vec<char> = text.chars().filter(|c| !is_space(*c)).collect();
    if t.len() < 7 {
        return false;
    }
    let count = |c: char| t.iter().filter(|x| **x == c).count();
    t.iter().any(|c| c.is_alphabetic() && count(*c) as f64 >= 0.6 * t.len() as f64)
}

// ---------------------------------------------------------------- results that repeat
/// An end letter read less surely than this, beside print read surely, is
/// probably a stray mark.
const TRIM_BELOW: f64 = 0.85;
const TRIM_CORE_ABOVE: f64 = 0.95;
const TRIM_MAX: usize = 2;

/// The line without the letters that are probably stray marks: the text, how
/// surely it was read, and the surest letter taken off. A second reading,
/// never a replacement: a faint real letter is unsure too.
pub fn core_reading(l: &Line) -> Option<(String, f64, f64)> {
    let text: Vec<char> = l.text.chars().collect();
    if l.char_conf.len() != text.len() || text.len() < 3 {
        return None;
    }
    let keep: Vec<(char, f64)> = text.iter().copied().zip(l.char_conf.iter().copied())
        .filter(|(c, v)| c.is_alphanumeric() || *c == ' ' || *v >= TRIM_BELOW).collect();
    let stray = |q: (char, f64)| q.1 < TRIM_BELOW || q.0 == ' ';
    let (mut lo, mut hi, mut n) = (0, keep.len(), 0);
    while n < TRIM_MAX && hi - lo > 2 && stray(keep[lo]) {
        n += (keep[lo].0 != ' ') as usize;
        lo += 1;
    }
    n = 0;
    while n < TRIM_MAX && hi - lo > 2 && stray(keep[hi - 1]) {
        n += (keep[hi - 1].0 != ' ') as usize;
        hi -= 1;
    }
    let sure: Vec<f64> = keep[lo..hi].iter().filter(|q| q.0 != ' ').map(|q| q.1).collect();
    let out: String = keep[lo..hi].iter().map(|q| q.0).collect();
    let out = strip(&out);
    if sure.is_empty() || sure.iter().any(|v| *v < TRIM_CORE_ABOVE) || out == strip(&l.text) {
        return None;
    }
    let cut = keep[..lo].iter().chain(&keep[hi..]).filter(|q| q.0.is_alphanumeric()).map(|q| q.1).fold(0.0, f64::max);
    Some((out.into(), rf(np::mean(&sure), 4), rf(cut, 4)))
}
/// Lines without stray marks: one or two letters under half the height of the
/// main print -- the surest line of three or more -- are dropped.
pub fn clean_lines(lines: Vec<Line>) -> Vec<Line> {
    let lines: Vec<Line> = lines.into_iter().map(|mut l| {
        if let Some((t, c, cut)) = core_reading(&l) {
            (l.core, l.core_confidence, l.core_cut) = (Some(t), c, cut);
        }
        l
    }).collect();
    let long = |l: &Line| l.text.chars().filter(|c| *c != ' ').count();
    let thick = |l: &Line| l.bbox[2].min(l.bbox[3]) as f64;
    let main: Vec<usize> = (0..lines.len()).filter(|i| long(&lines[*i]) >= 3).collect();
    let Some(&at) = best(&main, |i| lines[*i].confidence) else { return lines };
    let tall = thick(&lines[at]);
    let keep: Vec<bool> = lines.iter().enumerate().map(|(i, l)| i == at || long(l) > 2 || thick(l) >= 0.5 * tall).collect();
    lines.into_iter().zip(keep).filter(|k| k.1).map(|k| k.0).collect()
}
/// Top to bottom, then left to right, lines on one row together.
fn reading_order(mut lines: Vec<Line>) -> Vec<Line> {
    let mut hs: Vec<i64> = lines.iter().map(|l| l.bbox[2].min(l.bbox[3])).collect();
    hs.sort_unstable();
    let Some(mid) = hs.get(hs.len() / 2) else { return lines };
    let row = (0.7 * *mid as f64).max(6.0);
    lines.sort_by_key(|l| (((l.bbox[1] as f64 + l.bbox[3] as f64 / 2.0) / row).floor() as i64, l.bbox[0]));
    lines
}

fn colour(m: &Mat) -> PyResult<Mat> {
    Ok(match m.channels() {
        1 => ops::cvt(m, ops::GRAY2BGR)?,
        4 => ops::cvt(m, ops::BGRA2BGR)?,
        _ => m.clone(),
    })
}
/// Every line of text in the picture, in reading order. `rescue`: look again
/// at a smoothed picture when nothing was read.
pub fn read(img: &Mat, detail: &str, rescue: bool) -> PyResult<Vec<Line>> {
    if img.is_empty() {
        return Ok(vec![]);
    }
    let img = colour(img)?;
    let n = nets()?;
    let (h, w) = (img.rows(), img.cols());
    let mut boxes = detect(&n, &img, detail)?;
    if detail == "auto" && !boxes.is_empty() && h * w <= 8_000_000 {
        // small print comes back in pieces: look again at twice the size
        let mut short: Vec<f64> = boxes.iter().map(|b| b.0.short()).collect();
        short.sort_by(f64::total_cmp);
        if short[short.len() / 2] < 26.0 && h.max(w) > 480 {
            let closer = detect(&n, &img, "fine")?;
            if closer.len() >= boxes.len() {
                boxes = closer;
            }
        }
    }
    let mut lines = read_lines(&n, &img, &boxes)?;
    if rescue && !lines.iter().any(|l| l.confidence >= 0.5) && h * w <= 4_000_000 {
        let again = rescued(&n, &img)?;
        if !again.is_empty() {
            lines = again;
        }
    }
    Ok(reading_order(lines))
}
fn stretch(img: &Mat) -> Mat {
    let g: Vec<f32> = img.to_f32().to_vec();
    let (lo, hi) = (np::percentile_f32(&g, 1.0), np::percentile_f32(&g, 99.0));
    let span = (hi - lo).max(1.0);
    img.map::<u8, u8>(|v| ((v as f32 - lo) * 255.0 / span).clamp(0.0, 255.0) as u8)
}
fn contrast(img: &Mat) -> PyResult<Mat> {
    let mut lab = ops::cvt(img, ops::BGR2LAB)?;
    let l = ops::clahe(&lab.plane(0), 3.0)?;
    for y in 0..lab.rows() {
        lab.row_mut::<u8>(y).chunks_exact_mut(3).zip(l.row::<u8>(y)).for_each(|(p, v)| p[0] = *v);
    }
    Ok(ops::cvt(&lab, ops::LAB2BGR)?)
}
/// Faint print under grain: smoothing the grain away or raising the contrast
/// brings it back. The best of three attempts.
fn rescued(n: &Nets, img: &Mat) -> PyResult<Vec<Line>> {
    let made = |k: usize| -> PyResult<(f64, Mat)> {
        Ok(match k {
            0 => (1.0, ops::gaussian_sigma(img, 1.2)?),
            1 => (1.0, contrast(&ops::gaussian_sigma(img, 1.5)?)?),
            _ => (2.0, stretch(&ops::gaussian_sigma(&ops::rescale(img, 2.0, ops::CUBIC)?, 2.5)?)),
        })
    };
    let (mut out, mut top) = (vec![], 0.0);
    for k in 0..3 {
        let tried = made(k).and_then(|(s, v)| Ok((s, read_lines(n, &v, &detect(n, &v, "auto")?)?)));
        let (scale, mut lines) = match tried {
            Ok(q) => q,
            Err(e) if e.ty == "error" => continue, // OpenCV could not
            Err(e) => return Err(e),
        };
        lines.retain(|l| l.confidence >= 0.5);
        let sum: f64 = lines.iter().map(|l| l.confidence * l.text.chars().count().min(20) as f64).sum();
        if sum > top {
            for l in &mut lines {
                l.poly.iter_mut().for_each(|p| *p = p.map(|v| v / scale));
                l.bbox = l.bbox.map(|v| (v as f64 / scale) as i64);
            }
            (out, top) = (lines, sum);
        }
    }
    Ok(out)
}
/// The whole picture as one line, for a box drawn tightly round a marking.
pub fn read_single_line(img: &Mat) -> PyResult<Option<Line>> {
    if !available() || img.is_empty() {
        return Ok(None);
    }
    let img = colour(img)?;
    let (w, h) = (img.cols() as f32, img.rows() as f32);
    let b = Quad::narrow([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]);
    Ok(read_lines(&*nets()?, &img, &vec![(b, 0.0)])?.into_iter().next())
}
/// The lines found, read again as one: a short marking can be cut in two and
/// each piece then read wrong. `pad` makes the box longer at each end by this
/// much of its height.
pub fn read_merged(img: &Mat, lines: &[Line], pad: f64) -> PyResult<Option<Line>> {
    let pts: Vec<Pt> = lines.iter().flat_map(|l| l.poly.iter().map(|p| [p[0] as f32, p[1] as f32])).collect();
    if !available() || img.is_empty() || pts.len() < 4 {
        return Ok(None);
    }
    let img = colour(img)?;
    let r = ops::min_area_rect_f(&pts)?;
    let (mut w, mut h) = (r[2] as f64, r[3] as f64);
    if pad > 0.0 {
        // along the way the text runs, from the way up it was read: a box cut
        // short round a sideways marking is square
        let up = lines.iter().filter(|l| l.turn % 180 == 90).count();
        let sideways = up as f64 > lines.len() as f64 / 2.0;
        let c = (r[4] as f64).to_radians().cos().abs();
        const DIAGONAL: f64 = 0.707_1; // the Python app's own number, not the exact root
        let w_along = if sideways { c < DIAGONAL } else { c >= DIAGONAL };
        let tall = if w_along { h } else { w };
        let (along, across) = (2.0 * pad * tall, 0.4 * pad * tall);
        (w, h) = if w_along { (w + along, h + across) } else { (w + across, h + along) };
    }
    let (iw, ih) = ((img.cols() - 1) as f32, (img.rows() - 1) as f32);
    let b = ops::box_points(&[r[0], r[1], w as f32, h as f32, r[4]])?;
    let b = order(b.map(|p| [p[0].clamp(0.0, iw), p[1].clamp(0.0, ih)]));
    Ok(read_lines(&*nets()?, &img, &vec![(Quad::narrow(b), 0.0)])?.into_iter().next())
}
