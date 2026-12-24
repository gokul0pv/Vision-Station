//! The part-finding network: raw boxes, from tiles at several sizes.
use super::{Found, Progress, Raw, Rect};
use crate::infer::{self, Model};
use crate::paths;
use crate::py::ri;
use crate::reader::planes;
use crate::PyResult;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use vs_cv::ops::{self, AREA, BGR2RGB, CUBIC, LINEAR};
use vs_cv::Mat;

/// The input side of a network that takes any size.
const SIDE: usize = 1280;
/// shared between neighbouring tiles, at that size
const OVERLAP: usize = 256;
/// Enlarged for small parts, as it is, reduced for big ones: the network
/// learned parts at about half their size. A board's own model is cut at the
/// first three.
const ZOOMS: [f64; 4] = [2.0, 1.0, 0.6, 0.4];
/// Boxes up to this share of the input are kept. Bigger ones are mostly the
/// whole tile called "an object"; a part that big is seen by the next pass.
const MAX_SIDE: f64 = 0.45;

fn general() -> PathBuf {
    paths::model("parts/parts_general.onnx")
}
/// Taught on the line's own board; used only when `VS_PART_MODEL` names it.
fn trained() -> PathBuf {
    paths::model("parts/parts_trained.onnx")
}
fn chosen() -> PathBuf {
    std::env::var_os("VS_PART_MODEL").filter(|v| !v.is_empty()).map_or_else(general, PathBuf::from)
}
fn same(a: &Path, b: &Path) -> bool {
    std::path::absolute(a).ok() == std::path::absolute(b).ok()
}
pub fn available() -> bool {
    chosen().exists()
}
/// The model's file name, for the window to say what is missing.
pub fn model_file() -> String {
    chosen().file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}
/// Which model it is, for the window to say.
pub fn model_name() -> &'static str {
    if same(&chosen(), &trained()) { "trained for this board" } else { "general" }
}

pub struct Net {
    model: Arc<Model>,
    size: usize,
    /// gives each part its own angle
    pub turned: bool,
    pub trained: bool,
}
/// On the graphics card whenever there is one, unless the processor was
/// chosen by hand: this is one big search.
pub fn net() -> PyResult<Net> {
    let auto = std::env::var_os("VS_DEVICE_AUTO").is_some_and(|v| !v.is_empty());
    let gpu = !infer::gpu_providers().is_empty() && (auto || !infer::cpu_only());
    let path = chosen();
    let model = infer::load(&path, gpu).or_else(|e| if gpu { infer::load(&path, false) } else { Err(e) })?;
    let turned = model.meta.get("task").is_some_and(|t| t.trim().eq_ignore_ascii_case("obb"));
    let size = Some(model.side(2, SIDE)).filter(|n| *n >= 32).unwrap_or(SIDE);
    Ok(Net { size, turned, trained: same(&path, &trained()), model })
}
pub fn device_name() -> &'static str {
    match net() {
        Ok(n) if n.model.gpu => "GPU",
        Ok(_) => "CPU",
        Err(_) => "unavailable",
    }
}

/// A box as the network gives it: corners, or centre, size and angle.
pub trait Shape: Copy {
    fn read(out: &[f32], n: usize, k: usize, s: f32) -> Self;
    fn shrunk(self, z: f32) -> Self;
    fn moved(self, x: f32, y: f32) -> Self;
    /// the upright box round it
    fn round(&self) -> [f32; 4];
    fn within(self, w: f32, h: f32) -> Self;
}
impl Shape for [f32; 4] {
    fn read(out: &[f32], n: usize, k: usize, s: f32) -> Self {
        let [x, y, w, h] = std::array::from_fn(|i| out[i * n + k]);
        [x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0].map(|v| v / s)
    }
    fn shrunk(self, z: f32) -> Self {
        self.map(|v| v / z)
    }
    fn moved(self, x: f32, y: f32) -> Self {
        [self[0] + x, self[1] + y, self[2] + x, self[3] + y]
    }
    fn round(&self) -> [f32; 4] {
        *self
    }
    fn within(self, w: f32, h: f32) -> Self {
        [self[0].clamp(0.0, w), self[1].clamp(0.0, h), self[2].clamp(0.0, w), self[3].clamp(0.0, h)]
    }
}
impl Shape for [f32; 5] {
    fn read(out: &[f32], n: usize, k: usize, s: f32) -> Self {
        let rows = out.len() / n;
        let v = |i: usize| out[i * n + k];
        [v(0) / s, v(1) / s, v(2) / s, v(3) / s, v(rows - 1) * (180.0 / std::f32::consts::PI)]
    }
    fn shrunk(self, z: f32) -> Self {
        [self[0] / z, self[1] / z, self[2] / z, self[3] / z, self[4]]
    }
    fn moved(self, x: f32, y: f32) -> Self {
        [self[0] + x, self[1] + y, self[2], self[3], self[4]]
    }
    fn round(&self) -> [f32; 4] {
        let [x, y, w, h, a] = *self;
        let a = a * (std::f32::consts::PI / 180.0);
        let (c, s) = (a.cos().abs(), a.sin().abs());
        let (hw, hh) = ((w * c + h * s) / 2.0, (w * s + h * c) / 2.0);
        [x - hw, y - hh, x + hw, y + hh]
    }
    fn within(self, _: f32, _: f32) -> Self {
        self
    }
}

pub(super) fn starts(n: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if n <= tile {
        return vec![0];
    }
    let mut v: Vec<usize> = (0..n - tile).step_by(tile - overlap).collect();
    v.push(n - tile);
    v
}

impl Net {
    fn zooms(&self) -> &'static [f64] {
        if self.trained { &ZOOMS[..3] } else { &ZOOMS }
    }
    /// The side of the picture the coarsest tile takes in.
    pub fn widest(&self) -> f64 {
        self.size as f64 / self.zooms().iter().copied().fold(f64::MAX, f64::min)
    }
    fn infer<B: Shape>(&self, img: &Mat, most: f64) -> PyResult<Found<B>> {
        let (size, w, h) = (self.size, img.cols(), img.rows());
        let s = (size as f64 / w as f64).min(size as f64 / h as f64);
        let (nw, nh) = (ri(w as f64 * s).max(1) as i32, ri(h as f64 * s).max(1) as i32);
        let small = if (nw as usize, nh as usize) == (w, h) { img.clone() } else { ops::resize(img, nw, nh, if s < 1.0 { AREA } else { LINEAR })? };
        let (r, b) = (size as i32 - nw, size as i32 - nh);
        let full = if (r, b) == (0, 0) { small } else { ops::border(&small, [0, b, 0, r], ops::BORDER_CONSTANT, 114.0)? };
        let out = self.model.run([1, 3, size, size], &planes(&ops::cvt(&full, BGR2RGB)?, size, |v, _| v / 255.0))?;
        let Some((n, out)) = out.first().and_then(|t| Some((*t.shape.last()?, &t.data[..]))).filter(|o| o.0 > 0) else { return Ok(Found::default()) };
        let rows = out.len() / n;
        // box 4, a score for each kind, and for a turned model the angle
        let scores = if self.turned { 4..rows - 1 } else { 4..5 };
        let (least, most) = (0.02f64 as f32, (most * size as f64) as f32);
        let mut f = Found::default();
        for k in 0..n {
            let v = scores.clone().map(|i| out[i * n + k]).fold(f32::NEG_INFINITY, f32::max);
            if v >= least && out[2 * n + k].max(out[3 * n + k]) <= most {
                f.boxes.push(B::read(out, n, k, s as f32));
                f.scores.push(v);
            }
        }
        Ok(f)
    }
    /// Every box proposed in a colour picture, before any clean-up. Each tile
    /// is shown at exactly its pass's size, also when the picture is smaller
    /// than a tile: a small area fitted to the input lost the parts a coarse
    /// pass is for.
    fn propose<B: Shape>(&self, img: &Mat, conf: f64, progress: Progress) -> PyResult<Found<B>> {
        let (h, w, size) = (img.rows(), img.cols(), self.size);
        let mut tiles = vec![];
        for &z in self.zooms() {
            let src = ri(size as f64 / z) as usize;
            let over = ri((OVERLAP * size) as f64 / SIDE as f64 / z) as usize;
            if z <= 1.0 || h.max(w) as f64 > src as f64 * 0.75 {
                tiles.extend(starts(h, src, over).into_iter().flat_map(|y| starts(w, src, over).into_iter().map(move |x| (x, y, src, z))));
            }
        }
        let big = h.max(w) > size;
        let (passes, conf) = (tiles.len() + usize::from(big), conf as f32);
        let mut all = Found::default();
        for (k, &(x0, y0, src, z)) in tiles.iter().enumerate() {
            let mut tile = img.slice(y0 as i64, (y0 + src) as i64, x0 as i64, (x0 + src) as i64);
            let (th, tw) = (tile.rows(), tile.cols());
            if z != 1.0 {
                let side = |n: usize| ri(n as f64 * z).max(1) as i32;
                tile = ops::resize(&tile, side(tw), side(th), if z > 1.0 { CUBIC } else { AREA })?;
            }
            let f = self.infer::<B>(&tile, MAX_SIDE)?;
            let m = 6.0 / z;
            for (b, s) in f.boxes.into_iter().zip(f.scores) {
                let b = b.shrunk(z as f32);
                let e = b.round();
                // cut by an inner edge of the tile: another pass sees it whole
                let cut = (e[0] < m as f32 && x0 > 0) || (e[1] < m as f32 && y0 > 0)
                    || (e[2] > (tw as f64 - m) as f32 && x0 + tw < w) || (e[3] > (th as f64 - m) as f32 && y0 + th < h);
                if s >= conf && !cut {
                    all.boxes.push(b.moved(x0 as f32, y0 as f32));
                    all.scores.push(s);
                }
            }
            progress(k + 1, passes);
        }
        if big {
            // the coarsest pass: big parts
            let f = self.infer::<B>(img, 0.6)?;
            for (b, s) in f.boxes.into_iter().zip(f.scores).filter(|f| f.1 >= conf) {
                all.boxes.push(b);
                all.scores.push(s);
            }
            progress(passes, passes);
        }
        all.boxes.iter_mut().for_each(|b| *b = b.within(w as f32, h as f32));
        Ok(all)
    }
    /// The boxes of an area, in its own coordinates.
    pub fn raw(&self, img: &Mat, area: Option<Rect>, progress: Progress) -> PyResult<Raw> {
        let (w, h) = (img.cols() as i64, img.rows() as i64);
        let [rx, ry, rw, rh] = area.unwrap_or([0, 0, w, h]);
        if !self.turned && area.is_none() {
            return Ok(Raw::Upright(self.propose(img, 0.05, progress)?));
        }
        if self.trained && !self.turned {
            return self.whole(img, [rx, ry, rw, rh], progress);
        }
        // Seen with the board round it: a thin strip over a row of 16 parts
        // showed 3 of them alone, and all 16 grown to the coarsest tile.
        let m = ri(self.widest());
        let (ew, eh) = (w.min(rw.max(m)), h.min(rh.max(m)));
        let ex = (rx - (ew - rw).div_euclid(2)).max(0).min(w - ew);
        let ey = (ry - (eh - rh).div_euclid(2)).max(0).min(h - eh);
        let seen = img.slice(ey, ey + eh, ex, ex + ew);
        if self.turned {
            let mut f = self.propose::<[f32; 5]>(&seen, 0.05, progress)?;
            f.boxes.iter_mut().for_each(|b| *b = b.moved((ex - rx) as f32, (ey - ry) as f32));
            f.keep(|b, _| b[0] >= 0.0 && b[0] < rw as f32 && b[1] >= 0.0 && b[1] < rh as f32);
            return Ok(Raw::Turned(f));
        }
        let mut f = self.propose::<[f32; 4]>(&seen, 0.05, progress)?;
        f.boxes.iter_mut().for_each(|b| *b = b.moved(ex as f32, ey as f32));
        Ok(Raw::Upright(inside(f, [rx, ry, rw, rh])))
    }
    /// A board's own model learned it in tiles cut at fixed places of the
    /// picture, and finds next to nothing in tiles cut elsewhere: so the whole
    /// picture is searched, and kept for the next area of the same one.
    fn whole(&self, img: &Mat, area: Rect, progress: Progress) -> PyResult<Raw> {
        type Key = (usize, usize, u32);
        static LAST: Mutex<Option<(Key, Found<[f32; 4]>)>> = Mutex::new(None);
        let mut sum = crc32fast::Hasher::new();
        (0..img.rows()).for_each(|y| sum.update(img.row::<u8>(y)));
        let key = (img.rows(), img.cols(), sum.finalize());
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let f = match &*last {
            Some((k, f)) if *k == key => f.clone(),
            _ => {
                let f = self.propose::<[f32; 4]>(img, 0.05, progress)?;
                *last = Some((key, f.clone()));
                f
            }
        };
        Ok(Raw::Upright(inside(f, area)))
    }
}
/// Boxes at least 80 % inside the area, in its coordinates and cut to it.
fn inside(f: Found<[f32; 4]>, area: Rect) -> Found<[f32; 4]> {
    let [x, y, w, h] = area.map(|v| v as f32);
    let mut out = Found::default();
    for (b, s) in f.boxes.into_iter().zip(f.scores) {
        let iw = (b[2].min(x + w) - b[0].max(x)).max(0.0);
        let ih = (b[3].min(y + h) - b[1].max(y)).max(0.0);
        if iw * ih >= 0.8f64 as f32 * super::clean::area(&b) {
            out.boxes.push(b.moved(-x, -y).within(w, h));
            out.scores.push(s);
        }
    }
    out
}
