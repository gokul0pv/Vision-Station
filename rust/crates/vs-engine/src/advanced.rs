//! A job's own network: a detector trained from that job's own checks, that
//! confirms its part-present and text checks on every run.
//!
//! A learned check passes only when its own test passes and the network finds
//! its part or text where Align puts it: a missing part the test let through
//! is caught. The network looks only at the tiles that hold learned checks'
//! regions, each tile once a run. Training is in `training`.
use crate::base::{Ctx, Tool, ToolResult};
use crate::infer;
use crate::py::{self, r, ri, truthy, Dict, Settings};
use crate::{reader, tools, PyErr, PyResult};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use vs_cv::np::{self, Rng};
use vs_cv::ops::{self, Affine, Mat3, AREA, BGR2RGB, BORDER_CONSTANT, BORDER_REPLICATE, GRAY2BGR, LINEAR};
use vs_cv::Mat;

pub const ADV: &str = "advanced";
pub const CLASSES: [&str; 2] = ["part", "text"];
/// The pieces a picture is cut in, in pixels at the job's zoom.
pub const TILE: usize = 1280;
/// The confidence that counts as found.
pub const AI_MIN: f64 = 0.35;
const MIN_THRESHOLD: f64 = 0.15;
/// A part check's match this high is not overruled by the network, nor a text
/// read this surely: taught on one board lying one way, it lost two small
/// parts when the board was put back 12 px further along.
const SURE_PART: f64 = 0.85;
const SURE_TEXT: f64 = 0.80;
/// Smaller than this at the network's scale cannot be learned.
const MIN_SIDE: f64 = 6.0;
/// A region is at most this share of a tile, and over `BIG` has one to itself.
const FIT: f64 = 0.7;
const BIG: f64 = 0.4;
/// How far, as a share of the picture, and how many degrees a board is put
/// from where it was taught.
const SHIFT: f64 = 0.06;
const TURN: f64 = 4.0;

/// What a check of this type looks for, as a number in `CLASSES`.
pub fn kind(ty: &str) -> Option<i64> {
    match ty {
        "presence" => Some(0),
        "ocv" | "ocr" => Some(1),
        _ => None,
    }
}
pub fn folder_of(job: &Path) -> PathBuf {
    job.join(ADV)
}
pub fn model_path(job: &Path) -> PathBuf {
    folder_of(job).join("model.onnx")
}
fn state(spec: &Dict, k: &str) -> bool {
    spec.get("advanced").is_some_and(|a| truthy(a.get(k)))
}
pub fn is_trained(spec: &Dict, job: &Path) -> bool {
    state(spec, "trained") && model_path(job).is_file() && folder_of(job).join("model.json").is_file()
}
/// Asked for when the job was made, and not trained yet.
pub fn is_pending(spec: &Dict, job: &Path) -> bool {
    state(spec, "requested") && !is_trained(spec, job)
}

// ---------------------------------------------------------------- at run time
type Region = [f64; 4];
type Tile = (i64, i64);
/// x1, y1, x2, y2, score, class
type Find = [f32; 6];

/// One run's tiles, each looked at once.
#[derive(Default)]
pub struct Seen {
    plan: Option<HashMap<String, Tile>>,
    tiles: HashMap<(String, Tile), Arc<Vec<Find>>>,
}

#[derive(Debug, Clone)]
pub struct Detector {
    pub path: PathBuf,
    /// the checks it learned, and the class of each
    pub tools: HashMap<String, i64>,
    pub zoom: f64,
    pub size: usize,
    /// a tile's side in the picture
    src: i64,
    min_conf: f64,
    /// each check's own pass mark: half the least the network gave it on the
    /// teaching pictures. A small part's confidence wandered 0.33 to 0.62 on
    /// one unmoved board, and 0.35 for all failed it once in 12.
    pub thresholds: HashMap<String, f64>,
}
impl Detector {
    pub fn new(path: PathBuf, meta: &Value) -> PyResult<Detector> {
        let num = |k: &str, d: f64| meta.get(k).map_or(Ok(d), py::float);
        let each = |k: &str| meta.get(k).and_then(Value::as_object).into_iter().flatten();
        let (zoom, size) = (num("zoom", 1.0)?, meta.get("imgsz").map_or(Ok(TILE as i64), py::int)?);
        Ok(Detector {
            path, zoom, size: size as usize,
            src: ri(size as f64 / zoom),
            min_conf: num("min_conf", AI_MIN)?,
            tools: each("tools").map(|(k, v)| Ok((k.clone(), py::int(v)?))).collect::<PyResult<_>>()?,
            thresholds: each("thresholds").map(|(k, v)| Ok((k.clone(), py::float(v)?))).collect::<PyResult<_>>()?,
        })
    }
    /// The job's network, or None: none trained, or its files gone.
    pub fn load(job: &Path, spec: &Dict) -> PyResult<Option<Detector>> {
        if !is_trained(spec, job) {
            return Ok(None);
        }
        let read = std::fs::read(folder_of(job).join("model.json")).ok();
        let Some(meta) = read.and_then(|t| serde_json::from_slice::<Value>(&t).ok()) else { return Ok(None) };
        Detector::new(model_path(job), &meta).map(Some)
    }
    pub fn threshold(&self, id: &str) -> f64 {
        *self.thresholds.get(id).unwrap_or(&self.min_conf)
    }
    /// Loaded and run once, before the first part: the first run takes seconds.
    pub fn warm(&self) -> PyResult<()> {
        self.look(&Mat::zeros::<u8>(self.src as usize, self.src as usize, 3), (0, 0)).map(|_| ())
    }
    fn tile_for(&self, [x, y, w, h]: Region, img: &Mat) -> Tile {
        let step = (self.src / 4).max(1) as f64;
        let half = self.src as f64 / 2.0;
        let place = |c: f64, size: f64, n: i64| {
            if n <= self.src {
                return 0;
            }
            let t = (ri((c - half) / step) * step as i64).clamp(0, n - self.src);
            if c - size / 2.0 < t as f64 || c + size / 2.0 > (t + self.src) as f64 {
                return ri(c - half).clamp(0, n - self.src); // snapped off it: centred
            }
            t
        };
        (place(x + w / 2.0, w, img.cols() as i64), place(y + h / 2.0, h, img.rows() as i64))
    }
    /// What the network finds in one tile, in the picture's pixels.
    fn look(&self, img: &Mat, (tx, ty): Tile) -> PyResult<Vec<Find>> {
        let src = self.src;
        let mut tile = img.slice(ty, ty + src, tx, tx + src);
        if !tile.is_colour() {
            tile = ops::cvt(&tile, GRAY2BGR)?;
        }
        let (h, w) = (tile.rows() as i64, tile.cols() as i64);
        if h < src || w < src {
            tile = ops::border(&tile, [0, (src - h) as i32, 0, (src - w) as i32], BORDER_CONSTANT, 114.0)?;
        }
        let size = self.size;
        if src as usize != size {
            tile = ops::resize(&tile, size as i32, size as i32, if src as usize > size { AREA } else { LINEAR })?;
        }
        let x = reader::planes(&ops::cvt(&tile, BGR2RGB)?, size, |v, _| v / 255.0);
        let gpu = infer::best_gpu();
        let net = infer::load(&self.path, gpu).or_else(|e| if gpu { infer::load(&self.path, false) } else { Err(e) })?;
        let out = net.run([1, 3, size, size], &x)?;
        let out = out.first().ok_or_else(|| PyErr::value("the network gave no answer"))?;
        let k = (size as f64 / src as f64) as f32;
        let (tx, ty) = (tx as f32, ty as f32);
        let back = |b: [f32; 4]| [b[0] / k + tx, b[1] / k + ty, b[2] / k + tx, b[3] / k + ty];
        let [_, rows, n] = out.shape[..] else { return Err(PyErr::value("the network's answer has another layout than expected")) };
        if n == 6 {
            // it ends in boxes already: corners, score, class, no overlaps
            return Ok(out.data[..rows * 6].chunks_exact(6).filter(|d| d[4] >= 0.05).map(|d| {
                let b = back([d[0], d[1], d[2], d[3]]);
                [b[0], b[1], b[2], b[3], d[4], d[5]]
            }).collect());
        }
        let at = |row: usize, i: usize| out.data[row * n + i];
        let mut found: Vec<(usize, [f32; 4], f32)> = vec![];
        for i in 0..n {
            let scores: Vec<f32> = (4..rows).map(|c| at(c, i)).collect();
            let c = np::argmax(&scores);
            if scores[c] >= 0.05 {
                let (cx, cy, w, h) = (at(0, i), at(1, i), at(2, i), at(3, i));
                found.push((c, back([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]), scores[c]));
            }
        }
        let mut res = vec![];
        for c in 0..rows.saturating_sub(4) {
            let of: Vec<_> = found.iter().filter(|f| f.0 == c).collect();
            let boxes: Vec<[f32; 4]> = of.iter().map(|f| f.1).collect();
            let scores: Vec<f32> = of.iter().map(|f| f.2).collect();
            res.extend(best_of(&boxes, &scores).into_iter().map(|i| {
                let b = boxes[i];
                [b[0], b[1], b[2], b[3], scores[i], c as f32]
            }));
        }
        Ok(res)
    }
    /// The fewest tiles that hold every region whole, from places a quarter
    /// tile apart: 217 checks needed 61 tiles placed one for each, 15 so. From
    /// the top-left region not held yet, in bands half a tile high, the tile
    /// holding it that holds most others.
    fn plan(&self, regions: &[(String, Region)], img: &Mat) -> HashMap<String, Tile> {
        const M: f64 = 16.0;
        let src = self.src;
        let step = (src / 4).max(1);
        let (w, h) = (img.cols() as i64, img.rows() as i64);
        let places = |n: i64| {
            let mut v: Vec<i64> = (0..(n - src).max(1) + step).step_by(step as usize).map(|v| v.min((n - src).max(0))).collect();
            v.dedup();
            v
        };
        let tiles: Vec<Tile> = places(h).iter().flat_map(|ty| places(w).into_iter().map(|tx| (tx, *ty))).collect();
        let (sw, sh) = (src.min(w) as f64, src.min(h) as f64);
        let holds = |t: &Tile, [x, y, w, h]: Region| {
            let (tx, ty) = (t.0 as f64, t.1 as f64);
            x - M >= tx && y - M >= ty && x + w + M <= tx + sw && y + h + M <= ty + sh
        };
        let inside: Vec<Vec<bool>> = tiles.iter().map(|t| regions.iter().map(|q| holds(t, q.1)).collect()).collect();
        let band: Vec<f64> = regions.iter().map(|q| (q.1[1] / (src / 2).max(1) as f64).floor() * 1e6 + q.1[0]).collect();
        let mut left: Vec<bool> = (0..regions.len()).map(|i| inside.iter().any(|t| t[i])).collect();
        let mut out = HashMap::new();
        while left.contains(&true) {
            let first: Vec<f64> = band.iter().zip(&left).map(|(b, l)| if *l { *b } else { f64::INFINITY }).collect();
            let anchor = np::argmin(&first);
            let gain: Vec<i64> = inside.iter().map(|t| {
                if t[anchor] { t.iter().zip(&left).filter(|(i, l)| **i && **l).count() as i64 } else { -1 }
            }).collect();
            let best = np::argmax(&gain);
            for i in 0..left.len() {
                if inside[best][i] && left[i] {
                    out.insert(regions[i].0.clone(), tiles[best]);
                    left[i] = false;
                }
            }
        }
        for (id, q) in regions {
            // too big for any of those: a tile of its own
            out.entry(id.clone()).or_insert_with(|| self.tile_for(*q, img));
        }
        out
    }
    fn contains(&self, (tx, ty): Tile, [x, y, w, h]: Region, img: &Mat) -> bool {
        let (sw, sh) = (self.src.min(img.cols() as i64), self.src.min(img.rows() as i64));
        x >= tx as f64 && y >= ty as f64 && x + w <= (tx + sw) as f64 && y + h <= (ty + sh) as f64
    }
    /// The confidence of the network's best find for a region: one of about
    /// its size, half to twice its area, centred within `pad` of it. 0 when
    /// nothing is there.
    #[allow(clippy::too_many_arguments)]
    pub fn find(&self, img: &Mat, name: &str, q: Region, class: i64, seen: &mut Seen, tile: Option<Tile>, pad: f64) -> PyResult<f64> {
        let tile = tile.filter(|t| self.contains(*t, q, img)).unwrap_or_else(|| self.tile_for(q, img));
        let key = (name.to_string(), tile);
        let finds = match seen.tiles.get(&key) {
            Some(f) => f.clone(),
            None => {
                let f = Arc::new(self.look(img, tile)?);
                seen.tiles.insert(key, f.clone());
                f
            }
        };
        let [x, y, w, h] = q;
        let (cx, cy, area) = ((x + w / 2.0) as f32, (y + h / 2.0) as f32, (w * h).max(1.0) as f32);
        let (tol_x, tol_y) = ((pad + 0.25 * w) as f32, (pad + 0.25 * h) as f32);
        let mut best = 0f32;
        for &[x1, y1, x2, y2, s, c] in finds.iter() {
            if c as i64 != class || s <= best || ((x1 + x2) / 2.0 - cx).abs() > tol_x || ((y1 + y2) / 2.0 - cy).abs() > tol_y {
                continue;
            }
            if (0.5..=2.0).contains(&((x2 - x1) * (y2 - y1) / area)) {
                best = s;
            }
        }
        Ok(best as f64)
    }
}
/// `cv2.dnn.NMSBoxes(boxes, scores, 0.05, 0.5)` on boxes given by corners.
fn best_of(b: &[[f32; 4]], scores: &[f32]) -> Vec<usize> {
    let b: Vec<[f64; 4]> = b.iter().map(|b| [b[0] as f64, b[1] as f64, (b[2] - b[0]) as f64, (b[3] - b[1]) as f64]).collect();
    let mut order: Vec<usize> = (0..b.len()).filter(|i| scores[*i] > 0.05).collect();
    order.sort_by(|i, j| scores[*j].total_cmp(&scores[*i]));
    let mut keep: Vec<usize> = vec![];
    for i in order {
        let over = |j: &usize| {
            let (p, q) = (&b[i], &b[*j]);
            let w = (p[0] + p[2]).min(q[0] + q[2]) - p[0].max(q[0]);
            let h = (p[1] + p[3]).min(q[1] + q[3]) - p[1].max(q[1]);
            let both = if w <= 0.0 || h <= 0.0 { 0.0 } else { w * h };
            let all = p[2] * p[3] + q[2] * q[3];
            let apart = if all <= f64::EPSILON { 0.0 } else { 1.0 - both / (all - both) };
            1.0 - apart as f32
        };
        if keep.iter().all(|j| over(j) <= 0.5) {
            keep.push(i);
        }
    }
    keep
}

/// The box round a check's region in the picture, or None when it has none.
pub fn region_in(t: &Tool, fx: Option<&Mat3>) -> Option<Region> {
    if t.shape == "polygon" && !t.points.is_empty() {
        return t.mapped_roi(fx).ok()?.map(|q| q.map(|v| v as f64));
    }
    let q = t.quad(fx).ok()??;
    let of = |k: usize, g: fn(f32, f32) -> f32| q.iter().map(|p| p[k]).reduce(g).unwrap_or(0.0) as f64;
    let (x, y) = (of(0, f32::min), of(1, f32::min));
    Some([x, y, of(0, f32::max) - x, of(1, f32::max) - y])
}
/// A check's pass mark from the least confidence it had on the teaching
/// pictures.
pub fn own_threshold(least: f64) -> f64 {
    py::rf((0.5 * least).clamp(MIN_THRESHOLD, AI_MIN), 3)
}
/// How far from its region a check's part may be found: a part-present
/// check's own search, a text check's sixth of its size.
pub fn leeway(ty: &str, p: &Dict, q: Region) -> PyResult<f64> {
    if ty == "presence" { p.num("search_pad", 15.0) } else { Ok((0.15 * q[2].max(q[3])).max(8.0)) }
}
/// Every learned check's tile, where the fixture puts it now.
fn plan(det: &Detector, img: &Mat, c: &Ctx, seen: &mut Seen) {
    if seen.plan.is_some() {
        return;
    }
    let mut regions: Vec<(String, Region)> = vec![];
    for t in c.tools.iter() {
        if det.tools.contains_key(&t.id) && kind(&t.ty).is_some() && t.enabled && t.p.yes("ai", true) {
            if let Some(q) = region_in(t, c.fx()) {
                regions.retain(|(id, _)| *id != t.id);
                regions.push((t.id.clone(), q));
            }
        }
    }
    seen.plan = Some(det.plan(&regions, img));
}
/// The run's tiles looked at now, before checks start side by side: beside
/// those a 26 ms tile took 250 ms.
pub fn ahead(det: &Detector, name: &str, img: &Mat, c: &Ctx, seen: &mut Seen) {
    if seen.plan.is_some() {
        return;
    }
    plan(det, img, c, seen);
    let mut tiles: Vec<Tile> = seen.plan.iter().flatten().map(|p| *p.1).collect();
    tiles.sort_unstable();
    tiles.dedup();
    for t in tiles {
        // a fault is met again, and told, when the check is confirmed
        let Ok(f) = det.look(img, t) else { return };
        seen.tiles.insert((name.into(), t), Arc::new(f));
    }
}
/// A learned check's result, confirmed by the network. The network overrules
/// only a check that is itself unsure: a missing part never matches well.
pub fn confirm(det: &Detector, t: &Tool, res: &mut ToolResult, name: &str, img: &Mat, c: &Ctx, seen: &mut Seen) -> PyResult<()> {
    let (Some(class), Some(kind)) = (det.tools.get(&t.id), kind(&t.ty)) else { return Ok(()) };
    if !t.p.yes("ai", true) || res.status == "error" {
        return Ok(());
    }
    let Some(q) = region_in(t, c.fx()) else { return Ok(()) };
    plan(det, img, c, seen);
    let tile = seen.plan.as_ref().and_then(|p| p.get(&t.id)).copied();
    let conf = match det.find(img, name, q, *class, seen, tile, leeway(&t.ty, &t.p, q)?) {
        Ok(v) => v,
        Err(e) => {
            res.values.insert("ai".into(), format!("error: {}", e.msg).into());
            return Ok(());
        }
    };
    let found = conf >= det.threshold(&t.id);
    res.values.insert("ai_confidence".into(), r(conf, 3));
    res.values.insert("ai_found".into(), found.into());
    if res.status != "pass" || found {
        return Ok(());
    }
    let (sure, what) = if kind == 1 { (SURE_TEXT, "text") } else { (SURE_PART, "part") };
    if res.score >= sure {
        res.values.insert("ai_overruled".into(), false.into());
        res.values.insert("ai_note".into(), format!("AI unsure ({conf:.2}); the check itself is sure ({:.2})", res.score).into());
        return Ok(());
    }
    res.status = "fail".into();
    res.message = format!("AI did not find the {what} here ({conf:.2})");
    for g in res.graphics.iter_mut().filter(|g| g.status == "pass") {
        g.status = "fail".into();
    }
    Ok(())
}

// ---------------------------------------------------------------- what can be learned
#[derive(Debug, Clone)]
pub struct Item {
    pub tool: Tool,
    pub class: i64,
    /// its region in the reference picture
    pub at: Region,
}
/// Checks left out, and why, in the job's order.
pub type Skipped = Vec<(String, String)>;

/// The checks the network can learn, and why the other part and text checks
/// are left out.
pub fn learnable(spec: &Dict) -> PyResult<(Vec<Item>, Skipped)> {
    let (mut out, mut skip) = (vec![], vec![]);
    for t in spec.get("tools").and_then(Value::as_array).into_iter().flatten() {
        let Some(class) = t.get("type").and_then(Value::as_str).and_then(kind) else { continue };
        let tool = Tool::new(t)?;
        let capture = tool.p.get("capture").filter(|c| truthy(Some(c)));
        let why = if !tool.enabled {
            "switched off"
        } else if capture.is_some_and(|c| c != "default") {
            "reads another picture"
        } else if let Some(at) = region_in(&tool, None).filter(|q| q[2] >= 1.0 && q[3] >= 1.0) {
            out.push(Item { tool, class, at });
            continue;
        } else {
            "has no region"
        };
        skip.push((tool.id, why.into()));
    }
    Ok((out, skip))
}
/// One scale for the whole job: the camera's own pixels unless most regions
/// are too big for a tile. Regions still too big, or then too small, are left
/// out.
pub fn choose_zoom(items: Vec<Item>) -> (f64, Vec<Item>, Skipped) {
    if items.is_empty() {
        return (1.0, items, vec![]);
    }
    let fit = FIT * TILE as f64;
    let sides: Vec<f64> = items.iter().map(|i| i.at[2].max(i.at[3])).collect();
    let z = (fit / np::percentile_f64(&sides, 90.0).max(1.0)).min(1.0);
    let (mut keep, mut why) = (vec![], vec![]);
    for (it, side) in items.into_iter().zip(sides) {
        let small = it.at[2].min(it.at[3]);
        if side * z > fit {
            why.push((it.tool.id, format!("too large for the AI ({side:.0} px)")));
        } else if small * z < MIN_SIDE {
            why.push((it.tool.id, format!("too small for the AI ({small:.0} px)")));
        } else {
            keep.push(it);
        }
    }
    (z, keep, why)
}
/// Where the job's Align step finds the part: `Some(None)` when the job has
/// no such step, None when it did not find it.
pub fn fixture_for(spec: &Dict, reference: Option<&Mat>, img: &Mat, folder: &Path) -> PyResult<Option<Option<Mat3>>> {
    let all = spec.get("tools").and_then(Value::as_array).into_iter().flatten();
    let on = |t: &&Value| t["type"] == "align" && t.get("params").and_then(|p| p.get("enabled")).is_none_or(|e| truthy(Some(e)));
    let Some(align) = all.clone().find(on) else { return Ok(Some(None)) };
    let align = Tool::new(align)?;
    let mut c = Ctx { reference: reference.cloned(), folder: folder.to_string_lossy().into(), ..Default::default() };
    Ok(match tools::run(&align, img, &mut c) {
        Ok(q) if q.status == "pass" => Some(c.fixture.as_deref().copied()),
        _ => None,
    })
}

/// A class and where: x, y, w, h.
pub type Label = (i64, Region);

pub fn boxes_in<'a>(items: impl IntoIterator<Item = &'a Item>, fx: Option<&Mat3>) -> Vec<Label> {
    items.into_iter().filter_map(|i| Some((i.class, region_in(&i.tool, fx)?))).collect()
}

// ---------------------------------------------------------------- made pictures
/// Where a board is put: shares of the picture, degrees, size.
#[derive(Debug, Clone, Copy)]
pub struct Pose {
    pub dx: f64,
    pub dy: f64,
    pub turn: f64,
    pub scale: f64,
}
/// Places spread over the whole range a person puts the board in, so that no
/// corner of it is left out by chance.
pub fn poses(n: usize, rng: &mut Rng) -> Vec<Pose> {
    let k = ((n as f64).sqrt().ceil() as usize).max(1);
    let at = |i: usize| (i as f64 + 0.5) / k as f64 * 2.0 - 1.0;
    let mut grid: Vec<(f64, f64)> = (0..k * k).map(|q| (at(q / k), at(q % k))).collect();
    rng.shuffle(&mut grid);
    let mut turns = np::linspace(-1.0, 1.0, n);
    rng.shuffle(&mut turns);
    (0..n).map(|i| {
        let (gx, gy) = grid[i % grid.len()];
        let jit = [0, 1].map(|_| rng.uniform(-0.5, 0.5) / k as f64);
        Pose { dx: (gx + jit[0]) * SHIFT, dy: (gy + jit[1]) * SHIFT, turn: turns[i] * TURN, scale: rng.uniform(0.97, 1.03) }
    }).collect()
}
/// A copy as the line could show it: the board moved, lighter or darker,
/// sometimes softer, noisier or compressed; and the move.
pub fn variant(img: &Mat, rng: &mut Rng, p: Pose) -> PyResult<(Mat, Affine)> {
    let (h, w) = (img.rows(), img.cols());
    let mut m = ops::rotation_scaled(w as f64 / 2.0, h as f64 / 2.0, p.turn, p.scale);
    m[0][2] += p.dx * w as f64;
    m[1][2] += p.dy * h as f64;
    let mut out = ops::warp_affine(img, &m, w as i32, h as i32, LINEAR, BORDER_REPLICATE)?;
    let (a, b) = (rng.uniform(0.75, 1.25), rng.uniform(-20.0, 20.0));
    out = ops::scale_abs(&out, a, b)?;
    if rng.random() < 0.3 {
        out = ops::gaussian_sigma(&out, rng.uniform(0.6, 1.4))?;
    }
    if rng.random() < 0.3 {
        let spread = rng.uniform(2.0, 6.0);
        let mut noisy = out.deep();
        for y in 0..h {
            for v in noisy.row_mut::<u8>(y) {
                *v = (*v as f32 + rng.normal(0.0, spread) as f32).clamp(0.0, 255.0) as u8;
            }
        }
        out = noisy;
    }
    if rng.random() < 0.15 {
        const QUALITY: i32 = 1;
        let jpg = ops::imencode(".jpg", &out, &[QUALITY, 70 + rng.below(25) as i32])?;
        out = ops::imdecode(&jpg, ops::IMREAD_COLOR).ok_or_else(|| PyErr::value("a picture could not be made"))?;
    }
    Ok((out, m))
}
/// Boxes moved with their picture; one mostly off it is left out.
pub fn move_box((c, [x, y, w, h]): Label, m: &Affine, img: &Mat) -> PyResult<Option<Label>> {
    let p = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]].map(|p| p.map(|v| v as f32));
    let q = ops::through_affine(&p, m)?;
    let of = |k: usize, g: fn(f32, f32) -> f32| q.iter().map(|p| p[k]).reduce(g).unwrap_or(0.0);
    let (x0, y0, x1, y1) = (of(0, f32::min), of(1, f32::min), of(0, f32::max), of(1, f32::max));
    let (l, t, r, b) = (x0.max(0.0), y0.max(0.0), x1.min(img.cols() as f32), y1.min(img.rows() as f32));
    if r <= l || b <= t || (r - l) * (b - t) < 0.6 * (x1 - x0) * (y1 - y0) {
        return Ok(None);
    }
    Ok(Some((c, [l, t, r - l, b - t].map(|v| v as f64))))
}

// ---------------------------------------------------------------- tiles
/// Tile starts half a tile apart, moved along by `offset`: cut always at the
/// same places, a network learns where in its tile each part sits.
fn starts(n: usize, offset: usize) -> Vec<usize> {
    if n <= TILE {
        return vec![0];
    }
    let mut v = vec![0, n - TILE];
    v.extend((offset % (TILE / 2)..n - TILE).step_by(TILE / 2));
    v.sort_unstable();
    v.dedup();
    v
}
/// A picture's tiles with the boxes in each, written for the trainer. Returns
/// how many.
pub fn write_tiles(img: &Mat, boxes: &[Label], zoom: f64, images: &Path, labels: &Path, stem: &str, rng: &mut Rng) -> PyResult<usize> {
    /// this share of the tiles with nothing in them is kept
    const KEEP_EMPTY: f64 = 0.08;
    let side = TILE as f64;
    let (mut img, mut boxes) = (img.clone(), boxes.to_vec());
    if zoom != 1.0 {
        img = ops::rescale(&img, zoom, AREA)?;
        boxes.iter_mut().for_each(|b| b.1 = b.1.map(|v| v * zoom));
    }
    let (h, w) = (img.rows(), img.cols());
    let (ox, oy) = (rng.below(TILE / 2), rng.below(TILE / 2));
    let mut at: Vec<(usize, usize)> = starts(h, oy).into_iter().flat_map(|y| starts(w, ox).into_iter().map(move |x| (x, y))).collect();
    for (_, [x, y, bw, bh]) in &boxes {
        // tiles overlap by half: a bigger region could be cut by every one
        if bw.max(*bh) > BIG * side {
            let place = |c: f64, n: usize| (c - side / 2.0).min(n.saturating_sub(TILE) as f64).max(0.0) as usize;
            at.push((place(x + bw / 2.0, w), place(y + bh / 2.0, h)));
        }
    }
    let mut todo = vec![];
    for (x0, y0) in at {
        let (tw, th) = (TILE.min(w - x0), TILE.min(h - y0));
        let (fx, fy) = (x0 as f64, y0 as f64);
        let (mut lines, mut whole) = (vec![], false);
        for (c, [x, y, bw, bh]) in &boxes {
            let (l, t) = (x.max(fx), y.max(fy));
            let (r, b) = ((x + bw).min(fx + tw as f64), (y + bh).min(fy + th as f64));
            if r <= l || b <= t {
                continue;
            }
            let share = (r - l) * (b - t) / (bw * bh).max(1e-6);
            if share < 0.6 {
                continue; // the tile beside it has it
            }
            whole |= share >= 0.9;
            lines.push(format!("{c} {:.6} {:.6} {:.6} {:.6}", ((l + r) / 2.0 - fx) / side, ((t + b) / 2.0 - fy) / side, (r - l) / side, (b - t) / side));
        }
        if !whole && rng.random() > KEEP_EMPTY {
            continue;
        }
        todo.push((x0, y0, tw, th, lines.join("\n")));
    }
    let one = |(x0, y0, tw, th, text): &(usize, usize, usize, usize, String)| -> PyResult<()> {
        let mut tile = img.roi(*x0, *y0, *tw, *th);
        if *tw < TILE || *th < TILE {
            tile = ops::border(&tile, [0, (TILE - th) as i32, 0, (TILE - tw) as i32], BORDER_CONSTANT, 114.0)?;
        }
        let name = format!("{stem}_{x0}_{y0}");
        // without loss: taught on JPEG, the network saw the camera's own
        // picture differently - a part 0.93 in a JPEG copy, 0.00 raw
        const PNG_COMPRESSION: i32 = 16;
        let png = ops::imencode(".png", &tile, &[PNG_COMPRESSION, 1])?;
        let failed = |_| PyErr::new("OSError", format!("Could not write a training picture to {}", images.display()));
        std::fs::write(images.join(name.clone() + ".png"), png).map_err(failed)?;
        std::fs::write(labels.join(name + ".txt"), text).map_err(failed)
    };
    let workers = (std::thread::available_parallelism().map_or(4, |n| n.get()) / 2).clamp(2, 8);
    std::thread::scope(|s| {
        let run: Vec<_> = todo.chunks(todo.len().div_ceil(workers).max(1)).map(|part| s.spawn(|| part.iter().try_for_each(one))).collect();
        run.into_iter().try_for_each(|h| h.join().unwrap_or_else(|_| Err(PyErr::new("RuntimeError", "a training picture could not be made"))))
    })?;
    Ok(todo.len())
}

/// The good pictures a job's own network gave its checks.
fn given(job: &Path) -> Vec<PathBuf> {
    let list = |d: &Path| std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()).collect::<Vec<_>>();
    list(&job.join("training")).iter().flat_map(|t| list(&t.join("ok")))
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("advanced_good_"))).collect()
}
pub fn forget_pictures(job: &Path) {
    for p in given(job) {
        let _ = std::fs::remove_file(p);
    }
}
