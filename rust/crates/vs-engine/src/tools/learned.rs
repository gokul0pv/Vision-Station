//! The trained surface check: it learns a region's normal look from pictures
//! of good parts and flags what differs.
//!
//! Two models. The statistical one keeps the mean and the spread of every
//! pixel. The deep one keeps a bank of what a general network (ResNet-18)
//! sees in good parts, and measures how far a part is from all of it.
use crate::base::{verdict, Ctx, Graphic, Tool, ToolResult};
use crate::infer::{self, Model};
use crate::npz::{scalar, Array, Data, Npz};
use crate::py::{r, rf, ri, truthy, PyErr, Settings};
use crate::reader::{self, MEAN, STD};
use crate::{paths, PyResult};
use half::f16;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use vs_cv::ops::{self, BGR2RGB, GRAY2BGR};
use vs_cv::{np, Mat};

const SIDE: i64 = 160;
const SIDE_MAX: i64 = 640;
/// "auto" trains the deep model from this many good pictures
pub const DEEP_MIN_OK: usize = 4;
const BANK_MAX: usize = 12000;

enum Kind {
    Pixels { mean: Vec<f32>, std: Vec<f32>, k: f64, flatten: bool },
    Deep { bank: Vec<f32>, wide: usize },
}
struct Trained {
    kind: Kind,
    /// width, height the region is brought to
    size: (usize, usize),
    threshold: f64,
}

// ---------------------------------------------------------------- pixels
/// Zero mean, unit spread: a lamp's strength is not a defect.
fn normalise(g: &[f32]) -> Vec<f32> {
    let (m, s) = (np::mean(g), np::std(g, 0) as f64);
    let s = if s > 1e-3 { s } else { 1.0 } as f32;
    g.iter().map(|v| (v - m) / s).collect()
}
/// One model pixel covers at most two of the picture's, between 160 and `cap`
/// on the long side.
fn pixel_size(w: usize, h: usize, cap: i64) -> (usize, usize) {
    let (w, h) = (w as f64, h as f64);
    let side = cap.min(SIDE.max(ri(w.max(h) / 2.0))) as f64;
    if w >= h { (side as usize, ri(side * h / w).max(8) as usize) } else { (ri(side * w / h).max(8) as usize, side as usize) }
}
fn prepare(patch: &Mat, (w, h): (usize, usize), flatten: bool) -> PyResult<Vec<f32>> {
    let g = ops::resize(&ops::gray(patch)?, w as i32, h as i32, ops::AREA)?;
    let g = ops::gaussian(&g, 3, 3)?.to_f32();
    let mut v = g.to_vec::<f32>();
    if flatten {
        // slow changes of light across the region are taken out; a scratch stays
        let slow = ops::gaussian_sigma(&g, (w.max(h) as f64 / 24.0).max(4.0))?.to_vec::<f32>();
        v.iter_mut().zip(slow).for_each(|(a, b)| *a -= b);
    }
    Ok(normalise(&v))
}
/// The same good part as the fixture and the lamp could leave it: moved a
/// fraction, turned a little, lit from another side.
fn varied(p: &[f32], (w, h): (usize, usize), rng: &mut np::Rng, n: usize, out: &mut Vec<Vec<f32>>) -> PyResult<()> {
    let m = Mat::from_slice(h, w, 1, p);
    for _ in 0..n {
        let mut a = ops::rotation(w as f64 / 2.0, h as f64 / 2.0, rng.uniform(-1.5, 1.5));
        a[0][2] += rng.uniform(-1.2, 1.2);
        a[1][2] += rng.uniform(-1.2, 1.2);
        let a = a.map(|q| q.map(|v| v as f32 as f64));
        let mut v = ops::warp_affine(&m, &a, w as i32, h as i32, ops::LINEAR, ops::BORDER_REFLECT)?.to_vec::<f32>();
        let slope = rng.uniform(-0.15, 0.15) as f32;
        let ramp: Vec<f32> = np::linspace(-1.0, 1.0, w).iter().map(|x| *x as f32 * slope).collect();
        let gain = rng.uniform(0.9, 1.1) as f32;
        for row in v.chunks_exact_mut(w) {
            row.iter_mut().zip(&ramp).for_each(|(x, q)| *x = *x * gain + q);
        }
        v.iter_mut().for_each(|x| *x += rng.normal(0.0, 0.04) as f32);
        out.push(normalise(&v));
    }
    Ok(())
}
/// The largest patch, in model pixels, further than `k` spreads from what was
/// learned, and the map of such pixels. Scattered noise is not a defect.
fn deviation(p: &[f32], mean: &[f32], std: &[f32], (w, h): (usize, usize), k: f64) -> PyResult<(i64, Mat)> {
    let k = k as f32;
    let m: Vec<u8> = p.iter().zip(mean).zip(std).map(|((v, m), s)| ((v - m).abs() / s > k) as u8).collect();
    let m = ops::morph(&Mat::from_slice(h, w, 1, &m), ops::OPEN, &ops::ones(2), 1)?;
    let c = ops::components(&m)?;
    Ok((c.stats.iter().skip(1).map(|s| s[4] as i64).max().unwrap_or(0), m))
}

// ---------------------------------------------------------------- deep
fn backbone() -> PathBuf {
    std::env::var_os("VS_BACKBONE").map_or_else(|| paths::model("backbone/resnet18_features.onnx"), PathBuf::from)
}
pub fn deep_available() -> bool {
    backbone().exists()
}
pub(crate) fn network() -> PyResult<Arc<Model>> {
    static BAD_GPU: Mutex<bool> = Mutex::new(false);
    let gpu = infer::best_gpu() && !*BAD_GPU.lock().unwrap_or_else(|e| e.into_inner());
    if gpu {
        let tried = infer::load(&backbone(), true).and_then(|m| m.run([1, 3, 64, 64], &[0.0; 3 * 64 * 64]).map(|_| m));
        match tried {
            Ok(m) => return Ok(m),
            Err(_) => *BAD_GPU.lock().unwrap_or_else(|e| e.into_inner()) = true,
        }
    }
    infer::load(&backbone(), false)
}
fn deep_size(w: usize, h: usize, res: i64) -> (usize, usize) {
    let s = (res as f64 / w.max(h).max(1) as f64).min(1.0);
    let side = |v: usize| (ri(v as f64 * s / 32.0) * 32).max(64) as usize;
    (side(w), side(h))
}
/// A vector for every 8 x 8 pixels, from two depths of the network: fine
/// texture, and what it is part of.
struct Seen {
    v: Vec<f32>,
    wide: usize,
    rows: usize,
    cols: usize,
}
fn features(patch: &Mat, (w, h): (usize, usize)) -> PyResult<Seen> {
    let img = if patch.is_colour() { patch.clone() } else { ops::cvt(patch, GRAY2BGR)? };
    let how = if img.cols() >= w { ops::AREA } else { ops::LINEAR };
    let rgb = ops::cvt(&ops::resize(&img, w as i32, h as i32, how)?, BGR2RGB)?;
    let out = network()?.run([1, 3, h, w], &reader::planes(&rgb, w, |v, c| (v - MEAN[c]) / STD[c]))?;
    let bad = || PyErr::value("the network's answer has another layout than expected");
    let [a, b] = out.get(..2).ok_or_else(bad)? else { return Err(bad()) };
    let ([_, ca, rows, cols], [_, cb, rb, ob]) = (a.shape[..].try_into().map_err(|_| bad())?, b.shape[..].try_into().map_err(|_| bad())?);
    let wide = ca + cb;
    let mut v = vec![0f32; wide * rows * cols];
    let mut put = |k: usize, m: Mat| {
        for y in 0..rows {
            m.row::<f32>(y).iter().enumerate().for_each(|(x, q)| v[(y * cols + x) * wide + k] = *q);
        }
    };
    for (k, d) in a.data.chunks_exact(rows * cols).enumerate() {
        put(k, ops::blur(&Mat::from_slice(rows, cols, 1, d), 3, ops::BORDER_REFLECT)?);
    }
    for (k, d) in b.data.chunks_exact(rb * ob).enumerate() {
        let m = ops::blur(&Mat::from_slice(rb, ob, 1, d), 3, ops::BORDER_REFLECT)?;
        put(ca + k, ops::resize(&m, cols as i32, rows as i32, ops::LINEAR)?);
    }
    Ok(Seen { v, wide, rows, cols })
}
/// How far each place is from the nearest thing in the bank, a little
/// smoothed: one odd place is noise, a few together are a mark.
fn distance_map(s: &Seen, bank: &[f32]) -> PyResult<Mat> {
    let squares = |v: &[f32]| -> Vec<f32> {
        v.chunks_exact(s.wide).map(|q| np::sum(&q.iter().map(|x| x * x).collect::<Vec<_>>())).collect()
    };
    let b2 = squares(bank);
    let mut d = Vec::with_capacity(s.rows * s.cols);
    for part in s.v.chunks(4096 * s.wide) {
        let p = np::products(part, bank, s.wide);
        for (row, a) in p.chunks_exact(b2.len()).zip(squares(part)) {
            let near = row.iter().zip(&b2).map(|(x, b)| (a + b) - 2.0 * x).fold(f32::INFINITY, f32::min);
            d.push(near.max(0.0).sqrt());
        }
    }
    Ok(ops::gaussian_sigma(&Mat::from_slice(s.rows, s.cols, 1, &d), 1.0)?)
}
/// The mean of the worst few places: the single worst jumps about.
fn score_of(m: &Mat) -> f64 {
    let mut v = m.to_vec::<f32>();
    v.sort_by(f32::total_cmp);
    let k = (v.len() / 400).clamp(4, 16).min(v.len());
    np::mean(&v[v.len() - k..]) as f64
}
fn thin(v: Vec<f32>, wide: usize, keep: usize) -> Vec<f32> {
    let n = v.len() / wide;
    if n <= keep {
        return v;
    }
    let mut at = np::Rng::seed0().choose(n, keep);
    at.sort_unstable();
    at.iter().flat_map(|i| &v[i * wide..(i + 1) * wide]).copied().collect()
}
/// A good part as the next one will arrive.
fn jitter(p: &Mat, rng: &mut np::Rng) -> PyResult<Mat> {
    let (w, h) = (p.cols(), p.rows());
    let mut a = ops::rotation(w as f64 / 2.0, h as f64 / 2.0, rng.uniform(-1.0, 1.0));
    a[0][2] += rng.uniform(-3.0, 3.0);
    a[1][2] += rng.uniform(-3.0, 3.0);
    let m = ops::warp_affine(p, &a, w as i32, h as i32, ops::LINEAR, ops::BORDER_REFLECT)?;
    let (gain, add) = (rng.uniform(0.88, 1.12) as f32, rng.uniform(-8.0, 8.0) as f32);
    Ok(m.map::<u8, u8>(|v| (v as f32 * gain + add).clamp(0.0, 255.0) as u8))
}

// ---------------------------------------------------------------- training
/// Whether this check trains the deep model: asked for, or left to choose
/// with the network there and enough good parts to learn from.
pub fn uses_deep(t: &Tool, good: usize) -> PyResult<bool> {
    let want = Some(t.p.word("method", "auto")).filter(|m| !m.is_empty()).unwrap_or("auto");
    if want == "deep" {
        return if deep_available() { Ok(true) } else {
            Err(PyErr::new("RuntimeError", "the deep model's network is not installed \
                (models/backbone/resnet18_features.onnx) - set Model to statistical, or run scripts/make_backbone.py"))
        };
    }
    Ok(good >= DEEP_MIN_OK && want == "auto" && deep_available())
}
fn top(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::MIN, f64::max)
}
fn low(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::MAX, f64::min)
}
/// Trains from pictures (true: a good part) and writes the model. `place`
/// gives the picture with the check's fixture found in it, so every region is
/// cut from the same place on the part. The answer is the training report.
pub fn train(t: &Tool, samples: &[(Mat, bool)], place: &dyn Fn(&Mat) -> PyResult<Ctx>, out: &Path) -> PyResult<Value> {
    let good = samples.iter().filter(|s| s.1).count();
    let deep = uses_deep(t, good)?;
    let (mut ok, mut ng) = (vec![], vec![]);
    for (i, (img, fine)) in samples.iter().enumerate() {
        let c = place(img)?;
        let patch = t.crop(img, c.fx())?.patch;
        if !patch.is_empty() {
            if *fine { &mut ok } else { &mut ng }.push((patch, i));
        }
    }
    let Some(first) = ok.iter().chain(&ng).min_by_key(|p| p.1).filter(|_| !ok.is_empty()) else {
        return Err(PyErr::value("training needs at least one OK image"));
    };
    let (w, h) = (first.0.cols(), first.0.rows());
    let res = t.p.whole_or0("resolution")?;
    let res = if res == 0 { SIDE_MAX } else { res };
    let of = |v: Vec<(Mat, usize)>| v.into_iter().map(|p| p.0).collect::<Vec<_>>();
    let (size_p, size_d) = (pixel_size(w, h, res), deep_size(w, h, res));
    let (ok, ng) = (of(ok), of(ng));
    if deep { train_deep(&ok, &ng, size_d, out) } else { train_pixels(t, &ok, &ng, size_p, out) }
}
fn train_pixels(t: &Tool, ok: &[Mat], ng: &[Mat], size: (usize, usize), out: &Path) -> PyResult<Value> {
    let k = 4.0;
    let flatten = t.p.yes("flatten_lighting", false);
    let ready = |v: &[Mat]| v.iter().map(|p| prepare(p, size, flatten)).collect::<PyResult<Vec<_>>>();
    let (ok, ng) = (ready(ok)?, ready(ng)?);
    let real = ok.len();
    let mut pool = ok.clone();
    if real < 8 {
        // few good pictures show no variation of their own
        let per = ((24 - real) as f64 / real as f64).ceil() as usize;
        let mut rng = np::Rng::seed0();
        for p in &ok {
            varied(p, size, &mut rng, per, &mut pool)?;
        }
    }
    let n = pool.len() as f32;
    let over = |f: &dyn Fn(&[f32], usize) -> f32| -> Vec<f32> {
        let mut s = vec![0f32; size.0 * size.1];
        for p in &pool {
            s.iter_mut().enumerate().for_each(|(i, q)| *q += f(p, i));
        }
        s.iter_mut().for_each(|q| *q /= n);
        s
    };
    let mean = over(&|p, i| p[i]);
    let std: Vec<f32> = over(&|p, i| (p[i] - mean[i]) * (p[i] - mean[i])).iter().map(|v| v.sqrt()).collect();
    // an edge that wanders by a pixel is allowed along its whole length, and
    // a pixel that never varied still may, a little
    let std = ops::morph(&Mat::from_slice(size.1, size.0, 1, &std), ops::DILATE, &ops::ones(3), 1)?;
    let std: Vec<f32> = std.to_vec::<f32>().iter().map(|v| v.max(0.12)).collect();
    let scores = |v: &[Vec<f32>]| v.iter().map(|p| Ok(deviation(p, &mean, &std, size, k)?.0 as f64)).collect::<PyResult<Vec<f64>>>();
    let (ok_s, ng_s) = (scores(&ok)?, scores(&ng)?);
    let worst = top(&ok_s);
    // a bad part that looks no worse than a good one says nothing about
    // where the limit belongs: it is named, and left out
    let clear = (worst * 1.5).max(worst + 12.0);
    let missed: Vec<usize> = (0..ng_s.len()).filter(|i| ng_s[*i] <= clear).collect();
    let split: Vec<f64> = ng_s.iter().copied().filter(|v| *v > clear).collect();
    let (best_ng, threshold) = if !split.is_empty() {
        (Some(low(&split)), (worst + low(&split)) / 2.0)
    } else {
        ((!ng_s.is_empty()).then(|| low(&ng_s)), clear)
    };
    let grid = |v: &[f32]| Array { shape: vec![size.1, size.0], data: Data::F32(v.to_vec()) };
    Npz::write(out, &[
        ("mean", grid(&mean)), ("std", grid(&std)),
        ("size", Array { shape: vec![2], data: Data::I64(vec![size.0 as i64, size.1 as i64]) }),
        ("k", scalar(k)), ("threshold", scalar(threshold)),
        ("flatten", Array { shape: vec![], data: Data::I64(vec![flatten as i64]) }),
    ])?;
    let whole = |v: &[f64]| v.iter().map(|v| *v as i64).collect::<Vec<_>>();
    Ok(json!({"real_ok": real, "ng": ng.len(), "augmented": pool.len() - real, "ok_scores": whole(&ok_s), "ng_scores": whole(&ng_s),
              "worst_ok": worst as i64, "best_ng": best_ng.map(|v| v as i64), "margin": best_ng.map(|v| (v - worst) as i64),
              "threshold": threshold, "unseparated_ng": missed,
              "separates": ng_s.is_empty() || (!split.is_empty() && missed.is_empty())}))
}
fn train_deep(ok: &[Mat], ng: &[Mat], size: (usize, usize), out: &Path) -> PyResult<Value> {
    let real = ok.len();
    let sets = ok.iter().map(|p| features(p, size)).collect::<PyResult<Vec<_>>>()?;
    let wide = sets[0].wide;
    let mut extra: Vec<Vec<f32>> = vec![];
    if real < 8 {
        let mut rng = np::Rng::seed0();
        for p in ok {
            for _ in 0..((8 - real) as f64 / real as f64).ceil() as usize {
                extra.push(features(&jitter(p, &mut rng)?, size)?.v);
            }
        }
    }
    // each good part against a bank that does not hold it: against its own it
    // would score nothing, and any limit would look safe
    let held_out = |i: usize| -> PyResult<f64> {
        let each = (extra.len() / real).max(1);
        let mut v: Vec<f32> = sets.iter().enumerate().filter(|(k, _)| *k != i).flat_map(|(_, s)| &s.v).copied().collect();
        v.extend(extra.iter().enumerate().filter(|(k, _)| k / each != i || real == 1).flat_map(|(_, e)| e));
        if v.is_empty() {
            return Ok(0.0);
        }
        Ok(score_of(&distance_map(&sets[i], &thin(v, wide, BANK_MAX / 2))?))
    };
    let ok_s = (0..real.min(12)).map(held_out).collect::<PyResult<Vec<f64>>>()?;
    let bank = thin(sets.iter().map(|s| &s.v).chain(&extra).flatten().copied().collect(), wide, BANK_MAX);
    let ng_s = ng.iter().map(|p| Ok(score_of(&distance_map(&features(p, size)?, &bank)?))).collect::<PyResult<Vec<f64>>>()?;
    let mut worst = top(&ok_s);
    let (threshold, mut odd, mut missed, mut best_ng, mut separable) = if ng_s.is_empty() {
        let spread = if ok_s.len() > 1 { top(&ok_s) - low(&ok_s) } else { 0.0 };
        (worst * 1.2 + 0.25 * spread, vec![], vec![], None, false)
    } else {
        // the split that puts the fewest on the wrong side, and of those the
        // widest gap: one good picture under another lamp must not move it
        let mut pts: Vec<f64> = ok_s.iter().chain(&ng_s).copied().collect();
        pts.sort_by(f64::total_cmp);
        pts.dedup();
        let mut best: Option<((usize, f64), f64)> = None;
        for q in pts.windows(2) {
            let t = (q[0] + q[1]) / 2.0;
            let wrong = ok_s.iter().filter(|v| **v > t).count() + ng_s.iter().filter(|v| **v <= t).count();
            let key = (wrong, -(q[1] - q[0]));
            if best.is_none_or(|b| key < b.0) {
                best = Some((key, t));
            }
        }
        (best.map_or(worst * 1.2, |b| b.1), vec![], vec![], None, false)
    };
    if !ng_s.is_empty() {
        let of = |v: &[f64], f: &dyn Fn(f64) -> bool| (0..v.len()).filter(|i| f(v[*i])).collect::<Vec<usize>>();
        odd = of(&ok_s, &|v| v > threshold);
        missed = of(&ng_s, &|v| v <= threshold);
        let kept: Vec<f64> = ok_s.iter().copied().filter(|v| *v <= threshold).collect();
        let above: Vec<f64> = ng_s.iter().copied().filter(|v| *v > threshold).collect();
        worst = top(if kept.is_empty() { &ok_s } else { &kept });
        best_ng = Some(low(if above.is_empty() { &ng_s } else { &above }));
        separable = !above.is_empty();
    }
    let pair = |a: usize, b: usize| Array { shape: vec![2], data: Data::I64(vec![a as i64, b as i64]) };
    let single = |v: f64| Array { shape: vec![], data: Data::F32(vec![v as f32]) };
    Npz::write(out, &[
        ("kind", Array { shape: vec![], data: Data::Text("deep".into()) }),
        ("bank", Array { shape: vec![bank.len() / wide, wide], data: Data::F16(bank.iter().map(|v| f16::from_f32(*v)).collect()) }),
        ("size", pair(size.0, size.1)), ("grid", pair(sets[0].rows, sets[0].cols)),
        ("threshold", single(threshold)), ("worst_ok", single(worst)),
    ])?;
    let r3 = |v: &[f64]| v.iter().map(|v| rf(*v, 3)).collect::<Vec<_>>();
    Ok(json!({"real_ok": real, "ng": ng.len(), "augmented": extra.len(), "ok_scores": r3(&ok_s), "ng_scores": r3(&ng_s),
              "worst_ok": r(worst, 3), "best_ng": best_ng.map(|v| rf(v, 3)), "margin": best_ng.map(|v| rf(v - worst, 3)),
              "threshold": threshold, "unseparated_ng": missed, "separates": ng_s.is_empty() || (separable && missed.is_empty()),
              "odd_ok": odd, "method": "deep"}))
}

// ---------------------------------------------------------------- the check
pub fn model_path(t: &Tool, folder: &str) -> PathBuf {
    let name = Some(t.p.word("model", "")).filter(|m| !m.is_empty()).map_or_else(|| format!("models/{}.npz", t.id), String::from);
    if Path::new(&name).exists() { name.into() } else { Path::new(folder).join(name) }
}
fn open(path: &Path) -> PyResult<Arc<Trained>> {
    type Open = HashMap<PathBuf, ((u128, u64), Arc<Trained>)>;
    static OPEN: Mutex<Option<Open>> = Mutex::new(None);
    let now = infer::stamp(path);
    let mut all = OPEN.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_default();
    if let Some((_, m)) = all.get(path).filter(|m| m.0 == now) {
        return Ok(m.clone());
    }
    let z = Npz::read(path)?;
    let size = z.get("size")?.f64s();
    let [w, h] = size[..] else { return Err(PyErr::value("not a trained model: size")) };
    let kind = if matches!(z.find("kind").map(|k| &k.data), Some(Data::Text(k)) if k == "deep") {
        let b = z.get("bank")?;
        Kind::Deep { bank: b.f32s(), wide: *b.shape.last().unwrap_or(&1) }
    } else {
        Kind::Pixels { mean: z.get("mean")?.f32s(), std: z.get("std")?.f32s(), k: z.number("k")?,
                       flatten: z.find("flatten").is_some_and(|f| f.f64s().first() == Some(&1.0)) }
    };
    let m = Arc::new(Trained { kind, size: (w as usize, h as usize), threshold: z.number("threshold")? });
    all.insert(path.into(), (now, m.clone()));
    Ok(m)
}
pub fn trained_surface(t: &Tool, img: &Mat, c: &Ctx) -> PyResult<ToolResult> {
    let error = |m: String| -> PyResult<ToolResult> { Ok(ToolResult::error(t, m).draw(t.outline(c.fx(), "error")?)) };
    let path = model_path(t, &c.folder);
    if !path.exists() {
        return error("not trained yet - add OK images and press Train".into());
    }
    let m = open(&path)?;
    let cut = t.crop(img, c.fx())?;
    let p = &cut.patch;
    if p.is_empty() {
        return error("empty region".into());
    }
    // an overexposed region has lost its texture: no model can check what the
    // camera did not record
    let ch = p.channels();
    let white: usize = (0..p.rows()).map(|y| p.row::<u8>(y).chunks_exact(ch).filter(|q| q.iter().any(|v| *v >= 254)).count()).sum();
    let clipped = white as f64 / (p.rows() * p.cols()) as f64;
    if clipped > t.p.num("max_clipped", 0.15)? {
        return Ok(error(format!("overexposed: {:.0}% of the region is clipped at white - reduce the exposure or lighting", 100.0 * clipped))?
            .values(json!({"clipped_pct": r(100.0 * clipped, 1)})));
    }
    let given = |k: &str, d: f64| -> PyResult<f64> {
        if truthy(t.p.get(k)) { t.p.num(k, d) } else { Ok(d) }
    };
    match &m.kind {
        Kind::Deep { bank, wide } => {
            let much = given("deep_sensitivity", 1.0)?;
            match deep_answer(p, &m, bank, *wide, much) {
                Ok((score, thr, boxes)) => {
                    let ok = score <= thr;
                    let mut g = t.outline(c.fx(), verdict(ok))?;
                    let (ox, oy) = (cut.ox as f64, cut.oy as f64);
                    g.extend(boxes.iter().map(|[x, y, w, h]| {
                        Graphic::new("rect", vec![[ox + x, oy + y], [ox + x + w, oy + y + h]], "fail", "defect")
                    }));
                    let why = if ok { String::new() } else { format!("surface differs from the good parts (score {score:.2} over {thr:.2})") };
                    Ok(ToolResult::new(t, verdict(ok), (1.0 - score / (2.0 * thr).max(1e-6)).max(0.0))
                        .values(json!({"anomaly_score": r(score, 3), "threshold": r(thr, 3), "defect_area": r(score, 3), "model": "deep"}))
                        .draw(g).why(why).cut(&cut))
                }
                Err(e) => error(format!("{}: {}", e.ty, e.msg.chars().take(160).collect::<String>())),
            }
        }
        Kind::Pixels { mean, std, k, flatten } => {
            let v = prepare(p, m.size, *flatten)?;
            let (area, mask) = deviation(&v, mean, std, m.size, given("sensitivity_sigma", *k)?)?;
            let own = given("max_defect_area", 0.0)?;
            let thr = if own > 0.0 { own } else { m.threshold };
            let ok = area as f64 <= thr;
            let mut g = t.outline(c.fx(), verdict(ok))?;
            if !ok {
                let (sx, sy) = (p.cols() as f64 / m.size.0 as f64, p.rows() as f64 / m.size.1 as f64);
                let mut q = ops::contours(&mask)?.into_iter().map(|q| Ok((ops::contour_area(&q)?, q))).collect::<PyResult<Vec<_>>>()?;
                q.sort_by(|a, b| b.0.total_cmp(&a.0));
                for (_, q) in q.iter().take(3) {
                    let [x, y, w, h] = ops::bounding_rect(q)?.map(f64::from);
                    let (ox, oy) = (cut.ox as f64, cut.oy as f64);
                    g.push(Graphic::new("rect", vec![[ox + x * sx, oy + y * sy], [ox + (x + w) * sx, oy + (y + h) * sy]], "fail", "defect"));
                }
            }
            let why = if ok { String::new() } else { format!("defect area {area} over {thr:.0}") };
            Ok(ToolResult::new(t, verdict(ok), (1.0 - area as f64 / (2.0 * thr).max(1.0)).max(0.0))
                .values(json!({"defect_area": area, "threshold": r(thr, 1)})).draw(g).why(why).cut(&cut))
        }
    }
}
type Answer = (f64, f64, Vec<[f64; 4]>);
fn deep_answer(p: &Mat, m: &Trained, bank: &[f32], wide: usize, much: f64) -> PyResult<Answer> {
    let s = features(p, m.size)?;
    if s.wide != wide {
        return Err(PyErr::value("this model was trained with another network"));
    }
    let map = distance_map(&s, bank)?;
    let thr = m.threshold * if much > 0.0 { much } else { 1.0 };
    let score = score_of(&map);
    let mut boxes = vec![];
    if score > thr {
        let limit = (thr * 0.85) as f32;
        let (sx, sy) = (p.cols() as f64 / s.cols as f64, p.rows() as f64 / s.rows as f64);
        let mut q = ops::contours(&map.map::<f32, u8>(|v| (v > limit) as u8))?.iter().map(|q| {
            let b = ops::bounding_rect(q)?;
            let [x, y, w, h] = b.map(|v| v as usize);
            let peak = map.roi(x, y, w, h).to_vec::<f32>().into_iter().fold(f32::MIN, f32::max);
            Ok((peak, b.map(f64::from)))
        }).collect::<PyResult<Vec<_>>>()?;
        q.sort_by(|a, b| b.0.total_cmp(&a.0));
        boxes = q.iter().take(6).map(|(_, [x, y, w, h])| [x * sx, y * sy, w * sx, h * sy]).collect();
    }
    Ok((score, thr, boxes))
}
