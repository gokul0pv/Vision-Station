//! Counting and presence: screws, LEDs, parts.
use crate::base::{nms, pt, verdict, Blob, Ctx, Graphic, Shared, Tool, ToolResult};
use crate::py::{self, r, truthy, Settings};
use crate::{imio, PyErr, PyResult};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;
use vs_cv::ops::Mat3;
use vs_cv::{np, ops, Mat};

/// The region, turned about its middle, cut out upright and grey, `margin`
/// pixels wider all round.
pub fn upright(img: &Mat, roi: [i64; 4], angle: f64, margin: i64) -> PyResult<Mat> {
    let [x, y, w, h] = roi;
    let (ph, pw) = (img.rows() as i64, img.cols() as i64);
    if angle.abs() < 1e-6 {
        let cut = img.slice((y - margin).max(0), ph.min(y + h + margin), (x - margin).max(0), pw.min(x + w + margin));
        return Ok(ops::gray(&cut)?);
    }
    let (sa, ca) = angle.to_radians().sin_cos();
    let (sw, sh) = ((w + 2 * margin) as f64, (h + 2 * margin) as f64);
    let (cx, cy) = (x as f64 + w as f64 / 2.0, y as f64 + h as f64 / 2.0);
    let mut m = [[ca, -sa, cx - ca * sw / 2.0 + sa * sh / 2.0], [sa, ca, cy - sa * sw / 2.0 - ca * sh / 2.0]]
        .map(|q| q.map(|v| v as f32));
    // only the part of the picture the window covers is made grey
    let ends = |q: [f32; 3]| {
        let v = [(0.0, 0.0), (sw as f32, 0.0), (0.0, sh as f32), (sw as f32, sh as f32)].map(|(u, v)| q[0] * u + q[1] * v + q[2]);
        (v.iter().copied().fold(f32::INFINITY, f32::min) as f64, v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64)
    };
    let ((ax, bx), (ay, by)) = (ends(m[0]), ends(m[1]));
    let (x0, y0) = ((ax.floor() as i64 - 2).max(0), (ay.floor() as i64 - 2).max(0));
    let (x1, y1) = ((bx.ceil() as i64 + 3).min(pw), (by.ceil() as i64 + 3).min(ph));
    let whole = x1 - x0 < 2 || y1 - y0 < 2 || (x0 == 0 && y0 == 0 && x1 == pw && y1 == ph);
    let part = if whole { img.clone() } else {
        m[0][2] -= x0 as f32;
        m[1][2] -= y0 as f32;
        img.slice(y0, y1, x0, x1)
    };
    Ok(ops::warp_affine(&ops::gray(&part)?, &m.map(|q| q.map(f64::from)), sw as i32, sh as i32,
                        ops::LINEAR | ops::WARP_INVERSE, ops::BORDER_REPLICATE)?)
}

const CHANGE_LEVEL: f64 = 30.0;
/// The largest patch of `found` that looks different from `taught`, as a share
/// of the region, and where it is. Light and contrast are matched first.
fn change_share(found: &Mat, taught: &Mat, level: f64) -> PyResult<(f64, Option<Mat>)> {
    if !found.same_shape(taught) || found.is_empty() {
        return Ok((0.0, None));
    }
    let (h, w) = (taught.rows(), taught.cols());
    let (a, b) = (found.to_f32(), taught.to_f32());
    let p = |m: &Mat| np::percentiles_f32(&m.to_vec(), &[10.0, 90.0]);
    let (pa, pb) = (p(&a), p(&b));
    let gain = if pa[1] - pa[0] > 4.0 { (pb[1] - pb[0]) / (pa[1] - pa[0]) } else { 1.0 };
    let (gain, a10, b10) = (gain.max(0.5).min(2.0) as f32, pa[0] as f32, pb[0] as f32);
    let a = a.map::<f32, f32>(|v| (v - a10) * gain + b10);
    // each pixel against the best of its neighbours in the reference
    let wide = ops::border(&b, [1; 4], ops::BORDER_REPLICATE, 0.0)?;
    let mut d = Mat::from_slice(h, w, 1, &vec![f32::INFINITY; h * w]);
    for y in 0..h {
        let (row, out) = (a.row::<f32>(y), d.row_mut::<f32>(y));
        for dy in 0..3 {
            let q = wide.row::<f32>(y + dy);
            for dx in 0..3 {
                for ((o, v), t) in out.iter_mut().zip(row).zip(&q[dx..]) {
                    *o = o.min((v - t).abs());
                }
            }
        }
    }
    let mut m = ops::gaussian(&d, 3, 3)?.map::<f32, u8>(|v| (v > level as f32) as u8);
    if h.min(w) >= 12 {
        m = ops::morph(&m, ops::OPEN, &ops::ones(3), 1)?;
    }
    let c = ops::components(&m)?;
    if c.stats.len() <= 1 {
        return Ok((0.0, Some(m)));
    }
    let k = 1 + np::argmax(&c.stats[1..].iter().map(|s| s[4]).collect::<Vec<_>>());
    let share = c.stats[k][4] as f64 / (w * h) as f64;
    Ok((share, Some(c.labels.map::<i32, u8>(|v| (v == k as i32) as u8))))
}

fn box4(v: &Value) -> PyResult<[i64; 4]> {
    let v: Vec<i64> = v.as_array().into_iter().flatten().map(py::int).collect::<PyResult<_>>()?;
    v.try_into().map_err(|v: Vec<i64>| PyErr::value(format!("not enough values to unpack (expected 4, got {})", v.len())))
}

pub fn count_template(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let (Some(b), Some(reference)) = (t.p.given("template_roi"), c.reference.as_ref()) else {
        return Ok(ToolResult::error(t, "set Sample region: x, y, w, h of one example to count, on the reference image"));
    };
    let tpl = upright(reference, box4(b)?, t.angle, 0)?;
    let (th, tw) = (tpl.rows(), tpl.cols());
    let cut = t.crop(img, c.fx())?;
    let g = ops::gray(&cut.patch)?;
    if g.rows() < th || g.cols() < tw {
        return Ok(ToolResult::error(t, "ROI smaller than template").cut(&cut));
    }
    let thr = t.p.num("min_score", 0.7)? as f32;
    let res = ops::match_template(&g, &tpl, ops::TM_CCOEFF_NORMED)?;
    let (mut boxes, mut scores) = (vec![], vec![]);
    for y in 0..res.rows() {
        for (x, v) in res.row::<f32>(y).iter().enumerate().filter(|(_, v)| **v >= thr) {
            boxes.push([x as f32, y as f32, tw as f32, th as f32]);
            scores.push(*v);
        }
    }
    let keep = nms(&boxes, &scores, t.p.num("overlap", 0.3)?);
    let expect = t.p.given("expect_count");
    let n = keep.len();
    let ok = expect.map_or(Ok(true), |e| py::int(e).map(|e| e == n as i64))?;
    let mut gr = t.outline(c.fx(), verdict(ok))?;
    let (w, h) = (tw as f64, th as f64);
    for &i in &keep {
        let (x, y) = (boxes[i][0] as f64 + cut.ox as f64, boxes[i][1] as f64 + cut.oy as f64);
        gr.push(Graphic::new("rect", vec![[x, y], [x + w, y + h]], "pass", format!("{:.2}", scores[i])));
    }
    let mid: Vec<_> = keep.iter().map(|&i| pt(boxes[i][0] as f64 + w / 2.0, boxes[i][1] as f64 + h / 2.0)).collect();
    let mid = if mid.is_empty() { vec![] } else { cut.to_image(&mid)? };
    let matches: Vec<Value> = mid.iter().zip(&keep).map(|(m, &i)| json!({
        "x": (m[0] - (w / 2.0) as f32) as f64, "y": (m[1] - (h / 2.0) as f32) as f64, "w": tw, "h": th,
        "score": r(scores[i] as f64, 4)})).collect();
    let score = if keep.is_empty() { 0.0 } else { np::mean(&keep.iter().map(|&i| scores[i] as f64).collect::<Vec<_>>()) };
    Ok(ToolResult::new(t, verdict(ok), score).values(json!({"count": n, "expected": expect, "matches": matches}))
        .draw(gr).cut(&cut).why(miscount(ok, n, expect)))
}
fn miscount(ok: bool, n: usize, e: Option<&Value>) -> String {
    if ok { String::new() } else { format!("found {n}, expected {}", e.map_or("None".into(), py::str_of)) }
}

pub fn count_blob(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let cut = t.crop(img, c.fx())?;
    let ch = match t.p.word("space", "gray") {
        "hsv_v" => ops::cvt(&cut.patch, ops::BGR2HSV)?.plane(2),
        "hsv_s" => ops::cvt(&cut.patch, ops::BGR2HSV)?.plane(1),
        _ => ops::gray(&cut.patch)?,
    };
    let mut m = match t.p.raw("threshold") {
        Some(v) if v.as_str() != Some("otsu") => ops::threshold(&ch, py::int(v)? as f64, 255.0, ops::THRESH_BINARY)?.1,
        _ => ops::threshold(&ch, 0.0, 255.0, ops::THRESH_OTSU)?.1,
    };
    if t.p.yes("invert", false) {
        m = ops::not(&m)?;
    }
    let k = t.p.whole("open_px", 3)?;
    if k > 0 {
        m = ops::morph(&m, ops::OPEN, &ops::ones(k as usize), 1)?;
    }
    if c.want_records {
        c.record(t, "LastRun.BlobImage", ops::cvt(&m, ops::GRAY2BGR)?);
    }
    let found = ops::components(&m)?;
    let (lo, hi) = (t.p.num("min_area", 30.0)?, t.p.num("max_area", 1e9)?);
    let mut blobs: Vec<Blob> = found.stats.iter().zip(&found.centres).skip(1)
        .filter(|(s, _)| (lo..=hi).contains(&(s[4] as f64)))
        .map(|(s, q)| Blob {
            x: s[0] as i64 + cut.ox, y: s[1] as i64 + cut.oy, w: s[2] as i64, h: s[3] as i64, area: s[4] as i64,
            cx: q[0] + cut.ox as f64, cy: q[1] + cut.oy as f64,
        }).collect();
    let row = t.p.whole("row_tol", 20)?.max(1);
    blobs.sort_by_key(|b| (b.y.div_euclid(row), b.x));
    let expect = t.p.given("expect_count");
    let n = blobs.len();
    let ok = expect.map_or(Ok(true), |e| py::int(e).map(|e| e == n as i64))?;
    let mut g = t.outline(c.fx(), verdict(ok))?;
    let mut list = vec![];
    for (i, b) in blobs.iter().enumerate() {
        let (x, y) = (b.x as f64, b.y as f64);
        g.push(Graphic::new("rect", vec![[x, y], [x + b.w as f64, y + b.h as f64]], "pass", (i + 1).to_string()));
        list.push(json!({"x": b.x, "y": b.y, "w": b.w, "h": b.h, "area": b.area, "cx": b.cx, "cy": b.cy}));
    }
    c.share.insert(t.id.clone(), Shared::Blobs(blobs));
    Ok(ToolResult::new(t, verdict(ok), ok as i32 as f64).values(json!({"count": n, "expected": expect, "blobs": list}))
        .draw(g).cut(&cut).why(miscount(ok, n, expect)))
}

// ---------------------------------------------------------------- taught pictures
/// A check's OK or NG picture, as the patch its region holds.
struct Example {
    ng: bool,
    path: PathBuf,
    patch: Mat,
    /// the whole picture, small
    thumb: Mat,
}
type Examples = Arc<Vec<Example>>;
type Decoded = Arc<OnceLock<Option<(Mat, Mat)>>>;
type FileKey = (String, u64, Option<SystemTime>);
static EXAMPLES: Mutex<Option<HashMap<String, Examples>>> = Mutex::new(None);
static PICTURES: Mutex<Option<HashMap<FileKey, Decoded>>> = Mutex::new(None);

/// How much closer to an NG picture than to every good one a part must be.
const NG_MARGIN: f64 = 0.03;

pub fn thumb(m: &Mat) -> PyResult<Mat> {
    Ok(ops::resize(&ops::gray(m)?, 64, 48, ops::AREA)?.to_f32())
}
/// The same picture is under every check of a job: decoded once for all, even
/// when several ask at the same moment.
fn picture(p: &Path) -> Option<(Mat, Mat)> {
    let st = std::fs::metadata(p).ok()?;
    let key = (p.file_name()?.to_string_lossy().into_owned(), st.len(), st.modified().ok());
    let cell = {
        let mut all = PICTURES.lock().unwrap_or_else(|e| e.into_inner());
        all.get_or_insert_default().entry(key).or_default().clone()
    };
    cell.get_or_init(|| {
        let m = imio::imread(p, ops::IMREAD_COLOR)?;
        let t = thumb(&m).ok()?;
        Some((m, t))
    }).clone()
}
/// The decoded pictures let go after a run; the patches stay.
pub fn release_pictures() {
    *PICTURES.lock().unwrap_or_else(|e| e.into_inner()) = None;
}
fn taught_files(base: &Path) -> Vec<(bool, PathBuf, Option<SystemTime>)> {
    let mut out = vec![];
    for (ng, label) in [(false, "ok"), (true, "ng")] {
        let mut v: Vec<PathBuf> = std::fs::read_dir(base.join(label)).into_iter().flatten().flatten().map(|e| e.path())
            .filter(|p| {
                let name = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
                !name.starts_with('.')
                    && [".png", ".jpg", ".jpeg", ".avif", ".bmp", ".tif", ".tiff"].iter().any(|e| name.ends_with(e))
            }).collect();
        v.sort();
        out.extend(v.into_iter().filter_map(|p| {
            let m = std::fs::metadata(&p).ok()?.modified().ok();
            Some((ng, p, m))
        }));
    }
    out
}
fn examples(folder: &str, id: &str, roi: [i64; 4], tpl: &Mat, angle: f64) -> PyResult<Examples> {
    if folder.is_empty() {
        return Ok(Arc::default());
    }
    let base = Path::new(folder).join("training").join(id);
    let files = taught_files(&base);
    if files.is_empty() {
        return Ok(Arc::default());
    }
    let key = format!("{base:?}{roi:?}{angle:.3}{:?}{files:?}", (tpl.rows(), tpl.cols()));
    let lock = || EXAMPLES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = lock().as_ref().and_then(|m| m.get(&key)) {
        return Ok(e.clone());
    }
    let paths: Vec<&PathBuf> = files.iter().map(|f| &f.1).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        let (next, paths) = (&next, &paths);
        for _ in 0..paths.len().min(8) {
            s.spawn(move || {
                while let Some(p) = paths.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    picture(p);
                }
            });
        }
    });
    let [x, y, w, h] = roi;
    let (th, tw) = (tpl.rows() as i64, tpl.cols() as i64);
    let margin = (0.5 * w.max(h) as f64).max(30.0) as i64;
    let mut out = vec![];
    for (ng, path, _) in files {
        let Some((m, small)) = picture(&path) else { continue };
        let turned = angle.abs() > 1e-6;
        let at = |v: i64| if turned { v - margin } else { (v - margin).max(0) };
        let (x0, y0) = (at(x), at(y));
        let win = upright(&m, roi, angle, margin)?;
        let (wh, ww) = (win.rows() as i64, win.cols() as i64);
        if wh < th || ww < tw {
            continue;
        }
        let textured = np::std_u8(tpl) >= 1e-6;
        let q = ops::min_max(&ops::match_template(&win, tpl, if textured { ops::TM_CCOEFF_NORMED } else { ops::TM_SQDIFF })?)?;
        let mut at = if textured { q.max_at } else { q.min_at }.map(i64::from);
        if textured && q.max < 0.5 {
            // nothing like the part here: what sits where it belongs
            at = [(x - x0).min(ww - tw).max(0), (y - y0).min(wh - th).max(0)];
        }
        let patch = win.slice(at[1], at[1] + th, at[0], at[0] + tw).deep();
        out.push(Example { ng, path, patch, thumb: small });
    }
    let out = Arc::new(out);
    let mut m = lock();
    let m = m.get_or_insert_default();
    if m.len() > 4000 {
        m.clear();
    }
    m.insert(key, out.clone());
    Ok(out)
}

/// How well a patch fits at its best place in the window, and that place.
fn best_fit(win: &Mat, patch: &Mat) -> PyResult<(f64, Option<Mat>)> {
    let (h, w) = (patch.rows() as i64, patch.cols() as i64);
    if (win.rows() as i64) < h || (win.cols() as i64) < w || patch.is_empty() {
        return Ok((0.0, None));
    }
    let plain = np::std_u8(patch) < 4.0;
    let q = ops::min_max(&ops::match_template(win, patch, if plain { ops::TM_SQDIFF } else { ops::TM_CCOEFF_NORMED })?)?;
    let (sim, at) = if plain { (likeness(q.min, w * h), q.min_at) } else { (q.max, q.max_at) };
    let [x, y] = at.map(i64::from);
    Ok((sim, Some(win.slice(y, y + h, x, x + w))))
}
/// How many NG examples of a check look just like the good reference in its
/// region: each rejects only that very picture.
pub fn ng_like_reference(folder: &str, id: &str, roi: [i64; 4], angle: f64, reference: &Mat) -> PyResult<usize> {
    let tpl = upright(reference, roi, angle, 0)?;
    let mut n = 0;
    for e in examples(folder, id, roi, &tpl, angle)?.iter().filter(|e| e.ng) {
        let plain = np::std_u8(&e.patch) < 1e-6 || np::std_u8(&tpl) < 1e-6;
        let q = ops::min_max(&ops::match_template(&e.patch, &tpl, if plain { ops::TM_SQDIFF } else { ops::TM_CCOEFF_NORMED })?)?;
        let sim = if plain { likeness(q.min, roi[2] * roi[3]) } else { q.max };
        n += usize::from(sim >= 0.97);
    }
    Ok(n)
}
/// A plain region has no pattern: how near the brightness is, 64 grey levels
/// off scoring nothing.
fn likeness(sq: f64, n: i64) -> f64 {
    (1.0 - (sq.max(0.0) / n as f64).sqrt() / 64.0).max(0.0)
}
fn stem(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

pub fn presence(t: &Tool, img: &Mat, fx: Option<&Mat3>, c: &Ctx) -> PyResult<ToolResult> {
    let (Some(reference), Some(roi)) = (c.reference.as_ref(), t.roi) else {
        return Ok(ToolResult::error(t, "roi and reference required"));
    };
    let [x, y, w, h] = roi;
    let ri = roi.map(|v| v as i64);
    let tpl = upright(reference, ri, t.angle, 0)?;
    let pad = t.p.whole("search_pad", 15)?;
    let pf = pad as f64;
    let cut = t.crop_as(img, fx, Some([x - pf, y - pf, w + 2.0 * pf, h + 2.0 * pf]), &t.shape)?;
    let g = ops::gray(&cut.patch)?;
    // where the part belongs in the window
    let home = match (cut.m, t.mapped_roi(fx)?) {
        (None, Some([ex, ey, ..])) => [(ex - cut.ox) as f64, (ey - cut.oy) as f64],
        _ => [pf, pf],
    };
    if (g.rows() as f64) < h || (g.cols() as f64) < w {
        return Ok(ToolResult::error(t, "search window too small").cut(&cut));
    }
    let texture = np::std_u8(&tpl);
    let plain = texture < t.p.num("min_texture", 4.0)?;
    let q = ops::min_max(&ops::match_template(&g, &tpl, if plain { ops::TM_SQDIFF } else { ops::TM_CCOEFF_NORMED })?)?;
    let (mut mx, loc, mode) = if plain {
        ((1.0 - (q.min.max(0.0) / (w * h)).sqrt() / 64.0).max(0.0), q.min_at, "brightness")
    } else {
        (q.max, q.max_at, "pattern")
    };
    let loc = loc.map(f64::from);
    let thr = t.p.num("min_score", 0.65)?;
    let mut ok = mx >= thr;
    let (mut ok_best, mut ng_best, mut ng_path, mut same_ng) = (mx, 0.0, PathBuf::new(), None);
    let taught = examples(&c.folder, &t.id, ri, &tpl, t.angle)?;
    let has_ng = taught.iter().any(|e| e.ng);
    let mine = if has_ng {
        Some(match c.thumb.get() {
            Some(m) => m.clone(),
            None => {
                let m = thumb(img)?;
                c.thumb.get_or_init(|| m).clone()
            }
        })
    } else {
        None
    };
    // a part that already passes, with no NG picture to weigh it against,
    // passes whatever its good pictures say
    let need_ok = !(mx >= thr && !has_ng);
    for e in taught.iter().filter(|e| e.ng || need_ok) {
        let (sim, region) = best_fit(&g, &e.patch)?;
        if !e.ng {
            ok_best = ok_best.max(sim);
            continue;
        }
        if sim > ng_best {
            (ng_best, ng_path) = (sim, e.path.clone());
        }
        if let (Some(q), Some(m)) = (region, &mine) {
            // the very picture that was labelled NG, or a still re-shot of it
            let d: Vec<f32> = e.thumb.to_vec::<f32>().iter().zip(m.to_vec::<f32>()).map(|(a, b)| (a - b).abs()).collect();
            if np::mean(&d) < 1.0 {
                let (a, b) = (q.to_vec::<u8>(), e.patch.to_vec::<u8>());
                let far = a.iter().zip(&b).filter(|(a, b)| a.abs_diff(**b) > 30).count();
                if (far as f64 / a.len() as f64) < 0.01 {
                    same_ng = Some(e.path.clone());
                }
            }
        }
    }
    let mut why = if ok { String::new() } else { format!("match {mx:.2} below {thr}", thr = py::float_str(thr)) };
    if !taught.is_empty() {
        ok = ok_best >= thr;
        why = if ok { String::new() } else { format!("match {ok_best:.2} below {}", py::float_str(thr)) };
        let mut like_ng = true;
        if let Some(p) = &same_ng {
            why = format!("this is the picture of NG example {}", stem(p));
        } else if ng_best > ok_best + NG_MARGIN {
            why = format!("looks like NG example {} ({ng_best:.2}) more than a good part ({ok_best:.2})", stem(&ng_path));
        } else {
            like_ng = false;
        }
        ok &= !like_ng;
        mx = if like_ng { ok_best.min((1.0 - ng_best).max(0.0)) } else { ok_best };
    }
    let (th, tw) = (tpl.rows() as f64, tpl.cols() as f64);
    let shift = (loc[0] - home[0]).hypot(loc[1] - home[1]);
    let mut seat = Map::new();
    let mut changed = None;
    let ends = cut.to_image(&[pt(home[0] + tw / 2.0, home[1] + th / 2.0), pt(loc[0] + tw / 2.0, loc[1] + th / 2.0)])?;
    let (a, b) = (ends[0], ends[1]);
    if ok && t.p.yes("check_seated", false) {
        let bad;
        (seat, changed, bad) = seated(t, &g, &tpl, loc, shift, &taught)?;
        seat.insert("seat_at".into(), json!([r(a[0] as f64, 1), r(a[1] as f64, 1)]));
        seat.insert("seat_move".into(), json!([r((b[0] - a[0]) as f64, 2), r((b[1] - a[1]) as f64, 2)]));
        if !bad.is_empty() {
            ok = false;
            why = bad;
        }
    }
    let st = verdict(ok);
    let (dx, dy) = ((b[0] - a[0]) as f64, (b[1] - a[1]) as f64);
    let mut gr = t.outline(fx, st)?;
    gr.iter_mut().flat_map(|g| &mut g.points).for_each(|p| *p = [p[0] + dx, p[1] + dy]);
    if let Some(m) = changed {
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        for yy in 0..m.rows() {
            for (xx, _) in m.row::<u8>(yy).iter().enumerate().filter(|(_, v)| **v > 0) {
                (x0, y0, x1, y1) = (x0.min(xx), y0.min(yy), x1.max(xx + 1), y1.max(yy + 1));
            }
        }
        if x1 > 0 {
            let p = |u: usize, v: usize| pt(loc[0] + u as f64, loc[1] + v as f64);
            let q = cut.to_image(&[p(x0, y0), p(x1, y0), p(x1, y1), p(x0, y1)])?;
            gr.push(Graphic::new("poly", crate::base::wide(&q), "fail", ""));
        }
    }
    if gr.is_empty() {
        let (lx, ly) = (loc[0] + cut.ox as f64, loc[1] + cut.oy as f64);
        gr.push(Graphic { role: "region", ..Graphic::new("rect", vec![[lx, ly], [lx + w, ly + h]], st, "") });
    }
    let mut v = json!({"match": r(mx, 4), "mode": mode, "texture": r(texture, 1), "shift_px": r(shift, 2)});
    for (k, x) in seat {
        v[k] = x;
    }
    if !taught.is_empty() {
        v["good_match"] = r(ok_best, 4);
        v["ng_match"] = r(ng_best, 4);
        v["examples_ok"] = taught.iter().filter(|e| !e.ng).count().into();
        v["examples_ng"] = taught.iter().filter(|e| e.ng).count().into();
    }
    Ok(ToolResult::new(t, st, mx).values(v).draw(gr).cut(&cut).why(why))
}

type Seat = (Map<String, Value>, Option<Mat>, String);
/// Does the part sit where and as it should: how far it moved, and the
/// largest patch of it that looks different.
fn seated(t: &Tool, g: &Mat, tpl: &Mat, loc: [f64; 2], shift: f64, taught: &[Example]) -> PyResult<Seat> {
    let or0 = |k: &str, d: f64| t.p.raw(k).map_or(Ok(d), |v| if truthy(Some(v)) { py::float(v) } else { Ok(0.0) });
    let mut out = Map::new();
    let most = or0("max_shift", 3.0)?;
    let mut moved = String::new();
    if most > 0.0 {
        out.insert("shift_limit_px".into(), r(most, 2));
        if shift > most {
            moved = format!("found {shift:.1} px from its place (allowed {most:.1}) - lifted, turned or not on its pads?");
            out.insert("shift_over".into(), true.into());
        }
    }
    let mut limit = or0("max_change", 4.0)? / 100.0;
    if limit <= 0.0 {
        return Ok((out, None, moved));
    }
    let level = match or0("change_level", CHANGE_LEVEL)? {
        0.0 => CHANGE_LEVEL,
        v => v,
    };
    let (x, y) = (loc[0] as i64, loc[1] as i64);
    let found = g.slice(y, y + tpl.rows() as i64, x, x + tpl.cols() as i64);
    let (share, mask) = change_share(&found, tpl, level)?;
    let mut good: Option<f64> = None;
    for e in taught.iter().filter(|e| !e.ng && e.patch.same_shape(tpl)) {
        let v = change_share(&e.patch, tpl, level)?.0;
        good = Some(good.map_or(v, |g| g.max(v)));
    }
    if let Some(g) = good {
        limit = limit.max(1.5 * g + 0.015);
    }
    out.insert("changed_pct".into(), r(100.0 * share, 1));
    out.insert("change_limit_pct".into(), r(100.0 * limit, 1));
    if let Some(g) = good {
        out.insert("good_changed_pct".into(), r(100.0 * g, 1));
    }
    if share > limit {
        let why = format!("{:.0} % of the part looks different from the reference (allowed {:.0} %) - lifted, tilted or solder missing?",
                          100.0 * share, 100.0 * limit);
        return Ok((out, mask, why));
    }
    Ok((out, None, moved))
}
