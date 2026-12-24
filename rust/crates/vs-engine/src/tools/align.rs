//! Finding the part. Every later region is placed from what this says, so a
//! doubtful answer is refused rather than published.
//!
//! `features` follows any shift and turn; `template` suits a region too plain
//! for features; `auto` tries them in that order.
use crate::base::{pt, top2, verdict, wide, Ctx, Graphic, Tool, ToolResult};
use crate::py::{r, Settings};
use crate::PyResult;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex};
use vs_cv::ops::{self, Affine, Mat3, Pt};
use vs_cv::{np, Mat};

type Pose = [[f32; 3]; 3];
/// x0, y0, x1, y1
type Window = [i64; 4];

#[derive(Default)]
struct Search {
    /// how far the best place stands above the strongest rival
    margin: Option<f64>,
    inliers: usize,
}
fn wider(m: &Pose) -> Mat3 {
    m.map(|q| q.map(f64::from))
}
fn mul(a: &Mat3, b: &Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
fn shift(x: f64, y: f64) -> Mat3 {
    [[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]]
}
fn grow(s: f64) -> Mat3 {
    [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]]
}
fn degrees(m: &Pose) -> f64 {
    (m[1][0].atan2(m[0][0]) * (180.0 / std::f32::consts::PI)) as f64
}

pub fn run(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let Some(reference) = c.reference.clone() else {
        return Ok(ToolResult::error(t, "no reference image loaded for this project"));
    };
    let mut method = t.p.word("method", "template").to_string();
    let min_score = t.p.num("min_score", 0.6)?;
    let mut s = Search::default();
    let (pose, score) = match locate(t, &reference, img, min_score, &mut method, &mut s) {
        Ok(v) => v,
        Err(e) => return Ok(ToolResult::error(t, e.msg)),
    };
    let features = method == "features";
    let need = t.p.whole("min_inliers", 12)?;
    let mut ok = pose.is_some() && score >= min_score;
    let mut why = if pose.is_none() && features && (s.inliers as i64) < need {
        format!("part not found - only {} matching points agree on a position (needs {need}). \
                 Move or enlarge the region onto a part of the product with more detail.", s.inliers)
    } else if ok {
        String::new()
    } else {
        format!("no match above {min_score:.2} (best {score:.2})")
    };
    // a good score says the feature matched, not that it appears only once
    let least = t.p.num("min_uniqueness", 0.06)?;
    if let Some(m) = s.margin.filter(|m| ok && *m < least) {
        ok = false;
        why = format!("match is not unique - the fixture feature appears more than once (margin {m:.3}, needs {least:.3}). \
                       Enlarge the region or move it onto something that appears only once on the part.");
    }
    let mut board = None;
    if let (true, Some(m)) = (ok, &pose) {
        c.fixture = Some(Arc::new(wider(m)));
        if t.p.yes("board_fit", true) {
            // when it cannot be fitted, the fixture alone still holds
            board = board_fit(t, &reference, img, &wider(m), c).unwrap_or_else(|e| Some(json!({"error": e.msg})));
        }
    }
    let at = |k: usize| pose.map_or(0.0, |m| m[k][2] as f64);
    let mut g = vec![];
    if let Some(m) = &pose {
        let (h, w) = (reference.rows() as f64, reference.cols() as f64);
        let q = ops::through_affine(&[pt(0.0, 0.0), pt(w, 0.0), pt(w, h), pt(0.0, h)], &top2(&wider(m)))?;
        g.push(Graphic::new("poly", wide(&q), verdict(ok), "fixture"));
    }
    let mut v = json!({
        "shift_x_px": r(at(0), 2), "shift_y_px": r(at(1), 2),
        "angle_deg": r(pose.as_ref().map_or(0.0, degrees), 3),
        "uniqueness": s.margin.map_or(Value::Null, |m| r(m, 3)),
        "inliers": if features { json!(s.inliers) } else { Value::Null },
        "method": method,
        "matrix": pose.filter(|_| ok).map(|m| json!([m[0], m[1]].map(|q| q.map(|v| r(v as f64, 6))))),
    });
    if let Some(b) = board {
        v["board"] = b;
    }
    Ok(ToolResult::new(t, verdict(ok), score).values(v).draw(g).why(why))
}

type Located = (Option<Pose>, f64);
fn locate(t: &Tool, reference: &Mat, img: &Mat, min: f64, method: &mut String, s: &mut Search) -> PyResult<Located> {
    let (rg, ig) = (ops::gray(reference)?, ops::gray(img)?);
    match method.as_str() {
        "auto" => {
            let (m, score) = features(t, &rg, &ig, s)?;
            *method = "features".into();
            if m.is_some() && score >= min {
                return Ok((m, score));
            }
            let (m2, score2) = template(t, &rg, &ig, s)?;
            if m2.is_some() && score2 > if m.is_some() { score } else { -1.0 } {
                *method = "template".into();
                return Ok((m2, score2));
            }
            s.margin = None;
            Ok((m, score))
        }
        "features" => features(t, &rg, &ig, s),
        _ => template(t, &rg, &ig, s),
    }
}

// ---------------------------------------------------------------- the whole board
const GRID: i64 = 6;
const PATCH: i64 = 96;
const REACH: i64 = 32;

struct Patch {
    x: i64,
    y: i64,
    picture: Mat,
}
type Cache<K, V> = Mutex<Option<HashMap<K, Arc<V>>>>;
fn cached<K: Hash + Eq, V>(all: &Cache<K, V>, key: K, most: usize, make: impl FnOnce() -> PyResult<V>) -> PyResult<Arc<V>> {
    let lock = || all.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(v) = lock().as_ref().and_then(|m| m.get(&key)) {
        return Ok(v.clone());
    }
    let v = Arc::new(make()?);
    let mut m = lock();
    let m = m.get_or_insert_default();
    if m.len() > most {
        m.clear();
    }
    m.insert(key, v.clone());
    Ok(v)
}
/// Which picture this is, whatever memory it lies in.
fn print(m: &Mat) -> (usize, usize, u32) {
    let mut h = crc32fast::Hasher::new();
    (0..m.rows()).for_each(|y| h.update(m.row::<u8>(y)));
    (m.rows(), m.cols(), h.finalize())
}

/// The reference area the job's checks look at.
fn board_area(t: &Tool, c: &Ctx, h: i64, w: i64) -> Option<Window> {
    let b: Vec<[f64; 4]> = c.tools.iter().filter(|q| q.id != t.id && q.enabled && q.ty != "align").filter_map(|q| q.roi).collect();
    if b.is_empty() {
        return None;
    }
    let lo = |k: usize| b.iter().map(|q| q[k]).fold(f64::INFINITY, f64::min) as i64;
    let hi = |k: usize| b.iter().map(|q| q[k] + q[k + 2]).fold(f64::NEG_INFINITY, f64::max) as i64;
    let a = [lo(0).max(0), lo(1).max(0), hi(0).min(w), hi(1).min(h)];
    (a[2] > a[0] && a[3] > a[1]).then_some(a)
}
/// Places to look for over the area: each grid cell's most detailed spot,
/// unless it looks the same a few pixels away.
fn patches(g: &Mat, area: Window) -> PyResult<Vec<Patch>> {
    let [x0, y0, x1, y1] = area;
    let k = 4;
    let small = ops::rescale(&g.slice(y0, y1, x0, x1), 1.0 / k as f64, ops::AREA)?;
    let detail = ops::min_eigen(&small, 5)?;
    let (gh, gw) = (detail.rows() as i64, detail.cols() as i64);
    let (h, w) = (g.rows() as i64, g.cols() as i64);
    let edge = PATCH / 2 + REACH;
    let mut out = vec![];
    for (gy, gx) in (0..GRID).flat_map(|y| (0..GRID).map(move |x| (y, x))) {
        let (a, b) = (gy * gh / GRID, (gy + 1) * gh / GRID);
        let (c, e) = (gx * gw / GRID, (gx + 1) * gw / GRID);
        if b <= a || e <= c {
            continue;
        }
        let at = np::argmax(&detail.slice(a, b, c, e).to_vec::<f32>()) as i64;
        let (x, y) = (x0 + (c + at % (e - c)) * k, y0 + (a + at / (e - c)) * k);
        if !(edge..w - edge).contains(&x) || !(edge..h - edge).contains(&y) {
            continue;
        }
        let half = PATCH / 2;
        let picture = g.slice(y - half, y + half, x - half, x + half);
        if np::std_u8(&picture) < 8.0 {
            continue;
        }
        let near = ops::match_template(&g.slice(y - edge, y + edge, x - edge, x + edge), &picture, ops::TM_CCOEFF_NORMED)?;
        if hide(near, REACH - 4, REACH + 5, REACH - 4, REACH + 5) > 0.8 {
            continue;
        }
        out.push(Patch { x, y, picture });
    }
    Ok(out)
}
/// The best score outside a box.
fn hide(m: Mat, y0: i64, y1: i64, x0: i64, x1: i64) -> f64 {
    let (x0, x1) = (x0.max(0) as usize, (x1.max(0) as usize).min(m.cols()));
    let mut top = f32::NEG_INFINITY;
    for y in 0..m.rows() {
        let row = m.row::<f32>(y);
        let inside = (y0..y1).contains(&(y as i64)) && x0 < x1;
        let parts = if inside { [&row[..x0], &row[x1..]] } else { [row, &[]] };
        top = parts.into_iter().flatten().fold(top, |t, v| t.max(*v));
        if inside {
            top = top.max(-1.0);
        }
    }
    top as f64
}

/// The board's own map from places all over it. The fixture is measured over
/// its small region: far from it, its turn and scale are a few pixels off,
/// and a board tilted towards the camera is not even turned flat.
fn board_fit(t: &Tool, reference: &Mat, img: &Mat, m: &Mat3, c: &mut Ctx) -> PyResult<Option<Value>> {
    static CACHE: Cache<((usize, usize, u32), Window), Vec<Patch>> = Mutex::new(None);
    let (rg, ig) = (ops::gray(reference)?, ops::gray(img)?);
    let Some(area) = board_area(t, c, rg.rows() as i64, rg.cols() as i64) else { return Ok(None) };
    let (ax, ay) = ((area[2] - area[0]) as f64, (area[3] - area[1]) as f64);
    let [_, _, fw, fh] = t.roi.unwrap_or([0.0, 0.0, 1.0, 1.0]);
    if ax.max(ay) < 3.0 * fw.max(fh) {
        return Ok(None); // the checks sit by the fixture
    }
    let (half, reach) = (PATCH as f64 / 2.0, REACH as f64);
    let (mut src, mut dst): (Vec<Pt>, Vec<Pt>) = Default::default();
    let side = (PATCH + 2 * REACH) as i32;
    for p in cached(&CACHE, (print(&rg), area), 16, || patches(&rg, area))?.iter() {
        let (x, y) = (p.x as f64, p.y as f64);
        let a = top2(&mul(m, &shift(x - half - reach, y - half - reach)));
        let win = ops::warp_affine(&ig, &a, side, side, ops::LINEAR | ops::WARP_INVERSE, ops::BORDER_CONSTANT)?;
        let near = ops::match_template(&win, &p.picture, ops::TM_CCOEFF_NORMED)?;
        let q = ops::min_max(&near)?;
        if q.max < 0.7 {
            continue;
        }
        let [sx, sy] = subpixel(&near, q.max_at);
        let v = [x + sx - reach, y + sy - reach];
        src.push(pt(x, y));
        dst.push(pt(m[0][0] * v[0] + m[0][1] * v[1] + m[0][2], m[1][0] * v[0] + m[1][1] * v[1] + m[1][2]));
    }
    let n = src.len();
    if n < 8 {
        return Ok(Some(json!({"points": n, "used": false})));
    }
    let Some((hm, mask)) = ops::homography(&src, &dst, 2.0)? else {
        return Ok(Some(json!({"points": n, "used": false})));
    };
    let inliers = mask.iter().filter(|v| **v).count();
    let unused = || Ok(Some(json!({"points": n, "inliers": inliers, "used": false})));
    if inliers < (n / 2).max(8) {
        return unused();
    }
    // not spread over the area, the map is a guess beyond its places
    let spread = |k: usize| {
        let v = src.iter().zip(&mask).filter(|(_, m)| **m).map(|(p, _)| p[k]);
        v.clone().fold(f32::NEG_INFINITY, f32::max) - v.fold(f32::INFINITY, f32::min)
    };
    if spread(0) < (0.5 * ax) as f32 || spread(1) < (0.5 * ay) as f32 {
        return unused();
    }
    let by_fixture = |p: &Pt| [0, 1].map(|k| m[k][0] * p[0] as f64 + m[k][1] * p[1] as f64 + m[k][2]);
    let a = area.map(|v| v as f64);
    let ends = [pt(a[0], a[1]), pt(a[2], a[1]), pt(a[2], a[3]), pt(a[0], a[3])];
    let moved = ops::through(&ends, &hm)?.iter().zip(&ends).map(|(q, p)| {
        let f = by_fixture(p);
        (q[0] as f64 - f[0]).hypot(q[1] as f64 - f[1])
    }).fold(0.0, f64::max);
    if moved > 3.0 * reach {
        return unused();
    }
    let fit = ops::through(&src, &hm)?;
    let left: Vec<f32> = (0..n).filter(|i| mask[*i]).map(|i| (fit[i][0] - dst[i][0]).hypot(fit[i][1] - dst[i][1])).collect();
    let was: Vec<f64> = src.iter().zip(&dst).map(|(p, d)| {
        let f = by_fixture(p);
        (f[0] - d[0] as f64).hypot(f[1] - d[1] as f64)
    }).collect();
    if let Some(f) = &c.fixture {
        c.board_map = Some((f.clone(), hm));
    }
    Ok(Some(json!({"points": n, "inliers": inliers, "used": true, "fit_px": r(np::median_f32(&left) as f64, 2),
                   "fixture_px": r(np::median_f64(&was), 2), "correction_px": r(moved, 1)})))
}

// ---------------------------------------------------------------- by template
fn or_whole(t: &Tool, g: &Mat) -> [f64; 4] {
    t.roi.unwrap_or([0.0, 0.0, g.cols() as f64, g.rows() as f64])
}
fn template(t: &Tool, rg: &Mat, ig: &Mat, s: &mut Search) -> PyResult<Located> {
    let (h_all, w_all) = (rg.rows() as i64, rg.cols() as i64);
    let [x, y, w, h] = or_whole(t, rg);
    let (x, y) = ((x as i64).max(0), (y as i64).max(0));
    let w = (w.min((w_all - x) as f64) as i64).max(8);
    let h = (h.min((h_all - y) as f64) as i64).max(8);
    let tpl = rg.slice(y, y + h, x, x + w);
    let (lo, hi) = match t.p.raw("angle_range").filter(|v| crate::py::truthy(Some(v))) {
        Some(v) => {
            let end = |k: usize| v.get(k).map_or_else(|| Err(crate::PyErr::new("IndexError", "list index out of range")), crate::py::float);
            (end(0)?, end(1)?)
        }
        None => (0.0, 0.0),
    };
    let fine = match t.p.num("angle_step", 1.0)? {
        0.0 => 1.0,
        v => v,
    };
    let coarse = fine.max((hi - lo) / 16.0);
    let sweep = || np::arange(lo, hi + 1e-9, coarse);
    let around = |a: f64| -> Vec<f64> {
        np::arange(a - coarse, a + coarse + 1e-9, fine).into_iter().filter(|v| lo - 1e-9 <= *v && *v <= hi + 1e-9).collect()
    };
    let mut margin = None;
    let best = if (hi - lo).abs() < 1e-9 {
        search(&tpl, ig, &[lo], &mut margin)?
    } else if t.p.yes("pyramid", true) {
        // the angle first, on a half-size pair: four times cheaper
        let small = ops::rescale(&tpl, 0.5, ops::AREA)?;
        let a = if small.rows().min(small.cols()) >= 8 {
            search(&small, &ops::rescale(ig, 0.5, ops::AREA)?, &sweep(), &mut margin)?.map_or(0.0, |b| b.angle)
        } else {
            0.0
        };
        let mut near = around(a);
        if near.is_empty() {
            near.push(a);
        }
        search(&tpl, ig, &near, &mut margin)?
    } else {
        let mut best = search(&tpl, ig, &sweep(), &mut margin)?;
        if let Some(b) = &best {
            let again = search(&tpl, ig, &around(b.angle), &mut margin)?;
            if again.as_ref().is_some_and(|a| a.score > b.score) {
                best = again;
            }
        }
        best
    };
    let Some(b) = best else { return Ok((None, 0.0)) };
    s.margin = margin;
    let (cx, cy) = (x as f64 + w as f64 / 2.0, y as f64 + h as f64 / 2.0);
    let (nx, ny) = (b.at[0] + w as f64 / 2.0, b.at[1] + h as f64 / 2.0);
    // turned about the region's middle, as OpenCV turned the template
    let (sa, ca) = b.angle.to_radians().sin_cos();
    let mut m = [[ca, sa, nx - (ca * cx + sa * cy)], [-sa, ca, ny - (-sa * cx + ca * cy)], [0.0, 0.0, 1.0]]
        .map(|q| q.map(|v| v as f32));
    if t.p.yes("refine", true) {
        // whichever explains the picture better
        if let Some(q) = refine(t, rg, ig, &m)? {
            if likeness(rg, ig, &q) >= likeness(rg, ig, &m) {
                m = q;
            }
        }
    }
    Ok((Some(m), b.score))
}

struct Best {
    at: [f64; 2],
    score: f64,
    angle: f64,
}
fn search(tpl: &Mat, img: &Mat, angles: &[f64], margin: &mut Option<f64>) -> PyResult<Option<Best>> {
    let (h, w) = (tpl.rows(), tpl.cols());
    *margin = None;
    let mut best: Option<Best> = None;
    if img.rows() < h || img.cols() < w {
        return Ok(None);
    }
    for &a in angles {
        let turned;
        let t = if a.abs() < 1e-9 { tpl } else {
            let m = ops::rotation(w as f64 / 2.0, h as f64 / 2.0, a);
            turned = ops::warp_affine(tpl, &m, w as i32, h as i32, ops::LINEAR, ops::BORDER_REPLICATE)?;
            &turned
        };
        let res = ops::match_template(img, t, ops::TM_CCOEFF_NORMED)?;
        let q = ops::min_max(&res)?;
        if q.max > best.as_ref().map_or(-1.0, |b| b.score) {
            best = Some(Best { at: subpixel(&res, q.max_at), score: q.max, angle: a });
            let (x, y) = (q.max_at[0] as i64, q.max_at[1] as i64);
            let (hw, hh) = (w as i64 / 2, h as i64 / 2);
            *margin = Some(q.max - hide(res, (y - hh).max(0), y + hh, (x - hw).max(0), x + hw));
        }
    }
    Ok(best)
}
/// The peak between pixels: whole ones would move every region by up to half.
fn subpixel(m: &Mat, at: [i32; 2]) -> [f64; 2] {
    let (x, y) = (at[0] as usize, at[1] as usize);
    let v = |y: usize, x: usize| m.at::<f32>(y, x);
    let peak = |a: f32, b: f32, c: f32| {
        let d = a - 2.0 * b + c;
        if d.abs() > 1e-12 { (0.5 * (a - c) / d).clamp(-1.0, 1.0) as f64 } else { 0.0 }
    };
    let inside = |k: usize, n: usize| k > 0 && k + 1 < n;
    [x as f64 + if inside(x, m.cols()) { peak(v(y, x - 1), v(y, x), v(y, x + 1)) } else { 0.0 },
     y as f64 + if inside(y, m.rows()) { peak(v(y - 1, x), v(y, x), v(y + 1, x)) } else { 0.0 }]
}

/// Correlation of two sets of brightness, their means taken off already.
fn alike(a: &[f32], b: &[f32], product: f32) -> Option<f64> {
    let size = |v: &[f32]| np::dot32(v, v).sqrt();
    let d = (size(a) * size(b)) as f64;
    (d > 1e-9).then(|| (product / d as f32) as f64)
}
/// The reference moved by `m` against the picture, both small.
fn likeness(rg: &Mat, ig: &Mat, m: &Pose) -> f64 {
    let f = || -> PyResult<f64> {
        let sc = (240.0 / ig.rows().max(ig.cols()) as f64).min(1.0);
        let mut a = [m[0], m[1]];
        a[0][2] *= sc as f32;
        a[1][2] *= sc as f32;
        let (rs, is) = (ops::rescale(rg, sc, ops::AREA)?, ops::rescale(ig, sc, ops::AREA)?);
        let a: Affine = a.map(|q| q.map(f64::from));
        let w = ops::warp_affine(&rs, &a, is.cols() as i32, is.rows() as i32, ops::LINEAR, ops::BORDER_CONSTANT)?;
        let (mut p, mut q): (Vec<f32>, Vec<f32>) = w.to_vec::<u8>().iter().zip(is.to_vec::<u8>()).filter(|(a, _)| **a > 0)
            .map(|(a, b)| (*a as f32, b as f32)).unzip();
        if p.len() < 50 {
            return Ok(-1.0);
        }
        for v in [&mut p, &mut q] {
            let mean = np::mean(v);
            v.iter_mut().for_each(|x| *x -= mean);
        }
        Ok(alike(&p, &q, np::dot32(&p, &q)).unwrap_or(-1.0))
    };
    f().unwrap_or(-1.0)
}
fn finite(w: [[f32; 3]; 2]) -> Option<Pose> {
    w.iter().flatten().all(|v| v.is_finite()).then_some([w[0], w[1], [0.0, 0.0, 1.0]])
}
/// The pose polished on brightness, on a small pair.
fn refine(t: &Tool, rg: &Mat, ig: &Mat, m: &Pose) -> PyResult<Option<Pose>> {
    let scale = (t.p.num("refine_size", 420.0)? / rg.rows().max(rg.cols()) as f64).min(1.0);
    let iters = t.p.whole("refine_iters", 30)? as i32;
    let f = || -> PyResult<Option<Pose>> {
        let mut w = [m[0], m[1]];
        let k = scale as f32;
        if scale >= 1.0 {
            return Ok(finite(ops::ecc(rg, ig, w, iters, 1e-5)?));
        }
        let (a, b) = (ops::rescale(rg, scale, ops::AREA)?, ops::rescale(ig, scale, ops::AREA)?);
        w[0][2] *= k;
        w[1][2] *= k;
        w = ops::ecc(&a, &b, w, iters, 1e-5)?;
        w[0][2] /= k;
        w[1][2] /= k;
        Ok(finite(w))
    };
    Ok(f().unwrap_or(None))
}

// ---------------------------------------------------------------- by features
/// Where the reference's features come from, and where they are looked for:
/// the region, and the region with room to move. A still background in the
/// whole picture would outvote a small part.
fn windows(t: &Tool, h: i64, w: i64) -> PyResult<(Window, Window)> {
    let Some(q) = t.roi else { return Ok(([0, 0, w, h], [0, 0, w, h])) };
    let [x, y, rw, rh] = q.map(|v| v as i64);
    let pad = match t.p.whole_or0("search_pad_px")? {
        0 => (0.35 * rw.max(rh) as f64) as i64,
        v => v,
    };
    Ok(([x.max(0), y.max(0), w.min(x + rw), h.min(y + rh)],
        [(x - pad).max(0), (y - pad).max(0), w.min(x + rw + pad), h.min(y + rh + pad)]))
}
fn cut(m: &Mat, w: &Window) -> Mat {
    m.slice(w[1], w[3], w[0], w[2])
}
type Found = (Vec<Pt>, Mat);
fn detect(g: &Mat, w: &Window, scale: f64, n: i32) -> PyResult<Found> {
    let mut m = cut(g, w);
    if scale < 1.0 {
        m = ops::rescale(&m, scale, ops::AREA)?;
    }
    let (p, d) = ops::sift(&m, n)?;
    let back = |v: f32, o: i64| v as f64 / scale + o as f64;
    Ok((p.iter().map(|q| pt(back(q[0], w[0]), back(q[1], w[1]))).collect(), d))
}
fn features(t: &Tool, rg: &Mat, ig: &Mat, s: &mut Search) -> PyResult<Located> {
    type Key = ((usize, usize, u32), Window, i64, u64);
    static CACHE: Cache<Key, Found> = Mutex::new(None);
    let n = t.p.whole("n_features", 2000)?;
    let most = n.max(1000) as i32;
    let (rw, iw) = windows(t, rg.rows() as i64, rg.cols() as i64)?;
    let long = (iw[2] - iw[0]).max(iw[3] - iw[1]).max(1);
    let scale = (t.p.num("feature_px", 1400.0)? / long as f64).min(1.0);
    // the reference is the same for every part: looked at once
    let taught = cached(&CACHE, (print(rg), rw, n, scale.to_bits()), 32, || detect(rg, &rw, scale, most))?;
    let seen = detect(ig, &iw, scale, most)?;
    s.inliers = 0;
    if taught.0.len() < 8 || seen.0.len() < 8 {
        return Ok((None, 0.0));
    }
    let (src, dst): (Vec<Pt>, Vec<Pt>) = ops::knn2(&taught.1, &seen.1)?.iter()
        .filter(|m| m.second.is_some_and(|b| (m.distance as f64) < 0.75 * b as f64))
        .map(|m| (taught.0[m.query], seen.0[m.train])).unzip();
    if src.len() < 8 {
        return Ok((None, 0.0));
    }
    let Some((a, mask)) = ops::affine_partial(&src, &dst, ops::RANSAC, 4.0)? else { return Ok((None, 0.0)) };
    s.inliers = mask.iter().filter(|v| **v).count();
    if (s.inliers as i64) < t.p.whole("min_inliers", 12)? {
        return Ok((None, 0.0));
    }
    let [a, b] = a.map(|q| q.map(|v| v as f32));
    let mut m = [a, b, [0.0, 0.0, 1.0]];
    let mut score = region_likeness(t, rg, ig, &m)?;
    if t.p.yes("refine", true) {
        if let Some(q) = refine_window(t, rg, ig, &m, &rw, &iw)? {
            let again = region_likeness(t, rg, ig, &q)?;
            if again >= score {
                (m, score) = (q, again);
            }
        }
    }
    Ok((Some(m), score))
}
/// How well the part found matches the reference, over the region alone.
fn region_likeness(t: &Tool, rg: &Mat, ig: &Mat, m: &Pose) -> PyResult<f64> {
    let (h_all, w_all) = (rg.rows() as i64, rg.cols() as i64);
    let [x, y, w, h] = or_whole(t, rg).map(|v| v as i64);
    let (x, y) = (x.max(0), y.max(0));
    let (w, h) = (w.min(w_all - x).max(8), h.min(h_all - y).max(8));
    let sc = (640.0 / w.max(h) as f64).min(1.0);
    let f = || -> PyResult<f64> {
        let [p, q] = ops::invert_affine(&top2(&wider(m)))?;
        let s = [[sc, 0.0, -x as f64 * sc], [0.0, sc, -y as f64 * sc], [0.0, 0.0, 1.0]];
        let a = top2(&mul(&s, &[p, q, [0.0, 0.0, 1.0]]));
        let (tw, th) = ((w as f64 * sc) as i32, (h as f64 * sc) as i32);
        let back = ops::warp_affine(ig, &a, tw, th, ops::AREA, ops::BORDER_CONSTANT)?;
        let taught = ops::resize(&rg.slice(y, y + h, x, x + w), tw, th, ops::AREA)?;
        let flat = |m: &Mat| {
            let mean = np::mean_u8(m) as f32;
            m.to_vec::<u8>().into_iter().map(|v| v as f32 - mean).collect::<Vec<f32>>()
        };
        let (a, b) = (flat(&taught), flat(&back));
        let product = np::sum(&a.iter().zip(&b).map(|(p, q)| p * q).collect::<Vec<f32>>());
        Ok(alike(&a, &b, product).map_or(0.0, |v| v.max(0.0)))
    };
    Ok(f().unwrap_or(0.0))
}
/// Polished within the region's windows alone.
fn refine_window(t: &Tool, rg: &Mat, ig: &Mat, m: &Pose, rw: &Window, iw: &Window) -> PyResult<Option<Pose>> {
    let (mut a, mut b) = (cut(rg, rw), cut(ig, iw));
    let long = a.rows().max(a.cols()).max(b.rows()).max(b.cols());
    let scale = (t.p.num("refine_size", 420.0)? / long as f64).min(1.0);
    let iters = t.p.whole("refine_iters", 30)? as i32;
    let (rx, ry, ix, iy) = (rw[0] as f64, rw[1] as f64, iw[0] as f64, iw[1] as f64);
    let (s, back) = (grow(scale), grow(1.0 / scale));
    let small = mul(&mul(&mul(&mul(&s, &shift(-ix, -iy)), &wider(m)), &shift(rx, ry)), &back);
    let f = || -> PyResult<[[f32; 3]; 2]> {
        if scale < 1.0 {
            a = ops::rescale(&a, scale, ops::AREA)?;
            b = ops::rescale(&b, scale, ops::AREA)?;
        }
        Ok(ops::ecc(&a, &b, top2(&small).map(|q| q.map(|v| v as f32)), iters, 1e-5)?)
    };
    let mut f = f;
    let Ok(w) = f() else { return Ok(None) };
    let w = [w[0].map(f64::from), w[1].map(f64::from), [0.0, 0.0, 1.0]];
    let out = mul(&mul(&mul(&mul(&shift(ix, iy), &back), &w), &s), &shift(-rx, -ry));
    Ok(finite(top2(&out).map(|q| q.map(|v| v as f32))))
}
