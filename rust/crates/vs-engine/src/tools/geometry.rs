//! Lines, circles, edge pairs and brightness. Many small calipers each find
//! an edge; the shape is fitted through those that agree.
use super::measure::{self, Edge};
use crate::base::{pt, verdict, wide, Ctx, Cut, Feature, Graphic, Tool, ToolResult, P64};
use crate::py::{self, r, Settings};
use crate::{plots, PyErr, PyResult};
use serde_json::{json, Value};
use std::f64::consts::PI;
use vs_cv::np::{self, Float};
use vs_cv::{ops, Mat};

/// The picture plane with the strongest edges: grey hides a green LED on a
/// green board.
fn plane(m: &Mat, channel: &str) -> PyResult<Mat> {
    if !m.is_colour() {
        return Ok(m.clone());
    }
    match channel {
        "grey" => return Ok(ops::gray(m)?),
        "blue" => return Ok(m.plane(0)),
        "green" => return Ok(m.plane(1)),
        "red" => return Ok(m.plane(2)),
        _ => {}
    }
    let mut best = ops::gray(m)?;
    let mut top = np::std_u8(&best);
    for k in 0..3 {
        let p = m.plane(k);
        let s = np::std_u8(&p);
        if s > top {
            (best, top) = (p, s);
        }
    }
    Ok(best)
}
/// The region as a box, smoothed, for tools that search outwards from its
/// middle: a round region's own rim would be an edge.
pub fn raw_plane(t: &Tool, img: &Mat, c: &Ctx) -> PyResult<Option<(Mat, Cut)>> {
    let cut = t.crop_box(img, c.fx())?;
    if cut.patch.is_empty() {
        return Ok(None);
    }
    let g = ops::gaussian(&plane(&cut.patch, t.p.word("channel", "auto"))?.to_f32(), 3, 3)?;
    Ok(Some((g, cut)))
}

fn slope(prof: &[f32], step: f64) -> PyResult<Vec<f32>> {
    let b = ops::gaussian(&Mat::from_slice(1, prof.len(), 1, prof), 1, 5)?.to_vec::<f32>();
    if b.len() < 2 {
        return Err(PyErr::value("Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required."));
    }
    Ok(np::gradient(&b).into_iter().map(|v| v / step as f32).collect())
}
/// The strongest edge on a profile whose samples are `step` pixels apart.
pub fn profile_edge(prof: &[f32], polarity: &str, min: f64, step: f64) -> PyResult<Option<Edge>> {
    Ok(profile_edges(prof, polarity, min, step, 1)?.first().copied())
}
/// The strongest few, strongest first.
fn profile_edges(prof: &[f32], polarity: &str, min: f64, step: f64, most: usize) -> PyResult<Vec<Edge>> {
    let c = measure::toward(slope(prof, step)?, polarity);
    if c.len() < 3 {
        return Ok(vec![]);
    }
    let min = min as f32;
    let top = np::argmax(&c[1..c.len() - 1]) + 1;
    if c[top] < min {
        return Ok(vec![]);
    }
    let peaks: Vec<usize> = (1..c.len() - 1).filter(|&i| c[i] >= c[i - 1] && c[i] > c[i + 1] && c[i] >= min).collect();
    let order = np::argsort(&peaks.iter().map(|&i| -c[i]).collect::<Vec<f32>>());
    let rest = order.into_iter().map(|k| peaks[k]).filter(|&i| i != top).take(most - 1);
    Ok(std::iter::once(top).chain(rest).map(|i| (measure::subpixel(&c, i), c[i] as f64)).collect())
}

type P2<T> = [T; 2];
/// A place each caliper saw an edge at, and how strong it was.
type Ray = Vec<(P64, f64)>;

trait Shape {
    /// places that fix one
    const MIN: usize;
    type Model;
    fn from(p: &[P64]) -> Option<Self::Model>;
    fn off(m: &Self::Model, p: P64) -> f64;
    fn fit(p: &[P64]) -> (Self::Model, Vec<f64>);
}
struct Line;
impl Shape for Line {
    const MIN: usize = 2;
    type Model = (P64, P64);
    fn from(p: &[P64]) -> Option<Self::Model> {
        let d = [p[1][0] - p[0][0], p[1][1] - p[0][1]];
        let n = d[0].hypot(d[1]);
        (n >= 1e-6).then(|| (p[0], [d[0] / n, d[1] / n]))
    }
    fn off(m: &Self::Model, p: P64) -> f64 {
        (p[0] - m.0[0]) * -m.1[1] + (p[1] - m.0[1]) * m.1[0]
    }
    fn fit(p: &[P64]) -> (Self::Model, Vec<f64>) {
        let (c, d, e) = fit_line(p);
        ((c, d), e)
    }
}
struct Circle;
impl Shape for Circle {
    const MIN: usize = 3;
    type Model = (f64, f64, f64);
    fn from(p: &[P64]) -> Option<Self::Model> {
        let [[x1, y1], [x2, y2], [x3, y3]] = [p[0], p[1], p[2]];
        let a = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2));
        if a.abs() < 1e-6 {
            return None;
        }
        let (s1, s2, s3) = (x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3);
        let cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / a;
        let cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / a;
        Some((cx, cy, (x1 - cx).hypot(y1 - cy)))
    }
    fn off(m: &Self::Model, p: P64) -> f64 {
        (p[0] - m.0).hypot(p[1] - m.1) - m.2
    }
    fn fit(p: &[P64]) -> (Self::Model, Vec<f64>) {
        let ([cx, cy], r, e) = fit_circle(p);
        ((cx, cy, r), e)
    }
}

/// The shape most calipers agree on: which caliper, and which of its edges.
fn consensus<S: Shape>(rays: &[Ray], tol: f64) -> Vec<(usize, usize)> {
    let live: Vec<usize> = (0..rays.len()).filter(|&i| !rays[i].is_empty()).collect();
    if live.len() < S::MIN {
        return vec![];
    }
    let mut rng = np::Rng::seed0();
    let flat: Vec<(usize, usize, P64, f64)> = live.iter()
        .flat_map(|&i| rays[i].iter().enumerate().map(move |(k, c)| (i, k, c.0, c.1))).collect();
    let top = flat.iter().fold(1e-9f64, |m, f| m.max(f.3));
    let (mut best, mut key) = (vec![], (-1i64, -1.0f64));
    for _ in 0..400 {
        let pick = rng.choose(live.len(), S::MIN);
        let pts: Vec<P64> = pick.iter().map(|&j| {
            let ray = &rays[live[j]];
            ray[rng.below(ray.len())].0
        }).collect();
        let Some(m) = S::from(&pts) else { continue };
        // one edge per caliper: the closest
        let mut chosen: Vec<(usize, usize, f64)> = vec![];
        for (n, f) in flat.iter().enumerate() {
            let r = S::off(&m, f.2).abs();
            if r > tol {
                continue;
            }
            match chosen.iter_mut().find(|c| c.0 == f.0) {
                None => chosen.push((f.0, n, r)),
                Some(c) if r < c.2 => (c.1, c.2) = (n, r),
                _ => {}
            }
        }
        if chosen.is_empty() {
            continue;
        }
        let k = (chosen.len() as i64, chosen.iter().map(|c| flat[c.1].3 / top).sum::<f64>());
        if k > key {
            key = k;
            best = chosen.iter().map(|c| c.1).collect();
            best.sort_unstable();
        }
    }
    best.into_iter().map(|n: usize| (flat[n].0, flat[n].1)).collect()
}
fn rms<T: Float>(e: &[T]) -> f64 {
    np::mean(&e.iter().map(|v| *v * *v).collect::<Vec<T>>()).root().f64()
}
/// The edge places to fit, at most one per caliper, and whether enough
/// calipers saw the edge.
fn edge_points<S: Shape>(rays: &[Ray], need: usize, ignore: i64, max_rms: f64) -> (Vec<P64>, bool) {
    let strongest: Vec<P64> = rays.iter().filter_map(|c| c.first().map(|e| e.0)).collect();
    if strongest.len() >= need {
        let (_, e, keep) = robust(|p| S::fit(p), &strongest, ignore);
        if rms(&e) <= max_rms {
            return (keep.iter().map(|&i| strongest[i]).collect(), true);
        }
    }
    let tol = (max_rms * 1.5).max(1.5);
    let mut pts: Vec<P64> = consensus::<S>(rays, tol).iter().map(|&(i, k)| rays[i][k].0).collect();
    for _ in 0..2 {
        if pts.len() < (S::MIN + 1).max(4) {
            break;
        }
        let (m, _) = S::fit(&pts);
        let again: Vec<P64> = rays.iter().filter(|r| !r.is_empty()).filter_map(|ray| {
            let off: Vec<f64> = ray.iter().map(|c| S::off(&m, c.0).abs()).collect();
            let j = np::argmin(&off);
            (off[j] <= tol).then(|| ray[j].0)
        }).collect();
        if again.len() <= pts.len() {
            break;
        }
        pts = again;
    }
    let enough = pts.len() >= need;
    (pts, enough)
}
/// Fit, drop the worst place, fit again, `ignore` times.
fn robust<T: Float, M>(fit: impl Fn(&[P2<T>]) -> (M, Vec<T>), p: &[P2<T>], ignore: i64) -> (M, Vec<T>, Vec<usize>) {
    let mut keep: Vec<usize> = (0..p.len()).collect();
    let (mut m, mut e) = fit(p);
    for _ in 0..ignore {
        if keep.len() <= 3 {
            break;
        }
        keep.remove(np::argmax(&e.iter().map(|v| v.size()).collect::<Vec<T>>()));
        (m, e) = fit(&keep.iter().map(|&i| p[i]).collect::<Vec<_>>());
    }
    (m, e, keep)
}

/// centre, direction, distances: smallest across the line, whatever its turn
pub fn fit_line<T: Float>(p: &[P2<T>]) -> (P2<T>, P2<T>, Vec<T>) {
    let c: P2<T> = std::array::from_fn(|k| {
        T::of(p.iter().fold(T::ZERO, |s, q| s + q[k]).f64() / p.len() as f64)
    });
    let q: Vec<P2<T>> = p.iter().map(|q| [q[0] - c[0], q[1] - c[1]]).collect();
    let d = np::main_direction(&q.iter().map(|v| [v[0].f64(), v[1].f64()]).collect::<Vec<_>>()).map(T::of);
    let e = q.iter().map(|v| v[0] * -d[1] + v[1] * d[0]).collect();
    (c, d, e)
}
/// centre, radius, distances
pub fn fit_circle<T: Float>(p: &[P2<T>]) -> (P2<T>, T, Vec<T>) {
    let a: Vec<[f64; 3]> = p.iter().map(|q| [q[0].f64(), q[1].f64(), 1.0]).collect();
    let b: Vec<f64> = p.iter().map(|q| (q[0] * q[0] + q[1] * q[1]).f64()).collect();
    let s = np::lstsq(&a, &b).map(T::of);
    let (mut cx, mut cy) = (s[0] / T::of(2.0), s[1] / T::of(2.0));
    let mut r = T::of((s[2] + cx * cx + cy * cy).f64().max(1e-9).sqrt());
    for _ in 0..5 {
        let (mut j, mut e) = (Vec::with_capacity(p.len()), Vec::with_capacity(p.len()));
        for q in p {
            let (dx, dy) = (q[0] - cx, q[1] - cy);
            let di = (dx * dx + dy * dy).root() + T::of(1e-12);
            j.push([(-dx / di).f64(), (-dy / di).f64(), -1.0]);
            e.push(-(di - r).f64());
        }
        let step = np::lstsq(&j, &e).map(T::of);
        (cx, cy, r) = (cx + step[0], cy + step[1], r + step[2]);
    }
    let e = p.iter().map(|q| {
        let (dx, dy) = (q[0] - cx, q[1] - cy);
        (dx * dx + dy * dy).root() - r
    }).collect();
    ([cx, cy], r, e)
}

pub fn too_few(t: &Tool, c: &Ctx, cut: &Cut, found: usize, need: usize, guides: Vec<Graphic>) -> PyResult<ToolResult> {
    let mut g = t.outline(c.fx(), "fail")?;
    g.extend(guides);
    Ok(ToolResult::new(t, "fail", 0.0).values(json!({"found": found})).draw(g).cut(cut)
        .why(format!("edge found by {found} calipers, need {need}")))
}
pub fn ring(cx: f64, cy: f64, rx: f64, ry: f64, n: usize) -> Vec<P64> {
    np::linspace(0.0, 2.0 * PI, n).iter().map(|a| [cx + rx * a.cos(), cy + ry * a.sin()]).collect()
}
pub fn fixed_in(cut: &Cut, kind: &'static str, p: &[P64], st: &str, label: &str) -> PyResult<Graphic> {
    let p: Vec<_> = p.iter().map(|q| pt(q[0], q[1])).collect();
    Ok(Graphic::fixed(kind, wide(&cut.to_image(&p)?), st, label))
}
fn picture_points(cut: &Cut, p: &[P64]) -> PyResult<Vec<P2<f32>>> {
    cut.to_image(&p.iter().map(|q| pt(q[0], q[1])).collect::<Vec<_>>())
}

pub fn find_line(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let cut = t.crop(img, c.fx())?;
    if cut.patch.is_empty() {
        return Ok(ToolResult::error(t, "empty region"));
    }
    let g = plane(&cut.patch, t.p.word("channel", "auto"))?.to_f32();
    let (h, w) = (g.rows(), g.cols());
    let n = t.p.whole("num_calipers", 12)?.max(3) as usize;
    let width = t.p.whole("caliper_width", 6)?.max(1);
    let pol = t.p.word("polarity", "any");
    let minc = t.p.num("min_contrast", 8.0)?;
    let mut rays: Vec<Ray> = vec![];
    let mut guides = vec![];
    for i in 0..n {
        let xc = (i as f64 + 0.5) * w as f64 / n as f64;
        let x0 = (xc - width as f64 / 2.0).max(0.0) as usize;
        let x1 = (x0 + width as usize).min(w);
        let prof: Vec<f32> = (0..h).map(|y| np::mean(&g.row::<f32>(y)[x0..x1])).collect();
        rays.push(profile_edges(&prof, pol, minc, 1.0, 4)?.into_iter().map(|(p, s)| ([xc, p], s)).collect());
        guides.push(fixed_in(&cut, "line", &[[xc, 0.0], [xc, h as f64 - 1.0]], "search", "")?);
    }
    let need = t.p.whole("min_found", 6)?.max(3) as usize;
    let max_rms = t.p.num("max_rms", 1.5)?;
    let (pts, enough) = edge_points::<Line>(&rays, need, t.p.whole("num_to_ignore", 2)?, max_rms);
    if !enough {
        return too_few(t, c, &cut, pts.len(), need, guides);
    }
    let p = picture_points(&cut, &pts)?;
    let (ce, d, e) = fit_line(&p);
    let along: Vec<f32> = p.iter().map(|q| (q[0] - ce[0]) * d[0] + (q[1] - ce[1]) * d[1]).collect();
    let end = |v: f32| [ce[0] + d[0] * v, ce[1] + d[1] * v];
    let mut p0 = end(along.iter().copied().fold(f32::INFINITY, f32::min));
    let mut p1 = end(along.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    if p1[0] < p0[0] {
        (p0, p1) = (p1, p0);
    }
    let angle = ((p1[1] - p0[1]) as f64).atan2((p1[0] - p0[0]) as f64).to_degrees();
    let rms = rms(&e);
    let ok = rms <= max_rms;
    let st = verdict(ok);
    let f = |p: [f32; 2]| p.map(f64::from);
    c.publish(t, Feature::Line { p0: f(p0), p1: f(p1), point: f(ce), dir: f(d) });
    let mut gr = t.outline(c.fx(), st)?;
    gr.extend(guides);
    gr.push(Graphic::fixed("line", vec![f(p0), f(p1)], st, format!("{} {angle:.2} deg", t.id)));
    for q in &p {
        let box_ = vec![[q[0] - 1.5, q[1] - 1.5].map(f64::from), [q[0] + 1.5, q[1] + 1.5].map(f64::from)];
        gr.push(Graphic::fixed("rect", box_, "pass", ""));
    }
    let v = json!({"angle_deg": r(angle, 3), "rms_px": r(rms, 3), "found": rays.iter().filter(|r| !r.is_empty()).count(),
                   "used": p.len(), "x0": r(p0[0] as f64, 2), "y0": r(p0[1] as f64, 2), "x1": r(p1[0] as f64, 2),
                   "y1": r(p1[1] as f64, 2)});
    let why = if ok { String::new() } else { format!("fit error {rms:.2} px over {max_rms:.2}") };
    Ok(ToolResult::new(t, st, (1.0 - rms / (2.0 * max_rms)).max(0.0)).values(v).draw(gr).cut(&cut).why(why))
}

pub fn find_circle(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let Some((g, cut)) = raw_plane(t, img, c)? else { return Ok(ToolResult::error(t, "empty region")) };
    let (h, w) = (g.rows() as f64, g.cols() as f64);
    let (cx0, cy0, big) = ((w - 1.0) / 2.0, (h - 1.0) / 2.0, w.min(h) / 2.0);
    let r_in = big * t.p.num("search_inner", 0.45)?;
    let r_out = big * t.p.num("search_outer", 1.0)? - 1.0;
    let n = t.p.whole("num_calipers", 24)?.max(6) as usize;
    let pol = t.p.word("polarity", "any");
    let minc = t.p.num("min_contrast", 8.0)?;
    let steps = (((r_out - r_in) * 2.0) as i64).max(8) as usize;
    let rs = np::linspace(r_in, r_out, steps);
    let last = (steps - 1) as f64;
    let mut rays: Vec<Ray> = vec![];
    for k in 0..n {
        let (s, co) = (2.0 * PI * k as f64 / n as f64).sin_cos();
        let xs: Vec<f32> = rs.iter().map(|r| (cx0 + r * co) as f32).collect();
        let ys: Vec<f32> = rs.iter().map(|r| (cy0 + r * s) as f32).collect();
        let prof = ops::sample(&g, &xs, &ys, ops::BORDER_CONSTANT)?;
        rays.push(profile_edges(&prof, pol, minc, (r_out - r_in) / last, 4)?.into_iter().map(|(p, st)| {
            let rr = r_in + (r_out - r_in) * p / last;
            ([cx0 + rr * co, cy0 + rr * s], st)
        }).collect());
    }
    let need = t.p.whole("min_found", 10)?.max(4) as usize;
    let max_rms = t.p.num("max_rms", 1.5)?;
    let (pts, enough) = edge_points::<Circle>(&rays, need, t.p.whole("num_to_ignore", 3)?, max_rms);
    let guides = vec![fixed_in(&cut, "poly", &ring(cx0, cy0, r_in, r_in, 48), "search", "")?,
                      fixed_in(&cut, "poly", &ring(cx0, cy0, r_out, r_out, 48), "search", "")?];
    if !enough {
        return too_few(t, c, &cut, pts.len(), need, guides);
    }
    let p = picture_points(&cut, &pts)?;
    let ([cx, cy], rad, e) = fit_circle(&p);
    let (rms, used) = (rms(&e), p.len());
    let (cx, cy, rad) = (cx as f64, cy as f64, rad as f64);
    let (lo, hi) = (t.p.num_or0("min_radius")?, t.p.num_or0("max_radius")?);
    let mut why = vec![];
    if rms > max_rms {
        why.push(format!("fit error {rms:.2} px over {max_rms:.2}"));
    }
    if lo != 0.0 && rad < lo {
        why.push(format!("radius {rad:.2} under {lo:.2}"));
    }
    if hi != 0.0 && rad > hi {
        why.push(format!("radius {rad:.2} over {hi:.2}"));
    }
    let st = verdict(why.is_empty());
    c.publish(t, Feature::Circle { centre: [cx, cy], radius: rad });
    let mut gr = t.outline(c.fx(), st)?;
    gr.extend(guides);
    gr.push(Graphic::fixed("poly", ring(cx, cy, rad, rad, 49), st, format!("{} r={rad:.2}", t.id)));
    gr.extend(cross([cx, cy], 4.0, "pass", ""));
    let mut v = json!({"cx": r(cx, 3), "cy": r(cy, 3), "radius_px": r(rad, 3), "rms_px": r(rms, 3),
                       "found": rays.iter().filter(|r| !r.is_empty()).count(), "used": used});
    if c.mm_per_px > 0.0 {
        v["diameter_mm"] = py::r32(2.0 * rad as f32 * c.mm_per_px as f32, 4);
    }
    Ok(ToolResult::new(t, st, (1.0 - rms / (2.0 * max_rms)).max(0.0)).values(v).draw(gr).cut(&cut).why(why.join("; ")))
}
/// Two short lines crossing at a place, the second one labelled.
pub fn cross(p: P64, arm: f64, st: &str, label: &str) -> [Graphic; 2] {
    let [x, y] = p;
    [Graphic::fixed("line", vec![[x - arm, y], [x + arm, y]], st, ""),
     Graphic::fixed("line", vec![[x, y - arm], [x, y + arm]], st, label)]
}

pub fn histogram(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let cut = t.crop(img, c.fx())?;
    if cut.patch.is_empty() {
        return Ok(ToolResult::error(t, "empty region"));
    }
    let g = ops::gray(&cut.patch)?.to_vec::<u8>();
    let px: Vec<u8> = match &cut.mask {
        Some(m) => g.iter().zip(m.to_vec::<u8>()).filter(|(_, m)| *m > 0).map(|(v, _)| *v).collect(),
        None => g,
    };
    if px.is_empty() {
        return Ok(ToolResult::error(t, "no pixels in region"));
    }
    let f: Vec<f32> = px.iter().map(|v| *v as f32).collect();
    let (lo, hi) = (t.p.whole("band_low", 0)?, t.p.whole("band_high", 255)?);
    let inside = px.iter().filter(|v| (lo..=hi).contains(&(**v as i64))).count();
    let mean = py::rf(np::mean(&f) as f64, 2);
    let std = py::rf(np::std(&f, 0) as f64, 2);
    let band = py::rf(100.0 * (inside as f64 / px.len() as f64), 2);
    let v = json!({"mean": mean, "std": std, "min": px.iter().min(), "max": px.iter().max(),
                   "median": r(np::median_u8(&px), 1), "band_pct": band, "pixels": px.len()});
    let mut why = vec![];
    for (key, x) in [("mean", mean), ("std", std), ("band_pct", band)] {
        let limit = |end: &str| t.p.given(&format!("{key}_{end}")).map(py::float).transpose();
        if let Some(l) = limit("min")?.filter(|l| *l > 0.0 && x < *l) {
            why.push(format!("{key} {x:.1} under {l:.1}"));
        }
        if let Some(l) = limit("max")?.filter(|l| *l > 0.0 && x > *l) {
            why.push(format!("{key} {x:.1} over {l:.1}"));
        }
    }
    let ok = why.is_empty();
    if c.want_records {
        let title = format!("{} - {} pixels, mean {mean:.1}, spread {std:.1}", t.id, px.len());
        c.record(t, "LastRun.Histogram", plots::histogram(&f, (lo, hi), mean, verdict(ok), &title)?);
    }
    Ok(ToolResult::new(t, verdict(ok), ok as i32 as f64).values(v)
        .draw(t.outline_as(c.fx(), verdict(ok), &format!("{} {mean:.0}", t.id))?).cut(&cut).why(why.join("; ")))
}

fn place(f: &Feature) -> P64 {
    match f {
        Feature::Circle { centre, .. } => *centre,
        Feature::Line { p0, p1, .. } => [(p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0],
        Feature::Point(p) => *p,
    }
}
fn to_line(p: P64, at: P64, d: P64) -> f64 {
    ((p[0] - at[0]) * -d[1] + (p[1] - at[1]) * d[0]).abs()
}
/// A tool's name in the settings: whatever was typed, as text.
pub fn named(t: &Tool, k: &str) -> String {
    t.p.raw(k).filter(|v| py::truthy(Some(v))).map(py::str_of).unwrap_or_default()
}

pub fn distance(t: &Tool, c: &mut Ctx) -> PyResult<ToolResult> {
    let (a_id, b_id) = (named(t, "first"), named(t, "second"));
    let a = c.passed_feature(&a_id)?;
    let b = if b_id.is_empty() { None } else { c.passed_feature(&b_id)? };
    let mut missing = vec![];
    if !a_id.is_empty() && a.is_none() {
        missing.push(a_id.as_str());
    }
    if !b_id.is_empty() && b.is_none() {
        missing.push(b_id.as_str());
    }
    let Some(a) = a.filter(|_| missing.is_empty()) else {
        let m = if missing.is_empty() { "'first'".into() } else { missing.join(", ") };
        return Ok(ToolResult::error(t, format!("no result from {m} - it must run earlier and succeed")));
    };
    let mm = c.mm_per_px;
    let mut v = json!({});
    let mut g = vec![];
    let mut unit = "px";
    let (value, what);
    match (&a, &b) {
        (Feature::Circle { radius, .. }, None) => (value, what) = (2.0 * radius, "diameter"),
        (_, None) => return Ok(ToolResult::error(t, "a single feature must be a circle")),
        (Feature::Line { dir: d, point, .. }, Some(Feature::Line { dir: e, .. })) => {
            let cos = (d[0] * e[0] + d[1] * e[1]).abs() / (np::norm(d) * np::norm(e));
            (value, what, unit) = (cos.min(1.0).acos().to_degrees(), "angle", "deg");
            v["separation_px"] = r(to_line(place(b.as_ref().expect("a line")), *point, *d), 3);
        }
        (Feature::Line { point, dir, .. }, Some(o)) | (o, Some(Feature::Line { point, dir, .. })) => {
            let p = place(o);
            (value, what) = (to_line(p, *point, *dir), "point_to_line");
            let k = (p[0] - point[0]) * dir[0] + (p[1] - point[1]) * dir[1];
            let foot = [point[0] + dir[0] * k, point[1] + dir[1] * k];
            g.push(Graphic::fixed("line", vec![p, foot], "pass", format!("{value:.2}")));
        }
        (_, Some(b)) => {
            let (p, q) = (place(&a), place(b));
            (value, what) = (np::norm(&[p[0] - q[0], p[1] - q[1]]), "point_to_point");
            g.push(Graphic::fixed("line", vec![p, q], "pass", format!("{value:.2}")));
        }
    }
    let mut shown = value;
    if unit == "px" && mm > 0.0 {
        (shown, unit) = (value * mm, "mm");
    }
    v["measure"] = what.into();
    v["value"] = r(shown, 4);
    v["unit"] = unit.into();
    v["value_px"] = r(value, 3);
    let (lo, hi) = (t.p.num_or0("min_value")?, t.p.num_or0("max_value")?);
    let mut why = vec![];
    if lo != 0.0 && shown < lo {
        why.push(format!("{what} {shown:.3} {unit} under {lo:.3}"));
    }
    if hi != 0.0 && shown > hi {
        why.push(format!("{what} {shown:.3} {unit} over {hi:.3}"));
    }
    let ok = why.is_empty();
    g.iter_mut().for_each(|g| g.status = verdict(ok).into());
    Ok(ToolResult::new(t, verdict(ok), ok as i32 as f64).values(v).draw(g).why(why.join("; ")))
}

struct Pair {
    start: f64,
    end: f64,
    contrast: f64,
}
pub fn caliper(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let cut = t.crop(img, c.fx())?;
    if cut.patch.is_empty() {
        return Ok(ToolResult::error(t, "empty region"));
    }
    let g = plane(&cut.patch, t.p.word("channel", "auto"))?.to_f32();
    let (h, w) = (g.rows(), g.cols());
    let mut prof = vec![0f32; w];
    for y in 0..h {
        prof.iter_mut().zip(g.row::<f32>(y)).for_each(|(s, v)| *s += *v);
    }
    prof.iter_mut().for_each(|s| *s /= h as f32);
    let minc = t.p.num("min_contrast", 8.0)?;
    let d = slope(&prof, 1.0)?;
    let size: Vec<f32> = d.iter().map(|v| v.abs()).collect();
    // position, rising or falling, strength
    let edges: Vec<(f64, bool, f64)> = (1..d.len().saturating_sub(1))
        .filter(|&i| size[i] >= minc as f32 && size[i] >= size[i - 1] && size[i] > size[i + 1])
        .map(|i| (measure::subpixel(&size, i), d[i] > 0.0, size[i] as f64)).collect();
    let rising_first = t.p.word("pair_polarity", "dark") != "dark";
    let (exp, tol) = (t.p.num_or0("expected_width")?, t.p.num_or0("width_tolerance")?);
    let mut pairs = vec![];
    for (i, a) in edges.iter().enumerate().filter(|(_, e)| e.1 == rising_first) {
        // the next edge closes the pair if it goes the other way
        if let Some(b) = edges.get(i + 1).filter(|b| b.1 != a.1) {
            let w = b.0 - a.0;
            if !(exp != 0.0 && tol != 0.0 && (w - exp).abs() > tol) {
                pairs.push(Pair { start: a.0, end: b.0, contrast: a.2.min(b.2) });
            }
        }
    }
    pairs.sort_by(|a, b| b.contrast.total_cmp(&a.contrast));
    let most = t.p.whole("max_results", 20)?;
    pairs.truncate(if most < 0 { (pairs.len() as i64 + most).max(0) } else { most } as usize);
    pairs.sort_by(|a, b| (a.start + a.end).total_cmp(&(b.start + b.end)));
    if c.want_records {
        let used = |p: f64| pairs.iter().any(|q| (p - q.start).abs() < 1e-6 || (p - q.end).abs() < 1e-6);
        let marks: Vec<(f64, &str)> = edges.iter().map(|e| (e.0, verdict(used(e.0)))).collect();
        let spans: Vec<(f64, f64)> = pairs.iter().map(|q| (q.start, q.end)).collect();
        let title = format!("{} - {} edges, {} pairs (green: in a pair)", t.id, edges.len(), pairs.len());
        c.record(t, "LastRun.Projection", plots::profile(&prof, &d, &marks, &spans, &title)?);
    }
    let mm = c.mm_per_px;
    let (k, unit) = if mm > 0.0 { (mm, "mm") } else { (1.0, "px") };
    let widths: Vec<f64> = pairs.iter().map(|q| (q.end - q.start) * k).collect();
    let mid: Vec<f64> = pairs.iter().map(|q| (q.start + q.end) / 2.0).collect();
    let gaps: Vec<f64> = mid.windows(2).map(|v| v[1] - v[0]).collect();
    let pitch = if gaps.is_empty() { 0.0 } else { np::mean(&gaps) * k };
    let mut why = vec![];
    let n_exp = t.p.whole_or0("expect_count")?;
    if n_exp != 0 && pairs.len() as i64 != n_exp {
        why.push(format!("found {} pairs, expected {n_exp}", pairs.len()));
    }
    if pairs.is_empty() {
        why.push("no edge pair found".into());
    }
    let (nom, tol) = (t.p.num_or0("nominal_width")?, t.p.num_or0("tolerance")?);
    if nom != 0.0 && tol != 0.0 {
        let bad = widths.iter().filter(|w| (**w - nom).abs() > tol).count();
        if bad > 0 {
            why.push(format!("{bad} width{} out of {nom:.3} +- {tol:.3} {unit}", if bad > 1 { "s" } else { "" }));
        }
    }
    let ok = why.is_empty();
    let st = verdict(ok);
    let (hf, wf) = (h as f64, w as f64);
    let (m, tip) = (hf / 2.0, wf - 5.0);
    let (bx, by) = (12f64.min(wf / 6.0), 6f64.min(hf / 3.0));
    let mut gr = t.outline(c.fx(), st)?;
    gr.push(fixed_in(&cut, "line", &[[4.0, m], [tip, m]], "search", "")?);
    gr.push(fixed_in(&cut, "poly", &[[tip - bx, m - by], [tip, m], [tip - bx, m + by]], "search", "")?);
    for q in &pairs {
        gr.push(fixed_in(&cut, "line", &[[q.start, 0.0], [q.start, hf - 1.0]], st, "")?);
        gr.push(fixed_in(&cut, "line", &[[q.end, 0.0], [q.end, hf - 1.0]], st, &format!("{:.2}", (q.end - q.start) * k))?);
    }
    let mut v = json!({"count": pairs.len(), "unit": unit, "widths": widths.iter().map(|w| r(*w, 4)).collect::<Vec<Value>>(),
                       "pitch": r(pitch, 4)});
    if !widths.is_empty() {
        v["mean_width"] = r(np::mean(&widths), 4);
    }
    Ok(ToolResult::new(t, st, ok as i32 as f64).values(v).draw(gr).cut(&cut).why(why.join("; ")))
}
