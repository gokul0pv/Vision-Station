//! A fixture from found features, calibration from known points, geometry
//! made from features, a glue bead along a path, and a value over many parts.
use super::geometry::{cross, named, ring};
use crate::base::{verdict, Ctx, Feature, Graphic, Tool, ToolResult, P64};
use crate::py::{self, g4, r, Settings};
use crate::{PyErr, PyResult};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use vs_cv::ops::Mat3;
use vs_cv::{np, ops, Mat};

fn place(f: Option<Feature>) -> Option<P64> {
    Some(match f? {
        Feature::Circle { centre, .. } => centre,
        Feature::Point(p) => p,
        Feature::Line { p0, p1, .. } => [(p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0],
    })
}
fn line_through(p: P64, d: P64, length: f64) -> (Feature, f64) {
    let n = np::norm(&d);
    let d = if n == 0.0 { d } else { [d[0] / n, d[1] / n] };
    let h = length / 2.0;
    let f = Feature::Line { p0: [p[0] - d[0] * h, p[1] - d[1] * h], p1: [p[0] + d[0] * h, p[1] + d[1] * h], point: p, dir: d };
    (f, d[1].atan2(d[0]).to_degrees())
}
fn ends(f: &Feature) -> Vec<P64> {
    match f {
        Feature::Line { p0, p1, .. } => vec![*p0, *p1],
        _ => vec![],
    }
}

// ---------------------------------------------------------------- fixture
type Places = Arc<Vec<P64>>;
static ON_REFERENCE: Mutex<Option<HashMap<String, Places>>> = Mutex::new(None);

/// Where the features are on the reference part: the same checks run on it
/// once, and again only when they or the reference change.
fn on_reference(c: &Ctx, reference: &Mat, ids: &[String]) -> PyResult<Option<Places>> {
    let mut key = format!("{}|{:?}|{:?}", c.folder, reference.row::<u8>(0).as_ptr(), (reference.rows(), reference.cols()));
    let mut tools = vec![];
    for id in ids {
        let Some(t) = c.tools.iter().find(|t| t.id == *id) else { return Ok(None) };
        key += &format!("|{id}{}", Value::Object(t.p.clone()));
        tools.push(t);
    }
    let lock = || ON_REFERENCE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = lock().as_ref().and_then(|m| m.get(&key)) {
        return Ok(Some(p.clone()));
    }
    let mut rc = Ctx { reference: Some(reference.clone()), folder: c.folder.clone(), ..Default::default() };
    let mut p = vec![];
    for t in tools {
        if super::run(t, reference, &mut rc)?.status != "pass" {
            return Ok(None);
        }
        let Some(q) = place(rc.passed_feature(&t.id)?) else { return Ok(None) };
        p.push(q);
    }
    let p = Arc::new(p);
    let mut m = lock();
    let m = m.get_or_insert_default();
    if m.len() > 64 {
        m.clear();
    }
    m.insert(key, p.clone());
    Ok(Some(p))
}
fn ids(v: Option<&Value>) -> Vec<String> {
    let s: Vec<String> = match v {
        Some(Value::Array(a)) => a.iter().map(py::str_of).collect(),
        Some(v) if py::truthy(Some(v)) => py::str_of(v).split(',').map(String::from).collect(),
        _ => vec![],
    };
    s.iter().map(|x| py::strip(x).to_string()).filter(|x| !x.is_empty()).collect()
}

pub fn fixture_npoint(t: &Tool, c: &mut Ctx) -> PyResult<ToolResult> {
    let ids = ids(t.p.raw("points"));
    if ids.len() < 2 {
        return Ok(ToolResult::error(t, "name at least two feature tools in 'points'"));
    }
    let (mut cur, mut missing) = (vec![], vec![]);
    for i in &ids {
        match place(c.passed_feature(i)?) {
            Some(p) => cur.push(p),
            None => missing.push(i.as_str()),
        }
    }
    if !missing.is_empty() {
        return Ok(ToolResult::new(t, "fail", 0.0)
            .why(format!("no good feature from {} - it failed or did not run", missing.join(", "))));
    }
    let Some(reference) = c.reference.clone() else { return Ok(ToolResult::error(t, "needs a reference image")) };
    let Some(src) = on_reference(c, &reference, &ids)? else {
        return Ok(ToolResult::error(t, "could not find the features on the reference image"));
    };
    let m = if ids.len() == 2 {
        let v = |p: &[P64]| [p[1][0] - p[0][0], p[1][1] - p[0][1]];
        let (a, b) = (v(&src), v(&cur));
        let n = np::norm(&a);
        let s = np::norm(&b) / if n == 0.0 { 1.0 } else { n };
        let (si, co) = (b[1].atan2(b[0]) - a[1].atan2(a[0])).sin_cos();
        let q = [[s * co, s * -si], [s * si, s * co]];
        let at = |r: [f64; 2], k: usize| cur[0][k] - (r[0] * src[0][0] + r[1] * src[0][1]);
        [[q[0][0], q[0][1], at(q[0], 0)], [q[1][0], q[1][1], at(q[1], 1)]]
    } else {
        match ops::affine_partial_f64(&src, &cur, ops::LMEDS, 3.0)? {
            Some((m, _)) => m,
            None => return Ok(ToolResult::new(t, "fail", 0.0).why("points do not agree")),
        }
    };
    let off: Vec<f64> = src.iter().zip(&cur).map(|(p, q)| {
        let e = |r: [f64; 3], k: usize| (r[0] * p[0] + r[1] * p[1] + r[2] - q[k]).powi(2);
        e(m[0], 0) + e(m[1], 1)
    }).collect();
    let rms = np::mean(&off).sqrt();
    let scale = m[0][0].hypot(m[1][0]);
    let max_rms = t.p.num("max_rms", 2.0)?;
    let ok = rms <= max_rms && (scale - 1.0).abs() <= t.p.num("max_scale_change", 0.05)?;
    if ok {
        c.fixture = Some(Arc::new([m[0], m[1], [0.0, 0.0, 1.0]]));
    }
    let st = verdict(ok);
    let mut g: Vec<Graphic> = cur.windows(2).map(|w| Graphic::fixed("line", w.to_vec(), st, "")).collect();
    g.extend(cur.iter().map(|p| Graphic::fixed("rect", vec![[p[0] - 5.0, p[1] - 5.0], [p[0] + 5.0, p[1] + 5.0]], st, "")));
    let why = if ok {
        String::new()
    } else if rms > max_rms {
        format!("points disagree by {rms:.2} px")
    } else {
        format!("scale changed by {:.1}%", 100.0 * (scale - 1.0))
    };
    let v = json!({"shift_x_px": r(m[0][2], 2), "shift_y_px": r(m[1][2], 2),
                   "angle_deg": r(m[1][0].atan2(m[0][0]).to_degrees(), 3), "scale": r(scale, 5), "rms_px": r(rms, 3),
                   "matrix": if ok { json!(m.map(|q| q.map(|v| r(v, 6)))) } else { Value::Null }});
    Ok(ToolResult::new(t, st, (1.0 - rms / (2.0 * max_rms)).max(0.0)).values(v).draw(g).why(why))
}

// ---------------------------------------------------------------- calibration
/// 'px,py = wx,wy; ...'
fn pairs(text: &str) -> PyResult<Vec<(P64, P64)>> {
    let nums = |s: &str| s.replace(' ', "").split(',').filter(|v| !v.is_empty())
        .map(|v| py::float(&v.into())).collect::<PyResult<Vec<f64>>>();
    let mut out = vec![];
    for (a, b) in text.replace('\n', ";").split(';').filter_map(|p| p.split_once('=')) {
        if let (&[a, b], &[c, d]) = (&nums(a)?[..], &nums(b)?[..]) {
            out.push(([a, b], [c, d]));
        }
    }
    Ok(out)
}
pub fn calibrate_npoint(t: &Tool, c: &mut Ctx) -> PyResult<ToolResult> {
    let p = pairs(&named(t, "pairs"))?;
    if p.len() < 3 {
        return Ok(ToolResult::error(t, "needs at least three 'px,py = wx,wy' pairs"));
    }
    let a: Vec<[f64; 3]> = p.iter().map(|q| [q.0[0], q.0[1], 1.0]).collect();
    let m: [[f64; 3]; 2] = [0, 1].map(|k| np::lstsq(&a, &p.iter().map(|q| q.1[k]).collect::<Vec<_>>()));
    let off: Vec<f64> = p.iter().zip(&a).map(|(q, a)| {
        (0..2).map(|k| (m[k][0] * a[0] + m[k][1] * a[1] + m[k][2] - q.1[k]).powi(2)).sum()
    }).collect();
    let rms = np::mean(&off).sqrt();
    let scale = (m[0][0] * m[1][1] - m[0][1] * m[1][0]).abs().sqrt();
    c.mm_per_px = scale;
    let limit = t.p.num("max_rms", 0.05)?;
    let ok = rms <= limit;
    let why = if ok { String::new() } else { format!("the points fit to {rms:.4}, over {limit:.4}") };
    Ok(ToolResult::new(t, verdict(ok), ok as i32 as f64)
        .values(json!({"units_per_px": r(scale, 6), "rms": r(rms, 5), "points": p.len(), "matrix": m.map(|q| q.map(|v| r(v, 8)))}))
        .why(why))
}

// ---------------------------------------------------------------- geometry
pub fn construct(t: &Tool, c: &mut Ctx) -> PyResult<ToolResult> {
    let op = t.p.word("operation", "line_through_points");
    let mut f = vec![];
    for k in ["first", "second", "third"] {
        f.push(c.passed_feature(&named(t, k))?);
    }
    let fail = |m: String| Ok(ToolResult::error(t, m));
    let third = f.pop().flatten();
    let second = f.pop().flatten();
    let first = f.pop().flatten();
    let (feature, v, g);
    match op {
        "line_through_points" | "midpoint" => {
            let (Some(a), Some(b)) = (place(first), place(second)) else {
                return fail("needs two point features as first and second".into());
            };
            let m = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
            if op == "midpoint" {
                feature = Feature::Point(m);
                v = json!({"x": r(m[0], 3), "y": r(m[1], 3)});
                let mut q = vec![Graphic::fixed("line", vec![a, b], "search", "")];
                q.extend(cross(m, 6.0, "pass", &t.id));
                g = q;
            } else {
                let d = [b[0] - a[0], b[1] - a[1]];
                let n = np::norm(&d);
                if n < 1e-9 {
                    return fail("the two points coincide".into());
                }
                let (l, angle) = line_through(m, d, n);
                feature = l;
                v = json!({"angle_deg": r(angle, 3), "length_px": r(n, 3)});
                g = vec![Graphic::fixed("line", vec![a, b], "pass", t.id.clone())];
            }
        }
        "perpendicular" | "parallel" => {
            let (Some(Feature::Line { dir, .. }), Some(p)) = (first, place(second)) else {
                return fail("needs a line as first and a point as second".into());
            };
            let n = np::norm(&dir);
            let d = [dir[0] / n, dir[1] / n];
            let (l, angle) = line_through(p, if op == "parallel" { d } else { [-d[1], d[0]] }, 200.0);
            v = json!({"angle_deg": r(angle, 3)});
            g = vec![Graphic::fixed("line", ends(&l), "pass", t.id.clone())];
            feature = l;
        }
        "circle_through_points" => {
            let (Some([x1, y1]), Some([x2, y2]), Some([x3, y3])) = (place(first), place(second), place(third)) else {
                return fail("needs three point features".into());
            };
            let d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2));
            if d.abs() < 1e-9 {
                return fail("the three points are in a line".into());
            }
            let (s1, s2, s3) = (x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3);
            let x = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d;
            let y = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d;
            let q = (x1 - x).hypot(y1 - y);
            feature = Feature::Circle { centre: [x, y], radius: q };
            v = json!({"cx": r(x, 3), "cy": r(y, 3), "radius_px": r(q, 3)});
            g = vec![Graphic::fixed("poly", ring(x, y, q, q, 64), "pass", t.id.clone())];
        }
        _ => return fail(format!("unknown operation {op}")),
    }
    c.publish(t, feature);
    Ok(ToolResult::new(t, "pass", 1.0).values(v).draw(g))
}

// ---------------------------------------------------------------- bead
fn path(t: &Tool, fx: Option<&Mat3>) -> PyResult<Vec<P64>> {
    if t.shape == "polygon" && t.points.len() >= 2 {
        let p = t.polygon(fx)?.ok_or_else(|| PyErr::value("diff requires input that is at least one dimensional"))?;
        return Ok(crate::base::wide(&p));
    }
    let [x, y, w, h] = t.roi.ok_or_else(|| PyErr::typ("'NoneType' object is not iterable"))?;
    let p = if w >= h { [[x, y + h / 2.0], [x + w, y + h / 2.0]] } else { [[x + w / 2.0, y], [x + w / 2.0, y + h]] };
    Ok(match fx {
        Some(m) => p.iter().map(|q| [0, 1].map(|k| m[k][0] * q[0] + m[k][1] * q[1] + m[k][2])).collect(),
        None => p.to_vec(),
    })
}
/// An open path, not a closed outline.
pub fn bead_outline(t: &Tool, fx: Option<&Mat3>, st: &str, label: &str) -> PyResult<Vec<Graphic>> {
    Ok(path(t, fx)?.windows(2).enumerate().map(|(i, w)| Graphic {
        role: "region", ..Graphic::fixed("line", w.to_vec(), st, if i == 0 { label } else { "" })
    }).collect())
}
pub fn bead(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    if t.roi.is_none() && t.points.is_empty() {
        return Ok(ToolResult::error(t, "no path"));
    }
    let g = ops::gaussian(&ops::gray(img)?, 3, 3)?.to_f32();
    let path = path(t, c.fx())?;
    let seg: Vec<P64> = path.windows(2).map(|w| [w[1][0] - w[0][0], w[1][1] - w[0][1]]).collect();
    let lens: Vec<f64> = seg.iter().map(|s| s[0].hypot(s[1])).collect();
    let total = np::sum(&lens);
    let n = t.p.whole("stations", 30)?.max(4) as usize;
    let half = t.p.num("search_half_width", 25.0)?;
    let (want, tol) = (t.p.num("width", 12.0)?, t.p.num("width_tolerance", 4.0)?);
    let max_off = t.p.num("max_offset", 6.0)?;
    let least = (t.p.num("min_contrast", 15.0)? / 2.0) as f32;
    let dark = t.p.word("polarity", "dark") == "dark";
    let mut cum = vec![0.0];
    lens.iter().for_each(|l| cum.push(cum[cum.len() - 1] + l));
    let u = np::linspace(-half, half, ((2.0 * half) as i64 + 1).max(0) as usize);
    let one = |l: f64| if l == 0.0 { 1.0 } else { l };
    let (mut stations, mut gfx, mut widths, mut bad): (Vec<Value>, Vec<Graphic>, Vec<f64>, Vec<String>) = Default::default();
    for k in 0..n {
        let s = (k as f64 + 0.5) * total / n as f64;
        let i = (cum.iter().filter(|v| **v <= s).count() - 1).min(seg.len() - 1);
        let f = (s - cum[i]) / one(lens[i]);
        let p = [path[i][0] + seg[i][0] * f, path[i][1] + seg[i][1] * f];
        let nrm = [-(seg[i][1] / one(lens[i])), seg[i][0] / one(lens[i])];
        let at = |v: f64| [p[0] + nrm[0] * v, p[1] + nrm[1] * v];
        let xs: Vec<f32> = u.iter().map(|v| at(*v)[0] as f32).collect();
        let ys: Vec<f32> = u.iter().map(|v| at(*v)[1] as f32).collect();
        let mut prof = ops::sample(&g, &xs, &ys, ops::BORDER_REPLICATE)?;
        if !dark {
            prof.iter_mut().for_each(|v| *v = -*v);
        }
        let grad = np::gradient(&prof);
        let (a, b) = (np::argmin(&grad), np::argmax(&grad));
        if a < b && -grad[a] >= least && grad[b] >= least {
            let (w, off) = (u[b] - u[a], (u[a] + u[b]) / 2.0);
            let (wide, away) = ((w - want).abs() > tol, off.abs() > max_off);
            let why = if wide { format!("width {w:.1}") } else if away { format!("offset {off:.1}") } else { String::new() };
            let st = verdict(!wide && !away);
            stations.push(json!({"station": k, "width": r(w, 2), "offset": r(off, 2), "status": st, "why": why}));
            gfx.push(Graphic::fixed("line", vec![at(u[a]), at(u[b])], st, ""));
            widths.push(py::rf(w, 2));
            if wide || away {
                bad.push(format!("#{k} {why}"));
            }
        } else {
            stations.push(json!({"station": k, "width": 0.0, "offset": 0.0, "status": "fail", "why": "gap"}));
            gfx.push(Graphic::fixed("rect", vec![[p[0] - 4.0, p[1] - 4.0], [p[0] + 4.0, p[1] + 4.0]], "fail", ""));
            bad.push(format!("#{k} gap"));
        }
    }
    let ok = bad.len() as i64 <= t.p.whole("max_bad_stations", 0)?;
    gfx.extend(path.windows(2).map(|w| Graphic::fixed("line", w.to_vec(), "search", "")));
    let why = if ok { String::new() } else {
        format!("{} station(s) out: {}", bad.len(), bad[..bad.len().min(6)].join(", "))
    };
    let mut gr = t.outline_as(c.fx(), verdict(ok), &t.id)?;
    gr.extend(gfx);
    let end = |f: fn(f64, f64) -> f64| widths.iter().copied().reduce(f).map_or(json!(0.0), |v| r(v, 2));
    let v = json!({"stations": n, "bad_stations": bad.len(), "gaps": n - widths.len(), "min_width": end(f64::min),
                   "max_width": end(f64::max),
                   "mean_width": if widths.is_empty() { json!(0.0) } else { r(np::mean(&widths), 2) }, "profile": stations});
    Ok(ToolResult::new(t, verdict(ok), 1.0 - bad.len() as f64 / n as f64).values(v).draw(gr).why(why))
}

// ---------------------------------------------------------------- a value over many parts
static SERIES: Mutex<Option<HashMap<(String, String), Vec<f64>>>> = Mutex::new(None);

/// Forget the running statistics, all or one job's.
pub fn reset_series(folder: Option<&str>) {
    if let Some(m) = SERIES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.retain(|k, _| folder.is_some_and(|f| k.0 != f));
    }
}
pub fn data_analysis(t: &Tool, c: &mut Ctx) -> PyResult<ToolResult> {
    let source = named(t, "source");
    let Some((id, key)) = source.split_once('.') else { return Ok(ToolResult::error(t, "set source as tool.value")) };
    let v = c.results.get(id).and_then(|q| {
        if key == "score" { Some(q.score) } else { q.values.get(key).filter(|v| v.is_number()).and_then(Value::as_f64) }
    });
    let Some(v) = v else { return Ok(ToolResult::error(t, format!("{source} has no value"))) };
    let window = t.p.whole("window", 100)?;
    let a = {
        let mut m = SERIES.lock().unwrap_or_else(|e| e.into_inner());
        let s = m.get_or_insert_default().entry((c.folder.clone(), t.id.clone())).or_default();
        s.push(v);
        if window > 0 && s.len() as i64 > window {
            s.drain(..s.len() - window as usize);
        }
        s.clone()
    };
    let limit = |k: &str| t.p.given(k).filter(|v| v.as_str() != Some("")).map(py::float).transpose();
    let (lsl, usl) = (limit("lower_limit")?, limit("upper_limit")?);
    let (mean, sd) = (np::mean(&a), if a.len() > 1 { np::std(&a, 1) } else { 0.0 });
    let end = |f: fn(f64, f64) -> f64| r(a.iter().copied().reduce(f).unwrap_or(0.0), 5);
    let mut vals = json!({"value": r(v, 5), "count": a.len(), "mean": r(mean, 5), "std": r(sd, 5), "min": end(f64::min),
                          "max": end(f64::max)});
    let mut why = vec![];
    if let Some(l) = lsl.filter(|l| v < *l) {
        why.push(format!("{} under {}", g4(v), g4(l)));
    }
    if let Some(l) = usl.filter(|l| v > *l) {
        why.push(format!("{} over {}", g4(v), g4(l)));
    }
    if let (true, Some(l), Some(u)) = (sd > 0.0, lsl, usl) {
        vals["cp"] = r((u - l) / (6.0 * sd), 3);
    }
    let sides = [usl.map(|u| (u - mean) / (3.0 * sd)), lsl.map(|l| (mean - l) / (3.0 * sd))];
    if let (true, Some(cpk)) = (sd > 0.0, sides.into_iter().flatten().reduce(f64::min)) {
        vals["cpk"] = r(cpk, 3);
        let least = t.p.num_or0("min_cpk")?;
        if least != 0.0 && a.len() as i64 >= t.p.whole("min_samples", 25)? && cpk < least {
            why.push(format!("Cpk {cpk:.2} under {least:.2} - drifting towards a limit"));
        }
    }
    let ok = why.is_empty();
    Ok(ToolResult::new(t, verdict(ok), ok as i32 as f64).values(vals).why(why.join("; ")))
}
