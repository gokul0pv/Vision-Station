//! Checks on what other checks found: an expression, a corner, a row or bolt
//! circle; and how far a colour is from the reference's.
use super::expr::{self, Val};
use super::geometry::{cross, fit_circle, fit_line, named, ring};
use super::more::fit_ellipse;
use crate::base::{verdict, Cut, Ctx, Feature, Graphic, Shared, Tool, ToolResult, P64};
use crate::py::{r, Settings};
use crate::PyResult;
use serde_json::{json, Value};
use vs_cv::{np, ops, Mat};

fn lookup(c: &Ctx, id: &str, key: &str) -> Option<Val> {
    let q = c.results.get(id)?;
    match key {
        "score" => Some(Val::Float(q.score)),
        "status" => Some(Val::Str(q.status.clone())),
        "passed" => Some(Val::Bool(q.status == "pass")),
        _ => Val::from_json(q.values.get(key)?),
    }
}
pub fn results_analysis(t: &Tool, c: &mut Ctx) -> PyResult<ToolResult> {
    let e = named(t, "expression");
    let e = crate::py::strip(&e);
    if e.is_empty() {
        return Ok(ToolResult::error(t, "no expression set"));
    }
    let v = match expr::evaluate(e, &|a, b| lookup(c, a, b)) {
        Ok(v) => v,
        Err(m) => return Ok(ToolResult::error(t, m)),
    };
    let ok = v.truthy();
    let mut vals = json!({"value": v.to_json()});
    for (a, b) in expr::references(e).unwrap_or_default() {
        vals[format!("{a}.{b}")] = lookup(c, &a, &b).map_or(Value::Null, |v| v.to_json());
    }
    let why = if ok { String::new() } else { format!("false: {e}") };
    Ok(ToolResult::new(t, verdict(ok), ok as i32 as f64).values(vals).why(why))
}

fn meet(a: &Feature, b: &Feature) -> Vec<P64> {
    let mut out = match (a, b) {
        (Feature::Line { point: p, dir: d, .. }, Feature::Circle { centre: c, radius: q })
        | (Feature::Circle { centre: c, radius: q }, Feature::Line { point: p, dir: d, .. }) => {
            let n = np::norm(d);
            let d = if n == 0.0 { *d } else { [d[0] / n, d[1] / n] };
            let f = [p[0] - c[0], p[1] - c[1]];
            let b = f[0] * d[0] + f[1] * d[1];
            let disc = b * b - (f[0] * f[0] + f[1] * f[1] - q * q);
            if disc < 0.0 {
                return vec![];
            }
            let rt = disc.sqrt();
            let mut ts = vec![-b - rt, -b + rt];
            ts.dedup();
            return ts.iter().map(|t| [p[0] + d[0] * t, p[1] + d[1] * t]).collect();
        }
        (Feature::Circle { centre: c1, radius: r1 }, Feature::Circle { centre: c2, radius: r2 }) => {
            let v = [c2[0] - c1[0], c2[1] - c1[1]];
            let dd = np::norm(&v);
            if dd == 0.0 || dd > r1 + r2 || dd < (r1 - r2).abs() {
                return vec![];
            }
            let a = (r1 * r1 - r2 * r2 + dd * dd) / (2.0 * dd);
            let h = (r1 * r1 - a * a).max(0.0).sqrt();
            let m = [c1[0] + a * v[0] / dd, c1[1] + a * v[1] / dd];
            let o = [h * -v[1] / dd, h * v[0] / dd];
            if h > 1e-9 { vec![[m[0] + o[0], m[1] + o[1]], [m[0] - o[0], m[1] - o[1]]] } else { vec![m] }
        }
        _ => vec![],
    };
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    out
}

pub fn intersect(t: &Tool, c: &mut Ctx) -> PyResult<ToolResult> {
    let (a, b) = (c.passed_feature(&named(t, "first"))?, c.passed_feature(&named(t, "second"))?);
    let (Some(a), Some(b)) = (a, b) else {
        return Ok(ToolResult::error(t, "needs two Find line / Find circle results as first and second"));
    };
    if matches!((&a, &b), (Feature::Point(_), _) | (_, Feature::Point(_))) {
        return Ok(ToolResult::error(t, "needs two Find line / Find circle results as first and second"));
    }
    let (Feature::Line { point: p1, dir: d1, .. }, Feature::Line { point: p2, dir: d2, .. }) = (&a, &b) else {
        return Ok(with_circle(t, c, &meet(&a, &b))).and_then(|r| r);
    };
    let den = d1[0] * d2[1] - d1[1] * d2[0];
    let angle = (d1[0] * d2[0] + d1[1] * d2[1]).abs().min(1.0).acos().to_degrees();
    if den.abs() < 1e-9 {
        return Ok(ToolResult::new(t, "fail", 0.0).values(json!({"angle_deg": angle}))
            .why("the lines are parallel: no corner"));
    }
    let k = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den;
    let p = [p1[0] + d1[0] * k, p1[1] + d1[1] * k];
    c.publish(t, Feature::Point(p));
    let (lo, hi) = (t.p.num_or0("min_angle")?, t.p.num_or0("max_angle")?);
    let mut why = vec![];
    if lo != 0.0 && angle < lo {
        why.push(format!("angle {angle:.2} under {lo:.2}"));
    }
    if hi != 0.0 && angle > hi {
        why.push(format!("angle {angle:.2} over {hi:.2}"));
    }
    let st = verdict(why.is_empty());
    let g = cross(p, 8.0, st, &format!("{} {angle:.2} deg", t.id)).to_vec();
    Ok(ToolResult::new(t, st, why.is_empty() as i32 as f64)
        .values(json!({"x": r(p[0], 3), "y": r(p[1], 3), "angle_deg": r(angle, 3)})).draw(g).why(why.join("; ")))
}
fn with_circle(t: &Tool, c: &mut Ctx, pts: &[P64]) -> PyResult<ToolResult> {
    let need = t.p.whole_or0("expect_points")?;
    let ok = !pts.is_empty() && (need == 0 || pts.len() as i64 == need);
    let st = verdict(ok);
    let mut v = json!({"points": pts.len()});
    let mut g = vec![];
    for (i, p) in pts.iter().enumerate() {
        v[format!("x{}", i + 1)] = r(p[0], 3);
        v[format!("y{}", i + 1)] = r(p[1], 3);
        g.extend(cross(*p, 8.0, st, &format!("{} {}", t.id, i + 1)));
    }
    if let Some(p) = pts.first() {
        c.publish(t, Feature::Point(*p));
    }
    let why = match (ok, pts.len()) {
        (true, _) => String::new(),
        (_, 0) => "they do not meet".into(),
        (_, n) => format!("{n} intersection(s), expected {need}"),
    };
    Ok(ToolResult::new(t, st, ok as i32 as f64).values(v).draw(g).why(why))
}

/// Centres of the blobs or matches another check found.
fn centres(c: &Ctx, source: &str) -> Vec<P64> {
    if let Some(Shared::Blobs(b)) = c.share.get(source) {
        return b.iter().map(|b| [b.cx, b.cy]).collect();
    }
    let m = c.results.get(source).and_then(|q| q.values.get("matches")).and_then(Value::as_array);
    let f = |v: &Value, k: &str| v.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    m.into_iter().flatten().filter(|m| m.get("x").is_some())
        .map(|m| [f(m, "x") + f(m, "w") / 2.0, f(m, "y") + f(m, "h") / 2.0]).collect()
}
pub fn fit_shape(t: &Tool, c: &mut Ctx) -> PyResult<ToolResult> {
    let source = named(t, "source");
    let pts = centres(c, &source);
    let fit = t.p.word("fit", "line").to_string();
    let need = match fit.as_str() {
        "circle" => 3,
        "ellipse" => 6,
        _ => 2,
    };
    if pts.len() < need {
        let from = if source.is_empty() { "(no source)" } else { &source };
        return Ok(ToolResult::new(t, "fail", 0.0).values(json!({"points": pts.len()}))
            .why(format!("{} centres from {from}, need {need}", pts.len())));
    }
    let mm = c.mm_per_px;
    let (k, unit) = if mm > 0.0 { (mm, "mm") } else { (1.0, "px") };
    let (mut v, kind, shape, off);
    match fit.as_str() {
        "ellipse" => {
            let (e, o, _) = fit_ellipse(&pts, 0)?;
            v = json!({"cx": r(e.c[0], 3), "cy": r(e.c[1], 3), "major": r(2.0 * e.a.max(e.b) * k, 4),
                       "minor": r(2.0 * e.a.min(e.b) * k, 4), "angle_deg": r(e.deg, 2)});
            c.publish(t, Feature::Circle { centre: e.c, radius: (e.a + e.b) / 2.0 });
            (kind, shape, off) = ("poly", e.ring(), o);
        }
        "circle" => {
            let (p, q, o) = fit_circle(&pts);
            v = json!({"cx": r(p[0], 3), "cy": r(p[1], 3), "radius": r(q * k, 4)});
            c.publish(t, Feature::Circle { centre: p, radius: q });
            (kind, shape, off) = ("poly", ring(p[0], p[1], q, q, 64), o);
        }
        _ => {
            let (p, d, o) = fit_line(&pts);
            let along = pts.iter().map(|q| (q[0] - p[0]) * d[0] + (q[1] - p[1]) * d[1]);
            let (lo, hi) = along.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(v), h.max(v)));
            let (p0, p1) = ([p[0] + d[0] * lo, p[1] + d[1] * lo], [p[0] + d[0] * hi, p[1] + d[1] * hi]);
            v = json!({"angle_deg": r(d[1].atan2(d[0]).to_degrees(), 3)});
            c.publish(t, Feature::Line { p0, p1, point: p, dir: d });
            (kind, shape, off) = ("line", vec![p0, p1], o);
        }
    }
    let worst = off.iter().fold(0f64, |m, v| m.max(v.abs())) * k;
    v["points"] = pts.len().into();
    v["max_deviation"] = r(worst, 4);
    v["unit"] = unit.into();
    let limit = t.p.num_or0("max_deviation")?;
    let ok = !(limit != 0.0 && worst > limit);
    let st = verdict(ok);
    let mut g = vec![Graphic::fixed(kind, shape, st, format!("{} dev {worst:.2}", t.id))];
    for (p, e) in pts.iter().zip(&off) {
        let bad = limit != 0.0 && e.abs() * k > limit;
        g.push(Graphic::fixed("rect", vec![[p[0] - 3.0, p[1] - 3.0], [p[0] + 3.0, p[1] + 3.0]], verdict(!bad), ""));
    }
    let why = if ok { String::new() } else { format!("a centre is {worst:.3} {unit} off the {fit}") };
    Ok(ToolResult::new(t, st, ok as i32 as f64).values(v).draw(g).why(why))
}

/// The median colour in Lab, L 0-100.
fn median_lab(c: &Cut) -> PyResult<[f32; 3]> {
    let lab = ops::cvt(&c.patch, ops::BGR2LAB)?.to_vec::<u8>();
    let mask = c.mask.as_ref().map(|m| m.to_vec::<u8>());
    let m: [f32; 3] = std::array::from_fn(|k| {
        let v: Vec<u8> = lab.chunks_exact(3).enumerate()
            .filter(|(i, _)| mask.as_ref().is_none_or(|m| m[*i] > 0)).map(|(_, p)| p[k]).collect();
        np::median_u8(&v) as f32
    });
    Ok([m[0] * 100.0 / 255.0, m[1] - 128.0, m[2] - 128.0])
}
pub fn color_match(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let Some(reference) = c.reference.clone() else { return Ok(ToolResult::error(t, "needs a reference image")) };
    let (cur, taught) = (t.crop(img, c.fx())?, t.crop(&reference, None)?);
    if cur.patch.is_empty() || taught.patch.is_empty() {
        return Ok(ToolResult::error(t, "empty region"));
    }
    let (a, b) = (median_lab(&cur)?, median_lab(&taught)?);
    let de = np::norm(&[a[0] - b[0], a[1] - b[1], a[2] - b[2]]) as f64;
    let limit = t.p.num("max_delta_e", 10.0)?;
    let ok = de <= limit;
    let q = |v: f32| r(v as f64, 1);
    let v = json!({"delta_e": r(de, 2), "L": q(a[0]), "a": q(a[1]), "b": q(a[2]), "ref_L": q(b[0]), "ref_a": q(b[1]),
                   "ref_b": q(b[2])});
    let why = if ok { String::new() } else { format!("colour differs by dE {de:.1} (limit {limit:.1})") };
    Ok(ToolResult::new(t, verdict(ok), (1.0 - de / (2.0 * limit)).max(0.0)).values(v)
        .draw(t.outline_as(c.fx(), verdict(ok), &format!("{} dE {de:.1}", t.id))?).cut(&taught).why(why))
}
