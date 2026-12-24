//! Lengths: edges on a brightness profile, each placed to a tenth of a pixel
//! by a parabola through the gradient peak.
use crate::base::{pt, verdict, Ctx, Cut, Graphic, Tool, ToolResult, P64};
use crate::py::{self, r, Settings};
use crate::{plots, PyErr, PyResult};
use serde_json::{json, Value};
use vs_cv::{np, ops, Mat};

/// position and strength
pub type Edge = (f64, f64);

pub fn subpixel(p: &[f32], i: usize) -> f64 {
    if i == 0 || i + 1 >= p.len() {
        return i as f64;
    }
    let (a, b, c) = (p[i - 1] as f64, p[i] as f64, p[i + 1] as f64);
    let d = a - 2.0 * b + c;
    if d.abs() < 1e-9 { i as f64 } else { i as f64 - 0.5 * (c - a) / d }
}
/// Mean brightness of each column ("x") or row.
fn brightness(patch: &Mat, axis: &str) -> PyResult<Vec<f64>> {
    let g = ops::gaussian(&ops::gray(patch)?, 3, 3)?;
    let (h, w) = (g.rows(), g.cols());
    let mut s = vec![0u64; if axis == "x" { w } else { h }];
    for y in 0..h {
        let row = g.row::<u8>(y);
        if axis == "x" {
            s.iter_mut().zip(row).for_each(|(s, v)| *s += *v as u64);
        } else {
            s[y] = row.iter().map(|v| *v as u64).sum();
        }
    }
    let n = if axis == "x" { h } else { w } as f64;
    Ok(s.iter().map(|v| *v as f64 / n).collect())
}
pub fn toward(d: Vec<f32>, polarity: &str) -> Vec<f32> {
    match polarity {
        "dark_to_light" => d,
        "light_to_dark" => d.iter().map(|v| -v).collect(),
        _ => d.iter().map(|v| v.abs()).collect(),
    }
}
/// Edge strength along the region; positive is an edge of the asked polarity.
pub fn profile(patch: &Mat, axis: &str, polarity: &str) -> PyResult<Vec<f32>> {
    let p: Vec<f32> = brightness(patch, axis)?.iter().map(|v| *v as f32).collect();
    if p.len() < 2 {
        return Err(PyErr::value("Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required."));
    }
    Ok(toward(np::gradient(&p), polarity))
}
fn peaks(c: &[f32], min: f64, lo: i64, hi: i64) -> Vec<usize> {
    let hi = hi.min(c.len() as i64 - 1);
    (lo.max(1)..hi).map(|i| i as usize)
        .filter(|&i| c[i] >= c[i - 1] && c[i] > c[i + 1] && c[i] >= min as f32).collect()
}
fn edges(c: &[f32], n: i64, min: f64) -> Vec<Edge> {
    let mut i = peaks(c, min, 0, i64::MAX);
    i.sort_by(|a, b| c[*b].total_cmp(&c[*a]));
    i.truncate(if n < 0 { (i.len() as i64 + n).max(0) } else { n } as usize);
    i.sort_unstable();
    i.into_iter().map(|i| (subpixel(c, i), c[i] as f64)).collect()
}
fn edge_near(c: &[f32], lo: i64, hi: i64, min: f64) -> Option<Edge> {
    let p = peaks(c, min, lo, hi);
    let mut best = *p.first()?;
    for i in p {
        if c[i] > c[best] {
            best = i;
        }
    }
    Some((subpixel(c, best), c[best] as f64))
}
/// The strongest edge near each end, whatever lies between.
pub fn end_edges(c: &[f32], window: i64, min: f64) -> Vec<Edge> {
    let n = c.len() as i64;
    let w = window.min(n / 2).max(3);
    [edge_near(c, 0, w, min), edge_near(c, n - w, n, min)].into_iter().flatten().collect()
}

fn at(c: &Cut, u: f64, v: f64) -> PyResult<P64> {
    Ok(match &c.m {
        Some(m) => {
            let q = ops::through(&[pt(u, v)], m)?[0];
            [q[0] as f64, q[1] as f64]
        }
        None => [c.ox as f64 + u, c.oy as f64 + v],
    })
}

pub fn measure_length(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let cut = t.crop(img, c.fx())?;
    let axis = t.p.word("axis", "x").to_string();
    let strength = profile(&cut.patch, &axis, t.p.word("polarity", "any"))?;
    let min = t.p.num("min_contrast", 2.0)?;
    let e = if t.p.word("pick", "") == "ends" {
        end_edges(&strength, t.p.whole("end_window", 20)?, min)
    } else {
        edges(&strength, t.p.whole("max_edges", 2)?, min)
    };
    if c.want_records {
        let p: Vec<f32> = brightness(&cut.patch, &axis)?.iter().map(|v| *v as f32).collect();
        let marks: Vec<(f64, &str)> = e.iter().map(|q| (q.0, "pass")).collect();
        let span: Vec<(f64, f64)> = if e.len() >= 2 { vec![(e[0].0, e[e.len() - 1].0)] } else { vec![] };
        let title = format!("{} - {} edges along {axis}", t.id, e.len());
        c.record(t, "LastRun.Projection", plots::profile(&p, &np::gradient(&p), &marks, &span, &title)?);
    }
    if e.len() < 2 {
        return Ok(ToolResult::new(t, "fail", 0.0).values(json!({"edges_found": e.len()}))
            .draw(t.outline(c.fx(), "fail")?).cut(&cut)
            .why("fewer than two edges found — check contrast or polarity"));
    }
    let (p0, p1) = (e[0].0, e[e.len() - 1].0);
    let (mx, my) = ((cut.patch.cols() as f64 - 1.0) / 2.0, (cut.patch.rows() as f64 - 1.0) / 2.0);
    let (a, b) = if axis == "x" { (at(&cut, p0, my)?, at(&cut, p1, my)?) } else { (at(&cut, mx, p0)?, at(&cut, mx, p1)?) };
    let px = (b[0] - a[0]).hypot(b[1] - a[1]);
    let own = t.p.num_or0("mm_per_px")?;
    let k = if own != 0.0 { own } else { c.mm_per_px };
    let mm = (k != 0.0).then_some(px * k);
    let tol = t.p.given("tolerance_mm");
    let mut nom = t.p.given("nominal_mm");
    if let Some(n) = nom {
        if py::float(n)? <= 0.0 {
            nom = None; // measured, not judged
        }
    }
    let (mut ok, mut why) = (true, String::new());
    if let (Some(n), Some(mm)) = (nom, mm) {
        let lim = tol.map_or(Ok(0.05), py::float)?;
        ok = (mm - py::float(n)?).abs() <= lim;
        if !ok {
            why = format!("{mm:.4} mm outside {} ±{}", py::str_of(n), py::float_str(lim));
        }
    }
    let Some([_, _, rw, rh]) = t.mapped_roi(c.fx())? else {
        return Err(PyErr::typ("'NoneType' object is not subscriptable"));
    };
    let st = verdict(ok);
    let (ox, oy, rw, rh) = (cut.ox as f64, cut.oy as f64, rw as f64, rh as f64);
    let label = match mm {
        Some(m) if m != 0.0 => format!("{m:.4} mm"),
        _ => format!("{px:.2} px"),
    };
    let mut g = t.outline(c.fx(), st)?;
    if axis == "x" {
        g.push(Graphic::new("line", vec![[ox + p0, oy], [ox + p0, oy + rh]], "pass", ""));
        g.push(Graphic::new("line", vec![[ox + p1, oy], [ox + p1, oy + rh]], "pass", ""));
        g.push(Graphic::new("text", vec![[ox + (p0 + p1) / 2.0, oy - 6.0]], st, label));
    } else {
        g.push(Graphic::new("line", vec![[ox, oy + p0], [ox + rw, oy + p0]], "pass", ""));
        g.push(Graphic::new("line", vec![[ox, oy + p1], [ox + rw, oy + p1]], "pass", ""));
        g.push(Graphic::new("text", vec![[ox + rw / 2.0, oy + (p0 + p1) / 2.0]], st, label));
    }
    let mut v = json!({"length_px": r(px, 3), "edges_found": e.len(), "edge_a": [r(a[0], 3), r(a[1], 3)],
                       "edge_b": [r(b[0], 3), r(b[1], 3)]});
    if let Some(m) = mm {
        v["length_mm"] = r(m, 4);
        v["nominal_mm"] = nom.cloned().unwrap_or(Value::Null);
        v["tolerance_mm"] = tol.cloned().unwrap_or(Value::Null);
        v["deviation_mm"] = nom.map_or(Ok(Value::Null), |n| Ok::<_, PyErr>(r(m - py::float(n)?, 4)))?;
    }
    Ok(ToolResult::new(t, st, ok as i32 as f64).values(v).draw(g).cut(&cut).why(why))
}

pub fn calibrate_scale(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let known = t.p.num("known_mm", 0.0)?;
    let cut = t.crop(img, c.fx())?;
    let p = profile(&cut.patch, t.p.word("axis", "x"), t.p.word("polarity", "any"))?;
    let e = edges(&p, 2, t.p.num("min_contrast", 2.0)?);
    if e.len() < 2 || known <= 0.0 {
        return Ok(ToolResult::error(t, "need two edges and a positive known_mm").cut(&cut));
    }
    let px = (e[e.len() - 1].0 - e[0].0).abs();
    c.mm_per_px = known / px;
    Ok(ToolResult::new(t, "pass", 1.0).values(json!({"mm_per_px": r(c.mm_per_px, 6), "span_px": r(px, 3)}))
        .draw(t.outline(c.fx(), "pass")?).cut(&cut))
}
