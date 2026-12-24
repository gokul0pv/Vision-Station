//! Ellipses, focus, and how much of a region is one colour.
use super::geometry::{cross, fixed_in, profile_edge, raw_plane, ring, too_few};
use crate::base::{pt, verdict, Ctx, Feature, Graphic, Tool, ToolResult, P64};
use crate::py::{r, Settings};
use crate::{PyErr, PyResult};
use serde_json::json;
use std::f64::consts::PI;
use vs_cv::{np, ops, Mat};

pub struct Ellipse {
    pub c: P64,
    pub a: f64,
    pub b: f64,
    pub deg: f64,
}
impl Ellipse {
    pub fn ring(&self) -> Vec<P64> {
        let (s, c) = self.deg.to_radians().sin_cos();
        np::linspace(0.0, 2.0 * PI, 64).iter().map(|u| {
            let (x, y) = (self.a * u.cos(), self.b * u.sin());
            [self.c[0] + x * c - y * s, self.c[1] + x * s + y * c]
        }).collect()
    }
}
/// The ellipse, how far each kept place is off it, and how many were kept.
pub fn fit_ellipse(p: &[P64], ignore: i64) -> PyResult<(Ellipse, Vec<f64>, usize)> {
    let mut p = p.to_vec();
    for k in 0..=ignore {
        let [cx, cy, w, h, deg] = ops::fit_ellipse(&p.iter().map(|q| pt(q[0], q[1])).collect::<Vec<_>>())?.map(f64::from);
        let (a, b) = (w / 2.0, h / 2.0);
        let (s, c) = deg.to_radians().sin_cos();
        let off: Vec<f64> = p.iter().map(|q| {
            let (dx, dy) = (q[0] - cx, q[1] - cy);
            let (u, v) = (dx * c + dy * s, -dx * s + dy * c);
            (((u / a.max(1e-6)).powi(2) + (v / b.max(1e-6)).powi(2)).sqrt() - 1.0) * a.min(b)
        }).collect();
        if p.len() <= 6 || k == ignore {
            return Ok((Ellipse { c: [cx, cy], a, b, deg }, off, p.len()));
        }
        p.remove(np::argmax(&off.iter().map(|v| v.abs()).collect::<Vec<_>>()));
    }
    Err(PyErr::typ("cannot unpack non-iterable NoneType object"))
}

pub fn find_ellipse(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let Some((g, cut)) = raw_plane(t, img, c)? else { return Ok(ToolResult::error(t, "empty region")) };
    let (h, w) = (g.rows() as f64, g.cols() as f64);
    let (cx0, cy0, ax, ay) = ((w - 1.0) / 2.0, (h - 1.0) / 2.0, w / 2.0, h / 2.0);
    let (f_in, f_out) = (t.p.num("search_inner", 0.45)?, t.p.num("search_outer", 1.0)?);
    let n = t.p.whole("num_calipers", 36)?.max(8) as usize;
    let (pol, minc) = (t.p.word("polarity", "any"), t.p.num("min_contrast", 8.0)?);
    let mut guides = vec![];
    for f in [f_in, f_out] {
        let less = if f == f_out { 1.0 } else { 0.0 };
        guides.push(fixed_in(&cut, "poly", &ring(cx0, cy0, ax * f - less, ay * f - less, 48), "search", "")?);
    }
    let fs = np::linspace(f_in, f_out, 48);
    let mut p = vec![];
    for k in 0..n {
        let (s, co) = (2.0 * PI * k as f64 / n as f64).sin_cos();
        let xs: Vec<f32> = fs.iter().map(|f| ((cx0 + ax * f * co) as f32).clamp(0.0, w as f32 - 1.0)).collect();
        let ys: Vec<f32> = fs.iter().map(|f| ((cy0 + ay * f * s) as f32).clamp(0.0, h as f32 - 1.0)).collect();
        let prof = ops::sample(&g, &xs, &ys, ops::BORDER_CONSTANT)?;
        let step = (ax * co).hypot(ay * s) * (f_out - f_in) / 47.0;
        if let Some(e) = profile_edge(&prof, pol, minc, step.max(1e-6))? {
            let f = f_in + (f_out - f_in) * e.0 / 47.0;
            p.push(pt(cx0 + ax * f * co, cy0 + ay * f * s));
        }
    }
    let need = t.p.whole("min_found", 12)?.max(6) as usize;
    if p.len() < need {
        return too_few(t, c, &cut, p.len(), need, guides);
    }
    let places = crate::base::wide(&cut.to_image(&p)?);
    let (e, off, used) = fit_ellipse(&places, t.p.whole("num_to_ignore", 4)?)?;
    let rms = np::mean(&off.iter().map(|v| v * v).collect::<Vec<_>>()).sqrt();
    let max_rms = t.p.num("max_rms", 1.5)?;
    let ok = rms <= max_rms;
    let st = verdict(ok);
    c.publish(t, Feature::Circle { centre: e.c, radius: (e.a + e.b) / 2.0 });
    let mut gr = t.outline(c.fx(), st)?;
    gr.extend(guides);
    gr.push(Graphic::fixed("poly", e.ring(), st, format!("{} {:.1} x {:.1}", t.id, 2.0 * e.a, 2.0 * e.b)));
    gr.extend(cross(e.c, 4.0, st, ""));
    let (major, minor) = (2.0 * e.a.max(e.b), 2.0 * e.a.min(e.b));
    let mut v = json!({"cx": r(e.c[0], 3), "cy": r(e.c[1], 3), "major_px": r(major, 3), "minor_px": r(minor, 3),
                       "angle_deg": r(e.deg, 2), "rms_px": r(rms, 3), "found": p.len(), "used": used});
    if c.mm_per_px > 0.0 {
        v["major_mm"] = r(major * c.mm_per_px, 4);
        v["minor_mm"] = r(minor * c.mm_per_px, 4);
    }
    let why = if ok { String::new() } else { format!("fit error {rms:.2} px over {max_rms:.2}") };
    Ok(ToolResult::new(t, st, (1.0 - rms / (2.0 * max_rms)).max(0.0)).values(v).draw(gr).cut(&cut).why(why))
}

fn focus(m: &Mat) -> PyResult<f64> {
    Ok(np::var(&ops::laplacian(&ops::gray(m)?.to_f32())?.to_vec::<f32>(), 0) as f64)
}
pub fn sharpness(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let mut cut = t.crop(img, c.fx())?;
    if cut.patch.is_empty() {
        return Ok(ToolResult::error(t, "empty region"));
    }
    let score = focus(&cut.patch)?;
    let mut reference = None;
    if let Some(m) = c.reference.as_ref().filter(|_| t.p.yes("relative", true)) {
        cut = t.crop(m, None)?;
        if !cut.patch.is_empty() {
            reference = Some(focus(&cut.patch)?);
        }
    }
    let mut v = json!({"sharpness": r(score, 2)});
    let (ok, why, mark);
    match reference.filter(|x| *x != 0.0) {
        Some(q) => {
            let rel = score / q;
            v["reference"] = r(q, 2);
            v["relative"] = r(rel, 3);
            let limit = t.p.num("min_relative", 0.6)?;
            ok = rel >= limit;
            why = format!("focus {:.0}% of the reference (limit {:.0}%)", 100.0 * rel, 100.0 * limit);
            mark = crate::py::rf(rel, 3);
        }
        None => {
            let limit = t.p.num("min_sharpness", 50.0)?;
            ok = score >= limit;
            why = format!("sharpness {score:.1} under {limit:.1}");
            mark = score / limit.max(1e-6);
        }
    }
    Ok(ToolResult::new(t, verdict(ok), mark.min(1.0)).values(v)
        .draw(t.outline_as(c.fx(), verdict(ok), &format!("{} {score:.0}", t.id))?).cut(&cut)
        .why(if ok { String::new() } else { why }))
}

pub fn color_segment(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let cut = t.crop(img, c.fx())?;
    if cut.patch.is_empty() || !cut.patch.is_colour() {
        return Ok(ToolResult::error(t, "needs a colour region"));
    }
    let hsv = ops::cvt(&cut.patch, ops::BGR2HSV)?;
    let w = |k: &str, d: i64| t.p.whole(k, d).map(|v| v as f64);
    let (h0, h1, s0, v0) = (w("hue_min", 0)?, w("hue_max", 179)?, w("sat_min", 60)?, w("val_min", 40)?);
    let between = |a: f64, b: f64| ops::in_range(&hsv, [a, s0, v0], [b, 255.0, 255.0]);
    let mut m = if h0 <= h1 { between(h0, h1)? } else { ops::or(&between(h0, 179.0)?, &between(0.0, h1)?)? };
    m = ops::morph(&m, ops::OPEN, &ops::ones(3), 1)?;
    let count = |m: &Mat| (0..m.rows()).map(|y| m.row::<u8>(y).iter().filter(|v| **v > 0).count()).sum::<usize>();
    let total = match &cut.mask {
        Some(k) => {
            m = ops::and(&m, k)?;
            count(k)
        }
        None => m.rows() * m.cols(),
    };
    let area = count(&m);
    let pct = 100.0 * area as f64 / total.max(1) as f64;
    let (lo, hi) = (t.p.num_or0("min_pct")?, t.p.num_or0("max_pct")?);
    let mut why = vec![];
    if lo != 0.0 && pct < lo {
        why.push(format!("{pct:.1}% of the region is that colour, under {lo:.1}%"));
    }
    if hi != 0.0 && pct > hi {
        why.push(format!("{pct:.1}% of the region is that colour, over {hi:.1}%"));
    }
    let ok = why.is_empty();
    let st = verdict(ok);
    c.record(t, "LastRun.ColorMask", ops::cvt(&m, ops::GRAY2BGR)?);
    let mut g = t.outline_as(c.fx(), st, &format!("{} {pct:.1}%", t.id))?;
    let found = ops::contours(&m)?;
    let blobs = found.len();
    let mut sized = found.into_iter().map(|q| Ok((ops::contour_area(&q)?, q))).collect::<PyResult<Vec<_>>>()?;
    sized.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, q) in sized.iter().take(12).filter(|(a, _)| *a >= 20.0) {
        let p: Vec<P64> = q.iter().map(|v| v.map(f64::from)).collect();
        g.push(fixed_in(&cut, "poly", &p, st, "")?);
    }
    Ok(ToolResult::new(t, st, ok as i32 as f64).values(json!({"percent": r(pct, 2), "pixels": area, "blobs": blobs}))
        .draw(g).cut(&cut).why(why.join("; ")))
}
