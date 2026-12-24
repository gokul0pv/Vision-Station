//! Dents and scratches: what differs from the reference once the light is
//! evened out.
use crate::base::{top2, verdict, Ctx, Graphic, Tool, ToolResult};
use crate::py::{r, Settings};
use crate::PyResult;
use serde_json::json;
use vs_cv::{np, ops, Mat};

pub fn defect_diff(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let Some(reference) = c.reference.clone() else {
        return Ok(ToolResult::error(t, "reference image required"));
    };
    let (h, w) = (img.rows() as i64, img.cols() as i64);
    let reference = match c.fx() {
        Some(m) => ops::warp_affine(&reference, &top2(m), w as i32, h as i32, ops::LINEAR, ops::BORDER_REPLICATE)?,
        None if (reference.rows(), reference.cols()) != (img.rows(), img.cols()) => {
            ops::resize(&reference, w as i32, h as i32, ops::LINEAR)?
        }
        None => reference,
    };
    let [x, y, cw, ch] = t.mapped_roi(c.fx())?.unwrap_or([0, 0, w, h]);
    let (mut x, mut y) = (x.max(0), y.max(0));
    let (cw, ch) = (cw.min(w - x), ch.min(h - y));
    let grey = |m: &Mat, x0, y0, x1, y1| ops::cvt(&m.slice(y0, y1, x0, x1), ops::BGR2GRAY);
    let mut a = grey(&reference, x, y, x + cw, y + ch)?;
    let mut b = grey(img, x, y, x + cw, y + ch)?;
    // a part a few pixels off is not a defect: it is looked for near its place
    let pad = t.p.whole_or0("search_pad")?;
    if pad > 0 && cw.min(ch) >= 8 {
        let (x0, y0) = ((x - pad).max(0), (y - pad).max(0));
        let near = grey(img, x0, y0, (x + cw + pad).min(w), (y + ch + pad).min(h))?;
        if near.rows() as i64 > ch && near.cols() as i64 > cw && np::std_u8(&a) > 1.0 {
            let [mx, my] = ops::min_max(&ops::match_template(&near, &a, ops::TM_CCOEFF_NORMED)?)?.max_at.map(i64::from);
            (x, y) = (x0 + mx, y0 + my);
            b = near.slice(my, my + ch, mx, mx + cw);
        }
    }
    let blur = (t.p.whole("illum_blur", 51)? | 1) as i32;
    let even = |m: &Mat| -> PyResult<Mat> {
        Ok(ops::gaussian(&ops::divide(m, &ops::gaussian(m, blur, blur)?, 128.0)?, 3, 3)?)
    };
    a = even(&a)?;
    b = even(&b)?;
    let thr = t.p.whole("threshold", 22)? as f64;
    let mut m = ops::threshold(&ops::absdiff(&a, &b)?, thr, 255.0, ops::THRESH_BINARY)?.1;
    let k = t.p.whole("open_px", 2)?;
    if k > 0 {
        m = ops::morph(&m, ops::OPEN, &ops::ones(k as usize), 1)?;
    }
    m = ops::morph(&m, ops::CLOSE, &ops::ones(3), 1)?;
    let min_area = t.p.num("min_area", 25.0)?;
    let elong = t.p.num("scratch_elongation", 3.5)?;
    let own = t.p.num("mm_per_px", 0.0)?;
    let mm = if own != 0.0 { own } else { c.mm_per_px };
    let (mut defects, mut g, mut worst, mut scratches) = (vec![], t.outline(c.fx(), "pass")?, 0, 0);
    for q in ops::contours(&m)? {
        let area = ops::contour_area(&q)?;
        if area < min_area {
            continue;
        }
        let [_, _, rw, rh, _] = ops::min_area_rect(&q)?.map(f64::from);
        let (long, short) = (rw.max(rh), rw.min(rh).max(1e-6));
        let kind = if long / short >= elong { "scratch" } else { "dent" };
        scratches += (kind == "scratch") as usize;
        worst = worst.max(area as i64);
        let [bx, by, bw, bh] = ops::bounding_rect(&q)?.map(i64::from);
        let mut d = json!({"kind": kind, "area_px": area as i64, "length_px": r(long, 1), "x": bx + x, "y": by + y,
                           "w": bw, "h": bh});
        if mm != 0.0 {
            d["length_mm"] = r(long * mm, 3);
            d["area_mm2"] = r(area * mm * mm, 4);
        }
        defects.push(d);
        let (dx, dy) = ((bx + x) as f64, (by + y) as f64);
        g.push(Graphic::new("rect", vec![[dx, dy], [dx + bw as f64, dy + bh as f64]], "fail", kind));
    }
    let max_a = t.p.num("max_area_px", 0.0)?;
    let n = defects.len();
    let ok = n as i64 <= t.p.whole("max_defects", 0)? && (max_a == 0.0 || worst as f64 <= max_a);
    let why = if ok { String::new() } else { format!("{n} defect(s), largest {worst}px") };
    Ok(ToolResult::new(t, verdict(ok), ok as i32 as f64)
        .values(json!({"defect_count": n, "scratches": scratches, "dents": n - scratches, "largest_area_px": worst,
                       "defects": defects}))
        .draw(g).why(why))
}
