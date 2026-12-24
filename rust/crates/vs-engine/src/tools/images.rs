//! Checks that make a picture for later checks to read.
use crate::base::{top2, verdict, Ctx, Tool, ToolResult};
use crate::py::{self, r, Dict, Settings};
use crate::{PyErr, PyResult};
use serde_json::json;
use vs_cv::ops::{self, Mat3};
use vs_cv::{np, Mat};

fn odd(k: i64) -> i32 {
    let k = k.max(1);
    (if k % 2 == 1 { k } else { k + 1 }) as i32
}

/// One operator: picture in, picture of the same size out.
pub fn apply(img: &Mat, op: &str, p: &Dict) -> PyResult<Mat> {
    let k = odd(p.whole("kernel", 5)?);
    let out = match op {
        "smooth" => ops::gaussian(img, k, k)?,
        "median" => ops::median_blur(img, k)?,
        "sharpen" => {
            let blur = ops::gaussian(img, k, k)?;
            let a = p.num("amount", 1.0)?;
            ops::add_weighted(img, 1.0 + a, &blur, -a, 0.0)?
        }
        "equalize" => {
            let clip = p.num("amount", 2.0)?;
            if img.is_colour() {
                let mut lab = ops::cvt(img, ops::BGR2LAB)?;
                let l = ops::clahe(&lab.plane(0), clip)?;
                for y in 0..lab.rows() {
                    lab.row_mut::<u8>(y).chunks_exact_mut(3).zip(l.row::<u8>(y)).for_each(|(p, v)| p[0] = *v);
                }
                ops::cvt(&lab, ops::LAB2BGR)?
            } else {
                ops::clahe(img, clip)?
            }
        }
        "threshold" => {
            let g = ops::gray(img)?;
            match p.word("threshold_mode", "otsu") {
                "fixed" => ops::threshold(&g, p.whole("level", 128)? as f64, 255.0, ops::THRESH_BINARY)?.1,
                "adaptive" => ops::adaptive(&g, odd((k as i64 * 6).max(3)), -p.num("level", 0.0)? / 10.0)?,
                _ => ops::threshold(&g, 0.0, 255.0, ops::THRESH_OTSU)?.1,
            }
        }
        "erode" | "dilate" | "open" | "close" => {
            let se = ops::element(ops::SHAPE_ELLIPSE, k, k)?;
            let it = p.whole("iterations", 1)?.max(1) as i32;
            let kind = match op {
                "erode" => ops::ERODE,
                "dilate" => ops::DILATE,
                "open" => ops::OPEN,
                _ => ops::CLOSE,
            };
            ops::morph(img, kind, &se, it)?
        }
        "edges" => {
            let g = ops::gray(img)?.to_f32();
            let mag = ops::magnitude(&ops::sobel(&g, 1, 0)?, &ops::sobel(&g, 0, 1)?)?;
            let f = (255.0 / (np::percentile_f32(&mag.to_vec(), 99.5) as f64).max(1.0)) as f32;
            mag.map::<f32, u8>(|v| (v * f).clamp(0.0, 255.0) as u8)
        }
        "invert" => img.map::<u8, u8>(|v| 255 - v),
        "channel" if img.is_colour() => img.plane(match p.word("channel", "green") {
            "blue" => 0,
            "red" => 2,
            _ => 1,
        }),
        "channel" => img.clone(),
        "gain" => {
            let (a, l) = (p.num("amount", 1.0)? as f32, p.num("level", 0.0)? as f32);
            img.map::<u8, u8>(|v| (v as f32 * a + l).clamp(0.0, 255.0) as u8)
        }
        _ => return Err(PyErr::value(format!("unknown operator {}", py::quoted(op)))),
    };
    if out.is_colour() { Ok(out) } else { Ok(ops::cvt(&out, ops::GRAY2BGR)?) }
}

pub fn image_process(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let op = t.p.word("operator", "smooth");
    let out = match apply(img, op, &t.p) {
        Ok(o) => o,
        Err(e) => return Ok(ToolResult::error(t, e.to_string())),
    };
    let v = json!({"operator": op, "size": format!("{}x{}", out.cols(), out.rows())});
    c.images.insert(t.id.clone(), out);
    Ok(ToolResult::new(t, "pass", 1.0).values(v))
}

fn made(t: &Tool, c: &mut Ctx, cur: Mat, reference: Option<Mat>, mut v: serde_json::Value) -> PyResult<ToolResult> {
    v["width"] = cur.cols().into();
    v["height"] = cur.rows().into();
    c.record(t, "LastRun.OutputImage", cur.clone());
    c.images.insert(t.id.clone(), cur);
    if let Some(m) = reference {
        c.ref_images.insert(t.id.clone(), m);
    }
    Ok(ToolResult::new(t, "pass", 1.0).values(v).draw(t.outline_as(c.fx(), "pass", &t.id)?))
}

pub fn affine_transform(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let k = t.p.num("scale", 1.0)?;
    let k = if k == 0.0 { 1.0 } else { k };
    let make = |m: &Mat, fx: Option<&Mat3>| -> PyResult<Option<Mat>> {
        let p = t.crop(m, fx)?.patch;
        if p.is_empty() {
            return Ok(None);
        }
        if k == 1.0 {
            return Ok(Some(p));
        }
        Ok(Some(ops::rescale(&p, k, if k > 1.0 { ops::CUBIC } else { ops::AREA })?))
    };
    let Some(cur) = make(img, c.fx())? else { return Ok(ToolResult::error(t, "empty region")) };
    let reference = c.reference.as_ref().map(|m| make(m, None)).transpose()?.flatten();
    made(t, c, cur, reference, json!({"scale": k}))
}

fn unwrap(t: &Tool, img: &Mat, fx: Option<&Mat3>) -> PyResult<Option<Mat>> {
    let Some([x, y, w, h]) = t.roi else { return Ok(None) };
    let (mut cx, mut cy) = (x + w / 2.0, y + h / 2.0);
    let mut start = t.p.num("start_angle", 0.0)?;
    if let Some(m) = fx {
        (cx, cy) = (m[0][0] * cx + m[0][1] * cy + m[0][2], m[1][0] * cx + m[1][1] * cy + m[1][2]);
        start += m[1][0].atan2(m[0][0]).to_degrees();
    }
    let r_out = w.min(h) / 2.0;
    let r_in = r_out * t.p.num("inner_radius", 0.5)?;
    let rows = py::ri(r_out - r_in).max(4) as usize;
    let wide = t.p.whole("width", 0)?;
    let wide = if wide != 0 { wide } else { py::ri(2.0 * std::f64::consts::PI * (r_in + r_out) / 2.0).max(16) } as usize;
    let sweep = t.p.num("sweep", 360.0)?;
    let sign = if t.p.word("direction", "clockwise") == "counterclockwise" { -1.0 } else { 1.0 };
    let dir: Vec<(f64, f64)> = (0..wide)
        .map(|i| ((start + sign * sweep * i as f64 / wide as f64) * (std::f64::consts::PI / 180.0)).sin_cos()).collect();
    let (mut mx, mut my) = (Mat::zeros::<f32>(rows, wide, 1), Mat::zeros::<f32>(rows, wide, 1));
    for j in 0..rows {
        let rad = r_out - (r_out - r_in) * j as f64 / (rows - 1).max(1) as f64;
        for (o, (_, c)) in mx.row_mut::<f32>(j).iter_mut().zip(&dir) {
            *o = (cx + rad * c) as f32;
        }
        for (o, (s, _)) in my.row_mut::<f32>(j).iter_mut().zip(&dir) {
            *o = (cy + rad * s) as f32;
        }
    }
    Ok(Some(ops::remap(img, &mx, Some(&my), ops::BORDER_REPLICATE)?))
}
pub fn polar_unwrap(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let Some(cur) = unwrap(t, img, c.fx())? else { return Ok(ToolResult::error(t, "no region")) };
    let reference = c.reference.as_ref().map(|m| unwrap(t, m, None)).transpose()?.flatten();
    let v = json!({"inner_radius": t.p.num("inner_radius", 0.5)?});
    made(t, c, cur, reference, v)
}

pub fn image_combine(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let Some(mut m) = c.reference.clone() else { return Ok(ToolResult::error(t, "needs a reference image")) };
    let (w, h) = (img.cols() as i32, img.rows() as i32);
    if let Some(f) = c.fx() {
        m = ops::warp_affine(&m, &top2(f), w, h, ops::LINEAR, ops::BORDER_REPLICATE)?;
    }
    if !m.same_shape(img) {
        m = ops::resize(&m, w, h, ops::LINEAR)?;
    }
    let op = t.p.word("operation", "difference");
    let out = match op {
        "subtract" => ops::subtract(img, &m)?,
        "subtract_reference_from" => ops::subtract(&m, img)?,
        "minimum" => ops::min(img, &m)?,
        "maximum" => ops::max(img, &m)?,
        "average" => ops::add_weighted(img, 0.5, &m, 0.5, 0.0)?,
        _ => ops::absdiff(img, &m)?,
    };
    c.record(t, "LastRun.OutputImage", out.clone());
    c.images.insert(t.id.clone(), out);
    let diff = np::mean_u8(&ops::absdiff(img, &m)?);
    Ok(ToolResult::new(t, verdict(true), 1.0).values(json!({"operation": op, "mean_difference": r(diff, 2)})))
}
