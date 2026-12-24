//! Pixels to millimetres: one length measured once, for the whole job.
use crate::base::P64;
use crate::calibration::Lens;
use crate::py::{self, Dict, PyResult};
use crate::tools::measure;
use serde_json::{json, Value};
use vs_cv::{ops, Mat};

/// Pixels either side of the line averaged into the profile.
pub const BAND: i64 = 12;

/// How far from each drawn end an edge is looked for.
pub fn window_for(length: f64) -> i64 {
    py::ri(0.12 * length).clamp(8, 80)
}

pub struct Span {
    pub px: f64,
    pub a: P64,
    pub b: P64,
    pub snapped: bool,
    pub drawn_px: f64,
}
/// A drawn line's length; with `snap` each end moves to the strongest edge
/// near it.
pub fn measure_line(img: Option<&Mat>, p0: P64, p1: P64, snap: bool, polarity: &str, min_contrast: f64) -> PyResult<Span> {
    let drawn = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
    let as_drawn = Span { px: drawn, a: p0, b: p1, snapped: false, drawn_px: drawn };
    let Some(img) = img.filter(|_| snap && drawn >= 4.0) else { return Ok(as_drawn) };
    let win = window_for(drawn);
    let (ux, uy) = ((p1[0] - p0[0]) / drawn, (p1[1] - p0[1]) / drawn);
    let (nx, ny) = (-uy, ux);
    let (w, h) = (py::ri(drawn + 2.0 * win as f64) + 1, 2 * BAND + 1);
    let (m, b) = (win as f64, BAND as f64);
    let map = [[ux, nx, p0[0] - m * ux - b * nx], [uy, ny, p0[1] - m * uy - b * ny]].map(|r| r.map(|v| v as f32 as f64));
    let strip = ops::warp_affine(img, &map, w as i32, h as i32, ops::LINEAR | ops::WARP_INVERSE, ops::BORDER_REPLICATE)?;
    let cand = measure::profile(&strip, "x", polarity)?;
    let e = measure::end_edges(&cand, 2 * win, min_contrast);
    let [a, b] = e[..] else { return Ok(as_drawn) };
    let (ea, eb) = (a.0 - win as f64, b.0 - win as f64);
    Ok(Span {
        px: (eb - ea).abs(), a: [p0[0] + ea * ux, p0[1] + ea * uy], b: [p0[0] + eb * ux, p0[1] + eb * uy],
        snapped: true, drawn_px: drawn,
    })
}

/// A length check's region along a drawn line.
pub fn check_region(p0: P64, p1: P64) -> Value {
    let len = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
    let win = window_for(len);
    let (w, h) = (len + 2.0 * win as f64, (2 * BAND + 1) as f64);
    let (cx, cy) = ((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0);
    let ang = (p1[1] - p0[1]).atan2(p1[0] - p0[0]).to_degrees();
    json!({"roi": [py::ri(cx - w / 2.0), py::ri(cy - h / 2.0), py::ri(w), h as i64], "angle": py::r(ang, 4),
           "shape": "rect", "axis": "x", "pick": "ends", "end_window": 2 * win})
}

/// mm per pixel and the picture width it was set on; 0, 0 when not set.
pub fn job_scale(spec: &Dict) -> PyResult<(f64, i64)> {
    let mm = spec.get("mm_per_px").filter(|v| py::truthy(Some(v))).and_then(|v| py::float(v).ok()).unwrap_or(0.0);
    let w = spec.get("scale").and_then(|s| s.get("image_size")).and_then(|s| s.get(0)).filter(|v| py::truthy(Some(v)));
    Ok((mm, w.map_or(Ok(0), py::int)?))
}
/// The scale for this picture, following its width when the camera was set to
/// another resolution than the scale was made at.
pub fn for_frame(spec: &Dict, lens: Option<&Lens>, frame: &Mat) -> PyResult<f64> {
    let (mut mm, mut width) = job_scale(spec)?;
    if let Some(l) = lens.filter(|_| mm == 0.0) {
        (mm, width) = (l.mm_per_px, l.width());
    }
    if mm != 0.0 && width != 0 && frame.cols() as i64 != width {
        mm *= width as f64 / frame.cols() as f64;
    }
    Ok(mm)
}
pub fn describe(mm: f64) -> String {
    if mm == 0.0 {
        return "Not set - lengths are in pixels".into();
    }
    format!("1 px = {mm:.6} mm   ({:.3} px per mm)", 1.0 / mm)
}
