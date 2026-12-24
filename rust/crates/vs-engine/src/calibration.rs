//! Lens distortion, measured from photographs of a checkerboard and taken out
//! of every picture before a check sees it.
use crate::py::{self, Dict, PyErr, PyResult};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::{Arc, Mutex};
use vs_cv::ops::{self, Mat3, Pt};
use vs_cv::{np, Mat};

pub const FILE: &str = "calibration.json";

type Maps = Arc<(Mat, Mat)>;
type MapKey = (i32, i32, Vec<u64>);
static MAPS: Mutex<Vec<(MapKey, Maps)>> = Mutex::new(vec![]);

#[derive(Debug, Clone)]
pub struct Lens {
    k: Mat3,
    d: Vec<f64>,
    size: [f64; 2],
    pub mm_per_px: f64,
    pub raw: Dict,
}
impl Lens {
    pub fn new(raw: Dict) -> PyResult<Lens> {
        let bad = || PyErr::value("calibration.json is not complete");
        let nums = |v: &Value| v.as_array().ok_or_else(bad)?.iter().map(py::float).collect::<PyResult<Vec<f64>>>();
        let get = |k: &str| raw.get(k).ok_or_else(|| PyErr::new("KeyError", py::quoted(k)));
        let rows = get("camera_matrix")?.as_array().ok_or_else(bad)?;
        let mut k = [[0.0; 3]; 3];
        for (to, r) in k.iter_mut().zip(rows) {
            *to = nums(r)?.try_into().map_err(|_| bad())?;
        }
        let size = nums(get("image_size")?)?.try_into().map_err(|_| bad())?;
        let mm = raw.get("mm_per_px").filter(|v| py::truthy(Some(v))).map_or(Ok(0.0), py::float)?;
        Ok(Lens { k, d: nums(get("dist_coeffs")?)?, size, mm_per_px: mm, raw })
    }
    /// The width the calibration was made at.
    pub fn width(&self) -> i64 {
        self.size[0] as i64
    }
}

pub fn load(folder: &Path) -> PyResult<Option<Lens>> {
    let p = folder.join(FILE);
    if !p.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&p).map_err(|e| PyErr::new("OSError", e.to_string()))?;
    let d: Dict = serde_json::from_str(&text).map_err(|e| PyErr::value(e.to_string()))?;
    if d.is_empty() { Ok(None) } else { Lens::new(d).map(Some) }
}

pub fn undistort(img: &Mat, l: &Lens) -> PyResult<Mat> {
    let (h, w) = (img.rows() as i32, img.cols() as i32);
    let mut k = l.k;
    if (w as f64, h as f64) != (l.size[0], l.size[1]) {
        // another resolution than calibrated
        let s = [w as f64 / l.size[0], h as f64 / l.size[1], 1.0];
        for (r, f) in k.iter_mut().zip(s) {
            r.iter_mut().for_each(|v| *v *= f);
        }
    }
    let key = (w, h, k.iter().flatten().chain(&l.d).map(|v| v.to_bits()).collect());
    let hit = MAPS.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(q, _)| *q == key).map(|m| m.1.clone());
    let maps = match hit {
        Some(m) => m,
        None => {
            let m = Arc::new(ops::undistort_maps(&k, &l.d, w, h)?);
            let mut all = MAPS.lock().unwrap_or_else(|e| e.into_inner());
            if all.len() > 8 {
                all.remove(0);
            }
            all.push((key, m.clone()));
            m
        }
    };
    Ok(ops::remap(img, &maps.0, Some(&maps.1), ops::BORDER_REPLICATE)?)
}

/// pattern: inner corners, columns and rows.
pub fn calibrate(images: &[Mat], pattern: [usize; 2], square_mm: f64) -> PyResult<Dict> {
    let [cols, rows] = pattern;
    let obj: Vec<[f32; 3]> = (0..rows)
        .flat_map(|y| (0..cols).map(move |x| [x as f32 * square_mm as f32, y as f32 * square_mm as f32, 0.0]))
        .collect();
    let (mut views, mut used, mut rejected, mut size): (Vec<Vec<Pt>>, _, _, _) = (vec![], vec![], vec![], [0, 0]);
    for (i, im) in images.iter().enumerate() {
        size = [im.cols(), im.rows()];
        match ops::chessboard(&ops::gray(im)?, cols, rows)? {
            Some(c) => {
                views.push(c);
                used.push(i);
            }
            None => rejected.push(i),
        }
    }
    if used.len() < 3 {
        return Err(PyErr::value(format!(
            "the board was found in only {} image(s); at least 3 are needed and 8-15 is better", used.len())));
    }
    let (rms, k, d) = ops::calibrate(&obj, &views, size[0] as i32, size[1] as i32)?;
    let mut spans = vec![];
    for v in &views {
        let u = ops::undistort_points(v, &k, &d)?;
        let gap = |a: Pt, b: Pt| np::norm(&[b[0] - a[0], b[1] - a[1]]);
        let along: Vec<f32> = (0..rows).flat_map(|y| (1..cols).map(move |x| (y * cols + x - 1, y * cols + x)))
            .map(|(a, b)| gap(u[a], u[b])).collect();
        let down: Vec<f32> = (1..rows).flat_map(|y| (0..cols).map(move |x| ((y - 1) * cols + x, y * cols + x)))
            .map(|(a, b)| gap(u[a], u[b])).collect();
        spans.push(np::mean(&along));
        spans.push(np::mean(&down));
    }
    let out = json!({"camera_matrix": k, "dist_coeffs": d, "image_size": size, "rms_px": rms,
        "mm_per_px": square_mm / np::mean(&spans) as f64, "pattern": pattern, "square_mm": square_mm,
        "images_used": used, "images_rejected": rejected});
    Ok(out.as_object().cloned().unwrap_or_default())
}
