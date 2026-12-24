//! Turning a camera's picture, and making white white.
use crate::{CameraError, Result};
use vs_cv::{np, ops, Mat};

/// The OpenCV code of a clockwise turn still to be done by the computer.
pub fn turn_code(rotation: f64, done_on_sensor: bool) -> Option<i32> {
    let rot = rotation.rem_euclid(360.0);
    if rot == 90.0 {
        Some(0)
    } else if rot == 270.0 {
        Some(2)
    } else if rot == 180.0 && !done_on_sensor {
        Some(1)
    } else {
        None
    }
}

/// Clockwise, keeping everything the sensor saw.
pub fn rotate_frame(frame: &Mat, angle: f64) -> Result<Mat> {
    let angle = angle.rem_euclid(360.0);
    if angle == 0.0 {
        return Ok(frame.clone());
    }
    if let Some(code) = turn_code(angle, false) {
        return Ok(ops::rotate(frame, code)?);
    }
    let (w, h) = (frame.cols() as f64, frame.rows() as f64);
    let mut m = ops::rotation((w - 1.0) / 2.0, (h - 1.0) / 2.0, -angle);
    let size = |r: &[f64; 3]| (r[0].abs() * w + r[1].abs() * h).ceil();
    let (nw, nh) = (size(&m[0]), size(&m[1]));
    m[0][2] += (nw - w) / 2.0;
    m[1][2] += (nh - h) / 2.0;
    Ok(ops::warp_affine(frame, &m, nw as i32, nh as i32, ops::LINEAR, ops::BORDER_CONSTANT)?)
}

/// The whitest things in view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct White {
    /// B, G, R
    pub mean: [f64; 3],
    /// Which colours are burnt out there: their mean is only a lower bound.
    pub clipped: [bool; 3],
}

/// The mean of the whitest pixels, ranked by their weakest colour so that a
/// bright yellow or green part does not count as white; None when nothing
/// light is in view.
pub fn white_patch(img: &Mat) -> Option<White> {
    if img.channels() != 3 {
        return None;
    }
    let (share, min_pixels) = (0.005, 150);
    let mut px: Vec<[f32; 3]> = vec![];
    for y in (0..img.rows()).step_by(4) {
        px.extend(img.row::<u8>(y).chunks_exact(3).step_by(4).map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]));
    }
    if px.len() < min_pixels {
        return None;
    }
    let weakest: Vec<f32> = px.iter().map(|p| p[0].min(p[1]).min(p[2])).collect();
    let n = min_pixels.max((px.len() as f64 * share) as usize);
    let order = np::argsort(&weakest);
    let top: Vec<[f32; 3]> = order[order.len() - n..].iter().map(|&i| px[i]).collect();
    let strongest: Vec<f32> = top.iter().map(|p| p[0].max(p[1]).max(p[2])).collect();
    if np::mean(&strongest) < 60.0 {
        return None; // in the dark, or no white in view
    }
    let mut sum = [0f32; 3];
    for p in &top {
        for (s, v) in sum.iter_mut().zip(p) {
            *s += v;
        }
    }
    let mean = sum.map(|s| s / n as f32);
    Some(White { mean: mean.map(f64::from), clipped: mean.map(|v| v >= 245.0) })
}

/// What `balance_on_white` needs of a camera; `CameraThread` has it.
pub trait WhiteBalance {
    /// The red, green and blue gains now; None when the camera has none.
    fn ratios(&mut self) -> Result<Option<[f64; 3]>>;
    /// False when they were not set.
    fn set_ratios(&mut self, red: f64, blue: f64, green: f64) -> Result<bool>;
}

/// Makes the whitest things in view white: (done, what to tell the user).
/// Each step is checked on a fresh frame from `grab`; green is the reference.
/// When green is burnt out, less red and blue would make even a white card
/// green: `dim` is asked for less light (false: it cannot), else the gains are
/// left alone. A balance that did not work out is taken back. Python's own
/// numbers are `steps` 8 and `tol` 0.03.
///
/// The camera's own "Balance Once" makes the average of the whole picture
/// grey, and a board is mostly green: every picture came out pink.
pub fn balance_on_white(cam: &mut dyn WhiteBalance, grab: &mut dyn FnMut() -> Result<Option<Mat>>, steps: usize, tol: f64,
                        mut dim: Option<&mut dyn FnMut() -> bool>) -> Result<(bool, String)> {
    let mut original = None;
    let mut run = || -> Result<(bool, &'static str)> {
        for attempt in 0..=steps {
            let Some(White { mean: [b, g, r], clipped: [cb, cg, cr] }) = grab()?.as_ref().and_then(white_patch) else {
                return Ok((false, "nothing white in view - switch the light on and put a white label or card under the camera"));
            };
            if cg {
                if attempt < steps && dim.as_mut().is_some_and(|d| d()) {
                    continue;
                }
                return Ok((false, "white is overexposed - reduce the light or exposure"));
            }
            if !(cb || cr) && g > 0.0 && (r - g).abs().max((b - g).abs()) <= tol * g {
                return Ok((true, "white balanced"));
            }
            if attempt == steps {
                break;
            }
            let Some([red, green, blue]) = cam.ratios()? else {
                return Ok((false, "this camera cannot set its colour gains"));
            };
            original.get_or_insert([red, green, blue]);
            if green == 0.0 {
                return Err(CameraError("float division by zero".into()));
            }
            // fixed settings use green = 1: account for an earlier automatic gain
            let red = red / green * if cr { 0.6 } else { g / r.max(1.0) };
            let blue = blue / green * if cb { 0.6 } else { g / b.max(1.0) };
            if !cam.set_ratios(red.clamp(0.1, 15.98), blue.clamp(0.1, 15.98), 1.0)? {
                return Ok((false, "the camera did not apply the colour gains"));
            }
        }
        Ok((false, "white balance did not settle - put a white card under the camera"))
    };
    let got = run();
    if let (Some([r, g, b]), false) = (original, matches!(got, Ok((true, _)))) {
        cam.set_ratios(r, b, g)?;
    }
    got.map(|(ok, text)| (ok, text.to_string()))
}
