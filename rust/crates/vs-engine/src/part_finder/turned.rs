//! Parts that lie at an angle, and copies of a part found by its look.
use super::{net, Part, Stop};
use crate::py::{rf, ri};
use crate::PyResult;
use std::cmp::Ordering;
use vs_cv::ops::{self, Pt, AREA};
use vs_cv::{np, Mat};

/// For "any angle" every this many degrees: a part 0 to 7 degrees off a pass
/// is still seen.
const STEP: f64 = 22.5;

fn quarter(a: f64) -> f64 {
    (a + 45.0).rem_euclid(90.0) - 45.0
}
/// The turns searched, -45 to 45 degrees, 0 first. A quarter turn is the same
/// pass: parts lie both ways round on a board.
pub(super) fn turns(area: f64, any: bool) -> Vec<f64> {
    let mut out = vec![0.0];
    let mut add = |a: f64| {
        let a = quarter(a);
        let a = if a == -45.0 { 45.0 } else { a };
        if out.iter().all(|b| quarter(a - b).abs() > 3.0) {
            out.push(rf(a, 2));
        }
    };
    add(area);
    if any {
        for k in 1..=2 {
            add(k as f64 * STEP);
            add(-k as f64 * STEP);
        }
    }
    out
}
/// The same turned box with its angle between -45 and 45 degrees.
pub(super) fn fold(w: f64, h: f64, a: f64) -> (f64, f64, f64) {
    let a = (a + 90.0).rem_euclid(180.0) - 90.0;
    if a > 45.0 { (h, w, a - 90.0) } else if a <= -45.0 { (h, w, a + 90.0) } else { (w, h, a) }
}
pub(crate) fn corners(area: [f64; 4], angle: f64) -> PyResult<[Pt; 4]> {
    let [x, y, w, h] = area;
    Ok(ops::box_points(&[x + w / 2.0, y + h / 2.0, w, h, angle].map(|v| v as f32))?)
}

/// An upright copy of a turned area. Parts and print are found in it, and
/// `back` puts one into the picture, turned with the area.
pub struct View {
    pub picture: Mat,
    angle: f64,
    centre: (f64, f64),
}
impl View {
    pub fn of(img: &Mat, area: [f64; 4], angle: f64) -> PyResult<View> {
        let [x, y, w, h] = area;
        let (w, h) = (ri(w).max(1), ri(h).max(1));
        let (fw, fh) = (w as f64, h as f64);
        let (sa, ca) = angle.to_radians().sin_cos();
        let (cx, cy) = (x + fw / 2.0, y + fh / 2.0);
        let m = [[ca, -sa, cx - ca * fw / 2.0 + sa * fh / 2.0], [sa, ca, cy - sa * fw / 2.0 - ca * fh / 2.0]].map(|r| r.map(|v| v as f32 as f64));
        let picture = ops::warp_affine(img, &m, w as i32, h as i32, ops::LINEAR | ops::WARP_INVERSE, ops::BORDER_REPLICATE)?;
        Ok(View { picture, angle, centre: (cx, cy) })
    }
    pub fn back(&self, p: &Part) -> Part {
        let [x, y, w, h] = p.rect.map(|v| v as f64);
        let (sa, ca) = self.angle.to_radians().sin_cos();
        let u = x + w / 2.0 - self.picture.cols() as f64 / 2.0;
        let v = y + h / 2.0 - self.picture.rows() as f64 / 2.0;
        let (px, py) = (self.centre.0 + ca * u - sa * v, self.centre.1 + sa * u + ca * v);
        let a = self.angle.rem_euclid(360.0);
        let a = if a > 180.0 { a - 360.0 } else { a };
        Part {
            rect: [ri(px - w / 2.0), ri(py - h / 2.0), p.rect[2], p.rect[3]],
            angle: rf((a + p.angle + 180.0).rem_euclid(360.0) - 180.0, 2),
            ..p.clone()
        }
    }
}
/// The picture round an area turned by `turn`, big enough for the area and the
/// board round it, and the area's upright box in it.
pub(super) fn view(img: &Mat, area: [f64; 4], angle: f64, turn: f64) -> PyResult<(View, [f64; 4])> {
    let [x, y, w, h] = area;
    let (cx, cy) = (x + w / 2.0, y + h / 2.0);
    let (s, c) = (angle - turn).to_radians().sin_cos();
    let (s, c) = (s.abs(), c.abs());
    let (iw, ih) = (w * c + h * s, w * s + h * c);
    let m = net::net()?.widest();
    let (cw, ch) = (ri(iw.max(m)) as f64, ri(ih.max(m)) as f64);
    let v = View::of(img, [cx - cw / 2.0, cy - ch / 2.0, cw, ch], turn)?;
    Ok((v, [(cw - iw) / 2.0, (ch - ih) / 2.0, iw, ih].map(|v| ri(v) as f64)))
}
/// The part's own picture, upright to it.
pub(crate) fn part_patch(img: &Mat, p: &Part) -> PyResult<Mat> {
    let [x, y, w, h] = p.rect;
    if p.angle != 0.0 {
        return Ok(View::of(img, p.rect.map(|v| v as f64), p.angle)?.picture);
    }
    Ok(img.slice(y.max(0), (y + h).min(img.rows() as i64), x.max(0), (x + w).min(img.cols() as i64)))
}

/// The angle of a picture's straight edges, -45 to 45 degrees, and how much
/// they agree, 0 to 1. A body and its leads lie square to each other, so a
/// part turned 20 degrees gives 20.
pub fn edge_angle(m: &Mat) -> PyResult<(f64, f64)> {
    if m.rows().min(m.cols()) < 5 {
        return Ok((0.0, 0.0));
    }
    let g = ops::gaussian(&ops::gray(m)?.to_f32(), 3, 3)?;
    let (gx, gy) = (ops::sobel(&g, 1, 0)?.to_vec::<f32>(), ops::sobel(&g, 0, 1)?.to_vec::<f32>());
    let w: Vec<f32> = gx.iter().zip(&gy).map(|(x, y)| x * x + y * y).collect();
    let total = np::sum(&w) as f64;
    if total <= 1e-6 {
        return Ok((0.0, 0.0));
    }
    let part = |f: fn(f32) -> f32| {
        let v: Vec<f32> = gx.iter().zip(&gy).zip(&w).map(|((x, y), w)| w * f(y.atan2(*x) * 4.0)).collect();
        np::sum(&v) as f64
    };
    let (re, im) = (part(f32::cos), part(f32::sin));
    let a = im.atan2(re).to_degrees() / 4.0;
    Ok((if a <= -45.0 { 45.0 } else { a }, re.hypot(im) / total))
}
/// The part's own edges say it is turned. In a turned copy the network also
/// boxes parts and pads that lie square to the picture; less than 10 degrees
/// the straight pass sees anyway.
pub(super) fn tilted(img: &Mat, p: &Part) -> PyResult<bool> {
    let (a, agree) = edge_angle(&part_patch(img, p)?)?;
    Ok(agree >= 0.3 && quarter(p.angle + a).abs() >= 10.0)
}
/// The part's edges lie nearer the area's turn than square to the picture.
pub(super) fn nearer_turn(img: &Mat, p: &Part) -> PyResult<bool> {
    let (a, _) = edge_angle(&part_patch(img, p)?)?;
    Ok(quarter(a).abs() <= quarter(p.angle + a).abs())
}

/// The share of the first turned box that the second covers.
pub fn overlap(a: &[f64; 5], b: &[f64; 5]) -> PyResult<f64> {
    if (a[0] - b[0]).abs() + (a[1] - b[1]).abs() > a[2] + a[3] + b[2] + b[3] {
        return Ok(0.0);
    }
    Ok(ops::shared_area(&a.map(|v| v as f32), &b.map(|v| v as f32))? / (a[2] * a[3]))
}

/// A part's look, searched for in an area, turned as well.
pub struct Look<'a> {
    pub picture: &'a Mat,
    pub least: f64,
    /// degrees tried
    pub angles: &'a [i64],
    pub stop: Stop<'a>,
}
/// Every place that looks like a picture. `img` may be grey already.
pub fn find_similar(img: &Mat, look: &Look, area: Option<[f64; 4]>, area_angle: f64, most: usize) -> PyResult<Vec<Part>> {
    let (gray, pic) = (ops::gray(img)?, ops::gray(look.picture)?);
    let short = pic.rows().min(pic.cols());
    if short < 4 || np::std_u8(&pic) < 1.0 {
        return Ok(vec![]);
    }
    let mut view = None;
    let (seen, rx, ry) = match area {
        Some(a) if area_angle != 0.0 => {
            let v = view.insert(View::of(&gray, a, area_angle)?);
            (v.picture.clone(), 0, 0)
        }
        a => {
            let [x, y, w, h] = a.map_or([0, 0, gray.cols() as i64, gray.rows() as i64], |a| a.map(ri));
            (gray.slice(y.max(0), (y + h).max(0), x.max(0), (x + w).max(0)), x.max(0), y.max(0))
        }
    };
    if seen.is_empty() {
        return Ok(vec![]);
    }
    let scale = (32.0 / short as f64).min(1.0);
    let scaled = |m: &Mat| ops::resize(m, ri(m.cols() as f64 * scale).max(1) as i32, ri(m.rows() as f64 * scale).max(1) as i32, AREA);
    let small = scaled(&seen)?.to_f32();
    let squared = small.map::<f32, f32>(|v| v * v);
    let base = scaled(&pic)?;
    // score, centre, size, tilt
    let mut found: Vec<[f64; 6]> = vec![];
    for &degrees in look.angles {
        if (look.stop)() {
            return Ok(vec![]);
        }
        // quarter turns lose nothing; what remains is the box's own tilt
        let quarters = (degrees + 45).div_euclid(90);
        let tilt = (degrees - quarters * 90) as f64;
        let t = ops::rot90(&base, -quarters as i32)?;
        let (tw, th) = (t.cols() as f64, t.rows() as f64);
        let (bw, bh, score) = if tilt != 0.0 {
            let mut m = ops::rotation((tw - 1.0) / 2.0, (th - 1.0) / 2.0, -tilt);
            let side = |r: &[f64; 3]| (r[0].abs() * tw + r[1].abs() * th).ceil();
            let (bw, bh) = (side(&m[0]), side(&m[1]));
            if bh > small.rows() as f64 || bw > small.cols() as f64 {
                continue;
            }
            m[0][2] += (bw - tw) / 2.0;
            m[1][2] += (bh - th) / 2.0;
            let turned = |p: &Mat| ops::warp_affine(p, &m, bw as i32, bh as i32, ops::LINEAR, ops::BORDER_CONSTANT);
            let mask = turned(&t.map::<u8, f32>(|_| 1.0))?.map::<f32, f32>(|v| f32::from(v >= 0.999));
            let on = mask.to_vec::<f32>();
            let count = np::sum(&on);
            if count < 8.0 {
                continue;
            }
            let v = turned(&t)?.to_f32().to_vec::<f32>();
            let mean = np::sum(&v.iter().zip(&on).map(|(v, m)| v * m).collect::<Vec<_>>()) / count;
            let kernel: Vec<f32> = v.iter().zip(&on).map(|(v, m)| (v - mean) * m).collect();
            let energy = np::sum(&kernel.iter().map(|v| v * v).collect::<Vec<_>>());
            if energy < count {
                continue;
            }
            // The empty corners are left out, and so is flat board, where the
            // score means nothing.
            let by = |p: &Mat, k: &Mat| ops::match_template(p, k, ops::TM_CCORR);
            let total = by(&small, &mask)?;
            let squares = by(&squared, &mask)?;
            let mut s = by(&small, &Mat::from_slice(bh as usize, bw as usize, 1, &kernel))?;
            for y in 0..s.rows() {
                for ((c, t), q) in s.row_mut::<f32>(y).iter_mut().zip(total.row::<f32>(y)).zip(squares.row::<f32>(y)) {
                    let var = q - t * t / count;
                    *c = if var >= count { *c / (var.max(1.0) * energy).sqrt() } else { 0.0 };
                }
            }
            (bw, bh, s)
        } else {
            if t.rows() > small.rows() || t.cols() > small.cols() || np::std_u8(&t) < 1.0 {
                continue;
            }
            (tw, th, ops::match_template(&small, &t.to_f32(), ops::TM_CCOEFF_NORMED)?)
        };
        let k = ((t.rows().min(t.cols()) / 2) | 1).max(3);
        let peak = ops::morph(&score, ops::DILATE, &ops::ones(k), 1)?;
        let (fw, fh) = if quarters % 2 != 0 { (pic.rows(), pic.cols()) } else { (pic.cols(), pic.rows()) };
        for y in 0..score.rows() {
            for (x, (v, p)) in score.row::<f32>(y).iter().zip(peak.row::<f32>(y)).enumerate() {
                if *v >= look.least as f32 && v >= p {
                    let at = |o: i64, v: usize, side: f64| o as f64 + (v as f64 + side / 2.0) / scale;
                    found.push([*v as f64, at(rx, x, bw), at(ry, y, bh), fw as f64, fh as f64, tilt]);
                }
            }
        }
    }
    found.sort_by(|a, b| b.iter().zip(a).map(|(x, y)| x.total_cmp(y)).find(|o| o.is_ne()).unwrap_or(Ordering::Equal));
    let (mut kept, mut parts): (Vec<[f64; 5]>, Vec<Part>) = (vec![], vec![]);
    'each: for [score, cx, cy, w, h, tilt] in found {
        let b = [cx, cy, w, h, tilt];
        for k in &kept {
            if overlap(&b, k)? > 0.2 {
                continue 'each;
            }
        }
        kept.push(b);
        let p = Part { rect: [ri(cx - w / 2.0), ri(cy - h / 2.0), w as i64, h as i64], angle: tilt, score: rf(score.min(1.0), 3), ..Default::default() };
        parts.push(view.as_ref().map_or_else(|| p.clone(), |v| v.back(&p)));
        if parts.len() >= most {
            break;
        }
    }
    Ok(parts)
}
/// Every third degree of a full turn.
pub fn full_turn() -> Vec<i64> {
    (0..360).step_by(3).collect()
}
