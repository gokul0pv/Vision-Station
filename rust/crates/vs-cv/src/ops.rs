//! OpenCV's functions, one to one. Names and defaults follow cv2.
use crate::ffi::{self, M};
use crate::mat::{last_error, Mat};
use crate::Result;
use std::ffi::{c_char, c_void, CStr, CString};

pub type Pt = [f32; 2];
pub type IPt = [i32; 2];
/// Rows of a 2 x 3 map.
pub type Affine = [[f64; 3]; 2];
pub type Mat3 = [[f64; 3]; 3];

pub const BGRA2BGR: i32 = 1;
pub const BGR2GRAY: i32 = 6;
pub const GRAY2BGR: i32 = 8;
pub const BGR2RGB: i32 = 4;
pub const BGR2HSV: i32 = 40;
pub const BGR2LAB: i32 = 44;
pub const LAB2BGR: i32 = 56;
pub const NEAREST: i32 = 0;
pub const LINEAR: i32 = 1;
pub const CUBIC: i32 = 2;
pub const AREA: i32 = 3;
pub const WARP_INVERSE: i32 = 16;
pub const BORDER_CONSTANT: i32 = 0;
pub const BORDER_REPLICATE: i32 = 1;
pub const BORDER_REFLECT: i32 = 2;
pub const BORDER_DEFAULT: i32 = 4;
pub const THRESH_BINARY: i32 = 0;
pub const THRESH_OTSU: i32 = 8;
pub const TM_SQDIFF: i32 = 0;
pub const TM_CCORR: i32 = 2;
pub const TM_CCOEFF_NORMED: i32 = 5;
pub const ERODE: i32 = 0;
pub const DILATE: i32 = 1;
pub const OPEN: i32 = 2;
pub const CLOSE: i32 = 3;
pub const SHAPE_RECT: i32 = 0;
pub const SHAPE_ELLIPSE: i32 = 2;
pub const RANSAC: i32 = 8;
pub const LMEDS: i32 = 4;
pub const LINE_4: i32 = 4;
pub const LINE_8: i32 = 8;
pub const LINE_AA: i32 = 16;
pub const FONT: i32 = 0;
pub const IMREAD_COLOR: i32 = 1;
pub const IMREAD_GRAY: i32 = 0;
pub const IMREAD_UNCHANGED: i32 = -1;

fn done(r: i32) -> Result<()> {
    if r == 1 { Ok(()) } else { Err(last_error()) }
}
fn flat3(m: &Mat3) -> [f64; 9] {
    let mut o = [0.0; 9];
    for (i, r) in m.iter().enumerate() {
        o[i * 3..i * 3 + 3].copy_from_slice(r);
    }
    o
}
fn flat2(m: &Affine) -> [f64; 6] {
    [m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]]
}
fn unflat3(m: &[f64; 9]) -> Mat3 {
    [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]]
}
fn unflat2(m: &[f64; 6]) -> Affine {
    [[m[0], m[1], m[2]], [m[3], m[4], m[5]]]
}

// SAFETY (every `unsafe` in this file): handles are live for the call, slices
// are passed with their own length, results are written only into buffers of
// the size the bridge fills, and every C++ exception is caught there.

pub fn imdecode(data: &[u8], flags: i32) -> Option<Mat> {
    let m = Mat::take(unsafe { ffi::vs_imdecode(data.as_ptr(), data.len(), flags) }).ok()?;
    (!m.is_empty()).then_some(m)
}
extern "C" fn put_bytes(to: *mut c_void, d: *const u8, n: usize) {
    let v = unsafe { &mut *to.cast::<Vec<u8>>() };
    v.extend_from_slice(unsafe { std::slice::from_raw_parts(d, n) });
}
pub fn imencode(ext: &str, m: &Mat, params: &[i32]) -> Result<Vec<u8>> {
    let ext = CString::new(ext).map_err(|e| crate::CvError(e.to_string()))?;
    let mut v: Vec<u8> = vec![];
    done(unsafe {
        ffi::vs_imencode(ext.as_ptr(), m.ptr(), params.as_ptr(), params.len() as i32, put_bytes,
                         (&raw mut v).cast())
    })?;
    Ok(v)
}

pub fn cvt(m: &Mat, code: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_cvt(m.ptr(), code) })
}
/// `_gray`: a colour picture made grey, a grey one as it is.
pub fn gray(m: &Mat) -> Result<Mat> {
    if m.is_colour() { cvt(m, BGR2GRAY) } else { Ok(m.clone()) }
}
pub fn gaussian(m: &Mat, kw: i32, kh: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_gaussian(m.ptr(), kw, kh, 0.0) })
}
pub fn median_blur(m: &Mat, k: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_median(m.ptr(), k) })
}
pub fn add_weighted(a: &Mat, wa: f64, b: &Mat, wb: f64, g: f64) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_add_weighted(a.ptr(), wa, b.ptr(), wb, g) })
}
pub fn clahe(m: &Mat, clip: f64) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_clahe(m.ptr(), clip, 8, 8) })
}
pub fn threshold(m: &Mat, t: f64, max: f64, ty: i32) -> Result<(f64, Mat)> {
    let mut used = 0.0;
    let r = Mat::take(unsafe { ffi::vs_threshold(m.ptr(), t, max, ty, &mut used) })?;
    Ok((used, r))
}
/// Gaussian adaptive threshold to 0 / 255.
pub fn adaptive(m: &Mat, block: i32, c: f64) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_adaptive(m.ptr(), 255.0, 1, THRESH_BINARY, block, c) })
}
pub fn element(shape: i32, kw: i32, kh: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_element(shape, kw, kh) })
}
/// `np.ones((k, k), np.uint8)`
pub fn ones(k: usize) -> Mat {
    Mat::from_slice(k, k, 1, &vec![1u8; k * k])
}
pub fn morph(m: &Mat, op: i32, kernel: &Mat, iterations: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_morph(m.ptr(), op, kernel.ptr(), iterations) })
}
pub fn sobel(m: &Mat, dx: i32, dy: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_sobel(m.ptr(), 5, dx, dy, 3) })
}
pub fn laplacian(m: &Mat) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_laplacian(m.ptr(), 5, 3) })
}
/// `cv2.Laplacian(m, cv2.CV_64F)`
pub fn laplacian_f64(m: &Mat) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_laplacian(m.ptr(), 6, 1) })
}
pub fn magnitude(a: &Mat, b: &Mat) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_magnitude(a.ptr(), b.ptr()) })
}
pub fn not(m: &Mat) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_not(m.ptr()) })
}
fn binary(op: i32, a: &Mat, b: &Mat, scale: f64) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_binary(op, a.ptr(), b.ptr(), scale) })
}
pub fn absdiff(a: &Mat, b: &Mat) -> Result<Mat> {
    binary(0, a, b, 1.0)
}
pub fn subtract(a: &Mat, b: &Mat) -> Result<Mat> {
    binary(1, a, b, 1.0)
}
pub fn min(a: &Mat, b: &Mat) -> Result<Mat> {
    binary(2, a, b, 1.0)
}
pub fn max(a: &Mat, b: &Mat) -> Result<Mat> {
    binary(3, a, b, 1.0)
}
pub fn divide(a: &Mat, b: &Mat, scale: f64) -> Result<Mat> {
    binary(4, a, b, scale)
}
pub fn or(a: &Mat, b: &Mat) -> Result<Mat> {
    binary(5, a, b, 1.0)
}
pub fn and(a: &Mat, b: &Mat) -> Result<Mat> {
    binary(6, a, b, 1.0)
}
pub fn in_range(m: &Mat, lo: [f64; 3], hi: [f64; 3]) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_in_range(m.ptr(), lo.as_ptr(), hi.as_ptr()) })
}
pub fn resize(m: &Mat, w: i32, h: i32, inter: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_resize(m.ptr(), w, h, 0.0, 0.0, inter) })
}
pub fn rescale(m: &Mat, f: f64, inter: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_resize(m.ptr(), 0, 0, f, f, inter) })
}
pub fn border(m: &Mat, px: [i32; 4], kind: i32, v: f64) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_border(m.ptr(), px[0], px[1], px[2], px[3], kind, v) })
}
pub fn warp_affine(m: &Mat, a: &Affine, w: i32, h: i32, flags: i32, border: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_warp_affine(m.ptr(), flat2(a).as_ptr(), w, h, flags, border) })
}
pub fn warp_perspective(m: &Mat, a: &Mat3, w: i32, h: i32, flags: i32, border: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_warp_perspective(m.ptr(), flat3(a).as_ptr(), w, h, flags, border) })
}
pub fn remap(m: &Mat, x: &Mat, y: Option<&Mat>, border: i32) -> Result<Mat> {
    let y = y.map_or(std::ptr::null(), Mat::ptr);
    Mat::take(unsafe { ffi::vs_remap(m.ptr(), x.ptr(), y, LINEAR, border) })
}
/// `cv2.remap(img, xs.reshape(1, -1), ys.reshape(1, -1), INTER_LINEAR).ravel()`
pub fn sample(m: &Mat, xs: &[f32], ys: &[f32], border: i32) -> Result<Vec<f32>> {
    let (a, b) = (Mat::from_slice(1, xs.len(), 1, xs), Mat::from_slice(1, ys.len(), 1, ys));
    Ok(remap(m, &a, Some(&b), border)?.to_vec())
}
pub fn match_template(m: &Mat, t: &Mat, method: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_match(m.ptr(), t.ptr(), method) })
}
pub struct MinMax {
    pub min: f64,
    pub max: f64,
    pub min_at: IPt,
    pub max_at: IPt,
}
pub fn min_max(m: &Mat) -> Result<MinMax> {
    let (mut a, mut b, mut at) = (0.0, 0.0, [0i32; 4]);
    done(unsafe { ffi::vs_min_max(m.ptr(), &mut a, &mut b, at.as_mut_ptr()) })?;
    Ok(MinMax { min: a, max: b, min_at: [at[0], at[1]], max_at: [at[2], at[3]] })
}
pub struct Components {
    pub labels: Mat,
    /// x, y, w, h, area of each; 0 is the background
    pub stats: Vec<[i32; 5]>,
    pub centres: Vec<[f64; 2]>,
}
pub fn components(m: &Mat) -> Result<Components> {
    let (mut s, mut c): (M, M) = (std::ptr::null_mut(), std::ptr::null_mut());
    let labels = Mat::take(unsafe { ffi::vs_components(m.ptr(), 8, &mut s, &mut c) })?;
    let (s, c) = (Mat::take(s)?, Mat::take(c)?);
    let stats = (0..s.rows()).map(|i| s.row::<i32>(i).try_into().expect("5 columns")).collect();
    let centres = (0..c.rows()).map(|i| c.row::<f64>(i).try_into().expect("2 columns")).collect();
    Ok(Components { labels, stats, centres })
}
pub fn min_eigen(m: &Mat, block: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_min_eigen(m.ptr(), block) })
}

pub fn perspective_from(src: &[Pt; 4], dst: &[Pt; 4]) -> Result<Mat3> {
    let mut m = [0.0; 9];
    done(unsafe { ffi::vs_perspective_from(src.as_ptr().cast(), dst.as_ptr().cast(), m.as_mut_ptr()) })?;
    Ok(unflat3(&m))
}
/// `cv2.perspectiveTransform` on 32-bit points.
pub fn through(p: &[Pt], m: &Mat3) -> Result<Vec<Pt>> {
    let mut to = vec![[0f32; 2]; p.len()];
    if !p.is_empty() {
        done(unsafe {
            ffi::vs_points_perspective(p.as_ptr().cast(), p.len() as i32, flat3(m).as_ptr(), to.as_mut_ptr().cast())
        })?;
    }
    Ok(to)
}
/// `cv2.transform` on 32-bit points.
pub fn through_affine(p: &[Pt], m: &Affine) -> Result<Vec<Pt>> {
    let mut to = vec![[0f32; 2]; p.len()];
    if !p.is_empty() {
        done(unsafe {
            ffi::vs_points_affine(p.as_ptr().cast(), p.len() as i32, flat2(m).as_ptr(), to.as_mut_ptr().cast())
        })?;
    }
    Ok(to)
}
pub fn rotation(cx: f64, cy: f64, angle: f64) -> Affine {
    rotation_scaled(cx, cy, angle, 1.0)
}
pub fn rotation_scaled(cx: f64, cy: f64, angle: f64, scale: f64) -> Affine {
    let mut m = [0.0; 6];
    unsafe { ffi::vs_rotation(cx as f32, cy as f32, angle, scale, m.as_mut_ptr()) };
    unflat2(&m)
}
pub fn invert_affine(m: &Affine) -> Result<Affine> {
    let mut o = [0.0; 6];
    done(unsafe { ffi::vs_invert_affine(flat2(m).as_ptr(), o.as_mut_ptr()) })?;
    Ok(unflat2(&o))
}

extern "C" fn put_contour(to: *mut c_void, d: *const i32, n: i32) {
    let v = unsafe { &mut *to.cast::<Vec<Vec<IPt>>>() };
    v.push(unsafe { std::slice::from_raw_parts(d.cast::<IPt>(), n as usize) }.to_vec());
}
/// The outer contours, straight runs reduced to their ends.
pub fn contours(m: &Mat) -> Result<Vec<Vec<IPt>>> {
    contours_with(m, 0, 2)
}
pub fn contours_with(m: &Mat, mode: i32, method: i32) -> Result<Vec<Vec<IPt>>> {
    let mut v: Vec<Vec<IPt>> = vec![];
    done(unsafe { ffi::vs_contours(m.ptr(), mode, method, put_contour, (&raw mut v).cast()) })?;
    Ok(v)
}
pub fn contour_area(c: &[IPt]) -> Result<f64> {
    let mut a = 0.0;
    done(unsafe { ffi::vs_contour_area(c.as_ptr().cast(), c.len() as i32, &mut a) })?;
    Ok(a)
}
/// centre x, y, width, height, angle
pub fn min_area_rect(c: &[IPt]) -> Result<[f32; 5]> {
    let mut r = [0f32; 5];
    done(unsafe { ffi::vs_min_area_rect(c.as_ptr().cast(), c.len() as i32, r.as_mut_ptr()) })?;
    Ok(r)
}
pub fn min_area_rect_f(c: &[Pt]) -> Result<[f32; 5]> {
    let mut r = [0f32; 5];
    done(unsafe { ffi::vs_min_area_rect_f(c.as_ptr().cast(), c.len() as i32, r.as_mut_ptr()) })?;
    Ok(r)
}
pub fn bounding_rect(c: &[IPt]) -> Result<[i32; 4]> {
    let mut r = [0; 4];
    done(unsafe { ffi::vs_bounding_rect(c.as_ptr().cast(), c.len() as i32, r.as_mut_ptr()) })?;
    Ok(r)
}
pub fn fit_ellipse(c: &[Pt]) -> Result<[f32; 5]> {
    let mut r = [0f32; 5];
    done(unsafe { ffi::vs_fit_ellipse(c.as_ptr().cast(), c.len() as i32, r.as_mut_ptr()) })?;
    Ok(r)
}

pub type Colour = [f64; 3];
pub fn fill_poly(m: &mut Mat, p: &[IPt], c: Colour) -> Result<()> {
    done(unsafe { ffi::vs_fill_poly(m.ptr_mut(), p.as_ptr().cast(), p.len() as i32, c.as_ptr()) })
}
pub fn fill_ellipse(m: &mut Mat, centre: IPt, axes: IPt, c: Colour) -> Result<()> {
    done(unsafe {
        ffi::vs_ellipse(m.ptr_mut(), centre[0], centre[1], axes[0], axes[1], 0.0, 0.0, 360.0, c.as_ptr(), -1)
    })
}
pub fn rectangle(m: &mut Mat, a: IPt, b: IPt, c: Colour, th: i32, lt: i32) -> Result<()> {
    done(unsafe { ffi::vs_rectangle(m.ptr_mut(), a[0], a[1], b[0], b[1], c.as_ptr(), th, lt) })
}
pub fn line(m: &mut Mat, a: IPt, b: IPt, c: Colour, th: i32, lt: i32) -> Result<()> {
    done(unsafe { ffi::vs_line(m.ptr_mut(), a[0], a[1], b[0], b[1], c.as_ptr(), th, lt) })
}
pub fn polylines(m: &mut Mat, p: &[IPt], closed: bool, c: Colour, th: i32, lt: i32) -> Result<()> {
    done(unsafe {
        ffi::vs_polylines(m.ptr_mut(), p.as_ptr().cast(), p.len() as i32, closed as i32, c.as_ptr(), th, lt)
    })
}
pub fn circle(m: &mut Mat, at: IPt, r: i32, c: Colour, th: i32, lt: i32) -> Result<()> {
    done(unsafe { ffi::vs_circle(m.ptr_mut(), at[0], at[1], r, c.as_ptr(), th, lt) })
}
/// A cross.
pub fn marker(m: &mut Mat, at: IPt, c: Colour, size: i32, th: i32) -> Result<()> {
    done(unsafe { ffi::vs_marker(m.ptr_mut(), at[0], at[1], c.as_ptr(), 0, size, th) })
}
fn text(t: &str) -> CString {
    CString::new(t.replace('\0', "")).expect("no NUL left")
}
pub fn put_text(m: &mut Mat, t: &str, at: IPt, scale: f64, c: Colour, th: i32) -> Result<()> {
    let t = text(t);
    done(unsafe {
        ffi::vs_put_text(m.ptr_mut(), t.as_ptr(), at[0], at[1], FONT, scale, c.as_ptr(), th, LINE_AA)
    })
}
/// width and height
pub fn text_size(t: &str, scale: f64, th: i32) -> Result<IPt> {
    let (t, mut r) = (text(t), [0; 3]);
    done(unsafe { ffi::vs_text_size(t.as_ptr(), FONT, scale, th, r.as_mut_ptr()) })?;
    Ok([r[0], r[1]])
}

/// None when no map fits.
pub fn homography(a: &[Pt], b: &[Pt], thr: f64) -> Result<Option<(Mat3, Vec<bool>)>> {
    let (mut m, mut k) = ([0.0; 9], vec![0u8; a.len()]);
    let r = unsafe {
        ffi::vs_homography(a.as_ptr().cast(), b.as_ptr().cast(), a.len() as i32, thr, m.as_mut_ptr(), k.as_mut_ptr())
    };
    if r == 0 {
        let e = last_error();
        return if e.0.is_empty() { Ok(None) } else { Err(e) };
    }
    Ok(Some((unflat3(&m), k.into_iter().map(|v| v != 0).collect())))
}
fn affine_partial_raw(a: *const c_void, b: *const c_void, n: usize, f64_: bool, method: i32, thr: f64)
    -> Result<Option<(Affine, Vec<bool>)>> {
    let (mut m, mut k) = ([0.0; 6], vec![0u8; n]);
    let r = unsafe {
        ffi::vs_affine_partial(a, b, n as i32, f64_ as i32, method, thr, m.as_mut_ptr(), k.as_mut_ptr())
    };
    if r == 0 {
        let e = last_error();
        return if e.0.is_empty() { Ok(None) } else { Err(e) };
    }
    Ok(Some((unflat2(&m), k.into_iter().map(|v| v != 0).collect())))
}
pub fn affine_partial(a: &[Pt], b: &[Pt], method: i32, thr: f64) -> Result<Option<(Affine, Vec<bool>)>> {
    assert_eq!(a.len(), b.len());
    affine_partial_raw(a.as_ptr().cast(), b.as_ptr().cast(), a.len(), false, method, thr)
}
pub fn affine_partial_f64(a: &[[f64; 2]], b: &[[f64; 2]], method: i32, thr: f64) -> Result<Option<(Affine, Vec<bool>)>> {
    assert_eq!(a.len(), b.len());
    affine_partial_raw(a.as_ptr().cast(), b.as_ptr().cast(), a.len(), true, method, thr)
}
/// `cv2.findTransformECC(..., MOTION_EUCLIDEAN, ..., None, 5)`: `warp` refined.
pub fn ecc(a: &Mat, b: &Mat, warp: [[f32; 3]; 2], iters: i32, eps: f64) -> Result<[[f32; 3]; 2]> {
    let mut w = [warp[0][0], warp[0][1], warp[0][2], warp[1][0], warp[1][1], warp[1][2]];
    let mut cc = 0.0;
    done(unsafe { ffi::vs_ecc(a.ptr(), b.ptr(), w.as_mut_ptr(), 1, iters, eps, 5, &mut cc) })?;
    Ok([[w[0], w[1], w[2]], [w[3], w[4], w[5]]])
}
extern "C" fn put_point(to: *mut c_void, x: f32, y: f32) {
    unsafe { &mut *to.cast::<Vec<Pt>>() }.push([x, y]);
}
pub fn sift(m: &Mat, n: i32) -> Result<(Vec<Pt>, Mat)> {
    let mut v: Vec<Pt> = vec![];
    let d = Mat::take(unsafe { ffi::vs_sift(m.ptr(), n, put_point, (&raw mut v).cast()) })?;
    Ok((v, d))
}
pub struct Match {
    pub query: usize,
    pub train: usize,
    pub distance: f32,
    /// the second best's distance
    pub second: Option<f32>,
}
extern "C" fn put_match(to: *mut c_void, q: i32, t: i32, d: f32, e: f32, n: i32) {
    unsafe { &mut *to.cast::<Vec<Match>>() }.push(Match {
        query: q as usize, train: t as usize, distance: d, second: (n > 1).then_some(e),
    });
}
pub fn knn2(a: &Mat, b: &Mat) -> Result<Vec<Match>> {
    let mut v: Vec<Match> = vec![];
    done(unsafe { ffi::vs_knn(a.ptr(), b.ptr(), put_match, (&raw mut v).cast()) })?;
    Ok(v)
}

pub fn undistort_maps(k: &Mat3, d: &[f64], w: i32, h: i32) -> Result<(Mat, Mat)> {
    let (mut a, mut b): (M, M) = (std::ptr::null_mut(), std::ptr::null_mut());
    done(unsafe {
        ffi::vs_undistort_maps(flat3(k).as_ptr(), d.as_ptr(), d.len() as i32, w, h, &mut a, &mut b)
    })?;
    Ok((Mat::take(a)?, Mat::take(b)?))
}
/// The inner corners of a checkerboard to sub-pixel, None when not found.
pub fn chessboard(g: &Mat, cols: usize, rows: usize) -> Result<Option<Vec<Pt>>> {
    let mut v = vec![[0f32; 2]; cols * rows];
    if unsafe { ffi::vs_chessboard(g.ptr(), cols as i32, rows as i32, v.as_mut_ptr().cast()) } == 0 {
        let e = last_error();
        return if e.0.is_empty() { Ok(None) } else { Err(e) };
    }
    Ok(Some(v))
}
/// (reprojection error, camera matrix, distortion)
pub fn calibrate(obj: &[[f32; 3]], views: &[Vec<Pt>], w: i32, h: i32) -> Result<(f64, Mat3, Vec<f64>)> {
    let flat: Vec<f32> = views.iter().flatten().flatten().copied().collect();
    assert_eq!(flat.len(), views.len() * obj.len() * 2);
    let (mut k, mut d, mut nd, mut rms) = ([0.0; 9], [0.0; 14], 0, 0.0);
    done(unsafe {
        ffi::vs_calibrate(obj.as_ptr().cast(), flat.as_ptr(), views.len() as i32, obj.len() as i32, w, h,
                          k.as_mut_ptr(), d.as_mut_ptr(), &mut nd, &mut rms)
    })?;
    Ok((rms, unflat3(&k), d[..nd as usize].to_vec()))
}
pub fn undistort_points(p: &[Pt], k: &Mat3, d: &[f64]) -> Result<Vec<Pt>> {
    let mut to = vec![[0f32; 2]; p.len()];
    done(unsafe {
        ffi::vs_undistort_points(p.as_ptr().cast(), p.len() as i32, flat3(k).as_ptr(), d.as_ptr(), d.len() as i32,
                                 to.as_mut_ptr().cast())
    })?;
    Ok(to)
}

/// `GaussianBlur(m, (0, 0), sigma)`: the kernel's size follows from sigma.
pub fn gaussian_sigma(m: &Mat, sigma: f64) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_gaussian(m.ptr(), 0, 0, sigma) })
}
pub fn bilateral(m: &Mat, d: i32, colour: f64, space: f64) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_bilateral(m.ptr(), d, colour, space) })
}
/// `cv2.transform(m, a)`: each colour made from all three and a constant.
pub fn mix_channels(m: &Mat, a: &[[f32; 4]; 3]) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_mix_channels(m.ptr(), a.as_flattened().as_ptr()) })
}
/// `cv2.convertScaleAbs(m, alpha=a, beta=b)`
pub fn scale_abs(m: &Mat, a: f64, b: f64) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_scale_abs(m.ptr(), a, b) })
}
pub fn blur(m: &Mat, k: i32, border: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_blur(m.ptr(), k, border) })
}
/// `np.rot90(m, k)`: quarter turns, anticlockwise.
pub fn rot90(m: &Mat, k: i32) -> Result<Mat> {
    let code = match k.rem_euclid(4) {
        0 => return Ok(m.clone()),
        1 => 2,
        2 => 1,
        _ => 0,
    };
    Mat::take(unsafe { ffi::vs_rotate(m.ptr(), code) })
}
/// `cv2.rotate`: 0 clockwise, 1 half a turn, 2 counter-clockwise
pub fn rotate(m: &Mat, code: i32) -> Result<Mat> {
    Mat::take(unsafe { ffi::vs_rotate(m.ptr(), code) })
}
/// The four corners of a turned rectangle as `min_area_rect` gives it.
pub fn box_points(r: &[f32; 5]) -> Result<[Pt; 4]> {
    let mut o = [[0f32; 2]; 4];
    done(unsafe { ffi::vs_box_points(r.as_ptr(), o.as_mut_ptr().cast()) })?;
    Ok(o)
}
/// True inside the polygon or on its edge.
pub fn in_polygon(p: &[Pt], x: f32, y: f32) -> Result<bool> {
    let mut d = 0.0;
    done(unsafe { ffi::vs_in_polygon(p.as_ptr().cast(), p.len() as i32, x, y, &mut d) })?;
    Ok(d >= 0.0)
}
pub fn mean_masked(m: &Mat, mask: &Mat) -> Result<f64> {
    let mut v = 0.0;
    done(unsafe { ffi::vs_mean_masked(m.ptr(), mask.ptr(), &mut v) })?;
    Ok(v)
}

/// A decoded code: what it says and its kind.
pub type Code = (Vec<u8>, String);
extern "C" fn put_code(to: *mut c_void, d: *const c_char, n: usize, kind: *const c_char) {
    let v = unsafe { &mut *to.cast::<Vec<Code>>() };
    let data = unsafe { std::slice::from_raw_parts(d.cast::<u8>(), n) }.to_vec();
    v.push((data, unsafe { CStr::from_ptr(kind) }.to_string_lossy().into_owned()));
}
/// OpenCV's own QR reader.
pub fn read_qr(m: &Mat) -> Result<Vec<Code>> {
    let mut v: Vec<Code> = vec![];
    done(unsafe { ffi::vs_qr(m.ptr(), put_code, (&raw mut v).cast()) })?;
    Ok(v)
}
/// OpenCV's own reader of shop barcodes (EAN, UPC).
pub fn read_barcodes(m: &Mat) -> Result<Vec<Code>> {
    let mut v: Vec<Code> = vec![];
    done(unsafe { ffi::vs_barcode(m.ptr(), put_code, (&raw mut v).cast()) })?;
    Ok(v)
}
/// The WeChat QR reader, from its two networks' files.
pub fn read_qr_ai(m: &Mat, detector: &str, sharpener: &str) -> Result<Vec<Code>> {
    let (mut v, a, b): (Vec<Code>, _, _) = (vec![], text(detector), text(sharpener));
    done(unsafe { ffi::vs_wechat(m.ptr(), a.as_ptr(), b.as_ptr(), put_code, (&raw mut v).cast()) })?;
    Ok(v)
}
/// A colour picture enlarged by the ESPCN network in `model`.
pub fn upsample(m: &Mat, model: &str, scale: i32) -> Result<Mat> {
    let f = text(model);
    Mat::take(unsafe { ffi::vs_upsample(m.ptr(), f.as_ptr(), scale) })
}

/// `cv2.dnn.NMSBoxes`, and with five numbers (centre, size, angle)
/// `NMSBoxesRotated`: of boxes that overlap, the best, best first.
pub fn nms_boxes<const N: usize>(boxes: &[[f64; N]], scores: &[f32], limit: f32) -> Result<Vec<usize>> {
    assert!((N == 4 || N == 5) && boxes.len() == scores.len());
    if boxes.is_empty() {
        return Ok(vec![]);
    }
    let (mut to, mut n) = (vec![0i32; boxes.len()], 0);
    done(unsafe { ffi::vs_nms(boxes.as_flattened().as_ptr(), N as i32, scores.as_ptr(), scores.len() as i32, limit, to.as_mut_ptr(), &mut n) })?;
    Ok(to[..n as usize].iter().map(|i| *i as usize).collect())
}
/// The area two turned rectangles (centre, size, angle) have in common.
pub fn shared_area(a: &[f32; 5], b: &[f32; 5]) -> Result<f64> {
    let mut v = 0.0;
    done(unsafe { ffi::vs_shared_area(a.as_ptr(), b.as_ptr(), &mut v) })?;
    Ok(v)
}
