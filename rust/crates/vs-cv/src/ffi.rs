//! The functions of bridge.cpp.
use std::ffi::{c_char, c_void};

#[repr(C)]
pub struct Pic {
    _p: [u8; 0],
}
#[repr(C)]
pub struct Cap {
    _p: [u8; 0],
}
pub type P = *const Pic;
pub type M = *mut Pic;
pub type PutBytes = extern "C" fn(*mut c_void, *const u8, usize);
pub type PutInts = extern "C" fn(*mut c_void, *const i32, i32);
pub type PutPoint = extern "C" fn(*mut c_void, f32, f32);
pub type PutText = extern "C" fn(*mut c_void, *const c_char, usize, *const c_char);
pub type PutMatch = extern "C" fn(*mut c_void, i32, i32, f32, f32, i32);

extern "C" {
    pub fn vs_error() -> *const c_char;
    pub fn vs_free(p: M);
    pub fn vs_new(rows: i32, cols: i32, ty: i32) -> M;
    pub fn vs_clone(p: P) -> M;
    pub fn vs_share(p: P) -> M;
    pub fn vs_roi(p: P, x: i32, y: i32, w: i32, h: i32) -> M;
    pub fn vs_unique(p: P) -> i32;
    pub fn vs_info(p: P, r: *mut i32, c: *mut i32, t: *mut i32, step: *mut usize, d: *mut *mut u8);
    pub fn vs_imdecode(d: *const u8, n: usize, flags: i32) -> M;
    pub fn vs_imencode(ext: *const c_char, p: P, params: *const i32, n: i32, put: PutBytes, to: *mut c_void) -> i32;
    pub fn vs_cvt(p: P, code: i32) -> M;
    pub fn vs_gaussian(p: P, kw: i32, kh: i32, sigma: f64) -> M;
    pub fn vs_median(p: P, k: i32) -> M;
    pub fn vs_add_weighted(a: P, wa: f64, b: P, wb: f64, g: f64) -> M;
    pub fn vs_clahe(p: P, clip: f64, gx: i32, gy: i32) -> M;
    pub fn vs_threshold(p: P, t: f64, mx: f64, ty: i32, used: *mut f64) -> M;
    pub fn vs_adaptive(p: P, mx: f64, method: i32, ty: i32, block: i32, c: f64) -> M;
    pub fn vs_element(shape: i32, kw: i32, kh: i32) -> M;
    pub fn vs_morph(p: P, op: i32, k: P, it: i32) -> M;
    pub fn vs_sobel(p: P, depth: i32, dx: i32, dy: i32, k: i32) -> M;
    pub fn vs_laplacian(p: P, depth: i32, k: i32) -> M;
    pub fn vs_magnitude(a: P, b: P) -> M;
    pub fn vs_not(a: P) -> M;
    pub fn vs_binary(op: i32, a: P, b: P, scale: f64) -> M;
    pub fn vs_in_range(p: P, lo: *const f64, hi: *const f64) -> M;
    pub fn vs_resize(p: P, w: i32, h: i32, fx: f64, fy: f64, inter: i32) -> M;
    pub fn vs_border(p: P, t: i32, b: i32, l: i32, r: i32, ty: i32, v: f64) -> M;
    pub fn vs_warp_affine(p: P, m: *const f64, w: i32, h: i32, flags: i32, border: i32) -> M;
    pub fn vs_warp_perspective(p: P, m: *const f64, w: i32, h: i32, flags: i32, border: i32) -> M;
    pub fn vs_remap(p: P, a: P, b: P, inter: i32, border: i32) -> M;
    pub fn vs_match(p: P, t: P, method: i32) -> M;
    pub fn vs_min_max(p: P, mn: *mut f64, mx: *mut f64, at: *mut i32) -> i32;
    pub fn vs_components(p: P, conn: i32, stats: *mut M, cent: *mut M) -> M;
    pub fn vs_min_eigen(p: P, block: i32) -> M;
    pub fn vs_perspective_from(src: *const f32, dst: *const f32, m: *mut f64) -> i32;
    pub fn vs_points_perspective(p: *const f32, n: i32, m: *const f64, to: *mut f32) -> i32;
    pub fn vs_points_affine(p: *const f32, n: i32, m: *const f64, to: *mut f32) -> i32;
    pub fn vs_rotation(cx: f32, cy: f32, angle: f64, scale: f64, m: *mut f64);
    pub fn vs_invert_affine(m: *const f64, to: *mut f64) -> i32;
    pub fn vs_contours(p: P, mode: i32, method: i32, put: PutInts, to: *mut c_void) -> i32;
    pub fn vs_contour_area(p: *const i32, n: i32, a: *mut f64) -> i32;
    pub fn vs_min_area_rect(p: *const i32, n: i32, r: *mut f32) -> i32;
    pub fn vs_min_area_rect_f(p: *const f32, n: i32, r: *mut f32) -> i32;
    pub fn vs_bounding_rect(p: *const i32, n: i32, r: *mut i32) -> i32;
    pub fn vs_fit_ellipse(p: *const f32, n: i32, r: *mut f32) -> i32;
    pub fn vs_fill_poly(p: M, q: *const i32, n: i32, c: *const f64) -> i32;
    pub fn vs_ellipse(p: M, cx: i32, cy: i32, ax: i32, ay: i32, ang: f64, a0: f64, a1: f64, c: *const f64, th: i32) -> i32;
    pub fn vs_rectangle(p: M, x0: i32, y0: i32, x1: i32, y1: i32, c: *const f64, th: i32, lt: i32) -> i32;
    pub fn vs_line(p: M, x0: i32, y0: i32, x1: i32, y1: i32, c: *const f64, th: i32, lt: i32) -> i32;
    pub fn vs_polylines(p: M, q: *const i32, n: i32, closed: i32, c: *const f64, th: i32, lt: i32) -> i32;
    pub fn vs_circle(p: M, x: i32, y: i32, r: i32, c: *const f64, th: i32, lt: i32) -> i32;
    pub fn vs_marker(p: M, x: i32, y: i32, c: *const f64, kind: i32, size: i32, th: i32) -> i32;
    pub fn vs_put_text(p: M, t: *const c_char, x: i32, y: i32, font: i32, s: f64, c: *const f64, th: i32, lt: i32) -> i32;
    pub fn vs_text_size(t: *const c_char, font: i32, s: f64, th: i32, r: *mut i32) -> i32;
    pub fn vs_homography(a: *const f32, b: *const f32, n: i32, thr: f64, m: *mut f64, mask: *mut u8) -> i32;
    pub fn vs_affine_partial(a: *const c_void, b: *const c_void, n: i32, f64_: i32, method: i32, thr: f64, m: *mut f64, mask: *mut u8) -> i32;
    pub fn vs_ecc(a: P, b: P, warp: *mut f32, motion: i32, iters: i32, eps: f64, gauss: i32, cc: *mut f64) -> i32;
    pub fn vs_sift(p: P, n: i32, put: PutPoint, to: *mut c_void) -> M;
    pub fn vs_knn(a: P, b: P, put: PutMatch, to: *mut c_void) -> i32;
    pub fn vs_undistort_maps(k: *const f64, d: *const f64, nd: i32, w: i32, h: i32, a: *mut M, b: *mut M) -> i32;
    pub fn vs_chessboard(g: P, cols: i32, rows: i32, to: *mut f32) -> i32;
    pub fn vs_calibrate(obj: *const f32, img: *const f32, views: i32, per: i32, w: i32, h: i32, k: *mut f64, d: *mut f64, nd: *mut i32, rms: *mut f64) -> i32;
    pub fn vs_undistort_points(p: *const f32, n: i32, k: *const f64, d: *const f64, nd: i32, to: *mut f32) -> i32;
    pub fn vs_nms(b: *const f64, size: i32, s: *const f32, n: i32, limit: f32, to: *mut i32, kept: *mut i32) -> i32;
    pub fn vs_shared_area(a: *const f32, b: *const f32, area: *mut f64) -> i32;
    pub fn vs_bilateral(p: P, d: i32, sc: f64, ss: f64) -> M;
    pub fn vs_mix_channels(p: P, m: *const f32) -> M;
    pub fn vs_scale_abs(p: P, a: f64, b: f64) -> M;
    pub fn vs_blur(p: P, k: i32, border: i32) -> M;
    pub fn vs_rotate(p: P, code: i32) -> M;
    pub fn vs_box_points(r: *const f32, to: *mut f32) -> i32;
    pub fn vs_in_polygon(p: *const f32, n: i32, x: f32, y: f32, d: *mut f64) -> i32;
    pub fn vs_mean_masked(p: P, mask: P, m: *mut f64) -> i32;
    pub fn vs_qr(p: P, put: PutText, to: *mut c_void) -> i32;
    pub fn vs_barcode(p: P, put: PutText, to: *mut c_void) -> i32;
    pub fn vs_wechat(p: P, det: *const c_char, sr: *const c_char, put: PutText, to: *mut c_void) -> i32;
    pub fn vs_upsample(p: P, model: *const c_char, scale: i32) -> M;
    pub fn vs_cap_open(index: i32, api: i32) -> *mut Cap;
    pub fn vs_cap_read(c: *mut Cap) -> M;
    pub fn vs_cap_free(c: *mut Cap);
}
