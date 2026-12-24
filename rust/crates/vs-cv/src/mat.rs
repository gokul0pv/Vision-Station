//! A picture. Copies of the handle share the pixels; writing to a shared
//! picture takes a copy first, so nobody sees another's changes.
use crate::ffi;
use crate::{CvError, Result};
use std::ffi::CStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Depth {
    U8 = 0,
    I16 = 3,
    I32 = 4,
    F32 = 5,
    F64 = 6,
}

/// # Safety
/// `DEPTH` must be the OpenCV depth whose elements have Self's layout.
pub unsafe trait Elem: Copy + Default + Send + Sync + 'static {
    const DEPTH: Depth;
}
macro_rules! elem {
    ($($t:ty => $d:ident),*) => { $(
        // SAFETY: OpenCV stores this depth as exactly this primitive.
        unsafe impl Elem for $t { const DEPTH: Depth = Depth::$d; }
    )* };
}
elem!(u8 => U8, i16 => I16, i32 => I32, f32 => F32, f64 => F64);

pub struct Mat {
    p: ffi::M,
}
// SAFETY: the handle is only written through &mut self after `make_unique`,
// and OpenCV's reference count is atomic.
unsafe impl Send for Mat {}
// SAFETY: as above; &self only reads.
unsafe impl Sync for Mat {}

impl Drop for Mat {
    fn drop(&mut self) {
        // SAFETY: `p` came from the bridge and is freed once.
        unsafe { ffi::vs_free(self.p) }
    }
}
impl Clone for Mat {
    fn clone(&self) -> Self {
        // SAFETY: `p` is a live handle.
        Mat::take(unsafe { ffi::vs_share(self.p) }).expect("a shared handle needs only memory")
    }
}
impl std::fmt::Debug for Mat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Mat({}x{}x{} depth {})", self.rows(), self.cols(), self.channels(), self.info().2 & 7)
    }
}

pub(crate) fn last_error() -> CvError {
    // SAFETY: the bridge returns a NUL-terminated string of this thread.
    CvError(unsafe { CStr::from_ptr(ffi::vs_error()) }.to_string_lossy().into_owned())
}

impl Mat {
    pub(crate) fn take(p: ffi::M) -> Result<Mat> {
        if p.is_null() { Err(last_error()) } else { Ok(Mat { p }) }
    }
    pub(crate) fn ptr(&self) -> ffi::P {
        self.p
    }
    pub(crate) fn ptr_mut(&mut self) -> ffi::M {
        self.make_unique();
        self.p
    }
    fn info(&self) -> (i32, i32, i32, usize, *mut u8) {
        let (mut r, mut c, mut t, mut s, mut d) = (0, 0, 0, 0usize, std::ptr::null_mut());
        // SAFETY: `p` is live and the out-pointers are ours.
        unsafe { ffi::vs_info(self.p, &mut r, &mut c, &mut t, &mut s, &mut d) };
        (r, c, t, s, d)
    }
    fn make_unique(&mut self) {
        // SAFETY: `p` is live.
        if unsafe { ffi::vs_unique(self.p) } == 0 {
            *self = self.deep();
        }
    }

    /// All zero.
    pub fn zeros<T: Elem>(rows: usize, cols: usize, channels: usize) -> Mat {
        let ty = T::DEPTH as i32 + ((channels as i32 - 1) << 5);
        // SAFETY: plain sizes; failure (memory) comes back as null.
        Mat::take(unsafe { ffi::vs_new(rows as i32, cols as i32, ty) }).expect("memory for a picture")
    }
    pub fn from_slice<T: Elem>(rows: usize, cols: usize, channels: usize, data: &[T]) -> Mat {
        assert_eq!(data.len(), rows * cols * channels, "pixels do not fill the picture");
        let mut m = Mat::zeros::<T>(rows, cols, channels);
        let w = cols * channels;
        for y in 0..rows {
            m.row_mut::<T>(y).copy_from_slice(&data[y * w..(y + 1) * w]);
        }
        m
    }
    pub fn full(rows: usize, cols: usize, bgr: [u8; 3]) -> Mat {
        let mut m = Mat::zeros::<u8>(rows, cols, 3);
        for y in 0..rows {
            for p in m.row_mut::<u8>(y).chunks_exact_mut(3) {
                p.copy_from_slice(&bgr);
            }
        }
        m
    }
    /// A copy with its own pixels.
    pub fn deep(&self) -> Mat {
        // SAFETY: `p` is live.
        Mat::take(unsafe { ffi::vs_clone(self.p) }).expect("memory for a picture")
    }

    pub fn rows(&self) -> usize {
        self.info().0 as usize
    }
    pub fn cols(&self) -> usize {
        self.info().1 as usize
    }
    pub fn channels(&self) -> usize {
        ((self.info().2 >> 5) & 0x7f) as usize + 1
    }
    pub fn depth_is(&self, d: Depth) -> bool {
        self.info().2 & 31 == d as i32
    }
    pub fn is_empty(&self) -> bool {
        let (r, c, ..) = self.info();
        r == 0 || c == 0
    }
    /// numpy's `shape` tells a grey picture from a colour one by its length.
    pub fn is_colour(&self) -> bool {
        self.channels() > 1
    }
    pub fn same_shape(&self, o: &Mat) -> bool {
        (self.rows(), self.cols(), self.channels()) == (o.rows(), o.cols(), o.channels())
    }

    pub fn row<T: Elem>(&self, y: usize) -> &[T] {
        let (r, c, t, step, d) = self.info();
        assert!(y < r as usize && t & 31 == T::DEPTH as i32, "row {y} of {self:?}");
        // SAFETY: the row lies inside the picture, its elements are T, and
        // the pixels live as long as &self.
        unsafe { std::slice::from_raw_parts(d.add(y * step).cast::<T>(), c as usize * self.channels()) }
    }
    pub fn row_mut<T: Elem>(&mut self, y: usize) -> &mut [T] {
        self.make_unique();
        let (r, c, t, step, d) = self.info();
        assert!(y < r as usize && t & 31 == T::DEPTH as i32, "row {y} of {self:?}");
        // SAFETY: as in `row`, and `make_unique` left no other holder.
        unsafe { std::slice::from_raw_parts_mut(d.add(y * step).cast::<T>(), c as usize * self.channels()) }
    }
    pub fn at<T: Elem>(&self, y: usize, x: usize) -> T {
        self.row::<T>(y)[x * self.channels()]
    }
    /// Every element, row by row.
    pub fn to_vec<T: Elem>(&self) -> Vec<T> {
        let mut v = Vec::with_capacity(self.rows() * self.cols() * self.channels());
        for y in 0..self.rows() {
            v.extend_from_slice(self.row::<T>(y));
        }
        v
    }

    /// The region x, y, w, h, sharing the pixels. It must lie inside.
    pub fn roi(&self, x: usize, y: usize, w: usize, h: usize) -> Mat {
        // SAFETY: the bridge checks the bounds.
        Mat::take(unsafe { ffi::vs_roi(self.p, x as i32, y as i32, w as i32, h as i32) })
            .unwrap_or_else(|e| panic!("region {x},{y} {w}x{h} of {self:?}: {e}"))
    }
    /// numpy's `img[y0:y1, x0:x1]` for bounds that are not negative.
    pub fn slice(&self, y0: i64, y1: i64, x0: i64, x1: i64) -> Mat {
        let cut = |a: i64, n: usize| pyslice(a, n);
        let (h, w) = (self.rows(), self.cols());
        let (a, b, c, d) = (cut(y0, h), cut(y1, h), cut(x0, w), cut(x1, w));
        self.roi(c.min(w), a.min(h), d.saturating_sub(c), b.saturating_sub(a))
    }

    /// One channel as a grey picture.
    pub fn plane(&self, k: usize) -> Mat {
        let n = self.channels();
        let mut out = Mat::zeros::<u8>(self.rows(), self.cols(), 1);
        for y in 0..self.rows() {
            let s = self.row::<u8>(y);
            for (o, p) in out.row_mut::<u8>(y).iter_mut().zip(s.chunks_exact(n)) {
                *o = p[k];
            }
        }
        out
    }
    pub fn to_f32(&self) -> Mat {
        self.map::<u8, f32>(|v| v as f32)
    }
    pub fn map<A: Elem, B: Elem>(&self, f: impl Fn(A) -> B) -> Mat {
        let mut out = Mat::zeros::<B>(self.rows(), self.cols(), self.channels());
        for y in 0..self.rows() {
            let s = self.row::<A>(y);
            for (o, v) in out.row_mut::<B>(y).iter_mut().zip(s) {
                *o = f(*v);
            }
        }
        out
    }
}

/// One end of a Python slice over `n` items: negative counts from the end.
fn pyslice(a: i64, n: usize) -> usize {
    let n = n as i64;
    (if a < 0 { (a + n).max(0) } else { a.min(n) }) as usize
}
