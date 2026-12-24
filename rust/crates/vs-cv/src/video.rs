//! An ordinary camera (`cv2.VideoCapture`).
use crate::{ffi, Mat};

pub struct Capture(*mut ffi::Cap);
// SAFETY: OpenCV's capture may move between threads; it is used by one at a time.
unsafe impl Send for Capture {}

impl Capture {
    /// Through DirectShow on Windows, keeping one frame only. None when the
    /// camera does not open.
    pub fn open(index: usize) -> Option<Capture> {
        if blocked() {
            eprintln!("camera {index} NOT opened: tests and development builds never use this computer's camera (VS_CAMERA=1 allows it)\n{}",
                std::backtrace::Backtrace::force_capture());
            return None;
        }
        // SAFETY: a plain number; failure comes back as null.
        let p = unsafe { ffi::vs_cap_open(index as i32, if cfg!(windows) { 700 } else { 0 }) };
        (!p.is_null()).then_some(Capture(p))
    }
    pub fn read(&mut self) -> Option<Mat> {
        // SAFETY: `self.0` is live until dropped.
        Mat::take(unsafe { ffi::vs_cap_read(self.0) }).ok()
    }
}
/// Tests never open the computer's own camera, whoever wrote them: a development
/// build refuses, and so does any program started with VS_NO_CAMERA.
/// A person who wants to try a real camera with one sets VS_CAMERA=1.
fn blocked() -> bool {
    std::env::var_os("VS_NO_CAMERA").is_some() || cfg!(debug_assertions) && std::env::var_os("VS_CAMERA").is_none()
}
impl Drop for Capture {
    fn drop(&mut self) {
        // SAFETY: made by `vs_cap_open`, freed once.
        unsafe { ffi::vs_cap_free(self.0) }
    }
}
