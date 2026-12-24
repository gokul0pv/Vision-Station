//! Pictures. `Mat` is an OpenCV picture; `np` is numpy's arithmetic, so a
//! mean or a percentile is the same number the Python app computed.
mod ffi;
pub mod mat;
mod normal;
pub mod np;
pub mod ops;
pub mod video;

pub use mat::{Depth, Elem, Mat};

/// What went wrong inside OpenCV, as the Python app reports it (`cv2.error`).
#[derive(Debug, Clone, PartialEq)]
pub struct CvError(pub String);

impl std::fmt::Display for CvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for CvError {}

pub type Result<T> = std::result::Result<T, CvError>;
