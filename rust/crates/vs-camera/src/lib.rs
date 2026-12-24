//! The camera: Basler through Pylon's own library, others through OpenCV, one
//! thread per camera.
//!
//! What a window or a job uses is `CameraThread`: it opens the camera, keeps
//! the newest frame and applies settings between frames. `PylonCamera` is what
//! a function given to `CameraThread::call` gets: settings, colour gains, the
//! camera's own IP address. Below it is `Device`, one camera, made by a
//! `Backend`: `system()` is the real one, `fake::FakeBackend` one for tests.
//!
//! Three things that matter:
//! * A camera is opened by its address (an IP address or a serial number) when
//!   one is set. By IP it answers where discovery does not find it.
//! * Exposure and gain have other names, and gain another unit, on other
//!   camera families: every setting looks for the one this camera has.
//! * A GigE camera admits one connection. Opens of one camera in this process
//!   wait for each other, a stop during opening lets go of it, and a refused
//!   open is retried until the camera has dropped a dead program's connection.
#[cfg(test)]
mod agree;
mod camera;
mod device;
pub mod fake;
mod holders;
mod names;
mod picture;
mod pylonc;
mod settings;
mod system;
mod thread;

pub use camera::{GainUnit, PylonCamera};
pub use device::{list_devices, probe_address, Backend, Clock, Device, DeviceInfo, Grab, Nodes, RealClock, Value, Video, Which};
pub use holders::who_holds_camera;
pub use picture::{balance_on_white, rotate_frame, turn_code, white_patch, White, WhiteBalance};
pub use settings::{is_ip, CameraSettings, Roi};
pub use system::system;
pub use thread::CameraThread;

/// What went wrong, in words for the operator (Python's `CameraError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraError(pub String);

impl std::fmt::Display for CameraError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for CameraError {}
impl From<vs_cv::CvError> for CameraError {
    fn from(e: vs_cv::CvError) -> Self {
        CameraError(e.0)
    }
}
pub type Result<T> = std::result::Result<T, CameraError>;
