//! The cameras of this computer.
use crate::device::{Backend, Clock, RealClock, Said, Video, Which};
use crate::pylonc::Pylon;
use crate::{Device, DeviceInfo};
use std::sync::{Arc, OnceLock};
use vs_cv::{video::Capture, Mat};

struct System {
    pylon: OnceLock<Said<Arc<Pylon>>>,
    clock: Arc<RealClock>,
}
/// Basler cameras through Pylon, others through OpenCV. Pylon is loaded the
/// first time it is asked for.
pub fn system() -> Arc<dyn Backend> {
    static ONE: OnceLock<Arc<System>> = OnceLock::new();
    ONE.get_or_init(|| Arc::new(System { pylon: OnceLock::new(), clock: Arc::default() })).clone()
}
impl System {
    fn pylon(&self) -> Said<&Arc<Pylon>> {
        self.pylon.get_or_init(Pylon::load).as_ref().map_err(String::clone)
    }
}
impl Video for Capture {
    fn read(&mut self) -> Option<Mat> {
        Capture::read(self)
    }
}
impl Backend for System {
    fn unavailable(&self) -> Option<String> {
        self.pylon().err()
    }
    fn devices(&self) -> Said<Vec<DeviceInfo>> {
        self.pylon()?.devices()
    }
    fn create(&self, which: &Which) -> Said<Box<dyn Device>> {
        self.pylon()?.create(which)
    }
    fn video(&self, index: usize) -> Option<Box<dyn Video>> {
        Capture::open(index).map(|c| Box::new(c) as _)
    }
    fn video_name(&self, index: usize) -> Option<String> {
        crate::names::video_name(index)
    }
    fn clock(&self) -> Arc<dyn Clock> {
        self.clock.clone()
    }
}
