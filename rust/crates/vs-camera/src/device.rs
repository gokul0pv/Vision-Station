//! One camera as its driver shows it, and where cameras come from.
use crate::{is_ip, CameraError, Result};
use serde_json::{json, Map};
use std::sync::Arc;
use std::time::{Duration, Instant};
use vs_cv::Mat;

/// What a driver says: an `Err` carries its own words.
pub type Said<T> = std::result::Result<T, String>;

/// The value of a camera's setting (a GenICam node).
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
}
impl Value {
    /// Python's `float(v)`
    pub fn number(&self) -> Said<f64> {
        match self {
            Value::Int(v) => Ok(*v as f64),
            Value::Float(v) => Ok(*v),
            Value::Bool(v) => Ok(*v as i64 as f64),
            Value::Text(v) => v.trim().parse().map_err(|_| format!("could not convert string to float: '{v}'")),
        }
    }
    /// Python's `int(v)`
    pub fn whole(&self) -> Said<i64> {
        match self {
            Value::Int(v) => Ok(*v),
            Value::Text(v) => v.trim().parse().map_err(|_| format!("invalid literal for int() with base 10: '{v}'")),
            v => v.number().map(|n| n as i64),
        }
    }
    pub fn json(&self) -> serde_json::Value {
        match self {
            Value::Int(v) => json!(v),
            Value::Float(v) => json!(v),
            Value::Bool(v) => json!(v),
            Value::Text(v) => json!(v),
        }
    }
}
macro_rules! from {
    ($($t:ty => $k:ident),*) => { $( impl From<$t> for Value { fn from(v: $t) -> Self { Value::$k(v.into()) } } )* };
}
from!(i64 => Int, i32 => Int, f64 => Float, bool => Bool, &str => Text, String => Text);

#[derive(Debug, Clone, Default, PartialEq)]
pub struct DeviceInfo {
    pub vendor: String,
    pub model: String,
    pub serial: String,
    /// "" for a camera without one
    pub ip: String,
    /// "BaslerGigE", "BaslerUsb"...
    pub class: String,
    /// The user's own name for it, kept in the camera
    pub name: String,
}

/// The camera's own settings, or those of the connection to it (the heartbeat).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nodes {
    Camera,
    Transport,
}

pub enum Grab {
    /// Nothing came in time: normal while waiting for a trigger.
    Nothing,
    /// A frame came, but broken; the driver's words.
    Failed(String),
    /// BGR
    Frame(Mat),
}

/// One camera. Used by one thread at a time.
pub trait Device: Send {
    fn open(&mut self) -> Said<()>;
    fn is_open(&self) -> bool;
    fn close(&mut self);
    /// Let go of it for good, open or not.
    fn destroy(&mut self);
    fn info(&self) -> DeviceInfo;

    fn has(&self, of: Nodes, name: &str) -> bool;
    fn writable(&self, of: Nodes, name: &str) -> bool;
    fn readable(&self, of: Nodes, name: &str) -> bool;
    fn get(&self, of: Nodes, name: &str) -> Said<Value>;
    fn set(&mut self, of: Nodes, name: &str, v: Value) -> Said<()>;
    fn min(&self, of: Nodes, name: &str) -> Said<Value>;
    fn max(&self, of: Nodes, name: &str) -> Said<Value>;
    /// The step between two values of a whole number.
    fn step(&self, of: Nodes, name: &str) -> Said<i64>;
    /// The choices of an enumeration; empty for anything else.
    fn options(&self, of: Nodes, name: &str) -> Vec<String>;

    /// Continuously; only the newest frame is kept.
    fn start_grabbing(&mut self) -> Said<()>;
    fn stop_grabbing(&mut self) -> Said<()>;
    fn is_grabbing(&self) -> bool;
    /// Unplugged, or lost from the network.
    fn removed(&self) -> bool;
    fn retrieve(&mut self, timeout_ms: u32) -> Said<Grab>;
}

/// An ordinary camera (OpenCV). Dropped = let go of.
pub trait Video: Send {
    fn read(&mut self) -> Option<Mat>;
}

/// How a camera is named to the driver.
#[derive(Debug, Clone, PartialEq)]
pub enum Which {
    /// Place in `Backend::devices`
    Listed(usize),
    Ip(String),
    Serial(String),
    Name(String),
}

/// Time, so that a test can pass hours in a moment.
pub trait Clock: Send + Sync {
    /// Seconds
    fn now(&self) -> f64;
    fn sleep(&self, seconds: f64);
    /// Until `done`, or false after `timeout` seconds.
    fn wait(&self, timeout: f64, done: &dyn Fn() -> bool) -> bool {
        let end = self.now() + timeout;
        while !done() {
            if self.now() >= end {
                return false;
            }
            self.sleep(0.001);
        }
        true
    }
    /// Around a camera's thread, for a clock that takes turns; `starting` is
    /// called by the thread that starts it.
    fn starting(&self) -> u64 {
        0
    }
    fn begins(&self, _thread: u64) {}
    fn ends(&self) {}
}
pub struct RealClock(Instant);
impl Default for RealClock {
    fn default() -> Self {
        RealClock(Instant::now())
    }
}
impl Clock for RealClock {
    fn now(&self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }
    fn sleep(&self, seconds: f64) {
        std::thread::sleep(Duration::from_secs_f64(seconds.max(0.0)));
    }
}

/// Where cameras come from: `system()`, or `fake::FakeBackend` in a test.
pub trait Backend: Send + Sync {
    /// Why Basler cameras cannot be used on this computer; None when they can.
    fn unavailable(&self) -> Option<String>;
    /// The Basler cameras discovery finds, none of them opened.
    fn devices(&self) -> Said<Vec<DeviceInfo>>;
    fn create(&self, which: &Which) -> Said<Box<dyn Device>>;
    /// An ordinary camera, or None when it does not open.
    fn video(&self, index: usize) -> Option<Box<dyn Video>>;
    /// What tells the ordinary camera of this number from every other one;
    /// None when the system does not say.
    fn video_name(&self, _index: usize) -> Option<String> {
        None
    }
    /// Other programs that may hold a camera.
    fn holders(&self) -> Vec<String> {
        crate::who_holds_camera()
    }
    fn clock(&self) -> Arc<dyn Clock>;
    fn log(&self, line: &str) {
        eprintln!("[camera] {line}");
    }
}

/// {index, vendor, model, serial, ip} of the Basler cameras discovery finds.
/// A GigE camera it misses can still be opened by its IP address.
pub fn list_devices(b: &dyn Backend) -> Result<Vec<Map<String, serde_json::Value>>> {
    if b.unavailable().is_some() {
        return Ok(vec![]);
    }
    let found = b.devices().map_err(CameraError)?;
    Ok(found.into_iter().enumerate().map(|(i, d)| {
        let v = json!({"index": i, "vendor": d.vendor, "model": d.model, "serial": d.serial, "ip": d.ip});
        v.as_object().cloned().unwrap_or_default()
    }).collect())
}

/// Can a camera be reached at this address? {model, serial, ip}. Opens nothing.
pub fn probe_address(b: &dyn Backend, address: &str) -> Result<Map<String, serde_json::Value>> {
    if b.unavailable().is_some() {
        return Err(CameraError("the Basler camera driver (pylon) is not installed".into()));
    }
    let mut d = create(b, address, 0)?;
    let i = d.info();
    d.destroy();
    let v = json!({"model": i.model, "serial": i.serial, "ip": if is_ip(address) { address } else { "" }});
    Ok(v.as_object().cloned().unwrap_or_default())
}

pub(crate) fn first_line(e: &str) -> &str {
    e.lines().next().unwrap_or("RuntimeError")
}

/// The camera at an address (IP, serial number or name), or by its number.
pub(crate) fn create(b: &dyn Backend, address: &str, index: usize) -> Result<Box<dyn Device>> {
    let address = address.trim();
    if !address.is_empty() {
        let ip = is_ip(address);
        let (which, how) = if ip {
            (Which::Ip(address.into()), format!("at {address}"))
        } else if address.chars().all(|c| c.is_ascii_digit()) {
            (Which::Serial(address.into()), format!("with serial number {address}"))
        } else {
            (Which::Name(address.into()), format!("named {address}"))
        };
        return b.create(&which).map_err(|e| {
            let hint = if ip { "" } else {
                " Finding a camera by serial number needs GigE discovery, which does not work on every network - enter its IP address instead."
            };
            CameraError(format!("No Basler camera answered {how} ({}).{hint} Check the cable, the power and that the PC's network port is on the camera's subnet.", first_line(&e)))
        });
    }
    let n = b.devices().map_err(CameraError)?.len();
    if n == 0 {
        return Err(CameraError("No Basler camera found. Enter the camera's IP address under Settings > Camera - discovery does not reach every camera, but an address always does.".into()));
    }
    if index >= n {
        return Err(CameraError(format!("Camera {index} requested but only {n} camera(s) were found.")));
    }
    b.create(&Which::Listed(index)).map_err(CameraError)
}
