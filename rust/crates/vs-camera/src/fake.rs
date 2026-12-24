//! A camera that is not there, for tests: any names of settings, pictures,
//! delays and failures. A copy of a `FakeDevice` is another handle on it, so a
//! test can look at it and change it while a `CameraThread` uses it.
//!
//! ```
//! use vs_camera::{fake::{FakeBackend, FakeDevice, Family}, CameraThread};
//! let cam = FakeDevice::new(Family::GigeClassic).at("192.168.3.6");
//! let t = CameraThread::new(FakeBackend::with(&[&cam]), 0, None);
//! t.start();
//! assert!(t.frame_after(None, 1, 5.0).is_some());
//! assert_eq!(cam.get("ExposureTimeAbs"), 10000.0.into());
//! t.stop();
//! ```
use crate::device::{Backend, Clock, RealClock, Said, Video, Which};
use crate::{Device, DeviceInfo, Grab, Nodes, Value};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use vs_cv::Mat;

/// One setting of a fake camera.
#[derive(Debug, Clone)]
pub struct FakeNode {
    pub value: Value,
    pub min: Option<Value>,
    pub max: Option<Value>,
    pub step: Option<i64>,
    pub options: Vec<String>,
    pub writable: bool,
    pub readable: bool,
    /// Values it is refused, with an error
    pub refuses: Vec<Value>,
}
impl FakeNode {
    pub fn new(value: impl Into<Value>) -> Self {
        FakeNode { value: value.into(), min: None, max: None, step: None, options: vec![], writable: true, readable: true, refuses: vec![] }
    }
    pub fn range(value: impl Into<Value>, min: impl Into<Value>, max: impl Into<Value>) -> Self {
        FakeNode { min: Some(min.into()), max: Some(max.into()), ..Self::new(value) }
    }
    pub fn choice(value: &str, options: &[&str]) -> Self {
        FakeNode { options: options.iter().map(|o| o.to_string()).collect(), ..Self::new(value) }
    }
    pub fn step(self, step: i64) -> Self {
        FakeNode { step: Some(step), ..self }
    }
    pub fn read_only(self) -> Self {
        FakeNode { writable: false, ..self }
    }
}

/// Which settings a new fake camera has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// USB3, ace2, dart: ExposureTime, Gain (dB)
    Usb3,
    /// Older GigE ace, as the acA5472-5gc: ExposureTimeAbs, GainRaw
    GigeClassic,
    /// No settings at all
    Minimal,
    /// Settings that cannot be written
    ReadOnly,
}

/// What the picture is made from.
pub struct Shot {
    /// Counted from 1
    pub number: u64,
    /// Exposure and gain when it was taken (`pipeline_depth`): 5000 and 0
    /// without such settings
    pub exposure_us: f64,
    pub gain: f64,
}
type Painter = Box<dyn FnMut(&Shot) -> Mat + Send>;

/// How a fake camera behaves. All of it can be changed while it is in use.
pub struct Behaviour {
    pub info: DeviceInfo,
    /// Only its address finds it, as on a network discovery does not cross.
    pub hidden: bool,
    pub nodes: Vec<(String, FakeNode)>,
    pub transport: Vec<(String, FakeNode)>,
    /// Refuse the next N opens (`u32::MAX`: all) with `open_error`.
    pub fail_opens: u32,
    pub open_error: String,
    pub open_delay_s: f64,
    /// Time from one frame to the next.
    pub period_s: f64,
    /// Every Nth frame is broken; 0 = none.
    pub fail_every: u64,
    pub frame_error: String,
    /// Waiting for a frame is an error.
    pub grab_error: Option<String>,
    /// No frame comes, as from a camera waiting for its trigger.
    pub silent: bool,
    /// The cable is out.
    pub removed: bool,
    /// Grabbing ended by itself.
    pub stalled: bool,
    /// Frames taken before a change of exposure that still come after it.
    pub pipeline_depth: usize,
    /// Everything that was done: "open", "start", "set ExposureTime"...
    pub log: Vec<(String, Option<Value>)>,
    painter: Option<Painter>,
    in_flight: VecDeque<(f64, f64)>,
    frames: u64,
    open: bool,
    grabbing: bool,
}

#[derive(Clone)]
pub struct FakeDevice(Arc<Mutex<Behaviour>>);

fn nodes_of(f: Family) -> Vec<(String, FakeNode)> {
    let auto = || FakeNode::choice("Off", &["Off", "Once", "Continuous"]);
    let v: Vec<(&str, FakeNode)> = match f {
        Family::Usb3 => vec![
            ("ExposureTime", FakeNode::range(5000.0, 20.0, 1e6)), ("Gain", FakeNode::range(0.0, 0.0, 36.0)),
            ("ExposureAuto", FakeNode::new("Off")), ("GainAuto", FakeNode::new("Off")), ("BalanceWhiteAuto", FakeNode::new("Off")),
        ],
        Family::GigeClassic => vec![
            ("ExposureTimeAbs", FakeNode::range(5000.0, 35.0, 999999.0)), ("GainRaw", FakeNode::range(0, 0, 512)),
            ("ExposureAuto", auto()), ("GainAuto", auto()), ("BalanceWhiteAuto", auto()),
            ("BalanceRatioSelector", FakeNode::choice("Red", &["Red", "Green", "Blue"])), ("BalanceRatioAbs", FakeNode::range(1.0, 0.0, 15.98)),
            ("PixelFormat", FakeNode::choice("BayerRG8", &["Mono8", "BayerRG8", "BayerRG12", "YUV422Packed"])),
            ("Width", FakeNode::range(5472, 16, 5496).step(16)), ("Height", FakeNode::range(3648, 16, 3672).step(2)),
            ("WidthMax", FakeNode::new(5496).read_only()), ("HeightMax", FakeNode::new(3672).read_only()),
            ("OffsetX", FakeNode::range(0, 0, 5480).step(2)), ("OffsetY", FakeNode::range(0, 0, 3656).step(2)),
            ("ReverseX", FakeNode::new(false)), ("ReverseY", FakeNode::new(false)),
            ("GammaEnable", FakeNode::new(true)), ("GammaSelector", FakeNode::choice("User", &["User", "sRGB"])),
            ("Gamma", FakeNode::range(1.0, 0.0, 3.99998)), ("BlackLevelRaw", FakeNode::range(0, 0, 255)),
            ("AcquisitionFrameRateEnable", FakeNode::new(false)), ("AcquisitionFrameRateAbs", FakeNode::range(29.0, 0.000288, 100000.0)),
            ("ResultingFrameRateAbs", FakeNode::new(5.16).read_only()),
            ("TriggerSelector", FakeNode::choice("FrameStart", &["AcquisitionStart", "FrameStart"])),
            ("TriggerMode", FakeNode::choice("Off", &["Off", "On"])), ("TriggerSource", FakeNode::choice("Line1", &["Line1", "Software"])),
            ("TriggerActivation", FakeNode::choice("RisingEdge", &["RisingEdge", "FallingEdge"])),
            ("TriggerDelayAbs", FakeNode::range(0.0, 0.0, 1e6)),
            ("GevSCPSPacketSize", FakeNode::range(1500, 220, 16404).step(4)), ("GevSCPD", FakeNode::range(0, 0, 65535)),
            ("GevCurrentIPAddress", FakeNode::new(0xC0A80306i64).read_only()), ("GevCurrentSubnetMask", FakeNode::new(0xFFFFFF00i64).read_only()),
            ("GevCurrentDefaultGateway", FakeNode::new(0).read_only()), ("GevPersistentIPAddress", FakeNode::new(0xC0A80306i64)),
            ("GevPersistentSubnetMask", FakeNode::new(0xFFFF0000i64)), ("GevPersistentDefaultGateway", FakeNode::new(0)),
            ("GevCurrentIPConfiguration", FakeNode::range(4, 0, 7)),
        ],
        Family::Minimal => vec![],
        Family::ReadOnly => vec![
            ("ExposureTime", FakeNode::range(5000.0, 20.0, 100000.0).read_only()), ("Gain", FakeNode::range(0.0, 0.0, 36.0).read_only()),
        ],
    };
    v.into_iter().map(|(n, v)| (n.to_string(), v)).collect()
}

impl FakeDevice {
    pub fn new(f: Family) -> Self {
        let (model, serial, class) = match f {
            Family::Usb3 => ("a2A1920-51gcPRO", "USB0001", "BaslerUsb"),
            Family::GigeClassic => ("acA5472-5gc", "GIGE0001", "BaslerGigE"),
            Family::Minimal => ("acA640-90um", "MIN0001", "BaslerUsb"),
            Family::ReadOnly => ("acA2500-14gm", "RO0001", "BaslerUsb"),
        };
        let info = DeviceInfo { vendor: "Basler".into(), model: model.into(), serial: serial.into(), class: class.into(), ..Default::default() };
        FakeDevice(Arc::new(Mutex::new(Behaviour {
            info, hidden: false, nodes: nodes_of(f), transport: vec![("HeartbeatTimeout".into(), FakeNode::range(3000, 500, 600000))],
            fail_opens: 0, open_error: "The device is controlled by another application.".into(), open_delay_s: 0.0, period_s: 0.005,
            fail_every: 0, frame_error: "simulated grab failure".into(), grab_error: None, silent: false, removed: false, stalled: false,
            pipeline_depth: 0, log: vec![], painter: None, in_flight: VecDeque::new(), frames: 0, open: false, grabbing: false,
        })))
    }
    pub fn at(self, ip: &str) -> Self {
        self.with(|b| b.info.ip = ip.into());
        self
    }
    /// Look at it or change it, between two steps of the camera.
    pub fn with<T>(&self, f: impl FnOnce(&mut Behaviour) -> T) -> T {
        f(&mut self.lock())
    }
    fn lock(&self) -> MutexGuard<'_, Behaviour> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// The same picture every time.
    pub fn show(&self, picture: &Mat) {
        let p = picture.clone();
        self.paint(move |_| p.clone());
    }
    /// A picture made for each frame (BGR, 8 bit).
    pub fn paint(&self, f: impl FnMut(&Shot) -> Mat + Send + 'static) {
        self.lock().painter = Some(Box::new(f));
    }
    /// The value of a setting of the camera. Panics when it has no such one.
    pub fn get(&self, name: &str) -> Value {
        self.with(|b| b.nodes.iter().find(|n| n.0 == name).unwrap_or_else(|| panic!("no setting {name}")).1.value.clone())
    }
    /// Adds a setting, or puts another in its place.
    pub fn put(&self, name: &str, node: FakeNode) {
        self.with(|b| {
            b.nodes.retain(|n| n.0 != name);
            b.nodes.push((name.into(), node));
        });
    }
    /// Everything written to a setting, in order.
    pub fn written(&self, name: &str) -> Vec<Value> {
        let key = format!("set {name}");
        self.with(|b| b.log.iter().filter(|l| l.0 == key).filter_map(|l| l.1.clone()).collect())
    }
    /// How often something was done: "open", "close", "start", "stop"...
    pub fn times(&self, what: &str) -> usize {
        self.with(|b| b.log.iter().filter(|l| l.0 == what).count())
    }
}

impl Behaviour {
    fn node(&self, of: Nodes, name: &str) -> Said<&FakeNode> {
        let all = if of == Nodes::Camera { &self.nodes } else { &self.transport };
        all.iter().find(|n| n.0 == name).map(|n| &n.1).ok_or_else(|| format!("Node {name} not found"))
    }
    fn note(&mut self, what: &str) {
        self.log.push((what.into(), None));
    }
    fn number(&self, names: [&str; 3], or: f64) -> f64 {
        names.iter().find_map(|n| self.node(Nodes::Camera, n).ok()?.value.number().ok()).unwrap_or(or)
    }
}

struct Seat {
    cam: FakeDevice,
    clock: Arc<dyn Clock>,
}
impl Device for Seat {
    fn open(&mut self) -> Said<()> {
        let delay = self.cam.with(|b| b.open_delay_s);
        if delay > 0.0 {
            self.clock.sleep(delay);
        }
        self.cam.with(|b| {
            if b.fail_opens > 0 {
                if b.fail_opens != u32::MAX {
                    b.fail_opens -= 1;
                }
                b.note("open refused");
                return Err(b.open_error.clone());
            }
            b.note("open");
            b.open = true;
            Ok(())
        })
    }
    fn is_open(&self) -> bool {
        self.cam.lock().open
    }
    fn close(&mut self) {
        self.cam.with(|b| {
            b.note("close");
            (b.open, b.grabbing) = (false, false);
        });
    }
    fn destroy(&mut self) {
        self.cam.lock().note("destroy");
    }
    fn info(&self) -> DeviceInfo {
        self.cam.lock().info.clone()
    }
    fn has(&self, of: Nodes, name: &str) -> bool {
        self.cam.lock().node(of, name).is_ok()
    }
    fn writable(&self, of: Nodes, name: &str) -> bool {
        self.cam.lock().node(of, name).is_ok_and(|n| n.writable)
    }
    fn readable(&self, of: Nodes, name: &str) -> bool {
        self.cam.lock().node(of, name).is_ok_and(|n| n.readable)
    }
    fn get(&self, of: Nodes, name: &str) -> Said<Value> {
        let b = self.cam.lock();
        let n = b.node(of, name)?;
        if n.readable { Ok(n.value.clone()) } else { Err("node is not readable".into()) }
    }
    fn set(&mut self, of: Nodes, name: &str, v: Value) -> Said<()> {
        let mut b = self.cam.lock();
        let n = b.node(of, name)?;
        if !n.writable {
            return Err("node is read-only".into());
        }
        if n.refuses.contains(&v) || !n.options.is_empty() && !n.options.iter().any(|o| v == Value::Text(o.clone())) {
            return Err(format!("{name}: value refused"));
        }
        let of_it = if of == Nodes::Camera { &mut b.nodes } else { &mut b.transport };
        if let Some(n) = of_it.iter_mut().find(|n| n.0 == name) {
            n.1.value = v.clone();
        }
        b.log.push((format!("set {name}"), Some(v)));
        Ok(())
    }
    fn min(&self, of: Nodes, name: &str) -> Said<Value> {
        self.cam.lock().node(of, name)?.min.clone().ok_or_else(|| "no minimum".into())
    }
    fn max(&self, of: Nodes, name: &str) -> Said<Value> {
        self.cam.lock().node(of, name)?.max.clone().ok_or_else(|| "no maximum".into())
    }
    fn step(&self, of: Nodes, name: &str) -> Said<i64> {
        self.cam.lock().node(of, name)?.step.ok_or_else(|| "no step".into())
    }
    fn options(&self, of: Nodes, name: &str) -> Vec<String> {
        self.cam.lock().node(of, name).map_or(vec![], |n| n.options.clone())
    }
    fn start_grabbing(&mut self) -> Said<()> {
        self.cam.with(|b| {
            b.note("start");
            b.grabbing = true;
        });
        Ok(())
    }
    fn stop_grabbing(&mut self) -> Said<()> {
        self.cam.with(|b| {
            b.note("stop");
            b.grabbing = false;
        });
        Ok(())
    }
    fn is_grabbing(&self) -> bool {
        let b = self.cam.lock();
        b.grabbing && !b.removed && !b.stalled
    }
    fn removed(&self) -> bool {
        self.cam.lock().removed
    }
    fn retrieve(&mut self, timeout_ms: u32) -> Said<Grab> {
        let timeout = timeout_ms as f64 / 1000.0;
        let (period, silent) = self.cam.with(|b| (b.period_s, b.silent));
        self.clock.sleep(if silent { timeout } else { period.min(timeout) });
        let mut b = self.cam.lock();
        if b.silent || b.period_s > timeout {
            return Ok(Grab::Nothing);
        }
        b.frames += 1;
        if b.removed {
            return Err("The camera device has been physically removed.".into());
        }
        if let Some(e) = &b.grab_error {
            return Err(e.clone());
        }
        let now = (b.number(["ExposureTime", "ExposureTimeAbs", ""], 5000.0), b.number(["Gain", "GainAbs", "GainRaw"], 0.0));
        b.in_flight.push_back(now);
        let (exposure_us, gain) = if b.in_flight.len() > b.pipeline_depth { b.in_flight.pop_front().unwrap_or(now) } else { b.in_flight[0] };
        if b.fail_every > 0 && b.frames % b.fail_every == 0 {
            return Ok(Grab::Failed(b.frame_error.clone()));
        }
        let shot = Shot { number: b.frames, exposure_us, gain };
        Ok(Grab::Frame(match &mut b.painter {
            Some(p) => p(&shot),
            None => Mat::full(120, 160, [(shot.number * 7 % 250) as u8; 3]),
        }))
    }
}

/// An ordinary camera: gives these pictures over and over, None = no frame.
struct FakeVideo {
    frames: Vec<Option<Mat>>,
    at: usize,
    clock: Arc<dyn Clock>,
    log: Arc<Mutex<Vec<String>>>,
}
impl Video for FakeVideo {
    fn read(&mut self) -> Option<Mat> {
        self.clock.sleep(0.005);
        let f = self.frames.get(self.at % self.frames.len().max(1)).cloned().flatten();
        self.at += 1;
        f
    }
}
impl Drop for FakeVideo {
    fn drop(&mut self) {
        self.log.lock().unwrap_or_else(PoisonError::into_inner).push("video released".into());
    }
}

/// A computer with these cameras.
pub struct FakeBackend {
    devices: Vec<FakeDevice>,
    /// Why there is no Basler driver; None: there is.
    pub no_driver: Option<String>,
    /// What an ordinary camera shows; None: there is none.
    pub ordinary: Option<Vec<Option<Mat>>>,
    pub holders: Vec<String>,
    pub clock: Arc<dyn Clock>,
    /// What was printed.
    pub log: Arc<Mutex<Vec<String>>>,
}
impl FakeBackend {
    pub fn new(devices: &[&FakeDevice]) -> Self {
        FakeBackend { devices: devices.iter().map(|d| (*d).clone()).collect(), no_driver: None, ordinary: None, holders: vec![],
            clock: Arc::new(RealClock::default()), log: Arc::default() }
    }
    pub fn with(devices: &[&FakeDevice]) -> Arc<dyn Backend> {
        Arc::new(Self::new(devices))
    }
    fn seen(&self) -> impl Iterator<Item = &FakeDevice> {
        self.devices.iter().filter(|d| !d.lock().hidden)
    }
}
impl Backend for FakeBackend {
    fn unavailable(&self) -> Option<String> {
        self.no_driver.clone()
    }
    fn devices(&self) -> Said<Vec<DeviceInfo>> {
        Ok(self.seen().map(|d| d.lock().info.clone()).collect())
    }
    fn create(&self, which: &Which) -> Said<Box<dyn Device>> {
        let cam = match which {
            Which::Listed(i) => self.seen().nth(*i),
            Which::Ip(t) => self.devices.iter().find(|d| d.lock().info.ip == *t),
            Which::Serial(t) => self.seen().find(|d| d.lock().info.serial == *t),
            Which::Name(t) => self.seen().find(|d| d.lock().info.name == *t),
        };
        let cam = cam.ok_or("No device is available or no device contains the provided device info properties.")?;
        Ok(Box::new(Seat { cam: cam.clone(), clock: self.clock.clone() }))
    }
    fn video(&self, _index: usize) -> Option<Box<dyn Video>> {
        let frames = self.ordinary.clone()?;
        Some(Box::new(FakeVideo { frames, at: 0, clock: self.clock.clone(), log: self.log.clone() }))
    }
    fn holders(&self) -> Vec<String> {
        self.holders.clone()
    }
    fn clock(&self) -> Arc<dyn Clock> {
        self.clock.clone()
    }
    fn log(&self, line: &str) {
        self.log.lock().unwrap_or_else(PoisonError::into_inner).push(line.into());
    }
}
