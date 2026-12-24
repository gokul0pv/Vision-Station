//! `pylonc.rs` against a stand-in for Pylon's C library, compiled with Basler's
//! own headers (tools/pylonc_stub.sh). It ends the program when a function is
//! called in an order Basler does not allow.
use super::*;
use crate::device::{Clock, RealClock, Video};
use crate::{Backend, CameraSettings, CameraThread};
use std::sync::MutexGuard;

/// Its cameras are one computer's: one test at a time.
static ONE: Mutex<()> = Mutex::new(());
struct Stub {
    pylon: Arc<Pylon>,
    _one: MutexGuard<'static, ()>,
}
fn path() -> PathBuf {
    let p = std::env::var("VS_PYLONC_STUB").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.check/camera/libpylonc.dylib").into());
    assert!(Path::new(&p).exists(), "run tools/pylonc_stub.sh");
    p.into()
}
fn stub() -> Stub {
    let one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    Stub { pylon: Arc::new(Pylon::load_from(&path()).unwrap()), _one: one }
}
impl Stub {
    fn count(&self, name: &str) -> c_int {
        // SAFETY: the stand-in's own functions
        unsafe { self.pylon.api._lib.get::<unsafe extern "C" fn() -> c_int>(name.as_bytes()).unwrap()() }
    }
    /// Cameras and converters not given back.
    fn live(&self) -> c_int {
        self.count("pylonc_stub_live")
    }
    fn busy(&self, yes: bool) {
        // SAFETY: as above
        unsafe { self.pylon.api._lib.get::<unsafe extern "C" fn(c_int)>(b"pylonc_stub_busy").unwrap()(yes as c_int) }
    }
}
const CAM: Nodes = Nodes::Camera;
fn gige() -> Which {
    Which::Ip("10.0.0.5".into())
}
/// Frame number `n` as the stand-in's converter makes it: B, G, R = grey, +1, +2.
fn frame(n: u32) -> Vec<u8> {
    (0..32).flat_map(|i| (0..3).map(move |k| (n * 10 + i + k) as u8)).collect()
}
#[track_caller]
fn is_frame(g: Said<Grab>, n: u32) {
    let Ok(Grab::Frame(m)) = g else { panic!("no frame") };
    assert_eq!((m.rows(), m.cols(), m.channels()), (4, 8, 3));
    assert_eq!(m.to_vec::<u8>(), frame(n));
}

#[test]
fn finds_and_names_cameras() {
    let s = stub();
    let p = &s.pylon;
    // by address first: from then on discovery lists it too
    let g = p.create(&gige()).unwrap();
    let want = DeviceInfo { vendor: "Basler".into(), model: "stub-gige".into(), serial: "222".into(), ip: "10.0.0.5".into(), class: "BaslerGigE".into(), name: "side".into() };
    assert_eq!(g.info(), want);
    let all = p.devices().unwrap();
    assert_eq!((all.len(), all[0].model.as_str(), all[0].ip.as_str(), &all[1]), (2, "stub-usb", "", &want));
    for (w, serial) in [(Which::Listed(0), "111"), (Which::Listed(1), "222"), (Which::Serial("111".into()), "111"), (Which::Name("side".into()), "222")] {
        assert_eq!(p.create(&w).unwrap().info().serial, serial, "{w:?}");
    }
    for w in [Which::Listed(2), Which::Serial("9".into()), Which::Name("x".into()), Which::Ip("10.0.0.6".into())] {
        let e = p.create(&w).err().unwrap();
        assert_eq!(e, "No device is available or no device contains the provided device info properties.", "{w:?}");
    }
    assert_eq!(p.create(&Which::Ip("10.0.0.9".into())).err().unwrap(), "No route to the device.");
    drop(g);
    assert_eq!(s.live(), 0);
}

#[test]
fn reads_and_writes_settings() {
    let s = stub();
    let mut d = s.pylon.create(&gige()).unwrap();
    assert!(!d.is_open() && !d.has(CAM, "Width"));
    let probed = s.count("pylonc_stub_probed");
    d.open().unwrap();
    assert!(d.is_open() && !d.is_grabbing() && !d.removed());
    assert_eq!(s.count("pylonc_stub_probed"), probed + 1);
    // left as Pylon's InstantCamera leaves it
    assert_eq!(d.get(CAM, "AcquisitionMode"), Ok("Continuous".into()));
    assert_eq!(d.get(CAM, "TriggerMode"), Ok("Off".into()));
    assert_eq!(d.get(CAM, "TriggerSelector"), Ok("FrameStart".into()));

    let whole = |d: &dyn Device, n| (d.get(CAM, n), d.min(CAM, n), d.max(CAM, n), d.step(CAM, n));
    assert_eq!(whole(&*d, "Width"), (Ok(8.into()), Ok(2.into()), Ok(64.into()), Ok(2)));
    let e = "ExposureTimeAbs";
    assert_eq!((d.get(CAM, e), d.min(CAM, e), d.max(CAM, e)), (Ok(5000.0.into()), Ok(35.0.into()), Ok(1e6.into())));
    for (n, v) in [(e, Value::Float(1234.5)), ("Width", 32.into()), ("ReverseX", true.into()), ("PixelFormat", "BayerRG8".into())] {
        d.set(CAM, n, v.clone()).unwrap();
        assert_eq!(d.get(CAM, n), Ok(v), "{n}");
    }
    d.set(CAM, e, 70.into()).unwrap(); // a whole number is fine for a node with a point
    assert_eq!(d.get(CAM, e), Ok(70.0.into()));
    // not there for this camera: left out
    assert_eq!(d.options(CAM, "PixelFormat"), ["Mono8", "YUV422Packed", "BayerRG8"]);
    assert_eq!(d.options(CAM, "Width"), Vec::<String>::new());
    assert_eq!((d.writable(CAM, "WidthMax"), d.readable(CAM, "WidthMax"), d.writable(CAM, "Width")), (false, true, true));
    assert_eq!((d.has(CAM, "AcquisitionStart"), d.readable(CAM, "AcquisitionStart")), (true, false));
    assert!(!d.has(CAM, "ExposureTime") && !d.writable(CAM, "ExposureTime") && !d.readable(CAM, "ExposureTime"));

    // Pylon's own words, or ours
    assert_eq!(d.set(CAM, "Width", 66.into()), Err("Value must be within the limits.".into()));
    assert_eq!(d.set(CAM, "Width", 33.into()), Err("Value is not on a step.".into()));
    assert_eq!(d.set(CAM, "PixelFormat", "x".into()), Err("cannot convert value, the value is invalid.".into()));
    assert!(d.set(CAM, "Width", 3.5.into()).unwrap_err().contains("wrong kind"));
    assert!(d.get(CAM, "AcquisitionStart").is_err() && d.min(CAM, "ReverseX").is_err() && d.max(CAM, "PixelFormat").is_err());
    assert_eq!(d.get(CAM, "Nope"), Err("Node Nope not found".into()));

    // the connection's own
    let t = Nodes::Transport;
    assert_eq!(d.get(t, "HeartbeatTimeout"), Ok(3000.into()));
    d.set(t, "HeartbeatTimeout", 1000.into()).unwrap();
    assert_eq!((d.get(t, "HeartbeatTimeout"), d.has(CAM, "HeartbeatTimeout")), (Ok(1000.into()), false));
    d.close();
    assert!(!d.is_open() && !d.has(CAM, "Width"));
    d.open().unwrap(); // and again
    d.destroy();
    drop(d);
    assert_eq!(s.live(), 0);
}

#[test]
fn grabs() {
    let s = stub();
    let mut d = s.pylon.create(&Which::Listed(0)).unwrap();
    assert_eq!(d.start_grabbing(), Err("the camera is closed".into()));
    d.open().unwrap();
    d.start_grabbing().unwrap();
    d.start_grabbing().unwrap(); // already
    assert!(d.is_grabbing());
    for n in 1..=25 {
        is_frame(d.retrieve(500), n); // more often than there are buffers
    }
    let next = |d: &mut Box<dyn Device>, n: i32| {
        d.set(CAM, "StubNext", n.into()).unwrap();
        d.retrieve(500)
    };
    is_frame(next(&mut d, 3), 28); // the newest of three
    assert!(matches!(next(&mut d, 0), Ok(Grab::Nothing)));
    is_frame(next(&mut d, 1), 29);
    // the buffers were all full: what is in them is old, the next is taken
    is_frame(next(&mut d, 40), 40);
    let Ok(Grab::Failed(e)) = next(&mut d, -1) else { panic!() };
    assert_eq!(e, "The buffer was incompletely grabbed");
    assert_eq!(next(&mut d, -3).err(), Some("wait failed".into()));
    is_frame(d.retrieve(500), 42);
    // stopped and started with frames still waiting
    d.stop_grabbing().unwrap();
    d.stop_grabbing().unwrap();
    assert!(!d.is_grabbing());
    let before = s.live();
    d.start_grabbing().unwrap();
    assert!(matches!(d.retrieve(500), Ok(Grab::Frame(_))));
    assert_eq!(s.live(), before);
    drop(d); // while it is grabbing
    assert_eq!(s.live(), 0);
}

#[test]
fn cable_pulled() {
    let s = stub();
    let mut d = s.pylon.create(&gige()).unwrap();
    let mut other = s.pylon.create(&Which::Listed(0)).unwrap();
    for d in [&mut d, &mut other] {
        d.open().unwrap();
        d.start_grabbing().unwrap();
    }
    d.set(CAM, "StubNext", (-2).into()).unwrap();
    assert!(matches!(d.retrieve(500), Ok(Grab::Nothing)));
    assert!(d.removed() && !d.is_grabbing());
    assert_eq!(d.retrieve(500).err(), Some("The camera device has been physically removed.".into()));
    assert!(!other.removed() && other.is_grabbing());
    is_frame(other.retrieve(500), 1);
    d.destroy();
    assert_eq!(s.live(), 2); // the other one and its converter
    // plugged in again; a new camera may have the old one's place in memory
    for _ in 0..20 {
        let mut d = s.pylon.create(&gige()).unwrap();
        d.open().unwrap();
        assert!(!d.removed());
    }
    drop(other);
    assert_eq!(s.live(), 0);
}

/// The stand-in's cameras, with time passing 50 times as fast.
struct Fast(Arc<Pylon>, Arc<FastClock>);
#[derive(Default)]
struct FastClock(RealClock);
impl Clock for FastClock {
    fn now(&self) -> f64 {
        self.0.now() * 50.0
    }
    fn sleep(&self, seconds: f64) {
        self.0.sleep(seconds / 50.0);
    }
}
impl Backend for Fast {
    fn unavailable(&self) -> Option<String> {
        None
    }
    fn devices(&self) -> Said<Vec<DeviceInfo>> {
        self.0.devices()
    }
    fn create(&self, which: &Which) -> Said<Box<dyn Device>> {
        self.0.create(which)
    }
    fn video(&self, _: usize) -> Option<Box<dyn Video>> {
        None
    }
    fn holders(&self) -> Vec<String> {
        vec!["Pylon Viewer (process 7)".into()]
    }
    fn clock(&self) -> Arc<dyn Clock> {
        self.1.clone()
    }
    fn log(&self, _: &str) {}
}
fn setting(address: &str) -> Option<CameraSettings> {
    Some(CameraSettings { address: address.into(), exposure_ms: 7.0, gain_db: 3.0, heartbeat_ms: 1500, ..Default::default() })
}
fn wait(what: &str, f: impl Fn() -> bool) {
    assert!(RealClock::default().wait(10.0, &f), "{what}");
}

#[test]
fn on_a_camera_thread() {
    let s = stub();
    let b: Arc<dyn Backend> = Arc::new(Fast(s.pylon.clone(), Arc::default()));
    let one = CameraThread::new(b.clone(), 0, setting("10.0.0.5"));
    let two = CameraThread::new(b.clone(), 0, setting(""));
    one.start();
    two.start();
    for (t, model) in [(&one, "stub-gige"), (&two, "stub-usb")] {
        assert!(t.frame_after(None, 3, 200.0).is_some(), "{:?}", t.last_error());
        assert_eq!((t.backend(), t.info()["model"].as_str()), (Some("pylon"), Some(model)));
        let d = t.describe().unwrap().unwrap();
        assert_eq!((&d["exposure_us"]["value"], &d["gain"]["value"], &d["gain_unit"]), (&7000.0.into(), &3.into(), &"raw".into()));
        assert_eq!((&d["pixel_format"]["value"], &d["heartbeat_ms"], &d["width_max"]), (&"BayerRG8".into(), &1500.into(), &64.into()));
    }
    assert!(one.frame_at_exposure(Some(20.0), 3, 200.0, None).is_some());
    let exposure = |t: &CameraThread| t.describe().unwrap().unwrap()["exposure_us"]["value"].clone();
    assert_eq!((exposure(&one), exposure(&two)), (20000.0.into(), 7000.0.into()));
    // one that needs grabbing stopped
    let gen = one.update_settings(CameraSettings { reverse_x: true, ..one.base_settings() }, false);
    assert!(one.frame_after(Some(gen), 3, 200.0).is_some());

    let pull = |t: &CameraThread| t.call(|c| { c.unwrap().pull(); Ok(()) }).unwrap();
    pull(&one);
    wait("ends", || !one.is_alive());
    assert_eq!(one.last_error().as_deref(), Some("The camera was disconnected"));
    assert!(two.frame_after(None, 1, 200.0).is_some());
    let again = CameraThread::new(b.clone(), 0, setting("10.0.0.5"));
    again.start();
    assert!(again.frame_after(None, 1, 200.0).is_some(), "{:?}", again.last_error());
    again.stop();
    two.stop();
    assert!(!again.is_alive() && !two.is_alive());

    s.busy(true);
    let held = CameraThread::new(b, 0, setting("10.0.0.5"));
    held.start();
    wait("gives up", || !held.is_alive());
    s.busy(false);
    let e = held.last_error().unwrap();
    assert!(e.starts_with("The camera (10.0.0.5) is held by another connection: Pylon Viewer (process 7). Close it") && e.contains("(The device is controlled by another application."), "{e}");
    assert_eq!(s.live(), 0);
}

#[test]
fn library_absent_or_another() {
    assert!(Pylon::load_from(Path::new("/nowhere/PylonC_v11.dll")).is_err());
    // a library that is not Pylon's, or an old one: the first function it lacks
    let other = Pylon::load_from(Path::new("/usr/lib/libz.dylib")).err().unwrap();
    assert_eq!(other, "it has no PylonInitialize; pylon 6.1 or newer is needed");
    // this Mac has none: said so, and a camera with an address is not looked for elsewhere
    if candidates().is_empty() {
        let b = crate::system();
        assert_eq!(b.unavailable().unwrap(), "pylon is not installed (PylonC_v*.dll was not found)");
        assert!(b.devices().is_err() && b.create(&gige()).is_err());
        assert_eq!(crate::list_devices(&*b), Ok(vec![]));
        assert!(crate::probe_address(&*b, "10.0.0.5").unwrap_err().0.contains("not installed"));
        let t = CameraThread::new(b, 0, setting("10.0.0.5"));
        t.start();
        wait("ends", || !t.is_alive());
        let e = t.last_error().unwrap();
        assert!(e.starts_with("The Basler camera driver (pylon) did not load, so the camera at 10.0.0.5 cannot be opened: pylon is not installed"), "{e}");
    }
    let v = |n: &str| version(Path::new(n));
    assert!(v("PylonC_v11.dll") > v("PylonC_v9.dll") && v("PylonC_v7_10.dll") > v("PylonC_v7_2.dll"));
}
