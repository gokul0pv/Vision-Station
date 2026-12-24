//! `CameraThread` used as a window does: from several threads, really at once
//! (the comparison with Python lets one run at a time). Time is 50 times as
//! fast, so that waits of seconds are short.
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::Arc;
use std::time::Instant;
use vs_camera::fake::{FakeBackend, FakeDevice, Family};
use vs_camera::{Backend, CameraSettings, CameraThread, Clock, RealClock};
use vs_cv::Mat;

#[derive(Default)]
struct Fast(RealClock);
impl Clock for Fast {
    fn now(&self) -> f64 {
        self.0.now() * 50.0
    }
    fn sleep(&self, seconds: f64) {
        self.0.sleep(seconds / 50.0);
    }
}
const IP: &str = "10.0.0.5";
/// A camera whose picture says at which exposure (ms) it was taken; two
/// frames are always on their way.
fn camera() -> (FakeDevice, Arc<dyn Backend>) {
    let d = FakeDevice::new(Family::GigeClassic).at(IP);
    d.paint(|s| Mat::full(4, 4, [(s.exposure_us / 1000.0).round() as u8; 3]));
    d.with(|b| b.pipeline_depth = 2);
    let mut b = FakeBackend::new(&[&d]);
    b.clock = Arc::new(Fast::default());
    (d, Arc::new(b))
}
fn at(address: &str) -> Option<CameraSettings> {
    Some(CameraSettings { address: address.into(), ..Default::default() })
}
fn running(b: &Arc<dyn Backend>) -> CameraThread {
    let t = CameraThread::new(b.clone(), 0, at(IP));
    t.start();
    assert!(t.frame_after(None, 1, 100.0).is_some(), "{:?}", t.last_error());
    t
}
#[track_caller]
fn wait(f: impl Fn() -> bool) {
    assert!(RealClock::default().wait(10.0, &f), "it did not happen");
}
fn shade(m: &Mat) -> u8 {
    m.row::<u8>(0)[0]
}
/// Opened and let go of in turn, never two at once, and let go of at the end.
#[track_caller]
fn one_at_a_time(d: &FakeDevice) {
    let mut open = false;
    let log: Vec<String> = d.with(|b| b.log.iter().map(|l| l.0.clone()).collect());
    for l in &log {
        match l.as_str() {
            "open" => {
                assert!(!open, "opened while it was open");
                open = true;
            }
            "close" => open = false,
            _ => {}
        }
    }
    assert!(!open, "still held");
    assert_eq!(d.times("destroy"), d.times("open") + d.times("open refused"));
}

#[test]
fn stopped_while_grabbing() {
    let (d, b) = camera();
    for k in 0..60 {
        let t = running(&b);
        // others are waiting for a frame, an answer, a setting
        let users: Vec<_> = (0..4).map(|n| {
            let t = t.clone();
            std::thread::spawn(move || match n {
                0 => _ = t.frame_after(None, 100_000, 1e6),
                1 => _ = t.describe(),
                2 => _ = t.frame_at_exposure(Some(20.0), 3, 100.0, None),
                _ => (0..50).for_each(|_| drop(t.get_frame())),
            })
        }).collect();
        std::thread::sleep(std::time::Duration::from_micros(k * 20));
        let began = Instant::now();
        t.stop();
        assert!(!t.is_alive() && !t.alive());
        users.into_iter().for_each(|u| u.join().unwrap());
        assert!(began.elapsed().as_secs_f64() < 2.0, "someone was left waiting");
        t.stop(); // again: nothing
        assert!(t.last_error().is_none(), "{:?}", t.last_error());
    }
    assert_eq!(d.times("open"), 60);
    one_at_a_time(&d);
}

#[test]
fn stopped_by_itself_and_while_opening() {
    let (d, b) = camera();
    let t = running(&b);
    let me = t.clone();
    // on the camera's own thread: must not wait for itself
    t.call(move |_| { me.stop(); Ok(()) }).unwrap();
    wait(|| !t.is_alive());
    one_at_a_time(&d);

    // opening takes 100 s, 2 in truth: the stop comes in the middle of it
    d.with(|b| b.open_delay_s = 100.0);
    let t = CameraThread::new(b.clone(), 0, at(IP));
    t.start();
    t.stop_within(500.0);
    assert!(!t.is_alive() && t.backend().is_none() && t.get_frame().is_none());
    assert_eq!((d.times("open"), d.times("start")), (2, 1));
    one_at_a_time(&d);

    // held by another program: does not go on trying
    d.with(|b| (b.open_delay_s, b.fail_opens) = (0.0, u32::MAX));
    let t = CameraThread::new(b, 0, at(IP));
    t.start();
    wait(|| d.times("open refused") > 0);
    t.stop();
    assert!(t.last_error().unwrap().contains("held by another connection"));
    one_at_a_time(&d);
}

#[test]
fn lost_and_found_again() {
    let (d, b) = camera();
    let t = running(&b);
    let waits = { let t = t.clone(); std::thread::spawn(move || t.frame_after(None, 1_000_000, 1e6)) };
    d.with(|b| (b.removed, b.fail_opens, b.open_error) = (true, u32::MAX, "Device is not there".into()));
    wait(|| !t.is_alive());
    assert!(waits.join().unwrap().is_none());
    assert!(t.last_error().unwrap().starts_with("The camera was disconnected"), "{:?}", t.last_error());
    assert!(!t.alive() && t.describe().unwrap().is_none());
    // the last picture stays, but none counts as new
    assert!(t.get_frame().is_some() && t.frame_after(None, 1, 1.0).is_none());

    // the next part, the cable still out
    let t = CameraThread::new(b.clone(), 0, at(IP));
    t.start();
    wait(|| !t.is_alive());
    assert_eq!(t.last_error().unwrap(), "The camera (10.0.0.5) would not open: Device is not there");
    assert!(t.backend().is_none()); // no other camera in its place
    d.with(|b| (b.removed, b.fail_opens) = (false, 0));
    let t = running(&b);
    assert_eq!(shade(&t.frame_at_exposure(Some(33.0), 3, 100.0, None).unwrap()), 33);

    // broken frames and errors of the network do not end it
    d.with(|b| b.fail_every = 1);
    wait(|| t.last_error().is_some_and(|e| e == "frame lost - simulated grab failure"));
    d.with(|b| (b.fail_every, b.grab_error) = (0, Some("bad cable".into())));
    wait(|| t.last_error().is_some_and(|e| e == "grab failed: bad cable"));
    d.with(|b| b.grab_error = None);
    assert!(t.is_alive() && t.frame_after(None, 3, 100.0).is_some());
    t.stop();
    one_at_a_time(&d);
}

#[test]
fn two_handles_on_one_camera() {
    let (d, b) = camera();
    let one = running(&b);
    let two = one.clone();
    // one asks for exposures, the other looks at the camera meanwhile
    let end = Arc::new(AtomicBool::new(false));
    let looks = { let (t, end) = (two.clone(), end.clone()); std::thread::spawn(move || {
        let mut n = 0;
        while !end.load(SeqCst) {
            assert!(t.get_frame().is_some());
            assert!(t.describe().unwrap().is_some());
            assert_eq!(t.info()["model"], "acA5472-5gc");
            n += 1;
        }
        n
    }) };
    for k in 0..150u8 {
        // never a picture at the wrong exposure
        let ms = [5, 30, 120, 10][k as usize % 4];
        let m = one.frame_at_exposure(Some(ms as f64), 3, 100.0, None).expect("a frame");
        assert_eq!(shade(&m), ms);
    }
    let caps = [serde_json::json!({"id": "a", "exposure_ms": 7}), serde_json::json!({"id": "b", "exposure_ms": 70, "gain": 3})];
    let got: Vec<_> = two.grab_sequence(&caps, 3, 100.0).iter().map(|(k, m)| (k.clone(), shade(m))).collect();
    assert_eq!(got, [("a".to_string(), 7), ("b".to_string(), 70)]);
    end.store(true, SeqCst);
    assert!(looks.join().unwrap() > 0);
    let gen = two.update_settings(CameraSettings { exposure_ms: 44.0, ..two.base_settings() }, false);
    assert_eq!(one.base_settings().exposure_ms, 44.0);
    // by the request's number: `frame_at_exposure(None)` counts from now and, as
    // in Python, may still give a frame from before it
    assert_eq!(shade(&one.frame_after(Some(gen), 3, 100.0).unwrap()), 44);
    two.stop();
    assert!(!one.is_alive() && one.describe().unwrap().is_none());
    one_at_a_time(&d);
}

#[test]
fn two_threads_want_one_camera() {
    let (d, b) = camera();
    // the first has it for good: the second says so
    let first = running(&b);
    let second = CameraThread::new(b.clone(), 0, at(" 10.0.0.5 "));
    second.start();
    wait(|| !second.is_alive());
    assert_eq!(second.last_error().unwrap(), "the camera is still being closed by this application");
    assert!(first.is_alive() && first.frame_after(None, 1, 100.0).is_some());
    // the first lets go: the one that waits gets it
    let third = CameraThread::new(b.clone(), 0, at(IP));
    third.start();
    std::thread::sleep(std::time::Duration::from_millis(5));
    assert!(third.backend().is_none());
    first.stop();
    assert!(third.frame_after(None, 1, 100.0).is_some(), "{:?}", third.last_error());
    third.stop();
    one_at_a_time(&d);

    // many at once, each for a moment
    let all: Vec<_> = (0..6).map(|_| {
        let b = b.clone();
        std::thread::spawn(move || (0..10).filter(|_| {
            let t = CameraThread::new(b.clone(), 0, at(IP));
            t.start();
            let got = t.frame_after(None, 1, 5.0).is_some();
            t.stop();
            got
        }).count())
    }).collect();
    assert!(all.into_iter().map(|t| t.join().unwrap()).sum::<usize>() > 0);
    one_at_a_time(&d);
}

/// An ordinary camera with a cable that can be pulled.
struct Webcam {
    plugged: Arc<AtomicBool>,
    clock: Arc<dyn Clock>,
    name: Arc<std::sync::Mutex<Option<&'static str>>>,
}
struct Pictures(Arc<AtomicBool>, Arc<dyn Clock>);
impl vs_camera::Video for Pictures {
    fn read(&mut self) -> Option<Mat> {
        self.1.sleep(0.03);
        self.0.load(SeqCst).then(|| Mat::full(4, 4, [7; 3]))
    }
}
impl Backend for Webcam {
    fn unavailable(&self) -> Option<String> {
        Some("not installed".into())
    }
    fn devices(&self) -> Result<Vec<vs_camera::DeviceInfo>, String> {
        Ok(vec![])
    }
    fn create(&self, _: &vs_camera::Which) -> Result<Box<dyn vs_camera::Device>, String> {
        Err("no Basler camera".into())
    }
    fn video(&self, _: usize) -> Option<Box<dyn vs_camera::Video>> {
        self.plugged.load(SeqCst).then(|| Box::new(Pictures(self.plugged.clone(), self.clock.clone())) as _)
    }
    fn video_name(&self, _: usize) -> Option<String> {
        self.name.lock().unwrap().map(String::from)
    }
    fn clock(&self) -> Arc<dyn Clock> {
        self.clock.clone()
    }
}
/// Windows numbers its cameras anew when one is gone: the next one must not be
/// looked at instead.
#[test]
fn another_webcam_does_not_take_the_place_of_one_unplugged() {
    let (plugged, name) = (Arc::new(AtomicBool::new(true)), Arc::new(std::sync::Mutex::new(Some("usb#one"))));
    let b: Arc<dyn Backend> = Arc::new(Webcam { plugged: plugged.clone(), clock: Arc::new(Fast::default()), name: name.clone() });
    let open = |index| {
        let t = CameraThread::new(b.clone(), index, None);
        t.start();
        t
    };
    let t = open(0);
    assert!(t.frame_after(None, 1, 100.0).is_some());
    plugged.store(false, SeqCst);
    wait(|| !t.is_alive());
    // the other camera has its number now
    *name.lock().unwrap() = Some("usb#two");
    plugged.store(true, SeqCst);
    let t = open(0);
    wait(|| !t.is_alive());
    assert!(t.get_frame().is_none() && t.last_error().unwrap().starts_with("Camera 0 is another camera now"), "{:?}", t.last_error());
    // under a number of its own it is welcome, and so is the first one again
    for (index, who) in [(1, Some("usb#two")), (0, Some("usb#one")), (0, None)] {
        *name.lock().unwrap() = who;
        let t = open(index);
        assert!(t.frame_after(None, 1, 100.0).is_some(), "{who:?}: {:?}", t.last_error());
        t.stop();
    }
}
/// Python goes on asking a webcam that is gone for ever, "alive", so that the
/// station never opens it again (repaired here, 24 December 2026).
#[test]
fn a_webcam_unplugged_ends_and_is_found_again() {
    let plugged = Arc::new(AtomicBool::new(true));
    let b: Arc<dyn Backend> = Arc::new(Webcam { plugged: plugged.clone(), clock: Arc::new(Fast::default()), name: Arc::default() });
    let open = || {
        let t = CameraThread::new(b.clone(), 0, None);
        t.start();
        t
    };
    let t = open();
    assert!(t.frame_after(None, 1, 100.0).is_some());
    // a second without pictures is no reason to give up
    plugged.store(false, SeqCst);
    b.clock().sleep(1.0);
    plugged.store(true, SeqCst);
    assert!(t.frame_after(None, 3, 100.0).is_some() && t.is_alive());

    plugged.store(false, SeqCst);
    wait(|| !t.is_alive());
    assert!(t.last_error().unwrap().starts_with("The camera was disconnected"), "{:?}", t.last_error());
    assert!(!t.alive() && t.frame_after(None, 1, 1.0).is_none());
    // the next part, the cable still out, then in again
    let t = open();
    wait(|| !t.is_alive());
    assert!(t.last_error().unwrap().starts_with("No camera at index 0"));
    plugged.store(true, SeqCst);
    let t = open();
    assert!(t.frame_after(None, 1, 100.0).is_some());
    t.stop();
    assert!(t.last_error().is_none());
}
