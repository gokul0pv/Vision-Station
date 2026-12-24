//! With real threads and real time: the retry, the reader's thread, callbacks
//! that call back, a real (pseudo) port, the log file, the end of the light.
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use vs_light::fake::{controller, light_opener, reader_opener, SharedBarcodes};
use vs_light::light::{log_to, Env};
use vs_light::reader::Outside;
use vs_light::*;

fn until(what: &str, f: impl Fn() -> bool) {
    let end = Instant::now() + Duration::from_secs(5);
    while !f() {
        assert!(Instant::now() < end, "{what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}
fn cfg(v: Value) -> vs_core::py::Dict {
    v.as_object().unwrap().clone()
}

#[test]
fn an_off_lost_is_sent_again_and_dropping_hands_back() {
    let (dev, clock) = (controller(1, 9), FakeClock::new(1.0));
    let l = Light::with(Env { opener: light_opener("COM7", &dev), clock: clock.clone(), log: Arc::new(|_| {}) });
    l.configure(&cfg(json!({"enabled": true, "port": "COM7", "always_on": false, "set_brightness": true, "brightness": [80]})));
    assert!(l.hold("run") && l.level_now() == Some(80));
    dev.lock().unwrap().dead = true;
    l.release("run");
    assert!(l.error().starts_with("no answer") && dev.lock().unwrap().channels[&1].0);
    dev.lock().unwrap().dead = false;
    clock.sleep(3.3);
    assert_eq!((l.is_on(), l.error().as_str()), (Some(false), ""));
    assert_eq!(dev.lock().unwrap().channels[&1], (false, 80));
    drop(l);
    assert_eq!(dev.lock().unwrap().channels[&1], (false, 9));
}
#[test]
fn a_callback_may_use_the_light_and_the_last_told_is_the_last_that_happened() {
    let dev = controller(2, 9);
    let l = Light::with(Env { opener: light_opener("COM7", &dev), log: Arc::new(|_| {}), ..Default::default() });
    l.configure(&cfg(json!({"enabled": true, "port": "COM7", "always_on": false, "channels": 2})));
    let last = Arc::new(Mutex::new(None));
    let (me, to, told) = (Arc::downgrade(&l), last.clone(), AtomicUsize::new(0));
    l.listen(move |e| {
        if let (LightEvent::Changed { on, .. }, Some(l)) = (e, me.upgrade()) {
            // each makes two more events: not for ever
            if told.fetch_add(1, Ordering::Relaxed) < 100 {
                l.hold("x");
                l.release("x");
            }
            let _ = (l.connected(), l.cfg());
            *to.lock().unwrap() = *on;
            if l.sent_level() == Some(1) {
                std::panic::resume_unwind(Box::new("a broken window"));
            }
        }
    });
    std::thread::scope(|s| {
        for k in 0..4 {
            let l = &l;
            s.spawn(move || (0..200).for_each(|n| {
                l.hold(&format!("t{k}"));
                l.send_level(n % 5);
                l.release(&format!("t{k}"));
            }));
        }
    });
    until("told last", || *last.lock().unwrap() == l.is_on());
    assert_eq!(l.is_on(), Some(false));
}
#[test]
fn the_real_clock_calls_later_unless_cancelled() {
    let n = Arc::new(Mutex::new(0));
    let add = |k: i32| { let n = n.clone(); Box::new(move || *n.lock().unwrap() += k) };
    RealClock.after(0.03, add(1));
    RealClock.after(0.03, add(10)).set();
    until("called", || *n.lock().unwrap() == 1);
    std::thread::sleep(Duration::from_millis(60));
    assert_eq!(*n.lock().unwrap(), 1);
}
#[test]
fn the_reader_on_its_own_thread() {
    let dev = SharedBarcodes::default();
    let told = Arc::new(Mutex::new(vec![]));
    let t = told.clone();
    let out = Outside { opener: reader_opener(&["COM1", "COM5"], ("COM5", 9600, "E"), &dev, Arc::new(RealClock)), ports: Arc::new(|| vec!["COM1".into(), "COM5".into(), "COM7".into()]), clock: Arc::new(RealClock) };
    let sc = AutoScanner::new(Arc::new(move |e| t.lock().unwrap().push(e)), out);
    sc.start(&cfg(json!({"mode": "auto", "auto_read_ms": 200, "auto_gap_ms": 50})), Arc::new(|| vec!["COM7".into()]));
    until("found", || sc.port().as_deref() == Some("COM5"));
    dev.lock().unwrap().board = Some("FIC1".into());
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(dev.lock().unwrap().lons, 1, "triggered while not armed");
    sc.arm(true);
    let has = |e: ScanEvent| told.lock().unwrap().contains(&e);
    until("read", || has(ScanEvent::Code("FIC1".into())));
    sc.hold("FIC1", true);
    until("held", || has(ScanEvent::Held("FIC1".into())));
    let (n, start) = (told.lock().unwrap().len(), Instant::now());
    sc.stop();
    assert!(start.elapsed() < Duration::from_secs(1) && told.lock().unwrap().len() == n);
    assert_eq!((sc.held_code().as_deref(), sc.port(), sc.describe().as_str()), (Some("FIC1"), None, ""));
}
#[test]
fn a_hand_scanner_that_ends_with_nothing() {
    let dev = SharedBarcodes::default();
    let told = Arc::new(Mutex::new(vec![]));
    let t = told.clone();
    let out = Outside { opener: reader_opener(&["COM1"], ("COM1", 9600, "N"), &dev, Arc::new(RealClock)), ..Default::default() };
    let sc = SerialScanner::new(Arc::new(move |e| t.lock().unwrap().push(e)), out);
    assert!(sc.open("COM1", 9600, "N"));
    dev.lock().unwrap().send(b"A1\r\nB2");
    until("both", || *told.lock().unwrap() == ["A1", "B2"].map(|c| ScanEvent::Code(c.into())));
    sc.close();
    assert!(!sc.open("COM2", 9600, "N") && sc.port().is_none());
}
#[test]
fn the_log_is_kept_small() {
    let dir = std::env::temp_dir().join(format!("vs-light-{}", std::process::id()));
    let f = dir.join("logs/light.log");
    log_to(&f, "on");
    let line = std::fs::read_to_string(&f).unwrap();
    assert!(line.len() == 19 + 2 + 3 && line.ends_with("  on\n"), "{line:?}");
    std::fs::write(&f, vec![b'x'; 1_000_001]).unwrap();
    log_to(&f, "new");
    assert_eq!(std::fs::metadata(dir.join("logs/light.log.1")).unwrap().len(), 1_000_001);
    assert!(std::fs::read_to_string(&f).unwrap().ends_with("  new\n"));
    std::fs::remove_dir_all(dir).unwrap();
}
/// The two ends of a pseudo terminal stand in for a cable; it has no speed.
#[cfg(unix)]
#[test]
fn a_real_port_waits_as_pyserial_does() {
    use serialport::SerialPort;
    use std::io::{Read, Write};
    let (mut far, near) = serialport::TTYPort::pair().unwrap();
    let how = PortSettings { name: near.name().unwrap(), baud: 0, parity: "N".into(), read_s: 0.15, write_s: 0.5 };
    let mut p = open_serial(&how).unwrap();
    drop(near);
    let start = Instant::now();
    assert_eq!(p.read(8).unwrap(), b"");
    assert!(start.elapsed() >= Duration::from_millis(145), "returned early");
    let t = std::thread::spawn(move || {
        far.write_all(b"$41").unwrap();
        std::thread::sleep(Duration::from_millis(40));
        far.write_all(b"00915").unwrap();
        far.set_timeout(Duration::from_secs(1)).unwrap();
        let mut b = [0; 4];
        far.read_exact(&mut b).unwrap();
        b
    });
    assert_eq!(p.read(8).unwrap(), b"$4100915", "the pieces of an answer are put together");
    p.write(b"LON\r").unwrap();
    assert_eq!(&t.join().unwrap(), b"LON\r");
}
#[test]
fn bad_settings_open_nothing() {
    for (baud, parity) in [(9600, "x"), (-1, "N")] {
        assert!(open_serial(&PortSettings { name: "/dev/none".into(), baud, parity: parity.into(), read_s: 0.1, write_s: 0.1 }).is_err());
    }
    let _ = list_ports();
}
