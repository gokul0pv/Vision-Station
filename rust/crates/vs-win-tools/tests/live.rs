//! Live Camera against the Python window, step by step.
use serde_json::{json, Value};
use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use vs_camera::fake::{FakeBackend, FakeDevice};
use vs_camera::{CameraSettings, CameraThread};
use vs_canvas::Canvas;
use vs_cv::Mat;
use vs_station::source::Camera;
use vs_ui::testing as t;
use vs_win_tools::live::{brightness, focus_score, Live, OVERLAYS};

mod common;
use common::*;

/// A camera with one picture; "opencv" has no thread of the program's.
struct Cam {
    thread: Option<Arc<CameraThread>>,
    s: Mutex<Of>,
}
#[derive(Default)]
struct Of {
    settings: CameraSettings,
    frame: Option<Mat>,
    error: String,
    gone: bool,
    stopped: bool,
}
impl Camera for Cam {
    fn backend(&self) -> Option<String> {
        self.thread.as_ref().map_or(Some("opencv".into()), |t| t.backend().map(String::from))
    }
    fn is_alive(&self) -> bool {
        !self.s.lock().unwrap().gone
    }
    fn last_error(&self) -> String {
        self.s.lock().unwrap().error.clone()
    }
    fn model(&self) -> String {
        self.thread.as_ref().map_or(String::new(), Camera::model)
    }
    /// Each picture once: between two steps the recording's clock stood still.
    fn get_frame(&self) -> Option<Mat> {
        self.s.lock().unwrap().frame.take()
    }
    fn frame_after(&self, _: usize, _: f64) -> Option<Mat> {
        None
    }
    fn frame_at_exposure(&self, _: Option<f64>, _: usize, _: f64, _: Option<f64>) -> Option<Mat> {
        None
    }
    fn settings(&self) -> CameraSettings {
        self.s.lock().unwrap().settings.clone()
    }
    fn update_settings(&self, s: &CameraSettings) {
        self.s.lock().unwrap().settings = s.clone();
    }
    fn thread(&self) -> Option<Arc<CameraThread>> {
        self.thread.clone()
    }
    fn stop(&self) {
        self.s.lock().unwrap().stopped = true;
        if let Some(t) = &self.thread {
            t.stop();
        }
    }
}

/// The rate is each program's own.
fn rateless(s: &str) -> String {
    match s.find(" frames/s") {
        Some(i) => format!("0.0{}", &s[i..]),
        None => s.into(),
    }
}
fn sorted(mut v: Vec<[f64; 4]>) -> Vec<[f64; 4]> {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v
}

fn session(s: &Value, dir: &Path, out: &mut Vec<String>) -> usize {
    let family = st(&s["family"]).to_string();
    let own = CameraSettings { exposure_ms: num(&s["settings"][0]), gain_db: num(&s["settings"][1]), auto_exposure: s["settings"][2] == true, ..Default::default() };
    let opened: Arc<Mutex<Vec<Arc<Cam>>>> = Arc::default();
    let to = opened.clone();
    let b = Bench::new(json!({}), None, |setup| {
        setup.start_camera = Arc::new(move |_, _| {
            let thread = (family != "opencv").then(|| {
                let dev: FakeDevice = camera(&family);
                let t = Arc::new(CameraThread::new(FakeBackend::with(&[&dev]), 0, None));
                t.start();
                t
            });
            let new = Arc::new(Cam { thread, s: Mutex::new(Of { settings: own.clone(), ..Default::default() }) });
            to.lock().unwrap().push(new.clone());
            new
        });
    });
    let lit = s["light"] == true;
    if lit {
        light_on(&b, &s["own"]);
    }
    let canvas = Rc::new(RefCell::new(Canvas::new()));
    canvas.borrow_mut().resize(800.0, 600.0);
    let c = canvas.clone();
    let live = Live::new(b.c.clone(), Box::new(move |f| f(&mut c.borrow_mut())), num(&s["index"]) as usize);
    let cam = || opened.lock().unwrap().last().cloned().unwrap();
    // open, and nothing looked at yet: no timer runs in here
    let opens = |n: usize| (0..800).any(|_| {
        std::thread::sleep(std::time::Duration::from_millis(5));
        opened.lock().unwrap().len() >= n
    });
    assert!(opens(1), "the camera opens");
    let mut n = 0;
    let mut frame: Option<Mat> = None;
    for (i, step) in list(&s["steps"]).iter().enumerate() {
        let (v, on) = (step["v"].as_f64().unwrap_or(0.0), step["on"] == true);
        let mut bad = vec![];
        let op = st(&step["op"]);
        match op {
            "open" => {}
            "frame" => {
                assert!(t::until(8.0, || live.settled() && !opened.lock().unwrap().is_empty()), "the camera opens");
                let m = read(&dir.join(st(&step["picture"])));
                {
                    let c = cam();
                    let s = &mut *c.s.lock().unwrap();
                    (s.frame, s.error) = (Some(m.clone()), st(&step["error"]).into());
                }
                if !live.view().paused {
                    frame = Some(m);
                    let want = st(&step["state"]["status"]);
                    t::until(4.0, || cam().s.lock().unwrap().frame.is_none() && rateless(&live.view().status) == want);
                } else {
                    t::wait(200);
                    cam().s.lock().unwrap().frame = None;
                }
            }
            "exposure" => live.set_exposure(v),
            "slide_exposure" => live.slide_exposure(v as i64),
            "gain" => live.set_gain(v),
            "slide_gain" => live.slide_gain(v as i64),
            "auto" => live.set_auto(on),
            "overlay" => live.set_overlay(step["i"].as_u64().unwrap() as usize),
            "pause" => live.set_paused(on),
            "level" => {
                live.set_level(v as i64);
                t::wait(150);
                assert!(t::until(5.0, || live.settled()));
            }
            // switched while the level still waits: the lamp gets the new one all the same
            "level_switch" => {
                live.set_level(v as i64);
                live.switch_light(on);
                std::thread::sleep(std::time::Duration::from_millis(60)); // the lamp has answered before the level's 120 ms are over
                t::wait(150);
                assert!(t::until(5.0, || live.settled()));
            }
            "switch" => {
                live.switch_light(on);
                assert!(t::until(5.0, || live.settled()));
            }
            "save" => {
                let file = b.root.join(st(&step["file"]));
                live.save(&file);
                assert!(t::until(5.0, || live.settled()));
                differ(&json!(file.is_file().then(|| sum_of(&read(&file)))), &step["saved"], "saved", &mut bad);
            }
            "index" => {
                let had = opened.lock().unwrap().len();
                live.set_index(v as usize);
                assert!(opens(had + 1), "the next camera opens");
                frame = None;
            }
            "settings" => {}
            "gone" => {
                let c = cam();
                {
                    let s = &mut *c.s.lock().unwrap();
                    (s.gone, s.error) = (true, st(&step["error"]).into());
                }
                t::wait(200);
            }
            other => panic!("{other}?"),
        }
        let view = live.view();
        let shape: Vec<_> = canvas.borrow().shapes().cloned().collect();
        let (mut lines, mut ring) = (vec![], vec![]);
        for g in shape {
            match g {
                vs_canvas::region::Shape::Line(a, b) => lines.push([a.x, a.y, b.x, b.y]),
                vs_canvas::region::Shape::Ellipse(r) => ring.push([r.x, r.y, r.w, r.h]),
                _ => {}
            }
        }
        let runs = opened.lock().unwrap().last().map(|c| c.settings()).map(|s| json!([s.exposure_ms, s.gain_db, s.auto_exposure]));
        let kept = |k: &str| b.c.settings().get(&format!("camera{}/{k}", view.index));
        let status = rateless(&view.status).replace(&b.root.display().to_string(), "#");
        let mine = json!({
            "index": view.index, "name": view.name, "rate": if view.rate.is_empty() { "" } else { "\u{25cf}  0.0 fps" }, "status": status,
            "exposure": view.exposure, "exposure_min": view.exposure_min, "exposure_max": view.exposure_max, "exposure_slider": view.exposure_slider, "exposure_tip": view.exposure_tip,
            "can_expose": [view.can_expose, view.can_expose], "gain": view.gain, "gain_min": view.gain_min, "gain_max": view.gain_max, "gain_decimals": view.gain_decimals,
            "gain_slider": view.gain_slider, "gain_label": view.gain_label, "can_set": vec![view.can_set; 3], "auto": view.auto, "overlay": view.overlay, "paused": view.paused,
            "light": vec![view.light; 3], "lit": lit.then_some(view.lit), "light_state": view.light_state, "light_note": view.light_note, "level": lit.then_some(view.level),
            "lines": sorted(lines), "ring": ring, "placeholder": canvas.borrow().placeholder, "picture": frame.as_ref().map(sum_of), "runs": runs,
            "kept": kept("gain").map(|g| json!([kept("exposure_ms"), g, kept("auto_exposure")])),
        });
        differ(&mine, &step["state"], "state", &mut bad);
        n += count(step);
        out.extend(bad.into_iter().map(|d| format!("{} step {i} {op}: {d}", s["family"])));
    }
    drop(live);
    let all = opened.lock().unwrap().clone();
    assert!(t::until(8.0, || all.iter().all(|c| c.s.lock().unwrap().stopped)), "every camera is let go");
    n
}

#[test]
fn same_as_python() {
    t::no_screen();
    let (mut n, mut bad, all) = (0, vec![], recorded("live"));
    let (numbers, sessions): (Vec<_>, Vec<_>) = all.iter().flat_map(|(dir, all)| all.iter().map(move |r| (dir, r))).partition(|r| r.1["kind"] == "numbers");
    for (dir, c) in &numbers {
        let m = read(&dir.join(st(&c["picture"])));
        let (mean, burnt) = brightness(&m);
        // numpy adds in single precision: the seventh digit
        for (k, mine, python) in [("sharpness", focus_score(&m), num(&c["focus"])), ("mean", mean, num(&c["brightness"][0])), ("burnt", burnt, num(&c["brightness"][1]))] {
            n += 1;
            if (mine - python).abs() > 1e-6 * python.abs().max(1.0) {
                bad.push(format!("{} {k}: rust {mine} python {python}", c["picture"]));
            }
        }
    }
    assert_eq!(OVERLAYS.len(), 4);
    for (dir, s) in &sessions {
        n += session(s, dir, &mut bad);
    }
    report("live camera", sessions.len(), sessions.iter().map(|(_, s)| list(&s["steps"]).len()).sum(), n, &bad);
}
