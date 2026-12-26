//! The whole program without a screen: a made project, a fake camera and a
//! fake light; start behind the splash, two runs, every window opened through
//! `vs_shell::windows()` with a picture of each (.check/app), closed, and
//! everything handed back.
use serde_json::json;
use slint::platform::Key;
use slint::{ComponentHandle, Global, Model, Window};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use vs_app::{parse, App, Begun, Mode};
use vs_camera::fake::{FakeBackend, FakeDevice, Family};
use vs_camera::{CameraSettings, CameraThread};
use vs_cv::{ops, Mat};
use vs_engine::training::State;
use vs_light::fake::{controller, light_opener, SharedController};
use vs_light::{Env, Light, RealClock};
use vs_station::recipe::Shape;
use vs_station::source::Camera;
use vs_station::{Controller, Said, Settings, Setup};
use vs_win_tools::train::Session;
use vs_ui::{testing as t, theme, window as win};

const OUT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.check/app");
/// The light's own level, set by a person before the program came.
const OWN: i64 = 90;

/// A board drawn: a grid of pads, writing, and two round parts.
fn board(parts: usize) -> Mat {
    let mut m = Mat::zeros::<u8>(480, 640, 3);
    ops::rectangle(&mut m, [0, 0], [639, 479], [70.0, 95.0, 45.0], -1, 8).unwrap();
    for x in 0..12 {
        for y in 0..3 {
            ops::rectangle(&mut m, [40 + x * 48, 360 + y * 36], [62 + x * 48, 376 + y * 36], [170.0, 190.0, 200.0], -1, 8).unwrap();
        }
    }
    ops::put_text(&mut m, "PANEL 7", [230, 60], 1.0, [235.0, 235.0, 235.0], 2).unwrap();
    for i in 0..2 {
        let x = 200 + 240 * i as i32;
        ops::rectangle(&mut m, [x - 60, 140], [x + 60, 260], [40.0, 60.0, 25.0], -1, 8).unwrap();
        if i < parts {
            ops::circle(&mut m, [x, 200], 42, [60.0, 200.0, 240.0], -1, 8).unwrap();
            ops::circle(&mut m, [x, 200], 18, [30.0, 40.0, 200.0], -1, 8).unwrap();
        }
    }
    m
}

/// A training that a test plays: this PC (no graphics card) cannot teach.
struct Played(Rc<Cell<bool>>);
impl Session for Played {
    fn state(&self) -> State {
        State {
            stage: "capture", progress: 0.25, message: "Taking pictures".into(), detail: String::new(), eta: None, done: false, ok: false,
            cancelled: false, error: None, result: None, can_cancel: true, epoch: 0, epochs: 0, waiting: false, round: 1, taken: 4, earlier: 0, last_picture: None,
        }
    }
    fn rounds(&self) -> bool { false }
    fn take_round(&self) -> bool { true }
    fn finish_capture(&self, _: Option<bool>) -> bool { true }
    fn cancel(&self) -> bool { self.0.replace(true) }
    fn finish(self: Box<Self>) -> &'static str { "cancelled" }
}

/// This PC as the program finds it, but for its camera, light and scanner.
struct Pc {
    root: PathBuf,
    settings: Arc<Settings>,
    camera: FakeDevice,
    light: SharedController,
    threads: Arc<Mutex<Vec<Arc<CameraThread>>>>,
}
impl Pc {
    fn setup(&self) -> Setup {
        let mut s = Setup::new(&self.root, self.settings.clone());
        s.light = Light::with(Env { opener: light_opener("COM7", &self.light), clock: Arc::new(RealClock), log: Arc::new(|_| {}) });
        s.scanner = vs_light::reader::Outside { opener: Arc::new(|_| Err("no port".into())), ports: Arc::new(Vec::new), clock: Arc::new(RealClock) };
        let (all, backend, kept) = (self.threads.clone(), FakeBackend::with(&[&self.camera]), self.settings.clone());
        s.start_camera = Arc::new(move |i, set| {
            let c = Arc::new(CameraThread::new(backend.clone(), i as usize, set.cloned().or_else(|| kept.camera(i))));
            c.start();
            all.lock().unwrap().push(c.clone());
            Arc::new(c) as Arc<dyn Camera>
        });
        s
    }
}
fn shot(w: &Window, name: &str) {
    t::wait(60);
    let p = t::picture(w);
    let mut seen: Vec<_> = p.as_slice().iter().map(|c| (c.r, c.g, c.b)).collect();
    seen.sort_unstable();
    seen.dedup();
    assert!(seen.len() > 12, "{name} is empty: {} colours", seen.len());
    t::save(w, format!("{OUT}/{name}.png"));
}
fn dialog_shot(w: u32, h: u32, name: &str) {
    let d = t::dialog(w, h);
    shot(&d, name);
}
fn yes(c: &Controller, what: impl Fn(&Said) -> vs_station::Asked<Option<String>>) -> String {
    let got = what(&Said::nothing()).unwrap_or_else(|a| panic!("asked: {}", a.text));
    got.unwrap_or_else(|| panic!("not made; status {:?}", c.view().banner))
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let (p, q) = (e.path(), to.join(e.file_name()));
        if p.is_dir() { copy(&p, &q) } else { std::fs::copy(p, q).map(|_| ()).unwrap() }
    }
}
/// The project a person would make: one job from a file, one from the camera.
fn make_project(pc: &Pc, folder: &Path) {
    let c = Controller::new(pc.setup()).unwrap();
    let said: Arc<Mutex<Vec<String>>> = Arc::default();
    let to = said.clone();
    c.listen(move |e| if let vs_station::Event::Message { text, .. } = e {
        to.lock().unwrap().push(text);
    });
    let good = folder.join("good.png");
    let first = c.first_picture_file("New application", &good).expect("the picture");
    yes(&c, |s| c.new_application("Start test", &first, s));
    let second = c.first_picture_file("Add job", &good).unwrap();
    yes(&c, |s| c.add_job("Camera side", &second, s));
    let jobs: Vec<String> = c.view().jobs.iter().map(|j| j.pid.clone()).collect();
    assert_eq!(jobs.len(), 2, "{jobs:?}");
    for pid in &jobs {
        for x in [140.0, 380.0] {
            c.add_tool(pid, "presence", Some(&Shape::Rect { roi: [x, 140.0, 120.0, 120.0], angle: 0.0 })).expect("a check");
        }
    }
    assert!(c.set_source(&jobs[0], &json!({"mode": "files", "paths": [good.to_string_lossy()]}), true));
    assert!(c.set_source(&jobs[1], &json!({"mode": "camera", "camera": 0}), true));
    assert!(c.save_all());
    c.end();
    assert_eq!(*said.lock().unwrap(), Vec::<String>::new());
}
fn quiet(app: &App) {
    let mut n = 0;
    let came = t::until(60.0, || {
        let v = app.c.view();
        n = if v.running || v.warming || vs_win_main::waiting() > 0 { 0 } else { n + 1 };
        n > 10
    });
    assert!(came, "the station did not come to rest: {:?}", app.c.view().banner);
}
/// run, verdict of every row of every results.db under the projects
fn rows(root: &Path) -> Vec<(String, String)> {
    let (mut left, mut out) = (vec![root.to_path_buf()], vec![]);
    while let Some(d) = left.pop() {
        for p in std::fs::read_dir(d).unwrap().flatten().map(|e| e.path()) {
            if p.is_dir() {
                left.push(p);
            } else if p.file_name().is_some_and(|n| n == "results.db") {
                let db = rusqlite::Connection::open_with_flags(&p, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
                let mut q = db.prepare("SELECT project, verdict FROM runs ORDER BY id").unwrap();
                out.extend(q.query_map([], |r| Ok((r.get(0)?, r.get(1)?))).unwrap().map(Result::unwrap));
            }
        }
    }
    out.sort();
    out
}

#[test]
fn start() {
    options();
    let home = std::env::temp_dir().join(format!("vs-app-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(home.join("projects")).unwrap();
    std::fs::create_dir_all(OUT).unwrap();
    let home = home.canonicalize().unwrap();
    #[cfg(unix)]
    for d in ["models", "runtime"] {
        std::os::unix::fs::symlink(Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(d).canonicalize().unwrap(), home.join(d)).unwrap();
    }
    std::env::set_var("VS_HOME", &home);
    std::env::remove_var("VS_DEVICE");
    t::no_screen();
    theme::apply("light");

    let folder = home.join("pictures");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("good.png"), ops::imencode(".png", &board(2), &[]).unwrap()).unwrap();
    let settings = Arc::new(Settings::in_memory());
    settings.save_camera(0, &CameraSettings { address: "10.0.0.5".into(), ..Default::default() });
    let lamp = json!({"enabled": true, "port": "COM7", "channels": 1, "set_brightness": true, "brightness": [180, 255, 255, 255]});
    settings.save_light(lamp.as_object().unwrap());
    let pc = Pc { root: home.join("projects"), settings, camera: FakeDevice::new(Family::GigeClassic).at("10.0.0.5"), light: controller(1, OWN), threads: Arc::default() };
    pc.camera.show(&board(2));
    make_project(&pc, &folder);
    assert_eq!(level(&pc), OWN, "the light handed back after the project was made");
    assert!(rows(&pc.root).is_empty(), "nothing inspected yet");
    pc.threads.lock().unwrap().clear();
    if let Some(to) = std::env::var_os("VS_KEEP") {      // the made project, for a real start by hand
        copy(&pc.root, Path::new(&to));
    }

    splash();
    vs_app::crash::start();
    cannot_start(&home);
    let log = std::fs::read_to_string(home.join("logs/crash.log")).unwrap();
    assert!(log.contains("\nnot started: ") && log.contains("a file"), "{log}");
    started(&pc);
    ended(&pc);
    session_ended(&pc, &home.join("saved"));
    let _ = std::fs::remove_dir_all(&home);
}
fn level(pc: &Pc) -> i64 {
    pc.light.lock().unwrap().channels[&1].1
}

fn options() {
    let p = |a: &[&str]| parse(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    assert_eq!(p(&[]), Ok((Mode::Station, None)));
    assert_eq!(p(&["/x y"]), Ok((Mode::Station, Some("/x y".into()))));
    assert_eq!(p(&["--check"]), Ok((Mode::Check, None)));
    assert_eq!(p(&["--help"]).unwrap().0, Mode::Help);
    assert_eq!(p(&["--version"]).unwrap().0, Mode::Version);
    for bad in [&["--classic"][..], &["--what"], &["/x", "/y"], &["--glass"]] {
        assert!(p(bad).is_err(), "{bad:?}");
    }
}

/// Three steps; what is filled never goes back.
fn splash() {
    let s = vs_app::ui::Splash::new().unwrap();
    t::show(&s, 652, 210, 1.0);
    let mut pictures = vec![];
    for (i, note, done) in [(0, None, 0.04), (1, Some("Wait for it."), 1.0 / 3.0 + 0.04), (0, None, 1.0 / 3.0 + 0.04), (2, None, 2.0 / 3.0 + 0.04)] {
        vs_app::splash_at(&s, i, note);
        assert_eq!(s.get_current(), i);
        assert!((s.get_done() - done).abs() < 1e-5, "step {i}: {} filled", s.get_done());
        shot(s.window(), &format!("splash-{}", pictures.len()));
        pictures.push(t::picture(s.window()).as_bytes().to_vec());
    }
    assert_eq!(s.get_note(), "Wait for it.", "kept until there is another");
    assert!(pictures[0] != pictures[1] && pictures[1] != pictures[3]);
    s.hide().unwrap();
}

/// The jobs cannot be opened: said in a dialog, and nothing is left open.
fn cannot_start(home: &Path) {
    let file = home.join("a file");
    std::fs::write(&file, "x").unwrap();
    let b = Begun::begin(move || Setup::new(&file, Arc::new(Settings::in_memory()))).unwrap();
    assert!(t::until(20.0, || win::modals() > 0), "it says why");
    let why = b.failed.borrow().clone().expect("why");
    assert!(b.app.borrow().is_none() && !why.is_empty(), "{why}");
    dialog_shot(460, 220, "not-started");
    t::key(&t::dialog(460, 220), Key::Escape);
    t::wait(50);
    assert_eq!(win::modals(), 0);
    b.end();
}

fn started(pc: &Pc) {
    let (root, before) = (pc.root.clone(), pc.settings.get("main_window"));
    assert!(before.is_none());
    let setup = pc.setup();
    let b = Begun::begin(move || {
        vs_app::apply_device();
        setup
    }).unwrap();
    assert!(!b.is_open(), "the splash first");
    assert!(t::until(60.0, || b.is_open()), "not open: {:?}", b.failed.borrow());
    let app = b.app.borrow().clone().unwrap();
    assert!(["CPU", "GPU"].contains(&std::env::var("VS_DEVICE").unwrap().as_str()), "chosen before the first network");
    assert!(app.main.window().window().is_visible());
    assert!(!app.c.view().warming, "open means ready");
    let main = app.main.window();
    t::show(&main, 1400, 880, 1.0);
    quiet(&app);
    assert!(t::until(20.0, || app.c.cameras().users(0) == 1), "the camera opens in the background");
    let jobs = app.c.view().jobs.clone();
    assert_eq!(app.c.view().app_name, "Start test");
    assert_eq!(jobs.iter().map(|j| j.name.as_str()).collect::<Vec<_>>(), ["Job 1", "Camera side"]);
    shot(main.window(), "main-ready");

    // two boards: a good one, one with a part missing under the camera
    let run = |n: u64| {
        t::key(main.window(), Key::F5);
        assert!(t::until(60.0, || {
            let v = app.c.view();
            !v.running && v.counts.accept + v.counts.reject >= n
        }), "run: {:?}", app.c.view().banner);
        quiet(&app);
    };
    run(1);
    assert_eq!(app.c.view().banner.word, "ACCEPT", "{:?}", app.c.view().failed);
    // its teach picture was a file without a level: the first run found it one
    let found = app.c.job(&jobs[1].pid).unwrap().spec["light_level"].as_i64().expect("a level of its own");
    assert_eq!(level(pc), found, "the light at the job's level while it works");
    assert_ne!(found, OWN);
    shot(main.window(), "main-accept");
    pc.camera.show(&board(1));
    std::thread::sleep(Duration::from_millis(200));
    run(2);
    let v = app.c.view();
    assert_eq!(v.banner.word, "REJECT");
    assert_eq!(v.jobs.iter().map(|j| j.result).collect::<Vec<_>>(), ["Accept", "Reject"]);
    shot(main.window(), "main-reject");

    windows(&app, &jobs[1].pid);

    // the end, as its X does it
    assert!(main.window().is_visible());
    app.main.close();
    assert!(t::until(60.0, || !main.window().is_visible()), "closed");
    drop(main);
    b.end();
    assert!(b.app.borrow().is_none());
    b.end();                                    // twice does no harm
    handed_back(pc, &app);
    let place = pc.settings.get("main_window");
    assert!(place.as_ref().is_some_and(|p| p["place"]["w"] == 1400.0), "the window's place is kept: {place:?}");
    let got = rows(&root);
    assert_eq!(got.iter().filter(|r| r.1 == "PASS").count(), 3, "{got:?}");
    assert_eq!(got.len(), 4, "{got:?}");
}
/// Asked at once: after `end` the program is gone.
fn handed_back(pc: &Pc, app: &Rc<App>) {
    assert_eq!(app.c.cameras().users(0), 0, "nobody holds the camera");
    let threads = pc.threads.lock().unwrap().clone();
    assert!(!threads.is_empty() && threads.iter().all(|c| !c.is_alive()), "its thread has ended");
    let last = pc.camera.with(|b| b.log.iter().rev().find(|l| l.0 == "open" || l.0 == "close").map(|l| l.0.clone()));
    assert_eq!(last.as_deref(), Some("close"), "and the camera is closed");
    assert_eq!(level(pc), OWN, "the light has its own level again");
    assert!(pc.settings.light()["in_use"] == false, "and owes it nothing");
    assert_eq!(Rc::strong_count(app), 1, "nothing else keeps the windows");
}

/// It ends without being asked to close (Cmd+Q, a panic in a window): all is
/// handed back too, and an edit not saved is offered at the next start.
fn ended(pc: &Pc) {
    pc.settings.remove("main_window");
    let setup = pc.setup();
    let b = Begun::begin(move || setup).unwrap();
    assert!(t::until(60.0, || b.is_open()), "not open: {:?}", b.failed.borrow());
    let app = b.app.borrow().clone().unwrap();
    quiet(&app);
    assert!(t::until(20.0, || app.c.cameras().users(0) == 1));
    assert_ne!(level(pc), OWN, "the light is under control");
    let pid = app.c.view().jobs[0].pid.clone();
    app.c.edit(&pid, Some("change the note"), |s| s.insert("note".into(), json!("not saved")));
    vs_shell::windows().open_job(&pid);
    // Live Camera and Settings hold the camera too, until the program ends
    app.live.show(Some(0));
    vs_shell::windows().show_settings("camera");
    app.settings.settings_window().unwrap().invoke_clicked(1, "connectBtn".into(), 0.0, 0.0);
    assert!(t::until(20.0, || app.c.cameras().users(0) == 3), "{} hold the camera", app.c.cameras().users(0));
    t::until(1.0, || false);
    b.end();
    handed_back(pc, &app);
    assert!(app.editors.job_editor(&pid).is_none(), "the editors are closed");
    assert!(pc.settings.get("main_window").is_some(), "the place is kept");
    drop(app);
    let c = Controller::new(pc.setup()).unwrap();
    let asked = c.open_editor(&pid, &Said::nothing()).expect_err("the draft is offered");
    assert_eq!(asked.title, "Recover job edits");
    c.end();
}

fn files(d: &Path) -> usize {
    std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| if e.path().is_dir() { files(&e.path()) } else { 1 }).sum()
}
/// Windows shuts down while a board is inspected: the end from another
/// thread, with the window's own end at the same time. The run is finished,
/// its pictures written, the light handed back once.
fn session_ended(pc: &Pc, saved: &Path) {
    pc.settings.remove("main_window");
    let how = json!({"folder": saved.to_string_lossy(), "which": "all", "annotated": true, "original": true, "clean_good": false, "format": "png", "format_v": 2});
    pc.settings.save_results(how.as_object().unwrap());
    let before = rows(&pc.root).len();
    let setup = pc.setup();
    let b = Begun::begin(move || setup).unwrap();
    assert!(t::until(60.0, || b.is_open()), "not open: {:?}", b.failed.borrow());
    let app = b.app.borrow().clone().unwrap();
    quiet(&app);
    app.c.run_once();
    // each of the two jobs counts
    let ran = t::until(60.0, || app.c.view().counts.accept + app.c.view().counts.reject == 2 && !app.c.view().running);
    let v = app.c.view();
    assert!(ran, "running {}, {:?}, counts {} {}, {:?}, jobs {:?}", v.running, v.banner, v.counts.accept, v.counts.reject, v.failed, v.jobs.iter().map(|j| j.result).collect::<Vec<_>>());
    assert_ne!(level(pc), OWN);
    let sent = pc.light.lock().unwrap().sent.len();
    app.c.run_once();
    assert!(app.c.view().running, "in the middle of a run");
    let c = app.c.clone();
    let lamp = pc.light.clone();
    let other = std::thread::spawn(move || {
        vs_app::session_ends(&c);
        lamp.lock().unwrap().channels[&1].1     // Windows takes the program down now
    });
    assert!(t::until(10.0, || pc.settings.get("main_window").is_some()), "the place is kept, by the window's thread");
    b.end();
    assert_eq!(other.join().unwrap(), OWN, "all is done when it returns");
    handed_back(pc, &app);
    vs_app::session_ends(&app.c);               // and once more: nothing happens
    let own = format!("{OWN:03X}");
    let back = pc.light.lock().unwrap().sent[sent..].iter().filter(|f| f.chars().nth(1) == Some('3') && f.get(3..6) == Some(&own)).count();
    assert_eq!(back, 1, "handed back once");
    assert_eq!(level(pc), OWN);
    let new = rows(&pc.root).len() - before;
    assert_eq!(new, 4, "both runs, two jobs each");
    assert_eq!(files(saved), 2 * new, "each picture with and without its marks");
}

/// Every call of `Windows` opens the window it names, once.
fn windows(app: &App, pid: &str) {
    let w = vs_shell::windows();
    let main = app.main.window();
    let status = || vs_win_main::ui::Main::get(&main).get_status().to_string();
    w.status("a line from another window", 5000);
    t::wait(30);
    assert_eq!(status(), "a line from another window");
    let _ = std::thread::spawn(|| panic!("a planned one")).join();
    assert!(t::until(20.0, || status() == "Something went wrong: a planned one  (details in logs/crash.log)"), "{}", status());
    let mut seen = false;
    w.with_main(&mut |x| seen = std::ptr::eq(x, main.window()));
    assert!(seen, "the main window owns the dialogs");
    assert_eq!(w.controller().view().app, app.c.view().app);

    // vs-win-main
    w.show_history();
    quiet(app);
    let more = app.main.more();
    let h = more.history.borrow().as_ref().expect("history").clone_strong();
    t::show(&h, 1142, 628, 1.0);
    shot(h.window(), "history");
    h.invoke_gone();
    let picked = Rc::new(std::cell::RefCell::new(None));
    let to = picked.clone();
    w.jobs_popup(main.window(), (12.0, 60.0), Some(pid), Box::new(move |p| drop(to.replace(Some(p.to_string())))));
    let p = more.popup.borrow().as_ref().expect("the list of jobs").clone_strong();
    t::show(&p, 306, 188, 1.0);
    shot(p.window(), "jobs-popup");
    p.invoke_pick(pid.into());
    t::wait(50);
    assert_eq!(picked.take().as_deref(), Some(pid));
    w.live_test(pid);
    let l = more.live.borrow().as_ref().expect("live test").clone_strong();
    assert!(t::until(30.0, || l.get_rows().row_count() > 0), "it inspects: {}", l.get_status());
    dialog_shot(1250, 800, "live-test");
    l.invoke_done();
    t::wait(50);
    assert_eq!(win::modals(), 0);
    quiet(app);
    w.check_installation();
    let r = more.report.borrow().as_ref().expect("the report").clone_strong();
    assert!(t::until(90.0, || r.get_report().lines().count() > 3), "{}", r.get_report());
    dialog_shot(640, 480, "installation");
    r.invoke_done();
    t::wait(30);
    assert_eq!(win::modals(), 0, "the report");
    w.advanced_mode(true);
    t::wait(100);
    assert!(vs_win_main::ui::Main::get(&main).get_advanced());
    shot(main.window(), "main-advanced");
    w.advanced_mode(false);
    assert!(!vs_win_main::ui::Main::get(&main).get_advanced());

    // vs-win-editor
    w.open_job(pid);
    let e = app.editors.job_editor(pid).expect("the job editor");
    t::show(&e.ui, 1400, 880, 1.0);
    shot(e.ui.window(), "job-editor");
    w.open_job(pid);
    assert!(Rc::ptr_eq(&e, &app.editors.job_editor(pid).unwrap()), "opened again it is the same one");
    w.picture_settings(pid);
    t::wait(200);
    shot(e.ui.window(), "picture-settings");
    let tid = app.c.job(pid).unwrap().spec["tools"][0]["id"].as_str().unwrap().to_string();
    w.open_tool(pid, &tid);
    let x = app.editors.tool_editor(pid, &tid).expect("the tool editor");
    t::show(&x.ui, 1100, 760, 1.0);
    shot(x.ui.window(), "tool-editor");
    drop((e, x));
    w.close_editors();
    t::wait(100);
    assert_eq!(vs_ui::dialogs::asked(), None, "nothing was changed, nothing is asked");
    let closed = || app.editors.job_editor(pid).is_none() && app.editors.tool_editor(pid, &tid).is_none();
    assert!(t::until(20.0, closed), "closed once Picture settings has given its camera back");
    w.show_posted_items();
    let d = app.editors.posted_window().expect("posted items");
    dialog_shot(520, 480, "posted-items");
    d.invoke_done(false);
    t::wait(30);
    let got = Rc::new(std::cell::RefCell::new(None));
    let to = got.clone();
    w.first_picture(main.window(), "New application", Box::new(move |p| {
        to.replace(Some(p.is_none()));
    }));
    vs_win_editor::first::choice().expect("where the picture comes from");
    dialog_shot(520, 560, "first-picture");
    t::key(&t::dialog(520, 560), Key::Escape);
    t::wait(50);
    assert_eq!(got.take(), Some(true), "cancelled");

    // vs-win-settings
    w.show_settings("camera");
    let s = app.settings.settings_window().expect("settings");
    t::show(&s, 1000, 720, 1.0);
    t::until(2.0, || false);
    shot(s.window(), "settings-camera");
    w.camera_angle(0, 12.5);
    t::wait(50);
    let angle = s.get_pages().row_data(s.get_page() as usize).unwrap().groups.iter()
        .flat_map(|g| g.rows.iter().collect::<Vec<_>>()).flat_map(|r| r.cells.iter().collect::<Vec<_>>()).find(|c| c.id == "rotation");
    assert_eq!(angle.expect("the page Camera is shown").value, 12.5);
    shot(s.window(), "settings-camera-turned");
    w.show_settings("general");
    t::wait(100);
    assert_eq!(s.get_page(), 0);
    shot(s.window(), "settings-general");
    let _ = s.hide();
    drop(s);
    w.show_communication();
    app.settings.communication_window().expect("communication");
    dialog_shot(520, 420, "communication");
    t::key(&t::dialog(520, 420), Key::Escape);
    t::wait(50);
    assert_eq!(win::modals(), 0, "Communication");
    w.show_barcode_settings();
    let b = app.settings.barcode_window().expect("barcode check");
    t::show(&b, 620, 720, 1.0);
    shot(b.window(), "barcode");
    t::key(b.window(), Key::Escape);
    t::wait(50);
    assert!(!b.window().is_visible(), "Barcode check");
    drop(b);

    // vs-win-tools
    w.show_live_camera(Some(0));
    let mut live = None;
    app.live.with(|ui, _| live = Some(ui.clone_strong()));
    let live = live.expect("the live camera");
    t::show(&live, 1100, 760, 1.0);
    assert!(t::until(20.0, || app.c.cameras().users(0) >= 1));
    t::until(1.5, || false);
    shot(live.window(), "live-camera");
    w.show_live_camera(Some(1));
    let mut index = 0;
    app.live.with(|_, l| index = l.view().index);
    assert_eq!(index, 1, "open already: it shows the camera asked for");
    app.live.close();
    drop(live);
    w.find_picture();
    let mut find = None;
    app.find.with(|ui, _| find = Some(ui.clone_strong()));
    let find = find.expect("find picture");
    t::show(&find, 1000, 680, 1.0);
    t::until(1.0, || false);
    shot(find.window(), "find-picture");
    app.find.close();
    drop(find);
    // teaching: refused while it is switched off, then a real one, cancelled
    w.train(pid);
    assert!(!app.train.busy(), "not without advanced training");
    app.c.set_advanced_training(true);
    w.train(pid);
    if app.train.busy() {
        let mut ui = None;
        assert!(t::until(60.0, || {
            app.train.with(|x, _| ui = Some(x.clone_strong()));
            ui.is_some()
        }), "the training window");
        drop(ui);
        dialog_shot(820, 640, "training");
        app.train.close();
        t::until(1.0, || false);
    } else {
        assert!(t::until(10.0, || win::modals() > 0), "it says why this PC cannot teach");
        dialog_shot(460, 220, "training-refused");
        t::key(&t::dialog(460, 220), Key::Escape);
    }
    app.c.end_teaching();
    app.c.set_advanced_training(false);
    assert!(t::until(10.0, || win::modals() == 0));
    app.train.play(pid, "Camera side", Box::new(Played(Rc::default())));
    t::wait(300);
    app.train.with(|ui, _| assert!(ui.window().is_visible()));
    assert_eq!(win::modals(), 1, "over the main window");
    dialog_shot(820, 640, "training");
    app.train.close();
    t::wait(100);
    assert_eq!(win::modals(), 0, "nothing left open");
    quiet(app);
}
