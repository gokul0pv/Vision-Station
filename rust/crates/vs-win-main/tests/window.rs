//! The window itself, without a screen: the same day at the station as in
//! Python (session.json), what keys, clicks and menus do, the windows it
//! opens, how it closes, and pictures of all of them (.check/win-main).
use serde_json::{json, Value};
use slint::platform::{Key, WindowEvent};
use slint::{ComponentHandle, Global, Model};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use vs_camera::CameraSettings;
use vs_core::py::Dict;
use vs_cv::Mat;
use vs_light::fake::{light_opener, reader_opener, Barcodes};
use vs_light::{Env, Light, RealClock};
use vs_shell::Windows;
use vs_station::source::Camera;
use vs_station::{Controller, FirstPicture, Settings, Setup};
use vs_ui::{files, testing as t, theme, window as win};
use vs_win_main::{ui, MainWindow, Outside};

const OUT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.check/win-main");

// ------------------------------------------------------------- the station
struct Eye(Mat);
impl Camera for Eye {
    fn backend(&self) -> Option<String> { Some("fake".into()) }
    fn is_alive(&self) -> bool { true }
    fn last_error(&self) -> String { String::new() }
    fn model(&self) -> String { "Fake".into() }
    fn get_frame(&self) -> Option<Mat> { Some(self.0.clone()) }
    fn frame_after(&self, _: usize, _: f64) -> Option<Mat> { Some(self.0.clone()) }
    fn frame_at_exposure(&self, _: Option<f64>, _: usize, _: f64, _: Option<f64>) -> Option<Mat> { Some(self.0.clone()) }
    fn settings(&self) -> CameraSettings { CameraSettings::default() }
    fn update_settings(&self, _: &CameraSettings) {}
    fn stop(&self) {}
}
fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let (p, q) = (e.path(), to.join(e.file_name()));
        if p.is_dir() { copy(&p, &q) } else { let _ = std::fs::copy(p, q).unwrap(); }
    }
}
fn read(p: &Path) -> Mat {
    vs_cv::ops::imdecode(&std::fs::read(p).unwrap(), vs_cv::ops::IMREAD_COLOR).unwrap()
}
fn station(root: &Path, set: &Arc<Settings>) -> Controller {
    let demo = root.join("demo_led_panel/good.png");
    let picture = if demo.is_file() { read(&demo) } else { Mat::zeros::<u8>(48, 64, 3) };
    let clock = Arc::new(RealClock);
    let light = Light::with(Env { opener: light_opener("COM7", &vs_light::fake::controller(1, 90)), clock: clock.clone(), log: Arc::new(|_| {}) });
    let codes = Arc::new(std::sync::Mutex::new(Barcodes::default()));
    let scanner = vs_light::reader::Outside { opener: reader_opener(&["COM1"], ("COM1", 9600, "E"), &codes, clock.clone()), ports: Arc::new(Vec::new), clock };
    let start = Arc::new(move |_: i64, _: Option<&CameraSettings>| Arc::new(Eye(picture.clone())) as Arc<dyn Camera>);
    Controller::new(Setup { root: root.into(), settings: set.clone(), start_camera: start, light, scanner, results_only: false }).unwrap()
}
/// The other crates' windows noted, this crate's calls answered by the window.
struct Shell {
    others: Rc<vs_shell::Recorder>,
    main: RefCell<Option<MainWindow>>,
    /// the question an editor has when the program ends, until the test answers
    editors: Rc<RefCell<Editors>>,
}
#[derive(Default)]
struct Editors {
    unsaved: bool,
    asked: Option<Box<dyn FnOnce(bool)>>,
}

// ------------------------------------------------------------- reading the window
/// Times differ from run to run: 12:03:04, 85 ms, 1.2 s.
fn told(s: &str) -> String {
    let b: Vec<char> = s.chars().collect();
    let digits = |i: usize| b[i..].iter().take_while(|c| c.is_ascii_digit()).count();
    let (mut out, mut i) = (String::new(), 0);
    while i < b.len() {
        let n = digits(i);
        let start = i == 0 || !(b[i - 1].is_alphanumeric() || b[i - 1] == '.');
        if n > 0 && start {
            let rest: String = b[i..].iter().take(8).collect();
            let r: Vec<char> = rest.chars().collect();
            if r.len() == 8 && r.iter().enumerate().all(|(k, c)| if k % 3 == 2 { *c == ':' } else { c.is_ascii_digit() }) {
                out += "TIME";
                i += 8;
                continue;
            }
            let after = |k: usize, w: &str| b[k..].iter().take(w.len()).collect::<String>() == w && !b.get(k + w.len()).is_some_and(|c| c.is_alphanumeric());
            if after(i + n, " ms") {
                out += "MS";
                i += n + 3;
                continue;
            }
            if b.get(i + n) == Some(&'.') && digits(i + n + 1) == 1 && after(i + n + 2, " s") {
                out += "MS";
                i += n + 4;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    out
}
fn told_all(v: Value) -> Value {
    match v {
        Value::String(s) => json!(told(&s)),
        Value::Array(a) => a.into_iter().map(told_all).collect(),
        Value::Object(o) => o.into_iter().map(|(k, v)| (k, told_all(v))).collect::<serde_json::Map<_, _>>().into(),
        v => v,
    }
}
/// As shown() of the recorder.
fn shown(w: &ui::MainWindow) -> Value {
    let g = ui::Main::get(w);
    let tone = |s: slint::SharedString| if s.is_empty() { "idle".to_string() } else { s.to_string() };
    let failed: Vec<Value> = g.get_failed().iter().map(|f| json!([&*f.check, &*f.value, &*f.limit, &*f.tip])).collect();
    let heads: Vec<String> = g.get_queue_heads().iter().map(|h| h.title.to_string()).collect();
    let rows: Vec<Value> = g.get_queue_rows().iter().map(|r| r.cells.iter().map(|c| json!(&*c.text)).collect()).collect();
    let bar = g.get_code_shown().then(|| json!([true, &*g.get_code(), if g.get_code_camera() { "Read by the camera - no scan needed" } else { "Read by the scanner" },
        &*g.get_code_state(), tone(g.get_code_tone()), &*g.get_code_rule(), &*g.get_code_step_tip(), g.get_code_step(), if g.get_scan_shown() { g.get_scan_text().to_string() } else { String::new() }, g.get_again_shown()]));
    let board = g.get_board_shown().then(|| {
        let of = g.get_board_chips().row_count();
        let chips: Vec<Value> = g.get_board_chips().iter().map(|c| json!([&*c.text, tone(c.tone), &*c.tip])).collect();
        let buttons = if g.get_board_open() { json!([[&*g.get_capture(), g.get_can_capture()], [&*g.get_undo(), g.get_can_undo()], ["Cancel board", g.get_can_cancel()]]) } else { json!([]) };
        json!([&*g.get_board_title(), &*g.get_board_count(), &*g.get_board_next(), tone(g.get_board_tone()), (g.get_board_done() * of as f32).round() as i64, of, chips, buttons])
    });
    let chips: Vec<Value> = g.get_devices().iter().map(|d| json!([&*d.label, &*d.dot, &*d.tip])).collect();
    told_all(json!({
        "title": &*w.get_caption(), "heading": if g.get_advanced() { "Jobs" } else { "Inspections" },
        "jobs": g.get_jobs().iter().map(|j| json!([&*j.text, &*j.detail, &*j.tip])).collect::<Vec<_>>(),
        "banner": [tone(g.get_tone()), &*g.get_word(), &*g.get_sub(), &*g.get_reason(), &*g.get_cycle(), &*g.get_clock()],
        "counts": [[&*g.get_accepted(), tone(g.get_accepted_tone())], [&*g.get_rejected(), tone(g.get_rejected_tone())], [&*g.get_yield(), tone(g.get_yield_tone())]],
        "failed": failed, "failed_title": [&*g.get_failed_title(), &*g.get_failed_more(), g.get_failed().row_count() == 0],
        "tiles": g.get_tiles().iter().map(|x| json!([&*x.name, tone(x.tone), &*x.badge, &*x.status, !g.get_operator()])).collect::<Vec<_>>(),
        "queue": [&*g.get_queue_title(), heads, rows], "chosen": g.get_queue_row(), "bar": bar, "board": board, "columns": g.get_tile_columns(), "chips": chips,
    }))
}

struct Day {
    c: Controller,
    set: Arc<Settings>,
    main: MainWindow,
    w: ui::MainWindow,
    others: Rc<vs_shell::Recorder>,
    root: PathBuf,
    editors: Rc<RefCell<Editors>>,
}
impl Day {
    fn new(name: &str, projects: Option<&Path>, set: Arc<Settings>, out: Outside) -> Day {
        // two build folders may be tested at the same time
        let exe = std::env::current_exe().unwrap();
        let of = exe.ancestors().find(|p| p.ends_with("debug") || p.ends_with("release")).and_then(Path::parent).and_then(Path::file_name).unwrap_or("other".as_ref());
        let root = Path::new(OUT).join("../tmp/win-main/run").join(of).join(name);
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let root = root.canonicalize().unwrap();
        if let Some(p) = projects {
            copy(p, &root);
        }
        let c = station(&root, &set);
        let others = vs_shell::Recorder::install(c.clone());
        let main = MainWindow::with_outside(c.clone(), out).unwrap();
        let shell = Rc::new(Shell { others: others.clone(), main: RefCell::new(Some(main.clone())), editors: Default::default() });
        let editors = shell.editors.clone();
        vs_shell::install(shell);
        let w = main.window();
        t::show(&w, 1400, 880, 1.0);
        let d = Day { c, set, main, w, others, root, editors };
        d.settle();
        d
    }
    fn settle(&self) {
        let mut quiet = 0;
        assert!(t::until(40.0, || {
            let v = self.c.view();
            quiet = if v.running || (v.warming && !v.jobs.is_empty()) || vs_win_main::waiting() > 0 { 0 } else { quiet + 1 };
            quiet > 6
        }), "the station did not come to rest");
        // the loop's words follow every 300 ms
        std::thread::sleep(std::time::Duration::from_millis(350));
        t::wait(1100);
    }
    fn act(&self, id: &str) {
        self.main.act(id);
        t::wait(30);
    }
    fn g(&self) -> ui::Main<'_> {
        ui::Main::get(&self.w)
    }
    fn b(&self) -> ui::Board<'_> {
        ui::Board::get(&self.w)
    }
    /// Types into the dialog that is open and presses Enter.
    fn answer(&self, words: &str) {
        assert!(t::until(10.0, || win::modals() > 0), "no dialog to answer with {words:?}");
        let d = t::dialog(460, 220);
        t::type_text(&d, words);
        t::key(&d, Key::Return);
    }
    /// Presses a button of the dialog with Tab and space: the n-th after the first.
    fn escape(&self) {
        assert!(t::until(10.0, || win::modals() > 0), "no dialog");
        t::key(&t::dialog(460, 220), Key::Escape);
        t::wait(30);
    }
    fn ctrl(&self, k: &str) {
        let c: slint::SharedString = Key::Control.into();
        let w = self.w.window();
        w.dispatch_event(WindowEvent::KeyPressed { text: c.clone() });
        t::type_text(w, k);
        w.dispatch_event(WindowEvent::KeyReleased { text: c });
        t::wait(30);
    }
    fn calls(&self) -> Vec<String> {
        self.others.take().into_iter().filter(|c| !c.starts_with("status")).collect()
    }
    fn save(&self, name: &str) {
        t::picture(self.w.window());             // asks for its pictures, sharp ones follow
        t::until(0.4, || false);
        t::save(self.w.window(), format!("{OUT}/{name}.png"));
    }
}
impl Windows for Shell {
    fn controller(&self) -> Controller { self.others.controller() }
    fn with_main(&self, f: &mut dyn FnMut(&slint::Window)) { if let Some(m) = &*self.main.borrow() { m.with(f) } }
    fn status(&self, text: &str, ms: u64) { self.others.status(text, ms) }
    fn show_history(&self) { self.others.show_history() }
    fn jobs_popup(&self, o: &slint::Window, at: (f32, f32), c: Option<&str>, p: Box<dyn Fn(&str)>) { self.others.jobs_popup(o, at, c, p) }
    fn live_test(&self, p: &str) { self.others.live_test(p) }
    fn check_installation(&self) { self.others.check_installation() }
    fn advanced_mode(&self, on: bool) { self.others.advanced_mode(on) }
    fn open_job(&self, p: &str) { self.others.open_job(p) }
    fn picture_settings(&self, p: &str) { self.others.picture_settings(p) }
    fn camera_angle(&self, i: usize, a: f64) { self.others.camera_angle(i, a) }
    fn open_tool(&self, p: &str, x: &str) { self.others.open_tool(p, x) }
    fn show_posted_items(&self) { self.others.show_posted_items() }
    fn close_editors(&self) { self.others.close_editors() }
    fn ask_close_editors(&self, done: Box<dyn FnOnce(bool)>) {
        let mut e = self.editors.borrow_mut();
        if e.unsaved { e.asked = Some(done) } else { drop(e); done(true) }
    }
    fn first_picture(&self, o: &slint::Window, x: &str, d: Box<dyn FnOnce(Option<FirstPicture>)>) { self.others.first_picture(o, x, d) }
    fn show_settings(&self, p: &str) { self.others.show_settings(p) }
    fn show_communication(&self) { self.others.show_communication() }
    fn show_barcode_settings(&self) { self.others.show_barcode_settings() }
    fn show_live_camera(&self, i: Option<usize>) { self.others.show_live_camera(i) }
    fn find_picture(&self) { self.others.find_picture() }
    fn train(&self, p: &str) { self.others.train(p) }
}

fn dict(v: Value) -> Dict {
    v.as_object().unwrap().clone()
}
fn cases() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cases")
}
fn no_files() -> Outside {
    Outside { show: Rc::new(|_| {}), no_basler, ..Default::default() }              // every file window is cancelled (vs_ui::testing)
}
/// The real cameras are never looked for in a test.
fn no_basler() -> Option<String> {
    Some("pylon is not installed (PylonC_v*.dll was not found)".into())
}
/// The demo's pictures as the three jobs' next ones: good, bad, good.
fn feed(d: &Day) {
    let demo = d.root.join("demo_led_panel");
    for (j, p) in d.c.view().jobs.iter().zip(["good.png", "bad.png", "good.png"]) {
        assert!(d.c.set_source(&j.pid, &json!({"mode": "files", "paths": [demo.join(p)]}), false));
    }
}
#[derive(Default)]
struct Tally(usize, usize);
impl Tally {
    fn eq(&mut self, at: &str, ours: &Value, python: &Value) {
        if vs_core::py::equal(ours, python) {
            self.0 += 1;
        } else {
            self.1 += 1;
            println!("{at}\n    ours   {ours}\n    python {python}");
        }
    }
}

// ------------------------------------------------------------- the day
fn session() {
    let python: Value = serde_json::from_str(&std::fs::read_to_string(cases().join("session.json")).unwrap()).unwrap();
    let set = Arc::new(Settings::in_memory());
    set.set("inspect/quick", "false");
    let d = Day::new("session", Some(&cases().join("station")), set, no_files());
    feed(&d);
    d.settle();
    let pid = |i: usize| d.c.view().jobs[i].pid.clone();
    let barcodes = |on: bool| json!({"enabled": on, "prefix": "FIC", "length": 11, "auto_run": true, "one_job_at_a_time": true});
    let mut n = Tally::default();
    for step in python["steps"].as_array().unwrap() {
        let name = step[0].as_str().unwrap();
        match name {
            "start" => {}
            "run" | "run again" => t::key(d.w.window(), Key::F5),
            "failures" => d.act("queue-failures"),
            "choose" => t::click(d.w.window(), 300.0, 790.0),       // the first row
            "all" => d.act("queue-all"),
            "advanced" => d.main.advanced_mode(true),
            "simple" => d.main.advanced_mode(false),
            "reset" => d.act("reset"),
            "barcode" => d.c.apply_barcode(&dict(barcodes(true))),
            "wrong code" => drop(d.c.barcode_scanned("ABC")),
            "code" => drop(d.c.barcode_scanned("FIC12345678")),
            "capture" => t::key(d.w.window(), Key::F5),
            "undo" => d.ctrl("z"),
            "capture again" | "last" => d.act("capture"),
            "next board" => drop(d.c.barcode_scanned("FIC12345679")),
            "cancel" => {
                t::key(d.w.window(), Key::Escape);
                assert!(t::until(5.0, || win::modals() > 0), "Cancel board asks");
                press(0, 1, 2);                                  // Yes; No is the default
                assert_eq!(win::modals(), 0, "still asking");
            }
            "no barcodes" => d.c.apply_barcode(&dict(barcodes(false))),
            "rename" => {
                d.g().set_job(1);
                d.act("job-rename");
                d.answer("Lid");
            }
            "operator" => {
                d.act("operator");
                d.answer("Ada");
            }
            "editor" => d.act("operator"),
            x => panic!("{x}?"),
        }
        d.settle();
        let ours = shown(&d.w);
        for (k, p) in step[1].as_object().unwrap() {
            if k == "chips" {
                // [key, label, state, hint] there; the dot's colour here
                let p: Vec<Value> = p.as_array().unwrap().iter().map(|c| json!([c[1], match c[2].as_str() { Some("ok") => "pass", Some("error") => "fail", _ => "idle" }, c[3]])).collect();
                n.eq(&format!("{name}: chips"), &ours[k], &json!(p));
            } else {
                n.eq(&format!("{name}: {k}"), &ours[k], p);
            }
        }
        if matches!(name, "run" | "code") {
            d.save(&format!("session-{name}"));
        }
    }
    extras(&d, &python["extra"], &mut n);
    println!("session: {} compared, {} differ", n.0 + n.1, n.1);
    assert!(n.1 == 0 && n.0 > 200, "session");
    assert_eq!(pid(1), "board/top");
    d.main.close();
    d.settle();
    assert!(!d.w.window().is_visible(), "closed");
}
/// The jobs popup, Open project and history of the same day.
fn extras(d: &Day, python: &Value, n: &mut Tally) {
    let popup = |current: Option<&str>| {
        d.main.jobs_popup(d.w.window(), (12.0, 60.0), current, Box::new(|_| {}));
        t::wait(30);
        let p = d.main.more().popup.borrow().as_ref().map(|w| w.clone_strong());
        p.map(|p| {
            let rows: Vec<Value> = p.get_jobs().iter().map(|j| json!([format!("{}{}", j.name, if j.current { "   ✓" } else { "" }), format!("Open {}", j.name), p.get_can_rename(), format!("Rename {}", j.name),
                p.get_can_delete(), if p.get_can_delete() { format!("Delete {} (its folder is kept under removed\\)", j.name) } else { "A project keeps at least one job".into() }])).collect();
            json!({"heading": &*p.get_heading(), "rows": rows, "add": p.get_can_add()})
        })
    };
    n.eq("jobs popup", &popup(Some("board/top")).unwrap(), &python["popup"]);
    // an operator does not get it at all, in both (locked_out says so)
    let away = d.root.join("../elsewhere/Fan");
    let _ = std::fs::remove_dir_all(&away);
    copy(&d.root.join("demo_led_panel"), &away);
    let away = away.canonicalize().unwrap();
    d.set.remember(&away);
    d.set.remember(&d.root.join("demo_led_panel"));
    d.act("open");
    let o = d.main.more().open.borrow().as_ref().unwrap().clone_strong();
    let place = |s: &str| s.replace(&*d.root.to_string_lossy(), "TMP/session").replace(&*away.to_string_lossy(), "TMP/elsewhere/Fan");
    let rows: Vec<Value> = o.get_projects().iter().map(|r| json!([place(&r.text), place(&r.tip), !r.heading])).collect();
    n.eq("Open project", &json!({"where": place(&o.get_place()), "current": o.get_current(), "open": o.get_current() >= 0, "rows": rows}), &python["projects"]);
    d.escape();
    for (key, advanced) in [("history", false), ("history advanced", true)] {
        d.main.advanced_mode(advanced);
        d.main.show_history();
        d.settle();
        let h = d.main.more().history.borrow().as_ref().unwrap().clone_strong();
        let rows = |m: slint::ModelRc<ui::TableRow>| -> Vec<Value> { m.iter().map(|r| r.cells.iter().map(|c| json!(told(&c.text))).collect()).collect() };
        let noun = h.get_noun().to_string();
        n.eq(key, &json!({"heads": [[noun, "Inspected", "Accepted", "Yield", "Avg cycle"], [noun, "Check", "Rejected parts"]], "jobs": rows(h.get_jobs()), "failing": rows(h.get_failing())}), &python[key]);
    }
}

#[test]
fn window() {
    t::no_screen();
    theme::apply("light");
    // WIN_MAIN_PART=pictures: only that part, while working on it
    let only = std::env::var("WIN_MAIN_PART").unwrap_or_default();
    for (name, part) in [("session", session as fn()), ("pictures", pictures), ("bar", bar), ("boards", boards), ("slow", slow), ("ending", ending), ("many", many), ("commands", commands), ("clicks", clicks), ("held", held), ("first", first_start)] {
        if only.is_empty() || only == name {
            part();
            assert_eq!(win::modals(), 0, "{name} left a window open");
        }
    }
}

/// Every window as it looks, light and dark.
fn pictures() {
    for mode in ["light", "dark"] {
        theme::apply(mode);
        let empty = Day::new("empty", None, Arc::new(Settings::in_memory()), no_files());
        assert_eq!(empty.g().get_word(), "WELCOME");
        assert!(!empty.g().get_inspect());
        empty.save(&format!("welcome-{mode}"));
        let d = Day::new("pictures", Some(&cases().join("station")), Arc::new(Settings::in_memory()), no_files());
        assert!(d.g().get_inspect());
        d.save(&format!("ready-{mode}"));
        feed(&d);
        t::key(d.w.window(), Key::F5);
        d.settle();
        assert_eq!(d.b().get_title(), "REJECT");
        d.save(&format!("reject-{mode}"));
        // Jump to fault, on the second picture, and back
        let first = (0..d.b().get_faults().row_count()).find(|i| d.b().get_faults().row_data(*i).unwrap().side == "Top").unwrap();
        d.b().invoke_jump(first as i32);
        t::wait(400);
        d.save(&format!("jump-{mode}"));
        d.b().invoke_jump(-1);
        d.main.advanced_mode(true);
        t::wait(100);
        d.save(&format!("advanced-{mode}"));
        d.main.advanced_mode(false);
        d.c.apply_barcode(&dict(json!({"enabled": true, "prefix": "FIC", "length": 11, "auto_run": true, "one_job_at_a_time": true})));
        d.c.barcode_scanned("FIC12345678");
        d.settle();
        d.save(&format!("board-{mode}"));
        t::show(&d.w, 1000, 640, 1.0);
        t::wait(200);
        d.save(&format!("narrow-{mode}"));
        t::show(&d.w, 1400, 880, 1.0);
        d.set.set("inspect/quick", "false");
        t::wait(1100);
        t::until(1.0, || false);
        d.save(&format!("tiles-board-{mode}"));
        d.main.jobs_popup(d.w.window(), (12.0, 60.0), Some("board/top"), Box::new(|_| {}));
        let p = d.main.more().popup.borrow().as_ref().unwrap().clone_strong();
        t::show(&p, 296, 186, 1.0);
        t::save(p.window(), format!("{OUT}/jobs-popup-{mode}.png"));
        p.invoke_rename("board/top".into());
        t::wait(100);
        t::save(p.window(), format!("{OUT}/jobs-popup-rename-{mode}.png"));
        d.main.show_history();
        d.settle();
        let h = d.main.more().history.borrow().as_ref().unwrap().clone_strong();
        t::show(&h, 1142, 628, 1.0);
        t::save(h.window(), format!("{OUT}/history-{mode}.png"));
        d.act("open");
        let o = t::dialog(620, 460);
        t::save(&o, format!("{OUT}/open-{mode}.png"));
        t::key(&o, Key::Escape);
        assert_eq!(win::modals(), 0, "Open project stays");
        d.act("shortcuts");
        let k = t::dialog(560, 760);
        t::save(&k, format!("{OUT}/shortcuts-{mode}.png"));
        t::key(&k, Key::Escape);
        assert_eq!(win::modals(), 0, "the shortcuts stay");
        d.main.check_installation();
        let r = d.main.more().report.borrow().as_ref().unwrap().clone_strong();
        t::until(60.0, || r.get_report().lines().count() > 3);
        t::save(&t::dialog(720, 480), format!("{OUT}/report-{mode}.png"));
        d.escape();
        assert_eq!(win::modals(), 0, "the report stays");
        d.c.set_source("board/job_1", &json!({"mode": "camera", "camera": 0}), false);
        d.act("cancel-board");
        press(0, 1, 2);                                          // Yes
        d.settle();
        d.main.live_test("board/job_1");
        let l = t::dialog(1250, 800);
        t::until(8.0, || d.main.more().live.borrow().as_ref().is_some_and(|l| l.get_rows().row_count() > 0));
        t::wait(200);
        t::save(&l, format!("{OUT}/live-{mode}.png"));
        d.escape();
    }
    theme::apply("light");
}

// ------------------------------------------------------------- the command bar
/// What a narrow command bar leaves out, beside Python's by width: the same
/// steps in the same order, each within 24 px (other letters, other edges).
fn bar() {
    let python: Value = serde_json::from_str(&std::fs::read_to_string(cases().join("bar.json")).unwrap()).unwrap();
    let d = Day::new("bar", Some(&cases().join("station")), Arc::new(Settings::in_memory()), no_files());
    let mut n = Tally::default();
    for case in python.as_array().unwrap() {
        d.main.advanced_mode(case["advanced"] == true);
        t::wait(1100);
        let of = |icon: &str, label: &str| ui::Device { icon: icon.into(), label: label.into(), dot: "pass".into(), tip: "".into() };
        let devices: Vec<ui::Device> = case["devices"].as_array().unwrap().iter().zip(["image_source", "light"]).map(|(l, i)| of(i, l.as_str().unwrap())).collect();
        d.g().set_devices(slint::ModelRc::new(slint::VecModel::from(devices)));
        for on in [false, true] {
            d.g().set_continuous(on);
            t::show(&d.w, 1580, 880, 1.0);
            let mut from = std::collections::BTreeMap::new();
            for width in (980..=1580u32).rev().step_by(if on { 60 } else { 12 }) {
                d.g().set_continuous(on);                        // the station's own word comes back now and then
                d.w.window().set_size(slint::PhysicalSize::new(width, 880));
                t::picture(d.w.window());
                t::wait(20);
                let (level, says, takes) = (d.g().get_bar_level(), d.g().get_bar_says(), d.g().get_bar_takes());
                assert!((says - takes).abs() < 0.1 && takes <= width as f32, "{case} running {on}, width {width}, level {level}: it reckons with {says} and takes {takes}");
                from.insert(level.min(5), width);                // 6 is where Python cuts the bar off
            }
            if on {
                continue;                                        // Python was not running
            }
            let theirs: Vec<(i32, i64)> = serde_json::from_value(case["from"].clone()).unwrap();
            println!("bar: ours {from:?} Python {theirs:?}");
            for (level, width) in &theirs {
                let near = from.get(level).is_some_and(|w| (*w as i64 - width).abs() <= 24);
                n.eq(&format!("{case} level {level}"), &json!(near), &json!(true));
            }
            n.eq("levels", &json!(from.len()), &json!(theirs.len()));
        }
    }
    d.g().set_continuous(false);
    // the queue below: its handle, and table and picture sharing a narrower window as Python's splitter does (510 of 1385 to 362 of 985)
    d.main.advanced_mode(false);
    t::show(&d.w, 1400, 880, 1.0);
    let shown = |d: &Day| { t::picture(d.w.window()); t::wait(50); d.g().get_queue_shown().round() };
    assert_eq!(shown(&d), 510.0);
    t::show(&d.w, 1000, 880, 1.0);
    assert_eq!(shown(&d), 363.0, "narrower");
    t::show(&d.w, 1400, 880, 1.0);
    t::picture(d.w.window());
    t::drag(d.w.window(), (877.0, 790.0), (777.0, 790.0));
    assert_eq!(shown(&d), 610.0, "dragged");
    t::show(&d.w, 1000, 880, 1.0);
    assert_eq!(shown(&d), 434.0);
    t::drag(d.w.window(), (552.0, 790.0), (602.0, 790.0));
    assert_eq!(shown(&d), 384.0, "and dragged again");
    println!("bar: {} compared, {} differ", n.0 + n.1, n.1);
    assert_eq!(n.1, 0);
}

// ------------------------------------------------------------- repaired against Python
/// Every board's own picture beside its verdict: pictures come and go at the
/// same place in memory (Python shows an earlier one now and then).
fn boards() {
    let d = Day::new("boards", Some(&cases().join("station")), Arc::new(Settings::in_memory()), no_files());
    let good = read(&d.root.join("demo_led_panel/good.png"));
    let colours: Vec<[u8; 3]> = (0..14).map(|i| [20 + 15 * i, 235 - 15 * i, 40 + (i % 5) * 40]).collect();
    let paths: Vec<PathBuf> = colours.iter().enumerate().map(|(i, c)| {
        let p = d.root.join(format!("../board-{i}.png"));
        std::fs::write(&p, vs_cv::ops::imencode(".png", &Mat::full(good.rows(), good.cols(), *c), &[]).unwrap()).unwrap();
        p
    }).collect();
    for j in &d.c.view().jobs {
        assert!(d.c.set_source(&j.pid, &json!({"mode": "files", "paths": paths}), false));
    }
    let (mut wrong, mut crops) = (vec![], 0);
    for (n, c) in colours.iter().enumerate() {
        t::key(d.w.window(), Key::F5);
        d.settle();
        for sharp in [false, true] {                             // at once, and when the sharp one is made
            let sides = d.b().get_sides();
            for (i, r) in sides.iter().enumerate() {
                assert!(!r.reference, "no picture of board {n}");
                let mut look = |what: &str, p: slint::Image| {
                    let p = p.to_rgb8().unwrap();
                    let at = (p.height() / 2 * p.width() + p.width() / 2) as usize * 3;
                    let [r, g, b] = p.as_bytes()[at..at + 3] else { unreachable!() };
                    if [b, g, r] != *c {
                        wrong.push(format!("board {n} side {i} {what} (sharp {sharp})"));
                    }
                };
                look("picture", d.b().invoke_picture(i as i32, r.change, 400.0, 200.0, 1.0));
                for (k, f) in d.b().get_faults().iter().enumerate().filter(|f| f.1.side == r.name) {
                    let p = d.b().invoke_crop(k as i32, f.change, 92.0, 62.0);
                    if p.size().width > 0 {
                        crops += 1;
                        look("close-up", p);
                    }
                }
            }
            t::until(0.3, || false);
        }
    }
    assert!(crops > 0, "no close-up of a fault");
    assert!(wrong.is_empty(), "{} pictures of an earlier board: {:?}", wrong.len(), &wrong[..wrong.len().min(6)]);
}
/// A command that fails unexpectedly gives the window back and says so.
fn slow() {
    let d = Day::new("slow", Some(&cases().join("station")), Arc::new(Settings::in_memory()), no_files());
    d.main.run_command(|| panic!("planted by the test"));
    assert!(t::until(3.0, || d.main.idle()), "the window stays busy for good");
    assert_eq!(win::modals(), 1, "it says so");
    d.escape();
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let to = done.clone();
    d.main.run_command(move || to.store(true, std::sync::atomic::Ordering::SeqCst));
    assert!(t::until(3.0, || done.load(std::sync::atomic::Ordering::SeqCst)), "and the next one runs");
    t::wait(50);
    d.w.window().dispatch_event(WindowEvent::CloseRequested);
    d.settle();
    assert!(!d.w.window().is_visible(), "it can be closed");
}
/// More failed checks than there is room for: 14 and how many more, as in
/// Python (simple_view.py MAX_ROWS). And F6 is Scan's while there is a Scan button.
fn many() {
    let d = Day::new("many", Some(&cases().join("station")), Arc::new(Settings::in_memory()), no_files());
    feed(&d);
    d.c.edit("board/top", None, |spec| {
        let tools = spec["tools"].as_array_mut().unwrap();
        let one = tools.iter().find(|t| t["id"] == "led_row").unwrap().clone();
        for i in 0..16 {
            let mut t = one.clone();
            t["id"] = json!(format!("row_{i}"));
            tools.push(t);
        }
    });
    d.act("run");
    d.settle();
    let of = d.c.view().failed.len();
    assert!(of > 16, "{of} failed");
    assert_eq!((d.g().get_failed().row_count(), d.g().get_failed_more().to_string()), (14, format!("+ {} more", of - 14)));
    d.c.apply_barcode(&dict(json!({"enabled": true, "mode": "auto", "prefix": "FIC", "length": 11, "auto_run": true, "one_job_at_a_time": true})));
    d.settle();
    assert!(d.c.view().barcode.at.button && !d.c.view().continuous);
    t::key(d.w.window(), Key::F6);
    t::wait(50);
    assert!(!d.c.view().continuous, "F6 scans");
    d.c.apply_barcode(&dict(json!({"enabled": false})));
    d.settle();
    // the picture of a run chosen in the queue; what comes late is not shown when the queue is empty by then
    let lit = || {
        let p = t::picture(d.w.window());
        p.as_bytes()[(760 * p.width() as usize + 1135) * 3..][..3].iter().any(|c| *c > 40)
    };
    d.g().invoke_queue_chosen(2);
    d.settle();
    assert!(lit(), "the run chosen is shown");
    d.g().invoke_queue_chosen(1);
    d.act("reset");
    d.settle();
    assert_eq!((d.g().get_queue_rows().row_count(), lit()), (0, false), "an answer that came late");
    // a run of three hours ago is in the last 8 hours, not in the last one
    let (_, _, log) = d.c.logs().remove(2);
    let before = d.c.history(None).jobs[2].total;
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
    log.log(json!({"verdict": "PASS", "timestamp": now - 3.0 * 3600.0, "tools": [], "cycle_ms": 50.0}), None, "", None);
    d.act("history");
    let h = d.main.more().history.borrow().as_ref().unwrap().clone_strong();
    for (period, more) in [(0, 0), (1, 1), (2, 1), (3, 1), (4, 1)] {
        h.set_period(period);
        h.invoke_refresh();
        d.settle();
        assert_eq!(h.get_jobs().row_data(2).unwrap().cells.row_data(1).unwrap().text, (before + more).to_string().as_str(), "period {period}");
    }
    h.invoke_gone();
    // an operator gets no menu on a job
    d.main.advanced_mode(true);
    d.g().invoke_job_menu_asked(0);
    assert!(d.g().get_job_menu().row_count() > 0);
    d.c.save_all();
    d.act("operator");
    d.answer("Ada");
    d.settle();
    assert!(d.c.view().operator_mode);
    d.g().invoke_job_menu_asked(0);
    assert_eq!(d.g().get_job_menu().row_count(), 0, "Operator Mode");
}
/// The program waits for an editor's question about changed picture settings.
fn ending() {
    let d = Day::new("ending", Some(&cases().join("station")), Arc::new(Settings::in_memory()), no_files());
    let ask = || {
        d.w.window().dispatch_event(WindowEvent::CloseRequested);
        t::until(3.0, || d.editors.borrow().asked.is_some());
        d.settle();
        assert!(d.w.window().is_visible(), "it ended before the answer");
        d.editors.borrow_mut().asked.take().expect("the editors are asked")
    };
    d.editors.borrow_mut().unsaved = true;
    ask()(false);
    d.settle();
    assert!(d.w.window().is_visible() && d.set.get("main_window").is_none(), "Cancel: it stays");
    t::key(d.w.window(), Key::F5);
    d.settle();
    assert!(!d.c.view().queue.all.is_empty(), "and works on");
    // edited while the editor asked: that is asked about too, and Cancel there keeps the program
    let answer = ask();
    d.c.edit("board/top", None, |s| s.insert("note".into(), json!("x")));
    answer(true);
    press(2, 0, 3);
    d.settle();
    assert!(d.w.window().is_visible(), "Cancel: it stays");
    d.c.save_all();
    ask()(true);
    d.settle();
    assert!(!d.w.window().is_visible(), "closed");
}

// ------------------------------------------------------------- commands
/// Answers the question that is open with its n-th button (0: the first) by
/// the keys: Enter for the one Enter means, else Tab up to it and space.
fn press(n: usize, enter: usize, of: usize) {
    assert!(t::until(10.0, || win::modals() > 0), "no question");
    let (before, q) = (win::modals(), t::dialog(460, 220));
    assert_eq!(vs_ui::dialogs::asked().map(|a| a.2.len()), Some(of));
    if n == enter {
        t::key(&q, Key::Return);
    } else {
        for _ in 0..=n {
            t::key(&q, Key::Tab);
        }
        t::type_text(&q, " ");
    }
    t::wait(60);
    assert!(win::modals() < before, "the question stays");
}
type Files = Rc<RefCell<(Option<PathBuf>, Vec<String>)>>;
/// The system's file windows answering with the path in the cell, a little later.
fn answering() -> (Outside, Files) {
    let f = Files::default();
    let on = |what: &'static str| {
        let f = f.clone();
        move |title: &str, start: &Path| {
            let mut f = f.borrow_mut();
            let start = start.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
            f.1.push(format!("{what} {title} {start}"));
            f.0.clone()
        }
    };
    let (open, save, folder, show) = (on("open"), on("save"), on("folder"), on("show"));
    let next = |p: Option<PathBuf>| t::next_files(&p.iter().map(|p| p.to_str().unwrap()).collect::<Vec<_>>());
    (Outside {
        open: Rc::new(move |w, t, s, f, done| { next(open(t, s)); files::ask_open(w, t, s, f, done) }),
        save: Rc::new(move |w, t, s, f, done| { next(save(t, s)); files::ask_save(w, t, s, f, done) }),
        folder: Rc::new(move |w, t, s, done| { next(folder(t, s)); files::ask_folder(w, t, s, done) }),
        show: Rc::new(move |p| drop(show("", p))),
        no_basler,
    }, f)
}
fn commands() {
    let (out, files) = answering();
    let d = Day::new("commands", Some(&cases().join("station")), Arc::new(Settings::in_memory()), out);
    let win = || d.w.window();
    let names = || d.c.view().jobs.iter().map(|j| j.name.clone()).collect::<Vec<_>>();
    let status = || d.g().get_status().to_string();
    d.calls();
    // each row and the window it opens
    for (id, want) in [("settings", "show_settings general"), ("results", "show_settings results"), ("line", "show_communication"), ("posted", "show_posted_items"),
        ("barcode", "show_barcode_settings"), ("live", "show_live_camera -"), ("find", "find_picture"), ("close-editors", "close_editors"), ("open-job:board/top", "open_job board/top")] {
        d.act(id);
        assert_eq!(d.calls(), [want], "{id}");
    }
    d.g().set_job(1);
    for (id, want) in [("job-open", "open_job board/top"), ("job-picture", "picture_settings board/top"), ("job-teach", "train board/top")] {
        d.act(id);
        assert_eq!(d.calls(), [want], "{id}");
    }
    // keys
    d.ctrl("f");
    d.ctrl(",");
    assert_eq!(d.calls(), ["find_picture", "show_settings general"]);
    d.ctrl("2");
    assert_eq!(d.calls(), ["open_job board/top"], "Build opens the job chosen");
    assert!(d.g().get_sidebar(), "the sidebar comes with Build");
    d.ctrl("1");
    assert!(!d.g().get_sidebar(), "and stands aside for Run");
    d.ctrl("3");
    assert!(d.main.more().history.borrow().is_some(), "Ctrl+3");
    let h = d.main.more().history.borrow().as_ref().unwrap().clone_strong();
    h.invoke_gone();
    t::wait(50);
    assert!(d.main.more().history.borrow().is_none() && d.set.get("history_window").is_some(), "its place is kept");
    t::key(win(), Key::F6);
    assert!(d.c.view().continuous, "F6 runs on");
    t::key(win(), Key::F6);
    assert!(!d.c.view().continuous, "and stops");
    d.settle();
    d.ctrl("o");
    assert!(d.main.more().open.borrow().is_some(), "Ctrl+O");
    let o = d.main.more().open.borrow().as_ref().unwrap().clone_strong();
    o.invoke_browse();
    t::wait(100);
    assert_eq!(files.borrow_mut().1.drain(..).count(), 1, "Browse asks for a folder");
    assert!(d.main.more().open.borrow().is_some(), "none chosen, it stays");
    drop(o);
    d.escape();
    assert!(d.main.more().open.borrow().is_none());
    d.act("run-teach");
    assert!(!d.c.view().teach_mode, "not without advanced training");
    d.c.set_advanced_training(true);
    t::wait(1100);
    d.act("run-teach");
    assert!(d.c.view().teach_mode);
    d.calls();
    t::key(win(), Key::F5);
    t::wait(30);
    assert_eq!(d.calls(), ["train "], "Run teaches every job");
    d.act("run-normal");
    // the view
    for id in ["theme-dark", "theme-light"] {
        d.act(id);
        assert_eq!(d.set.theme(), id[6..]);
        assert_eq!(theme::is_dark(), id == "theme-dark");
    }
    d.act("advanced");
    assert!(d.g().get_advanced() && d.g().get_sidebar(), "Advanced mode has its sidebar");
    d.act("sidebar");
    d.act("queue");
    assert!(!d.g().get_sidebar() && !d.g().get_queue());
    d.act("reset-layout");
    assert!(d.g().get_sidebar() && d.g().get_queue());
    d.act("parallel");
    assert!(d.c.view().parallel);
    d.act("parallel");
    d.act("advanced");
    assert!(!d.g().get_advanced() && !d.g().get_sidebar());

    // add, rename, delete in the popup
    let picked: Rc<RefCell<Vec<String>>> = Rc::default();
    let popup = || {
        let p = picked.clone();
        d.main.jobs_popup(win(), (12.0, 60.0), None, Box::new(move |pid| p.borrow_mut().push(pid.into())));
        let w = d.main.more().popup.borrow().as_ref().unwrap().clone_strong();
        t::show(&w, 296, 186, 1.0);
        w
    };
    let p = popup();
    p.invoke_rename("board/top".into());
    t::wait(100);
    assert_eq!(p.get_name(), "Top");
    p.set_name("  Lid ".into());
    t::key(p.window(), Key::Return);
    d.settle();
    assert_eq!(names()[1], "Lid", "Enter renames");
    assert!(d.main.more().popup.borrow().is_some(), "the popup stays");
    p.invoke_rename("board/top".into());
    t::wait(100);
    p.set_name("Not this".into());
    t::key(p.window(), Key::Escape);
    d.settle();
    assert_eq!(names()[1], "Lid", "Escape drops the name");
    t::key(p.window(), Key::Escape);
    t::wait(50);
    assert!(d.main.more().popup.borrow().is_none(), "Escape again closes it");
    let p = popup();
    p.invoke_rename("board/top".into());
    t::wait(100);
    p.set_name("Cover".into());
    p.invoke_pick("board/top".into());
    d.settle();
    assert_eq!((names()[1].as_str(), picked.take()), ("Cover", vec!["board/top".to_string()]), "a name begun is kept when a job is picked");
    let p = popup();
    p.invoke_rename("board/top".into());
    t::wait(100);
    p.set_name("Lid".into());
    p.invoke_left();
    d.settle();
    assert_eq!(names()[1], "Lid", "and by a click elsewhere");
    assert!(d.main.more().popup.borrow().is_none());
    let good = d.root.join("demo_led_panel/good.png");
    d.others.picture.replace(Some(FirstPicture { image: read(&good), extra: Dict::new(), message: "Used".into() }));
    let before = names().len();
    popup().invoke_add();
    d.answer("Extra");
    d.settle();
    assert_eq!((names().len(), names().last().unwrap().as_str()), (before + 1, "Extra"));
    let new = d.c.view().jobs.last().unwrap().pid.clone();
    assert_eq!(picked.take(), [new.clone()], "the job added is the caller's");
    assert_eq!(d.calls(), ["first_picture Add job"]);
    d.act("add-job");
    d.answer("Lid");
    d.settle();
    assert_eq!(names().len(), before + 1, "a name twice is refused");
    d.escape();                                                  // the message
    d.act("add-job");
    d.escape();
    d.settle();
    assert_eq!((names().len(), d.calls().len()), (before + 1, 0), "no name, no job");
    popup().invoke_delete(new.as_str().into());
    press(1, 1, 2);                                              // No is the default
    d.settle();
    assert_eq!((win::modals(), d.main.idle()), (0, true), "No is the end of it");
    assert_eq!(names().len(), before + 1);
    popup().invoke_delete(new.as_str().into());
    press(0, 1, 2);
    d.settle();
    assert_eq!(names().len(), before, "Yes removes it");
    assert!(d.root.join("board/removed").is_dir(), "its folder is kept");

    // undo of the job changed last; what is not saved is asked about
    d.c.edit("board/top", Some("change the note"), |s| s.insert("note".into(), json!("x")));
    t::wait(50);
    let edit = |g: &ui::Main| g.get_menu_bar().iter().find(|r| r.id == "undo").unwrap();
    assert_eq!((edit(&d.g()).text.as_str(), edit(&d.g()).disabled), ("Undo change the note", false));
    assert!(d.g().get_jobs().row_data(1).unwrap().text.ends_with(" *"));
    let note = || d.c.job("board/top").unwrap().spec.get("note").and_then(Value::as_str).map(String::from);
    assert_eq!(note(), Some("x".into()));
    d.ctrl("z");
    assert!(t::until(3.0, || edit(&d.g()).disabled && note().is_none()), "Ctrl+Z: {:?}", edit(&d.g()).text);
    assert!(d.c.view().jobs[1].dirty, "the file still has to be written, as in Python (_step)");
    d.ctrl("y");
    assert!(t::until(3.0, || note() == Some("x".into())), "Ctrl+Y");
    d.act("demo");
    press(2, 0, 3);                                              // Save has the focus: Cancel
    d.settle();
    assert_eq!(d.c.view().app.as_deref(), Some("board"), "Cancel stays");
    d.act("demo");
    press(1, 0, 3);
    d.settle();
    assert_eq!(d.c.view().app.as_deref(), Some("demo_led_panel"), "Discard goes on");
    assert!(!std::fs::read_to_string(d.root.join("board/job.json")).unwrap().contains("\"note\""));

    // packages
    let package = d.root.join("../panel.vsp");
    files.borrow_mut().0 = Some(package.clone());
    d.act("export");
    d.settle();
    assert_eq!(files.borrow_mut().1.drain(..).collect::<Vec<_>>(), ["save Export package demo_led_panel.vsp"]);
    assert!(package.is_file() && status().starts_with("Exported panel.vsp - 1 job(s), "), "{}", status());
    d.act("import");
    d.settle();
    assert_eq!(files.borrow_mut().1.drain(..).collect::<Vec<_>>(), ["open Import package "]);
    let app = d.c.view().app.clone().unwrap();
    assert!(app == "led_panel_rev_c" && d.root.join(&app).is_dir(), "{app}");
    files.borrow_mut().0 = None;
    d.act("import");
    d.settle();
    assert_eq!(d.c.view().app.as_deref(), Some(app.as_str()), "no file, nothing done");

    // a new application, and its name
    d.calls();
    d.act("new");
    d.answer("Fan test");
    d.settle();
    assert_eq!(d.calls(), ["first_picture New application"]);
    let v = d.c.view();
    assert_eq!((v.app_name.as_str(), v.jobs.len()), ("Fan test", 1));
    assert!(d.w.get_caption().contains("Fan test"), "{}", d.w.get_caption());
    d.act("rename-project");
    d.answer("Fan");
    d.settle();
    assert_eq!(d.c.view().app_name, "Fan");

    // Open project: another folder, and one that is none
    files.borrow_mut().0 = Some(d.root.join("board/sides"));
    d.act("open");
    let o = d.main.more().open.borrow().as_ref().unwrap().clone_strong();
    o.invoke_browse();
    t::wait(50);
    assert_eq!(vs_ui::window::modals(), 2, "not a project: said so");
    d.escape();
    files.borrow_mut().0 = Some(d.root.join("board"));
    o.invoke_browse();
    d.settle();
    assert_eq!((d.c.view().app.as_deref(), vs_ui::window::modals()), (Some("board"), 0));
    // the same with Open project closed while the folder window is open, and another command at work then
    files.borrow_mut().0 = Some(d.root.join("demo_led_panel"));
    d.act("open");
    let o = d.main.more().open.borrow().as_ref().unwrap().clone_strong();
    o.invoke_browse();
    o.invoke_cancel();
    drop(o);
    d.settle();
    assert_eq!((d.c.view().app.as_deref(), vs_ui::window::modals()), (Some("demo_led_panel"), 0));
    d.act("open");
    let o = d.main.more().open.borrow().as_ref().unwrap().clone_strong();
    let at = o.get_projects().iter().position(|r| r.text.ends_with("(demo_led_panel)")).unwrap();
    o.set_current(at as i32);
    o.invoke_open();
    d.settle();
    assert_eq!(d.c.view().app.as_deref(), Some("demo_led_panel"));
    d.act("open");
    let o = d.main.more().open.borrow().as_ref().unwrap().clone_strong();
    o.set_current(o.get_projects().iter().position(|r| r.text.ends_with("(board)")).unwrap() as i32);
    o.invoke_open();
    d.settle();

    // the operator
    d.set.set_password("open sesame");
    d.act("operator");
    d.answer("Ada");
    d.settle();
    assert!(d.g().get_operator() && d.c.view().operator_mode);
    d.calls();
    let locked: Vec<String> = d.g().get_menu_bar().iter().filter(|r| r.disabled && !r.separator && r.id != "undo" && r.id != "redo").map(|r| r.id.to_string()).collect();
    assert!(locked.len() > 10 && !locked.contains(&"operator".into()), "{locked:?}");
    for id in locked.iter().map(|s| s.as_str()).chain(["job-open", "job-remove", "job-rename", "open-job:board/top"]) {
        d.act(id);
        assert_eq!((d.calls(), vs_ui::window::modals()), (vec![], 0), "{id} is locked");
    }
    d.ctrl("2");
    assert_eq!((d.calls().len(), d.g().get_sidebar()), (0, false), "no Build");
    d.main.jobs_popup(win(), (12.0, 60.0), None, Box::new(|_| {}));
    assert!(d.main.more().popup.borrow().is_none());
    d.act("operator");
    d.answer("wrong");
    d.settle();
    assert!(d.c.view().operator_mode, "a wrong password");
    d.escape();
    d.act("operator");
    d.answer("open sesame");
    d.settle();
    assert!(!d.c.view().operator_mode && !d.g().get_operator());

    // live test, the report, the help
    d.c.set_source("board/job_1", &json!({"mode": "camera", "camera": 0}), false);
    d.settle();
    d.main.live_test("board/job_1");
    let l = d.main.more().live.borrow().as_ref().unwrap().clone_strong();
    assert!(t::until(20.0, || l.get_rows().row_count() > 0), "the live test inspects: {}", l.get_status());
    l.invoke_done();
    t::wait(50);
    assert!(d.main.more().live.borrow().is_none() && vs_ui::window::modals() == 0);
    d.main.check_installation();
    let r = d.main.more().report.borrow().as_ref().unwrap().clone_strong();
    assert!(t::until(60.0, || r.get_report().lines().count() > 3), "{}", r.get_report());
    t::dialog(640, 480);
    t::save(r.window(), format!("{OUT}/report-light.png"));
    d.escape();
    for id in ["getting-started", "shortcuts", "about"] {
        d.act(id);
        d.escape();
        assert_eq!(vs_ui::window::modals(), 0, "{id}");
    }

    // the end
    d.c.edit("board/top", Some("change the note"), |s| s.insert("note".into(), json!("y")));
    d.act("exit");
    press(2, 0, 3);
    d.settle();
    assert!(win().is_visible() && d.set.get("main_window").is_none(), "Cancel: it stays");
    d.g().set_queue_size(200.0);
    win().dispatch_event(WindowEvent::CloseRequested);
    press(0, 0, 3);
    d.settle();
    assert!(!win().is_visible(), "closed");
    let kept = d.set.get("main_window").unwrap();
    assert_eq!((kept["queue_size"].as_f64(), kept["sidebar"].as_bool()), (Some(200.0), Some(true)), "{kept}");
    let sides = d.root.join("board/sides/top/project.json");
    assert!(std::fs::read_to_string(&sides).unwrap().contains("\"note\""), "Save saved it");
    d.main.act("history");
    assert!(d.main.more().history.borrow().is_none(), "nothing opens after the end");
}
/// The row `id` of a menu that is open with its corner at (x, top).
fn pick(d: &Day, rows: slint::ModelRc<ui::MenuRow>, under: &str, id: &str, x: f32, top: f32) {
    let mut y = top + 7.0;
    for r in rows.iter().filter(|r| r.parent == under) {
        let h = if r.separator { 13.0 } else { 30.0 };
        if r.id == id {
            t::click(d.w.window(), x + 40.0, y + h / 2.0);
            return t::wait(60);
        }
        y += h;
    }
    panic!("no {id} in this menu");
}
/// The station goes on while a button is held down: what is pressed stays, and the click counts.
fn held() {
    use slint::platform::PointerEventButton::Left;
    let (out, _) = answering();
    let d = Day::new("held", Some(&cases().join("station")), Arc::new(Settings::in_memory()), out);
    feed(&d);
    d.settle();
    d.calls();
    // "Parallel" in the menu bar tells that the window was drawn again
    let parallel = || d.g().get_menu_bar().iter().find(|r| r.id == "parallel").unwrap().checked;
    let y = |id: &str| {
        let rows = d.g().get_more();
        let above: f32 = rows.iter().take_while(|r| r.id != id).map(|r| if r.separator { 13.0 } else { 30.0 }).sum();
        58.0 + 7.0 + above + 15.0
    };
    for turn in 0..2 {
        t::click(d.w.window(), 1368.0, 35.0);
        t::wait(60);
        let (y, was) = (y("settings"), parallel());
        t::press(d.w.window(), 1137.0, y, Left);
        d.c.set_parallel(!was);
        assert!(t::until(20.0, || parallel() != was), "drawn again");
        t::release(d.w.window(), 1137.0, y, Left);
        t::wait(60);
        assert_eq!(d.calls(), ["show_settings general"], "a row of More held while the window is drawn, {turn}");
    }
}
/// The same with the mouse: where things are is taken from the pictures.
fn clicks() {
    let (out, files) = answering();
    let d = Day::new("clicks", Some(&cases().join("station")), Arc::new(Settings::in_memory()), out);
    feed(&d);
    d.settle();
    d.calls();
    let at = |x: f32, y: f32| {
        t::click(d.w.window(), x, y);
        t::wait(60);
    };
    let runs = || d.c.view().queue.all.len();
    // the Inspect view
    at(640.0, 35.0);
    d.settle();
    d.save("clicks-run");
    assert_eq!((runs(), d.b().get_title().as_str()), (3, "REJECT"), "Run");
    at(946.0, 362.0);
    assert!(d.b().get_focus() >= 0, "Jump to fault");
    t::wait(400);
    at(946.0, 362.0);
    assert_eq!(d.b().get_focus(), -1, "Whole picture");
    at(1210.0, 560.0);
    assert_eq!(d.b().get_focus(), 1, "the second failed check");
    at(1210.0, 350.0);
    d.settle();
    assert_eq!((runs(), d.b().get_focus()), (6, -1), "Run next board");
    at(300.0, 807.0);
    assert_eq!(d.g().get_queue_row(), 1, "a run chosen in the queue");
    t::key(d.w.window(), Key::F5);
    d.settle();
    assert_eq!((runs(), d.g().get_queue_row()), (9, 4), "the choice follows its run");
    // the queue's x shows when the pointer is on its title
    at(1384.0, 715.0);
    assert!(!d.g().get_queue(), "the queue's x");
    d.act("queue");
    assert!(d.g().get_queue());
    // the bar
    for (x, want) in [(994.0, "show_live_camera -"), (1040.0, "show_barcode_settings"), (1087.0, "find_picture"), (1322.0, "show_settings general")] {
        at(x, 35.0);
        assert_eq!(d.calls(), [want]);
    }
    at(770.0, 35.0);
    assert!(d.c.view().continuous, "Continuous");
    t::wait(50);
    at(770.0, 35.0);
    assert!(!d.c.view().continuous, "and off");
    d.settle();
    at(915.0, 35.0);
    d.escape();                                                  // Add job asks for the name
    // Run's own menu
    let arrow = || at(679.0, 35.0);
    arrow();
    pick(&d, d.g().get_run_menu(), "", "run-teach", 580.0, 58.0);
    assert!(!d.c.view().teach_mode, "grey without advanced training");
    at(300.0, 600.0);                                            // closes it
    d.c.set_advanced_training(true);
    t::wait(1100);
    arrow();
    pick(&d, d.g().get_run_menu(), "", "run-teach", 580.0, 58.0);
    assert!(d.c.view().teach_mode);
    at(640.0, 35.0);
    assert_eq!(d.calls(), ["train "], "Teach model");
    d.act("run-normal");
    // Run | Build | History, and the jobs that come with Build
    at(374.0, 35.0);
    assert_eq!((d.calls(), d.g().get_sidebar()), (vec!["open_job board/job_1".to_string()], true), "Build");
    d.save("clicks-build");
    at(100.0, 161.0);
    assert_eq!(d.g().get_job(), 1, "a job chosen");
    at(100.0, 161.0);
    at(374.0, 35.0);
    assert!(d.calls().iter().all(|c| c == "open_job board/top"), "Build opens the job chosen");
    t::right_click(d.w.window(), 100.0, 161.0);
    t::wait(60);
    d.save("clicks-job-menu");
    pick(&d, d.g().get_job_menu(), "", "job-picture", 100.0, 161.0);
    assert_eq!(d.calls(), ["picture_settings board/top"], "a job's menu");
    at(100.0, 161.0);
    d.calls();
    t::key(d.w.window(), Key::F2);
    d.answer("Lid");
    d.settle();
    assert_eq!(d.c.view().jobs[1].name, "Lid", "F2 in the list");
    at(100.0, 161.0);
    d.calls();
    t::key(d.w.window(), Key::Delete);
    press(1, 1, 2);
    d.settle();
    assert_eq!((d.c.view().jobs.len(), win::modals()), (3, 0), "Delete asks, No is the default");
    at(483.0, 35.0);
    assert!(d.main.more().history.borrow().is_some(), "History");
    let h = d.main.more().history.borrow().as_ref().unwrap().clone_strong();
    d.settle();
    t::show(&h, 1142, 628, 1.0);
    let rows = h.get_jobs().row_count();
    assert_eq!(rows, 3);
    h.set_jobs(Default::default());
    t::click(h.window(), 930.0, 65.0);
    d.settle();
    assert_eq!(h.get_jobs().row_count(), rows, "Refresh");
    let folder = d.root.join("../csv");
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    files.borrow_mut().0 = Some(folder.clone());
    t::click(h.window(), 1058.0, 65.0);
    d.settle();
    assert_eq!(files.borrow_mut().1.drain(..).collect::<Vec<_>>(), ["folder Export history to folder "]);
    assert!(std::fs::read_dir(&folder).unwrap().count() > 0, "Export CSV writes its files");
    t::key(h.window(), Key::Escape);
    t::wait(50);
    assert!(d.main.more().history.borrow().is_none(), "Escape closes it");
    // closed while the folder window is open: the files are written all the same
    std::fs::remove_dir_all(&folder).unwrap();
    std::fs::create_dir_all(&folder).unwrap();
    drop(h);
    d.act("history");
    let h = d.main.more().history.borrow().as_ref().unwrap().clone_strong();
    d.settle();
    h.invoke_export();
    h.invoke_gone();
    drop(h);
    assert!(d.main.more().history.borrow().is_none() && std::fs::read_dir(&folder).unwrap().count() == 0, "the answer comes later");
    d.settle();
    assert_eq!(files.borrow_mut().1.drain(..).count(), 1);
    assert!(std::fs::read_dir(&folder).unwrap().count() > 0, "the answer is kept");
    at(274.0, 35.0);
    assert!(!d.g().get_sidebar(), "Run");
    // More
    let more = |id: &str| {
        at(1368.0, 35.0);
        if id == "about" {
            d.save("clicks-more");
        }
        pick(&d, d.g().get_more(), "", id, 1097.0, 58.0);
    };
    more("settings");
    assert_eq!(d.calls(), ["show_settings general"]);
    more("about");
    assert!(d.main.more().about.borrow().is_some(), "About Vision Station");
    let a = t::dialog(420, 360);
    t::save(&a, format!("{OUT}/about-light.png"));
    theme::apply("dark");
    t::wait(50);
    t::save(&a, format!("{OUT}/about-dark.png"));
    theme::apply("light");
    t::click(&a, 377.0, 329.0);
    t::wait(50);
    assert!(d.main.more().about.borrow().is_none() && win::modals() == 0, "OK closes it");
    more("jobs");
    let p = d.main.more().popup.borrow().as_ref().unwrap().clone_strong();
    t::show(&p, 296, 186, 1.0);
    t::click(p.window(), 229.0, 82.0);
    t::wait(100);
    assert_eq!(p.get_name(), "Lid", "the pencil");
    t::type_text(p.window(), "Top");
    t::key(p.window(), Key::Return);
    d.settle();
    assert_eq!(d.c.view().jobs[1].name, "Top", "typing replaces the name");
    t::click(p.window(), 268.0, 118.0);
    t::wait(100);
    press(1, 1, 2);
    d.settle();
    more("jobs");
    let p = d.main.more().popup.borrow().as_ref().unwrap().clone_strong();
    t::show(&p, 296, 186, 1.0);
    t::click(p.window(), 60.0, 118.0);
    d.settle();
    assert_eq!(d.calls(), ["open_job board/bottom"], "a job of the popup");
    // Open project
    more("open");
    d.main.more().open.borrow().as_ref().unwrap().set_place("Projects in\nhere".into());     // two lines wherever the test runs
    let o = t::dialog(620, 460);
    t::click(&o, 494.0, 434.0);
    t::wait(50);
    assert_eq!(win::modals(), 0, "Cancel");
    more("open");
    d.main.more().open.borrow().as_ref().unwrap().set_place("Projects in\nhere".into());     // two lines wherever the test runs
    let o = t::dialog(620, 460);
    t::click(&o, 100.0, 104.0);
    t::click(&o, 575.0, 434.0);
    d.settle();
    assert_eq!(d.c.view().app.as_deref(), Some("demo_led_panel"), "the project chosen");
    d.c.set_source("demo_led_panel", &json!({"mode": "files", "paths": [d.root.join("demo_led_panel/good.png")]}), false);
    let before = runs();
    t::key(d.w.window(), Key::F5);
    d.settle();
    assert_eq!(runs(), before + 1, "F5 still works after a dialog");
    more("open");
    d.main.more().open.borrow().as_ref().unwrap().set_place("Projects in\nhere".into());     // two lines wherever the test runs
    let o = t::dialog(620, 460);
    t::click(&o, 100.0, 68.0);
    t::key(&o, Key::Return);
    d.settle();
    assert_eq!(d.c.view().app.as_deref(), Some("board"));
    // a board with the mouse
    feed(&d);
    d.c.apply_barcode(&dict(json!({"enabled": true, "prefix": "FIC", "length": 11, "auto_run": true, "one_job_at_a_time": true})));
    d.c.barcode_scanned("FIC12345678");
    d.settle();
    d.save("clicks-board");
    let taken = || d.c.view().board.as_ref().map_or(9, |b| b.done);
    assert_eq!(taken(), 1);
    at(1210.0, 352.0);
    d.settle();
    assert_eq!(taken(), 2, "Capture");
    at(1115.0, 410.0);
    d.settle();
    assert_eq!(taken(), 1, "Undo");
    t::key(d.w.window(), Key::F5);
    d.settle();
    assert_eq!(taken(), 2, "F5 after a click");
    at(1300.0, 410.0);
    press(1, 1, 2);
    d.settle();
    assert!(d.c.view().board.as_ref().unwrap().open && win::modals() == 0, "Cancel board: No");
    at(1300.0, 410.0);
    press(0, 1, 2);
    d.settle();
    assert!(!d.c.view().board.as_ref().unwrap().open, "Cancel board");
    // the same on the page of cards
    d.set.set("inspect/quick", "false");
    t::wait(1100);
    d.c.barcode_scanned("FIC12345679");
    d.settle();
    d.save("clicks-tiles");
    let p = t::picture(d.w.window());
    for (tile, x, y) in [("Job 1", 270, 440), ("Top", 780, 440), ("Bottom", 270, 610)] {
        assert!(p.as_bytes()[(y * p.width() as usize + x) * 3..][..3].iter().any(|c| *c > 40), "the picture of {tile}");
    }
    assert_eq!(taken(), 1);
    at(1290.0, 238.0);
    d.settle();
    assert_eq!(taken(), 2, "Capture Top");
    at(1290.0, 274.0);
    d.settle();
    assert_eq!(taken(), 1, "Undo Top");
    at(1290.0, 238.0);
    d.settle();
    at(1290.0, 238.0);
    d.settle();
    assert!(!d.g().get_board_open(), "the board is done, its buttons gone");
    d.c.apply_barcode(&dict(json!({"enabled": false})));
    d.settle();
    let before = runs();
    t::key(d.w.window(), Key::F5);
    d.settle();
    assert_eq!(runs(), before + 3, "F5 when the button clicked last is gone");
    d.calls();
    d.save("clicks-tiles-2");
    at(985.0, 226.0);
    assert_eq!(d.calls(), ["open_job board/top"], "Edit on a tile");
    // the menu bar
    d.main.advanced_mode(true);
    t::wait(100);
    at(315.0, 14.0);
    d.save("clicks-help");
    pick(&d, d.g().get_menu_bar(), "help", "about", 293.0, 30.0);
    assert!(d.main.more().about.borrow().is_some(), "Help > About Vision Station");
    d.escape();
    at(315.0, 14.0);
    pick(&d, d.g().get_menu_bar(), "help", "check", 293.0, 30.0);
    let r = d.main.more().report.borrow().as_ref().unwrap().clone_strong();
    assert!(t::until(60.0, || r.get_report().lines().count() > 3), "Check installation");
    d.escape();
    // the live test's buttons
    d.c.set_source("board/job_1", &json!({"mode": "camera", "camera": 0}), false);
    d.main.live_test("board/job_1");
    let l = d.main.more().live.borrow().as_ref().unwrap().clone_strong();
    let q = t::dialog(1250, 800);
    assert!(t::until(20.0, || l.get_rows().row_count() > 0));
    t::click(&q, 1122.0, 773.0);
    let count = || l.get_status().split(' ').next().unwrap_or("").parse::<u32>().unwrap_or(0);
    t::until(0.6, || false);
    t::wait(200);
    let still = count();
    t::until(0.6, || false);
    t::wait(200);
    assert!(l.get_paused() && count() == still, "Pause: {}", l.get_status());
    t::click(&q, 1122.0, 773.0);
    assert!(t::until(20.0, || { t::wait(100); count() > still }), "Resume: {}", l.get_status());
    t::click(&q, 1200.0, 773.0);
    t::wait(50);
    assert!(d.main.more().live.borrow().is_none() && win::modals() == 0, "Close");
    // an operator has no Build
    d.main.advanced_mode(false);
    d.act("operator");
    d.answer("Ada");
    d.settle();
    d.calls();
    at(374.0, 35.0);
    assert_eq!((d.calls().len(), d.g().get_sidebar()), (0, false));
    d.main.close();
    d.settle();
}
/// Nothing there yet: the welcome page; and the window as it was left.
fn first_start() {
    let set = Arc::new(Settings::in_memory());
    set.set("main_window", json!({"sidebar": false, "queue": false, "sidebar_size": 300.0, "queue_size": 180.0, "queue_split": 400.0}));
    let d = Day::new("first", None, set, no_files());
    assert_eq!((d.g().get_word().as_str(), d.g().get_has_jobs(), d.g().get_demo()), ("WELCOME", false, false));
    assert_eq!((d.g().get_queue(), d.g().get_sidebar_size(), d.g().get_queue_size(), d.g().get_queue_split()), (false, 300.0, 180.0, 400.0));
    d.calls();
    d.ctrl("2");
    assert_eq!(d.g().get_status(), "Nothing to build yet - start a project from More > New project");
    d.others.picture.replace(Some(FirstPicture { image: Mat::zeros::<u8>(48, 64, 3), extra: Dict::new(), message: String::new() }));
    d.act("new");
    d.answer("Box");
    d.settle();
    assert!(d.g().get_has_jobs() && d.g().get_inspect());
    d.main.advanced_mode(true);
    assert!(!d.g().get_sidebar(), "as it was left");
}
