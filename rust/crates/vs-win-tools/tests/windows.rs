//! The panels and the windows themselves, without a screen: what clicks, keys
//! and dragging do, what they open and ask, a training from its first picture
//! to its end, and pictures of all of them (.check/win-tools/mine) beside
//! Python's (.check/win-tools/looks). Every test runs in a program of its own
//! (window thread, theme, networks and PATH are one per program), three at once.
#![cfg_attr(not(unix), allow(dead_code))]      // the trainings
use serde_json::{json, Value};
use slint::platform::Key;
use slint::{ComponentHandle, Model, Window};
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Condvar, Mutex};
use vs_camera::CameraSettings;
use vs_canvas::display::{Options, Record};
use vs_canvas::types::{Mode, Roi};
use vs_canvas::{p, VisionDisplay};
use vs_cv::Mat;
use vs_engine::training::State;
use vs_shell::Recorder;
use vs_station::source::Camera;
use vs_ui::{dialogs, testing as t, theme, window as win};
use vs_win_tools::train::Session;
use vs_win_tools::*;

mod common;
use common::*;

/// What is wrong is written down and the test goes on: one run shows it all.
static WRONG: Mutex<Vec<String>> = Mutex::new(vec![]);
fn wrong(line: u32, what: String) {
    println!("WRONG line {line}: {what}");
    WRONG.lock().unwrap().push(format!("line {line}: {what}"));
}
macro_rules! assert {
    ($c:expr $(,)?) => { if !$c { wrong(line!(), stringify!($c).into()) } };
    ($c:expr, $($w:tt)+) => { if !$c { wrong(line!(), format!($($w)+)) } };
}
macro_rules! assert_eq {
    ($a:expr, $b:expr $(, $($w:tt)*)?) => { match (&$a, &$b) { (a, b) => if *a != *b { wrong(line!(), format!("{a:?}, not {b:?} {}", String::new() $(+ &format!($($w)*))?)) } } };
}

fn dir() -> PathBuf {
    cases("VS_TOOLS_CASES", "win-tools")
}
fn save(w: &Window, name: &str, mode: &str) {
    t::save(w, dir().join(format!("mine/{name}-{mode}.png")));
}

// --------------------------------------------------- a camera, an editor
/// Its picture at once, always the same.
struct Eye(Mat, CameraSettings);
impl Camera for Eye {
    fn backend(&self) -> Option<String> {
        Some("pylon".into())
    }
    fn is_alive(&self) -> bool {
        true
    }
    fn last_error(&self) -> String {
        String::new()
    }
    fn model(&self) -> String {
        "a2A1920-51gcPRO".into()
    }
    fn get_frame(&self) -> Option<Mat> {
        Some(self.0.clone())
    }
    fn frame_after(&self, _: usize, _: f64) -> Option<Mat> {
        Some(self.0.clone())
    }
    fn frame_at_exposure(&self, _: Option<f64>, _: usize, _: f64, _: Option<f64>) -> Option<Mat> {
        std::thread::sleep(std::time::Duration::from_millis(20));
        Some(self.0.clone())
    }
    fn settings(&self) -> CameraSettings {
        self.1.clone()
    }
    fn update_settings(&self, _: &CameraSettings) {}
    fn stop(&self) {}
}
fn bench(spec: Value, picture: &Mat) -> Bench {
    bench_of("a", spec, picture)
}
fn bench_of(id: &str, spec: Value, picture: &Mat) -> Bench {
    bench_with(id, spec, picture, false)
}
/// twice: job "a" and its copy "b".
fn bench_with(id: &str, spec: Value, picture: &Mat, twice: bool) -> Bench {
    let seen = picture.clone();
    let b = Bench::of(id, spec, Some(picture), move |s| {
        if twice {
            let app = s.root.join("app");
            copy(&app.join("sides/a"), &app.join("sides/b"));
            std::fs::write(app.join("job.json"), json!({"name": "App", "sides": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}]}).to_string()).unwrap();
        }
        s.start_camera = Arc::new(move |_, _| Arc::new(Eye(seen.clone(), CameraSettings::default())));
    });
    light_on(&b, &json!(128));
    b
}

/// The job editor's window, as far as a panel goes.
struct Ed {
    b: Bench,
    ui: PanelsWindow,
    d: VisionDisplay,
    hook: RefCell<Option<Box<dyn FnOnce(Roi)>>>,
    panel: RefCell<Option<Rc<dyn SidePanel>>>,
    said: RefCell<Vec<String>>,
    closed: Cell<usize>,
    pid: RefCell<String>,
}
mod types {
    pub use vs_win_tools::{DisplayBars, DisplayPlaces, DisplayRead, DisplaySizes, Displays, MenuRow};
}
impl Ed {
    fn new(b: Bench, picture: &Mat) -> Rc<Ed> {
        let ui = PanelsWindow::new().unwrap();
        vs_ui::follow_theme!(ui, vs_win_tools::Theme);
        let hub = vs_canvas::displays!(ui, types);
        t::show(&ui, 1100, 720, 1.0);
        let d = hub.display(0, Options::default());
        d.edit(|v| v.set_records(vec![Record::new("Teach picture", Some(picture.clone()), vec![])], None));
        t::wait(50);
        let ed = Rc::new(Ed { b, ui, d, hook: RefCell::default(), panel: RefCell::default(), said: RefCell::default(), closed: Cell::new(0), pid: RefCell::new(PID.into()) });
        let me = Rc::downgrade(&ed);
        ed.d.on_event(move |e| {
            let Some(me) = me.upgrade() else { return };
            if let vs_canvas::types::Event::ShapeDrawn(vs_canvas::types::Drawn::Rect(r)) = e {
                let then = me.hook.borrow_mut().take();
                me.d.edit(|v| v.choose_tool(Mode::Select));
                return then.expect("nobody asked for a box")(*r);
            }
            let panel = me.panel.borrow().clone();
            let _ = panel.is_some_and(|x| x.on_canvas(e));
        });
        ed
    }
    fn w(&self) -> &Window {
        self.ui.window()
    }
    /// Where a point of the picture is in the window.
    fn at(&self, x: f64, y: f64) -> (f32, f32) {
        self.d.edit(|v| {
            let (l, t, ..) = v.canvas.viewport();
            let q = v.canvas.from_picture(p(x, y));
            (l as f32 + q.x.round() as f32, t as f32 + q.y.round() as f32)
        })
    }
}
impl Host for Ed {
    fn controller(&self) -> vs_station::Controller {
        self.b.c.clone()
    }
    fn pid(&self) -> String {
        self.pid.borrow().clone()
    }
    fn with_window(&self, f: &mut dyn FnMut(&Window)) {
        f(self.ui.window());
    }
    fn canvas(&self, f: &mut dyn FnMut(&mut vs_canvas::Canvas)) {
        self.d.edit(|v| f(&mut v.canvas));
    }
    fn draw_box(&self, then: Box<dyn FnOnce(Roi)>) {
        *self.hook.borrow_mut() = Some(then);
        self.d.edit(|v| v.choose_tool(Mode::DrawRect));
    }
    fn draw_no_box(&self) {
        if self.hook.take().is_some() {
            self.d.edit(|v| v.choose_tool(Mode::Select));
        }
    }
    fn show_live(&self, picture: Option<&Mat>) {
        if let Some(m) = picture {
            self.d.edit(|v| v.set_records(vec![Record::new("Live camera", Some(m.clone()), vec![])], None));
        }
    }
    fn set_reference(&self, picture: &Mat) -> bool {
        self.b.c.set_reference(PID, picture, false)
    }
    fn ai_reference(&self, done: Box<dyn FnOnce(bool)>) {
        done(false);
    }
    fn status(&self, text: &str, _: u64) {
        self.said.borrow_mut().push(text.into());
    }
    fn closed(&self) {
        self.closed.set(self.closed.get() + 1);
        self.ui.set_side(0);
        let old = self.panel.take();
        win::later(0, move || drop(old));
    }
}

// --------------------------------------------------------------- Find parts
fn find_parts(mode: &str, board: &Mat) {
    for (kind, name) in [(Kind::Parts, "parts"), (Kind::Text, "text")] {
        let ed = Ed::new(bench(json!({}), board), board);
        let host: Rc<dyn Host> = ed.clone();
        let panel: Rc<FindParts> = find_parts!(ed.ui, host.clone(), kind, vs_win_tools);
        *ed.panel.borrow_mut() = Some(panel.clone());
        ed.ui.set_side(1);
        t::wait(50);
        save(ed.w(), &format!("{name}-empty"), mode);
        panel.find();
        assert!(t::until(120.0, || !panel.busy()));
        if panel.view().rows.len() > 1 {
            panel.select_row(1);
        }
        if panel.view().rows.len() > 2 {
            panel.click_row(2);
        }
        t::wait(50);
        save(ed.w(), name, mode);
        if (kind, mode) == (Kind::Parts, "light") {
            hands_on_parts(&ed, &panel);
        }
        ed.ui.hide().unwrap();
    }
}

/// Mouse and keys on the panel, the row and button places as in parts-light.png.
fn hands_on_parts(ed: &Rc<Ed>, panel: &Rc<FindParts>) {
    let w = ed.w();
    let (found, name) = (740.0, 880.0);
    let y = |row: usize| 356.0 + 34.0 * row as f32;
    let kept = |i: usize| panel.view().rows[i].kept;
    let pause = || t::wait(700);                       // the next click is not a double click
    panel.keep_all(true);
    pause();
    t::click(w, found, y(1));
    assert_eq!((kept(1), panel.view().selected), (false, Some(1)), "a click on a row drops its parts");
    pause();
    t::click(w, found, y(1));
    assert!(kept(1), "and takes them back");
    pause();
    // a double click on the name writes in it and leaves the parts as they were
    t::click(w, name, y(3));
    t::click(w, name, y(3));
    t::wait(30);
    save(w, "parts-typing", "light");
    t::type_text(w, "conn");
    t::key(w, Key::Return);
    assert_eq!((panel.view().rows[3].name.as_str(), kept(3)), ("conn", true));
    pause();
    t::key(w, Key::DownArrow);
    assert_eq!(panel.view().selected, Some(4));
    t::key(w, Key::UpArrow);
    t::key(w, Key::UpArrow);
    assert_eq!(panel.view().selected, Some(2));
    t::key(w, Key::F2);
    t::type_text(w, "cap");
    t::key(w, Key::Return);
    assert_eq!(panel.view().rows[2].name, "cap");
    // Escape while typing gives the typing up, not the panel
    t::key(w, Key::F2);
    t::type_text(w, "zz");
    t::key(w, Key::Escape);
    t::wait(30);
    assert_eq!((panel.view().rows[2].name.as_str(), ed.closed.get()), ("cap", 0));
    // a click on a box on the picture drops that one part; dragged, it moves
    let ids = panel.boxes().0;
    let look = |id: u64| ed.d.edit(|v| v.canvas.extra_box(id).map(|b| (b.rect, b.pen.dashed)).unwrap());
    let (one, (r, dashed)) = ids.iter().map(|id| (*id, look(*id))).find(|(_, (r, _))| (320.0..335.0).contains(&r.x) && r.y > 80.0 && r.y < 110.0).expect("the capacitor on the right");
    assert!(!dashed);
    let at = ed.at(r.x + r.w / 2.0, r.y + r.h / 2.0);
    t::click(w, at.0, at.1);
    assert!(look(one).1, "dropped");
    pause();
    t::click(w, at.0, at.1);
    assert!(!look(one).1);
    pause();
    let to = ed.at(r.x + r.w / 2.0 + 12.0, r.y + r.h / 2.0 + 20.0);
    t::drag(w, at, to);
    let now = look(one).0;
    assert!((now.x - r.x - 12.0).abs() <= 1.5 && (now.y - r.y - 20.0).abs() <= 1.5 && now.w == r.w, "{r:?} {now:?}");
    assert!(t::until(20.0, || !panel.busy()));
    // the buttons below
    save(w, "parts-dragged", "light");
    t::click(w, 775.0, 693.0);
    // as in Python the types keep their ticks: every part is dropped, not its type
    assert!(ids.iter().all(|i| look(*i).1) && !panel.view().can_add, "Drop all");
    t::click(w, 695.0, 693.0);
    assert!(!ids.iter().any(|i| look(*i).1) && panel.view().can_add, "Keep all");
    // an area drawn with the mouse
    t::click(w, 903.0, 105.0);
    assert_eq!(panel.view().status, "Drag a box round the area to search on the picture.");
    t::drag(w, ed.at(60.0, 50.0), ed.at(300.0, 220.0));
    let v = panel.view();
    let size: Vec<i64> = v.area.split(|c: char| !c.is_ascii_digit()).filter_map(|n| n.parse().ok()).collect();
    assert!((size[0] - 240).abs() <= 2 && (size[1] - 170).abs() <= 2 && v.can_turn, "{}", v.area);
    save(w, "parts-area", "light");
    t::click(w, 1025.0, 105.0);
    assert_eq!(panel.view().area, "Area: the whole picture");
    // the checks
    t::click(w, 1000.0, 693.0);
    let n = list(&ed.b.job().spec["tools"]).len();
    assert!(n > 0 && panel.view().status.starts_with(&format!("Added {n} ")), "{n}: {}", panel.view().status);
    assert!(ed.said.borrow()[0].starts_with(&format!("Added {n} ")));
    t::key(w, Key::Escape);
    t::wait(30);
    assert_eq!((ed.closed.get(), ed.ui.get_side(), ed.panel.borrow().is_none()), (1, 0, true), "Escape closes the panel");
}

// ------------------------------------------------------------ Picture settings
const CAMERA_JOB: &str = r#"{"light_level": 128, "camera_exposure_ms": 20.0,
    "image_source": {"mode": "camera", "paths": [], "folder": "", "camera": 0, "colour": {"black": 12, "white": 230, "saturation": 1.35}}}"#;
fn picture_settings_window(mode: &str, board: &Mat) {
    let ed = Ed::new(bench(serde_json::from_str(CAMERA_JOB).unwrap(), board), board);
    let host: Rc<dyn Host> = ed.clone();
    let panel: Rc<PictureSettings> = picture_settings!(ed.ui, host.clone(), vs_win_tools);
    *ed.panel.borrow_mut() = Some(panel.clone());
    ed.ui.set_side(2);
    assert!(t::until(5.0, || panel.view().stats.starts_with("Live: ")), "{}", panel.view().stats);
    t::wait(50);
    save(ed.w(), "picture", mode);
    // "Clearer picture" off; Close keeps the recipe, Save asks and changes it
    t::click(ed.w(), 662.0, 214.0);
    assert!(!panel.view().clear && panel.changed());
    let before = ed.b.job().spec.clone();
    if mode == "dark" {
        t::click(ed.w(), 687.0, 695.0);
        assert!(dialogs::asked().is_none(), "Close does not ask");
    } else {
        t::click(ed.w(), 1055.0, 695.0);
        let (_, words, buttons) = dialogs::asked().expect("Save asks about the reference");
        assert!(words.starts_with("The good reference picture was taken with the old settings"));
        assert_eq!(buttons, ["Yes", "No", "Cancel"]);
        dialogs::answer("Cancel");
        t::wait(30);
        assert!(panel.is_open() && ed.b.job().spec == before);
        t::click(ed.w(), 1055.0, 695.0);
        dialogs::answer("No");
    }
    assert!(t::until(8.0, || ed.closed.get() == 1));
    let source = &ed.b.job().spec["image_source"];
    assert_eq!(source["colour"].is_null(), mode == "light", "{source}");
    ed.ui.hide().unwrap();
}
/// When Picture settings may not open, and what it says.
fn refusals(board: &Mat) {
    let camera: Value = serde_json::from_str(CAMERA_JOB).unwrap();
    let may = |ed: &Rc<Ed>| {
        let host: Rc<dyn Host> = ed.clone();
        let said = Rc::new(Cell::new(None));
        let to = said.clone();
        may_set_picture(&host, move |yes| to.set(Some(yes)));
        said
    };
    let told = |text: &str| {
        let (title, words, buttons) = dialogs::asked().expect("it says why not");
        assert_eq!((title.as_str(), words.as_str(), buttons), ("Picture settings", text, vec!["OK".to_string()]));
        dialogs::answer("OK");
        t::wait(30);
        assert!(dialogs::asked().is_none());
    };
    // a job without a camera
    let ed = Ed::new(bench(json!({"image_source": {"mode": "folder", "paths": [], "folder": "", "camera": 0}}), board), board);
    assert_eq!(may(&ed).get(), Some(false));
    told("This job does not take its picture from the camera - set its Image Source to the camera first.");
    ed.ui.hide().unwrap();
    // an inspection runs
    let ed = Ed::new(bench(camera.clone(), board), board);
    ed.b.c.start_continuous(None);
    assert!(t::until(8.0, || ed.b.c.view().running), "it runs");
    assert_eq!(may(&ed).get(), Some(false));
    told("Stop the inspection first.");
    ed.b.c.stop();
    assert!(t::until(8.0, || !ed.b.c.view().running), "it stops");
    // free; its own panel open already; another job's panel open, changed: kept, then let go
    assert_eq!(may(&ed).get(), Some(true));
    let host: Rc<dyn Host> = ed.clone();
    let panel: Rc<PictureSettings> = picture_settings!(ed.ui, host, vs_win_tools);
    *ed.panel.borrow_mut() = Some(panel.clone());
    assert_eq!(may(&ed).get(), Some(true));
    let other = Ed::new(bench_of("b", camera, board), board);
    *other.pid.borrow_mut() = "app/b".into();
    assert!(t::until(5.0, || panel.view().stats.starts_with("Live: ")));
    panel.set_ms(33.0);
    let said = may(&other);
    let (_, words, buttons) = dialogs::asked().expect("changed: it asks");
    assert!(words.starts_with("Save the changed pic"), "{words}");
    assert_eq!(buttons, ["Save", "Discard", "Cancel"]);
    dialogs::answer("Cancel");
    t::wait(30);
    assert_eq!((said.get(), ed.closed.get(), panel.is_open()), (Some(false), 0, true));
    let said = may(&other);
    dialogs::answer("Discard");
    assert!(t::until(8.0, || said.get().is_some()));
    assert_eq!((said.get(), panel.is_open()), (Some(true), false));
    assert!(t::until(8.0, || ed.closed.get() == 1));
    assert_eq!(ed.b.job().spec["camera_exposure_ms"], 20.0);
    ed.ui.hide().unwrap();
    other.ui.hide().unwrap();
}

// ------------------------------------------------- Live Camera, Find picture
fn live_ui(w: &LiveCamera) -> LiveWindow {
    let mut ui = None;
    w.with(|u, _| ui = Some(u.clone_strong()));
    ui.unwrap()
}
fn find_ui_open(w: &FindPicture) -> Option<FindWindow> {
    let mut ui = None;
    w.with(|u, _| ui = Some(u.clone_strong()));
    ui
}
fn now(w: &Train) -> Option<vs_win_tools::train::View> {
    let mut v = None;
    w.with(|_, t| v = Some(t.view()));
    v
}
fn live_camera(mode: &str, board: &Mat) {
    let b = bench(json!({}), board);
    let shell = Recorder::install(b.c.clone());
    let live = LiveCamera::default();
    live.show(None);
    let ui = live_ui(&live);
    t::show(&ui, 1100, 760, 1.0);
    live.with(|_, l| {
        assert!(t::until(8.0, || l.settled() && l.view().status.contains("brightness")), "{}", l.view().status);
        l.switch_light(true);
        assert!(t::until(5.0, || l.settled()));
    });
    t::wait(50);
    save(ui.window(), "live", mode);
    // pause, light and the settings with the mouse
    t::click(ui.window(), 971.0, 29.0);
    live.with(|_, l| assert!(l.view().paused));
    save(ui.window(), "live-paused", mode);
    t::click(ui.window(), 971.0, 29.0);
    live.with(|_, l| assert!(!l.view().paused));
    t::click(ui.window(), 1060.0, 310.0);
    live.with(|_, l| assert!(t::until(5.0, || l.settled() && !l.view().lit) && b.c.light().lit() == Some(false), "the switch"));
    t::click(ui.window(), 1067.0, 29.0);
    assert_eq!(shell.take(), ["show_settings camera"]);
    live.show(Some(3));
    live.with(|_, l| assert_eq!(l.view().index, 3));
    live.close();
    t::wait(30);
    // closed while the file window is open: the picture is saved all the same
    live.show(None);
    live.with(|_, l| assert!(t::until(8.0, || l.settled() && l.view().status.contains("brightness"))));
    let file = forge().join("saved-late.png");
    let _ = std::fs::remove_file(&file);
    t::next_files(&[file.to_str().unwrap()]);
    let ui = live_ui(&live);
    ui.invoke_save();
    live.close();
    drop(ui);
    assert!(!file.exists(), "the answer comes later");
    assert!(t::until(8.0, || file.is_file()), "the answer is kept");
}
fn find_picture(mode: &str, board: &Mat) {
    let b = Bench::new(json!({}), Some(board), |s| {
        let mut d = s.settings.results();
        d.insert("folder".into(), json!(dir().join("find/results").display().to_string()));
        s.settings.save_results(&d);
    });
    let _shell = Recorder::install(b.c.clone());
    let find = FindPicture::default();
    find.show();
    let ui = find_ui_open(&find).unwrap();
    t::show(&ui, 1100, 680, 1.0);
    println!("folders {:?}", b.c.picture_folders());
    assert!(t::until(10.0, || ui.get_rows().row_count() > 0), "it lists {:?}", b.c.picture_folders());
    ui.invoke_chosen(1);
    assert!(t::until(10.0, || ui.get_has_preview()));
    save(ui.window(), "find", mode);
    // typed into the box that is ready, Down into the list, Up, Escape closes
    t::type_text(ui.window(), "SN1001");
    assert!(t::until(5.0, || ui.get_rows().iter().all(|r| r.cells.row_data(0).unwrap().text == "SN1001") && ui.get_rows().row_count() > 1));
    t::key(ui.window(), Key::DownArrow);
    assert_eq!(ui.get_current(), 0);
    t::key(ui.window(), Key::DownArrow);
    assert_eq!(ui.get_current(), 1);
    assert!(t::until(5.0, || ui.get_path().contains("SN1001")));
    t::key(ui.window(), Key::Escape);
    t::wait(50);
    assert!(find_ui_open(&find).is_none(), "Escape closes it");
}

// ----------------------------------------------------------- advanced training
struct Shown(Rc<RefCell<State>>, bool, Rc<RefCell<Vec<String>>>);
impl Session for Shown {
    fn state(&self) -> State {
        self.0.borrow().clone()
    }
    fn rounds(&self) -> bool {
        self.1
    }
    fn take_round(&self) -> bool {
        self.2.borrow_mut().push("take".into());
        true
    }
    fn finish_capture(&self, keep: Option<bool>) -> bool {
        self.2.borrow_mut().push(format!("train {keep:?}"));
        true
    }
    fn cancel(&self) -> bool {
        self.2.borrow_mut().push("cancel".into());
        true
    }
    fn finish(self: Box<Self>) -> &'static str {
        "ok"
    }
}
fn training_pictures(mode: &str, board: &Mat) {
    let b = bench(json!({}), board);
    let _shell = Recorder::install(b.c.clone());
    let base = || State {
        stage: "capture", progress: 0.0, message: "Taking pictures".into(), detail: "4 of 12 pictures".into(), eta: None, done: false, ok: false, cancelled: false, error: None, result: None,
        can_cancel: true, waiting: true, taken: 6, earlier: 30, last_picture: Some(dir().join("looks/board.png")), epoch: 0, epochs: 0, round: 0,
    };
    let result = json!({"metrics": {"precision": 0.987, "recall": 1.0, "map50": 0.9949}, "validation": {"found_share": 0.75, "missing_tried": 12, "missing_caught": 11}, "learned": 7, "checks": 9,
        "pictures": 18, "seconds": 312.7, "skipped": {"b_1": "too small"}, "not_learned": ["a_1"], "failing": {"text_1": "NG"}});
    for (name, rounds, s, h) in [
        ("train-pictures", true, base(), 600),
        ("train-teaching", false, State { waiting: false, stage: "train", progress: 0.5, message: "Teaching - round 3 of 40".into(), eta: Some(95.0), ..base() }, 284),
        ("train-done", true, State { done: true, ok: true, progress: 1.0, stage: "check", waiting: false, result: Some(result), ..base() }, 478),
    ] {
        let (train, calls, s) = (Train::default(), Rc::new(RefCell::new(vec![])), Rc::new(RefCell::new(s)));
        train.play(PID, "Side A", Box::new(Shown(s.clone(), rounds, calls.clone())));
        t::wait(600);
        assert_eq!(win::modals(), 1);
        let w = t::dialog(560, h);
        t::wait(50);
        save(&w, name, mode);
        if name == "train-pictures" {
            t::click(&w, 38.0, 480.0);                 // not on the earlier pictures
            t::click(&w, 457.0, 511.0);
            t::wait(600);
            t::click(&w, 290.0, 511.0);
            assert_eq!(*calls.borrow(), ["take", "train Some(false)"]);
            // the button that had the focus goes, and a question closes: Escape still asks
            (s.borrow_mut().stage, s.borrow_mut().waiting) = ("train", false);
            t::wait(600);
            for button in ["No", "Yes"] {
                t::key(&w, Key::Escape);
                assert_eq!(dialogs::asked().map(|q| q.0), Some("Cancel advanced training".to_string()), "before {button}");
                if dialogs::asked().is_some() {
                    dialogs::answer(button);
                }
                t::wait(50);
            }
            assert_eq!(calls.borrow().last().map(String::as_str), Some("cancel"));
        }
        train.close();
        t::wait(50);
        assert_eq!(win::modals(), 0);
    }
}
/// This program's own folder: its library, and for `Train::start` with the real station and engine the trainer (tools/fake_vforge.sh).
fn forge() -> PathBuf {
    std::env::temp_dir().join(format!("vs-win-tools-forge-{}", std::process::id()))
}
/// A graphics card, as its driver's program tells of it: without one nothing is taught.
fn a_card() {
    let smi = forge().join("nvidia-smi");
    std::fs::create_dir_all(forge()).unwrap();
    std::fs::write(&smi, "#!/bin/sh\necho 'NVIDIA Pretend, 12288, 591.44'\n").unwrap();
    #[cfg(unix)]
    std::fs::set_permissions(&smi, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let path = std::env::var("PATH").unwrap();
    unsafe { std::env::set_var("PATH", format!("{}:{path}", forge().display())) };
}
/// A training on a busy machine.
const LONG: f64 = 240.0;
/// How long each step took.
fn step(what: &str) {
    thread_local!(static AT: Cell<Option<std::time::Instant>> = const { Cell::new(None) });
    println!("{what} after {:.1} s", AT.replace(Some(std::time::Instant::now())).map_or(0.0, |t| t.elapsed().as_secs_f64()));
}
/// The trainer's program, its cases and what makes a job of them.
struct Trainer {
    from: PathBuf,
    spec: Value,
    good: Mat,
}
fn trainer() -> Trainer {
    let from = cases("VS_TRAIN_CASES", "train");
    let forge = forge();
    std::fs::copy(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/fake_vforge.sh"), forge.join("vforge")).unwrap();
    std::fs::copy(from.join("net.onnx"), forge.join("net.onnx")).unwrap();
    unsafe { std::env::set_var("VS_FORGE", forge.join("vforge")) };
    let case = lines(&from.join("training-first.jsonl")).swap_remove(0);
    let good = read(&from.join("ref.png"));
    let mut spec = case["spec"].clone();
    for k in ["name", "id"] {
        spec.as_object_mut().unwrap().shift_remove(k);
    }
    spec["light_level"] = json!(128);
    Trainer { from, spec, good }
}
impl Trainer {
    fn job(&self, mode: &str, twice: bool) -> Bench {
        let mut spec = self.spec.clone();
        spec["image_source"] = json!({"mode": mode, "paths": [self.from.join("a.png")], "folder": "", "camera": 0});
        let b = bench_with("a", spec, &self.good, twice);
        b.c.settings().set("advanced_training/use", true);
        b
    }
}
/// What the trainer does from now on.
fn does(words: &str) {
    std::fs::write(forge().join("args.txt"), "").unwrap();
    std::fs::write(forge().join("mode"), format!("{words}\n")).unwrap();
}
/// A camera job, in rounds: two rounds taken, trained, tested live after OK.
fn training_in_rounds() {
    let tr = trainer();
    does("good");
    let b = tr.job("camera", false);
    let shell = Recorder::install(b.c.clone());
    let train = Train::default();
    train.start(Some(PID));
    assert!(train.busy(), "{:?}", b.said.lock().unwrap());
    assert!(t::until(20.0, || now(&train).is_some_and(|v| v.can_take && !v.can_train)), "it waits for the first round: {:?}", b.said.lock().unwrap());
    let v = now(&train).unwrap();
    assert!(v.rounds && !v.can_train, "nothing to train on yet");
    for n in [5, 10] {
        train.with(|ui, _| ui.invoke_take());
        assert!(t::until(30.0, || now(&train).is_some_and(|v| v.can_take && v.train == format!("Train now ({n} pictures)") && v.thumb.is_some())), "round of {n}: {}", now(&train).unwrap().train);
    }
    train.with(|ui, _| ui.invoke_train());
    assert!(t::until(LONG, || now(&train).is_some_and(|v| !v.ok.is_empty())), "it ends");
    let v = now(&train).unwrap();
    println!("trained: {} {:?} {}", v.title, v.results, v.extra);
    assert_eq!((v.title, v.ok, v.test), ("Training completed", "OK", true));
    save(&t::dialog(560, 620), "train-real", "light");
    train.with(|ui, _| ui.invoke_test());
    assert!(t::until(10.0, || !train.busy()));
    assert_eq!(win::modals(), 0);
    let model = b.root.join("app/sides/a/advanced/model.json");
    assert!(model.is_file());
    assert_eq!(b.job().spec["advanced"]["trained"], true, "the job in the station knows");
    assert!(b.said.lock().unwrap().iter().any(|s| s == "A: advanced model trained and in use"));
    assert!(shell.take().iter().any(|c| c == &format!("live_test {PID}")));
}
/// Every job, cancelled, then one that fails, then begun again, all with one `Train`.
fn training_stopped() {
    let (tr, forge, train) = (trainer(), forge(), Train::default());
    // 1. the first cancelled while its trainer runs: asked first, everything undone, the second not begun
    step("begin");
    does("sleeps");
    let b = tr.job("images", true);
    let _shell = Recorder::install(b.c.clone());
    train.start(None);
    assert!(t::until(LONG, || forge.join("pid").is_file()), "the trainer runs: {:?}", b.said.lock().unwrap());
    let w = t::dialog(560, 300);
    t::key(&w, Key::Escape);
    let (title, _, buttons) = dialogs::asked().expect("it asks");
    assert_eq!((title.as_str(), buttons), ("Cancel advanced training", vec!["Yes".to_string(), "No".to_string()]));
    dialogs::answer("No");
    t::wait(50);
    assert!(train.busy() && !now(&train).unwrap().stage.starts_with("Cancelling"));
    t::key(&w, Key::Escape);
    dialogs::answer("Yes");
    t::wait(600);
    assert!(t::until(20.0, || now(&train).is_none_or(|v| !v.ok.is_empty())), "it stops");
    if let Some(v) = now(&train) {
        assert_eq!((v.title, v.ok), ("Advanced training stopped", "Close"));
        train.with(|ui, _| ui.invoke_ok());
    }
    assert!(t::until(10.0, || !train.busy()));
    assert!(!b.root.join("app/sides/a/advanced/model.json").exists());
    assert!(b.said.lock().unwrap().iter().any(|s| s == "A: advanced training cancelled - the job runs with its classic checks"), "{:?}", b.said.lock().unwrap());
    // 2. the trainer fails
    step("cancelled");
    does("error");
    train.start(Some(PID));
    assert!(t::until(LONG, || now(&train).is_some_and(|v| !v.ok.is_empty())));
    let v = now(&train).unwrap();
    println!("failed: {} | {} | {}", v.title, v.stage, v.detail);
    assert_eq!((v.title, v.ok, v.test), ("Advanced training stopped", "Close", false));
    train.with(|ui, _| ui.invoke_ok());
    assert!(t::until(10.0, || !train.busy()));
    // 3. another can begin after it, and is cancelled before its trainer runs
    step("failed");
    does("sleeps");
    let _ = std::fs::remove_file(forge.join("pid"));
    train.start(None);
    assert!(t::until(20.0, || now(&train).is_some_and(|v| v.ok.is_empty())), "it begins: {:?}", b.said.lock().unwrap());
    t::wait(100);
    t::key(&t::dialog(560, 300), Key::Escape);
    dialogs::answer("Yes");
    assert!(t::until(LONG, || now(&train).is_none_or(|v| !v.ok.is_empty())), "it stops");
    if now(&train).is_some() {
        train.with(|ui, _| ui.invoke_ok());
    }
    assert!(t::until(10.0, || !train.busy()));
    assert!(!forge.join("pid").exists() && !b.root.join("app/sides/a/advanced/model.json").exists());
    step("begun again");
}
/// Every job to the end, one after the other.
fn training_every_job() {
    let (tr, train) = (trainer(), Train::default());
    step("begin");
    does("good");
    let b = tr.job("images", true);
    let _shell = Recorder::install(b.c.clone());
    train.start(None);
    for (name, id) in [("A", "a"), ("B", "b")] {
        step(name);
        assert!(t::until(LONG, || now(&train).is_some_and(|v| !v.ok.is_empty())), "{name}: {:?}", b.said.lock().unwrap());
        assert_eq!(now(&train).unwrap().title, "Training completed");
        train.with(|ui, _| assert_eq!(ui.get_job(), format!("Job: {name}")));
        train.with(|ui, _| ui.invoke_ok());
        assert!(t::until(20.0, || now(&train).is_none_or(|v| v.ok.is_empty())));
        assert!(b.root.join(format!("app/sides/{id}/advanced/model.json")).is_file());
    }
    step("both");
    assert!(t::until(10.0, || !train.busy()));
}

/// Runs the test `name` in a program of its own, at most three at once.
fn alone(name: &str, part: impl FnOnce(&Mat)) {
    if std::env::var("VS_ALONE").is_ok_and(|v| v == name) {
        here(part);
        println!("ALL RIGHT");
        // at once: the networks may still be starting on their thread, and their library does not outlive the end of a program then
        extern "C" {
            fn _exit(code: i32) -> !;
        }
        unsafe { _exit(0) }
    }
    static FREE: (Mutex<usize>, Condvar) = (Mutex::new(3), Condvar::new());
    *FREE.1.wait_while(FREE.0.lock().unwrap(), |n| *n == 0).unwrap() -= 1;
    let t = std::time::Instant::now();
    let o = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", name, "--nocapture"]).env("VS_ALONE", name).output().unwrap();
    *FREE.0.lock().unwrap() += 1;
    FREE.1.notify_one();
    let said = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    println!("---- {name}, {:.0} s\n{said}", t.elapsed().as_secs_f64());
    std::assert!(o.status.success() && said.contains("ALL RIGHT"), "{name}: {}", o.status);
}
fn here(part: impl FnOnce(&Mat)) {
    a_card();
    // a fresh library: the comparison of Find parts adds to its own
    let home = forge().join("home");
    copy(&dir().join("looks/home"), &home);
    // the program's folder and the networks are looked for once
    unsafe {
        for (k, v) in [("VS_HOME", home.clone()), ("VS_BACKBONE", home.join("backbone.onnx")), ("VS_PART_MODEL", home.join("models/parts/parts_general.onnx")), ("VS_DEVICE", "CPU".into())] {
            std::env::set_var(k, v);
        }
    }
    t::no_screen();
    theme::apply("light");
    part(&read(&dir().join("looks/board.png")));
    let _ = std::fs::remove_dir_all(forge());
    let wrong = WRONG.lock().unwrap();
    std::assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
macro_rules! each_alone {
    ($($(#[$only:meta])* $name:ident: $part:expr;)*) => { $($(#[$only])* #[test] fn $name() { alone(stringify!($name), $part) })* };
}
each_alone! {
    find_parts_light: |b| find_parts("light", b);
    find_parts_dark: |b| { theme::apply("dark"); find_parts("dark", b) };
    picture_settings_light: |b| picture_settings_window("light", b);
    picture_settings_dark: |b| { theme::apply("dark"); picture_settings_window("dark", b) };
    live_camera_light: |b| live_camera("light", b);
    live_camera_dark: |b| { theme::apply("dark"); live_camera("dark", b) };
    find_picture_light: |b| find_picture("light", b);
    find_picture_dark: |b| { theme::apply("dark"); find_picture("dark", b) };
    training_light: |b| training_pictures("light", b);
    training_dark: |b| { theme::apply("dark"); training_pictures("dark", b) };
    picture_settings_refused: refusals;
    // their trainer is a shell script
    #[cfg(unix)]
    real_training_in_rounds: |_| training_in_rounds();
    #[cfg(unix)]
    real_training_stopped: |_| training_stopped();
    #[cfg(unix)]
    real_training_every_job: |_| training_every_job();
}
