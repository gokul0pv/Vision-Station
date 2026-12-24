//! The windows without a screen: clicks, drags and keys reach the right
//! command, texts and enabled states are Python's; pictures of each to lay
//! beside Python's (tools/record_win_editor.py ... pictures).
use serde_json::{json, Value};
use slint::platform::{Key, PointerEventButton, WindowEvent};
use slint::{ComponentHandle, Model, Window};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use vs_camera::CameraSettings;
use vs_canvas::{p, VisionDisplay};
use vs_cv::{ops, Mat};
use vs_light::fake::{self, light_opener};
use vs_light::{reader::Outside, Env, Light, RealClock};
use vs_shell::Recorder;
use vs_station::recipe::tools_of;
use vs_station::source::Camera;
use vs_station::{Controller, Said, Settings, Setup};
use vs_ui::{testing as t, theme};
use vs_win_editor::ui::*;
use vs_win_editor::{ai, first, Editors, JobEd};

// A build takes minutes: every fault of a run is said, not only the first.
// `windows()` fails at its end when there was one.
thread_local!(static FAULTS: RefCell<Vec<String>> = const { RefCell::new(vec![]) });
fn fault(line: u32, what: String) {
    eprintln!("FAULT line {line}: {what}");
    FAULTS.with_borrow_mut(|f| f.push(what));
}
macro_rules! assert {
    ($e:expr $(,)?) => { if !$e { fault(line!(), stringify!($e).into()) } };
    ($e:expr, $($m:tt)+) => { if !$e { fault(line!(), format!("{}: {}", stringify!($e), format!($($m)+))) } };
}
macro_rules! assert_eq {
    ($a:expr, $b:expr $(,)?) => { match (&$a, &$b) { (a, b) => if *a != *b { fault(line!(), format!("{}\n  left  {a:?}\n  right {b:?}", stringify!($a))) } } };
    ($a:expr, $b:expr, $($m:tt)+) => { match (&$a, &$b) { (a, b) => if *a != *b { fault(line!(), format!("{} ({})\n  left  {a:?}\n  right {b:?}", stringify!($a), format!($($m)+))) } } };
}

/// A camera that always sees this picture.
struct Eye {
    sees: Mat,
    asked: AtomicUsize,
    set: Mutex<CameraSettings>,
}
impl Camera for Eye {
    fn backend(&self) -> Option<String> {
        Some("fake".into())
    }
    fn is_alive(&self) -> bool {
        true
    }
    fn last_error(&self) -> String {
        String::new()
    }
    fn get_frame(&self) -> Option<Mat> {
        self.asked.fetch_add(1, Ordering::Relaxed);
        Some(self.sees.deep())
    }
    fn frame_after(&self, _: usize, _: f64) -> Option<Mat> {
        self.get_frame()
    }
    fn frame_at_exposure(&self, _: Option<f64>, _: usize, _: f64, _: Option<f64>) -> Option<Mat> {
        self.get_frame()
    }
    fn settings(&self) -> CameraSettings {
        self.set.lock().unwrap().clone()
    }
    fn update_settings(&self, s: &CameraSettings) {
        *self.set.lock().unwrap() = s.clone();
    }
    fn stop(&self) {}
}

struct Rig {
    c: Controller,
    all: Editors,
    others: Rc<Recorder>,
    said: Arc<Mutex<Vec<String>>>,
    root: PathBuf,
    pid: String,
}
impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}
const DEMO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../projects/demo_led_panel");
fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let (name, to) = (e.file_name(), to.join(e.file_name()));
        match e.path().is_dir() {
            true if name == "results" || name == "dataset" => {}
            true => copy(&e.path(), &to),
            false => drop(std::fs::copy(e.path(), to).unwrap()),
        }
    }
}
impl Rig {
    fn new() -> Rig {
        let root = std::env::temp_dir().join(format!("vs-win-editor-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        copy(Path::new(DEMO), &root.join("demo_led_panel"));
        let root = root.canonicalize().unwrap();
        let mut s = Setup::new(&root, Arc::new(Settings::in_memory()));
        let lamp = fake::controller(1, 90);
        s.light = Light::with(Env { opener: light_opener("COM7", &lamp), clock: Arc::new(RealClock), log: Arc::new(|_| {}) });
        s.scanner = Outside { opener: Arc::new(|_| Err("no port".into())), ports: Arc::new(Vec::new), clock: Arc::new(RealClock) };
        let sees = vs_engine::imio::imread(&root.join("demo_led_panel/reference.png"), ops::IMREAD_COLOR).unwrap();
        s.start_camera = Arc::new(move |_, set| Arc::new(Eye { sees: sees.clone(), asked: AtomicUsize::new(0), set: Mutex::new(set.cloned().unwrap_or_default()) }));
        let c = Controller::new(s).unwrap();
        let said: Arc<Mutex<Vec<String>>> = Arc::default();
        let to = said.clone();
        c.listen(move |e| match e {
            vs_station::Event::Status { text, .. } => to.lock().unwrap().push(text),
            vs_station::Event::Message { text, .. } => to.lock().unwrap().push(format!("message: {text}")),
            _ => {}
        });
        let others = Recorder::install(c.clone());
        let all = Editors::new(&c);
        let closed = Arc::new(AtomicUsize::new(0));
        let to = closed.clone();
        c.listen(move |e| if matches!(e, vs_station::Event::CloseEditors { .. }) {
            let to = to.clone();
            vs_ui::window::on_window_thread(move || drop(to.fetch_add(1, Ordering::Relaxed)));
        });
        assert_eq!(c.open_application("demo_led_panel", &Said::nothing()), Ok(true));
        // an application opened closes the editors of the one before
        assert!(t::until(30.0, || closed.load(Ordering::Relaxed) > 0));
        let pid = c.view().jobs[0].pid.clone();
        Rig { c, all, others, said, root, pid }
    }
    fn said(&self) -> Vec<String> {
        wait(30);
        std::mem::take(&mut *self.said.lock().unwrap())
    }
    fn says(&self, words: &str) {
        let mut all = vec![];
        let found = t::until(5.0, || {
            all.append(&mut self.said.lock().unwrap());
            all.iter().any(|s| s.contains(words))
        });
        wait(10);
        assert!(found, "{words:?} not in {all:?}");
    }
    fn editor(&self) -> Rc<JobEd> {
        self.all.job_editor(&self.pid).expect("open")
    }
    fn ids(&self) -> Vec<String> {
        tools_of(&self.c.job(&self.pid).unwrap().spec).iter().map(|t| t["id"].as_str().unwrap().into()).collect()
    }
    fn param(&self, id: &str, k: &str) -> Value {
        let j = self.c.job(&self.pid).unwrap();
        vs_station::words::find(tools_of(&j.spec), id).map_or(Value::Null, |t| t["params"].get(k).cloned().unwrap_or(Value::Null))
    }
    fn param_all(&self, id: &str) -> vs_core::py::Dict {
        let j = self.c.job(&self.pid).unwrap();
        vs_station::words::find(tools_of(&j.spec), id).unwrap()["params"].as_object().unwrap().clone()
    }
    fn undo(&self) -> Option<String> {
        self.c.view().jobs[0].undo.clone()
    }
    fn settle(&self) {
        // the teach picture's results are in
        assert!(t::until(60.0, || self.c.job(&self.pid).is_some_and(|j| j.preview.is_some())));
        wait(300);
    }
}
fn out(name: &str) -> String {
    format!("{}/../../.check/win-editor/{name}.png", env!("CARGO_MANIFEST_DIR"))
}
/// Fake time for the windows, real time for the controller's thread.
fn wait(ms: u64) {
    t::wait(ms);
    std::thread::sleep(std::time::Duration::from_millis(20));
    t::wait(20);
}
/// Two presses at one place are a double click for half a second.
fn pause() {
    std::thread::sleep(std::time::Duration::from_millis(520));
}
fn hold(w: &Window, k: Key, down: bool) {
    let text = k.into();
    w.dispatch_event(if down { WindowEvent::KeyPressed { text } } else { WindowEvent::KeyReleased { text } });
}
fn with(w: &Window, k: Key, f: impl FnOnce()) {
    hold(w, k, true);
    f();
    hold(w, k, false);
}
/// Where a point of the picture is in the window.
fn at(d: &VisionDisplay, from: (f32, f32), x: f64, y: f64) -> (f32, f32) {
    d.edit(|v| {
        let (l, t, ..) = v.canvas.viewport();
        let q = v.canvas.from_picture(p(x, y));
        (from.0 + l as f32 + q.x.round() as f32, from.1 + t as f32 + q.y.round() as f32)
    })
}
fn on_picture(e: &JobEd, x: f64, y: f64) -> (f32, f32) {
    at(&e.d, (e.ui.get_picture_x(), e.ui.get_picture_y()), x, y)
}
fn row(e: &JobEd, i: usize) -> (f32, f32) {
    let r = e.ui.get_checks().row_data(i).expect("a row");
    e.ui.invoke_reveal(i as i32);
    (e.ui.get_list_x() + 90.0, e.ui.get_list_y() + r.top + r.tall / 2.0)
}
fn close(a: &Value, b: [i64; 4]) -> bool {
    a.as_array().is_some_and(|a| a.len() == 4 && a.iter().zip(b).all(|(a, b)| (a.as_f64().unwrap() - b as f64).abs() <= 2.0))
}

/// The toolbars alone: what each button asks for, in order.
fn bars() {
    let ui = JobWindow::new().unwrap();
    vs_ui::follow_theme!(ui, vs_win_editor::ui::Theme);
    let log: Rc<RefCell<Vec<String>>> = Rc::default();
    ui.set_job("A".into());
    ui.set_undo("x".into());
    ui.set_redo("y".into());
    ui.on_command({ let l = log.clone(); move |w| l.borrow_mut().push(w.into()) });
    ui.on_jobs_asked({ let l = log.clone(); move |_, _| l.borrow_mut().push("jobs".into()) });
    ui.on_add({ let l = log.clone(); move |w| l.borrow_mut().push(format!("add {w}")) });
    let scan = |ui: &JobWindow, w: u32| {
        t::show(ui, w, 780, 1.0);
        let mut x = 4.0;
        while x < w as f32 {
            t::click(ui.window(), x, 20.0);
            t::key(ui.window(), Key::Escape); // a menu closes again
            wait(20);
            x += 9.0;
        }
        let mut v = log.take();
        v.dedup();
        v
    };
    ui.set_simple(true);
    assert_eq!(scan(&ui, 1400), ["jobs", "source", "picture", "add", "find-parts", "find-text", "undo", "redo", "save", "run", "continuous", "reset"]);
    ui.set_simple(false); // Add Tool is a menu there
    assert_eq!(scan(&ui, 1400), ["jobs", "source", "picture", "find-parts", "find-text", "undo", "redo", "save", "run", "continuous", "reset"]);
    ui.set_locked(true);
    ui.set_undo("".into());
    assert_eq!(scan(&ui, 1400), ["jobs", "run", "continuous", "reset"], "locked: nothing is edited");
    ui.set_locked(false);
    for (k, what) in [(Key::F5, "run"), (Key::F6, "continuous")] {
        t::key(ui.window(), k);
        assert_eq!(log.take(), [what]);
    }
    with(ui.window(), Key::Control, || "szy".chars().for_each(|c| t::type_text(ui.window(), &c.to_string())));
    assert_eq!(log.take(), ["save", "undo", "redo"]);
    let _ = ui.hide();

    let ui = ToolWindow::new().unwrap();
    vs_ui::follow_theme!(ui, vs_win_editor::ui::Theme);
    ui.on_command({ let l = log.clone(); move |w| l.borrow_mut().push(w.into()) });
    ui.set_undo("x".into());
    ui.set_redo("y".into());
    t::show(&ui, 1100, 720, 1.0);
    let mut x = 4.0;
    while x < 1100.0 {
        t::click(ui.window(), x, 20.0);
        wait(20);
        x += 9.0;
    }
    let mut v = log.take();
    v.dedup();
    let live = v.iter().take_while(|w| *w == "live").count();
    assert_eq!(live, 1);
    assert_eq!(v[live..], ["undo", "redo", "run", "grid", "float", "open", "save-tool", "reset", "help"]);
    let _ = ui.hide();
}

fn job_editor(r: &Rig) {
    r.all.open_job(&r.pid);
    let e = r.editor();
    let w = e.ui.window();
    t::show(&e.ui, 1250, 780, 1.0);
    r.settle();
    let ids = r.ids();
    assert_eq!(e.ui.get_checks().row_count(), 1 + ids.len(), "Image Source and the checks");
    assert_eq!(e.ui.get_job(), "LED panel rev C");
    assert_eq!(e.ui.get_status(), "Not run yet - press Run (F5) to test");
    assert!(e.ui.get_can_filter());
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(w, out(&format!("job-simple-{look}")));
    }
    theme::apply("light");
    // opened again: the same window
    r.all.open_job(&r.pid);
    assert!(Rc::ptr_eq(&e, &r.editor()));
    assert_eq!(r.all.active_job(), Some(r.pid.clone()));

    // a row chosen: its settings, its area selected on the teach picture
    let lot = 1 + ids.iter().position(|i| i == "lot_code").unwrap();
    let (x, y) = row(&e, lot);
    t::click(w, x, y);
    assert_eq!(e.selected().as_deref(), Some("lot_code"));
    let g = e.ui.global::<SheetView>();
    assert!(g.get_title().starts_with("lot_code    \u{2014}  "), "{}", g.get_title());
    assert_eq!(e.d.edit(|v| (v.current_record().to_string(), v.canvas.selected_ids())), ("Reference".to_string(), vec!["lot_code".to_string()]));
    wait(50);
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(w, out(&format!("job-simple-tool-{look}")));
    }
    theme::apply("light");

    // clicked on the picture: chosen in the list
    let (x, y) = on_picture(&e, 300.0, 345.0);
    pause();
    t::click(w, x, y);
    let under = e.selected().unwrap();
    assert!(["scale", "body_width", "surface"].contains(&&*under), "{under}");
    assert!(!r.c.view().dirty, "a click changes nothing");

    // dragged: the recipe follows, one step to undo
    e.select_tool("lot_code");
    pause();
    let (a, b) = (on_picture(&e, 280.0, 253.0), on_picture(&e, 310.0, 243.0));
    t::drag(w, a, b);
    assert!(close(&r.param("lot_code", "roi"), [180, 220, 260, 46]), "{}", r.param("lot_code", "roi"));
    assert_eq!(e.selected().as_deref(), Some("lot_code"));
    assert_eq!(e.ui.get_job(), "LED panel rev C *");
    assert!(r.undo().is_some());
    wait(30);
    assert!(!e.ui.get_undo().is_empty());
    let region = g.get_region().row_data(2).unwrap();
    assert_eq!(region.value as i64, r.param("lot_code", "roi")[0].as_i64().unwrap(), "the Region page follows");
    e.ui.invoke_focus_picture();
    with(w, Key::Control, || t::type_text(w, "z"));
    assert_eq!(r.param("lot_code", "roi"), json!([150, 230, 260, 46]));
    r.says("Undid");
    with(w, Key::Control, || t::type_text(w, "y"));
    assert!(close(&r.param("lot_code", "roi"), [180, 220, 260, 46]));
    r.c.undo(&r.pid);
    wait(30);

    // several at once: Shift adds, the arrows move both, one step
    pause();
    let (x, y) = on_picture(&e, 280.0, 253.0);
    t::click(w, x, y);
    pause();
    let (x, y) = on_picture(&e, 140.0, 135.0);
    with(w, Key::Shift, || t::click(w, x, y));
    let both = e.d.edit(|v| v.canvas.selected_ids());
    assert_eq!(both.len(), 2, "{both:?}");
    let gb = e.ui.global::<GroupView>();
    assert!(gb.get_shown());
    assert_eq!(gb.get_title(), "2 checks selected");
    let before: Vec<Value> = both.iter().map(|i| r.param(i, "roi")).collect();
    let steps = undo_steps(r);
    e.ui.invoke_focus_picture();
    t::key(w, Key::RightArrow);
    let after: Vec<Value> = both.iter().map(|i| r.param(i, "roi")).collect();
    for (b, a) in before.iter().zip(&after) {
        assert_eq!(a[0].as_i64().unwrap(), b[0].as_i64().unwrap() + 1);
    }
    assert_eq!(undo_steps(r), steps + 1, "both are one step");
    r.c.undo(&r.pid);
    wait(30);
    assert_eq!(both.iter().map(|i| r.param(i, "roi")).collect::<Vec<_>>(), before);

    // a setting: the first box is "Run this check"
    e.select_tool("surface");
    e.select_tool("lot_code");
    assert!(!gb.get_shown(), "one check: no bar for several");
    wait(30);
    t::picture(w); // the bar's place is given back when the window is drawn
    let (x, y) = (e.ui.get_sheet_x(), e.ui.get_sheet_y());
    let mut hit = false;
    for dy in 0..12 {
        t::click(w, x + 142.0, y + 38.0 + 5.0 * dy as f32);
        wait(20);
        if r.param("lot_code", "enabled") == false {
            hit = true;
            break;
        }
    }
    assert!(hit, "Run this check was clicked off");
    let lines = e.lines();
    assert_eq!(lines[lot].status, "off");
    g.invoke_toggled("enabled".into(), true);
    assert_eq!(r.param("lot_code", "enabled"), true);
    let last = g.get_settings().row_count() as i32 - 1;
    let more = g.get_settings().row_data(last as usize).unwrap();
    assert!(more.text.starts_with("Show all settings"));
    g.invoke_clicked(more.key);
    assert!(g.get_settings().row_count() as i32 > last + 1);
    g.invoke_clicked("+more".into());

    // typed on the Region page
    g.invoke_number("region:angle".into(), 12.5);
    assert_eq!(r.param("lot_code", "angle"), json!(12.5));
    g.invoke_chosen("region:shape".into(), 1);
    assert_eq!(r.param("lot_code", "shape"), "ellipse");
    g.invoke_chosen("region:shape".into(), 0);
    g.invoke_number("region:angle".into(), 0.0);

    // turned with the grip above it; changes of one kind in a short time are one step
    std::thread::sleep(std::time::Duration::from_millis(1600));
    let n = e.d.edit(|v| v.canvas.region("lot_code").unwrap().bounds());
    let top = on_picture(&e, (n.x + n.right()) / 2.0, n.y);
    // while the grip is held the settings follow, the recipe does not yet
    t::press(w, top.0, top.1 - 24.0, PointerEventButton::Left);
    for i in 1..=6 {
        t::move_to(w, top.0 + 10.0 * i as f32, top.1 - 24.0);
    }
    let shown = g.get_region().iter().find(|s| s.key == "region:angle").map(|s| vs_ui::exact(s.value)).expect("the angle is on the page");
    assert!(shown.abs() > 2.0, "the page follows the grip: {shown}");
    assert_eq!(r.param("lot_code", "angle"), json!(0.0));
    t::release(w, top.0 + 60.0, top.1 - 24.0, PointerEventButton::Left);
    let turned = r.param("lot_code", "angle").as_f64().unwrap();
    assert!(turned.abs() > 2.0, "turned: {turned}");
    r.c.undo(&r.pid);
    wait(30);
    assert_eq!(r.param("lot_code", "angle"), json!(0.0));

    // locked: it stays where it is
    e.d.edit(|v| v.canvas.set_locked(&["lot_code".into()], true));
    assert_eq!(r.param("lot_code", "locked"), true);
    pause();
    let old = r.param("lot_code", "roi");
    t::drag(w, on_picture(&e, 280.0, 253.0), on_picture(&e, 310.0, 243.0));
    assert_eq!(r.param("lot_code", "roi"), old);
    e.d.edit(|v| v.canvas.set_locked(&["lot_code".into()], false));
    assert_eq!(r.param("lot_code", "locked"), Value::Null);
    r.said();

    drawing(r, &e);
    list(r, &e);
    group(r, &e);
    runs(r, &e);
    advanced(r, &e);
    pictures(r, &e);
}
fn undo_steps(r: &Rig) -> usize {
    // undone to the end and brought back
    let mut n = 0;
    while r.c.undo(&r.pid).is_some() {
        n += 1;
    }
    for _ in 0..n {
        r.c.redo(&r.pid);
    }
    wait(30);
    n
}

fn drawing(r: &Rig, e: &Rc<JobEd>) {
    let w = e.ui.window();
    // an area first, then its check from the menu beside it
    e.ui.invoke_focus_picture();
    t::type_text(w, "r");
    pause();
    t::drag(w, on_picture(e, 440.0, 230.0), on_picture(e, 520.0, 270.0));
    r.says("Area kept");
    let ids: Vec<String> = e.ui.get_drawn().iter().map(|m| m.id.to_string()).collect();
    assert_eq!(ids[1..9], ["presence", "ocv", "ocr", "code_read", "count_template", "measure_length", "color_match", "defect_diff"]);
    let words: Vec<String> = e.ui.get_drawn().iter().map(|m| m.text.to_string()).collect();
    assert_eq!(words[0], "Add a check on this area");
    assert_eq!((&*words[9], &*words[11]), ("More checks...", "Remove this area"));
    assert!(words.last().unwrap().starts_with("Move ") && words.last().unwrap().ends_with(" here"));
    wait(50);
    t::save(w, out("job-area-light"));
    t::key(w, Key::DownArrow);
    wait(50); // the menu steps over its heading
    t::key(w, Key::Return);
    wait(50);
    assert!(r.ids().contains(&"presence_1".to_string()), "{:?}", r.ids());
    assert!(close(&r.param("presence_1", "roi"), [440, 230, 80, 40]), "{}", r.param("presence_1", "roi"));
    assert_eq!(e.selected().as_deref(), Some("presence_1"));

    // the check first, then its area; Escape calls it off
    e.begin_add("ocr");
    let note = e.d.edit(|v| v.note().0.to_string());
    assert!(note.starts_with("Drag on the picture where the ") && note.contains("E for an ellipse"), "{note}");
    t::key(w, Key::Escape);
    r.says("Not added");
    assert_eq!(e.d.edit(|v| v.note().0.to_string()), "");
    assert!(!r.ids().contains(&"ocr_1".to_string()));
    e.begin_add("color_match");
    t::type_text(w, "e");
    pause();
    t::drag(w, on_picture(e, 560.0, 200.0), on_picture(e, 600.0, 240.0));
    assert_eq!(r.param("color_match_1", "shape"), "ellipse");
    assert!(close(&r.param("color_match_1", "roi"), [560, 200, 40, 40]));

    // a polygon: click its corners, Enter closes it
    e.begin_add("presence");
    t::type_text(w, "p");
    for (x, y) in [(560.0, 300.0), (610.0, 310.0), (590.0, 360.0)] {
        pause();
        let q = on_picture(e, x, y);
        t::click(w, q.0, q.1);
    }
    t::key(w, Key::Return);
    assert_eq!(r.param("presence_2", "shape"), "polygon", "{:?}", r.ids());
    assert_eq!(r.param("presence_2", "points").as_array().map(Vec::len), Some(3));

    // a length check: a line across what is measured
    e.begin_add("measure_length");
    assert!(e.d.edit(|v| v.note().0.starts_with("Drag a line across what to measure")));
    pause();
    t::drag(w, on_picture(e, 70.0, 350.0), on_picture(e, 340.0, 350.0));
    assert!(r.ids().contains(&"length_1".to_string()), "{:?}", r.ids());

    // one without an area is there at once
    e.begin_add("distance");
    assert!(r.ids().contains(&"distance_1".to_string()));

    // doubled and deleted from the picture
    e.select_tool("presence_1");
    e.ui.invoke_focus_picture();
    with(w, Key::Control, || t::type_text(w, "d"));
    assert!(r.ids().contains(&"presence_1_copy".to_string()));
    assert_eq!(e.selected().as_deref(), Some("presence_1_copy"));
    let (a, b) = (r.param("presence_1", "roi"), r.param("presence_1_copy", "roi"));
    assert_eq!(b[0].as_i64().unwrap(), a[0].as_i64().unwrap() + 20);
    t::key(w, Key::Delete);
    assert!(!r.ids().contains(&"presence_1_copy".to_string()));
    r.says("Deleted presence_1_copy - Ctrl+Z brings it back");

    // the picker of checks
    e.ui.invoke_command("add".into());
    let pick = e.dialog::<CheckPickWindow>().expect("the picker");
    let top = t::dialog(940, 680);
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(&top, out(&format!("picker-{look}")));
    }
    theme::apply("light");
    t::type_text(&top, "scratch");
    assert_eq!(pick.get_words(), "scratch");
    assert!(pick.get_questions().row_count() >= 1);
    t::key(&top, Key::Return);
    wait(30);
    assert!(e.d.edit(|v| v.note().0.starts_with("Drag on the picture")), "the check chosen waits for its area");
    e.ui.invoke_focus_picture();
    t::key(w, Key::Escape);
    wait(30);
    // Escape in the picker adds nothing
    let had = r.ids();
    e.ui.invoke_command("add".into());
    wait(30);
    t::key(&t::dialog(940, 680), Key::Escape);
    wait(30);
    assert_eq!(vs_ui::window::modals(), 0);
    assert!(!e.d.edit(|v| v.note().0.starts_with("Drag ")), "{}", e.d.edit(|v| v.note().0.to_string()));
    assert_eq!(r.ids(), had);
    // Delete with nothing chosen and no area waiting: nothing is said
    e.d.edit(|v| v.canvas.select_ids(&[]));
    e.ui.invoke_focus_picture();
    r.said();
    t::key(w, Key::Delete);
    wait(30);
    assert!(!r.said().iter().any(|s| s.contains("Area removed")));
    assert_eq!(r.ids(), had);
}

fn list(r: &Rig, e: &Rc<JobEd>) {
    let w = e.ui.window();
    // the keys of the list
    // Rename begins with the old name
    e.select_tool("presence_2");
    e.ui.invoke_focus_list();
    t::key(w, Key::F2);
    let d = t::dialog(460, 180);
    t::key(&d, Key::RightArrow); // it is selected: to its end
    t::type_text(&d, "x");
    t::key(&d, Key::Return);
    wait(30);
    assert!(r.ids().contains(&"presence_2x".to_string()), "{:?}", r.ids());
    e.select_tool("presence_2x");
    e.ui.invoke_focus_list();
    t::key(w, Key::F2);
    let d = t::dialog(460, 180);
    with(&d, Key::Control, || t::type_text(&d, "a"));
    t::type_text(&d, "left clip");
    t::key(&d, Key::Return);
    wait(30);
    assert!(r.ids().contains(&"left_clip".to_string()), "{:?}", r.ids());
    e.select_tool("left_clip");
    e.ui.invoke_focus_list();
    r.others.take();
    t::key(w, Key::Return);
    assert_eq!(r.others.take(), [format!("open_tool {} left_clip", r.pid)]);
    t::key(w, Key::Delete);
    assert!(!r.ids().contains(&"left_clip".to_string()));
    // the fixture stays
    e.select_tool("locate_part");
    e.ui.invoke_focus_list();
    t::key(w, Key::Delete);
    assert!(r.ids().contains(&"locate_part".to_string()));
    r.says("is the fixture every check follows");

    // its menu
    let i = 1 + r.ids().iter().position(|i| i == "surface").unwrap();
    e.select_tool("surface");
    let (x, y) = row(e, i);
    t::right_click(w, x, y);
    let menu: Vec<String> = e.ui.get_tree_menu().iter().filter(|m| !m.separator).map(|m| m.text.to_string()).collect();
    assert_eq!(menu, ["All settings, training and graphics...", "Rename...", "Enable / disable", "Move up", "Move down", "Delete"]);
    t::key(w, Key::Escape);
    e.select_tool("surface");
    let was = r.ids();
    e.ui.invoke_tree_chosen("up".into());
    assert_eq!(r.ids().iter().position(|i| i == "surface").unwrap() + 1, was.iter().position(|i| i == "surface").unwrap());
    e.ui.invoke_tree_chosen("down".into());
    assert_eq!(r.ids(), was);
    e.ui.invoke_tree_chosen("toggle".into());
    assert_eq!(r.param("surface", "enabled"), false);
    e.ui.invoke_tree_chosen("toggle".into());

    // found by typing part of the name
    e.ui.set_filter("lot".into());
    e.ui.invoke_filtered("lot".into());
    let shown: Vec<String> = e.lines().iter().map(|l| l.id.clone()).collect();
    assert_eq!(shown, ["__source__", "lot_code"]);
    e.ui.set_filter("".into());
    e.ui.invoke_filtered("".into());

    // double click on the source: where the pictures come from
    pause();
    e.ui.invoke_opened(0);
    let src = e.dialog::<ImageSourceWindow>().expect("image source");
    let top = t::dialog(600, 460);
    assert_eq!(src.get_mode(), 0);
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(&top, out(&format!("images-{look}")));
    }
    theme::apply("light");
    src.set_mode(2);
    src.invoke_done(true);
    r.says("message: That folder does not exist.");
    assert!(vs_ui::window::modals() > 0, "it stays open");
    let images = r.root.join("demo_led_panel/images").to_string_lossy().into_owned();
    t::next_files(&[&format!("{images}/a.png"), &format!("{images}/b.png")]);
    src.invoke_add_files();
    wait(30);
    assert_eq!((src.get_mode(), src.get_files().row_count()), (1, 2));
    src.invoke_clear_files();
    assert_eq!(src.get_files().row_count(), 0);
    t::next_files(&[&images]);
    src.invoke_browse();
    wait(30);
    assert_eq!((src.get_mode(), src.get_folder().as_str()), (2, &*images));
    src.invoke_done(true);
    wait(30);
    assert_eq!(vs_ui::window::modals(), 0);
    let s = r.c.job(&r.pid).unwrap().spec["image_source"].clone();
    assert_eq!(s["mode"], "folder");
    // each picture used once, and the camera fills the folder
    e.ui.invoke_opened(0);
    let src = e.dialog::<ImageSourceWindow>().expect("image source");
    src.set_consume(true);
    src.set_feed(true);
    src.invoke_done(true);
    wait(30);
    let fed = r.c.job(&r.pid).unwrap().spec["image_source"].clone();
    assert_eq!((&fed["consume"], &fed["camera_feed"]), (&json!(true), &json!(true)));
    assert!(r.c.set_source(&r.pid, &s, true));
    wait(30);
    e.ui.invoke_command("jobs".into());
    e.ui.invoke_jobs_asked(3.0, 4.0);
    assert_eq!(r.others.take(), [format!("jobs_popup {}", r.pid)]);
}

fn group(r: &Rig, e: &Rc<JobEd>) {
    // three of a kind
    for i in 0..2 {
        r.c.add_tool(&r.pid, "presence", Some(&vs_station::recipe::Shape::Rect { roi: [100.0 + 60.0 * i as f64, 60.0, 40.0, 40.0], angle: 0.0 }));
    }
    e.select_tool("presence_1");
    wait(50);
    e.select_tool("presence_2");
    e.select_tool("presence_1");
    let g = e.ui.global::<GroupView>();
    assert!(g.get_shown(), "{:?}", r.ids());
    assert!(g.get_title().starts_with("Group "), "{}", g.get_title());
    assert!(g.get_keyed() && !g.get_reads());
    let steps = undo_steps(r);
    g.invoke_threshold_set(0.8);
    for id in ["presence_1", "presence_2", "presence_3"] {
        assert_eq!(r.param(id, "min_score"), json!(0.8), "{id}");
    }
    assert_eq!(undo_steps(r), steps + 1);
    r.says("Accept threshold 0.80 on 3 checks");
    let s = e.ui.global::<SheetView>();
    let score = s.get_settings().iter().find(|s| s.key == "min_score").expect("shown in the settings");
    assert_eq!(vs_ui::exact(score.value), 0.8);
    g.invoke_turned(false);
    assert_eq!(r.param("presence_3", "enabled"), false);
    assert!(!g.get_on() && !g.get_partly());
    r.c.toggle_tool(&r.pid, "presence_1");
    wait(50);
    assert!(g.get_partly());
    g.invoke_turned(true);
    assert!(g.get_on());
    g.invoke_select_all();
    assert_eq!(e.d.edit(|v| v.canvas.selected_ids().len()), 3);
}

fn runs(r: &Rig, e: &Rc<JobEd>) {
    // saved, run: the list and the pictures show the last run
    let w = e.ui.window();
    with(w, Key::Control, || t::type_text(w, "s"));
    assert!(!r.c.view().dirty);
    wait(50);
    assert_eq!(e.ui.get_job(), "LED panel rev C");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(r.root.join("demo_led_panel/project.json")).unwrap()).unwrap();
    assert_eq!(saved["tools"].as_array().unwrap().len(), r.ids().len());
    r.settle();
    t::key(w, Key::F5);
    assert!(t::until(60.0, || r.c.job(&r.pid).unwrap().last.is_some()));
    wait(50);
    let st = e.ui.get_status();
    assert!(st.starts_with("Accept   ") || st.starts_with("Reject   "), "{st}");
    let names = e.d.edit(|v| v.records().iter().map(|r| r.name.clone()).collect::<Vec<_>>());
    assert!(names.contains(&"LastRun.InputImage".to_string()), "{names:?}");
    assert!(e.lines().iter().skip(1).all(|l| !l.status.is_empty()), "every check has a result");
    // the picture the person chose stays while the job changes
    e.select_tool("lot_code");
    e.d.edit(|v| v.choose_record("LastRun.InputImage"));
    for _ in 0..2 {
        r.c.toggle_tool(&r.pid, "lot_code");
        wait(50);
        assert_eq!(e.d.edit(|v| v.current_record().to_string()), "LastRun.InputImage");
    }
    with(w, Key::Control, || t::type_text(w, "s"));
    assert!(!r.c.view().dirty);
    e.ui.invoke_command("reset".into());
    assert!(r.c.job(&r.pid).unwrap().last.is_none());
    assert_eq!(e.ui.get_status(), "Not run yet - press Run (F5) to test");
    // continuous, and stopped again
    assert!(t::until(30.0, || !r.c.view().running));
    e.ui.invoke_command("continuous".into());
    wait(50);
    assert!(e.ui.get_continuous() && r.c.view().continuous);
    e.ui.invoke_command("continuous".into());
    assert!(!e.ui.get_continuous());
    assert!(t::until(30.0, || !r.c.view().running));
    // the guide: its button does the step in hand, then the next one shows
    e.ui.invoke_command("reset".into());
    let guide = || (e.ui.get_guide_title().to_string(), e.ui.get_guide_action().to_string());
    assert_eq!(guide(), ("Setting up: step 4 of 5".into(), "Run now  (F5)".into()));
    e.ui.invoke_command("guide".into());
    assert!(t::until(60.0, || r.c.job(&r.pid).unwrap().last.is_some()));
    wait(50);
    assert_eq!(guide(), ("Inspection set up".into(), String::new()));
    r.c.toggle_tool(&r.pid, "surface");
    wait(50);
    assert_eq!(guide(), ("Setting up: step 5 of 5".into(), "Save  (Ctrl+S)".into()));
    e.ui.invoke_command("guide".into());
    wait(50);
    assert!(!r.c.view().dirty);
    assert_eq!(guide().0, "Inspection set up");
    r.c.toggle_tool(&r.pid, "surface");
    r.c.save_job(&r.pid);
    wait(50);
    // hidden with its cross
    t::click(w, e.ui.get_list_x() + e.ui.get_side_width() - 22.0, 78.0);
    assert!(!e.ui.get_guide());
    e.ui.set_guide(true);
}

fn advanced(r: &Rig, e: &Rc<JobEd>) {
    let w = e.ui.window();
    r.c.set_advanced(true);
    r.c.job(&r.pid);
    r.c.status("now", 10);
    assert!(t::until(5.0, || !e.ui.get_simple()), "the editor follows Advanced mode");
    let tools = r.ids().len();
    assert_eq!(e.ui.get_checks().row_count(), 1 + tools);
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(w, out(&format!("job-advanced-{look}")));
    }
    theme::apply("light");
    // opened: its inputs and outputs under it
    e.ui.invoke_toggled(0);
    assert_eq!(e.ui.get_checks().row_data(1).unwrap().text, "[out] OutputImage");
    let i = e.lines().iter().position(|l| l.id == "led_row").unwrap();
    e.ui.invoke_toggled(i as i32);
    let input = i + 1;
    e.ui.set_list_height(520.0); // both rows are in sight
    t::picture(w);
    assert!(e.lines()[input].terminal.as_ref().is_some_and(|t| !t.output), "{:?}", e.lines()[input]);
    // a picture fits the picture inputs only
    let top = |i: usize| e.ui.get_checks().row_data(i).map(|r| r.top + r.tall / 2.0).unwrap();
    let ends: Vec<_> = e.lines().iter().enumerate().filter_map(|(i, l)| l.terminal.clone().filter(|t| !t.output).map(|t| (i, t.kind == "image"))).collect();
    assert!(ends.iter().any(|e| e.1) && ends.iter().any(|e| !e.1), "{ends:?}");
    for (i, fits) in ends {
        assert_eq!(e.ui.invoke_target(1, top(i)), if fits { i as i32 } else { -1 }, "{:?}", e.lines()[i]);
    }
    // the camera's picture dragged onto its picture input
    let name = e.lines()[input].terminal.clone().unwrap();
    assert_eq!(name.kind, "image");
    let (from, to) = (row(e, 1), row(e, input));
    assert_eq!(row(e, 1), from, "nothing scrolled");
    t::drag(w, from, to);
    r.says("Linked ");
    // its menu says what fits
    e.ui.invoke_tree_menu_asked(input as i32);
    let menu: Vec<String> = e.ui.get_tree_menu().iter().map(|m| m.text.to_string()).collect();
    assert_eq!((&*menu[0], menu.last().unwrap().as_str()), ("Link to", "Unlink"));
    e.ui.invoke_tree_chosen("unlink".into());

    let i = e.lines().iter().position(|l| l.id == "surface").unwrap();
    e.select_tool("surface");
    e.ui.invoke_tree_menu_asked(i as i32);
    assert_eq!(e.ui.get_tree_menu().row_data(0).unwrap().text, "Add Terminals...");
    e.ui.invoke_tree_chosen("terminals".into());
    let d = e.dialog::<TerminalsWindow>().expect("terminals");
    t::show(&d, 520, 360, 1.0);
    assert!(d.get_settings().row_count() > 0);
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(d.window(), out(&format!("terminals-{look}")));
    }
    theme::apply("light");
    // Enter in the list adds what is chosen
    let d_w = d.window();
    t::click(d_w, 260.0, 30.0);
    t::key(d_w, Key::Return);
    assert!(d.get_words().starts_with("Linked "), "{}", d.get_words());
    t::key(d_w, Key::Escape);
    r.c.undo(&r.pid);
    r.c.set_advanced(false);
    r.c.status("now", 10);
    assert!(t::until(5.0, || e.ui.get_simple()));
}

fn pictures(r: &Rig, e: &Rc<JobEd>) {
    let w = e.ui.window();
    // Find parts in the side column, on the teach picture
    let room = || e.d.edit(|v| v.canvas.viewport().2 as f64);
    let before = room() + f64::from(e.ui.get_side_width());
    e.ui.invoke_command("find-parts".into());
    assert_eq!(e.ui.get_side(), 1);
    wait(50);
    let f = e.ui.global::<FindPartsData>();
    // as wide as its buttons need; in Python 470, 494, 477 and 471
    for (kind, python) in [("parts", [470.0, 494.0]), ("text", [477.0, 471.0])] {
        e.ui.invoke_command(format!("find-{kind}").into());
        for (i, python) in python.into_iter().enumerate() {
            f.set_mode(i as i32);
            f.invoke_mode_chosen(i as i32);
            wait(50);
            t::picture(w);
            wait(50);
            let least = f64::from(f.get_least());
            assert!((0.0..=20.0).contains(&(python - least)), "{kind} {i}: {least}, Python {python}: its gaps are wider");
            assert!((before - room() - least).abs() <= 1.0, "the column gives it: {before} {} {least}", room());
        }
    }
    e.ui.invoke_command("find-parts".into());
    f.set_mode(0);
    f.invoke_mode_chosen(0);
    wait(50);
    t::save(w, out("job-find-parts-light"));
    f.invoke_draw_area();
    pause();
    t::drag(w, on_picture(e, 100.0, 100.0), on_picture(e, 300.0, 200.0));
    assert!(!r.ids().iter().any(|i| i.starts_with("ocv_")), "the box went to the panel, not to a new check");
    e.ui.invoke_command("find-text".into());
    assert_eq!(e.ui.get_side(), 1);
    f.invoke_close();
    wait(30);
    assert_eq!(e.ui.get_side(), 0);

    // a good reference from a file: another size is refused, saying why
    let small = r.root.join("small.png");
    assert!(vs_engine::imio::imwrite(&small, &Mat::from_slice::<u8>(10, 10, 3, &[90; 300]), &[], None));
    r.said();
    e.reference_from(&small);
    r.says("message: That picture is 10 x 10; this inspection's regions were drawn on 640 x 420.");
    t::next_files(&[&r.root.join("demo_led_panel/good.png").to_string_lossy()]);
    e.ui.invoke_command("reference-file".into());
    r.says("Teach picture replaced");

    // Picture settings needs the camera
    e.ui.invoke_command("picture".into());
    let d = t::dialog(460, 180);
    t::key(&d, Key::Return);
    wait(30);
    assert_eq!((e.ui.get_side(), vs_ui::window::modals()), (0, 0));
    assert!(r.c.set_source(&r.pid, &json!({"mode": "camera", "camera": 0}), true));
    wait(50);
    e.ui.invoke_command("picture".into());
    assert_eq!(e.ui.get_side(), 2);
    assert!(t::until(10.0, || e.d.edit(|v| v.current_record() == "Live camera")), "the camera's picture shows");
    wait(50);
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(w, out(&format!("job-picture-{look}")));
    }
    theme::apply("light");
    // changed, then the window closed: asked first, Cancel keeps it open
    let q = e.ui.global::<PictureData>();
    q.invoke_clear_toggled(true);
    q.invoke_black_edited(30.0); // the levels as they are would be no change
    assert!(!r.all.close(None));
    let d = t::dialog(460, 180);
    t::key(&d, Key::Escape);
    wait(50);
    assert!(r.all.job_editor(&r.pid).is_some(), "kept open");
    assert_eq!(e.ui.get_side(), 2);
    w.dispatch_event(WindowEvent::CloseRequested);
    let d = t::dialog(460, 180);
    t::key(&d, Key::Return); // Save
    assert!(t::until(10.0, || r.all.job_editor(&r.pid).is_none()), "closed after Save");
    assert_eq!(r.all.active_job(), None);
}

fn tool_editor(r: &Rig) {
    let id = "presence_1";
    r.c.reset_job(&r.pid);
    r.all.open_tool(&r.pid, id);
    let e = r.all.tool_editor(&r.pid, id).expect("open");
    let w = e.ui.window();
    t::show(&e.ui, 1100, 720, 1.0);
    wait(100);
    assert_eq!(e.ui.get_name(), format!("{id}  \u{b7}  {}", vs_station::words::label("presence")));
    assert_eq!(e.ui.get_status(), "not run");
    assert_eq!((e.ui.get_train_text().as_str(), e.ui.get_can_train()), ("Tune threshold", true));
    let to = |x, y| at(&e.d, (e.ui.get_picture_x(), e.ui.get_picture_y()), x, y);
    e.d.edit(|v| v.choose_record("Reference"));
    let old = r.param(id, "roi");
    let mid = |v: &Value| (v[0].as_f64().unwrap() + v[2].as_f64().unwrap() / 2.0, v[1].as_f64().unwrap() + v[3].as_f64().unwrap() / 2.0);
    let (x, y) = mid(&old);
    pause();
    t::drag(w, to(x, y), to(x - 30.0, y + 10.0));
    assert!(close(&r.param(id, "roi"), [old[0].as_i64().unwrap() - 30, old[1].as_i64().unwrap() + 10, old[2].as_i64().unwrap(), old[3].as_i64().unwrap()]));
    // drawn afresh: it has one region
    e.d.set_mode(vs_canvas::Mode::DrawRect);
    pause();
    t::drag(w, to(450.0, 60.0), to(500.0, 100.0));
    assert!(close(&r.param(id, "roi"), [450, 60, 50, 40]), "{}", r.param(id, "roi"));
    r.says("New rect region");
    assert_eq!(e.ui.get_message(), "New rect region");
    let n = r.ids().len();
    with(w, Key::Control, || t::type_text(w, "d"));
    t::key(w, Key::Delete);
    assert_eq!(r.ids().len(), n);

    // what it draws
    e.ui.invoke_graphic(2, false);
    assert_eq!(r.param(id, "graphics"), json!({"region": true, "results": true, "labels": false, "search": true}));
    e.ui.invoke_graphic(2, true);
    assert_eq!(r.param(id, "graphics"), Value::Null);

    // a setting, kept in a file and read back
    let g = e.ui.global::<SheetView>();
    g.invoke_number("min_score".into(), 0.7);
    assert_eq!(r.param(id, "min_score"), json!(0.7));
    let f = r.root.join("a.vtool.json");
    let name = f.to_string_lossy().into_owned();
    t::next_files(&[&name]);
    e.ui.invoke_command("save-tool".into());
    r.says("Saved to a.vtool.json");
    e.ui.invoke_command("reset".into());
    assert_eq!(r.param(id, "min_score"), vs_core::schema::defaults("presence")["min_score"]);
    assert!(close(&r.param(id, "roi"), [450, 60, 50, 40]), "the region stays");
    // and a polygon its points
    let was = r.param_all(id);
    let mut drawn = was.clone();
    drawn.insert("shape".into(), json!("polygon"));
    drawn.insert("points".into(), json!([[450, 60], [500, 70], [470, 100]]));
    drawn.insert("min_score".into(), json!(0.7));
    r.c.set_params(&r.pid, id, drawn);
    wait(30);
    e.ui.invoke_command("reset".into());
    assert_eq!((r.param(id, "shape"), r.param(id, "points")), (json!("polygon"), json!([[450, 60], [500, 70], [470, 100]])));
    assert_eq!(r.param(id, "min_score"), vs_core::schema::defaults("presence")["min_score"]);
    r.c.set_params(&r.pid, id, was);
    wait(30);
    t::next_files(&[&name]);
    e.ui.invoke_command("open".into());
    wait(30);
    assert_eq!(r.param(id, "min_score"), json!(0.7));
    std::fs::write(&f, "{\"type\": \"ocr\"}").unwrap();
    e.open_file(&f);
    let d = t::dialog(460, 180);
    t::key(&d, Key::Return);
    wait(30);
    assert_eq!(r.param(id, "min_score"), json!(0.7));

    // examples: OK and NG pictures, moved, removed, tested, tuned
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(w, out(&format!("tool-{look}")));
    }
    theme::apply("light");
    g.set_page(3);
    e.add_example(true);
    e.add_example(true);
    e.add_example(false);
    let count = |good| if good { e.ui.get_good().row_count() } else { e.ui.get_bad().row_count() };
    assert_eq!((count(true), count(false)), (2, 1));
    assert!(t::until(30.0, || e.ui.get_good().iter().all(|t| t.picture.size().width > 0)), "cut as the check sees them");
    assert!(t::until(30.0, || !e.ui.get_report().is_empty()));
    assert!(e.ui.get_report().starts_with("1 NG example looks like the good reference here: it rejects only that very picture."), "{}", e.ui.get_report());
    e.ui.invoke_example_menu_asked("ok".into(), 1);
    assert_eq!(e.ui.get_example_menu().row_data(0).unwrap().text, "Move to NG");
    e.ui.invoke_example_chosen("ng".into());
    assert_eq!((count(true), count(false)), (1, 2));
    e.ui.invoke_example_menu_asked("ng".into(), 0);
    e.ui.invoke_example_chosen("remove".into());
    assert_eq!((count(true), count(false)), (1, 1));
    e.ui.invoke_command("test".into());
    assert!(e.ui.get_busy());
    assert!(t::until(60.0, || !e.ui.get_busy()));
    assert!(e.ui.get_report().starts_with("OK "), "{}", e.ui.get_report());
    assert!(!r.c.view().dirty, "saved first");
    wait(50);
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(w, out(&format!("tool-train-{look}")));
    }
    theme::apply("light");
    e.ui.invoke_command("train".into());
    assert!(t::until(60.0, || !e.ui.get_busy()));
    let said = e.ui.get_report();
    assert!(said.starts_with("Not changed: an NG scored") || said.starts_with("min_score set to "), "{said}");

    // run from here, with Live Update
    e.ui.set_live(true);
    g.invoke_number("min_score".into(), 0.6);
    assert!(t::until(60.0, || r.c.job(&r.pid).unwrap().last.is_some()), "a change runs the job");
    wait(50);
    assert!(e.ui.get_time().starts_with("Tool "), "{}", e.ui.get_time());
    e.ui.set_live(false);
    // the area is moved on the teach picture and only shown on the last run's; it
    // is shown there when the part lies as in the teach picture: a run of that one
    let source = r.c.job(&r.pid).unwrap().source.clone();
    assert!(r.c.set_source(&r.pid, &json!({"mode": "reference"}), false));
    r.c.run_job(&r.pid);
    assert!(r.c.view().running);
    assert!(t::until(60.0, || !r.c.view().running));
    wait(50);
    for (record, moves) in [("Reference", true), ("LastRun.InputImage", false)] {
        e.d.edit(|v| v.choose_record(record));
        wait(50);
        assert_eq!(e.d.edit(|v| (v.current_record().to_string(), v.canvas.region(id).is_some())), (record.to_string(), true));
        let old = r.param(id, "roi");
        let (x, y) = mid(&old);
        pause();
        t::drag(w, to(x, y), to(x - 35.0, y + 15.0));
        wait(30);
        assert_eq!(r.param(id, "roi") != old, moves, "{record}: {old} {}", r.param(id, "roi"));
        if moves {
            r.c.undo(&r.pid);
            wait(30);
            assert_eq!(r.param(id, "roi"), old);
        }
    }
    assert!(r.c.set_source(&r.pid, &source, false));
    e.ui.invoke_command("grid".into());
    let grid = e.grid_window().expect("the grid");
    let words = |row: usize, c: usize| grid.get_rows().row_data(row).unwrap().cells.row_data(c).unwrap().text;
    assert_eq!((words(0, 0).as_str(), words(1, 0).as_str(), words(2, 0).as_str()), ("status", "score", "time"));
    e.ui.invoke_command("float".into());
    let float = e.float_window().expect("the display");
    t::show(&grid, 460, 420, 1.0);
    t::show(&float, 700, 520, 1.0);
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(grid.window(), out(&format!("grid-{look}")));
        t::save(float.window(), out(&format!("float-{look}")));
    }
    theme::apply("light");
    e.ui.invoke_command("help".into());
    let d = t::dialog(460, 180);
    t::key(&d, Key::Return);
    wait(30);

    // its check deleted elsewhere: the window closes
    r.c.delete_tools(&r.pid, &[id.into()]);
    assert!(t::until(5.0, || r.all.tool_editor(&r.pid, id).is_none()));
}

/// What is edited while a check trains stays; training brings only its own.
fn training(r: &Rig) {
    let there = r.ids();
    r.c.add_tool(&r.pid, "trained_surface", Some(&vs_station::recipe::Shape::Rect { roi: [200.0, 100.0, 160.0, 100.0], angle: 0.0 }));
    let id = r.ids().into_iter().find(|i| !there.contains(i)).expect("added");
    assert!(r.c.save_job(&r.pid));
    r.all.open_tool(&r.pid, &id);
    let e = r.all.tool_editor(&r.pid, &id).expect("open");
    t::show(&e.ui, 1100, 720, 1.0);
    (0..6).for_each(|_| e.add_example(true));
    let file = r.root.join("demo_led_panel/project.json");
    let on_disk = |id: &str, k: &str| {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        v["tools"].as_array().unwrap().iter().find(|t| t["id"] == id).unwrap()["params"][k].clone()
    };
    for (roi, saved) in [([210, 230, 200, 40], false), ([220, 230, 200, 40], true)] {
        e.ui.invoke_command("train".into());
        std::thread::sleep(std::time::Duration::from_millis(40));
        r.c.set_region(&r.pid, "lot_code", &vs_station::recipe::Shape::Rect { roi: roi.map(f64::from), angle: 0.0 });
        r.c.set_params(&r.pid, "surface", { let mut p = r.param_all("surface"); p.insert("min_area".into(), json!(roi[0])); p });
        if saved {
            assert!(r.c.save_job(&r.pid));
        }
        assert!(r.param(&id, "model").as_str().is_none_or(str::is_empty) || saved, "it trains still");
        assert!(t::until(120.0, || !e.ui.get_busy()));
        wait(30);
        assert!(e.ui.get_report().contains("rained"), "{}", e.ui.get_report());
        assert_eq!(r.param(&id, "model"), json!(format!("models/{id}.npz")));
        assert_eq!(on_disk(&id, "model"), json!(format!("models/{id}.npz")));
        assert_eq!((r.param("lot_code", "roi"), r.param("surface", "min_area")), (json!(roi), json!(roi[0])), "edited while it trained");
        assert_eq!(r.c.view().dirty, !saved);
        assert_eq!(on_disk("lot_code", "roi") == json!(roi), saved);
        assert!(r.c.save_job(&r.pid));
        assert_eq!((on_disk("lot_code", "roi"), on_disk("surface", "min_area")), (json!(roi), json!(roi[0])));
        assert_eq!(on_disk(&id, "model"), json!(format!("models/{id}.npz")));
    }
    // a command that breaks down on its thread is over as well, and says so
    e.ui.set_busy(true);
    e.work("breaks", || -> Result<(), String> { panic!("as planned") }, |e, _| e.ui.set_busy(false));
    assert!(t::until(3.0, || !e.ui.get_busy()), "not stuck");
    r.c.delete_tools(&r.pid, &[id]);
    r.c.save_job(&r.pid);
    r.said();
}

fn dialogs(r: &Rig) {
    // posted items
    assert!(r.c.job(&r.pid).unwrap().last.is_some());
    r.all.show_posted_items();
    let d = r.all.posted_window().expect("posted items");
    let top = t::dialog(520, 480);
    let rows = |d: &PostedWindow| d.get_rows().iter().map(|r| (r.text.to_string(), r.depth, r.open, r.check)).collect::<Vec<_>>();
    let all = rows(&d);
    assert_eq!(all[0], ("LED panel rev C".to_string(), 0, true, 0));
    assert!(all.iter().all(|r| r.1 < 2), "checks are closed while nothing of them is chosen: {all:?}");
    d.invoke_toggled(1);
    let all = rows(&d);
    assert_eq!((all[2].0.as_str(), all[2].1, all[2].3), ("score", 2, 1));
    for want in [2, 1, 2] {
        d.invoke_ticked(2);
        assert_eq!(rows(&d)[2].3, want, "ticked, taken away, ticked");
    }
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(&top, out(&format!("posted-{look}")));
    }
    theme::apply("light");
    t::click(&top, 200.0, 76.0);
    t::key(&top, Key::Return); // Enter in the list is OK
    wait(30);
    let first = &r.ids()[0];
    assert_eq!(r.c.posted(), [format!("{}/{first}.score", r.pid)]);
    r.all.show_posted_items();
    let d = r.all.posted_window().unwrap();
    assert_eq!(rows(&d)[2].3, 2, "open where something is chosen");
    d.invoke_done(false);

    // the first picture: cancelled, from a file, from the camera
    let owner = GridWindow::new().unwrap();
    t::show(&owner, 400, 300, 1.0);
    let got: Rc<RefCell<Option<Option<vs_station::FirstPicture>>>> = Rc::default();
    let ask = || {
        let to = got.clone();
        r.all.first_picture(owner.window(), "New application", Box::new(move |p| drop(to.replace(Some(p)))));
        first::choice().expect("the question")
    };
    r.c.settings().set("advanced_training/use", true);
    let q = ask();
    let top = t::dialog(520, 560);
    assert!(q.get_advanced_note().contains("takes 16 more pictures"));
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(&top, out(&format!("source-{look}")));
    }
    theme::apply("light");
    t::key(&top, Key::Escape);
    wait(30);
    assert!(got.take().unwrap().is_none());
    r.c.settings().set("advanced_training/use", false);
    t::next_files(&[&r.root.join("demo_led_panel/good.png").to_string_lossy()]);
    assert_eq!(ask().get_advanced_note(), "");
    first::choice().unwrap().invoke_chosen("file".into());
    wait(30);
    assert_eq!(got.take().unwrap().unwrap().image.cols(), 640);
    r.said();
    t::next_files(&[&r.root.join("nothing.png").to_string_lossy()]);
    ask().invoke_chosen("file".into());
    wait(30);
    assert!(got.take().unwrap().is_none());
    r.says("message: Could not read nothing.png as an image.");
    ask().invoke_chosen("camera".into());
    assert!(t::until(60.0, || got.borrow().is_some()), "the camera's picture");
    let p = got.take().unwrap().expect("a picture");
    assert_eq!(p.extra["image_source"]["mode"], "camera");
    r.says("Picture taken as the camera sees it");
    assert_eq!(vs_ui::window::modals(), 0);

    // the best pictures, to choose from
    let image = r.c.job(&r.pid).unwrap().reference.unwrap();
    let c = |level: i64| {
        let mut tried = vs_engine::light_tuning::Try::default();
        (tried.level, tried.exposure_ms, tried.mean, tried.clip, tried.parts_found) = (level, Some(10.0), 0.4, 0.01, 12);
        vs_station::controller::Candidate { image: image.clone(), tried }
    };
    let chosen = Rc::new(RefCell::new(vec![]));
    let to = chosen.clone();
    let pick = ai::pick(None, "New application", vec![c(128), c(89), c(166)], move |i| to.borrow_mut().push(i)).unwrap();
    let top = t::dialog(1060, 760);
    assert_eq!(pick.get_caption(), "Clearest, chosen by the AI. Light 128, 10 ms, 40% grey, 1.0% burnt out, 12 components found by the AI");
    for look in ["light", "dark"] {
        theme::apply(look);
        wait(50);
        t::save(&top, out(&format!("best-{look}")));
    }
    theme::apply("light");
    t::key(&top, Key::RightArrow);
    assert_eq!(pick.get_caption(), "Light 89, 10 ms, 40% grey, 1.0% burnt out, 12 components found by the AI");
    t::key(&top, Key::Return);
    assert_eq!(chosen.take(), [Some(1)]);
}

#[test]
fn windows() {
    t::no_screen();
    theme::apply("light");
    bars();
    let r = Rig::new();
    job_editor(&r);
    tool_editor(&r);
    training(&r);
    dialogs(&r);
    // everything closes with the program
    r.all.open_job(&r.pid);
    r.all.open_tool(&r.pid, "lot_code");
    r.editor().ui.invoke_command("continuous".into());
    assert!(r.c.view().continuous);
    assert!(r.all.close(None));
    wait(30);
    assert!(!r.c.view().continuous, "what the editor started ends with it");
    assert!(t::until(30.0, || !r.c.view().running));
    assert!(r.all.job_editor(&r.pid).is_none() && r.all.tool_editor(&r.pid, "lot_code").is_none());
    // Picture settings asked for from elsewhere: the job editor opens with it
    assert!(r.c.set_source(&r.pid, &json!({"mode": "camera", "camera": 0}), true));
    wait(50);
    r.all.picture_settings(&r.pid);
    let e = r.editor();
    assert_eq!(e.ui.get_side(), 2);
    r.all.picture_settings(&r.pid); // open already: the same window and panel
    assert!(Rc::ptr_eq(&e, &r.editor()) && e.ui.get_side() == 2);
    // the program wants to end: it hears the answer, and only after Save is the editor gone and the recipe changed
    let q = e.ui.global::<PictureData>();
    q.invoke_black_edited(44.0); // 30 was saved above
    let heard = Rc::new(RefCell::new(vec![]));
    let ask = |button: &str| {
        let to = heard.clone();
        r.all.ask_close(Box::new(move |yes| to.borrow_mut().push(yes)));
        assert!(heard.borrow().is_empty(), "nothing is said before the answer");
        assert_eq!(vs_ui::dialogs::asked().map(|q| q.2), Some(["Save", "Discard", "Cancel"].map(String::from).to_vec()));
        vs_ui::dialogs::answer(button);
        t::until(10.0, || !heard.borrow().is_empty());
        wait(50);
        heard.take()
    };
    assert_eq!(ask("Cancel"), [false]);
    assert!(Rc::ptr_eq(&e, &r.editor()) && e.ui.get_side() == 2);
    assert_eq!(ask("Save"), [true]);
    assert!(r.all.job_editor(&r.pid).is_none());
    assert_eq!(r.c.job(&r.pid).unwrap().spec["image_source"]["colour"]["black"].as_f64(), Some(44.0));
    vs_shell::uninstall();
    let n = FAULTS.with_borrow(Vec::len);
    if n > 0 {
        panic!("{n} faults, said above");
    }
}
