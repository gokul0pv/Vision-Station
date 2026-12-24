//! A job, a station and a job editor without a screen, for this crate's tests.
#![allow(dead_code)]
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use vs_canvas::types::{Event, Roi};
use vs_canvas::Canvas;
use vs_core::py::equal;
use vs_cv::{ops, Mat};
use vs_light::fake::{self, light_opener, SharedController};
use vs_light::{reader::Outside, Env, Light, RealClock};
use vs_station::{Controller, Settings, Setup};
use vs_win_tools::{Host, SidePanel};

pub const PID: &str = "app/a";

/// `.check/<name>` or where the variable says.
pub fn cases(variable: &str, name: &str) -> PathBuf {
    let own = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.check").join(name);
    std::path::absolute(std::env::var_os(variable).map_or(own, PathBuf::from)).unwrap()
}
/// The recording `<name>/<name>.jsonl` and the later one with the cases it left out, each with the folder of its pictures.
pub fn recorded(name: &str) -> Vec<(PathBuf, Vec<Value>)> {
    let all = cases("VS_TOOLS_CASES", "win-tools");
    [all.join(name), all.join("more").join(name)].map(|d| (d.clone(), lines(&d.join(format!("{name}.jsonl"))))).into()
}
pub fn lines(file: &Path) -> Vec<Value> {
    let text = std::fs::read_to_string(file).unwrap_or_else(|_| panic!("{} is missing: tools/record_win_tools.py", file.display()));
    text.lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}
pub fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}
pub fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("a number: {v}"))
}
pub fn st(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
pub fn roi(v: &Value) -> Option<Roi> {
    (!v.is_null()).then(|| std::array::from_fn(|i| num(&v[i]) as i64))
}
pub fn read(p: &Path) -> Mat {
    vs_engine::imio::imread(p, ops::IMREAD_COLOR).unwrap()
}

/// Where the two differ, by name.
pub fn differ(mine: &Value, python: &Value, at: &str, out: &mut Vec<String>) {
    match (mine, python) {
        (Value::Object(a), Value::Object(b)) => {
            for k in b.keys().chain(a.keys().filter(|k| !b.contains_key(*k))) {
                differ(a.get(k).unwrap_or(&Value::Null), b.get(k).unwrap_or(&Value::Null), &format!("{at}.{k}"), out);
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => a.iter().zip(b).enumerate().for_each(|(i, (a, b))| differ(a, b, &format!("{at}[{i}]"), out)),
        _ if equal(mine, python) => {}
        _ => out.push(format!("{at}: rust {} python {}", cut(mine), cut(python))),
    }
}
fn cut(v: &Value) -> String {
    v.to_string().chars().take(300).collect()
}
/// How many answers a value holds.
pub fn count(v: &Value) -> usize {
    match v {
        Value::Object(o) => o.values().map(count).sum(),
        Value::Array(a) => a.iter().map(count).sum::<usize>().max(1),
        _ => 1,
    }
}

pub struct Bench {
    pub c: Controller,
    pub lamp: SharedController,
    pub said: Arc<Mutex<Vec<String>>>,
    pub root: PathBuf,
}
impl Drop for Bench {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}
impl Bench {
    /// One job, "A", with this recipe and reference.
    pub fn new(spec: Value, reference: Option<&Mat>, setup: impl FnOnce(&mut Setup)) -> Bench {
        Bench::of("a", spec, reference, setup)
    }
    /// The same as job `app/<id>`.
    pub fn of(id: &str, spec: Value, reference: Option<&Mat>, setup: impl FnOnce(&mut Setup)) -> Bench {
        thread_local!(static N: Cell<u32> = const { Cell::new(0) });
        N.set(N.get() + 1);
        let root = std::env::temp_dir().join(format!("vs-win-tools-{}-{:?}-{}", std::process::id(), std::thread::current().id(), N.get()));
        let _ = std::fs::remove_dir_all(&root);
        let f = root.join("app/sides").join(id);
        std::fs::create_dir_all(f.join("models")).unwrap();
        if let Some(m) = reference {
            assert!(vs_engine::imio::imwrite(&f.join("reference.png"), m, &[], None));
        }
        let mut all = json!({"id": id, "name": id, "tools": []});
        all.as_object_mut().unwrap().extend(spec.as_object().cloned().unwrap_or_default());
        std::fs::write(f.join("project.json"), all.to_string()).unwrap();
        std::fs::write(root.join("app/job.json"), json!({"name": "App", "sides": [{"id": id, "name": id.to_uppercase()}]}).to_string()).unwrap();
        let lamp = fake::controller(1, 90);
        let mut s = Setup::new(&root, Arc::new(Settings::in_memory()));
        // never this computer's own camera: a test that needs one brings a fake
        s.start_camera = Arc::new(|_, _| panic!("a test asked for a real camera"));
        s.light = Light::with(Env { opener: light_opener("COM7", &lamp), clock: Arc::new(RealClock), log: Arc::new(|_| {}) });
        s.scanner = Outside { opener: Arc::new(|_| Err("no port".into())), ports: Arc::new(Vec::new), clock: Arc::new(RealClock) };
        setup(&mut s);
        let c = Controller::new(s).unwrap();
        let said: Arc<Mutex<Vec<String>>> = Arc::default();
        let to = said.clone();
        c.listen(move |e| match e {
            vs_station::Event::Status { text, .. } => to.lock().unwrap().push(text),
            vs_station::Event::Message { text, .. } => to.lock().unwrap().push(format!("message: {text}")),
            _ => {}
        });
        Bench { c, lamp, said, root }
    }
    pub fn job(&self) -> vs_station::JobNow {
        self.c.job(PID).unwrap()
    }
}

/// The job editor's part: a canvas nobody sees.
pub struct Editor {
    pub c: Controller,
    pub canvas: RefCell<Canvas>,
    pub drawing: RefCell<Option<Box<dyn FnOnce(Roi)>>>,
    pub said: RefCell<Vec<String>>,
    pub live: RefCell<Option<Mat>>,
    pub lives: Cell<usize>,
    pub closed: Cell<usize>,
    /// what "Use as good reference" gets
    pub takes: Cell<bool>,
    pub references: RefCell<Vec<Mat>>,
    /// what "Let the AI choose" does to the job; None: cancelled
    pub ai: RefCell<Option<Box<dyn Fn(&Controller)>>>,
}
impl Editor {
    pub fn new(c: &Controller) -> Rc<Editor> {
        let mut canvas = Canvas::new();
        canvas.resize(800.0, 600.0);
        if let Some(m) = c.job(PID).unwrap().reference.as_ref() {
            canvas.set_image(Some(m), false);
        }
        Rc::new(Editor {
            c: c.clone(), canvas: RefCell::new(canvas), drawing: RefCell::default(), said: RefCell::default(), live: RefCell::default(), lives: Cell::new(0),
            closed: Cell::new(0), takes: Cell::new(true), references: RefCell::default(), ai: RefCell::default(),
        })
    }
    /// The canvas' own events, as the editor hands them on.
    pub fn tell(&self, p: &dyn SidePanel) -> usize {
        let events = self.canvas.borrow_mut().take_events();
        events.iter().filter(|e| p.on_canvas(e)).count()
    }
    pub fn event(&self, p: &dyn SidePanel, e: Event) {
        assert!(p.on_canvas(&e), "{e:?} is the panel's own");
    }
}
impl Host for Editor {
    fn controller(&self) -> Controller {
        self.c.clone()
    }
    fn pid(&self) -> String {
        PID.into()
    }
    fn with_window(&self, _: &mut dyn FnMut(&slint::Window)) {}
    fn canvas(&self, f: &mut dyn FnMut(&mut Canvas)) {
        f(&mut self.canvas.borrow_mut());
    }
    fn draw_box(&self, then: Box<dyn FnOnce(Roi)>) {
        *self.drawing.borrow_mut() = Some(then);
    }
    fn draw_no_box(&self) {
        *self.drawing.borrow_mut() = None;
    }
    fn show_live(&self, picture: Option<&Mat>) {
        *self.live.borrow_mut() = picture.cloned();
        self.lives.set(self.lives.get() + 1);
    }
    fn set_reference(&self, picture: &Mat) -> bool {
        if self.takes.get() {
            self.references.borrow_mut().push(picture.clone());
        }
        self.takes.get()
    }
    fn ai_reference(&self, done: Box<dyn FnOnce(bool)>) {
        let ai = self.ai.borrow_mut().take();
        if let Some(f) = &ai {
            f(&self.c);
        }
        done(ai.is_some());
    }
    fn status(&self, text: &str, _: u64) {
        self.said.borrow_mut().push(text.into());
    }
    fn closed(&self) {
        self.closed.set(self.closed.get() + 1);
    }
}

/// The recorder's one number for a picture.
pub fn sum_of(m: &Mat) -> i64 {
    m.to_vec::<u8>().iter().enumerate().map(|(i, v)| i64::from(*v) * (i as i64 % 65521 + 1)).sum()
}
/// Vision Station controls the light, at this brightness.
pub fn light_on(b: &Bench, own: &Value) {
    let mut cfg = b.c.light().cfg();
    cfg.extend(json!({"enabled": true, "port": "COM7", "set_brightness": true, "brightness": [own, 255, 255, 255]}).as_object().cloned().unwrap());
    b.c.apply_light(&cfg);
    std::thread::sleep(std::time::Duration::from_millis(100));
}
pub fn camera(family: &str) -> vs_camera::fake::FakeDevice {
    use vs_camera::fake::{Family, FakeDevice};
    FakeDevice::new(match family {
        "usb" => Family::Usb3,
        "gige" => Family::GigeClassic,
        _ => Family::Minimal,
    })
}
/// Compared, or what differs in the first few.
pub fn report(what: &str, sessions: usize, steps: usize, n: usize, bad: &[String]) {
    println!("{what}: {sessions} sessions, {steps} steps, {n} answers compared, {} differ", bad.len());
    // a few of every kind: the name of what differs, without numbers
    let mut seen: std::collections::BTreeMap<String, usize> = Default::default();
    for d in bad {
        let at = d.split(": ").nth(1).unwrap_or(d).chars().filter(|c| !c.is_ascii_digit()).collect();
        let k = seen.entry(at).or_default();
        *k += 1;
        if *k < 4 {
            println!("   {d}");
        }
    }
    seen.iter().for_each(|(k, n)| println!("   {n} x {k}"));
    assert!(bad.is_empty());
}

/// A folder with all that is in it.
pub fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let (a, b) = (e.path(), to.join(e.file_name()));
        if a.is_dir() { copy(&a, &b) } else { let _ = std::fs::copy(a, b).unwrap(); }
    }
}
