//! Whole sessions as Python's window went through them (tools/record_station.py
//! edit, jobs, run, more and ai): the same steps, and after every one the same things
//! asked, said, shown and written.
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use vs_camera::CameraSettings;
use vs_engine::imio;
use vs_core::py::Dict;
use vs_cv::Mat;
use vs_light::fake::{light_opener, reader_opener, Barcodes, SharedBarcodes, SharedController};
use vs_light::reader::Outside;
use vs_light::{Env, Light, RealClock};
use vs_station::recipe::Shape;
use vs_station::source::Camera;
use vs_station::{Answer, Asked, Controller, Event, JobNow, Said, Settings, Setup, Tone};

const PICS: i64 = 14;

fn cases() -> PathBuf {
    let own = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.check/station");
    std::fs::canonicalize(std::env::var_os("VS_STATION_CASES").map_or(own.into(), PathBuf::from)).expect("run tools/record_station.py")
}
fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}
fn st(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
fn strings(v: &Value) -> Vec<String> {
    list(v).iter().map(|x| st(x).to_string()).collect()
}
fn dict(v: &Value) -> Dict {
    v.as_object().cloned().unwrap_or_default()
}
fn on(v: &Value) -> bool {
    v.as_bool().unwrap_or(false)
}
fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

// ------------------------------------------------------------- the hardware
struct World {
    pics: Vec<Mat>,
    /// what is before the camera
    k: Mutex<Option<i64>>,
    lamp: SharedController,
    light: Mutex<Option<Arc<Light>>>,
    scanner: SharedBarcodes,
    /// a longer exposure gives a brighter picture (the AI's sessions)
    exposes: AtomicBool,
    /// the last run's end
    ended: Mutex<Option<Instant>>,
}
struct Eye {
    index: i64,
    w: Arc<World>,
    said: Mutex<String>,
    settings: Mutex<CameraSettings>,
    alive: Mutex<bool>,
}
impl Eye {
    fn look(&self, ms: Option<f64>) -> Option<Mat> {
        let k = *self.w.k.lock().unwrap();
        *self.said.lock().unwrap() = if k.is_none() { "no frame came".into() } else { String::new() };
        let m = self.w.pics[((k? + self.index) % PICS) as usize].clone();
        if !self.w.light.lock().unwrap().as_ref().is_some_and(|l| l.enabled()) {
            return Some(m);
        }
        let (lit, level) = self.w.lamp.lock().unwrap().channels[&1];
        // 10 ms: as it is
        let f = ms.filter(|m| *m != 0.0 && self.w.exposes.load(Ordering::Relaxed)).map_or(1000, |m| vs_engine::py::rf(m * 100.0, 0) as i64);
        let level = if lit { level } else { 0 } * f;
        let mut v = vec![];
        for y in 0..m.rows() {
            v.extend(m.row::<u8>(y).iter().map(|p| (*p as i64 * level / 255_000).min(255) as u8));
        }
        Some(Mat::from_slice(m.rows(), m.cols(), m.channels(), &v))
    }
}
impl Camera for Eye {
    fn backend(&self) -> Option<String> {
        Some("fake".into())
    }
    fn is_alive(&self) -> bool {
        *self.alive.lock().unwrap()
    }
    fn last_error(&self) -> String {
        self.said.lock().unwrap().clone()
    }
    fn model(&self) -> String {
        "Fake".into()
    }
    fn get_frame(&self) -> Option<Mat> {
        self.look(None)
    }
    fn frame_after(&self, _: usize, _: f64) -> Option<Mat> {
        self.look(None)
    }
    fn frame_at_exposure(&self, ms: Option<f64>, _: usize, _: f64, _: Option<f64>) -> Option<Mat> {
        self.look(ms)
    }
    fn settings(&self) -> CameraSettings {
        self.settings.lock().unwrap().clone()
    }
    fn update_settings(&self, s: &CameraSettings) {
        *self.settings.lock().unwrap() = s.clone();
    }
    fn stop(&self) {
        *self.alive.lock().unwrap() = false;
    }
}

// -------------------------------------------------------------- the session
#[derive(Default)]
struct Heard {
    said: Vec<Value>,
    asks: Vec<Value>,
    ran: Vec<Value>,
    beeps: i64,
    /// stop a continuous run after so many
    left: Option<(usize, Controller)>,
}
struct Session {
    base: PathBuf,
    /// None while the program is started again
    c: Option<Controller>,
    w: Arc<World>,
    set: Arc<Settings>,
    heard: Arc<Mutex<Heard>>,
    previews: Arc<Mutex<Map<String, Value>>>,
    /// the settings are compared too
    kept: bool,
    parallel: bool,
    /// the results so far, here and in Python
    order: [Order; 2],
}
/// Results in the order they came. Jobs run side by side end in any order, in
/// Python too: those of one such run are compared by their job, all others in
/// their order.
#[derive(Default)]
struct Order {
    runs: usize,
    /// run, job, not passed, side by side
    all: Vec<(usize, String, bool, bool)>,
}
impl Order {
    /// A step's `ran`; given back with a side by side run's in the jobs' order.
    fn ran(&mut self, ran: &Value, parallel: bool) -> Value {
        let mut out = vec![];
        for part in list(ran).split_inclusive(|r| r[0] == "finished") {
            let mut part = part.to_vec();
            for r in part.iter().filter(|r| r[0] == "result") {
                self.all.push((self.runs, st(&r[1]).into(), r[2] != "PASS", parallel));
            }
            if parallel {
                let n = part.len() - part.iter().filter(|r| r[0] == "finished").count();
                part[..n].sort_by_key(|r| r.to_string());
            }
            self.runs += 1;
            out.extend(part);
        }
        json!(out)
    }
    /// What the rows of the queue, the newest first, are of.
    fn newest(&self, failures: bool) -> Vec<&(usize, String, bool, bool)> {
        self.all.iter().rev().filter(|r| r.2 || !failures).collect()
    }
    fn rows(&self, rows: &Value, failures: bool) -> Value {
        let of = self.newest(failures);
        if of.len() < list(rows).len() {
            return rows.clone();
        }
        let mut l: Vec<_> = list(rows).iter().zip(of).enumerate().collect();
        l.sort_by_key(|(i, (_, o))| (std::cmp::Reverse(o.0), if o.3 { o.1.clone() } else { String::new() }, *i));
        l.into_iter().map(|(_, (r, _))| r.clone()).collect()
    }
}
fn open(base: &Path, w: &Arc<World>, set: &Arc<Settings>, heard: &Arc<Mutex<Heard>>, previews: &Arc<Mutex<Map<String, Value>>>) -> Controller {
    let light = Light::with(Env { opener: light_opener("COM7", &w.lamp), clock: Arc::new(RealClock), log: Arc::new(|_| {}) });
    *w.light.lock().unwrap() = Some(light.clone());
    let eyes = w.clone();
    let scanner = Outside { opener: reader_opener(&["COM1"], ("COM1", 9600, "E"), &w.scanner, Arc::new(RealClock)), ports: Arc::new(|| vec!["COM1".into()]), clock: Arc::new(RealClock) };
    let start = Arc::new(move |index: i64, s: Option<&CameraSettings>| {
        Arc::new(Eye { index, w: eyes.clone(), said: Default::default(), settings: Mutex::new(s.cloned().unwrap_or_default()), alive: Mutex::new(true) }) as Arc<dyn Camera>
    });
    let c = Controller::new(Setup { root: base.join("root"), settings: set.clone(), start_camera: start, light, scanner, results_only: false }).unwrap();
    let (h, p, w) = (heard.clone(), previews.clone(), w.clone());
    c.listen(move |e| {
        let mut g = h.lock().unwrap();
        match e {
            Event::Status { text, ms } => g.said.push(json!([text, ms])),
            Event::Message { tone, title, text } => g.asks.push(json!([if tone == Tone::Warn { "warn" } else { "info" }, title, text])),
            Event::Beep => g.beeps += 1,
            Event::Result { pid, result } => g.ran.push(json!(["result", pid, result.text("verdict")])),
            Event::NotInspected { pid, why } => g.ran.push(json!(["error", pid, why])),
            Event::RunFinished => {
                g.ran.push(json!(["finished"]));
                *w.ended.lock().unwrap() = Some(Instant::now());
                if let Some((n, c)) = g.left.take() {
                    if n > 1 {
                        g.left = Some((n - 1, c));
                    } else {
                        drop(g);
                        c.stop();
                    }
                }
            }
            Event::Preview { pid, result } => {
                p.lock().unwrap().insert(pid, brief(&result.json));
            }
            _ => {}
        }
    });
    c
}
fn brief(r: &Value) -> Value {
    let tools: Vec<_> = list(&r["tools"]).iter().map(|t| json!([t["tool_id"], t["type"], t["status"], t["message"], t["score"].as_f64()])).collect();
    json!({"verdict": r["verdict"], "aborted": r["aborted"], "barcode": r["barcode"], "ng": r["barcode_ng"], "saved": list(&r["saved_paths"]).len(), "tools": tools})
}
/// zlib's adler32, as Python's fingerprint of a picture
fn summed(m: Option<&Mat>) -> Value {
    let Some(m) = m else { return Value::Null };
    let (mut a, mut b) = (1u32, 0u32);
    for y in 0..m.rows() {
        for p in m.row::<u8>(y) {
            a = (a + *p as u32) % 65521;
            b = (b + a) % 65521;
        }
    }
    json!([[m.rows(), m.cols(), m.channels()], (b << 16) | a])
}
fn shape(v: &Value) -> Shape {
    let g = &v[1];
    let roi = [0, 1, 2, 3].map(|i| num(&g["roi"][i]));
    let angle = num(&g["angle"]);
    match st(&v[0]) {
        "polygon" => Shape::Polygon(list(&g["points"]).iter().map(|p| [num(&p[0]), num(&p[1])]).collect()),
        "ellipse" => Shape::Ellipse { roi, angle },
        _ => Shape::Rect { roi, angle },
    }
}

impl Session {
    fn new(n: i64, part: &str, base: PathBuf, pics: Vec<Mat>) -> Session {
        let _ = std::fs::remove_dir_all(&base);
        copy(&cases().join(part).join(n.to_string()), &base, &base.to_string_lossy());
        let lamp = vs_light::fake::controller(1, 90);
        let w = Arc::new(World { pics, k: Mutex::new(Some(0)), lamp, light: Mutex::default(), scanner: Arc::new(Mutex::new(Barcodes::default())), exposes: AtomicBool::new(false), ended: Mutex::default() });
        let (set, heard, previews) = (Arc::new(Settings::in_memory()), Arc::default(), Arc::default());
        let c = Some(open(&base, &w, &set, &heard, &previews));
        Session { base, c, w, set, heard, previews, kept: matches!(part, "more" | "ai"), parallel: false, order: Default::default() }
    }
    fn c(&self) -> &Controller {
        self.c.as_ref().unwrap()
    }
    fn settle(&self, quiet: f64) {
        let t0 = Instant::now();
        // a board waits for a picture in a folder: looked for every 300 ms
        let v = self.c().view();
        let folder = |j: &vs_station::view::JobRow| self.c().job(&j.pid).is_some_and(|j| j.source["mode"] == "folder");
        let quiet = if v.barcode.at.stage == "board" && v.jobs.iter().any(folder) { quiet.max(0.45) } else { quiet };
        let (mut last, mut seen) = (t0, (true, 0, 0, 0));
        while t0.elapsed() < Duration::from_secs(25) {
            let v = self.c().view();
            let finding = v.barcode.at.stage == "finding" || (self.leaving(&v) && t0.elapsed().as_secs_f64() < 1.5);
            let h = self.heard.lock().unwrap();
            let now = (v.running || finding, h.said.len(), h.ran.len(), h.asks.len());
            drop(h);
            if now != seen || now.0 {
                (seen, last) = (now, Instant::now());
            } else if last.elapsed().as_secs_f64() >= quiet {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("the station did not come to rest");
    }
    /// A code is held, its board is gone: the reader notices at its next read.
    fn leaving(&self, v: &vs_station::view::View) -> bool {
        let at = &v.barcode.at;
        let cfg = self.set.barcode().unwrap();
        at.held.as_ref().is_some_and(|h| !h.is_empty() && self.w.scanner.lock().unwrap().board.as_ref() != Some(h))
            && !["finding", "error"].contains(&at.stage) && cfg["mode"] == "auto" && cfg["auto_trigger"] == "always"
    }
    /// A run lets go of the light a moment (off_after_ms, 300 at first) after its end.
    fn dark(&self) {
        let ended = *self.w.ended.lock().unwrap();
        self.settle(ended.map_or(0.0, |e| 0.4 - e.elapsed().as_secs_f64()).max(0.03));
    }
    /// What was made, by its id: Python gives it also when it was not opened
    /// after (Cancel); here it is found among the applications and their jobs.
    fn made(&self, f: impl FnOnce() -> Option<String>) -> Value {
        let all = || {
            let mut l = vec![];
            for (app, _) in self.c().applications() {
                let job = std::fs::read(self.base.join("root").join(&app).join("job.json")).unwrap_or_default();
                let job: Value = serde_json::from_slice(&job).unwrap_or_default();
                l.extend(list(&job["sides"]).iter().map(|s| format!("{app}/{}", st(&s["id"]))));
                l.push(app);
            }
            l
        };
        let before = all();
        json!(f().or_else(|| all().into_iter().filter(|a| !before.contains(a)).min_by_key(String::len)))
    }
    /// A command with its questions answered as they were in Python; None:
    /// left without an answer.
    fn ask<T>(&self, answers: &Value, f: impl Fn(&Controller, &Said) -> Asked<T>) -> Option<T> {
        self.ask_on(&mut Said::nothing(), answers, f)
    }
    /// ...going on from what was answered before.
    fn ask_on<T>(&self, said: &mut Said, answers: &Value, f: impl Fn(&Controller, &Said) -> Asked<T>) -> Option<T> {
        for _ in 0..9 {
            let a = match f(self.c(), said) {
                Ok(v) => return Some(v),
                Err(a) => a,
            };
            self.heard.lock().unwrap().asks.push(json!(["ask", a.title, a.text]));
            let key = match a.title.as_str() {
                "Unsaved changes" => "unsaved",
                "Recover job edits" => "draft",
                _ if a.text.contains("is not finished (") => "board",
                _ if a.text.contains("assword") => "password",
                _ if matches!(a.kind, vs_station::AskKind::Text { .. }) => "text",
                _ => "sure",
            };
            let answer = match (key, answers[key].as_str()?) {
                ("text" | "password", t) => Answer::Text(t.into()),
                (_, "yes") => Answer::Yes,
                (_, "save") => Answer::Save,
                (_, "discard") => Answer::Discard,
                ("draft", "no") => Answer::No,
                _ => return None,
            };
            *said = said.clone().with(a.q, answer);
        }
        panic!("asked without end");
    }
    /// The arguments with this session's own folder in them.
    fn own(&self, v: &Value) -> Value {
        let b = serde_json::to_string(&self.base.to_string_lossy()).unwrap();
        serde_json::from_str(&v.to_string().replace("<base>", b.trim_matches('"'))).unwrap()
    }
    fn job(&self, pid: &str) -> JobNow {
        self.c().job(pid).unwrap_or_else(|| panic!("no job {pid}"))
    }
    fn pic(&self, name: &str) -> PathBuf {
        self.base.join("pics").join(format!("{name}.png"))
    }

    // --------------------------------------------------------- the steps
    fn act(&mut self, step: &Value) -> Value {
        let (a, ans) = (self.own(&step["args"]), &step["answers"]);
        let c = self.c().clone();
        let (p, t) = (st(&a[0]), st(&a[1]));
        let ids = strings(&a[1]);
        let k = |v: &Value| v.as_str().map_or(v.to_string(), String::from);
        match st(&step["do"]) {
            "start" => Value::Null,
            "open_editor" => json!(self.ask(ans, |c, s| c.open_editor(p, s)).unwrap_or(false)),
            "add" => json!(c.add_tool(p, t, a[2].is_array().then(|| shape(&a[2])).as_ref()).map(|x| x.id)),
            "here" => {
                c.region_here(p, t, &shape(&a[2]));
                Value::Null
            }
            "length" => json!(c.add_length_check(p, [num(&a[1][0]), num(&a[1][1])], [num(&a[2][0]), num(&a[2][1])], num(&a[3]), a[4].as_f64()).map(|x| x.id)),
            "delete" => {
                c.delete_tools(p, &ids);
                Value::Null
            }
            "move" => {
                c.move_tool(p, t, num(&a[2]) as i32);
                Value::Null
            }
            "toggle" => {
                c.toggle_tool(p, t);
                Value::Null
            }
            "rename_tool" => {
                c.rename_tool(p, t, st(&a[2]));
                Value::Null
            }
            "duplicate" => json!(c.duplicate_tools(p, &ids)),
            "params" => {
                c.set_params(p, t, dict(&a[2]));
                Value::Null
            }
            "angle" => {
                c.set_angle(p, t, num(&a[2]));
                Value::Null
            }
            "box" | "polygon" => {
                let spec = self.job(p).spec;
                let now = &list(&spec["tools"]).iter().find(|x| x["id"] == t).unwrap()["params"];
                let kind = now["shape"].as_str().unwrap_or("rect");
                let g = match st(&step["do"]) {
                    "box" => json!([kind, {"roi": a[2], "angle": now["angle"]}]),
                    _ => json!([kind, {"points": a[2]}]),
                };
                c.set_region(p, t, &shape(&g));
                Value::Null
            }
            "lock" => {
                c.lock_region(p, t, on(&a[2]));
                Value::Null
            }
            "group_threshold" => {
                c.set_group_threshold(p, &ids, num(&a[2]));
                Value::Null
            }
            "group_texts" => {
                c.teach_group_texts(p, &ids);
                Value::Null
            }
            "group_on" => {
                c.set_group_enabled(p, &ids, on(&a[2]));
                Value::Null
            }
            "links" => {
                let j = self.job(p);
                let got = |id: &str| j.last.as_ref().and_then(|r| r.tools().iter().find(|t| t["tool_id"] == id).cloned());
                let mut out = vec![];
                for d in list(&j.spec["tools"]) {
                    for i in vs_core::terminals::inputs(d) {
                        for s in list(&j.spec["tools"]) {
                            for o in vs_core::terminals::outputs(s, got(st(&s["id"])).as_ref()) {
                                if c.can_link(p, (st(&d["id"]), &i.0), (st(&s["id"]), &o.0)) {
                                    out.push(json!([d["id"], i.0, s["id"], o.0]));
                                }
                            }
                        }
                    }
                }
                json!(out)
            }
            "link" => json!(c.link(p, (t, st(&a[2])), (st(&a[3]), st(&a[4])))),
            "unlink" => {
                c.unlink(p, t, st(&a[2]));
                Value::Null
            }
            "undo" => json!(c.undo(p)),
            "redo" => json!(c.redo(p)),
            "save" => json!(c.save_job(p)),
            "save_all" => json!(c.save_all()),
            "discard" => {
                c.discard_changes();
                Value::Null
            }
            "reload" => {
                c.reload_job(p);
                Value::Null
            }
            "preview" => {
                self.previews.lock().unwrap().remove(p);
                if c.preview(p) {
                    let t0 = Instant::now();
                    while !self.previews.lock().unwrap().contains_key(p) && t0.elapsed().as_secs() < 20 {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }
                Value::Null
            }
            "reset_job" => {
                c.reset_job(p);
                Value::Null
            }
            "reference" => {
                let i = num(&a[1]) as i64;
                let m = if i < 0 { Mat::from_slice(60, 70, 3, &vec![0u8; 60 * 70 * 3]) } else { self.w.pics[i as usize].clone() };
                json!(c.set_reference(p, &m, false))
            }
            "reference_moved" => {
                let m = self.job(p).last.and_then(|r| r.input.clone()).expect("inspected before");
                json!(c.set_reference(p, &m, true))
            }
            "reference_file" => json!(c.set_reference_file(p, &self.pic(&k(&a[1])))),
            "source" => {
                let mut s = a[1].clone();
                for (key, v) in [("paths", json!([])), ("folder", json!("")), ("camera", json!(0))] {
                    if s.get(key).is_none() {
                        s[key] = v;
                    }
                }
                json!(c.set_source(p, &s, true))
            }
            "crash" => {
                c.stop();
                self.settle(0.02);
                c.light().shutdown();
                self.previews.lock().unwrap().clear();
                drop(c);
                self.c = None; // its port and its files are free first
                self.c = Some(open(&self.base, &self.w, &self.set, &self.heard, &self.previews));
                Value::Null
            }
            "new_app" => {
                let first = c.first_picture_file("New application", &self.pic(&k(&a[1])));
                self.made(|| first.and_then(|f| self.ask(ans, |c, s| c.new_application(p, &f, s))).flatten())
            }
            "add_job" => {
                let mut said = Said::nothing();
                if !self.ask_on(&mut said, ans, |c, s| c.may_add_job(Some(p), s)).unwrap_or(false) {
                    return Value::Null;
                }
                let first = c.first_picture_file("Add job", &self.pic(&k(&a[1])));
                self.made(|| first.and_then(|f| self.ask_on(&mut said, ans, |c, s| c.add_job(p, &f, s))).flatten())
            }
            "rename_job" => {
                self.ask(ans, |c, s| c.rename_job(p, s));
                Value::Null
            }
            "rename_project" => {
                self.ask(ans, |c, s| c.rename_project(s));
                Value::Null
            }
            "remove_job" => json!(self.ask(ans, |c, s| c.remove_job(p, s)).unwrap_or(false)),
            "open" => json!(self.ask(ans, |c, s| c.open_application(p, s)).unwrap_or(false)),
            "open_folder" => json!(self.ask(ans, |c, s| c.open_project_folder(Path::new(p), s)).unwrap_or(false)),
            "postable" => {
                let mut v: Vec<_> = c.postable().into_iter().flat_map(|j| j.1).flat_map(|t| t.1).map(|p| p.item).collect();
                v.sort();
                json!(v)
            }
            "posted" => {
                c.set_posted(strings(&a[0])).unwrap();
                Value::Null
            }
            "comms" => {
                c.communication(on(&a[0]), num(&a[1]) as u16, on(&a[2])).unwrap();
                Value::Object(c.comms_settings())
            }
            "output" => {
                c.set_result_output(p, on(&a[1]), on(&a[2])).unwrap();
                Value::Object(c.result_output())
            }
            "operator" => json!(self.ask(ans, |c, s| c.enter_operator_mode(s)).unwrap_or(false)),
            "leave_operator" => json!(self.ask(ans, |c, s| c.exit_operator_mode(s)).unwrap_or(false)),
            "password" => {
                self.set.set_password(p);
                Value::Null
            }
            "export" => json!(self.ask(ans, |c, s| c.export_package(&self.base.join("out.vsp"), on(&a[0]), s)).unwrap_or(false)),
            "import" => self.made(|| self.ask(ans, |c, s| c.import_package(&self.base.join(p), s)).flatten()),
            "history" => {
                let h = c.history(None);
                json!([h.jobs.iter().map(|j| json!([j.name, j.total, j.passed, j.yield_text, j.cycle])).collect::<Vec<_>>(), h.failing])
            }
            "keys" => {
                c.write_keys(p, &dict(&a[1]));
                Value::Null
            }
            "place" => {
                *self.w.k.lock().unwrap() = a[0].as_i64();
                Value::Null
            }
            "run" => {
                c.run_once();
                Value::Null
            }
            "run_job" => {
                c.run_job(p);
                Value::Null
            }
            "continuous" => {
                self.heard.lock().unwrap().left = Some((num(&a[0]) as usize, c.clone()));
                c.start_continuous(None);
                let t0 = Instant::now();
                while c.view().continuous && t0.elapsed().as_secs_f64() < 1.2 {
                    std::thread::sleep(Duration::from_millis(2));
                }
                c.stop();
                self.settle(0.03);
                self.heard.lock().unwrap().left = None;
                Value::Null
            }
            "code" => json!(c.barcode_scanned(p)),
            "send" => {
                // into a read that has just begun, as the recording does
                let (n, t0) = (self.w.scanner.lock().unwrap().lons, Instant::now());
                let auto = c.settings().barcode().unwrap()["mode"] == "auto";
                while auto && self.w.scanner.lock().unwrap().lons == n && t0.elapsed().as_secs_f64() < 1.6 {
                    std::thread::sleep(Duration::from_millis(2));
                }
                self.w.scanner.lock().unwrap().send(p.as_bytes());
                self.settle(0.25);
                Value::Null
            }
            "under" => {
                self.w.scanner.lock().unwrap().board = a[0].as_str().map(String::from);
                self.settle(0.6);
                Value::Null
            }
            "scan" => {
                let r = c.scan_now();
                self.settle(if c.settings().barcode().unwrap()["auto_scan_s"] == 2 { 3.0 } else { 0.5 });
                json!(r)
            }
            "read_again" => {
                let r = c.read_again();
                self.settle(0.4);
                json!(r)
            }
            "capture" => json!(c.capture_next()),
            "undo_job" => json!(c.undo_last_job()),
            "cancel" => json!(self.ask(ans, |c, s| c.cancel_board(s)).unwrap_or(false)),
            "reset_counts" => {
                c.reset_counts();
                Value::Null
            }
            "barcode" => {
                c.apply_barcode(&dict(&a[0]));
                self.settle(0.4);
                Value::Null
            }
            "xml" => Value::Object(c.apply_xml(&dict(&a[0]))),
            "results" => {
                c.apply_results(&dict(&a[0])).unwrap();
                Value::Null
            }
            "light" => {
                self.dark();
                c.apply_light(&dict(&a[0]));
                Value::Null
            }
            "dead" => {
                self.w.lamp.lock().unwrap().dead = on(&a[0]);
                Value::Null
            }
            "drop" => {
                let t = std::time::SystemTime::now() - Duration::from_secs(60);
                for (i, n) in list(&a[1]).iter().enumerate() {
                    let to = self.base.join(p).join(st(&n[0]));
                    let tmp = to.with_extension("tmp");
                    std::fs::copy(self.pic(&k(&n[1])), &tmp).unwrap();
                    std::fs::File::options().write(true).open(&tmp).unwrap().set_modified(t + Duration::from_secs(i as u64)).unwrap();
                    std::fs::rename(&tmp, &to).unwrap();
                }
                self.settle(1.3);
                Value::Null
            }
            "boxes" => {
                let spec = self.job(p).spec;
                let l: Vec<_> = list(&a[1]).iter().map(|b| (st(&b[0]).to_string(), b)).map(|(t, b)| {
                    let now = &find(&spec, &t)["params"];
                    let (roi, angle) = ([0, 1, 2, 3].map(|i| num(&b[1][i])), num(&now["angle"]));
                    (t, if now["shape"] == "ellipse" { Shape::Ellipse { roi, angle } } else { Shape::Rect { roi, angle } })
                }).collect();
                c.set_regions(p, &l);
                Value::Null
            }
            "advanced" => {
                c.set_advanced(on(&a[0]));
                Value::Null
            }
            "parallel" => {
                c.set_parallel(on(&a[0]));
                self.parallel = on(&a[0]);
                Value::Null
            }
            "lamp" => {
                self.dark();
                let mut cfg = c.light().cfg();
                cfg.extend(dict(&a[0]));
                c.apply_light(&cfg);
                Value::Null
            }
            "camera" => json!(c.apply_camera(a[0].as_i64().unwrap(), &CameraSettings::from_dict(&dict(&a[1])))),
            "shown" => {
                let v = c.view();
                let rows = if on(&a[1]) { &v.queue.failures } else { &v.queue.all };
                // the same result as in Python, whichever row it is here
                let (i, [mine, python]) = (num(&a[0]) as usize, [0, 1].map(|k| self.order[k].newest(on(&a[1]))));
                let i = python.get(i).and_then(|r| mine.iter().position(|m| m == r)).unwrap_or(i);
                let got = rows.get(i).and_then(|r| c.queue_picture(r.key));
                got.map_or(Value::Null, |(m, tools)| json!([summed(Some(&m)), tools.iter().map(|t| t["tool_id"].clone()).collect::<Vec<_>>()]))
            }
            "exports" => json!(c.export_history(&self.base.join("exported"), None).unwrap()),
            "exposes" => {
                self.w.exposes.store(on(&a[0]), Ordering::Relaxed);
                Value::Null
            }
            "ai" => self.ai(a[0].as_str(), st(&a[1]), a[2].as_u64().map(|k| k as usize), ans),
            "line" => self.line(&strings(&a[0])),
            "close" => {
                let r = self.ask(ans, |c, s| c.close(s)).unwrap_or(false);
                self.settle(0.05);
                json!(r)
            }
            other => panic!("no such step: {other}"),
        }
    }
    /// The AI reference picture: of a job, or for a new application or job.
    fn ai(&self, pid: Option<&str>, name: &str, which: Option<usize>, ans: &Value) -> Value {
        let c = self.c();
        let new_job = name.starts_with("job ");
        let mut said = Said::nothing();
        if new_job && !self.ask_on(&mut said, ans, |c, s| c.may_add_job(Some(name), s)).unwrap_or(false) {
            return Value::Null;
        }
        let title = if pid.is_some() { "AI reference image" } else if new_job { "Add job" } else { "New application" };
        let no = if pid.is_some() { json!(false) } else { Value::Null };
        let Some(r) = c.ai_reference(title, pid) else { return no };
        let t0 = Instant::now();
        let got = loop {
            assert!(t0.elapsed().as_secs() < 240, "the search does not end");
            match r.state().step {
                vs_station::controller::AiStep::Choose(l) => r.choose(which.map(|k| k % l.len())),
                vs_station::controller::AiStep::Done(p) => break p,
                vs_station::controller::AiStep::Ended => return no,
                _ => {}
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        match pid {
            Some(p) => json!(c.use_ai_reference(p, &got)),
            None => {
                let first = got.first();
                self.made(|| if new_job { self.ask_on(&mut said, ans, |c, s| c.add_job(name, &first, s)).flatten() } else {
                    self.ask(ans, |c, s| c.new_application(name, &first, s)).flatten()
                })
            }
        }
    }
    fn line(&self, texts: &[String]) -> Value {
        use std::io::{Read, Write};
        let port: u16 = self.c().comms_settings()["port"].as_u64().unwrap() as u16;
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).expect("the line listens");
        s.set_read_timeout(Some(Duration::from_millis(5))).unwrap();
        self.settle(0.05);
        let mut out = vec![json!([self.c().view().line])];
        for t in texts {
            s.write_all(format!("{t}\r\n").as_bytes()).unwrap();
            let (mut got, t0, mut last) = (vec![], Instant::now(), Instant::now());
            while t0.elapsed().as_secs() < 15 && (got.is_empty() || self.c().view().running || last.elapsed().as_millis() < 60) {
                let mut b = [0; 4096];
                if let Ok(n @ 1..) = s.read(&mut b) {
                    got.extend_from_slice(&b[..n]);
                    last = Instant::now();
                }
            }
            let text = String::from_utf8_lossy(&got).replace('\r', "");
            out.push(json!(text.trim_matches('\n').split('\n').collect::<Vec<_>>()));
        }
        drop(s);
        self.settle(0.1);
        json!(out)
    }

    // ------------------------------------------------------- what is seen
    fn look(&self) -> Map<String, Value> {
        self.c().written(Duration::from_secs(10));
        let v = self.c().view();
        let (b, q) = (&v.barcode, &v.queue);
        let cells = |r: &[vs_station::view::QueueRow]| r.iter().map(|r| r.cells.clone()).collect::<Vec<_>>();
        let mut m = Map::new();
        let mut put = |k: &str, x: Value| {
            m.insert(k.into(), x);
        };
        put("title", json!(v.title));
        put("app", json!(v.app));
        put("rows", json!(v.jobs.iter().map(|j| json!([format!("{}{}", j.name, if j.dirty { " *" } else { "" }), j.result, j.cycle, j.tip])).collect::<Vec<_>>()));
        put("tiles", Value::Object(v.jobs.iter().map(|j| (j.pid.clone(), json!([j.tile.badge, j.tile.status, j.tile.tone.name()]))).collect()));
        put("banner", json!([v.banner.tone.name(), v.banner.word, v.banner.text, v.banner.sub, v.banner.cycle_ms.is_some()]));
        put("failed", json!([v.failed.iter().map(|r| [&r.job, &r.check, &r.value, &r.limit]).collect::<Vec<_>>(), v.failed_title]));
        let some = |n: u64, t: &str| json!([n.to_string(), (n > 0).then_some(t)]);
        put("counts", json!([v.counts.line, some(v.counts.accept, "pass"), some(v.counts.reject, "fail"), [json!(v.counts.yield_text), json!(v.counts.yield_tone.map(Tone::name))], [json!(v.counts.cycle), Value::Null]]));
        put("heads", json!(q.heads));
        put("failure_heads", json!(q.failure_heads));
        put("queue", json!(cells(&q.all)));
        put("failures", json!(cells(&q.failures)));
        put("bar", json!({"visible": b.visible, "camera": b.camera, "text": b.text, "tone": b.tone.name(), "field": b.field, "rule": b.rule, "folder": b.folder}));
        let l = &b.at;
        put("loop", json!({"stage": l.stage, "step": l.step.map_or(-1, |s| s as i64), "text": l.text, "held": l.held, "auto": l.auto, "can_read_again": l.can_read_again, "can_scan": l.can_scan, "button": l.button}));
        put("xml", if v.xml.state.is_empty() { Value::Null } else { json!({"code": v.xml.code, "state": v.xml.state, "paths": v.xml.paths, "error": v.xml.error}) });
        put("line", json!([v.line, (!v.line.is_empty()).then(|| v.line_tone.name())]));
        put("running", json!([v.running, v.continuous]));
        put("operator", json!([v.operator_mode, v.operator]));
        put("devices", json!(v.devices.iter().map(|d| json!([d.key, d.icon, d.label, d.state, d.detail])).collect::<Vec<_>>()));
        put("posted", json!(self.c().posted()));
        let mut dirty: Vec<_> = v.jobs.iter().filter(|j| j.dirty).map(|j| j.pid.clone()).collect();
        dirty.sort();
        put("dirty", json!(dirty));
        let lt = self.c().light();
        let lamp = self.w.lamp.lock().unwrap().channels[&1];
        put("light", if lt.enabled() { json!([lt.sent_level(), lt.is_on(), lamp.1, lamp.0]) } else { Value::Null });
        put("board", v.board.as_ref().map_or(Value::Null, |b| {
            let mut d = json!({"title": b.title, "next": b.next, "tone": b.tone.name(), "open": b.open});
            if !b.next.contains("cancelled  -") {
                let mark = |s: &str| match s {
                    "pass" => "✓",
                    "fail" => "✗",
                    "busy" => "●",
                    "next" => "▶",
                    _ => "○",
                };
                d["count"] = json!(b.count);
                d["chips"] = json!(b.chips.iter().enumerate().map(|(i, c)| format!("{} {}. {}", mark(c.state), i + 1, c.name)).collect::<Vec<_>>());
                d["done"] = json!([b.done, b.of.max(1)]);
                if b.open {
                    d["capture"] = json!([b.capture, b.can_capture]);
                    d["undo"] = json!([b.undo, b.can_undo]);
                    d["cancel"] = json!(b.can_cancel);
                }
            }
            d
        }));
        if self.kept {
            let s = self.c().settings();
            let cameras = [0, 1].map(|i| s.camera(i).map(|c| c.to_dict()));
            put("kept", json!({"light": s.light(), "advanced": s.yes(vs_station::settings::ADVANCED, false), "cameras": cameras}));
        }
        let previews = self.previews.lock().unwrap();
        for j in &v.jobs {
            let n = self.job(&j.pid);
            put(&format!("job {}", j.pid), json!({
                "spec": *n.spec, "source": n.source, "says": n.source_text, "reference": summed(n.reference.as_ref()), "undo": j.undo, "redo": j.redo,
                "last": n.last.as_ref().map(|r| brief(&r.json)), "preview": previews.get(&j.pid), "current": summed(n.current.as_ref()),
            }));
        }
        let mut disk = Map::new();
        walk(&self.base, &self.base, &mut disk);
        put("disk", Value::Object(disk));
        let b = serde_json::to_string(&self.base.to_string_lossy()).unwrap();
        serde_json::from_str(&serde_json::to_string(&m).unwrap().replace(b.trim_matches('"'), "<base>")).unwrap()
    }
}
fn find<'a>(spec: &'a Dict, id: &str) -> &'a Value {
    list(&spec["tools"]).iter().find(|t| t["id"] == id).unwrap()
}
fn walk(top: &Path, dir: &Path, out: &mut Map<String, Value>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let (p, name) = (e.path(), e.file_name().to_string_lossy().into_owned());
        if p.is_dir() {
            if !(dir == top && (name == "pics" || name == "app")) {
                walk(top, &p, out);
            }
        } else if dir != top && !name.contains(".db") && ![".tmp", "-wal", "-shm"].iter().any(|x| name.ends_with(x)) {
            let read = || String::from_utf8_lossy(&std::fs::read(&p).unwrap_or_default()).into_owned();
            let v = if name.ends_with(".json") { serde_json::from_str(&read()).unwrap_or(Value::Null) } else if name.ends_with(".xml") || name.ends_with(".csv") { json!(read()) } else { json!(1) };
            out.insert(p.strip_prefix(top).unwrap().to_string_lossy().replace('\\', "/"), v);
        }
    }
}
fn copy(from: &Path, to: &Path, base: &str) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let (p, t) = (e.path(), to.join(e.file_name()));
        if p.is_dir() {
            copy(&p, &t, base);
        } else if p.extension().is_some_and(|x| x == "json") {
            std::fs::write(&t, std::fs::read_to_string(&p).unwrap().replace("<base>", base)).unwrap();
        } else {
            std::fs::copy(&p, &t).unwrap();
        }
    }
}

// ------------------------------------------------------------- the comparison
/// What two runs of the same program cannot share: how long an inspection
/// took, and the time of day.
struct Plain(Vec<(regex::Regex, &'static str)>, u64);
impl Plain {
    /// `kept`: the session's own files, whose times both sides have; a file
    /// written later has a time of its own (a draft names its picture's).
    fn new(kept: &Path) -> Plain {
        fn newest(dir: &Path) -> u64 {
            std::fs::read_dir(dir).unwrap().flatten().map(|e| {
                if e.path().is_dir() { newest(&e.path()) } else { e.metadata().unwrap().modified().unwrap().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 }
            }).max().unwrap_or(0)
        }
        Plain([(r"\b\d+ ms\b|\b\d+\.\d s\b", "# ms"), (r"\d{4}-\d\d-\d\d", "#day"), (r"\d\d:\d\d:\d\d(\.\d+)?", "#time"), (r"\d{8}[_-]\d{6}([_-]\d{3,6})?", "#stamp"), (r"(^|\D)\d{6}_\d{3}(\D|$)", "${1}#stamp${2}"), (r"^(RESULT .* (?:PASS|FAIL)) \d+ ", "$1 # "), (r"\b20\d{6}\b", "#day"), (r"_1\d{9}(/|$)", "_#epoch${1}"), (r"\b\d+ kB", "# kB"), (r"\b\d+ s left", "# s left"), (r"\bin \d+ s\.", "in # s."), (r",(PASS|FAIL),\d+(\.\d+)?,", ",$1,#,")]
            .map(|(r, t)| (regex::Regex::new(r).unwrap(), t)).into(), newest(kept))
    }
    fn text(&self, s: &str) -> String {
        self.0.iter().fold(s.to_string(), |s, (r, t)| r.replace_all(&s, *t).into_owned())
    }
    fn of(&self, v: &Value) -> Value {
        match v {
            Value::String(s) => json!(self.text(s)),
            Value::Number(n) if n.as_u64().is_some_and(|n| n > self.1) => json!("#written now"),
            Value::Array(a) => a.iter().map(|x| self.of(x)).collect(),
            Value::Object(o) => {
                let mut l: Vec<_> = o.iter().map(|(k, x)| (self.text(k), self.of(x))).collect();
                l.sort_by(|a, b| (&a.0, a.1.to_string()).cmp(&(&b.0, b.1.to_string())));
                let mut out = Map::new();
                for (k, x) in l {
                    let n = (0..).map(|i| if i == 0 { k.clone() } else { format!("{k} ({i})") }).find(|k| !out.contains_key(k)).unwrap();
                    out.insert(n, x);
                }
                Value::Object(out)
            }
            v => v.clone(),
        }
    }
}
/// Where two values part, in few words.
fn parts(mine: &Value, python: &Value, at: &str, out: &mut Vec<String>) {
    match (mine, python) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: std::collections::BTreeSet<_> = a.keys().chain(b.keys()).collect();
            for k in keys {
                parts(a.get(k).unwrap_or(&json!("(missing)")), b.get(k).unwrap_or(&json!("(missing)")), &format!("{at}.{k}"), out);
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                parts(x, y, &format!("{at}[{i}]"), out);
            }
        }
        _ if mine == python => {}
        // a check's score, which Python wrote down with three digits
        (Value::Number(a), Value::Number(b)) if at.ends_with("][4]") && at.contains(".tools[") && (a.as_f64().unwrap() - b.as_f64().unwrap()).abs() < 5.01e-4 => {}
        _ => {
            let cut = |v: &Value| v.to_string().chars().take(330).collect::<String>();
            out.push(format!("    {at}\n      rust   {}\n      python {}", cut(mine), cut(python)));
        }
    }
}
fn sessions(part: &str, at_once: usize) {
    let all: Vec<Value> = std::fs::read_to_string(cases().join(format!("{part}.jsonl"))).expect("run tools/record_station.py")
        .lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert!(!all.is_empty());
    let only: Option<i64> = std::env::var("ONLY").ok().and_then(|v| v.parse().ok());
    let all: Vec<_> = all.into_iter().filter(|s| only.is_none_or(|n| s["n"] == n)).collect();
    // where Python had them: a recipe holds full paths, and a draft its sum
    let tmp = PathBuf::from(st(&all[0]["base"])).parent().unwrap().to_path_buf();
    std::fs::create_dir_all(&tmp).unwrap();
    let alone = std::fs::File::create(tmp.with_extension("lock")).unwrap();
    alone.lock().unwrap();
    let (next, compared, steps) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let bad: Mutex<Vec<(i64, String)>> = Mutex::default();
    std::thread::scope(|sc| {
        for _ in 0..at_once {
            sc.spawn(|| loop {
                let Some(s) = all.get(next.fetch_add(1, Ordering::SeqCst)) else { return };
                let n = s["n"].as_i64().unwrap();
                let base = tmp.join(n.to_string());
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| one(s, part, &base, &compared, &steps)));
                match r {
                    Ok(None) => {}
                    Ok(Some(why)) => bad.lock().unwrap().push((n, why)),
                    Err(e) => bad.lock().unwrap().push((n, format!("  stopped: {:?}", e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string()))))),
                }
                let _ = std::fs::remove_dir_all(&base);
            });
        }
    });
    let _ = std::fs::remove_dir_all(&tmp);
    let mut bad = bad.into_inner().unwrap();
    bad.sort();
    println!("{part}: {} sessions, {} steps, {} compared, {} sessions differ", all.len(), steps.into_inner(), compared.into_inner(), bad.len());
    let show: usize = std::env::var("SHOW").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    assert!(bad.is_empty(), "{}", bad.iter().take(show).map(|b| format!("{part} {}:\n{}", b.0, b.1)).collect::<Vec<_>>().join("\n"));
}
/// The first step after which something differs, with all that does.
fn one(s: &Value, part: &str, base: &Path, compared: &AtomicUsize, steps: &AtomicUsize) -> Option<String> {
    let n = s["n"].as_i64().unwrap();
    let pics = (0..PICS).map(|k| imio::imread(&cases().join(part).join(format!("{n}/pics/{k}.png")), vs_cv::ops::IMREAD_COLOR).unwrap()).collect();
    let plain = Plain::new(&cases().join(part).join(n.to_string()));
    let mut me = Session::new(n, part, base.into(), pics);
    let mut want: Map<String, Value> = Map::new();
    // the engines are ready when they are; jobs saved together are a set in
    // Python, in no order
    let ready = |v: &Value| {
        let mut l: Vec<Value> = list(v).iter().filter(|s| !st(&s[0]).starts_with("Ready - engines started")).cloned().collect();
        l.chunk_by_mut(|a, b| st(&a[0]).starts_with("Saved ") && st(&b[0]).starts_with("Saved ")).for_each(|c| c.sort_by_key(|s| s.to_string()));
        l
    };
    let mut trail: Vec<String> = vec![];
    for (i, step) in list(&s["steps"]).iter().enumerate() {
        {
            let mut h = me.heard.lock().unwrap();
            if i > 0 {
                *h = Heard::default();
            }
        }
        trail.push(format!("{}{}", st(&step["do"]), step["args"]).chars().take(150).collect());
        let returns = me.act(step);
        me.settle(0.03);
        let h = me.heard.lock().unwrap();
        let (said, asks, ran, beeps) = (json!(h.said), json!(h.asks), json!(h.ran), json!(h.beeps));
        drop(h);
        let mut now = me.look();
        for k in list(&step["gone"]) {
            want.shift_remove(st(k));
        }
        for (k, v) in step["now"].as_object().unwrap() {
            want.insert(k.clone(), v.clone());
        }
        let mut out = vec![];
        let mut eq = |what: &str, a: &Value, b: &Value| {
            compared.fetch_add(1, Ordering::Relaxed);
            // the settings are numbers either way: 0 or 0.0
            if what != "kept" || !vs_core::py::equal(a, b) {
                parts(&plain.of(a), &plain.of(b), what, &mut out);
            }
        };
        let b = serde_json::to_string(&me.base.to_string_lossy()).unwrap();
        let here = |v: &Value| serde_json::from_str::<Value>(&v.to_string().replace(b.trim_matches('"'), "<base>")).unwrap();
        eq("returns", &here(&returns), &step["returns"]);
        eq("said", &here(&json!(ready(&said))), &json!(ready(&step["said"])));
        eq("asks", &here(&asks), &step["asks"]);
        let parallel = me.parallel;
        eq("ran", &me.order[0].ran(&here(&ran), parallel), &me.order[1].ran(&step["ran"], parallel));
        eq("beeps", &beeps, &step["beeps"]);
        for (k, v) in &want {
            let mine = now.shift_remove(k).unwrap_or(json!("(missing)"));
            match &**k {
                "queue" | "failures" => eq(k, &me.order[0].rows(&mine, k == "failures"), &me.order[1].rows(v, k == "failures")),
                _ => eq(k, &mine, v),
            }
        }
        for (k, v) in &now {
            eq(k, v, &json!("(missing)"));
        }
        steps.fetch_add(1, Ordering::Relaxed);
        if !out.is_empty() {
            let from = trail.len().saturating_sub(4);
            return Some(format!("  step {i} {} answers {}\n{}", trail[from..].join(" > "), step["answers"], out.into_iter().take(12).collect::<Vec<_>>().join("\n")));
        }
    }
    None
}

#[test]
fn editing_a_job_is_as_in_python() {
    sessions("edit", 6);
}
#[test]
fn jobs_and_applications_are_as_in_python() {
    sessions("jobs", 6);
}
#[test]
fn many_other_commands_are_as_in_python() {
    sessions("more", 6);
}
#[test]
fn sessions_written_by_hand_are_as_in_python() {
    sessions("few", 2);
}
#[test]
fn the_ai_reference_picture_is_as_in_python() {
    // a process of its own: only here the networks are there, made by tools/record_parts.py
    if std::env::var_os("VS_PART_MODEL").is_some() {
        return sessions("ai", 2);
    }
    let home = cases().join("../parts/pieces/home");
    let run = std::process::Command::new(std::env::current_exe().unwrap()).args(["the_ai_reference_picture_is_as_in_python", "--exact", "--nocapture"])
        .env("VS_HOME", &home).env("VS_BACKBONE", home.join("backbone.onnx")).env("VS_PART_MODEL", home.join("models/parts/parts_general.onnx")).env("VS_DEVICE", "CPU").output().unwrap();
    print!("{}", String::from_utf8_lossy(&run.stdout));
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
}
#[test]
fn running_is_as_in_python() {
    sessions("run", 6);
}
