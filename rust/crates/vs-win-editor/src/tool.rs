//! One check in its window (ToolEditControl of main_window.py): its settings
//! beside its picture, the examples it learns from, what it draws.
use crate::job::{area, moved_areas, same};
use crate::sheet::Sheet;
use crate::show::{self, Entry, Fading, Shown};
use crate::ui::*;
use crate::{tree, All};
use serde_json::{json, Value};
use slint::{CloseRequestResponse, ComponentHandle, Timer, TimerMode};
use std::cell::{Cell as Held, RefCell};
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::rc::{Rc, Weak};
use std::time::{Duration, SystemTime};
use vs_canvas::display::Record;
use vs_canvas::types::Event;
use vs_canvas::{Options, VisionDisplay};
use vs_core::py::{truthy, Dict};
use vs_core::{pyjson, schema};
use vs_cv::Mat;
use vs_engine::py::{float, rf, str_of};
use vs_engine::side;
use vs_station::recipe::{self, Shape, LAST_INPUT, NEXT_INPUT, TEACH};
use vs_station::view::View;
use vs_station::words::{find, fmt_ms, label, text, Tone};
use vs_station::{Controller, JobNow};
use vs_ui::dialogs::{self as ask, Kind};

const GRAPHICS: [&str; 4] = ["region", "results", "labels", "search"];
const SPLIT: &str = "toolEdit/split";
const PLACE: &str = "toolEdit/place";
const TOOL_FILE: &str = "Tool (*.vtool.json)";
/// Size of an example's thumbnail.
const THUMB: (usize, usize) = (110, 82);

/// An example as its check sees it: the file, and what the cut depends on.
type ThumbKey = (PathBuf, Option<SystemTime>, String);

#[derive(Default)]
struct State {
    job: Option<JobNow>,
    sheet: Sheet,
    /// judged by the last test: right or wrong
    marks: HashMap<PathBuf, bool>,
    /// good ones, bad ones
    examples: [Vec<PathBuf>; 2],
    thumbs: HashMap<ThumbKey, Option<Mat>>,
    menu: Option<PathBuf>,
}

pub struct ToolEd {
    me: Weak<ToolEd>,
    all: Weak<All>,
    c: Controller,
    pub pid: String,
    pub tid: String,
    pub ui: ToolWindow,
    pub d: VisionDisplay,
    s: RefCell<State>,
    shown: Shown,
    editable: Held<bool>,
    closed: Held<bool>,
    electric: Timer,
    fading: Fading,
    floating: RefCell<Vec<(FloatWindow, VisionDisplay)>>,
    grid: RefCell<Option<GridWindow>>,
}

/// The words of a check's result: (tone, status, time).
pub fn status(result: Option<&Value>, total_ms: f64) -> (Tone, String, String) {
    let Some(r) = result else { return (Tone::Idle, "not run".into(), String::new()) };
    let (st, said) = (text(r, "status"), text(r, "message"));
    let word = match st { "pass" => "Accept", "fail" => "Reject", _ => "Error" };
    let more = if said.is_empty() { String::new() } else { format!("   {said}") };
    let ms = tree::check_ms(r["ms"].as_f64().unwrap_or(0.0));
    (Tone::of(st), format!("{word}{more}"), format!("Tool {ms}   (Total {})", fmt_ms(total_ms)))
}
/// Everything the check measured (results_grid).
pub fn grid(result: Option<&Value>) -> Vec<(String, String)> {
    let Some(r) = result else { return vec![] };
    let n = |k: &str| r[k].as_f64().unwrap_or(0.0);
    let mut v = vec![("status".to_string(), text(r, "status").to_string()), ("score".into(), format!("{:.4}", n("score"))), ("time".into(), format!("{:.2} ms", n("ms")))];
    if !text(r, "message").is_empty() {
        v.push(("message".into(), text(r, "message").into()));
    }
    v.extend(r["values"].as_object().into_iter().flatten().filter(|(_, x)| !x.is_object() && !x[0].is_object()).map(|(k, x)| (k.clone(), str_of(x))));
    v
}
/// What the examples do for a check of this kind: the button's words, and
/// whether it does anything.
pub fn training(ty: &str) -> (&'static str, bool) {
    match ty {
        "trained_surface" => ("Train", true),
        "presence" | "align" => ("Tune threshold", true),
        _ => ("Train", false),
    }
}
/// The report of `tune`: words, and whether the threshold was set.
pub fn tuned(r: &Value) -> (String, bool) {
    let n = |k: &str| r[k].as_f64().unwrap_or(0.0);
    if r["separates"] == true {
        (format!("{} set to {:.3} - between the lowest OK ({:.3}) and the highest NG ({:.3}).", text(r, "param"), n("new"), n("lowest_ok"), n("highest_ng")), true)
    } else {
        (format!("Not changed: an NG scored {:.3}, level with or above the lowest OK ({:.3}). Check the labels or the region.", n("highest_ng"), n("lowest_ok")), false)
    }
}
/// The report of `train_check`: words, and whether every NG was told apart.
pub fn trained(r: &Value) -> (String, bool) {
    let n = |k: &str| r[k].as_f64().unwrap_or(0.0);
    let bad = r["unseparated_ng_paths"].as_array().map_or(0, Vec::len);
    let mut s = format!("Trained on {} OK (+{} augmented), {} NG. Threshold {:.0}.", n("real_ok"), n("augmented"), n("ng"), n("threshold"));
    if bad > 0 {
        s += &format!(" {bad} NG scored like a good part and was set aside.");
    }
    (s, bad == 0)
}
/// NG examples just like the good reference reject only that very picture.
pub fn alike(n: usize) -> String {
    let one = n == 1;
    format!("{n} NG example{} look{} like the good reference here: {} only that very picture. Add pictures of the real fault (the part missing, wrong or damaged) to reject it on every board.",
            if one { "" } else { "s" }, if one { "s" } else { "" }, if one { "it rejects" } else { "they reject" })
}
/// `[x, y, w, h]` of a check with a region.
fn roi(p: &Dict) -> Option<[i64; 4]> {
    let v = p.get("roi")?.as_array().filter(|v| v.len() == 4)?;
    Some(std::array::from_fn(|i| float(&v[i]).map_or(0, |f| f as i64)))
}
/// Python's green or red frame, 3 pixels of the picture itself.
fn framed(m: &Mat, right: bool) -> Mat {
    let (h, w) = (m.rows(), m.cols());
    let colour: [u8; 3] = if right { [74, 158, 30] } else { [58, 52, 214] };
    let mut v = m.to_vec::<u8>();
    for (i, p) in v.chunks_exact_mut(3).enumerate() {
        let (x, y) = (i % w, i / w);
        if x < 3 || y < 3 || x + 3 >= w || y + 3 >= h {
            p.copy_from_slice(&colour);
        }
    }
    Mat::from_slice::<u8>(h, w, 3, &v)
}

impl ToolEd {
    pub(crate) fn open(all: &Rc<All>, pid: &str, tid: &str) -> Option<Rc<ToolEd>> {
        let c = all.c.clone();
        find(recipe::tools_of(&c.job(pid)?.spec), tid)?;
        let ui = ToolWindow::new().ok()?;
        vs_ui::follow_theme!(ui, crate::ui::Theme);
        let d = vs_canvas::displays!(ui, crate::ui).display(0, Options::default());
        let shown = Shown::new(&ui.global::<SheetView>());
        let me = Rc::new_cyclic(|me| ToolEd {
            me: me.clone(), all: Rc::downgrade(all), c, pid: pid.into(), tid: tid.into(), ui, d, s: RefCell::default(), shown,
            editable: Held::new(true), closed: Held::default(), electric: Timer::default(), fading: Fading::default(), floating: RefCell::default(), grid: RefCell::default(),
        });
        me.connect();
        let set = me.c.settings();
        if let Some(w) = show::split(set, SPLIT, 0) {
            me.ui.set_props_width(w);
        }
        me.follow(&me.c.view());
        me.refresh(true);
        vs_ui::window::show(&me.ui, &set.get(PLACE).unwrap_or(Value::Null));
        Some(me)
    }
    fn connect(&self) {
        let ui = &self.ui;
        macro_rules! on {
            ($on:ident, |$e:ident $(, $a:ident)*| $do:expr) => {{
                let me = self.me.clone();
                ui.$on(move |$($a),*| if let Some($e) = me.upgrade() {
                    $e.used();
                    $do
                });
            }};
        }
        on!(on_command, |e, what| e.command(&what));
        on!(on_graphic, |e, i, on| e.graphic(i, on));
        on!(on_add_example, |e, l| e.add_example(l == "ok"));
        on!(on_example_menu_asked, |e, l, i| e.example_menu(l == "ok", i));
        on!(on_example_chosen, |e, what| e.example_chosen(&what));
        on!(on_sized, |e| e.keep_sizes());
        show::listen(&ui.global::<SheetView>(), { let me = self.me.clone(); move |x| if let Some(e) = me.upgrade() {
            e.used();
            e.entered(x);
        } });
        let me = self.me.clone();
        self.d.on_event(move |e| if let Some(me) = me.upgrade() { me.drawn_on(e) });
        self.d.quiet(|v| {
            // it has one region, which it can neither double nor delete
            v.enable_drawing(true);
            (v.canvas.allow_duplicate, v.canvas.allow_delete) = (false, false);
        });
        let me = self.me.clone();
        ui.window().on_close_requested(move || {
            if let Some(e) = me.upgrade() {
                e.close();
            }
            CloseRequestResponse::KeepWindowShown
        });
    }

    fn used(&self) {
        if let Some(all) = self.all.upgrade() {
            all.used(&self.pid, Some(&self.tid));
        }
    }
    pub(crate) fn message(&self, words: &str, ms: u32) {
        self.ui.set_message(words.into());
        let ui = self.ui.as_weak();
        self.fading.say(ms, move || if let Some(ui) = ui.upgrade() { ui.set_message("".into()) });
    }
    pub(crate) fn follow(&self, v: &View) {
        if self.closed.get() {
            return;
        }
        let row = v.jobs.iter().find(|j| j.pid == self.pid);
        self.ui.set_undo(row.and_then(|r| r.undo.clone()).unwrap_or_default().into());
        self.ui.set_redo(row.and_then(|r| r.redo.clone()).unwrap_or_default().into());
        self.ui.set_locked(v.operator_mode);
        self.look();
    }
    pub(crate) fn look(&self) {
        if self.closed.get() {
            return;
        }
        let old = self.s.borrow().job.clone();
        match (self.c.job(&self.pid), old) {
            (Some(mut new), Some(old)) => {
                new.preview.clone_from(&old.preview); // it shows none
                if !same(&new, &old) || self.example_files() != self.s.borrow().examples {
                    self.refresh(false);
                }
            }
            _ => self.refresh(false),
        }
    }
    fn tool(&self) -> Option<Value> {
        self.s.borrow().job.as_ref().and_then(|j| find(recipe::tools_of(&j.spec), &self.tid)).cloned()
    }
    fn result(&self) -> Option<Value> {
        let s = self.s.borrow();
        tree::result_of(s.job.as_ref()?.last.as_ref()?.tools(), &self.tid).cloned()
    }

    // ------------------------------------------------------------ showing
    pub(crate) fn refresh(&self, first: bool) {
        if self.closed.get() {
            return;
        }
        let job = self.c.job(&self.pid);
        let Some((job, t)) = job.and_then(|j| find(recipe::tools_of(&j.spec), &self.tid).cloned().map(|t| (j, t))) else { return self.close() };
        self.s.borrow_mut().job = Some(job.clone());
        let tools = recipe::tools_of(&job.spec);
        self.ui.set_name(format!("{}  \u{b7}  {}", self.tid, label(text(&t, "type"))).into());
        let found = self.result();
        {
            let s = &mut *self.s.borrow_mut();
            s.sheet.set_recipe(tools);
            let now = tree::readable(tools, &self.tid);
            if !s.sheet.shows(&t) {
                s.sheet.set_captures(now);
                s.sheet.load(Some(&t), 0);
            } else if s.sheet.region.captures != now && !now.is_empty() {
                s.sheet.set_captures(now);
            }
            s.sheet.show_result(found.as_ref());
        }
        self.draw_sheet();
        let last = job.last.as_ref().map_or(vec![], |r| r.tools().to_vec());
        let reads = recipe::param(&t, "capture").filter(|c| truthy(Some(c))).map(str_of);
        let records = tree::records(&job, Some(&self.tid), reads.as_deref(), &last, &[]);
        self.d.edit(|v| {
            v.set_records(records.clone(), (first && job.last.is_some()).then_some(LAST_INPUT));
            v.set_spaces(&show::spaces(job.last.as_ref().map(|r| &*r.json)));
        });
        self.put_region();
        let (tone, said, time) = status(found.as_ref(), job.last.as_ref().map_or(0.0, |r| r.total_ms()));
        self.ui.set_dot(show::dot(tone));
        self.ui.set_status(said.into());
        self.ui.set_time(time.into());
        self.put_examples();
        let drawn = recipe::param(&t, "graphics").cloned().unwrap_or(Value::Null);
        self.ui.set_graphics(show::model(GRAPHICS.iter().map(|k| drawn.get(k).is_none_or(|v| truthy(Some(v)))).collect()));
        for (_, d) in self.floating.borrow().iter() {
            d.edit(|v| v.set_records(records.clone(), None));
        }
    }
    fn draw_sheet(&self) {
        self.shown.put(&self.ui.global::<SheetView>(), &self.s.borrow().sheet, ("", ""));
    }
    /// The region is edited on the picture it belongs to, and only shown with
    /// the results on the last run's; a plot has coordinates of its own.
    fn put_region(&self) {
        let (Some(t), Some(job)) = (self.tool(), self.s.borrow().job.clone()) else { return };
        let editable = self.d.edit(|v| {
            let rec = v.current_record().to_string();
            let img = v.record(&rec).and_then(|r| r.image.clone());
            let full = tree::areas_fit(&rec, img.as_ref(), &job, Some(&t));
            v.canvas.sync_regions(if full { std::slice::from_ref(&t) } else { &[] }, None);
            let editable = full && matches!(&*rec, TEACH | NEXT_INPUT);
            let note = tree::found_note(&rec, full, true).filter(|_| img.is_some());
            v.set_note(note.unwrap_or(""), note.map(|_| tree::SHOW_TEACH));
            v.canvas.set_regions_free(editable);
            if editable {
                v.canvas.select(std::slice::from_ref(&self.tid), true);
            }
            v.sync_transform();
            editable
        });
        self.editable.set(editable);
    }

    // ------------------------------------------------------------ examples
    fn example_files(&self) -> [Vec<PathBuf>; 2] {
        let (good, bad): (Vec<_>, Vec<_>) = self.c.examples(&self.pid, &self.tid).into_iter().partition(|e| e.1);
        [good, bad].map(|v| v.into_iter().map(|e| e.0).collect())
    }
    /// The columns OK and NG, each picture cut as the check sees it; those not
    /// cut yet come from a thread.
    fn put_examples(&self) {
        let Some(t) = self.tool() else { return };
        let (words, can) = training(text(&t, "type"));
        self.ui.set_train_text(words.into());
        self.ui.set_can_train(can);
        let files = self.example_files();
        let of = |k: &str| recipe::param(&t, k).map_or("-".into(), |v| pyjson::dumps(v, None));
        let cut = ["roi", "points", "angle", "fixture"].map(of).join("|");
        let key = |p: &PathBuf| (p.clone(), std::fs::metadata(p).and_then(|m| m.modified()).ok(), cut.clone());
        let mut missing = vec![];
        let columns = {
            let s = &mut *self.s.borrow_mut();
            s.examples = files.clone();
            files.map(|v| show::model(v.iter().filter_map(|p| {
                let k = key(p);
                let picture = match s.thumbs.get(&k) {
                    Some(None) => return None, // not a picture
                    Some(Some(m)) => {
                        let m = s.marks.get(p).filter(|_| m.is_colour()).map_or_else(|| m.clone(), |right| framed(m, *right));
                        vs_canvas::previews::to_image(&m)
                    }
                    None => {
                        missing.push(k);
                        Default::default()
                    }
                };
                let name = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
                let stem: Vec<char> = name.split('.').next().unwrap_or("").chars().collect();
                let path = p.to_string_lossy().into_owned();
                Some(Thumb { id: (&path).into(), picture, text: stem[stem.len().saturating_sub(10)..].iter().collect::<String>().into(), tip: path.into(), ..Default::default() })
            }).collect::<Vec<_>>()))
        };
        let [good, bad] = columns;
        self.ui.set_good(good);
        self.ui.set_bad(bad);
        if !missing.is_empty() {
            let (c, pid) = (self.c.clone(), self.pid.clone());
            self.work("example-pictures", move || {
                let p = c.live(&pid).ok();
                Ok(missing.into_iter().map(|k| {
                    let m = p.as_ref().and_then(|p| p.thumb(&t, &k.0, THUMB.0, THUMB.1).ok().flatten());
                    (k, m)
                }).collect::<Vec<_>>())
            }, |e, done| if let Ok(done) = done {
                e.s.borrow_mut().thumbs.extend(done);
                e.put_examples();
            });
        } else {
            self.warn_alike();
        }
    }
    /// Said, so that nobody expects an NG example to reject more than it does.
    fn warn_alike(&self) {
        let (Some(t), Some(job)) = (self.tool(), self.s.borrow().job.clone()) else { return };
        let Some(p) = t["params"].as_object() else { return };
        let (Some(roi), Some(reference), true) = (roi(p), job.reference, text(&t, "type") == "presence") else { return };
        if !self.ui.get_report().is_empty() || self.s.borrow().examples[1].is_empty() {
            return;
        }
        let angle = p.get("angle").and_then(|a| float(a).ok()).unwrap_or(0.0);
        let (folder, id) = (job.folder.to_string_lossy().into_owned(), self.tid.clone());
        self.work("examples-alike", move || Ok(vs_engine::tools::count::ng_like_reference(&folder, &id, roi, angle, &reference).unwrap_or(0)), |e, n| {
            let n = n.unwrap_or(0);
            if n > 0 && e.ui.get_report().is_empty() {
                e.report(&alike(n), "warn");
            }
        });
    }
    /// `f` on a thread of its own, what it gives to `then` here: also when it
    /// breaks down, or the window would stay busy.
    pub fn work<T: Send + 'static>(&self, name: &str, f: impl FnOnce() -> Result<T, String> + Send + 'static, then: fn(&Rc<ToolEd>, Result<T, String>)) {
        let (pid, tid) = (self.pid.clone(), self.tid.clone());
        let started = std::thread::Builder::new().name(name.into()).spawn(move || {
            let got = catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| {
                let why = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                Err(why.map_or("It stopped unexpectedly.".into(), |w| format!("It stopped unexpectedly: {w}")))
            });
            vs_ui::window::on_window_thread(move || if let Some(e) = crate::OPEN.with_borrow(Weak::upgrade).and_then(|a| a.tool(&pid, &tid)) {
                if !e.closed.get() {
                    then(&e, got);
                }
            });
        });
        if let (Err(why), Some(e)) = (started, self.me.upgrade()) {
            then(&e, Err(why.to_string()));
        }
    }
    fn report(&self, words: &str, tone: &str) {
        self.ui.set_report(words.into());
        self.ui.set_report_tone(tone.into());
    }
    pub fn add_example(&self, good: bool) {
        let Some(img) = self.s.borrow().job.as_ref().and_then(|j| j.current.clone().or(j.reference.clone())) else { return };
        match self.c.add_example(&self.pid, &self.tid, &img, good) {
            Ok(_) => self.examples_changed(),
            Err(why) => self.report(&why, "fail"),
        }
    }
    fn examples_changed(&self) {
        self.put_examples();
        // every window that shows the job is brought up to date
        if let Some(all) = self.all.upgrade() {
            all.changed(&self.pid);
        }
        self.live_update();
    }
    fn example_menu(&self, good: bool, i: i32) {
        let row = |id: &str, words: &str| MenuRow { id: id.into(), text: words.into(), ..Default::default() };
        let s = &mut *self.s.borrow_mut();
        // those that are no picture are not shown
        let shown = s.examples[usize::from(!good)].iter().filter(|p| !s.thumbs.iter().any(|(k, m)| k.0 == **p && m.is_none()));
        s.menu = shown.into_iter().nth(i.max(0) as usize).cloned();
        self.ui.set_example_menu(show::model(vec![
            row(if good { "ng" } else { "ok" }, if good { "Move to NG" } else { "Move to OK" }), MenuRow { separator: true, ..Default::default() }, row("remove", "Remove from training set"),
        ]));
    }
    fn example_chosen(&self, what: &str) {
        let Some(p) = self.s.borrow_mut().menu.take() else { return };
        let done = match what {
            "remove" => std::fs::remove_file(&p).map_err(|e| e.to_string()),
            to => side::relabel(&p, to == "ok").map(|_| ()).map_err(|e| e.msg),
        };
        self.s.borrow_mut().marks.remove(&p);
        if let Err(why) = done {
            self.report(&why, "fail");
        }
        self.examples_changed();
    }
    /// Training reads and writes the job on disk: unsaved edits are saved
    /// first, or it would overwrite them. False: they could not be.
    fn saved_first(&self) -> bool {
        !self.c.job(&self.pid).is_some_and(|j| j.dirty) || self.c.save_job(&self.pid)
    }
    fn train(&self) {
        let Some(t) = self.tool() else { return };
        if !self.saved_first() {
            return;
        }
        self.ui.set_busy(true);
        let (c, pid, tid) = (self.c.clone(), self.pid.clone(), self.tid.clone());
        let tunes = training(text(&t, "type")).0 != "Train";
        self.work("train-check", move || if tunes { c.tune(&pid, &tid).map(|r| tuned(&r)) } else { c.train_check(&pid, &tid).map(|r| trained(&r)) }, |e, got| {
            e.ui.set_busy(false);
            match got {
                Ok((said, good)) => e.report(&said, if good { "pass" } else { "warn" }),
                Err(why) => e.report(&why, "fail"),
            }
            e.look();
        });
    }
    fn test(&self) {
        if !self.saved_first() {
            return;
        }
        self.ui.set_busy(true);
        let (c, pid, tid) = (self.c.clone(), self.pid.clone(), self.tid.clone());
        self.work("test-check", move || c.evaluate(&pid, &tid), |e, got| {
            e.ui.set_busy(false);
            match got {
                Ok(ev) => {
                    e.s.borrow_mut().marks = ev["rows"].as_array().into_iter().flatten().map(|r| (PathBuf::from(text(r, "path")), r["correct"] == true)).collect();
                    let (said, level) = side::summary(&ev);
                    e.report(&said, match level { "good" => "pass", "warn" => "warn", "bad" => "fail", _ => "idle" });
                    e.put_examples();
                }
                Err(why) => e.report(&why, "fail"),
            }
        });
    }

    // ------------------------------------------------------------ edits
    /// With Live Update on the job runs again, once for a burst of changes.
    fn live_update(&self) {
        if self.ui.get_live() {
            let (c, pid) = (self.c.clone(), self.pid.clone());
            self.electric.start(TimerMode::SingleShot, Duration::from_millis(200), move || c.run_job(&pid));
        }
    }
    fn changed(&self) {
        self.refresh(false);
        self.live_update();
    }
    fn set_params(&self, p: Dict) {
        self.c.set_params(&self.pid, &self.tid, p);
        self.changed();
    }
    fn entered(&self, e: Entry) {
        let new = {
            let s = &mut *self.s.borrow_mut();
            show::enter(&mut s.sheet, e).then(|| s.sheet.params())
        };
        self.draw_sheet();
        if let Some(p) = new {
            self.set_params(p);
        }
    }
    fn params(&self) -> Option<Dict> {
        self.tool()?["params"].as_object().cloned()
    }
    fn graphic(&self, i: i32, on: bool) {
        let Some(mut p) = self.params() else { return };
        let old = p.get("graphics").cloned().unwrap_or(Value::Null);
        let new: Dict = GRAPHICS.iter().enumerate().map(|(k, name)| {
            (name.to_string(), json!(if k as i32 == i { on } else { old.get(name).is_none_or(|v| truthy(Some(v))) }))
        }).collect();
        if new.values().all(|v| v == true) {
            p.shift_remove("graphics"); // as usual: nothing kept
        } else {
            p.insert("graphics".into(), Value::Object(new));
        }
        self.set_params(p);
    }
    fn drawn_on(&self, e: &Event) {
        if !matches!(e, Event::PixelInfo(_) | Event::ZoomChanged(_)) {
            self.used();
        }
        match e {
            Event::RecordChanged(_) => self.put_region(),
            Event::LiveGeometry(id, roi) if *id == self.tid => {
                self.s.borrow_mut().sheet.follow_roi(*roi);
                self.draw_sheet();
            }
            Event::AngleChanged(_, deg) => {
                self.s.borrow_mut().sheet.follow_angle(rf(*deg, 3));
                self.draw_sheet();
                if !self.d.edit(|v| v.canvas.turning()) {
                    self.area_moved();
                }
            }
            Event::GeometryCommitted(..) | Event::PolygonCommitted(..) => self.area_moved(),
            Event::LockChanged(_, on) => {
                self.c.lock_region(&self.pid, &self.tid, *on);
                self.changed();
            }
            Event::ShapeDrawn(shape) => if let Some(a) = area(shape) {
                self.c.region_here(&self.pid, &self.tid, &a);
                self.changed();
                self.c.status(&format!("New {} region", a.kind()), 3000);
            },
            // a region is drawn on the teach picture, wherever the drawing starts
            Event::BeforeDraw => if !self.editable.get() {
                self.d.edit(|v| v.choose_record(TEACH));
            },
            Event::NoteAction => self.d.edit(|v| v.choose_record(TEACH)),
            _ => {}
        }
    }
    fn area_moved(&self) {
        let Some(t) = self.tool() else { return };
        let moved: Vec<(String, Shape)> = self.d.edit(|v| moved_areas(&v.canvas, |id| (id == self.tid).then_some(&t)));
        if !moved.is_empty() {
            self.c.set_regions(&self.pid, &moved);
            self.changed();
        }
    }

    // ------------------------------------------------------------ buttons
    fn command(&self, what: &str) {
        let (c, pid) = (&self.c, &*self.pid);
        match what {
            "run" => c.run_job(pid),
            "continuous" => if c.view().continuous { c.stop() } else { c.start_continuous(Some(pid)) },
            "save" => {
                c.save_job(pid);
                self.look();
            }
            "undo" => {
                c.undo(pid);
                self.look();
            }
            "redo" => {
                c.redo(pid);
                self.look();
            }
            "grid" => self.show_grid(),
            "float" => self.show_float(),
            "open" => {
                let me = self.me.clone();
                vs_ui::files::ask_open(Some(self.ui.window()), "Open tool", Path::new(""), TOOL_FILE, move |p| {
                    if let (Some(p), Some(e)) = (p, me.upgrade().filter(|e| !e.closed.get())) {
                        e.open_file(&p);
                    }
                });
            }
            "save-tool" => {
                let me = self.me.clone();
                vs_ui::files::ask_save(Some(self.ui.window()), "Save tool", Path::new(&format!("{}.vtool.json", self.tid)), TOOL_FILE, move |p| {
                    if let (Some(p), Some(e)) = (p, me.upgrade().filter(|e| !e.closed.get())) {
                        e.save_file(&p);
                    }
                });
            }
            "reset" => self.reset(),
            "help" => {
                let ty = self.tool().map_or(String::new(), |t| text(&t, "type").into());
                let why = schema::tables()["labels"][&*ty][1].as_str().unwrap_or("").to_string();
                let name = label(&ty);
                ask::message(Some(self.ui.window()), Kind::Info, &name, if why.is_empty() { &name } else { &why }, || ());
            }
            "train" => self.train(),
            "test" => self.test(),
            _ => {}
        }
    }
    fn reset(&self) {
        let (Some(t), Some(old)) = (self.tool(), self.params()) else { return };
        let mut new = schema::defaults(text(&t, "type"));
        for k in ["roi", "angle", "shape", "points", "capture"] {
            if let Some(v) = old.get(k) {
                new.insert(k.into(), v.clone());
            }
        }
        self.set_params(new);
    }
    pub fn save_file(&self, to: &Path) {
        let Some(t) = self.tool() else { return };
        match std::fs::write(to, pyjson::dumps(&t, Some(2))) {
            Ok(()) => self.c.status(&format!("Saved to {}", name_of(to)), 4000),
            Err(e) => self.warn("Save tool", &format!("Could not save the tool:\n{}", vs_station::source::os_error(&e, to))),
        }
    }
    pub fn open_file(&self, from: &Path) {
        let Some(t) = self.tool() else { return };
        let read = std::fs::read_to_string(from).map_err(|e| vs_station::source::os_error(&e, from))
            .and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| e.to_string()))
            .and_then(|v| if v.is_object() && v.get("params").is_none_or(Value::is_object) { Ok(v) } else { Err("it is not a saved tool".into()) });
        let got = match read {
            Ok(v) => v,
            Err(why) => return self.warn("Open tool", &format!("Could not open {}:\n{why}", name_of(from))),
        };
        if got.get("type") != t.get("type") {
            let theirs = got.get("type").map_or("None".into(), str_of);
            return self.warn("Open tool", &format!("That file is a {theirs}, not a {}.", text(&t, "type")));
        }
        self.set_params(got.get("params").and_then(Value::as_object).cloned().unwrap_or_default());
    }
    fn warn(&self, title: &str, words: &str) {
        ask::message(Some(self.ui.window()), Kind::Warning, title, words, || ());
    }
    fn show_grid(&self) {
        let Ok(w) = GridWindow::new() else { return };
        vs_ui::follow_theme!(w, crate::ui::Theme);
        w.set_name((&self.tid).into());
        w.set_rows(show::table(&grid(self.result().as_ref())));
        vs_ui::window::show(&w, &Value::Null);
        if let Some(old) = self.grid.replace(Some(w)) {
            let _ = old.hide();
        }
    }
    fn show_float(&self) {
        let Ok(w) = FloatWindow::new() else { return };
        vs_ui::follow_theme!(w, crate::ui::Theme);
        let d = vs_canvas::displays!(w, crate::ui).display(0, Options::default());
        w.set_name((&self.tid).into());
        let (records, rec): (Vec<Record>, String) = self.d.edit(|v| (v.records().to_vec(), v.current_record().into()));
        d.edit(|v| v.set_records(records, Some(&rec)));
        vs_ui::window::show(&w, &Value::Null);
        let mut all = self.floating.borrow_mut();
        all.retain(|f| f.0.window().is_visible());
        all.push((w, d));
    }
    fn keep_sizes(&self) {
        let w = self.ui.window();
        let props = self.ui.get_props_width();
        show::save_split(self.c.settings(), SPLIT, [props, w.size().width as f32 / w.scale_factor() - props]);
    }
    pub fn close(&self) {
        if self.closed.replace(true) {
            return;
        }
        self.keep_sizes();
        self.c.settings().set(PLACE, vs_ui::window::place(self.ui.window()));
        for (w, _) in self.floating.take() {
            let _ = w.hide();
        }
        if let Some(w) = self.grid.take() {
            let _ = w.hide();
        }
        let _ = self.ui.hide();
        if let Some(all) = self.all.upgrade() {
            all.forget(&self.pid, Some(&self.tid));
        }
    }
    // for tests
    pub fn grid_window(&self) -> Option<GridWindow> {
        self.grid.borrow().as_ref().map(|w| w.clone_strong())
    }
    pub fn float_window(&self) -> Option<FloatWindow> {
        self.floating.borrow().last().map(|w| w.0.clone_strong())
    }
}
fn name_of(p: &Path) -> String {
    p.file_name().unwrap_or_default().to_string_lossy().into_owned()
}
