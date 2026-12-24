//! The advanced training window (advanced_training.py): a job's own AI model
//! being taught, over the main window. It is cancelled, never just closed.
use serde_json::Value;
use slint::{Timer, TimerMode};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::{Rc, Weak};
use std::time::{Duration, Instant};
use vs_core::py::truthy;
use vs_cv::{ops, Mat};
use vs_engine::training::{State, ROUND};
use vs_station::controller::Teaching;

pub const POLL_MS: u64 = 200;

pub fn fmt_time(s: Option<f64>) -> String {
    let Some(s) = s else { return "-".into() };
    let s = s.round_ties_even().max(0.0) as i64;
    if s >= 3600 { format!("{} h {:02} min", s / 3600, s % 3600 / 60) } else { format!("{:02}:{:02}", s / 60, s % 60) }
}
pub fn pct(v: Option<f64>) -> String {
    v.map_or_else(|| "-".into(), |v| format!("{:.1} %", 100.0 * v))
}

/// What the window needs of a training; the station's `Teaching`, or a test's.
pub trait Session {
    fn state(&self) -> State;
    /// the board is placed by hand between rounds of pictures: a camera job
    fn rounds(&self) -> bool;
    fn take_round(&self) -> bool;
    fn finish_capture(&self, keep_earlier: Option<bool>) -> bool;
    fn cancel(&self) -> bool;
    /// "ok", "cancelled" or "failed", once it is done
    fn finish(self: Box<Self>) -> &'static str;
}
impl Session for Teaching {
    fn state(&self) -> State {
        Teaching::state(self)
    }
    fn rounds(&self) -> bool {
        Teaching::rounds(self)
    }
    fn take_round(&self) -> bool {
        Teaching::take_round(self)
    }
    fn finish_capture(&self, keep_earlier: Option<bool>) -> bool {
        Teaching::finish_capture(self, keep_earlier)
    }
    fn cancel(&self) -> bool {
        Teaching::cancel(self)
    }
    fn finish(self: Box<Self>) -> &'static str {
        Teaching::finish(*self)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Line {
    pub name: &'static str,
    pub value: String,
    pub tip: &'static str,
}
#[derive(Clone, Default)]
pub struct View {
    pub title: &'static str,
    pub job: String,
    pub stage: String,
    pub progress: f64,
    pub percent: String,
    pub elapsed: String,
    pub left: String,
    pub detail: String,
    /// "Keep the part under the camera..."
    pub note: bool,
    pub rounds: bool,
    pub thumb: Option<Mat>,
    /// "Also teach the ... good pictures"; "" when there are none
    pub earlier: String,
    pub can_keep: bool,
    pub keep: bool,
    pub train: String,
    pub can_train: bool,
    pub can_take: bool,
    pub results: Vec<Line>,
    pub extra: String,
    /// the Cancel button
    pub cancel: bool,
    pub can_cancel: bool,
    pub test: bool,
    /// "OK", "Close" or "" (none)
    pub ok: &'static str,
}
pub const NOTE: &str = "Keep the part under the camera and do not move it until the pictures are taken.";
pub fn round_help() -> String {
    format!("Place the board under the camera - each position a little moved or tilted, as it can lie on the line - then press Take pictures. Each position gets \
             {ROUND} pictures, one at each light level. Three positions or more teach a tilted board best.")
}
pub fn take_text() -> String {
    format!("Take {ROUND} pictures")
}

type Show = Box<dyn Fn(&View)>;
type Done = Box<dyn FnOnce(&'static str, bool)>;
pub struct Training {
    me: Weak<Training>,
    session: RefCell<Option<Box<dyn Session>>>,
    s: RefCell<View>,
    show: RefCell<Option<Show>>,
    /// the outcome, and whether the live test is wanted
    done: RefCell<Option<Done>>,
    /// asks "Stop the advanced training?"; the answer comes to the closure
    ask: Box<dyn Fn(Box<dyn FnOnce(bool)>)>,
    timer: Timer,
    started: Instant,
    outcome: Cell<Option<&'static str>>,
    cancelling: Cell<bool>,
    asked: Cell<bool>,
    seen: RefCell<Option<PathBuf>>,
}
impl Training {
    pub fn new(session: Box<dyn Session>, job: &str, ask: impl Fn(Box<dyn FnOnce(bool)>) + 'static, done: impl FnOnce(&'static str, bool) + 'static) -> Rc<Training> {
        let v = View {
            title: "Advanced training is going on", job: if job.is_empty() { String::new() } else { format!("Job: {job}") }, stage: "Starting...".into(),
            percent: "0 %".into(), elapsed: "Time taken 00:00".into(), left: "Time left: estimating...".into(), note: true, keep: true,
            train: "Train now".into(), can_train: true, can_take: true, cancel: true, can_cancel: true, ..Default::default()
        };
        let me = Rc::new_cyclic(|me| Training {
            me: me.clone(), session: RefCell::new(Some(session)), s: RefCell::new(v), show: RefCell::new(None), done: RefCell::new(Some(Box::new(done))),
            ask: Box::new(ask), timer: Timer::default(), started: Instant::now(), outcome: Cell::new(None), cancelling: Cell::new(false), asked: Cell::new(false),
            seen: RefCell::new(None),
        });
        me.watch();
        me
    }
    fn watch(&self) {
        let me = self.me.clone();
        self.timer.start(TimerMode::Repeated, Duration::from_millis(POLL_MS), move || if let Some(me) = me.upgrade() { me.poll() });
    }
    pub fn on_view(&self, f: impl Fn(&View) + 'static) {
        *self.show.borrow_mut() = Some(Box::new(f));
        self.update();
    }
    pub fn view(&self) -> View {
        self.s.borrow().clone()
    }
    fn update(&self) {
        let v = self.view();
        if let Some(f) = &*self.show.borrow() {
            f(&v);
        }
    }
    fn state(&self) -> Option<State> {
        self.session.borrow().as_ref().map(|s| s.state())
    }

    pub fn poll(&self) {
        let Some(st) = self.state() else { return self.timer.stop() };
        {
            let v = &mut *self.s.borrow_mut();
            v.progress = st.progress.clamp(0.0, 1.0);
            v.percent = format!("{} %", (100.0 * st.progress) as i64);
            v.elapsed = format!("Time taken {}", fmt_time(Some(self.started.elapsed().as_secs_f64())));
        }
        if !st.done {
            let cancelling = self.cancelling.get();
            let rounds = self.session.borrow().as_ref().is_some_and(|s| s.rounds());
            {
                let v = &mut *self.s.borrow_mut();
                v.left = st.eta.map_or_else(|| "Time left: estimating...".into(), |e| format!("Time left: about {}", fmt_time(Some(e))));
                if !cancelling {
                    (v.stage, v.detail) = (st.message.clone(), st.detail.clone());
                }
                v.note = st.stage == "capture" && !cancelling && !st.waiting;
                v.can_cancel = st.can_cancel && !cancelling;
            }
            self.show_round(&st, rounds, cancelling);
            return self.update();
        }
        self.timer.stop();
        if st.cancelled {
            self.outcome.set(Some("cancelled"));
            return self.leave(false);
        }
        if st.ok { self.finished(&st) } else { self.failed(&st) }
        self.update();
    }
    fn show_round(&self, st: &State, rounds: bool, cancelling: bool) {
        let v = &mut *self.s.borrow_mut();
        v.rounds = rounds && st.stage == "capture" && !cancelling;
        if !v.rounds {
            return;
        }
        v.can_take = st.waiting;
        v.can_train = st.waiting && st.taken > 0;
        v.train = if st.taken > 0 { format!("Train now ({} pictures)", st.taken) } else { "Train now".into() };
        if st.earlier > 0 {
            v.earlier = format!("Also teach the {} good picture{} from earlier teachings", st.earlier, if st.earlier == 1 { "" } else { "s" });
            v.can_keep = st.waiting;
        }
        if let Some(p) = st.last_picture.as_ref().filter(|p| self.seen.borrow().as_ref() != Some(p)) {
            *self.seen.borrow_mut() = Some(p.clone());
            if let Some(m) = thumb(p) {
                v.thumb = Some(m);
            }
        }
    }
    pub fn take_round(&self) {
        self.press(|s, _| s.take_round());
    }
    pub fn set_keep(&self, on: bool) {
        self.s.borrow_mut().keep = on;
    }
    pub fn train_now(&self) {
        self.press(|s, v| s.finish_capture(Some(v.earlier.is_empty() || v.keep)));
    }
    fn press(&self, f: impl FnOnce(&dyn Session, &View) -> bool) {
        let v = self.view();
        if self.session.borrow().as_ref().is_some_and(|s| f(&**s, &v)) {
            let v = &mut *self.s.borrow_mut();
            (v.can_take, v.can_train) = (false, false);
        }
        self.update();
    }
    /// Closes the window; the live test opens after it.
    pub fn live_test(&self) {
        if self.outcome.get().is_some() {
            self.leave(true);
        }
    }
    pub fn accept(&self) {
        if self.outcome.get().is_some() {
            self.leave(false);
        }
    }

    fn finished(&self, st: &State) {
        self.outcome.set(Some("ok"));
        let r = st.result.clone().unwrap_or_default();
        let rounds = self.session.borrow().as_ref().is_some_and(|s| s.rounds());
        let v = &mut *self.s.borrow_mut();
        v.title = "Training completed";
        v.stage = "The job's own AI model is trained and in use.".into();
        (v.progress, v.percent) = (1.0, "100 %".into());
        v.left = format!("Took {}", fmt_time(r["seconds"].as_f64()));
        v.detail.clear();
        v.results = results(&r);
        v.extra = notes(&r);
        (v.note, v.cancel, v.rounds, v.test, v.ok) = (false, false, false, rounds, "OK");
    }
    fn failed(&self, st: &State) {
        self.outcome.set(Some("failed"));
        let v = &mut *self.s.borrow_mut();
        v.title = "Advanced training stopped";
        v.stage = st.error.clone().filter(|e| !e.is_empty()).unwrap_or_else(|| "It stopped.".into());
        v.detail = "Nothing was changed: everything it made was deleted, and the job runs with its classic checks.".into();
        v.left.clear();
        (v.note, v.cancel, v.rounds, v.ok) = (false, false, false, "Close");
    }

    /// The Cancel button, Escape, Alt+F4.
    pub fn ask_cancel(&self) {
        if self.outcome.get().is_some() {
            return self.leave(false);            // over already: it just closes
        }
        if self.cancelling.get() || self.asked.get() || self.state().is_none_or(|s| s.done) {
            return;
        }
        self.asked.set(true);
        let me = self.me.clone();
        (self.ask)(Box::new(move |yes| {
            if let Some(me) = me.upgrade() {
                me.asked.set(false);
                if yes {
                    me.cancel_now();
                }
            }
        }));
    }
    pub fn cancel_now(&self) -> bool {
        let stopped = self.session.borrow().as_ref().is_some_and(|s| s.cancel());
        {
            let v = &mut *self.s.borrow_mut();
            if stopped {
                v.can_cancel = false;
                v.stage = "Cancelling - deleting what it made...".into();
                v.detail.clear();
            } else {
                // it finished, or is saving, while the question was open
                v.detail = "The training had already finished - the model is kept. Remove it from the job's menu if it is not wanted.".into();
            }
        }
        if stopped {
            self.cancelling.set(true);
            if !self.timer.running() {
                self.watch();
            }
        }
        self.update();
        stopped
    }
    /// The window goes; the job reads its model.
    fn leave(&self, test: bool) {
        self.timer.stop();
        let how = self.session.borrow_mut().take().map_or("failed", |s| s.finish());
        let done = self.done.borrow_mut().take();
        if let Some(done) = done {
            done(self.outcome.get().unwrap_or(how), test);
        }
    }
}

fn thumb(p: &Path) -> Option<Mat> {
    let m = vs_engine::imio::imread(p, ops::IMREAD_COLOR)?;
    let k = 300.0 / m.cols().max(m.rows()) as f64;
    let side = |v: usize| ((v as f64 * k) as i32).max(1);
    ops::resize(&m, side(m.cols()), side(m.rows()), ops::AREA).ok()
}
fn results(r: &Value) -> Vec<Line> {
    let n = |v: &Value| v.as_f64();
    let (m, v) = (&r["metrics"], &r["validation"]);
    let whole = |v: &Value| v.as_f64().unwrap_or(0.0) as i64;
    let mut out = vec![
        Line { name: "Precision", value: pct(n(&m["precision"])), tip: "Of what the AI found, the share that is right" },
        Line { name: "Recall", value: pct(n(&m["recall"])), tip: "Of the parts and text, the share the AI finds" },
        Line { name: "mAP50", value: pct(n(&m["map50"])), tip: "Detection overall" },
        Line { name: "Found on new pictures", value: pct(n(&v["found_share"])), tip: "Every learned check looked for on the pictures just taken" },
    ];
    if truthy(Some(&v["missing_tried"])) {
        let (caught, tried) = (whole(&v["missing_caught"]), whole(&v["missing_tried"]));
        out.push(Line { name: "Missing-part test", value: format!("{caught} of {tried} caught ({})", pct(Some(caught as f64 / tried as f64))),
                        tip: "Checks' regions painted over: the AI must not find a part there" });
    }
    let (learned, all) = (whole(&r["learned"]), whole(&r["checks"]));
    let share = if all != 0 { pct(Some(learned as f64 / all as f64)) } else { "-".into() };
    out.push(Line { name: "AI-confirmed checks", value: format!("{learned} of {all} ({share})"), tip: "The others keep their classic test" });
    out.push(Line { name: "Good pictures added", value: format!("{} per check", whole(&r["pictures"])), tip: "Added to each check's Train tab as good examples" });
    out
}
fn notes(r: &Value) -> String {
    let mut left: BTreeMap<String, String> = r["skipped"].as_object().into_iter().flatten().map(|(k, v)| (k.clone(), vs_core::py::str_or_empty(Some(v)))).collect();
    for t in r["not_learned"].as_array().into_iter().flatten().filter_map(Value::as_str) {
        left.insert(t.into(), "not found reliably on the new pictures".into());
    }
    let mut out = vec![];
    if !left.is_empty() {
        let some: Vec<_> = left.iter().take(4).map(|(k, v)| format!("{k} ({v})")).collect();
        out.push(format!("{} check{} left to the classic test: {}{}.", left.len(), if left.len() == 1 { "" } else { "s" }, some.join(", "),
                         if left.len() > 4 { ", ..." } else { "" }));
    }
    let mut failing: Vec<&str> = match &r["failing"] {
        Value::Object(o) => o.keys().map(String::as_str).collect(),
        Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
        _ => vec![],
    };
    failing.sort_unstable();
    if !failing.is_empty() {
        out.push(format!("Failed on the new pictures, so not taught from them - check these parts on the board: {}{}.",
                         failing.iter().take(6).copied().collect::<Vec<_>>().join(", "), if failing.len() > 6 { ", ..." } else { "" }));
    }
    out.join("\n")
}
