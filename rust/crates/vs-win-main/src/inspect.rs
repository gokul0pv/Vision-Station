//! What the Inspect view shows, as data (ui/inspect/models.py): the board's
//! state, its words and the one button for the next step, the sides, the
//! failed checks worst first, and the shift.
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use vs_cv::Mat;
use vs_station::controller::{InspectBoard, InspectNow};
use vs_station::event::RunResult;
use vs_station::words::{find, reason_rows, short_name, text};

pub const LAST_BOARDS: usize = 36;

#[derive(Debug, Clone, Default)]
pub struct Side {
    pub pid: String,
    pub name: String,
    /// wait, turn, now, pass or fail
    pub state: &'static str,
    pub sub: String,
    pub picture: Option<Mat>,
    /// its teach picture, no result
    pub reference: bool,
}
/// A check where it was found: x, y, width, height in its picture.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Fault {
    pub pid: String,
    pub name: String,
    pub side: String,
    pub value: String,
    pub limit: String,
    /// how close it came, 0 (nowhere) to 1 (just missed)
    pub margin: f64,
    pub at: Option<[f64; 4]>,
}
#[derive(Debug, Clone, Default)]
pub struct Good {
    pub pid: String,
    pub name: String,
    pub at: [f64; 4],
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Words {
    /// ready, inspecting, turn, error, accept or reject
    pub state: &'static str,
    pub board: String,
    pub scanning: bool,
    pub active: usize,
    pub active_pid: String,
    pub title: String,
    pub subtitle: String,
    pub next: String,
    pub button: String,
    pub key: &'static str,
    pub can_press: bool,
    pub expected_ms: f64,
    pub can_undo: bool,
    pub can_cancel: bool,
    /// when the board was done and how long it took
    pub meta: String,
    pub ok_tags: bool,
}
/// What a board is known by, so that none is counted twice.
enum Seen {
    Board(u64),
    Run(Vec<(String, Arc<RunResult>)>),
}

#[derive(Default)]
pub struct Model {
    pub words: Words,
    pub sides: Vec<Side>,
    pub faults: Vec<Fault>,
    pub goods: Vec<Good>,
    /// boards of this shift, not inspections
    pub ok: u64,
    pub ng: u64,
    pub boards: VecDeque<bool>,
    cycles: VecDeque<f64>,
    meta: String,
    seen: Option<Seen>,
    /// the pictures of the board's results, by the results' id
    pictures: HashMap<String, Mat>,
    /// Since the window looked last it was not a reject for a moment: a zoom
    /// on a fault ends, however short the run was.
    pub left_reject: bool,
}

fn checks(n: usize) -> String {
    format!("{n} check{}", if n == 1 { "" } else { "s" })
}
/// The first number in a text, as Python's `-?\d+(?:\.\d+)?`.
fn first_number(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    let from = b.iter().position(u8::is_ascii_digit)?;
    let digits = |mut i: usize| {
        while b.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        i
    };
    let mut to = digits(from);
    if b.get(to) == Some(&b'.') && b.get(to + 1).is_some_and(u8::is_ascii_digit) {
        to = digits(to + 1);
    }
    let from = if from > 0 && b[from - 1] == b'-' { from - 1 } else { from };
    s[from..to].parse().ok()
}
/// The measured value against its limit.
pub fn margin(value: &str, limit: &str) -> f64 {
    let (Some(v), Some(l)) = (first_number(value), first_number(limit)) else { return 0.0 };
    let m = match () {
        _ if limit.starts_with("min") && l > 0.0 => v / l,
        _ if limit.starts_with("max") && v > 0.0 => l / v,
        _ => 0.0,
    };
    m.clamp(0.0, 1.0)
}
/// A failed check's box in picture pixels, from what it drew.
pub fn fault_box(tool: &Value) -> Option<[f64; 4]> {
    let drawn = tool["graphics"].as_array().map_or(&[][..], Vec::as_slice);
    let points = |all: bool| -> Vec<[f64; 2]> {
        drawn.iter().filter(|g| all || g["status"].is_null() || g["status"] == "fail")
            .flat_map(|g| g["points"].as_array().into_iter().flatten())
            .filter_map(|p| Some([p.get(0)?.as_f64()?, p.get(1)?.as_f64()?])).collect()
    };
    let failed = points(false);
    let pts = if failed.is_empty() { points(true) } else { failed };
    if pts.is_empty() {
        return None;
    }
    let span = |i: usize| pts.iter().fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p[i]), b.max(p[i])));
    let ((x0, x1), (y0, y1)) = (span(0), span(1));
    Some([x0, y0, (x1 - x0).max(1.0), (y1 - y0).max(1.0)])
}
fn tools(r: &Value) -> &[Value] {
    r["tools"].as_array().map_or(&[], Vec::as_slice)
}
fn passed(r: &Value) -> bool {
    r["verdict"] == "PASS"
}
fn failed(r: &Value) -> usize {
    tools(r).iter().filter(|t| text(t, "status") != "pass").count()
}

impl Model {
    /// More > Reset counts: the shift starts again too.
    pub fn reset(&mut self) {
        (self.ok, self.ng) = (0, 0);
        self.boards.clear();
        self.cycles.clear();
    }
    pub fn yield_text(&self) -> String {
        let all = self.ok + self.ng;
        if all == 0 { "-".into() } else { format!("{:.1}%", 100.0 * self.ok as f64 / all as f64) }
    }
    pub fn average(&self) -> f64 {
        if self.cycles.is_empty() { 0.0 } else { self.cycles.iter().sum::<f64>() / self.cycles.len() as f64 }
    }
    /// A board just finished: its verdict and time into the strip.
    fn count(&mut self, seen: Seen, good: bool, seconds: f64) {
        let known = match (&self.seen, &seen) {
            (Some(Seen::Board(a)), Seen::Board(b)) => a == b,
            (Some(Seen::Run(a)), Seen::Run(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.0 == b.0 && Arc::ptr_eq(&a.1, &b.1)),
            _ => false,
        };
        if known {
            return;
        }
        self.seen = Some(seen);
        if good {
            self.ok += 1;
        } else {
            self.ng += 1;
        }
        self.boards.push_back(good);
        self.cycles.push_back(seconds);
        if self.boards.len() > LAST_BOARDS {
            self.boards.pop_front();
            self.cycles.pop_front();
        }
        self.meta = format!("{}\ncycle {seconds:.1} s", chrono::Local::now().format("%H:%M:%S"));
    }
    /// The results' pictures stay as long as the board shows them.
    fn keep_pictures(&mut self, now: &InspectNow) {
        let boards = [&now.cycle, &now.last];
        let shown: Vec<&str> = boards.iter().filter_map(|b| b.as_ref()).flat_map(|b| &b.jobs).filter_map(|j| j.2.as_ref()?["id"].as_str()).collect();
        self.pictures.retain(|id, _| shown.contains(&id.as_str()));
        for r in now.jobs.iter().filter_map(|j| j.last.as_ref()) {
            if let Some(m) = r.input.as_ref().filter(|_| shown.contains(&r.text("id"))) {
                self.pictures.insert(r.text("id").into(), m.clone());
            }
        }
    }

    pub fn refresh(&mut self, now: &InspectNow) {
        self.keep_pictures(now);
        let jobs = &now.jobs;
        let c = now.cycle.as_ref();
        let done = now.last.as_ref().filter(|l| l.done);
        let name = |i: usize| jobs.get(i).map_or("", |j| j.name.as_str());
        let pid = |i: usize| jobs.get(i).map_or(String::new(), |j| j.pid.clone());
        let count = |i: usize| jobs.get(i).map_or(0, |j| j.spec.get("tools").and_then(Value::as_array).map_or(0, Vec::len));
        let of_board = |b: &'_ InspectBoard, pid: &str| b.jobs.iter().find(|j| j.0 == pid).and_then(|j| j.2.clone()).map(Arc::new);

        // the last board's results, or the last run's when boards are not
        // taken one job at a time
        let run = done.is_none() && !now.one_by_one && c.is_none();
        let results: Vec<(usize, Arc<Value>)> = jobs.iter().enumerate().filter_map(|(i, j)| match done {
            Some(b) => Some((i, of_board(b, &j.pid)?)),
            None if run => Some((i, j.last.as_ref()?.json.clone())),
            None => None,
        }).collect();

        let mut w = Words {
            board: c.or(done).map_or(String::new(), |b| b.label.clone()), scanning: now.barcode, ok_tags: now.ok_tags, can_press: true,
            active_pid: pid(0), ..Default::default()
        };
        let first = name(0);
        if now.running {
            let busy = c.and_then(|c| c.capturing.clone()).or_else(|| jobs.iter().find(|j| now.left.contains(&j.pid)).map(|j| j.pid.clone())).unwrap_or(pid(0));
            let i = jobs.iter().position(|j| j.pid == busy).unwrap_or(0);
            let n = jobs.iter().find(|j| j.pid == busy).map_or(0, |_| count(i));
            w = Words {
                state: "inspecting", active: i, title: name(i).into(), subtitle: format!("{} · inspecting", checks(n)),
                next: match c.filter(|c| c.index + 1 < c.total) {
                    Some(c) => format!("Keep the board in place. {} is asked for when {} is done.", name(c.index + 1), name(i)),
                    None => "Keep the board in place.".into(),
                },
                button: "Inspecting…".into(), can_press: false, active_pid: busy,
                expected_ms: jobs.get(i).and_then(|j| j.last.as_ref()).map_or(0.0, |r| r.total_ms()), ..w
            };
        } else if let Some(c) = c.filter(|c| !c.done) {
            let side = name(c.index);
            let error = jobs.get(c.index).and_then(|j| j.error.clone()).filter(|e| !e.is_empty());
            let place = || format!("{side} side up, then Capture.");
            let (state, title, subtitle) = match error {
                Some(e) => ("error", "No picture", e),
                None if c.taken == 0 => ("turn", "Place the board", place()),
                None => ("turn", "Turn the board", place()),
            };
            w = Words {
                state, title: title.into(), subtitle, active: c.index, active_pid: pid(c.index), button: format!("Capture {side}"), key: "F5",
                next: format!("Place {side} on the fixture. The picture is taken when you press Capture."), ..w
            };
        } else if !results.is_empty() {
            let good = results.iter().all(|r| passed(&r.1));
            let (seen, seconds) = match done {
                Some(b) => (Seen::Board(b.no), b.seconds),
                None => (Seen::Run(jobs.iter().filter_map(|j| Some((j.pid.clone(), j.last.clone()?))).collect()), None),
            };
            let longest = || results.iter().map(|r| r.1["total_ms"].as_f64().unwrap_or(0.0)).fold(0.0, f64::max) / 1000.0;
            self.count(seen, good, seconds.unwrap_or_else(longest));
            let (button, key) = if now.barcode { ("Scan next board", "F6") } else { ("Run next board", "F5") };
            let last = jobs.len().saturating_sub(1);
            w = Words { button: button.into(), key, active: last, active_pid: pid(last), meta: self.meta.clone(), ..w };
            if good {
                let n = results.iter().map(|r| tools(&r.1).len()).sum();
                w.state = "accept";
                w.title = "ACCEPT".into();
                w.subtitle = format!("Every side passed · {}", checks(n));
                w.next = if now.barcode { "Take the board away and scan the next one." } else { "Take the board away; press Run for the next one." }.into();
            } else {
                let bad: Vec<_> = results.iter().filter(|r| !passed(&r.1)).collect();
                let side = name(bad[0].0);
                // every bad side named: "Front failed 4 of 78 checks, Back 1 of 12"
                let mut sub = format!("{side} failed {} of {}", failed(&bad[0].1), checks(tools(&bad[0].1).len()));
                bad[1..].iter().for_each(|b| sub += &format!(", {} {} of {}", name(b.0), failed(&b.1), tools(&b.1).len()));
                w = Words {
                    state: "reject", title: "REJECT".into(), subtitle: sub, active: bad[0].0, active_pid: pid(bad[0].0),
                    next: format!("Put the board on the reject rack, then scan the next one. Placed wrong? Undo and capture {side} again."), ..w
                };
            }
        } else if now.barcode {
            w = Words {
                state: "ready", title: "Scan the board".into(), subtitle: format!("Hold the label under the reader. {first} is taken first."),
                next: "The board starts as soon as a valid code is read.".into(), button: "Scan now".into(), key: "F6", ..w
            };
        } else {
            let one = now.one_by_one;
            w = Words {
                state: "ready", title: "Ready".into(), key: "F5", can_press: !jobs.is_empty(),
                subtitle: if one { format!("Place {first} and press Run.") } else { "Place the board and press Run.".into() },
                next: if one { format!("{first} is taken first.") } else { String::new() },
                button: if one { format!("Run {first}") } else { "Run".into() }, ..w
            };
        }
        w.can_undo = c.is_some_and(|c| c.can_undo) && !now.running;
        w.can_cancel = c.is_some_and(|c| !c.done && c.capturing.is_none());

        self.sides.clear();
        self.faults.clear();
        self.goods.clear();
        for (i, j) in jobs.iter().enumerate() {
            // a side not taken yet never shows the board before
            let res = match c {
                Some(c) => of_board(c, &j.pid),
                None => results.iter().find(|r| r.0 == i).map(|r| r.1.clone()),
            };
            let state = match (c.filter(|c| !c.done), &res) {
                (Some(c), _) => match c.jobs.iter().find(|x| x.0 == j.pid).map_or("waiting", |x| x.1) {
                    "busy" => "now",
                    "next" => "turn",
                    "waiting" => "wait",
                    s => s,
                },
                _ if now.running && w.active_pid == j.pid => "now",
                (_, Some(r)) => if passed(r) { "pass" } else { "fail" },
                _ => "wait",
            };
            let found = res.as_deref().map_or(&[][..], tools);
            let ms = res.as_ref().map_or(0.0, |r| r["total_ms"].as_f64().unwrap_or(0.0));
            let sub = match state {
                "pass" => format!("{}{}", if ms >= 50.0 { format!("{:.1} s · ", ms / 1000.0) } else { String::new() }, checks(found.len())),
                "fail" => format!("failed {} of {}", found.iter().filter(|t| text(t, "status") != "pass").count(), found.len()),
                "now" => "inspecting".into(),
                "turn" => "place this side up".into(),
                _ => "waiting".into(),
            };
            let own = res.as_ref().and_then(|r| {
                let last = j.last.as_ref().filter(|l| Arc::ptr_eq(&l.json, r)).and_then(|l| l.input.clone());
                last.or_else(|| self.pictures.get(text(r, "id")).cloned())
            });
            let reference = own.is_none();
            self.sides.push(Side { pid: j.pid.clone(), name: j.name.clone(), state, sub, picture: own.or_else(|| j.reference.clone()), reference });
            let recipe = j.spec.get("tools").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
            for t in found {
                let id = t["tool_id"].as_str().unwrap_or("?");
                if text(t, "status") == "pass" {
                    // never on the teach picture
                    if let Some(at) = fault_box(t).filter(|_| w.ok_tags && !reference) {
                        self.goods.push(Good { pid: j.pid.clone(), name: find(recipe, id).map_or(id.into(), short_name), at });
                    }
                } else if res.as_ref().is_some_and(|r| !passed(r)) {
                    let r = reason_rows("", &serde_json::json!({"tools": [t]}), recipe).pop().unwrap_or_default();
                    self.faults.push(Fault { pid: j.pid.clone(), side: j.name.clone(), margin: margin(&r.value, &r.limit), at: fault_box(t),
                                             name: r.check, value: r.value, limit: r.limit });
                }
            }
        }
        self.faults.sort_by(|a, b| a.margin.total_cmp(&b.margin));
        self.left_reject |= w.state != "reject";
        self.words = w;
    }
}
