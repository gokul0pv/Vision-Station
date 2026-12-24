//! The advanced training window against Python's, step by step, with a
//! training that the recording plays.
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use vs_engine::training::State;
use vs_ui::testing as t;
use vs_win_tools::train::{fmt_time, pct, round_help, take_text, Session, Training, NOTE};

mod common;
use common::*;

struct Play {
    s: RefCell<State>,
    rounds: bool,
    yes: Cell<bool>,
    calls: RefCell<Vec<Value>>,
}
struct Played(Rc<Play>);
impl Played {
    fn note(&self, v: Value) -> bool {
        self.0.calls.borrow_mut().push(v);
        self.0.yes.get()
    }
}
impl Session for Played {
    fn state(&self) -> State {
        self.0.s.borrow().clone()
    }
    fn rounds(&self) -> bool {
        self.0.rounds
    }
    fn take_round(&self) -> bool {
        self.note(json!(["take"]))
    }
    fn finish_capture(&self, keep: Option<bool>) -> bool {
        self.note(json!(["train", keep]))
    }
    fn cancel(&self) -> bool {
        self.note(json!(["cancel"]))
    }
    fn finish(self: Box<Self>) -> &'static str {
        "failed"
    }
}
fn start() -> State {
    played(&json!({"progress": 0.0, "taken": 0, "earlier": 0, "can_cancel": true, "stage": "capture"}))
}
fn played(v: &Value) -> State {
    let yes = |k: &str| v[k] == true;
    let n = |k: &str| v[k].as_u64().unwrap() as usize;
    State {
        stage: match st(&v["stage"]) { "capture" => "capture", "train" => "train", _ => "check" }, progress: num(&v["progress"]), message: st(&v["message"]).into(), detail: st(&v["detail"]).into(),
        eta: v["eta_s"].as_f64(), done: yes("done"), ok: yes("ok"), cancelled: yes("cancelled"), error: v["error"].as_str().map(String::from),
        result: (!v["result"].is_null()).then(|| v["result"].clone()), can_cancel: yes("can_cancel"), waiting: yes("waiting"), taken: n("taken"), earlier: n("earlier"),
        last_picture: v["last_picture"].as_str().map(PathBuf::from), epoch: 0, epochs: 0, round: 0,
    }
}

fn session(s: &Value, out: &mut Vec<String>) -> usize {
    let play = Rc::new(Play { s: RefCell::new(start()), rounds: s["rounds"] == true, yes: Cell::new(true), calls: RefCell::default() });
    let asks: Rc<RefCell<Vec<Box<dyn FnOnce(bool)>>>> = Rc::default();
    let over: Rc<Cell<Option<(&'static str, bool)>>> = Rc::default();
    let (a, o) = (asks.clone(), over.clone());
    let w = Training::new(Box::new(Played(play.clone())), st(&s["name"]), move |f| a.borrow_mut().push(f), move |how, test| o.set(Some((how, test))));
    let mut n = 0;
    for (i, step) in list(&s["steps"]).iter().enumerate() {
        play.yes.set(step["yes"] == true);
        play.calls.borrow_mut().clear();
        let mut bad = vec![];
        let op = st(&step["op"]);
        match op {
            "open" => {}
            "poll" | "end" => {
                *play.s.borrow_mut() = played(&step["session"]);
                w.poll();
            }
            "take" => w.take_round(),
            "train" => w.train_now(),
            "keep" => w.set_keep(step["on"] == true),
            "cancel" => differ(&json!(w.cancel_now()), &step["said"], "said", &mut bad),
            "ask" | "escape" => w.ask_cancel(),
            "ok" => w.accept(),
            "test" => w.live_test(),
            other => panic!("{other}?"),
        }
        let asked = list(&step["asked"]);
        differ(&json!(asks.borrow().len()), &json!(asked.len()), "asks", &mut bad);
        let answers = std::mem::take(&mut *asks.borrow_mut());
        answers.into_iter().zip(asked).for_each(|(f, a)| f(a["answer"] == "Yes"));
        if op != "open" {
            differ(&json!(*play.calls.borrow()), &step["calls"], "calls", &mut bad);
        }
        let v = w.view();
        let mut python = step["state"].clone();
        assert!(v.elapsed.starts_with("Time taken 00:0"));
        python["elapsed"] = Value::Null;
        let mine = json!({"title": v.title, "job": v.job, "stage": v.stage, "progress": (1000.0 * v.progress).round_ties_even() / 1000.0, "percent": v.percent, "elapsed": null, "left": v.left,
            "detail": v.detail, "note": v.note.then_some(NOTE), "rounds": v.rounds.then(round_help), "thumb": v.thumb.as_ref().map(|m| [m.cols(), m.rows()]), "earlier": v.earlier, "keep": v.keep,
            "can_keep": (!v.earlier.is_empty()).then_some(v.can_keep), "train": v.train, "can_train": v.can_train, "take": take_text(), "can_take": v.can_take,
            "results": v.results.iter().map(|r| json!([r.name, r.value, r.tip])).collect::<Vec<_>>(), "extra": v.extra, "cancel": v.cancel, "can_cancel": v.can_cancel, "test": v.test, "ok": v.ok,
            "open": over.get().is_none(), "outcome": python["outcome"], "live": over.get().is_some_and(|o| o.1)});
        if let Some((how, _)) = over.get() {
            differ(&json!(how), &python["outcome"], "outcome", &mut bad);
        }
        differ(&mine, &python, "state", &mut bad);
        n += count(step);
        out.extend(bad.into_iter().map(|d| format!("step {i} {op}: {d}")));
    }
    n
}

#[test]
fn same_as_python() {
    t::no_screen();
    let all: Vec<_> = recorded("train").into_iter().flat_map(|a| a.1).collect();
    let (mut n, mut steps, mut sessions, mut bad) = (0, 0, 0, vec![]);
    for s in &all {
        let v = s["v"].as_f64();
        match st(&s["kind"]) {
            "time" | "pct" => {
                n += 1;
                differ(&json!(if s["kind"] == "time" { fmt_time(v) } else { pct(v) }), &s["out"], st(&s["kind"]), &mut bad);
            }
            _ => {
                n += session(s, &mut bad);
                (steps, sessions) = (steps + list(&s["steps"]).len(), sessions + 1);
            }
        }
    }
    report("advanced training", sessions, steps, n, &bad);
}
