//! One scanned board through every job of the application, one job at a time.
//! Port of `core/board_cycle.py`.
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Job {
    pub pid: String,
    pub name: String,
}

struct Taken {
    pid: String,
    result: Value,
    saved: Vec<String>,
}

pub struct BoardCycle {
    pub code: Option<String>,
    pub jobs: Vec<Job>,
    index: usize,
    results: Vec<Taken>,
    pub capturing: Option<String>,
    /// tells this board from every other one, also with the same code
    pub no: u64,
    pub started: Instant,
    pub finished: Option<Instant>,
}

fn passed(r: &Value) -> bool {
    r.get("verdict").and_then(Value::as_str) == Some("PASS")
}

impl BoardCycle {
    pub fn new(code: Option<String>, jobs: Vec<Job>) -> Self {
        static NO: AtomicU64 = AtomicU64::new(1);
        BoardCycle { code, jobs, index: 0, results: vec![], capturing: None, no: NO.fetch_add(1, Ordering::Relaxed), started: Instant::now(), finished: None }
    }
    pub fn result(&self, pid: &str) -> Option<&Value> {
        self.results.iter().find(|t| t.pid == pid).map(|t| &t.result)
    }
    /// How many jobs are behind it.
    pub fn index(&self) -> usize {
        self.index
    }
    pub fn total(&self) -> usize {
        self.jobs.len()
    }
    pub fn label(&self) -> &str {
        self.code.as_deref().filter(|c| !c.is_empty()).unwrap_or("without barcode")
    }
    pub fn taken(&self) -> usize {
        self.results.len()
    }
    pub fn done(&self) -> bool {
        self.index >= self.jobs.len() && self.capturing.is_none()
    }
    pub fn busy(&self) -> bool {
        self.capturing.is_some()
    }
    pub fn current(&self) -> Option<&Job> {
        self.jobs.get(self.index)
    }
    pub fn name_of<'a>(&'a self, pid: &'a str) -> &'a str {
        self.jobs.iter().find(|j| j.pid == pid).map_or(pid, |j| &j.name)
    }
    pub fn state_of(&self, pid: &str) -> &'static str {
        if let Some(r) = self.result(pid) {
            return if passed(r) { "pass" } else { "fail" };
        }
        if self.capturing.as_deref() == Some(pid) {
            return "busy";
        }
        if self.current().is_some_and(|j| j.pid == pid) { "next" } else { "waiting" }
    }
    /// The job whose picture is taken now; None while one is being taken.
    pub fn begin(&mut self) -> Option<String> {
        if self.capturing.is_some() {
            return None;
        }
        self.capturing = Some(self.current()?.pid.clone());
        self.capturing.clone()
    }
    /// True when the result is this board's, for the job being captured.
    pub fn accept(&mut self, pid: &str, result: Value, saved: Vec<String>) -> bool {
        if self.capturing.as_deref() != Some(pid) || self.result(pid).is_some() {
            return false;
        }
        let saved = saved.into_iter().filter(|p| !p.is_empty()).collect();
        self.results.push(Taken { pid: pid.into(), result, saved });
        self.capturing = None;
        self.index += 1;
        if self.index >= self.jobs.len() {
            self.finished = Some(Instant::now());
        }
        true
    }
    pub fn failed(&mut self, pid: &str) -> bool {
        let mine = self.capturing.as_deref() == Some(pid);
        if mine {
            self.capturing = None;
        }
        mine
    }
    pub fn cancel_capture(&mut self) {
        self.capturing = None;
    }
    pub fn can_undo(&self) -> bool {
        self.capturing.is_none() && self.index > 0 && !self.done()
    }
    /// The last job taken back: (pid, result, saved paths).
    pub fn undo(&mut self) -> Option<(String, Option<Value>, Vec<String>)> {
        if !self.can_undo() {
            return None;
        }
        self.index -= 1;
        self.finished = None;
        let pid = self.jobs[self.index].pid.clone();
        Some(match self.results.iter().position(|t| t.pid == pid) {
            Some(i) => {
                let t = self.results.remove(i);
                (pid, Some(t.result), t.saved)
            }
            None => (pid, None, vec![]),
        })
    }
    /// PASS only when every job was inspected and passed.
    pub fn verdict(&self) -> &'static str {
        let all = self.results.len() >= self.jobs.len()
            && self.results.iter().all(|t| passed(&t.result));
        if all { "PASS" } else { "FAIL" }
    }
    pub fn summary(&self) -> Vec<Value> {
        self.jobs
            .iter()
            .map(|j| {
                let v = self.result(&j.pid).and_then(|r| r.get("verdict")).cloned();
                json!({"pid": j.pid, "name": j.name, "verdict": v.unwrap_or(json!(""))})
            })
            .collect()
    }
}
