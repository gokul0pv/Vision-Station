//! Training a job's own network, from the camera's pictures to the finished
//! job, against the Python app's own sessions (tools/record_training.py).
//! tools/fake_vforge.sh stands in for the trainer, so what is compared is all
//! but the learning itself: every tile and label handed over, how the trainer
//! is started, the test of the model, the job's files, and what the window is
//! told, for good runs and for every way one can fail.
//!
//! Decided before the first run: everything is equal as recorded. Times are
//! not compared.
#![cfg(unix)]
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use vs_cv::{ops, Mat};
use vs_engine::training::{Light, Session, Setup, State, ROUND};
use vs_engine::{advanced, imio};

mod common;
use common::{differ, short};

/// The trainer is found through the environment: one test at a time.
static ONE: Mutex<()> = Mutex::new(());
fn alone() -> MutexGuard<'static, ()> {
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}
fn root() -> PathBuf {
    std::path::absolute(Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap()
}
fn cases() -> PathBuf {
    std::env::var_os("VS_TRAINING_CASES").map_or_else(|| root().join(".check/train"), PathBuf::from)
}
struct Lamp(i64, Mutex<Vec<Value>>);
impl Lamp {
    fn note(&self, v: Value) {
        self.1.lock().unwrap().push(v);
    }
}
impl Light for Lamp {
    fn use_job_level(&self, job: &str, taught: Option<i64>) {
        self.note(json!(["use", job, taught]));
    }
    fn hold(&self, why: &str) {
        self.note(json!(["hold", why]));
    }
    fn release(&self, why: &str) {
        self.note(json!(["release", why]));
    }
    fn settle(&self) {
        self.note(json!(["settle"]));
    }
    fn job_level(&self, _: &str, _: Option<i64>) -> Option<i64> {
        Some(self.0)
    }
    fn send_level(&self, v: i64) {
        self.note(json!(["level", v]));
    }
    fn level_now(&self) -> Option<i64> {
        None
    }
}
fn walk(d: &Path, at: &Path, out: &mut BTreeMap<String, Value>) {
    for e in std::fs::read_dir(at).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(d, &p, out);
            continue;
        }
        let name = p.strip_prefix(d).unwrap().to_string_lossy().into_owned();
        let v = if name.ends_with(".png") {
            let m = imio::imread(&p, ops::IMREAD_COLOR).unwrap();
            let mut h = crc32fast::Hasher::new();
            (0..m.rows()).for_each(|y| h.update(m.row::<u8>(y)));
            format!("({}, {}, {}) {:08x}", m.rows(), m.cols(), m.channels(), h.finalize())
        } else if name.ends_with(".txt") || name.ends_with(".yaml") {
            std::fs::read_to_string(&p).unwrap()
        } else {
            String::new()
        };
        out.insert(name, v.into());
    }
}
fn files(d: &Path) -> Value {
    let mut out = BTreeMap::new();
    walk(d, d, &mut out);
    json!(out)
}
/// Pictures are named by when they were taken: T0, T1, ... in order.
fn stamps(t: String) -> String {
    let all: BTreeSet<String> = t.match_indices("good_").filter_map(|(i, _)| t.get(i + 5..i + 23)).filter(|s| {
        s.as_bytes()[8] == b'_' && s.bytes().filter(u8::is_ascii_digit).count() == 17
    }).map(String::from).collect();
    all.iter().enumerate().fold(t, |t, (i, s)| t.replace(s.as_str(), &format!("T{i}")))
}
fn told(s: &State) -> Value {
    let mut result = s.result.clone().unwrap_or(Value::Null);
    if let Some(r) = result.as_object_mut() {
        r.shift_remove("seconds");
    }
    json!({"stage": s.stage, "progress": s.progress, "message": s.message, "ok": s.ok, "cancelled": s.cancelled, "error": s.error, "result": result,
           "epoch": s.epoch, "epochs": s.epochs, "round": s.round, "taken": s.taken, "earlier": s.earlier, "can_cancel": s.can_cancel})
}
fn read(p: PathBuf) -> Value {
    std::fs::read(p).ok().map_or(Value::Null, |b| serde_json::from_slice(&b).unwrap())
}
struct Bench {
    work: PathBuf,
    forge: PathBuf,
    pics: HashMap<String, Mat>,
}
impl Bench {
    fn new(name: &str) -> Bench {
        let work = std::path::absolute(std::env::temp_dir().join(format!("vs-training-{name}-{}", std::process::id()))).unwrap();
        let forge = work.join("forge");
        std::fs::create_dir_all(&forge).unwrap();
        std::fs::copy(root().join("tools/fake_vforge.sh"), forge.join("vforge")).unwrap();
        std::fs::copy(cases().join("net.onnx"), forge.join("net.onnx")).expect("run tools/check.sh");
        std::env::set_var("VS_HOME", root());
        std::env::set_var("VS_FORGE", forge.join("vforge"));
        let mut pics = HashMap::new();
        for e in std::fs::read_dir(cases()).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "png")) {
            pics.insert(e.file_stem().unwrap().to_string_lossy().into(), imio::imread(&e, ops::IMREAD_COLOR).unwrap());
        }
        Bench { work, forge, pics }
    }
    fn job(&self, name: &str, spec: &Value) -> PathBuf {
        let d = self.work.join(name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::copy(cases().join("ref.png"), d.join("reference.png")).unwrap();
        std::fs::write(d.join("project.json"), spec.to_string()).unwrap();
        d
    }
    fn trainer(&self, does: &[&str]) {
        let _ = std::fs::remove_dir_all(self.forge.join("data"));
        std::fs::write(self.forge.join("args.txt"), "").unwrap();
        std::fs::write(self.forge.join("mode"), does.join("\n") + "\n").unwrap();
    }
    fn setup(&self, names: &[Value]) -> Setup {
        let mut left: VecDeque<Option<Mat>> = names.iter().map(|n| n.as_str().map(|n| self.pics[n].clone())).collect();
        let mut s = Setup::new(Box::new(move || Ok(left.pop_front().flatten())));
        s.pictures = names.len();
        s
    }
}
impl Drop for Bench {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.work);
    }
}

#[test]
fn same_as_python() {
    let _one = alone();
    let b = Bench::new("same");
    let mut bad = vec![];
    let (mut n, mut tiles) = (0, 0);
    let mut lists: Vec<PathBuf> = std::fs::read_dir(cases()).expect("run tools/check.sh").flatten().map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "jsonl"))
        // one set alone, so that several run side by side (tools/check.sh)
        .filter(|p| std::env::var("VS_TRAINING_SET").map_or(true, |s| p.ends_with(format!("training-{s}.jsonl")))).collect();
    lists.sort();
    assert!(!lists.is_empty());
    for c in lists.iter().flat_map(|p| std::fs::read_to_string(p).unwrap().lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).collect::<Vec<_>>()) {
        let job = b.job(c["name"].as_str().unwrap(), &c["spec"]);
        for (k, t) in c["teachings"].as_array().unwrap().iter().enumerate() {
            let does: Vec<&str> = t["mode"].as_array().unwrap().iter().map(|m| m.as_str().unwrap()).collect();
            b.trainer(&does);
            let names = t["pictures"].as_array().unwrap();
            let mut s = b.setup(names);
            let o = &t["options"];
            let lamp = o["light"].as_i64().map(|v| Arc::new(Lamp(v, Mutex::default())));
            s.job = lamp.as_ref().map(|_| "j".into());
            s.light = lamp.clone().map(|l| l as Arc<dyn Light>);
            s.pictures = o["n_pictures"].as_u64().map_or(s.pictures, |v| v as usize);
            s.epochs = o["epochs"].as_u64().map(|v| v as u32);
            s.model_size = o["model_size"].as_str().unwrap_or("small").into();
            s.rounds = o["rounds"] == true;
            s.keep_earlier = o["keep_earlier"] != false;
            let mut run = Session::start(&job, s).unwrap();
            let mut rounds = 0;
            while !run.snapshot().done {
                if run.snapshot().waiting {
                    if rounds < names.len() / ROUND { run.take_round() } else { run.finish_capture(None) };
                    rounds += 1;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            run.wait();
            let (mut model, mut spec) = (read(job.join("advanced/model.json")), read(job.join("project.json")));
            for v in [&mut model, &mut spec["advanced"]] {
                if let Some(o) = v.as_object_mut() {
                    o.shift_remove("trained_at");
                }
            }
            let got = json!({
                "state": told(&run.snapshot()), "model": model, "job": spec, "files": files(&job), "given": files(&b.forge.join("data")),
                "args": std::fs::read_to_string(b.forge.join("args.txt")).unwrap(),
                "light": lamp.map(|l| l.1.lock().unwrap().clone()),
            });
            let got: Value = serde_json::from_str(&stamps(got.to_string()).replace(&*b.work.to_string_lossy(), "<WORK>")).unwrap();
            tiles += t["given"].as_object().unwrap().keys().filter(|k| k.ends_with(".png")).count();
            n += 1;
            for (key, v) in got.as_object().unwrap() {
                if let Some(d) = differ(key, &t[key], v, false) {
                    bad.push(format!("{} teaching {} {}", c["name"], k + 1, d));
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    bad.iter().take(20).for_each(|d| println!("   {}", short(&json!(d))));
    println!("{n} teachings, {tiles} tiles, {} differ", bad.len());
    assert!(bad.is_empty());
}

fn small_job() -> Value {
    json!({"name": "stop", "reference_image": "reference.png", "tools": [
        {"id": "u0", "type": "presence", "params": {"roi": [112, 122, 106, 106], "min_score": 0.3}}]})
}
fn until(s: &Session, what: &str, f: impl Fn(&State) -> bool) {
    let t = Instant::now();
    while !f(&s.snapshot()) {
        assert!(t.elapsed() < Duration::from_secs(30), "{what}: {:?}", s.snapshot());
        std::thread::sleep(Duration::from_millis(5));
    }
}
#[test]
fn cancelled_while_waiting_for_the_board_leaves_nothing() {
    let _one = alone();
    let b = Bench::new("wait");
    let job = b.job("stop", &small_job());
    let mut s = b.setup(&[json!("a")]);
    s.rounds = true;
    let mut run = Session::start(&job, s).unwrap();
    until(&run, "not waiting", |s| s.waiting);
    assert!(!run.finish_capture(None), "trained with no pictures");
    assert!(run.cancel());
    run.wait();
    let s = run.snapshot();
    assert!(s.done && s.cancelled && !s.ok && s.error.is_none(), "{s:?}");
    assert!(!advanced::folder_of(&job).exists());
}
#[test]
fn cancelled_while_training_ends_the_trainer_and_keeps_the_last_model() {
    let _one = alone();
    let b = Bench::new("stop");
    let job = b.job("stop", &small_job());
    b.trainer(&["ok", "sleeps"]);
    let two = [json!("a"), json!("b")];
    let mut run = Session::start(&job, b.setup(&two)).unwrap();
    run.wait();
    assert!(run.snapshot().ok, "{:?}", run.snapshot());
    assert!(!run.cancel(), "a finished training was cancelled");
    let before = (files(&job), std::fs::read(job.join("project.json")).unwrap());
    let mut run = Session::start(&job, b.setup(&two)).unwrap();
    until(&run, "the trainer did not start", |s| s.stage == "train" && s.epoch == 1 && b.forge.join("pid").exists());
    let t = Instant::now();
    assert!(run.cancel());
    run.wait();
    assert!(t.elapsed() < Duration::from_secs(8), "took {:?}", t.elapsed());
    assert!(run.snapshot().cancelled, "{:?}", run.snapshot());
    assert!(before == (files(&job), std::fs::read(job.join("project.json")).unwrap()), "the job is not as it was");
    let pid = std::fs::read_to_string(b.forge.join("pid")).unwrap();
    let alive = std::process::Command::new("kill").args(["-0", pid.trim()]).output().unwrap().status.success();
    assert!(!alive, "the trainer still runs");
}
#[test]
fn a_trainer_left_running_is_ended_first() {
    use vs_os::trainer_guard;
    let _one = alone();
    let b = Bench::new("stale");
    let job = b.job("stop", &small_job());
    let adv = advanced::folder_of(&job);
    std::fs::create_dir_all(&adv).unwrap();
    // a program of the trainer's name, working on this job
    let own = b.work.join("bin");
    std::fs::create_dir_all(&own).unwrap();
    std::os::unix::fs::symlink("/bin/sleep", own.join("sleep")).unwrap();
    let mut left = std::process::Command::new(own.join("sleep")).arg("60").spawn().unwrap();
    trainer_guard::write_pid(&adv, left.id());
    let t = Instant::now();
    let reap = std::thread::spawn(move || left.wait().unwrap());
    assert_eq!(trainer_guard::stop_stale(&adv, &own.join("sleep"), Duration::from_secs(5)).len(), 1);
    assert!(!reap.join().unwrap().success() && t.elapsed() < Duration::from_secs(4));
    assert!(!adv.join("trainer.pid").exists());
    // another program under the noted number is left alone
    let mut other = std::process::Command::new("/bin/sleep").arg("5").spawn().unwrap();
    trainer_guard::write_pid(&adv, other.id());
    assert!(trainer_guard::stop_stale(&adv, Path::new("vforge"), Duration::from_secs(1)).is_empty());
    assert!(other.try_wait().unwrap().is_none());
    other.kill().unwrap();
    other.wait().unwrap();
}
