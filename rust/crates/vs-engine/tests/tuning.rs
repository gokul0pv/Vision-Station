//! Light tuning, diagnostics and the labelled dataset against the Python
//! app's own answers (tools/record_tuning.py).
//!
//! Decided before the first run: everything is equal as recorded.
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use vs_cv::{ops, Mat};
use vs_engine::dataset::Dataset;
use vs_engine::light_tuning::{self as light, Chosen, Judge, Try};
use vs_engine::{diagnostics, imio, PyErr, PyResult};

mod common;
use common::differ;

fn dir() -> PathBuf {
    let d = std::env::var_os("VS_TUNING_CASES").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.check/tuning"), PathBuf::from);
    std::path::absolute(d).unwrap()
}
fn pic(name: &Value) -> Mat {
    imio::imread(&dir().join(format!("{}.png", name.as_str().unwrap())), ops::IMREAD_UNCHANGED).unwrap()
}
fn bytes(m: &Mat) -> Vec<u8> {
    (0..m.rows()).flat_map(|y| m.row::<u8>(y).to_vec()).collect()
}
fn error(e: &PyErr) -> Value {
    json!({"error": [e.ty, e.msg]})
}
fn said(r: &Chosen) -> Value {
    let words = |seconds, by_person| Chosen { seconds, by_person, ..r.clone() }.describe();
    let all = |t: &[Try]| -> Value { t.iter().map(Try::json).collect() };
    json!({"level": r.level, "exposure_ms": r.exposure_ms, "ai": r.ai, "best": r.best.json(), "rows": all(&r.tries), "exposures": r.exposures,
           "words": [words(12.4, false), words(0.5, true)], "top": [all(&r.top(5)), all(&r.top(2))]})
}
fn tune(c: &Value) -> Option<String> {
    let scene = pic(&c["picture"]);
    let (px, f) = (bytes(&scene), |k: &str| c[k].as_f64().unwrap());
    let (gain, base) = (f("gain"), f("base"));
    let n = |k: &str| c[k].as_u64().unwrap();
    let (level, ms, shots, asked) = (Cell::new(0i64), Cell::new(base), Cell::new(0u64), Cell::new(0));
    let (sets, told) = (RefCell::new(vec![]), RefCell::new(vec![]));
    let mut grab = || {
        shots.set(shots.get() + 1);
        let v: Vec<u8> = px.iter().map(|p| (*p as f64 * gain * level.get() as f64 * ms.get() / base).min(255.0) as u8).collect();
        (shots.get() <= n("last")).then(|| Mat::from_slice(scene.rows(), scene.cols(), scene.channels(), &v))
    };
    let mut scripted = |_: &Mat, t: &mut Try| -> PyResult<()> {
        let s = &c["script"][asked.get()];
        asked.set(asked.get() + 1);
        (t.parts, t.parts_found, t.text) = (s["parts"].as_f64(), s["parts_found"].as_u64().unwrap() as usize, s["text"].as_f64());
        Ok(())
    };
    let mut real = |m: &Mat, t: &mut Try| light::ask_ai(m, t);
    let ai: &mut dyn FnMut(&Mat, &mut Try) -> PyResult<()> = if c["real"] == true { &mut real } else { &mut scripted };
    let mut j = Judge { grab: &mut grab, ai: (c["use_ai"] == true).then_some(ai), progress: &mut |i, n, t| told.borrow_mut().push(json!([i, n, t.level])), stop: &|| shots.get() >= n("stop") };
    let levels: Vec<i64> = c["levels"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    let mut got = json!({});
    let put = |got: &mut Value, k: &str, r: PyResult<Chosen>| match r {
        Ok(r) => { got[k] = said(&r); Some(r) }
        Err(e) => { got["error"] = error(&e)["error"].clone(); None }
    };
    let r = light::best_level(|l| { level.set(l); sets.borrow_mut().push(json!(l)); Ok(()) }, &mut j, &levels, c["fine"] == true);
    if let Some(r) = put(&mut got, "level", r) {
        let done = r.tries.len();
        let r = light::best_exposure(r, |v| { ms.set(v); sets.borrow_mut().push(json!(v)); Ok(()) }, &mut j, base, done, None);
        put(&mut got, "exposure", r);
    }
    differ("", &c["out"], &got, false).or_else(|| differ("sets", &c["sets"], &json!(*sets.borrow()), false)).or_else(|| differ("told", &c["told"], &json!(*told.borrow()), false))
}
fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let t = to.join(e.file_name());
        if e.path().is_dir() { copy(&e.path(), &t) } else { std::fs::copy(e.path(), t).map(|_| ()).unwrap() }
    }
}
fn files(root: &Path, at: &Path, job: &str, out: &mut BTreeMap<String, Value>) {
    for e in std::fs::read_dir(at).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            files(root, &p, job, out);
            continue;
        }
        let name = p.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
        let b = std::fs::read(&p).unwrap();
        let picture = name.ends_with(".png") || name.ends_with(".jpg");
        out.insert(name, if picture { json!(b.len()) } else { json!(String::from_utf8(b).unwrap().replace(job, "<job>")) });
    }
}
fn dataset(c: &Value) -> Option<String> {
    let name = c["job"].as_str().unwrap();
    let job = std::env::temp_dir().join(format!("vs-data-{}-{name}", std::process::id()));
    copy(&dir().join(name), &job);
    let mut d = Dataset::open(&job).unwrap();
    let mut bad = None;
    for s in c["steps"].as_array().unwrap() {
        let word = || s["with"][0].as_str().unwrap();
        let got = match s["do"].as_str().unwrap() {
            // Python says -1 where there is none
            "add_class" => d.add_class(word()).map(|k| json!(k.map_or(-1, |k| k as i64))),
            "remove_class" => d.remove_class(word()).map(|()| Value::Null),
            "set" => d.set(word(), s["with"][1].as_array().unwrap().clone()).map(|()| Value::Null),
            _ => d.export(&job.join("out")).map(|mut v| {
                assert_eq!(v["path"], json!(job.join("out")));
                v["path"] = json!("out");
                v
            }),
        }.unwrap_or_else(|e| error(&e));
        let at = s["do"].as_str().unwrap();
        bad = bad.or_else(|| differ(at, &s["got"], &got, false)).or_else(|| differ(at, &s["saved"], &json!(std::fs::read_to_string(job.join("dataset/labels.json")).ok()), false))
            .or_else(|| differ(at, &s["stats"], &d.stats(), false)).or_else(|| differ(at, &s["warnings"], &json!(d.warnings()), false));
    }
    let mut got = BTreeMap::new();
    files(&job.join("out"), &job.join("out"), &job.to_string_lossy(), &mut got);
    // and it opens again as it was left
    let again = Dataset::open(&job).unwrap();
    assert!(again.classes == d.classes && again.boxes == d.boxes);
    bad = bad.or_else(|| differ("files", &c["files"], &if job.join("out").exists() { json!(got) } else { Value::Null }, false));
    std::fs::remove_dir_all(&job).unwrap();
    bad
}
fn scores(c: &Value) -> Option<String> {
    let mut tries: Vec<Try> = c["tries"].as_array().unwrap().iter().map(|v| {
        let f = |k: &str| v[k].as_f64().unwrap();
        let mut t = Try::default();
        (t.level, t.mean, t.clip, t.dark, t.detail) = (v["level"].as_i64().unwrap(), f("mean"), f("clip"), f("dark"), f("detail"));
        (t.parts, t.parts_found, t.text) = (v["parts"].as_f64(), v["parts_found"].as_u64().unwrap() as usize, v["text"].as_f64());
        t
    }).collect();
    light::score(&mut tries);
    let mut got = json!({"scores": tries.iter().map(|t| t.score).collect::<Vec<_>>()});
    match light::choose(&tries) {
        Ok(b) => {
            got["level"] = json!(b.level);
            got["words"] = json!(Chosen { level: b.level, best: b.clone(), tries: tries.clone(), ai: true, seconds: 3.0, ..Default::default() }.describe());
        }
        Err(e) => got["error"] = json!(e.msg),
    }
    differ("", &c["out"], &got, false)
}
fn compare(c: &Value) -> Option<String> {
    match c["kind"].as_str().unwrap() {
        "measure" => {
            let t = light::measure(&pic(&c["picture"])).unwrap();
            differ("", &c["out"], &json!({"mean": t.mean, "clip": t.clip, "dark": t.dark, "detail": t.detail}), false)
        }
        "mono" => {
            let m = light::to_mono(&pic(&c["picture"]), c["channel"].as_str().unwrap()).unwrap();
            let w = pic(&c["out"]);
            ((w.rows(), w.cols(), w.channels()) != (m.rows(), m.cols(), m.channels()) || bytes(&w) != bytes(&m)).then(|| "another picture".into())
        }
        "tune" => tune(c),
        "score" => scores(c),
        "quality" => {
            let roi = c["roi"].as_array().map(|a| std::array::from_fn(|i| a[i].as_f64().unwrap()));
            differ("", &c["out"], &diagnostics::picture(&pic(&c["picture"]), roi).unwrap(), false)
        }
        "robust" => differ("margins", &c["margins"], &json!(diagnostics::margins(&c["result"], &c["recipe"])), false)
            .or_else(|| differ("timing", &c["timing"], &diagnostics::timing(&c["result"]), false))
            .or_else(|| differ("stability", &c["stability"], &json!(diagnostics::stability(c["results"].as_array().unwrap())), false)),
        "dataset" => dataset(c),
        k => panic!("{k}: no comparison for this kind"),
    }
}

#[test]
fn same_as_python() {
    // the networks tools/record_parts.py made; set before any other thread starts
    let parts = std::env::var_os("VS_PARTS_CASES").map_or_else(|| dir().join("../parts"), PathBuf::from).join("pieces/home");
    let home = std::path::absolute(parts).unwrap();
    for (k, v) in [("VS_HOME", home.clone()), ("VS_BACKBONE", home.join("backbone.onnx")), ("VS_PART_MODEL", home.join("models/parts/parts_general.onnx")), ("VS_DEVICE", "CPU".into())] {
        std::env::set_var(k, v);
    }
    let text = std::fs::read_to_string(dir().join("tuning.jsonl")).expect("run tools/check.sh");
    let cases: Vec<Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let (next, found) = (AtomicUsize::new(0), Mutex::new(vec![None; cases.len()]));
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8) {
            s.spawn(|| while let Some((i, c)) = { let i = next.fetch_add(1, Ordering::Relaxed); cases.get(i).map(|c| (i, c)) } {
                let d = std::panic::catch_unwind(|| compare(c)).unwrap_or_else(|_| Some("stopped with a panic".into()));
                found.lock().unwrap()[i] = Some(d);
            });
        }
    });
    let mut seen: BTreeMap<&str, (usize, Vec<String>)> = BTreeMap::new();
    for (i, (c, d)) in cases.iter().zip(found.into_inner().unwrap()).enumerate() {
        let e = seen.entry(c["kind"].as_str().unwrap()).or_default();
        e.0 += 1;
        e.1.extend(d.expect("every case is compared").map(|d| format!("[{i}] {} {} {d}", c["picture"], c["job"])));
    }
    for (k, (n, bad)) in &seen {
        println!("{k}: {n}, {} differ", bad.len());
        bad.iter().take(6).for_each(|d| println!("   {}", d.chars().take(700).collect::<String>()));
    }
    assert!(seen.values().all(|s| s.1.is_empty()));
}
