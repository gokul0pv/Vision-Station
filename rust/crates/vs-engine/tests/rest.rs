//! The smaller parts of the engine against the Python app's own answers
//! (tools/record_rest.py): exposure, picture colour, and a side's teaching
//! table (examples, test, tune, train, small pictures).
//!
//! Decided before the first run: everything is equal as recorded.
//! The trained surface check needs models/ and runtime/ (tools/get_models.py).
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use vs_cv::{ops, Mat};
use vs_engine::picture_colour::{self as colour, Colour};
use vs_engine::{exposure, imio, side, Project, PyErr};

mod common;
use common::differ;

fn dir() -> PathBuf {
    let d = std::env::var_os("VS_REST_CASES").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.check/rest"), PathBuf::from);
    std::path::absolute(d).unwrap()
}
fn pic(c: &Value) -> Mat {
    imio::imread(&dir().join(format!("{}.png", c["picture"].as_str().unwrap())), ops::IMREAD_UNCHANGED).unwrap()
}
fn roi(v: &Value) -> Option<[f64; 4]> {
    v.as_array().map(|a| std::array::from_fn(|i| a[i].as_f64().unwrap()))
}
fn bytes(m: &Mat) -> Vec<u8> {
    (0..m.rows()).flat_map(|y| m.row::<u8>(y).to_vec()).collect()
}
fn same_picture(want: &Path, got: &Mat) -> Option<String> {
    let w = imio::imread(want, ops::IMREAD_UNCHANGED).unwrap();
    let size = |m: &Mat| (m.rows(), m.cols(), m.channels());
    if size(&w) != size(got) {
        return Some(format!("size: python {:?} rust {:?}", size(&w), size(got)));
    }
    let n = bytes(&w).iter().zip(&bytes(got)).filter(|(a, b)| a != b).count();
    (n > 0).then(|| format!("{n} values differ in {}", want.display()))
}
fn find(c: &Value) -> Option<String> {
    let (light, gain, last) = (pic(c), c["gain"].as_f64().unwrap(), c["last"].as_u64());
    let f = |k: &str| c[k].as_f64().unwrap();
    let mut n = 0;
    let shot = |ms: f64| {
        n += 1;
        if last.is_some_and(|l| n > l) {
            return Ok(None);
        }
        let v: Vec<u8> = bytes(&light).iter().map(|b| (*b as f64 * gain * ms).min(255.0) as u8).collect();
        Ok(Some(Mat::from_slice(light.rows(), light.cols(), light.channels(), &v)))
    };
    let got = exposure::find(shot, roi(&c["roi"]), f("lo"), f("hi"), f("target"), c["steps"].as_u64().unwrap() as usize).unwrap();
    differ("", &c["out"], &got, false)
}
fn choose(c: &Value) -> Option<String> {
    let said = c["said"].as_array().unwrap();
    let n = std::cell::Cell::new(0);
    let judge = |_: &Mat| {
        n.set(n.get() + 1);
        let v = &said[n.get() - 1];
        if v == "broken" { Err(PyErr::value("no answer")) } else { Ok(v.clone()) }
    };
    let (best, rows) = colour::choose(&pic(c), judge, || n.get() as u64 >= c["stop"].as_u64().unwrap()).unwrap();
    differ("best", &c["best"], &json!(best.map(|b| b.json())), false).or_else(|| differ("rows", &c["rows"], &json!(rows), false))
}
fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let t = to.join(e.file_name());
        if e.path().is_dir() { copy(&e.path(), &t) } else { std::fs::copy(e.path(), t).map(|_| ()).unwrap() }
    }
}
fn table(c: &Value) -> Option<String> {
    let name = c["job"].as_str().unwrap();
    let root = std::env::temp_dir().join(format!("vs-rest-{}-{name}", std::process::id()));
    copy(&dir().join(name), &root);
    let folder = root.join("sides/top");
    let id = c["tool"].as_str().unwrap();
    let base = format!("{}/", folder.display());
    let plain = |v: &Value| -> Value { serde_json::from_str(&v.to_string().replace(&base, "")).unwrap() };
    let mut p = Project::load(&folder).unwrap();
    let mut bad = None;
    for s in c["steps"].as_array().unwrap() {
        let got = match &s["step"] {
            Value::String(k) if k == "test" => p.evaluate(id).map(|mut v| {
                let (text, level) = side::summary(&v);
                v["said"] = json!([text, level]);
                v
            }),
            Value::String(k) if k == "tune" => p.tune(id),
            Value::String(_) => p.train_check(id),
            size => {
                let tool = p.spec["tools"].as_array().unwrap().iter().find(|t| t["id"] == id).unwrap().clone();
                let n = |i: usize| size[i].as_u64().unwrap() as usize;
                let all = side::examples(&folder, id);
                if all.len() != s["out"].as_array().unwrap().len() {
                    bad = Some(format!("{} examples", all.len()));
                }
                for ((path, _), want) in all.iter().zip(s["out"].as_array().unwrap()) {
                    let t = p.thumb(&tool, path, n(0), n(1)).unwrap();
                    bad = bad.or(match (want.as_str(), t) {
                        (None, None) => None,
                        (Some(f), Some(t)) => same_picture(&dir().join(f), &t),
                        (w, t) => Some(format!("{}: python {w:?} rust a picture: {}", path.display(), t.is_some())),
                    });
                }
                Ok(s["out"].clone())
            }
        };
        let got = got.unwrap_or_else(|e| json!({"error": [e.ty, e.msg]}));
        bad = bad.or_else(|| differ(&format!("{} out", s["step"]), &s["out"], &plain(&got), false))
            .or_else(|| differ(&format!("{} recipe", s["step"]), &s["tools"], &plain(&p.spec["tools"]), false));
        // and what was saved is what is used
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(folder.join("project.json")).unwrap()).unwrap();
        bad = bad.or_else(|| differ("saved", &saved["tools"], &p.spec["tools"], false));
    }
    std::fs::remove_dir_all(&root).unwrap();
    bad
}

fn compare(c: &Value) -> Option<String> {
    match c["kind"].as_str().unwrap() {
        "advise" => differ("", &c["out"], &exposure::advise(&pic(c), roi(&c["roi"]), c["purpose"].as_str().unwrap()), false),
        "find" => find(c),
        "measure" => {
            let m = colour::measure(&pic(c), colour::SATURATION).unwrap();
            differ("", &c["out"], &json!(m.map(|m| m.json())), false).or_else(|| differ("matrix", &c["matrix"], &json!(m.map(|m| m.matrix().map(|r| r.map(f64::from)))), false))
        }
        "apply" => {
            let p = &c["params"];
            let k = Colour { black: p["black"].as_i64().unwrap(), white: p["white"].as_i64().unwrap(), saturation: p["saturation"].as_f64().unwrap() };
            same_picture(&dir().join(format!("{}.png", c["out"].as_str().unwrap())), &k.apply(&pic(c)).unwrap())
        }
        "clean" => differ("", &c["out"], &json!(Colour::of(&c["params"]).map(|m| m.json())), false),
        "choose" => choose(c),
        "summary" => {
            let (text, level) = side::summary(&c["ev"]);
            differ("", &c["out"], &json!([text, level]), false)
        }
        "side" => table(c),
        k => panic!("{k}: no comparison for this kind"),
    }
}

#[test]
fn same_as_python() {
    // set before any other thread starts
    std::env::set_var("VS_HOME", Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
    let cases: Vec<Value> = ["small", "teach", "learn"].iter().flat_map(|part| {
        let text = std::fs::read_to_string(dir().join(format!("rest-{part}.jsonl"))).expect("run tools/check.sh");
        text.lines().map(|l| serde_json::from_str(l).unwrap()).collect::<Vec<_>>()
    }).collect();
    // no case needs another; the long ones first, so that no core waits for one
    let mut order: Vec<usize> = (0..cases.len()).collect();
    order.sort_by_key(|i| cases[*i]["kind"] != "side");
    let (next, found) = (AtomicUsize::new(0), Mutex::new(vec![None; cases.len()]));
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8) {
            s.spawn(|| while let Some(i) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                let d = compare(&cases[*i]);
                found.lock().unwrap()[*i] = Some(d);
            });
        }
    });
    let mut seen: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    for (c, d) in cases.iter().zip(found.into_inner().unwrap()) {
        let e = seen.entry(c["kind"].as_str().unwrap().into()).or_default();
        e.0 += 1;
        e.1.extend(d.expect("every case is compared").map(|d| format!("{} {d}", c.get("job").or(c.get("picture")).unwrap_or(&c["params"]))));
    }
    for (k, (n, bad)) in &seen {
        println!("{k}: {n}, {} differ", bad.len());
        bad.iter().take(5).for_each(|d| println!("   {}", d.chars().take(500).collect::<String>()));
    }
    assert!(seen.values().all(|s| s.1.is_empty()));
}
#[test]
fn examples_are_added_moved_and_kept_apart() {
    let d = std::env::temp_dir().join(format!("vs-examples-{}", std::process::id()));
    let m = Mat::from_slice(4, 4, 3, &[9; 48]);
    let a = side::add_example(&d, "chip", &m, true).unwrap();
    let b = side::add_example(&d, "chip", &m, true).unwrap();
    assert_ne!(a, b);
    let c = side::relabel(&b, false).unwrap();
    assert_eq!(side::examples(&d, "chip"), [(a, true), (c, false)]);
    std::fs::remove_dir_all(&d).unwrap();
}
