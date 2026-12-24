//! The checks that run a network, against the Python app's own answers
//! (tools/record_models.py): text, codes, detector, classifier, anomaly map,
//! trained surface, and training itself.
//!
//! Decided before the first run: everything is equal as recorded, drawn
//! places within `NEAR`. Two exceptions. Codes: this app reads with other
//! decoders, so what is read must be the same, not the picture it was read
//! from; a code really printed there that Python did not read may be read, and
//! of several any may be named first.
//! Patterns: the reason one is not valid is worded by another library.
//!
//! Needs models/ and runtime/ in the workspace (tools/get_models.py).
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use vs_cv::{ops, Mat};
use vs_engine::tools::learned;
use vs_engine::{Ctx, Frames, Options, Project, Tool};

mod common;
use common::differ;

fn cases() -> PathBuf {
    std::env::var_os("VS_MODEL_CASES").map_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/model_cases").into(), PathBuf::from)
}
fn not_valid(s: &str) -> bool {
    s.contains("the expected pattern is not valid")
}
fn codes_differ(py: &Value, rs: &Value, printed: &[Value]) -> Option<String> {
    let read = |v: &Value| {
        let mut d: Vec<String> = v["values"]["codes"].as_array().into_iter().flatten().map(|c| c["data"].as_str().unwrap().into()).collect();
        d.sort();
        d
    };
    let (a, b) = (read(py), read(rs));
    if a.iter().all(|d| b.contains(d)) && b.len() > a.len() {
        // more was read than Python read: all of it must really be there
        return b.iter().find(|d| !printed.contains(&json!(d))).map(|d| format!("read {d:?}, which is not there"));
    }
    if a != b {
        return Some(format!("python read {a:?} rust {b:?}"));
    }
    let (mut x, mut y) = (py.clone(), rs.clone());
    for v in [&mut x, &mut y] {
        let v = v["values"].as_object_mut().unwrap();
        v.shift_remove("read_from");
        v.shift_remove("codes");
    }
    if a.len() > 1 {
        // which of several is named first is the decoder's own order
        return if x["status"] == y["status"] { None } else { Some(format!("python {} rust {}", x["status"], y["status"])) };
    }
    differ("", &x, &y, false)
}

#[test]
fn same_as_python() {
    let dir = std::path::absolute(cases()).unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    // set before any other thread starts
    std::env::set_var("VS_HOME", &root);
    std::env::set_var("VS_BACKBONE", dir.join("job/models/backbone.onnx"));
    assert!(vs_engine::reader::available(), "no networks in models/: run tools/get_models.py");
    let rows: Vec<Value> = std::fs::read_to_string(dir.join("models.jsonl")).expect("run tools/record_models.py")
        .lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let mut pics: HashMap<String, Mat> = HashMap::new();
    for e in std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "png")) {
        pics.insert(e.file_stem().unwrap().to_string_lossy().into(), vs_engine::imio::imread(&e, ops::IMREAD_COLOR).unwrap());
    }
    let ours = std::env::temp_dir().join(format!("vs-models-{}", std::process::id()));
    std::fs::create_dir_all(&ours).unwrap();
    let mut bad: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut retrained: HashMap<String, PathBuf> = HashMap::new();
    let at = dir.to_string_lossy().replace('\\', "/");
    for (n, c) in rows.iter().enumerate() {
        if c["kind"] == "train" {
            let t = Tool::new(&c["tool"]).unwrap();
            let samples: Vec<(Mat, bool)> = c["samples"].as_array().unwrap().iter()
                .map(|s| (pics[s[0].as_str().unwrap()].clone(), s[1] == "ok")).collect();
            let out = ours.join(format!("{}.npz", t.id));
            let got = learned::train(&t, &samples, &|_| Ok(Ctx::default()), &out).unwrap();
            if let Some(d) = differ("", &c["report"], &got, false) {
                bad.entry("training".into()).or_default().push(format!("{} {d}", c["tool"]));
            }
            retrained.insert(t.id.clone(), out);
            *seen.entry("training".into()).or_default() += 1;
            continue;
        }
        // a model trained here must judge as the one Python trained
        let twice = if c["kind"] == "surface" { 2 } else { 1 };
        for pass in 0..twice {
            let mut tools = c["tools"].clone();
            if pass == 1 {
                tools[0]["params"]["model"] = retrained[tools[0]["id"].as_str().unwrap()].to_string_lossy().into();
            }
            let spec = json!({"name": "job", "tools": tools});
            let p = Project::with(&dir.join("job"), spec.as_object().unwrap().clone(), None).unwrap();
            let o = Options { barcode: c["barcode"].as_str(), code_rule: c["rule"].as_object(), ..Default::default() };
            let q = p.inspect(Frames::One(pics[c["picture"].as_str().unwrap()].clone()), o).unwrap();
            let mut got: Value = serde_json::from_str(&q.json.to_string().replace(&at, "<OUT>")).unwrap();
            let o = got.as_object_mut().unwrap();
            for k in ["id", "timestamp", "total_ms"] {
                o.shift_remove(k);
            }
            o["tools"].as_array_mut().unwrap().iter_mut().for_each(|t| {
                t.as_object_mut().unwrap().remove("ms");
            });
            let mut same = true;
            for (a, b) in c["out"]["tools"].as_array().unwrap().iter().zip(got["tools"].as_array().unwrap()) {
                let ty = a["type"].as_str().unwrap();
                let key = format!("{ty}{} {}", if pass == 1 { " (trained here)" } else { "" }, a["status"].as_str().unwrap());
                *seen.entry(key).or_default() += 1;
                let (pm, rm) = (a["message"].as_str().unwrap(), b["message"].as_str().unwrap());
                // a broken pattern is only noticed once a code was read
                let none = a["values"]["count"] == 0;
                let d = if not_valid(rm) && (not_valid(pm) || (ty == "code_read" && none)) { None } else if ty == "code_read" {
                    codes_differ(a, b, c["printed"].as_array().unwrap())
                } else {
                    differ("", a, b, false)
                };
                same &= d.is_none();
                if let Some(d) = d {
                    bad.entry(format!("{ty}{}", if pass == 1 { " (trained here)" } else { "" })).or_default()
                        .push(format!("line {} {} {} {d}", n + 1, c["picture"], a["tool_id"]));
                    break;
                }
            }
            if same && c["kind"] != "code" {
                let (mut a, mut b) = (c["out"].clone(), got.clone());
                a["tools"] = json!(a["tools"].as_array().unwrap().len());
                b["tools"] = json!(b["tools"].as_array().unwrap().len());
                if let Some(d) = differ("", &a, &b, false) {
                    bad.entry("engine".into()).or_default().push(format!("line {} {d}", n + 1));
                }
            }
        }
    }
    std::fs::remove_dir_all(&ours).unwrap();
    for (k, v) in &bad {
        println!("== {k}: {}", v.len());
        v.iter().take(4).for_each(|d| println!("   {d}"));
    }
    println!("{seen:?}");
    println!("{} checks, {} differ", seen.values().sum::<usize>(), bad.values().map(Vec::len).sum::<usize>());
    assert!(bad.is_empty());
}
