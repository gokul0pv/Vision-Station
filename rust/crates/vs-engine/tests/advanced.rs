//! Jobs with a network of their own, against the Python app's own answers
//! (tools/record_advanced.py): whole inspections, which checks can be
//! learned, and the random numbers training draws.
//!
//! Decided before the first run: everything is equal as recorded, drawn
//! places within `NEAR`; the reason a broken network cannot be opened is
//! worded by the runtime and only has to be there.
//!
//! Needs models/ and runtime/ in the workspace (tools/get_models.py).
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use vs_cv::np::Rng;
use vs_cv::{ops, Mat};
use vs_engine::{advanced, imio, Frames, Options, Project};

mod common;
use common::differ;

fn draws(c: &Value) -> Option<String> {
    let mut g = Rng::new(c["seed"].as_u64().unwrap() as u32);
    c["steps"].as_array().unwrap().iter().enumerate().find_map(|(i, s)| {
        let n = s[1].as_u64().unwrap() as usize;
        let got = match s[0].as_str().unwrap() {
            "shuffle" => {
                let mut v: Vec<usize> = (0..n).collect();
                g.shuffle(&mut v);
                json!(v)
            }
            "integers" => json!([g.below(n), g.below(n)]),
            "random" => json!([g.random()]),
            "uniform" => json!([g.uniform(-0.5, 2.0)]),
            _ => json!([g.normal(1.0, 3.0)]),
        };
        differ(&format!("seed {} step {i} {}", c["seed"], s[0]), &s[2], &got, false)
    })
}
fn learned(c: &Value) -> Option<String> {
    let map = |s: advanced::Skipped| Value::Object(s.into_iter().map(|(k, v)| (k, v.into())).collect());
    let (items, skip) = advanced::learnable(c["spec"].as_object().unwrap()).unwrap();
    let of: Vec<Value> = items.iter().map(|i| json!([i.tool.id, i.class, i.at])).collect();
    let (zoom, keep, why) = advanced::choose_zoom(items);
    let got = json!({"items": of, "skip": map(skip), "zoom": zoom, "keep": keep.iter().map(|i| &i.tool.id).collect::<Vec<_>>(), "why": map(why)});
    got.as_object().unwrap().iter().find_map(|(k, v)| differ(k, &c[k], v, false))
}

#[test]
fn same_as_python() {
    let dir = std::env::var_os("VS_ADVANCED_CASES").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.check/adv1"), PathBuf::from);
    let dir = std::path::absolute(dir).unwrap();
    // set before any other thread starts
    std::env::set_var("VS_HOME", Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
    let rows: Vec<Value> = std::fs::read_to_string(dir.join("advanced.jsonl")).expect("run tools/check.sh")
        .lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let mut pics: HashMap<String, Mat> = HashMap::new();
    for e in std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "png")) {
        pics.insert(e.file_stem().unwrap().to_string_lossy().into(), imio::imread(&e, ops::IMREAD_COLOR).unwrap());
    }
    let mut bad: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for (n, c) in rows.iter().enumerate() {
        let kind = c["kind"].as_str().unwrap();
        if kind != "inspect" {
            *seen.entry(kind.into()).or_default() += 1;
            if let Some(d) = if kind == "random" { draws(c) } else { learned(c) } {
                bad.entry(kind.into()).or_default().push(format!("line {} {d}", n + 1));
            }
            continue;
        }
        let job = dir.join(c["job"].as_str().unwrap());
        let p = Project::with(&job, c["spec"].as_object().unwrap().clone(), Some(pics["ref"].clone())).unwrap();
        let q = p.inspect(Frames::One(pics[c["picture"].as_str().unwrap()].clone()), Options::default()).unwrap();
        let mut got = q.json;
        let o = got.as_object_mut().unwrap();
        for k in ["id", "timestamp", "total_ms"] {
            o.shift_remove(k);
        }
        let mut want = c["out"].clone();
        o["tools"].as_array_mut().unwrap().iter_mut().for_each(|t| {
            t.as_object_mut().unwrap().remove("ms");
        });
        for v in [&mut want, &mut got] {
            for t in v["tools"].as_array_mut().unwrap() {
                if t["values"].get("ai").is_some_and(|e| e.as_str().unwrap().starts_with("error: ")) {
                    t["values"]["ai"] = "error".into();
                }
            }
        }
        *seen.entry("inspections".into()).or_default() += 1;
        for t in want["tools"].as_array().unwrap() {
            let asked = if t["values"].get("ai_found").is_some() { "confirmed" } else { "not asked" };
            *seen.entry(format!("{} {asked}", t["type"].as_str().unwrap())).or_default() += 1;
        }
        if let Some(d) = differ("", &want, &got, false) {
            bad.entry("inspect".into()).or_default().push(format!("line {} {} on {} {d}", n + 1, c["job"], c["picture"]));
        }
    }
    for (k, v) in &bad {
        println!("== {k}: {}", v.len());
        v.iter().take(6).for_each(|d| println!("   {d}"));
    }
    println!("{seen:?}");
    println!("{} answers, {} differ", rows.len(), bad.values().map(Vec::len).sum::<usize>());
    assert!(bad.is_empty());
}
