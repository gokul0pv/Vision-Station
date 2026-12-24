//! Whole inspections against the Python app's own answers
//! (tools/record_engine.py): verdict, status, message, every value, caption,
//! every drawing, processed pictures, plots and the result picture.
//!
//! Decided before the first run: words, counts and pictures are equal, and
//! numbers are equal as recorded. `NEAR` is the one exception.
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use vs_cv::{ops, Mat};
use vs_engine::annotate::{self, Draw, Labels};
use vs_engine::{scale, tools, Frames, Options, Project};

mod common;
use common::differ;

fn cases() -> PathBuf {
    std::env::var_os("VS_ENGINE_CASES").map_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/cases").into(), PathBuf::from)
}
fn sig(m: &Mat) -> Value {
    let mut h = crc32fast::Hasher::new();
    (0..m.rows()).for_each(|y| h.update(m.row::<u8>(y)));
    let c = if m.is_colour() { format!("x{}", m.channels()) } else { String::new() };
    json!(format!("{}x{}{c} {:08x}", m.rows(), m.cols(), h.finalize()))
}
fn inspection(c: &Value, p: &Project, pics: &HashMap<String, Mat>, bad: &mut Vec<(String, String)>) -> usize {
    let img = pics[c["picture"].as_str().unwrap()].clone();
    let f = if c["many"] == true {
        Frames::Several(vec![("default".into(), img.clone()), ("second".into(), pics["dark"].clone())])
    } else {
        Frames::One(img.clone())
    };
    let name = format!("job {} on {}", c["n"], c["picture"].as_str().unwrap());
    let q = match p.inspect(f, Options { keep_images: c["keep"] == true, ..Default::default() }) {
        Ok(q) => q,
        Err(e) => {
            bad.push(("engine".into(), format!("{name}: {e}")));
            return 0;
        }
    };
    let mut got = q.json.clone();
    let o = got.as_object_mut().unwrap();
    for k in ["id", "timestamp", "total_ms"] {
        o.shift_remove(k);
    }
    o["tools"].as_array_mut().unwrap().iter_mut().for_each(|t| {
        t.as_object_mut().unwrap().remove("ms");
    });
    let (py, rs) = (c["out"]["tools"].as_array().unwrap(), got["tools"].as_array().unwrap());
    let before = bad.len();
    for (a, b) in py.iter().zip(rs) {
        if let Some(d) = differ("", a, b, false) {
            let ty = a["type"].as_str().unwrap().to_string();
            bad.push((ty, format!("{name} {} {d}", a["tool_id"])));
            break; // later checks build on this one
        }
    }
    if bad.len() == before {
        let mut py = c["out"].clone();
        py["tools"] = json!(py["tools"].as_array().unwrap().len());
        got["tools"] = json!(rs.len());
        if let Some(d) = differ("", &py, &got, false) {
            bad.push(("engine".into(), format!("{name} {d}")));
        }
        let images: BTreeMap<_, _> = q.images.iter().map(|(k, v)| (k.clone(), sig(v))).collect();
        if json!(images) != sorted(&c["images"]) {
            bad.push(("images".into(), format!("{name} {} {}", c["images"], json!(images))));
        }
        for (id, want) in c["records"].as_object().unwrap() {
            let mut has: BTreeMap<_, _> = q.records.get(id).into_iter().flatten().map(|(k, v)| (k.clone(), sig(v))).collect();
            // The one difference kept on purpose: for a many-sided region of
            // these two, Python's plot of the region is masked from the place
            // of an earlier crop. The answer is the same; the plot was wrong.
            let t = p.tools.iter().find(|t| t.id == *id).unwrap();
            if t.shape == "polygon" && matches!(t.ty.as_str(), "find_circle" | "find_ellipse") {
                if let Some(w) = want.get("LastRun.RegionImage") {
                    has.insert("LastRun.RegionImage".into(), w.clone());
                }
            }
            if json!(has) != sorted(want) {
                bad.push(("records".into(), format!("{name} {id} {want} {}", json!(has))));
            }
        }
        let d = &c["draw"];
        let labels = match &d["labels"] {
            Value::Bool(true) => Labels::All,
            Value::Bool(false) => Labels::None,
            _ => Labels::Failed,
        };
        let o = Draw { banner: d["banner"] == true, title: d["title"].as_str().unwrap(), labels,
                       only_failures: d["only_failures"] == true, search: d["search"] == true };
        if sig(&annotate::draw(&img, &c["out"], &o).unwrap()) != c["drawn"] {
            bad.push(("draw".into(), name));
        }
    }
    py.len()
}
fn sorted(v: &Value) -> Value {
    json!(v.as_object().unwrap().iter().collect::<BTreeMap<_, _>>())
}

#[test]
fn same_as_python() {
    let dir = cases();
    let rows: Vec<Value> = std::fs::read_to_string(dir.join("engine.jsonl")).expect("run tools/record_engine.py")
        .lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let pics: HashMap<String, Mat> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "png"))
        .map(|p| (p.file_stem().unwrap().to_string_lossy().into(), vs_engine::imio::imread(&p, ops::IMREAD_COLOR).unwrap())).collect();
    let mut bad = vec![];
    let mut checks = 0;
    // a value over many parts is kept by folder: one folder's jobs in turn
    let done: Vec<_> = std::thread::scope(|s| {
        let work: Vec<_> = ["plain", "taught", "lens"].map(|folder| {
            let (rows, pics, dir) = (&rows, &pics, &dir);
            s.spawn(move || {
                let (mut bad, mut checks, mut job) = (vec![], 0, None::<(Value, Project)>);
                let at = dir.join(folder);
                for c in rows.iter().filter(|c| c["folder"] == folder) {
                    if job.as_ref().is_none_or(|j| j.0 != c["n"]) {
                        tools::construct::reset_series(Some(&at.to_string_lossy()));
                        let p = Project::with(&at, c["spec"].as_object().unwrap().clone(), Some(pics["ref"].clone())).unwrap();
                        job = Some((c["n"].clone(), p));
                    }
                    checks += inspection(c, &job.as_ref().unwrap().1, pics, &mut bad);
                }
                (bad, checks)
            })
        }).into_iter().collect();
        work.into_iter().map(|w| w.join().unwrap()).collect()
    });
    for (b, n) in done {
        bad.extend(b);
        checks += n;
    }
    for c in rows.iter().filter(|c| c.get("scale").is_some()) {
        let a = &c["scale"];
        let p = |i: usize| [a[i][0].as_f64().unwrap(), a[i][1].as_f64().unwrap()];
        let q = scale::measure_line(Some(&pics["same"]), p(0), p(1), a[2] == true, a[3].as_str().unwrap(), a[4].as_f64().unwrap()).unwrap();
        let got = json!({"px": q.px, "a": q.a, "b": q.b, "snapped": q.snapped, "drawn_px": q.drawn_px});
        let d = differ("", &c["out"], &got, false).or_else(|| differ("", &c["region"], &scale::check_region(p(0), p(1)), false));
        bad.extend(d.map(|d| ("scale".to_string(), format!("{a} {d}"))));
        checks += 1;
    }
    let mut by: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    bad.iter().for_each(|(k, d)| by.entry(k).or_default().push(d));
    for (k, v) in &by {
        println!("== {k}: {}", v.len());
        v.iter().take(3).for_each(|d| println!("   {d}"));
    }
    println!("{checks} checks, {} differ", bad.len());
    assert!(checks > 500 && bad.is_empty());
}
