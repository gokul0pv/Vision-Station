//! Find parts and the parts library against the Python app's own answers
//! (tools/record_parts.py): whole searches with four networks, and the pieces.
//!
//! Decided before the first run: everything is equal as recorded, but the
//! angle of a picture's edges, which numpy works out with its own sine and
//! cosine: that is within 0.001 degrees.
//! Each set has a program folder and networks of its own, so a process.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use vs_cv::{ops, Mat};
use vs_engine::part_finder::{checks, clean, find, print, turned, Ask, Part, Search};
use vs_engine::part_library::Library;
use vs_engine::imio;

mod common;
use common::differ;

const SETS: [&str; 5] = ["looks", "colours", "turned", "trained", "pieces"];

fn dir() -> PathBuf {
    let d = std::env::var_os("VS_PARTS_CASES").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.check/parts"), PathBuf::from);
    std::path::absolute(d).unwrap()
}
fn here() -> PathBuf {
    dir().join(std::env::var("VS_PARTS_SET").unwrap())
}
fn pic(name: &Value) -> Mat {
    imio::imread(&here().join(format!("{}.png", name.as_str().unwrap())), ops::IMREAD_UNCHANGED).unwrap()
}
fn list(v: &Value) -> &[Value] {
    v.as_array().unwrap()
}
fn num(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
fn four<T>(v: &Value, f: impl Fn(f64) -> T) -> [T; 4] {
    std::array::from_fn(|i| f(num(&v[i])))
}
fn area(v: &Value) -> Option<[f64; 4]> {
    (!v.is_null()).then(|| four(v, |v| v))
}
fn boxes(v: &Value) -> Vec<[f32; 4]> {
    list(v).iter().map(|b| four(b, |v| v as f32)).collect()
}
fn floats(v: &Value) -> Vec<f32> {
    list(v).iter().map(|v| num(v) as f32).collect()
}
fn part(v: &Value) -> Part {
    let word = |k: &str| v.get(k).and_then(Value::as_str).map(String::from);
    Part { rect: four(&v["box"], |v| v as i64), score: num(&v["score"]), kind: v["type"].as_u64().map(|t| t as usize), angle: num(&v["angle"]), text: word("text"),
           lines: v.get("text_lines").map_or(vec![], parts), ..Default::default() }
}
fn parts(v: &Value) -> Vec<Part> {
    list(v).iter().map(part).collect()
}
fn said(p: &[Part]) -> Value {
    p.iter().map(Part::json).collect()
}
fn names<T>(v: &Value, f: impl Fn(&Value) -> T) -> BTreeMap<usize, T> {
    v.as_object().unwrap().iter().map(|(k, v)| (k.parse().unwrap(), f(v))).collect()
}
fn word(v: &Value) -> String {
    v.as_str().unwrap().into()
}

fn search(c: &Value) -> Option<String> {
    let img = pic(&c["picture"]);
    let lib = Library::at(&here().join("library"));
    let mut before = None;
    for (s, want) in list(&c["steps"]).iter().zip(list(&c["out"])) {
        let told: Mutex<Vec<[usize; 2]>> = Mutex::default();
        let progress = |i: usize, n: usize| told.lock().unwrap().push([i, n]);
        let ask = Ask { area: area(&c["area"]), angle: num(&c["angle"]), sensitivity: num(s), any_angle: c["any"] == true, library: (c["library"] == true).then_some(&lib), progress: &progress, ..Default::default() };
        let r: Search = find(&img, ask, before.take()).unwrap();
        let told = told.lock().unwrap();
        let names: serde_json::Map<String, Value> = r.names.iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
        let got = json!({"parts": said(&r.parts), "types": r.types, "names": names, "extra": r.more, "told": [told.len(), told.last()], "known": r.candidates.knows(&r.parts)});
        if let Some(d) = differ(&format!("at {s}"), want, &got, false) {
            return Some(d);
        }
        before = Some(r.candidates);
    }
    None
}
fn board(c: &Value) -> Option<String> {
    let (img, b) = (pic(&c["picture"]), boxes(&c["boxes"]));
    let on = clean::Board::of(&img, &b).unwrap();
    let cuts: Vec<Mat> = b.iter().map(|b| { let [x1, y1, x2, y2] = b.map(|v| v as i64); img.slice(y1, y2, x1, x2) }).collect();
    let sizes: Vec<_> = b.iter().map(|b| (b[2] - b[0], b[3] - b[1])).collect();
    let each = |f: &dyn Fn(&[f32; 4]) -> f64| json!(b.iter().map(f).collect::<Vec<_>>());
    differ("part", &c["part"], &each(&|b| on.part_share(b)), false).or_else(|| differ("board", &c["board"], &each(&|b| on.board_share(b)), false))
        .or_else(|| differ("types", &c["types"], &json!(clean::group(&cuts, &sizes).unwrap()), false))
}
fn similar(c: &Value) -> Option<String> {
    let k = &c["look"];
    let [x, y, w, h] = std::array::from_fn(|i| k[i + 1].as_i64().unwrap());
    let look = pic(&k[0]).slice(y, y + h, x, x + w);
    let angles: Vec<i64> = list(&c["angles"]).iter().map(|v| v.as_i64().unwrap()).collect();
    // Python puts the angles in order itself
    let mut turns: Vec<i64> = angles.iter().map(|a| a.rem_euclid(360)).collect();
    turns.sort_unstable();
    let look = turned::Look { picture: &look, least: num(&c["least"]), angles: &turns, stop: &|| false };
    let got = turned::find_similar(&pic(&c["picture"]), &look, area(&c["area"]), num(&c["angle"]), c["most"].as_u64().unwrap() as usize).unwrap();
    differ("", &c["out"], &said(&got), false)
}
fn learn(c: &Value) -> Option<String> {
    static N: AtomicU64 = AtomicU64::new(0);
    let folder = std::env::temp_dir().join(format!("vs-library-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let lib = Library::at(&folder);
    let kept = |lib: &Library| -> Value { lib.entries().iter().map(|e| json!({"name": e["name"], "w": e["w"], "h": e["h"]})).collect() };
    let mut bad = None;
    for s in list(&c["steps"]) {
        let n = lib.learn(&pic(&s["picture"]), &parts(&s["parts"]), &names(&s["names"], word)).unwrap();
        bad = bad.or_else(|| differ("added", &s["added"], &json!(n), false)).or_else(|| differ("kept", &s["entries"], &kept(&lib), false));
        for (e, f) in lib.entries().iter().zip(list(&s["pictures"])) {
            let read = |p: PathBuf| { let m = imio::imread(&p, ops::IMREAD_UNCHANGED).unwrap(); (m.rows(), m.cols(), m.to_vec::<u8>()) };
            if read(here().join(f.as_str().unwrap())) != read(folder.join(e["file"].as_str().unwrap())) {
                bad = bad.or_else(|| Some(format!("{f}: another picture")));
            }
        }
    }
    let gone = lib.entries()[c["gone"].as_u64().unwrap() as usize]["id"].as_str().unwrap().to_string();
    lib.forget(&gone).unwrap();
    bad = bad.or_else(|| differ("left", &c["left"], &kept(&lib), false));
    std::fs::remove_dir_all(&folder).unwrap();
    bad
}
fn printed(c: &Value) -> Option<String> {
    let img = pic(&c["picture"]);
    let quiet: (&(dyn Fn(usize, usize) + Sync), &(dyn Fn() -> bool + Sync)) = (&|_, _| (), &|| false);
    let lines = print::find(&img, area(&c["area"]), quiet.0).unwrap();
    let mut on = parts(&c["parts"]);
    let read = print::on_parts(&img, &on, quiet.0, quiet.1).unwrap();
    print::attach(&mut on, lines.iter().chain(&read).cloned().collect()).unwrap();
    let each: Value = list(&c["boxes"]).iter().map(|b| { let (t, s) = print::in_box(&img, four(&b[0], |v| v), num(&b[1])).unwrap(); json!([t, s]) }).collect();
    differ("lines", &c["lines"], &said(&lines), false).or_else(|| differ("on parts", &c["read"], &said(&read), false))
        .or_else(|| differ("attached", &c["attached"], &said(&on), false)).or_else(|| differ("in a box", &c["said"], &each, false))
}
fn made(c: &Value) -> Option<String> {
    let img = pic(&c["picture"]);
    let used: Vec<String> = list(&c["used"]).iter().map(word).collect();
    let size = c["size"].as_array().map(|s| (s[0].as_i64().unwrap(), s[1].as_i64().unwrap()));
    let new = checks::all(&parts(&c["parts"]), &names(&c["names"], word), &used, size, &names(&c["least"], num), c["seated"] == true, num(&c["sure"]), (c["good"] == true).then_some(&img)).unwrap();
    let items: Vec<checks::Print> = list(&c["items"]).iter().map(|i| checks::Print { rect: four(&i["box"], |v| v as i64), text: word(&i["text"]), angle: num(&i["angle"]), name: word(&i["name"]) }).collect();
    let text = checks::text(&items, c["kind_"] == "ocv", &used, size, "text", c["low"].as_f64());
    differ("all", &c["out"], &json!(new), false).or_else(|| differ("text", &c["text"], &json!(text), false))
}
fn compare(c: &Value) -> Option<String> {
    match c["kind"].as_str().unwrap() {
        "search" => search(c),
        "board" => board(c),
        "keep" => differ("", &c["out"], &json!(clean::keep_parts(&boxes(&c["boxes"]), &floats(&c["scores"]), &boxes(&c["others"]), &floats(&c["other_scores"]))), false),
        "names" => differ("", &c["out"], &json!((0..800).map(clean::type_name).collect::<Vec<_>>()), false),
        "edge" => {
            let [x, y, w, h] = four(&c["box"], |v| v as i64);
            let (a, agree) = turned::edge_angle(&pic(&c["picture"]).slice(y, y + h, x, x + w)).unwrap();
            differ("", &c["out"], &json!([a, agree]), true)
        }
        "similar" => similar(c),
        "learn" => learn(c),
        "copies" => {
            let got = Library::at(&here().join("library")).more(&pic(&c["picture"]), &parts(&c["parts"]), area(&c["area"]), 0.0, &|| false, c["library"] == true, false).unwrap();
            differ("", &c["out"], &said(&got), false)
        }
        "print" => printed(c),
        "checks" => made(c),
        k => panic!("{k}: no comparison for this kind"),
    }
}

/// One set, in a process of its own.
fn one_set() {
    let text = std::fs::read_to_string(here().join("parts.jsonl")).expect("run tools/check.sh");
    let cases: Vec<Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let (next, found) = (AtomicUsize::new(0), Mutex::new(vec![None; cases.len()]));
    // a board's own network keeps the whole last picture: whether a search has
    // progress to tell depends on the one before, so these go in Python's order
    let workers = if here().ends_with("trained") { 1 } else { 4 };
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| while let Some(c) = { let i = next.fetch_add(1, Ordering::Relaxed); cases.get(i).map(|c| (i, c)) } {
                let d = std::panic::catch_unwind(|| compare(c.1)).unwrap_or_else(|_| Some("stopped with a panic".into()));
                found.lock().unwrap()[c.0] = Some(d);
            });
        }
    });
    let mut seen: BTreeMap<&str, (usize, Vec<String>)> = BTreeMap::new();
    for (i, (c, d)) in cases.iter().zip(found.into_inner().unwrap()).enumerate() {
        let e = seen.entry(c["kind"].as_str().unwrap()).or_default();
        e.0 += 1;
        e.1.extend(d.expect("every case is compared").map(|d| format!("[{i}] {} {} {} {d}", c["picture"], c["area"], c["angle"])));
    }
    for (k, (n, bad)) in &seen {
        println!("{k}: {n}, {} differ", bad.len());
        bad.iter().take(6).for_each(|d| println!("   {}", d.chars().take(20_000).collect::<String>()));
    }
    assert!(seen.values().all(|s| s.1.is_empty()));
}
#[test]
fn same_as_python() {
    if std::env::var_os("VS_PARTS_SET").is_some() {
        return one_set();
    }
    let runs: Vec<_> = SETS.iter().map(|s| {
        let home = dir().join(s).join("home");
        let model = home.join("models/parts").join(if *s == "trained" { "parts_trained.onnx" } else { "parts_general.onnx" });
        let run = std::process::Command::new(std::env::current_exe().unwrap()).args(["same_as_python", "--exact", "--nocapture"])
            .env("VS_PARTS_SET", s).env("VS_BACKBONE", home.join("backbone.onnx")).env("VS_HOME", &home).env("VS_PART_MODEL", model).env("VS_DEVICE", "CPU")
            .stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap();
        (s, run)
    }).collect();
    let mut good = true;
    for (s, run) in runs {
        let out = run.wait_with_output().unwrap();
        println!("== {s}");
        String::from_utf8_lossy(&out.stdout).lines().filter(|l| l.contains("differ") || l.starts_with("   ")).for_each(|l| println!("{l}"));
        if !out.status.success() {
            String::from_utf8_lossy(&out.stderr).lines().filter(|l| l.contains("panicked")).take(5).for_each(|l| println!("   {l}"));
        }
        good &= out.status.success();
    }
    assert!(good);
}
