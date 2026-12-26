//! What the Python app's storage did (tools/record_store.py), done again here.
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use vs_core::pyjson;
use vs_store::{dedupe, job::Job, picture_index as pi, result_images as ri, results::*};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("vs-store-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        Temp(p.canonicalize().unwrap())
    }
    fn file(&self, rel: &str, data: &[u8], mtime: u64) {
        let p = self.0.join(rel);
        if p.is_dir() || std::fs::create_dir_all(p.parent().unwrap()).is_err() {
            return;
        }
        let Ok(()) = std::fs::write(&p, data) else { return };
        let f = std::fs::File::options().write(true).open(&p).unwrap();
        f.set_modified(UNIX_EPOCH + Duration::from_secs(mtime)).unwrap();
    }
    fn rel(&self, p: &Path) -> String {
        p.strip_prefix(&self.0).unwrap().to_string_lossy().into_owned()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn st(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}

#[cfg(unix)]
fn tree(t: &Temp, dir: &Path, out: &mut std::collections::BTreeMap<u64, Vec<String>>) {
    use std::os::unix::fs::MetadataExt;
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        if e.path().is_dir() {
            tree(t, &e.path(), out);
        } else {
            out.entry(e.metadata().unwrap().ino()).or_default().push(t.rel(&e.path()));
        }
    }
}

fn reads(s: &ResultStore, t: &Temp, now: f64) -> Value {
    let mut o = json!({});
    for (k, h) in [("None", None), ("0", Some(0.0)), ("5.5", Some(5.5)), ("30", Some(30.0))] {
        let p = t.0.join("o.csv");
        let n = s.export_csv(&p, now, h).unwrap();
        let csv = std::fs::read_to_string(&p).unwrap();
        let mut lines: Vec<_> = csv.split("\r\n").collect();
        lines.sort_unstable();
        let pareto: Vec<_> = s.pareto(now, h, 12).unwrap().iter()
            .map(|p| json!([p["count"], p["pct_of_rejects"]])).collect();
        o[k] = json!([s.recent(7, now, h).unwrap(), s.summary(now, h).unwrap(), pareto, n, lines]);
    }
    let c = rusqlite::Connection::open(t.0.join("results/results.db")).unwrap();
    let mut q = c.prepare("SELECT values_json FROM tool_results ORDER BY id").unwrap();
    o["values"] = json!(q.query_map([], |r| r.get::<_, String>(0)).unwrap().map(|r| r.unwrap()).collect::<Vec<_>>());
    o["hourly"] = json!(s.hourly_yield(now, 12.0).unwrap());
    o["failed"] = json!([1, 2, 5].map(|i| s.failed_tools_for(i).unwrap()));
    o
}

fn answer(f: &str, a: &[Value]) -> Value {
    match f {
        "dumps" => json!(pyjson::dumps(&a[0], a[1].as_u64().map(|n| n as usize))),
        "round" => json!(pyjson::round(a[0].as_f64().unwrap(), a[1].as_u64().unwrap() as usize)),
        "safe" => json!(ri::safe(st(&a[0]))),
        "kinds" => json!(ri::kinds(a[0].as_object().unwrap(), st(&a[1]))),
        "wanted" => json!(ri::wanted(a[0].as_object().unwrap(), st(&a[1]))),
        "paths_for" => json!(ri::paths_for(a[0].as_object().unwrap(), st(&a[1]), st(&a[2]), a[3].as_f64().unwrap())),
        "picture" => {
            let p = pi::Picture::new(st(&a[0]), st(&a[1]), a[2].as_f64().unwrap());
            json!([p.day, p.code, p.job, p.verdict, p.time, p.original, p.key])
        }
        "index" => {
            let t = Temp::new();
            for x in a[0].as_array().unwrap() {
                t.file(st(&x[0]), b"", x[1].as_u64().unwrap());
            }
            let ix = pi::PictureIndex::default();
            let root = t.0.to_string_lossy().into_owned();
            ix.set_roots(&[&root, &(root.clone() + "/"), ""]);
            ix.scan();
            json!(a[1].as_array().unwrap().iter().map(|q| {
                let q = &q[0];
                let (got, n) = ix.search(st(&q[0]), q[1].as_u64().unwrap() as usize, q[2].as_str(), q[3] == json!(true));
                json!([q, got.iter().map(|p| t.rel(Path::new(&p.path))).collect::<Vec<_>>(), n])
            }).collect::<Vec<_>>())
        }
        #[cfg(unix)]
        "dedupe" => {
            let t = Temp::new();
            for x in a[0].as_array().unwrap() {
                let data = st(&x[2]).repeat(x[1].as_u64().unwrap() as usize);
                t.file(st(&x[0]), data.as_bytes(), x[3].as_u64().unwrap());
            }
            let got = dedupe::link_duplicates(&t.0, None);
            let mut by = std::collections::BTreeMap::new();
            tree(&t, &t.0, &mut by);
            let mut names: Vec<_> = by.into_values().map(|mut v| { v.sort(); v }).collect();
            names.sort();
            json!([got, names])
        }
        "job" => {
            let t = Temp::new();
            let names = |d: PathBuf| {
                let mut v: Vec<_> = std::fs::read_dir(d).into_iter().flatten().flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned()).collect();
                v.sort();
                v
            };
            let mut j = Job::create(&t.0.join("board"), "Board é").unwrap();
            json!(a[0].as_array().unwrap().iter().map(|o| {
                let (side, name) = (st(&o[1]), st(&o[2]));
                match st(&o[0]) {
                    "add" => {
                        let id = j.unique_side_id(name);
                        assert_eq!(id, side, "id for {name:?}");
                        j.add_side(&id, name, &json!([])).unwrap();
                    }
                    "rename" => j.rename_side(side, name).unwrap(),
                    "remove" => assert!(j.remove_side(side, 1766400000.5, Duration::ZERO).unwrap()),
                    // no folder can be moved into removed/, as when another program holds one
                    "busy" => {
                        let to = j.folder.join("removed");
                        std::fs::create_dir_all(&to).unwrap();
                        mode(&to, 0o555);
                        // Windows knows no such mode, but moves no folder with an open file in it
                        let _held = cfg!(windows).then(|| std::fs::File::open(j.side_folder(side).join("project.json")));
                        let was = j.side_folder(side).is_dir();
                        assert_eq!(j.remove_side(side, 1766400000.5, Duration::ZERO).unwrap(), !was);
                        if to.exists() {
                            mode(&to, 0o755);
                        }
                    }
                    "tidy" => {
                        Job::move_leftovers(&j.folder, 1766400000.5).unwrap();
                        j = Job::load(&j.folder).unwrap();
                    }
                    _ => {
                        let items: Vec<_> = o[2].as_array().unwrap().iter().map(|i| st(i).to_string()).collect();
                        j.set_posted(&items).unwrap();
                    }
                }
                let text = std::fs::read_to_string(j.folder.join("job.json")).unwrap();
                json!([text, names(j.folder.join("sides")), names(j.folder.join("removed"))])
            }).collect::<Vec<_>>())
        }
        "results" => {
            let (t, now) = (Temp::new(), a[2].as_f64().unwrap());
            let s = ResultStore::open(&t.0, "job/side", Archive::None, 2000, 4096).unwrap();
            for r in a[0].as_array().unwrap() {
                s.log(r[0].clone(), None, st(&r[1]), r[2].as_str());
            }
            for g in a[1].as_array().unwrap() {
                s.remove_run(st(g));
            }
            s.flush(Duration::from_secs(20));
            let first = reads(&s, &t, now);
            let n = s.purge_older_than(now, 1.0).unwrap();
            json!([first, n, reads(&s, &t, now)])
        }
        other => panic!("no port for {other}"),
    }
}

fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w))),
        _ => a == b,
    }
}
fn first_difference(at: String, a: &Value, b: &Value) -> Option<String> {
    if same(a, b) {
        return None;
    }
    let deeper = match (a, b) {
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => x.iter().zip(y).enumerate()
            .find_map(|(i, (p, q))| first_difference(format!("{at}[{i}]"), p, q)),
        (Value::Object(x), Value::Object(y)) => x.iter()
            .find_map(|(k, v)| first_difference(format!("{at}.{k}"), v, y.get(k).unwrap_or(&Value::Null))),
        _ => None,
    };
    let cut = |v: &Value| v.to_string().chars().take(300).collect::<String>();
    Some(deeper.unwrap_or_else(|| format!("{at}\n    python {}\n    rust   {}", cut(a), cut(b))))
}

#[test]
fn rust_stores_as_python_did() {
    let file = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/cases/store.jsonl")).unwrap();
    let (mut n, mut bad) = (0, std::collections::BTreeMap::<String, (usize, String)>::new());
    for line in file.lines() {
        let c: Value = serde_json::from_str(line).unwrap();
        let f = st(&c["fn"]);
        let mut args = c["args"].as_array().unwrap().clone();
        if f == "index" {
            args.push(c["ok"].clone()); // the queries are recorded with their answers
        }
        n += 1;
        if let Some(d) = first_difference(String::new(), &c["ok"], &answer(f, &args)) {
            let a: String = c["args"].to_string().chars().take(300).collect();
            bad.entry(f.into()).or_insert((0, format!("args {a}\n  at {d}"))).0 += 1;
        }
    }
    for (f, (k, first)) in &bad {
        println!("{f}: {k} differ, first: {first}");
    }
    println!("{n} cases, {} differ", bad.values().map(|b| b.0).sum::<usize>());
    assert!(n > 5_000 && bad.is_empty());
}

#[cfg(unix)]
fn mode(p: &Path, m: u32) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
}
#[cfg(not(unix))]
fn mode(_: &Path, _: u32) {}

#[test]
fn a_stalled_disk_drops_the_oldest_run_and_says_so() {
    let t = Temp::new();
    let s = ResultStore::open(&t.0, "j", Archive::All, 2, 2).unwrap();
    let run = |i: usize| json!({"id": format!("r{i}"), "verdict": "PASS", "timestamp": 1.7e9 + i as f64});
    let slow: SavePicture = Box::new(|p| { std::thread::sleep(Duration::from_millis(300)); std::fs::write(p, b"x").is_ok() });
    let t0 = SystemTime::now();
    s.log(run(0), Some(slow), "", None);
    std::thread::sleep(Duration::from_millis(100));
    for i in 1..6 {
        s.log(run(i), None, "", None);
    }
    assert!(t0.elapsed().unwrap() < Duration::from_millis(280), "log() waited for the disk");
    s.flush(Duration::from_secs(5));
    assert_eq!((s.stats()["written"].clone(), s.stats()["dropped"].clone()), (json!(3), json!(3)));
    assert!(s.problem().contains("3 runs not recorded"));
}

#[cfg(unix)]
#[test]
fn a_job_that_cannot_be_written_stays_as_it_was() {
    let t = Temp::new();
    let mut j = Job::create(&t.0.join("board"), "Board").unwrap();
    j.add_side("top", "Top", &json!([])).unwrap();
    j.set_posted(&["board/top/a.score".into()]).unwrap();
    std::fs::create_dir(j.folder.join("removed")).unwrap();
    let before = std::fs::read(j.folder.join("job.json")).unwrap();
    mode(&t.0.join("board"), 0o555);
    let (renamed, removed) = (j.rename_side("top", "Other"), j.remove_side("top", 1.0, Duration::ZERO));
    mode(&t.0.join("board"), 0o755);
    assert!(renamed.is_err() && removed.is_err());
    assert_eq!(j.sides(), [("top".to_string(), "Top".to_string())]);
    assert_eq!(std::fs::read(j.folder.join("job.json")).unwrap(), before);
    assert!(j.side_folder("top").join("project.json").exists(), "its folder was not put back");
}
