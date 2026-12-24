//! Packages, AVIF, result pictures, the pre-run check and drafts against the
//! Python app's own answers (tools/record_package.py). What is written here
//! goes to `VS_PACKAGE_OUT`, where tools/check_package.py reads it with Python.
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use vs_cv::{ops, Mat};
use vs_engine::annotate::{self, Draw, Labels};
use vs_engine::py::Dict;
use vs_engine::{imio, result_writer, Project, PyResult, ResultImageWriter};
use vs_package::preflight::{look, Found, Level, Reader, Row};
use vs_package::runtime::{Source, Taught};
use vs_package::{export_package, import_package, load, package, Application, Export, RunResult};
use vs_store::editor_drafts as drafts;

fn cases() -> PathBuf {
    let own = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.check/pack");
    std::fs::canonicalize(std::env::var_os("VS_PACKAGE_CASES").map_or(own.into(), PathBuf::from)).expect("run tools/record_package.py")
}
fn out() -> PathBuf {
    let d = std::env::var_os("VS_PACKAGE_OUT").map_or_else(|| cases().join("rust"), PathBuf::from);
    std::fs::create_dir_all(&d).unwrap();
    d
}
fn rows(kind: &str) -> Vec<Value> {
    let v: Vec<Value> = ["package", "more"].map(|n| std::fs::read_to_string(cases().join(format!("{n}.jsonl"))).expect("run tools/record_package.py, also with 'more'")).concat()
        .lines().map(|l| serde_json::from_str(l).unwrap()).filter(|r: &Value| r["kind"] == kind).collect();
    assert!(!v.is_empty(), "nothing recorded for {kind}");
    v
}
fn st(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
fn read(p: &Path) -> Mat {
    imio::imread(p, ops::IMREAD_UNCHANGED).unwrap_or_else(|| panic!("cannot read {}", p.display()))
}
/// The largest and the mean difference of two pictures.
fn apart(a: &Mat, b: &Mat) -> (i32, f64) {
    assert!(a.same_shape(b), "{a:?} {b:?}");
    let (a, b) = (a.to_vec::<u8>(), b.to_vec::<u8>());
    let d: Vec<i32> = a.iter().zip(&b).map(|(x, y)| (*x as i32 - *y as i32).abs()).collect();
    (*d.iter().max().unwrap(), d.iter().sum::<i32>() as f64 / d.len() as f64)
}

/// The same file read by both: no value more than this many levels apart.
const READ: (i32, f64) = (2, 0.4);
#[test]
fn avif_is_read_as_python_reads_it() {
    let dir = cases();
    let mut worst = (0, 0.0f64);
    for c in rows("avif") {
        let file = dir.join(format!("{}.avif", st(&c["name"])));
        let d = apart(&imio::imread(&file, ops::IMREAD_COLOR).unwrap(), &read(&dir.join(format!("{}_read.png", st(&c["name"])))));
        println!("{} {} {d:?}", c["name"], c["other"]);
        worst = (worst.0.max(d.0), worst.1.max(d.1));
        assert_eq!(Value::Object(imio::read_info(&file)), c["read"], "{c}");
        let grey = dir.join(format!("{}_grey.png", st(&c["name"])));
        if grey.exists() {
            let d = apart(&imio::imread(&file, ops::IMREAD_GRAY).unwrap(), &read(&grey));
            println!("  grey {d:?}");
            assert!(d.0 <= READ.0 && d.1 <= READ.1);
        }
    }
    println!("largest difference {worst:?}");
    assert!(worst.0 <= READ.0 && worst.1 <= READ.1);
    assert!(imio::imread(&dir.join("avif/bad.avif"), ops::IMREAD_COLOR).is_none());
}
#[test]
fn avif_is_written_for_python() {
    let (dir, to) = (cases(), out());
    for c in rows("avif").iter().filter(|c| c.get("quality").is_some()) {
        let name = Path::new(st(&c["name"])).file_name().unwrap().to_string_lossy().into_owned();
        let m = read(&dir.join(format!("{}.png", st(&c["name"]))));
        let file = to.join(name + ".avif");
        let t = std::time::Instant::now();
        assert!(imio::imwrite(&file, &m, &[imio::AVIF_QUALITY, c["quality"].as_i64().unwrap() as i32], c["info"].as_object()));
        println!("{c} written in {:?}", t.elapsed());
        assert_eq!(json!(imio::read_info(&file)), c["read"], "{c}");
        assert!(imio::imread(&file, ops::IMREAD_COLOR).unwrap().same_shape(&m));
    }
}

// ---------------------------------------------------------------- comparing
fn sig(m: &Mat) -> String {
    let mut h = crc32fast::Hasher::new();
    (0..m.rows()).for_each(|y| h.update(m.row::<u8>(y)));
    format!("{}x{}{} {:08x}", m.rows(), m.cols(), if m.is_colour() { "x3" } else { "" }, h.finalize())
}
/// Numbers by value (Python's 1 and 1.0 are one), the rest as it stands;
/// `near` for what a linear-algebra library worked out.
fn differ(at: &str, py: &Value, rs: &Value, near: f64) -> Option<String> {
    match (py, rs) {
        (Value::Object(a), Value::Object(b)) if a.keys().eq(b.keys()) => a.iter().find_map(|(k, v)| differ(&format!("{at}.{k}"), v, &b[k], near)),
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => a.iter().zip(b).enumerate().find_map(|(i, (x, y))| differ(&format!("{at}[{i}]"), x, y, near)),
        (Value::Number(a), Value::Number(b)) if (a.as_f64().unwrap() - b.as_f64().unwrap()).abs() <= near => None,
        _ if py == rs => None,
        _ => {
            let cut = |v: &Value| v.to_string().chars().take(300).collect::<String>();
            Some(format!("{at}: python {} rust {}", cut(py), cut(rs)))
        }
    }
}
#[derive(Default)]
struct Tally(usize, Vec<String>);
impl Tally {
    fn same(&mut self, what: &str, py: &Value, rs: Value) {
        self.close(what, py, rs, 0.0);
    }
    fn close(&mut self, what: &str, py: &Value, rs: Value, near: f64) {
        self.0 += 1;
        self.1.extend(differ("", py, &rs, near).map(|d| format!("{what} {d}")));
    }
    fn done(self, of: &str) {
        self.1.iter().take(12).for_each(|d| println!("   {d}"));
        println!("{of}: {} compared, {} differ", self.0, self.1.len());
        assert!(self.1.is_empty());
    }
}
/// Our words with the recording's folder taken out, as Python's are.
fn plain(v: Value) -> Value {
    let v = v.to_string().replace(out().to_str().unwrap(), "<OUT>/rust"); // VS_PACKAGE_OUT may be elsewhere
    serde_json::from_str(&v.replace(cases().to_str().unwrap(), "<OUT>")).unwrap()
}
fn said<T: Into<Value>>(r: PyResult<T>) -> Value {
    match r {
        Ok(v) => json!({"ok": v.into()}),
        Err(e) => json!({"error": e.ty, "text": e.msg}),
    }
}
/// A fault is the same when its kind is; its words too, where they are ours
/// and not a library's.
fn same_fault(py: &Value, rs: Value) -> (Value, Value) {
    let own = ["PackageDamaged", "ValueError"].contains(&st(&py["error"])) || st(&py["text"]) == "File is not a zip file";
    if py["error"] == "IsADirectoryError" && !rs["error"].is_null() {
        // a name that is no file: refused by both, there while writing it
        return (Value::Null, Value::Null);
    }
    if own || py["error"].is_null() { (py.clone(), rs) } else { (py["error"].clone(), rs["error"].clone()) }
}
fn tree(d: &Path) -> Value {
    fn walk(d: &Path, at: &str, out: &mut BTreeMap<String, String>) {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let name = format!("{at}{}", e.file_name().to_string_lossy());
            if e.path().is_dir() { walk(&e.path(), &format!("{name}/"), out) } else { out.insert(name, sha(&e.path())); }
        }
    }
    let mut out = BTreeMap::new();
    walk(d, "", &mut out);
    json!(out)
}
fn sha(p: &Path) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(std::fs::read(p).unwrap()).iter().map(|b| format!("{b:02x}")).collect()
}
/// The networks beside the workspace, and unpacked packages in our own folder.
fn home() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        std::env::set_var("VS_HOME", Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
        std::env::set_var("VISION_STATION_CACHE", out().join("cache"));
    });
}

// ---------------------------------------------------------------- packages
/// Python's own code in a package: we leave it out.
fn python_only(name: &str) -> bool {
    name.starts_with("runtime/vision_station/") || name == "vsruntime.py"
}
#[test]
fn packages_are_written_as_python_writes_them() {
    home();
    let (dir, to, mut t) = (cases(), out(), Tally::default());
    for c in rows("export") {
        let (app, runtime, training) = (st(&c["app"]), c["runtime"] == true, c["training"] == true);
        let name = format!("{app}{}{}.vsp", if training { "_t" } else { "" }, if runtime { "" } else { "_n" });
        let mut got = export_package(&dir.join("apps").join(app), &to.join("vsp").join(&name), Export { training, networks: runtime }).unwrap();
        let mut z = zip::ZipArchive::new(std::fs::File::open(to.join("vsp").join(&name)).unwrap()).unwrap();
        let names: Vec<String> = (0..z.len()).map(|i| z.by_index(i).unwrap().name().to_string()).collect();
        let want: Vec<&Value> = c["names"].as_array().unwrap().iter().filter(|n| !python_only(st(n))).collect();
        t.same(&format!("{name} names"), &json!(want), json!(names));
        let inside: Value = serde_json::from_reader(z.by_name("manifest.json").unwrap()).unwrap();
        t.same(&format!("{name} manifest inside"), &inside, got.clone());
        let mut py = c["manifest"].clone();
        let (a, b) = (py.as_object_mut().unwrap(), got.as_object_mut().unwrap());
        a["files"].as_object_mut().unwrap().retain(|k, _| !python_only(k));
        assert_eq!((b["runtime_included"].clone(), b["requires"].clone()), (json!(false), json!(["Vision Station"])));
        for k in ["made_by", "networks_included", "note"] {
            assert!(b.shift_remove(k).is_some());
        }
        for k in ["created", "runtime_included", "requires"] {
            assert!(a.shift_remove(k).is_some() && b.shift_remove(k).is_some());
        }
        t.same(&format!("{name} manifest"), &py, got);
        assert!(!to.join("vsp").join(name + ".partial").exists());
    }
    t.done("packages written");
}
#[test]
fn packages_are_imported_as_python_imports_them() {
    home();
    let (dir, root, mut t) = (cases(), out().join("imported"), Tally::default());
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    for c in rows("import") {
        let file = dir.join(st(&c["file"]));
        let before = std::fs::read_dir(&root).unwrap().count();
        let (py, rs) = same_fault(&c["got"], plain(said(import_package(&file, &root))));
        t.same(&format!("import {}", c["file"]), &py, rs);
        match c["got"]["ok"].as_str() {
            Some(id) => t.same(&format!("files of {}", c["file"]), &c["tree"], tree(&root.join(id))),
            // Python leaves the files written before it met the unsafe one
            None => assert_eq!(before, std::fs::read_dir(&root).unwrap().count(), "{c} left something behind"),
        }
    }
    let names: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name()).collect();
    assert!(!names.iter().any(|n| n.to_string_lossy().starts_with("out")), "written outside: {names:?}");
    for c in rows("unpack").iter().filter(|c| !c["got"].is_null()) {
        let to = root.join("unpacked");
        let _ = std::fs::remove_dir_all(&to);
        let (py, rs) = same_fault(&c["got"], plain(said(package::unpack(&dir.join(st(&c["file"])), &to, "").map(|_| "unpacked"))));
        t.same(&format!("unpack {}", c["file"]), &py, rs);
    }
    t.done("packages imported");
}
/// Python leaves half a job in the projects folder (repaired here,
/// 24 December 2026).
#[test]
fn a_failed_import_leaves_nothing() {
    use std::io::Write;
    let root = out().join("half");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    // "b" cannot be a file and a folder: the third entry fails on every disk
    let files = [("app/project.json", "{}"), ("app/b", "a file"), ("app/b/c.txt", "in a folder of that name")];
    let sums: serde_json::Map<String, Value> = files.iter().map(|(n, t)| {
        use sha2::Digest;
        (n.to_string(), json!(sha2::Sha256::digest(t).iter().map(|b| format!("{b:02x}")).collect::<String>()))
    }).collect();
    let vsp = root.join("half.vsp");
    let mut z = zip::ZipWriter::new(std::fs::File::create(&vsp).unwrap());
    let plain = zip::write::SimpleFileOptions::default();
    let manifest = json!({"format": "vision-station-package", "version": 1, "name": "Half", "kind": "model", "files": sums}).to_string();
    for (name, text) in [("manifest.json", manifest.as_str())].iter().chain(&files) {
        z.start_file(*name, plain).unwrap();
        z.write_all(text.as_bytes()).unwrap();
    }
    z.finish().unwrap();
    let projects = root.join("projects");
    std::fs::create_dir_all(projects.join("other")).unwrap();
    for _ in 0..2 {
        assert_eq!(import_package(&vsp, &projects).unwrap_err().ty, "OSError");
        let left: Vec<_> = std::fs::read_dir(&projects).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left, ["other"]);
    }
}
/// Two that export the same application: within one second the packages are the
/// same to the byte and are unpacked in one folder, which one test spoils.
static BARE: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// Python lets the second write into the folder the first is reading (repaired
/// here, 24 December 2026).
#[test]
fn a_new_package_may_be_opened_several_times_at_once() {
    let _bare = BARE.lock().unwrap_or_else(|e| e.into_inner());
    home();
    let own = out().join("together.vsp");
    export_package(&cases().join("apps/bare"), &own, Export { training: false, networks: true }).unwrap();
    let unpacked = load(&own).unwrap().folder.parent().unwrap().to_path_buf();
    let manifest = package::read_manifest(&own).unwrap();
    for round in 0..12 {
        std::fs::remove_dir_all(&unpacked).unwrap();
        std::thread::scope(|s| {
            let all: Vec<_> = (0..8).map(|n| {
                let (own, unpacked, manifest) = (&own, &unpacked, &manifest);
                s.spawn(move || {
                    std::thread::sleep(Duration::from_millis(n * [0, 3, 10, 25][round % 4]));
                    let app = load(own).map_err(|e| e.msg)?;
                    package::verify_folder(unpacked, manifest).map_err(|e| e.msg)?;
                    app.folder.join("project.json").is_file().then_some(()).ok_or("the job's folder is gone".to_string())
                })
            }).collect();
            for a in all {
                assert_eq!(a.join().unwrap(), Ok(()), "round {round}");
            }
        });
    }
}
/// An unpacked copy changed on this PC is made again from the package; a
/// package that is wrong itself is refused.
#[test]
fn a_changed_copy_is_repaired() {
    let _bare = BARE.lock().unwrap_or_else(|e| e.into_inner());
    home();
    let own = out().join("repair.vsp");
    export_package(&cases().join("apps/bare"), &own, Export::default()).unwrap();
    let app = load(&own).unwrap();
    let spec = app.folder.join("project.json");
    let good = std::fs::read(&spec).unwrap();
    std::fs::write(&spec, "{}").unwrap();
    load(&own).unwrap();
    assert_eq!(std::fs::read(&spec).unwrap(), good);
    std::fs::write(app.folder.join("results.db"), "made by a run").unwrap();
    load(&own).unwrap();
    assert!(app.folder.join("results.db").exists(), "a file beside them is not a change");
    let changed = rows("import").into_iter().find(|c| st(&c["got"]["text"]).contains(": changed app/")).unwrap();
    let e = load(&cases().join(st(&changed["file"]))).map(|_| ()).unwrap_err();
    assert_eq!(e.ty, "PackageDamaged", "{e}");
}

// ---------------------------------------------------------------- running one
fn answers(r: &RunResult) -> Value {
    let keys = ["score", "status", "message", "text", "shift_x_px", "radius_px", "count", "nothing"];
    let pose = |f: Option<&str>| r.pose(f).map(|p| json!({"tool": p.tool, "x": p.x, "y": p.y, "angle": p.angle, "matrix": p.matrix, "score": p.score}));
    let shapes = |tool, a, b| -> Vec<Value> {
        r.shapes(tool, a, b).into_iter().map(|s| json!({"tool": s.tool, "kind": s.kind, "points": s.points, "status": s.status, "label": s.label})).collect()
    };
    let ids = r.tools().iter().map(|t| st(&t["tool_id"])).chain(["none"]);
    let looks = [Draw::default(), Draw { banner: false, ..Default::default() }, Draw { labels: Labels::None, only_failures: true, ..Default::default() },
                 Draw { labels: Labels::Failed, search: true, ..Default::default() }];
    json!({"dict": r.to_json(), "values": ids.map(|t| keys.map(|k| r.value(t, k))).collect::<Vec<_>>(), "pose": [pose(None), pose(Some("locate")), pose(Some("none"))],
           "at": [r.to_reference(10.0, 20.5, None), r.to_reference(500.0, 300.0, Some("none"))],
           "shapes": [shapes(None, false, false), shapes(None, true, true), shapes(Some("hole"), true, false), shapes(Some("none"), true, true)],
           "failed": r.failed_tools(), "passed": r.passed(), "repr": r.to_string(), "drawn": looks.map(|o| sig(&r.annotated(&o).unwrap()))})
}
fn source_json(s: Source) -> Value {
    match s {
        Source::Path(p) => json!(p),
        Source::Files(v) => json!(v),
        Source::Camera(c) => json!(format!("camera:{c}")),
    }
}
#[test]
fn a_package_runs_as_in_python() {
    let _look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
    home();
    let (dir, mut t) = (cases(), Tally::default());
    let apps: HashMap<&str, Application> = ["chassis", "panel", "bare"].map(|n| (n, load(&dir.join(format!("vsp/{n}.vsp"))).unwrap())).into();
    for c in rows("application") {
        let a = &apps[st(&c["app"])];
        a.warm().unwrap();
        t.same("jobs", &c["jobs"], json!(a.jobs()));
        t.same("name", &json!([c["name"], c["repr"]]), json!([a.name, a.to_string()]));
        for s in c["source"].as_array().unwrap() {
            let mut got = plain(said(a.source(s[0].as_str()).map(source_json)));
            // Python's KeyError puts its words in quotes
            if got["error"] == "KeyError" {
                got["text"] = json!(vs_engine::py::quoted(st(&got["text"])));
            }
            let cache = |v: &Value| v.to_string().replace("cache-python", "cache").replace("rust/cache", "cache");
            t.same(&format!("source {}", s[0]), &json!(cache(&s[1])), json!(cache(&got)));
        }
    }
    for c in rows("run") {
        let what = format!("{} {} {}", c["app"], c["job"], c["picture"]);
        let picture = dir.join("pics").join(st(&c["picture"]));
        let mut r = apps[st(&c["app"])].run_file(&picture, c["job"].as_str()).unwrap();
        let strip = |v: &Value| {
            let mut v = v.clone();
            ["id", "timestamp", "total_ms"].iter().for_each(|k| v[*k] = Value::Null);
            v["tools"].as_array_mut().unwrap().iter_mut().for_each(|t| t["ms"] = Value::Null);
            v
        };
        t.close(&format!("{what} result"), &strip(&c["raw"]), strip(&r.raw), 1e-3);
        r.raw = c["raw"].clone();
        t.close(&format!("{what} answers"), &c["answers"], answers(&r), 1e-9);
    }
    for c in rows("taught") {
        let (a, save) = (&apps[st(&c["app"])], out().join("taught"));
        let full = |v: &Value| PathBuf::from(st(v).replace("<OUT>", dir.to_str().unwrap()));
        let sources = c["over"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), match v {
            Value::Null => None,
            Value::Array(v) => Some(Source::Files(v.iter().map(full).collect())),
            v => Some(Source::Path(full(v))),
        })).collect();
        let mut seen = vec![];
        let mut keep = |r: &RunResult| seen.push(r.source.clone());
        let res = a.run_taught(Taught { sources, save_to: Some(save.clone()), only_failures: c["only_failures"] == true, on_result: Some(&mut keep), ..Default::default() }).unwrap();
        let mut saved: Vec<String> = std::fs::read_dir(&save).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        saved.sort();
        let got: Vec<Value> = res.iter().map(|r| json!([r.job_id, r.source, r.verdict(), r.error()])).collect();
        let same = |v: &Value| -> Value {
            serde_json::from_str(&plain(v.clone()).to_string().replace("cache-python", "cache").replace("rust/cache", "cache")).unwrap()
        };
        t.same(&format!("taught {}", c["app"]), &same(&json!([c["seen"], c["saved"], c["verdict"], c["results"]])), same(&json!([seen, saved, a.verdict(&res), got])));
        std::fs::remove_dir_all(save).unwrap();
    }
    for c in rows("verdicts") {
        let a = &apps[st(&c["app"])];
        let res: Vec<RunResult> = a.jobs().iter().flat_map(|j| ["PASS", "WARN"].map(|v| RunResult {
            job_id: j.0.into(), job_name: String::new(), raw: json!({"verdict": v, "tools": []}), image: None, source: None })).collect();
        let n = res.len();
        let mut got: Vec<&str> = (0..=n).flat_map(|i| (i..=n).map(move |k| (i, k))).map(|(i, k)| a.verdict(&res[i..k])).collect();
        got.push(a.verdict(&res.iter().step_by(2).cloned().collect::<Vec<_>>()));
        t.same("verdicts", &c["got"], json!(got));
    }
    // an application without jobs: nothing inspected is never a pass
    for c in rows("empty") {
        let got = said(vs_package::load(&dir.join("apps/empty")).map(|a| {
            let other = RunResult { job_id: "gone".into(), job_name: String::new(), raw: json!({"verdict": "PASS", "tools": []}), image: None, source: None };
            let run = a.run_taught(Default::default()).unwrap();
            json!({"jobs": a.jobs(), "verdicts": [a.verdict(&[]), a.verdict(&[other]), a.verdict(&run)]})
        }));
        t.same("no jobs", &c["got"], if got["ok"].is_null() { got } else { got["ok"].clone() });
    }
    t.done("running a package");
}
#[test]
fn the_command_says_what_python_said() {
    let (dir, mut t) = (cases(), Tally::default());
    for c in rows("command") {
        let ours = |a: &str| ["vsp/", "pics/", "apps/", "zips/"].iter().any(|d| a.starts_with(d));
        let args: Vec<String> = c["args"].as_array().unwrap().iter()
            .map(|a| if ours(st(a)) { dir.join(st(a)).to_string_lossy().into_owned() } else { st(a).into() }).collect();
        let to = out();
        let q = std::process::Command::new(env!("CARGO_BIN_EXE_vision-run")).args(&args).current_dir(&to)
            .env("VS_HOME", Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).env("VISION_STATION_CACHE", to.join("cache-command")).output().unwrap();
        let (text, fault) = (String::from_utf8(q.stdout).unwrap(), String::from_utf8(q.stderr).unwrap());
        t.same(&format!("{} code", c["args"]), &c["code"], json!(q.status.code()));
        if args.last().is_some_and(|a| a == "--json") && c["code"] != 2 {
            let (py, rs): (Value, Value) = (serde_json::from_str(st(&c["out"])).unwrap(), serde_json::from_str(&text).unwrap());
            let keys = |v: &Value| v.as_object().unwrap().keys().filter(|k| !["images", "records", "input_image"].contains(&k.as_str())).cloned().collect::<Vec<_>>();
            t.same("--json keys", &json!(keys(&py)), json!(keys(&rs)));
            t.same("--json text", &py["tools"][0]["values"]["text"], rs["tools"][0]["values"]["text"].clone());
        } else {
            t.same(&format!("{} says", c["args"]), &json!(without_time(st(&c["out"]))), json!(without_time(&text)));
        }
        // Python ends with a traceback where ours says the same in one line
        let last = st(&c["fault"]);
        if c["code"] == 2 {
            t.same(&format!("{} usage", c["args"]), &json!(last), json!(fault.trim_end()));
        } else if ["ValueError: ", "KeyError: ", "OSError: "].iter().any(|k| last.starts_with(k)) {
            let words = last.split_once(": ").unwrap().1.trim_matches('"');
            t.same(&format!("{} fault", c["args"]), &json!(format!("vision-run: {words}\n")), json!(st(&plain(json!(fault)))));
        } else {
            t.same(&format!("{} fault", c["args"]), &json!(last.is_empty()), json!(fault.is_empty()));
        }
        let pic = to.join("saved.jpg");
        t.same("--save", &c["saved"], json!(pic.exists()));
        let _ = std::fs::remove_file(pic);
    }
    t.done("command");
}
/// "(12 ms)" without its number.
fn without_time(s: &str) -> String {
    s.split_inclusive('\n').map(|l| match (l.rfind('('), l.find(" ms)")) {
        (Some(a), Some(b)) if a < b => format!("{}(ms{}", &l[..a], &l[b + 3..]),
        _ => l.into(),
    }).collect()
}

// ---------------------------------------------------------------- result pictures
/// Colours of results are one setting for the whole program.
static LOOK: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[test]
fn result_pictures_are_written_as_in_python() {
    let _look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, to, mut t) = (cases(), out(), Tally::default());
    let img = imio::imread(&dir.join("pics/a.png"), ops::IMREAD_COLOR).unwrap();
    let mut far = 0.0f64;
    for c in rows("write") {
        let mut cfg = c["cfg"].as_object().unwrap().clone();
        cfg["folder"] = json!(to.join("written"));
        let l = &c["look"];
        annotate::set_look(l["ok_colour"].as_str(), l["ng_colour"].as_str(), Some(&l["line_scale"]).filter(|v| !v.is_null()));
        let got = result_writer::write(&cfg, &img, &c["raw"], "Top é/1", c["when"].as_f64().unwrap(), c["light"].as_object());
        let files: Vec<Value> = got.iter().flatten().enumerate().map(|(i, p)| {
            let avif = p.extension().unwrap() == "avif";
            if avif {
                // another encoder: close to Python's file, not the same
                let d = apart(&read(p), &read(&dir.join(format!("writer/{}_{i}.png", c["k"]))));
                far = far.max(d.1);
            }
            json!([p.strip_prefix(&to).unwrap(), if avif { None } else { Some(sha(p)) }, if avif { None } else { Some(sig(&read(p))) }, imio::read_info(p)])
        }).collect();
        t.same(&format!("written {}", c["cfg"]), &c["files"], json!(files));
        let _ = std::fs::remove_dir_all(to.join("written"));
    }
    annotate::set_look(None, None, None);
    println!("AVIF: {far:.2} levels apart on average at most");
    assert!(far > 0.0 && far < 3.0);
    t.done("result pictures");
}
#[test]
fn a_slow_disk_drops_the_oldest_picture() {
    let _look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
    let (to, mut t) = (out().join("queue"), Tally::default());
    for c in rows("queue") {
        let _ = std::fs::remove_dir_all(&to);
        let w = ResultImageWriter::new(c["depth"].as_u64().unwrap() as usize);
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let g = gate.clone();
        w.set_info(Some(Arc::new(move || {
            let mut s = g.0.lock().unwrap();
            s.0 = true;
            g.1.notify_all();
            drop(g.1.wait_while(s, |s| !s.1).unwrap());
            None
        })));
        let told = Arc::new(Mutex::new(0));
        let n = told.clone();
        w.on_written(move |p| {
            assert_eq!(p.len(), 1);
            *n.lock().unwrap() += 1;
        });
        w.configure(json!({"folder": to, "format": "jpg", "clean_good": false, "annotated": false, "original": true}).as_object().unwrap());
        let (img, good) = (Mat::full(40, 40, [9, 90, 200]), Arc::new(json!({"verdict": "PASS", "tools": []})));
        let mut gave = vec![w.submit(Some(&img), good.clone(), "j0", None)];
        drop(gate.1.wait_while(gate.0.lock().unwrap(), |s| !s.0).unwrap());
        let start = std::time::Instant::now();
        gave.extend((1..=c["more"].as_u64().unwrap()).map(|i| w.submit(Some(&img), good.clone(), &format!("j{i}"), None)));
        assert!(start.elapsed().as_millis() < 500, "submit() waited for the disk");
        let last = gave.last().unwrap().clone().unwrap();
        let kept = w.last_submitted();
        assert_eq!(kept, [last.clone()]);
        let mut other = w.cfg();
        other.insert("which".into(), json!("fail"));
        let none = [w.submit(None, good.clone(), "x", None), w.submit(Some(&img), good.clone(), "x", Some(&Dict::new())), w.submit(Some(&img), good, "x", Some(&other))];
        gate.0.lock().unwrap().1 = true;
        gate.1.notify_all();
        w.discard(&[last]);
        assert!(w.flush(Duration::from_secs(20)));
        let mut left: Vec<String> = tree(&to).as_object().unwrap().keys().map(|k| k.split('_').nth(2).unwrap().into()).collect();
        left.sort();
        let got = json!({"dropped": w.dropped(), "written": w.written(), "left": left, "told": *told.lock().unwrap(), "last": kept.len(), "none": none});
        let mut py = c.clone();
        py.as_object_mut().unwrap().retain(|k, _| got.get(k).is_some());
        t.same(&format!("queue {}", c["depth"]), &py, got);
    }
    t.done("queue");
}

/// A folder that cannot be written is said, and the next picture is written.
#[test]
fn a_picture_not_saved_does_not_stop_the_next() {
    let _look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
    let to = out().join("fault");
    let _ = std::fs::remove_dir_all(&to);
    std::fs::create_dir_all(&to).unwrap();
    std::fs::write(to.join("file"), "x").unwrap();
    let (w, img, good) = (ResultImageWriter::default(), Mat::full(40, 40, [9, 90, 200]), Arc::new(json!({"verdict": "PASS", "tools": []})));
    for (folder, wrote) in [(to.join("file"), 0), (to.join("ok"), 1)] {
        w.configure(json!({"folder": folder}).as_object().unwrap());
        assert!(w.submit(Some(&img), good.clone(), "j", None).is_some() && w.flush(Duration::from_secs(20)));
        assert_eq!((w.written(), w.last_error().is_empty(), w.last_paths().len()), (wrote, wrote == 1, wrote));
    }
}

// ---------------------------------------------------------------- drafts
#[test]
fn drafts_are_kept_and_judged_as_in_python() {
    let (dir, to, mut t) = (cases(), out().join("drafts"), Tally::default());
    let _ = std::fs::remove_dir_all(&to);
    for c in rows("draft") {
        // the folder as Python left it: does our reading of the same files agree
        let (root, pid) = (dir.join(st(&c["root"])), st(&c["pid"]));
        let folder = root.join("job");
        let what = format!("{} {}", c["what"], c["then"]);
        t.same("name", &c["name"], json!(drafts::path(&root, pid).file_name().unwrap().to_string_lossy()));
        let p = Project::with(&folder, c["saved"].as_object().unwrap().clone(), None).unwrap();
        let usable = |s: &Value| s.as_object().is_some_and(|s| p.build(s).is_ok());
        t.same(&what, &c["got"], json!(drafts::read(&root, pid, &folder, &c["saved"], usable)));
        // and what we write, over a folder in its first state
        if !["recipe", "picture time", "picture size", "picture gone"].contains(&st(&c["then"])) {
            drafts::write(&to, pid, &folder, &c["spec"], "note é").unwrap();
            t.same(&format!("text {what}"), &c["text"], json!(std::fs::read_to_string(drafts::path(&to, pid)).unwrap()));
            drafts::clear(&to, pid).unwrap();
            drafts::clear(&to, pid).unwrap();
            assert!(!drafts::path(&to, pid).exists());
        }
    }
    t.done("drafts");
}

// ---------------------------------------------------------------- the check before a run
#[test]
fn a_pc_is_judged_as_in_python() {
    let mut t = Tally::default();
    let texts = |v: &Value| v.as_array().unwrap().iter().map(|x| st(x).to_string()).collect::<Vec<_>>();
    // these two name Python scripts: ours says what is to be there instead
    let ours = |s: &str| s.replace("Run: python scripts/get_ocr_models.py", "Put the OCR models in models/ocr")
        .replace(" (see scripts/make_part_model.py)", "").replace("VisionStation.exe", concat!("VisionStation", env!("CARGO_PKG_VERSION")));
    let start = |s: &str| s.replace(&format!("VisionStation{}\n", std::env::consts::EXE_SUFFIX), concat!("VisionStation", env!("CARGO_PKG_VERSION"), "\n"));
    // the third line: which Python, or which program
    let rest = |s: &str| s.split('\n').enumerate().filter(|q| q.0 != 2).map(|q| q.1).collect::<Vec<_>>().join("\n");
    for c in rows("preflight") {
        let r = &c["reader"];
        let f = Found {
            program: "p".into(), platform: "Windows 11".into(), folder: st(&c["folder"]).into(), gpu: texts(&c["gpu"]), deep: c["deep"] == true, parts: c["parts"] == true,
            rows: c["rows"].as_array().unwrap().iter().map(|r| Row { name: st(&r["name"]).into(), ok: r["ok"] == true, why: st(&r["why"]).into(), required: r["required"] == true, fix: st(&r["fix"]).into() }).collect(),
            reader: Reader { device: (r["engine"] == "onnx").then(|| st(&r["device"]).into()), models: texts(&r["models"]), error: r["error"].as_str().map(String::from) },
            reasons: c["reasons"].as_array().unwrap().iter().map(|q| (st(&q[0]).into(), st(&q[1]).into())).collect(),
        };
        t.same("engine", &c["engine"], json!(f.engine()));
        t.same("missing", &c["missing"], json!(f.missing_required()));
        let level = |l| match l { Level::Good => "good", Level::Warn => "warn", Level::Bad => "bad" };
        let py: Vec<Value> = c["summary"].as_array().unwrap().iter().map(|q| json!([q[0], ours(st(&q[1]))])).collect();
        t.same("summary", &json!(py), f.summary().into_iter().map(|(l, s)| json!([level(l), s])).collect());
        let (text, runs) = f.report();
        t.same("report", &json!(rest(&ours(st(&c["report"])))), json!(rest(&start(&text))));
        t.same("code", &c["code"], json!(if runs { 0 } else { 2 }));
    }
    t.done("the check before a run");
}
/// This PC as it is: the networks the tests run with are here.
#[test]
fn this_pc_is_looked_at() {
    home();
    let f = look(Some("no pylon".into()));
    println!("{}", f.report().0);
    assert_eq!(f.rows.iter().map(|r| r.ok).collect::<Vec<_>>(), [true, false]);
    assert_eq!((f.engine().unwrap(), f.reader.models), ("PP-OCR on the CPU".to_string(), vec!["det_small.onnx".to_string(), "rec_small.onnx".into()]));
    assert!(f.reasons == [("Basler pylon".to_string(), "no pylon".to_string())] && look(None).rows[1].ok);
}
