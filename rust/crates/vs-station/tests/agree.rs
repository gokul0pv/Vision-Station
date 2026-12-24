//! Words, recipe helpers, settings and picture sources against the Python
//! app's own answers (tools/record_station.py ... small).
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, UNIX_EPOCH};
use vs_camera::CameraSettings;
use vs_core::py::{equal, Dict};
use vs_cv::{ops, Mat};
use vs_station::source::{Camera, ImageSource, Need};
use vs_station::{recipe, settings, words, Settings};

fn cases() -> PathBuf {
    let own = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.check/station");
    std::fs::canonicalize(std::env::var_os("VS_STATION_CASES").map_or(own.into(), PathBuf::from)).expect("run tools/record_station.py")
}
fn rows(kind: &str) -> Vec<Value> {
    let v: Vec<Value> = std::fs::read_to_string(cases().join("small.jsonl")).expect("run tools/record_station.py")
        .lines().map(|l| serde_json::from_str(l).unwrap()).filter(|r: &Value| r["kind"] == kind).collect();
    assert!(!v.is_empty(), "nothing recorded for {kind}");
    v
}
/// Counts what differs and shows the first few.
#[derive(Default)]
struct Tally {
    n: usize,
    bad: Vec<String>,
}
impl Tally {
    fn eq(&mut self, what: &str, case: &Value, mine: impl Into<Value>, python: &Value) {
        self.n += 1;
        let mine = mine.into();
        if !equal(&mine, python) {
            let c: String = case.to_string().chars().take(700).collect();
            self.bad.push(format!("{what}\n  rust   {mine}\n  python {python}\n  case   {c}"));
        }
    }
    fn done(self, what: &str) {
        println!("{what}: {} compared, {} differ", self.n, self.bad.len());
        assert!(self.bad.is_empty(), "{} of {} differ\n{}", self.bad.len(), self.n, self.bad.iter().take(6).cloned().collect::<Vec<_>>().join("\n"));
    }
}
fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}
fn st(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
fn dict(v: &Value) -> Dict {
    v.as_object().cloned().unwrap_or_default()
}
fn four(v: &Value) -> [f64; 4] {
    [0, 1, 2, 3].map(|i| v[i].as_f64().unwrap())
}

#[test]
fn words_are_pythons() {
    let mut t = Tally::default();
    for c in rows("fmt_ms") {
        t.eq("fmt_ms", &c, words::fmt_ms(c["ms"].as_f64().unwrap_or(0.0)), &c["out"]);
    }
    for c in rows("result") {
        let (tools, r) = (list(&c["tools"]), &c["result"]);
        let four = |v: &[words::Reason]| json!(v.iter().map(|x| [&x.job, &x.check, &x.value, &x.limit]).collect::<Vec<_>>());
        let mut found = words::reason_rows("Job", r, tools);
        t.eq("rows", &c, four(&found), &c["rows"]);
        words::lowest_first(&mut found);
        t.eq("lowest first", &c, four(&found), &c["sorted"]);
        t.eq("friendly", &c, list(&r["tools"]).iter().map(words::friendly).collect::<Vec<_>>(), &c["friendly"]);
        t.eq("failed", &c, words::failed_names(r, tools), &c["failed"]);
        t.eq("reasons", &c, words::reasons(r, tools), &c["reasons"]);
        t.eq("spaces", &c, json!(recipe::spaces_for(r)), &c["spaces"]);
        t.eq("moved", &c, recipe::fixture_moved(r), &c["moved"]);
        t.eq("names", &c, json!(tools.iter().map(|x| [words::display_name(x), words::short_name(x), words::kind_of(x)]).collect::<Vec<_>>()), &c["names"]);
    }
    t.done("words");
}

#[test]
fn recipes_change_as_in_python() {
    let mut t = Tally::default();
    for c in rows("change") {
        t.eq("same", &c, equal(&c["old"], &c["new"]), &c["same"]);
        t.eq("change", &c, recipe::describe_change(&dict(&c["old"]), &dict(&c["new"])), &c["out"]);
    }
    for c in rows("groups") {
        let tools = list(&c["tools"]);
        // Python hands on a group that is a number as it is, and prints it: the text is the answer
        let names = json!(list(&c["names"]).iter().map(vs_engine::py::str_of).collect::<Vec<_>>());
        t.eq("group", &c, tools.iter().map(recipe::group_name).collect::<Vec<_>>(), &names);
        t.eq("members", &c, json!(tools.iter().map(|x| recipe::group_members(st(&x["id"]), tools)).collect::<Vec<_>>()), &c["members"]);
    }
    for c in rows("drawn") {
        let (g, mut tool) = (&c["geom"], c["tool"].clone());
        let angle = g["angle"].as_f64().unwrap_or(0.0);
        let shape = match st(&c["shape"]) {
            "polygon" => recipe::Shape::Polygon(list(&g["points"]).iter().map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()]).collect()),
            "ellipse" => recipe::Shape::Ellipse { roi: four(&g["roi"]), angle },
            _ => recipe::Shape::Rect { roi: four(&g["roi"]), angle },
        };
        recipe::apply_region(&mut tool, &shape);
        t.eq("drawn", &c, tool, &c["out"]);
    }
    for c in rows("moved") {
        let mut tools = list(&c["tools"]).to_vec();
        recipe::move_regions(&mut tools, recipe::affine(&c["matrix"]).unwrap());
        t.eq("moved", &c, tools, &c["out"]);
    }
    for x in list(&rows("tags")[0]["out"]) {
        t.eq("tags", x, recipe::tags_only_failures(x[0].as_u64().unwrap() as usize, &dict(&x[1])), &x[2]);
    }
    let load = |v: &Value| v.as_str().map(|n| vs_engine::imio::imread(&cases().join(format!("same_{n}.png")), ops::IMREAD_COLOR).unwrap());
    for c in rows("same_picture") {
        t.eq("same picture", &c, recipe::same_picture(load(&c["a"]).as_ref(), load(&c["b"]).as_ref()), &c["out"]);
    }
    for c in rows("fit") {
        t.eq("fit", &c, recipe::regions_fit(st(&c["record"]), load(&c["a"]).as_ref(), load(&c["b"]).as_ref(), &c["result"]), &c["out"]);
    }
    t.done("recipes");
}

/// Python's exception and Rust's error are the same answer: not loaded.
fn or_stops(r: Result<Dict, String>, python: &Value) -> Value {
    r.map_or_else(|_| python.get("stops").map_or(json!("an error"), |s| json!({"stops": s})), Value::Object)
}
#[test]
fn settings_are_read_and_kept_as_in_python() {
    let mut t = Tally::default();
    for c in rows("settings") {
        let s = Settings::in_memory();
        for (k, v) in dict(&c["kept"]) {
            s.set(&k, v);
        }
        let out = &c["out"];
        let cam = s.camera(c["index"].as_i64().unwrap());
        if out["camera"].get("stops").is_none() {
            // a list where the settings should be: Python's window stops, here it counts as nothing kept
            t.eq("camera", &c, cam.map_or(Value::Null, |x| json!(x.to_dict())), &out["camera"]);
        }
        t.eq("results", &c, s.results(), &out["results"]);
        t.eq("barcode", &c, or_stops(s.barcode(), &out["barcode"]), &out["barcode"]);
        t.eq("xml", &c, or_stops(s.xml(), &out["xml"]), &out["xml"]);
        t.eq("light", &c, s.light(), &out["light"]);
        t.eq("theme", &c, s.theme(), &out["theme"]);
        t.eq("vivid", &c, s.vivid(), &out["vivid"]);
        t.eq("advanced", &c, s.yes(settings::ADVANCED_TRAINING, false), &out["advanced"]);
        t.eq("size", &c, s.training_size(), &out["size"]);
    }
    for c in rows("saved") {
        let (s, g) = (Settings::in_memory(), &c["given"]);
        let n = c["index"].as_i64().unwrap();
        s.save_camera(n, &CameraSettings::from_dict(&dict(&g["camera"])));
        s.save_barcode(&dict(&g["barcode"]));
        let ok = s.save_xml(&dict(&g["xml"]));
        s.save_light(&dict(&g["light"]));
        s.save_results(&dict(&g["results"]));
        assert!(ok.is_ok(), "{c}");
        for (k, v) in dict(&c["kept"]) {
            t.eq(&k, &c, s.get(&k).unwrap_or_default(), &v);
        }
    }
    for c in rows("password") {
        t.eq("hash", &c, settings::hash_password(st(&c["password"]), Some(st(&c["salt"]))), &c["hash"]);
        for x in list(&c["ok"]) {
            t.eq("password", x, settings::check_password(st(&x[0]), st(&x[1])), &x[2]);
        }
    }
    let tree = cases().join("recent");
    let c = &rows("recent")[0];
    let s = Settings::in_memory();
    let names = |v: Vec<PathBuf>| v.iter().map(|p| p.strip_prefix(&tree).unwrap().to_string_lossy().into_owned()).collect::<Vec<_>>();
    for x in list(&c["steps"]) {
        s.remember(&tree.join(st(&x[0])));
        t.eq("recent", x, names(s.recent()), &x[1]);
        t.eq("kept", x, names(list(&s.get(settings::RECENT).unwrap()).iter().map(|p| st(p).into()).collect()), &x[2]);
    }
    for x in list(&c["projects"]) {
        let p = tree.join(st(&x[0]));
        t.eq("project", x, settings::is_project(&p), &x[1]);
        t.eq("project name", x, settings::project_name(&p), &x[2]);
    }
    t.done("settings");
}
#[test]
fn settings_survive_on_disk() {
    let dir = std::env::temp_dir().join(format!("vs-settings-{}", std::process::id()));
    let file = dir.join("deep/QuickBuild.json");
    let s = Settings::open(&file);
    s.set("theme", "dark");
    s.set_password("geheim");
    s.save_live(1, 12.5, 3.0, true);
    s.remove("nothing");
    drop(s);
    let s = Settings::open(&file);
    assert_eq!((s.theme().as_str(), s.has_password(), s.password_ok("geheim"), s.password_ok("x")), ("dark", true, true, false));
    assert!(!std::fs::read_to_string(&file).unwrap().contains("geheim"));
    assert_eq!(s.camera(1).unwrap().exposure_ms, 12.5);
    s.set_password("");
    assert!(!s.has_password() && s.password_ok("anything"));
    // many threads at once: nothing lost, the file whole
    std::thread::scope(|t| {
        for n in 0..8 {
            let s = &s;
            t.spawn(move || (0..20).for_each(|i| s.set(&format!("k{n}_{i}"), i)));
        }
    });
    let again = Settings::open(&file);
    assert!((0..8).all(|n| (0..20).all(|i| again.get(&format!("k{n}_{i}")) == Some(json!(i)))));
    std::fs::write(&file, "{broken").unwrap();
    assert_eq!(Settings::open(&file).theme(), "system");
    std::fs::remove_dir_all(&dir).unwrap();
}

// ------------------------------------------------------------ pictures
/// record_station.py's `picture`.
fn picture(n: i64) -> Mat {
    let mut v = vec![];
    for y in 0..48 {
        for x in 0..64 {
            v.extend([(x * 3 + n * 40) % 256, (y * 5 + n * 7) % 256, (x + y + n * 11) % 256].map(|v| v as u8));
        }
    }
    Mat::from_slice(48, 64, 3, &v)
}
fn which(m: Option<&Mat>) -> Value {
    m.map_or(Value::Null, |m| {
        let p = m.row::<u8>(0);
        json!([p[0], p[1], [m.rows(), m.cols(), m.channels()]])
    })
}
struct Planned {
    plan: Mutex<Vec<Value>>,
    alive: AtomicBool,
    said: Mutex<String>,
    stops: AtomicUsize,
    asked: Mutex<Vec<Value>>,
}
impl Camera for Planned {
    fn backend(&self) -> Option<String> {
        Some("fake".into())
    }
    fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }
    fn last_error(&self) -> String {
        self.said.lock().unwrap().clone()
    }
    fn get_frame(&self) -> Option<Mat> {
        None
    }
    fn frame_after(&self, _: usize, _: f64) -> Option<Mat> {
        panic!("not asked in this way")
    }
    fn frame_at_exposure(&self, ms: Option<f64>, settle: usize, _: f64, gain: Option<f64>) -> Option<Mat> {
        self.asked.lock().unwrap().push(json!([ms, settle, gain]));
        let mut plan = self.plan.lock().unwrap();
        let n = if plan.is_empty() { Value::Null } else { plan.remove(0) };
        let mut said = self.said.lock().unwrap();
        said.clear();
        match n.as_i64() {
            Some(n) => return Some(picture(n)),
            None if n == "dies" => {
                self.alive.store(false, Ordering::SeqCst);
                *said = "unplugged".into();
            }
            None => *said = "no frame came".into(),
        }
        None
    }
    fn settings(&self) -> CameraSettings {
        CameraSettings::default()
    }
    fn update_settings(&self, _: &CameraSettings) {}
    fn stop(&self) {
        self.stops.fetch_add(1, Ordering::SeqCst);
        self.alive.store(false, Ordering::SeqCst);
    }
}
#[test]
fn sources_give_the_pictures_python_took() {
    let mut t = Tally::default();
    for c in rows("source_spec") {
        let mut s = ImageSource::from_spec(Some(&c["spec"]));
        s.base = "/no/where".into();
        t.eq("spec", &c, s.to_spec(), &c["out"]);
        t.eq("says", &c, s.describe(), &c["says"]);
        t.eq("uses", &c, json!([s.uses_camera(), s.fed_by_camera(), s.waiting()]), &json!([c["camera"], c["fed"], c["waiting"]]));
        t.eq("problem", &c, s.location_problem(), &c["problem"]);
    }
    let top = std::env::temp_dir().join(format!("vs-sources-{}", std::process::id()));
    let all = Mutex::new(t);
    let work = Mutex::new(rows("source"));
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| loop {
                let Some(c) = work.lock().unwrap().pop() else { return };
                one_source(&c, &top.join(c["n"].to_string()), &all);
            });
        }
    });
    let _ = std::fs::remove_dir_all(&top);
    all.into_inner().unwrap().done("sources");
}
fn one_source(c: &Value, base: &Path, all: &Mutex<Tally>) {
    std::fs::create_dir_all(base.join("f")).unwrap();
    let here = |v: String| v.replace(&*base.to_string_lossy(), "<base>");
    let cams: Arc<Mutex<Vec<Arc<Planned>>>> = Arc::default();
    let mut s = ImageSource::new();
    s.base = base.into();
    s.no_reference = c["reference_ok"] == false;
    if c["cameras"] == true {
        let (cams, plans) = (cams.clone(), Mutex::new(list(&c["plans"]).to_vec()));
        s.open = Some(Arc::new(move |_| {
            let mut plans = plans.lock().unwrap();
            let p = if plans.is_empty() { json!([]) } else { plans.remove(0) };
            if p == "refuses" {
                return Err("held by another program".into());
            }
            let cam = Arc::new(Planned { plan: Mutex::new(list(&p).to_vec()), alive: true.into(), said: Mutex::default(), stops: 0.into(), asked: Mutex::default() });
            cams.lock().unwrap().push(cam.clone());
            Ok(cam as Arc<dyn Camera>)
        }));
    }
    let reference = c["reference"].as_i64().map(picture);
    let need = Need::of(&dict(&c["spec"]), reference.as_ref());
    for (i, x) in list(&c["steps"]).iter().enumerate() {
        let file = |n: &Value| base.join("f").join(st(n));
        let mut mine: BTreeMap<&str, Value> = BTreeMap::new();
        match st(&x["do"]) {
            "use" => match st(&x["mode"]) {
                "reference" => s.use_reference(),
                "files" => s.use_files(list(&x["files"]).iter().map(|f| st(f).into()).collect()),
                "camera" => s.use_camera(None, x["number"].as_i64().unwrap()),
                _ => {
                    let f = if x["folder"] == "." { base.join("f").to_string_lossy().into_owned() } else { st(&x["folder"]).into() };
                    s.use_folder(&f, x["consume"] == true, x["feed"] == true, x["camera"].as_i64());
                }
            },
            "write" => {
                let (f, name) = (file(&x["name"]), st(&x["name"]));
                if matches!(name, "bad.png" | "note.txt") {
                    std::fs::write(&f, "not a picture").unwrap();
                } else {
                    let ext = if name.ends_with("jpg") { ".png".into() } else { name[name.len() - 4..].to_lowercase() };
                    std::fs::write(&f, ops::imencode(&ext, &picture(x["n"].as_i64().unwrap()), &[]).unwrap()).unwrap();
                }
                let at = UNIX_EPOCH + Duration::from_secs_f64(x["time"].as_f64().unwrap());
                std::fs::File::options().write(true).open(&f).unwrap().set_modified(at).unwrap();
            }
            "delete" => std::fs::remove_file(file(&x["name"])).unwrap(),
            _ => {
                let m = s.grab(&need);
                mine.insert("got", which(m.as_ref()));
                mine.insert("error", here(s.last_error.clone()).into());
                mine.insert("now", which(s.current.as_ref()));
                mine.insert("path", s.current_path.as_ref().map_or(Value::Null, |p| if s.fed_by_camera() { "camera".into() } else { p.file_name().unwrap().to_string_lossy().into() }));
            }
        }
        let mut left: Vec<_> = std::fs::read_dir(base.join("f")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        mine.extend([("index", s.index.into()), ("says", here(s.describe()).into()), ("waiting", s.waiting().into()), ("left", left.into()), ("problem", here(s.location_problem()).into())]);
        let mut t = all.lock().unwrap();
        for (k, v) in mine {
            t.eq(&format!("source {} step {i} {k}", c["n"]), c, v, &x[k]);
        }
    }
    let cams = cams.lock().unwrap();
    let mut t = all.lock().unwrap();
    t.eq("stops", c, cams.iter().map(|c| c.stops.load(Ordering::SeqCst)).collect::<Vec<_>>(), &c["stops"]);
    t.eq("asked", c, cams.iter().map(|c| json!(*c.asked.lock().unwrap())).collect::<Vec<_>>(), &c["asked"]);
}
