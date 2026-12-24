//! What the window works out, against Python (tools/record_win_main.py cases):
//! the Inspect view's words and rows through made-up stations, the sums of its
//! QML, its colours, and every menu and button in several states.
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use vs_cv::Mat;
use vs_station::controller::{InspectBoard, InspectJob, InspectNow};
use vs_station::event::RunResult;
use vs_win_main::actions::{self, State};
use vs_win_main::inspect::Model;
use vs_win_main::{shortcut_rows, stage, tokens};

fn read(name: &str) -> Value {
    let p = format!("{}/tests/cases/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|_| panic!("{p}: run tools/record_win_main.py"))).unwrap()
}
fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}
fn s(v: &Value) -> String {
    v.as_str().unwrap_or("").into()
}
fn n(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
/// Counts what was compared and shows the first few that differ.
#[derive(Default)]
struct Tally {
    same: usize,
    bad: usize,
}
impl Tally {
    fn eq(&mut self, at: &str, ours: &Value, python: &Value) {
        if vs_core::py::equal(ours, python) {
            self.same += 1;
        } else {
            self.bad += 1;
            if self.bad <= 12 {
                println!("{at}\n    ours   {ours}\n    python {python}");
            }
        }
    }
    fn end(self, what: &str) {
        println!("{what}: {} compared, {} differ", self.same + self.bad, self.bad);
        assert!(self.bad == 0 && self.same > 0, "{what}");
    }
}
fn leak(state: &str) -> &'static str {
    ["waiting", "next", "busy", "pass", "fail"].into_iter().find(|x| *x == state).unwrap()
}
fn boxed(b: Option<[f64; 4]>) -> Value {
    b.map_or(Value::Null, |b| json!(b))
}

#[test]
fn inspect_view() {
    let mut t = Tally::default();
    for (k, case) in list(&read("stations.json")).iter().enumerate() {
        let results: Vec<Arc<RunResult>> = list(&case["results"]).iter()
            .map(|r| Arc::new(RunResult { json: Arc::new(r.clone()), input: Some(Mat::zeros::<u8>(20, 36, 3)), ..Default::default() })).collect();
        let board = |b: &Value| -> Option<InspectBoard> {
            (!b.is_null()).then(|| InspectBoard {
                no: b["no"].as_u64().unwrap(), label: s(&b["label"]), index: n(&b["index"]) as usize, total: n(&b["total"]) as usize, taken: n(&b["taken"]) as usize,
                done: b["done"] == true, can_undo: b["can_undo"] == true, capturing: b["capturing"].as_str().map(String::from), seconds: b["seconds"].as_f64(),
                jobs: list(&b["jobs"]).iter().map(|j| (s(&j[0]), leak(j[1].as_str().unwrap()), j[2].as_u64().map(|i| (*results[i as usize].json).clone()))).collect(),
            })
        };
        let references: Vec<Option<Mat>> = list(&case["jobs"]).iter().map(|j| j["ref"].as_u64().map(|w| Mat::zeros::<u8>(20, w as usize, 3))).collect();
        let mut m = Model::default();
        for (i, step) in list(&case["steps"]).iter().enumerate() {
            if step["reset"] == true {
                m.reset();
                continue;
            }
            let now = &step["now"];
            m.refresh(&InspectNow {
                jobs: list(&case["jobs"]).iter().zip(&references).map(|(j, r)| InspectJob {
                    pid: s(&j["pid"]), name: s(&j["name"]), spec: Arc::new(json!({"tools": j["tools"]}).as_object().unwrap().clone()), reference: r.clone(),
                    last: now["last_of"][j["pid"].as_str().unwrap()].as_u64().map(|i| results[i as usize].clone()),
                    error: now["errors"][j["pid"].as_str().unwrap()].as_str().map(String::from),
                }).collect(),
                cycle: board(&now["cycle"]), last: board(&now["last"]), barcode: case["barcode"] == true, one_by_one: case["one"] == true,
                running: now["running"] == true, left: list(&now["left"]).iter().map(s).collect(), ok_tags: case["ok_tags"] == true,
            });
            let (w, v) = (&m.words, &step["v"]);
            let at = format!("station {k}, step {i}");
            for (key, ours) in [
                ("state", json!(w.state)), ("boardCode", json!(w.board)), ("scanning", json!(w.scanning)), ("activeIndex", json!(w.active)), ("activePid", json!(w.active_pid)),
                ("title", json!(w.title)), ("subtitle", json!(w.subtitle)), ("nextText", json!(w.next)), ("buttonText", json!(w.button)), ("buttonKey", json!(w.key)),
                ("buttonEnabled", json!(w.can_press)), ("canUndo", json!(w.can_undo)), ("canCancel", json!(w.can_cancel)), ("okTags", json!(w.ok_tags)),
                ("sideCount", json!(m.sides.len())), ("okCount", json!(m.ok)), ("ngCount", json!(m.ng)), ("lastBoards", json!(m.boards)), ("avgCycleS", json!(m.average())),
            ] {
                if let Some(p) = v.get(key) {
                    t.eq(&format!("{at}: {key}"), &ours, p);
                }
            }
            if let Some(p) = v.get("metaText") {
                t.eq(&format!("{at}: metaText"), &json!(w.meta.lines().last().unwrap_or("")), p);
            }
            if let Some(p) = v.get("yieldPct") {
                let ours = if m.ok + m.ng > 0 { format!("{:.1}%", n(p)) } else { "-".into() };
                t.eq(&format!("{at}: yield"), &json!(m.yield_text()), &json!(ours));
            }
            if let Some(p) = v.get("expectedMs").filter(|_| w.state == "inspecting") {
                t.eq(&format!("{at}: expected"), &json!(w.expected_ms), p);
            }
            let sides: Vec<Value> = m.sides.iter().map(|x| json!([x.name, x.state, x.sub, x.pid, x.picture.as_ref().map_or(0, |p| p.cols()), x.reference])).collect();
            t.eq(&format!("{at}: sides"), &json!(sides), &step["sides"]);
            let faults: Vec<Value> = m.faults.iter().map(|f| json!([f.name, f.side, f.value, f.limit, f.margin, boxed(f.at), f.pid])).collect();
            t.eq(&format!("{at}: faults"), &json!(faults), &step["faults"]);
            let goods: Vec<Value> = m.goods.iter().map(|g| json!([g.name, g.at, g.pid])).collect();
            t.eq(&format!("{at}: goods"), &json!(goods), &step["goods"]);
        }
    }
    t.end("Inspect view");
}

#[test]
fn places() {
    let mut t = Tally::default();
    let d = read("places.json");
    let near = |a: f64| (a * 1e6).round() / 1e6;
    for c in list(&d["columns"]) {
        t.eq(&format!("columns {c}"), &json!(stage::best_columns(n(&c[0]) as usize, n(&c[1]), n(&c[2]), 1.5)), &c[3]);
    }
    for c in list(&d["track"]) {
        let (one, shift) = stage::track(n(&c[0]) as usize, n(&c[1]), n(&c[2]) as usize, n(&c[3]));
        t.eq(&format!("track {c}"), &json!([one, near(shift)]), &json!([n(&c[4]), near(n(&c[5]))]));
    }
    for c in list(&d["tags"]) {
        let boxes: Vec<_> = list(&c[0]).iter().map(|b| [0, 1, 2, 3].map(|i| n(&b[i]))).collect();
        let tags: Vec<_> = list(&c[0]).iter().map(|b| (n(&b[4]), 20.0)).collect();
        let ours: Vec<_> = stage::arrange(&boxes, &tags).iter().map(|p| format!("{p:?}").to_lowercase()).collect();
        t.eq("tags", &json!(ours), &c[1]);
    }
    for c in list(&d["zoom"]) {
        let z = stage::zoom_to([0, 1, 2, 3].map(|i| n(&c[0][i])), (n(&c[1]), n(&c[2])));
        t.eq(&format!("zoom {c}"), &json!(z.map(near)), &json!([0, 1, 2].map(|i| near(n(&c[3][i])))));
    }
    t.end("places");
}

#[test]
fn colours() {
    let mut t = Tally::default();
    let d = read("tokens.json");
    for (mode, dark) in [("light", false), ("dark", true)] {
        for (name, c) in tokens::tokens(dark) {
            let hex = if c.alpha() == 255 { format!("#{:02X}{:02X}{:02X}", c.red(), c.green(), c.blue()) } else { format!("#{:02X}{:02X}{:02X}{:02X}", c.alpha(), c.red(), c.green(), c.blue()) };
            t.eq(&format!("{mode} {name}"), &json!(hex), &d[mode][name]);
        }
    }
    t.end("colours");
}

/// Python's entries that are not ported: the user's decisions (no classic
/// editor, nothing that writes Python), and those of windows inside a window.
const GONE: [&str; 9] = ["Export Job File (Python)...", "Export job file (Python)...", "Classic editor", "Next window", "Previous window", "Tabbed documents",
                         "Cascade", "Tile", "Toolbox"];
fn python_rows(rows: &Value) -> Vec<Value> {
    let mut out: Vec<Value> = vec![];
    let mut cut = false;
    for r in list(rows) {
        if GONE.contains(&r["text"].as_str().unwrap_or("")) {
            cut = true;
            continue;
        }
        // the line after an entry that is gone would stand beside another
        if r == "-" && cut && out.last().is_none_or(|l| l == "-") {
            continue;
        }
        cut &= r == "-";
        out.push(if r == "-" { r.clone() } else {
            json!({"text": r["text"].as_str().unwrap().trim_end(), "on": r["on"], "checked": r["checked"] == true,
                   "rows": if r["rows"].is_null() { Value::Null } else { json!(python_rows(&r["rows"])) }})
        });
    }
    while out.last().is_some_and(|l| l == "-") && cut {
        out.pop();
    }
    out
}
fn our_rows(all: &[actions::Row], under: &str) -> Vec<Value> {
    all.iter().filter(|r| r.under == under).map(|r| if r.separator { json!("-") } else {
        json!({"text": if r.keys.is_empty() { r.text.clone() } else { format!("{}   ({})", r.text, r.keys) }, "on": r.enabled, "checked": r.checked,
               "rows": if r.submenu { json!(our_rows(all, r.id)) } else { Value::Null }})
    }).collect()
}

/// The one entry that Python does not have: last, and always on.
fn about(rows: &mut Vec<Value>) {
    assert_eq!(rows.pop(), Some(json!({"text": "About Vision Station", "on": true, "checked": false, "rows": null})));
}

#[test]
fn commands() {
    let mut t = Tally::default();
    let d = read("commands.json");
    let project = State { job_app: true, sidebar: true, queue: true, theme: "light".into(), ..Default::default() };
    let advanced = State { advanced: true, ..project.clone() };
    let training = State { training: true, ..advanced.clone() };
    let states = HashMap::from([
        ("empty", State { job_app: false, ..project.clone() }),
        ("teach", State { teach: true, ..training.clone() }),
        ("operator-advanced", State { operator: true, ..training.clone() }),
        ("operator", State { operator: true, training: true, sidebar: false, ..project.clone() }),
        ("left", State { training: true, sidebar: false, unlocked: true, ..project.clone() }),   // the sidebar stands aside
        ("training", training), ("advanced", advanced), ("project", project),
    ]);
    for (name, st) in &states {
        let p = &d[*name];
        // the tab strip and the menus are there, hidden, in the simple view too
        let bar = actions::menu_bar(st);
        for m in list(&p["menus"]) {
            let title = s(&m[0]);
            let id = bar.iter().find(|r| r.text == title && r.under.is_empty()).map_or("", |r| r.id);
            let (mut ours, mut python) = (our_rows(&bar, id), python_rows(&m[1]));
            if title == "Help" {
                about(&mut ours);
            }
            for r in ours.iter_mut().chain(&mut python).filter(|r| r["text"] == "Theme") {
                r["on"] = json!(true);               // the entry itself opens; its rows are locked
                for (i, x) in r["rows"].as_array_mut().unwrap().iter_mut().enumerate() {
                    x["checked"] = json!(i);         // the recorder sets the theme past the setting
                }
            }
            t.eq(&format!("{name}: {title}"), &json!(ours), &json!(python));
        }
        let mut more = our_rows(&actions::more(st), "");
        about(&mut more);
        t.eq(&format!("{name}: More"), &json!(more), &json!(python_rows(&p["more"])));
        let run: Vec<Value> = actions::run_menu(st).iter().map(|r| json!([r.text, r.enabled, r.checked])).collect();
        let theirs: Vec<Value> = list(&p["run"]).iter().map(|r| json!([r[0], r[1], r[2]])).collect();
        t.eq(&format!("{name}: Run's menu"), &json!(run), &json!(theirs));
        let teach = if st.training { actions::TEACH_ON } else { actions::TEACH_OFF };
        t.eq(&format!("{name}: teaching's hint"), &json!(teach), &p["run"][1][3]);
        // Run's hint loses its key in Python once its mode was changed
        let bare = |x: &str| x.trim_end_matches("   (F5)").to_string();
        let ours: Vec<Value> = actions::bar(st).iter().map(|b| json!([b.text, b.enabled, b.checked, if b.id == "run" { bare(b.tip) } else { b.tip.into() }])).collect();
        let python: Vec<Value> = list(&p["bar"]).iter().map(|b| json!([b[0], b[1], b[2], bare(b[3].as_str().unwrap())])).collect();
        t.eq(&format!("{name}: command bar"), &json!(ours), &json!(python));
        let build = if st.operator { actions::BUILD_LOCKED } else { actions::MODE_TIPS[1] };
        let modes = json!({"run": ["Run", true, actions::MODE_TIPS[0]], "build": ["Build", !st.operator, build], "history": ["History", true, actions::MODE_TIPS[2]]});
        t.eq(&format!("{name}: views"), &modes, &p["modes"]);
        if let Some(m) = p.get("job_menu") {
            let job = (*name != "empty").then(actions::Job::default);
            let ours = if st.operator { Value::Null } else { json!(our_rows(&actions::job_menu(st, job.as_ref()), "")) };
            t.eq(&format!("{name}: a job's menu"), &ours, &if m.is_null() { Value::Null } else { json!(python_rows(m)) });
        }
    }
    t.eq("Getting started", &json!(actions::GETTING_STARTED), &d["texts"]["Getting started"]);
    t.eq("Keyboard shortcuts", &json!(actions::SHORTCUTS), &d["texts"]["Keyboard shortcuts"]);
    // every line of it is in the window's rows
    let words: usize = shortcut_rows().iter().map(|r| format!("{} {}", r.0, r.1).split_whitespace().count()).sum();
    t.eq("its words", &json!(words), &json!(actions::SHORTCUTS.split_whitespace().count()));
    t.end("menus and buttons");
}

/// A job that was taught: Python shows its menu only with a model on the disk.
#[test]
fn taught_job() {
    let st = State { job_app: true, training: true, ..Default::default() };
    let ids = |m: Vec<actions::Row>| m.into_iter().filter(|r| !r.separator).map(|r| (r.id, r.enabled)).collect::<Vec<_>>();
    let j = actions::Job { trained: true, uses_camera: true };
    let m = ids(actions::job_menu(&st, Some(&j)));
    assert_eq!(m[4..7], [("job-teach", true), ("job-live", true), ("job-untrain", true)]);
    assert!(!ids(actions::job_menu(&st, Some(&actions::Job { uses_camera: false, ..j.clone() }))).contains(&("job-live", true)));
    let run = ids(actions::job_menu(&State { running: true, ..st }, Some(&j)));
    assert_eq!(run[4..7], [("job-teach", false), ("job-live", false), ("job-untrain", true)]);
}
