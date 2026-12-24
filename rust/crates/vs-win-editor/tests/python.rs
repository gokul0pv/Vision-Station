//! Rows, words and entries against the Python windows' own
//! (tools/record_win_editor.py; more.jsonl: tools/record_win_editor_more.py,
//! cases added because planted bugs went unnoticed).
use serde_json::{json, Value};
use std::path::PathBuf;
use vs_core::py::equal;
use vs_win_editor::sheet::{Field, Sheet, MORE, SHAPES};

fn rows(file: &str, kind: &str) -> Vec<Value> {
    let own = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.check/win-editor");
    let dir = std::env::var_os("VS_EDITOR_CASES").map_or(own.into(), PathBuf::from);
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).expect("run tools/record_win_editor.py and tools/record_win_editor_more.py");
    let all = read(file) + &read("more.jsonl");
    let v: Vec<Value> = all.lines().map(|l| serde_json::from_str(l).unwrap()).filter(|r: &Value| r["kind"] == kind).collect();
    assert!(!v.is_empty(), "nothing recorded for {kind}");
    v
}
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
            let c: String = case.to_string().chars().take(500).collect();
            self.bad.push(format!("{what}\n  rust   {mine}\n  python {python}\n  case   {c}"));
        }
    }
    fn done(self, what: &str) {
        println!("{what}: {} compared, {} differ", self.n, self.bad.len());
        assert!(self.bad.is_empty(), "{} of {} differ\n{}", self.bad.len(), self.n, self.bad.iter().take(5).cloned().collect::<Vec<_>>().join("\n"));
    }
}
/// The same in the job file too: 5, 5.0 and true are three things there, and
/// the settings keep their order.
fn written(v: &Value) -> String {
    match v {
        Value::Object(o) => o.iter().map(|(k, v)| format!("{k}: {}, ", written(v))).collect(),
        Value::Array(a) => format!("[{}]", a.iter().map(written).collect::<Vec<_>>().join(", ")),
        v => v.to_string(),
    }
}
fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}
fn st(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}

fn shown(s: &Sheet) -> Value {
    let rows: Vec<Value> = s.rows().iter().map(|r| {
        let mut d = json!({"enabled": r.enabled, "tip": r.tip, "label": r.label, "help": r.help});
        let more = match &r.field {
            Field::Check { text, on } => json!({"is_": "check", "text": text, "on": on}),
            Field::Number { value, min, max, step, decimals } => json!({"is_": "number", "value": value, "min": min, "max": max, "step": step, "decimals": decimals}),
            Field::Choice { choices, index } => json!({"is_": "choice", "choices": choices, "index": index}),
            Field::Text { text, placeholder, problem } => {
                d["tip"] = json!(problem);
                json!({"is_": "text", "text": text, "placeholder": placeholder, "bad": !problem.is_empty()})
            }
            Field::Link(text) => json!({"is_": "link", "text": text}),
        };
        d.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        d
    }).collect();
    let r = &s.region;
    let capture = if r.captures.is_empty() { -1 } else { r.capture as i64 };
    json!({"title": s.title, "about": s.about, "rows": rows, "readings": s.readings,
           "region": {"roi": r.roi, "angle": r.angle, "shape": r.shape, "captures": r.captures, "capture": capture}})
}

#[test]
fn property_sheets_are_pythons() {
    let mut t = Tally::default();
    let mut types = std::collections::BTreeSet::new();
    for c in rows("sheet.jsonl", "sheet") {
        types.insert(st(&c["tool"]["type"]).to_string());
        let mut s = Sheet::default();
        (s.simple, s.show_all) = (c["simple"] == true, c["show_all"] == true);
        s.set_recipe(list(&c["recipe"]));
        s.set_captures(list(&c["captures"]).iter().map(|v| st(v).into()).collect());
        s.load(Some(&c["tool"]), 0);
        if !c["result"].is_null() {
            s.show_result(Some(&c["result"]));
        }
        let was = t.bad.len();
        t.eq("first", &c, shown(&s), &c["first"]);
        for (i, e) in list(&c["edits"]).iter().enumerate() {
            if t.bad.len() > was {
                break;      // what follows would only repeat it
            }
            let v = &e["value"];
            let changed = if let Some(what) = e["region"].as_str() {
                s.typed(|r| match what {
                    "x" => r.roi[0] = v.as_i64().unwrap(),
                    "w" => r.roi[2] = v.as_i64().unwrap(),
                    "angle" => r.angle = v.as_f64().unwrap(),
                    "shape" => r.shape = v.as_u64().unwrap() as usize,
                    _ => r.capture = v.as_u64().unwrap() as usize,
                })
            } else {
                let row = s.rows()[e["row"].as_u64().unwrap() as usize].clone();
                match row.field {
                    Field::Check { .. } => s.toggle(&row.key, v == true),
                    Field::Number { .. } => s.number(&row.key, v.as_f64().unwrap()),
                    Field::Choice { .. } => s.choose(&row.key, v.as_u64().unwrap() as usize),
                    Field::Text { .. } => s.enter(&row.key, st(v)),
                    Field::Link(_) => {
                        assert_eq!(row.key, MORE);
                        s.toggle_all();
                        false
                    }
                }
            };
            let step = json!({"n": i, "edit": e, "tool": c["tool"]});
            t.eq("changed", &step, changed, &e["changed"]);
            t.eq("params", &step, s.params(), &e["params"]);
            t.eq("params as written", &step, written(&s.params().into()), &json!(written(&e["params"])));
            t.eq("sheet", &step, shown(&s), &e["sheet"]);
        }
    }
    println!("{} types", types.len());
    for c in rows("sheet.jsonl", "empty") {
        let mut s = Sheet::default();
        s.load(None, c["many"].as_u64().unwrap() as usize);
        t.eq("title", &c, json!([s.title, s.about]), &json!([c["sheet"]["title"], c["sheet"]["about"]]));
    }
    assert_eq!(SHAPES.len(), 3);
    t.done("property sheets");
}

// -------------------------------------------------------- the windows' own words
use std::sync::Arc;
use vs_canvas::Canvas;
use vs_cv::Mat;
use vs_station::{JobNow, RunResult, Tone};
use vs_station::recipe::TEACH;
use vs_win_editor::{ai, dialogs, guide, tool, tree};

fn plain(w: usize, h: usize, v: u8) -> Mat {
    Mat::from_slice::<u8>(h, w, 3, &vec![v; w * h * 3])
}
/// A recorded result with small pictures in the places it had some.
/// A check's own pictures come unsorted: the list sorts them.
fn run(v: &Value, reference: &Mat) -> Option<Arc<RunResult>> {
    let mut json = v.as_object()?.clone();
    let keys = |v: &Value| v.as_object().into_iter().flatten().map(|x| (x.0.clone(), x.1.clone())).collect::<Vec<_>>();
    let images = keys(&json["images"]).into_iter().map(|(k, _)| (k, plain(12, 10, 0))).collect();
    let records = keys(&json["records"]).into_iter().map(|(k, n)| (k, list(&n).iter().rev().map(|n| (st(n).to_string(), plain(9, 8, 0))).collect())).collect();
    let input = match st(&json["input_image"]) { "same" => Some(reference.clone()), "other" => Some(plain(160, 120, 155)), _ => None };
    for k in ["images", "records", "input_image"] {
        json.shift_remove(k);
    }
    Some(Arc::new(RunResult { json: Arc::new(Value::Object(json)), input, images, records }))
}
fn job(c: &Value) -> JobNow {
    let reference = plain(160, 120, 100);
    JobNow {
        pid: "app/side".into(), name: st(&c["name"]).into(), folder: "/nowhere".into(), spec: Arc::new(json!({"tools": c["tools"]}).as_object().unwrap().clone()),
        dirty: c["dirty"] == true, last: run(&c["result"], &reference), preview: run(c.get("preview").unwrap_or(&Value::Null), &reference),
        source: json!({}), source_text: st(&c["source"]).into(), current: None, trained: false, reference: Some(reference),
    }
}
fn records(v: &[vs_canvas::display::Record]) -> Value {
    json!(v.iter().map(|r| json!([r.name, r.results.len()])).collect::<Vec<_>>())
}
fn areas(tools: &[Value]) -> Vec<String> {
    let mut c = Canvas::new();
    c.set_image(Some(&plain(160, 120, 0)), false);
    c.sync_regions(tools, None);
    c.regions().iter().map(|r| r.tool_id.clone()).collect()
}
/// With the words of its button.
fn note(n: Option<&str>) -> Value {
    n.map_or(json!([]), |n| json!([n, tree::SHOW_TEACH]))
}
fn sorted(v: &Value) -> Value {
    let mut v: Vec<&str> = list(v).iter().map(st).collect();
    v.sort();
    json!(v)
}

#[test]
fn job_editors_say_what_pythons_do() {
    let mut t = Tally::default();
    for c in rows("editor.jsonl", "job") {
        let j = job(&c);
        let tools = list(&c["tools"]);
        let simple = c["simple"] == true;
        let pick = c["pick"].as_str();
        let last = j.last.as_ref().map(|r| tree::still_there(r, tools));
        let teach = j.preview.as_ref().map(|r| tree::still_there(r, tools));
        let edited = if c["edited"] == true { 200.0 } else { 0.0 };
        let listed = tree::listed(last.as_deref(), teach.as_deref(), edited, 100.0);

        // the list
        let typed = if tools.len() >= 6 { st(&c["filter"]) } else { "" };
        let lines = tree::lines(tools, &j.source_text, listed, simple);
        t.eq("rows", &c, lines.len(), &json!(list(&c["tree"]).len()));
        let mut hidden = false;
        for (l, p) in lines.iter().zip(list(&c["tree"])) {
            if l.terminal.is_none() {
                hidden = l.id != tree::SOURCE && !tree::matches(l, typed);
            }
            let end = l.terminal.as_ref().map(|e| json!([if e.output { "out" } else { "in" }, e.tool, e.name, e.kind]));
            let mine = json!({"text": l.text, "status": l.status, "time": l.time, "tip": l.tip, "id": if end.is_some() { Value::Null } else { json!(l.id) },
                              "type": if l.ty.is_empty() { Value::Null } else { json!(l.ty) }, "hidden": hidden && end.is_none(), "term": end});
            // Python filters by words typed while the box itself is not shown
            let mut p = p.clone();
            if tools.len() < 6 && end.is_none() {
                p["hidden"] = json!(false);
            }
            t.eq("row", &c, mine, &p);
        }
        t.eq("search shown", &c, tools.len() >= 6, &c["search"]);
        t.eq("title", &c, format!("Job: {}{}", j.name, if j.dirty { " *" } else { "" }), &c["title"]);

        // the status bar
        let (tone, said, tip) = match &j.last {
            Some(r) => tree::status(r.text("verdict"), r.total_ms(), last.as_deref().unwrap(), tools, simple),
            None => (Tone::Idle, tree::not_run(simple).into(), String::new()),
        };
        t.eq("status", &c, json!([said, tip]), &c["status"]);
        t.eq("dot", &c, tone == Tone::Idle, &json!(st(&c["dot"]).contains(st(&c["idle"]))));

        // settings: title and words
        let mut s = Sheet::default();
        s.simple = simple;
        s.set_recipe(tools);
        let shown = match pick {
            Some(id) => {
                s.load(vs_station::words::find(tools, id), 0);
                (s.title.clone(), s.about.clone())
            }
            None => { let n = tree::none_chosen(simple); (n.0.into(), n.1.into()) }
        };
        t.eq("header", &c, json!([shown.0, shown.1]), &json!([c["header"], c["about"]]));

        // the group's bar
        if pick.is_some() {
            let many: Vec<String> = list(&c["many"]).iter().map(|v| st(v).into()).collect();
            let g = tree::group(tools, &many, pick, last.as_deref().unwrap_or(&[])).map(|g| json!({
                "title": g.title, "thr": g.threshold.map(|(v, l)| json!([v, l])), "teach": g.reads, "scores": g.scores,
                "on": g.on.map(i32::from), "members": g.members}));
            t.eq("group", &c, json!(g), &c["group"]);
        }
        if simple {
            let g = guide::guide(tools, j.last.is_some(), j.dirty);
            let mine = json!({"title": g.title, "steps": g.steps.iter().map(|s| json!([s.text, s.state])).collect::<Vec<_>>(), "hint": g.hint, "action": g.action.map(|a| json!([a.0, a.1]))});
            t.eq("guide", &c, mine, &c["guide"]);
        }

        // the pictures and the areas on the one shown
        let r = tree::records(&j, pick, None, last.as_deref().unwrap_or(&[]), teach.as_deref().unwrap_or(&[]));
        t.eq("records", &c, records(&r), &c["records"]);
        let rec = st(&c["record"]);
        let img = r.iter().find(|r| r.name == rec).and_then(|r| r.image.clone());
        let full = tree::areas_fit(rec, img.as_ref(), &j, None);
        t.eq("editable", &c, full, &c["editable"]);
        let on = if full { areas(&tree::on_picture(tools)) } else { vec![] };
        t.eq("areas", &c, sorted(&json!(on)), &c["regions"]);
        t.eq("note", &c, note(tree::found_note(rec, full, false)), &c["note"]);
    }
    t.done("job editor");
}

#[test]
fn tool_editors_say_what_pythons_do() {
    let mut t = Tally::default();
    for c in rows("editor.jsonl", "tool") {
        let j = job(&c);
        let (tools, id) = (list(&c["tools"]), st(&c["id"]));
        let me = vs_station::words::find(tools, id).unwrap();
        let ty = st(&me["type"]);
        let all = j.last.as_ref().map_or(vec![], |r| r.tools().to_vec());
        let r = tree::result_of(&all, id);
        t.eq("title", &c, format!("{id}  \u{b7}  {}", vs_station::words::label(ty)), &c["title"]);
        let (_, said, time) = tool::status(r, j.last.as_ref().map_or(0.0, |r| r.total_ms()));
        t.eq("status", &c, json!([said, time]), &json!([c["status"], c["time"]]));
        let reads = me["params"]["capture"].as_str();
        let recs = tree::records(&j, Some(id), reads, &all, &[]);
        t.eq("records", &c, records(&recs), &c["records"]);
        let rec = st(&c["record"]);
        let img = recs.iter().find(|r| r.name == rec).and_then(|r| r.image.clone());
        let full = tree::areas_fit(rec, img.as_ref(), &j, Some(me));
        t.eq("areas", &c, json!(if full { areas(std::slice::from_ref(me)) } else { vec![] }), &c["regions"]);
        t.eq("editable", &c, full && matches!(rec, TEACH | "Current.InputImage"), &c["editable"]);
        t.eq("note", &c, note(tree::found_note(rec, full, true)), &c["note"]);
        let (word, can) = tool::training(ty);
        t.eq("train", &c, json!([word, can]), &c["train"]);
        let mut s = Sheet::default();
        s.set_captures(tree::readable(tools, id));
        s.load(Some(me), 0);
        t.eq("captures", &c, json!(s.region.captures), &c["captures"]);
        s.show_result(r);
        t.eq("readings", &c, json!(s.readings), &c["readings"]);
        t.eq("grid", &c, json!(tool::grid(r)), &c["grid"]);
    }
    for c in rows("editor.jsonl", "members") {
        let tools = list(&c["tools"]);
        let me = vs_station::words::find(tools, st(&c["id"])).unwrap();
        let by = tree::by_id(job(&c).last.as_deref());
        let mine: Vec<Value> = vs_core::terminals::linkable_params(me).iter().map(|(k, l)| {
            let from: Vec<String> = vs_core::terminals::compatible_sources(tools, st(&c["id"]), k, Some(&by)).iter().map(|s| format!("{}.{}", s.0, s.1)).collect();
            json!([format!("{l}   ({k})"), from, if from.is_empty() { dialogs::NO_SOURCE } else { "" }])
        }).collect();
        t.eq("terminals", &c, mine, &c["items"]);
    }
    t.done("tool editor");
}

#[test]
fn posted_items_are_pythons() {
    let mut t = Tally::default();
    for c in rows("editor.jsonl", "posted") {
        let last = c["result"]["tools"].as_array().cloned().unwrap_or_default();
        let posted: Vec<String> = list(&c["posted"]).iter().map(|v| format!("app/side/{}", st(v))).collect();
        let mine: Vec<Value> = vs_station::controller::Postable::of("app/side", list(&c["tools"]), &last, &posted).iter()
            .map(|(id, v)| json!([id, v.iter().any(|p| p.posted), v.iter().map(|p| json!([p.name, p.value, p.posted])).collect::<Vec<_>>()])).collect();
        t.eq("rows", &c, mine, &c["rows"]);
    }
    // the question where the first picture comes from, word for word
    let markup = include_str!("../ui/dialogs.slint");
    for c in rows("editor.jsonl", "source") {
        for v in list(&c["texts"]).iter().chain(list(&c["buttons"])) {
            let words = st(v).replace("<b>", "").replace("</b>", "");
            for part in words.split("<br>").map(str::trim) {
                let part = part.replace(&format!("takes {} more", c["pictures"]), "takes %d more");
                t.eq("words", v, markup.contains(&format!("\"{part}\"")) || dialogs::ADVANCED_NOTE == part, &json!(true));
            }
        }
        t.eq("pictures", &c, vs_engine::training::PICTURES as i64, &c["pictures"]);
    }
    t.done("posted items and the first picture's question");
}

#[test]
fn check_picker_and_captions_are_pythons() {
    let mut t = Tally::default();
    for c in rows("editor.jsonl", "picker") {
        let (typed, adv) = (st(&c["text"]), c["advanced"] == true);
        let q = guide::questions(typed, adv);
        let mine: Vec<Value> = q.iter().map(|q| json!([q.ask, q.about, q.cards.iter().map(|c| json!([c.ty, c.name, c.why])).collect::<Vec<_>>()])).collect();
        t.eq("cards", &c, mine, &c["shown"]);
        t.eq("first", &c, json!(guide::first(&q, typed)), &c["first"]);
    }
    for r in rows("editor.jsonl", "candidate") {
        let c = &r["c"];
        let mut one = vs_engine::light_tuning::Try::default();
        one.level = c["level"].as_f64().unwrap() as i64;
        one.exposure_ms = c["exposure_ms"].as_f64();
        one.mean = c["mean"].as_f64().unwrap();
        one.clip = c["clip"].as_f64().unwrap_or(0.0);
        one.parts_found = c["parts_found"].as_f64().unwrap_or(0.0) as usize;
        for (long, k) in [(false, "short"), (true, "long")] {
            t.eq(k, &r, json!([ai::caption(&one, false, long), ai::caption(&one, true, long)]), &r[k]);
        }
    }
    t.done("picker and captions");
}

#[test]
fn reports_and_the_add_tool_menu_are_pythons() {
    let mut t = Tally::default();
    for (kind, say) in [("tune", tool::tuned as fn(&Value) -> (String, bool)), ("train", tool::trained)] {
        for c in rows("editor.jsonl", kind) {
            let (said, good) = say(&c["report"]);
            t.eq(kind, &c, json!([said, if good { "pass" } else { "warn" }]), &json!([c["said"], c["good"]]));
        }
    }
    for c in rows("editor.jsonl", "alike") {
        t.eq("alike", &c, tool::alike(c["n"].as_u64().unwrap() as usize), &c["said"]);
    }
    for c in rows("editor.jsonl", "menu") {
        let mine: Vec<Value> = guide::catalogue().iter().map(|(g, v)| json!([g, v.iter().map(|c| json!([c.name, c.why])).collect::<Vec<_>>()])).collect();
        t.eq("menu", &c, mine, &c["groups"]);
    }
    t.done("reports and the Add Tool menu");
}
