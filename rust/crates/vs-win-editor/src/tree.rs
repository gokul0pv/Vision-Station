//! What the job editor's right column and status bar say: the list of checks
//! with their inputs and outputs, the group bar, the status line, and which
//! pictures its display offers.
use serde_json::Value;
use vs_canvas::display::Record;
use vs_core::py::{g, truthy, Dict};
use vs_core::{schema, terminals};
use vs_engine::py::{float, float_str, rf, str_of};
use vs_station::event::RunResult;
use vs_station::recipe::{self, LAST_INPUT, LAST_OUTPUT, NEXT_INPUT, TEACH};
use vs_station::words::{display_name, find, fmt_ms, friendly, kind_of, label, reasons, text, Tone};
use vs_station::JobNow;

/// The first row: where the pictures come from.
pub const SOURCE: &str = "__source__";

/// One end of a link.
#[derive(Debug, Clone, PartialEq)]
pub struct Terminal {
    pub output: bool,
    pub tool: String,
    pub name: String,
    /// "image", "pose", "feature", "blobs" or "value"
    pub kind: String,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Line {
    /// the check, or SOURCE
    pub id: String,
    /// this row is an input or output of the check above it
    pub terminal: Option<Terminal>,
    pub text: String,
    /// "PASS", "FAIL", "ERROR", "off" or empty
    pub status: String,
    pub time: String,
    pub tip: String,
    /// the check's type, for its icon
    pub ty: String,
    pub tone: Tone,
    pub off: bool,
}

/// Checks as rows, each followed by its terminals. `results`: of the run, or
/// of the teach picture, that is shown.
pub fn lines(tools: &[Value], source: &str, results: &[Value], simple: bool) -> Vec<Line> {
    let end = |id: &str, output, name: &str, kind: &str, text, tip| Line {
        id: id.into(), terminal: Some(Terminal { output, tool: if id == SOURCE { terminals::SOURCE.into() } else { id.into() }, name: name.into(), kind: kind.into() }),
        text, tip, ..Line::default()
    };
    let mut out = vec![
        Line { id: SOURCE.into(), text: "Image Source".into(), tip: source.into(), ..Line::default() },
        end(SOURCE, true, "OutputImage", "image", "[out] OutputImage".into(), String::new()),
    ];
    for t in tools {
        let (id, ty) = (text(t, "id"), text(t, "type"));
        let r = result_of(results, id);
        let status = r.map_or("", |r| text(r, "status"));
        let off = recipe::param(t, "enabled") == Some(&Value::Bool(false));
        let kind = label(ty);
        out.push(Line {
            id: id.into(),
            terminal: None,
            text: if simple { display_name(t) } else { format!("{id}{}", if ty == "align" { "  (fixture)" } else { "" }) },
            status: if off { "off".into() } else { status.to_uppercase() },
            time: r.map_or(String::new(), |r| check_ms(r["ms"].as_f64().unwrap_or(0.0))),
            tip: if simple {
                let more = match r.filter(|_| status != "pass") {
                    Some(r) => friendly(r),
                    None => schema::tables()["labels"][ty][1].as_str().unwrap_or("").into(),
                };
                format!("{kind}  ({id})\n{more}\nF2 renames it, Del removes it")
            } else {
                format!("{kind}\nDouble-click or Enter to edit, F2 to rename, Del to delete")
            },
            ty: ty.into(),
            tone: Tone::of(status),
            off,
        });
        if simple {
            continue;
        }
        for (name, typ, from) in terminals::inputs(t) {
            out.push(end(id, false, &name, &typ, format!("[in]  {name}  <-  {from}"), format!("{typ} input. Drop a matching output here, or right-click to link.")));
        }
        for (name, typ) in terminals::outputs(t, r) {
            let value = r.filter(|_| typ == "value").map(|r| if name == "score" { r.get("score") } else { r.get("values").and_then(|v| v.get(&name)) });
            let value = value.map_or(String::new(), |v| match v {
                Some(v) if v.is_f64() => format!("  = {}", g(v.as_f64().unwrap_or(0.0), 4)),
                v => format!("  = {}", str_of(v.unwrap_or(&Value::Null))),
            });
            out.push(end(id, true, &name, &typ, format!("[out] {name}{value}"), format!("{typ} output. Drag onto a matching input to link it.")));
        }
    }
    out
}
/// "85.3 ms", but "35.9 s".
pub fn check_ms(ms: f64) -> String {
    if ms < 1000.0 { format!("{ms:.1} ms") } else { fmt_ms(ms) }
}
pub fn result_of<'a>(results: &'a [Value], id: &str) -> Option<&'a Value> {
    results.iter().rev().find(|r| text(r, "tool_id") == id)
}
/// Words typed over the list: a check stays when its name or kind has them all.
pub fn matches(line: &Line, typed: &str) -> bool {
    let hay = format!("{} {} {}", line.text, line.id, line.ty).to_lowercase();
    typed.to_lowercase().split_whitespace().all(|w| hay.contains(w))
}

/// A result without the checks deleted since.
pub fn still_there(r: &RunResult, tools: &[Value]) -> Vec<Value> {
    r.tools().iter().filter(|t| find(tools, text(t, "tool_id")).is_some()).cloned().collect()
}

/// What the list says of each check: the last run's results, unless the job
/// was changed since; then what each check gives now, on the teach picture.
/// `edited`: when, on the clock of a run's `timestamp`.
pub fn listed<'a>(last: Option<&'a [Value]>, teach: Option<&'a [Value]>, edited: f64, ran: f64) -> &'a [Value] {
    match teach {
        Some(t) if last.is_none() || edited > ran => t,
        _ => last.unwrap_or(&[]),
    }
}
/// The settings' title and words while no check is chosen.
pub fn none_chosen(simple: bool) -> (&'static str, &'static str) {
    if simple {
        ("Settings", "Click a check in the list, or its box on the picture, to say what it should expect.")
    } else {
        ("Properties", "Select a tool in Layers, or click its region on the image, to edit it here.")
    }
}
pub const SHOW_TEACH: &str = "Show Teach picture";
/// The note over a picture whose boxes only show where the parts were found.
/// `one`: in the tool editor.
pub fn found_note(record: &str, full: bool, one: bool) -> Option<&'static str> {
    (matches!(record, NEXT_INPUT | LAST_INPUT) && !full).then_some(if one {
        "The box shows where this check found its part on this picture. It is drawn and moved on the Teach picture."
    } else {
        "Boxes show where each check found its part on this picture. Checks are drawn and moved on the Teach picture."
    })
}
/// Records whose pixels are the camera picture's.
const FULL_FRAME: [&str; 4] = [TEACH, NEXT_INPUT, LAST_INPUT, LAST_OUTPUT];
/// Their pictures have coordinates of their own.
const GEOMETRY_CHANGING: [&str; 2] = ["affine_transform", "polar_unwrap"];
/// The checks' areas lie on this record's picture as the recipe has them.
/// `tool`: for its own window.
pub fn areas_fit(record: &str, image: Option<&vs_cv::Mat>, job: &JobNow, tool: Option<&Value>) -> bool {
    let reads = tool.and_then(|t| recipe::param(t, "capture")).is_some_and(|c| truthy(Some(c)) && c != "default");
    let result = job.last.as_ref().map_or(&Value::Null, |r| &*r.json);
    FULL_FRAME.contains(&record) && (reads || recipe::regions_fit(record, image, job.reference.as_ref(), result))
        && !(record == LAST_OUTPUT && tool.is_some_and(|t| GEOMETRY_CHANGING.contains(&text(t, "type"))))
}

/// The status bar: colour, words, hint.
pub fn status(verdict: &str, ms: f64, results: &[Value], tools: &[Value], simple: bool) -> (Tone, String, String) {
    let word = if verdict == "PASS" { "Accept" } else { "Reject" };
    let (sep, why) = if simple {
        let r = serde_json::json!({ "tools": results });
        ("   \u{b7}   ", reasons(&r, tools))
    } else {
        (", ", results.iter().filter(|t| text(t, "status") != "pass").map(|t| text(t, "tool_id").to_string()).collect())
    };
    let more = match (why.is_empty(), simple) {
        (true, _) => String::new(),
        (_, true) => format!("{sep}{}", why.join(sep)),
        _ => format!("   failed: {}", why.join(sep)),
    };
    (Tone::of(verdict), format!("{word}   {}{more}", fmt_ms(ms)), if simple { why.join("\n") } else { String::new() })
}
pub fn not_run(simple: bool) -> &'static str {
    if simple { "Not run yet - press Run (F5) to test" } else { "not run" }
}

/// The bar over a check's settings when others are of its kind (GroupBar).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Group {
    pub members: Vec<String>,
    pub title: String,
    /// the threshold shown and the words before it; None: they have none
    pub threshold: Option<(f64, String)>,
    /// some read text: they can be taught what they read
    pub reads: bool,
    pub scores: String,
    /// Some(all on, or all off); None: some of them
    pub on: Option<bool>,
}
/// `ids`: the areas selected; else the group of the check `at`.
pub fn group(tools: &[Value], selected: &[String], at: Option<&str>, results: &[Value]) -> Option<Group> {
    let many: Vec<&Value> = if selected.len() > 1 { tools.iter().filter(|t| selected.iter().any(|s| s == text(t, "id"))).collect() } else { vec![] };
    let (members, title) = if many.len() > 1 {
        let n = many.len();
        (many, format!("{n} checks selected"))
    } else {
        let t = find(tools, at?)?;
        let ids = recipe::group_members(at?, tools);
        let m: Vec<&Value> = tools.iter().filter(|t| ids.iter().any(|i| i == text(t, "id"))).collect();
        let title = format!("Group {}  -  {} {} checks", recipe::group_name(t), m.len(), kind_of(t));
        (m, title)
    };
    if members.len() < 2 {
        return None;
    }
    let keyed: Vec<&Value> = members.iter().copied().filter(|t| recipe::threshold_key(text(t, "type")).is_some()).collect();
    let threshold = keyed.first().map(|first| {
        let (key, word) = recipe::threshold_key(text(first, "type")).expect("kept above");
        let usual = if key == "min_score" { 0.65 } else { 0.5 };
        let mut v: Vec<f64> = keyed.iter().map(|t| rf(recipe::param(t, key).map_or(usual, |v| float(v).unwrap_or(usual)), 3)).collect();
        v.sort_by(f64::total_cmp);
        let (lo, hi) = (v[0], v[v.len() - 1]);
        let range = if lo == hi { String::new() } else { format!("  (now {} - {})", float_str(lo), float_str(hi)) };
        (rf(lo.clamp(0.0, 1.0), 2), format!("{word} for all {}{range}", keyed.len()))
    });
    let mut seen: Vec<(f64, &str, bool)> = keyed.iter().filter_map(|t| {
        let r = result_of(results, text(t, "id"))?;
        Some((r["score"].as_f64().unwrap_or(0.0), text(t, "id"), text(r, "status") == "pass"))
    }).collect();
    seen.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
    let failed = seen.iter().filter(|s| !s.2).count();
    let scores = seen.first().map_or(String::new(), |s| {
        format!("Last run: lowest score {:.2} ({}){}", s.0, s.1, if failed > 0 { format!("  -  {failed} failed") } else { String::new() })
    });
    let on = |t: &&Value| recipe::param(t, "enabled") != Some(&Value::Bool(false));
    let n = members.iter().filter(|t| on(t)).count();
    Some(Group {
        members: members.iter().map(|t| text(t, "id").to_string()).collect(),
        title,
        threshold,
        reads: members.iter().any(|t| matches!(text(t, "type"), "ocv" | "ocr")),
        scores,
        on: if n == members.len() { Some(true) } else if n == 0 { Some(false) } else { None },
    })
}

/// The pictures a display offers: the teach picture first, the picture
/// inspected next, what the last run saw and made. `tool`: only its own
/// results, with its diagnostics. `reads`: the check reads another check's
/// output; its records are then that picture, in whose coordinates its region
/// is. `last` is the run without the checks deleted since.
pub fn records(job: &JobNow, tool: Option<&str>, reads: Option<&str>, last: &[Value], teach: &[Value]) -> Vec<Record> {
    let run = job.last.as_deref();
    let own = reads.filter(|r| !r.is_empty() && *r != "default").and_then(|r| run?.images.get(r)).cloned();
    let mut out = vec![];
    let mut current = job.current.clone().or(job.reference.clone());
    if own.is_some() {
        current = own.clone();
    } else if let Some(r) = &job.reference {
        out.push(Record::new(TEACH, Some(r.clone()), teach.to_vec()));
    }
    if current.is_some() {
        out.push(Record::new(NEXT_INPUT, current, vec![]));
    }
    let Some(run) = run else { return out };
    let found: Vec<Value> = last.iter().filter(|t| tool.is_none_or(|id| text(t, "tool_id") == id)).cloned().collect();
    if let Some(seen) = own.or(run.input.clone()) {
        out.push(Record::new(LAST_INPUT, Some(seen), found));
    }
    let Some(tool) = tool else { return out };
    if let Some(made) = run.images.get(tool) {
        out.push(Record::new(LAST_OUTPUT, Some(made.clone()), vec![]));
    }
    let mut more: Vec<_> = run.records.get(tool).into_iter().flatten().collect();
    more.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, m) in more {
        // one name, one place: a later one of the same name replaces it
        match out.iter_mut().find(|r| r.name == *name) {
            Some(r) => *r = Record::new(name, Some(m.clone()), vec![]),
            None => out.push(Record::new(name, Some(m.clone()), vec![])),
        }
    }
    out
}
/// Checks whose output picture later ones can read.
const MAKES_PICTURE: [&str; 4] = ["image_process", "affine_transform", "polar_unwrap", "image_combine"];
/// The pictures a check can read: the camera's and the output of those before it.
pub fn readable(tools: &[Value], id: &str) -> Vec<String> {
    let before = tools.iter().take_while(|t| text(t, "id") != id).filter(|t| MAKES_PICTURE.contains(&text(t, "type")));
    std::iter::once("default".to_string()).chain(before.map(|t| text(t, "id").to_string())).collect()
}
/// The checks whose area can be on the camera's picture: not those that read
/// another check's output.
pub fn on_picture(tools: &[Value]) -> Vec<Value> {
    tools.iter().filter(|t| {
        let from = recipe::param(t, "capture").filter(|c| truthy(Some(c))).map_or("default".into(), str_of);
        find(tools, &from).is_none()
    }).cloned().collect()
}
/// Results by check, for the rules of linking.
pub fn by_id(r: Option<&RunResult>) -> Dict {
    r.map_or(&[][..], RunResult::tools).iter().map(|t| (text(t, "tool_id").to_string(), t.clone())).collect()
}
