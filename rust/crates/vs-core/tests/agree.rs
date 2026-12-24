//! Every case the Python app answered (tools/record_core.py), answered again
//! here. A difference is a bug in the port, never in the recording.
use serde_json::{json, Map, Value};
use vs_core::{barcode as b, board_cycle::*, history::History, schema as s, terminals as t, xml_report as x};

fn st(v: &Value) -> String {
    v.as_str().unwrap_or("").to_string()
}
fn list(v: &Value) -> Vec<String> {
    v.as_array().map_or(vec![], |a| a.iter().map(st).collect())
}
fn dict(v: &Value) -> Map<String, Value> {
    v.as_object().cloned().unwrap_or_default()
}
fn arr(v: &Value) -> Vec<Value> {
    v.as_array().cloned().unwrap_or_default()
}

/// Ok(answer) or Err(message), as the original returned or raised.
fn answer(f: &str, a: &[Value]) -> Result<Value, String> {
    Ok(match f {
        "check" => json!(b::check(&st(&a[0]), &dict(&a[1]))?),
        "pick_code" => json!(b::pick_code(&st(&a[0]), &dict(&a[1]))?),
        "code_from_texts" => json!(b::code_from_texts(&list(&a[0]), &dict(&a[1]))?),
        "code_matches" => json!(b::code_matches(&st(&a[0]), &list(&a[1]), a[2] == json!(true), a[3] == json!(true))),
        "describe" => json!(b::describe(&dict(&a[0]))?),
        "clean" => json!(b::clean(&st(&a[0]))),
        "folder_name" => json!(b::folder_name(&st(&a[0]))),
        "is_auto" => json!(b::is_auto(&dict(&a[0]))),
        "on_button" => json!(b::on_button(&dict(&a[0]))),
        "migrate" => json!(b::migrate(dict(&a[0]))?),
        "result_cfg" => json!(b::result_cfg(&dict(&a[0]), &st(&a[1]), &st(&a[2]))),
        "place_compare_checks" => {
            let mut ts = arr(&a[0]);
            json!([b::place_compare_checks(&mut ts), ts])
        }
        "reads_code" => json!(b::reads_code(&a[0])),
        "link" => {
            let mut ts = arr(&a[0]);
            let r = t::link(&mut ts, &st(&a[1]), &st(&a[2]), &st(&a[3]), &st(&a[4]));
            json!([r.err(), ts])
        }
        "unlink" => {
            let mut ts = arr(&a[0]);
            t::unlink(&mut ts, &st(&a[1]), &st(&a[2]));
            json!([null, ts])
        }
        "rename_references" => {
            let mut ts = arr(&a[0]);
            t::rename_references(&mut ts, &st(&a[1]), &st(&a[2]));
            json!([null, ts])
        }
        "compatible_sources" => json!(t::compatible_sources(&arr(&a[0]), &st(&a[1]), &st(&a[2]), a[3].as_object())),
        "inputs" => json!(t::inputs(&a[0])),
        "outputs" => json!(t::outputs(&a[0], Some(&a[1]))),
        "linkable_params" => json!(t::linkable_params(&a[0])),
        "deletable" => json!(s::deletable(&arr(&a[0]), &list(&a[1]))),
        "defaults" => json!(s::defaults(&st(&a[0]))),
        "help_for" => json!(s::help_for(&st(&a[0]), &st(&a[1]))),
        "xml_file_name" => json!(x::file_name(&st(&a[0]), a[1].as_f64().unwrap())),
        "xml_build" | "xml_render" => {
            let o = usize::from(f == "xml_render");
            let jobs: Vec<_> = arr(&a[o + 2]).iter()
                .map(|j| x::JobLine { name: st(&j["name"]), verdict: st(&j["verdict"]) }).collect();
            let (serial, result, application) = (st(&a[o]), st(&a[o + 1]), st(&a[o + 3]));
            let board = x::Board { serial: &serial, result: &result, jobs: &jobs, application: &application,
                                   when: a[o + 4].as_f64().unwrap() };
            json!(if o == 0 { x::build(&board) } else {
                x::render(&st(&a[0]), &board, &st(&a[6]), &st(&a[7])).map_err(|e| format!("ValueError: {e}"))?
            })
        }
        "board_cycle" => {
            let jobs = (0..a[1].as_u64().unwrap()).map(|i| Job { pid: format!("p{i}"), name: format!("Job {i}") }).collect();
            let mut c = BoardCycle::new(a[0].as_str().map(String::from), jobs);
            json!(arr(&a[2]).iter().map(|op| {
                let pid = st(&op[1]);
                let r = match op[0].as_str().unwrap() {
                    "begin" => json!(c.begin()),
                    "accept" => json!(c.accept(&pid, json!({"verdict": op[2]}), vec!["x".into(), "".into()])),
                    "failed" => json!(c.failed(&pid)),
                    "undo" => json!(c.undo()),
                    _ => { c.cancel_capture(); Value::Null }
                };
                json!([r, c.state_of(&pid), c.done(), c.busy(), c.taken(), c.can_undo(), c.verdict(), c.summary(),
                       c.label(), c.name_of(&pid), c.current().map(|j| j.pid.clone())])
            }).collect::<Vec<_>>())
        }
        "history" => {
            let mut h = History::new(a[0].as_u64().unwrap() as usize);
            let mut now = 0.0;
            json!(arr(&a[1]).iter().enumerate().map(|(i, op)| {
                now += op[2].as_f64().unwrap();
                let label = st(&op[1]);
                let gone = json!([null, ""]);
                let r = match op[0].as_str().unwrap() {
                    "push" => { h.push(&label, i, now); Value::Null }
                    "undo" => h.undo(i).map_or(gone, |r| json!(r)),
                    "redo" => h.redo(i).map_or(gone, |r| json!(r)),
                    "mute" => { h.mute(label == "a"); Value::Null }
                    "brk" => { h.break_coalesce(); Value::Null }
                    _ => { h.reset(); Value::Null }
                };
                json!([r, h.can_undo(), h.can_redo(), h.undo_label(), h.redo_label()])
            }).collect::<Vec<_>>())
        }
        other => panic!("no port for {other}"),
    })
}

/// Equal as Python compares: 3 == 3.0; key order counts.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q)),
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.0 == q.0 && same(p.1, q.1))
        }
        _ => a == b,
    }
}

#[test]
fn rust_answers_as_python_did() {
    let file = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/cases/core.jsonl")).unwrap();
    let (mut n, mut bad) = (0, std::collections::BTreeMap::<String, (usize, String)>::new());
    for line in file.lines() {
        let c: Value = serde_json::from_str(line).unwrap();
        let f = st(&c["fn"]);
        let got = answer(&f, c["args"].as_array().unwrap());
        n += 1;
        let ok = match (&got, c.get("err")) {
            (Ok(v), None) => same(v, &c["ok"]),
            (Err(e), Some(kind)) => e.split(':').next() == kind.as_str(),
            _ => false,
        };
        if !ok {
            let e = bad.entry(f).or_insert((0, format!("args {}\n  python {}{}\n  rust   {got:?}", c["args"], c["ok"], c["err"])));
            e.0 += 1;
        }
    }
    assert!(n > 10_000, "only {n} cases");
    for (f, (k, first)) in &bad {
        println!("{f}: {k} differ, first:\n  {}", first.chars().take(1500).collect::<String>());
    }
    println!("{n} cases, {} differ", bad.values().map(|b| b.0).sum::<usize>());
    assert!(bad.is_empty());
}
