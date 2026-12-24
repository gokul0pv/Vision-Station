//! Every check's settings, labels and help. The tables are exported from
//! `core/schema.py` by `tools/export_schema.py`, never typed by hand.
use crate::py::Dict;
use serde_json::{json, Value};
use std::sync::OnceLock;

pub fn tables() -> &'static Value {
    static T: OnceLock<Value> = OnceLock::new();
    T.get_or_init(|| {
        // INFALLIBLE: the file is compiled in and parsed by the tests
        serde_json::from_str(include_str!("../data/schema.json")).expect("schema.json")
    })
}

/// Rows of a check: [key, label, kind, default, extra].
pub fn rows(tool_type: &str) -> &'static [Value] {
    tables()["schema"].get(tool_type).and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

pub fn defaults(tool_type: &str) -> Dict {
    let mut d = Dict::new();
    for (k, v) in [
        ("enabled", json!(true)),
        ("critical", json!(true)),
        ("angle", json!(0.0)),
        ("shape", json!("rect")),
        ("capture", json!("default")),
    ] {
        d.insert(k.into(), v);
    }
    for r in rows(tool_type) {
        d.insert(r[0].as_str().unwrap_or("").into(), r[3].clone());
    }
    d
}

/// `ids` without the job's fixture (its first check of a fixed type).
pub fn deletable(tools: &[Value], ids: &[String]) -> Vec<String> {
    let fixed_types = tables()["fixed_types"].as_array();
    let fixed = tools
        .iter()
        .find(|t| fixed_types.is_some_and(|f| t.get("type").is_some_and(|x| f.contains(x))))
        .and_then(|t| t.get("id"))
        .and_then(Value::as_str);
    ids.iter().filter(|i| Some(i.as_str()) != fixed).cloned().collect()
}

pub fn help_for(tool_type: &str, key: &str) -> &'static str {
    let rows = tables()["help"].as_array().map_or(&[][..], Vec::as_slice);
    let find = |ty: Option<&str>| {
        rows.iter()
            .find(|r| r[0].as_str() == ty && r[1].as_str() == Some(key))
            .and_then(|r| r[2].as_str())
            .filter(|s| !s.is_empty())
    };
    find(Some(tool_type)).or_else(|| find(None)).unwrap_or("")
}
