//! Every tool's inputs and outputs, and the rules for linking them.
//! Port of `core/terminals.py`.
use crate::py::{str_or_empty, truthy, Dict};
use crate::schema;
use serde_json::{json, Value};

pub const SOURCE: &str = "Image Source";
const NOT_LINKABLE: [&str; 13] = [
    "enabled", "critical", "roi", "angle", "shape", "points", "capture", "fixture", "links",
    "model", "first", "second", "source",
];
type Pair = (String, String);

fn typed_output(t: &str) -> Option<(&'static str, &'static str)> {
    Some(match t {
        "image_process" | "affine_transform" | "polar_unwrap" | "image_combine" => {
            ("OutputImage", "image")
        }
        "align" | "fixture_npoint" => ("Pose", "pose"),
        "find_line" | "find_circle" | "intersect" | "fit_shape" | "find_ellipse" | "construct" => {
            ("Feature", "feature")
        }
        "count_blob" => ("Blobs", "blobs"),
        _ => return None,
    })
}

fn ref_params(t: &str) -> &'static [(&'static str, &'static str)] {
    match t {
        "distance" | "intersect" => &[("first", "feature"), ("second", "feature")],
        "color_classify" | "led_glow" | "fit_shape" => &[("source", "blobs")],
        "construct" => &[("first", "feature"), ("second", "feature"), ("third", "feature")],
        _ => &[],
    }
}

fn kind(tool: &Value) -> &str {
    tool.get("type").and_then(Value::as_str).unwrap_or("")
}

fn id(tool: &Value) -> &str {
    tool.get("id").and_then(Value::as_str).unwrap_or("")
}

fn or<'a>(s: &'a str, d: &'a str) -> &'a str {
    if s.is_empty() { d } else { s }
}

/// [(name, type, where it reads from)]
pub fn inputs(tool: &Value) -> Vec<(String, String, String)> {
    let empty = Dict::new();
    let p = tool.get("params").and_then(Value::as_object).unwrap_or(&empty);
    let text = |k: &str| str_or_empty(p.get(k));
    let cap = text("capture");
    let cap = or(&cap, "default");
    let from = if cap == "default" { SOURCE } else { cap };
    let mut out = vec![("InputImage".into(), "image".into(), format!("{from}.OutputImage"))];
    if kind(tool) != "align" || truthy(p.get("fixture")) {
        let fx = text("fixture");
        let label = match or(&fx, "auto") {
            "auto" => "(most recent Locate part)".into(),
            "none" => "(none - image space)".into(),
            f => format!("{f}.Pose"),
        };
        out.push(("Fixture".into(), "pose".into(), label));
    }
    for (name, typ) in ref_params(kind(tool)) {
        let r = text(name);
        let label = if *typ == "feature" { "Feature" } else { "Blobs" };
        let src = if r.is_empty() { "(not linked)".into() } else { format!("{r}.{label}") };
        out.push((name.to_string(), typ.to_string(), src));
    }
    for (param, r) in p.get("links").and_then(Value::as_object).into_iter().flatten() {
        out.push((param.clone(), "value".into(), r.as_str().unwrap_or("").into()));
    }
    out
}

/// Typed outputs, then the numbers the last run produced.
pub fn outputs(tool: &Value, result: Option<&Value>) -> Vec<Pair> {
    let mut out: Vec<Pair> =
        typed_output(kind(tool)).into_iter().map(|(n, t)| (n.into(), t.into())).collect();
    if truthy(result) {
        out.push(("score".into(), "value".into()));
        let values = result.and_then(|r| r.get("values")).and_then(Value::as_object);
        for (k, v) in values.into_iter().flatten() {
            if v.is_number() {
                out.push((k.clone(), "value".into()));
            }
        }
    }
    out
}

/// Numeric settings another tool's number may drive: (key, label).
pub fn linkable_params(tool: &Value) -> Vec<Pair> {
    let text = |v: &Value| v.as_str().unwrap_or("").to_string();
    schema::rows(kind(tool))
        .iter()
        .filter(|r| matches!(r[2].as_str(), Some("int" | "float")))
        .map(|r| (text(&r[0]), text(&r[1])))
        .filter(|(k, _)| !NOT_LINKABLE.contains(&k.as_str()))
        .collect()
}

fn input_type(tool: &Value, name: &str) -> Option<String> {
    inputs(tool).into_iter().find(|i| i.0 == name).map(|i| i.1).or_else(|| {
        linkable_params(tool).iter().any(|p| p.0 == name).then(|| "value".to_string())
    })
}

fn index(tools: &[Value], tid: &str) -> Option<usize> {
    tools.iter().position(|t| id(t) == tid)
}

fn params(tool: &mut Value) -> Option<&mut Dict> {
    tool.as_object_mut()?.entry("params").or_insert_with(|| json!({})).as_object_mut()
}

fn a(typ: &str) -> &str {
    match typ {
        "image" => "an image",
        "pose" => "a fixture",
        "feature" => "a feature",
        "blobs" => "a set of blobs",
        "value" => "a value",
        t => t,
    }
}

/// Connect src.output to dst.input. Err says why not; the recipe is only
/// changed on success.
pub fn link(tools: &mut [Value], dst: &str, input: &str, src: &str, output: &str)
    -> Result<(), String> {
    let di = index(tools, dst).ok_or_else(|| format!("no tool {dst}"))?;
    let want =
        input_type(&tools[di], input).ok_or_else(|| format!("{dst} has no input {input}"))?;
    if src == SOURCE {
        if want != "image" || output != "OutputImage" {
            return Err("the Image Source only provides an image".into());
        }
        if let Some(p) = params(&mut tools[di]) {
            p.insert("capture".into(), json!("default"));
        }
        return Ok(());
    }
    let si = index(tools, src).ok_or_else(|| format!("no tool {src}"))?;
    if si >= di {
        return Err(format!(
            "{src} runs after {dst}, so its {output} does not exist yet when {dst} runs - \
             move it earlier first"
        ));
    }
    let typ = typed_output(kind(&tools[si])).filter(|o| o.0 == output).map_or("value", |o| o.1);
    if typ != want {
        return Err(format!("{src}.{output} is {}; {dst}.{input} needs {}", a(typ), a(&want)));
    }
    let Some(p) = params(&mut tools[di]) else { return Ok(()) };
    match want.as_str() {
        "image" => p.insert("capture".into(), json!(src)),
        "pose" => p.insert("fixture".into(), json!(src)),
        "feature" | "blobs" => p.insert(input.into(), json!(src)),
        _ => p
            .entry("links")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .and_then(|l| l.insert(input.into(), json!(format!("{src}.{output}")))),
    };
    Ok(())
}

/// Back to the default: the Image Source, the automatic fixture, a fixed setting.
pub fn unlink(tools: &mut [Value], dst: &str, input: &str) {
    let Some(di) = index(tools, dst) else { return };
    let Some(p) = params(&mut tools[di]) else { return };
    match input {
        "InputImage" => drop(p.insert("capture".into(), json!("default"))),
        "Fixture" => drop(p.insert("fixture".into(), json!("auto"))),
        "first" | "second" | "source" => drop(p.insert(input.into(), json!(""))),
        _ => {
            if let Some(l) = p.get_mut("links").and_then(Value::as_object_mut) {
                l.shift_remove(input);
            }
            if !truthy(p.get("links")) {
                p.shift_remove("links");
            }
        }
    }
}

/// Every (tool id, output) that may feed this input, earliest first.
pub fn compatible_sources(tools: &[Value], dst: &str, input: &str, results: Option<&Dict>)
    -> Vec<Pair> {
    let Some(di) = index(tools, dst) else { return vec![] };
    let want = input_type(&tools[di], input);
    let mut out = vec![];
    if want.as_deref() == Some("image") {
        out.push((SOURCE.into(), "OutputImage".into()));
    }
    for t in &tools[..di] {
        for (name, typ) in outputs(t, results.and_then(|r| r.get(id(t)))) {
            if Some(&typ) == want.as_ref() {
                out.push((id(t).into(), name));
            }
        }
    }
    out
}

/// Keep every link pointing at a renamed tool.
pub fn rename_references(tools: &mut [Value], old: &str, new: &str) {
    for t in tools {
        let Some(p) = t.get_mut("params").and_then(Value::as_object_mut) else { continue };
        for key in ["capture", "fixture", "first", "second", "source"] {
            if p.get(key).and_then(Value::as_str) == Some(old) {
                p.insert(key.into(), json!(new));
            }
        }
        for r in p.get_mut("links").and_then(Value::as_object_mut).into_iter().flatten() {
            let rest = r.1.as_str().and_then(|s| s.split_once('.')).filter(|s| s.0 == old);
            if let Some(rest) = rest.map(|s| format!("{new}.{}", s.1)) {
                *r.1 = json!(rest);
            }
        }
    }
}
