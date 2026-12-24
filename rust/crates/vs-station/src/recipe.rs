//! What the editors do to a job's recipe, without the editors: names of
//! changes, regions drawn and moved, checks taught from the good part, groups.
use crate::words::{find, text};
use serde_json::{json, Value};
use std::path::Path;
use std::time::SystemTime;
use vs_core::py::{equal, is_space, strip, truthy, Dict};
use vs_core::schema::defaults;
use vs_cv::Mat;
use vs_engine::base::Ctx;
use vs_engine::calibration::Lens;
use vs_engine::py::{float, rf, str_of};
use vs_engine::{scale, tools, Tool};

/// More checks than this: the Run view labels only the failures.
pub const RUN_VIEW_ALL_TAGS: usize = 12;
/// Checks with no region of their own, or none that is drawn: added at once.
pub const NO_REGION: [&str; 8] = ["distance", "image_process", "data_analysis", "results_analysis", "intersect", "construct",
                                  "fixture_npoint", "calibrate_npoint"];
/// Offered on a box just drawn, most used first.
pub const QUICK_CHECKS: [&str; 8] = ["presence", "ocv", "ocr", "code_read", "count_template", "measure_length", "color_match", "defect_diff"];

pub fn tools_of(spec: &Dict) -> &[Value] {
    spec.get("tools").and_then(Value::as_array).map_or(&[], Vec::as_slice)
}
pub fn tools_mut(spec: &mut Dict) -> &mut Vec<Value> {
    let t = spec.entry("tools").or_insert_with(|| json!([]));
    if !t.is_array() {
        *t = json!([]);
    }
    t.as_array_mut().expect("just made a list")
}
/// A check's settings, made when it has none.
pub fn params(tool: &mut Value) -> &mut Dict {
    if !tool["params"].is_object() {
        tool["params"] = json!({});
    }
    tool["params"].as_object_mut().expect("just made")
}
pub fn param<'a>(tool: &'a Value, k: &str) -> Option<&'a Value> {
    tool.get("params")?.get(k)
}
pub(crate) fn num(v: Option<&Value>) -> f64 {
    v.filter(|v| truthy(Some(v))).and_then(|v| float(v).ok()).unwrap_or(0.0)
}

pub fn tags_only_failures(checks: usize, results: &Dict) -> bool {
    checks > RUN_VIEW_ALL_TAGS && !truthy(results.get("ok_tags"))
}

/// Python's `==` of two recipes: 1 is 1.0, the order of the keys is nothing.
pub fn same(a: &Dict, b: &Dict) -> bool {
    a.len() == b.len() && a.iter().all(|(k, v)| b.get(k).is_some_and(|w| equal(v, w)))
}
/// A short name for what changed, for Undo and Redo.
pub fn describe_change(old: &Dict, new: &Dict) -> String {
    let (old, new) = (tools_of(old), tools_of(new));
    let ids = |t: &[Value]| t.iter().map(|t| text(t, "id").to_string()).collect::<Vec<_>>();
    let (a, b) = (ids(old), ids(new));
    let first = |from: &[String], not: &[String]| from.iter().find(|i| !not.contains(i)).cloned();
    if b.len() > a.len() {
        return format!("add {}", first(&b, &a).unwrap_or_else(|| b[b.len() - 1].clone()));
    }
    if b.len() < a.len() {
        return format!("delete {}", first(&a, &b).unwrap_or_else(|| a[a.len() - 1].clone()));
    }
    if a != b {
        let (mut x, mut y) = (a.clone(), b.clone());
        x.sort();
        y.sort();
        return if x == y { "reorder tools".into() } else { format!("rename {}", first(&a, &b).unwrap_or_else(|| "tool".into())) };
    }
    for t in new {
        // of two with one name the last counts
        let o = old.iter().rev().find(|o| text(o, "id") == text(t, "id"));
        let Some(o) = o.filter(|o| !equal(o, t)) else { continue };
        let id = text(t, "id");
        let none = Dict::new();
        let p = |t: &'static str, v: &'_ Value| v.get(t).and_then(Value::as_object).cloned();
        let (po, pn) = (p("params", o).unwrap_or(none.clone()), p("params", t).unwrap_or(none));
        let place = |k: &str| matches!(k, "roi" | "angle" | "points" | "shape");
        let same = |k: &str| {
            let v = |d: &Dict| d.get(k).filter(|v| !v.is_null()).cloned();
            match (v(&po), v(&pn)) {
                (Some(a), Some(b)) => equal(&a, &b),
                (a, b) => a.is_none() && b.is_none(),
            }
        };
        let moved = ["roi", "angle", "points", "shape"].iter().any(|k| !same(k));
        if moved && po.keys().chain(pn.keys()).all(|k| place(k) || same(k)) {
            return format!("move {id} region");
        }
        return format!("change {id}");
    }
    "change job settings".into()
}

// ------------------------------------------------------------ pictures and regions
/// Every Locate check's transform in a result, by its name.
pub fn spaces_for(result: &Value) -> Vec<(String, Value)> {
    let tools = result.get("tools").and_then(Value::as_array);
    tools.into_iter().flatten().filter(|t| text(t, "type") == "align")
        .filter_map(|t| t.get("values")?.get("matrix").filter(|m| truthy(Some(m))).map(|m| (text(t, "tool_id").into(), m.clone()))).collect()
}
/// The same pixels on a sparse grid; a copy read back counts as the same.
pub fn same_picture(a: Option<&Mat>, b: Option<&Mat>) -> bool {
    let (Some(a), Some(b)) = (a, b) else { return false };
    let n = a.channels();
    a.same_shape(b) && (0..a.rows()).step_by(29).all(|y| {
        let (p, q) = (a.row::<u8>(y), b.row::<u8>(y));
        p.chunks_exact(n).step_by(31).eq(q.chunks_exact(n).step_by(31))
    })
}
/// A transform's first two rows.
pub type Affine = [[f64; 3]; 2];
pub fn affine(m: &Value) -> Option<Affine> {
    let row = |i: usize| Some([m.get(i)?.get(0)?.as_f64()?, m.get(i)?.get(1)?.as_f64()?, m.get(i)?.get(2)?.as_f64()?]);
    Some([row(0)?, row(1)?])
}
/// The fixture moved the regions: they are not where they were drawn.
pub fn fixture_moved(result: &Value) -> bool {
    spaces_for(result).iter().filter_map(|(_, m)| affine(m))
        .any(|m| m[0][2].abs() > 0.5 || m[1][2].abs() > 0.5 || m[0][1].abs() > 1e-3 || (m[0][0] - 1.0).abs() > 1e-3)
}
/// The record names every window uses.
pub const TEACH: &str = "Reference";
pub const NEXT_INPUT: &str = "Current.InputImage";
pub const LAST_INPUT: &str = "LastRun.InputImage";
pub const LAST_OUTPUT: &str = "LastRun.OutputImage";
/// The regions, which are in the teach picture's coordinates, are in the right
/// place on this record's picture.
pub fn regions_fit(record: &str, image: Option<&Mat>, reference: Option<&Mat>, result: &Value) -> bool {
    match record {
        TEACH | LAST_OUTPUT => true,
        NEXT_INPUT | LAST_INPUT => reference.is_none()
            || (same_picture(image, reference) && (record == NEXT_INPUT || !fixture_moved(result))),
        _ => false,
    }
}
fn bounds(pts: &[[f64; 2]]) -> [i64; 4] {
    let ends = |k: usize| pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |e, p| (e.0.min(p[k]), e.1.max(p[k])));
    let ((x0, x1), (y0, y1)) = (ends(0), ends(1));
    [x0 as i64, y0 as i64, (x1 - x0) as i64, (y1 - y0) as i64]
}
/// A shape drawn on the picture.
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    Rect { roi: [f64; 4], angle: f64 },
    Ellipse { roi: [f64; 4], angle: f64 },
    Polygon(Vec<[f64; 2]>),
}
impl Shape {
    /// "rect", "ellipse" or "polygon"
    pub fn kind(&self) -> &'static str {
        match self {
            Shape::Rect { .. } => "rect",
            Shape::Ellipse { .. } => "ellipse",
            Shape::Polygon(_) => "polygon",
        }
    }
}
/// A drawn shape becomes a check's region.
pub fn apply_region(tool: &mut Value, shape: &Shape) {
    let p = params(tool);
    p.insert("shape".into(), json!(shape.kind()));
    match shape {
        Shape::Polygon(pts) => set_polygon(p, pts),
        Shape::Rect { roi, angle } | Shape::Ellipse { roi, angle } => {
            p.insert("roi".into(), json!(roi.map(|v| v as i64)));
            p.insert("angle".into(), json!(angle));
            p.shift_remove("points");
        }
    }
}
pub fn set_polygon(p: &mut Dict, pts: &[[f64; 2]]) {
    p.insert("points".into(), json!(pts));
    p.insert("roi".into(), json!(bounds(pts)));
}
/// Every region moved with the part, by the transform a fixture found: a
/// box's centre moves and its angle turns.
pub fn move_regions(tools: &mut [Value], m: Affine) {
    let turn = m[1][0].atan2(m[0][0]).to_degrees();
    let pt = |x: f64, y: f64| [m[0][0] * x + m[0][1] * y + m[0][2], m[1][0] * x + m[1][1] * y + m[1][2]];
    let four = |v: Option<&Value>| -> Option<[f64; 4]> {
        v?.as_array().filter(|a| !a.is_empty())?.iter().map(|x| float(x).ok()).collect::<Option<Vec<_>>>()?.try_into().ok()
    };
    let moved = |[x, y, w, h]: [f64; 4]| {
        let [cx, cy] = pt(x + w / 2.0, y + h / 2.0);
        json!([(cx - w / 2.0).round_ties_even() as i64, (cy - h / 2.0).round_ties_even() as i64, w as i64, h as i64])
    };
    for t in tools {
        let Some(p) = t.get_mut("params").and_then(Value::as_object_mut) else { continue };
        if let Some(r) = four(p.get("roi")) {
            p.insert("roi".into(), moved(r));
            if p.get("shape").is_none_or(|s| s != "polygon") && turn.abs() > 0.05 {
                let a = rf(num(p.get("angle")) + turn, 3);
                p.insert("angle".into(), json!(a));
            }
        }
        if let Some(q) = p.get("points").and_then(Value::as_array).filter(|q| !q.is_empty()) {
            let q: Vec<_> = q.iter().map(|q| pt(num(q.get(0)), num(q.get(1))).map(|v| rf(v, 2))).collect();
            p.insert("points".into(), json!(q));
        }
        if let Some(r) = four(p.get("template_roi")) {
            p.insert("template_roi".into(), moved(r));
        }
    }
}

// ------------------------------------------------------------ groups
/// The one setting that decides how strict a check is, by its type.
pub fn threshold_key(ty: &str) -> Option<(&'static str, &'static str)> {
    match ty {
        "presence" | "count_template" | "align" => Some(("min_score", "Accept threshold")),
        "ocv" | "ocr" => Some(("min_confidence", "Reading confidence")),
        _ => None,
    }
}
/// The group Find parts gave a check, else its name without the number.
pub fn group_name(t: &Value) -> String {
    if let Some(g) = param(t, "group").filter(|g| truthy(Some(g))) {
        return str_of(g);
    }
    let id = text(t, "id");
    let base = id.trim_end_matches(|c: char| c.is_ascii_digit());
    let base = if base.len() < id.len() { base.strip_suffix('_').unwrap_or(base) } else { id };
    if base.is_empty() { id.into() } else { base.into() }
}
/// The names of every check of this one's kind and group, itself included.
pub fn group_members(id: &str, tools: &[Value]) -> Vec<String> {
    let Some(t) = find(tools, id) else { return vec![] };
    let (g, ty) = (group_name(t), text(t, "type"));
    tools.iter().filter(|x| text(x, "type") == ty && group_name(x) == g).map(|x| text(x, "id").into()).collect()
}

// ------------------------------------------------------------ a new check
/// A new job begins with a fixture over the middle of its picture.
pub fn starter_tools(img: &Mat) -> Value {
    let mut p = defaults("align");
    p.insert("roi".into(), json!(share(img, 0.1, 0.8)));
    json!([{"id": "fixture", "type": "align", "params": p}])
}
fn share(img: &Mat, at: f64, size: f64) -> [i64; 4] {
    let (w, h) = (img.cols() as f64, img.rows() as f64);
    [w * at, h * at, w * size, h * size].map(|v| v as i64)
}
/// The first free `<base>_<n>`.
pub fn free_id(tools: &[Value], base: &str) -> String {
    (1..).map(|n| format!("{base}_{n}")).find(|i| find(tools, i).is_none()).expect("numbers do not end")
}
/// A check of this type with its default settings, its region in the middle.
pub fn new_tool(tools: &[Value], ty: &str, reference: Option<&Mat>) -> Value {
    let mut p = defaults(ty);
    if let Some(img) = reference.filter(|_| !matches!(ty, "distance" | "image_process")) {
        p.insert("roi".into(), json!(if ty == "align" { share(img, 0.1, 0.8) } else { share(img, 0.375, 0.25) }));
    }
    json!({"id": free_id(tools, ty), "type": ty, "params": p})
}
/// Why a check cannot have this name; None when it can.
pub fn bad_name(tools: &[Value], name: &str) -> Option<String> {
    if name.is_empty() {
        Some("A tool needs a name.".into())
    } else if name.contains(['.', '/', '\\']) {
        Some("Use letters, digits, '_' and '-' only - a '.' or '/' would break the links that read this tool's results.".into())
    } else {
        find(tools, name).map(|_| format!("There is already a tool called {name}."))
    }
}

// ------------------------------------------------------------ teaching
/// What a check is taught from.
pub struct Good<'a> {
    pub spec: &'a Dict,
    pub reference: Option<&'a Mat>,
    pub lens: Option<&'a Lens>,
}
/// What a check learned: the value now expected, and what to tell.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Taught {
    /// None: nothing was changed; empty: nothing could be read
    pub value: Option<String>,
    pub message: String,
}
fn ctx(img: &Mat, mm: f64) -> Ctx {
    Ctx { reference: Some(img.clone()), mm_per_px: mm, ..Default::default() }
}
/// A check learns from the good part when its region is set: a text check
/// expects the text there, a length check the length. What was typed by hand
/// is never replaced.
pub fn teach_check(good: &Good, tool: &mut Value, name: &str) -> Taught {
    let say = |message: String| Taught { value: None, message };
    match text(tool, "type") {
        "measure_length" => return teach_length(good, tool, name),
        "ocv" => {}
        _ => return Taught::default(),
    }
    let name = if name.is_empty() { text(tool, "id").to_string() } else { name.into() };
    let own = |k: &str| param(tool, k).filter(|v| !v.is_null());
    if truthy(own("expect_regex")) || (truthy(own("expect_text")) && own("expect_text") != own("expect_auto")) {
        return Taught::default();
    }
    let Some(img) = good.reference.filter(|_| truthy(own("roi"))) else { return Taught::default() };
    let (read, others) = match taught_text(img, tool) {
        Ok(q) => q,
        Err(e) => return say(e),
    };
    let p = params(tool);
    if read.is_empty() {
        p.insert("expect_text".into(), json!(""));
        p.shift_remove("expect_auto");
        return Taught { value: Some(String::new()), message: format!(
            "No text read in the box of {name} - fit the box round the marking, or type the text under Settings") };
    }
    p.insert("expect_text".into(), json!(read));
    p.insert("expect_auto".into(), json!(read));
    let more = if others { "; other text in the box is ignored" } else { "" };
    Taught { message: format!("{name} taught: it expects '{read}'{more} (change it under Settings)"), value: Some(read) }
}
/// The clearest whole line in a check's box, and whether there are others.
/// Lines cut by the box's edge, single letters and doubtful readings are
/// passed over while a clear line exists.
pub fn taught_text(img: &Mat, tool: &Value) -> Result<(String, bool), String> {
    let mut t = json!({"id": tool["id"], "type": "ocv", "params": tool["params"]});
    let p = params(&mut t);
    p.insert("expect_text".into(), json!(""));
    p.insert("expect_regex".into(), json!(""));
    let squeeze = p.get("strip_spaces").is_none_or(|v| truthy(Some(v)));
    let (lines, [h, w]) = Tool::new(&t).and_then(|t| tools::text::lines_in(&t, img, &ctx(img, 0.0)))
        .map_err(|e| format!("Could not read the text to teach it: {}", e.msg))?;
    let norm = |s: &str| if squeeze { s.chars().filter(|c| !is_space(*c)).collect() } else { strip(s).to_string() };
    let read: Vec<_> = lines.iter().map(|l| (norm(&l.text), l)).collect();
    let long: Vec<_> = read.iter().filter(|r| r.0.chars().count() >= 2).collect();
    let among = if long.is_empty() { read.iter().filter(|r| !r.0.is_empty()).collect() } else { long };
    let cut = |b: [i64; 4]| b[0] <= 1 || b[1] <= 1 || b[0] + b[2] >= w as i64 - 1 || b[1] + b[3] >= h as i64 - 1;
    let key = |r: &(String, &vs_engine::reader::Line)| (!cut(r.1.bbox), r.1.confidence >= 0.8, r.0.chars().count(), r.1.confidence);
    // of equals the first
    let best = among.into_iter().reduce(|a, b| if key(b).partial_cmp(&key(a)).is_some_and(|o| o.is_gt()) { b } else { a });
    Ok(best.map_or((String::new(), false), |b| (b.0.clone(), lines.len() > 1)))
}
/// A length check's nominal is what it measures on the good part, in mm. A
/// nominal typed in is never replaced.
pub fn teach_length(good: &Good, tool: &mut Value, name: &str) -> Taught {
    let say = |message: String| Taught { value: None, message };
    let id = text(tool, "id").to_string();
    let name = if name.is_empty() { id.clone() } else { name.into() };
    let p = params(tool).clone();
    let nominal = num(p.get("nominal_mm"));
    let auto = p.get("nominal_auto").filter(|v| !v.is_null());
    if nominal > 0.0 && auto.is_none_or(|a| (nominal - num(Some(a))).abs() > 1e-9) {
        return Taught::default();
    }
    let Some(img) = good.reference.filter(|_| truthy(p.get("roi"))) else { return Taught::default() };
    let mm = scale::for_frame(good.spec, good.lens, img).unwrap_or(0.0);
    if mm == 0.0 && num(p.get("mm_per_px")) == 0.0 {
        return say(format!("{name} measures in pixels - set the job's scale with Measure to judge it in mm"));
    }
    let got = match measured(img, &id, p, mm) {
        Ok(v) => v.get("length_mm").and_then(Value::as_f64),
        Err(e) => return say(format!("{name} not measured on the teach picture: {}", e.msg)),
    };
    let Some(got) = got else { return say(format!("{name}: no two edges found on the teach picture")) };
    let got = rf(got, 4);
    params(tool).extend([("nominal_mm".to_string(), json!(got)), ("nominal_auto".to_string(), json!(got))]);
    let value = format!("{got:.4} mm");
    Taught { message: format!("{name} taught: nominal {value} (change it under Settings)"), value: Some(value) }
}
/// A length check's values on a picture, judging nothing.
fn measured(img: &Mat, id: &str, mut p: Dict, mm: f64) -> vs_engine::PyResult<Dict> {
    p.insert("nominal_mm".into(), json!(0.0));
    let t = Tool::new(&json!({"id": id, "type": "measure_length", "params": p}))?;
    Ok(tools::run(&t, img, &mut ctx(img, mm))?.values)
}
/// "Known length" typed in a length check's settings: what it measures on the
/// good part is that many mm, which is the job's scale. Every length check
/// taught before is taught again. (scale, what to tell); None when nothing was
/// set. 0 takes the scale away again if it came from this check.
pub fn known_length_changed(spec: &mut Dict, reference: Option<&Mat>, lens: Option<&Lens>, id: &str, name: &str) -> (Option<f64>, String) {
    let nothing = (None, String::new());
    let Some(at) = tools_of(spec).iter().position(|t| text(t, "id") == id && text(t, "type") == "measure_length") else { return nothing };
    let p = params(&mut tools_mut(spec)[at]);
    let known = num(p.get("known_mm"));
    if known == num(p.get("known_applied")) {
        return nothing;
    }
    p.insert("known_applied".into(), json!(known));
    let mut q = p.clone();
    if known <= 0.0 {
        if spec.get("scale").is_some_and(|s| s.get("tool").is_some_and(|t| t == id)) {
            spec.shift_remove("mm_per_px");
            spec.shift_remove("scale");
            reteach_lengths(spec, reference, lens, None);
            return (Some(0.0), "The job's scale is taken away - lengths in pixels".into());
        }
        return (Some(0.0), String::new());
    }
    let Some(img) = reference else { return nothing };
    q.insert("mm_per_px".into(), json!(0.0));
    let v = measured(img, id, q, 0.0).unwrap_or_default();
    let px = num(v.get("length_px"));
    if px == 0.0 || num(v.get("edges_found")) < 2.0 {
        return (None, format!("{name}: no two edges on the teach picture - the scale is not set"));
    }
    let mm = known / px;
    spec.insert("mm_per_px".into(), json!(mm));
    spec.insert("scale".into(), json!({"how": "check", "tool": id, "known_mm": known, "px": rf(px, 4),
                                       "image_size": [img.cols(), img.rows()]}));
    params(&mut tools_mut(spec)[at]).extend([("mm_per_px".to_string(), json!(0.0)), ("nominal_mm".to_string(), json!(known)),
                                             ("nominal_auto".to_string(), json!(known))]);
    reteach_lengths(spec, reference, lens, Some(at));
    (Some(mm), format!("Scale set by {name}: {known:.4} mm over {px:.3} px - 1 px = {mm:.6} mm ({:.3} px per mm)", 1.0 / mm))
}
/// Taught nominals measured again after the scale changed; typed ones stay.
pub fn reteach_lengths(spec: &mut Dict, reference: Option<&Mat>, lens: Option<&Lens>, but: Option<usize>) {
    for i in 0..tools_of(spec).len() {
        if Some(i) == but || text(&tools_of(spec)[i], "type") != "measure_length" {
            continue;
        }
        let mut t = tools_of(spec)[i].clone();
        let p = params(&mut t);
        let Some(auto) = p.get("nominal_auto").filter(|v| !v.is_null()) else { continue };
        if (num(p.get("nominal_mm")) - num(Some(auto))).abs() >= 1e-9 {
            continue;
        }
        p.insert("nominal_mm".into(), json!(0.0));
        p.shift_remove("nominal_auto");
        teach_length(&Good { spec, reference, lens }, &mut t, "");
        tools_mut(spec)[i] = t;
    }
}

/// Every OK and NG example of a job with its time: changes when one is added,
/// moved or taken away.
pub fn examples_signature(folder: &Path) -> Vec<(String, SystemTime)> {
    let inside = |p: &Path| std::fs::read_dir(p).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| p.file_name().is_some_and(|n| !n.to_string_lossy().starts_with('.'))).collect::<Vec<_>>();
    let mut out: Vec<_> = inside(&folder.join("training")).iter().flat_map(|p| inside(p)).flat_map(|p| inside(&p))
        .filter_map(|p| Some((p.to_string_lossy().into_owned(), p.metadata().ok()?.modified().ok()?))).collect();
    out.sort();
    out
}
