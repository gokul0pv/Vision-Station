//! Results and checks in the words the operator reads. Port of the helpers of
//! `ui/simple_view.py` and `ui/main_window.py`.
use regex::Regex;
use serde_json::Value;
use std::cmp::Ordering;
use std::sync::OnceLock;
use vs_core::py::strip;
use vs_core::schema;
use vs_engine::py::{parse_float, str_of};

/// How a thing is coloured: by its result, never by a fixed colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tone {
    #[default]
    Idle,
    Pass,
    Fail,
    Warn,
}
impl Tone {
    pub fn of(status: &str) -> Tone {
        match status {
            "pass" | "PASS" => Tone::Pass,
            "fail" | "FAIL" => Tone::Fail,
            "error" | "ERROR" | "WARN" => Tone::Warn,
            _ => Tone::Idle,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Tone::Idle => "idle",
            Tone::Pass => "pass",
            Tone::Fail => "fail",
            Tone::Warn => "warn",
        }
    }
}

/// '85 ms', but '35.9 s'.
pub fn fmt_ms(ms: f64) -> String {
    if ms < 1000.0 { format!("{ms:.0} ms") } else { format!("{:.1} s", ms / 1000.0) }
}
/// `"%.4g"` for a decimal number, else the value as it is.
pub fn fmt_value(v: &Value) -> String {
    if v.is_f64() { vs_core::py::g(v.as_f64().unwrap_or(0.0), 4) } else { str_of(v) }
}
pub fn text<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or("")
}
fn list<'a>(v: &'a Value, k: &str) -> &'a [Value] {
    v.get(k).and_then(Value::as_array).map_or(&[], Vec::as_slice)
}
/// The check with this name in a recipe's list.
pub fn find<'a>(tools: &'a [Value], id: &str) -> Option<&'a Value> {
    tools.iter().find(|t| text(t, "id") == id)
}

/// A check type's name.
pub fn label(ty: &str) -> String {
    schema::tables()["labels"][ty][0].as_str().unwrap_or(ty).into()
}
pub fn kind_of(tool: &Value) -> String {
    label(tool.get("type").and_then(Value::as_str).unwrap_or("?"))
}
/// The number of a check that still has its automatic name.
fn automatic(tool: &Value) -> Option<&str> {
    let (base, n) = text(tool, "id").rsplit_once('_')?;
    (!n.is_empty() && n.chars().all(|c| c.is_ascii_digit()) && base == text(tool, "type")).then_some(n)
}
/// 'Verify text 1', or 'lot code   ·   Verify text' for one given a name.
pub fn display_name(tool: &Value) -> String {
    match automatic(tool) {
        Some(n) => format!("{} {n}", kind_of(tool)),
        None => format!("{}   ·   {}", text(tool, "id").replace('_', " "), kind_of(tool)),
    }
}
pub fn short_name(tool: &Value) -> String {
    match automatic(tool) {
        Some(n) => format!("{} {n}", kind_of(tool)),
        None => text(tool, "id").replace('_', " "),
    }
}

const FRIENDLY: &[(&str, &str)] = &[
    ("no OCR engine installed", "Text reading is not installed on this PC. It needs PaddleOCR - whoever set the PC up can add it with install.bat."),
    ("no inference runtime installed", "The AI runtime (OpenVINO or onnxruntime) is not installed on this PC."),
    ("inference runtime:", "The AI runtime could not run this model: {detail}"),
    ("model file not found", "The trained model file is missing. {detail}"),
    ("model not found", "The trained model file is missing. {detail}"),
    ("no blobs from source", "Nothing to read: the counting check it depends on found nothing, or is not chosen under Settings."),
    ("reference image", "This check needs the reference picture of a good part."),
    ("empty region", "The box is empty. Drag it over the feature on the picture."),
    ("no region", "No box yet. Draw one on the picture with the rectangle tool."),
    ("no pixels in region", "The box is empty. Drag it over the feature on the picture."),
    ("set Sample region", "Choose one example to count: under Settings, set Sample region to its x, y, width and height."),
    ("ROI smaller than template", "The box is smaller than the example to count. Make it bigger."),
    ("search window too small", "The box is too small for the search. Make it bigger."),
    ("no expression set", "No condition set yet. Type one under Settings."),
    ("no path", "Draw the bead's path as a polygon region."),
    ("points do not agree", "The features were found, but not where they should be relative to each other - the part may be damaged or a feature mis-found."),
    ("has no value", "The value to follow does not exist. Check the name under Settings."),
    ("set source as tool.value", "Choose which value to follow under Settings, like measure_length_1.value."),
    ("needs two Find line / Find circle", "Choose the two features to measure between under Settings - they must be found by earlier checks."),
    ("needs a positive known_mm", "Set the real length in millimetres under Settings."),
    ("need two edges", "Two edges were not found in the box. Move it over the feature, or lower Minimum contrast."),
];

pub fn capital(s: &str) -> String {
    let mut c = s.chars();
    c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
}
fn regex(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("a pattern written here"))
}
/// What was read, and the pattern it should have.
fn no_match(msg: &str) -> Option<(&str, &str)> {
    static R: OnceLock<Regex> = OnceLock::new();
    let c = regex(&R, r"read '(.*)' does not match /(.*)/").captures(msg)?;
    Some((c.get(1)?.as_str(), c.get(2)?.as_str()))
}
/// One sentence for a check's result.
pub fn friendly(tool_result: &Value) -> String {
    if tool_result.as_object().is_none_or(|o| o.is_empty()) {
        return String::new();
    }
    let msg = strip(text(tool_result, "message"));
    let low = msg.to_lowercase();
    if let Some((_, say)) = FRIENDLY.iter().find(|(k, _)| low.contains(&k.to_lowercase())) {
        return say.replace("{detail}", msg);
    }
    if let Some((read, pattern)) = no_match(msg) {
        return format!("Read '{read}', which does not match the expected pattern {pattern}.");
    }
    match text(tool_result, "status") {
        "fail" if !msg.is_empty() => capital(msg),
        "fail" => match tool_result.get("score") {
            Some(s) => format!("Did not pass (score {:.2}).", s.as_f64().unwrap_or(0.0)),
            None => "Did not pass.".into(),
        },
        "error" if !msg.is_empty() => format!("Could not run: {msg}"),
        "error" => "Could not run.".into(),
        _ => msg.into(),
    }
}
fn not_passed(result: &Value) -> impl Iterator<Item = &Value> {
    list(result, "tools").iter().filter(|t| text(t, "status") != "pass")
}
fn id_or(t: &Value) -> &str {
    t.get("tool_id").and_then(Value::as_str).unwrap_or("?")
}
/// "Lot code: Read ..., which does not match ..." for every check not passed.
pub fn reasons(result: &Value, tools: &[Value]) -> Vec<String> {
    not_passed(result).map(|t| {
        let name = find(tools, id_or(t)).map_or(id_or(t).into(), short_name);
        format!("{}: {}", capital(&name), friendly(t))
    }).collect()
}
pub fn failed_names(result: &Value, tools: &[Value]) -> Vec<String> {
    not_passed(result).map(|t| find(tools, id_or(t)).map_or(id_or(t).into(), short_name)).collect()
}
/// "<what> below 0.65": what, "min " or "max ", the limit.
fn limit(msg: &str) -> Option<(&str, &'static str, &str)> {
    static BELOW: OnceLock<Regex> = OnceLock::new();
    static ABOVE: OnceLock<Regex> = OnceLock::new();
    let of = |cell, word: &str, says| {
        let c = regex(cell, &format!(r"(?i)^(.*?)\s+{word}\s+(-?[\d.]+)\s*\.?$")).captures(msg)?;
        // Python would stop on an empty first word
        Some((c.get(1)?.as_str(), says, c.get(2)?.as_str())).filter(|m| !m.0.is_empty())
    };
    of(&BELOW, "below", "min ").or_else(|| of(&ABOVE, "above", "max "))
}
/// One line of the "what failed" panel.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Reason {
    pub job: String,
    pub check: String,
    pub value: String,
    /// "min 0.65", or empty when the reason is a sentence
    pub limit: String,
}
/// 'Match 0.07 below 0.65' as ('Part a 01', 'Match 0.07', 'min 0.65').
pub fn reason_rows(job: &str, result: &Value, tools: &[Value]) -> Vec<Reason> {
    not_passed(result).map(|t| {
        let name = find(tools, id_or(t)).map_or(id_or(t).replace('_', " "), short_name);
        let (value, limit) = match limit(strip(text(t, "message"))) {
            Some((what, says, n)) => (capital(what), format!("{says}{n}")),
            None => (friendly(t).trim_end_matches('.').into(), String::new()),
        };
        Reason { job: job.into(), check: capital(&name), value, limit }
    }).collect()
}
/// By their value, lowest first; ones with no number (could not run, nothing
/// found) at the top.
pub fn lowest_first(rows: &mut [Reason]) {
    static R: OnceLock<Regex> = OnceLock::new();
    let key = |r: &Reason| regex(&R, r"-?\d+(?:\.\d+)?").find_iter(&r.value).last().and_then(|m| parse_float(m.as_str()));
    rows.sort_by(|a, b| match (key(a), key(b)) {
        (None, None) => Ordering::Equal,
        (None, _) => Ordering::Less,
        (_, None) => Ordering::Greater,
        (Some(x), Some(y)) => x.total_cmp(&y),
    });
}
