//! Barcode-gated inspection: a part is inspected only after its barcode is
//! scanned and found valid. Port of `core/barcode.py`.
use crate::py::{int_or, is_space, merged, str_or_empty, strip, truthy, Dict};
use serde_json::{json, Value};

pub const COMPARE_KEY: &str = "compare_barcode";
pub const CODE_KEY: &str = "code_from_text";
pub const COMPARE_TYPES: [&str; 2] = ["ocr", "code_read"];
pub const FIXTURE_TYPES: [&str; 2] = ["align", "fixture_npoint"];

pub fn defaults() -> Dict {
    let v = json!({
        "enabled": false, "prefix": "", "length": 0, "match_case": false,
        "auto_run": true, "one_job_at_a_time": true, "mode": "manual",
        "source": "serial", "auto_port": "", "auto_baud": 0, "auto_parity": "",
        "auto_found": [], "auto_read_ms": 1000, "auto_gap_ms": 300,
        "auto_on": "LON", "auto_off": "LOFF", "auto_noread": "ERROR",
        "auto_trigger": "button", "auto_scan_s": 10, "folder": ""
    });
    match v {
        Value::Object(o) => o,
        _ => Dict::new(),
    }
}

/// Settings from before the two scanner modes, brought up to date.
pub fn migrate(mut cfg: Dict) -> Result<Dict, String> {
    if truthy(cfg.get("port")) && !truthy(cfg.get("auto_port")) {
        let port = cfg.get("port").cloned().unwrap_or(Value::Null);
        let baud = int_or(cfg.get("baud"), 0)?;
        cfg.insert("auto_port".into(), port);
        cfg.insert("auto_baud".into(), json!(baud));
        if !truthy(cfg.get("auto_parity")) {
            cfg.insert("auto_parity".into(), json!("N"));
        }
    }
    for k in ["port", "baud", "parity"] {
        cfg.shift_remove(k);
    }
    cfg.insert("source".into(), json!("serial"));
    Ok(cfg)
}

/// The code as scanned, without line ends, tabs and control characters.
pub fn clean(raw: &str) -> String {
    let kept: String = raw.chars().filter(|c| !matches!(c, '\0'..='\x1f' | '\x7f')).collect();
    strip(&kept).to_string()
}

/// The first code of a scan that passes the rule, or why none does.
pub fn pick_code(line: &str, cfg: &Dict) -> Result<(Option<String>, String), String> {
    let line = clean(line);
    let parts: Vec<String> = line
        .split([',', ';', ':', '\t'])
        .map(|p| strip(p).to_string())
        .filter(|p| !p.is_empty())
        .collect();
    code_from_texts(&if parts.len() > 1 { parts } else { vec![line] }, cfg)
}

pub fn is_auto(cfg: &Dict) -> bool {
    truthy(cfg.get("enabled")) && cfg.get("mode").and_then(Value::as_str) == Some("auto")
}

pub fn on_button(cfg: &Dict) -> bool {
    is_auto(cfg) && cfg.get("auto_trigger").and_then(Value::as_str) != Some("always")
}

/// The rule in words: "starts with FIC, 11 characters".
pub fn describe(cfg: &Dict) -> Result<String, String> {
    let cfg = merged(&defaults(), Some(cfg));
    let mut parts = Vec::new();
    if truthy(cfg.get("prefix")) {
        parts.push(format!("starts with {}", str_or_empty(cfg.get("prefix"))));
    }
    let n = int_or(cfg.get("length"), 0)?;
    if n > 0 {
        parts.push(format!("{n} characters"));
    }
    Ok(if parts.is_empty() { "any code".into() } else { parts.join(", ") })
}

/// (ok, reason) for a scanned code; the reason is for the person at the line.
pub fn check(code: &str, cfg: &Dict) -> Result<(bool, String), String> {
    let cfg = merged(&defaults(), Some(cfg));
    let code = clean(code);
    if code.is_empty() {
        return Ok((false, "nothing was read".into()));
    }
    let prefix = str_or_empty(cfg.get("prefix"));
    let length = int_or(cfg.get("length"), 0)?;
    let np = prefix.chars().count();
    let head: String = code.chars().take(np).collect();
    let same = if truthy(cfg.get("match_case")) {
        head == prefix
    } else {
        head.to_uppercase() == prefix.to_uppercase()
    };
    if np > 0 && !same {
        return Ok((false, format!("it must start with {prefix} - this one starts with {head}")));
    }
    let n = code.chars().count() as i64;
    if length != 0 && n != length {
        return Ok((false, format!("it must be {length} characters - this one has {n}")));
    }
    Ok((true, String::new()))
}

/// Characters Windows forbids in a file name become '_'.
pub fn windows_safe(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c <= '\x1f' || "<>:\"/\\|?*".contains(c) { '_' } else { c })
        .collect();
    let s = s.trim_matches([' ', '.']);
    if s.is_empty() { "no_code".into() } else { s.into() }
}

pub fn folder_name(code: &str) -> String {
    windows_safe(&clean(code))
}

/// The one code waiting to be used: a valid scan arms it, an inspection takes it.
pub struct Gate {
    pub cfg: Dict,
    pub pending: Option<String>,
    pub last: Option<(String, String)>,
}

impl Gate {
    pub fn new(cfg: Option<&Dict>) -> Self {
        Gate { cfg: merged(&defaults(), cfg), pending: None, last: None }
    }
    pub fn enabled(&self) -> bool {
        truthy(self.cfg.get("enabled"))
    }
    pub fn configure(&mut self, cfg: Option<&Dict>) {
        self.cfg = merged(&defaults(), cfg);
        if !self.enabled() {
            self.pending = None;
        }
    }
    pub fn scan(&mut self, raw: &str) -> Result<(bool, String, String), String> {
        let code = clean(raw);
        let (ok, why) = check(&code, &self.cfg)?;
        if ok {
            self.pending = Some(code.clone());
        }
        Ok((ok, code, why))
    }
    pub fn take(&mut self) -> Option<String> {
        self.pending.take()
    }
}

/// Characters a text reader confuses, each to one representative.
pub fn look_alike(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            'O' | 'o' | 'Q' => '0',
            'I' | 'l' | '|' | 'i' => '1',
            'S' | 's' => '5',
            'B' => '8',
            'Z' | 'z' => '2',
            c => c,
        })
        .collect()
}

fn squeeze(text: &str, alike: bool) -> String {
    let t: String = text.chars().filter(|c| !is_space(*c)).collect();
    let t = t.to_uppercase();
    if alike { look_alike(&t) } else { t }
}

/// Does what was read on the part carry the scanned code?
pub fn code_matches(scanned: &str, read: &[String], alike: bool, exact: bool) -> bool {
    let want = squeeze(scanned, alike);
    !want.is_empty()
        && read.iter().any(|t| {
            let got = squeeze(t, alike);
            if exact { got == want } else { got.contains(&want) }
        })
}

fn param<'a>(t: &'a Value, key: &str) -> Option<&'a Value> {
    t.get("params").and_then(|p| p.get(key))
}

fn type_in(t: &Value, types: &[&str]) -> bool {
    t.get("type").and_then(Value::as_str).is_some_and(|x| types.contains(&x))
}

/// Checks that compare with the scanned code moved to just after the fixture.
/// Returns the ids moved.
pub fn place_compare_checks(tools: &mut Vec<Value>) -> Vec<Value> {
    let is_marked = |t: &Value| {
        type_in(t, &COMPARE_TYPES)
            && (truthy(param(t, COMPARE_KEY)) || truthy(param(t, CODE_KEY)))
    };
    let (marked, mut new): (Vec<Value>, Vec<Value>) = tools.iter().cloned().partition(is_marked);
    if marked.is_empty() {
        return vec![];
    }
    let id = |t: &Value| t.get("id").cloned().unwrap_or(Value::Null);
    let moved: Vec<Value> = marked.iter().map(id).collect();
    let at = new.iter().position(|t| type_in(t, &FIXTURE_TYPES)).map_or(0, |i| i + 1);
    new.splice(at..at, marked);
    if new.iter().map(id).eq(tools.iter().map(id)) {
        return vec![];
    }
    *tools = new;
    moved
}

/// Does a job read the part's code with the camera?
pub fn reads_code(spec: &Value) -> bool {
    spec.get("tools").and_then(Value::as_array).is_some_and(|ts| {
        ts.iter().any(|t| {
            type_in(t, &COMPARE_TYPES)
                && t.get("enabled") != Some(&Value::Bool(false))
                && truthy(param(t, CODE_KEY))
        })
    })
}

/// The first text read on the part that passes the rule: a whole line or a word.
pub fn code_from_texts(texts: &[String], cfg: &Dict) -> Result<(Option<String>, String), String> {
    let mut tried: Vec<String> = Vec::new();
    for t in texts {
        let t = clean(t);
        if t.is_empty() {
            continue;
        }
        let words = t.split(is_space).filter(|w| !w.is_empty()).map(str::to_string);
        for cand in [t.clone(), t.replace(' ', "")].into_iter().chain(words) {
            if tried.contains(&cand) {
                continue;
            }
            tried.push(cand.clone());
            if check(&cand, cfg)?.0 {
                return Ok((Some(cand), String::new()));
            }
        }
    }
    match tried.first() {
        None => Ok((None, "nothing was read".into())),
        Some(first) => Ok((None, format!("{} (read {first})", check(first, cfg)?.1))),
    }
}

/// The picture settings for one scanned part.
pub fn result_cfg(base: &Dict, root: &str, code: &str) -> Dict {
    let mut cfg = base.clone();
    cfg.insert("folder".into(), json!(root));
    cfg.insert("subfolder".into(), json!(folder_name(code)));
    cfg.insert("which".into(), json!("all"));
    cfg.insert("code".into(), json!(code));
    let on = |k: &str, d: bool| cfg.get(k).map_or(d, |v| truthy(Some(v)));
    if !on("clean_good", true) && !(on("annotated", true) || on("original", false)) {
        cfg.insert("annotated".into(), json!(true));
    }
    cfg
}
