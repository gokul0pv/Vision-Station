//! One XML file per scanned board, for the company's system and an archive.
//! Port of `core/xml_report.py`. Times are Unix seconds, shown in local time.
use crate::barcode::windows_safe;
use crate::py::{int_or, merged, str_or_empty, strip, truthy, Dict};
use chrono::{DateTime, Local, TimeZone};
use regex::{Captures, Regex};
use serde_json::{json, Value};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MIN_KEEP_DAYS: i64 = 90;
pub const TMP_SUFFIX: &str = ".part";
pub const DEFAULT_TEMPLATE: &str = "<?xml version='1.0' encoding='utf-8'?>
<InspectionResult>
  <SerialNo>{SerialNo}</SerialNo>
  <Result>{Result}</Result>
  <DateTime>{DateTime}</DateTime>
  <Application>{Application}</Application>
  <Jobs>
    {each job}<Job name=\"{JobName}\" result=\"{JobResult}\" />{end}
  </Jobs>
</InspectionResult>
";

#[derive(Clone, Debug)]
pub struct JobLine {
    pub name: String,
    pub verdict: String,
}

/// What one board's report says.
#[derive(Clone, Debug)]
pub struct Board<'a> {
    pub serial: &'a str,
    pub result: &'a str,
    pub jobs: &'a [JobLine],
    pub application: &'a str,
    pub when: f64,
}

pub fn defaults() -> Dict {
    let v = json!({"enabled": false, "pickup_folder": "", "archive_folder": "",
        "keep_days": 90, "template": "", "pass_word": "PASS", "fail_word": "FAIL"});
    match v {
        Value::Object(o) => o,
        _ => Dict::new(),
    }
}

pub fn local(when: f64) -> DateTime<Local> {
    // the fraction on its own, to even, as datetime.fromtimestamp does
    let us = (when.fract() * 1e6).round_ties_even() as i64;
    Local.timestamp_micros(when.trunc() as i64 * 1_000_000 + us).earliest().unwrap_or_default()
}

/// Text or attribute value as ElementTree writes it.
fn et_escape(s: &str, attribute: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' if attribute => out.push_str("&quot;"),
            '\r' if attribute => out.push_str("&#13;"),
            '\n' if attribute => out.push_str("&#10;"),
            '\t' if attribute => out.push_str("&#09;"),
            c => out.push(c),
        }
    }
    out
}

/// The built-in layout.
pub fn build(b: &Board) -> String {
    let word = |v: &str| if v == "PASS" { "PASS" } else { "FAIL" };
    let el = |tag: &str, text: &str| {
        if text.is_empty() {
            format!("  <{tag} />\n")
        } else {
            format!("  <{tag}>{}</{tag}>\n", et_escape(text, false))
        }
    };
    let mut x = String::from("<?xml version='1.0' encoding='utf-8'?>\n<InspectionResult>\n");
    x += &el("SerialNo", b.serial);
    x += &el("Result", word(b.result));
    x += &el("DateTime", &local(b.when).format("%Y-%m-%dT%H:%M:%S").to_string());
    if !b.application.is_empty() {
        x += &el("Application", b.application);
    }
    if !b.jobs.is_empty() {
        x += "  <Jobs>\n";
        for j in b.jobs {
            let name = et_escape(&j.name, true);
            x += &format!("    <Job name=\"{name}\" result=\"{}\" />\n", word(&j.verdict));
        }
        x += "  </Jobs>\n";
    }
    x + "</InspectionResult>\n"
}

fn esc(v: &str) -> String {
    v.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn fill(field: &Regex, text: &str, vals: &[(&str, String)]) -> Result<String, String> {
    let mut bad = None;
    let out = field.replace_all(text, |m: &Captures| {
        match vals.iter().rev().find(|v| v.0 == &m[1]) {
            Some(v) => esc(&v.1),
            None => {
                bad.get_or_insert(format!("unknown placeholder {{{}}}", &m[1]));
                String::new()
            }
        }
    });
    let out = out.into_owned();
    bad.map_or(Ok(out), Err)
}

/// The XML from an edited layout, or what is wrong with the layout.
pub fn render(template: &str, b: &Board, pass_word: &str, fail_word: &str)
    -> Result<String, String> {
    // INFALLIBLE: both patterns are constants
    let each = Regex::new(r"(?s)\{each job\}(.*?)\{end\}").expect("pattern");
    let field = Regex::new(r"\{([A-Za-z]+)\}").expect("pattern");
    let or = |w: &str, d: &str| if w.is_empty() { d.to_string() } else { w.to_string() };
    let word = |v: &str| if v == "PASS" { or(pass_word, "PASS") } else { or(fail_word, "FAIL") };
    let dt = local(b.when);
    let values = vec![
        ("SerialNo", b.serial.to_string()),
        ("Result", word(b.result)),
        ("DateTime", dt.format("%Y-%m-%dT%H:%M:%S").to_string()),
        ("Date", dt.format("%Y-%m-%d").to_string()),
        ("Time", dt.format("%H:%M:%S").to_string()),
        ("Application", b.application.to_string()),
        ("JobCount", b.jobs.len().to_string()),
    ];
    if template.matches("{each job}").count() != template.matches("{end}").count() {
        return Err("every {each job} needs its {end}".into());
    }
    let mut out = String::new();
    let mut last = 0;
    for m in each.captures_iter(template) {
        // INFALLIBLE: group 0 always takes part in a match
        let whole = m.get(0).expect("match");
        // one job per line, at the indentation the block starts at
        let start = template[..whole.start()].rfind('\n').map_or(0, |i| i + 1);
        let indent = &template[start..whole.start()];
        let indent = if strip(indent).is_empty() { indent } else { "" };
        let mut lines = Vec::with_capacity(b.jobs.len());
        for j in b.jobs {
            let mut vals = values.clone();
            vals.push(("JobName", j.name.clone()));
            vals.push(("JobResult", word(&j.verdict)));
            lines.push(fill(&field, &m[1], &vals)?);
        }
        out += &template[last..whole.start()];
        out += &lines.join(&format!("\n{indent}"));
        last = whole.end();
    }
    out += &template[last..];
    let mut text = fill(&field, &out, &values)?;
    roxmltree::Document::parse(&text).map_err(|e| format!("not well-formed XML: {}", expat(&e, &text)))?;
    if !text.ends_with('\n') {
        text.push('\n');
    }
    Ok(text)
}

/// An error in Python's (expat's) words: line from 1, column from 0.
fn expat(e: &roxmltree::Error, text: &str) -> String {
    use roxmltree::Error as E;
    let at = |i: usize| {
        let start = text[..i].rfind('\n').map_or(0, |n| n + 1);
        (text[..i].matches('\n').count() + 1, text[start..i].chars().count())
    };
    let pos = |p: &roxmltree::TextPos| (p.row as usize, p.col.saturating_sub(1) as usize);
    let (what, (line, col)) = match e {
        E::NoRootNode | E::UnclosedRootNode | E::UnexpectedEndOfStream => match text.rfind('<').filter(|i| !text[*i..].contains('>')) {
            Some(i) => ("unclosed token", at(i)),
            None => ("no element found", at(text.len())),
        },
        E::UnexpectedCloseTag(_, _, p) => ("mismatched tag", (pos(p).0, pos(p).1 + 2)),
        E::UnknownEntityReference(_, p) => ("undefined entity", pos(p)),
        E::UnknownNamespace(_, p) => ("unbound prefix", pos(p)),
        E::DuplicatedAttribute(_, p) => ("duplicate attribute", pos(p)),
        E::UnknownToken(p) => {
            // a whole document before it: something too many
            let (line, col) = pos(p);
            let before: usize = text.split_inclusive('\n').take(line - 1).map(str::len).sum();
            let i = before + text[before..].chars().take(col).map(char::len_utf8).sum::<usize>();
            let whole = roxmltree::Document::parse(&text[..i]).is_ok();
            (if whole { "junk after document element" } else { "not well-formed (invalid token)" }, (line, col))
        }
        e => ("not well-formed (invalid token)", pos(&e.pos())),
    };
    format!("{what}: line {line}, column {col}")
}
/// What is wrong with a layout, or "" when it makes well-formed XML.
pub fn check(template: &str, pass_word: &str, fail_word: &str) -> String {
    if strip(template).is_empty() {
        return String::new();
    }
    let job = |n: &str| JobLine { name: n.into(), verdict: "PASS".into() };
    let jobs = [job("Top"), job("Bottom")];
    let b = Board { serial: "FIC12345678", result: "PASS", jobs: &jobs,
                    application: "demo_led_panel", when: now() };
    render(template, &b, pass_word, fail_word).err().unwrap_or_default()
}

/// The board's XML from the settings.
pub fn make(cfg: &Dict, b: &Board) -> Result<String, String> {
    let cfg = merged(&defaults(), Some(cfg));
    let text = |k: &str| str_or_empty(cfg.get(k));
    let template = text("template");
    if strip(&template).is_empty() {
        return Ok(build(b));
    }
    render(&template, b, &text("pass_word"), &text("fail_word"))
        .map_err(|e| format!("the XML layout in Settings > XML cannot be used: {e}"))
}

pub fn file_name(serial: &str, when: f64) -> String {
    format!("{}_{}.xml", windows_safe(serial), local(when).format("%Y%m%d_%H%M%S"))
}

fn write_atomic(folder: &Path, name: &str, data: &str) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(folder)?;
    let stem = name.strip_suffix(".xml").unwrap_or(name);
    let mut path = folder.join(name);
    let mut n = 1;
    while path.exists() {
        path = folder.join(format!("{stem}_{n}.xml"));
        n += 1;
    }
    let mut tmp = path.clone().into_os_string();
    tmp.push(TMP_SUFFIX);
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(data.as_bytes())?;
    f.sync_all()?;
    std::fs::rename(&tmp, &path)?;
    Ok(path)
}

/// Write the board's XML to both folders: (paths written, errors). An error in
/// one folder never stops the other.
pub fn write(cfg: &Dict, b: &Board) -> (Vec<PathBuf>, Vec<String>) {
    let cfg = merged(&defaults(), Some(cfg));
    let (mut written, mut errors) = (vec![], vec![]);
    if !truthy(cfg.get("enabled")) {
        return (written, errors);
    }
    let data = make(&cfg, b).unwrap_or_else(|e| {
        errors.push(e);
        build(b)
    });
    let name = file_name(b.serial, b.when);
    let folders = ["pickup_folder", "archive_folder"].map(|k| str_or_empty(cfg.get(k)));
    let mut seen: Vec<PathBuf> = vec![];
    for folder in &folders {
        let folder = strip(folder);
        if folder.is_empty() {
            continue;
        }
        let key = std::path::absolute(folder).unwrap_or_else(|_| folder.into());
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        match write_atomic(Path::new(folder), &name, &data) {
            Ok(p) => written.push(p),
            Err(e) => errors.push(format!("{folder}: {e}")),
        }
    }
    if folders.iter().all(String::is_empty) {
        errors.push("no folder chosen for the XML files (Settings > XML)".into());
    }
    (written, errors)
}

/// Delete the XML files directly in `folder` older than keep_days (at least 90).
pub fn purge(folder: &Path, keep_days: Option<&Value>, now: f64) -> Result<usize, String> {
    let keep = int_or(keep_days, MIN_KEEP_DAYS)?.max(MIN_KEEP_DAYS);
    let cutoff = now - keep as f64 * 86400.0;
    let Ok(entries) = std::fs::read_dir(folder) else { return Ok(0) };
    let mut n = 0;
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_lowercase();
        if !(name.ends_with(".xml") || name.ends_with(".xml.part")) {
            continue;
        }
        let Ok(meta) = std::fs::metadata(e.path()) else { continue };
        let age = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok());
        let old = age.is_some_and(|t| t.as_secs_f64() < cutoff);
        if meta.is_file() && old && std::fs::remove_file(e.path()).is_ok() {
            n += 1;
        }
    }
    Ok(n)
}

pub fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}
