//! Which pictures a result keeps, and what they are called.
//! Port of the rules in `core/result_images.py`.
use chrono::{DateTime, Local};
use serde_json::Value;
use std::path::PathBuf;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};
use vs_core::py::{str_or_empty, truthy, Dict};
use vs_core::xml_report::local;

/// `str.isalnum()`: letters and numbers by category, not Rust's wider set.
pub fn alnum(c: char) -> bool {
    matches!(c.general_category_group(), GeneralCategoryGroup::Letter | GeneralCategoryGroup::Number)
}

pub fn safe(name: &str) -> String {
    let s: String =
        name.chars().map(|c| if alnum(c) || c == '-' || c == '_' { c } else { '_' }).collect();
    if s.is_empty() { "job".into() } else { s }
}

fn on(cfg: &Dict, key: &str, default: bool) -> bool {
    cfg.get(key).map_or(default, |v| truthy(Some(v)))
}

/// (marked, clean): which pictures a result gets.
pub fn kinds(cfg: &Dict, verdict: &str) -> (bool, bool) {
    if on(cfg, "clean_good", true) {
        let good = verdict == "PASS";
        return (if good { on(cfg, "marked_good", false) } else { on(cfg, "marked_ng", true) }, true);
    }
    (on(cfg, "annotated", true), on(cfg, "original", false))
}

pub fn wanted(cfg: &Dict, verdict: &str) -> bool {
    if !truthy(cfg.get("folder")) || kinds(cfg, verdict) == (false, false) {
        return false;
    }
    match cfg.get("which").map_or(Some("all"), Value::as_str) {
        Some("all") => true,
        Some("fail") => verdict != "PASS",
        Some("pass") => verdict == "PASS",
        _ => false,
    }
}

pub fn day_folder(when: f64) -> String {
    local(when).format("%Y-%m-%d").to_string()
}

fn millis(dt: &DateTime<Local>) -> String {
    format!("{:03}", dt.timestamp_subsec_millis())
}

pub fn folder_for(cfg: &Dict, when: f64) -> PathBuf {
    let folder = PathBuf::from(str_or_empty(cfg.get("folder"))).join(day_folder(when));
    let sub = str_or_empty(cfg.get("subfolder"));
    if sub.is_empty() { folder } else { folder.join(sub) }
}

/// (marked path, clean path) for a result at time `when`.
pub fn paths_for(cfg: &Dict, job: &str, verdict: &str, when: f64) -> (PathBuf, PathBuf) {
    let dt = local(when);
    let word = if verdict == "PASS" { "ACCEPT" } else { "REJECT" };
    let code = str_or_empty(cfg.get("code"));
    let stem = if code.is_empty() {
        format!("{}_{}_{}_{word}", dt.format("%H%M%S"), millis(&dt), safe(job))
    } else {
        let day = dt.format("%Y-%m-%d_%H%M%S");
        format!("{}_{}_{day}_{}_{word}", safe(&code), safe(job), millis(&dt))
    };
    let ext = match cfg.get("format").and_then(Value::as_str) {
        Some("png") => ".png",
        Some("avif") => ".avif",
        _ => ".jpg",
    };
    let folder = folder_for(cfg, when);
    (folder.join(format!("{stem}{ext}")), folder.join(format!("{stem}_original{ext}")))
}
