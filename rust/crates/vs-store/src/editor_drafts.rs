//! Crash recovery for accepted recipe edits, kept outside the job folders.
//! Port of `core/editor_drafts.py`.
use crate::atomic;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;
use vs_core::py::{equal, to_str};

fn sha(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

pub fn path(root: &Path, pid: &str) -> PathBuf {
    root.join(".recovery").join(sha(pid.as_bytes()) + ".json")
}

/// What the draft was made from: the saved recipe and the reference picture.
fn base(folder: &Path) -> std::io::Result<Value> {
    let recipe = std::fs::read(folder.join("project.json"))?;
    let spec: Value = serde_json::from_slice(&recipe)?;
    let name = spec.get("reference_image").and_then(Value::as_str).unwrap_or("reference.png");
    let stamp = match std::fs::metadata(folder.join(name)) {
        Ok(m) => {
            let ns = m.modified()?.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as i64);
            json!([ns, m.len()])
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Value::Null,
        Err(e) => return Err(e),
    };
    Ok(json!([sha(&recipe), stamp]))
}

pub fn write(root: &Path, pid: &str, folder: &Path, spec: &Value, note: &str)
    -> std::io::Result<()> {
    std::fs::create_dir_all(root.join(".recovery"))?;
    let draft = json!({"pid": pid, "base": base(folder)?, "spec": spec, "note": note});
    atomic::write_json(&path(root, pid), &draft, None)
}

/// The draft (recipe, note) when it still belongs to the saved recipe and
/// differs from it. `usable` says whether its tools can be built.
pub fn read(root: &Path, pid: &str, folder: &Path, saved: &Value,
            usable: impl Fn(&Value) -> bool) -> Option<(Value, String)> {
    let data: Value = serde_json::from_slice(&std::fs::read(path(root, pid)).ok()?).ok()?;
    if data.get("pid")?.as_str()? != pid || *data.get("base")? != base(folder).ok()? {
        return None;
    }
    let spec = data.get("spec")?;
    if equal(spec, saved) || !spec.get("tools")?.is_array() || !usable(spec) {
        return None;
    }
    Some((spec.clone(), data.get("note").map_or(String::new(), to_str)))
}

pub fn clear(root: &Path, pid: &str) -> std::io::Result<()> {
    match std::fs::remove_file(path(root, pid)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}
