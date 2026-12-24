//! Where the program's own files are: beside the program, as shipped.
//! `VS_HOME` names another folder (tests, or a program run from its build).
use std::path::{Path, PathBuf};
use std::sync::RwLock;

/// Folders of unpacked packages, whose own networks are used for what is not
/// beside the program.
static PACKED: RwLock<Vec<PathBuf>> = RwLock::new(vec![]);

/// The folder the program is in.
pub fn home() -> PathBuf {
    if let Some(d) = std::env::var_os("VS_HOME").filter(|d| !d.is_empty()) {
        return d.into();
    }
    std::env::current_exe().ok().and_then(|e| Some(e.parent()?.to_path_buf())).unwrap_or_else(|| ".".into())
}
/// A file under models/, e.g. `model("ocr/det_small.onnx")`: the program's
/// own, or the one a loaded package brought.
pub fn model(rel: &str) -> PathBuf {
    let own = rel.split('/').fold(home().join("models"), |d, p| d.join(p));
    if own.exists() {
        return own;
    }
    let packed = PACKED.read().unwrap_or_else(|e| e.into_inner());
    packed.iter().map(|m| m.join(rel)).find(|p| p.exists()).unwrap_or(own)
}
/// Networks a package carries: its `runtime/models`.
pub fn also_models(folder: &Path) {
    let mut v = PACKED.write().unwrap_or_else(|e| e.into_inner());
    if folder.is_dir() && !v.iter().any(|m| m == folder) {
        v.push(folder.into());
    }
}
pub fn projects() -> PathBuf {
    std::env::var_os("VS_PROJECTS").map_or_else(|| home().join("projects"), PathBuf::from)
}
pub fn logs() -> PathBuf {
    home().join("logs")
}
