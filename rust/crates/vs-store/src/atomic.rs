//! Files written whole or not at all: beside the old one, forced to disk, then
//! put in its place in one step. Port of `core/atomic.py`.
use serde_json::Value;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A file's JSON. Windows Notepad puts a mark at the start of what it saves,
/// and such a job.json was refused.
pub fn parse<T: serde::de::DeserializeOwned>(data: &[u8]) -> serde_json::Result<T> {
    serde_json::from_slice(data.strip_prefix(b"\xef\xbb\xbf").unwrap_or(data))
}

pub fn write_bytes(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}.{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let done = (|| {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    })();
    if done.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    done
}

pub fn write_json(path: &Path, v: &Value, indent: Option<usize>) -> std::io::Result<()> {
    write_bytes(path, vs_core::pyjson::dumps(v, indent).as_bytes())
}
