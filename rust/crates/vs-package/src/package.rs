//! Export and import of packages (.vsp), one zip file:
//!
//! ```text
//!     manifest.json     what is inside: jobs, checks, versions, every file's SHA-256
//!     app/              the application folder (job.json and sides, or one model)
//!     runtime/models/   the networks its text and code checks read with
//! ```
//!
//! The Python app's packages open here and it imports ours. Ours carry no
//! Python: no engine sources, no loader at the top. `vision-run` runs one.
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use vs_core::pyjson;
use vs_engine::py::{int, str_of, truthy};
use vs_engine::{paths, PyErr, PyResult};
use vs_store::{job::Job, result_images::alnum};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

pub const FORMAT: &str = "vision-station-package";
pub const VERSION: i64 = 1;
const SKIP_DIRS: [&str; 5] = ["results", "dataset", "removed", "__pycache__", ".pytest_cache"];
const TEXT_TYPES: [&str; 4] = ["ocr", "ocv", "ocr_auto", "text_detect"];

pub(crate) fn os_error(p: &Path, e: std::io::Error) -> PyErr {
    PyErr::new(if e.kind() == std::io::ErrorKind::NotFound { "FileNotFoundError" } else { "OSError" }, match e.raw_os_error() {
        // as Python words it
        Some(n) => format!("[Errno {n}] {}: {}", e.to_string().split(" (os error").next().unwrap_or(""), vs_engine::py::quoted(&p.to_string_lossy())),
        None => format!("{}: {e}", p.display()),
    })
}
fn bad_zip(e: zip::result::ZipError) -> PyErr {
    use zip::result::ZipError as Z;
    match e {
        Z::Io(e) => PyErr::new("OSError", e.to_string()),
        Z::FileNotFound => PyErr::new("KeyError", "There is no item named 'manifest.json' in the archive"),
        e => PyErr::new("BadZipFile", e.to_string()),
    }
}
fn damaged(e: std::io::Error) -> PyErr {
    PyErr::new("BadZipFile", e.to_string())
}
pub(crate) fn open_zip(path: &Path) -> PyResult<ZipArchive<File>> {
    ZipArchive::new(File::open(path).map_err(|e| os_error(path, e))?).map_err(|e| match e {
        zip::result::ZipError::InvalidArchive(_) => PyErr::new("BadZipFile", "File is not a zip file"),
        e => bad_zip(e),
    })
}
pub(crate) fn read_json(p: &Path) -> PyResult<Value> {
    let data = std::fs::read(p).map_err(|e| os_error(p, e))?;
    vs_store::atomic::parse(&data).map_err(|e| PyErr::new("JSONDecodeError", format!("{}: {e}", p.display())))
}
fn name_of(p: &Path) -> String {
    p.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned())
}
/// `d.get(k, default)` as text.
pub(crate) fn named(v: &Value, k: &str, or: &str) -> String {
    v.get(k).map_or(or.into(), str_of)
}

// ---------------------------------------------------------------- export
/// What goes into a package beside the application itself.
#[derive(Debug, Clone, Copy)]
pub struct Export {
    /// the pictures and weights only a later teaching run needs: large
    pub training: bool,
    /// the networks its text and code checks read with
    pub networks: bool,
}
impl Default for Export {
    fn default() -> Self {
        Export { training: false, networks: true }
    }
}

fn describe(app: &Path) -> PyResult<(Value, &'static str, Vec<Value>)> {
    let one = |id: &str, name: Value, spec: &Value| -> PyResult<Value> {
        let tools = spec.get("tools").and_then(Value::as_array).into_iter().flatten().map(|t| {
            let get = |k: &str| t.get(k).cloned().ok_or_else(|| PyErr::new("KeyError", format!("'{k}'")));
            Ok(json!({"id": get("id")?, "type": get("type")?}))
        }).collect::<PyResult<Vec<_>>>()?;
        Ok(json!({"id": id, "name": name, "tools": tools}))
    };
    if Job::is_job(app) {
        let spec = read_json(&app.join("job.json"))?;
        let name = spec.get("name").filter(|v| truthy(Some(v))).cloned().unwrap_or(name_of(app).into());
        let jobs = sides(app)?.into_iter()
            .map(|(id, name, folder)| one(&id, name.into(), &read_json(&folder.join("project.json"))?)).collect::<PyResult<_>>()?;
        return Ok((name, "job", jobs));
    }
    let (id, spec) = (name_of(app), read_json(&app.join("project.json"))?);
    let name = spec.get("name").cloned().unwrap_or(id.as_str().into());
    let jobs = vec![one(&id, name.clone(), &spec)?];
    Ok((name, "model", jobs))
}
/// (id, name, folder) of a job's sides, in order.
pub(crate) fn sides(app: &Path) -> PyResult<Vec<(String, String, PathBuf)>> {
    let job = Job::load(app).map_err(|e| os_error(&app.join("job.json"), e))?;
    Ok(job.sides().into_iter().map(|(id, name)| {
        let folder = job.side_folder(&id);
        let name = if name.is_empty() { id.clone() } else { name };
        (id, name, folder)
    }).collect())
}

struct Entry {
    file: PathBuf,
    name: String,
    method: CompressionMethod,
}
fn listed(d: &Path) -> PyResult<Vec<(String, PathBuf)>> {
    let mut v = vec![];
    for e in std::fs::read_dir(d).map_err(|e| os_error(d, e))? {
        let e = e.map_err(|e| os_error(d, e))?;
        v.push((e.file_name().to_string_lossy().into_owned(), e.path()));
    }
    v.sort();
    Ok(v)
}
/// Left out: records and pictures of runs, and, unless asked for, what only a
/// later teaching run reads.
fn gather(d: &Path, at: &str, training: bool, out: &mut Vec<Entry>) -> PyResult<()> {
    let advanced = name_of(d) == "advanced";
    let (dirs, files): (Vec<_>, Vec<_>) = listed(d)?.into_iter().partition(|e| e.1.is_dir());
    for (f, file) in files {
        let weights = advanced && matches!(f.as_str(), "model.pt" | "model.vfm");
        if f.ends_with(".pyc") || f.ends_with(".partial") || (weights && !training) {
            continue;
        }
        out.push(Entry { file, name: format!("{at}/{f}"), method: CompressionMethod::Deflated });
    }
    for (n, p) in dirs {
        let taught = n == "training" || (n == "good" && advanced);
        if SKIP_DIRS.contains(&n.as_str()) || (taught && !training) || p.is_symlink() {
            continue;
        }
        gather(&p, &format!("{at}/{n}"), training, out)?;
    }
    Ok(())
}
fn networks(types: &BTreeSet<String>, out: &mut Vec<Entry>) -> PyResult<()> {
    let text = TEXT_TYPES.iter().any(|t| types.contains(*t));
    for (on, kind, ends) in [(text, "ocr", &[".onnx", ".txt"][..]), (text || types.contains("code_read"), "cvai", &[".onnx"][..])] {
        let d = paths::model(kind);
        if !on || !d.is_dir() {
            continue;
        }
        let wanted = |e: &(String, PathBuf)| ends.iter().any(|x| e.0.ends_with(x));
        out.extend(listed(&d)?.into_iter().filter(wanted).map(|(f, file)| {
            Entry { file, name: format!("runtime/models/{kind}/{f}"), method: CompressionMethod::Stored }
        }));
    }
    Ok(())
}

/// Write `app` -- a job's folder or one model's -- as a package. Returns its
/// manifest.
pub fn export_package(app: &Path, out: &Path, o: Export) -> PyResult<Value> {
    let app = std::path::absolute(app).map_err(|e| os_error(app, e))?;
    let out = std::path::absolute(out).map_err(|e| os_error(out, e))?;
    let (name, kind, jobs) = describe(&app)?;
    let types: BTreeSet<String> = jobs.iter().flat_map(|j| j["tools"].as_array().into_iter().flatten()).map(|t| str_of(&t["type"])).collect();
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d).map_err(|e| os_error(d, e))?;
    }
    let mut entries = vec![];
    gather(&app, "app", o.training, &mut entries)?;
    let own = entries.len();
    if o.networks {
        networks(&types, &mut entries)?;
    }
    // every file's SHA-256: a damaged copy, or a file swapped, added or
    // changed later, is refused. Not a signature: a check against accidents.
    let mut files = Map::new();
    for e in &entries {
        files.insert(e.name.clone(), sha256_file(&e.file)?.into());
    }
    let manifest = json!({
        "format": FORMAT, "version": VERSION, "name": name, "kind": kind,
        "created": chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string(), "jobs": jobs,
        "tool_types": types, "requires": ["Vision Station"],
        "runtime_included": false, "training_included": o.training,
        // read by nobody but people: why there is no loader to import
        "made_by": format!("Vision Station {} (Rust)", env!("CARGO_PKG_VERSION")),
        "networks_included": entries.len() > own,
        "note": "No Python inside: import this package in Vision Station, or run it with vision-run.",
        "files": files});
    let mut tmp = out.as_os_str().to_owned();
    tmp.push(".partial");
    let tmp = PathBuf::from(tmp);
    let done = pack(&tmp, &manifest, &entries).and_then(|_| std::fs::rename(&tmp, &out).map_err(|e| os_error(&out, e)));
    if done.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    done.map(|_| manifest)
}
fn pack(tmp: &Path, manifest: &Value, entries: &[Entry]) -> PyResult<()> {
    let io = |e| os_error(tmp, e);
    let mut z = ZipWriter::new(File::create(tmp).map_err(io)?);
    let plain = SimpleFileOptions::default().last_modified_time(stamp(std::time::SystemTime::now()));
    z.start_file("manifest.json", plain).map_err(bad_zip)?;
    z.write_all(pyjson::dumps(manifest, Some(2)).as_bytes()).map_err(io)?;
    for e in entries {
        let mut f = File::open(&e.file).map_err(|x| os_error(&e.file, x))?;
        let m = f.metadata().map_err(|x| os_error(&e.file, x))?;
        let o = plain.compression_method(e.method).large_file(m.len() > 0xF000_0000)
            .last_modified_time(m.modified().map(stamp).unwrap_or_default());
        z.start_file(e.name.as_str(), o).map_err(bad_zip)?;
        std::io::copy(&mut f, &mut z).map_err(io)?;
    }
    z.finish().map_err(bad_zip)?.sync_all().map_err(io)
}
fn stamp(t: std::time::SystemTime) -> zip::DateTime {
    use chrono::{Datelike, Timelike};
    let t: chrono::DateTime<chrono::Local> = t.into();
    let at = |v: u32| v as u8;
    zip::DateTime::from_date_and_time(t.year().clamp(0, 9999) as u16, at(t.month()), at(t.day()), at(t.hour()), at(t.minute()), at(t.second()))
        .unwrap_or_default()
}

fn hash<D: Digest>(mut from: impl Read) -> std::io::Result<String> {
    let (mut h, mut b) = (D::new(), vec![0; 1 << 20]);
    loop {
        match from.read(&mut b)? {
            0 => return Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect()),
            n => h.update(&b[..n]),
        }
    }
}
pub(crate) fn sha256_file(p: &Path) -> PyResult<String> {
    File::open(p).and_then(hash::<Sha256>).map_err(|e| os_error(p, e))
}
pub(crate) fn sha1_file(p: &Path) -> PyResult<String> {
    File::open(p).and_then(hash::<sha1::Sha1>).map_err(|e| os_error(p, e))
}

// ---------------------------------------------------------------- checking
/// The package, or its unpacked copy, is not what was exported.
pub const DAMAGED: &str = "PackageDamaged";
type Sums = BTreeMap<String, String>;

fn sums(manifest: &Value) -> Option<Sums> {
    let f = manifest.get("files")?.as_object().filter(|f| !f.is_empty())?;
    Some(f.iter().map(|(k, v)| (k.clone(), str_of(v))).collect())
}
fn compare(listed: &Sums, found: &Sums, place: &Path, extras: bool) -> PyResult<()> {
    let not_in = |a: &Sums, b: &Sums| a.keys().filter(|k| !b.contains_key(*k)).cloned().collect::<Vec<_>>();
    let changed = listed.iter().filter(|(k, v)| found.get(*k).is_some_and(|f| f != *v)).map(|q| q.0.clone()).collect();
    let bits: Vec<String> = [("missing", not_in(listed, found)), ("added", if extras { not_in(found, listed) } else { vec![] }), ("changed", changed)]
        .into_iter().filter(|b| !b.1.is_empty()).map(|(what, n)| {
            let more = if n.len() > 3 { format!(" (+{} more)", n.len() - 3) } else { String::new() };
            format!("{what} {}{more}", n[..n.len().min(3)].join(", "))
        }).collect();
    if bits.is_empty() {
        return Ok(());
    }
    Err(PyErr::new(DAMAGED, format!("{} is damaged or was changed after export: {}", place.display(), bits.join("; "))))
}
/// Every file in a package against the list in its manifest. Packages made
/// before the list existed have none and are not checked.
pub fn verify_zip(path: &Path, manifest: &Value) -> PyResult<()> {
    let Some(listed) = sums(manifest) else { return Ok(()) };
    let mut z = open_zip(path)?;
    let mut found = Sums::new();
    for i in 0..z.len() {
        let f = z.by_index(i).map_err(bad_zip)?;
        let name = f.name().to_string();
        if !name.ends_with('/') && name != "manifest.json" {
            found.insert(name, hash::<Sha256>(f).map_err(damaged)?);
        }
    }
    compare(&listed, &found, path, true)
}
/// An unpacked package against its manifest. Files made beside them later are
/// not counted.
pub fn verify_folder(root: &Path, manifest: &Value) -> PyResult<()> {
    let Some(listed) = sums(manifest) else { return Ok(()) };
    let mut found = Sums::new();
    for rel in listed.keys() {
        let full = rel.split('/').fold(root.to_path_buf(), |d, p| d.join(p));
        if full.is_file() {
            found.insert(rel.clone(), sha256_file(&full)?);
        }
    }
    compare(&listed, &found, root, false)
}
pub fn read_manifest(path: &Path) -> PyResult<Value> {
    let mut z = open_zip(path)?;
    let mut text = vec![];
    z.by_name("manifest.json").map_err(bad_zip)?.read_to_end(&mut text).map_err(damaged)?;
    let m: Value = serde_json::from_slice(&text).map_err(|e| PyErr::new("JSONDecodeError", e.to_string()))?;
    if m.get("format").and_then(Value::as_str) != Some(FORMAT) {
        return Err(PyErr::value(format!("{} is not a Vision Station package", path.display())));
    }
    if m.get("version").map_or(Ok(0), int)? > VERSION {
        return Err(PyErr::value(format!("{} was made by a newer Vision Station (package version {}); update the runtime",
                                        path.display(), str_of(&m["version"]))));
    }
    Ok(m)
}

// ---------------------------------------------------------------- import
/// Where a file of the package goes under `dest`, or None when its name
/// would put it anywhere else.
fn inside(dest: &Path, rel: &str) -> Option<PathBuf> {
    let mut at: Vec<&std::ffi::OsStr> = vec![];
    for c in Path::new(rel).components() {
        match c {
            // a colon on Windows names a drive or a hidden stream of a file
            Component::Normal(n) if cfg!(windows) && n.to_string_lossy().contains(':') => return None,
            Component::Normal(n) => at.push(n),
            Component::ParentDir => {
                at.pop()?;
            }
            Component::CurDir => {}
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    (!at.is_empty()).then(|| dest.join(at.iter().collect::<PathBuf>()))
}
/// Unpack what stands under `under` in the package. Every name is looked at
/// before anything is written.
pub fn unpack(path: &Path, dest: &Path, under: &str) -> PyResult<()> {
    let mut z = open_zip(path)?;
    let mut out = vec![];
    for i in 0..z.len() {
        let f = z.by_index_raw(i).map_err(bad_zip)?;
        let Some(rel) = f.name().strip_prefix(under).filter(|r| !r.is_empty()) else { continue };
        let to = inside(dest, rel);
        if rel.ends_with('/') && (to.is_some() || !under.is_empty()) {
            continue; // a folder comes with its files
        }
        out.push((i, to.ok_or_else(|| PyErr::value(format!("unsafe path in package: {}", f.name())))?));
    }
    for (i, to) in out {
        if let Some(d) = to.parent() {
            std::fs::create_dir_all(d).map_err(|e| os_error(d, e))?;
        }
        let mut f = z.by_index(i).map_err(bad_zip)?;
        let mut w = File::create(&to).map_err(|e| os_error(&to, e))?;
        std::io::copy(&mut f, &mut w).map_err(|e| match e.kind() {
            std::io::ErrorKind::InvalidData | std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Other => damaged(e),
            _ => os_error(&to, e),
        })?;
    }
    Ok(())
}
/// Unpack a package's application into the projects folder, under a name that
/// overwrites nothing. Returns the new application's id.
pub fn import_package(path: &Path, projects: &Path) -> PyResult<String> {
    let m = read_manifest(path)?;
    let name = m.get("name").and_then(Value::as_str).ok_or_else(|| PyErr::new("KeyError", "'name'"))?;
    let id: String = name.to_lowercase().chars().map(|c| if alnum(c) { c } else { '_' }).collect();
    let base = Some(id.trim_matches('_')).filter(|b| !b.is_empty()).unwrap_or("imported");
    let (mut id, mut n) = (base.to_string(), 2);
    while projects.join(&id).exists() {
        id = format!("{base}_{n}");
        n += 1;
    }
    verify_zip(path, &m)?; // damaged or changed: nothing is unpacked
    let own = projects.join(&id);
    unpack(path, &own, "app/").inspect_err(|_| {
        // nothing of that name was there: no half a job stays, as in Python
        let _ = std::fs::remove_dir_all(&own);
    })?;
    Ok(id)
}
