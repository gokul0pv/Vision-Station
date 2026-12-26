//! A job file (`job.json`) and its sides: add, rename, remove, posted items.
//! Port of the file rules of `core/job.py`, with the 22 December 2026 fixes: a
//! removed side takes its posted result columns with it, and a change that
//! cannot be written changes nothing.
use crate::atomic;
use crate::result_images::alnum;
use vs_core::py::Dict;
use serde_json::{json, Value};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// How long a delete waits for a busy folder before leaving it to be moved the
/// next time the project is opened.
pub const REMOVE_WAIT: Duration = Duration::from_millis(1500);
const ID_MAX: usize = 40;

pub struct Job {
    pub folder: PathBuf,
    pub spec: Value,
}

fn text<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or("")
}

/// Folder names Windows keeps for its devices.
fn reserved(s: &str) -> bool {
    let port = |p: &str| {
        s.strip_prefix(p).is_some_and(|n| n.len() == 1 && ("1"..="9").contains(&n))
    };
    matches!(s, "con" | "prn" | "aux" | "nul") || port("com") || port("lpt")
}

impl Job {
    pub fn create(folder: &Path, name: &str) -> io::Result<Self> {
        std::fs::create_dir_all(folder.join("sides"))?;
        let job = Job { folder: folder.into(), spec: json!({"name": name, "sides": []}) };
        job.write(&job.spec)?;
        Ok(job)
    }
    pub fn load(folder: &Path) -> io::Result<Self> {
        let spec = atomic::parse(&std::fs::read(folder.join("job.json"))?)?;
        Ok(Job { folder: folder.into(), spec })
    }
    pub fn is_job(folder: &Path) -> bool {
        folder.join("job.json").exists()
    }
    fn write(&self, spec: &Value) -> io::Result<()> {
        atomic::write_json(&self.folder.join("job.json"), spec, Some(2))
    }
    /// The new recipe takes effect only once it is on disk.
    fn commit(&mut self, spec: Value) -> io::Result<()> {
        self.write(&spec)?;
        self.spec = spec;
        Ok(())
    }
    pub fn id(&self) -> String {
        self.folder.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned())
    }
    /// (id, name) of every side, in order.
    pub fn sides(&self) -> Vec<(String, String)> {
        let all = self.spec.get("sides").and_then(Value::as_array);
        all.into_iter().flatten().map(|m| (text(m, "id").into(), text(m, "name").into())).collect()
    }
    pub fn side_folder(&self, side: &str) -> PathBuf {
        self.folder.join("sides").join(side)
    }

    pub fn unique_side_id(&self, name: &str) -> String {
        let id: String =
            name.to_lowercase().chars().map(|c| if alnum(c) { c } else { '_' }).collect();
        let or_job = |s: &str| if s.is_empty() { "job".to_string() } else { s.to_string() };
        let short: String = or_job(id.trim_matches('_')).chars().take(ID_MAX).collect();
        let mut base = or_job(short.trim_matches('_'));
        if reserved(&base) {
            base = format!("job_{base}");
        }
        let sides = self.sides();
        let used = |s: &str| sides.iter().any(|x| x.0 == s) || self.side_folder(s).exists();
        let mut sid = base.clone();
        let mut n = 2;
        while used(&sid) {
            sid = format!("{base}_{n}");
            n += 1;
        }
        sid
    }

    /// Add a side whose folder already holds its reference picture.
    pub fn add_side(&mut self, side: &str, name: &str, tools: &Value) -> io::Result<()> {
        self.add_side_with(side, name, tools, &Dict::new())
    }
    /// With more keys of its recipe (where its pictures come from). They are
    /// written with the recipe, before the job is listed: a job without them
    /// would inspect its own teach picture and always pass.
    pub fn add_side_with(&mut self, side: &str, name: &str, tools: &Value, extra: &Dict) -> io::Result<()> {
        let folder = self.side_folder(side);
        std::fs::create_dir_all(folder.join("models"))?;
        let mut recipe = Dict::from_iter([("id".to_string(), json!(side)), ("name".to_string(), json!(name)), ("tools".to_string(), tools.clone())]);
        recipe.extend(extra.clone());
        let recipe = Value::Object(recipe);
        atomic::write_json(&folder.join("project.json"), &recipe, Some(2))?;
        let mut spec = self.spec.clone();
        if let Some(s) = spec["sides"].as_array_mut() {
            s.push(json!({"id": side, "name": name}));
        } else {
            spec["sides"] = json!([{"id": side, "name": name}]);
        }
        self.commit(spec)
    }

    pub fn rename_side(&mut self, side: &str, name: &str) -> io::Result<()> {
        let mut spec = self.spec.clone();
        for m in spec["sides"].as_array_mut().into_iter().flatten() {
            if text(m, "id") == side {
                m["name"] = json!(name);
            }
        }
        self.commit(spec)
    }

    /// Another side already has this name, in any letter case.
    pub fn name_taken(&self, name: &str, except: Option<&str>) -> Option<String> {
        let key = |s: &str| vs_core::py::strip(s).to_lowercase();
        let taken = self.sides().into_iter().find(|s| Some(&*s.0) != except && key(&s.1) == key(name));
        taken.map(|s| s.1)
    }

    /// The side's folder moved to removed/ in one rename, never a copy: its new
    /// place, or None when it is still in use after `wait`.
    fn to_removed(&self, side: &str, now: f64, wait: Duration) -> io::Result<Option<PathBuf>> {
        let root = self.folder.join("removed");
        std::fs::create_dir_all(&root)?;
        let base = format!("{side}_{}", now as i64);
        let mut dst = root.join(&base);
        let mut n = 2;
        while dst.exists() {
            dst = root.join(format!("{base}_{n}"));
            n += 1;
        }
        let end = Instant::now() + wait;
        while std::fs::rename(self.side_folder(side), &dst).is_err() {
            if Instant::now() >= end {
                let _ = std::fs::remove_dir(&root); // only when empty
                return Ok(None);
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        Ok(Some(dst))
    }
    /// Folders of deleted jobs that were in use then, moved to removed/ now if
    /// nothing holds them any more. Never a job that is listed.
    pub fn move_leftovers(folder: &Path, now: f64) -> io::Result<()> {
        if !Self::is_job(folder) {
            return Ok(());
        }
        let mut job = Self::load(folder)?;
        let left = job.leftover();
        if left.is_empty() {
            return Ok(());
        }
        let listed = job.sides();
        let mut still = vec![];
        for s in &left {
            if !listed.iter().any(|x| x.0 == *s) && job.side_folder(s).is_dir() && job.to_removed(s, now, Duration::ZERO)?.is_none() {
                still.push(s.clone());
            }
        }
        if still == left {
            return Ok(());
        }
        let mut spec = job.spec.clone();
        if let Some(o) = spec.as_object_mut() {
            o.shift_remove("leftover");
            if !still.is_empty() {
                o.insert("leftover".into(), json!(still));
            }
        }
        job.commit(spec)
    }
    fn leftover(&self) -> Vec<String> {
        let all = self.spec.get("leftover").and_then(Value::as_array);
        all.into_iter().flatten().filter_map(Value::as_str).map(String::from).collect()
    }

    /// Take a side out of the job. Its folder is moved to removed/, then
    /// job.json is changed. Windows moves no folder while any program holds a
    /// file in it, and then a job could not be deleted at all: such a folder
    /// stays where it is, whole, its name under "leftover", and is moved later
    /// (`move_leftovers`). False then, true when it was moved.
    pub fn remove_side(&mut self, side: &str, now: f64, wait: Duration) -> io::Result<bool> {
        let src = self.side_folder(side);
        let there = src.is_dir();
        let moved = if there { self.to_removed(side, now, wait)? } else { None };
        let gone = !there || moved.is_some();
        let mut spec = self.spec.clone();
        if !gone {
            let mut left = self.leftover();
            left.retain(|s| s != side);
            left.push(side.into());
            spec["leftover"] = json!(left);
        }
        if let Some(s) = spec["sides"].as_array_mut() {
            s.retain(|m| text(m, "id") != side);
        }
        let full = format!("{}/{side}", self.id());
        if let Some(p) = spec.get_mut("posted").and_then(Value::as_array_mut) {
            p.retain(|i| {
                let owner = i.as_str().and_then(|s| s.rsplit_once('/')).map_or("", |o| o.0);
                owner != side && owner != full
            });
        }
        let done = self.commit(spec);
        if let (Err(_), Some(dst)) = (&done, moved) {
            let _ = std::fs::rename(dst, src); // put back: the job stays as it was
        }
        done.map(|()| gone)
    }

    pub fn set_posted(&mut self, items: &[String]) -> io::Result<()> {
        let mut spec = self.spec.clone();
        spec["posted"] = json!(items);
        self.commit(spec)
    }
}
