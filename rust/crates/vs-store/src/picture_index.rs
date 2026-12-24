//! Every saved result picture, searchable as you type.
//! Port of `core/picture_index.py`.
use crate::result_images::safe;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf, MAIN_SEPARATOR};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};
use vs_core::xml_report::local;

const MAX_DEPTH: usize = 4;
const EXT: [&str; 7] = ["jpg", "jpeg", "png", "avif", "bmp", "tif", "tiff"];

#[derive(Clone, Debug)]
pub struct Picture {
    pub path: String,
    pub day: String,
    pub code: String,
    pub job: String,
    pub verdict: &'static str,
    pub time: String,
    pub original: bool,
    pub mtime: f64,
    pub key: String,
    /// the results folder it was found in
    pub root: String,
}

/// Do the characters follow the pattern? '0' stands for any digit.
fn like(s: &str, pattern: &str) -> bool {
    let digit = |c: char| c.is_ascii_digit();
    s.chars().count() == pattern.chars().count()
        && s.chars().zip(pattern.chars()).all(|(c, p)| if p == '0' { digit(c) } else { c == p })
}

fn hms(t: &str) -> String {
    format!("{}:{}:{}", &t[..2], &t[2..4], &t[4..6])
}

fn stem_of(p: &str) -> &str {
    let start = p.rfind(['/', MAIN_SEPARATOR]).map_or(0, |i| i + 1);
    let name = &p[start..];
    // a name of leading dots only has no extension, as os.path.splitext
    let lead = name.len() - name.trim_start_matches('.').len();
    match name[lead..].rfind('.') {
        Some(i) if i + lead > 0 => &p[..start + lead + i],
        _ => p,
    }
}

impl Picture {
    pub fn new(path: &str, root: &str, mtime: f64) -> Self {
        let rel = Path::new(path).strip_prefix(root).map_or(path.into(), |p| p.to_string_lossy());
        let slashed = rel.replace('\\', "/");
        let mut folders: Vec<&str> = slashed.split('/').collect();
        let name = folders.pop().unwrap_or("");
        let is_day = |p: &&str| like(p, "0000-00-00");
        let mut day = folders.iter().find(|p| is_day(p)).map_or("", |p| p).to_string();
        let code = folders.last().filter(|p| !is_day(p)).map_or("", |p| p).to_string();
        let full = stem_of(name);
        let stem = full.strip_suffix("_original").unwrap_or(full);
        let original = stem.len() != full.len();
        let verdict = ["ACCEPT", "REJECT"]
            .into_iter()
            .find(|v| stem.strip_suffix(v).is_some_and(|s| s.ends_with('_')))
            .unwrap_or("");
        let bare = if verdict.is_empty() { stem } else { &stem[..stem.len() - 7] };
        let key = rel.to_lowercase();
        // CODE_Job_2026-12-10_143502_118
        let at = bare.char_indices().rev().nth(21).map(|(i, _)| i);
        if let Some(i) = at.filter(|&i| like(&bare[i..], "_0000-00-00_000000_000") && bare[i..].is_ascii()) {
            let head = &bare[..i];
            let pre = if code.is_empty() { String::new() } else { safe(&code) + "_" };
            let job = match head.strip_prefix(&pre).filter(|_| !pre.is_empty()) {
                Some(j) => j,
                None => head.split_once('_').map_or("", |p| p.1),
            };
            let job = if job.is_empty() { head } else { job }.replace('_', " ");
            if day.is_empty() {
                day = bare[i + 1..i + 11].into();
            }
            let time = hms(&bare[i + 12..i + 18]);
            return Picture { path: path.into(), day, code, job, verdict, time, original, mtime, key, root: root.into() };
        }
        let timed = stem.get(..11).filter(|s| like(s, "000000_000_"));
        let time = timed.map_or_else(|| local(mtime).format("%H:%M:%S").to_string(), hms);
        if day.is_empty() {
            day = local(mtime).format("%Y-%m-%d").to_string();
        }
        let mut job = if timed.is_some() { &stem[11..] } else { stem };
        for tail in ["_ACCEPT", "_REJECT"] {
            job = job.strip_suffix(tail).unwrap_or(job);
        }
        let job = job.replace('_', " ");
        Picture { path: path.into(), day, code, job, verdict, time, original, mtime, key, root: root.into() }
    }
}

fn mtime(p: &Path) -> Option<f64> {
    let t = std::fs::metadata(p).ok()?.modified().ok()?;
    t.duration_since(UNIX_EPOCH).ok().map(|d| d.as_secs_f64())
}

fn walk(root: &Path, depth: usize, out: &mut Vec<(String, f64)>) {
    let Ok(entries) = std::fs::read_dir(root) else { return };
    for e in entries.flatten() {
        let Ok(t) = e.file_type() else { continue };
        let p = e.path();
        if t.is_dir() {
            if depth < MAX_DEPTH {
                walk(&p, depth + 1, out);
            }
            continue;
        }
        let text = p.to_string_lossy().into_owned();
        let ext = text[stem_of(&text).len()..].to_lowercase();
        if ext.strip_prefix('.').is_some_and(|x| EXT.contains(&x)) {
            out.extend(mtime(&p).map(|m| (text, m)));
        }
    }
}

/// `os.path.normcase`: Windows paths compare without case.
fn norm(p: &str) -> String {
    if cfg!(windows) { p.replace('/', "\\").to_lowercase() } else { p.into() }
}

#[derive(Default)]
struct Inner {
    roots: Vec<String>,
    items: HashMap<String, Arc<Picture>>,
    order: Vec<String>,
    sorted: Vec<Arc<Picture>>,
    dirty: bool,
    version: u64,
    scanning: bool,
}

/// Built and added to from background threads while a window searches it.
#[derive(Default)]
pub struct PictureIndex(Mutex<Inner>);

impl PictureIndex {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
    pub fn set_roots(&self, roots: &[&str]) {
        let mut out: Vec<String> = vec![];
        for r in roots.iter().filter(|r| !r.is_empty()) {
            let a = std::path::absolute(r).unwrap_or_else(|_| PathBuf::from(r));
            let a = a.to_string_lossy().trim_end_matches(MAIN_SEPARATOR).to_string();
            if !out.iter().any(|o| norm(o) == norm(&a)) {
                out.push(a);
            }
        }
        self.lock().roots = out;
    }
    fn put(inner: &mut Inner, p: Picture) {
        let k = norm(&p.path);
        if inner.items.insert(k.clone(), Arc::new(p)).is_none() {
            inner.order.push(k);
        }
    }
    pub fn roots(&self) -> Vec<String> {
        self.lock().roots.clone()
    }
    pub fn scanning(&self) -> bool {
        self.lock().scanning
    }
    /// `scan` on a thread of its own, unless one goes on already.
    pub fn scan_in_background(self: &Arc<Self>) {
        if std::mem::replace(&mut self.lock().scanning, true) {
            return;
        }
        let me = self.clone();
        let done = |me: &Self| me.lock().scanning = false;
        let started = std::thread::Builder::new().name("picture-index".into()).spawn(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| me.scan()));
            done(&me);
        });
        if started.is_err() {
            done(self);
        }
    }
    /// Walk every root again; pictures deleted since are dropped.
    pub fn scan(&self) {
        let roots = self.lock().roots.clone();
        let mut fresh = Inner::default();
        for root in &roots {
            let mut found = vec![];
            walk(Path::new(root), 0, &mut found);
            for (p, m) in found {
                Self::put(&mut fresh, Picture::new(&p, root, m));
            }
        }
        let mut i = self.lock();
        (i.items, i.order) = (fresh.items, fresh.order);
        i.dirty = true;
        i.version += 1;
    }
    /// Pictures just written; ones outside every root are ignored.
    pub fn add(&self, paths: &[String]) {
        let mut i = self.lock();
        for p in paths {
            let inside = |r: &&String| norm(p).starts_with(&(norm(r) + std::path::MAIN_SEPARATOR_STR));
            let Some(root) = i.roots.iter().find(inside).cloned() else { continue };
            let now = || SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
            let m = mtime(Path::new(p)).unwrap_or_else(now);
            Self::put(&mut i, Picture::new(p, &root, m));
        }
        i.dirty = true;
        i.version += 1;
    }
    pub fn remove(&self, paths: &[String]) {
        let mut i = self.lock();
        for p in paths {
            let k = norm(p);
            if i.items.remove(&k).is_some() {
                i.order.retain(|o| *o != k);
            }
        }
        i.dirty = true;
        i.version += 1;
    }
    pub fn version(&self) -> u64 {
        self.lock().version
    }
    pub fn len(&self) -> usize {
        self.lock().items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn newest_first(&self) -> Vec<Arc<Picture>> {
        let mut i = self.lock();
        if i.dirty {
            let mut v: Vec<_> = i.order.iter().filter_map(|k| i.items.get(k).cloned()).collect();
            v.sort_by(|a, b| b.mtime.total_cmp(&a.mtime));
            i.sorted = v;
            i.dirty = false;
        }
        i.sorted.clone()
    }
    /// (pictures, total matching): the exact barcode first, then barcodes
    /// starting with it, then the rest, each newest first.
    pub fn search(&self, query: &str, limit: usize, verdict: Option<&str>, originals: bool)
        -> (Vec<Arc<Picture>>, usize) {
        let query = query.to_lowercase();
        let words: Vec<&str> = query.split(vs_core::py::is_space).filter(|w| !w.is_empty()).collect();
        let whole = words.join(" ");
        let items = self.newest_first();
        let marked: HashSet<&str> = if originals { HashSet::new() } else {
            items.iter().filter(|p| !p.original).map(|p| stem_of(&p.path)).collect()
        };
        let mut groups: [Vec<Arc<Picture>>; 3] = Default::default();
        for p in &items {
            if verdict.is_some_and(|v| !v.is_empty() && p.verdict != v) {
                continue;
            }
            let twin = || stem_of(&p.path).strip_suffix("_original").is_some_and(|s| marked.contains(s));
            if !originals && p.original && twin() {
                continue;
            }
            if !words.iter().all(|w| p.key.contains(w)) {
                continue;
            }
            let c = p.code.to_lowercase();
            let g = if whole.is_empty() || !c.starts_with(&whole) { 2 } else { usize::from(c != whole) };
            groups[g].push(p.clone());
        }
        let mut found = groups.concat();
        let total = found.len();
        found.truncate(limit);
        (found, total)
    }
}
