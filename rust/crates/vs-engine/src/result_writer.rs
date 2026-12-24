//! Each inspected part's picture, written where Settings > Results says, from
//! a short queue on a thread of its own: saving never lengthens an inspection.
//! When the disk cannot keep up the oldest waiting picture is dropped, counted,
//! and said; never a picture to delete, as in Python. Names and folders: `vs_store::result_images`.
use crate::annotate::{self, Draw, Labels};
use crate::py::{int, truthy, Dict, PyErr, PyResult};
use crate::imio;
use serde_json::Value;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use vs_cv::Mat;
use vs_store::result_images::{kinds, paths_for, wanted};

/// Pictures that may wait to be written.
pub const DEPTH: usize = 6;
/// Dropped pictures are said at once, then after this long or once the disk
/// has caught up.
const SAY_DROPPED: Duration = Duration::from_secs(10);
const JPEG_QUALITY: i32 = 1;
const PNG_COMPRESSION: i32 = 16;

type Listener = Arc<dyn Fn(&[PathBuf]) + Send + Sync>;
type Failed = Arc<dyn Fn(&str) + Send + Sync>;
/// What is kept inside a camera picture's file, asked when it is written: the
/// light's level now, as `{"light_level": 12}`.
pub type Info = Arc<dyn Fn() -> Option<Dict> + Send + Sync>;

/// Write the picture(s) of one result now; the paths written.
pub fn write(cfg: &Dict, image: &Mat, result: &Value, job: &str, when: f64, info: Option<&Dict>) -> PyResult<Vec<PathBuf>> {
    write_each(cfg, image, result, job, when, info).map(|w| w.0)
}
/// The paths written, and why others were not.
fn write_each(cfg: &Dict, image: &Mat, result: &Value, job: &str, when: f64, info: Option<&Dict>) -> PyResult<(Vec<PathBuf>, Vec<String>)> {
    let verdict = result["verdict"].as_str().unwrap_or("");
    let (marked_at, clean_at) = paths_for(cfg, job, verdict, when);
    if let Some(d) = marked_at.parent() {
        std::fs::create_dir_all(d).map_err(|e| PyErr::new("OSError", format!("{}: {e}", d.display())))?;
    }
    let quality = |d: i64| cfg.get("quality").map_or(Ok(d), int).map(|q| q as i32);
    let params = match cfg.get("format").and_then(Value::as_str) {
        Some("png") => [PNG_COMPRESSION, 3],
        Some("avif") => [imio::AVIF_QUALITY, quality(55)?],
        _ => [JPEG_QUALITY, quality(97)?],
    };
    let (marked, clean) = kinds(cfg, verdict);
    let (mut out, mut failed) = (vec![], vec![]);
    let mut keep = |at: PathBuf, pic: &Mat, info| match imio::save(&at, pic, &params, info) {
        Ok(()) => out.push(at),
        Err(e) => failed.push(format!("{}: {e}", at.display())),
    };
    if marked {
        let labels = match cfg.get("labels") {
            None | Some(Value::Bool(true)) => Labels::All,
            Some(Value::String(s)) if s == "failed" => Labels::Failed,
            _ => Labels::None,
        };
        let banner = cfg.get("banner").is_none_or(|v| truthy(Some(v)));
        let pic = annotate::draw(image, result, &Draw { banner, title: job, labels, ..Default::default() })?;
        keep(marked_at, &pic, None);
    }
    if clean {
        keep(clean_at, image, info);
    }
    Ok((out, failed))
}
fn remove(paths: &[PathBuf]) {
    for p in paths.iter().filter(|p| p.is_file()) {
        if let Err(e) = std::fs::remove_file(p) {
            eprintln!("[results] picture not deleted: {e}");
        }
    }
}

enum Item {
    Picture { cfg: Dict, image: Mat, result: Arc<Value>, job: String, when: f64 },
    Discard(Vec<PathBuf>),
}
#[derive(Default)]
struct State {
    cfg: Dict,
    waiting: VecDeque<Item>,
    busy: bool,
    closed: bool,
    dropped: usize,
    /// Dropped and not said yet; when it was said last.
    unsaid: usize,
    said: Option<Instant>,
    written: usize,
    last_paths: Vec<PathBuf>,
    last_submitted: Vec<PathBuf>,
    last_error: String,
    listeners: Vec<Listener>,
    failed: Vec<Failed>,
    info: Option<Info>,
}
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    depth: usize,
}
impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Until `ready` says so or `end` has passed.
    fn wait<'a>(&'a self, mut s: MutexGuard<'a, State>, end: Instant, ready: impl Fn(&State) -> bool) -> MutexGuard<'a, State> {
        while !ready(&s) {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            s = self.changed.wait_timeout(s, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        s
    }
    fn run(&self) {
        loop {
            let mut s = self.state();
            let item = loop {
                match s.waiting.pop_front() {
                    Some(i) => break i,
                    None if s.closed => return,
                    None => s = self.changed.wait(s).unwrap_or_else(|e| e.into_inner()),
                }
            };
            s.busy = true;
            let info = s.info.clone();
            drop(s);
            self.changed.notify_all();
            // a fault here must never stop the pictures after it
            let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.one(item, info)));
            if done.is_err() {
                self.not_saved("the picture could not be written".into());
            }
            self.say_dropped();
            self.state().busy = false;
            self.changed.notify_all();
        }
    }
    /// On the writer's own thread: `submit` never waits for a listener.
    fn say_dropped(&self) {
        let (n, tell) = {
            let mut s = self.state();
            if s.unsaid == 0 || !s.waiting.is_empty() && s.said.is_some_and(|t| t.elapsed() < SAY_DROPPED) {
                return;
            }
            s.said = Some(Instant::now());
            (std::mem::take(&mut s.unsaid), s.failed.clone())
        };
        let why = format!("the disk is too slow: {n} picture{} not saved", if n == 1 { " was" } else { "s were" });
        eprintln!("[results] {why}");
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tell.iter().for_each(|f| f(&why))));
    }
    fn not_saved(&self, why: String) {
        eprintln!("[results] picture not saved: {why}");
        let tell = {
            let mut s = self.state();
            s.last_error.clone_from(&why);
            s.failed.clone()
        };
        tell.iter().for_each(|f| f(&why));
    }
    fn one(&self, item: Item, info: Option<Info>) {
        let (cfg, image, result, job, when) = match item {
            Item::Discard(p) => return remove(&p),
            Item::Picture { cfg, image, result, job, when } => (cfg, image, result, job, when),
        };
        let info = info.and_then(|f| f());
        match write_each(&cfg, &image, &result, &job, when, info.as_ref()) {
            Ok((paths, failed)) => {
                let mut s = self.state();
                s.last_paths.clone_from(&paths);
                if failed.is_empty() {
                    s.written += 1;
                    s.last_error.clear();
                }
                let tell = s.listeners.clone();
                drop(s);
                tell.iter().for_each(|f| f(&paths));
                if !failed.is_empty() {
                    // Python counts it as written, and nobody is told
                    self.not_saved(failed.join("; "));
                }
            }
            Err(e) => self.not_saved(e.msg),
        }
    }
}

pub struct ResultImageWriter {
    shared: Arc<Shared>,
}
impl Default for ResultImageWriter {
    fn default() -> Self {
        Self::new(DEPTH)
    }
}
impl Drop for ResultImageWriter {
    /// What waits is still written, if the program lives that long: `flush`.
    fn drop(&mut self) {
        self.shared.state().closed = true;
        self.shared.changed.notify_all();
    }
}
impl ResultImageWriter {
    pub fn new(depth: usize) -> Self {
        let shared = Arc::new(Shared { state: Mutex::default(), changed: Condvar::new(), depth: depth.max(1) });
        let own = shared.clone();
        let started = std::thread::Builder::new().name("result pictures".into()).spawn(move || own.run());
        if let Err(e) = started {
            shared.state().last_error = e.to_string();
        }
        ResultImageWriter { shared }
    }
    /// The settings used from now on; the colours and line thickness in them
    /// apply to every result drawn, on screen too.
    pub fn configure(&self, cfg: &Dict) {
        self.shared.state().cfg = cfg.clone();
        let word = |k: &str| cfg.get(k).and_then(Value::as_str);
        annotate::set_look(word("ok_colour"), word("ng_colour"), cfg.get("line_scale"));
    }
    pub fn cfg(&self) -> Dict {
        self.shared.state().cfg.clone()
    }
    /// Where the note kept in original pictures comes from (the light).
    pub fn set_info(&self, f: Option<Info>) {
        self.shared.state().info = f;
    }
    /// Told the paths of every result's pictures once written, on the
    /// writer's thread (the Find picture index).
    pub fn on_written(&self, f: impl Fn(&[PathBuf]) + Send + Sync + 'static) {
        self.shared.state().listeners.push(Arc::new(f));
    }

    /// Told why a picture was not saved, on the writer's thread.
    pub fn on_failed(&self, f: impl Fn(&str) + Send + Sync + 'static) {
        self.shared.state().failed.push(Arc::new(f));
    }

    /// Once per result; never waits. `cfg`: this result's own settings (a
    /// barcode's folder), else the configured ones. The path the picture will
    /// have -- the marked one when it is kept -- or None when none is kept.
    pub fn submit(&self, image: Option<&Mat>, result: impl Into<Arc<Value>>, job: &str, cfg: Option<&Dict>) -> Option<PathBuf> {
        let image = image?.clone();
        let result = result.into();
        let verdict = result["verdict"].as_str().unwrap_or("").to_string();
        let mut s = self.shared.state();
        let cfg = cfg.unwrap_or(&s.cfg).clone();
        if !wanted(&cfg, &verdict) {
            return None;
        }
        let when = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        let (marked_at, clean_at) = paths_for(&cfg, job, &verdict, when);
        let (marked, clean) = kinds(&cfg, &verdict);
        s.last_submitted = [(&marked_at, marked), (&clean_at, clean)].iter().filter(|p| p.1).map(|p| p.0.clone()).collect();
        if s.waiting.len() >= self.shared.depth {
            if let Some(oldest) = s.waiting.iter().position(|i| matches!(i, Item::Picture { .. })) {
                s.waiting.remove(oldest);
                s.dropped += 1;
                s.unsaid += 1;
            }
        }
        s.waiting.push_back(Item::Picture { cfg, image, result, job: job.into(), when });
        drop(s);
        self.shared.changed.notify_all();
        Some(if marked { marked_at } else { clean_at })
    }
    /// Delete pictures submitted earlier (Undo): after the writes that wait,
    /// so that one still to be written is deleted once it is.
    pub fn discard(&self, paths: &[PathBuf]) {
        let end = Instant::now() + Duration::from_secs(2);
        let mut s = self.shared.wait(self.shared.state(), end, |s| s.waiting.len() < self.shared.depth);
        if s.waiting.len() < self.shared.depth {
            s.waiting.push_back(Item::Discard(paths.to_vec()));
            drop(s);
            self.shared.changed.notify_all();
        } else {
            drop(s);
            remove(paths);
        }
    }
    /// Until everything submitted is written; false when time ran out.
    pub fn flush(&self, timeout: Duration) -> bool {
        let idle = |s: &State| s.waiting.is_empty() && !s.busy;
        idle(&self.shared.wait(self.shared.state(), Instant::now() + timeout, idle))
    }

    /// (marked, original) of the last submit, those that are kept.
    pub fn last_submitted(&self) -> Vec<PathBuf> {
        self.shared.state().last_submitted.clone()
    }
    pub fn last_paths(&self) -> Vec<PathBuf> {
        self.shared.state().last_paths.clone()
    }
    pub fn last_error(&self) -> String {
        self.shared.state().last_error.clone()
    }
    /// Pictures given up because the disk was too slow.
    pub fn dropped(&self) -> usize {
        self.shared.state().dropped
    }
    /// Results whose pictures were all written.
    pub fn written(&self) -> usize {
        self.shared.state().written
    }
}
