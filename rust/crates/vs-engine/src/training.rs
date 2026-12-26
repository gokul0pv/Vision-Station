//! Training a job's own network, in a thread of its own: pictures of the good
//! part, checked, cut into tiles, taught by Vision on Rust (`vforge`, a
//! program of its own), tested, and put into the job. Cancelled or failed, all
//! it made is deleted and the job is as it was.
//!
//! The window reads `snapshot()`; nothing here knows about windows.
use crate::advanced::{self, Detector, Item, Label, Pose, Seen, Skipped, AI_MIN, CLASSES, TILE};
use crate::py::{Dict, PyErr, PyResult};
use crate::{imio, infer, paths, Options, Project};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use vs_cv::np::{self, Rng};
use vs_cv::ops::Mat3;
use vs_cv::{ops, Mat};
use vs_os::trainer_guard;

/// Camera pictures of one teaching; each is also a good example of every
/// check.
pub const PICTURES: usize = 16;
/// Moved copies of each, for training only.
const COPIES: usize = 4;
/// The light, around the job's level.
pub const LIGHT_STEPS: [f64; 5] = [0.0, -0.08, 0.08, -0.04, 0.04];
/// Pictures of one position of the board: one at each light level, so none
/// repeats another.
pub const ROUND: usize = LIGHT_STEPS.len();
/// Good pictures kept across teachings; the oldest go first.
const MAX_GOOD: usize = 60;
/// The network's input: the tiles at half size.
const NET: usize = 640;
/// More checks than this share failing: not a good part.
const FAIL_SHARE: f64 = 0.25;
/// Regions painted out to see the network notice.
const MISSING_TESTS: usize = 30;
const EPOCHS: u32 = 40;
/// Passes from a network that knows parts already, and when to stop early.
const EPOCHS_STARTED: u32 = 12;
const PATIENCE: u32 = 4;
const STAGES: [(&str, f64, f64, &str); 6] = [
    ("capture", 0.0, 0.12, "Taking pictures of the good part"),
    ("check", 0.12, 0.18, "Checking the pictures"),
    ("prepare", 0.18, 0.25, "Preparing the training pictures"),
    ("train", 0.25, 0.92, "Training the model on the graphics card"),
    ("validate", 0.92, 0.98, "Testing the model"),
    ("install", 0.98, 1.0, "Saving the model"),
];

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}
fn runtime(m: impl Into<String>) -> PyErr {
    PyErr::new("RuntimeError", m)
}
fn disk(m: impl Into<String>) -> PyErr {
    PyErr::new("OSError", m)
}
fn io(p: &Path) -> impl Fn(std::io::Error) -> PyErr + '_ {
    move |e| disk(format!("{}: {e}", p.display()))
}
fn name_of(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

// ---------------------------------------------------------------- the trainer
/// vforge: `VS_FORGE`, or in models/forge.
pub fn forge() -> Option<PathBuf> {
    let set = std::env::var_os("VS_FORGE").filter(|v| !v.is_empty()).map(PathBuf::from);
    let own = paths::model(if cfg!(windows) { "forge/vforge.exe" } else { "forge/vforge" });
    set.into_iter().chain([own]).find(|p| p.is_file())
}
fn gpu() -> Option<(String, f64)> {
    let (p, _) = vs_os::profile::current(|| infer::gpu_providers().iter().map(|s| s.to_string()).collect());
    p.trains_on().map(|g| (if g.name.is_empty() { "the graphics card".into() } else { g.name.clone() }, g.vram_gb))
}
/// How this PC can train, or why it cannot.
pub fn can_train() -> Result<String, String> {
    if forge().is_none() {
        return Err("Vision on Rust (models/forge/vforge.exe) is not installed".into());
    }
    gpu().map(|(n, gb)| format!("Vision on Rust on {n} ({gb:.0} GB)"))
        .ok_or_else(|| format!("no graphics card with {:.0} GB or more", vs_os::profile::MIN_VRAM_TRAIN))
}
/// The network's size letter and how many tiles a step, for a size setting.
fn size_for(setting: &str, vram: f64) -> (&'static str, usize) {
    let (letter, batch) = match setting.trim_start_matches("26-") {
        "medium" => ("s", 8.0),
        "large" => ("m", 4.0),
        "xlarge" => ("l", 2.0),
        _ => ("n", 16.0),
    };
    // "8 GB" cards report a little under
    (letter, ((batch * (vram / 7.5).clamp(0.25, 2.0)) as usize).max(1))
}

// ---------------------------------------------------------------- what the window sees
#[derive(Debug, Clone)]
pub struct State {
    pub stage: &'static str,
    pub progress: f64,
    pub message: String,
    pub detail: String,
    /// seconds left, when that can be told
    pub eta: Option<f64>,
    pub done: bool,
    pub ok: bool,
    pub cancelled: bool,
    pub error: Option<String>,
    pub result: Option<Value>,
    pub can_cancel: bool,
    pub epoch: u32,
    pub epochs: u32,
    /// for the board to be placed
    pub waiting: bool,
    pub round: usize,
    pub taken: usize,
    /// good pictures from earlier teachings
    pub earlier: usize,
    pub last_picture: Option<PathBuf>,
}
/// The light, held on while the pictures are taken.
pub trait Light: Send + Sync {
    fn use_job_level(&self, job: &str, taught: Option<i64>);
    fn hold(&self, why: &str);
    fn release(&self, why: &str);
    fn settle(&self);
    fn job_level(&self, job: &str, taught: Option<i64>) -> Option<i64>;
    fn send_level(&self, v: i64);
    /// what it gives now, when it is on and under control
    fn level_now(&self) -> Option<i64>;
}
/// A fresh picture; None when the camera gave none.
pub type Grab = Box<dyn FnMut() -> Result<Option<Mat>, String> + Send>;

pub struct Setup {
    pub grab: Grab,
    pub light: Option<Arc<dyn Light>>,
    pub light_level: Option<i64>,
    /// the job's name in the light's settings
    pub job: Option<String>,
    pub pictures: usize,
    pub epochs: Option<u32>,
    pub model_size: String,
    /// pictures taken a round at a time, each when the window says so
    pub rounds: bool,
    /// earlier teachings' good pictures taught again with the new ones
    pub keep_earlier: bool,
}
impl Setup {
    pub fn new(grab: Grab) -> Setup {
        Setup { grab, light: None, light_level: None, job: None, pictures: PICTURES, epochs: None, model_size: "small".into(),
                rounds: false, keep_earlier: true }
    }
}
struct Shared {
    state: Mutex<State>,
    cancel: AtomicBool,
    take: AtomicBool,
    finish: AtomicBool,
    keep_earlier: AtomicBool,
    /// the trainer's process, 0 when none runs
    trainer: AtomicU32,
}
pub struct Session {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}
impl Session {
    pub fn start(folder: &Path, setup: Setup) -> PyResult<Session> {
        let project = Project::load(folder)?;
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                stage: "capture", progress: 0.0, message: STAGES[0].3.into(), detail: String::new(), eta: None, done: false, ok: false,
                cancelled: false, error: None, result: None, can_cancel: true, epoch: 0, epochs: 0, waiting: false, round: 0, taken: 0,
                earlier: 0, last_picture: None,
            }),
            cancel: AtomicBool::new(false), take: AtomicBool::new(false), finish: AtomicBool::new(false),
            keep_earlier: AtomicBool::new(setup.keep_earlier), trainer: AtomicU32::new(0),
        });
        let adv = advanced::folder_of(&project.folder);
        let run = Run { new: adv.join("new"), adv, forge: forge(), s: shared.clone(), project, setup, failed_on: HashMap::new(), dropped: vec![],
                        tiles: (0, 0), started: Instant::now(), training: None, base: String::new() };
        let thread = std::thread::Builder::new().name("advanced-training".into()).spawn(move || run.whole())
            .map_err(|e| runtime(e.to_string()))?;
        Ok(Session { shared, thread: Some(thread) })
    }
    pub fn snapshot(&self) -> State {
        held(&self.shared.state).clone()
    }
    /// The board is placed: take its pictures.
    pub fn take_round(&self) -> bool {
        let mut s = held(&self.shared.state);
        if s.waiting {
            s.waiting = false;
            self.shared.take.store(true, Ordering::SeqCst);
            return true;
        }
        false
    }
    /// Enough positions: train on them.
    pub fn finish_capture(&self, keep_earlier: Option<bool>) -> bool {
        let mut s = held(&self.shared.state);
        if !s.waiting || s.taken < 1 {
            return false;
        }
        if let Some(k) = keep_earlier {
            self.shared.keep_earlier.store(k, Ordering::SeqCst);
        }
        s.waiting = false;
        self.shared.finish.store(true, Ordering::SeqCst);
        true
    }
    pub fn cancel(&self) -> bool {
        // with the state held, so that it cannot begin to save meanwhile
        let s = held(&self.shared.state);
        if !s.can_cancel {
            return false;
        }
        self.shared.cancel.store(true, Ordering::SeqCst);
        drop(s);
        self.shared.kill();
        true
    }
    /// Until it has ended.
    pub fn wait(&mut self) {
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
impl Shared {
    fn kill(&self) {
        let pid = self.trainer.load(Ordering::SeqCst);
        if pid != 0 {
            trainer_guard::kill_tree(pid);
        }
    }
}

enum Stop {
    Cancelled,
    Fault(PyErr),
}
impl From<PyErr> for Stop {
    fn from(e: PyErr) -> Self {
        Stop::Fault(e)
    }
}
impl From<vs_cv::CvError> for Stop {
    fn from(e: vs_cv::CvError) -> Self {
        Stop::Fault(e.into())
    }
}
type Go<T> = Result<T, Stop>;
type Fixtures = HashMap<PathBuf, Option<Mat3>>;

struct Tested {
    learned: Vec<String>,
    not_learned: Vec<String>,
    found_share: f64,
    caught: usize,
    tried: usize,
    pictures: usize,
    thresholds: Vec<(String, f64)>,
}
struct Prepared {
    zoom: f64,
    items: Vec<Item>,
    skipped: Skipped,
}
enum Trained {
    Model(PathBuf, Value),
    /// the message, and whether the card's memory was too small
    Failed(String, bool),
}
struct Run {
    s: Arc<Shared>,
    project: Project,
    setup: Setup,
    adv: PathBuf,
    new: PathBuf,
    forge: Option<PathBuf>,
    /// the checks that failed on each picture: not taught from it
    failed_on: HashMap<String, HashSet<String>>,
    dropped: Vec<PathBuf>,
    tiles: (usize, usize),
    started: Instant,
    training: Option<Instant>,
    base: String,
}

impl Run {
    fn set(&self, f: impl FnOnce(&mut State)) {
        f(&mut held(&self.s.state));
    }
    fn stage(&self, name: &'static str, part: f64, detail: impl Into<String>) {
        let Some(st) = STAGES.iter().find(|s| s.0 == name) else { return };
        let since = self.training.map(|t| t.elapsed().as_secs_f64());
        self.set(|s| {
            s.stage = name;
            s.message = st.3.into();
            s.detail = detail.into();
            s.progress = s.progress.max(st.1 + (st.2 - st.1) * part.clamp(0.0, 1.0));
            match (name, since) {
                ("train", Some(t)) if part > 0.02 => s.eta = Some(t / part * (1.0 - part) + 20.0),
                ("validate", _) => s.eta = Some(10.0),
                ("install", _) => s.eta = Some(2.0),
                _ => {}
            }
        });
    }
    fn go_on(&self) -> Go<()> {
        if self.s.cancel.load(Ordering::SeqCst) { Err(Stop::Cancelled) } else { Ok(()) }
    }
    fn whole(mut self) {
        let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.steps()))
            .unwrap_or_else(|_| Err(Stop::Fault(runtime("the training stopped unexpectedly"))));
        match done {
            Ok(result) => self.set(|s| {
                s.stage = "install";
                s.progress = 1.0;
                s.eta = Some(0.0);
                s.ok = true;
                s.result = Some(result);
                s.message = "Training completed".into();
            }),
            Err(why) => {
                self.clean_up();
                self.set(|s| match why {
                    Stop::Cancelled => {
                        s.cancelled = true;
                        s.message = "Cancelled - everything it made was deleted".into();
                    }
                    Stop::Fault(e) => {
                        let plain = matches!(e.ty.as_str(), "RuntimeError" | "ValueError" | "OSError");
                        s.error = Some(if plain { e.msg } else { format!("{}: {}", e.ty, e.msg) });
                    }
                });
            }
        }
        self.set(|s| s.done = true);
    }
    fn clean_up(&self) {
        self.s.kill();
        for _ in 0..20 {
            // a trainer just ended lets go of its files
            let _ = std::fs::remove_dir_all(&self.new);
            if !self.new.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let _ = std::fs::remove_dir(&self.adv); // only when it holds nothing
    }
    fn steps(&mut self) -> Go<Value> {
        if let Some(f) = &self.forge {
            trainer_guard::stop_stale(&self.adv, f, Duration::from_secs(10));
        }
        let _ = std::fs::remove_dir_all(&self.new); // a crash's leftovers
        std::fs::create_dir_all(&self.new).map_err(io(&self.new))?;
        self.ready()?;
        let n = self.earlier_pictures().len();
        self.set(|s| s.earlier = n);
        let mut pics = self.capture()?;
        if self.s.keep_earlier.load(Ordering::SeqCst) {
            let mut all = self.fitting(pics.len())?;
            all.append(&mut pics);
            pics = all;
        }
        let (fixtures, failing) = self.check(&pics)?;
        let p = self.prepare(&pics, &fixtures)?;
        let (onnx, metrics) = self.train()?;
        // the tiles were cut at TILE; the network sees them shrunk
        let zoom = p.zoom * NET as f64 / TILE as f64;
        let tested = self.validate(&onnx, &pics, &fixtures, zoom, &p.items)?;
        self.go_on()?;
        self.set(|s| s.can_cancel = false);
        self.go_on()?; // a cancel accepted just before that
        self.install(&onnx, metrics, tested, zoom, p, failing, pics.len()).map_err(Stop::Fault)
    }
    fn ready(&self) -> Go<()> {
        if self.forge.is_none() {
            return Err(runtime("The training environment is not installed on this PC (Vision on Rust: models/forge/vforge.exe).").into());
        }
        if advanced::learnable(&self.project.spec)?.0.is_empty() {
            return Err(PyErr::value("This job has no part or text checks to learn. Mark the parts and text to inspect first \
                                     (Find parts (AI) / Find text (AI)), then Run.").into());
        }
        const GB: f64 = 1073741824.0;
        if let Some(free) = vs_os::free_space(&self.project.folder).map(|b| b as f64 / GB).filter(|f| *f < 2.0) {
            return Err(disk(format!("Only {free:.1} GB free on the disk; training needs about 2 GB.")).into());
        }
        self.reference().map(|_| ())
    }
    fn reference(&self) -> Go<&Mat> {
        self.project.reference.as_ref().ok_or_else(|| PyErr::value("The job has no reference picture.").into())
    }

    // ------------------------------------------------------------ pictures
    /// The good pictures of earlier teachings, oldest first.
    fn earlier_pictures(&self) -> Vec<PathBuf> {
        let mut v: Vec<_> = good_in(&self.adv.join("good")).into_iter()
            .map(|p| (std::fs::metadata(&p).and_then(|m| m.modified()).unwrap_or(UNIX_EPOCH), p)).collect();
        v.sort();
        v.into_iter().map(|p| p.1).collect()
    }
    /// Those still fit to teach from. The rest are deleted when the model is
    /// put in place.
    fn fitting(&mut self, new: usize) -> Go<Vec<PathBuf>> {
        let size = { let r = self.reference()?; (r.rows(), r.cols()) };
        let mut fit = vec![];
        for p in self.earlier_pictures() {
            self.go_on()?;
            let same = imio::imread(&p, ops::IMREAD_COLOR).is_some_and(|m| (m.rows(), m.cols()) == size);
            if same { &mut fit } else { &mut self.dropped }.push(p);
        }
        let over = fit.len().saturating_sub(MAX_GOOD.saturating_sub(new));
        self.dropped.extend(fit.drain(..over));
        Ok(fit)
    }
    /// True: take the next round; false: that was all.
    fn next_round(&self) -> Go<bool> {
        self.set(|s| {
            s.waiting = true;
            s.eta = None;
            s.message = format!("Position {}: place or tilt the board, then take its pictures", s.round + 1);
            s.detail = format!("{} picture{} taken", s.taken, if s.taken == 1 { "" } else { "s" });
        });
        loop {
            self.go_on()?;
            if self.s.finish.load(Ordering::SeqCst) {
                return Ok(false);
            }
            if self.s.take.swap(false, Ordering::SeqCst) {
                return Ok(true);
            }
            std::thread::sleep(Duration::from_millis(30));
        }
    }
    fn capture(&mut self) -> Go<Vec<PathBuf>> {
        let n = self.setup.pictures;
        self.stage("capture", 0.0, if self.setup.rounds { String::new() } else { format!("0 of {n}") });
        std::fs::create_dir_all(self.new.join("good")).map_err(io(&self.new))?;
        let light = self.setup.light.clone();
        let mut base = None;
        if let Some(l) = &light {
            if let Some(j) = &self.setup.job {
                l.use_job_level(j, self.setup.light_level);
            }
            l.hold("advanced");
            l.settle();
            base = match &self.setup.job {
                Some(j) => l.job_level(j, self.setup.light_level),
                None => self.setup.light_level,
            }.filter(|b| *b != 0);
        }
        let got = self.pictures(light.as_deref(), base);
        if let Some(l) = &light {
            if let Some(b) = base {
                l.send_level(b);
            }
            l.release("advanced");
        }
        got
    }
    fn pictures(&mut self, light: Option<&dyn Light>, base: Option<i64>) -> Go<Vec<PathBuf>> {
        let t = now();
        let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S").to_string() + &format!("{:03}", (t.fract() * 1000.0) as u32);
        let (rounds, all) = (self.setup.rounds, self.setup.pictures);
        let mut pics = vec![];
        let mut goal = if rounds { ROUND } else { all };
        if rounds && !self.next_round()? {
            return Ok(pics);
        }
        let mut faults = 0;
        loop {
            if pics.len() >= goal {
                if !rounds {
                    break;
                }
                self.set(|s| {
                    s.round += 1;
                    s.taken = pics.len();
                });
                if !self.next_round()? {
                    break;
                }
                goal = pics.len() + ROUND;
            }
            self.go_on()?;
            if let (Some(l), Some(b)) = (light, base) {
                // a little brighter or darker from picture to picture, as a
                // lamp ages and the room changes
                let v = (b as f64 * (1.0 + LIGHT_STEPS[pics.len() % ROUND])).round_ties_even() as i64;
                l.send_level(v.clamp(1, 255));
            }
            let Some(img) = (self.setup.grab)().map_err(runtime)? else {
                faults += 1;
                if faults >= 3 {
                    return Err(runtime("The camera gave no picture.").into());
                }
                continue;
            };
            let r = self.reference()?;
            if (img.rows(), img.cols()) != (r.rows(), r.cols()) {
                return Err(PyErr::value(format!(
                    "The pictures are {}x{}, the reference {}x{}: the camera's settings changed since it was taken.",
                    img.cols(), img.rows(), r.cols(), r.rows())).into());
            }
            // named by when it was taken: kept beside earlier teachings'
            let p = self.new.join("good").join(format!("good_{stamp}_{:02}.png", pics.len() + 1));
            let note = light.and_then(|l| l.level_now()).map(|v| Dict::from_iter([("light_level".to_string(), json!(v))]));
            if !imio::imwrite(&p, &img, &[], note.as_ref()) {
                return Err(disk(format!("could not write {}", p.display())).into());
            }
            pics.push(p.clone());
            if rounds {
                self.set(|s| {
                    s.last_picture = Some(p);
                    s.taken = pics.len();
                    s.detail = format!("Position {}: picture {} of {ROUND}", s.round + 1, pics.len() + ROUND - goal);
                });
            } else {
                self.stage("capture", pics.len() as f64 / all as f64, format!("{} of {all}", pics.len()));
            }
        }
        Ok(pics)
    }
    /// Each picture found by Align and passing the job: a good part. Where
    /// Align found each, and how often each check failed.
    fn check(&mut self, pics: &[PathBuf]) -> Go<(Fixtures, Map<String, Value>)> {
        let spec = self.project.spec.clone();
        let checks: Vec<String> = self.project.build(&spec)?.into_iter().filter(|t| t.ty != "align" && t.enabled).map(|t| t.id).collect();
        let (mut fixtures, mut failing, mut lost, mut poor) = (HashMap::new(), Map::new(), 0, 0);
        for (i, p) in pics.iter().enumerate() {
            self.go_on()?;
            self.stage("check", i as f64 / pics.len() as f64, format!("picture {} of {}", i + 1, pics.len()));
            let img = read(p)?;
            let Some(fx) = advanced::fixture_for(&spec, self.project.reference.as_ref(), &img, &self.project.folder)? else {
                lost += 1;
                continue;
            };
            fixtures.insert(p.clone(), fx);
            let q = self.project.inspect(img, Options { source: "advanced", ..Default::default() })?;
            // a part deliberately wrong on the board would be taught as good
            let fails: Vec<String> = q.results.iter().filter(|r| r.status != "pass" && checks.contains(&r.tool_id)).map(|r| r.tool_id.clone()).collect();
            for f in &fails {
                let n = failing.get(f).and_then(Value::as_u64).unwrap_or(0);
                failing.insert(f.clone(), (n + 1).into());
            }
            if !checks.is_empty() && fails.len() as f64 > FAIL_SHARE * checks.len() as f64 {
                poor += 1;
            }
            self.failed_on.insert(name_of(p), fails.into_iter().collect());
        }
        if fixtures.len() < (pics.len() / 2).max(2) {
            return Err(PyErr::value(format!("The job's Align step did not find the part in {lost} of {} new pictures. Is the part under the \
                                             camera, where it was taught?", pics.len())).into());
        }
        if poor > pics.len() / 2 {
            return Err(PyErr::value("Most checks fail on the new pictures: put a GOOD part under the camera, as in the reference picture, \
                                     and Run again.").into());
        }
        Ok((fixtures, failing))
    }

    // ------------------------------------------------------------ teaching
    fn data(&self) -> PathBuf {
        self.new.join("data")
    }
    fn prepare(&mut self, pics: &[PathBuf], fixtures: &Fixtures) -> Go<Prepared> {
        self.stage("prepare", 0.0, "");
        let (items, mut skipped) = advanced::learnable(&self.project.spec)?;
        let (zoom, items, why) = advanced::choose_zoom(items);
        skipped.extend(why);
        if items.is_empty() {
            let why: Vec<_> = skipped.iter().take(5).map(|(k, v)| format!("{k} {v}")).collect();
            return Err(PyErr::value(format!("None of the job's checks can be learned: {}", why.join("; "))).into());
        }
        let ds = self.data();
        let at = |what: &str, split: &str| ds.join(what).join(split);
        for (a, b) in [("images", "train"), ("images", "val"), ("labels", "train"), ("labels", "val")] {
            std::fs::create_dir_all(at(a, b)).map_err(io(&ds))?;
        }
        let mut rng = Rng::new(0);
        let usable: Vec<&PathBuf> = pics.iter().filter(|p| fixtures.contains_key(*p)).collect();
        // fewer copies once good pictures pile up: those hold the positions
        let copies = if usable.len() <= PICTURES { COPIES } else {
            ((COPIES * PICTURES) as f64 / usable.len() as f64).round_ties_even().max(1.0) as usize
        };
        let places = advanced::poses((usable.len() + 1) * copies, &mut rng);
        let total = usable.len() * (1 + copies) + 1;
        let (mut train, mut val, mut done) = (0, 0, 0);
        let start = Instant::now();
        for k in 0..=usable.len() {
            let tick = |done: usize, tiles: usize| {
                self.stage("prepare", done as f64 / total as f64, format!("picture {} of {}, {tiles} tiles", k + 1, usable.len() + 1));
                if done > 0 {
                    let left = start.elapsed().as_secs_f64() / done as f64 * total.saturating_sub(done) as f64;
                    self.set(|s| s.eta = Some(left));
                }
            };
            self.go_on()?;
            tick(done, train + val);
            let path = k.checked_sub(1).map(|i| usable[i]);
            let img = match path { Some(p) => read(p)?, None => self.reference()?.clone() };
            let bad = path.and_then(|p| self.failed_on.get(&name_of(p)));
            let here = items.iter().filter(|i| bad.is_none_or(|b| !b.contains(&i.tool.id)));
            let boxes = advanced::boxes_in(here, path.and_then(|p| fixtures[p].as_ref()));
            let stem = if k == 0 { "ref".into() } else { format!("pic{:02}", k - 1) };
            // the last picture is held back to measure the training by
            let split = if k == usable.len() { "val" } else { "train" };
            let n = advanced::write_tiles(&img, &boxes, zoom, &at("images", split), &at("labels", split), &stem, &mut rng)?;
            *if split == "val" { &mut val } else { &mut train } += n;
            done += 1;
            for j in 0..if split == "val" { 0 } else { copies } {
                self.go_on()?;
                let (v, m) = advanced::variant(&img, &mut rng, places[(k * copies + j) % places.len()])?;
                let moved: PyResult<Vec<Option<Label>>> = boxes.iter().map(|b| advanced::move_box(*b, &m, &img)).collect();
                let moved: Vec<Label> = moved?.into_iter().flatten().collect();
                train += advanced::write_tiles(&v, &moved, zoom, &at("images", "train"), &at("labels", "train"), &format!("{stem}_v{j}"), &mut rng)?;
                done += 1;
                tick(done, train + val);
            }
        }
        self.set(|s| s.eta = None);
        if train == 0 || val == 0 {
            return Err(PyErr::value("No training pictures could be made from the checks' regions.").into());
        }
        let names: String = CLASSES.iter().enumerate().map(|(i, c)| format!("  {i}: {c}\n")).collect();
        let yaml = format!("path: {}\ntrain: images/train\nval: images/val\nnames:\n{names}", ds.to_string_lossy().replace('\\', "/"));
        std::fs::write(ds.join("data.yaml"), yaml).map_err(io(&ds))?;
        self.stage("prepare", 1.0, format!("{train} training tiles, {val} test tiles"));
        self.tiles = (train, val);
        Ok(Prepared { zoom, items, skipped })
    }
    /// The job's own last model, when it was taught the same way: it knows
    /// this board, and needs fewer passes.
    fn own_model(&self) -> Option<PathBuf> {
        let p = Some(self.adv.join("model.vfm")).filter(|p| p.is_file())?;
        let meta: Value = serde_json::from_slice(&std::fs::read(self.adv.join("model.json")).ok()?).ok()?;
        (meta["base"] == self.base.as_str() && meta["imgsz"] == NET && meta["classes"] == json!(CLASSES)).then_some(p)
    }
    fn train(&mut self) -> Go<(PathBuf, Value)> {
        let (letter, mut batch) = size_for(&self.setup.model_size, gpu().map_or(8.0, |g| g.1));
        self.base = format!("forge-{letter}");
        let general = Some(paths::model("forge/base_n.vfm")).filter(|p| letter == "n" && p.is_file());
        let (mut epochs, mut from) = (self.setup.epochs.unwrap_or(EPOCHS), None);
        if self.setup.epochs.is_none() {
            let own = self.own_model();
            let what = if own.is_some() { "this job's last model" } else { "the general parts model" };
            from = own.or(general);
            if from.is_some() {
                epochs = EPOCHS_STARTED;
                self.set(|s| s.detail = format!("starting from {what}"));
            }
        }
        for _ in 0..3 {
            self.go_on()?;
            match self.train_once(letter, epochs, batch, from.as_deref())? {
                Trained::Model(p, m) => return Ok((p, m)),
                Trained::Failed(_, true) if batch > 1 => {
                    batch /= 2;
                    self.set(|s| s.detail = "graphics memory full - trying again with smaller batches".into());
                }
                Trained::Failed(e, _) => return Err(runtime(format!("Training stopped: {e}")).into()),
            }
        }
        Err(runtime("Training stopped: the graphics card has too little memory.").into())
    }
    fn train_once(&mut self, letter: &str, epochs: u32, batch: usize, from: Option<&Path>) -> Go<Trained> {
        let out = self.new.join("runs");
        let _ = std::fs::remove_dir_all(&out);
        std::fs::create_dir_all(&out).map_err(io(&out))?;
        let said = self.new.join("worker_stderr.txt");
        let Some(forge) = &self.forge else { return Err(runtime("the trainer is gone").into()) };
        let mut c = vs_os::quiet(forge);
        c.arg("train").arg("--data").arg(self.data().join("data.yaml")).arg("--out").arg(&out)
            .args(["--size", letter, "--imgsz", &NET.to_string(), "--epochs", &epochs.to_string(), "--batch", &batch.to_string()])
            // the box head every model so far was taught with
            .args(["--reg_max", "0"]);
        if let Some(f) = from {
            c.arg("--start").arg(f).args(["--patience", &PATIENCE.to_string()]);
        }
        c.env_remove("VS_DEVICE").current_dir(&out).stdin(Stdio::null()).stdout(Stdio::piped())
            .stderr(std::fs::File::create(&said).map_err(io(&said))?);
        self.training = Some(Instant::now());
        self.set(|s| (s.epoch, s.epochs) = (0, epochs));
        self.stage("train", 0.0, "starting the training environment...");
        let mut child = c.spawn().map_err(io(forge))?;
        trainer_guard::tie_to_app(&child);
        trainer_guard::write_pid(&self.adv, child.id());
        self.s.trainer.store(child.id(), Ordering::SeqCst);
        if self.go_on().is_err() {
            let _ = child.kill(); // cancelled before its number was known
        }
        let mut got = None;
        if let Some(o) = child.stdout.take() {
            let mut last = Value::Null;
            for line in BufReader::new(o).split(b'\n').map_while(Result::ok) {
                if self.go_on().is_err() {
                    break;
                }
                if let Ok(m) = serde_json::from_slice::<Value>(&line) {
                    self.heard(&m, epochs, &mut last, &mut got);
                }
            }
        }
        let end = child.wait();
        self.s.trainer.store(0, Ordering::SeqCst);
        trainer_guard::clear_pid(&self.adv);
        self.go_on()?;
        Ok(match got {
            Some(Trained::Model(p, _)) if !p.is_file() => Trained::Failed("the exported model is missing".into(), false),
            Some(g) => g,
            None => {
                let text = std::fs::read(&said).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
                let tail: String = text.chars().skip(text.chars().count().saturating_sub(600)).collect();
                let code = end.ok().map_or("?".into(), |e| e.code().map_or_else(|| "stopped".into(), |c| c.to_string()));
                Trained::Failed(format!("the training environment stopped (exit {code}). {}", tail.trim().lines().last().unwrap_or("")),
                                tail.to_lowercase().contains("out of memory"))
            }
        })
    }
    /// One line of the trainer's: how far it is, or how it ended.
    fn heard(&self, m: &Value, epochs: u32, last: &mut Value, got: &mut Option<Trained>) {
        let n = |k: &str| m[k].as_u64().unwrap_or(0) as u32;
        let say = |e: u32, all: u32, last: &Value| {
            let share = |k: &str| last[k].as_f64().map(|v| 100.0 * v);
            let more = share("precision").zip(share("recall")).map(|(p, r)| format!(" - precision {p:.0} %, recall {r:.0} %"));
            format!("pass {e} of {all}{}", more.unwrap_or_default())
        };
        let all = held(&self.s.state).epochs.max(1);
        match m["t"].as_str().unwrap_or("") {
            "start" => {
                self.set(|s| s.epochs = Some(n("epochs")).filter(|e| *e > 0).unwrap_or(epochs));
                self.stage("train", 0.0, "Vision on Rust, on the graphics card");
            }
            "batch" => {
                let e = n("epoch");
                self.set(|s| s.epoch = e);
                let part = (e.saturating_sub(1) as f64 + n("batch") as f64 / n("batches").max(1) as f64) / all as f64;
                self.stage("train", part, say(e, all, last));
            }
            "epoch" => {
                if m["metrics"].is_object() {
                    *last = m["metrics"].clone();
                }
                let (e, all) = (n("epoch"), Some(n("epochs")).filter(|e| *e > 0).unwrap_or(all));
                self.set(|s| s.epoch = e);
                self.stage("train", e as f64 / all as f64, say(e, all, last));
            }
            "export" => self.stage("train", 1.0, "exporting the model"),
            "done" => {
                let metrics = if m["metrics"].is_object() { m["metrics"].clone() } else { last.clone() };
                *got = Some(Trained::Model(m["onnx"].as_str().unwrap_or("").into(), metrics));
            }
            "error" => {
                let msg = m["message"].as_str().unwrap_or("").to_string();
                let full = m["oom"] == true || msg.to_lowercase().contains("out of memory");
                *got = Some(Trained::Failed(msg, full));
            }
            _ => {}
        }
    }

    // ------------------------------------------------------------ testing
    /// Every learned check found on every new picture, and regions painted
    /// out not found. A check not found everywhere is left to its own test.
    fn validate(&self, onnx: &Path, pics: &[PathBuf], fixtures: &Fixtures, zoom: f64, items: &[Item]) -> Go<Tested> {
        self.stage("validate", 0.0, "");
        let det = Detector::new(onnx.into(), &json!({"zoom": zoom, "imgsz": NET, "min_conf": AI_MIN}))?;
        let usable: Vec<&PathBuf> = pics.iter().filter(|p| fixtures.contains_key(*p)).collect();
        // every fourth again with the board put where it was never taught: a
        // check is trusted only when it is found after a move too
        let mut rng = Rng::new(7);
        let again: Vec<&PathBuf> = usable.iter().step_by(4).copied().collect();
        let poses = advanced::poses(again.len(), &mut rng);
        let cases: Vec<(&PathBuf, Option<Pose>)> = usable.iter().map(|p| (*p, None)).chain(again.into_iter().zip(poses.into_iter().map(Some))).collect();
        let (mut found, mut looked, mut least) = (vec![0usize; items.len()], vec![0usize; items.len()], vec![1f64; items.len()]);
        let mut last = None;
        for (i, (p, pose)) in cases.iter().enumerate() {
            self.go_on()?;
            let mut img = read(p)?;
            let fx = fixtures[*p];
            let all: Vec<Option<Label>> = items.iter().map(|i| advanced::region_in(&i.tool, fx.as_ref()).map(|q| (i.class, q))).collect();
            let mut boxes = all;
            if let Some(q) = pose {
                let (v, m) = advanced::variant(&img, &mut rng, Pose { dx: q.dx * 0.7, dy: q.dy * 0.7, ..*q })?;
                for b in boxes.iter_mut() {
                    *b = b.map(|b| advanced::move_box(b, &m, &img)).transpose()?.flatten();
                }
                img = v;
            }
            let mut seen = Seen::default();
            for (k, (it, b)) in items.iter().zip(&boxes).enumerate() {
                let Some((_, q)) = b else { continue };
                let c = det.find(&img, "", *q, it.class, &mut seen, None, advanced::leeway(&it.tool.ty, &it.tool.p, *q)?)?;
                least[k] = least[k].min(c);
                found[k] += (c >= AI_MIN) as usize;
                looked[k] += 1;
            }
            if pose.is_none() {
                last = Some((img, fx));
            }
            self.stage("validate", 0.8 * (i + 1) as f64 / cases.len() as f64, "");
        }
        let knows = |k: usize| looked[k] > 0 && found[k] == looked[k];
        let learned: Vec<usize> = (0..items.len()).filter(|k| knows(*k)).collect();
        let mark = |k: usize| advanced::own_threshold(least[k]);
        // a missing part: a learned region painted with the board round it
        let (mut caught, mut tried) = (0, 0);
        let mut sample = learned.clone();
        Rng::new(1).shuffle(&mut sample);
        let Some((good, fx)) = last else { return Err(PyErr::value("no picture to test the model on").into()) };
        for k in sample.into_iter().take(MISSING_TESTS) {
            self.go_on()?;
            let Some(q) = advanced::region_in(&items[k].tool, fx.as_ref()) else { continue };
            let [x, y, w, h] = q.map(|v| v.round_ties_even() as i64);
            let (iw, ih) = (good.cols() as i64, good.rows() as i64);
            let m = ((0.25 * w.max(h) as f64) as i64).max(6);
            let (x0, y0, x1, y1) = ((x - m).max(0), (y - m).max(0), (x + w + m).min(iw), (y + h + m).min(ih));
            let above = good.slice(y0, y.max(y0 + 1), x0, x1);
            let below = good.slice((y + h).min(y1 - 1), y1, x0, x1);
            let mut around: [Vec<u8>; 3] = Default::default();
            for part in [&above, &below] {
                for row in 0..part.rows() {
                    part.row::<u8>(row).chunks_exact(3).for_each(|p| (0..3).for_each(|c| around[c].push(p[c])));
                }
            }
            if around[0].is_empty() {
                continue;
            }
            let colour = around.map(|v| np::median_u8(&v) as u8);
            let mut img = good.deep();
            let (l, r) = ((x - 2).max(0) as usize, (x + w + 2).clamp(0, iw) as usize);
            for row in (y - 2).max(0)..(y + h + 2).min(ih) {
                if l < r {
                    img.row_mut::<u8>(row as usize)[3 * l..3 * r].chunks_exact_mut(3).for_each(|p| p.copy_from_slice(&colour));
                }
            }
            let c = det.find(&img, "", [x, y, w, h].map(|v| v as f64), items[k].class, &mut Seen::default(), None, 0.0)?;
            tried += 1;
            caught += (c < mark(k)) as usize;
        }
        self.stage("validate", 1.0, "");
        let id = |k: usize| items[k].tool.id.clone();
        Ok(Tested {
            thresholds: learned.iter().map(|k| (id(*k), mark(*k))).collect(),
            learned: learned.iter().map(|k| id(*k)).collect(),
            not_learned: (0..items.len()).filter(|k| !knows(*k)).map(id).collect(),
            found_share: found.iter().sum::<usize>() as f64 / looked.iter().sum::<usize>().max(1) as f64,
            caught, tried, pictures: usable.len(),
        })
    }

    // ------------------------------------------------------------ saving
    #[allow(clippy::too_many_arguments)]
    fn install(&self, onnx: &Path, metrics: Value, t: Tested, zoom: f64, p: Prepared, failing: Map<String, Value>, pictures: usize) -> PyResult<Value> {
        self.stage("install", 0.0, "");
        let (adv, folder) = (&self.adv, &self.project.folder);
        let place = |from: &Path, name: &str| {
            let tmp = adv.join(format!("{name}.tmp"));
            std::fs::copy(from, &tmp).and_then(|_| std::fs::rename(&tmp, adv.join(name))).map_err(io(adv))
        };
        place(onnx, "model.onnx")?;
        // what it learned, for the next teaching to start from
        let own = onnx.with_extension("vfm");
        if own.is_file() {
            place(&own, "model.vfm")?;
        }
        let _ = std::fs::remove_file(adv.join("model.pt")); // of an older trainer
        let map = |s: &Skipped| Value::Object(s.iter().map(|(k, v)| (k.clone(), v.as_str().into())).collect());
        let tools: Dict = p.items.iter().filter(|i| t.learned.contains(&i.tool.id)).map(|i| (i.tool.id.clone(), i.class.into())).collect();
        let metrics = if metrics.is_object() { metrics } else { json!({}) };
        let trained_at = now();
        let validation = json!({"learned": t.learned, "not_learned": t.not_learned, "found_share": t.found_share, "missing_caught": t.caught,
                                "missing_tried": t.tried, "pictures": t.pictures});
        let skipped = map(&p.skipped);
        let meta = json!({
            "classes": CLASSES, "zoom": zoom, "imgsz": NET, "min_conf": AI_MIN, "base": self.base, "engine": "forge", "tools": tools,
            "trained_at": trained_at, "metrics": metrics, "validation": validation,
            "thresholds": t.thresholds.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<Dict>(), "skipped": skipped, "pictures": pictures,
        });
        let at = adv.join("model.json");
        vs_store::atomic::write_json(&at, &meta, Some(1)).map_err(io(&at))?;

        // the pictures, as good examples: beside earlier teachings' or in
        // their place
        let good = adv.join("good");
        advanced::forget_pictures(folder);
        if !self.s.keep_earlier.load(Ordering::SeqCst) {
            let _ = std::fs::remove_dir_all(&good);
        }
        for q in &self.dropped {
            let _ = std::fs::remove_file(q);
        }
        std::fs::create_dir_all(&good).map_err(io(&good))?;
        for q in good_in(&self.new.join("good")) {
            let stem = q.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            let mut to = good.join(name_of(&q));
            let mut k = 1;
            while to.exists() {
                to = good.join(format!("{stem}_{k}.png"));
                k += 1;
            }
            std::fs::rename(&q, &to).map_err(io(&to))?;
        }
        let pics = good_in(&good);
        let mut added = 0;
        for tool in self.project.build(&self.project.spec)?.iter().filter(|t| t.ty != "align" && (t.roi.is_some() || !t.points.is_empty())) {
            let d = folder.join("training").join(&tool.id).join("ok");
            std::fs::create_dir_all(&d).map_err(io(&d))?;
            for q in &pics {
                let name = name_of(q);
                if self.failed_on.get(&name).is_some_and(|f| f.contains(&tool.id)) {
                    continue;
                }
                // one copy on the disk, however many checks share it
                let to = d.join(format!("advanced_{name}"));
                std::fs::hard_link(q, &to).or_else(|_| std::fs::copy(q, &to).map(|_| ())).map_err(io(&to))?;
                added += 1;
            }
        }
        let _ = std::fs::remove_dir_all(&self.new);
        // the job as it is on disk now: the window may hold changes
        let pj = folder.join("project.json");
        let mut spec: Value = vs_store::atomic::parse(&std::fs::read(&pj).map_err(io(&pj))?).map_err(|e| PyErr::value(e.to_string()))?;
        spec["advanced"] = json!({"requested": true, "trained": true, "model": "advanced/model.onnx", "trained_at": trained_at});
        vs_store::atomic::write_json(&pj, &spec, Some(2)).map_err(io(&pj))?;
        self.stage("install", 1.0, "");
        Ok(json!({
            "metrics": metrics, "validation": validation, "learned": t.learned.len(), "checks": p.items.len() + p.skipped.len(),
            "skipped": skipped, "not_learned": t.not_learned, "pictures": pictures, "examples_added": added, "failing": failing,
            "tiles": {"train": self.tiles.0, "val": self.tiles.1}, "seconds": self.started.elapsed().as_secs_f64(),
        }))
    }
}
fn read(p: &Path) -> PyResult<Mat> {
    imio::imread(p, ops::IMREAD_COLOR).ok_or_else(|| disk(format!("could not read {}", p.display())))
}
fn good_in(d: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| { let n = name_of(p); n.starts_with("good_") && n.ends_with(".png") }).collect();
    v.sort();
    v
}
