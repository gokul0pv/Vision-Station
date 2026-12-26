//! The application being run: its jobs and their pictures, one run after
//! another with the light on for it, results, queues and logs.
//!
//! Every run has a number, so that a result coming after a newer run was
//! started is ignored rather than shown over it. A panic in a check is that
//! job's error. A run that does not answer in time is given up: its jobs are
//! "not inspected", and the next run starts on a thread of its own.
use crate::event::RunResult;
use crate::pump::{panic_text, Post};
use crate::source::{held, now, Camera, Cameras, ImageSource, Need, OpenCamera};
use crate::words::text;
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use vs_core::barcode::{self, Gate};
use vs_core::py::{int_or, str_or_empty, truthy, Dict};
use vs_cv::{ops, Mat};
use vs_engine::engine::{Options, Project, Store};
use vs_engine::ResultImageWriter;
use vs_light::Light;
use vs_store::picture_index::PictureIndex;
use vs_store::results::{Archive, ResultStore};
use vs_store::{atomic, job, result_images};

pub(crate) const QUEUE_LEN: usize = 32;
/// Long side of a queue's preview.
/// cv2.INTER_AREA and cv2.IMWRITE_JPEG_QUALITY.
const AREA: i32 = 3;
const QUALITY: i32 = 1;
const QUEUE_PREVIEW_PX: f64 = 1600.0;

/// What a run set off, for the controller, in order.
pub(crate) enum Signal {
    Result(String, Arc<RunResult>),
    NotInspected(String, String),
    /// the camera read this part's code
    Code(String, Vec<(String, Arc<RunResult>)>),
    /// the run is over; true: its camera gave no picture
    Finished(bool),
    /// no job had a picture: the run never began
    NoPicture,
    BarcodeNeeded,
    Preview(String, Arc<RunResult>),
    Warmed(f64),
}
/// One job of the open application. `spec` and `reference` are as edited;
/// `project` is as read from disk.
pub(crate) struct Job {
    pub pid: String,
    pub name: String,
    pub project: Arc<Project>,
    pub spec: Arc<Dict>,
    pub reference: Option<Mat>,
    pub source: ImageSource,
    pub last: Option<Arc<RunResult>>,
    pub preview: Option<Arc<RunResult>>,
    preview_no: Arc<Mutex<u64>>,
    pub log: Option<Arc<ResultStore>>,
}
impl Job {
    /// The job with its unsaved edits; the checks are built by who runs it.
    pub fn live(&self) -> Project {
        live(&self.project, (*self.spec).clone(), self.reference.clone())
    }
    pub fn file(&self) -> PathBuf {
        self.project.folder.join("project.json")
    }
    pub fn level(&self) -> Option<i64> {
        level_of(&self.spec)
    }
}
fn live(p: &Project, spec: Dict, reference: Option<Mat>) -> Project {
    Project { folder: p.folder.clone(), id: p.id.clone(), spec, reference, lens: p.lens.clone(), tools: vec![], network: p.network.clone() }
}
pub(crate) fn level_of(spec: &Dict) -> Option<i64> {
    spec.get("light_level").filter(|v| !v.is_null()).and_then(|v| int_or(Some(v), 0).ok())
}
/// These keys written into a recipe file on disk, the rest as it is; null
/// stays null, as in Python.
/// An application's own file. One that cannot be read is an error: taken for an
/// empty one, the next change wrote it back without its jobs.
pub(crate) fn read_app(path: &Path) -> Result<Dict, String> {
    let b = std::fs::read(path).map_err(|e| crate::source::os_error(&e, path))?;
    atomic::parse(&b).map_err(|e| format!("{} is not valid JSON: {e}", path.display()))
}
pub(crate) fn write_recipe_keys(path: &Path, keys: &Dict) -> bool {
    let done = std::fs::read(path).map_err(|e| e.to_string())
        .and_then(|b| atomic::parse::<Dict>(&b).map_err(|e| e.to_string()))
        .and_then(|mut spec| {
            spec.extend(keys.clone());
            atomic::write_json(path, &Value::Object(spec), Some(2)).map_err(|e| e.to_string())
        });
    if let Err(e) = &done {
        eprintln!("[recipe] {} not written: {e}", keys.keys().cloned().collect::<Vec<_>>().join(", "));
    }
    done.is_ok()
}

/// A line of the results queue. Its picture is small and packed: 32 whole
/// ones would hold gigabytes.
pub(crate) struct Entry {
    pub key: u64,
    pub time: String,
    pub pid: String,
    pub result: Arc<Value>,
    pub posted: Vec<(String, Value)>,
    pub jpg: Option<Vec<u8>>,
    pub size: (usize, usize),
}
fn packed(m: &Mat) -> Option<Vec<u8>> {
    let (w, h) = (m.cols(), m.rows());
    let k = (QUEUE_PREVIEW_PX / w.max(h).max(1) as f64).min(1.0);
    let small = if k < 1.0 {
        // thinned first: averaging 20 megapixels is slow
        let pre = thin(m, ((0.5 / k) as usize).max(1));
        let side = |n: usize| ((n as f64 * k) as i32).max(1);
        ops::resize(&pre, side(w), side(h), AREA).ok()?
    } else {
        m.clone()
    };
    ops::imencode(".jpg", &small, &[QUALITY, 88]).ok()
}
/// Every so many-th pixel of every so many-th row.
fn thin(m: &Mat, step: usize) -> Mat {
    if step == 1 {
        return m.clone();
    }
    let n = m.channels();
    let mut out = Vec::with_capacity(m.rows().div_ceil(step) * m.cols().div_ceil(step) * n);
    for y in (0..m.rows()).step_by(step) {
        for p in m.row::<u8>(y).chunks_exact(n).step_by(step) {
            out.extend_from_slice(p);
        }
    }
    Mat::from_slice(m.rows().div_ceil(step), m.cols().div_ceil(step), n, &out)
}

/// One job's part of a run, and what is needed to take its picture.
struct Take {
    pid: String,
    project: Arc<Project>,
    spec: Dict,
    reference: Option<Mat>,
    source: ImageSource,
    file: PathBuf,
}
struct Work {
    pid: String,
    project: Project,
    image: Mat,
}
#[derive(Default)]
struct Grabbed {
    work: Vec<Work>,
    failed: Vec<(String, String)>,
    /// light levels found for jobs that had none
    levels: Vec<(String, i64)>,
    sources: Vec<(String, ImageSource)>,
}
/// The pictures, on any thread.
fn take_all(takes: Vec<Take>, light: &Light, continuous: bool) -> Grabbed {
    let mut out = Grabbed::default();
    for mut t in takes {
        if t.source.uses_camera() {
            // the level its teach picture was taken at, before its picture:
            // the camera then waits for frames exposed after the change
            if let Some(lv) = missing_level(&t.pid, &t.spec, t.reference.as_ref(), &mut t.source, &t.file, light) {
                t.spec.insert("light_level".into(), json!(lv));
                out.levels.push((t.pid.clone(), lv));
            }
            light.use_job_level(&t.pid, level_of(&t.spec));
        }
        if continuous && t.source.waiting() {
            continue; // its next picture has not arrived yet
        }
        match t.source.grab(&Need::of(&t.spec, t.reference.as_ref())) {
            Some(image) => out.work.push(Work { pid: t.pid.clone(), project: live(&t.project, t.spec, t.reference), image }),
            None => out.failed.push((t.pid.clone(), format!("no image: {}", t.source.last_error))),
        }
        out.sources.push((t.pid, t.source));
    }
    out
}
/// A camera job with no light level of its own (its reference was a file with
/// none kept in it) gets one, once: the level at which the camera's picture
/// is as bright as that reference, kept in its recipe.
pub(crate) fn missing_level(pid: &str, spec: &Dict, reference: Option<&Mat>, source: &mut ImageSource, file: &Path, light: &Light) -> Option<i64> {
    let kept = light.cfg().get("job_levels").and_then(|l| l.get(pid)).is_some();
    if level_of(spec).is_some() || reference.is_none() || !light.enabled() || !source.uses_camera() || kept {
        return None;
    }
    let need = Need::of(spec, reference);
    let mut why = String::new();
    let got = light.match_reference(reference, &mut vs_light::level::Search {
        grab: &mut || {
            let m = source.grab(&need);
            why.clone_from(&source.last_error);
            m
        },
        progress: &mut |_, _, _, _| {},
        stop: &|| false,
    });
    match got {
        Ok(lv) => {
            let lv = lv?;
            write_recipe_keys(file, &Dict::from_iter([("light_level".to_string(), json!(lv))]));
            Some(lv)
        }
        Err(e) => {
            vs_light::light::log(&format!("job {pid}: could not match its reference: {}", if why.is_empty() { e } else { why }));
            None
        }
    }
}

pub(crate) struct Station {
    pub store: Arc<Store>,
    pub app: Option<String>,
    pub jobs: Vec<Job>,
    pub queue: VecDeque<Arc<Entry>>,
    pub failures: VecDeque<Arc<Entry>>,
    /// goes up when a queue changed
    pub queue_no: u64,
    pub accept: u64,
    pub reject: u64,
    pub acquisition_errors: u64,
    pub writer: Arc<ResultImageWriter>,
    pub barcode: Gate,
    /// the last code's picture folder
    pub code_folder: String,
    pub pictures: Arc<PictureIndex>,
    pub light: Arc<Light>,
    pub cameras: Cameras,
    pub parallel: bool,
    /// single models opened before: the name each was left with
    pub left_names: HashMap<String, Value>,
    pub operator: String,
    pub posted: Vec<String>,
    pub running: bool,
    pub continuous: bool,
    /// a model is being taught: nothing else runs
    pub held: bool,
    /// why the application's posted items could not be read
    pub unread: Option<String>,
    pub results_only: bool,
    pub signals: Vec<Signal>,
    pub limit: Duration,
    seq: u64,
    /// this run's code, the one its camera read, its jobs without an answer,
    /// and its results
    code: Option<String>,
    code_given: bool,
    code_read: Option<String>,
    left: BTreeSet<String>,
    results: Vec<(String, Arc<RunResult>)>,
    again: (Option<Vec<String>>, bool),
    light_no: u64,
    keys: u64,
    warming: bool,
    nets: Arc<AtomicBool>,
    post: Post,
}

impl Station {
    pub fn new(root: &Path, light: Arc<Light>, cameras: Cameras, results_only: bool, post: Post) -> Result<Station, String> {
        let store = Arc::new(Store::new(root).map_err(|e| e.msg)?);
        // identical training pictures made one file again
        let r = root.to_path_buf();
        let _ = std::thread::Builder::new().name("dedupe".into()).spawn(move || vs_store::dedupe::link_duplicates(&r, None));
        let writer = Arc::new(ResultImageWriter::default());
        let pictures = Arc::new(PictureIndex::default());
        let index = pictures.clone();
        writer.on_written(move |p| index.add(&words(p)));
        let l = Arc::downgrade(&light);
        writer.set_info(Some(Arc::new(move || {
            let n = l.upgrade()?.level_now()?;
            Some(Dict::from_iter([("light_level".to_string(), json!(n))]))
        })));
        let limit = std::env::var("VS_RUN_LIMIT_S").ok().and_then(|v| v.parse().ok()).unwrap_or(90.0);
        Ok(Station {
            store, app: None, jobs: vec![], queue: VecDeque::new(), failures: VecDeque::new(), queue_no: 0, accept: 0, reject: 0,
            acquisition_errors: 0, writer, barcode: Gate::new(None), code_folder: String::new(), pictures, light, cameras, parallel: false, left_names: HashMap::new(),
            operator: String::new(), posted: vec![], running: false, continuous: false, held: false, unread: None, results_only, signals: vec![],
            limit: Duration::try_from_secs_f64(limit).unwrap_or_default(), seq: 0, code: None, code_given: false, code_read: None,
            left: BTreeSet::new(), results: vec![], again: (None, true), light_no: 0, keys: 0, warming: false, nets: Arc::default(), post,
        })
    }
    pub fn job(&self, pid: &str) -> Option<&Job> {
        self.jobs.iter().find(|j| j.pid == pid)
    }
    pub fn job_mut(&mut self, pid: &str) -> Option<&mut Job> {
        self.jobs.iter_mut().find(|j| j.pid == pid)
    }
    /// The jobs of the run under way that gave no answer yet.
    pub fn unanswered(&self) -> impl Iterator<Item = &String> {
        self.left.iter()
    }
    pub fn name(&self, pid: &str) -> String {
        self.job(pid).map_or(pid.into(), |j| j.name.clone())
    }
    pub fn pids(&self) -> Vec<String> {
        self.jobs.iter().map(|j| j.pid.clone()).collect()
    }

    // -------------------------------------------------------- application
    /// The store's jobs; a single model by the name it has here, saved or not.
    fn list(&self) -> Vec<Value> {
        let mut all = self.store.list();
        for x in all.iter_mut().filter(|x| x.get("job").is_none() && x.get("error").is_none()) {
            let id = text(x, "id").to_string();
            let here = self.job(&id).map(|j| j.spec.get("name").cloned().unwrap_or(json!(id)));
            if let Some(name) = here.or_else(|| self.left_names.get(&id).cloned()) {
                x["name"] = name;
            }
        }
        all
    }
    /// Every application, by its id, with its name and how many jobs it has.
    pub fn applications(&self) -> Vec<(String, String, usize)> {
        let mut out: Vec<(String, String, usize)> = vec![];
        for x in self.list() {
            let id = text(&x, "id");
            let job = str_or_empty(x.get("job"));
            let key = if job.is_empty() { id.to_string() } else { job };
            match out.iter_mut().find(|o| o.0 == key) {
                Some(o) => o.2 += 1,
                None => {
                    let own = str_or_empty(x.get("job_name"));
                    let name = if own.is_empty() { x.get("name").map_or(key.clone(), vs_engine::py::str_of) } else { own };
                    out.push((key, name, 1));
                }
            }
        }
        out
    }
    pub fn folder(&self) -> Option<PathBuf> {
        self.app.as_ref().map(|a| self.store.root.join(a))
    }
    pub fn is_job_app(&self) -> bool {
        self.folder().is_some_and(|f| job::Job::is_job(&f))
    }
    /// job.json of a job, project.json of a single model.
    pub fn app_file(&self) -> Option<PathBuf> {
        let f = self.folder()?;
        Some(f.join(if self.is_job_app() { "job.json" } else { "project.json" }))
    }
    pub fn open(&mut self, app: &str) -> Result<(), String> {
        self.stop();
        if let Err(e) = job::Job::move_leftovers(&self.store.root.join(app), now()) {
            eprintln!("[jobs] left in sides: {e}"); // tried again at the next opening
        }
        let all = self.list();
        let of = |k: &str| all.iter().filter(|x| text(x, k) == app).cloned().collect::<Vec<_>>();
        let mut entries = of("job");
        if entries.is_empty() {
            entries = of("id");
        }
        if let Some(why) = entries.iter().find_map(|x| x.get("error")).and_then(Value::as_str) {
            let folder = self.store.root.join(app);
            let file = if job::Job::is_job(&folder) { "job.json" } else { "project.json" };
            return Err(format!("{} cannot be read: {why}", folder.join(file).display()));
        }
        let entries: Vec<(String, String)> = entries.iter().map(|x| {
            let id = text(x, "id").to_string();
            (id.clone(), x.get("name").map_or(id, vs_engine::py::str_of))
        }).collect();
        // side by side: a 20 megapixel teach picture takes a third of a second to read
        let store = &self.store;
        let read: Vec<Result<Arc<Project>, String>> = std::thread::scope(|s| {
            let mut out = vec![];
            for some in entries.chunks(8) {
                let t: Vec<_> = some.iter().map(|(id, _)| s.spawn(move || store.reload(id).map_err(|e| e.msg))).collect();
                out.extend(t.into_iter().map(|t| t.join().unwrap_or_else(|e| Err(panic_text(&*e)))));
            }
            out
        });
        let read = read.into_iter().collect::<Result<Vec<_>, _>>()?;
        // read without an error: only now is the open application let go
        for j in &mut self.jobs {
            j.source.stop_camera(); // a camera must not outlive its job
        }
        self.app = Some(app.into());
        for j in self.jobs.drain(..) { // closes their logs
            if !j.pid.contains('/') {
                self.left_names.insert(j.pid.clone(), j.spec.get("name").cloned().unwrap_or(json!(j.pid)));
            }
        }
        let base = self.folder().unwrap_or_default();
        for ((pid, name), p) in entries.into_iter().zip(read) {
            let source = self.source_of(&p.spec, &base);
            let mut j = Job { source, spec: Arc::new(p.spec.clone()), reference: p.reference.clone(), project: p, pid, name, last: None, preview: None,
                              preview_no: Arc::default(), log: None };
            j.log = open_log(&j);
            self.left_names.remove(&j.pid);
            self.jobs.push(j);
        }
        (self.posted, self.unread) = match self.load_posted() {
            Ok(p) => (p, None),
            Err(why) => (vec![], Some(why)),
        };
        self.reset_counts();
        self.warm_up();
        Ok(())
    }
    pub fn source_of(&self, spec: &Dict, base: &Path) -> ImageSource {
        let mut s = ImageSource::from_spec(spec.get("image_source"));
        let cameras = self.cameras.clone();
        let open: OpenCamera = Arc::new(move |i| Ok(Arc::new(cameras.open(i)) as Arc<dyn Camera>));
        (s.open, s.base, s.no_reference) = (Some(open), base.into(), self.results_only);
        s
    }
    pub fn reset_counts(&mut self) {
        self.queue.clear();
        self.failures.clear();
        self.queue_no += 1;
        (self.accept, self.reject) = (0, 0);
    }
    fn load_posted(&self) -> Result<Vec<String>, String> {
        let spec = if self.is_job_app() {
            self.app_file().map_or(Ok(Dict::new()), |p| read_app(&p))?
        } else {
            self.jobs.first().map(|j| (*j.spec).clone()).unwrap_or_default()
        };
        Ok(spec.get("posted").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).map(String::from).collect())
    }
    /// The reader and the jobs' own networks made ready before the first part.
    fn warm_up(&mut self) {
        self.warming = true;
        let post = self.post.clone();
        let _ = std::thread::Builder::new().name("engine-warm-up".into()).spawn(move || {
            let start = Instant::now();
            let _ = catch_unwind(vs_engine::reader::status);
            let took = start.elapsed().as_secs_f64();
            post.now(move |c| {
                c.st.warming = false;
                c.st.signals.push(Signal::Warmed(took));
            });
        });
        self.warm_jobs(self.jobs.iter().map(|j| j.project.clone()).collect());
    }
    /// Each network loaded and run once, then every check on its own teach
    /// picture, as the first part would.
    pub fn warm_jobs(&mut self, jobs: Vec<Arc<Project>>) {
        let ready = Arc::new(AtomicBool::new(false));
        self.nets = ready.clone();
        let started = std::thread::Builder::new().name("advanced-warm-up".into()).spawn(move || {
            for p in &jobs {
                if let Some(d) = &p.network {
                    let _ = catch_unwind(AssertUnwindSafe(|| d.warm()));
                }
            }
            ready.store(true, Ordering::SeqCst);
            for p in &jobs {
                if let Some(m) = &p.reference {
                    let _ = catch_unwind(AssertUnwindSafe(|| p.inspect(m.clone(), Options { source: "warm-up", ..Default::default() }).map(drop)));
                }
            }
        });
        if started.is_err() {
            self.nets.store(true, Ordering::SeqCst);
        }
    }
    pub fn warming(&self) -> bool {
        self.warming || !self.nets.load(Ordering::SeqCst)
    }
    pub fn open_cameras(&mut self) {
        for j in &mut self.jobs {
            let s = &mut j.source;
            if s.camera.is_none() && s.uses_camera() {
                match s.open.as_ref().map(|o| o(s.camera_index)) {
                    Some(Ok(c)) => s.camera = Some(c),
                    Some(Err(e)) => eprintln!("[camera] not opened ahead: {e}"), // the first part says why
                    None => {}
                }
            }
        }
    }
    /// Read from disk again; its source stays as it is.
    pub fn reload_job(&mut self, pid: &str) -> Result<(), String> {
        let p = self.store.reload(pid).map_err(|e| e.msg)?;
        if let Some(j) = self.job_mut(pid) {
            (j.spec, j.reference, j.project) = (Arc::new(p.spec.clone()), p.reference.clone(), p.clone());
        }
        if p.network.is_some() {
            self.warm_jobs(vec![p]);
        }
        Ok(())
    }
    /// Every job's log opened again where it was closed.
    pub fn open_logs(&mut self) {
        for j in self.jobs.iter_mut().filter(|j| j.log.is_none()) {
            j.log = open_log(j);
        }
    }
    pub fn picture_folders(&self) -> Vec<PathBuf> {
        let root = PathBuf::from(str_or_empty(self.writer.cfg().get("folder")));
        if !root.as_os_str().is_empty() && root.is_dir() { vec![root] } else { vec![] }
    }

    // -------------------------------------------------------- running
    pub fn camera_reads_code(&self, pids: Option<&[String]>) -> bool {
        self.jobs.iter().filter(|j| pids.is_none_or(|p| p.contains(&j.pid))).any(|j| barcode::reads_code(&Value::Object((*j.spec).clone())))
    }
    /// `gate`: the barcode rule applies (the Run view, the line). `code`: the
    /// board's code given outright; the waiting scan is not taken.
    pub fn run_once(&mut self, pids: Option<&[String]>, gate: bool, code: Option<String>) -> bool {
        if self.running || self.held {
            return false;
        }
        let gate = gate && code.is_none() && !self.camera_reads_code(pids);
        let mut code = code;
        if gate && self.barcode.enabled() {
            code = self.barcode.take();
            if code.is_none() {
                self.signals.push(Signal::BarcodeNeeded);
                return false;
            }
        }
        let pids = pids.filter(|p| !p.is_empty()).map_or_else(|| self.pids(), <[_]>::to_vec);
        self.code_given = !gate && code.is_some();
        let takes: Vec<Take> = pids.iter().filter_map(|p| self.job(p)).map(|j| Take {
            pid: j.pid.clone(), project: j.project.clone(), spec: (*j.spec).clone(), reference: j.reference.clone(), source: j.source.clone(), file: j.file(),
        }).collect();
        let camera = takes.iter().any(|t| t.source.uses_camera());
        let (light, continuous) = (self.light.clone(), self.continuous);
        if !camera {
            let g = take_all(takes, &light, continuous);
            let work = self.taken(g);
            if work.is_empty() {
                self.grab_failed(code);
                self.signals.push(Signal::NoPicture);
                return false;
            }
            self.start(code, pids);
            self.begin(work);
            return true;
        }
        // The camera's pictures on a thread of their own: the light on and
        // settled, fresh frames, a job's light level take up to a second a
        // job. The run counts as started now; when no picture comes it ends
        // with no result, as an inspection error does.
        self.start(code, pids);
        let seq = self.seq;
        self.light_no += 1;
        let token = format!("run {}", self.light_no); // its own: a late release never ends the next run's
        let post = self.post.clone();
        let started = std::thread::Builder::new().name("camera-grab".into()).spawn(move || {
            let g = catch_unwind(AssertUnwindSafe(|| {
                light.hold(&token);
                light.settle();
                take_all(takes, &light, continuous)
            })).unwrap_or_else(|e| {
                eprintln!("[run] picture not taken: {}", panic_text(&*e));
                Grabbed::default()
            });
            post.now(move |c| c.st.after_grab(seq, token, g));
        });
        if started.is_err() {
            self.running = false;
        }
        self.running
    }
    fn start(&mut self, code: Option<String>, pids: Vec<String>) {
        self.seq += 1;
        self.running = true;
        (self.code, self.code_read) = (code, None);
        self.results.clear();
        self.left = pids.into_iter().collect();
    }
    /// What taking the pictures found out, and the errors said.
    fn taken(&mut self, g: Grabbed) -> Vec<Work> {
        for (pid, s) in g.sources {
            match self.job_mut(&pid) {
                Some(j) => j.source.after(s),
                None => drop(s),
            }
        }
        for (pid, lv) in g.levels {
            if let Some(j) = self.job_mut(&pid) {
                Arc::make_mut(&mut j.spec).insert("light_level".into(), json!(lv));
            }
        }
        for (pid, why) in g.failed {
            self.acquisition_errors += 1;
            self.signals.push(Signal::NotInspected(pid, why));
        }
        g.work
    }
    fn after_grab(&mut self, seq: u64, token: String, g: Grabbed) {
        let after = int_or(self.light.cfg().get("off_after_ms"), 0).unwrap_or(0);
        if after > 0 {
            let light = self.light.clone();
            self.post.after(Duration::from_millis(after as u64), move |_| light.release(&token));
        } else {
            self.light.release(&token);
        }
        let work = self.taken(g);
        if seq != self.seq || !self.running {
            return; // stopped or overtaken meanwhile
        }
        if !work.is_empty() {
            return self.begin(work);
        }
        self.grab_failed(self.code.clone());
        self.running = false;
        self.signals.push(Signal::Finished(true));
    }
    fn grab_failed(&mut self, code: Option<String>) {
        if code.is_some() && !self.code_given {
            self.barcode.pending = code; // not used: still this part's code
        }
        if self.continuous {
            self.run_again(Duration::from_millis(200)); // the camera may recover
        }
    }
    /// Looked at again when the time comes: Stop in between cancels it.
    fn run_again(&self, after: Duration) {
        self.post.after(after, |c| {
            if c.st.continuous {
                let (pids, gate) = c.st.again.clone();
                c.st.run_once(pids.as_deref(), gate, None);
            }
        });
    }
    fn begin(&mut self, work: Vec<Work>) {
        self.left = work.iter().map(|w| w.pid.clone()).collect();
        let (seq, post, code) = (self.seq, self.post.clone(), self.code.clone());
        let rule = self.barcode.cfg.clone();
        let n = if self.parallel { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { 1 }.min(work.len());
        let todo = Mutex::new(VecDeque::from(work));
        let one = move || {
            loop {
                let Some(w) = held(&todo).pop_front() else { return };
                let pid = w.pid.clone();
                match catch_unwind(AssertUnwindSafe(|| inspect(w, code.as_deref(), &rule))) {
                    Ok(Ok((r, jpg))) => post.now(move |c| c.st.done(seq, &pid, r, jpg)),
                    Ok(Err(e)) => post.now(move |c| c.st.failed(seq, &pid, e)),
                    Err(e) => {
                        let why = format!("RuntimeError: {}", panic_text(&*e));
                        post.now(move |c| c.st.failed(seq, &pid, why));
                    }
                }
            }
        };
        let post = self.post.clone();
        let started = std::thread::Builder::new().name("inspection".into()).spawn(move || {
            std::thread::scope(|s| {
                for _ in 1..n {
                    s.spawn(&one);
                }
                one();
            });
            post.now(move |c| c.st.finished(seq));
        });
        if started.is_err() {
            return self.overdue(seq);
        }
        if !self.limit.is_zero() {
            self.post.after(self.limit, move |c| c.st.overdue(seq));
        }
    }
    /// A run with no answer in time: its unanswered jobs are "not inspected",
    /// never passed, and what comes later belongs to an older run. Continuous
    /// stops: it would only run into the same again.
    fn overdue(&mut self, seq: u64) {
        if seq != self.seq || !self.running {
            return;
        }
        self.seq += 1;
        self.continuous = false;
        for pid in std::mem::take(&mut self.left) {
            self.signals.push(Signal::NotInspected(pid, format!("no result within {:.0} s - not inspected", self.limit.as_secs_f64())));
        }
        self.running = false;
        self.signals.push(Signal::Finished(false));
    }
    pub fn start_continuous(&mut self, pids: Option<Vec<String>>, gate: bool) {
        self.continuous = true;
        self.again = (pids.clone(), gate);
        // one part after another: the light stays on until Stop
        if self.jobs.iter().any(|j| j.source.uses_camera() && pids.as_ref().is_none_or(|p| p.contains(&j.pid))) {
            self.light.hold("continuous");
        }
        if !self.running {
            self.run_once(pids.as_deref(), gate, None);
        }
    }
    pub fn stop(&mut self) {
        self.continuous = false;
        self.light.release("continuous");
    }

    // -------------------------------------------------------- results
    fn done(&mut self, seq: u64, pid: &str, mut r: RunResult, jpg: Option<Vec<u8>>) {
        if seq != self.seq {
            return; // from an older run
        }
        self.left.remove(pid);
        let read = str_or_empty(r.json.get("code"));
        if !read.is_empty() {
            // it names the part's folder and XML, and the run's other jobs go with it
            self.code = Some(read.clone());
            self.code_read = Some(read);
        }
        let code = self.code.clone().filter(|c| !c.is_empty());
        if let Some(c) = &code {
            Arc::make_mut(&mut r.json)["barcode"] = json!(c);
        }
        self.keep_light_adjusted(pid, &r);
        let name = self.name(pid);
        let cfg = code.as_ref().map(|c| {
            // every picture of this part in today's folder, in the folder
            // named after its code; no folder chosen, none kept
            let base = self.writer.cfg();
            let root = str_or_empty(base.get("folder"));
            let cfg = if root.is_empty() { Dict::new() } else { barcode::result_cfg(&base, &root, c) };
            self.code_folder = if root.is_empty() { String::new() } else { result_images::folder_for(&cfg, now()).to_string_lossy().into_owned() };
            self.barcode.last = Some((c.clone(), text(&r.json, "verdict").into()));
            cfg
        });
        let saved = self.writer.submit(r.input.as_ref(), r.json.clone(), &name, cfg.as_ref());
        if saved.is_some() {
            Arc::make_mut(&mut r.json)["saved_paths"] = json!(words(&self.writer.last_submitted()));
        }
        let size = r.input.as_ref().map_or((0, 0), |m| (m.cols(), m.rows()));
        let r = Arc::new(r);
        let posted = self.posted_values(pid, &r);
        let operator = self.operator.clone();
        let Some(j) = self.job_mut(pid) else { return };
        j.last = Some(r.clone());
        if let Some(l) = &j.log {
            l.log((*r.json).clone(), None, &operator, Some(&saved.map_or(String::new(), |p| p.to_string_lossy().into_owned())));
        }
        if r.passed() {
            self.accept += 1;
        } else {
            self.reject += 1;
        }
        self.keys += 1;
        let e = Entry { key: self.keys, time: vs_core::xml_report::local(now()).format("%H:%M:%S").to_string(), pid: pid.into(), result: r.json.clone(), posted, jpg, size };
        let e = Arc::new(e);
        let mut lists = vec![&mut self.queue];
        if !r.passed() {
            lists.push(&mut self.failures);
        }
        for q in lists {
            q.push_back(e.clone());
            if q.len() > QUEUE_LEN {
                q.pop_front();
            }
        }
        self.queue_no += 1;
        self.results.push((pid.into(), r.clone()));
        self.signals.push(Signal::Result(pid.into(), r));
    }
    /// Undo: an inspection taken back. Its pictures are deleted, its log row
    /// removed, and it leaves the counts and queues.
    pub fn discard(&mut self, pid: &str, result: &Value) {
        let uid = text(result, "id").to_string();
        let n = if text(result, "verdict") == "PASS" { &mut self.accept } else { &mut self.reject };
        *n = n.saturating_sub(1);
        let its = |e: &Entry| e.pid == pid && text(&e.result, "id") == uid;
        self.queue.retain(|e| !its(e));
        self.failures.retain(|e| !its(e));
        self.queue_no += 1;
        let saved: Vec<String> = result.get("saved_paths").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).map(String::from).collect();
        if !saved.is_empty() {
            self.writer.discard(&saved.iter().map(PathBuf::from).collect::<Vec<_>>());
            self.pictures.remove(&saved);
        }
        let Some(j) = self.job_mut(pid) else { return };
        if j.last.as_ref().is_some_and(|l| l.text("id") == uid) {
            j.last = None;
        }
        if let Some(l) = j.log.as_ref().filter(|_| !uid.is_empty()) {
            l.remove_run(&uid);
        }
    }
    /// Settings > Light > Keep adjusted: this part's picture sets the light
    /// for the next. Jobs without a level of their own share the brightness
    /// setting, and only the first of them corrects it.
    fn keep_light_adjusted(&self, pid: &str, r: &RunResult) {
        let cfg = self.light.cfg();
        if !self.light.enabled() || !truthy(cfg.get("auto")) {
            return;
        }
        let (Some(img), Some(j)) = (&r.input, self.job(pid)) else { return };
        if !j.source.uses_camera() {
            return;
        }
        let taught = j.level();
        let own = taught.is_some() || cfg.get("job_levels").and_then(|l| l.get(pid)).is_some();
        if !own && self.jobs.iter().find(|j| j.source.uses_camera() && j.level().is_none()).is_none_or(|f| f.pid != pid) {
            return;
        }
        self.light.auto_step(img, j.reference.as_ref(), own.then_some(pid), taught);
    }
    fn failed(&mut self, seq: u64, pid: &str, why: String) {
        if seq == self.seq {
            self.left.remove(pid);
            self.signals.push(Signal::NotInspected(pid.into(), why));
        }
    }
    fn finished(&mut self, seq: u64) {
        if seq != self.seq {
            return;
        }
        self.running = false;
        let results = std::mem::take(&mut self.results);
        if let Some(code) = self.code_read.take() {
            self.signals.push(Signal::Code(code, results));
        }
        self.signals.push(Signal::Finished(false));
        if self.continuous {
            self.run_again(Duration::ZERO);
        }
    }
    fn posted_values(&self, pid: &str, r: &RunResult) -> Vec<(String, Value)> {
        self.posted.iter().filter_map(|item| {
            let (owner, rest) = item.rsplit_once('/').unwrap_or(("", item)); // "<job id>/<check>.<value>"
            let (tool, key) = rest.split_once('.').unwrap_or((rest, ""));
            let t = r.tools().iter().rev().find(|t| owner == pid && text(t, "tool_id") == tool)?;
            let v = if key == "score" { t.get("score") } else { t.get("values").and_then(|v| v.get(key)) };
            Some((item.clone(), v.cloned().unwrap_or_default()))
        }).collect()
    }

    // -------------------------------------------------------- the teach picture
    /// Every check run on the job's teach picture, in the background, for the
    /// newest edit only. Never counted, logged or saved.
    pub fn preview(&mut self, pid: &str) -> bool {
        let post = self.post.clone();
        let Some(j) = self.job(pid).filter(|j| j.reference.is_some()) else { return false };
        let (latest, p, pid) = (j.preview_no.clone(), j.live(), pid.to_string());
        let no = {
            let mut n = held(&latest);
            *n += 1;
            *n
        };
        static ONE: Mutex<()> = Mutex::new(());
        std::thread::Builder::new().name("teach-preview".into()).spawn(move || {
            let _one = held(&ONE); // one after another; older ones step aside
            if *held(&latest) != no {
                return;
            }
            let got = catch_unwind(AssertUnwindSafe(|| {
                let tools = p.build(&p.spec)?;
                let m = p.reference.clone().expect("looked at above");
                p.inspect(m, Options { source: "teach", tools: Some(tools), ..Default::default() })
            }));
            match got {
                Ok(Ok(i)) => post.now(move |c| {
                    if *held(&latest) == no {
                        let r = Arc::new(RunResult::of(i));
                        if let Some(j) = c.st.job_mut(&pid) {
                            j.preview = Some(r.clone());
                            c.st.signals.push(Signal::Preview(pid, r));
                        }
                    }
                }),
                Ok(Err(e)) => eprintln!("[teach preview] {}", e.msg), // half set up: not the editor's end
                Err(e) => eprintln!("[teach preview] {}", panic_text(&*e)),
            }
        }).is_ok()
    }
}
type Seen = (RunResult, Option<Vec<u8>>);
fn inspect(w: Work, code: Option<&str>, rule: &Dict) -> Result<Seen, String> {
    let said = |e: vs_engine::PyErr| format!("{}: {}", e.ty, e.msg);
    let tools = w.project.build(&w.project.spec).map_err(said)?;
    let o = Options { source: "quickbuild", keep_images: true, tools: Some(tools), barcode: code, code_rule: Some(rule) };
    let i = w.project.inspect(w.image, o).map_err(said)?;
    let jpg = packed(&i.input);
    Ok((RunResult::of(i), jpg))
}
pub(crate) fn words(p: &[PathBuf]) -> Vec<String> {
    p.iter().map(|p| p.to_string_lossy().into_owned()).collect()
}
fn open_log(j: &Job) -> Option<Arc<ResultStore>> {
    // a read-only folder must not stop inspection
    ResultStore::open(&j.project.folder, &j.pid, Archive::None, 2000, 4096).map(Arc::new)
        .map_err(|e| eprintln!("[results] {}: {e}", j.pid)).ok()
}
/// For programs without a window: until `f` says so.
pub(crate) fn until(timeout: Duration, mut f: impl FnMut() -> bool) -> bool {
    let end = Instant::now().checked_add(timeout); // None: for ever
    loop {
        if f() {
            return true;
        }
        if end.is_some_and(|e| Instant::now() >= e) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(3));
    }
}
