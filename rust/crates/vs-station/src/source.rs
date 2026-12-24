//! What feeds a job its pictures: its teach picture, files, a folder, or a
//! camera shared with the application's other jobs.
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use vs_camera::{CameraSettings, CameraThread};
use vs_core::py::{int_or, truthy, Dict};
use vs_cv::{ops, Mat};
use vs_engine::picture_colour::Colour;
use vs_engine::py::{float, quoted, str_of};
use vs_engine::{imio, light_tuning};

pub const IMAGE_EXTS: [&str; 7] = [".png", ".jpg", ".jpeg", ".avif", ".bmp", ".tif", ".tiff"];
/// A picture written less than this ago may still be being written: its size
/// must hold still for as long.
const SETTLE_S: f64 = 0.3;
const WRITE_WAIT_S: f64 = 3.0;
/// Frames let go by after the trigger: those in flight were exposed before it.
const FRESH_FRAMES: usize = 3;
const NOT_SET: &str = "the exact job location is not set";

pub(crate) fn held<T: ?Sized>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
pub(crate) fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}
/// What the system says, without Rust's error number.
pub(crate) fn strerror(e: &std::io::Error) -> String {
    let s = e.to_string();
    s.split(" (os error").next().unwrap_or(&s).into()
}
/// `str(OSError)`
/// As Python words an OSError.
pub fn os_error(e: &std::io::Error, path: &Path) -> String {
    match e.raw_os_error() {
        Some(n) => format!("[Errno {n}] {}: {}", strerror(e), quoted(&path.to_string_lossy())),
        None => e.to_string(),
    }
}
pub(crate) fn name_of(p: &Path) -> String {
    p.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned())
}
pub(crate) fn load(p: &Path) -> Option<Mat> {
    imio::imread(p, ops::IMREAD_COLOR)
}

pub fn is_image(name: &str) -> bool {
    let n = name.to_lowercase();
    IMAGE_EXTS.iter().any(|e| n.ends_with(e))
}
pub fn images_in(folder: &Path) -> Vec<PathBuf> {
    let mut v: Vec<String> = std::fs::read_dir(folder).into_iter().flatten().flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| is_image(n)).collect();
    v.sort();
    v.into_iter().map(|n| folder.join(n)).collect()
}
fn mtime(m: &std::fs::Metadata) -> f64 {
    m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0.0, |d| d.as_secs_f64())
}
pub(crate) fn modified(p: &Path) -> Option<f64> {
    std::fs::metadata(p).ok().map(|m| mtime(&m))
}
/// A job folder's pictures, oldest written first: the order they arrived.
pub fn oldest_images(folder: &Path) -> Vec<PathBuf> {
    let mut v: Vec<(f64, String)> = std::fs::read_dir(folder).into_iter().flatten().flatten().filter_map(|e| {
        let m = std::fs::metadata(e.path()).ok().filter(|m| m.is_file())?;
        let n = e.file_name().to_string_lossy().into_owned();
        is_image(&n).then(|| (mtime(&m), n))
    }).collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    v.into_iter().map(|n| folder.join(n.1)).collect()
}

/// The oldest picture of a job folder, deleted from it: inspected once and
/// never again. One still being written is waited for; one that will not load
/// is renamed '<name>.unreadable', so that it cannot hold up the next boards.
/// `own`: this picture, written in full already.
pub fn take_image(folder: &Path, own: Option<&Path>) -> Result<(Mat, PathBuf), String> {
    let path = match own {
        Some(p) => p.to_path_buf(),
        None => oldest_images(folder).into_iter().next().ok_or_else(|| format!("no images in {}", folder.display()))?,
    };
    let name = name_of(&path);
    let end = Instant::now() + Duration::from_secs_f64(WRITE_WAIT_S);
    let mut last = None;
    let img = loop {
        let Ok(st) = std::fs::metadata(&path) else { return Err(format!("{name} went away")) };
        let size = (st.len(), mtime(&st));
        let fresh = own.is_none() && now() - size.1 < SETTLE_S;
        if !fresh && (last == Some(size) || (last.is_none() && size.0 > 0)) {
            if let Some(m) = load(&path) {
                break m;
            }
        }
        if Instant::now() >= end {
            if let Some(m) = load(&path) {
                break m;
            }
            let mut aside = path.clone().into_os_string();
            aside.push(".unreadable");
            let _ = std::fs::rename(&path, aside);
            return Err(format!("could not read {name} - renamed .unreadable"));
        }
        last = Some(size);
        std::thread::sleep(Duration::from_millis(50));
    };
    // still on disk it would be inspected again on the next run
    std::fs::remove_file(&path).map_err(|e| format!("could not delete {name} after reading it: {}", strerror(&e)))?;
    Ok((img, path))
}

// ------------------------------------------------------------ cameras
/// A started camera, as the station uses it.
pub trait Camera: Send + Sync {
    /// "pylon", "opencv"...; None while it opens and when it could not
    fn backend(&self) -> Option<String>;
    fn is_alive(&self) -> bool;
    fn last_error(&self) -> String;
    fn model(&self) -> String {
        String::new()
    }
    /// new frames that must go by before one is a frame of the part in place
    fn fresh_frames(&self) -> usize {
        FRESH_FRAMES
    }
    /// The newest frame, whenever it was taken.
    fn get_frame(&self) -> Option<Mat>;
    fn frame_after(&self, settle: usize, timeout_s: f64) -> Option<Mat>;
    /// At a job's own exposure and gain; None: the camera's own.
    fn frame_at_exposure(&self, ms: Option<f64>, settle: usize, timeout_s: f64, gain: Option<f64>) -> Option<Mat>;
    fn settings(&self) -> CameraSettings;
    fn update_settings(&self, s: &CameraSettings);
    /// The camera's own exposure and gain again, after a job's.
    fn back_to_own(&self) {}
    /// The program's own thread for this camera, for windows that need more of it.
    fn thread(&self) -> Option<Arc<CameraThread>> {
        None
    }
    /// Ends it; waits until it is closed.
    fn stop(&self);
}
impl Camera for Arc<CameraThread> {
    fn backend(&self) -> Option<String> {
        (**self).backend().map(String::from)
    }
    fn is_alive(&self) -> bool {
        (**self).is_alive()
    }
    fn last_error(&self) -> String {
        (**self).last_error().unwrap_or_default()
    }
    fn model(&self) -> String {
        self.info().get("model").map(str_of).unwrap_or_default()
    }
    fn fresh_frames(&self) -> usize {
        (**self).fresh_frames()
    }
    fn get_frame(&self) -> Option<Mat> {
        (**self).get_frame()
    }
    fn frame_after(&self, settle: usize, timeout_s: f64) -> Option<Mat> {
        (**self).frame_after(None, settle, timeout_s)
    }
    fn frame_at_exposure(&self, ms: Option<f64>, settle: usize, timeout_s: f64, gain: Option<f64>) -> Option<Mat> {
        (**self).frame_at_exposure(ms, settle, timeout_s, gain)
    }
    fn settings(&self) -> CameraSettings {
        (**self).settings()
    }
    fn update_settings(&self, s: &CameraSettings) {
        (**self).update_settings(s.clone(), false);
    }
    fn back_to_own(&self) {
        (**self).update_settings(self.base_settings(), false);
    }
    fn thread(&self) -> Option<Arc<CameraThread>> {
        Some(self.clone())
    }
    fn stop(&self) {
        (**self).stop()
    }
}
/// This computer's cameras, with the settings kept for each.
pub fn real_cameras(kept: Arc<crate::Settings>) -> StartCamera {
    Arc::new(move |i, s| {
        let s = s.cloned().or_else(|| kept.camera(i));
        let t = Arc::new(CameraThread::system(i.max(0) as usize, s));
        t.start();
        Arc::new(t)
    })
}
/// Starts camera `index`, with these settings or those kept for it.
pub type StartCamera = Arc<dyn Fn(i64, Option<&CameraSettings>) -> Arc<dyn Camera> + Send + Sync>;

struct Entry {
    camera: Mutex<Arc<dyn Camera>>,
    users: AtomicUsize,
}
impl Entry {
    fn now(&self) -> Arc<dyn Camera> {
        held(&self.camera).clone()
    }
}
/// The cameras open now. A GigE camera admits one connection, so all jobs, and
/// the windows, share one per number; it closes when the last lets go.
#[derive(Clone)]
pub struct Cameras {
    start: StartCamera,
    open: Arc<Mutex<HashMap<i64, Arc<Entry>>>>,
    /// let go by the last, not closed yet
    closing: Arc<AtomicUsize>,
}
impl Cameras {
    pub fn new(start: StartCamera) -> Cameras {
        Cameras { start, open: Arc::default(), closing: Arc::default() }
    }
    pub fn open(&self, index: i64) -> SharedCamera {
        // two opening at once would refuse each other: one at a time
        let mut all = held(&self.open);
        let entry = match all.get(&index).filter(|e| e.now().is_alive()) {
            Some(e) => e.clone(),
            None => {
                let e = Arc::new(Entry { camera: Mutex::new((self.start)(index, None)), users: AtomicUsize::new(0) });
                all.insert(index, e.clone());
                e
            }
        };
        entry.users.fetch_add(1, Ordering::SeqCst);
        SharedCamera { index, entry, all: self.clone(), released: AtomicBool::new(false) }
    }
    /// New settings for a camera that may be open. A new address closes it and
    /// opens it there, and every handle follows. False when it is not open.
    pub fn apply(&self, index: i64, s: &CameraSettings) -> bool {
        let all = held(&self.open);
        let Some(e) = all.get(&index) else { return false };
        let cam = e.now();
        if s.address.trim() != cam.settings().address.trim() || !cam.is_alive() {
            cam.stop();
            *held(&e.camera) = (self.start)(index, Some(s));
            return true;
        }
        drop(all);
        cam.update_settings(s);
        true
    }
    /// Waits until all are let go and closed: a program that ends before leaves
    /// a GigE camera held, and the next start is refused. False after `limit`.
    pub fn wait_closed(&self, limit: Duration) -> bool {
        let end = Instant::now() + limit;
        loop {
            // both under the lock: `stop` changes them together
            if held(&self.open).is_empty() && self.closing.load(Ordering::SeqCst) == 0 {
                return true;
            }
            if Instant::now() > end {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    /// How many hold camera `index` open.
    pub fn users(&self, index: i64) -> usize {
        held(&self.open).get(&index).map_or(0, |e| e.users.load(Ordering::SeqCst))
    }
}
/// One user's hold on a camera others may be using too; let go when dropped.
pub struct SharedCamera {
    pub index: i64,
    entry: Arc<Entry>,
    all: Cameras,
    released: AtomicBool,
}
impl Camera for SharedCamera {
    fn backend(&self) -> Option<String> {
        self.entry.now().backend()
    }
    fn is_alive(&self) -> bool {
        self.entry.now().is_alive()
    }
    fn last_error(&self) -> String {
        self.entry.now().last_error()
    }
    fn model(&self) -> String {
        self.entry.now().model()
    }
    fn fresh_frames(&self) -> usize {
        self.entry.now().fresh_frames()
    }
    fn get_frame(&self) -> Option<Mat> {
        self.entry.now().get_frame()
    }
    fn frame_after(&self, settle: usize, timeout_s: f64) -> Option<Mat> {
        self.entry.now().frame_after(settle, timeout_s)
    }
    fn frame_at_exposure(&self, ms: Option<f64>, settle: usize, timeout_s: f64, gain: Option<f64>) -> Option<Mat> {
        self.entry.now().frame_at_exposure(ms, settle, timeout_s, gain)
    }
    fn settings(&self) -> CameraSettings {
        self.entry.now().settings()
    }
    fn update_settings(&self, s: &CameraSettings) {
        self.entry.now().update_settings(s)
    }
    fn back_to_own(&self) {
        self.entry.now().back_to_own()
    }
    fn thread(&self) -> Option<Arc<CameraThread>> {
        self.entry.now().thread()
    }
    fn stop(&self) {
        if self.released.swap(true, Ordering::SeqCst) {
            return;
        }
        {
            let mut all = held(&self.all.open);
            if !all.get(&self.index).is_some_and(|e| Arc::ptr_eq(e, &self.entry)) {
                return;
            }
            if self.entry.users.fetch_sub(1, Ordering::SeqCst) > 1 {
                return;
            }
            all.remove(&self.index);
            self.all.closing.fetch_add(1, Ordering::SeqCst);
        }
        self.entry.now().stop(); // waits for the close: not with the list held
        self.all.closing.fetch_sub(1, Ordering::SeqCst);
    }
}
impl Drop for SharedCamera {
    fn drop(&mut self) {
        self.stop();
    }
}

// ------------------------------------------------------------ a job's source
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    Reference,
    Files,
    Folder,
    Camera,
}
impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Reference => "reference",
            Mode::Files => "files",
            Mode::Folder => "folder",
            Mode::Camera => "camera",
        }
    }
}
/// What a source needs of its job for one picture.
#[derive(Debug, Clone, Default)]
pub struct Need {
    pub reference: Option<Mat>,
    /// the job's own, chosen with its AI reference picture or in Picture settings
    pub exposure_ms: Option<f64>,
    pub gain: Option<f64>,
}
impl Need {
    pub fn of(spec: &Dict, reference: Option<&Mat>) -> Need {
        let n = |k: &str| spec.get(k).filter(|v| !v.is_null()).and_then(|v| float(v).ok());
        Need { reference: reference.cloned(), exposure_ms: n("camera_exposure_ms").filter(|v| *v != 0.0), gain: n("camera_gain") }
    }
}
pub type OpenCamera = Arc<dyn Fn(i64) -> Result<Arc<dyn Camera>, String> + Send + Sync>;

/// Taught with the job and saved in it. A folder is looked through again
/// whenever it has been worked through. A source that cannot deliver gives an
/// error, never the teach picture: a dropped camera must not pass parts.
#[derive(Clone, Default)]
pub struct ImageSource {
    pub mode: Mode,
    /// as given; a missing one is said when its turn comes
    pub files: Vec<PathBuf>,
    pub folder: String,
    /// a job folder: oldest picture first, deleted once taken
    pub consume: bool,
    /// ...into which the job's camera saves its picture first
    pub camera_feed: bool,
    pub camera_index: i64,
    pub camera: Option<Arc<dyn Camera>>,
    /// how the station opens a camera
    pub open: Option<OpenCamera>,
    pub index: i64,
    pub current: Option<Mat>,
    pub current_path: Option<PathBuf>,
    pub last_error: String,
    /// black and white from one colour channel
    pub mono: Option<String>,
    /// levels and saturation set with the AI reference picture
    pub colour: Option<Colour>,
    /// relative paths are relative to the application's folder
    pub base: PathBuf,
    /// the result-only program: the teach picture is no source on the line
    pub no_reference: bool,
    /// goes up when another source is chosen: a picture still being taken from
    /// a copy then does not bring the old one back
    pub(crate) chosen: u64,
}
impl ImageSource {
    pub fn new() -> Self {
        ImageSource { index: -1, ..Default::default() }
    }
    pub fn from_spec(spec: Option<&Value>) -> Self {
        let none = Value::Null;
        let spec = spec.unwrap_or(&none);
        let mut s = Self::new();
        let camera = || int_or(spec.get("camera"), 0).unwrap_or(0);
        let folder = spec.get("folder").filter(|f| truthy(Some(f))).map(str_of);
        match (spec.get("mode").and_then(Value::as_str), folder) {
            (Some("files"), _) => {
                s.files = spec.get("paths").and_then(Value::as_array).into_iter().flatten().map(|p| str_of(p).into()).collect();
                s.mode = if s.files.is_empty() { Mode::Reference } else { Mode::Files };
            }
            (Some("folder"), Some(f)) => {
                (s.mode, s.folder) = (Mode::Folder, f);
                s.consume = truthy(spec.get("consume"));
                s.camera_feed = s.consume && truthy(spec.get("camera_feed"));
                s.camera_index = camera();
            }
            (Some("camera"), _) => (s.mode, s.camera_index) = (Mode::Camera, camera()),
            _ => {}
        }
        s.mono = spec.get("mono").filter(|m| truthy(Some(m))).map(str_of);
        s.colour = spec.get("colour").and_then(Colour::of);
        s
    }
    pub fn to_spec(&self) -> Value {
        let files: Vec<_> = self.files.iter().filter(|_| self.mode == Mode::Files).map(|p| p.to_string_lossy()).collect();
        let folder = if self.mode == Mode::Folder { &*self.folder } else { "" };
        let mut out = json!({"mode": self.mode.name(), "paths": files, "folder": folder, "camera": self.camera_index});
        if self.mode == Mode::Folder && self.consume {
            out["consume"] = json!(true);
            if self.camera_feed {
                out["camera_feed"] = json!(true);
            }
        }
        if let Some(m) = &self.mono {
            out["mono"] = json!(m);
        }
        if let Some(c) = &self.colour {
            out["colour"] = c.json();
        }
        out
    }
    fn at(&self, p: &Path) -> PathBuf {
        if p.as_os_str().is_empty() || p.is_absolute() || self.base.as_os_str().is_empty() { p.into() } else { self.base.join(p) }
    }
    /// The job folder, wherever the program runs from.
    pub fn folder_path(&self) -> PathBuf {
        self.at(Path::new(&self.folder))
    }
    /// Why this job cannot take a picture on this PC, before trying: what it
    /// was taught with is not here. Empty when it is; a camera is checked when
    /// it is opened.
    pub fn location_problem(&self) -> String {
        let end = "is not on this PC - change the source and run again";
        match self.mode {
            Mode::Folder if !self.folder_path().is_dir() =>
                format!("{NOT_SET}: folder {} {end}", if self.folder.is_empty() { "(none)" } else { &self.folder }),
            Mode::Files => {
                let gone: Vec<_> = self.files.iter().filter(|f| !self.at(f).is_file()).collect();
                match gone.len() {
                    0 => String::new(),
                    1 => format!("{NOT_SET}: {} {end}", gone[0].display()),
                    n => format!("{NOT_SET}: {} and {} more files {end}", gone[0].display(), n - 1),
                }
            }
            Mode::Reference if self.no_reference => format!("{NOT_SET}: this job has no image source - change the source and run again"),
            _ => String::new(),
        }
    }
    // -------------------------------------------------------- choosing
    pub fn use_reference(&mut self) {
        self.let_go();
        self.mode = Mode::Reference;
    }
    /// No files: the teach picture.
    pub fn use_files(&mut self, files: Vec<PathBuf>) {
        self.let_go();
        self.mode = if files.is_empty() { Mode::Reference } else { Mode::Files };
        (self.files, self.index) = (files, -1);
    }
    pub fn use_folder(&mut self, folder: &str, consume: bool, camera_feed: bool, camera: Option<i64>) {
        self.let_go();
        (self.folder, self.files, self.index) = (folder.into(), vec![], -1);
        self.consume = consume;
        self.camera_feed = consume && camera_feed;
        self.camera_index = camera.unwrap_or(self.camera_index);
        self.mode = Mode::Folder;
    }
    pub fn use_camera(&mut self, camera: Option<Arc<dyn Camera>>, index: i64) {
        self.let_go();
        (self.camera, self.camera_index, self.mode) = (camera, index, Mode::Camera);
    }
    fn let_go(&mut self) {
        self.stop_camera();
        self.chosen += 1;
    }
    /// What a copy that took a picture found out: where it is in its files,
    /// the picture, its camera.
    pub fn after(&mut self, mut copy: ImageSource) {
        let same = |a: &Option<Arc<dyn Camera>>, b: &Option<Arc<dyn Camera>>| match (a, b) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if copy.chosen == self.chosen {
            if !same(&self.camera, &copy.camera) {
                self.stop_camera();
                self.camera = copy.camera.take();
            }
            (self.files, self.index) = (copy.files, copy.index);
            (self.current, self.current_path, self.last_error) = (copy.current, copy.current_path, copy.last_error);
        } else if !same(&self.camera, &copy.camera) {
            copy.stop_camera();
        }
    }
    pub fn stop_camera(&mut self) {
        if let Some(c) = self.camera.take() {
            c.stop();
        }
    }
    /// A job folder the job's own camera saves its pictures into.
    pub fn fed_by_camera(&self) -> bool {
        self.mode == Mode::Folder && self.consume && self.camera_feed
    }
    /// The light is switched for it.
    pub fn uses_camera(&self) -> bool {
        self.mode == Mode::Camera || self.fed_by_camera()
    }
    /// A job folder something else fills.
    pub fn filled_from_outside(&self) -> bool {
        self.mode == Mode::Folder && self.consume && !self.camera_feed
    }
    /// ...with nothing in it yet.
    pub fn waiting(&self) -> bool {
        self.filled_from_outside() && self.location_problem().is_empty() && oldest_images(&self.folder_path()).is_empty()
    }
    pub fn describe(&self) -> String {
        match self.mode {
            Mode::Files => format!("image files ({}), #{}", self.files.len(), self.index + 1),
            Mode::Folder if self.fed_by_camera() => format!("camera {}, through job folder {}", self.camera_index, self.folder),
            Mode::Folder if self.consume => format!("job folder {}", self.folder),
            Mode::Folder => format!("folder {}", self.folder),
            Mode::Camera => format!("camera {}", self.camera_index),
            Mode::Reference => "reference image".into(),
        }
    }

    // -------------------------------------------------------- acquiring
    /// The next picture; None with `last_error` saying why.
    pub fn grab(&mut self, need: &Need) -> Option<Mat> {
        self.last_error = self.location_problem();
        if !self.last_error.is_empty() {
            return None;
        }
        match self.take(need) {
            Ok((m, path)) => {
                (self.current, self.current_path) = (Some(m.clone()), path);
                Some(m)
            }
            Err(e) => {
                self.last_error = e;
                None
            }
        }
    }
    fn take(&mut self, need: &Need) -> Result<(Mat, Option<PathBuf>), String> {
        if self.fed_by_camera() {
            let m = self.from_camera(need)?;
            let dropped = self.drop_into_folder(&m)?;
            return take_image(&self.folder_path(), Some(&dropped)).map(|(m, p)| (m, Some(p)));
        }
        match self.mode {
            Mode::Folder if self.consume => take_image(&self.folder_path(), None).map(|(m, p)| (m, Some(p))),
            Mode::Folder | Mode::Files => {
                if self.mode == Mode::Folder && (self.files.is_empty() || self.index + 1 >= self.files.len() as i64) {
                    // looked through again, going on after the last inspected
                    self.files = images_in(&self.folder_path());
                    self.index = self.current_path.as_ref().and_then(|c| self.files.iter().position(|f| f == c)).map_or(-1, |i| i as i64);
                }
                if self.files.is_empty() {
                    return Err(if self.mode == Mode::Folder { format!("no images in {}", self.folder) } else { "no image files".into() });
                }
                self.index = (self.index + 1) % self.files.len() as i64;
                let path = self.at(&self.files[self.index as usize]);
                match load(&path) {
                    Some(m) => Ok((m, Some(path))),
                    None => Err(format!("could not read {}", name_of(&path))),
                }
            }
            Mode::Camera => self.from_camera(need).map(|m| (m, None)),
            Mode::Reference => need.reference.clone().map(|m| (m, None)).ok_or_else(|| "this job has no reference image".into()),
        }
    }
    fn from_camera(&mut self, need: &Need) -> Result<Mat, String> {
        if self.open.is_some() && self.camera.as_ref().is_some_and(|c| !c.is_alive()) {
            self.stop_camera(); // unplugged, or would not open: once more
        }
        if self.camera.is_none() {
            let Some(open) = &self.open else { return Err("no camera".into()) };
            self.camera = Some(open(self.camera_index).map_err(|e| format!("the camera would not open: {e}"))?);
        }
        let cam = self.camera.clone().ok_or("no camera")?;
        let Some(mut m) = fresh_frame(&*cam, need, 6.0) else {
            let why = cam.last_error();
            return Err(if why.is_empty() { "the camera delivered no image".into() } else { format!("the camera delivered no image: {why}") });
        };
        if let Some(c) = &self.colour {
            m = c.apply(&m).map_err(|e| e.to_string())?;
        }
        if let Some(c) = &self.mono {
            m = light_tuning::to_mono(&m, c).map_err(|e| e.to_string())?;
        }
        Ok(m)
    }
    /// The camera's picture saved into the job folder, under another name
    /// until it is whole.
    fn drop_into_folder(&self, m: &Mat) -> Result<PathBuf, String> {
        let t = vs_core::xml_report::local(now());
        let path = self.folder_path().join(format!("camera{}_{}_{:03}.bmp", self.camera_index, t.format("%Y%m%d_%H%M%S"), t.timestamp_subsec_millis()));
        let mut part = path.clone().into_os_string();
        part.push(".part");
        let part = PathBuf::from(part);
        let done = ops::imencode(".bmp", m, &[]).map_err(|_| "could not be encoded".to_string())
            .and_then(|b| std::fs::write(&part, b).and_then(|()| std::fs::rename(&part, &path)).map_err(|e| os_error(&e, &part)));
        done.map(|()| path).map_err(|e| {
            let _ = std::fs::remove_file(&part);
            format!("the camera's picture could not be saved in {}: {e}", self.folder)
        })
    }
}
/// A frame exposed after this call, waiting for a camera that still opens.
fn fresh_frame(cam: &dyn Camera, need: &Need, timeout_s: f64) -> Option<Mat> {
    let start = Instant::now();
    let left = || timeout_s - start.elapsed().as_secs_f64();
    while cam.backend().is_none() && cam.is_alive() && left() > 0.0 {
        std::thread::sleep(Duration::from_millis(20));
    }
    cam.backend()?;
    let fresh = match cam.fresh_frames() {
        0 => FRESH_FRAMES,
        n => n.min(FRESH_FRAMES),
    };
    cam.frame_at_exposure(need.exposure_ms, fresh, left().max(0.5), need.gain)
}
