//! What a window or a job talks to: a camera on its own thread, which keeps
//! the newest frame. Not a queue that has to be emptied.
use crate::device::Said;
use crate::picture::WhiteBalance;
use crate::{list_devices, rotate_frame, system, Backend, CameraError, CameraSettings, Clock, PylonCamera, Result};
use serde_json::{json, Map, Value as Json};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::ThreadId;
use vs_cv::Mat;

type Call = Box<dyn FnOnce(Option<&mut PylonCamera>) + Send>;

/// An ordinary camera that gives no picture for so long is gone. Slow ones
/// need a second or two for their first.
const WEBCAM_GONE_S: f64 = 5.0;
/// The ordinary camera each number was when it was first opened, per system.
/// When one is unplugged the numbers move up, and another camera would answer
/// to its number: its pictures must never pass for the first one's.
static FIRST_SEEN: Mutex<BTreeMap<(usize, usize), String>> = Mutex::new(BTreeMap::new());
/// Whose exposure and gain the camera has now.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Laid {
    /// Its own settings
    Base,
    /// A job's exposure and gain (None: the camera's own)
    Job(Option<f64>, Option<f64>),
    /// Those of a picture in a sequence: the next job sets its own again.
    Sequence,
}

struct State {
    settings: CameraSettings,
    /// The camera's own settings; a job's are laid over them for its picture.
    base: CameraSettings,
    laid: Laid,
    alive: bool,
    backend: Option<&'static str>,
    info: Map<String, Json>,
    last_error: Option<String>,
    frame: Option<Mat>,
    dirty: bool,
    // Every frame counts `seq` up, every request for settings `gen`. When
    // request N has been applied, `applied` is (N, the `seq` at that moment):
    // "a frame taken with the new setting" is then known, not guessed.
    seq: u64,
    gen: u64,
    applied: (u64, u64),
}
struct Inner {
    index: usize,
    backend: Arc<dyn Backend>,
    clock: Arc<dyn Clock>,
    pylon: bool,
    stop: AtomicBool,
    /// From `start` to the end of the thread.
    running: AtomicBool,
    started: AtomicBool,
    id: OnceLock<ThreadId>,
    state: Mutex<State>,
    calls: Mutex<VecDeque<Call>>,
}

/// A camera and its thread. A copy is another handle on the same camera.
#[derive(Clone)]
pub struct CameraThread(Arc<Inner>);

/// A camera of one `Backend` (the first number): its address, or else its place in the list.
type Key = (usize, String, usize);
/// The thread that has each camera of this process, or is opening it.
static HOLDERS: Mutex<Option<HashMap<Key, Arc<Inner>>>> = Mutex::new(None);

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}
/// Why a thread ended: a camera that failed, for which there may be another
/// way, or something nobody expected.
enum End {
    Camera(CameraError),
    Other(String),
}
impl From<CameraError> for End {
    fn from(e: CameraError) -> Self {
        End::Camera(e)
    }
}

impl CameraThread {
    /// Not started yet. No settings: the defaults.
    pub fn new(backend: Arc<dyn Backend>, index: usize, settings: Option<CameraSettings>) -> Self {
        Self::make(backend, index, settings, true)
    }
    /// The real cameras of this computer.
    pub fn system(index: usize, settings: Option<CameraSettings>) -> Self {
        Self::new(system(), index, settings)
    }
    /// An ordinary (OpenCV) camera, without looking for a Basler one.
    pub fn ordinary(backend: Arc<dyn Backend>, index: usize, settings: Option<CameraSettings>) -> Self {
        Self::make(backend, index, settings, false)
    }
    fn make(backend: Arc<dyn Backend>, index: usize, settings: Option<CameraSettings>, pylon: bool) -> Self {
        let settings = settings.unwrap_or_default();
        CameraThread(Arc::new(Inner {
            index, clock: backend.clock(), pylon: pylon && backend.unavailable().is_none(), backend, stop: false.into(), running: false.into(),
            started: false.into(), id: OnceLock::new(), calls: Mutex::default(),
            state: Mutex::new(State {
                base: settings.clone(), settings, laid: Laid::Base, alive: false, backend: None, info: Map::new(), last_error: None,
                frame: None, dirty: false, seq: 0, gen: 0, applied: (0, 0),
            }),
        }))
    }
    pub fn start(&self) {
        let me = self.0.clone();
        if me.started.swap(true, SeqCst) {
            return;
        }
        me.running.store(true, SeqCst);
        let turn = me.clock.starting();
        let made = std::thread::Builder::new().name(format!("camera {}", me.index)).spawn(move || {
            let _ = me.id.set(std::thread::current().id());
            me.clock.begins(turn);
            me.run();
            me.running.store(false, SeqCst);
            me.clock.ends();
        });
        if let Err(e) = made {
            self.0.state().last_error = Some(format!("camera stopped: {e}"));
            self.0.running.store(false, SeqCst);
        }
    }
    /// The thread runs: opening, delivering frames, or closing.
    pub fn is_alive(&self) -> bool {
        self.0.running.load(SeqCst)
    }
    /// Frames are coming.
    pub fn alive(&self) -> bool {
        self.0.state().alive
    }
    /// "pylon" or "opencv"; None while it is not known yet.
    pub fn backend(&self) -> Option<&'static str> {
        self.0.state().backend
    }
    /// vendor, model, serial, address
    pub fn info(&self) -> Map<String, Json> {
        self.0.state().info.clone()
    }
    pub fn last_error(&self) -> Option<String> {
        self.0.state().last_error.clone()
    }
    pub fn index(&self) -> usize {
        self.0.index
    }
    /// Those the camera has now, a job's exposure included.
    pub fn settings(&self) -> CameraSettings {
        self.0.state().settings.clone()
    }
    pub fn base_settings(&self) -> CameraSettings {
        self.0.state().base.clone()
    }
    pub fn address(&self) -> String {
        self.0.state().settings.address.trim().to_string()
    }
    /// Frames to let go by before one is surely exposed after a request: a
    /// camera that runs freely has frames on their way, a triggered one waits.
    pub fn fresh_frames(&self) -> usize {
        if self.0.state().settings.trigger == "hardware" { 1 } else { 3 }
    }

    /// Runs `f` on the camera's own thread, between two frames, and returns
    /// what it gives. It gets None when there is no Basler camera (an ordinary
    /// one, or closed).
    pub fn call_within<T: Send + 'static>(&self, timeout_s: f64, f: impl FnOnce(Option<&mut PylonCamera>) -> Result<T> + Send + 'static) -> Result<T> {
        if !self.is_alive() || self.backend() != Some("pylon") {
            return f(None);
        }
        let answer: Arc<Mutex<Option<Result<T>>>> = Arc::default();
        let to = answer.clone();
        locked(&self.0.calls).push_back(Box::new(move |cam| {
            let got = catch_unwind(AssertUnwindSafe(|| f(cam))).unwrap_or_else(|e| Err(CameraError(words(&*e))));
            *locked(&to) = Some(got);
        }));
        self.0.clock.wait(timeout_s, &|| locked(&answer).is_some());
        let got = locked(&answer).take();
        got.unwrap_or_else(|| Err(CameraError("the camera did not answer in time".into())))
    }
    /// `call_within` 5 seconds.
    pub fn call<T: Send + 'static>(&self, f: impl FnOnce(Option<&mut PylonCamera>) -> Result<T> + Send + 'static) -> Result<T> {
        self.call_within(5.0, f)
    }
    /// `PylonCamera::describe`; None for an ordinary camera.
    pub fn describe(&self) -> Result<Option<Map<String, Json>>> {
        self.call(|cam| cam.map(|c| c.describe()).transpose())
    }

    /// Applied by the camera's thread before its next frame. `temporary`: for
    /// one picture; otherwise they become the camera's own settings. Returns
    /// the number of the request, for `frame_after`.
    pub fn update_settings(&self, settings: CameraSettings, temporary: bool) -> u64 {
        let mut s = self.0.state();
        if !temporary {
            s.base = settings.clone();
            s.laid = Laid::Base;
        }
        s.settings = settings;
        s.gen += 1;
        s.dirty = true;
        s.gen
    }
    /// Counts the frames that came: another number, another picture.
    pub fn frames(&self) -> u64 {
        self.0.state().seq
    }
    /// The newest frame.
    pub fn get_frame(&self) -> Option<Mat> {
        self.0.state().frame.clone()
    }
    /// A frame really taken after settings request `gen` took effect.
    ///
    /// Frames on their way when a setting lands still carry the old one, so
    /// `settle` new frames go by and the last of them is returned. Without
    /// `gen`: counted from now. None when the time is over: no picture is
    /// better than one at the wrong exposure.
    pub fn frame_after(&self, gen: Option<u64>, settle: usize, timeout_s: f64) -> Option<Mat> {
        let clock = &self.0.clock;
        let deadline = clock.now() + timeout_s;
        let more = settle.max(1) as u64;
        let mut target = None;
        while clock.now() < deadline && self.is_alive() {
            {
                let s = self.0.state();
                if target.is_none() {
                    target = match gen {
                        None => Some(s.seq + more),
                        Some(g) if s.applied.0 >= g => Some(s.applied.1 + more),
                        _ => None,
                    };
                }
                if s.frame.is_some() && target.is_some_and(|t| s.seq >= t) {
                    return s.frame.clone();
                }
            }
            clock.sleep(0.01);
        }
        None
    }
    /// A frame at this exposure (ms) and gain (the camera's own unit); None:
    /// the camera's own setting. The camera is changed only when it differs
    /// from what it has, so that jobs taught at their own exposure keep it and
    /// the others get the camera's back.
    pub fn frame_at_exposure(&self, ms: Option<f64>, settle: usize, timeout_s: f64, gain: Option<f64>) -> Option<Mat> {
        let (base, now) = {
            let s = self.0.state();
            (s.base.clone(), s.laid)
        };
        let ms = ms.filter(|m| base.auto_exposure || (m - base.exposure_ms).abs() >= 1e-3);
        let gain = gain.filter(|g| base.auto_gain || (g - base.gain_db).abs() >= 1e-3);
        let want = if ms.is_none() && gain.is_none() { Laid::Base } else { Laid::Job(ms, gain) };
        if want == now {
            return self.frame_after(None, settle, timeout_s);
        }
        let own = base.exposure_ms;
        let gen = if want == Laid::Base {
            self.update_settings(base, false)
        } else {
            let gen = self.update_settings(over(base, ms, gain), true);
            self.0.state().laid = want;
            gen
        };
        let slow = (settle.max(1) + 1) as f64 * ms.filter(|m| *m != 0.0).unwrap_or(own) / 1000.0;
        self.frame_after(Some(gen), settle, timeout_s + slow)
    }
    /// One frame per capture {id, exposure_ms, gain}, each at its own exposure,
    /// by id. One that did not come is left out, so that it is reported
    /// missing instead of looked at with the wrong exposure.
    pub fn grab_sequence(&self, captures: &[Json], settle: usize, timeout_s: f64) -> Vec<(String, Mat)> {
        let mut out: Vec<(String, Mat)> = vec![];
        let base = self.base_settings();
        for cap in captures {
            let ms = cap["exposure_ms"].as_f64();
            let (gen, frames) = match ms {
                Some(_) => {
                    let gen = self.update_settings(over(base.clone(), ms, cap["gain"].as_f64()), true);
                    self.0.state().laid = Laid::Sequence;
                    (Some(gen), settle.max(1))
                }
                None => (None, 1),
            };
            let slow = (frames + 1) as f64 * ms.unwrap_or(0.0) / 1000.0;
            if let Some(f) = self.frame_after(gen, frames, timeout_s + slow) {
                let id = cap["id"].as_str().unwrap_or("default");
                match out.iter_mut().find(|o| o.0 == id) {
                    Some(o) => o.1 = f,
                    None => out.push((id.into(), f)),
                }
            }
        }
        self.update_settings(base, false);
        out
    }
    /// Stops and lets go of the camera, waiting until it is closed (up to 8
    /// seconds), so that whoever opens it next is not refused.
    pub fn stop(&self) {
        self.stop_within(8.0);
    }
    pub fn stop_within(&self, timeout_s: f64) {
        self.0.stop.store(true, SeqCst);
        self.0.state().alive = false;
        if self.0.id.get() != Some(&std::thread::current().id()) {
            self.0.clock.wait(timeout_s, &|| !self.is_alive());
        }
    }
}
#[cfg(test)]
impl CameraThread {
    /// Frames, requests, and what was applied last.
    pub(crate) fn counts(&self) -> (u64, u64, (u64, u64)) {
        let s = self.0.state();
        (s.seq, s.gen, s.applied)
    }
}
/// Settings with a picture's own exposure and gain laid over them.
fn over(mut s: CameraSettings, ms: Option<f64>, gain: Option<f64>) -> CameraSettings {
    if let Some(ms) = ms {
        (s.auto_exposure, s.exposure_ms) = (false, ms);
    }
    if let Some(g) = gain {
        (s.auto_gain, s.gain_db) = (false, g);
    }
    s
}
/// What a panic said.
fn words(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or("panic".into())
}

/// Python's `call(lambda pc: ...)` as `balance_on_white` needs it.
impl WhiteBalance for CameraThread {
    fn ratios(&mut self) -> Result<Option<[f64; 3]>> {
        self.call(|cam| cam.map_or(Ok(None), |c| c.balance_ratios()))
    }
    fn set_ratios(&mut self, red: f64, blue: f64, green: f64) -> Result<bool> {
        self.call(move |cam| cam.map_or(Ok(false), |c| c.set_balance_ratios(red, blue, green)))
    }
}

impl Inner {
    fn state(&self) -> MutexGuard<'_, State> {
        locked(&self.state)
    }
    fn stopping(&self) -> bool {
        self.stop.load(SeqCst)
    }
    fn run(self: &Arc<Self>) {
        let mut key = None;
        let end = catch_unwind(AssertUnwindSafe(|| self.work(&mut key))).unwrap_or_else(|e| Err(words(&*e)));
        if let Err(e) = end {
            // never without a word: "no image" was all the caller saw
            let mut s = self.state();
            s.alive = false;
            let text = s.last_error.take().filter(|t| !t.is_empty()).unwrap_or(format!("camera stopped: {e}"));
            s.last_error = Some(text.clone());
            drop(s);
            self.backend.log(&text);
        }
        if let Some(k) = key {
            let mut all = locked(&HOLDERS);
            if let Some(all) = all.as_mut().filter(|a| a.get(&k).is_some_and(|o| Arc::ptr_eq(o, self))) {
                all.remove(&k);
            }
        }
    }
    fn work(self: &Arc<Self>, key: &mut Option<Key>) -> Said<()> {
        let address = self.state().settings.address.trim().to_string();
        if let Some(why) = self.backend.unavailable().filter(|_| !address.is_empty()) {
            // not an ordinary camera instead: "not accessible" sent people
            // looking for a program that held it when there was none
            let text = format!("The Basler camera driver (pylon) did not load, so the camera at {address} cannot be opened: {why}. Install the Basler pylon software from baslerweb.com.");
            self.state().last_error = Some(text.clone());
            self.backend.log(&text);
            return Ok(());
        }
        if self.pylon {
            let mut cam = None;
            match self.basler(&address, key, &mut cam) {
                Ok(()) => return Ok(()),
                Err(End::Other(e)) => return Err(e),
                Err(End::Camera(e)) => {
                    let ran = {
                        let mut s = self.state();
                        s.last_error = Some(e.0.clone());
                        s.alive = false;
                        s.backend == Some("pylon")
                    };
                    if let Some(c) = cam.as_mut() {
                        c.close();
                    }
                    self.answer(&mut cam); // nobody is left waiting
                    // A Basler camera was asked for, ran or exists: another
                    // camera, a laptop's own, must not be looked at instead.
                    if ran || !address.is_empty() || !list_devices(&*self.backend).map_err(|e| e.0)?.is_empty() {
                        self.backend.log(&e.0);
                        return Ok(());
                    }
                    self.backend.log(&format!("Pylon path failed ({e}); falling back to OpenCV"));
                }
            }
        }
        if !self.stopping() {
            self.ordinary()?;
        }
        Ok(())
    }
    /// Waits until no other thread of this process has the camera, then has it.
    fn claim(self: &Arc<Self>, address: &str, key: &mut Option<Key>) -> Result<()> {
        let k: Key = (Arc::as_ptr(&self.backend).cast::<()>() as usize, address.into(), if address.is_empty() { self.index } else { 0 });
        let deadline = self.clock.now() + 10.0;
        loop {
            {
                let mut all = locked(&HOLDERS);
                let all = all.get_or_insert_default();
                if all.get(&k).is_none_or(|o| Arc::ptr_eq(o, self) || !o.running.load(SeqCst)) {
                    all.insert(k.clone(), self.clone());
                    *key = Some(k);
                    return Ok(());
                }
            }
            if self.clock.now() > deadline || self.stopping() {
                return Err(CameraError("the camera is still being closed by this application".into()));
            }
            self.clock.sleep(0.05);
        }
    }
    fn applied(&self, gen: u64) {
        let mut s = self.state();
        s.applied = (gen, s.seq);
    }
    fn basler(self: &Arc<Self>, address: &str, key: &mut Option<Key>, slot: &mut Option<PylonCamera>) -> std::result::Result<(), End> {
        let other = |e: CameraError| End::Other(e.0);
        self.claim(address, key)?;
        let cam = slot.insert(PylonCamera::new(self.backend.clone(), self.index, address));
        let info = cam.open_unless(&|| self.stopping())?;
        self.state().info = info;
        if self.stopping() {
            // stopped while it was opening: going on is how a camera stayed
            // held until the program ended
            cam.close();
            return Ok(());
        }
        let taken = || {
            let mut s = self.state();
            s.dirty = false;
            (s.gen, s.settings.clone())
        };
        let (gen, settings) = taken();
        cam.apply_settings(&settings, true);
        let mut structure = settings.structural_key();
        self.applied(gen);
        cam.start().map_err(other)?;
        {
            let mut s = self.state();
            s.backend = Some("pylon");
            s.alive = true;
        }
        while !self.stopping() {
            self.answer(slot);
            let Some(cam) = slot.as_mut() else { break };
            if self.state().dirty {
                let (gen, settings) = taken();
                let wanted = settings.structural_key();
                if wanted != structure {
                    cam.stop().map_err(other)?;
                    cam.apply_settings(&settings, true);
                    cam.start().map_err(other)?;
                    structure = wanted;
                } else {
                    cam.apply_settings(&settings, false);
                }
                self.applied(gen);
            }
            match cam.grab(500) {
                Err(e) => {
                    self.state().last_error = Some(e.0.clone());
                    if cam.removed() {
                        // tried again for ever, it was "alive" without frames;
                        // ended, the next part opens it again
                        return Err(CameraError(format!("The camera was disconnected ({e})")).into());
                    }
                    self.clock.sleep(0.2);
                }
                Ok(None) if !cam.grabbing() => {
                    // not grabbing, `grab` returns at once: do not spin
                    if cam.removed() {
                        return Err(CameraError("The camera was disconnected".into()).into());
                    }
                    self.clock.sleep(0.05);
                }
                Ok(Some(f)) => {
                    let mut s = self.state();
                    s.frame = Some(f);
                    s.seq += 1;
                    if s.last_error.as_ref().is_some_and(|e| e.starts_with("frame lost")) {
                        s.last_error = None;
                    }
                }
                Ok(None) => {
                    if let Some(e) = cam.last_grab_error().filter(|e| !e.is_empty()) {
                        self.state().last_error = Some(format!("frame lost - {e}"));
                    }
                }
            }
        }
        self.state().alive = false;
        if let Some(c) = slot.as_mut() {
            c.close();
        }
        self.answer(slot); // nobody is left waiting
        Ok(())
    }
    /// Runs what `call` left here.
    fn answer(&self, cam: &mut Option<PylonCamera>) {
        loop {
            let Some(f) = locked(&self.calls).pop_front() else { return };
            f(cam.as_mut().filter(|c| c.is_open()));
        }
    }
    fn ordinary(&self) -> Said<()> {
        let Some(mut cap) = self.backend.video(self.index) else {
            self.state().last_error = Some(format!("No camera at index {}. Check the index, or that nothing else has it open.", self.index));
            return Ok(());
        };
        if let Some(name) = self.backend.video_name(self.index) {
            let mut all = FIRST_SEEN.lock().unwrap_or_else(PoisonError::into_inner);
            let key = (Arc::as_ptr(&self.backend) as *const () as usize, self.index);
            if *all.entry(key).or_insert_with(|| name.clone()) != name {
                let text = format!("Camera {} is another camera now: the one it was is unplugged. Plug it in again, or choose the camera under Settings > Camera; after exchanging a camera, start the program again.", self.index);
                drop(all);
                self.state().last_error = Some(text.clone());
                self.backend.log(&text);
                return Ok(());
            }
        }
        {
            let mut s = self.state();
            s.backend = Some("opencv");
            s.info = json!({"vendor": "", "model": format!("OpenCV device {}", self.index), "serial": ""}).as_object().cloned().unwrap_or_default();
            s.alive = true;
        }
        let mut seen = self.clock.now();
        while !self.stopping() {
            {
                // its exposure cannot be set; nobody must wait for it
                let mut s = self.state();
                if s.dirty {
                    s.dirty = false;
                    s.applied = (s.gen, s.seq);
                }
            }
            match cap.read() {
                Some(f) => {
                    let turn = self.state().settings.rotation;
                    let f = rotate_frame(&f, turn).map_err(|e| e.0)?;
                    let mut s = self.state();
                    s.frame = Some(f);
                    s.seq += 1;
                    seen = self.clock.now();
                }
                None if self.clock.now() - seen > WEBCAM_GONE_S => {
                    // Python asks for ever, "alive" without pictures; ended,
                    // the next part opens it again
                    let text = format!("The camera was disconnected (no picture for {WEBCAM_GONE_S} s)");
                    let mut s = self.state();
                    s.last_error = Some(text.clone());
                    s.alive = false;
                    drop(s);
                    self.backend.log(&text);
                    return Ok(());
                }
                None => self.clock.sleep(0.02),
            }
        }
        self.state().alive = false;
        Ok(())
    }
}
