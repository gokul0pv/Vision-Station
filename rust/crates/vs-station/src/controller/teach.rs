//! The long ones: AI reference picture, model teaching, live test. Each is a
//! handle the window polls and that ends when it is dropped.
use super::run::{balance_under_light, keep_gains};
use super::*;
use crate::settings::ADVANCED_TRAINING;
use crate::source::{Camera, ImageSource, Need};
use crate::station::missing_level;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use vs_engine::engine::Options;
use vs_engine::light_tuning::{self, Chosen, Try};
use vs_engine::picture_colour::{self, Colour};
use vs_engine::{advanced, training};

/// Pictures the AI reference picture offers to choose from.
const PICK: usize = 5;
/// The light held on for this.
const LIVE: &str = "live test";

impl Controller {
    /// A picture of a good part from the camera at the best light and
    /// exposure. `pid`: a job's own camera and a new teach picture for it;
    /// None: camera 0, for a new application or job. None, having said why,
    /// when the job takes no camera pictures.
    pub fn ai_reference(&self, title: &str, pid: Option<&str>) -> Option<AiReference> {
        let mut job = None;
        if let Some(pid) = pid {
            job = self.s.read(|c| c.st.job(pid).filter(|j| j.source.uses_camera()).map(|j| (j.source.clone(), Need::of(&j.spec, j.reference.as_ref()))));
            let Some((src, _)) = &mut job else {
                self.s.with(|c| c.inform("AI reference image", "This job does not take its picture from the camera - set its image source to the camera first."));
                return None;
            };
            // the raw picture: its colour is measured afresh
            (src.mono, src.colour) = (None, None);
        }
        let sh = Arc::new(Search::default());
        let w = Finder { s: self.s.clone(), set: self.set.clone(), light: self.light.clone(), cameras: self.cameras.clone(), title: title.into(),
                         index: job.as_ref().map_or(0, |j| j.0.camera_index), job, sh: sh.clone() };
        std::thread::Builder::new().name("ai-reference".into()).spawn(move || {
            let got = catch_unwind(AssertUnwindSafe(|| w.whole())).unwrap_or_else(|p| Err(crate::pump::panic_text(&*p)));
            if let Err(e) = &got {
                w.s.with(|c| c.warn(&w.title, e.clone()));
            }
            held(&w.sh.state).step = got.ok().flatten().map_or(AiStep::Ended, AiStep::Done);
        }).ok()?;
        Some(AiReference { sh })
    }
    /// The job's reference, light, exposure and colour from what was found.
    pub fn use_ai_reference(&self, pid: &str, got: &AiPicture) -> bool {
        if !self.set_reference(pid, &got.image, false) {
            return false;
        }
        self.s.with(|c| {
            let mut keys = Dict::from_iter([("camera_exposure_ms".to_string(), json!(got.exposure_ms))]);
            if let Some(l) = got.level {
                keys.insert("light_level".into(), json!(l));
            }
            let Some(j) = c.st.job_mut(pid) else { return false };
            let colour = got.colour.as_ref().and_then(Colour::of);
            if j.source.mono.is_some() || j.source.colour.as_ref().map(Colour::json) != colour.as_ref().map(Colour::json) {
                (j.source.mono, j.source.colour) = (None, colour);
                keys.insert("image_source".into(), j.source.to_spec());
            }
            c.write_keys(pid, &keys);
            if got.level.is_some() {
                c.st.light.forget_job(pid);
            }
            c.say(got.message.clone(), 15000);
            true
        })
    }

    /// Settings > General > Use advanced model for training.
    pub fn set_advanced_training(&self, on: bool) {
        self.set.set(ADVANCED_TRAINING, on);
        self.s.with(|c| {
            if !on && c.teach_mode {
                c.set_teach_mode(false);
            }
        });
    }
    /// Run teaches the model instead of inspecting; only with advanced
    /// training on.
    pub fn set_teach_mode(&self, on: bool) {
        self.s.with(|c| c.set_teach_mode(on));
    }
    /// The jobs that can be taught now (`pid`, or every job), nothing else
    /// running until `end_teaching`; empty, having said why.
    pub fn begin_teaching(&self, pid: Option<&str>) -> Vec<String> {
        const NONE: Vec<String> = vec![];
        self.s.with(|c| {
            if !c.set.yes(ADVANCED_TRAINING, false) {
                c.set_teach_mode(false);
                return NONE;
            }
            if c.nothing_to_run() || c.st.held {
                return NONE;
            }
            if c.st.running || c.st.continuous {
                c.say("Stop the inspection before a model teaching run", 5000);
                return NONE;
            }
            if let Err(why) = training::can_train() {
                c.inform("Model teaching run", format!("The AI model cannot be taught on this PC: {why}."));
                c.set_teach_mode(false);
                return NONE;
            }
            c.st.held = true;
            pid.map_or_else(|| c.st.jobs.iter().map(|j| j.pid.clone()).collect(), |p| vec![p.into()])
        })
    }
    /// One job's model taught from its source's pictures. None, having said
    /// why, when it cannot start. Takes a picture first: not on the window's thread.
    pub fn teach(&self, pid: &str) -> Option<Teaching> {
        let (folder, spec, reference, mut src, name) = self.s.with(|c| {
            if c.dirty.contains(pid) && !c.save_job(pid) {
                return None;
            }
            let asked = |c: &Core| c.st.job(pid).map(|j| truthy(j.spec.get("advanced").and_then(|a| a.get("requested"))));
            if !asked(c)? {
                Arc::make_mut(&mut c.st.job_mut(pid)?.spec).insert("advanced".into(), json!({"requested": true, "trained": false}));
                c.save_job(pid);
            }
            let j = c.st.job(pid)?;
            Some((j.project.folder.clone(), j.spec.clone(), j.reference.clone(), j.source.clone(), j.name.clone()))
        })?;
        if self.grab(pid).inspect_err(|e| {
            let e = if e.is_empty() { "the source gave none" } else { e };
            self.s.with(|c| c.warn("Advanced training", format!("No picture for the training: {e}")));
        }).is_err() {
            return None;
        }
        if let Some(now) = self.s.read(|c| c.st.job(pid).map(|j| j.source.clone())) {
            src = now;
        }
        let camera = src.uses_camera();
        let level = if camera { self.level_for(pid, &mut src) } else { crate::station::level_of(&spec) };
        let need = Need::of(&spec, reference.as_ref());
        let mut setup = training::Setup::new(Box::new(move || match src.grab(&need) {
            Some(m) => Ok(Some(m)),
            None => Err(or(&src.last_error, "the camera gave no picture")),
        }));
        setup.model_size = self.set.training_size();
        // a camera job is taught in rounds: the board placed and tilted by hand
        // between them, each round's pictures one per light level
        setup.rounds = camera;
        setup.light = camera.then(|| self.light.clone() as Arc<dyn training::Light>);
        setup.light_level = level;
        setup.job = Some(pid.into());
        match training::Session::start(&folder, setup) {
            Ok(session) => Some(Teaching { s: self.s.clone(), pid: pid.into(), name, session, rounds: camera }),
            Err(e) => {
                self.s.with(|c| c.warn("Advanced training", e.msg));
                None
            }
        }
    }
    /// The job's light level, found by matching its reference when it has none.
    fn level_for(&self, pid: &str, src: &mut ImageSource) -> Option<i64> {
        let (spec, reference, file) = self.s.read(|c| c.st.job(pid).map(|j| (j.spec.clone(), j.reference.clone(), j.file())))?;
        let found = missing_level(pid, &spec, reference.as_ref(), src, &file, &self.light);
        if let Some(lv) = found {
            self.s.with(|c| c.st.job_mut(pid).map(|j| Arc::make_mut(&mut j.spec).insert("light_level".into(), json!(lv))));
        }
        found.or_else(|| crate::station::level_of(&spec))
    }
    /// Every job done, or one cancelled: Run inspects again.
    pub fn end_teaching(&self) {
        self.s.with(|c| {
            c.st.held = false;
            c.set_teach_mode(false);
        });
    }
    /// The model and the good pictures it added, gone. Asks.
    pub fn remove_advanced(&self, pid: &str, said: &Said) -> Asked<bool> {
        self.s.with(|c| {
            if c.st.job(pid).is_none() {
                return Ok(false);
            }
            if said.get(Q::Sure) != Some(&Answer::Yes) {
                return Err(Ask::new(Q::Sure, AskKind::YesNo, "Remove advanced model",
                                    format!("Remove {}'s advanced AI model and the good pictures it added to its checks?", c.st.name(pid))));
            }
            if c.dirty.contains(pid) {
                c.save_job(pid);
            }
            let Some(j) = c.st.job_mut(pid) else { return Ok(false) };
            let folder = j.project.folder.clone();
            advanced::forget_pictures(&folder);
            let _ = std::fs::remove_dir_all(advanced::folder_of(&folder));
            Arc::make_mut(&mut j.spec).shift_remove("advanced");
            c.save_job(pid);
            Ok(true)
        })
    }
    /// The job's camera pictures inspected again and again, nothing saved or
    /// counted. None when it has no camera or something runs.
    pub fn live_test(&self, pid: &str) -> Option<LiveTest> {
        let (mut src, need) = self.s.read(|c| c.st.job(pid).filter(|j| j.source.uses_camera() && !c.st.running)
            .map(|j| (j.source.clone(), Need::of(&j.spec, j.reference.as_ref()))))?;
        let sh = Arc::new(Watch { state: Mutex::new(LiveState { head: "Starting the camera...".into(), ..Default::default() }), ..Default::default() });
        let (me, s, light, pid) = (self.clone_parts(), self.s.clone(), self.light.clone(), pid.to_string());
        let w = sh.clone();
        std::thread::Builder::new().name("live-test".into()).spawn(move || {
            let level = me.level_for(&pid, &mut src);
            light.use_job_level(&pid, level);
            light.hold(LIVE);
            light.settle();
            let mut seen = Seen::default();
            while !w.stop.load(Ordering::SeqCst) {
                if w.pause.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
                let start = Instant::now();
                let got = catch_unwind(AssertUnwindSafe(|| {
                    let img = src.grab(&need).ok_or_else(|| or(&src.last_error, "the camera gave no picture"))?;
                    let p = s.read(|c| c.st.job(&pid).map(|j| j.live())).ok_or("the job is gone")?;
                    let tools = p.build(&p.spec).map_err(|e| e.msg)?;
                    p.inspect(img, Options { source: "live_test", keep_images: true, tools: Some(tools), ..Default::default() }).map_err(|e| e.msg)
                })).unwrap_or_else(|p| Err(crate::pump::panic_text(&*p)));
                let resets = w.resets.load(Ordering::SeqCst);
                if resets != seen.resets {
                    seen = Seen { resets, ..Default::default() };
                }
                match got {
                    Ok(i) => {
                        let new = seen.add(RunResult::of(i), start.elapsed().as_secs_f64());
                        *held(&w.state) = new;
                    }
                    Err(e) => {
                        held(&w.state).status = format!("Not inspected: {e}");
                        std::thread::sleep(Duration::from_millis(500));
                    }
                }
            }
            light.release(LIVE);
        }).ok()?;
        Some(LiveTest { sh })
    }
    fn clone_parts(&self) -> Controller {
        Controller { s: self.s.clone(), set: self.set.clone(), light: self.light.clone(), cameras: self.cameras.clone() }
    }
}
impl Core {
    fn set_teach_mode(&mut self, on: bool) {
        let on = on && self.set.yes(ADVANCED_TRAINING, false);
        self.teach_mode = on;
        self.say(if on { "Run is set to Model teaching run: press Run to teach the AI model" } else { "Run is set to Normal run" }, 5000);
    }
}
fn or(why: &str, else_: &str) -> String {
    if why.is_empty() { else_.into() } else { why.into() }
}

/// How far the search for the best picture is.
#[derive(Clone, Default)]
pub struct AiState {
    pub done: usize,
    pub of: usize,
    /// "Light level 128, exposure 10 ms: 43 % grey, the AI finds 12 components."
    pub text: String,
    pub step: AiStep,
}
#[derive(Clone, Default)]
pub enum AiStep {
    #[default]
    Searching,
    /// the best few, for a person to choose from: `AiReference::choose`
    Choose(Vec<Candidate>),
    /// the AI compares colour settings; `skip_colour` takes the measured one
    Colour,
    Done(AiPicture),
    /// stopped, or an error already said
    Ended,
}
#[derive(Clone)]
pub struct Candidate {
    /// with its own levels and colour
    pub image: Mat,
    pub tried: Try,
}
/// What the search came to.
#[derive(Clone)]
pub struct AiPicture {
    pub image: Mat,
    /// None: the light is not Vision Station's
    pub level: Option<i64>,
    /// None: the camera's own exposure
    pub exposure_ms: Option<f64>,
    pub colour: Option<Value>,
    pub message: String,
    pub result: Option<Chosen>,
}
impl AiPicture {
    /// For `new_application` and `add_job`.
    pub fn first(&self) -> FirstPicture {
        let mut source = json!({"mode": "camera", "paths": [], "folder": "", "camera": 0});
        if let Some(c) = &self.colour {
            source["colour"] = c.clone();
        }
        let mut extra = Dict::from_iter([("image_source".to_string(), source)]);
        extra.extend(self.level.map(|l| ("light_level".to_string(), json!(l))));
        extra.extend(self.exposure_ms.map(|e| ("camera_exposure_ms".to_string(), json!(e))));
        FirstPicture { image: self.image.clone(), extra, message: self.message.clone() }
    }
}
#[derive(Default)]
struct Search {
    state: Mutex<AiState>,
    stop: AtomicBool,
    skip: AtomicBool,
    /// the person's choice, once made
    chosen: Mutex<Option<Option<usize>>>,
}
/// The search on its own thread.
struct Finder {
    s: Arc<Shared>,
    set: Arc<Settings>,
    light: Arc<Light>,
    cameras: Cameras,
    title: String,
    index: i64,
    job: Option<(ImageSource, Need)>,
    sh: Arc<Search>,
}
impl Finder {
    fn stopped(&self) -> bool {
        self.sh.stop.load(Ordering::SeqCst)
    }
    fn say(&self, text: &str) {
        self.s.with(|c| c.say(text, 8000));
    }
    /// None: stopped or none chosen, said.
    fn whole(&self) -> Result<Option<AiPicture>, String> {
        let cam = self.cameras.open(self.index);
        let got = self.search(&cam);
        cam.stop();
        let Some(mut f) = got? else {
            self.say("Stopped - no picture taken");
            return Ok(None);
        };
        // the raw picture is flat: each is shown with its own levels and
        // colour, and the one chosen becomes the job's
        let vivid = self.set.vivid();
        let mut raw = f.shots[0].image.clone();
        if f.shots.len() > 1 {
            let show = f.shots.iter().map(|c| {
                let lifted = || picture_colour::measure(&c.image, picture_colour::SATURATION).ok()??.apply(&c.image).ok();
                Candidate { image: lifted().filter(|_| vivid).unwrap_or_else(|| c.image.clone()), tried: c.tried.clone() }
            }).collect();
            held(&self.sh.state).step = AiStep::Choose(show);
            until(Duration::MAX, || self.stopped() || held(&self.sh.chosen).is_some());
            let Some(c) = held(&self.sh.chosen).flatten().filter(|_| !self.stopped()).and_then(|i| f.shots.get(i)) else {
                self.say("No picture chosen - none taken");
                return Ok(None);
            };
            raw = c.image.clone();
            if let Some(r) = f.result.as_mut() {
                if (c.tried.level, c.tried.exposure_ms) != (r.level, r.exposure_ms) {
                    (r.level, r.best, r.by_person) = (c.tried.level, c.tried.clone(), true);
                    r.exposure_ms = c.tried.exposure_ms.filter(|m| *m != 0.0).or(r.exposure_ms);
                }
                if self.light.enabled() {
                    self.light.send_level(r.level);
                }
            }
        }
        let mut message = match &f.result {
            Some(r) => format!("{} Every run of this job uses it.", r.describe()),
            None => "Picture taken as the camera sees it - Vision Station does not control the light. Settings > Light lets the AI choose the light.".into(),
        };
        if f.balanced {
            self.keep_balance();
        }
        let mut image = raw.clone();
        let mut colour = None;
        if vivid {
            let (c, note) = self.colour(&raw, f.result.is_some());
            if let Some(c) = &c {
                image = c.apply(&raw).map_err(|e| e.msg)?;
            }
            message += &note;
            colour = c.and_then(|c| Colour::of(&c.json())).map(|c| c.json());
        }
        let ms = f.result.as_ref().and_then(|r| r.exposure_ms).filter(|m| *m != 0.0);
        Ok(Some(AiPicture {
            image, colour, message: message + &f.note, level: f.result.as_ref().map(|r| r.level),
            exposure_ms: ms.filter(|m| f.base_ms.is_some_and(|b| (m - b).abs() > 1e-3)), result: f.result,
        }))
    }
    /// The light and the exposure tried, and the best few pictures taken again.
    fn search(&self, cam: &impl Camera) -> Result<Option<Found>, String> {
        const NONE: &str = "the camera gave no picture";
        let failed = |e: String| format!("The picture was not taken: {e}");
        if self.job.is_none() {
            until(Duration::from_secs(12), || cam.backend().is_some() || !cam.is_alive() || self.stopped());
            if cam.backend().is_none() && !self.stopped() {
                return Err(format!("No picture from the camera: {}\n\nCheck Settings > Camera.", or(&cam.last_error(), "the camera did not start")));
            }
        }
        let light = &self.light;
        let tuned = light.enabled() && (light.connected() || light.read().is_ok());
        if tuned && self.s.with(|c| c.hold_exposure(self.index)) {
            std::thread::sleep(Duration::from_millis(800)); // the camera takes the change
        }
        let saved = self.set.camera(self.index);
        let base_ms = saved.as_ref().filter(|s| !s.auto_exposure && s.exposure_ms != 0.0).map(|s| s.exposure_ms);
        let at = std::cell::Cell::new(None);
        let why = std::cell::RefCell::new(String::new());
        let mut src = self.job.clone();
        let mut grab = || {
            let got = match (&mut src, base_ms.is_some() && tuned) {
                (_, true) => cam.frame_at_exposure(at.get(), 3, 6.0, None),
                (Some((src, need)), _) => {
                    let m = src.grab(need);
                    why.replace(src.last_error.clone());
                    return m;
                }
                _ => cam.frame_after(3, 6.0),
            };
            why.replace(cam.last_error());
            got
        };
        let mut f = Found { base_ms, ..Default::default() };
        let done = (|| {
            if tuned {
                (f.balanced, f.note) = self.balance_first(cam, saved.as_ref(), &mut grab);
                let n = light_tuning::LEVELS.len() + light_tuning::fine_levels(128, &[]).len() + base_ms.map_or(0, |_| light_tuning::FACTORS.len());
                *held(&self.sh.state) = AiState { done: 0, of: n + 1, text: format!(
                    "Trying the light and the camera's exposure, {n} pictures; the AI looks at each..."), step: AiStep::Searching };
                let mut set = |ms: f64| {
                    at.set(Some(ms));
                    Ok(())
                };
                let got = light.tune_with_ai(&mut grab, &mut |i, _, t| self.progress(i, t), &|| self.stopped(),
                                             base_ms.map(|b| (&mut set as &mut dyn FnMut(f64) -> _, b)));
                f.result = Some(got.map_err(|e| if self.stopped() { String::new() } else { or(&why.borrow(), &e.msg) })?);
            } else {
                *held(&self.sh.state) = AiState { done: 0, of: 2, text: "Taking the picture...".into(), step: AiStep::Searching };
            }
            if self.stopped() {
                return Ok(());
            }
            light.hold("teach"); // the picture, at the level chosen
            light.settle();
            let tops = f.result.as_ref().map_or(vec![], |r| r.top(PICK));
            let mut take = || {
                let m = grab();
                m.ok_or_else(|| or(&why.borrow(), NONE))
            };
            let shots = || {
                if tops.len() < 2 {
                    return Ok(vec![Candidate { image: take()?, tried: tops.into_iter().next().unwrap_or_default() }]);
                }
                let mut out = vec![];
                for tried in tops {
                    if self.stopped() {
                        break;
                    }
                    light.send_level(tried.level);
                    if base_ms.is_some() {
                        at.set(tried.exposure_ms.filter(|m| *m != 0.0).or(base_ms));
                    }
                    out.push(Candidate { image: take()?, tried });
                }
                Ok(out)
            };
            let got: Result<_, String> = shots();
            light.release("teach");
            f.shots = got?;
            Ok(())
        })();
        if at.get().is_some() {
            cam.back_to_own();
        }
        if self.stopped() {
            return Ok(None);
        }
        done.map_err(failed)?;
        Ok((!f.shots.is_empty()).then_some(f))
    }
    fn progress(&self, i: usize, t: &Try) {
        let exposure = t.exposure_ms.filter(|m| *m != 0.0).map_or(String::new(), |m| format!(", exposure {} ms", vs_core::py::g(m, 6)));
        let mut ai = t.parts.map_or(String::new(), |_| format!(", the AI finds {} components", t.parts_found));
        if let Some(n) = t.text {
            ai += &format!(" and reads {} characters", n as i64);
        }
        let mut s = held(&self.sh.state);
        s.done = i;
        s.text = format!("Light level {}{exposure}: {:.0} % grey{ai}.", t.level, 100.0 * t.mean);
    }
    /// White balanced once under the lit light, then held - only for a camera
    /// with no colour gains kept yet: balanced again on whatever board lies
    /// there, jobs taught before no longer matched their pictures.
    fn balance_first(&self, cam: &impl Camera, saved: Option<&CameraSettings>, grab: super::run::Frames) -> (bool, String) {
        let Some(t) = cam.thread() else { return Default::default() };
        if let Some(s) = saved.filter(|s| !s.auto_white_balance && s.balance_red > 0.0 && s.balance_blue > 0.0) {
            let (red, blue) = (s.balance_red, s.balance_blue);
            if let Err(e) = t.call(move |c| c.map_or(Ok(false), |c| c.set_balance_ratios(red, blue, 1.0))) {
                eprintln!("[camera] kept colour gains not set: {e}");
            }
            return Default::default();
        }
        self.light.hold("teach");
        let (ok, note) = balance_under_light(&self.light, &t, grab);
        self.light.release("teach");
        if ok { (keep_gains(&self.set, self.index, &t), String::new()) } else { (false, format!(" White balance unchanged. {note}")) }
    }
    /// Automatic balance off in the camera's settings: it does not drift in
    /// the dark between runs.
    fn keep_balance(&self) {
        let mut s = self.set.camera(self.index).unwrap_or_default();
        (s.auto_white_balance, s.neutral_balance) = (false, false);
        self.set.save_camera(self.index, &s);
        self.cameras.apply(self.index, &s);
    }
    /// The colour lift the AI reads this board best at; the measured one
    /// without the AI.
    fn colour(&self, raw: &Mat, judged: bool) -> (Option<Colour>, String) {
        let measured = || (picture_colour::measure(raw, picture_colour::SATURATION).ok().flatten(), String::new());
        if !judged {
            return measured();
        }
        {
            let mut s = held(&self.sh.state);
            (s.step, s.text) = (AiStep::Colour, "The AI compares the picture's colour settings...".into());
        }
        let judge = |m: &Mat| {
            let mut t = Try::default();
            light_tuning::ask_ai(m, &mut t)?;
            Ok(t.json())
        };
        let (Some(c), rows) = picture_colour::choose(raw, judge, || self.stopped() || self.sh.skip.load(Ordering::SeqCst)).unwrap_or_else(|e| {
            eprintln!("[colour] AI choice failed: {}", e.msg);
            (None, vec![])
        }) else { return measured() };
        let best = rows.iter().find(|r| r["saturation"].as_f64() == Some(c.saturation)).is_some_and(|r| r.get("score").is_some_and(|s| !s.is_null()));
        let note = if best { format!(" Colour x{:.2}, the AI read the board best at it.", c.saturation) } else { String::new() };
        (Some(c), note)
    }
}
#[derive(Default)]
struct Found {
    result: Option<Chosen>,
    shots: Vec<Candidate>,
    /// colour gains were measured and kept
    balanced: bool,
    note: String,
    /// the camera's own exposure, when it can be varied
    base_ms: Option<f64>,
}

pub struct AiReference {
    sh: Arc<Search>,
}
impl Drop for AiReference {
    fn drop(&mut self) {
        self.stop();
    }
}
impl AiReference {
    pub fn state(&self) -> AiState {
        held(&self.sh.state).clone()
    }
    pub fn stop(&self) {
        self.sh.stop.store(true, Ordering::SeqCst);
    }
    /// None: none of them.
    pub fn choose(&self, which: Option<usize>) {
        *held(&self.sh.chosen) = Some(which);
    }
    pub fn skip_colour(&self) {
        self.sh.skip.store(true, Ordering::SeqCst);
    }
}

/// A job's model being taught; cancelled when dropped unfinished.
pub struct Teaching {
    s: Arc<Shared>,
    pid: String,
    name: String,
    session: training::Session,
    rounds: bool,
}
impl Teaching {
    pub fn state(&self) -> training::State {
        self.session.snapshot()
    }
    /// camera jobs are taught in rounds: the board placed anew before each
    pub fn rounds(&self) -> bool {
        self.rounds
    }
    pub fn take_round(&self) -> bool {
        self.session.take_round()
    }
    /// Enough pictures: train now. `keep_earlier`: also on earlier teachings' pictures.
    pub fn finish_capture(&self, keep_earlier: Option<bool>) -> bool {
        self.session.finish_capture(keep_earlier)
    }
    pub fn cancel(&self) -> bool {
        self.session.cancel()
    }
    /// Once `state().done`: the job reads its model; "ok", "cancelled" or "failed".
    pub fn finish(mut self) -> &'static str {
        if !self.state().done {
            self.cancel();
        }
        self.session.wait();
        let s = self.state();
        let how = if s.ok { "ok" } else if s.cancelled { "cancelled" } else { "failed" };
        self.s.with(|c| {
            if s.ok {
                c.reload_job(&self.pid);
                c.say(format!("{}: advanced model trained and in use", self.name), 10000);
            } else {
                c.say(format!("{}: advanced training {} - the job runs with its classic checks", self.name, if s.cancelled { "cancelled" } else { "stopped" }), 10000);
            }
        });
        how
    }
}
impl Drop for Teaching {
    fn drop(&mut self) {
        self.session.cancel();
    }
}

#[derive(Clone, Default)]
pub struct LiveState {
    /// "PASS   11 of 12 checks pass"
    pub head: String,
    pub tone: Tone,
    /// "24 pictures, 20 passed  -  0.4 s each", or why there is none
    pub status: String,
    pub result: Option<Arc<RunResult>>,
    /// failing checks first
    pub rows: Vec<LiveRow>,
    /// goes up with every picture
    pub frames: u64,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LiveRow {
    pub check: String,
    pub result: String,
    pub passed: bool,
    pub confidence: String,
    pub lowest: String,
    pub message: String,
}
/// What the test has seen since it began, or was reset.
#[derive(Default)]
struct Seen {
    resets: u64,
    frames: u64,
    passed: u64,
    low: HashMap<String, f64>,
}
impl Seen {
    fn add(&mut self, r: RunResult, secs: f64) -> LiveState {
        self.frames += 1;
        self.passed += r.passed() as u64;
        let ty = |t: &Value| t.get("tool_type").or(t.get("type")).cloned();
        let mut tools: Vec<&Value> = r.tools().iter().filter(|t| ty(t) != Some(json!("align"))).collect();
        let good = |t: &Value| text(t, "status") == "pass";
        let ok = tools.iter().filter(|t| good(t)).count();
        let head = format!("{}   {ok} of {} checks pass", if r.passed() { "PASS" } else { "FAIL" }, tools.len());
        tools.sort_by_key(|t| (good(t), text(t, "tool_id").to_string()));
        let shown = |v: Option<f64>| v.map_or("-".into(), |v| format!("{v:.2}"));
        let rows = tools.into_iter().map(|t| {
            let id = text(t, "tool_id");
            let now = t.get("values").and_then(|v| v.get("ai_confidence")).and_then(Value::as_f64);
            if let Some(c) = now {
                self.low.entry(id.into()).and_modify(|l| *l = l.min(c)).or_insert(c);
            }
            let status = text(t, "status").to_uppercase();
            LiveRow {
                check: id.into(), result: if good(t) { "OK".into() } else { or(&status, "-") }, passed: good(t), confidence: shown(now),
                lowest: shown(self.low.get(id).copied()), message: text(t, "message").into(),
            }
        }).collect();
        LiveState {
            head, tone: if r.passed() { Tone::Pass } else { Tone::Fail }, rows, frames: self.frames,
            status: format!("{} pictures, {} passed  -  {secs:.1} s each", self.frames, self.passed), result: Some(Arc::new(r)),
        }
    }
}
#[derive(Default)]
struct Watch {
    state: Mutex<LiveState>,
    stop: AtomicBool,
    pause: AtomicBool,
    resets: AtomicU64,
}
/// The light is on at the job's level until it is dropped.
pub struct LiveTest {
    sh: Arc<Watch>,
}
impl LiveTest {
    pub fn state(&self) -> LiveState {
        held(&self.sh.state).clone()
    }
    pub fn pause(&self, on: bool) {
        self.sh.pause.store(on, Ordering::SeqCst);
    }
    /// Counts and lowest confidences from the start again.
    pub fn reset(&self) {
        self.sh.resets.fetch_add(1, Ordering::SeqCst);
    }
}
impl Drop for LiveTest {
    fn drop(&mut self) {
        self.sh.stop.store(true, Ordering::SeqCst);
    }
}
