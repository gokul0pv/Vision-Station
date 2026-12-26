//! Opening an application, running it, and what the devices are set to.
use super::*;
use crate::settings::{absolute, is_project, same_path};
use crate::source::Camera;
use crate::view::Tile;
use crate::words::fmt_ms;
use vs_camera::{balance_on_white, WhiteBalance};
use vs_camera::{CameraError, CameraThread};
use vs_cv::ops;

/// The light while white is balanced; reflective boards need less.
const BALANCE_LEVEL: i64 = 96;

impl Controller {
    // -------------------------------------------------------- application
    /// Every application in the projects folder: (id, name).
    pub fn applications(&self) -> Vec<(String, String)> {
        self.s.read(|c| c.st.applications()).into_iter().map(|a| (a.0, a.1)).collect()
    }
    /// Asks about unsaved edits and an unfinished board. False: not opened.
    pub fn open_application(&self, app: &str, said: &Said) -> Asked<bool> {
        self.s.with(|c| c.open_application(app, said))
    }
    /// A project folder from anywhere, opened where it is: its parent becomes
    /// the projects folder. False, having said why, when there is no project.
    pub fn open_project_folder(&self, folder: &Path, said: &Said) -> Asked<bool> {
        self.s.with(|c| {
            let folder = absolute(folder);
            let (Some(parent), true) = (folder.parent(), is_project(&folder)) else {
                c.warn("Open project", format!("{} is not a Vision Station project (no job.json or project.json in it).", folder.display()));
                return Ok(false);
            };
            if !same_path(parent, &c.st.store.root) {
                // what is unsaved belongs to the folder being left; both asked
                // before either is done
                if c.dirty.is_empty() || said.get(Q::Unsaved).is_some() {
                    c.settle_board(said, "Open project", "Open another project and drop it?")?;
                }
                if !c.settle_edits(said, true)? {
                    return Ok(false);
                }
                c.cycle = None;
                c.set_root(parent);
            }
            let app = crate::source::name_of(&folder);
            if !c.open_application(&app, said)? {
                return Ok(false);
            }
            c.set.remember(&folder);
            c.say(format!("Opened {app} from {}", parent.display()), 8000);
            Ok(true)
        })
    }
    pub fn root(&self) -> PathBuf {
        self.s.read(|c| c.st.store.root.clone())
    }
    /// The folder projects are listed from and opened in; nothing is opened.
    pub fn set_root(&self, root: &Path) {
        self.s.with(|c| c.set_root(root));
    }
    /// The open application's folder.
    pub fn app_folder(&self) -> Option<PathBuf> {
        self.s.read(|c| c.st.folder())
    }
    /// The jobs' cameras opened now rather than by the first part.
    pub fn open_cameras(&self) {
        self.s.with(|c| c.st.open_cameras());
    }

    // -------------------------------------------------------- running
    /// Run: one inspection of every job; the open board's next job; or a new
    /// board when one camera takes several jobs.
    pub fn run_once(&self) {
        self.s.with(|c| c.run_once());
    }
    /// An editor's run of one job: never held for a barcode.
    pub fn run_job(&self, pid: &str) {
        self.s.with(|c| c.run_job(pid));
    }
    /// F5: inspects `active` (the editor's job in front) or everything. In
    /// teaching mode it returns the jobs to teach, for `teach`; nothing else
    /// runs until `end_teaching`.
    pub fn key_run_once(&self, active: Option<&str>) -> Option<Vec<String>> {
        if self.s.read(|c| c.teach_mode) {
            return Some(self.begin_teaching(active)).filter(|p| !p.is_empty());
        }
        self.s.with(|c| match active {
            Some(p) => c.run_job(p),
            None => c.run_once(),
        });
        None
    }
    /// Run after run until `stop`: of one job (an editor's), or all.
    pub fn start_continuous(&self, pid: Option<&str>) {
        self.s.with(|c| match pid {
            Some(p) => c.st.start_continuous(Some(vec![p.into()]), false),
            None if c.nothing_to_run() => {}
            None => c.st.start_continuous(None, true),
        });
    }
    pub fn stop(&self) {
        self.s.with(|c| c.st.stop());
    }
    /// Until the run under way has finished. For programs without windows and tests.
    pub fn wait(&self, timeout: Duration) -> bool {
        until(timeout, || !self.s.read(|c| c.st.running))
    }
    /// Until every result picture given so far is on the disk.
    pub fn written(&self, timeout: Duration) {
        let writer = self.s.read(|c| c.st.writer.clone());
        writer.flush(timeout);
    }
    pub fn reset_counts(&self) {
        self.s.with(|c| c.st.reset_counts());
    }
    /// A row of the results queue: its picture at the inspected picture's
    /// size, and the results to draw on it.
    pub fn queue_picture(&self, key: u64) -> Option<(Mat, Vec<Value>)> {
        let e = self.s.read(|c| c.st.queue.iter().chain(&c.st.failures).find(|e| e.key == key).cloned())?;
        let mut m = ops::imdecode(e.jpg.as_ref()?, ops::IMREAD_COLOR)?;
        if (m.cols(), m.rows()) != e.size {
            m = ops::resize(&m, e.size.0 as i32, e.size.1 as i32, 0).ok()?;
        }
        Some((m, e.result["tools"].as_array().cloned().unwrap_or_default()))
    }
    /// Jobs side by side, one thread each. This PC's choice, kept.
    pub fn set_parallel(&self, on: bool) {
        self.set.set(crate::settings::PARALLEL, on);
        self.s.with(|c| c.st.parallel = on);
    }

    // -------------------------------------------------------- settings applied
    /// Settings > Light, applied and saved.
    pub fn apply_light(&self, cfg: &Dict) {
        self.s.with(|c| c.apply_light(cfg, true));
    }
    /// Settings > Barcode, or the Run view's dialog.
    pub fn apply_barcode(&self, cfg: &Dict) {
        self.s.with(|c| c.apply_barcode(cfg, true));
    }
    /// Settings > Results, saved. An error when the folder cannot be made:
    /// nothing is changed then.
    pub fn apply_results(&self, cfg: &Dict) -> Result<(), String> {
        let folder = str_or_empty(cfg.get("folder"));
        if !folder.is_empty() {
            std::fs::create_dir_all(&folder).map_err(|e| format!("The folder cannot be created: {}", crate::source::os_error(&e, Path::new(&folder))))?;
        }
        self.set.save_results(cfg);
        self.s.with(|c| c.st.writer.configure(cfg));
        Ok(())
    }
    /// Settings > XML; the settings as kept.
    pub fn apply_xml(&self, cfg: &Dict) -> Dict {
        self.s.with(|c| c.apply_xml(cfg))
    }
    /// Settings > Camera, or Live Camera: saved, and applied to a camera that
    /// is open. False when it is not open.
    pub fn apply_camera(&self, index: i64, s: &CameraSettings) -> bool {
        self.set.save_camera(index, s);
        self.cameras.apply(index, s)
    }
    /// Settings > Camera > Reset camera color: the gains that make white
    /// white, measured under the lit light and kept: (done, what to tell).
    /// Takes seconds: not on the window's thread.
    pub fn balance_camera(&self, index: i64) -> (bool, String) {
        if self.s.read(|c| c.st.running || c.st.continuous) {
            return (false, "Stop inspection before balancing the camera.".into());
        }
        match self.white_gains(index).map(|(r, b)| (vs_engine::py::rf(r, 3), vs_engine::py::rf(b, 3))) {
            Err(e) => (false, format!("Color reset failed. {e}")),
            Ok((r, b)) => {
                let mut s = self.set.camera(index).unwrap_or_default();
                (s.auto_white_balance, s.neutral_balance, s.balance_red, s.balance_blue) = (false, false, r, b);
                self.apply_camera(index, &s);
                (true, format!("White balanced. Red {r:.2}, blue {b:.2}. Saved for camera {index}."))
            }
        }
    }
    /// The gains of red and blue against green that make white white, measured
    /// under the lit light; nothing is kept. Takes seconds.
    pub fn white_gains(&self, index: i64) -> Result<(f64, f64), String> {
        let cam = self.cameras.open(index);
        until(Duration::from_secs(15), || cam.backend().is_some() || !cam.is_alive());
        let why = cam.last_error();
        let t = cam.thread().filter(|_| cam.backend().as_deref() == Some("pylon"))
            .ok_or(if why.is_empty() { "Connect a Basler color camera.".into() } else { why })?;
        let (ok, say) = if self.light.enabled() {
            self.light.hold("balance");
            let got = balance_under_light(&self.light, &t, &mut || t.frame_after(3, 5.0));
            self.light.release("balance");
            got
        } else {
            balance(&t, &mut || t.frame_after(3, 5.0), None)
        };
        if !ok {
            return Err(say);
        }
        let [r, g, b] = t.call(|c| c.map_or(Ok(None), |c| c.balance_ratios())).map_err(|e| e.0)?.ok_or("Camera color gains are unavailable.")?;
        Ok((r / g, b / g))
    }
    /// The rule that lets the camera's pictures through; Windows asks for an
    /// administrator. Not on the window's thread.
    pub fn allow_firewall(&self) {
        let done = vs_light::firewall::allow(None);
        self.s.with(|c| {
            if done {
                c.say("Allowed - the camera's pictures now reach Vision Station. Run again.", 10000);
            } else {
                c.inform("Not allowed", format!("The rule was not added. Ask IT to allow {} for inbound connections.", vs_light::firewall::program().display()));
            }
        });
    }
}

// ------------------------------------------------------------ white balance
pub(super) type Frames<'a> = &'a mut dyn FnMut() -> Option<Mat>;
fn balance(cam: &Arc<CameraThread>, grab: Frames, dim: Option<&mut dyn FnMut() -> bool>) -> (bool, String) {
    struct Gains<'a>(&'a CameraThread);
    impl WhiteBalance for Gains<'_> {
        fn ratios(&mut self) -> vs_camera::Result<Option<[f64; 3]>> {
            self.0.call(|c| c.map_or(Ok(None), |c| c.balance_ratios()))
        }
        fn set_ratios(&mut self, red: f64, blue: f64, green: f64) -> vs_camera::Result<bool> {
            self.0.call(move |c| c.map_or(Ok(false), |c| c.set_balance_ratios(red, blue, green)))
        }
    }
    let mut fresh = || Ok::<_, CameraError>(grab());
    balance_on_white(&mut Gains(cam), &mut fresh, 8, 0.03, dim).unwrap_or_else(|e| (false, e.0))
}
/// Balanced on a lit white patch, with less light for reflective boards; the
/// light's level is put back.
pub(super) fn balance_under_light(light: &Light, cam: &Arc<CameraThread>, grab: Frames) -> (bool, String) {
    let before = light.sent_level().or_else(|| light.found().iter().find(|f| f.0 == 1).map(|f| f.1));
    let mut level = BALANCE_LEVEL;
    let got = if !light.send_level(level) {
        (false, "the light did not respond".into())
    } else {
        light.settle();
        grab(); // exposed before the light came on
        balance(cam, grab, Some(&mut || {
            level > 1 && {
                level /= 2;
                light.send_level(level)
            }
        }))
    };
    if let Some(b) = before.filter(|b| *b != level) {
        light.send_level(b);
    }
    got
}
/// Red and blue against green.
fn gains(cam: &CameraThread) -> Option<(f64, f64)> {
    let [r, g, b] = cam.call(|c| c.map_or(Ok(None), |c| c.balance_ratios())).ok()??;
    let round = |v: f64| vs_engine::py::rf(v, 3);
    Some((round(r / g), round(b / g)))
}
/// The camera's colour gains now, kept in its settings: set again every time
/// it opens.
pub(super) fn keep_gains(set: &Settings, index: i64, cam: &CameraThread) -> bool {
    let Some((r, b)) = gains(cam) else { return false };
    let mut s = set.camera(index).unwrap_or_default();
    (s.balance_red, s.balance_blue, s.auto_white_balance, s.neutral_balance) = (r, b, false, false);
    set.save_camera(index, &s);
    true
}

/// One "finished" less on its way to the line, also when telling it fails.
struct Told(Arc<AtomicUsize>);
impl Drop for Told {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Core {
    // -------------------------------------------------------- application
    fn set_root(&mut self, root: &Path) {
        self.st.stop();
        match vs_engine::engine::Store::new(&absolute(root)) {
            Ok(s) => self.st.store = Arc::new(s),
            Err(e) => self.warn("Open project", e.msg),
        }
    }
    pub(super) fn open_application(&mut self, app: &str, said: &Said) -> Asked<bool> {
        // both asked before either is done
        if self.dirty.is_empty() || said.get(Q::Unsaved).is_some() {
            self.settle_board(said, "Open application", "Open another application and drop it?")?;
        }
        if !self.settle_edits(said, false)? {
            return Ok(false);
        }
        Ok(self.open(app))
    }
    pub(super) fn open(&mut self, app: &str) -> bool {
        self.tell(Event::CloseEditors { pids: None });
        if let Err(e) = self.st.open(app) {
            self.warn("Open application", format!("{app} was not opened.\n\n{e}\n\nNothing was changed. Put back a copy of that file that worked, or correct it."));
            return false;
        }
        (self.cycle, self.last_cycle, self.cancelled, self.panel) = (None, None, None, false);
        self.clear_drafts();
        self.dirty.clear();
        self.app_name = self.st.applications().into_iter().find(|a| a.0 == app).map_or(app.into(), |a| a.1);
        if let Some(why) = self.st.unread.take() {
            self.say(format!("Posted items not shown: {why}"), 15000);
        }
        self.errors.clear();
        self.new_tiles();
        self.camera_mode();
        self.start_line();
        self.steps = self.st.jobs.iter().map(|j| (j.pid.clone(), Steps::new(history::LIMIT))).collect();
        self.snap = self.st.jobs.iter().map(|j| (j.pid.clone(), j.spec.clone())).collect();
        self.tell(Event::Opened { app: app.into() });
        true
    }
    pub(super) fn new_tiles(&mut self) {
        let idle = Tile { tone: Tone::Idle, badge: "IDLE".into(), status: "Not run yet".into() };
        self.tiles = self.st.jobs.iter().map(|j| (j.pid.clone(), idle.clone())).collect();
    }
    pub(super) fn tile(&mut self, pid: &str, tone: Tone, badge: &str, status: String) {
        if let Some(t) = self.tiles.get_mut(pid) {
            *t = Tile { tone, badge: badge.into(), status };
        }
    }

    // -------------------------------------------------------- running
    /// The station's run, with what it set off carried out before going on.
    pub(super) fn run(&mut self, pids: Option<&[String]>, gate: bool, code: Option<String>) -> bool {
        let started = self.st.run_once(pids, gate, code);
        self.react();
        started
    }
    pub(super) fn nothing_to_run(&mut self) -> bool {
        if self.st.jobs.is_empty() {
            self.say("Nothing to run - open or create an application first (File > Open Application)", 6000);
        }
        self.st.jobs.is_empty()
    }
    fn still_inspecting(&mut self) -> bool {
        if self.st.running {
            self.say("Still inspecting - the next run starts when this one finishes", 3000);
        }
        self.st.running
    }
    pub(super) fn run_once(&mut self) {
        if self.nothing_to_run() || self.still_inspecting() {
            return;
        }
        if self.open_cycle().is_some() {
            self.capture_next();
        } else if self.sides_one_by_one() {
            self.start_board(None, true); // barcodes off: one side per Run
        } else {
            self.run(None, true, None);
        }
    }
    fn run_job(&mut self, pid: &str) {
        if !self.still_inspecting() {
            self.run(Some(&[pid.to_string()]), false, None);
        }
    }
    pub(super) fn job_result(&mut self, pid: &str, r: Arc<RunResult>) {
        let in_cycle = self.cycle_result(pid, &r);
        let ng = str_or_empty(r.json.get("barcode_ng"));
        let ms = fmt_ms(r.total_ms());
        if ng.is_empty() {
            let failed = self.failed_in(pid, &r.json);
            let failed = if failed.is_empty() { String::new() } else { format!("   failed: {}", failed.join(", ")) };
            let (tone, badge) = if r.passed() { (Tone::Pass, "ACCEPT") } else { (Tone::Fail, "REJECT") };
            self.tile(pid, tone, badge, format!("{ms}{failed}"));
        } else {
            self.tile(pid, Tone::Fail, "NG", format!("{ms}   {ng}")); // not the scanned part
        }
        let name = self.st.name(pid);
        let aborted = r.json.get("aborted").filter(|a| truthy(Some(a))).map(vs_engine::py::str_of);
        if !ng.is_empty() {
            self.say(ng.clone(), 15000);
            if r.text("barcode").is_empty() && self.st.camera_reads_code(Some(&[pid.to_string()])) {
                self.bar_say(ng.clone(), Tone::Fail);
            }
        } else if let Some(a) = aborted.filter(|_| r.tools().is_empty()) {
            self.say(format!("{name}: {a}"), 15000); // rejected because nothing was checked
        }
        if let Some(p) = self.st.job(pid).and_then(|j| j.log.as_ref()).map(|l| l.problem()).filter(|p| !p.is_empty()) {
            self.say(format!("{name}: {p}"), 15000);
        }
        if let Some((code, verdict)) = self.st.barcode.last.clone().filter(|_| !r.text("barcode").is_empty() && !in_cycle) {
            self.bar_done(&code, &verdict, !ng.is_empty());
        }
        self.cycle_ms = Some(r.total_ms());
        self.errors.remove(pid);
        self.to_line({
            let (pid, json) = (pid.to_string(), r.json.clone());
            move |l| l.result(&pid, &json)
        });
        self.tell(Event::Result { pid: pid.into(), result: r });
        if in_cycle {
            self.cycle_advanced();
        }
    }
    /// Shown in amber: the job was not inspected.
    pub(super) fn job_error(&mut self, pid: &str, why: String) {
        let name = self.st.name(pid);
        if self.cycle.as_mut().is_some_and(|c| c.failed(pid)) {
            self.say(format!("{name}: no picture ({why}) - press Capture to try again"), 10000);
            self.show_cycle();
        }
        self.say(format!("{name}: {why}"), 8000);
        self.tile(pid, Tone::Warn, "ERROR", why.clone());
        self.errors.insert(pid.into(), why.clone());
        if why.to_lowercase().contains("camera") && !self.firewall_asked {
            self.firewall_asked = true; // once a session
            // netsh is asked on a thread of its own: it can take a second
            let post = self.post.clone();
            std::thread::spawn(move || {
                if vs_light::firewall::should_offer() {
                    post.now(|c| c.tell(Event::AskFirewall));
                }
            });
        }
        self.to_line({
            let (pid, why) = (pid.to_string(), why.clone());
            move |l| l.error(&pid, &why)
        });
        self.tell(Event::NotInspected { pid: pid.into(), why });
    }
    pub(super) fn run_finished(&mut self, no_picture: bool) {
        if let Some(c) = &mut self.cycle {
            // no result for the job: it waits for its picture again
            c.cancel_capture();
            self.show_cycle();
        }
        let g = &self.st.barcode;
        if g.enabled() && g.pending.as_ref().is_some_and(|p| !p.is_empty()) && g.cfg.get("auto_run").is_none_or(|v| truthy(Some(v))) && !no_picture {
            // a code scanned during the last inspection: its part is next (not
            // the code of a run whose camera gave no picture)
            self.post.now(Core::run_once);
        }
        // from here until it is told, `running` of the line waits
        self.telling.fetch_add(1, Ordering::SeqCst);
        let telling = Told(self.telling.clone());
        match self.line.clone() {
            Some(l) => self.out.push(Out::Do(Box::new(move || {
                let _telling = telling;
                l.finished();
            }))),
            None => drop(telling),
        }
        self.tell(Event::RunFinished);
    }

    // -------------------------------------------------------- the light and the camera
    pub(super) fn light_event(&mut self, e: LightEvent) {
        if let LightEvent::Level { cfg: then, .. } = e {
            // a level found is the starting level next time; the settings as
            // they are now: a light switched off tells its last ones
            let mut cfg = self.st.light.cfg();
            if !truthy(cfg.get("enabled")) {
                cfg.extend(then.get("in_use").map(|v| ("in_use".to_string(), v.clone()))); // handed back
            }
            self.set.save_light(&cfg);
            self.tell(Event::Settings("light"));
        }
    }
    pub(super) fn apply_light(&mut self, cfg: &Dict, save: bool) {
        let cfg = vs_core::py::merged(&vs_light::light::defaults(), Some(cfg));
        if save {
            self.set.save_light(&cfg);
        }
        self.st.light.configure(&cfg);
        self.hold_exposure(0);
        self.keep_camera_balance(0);
        let err = self.st.light.error();
        if truthy(cfg.get("enabled")) && !err.is_empty() {
            self.say(format!("Light: {err}"), 10000);
        }
    }
    /// With Vision Station setting the light, the camera's automatic exposure
    /// and gain are switched off: they undid every change of it. True when
    /// they were on.
    pub(super) fn hold_exposure(&mut self, index: i64) -> bool {
        let Some(mut s) = self.set.camera(index).filter(|s| self.st.light.enabled() && (s.auto_exposure || s.auto_gain)) else { return false };
        (s.auto_exposure, s.auto_gain) = (false, false);
        self.set.save_camera(index, &s);
        self.st.cameras.apply(index, &s);
        let g = |v| vs_core::py::g(v, 6);
        self.camera_note(format!("Camera: automatic exposure and gain switched off (exposure {} ms, gain {}) - with Vision Station setting the light, \
                                  they undid every change of it", g(s.exposure_ms), g(s.gain_db)));
        true
    }
    /// Added to a note shown a moment ago rather than replacing it.
    fn camera_note(&mut self, text: String) {
        let text = match self.camera_noted.take() {
            Some((at, old)) if at.elapsed() < Duration::from_secs(2) && !old.contains(&text) => format!("{old}.   {}", text.replace("Camera: ", "")),
            _ => text,
        };
        self.camera_noted = Some((Instant::now(), text.clone()));
        self.tell(Event::Settings("camera"));
        self.say(text, 15000);
    }
    /// A light switched off between runs and a camera balancing white all the
    /// time do not mix: in the dark it balances on black. So white is balanced
    /// once with the light on, in the background, and then held.
    fn keep_camera_balance(&mut self, index: i64) -> bool {
        let light = self.st.light.clone();
        if !light.enabled() || truthy(light.cfg().get("always_on")) {
            return false;
        }
        let Some(mut s) = self.set.camera(index).filter(|s| s.auto_white_balance) else { return false };
        s.auto_white_balance = false;
        self.set.save_camera(index, &s);
        self.camera_note("Camera: white balanced once with the light on, then held - balancing continuously, it drifted in the dark between runs".into());
        let (cameras, set) = (self.st.cameras.clone(), self.set.clone());
        std::thread::Builder::new().name("balance-once".into()).spawn(move || {
            let cam = cameras.open(index);
            until(Duration::from_secs(10), || cam.backend().is_some());
            let Some(t) = cam.thread().filter(|_| cam.backend().as_deref() == Some("pylon")) else { return };
            cameras.apply(index, &s);
            light.hold("balance");
            if balance_under_light(&light, &t, &mut || t.frame_after(3, 5.0)).0 {
                keep_gains(&set, index, &t);
            }
            light.release("balance");
        }).is_ok()
    }

    // -------------------------------------------------------- the line
    /// Told once the lock is let go: a slow client does not hold the station.
    pub(super) fn to_line(&mut self, f: impl FnOnce(&LineServer) + Send + 'static) {
        if let Some(l) = self.line.clone() {
            self.out.push(Out::Do(Box::new(move || f(&l))));
        }
    }
}
