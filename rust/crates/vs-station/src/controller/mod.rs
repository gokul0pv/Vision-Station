//! What the application does, for any window: commands, a snapshot of
//! everything shown, and events. Every method may be called from any thread;
//! those that take long say so.
mod board;
mod edit;
mod inspect;
mod jobs;
mod look;
mod run;
mod teach;

pub use inspect::{InspectBoard, InspectJob, InspectNow};
pub use jobs::Postable;
pub use teach::{AiPicture, AiReference, AiState, AiStep, Candidate, LiveRow, LiveState, LiveTest, Teaching};

use crate::event::*;
use crate::pump::{Out, Post, Shared};
use crate::recipe::Shape;
use crate::settings::Settings;
use crate::source::{held, now, Cameras, StartCamera};
use crate::station::{until, Signal, Station};
use crate::view::{History, View};
use crate::words::{text, Tone};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};
use vs_camera::CameraSettings;
use vs_core::board_cycle::BoardCycle;
use vs_core::history::{self, History as Steps};
use vs_core::py::{int_or, str_or_empty, strip, truthy, Dict};
use vs_core::{barcode, xml_report};
use vs_cv::Mat;
use vs_light::{reader::Outside, AutoScanner, Light, LightEvent, ScanEvent};
use vs_line::LineServer;
use vs_store::picture_index::PictureIndex;

/// What the controller works with; tests give it fakes.
pub struct Setup {
    /// the folder of the projects
    pub root: PathBuf,
    pub settings: Arc<Settings>,
    pub start_camera: StartCamera,
    pub light: Arc<Light>,
    pub scanner: Outside,
    /// the results program: no teach picture as a source, no teaching
    pub results_only: bool,
}
impl Setup {
    /// This computer's camera, light and scanner.
    pub fn new(root: &Path, settings: Arc<Settings>) -> Setup {
        Setup { root: root.into(), start_camera: crate::source::real_cameras(settings.clone()), settings, light: Light::new(),
                scanner: Outside::default(), results_only: false }
    }
}
/// Clones are the same station. The last one gone ends its thread; `close`
/// hands the light back and lets the last inspection finish.
#[derive(Clone)]
pub struct Controller {
    s: Arc<Shared>,
    set: Arc<Settings>,
    light: Arc<Light>,
    cameras: Cameras,
}

/// The barcode bar's own words.
#[derive(Default)]
struct Bar {
    field: String,
    text: String,
    tone: Tone,
    folder: String,
    camera: bool,
}
/// Everything behind the one lock.
pub(crate) struct Core {
    pub st: Station,
    pub out: Vec<Out>,
    set: Arc<Settings>,
    post: Post,
    me: Weak<Shared>,
    app_name: String,
    // a board taken one job at a time, and the one before it
    cycle: Option<BoardCycle>,
    last_cycle: Option<BoardCycle>,
    cancelled: Option<String>,
    panel: bool,
    errors: BTreeMap<String, String>,
    tiles: HashMap<String, crate::view::Tile>,
    cycle_ms: Option<f64>,
    dirty: BTreeSet<String>,
    steps: HashMap<String, Steps<Arc<Dict>>>,
    snap: HashMap<String, Arc<Dict>>,
    bar: Bar,
    scan: Arc<AutoScanner>,
    scan_key: Option<Vec<String>>,
    scan_until: Option<Instant>,
    held_seen: bool,
    busy_refused: Option<String>,
    folder_tried: Option<(Option<String>, String, PathBuf, u64)>,
    xml_cfg: Dict,
    xml: crate::view::Xml,
    line: Option<Arc<LineServer>>,
    /// runs that ended and whose end the line has not been told yet
    telling: Arc<AtomicUsize>,
    line_text: (String, Tone),
    operator_mode: bool,
    teach_mode: bool,
    camera_noted: Option<(Instant, String)>,
    firewall_asked: bool,
    closing: bool,
    /// an application made or imported whose opening is being asked about: what
    /// it was made from, and its id
    made: Option<(String, String)>,
    queue_seen: Option<(u64, Vec<String>)>,
    queue: crate::view::Queue,
}

impl Controller {
    /// Opens the application with the most jobs. Settings are applied, the
    /// scanner and the line start.
    pub fn new(setup: Setup) -> Result<Controller, String> {
        let (post, inbox) = Post::new();
        let (set, light) = (setup.settings, setup.light);
        let cameras = Cameras::new(setup.start_camera);
        let st = Station::new(&setup.root, light.clone(), cameras.clone(), setup.results_only, post.clone())?;
        let p = post.clone();
        light.listen(move |e| {
            let e = e.clone();
            p.now(move |c| c.light_event(e));
        });
        let p = post.clone();
        let scan = AutoScanner::new(Arc::new(move |e| p.now(move |c| c.scan_event(e))), setup.scanner);
        let core = Core {
            st, out: vec![], set: set.clone(), post, me: Weak::new(), app_name: String::new(), cycle: None, last_cycle: None, cancelled: None,
            panel: false, errors: BTreeMap::new(), tiles: HashMap::new(), cycle_ms: None, dirty: BTreeSet::new(), steps: HashMap::new(),
            snap: HashMap::new(), bar: Bar { text: "Waiting for a scan".into(), ..Default::default() }, scan, scan_key: None, scan_until: None, held_seen: false, busy_refused: None,
            folder_tried: None, xml_cfg: Dict::new(), xml: Default::default(), line: None, line_text: Default::default(), operator_mode: false,
            telling: Arc::default(), teach_mode: false, camera_noted: None, firewall_asked: false, closing: false, made: None, queue_seen: None, queue: Default::default(),
        };
        let p = core.post.clone();
        core.st.writer.on_failed(move |why| {
            let text = format!("Result picture not saved: {why}");
            p.now(move |c| c.say(text, 15000));
        });
        let p = core.post.clone();
        set.on_fault(move |why| p.now(move |c| c.warn("Settings", why)));
        let c = Controller { s: Shared::new(core, inbox), set, light, cameras };
        let me = Arc::downgrade(&c.s);
        c.s.with(|c| {
            c.me = me;
            c.start();
        });
        Ok(c)
    }
    /// Hears every event from now on, the first listener also what was said
    /// while the station started. Called from any thread, in order.
    pub fn listen(&self, f: impl Fn(Event) + Send + Sync + 'static) {
        self.s.listen(Arc::new(f));
    }
    /// Everything shown, as it is now. Never waits for a command under way.
    pub fn view(&self) -> Arc<View> {
        self.s.view()
    }
    pub fn settings(&self) -> &Arc<Settings> {
        &self.set
    }
    pub fn light(&self) -> &Arc<Light> {
        &self.light
    }
    /// The cameras open now, for Live Camera and Picture settings to share.
    pub fn cameras(&self) -> &Cameras {
        &self.cameras
    }
    /// Advanced mode on or off, kept: jobs and checks are named as it does.
    pub fn set_advanced(&self, on: bool) {
        self.set.set(crate::settings::ADVANCED, on);
        self.status(if on { "Advanced mode - the menu bar, Toolbox and every setting are back" } else {
            "Simple view - More holds the menus; View > Advanced mode brings them back"
        }, 6000);
    }
    /// The status bar's line, from a window.
    pub fn status(&self, text: &str, ms: u32) {
        self.s.with(|c| c.say(text, ms));
    }
    /// The question of `close` about unsaved edits, before anything ends: the
    /// windows ask theirs in between.
    pub fn may_close(&self, said: &Said) -> Asked<bool> {
        self.s.with(|c| Ok(c.closing || c.settle_edits(said, false)?))
    }
    /// Ends the program's work: asks about unsaved edits; false: stay open.
    /// Waits for the last inspection, hands the light back.
    pub fn close(&self, said: &Said) -> Asked<bool> {
        let go = self.s.with(|c| {
            if !c.closing && !c.settle_edits(said, false)? {
                return Ok(false);
            }
            c.clear_drafts();
            c.tell(Event::CloseEditors { pids: None });
            Ok(true)
        })?;
        if go {
            self.end();
        }
        Ok(go)
    }
    /// The same without asking, for a program that ends whatever happens:
    /// drafts of unsaved edits stay, and are offered at the next start.
    pub fn end(&self) {
        let (line, scan) = self.s.with(|c| {
            c.closing = true;
            c.st.stop();
            (c.line.take(), c.scan.clone())
        });
        drop(line);
        scan.stop();
        self.wait(Duration::from_secs(30));
        self.hand_back_light();
        self.s.with(|c| {
            for j in &mut c.st.jobs {
                j.source.stop_camera();
                if let Some(l) = j.log.take() {
                    l.flush(Duration::from_secs(4));
                }
            }
        });
        self.written(Duration::from_secs(10));
        self.set.flush();
    }
    /// The light on its own again, and the settings say so when this returns:
    /// otherwise the next start takes the session for a killed one and puts an
    /// old level back.
    pub fn hand_back_light(&self) {
        self.light.shutdown();
        if std::thread::current().name() == Some("station") {
            return; // from a listener: what it waits for comes after it
        }
        let (done, heard) = std::sync::mpsc::channel();
        self.s.read(|c| c.post.clone()).now(move |_| { let _ = done.send(()); });
        let _ = heard.recv_timeout(Duration::from_secs(5));
    }
}

impl Core {
    fn tell(&mut self, e: Event) {
        self.out.push(Out::Tell(e));
    }
    fn say(&mut self, text: impl Into<String>, ms: u32) {
        self.tell(Event::Status { text: text.into(), ms });
    }
    fn inform(&mut self, title: &str, text: impl Into<String>) {
        self.tell(Event::Message { tone: Tone::Idle, title: title.into(), text: text.into() });
    }
    fn warn(&mut self, title: &str, text: impl Into<String>) {
        self.tell(Event::Message { tone: Tone::Warn, title: title.into(), text: text.into() });
    }
    fn start(&mut self) {
        self.st.writer.configure(&self.set.results());
        self.st.parallel = self.set.yes(crate::settings::PARALLEL, false);
        let bar = self.set.barcode();
        match bar {
            Ok(cfg) => self.apply_barcode(&cfg, false),
            Err(e) => eprintln!("[settings] barcode settings not loaded: {e}"),
        }
        self.xml_cfg = self.set.xml().unwrap_or_else(|e| {
            eprintln!("[settings] XML settings not loaded: {e}");
            xml_report::defaults()
        });
        self.purge_xml();
        let light = self.set.light();
        self.apply_light(&light, false);
        // the largest that can be read, of equals the first
        let mut apps = self.st.applications();
        apps.sort_by_key(|a| std::cmp::Reverse(a.2));
        for a in apps {
            if self.open(&a.0) {
                break;
            }
        }
        self.tick();
        self.six_hours();
    }
    /// A PC left running purges too.
    fn six_hours(&self) {
        self.post.after(Duration::from_secs(6 * 3600), |c| {
            c.purge_xml();
            c.six_hours();
        });
    }
    /// Every 300 ms: a job folder's next picture, and the reader's trigger.
    fn tick(&mut self) {
        if self.closing {
            return;
        }
        self.watch_job_folder();
        self.arm_scanner();
        self.post.after(Duration::from_millis(300), Core::tick);
    }
    /// What the station's last step set off, in order.
    pub fn react(&mut self) {
        while !self.st.signals.is_empty() {
            for s in std::mem::take(&mut self.st.signals) {
                match s {
                    Signal::Result(pid, r) => self.job_result(&pid, r),
                    Signal::NotInspected(pid, why) => self.job_error(&pid, why),
                    Signal::Code(code, results) => self.camera_code_done(code, results),
                    Signal::Finished(no_picture) => self.run_finished(no_picture),
                    Signal::NoPicture => self.to_line(|l| l.no_picture()),
                    Signal::BarcodeNeeded => self.barcode_needed(),
                    Signal::Preview(pid, result) => self.tell(Event::Preview { pid, result }),
                    Signal::Warmed(s) => self.say(format!("Ready - engines started in {s:.1} s"), 5000),
                }
            }
        }
    }
    /// Asked when there are unsaved edits: true to go on. `revert`: thrown
    /// away edits are read back from disk; not needed when the application is
    /// left anyway.
    fn settle_edits(&mut self, said: &Said, revert: bool) -> Asked<bool> {
        if self.dirty.is_empty() {
            return Ok(true);
        }
        match said.get(Q::Unsaved) {
            Some(Answer::Save) => Ok(self.save_all()), // a save that failed goes no further
            Some(Answer::Discard) => {
                if revert {
                    self.discard_changes();
                }
                Ok(true)
            }
            _ => {
                let mut names: Vec<_> = self.dirty.iter().map(|p| self.st.name(p)).collect();
                names.sort();
                Err(Ask::new(Q::Unsaved, AskKind::SaveDiscard, "Unsaved changes", format!("Save the changes to {} first?", names.join(", "))))
            }
        }
    }
    /// An unfinished board, asked about before it is dropped.
    fn settle_board(&self, said: &Said, title: &str, then: &str) -> Asked<()> {
        match self.open_cycle() {
            Some(c) if said.get(Q::DropBoard) != Some(&Answer::Yes) => Err(Ask::new(Q::DropBoard, AskKind::YesNo, title, format!(
                "Board {} is not finished ({} of {} pictures taken). {then}", or_none(&c.code), c.taken(), c.total()))),
            _ => Ok(()),
        }
    }
    fn open_cycle(&self) -> Option<&BoardCycle> {
        self.cycle.as_ref().filter(|c| !c.done())
    }
    /// Advanced mode: checks by their ids, as the recipe has them.
    fn advanced(&self) -> bool {
        self.set.yes(crate::settings::ADVANCED, false)
    }
    /// The checks a result did not pass, as this mode names them.
    fn failed_in(&self, pid: &str, result: &Value) -> Vec<String> {
        let tools = self.st.job(pid).filter(|_| !self.advanced()).map_or(&[][..], |j| crate::recipe::tools_of(&j.spec));
        crate::words::failed_names(result, tools)
    }
    fn locked_out(&mut self) -> bool {
        if self.operator_mode {
            self.say("Operator Mode - editing is locked", 4000);
        }
        self.operator_mode
    }
}
/// Python's `%s` of a code that may not be there.
fn or_none(code: &Option<String>) -> &str {
    code.as_deref().unwrap_or("None")
}
fn pass_word(verdict: &str) -> &'static str {
    if verdict == "PASS" { "ACCEPT" } else { "REJECT" }
}
