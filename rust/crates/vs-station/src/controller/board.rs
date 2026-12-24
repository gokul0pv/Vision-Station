//! Barcodes, boards taken one job at a time, their XML, and the line.
use super::*;
use crate::source::oldest_images;
use vs_core::board_cycle;
use vs_light::State;
use vs_line::{Event as LineEvent, Settings as LineSettings};

/// What became of a code.
#[derive(Clone, Copy, PartialEq)]
enum Scan {
    Off,
    /// a board is open
    Busy,
    /// against the rule
    Refused,
    Taken,
}
const AUTO_KEYS: [&str; 9] = ["mode", "auto_port", "auto_baud", "auto_parity", "auto_read_ms", "auto_gap_ms", "auto_on", "auto_off", "auto_noread"];

impl Controller {
    /// A code typed or scanned by hand. True when it was taken.
    pub fn barcode_scanned(&self, raw: &str) -> bool {
        self.s.with(|c| c.barcode_scanned(raw, false).1)
    }
    /// The Scan button: the reader reads for a few seconds.
    pub fn scan_now(&self) -> bool {
        self.s.with(|c| c.scan_now())
    }
    /// The code under the scanner is taken once more.
    pub fn read_again(&self) -> bool {
        self.s.with(|c| c.read_again())
    }
    /// How the scanner's search goes, for the settings page.
    pub fn scanner_text(&self) -> String {
        self.s.read(|c| c.scan.describe())
    }
    /// Capture: the picture for the job the board is on.
    pub fn capture_next(&self) -> bool {
        self.s.with(|c| c.capture_next())
    }
    /// The last job's picture and result deleted; that job is taken again.
    pub fn undo_last_job(&self) -> bool {
        self.s.with(|c| c.undo_last_job())
    }
    pub fn cancel_board(&self, said: &Said) -> Asked<bool> {
        self.s.with(|c| c.cancel_board(said))
    }
    /// {"enabled", "port", "broadcast", ...} of the open application; empty
    /// when its file cannot be read: nothing to show, and nothing to save.
    pub fn comms_settings(&self) -> Dict {
        self.s.read(|c| c.comms_settings()).unwrap_or_default()
    }
    /// Saved with the application; the server starts again with them.
    pub fn communication(&self, enabled: bool, port: u16, broadcast: bool) -> Result<(), String> {
        self.s.with(|c| {
            let mut v = c.comms_settings()?;
            v.extend([("enabled".into(), json!(enabled)), ("port".into(), json!(port)), ("broadcast".into(), json!(broadcast))]);
            c.write_app("comms", Value::Object(v))?;
            c.start_line();
            Ok(())
        })
    }
}

/// The line's commands, answered from the server's threads.
struct OnLine(Weak<Shared>);
impl OnLine {
    fn read<R: Default>(&self, f: impl FnOnce(&Core) -> R) -> R {
        self.0.upgrade().map_or_else(R::default, |s| s.read(f))
    }
}
impl vs_line::Station for OnLine {
    fn jobs(&self) -> Vec<(String, String)> {
        self.read(|c| c.st.jobs.iter().map(|j| (j.pid.clone(), j.name.clone())).collect())
    }
    /// Waits until the line has heard that the last run ended (that word is on
    /// its way once the station is free): a trigger in between would be closed
    /// by it, without a result. Not BUSY: the run is over, and a PLC may
    /// trigger as soon as it reads DONE.
    fn running(&self) -> bool {
        let end = Instant::now() + Duration::from_secs(2);
        loop {
            let (running, telling) = self.read(|c| (c.st.running, c.telling.load(Ordering::SeqCst) > 0));
            if running || !telling || Instant::now() >= end {
                return running || telling;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    fn run_once(&self, jobs: &[String]) -> bool {
        self.0.upgrade().is_some_and(|s| s.with(|c| c.run(Some(jobs), true, None)))
    }
    fn last(&self, job: &str) -> Option<Value> {
        self.read(|c| c.st.job(job).and_then(|j| j.last.as_ref()).map(|r| (*r.json).clone()))
    }
    fn code(&self, text: &str) -> Option<Result<String, String>> {
        self.0.upgrade()?.with(|c| {
            let g = &mut c.st.barcode;
            g.enabled().then(|| match g.scan(text) {
                Ok((true, code, _)) => Ok(code),
                Ok((_, _, why)) | Err(why) => Err(why),
            })
        })
    }
    fn needs_code(&self) -> bool {
        self.read(|c| c.st.barcode.enabled() && c.st.barcode.pending.is_none())
    }
}

impl Core {
    // -------------------------------------------------------- the bar's words
    pub(super) fn bar_say(&mut self, text: impl Into<String>, tone: Tone) {
        (self.bar.text, self.bar.tone) = (text.into(), tone);
    }
    fn bar_waiting(&mut self, note: &str) {
        self.bar_say(if note.is_empty() { "Waiting for a scan" } else { note }, Tone::Idle);
    }
    fn bar_accepted(&mut self, code: &str, running: bool) {
        self.bar_say(format!("{code}  -  {}", if running { "inspecting" } else { "ready, press Run" }), Tone::Pass);
        self.bar.field = code.into();
    }
    fn bar_refused(&mut self, code: &str, why: &str) {
        self.bar_say(format!("Wrong barcode - {why}"), Tone::Fail);
        self.bar.field = code.into();
    }
    /// `bad`: the part does not carry the scanned code.
    pub(super) fn bar_done(&mut self, code: &str, verdict: &str, bad: bool) {
        let word = if bad { "NG - Barcode not good" } else { pass_word(verdict) };
        self.bar_say(format!("{code}  -  {word}"), if verdict == "PASS" && !bad { Tone::Pass } else { Tone::Fail });
        self.bar.folder.clone_from(&self.st.code_folder);
        self.bar.field = code.into();
    }
    /// A job reads the part's code with the camera: scanning is off.
    pub(super) fn camera_mode(&mut self) {
        let on = self.st.camera_reads_code(None);
        if on == self.bar.camera {
            return;
        }
        self.bar.camera = on;
        if on {
            self.bar.field.clear();
            self.bar_say("The camera reads the code", Tone::Idle);
        } else {
            self.bar_waiting("");
        }
    }

    // -------------------------------------------------------- the scanner
    pub(super) fn apply_barcode(&mut self, cfg: &Dict, save: bool) {
        let cfg = vs_core::py::merged(&barcode::defaults(), Some(cfg));
        if save {
            self.set.save_barcode(&cfg);
        }
        self.st.barcode.configure(Some(&cfg));
        let on = self.st.barcode.enabled();
        if !on || !one_at_a_time(&cfg) {
            (self.cycle, self.last_cycle) = (None, None);
        }
        self.show_cycle();
        self.apply_scanner(on.then_some(&cfg));
        if on && self.open_cycle().is_none() && self.scan.held_code().is_none() {
            self.bar_waiting("");
        }
        self.arm_scanner();
    }
    /// The reader on its COM port, found by itself; started again only when
    /// its own settings change.
    fn apply_scanner(&mut self, cfg: Option<&Dict>) {
        let Some(cfg) = cfg else {
            self.scan_key = None;
            return self.scan.stop();
        };
        let key: Vec<String> = AUTO_KEYS.iter().map(|k| cfg.get(*k).map_or("None".into(), vs_engine::py::str_of)).collect();
        if let Some(r) = self.scan.reader().filter(|_| self.scan_key.as_ref() == Some(&key)) {
            return r.update(cfg);
        }
        self.scan_key = Some(key);
        // the light's port is never tried, whether or not the light is on
        let light = Arc::downgrade(&self.st.light);
        self.scan.start(cfg, Arc::new(move || light.upgrade().map(|l| l.port()).filter(|p| !p.is_empty()).into_iter().collect()));
    }
    /// The station waits for the next board.
    fn scan_ready(&self) -> bool {
        let g = &self.st.barcode;
        g.enabled() && !self.st.running && !self.st.continuous && !self.st.camera_reads_code(None) && self.open_cycle().is_none() && g.pending.is_none()
            && (!barcode::on_button(&g.cfg) || self.scan_until.is_some_and(|t| Instant::now() < t)) && !self.closing
    }
    pub(super) fn arm_scanner(&mut self) {
        if self.scan_until.is_some_and(|t| Instant::now() >= t) {
            self.scan_until = None; // Scan pressed, no valid code within its time
            if self.open_cycle().is_none() {
                self.bar_say("No code read - check the label is under the scanner and press Scan again", Tone::Warn);
                self.say("Scan: no barcode read", 6000);
            }
        }
        self.scan.arm(self.scan_ready());
    }
    pub(super) fn scan_event(&mut self, e: ScanEvent) {
        match e {
            ScanEvent::Code(code) => self.reader_scanned(&code),
            ScanEvent::Held(_) => {
                self.held_seen = true;
                self.arm_scanner();
            }
            ScanEvent::State(s, _) => {
                let say = self.scan.describe();
                if !say.is_empty() {
                    self.say(say.clone(), if s == State::Error { 15000 } else { 8000 });
                }
                self.tell(Event::Scanner(say));
            }
            ScanEvent::Found(f) => {
                // tried first at the next start
                let found = f.json();
                if let Ok(mut cfg) = self.set.barcode() {
                    if cfg.get("auto_found") != Some(&found) {
                        cfg.insert("auto_found".into(), found.clone());
                        self.set.save_barcode(&cfg);
                        self.st.barcode.cfg.insert("auto_found".into(), found);
                        self.tell(Event::Settings("barcode"));
                    }
                }
            }
            ScanEvent::Error(e) => self.say(format!("Scanner: {e}"), 10000),
        }
    }
    /// A code from the scanner's port. A code the station answered is held: not
    /// taken again until the board leaves the reader, another is read, or Read
    /// again.
    fn reader_scanned(&mut self, code: &str) {
        let cfg = self.st.barcode.cfg.clone();
        let auto = barcode::is_auto(&cfg);
        // of a label with two codes the one the rule wants
        let pick = barcode::pick_code(code, &cfg).ok().and_then(|p| p.0);
        if auto {
            if !self.scan_ready() {
                return; // read just as a board started: read again later
            }
            if pick.is_none() {
                // another part, or the label's other code: held, so that the
                // reader neither floods the bar nor beeps on
                self.scan.hold(code, false);
                let rule = barcode::describe(&cfg).unwrap_or_else(|e| e);
                return self.bar_say(format!("Read {code} - not this board's code ({rule}), reading again"), Tone::Warn);
            }
            self.scan.arm(false);
            self.scan_until = None;
        }
        match self.barcode_scanned(pick.as_deref().unwrap_or(code), true).0 {
            Scan::Taken => {
                self.scan.hold(code, true);
                self.held_seen = false;
            }
            Scan::Refused => self.scan.hold(code, false), // not beeped at again
            _ => {}
        }
    }
    fn scan_now(&mut self) -> bool {
        let cfg = &self.st.barcode.cfg;
        if !barcode::on_button(cfg) {
            return false;
        }
        let seconds = int_or(cfg.get("auto_scan_s"), 10).ok().filter(|s| *s != 0).unwrap_or(10).max(2);
        let why = if let Some(c) = self.open_cycle() {
            Some((format!("Board {} is not finished - Scan reads the next board once it is", or_none(&c.code)), 6000))
        } else if self.st.running || self.st.continuous {
            Some(("Still inspecting - press Scan when it is done".into(), 4000))
        } else if matches!(self.scan.state().0, State::Finding | State::Error) {
            let d = self.scan.describe();
            Some((if d.is_empty() { "No scanner".into() } else { d }, 8000))
        } else {
            None
        };
        if let Some((why, ms)) = why {
            self.say(why, ms);
            return false;
        }
        self.scan.release();
        self.held_seen = false;
        self.scan_until = Some(Instant::now() + Duration::from_secs(seconds as u64));
        self.bar_say("Scanning...", Tone::Idle);
        self.arm_scanner();
        true
    }
    fn read_again(&mut self) -> bool {
        if self.open_cycle().is_some() || self.st.running {
            return false;
        }
        let held = self.scan.held_code().filter(|h| !h.is_empty());
        self.scan.release();
        self.held_seen = false;
        let auto = barcode::is_auto(&self.st.barcode.cfg);
        let note = match &held {
            Some(h) if auto => format!("{h} - reading again"),
            _ if auto => "Reading again".into(),
            _ => "Scan the board again".into(),
        };
        self.bar_waiting(&note);
        self.say(format!("Read again: the next read of {} is taken as a new board", held.as_deref().unwrap_or("the code")), 6000);
        self.arm_scanner();
        true
    }
    fn barcode_scanned(&mut self, raw: &str, scanner: bool) -> (Scan, bool) {
        if !self.st.barcode.enabled() {
            return (Scan::Off, false);
        }
        if self.st.camera_reads_code(None) {
            self.say(format!("Barcode {} not used: the camera reads the part's code for this application", barcode::clean(raw)), 8000);
            return (Scan::Off, false);
        }
        if let Some(c) = self.open_cycle() {
            // this board is not finished: its next job waits, not a new board
            let code = barcode::clean(raw);
            if c.code.as_ref() == Some(&code) {
                return (Scan::Busy, false);
            }
            let next = c.current().map_or(String::new(), |j| format!(", {} next", j.name));
            let why = format!("board {} is not finished - {} of {} pictures taken{next}", or_none(&c.code), c.taken(), c.total());
            self.bar_refused(&code, &why);
            if self.busy_refused.as_ref() != Some(&code) {
                self.busy_refused = Some(code.clone()); // once per code: no beeping on and on
                self.tell(Event::Beep);
            }
            self.say(format!("Barcode {code} not taken: {why}"), 8000);
            return (Scan::Busy, false);
        }
        self.busy_refused = None;
        let code = match self.st.barcode.scan(raw) {
            Ok((true, code, _)) => code,
            other => {
                let (code, why) = other.map_or_else(|e| (barcode::clean(raw), e), |o| (o.1, o.2));
                self.bar_refused(&code, &why);
                self.tell(Event::Beep);
                self.say(format!("Wrong barcode {code}: {why}"), 8000);
                return (Scan::Refused, false);
            }
        };
        if !scanner {
            // typed: the scanner's own code is not held against the next board
            self.scan.release();
            self.held_seen = false;
        }
        let busy = self.st.running;
        let cfg = &self.st.barcode.cfg;
        // a fixed reader reads only when a board is wanted: its code starts it
        let auto = cfg.get("auto_run").is_none_or(|v| truthy(Some(v))) || barcode::is_auto(cfg);
        if self.cycles_on() {
            self.st.barcode.take(); // the board's cycle carries its code
            return (Scan::Taken, self.start_board(Some(code), auto));
        }
        self.bar_accepted(&code, auto);
        self.say(format!("Barcode {code} accepted{}", match (auto, busy) {
            (true, false) => " - inspecting",
            (true, true) => " - inspected when this part is done",
            _ => " - press Run",
        }), 6000);
        if auto && !busy {
            self.run_once();
        }
        (Scan::Taken, true)
    }
    pub(super) fn barcode_needed(&mut self) {
        if self.st.continuous {
            self.bar_waiting("Waiting for the next part's barcode");
        } else {
            self.bar_say("Scan the barcode first", Tone::Warn);
            self.say("Scan the part's barcode first - barcode checking is on (Settings > Barcode)", 6000);
        }
    }
    /// The camera read this part's code: its verdict in the bar and its XML,
    /// the same as a scanned board's.
    pub(super) fn camera_code_done(&mut self, code: String, results: Vec<(String, Arc<RunResult>)>) {
        let jobs = self.board_jobs().into_iter().filter(|j| results.iter().any(|r| r.0 == j.pid)).collect::<Vec<_>>();
        if jobs.is_empty() {
            return;
        }
        let mut c = BoardCycle::new(Some(code.clone()), jobs);
        while let Some(pid) = c.begin() {
            let r = results.iter().rev().find(|r| r.0 == pid).map_or(Value::Null, |r| (*r.1.json).clone());
            c.accept(&pid, r, vec![]);
        }
        self.bar_done(&code, c.verdict(), false);
        self.tell(Event::CodeRead { code });
        self.write_xml(&c);
    }

    // -------------------------------------------------------- the board
    fn board_jobs(&self) -> Vec<board_cycle::Job> {
        self.st.jobs.iter().map(|j| board_cycle::Job { pid: j.pid.clone(), name: j.name.clone() }).collect()
    }
    /// A scan starts a board taken one job at a time.
    pub(super) fn cycles_on(&self) -> bool {
        let g = &self.st.barcode;
        g.enabled() && one_at_a_time(&g.cfg) && !self.st.jobs.is_empty() && !self.st.continuous && !self.st.camera_reads_code(None)
    }
    /// Barcodes off, and two or more jobs taken by one camera, which cannot
    /// see the front and the back at once: Run takes one job, the next Run the
    /// next.
    pub(super) fn sides_one_by_one(&self) -> bool {
        let g = &self.st.barcode;
        if g.enabled() || !one_at_a_time(&g.cfg) || self.st.continuous || self.st.camera_reads_code(None) {
            return false;
        }
        let cams: Vec<i64> = self.st.jobs.iter().filter(|j| j.source.uses_camera()).map(|j| j.source.camera_index).collect();
        cams.len() > cams.iter().collect::<BTreeSet<_>>().len()
    }
    /// `capture`: job 1's picture is taken at once. No code: barcodes are off.
    pub(super) fn start_board(&mut self, code: Option<String>, capture: bool) -> bool {
        let c = BoardCycle::new(code.clone(), self.board_jobs());
        let (n, label) = (c.total(), c.label().to_string());
        let first = c.current().map(|j| j.pid.clone());
        self.cycle = Some(c);
        // the last board's verdicts off the tiles
        for pid in self.st.pids() {
            self.tile(&pid, Tone::Idle, "WAITING", format!("Board {label}"));
        }
        let s = if n == 1 { "" } else { "s" };
        if let Some(code) = &code {
            self.bar_accepted(code, capture);
            self.bar_say(format!("{code}  -  {n} job{s} to take"), Tone::Pass);
        }
        self.say(format!("Board {label}: {n} job{s}, one picture each"), 6000);
        self.show_cycle();
        if first.and_then(|p| self.st.job(&p).map(|j| j.source.waiting())).unwrap_or(false) {
            return true; // taken when its picture lands
        }
        if capture && !self.st.running {
            self.capture_next();
        }
        true
    }
    pub(super) fn capture_next(&mut self) -> bool {
        let running = self.st.running;
        let Some(c) = self.cycle.as_mut().filter(|c| !c.done()) else { return false };
        if running || c.busy() {
            self.say("Still inspecting - wait for this job's result", 3000);
            return false;
        }
        let Some(pid) = c.begin() else { return false };
        let code = c.code.clone();
        self.show_cycle();
        // without a code Python passes none: the barcode rule is off then
        let started = self.run(Some(&[pid]), true, code);
        if let Some(c) = self.cycle.as_mut().filter(|_| !started) {
            c.cancel_capture();
        }
        self.show_cycle();
        started
    }
    /// The board waits for a job whose pictures land in a job folder: the
    /// picture landing is the Capture press. One that failed already is not
    /// tried again until another arrives.
    pub(super) fn watch_job_folder(&mut self) {
        let Some(c) = self.open_cycle().filter(|c| !c.busy() && !self.st.running) else { return };
        let Some(cur) = c.current() else { return };
        let Some(j) = self.st.job(&cur.pid).filter(|j| j.source.filled_from_outside()) else { return };
        let Some(file) = oldest_images(&j.source.folder_path()).into_iter().next() else { return };
        let Some(stamp) = crate::source::modified(&file) else { return }; // a camera may reuse one name
        let key = Some((c.code.clone(), cur.pid.clone(), file, stamp.to_bits()));
        if key != self.folder_tried {
            self.folder_tried = key;
            self.capture_next();
        }
    }
    /// True when this result is the board's picture for the job being taken.
    pub(super) fn cycle_result(&mut self, pid: &str, r: &RunResult) -> bool {
        let Some(c) = self.cycle.as_mut().filter(|c| c.busy()) else { return false };
        if r.json.get("barcode").and_then(Value::as_str) != c.code.as_deref() {
            return false;
        }
        let saved = r.json.get("saved_paths").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).map(String::from).collect();
        c.accept(pid, (*r.json).clone(), saved)
    }
    pub(super) fn cycle_advanced(&mut self) {
        let Some(c) = &self.cycle else { return };
        if c.done() {
            self.finish_board();
        } else if let Some(cur) = c.current() {
            let how = match self.st.job(&cur.pid).filter(|j| j.source.filled_from_outside()) {
                Some(j) => format!("{} waiting for its picture in {}", cur.name, j.source.folder),
                None => format!("place it for {} and press Capture", cur.name),
            };
            self.say(format!("Board {}: {} of {} taken - {how}", or_none(&c.code), c.taken(), c.total()), 10000);
        }
        self.show_cycle();
    }
    pub(super) fn show_cycle(&mut self) {
        self.panel = self.cycle.as_ref().or(self.last_cycle.as_ref()).is_some_and(|c| self.st.barcode.enabled() || c.code.is_none());
        self.cancelled = None;
    }
    fn undo_last_job(&mut self) -> bool {
        if self.st.running {
            return false;
        }
        let Some(c) = &mut self.cycle else { return false };
        let Some((pid, result, _)) = c.undo() else { return false };
        let status = format!("Board {} - take this job again", or_none(&c.code));
        if let Some(r) = result {
            self.st.discard(&pid, &r);
        }
        self.tile(&pid, Tone::Idle, "UNDONE", status);
        let name = self.st.name(&pid);
        self.say(format!("{name} taken back - its picture and result are deleted. Place the board for {name} and press Capture"), 10000);
        self.show_cycle();
        true
    }
    fn cancel_board(&mut self, said: &Said) -> Asked<bool> {
        let Some(c) = self.open_cycle().filter(|c| !c.busy()) else { return Ok(false) };
        if said.get(Q::Sure) != Some(&Answer::Yes) {
            return Err(Ask::new(Q::Sure, AskKind::YesNo, "Cancel board", format!(
                "Stop board {} now?\n\n{} of {} pictures were taken; they are kept, but no XML is written for this board and the next barcode can be \
                 scanned.", or_none(&c.code), c.taken(), c.total())));
        }
        let (code, label) = (c.code.clone(), c.label().to_string());
        (self.cycle, self.last_cycle) = (None, None);
        (self.cancelled, self.panel) = (Some(label), true);
        let Some(code) = code else { return Ok(true) };
        // its code stays held: a board left under the reader does not start
        // again by itself
        self.bar_waiting(&format!("Board {code} cancelled - take it away for the next board, or Read again to start it again"));
        self.held_seen = self.scan.held_code().is_some();
        self.arm_scanner();
        Ok(true)
    }
    fn finish_board(&mut self) {
        let Some(c) = self.cycle.take() else { return };
        let verdict = c.verdict();
        let word = pass_word(verdict);
        match c.code.clone() {
            // no serial for an XML, nothing to scan next
            None => self.say(format!("Board {word} - press Run for the next board"), 10000),
            Some(code) => {
                let bad = c.jobs.iter().any(|j| c.result(&j.pid).is_some_and(|r| truthy(r.get("barcode_ng"))));
                self.bar_done(&code, verdict, bad);
                self.say(format!("Board {code} {word} - scan the next board"), 10000);
                self.write_xml(&c);
            }
        }
        self.last_cycle = Some(c);
    }

    // -------------------------------------------------------- XML
    pub(super) fn apply_xml(&mut self, cfg: &Dict) -> Dict {
        if let Err(e) = self.set.save_xml(cfg) {
            eprintln!("[settings] XML settings not saved: {e}");
        }
        if let Ok(kept) = self.set.xml() {
            self.xml_cfg = kept;
        }
        self.purge_xml();
        self.xml_cfg.clone()
    }
    /// Files older than the archive's keep time deleted: on start, after every
    /// board, and every six hours.
    pub(super) fn purge_xml(&self) {
        let folder = str_or_empty(self.xml_cfg.get("archive_folder"));
        match xml_report::purge(Path::new(&folder), self.xml_cfg.get("keep_days"), now()) {
            Ok(0) => {}
            Ok(n) => eprintln!("[xml] {n} archived file(s) older than {} days deleted", self.xml_cfg.get("keep_days").unwrap_or(&Value::Null)),
            Err(e) => eprintln!("[xml] archive not cleaned: {e}"),
        }
    }
    fn write_xml(&mut self, c: &BoardCycle) {
        let code = c.code.clone().unwrap_or_default();
        self.xml = crate::view::Xml { code: code.clone(), state: "off", ..Default::default() };
        if !truthy(self.xml_cfg.get("enabled")) {
            return;
        }
        let verdict = c.verdict();
        let jobs: Vec<_> = c.summary().iter().map(|j| xml_report::JobLine { name: text(j, "name").into(), verdict: text(j, "verdict").into() }).collect();
        let b = xml_report::Board { serial: &code, result: verdict, jobs: &jobs, application: &self.app_name, when: now() };
        let (paths, errors) = xml_report::write(&self.xml_cfg, &b);
        let error = errors.join("; ");
        if !errors.is_empty() {
            // both: a broken layout, written in the built-in one
            self.say(format!("XML {}: {error}", if paths.is_empty() { "not written" } else { "written, but" }), 15000);
            eprintln!("[xml] {error}");
        } else if !paths.is_empty() {
            self.say(format!("Board {code} {} - XML written", pass_word(verdict)), 8000);
        }
        self.purge_xml();
        self.xml = crate::view::Xml { code, state: if paths.is_empty() { "failed" } else { "written" }, paths, error };
    }

    // -------------------------------------------------------- the line
    /// The application's own settings: job.json of a job, else its recipe.
    pub(super) fn app_spec(&self) -> Result<Dict, String> {
        if !self.st.is_job_app() {
            return Ok(self.st.jobs.first().map(|j| (*j.spec).clone()).unwrap_or_default());
        }
        crate::station::read_app(&self.st.app_file().ok_or("no application is open")?)
    }
    /// One key of it, written at once.
    pub(super) fn write_app(&mut self, key: &str, v: Value) -> Result<(), String> {
        if self.st.is_job_app() {
            let (mut spec, path) = (self.app_spec()?, self.st.app_file().ok_or("no application is open")?);
            spec.insert(key.into(), v);
            return vs_store::atomic::write_json(&path, &Value::Object(spec), Some(2)).map_err(|e| crate::source::os_error(&e, &path));
        }
        let j = self.st.jobs.first_mut().ok_or("no application is open")?;
        Arc::make_mut(&mut j.spec).insert(key.into(), v);
        let pid = j.pid.clone();
        // as Python: a single model's recipe is saved whole, edits included
        self.write_job(&pid)
    }
    fn comms_settings(&self) -> Result<Dict, String> {
        self.app_spec().map(|s| comms_of(&s))
    }
    pub(super) fn start_line(&mut self) {
        self.line_text = Default::default();
        let Some(old) = self.line.take() else { return self.open_line() };
        // it may hold the port and waits for its clients, who may be asking
        // the station: ended with the lock let go, and only then the new one
        let post = self.post.clone();
        self.out.push(Out::Do(Box::new(move || {
            drop(old);
            post.now(Core::open_line);
        })));
    }
    /// With the settings as they are by now.
    fn open_line(&mut self) {
        let c = if self.st.app.is_some() && !self.closing { self.comms_settings() } else { Ok(Dict::new()) };
        let c = match c {
            Ok(c) => c,
            Err(why) => {
                self.line_text = ("Line off: job.json could not be read".into(), Tone::Fail);
                return self.say(format!("Communication is off, its settings could not be read: {why}"), 15000);
            }
        };
        if self.line.is_some() || !truthy(c.get("enabled")) {
            return;
        }
        let n = |k: &str, d: i64| int_or(c.get(k), d).unwrap_or(d);
        let set = LineSettings {
            port: n("port", 3000).clamp(0, 65535) as u16, broadcast: truthy(c.get("broadcast")), host: str_or_empty(c.get("host")),
            max_clients: n("max_clients", 8).max(1) as usize, idle_s: crate::recipe::num(c.get("idle_s")),
        };
        let (post, me, port) = (self.post.clone(), self.me.clone(), set.port);
        match LineServer::start(set, Arc::new(OnLine(me)), move |e| post.now(move |c| c.line_event(e))) {
            Ok(l) => {
                self.line_text = (format!("TCP {} - waiting for the line", l.port), Tone::Idle);
                self.line = Some(Arc::new(l));
            }
            Err(e) => self.line_text = (format!("TCP {port}: {e}"), Tone::Fail),
        }
    }
    fn line_event(&mut self, e: LineEvent) {
        match e {
            LineEvent::Clients(n) => {
                if let Some(l) = &self.line {
                    let who = if n > 0 { format!("{n} connected") } else { "waiting for the line".into() };
                    self.line_text = (format!("TCP {} - {who}", l.port), if n > 0 { Tone::Pass } else { Tone::Idle });
                }
            }
            LineEvent::Code(code) => self.bar_accepted(&code, false),
            LineEvent::Command(_) => {}
        }
    }
}
fn comms_of(app: &Dict) -> Dict {
    let mut d = Dict::from_iter([("enabled".to_string(), json!(false)), ("port".to_string(), json!(3000)), ("broadcast".to_string(), json!(false))]);
    d.extend(app.get("comms").and_then(Value::as_object).cloned().unwrap_or_default());
    d
}
fn one_at_a_time(cfg: &Dict) -> bool {
    cfg.get("one_job_at_a_time").is_none_or(|v| truthy(Some(v)))
}
