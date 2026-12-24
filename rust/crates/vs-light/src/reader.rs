//! The barcode scanner on its RS-232 (COM) port. Port of
//! `hardware/auto_scanner.py`.
//!
//! Manual: every code the scanner sends is given. Auto: a fixed reader (made
//! for the Keyence SR-1000) that the station triggers while it waits for a
//! board (armed):
//!
//! ```text
//! LON -> a code within the read time  -> given
//!     -> nothing -> LOFF -> ERROR     -> no board: try again
//!                        -> nothing   -> the reader is gone: find it
//! ```
//!
//! One code, one board: a code the station took (`hold`) is not given again
//! until the reader sees no code, another code is held, or `release`. A code it
//! did not take is read again, never lost.
//!
//! Found by itself: the remembered port first, then every port but the
//! light's, at the usual speeds.
use crate::clock::{Clock, Flag, RealClock};
use crate::port::{list_ports, real_opener, Opener, Port, PortSettings};
use crate::{guarded, lock};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use vs_core::py::{int_or, str_or_empty, strip, Dict};

pub const BAUDS: [i64; 5] = [9600, 115200, 38400, 57600, 19200];
pub const PARITIES: [&str; 3] = ["E", "N", "O"];
pub fn parity_name(p: &str) -> &str {
    match p {
        "E" => "even",
        "N" => "none",
        "O" => "odd",
        other => other,
    }
}
/// LOFF to ERROR takes about 20 ms.
const REPLY_S: f64 = 0.6;
/// LOFF unanswered this often: the reader is gone.
const MISSES: u32 = 3;
const RETRY_FIND_S: f64 = 5.0;
/// A held code under the reader: triggered this slowly.
const HELD_GAP_S: f64 = 1.0;
/// A Keyence SR can be set to trigger itself: input at power-on (006), input
/// normally closed (010), continuous reading (200). It then reads all day and
/// LOFF cannot stop it. Put back to: by LON only, one code per trigger.
const COMMAND_ONLY: [(&str, &str); 3] = [("006", "0"), ("010", "0"), ("200", "0")];

/// A line a reader would send: printable ASCII, nothing else.
pub fn printable(line: &str) -> bool {
    !line.is_empty() && line.chars().all(|c| (' '..='~').contains(&c))
}
/// Bytes in, whole lines out: CR or LF ends one.
#[derive(Default)]
pub struct Lines {
    buf: Vec<u8>,
}
impl Lines {
    pub fn feed(&mut self, data: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(data);
        let mut out = vec![];
        while let Some(cut) = self.buf.iter().position(|b| matches!(b, b'\r' | b'\n')) {
            let raw: String = self.buf[..cut].iter().map(|b| *b as char).collect();
            self.buf.drain(..=cut);
            let s = strip(&raw);
            if !s.is_empty() {
                out.push(s.into());
            }
        }
        out
    }
}

/// The codes the station holds: the board's own and any other read on it. Read
/// in turn, two codes of one label would otherwise end each other's hold and
/// start the same board again.
#[derive(Default)]
pub struct SameBoard(Mutex<Held>);
#[derive(Default)]
struct Held {
    last: Option<String>,
    others: BTreeSet<String>,
    told: bool,
}
impl SameBoard {
    /// `board`: the station took this code for a board, and those held before
    /// are of the one before; else it is held beside it.
    pub fn hold(&self, code: &str, board: bool) {
        let mut h = lock(&self.0);
        if code.is_empty() {
        } else if board {
            *h = Held { last: Some(code.into()), ..Default::default() };
        } else if h.last.as_deref() != Some(code) {
            h.others.insert(code.into());
        }
    }
    /// Whether to give this code to the station.
    pub fn is_new(&self, code: &str) -> bool {
        let h = lock(&self.0);
        h.last.as_deref() != Some(code) && !h.others.contains(code)
    }
    /// True the first time a held code is seen again.
    pub fn first_repeat(&self) -> bool {
        !std::mem::replace(&mut lock(&self.0).told, true)
    }
    /// The board was taken away, or is to be read again.
    pub fn release(&self) {
        *lock(&self.0) = Held::default();
    }
    pub fn last(&self) -> Option<String> {
        lock(&self.0).last.clone()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    /// stopped
    Idle,
    Finding,
    Ok,
    Error,
}
impl State {
    /// Python's word for it
    pub fn name(self) -> &'static str {
        match self {
            State::Idle => "idle",
            State::Finding => "finding",
            State::Ok => "ok",
            State::Error => "error",
        }
    }
}
/// Where the reader answers; kept in the settings as `auto_found`.
#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    pub port: String,
    pub baud: i64,
    pub parity: String,
}
impl Found {
    pub fn json(&self) -> Value {
        json!([self.port, self.baud, self.parity])
    }
    fn words(&self) -> String {
        format!("{} {} {}", self.port, self.baud, parity_name(&self.parity))
    }
}
#[derive(Debug, Clone, PartialEq)]
pub enum ScanEvent {
    /// a code for the station
    Code(String),
    /// a code it already took, still under the reader: said once
    Held(String),
    State(State, String),
    /// connected here: to be remembered (from `AutoScanner`)
    Found(Found),
    /// the port would not open (from `SerialScanner`)
    Error(String),
}
pub type OnScan = Arc<dyn Fn(ScanEvent) + Send + Sync>;
pub type Names = Arc<dyn Fn() -> Vec<String> + Send + Sync>;

/// What a scanner needs from outside.
#[derive(Clone)]
pub struct Outside {
    pub opener: Opener,
    pub ports: Names,
    pub clock: Arc<dyn Clock>,
}
impl Default for Outside {
    fn default() -> Self {
        Outside { opener: real_opener(), ports: Arc::new(|| list_ports().into_iter().map(|p| p.0).collect()), clock: Arc::new(RealClock) }
    }
}

struct Shared {
    cfg: Mutex<Dict>,
    tell: OnScan,
    /// ports never to be tried, the light's above all: asked at every search,
    /// as LON sent into a light controller leaves it silent and the light on
    skip: Names,
    out: Outside,
    armed: Flag,
    stop: Flag,
    done: Flag,
    same: SameBoard,
    found: Mutex<Option<Found>>,
    open: AtomicBool,
    state: Mutex<Option<(State, String)>>,
}
/// The trigger loop on a thread of its own, which the callback is called from.
pub struct AutoReader {
    sh: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
}
impl AutoReader {
    pub fn new(cfg: &Dict, tell: OnScan, skip: Names, out: Outside) -> AutoReader {
        let sh = Shared {
            cfg: Mutex::new(cfg.clone()), tell, skip, out, armed: Flag::default(), stop: Flag::default(), done: Flag::default(), same: SameBoard::default(),
            found: Mutex::new(None), open: AtomicBool::new(false), state: Mutex::new(None),
        };
        AutoReader { sh: Arc::new(sh), thread: Mutex::new(None) }
    }
    pub fn start(&self) {
        let mut t = lock(&self.thread);
        if t.is_some() {
            return;
        }
        self.sh.stop.clear();
        self.sh.done.clear();
        let sh = self.sh.clone();
        match std::thread::Builder::new().name("auto-scanner".into()).spawn(move || {
            guarded(|| Loop::new(sh.clone()).run());
            sh.done.set();
        }) {
            Ok(h) => *t = Some(h),
            Err(e) => eprintln!("[scanner] not started: {e}"),
        }
    }
    /// The loop on this thread, until it is stopped (tests).
    pub fn run_here(&self) {
        Loop::new(self.sh.clone()).run();
    }
    /// Nothing is told after this. Waits for the thread, 3 s at most.
    pub fn stop(&self) {
        self.sh.stop.set();
        self.sh.armed.set(); // wakes the loop
        let t = lock(&self.thread).take();
        if let Some(t) = t.filter(|t| t.thread().id() != std::thread::current().id()) {
            if RealClock.wait(&self.sh.done, 3.0) {
                let _ = t.join();
            }
        }
    }
    /// The station waits for a board, or is busy with one.
    pub fn arm(&self, on: bool) {
        if on { self.sh.armed.set() } else { self.sh.armed.clear() }
    }
    pub fn armed(&self) -> bool {
        self.sh.armed.is_set()
    }
    /// The station took this code (`board`), or answered it as one that is not
    /// the board's: not given again until no code is read, the next board or
    /// `release`.
    pub fn hold(&self, code: &str, board: bool) {
        self.sh.same.hold(code, board);
    }
    /// Read again: the held code is given once more.
    pub fn release(&self) {
        self.sh.same.release();
    }
    pub fn held(&self) -> Option<String> {
        self.sh.same.last()
    }
    pub fn found(&self) -> Option<Found> {
        lock(&self.sh.found).clone()
    }
    /// The port in use, None while not connected.
    pub fn port(&self) -> Option<String> {
        self.found().filter(|_| self.sh.open.load(Ordering::Acquire)).map(|f| f.port)
    }
    /// Other settings while it runs (Python's `reader.cfg.update`).
    pub fn update(&self, cfg: &Dict) {
        let mut c = lock(&self.sh.cfg);
        for (k, v) in cfg {
            c.insert(k.clone(), v.clone());
        }
    }
    /// What would be tried, in order.
    pub fn candidates(&self) -> Vec<Found> {
        self.sh.candidates()
    }
}
impl Drop for AutoReader {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Shared {
    fn text(&self, key: &str) -> String {
        str_or_empty(lock(&self.cfg).get(key))
    }
    fn number(&self, key: &str, default: i64) -> i64 {
        int_or(lock(&self.cfg).get(key), default).unwrap_or(default)
    }
    fn command(&self, key: &str, default: &str) -> Vec<u8> {
        let t = self.text(key);
        let t = if t.is_empty() { default } else { &t };
        t.chars().map(|c| if c.is_ascii() { c as u8 } else { b'?' }).chain([b'\r']).collect()
    }
    fn on_cmd(&self) -> Vec<u8> {
        self.command("auto_on", "LON")
    }
    fn off_cmd(&self) -> Vec<u8> {
        self.command("auto_off", "LOFF")
    }
    fn no_read(&self) -> String {
        let t = self.text("auto_noread");
        strip(if t.is_empty() { "ERROR" } else { &t }).to_uppercase()
    }
    fn auto(&self) -> bool {
        lock(&self.cfg).get("mode").is_some_and(|m| m == "auto")
    }
    fn seconds(&self, key: &str, default: i64, least: f64) -> f64 {
        (self.number(key, default) as f64 / 1000.0).max(least)
    }
    /// The port, speed and parity set by hand: "", 0 and "" where left open.
    fn chosen(&self) -> (String, i64, String) {
        (strip(&self.text("auto_port")).into(), self.number("auto_baud", 0), self.text("auto_parity"))
    }
    /// Where it was found last.
    fn known(&self) -> Option<Found> {
        let c = lock(&self.cfg);
        let k = c.get("auto_found")?.as_array().filter(|k| k.len() == 3)?;
        Some(Found { port: str_or_empty(k.first()), baud: int_or(k.get(1), 0).ok()?, parity: str_or_empty(k.get(2)) })
    }
    fn candidates(&self) -> Vec<Found> {
        let (want, baud, parity) = self.chosen();
        let known = self.known();
        let skip: Vec<String> = (self.skip)().into_iter().filter(|p| !p.is_empty()).map(|p| p.to_uppercase()).collect();
        let free = |p: &str| !skip.contains(&p.to_uppercase());
        let ports = if want.is_empty() { (self.out.ports)().into_iter().filter(|p| free(p)).collect() } else { vec![want.clone()] };
        let mut bauds = if baud != 0 { vec![baud] } else { BAUDS.to_vec() };
        let mut parities = if parity.is_empty() { PARITIES.map(String::from).to_vec() } else { vec![parity.clone()] };
        if let Some(k) = known.as_ref().filter(|_| baud == 0 && parity.is_empty()) {
            // the remembered speed first: a reader moved to another port is
            // found on every port before each is tried at every speed
            bauds.retain(|b| *b != k.baud);
            bauds.insert(0, k.baud);
            parities.retain(|p| *p != k.parity);
            parities.insert(0, k.parity.clone());
        }
        let mut out: Vec<Found> = known.into_iter().filter(|k| free(&k.port) && (want.is_empty() || k.port.to_uppercase() == want.to_uppercase())).collect();
        let first = out.first().cloned();
        for b in &bauds {
            for q in &parities {
                for p in &ports {
                    let f = Found { port: p.clone(), baud: *b, parity: q.clone() };
                    if first.as_ref() != Some(&f) {
                        out.push(f);
                    }
                }
            }
        }
        out
    }
    /// The port the reader was last found on, when this PC does not have it now
    /// (its USB adapter unplugged).
    fn missing_port(&self) -> Option<String> {
        let want = Some(self.chosen().0).filter(|w| !w.is_empty()).or_else(|| self.known().map(|k| k.port)).filter(|w| !w.is_empty())?;
        let here: Vec<String> = (self.out.ports)().iter().map(|p| p.to_uppercase()).collect();
        (!here.is_empty() && !here.contains(&want.to_uppercase())).then_some(want)
    }
    fn say(&self, state: State, text: &str) {
        if self.stop.is_set() {
            return;
        }
        let now = Some((state, text.to_string()));
        if std::mem::replace(&mut *lock(&self.state), now.clone()) != now {
            self.tell(ScanEvent::State(state, text.into()));
        }
    }
    fn tell(&self, e: ScanEvent) {
        guarded(|| (self.tell)(e));
    }
    /// A code read: given unless it is held.
    fn give(&self, code: &str) -> bool {
        if self.stop.is_set() {
            return false;
        }
        if !self.same.is_new(code) {
            if self.same.first_repeat() {
                self.tell(ScanEvent::Held(code.into()));
            }
            return false;
        }
        self.tell(ScanEvent::Code(code.into()));
        true
    }
}

type Got<T> = std::io::Result<T>;
/// One trigger's outcome.
enum Read {
    Code(String),
    /// the reader answered: it sees no code
    Nothing,
    /// no answer at all
    Silent,
}
/// What the reader's thread has to itself.
struct Loop {
    sh: Arc<Shared>,
    s: Option<Box<dyn Port>>,
    lines: Lines,
    ok_text: String,
}
impl Loop {
    fn new(sh: Arc<Shared>) -> Loop {
        Loop { sh, s: None, lines: Lines::default(), ok_text: String::new() }
    }
    fn now(&self) -> f64 {
        self.sh.out.clock.now()
    }
    fn stopped(&self) -> bool {
        self.sh.stop.is_set()
    }
    fn keep(&mut self, s: Box<dyn Port>) {
        self.s = Some(s);
        self.sh.open.store(true, Ordering::Release);
    }
    fn ok(&mut self, f: Found) {
        self.ok_text = f.words();
        self.sh.say(State::Ok, &self.ok_text);
    }
    fn close(&mut self) {
        self.sh.open.store(false, Ordering::Release);
        if let Some(mut s) = self.s.take() {
            if self.sh.auto() {
                let _ = s.write(&self.sh.off_cmd()); // never left reading
            }
        }
    }
    fn open(&self, f: &Found) -> Result<Box<dyn Port>, String> {
        (self.sh.out.opener)(&PortSettings { name: f.port.clone(), baud: f.baud, parity: f.parity.clone(), read_s: 0.05, write_s: 1.0 })
    }
    /// Lines read within so long; returns at the first.
    fn ask(&mut self, s: &mut dyn Port, wait_s: f64) -> Got<Vec<String>> {
        let end = self.now() + wait_s;
        while self.now() < end && !self.stopped() {
            let got = self.lines.feed(&s.read(256)?);
            if !got.is_empty() {
                return Ok(got);
            }
        }
        Ok(vec![])
    }
    /// Whether a reader answers here: LON, a moment, LOFF gives a code or
    /// ERROR. The port is kept open when one does.
    fn probe(&mut self, f: &Found) -> bool {
        let Ok(mut s) = self.open(f) else { return false };
        let mut answers = || -> Got<bool> {
            s.reset_input()?;
            self.lines = Lines::default();
            s.write(&self.sh.on_cmd())?;
            self.sh.out.clock.sleep(0.15);
            s.write(&self.sh.off_cmd())?;
            Ok(self.ask(&mut *s, REPLY_S)?.iter().any(|x| printable(x)))
        };
        let yes = answers().unwrap_or(false);
        if yes {
            self.keep(s);
            *lock(&self.sh.found) = Some(f.clone());
        }
        yes
    }
    /// Manual with port, speed and parity all chosen: opened as it is, as a
    /// hand scanner need not answer. Otherwise found.
    fn connect(&mut self) -> bool {
        let (port, baud, parity) = self.sh.chosen();
        if self.sh.auto() || port.is_empty() || baud == 0 || parity.is_empty() {
            return self.find();
        }
        let f = Found { port, baud, parity };
        match self.open(&f) {
            Err(e) => {
                self.sh.say(State::Error, &format!("{} would not open: {}", f.port, e.lines().next().unwrap_or("")));
                false
            }
            Ok(s) => {
                self.keep(s);
                self.lines = Lines::default();
                *lock(&self.sh.found) = Some(f.clone());
                self.ok(f);
                true
            }
        }
    }
    fn find(&mut self) -> bool {
        let gone = self.sh.missing_port().map_or(String::new(), |p| format!(" - {p} is not on this PC (USB adapter unplugged?)"));
        self.sh.say(State::Finding, &format!("looking for the reader{gone}"));
        for f in self.sh.candidates() {
            if self.stopped() {
                return false;
            }
            if self.probe(&f) {
                self.command_only();
                self.ok(f);
                return true;
            }
        }
        let on = self.sh.text("auto_port");
        self.sh.say(State::Error, &format!("no reader answers{}", if on.is_empty() { on } else { format!(" on {on}") }));
        false
    }

    /// A command's own answer ("OK,<cmd>,..." or "ER,<cmd>,..."), codes read
    /// meanwhile dropped; "" when there is none.
    fn cmd(&mut self, s: &mut dyn Port, text: &str, wait_s: f64) -> Got<String> {
        s.reset_input()?;
        self.lines = Lines::default();
        s.write(format!("{text}\r").as_bytes())?;
        let end = self.now() + wait_s;
        let name = text.split(',').next().unwrap_or("").to_uppercase();
        while self.now() < end && !self.stopped() {
            for x in self.lines.feed(&s.read(256)?) {
                let up = x.to_uppercase();
                if (up.starts_with("OK,") || up.starts_with("ER,")) && up.contains(&name) || up == "OK" && name == "RESET" {
                    return Ok(x);
                }
            }
        }
        Ok(String::new())
    }
    /// The reader triggered by the station only; put right in the reader, and
    /// saved there, when it was set otherwise.
    fn command_only(&mut self) {
        if !self.sh.auto() {
            return;
        }
        let Some(mut s) = self.s.take() else { return };
        if let Err(e) = self.set_command_only(&mut *s) {
            eprintln!("[scanner] reader settings not checked: {e}");
        }
        self.s = Some(s);
    }
    fn set_command_only(&mut self, s: &mut dyn Port) -> Got<()> {
        let mut changed = vec![];
        for (num, want) in COMMAND_ONLY {
            let got = self.cmd(s, &format!("RP,{num}"), 0.4)?;
            if !got.to_uppercase().starts_with("OK,RP,") {
                return Ok(()); // not a reader that answers RP
            }
            let value = strip(got.rsplit(',').next().unwrap_or("")).trim_start_matches('0');
            if value != want.trim_start_matches('0') && self.cmd(s, &format!("WP,{num},{want}"), 0.4)?.to_uppercase().starts_with("OK") {
                changed.push(num);
            }
        }
        if !changed.is_empty() {
            self.cmd(s, "SAVE", 3.0)?;
            self.cmd(s, "RESET", 0.5)?; // applies them; a busy reader waits
            self.sh.out.clock.wait(&self.sh.stop, 6.0);
            s.reset_input()?;
            self.lines = Lines::default();
            eprintln!("[scanner] reader set to trigger on command only (changed {})", changed.join(", "));
        }
        Ok(())
    }

    fn run(&mut self) {
        let sh = self.sh.clone();
        let mut misses = 0;
        while !self.stopped() {
            if self.s.is_none() {
                if !self.connect() {
                    sh.out.clock.wait(&sh.stop, RETRY_FIND_S);
                    continue;
                }
                misses = 0;
            }
            if !sh.auto() {
                self.listen_once();
                continue;
            }
            if !sh.out.clock.wait(&sh.armed, 0.2) {
                continue;
            }
            if self.stopped() {
                break;
            }
            let read = self.read_once().unwrap_or_else(|e| {
                sh.say(State::Error, &format!("the reader stopped answering: {e}"));
                Read::Silent
            });
            let mut gap = sh.seconds("auto_gap_ms", 300, 0.05);
            if let Read::Silent = read {
                misses += 1;
                if misses >= MISSES {
                    self.close();
                    sh.say(State::Error, "the reader stopped answering - finding it again");
                    continue;
                }
            } else {
                misses = 0;
                let ok = lock(&sh.state).as_ref().is_some_and(|s| s.0 == State::Ok);
                if !ok && !self.ok_text.is_empty() {
                    sh.say(State::Ok, &self.ok_text); // answering again
                }
                match read {
                    Read::Code(c) if sh.armed.is_set() && !sh.give(&c) => gap = gap.max(HELD_GAP_S), // still there
                    Read::Nothing => sh.same.release(),                                              // the board taken away
                    _ => {}
                }
            }
            sh.out.clock.wait(&sh.stop, gap);
        }
        self.close();
    }
    /// Manual: whatever the scanner sends. A port that fails (cable out) is
    /// found again.
    fn listen_once(&mut self) {
        let Some(s) = &mut self.s else { return };
        match s.read(256) {
            Err(e) => {
                self.close();
                self.sh.say(State::Error, &format!("the scanner's port failed ({e}) - finding it again"));
            }
            Ok(data) => {
                for x in self.lines.feed(&data) {
                    let up = x.to_uppercase();
                    if printable(&x) && strip(&up) != self.sh.no_read() && !up.starts_with("OK,") && !up.starts_with("ER,") {
                        self.sh.give(&x);
                    }
                }
            }
        }
    }
    /// One trigger. The reader is always stopped (LOFF) before this returns: one
    /// set to read continuously would go on sending its code, cut in half when
    /// the next trigger clears the line.
    fn read_once(&mut self) -> Got<Read> {
        let Some(mut s) = self.s.take() else { return Ok(Read::Silent) };
        let r = self.trigger(&mut *s);
        self.s = Some(s);
        r
    }
    fn trigger(&mut self, s: &mut dyn Port) -> Got<Read> {
        s.reset_input()?;
        self.lines = Lines::default();
        s.write(&self.sh.on_cmd())?;
        let first = self.ask(s, self.sh.seconds("auto_read_ms", 1000, 0.2));
        let _ = s.write(&self.sh.off_cmd());
        let first = self.outcome(&first?);
        if let Read::Code(_) = first {
            self.drain(s)?;
            return Ok(first);
        }
        let second = self.ask(s, REPLY_S)?;
        Ok(match self.outcome(&second) {
            Read::Silent => first,
            Read::Code(c) => {
                self.drain(s)?; // read just as LOFF went
                Read::Code(c)
            }
            Read::Nothing => Read::Nothing,
        })
    }
    /// What the stopped reader still sends is dropped, until the line is quiet.
    fn drain(&mut self, s: &mut dyn Port) -> Got<()> {
        let end = self.now() + 0.5;
        let mut last = self.now();
        while self.now() < end {
            if !s.read(256)?.is_empty() {
                last = self.now();
            } else if self.now() - last >= 0.08 {
                break;
            }
        }
        self.lines = Lines::default();
        Ok(())
    }
    fn outcome(&self, lines: &[String]) -> Read {
        if lines.is_empty() {
            return Read::Silent;
        }
        let none = self.sh.no_read();
        let code = lines.iter().find(|x| {
            let up = x.to_uppercase();
            printable(x) && up != none && !up.starts_with("OK,") && !up.starts_with("ER,")
        });
        code.map_or(Read::Nothing, |c| Read::Code(c.clone()))
    }
}
