//! The scanners as the window has them. Port of `SerialScanner` and
//! `AutoScanner` in `ui/barcode_panel.py`; callbacks take the place of signals.
use crate::clock::Flag;
use crate::port::{Port, PortSettings};
use crate::reader::{AutoReader, Found, Names, OnScan, Outside, ScanEvent, State};
use crate::{guarded, lock};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use vs_core::barcode;
use vs_core::py::Dict;

/// A scanner that ends its codes with nothing: this long after the last byte
/// what came is a code.
const IDLE_S: f64 = 0.15;

/// What a hand scanner sent, cut into codes.
#[derive(Default)]
pub struct Typed {
    buf: Vec<u8>,
}
impl Typed {
    pub fn feed(&mut self, data: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(data);
        let mut out = vec![];
        while let Some(cut) = self.buf.iter().position(|b| matches!(b, b'\r' | b'\n')) {
            let line: Vec<u8> = self.buf.drain(..=cut).take(cut).collect();
            out.extend(code(&line));
        }
        out
    }
    /// Nothing came for a while.
    pub fn idle(&mut self) -> Option<String> {
        code(&std::mem::take(&mut self.buf))
    }
}
fn code(raw: &[u8]) -> Option<String> {
    Some(barcode::clean(&raw.iter().map(|b| *b as char).collect::<String>())).filter(|c| !c.is_empty())
}

/// A barcode scanner on a serial port: each line it sends is a code.
pub struct SerialScanner {
    tell: OnScan,
    out: Outside,
    on: Mutex<Option<Listening>>,
}
struct Listening {
    port: String,
    stop: Arc<Flag>,
    thread: JoinHandle<()>,
}
impl SerialScanner {
    /// Tells `ScanEvent::Code` and `ScanEvent::Error`.
    pub fn new(tell: OnScan, out: Outside) -> Self {
        SerialScanner { tell, out, on: Mutex::new(None) }
    }
    /// The port in use.
    pub fn port(&self) -> Option<String> {
        lock(&self.on).as_ref().map(|l| l.port.clone())
    }
    pub fn open(&self, name: &str, baud: i64, parity: &str) -> bool {
        self.close();
        let parity = if matches!(parity, "E" | "O") { parity } else { "N" };
        let how = PortSettings { name: name.into(), baud, parity: parity.into(), read_s: 0.05, write_s: 1.0 };
        let stop = Arc::new(Flag::default());
        let started = (self.out.opener)(&how).and_then(|s| {
            let (tell, clock, stop) = (self.tell.clone(), self.out.clock.clone(), stop.clone());
            std::thread::Builder::new().name("scanner".into()).spawn(move || listen(s, &tell, &*clock, &stop)).map_err(|e| e.to_string())
        });
        match started {
            Ok(thread) => {
                *lock(&self.on) = Some(Listening { port: name.into(), stop, thread });
                true
            }
            Err(e) => {
                (self.tell)(ScanEvent::Error(format!("{name} would not open: {e}")));
                false
            }
        }
    }
    pub fn close(&self) {
        let on = lock(&self.on).take();
        if let Some(l) = on {
            l.stop.set();
            if l.thread.thread().id() != std::thread::current().id() {
                let _ = l.thread.join();
            }
        }
    }
}
impl Drop for SerialScanner {
    fn drop(&mut self) {
        self.close();
    }
}
/// Until stopped, or the port fails (Python says nothing then either).
fn listen(mut s: Box<dyn Port>, tell: &OnScan, clock: &dyn crate::Clock, stop: &Flag) {
    let (mut typed, mut last) = (Typed::default(), clock.now());
    while !stop.is_set() {
        let Ok(data) = s.read(256) else { return };
        let codes = if !data.is_empty() {
            last = clock.now();
            typed.feed(&data)
        } else if clock.now() - last >= IDLE_S {
            typed.idle().into_iter().collect()
        } else {
            vec![]
        };
        for c in codes {
            if !stop.is_set() {
                guarded(|| tell(ScanEvent::Code(c)));
            }
        }
    }
}

/// The reader on its own thread, started again when its settings change; what
/// the station holds outlives that.
pub struct AutoScanner {
    me: Weak<AutoScanner>,
    tell: OnScan,
    out: Outside,
    now: Mutex<Now>,
}
struct Now {
    reader: Option<Arc<AutoReader>>,
    state: (State, String),
    held: Option<String>,
}
impl AutoScanner {
    /// Tells every `ScanEvent` but `Error`.
    pub fn new(tell: OnScan, out: Outside) -> Arc<Self> {
        Arc::new_cyclic(|me| AutoScanner { me: me.clone(), tell, out, now: Mutex::new(Now { reader: None, state: off(), held: None }) })
    }
    /// `skip`: the ports never to be tried (the light's), asked at every search.
    pub fn start(&self, cfg: &Dict, skip: Names) {
        self.prepare(cfg, skip).start();
    }
    /// The reader made and taken over, not started.
    pub fn prepare(&self, cfg: &Dict, skip: Names) -> Arc<AutoReader> {
        self.stop();
        let me = self.me.clone();
        let tell = self.tell.clone();
        let heard = Arc::new(move |e: ScanEvent| {
            let mut found: Option<Found> = None;
            if let (ScanEvent::State(s, text), Some(me)) = (&e, me.upgrade()) {
                let mut n = lock(&me.now);
                n.state = (*s, text.clone());
                found = n.reader.as_ref().filter(|_| *s == State::Ok).and_then(|r| r.found());
            }
            tell(e);
            if let Some(f) = found {
                tell(ScanEvent::Found(f));
            }
        });
        let r = Arc::new(AutoReader::new(cfg, heard, skip, self.out.clone()));
        let mut n = lock(&self.now);
        // a board finished before the settings changed is not read as new
        r.hold(n.held.as_deref().unwrap_or(""), true);
        n.reader = Some(r.clone());
        r
    }
    pub fn stop(&self) {
        let r = {
            let mut n = lock(&self.now);
            let r = n.reader.take();
            if let Some(r) = &r {
                n.held = r.held();
            }
            r
        };
        if let Some(r) = r {
            r.stop();
        }
        lock(&self.now).state = off();
    }
    pub fn reader(&self) -> Option<Arc<AutoReader>> {
        lock(&self.now).reader.clone()
    }
    pub fn arm(&self, on: bool) {
        if let Some(r) = self.reader() {
            r.arm(on);
        }
    }
    pub fn armed(&self) -> bool {
        self.reader().is_some_and(|r| r.armed())
    }
    /// The station took this code for a board, or answered one that is not the
    /// board's (`board` false).
    pub fn hold(&self, code: &str, board: bool) {
        let mut n = lock(&self.now);
        if board {
            n.held = Some(code.to_string()).filter(|c| !c.is_empty());
        }
        if let Some(r) = &n.reader {
            r.hold(code, board);
        }
    }
    /// Read again: the held code is taken once more.
    pub fn release(&self) {
        let mut n = lock(&self.now);
        n.held = None;
        if let Some(r) = &n.reader {
            r.release();
        }
    }
    pub fn held_code(&self) -> Option<String> {
        let n = lock(&self.now);
        n.reader.as_ref().map_or_else(|| n.held.clone(), |r| r.held())
    }
    pub fn state(&self) -> (State, String) {
        lock(&self.now).state.clone()
    }
    /// The port in use, None while not connected.
    pub fn port(&self) -> Option<String> {
        self.reader()?.port()
    }
    pub fn describe(&self) -> String {
        match self.state() {
            (State::Finding, t) => format!("Auto reader: {t}..."),
            (State::Ok, t) => format!("Auto reader connected: {t}"),
            (State::Error, t) => format!("Auto reader: {t}"),
            (State::Idle, _) => String::new(),
        }
    }
}
fn off() -> (State, String) {
    (State::Idle, "off".into())
}
