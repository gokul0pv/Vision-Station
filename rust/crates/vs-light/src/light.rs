//! The external light, through its controller's RS232 port. Port of
//! `hardware/light.py`.
//!
//! The controller (HIFLY DCS2) speaks the ASCII protocol many light
//! controllers share: 9600 baud, 8 data bits, no parity, 1 stop bit.
//!
//! ```text
//! $  command  channel  data(3 hex)  checksum(2 hex)
//! 1 on   2 off   3 set brightness (000-0FF)   4 read brightness
//! checksum: XOR of every byte before it        $3106414 = channel 1 to 100
//! ```
//!
//! It answers a setting with '$', a refused frame with '&', a read with the
//! frame carrying the value.
//!
//! The rule: always on, or on only while something holds it (a Run's picture, a
//! continuous run, Live Camera). At the end the controller gets its own
//! brightness back, and the light stays on or off as it was (`on_close`).
use crate::clock::{Clock, Flag, RealClock};
use crate::level::{self, clip_limit, follows_reference, measure, next_level, number, target_of, Adjusted, Measure, Search};
use crate::port::{list_ports, real_opener, Opener, Port, PortSettings};
use crate::{guarded, lock};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Once, Weak};
use vs_core::py::{g, int_or, merged, str_or_empty, truthy, Dict};
use vs_cv::Mat;
use vs_engine::light_tuning::{self, Chosen, Judge, Try};
use vs_engine::PyResult;

pub const BAUD: i64 = 9600;
pub const CHANNELS_MAX: usize = 4;
/// Where the settings are kept, as JSON text.
pub const SETTINGS_KEY: &str = "light/settings";
/// Kept by the application, not shown on the Light page: carried over when the
/// page's settings are applied.
pub const KEPT: [&str; 4] = ["job_levels", "home_levels", "home_port", "in_use"];

pub fn defaults() -> Dict {
    let v = json!({
        "enabled": false, "port": "", "channels": 1,
        // false: the brightness set on the controller is left alone
        "set_brightness": false, "brightness": [255, 255, 255, 255],
        "always_on": true,
        // "keep": on or off as left; "on": switched on at close
        "on_close": "keep",
        "on_before_ms": 150, "off_after_ms": 300,
        // Keep adjusted; "reference": as bright as the teach picture; "fixed": target_percent
        "auto": false, "target": "reference", "target_percent": 45, "max_clipped": 0.5,
        "job_levels": {},
        // the controller's own setting, and whether it still has to get it back
        "home_levels": {}, "home_port": "", "in_use": false
    });
    match v {
        Value::Object(o) => o,
        _ => Dict::new(),
    }
}
/// The settings from their JSON text; what is missing or broken is the default.
pub fn load(raw: Option<&str>) -> Dict {
    let got = raw.and_then(|r| serde_json::from_str::<Value>(r).ok());
    merged(&defaults(), got.as_ref().and_then(Value::as_object))
}
/// The JSON text to keep.
pub fn dump(cfg: &Dict) -> String {
    vs_core::pyjson::dumps(&Value::Object(merged(&defaults(), Some(cfg))), None)
}

// ---------------------------------------------------------------- the log
/// One line to logs/light.log, kept under 1 MB.
pub fn log(msg: &str) {
    log_to(&vs_engine::paths::logs().join("light.log"), msg);
}
pub fn log_to(file: &Path, msg: &str) {
    use std::io::Write;
    static ONE: Mutex<()> = Mutex::new(());
    let _one = lock(&ONE);
    if let Some(d) = file.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    if std::fs::metadata(file).is_ok_and(|m| m.len() > 1_000_000) {
        let mut old = file.as_os_str().to_owned();
        old.push(".1");
        let _ = std::fs::rename(file, old);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(file) {
        let _ = f.write_all(format!("{}  {msg}\n", chrono::Local::now().format("%Y-%m-%d %H:%M:%S")).as_bytes());
    }
}
/// Which build this is, written beside the program when it is packaged.
pub fn build_stamp() -> String {
    let text = std::fs::read_to_string(vs_engine::paths::home().join("build_stamp.txt")).unwrap_or_default();
    Some(text.trim()).filter(|t| !t.is_empty()).unwrap_or("unknown").into()
}
/// Which program took the light, once per start.
fn log_start(log: &dyn Fn(&str)) {
    static DONE: AtomicBool = AtomicBool::new(false);
    if !DONE.swap(true, Ordering::Relaxed) {
        let exe = std::env::current_exe().ok().and_then(|p| Some(p.file_name()?.to_string_lossy().into_owned())).unwrap_or_default();
        log(&format!("start {exe}, build {}, PID {}", build_stamp(), std::process::id()));
    }
}

// ---------------------------------------------------------------- the protocol
#[derive(Debug, Clone, PartialEq)]
pub struct LightError(pub String);
impl std::fmt::Display for LightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for LightError {}
type Done<T = ()> = Result<T, LightError>;

/// The bytes for one command: `frame('3', 1, 100)` is `$3106414`.
pub fn frame(cmd: char, channel: i64, data: i64) -> String {
    let body = format!("${cmd}{channel}{:03X}", data.clamp(0, 0xFFF));
    let sum = body.bytes().fold(0, |a, b| a ^ b);
    format!("{body}{sum:02X}")
}
/// The value in a read's answer, or None when it is not one.
pub fn parse_read(reply: &[u8], cmd: char, channel: i64) -> Option<i64> {
    let text = std::str::from_utf8(reply).ok().filter(|t| t.is_ascii())?;
    let i = text.find(&format!("${cmd}{channel}"))?;
    let f = text.get(i..i + 8)?;
    let v = i64::from_str_radix(&f[3..6], 16).ok()?;
    // a wrong checksum: a garbled answer
    frame(cmd, channel, v).eq_ignore_ascii_case(f).then_some(v)
}
/// `repr(bytes)`
fn repr(b: &[u8]) -> String {
    let q = if b.contains(&b'\'') && !b.contains(&b'"') { '"' } else { '\'' };
    let mut s = format!("b{q}");
    for &c in b {
        match c {
            b'\\' => s += "\\\\",
            b'\n' => s += "\\n",
            b'\r' => s += "\\r",
            b'\t' => s += "\\t",
            c if c as char == q => {
                s.push('\\');
                s.push(q);
            }
            32..=126 => s.push(c as char),
            _ => s += &format!("\\x{c:02x}"),
        }
    }
    s.push(q);
    s
}

/// One controller on one serial port. Every call is one command and its answer.
pub struct LightController {
    pub port: String,
    opener: Opener,
    s: Option<Box<dyn Port>>,
}
impl LightController {
    /// Answers come in about 10 ms.
    pub const TIMEOUT_S: f64 = 0.3;

    pub fn new(port: &str, opener: Opener) -> Self {
        LightController { port: port.into(), opener, s: None }
    }
    pub fn open(&mut self) -> Done {
        if self.s.is_none() {
            let how = PortSettings { name: self.port.clone(), baud: BAUD, parity: "N".into(), read_s: Self::TIMEOUT_S, write_s: 0.5 };
            let s = (self.opener)(&how).map_err(|e| LightError(format!("{} cannot be opened: {}", self.port, e.lines().next().unwrap_or(""))))?;
            self.s = Some(s);
        }
        Ok(())
    }
    pub fn close(&mut self) {
        self.s = None;
    }
    fn talk(&mut self, data: &str, answer: usize) -> Done<Vec<u8>> {
        self.open()?;
        let Some(s) = &mut self.s else { return Err(LightError("not connected".into())) };
        let mut ask = || -> std::io::Result<Vec<u8>> {
            s.reset_input()?;
            s.write(data.as_bytes())?;
            let mut got = s.read(answer)?;
            if !got.is_empty() && got.len() < answer && got[0] != b'&' {
                got.extend(s.read(answer - got.len())?);
            }
            Ok(got)
        };
        match ask() {
            Err(e) => {
                self.s = None;
                Err(LightError(format!("the light controller on {} stopped answering: {e}", self.port)))
            }
            Ok(got) if got.is_empty() => Err(LightError(format!("no answer from a light controller on {} - is it switched on, and is this its port?", self.port))),
            Ok(got) if got[0] == b'&' => Err(LightError(format!("the light controller refused {data}"))),
            Ok(got) => Ok(got),
        }
    }
    fn set(&mut self, cmd: char, channel: i64, data: i64) -> Done {
        let f = frame(cmd, channel, data);
        let got = self.talk(&f, 1)?;
        if got[0] == b'$' { Ok(()) } else { Err(LightError(format!("unexpected answer {} to b'{f}'", repr(&got)))) }
    }
    pub fn on(&mut self, channel: i64) -> Done {
        self.set('1', channel, 0)
    }
    pub fn off(&mut self, channel: i64) -> Done {
        self.set('2', channel, 0)
    }
    pub fn switch(&mut self, channel: i64, on: bool) -> Done {
        if on { self.on(channel) } else { self.off(channel) }
    }
    pub fn set_brightness(&mut self, channel: i64, value: i64) -> Done {
        self.set('3', channel, value.clamp(0, 255))
    }
    pub fn brightness(&mut self, channel: i64) -> Done<i64> {
        let got = self.talk(&frame('4', channel, 0), 8)?;
        parse_read(&got, '4', channel).ok_or_else(|| LightError(format!("unexpected answer {} to a brightness read", repr(&got))))
    }
}
/// The first port where a light controller answers a brightness read, which
/// changes nothing. `None` for the ports: all of this PC's.
pub fn find_port(ports: Option<&[String]>, opener: &Opener) -> Option<String> {
    let all: Vec<String> = ports.map_or_else(|| list_ports().into_iter().map(|p| p.0).collect(), <[_]>::to_vec);
    all.into_iter().find(|p| LightController::new(p, opener.clone()).brightness(1).is_ok())
}

// ---------------------------------------------------------------- the light
#[derive(Debug, Clone, PartialEq)]
pub enum LightEvent {
    /// after every change: on, off or not known, and what is wrong ("" when nothing)
    Changed { on: Option<bool>, error: String },
    /// the settings changed by themselves (a level learnt, the controller's own
    /// brightness noted): `cfg` is to be saved
    Level { level: i64, cfg: Dict },
}
/// What the light needs from outside.
#[derive(Clone)]
pub struct Env {
    pub opener: Opener,
    pub clock: Arc<dyn Clock>,
    pub log: Arc<dyn Fn(&str) + Send + Sync>,
}
impl Default for Env {
    fn default() -> Self {
        Env { opener: real_opener(), clock: Arc::new(RealClock), log: Arc::new(log) }
    }
}
type Heard = Arc<dyn Fn(&LightEvent) + Send + Sync>;

/// What can be asked while a command is under way.
struct State {
    cfg: Dict,
    holders: BTreeSet<String>,
    is_on: Option<bool>,
    /// on or off as last meant, by hand included; what a close keeps
    lit: Option<bool>,
    on_since: f64,
    sent_level: Option<i64>,
    error: String,
    /// brightness of each channel when first connected
    found: Vec<(i64, i64)>,
    /// job -> its level, and the levels its last runs asked for
    asked: BTreeMap<Option<String>, (i64, Vec<i64>)>,
}
impl State {
    /// The level to change to, once `STEADY_RUNS` runs in a row at this level
    /// asked to go the same way: the smallest change among them. Until then the
    /// level as it is.
    fn steady(&mut self, job: Option<&str>, now: i64, new: i64) -> i64 {
        let job = job.map(String::from);
        let (at, mut asked) = self.asked.remove(&job).unwrap_or((now, vec![]));
        if new == now {
            return now;
        }
        if at != now || asked.last().is_some_and(|a| (*a > now) != (new > now)) {
            asked.clear();
        }
        asked.push(new);
        if asked.len() < level::STEADY_RUNS {
            self.asked.insert(job, (now, asked));
            return now;
        }
        let least = if new > now { asked.iter().min() } else { asked.iter().max() };
        least.copied().unwrap_or(now)
    }
}
/// Held for as long as a command takes.
#[derive(Default)]
struct Op {
    ctl: Option<LightController>,
    changed_brightness: bool,
    home_from_saved: bool,
    next_try: f64,
    retry: Option<Arc<Flag>>,
    closed: bool,
}
#[derive(Default)]
struct Outbox {
    waiting: VecDeque<LightEvent>,
    busy: bool,
}

/// What the application does with the light. Failures never stop an
/// inspection: they are kept in `error()`, and it is tried again.
pub struct Light {
    op: Mutex<Op>,
    st: Mutex<State>,
    env: Env,
    me: Weak<Light>,
    heard: Mutex<Vec<Heard>>,
    out: Mutex<Outbox>,
}

/// The application's light: the last one made.
static APP: Mutex<Weak<Light>> = Mutex::new(Weak::new());
fn app() -> Option<Arc<Light>> {
    lock(&APP).upgrade()
}
/// The brightness the light gives the camera now, or None when it is not under
/// control or not on.
pub fn level_now() -> Option<i64> {
    app()?.level_now()
}
extern "C" fn at_exit() {
    if let Some(l) = app() {
        // a command that hangs must not keep the program from ending
        let end = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while l.op.try_lock().is_err() && std::time::Instant::now() < end {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        if l.op.try_lock().is_ok() {
            l.shutdown();
        }
    }
}
fn map_text(m: &[(i64, i64)]) -> String {
    format!("{{{}}}", m.iter().map(|(k, v)| format!("{k}: {v}")).collect::<Vec<_>>().join(", "))
}
fn int(v: Option<&Value>, default: i64) -> i64 {
    int_or(v, default).unwrap_or(default)
}

impl Light {
    /// Python's `RETRY_S`.
    pub const RETRY_S: f64 = 3.0;

    pub fn new() -> Arc<Light> {
        Self::with(Env::default())
    }
    pub fn with(env: Env) -> Arc<Light> {
        let l = Arc::new_cyclic(|me| Light {
            op: Default::default(),
            st: Mutex::new(State { cfg: defaults(), asked: BTreeMap::new(), holders: Default::default(), is_on: None, lit: None, on_since: 0.0, sent_level: None, error: String::new(), found: vec![] }),
            env,
            me: me.clone(),
            heard: Default::default(),
            out: Default::default(),
        });
        *lock(&APP) = Arc::downgrade(&l);
        static EXIT: Once = Once::new();
        EXIT.call_once(|| {
            extern "C" {
                fn atexit(f: extern "C" fn()) -> std::ffi::c_int;
            }
            // SAFETY: the C library's own; the function lives as long as the program.
            unsafe { atexit(at_exit) };
        });
        l
    }

    // -- telling others ---------------------------------------------------
    /// Told of every event, in order, from whichever thread caused it.
    pub fn listen(&self, f: impl Fn(&LightEvent) + Send + Sync + 'static) {
        lock(&self.heard).push(Arc::new(f));
    }
    fn say(&self, e: LightEvent) {
        lock(&self.out).waiting.push_back(e);
    }
    fn notify(&self) {
        let e = self.with_state(|s| LightEvent::Changed { on: s.is_on, error: s.error.clone() });
        self.say(e);
    }
    fn saved(&self) {
        let (level, cfg) = (self.level(), self.cfg());
        self.say(LightEvent::Level { level, cfg });
    }
    /// One thread at a time, so that the last told is the last that happened.
    fn deliver(&self) {
        if std::mem::replace(&mut lock(&self.out).busy, true) {
            return;
        }
        loop {
            let e = {
                let mut o = lock(&self.out);
                let e = o.waiting.pop_front();
                o.busy = e.is_some();
                e
            };
            let Some(e) = e else { return };
            let heard = lock(&self.heard).clone();
            for f in heard {
                guarded(|| f(&e));
            }
        }
    }
    fn locked<R>(&self, f: impl FnOnce(&mut Op) -> R) -> R {
        let r = f(&mut lock(&self.op));
        self.deliver();
        r
    }
    fn with_state<R>(&self, f: impl FnOnce(&mut State) -> R) -> R {
        f(&mut lock(&self.st))
    }

    // -- what it is now ---------------------------------------------------
    pub fn cfg(&self) -> Dict {
        self.with_state(|s| s.cfg.clone())
    }
    pub fn enabled(&self) -> bool {
        self.with_state(|s| s.enabled())
    }
    pub fn port(&self) -> String {
        self.with_state(|s| s.port())
    }
    pub fn channels(&self) -> Vec<i64> {
        self.with_state(|s| (1..=int(s.cfg.get("channels"), 1).clamp(1, CHANNELS_MAX as i64)).collect())
    }
    /// What was last sent; None: not yet, or not known.
    pub fn is_on(&self) -> Option<bool> {
        self.with_state(|s| s.is_on)
    }
    /// On or off as the application last meant it.
    pub fn lit(&self) -> Option<bool> {
        self.with_state(|s| s.lit)
    }
    pub fn sent_level(&self) -> Option<i64> {
        self.with_state(|s| s.sent_level)
    }
    /// What is wrong, "" when nothing.
    pub fn error(&self) -> String {
        self.with_state(|s| s.error.clone())
    }
    /// The controller's own brightness, by channel.
    pub fn found(&self) -> Vec<(i64, i64)> {
        self.with_state(|s| s.found.clone())
    }
    pub fn connected(&self) -> bool {
        lock(&self.op).ctl.is_some()
    }
    pub fn level_now(&self) -> Option<i64> {
        self.with_state(|s| s.sent_level.filter(|_| s.enabled() && s.is_on == Some(true)))
    }
    pub fn wanted(&self) -> bool {
        self.with_state(|s| s.enabled() && (truthy(s.cfg.get("always_on")) || !s.holders.is_empty()))
    }
    /// The brightness setting, channel 1's.
    pub fn level(&self) -> i64 {
        self.with_state(|s| s.cfg.get("brightness").and_then(|b| b.get(0)).map_or(255, |v| int(Some(v), 0)))
    }
    fn levels(&self) -> Vec<i64> {
        let mut v: Vec<i64> = self.with_state(|s| s.cfg.get("brightness").and_then(Value::as_array).into_iter().flatten().map(|v| int(Some(v), 0)).collect());
        v.extend([255; CHANNELS_MAX]);
        v
    }

    // -- settings ---------------------------------------------------------
    /// New settings. A new port, or control switched off, hands the old
    /// controller back as it was found first.
    pub fn configure(&self, given: &Dict) {
        self.locked(|op| {
            let mut cfg = merged(&defaults(), Some(given));
            let old = self.cfg();
            for (k, default) in KEPT.iter().zip([json!({}), json!({}), json!(""), json!(false)]) {
                if !given.contains_key(*k) {
                    cfg.insert(k.to_string(), old.get(*k).cloned().unwrap_or(default));
                }
            }
            let moved = cfg.get("port") != old.get("port");
            if !truthy(cfg.get("enabled")) || moved {
                if op.ctl.is_some() {
                    self.close(op);
                }
                if moved {
                    self.with_state(|s| s.found.clear());
                }
            }
            self.with_state(|s| {
                s.cfg = cfg;
                s.error.clear();
            });
            op.closed = false;
            op.next_try = 0.0;
            if self.enabled() {
                self.connect(op);
                if op.ctl.is_some() {
                    self.apply_brightness(op);
                    self.with_state(|s| s.is_on = None);
                }
            }
            self.update(op);
        });
    }

    // -- holding ----------------------------------------------------------
    /// `reason` needs the light on until it is released; true when it is on.
    pub fn hold(&self, reason: &str) -> bool {
        self.locked(|op| {
            self.with_state(|s| s.holders.insert(reason.into()));
            self.update(op);
            self.is_on() == Some(true)
        })
    }
    pub fn release(&self, reason: &str) {
        self.locked(|op| {
            self.with_state(|s| s.holders.remove(reason));
            self.update(op);
        });
    }
    /// Waits until the light has been on for `on_before_ms`; the seconds waited.
    pub fn settle(&self) -> f64 {
        let (on, since, before) = self.with_state(|s| (s.is_on, s.on_since, number(&s.cfg, "on_before_ms", 0.0)));
        if on != Some(true) {
            return 0.0;
        }
        let wait = before / 1000.0 - (self.env.clock.now() - since);
        if wait > 0.0 {
            self.env.clock.sleep(wait);
        }
        wait.max(0.0)
    }

    // -- the controller ---------------------------------------------------
    fn connect(&self, op: &mut Op) -> bool {
        if op.ctl.is_some() {
            return true;
        }
        if self.env.clock.now() < op.next_try {
            return false;
        }
        op.next_try = self.env.clock.now() + Self::RETRY_S;
        let port = self.port();
        let mut c = LightController::new(&port, self.env.opener.clone());
        let now = self.channels().into_iter().map(|ch| Ok((ch, c.brightness(ch)?))).collect::<Done<Vec<_>>>();
        let now = match now {
            Ok(n) => n,
            Err(e) => {
                drop(c);
                self.fail(op, &e);
                return false;
            }
        };
        if self.found().is_empty() {
            self.take_home(op, &now);
        }
        op.ctl = Some(c);
        self.with_state(|s| {
            s.error.clear();
            if s.sent_level.is_none() {
                s.sent_level = now.first().map(|n| n.1);
            }
        });
        log_start(&*self.env.log);
        (self.env.log)(&format!("connected on {port}, brightness {}", map_text(&now)));
        true
    }
    /// What to hand the controller back as: what it has now, unless the last
    /// session was killed before it handed it back. The controller then still
    /// has that session's level, and its own is the one kept in the settings.
    fn take_home(&self, op: &mut Op, now: &[(i64, i64)]) {
        self.with_state(|s| {
            let saved: Vec<(i64, i64)> = s.cfg.get("home_levels").and_then(Value::as_object).into_iter().flatten()
                .filter_map(|(k, v)| Some((k.trim().parse().ok()?, int_or(Some(v), 0).ok()?))).collect();
            let killed = truthy(s.cfg.get("in_use")) && !saved.is_empty() && s.cfg.get("home_port") == s.cfg.get("port");
            let same = saved.len() == now.len() && saved.iter().all(|x| now.contains(x));
            op.home_from_saved = killed && !same;
            s.found = if killed { saved } else { now.to_vec() };
            let home: Dict = s.found.iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
            let port = s.cfg.get("port").cloned().unwrap_or_default();
            s.cfg.insert("home_levels".into(), Value::Object(home));
            s.cfg.insert("home_port".into(), port);
            s.cfg.insert("in_use".into(), json!(true));
        });
        self.saved();
    }
    fn fail(&self, op: &mut Op, e: &LightError) {
        op.ctl = None;
        self.with_state(|s| {
            s.error = e.0.clone();
            s.is_on = None;
            s.sent_level = None;
        });
        eprintln!("[light] {e}");
        (self.env.log)(&format!("ERROR {e}"));
    }
    /// The same command to every channel; the connection is given up at a failure.
    fn all(&self, op: &mut Op, mut f: impl FnMut(&mut LightController, i64) -> Done) -> bool {
        let Some(c) = &mut op.ctl else { return false };
        match self.channels().into_iter().try_for_each(|ch| f(c, ch)) {
            Ok(()) => true,
            Err(e) => {
                self.fail(op, &e);
                false
            }
        }
    }
    fn apply_brightness(&self, op: &mut Op) {
        if !self.with_state(|s| truthy(s.cfg.get("set_brightness"))) {
            return;
        }
        let levels = self.levels();
        if self.all(op, |c, ch| c.set_brightness(ch, levels[ch as usize - 1])) {
            op.changed_brightness = true;
            self.with_state(|s| s.sent_level = Some(levels[0]));
        }
    }
    /// What is wanted could not be sent: again in a few seconds, and again,
    /// until it is. An 'off' lost to a silent controller left the light on.
    fn retry_later(&self, op: &mut Op) {
        if op.retry.is_some() || op.closed || !self.enabled() {
            return;
        }
        let me = self.me.clone();
        op.retry = Some(self.env.clock.after(Self::RETRY_S + 0.2, Box::new(move || {
            if let Some(l) = me.upgrade() {
                l.retry();
            }
        })));
    }
    fn retry(&self) {
        self.locked(|op| {
            op.retry = None;
            if op.closed || !self.enabled() {
                return;
            }
            if op.ctl.is_none() || self.is_on() != Some(self.wanted()) {
                self.update(op);
            }
        });
    }
    fn update(&self, op: &mut Op) {
        let want = self.wanted();
        if !self.enabled() {
            return self.notify();
        }
        if self.is_on() == Some(want) && op.ctl.is_some() {
            return;
        }
        if op.ctl.is_none() {
            if self.connect(op) {
                self.apply_brightness(op);
            }
            if op.ctl.is_none() {
                self.retry_later(op);
                return self.notify();
            }
        }
        self.with_state(|s| s.lit = Some(want)); // meant, even if lost: the close sends it again
        if self.all(op, |c, ch| c.switch(ch, want)) {
            let now = self.env.clock.now();
            let said = self.with_state(|s| {
                if want && s.is_on != Some(true) {
                    s.on_since = now;
                }
                let why = s.holders.iter().cloned().collect::<Vec<_>>().join(", ");
                let why = if !why.is_empty() { &why } else if want { "always on" } else { "-" };
                let said = (s.is_on != Some(want)).then(|| format!("{} (for {why}), brightness {}", if want { "on" } else { "off" }, none_or(s.sent_level)));
                s.is_on = Some(want);
                s.error.clear();
                said
            });
            if let Some(m) = said {
                (self.env.log)(&m);
            }
        } else {
            self.retry_later(op);
        }
        self.notify();
    }

    // -- brightness -------------------------------------------------------
    /// Every channel to this brightness now, without making it the setting: a
    /// job's own level, a level being tried. A light that is off stays off.
    pub fn send_level(&self, value: i64) -> bool {
        self.locked(|op| self.send(op, value))
    }
    fn send(&self, op: &mut Op, value: i64) -> bool {
        let value = value.clamp(0, 255);
        if !self.enabled() || !self.connect(op) || !self.all(op, |c, ch| c.set_brightness(ch, value)) {
            return false;
        }
        op.changed_brightness = true;
        self.with_state(|s| s.sent_level = Some(value));
        self.is_on() != Some(false) || self.all(op, |c, ch| c.off(ch))
    }
    /// Every channel to this brightness, now, and as the setting.
    pub fn set_level(&self, value: i64) -> bool {
        let value = value.clamp(0, 255);
        self.locked(|op| {
            self.with_state(|s| {
                s.cfg.insert("brightness".into(), json!(vec![value; CHANNELS_MAX]));
                s.cfg.insert("set_brightness".into(), json!(true));
            });
            let sent = self.send(op, value);
            if sent {
                self.saved();
            }
            sent
        })
    }
    /// One channel's brightness, now, and as the setting: the slider.
    pub fn set_channel(&self, channel: i64, value: i64) -> bool {
        let value = value.clamp(0, 255);
        self.locked(|op| {
            let mut levels = self.levels();
            levels.truncate(CHANNELS_MAX);
            if let Some(l) = usize::try_from(channel - 1).ok().and_then(|i| levels.get_mut(i)) {
                *l = value;
            }
            self.with_state(|s| {
                s.cfg.insert("brightness".into(), json!(levels));
                s.cfg.insert("set_brightness".into(), json!(true));
            });
            if !self.enabled() || !self.connect(op) {
                return false;
            }
            let Some(c) = &mut op.ctl else { return false };
            match c.set_brightness(channel, value) {
                Ok(()) => op.changed_brightness = true,
                Err(e) => {
                    self.fail(op, &e);
                    return false;
                }
            }
            true
        })
    }

    // -- each job's own level ---------------------------------------------
    // A job taught at the best light carries that level in its recipe
    // ("light_level"): `taught`. What Keep adjusted made of it is kept here.
    /// The level a job's pictures are taken at; None: leave the light alone.
    pub fn job_level(&self, job: &str, taught: Option<i64>) -> Option<i64> {
        let own = self.with_state(|s| s.own_level(job));
        own.or(taught).or_else(|| self.with_state(|s| truthy(s.cfg.get("set_brightness"))).then(|| self.level()))
    }
    /// Before a job's picture: its level, sent when it is not what the light has.
    pub fn use_job_level(&self, job: &str, taught: Option<i64>) -> Option<i64> {
        let level = self.job_level(job, taught).filter(|_| self.enabled())?;
        if self.sent_level() == Some(level) {
            return Some(level);
        }
        let mut ok = self.send_level(level);
        if !ok {
            // The controller missed it: the picture would be taken at the last
            // job's level. Connected again now, and the light back on first.
            ok = self.locked(|op| {
                op.next_try = 0.0;
                self.send(op, level)
            });
            if ok {
                self.locked(|op| {
                    if self.wanted() && self.is_on() != Some(true) {
                        self.update(op);
                    }
                });
                self.settle();
            }
        }
        (self.env.log)(&format!("job {job} at level {level}{}", if ok { "" } else { " NOT SET - the controller did not answer" }));
        Some(level)
    }
    /// A new teach picture: Keep adjusted starts again from its level.
    pub fn forget_job(&self, job: &str) {
        let had = self.with_state(|s| {
            s.asked.remove(&Some(job.to_string()));
            s.cfg.get_mut("job_levels").and_then(Value::as_object_mut).and_then(|j| j.shift_remove(job)).is_some_and(|v| !v.is_null())
        });
        if had {
            self.saved();
            self.deliver();
        }
    }
    fn reference(&self, cfg: &Dict, picture: Option<&Mat>) -> Option<Measure> {
        picture.filter(|_| follows_reference(cfg)).and_then(measure)
    }
    /// Keep adjusted: the level for the next part, from this part's picture and
    /// the ones before it (`STEADY_RUNS`): the job's own when it has one, else
    /// the setting. None: nothing changed.
    pub fn auto_step(&self, picture: &Mat, reference: Option<&Mat>, job: Option<&str>, taught: Option<i64>) -> Option<i64> {
        let cfg = self.cfg();
        if !self.enabled() || !truthy(cfg.get("auto")) {
            return None;
        }
        let m = measure(picture)?;
        let r = self.reference(&cfg, reference);
        let own = job.filter(|j| taught.is_some() || cfg.get("job_levels").and_then(|l| l.get(j)).is_some());
        let now = own.and_then(|j| self.job_level(j, taught)).unwrap_or_else(|| self.level());
        let (target, limit) = (target_of(&cfg, r), clip_limit(&cfg, r));
        let room = (m.mean < target).then(|| level::headroom(picture, limit));
        let new = next_level(now, m, target, limit, room);
        let new = self.with_state(|s| s.steady(own, now, new));
        if new == now {
            return None;
        }
        match own {
            Some(j) => {
                self.with_state(|s| {
                    let mut all = s.cfg.get("job_levels").and_then(Value::as_object).cloned().unwrap_or_default();
                    all.insert(j.into(), json!(new));
                    s.cfg.insert("job_levels".into(), Value::Object(all));
                });
                self.saved();
                self.deliver();
            }
            None => {
                self.set_level(new);
            }
        }
        Some(new)
    }
    /// Adjust now, from the camera, the light held on meanwhile.
    pub fn adjust_now(&self, reference: Option<&Mat>, s: &mut Search) -> Result<Adjusted, String> {
        let _held = self.held("adjust");
        let cfg = self.cfg();
        let r = self.reference(&cfg, reference);
        level::auto_level(|v| { self.set_level(v); }, target_of(&cfg, r), clip_limit(&cfg, r), level::STEPS, s)
    }
    /// The level at which the camera's picture is as bright as the reference,
    /// for a job whose reference was a file that says no level. The light is
    /// left at it. None when the light is not under control.
    pub fn match_reference(&self, reference: Option<&Mat>, s: &mut Search) -> Result<Option<i64>, String> {
        let Some(reference) = reference.filter(|_| self.enabled()) else { return Ok(None) };
        let _held = self.held("match");
        self.settle();
        let mut cfg = self.cfg();
        cfg.insert("target".into(), json!("reference"));
        let r = measure(reference);
        let a = level::auto_level(|v| { self.send_level(v); }, target_of(&cfg, r), clip_limit(&cfg, r), level::STEPS, s)?;
        (self.env.log)(&format!("matched the reference: level {} (grey {:.2}, burnt out {:.3}, {} tries)", a.level, a.measure.mean, a.measure.clipped, a.tries.len()));
        Ok(Some(a.level))
    }
    /// The clearest level for a teach picture, the light held on meanwhile and
    /// left at it. With `exposure` (how to set it, and the camera's own in ms)
    /// the exposure is then tried at that level too.
    pub fn tune(&self, j: &mut Judge, exposure: Option<(&mut dyn FnMut(f64) -> PyResult<()>, f64)>) -> PyResult<Chosen> {
        /// Python's FINE_TRIES
        const FINE: usize = 6;
        let _held = self.held("teach");
        self.settle();
        let mut got = light_tuning::best_level(|v| { self.send_level(v); Ok(()) }, j, &light_tuning::LEVELS, true)?;
        if let Some((set, base_ms)) = exposure.filter(|e| e.1 != 0.0) {
            if !(j.stop)() {
                let n = light_tuning::LEVELS.len() + FINE;
                got = light_tuning::best_exposure(got, set, j, base_ms, n, Some(n + light_tuning::FACTORS.len()))?;
                (self.env.log)(&format!("teach: level {}, exposure {} ms (camera's {} ms)", got.level, g(got.exposure_ms.unwrap_or(base_ms), 6), g(base_ms, 6)));
            }
        }
        Ok(got)
    }
    /// `tune` with the program's own AI judging too.
    pub fn tune_with_ai(&self, grab: &mut dyn FnMut() -> Option<Mat>, progress: &mut dyn FnMut(usize, usize, &Try), stop: &dyn Fn() -> bool,
                        exposure: Option<(&mut dyn FnMut(f64) -> PyResult<()>, f64)>) -> PyResult<Chosen> {
        self.tune(&mut Judge { grab, ai: Some(&mut light_tuning::ask_ai), progress, stop }, exposure)
    }
    fn held<'a>(&'a self, why: &'a str) -> Held<'a> {
        self.hold(why);
        Held(self, why)
    }

    // -- by hand, from Settings -------------------------------------------
    /// Switches the light now, whatever the rule; the next change of state puts
    /// the rule back.
    pub fn test(&self, on: bool) -> Done {
        self.by_hand(|op| {
            let Some(c) = &mut op.ctl else { return Ok(()) };
            self.channels().into_iter().try_for_each(|ch| c.switch(ch, on))?;
            let wanted = self.wanted();
            let level = self.with_state(|s| {
                s.is_on = (on == wanted).then_some(on);
                s.lit = Some(on);
                s.sent_level
            });
            (self.env.log)(&format!("{} by hand, brightness {}", if on { "on" } else { "off" }, none_or(level)));
            Ok(())
        })
    }
    /// Each channel's brightness as the controller has it now.
    pub fn read(&self) -> Done<Vec<(i64, i64)>> {
        self.by_hand(|op| {
            let Some(c) = &mut op.ctl else { return Ok(vec![]) };
            self.channels().into_iter().map(|ch| Ok((ch, c.brightness(ch)?))).collect()
        })
    }
    fn by_hand<R>(&self, f: impl FnOnce(&mut Op) -> Done<R>) -> Done<R> {
        self.locked(|op| {
            if !self.connect(op) {
                let e = self.error();
                return Err(LightError(if e.is_empty() { "not connected".into() } else { e }));
            }
            f(op)
        })
    }

    // -- the end ----------------------------------------------------------
    /// The controller handed back: its own brightness, and the light on or off
    /// as it was left (`on_close` "keep") or switched on ("on"). Safe to call
    /// twice; also done when the light is dropped and when the program ends.
    pub fn shutdown(&self) {
        self.locked(|op| self.close(op));
    }
    fn close(&self, op: &mut Op) {
        if op.closed && op.ctl.is_none() {
            return;
        }
        op.closed = true;
        if let Some(t) = op.retry.take() {
            t.set();
        }
        let (switch_on, found, lit) = self.with_state(|s| (s.cfg.get("on_close").is_some_and(|v| v == "on"), s.found.clone(), s.lit));
        let restore = op.changed_brightness || op.home_from_saved;
        if op.ctl.is_none() && self.enabled() && !found.is_empty() && (switch_on || restore) {
            let mut c = LightController::new(&self.port(), self.env.opener.clone());
            op.ctl = c.open().is_ok().then_some(c);
        }
        let Some(mut c) = op.ctl.take() else { return };
        let channels = self.channels();
        let lit = if switch_on { Some(true) } else { lit };
        let mut hand_back = || -> Done {
            if restore {
                found.iter().try_for_each(|(ch, v)| c.set_brightness(*ch, *v))?;
            }
            if switch_on {
                channels.iter().try_for_each(|ch| c.on(*ch))?;
            } else if lit == Some(false) {
                // once more, in case an earlier off was lost
                channels.iter().try_for_each(|ch| c.off(*ch))?;
            }
            Ok(())
        };
        match hand_back() {
            Ok(()) => {
                let how = match lit {
                    Some(true) => "left on",
                    Some(false) => "left off",
                    None => "as it was",
                };
                (self.env.log)(&format!("closed: light {how}, brightness {}", if restore { map_text(&found) } else { "unchanged".into() }));
                op.home_from_saved = false;
                self.with_state(|s| {
                    s.cfg.insert("in_use".into(), json!(false)); // nothing owed
                    s.found.clear();
                });
                self.saved();
            }
            Err(e) => {
                eprintln!("[light] not handed back: {e}");
                (self.env.log)(&format!("ERROR at close, not handed back: {e}"));
            }
        }
        drop(c);
        op.changed_brightness = false;
        self.with_state(|s| {
            s.is_on = None;
            s.lit = None;
            s.sent_level = None;
        });
    }
}
fn none_or(v: Option<i64>) -> String {
    v.map_or("None".into(), |v| v.to_string())
}
struct Held<'a>(&'a Light, &'a str);
impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.0.release(self.1);
    }
}
impl Drop for Light {
    fn drop(&mut self) {
        self.shutdown();
    }
}
impl State {
    fn port(&self) -> String {
        str_or_empty(self.cfg.get("port"))
    }
    fn enabled(&self) -> bool {
        truthy(self.cfg.get("enabled")) && truthy(self.cfg.get("port"))
    }
    fn own_level(&self, job: &str) -> Option<i64> {
        let v = self.cfg.get("job_levels")?.get(job).filter(|v| !v.is_null())?;
        Some(int(Some(v), 0))
    }
}
impl vs_engine::training::Light for Light {
    fn use_job_level(&self, job: &str, taught: Option<i64>) {
        Light::use_job_level(self, job, taught);
    }
    fn hold(&self, why: &str) {
        Light::hold(self, why);
    }
    fn release(&self, why: &str) {
        Light::release(self, why);
    }
    fn settle(&self) {
        Light::settle(self);
    }
    fn job_level(&self, job: &str, taught: Option<i64>) -> Option<i64> {
        Light::job_level(self, job, taught)
    }
    fn send_level(&self, v: i64) {
        Light::send_level(self, v);
    }
    fn level_now(&self) -> Option<i64> {
        Light::level_now(self)
    }
}
