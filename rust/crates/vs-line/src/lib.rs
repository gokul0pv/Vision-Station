//! Talking to the line: a TCP interface for a PLC or robot controller, one
//! text line at a time (ending in \n or \r\n, upper or lower case).
//!
//! ```text
//! TRIGGER                   inspect every job once
//! TRIGGER <job>             inspect one job (its name or id)
//! TRIGGER [<job>] ID=<tag>  the same; every answer to it ends with ID=<tag>,
//!                           so a late one is never taken for the next part's
//!   -> RESULT <job> <PASS|FAIL|ERROR> <ms> <failed tools, or ->   one per job
//!   -> DONE <PASS|FAIL|INCOMPLETE> <number of jobs>
//! GET <job>.<tool>.<value>  a value from the last run     -> VALUE <value>
//! STATUS                    -> READY or BUSY
//! CODE <barcode>            -> CODE OK <code> | CODE NG <reason>
//! PING                      -> PONG
//! VERSION                   -> VISIONSTATION <protocol version>
//! ```
//!
//! A trigger that arrives during an inspection is answered BUSY, never queued
//! silently. With broadcast on, every run is also sent to every client.
//!
//! One client cannot hurt the station: a line over `MAX_LINE` bytes closes its
//! connection, more than `max_clients` are refused, a silent one can be closed
//! after a time, and the server can listen on the line's network card alone.
//! No passwords or TLS: a PLC cannot do them.
use serde_json::{Map, Value};
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const PROTOCOL_VERSION: u32 = 1;
pub const MAX_LINE: usize = 4096;
/// A client that has not taken its line after so long is dropped: it must not
/// hold up the answers to the others.
const STALLED: Duration = Duration::from_secs(2);
/// How long one read waits.
const LISTEN: Duration = Duration::from_millis(500);
/// A client that says nothing is asked by the system, after so long and then
/// every so often, whether it is there. A PLC switched off never says goodbye:
/// eight of them took all places until the program was started again.
const ALIVE_AFTER: Duration = Duration::from_secs(30);
const ALIVE_EVERY: Duration = Duration::from_secs(5);
const ALIVE_TIMES: u32 = 4;

/// What the server asks of the station. Called with nothing of the server's
/// held, so the station may answer from inside a call.
pub trait Station: Send + Sync {
    /// every job's full id and name, in order
    fn jobs(&self) -> Vec<(String, String)>;
    fn running(&self) -> bool;
    /// Starts one run. False when nothing could be acquired at all.
    fn run_once(&self, jobs: &[String]) -> bool;
    /// a job's last result
    fn last(&self, job: &str) -> Option<Value>;
    /// A barcode for the next part: the code as kept, or why it is not good.
    /// None when barcode checking is off.
    fn code(&self, text: &str) -> Option<Result<String, String>>;
    /// Barcode checking is on and the next part's code is not known yet.
    fn needs_code(&self) -> bool;
}
/// For the window.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Clients(usize),
    Command(String),
    Code(String),
}
#[derive(Debug, Clone)]
pub struct Settings {
    pub port: u16,
    pub broadcast: bool,
    /// empty: every network card
    pub host: String,
    pub max_clients: usize,
    /// 0: a silent client is never closed
    pub idle_s: f64,
}
impl Default for Settings {
    fn default() -> Self {
        Settings { port: 3000, broadcast: false, host: String::new(), max_clients: 8, idle_s: 0.0 }
    }
}

type Id = u64;
struct Client {
    id: Id,
    out: TcpStream,
}
/// The trigger being answered.
struct Pending {
    /// None when it has gone: the run is finished, with nobody to tell
    client: Option<Id>,
    jobs: Vec<String>,
    suffix: String,
}
#[derive(Default)]
struct Run {
    /// in the order they came
    results: Vec<(String, Value)>,
    errors: Vec<(String, String)>,
}
#[derive(Default)]
struct State {
    clients: Vec<Client>,
    pending: Option<Pending>,
    run: Run,
    next: Id,
}
struct Inner {
    set: Settings,
    station: Arc<dyn Station>,
    tell: Box<dyn Fn(Event) + Send + Sync>,
    state: Mutex<State>,
    stop: AtomicBool,
}
pub struct LineServer {
    inner: Arc<Inner>,
    pub port: u16,
    listener: Option<JoinHandle<()>>,
}

fn put<T>(v: &mut Vec<(String, T)>, k: &str, x: T) {
    match v.iter_mut().find(|e| e.0 == k) {
        Some(e) => e.1 = x,
        None => v.push((k.into(), x)),
    }
}
fn of<'a, T>(v: &'a [(String, T)], k: &str) -> Option<&'a T> {
    v.iter().find(|e| e.0 == k).map(|e| &e.1)
}
fn short(job: &str) -> &str {
    job.rsplit('/').next().unwrap_or(job)
}
fn result_line(job: &str, res: &Value) -> String {
    let failed: Vec<&str> = res["tools"].as_array().into_iter().flatten().filter(|t| t["status"] != "pass").filter_map(|t| t["tool_id"].as_str()).collect();
    format!("RESULT {} {} {:.0} {}", short(job), res["verdict"].as_str().unwrap_or("ERROR"), res["total_ms"].as_f64().unwrap_or(0.0),
            if failed.is_empty() { "-".into() } else { failed.join(",") })
}
fn verdict<'a>(jobs: impl Iterator<Item = &'a String> + Clone, run: &Run) -> &'static str {
    if jobs.clone().any(|j| of(&run.errors, j).is_some() || of(&run.results, j).is_none()) {
        return "INCOMPLETE";
    }
    if jobs.clone().all(|j| of(&run.results, j).is_some_and(|r| r["verdict"] == "PASS")) { "PASS" } else { "FAIL" }
}

impl State {
    /// One line to one client. A client that cannot take it is closed.
    fn send(&mut self, to: Id, line: &str) {
        let Some(c) = self.clients.iter_mut().find(|c| c.id == to) else { return };
        let mut b: Vec<u8> = line.chars().map(|c| if c.is_ascii() { c as u8 } else { b'?' }).collect();
        b.extend(b"\r\n");
        if write_within(&mut c.out, &b, STALLED).is_err() {
            let _ = c.out.shutdown(Shutdown::Both); // its reader sees that and takes it off the list
        }
    }
    fn others(&self, not: Option<Id>) -> Vec<Id> {
        self.clients.iter().map(|c| c.id).filter(|c| Some(*c) != not).collect()
    }
    fn finish(&mut self, broadcast: bool) {
        let Some(p) = self.pending.take() else { return };
        let run = std::mem::take(&mut self.run);
        let sfx = &p.suffix;
        let mut lines: Vec<String> = p.jobs.iter().map(|j| match of(&run.results, j) {
            Some(r) => result_line(j, r) + sfx,
            None => {
                let why: String = of(&run.errors, j).map_or("not inspected", String::as_str).replace(' ', "-").chars().take(60).collect();
                format!("RESULT {} ERROR 0 {why}{sfx}", short(j))
            }
        }).collect();
        let done = format!("DONE {} {}", verdict(p.jobs.iter(), &run), p.jobs.len());
        lines.push(format!("{done}{sfx}"));
        if let Some(c) = p.client {
            lines.iter().for_each(|l| self.send(c, l));
        }
        if broadcast {
            for c in self.others(p.client) {
                self.send(c, &done);
            }
        }
    }
}

impl Inner {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn send(&self, to: Id, line: &str) {
        self.state().send(to, line);
    }
    fn gone(&self, id: Id) {
        let left = {
            let mut s = self.state();
            let n = s.clients.len();
            s.clients.retain(|c| c.id != id);
            if let Some(p) = s.pending.as_mut().filter(|p| p.client == Some(id)) {
                p.client = None;
            }
            (s.clients.len() != n).then_some(s.clients.len())
        };
        if let Some(n) = left {
            (self.tell)(Event::Clients(n));
        }
    }
    /// A job by its name, short id or full id.
    fn job(&self, name: &str) -> Option<String> {
        let low = name.to_lowercase();
        self.station.jobs().into_iter().find(|(id, n)| {
            let s = short(id);
            name == n || name == s || name == id || low == n.to_lowercase() || low == s.to_lowercase()
        }).map(|j| j.0)
    }
    fn heard(&self, id: Id, line: &str) {
        (self.tell)(Event::Command(line.into()));
        let (cmd, arg) = line.split_once(' ').unwrap_or((line, ""));
        let (cmd, arg) = (cmd.to_uppercase(), vs_core::py::strip(arg));
        match cmd.as_str() {
            "PING" => self.send(id, "PONG"),
            "VERSION" => self.send(id, &format!("VISIONSTATION {PROTOCOL_VERSION}")),
            "STATUS" => self.send(id, if self.station.running() { "BUSY" } else { "READY" }),
            "TRIGGER" | "T" => self.trigger(id, arg),
            "GET" => self.send(id, &self.value(arg)),
            "CODE" => match self.station.code(arg) {
                None => self.send(id, "ERROR barcode checking is off"),
                Some(Ok(code)) => {
                    self.send(id, &format!("CODE OK {code}"));
                    (self.tell)(Event::Code(code));
                }
                Some(Err(why)) => self.send(id, &format!("CODE NG {why}")),
            },
            _ => self.send(id, &format!("ERROR unknown command: {cmd}")),
        }
    }
    fn trigger(&self, id: Id, arg: &str) {
        let mut words: Vec<&str> = arg.split(vs_core::py::is_space).filter(|w| !w.is_empty()).collect();
        let mut arg = arg.to_string();
        let mut suffix = String::new();
        if words.last().is_some_and(|w| w.get(..3).is_some_and(|s| s.eq_ignore_ascii_case("ID="))) {
            let tag = &words.pop().unwrap_or("")[3..];
            arg = words.join(" ");
            if tag.is_empty() || tag.len() > 32 || !tag.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) {
                return self.send(id, "ERROR ID must be 1-32 letters, digits, - _ or .");
            }
            suffix = format!(" ID={tag}");
        }
        if self.station.running() || self.state().pending.is_some() {
            return self.send(id, &format!("BUSY{suffix}"));
        }
        let jobs = if arg.is_empty() {
            self.station.jobs().into_iter().map(|j| j.0).collect()
        } else {
            match self.job(&arg) {
                Some(j) => vec![j],
                None => return self.send(id, &format!("ERROR no job {arg}{suffix}")),
            }
        };
        if jobs.is_empty() {
            return self.send(id, &format!("ERROR no application open{suffix}"));
        }
        if self.station.needs_code() {
            return self.send(id, &format!("ERROR scan the barcode first, or send CODE <barcode>{suffix}"));
        }
        {
            // looked at again with the state held: two clients can trigger at once
            let mut s = self.state();
            if s.pending.is_some() {
                return s.send(id, &format!("BUSY{suffix}"));
            }
            s.pending = Some(Pending { client: Some(id), jobs: jobs.clone(), suffix });
            s.run = Run::default();
        }
        if !self.station.run_once(&jobs) {
            self.state().finish(self.set.broadcast);
        }
    }
    fn value(&self, arg: &str) -> String {
        let parts: Vec<&str> = arg.split('.').collect();
        if parts.len() < 3 {
            return "ERROR use GET <job>.<tool>.<value>".into();
        }
        let res = self.job(parts[0]).and_then(|j| self.station.last(&j)).unwrap_or(Value::Null);
        let Some(tool) = res["tools"].as_array().and_then(|t| t.iter().find(|t| t["tool_id"] == parts[1])) else {
            return format!("ERROR no result for {}.{}", parts[0], parts[1]);
        };
        let key = parts[2..].join(".");
        let from = if matches!(key.as_str(), "status" | "score" | "message") { tool.get(&key) } else { tool["values"].get(&key) };
        match from {
            None | Some(Value::Null | Value::Array(_) | Value::Object(_)) => format!("ERROR no value {arg}"),
            Some(Value::Number(n)) if n.is_f64() => format!("VALUE {}", vs_core::py::g(n.as_f64().unwrap_or(0.0), 6)),
            Some(v) => format!("VALUE {}", vs_core::py::to_str(v)),
        }
    }
    /// One client, until it goes.
    fn serve(&self, id: Id, mut from: TcpStream) {
        let idle = self.set.idle_s;
        let _ = from.set_read_timeout(Some(LISTEN));
        let (mut seen, mut buf, mut part) = (Instant::now(), Vec::new(), vec![0; 65536]);
        while !self.stop.load(Ordering::SeqCst) {
            let asked = Instant::now();
            match from.read(&mut part) {
                Ok(0) => break,
                Ok(n) => {
                    seen = Instant::now();
                    buf.extend(&part[..n]);
                }
                Err(e) if nothing_yet(e.kind(), asked.elapsed()) => {
                    if idle > 0.0 && seen.elapsed().as_secs_f64() > idle {
                        break;
                    }
                    continue;
                }
                Err(_) => break,
            }
            if buf.len() > MAX_LINE && !buf[..=MAX_LINE].contains(&b'\n') {
                // no line in 4 KB: not the protocol, and it must not grow memory
                self.send(id, "ERROR line too long");
                break;
            }
            while let Some(k) = buf.iter().position(|b| *b == b'\n') {
                let raw: Vec<u8> = buf.drain(..=k).take(k).collect();
                if raw.len() > MAX_LINE {
                    self.send(id, "ERROR line too long");
                    continue;
                }
                let text: String = raw.iter().map(|b| if b.is_ascii() { *b as char } else { '\u{fffd}' }).collect();
                let line = vs_core::py::strip(&text);
                if !line.is_empty() {
                    self.heard(id, line);
                }
            }
        }
        // what was sent is still delivered; what it still sends is thrown away
        let _ = from.shutdown(Shutdown::Write);
        let _ = from.set_read_timeout(Some(Duration::from_millis(100)));
        for _ in 0..5 {
            if !matches!(from.read(&mut part), Ok(n) if n > 0) {
                break;
            }
        }
        self.gone(id);
    }
}

impl LineServer {
    /// Listening once this returns. `tell` is called from the server's own
    /// threads.
    pub fn start(set: Settings, station: Arc<dyn Station>, tell: impl Fn(Event) + Send + Sync + 'static) -> Result<LineServer, String> {
        let host = set.host.trim();
        let ip = if host.is_empty() { IpAddr::V4(Ipv4Addr::UNSPECIFIED) } else { host.parse().map_err(|_| format!("not an address: {host}"))? };
        let on = TcpListener::bind(SocketAddr::new(ip, set.port)).map_err(|e| e.to_string())?;
        on.set_nonblocking(true).map_err(|e| e.to_string())?;
        let port = on.local_addr().map_err(|e| e.to_string())?.port();
        let inner = Arc::new(Inner { set, station, tell: Box::new(tell), state: Mutex::default(), stop: AtomicBool::new(false) });
        let i = inner.clone();
        let listener = std::thread::Builder::new().name("line".into()).spawn(move || {
            while !i.stop.load(Ordering::SeqCst) {
                match on.accept() {
                    Ok((s, _)) => accept(&i, s),
                    Err(_) => std::thread::sleep(Duration::from_millis(15)),
                }
            }
        }).map_err(|e| e.to_string())?;
        Ok(LineServer { inner, port, listener: Some(listener) })
    }
    pub fn clients(&self) -> usize {
        self.inner.state().clients.len()
    }
    /// A job was inspected, by whatever started it.
    pub fn result(&self, job: &str, res: &Value) {
        let mut s = self.inner.state();
        put(&mut s.run.results, job, res.clone());
        if s.pending.is_none() {
            // no run asked for by a client: an error of before is history
            // once the job was inspected
            s.run.errors.retain(|e| e.0 != job);
        }
        if self.inner.set.broadcast {
            let line = result_line(job, res);
            for c in s.others(s.pending.as_ref().and_then(|p| p.client)) {
                s.send(c, &line);
            }
        }
    }
    pub fn error(&self, job: &str, why: &str) {
        put(&mut self.inner.state().run.errors, job, why.into());
    }
    /// No job had a picture and the run never began (picture files). A client's
    /// trigger is answered where it came in.
    pub fn no_picture(&self) {
        if self.inner.state().pending.is_none() {
            self.finished();
        }
    }
    /// The run is over.
    pub fn finished(&self) {
        let mut s = self.inner.state();
        if s.pending.is_some() {
            return s.finish(self.inner.set.broadcast);
        }
        // taken even when nothing is told: the next run is not blamed for it
        let run = std::mem::take(&mut s.run);
        // a job without a picture has an error and no result: it counts too, or
        // a controller that only listens lets the part go
        let jobs: Vec<&String> = run.results.iter().map(|r| &r.0).chain(run.errors.iter().map(|e| &e.0).filter(|e| of(&run.results, e).is_none())).collect();
        if self.inner.set.broadcast && !jobs.is_empty() {
            let line = format!("DONE {} {}", verdict(jobs.iter().copied(), &run), jobs.len());
            for c in s.others(None) {
                s.send(c, &line);
            }
        }
    }
}
/// `write_all` waits its time again after every bit that went through: a client
/// that reads slowly held up the line for as long as it liked. macOS does the
/// same inside one write, so a piece is no more than it takes in one go.
fn write_within(to: &mut TcpStream, mut b: &[u8], all: Duration) -> std::io::Result<()> {
    let end = Instant::now() + all;
    while !b.is_empty() {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(ErrorKind::TimedOut.into());
        }
        to.set_write_timeout(Some(left))?;
        match to.write(&b[..b.len().min(2048)]) {
            Ok(0) => return Err(ErrorKind::WriteZero.into()),
            Ok(n) => b = &b[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}
/// A read that ended without data because none came. A dead connection can end
/// it with TimedOut too, but then at once.
fn nothing_yet(kind: ErrorKind, waited: Duration) -> bool {
    match kind {
        ErrorKind::TimedOut => waited >= LISTEN / 2,
        k => matches!(k, ErrorKind::WouldBlock | ErrorKind::Interrupted),
    }
}
fn accept(i: &Arc<Inner>, mut s: TcpStream) {
    let _ = s.set_nonblocking(false);
    let _ = s.set_nodelay(true);
    let _ = s.set_write_timeout(Some(STALLED));
    let ask = socket2::TcpKeepalive::new().with_time(ALIVE_AFTER).with_interval(ALIVE_EVERY);
    let own = socket2::SockRef::from(&s);
    // an older Windows takes no number of times (its own is 10)
    let _ = own.set_tcp_keepalive(&ask.clone().with_retries(ALIVE_TIMES)).or_else(|_| own.set_tcp_keepalive(&ask));
    let (id, n) = {
        let mut st = i.state();
        if st.clients.len() >= i.set.max_clients.max(1) {
            let _ = s.write_all(b"ERROR too many connections\r\n");
            return;
        }
        let Ok(out) = s.try_clone() else { return };
        st.next += 1;
        let id = st.next;
        st.clients.push(Client { id, out });
        (id, st.clients.len())
    };
    (i.tell)(Event::Clients(n));
    let j = i.clone();
    if std::thread::Builder::new().name(format!("line-{id}")).spawn(move || j.serve(id, s)).is_err() {
        i.gone(id);
    }
}
impl Drop for LineServer {
    fn drop(&mut self) {
        self.inner.stop.store(true, Ordering::SeqCst);
        for c in &self.inner.state().clients {
            let _ = c.out.shutdown(Shutdown::Both);
        }
        if let Some(l) = self.listener.take() {
            let _ = l.join();
        }
    }
}
/// A job's result as `RESULT` would tell it, for the window's log.
pub fn describe(job: &str, res: &Map<String, Value>) -> String {
    result_line(job, &Value::Object(res.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Nobody;
    impl Station for Nobody {
        fn jobs(&self) -> Vec<(String, String)> {
            vec![]
        }
        fn running(&self) -> bool {
            false
        }
        fn run_once(&self, _: &[String]) -> bool {
            false
        }
        fn last(&self, _: &str) -> Option<Value> {
            None
        }
        fn code(&self, _: &str) -> Option<Result<String, String>> {
            None
        }
        fn needs_code(&self) -> bool {
            false
        }
    }
    /// A PLC switched off says no goodbye: only the system's own questions to
    /// it find out, and free its place among the `max_clients`.
    #[test]
    fn the_system_asks_whether_a_silent_client_is_still_there() {
        let s = LineServer::start(Settings { port: 0, host: "127.0.0.1".into(), ..Default::default() }, Arc::new(Nobody), |_| {}).unwrap();
        let _c = TcpStream::connect(("127.0.0.1", s.port)).unwrap();
        let end = Instant::now() + Duration::from_secs(3);
        while s.clients() == 0 && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(5));
        }
        let state = s.inner.state();
        let out = socket2::SockRef::from(&state.clients[0].out);
        assert!(out.keepalive().unwrap());
        #[cfg(unix)]
        assert_eq!((out.tcp_keepalive_time().unwrap(), out.tcp_keepalive_interval().unwrap(), out.tcp_keepalive_retries().unwrap()), (ALIVE_AFTER, ALIVE_EVERY, ALIVE_TIMES));
    }
    /// Windows gives one error for "nothing yet" and for "the other side is
    /// dead"; the second comes without the wait.
    #[test]
    fn a_dead_connection_is_not_taken_for_a_quiet_one() {
        for kind in [ErrorKind::WouldBlock, ErrorKind::TimedOut] {
            assert!(nothing_yet(kind, LISTEN));
        }
        assert!(nothing_yet(ErrorKind::Interrupted, Duration::ZERO));
        assert!(!nothing_yet(ErrorKind::TimedOut, Duration::ZERO));
        assert!(!nothing_yet(ErrorKind::ConnectionReset, LISTEN));
    }
    /// It takes a little now and then: every bit must not start the time again
    /// (the line was held up for 44 s).
    #[test]
    fn a_slow_reader_gets_no_more_than_the_time_allowed() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut slow = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let mut to = l.accept().unwrap().0;
        let reader = std::thread::spawn(move || {
            let mut b = vec![0; 200_000];
            while matches!(slow.read(&mut b), Ok(n) if n > 0) {
                std::thread::sleep(Duration::from_millis(150));
            }
        });
        let (long, t) = (vec![b'x'; 64_000_000], Instant::now());
        let e = write_within(&mut to, &long, Duration::from_millis(600)).unwrap_err();
        let held = t.elapsed();
        assert!(matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock), "{e}");
        assert!(held >= Duration::from_millis(500) && held < Duration::from_millis(1500), "held up {held:?}");
        write_within(&mut TcpStream::connect(l.local_addr().unwrap()).unwrap(), b"READY\r\n", STALLED).unwrap();
        to.shutdown(Shutdown::Both).unwrap();
        drop(to);
        reader.join().unwrap();
    }
}
