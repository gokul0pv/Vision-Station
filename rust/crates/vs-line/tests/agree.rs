//! Conversations with the line server, against the Python app's own
//! (tools/record_line.py): what every client received after every step, which
//! runs were asked for, and which connections were closed.
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use vs_line::{Event, LineServer, Settings, Station};

#[derive(Default)]
struct Fake {
    jobs: Vec<(String, String)>,
    starts: bool,
    gate: Option<(bool, bool)>,
    running: Mutex<bool>,
    last: Mutex<HashMap<String, Value>>,
    asked: Mutex<Vec<Vec<String>>>,
}
impl Station for Fake {
    fn jobs(&self) -> Vec<(String, String)> {
        self.jobs.clone()
    }
    fn running(&self) -> bool {
        *self.running.lock().unwrap()
    }
    fn run_once(&self, jobs: &[String]) -> bool {
        self.asked.lock().unwrap().push(jobs.to_vec());
        self.starts
    }
    fn last(&self, job: &str) -> Option<Value> {
        self.last.lock().unwrap().get(job).cloned()
    }
    fn code(&self, t: &str) -> Option<Result<String, String>> {
        self.gate.filter(|g| g.0)?;
        Some(if t.starts_with("FIC") { Ok(t.to_uppercase()) } else { Err(format!("Barcode not good: {}", if t.is_empty() { "empty" } else { t })) })
    }
    fn needs_code(&self) -> bool {
        self.gate == Some((true, false))
    }
}
/// Reads until `want` came, or something else did, or nothing comes.
fn hear(s: &mut TcpStream, want: &str, closes: bool) -> (String, bool) {
    let (mut got, mut b, end) = (String::new(), [0; 65536], Instant::now() + Duration::from_secs(3));
    s.set_read_timeout(Some(Duration::from_millis(3))).unwrap();
    let mut quiet = 0;
    while Instant::now() < end {
        match s.read(&mut b) {
            Ok(0) => return (got, true),
            Ok(n) => {
                got += std::str::from_utf8(&b[..n]).unwrap();
                quiet = 0;
            }
            Err(e) if e.kind() == ErrorKind::ConnectionReset => return (got, true),
            // all came: a moment more for what should not
            Err(_) if got.len() >= want.len() && !closes && quiet > 0 => break,
            Err(_) => quiet += 1,
        }
    }
    (got, false)
}

#[test]
fn same_as_python() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/cases/line.jsonl");
    let rows: Vec<Value> = std::fs::read_to_string(path).expect("run tools/record_line.py").lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let (mut steps, mut lines) = (0, 0);
    for (n, c) in rows.iter().enumerate() {
        let text = |v: &Value| v.as_str().unwrap().to_string();
        let st = Arc::new(Fake {
            jobs: c["jobs"].as_array().unwrap().iter().map(|j| (text(&j[0]), text(&j[1]))).collect(),
            starts: c["starts"] == true, gate: c["gate"].as_array().map(|g| (g[0] == true, g[1] == true)), ..Default::default()
        });
        let set = Settings { port: 0, host: "127.0.0.1".into(), broadcast: c["set"]["broadcast"] == true, max_clients: c["set"]["max_clients"].as_u64().unwrap() as usize, idle_s: 0.0 };
        let server = LineServer::start(set, st.clone(), |_| {}).unwrap();
        let mut clients: BTreeMap<u64, TcpStream> = BTreeMap::new();
        for (k, s) in c["steps"].as_array().unwrap().iter().enumerate() {
            let who = s["client"].as_u64();
            let asked = st.asked.lock().unwrap().len();
            match s["op"].as_str().unwrap() {
                "open" => {
                    clients.insert(who.unwrap(), TcpStream::connect(("127.0.0.1", server.port)).unwrap());
                }
                "say" | "split" => {
                    let b: Vec<u8> = s["bytes"].as_str().unwrap().chars().map(|c| c as u8).collect();
                    clients.get_mut(&who.unwrap()).unwrap().write_all(&b).unwrap();
                }
                "result" => {
                    st.last.lock().unwrap().insert(text(&s["job"]), s["res"].clone());
                    server.result(s["job"].as_str().unwrap(), &s["res"]);
                }
                "error" => server.error(s["job"].as_str().unwrap(), s["why"].as_str().unwrap()),
                "none" => server.no_picture(),
                "finished" => {
                    *st.running.lock().unwrap() = false;
                    server.finished();
                }
                "busy" => *st.running.lock().unwrap() = s["on"] == true,
                _ => drop(clients.remove(&who.unwrap())),
            }
            // nothing to hear back does not mean it was read: wait for its effect
            let end = Instant::now() + Duration::from_secs(3);
            while (server.clients() as u64 != s["clients"].as_u64().unwrap() || st.asked.lock().unwrap().len() < asked + s["asked"].as_array().unwrap().len())
                && Instant::now() < end {
                std::thread::sleep(Duration::from_millis(1));
            }
            let gone: Vec<u64> = s["gone"].as_array().unwrap().iter().map(|g| g.as_u64().unwrap()).collect();
            for id in clients.keys().copied().collect::<Vec<_>>() {
                let mut want = s["got"][id.to_string()].as_str().unwrap_or("");
                if s["op"] == "open" && gone.contains(&id) {
                    // the one difference kept on purpose: Python lets go of the
                    // connection before its own answer is on the way
                    want = "ERROR too many connections\r\n";
                }
                let (got, closed) = hear(clients.get_mut(&id).unwrap(), want, gone.contains(&id));
                assert_eq!(want, got, "conversation {n} step {k} client {id}: {s}");
                assert_eq!(gone.contains(&id), closed, "conversation {n} step {k} client {id} closed: {s}");
                lines += got.lines().count();
                if closed {
                    clients.remove(&id);
                }
            }
            assert_eq!(s["asked"], json!(st.asked.lock().unwrap()[asked..]), "conversation {n} step {k}");
            assert_eq!(s["clients"], server.clients(), "conversation {n} step {k}: {s}");
            steps += 1;
        }
    }
    println!("{} conversations, {steps} steps, {lines} answers, 0 differ", rows.len());
    assert!(lines > 100);
}

fn server(set: Settings) -> (LineServer, Arc<Fake>, Arc<Mutex<Vec<Event>>>) {
    let st = Arc::new(Fake { jobs: vec![("a/b".into(), "B".into())], starts: true, gate: Some((true, true)), ..Default::default() });
    let told: Arc<Mutex<Vec<Event>>> = Arc::default();
    let t = told.clone();
    (LineServer::start(Settings { port: 0, host: "127.0.0.1".into(), ..set }, st.clone(), move |e| t.lock().unwrap().push(e)).unwrap(), st, told)
}
#[test]
fn a_silent_client_is_closed_and_the_window_is_told() {
    let (s, _, told) = server(Settings { idle_s: 0.6, ..Default::default() });
    let mut c = TcpStream::connect(("127.0.0.1", s.port)).unwrap();
    c.write_all(b"CODE FIC9\n").unwrap();
    assert_eq!(hear(&mut c, "CODE OK FIC9\r\n", true), ("CODE OK FIC9\r\n".into(), true));
    let end = Instant::now() + Duration::from_secs(2);
    while s.clients() > 0 && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(*told.lock().unwrap(), [Event::Clients(1), Event::Command("CODE FIC9".into()), Event::Code("FIC9".into()), Event::Clients(0)]);
}
#[test]
fn a_client_that_reads_nothing_does_not_stop_the_line() {
    let (s, _, _) = server(Settings { broadcast: true, ..Default::default() });
    let _deaf = TcpStream::connect(("127.0.0.1", s.port)).unwrap();
    let end = Instant::now() + Duration::from_secs(2);
    while s.clients() < 1 && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(5));
    }
    let big = json!({"verdict": "FAIL", "total_ms": 1.0, "tools": (0..20000).map(|i| json!({"tool_id": format!("tool_{i}"), "status": "fail"})).collect::<Vec<_>>()});
    let t = Instant::now();
    let each: Vec<Duration> = (0..60).map(|_| { let t = Instant::now(); s.result("a/b", &big); t.elapsed() }).collect();
    let mut by_length = each.clone();
    by_length.sort();
    println!("deaf client: all {:?}, longest {:?}, then {:?}", t.elapsed(), by_length[59], by_length[58]);
    // the rest of the time goes into making the 60 long lines
    assert!(by_length[59] < Duration::from_secs(3), "one line held up the others for {:?}, 2 s are allowed", by_length[59]);
    assert!(by_length[58] < Duration::from_secs(1), "waited for it again: {:?}", by_length[58]);
    let end = Instant::now() + Duration::from_secs(2);
    while s.clients() > 0 && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(s.clients(), 0, "it is dropped");
}
#[test]
fn the_port_and_address_are_checked() {
    let (s, st, _) = server(Settings::default());
    let again = LineServer::start(Settings { port: s.port, host: "127.0.0.1".into(), ..Default::default() }, st.clone(), |_| {});
    assert!(again.is_err());
    let port = s.port;
    drop(s);
    assert_eq!(LineServer::start(Settings { host: "line".into(), ..Default::default() }, st.clone(), |_| {}).err().unwrap(), "not an address: line");
    assert!(LineServer::start(Settings { port, host: "127.0.0.1".into(), ..Default::default() }, st, |_| {}).is_ok(), "the port was not let go");
}
/// It was kept for the next run that has a result, which was then told as
/// INCOMPLETE (repaired here and in Python, 24 December 2026).
#[test]
fn an_error_of_an_earlier_run_does_not_spoil_the_next() {
    let (s, _, _) = server(Settings { broadcast: true, ..Default::default() });
    let mut c = TcpStream::connect(("127.0.0.1", s.port)).unwrap();
    c.write_all(b"PING\n").unwrap();
    assert_eq!(hear(&mut c, "PONG\r\n", false).0, "PONG\r\n");
    s.error("a/b", "no picture");
    s.finished();
    s.result("a/b", &json!({"verdict": "PASS", "total_ms": 5.0, "tools": []}));
    s.finished();
    let want = "DONE INCOMPLETE 1\r\nRESULT b PASS 5 -\r\nDONE PASS 1\r\n";
    assert_eq!(hear(&mut c, want, false).0, want);
}
/// A run without a camera ends without `finished` when it had no picture: the
/// job's own good result later is what counts.
#[test]
fn a_good_result_replaces_the_jobs_earlier_error() {
    let (s, _, _) = server(Settings { broadcast: true, ..Default::default() });
    let mut c = TcpStream::connect(("127.0.0.1", s.port)).unwrap();
    c.write_all(b"PING\n").unwrap();
    assert_eq!(hear(&mut c, "PONG\r\n", false).0, "PONG\r\n");
    s.error("a/b", "no images in C:/parts");
    s.result("a/b", &json!({"verdict": "PASS", "total_ms": 5.0, "tools": []}));
    s.finished();
    let want = "RESULT b PASS 5 -\r\nDONE PASS 1\r\n";
    assert_eq!(hear(&mut c, want, false).0, want);
    // an error after the result still counts
    s.result("a/b", &json!({"verdict": "PASS", "total_ms": 5.0, "tools": []}));
    s.error("a/b", "stopped");
    s.finished();
    let want = "RESULT b PASS 5 -\r\nDONE INCOMPLETE 1\r\n";
    assert_eq!(hear(&mut c, want, false).0, want);
}
/// Told as DONE PASS 1 before: a controller that only listens let the part go
/// (repaired here and in Python).
#[test]
fn a_job_without_a_picture_makes_the_run_incomplete() {
    let (s, _, _) = server(Settings { broadcast: true, ..Default::default() });
    let mut c = TcpStream::connect(("127.0.0.1", s.port)).unwrap();
    c.write_all(b"PING\n").unwrap();
    assert_eq!(hear(&mut c, "PONG\r\n", false).0, "PONG\r\n");
    let good = json!({"verdict": "PASS", "total_ms": 5.0, "tools": []});
    for error_first in [true, false] {
        if error_first {
            s.error("a/c", "no picture");
        }
        s.result("a/b", &good);
        if !error_first {
            s.error("a/c", "no picture");
        }
        s.finished();
        let want = "RESULT b PASS 5 -\r\nDONE INCOMPLETE 2\r\n";
        assert_eq!(hear(&mut c, want, false).0, want);
    }
    s.error("a/b", "no picture");
    s.error("a/c", "no picture");
    s.no_picture();
    s.no_picture();                                              // nothing left to say
    s.result("a/b", &good);
    s.finished();
    let want = "DONE INCOMPLETE 2\r\nRESULT b PASS 5 -\r\nDONE PASS 1\r\n";
    assert_eq!(hear(&mut c, want, false).0, want);
}
