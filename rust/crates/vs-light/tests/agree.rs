//! The light, the scanner and the firewall rule against the Python app's own
//! (tools/record_light.py, into .check/light): every byte sent and every wait
//! at the same moment, every level, state and message.
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use vs_core::py::Dict;
use vs_cv::Mat;
use vs_engine::light_tuning::Judge;
use vs_light::fake::{tape_opener, Call, Tape};
use vs_light::level::{clip_limit, headroom, measure, next_level, target_of, Measure, Search};
use vs_light::light::{self, frame, parse_read, Env};
use vs_light::reader::{printable, Names, Outside};
use vs_light::scanner::Typed;
use vs_light::*;

/// Where Python found its networks when ai.jsonl was recorded.
fn networks() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let top = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).canonicalize().unwrap();
        let home = std::env::var_os("VS_PARTS_CASES").map_or_else(|| top.join(".check/parts"), PathBuf::from).join("pieces/home");
        for (k, v) in [("VS_HOME", home.clone()), ("VS_BACKBONE", home.join("backbone.onnx")), ("VS_PART_MODEL", home.join("models/parts/parts_general.onnx")),
                       ("VS_OCR_MODELS", top.join("models/ocr")), ("VS_DEVICE", "CPU".into())] {
            std::env::set_var(k, v);
        }
    });
}
fn rows(file: &str) -> Vec<Value> {
    networks();
    let dir = std::env::var_os("VS_LIGHT_CASES").map_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.check/light")), PathBuf::from);
    let text = std::fs::read_to_string(dir.join(file)).expect("run tools/record_light.py");
    text.lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}
/// What differs, counted, the first few shown.
#[derive(Default)]
struct Diff {
    n: usize,
    bad: usize,
}
impl Diff {
    fn same(&mut self, what: impl Fn() -> String, rust: Value, python: &Value) -> bool {
        self.n += 1;
        let ok = alike(&rust, python);
        if !ok {
            self.bad += 1;
            if self.bad <= 8 {
                println!("   {}\n     rust   {rust}\n     python {python}", what());
            }
        }
        ok
    }
    fn end(self, name: &str) {
        println!("== {name}: {} compared, {} differ", self.n, self.bad);
        assert!(self.n > 0 && self.bad == 0);
    }
}
fn alike(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => (x.as_f64().unwrap() - y.as_f64().unwrap()).abs() < 1e-9,
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(a, b)| alike(a, b)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| alike(v, w))),
        _ => a == b,
    }
}
fn s(v: &Value) -> String {
    v.as_str().unwrap_or_else(|| panic!("text: {v}")).into()
}
fn i(v: &Value) -> i64 {
    v.as_i64().unwrap_or_else(|| panic!("whole number: {v}"))
}
fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("number: {v}"))
}
fn list(v: &Value) -> &Vec<Value> {
    v.as_array().unwrap_or_else(|| panic!("list: {v}"))
}
fn names(v: &Value) -> Vec<String> {
    list(v).iter().map(s).collect()
}
fn latin(v: &Value) -> Vec<u8> {
    v.as_str().unwrap().chars().map(|c| c as u8).collect()
}
fn picture(v: &Value) -> Mat {
    let d: Vec<usize> = list(&v[0]).iter().map(|x| i(x) as usize).collect();
    let (mut out, mut acc, mut bits) = (vec![], 0u32, 0);
    for c in v[1].as_str().unwrap().bytes().filter(|c| *c != b'=') {
        let k = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".iter().position(|x| *x == c).unwrap();
        (acc, bits) = (acc << 6 | k as u32, bits + 6);
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Mat::from_slice(d[0], d[1], *d.get(2).unwrap_or(&1), &out)
}
fn shot(base: &Mat, drive: f64) -> Mat {
    let px: Vec<u8> = base.to_vec::<u8>().iter().map(|v| (*v as f64 * drive).min(255.0) as u8).collect();
    Mat::from_slice(base.rows(), base.cols(), base.channels(), &px)
}
fn tape(v: &Value, clock: &Arc<FakeClock>, runs: bool) -> Arc<Tape> {
    let mut calls = VecDeque::new();
    for c in list(v) {
        let answer = if c[3].is_null() { Ok(latin(&c[2])) } else { Err(s(&c[3])) };
        for k in 0..i(&c[5]) {
            calls.push_back(Call { at: f(&c[0]) + k as f64 * f(&c[4]), what: s(&c[1]), answer: answer.clone(), seconds: f(&c[4]) });
        }
    }
    Arc::new(Tape { calls: Mutex::new(calls), clock: clock.clone(), runs, wrong: Mutex::new(None) })
}
fn tape_ends(d: &mut Diff, n: usize, t: &Tape) {
    let wrong = t.wrong.lock().unwrap().clone();
    d.same(|| format!("session {n}: the port"), json!([wrong, t.calls.lock().unwrap().len()]), &json!([null, 0]));
}
fn pair(m: Measure) -> Value {
    json!([m.mean, m.clipped])
}

#[test]
fn rules() {
    let mut d = Diff::default();
    for r in rows("rules.jsonl") {
        let a = &r["args"];
        let kind = s(&r["kind"]);
        let got = match kind.as_str() {
            "frame" => json!(frame(s(&a[0]).chars().next().unwrap(), i(&a[1]), i(&a[2]))),
            "parse" => {
                let v = json!(parse_read(&latin(&r["reply"]), '4', i(&r["channel"])));
                // here Python stops with a ValueError; Rust calls it garbled
                if r["out"] == "stops" && v.is_null() { json!("stops") } else { v }
            }
            "next" => json!(next_level(i(&a[0]), Measure { mean: f(&a[1]), clipped: f(&a[2]) }, f(&a[3]), f(&a[4]), a[5].as_f64())),
            "ports" => {
                let mut n = names(&r["names"]);
                n.sort_by_cached_key(|n| port::port_order(n));
                json!(n)
            }
            "measure" => {
                let p = picture(&r["picture"]);
                let m = measure(&p).unwrap();
                let cfg = r["cfg"].as_object().unwrap();
                let from = (r["reference"] == true).then_some(m);
                d.same(|| format!("target {cfg:?}"), json!([target_of(cfg, from), clip_limit(cfg, from)]), &json!([r["target"], r["limit"]]));
                let room: Vec<f64> = list(&r["limits"]).iter().map(|l| headroom(&p, f(l))).collect();
                d.same(|| "headroom".into(), json!(room), &r["room"]);
                pair(m)
            }
            "load" => {
                let cfg = light::load(r["raw"].as_str());
                d.same(|| format!("load {}", r["raw"]), Value::Object(cfg.clone()), &r["cfg"]);
                d.same(|| "key".into(), json!(light::SETTINGS_KEY), &r["key"]);
                d.same(|| "text".into(), json!(light::dump(&cfg)), &r["text"]);
                continue;
            }
            "lines" => {
                let mut l = Lines::default();
                for st in list(&r["steps"]) {
                    let got = l.feed(&latin(&st[0]));
                    let ok: Vec<bool> = got.iter().map(|x| printable(x)).collect();
                    d.same(|| format!("lines {}", st[0]), json!([got, ok]), &json!([st[1], st[2]]));
                }
                continue;
            }
            "same" => {
                let h = SameBoard::default();
                for st in list(&r["steps"]) {
                    let c = s(&st[1]);
                    let got = match s(&st[0]).as_str() {
                        "board" => { h.hold(&c, true); Value::Null }
                        "beside" => { h.hold(&c, false); Value::Null }
                        "release" => { h.release(); Value::Null }
                        "new" => json!(h.is_new(&c)),
                        _ => json!(h.first_repeat()),
                    };
                    d.same(|| format!("held {st}"), json!([got, h.last()]), &json!([st[2], st[3]]));
                }
                continue;
            }
            "find" => {
                let t = tape(&r["tape"], &FakeClock::new(100.0), false);
                let got = json!(light::find_port(Some(&names(&r["ports"])), &tape_opener(&t)));
                tape_ends(&mut d, 0, &t);
                got
            }
            "hand" => {
                let mut t = Typed::default();
                for st in list(&r["steps"]) {
                    let got: Vec<String> = if st[0].is_null() { t.idle().into_iter().collect() } else { t.feed(&latin(&st[0])) };
                    d.same(|| format!("hand {}", st[0]), json!(got.iter().map(|c| json!(["code", c])).collect::<Vec<_>>()), &st[1]);
                }
                hand_opens(&mut d, &r);
                continue;
            }
            "firewall" => {
                firewall_rule(&mut d, &r);
                continue;
            }
            "words" => {
                d.same(|| "explanation".into(), json!(firewall::EXPLANATION), &r["explanation"]);
                continue;
            }
            k => panic!("{k}"),
        };
        d.same(|| format!("{kind} {}", r["args"]), got, &r["out"]);
    }
    d.end("rules");
}
fn hand_opens(d: &mut Diff, r: &Value) {
    struct Quiet;
    impl Port for Quiet {
        fn write(&mut self, _: &[u8]) -> std::io::Result<()> {
            Ok(())
        }
        fn read(&mut self, _: usize) -> std::io::Result<Vec<u8>> {
            Err(std::io::Error::other("gone"))
        }
        fn reset_input(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let (told, how) = (Arc::new(Mutex::new(vec![])), Arc::new(Mutex::new(Value::Null)));
    let (t, h, opens) = (told.clone(), how.clone(), r["ok"] == true);
    let opener: Opener = Arc::new(move |s| {
        *h.lock().unwrap() = json!({"name": s.name, "baud": s.baud, "parity": s.parity});
        if opens { Ok(Box::new(Quiet) as Box<dyn Port>) } else { Err("Access denied".into()) }
    });
    let tell = Arc::new(move |e| t.lock().unwrap().push(match e {
        ScanEvent::Error(e) => json!(["error", e]),
        e => json!(format!("{e:?}")),
    }));
    let sc = SerialScanner::new(tell, Outside { opener, ..Default::default() });
    let ok = sc.open("COM3", r["how"]["baud"].as_i64().unwrap_or(9600), &s(&r["parity"]));
    d.same(|| "hand scanner opens".into(), json!([ok, sc.port(), told.lock().unwrap().clone()]), &json!([opens, opens.then_some("COM3"), r["error"]]));
    if opens {
        d.same(|| "how it opens".into(), how.lock().unwrap().clone(), &r["how"]);
    }
}
fn firewall_rule(d: &mut Diff, r: &Value) {
    struct Pc(bool, Option<i32>, bool, Mutex<Vec<Value>>, Mutex<Vec<Value>>);
    impl firewall::System for Pc {
        fn windows(&self) -> bool {
            self.0
        }
        fn run(&self, p: &str, a: &[String]) -> Option<i32> {
            self.3.lock().unwrap().push(json!([p].into_iter().chain(a.iter().map(String::as_str)).collect::<Vec<_>>()));
            self.1
        }
        fn elevated(&self, p: &str, a: &str, ms: u32) -> bool {
            self.4.lock().unwrap().push(json!(["runas", p, a, 0, 64]));
            if self.2 {
                self.4.lock().unwrap().push(json!(ms));
            }
            self.2
        }
    }
    let prog = s(&r["prog"]);
    let pc = Pc(r["windows"] == true, r["code"].as_i64().map(|c| c as i32), r["agrees"] == true, Default::default(), Default::default());
    let p = std::path::Path::new(&prog);
    let got = json!([firewall::rule_name(&prog), firewall::has_rule_on(&pc, Some(p)), firewall::allow_on(&pc, Some(p), 60.0)]);
    let calls = json!([*pc.3.lock().unwrap(), *pc.4.lock().unwrap()]);
    d.same(|| format!("firewall {prog}"), json!([got, calls]), &json!([[r["name"], r["has"], r["allow"]], [r["ran"], r["raised"]]]));
}

type Told = Arc<Mutex<Vec<Value>>>;
fn take(t: &Told) -> Value {
    json!(std::mem::take(&mut *t.lock().unwrap()))
}
/// `grabs`: how bright the camera's pictures were in Python, None where none came.
fn light_step(l: &Arc<Light>, clock: &FakeClock, st: &Value, base: &Mat, reference: &Mat) -> (Result<Value, String>, Value, Value) {
    let (a, name) = (&st["args"], s(&st["what"]));
    let mut left: VecDeque<Option<f64>> = list(&st["grabs"]).iter().map(Value::as_f64).collect();
    let (total, taken) = (left.len(), std::cell::Cell::new(0));
    // Python stopped after its last picture, unless it had come to an end
    let stop_at = st["stop_at"].as_u64().map_or(99, |v| v as usize);
    let stop = || taken.get() >= stop_at;
    let mut grab = || {
        taken.set(taken.get() + 1);
        assert!(taken.get() <= total, "more pictures than Python took");
        left.pop_front().flatten().map(|g| shot(base, g))
    };
    let (mut said, mut exposures) = (vec![], vec![]);
    let from = |v: &Value| (*v == true).then_some(reference);
    let out = match name.as_str() {
        "configure" => { l.configure(a[0].as_object().unwrap()); Ok(Value::Null) }
        "hold" => Ok(json!(l.hold(&s(&a[0])))),
        "release" => { l.release(&s(&a[0])); Ok(Value::Null) }
        "settle" => Ok(json!(l.settle())),
        "wait" => { clock.sleep(f(&a[0])); Ok(Value::Null) }
        "send" => Ok(json!(l.send_level(i(&a[0])))),
        "set" => Ok(json!(l.set_level(i(&a[0])))),
        "job" => Ok(json!(l.use_job_level(&s(&a[0]), a[1].as_i64()))),
        "level" => Ok(json!(l.job_level(&s(&a[0]), a[1].as_i64()))),
        "forget" => { l.forget_job(&s(&a[0])); Ok(Value::Null) }
        "channel" => Ok(json!(l.set_channel(i(&a[0]), i(&a[1])))),
        "step" => Ok(json!(list(&a[0]).iter().map(|g| l.auto_step(&shot(base, f(g)), from(&a[1]), a[2].as_str(), a[3].as_i64())).collect::<Vec<_>>())),
        "adjust" | "match" => {
            let mut progress = |i: usize, n: usize, lv: i64, m: Measure| said.push(json!([i, n, lv, m.mean, m.clipped]));
            let mut sr = Search { grab: &mut grab, progress: &mut progress, stop: &stop };
            if name == "match" {
                l.match_reference(from(&a[0]), &mut sr).map(|v| json!(v))
            } else {
                l.adjust_now(from(&a[0]), &mut sr).map(|r| json!([r.level, r.measure.mean, r.measure.clipped, r.tries.iter().map(|t| json!([t.0, t.1.mean, t.1.clipped])).collect::<Vec<_>>()]))
            }
        }
        "tune" => {
            let mut progress = |i: usize, n: usize, t: &vs_engine::light_tuning::Try| said.push(json!([i, n, t.level, t.mean, t.clip]));
            let mut set = |v: f64| { exposures.push(v); Ok(()) };
            let mut j = Judge { grab: &mut grab, ai: None, progress: &mut progress, stop: &stop };
            l.tune(&mut j, a[0].as_f64().map(|b| (&mut set as &mut dyn FnMut(f64) -> _, b))).map(|c| json!([c.level, c.exposure_ms, c.tries.len(), c.best.score])).map_err(|e| e.msg)
        }
        "tune_ai" => {
            let mut progress = |i: usize, n: usize, t: &vs_engine::light_tuning::Try| said.push(json!([i, n, t.level, t.mean, t.clip, t.parts, t.parts_found, t.text]));
            let mut set = |v: f64| { exposures.push(v); Ok(()) };
            l.tune_with_ai(&mut grab, &mut progress, &stop, a[0].as_f64().map(|b| (&mut set as &mut dyn FnMut(f64) -> _, b))).map(|mut c| {
                c.seconds = 7.0;
                let tries: Vec<Value> = c.tries.iter().map(|t| json!([t.level, t.parts, t.parts_found, t.text, t.score])).collect();
                json!([c.level, c.exposure_ms, c.ai, c.describe(), c.best.score, tries])
            }).map_err(|e| e.msg)
        }
        "test" => l.test(a[0] == true).map(|_| Value::Null).map_err(|e| e.0),
        "read" => l.read().map(|r| json!(r)).map_err(|e| e.0),
        "shutdown" => { l.shutdown(); Ok(Value::Null) }
        k => panic!("{k}"),
    };
    assert_eq!(taken.get(), total, "fewer pictures than Python took");
    (out, json!(said), json!(exposures))
}
#[test]
fn light_sessions() {
    sessions("light.jsonl", "light");
}
/// Teach pictures judged by the program's own networks too.
#[test]
fn tuned_with_the_ai() {
    sessions("ai.jsonl", "light tuned with the AI");
}
fn sessions(file: &str, name: &str) {
    let mut d = Diff::default();
    for (n, r) in rows(file).iter().enumerate() {
        let clock = FakeClock::new(100.0);
        let t = tape(&r["tape"], &clock, false);
        let (changes, saved, log) = (Told::default(), Told::default(), Told::default());
        let g = log.clone();
        let env = Env { opener: tape_opener(&t), clock: clock.clone(), log: Arc::new(move |m| if !m.starts_with("start ") { g.lock().unwrap().push(json!(m)) }) };
        let l = Light::with(env);
        let (c, v) = (changes.clone(), saved.clone());
        l.listen(move |e| match e {
            LightEvent::Changed { on, error } => c.lock().unwrap().push(json!([on, error])),
            LightEvent::Level { level, cfg } => v.lock().unwrap().push(json!([level, cfg])),
        });
        let (base, reference) = (picture(&r["base"]), picture(&r["ref"]));
        for (k, st) in list(&r["steps"]).iter().enumerate() {
            let (out, said, exposures) = light_step(&l, &clock, st, &base, &reference);
            let at = |what: &str| format!("session {n} step {k} {} {}: {what}", st["what"], st["args"]);
            let (out, err) = out.map_or_else(|e| (Value::Null, json!(e)), |v| (v, Value::Null));
            let state = json!([l.is_on(), l.lit(), l.sent_level(), l.error(), l.found(), l.connected(), l.enabled(), l.wanted(), l.level_now(), l.level(), l.channels()]);
            let ok = [d.same(|| at("answer"), json!([out, err]), &json!([st["out"], st["err"]])),
                d.same(|| at("progress"), json!([said, exposures]), &json!([st["said"], st["exposures"]])),
                d.same(|| at("changes"), take(&changes), &st["changes"]),
                d.same(|| at("saved"), take(&saved), &st["saved"]),
                d.same(|| at("log"), take(&log), &st["log"]),
                d.same(|| at("state"), state, &st["state"]),
                d.same(|| at("settings"), Value::Object(l.cfg()), &st["cfg"]),
                d.same(|| at("time"), json!(clock.now()), &st["now"])];
            if ok.contains(&false) {
                break;
            }
        }
        tape_ends(&mut d, n, &t);
    }
    d.end(name);
}

fn dict(v: &Value) -> Dict {
    v.as_object().unwrap().clone()
}
#[test]
fn reader_sessions() {
    let mut d = Diff::default();
    let mut kinds = std::collections::BTreeMap::<String, usize>::new();
    for (n, r) in rows("reader.jsonl").iter().enumerate() {
        let clock = FakeClock::new(100.0);
        let t = tape(&r["tape"], &clock, true);
        let told = Told::default();
        let answers = Mutex::new(names(&r["answers"]).into_iter().collect::<VecDeque<_>>());
        let (ports, skip) = (Arc::new(Mutex::new(vec![])), Arc::new(Mutex::new(vec![])));
        let of = |m: &Arc<Mutex<Vec<String>>>| -> Names { let m = m.clone(); Arc::new(move || m.lock().unwrap().clone()) };
        let me: Arc<Mutex<std::sync::Weak<AutoScanner>>> = Default::default();
        let (to, c, m) = (told.clone(), clock.clone(), me.clone());
        let tell = Arc::new(move |e: ScanEvent| {
            let say = |k: &str, v: Value| to.lock().unwrap().push(json!([c.now(), k, v]));
            match e {
                ScanEvent::Held(x) => say("held", json!(x)),
                ScanEvent::State(st, x) => say(st.name(), json!(x)),
                ScanEvent::Found(f) => say("found", f.json()),
                ScanEvent::Error(x) => say("?", json!(x)),
                ScanEvent::Code(x) => {
                    say("code", json!(x));
                    let sc = m.lock().unwrap().upgrade().unwrap();
                    match answers.lock().unwrap().pop_front().as_deref() {
                        Some("take") => sc.hold(&x, true),
                        Some("beside") => sc.hold(&x, false),
                        Some("busy") => { sc.hold(&x, true); sc.arm(false) }
                        _ => {}
                    }
                }
            }
        });
        let sc = AutoScanner::new(tell, Outside { opener: tape_opener(&t), ports: of(&ports), clock: clock.clone() });
        *me.lock().unwrap() = Arc::downgrade(&sc);
        for (k, run) in list(&r["runs"]).iter().enumerate() {
            (*ports.lock().unwrap(), *skip.lock().unwrap()) = (names(&run["ports"]), names(&run["skip"]));
            let reader = sc.prepare(&dict(&run["cfg"]), of(&skip));
            d.same(|| format!("session {n} run {k}: order"), json!(reader.candidates().iter().map(Found::json).collect::<Vec<_>>()), &run["order"]);
            let looks = Told::default();
            let mut due = vec![];
            for e in list(&run["script"]) {
                let (sc, ports, skip, looks, c, e) = (sc.clone(), ports.clone(), skip.clone(), looks.clone(), clock.clone(), e.clone());
                let at = f(&e[0]);
                due.push(clock.at(at, Box::new(move || {
                    let (Some(rd), a) = (sc.reader(), &e[2]) else { return };
                    match s(&e[1]).as_str() {
                        "arm" => sc.arm(*a == true),
                        "hold" => sc.hold(&s(&a[0]), a[1] == true),
                        "release" => sc.release(),
                        "ports" => *ports.lock().unwrap() = names(a),
                        "skip" => *skip.lock().unwrap() = names(a),
                        "update" => rd.update(&dict(a)),
                        _ => sc.stop(),
                    }
                    let (st, text) = sc.state();
                    looks.lock().unwrap().push(json!([c.now(), [st.name(), text], sc.port(), sc.armed(), sc.held_code(), sc.describe()]));
                })));
            }
            reader.run_here();
            due.iter().for_each(|x| x.set());
            d.same(|| format!("session {n} run {k}: looks"), take(&looks), &run["looks"]);
            d.same(|| format!("session {n} run {k}: end"), json!([sc.held_code(), clock.now()]), &json!([run["held"], run["end"]]));
        }
        for e in list(&r["told"]) {
            *kinds.entry(s(&e[1])).or_default() += 1;
        }
        d.same(|| format!("session {n}: told"), take(&told), &r["told"]);
        tape_ends(&mut d, n, &t);
    }
    println!("   told: {kinds:?}");
    d.end("reader");
}
