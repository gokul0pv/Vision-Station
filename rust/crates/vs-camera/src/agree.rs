//! Against the Python app's own camera code (tools/record_camera.py): the same
//! values written to the camera in the same order, the same answers, words
//! and states.
use crate::device::*;
use crate::fake::*;
use crate::thread::CameraThread;
use crate::*;
use serde_json::{json, Value as Json};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};
use vs_cv::Mat;

/// The recorder's clock: one thread runs at a time, the one whose sleep ends first.
#[derive(Default)]
struct Turns {
    s: Mutex<Order>,
    cv: Condvar,
}
#[derive(Default)]
struct Order {
    us: i64,
    wake: BTreeMap<u64, i64>,
    at: u64,
    next: u64,
}
thread_local!(static ME: Cell<u64> = const { Cell::new(0) });
impl Turns {
    fn new() -> Arc<Self> {
        let t = Turns::default();
        t.s.lock().unwrap().wake.insert(0, 0);
        Arc::new(t)
    }
    fn go(&self, s: &mut Order) {
        let (&t, &w) = s.wake.iter().min_by_key(|(t, w)| (**w, **t)).unwrap();
        (s.us, s.at) = (s.us.max(w), t);
        self.cv.notify_all();
    }
}
impl Clock for Turns {
    fn now(&self) -> f64 {
        self.s.lock().unwrap().us as f64 / 1e6
    }
    fn sleep(&self, seconds: f64) {
        let me = ME.get();
        let mut s = self.s.lock().unwrap();
        let end = s.us + (seconds * 1e6).round_ties_even() as i64;
        s.wake.insert(me, end);
        self.go(&mut s);
        drop(self.cv.wait_while(s, |s| s.at != me).unwrap());
    }
    fn starting(&self) -> u64 {
        let mut s = self.s.lock().unwrap();
        s.next += 1;
        let (id, us) = (s.next, s.us);
        s.wake.insert(id, us);
        id
    }
    fn begins(&self, id: u64) {
        ME.set(id);
        drop(self.cv.wait_while(self.s.lock().unwrap(), |s| s.at != id).unwrap());
    }
    fn ends(&self) {
        let mut s = self.s.lock().unwrap();
        s.wake.remove(&ME.get());
        self.go(&mut s);
    }
}

fn value(v: &Json) -> Value {
    match v {
        Json::Bool(b) => (*b).into(),
        Json::Number(n) if n.is_f64() => n.as_f64().unwrap().into(),
        Json::Number(n) => n.as_i64().unwrap().into(),
        v => v.as_str().unwrap().into(),
    }
}
fn nodes(v: &Json) -> Vec<(String, FakeNode)> {
    let some = |v: &Json| (!v.is_null()).then(|| value(v));
    list(v).iter().map(|n| {
        let d = &n[1];
        (text(&n[0]), FakeNode {
            value: value(&d["value"]), min: some(&d["min"]), max: some(&d["max"]), step: d["step"].as_i64(), options: list(&d["options"]).iter().map(text).collect(),
            writable: d["writable"] == true, readable: d["readable"] == true, refuses: list(&d["refuses"]).iter().map(value).collect(),
        })
    }).collect()
}
fn list(v: &Json) -> &[Json] {
    v.as_array().map_or(&[], |a| a)
}
fn text(v: &Json) -> String {
    v.as_str().unwrap_or_else(|| panic!("text: {v}")).to_string()
}
fn painted(us: f64, gain: f64, n: u64) -> Mat {
    let mut m = Mat::full(6, 9, [(us / 1000.0).min(255.0) as u8, (gain as i64).rem_euclid(256) as u8, (n % 256) as u8]);
    m.row_mut::<u8>(0)[..3].fill(9);
    m
}
fn change(b: &mut Behaviour, d: &Json) {
    for (k, v) in d.as_object().unwrap() {
        let yes = v == true;
        let num = v.as_f64().unwrap_or(0.0);
        match k.as_str() {
            "hidden" => b.hidden = yes,
            "removed" => b.removed = yes,
            "stalled" => b.stalled = yes,
            "silent" => b.silent = yes,
            "fail_opens" => b.fail_opens = num as u32,
            "fail_every" => b.fail_every = num as u64,
            "pipeline_depth" => b.pipeline_depth = num as usize,
            "open_delay_s" => b.open_delay_s = num,
            "period_s" => b.period_s = num,
            "open_error" => b.open_error = text(v),
            "frame_error" => b.frame_error = text(v),
            "grab_error" => b.grab_error = v.as_str().map(String::from),
            k => panic!("{k}"),
        }
    }
}
fn device(spec: &Json) -> FakeDevice {
    let d = FakeDevice::new(Family::Minimal);
    let i = |k: &str| text(&spec["info"][k]);
    d.with(|b| {
        b.info = DeviceInfo { vendor: i("vendor"), model: i("model"), serial: i("serial"), ip: i("ip"), class: i("class"), name: i("name") };
        (b.nodes, b.transport) = (nodes(&spec["nodes"]), nodes(&spec["transport"]));
        change(b, &spec["behaviour"]);
    });
    d.paint(|s| painted(s.exposure_us, s.gain, s.number));
    d
}
/// What was done to the camera since the last time.
fn done(d: &FakeDevice) -> Json {
    d.with(|b| b.log.drain(..).map(|(what, v)| json!([what, v.map(|v| v.json())])).collect())
}
fn seen(m: &Mat) -> Json {
    let sum = m.to_vec::<u8>().iter().enumerate().fold(0u64, |s, (i, b)| s + *b as u64 * (i as u64 % 65521 + 1));
    json!([m.rows(), m.cols(), sum % 4294967291])
}
fn noise(seed: u64, n: usize) -> Vec<u8> {
    (0..n as u64).map(|i| {
        let mut x = (i + seed * 1000003).wrapping_mul(0x9E3779B97F4A7C15);
        x ^= x >> 31;
        (x.wrapping_mul(0xBF58476D1CE4E5B9) >> 40) as u8
    }).collect()
}
fn set(v: &Json) -> CameraSettings {
    CameraSettings::from_dict(v.as_object().unwrap())
}
/// Python's words where this program, which has no pypylon, says another thing.
fn ours(v: &Json) -> Json {
    let t = v.to_string().replace("camera driver (pypylon) did not load", "camera driver (pylon) did not load")
        .replace("Reinstall it with pip install --force-reinstall pypylon; the packaged application carries its own copy.", "Install the Basler pylon software from baslerweb.com.");
    serde_json::from_str(&t).unwrap()
}
/// Equal, a whole number and the same with a point being one (settings only).
fn like(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Number(x), Json::Number(y)) => x.as_f64() == y.as_f64(),
        (Json::Array(x), Json::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(a, b)| like(a, b)),
        (Json::Object(x), Json::Object(y)) => x.len() == y.len() && x.iter().zip(y).all(|((k, a), (l, b))| k == l && like(a, b)),
        _ => a == b,
    }
}
fn answer<T>(r: Result<T>, f: impl FnOnce(T) -> Json) -> (Json, Json) {
    match r {
        Ok(v) => (f(v), Json::Null),
        Err(e) => (Json::Null, json!(e.0)),
    }
}

fn settings(c: &Json) -> std::result::Result<(), String> {
    let (a, b) = (set(&c["a"]), set(&c["b"]));
    // what Python keeps as it came and only reads as nothing: "", null
    let mut want = c["out"].clone();
    for (k, v) in want.as_object_mut().unwrap() {
        match k.as_str() {
            "gamma" | "black_level" | "roi" if v == "" => *v = Json::Null,
            "frame_rate" if v.is_null() => *v = json!(0),
            "roi" => if let Some(a) = v.as_array_mut() { a.iter_mut().for_each(|x| *x = json!(x.as_f64().unwrap() as i64)) },
            _ => {}
        }
    }
    check("dict", &want, &Json::Object(a.to_dict()), like)?;
    check("again", &json!(true), &json!(set(&Json::Object(a.to_dict())) == a), like)?;
    // "" and null are two values for Python: it restarts, this need not
    let blank = |v: &Json| ["roi", "pixel_format"].iter().any(|k| v[*k] == "" || v[*k].is_null());
    if c["same"] != (a.structural_key() == b.structural_key()) && !blank(&c["a"]) && !blank(&c["b"]) {
        return Err(format!("structural key: {c}"));
    }
    Ok(())
}
fn check(what: &str, want: &Json, got: &Json, same: impl Fn(&Json, &Json) -> bool) -> std::result::Result<(), String> {
    if same(want, got) { Ok(()) } else { Err(format!("{what}\n  python {want}\n  rust   {got}")) }
}
fn strictly(what: &str, want: &Json, got: &Json) -> std::result::Result<(), String> {
    check(what, want, got, |a, b| a == b)
}

fn turn(c: &Json) -> std::result::Result<(), String> {
    let n = |k: &str| c[k].as_u64().unwrap() as usize;
    let m = Mat::from_slice(n("h"), n("w"), n("c"), &noise(c["seed"].as_u64().unwrap(), n("h") * n("w") * n("c")));
    let a = c["angle"].as_f64().unwrap();
    strictly("code", &json!([c["code"], c["sensor"]]), &json!([turn_code(a, false), turn_code(a, true)]))?;
    strictly("picture", &c["out"], &seen(&rotate_frame(&m, a).unwrap()))
}
fn white(c: &Json) -> std::result::Result<(), String> {
    let n = |k: &str| c[k].as_u64().unwrap() as usize;
    let of = |k: &str, i: usize| c[k][i].as_u64().unwrap();
    let px: Vec<u8> = noise(c["seed"].as_u64().unwrap(), n("h") * n("w") * 3).iter().enumerate()
        .map(|(i, v)| (of("lo", i % 3) + (*v as u64 * of("span", i % 3) >> 8)).min(255) as u8).collect();
    let got = white_patch(&Mat::from_slice(n("h"), n("w"), 3, &px));
    strictly("white", &c["out"], &got.map_or(Json::Null, |w| json!([w.mean, w.clipped])))
}

/// The recorder's camera on a card (above) and a board (below).
struct Card<'a> {
    c: &'a Json,
    g: [f64; 3],
    calls: u64,
    log: Vec<Json>,
}
impl Card<'_> {
    fn called(&mut self) -> Result<()> {
        self.calls += 1;
        if self.c["boom"] == self.calls { Err(CameraError("the camera did not answer in time".into())) } else { Ok(()) }
    }
}
impl WhiteBalance for std::rc::Rc<std::cell::RefCell<Card<'_>>> {
    fn ratios(&mut self) -> Result<Option<[f64; 3]>> {
        let mut s = self.borrow_mut();
        s.called()?;
        Ok((s.c["can"] == true).then_some(s.g))
    }
    fn set_ratios(&mut self, red: f64, blue: f64, green: f64) -> Result<bool> {
        let mut s = self.borrow_mut();
        s.called()?;
        s.log.push(json!([red, blue, green]));
        let sets = s.c["sets"] == true;
        if sets {
            s.g = [red, green, blue];
        }
        Ok(sets)
    }
}
fn balance(c: &Json) -> std::result::Result<(), String> {
    let card = std::rc::Rc::new(std::cell::RefCell::new(Card { c, g: [0, 1, 2].map(|i| c["gains"][i].as_f64().unwrap()), calls: 0, log: vec![] }));
    let (lamp, mut shots, mut dims) = (Cell::new(c["lamp"].as_f64().unwrap()), 0, c["dims"].as_i64().unwrap_or(0));
    let mut grab = || {
        shots += 1;
        if shots > c["gone"].as_i64().unwrap() {
            return Ok(None);
        }
        let g = card.borrow().g;
        let rgb = |half: usize| [2, 1, 0].map(|i: usize| (c["base"][half][i].as_f64().unwrap() * g[i] * lamp.get()).min(255.0) as u8);
        let px: Vec<u8> = (0..64 * 80).flat_map(|i| rgb((i >= 32 * 80) as usize)).collect();
        Ok(Some(Mat::from_slice(64, 80, 3, &px)))
    };
    let mut dim = || {
        dims -= 1;
        if dims >= 0 {
            lamp.set(lamp.get() * 0.6);
        }
        dims >= 0
    };
    let dim: Option<&mut dyn FnMut() -> bool> = if c["dims"].is_null() { None } else { Some(&mut dim) };
    let (v, e) = answer(balance_on_white(&mut card.clone(), &mut grab, c["steps"].as_u64().unwrap() as usize, 0.03, dim), |r| json!(r));
    let card = card.borrow();
    strictly("balance", &json!([c["out"], c["log"], c["shots"], c["end"]]), &json!([[v, e], card.log, shots, card.g]))
}

fn ask(pc: &mut PylonCamera, what: &str, arg: &Json) -> (Json, Json) {
    let t = |i: usize| arg[i].as_str();
    let f = |i: usize| arg[i].as_f64();
    let nothing = |()| Json::Null;
    match what {
        "open" => answer(pc.open(), Json::Object),
        "apply" => {
            pc.apply_settings(&set(&arg[0]), arg[1] == true);
            (Json::Null, Json::Null)
        }
        "store_ip" => answer(pc.store_ip(t(0), t(1), t(2)), Json::Object),
        "set_ratios" => answer(pc.set_balance_ratios(f(0).unwrap(), f(1).unwrap(), f(2).unwrap_or(1.0)), Json::Bool),
        "ratios" => answer(pc.balance_ratios(), |r| json!(r)),
        "gain_unit" => answer(pc.gain_unit(), |r| r.map_or(Json::Null, |g| json!([g.unit, g.min.json(), g.max.json()]))),
        "exposure_range" => answer(pc.exposure_range_us(), |r| json!(r)),
        "describe" => answer(pc.describe(), Json::Object),
        "ip" => answer(pc.ip_config(), |r| json!(r)),
        "neutral" => answer(pc.set_neutral_balance(), Json::Bool),
        "once" => answer(pc.white_balance_once(), Json::Bool),
        "start" => answer(pc.start(), nothing),
        "stop" => answer(pc.stop(), nothing),
        "grab" => answer(pc.grab(500), |r| r.map_or(Json::Null, |m| seen(&m))),
        "removed" => (json!(pc.removed()), Json::Null),
        "grabbing" => (json!(pc.grabbing()), Json::Null),
        "close" => {
            pc.close();
            (Json::Null, Json::Null)
        }
        w => panic!("{w}"),
    }
}
fn camera(c: &Json) -> std::result::Result<(), String> {
    let d = device(&c["spec"]);
    let clock = Turns::new();
    let mut b = FakeBackend::new(&[&d]);
    b.clock = clock.clone();
    b.holders = list(&c["hold"]).iter().map(text).collect();
    let printed = b.log.clone();
    let b: Arc<dyn Backend> = Arc::new(b);
    let address = text(&c["address"]);
    let mut pc = PylonCamera::new(b.clone(), c["index"].as_u64().unwrap() as usize, &address);
    for (i, (s, want)) in list(&c["steps"]).iter().zip(list(&c["out"])).enumerate() {
        let (v, e) = match s[0].as_str().unwrap() {
            "probe" => answer(probe_address(&*b, &address), Json::Object),
            "list" => answer(list_devices(&*b), |l| json!(l)),
            w => ask(&mut pc, w, &s[1]),
        };
        let mut want = want.clone();
        if s[0] == "exposure_range" {
            // whole limits come as numbers with a point
            list(&want[0]).to_vec().iter().enumerate().for_each(|(k, v)| want[0][k] = json!(v.as_f64()));
        }
        let got = json!([v, e, pc.software_angle, pc.last_grab_error, done(&d), printed.lock().unwrap().drain(..).collect::<Vec<_>>()]);
        check(&format!("step {i} {s}"), &want, &got, |a, b| {
            // the angle may be a whole number in Python
            (0..6).all(|k| if k == 2 { like(&a[k], &b[k]) } else { a[k] == b[k] })
        })?;
    }
    strictly("end", &c["end"], &json!(clock.now()))
}

fn thread(c: &Json) -> std::result::Result<(), String> {
    let cams: Vec<FakeDevice> = list(&c["specs"]).iter().map(device).collect();
    let clock = Turns::new();
    let mut b = FakeBackend::new(&cams.iter().collect::<Vec<_>>());
    b.clock = clock.clone();
    b.no_driver = c["driver"].as_str().map(String::from);
    b.ordinary = c["video"].as_array().map(|v| v.iter().map(|v| v.as_u64().map(|v| painted(v as f64 * 1e3, 1.0, v))).collect());
    let printed = b.log.clone();
    let b: Arc<dyn Backend> = Arc::new(b);
    let mut threads: Vec<CameraThread> = vec![];
    for (i, (s, want)) in list(&c["steps"]).iter().zip(list(&c["out"])).enumerate() {
        let (what, a) = (s[0].as_str().unwrap(), &s[2]);
        let t = s[1].as_u64().map(|t| threads[t as usize].clone());
        let th = || t.clone().unwrap();
        let num = |i: usize| a[i].as_f64();
        let pic = |m: Option<Mat>| (m.map_or(Json::Null, |m| seen(&m)), Json::Null);
        let nothing = (Json::Null, Json::Null);
        let (v, e) = match what {
            "new" => {
                let make = if a["pylon"] == true { CameraThread::new } else { CameraThread::ordinary };
                threads.push(make(b.clone(), a["index"].as_u64().unwrap() as usize, Some(set(&a["settings"]))));
                nothing
            }
            "start" => {
                th().start();
                nothing
            }
            "sleep" => {
                clock.sleep(a.as_f64().unwrap());
                nothing
            }
            "set" => (json!(th().update_settings(set(&a[0]), a[1] == true)), Json::Null),
            "after" => pic(th().frame_after(a[0].as_u64(), a[1].as_u64().unwrap() as usize, num(2).unwrap())),
            "at" => pic(th().frame_at_exposure(num(0), a[1].as_u64().unwrap() as usize, num(2).unwrap(), num(3))),
            "sequence" => {
                let got = th().grab_sequence(list(&a[0]), a[1].as_u64().unwrap() as usize, num(2).unwrap());
                (got.iter().map(|(k, m)| json!([k, seen(m)])).collect(), Json::Null)
            }
            "frame" => pic(th().get_frame()),
            "describe" => answer(th().describe(), |d| json!(d)),
            "slow" => {
                let (clock, long) = (clock.clone(), a.as_f64().unwrap());
                answer(th().call(move |pc| {
                    clock.sleep(long);
                    Ok(pc.is_some())
                }), Json::Bool)
            }
            "boom" => answer(th().call(|_| -> Result<()> { Err(CameraError("boom".into())) }), |()| Json::Null),
            "ratios" => answer(th().call(|pc| pc.map_or(Ok(None), |p| p.balance_ratios())), |r| json!(r)),
            "stop" => {
                th().stop_within(a.as_f64().unwrap_or(8.0));
                nothing
            }
            "device" => {
                cams[0].with(|b| change(b, a));
                nothing
            }
            w => panic!("{w}"),
        };
        let state: Vec<Json> = threads.iter().map(|t| {
            let (seq, gen, applied) = t.counts();
            json!([t.is_alive(), t.alive(), t.backend(), t.last_error(), seq, gen, applied.0, applied.1, t.info(), t.address(), t.fresh_frames(),
                   t.base_settings() == t.settings()])
        }).collect();
        let got = json!([v, e, clock.now(), state, cams.iter().map(done).collect::<Vec<_>>(), printed.lock().unwrap().drain(..).collect::<Vec<_>>()]);
        if let Err(e) = strictly(&format!("step {i} {s}"), &ours(want), &got) {
            // the others may hold the clock for ever: let them end
            threads.iter().for_each(|t| t.stop_within(60.0));
            return Err(e);
        }
    }
    Ok(())
}

#[test]
fn same_as_python() {
    compare("camera.jsonl");
}
/// Another seed.
#[test]
fn same_as_python_2() {
    compare("seed2.jsonl");
}
fn compare(file: &str) {
    let all = std::fs::read_to_string(format!("{}/../../.check/camera/{file}", env!("CARGO_MANIFEST_DIR"))).expect("run tools/record_camera.py");
    let mut count: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut shown = 0;
    for (n, line) in all.lines().enumerate() {
        let c: Json = serde_json::from_str(line).unwrap();
        let kind = c["kind"].as_str().unwrap();
        let r = match kind {
            "defaults" => check("defaults", &c["d"], &Json::Object(CameraSettings::default().to_dict()), like)
                .and(strictly("order", &json!(c["d"].as_object().unwrap().keys().collect::<Vec<_>>()), &json!(CameraSettings::default().to_dict().keys().collect::<Vec<_>>()))),
            "settings" => settings(&c),
            "ips" => list(&c["rows"]).iter().try_for_each(|r| strictly(&r[0].to_string(), &r[1], &json!(is_ip(r[0].as_str().unwrap())))),
            "turn" => turn(&c),
            "white" => white(&c),
            "balance" => balance(&c),
            "who" => {
                let p: Vec<_> = list(&c["procs"]).iter().map(|p| (p[0].as_u64().unwrap() as u32, text(&p[1]), text(&p[2]))).collect();
                strictly("who", &c["out"], &json!(holders::among(&p, c["me"].as_u64().unwrap() as u32)))
            }
            "camera" => camera(&c),
            "thread" => thread(&c),
            k => panic!("{k}"),
        };
        let e = count.entry(kind.into()).or_default();
        e.0 += 1;
        if let Err(why) = r {
            e.1 += 1;
            if shown < 6 {
                shown += 1;
                println!("{file} line {} {kind}: {}", n + 1, why.chars().take(1500).collect::<String>());
            }
        }
    }
    println!("== {file} {count:?} (cases, differ)");
    assert!(count.len() == 9 && count.values().all(|c| c.1 == 0), "differs from Python");
}
