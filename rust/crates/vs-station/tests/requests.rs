//! What the windows asked for: a light that stays off, checks moved together,
//! Advanced mode's names; and the small commands no recorded session has.
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use vs_core::py::Dict;
use vs_cv::Mat;
use vs_engine::imio;
use vs_light::fake::{self, light_opener, SharedController};
use vs_light::reader::Outside;
use vs_light::{Env, Light, RealClock};
use vs_station::recipe::Shape;
use vs_station::{settings, Controller, Event, Said, Settings, Setup};

fn picture(shift: usize) -> Mat {
    let mut v = vec![200u8; 120 * 160 * 3];
    for y in 30..80 {
        for x in 40 + shift..100 + shift {
            v[(y * 160 + x) * 3..][..3].fill(((x * 7 + y * 13) % 90) as u8);
        }
    }
    Mat::from_slice(120, 160, 3, &v)
}
/// Settings > Light: what the page has not is carried over.
fn light(c: &Controller, page: Value) {
    let mut cfg: Dict = c.light().cfg();
    cfg.extend(page.as_object().cloned().unwrap());
    c.apply_light(&cfg);
}
struct Bench {
    c: Controller,
    set: Arc<Settings>,
    lamp: SharedController,
    said: Arc<Mutex<Vec<String>>>,
    root: PathBuf,
}
impl Drop for Bench {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}
impl Bench {
    fn new(name: &str) -> Bench {
        let root = std::env::temp_dir().join(format!("vs-requests-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let f = root.join("app/sides/a");
        std::fs::create_dir_all(f.join("models")).unwrap();
        imio::imwrite(&f.join("reference.png"), &picture(0), &[], None);
        // a check that never passes, one with a name of its own, a polygon
        let spec = json!({"id": "a", "name": "a", "tools": [
            {"id": "sharpness_1", "type": "sharpness", "params": {"roi": [30, 20, 80, 70], "min_sharpness": 1e9, "relative": false}},
            {"id": "lot_code", "type": "sharpness", "params": {"roi": [10, 10, 40, 40], "min_sharpness": 1e9, "relative": false}},
            {"id": "histogram_1", "type": "histogram", "params": {"shape": "polygon", "points": [[1, 1], [30, 1], [30, 30]], "roi": [1, 1, 29, 29]}}]});
        std::fs::write(f.join("project.json"), spec.to_string()).unwrap();
        std::fs::write(root.join("app/job.json"), json!({"name": "App", "sides": [{"id": "a", "name": "A"}]}).to_string()).unwrap();
        let (set, lamp) = (Arc::new(Settings::in_memory()), fake::controller(1, 90));
        let c = Bench::start(&root, &set, &lamp);
        let said: Arc<Mutex<Vec<String>>> = Arc::default();
        let s = said.clone();
        c.listen(move |e| if let Event::Status { text, .. } = e { s.lock().unwrap().push(text) });
        Bench { c, set, lamp, said, root }
    }
    fn start(root: &std::path::Path, set: &Arc<Settings>, lamp: &SharedController) -> Controller {
        let mut setup = Setup::new(root, set.clone());
        setup.start_camera = Arc::new(|i, _| panic!("a test asked for this computer's camera {i}"));
        setup.light = Light::with(Env { opener: light_opener("COM7", lamp), clock: Arc::new(RealClock), log: Arc::new(|_| {}) });
        setup.scanner = Outside { opener: Arc::new(|_| Err("no port".into())), ports: Arc::new(Vec::new), clock: Arc::new(RealClock) };
        Controller::new(setup).unwrap()
    }
    /// The light's events are carried out on the station's thread.
    fn settled(&self) {
        std::thread::sleep(Duration::from_millis(150));
    }
    fn roi(&self, tool: &str) -> Value {
        let j = self.c.job("app/a").unwrap();
        j.spec["tools"].as_array().unwrap().iter().find(|t| t["id"] == tool).unwrap()["params"]["roi"].clone()
    }
    fn run(&self) {
        self.c.run_once();
        assert!(self.c.wait(Duration::from_secs(20)));
        self.settled();
    }
}

#[test]
fn a_light_switched_off_stays_off() {
    let b = Bench::new("light");
    light(&b.c, json!({"enabled": true, "port": "COM7", "set_brightness": true, "brightness": [120, 255, 255, 255]}));
    b.settled();
    let kept = b.set.light();
    assert_eq!((&kept["enabled"], &kept["in_use"]), (&json!(true), &json!(true)), "{kept:?}");
    assert_eq!(b.lamp.lock().unwrap().channels[&1].1, 120);
    light(&b.c, json!({"enabled": false, "port": "COM7"}));
    b.settled();
    let kept = b.set.light();
    assert_eq!((&kept["enabled"], &kept["in_use"]), (&json!(false), &json!(false)), "{kept:?}");
    assert_eq!(kept["home_levels"]["1"], json!(90), "what it was found at stays known");
    assert_eq!(b.lamp.lock().unwrap().channels[&1].1, 90, "handed back as it was found");
    // and at the next start
    assert!(b.c.close(&Said::nothing()).ok() == Some(true));
    let again = Bench::start(&b.root, &b.set, &b.lamp);
    b.settled();
    assert!(!again.light().enabled());
    assert_eq!(again.settings().light()["enabled"], json!(false));
    // on again: kept as on, at another port too
    light(&again, json!({"enabled": true, "port": "COM7"}));
    b.settled();
    assert_eq!(b.set.light()["enabled"], json!(true));
}

/// Read at once: after `end` the program is gone.
#[test]
fn a_light_handed_back_is_written_when_it_ends() {
    for k in 0..12 {
        let b = Bench::new("ended");
        light(&b.c, json!({"enabled": true, "port": "COM7", "set_brightness": true, "brightness": [120, 255, 255, 255]}));
        b.settled();
        assert_eq!(b.set.light()["in_use"], json!(true));
        if k % 3 == 2 {
            light(&b.c, json!({"enabled": false, "port": "COM7"})); // switched off just before
        }
        b.c.end();
        let kept = b.set.light();
        assert_eq!((&kept["in_use"], b.lamp.lock().unwrap().channels[&1].1), (&json!(false), 90), "{k}: {kept:?}");
        assert_eq!(kept["enabled"], json!(k % 3 != 2));
        // a level somebody sets meanwhile is left alone at the next start
        b.lamp.lock().unwrap().channels.get_mut(&1).unwrap().1 = 55;
        let again = Bench::start(&b.root, &b.set, &b.lamp);
        b.settled();
        again.end();
        assert_eq!(b.lamp.lock().unwrap().channels[&1].1, 55, "{k}");
    }
}

#[test]
fn checks_moved_together_are_one_undo_step() {
    let b = Bench::new("regions");
    let rect = |r: [f64; 4]| Shape::Rect { roi: r, angle: 0.0 };
    let before = b.c.job("app/a").unwrap().spec;
    let two = [("sharpness_1".to_string(), rect([35.0, 25.0, 80.0, 70.0])), ("lot_code".to_string(), rect([15.0, 15.0, 40.0, 40.0]))];
    b.c.set_regions("app/a", &two);
    assert_eq!((b.roi("sharpness_1"), b.roi("lot_code")), (json!([35, 25, 80, 70]), json!([15, 15, 40, 40])));
    assert!(b.c.view().dirty);
    // moved nowhere, or no such check: nothing recorded
    b.c.set_regions("app/a", &two);
    b.c.set_regions("app/a", &[("nobody".into(), rect([1.0, 1.0, 5.0, 5.0]))]);
    b.c.set_regions("app/a", &[]);
    assert!(b.c.undo("app/a").is_some());
    assert_eq!(b.c.job("app/a").unwrap().spec, before, "both back with one Undo");
    assert!(b.c.undo("app/a").is_none());
    assert!(b.c.redo("app/a").is_some());
    assert_eq!(b.roi("lot_code"), json!([15, 15, 40, 40]));
    // a polygon among them
    b.c.set_regions("app/a", &[("histogram_1".into(), Shape::Polygon(vec![[5.0, 5.0], [40.0, 5.0], [40.0, 45.5]])), two[0].clone()]);
    assert_eq!(b.roi("histogram_1"), json!([5, 5, 35, 40]));
    assert!(b.c.undo("app/a").is_some());
    assert_eq!(b.roi("histogram_1"), json!([1, 1, 29, 29]));
}

#[test]
fn advanced_mode_names_checks_by_their_ids() {
    let b = Bench::new("advanced");
    b.run();
    let v = b.c.view();
    assert_eq!(v.queue.heads[..5], ["Time", "Inspection", "Result", "Cycle", "Failed checks"].map(String::from));
    assert_eq!(v.queue.all[0].cells[4], "Image sharpness 1, lot code");
    assert!(v.jobs[0].tile.status.ends_with("failed: Image sharpness 1, lot code"), "{}", v.jobs[0].tile.status);
    assert_eq!(b.c.history(None).failing.iter().map(|f| f.1.clone()).collect::<std::collections::BTreeSet<_>>(), ["Image sharpness 1", "lot code"].map(String::from).into());
    let changed = Arc::new(Mutex::new(0));
    let n = changed.clone();
    b.c.listen(move |e| if matches!(e, Event::Changed(_)) { *n.lock().unwrap() += 1 });
    b.c.set_advanced(true);
    assert_eq!(*changed.lock().unwrap(), 1, "the windows are told at once");
    assert!(b.set.yes(settings::ADVANCED, false));
    let v = b.c.view();
    assert_eq!((&*v.queue.heads[1], &*v.queue.heads[4], &*v.queue.all[0].cells[4], &*v.queue.failures[0].cells[4]), ("Job", "Failed tools", "sharpness_1, lot_code", "sharpness_1, lot_code"));
    b.run();
    assert!(b.c.view().jobs[0].tile.status.ends_with("failed: sharpness_1, lot_code"));
    assert_eq!(b.c.history(None).failing.iter().map(|f| f.1.clone()).collect::<std::collections::BTreeSet<_>>(), ["sharpness_1", "lot_code"].map(String::from).into());
    b.c.set_advanced(false);
    assert_eq!(b.c.view().queue.heads[1], "Inspection");
    assert_eq!(b.said.lock().unwrap().iter().filter(|s| s.contains("dvanced mode")).count(), 2);
}

/// While a model is taught no run starts and no job says why: the board must go
/// on waiting for its picture (Python: `before_run` false in `capture_next`).
#[test]
#[cfg(unix)]
fn a_capture_while_teaching_leaves_the_board_free() {
    // a process of its own: only here there is a trainer and a graphics card
    const ME: &str = "a_capture_while_teaching_leaves_the_board_free";
    if std::env::var_os("VS_FORGE").is_none() {
        use std::os::unix::fs::PermissionsExt;
        let bin = std::env::temp_dir().join(format!("vs-requests-{}-card", std::process::id()));
        std::fs::create_dir_all(&bin).unwrap();
        let smi = bin.join("nvidia-smi");
        std::fs::write(&smi, "#!/bin/sh\necho 'Test card, 16384, 591.44'\n").unwrap();
        std::fs::set_permissions(&smi, std::fs::Permissions::from_mode(0o755)).unwrap();
        let run = std::process::Command::new(std::env::current_exe().unwrap()).args([ME, "--exact", "--nocapture"])
            .env("VS_FORGE", &smi).env("PATH", format!("{}:{}", bin.display(), std::env::var("PATH").unwrap())).output().unwrap();
        let _ = std::fs::remove_dir_all(&bin);
        assert!(run.status.success(), "{}{}", String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
        return;
    }
    let b = Bench::new("teaching");
    b.c.apply_barcode(&json!({"enabled": true, "prefix": "", "length": 0, "auto_run": false, "one_job_at_a_time": true, "mode": "manual"}).as_object().unwrap().clone());
    assert!(b.c.barcode_scanned("AB1"));
    b.set.set(settings::ADVANCED_TRAINING, true);
    let jobs = b.c.begin_teaching(None);
    assert_eq!(jobs, ["app/a"], "{:?}", b.said.lock().unwrap());
    let next = |b: &Bench| b.c.view().board.as_ref().map(|p| p.next.clone()).unwrap();
    let waits = next(&b);
    assert!(waits.contains("Capture"), "{waits}");
    assert!(!b.c.capture_next());
    assert_eq!(next(&b), waits);
    b.c.end_teaching();
    assert!(b.c.capture_next(), "{:?}", b.said.lock().unwrap());
    assert!(b.c.wait(Duration::from_secs(20)));
    b.settled();
    assert!(next(&b).starts_with("REJECT"), "{}", next(&b));
}

/// Settings > XML says what is wrong with a layout; Python's words, taken from
/// its own parser on the same texts.
#[test]
fn a_broken_layout_is_described_as_in_python() {
    for (text, python) in [
        ("{no", "not well-formed (invalid token): line 1, column 0"),
        ("<a>", "no element found: line 1, column 3"),
        ("\n\n<a>\n <b>", "no element found: line 4, column 4"),
        ("<a></b>", "mismatched tag: line 1, column 5"),
        ("<a><b></a>", "mismatched tag: line 1, column 8"),
        ("<a/><b/>", "junk after document element: line 1, column 4"),
        ("<a/>x", "junk after document element: line 1, column 4"),
        ("<a b=1/>", "not well-formed (invalid token): line 1, column 5"),
        ("<a>&x;</a>", "undefined entity: line 1, column 3"),
        ("<a b='1' b='2'/>", "duplicate attribute: line 1, column 9"),
        ("<a", "unclosed token: line 1, column 0"),
        ("<1/>", "not well-formed (invalid token): line 1, column 1"),
    ] {
        assert_eq!(vs_core::xml_report::check(text, "PASS", "FAIL"), format!("not well-formed XML: {python}"), "{text}");
    }
}
