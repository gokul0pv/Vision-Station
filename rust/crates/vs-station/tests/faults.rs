//! What goes wrong on a disk or between two programs loses nothing (faults
//! the port had made, 24 December 2026). No Python: it raises there.
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use vs_cv::Mat;
use vs_engine::imio;
use vs_light::reader::Outside;
use vs_light::{Env, Light, RealClock};
use vs_station::{Answer, Controller, Event, Said, Settings, Setup, Q};

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("vs-faults-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}
fn until(what: &str, f: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed().as_secs() < 20, "{what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}
/// A station with one job, and all it said.
struct Bench {
    c: Controller,
    root: PathBuf,
    said: Arc<Mutex<Vec<String>>>,
    gate: Arc<Mutex<Option<Receiver<()>>>>,
}
impl Drop for Bench {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}
impl Bench {
    fn new(name: &str, set: Settings) -> Bench {
        let root = folder(name);
        let f = root.join("app/sides/a");
        std::fs::create_dir_all(f.join("models")).unwrap();
        // a flat picture, which is refused, then two with an edge
        let flat = [120u8; 60 * 80 * 3];
        let edge: Vec<u8> = (0..60 * 80 * 3).map(|i| if i / 3 % 80 < 25 { 20 } else { 230 }).collect();
        let pics: Vec<PathBuf> = ["flat.png", "one.png", "two.png"].iter().map(|n| root.join(n)).collect();
        for (p, m) in pics.iter().chain([&f.join("reference.png")]).zip([&flat[..], &edge, &edge, &edge]) {
            imio::imwrite(p, &Mat::from_slice(60, 80, 3, m), &[], None);
        }
        let check = json!({"id": "sharpness_1", "type": "sharpness", "params": {"roi": [10, 10, 40, 40], "min_sharpness": 5, "relative": false}});
        std::fs::write(f.join("project.json"), json!({"id": "a", "name": "a", "tools": [check], "image_source": {"mode": "files", "paths": pics, "folder": ""}}).to_string()).unwrap();
        std::fs::write(root.join("app/job.json"), json!({"name": "App", "sides": [{"id": "a", "name": "A"}]}).to_string()).unwrap();
        let nothing: vs_light::port::Opener = Arc::new(|_| Err("no port".into()));
        let mut setup = Setup::new(&root, Arc::new(set));
        setup.start_camera = Arc::new(|i, _| panic!("a test asked for this computer's camera {i}"));
        setup.light = Light::with(Env { opener: nothing.clone(), clock: Arc::new(RealClock), log: Arc::new(|_| {}) });
        setup.scanner = Outside { opener: nothing, ports: Arc::new(Vec::new), clock: Arc::new(RealClock) };
        let c = Controller::new(setup).unwrap();
        let said: Arc<Mutex<Vec<String>>> = Arc::default();
        let gate: Arc<Mutex<Option<Receiver<()>>>> = Arc::default();
        let (s, g) = (said.clone(), gate.clone());
        c.listen(move |e| {
            let text = match e {
                Event::Status { text, .. } | Event::Message { text, .. } => text,
                _ => return,
            };
            s.lock().unwrap().push(text.clone());
            if text == "hold" {
                let r = g.lock().unwrap().take();
                r.map(|r| r.recv_timeout(Duration::from_secs(20)));
            }
        });
        Bench { c, root, said, gate }
    }
    fn job(&self) -> PathBuf {
        self.root.join("app/job.json")
    }
    fn heard(&self, what: &str) -> bool {
        self.said.lock().unwrap().iter().any(|s| s.contains(what))
    }
    /// The line's server, on a port nobody has (0 counts as not set).
    fn line(&self) -> u16 {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        self.c.communication(true, port, false).unwrap();
        until("the line is up", || self.c.view().line == format!("TCP {port} - waiting for the line"));
        port
    }
    /// Nobody is told anything until the sender is dropped.
    fn hold(&self) -> Sender<()> {
        let (tx, rx) = channel();
        *self.gate.lock().unwrap() = Some(rx);
        let c = self.c.clone();
        std::thread::spawn(move || c.status("hold", 0));
        until("held", || self.heard("hold"));
        tx
    }
}

// ------------------------------------------------------------ job.json
/// Every command that changes one key of it, on a file nobody can read.
fn nothing_is_written(b: &Bench, why: &str) {
    let say = |r: Result<(), String>| {
        let e = r.expect_err("said to be written");
        assert!(e.contains("job.json") && e.contains(why), "{e}");
    };
    say(b.c.communication(false, 3100, true));
    say(b.c.set_result_output("elsewhere", true, false));
    say(b.c.set_posted(vec!["app/a/sharpness_1.score".into()]));
    assert!(b.c.posted().is_empty(), "shown as if it were kept");
    assert_eq!(b.c.rename_project(&Said::nothing().with(Q::Name, Answer::Text("New".into()))), Ok(false));
    assert!(b.heard("was not renamed"));
}
#[test]
fn a_broken_job_file_is_left_as_it_is() {
    let b = Bench::new("broken", Settings::in_memory());
    let mine = "{\"name\": \"App\", \"sides\": [{\"id\": \"a\", \"name\": \"A\"}],}";
    std::fs::write(b.job(), mine).unwrap();
    nothing_is_written(&b, "JSON");
    assert_eq!(std::fs::read_to_string(b.job()).unwrap(), mine);
}
#[test]
#[cfg(unix)]
fn a_job_file_that_cannot_be_read_is_left_as_it_is() {
    let b = Bench::new("refused", Settings::in_memory());
    let mine = std::fs::read(b.job()).unwrap();
    refuse(&b.job(), true);
    nothing_is_written(&b, "ermission denied");
    refuse(&b.job(), false);
    assert_eq!(std::fs::read(b.job()).unwrap(), mine);
    // it can be read again: all of it stays
    b.c.set_result_output("elsewhere", true, false).unwrap();
    let now = kept(&b.job());
    assert_eq!((&now["sides"][0]["name"], &now["output"]["folder"]), (&json!("A"), &json!("elsewhere")));
}
#[test]
fn the_line_is_not_left_off_without_a_word() {
    let b = Bench::new("line-word", Settings::in_memory());
    b.line();
    // the file breaks between the application's opening and the line's start
    let go = b.hold();
    assert_eq!(b.c.open_application("app", &Said::nothing()), Ok(true));
    std::fs::write(b.job(), "{").unwrap();
    drop(go);
    until("said", || b.heard("job.json"));
    assert!(b.c.view().line.contains("job.json"), "{}", b.c.view().line);
}

// ------------------------------------------------------------ the settings file
#[cfg(unix)]
fn refuse(p: &Path, yes: bool) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(if yes { 0 } else { 0o644 })).unwrap();
    assert_eq!(std::fs::read(p).is_err(), yes, "not as root");
}
fn kept(p: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}
#[test]
#[cfg(unix)]
fn settings_held_for_a_moment_are_waited_for() {
    let d = folder("moment");
    let f = d.join("QuickBuild.json");
    std::fs::write(&f, r#"{"theme": "dark", "supervisor_password": "a$b"}"#).unwrap();
    refuse(&f, true);
    let g = f.clone();
    let t = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(500));
        refuse(&g, false);
    });
    let s = Settings::open(&f);
    t.join().unwrap();
    assert!(s.theme() == "dark" && s.has_password());
    std::fs::remove_dir_all(&d).unwrap();
}
#[test]
#[cfg(unix)]
fn settings_that_cannot_be_read_are_never_written_over() {
    let d = folder("held");
    let f = d.join("QuickBuild.json");
    let mine = r#"{"theme": "dark", "supervisor_password": "a$b", "camera0/gain": 2.0}"#;
    std::fs::write(&f, mine).unwrap();
    refuse(&f, true);
    let t0 = Instant::now();
    let s = Settings::open(&f);
    assert!(t0.elapsed() < Duration::from_secs(5));
    s.set("vivid_pictures", false);
    s.set("camera0/gain", 3.0);
    s.remove("theme");
    assert!(!s.vivid() && s.theme() == "system", "used while the program runs");
    let b = Bench::new("held-station", s);
    until("said", || b.heard("QuickBuild.json"));
    refuse(&f, false);
    assert_eq!(std::fs::read_to_string(&f).unwrap(), mine);
    // free again: what was changed meanwhile goes in, the rest stays
    b.c.settings().set("glass", true);
    assert_eq!(kept(&f), json!({"supervisor_password": "a$b", "camera0/gain": 3.0, "vivid_pictures": false, "glass": true}));
    assert!(b.c.settings().has_password());
    std::fs::remove_dir_all(&d).unwrap();
}
#[test]
fn settings_that_are_no_json_are_put_aside() {
    let d = folder("aside");
    let f = d.join("QuickBuild.json");
    for (n, mine) in ["{\"theme\": \"dark\",", "[1, 2]", ""].into_iter().enumerate() {
        std::fs::write(&f, mine).unwrap();
        let s = Settings::open(&f);
        assert_eq!(std::fs::read_to_string(&f).unwrap(), mine, "only opened");
        s.set("glass", true);
        assert_eq!(kept(&f), json!({"glass": true}));
        let aside: Vec<_> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().path()).filter(|p| p.to_string_lossy().contains("not-readable")).collect();
        assert_eq!(aside.len(), n + 1, "{aside:?}");
        assert!(aside.iter().any(|p| std::fs::read_to_string(p).unwrap() == mine));
        if n == 0 {
            let b = Bench::new("aside-station", s);
            until("said", || b.heard("not-readable"));
        }
    }
    std::fs::remove_dir_all(&d).unwrap();
}
#[test]
fn two_programs_keep_each_others_settings() {
    let d = folder("two");
    let f = d.join("QuickBuild.json");
    let (station, glass) = (Settings::open(&f), Settings::open(&f));
    station.set("theme", "dark");
    glass.set("barcode/settings", json!({"prefix": "FIC"}));
    station.set("main_window", json!({"w": 1400}));
    assert_eq!(kept(&f), json!({"theme": "dark", "barcode/settings": {"prefix": "FIC"}, "main_window": {"w": 1400}}));
    assert_eq!(station.get("barcode/settings").unwrap()["prefix"], "FIC", "known from then on");
    glass.remove("theme");
    assert_eq!(kept(&f), json!({"barcode/settings": {"prefix": "FIC"}, "main_window": {"w": 1400}}));
    // both at once, from many threads
    std::thread::scope(|t| {
        for (n, s) in [&station, &glass, &station, &glass].into_iter().enumerate() {
            t.spawn(move || (0..25).for_each(|i| s.set(&format!("k{n}_{i}"), i)));
        }
    });
    let all = kept(&f);
    assert!((0..4).all(|n| (0..25).all(|i| all[format!("k{n}_{i}")] == json!(i))), "{all}");
    std::fs::remove_dir_all(&d).unwrap();
}

/// Read again when another program has changed the file: a page of settings is
/// filled from here and saved whole.
#[test]
fn what_another_program_changed_is_known_at_once() {
    let d = folder("fresh");
    let f = d.join("QuickBuild.json");
    let (station, glass) = (Settings::open(&f), Settings::open(&f));
    station.set("theme", "dark");
    glass.save_barcode(json!({"enabled": true, "prefix": "FIC"}).as_object().unwrap());
    let page = station.barcode().unwrap();
    assert!(page["enabled"] == true && page["prefix"] == "FIC", "{page:?}");
    station.save_barcode(&page); // Done, nothing touched
    assert_eq!(kept(&f)["barcode/settings"]["prefix"], "FIC");
    // as long as before, and changed right after an own change
    station.set("theme", "dark");
    glass.set("theme", "lite");
    assert_eq!(station.get("theme"), Some(json!("lite")));
    glass.remove("theme");
    assert_eq!(station.get("theme"), None);
    // half written by hand, or gone: what is known stays
    std::fs::write(&f, "{").unwrap();
    assert_eq!(station.barcode().unwrap()["prefix"], "FIC");
    std::fs::remove_file(&f).unwrap();
    assert_eq!(station.barcode().unwrap()["prefix"], "FIC");
    std::fs::remove_dir_all(&d).unwrap();
}
/// What could not be saved here is kept when the file is read again.
#[test]
#[cfg(unix)]
fn what_is_not_saved_yet_survives_a_changed_file() {
    use std::os::unix::fs::PermissionsExt;
    let d = folder("owed");
    let f = d.join("QuickBuild.json");
    std::fs::write(&f, r#"{"theme": "dark", "glass": true}"#).unwrap();
    let s = Settings::open(&f);
    // no new file can be made in the folder, the old one can be changed
    let _ = std::fs::remove_file(d.join("QuickBuild.json.lock"));
    let may = |m| std::fs::set_permissions(&d, std::fs::Permissions::from_mode(m)).unwrap();
    may(0o555);
    s.set("theme", "light");
    s.remove("glass");
    std::fs::write(&f, r#"{"theme": "dark", "glass": true, "vivid_pictures": false}"#).unwrap();
    let seen = (s.get("theme"), s.get("glass"), s.get("vivid_pictures"));
    may(0o755);
    assert_eq!(seen, (Some(json!("light")), None, Some(json!(false))));
    s.flush();
    assert_eq!(kept(&f), json!({"theme": "light", "vivid_pictures": false}));
    std::fs::remove_dir_all(&d).unwrap();
}

/// A page of settings filled while job.json is held shows nothing, not "off":
/// that would be saved, and the line's server would stop.
#[test]
#[cfg(unix)]
fn the_lines_settings_are_not_made_up() {
    let b = Bench::new("made-up", Settings::in_memory());
    let port = b.line();
    refuse(&b.job(), true);
    let seen = b.c.comms_settings();
    refuse(&b.job(), false);
    assert_eq!(seen, Default::default());
    let now = b.c.comms_settings();
    assert!(now["enabled"] == true && now["port"] == port, "{now:?}");
}

// ------------------------------------------------------------ a check that trains
/// Renamed while it trains: its model stays the one it had.
#[test]
fn a_check_renamed_while_it_trains_keeps_its_model() {
    let b = Bench::new("renamed", Settings::in_memory());
    let pid = b.c.view().jobs[0].pid.clone();
    let f = b.root.join("app/sides/a");
    let spec = json!({"id": "a", "name": "a", "tools": [{"id": "skin", "type": "trained_surface", "params": {"roi": [0, 0, 400, 300]}}]});
    std::fs::write(f.join("project.json"), spec.to_string()).unwrap();
    b.c.reload_job(&pid);
    let picture = |n: usize| Mat::from_slice(300, 400, 3, &(0..300 * 400 * 3).map(|i| ((i / 3 % 400 + n * 7) % 200 + i / 3 / 400 % 40) as u8).collect::<Vec<_>>());
    for n in 0..3 {
        b.c.add_example(&pid, "skin", &picture(n), true).unwrap();
    }
    b.c.train_check(&pid, "skin").unwrap();
    let files = || {
        let mut v: Vec<_> = std::fs::read_dir(f.join("models")).unwrap().map(|e| e.unwrap()).map(|e| (e.file_name(), std::fs::read(e.path()).unwrap())).collect();
        v.sort();
        v
    };
    let first = files();
    assert!(first.len() == 1 && first[0].0 == "skin.npz", "{:?}", first.iter().map(|f| &f.0).collect::<Vec<_>>());
    // enough pictures that training lasts longer than a renaming
    for n in 3..40 {
        b.c.add_example(&pid, "skin", &picture(n), true).unwrap();
    }
    let (c, p) = (b.c.clone(), pid.clone());
    let t = std::thread::spawn(move || c.train_check(&p, "skin"));
    std::thread::sleep(Duration::from_millis(60));
    assert!(!t.is_finished(), "trained too fast for this test");
    assert_eq!(b.c.rename_tool(&pid, "skin", "surface").as_deref(), Some("surface"));
    let e = t.join().unwrap().expect_err("trained");
    assert!(e.contains("renamed or deleted"), "{e}");
    assert!(files() == first, "the model it still uses was written over, or something was left behind");
    // and under its new name, with pictures of its own, it gets its own (the
    // old ones stay with the old name, as in Python)
    b.c.add_example(&pid, "surface", &picture(1), true).unwrap();
    b.c.train_check(&pid, "surface").unwrap();
    let now = files();
    assert_eq!(now.iter().map(|f| f.0.to_string_lossy()).collect::<Vec<_>>(), ["skin.npz", "surface.npz"]);
    assert_eq!(vs_station::recipe::tools_of(&b.c.job(&pid).unwrap().spec)[0]["params"]["model"], "models/surface.npz");
}

// ------------------------------------------------------------ the line
/// The word that the operator's run has ended is still under way when the line
/// triggers: it does not close the new trigger's run, without a result or
/// with that of the part before.
#[test]
fn a_trigger_just_after_a_run_gets_its_own_result() {
    let b = Bench::new("trigger", Settings::in_memory());
    let port = b.line();
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let mut r = BufReader::new(s.try_clone().unwrap());
    // the answers up to the one that ends a trigger
    let mut answers = || {
        let mut all: Vec<String> = vec![];
        while !all.last().is_some_and(|l| ["DONE", "BUSY", "ERROR"].iter().any(|w| l.starts_with(w))) {
            let mut l = String::new();
            assert!(r.read_line(&mut l).unwrap() > 0, "{all:?}");
            all.push(l.trim_end().into());
        }
        all
    };
    for _ in 0..5 {
        b.said.lock().unwrap().clear();
        let before = b.c.view().counts.line.clone();
        let go = b.hold();
        b.c.run_once();
        until("the run has ended", || !b.c.view().running && b.c.view().counts.line != before);
        assert_eq!(b.c.view().banner.word, "REJECT", "the flat picture");
        s.write_all(b"TRIGGER\r\n").unwrap();
        std::thread::sleep(Duration::from_millis(300));
        drop(go);
        let first = answers();
        // after DONE the next is taken at once, never BUSY
        s.write_all(b"TRIGGER ID=2\r\n").unwrap();
        for got in [first, answers()] {
            assert!(got.last().unwrap().starts_with("DONE PASS 1"), "{got:?}");
        }
        assert!(b.c.wait(Duration::from_secs(20)));
    }
}
/// Picture files that are gone: the run never begins, and a controller that
/// only listens is told so (repaired in Python too).
#[test]
fn a_run_without_a_picture_is_told_to_those_who_listen() {
    let b = Bench::new("nopicture", Settings::in_memory());
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    b.c.communication(true, port, true).unwrap();
    until("the line is up", || b.c.view().line == format!("TCP {port} - waiting for the line"));
    let s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    until("it is there", || !b.c.view().line.contains("waiting"));
    let mut r = BufReader::new(s);
    let mut line = || {
        let mut l = String::new();
        r.read_line(&mut l).expect("nothing was told");
        l.trim_end().to_string()
    };
    for n in ["flat.png", "one.png", "two.png"] {
        std::fs::remove_file(b.root.join(n)).unwrap();
    }
    b.c.run_once();
    assert_eq!(line(), "DONE INCOMPLETE 1");
    assert!(!b.c.view().running);
}

// ------------------------------------- the line PC's logs, 26 December 2026
/// One damaged job.json, and the Python program did not start any more.
#[test]
fn a_damaged_project_does_not_keep_the_others_from_opening() {
    let b = Bench::new("damaged", Settings::in_memory());
    let bad = b.root.join("broken");
    std::fs::create_dir_all(&bad).unwrap();
    std::fs::write(bad.join("job.json"), "{\"name\": \"B\", \"sides\": [,]}").unwrap();
    assert_eq!(b.c.open_application("broken", &Said::nothing()), Ok(false));
    assert!(b.heard("broken was not opened") && b.heard("job.json cannot be read") && b.heard("line 1"), "{:?}", b.said);
    let v = b.c.view();
    assert_eq!((v.app.as_deref(), v.jobs.len()), (Some("app"), 1), "the open one is gone");
    // at the start: "app" cannot be read, "broken" comes after it and can
    std::fs::rename(b.job(), bad.join("job.json")).unwrap();
    std::fs::rename(b.root.join("app/sides"), bad.join("sides")).unwrap();
    std::fs::write(b.job(), "{").unwrap();
    let mut setup = Setup::new(&b.root, Arc::new(Settings::in_memory()));
    setup.start_camera = Arc::new(|i, _| panic!("a test asked for this computer's camera {i}"));
    let c = Controller::new(setup).unwrap();
    until("the other one is open", || c.view().app.as_deref() == Some("broken") && c.view().jobs.len() == 1);
}
#[test]
fn a_job_file_saved_by_notepad_opens() {
    let b = Bench::new("notepad", Settings::in_memory());
    for f in [b.job(), b.root.join("app/sides/a/project.json")] {
        let text = [&b"\xef\xbb\xbf"[..], &std::fs::read(&f).unwrap()].concat();
        std::fs::write(&f, text).unwrap();
    }
    assert_eq!(b.c.open_application("app", &Said::nothing()), Ok(true), "{:?}", b.said);
    assert_eq!(b.c.view().jobs.len(), 1);
    b.c.set_result_output("elsewhere", true, false).unwrap();
}
/// Windows moves no folder while any program holds a file in it: the job is
/// removed all the same and its folder moved when the project is opened again.
#[test]
#[cfg(unix)]
fn a_job_is_deleted_while_its_folder_is_in_use() {
    use std::os::unix::fs::PermissionsExt;
    let b = Bench::new("in-use", Settings::in_memory());
    let app = b.root.join("app");
    std::fs::create_dir_all(app.join("sides/b/models")).unwrap();
    for f in ["project.json", "reference.png"] {
        std::fs::copy(app.join("sides/a").join(f), app.join("sides/b").join(f)).unwrap();
    }
    std::fs::write(b.job(), json!({"name": "App", "sides": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}]}).to_string()).unwrap();
    assert_eq!(b.c.open_application("app", &Said::nothing()), Ok(true));
    let mode = |m| std::fs::set_permissions(app.join("removed"), std::fs::Permissions::from_mode(m)).unwrap();
    std::fs::create_dir_all(app.join("removed/older")).unwrap();
    mode(0o555);
    let said = Said::nothing().with(Q::Sure, Answer::Yes);
    let gone = b.c.remove_job("app/b", &said);
    mode(0o755);
    assert_eq!(gone, Ok(true), "{:?}", b.said);
    assert!(b.heard("it is moved to removed/ when"));
    let ids = || b.c.view().jobs.iter().map(|j| j.pid.clone()).collect::<Vec<_>>();
    assert_eq!((ids(), &kept(&b.job())["leftover"]), (vec!["app/a".to_string()], &json!(["b"])));
    assert!(app.join("sides/b/project.json").exists(), "half moved");
    assert_eq!(b.c.open_application("app", &Said::nothing()), Ok(true));
    assert!(!app.join("sides/b").exists() && kept(&b.job()).get("leftover").is_none());
    assert_eq!(std::fs::read_dir(app.join("removed")).unwrap().count(), 2);
    assert_eq!(ids(), ["app/a"]);
}
