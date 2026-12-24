//! The windows themselves without a screen: clicks and keys, slow commands
//! beside them on made-up devices, the locks, and a picture of every page.
use super::*;
use serde_json::Value;
use slint::platform::Key;
use slint::{ComponentHandle, Model, Window};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use vs_camera::fake::{FakeBackend, FakeDevice, Family};
use vs_camera::{CameraSettings, CameraThread};
use vs_light::fake::{controller, light_opener};
use vs_shell::Recorder;
use vs_station::settings as keys;
use vs_ui::{testing as t, theme};
use vs_win_settings::ui::{BarcodeWindow, CellView, GroupView, SettingsWindow};
use vs_win_settings::{waiting, Outside as Pc, SettingsWindows};

fn find(groups: &slint::ModelRc<GroupView>, id: &str) -> (CellView, bool) {
    groups.iter().flat_map(|g| g.rows.iter().collect::<Vec<_>>())
        .find_map(|r| r.cells.iter().find(|c| c.id == id).map(|c| (c, r.shown))).unwrap_or_else(|| panic!("no {id}"))
}
struct S(SettingsWindow);
impl S {
    fn cell(&self, page: usize, id: &str) -> CellView {
        find(&self.0.get_pages().row_data(page).unwrap().groups, id).0
    }
    fn shown(&self, page: usize, id: &str) -> bool {
        find(&self.0.get_pages().row_data(page).unwrap().groups, id).1
    }
    fn text(&self, page: usize, id: &str) -> String {
        self.cell(page, id).text.into()
    }
    /// The command has begun; its answer, however quick, waits for the next turn.
    fn click(&self, page: usize, id: &str) {
        self.0.invoke_clicked(page as i32, id.into(), 0.0, 0.0);
        t::wait(10);
    }
    fn press(&self, page: usize, id: &str) {
        self.click(page, id);
        t::wait(10);
    }
    fn says(&self, page: usize, id: &str, what: &str) {
        let ok = t::until(20.0, || self.text(page, id).contains(what));
        assert!(ok, "{id} says {:?}, not {what:?}", self.text(page, id));
    }
    fn w(&self) -> &Window {
        self.0.window()
    }
    fn open(&self) -> bool {
        self.w().is_visible()
    }
}
fn quiet() {
    assert!(t::until(30.0, || waiting() == 0), "{} answers still to come", waiting());
}
fn no_pc() -> Pc {
    Pc {
        ports: Arc::new(|| vec![("COM3".into(), "USB Serial Port (COM3)".into()), ("COM7".into(), String::new())]),
        find_light: Arc::new(|| None),
        cameras: Arc::new(|| Ok(vec![])),
        offer_firewall: Arc::new(|| false),
        allow_firewall: Arc::new(|| false),
        pc: Arc::new(|| (Ok("Vision on Rust on RTX 5060 (8 GB)".into()), "Processor: i7, 28 threads, 32 GB memory\nGraphics: RTX 5060, 8 GB\nNetworks run on: CPU".into())),
        folder: Rc::new(|_, _, done| done(None)),
        open: Rc::new(|_| ()),
    }
}
/// Made-up devices whose commands stop with a panic while this is on.
static BROKEN: AtomicBool = AtomicBool::new(false);
fn may_break() {
    assert!(!BROKEN.load(Ordering::SeqCst), "made up");
}
fn slow<T>(v: T) -> T {
    std::thread::sleep(Duration::from_millis(300));
    v
}

#[test]
fn windows() {
    t::no_screen();
    pictures();
    behaviour();
    changed_outside();
    vs_shell::uninstall();
}

/// The same state as in record_win_settings.py pictures.
fn pictures() {
    let set = Settings::in_memory();
    let with = |d: vs_core::py::Dict, more: Value| {
        let mut d = d;
        d.extend(more.as_object().unwrap().clone());
        d
    };
    set.save_barcode(&with(vs_core::barcode::defaults(), json!({"enabled": true, "prefix": "FIC", "length": 11, "mode": "auto"})));
    set.save_results(&with(keys::result_defaults(), json!({"folder": "/pictures"})));
    set.save_xml(&with(vs_core::xml_report::defaults(), json!({"enabled": true, "pickup_folder": "/xml"}))).unwrap();
    set.set(keys::ADVANCED, true);
    let root = folder("pictures");
    let spec = json!({"output": {"folder": "results", "show": true}, "comms": {"enabled": true, "port": 3000, "broadcast": true}});
    let c = station(&root, set, Some(&spec), Arc::new(|_| Err("no port".into())), None);
    let _r = Recorder::install(c);
    let win = SettingsWindows::with(no_pc());
    win.show_settings("general");
    let s = S(win.settings_window().unwrap());
    t::show(&s.0, 900, 700, 1.0);
    quiet();
    for mode in ["light", "dark"] {
        theme::apply(mode);
        for (i, name) in ["general", "camera", "light", "results", "barcode", "xml", "line", "security"].iter().enumerate() {
            win.show_settings(name);
            t::wait(50);
            assert_eq!(s.0.get_page(), i as i32);
            for part in 0..3 {
                t::save(s.w(), check(&format!("rs-{name}-{part}-{mode}.png")));
                t::wheel(s.w(), 500.0, 400.0, -600.0);
                t::wait(50);
            }
            t::wheel(s.w(), 500.0, 400.0, 9000.0);
        }
        win.show_settings("xml");
        s.press(5, "editBtn");
        t::wheel(s.w(), 500.0, 150.0, -300.0);
        t::wait(50);
        t::save(s.w(), check(&format!("rs-xmleditor-{mode}.png")));
        t::wheel(s.w(), 500.0, 150.0, 9000.0);
        s.press(5, "editBtn");
        win.show_barcode_settings();
        let b = win.barcode_window().unwrap();
        t::show(&b, 640, 780, 1.0);
        t::save(b.window(), check(&format!("rs-barcodedialog-{mode}.png")));
        t::key(b.window(), Key::Escape);
        assert!(!b.window().is_visible());
        win.show_communication();
        let c = win.communication_window().unwrap();
        t::show(&c, 560, 360, 1.0);
        t::save(c.window(), check(&format!("rs-communication-{mode}.png")));
        t::key(c.window(), Key::Escape);
        assert!(!c.window().is_visible());
    }
    theme::apply("light");
    quiet();
    drop(win);
    let _ = std::fs::remove_dir_all(&root);
}

fn behaviour() {
    let root = folder("behaviour");
    let set = Settings::in_memory();
    let dev = FakeDevice::new(Family::GigeClassic).at("192.168.3.6");
    let backend = FakeBackend::with(&[&dev]);
    let camera: StartCamera = Arc::new(move |i, s| {
        may_break();
        let t = Arc::new(CameraThread::new(backend.clone(), i as usize, s.cloned()));
        t.start();
        Arc::new(t)
    });
    let lamp = controller(1, 90);
    let c = station(&root, set, Some(&json!({})), light_opener("COM7", &lamp), Some(camera));
    let set = c.settings().clone();
    let shell = Recorder::install(c.clone());

    let chosen: Rc<RefCell<Option<PathBuf>>> = Rc::default();
    let opened: Rc<RefCell<Vec<PathBuf>>> = Rc::default();
    let rule = Arc::new(AtomicBool::new(false));
    let pc = Pc {
        cameras: Arc::new(|| { may_break(); slow(Ok([("acA1", "11", "10.0.0.2"), ("acB", "22", "")].iter()
            .map(|(m, s, ip)| json!({"model": m, "serial": s, "ip": ip}).as_object().unwrap().clone()).collect())) }),
        find_light: Arc::new(|| { may_break(); slow(Some("COM7".into())) }),
        offer_firewall: { let r = rule.clone(); Arc::new(move || !r.load(Ordering::SeqCst)) },
        allow_firewall: { let r = rule.clone(); Arc::new(move || slow(!r.swap(true, Ordering::SeqCst))) },
        folder: { let c = chosen.clone(); Rc::new(move |w, start, done| {
            t::next_files(&c.borrow().iter().map(|p| p.to_str().unwrap()).collect::<Vec<_>>());
            vs_ui::files::ask_folder(Some(w), "Choose a folder", start, done)
        }) },
        open: { let o = opened.clone(); Rc::new(move |d| o.borrow_mut().push(d.into())) },
        ..no_pc()
    };
    let win = SettingsWindows::with(pc);
    let begin = Instant::now();
    win.show_settings("camera");
    let s = S(win.settings_window().unwrap());
    t::show(&s.0, 900, 700, 1.0);
    println!("open and first drawn after {} ms", begin.elapsed().as_millis());
    assert_eq!((s.0.get_page(), s.0.get_names().row_count()), (1, 8));

    // ---- the list, with the mouse and the keys
    t::click(s.w(), 100.0, 30.0);
    assert_eq!(s.0.get_page(), 0, "General is the first");
    t::key(s.w(), Key::DownArrow);
    t::key(s.w(), Key::DownArrow);
    assert_eq!(s.0.get_page(), 2, "down twice");

    // ---- General: at once
    quiet();
    assert!(s.0.get_pages().row_data(0).unwrap().groups.row_data(2).unwrap().footer.ends_with("Training: Vision on Rust on RTX 5060 (8 GB)."));
    s.0.invoke_toggled(0, "advanced".into(), true);
    s.0.invoke_toggled(0, "parallel".into(), true);
    s.0.invoke_toggled(0, "useAdvanced".into(), true);
    s.0.invoke_toggled(0, "glass".into(), true);
    s.0.invoke_toggled(0, "glass".into(), false);
    s.0.invoke_chosen(0, "appearance".into(), 2);
    s.0.invoke_chosen(0, "modelSize".into(), 1);
    s.press(0, "check");
    assert_eq!(shell.take(), ["advanced_mode true", "check_installation"]);
    assert!(c.view().parallel && set.yes(keys::ADVANCED_TRAINING, false) && !set.yes(keys::GLASS, true));
    assert_eq!((set.theme().as_str(), set.training_size().as_str()), ("dark", "medium"));
    assert!(theme::is_dark());
    // Restore defaults asks; Escape is No
    s.0.invoke_restore(0);
    let q = t::dialog(460, 260);
    t::save(&q, check("rs-restore.png"));
    t::key(&q, Key::Escape);
    assert_eq!(set.theme(), "dark");
    s.0.invoke_restore(0);
    let q = t::dialog(460, 260);
    yes(&q);
    assert_eq!((set.theme().as_str(), set.training_size().as_str(), c.view().parallel), ("system", "small", false));
    assert_eq!(shell.take(), ["advanced_mode false"]);
    theme::apply("light");

    // ---- Camera: nothing holds the window up
    let fast = |what: &str, f: &dyn Fn()| {
        let t = Instant::now();
        f();
        assert!(t.elapsed().as_millis() < 250, "{what} held the window for {} ms", t.elapsed().as_millis());
        assert!(waiting() > 0, "{what} ran on the window's thread");
        t::wait(20);
    };
    assert!(s.shown(1, "fwNote"), "the firewall row is offered");
    fast("the firewall", &|| s.click(1, "fwBtn"));
    assert_eq!(s.text(1, "state"), "Waiting for Windows to allow this program...");
    s.says(1, "state", "Allowed. Pictures from the camera now reach this program - press Connect.");
    assert!(!s.shown(1, "fwNote"));
    fast("discovery", &|| s.click(1, "findBtn"));
    s.says(1, "state", "Found 2 camera(s) - choose one.");
    s.0.invoke_camera_chosen("10.0.0.2".into());
    assert_eq!(s.text(1, "address"), "10.0.0.2");
    s.press(1, "keepIpBtn");
    s.says(1, "state", "Connect to the camera first.");
    dev.with(|b| b.open_delay_s = 0.3);
    s.0.invoke_typed(1, "address".into(), "192.168.3.6".into());
    fast("Connect", &|| s.click(1, "connectBtn"));
    assert_eq!(s.text(1, "state"), "Connecting to 192.168.3.6...");
    s.says(1, "state", "Connected - Basler acA5472-5gc, serial GIGE0001, 5472 x 3648 px, 5.2 frames/s");
    assert_eq!((s.cell(1, "gain").maximum, s.text(1, "gainUnit").as_str(), s.cell(1, "pixfmt").choices.row_count()), (512.0, "camera units", 5));
    assert_eq!(set.camera(0).unwrap().address, "192.168.3.6", "Connect saves");
    assert!(s.cell(1, "keepIpBtn").enabled);
    fast("Keep this address", &|| s.click(1, "keepIpBtn"));
    s.says(1, "state", "Stored in the camera: 192.168.3.6 / 255.255.255.0 - it keeps this address after a restart.");
    assert!(!s.cell(1, "keepIpBtn").enabled);
    dev.show(&vs_cv::Mat::from_slice(60, 80, 3, &[2u8; 60 * 80 * 3]));
    fast("Balance on white", &|| s.click(1, "wbOnce"));
    t::save(&t::dialog(420, 140), check("rs-balancing.png"));
    quiet();
    assert_eq!(s.text(1, "colourStatus"), "Color reset failed. nothing white in view - switch the light on and put a white label or card under the camera");
    assert!(s.shown(1, "colourStatus"));
    dev.show(&vs_cv::Mat::from_slice(60, 80, 3, &[200u8; 60 * 80 * 3]));
    let before = set.camera(0).unwrap().balance_red;
    fast("Balance on white", &|| s.click(1, "wbOnce"));
    quiet();
    assert_eq!((s.text(1, "colourStatus").as_str(), set.camera(0).unwrap().balance_red), ("White balanced. Red 1.00, blue 1.00. Press Apply or Done to save.", before));
    fast("Reset camera color", &|| s.click(1, "resetColour"));
    quiet();
    assert_eq!((s.text(1, "colourStatus").as_str(), set.camera(0).unwrap().balance_red), ("White balanced. Red 1.00, blue 1.00. Saved for camera 0.", 1.0));
    // Live Camera gets the camera as it is on the page
    s.0.invoke_number(1, "rotation".into(), 90.0);
    s.press(1, "liveBtn");
    quiet();
    assert_eq!((shell.take(), set.camera(0).unwrap().rotation), (vec!["show_live_camera 0".to_string()], 90.0));
    win.camera_angle(1, 12.0);
    assert_eq!(s.cell(1, "rotation").value, 90.0, "another camera");
    win.camera_angle(0, 12.5);
    assert_eq!(s.cell(1, "rotation").value, 12.5);
    assert_eq!(c.cameras().users(0), 1);
    // turned to the left: kept as 270 degrees, shown as -90
    win.camera_angle(0, -90.0);
    s.press(1, "liveBtn");
    quiet();
    assert_eq!((shell.take(), set.camera(0).unwrap().rotation), (vec!["show_live_camera 0".to_string()], 270.0));
    // another camera number: the first is let go
    s.0.invoke_number(1, "slot".into(), 1.0);
    quiet();
    assert_eq!((c.cameras().users(0), s.text(1, "address").as_str()), (0, ""));
    s.0.invoke_typed(1, "address".into(), "10.9.9.9".into());
    s.press(1, "connectBtn");
    assert!(t::until(25.0, || waiting() == 0 && !s.text(1, "state").starts_with("Connecting")), "{}", s.text(1, "state"));
    assert_eq!(s.cell(1, "state").tone, "fail", "{}", s.text(1, "state"));
    s.0.invoke_number(1, "slot".into(), 0.0);
    quiet();

    // Cancel and the window's X let the camera go; shown again while it is open it keeps what was typed
    for x in [false, true] {
        s.press(1, "connectBtn");
        s.says(1, "state", "Connected - Basler");
        s.0.invoke_number(1, "exposure".into(), 7.5);
        win.show_settings("camera");
        quiet();
        assert_eq!((c.cameras().users(0), s.cell(1, "exposure").value), (1, 7.5));
        if x { s.w().dispatch_event(slint::platform::WindowEvent::CloseRequested) } else { s.0.invoke_cancel() }
        quiet();
        assert!(t::until(5.0, || c.cameras().users(0) == 0) && !s.open(), "X: {x}");
        win.show_settings("light");
        quiet();
        assert_eq!(s.cell(1, "exposure").value, 10.0);
    }

    // ---- Light
    fast("Find", &|| s.click(2, "findBtn"));
    assert_eq!(s.text(2, "state"), "Looking on every serial port...");
    s.says(2, "state", "Light controller found on COM7.");
    assert_eq!(s.text(2, "port"), "COM7   ", "chosen in the list");
    fast("Light off", &|| s.click(2, "offBtn"));
    s.says(2, "state", "Light off (COM7). Done or Apply puts the rule above back in charge.");
    assert!(!lamp.lock().unwrap().channels[&1].0);
    s.press(2, "onBtn");
    s.says(2, "state", "Light on (COM7).");
    assert!(lamp.lock().unwrap().channels[&1].0);
    for v in [10.0, 60.0, 130.0] {
        s.0.invoke_number(2, "level".into(), v);
    }
    let sent = lamp.lock().unwrap().sent.len();
    t::wait(100);
    assert_eq!(lamp.lock().unwrap().sent.len(), sent, "not before 150 ms");
    t::wait(100);
    quiet();
    assert_eq!(lamp.lock().unwrap().channels[&1].1, 130, "the light follows the number");
    assert_eq!(lamp.lock().unwrap().sent[sent..].iter().filter(|f| f.starts_with("$3")).count(), 1, "one frame for three changes");

    // ---- Apply, Cancel, Done
    s.0.invoke_toggled(2, "enabled".into(), true);
    s.0.invoke_chosen(4, "mode".into(), 1);
    s.0.invoke_toggled(4, "enabled".into(), true);
    s.0.invoke_chosen(4, "mode".into(), 1);
    s.0.invoke_typed(4, "prefix".into(), "FIC".into());
    s.0.invoke_toggled(6, "enabled".into(), true);
    s.0.invoke_number(6, "port".into(), 38123.0);
    let begin = Instant::now();
    s.0.invoke_apply();
    t::wait(10);
    assert!(s.0.get_busy() && begin.elapsed().as_millis() < 250, "applied beside the window");
    let before = waiting();
    s.0.invoke_apply();
    t::wait(10);
    assert!(waiting() <= before, "applied twice");
    quiet();
    assert!(!s.0.get_busy() && s.open());
    assert_eq!((set.light()["enabled"] == true, set.barcode().unwrap()["prefix"] == "FIC", c.comms_settings()["port"] == 38123), (true, true, true));
    s.says(2, "state", "Connected on COM7 - light ");
    assert!(answers(38123, "PING").contains("PONG"), "the line's server runs");
    assert!(t::until(5.0, || s.text(4, "autoState") == c.scanner_text() && !c.scanner_text().is_empty()), "{} / {}", s.text(4, "autoState"), c.scanner_text());
    s.0.invoke_typed(4, "prefix".into(), "ABC".into());
    t::key(s.w(), Key::Escape);
    assert!(!s.open());
    quiet();
    assert_eq!(set.barcode().unwrap()["prefix"], "FIC", "Cancel saves nothing");
    win.show_settings("barcode");
    quiet();
    assert_eq!((s.0.get_page(), s.text(4, "prefix").as_str()), (4, "FIC"), "...and forgets it");
    assert_eq!(s.cell(1, "rotation").value, -90.0);
    s.0.invoke_cancel();
    win.camera_angle(0, 33.0);
    assert_eq!(s.cell(1, "rotation").value, -90.0, "closed: it reads the saved one when it opens");
    win.show_settings("barcode");
    quiet();

    // a folder that cannot be made, a broken layout: said, and it stays open
    std::fs::write(root.join("file"), "x").unwrap();
    s.0.invoke_typed(3, "folder".into(), root.join("file/sub").to_str().unwrap().into());
    s.0.invoke_done();
    quiet();
    assert!(s.open() && s.0.get_page() == 3);
    s.says(1, "state", "The folder cannot be created: ");
    s.0.set_page(3);
    *chosen.borrow_mut() = Some(root.join("pictures"));
    s.press(3, "browse");
    assert_eq!(s.text(3, "folder"), root.join("pictures").to_str().unwrap());
    *chosen.borrow_mut() = None;
    s.press(3, "browse");
    assert_eq!(s.text(3, "folder"), root.join("pictures").to_str().unwrap(), "cancelled: as it was");
    // closed by Operator Mode while the folder window is open: as with Cancel
    *chosen.borrow_mut() = Some(root.join("too late"));
    let was = s.text(3, "folder");
    s.0.invoke_clicked(3, "browse".into(), 0.0, 0.0);
    s.0.hide().unwrap();
    t::wait(50);
    assert_eq!(s.text(3, "folder"), was);
    s.0.show().unwrap();
    s.press(3, "openBtn");
    assert_eq!(opened.take(), [root.join("pictures")]);
    s.0.invoke_typed(5, "editor".into(), "<A>{Nothing}</A>".into());
    s.0.invoke_done();
    quiet();
    assert!(s.open() && s.0.get_page() == 5 && s.shown(5, "editor"), "the editor is opened");
    s.says(5, "status", "The XML layout is not valid: ");
    s.press(5, "resetBtn");
    // Enter is Done's
    t::key(s.w(), Key::Return);
    quiet();
    assert!(!s.open());
    assert_eq!(set.results()["folder"], root.join("pictures").to_str().unwrap());

    // ---- the colours can never be the same
    win.show_settings("results");
    quiet();
    let colours = || { let c = s.0.get_pages().row_data(3).unwrap().colours; (c.row_data(0).unwrap().hex, c.row_data(1).unwrap().hex) };
    let was = colours();
    s.0.invoke_picked(3, "ngColour".into(), was.0.clone());
    assert_eq!(colours(), was, "OK's colour is refused for NG");
    s.0.invoke_picked(3, "ngColour".into(), "#881798".into());
    assert_eq!(colours().1, "#881798");
    s.0.invoke_custom(3, "okColour".into());
    t::save(&t::dialog(460, 420), check("rs-colour.png"));
    t::key(&t::dialog(460, 420), Key::Escape);
    s.0.invoke_cancel();

    barcode_window(&win, &c);
    one_listener(&win, &c);
    communication(&win, &c, &root);
    over_the_main_window(&win, &s, &c, &shell);
    security(&win, &s, &c, &shell);
    closed_while_balancing(&win, &s, &c);
    stopped_commands(&win, &s, &c);
    quiet();
    drop(win);
    assert!(c.close(&Said::nothing()).ok() == Some(true));
    let _ = std::fs::remove_dir_all(&root);
}

/// Vision Station started a second time saves its settings while this one runs, and
/// the application's file cannot be read for a moment: opened again the windows
/// show what is kept now, or say why not, and Done writes nothing old back
fn changed_outside() {
    let root = folder("outside");
    let _ = std::fs::remove_dir_all(&root);
    let file = root.with_extension("json");
    let _ = std::fs::remove_file(&file);
    let glass = Settings::open(&file);
    glass.save_barcode(json!({"enabled": false, "prefix": "OLD"}).as_object().unwrap());
    let app = json!({"comms": {"enabled": true, "port": 38125, "broadcast": true}});
    let c = station(&root, Settings::open(&file), Some(&app), Arc::new(|_| Err("no port".into())), None);
    let _r = Recorder::install(c.clone());
    let win = SettingsWindows::with(no_pc());
    let barcode = || {
        win.show_barcode_settings();
        let b = win.barcode_window().unwrap();
        t::show(&b, 640, 780, 1.0);
        let shown = find(&b.get_groups(), "prefix").0.text.to_string();
        (b, shown)
    };
    win.show_settings("barcode");
    let s = S(win.settings_window().unwrap());
    t::show(&s.0, 900, 700, 1.0);
    quiet();
    assert_eq!(s.text(4, "prefix"), "OLD");
    s.0.invoke_cancel();
    assert_eq!(barcode().1, "OLD");
    t::key(barcode().0.window(), Key::Escape);

    let theirs = json!({"enabled": true, "prefix": "GLASS", "length": 9, "mode": "manual"});
    glass.save_barcode(theirs.as_object().unwrap());
    let mut results = glass.results();
    results.insert("ok_tags".into(), json!(true));
    glass.save_results(&results);
    glass.save_camera(0, &CameraSettings { address: "10.1.1.1".into(), ..Default::default() });
    let (b, shown) = barcode();
    assert_eq!(shown, "GLASS", "Barcode check shows what is kept now");
    t::key(b.window(), Key::Return);
    quiet();
    win.show_settings("barcode");
    quiet();
    assert_eq!((s.text(4, "prefix").as_str(), s.text(1, "address").as_str()), ("GLASS", "10.1.1.1"));
    s.0.invoke_done();
    quiet();
    assert!(!s.open());
    let now = Settings::open(&file);
    let kept = now.barcode().unwrap();
    assert_eq!((&kept["enabled"], &kept["prefix"], &kept["length"]), (&json!(true), &json!("GLASS"), &json!(9)), "not written over");
    assert_eq!(now.results().get("ok_tags"), Some(&json!(true)));
    assert_eq!(now.camera(0).unwrap().address, "10.1.1.1");

    // the application's file, held or half written
    let job = root.join("app/job.json");
    let whole = std::fs::read(&job).unwrap();
    std::fs::write(&job, b"{\"name\": \"App\", \"com").unwrap();
    let grey = |s: &S| ["enabled", "port", "broadcast"].iter().all(|id| !s.cell(6, id).enabled);
    let said = |s: &S| s.0.get_pages().row_data(6).unwrap().groups.row_data(0).unwrap().footer.to_string();
    win.show_settings("line");
    quiet();
    assert!(grey(&s) && said(&s).contains("cannot be read at the moment"), "{}", said(&s));
    t::save(s.w(), check("rs-line-unread.png"));
    win.show_communication();
    let w = win.communication_window().unwrap();
    t::show(&w, 560, 400, 1.0);
    t::save(w.window(), check("rs-communication-unread.png"));
    assert!(w.get_why().contains("cannot be read at the moment"));
    let was = w.get_listens();
    t::click(w.window(), 40.0, 26.0);
    assert_eq!(w.get_listens(), was, "grey");
    // it can be read again before Done: what was shown is still not saved
    std::fs::write(&job, &whole).unwrap();
    t::key(w.window(), Key::Return);
    quiet();
    assert!(!w.window().is_visible());
    s.0.invoke_done();
    quiet();
    assert!(!s.open());
    let line = || -> Value { serde_json::from_slice::<Value>(&std::fs::read(&job).unwrap()).unwrap()["comms"].clone() };
    assert_eq!(line(), app["comms"], "the line as it was");
    win.show_settings("line");
    quiet();
    assert!(!grey(&s) && said(&s).is_empty() && s.cell(6, "enabled").on, "read again");
    // ...and not when Done is pressed: said, the window stays
    s.0.invoke_toggled(6, "broadcast".into(), false);
    std::fs::write(&job, b"{").unwrap();
    s.0.invoke_done();
    quiet();
    assert!(s.open() && said(&s).starts_with("Not saved: "), "{}", said(&s));
    std::fs::write(&job, &whole).unwrap();
    s.0.invoke_done();
    quiet();
    assert!(!s.open());
    assert_eq!(line(), json!({"enabled": true, "port": 38125, "broadcast": false}));
    drop(win);
    assert!(c.close(&Said::nothing()).ok() == Some(true));
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_file(&file);
}

/// Yes of a question 460 wide.
fn yes(q: &Window) {
    t::click(q, 312.0, 232.0);
}
/// What the line's server says to `line`.
fn answers(port: u16, line: &str) -> String {
    use std::io::{BufRead, BufReader, Write};
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).expect("the server");
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    writeln!(s, "{line}").unwrap();
    let mut r = BufReader::new(s);
    let mut all = String::new();
    while !all.contains("PONG") && r.read_line(&mut all).unwrap_or(0) > 0 {}
    all
}

fn barcode_window(win: &SettingsWindows, c: &Controller) {
    let open = || -> BarcodeWindow {
        win.show_barcode_settings();
        let b = win.barcode_window().unwrap();
        t::show(&b, 640, 780, 1.0);
        b
    };
    let set = c.settings();
    let b = open();
    let cell = |b: &BarcodeWindow, id: &str| find(&b.get_groups(), id).0;
    assert_eq!((cell(&b, "prefix").text.as_str(), cell(&b, "autoState").text.as_str()), ("FIC", c.scanner_text().as_str()));
    b.invoke_typed("prefix".into(), "QX".into());
    b.invoke_typed("trial".into(), "QX1".into());
    assert_eq!((cell(&b, "trialResult").text.as_str(), cell(&b, "trialResult").tone.as_str()), ("Passes - starts with QX", "pass"));
    b.invoke_scanner("Looking for the scanner...".into());
    assert_eq!(cell(&b, "autoState").text, "Looking for the scanner...");
    win.show_barcode_settings();
    assert_eq!(cell(&win.barcode_window().unwrap(), "prefix").text, "QX", "open already: the same window");
    t::key(b.window(), Key::Escape);
    assert!(!b.window().is_visible() && set.barcode().unwrap()["prefix"] == "FIC");
    let b = open();
    assert_eq!(cell(&b, "prefix").text, "FIC");
    b.invoke_typed("prefix".into(), "QX".into());
    b.invoke_number("length".into(), 5.0);
    b.invoke_toggled("enabled".into(), false);
    assert!(!cell(&b, "prefix").enabled);
    t::key(b.window(), Key::Return);
    quiet();
    let now = set.barcode().unwrap();
    assert!(!b.window().is_visible());
    assert_eq!((&now["prefix"], &now["length"], &now["enabled"], &now["mode"]), (&json!("QX"), &json!(5), &json!(false), &json!("auto")));
}

/// However often Barcode check was opened, only the window open now hears the
/// scanner and Operator Mode.
fn one_listener(win: &SettingsWindows, c: &Controller) {
    let heard: Vec<Rc<std::cell::Cell<u32>>> = (0..3).map(|_| Rc::default()).collect();
    let windows: Vec<BarcodeWindow> = heard.iter().map(|n| {
        win.show_barcode_settings();
        let b = win.barcode_window().unwrap();
        t::show(&b, 640, 780, 1.0);
        t::key(b.window(), Key::Escape);
        let (scanner, cancel) = (n.clone(), n.clone());
        b.on_scanner(move |_| scanner.set(scanner.get() + 1));
        b.on_cancel(move || cancel.set(cancel.get() + 100));
        b
    }).collect();
    let kept = c.settings().barcode().unwrap();
    let mut on = kept.clone();
    on.extend(json!({"enabled": true, "mode": "auto"}).as_object().unwrap().clone());
    c.apply_barcode(&on);
    let newest = heard[2].clone();
    assert!(t::until(5.0, || newest.get() > 0), "the scanner is not heard");
    let said = Said::nothing().with(vs_station::Q::Name, vs_station::Answer::Text("Ann".into()));
    assert!(c.enter_operator_mode(&said).ok() == Some(true));
    assert!(t::until(5.0, || newest.get() >= 100), "Operator Mode is not heard");
    assert!(c.exit_operator_mode(&Said::nothing()).ok() == Some(true));
    c.apply_barcode(&kept);
    t::wait(50);
    assert_eq!((heard[0].get(), heard[1].get(), newest.get() / 100), (0, 0, 1), "closed windows still listen");
    drop(windows);
}

/// Operator Mode closes Settings while the camera is balanced: the camera is
/// let go, and nothing is saved any more.
fn closed_while_balancing(win: &SettingsWindows, s: &S, c: &Controller) {
    let set = c.settings();
    let kept = set.camera(0).unwrap();
    let mut other = kept.clone();
    other.balance_red = 1.5;
    set.save_camera(0, &other);
    let said = Said::nothing().with(vs_station::Q::Name, vs_station::Answer::Text("Ann".into()));
    let mut held = vec![];
    for connected in [false, true] {
        win.show_settings("camera");
        quiet();
        if connected {
            s.press(1, "connectBtn");
            s.says(1, "state", "Connected - Basler");
            quiet();
        }
        s.press(1, "resetColour");
        assert!(c.enter_operator_mode(&said).ok() == Some(true));
        assert!(t::until(5.0, || !s.open()) && waiting() > 0, "it ended before Settings closed");
        quiet();
        held.push((t::until(5.0, || c.cameras().users(0) == 0), set.camera(0).unwrap().balance_red));
        assert!(c.exit_operator_mode(&Said::nothing()).ok() == Some(true));
    }
    set.save_camera(0, &kept);
    assert_eq!(held, [(true, 1.5), (true, 1.5)], "(camera let go, red as it was)");
}

/// A command that panics gives the window back and says so.
fn stopped_commands(win: &SettingsWindows, s: &S, c: &Controller) {
    use vs_win_settings::ui::Theme;
    const SAID: &str = "The command stopped unexpectedly: made up";
    win.show_settings("camera");
    quiet();
    BROKEN.store(true, Ordering::SeqCst);
    s.press(1, "findBtn");
    s.says(1, "state", SAID);
    s.press(1, "connectBtn");
    quiet();
    assert_eq!((s.text(1, "state").as_str(), s.cell(1, "state").tone.as_str()), (SAID, "fail"));
    s.press(1, "resetColour");
    quiet();
    assert!(s.text(1, "colourStatus").contains(SAID), "{}", s.text(1, "colourStatus"));
    // it is closed one turn of the event loop after the answer
    assert!(t::until(5.0, || !s.0.global::<Theme>().get_blocked()), "the progress stays over the window");
    c.light().shutdown();            // connected, it is not looked for
    s.press(2, "findBtn");
    s.says(2, "state", SAID);
    // Apply opens the camera again at another address
    BROKEN.store(false, Ordering::SeqCst);
    let cam = c.cameras().open(0);
    BROKEN.store(true, Ordering::SeqCst);
    let was = s.text(1, "address");
    s.0.invoke_typed(1, "address".into(), "10.9.9.8".into());
    s.0.invoke_done();
    t::wait(20);
    assert!(s.0.get_busy());
    quiet();
    assert!(!s.0.get_busy() && s.open(), "Apply and Done stay grey");
    assert!(s.0.global::<Theme>().get_blocked(), "it is said");
    let q = t::dialog(460, 160);
    t::save(&q, check("rs-stopped.png"));
    t::key(&q, Key::Return);
    BROKEN.store(false, Ordering::SeqCst);
    s.0.invoke_typed(1, "address".into(), was.into());
    s.0.invoke_done();
    quiet();
    assert!(!s.open(), "Done works again");
    drop(cam);
}

fn communication(win: &SettingsWindows, c: &Controller, root: &Path) {
    let open = || {
        win.show_communication();
        let w = win.communication_window().unwrap();
        t::show(&w, 560, 360, 1.0);
        w
    };
    let w = open();
    assert_eq!((w.get_listens(), w.get_port(), w.get_broadcast()), (true, 38123, false));
    // the first box, then the second under it
    t::click(w.window(), 40.0, 26.0);
    assert!(!w.get_listens());
    t::click(w.window(), 70.0, 90.0);
    assert!(!w.get_broadcast(), "nothing to choose while it does not listen");
    t::click(w.window(), 40.0, 26.0);
    t::click(w.window(), 70.0, 90.0);
    assert!(w.get_listens() && w.get_broadcast());
    t::key(w.window(), Key::Escape);
    assert!(!w.window().is_visible() && c.comms_settings()["broadcast"] == false);
    let w = open();
    t::click(w.window(), 100.0, 57.0);
    t::key(w.window(), Key::End);
    (0..5).for_each(|_| t::key(w.window(), Key::Backspace));
    t::type_text(w.window(), "38124");
    t::key(w.window(), Key::Return);
    quiet();
    assert!(!w.window().is_visible());
    assert_eq!(c.comms_settings()["port"], 38124, "a number still being typed counts");
    assert!(answers(38124, "PING").contains("PONG"));
    let file: Value = serde_json::from_str(&std::fs::read_to_string(root.join("app/job.json")).unwrap()).unwrap();
    assert_eq!(file["comms"], json!({"enabled": true, "port": 38124, "broadcast": false}));
}

/// The Recorder, with a main window.
struct Shell(Rc<Recorder>, BarcodeWindow);
macro_rules! passed_on {
    ($($f:ident($($a:ident: $t:ty),*);)*) => {$( fn $f(&self, $($a: $t),*) { self.0.$f($($a),*) } )*};
}
impl vs_shell::Windows for Shell {
    fn controller(&self) -> Controller { self.0.controller() }
    fn with_main(&self, f: &mut dyn FnMut(&Window)) { f(self.1.window()) }
    passed_on! {
        status(text: &str, ms: u64);
        show_history();
        jobs_popup(o: &Window, at: (f32, f32), now: Option<&str>, pick: Box<dyn Fn(&str)>);
        live_test(pid: &str);
        check_installation();
        advanced_mode(on: bool);
        open_job(pid: &str);
        picture_settings(pid: &str);
        open_tool(pid: &str, tid: &str);
        show_posted_items();
        close_editors();
        first_picture(o: &Window, title: &str, done: Box<dyn FnOnce(Option<vs_station::FirstPicture>)>);
        show_settings(page: &str);
        show_communication();
        camera_angle(i: usize, angle: f64);
        show_barcode_settings();
        show_live_camera(i: Option<usize>);
        find_picture();
        train(pid: &str);
    }
}
/// The main window waits for Communication and for the operator's name; a
/// question still open when Operator Mode comes changes nothing any more.
fn over_the_main_window(win: &SettingsWindows, s: &S, c: &Controller, shell: &Rc<Recorder>) {
    use vs_win_settings::ui::Theme;
    let main = BarcodeWindow::new().unwrap();
    vs_ui::follow_theme!(main, Theme);
    t::show(&main, 400, 300, 1.0);
    vs_shell::install(Rc::new(Shell(shell.clone(), main.clone_strong())));
    let waits = || main.global::<Theme>().get_blocked();
    win.show_communication();
    assert!(waits(), "Communication is over the main window");
    t::key(&t::dialog(560, 360), Key::Escape);
    assert!(!waits());
    // the settings close first, then the name is asked; Escape: neither
    win.show_settings("security");
    quiet();
    assert!(s.open() && !waits());
    s.press(7, "operatorBtn");
    assert!(!s.open() && waits(), "closed before the question");
    t::key(&t::dialog(460, 200), Key::Escape);
    assert!(!waits() && !s.open() && !c.view().operator_mode);

    let (set, ann) = (c.settings(), Said::nothing().with(vs_station::Q::Name, vs_station::Answer::Text("Ann".into())));
    set.set(keys::ADVANCED, true);
    win.show_settings("general");
    s.0.invoke_restore(0);
    let q = t::dialog(460, 260);
    shell.take();
    assert!(c.enter_operator_mode(&ann).ok() == Some(true));
    assert!(t::until(5.0, || !s.open()));
    yes(&q);
    quiet();
    assert!(set.yes(keys::ADVANCED, false) && shell.take().is_empty(), "restored in Operator Mode");
    assert!(c.exit_operator_mode(&Said::nothing()).ok() == Some(true));
    win.show_settings("security");
    s.press(7, "passwordBtn");
    let q = t::dialog(460, 200);
    assert!(c.enter_operator_mode(&ann).ok() == Some(true));
    assert!(t::until(5.0, || !s.open()));
    t::type_text(&q, "mine");
    t::key(&q, Key::Return);
    assert!(!set.has_password(), "a password set in Operator Mode");
    assert!(c.exit_operator_mode(&Said::nothing()).ok() == Some(true));
    set.set(keys::ADVANCED, false);
    vs_shell::install(shell.clone());
}

fn security(win: &SettingsWindows, s: &S, c: &Controller, shell: &Recorder) {
    let set = c.settings();
    let password = |words: &str| {
        let d = t::dialog(460, 200);
        t::type_text(&d, words);
        t::key(&d, Key::Return);
        t::wait(20);
    };
    win.show_settings("security");
    quiet();
    s.0.invoke_restore(7);
    t::save(&t::dialog(460, 160), check("rs-security-defaults.png"));
    t::key(&t::dialog(460, 160), Key::Return);
    s.press(7, "passwordBtn");
    t::save(&t::dialog(460, 200), check("rs-password.png"));
    t::key(&t::dialog(460, 200), Key::Escape);
    assert!(!set.has_password(), "cancelled");
    s.press(7, "passwordBtn");
    password("top secret");
    assert!(set.password_ok("top secret") && !set.text(keys::PASSWORD, "").contains("top secret"));
    s.0.invoke_restore(7);
    password("guess");
    assert!(set.has_password());
    t::save(&t::dialog(460, 160), check("rs-password-wrong.png"));
    t::key(&t::dialog(460, 160), Key::Return);
    // Operator Mode: the settings close, and stay closed
    shell.take();
    s.press(7, "operatorBtn");
    assert!(!s.open());
    password("Ann");
    assert!(c.view().operator_mode);
    win.show_settings("general");
    win.show_barcode_settings();
    win.show_communication();
    assert!(!s.open() && !win.barcode_window().unwrap().window().is_visible() && !win.communication_window().unwrap().window().is_visible());
    let leave = || vs_shell::ask_through(None, { let c = c.clone(); move |said| c.exit_operator_mode(said) }, |_| ());
    leave();
    password("guess");
    assert!(c.view().operator_mode, "the wrong password");
    leave();
    password("top secret");
    assert!(!c.view().operator_mode);
    // switched on from the main window while they are open
    win.show_settings("general");
    win.show_barcode_settings();
    assert!(s.open());
    let said = Said::nothing().with(vs_station::Q::Name, vs_station::Answer::Text("Ann".into()));
    assert!(c.enter_operator_mode(&said).ok() == Some(true));
    assert!(t::until(5.0, || !s.open() && !win.barcode_window().unwrap().window().is_visible()), "left open in Operator Mode");
    leave();
    password("top secret");
    win.show_settings("security");
    s.0.invoke_restore(7);
    password("top secret");
    assert!(!set.has_password());
    s.0.invoke_cancel();
}
