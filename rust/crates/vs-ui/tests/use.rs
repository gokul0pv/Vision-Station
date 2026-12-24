//! The controls used with a mouse: menus, lists, trees, tabs, panels, dialogs.
//! What happened is written into `said`, one word after another.
use slint::{platform::{Key, WindowEvent}, ComponentHandle, Model, ModelRc, VecModel};
use std::{cell::RefCell, rc::Rc};
use vs_ui::{dialogs, files, follow_theme, rows, testing as t, theme, window};

slint::slint! {
    #[edition = "1.19"]
    import { Theme, AppWindow, MenuButton, ContextMenu, AppMenuBar, MenuRow, RunButton, ComboBox, NumberField, TextField, PasswordField, SearchField, List, ListRow,
        Table, TableRow, Column, Tree, TreeRow, DropPlace, Tabs, SplitHandle, SidePanel, PanelSide, Toast, Slider, Segmented, PropertyForm, Setting, SettingKind, TabPages,
        ColourPicker, Swatch, ScrollPage, TrainingColumns, DialogButtons, Button, CheckBox } from "slint/all.slint";
    export { Theme, SettingKind }
    export component Sized inherits AppWindow { min-width: 300px; min-height: 200px; preferred-width: 640px; preferred-height: 480px; }
    export component Used inherits AppWindow {
        in property <string> name;
        in-out property <string> said;
        in property <[MenuRow]> menu;
        in property <[ListRow]> rows;
        in property <[TableRow]> cells;
        in property <[TreeRow]> tree;
        in property <[Setting]> settings;
        in-out property <length> w: 100px;
        in-out property <float> value: 20;
        in-out property <string> words;
        callback picked(index: int, control: bool, shift: bool);
        public function say(s: string) { said = said == "" ? s : said + " " + s; }
        Rectangle {
            if name == "menu": MenuButton { x: 10px; y: 10px; width: 100px; height: 30px; text: "Add"; menu: root.menu; chosen(id) => { say(id); } about-to-open => { say("open"); } }
            if name == "bar": AppMenuBar { x: 0px; y: 0px; width: parent.width; entries: root.menu; chosen(id) => { say(id); } }
            if name == "context": ContextMenu { x: 0px; y: 0px; width: 300px; height: 200px; entries: root.menu; about-to-open(x, y) => { say("at " + x / 1px + "," + y / 1px); } chosen(id) => { say(id); } }
            if name == "run": RunButton { x: 10px; y: 10px; width: 130px; menu: root.menu; clicked => { say("run"); } chosen(id) => { say(id); } }
            if name == "combo": ComboBox { x: 10px; y: 10px; width: 150px; choices: ["a", "b", "c"]; chosen(i, t) => { say(t); } }
            if name == "number": NumberField { x: 10px; y: 10px; width: 110px; value <=> root.value; maximum: 255; edited(v) => { say("e" + v); } finished(v) => { say("f" + v); } }
            if name == "number": TextField { x: 10px; y: 100px; width: 110px; }
            if name == "text": TextField { x: 10px; y: 10px; width: 110px; text <=> root.words; edited(v) => { say("e:" + v); } accepted(v) => { say("a:" + v); } finished(v) => { say("f:" + v); } }
            if name == "text": SearchField { x: 10px; y: 100px; width: 110px; text: "led"; edited(v) => { say("s:" + v); } }
            if name == "list": List { x: 0px; y: 0px; width: 200px; height: 300px; rows: root.rows; multi: true; movable: true; chosen(i) => { say("c" + i); } double-clicked(i) => { say("d" + i); }
                menu-asked(i, x, y) => { say("m" + i); } moved(a, b) => { say(a + ">" + b); } picked(i, c, s) => { root.picked(i, c, s); } }
            if name == "table": Table { x: 0px; y: 0px; width: 300px; height: 200px; rows: root.cells; columns: [{ title: "A", width: 100px }, { title: "B" }];
                chosen(i) => { say("c" + i); } sort-asked(c, d) => { say("s" + c + (d ? "down" : "up")); } }
            if name == "tree": Tree { x: 0px; y: 0px; width: 300px; height: 200px; rows: root.tree; movable: true; chosen(i) => { say("c" + i); } toggled(i, o) => { say("t" + i + (o ? "open" : "shut")); }
                check-toggled(i) => { say("k" + i); } dropped(a, b, p) => { say(a + (p == DropPlace.before ? "<" : p == DropPlace.after ? ">" : "in") + b); } }
            if name == "tabs": Tabs { x: 0px; y: 0px; width: 400px; documents: true; tabs: [{ text: "One" }, { text: "Two", closable: true }]; chosen(i) => { say("c" + i); } close-asked(i) => { say("x" + i); } menu-asked(i, x, y) => { say("m" + i); } }
            if name == "split": HorizontalLayout { Rectangle { width: root.w; } SplitHandle { size <=> root.w; minimum: 60px; maximum: 200px; released(s) => { say("" + s / 1px); } } Rectangle { } }
            if name == "panel": HorizontalLayout { Rectangle { } SidePanel { title: "Layers"; size: 150px; closed => { say("closed"); } resized(s) => { say("" + s / 1px); } } }
            if name == "form": TabPages { x: 0px; y: 0px; width: 360px; height: 300px; tabs: [{ text: "Settings" }, { text: "Region" }];
                if self.index == 0: PropertyForm { settings: root.settings; number(k, v) => { say(k + v); } toggled(k, o) => { say(k + (o ? "true" : "false")); } chosen(k, i, t) => { say(k + t); } text(k, v) => { say(k + v); } clicked(k) => { say(k); } }
                if self.index == 1: Button { text: "Second"; clicked => { say("second"); } } }
            if name == "train": TrainingColumns { x: 0px; y: 0px; width: 400px; height: 300px; add(l) => { say(l); } }
            if name == "end": DialogButtons { x: 0px; y: 0px; width: 300px; height: 30px; ok => { say("ok"); } cancel => { say("cancel"); } }
        }
        toast := Toast { action: "Undo"; clicked => { say("undo"); } }
        public function note() { toast.show-text("Saved", "pass"); }
        out property <bool> note-open: toast.open;
    }
}

fn m<T: Clone + 'static>(v: Vec<T>) -> ModelRc<T> {
    ModelRc::new(VecModel::from(v))
}

#[test]
fn mouse() {
    t::no_screen();
    let ui = Used::new().unwrap();
    follow_theme!(ui);
    t::show(&ui, 420, 340, 1.0);
    let w = ui.window();
    let open = |name: &str| {
        ui.set_name("".into());
        t::wait(20);
        ui.set_said("".into());
        ui.set_name(name.into());
        t::wait(50);
    };
    let said = |want: &str| {
        t::wait(30);
        assert_eq!(ui.get_said(), want);
        ui.set_said("".into());
    };
    let entry = |id: &str, parent: &str, submenu| MenuRow { id: id.into(), text: format!("Entry {id}").into(), parent: parent.into(), submenu, ..Default::default() };
    let entries = vec![entry("one", "", false), MenuRow { separator: true, ..Default::default() }, MenuRow { disabled: true, ..entry("off", "", false) }, entry("sub", "", true), entry("in", "sub", false), entry("more", "sub", true), entry("deep", "more", false), entry("two", "", false)];

    // a menu under a button: rows 30 high, 6 px and a border around them
    ui.set_menu(m(entries.clone()));
    open("menu");
    t::click(w, 50.0, 25.0);
    said("open");
    t::click(w, 50.0, 44.0 + 7.0 + 15.0);
    said("one");
    t::click(w, 50.0, 25.0);
    t::click(w, 50.0, 44.0 + 7.0 + 30.0 + 13.0 + 15.0);       // switched off: nothing, it stays open
    said("open");
    t::key(w, Key::Escape);
    t::click(w, 50.0, 25.0);
    for k in [Key::DownArrow, Key::DownArrow, Key::DownArrow, Key::Return] {      // past the line, the row that is off, the submenu
        t::key(w, k);
        t::wait(30);
    }
    said("open two");
    // keys that come at once, as after a busy moment: each one counts, and Enter waits for the row
    let burst = |keys: &[Key]| {
        t::click(w, 50.0, 25.0);
        for k in keys {
            let text: slint::SharedString = (*k).into();
            w.dispatch_event(WindowEvent::KeyPressed { text: text.clone() });
            w.dispatch_event(WindowEvent::KeyReleased { text });
        }
        t::wait(200);
    };
    burst(&[Key::DownArrow, Key::DownArrow, Key::DownArrow, Key::Return]);
    said("open two");
    burst(&[Key::DownArrow, Key::Return]);
    said("open one");
    burst(&[Key::DownArrow, Key::DownArrow, Key::Return]);      // a submenu's own row chooses nothing
    said("open");
    t::key(w, Key::Escape);
    burst(&[Key::Return]);
    said("open");
    t::move_to(w, 50.0, 44.0 + 7.0 + 30.0 + 13.0 + 15.0);       // nor does a row that is off
    t::key(w, Key::Return);
    said("");
    t::key(w, Key::Escape);
    t::click(w, 50.0, 25.0);
    t::move_to(w, 50.0, 44.0 + 7.0 + 60.0 + 13.0 + 15.0);
    t::wait(100);
    t::click(w, 200.0, 44.0 + 7.0 + 60.0 + 13.0 + 15.0);      // beside it, in the submenu
    said("open in");
    t::click(w, 50.0, 25.0);
    t::move_to(w, 50.0, 44.0 + 7.0 + 60.0 + 13.0 + 15.0);
    t::wait(100);
    t::move_to(w, 200.0, 44.0 + 7.0 + 60.0 + 13.0 + 45.0);
    t::wait(100);
    t::click(w, 330.0, 44.0 + 7.0 + 60.0 + 13.0 + 45.0);      // and beside that one
    said("open deep");
    let shut = t::picture(w);
    let at = |x: usize, y: usize| shut.as_slice()[y * shut.width() as usize + x];
    assert!([(50, 66), (200, 169), (330, 169)].iter().all(|(x, y)| at(*x, *y) == at(400, 300)), "all three are closed");
    open("context");
    t::right_click(w, 40.0, 50.0);
    t::click(w, 60.0, 50.0 + 7.0 + 15.0);
    said("at 40,50 one");
    open("run");
    t::click(w, 40.0, 25.0);
    t::click(w, 128.0, 25.0);
    t::click(w, 40.0, 49.0 + 7.0 + 15.0);
    said("run one");
    ui.set_menu(m(vec![entry("f", "", true), entry("save", "f", false), entry("r", "", true), entry("go", "r", false)]));
    open("bar");
    t::click(w, 30.0, 15.0);
    t::click(w, 40.0, 32.0 + 7.0 + 15.0);
    said("save");

    // fields
    open("combo");
    t::click(w, 50.0, 25.0);
    t::click(w, 50.0, 43.0 + 5.0 + 28.0 + 14.0);
    said("b");
    t::wheel(w, 50.0, 25.0, -60.0);
    said("c");
    open("number");
    t::wheel(w, 50.0, 25.0, 60.0);                 // not clicked into: the page's wheel
    said("");
    t::click(w, 110.0, 18.0);
    said("e21");
    t::press(w, 110.0, 34.0, slint::platform::PointerEventButton::Left);
    t::wait(500);                                  // held: after 300 ms every 60
    t::release(w, 110.0, 34.0, slint::platform::PointerEventButton::Left);
    let v = ui.get_value();
    assert!((16.0..=19.0).contains(&v), "{v}");
    ui.set_said("".into());
    t::wheel(w, 50.0, 25.0, 60.0);
    t::click(w, 50.0, 115.0);
    said(&format!("e{0} f{0}", v + 1.0));
    open("text");
    t::click(w, 50.0, 25.0);
    t::type_text(w, "ab");
    t::key(w, Key::Return);
    said("e:a e:ab a:ab f:ab");
    t::click(w, 108.0, 115.0);                     // the small x
    said("s:");

    // rows
    ui.set_rows(m((0..8).map(|i| ListRow { text: format!("row {i}").into(), ..Default::default() }).collect()));
    let anchor = std::cell::Cell::new(0);
    let r = ui.get_rows();
    ui.on_picked(move |i, c, s| rows::select(&r, &anchor, i, c, s, |r| &mut r.selected));
    open("list");
    let line = |i: i32| 1.0 + 36.0 * i as f32 + 18.0;
    t::click(w, 50.0, line(1));
    let ctrl: slint::SharedString = Key::Control.into();
    w.dispatch_event(WindowEvent::KeyPressed { text: ctrl.clone() });
    t::click(w, 50.0, line(3));
    w.dispatch_event(WindowEvent::KeyReleased { text: ctrl });
    said("c1 c3");
    assert_eq!(rows::selected(&ui.get_rows(), |r| r.selected), [1, 3]);
    let shift: slint::SharedString = Key::Shift.into();
    w.dispatch_event(WindowEvent::KeyPressed { text: shift.clone() });
    t::click(w, 50.0, line(5));
    w.dispatch_event(WindowEvent::KeyReleased { text: shift });
    assert_eq!(rows::selected(&ui.get_rows(), |r| r.selected), [3, 4, 5]);
    t::wait(1000);
    ui.set_said("".into());
    t::click(w, 50.0, line(2));
    t::click(w, 50.0, line(2));
    said("c2 c2 d2");
    t::right_click(w, 50.0, line(4));
    said("c4 m4");
    t::drag(w, (50.0, line(0)), (50.0, line(3)));
    said("c0 0>3");
    let cell = |s: &str| Cell { text: s.into(), ..Default::default() };
    ui.set_cells(m((0..3).map(|i| TableRow { cells: m(vec![cell(&format!("{i}")), cell("x")]), ..Default::default() }).collect()));
    open("table");
    t::click(w, 40.0, 12.0);
    t::click(w, 40.0, 12.0);
    t::click(w, 200.0, 12.0);
    t::click(w, 40.0, 32.0 + 45.0);
    said("s0up s0down s1up c1");
    let node = |s: &str, depth, parent| TreeRow { text: s.into(), depth, parent, open: parent, ..Default::default() };
    ui.set_tree(m(vec![node("a", 0, true), node("b", 1, false), TreeRow { check: 2, ..node("c", 0, false) }]));
    open("tree");
    t::click(w, 100.0, 16.0);
    t::key(w, Key::LeftArrow);
    t::click(w, 12.0, 16.0);
    said("c0 t0shut t0shut");
    t::click(w, 38.0, 91.0);
    said("k2");
    t::drag(w, (100.0, 91.0), (100.0, 19.0));
    said("c2 2in0");

    // tabs, panels
    open("tabs");
    t::click(w, 30.0, 20.0);
    t::click(w, 130.0, 20.0);
    said("c1");
    t::right_click(w, 130.0, 20.0);
    said("m1");
    open("split");
    t::drag(w, (104.0, 100.0), (154.0, 100.0));
    said("150");
    t::drag(w, (154.0, 100.0), (400.0, 100.0));
    said("200");
    open("panel");
    t::drag(w, (420.0 - 150.0 + 3.0, 100.0), (420.0 - 200.0 + 3.0, 100.0));
    said("200");
    t::click(w, 420.0 - 16.0, 15.0);
    said("closed");

    // the settings of a tool
    let set = |key: &str, kind| Setting { key: key.into(), label: key.into(), kind, maximum: 100.0, step: 1.0, ..Default::default() };
    ui.set_settings(m(vec![Setting { value: 4.0, ..set("n", SettingKind::Number) }, set("t", SettingKind::Text), Setting { text: "on".into(), ..set("c", SettingKind::Check) }, Setting { text: "more".into(), ..set("l", SettingKind::Link) }]));
    open("form");
    let (left, mut y) = (1.0 + 11.0 + 110.0 + 10.0, 34.0 + 1.0 + 11.0);
    t::click(w, left + 30.0, y + 16.0);
    t::key(w, Key::UpArrow);
    y += 33.0 + 7.0;
    t::click(w, left + 30.0, y + 15.0);
    t::type_text(w, "x");
    y += 30.0 + 7.0;
    t::click(w, left + 10.0, y + 10.0);
    y += 20.0 + 7.0;
    t::click(w, left + 10.0, y + 10.0);
    said("n5 tx ctrue l");
    assert_eq!((ui.get_settings().row_data(0).unwrap().value, ui.get_settings().row_data(2).unwrap().on), (5.0, true));
    t::click(w, 110.0, 17.0);
    t::click(w, 40.0, 50.0);
    said("second");
    open("train");
    t::click(w, 80.0, 285.0);
    t::click(w, 320.0, 285.0);
    said("ok ng");
    open("end");
    t::click(w, 160.0, 15.0);
    t::click(w, 260.0, 15.0);
    said("ok cancel");
    ui.invoke_note();
    t::wait(100);
    assert!(ui.get_note_open());
    t::wait(4100);
    assert!(!ui.get_note_open(), "the note goes by itself");

    // dialogs: Enter keeps the work, Escape changes nothing
    let got = Rc::new(RefCell::new(Vec::new()));
    let put = |s: &str| { let (g, s) = (got.clone(), s.to_string()); move |v: String| g.borrow_mut().push(s + &v) };
    for (key, want) in [(Key::Return, "Save"), (Key::Escape, "Cancel")] {
        let p = put("");
        dialogs::confirm_unsaved(Some(w), "this model", move |a| p(format!("{a:?}")));
        let d = t::dialog(460, 140);
        // the window under it takes nothing
        ui.set_name("end".into());
        t::click(w, 160.0, 15.0);
        assert_eq!((ui.get_said().as_str(), window::modals()), ("", 1));
        t::key(&d, key);
        t::wait(20);
        assert_eq!((got.borrow_mut().pop().as_deref(), window::modals()), (Some(want), 0));
    }
    t::click(w, 160.0, 15.0);
    said("ok");
    let p = put("");
    dialogs::number(Some(w), "Board", "How many", 3.0, 1.0, 9.0, 0, move |v| p(format!("{v:?}")));
    let d = t::dialog(460, 160);
    t::type_text(&d, "7");
    t::key(&d, Key::Return);
    assert_eq!(got.borrow_mut().pop().unwrap(), "Some(7.0)");
    let a = dialogs::Ask { asks: dialogs::Asks::Words { start: "".into(), placeholder: "name".into(), secret: false }, refuse: Some(Box::new(|r| r.words.is_empty().then(|| "Type a name.".into()))), ..dialogs::Ask::new(dialogs::Kind::Plain, "Name", "Name:", &["OK", "Cancel"]) };
    let p = put("");
    dialogs::ask(Some(w), a, move |r| p(r.words));
    let d = t::dialog(460, 180);
    t::key(&d, Key::Return);
    assert_eq!(window::modals(), 1, "an empty name is refused");
    t::type_text(&d, "Fan");
    t::key(&d, Key::Return);
    assert_eq!(got.borrow_mut().pop().unwrap(), "Fan");
    let p = put("");
    dialogs::colour(Some(w), "Colour", "#0078D7", Some(("#0078D7".into(), "NG".into())), move |c| p(format!("{c:?}")));
    let d = t::dialog(460, 320);
    t::key(&d, Key::Return);
    assert_eq!(window::modals(), 1, "the other result has this colour");
    t::key(&d, Key::Escape);
    assert_eq!(got.borrow_mut().pop().unwrap(), "None");

    // the same without looking for the buttons: what is asked, and an answer by name
    assert_eq!(dialogs::asked(), None);
    let (p, q) = (put("first "), put("second "));
    let owner = ui.as_weak();
    dialogs::question(Some(w), "Delete", "Delete this job?", false, move |yes| {
        p(format!("{yes}"));
        dialogs::message(Some(owner.unwrap().window()), dialogs::Kind::Info, "Deleted", "The job is gone.", move || q("ok".into()));
    });
    let words = |b: &[&str]| b.iter().map(|b| b.to_string()).collect::<Vec<_>>();
    assert_eq!(dialogs::asked(), Some(("Delete".into(), "Delete this job?".into(), words(&["Yes", "No"]))));
    dialogs::answer("Yes");
    assert_eq!((got.borrow_mut().pop().unwrap().as_str(), window::modals()), ("first true", 1));
    assert_eq!(dialogs::asked(), Some(("Deleted".into(), "The job is gone.".into(), words(&["OK"]))));
    dialogs::answer("OK");
    assert_eq!((got.borrow_mut().pop().unwrap().as_str(), dialogs::asked(), window::modals()), ("second ok", None, 0));
    let a = dialogs::Ask { refuse: Some(Box::new(|r| (r.button == 0).then(|| "Not now.".into()))), ..dialogs::Ask::new(dialogs::Kind::Plain, "Go", "Go on?", &["OK", "Cancel"]) };
    let p = put("");
    dialogs::ask(Some(w), a, move |r| p(format!("{}", r.button)));
    dialogs::answer("OK");
    assert!(dialogs::asked().is_some() && got.borrow().is_empty(), "refused: it is still open");
    dialogs::answer("Cancel");
    assert_eq!((got.borrow_mut().pop().as_deref(), dialogs::asked()), (Some("1"), None));

    // a window without a kept size has the one it asks for, not its smallest
    let size = |w: &Sized| { let s = w.window().size(); (s.width, s.height) };
    let make = || { let s = Sized::new().unwrap(); follow_theme!(s); s };
    let (one, two, three) = (make(), make(), make());
    one.window().set_size(slint::LogicalSize::new(300.0, 200.0));        // Slint on a real screen, before the first show
    window::show(&one, &serde_json::Value::Null);
    window::show(&two, &serde_json::json!({"w": 500, "h": 400}));
    assert_eq!((size(&one), size(&two)), ((640, 480), (500, 400)));
    one.hide().unwrap();
    one.window().set_size(slint::LogicalSize::new(700.0, 450.0));       // as if pulled by hand: opened again it stays so
    window::show(&one, &serde_json::Value::Null);
    assert_eq!(size(&one), (700, 450));
    window::open_modal(Some(w), &three, || true);
    assert_eq!(size(&three), (640, 480));
    window::close_modal(&three);

    // the system's file window: its owner takes no clicks, the answer comes later
    let got = Rc::new(RefCell::new(vec![]));
    let (say, shut) = (got.clone(), || ui.global::<Theme>().get_blocked());
    t::next_files(&["/a/b.png"]);
    files::ask_open(Some(w), "Open", std::path::Path::new(""), "", move |p| say.borrow_mut().push(p));
    assert!(shut() && got.borrow().is_empty());
    t::wait(20);
    assert!(!shut());
    let say = got.clone();
    files::ask_folder(Some(w), "Folder", std::path::Path::new(""), move |p| say.borrow_mut().push(p));     // as if cancelled
    t::wait(20);
    assert!(!shut());
    assert_eq!(*got.borrow(), [Some("/a/b.png".into()), None]);

    // closed windows are forgotten
    drop((one, two, three));
    for _ in 0..50 {
        let short = Sized::new().unwrap();
        follow_theme!(short);
    }
    assert!(theme::followed() <= 4, "{} windows are kept", theme::followed());

    // another thread
    let bar = dialogs::progress(Some(w), "Training", "Working...", None).unwrap();
    let b = bar.clone();
    std::thread::spawn(move || { b.set(Some(0.5), Some("Half")); b.close(); });
    assert!(t::until(5.0, || window::modals() == 0));
    // what a window does with a Controller's event: on this thread, in order, the last one too
    let (home, weak, got) = (std::thread::current().id(), ui.as_weak(), std::sync::Arc::new(std::sync::Mutex::new(vec![])));
    ui.set_said("".into());
    let g = got.clone();
    std::thread::spawn(move || for i in 0..3 {
        let (weak, g) = (weak.clone(), g.clone());
        window::on_window_thread(move || {
            g.lock().unwrap().push((i, std::thread::current().id() == home));
            weak.unwrap().invoke_say(format!("{i}").into());
        });
    }).join().unwrap();
    assert!(got.lock().unwrap().is_empty(), "not before the window thread takes its turn");
    t::wait(10);
    assert_eq!(*got.lock().unwrap(), [(0, true), (1, true), (2, true)]);
    said("0 1 2");
}
