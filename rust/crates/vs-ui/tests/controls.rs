//! Every control in every state against Python's (tools/record_controls.py):
//! the box of what is drawn, and the colours at a few points of it.
//! VS_UI_CELLS=<folder>: also writes the pictures, beside Python's.
use serde_json::Value;
use slint::ComponentHandle;
use vs_ui::{follow_theme, testing as t, theme};

slint::slint! {
    #[edition = "1.19"]
    import { Theme, Button, ButtonKind, LinkButton, BigChoice, ToolButton, RunButton, TextField, NumberField, ComboBox, CheckBox, RadioButton, Switch,
        Slider, ProgressBar, Segmented, Body, Title, PageTitle, SectionTitle, Caption, Hint, StatusLine, Badge, Pill, Kpi, Tabs, AppMenuBar, MenuList,
        List, ListRow, Table, Tree, FormGroup, FormRow } from "slint/all.slint";
    export { Theme }
    export component OneCell inherits Window {
        in property <string> name;
        in property <bool> on: true;
        background: Theme.page;
        default-font-family: Theme.font;
        default-font-size: 9.75pt;
        VerticalLayout {
            padding: 10px;
            alignment: start;
            HorizontalLayout {
                alignment: start;
                if name == "button": Button { text: "Secondary"; enabled: on; }
                if name == "primary": Button { text: "Primary"; primary: true; enabled: on; }
                if name == "flat": Button { text: "Flat"; kind: ButtonKind.flat; enabled: on; }
                if name == "button-checked": Button { text: "Checked"; checked: true; }
                if name == "button-icon": Button { text: "Save"; icon: "save"; }
                if name == "link": LinkButton { text: "Open in Tool Editor"; }
                if name == "choice-big": BigChoice { width: 240px; title: "Open a project"; detail: "One already set up"; icon: "open"; }
                if name == "tool-text": ToolButton { text: "Continuous"; icon: "run_continuous"; enabled: on; }
                if name == "tool-icon": ToolButton { icon: "grid"; }
                if name == "tool-checked": ToolButton { icon: "grid"; checked: true; }
                if name == "tool-tile": ToolButton { icon: "open"; tile: true; }
                if name == "run": RunButton { enabled: on; }
                if name == "run-menu": RunButton { menu: [{ text: "Normal run" }]; }
                if name == "tool-words": ToolButton { text: "Fit"; }
                if name == "tool-bar": ToolButton { icon: "fit"; bar: true; }
                if name == "running": RunButton { text: "Stop"; icon: "stop"; running: true; }
                if name == "field": TextField { width: 180px; text: "LED panel rev C"; enabled: on; }
                if name == "field-empty": TextField { width: 180px; placeholder: "192.168.0.10"; }
                if name == "field-invalid": TextField { width: 180px; text: "not good"; invalid: true; }
                if name == "number": NumberField { width: 110px; value: 150; maximum: 255; enabled: on; }
                if name == "number-special": NumberField { width: 120px; value: 0; decimals: 2; maximum: 1000; unit: " fps"; special: "Maximum"; }
                if name == "number-unit": NumberField { width: 120px; value: 1.5; decimals: 2; maximum: 1000; unit: " ms"; }
                if name == "list-drop": ComboBox { width: 160px; choices: ["hsv_v", "grey", "red"]; enabled: on; }
                if name == "check-on": CheckBox { text: "Ticked"; checked: true; enabled: on; }
                if name == "check-off": CheckBox { text: "Empty"; }
                if name == "check-some": CheckBox { text: "Some"; partial: true; }
                if name == "radio-on": RadioButton { text: "Free run"; checked: true; enabled: on; }
                if name == "radio-off": RadioButton { text: "Trigger"; }
                if name == "switch-on": Switch { checked: true; enabled: on; }
                if name == "switch-off": Switch { enabled: on; }
                if name == "slider": Slider { width: 180px; value: 40; enabled: on; }
                if name == "progress": ProgressBar { width: 180px; value: 0.6; }
                if name == "modes": Segmented { choices: ["Run", "Build", "History"]; icons: ["job", "build", "history"]; }
                if name == "words-body": Body { text: "Body text, 9.75 points"; }
                if name == "words-title": Title { text: "Settings page"; }
                if name == "words-page": PageTitle { text: "Page title"; }
                if name == "words-section": SectionTitle { text: "Buttons"; }
                if name == "words-caption": Caption { text: "Caption"; }
                if name == "words-hint": Hint { text: "A hint"; }
                if name == "words-status": StatusLine { text: "Connected"; tone: "pass"; }
                for tone in ["pass", "fail", "warn", "idle"]: HorizontalLayout {
                    if name == "badge-" + tone: Badge { text: "ACCEPT"; tone: tone; }
                    if name == "pill-" + tone: Pill { text: "ACCEPT"; tone: tone; }
                }
                if name == "kpi": Kpi { caption: "Yield"; value: "98.6%"; tone: "pass"; }
                if name == "tabs": Tabs { width: 240px; tabs: [{ text: "Settings" }, { text: "Region" }]; }
                if name == "menu-bar": AppMenuBar { width: 240px; entries: [{ id: "f", text: "File" }, { id: "r", text: "Run" }, { id: "h", text: "Help" }]; }
                if name == "menu": MenuList { entries: [{ text: "Open...", icon: "open" }, { text: "Save", icon: "save" }, { separator: true }, { text: "Exit", disabled: true }]; }
                if name == "rows": List { width: 240px; height: 110px; rows: [{ text: "Fan front", icon: "job" }, { text: "LED panel rev C", icon: "job" }, { text: "Not trained", icon: "job" }]; current: 1; }
                if name == "sidebar": List { width: 240px; height: 110px; sidebar: true; rows: [{ text: "Run View", icon: "job" }, { text: "Production History", icon: "job" }, { text: "LED panel rev C", icon: "job" }]; current: 1; }
                if name == "tree": Tree { width: 240px; height: 130px; current: 1; rows: [{ text: "locate_part", icon: "job", parent: true, open: true }, { text: "scale", icon: "job", depth: 1 }, { text: "led_row", icon: "job", depth: 1 }]; }
                if name == "table": Table { width: 240px; height: 130px; columns: [{ title: "Value", width: 84px }, { title: "Reading" }];
                    rows: [{ cells: [{ text: "count" }, { text: "4" }] }, { cells: [{ text: "threshold" }, { text: "128" }] }]; }
                if name == "form": FormGroup {
                    width: 380px;
                    title: "Connection";
                    footer: "An IP address always works.";
                    FormRow { first: true; label: "Address"; help: "The camera's IP address"; TextField { width: 146px; text: "192.168.0.10"; } }
                    FormRow { label: "Trigger from the line"; Switch { checked: true; } }
                }
            }
        }
    }
    export component Played inherits Window {
        in property <string> kind;
        in property <float> lo;
        in property <float> hi;
        in property <float> step;
        in property <int> decimals;
        in property <[string]> choices;
        in property <[ListRow]> rows;
        in-out property <float> value;
        in-out property <int> index;
        in-out property <bool> on;
        VerticalLayout {
            alignment: start;
            if kind == "number": NumberField { width: 200px; value <=> root.value; minimum: lo; maximum: hi; step: step; decimals: decimals; }
            if kind == "slider": Slider { width: 200px; value <=> root.value; minimum: lo; maximum: hi; step: step; }
            if kind == "choice": ComboBox { width: 200px; choices: choices; index <=> root.index; }
            if kind == "rows": List { width: 200px; height: 280px; rows: rows; current <=> root.index; }
            if kind == "tick": CheckBox { text: "Tick"; checked <=> root.on; }
            if kind == "switch": Switch { checked <=> root.on; }
        }
    }
}

/// Words are drawn by another program than Qt: their ends, and widths that
/// come from them, may lie this much apart.
const WORDS: i64 = 2;
/// See-through colours over the page: Slint's renderer rounds them down, up to
/// this much of 255. (Every colour itself is compared exactly in design.rs.)
const BLEND: i64 = 3;

fn model<T: Clone + 'static>(v: Vec<T>) -> slint::ModelRc<T> {
    slint::ModelRc::new(slint::VecModel::from(v))
}

/// The same keys as in Python lead to the same values, one after another.
fn keys() -> Vec<String> {
    use slint::platform::Key;
    let plays: Vec<Value> = serde_json::from_str(include_str!("cases/keys.json")).unwrap();
    let (mut n, mut bad) = (0, vec![]);
    for p in &plays {
        let (kind, a) = (p[0].as_str().unwrap(), |i: usize| p[1][i].as_f64().unwrap_or(0.0) as f32);
        let ui = Played::new().unwrap();
        ui.set_kind(kind.into());
        match kind {
            "number" | "slider" => {
                ui.set_lo(a(0));
                ui.set_hi(a(1));
                ui.set_step(a(2));
                ui.set_decimals(a(3) as i32);
                ui.set_value(a(if kind == "number" { 4 } else { 3 }));
            }
            "choice" => {
                ui.set_choices(model((0..a(0) as i32).map(|i| format!("choice {i}").into()).collect()));
                ui.set_index(a(1) as i32);
            }
            "rows" => {
                let off: Vec<i64> = p[1][1].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
                ui.set_rows(model((0..a(0) as i64).map(|i| ListRow { text: format!("row {i}").into(), disabled: off.contains(&i), ..Default::default() }).collect()));
            }
            _ => {}
        }
        t::show(&ui, 400, 300, 1.0);
        t::key(ui.window(), Key::Tab);
        let mut done = String::new();
        for k in p[2].as_array().unwrap() {
            let at = |i: usize| k[0][i].as_f64().unwrap() as f32;
            let name = k[0].as_str().or(k[0][0].as_str()).unwrap();
            let key = [("Up", Key::UpArrow), ("Down", Key::DownArrow), ("PageUp", Key::PageUp), ("PageDown", Key::PageDown), ("Home", Key::Home), ("End", Key::End),
                ("Left", Key::LeftArrow), ("Right", Key::RightArrow), ("Enter", Key::Return), ("Back", Key::Backspace), ("Space", Key::Space)].into_iter().find(|x| x.0 == name);
            match key {
                _ if name == "click" => t::click(ui.window(), at(1), 12.0),
                _ if name == "wheel" => t::wheel(ui.window(), 100.0, 12.0, 60.0 * at(1)),
                _ if name == "drag" => {
                    t::press(ui.window(), at(1), 12.0, slint::platform::PointerEventButton::Left);
                    t::move_to(ui.window(), at(2), 12.0);
                    t::release(ui.window(), at(2), 12.0, slint::platform::PointerEventButton::Left);
                }
                Some((_, key)) => t::key(ui.window(), key),
                None => t::type_text(ui.window(), name),
            }
            done += &format!("{} ", if k[0].is_array() { k[0].to_string() } else { name.into() });
            let have = match kind { "number" | "slider" => vs_ui::exact(ui.get_value()), "choice" | "rows" => ui.get_index() as f64, _ => ui.get_on() as i32 as f64 };
            n += 1;
            if (have - k[1].as_f64().unwrap()).abs() > 1e-6 {
                bad.push(format!("{kind} {}: after {done}: {have}, Python {}", p[1], k[1]));
                break;
            }
        }
    }
    println!("{n} keys and mouse moves, {} of {} hands differ", bad.len(), plays.len());
    bad
}

#[test]
fn same_as_python() {
    t::no_screen();
    let bad = [controls(), keys()].concat();
    assert!(bad.is_empty(), "{} differ:\n{}", bad.len(), bad.join("\n"));
}

/// Boxes and colours of every control in every state.
fn controls() -> Vec<String> {
    let cases: serde_json::Map<String, Value> = serde_json::from_str(include_str!("cases/controls.json")).unwrap();
    let pictures = std::env::var("VS_UI_CELLS").ok();
    let (mut bad, mut n) = (vec![], 0);
    for (key, want) in &cases {
        let [mode, name, state] = key.split('/').collect::<Vec<_>>()[..] else { panic!("{key}") };
        theme::apply(mode);
        let ui = OneCell::new().unwrap();
        follow_theme!(ui);
        ui.set_name(name.into());
        ui.set_on(state != "disabled");
        let (w, num) = (ui.window(), |v: &Value| v.as_i64().unwrap());
        t::show(&ui, num(&want["cell"][0]) as u32, num(&want["cell"][1]) as u32, 1.0);
        match state {
            "hover" => t::move_to(w, 10.0 + num(&want["size"][0]) as f32 / 2.0, 10.0 + num(&want["size"][1]) as f32 / 2.0),
            "pressed" => t::press(w, 10.0 + num(&want["size"][0]) as f32 / 2.0, 10.0 + num(&want["size"][1]) as f32 / 2.0, slint::platform::PointerEventButton::Left),
            "focus" => t::key(w, slint::platform::Key::Tab),
            _ => {}
        }
        t::wait(200);
        let p = t::picture(w);
        if let Some(d) = &pictures {
            t::save(w, format!("{d}/{mode}/{name}-{state}.rs.png"));
        }
        let (pw, px) = (p.width() as i64, p.as_slice());
        let at = |x: i64, y: i64| { let c = px[(y * pw + x) as usize]; [c.r as i64, c.g as i64, c.b as i64] };
        let page = at(1, 1);
        let drawn: Vec<(i64, i64)> = (0..px.len() as i64).map(|i| (i % pw, i / pw)).filter(|(x, y)| at(*x, *y).iter().zip(page).any(|(a, b)| (a - b).abs() > 3)).collect();
        let (x0, x1) = (drawn.iter().map(|d| d.0).min().unwrap_or(0), drawn.iter().map(|d| d.0).max().unwrap_or(-1));
        let (y0, y1) = (drawn.iter().map(|d| d.1).min().unwrap_or(0), drawn.iter().map(|d| d.1).max().unwrap_or(-1));
        let (have, box_) = ([x0, y0, x1 - x0 + 1, y1 - y0 + 1], &want["box"]);
        // a form ends with the words under its box; the box's own edges are among its colours
        let words = |i| i == 2 || i == 3 && name == "form" || want["colours"] == serde_json::json!([]);
        if have.iter().enumerate().any(|(i, h)| (h - num(&box_[i])).abs() > if words(i) { WORDS } else { 0 }) {
            bad.push(format!("{key}: box {have:?}, Python {box_}"));
        }
        n += 1;
        for c in want["colours"].as_array().unwrap() {
            let place = |v: &Value, from: i64, size: i64| from + match v.as_i64() { None => size / 2, Some(v) if v < 0 => size + v, Some(v) => v };
            let (x, y) = (place(&c[0], x0, have[2]), place(&c[1], y0, have[3]));
            let have = at(x.clamp(0, pw - 1), y.clamp(0, p.height() as i64 - 1));
            if have.iter().zip(c[2].as_array().unwrap()).any(|(a, b)| (a - num(b)).abs() > BLEND) {
                bad.push(format!("{key}: colour at {},{} {have:?}, Python {}", c[0], c[1], c[2]));
            }
            n += 1;
        }
        // icon and words inside it: their own box
        if let Some(i) = want["inside"].as_array().map(|i| i.iter().map(num).collect::<Vec<_>>()) {
            let (l, t, r, b) = (x0 + i[0], y0 + i[1], x1 + 1 - i[2], y1 + 1 - i[3]);
            let fill = at(l, t);
            let hit: Vec<_> = (t..b).flat_map(|y| (l..r).map(move |x| (x, y))).filter(|(x, y)| at(*x, *y).iter().zip(fill).any(|(a, b)| (a - b).abs() > 60)).collect();
            let (left, right) = (hit.iter().map(|h| h.0).min().unwrap_or(0), hit.iter().map(|h| h.0).max().unwrap_or(0));
            let (top, bottom) = (hit.iter().map(|h| h.1).min().unwrap_or(0), hit.iter().map(|h| h.1).max().unwrap_or(0));
            let have = [left - x0, top - y0, right - left + 1, bottom - top + 1];
            if have.iter().zip(&i[4..]).any(|(a, b)| (a - b).abs() > WORDS) {
                bad.push(format!("{key}: box of what is inside {have:?}, Python {:?}", &i[4..]));
            }
            n += 1;
        }
    }
    println!("{n} boxes and colours of {} pictures, {} differ", cases.len(), bad.len());
    bad
}
