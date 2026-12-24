//! The gallery window with something in every control.
use slint::{ComponentHandle, Model, ModelRc, VecModel};
use vs_ui::{chart, design, dialogs, follow_theme, icons, picker, picture, theme};

slint::slint! {
    #[edition = "1.19"]
    import { Gallery, GalleryData, Theme } from "examples/gallery/gallery.slint";
    export { Gallery, GalleryData, Theme }
}

fn m<T: Clone + 'static>(v: Vec<T>) -> ModelRc<T> {
    ModelRc::new(VecModel::from(v))
}
fn row(id: &str, text: &str, icon: &str, parent: &str, submenu: bool) -> MenuRow {
    MenuRow { id: id.into(), text: text.into(), icon: icon.into(), parent: parent.into(), submenu, ..Default::default() }
}
fn cell(text: &str, tone: &str) -> Cell {
    Cell { text: text.into(), tone: tone.into(), dot: tone.into(), ..Default::default() }
}
fn swatch(hex: &str) -> Swatch {
    let c = design::from_hex(hex);
    Swatch { colour: c, hex: hex.into(), ink: design::ink_on(c), blocked_by: if hex == "#107C10" { "NG".into() } else { "".into() } }
}

pub fn make() -> Gallery {
    let ui = Gallery::new().unwrap();
    follow_theme!(ui);
    let g = ui.global::<GalleryData>();
    let mut bar = vec![row("file", "File", "", "", true), row("run", "Run", "", "", true), row("help", "Help", "", "", true)];
    bar.push(MenuRow { keys: "Ctrl+O".into(), ..row("open", "Open...", "open", "file", false) });
    bar.push(MenuRow { keys: "Ctrl+S".into(), ..row("save", "Save", "save", "file", false) });
    bar.push(MenuRow { separator: true, parent: "file".into(), ..Default::default() });
    bar.push(row("recent", "Recent", "history", "file", true));
    bar.push(row("r1", "LED panel rev C", "job", "recent", false));
    bar.push(row("r2", "Fan front", "job", "recent", false));
    bar.push(MenuRow { disabled: true, ..row("exit", "Exit", "", "file", false) });
    bar.push(MenuRow { checked: true, ..row("grid", "Show grid", "", "run", false) });
    bar.push(row("about", "About", "info", "help", false));
    g.set_bar(m(bar));
    g.set_menu(m(vec![row("a", "Find a part", "tool:align", "", true), row("a1", "Find circle", "tool:find_circle", "a", false), row("a2", "Find line", "tool:find_line", "a", false),
        MenuRow { separator: true, ..Default::default() }, row("b", "Read text", "tool:ocr", "", false), row("c", "Read a code", "tool:code_read", "", false)]));
    let job = |t: &str, icon: &str, d: &str, tone: &str| ListRow { text: t.into(), icon: icon.into(), detail: d.into(), tone: tone.into(), dot: tone.into(), ..Default::default() };
    g.set_jobs(m(vec![ListRow { heading: true, text: "Views".into(), ..Default::default() }, job("Run View", "run_view", "", ""), job("Production History", "history", "", ""),
        ListRow { heading: true, text: "Jobs".into(), ..Default::default() }, job("LED panel rev C", "", "Reject", "fail"), job("Fan front", "", "Accept", "pass"),
        ListRow { disabled: true, ..job("Not trained", "", "", "") }]));
    let col = |t: &str, w: f32| Column { title: t.into(), width: w, ..Default::default() };
    g.set_columns(m(vec![col("Time", 90.0), col("Job", 150.0), col("Result", 100.0), Column { right: true, ..col("Cycle", 80.0) }, col("Failed tools", 0.0)]));
    g.set_table(m((0..200).map(|i| TableRow {
        cells: m(vec![cell(&format!("18:{:02}:{:02}", i / 60, i % 60), ""), cell("LED panel rev C", ""), if i % 3 == 0 { cell("Reject", "fail") } else { cell("Accept", "pass") },
            cell(&format!("{} ms", 600 + i * 7 % 200), ""), cell(if i % 3 == 0 { "led_row, led_colours, lot_code" } else { "" }, "")]),
        ..Default::default()
    }).collect()));
    g.set_tree_columns(m(vec![col("Check", 0.0), col("Result", 80.0), Column { right: true, ..col("Time", 70.0) }]));
    let t = |id: &str, icon: &str, depth, parent: bool, tone: &str| TreeRow { id: id.into(), text: id.into(), icon: icon.into(), depth, parent, open: parent,
        cells: m(vec![cell(if tone == "pass" { "PASS" } else { "FAIL" }, tone), cell("0.7 ms", "")]), ..Default::default() };
    g.set_tree(m(vec![t("locate_part", "tool:align", 0, true, "pass"), t("scale", "tool:calibrate_scale", 1, false, "pass"), t("led_row", "tool:count_blob", 1, false, "fail"),
        TreeRow { check: 2, ..t("led_lit", "tool:led_glow", 0, false, "pass") }, TreeRow { check: 3, ..t("corner_screws", "tool:count_template", 0, false, "fail") }]));
    let w = ui.as_weak();
    g.on_toggled(move |i, on| {
        let t = w.unwrap().global::<GalleryData>().get_tree();
        t.set_row_data(i as usize, TreeRow { open: on, ..t.row_data(i as usize).unwrap() });
    });
    let w = ui.as_weak();
    g.on_dropped(move |from, onto, place| w.unwrap().global::<GalleryData>().set_last(format!("{from} {onto} {place:?}").into()));
    let grad: Vec<u8> = (0..60 * 90).flat_map(|i| [(i % 90) as u8 * 2, (i / 90) as u8 * 4, 120]).collect();
    g.set_thumbs(m((1..9).map(|i| Thumb { picture: picture::from_bgr(90, 60, 270, &grad), text: format!("part_{i:03}").into(), ..Default::default() }).collect()));
    let bar = |l: &str, v: f32, f: f32, t: &str| ChartBar { label: l.into(), value: v, failed: f, tone: t.into(), ..Default::default() };
    g.set_pareto(m(vec![bar("led_row", 38.0, 0.0, "fail"), bar("lot_code", 21.0, 0.0, "fail"), bar("corner_screws", 6.0, 0.0, "fail")]));
    g.set_hours(m((8..16).map(|h| bar(&format!("{h}"), 40.0 + (h * 13 % 55) as f32, (h % 4) as f32 * 4.0, "")).collect()));
    let y: Vec<f64> = (0..40).map(|i| 92.0 + 6.0 * (i as f64 * 0.5).sin()).collect();
    g.set_lines(m(vec![ChartLine { path: chart::line(&y, 80.0, 100.0).into(), ..Default::default() }]));
    g.set_swatches(m(picker::WINDOWS_COLOURS.iter().map(|c| swatch(c)).collect()));
    g.set_recent(m(["#0078D7", "#2FD46B", "#FF4D4F"].iter().map(|c| swatch(c)).collect()));
    g.set_icons(m(icons::names().iter().map(|n| (*n).into()).collect()));
    let set = |key: &str, label: &str, kind, help: &str| Setting { key: key.into(), label: label.into(), kind, help: help.into(), maximum: 1e6, step: 1.0, ..Default::default() };
    let tick = |key: &str, text: &str, on| Setting { text: text.into(), on, ..set(key, "", SettingKind::Check, "") };
    let num = |key: &str, label: &str, value: f32, help: &str| Setting { value, ..set(key, label, SettingKind::Number, help) };
    let dark = |help| set("dark", "Dark features", SettingKind::Check, help);
    let threshold = |help| Setting { text: "otsu".into(), ..set("threshold", "Threshold", SettingKind::Text, help) };
    g.set_settings(m(vec![tick("enabled", "Run this tool", true), tick("critical", "A failure rejects the part", true),
        Setting { choices: m(["hsv_v", "grey"].map(Into::into).to_vec()), ..set("channel", "Channel", SettingKind::Choice, "") }, threshold(""), dark(""),
        num("open", "Noise filter (px)", 3.0, ""), num("min", "Minimum area (px)", 40.0, ""), num("max", "Maximum area (px)", 1e6, ""), num("expect", "Expected count", 4.0, ""), num("group", "Row grouping (px)", 20.0, ""),
        Setting { text: "[1,".into(), problem: "'[1,' is not a list - not applied.".into(), ..set("list", "Counts", SettingKind::Text, "") },
        Setting { value: 40.0, maximum: 100.0, unit: " %".into(), ..set("sens", "Sensitivity", SettingKind::Slider, "") }, Setting { on: true, disabled: true, ..set("sw", "Compare", SettingKind::Switch, "") }]));
    g.set_simple(m(vec![tick("enabled", "Run this check", true), tick("critical", "A failure rejects the part", true), num("expect", "Expected count", 4.0, "How many should be found. Any other number fails the check."),
        threshold("Brightness that counts as 'lit', 0 to 255 - or 'otsu' to choose it automatically."), dark("Tick when the things to count are darker than their background."),
        num("min", "Minimum area (px)", 40.0, "Ignore anything smaller than this many pixels. Raise it to remove noise."), Setting { text: "Show all settings  (8)".into(), ..set("all", "", SettingKind::Link, "") }]));
    let w = ui.as_weak();
    g.on_act(move |id| {
        let ui = w.unwrap();
        ui.global::<GalleryData>().set_last(id.clone());
        match id.as_str() {
            "dark" => { theme::apply(if theme::is_dark() { "light" } else { "dark" }); }
            "glass" => theme::set_glass(!theme::look().glass),
            "ask" => {
                let w = w.clone();
                dialogs::confirm_unsaved(Some(ui.window()), "this model", move |a| {
                    let ui = w.unwrap();
                    ui.global::<GalleryData>().set_last(format!("{a:?}").into());
                    dialogs::text(Some(ui.window()), "New job", "Name of the job:", "Fan front", |_| {});
                });
            }
            _ => {}
        }
    });
    ui
}
