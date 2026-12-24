//! One picture per state of the display, saved as .check/canvas/rust-*.png, to
//! lay beside Python's (tools/look_canvas.py does the same to the original).
#[path = "../examples/window/ui.rs"]
mod ui;
use slint::platform::PointerEventButton as B;
use slint::ComponentHandle;
use vs_canvas::*;
use vs_ui::testing as t;

#[test]
fn pictures_to_look_at() {
    t::no_screen();
    let out = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.check/canvas");
    std::fs::create_dir_all(out).unwrap();
    for look in ["light", "dark"] {
        vs_ui::theme::apply(look);
        let (ui, hub) = ui::make();
        ui.set_second(false);
        t::show(&ui, 763, 640, 1.0);
        t::wait(50);
        let (w, d) = (ui.window(), hub.display(0, Options::default()));
        let shot = |n: &str| {
            t::wait(20);
            t::save(w, format!("{out}/rust-{n}-{look}.png"));
        };
        let select = |ids: &[&str]| d.edit(|v| v.canvas.select_ids(&ids.iter().map(|i| i.to_string()).collect::<Vec<_>>()));
        let at = |x: f64, y: f64| d.edit(|v| {
            let (l, t, ..) = v.canvas.viewport();
            let q = v.canvas.from_picture(p(x, y));
            (8.0 + l as f32 + q.x.round() as f32, 8.0 + t as f32 + q.y.round() as f32)
        });
        let to = |x: f64, y: f64| t::move_to(w, at(x, y).0, at(x, y).1);
        shot("plain");
        for (n, ids) in [("selected", &["Connector"][..]), ("turned", &["Label"]), ("polygon", &["Cable"]), ("locked", &["Pad"]),
            ("several", &["Connector", "Screw", "Label", "Cable", "Pad", "Off"])] {
            select(ids);
            shot(n);
        }
        select(&[]);
        d.edit(|v| v.set_note("Showing the last inspection.", Some("Show Teach picture")));
        d.set_mode(Mode::DrawRect);
        let (x, y) = at(600.0, 450.0);
        t::press(w, x, y, B::Left);
        to(725.0, 550.0);
        to(850.0, 650.0);
        shot("drawing");
        // ui.rs takes the area up and selects it, look_canvas.py does not
        let (x, y) = at(850.0, 650.0);
        t::release(w, x, y, B::Left);
        d.edit(|v| {
            v.canvas.sync_regions(&ui::job().0, Some(&serde_json::json!({ "tools": ui::job().1 })));
            v.set_note("", None);
        });
        d.set_mode(Mode::DrawPolygon);
        for (x, y) in [(600.0, 450.0), (850.0, 480.0), (800.0, 650.0)] {
            t::click(w, at(x, y).0, at(x, y).1);
        }
        to(640.0, 640.0);
        assert_eq!(d.edit(|v| v.canvas.debug_state().pending.len()), 3, "a click where a drag began just now is no double click");
        shot("tracing");
        d.set_mode(Mode::Select);
        select(&["Screw"]);
        d.edit(|v| {
            v.canvas.show_grid = true;
            v.canvas.zoom_100();
            (0..11).for_each(|_| v.canvas.zoom(1.25, None));
        });
        shot("grid");
    }
}

/// Share of the pixels that are clearly another colour, in ten thousandths.
fn unlike(a: &tiny_skia::Pixmap, file: &str) -> usize {
    let b = vs_engine::imio::imread(std::path::Path::new(file), vs_cv::ops::IMREAD_COLOR)
        .unwrap_or_else(|| panic!("{file}: make it with tools/look_canvas.py"));
    assert_eq!((a.width() as usize, a.height() as usize), (b.cols(), b.rows()), "{file}");
    let n = a.pixels().iter().enumerate().filter(|(i, q)| {
        let w = &b.row::<u8>(i / b.cols())[i % b.cols() * 3..][..3];
        [(q.red(), w[2]), (q.green(), w[1]), (q.blue(), w[0])].iter().any(|(x, y)| x.abs_diff(*y) > 40)
    }).count();
    n * 10_000 / (b.cols() * b.rows())
}
/// The canvas by itself, pixel by pixel: Qt smooths lines and letters a little
/// differently, so a small share may differ along them (what it was when every
/// picture had been looked at, and a tenth).
#[test]
fn drawn_as_python_draws_it() {
    let out = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.check/canvas");
    let (tools, results) = ui::job();
    let res = serde_json::json!({ "tools": results });
    let mut c = Canvas::new();
    let mut painter = Painter::new();
    c.resize(720.0, 540.0);
    c.set_image(Some(&ui::board(1440, 1080)), false);
    c.sync_regions(&tools, Some(&res));
    c.draw_results(&results);
    let mut found = vec![];
    let mut look = |c: &mut Canvas, n: &str, most: usize| {
        c.take_events();
        let p = painter.paint(c);
        p.save_png(format!("{out}/pixels-{n}-rust.png")).unwrap();
        found.push((n.to_string(), unlike(p, &format!("{out}/pixels-{n}.png")), most));
    };
    let left = [Button::Left];
    let no = Mods::default();
    let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    look(&mut c, "plain", 50);
    for t in &tools {
        let id = t["id"].as_str().unwrap();
        c.select_ids(&ids(&[id]));
        look(&mut c, &id.to_lowercase(), 68);
    }
    c.select_ids(&tools.iter().map(|t| t["id"].as_str().unwrap().to_string()).collect::<Vec<_>>());
    look(&mut c, "several", 56);
    c.select_ids(&[]);
    let at = |c: &Canvas, x: f64, y: f64| { let q = c.from_picture(p(x, y)); p(q.x.round(), q.y.round()) };
    let q = at(&c, 330.0, 300.0);
    c.press(q, Button::Left, &left, no);
    for (x, y) in [(380.0, 330.0), (402.0, 402.0)] {
        let q = at(&c, x, y);
        c.moved(q, &left, no);
    }
    look(&mut c, "moving", 92);
    let q = at(&c, 402.0, 402.0);
    c.release(q, Button::Left, &[], no);
    c.sync_regions(&tools, Some(&res));
    c.select_ids(&[]);
    (c.show_search, c.label_policy) = (false, LabelPolicy::None);
    c.draw_results(&results);
    look(&mut c, "bare", 26);
    (c.show_search, c.label_policy) = (true, LabelPolicy::Smart);
    c.draw_results(&results);
    c.set_mode(Mode::DrawEllipse);
    let (a, b) = (at(&c, 600.0, 450.0), at(&c, 850.0, 650.0));
    c.press(a, Button::Left, &left, no);
    c.moved(b, &left, no);
    look(&mut c, "ellipse", 51);
    c.release(b, Button::Left, &[], no);
    c.set_mode(Mode::DrawPolygon);
    for (x, y) in [(600.0, 450.0), (850.0, 480.0), (800.0, 650.0)] {
        let q = at(&c, x, y);
        c.press(q, Button::Left, &left, no);
        c.release(q, Button::Left, &[], no);
    }
    look(&mut c, "tracing", 55);
    c.set_mode(Mode::Select);
    c.show_grid = true;
    c.select_ids(&ids(&["Screw"]));
    c.zoom_to_selection();
    look(&mut c, "near", 42);
    (0..8).for_each(|_| c.zoom(1.25, None));
    look(&mut c, "grid", 8);
    println!("== picture, pixels unlike Python's (of 10000), allowed: {found:?}");
    assert!(found.iter().all(|f| f.1 <= f.2), "{found:?}");
}
