//! The display in a window drawn without a screen: pointer, wheel, keys, menu
//! and resizing reach the canvas, and nothing is drawn twice.
#[path = "../examples/window/ui.rs"]
mod ui;
use slint::platform::{Key as K, PointerEventButton as B, WindowEvent};
use slint::{ComponentHandle, Model};
use std::cell::RefCell;
use std::rc::Rc;
use vs_canvas::*;
use vs_ui::testing as t;

struct Rig {
    ui: ui::Example,
    d: VisionDisplay,
    log: Rc<RefCell<Vec<Event>>>,
}
impl Rig {
    /// Where a point of the picture is in the window.
    fn at(&self, x: f64, y: f64) -> (f32, f32) {
        self.d.edit(|v| {
            let (l, t, ..) = v.canvas.viewport();
            let q = v.canvas.from_picture(p(x, y));
            (8.0 + l as f32 + q.x.round() as f32, 8.0 + t as f32 + q.y.round() as f32)
        })
    }
    fn events(&self) -> Vec<Event> {
        self.log.take()
    }
    fn frame(&self, id: usize) -> i32 {
        self.ui.global::<ui::Displays>().get_frames().row_data(id).unwrap()
    }
    fn read(&self) -> ui::DisplayRead {
        self.ui.global::<ui::Displays>().get_reads().row_data(0).unwrap()
    }
    fn roi(&self, id: &str) -> Roi {
        self.d.edit(|v| v.canvas.region(id).unwrap().roi())
    }
    fn hold(&self, k: K, down: bool) {
        let text = k.into();
        self.ui.window().dispatch_event(if down { WindowEvent::KeyPressed { text } } else { WindowEvent::KeyReleased { text } });
    }
}
fn chosen(e: &[Event]) -> Option<Vec<String>> {
    e.iter().rev().find_map(|e| if let Event::SelectionChanged(v) = e { Some(v.clone()) } else { None })
}
/// Two presses at one place are a double click for half a second.
fn pause() {
    std::thread::sleep(std::time::Duration::from_millis(520));
}

#[test]
fn display_in_a_window() {
    t::no_screen();
    vs_ui::theme::apply("light");
    let (ui, hub) = ui::make();
    t::show(&ui, 1100, 640, 1.0);
    t::wait(50);
    let out = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.check/canvas");
    let d = hub.display(0, Options::default());
    let r = Rig { ui, d, log: Rc::default() };
    r.d.on_event({ let log = r.log.clone(); move |e| log.borrow_mut().push(e.clone()) });
    let w = r.ui.window();
    let shot = |n: &str| t::save(w, format!("{out}/{n}.png"));
    shot("window-light");

    // the picture fills what the bars leave, in whole pixels of the screen
    let (l, top, vw, vh) = r.d.edit(|v| v.canvas.viewport());
    assert!(l > 30 && top > 30, "bars have their band: {l} {top}");
    assert_eq!(r.d.picture().size(), (vw as u32, vh as u32).into());
    assert!(r.d.edit(|v| v.canvas.fit_mode()));

    // the readout follows the pointer
    let (x, y) = r.at(400.0, 300.0);
    t::move_to(w, x, y);
    assert!(r.events().iter().any(|e| matches!(e, Event::PixelInfo(Some(_)))));
    assert!(!r.read().position.is_empty() && !r.read().value.is_empty());

    // press selects, drag moves, by whole picture pixels
    let (x, y) = r.at(300.0, 300.0);
    t::click(w, x, y);
    assert_eq!(chosen(&r.events()), Some(vec!["Connector".to_string()]));
    shot("window-selected");
    pause();
    let before = r.roi("Connector");
    let k = r.d.edit(|v| v.canvas.zoom_factor());
    t::drag(w, (x, y), (x + 40.0, y + 24.0));
    let e = r.events();
    let after = r.roi("Connector");
    assert!(matches!(e.iter().find(|e| !matches!(e, Event::PixelInfo(_) | Event::StatusText(_))), Some(Event::EditBegan(_))), "{e:?}");
    assert!(e.iter().any(|e| matches!(e, Event::GeometryCommitted(i, v) if i == "Connector" && *v == after)));
    // an edge near another one snaps to it, within 7 pixels of the screen
    assert!(((after[0] - before[0]) as f64 - 40.0 / k).abs() <= 7.5 / k && ((after[1] - before[1]) as f64 - 24.0 / k).abs() <= 7.5 / k, "{before:?} {after:?}");
    assert_eq!((after[2], after[3]), (before[2], before[3]));

    // keys: arrows move it by one, Ctrl+A selects, Delete asks
    t::key(w, K::RightArrow);
    assert_eq!(r.roi("Connector")[0], after[0] + 1);
    r.hold(K::Shift, true);
    t::key(w, K::DownArrow);
    r.hold(K::Shift, false);
    assert_eq!(r.roi("Connector")[1], after[1] + 10);
    let turned = r.d.edit(|v| v.canvas.region("Connector").unwrap().angle);
    t::type_text(w, "]");
    r.hold(K::Shift, true);
    t::type_text(w, "}");
    r.hold(K::Shift, false);
    assert_eq!(r.d.edit(|v| v.canvas.region("Connector").unwrap().angle), turned + 1.0 + 15.0, "a bracket turns by 1, with Shift by 15");
    r.events();
    t::key(w, K::Delete);
    assert!(r.events().iter().any(|e| matches!(e, Event::DeleteRequested(v) if v == &["Connector".to_string()])));
    shot("window-note");
    assert!(r.ui.global::<ui::Displays>().get_bars().row_data(0).unwrap().note.contains("Connector"));
    r.d.edit(|v| v.set_note("", None));
    r.hold(K::Control, true);
    t::type_text(w, "a");
    r.hold(K::Control, false);
    assert!(chosen(&r.events()).is_some_and(|v| v.len() >= 4));
    shot("window-several");

    // the wheel zooms round the pointer: 1.16 a notch as Python's
    let (x, y) = r.at(400.0, 300.0);
    let k = r.d.edit(|v| v.canvas.zoom_factor());
    t::wheel(w, x, y, 60.0);
    let k2 = r.d.edit(|v| v.canvas.zoom_factor());
    assert!((k2 / k - 1.16).abs() < 1e-9, "{k} {k2}");
    let (x2, y2) = r.at(400.0, 300.0);
    assert!((x2 - x).abs() <= 2.0 && (y2 - y).abs() <= 2.0, "the point under the pointer stays: {x} {y}, {x2} {y2}");
    assert!(!r.d.edit(|v| v.canvas.fit_mode()));
    t::wheel(w, x, y, -60.0);
    assert!((r.d.edit(|v| v.canvas.zoom_factor()) - k).abs() < 1e-9);

    // middle button drags the picture
    t::press(w, x, y, B::Middle);
    t::wheel(w, x, y, 60.0);
    t::wheel(w, x, y, 60.0);
    t::move_to(w, x + 30.0, y + 10.0);
    let (x3, _) = r.at(400.0, 300.0);
    t::release(w, x + 30.0, y + 10.0, B::Middle);
    assert!(x3 > x + 20.0, "{x} {x3}");

    // drawing: a key takes the tool up, a drag draws, the ants walk meanwhile
    r.d.edit(|v| v.canvas.fit());
    r.events();
    t::type_text(w, "r");
    let e = r.events();
    assert!(e.iter().any(|e| matches!(e, Event::BeforeDraw)) && e.iter().any(|e| matches!(e, Event::ModeSet(Mode::DrawRect))), "{e:?}");
    let (a, b) = (r.at(600.0, 450.0), r.at(850.0, 650.0));
    t::press(w, a.0, a.1, B::Left);
    t::move_to(w, (a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
    t::move_to(w, b.0, b.1);
    shot("window-drawing");
    let f = r.frame(0);
    t::wait(200);
    assert!(r.frame(0) > f, "the ants walk");
    t::release(w, b.0, b.1, B::Left);
    assert!(r.events().iter().any(|e| matches!(e, Event::ShapeDrawn(Drawn::Rect(_)))));
    assert!(r.d.edit(|v| v.canvas.region("New").is_some()), "a listener may change the display");

    // nothing changed: nothing is drawn, in neither display
    t::move_to(w, 2.0, 2.0);
    t::wait(100);
    let _ = t::picture(w);
    let f = (r.frame(0), r.frame(1));
    let same = |a: &slint::Image, b: &slint::Image| std::ptr::eq(a.to_rgb8().unwrap().as_bytes(), b.to_rgb8().unwrap().as_bytes());
    let one = r.d.picture();
    t::wait(300);
    r.d.edit(|_| ());
    t::move_to(w, 3.0, 2.0);
    let _ = t::picture(w);
    assert_eq!((r.frame(0), r.frame(1)), f);
    assert!(same(&one, &r.d.picture()));
    // the pointer over empty picture changes only the numbers
    let (x, y) = r.at(20.0, 20.0);
    t::move_to(w, x, y);
    let f0 = r.frame(0);
    t::move_to(w, x + 1.0, y);
    assert_eq!(r.frame(0), f0);

    // right click: the menu, a line of it, and what it does
    r.d.edit(|v| v.canvas.select_ids(&["Screw".into()]));
    let (x, y) = r.at(720.0, 280.0);
    pause();
    t::right_click(w, x, y);
    t::wait(50);
    shot("window-menu");
    let menu: Vec<_> = r.ui.global::<ui::Displays>().get_menu().iter().collect();
    let line = menu.iter().find(|m| m.text.starts_with("Lock")).unwrap_or_else(|| panic!("{:?}", menu.iter().map(|m| m.text.to_string()).collect::<Vec<_>>()));
    r.events();
    r.ui.global::<ui::Displays>().invoke_menu_chosen(0, line.id.clone());
    assert!(r.events().iter().any(|e| matches!(e, Event::LockChanged(i, true) if i == "Screw")));
    t::key(w, K::Escape);
    t::wait(50);

    // the bars: rail, zoom, records and the exact numbers
    r.ui.global::<ui::Displays>().invoke_pressed(0, "actual".into());
    assert_eq!(r.d.edit(|v| v.canvas.zoom_factor()), 1.0);
    assert_eq!(r.read().zoom, "100%");
    r.ui.global::<ui::Displays>().invoke_pressed(0, "fit".into());
    assert!(r.d.edit(|v| v.canvas.fit_mode()));
    r.events();
    r.ui.global::<ui::Displays>().invoke_chosen(0, "record".into(), 0);
    assert!(r.events().iter().any(|e| matches!(e, Event::RecordChanged(n) if n == "Reference")));
    r.ui.global::<ui::Displays>().invoke_chosen(0, "space".into(), 1);
    r.d.edit(|v| v.canvas.select_ids(&["Label".into()]));
    r.ui.global::<ui::Displays>().invoke_numbers(0, 880, 470, 300, 150, 30.0);
    assert_eq!(r.roi("Label"), [880, 470, 300, 150]);
    shot("window-numbers");

    // quiet: changed without a word
    r.events();
    r.d.quiet(|v| v.canvas.select_ids(&["Cable".into()]));
    assert!(r.events().is_empty());
    assert_eq!(r.d.edit(|v| v.canvas.selected_ids()), ["Cable"]);

    // two clicks at one place on the edge of a polygon give it a point there
    pause();
    let n = r.d.edit(|v| v.canvas.region("Cable").unwrap().points().len());
    let (x, y) = r.at(460.0, 690.0);
    t::click(w, x, y);
    t::click(w, x, y);
    assert!(r.events().iter().any(|e| matches!(e, Event::PolygonCommitted(i, v) if i == "Cable" && v.len() == n + 1)));

    // a tile of the run page: the same opens the editor instead, with the left button only
    let twice = |r: &Rig, b: B| {
        pause();
        let points = || r.d.edit(|v| v.canvas.region("Cable").unwrap().points().len());
        let n = points();
        r.events();
        for _ in 0..2 {
            t::press(w, x, y, b);
            t::release(w, x, y, b);
        }
        (r.events().iter().filter(|e| matches!(e, Event::DoubleClicked)).count(), points() != n)
    };
    r.d.edit(|v| (v.canvas.double_click_opens, v.canvas.tooltip) = (true, "Double-click to open".into()));
    assert_eq!(r.read().tip, "Double-click to open");
    assert_eq!(twice(&r, B::Left), (1, false));
    assert_eq!(twice(&r, B::Middle).0, 0);
    r.d.edit(|v| v.canvas.double_click_opens = false);
    assert_eq!(twice(&r, B::Left), (0, true), "on a point it takes the point away");

    // a button lost to another window lets go
    let (x, y) = r.at(300.0, 760.0);
    pause();
    t::press(w, x, y, B::Left);
    t::move_to(w, x + 20.0, y);
    w.dispatch_event(WindowEvent::PointerExited);
    t::wait(20);
    let was = r.roi("Cable");
    t::move_to(w, x + 60.0, y + 30.0);
    assert_eq!(r.roi("Cable"), was, "nothing is held any more");

    // the window grows: the fitted picture grows with it; the plain one too
    let other = hub.display(1, Options::default());
    assert!(!other.edit(|v| v.options().toolbar), "the first call decides");
    let (k, o) = (r.d.edit(|v| v.canvas.zoom_factor()), other.edit(|v| v.canvas.viewport()));
    t::show(&r.ui, 1500, 900, 1.0);
    t::wait(50);
    assert!(r.d.edit(|v| v.canvas.zoom_factor()) > k * 1.2);
    assert!(other.edit(|v| v.canvas.viewport()).2 > o.2);
    shot("window-large");
    t::show(&r.ui, 560, 330, 1.0);
    t::wait(50);
    shot("window-small");

    // denser screens: a pixel of the drawing is a pixel of the screen
    vs_ui::theme::apply("dark");
    for (n, s) in [(125, 1.25f32), (150, 1.5), (200, 2.0)] {
        t::show(&r.ui, 1100, 640, s);
        t::wait(50);
        shot(&format!("window-dark-{n}"));
        let (_, _, vw, vh) = r.d.edit(|v| v.canvas.viewport());
        let want = ((vw as f32 * s).round() as u32, (vh as f32 * s).round() as u32);
        assert_eq!(r.d.picture().size(), want.into(), "{s}");
        // and the pointer still hits
        pause();
        let (x, y) = r.at(720.0, 280.0);
        r.d.quiet(|v| v.canvas.select_ids(&[]));
        t::click(w, x, y);
        assert_eq!(r.d.edit(|v| v.canvas.selected_ids()), ["Screw"], "{s}");
    }
}
