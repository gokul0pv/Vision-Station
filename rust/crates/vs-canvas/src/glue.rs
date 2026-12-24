//! The display in a window: `VisionDisplay` of slint/display.slint on one side,
//! `Display` on the other. `displays!` joins them once per window; what is in
//! the macro is only what needs the window crate's own copy of Slint's types.
use crate::display::{BarSizes, Display, Options, Places};
use crate::geom::p;
use crate::paint::Painter;
use crate::types::*;
use crate::P;
use slint::platform::Key as K;
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::time::{Duration, Instant};

const DOUBLE_CLICK: Duration = Duration::from_millis(500);
const DOUBLE_CLICK_REACH: f64 = 5.0;
const MARCH: Duration = Duration::from_millis(60);

/// What the bars show.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Bars {
    pub options: Options,
    pub drawing: bool,
    pub tool: i32,
    pub grid: bool,
    pub graphics: bool,
    pub search: bool,
    pub records: Vec<String>,
    pub record: i32,
    pub spaces: Vec<String>,
    pub space: i32,
    pub note: String,
    pub action: String,
    pub selected: bool,
    pub transform: crate::display::Transform,
}
/// What changes with every movement of the pointer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Read {
    pub position: String,
    pub value: String,
    pub zoom: String,
    pub tip: String,
    pub cursor: String,
}
/// One line of the right-click menu, as vs-ui's MenuRow.
#[derive(Debug, Clone, Default)]
pub struct Row {
    pub id: String,
    pub text: String,
    pub icon: String,
    pub keys: String,
    pub parent: String,
    pub separator: bool,
    pub submenu: bool,
    pub disabled: bool,
}
/// Writes into the window; made by `displays!`.
pub struct Sink {
    pub room: Box<dyn Fn(usize)>,
    pub bars: Box<dyn Fn(usize, &Bars)>,
    pub read: Box<dyn Fn(usize, &Read)>,
    pub draw: Box<dyn Fn(usize, i32)>,
    pub menu: Box<dyn Fn(&[Row])>,
}

/// The displays of one window.
#[derive(Clone)]
pub struct Hub(Rc<HubIn>);
struct HubIn {
    sink: Sink,
    all: RefCell<Vec<Option<VisionDisplay>>>,
}
impl Hub {
    #[doc(hidden)]
    pub fn new(sink: Sink) -> Hub {
        Hub(Rc::new(HubIn { sink, all: RefCell::default() }))
    }
    /// The display with this `canvas-id`, made with these bars on the first
    /// call.
    pub fn display(&self, id: usize, options: Options) -> VisionDisplay {
        if let Some(d) = self.get(id) {
            return d;
        }
        (self.0.sink.room)(id + 1);
        let d = VisionDisplay(Rc::new(In {
            id, hub: Rc::downgrade(&self.0), display: RefCell::new(Display::new(options)), painter: RefCell::default(),
            listeners: RefCell::default(), quiet: Cell::new(false), hand: RefCell::default(), bars: RefCell::default(),
            read: RefCell::default(), frame: Cell::new(0), march: slint::Timer::default(),
        }));
        let mut all = self.0.all.borrow_mut();
        if all.len() <= id {
            all.resize_with(id + 1, || None);
        }
        all[id] = Some(d.clone());
        drop(all);
        d.settle();
        d
    }
    #[doc(hidden)]
    pub fn get(&self, id: usize) -> Option<VisionDisplay> {
        self.0.all.borrow().get(id).cloned().flatten()
    }
}

/// A display in a window. Copies are the same display. Only on the window's
/// thread.
#[derive(Clone)]
pub struct VisionDisplay(Rc<In>);
type Listener = Rc<dyn Fn(&Event)>;
struct In {
    id: usize,
    hub: Weak<HubIn>,
    display: RefCell<Display>,
    painter: RefCell<Painter>,
    listeners: RefCell<Vec<Listener>>,
    quiet: Cell<bool>,
    hand: RefCell<Hand>,
    bars: RefCell<Option<Bars>>,
    read: RefCell<Option<Read>>,
    frame: Cell<i32>,
    march: slint::Timer,
}
/// The pointer.
#[derive(Default)]
struct Hand {
    at: P,
    held: Vec<Button>,
    pressed: Option<(Instant, P, Button)>,
    menu: Vec<MenuItem>,
}

impl VisionDisplay {
    /// Python's signals. Several may listen, each in turn. It is kept as long
    /// as the display: hold your window weakly in it.
    pub fn on_event(&self, f: impl Fn(&Event) + 'static) {
        self.0.listeners.borrow_mut().push(Rc::new(f));
    }
    /// Read or change the display; its events go out and it is drawn again
    /// when `f` has returned. Not inside another `edit` of the same display
    /// (in a listener it is fine).
    pub fn edit<R>(&self, f: impl FnOnce(&mut Display) -> R) -> R {
        let r = f(&mut self.0.display.borrow_mut());
        self.settle();
        r
    }
    /// The same without events (blockSignals).
    pub fn quiet<R>(&self, f: impl FnOnce(&mut Display) -> R) -> R {
        let was = self.0.quiet.replace(true);
        let r = self.edit(f);
        self.0.quiet.set(was);
        r
    }
    /// Take up a tool from the program, as if pressed on the rail.
    pub fn set_mode(&self, mode: Mode) {
        if mode.is_draw() {
            self.send(&Event::BeforeDraw);
        }
        self.edit(|d| d.choose_tool(mode));
    }
    /// The canvas in window pixels as it is on the screen, bars left out.
    pub fn picture(&self) -> slint::Image {
        let d = self.0.display.borrow();
        self.0.painter.borrow_mut().image(&d.canvas)
    }

    fn send(&self, e: &Event) {
        if !self.0.quiet.get() {
            let all = self.0.listeners.borrow().clone();
            all.iter().for_each(|f| f(e));
        }
    }
    /// Events out, then whatever changed into the window.
    fn settle(&self) {
        loop {
            let events = self.0.display.borrow_mut().take_events();
            if events.is_empty() {
                break;
            }
            events.iter().for_each(|e| self.send(e));
        }
        let Some(hub) = self.0.hub.upgrade() else { return };
        let (id, sink) = (self.0.id, &hub.sink);
        let (bars, read, changed, drawing) = {
            let mut d = self.0.display.borrow_mut();
            let tip = if self.0.hand.borrow().held.is_empty() { d.canvas.tooltip_at(self.0.hand.borrow().at) } else { String::new() };
            (bars(&mut d), Read {
                position: d.position.clone(), value: d.value.clone(), zoom: d.zoom.clone(), tip, cursor: format!("{:?}", d.canvas.cursor()),
            }, self.0.painter.borrow().changed(&d.canvas), d.canvas.drawing())
        };
        if self.0.bars.borrow().as_ref() != Some(&bars) {
            self.0.bars.replace(Some(bars.clone()));
            (sink.bars)(id, &bars);
        }
        if self.0.read.borrow().as_ref() != Some(&read) {
            self.0.read.replace(Some(read.clone()));
            (sink.read)(id, &read);
        }
        if changed {
            self.0.frame.set(self.0.frame.get().wrapping_add(1));
            (sink.draw)(id, self.0.frame.get());
        }
        if drawing != self.0.march.running() {
            if drawing {
                let me = Rc::downgrade(&self.0);
                self.0.march.start(slint::TimerMode::Repeated, MARCH, move || if let Some(d) = me.upgrade() {
                    VisionDisplay(d).edit(|d| d.canvas.march());
                });
            } else {
                self.0.march.stop();
            }
        }
    }

    // -- from the window -------------------------------------------------
    #[doc(hidden)]
    pub fn place(&self, w: f64, h: f64, b: &BarSizes) -> Places {
        self.0.display.borrow_mut().place(w, h, b)
    }
    #[doc(hidden)]
    pub fn resized(&self, w: f64, h: f64, (l, t, b): (f64, f64, f64), dpr: f64) {
        self.edit(|d| {
            d.canvas.dpr = dpr;
            d.canvas.resize(w, h);
            d.canvas.set_chrome_margins(l.ceil() as i64, t.ceil() as i64, 0, b.ceil() as i64);
        });
    }
    /// 0 move, 1 down, 2 up, 3 cancelled, 4 left the picture.
    #[doc(hidden)]
    pub fn pointer(&self, kind: i32, button: i32, at: P, mods: Mods) {
        let b = [Button::Left, Button::Right, Button::Middle].get(button as usize).copied();
        let mut h = self.0.hand.borrow_mut();
        let mut double = false;
        match (kind, b) {
            (1, Some(b)) => {
                h.at = at;
                if !h.held.contains(&b) {
                    h.held.push(b);
                }
                double = h.pressed.take().is_some_and(|(t, q, o)| o == b && t.elapsed() < DOUBLE_CLICK && near(q, at));
                if !double {
                    h.pressed = Some((Instant::now(), at, b));
                }
            }
            (2, Some(b)) => {
                h.at = at;
                h.held.retain(|o| *o != b);
            }
            (0, _) => {
                h.at = at;
                // been elsewhere meanwhile: two clicks
                h.pressed = h.pressed.take().filter(|p| near(p.1, at));
            }
            (3, _) => {}
            (4, _) if h.held.is_empty() => {}
            _ => return,
        }
        let (held, last) = (h.held.clone(), h.at);
        if kind == 3 {
            h.held.clear();
        }
        drop(h);
        self.edit(|d| {
            let c = &mut d.canvas;
            match (kind, b) {
                (1, Some(b)) if double => c.double_click(at, b, &held, mods),
                (1, Some(b)) => c.press(at, b, &held, mods),
                (2, Some(b)) => c.release(at, b, &held, mods),
                (0, _) => c.moved(at, &held, mods),
                (3, _) => for (i, b) in held.iter().enumerate() {
                    c.release(last, *b, &held[i + 1..], mods);
                },
                _ => c.left(),
            }
        });
    }
    #[doc(hidden)]
    pub fn wheel(&self, delta: f64, at: P, mods: Mods) {
        // a notch is 60 px to Slint and 120 to Qt
        self.edit(|d| d.canvas.wheel(delta * 2.0, at, mods));
    }
    #[doc(hidden)]
    pub fn key(&self, text: &str, down: bool, mods: Mods) -> bool {
        let Some(k) = key_of(text) else {
            let was = |k: K| text == slint::SharedString::from(k).as_str();
            let set = |held: bool, k: bool| if k { down } else { held };
            let m = Mods {
                shift: set(mods.shift, was(K::Shift) || was(K::ShiftR)), ctrl: set(mods.ctrl, was(K::Control) || was(K::ControlR)),
                alt: set(mods.alt, was(K::Alt)),
            };
            self.0.display.borrow_mut().canvas.set_modifiers(m);
            return false;
        };
        let used = self.edit(|d| if down { d.canvas.key_press(k, mods) } else { d.canvas.key_release(k, mods) });
        // Space repeats while it is held
        used || k == Key::Space
    }
    #[doc(hidden)]
    pub fn menu(&self, at: P) -> bool {
        let Some(m) = self.edit(|d| d.canvas.context_menu(at)) else { return false };
        let mut rows = vec![];
        for (i, l) in m.iter().enumerate() {
            rows.push(row(l, i.to_string(), String::new()));
            rows.extend(l.children.iter().enumerate().map(|(j, c)| row(c, format!("{i}/{j}"), i.to_string())));
        }
        self.0.hand.borrow_mut().menu = m;
        if let Some(hub) = self.0.hub.upgrade() {
            (hub.sink.menu)(&rows);
        }
        true
    }
    #[doc(hidden)]
    pub fn menu_chosen(&self, line: &str) {
        let mut at = line.split('/').filter_map(|v| v.parse::<usize>().ok());
        let c = {
            let h = self.0.hand.borrow();
            let l = at.next().and_then(|i| h.menu.get(i));
            match at.next() {
                Some(j) => l.and_then(|l| l.children.get(j)),
                None => l,
            }.and_then(|l| l.command)
        };
        if let Some(c) = c {
            self.edit(|d| d.canvas.run(c));
        }
    }
    /// A button of the bars.
    #[doc(hidden)]
    pub fn pressed(&self, what: &str) {
        if let Some(m) = Mode::from_name(what) {
            self.set_mode(m);
            return self.edit(|d| d.light_tool(m));
        }
        if what == "note" {
            return self.send(&Event::NoteAction);
        }
        self.edit(|d| match what {
            "grid" => d.canvas.show_grid = !d.canvas.show_grid,
            "graphics" => d.show_graphics(!d.graphics_shown()),
            "search" => d.show_search(!d.canvas.show_search),
            "zoom_out" => d.canvas.zoom(0.8, None),
            "zoom_in" => d.canvas.zoom(1.25, None),
            "fit" => d.canvas.fit(),
            "actual" => d.canvas.zoom_100(),
            "rotate_ccw" => drop(d.canvas.rotate_selection(-90.0, false)),
            "rotate_cw" => drop(d.canvas.rotate_selection(90.0, false)),
            "rotate_zero" => drop(d.canvas.rotate_selection(0.0, true)),
            "lock" => d.toggle_lock(),
            op => drop(d.canvas.arrange(op)),
        });
    }
    #[doc(hidden)]
    pub fn chosen(&self, what: &str, i: usize) {
        self.edit(|d| if what == "record" {
            if let Some(n) = d.records().get(i).map(|r| r.name.clone()) {
                d.choose_record(&n);
            }
        } else if let Some(n) = d.spaces().get(i).map(|s| s.to_string()) {
            d.choose_space(&n);
        });
    }
    #[doc(hidden)]
    pub fn numbers(&self, roi: Roi, angle: f64) {
        self.edit(|d| d.fields_edited(roi, angle));
    }
}

fn near(a: P, b: P) -> bool {
    (a.x - b.x).abs() <= DOUBLE_CLICK_REACH && (a.y - b.y).abs() <= DOUBLE_CLICK_REACH
}
fn bars(d: &mut Display) -> Bars {
    let selected = d.band();
    let (note, action) = d.note();
    let tool = match d.tool() {
        Mode::DrawRect => 1,
        Mode::DrawEllipse => 2,
        Mode::DrawPolygon => 3,
        Mode::DrawLine => -1,
        _ => 0,
    };
    Bars {
        options: d.options(), drawing: d.drawing_enabled(), tool, grid: d.canvas.show_grid, graphics: d.graphics_shown(), search: d.canvas.show_search,
        records: d.records().iter().map(|r| crate::display::record_label(&r.name).to_string()).collect(),
        record: d.records().iter().position(|r| r.name == d.current_record()).map_or(-1, |i| i as i32),
        spaces: d.spaces().iter().map(|s| s.to_string()).collect(), space: d.space_index() as i32, note: note.into(),
        action: action.unwrap_or_default().into(), selected, transform: d.transform().clone(),
    }
}
fn row(l: &MenuItem, id: String, parent: String) -> Row {
    Row {
        id, parent, text: l.text.clone(), icon: l.icon.into(), keys: l.shortcut.clone(), separator: l.is_separator(),
        submenu: !l.children.is_empty(), disabled: !l.enabled && !l.is_separator(),
    }
}
/// None: a key by itself, or one the canvas has no use for.
fn key_of(text: &str) -> Option<Key> {
    let c = text.chars().next()?;
    let is = |k: K| char::from(k) == c;
    Some(match c {
        ' ' => Key::Space,
        _ if is(K::LeftArrow) => Key::Left,
        _ if is(K::RightArrow) => Key::Right,
        _ if is(K::UpArrow) => Key::Up,
        _ if is(K::DownArrow) => Key::Down,
        _ if is(K::PageUp) => Key::PageUp,
        _ if is(K::PageDown) => Key::PageDown,
        _ if is(K::Return) => Key::Return,
        _ if is(K::Escape) => Key::Escape,
        _ if is(K::Delete) => Key::Delete,
        _ if is(K::Backspace) => Key::Backspace,
        // with Shift held the bracket keys give these
        '{' => Key::Char('['),
        '}' => Key::Char(']'),
        c if c.is_ascii_graphic() => Key::Char(c.to_ascii_uppercase()),
        _ => return None,
    })
}
#[doc(hidden)]
pub fn at(x: f32, y: f32) -> P {
    p(x as f64, y as f64)
}

/// Joins the `VisionDisplay`s of a window with Rust, once per window:
/// `let hub = vs_canvas::displays!(ui);`. Slint's types are looked for in the
/// crate's root; else say where: `displays!(ui, crate::windows)`.
#[macro_export]
macro_rules! displays {
    ($win:expr) => { $crate::displays!($win, crate) };
    ($win:expr, $m:path) => {{
        use $m as vs_types;
        use vs_types::{DisplayBars, DisplayPlaces, DisplayRead, DisplaySizes, Displays, MenuRow};
        use ::slint::{ComponentHandle as _, Model as _};
        let g = $win.global::<Displays>();
        let bars = ::std::rc::Rc::new(::slint::VecModel::<DisplayBars>::default());
        let reads = ::std::rc::Rc::new(::slint::VecModel::<DisplayRead>::default());
        let frames = ::std::rc::Rc::new(::slint::VecModel::<i32>::default());
        let menu = ::std::rc::Rc::new(::slint::VecModel::<MenuRow>::default());
        g.set_bars(bars.clone().into());
        g.set_reads(reads.clone().into());
        g.set_frames(frames.clone().into());
        g.set_menu(menu.clone().into());
        let words = |v: &[String]| ::slint::ModelRc::from(v.iter().map(::slint::SharedString::from).collect::<Vec<_>>().as_slice());
        let hub = $crate::glue::Hub::new($crate::glue::Sink {
            room: { let (bars, reads, frames) = (bars.clone(), reads.clone(), frames.clone()); Box::new(move |n| while bars.row_count() < n {
                bars.push(Default::default());
                reads.push(Default::default());
                frames.push(0);
            }) },
            bars: Box::new(move |id, b: &$crate::glue::Bars| {
                let t = &b.transform;
                bars.set_row_data(id, DisplayBars {
                    rail: b.options.toolbar, record: b.options.records, status: b.options.status, drawing: b.drawing, tool: b.tool,
                    grid: b.grid, graphics: b.graphics, search: b.search, records: words(&b.records), record_index: b.record,
                    spaces: words(&b.spaces), space_index: b.space, note: (&b.note).into(), action: (&b.action).into(),
                    selected: b.selected, transform: t.shown, single: t.single, multi: t.multi, locked: t.locked,
                    movable: t.movable as i32, x: t.roi[0] as i32, y: t.roi[1] as i32, w: t.roi[2] as i32, h: t.roi[3] as i32,
                    angle: t.angle as f32,
                });
            }),
            read: Box::new(move |id, r: &$crate::glue::Read| reads.set_row_data(id, DisplayRead {
                position: (&r.position).into(), value: (&r.value).into(), zoom: (&r.zoom).into(), tip: (&r.tip).into(), cursor: (&r.cursor).into(),
            })),
            draw: Box::new(move |id, n| frames.set_row_data(id, n)),
            menu: Box::new(move |rows: &[$crate::glue::Row]| menu.set_vec(rows.iter().map(|r| MenuRow {
                id: (&r.id).into(), text: (&r.text).into(), icon: (&r.icon).into(), keys: (&r.keys).into(), parent: (&r.parent).into(),
                separator: r.separator, submenu: r.submenu, disabled: r.disabled, ..Default::default()
            }).collect::<Vec<_>>())),
        });
        // the window owns its callbacks, they own the displays
        let mods = |shift, ctrl, alt| $crate::Mods { shift, ctrl, alt };
        let of = { let hub = hub.clone(); move |id: i32| hub.get(id as usize) };
        g.on_frame({ let of = of.clone(); move |id, _| of(id).map(|d| d.picture()).unwrap_or_default() });
        g.on_place({ let of = of.clone(); move |id, w, h, s: DisplaySizes| {
            let two = |a: f32, b: f32| (a as f64, b as f64);
            let sizes = $crate::display::BarSizes {
                rail: two(s.rail_w, s.rail_h), record: two(s.record_w, s.record_h), status: two(s.status_w, s.status_h),
                zoom: two(s.zoom_w, s.zoom_h), note: two(s.note_w, 0.0),
                transform: [s.transform_0 as f64, s.transform_1 as f64, s.transform_2 as f64],
            };
            let p = of(id).map(|d| d.place(w as f64, h as f64, &sizes)).unwrap_or_default();
            DisplayPlaces {
                left: p.margins.0 as f32, top: p.margins.1 as f32, bottom: p.margins.2 as f32, rail_x: p.rail.x as f32, rail_y: p.rail.y as f32,
                record_x: p.record.x as f32, record_y: p.record.y as f32, status_x: p.status.x as f32, status_y: p.status.y as f32,
                zoom_x: p.zoom.x as f32, zoom_y: p.zoom.y as f32, note_x: p.note.x as f32, note_y: p.note.y as f32, note_w: p.note_width as f32,
                transform_x: p.transform.x as f32, transform_y: p.transform.y as f32, transform_as: p.transform_as as i32,
            }
        } });
        g.on_resized({ let of = of.clone(); move |id, w, h, l, t, b, k| if let Some(d) = of(id) {
            d.resized(w as f64, h as f64, (l as f64, t as f64, b as f64), k as f64);
        } });
        g.on_pointer({ let of = of.clone(); move |id, kind, b, x, y, s, c, a| if let Some(d) = of(id) {
            d.pointer(kind, b, $crate::glue::at(x, y), mods(s, c, a));
        } });
        g.on_wheel({ let of = of.clone(); move |id, v, x, y, s, c, a| if let Some(d) = of(id) {
            d.wheel(v as f64, $crate::glue::at(x, y), mods(s, c, a));
        } });
        g.on_menu_asked({ let of = of.clone(); move |id, x, y| of(id).is_some_and(|d| d.menu($crate::glue::at(x, y))) });
        g.on_menu_chosen({ let of = of.clone(); move |id, l| if let Some(d) = of(id) { d.menu_chosen(&l) } });
        g.on_key({ let of = of.clone(); move |id, t, down, s, c, a| of(id).is_some_and(|d| d.key(&t, down, mods(s, c, a))) });
        g.on_pressed({ let of = of.clone(); move |id, what| if let Some(d) = of(id) { d.pressed(&what) } });
        g.on_chosen({ let of = of.clone(); move |id, what, i| if let Some(d) = of(id) { d.chosen(&what, i as usize) } });
        g.on_numbers(move |id, x, y, w, h, a| if let Some(d) = of(id) {
            d.numbers([x as i64, y as i64, w as i64, h as i64], a as f64);
        });
        hub
    }};
}
