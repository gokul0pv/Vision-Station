//! The window itself: what the controller says goes into Slint, what is
//! pressed becomes a command.
use crate::actions::{self, State};
use crate::board::Board;
use crate::more_windows::{More, Popup};
use crate::ui::{self, BarTool, ChipRow, Device, FailedRow, TileRow};
use crate::work::{beside, stopped};
use serde_json::{json, Value};
use slint::{CloseRequestResponse, ComponentHandle, Global, Model as _, ModelRc, SharedString, VecModel, Window};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use ui::{Cell as QueueCell, Column, ListRow, MenuRow, TableRow};
use vs_canvas::{Hub, Options, Record};
use vs_station::controller::Controller;
use vs_station::event::{Answer, AskKind, Asked, Event, FirstPicture, RunResult, Said};
use vs_station::settings::{absolute, is_project, ADVANCED, ADVANCED_TRAINING, THEME};
use vs_station::view::{JobRow, View};
use vs_station::words::{fmt_ms, Tone};
use vs_ui::dialogs::{self, Kind};
use vs_ui::{files, window as win};

/// Gets the file or folder chosen in a file window, or None.
pub type Chosen = Box<dyn FnOnce(Option<PathBuf>)>;
/// The system's file windows; tests give their own.
#[derive(Clone)]
#[allow(clippy::type_complexity)]
pub struct Outside {
    /// owner, title, start, filter; the answer comes later (vs_ui::files::ask_...)
    pub open: Rc<dyn Fn(Option<&Window>, &str, &Path, &str, Chosen)>,
    pub save: Rc<dyn Fn(Option<&Window>, &str, &Path, &str, Chosen)>,
    pub folder: Rc<dyn Fn(Option<&Window>, &str, &Path, Chosen)>,
    /// a folder shown by the system
    pub show: Rc<dyn Fn(&Path)>,
    /// why Basler cameras cannot be used, for the installation report
    pub no_basler: fn() -> Option<String>,
}
impl Default for Outside {
    fn default() -> Self {
        Outside {
            open: Rc::new(|w, title, start, filter, done| files::ask_open(w, title, start, filter, done)),
            save: Rc::new(|w, title, start, filter, done| files::ask_save(w, title, start, filter, done)),
            folder: Rc::new(|w, title, start, done| files::ask_folder(w, title, start, done)),
            show: Rc::new(show_folder),
            no_basler: || vs_camera::system().unavailable(),
        }
    }
}
fn show_folder(p: &Path) {
    let _ = std::fs::create_dir_all(p);
    let program = if cfg!(windows) { "explorer" } else if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
    let _ = std::process::Command::new(program).arg(p).spawn();
}
fn beep() {
    #[cfg(windows)]
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::MessageBeep(windows_sys::Win32::UI::WindowsAndMessaging::MB_OK);
    }
}

/// A cheap handle: clones are the same window. Window thread only.
#[derive(Clone)]
pub struct MainWindow(pub(crate) Rc<Main>);

pub struct Main {
    pub(crate) ui: ui::MainWindow,
    pub(crate) c: Controller,
    pub(crate) out: Outside,
    pub(crate) more: More,
    board: Rc<Board>,
    hub: Hub,
    /// what is drawn
    view: RefCell<Option<Arc<View>>>,
    menus: RefCell<Option<(State, Vec<BarTool>)>>,
    /// each tile's result and reference, held: another one never lies at their place
    tiles: RefCell<HashMap<String, (Option<Arc<RunResult>>, Option<vs_cv::Mat>)>>,
    /// the sidebar in Advanced mode (kept), and in the simple view, where it
    /// stands aside until Build is pressed
    side: Cell<bool>,
    side_simple: Cell<bool>,
    failures: Cell<bool>,
    /// the run chosen in the queue, and the one on its display
    chosen: Cell<Option<u64>>,
    showing: Cell<Option<u64>>,
    status_no: Cell<u64>,
    /// a command waits for its thread or for an answer
    busy: Cell<bool>,
    /// the job changed last: Undo is for it
    edited: RefCell<Option<String>>,
    unlocked: Cell<bool>,
    /// a board was cancelled: the verdict stays as it was until something
    /// new is judged, as in Python; `fresh`: drawn whatever was there
    held: Cell<bool>,
    fresh: Cell<bool>,
    /// the runs the queue was filled with: heads, names and barcodes are as
    /// they were then, as in Python
    filled: RefCell<Option<(bool, Vec<u64>)>>,
    tick: slint::Timer,
    closing: Cell<bool>,
    gone: Cell<bool>,
}

thread_local! {
    static MAINS: RefCell<Vec<(u64, Weak<Main>)>> = const { RefCell::new(Vec::new()) };
}
fn of(id: u64) -> Option<Rc<Main>> {
    MAINS.with_borrow(|m| m.iter().find(|m| m.0 == id).and_then(|m| m.1.upgrade()))
}
fn s(t: &str) -> SharedString {
    t.into()
}
pub(crate) fn model<T: Clone + 'static>(rows: impl IntoIterator<Item = T>) -> ModelRc<T> {
    ModelRc::new(rows.into_iter().collect::<VecModel<T>>())
}
/// The rows of a menu as they are now. The same rows stay in place and only what is new in them is written: another
/// model would throw the rows away, and with them a click whose button is still down (a run goes on under an open menu).
fn menu_again(old: ModelRc<MenuRow>, rows: Vec<actions::Row>) -> ModelRc<MenuRow> {
    let new = menu(rows);
    if old.row_count() != new.row_count() || old.iter().zip(new.iter()).any(|(a, b)| a.id != b.id || a.parent != b.parent) {
        return new;
    }
    for (i, r) in new.iter().enumerate() {
        if old.row_data(i).as_ref() != Some(&r) {
            old.set_row_data(i, r);
        }
    }
    old
}
fn menu(rows: Vec<actions::Row>) -> ModelRc<MenuRow> {
    model(rows.into_iter().map(|r| MenuRow {
        id: r.id.into(), text: s(&r.text), icon: r.icon.into(), keys: r.keys.into(), parent: r.under.into(), separator: r.separator,
        submenu: r.submenu, disabled: !r.enabled, checked: r.checked,
        tip: match r.id {
            "run-teach" => if r.enabled { actions::TEACH_ON } else { actions::TEACH_OFF },
            _ => "",
        }.into(),
    }))
}
fn tone(t: Option<Tone>) -> SharedString {
    t.map_or("", Tone::name).into()
}

impl MainWindow {
    pub fn new(c: Controller) -> Result<MainWindow, slint::PlatformError> {
        Self::with_outside(c, Outside::default())
    }
    pub fn with_outside(c: Controller, out: Outside) -> Result<MainWindow, slint::PlatformError> {
        let ui = ui::MainWindow::new()?;
        vs_ui::follow_theme!(ui, crate::ui::Theme);
        let hub = vs_canvas::displays!(ui, crate::ui);
        let queue = hub.display(0, Options::bare());
        queue.edit(|d| d.canvas.placeholder = "The selected run's image appears here".into());
        let set = c.settings().clone();
        let kept = set.get("main_window").unwrap_or(Value::Null);
        let main = Rc::new(Main {
            board: Board::new(&ui), hub, more: More::default(), view: Default::default(), menus: Default::default(), tiles: Default::default(),
            side: Cell::new(kept["sidebar"] != false), side_simple: Cell::new(false), failures: Cell::new(false), chosen: Cell::new(None),
            showing: Cell::new(None), status_no: Cell::new(0), busy: Cell::new(false), edited: Default::default(), unlocked: Default::default(), held: Default::default(), fresh: Default::default(), filled: Default::default(), tick: slint::Timer::default(),
            closing: Cell::new(false), gone: Cell::new(false), ui, c, out,
        });
        let m = ui::Main::get(&main.ui);
        m.set_queue(kept["queue"] != false);
        let size = |k: &str| kept[k].as_f64().map(|v| v as f32);
        if let Some(v) = size("sidebar_size") {
            m.set_sidebar_size(v);
        }
        if let Some(v) = size("queue_size") {
            m.set_queue_size(v);
        }
        if let Some(v) = size("queue_split") {
            m.set_queue_split(v);
            m.set_queue_split_at(size("queue_split_at").unwrap_or(1390.0));
        }
        main.bind();
        main.board.model.lock().unwrap().refresh(&main.c.inspect());
        main.draw();
        Ok(MainWindow(main))
    }
    pub fn show(&self) {
        let place = self.0.c.settings().get("main_window").unwrap_or(Value::Null)["place"].clone();
        win::show(&self.0.ui, &place);
    }
    /// `Windows::with_main`: nothing happens once it is closed.
    pub fn with(&self, f: &mut dyn FnMut(&Window)) {
        if !self.0.gone.get() {
            f(self.0.ui.window());
        }
    }
    pub fn status(&self, text: &str, ms: u64) {
        self.0.status(text, ms);
    }
    pub fn show_history(&self) {
        self.0.show_history();
    }
    pub fn jobs_popup(&self, owner: &Window, at: (f32, f32), current: Option<&str>, pick: Box<dyn Fn(&str)>) {
        self.0.jobs_popup(Some(owner), at, current, Popup::Pick(pick.into()));
    }
    pub fn live_test(&self, pid: &str) {
        self.0.live_test(pid);
    }
    pub fn check_installation(&self) {
        self.0.check_installation();
    }
    pub fn advanced_mode(&self, on: bool) {
        self.0.advanced_mode(on);
    }
    /// Asks about unsaved work, saves the window's place, ends the station
    /// and then the event loop. True: it is closing, or closed already.
    pub fn close(&self) -> bool {
        self.0.close();
        self.0.closing.get()
    }
    /// For a program that ends without `close` (Cmd+Q on a Mac): size, place
    /// and sides are kept all the same. Nothing once it is closed.
    pub fn keep_place(&self) {
        if !self.0.gone.get() {
            self.0.keep_place();
        }
    }
    /// A command by its id (actions.rs), as if chosen in a menu.
    pub fn act(&self, id: &str) {
        self.0.act(id);
    }
    /// For tests.
    pub fn window(&self) -> ui::MainWindow {
        self.0.ui.clone_strong()
    }
    pub fn more(&self) -> &More {
        &self.0.more
    }
    /// Any command, as the window's own are run. For tests.
    #[doc(hidden)]
    pub fn run_command(&self, f: impl Fn() + Send + Sync + 'static) {
        self.0.ask(Said::nothing(), move |_, _| { f(); Ok(()) }, |_, _| {});
    }
    /// No command under way.
    pub fn idle(&self) -> bool {
        !self.0.busy.get()
    }
}

impl Main {
    fn bind(self: &Rc<Self>) {
        thread_local!(static NEXT: Cell<u64> = const { Cell::new(0) });
        let id = NEXT.replace(NEXT.get() + 1);
        MAINS.with_borrow_mut(|m| {
            m.retain(|m| m.1.strong_count() > 0);
            m.push((id, Rc::downgrade(self)));
        });
        // the board is worked out as things happen, so that no run is missed;
        // the window is drawn once for all that came meanwhile
        let (c, board, due) = (self.c.clone(), self.board.model.clone(), Arc::new(AtomicBool::new(false)));
        self.c.listen(move |e| {
            if matches!(e, Event::Changed(_) | Event::Result { .. } | Event::RunFinished | Event::NotInspected { .. } | Event::Opened { .. }) {
                let now = c.inspect();
                board.lock().unwrap_or_else(|e| e.into_inner()).refresh(&now);
                if !due.swap(true, Ordering::SeqCst) {
                    let due = due.clone();
                    win::on_window_thread(move || {
                        due.store(false, Ordering::SeqCst);
                        if let Some(m) = of(id) {
                            m.draw();
                        }
                    });
                }
            }
            if !matches!(e, Event::Changed(_) | Event::Result { .. } | Event::RunFinished) {
                win::on_window_thread(move || {
                    if let Some(m) = of(id) {
                        m.heard(e);
                    }
                });
            }
        });
        let weak = Rc::downgrade(self);
        let on = move |f: &dyn Fn(&Rc<Main>)| {
            if let Some(m) = weak.upgrade() {
                f(&m);
            }
        };
        let g = ui::Main::get(&self.ui);
        g.set_mode_tips(model(actions::MODE_TIPS.map(s)));
        let f = on.clone();
        g.on_act(move |id| f(&|m| m.act(&id)));
        let f = on.clone();
        g.on_mode(move |i| f(&|m| m.mode(i)));
        let f = on.clone();
        g.on_job_menu_asked(move |i| f(&|m| m.job_menu(i)));
        let f = on.clone();
        g.on_job_opened(move |i| f(&|m| if let Some(j) = m.job_row(i) { m.open_job(&j.pid) }));
        let f = on.clone();
        g.on_queue_chosen(move |i| f(&|m| m.queue_chosen(i)));
        let weak = Rc::downgrade(self);
        g.on_key(move |text, ctrl, shift, alt| weak.upgrade().is_some_and(|m| m.key(&text, ctrl, shift, alt)));
        let f = on.clone();
        self.ui.window().on_close_requested(move || {
            f(&|m| m.close());
            CloseRequestResponse::KeepWindowShown
        });
        let f = on.clone();
        vs_ui::theme::on_change(move |look| f(&|m| {
            m.board.look(look.dark);
            m.draw_menus();
        }));
        self.board.look(vs_ui::theme::is_dark());
        // the devices, and settings changed in another window
        self.tick.start(slint::TimerMode::Repeated, Duration::from_secs(1), move || on(&|m| m.draw()));
    }

    // ------------------------------------------------------------ hearing
    fn heard(self: &Rc<Self>, e: Event) {
        match e {
            Event::Status { text, ms } => self.status(&text, ms as u64),
            Event::Message { tone, title, text } => {
                let kind = if tone == Tone::Idle { Kind::Info } else { Kind::Warning };
                dialogs::message(self.owner(), kind, &title, &text, || {});
            }
            Event::Beep => beep(),
            Event::Opened { .. } => {
                self.edited.take();
                self.unlocked.set(false);
                self.filled.take();
                self.tiles.borrow_mut().clear();
                self.chosen.set(None);
                self.close_history();              // it showed the application before
                self.draw();
            }
            Event::JobChanged { pid } => {
                self.edited.replace(Some(pid));
                self.unlocked.set(false);
                self.draw();
            }
            Event::AskFirewall => {
                let c = self.c.clone();
                let title = "Camera blocked by Windows Firewall";
                dialogs::confirm(self.owner(), Kind::Warning, title, vs_light::firewall::EXPLANATION, &[("Allow...", dialogs::Look::Normal), ("Not now", dialogs::Look::Normal)], move |b| {
                    if b == 0 {
                        beside(move || c.allow_firewall(), |_| {});
                    }
                });
            }
            _ => {}
        }
    }
    /// Dialogs of this window stand over it; over the one open now, if any.
    pub(crate) fn owner(&self) -> Option<&Window> {
        (win::modals() == 0 && !self.gone.get()).then(|| self.ui.window())
    }
    pub(crate) fn status(self: &Rc<Self>, text: &str, ms: u64) {
        let g = ui::Main::get(&self.ui);
        g.set_status(s(text));
        let no = self.status_no.get() + 1;
        self.status_no.set(no);
        if ms > 0 {
            let me = Rc::downgrade(self);
            win::later(ms, move || {
                if let Some(m) = me.upgrade().filter(|m| m.status_no.get() == no) {
                    ui::Main::get(&m.ui).set_status(s(""));
                }
            });
        }
    }

    // ------------------------------------------------------------ drawing
    pub(crate) fn advanced(&self) -> bool {
        self.c.settings().yes(ADVANCED, false)
    }
    fn state(&self, v: &View) -> State {
        let set = self.c.settings();
        let target = self.undo_target(v);
        let row = target.and_then(|p| v.jobs.iter().find(|j| j.pid == p));
        let g = ui::Main::get(&self.ui);
        State {
            advanced: self.advanced(), operator: v.operator_mode, parallel: v.parallel, training: set.yes(ADVANCED_TRAINING, false), teach: v.teach_mode,
            running: v.running, barcode: v.barcode.enabled, job_app: v.is_job_app, undo: row.and_then(|r| r.undo.clone()), redo: row.and_then(|r| r.redo.clone()),
            unlocked: self.unlocked.get(), theme: set.theme(), sidebar: if self.advanced() { self.side.get() } else { self.side_simple.get() }, queue: g.get_queue(),
        }
    }
    /// The only job, or the one changed last.
    fn undo_target(&self, v: &View) -> Option<String> {
        let last = self.edited.borrow().clone().filter(|p| v.jobs.iter().any(|j| j.pid == *p));
        last.or_else(|| (v.jobs.len() == 1).then(|| v.jobs[0].pid.clone()))
    }
    fn now(&self) -> (Arc<View>, State) {
        let v = self.c.view();
        let st = self.state(&v);
        (v, st)
    }
    fn draw_menus(&self) {
        let (_, st) = self.now();
        let bar: Vec<BarTool> = actions::bar(&st).into_iter().map(|t| BarTool { id: t.id.into(), text: t.text.into(), tip: t.tip.into(), enabled: t.enabled, checked: t.checked }).collect();
        let new = (st, bar);
        if self.menus.borrow().as_ref() == Some(&new) {
            return;
        }
        let (g, st) = (ui::Main::get(&self.ui), &new.0);
        // the bar first: Advanced mode shows buttons that only its bar has
        g.set_bar(model(new.1.clone()));
        g.set_advanced(st.advanced);
        g.set_operator(st.operator);
        g.set_mode_tips(model(actions::MODE_TIPS.iter().enumerate().map(|(i, t)| s(if i == 1 && st.operator { actions::BUILD_LOCKED } else { t }))));
        g.set_menu_bar(menu_again(g.get_menu_bar(), actions::menu_bar(st)));
        g.set_more(menu_again(g.get_more(), actions::more(st)));
        g.set_run_menu(menu_again(g.get_run_menu(), actions::run_menu(st)));
        g.set_sidebar(if st.advanced { self.side.get() } else { self.side_simple.get() });
        self.menus.replace(Some(new));
    }
    /// Everything that is not as it was drawn last.
    pub(crate) fn draw(self: &Rc<Self>) {
        if self.gone.get() {
            return;
        }
        let v = self.c.view();
        let g = ui::Main::get(&self.ui);
        self.draw_menus();
        let look = self.c.settings().results();
        let text = |k: &str| look.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        self.board.colours(&text("ok_colour"), &text("ng_colour"));
        self.board.draw();
        let old = self.view.replace(Some(v.clone()));
        let old = old.as_deref();
        let quick = self.c.settings().text("inspect/quick", "true").to_lowercase();
        let inspect = !v.jobs.is_empty() && quick != "false" && quick != "0";
        if inspect != g.get_inspect() {
            g.set_inspect(inspect);
            self.tiles.borrow_mut().clear();
        }
        if old.map(|o| &o.title) != Some(&v.title) {
            self.ui.set_caption(s(&v.title));
        }
        g.set_project(s(&v.app_name));
        g.set_has_jobs(!v.jobs.is_empty());
        g.set_continuous(v.continuous);
        g.set_line(s(&v.line));
        g.set_line_tone(tone(Some(v.line_tone)));
        g.set_engine(s(if v.jobs.is_empty() { "" } else { &v.engine }));
        if old.map(|o| &o.devices) != Some(&v.devices) {
            g.set_devices(model(v.devices.iter().map(|d| Device {
                icon: d.icon.into(), label: s(&d.label), tip: s(&d.detail),
                dot: match d.state {
                    "ok" => "pass",
                    "error" => "fail",
                    _ => "idle",
                }.into(),
            })));
        }
        self.draw_jobs(&v, old);
        let fresh = self.fresh.take();
        let held = !fresh && cancelled(&v) && old.is_some_and(|o| !cancelled(o) || (self.held.get() && o.banner == v.banner && o.failed == v.failed));
        let was = self.held.replace(held);
        if !held {
            self.draw_verdict(&v, old.filter(|_| !was && !fresh));
        }
        self.draw_barcode(&v);
        self.draw_board(&v, old);
        self.draw_tiles(&v, old, inspect);
        self.draw_queue(&v);
    }
    fn draw_jobs(&self, v: &View, old: Option<&View>) {
        let row = |j: &JobRow| ListRow {
            id: s(&j.pid), text: s(&format!("{}{}", j.name, if j.dirty { " *" } else { "" })), detail: j.result.into(), dot: j.tone.name().into(),
            tone: j.tone.name().into(), tip: s(&j.tip), ..Default::default()
        };
        // a run taken back stays in the list until the next one, as in Python
        let seen = |j: &JobRow| (j.pid.clone(), j.name.clone(), j.dirty, j.result, j.tone, j.tip.clone());
        let undone = |a: &JobRow, b: &JobRow| a.pid == b.pid && a.name == b.name && a.dirty == b.dirty && b.result.is_empty() && b.tile.badge == "UNDONE";
        if old.is_some_and(|o| o.jobs.len() == v.jobs.len() && o.jobs.iter().zip(&v.jobs).all(|(a, b)| seen(a) == seen(b) || undone(a, b))) {
            return;
        }
        let g = ui::Main::get(&self.ui);
        let rows = g.get_jobs();
        let kept = usize::try_from(g.get_job()).ok().and_then(|i| rows.row_data(i)).map(|j| j.id);
        if rows.row_count() == v.jobs.len() && old.is_some_and(|o| o.jobs.iter().zip(&v.jobs).all(|(a, b)| a.pid == b.pid)) {
            v.jobs.iter().enumerate().for_each(|(i, j)| rows.set_row_data(i, row(j)));
        } else {
            g.set_jobs(model(v.jobs.iter().map(row)));
            g.set_job(kept.and_then(|p| v.jobs.iter().position(|j| p == j.pid.as_str())).map_or(-1, |i| i as i32));
        }
    }
    fn draw_verdict(&self, v: &View, old: Option<&View>) {
        let g = ui::Main::get(&self.ui);
        let b = &v.banner;
        if old.map(|o| (&o.banner, v.jobs.is_empty() == o.jobs.is_empty())) != Some((b, true)) {
            let welcome = v.jobs.is_empty();
            g.set_tone(b.tone.name().into());
            g.set_word(s(if welcome { "WELCOME" } else { &b.word }));
            g.set_sub(s(&b.sub));
            g.set_reason(s(&if welcome { String::new() } else { vs_ui::hints::without_keys(&b.text) }));
            if let Some(ms) = b.cycle_ms {
                g.set_cycle(s(&fmt_ms(ms)));
                g.set_clock(s(&chrono::Local::now().format("%H:%M:%S").to_string()));
            }
            let ids = self.c.applications();
            g.set_demo(ids.iter().any(|a| a.0 == "demo_led_panel") && v.app.as_deref() != Some("demo_led_panel"));
        }
        let c = &v.counts;
        let some = !v.jobs.is_empty();
        let count = |n: u64| s(&if some { n.to_string() } else { "-".into() });
        g.set_accepted(count(c.accept));
        g.set_accepted_tone(if c.accept > 0 { "pass" } else { "" }.into());
        g.set_rejected(count(c.reject));
        g.set_rejected_tone(if c.reject > 0 { "fail" } else { "" }.into());
        g.set_yield(s(&c.yield_text));
        g.set_yield_tone(tone(c.yield_tone));
        if old.map(|o| (&o.failed, &o.failed_title)) != Some((&v.failed, &v.failed_title)) {
            const MOST: usize = 14;
            let one = v.failed.windows(2).all(|w| w[0].job == w[1].job);
            g.set_failed(model(v.failed.iter().take(MOST).map(|r| FailedRow {
                check: s(&if one { r.check.clone() } else { format!("{} · {}", r.job, r.check) }), value: s(&r.value), limit: s(&r.limit),
                tip: s(&format!("{} - {}: {} {}", r.job, r.check, r.value, r.limit)),
            })));
            g.set_failed_title(s(&v.failed_title));
            g.set_failed_more(s(&if v.failed.len() > MOST { format!("+ {} more", v.failed.len() - MOST) } else { String::new() }));
        }
    }
    fn draw_barcode(&self, v: &View) {
        let (g, b) = (ui::Main::get(&self.ui), &v.barcode);
        g.set_code_shown(b.visible);
        g.set_code_camera(b.camera);
        g.set_code(s(&b.field));
        g.set_code_state(s(&b.text));
        g.set_code_tone(b.tone.name().into());
        g.set_code_rule(s(&b.rule));
        let name = Path::new(&b.folder).file_name().map_or(String::new(), |n| format!("Pictures: {}", n.to_string_lossy()));
        g.set_code_folder(s(&name));
        g.set_code_folder_tip(s(&b.folder));
        g.set_code_step(b.at.step.map_or(-1, |i| i as i32));
        g.set_code_step_tip(s(&b.at.text));
        g.set_scan_shown(b.at.button);
        g.set_scan_enabled(b.at.can_scan);
        g.set_scan_text(if b.at.stage == "scanning" { "Scanning..." } else { "Scan" }.into());
        g.set_again_shown(b.at.can_read_again);
    }
    fn draw_board(&self, v: &View, old: Option<&View>) {
        let g = ui::Main::get(&self.ui);
        g.set_board_shown(v.board.is_some());
        let Some(b) = v.board.as_ref().filter(|b| old.and_then(|o| o.board.as_ref()) != Some(b)) else { return };
        // cancelled: its jobs and pictures stay in sight
        let stays = cancelled(v) && g.get_board_title() == b.title.as_str();
        g.set_board_title(s(&b.title));
        g.set_board_next(s(&b.next));
        g.set_board_tone(b.tone.name().into());
        g.set_board_spin(b.spin);
        if !stays {
            g.set_board_count(s(&b.count));
            g.set_board_done(b.done as f32 / b.of.max(1) as f32);
            g.set_board_chips(model(b.chips.iter().enumerate().map(|(i, c)| {
                let (mark, tone, tip) = chip(c.state);
                ChipRow { text: s(&format!("{mark} {}. {}", i + 1, c.name)), tone: tone.into(), tip: tip.into() }
            })));
        }
        g.set_board_open(b.open);
        g.set_capture(s(&b.capture));
        g.set_can_capture(b.can_capture);
        g.set_undo(s(&b.undo));
        g.set_can_undo(b.can_undo);
        g.set_can_cancel(b.can_cancel);
    }
    fn draw_tiles(&self, v: &View, old: Option<&View>, inspect: bool) {
        let g = ui::Main::get(&self.ui);
        if inspect {
            return;
        }
        let row = |j: &JobRow| TileRow { pid: s(&j.pid), name: s(&j.name), tone: j.tile.tone.name().into(), badge: s(&j.tile.badge), status: s(&j.tile.status) };
        let rows = g.get_tiles();
        let same = rows.row_count() == v.jobs.len() && rows.iter().zip(&v.jobs).all(|(a, b)| a.pid == b.pid.as_str());
        if same && old.is_some_and(|o| o.jobs == v.jobs) && self.tiles.borrow().len() == v.jobs.len() {
            return;
        }
        if same {
            v.jobs.iter().enumerate().for_each(|(i, j)| rows.set_row_data(i, row(j)));
        } else {
            g.set_tile_columns(match v.jobs.len() {
                0 | 1 => 1,
                2..=4 => 2,
                _ => 3,
            });
            g.set_tiles(model(v.jobs.iter().map(row)));
        }
        let mut shown = self.tiles.borrow_mut();
        for (i, j) in v.jobs.iter().enumerate() {
            let Some(job) = self.c.job(&j.pid) else { continue };
            let as_before = shown.insert(j.pid.clone(), (job.last.clone(), job.reference.clone())).is_some_and(|(last, reference)| {
                last.as_ref().map(Arc::as_ptr) == job.last.as_ref().map(Arc::as_ptr) && crate::board::same(reference.as_ref(), job.reference.as_ref())
            });
            if as_before {
                continue;
            }
            let d = self.hub.display(i + 1, Options::bare());
            d.edit(|d| {
                d.canvas.tag_min_px = 13.0;      // read from a step away
                d.canvas.tag_max_px = 30.0;
                match &job.last {
                    Some(r) => {
                        // every inspection is shown whole
                        d.canvas.tags_only_failures = j.tags_only_failures;
                        d.set_records(vec![Record::new("LastRun.InputImage", r.input.clone(), r.tools().to_vec())], None);
                        d.canvas.fit();
                    }
                    None => d.set_records(vec![Record::new("Reference", job.reference.clone(), vec![])], None),
                }
            });
        }
        shown.retain(|p, _| v.jobs.iter().any(|j| j.pid == *p));
    }

    // ------------------------------------------------------------ the queue
    fn draw_queue(self: &Rc<Self>, v: &View) {
        let g = ui::Main::get(&self.ui);
        let q = &v.queue;
        let (heads, rows) = if self.failures.get() { (&q.failure_heads, &q.failures) } else { (&q.heads, &q.all) };
        let title = if self.failures.get() { "Results queue - failures" } else { "Results queue" };
        let now = (self.failures.get(), rows.iter().map(|r| r.key).collect::<Vec<_>>());
        if self.filled.borrow().as_ref() != Some(&now) {
            self.filled.replace(Some(now));
            g.set_queue_title(title.into());
            let n = heads.len();
            g.set_queue_heads(model(heads.iter().enumerate().map(|(i, h)| Column {
                title: s(h), width: if i + 1 == n { 0.0 } else { [80.0, 180.0, 96.0, 80.0].get(i).copied().unwrap_or(100.0) }, ..Default::default()
            })));
            g.set_queue_rows(model(rows.iter().map(|r| TableRow {
                id: s(&r.key.to_string()), selected: false, tip: s(r.cells.get(4).map_or("", |c| c)),
                cells: model(r.cells.iter().enumerate().map(|(i, c)| {
                    let tone = if i == 2 { if r.passed { "pass" } else { "fail" } } else { "" };
                    QueueCell { text: s(c), tone: tone.into(), dot: tone.into(), ..Default::default() }
                })),
            })));
            // the selection follows its run
            let at = self.chosen.get().and_then(|k| rows.iter().position(|r| r.key == k));
            if at.is_none() {
                self.chosen.set(None);
            }
            g.set_queue_row(at.map_or(-1, |i| i as i32));
        }
        let want = self.chosen.get().or_else(|| rows.first().map(|r| r.key)).filter(|_| g.get_queue());
        if want != self.showing.get() {
            self.showing.set(want);
            self.show_entry(want, v);
        }
    }
    fn queue_chosen(self: &Rc<Self>, i: i32) {
        let v = self.c.view();
        let rows = if self.failures.get() { &v.queue.failures } else { &v.queue.all };
        if let Some(r) = usize::try_from(i).ok().and_then(|i| rows.get(i)) {
            self.chosen.set(Some(r.key));
            self.draw();
        }
    }
    fn show_entry(self: &Rc<Self>, key: Option<u64>, v: &View) {
        let d = self.hub.display(0, Options::bare());
        let Some(key) = key else { return d.edit(|d| d.set_records(vec![], None)) };
        let only = v.queue.all.iter().chain(v.queue.failures.iter()).find(|r| r.key == key).map(|r| r.pid.clone())
            .and_then(|p| v.jobs.iter().find(|j| j.pid == p)).is_some_and(|j| j.tags_only_failures);
        let (c, me) = (self.c.clone(), Rc::downgrade(self));
        beside(move || c.queue_picture(key), move |got| {
            let Some(m) = me.upgrade().filter(|m| m.showing.get() == Some(key)) else { return };
            if let Ok(Some((picture, tools))) = got {
                m.hub.display(0, Options::bare()).edit(|d| {
                    d.canvas.tags_only_failures = only;
                    d.set_records(vec![Record::new("Record", Some(picture), tools)], None);
                    d.canvas.fit();
                });
            }
        });
    }

    // ------------------------------------------------------------ jobs
    fn job_row(&self, i: i32) -> Option<JobRow> {
        self.c.view().jobs.get(usize::try_from(i).ok()?).cloned()
    }
    pub(crate) fn current_job(&self) -> Option<JobRow> {
        self.job_row(ui::Main::get(&self.ui).get_job())
    }
    fn job_menu(&self, i: i32) {
        let (_, st) = self.now();
        let job = self.job_row(i).filter(|_| i >= 0).map(|j| actions::Job { trained: self.c.job(&j.pid).is_some_and(|n| n.trained), uses_camera: j.uses_camera });
        ui::Main::get(&self.ui).set_job_menu(if self.c.locked_out() { model([]) } else { menu(actions::job_menu(&st, job.as_ref())) });
    }
    pub(crate) fn open_job(&self, pid: &str) {
        if !self.c.locked_out() {
            vs_shell::windows().open_job(pid);
        }
    }
    /// The job chosen in the sidebar, the only one, or asked for.
    fn job_in_front(self: &Rc<Self>, then: impl FnOnce(&Rc<Main>, String) + 'static) {
        let v = self.c.view();
        if let Some(j) = self.current_job().or_else(|| v.jobs.first().filter(|_| v.jobs.len() == 1).cloned()) {
            return then(self, j.pid);
        }
        if v.jobs.is_empty() || self.c.locked_out() {
            return;
        }
        let (names, me): (Vec<String>, _) = (v.jobs.iter().map(|j| j.name.clone()).collect(), self.clone());
        dialogs::choice(self.owner(), "Rename job", "Which job?", &names, 0, move |i| {
            if let Some(j) = i.and_then(|i| v.jobs.get(i)) {
                then(&me, j.pid.clone());
            }
        });
    }
    fn mode(self: &Rc<Self>, i: i32) {
        match i {
            1 => self.build(),
            2 => self.show_history(),
            _ => {
                self.side_simple.set(false);
                win::to_front(self.ui.window());
            }
        }
        self.sidebar_as_kept();
    }
    fn sidebar_as_kept(&self) {
        let on = if self.advanced() { self.side.get() } else { self.side_simple.get() };
        ui::Main::get(&self.ui).set_sidebar(on);
    }
    /// The job chosen in the sidebar, or the first one, in its editor.
    fn build(self: &Rc<Self>) {
        if self.c.locked_out() {
            return;
        }
        match self.current_job().or_else(|| self.job_row(0)) {
            Some(j) => {
                self.side_simple.set(true);
                self.open_job(&j.pid);
            }
            None => self.status("Nothing to build yet - start a project from More > New project", 6000),
        }
    }

    // ------------------------------------------------------------ commands
    pub(crate) fn is_busy(&self) -> bool {
        self.busy.get()
    }
    /// A command that may ask, on a thread of its own; None: cancelled. The
    /// answers given come along, for a command that follows it.
    pub(crate) fn ask<T: Send + 'static>(self: &Rc<Self>, said: Said, command: impl Fn(&Controller, &Said) -> Asked<T> + Send + Sync + 'static, done: impl FnOnce(&Rc<Main>, Option<(T, Said)>) + 'static) {
        if self.busy.replace(true) {
            return;
        }
        self.ask_on(said, Arc::new(command), Box::new(done));
    }
    #[allow(clippy::type_complexity)]
    fn ask_on<T: Send + 'static>(self: &Rc<Self>, said: Said, command: Arc<dyn Fn(&Controller, &Said) -> Asked<T> + Send + Sync>, done: Box<dyn FnOnce(&Rc<Main>, Option<(T, Said)>)>) {
        let (c, f, me) = (self.c.clone(), command.clone(), self.clone());
        beside(move || (f(&c, &said), said), move |got| match got {
            Err(why) => {
                me.busy.set(false);
                done(&me, None);
                dialogs::message(me.owner(), Kind::Warning, "Vision Station", &stopped(&why), || {});
            }
            Ok((Ok(v), said)) => {
                me.busy.set(false);
                done(&me, Some((v, said)));
            }
            Ok((Err(a), said)) => {
                let m = me.clone();
                // No to Yes or No is the end of it: the command would ask again for ever
                let yes_no = a.kind == AskKind::YesNo;
                vs_shell::question(me.owner(), &a, move |answer| match answer.filter(|w| !yes_no || *w != Answer::No) {
                    Some(answer) => m.ask_on(said.with(a.q, answer), command, done),
                    None => {
                        m.busy.set(false);
                        done(&m, None);
                    }
                });
            }
        });
    }
    pub(crate) fn act(self: &Rc<Self>, id: &str) {
        if self.gone.get() {
            return;
        }
        let (v, st) = self.now();
        // the board's own buttons are the operator's
        const BOARD: [&str; 8] = ["queue-closed", "next", "capture", "undo-board", "cancel-board", "scan", "read-again", "code-folder"];
        if !BOARD.contains(&id) && !actions::allowed(id, &st) {
            self.c.locked_out();                     // says so
            return;
        }
        if BOARD.contains(&id) {
            self.ui.invoke_focus_it();               // their buttons come and go
        }
        let set = self.c.settings();
        let shell = vs_shell::windows;
        match id {
            "next" => {
                let state = ui::Board::get(&self.ui).get_state();
                if state != "inspecting" {
                    if matches!(state.as_str(), "ready" | "accept" | "reject") && v.barcode.enabled {
                        self.c.scan_now();
                    } else {
                        self.c.run_once();
                    }
                }
            }
            "run" => {
                let open = v.board.as_ref().is_some_and(|b| b.open);
                if st.teach && !open {
                    shell().train("");               // every job
                } else {
                    self.c.run_once();
                }
            }
            "continuous" => if v.continuous { self.c.stop() } else { self.c.start_continuous(None) },
            "stop" => self.c.stop(),
            "parallel" => self.c.set_parallel(!v.parallel),
            "run-normal" => self.c.set_teach_mode(false),
            "run-teach" => self.c.set_teach_mode(true),
            "capture" => drop(self.c.capture_next()),
            "undo-board" => drop(self.c.undo_last_job()),
            "cancel-board" => self.ask(Said::nothing(), |c, said| c.cancel_board(said), |_, _| {}),
            "scan" => drop(self.c.scan_now()),
            "read-again" => drop(self.c.read_again()),
            "code-folder" => if !v.barcode.folder.is_empty() { (self.out.show)(Path::new(&v.barcode.folder)) },
            "reset" => {
                self.filled.take();
                self.fresh.set(true);
                self.c.reset_counts();
                self.board.model.lock().unwrap_or_else(|e| e.into_inner()).reset();
            }
            "undo" | "redo" => match self.undo_target(&v) {
                Some(p) => drop(if id == "undo" { self.c.undo(&p) } else { self.c.redo(&p) }),
                None => self.status(&format!("Nothing to {id}"), 2000),
            },
            "save-all" => drop(self.c.save_all()),
            "new" => self.new_application(),
            "open" => self.choose_application(),
            "demo" => self.open_application("demo_led_panel"),
            "export" => self.export_package(),
            "import" => self.import_package(),
            "results" => shell().show_settings("results"),
            "settings" => shell().show_settings("general"),
            "line" => shell().show_communication(),
            "posted" => shell().show_posted_items(),
            "barcode" => shell().show_barcode_settings(),
            "live" => shell().show_live_camera(None),
            "find" => shell().find_picture(),
            "history" => self.show_history(),
            "jobs" => {
                let at = (12.0, if st.advanced { 31.0 } else { 60.0 });
                let current = self.current_job().map(|j| j.pid);
                self.jobs_popup(None, at, current.as_deref(), Popup::Open);
            }
            "add-job" => self.add_job(|_, _| {}),
            "rename-project" => vs_shell::ask_through(self.owner(), { let c = self.c.clone(); move |said| c.rename_project(said) }, |_| {}),
            "job-rename" => self.job_in_front(|m, pid| m.rename_job(&pid, Said::nothing())),
            "job-open" | "job-picture" | "job-remove" | "job-teach" | "job-live" | "job-untrain" => {
                let Some(pid) = self.current_job().map(|j| j.pid) else { return };
                match id {
                    "job-remove" => self.remove_job(&pid),
                    "job-teach" => shell().train(&pid),
                    "job-live" => self.live_test(&pid),
                    "job-picture" => shell().picture_settings(&pid),
                    "job-untrain" => self.ask(Said::nothing(), move |c, said| c.remove_advanced(&pid, said), |_, _| {}),
                    _ => self.open_job(&pid),
                }
            }
            "operator" if v.operator_mode => vs_shell::ask_through(self.owner(), { let c = self.c.clone(); move |said| c.exit_operator_mode(said) }, {
                let me = self.clone();
                move |left| if left {
                    me.unlocked.set(true);
                    me.draw_menus();
                }
            }),
            "operator" => {
                let me = self.clone();
                vs_shell::ask_through(self.owner(), { let c = self.c.clone(); move |said| c.enter_operator_mode(said) }, move |on| if on {
                    me.mode(0);
                });
            }
            "password" => {
                let set = set.clone();
                dialogs::password(self.owner(), "Supervisor password", "New password (empty to remove):", move |p| if let Some(p) = p {
                    set.set_password(&p);
                });
            }
            "run-view" => self.mode(0),
            "close-editors" => shell().close_editors(),
            "queue-all" | "queue-failures" => {
                self.failures.set(id == "queue-failures");
                self.draw();
            }
            "queue" => {
                ui::Main::get(&self.ui).set_queue(!st.queue);
                self.draw();
            }
            // the panel's own x
            "queue-closed" => self.draw(),
            "sidebar" => {
                self.side.set(!self.side.get());
                self.sidebar_as_kept();
                self.draw();
            }
            "reset-layout" => {
                let g = ui::Main::get(&self.ui);
                self.side.set(true);
                g.set_sidebar_size(250.0);
                g.set_queue(true);
                g.set_queue_size(158.0);
                g.set_queue_split(510.0);
                g.set_queue_split_at(1390.0);
                self.sidebar_as_kept();
                self.draw();
            }
            "theme-system" | "theme-light" | "theme-dark" => {
                let mode = &id[6..];
                set.set(THEME, mode);
                vs_ui::theme::apply(mode);
            }
            "advanced" => self.advanced_mode(!st.advanced),
            "getting-started" => dialogs::message(self.owner(), Kind::Info, "Getting started", actions::GETTING_STARTED, || {}),
            "shortcuts" => self.show_shortcuts(),
            "check" => self.check_installation(),
            "about" => self.show_about(),
            "exit" => self.close(),
            _ => if let Some(pid) = id.strip_prefix("open-job:") {
                self.open_job(pid);
            },
        }
        self.draw_menus();
    }
    /// The window's keys: true when one was meant for it.
    fn key(self: &Rc<Self>, text: &str, ctrl: bool, shift: bool, alt: bool) -> bool {
        use slint::platform::Key;
        let is = |k: Key| text == SharedString::from(k).as_str();
        let v = self.c.view();
        let board = v.board.as_ref().filter(|b| b.open);
        let id = match (ctrl, shift, alt) {
            (false, false, false) if is(Key::F5) => "run",
            // Scan's key while there is a Scan button
            (false, false, false) if is(Key::F6) => if v.barcode.at.button { "scan" } else { "continuous" },
            (false, false, false) if is(Key::Escape) && board.is_some() => "cancel-board",
            (true, false, false) => match text {
                "z" => if board.is_some_and(|b| b.can_undo) { "undo-board" } else { "undo" },
                "y" => "redo",
                "s" => "save-all",
                "o" => "open",
                "j" => "add-job",
                "f" => "find",
                "," => "settings",
                "1" | "2" | "3" => {
                    self.mode(text.parse::<i32>().unwrap_or(1) - 1);
                    return true;
                }
                _ => return false,
            },
            (true, true, false) if text == "z" || text == "Z" => "redo",
            _ => return false,
        };
        self.act(id);
        true
    }
    pub(crate) fn advanced_mode(self: &Rc<Self>, on: bool) {
        self.c.set_advanced(on);
        self.side_simple.set(false);
        self.draw();
        self.sidebar_as_kept();
        self.close_history();                        // its words are the other view's
    }

    // ------------------------------------------------------------ projects and jobs
    pub(crate) fn open_application(self: &Rc<Self>, app: &str) {
        let app = app.to_string();
        self.ask(Said::nothing(), move |c, said| c.open_application(&app, said), |m, _| m.draw());
    }
    pub(crate) fn open_folder(self: &Rc<Self>, folder: PathBuf) {
        self.ask(Said::nothing(), move |c, said| c.open_project_folder(&folder, said), |m, _| m.draw());
    }
    /// What is unsaved or unfinished first, then the name, then the picture.
    pub(crate) fn new_application(self: &Rc<Self>) {
        self.ask(Said::nothing(), |c, said| c.may_leave(said), |m, got| {
            let Some((true, said)) = got else { return };
            let me = m.clone();
            dialogs::text(m.owner(), "New application", "Name:", "", move |name| {
                let Some(name) = name.filter(|n| !n.trim().is_empty()) else { return };
                me.first_picture("New application", move |m, first| {
                    m.ask(said, move |c, said| c.new_application(&name, &first, said), |m, _| m.draw());
                });
            });
        });
    }
    fn first_picture(self: &Rc<Self>, title: &str, then: impl FnOnce(&Rc<Main>, FirstPicture) + 'static) {
        let me = self.clone();
        vs_shell::windows().first_picture(self.ui.window(), title, Box::new(move |got| if let Some(first) = got {
            then(&me, first);
        }));
    }
    pub(crate) fn add_job(self: &Rc<Self>, done: impl FnOnce(&Rc<Main>, &str) + 'static) {
        self.ask(Said::nothing(), |c, said| c.may_add_job(None, said), |m, got| {
            let Some((true, said)) = got else { return };
            let me = m.clone();
            dialogs::text(m.owner(), "Add job", "Job name:", "", move |name| {
                let Some(name) = name.filter(|n| !n.trim().is_empty()) else { return };
                let n = name.clone();
                me.ask(said, move |c, said| c.may_add_job(Some(&n), said), move |m, got| {
                    let Some((true, said)) = got else { return };
                    m.first_picture("Add job", move |m, first| {
                        m.ask(said, move |c, said| c.add_job(&name, &first, said), move |m, got| {
                            m.draw();
                            if let Some((Some(pid), _)) = got {
                                done(m, &pid);
                            }
                        });
                    });
                });
            });
        });
    }
    pub(crate) fn rename_job(self: &Rc<Self>, pid: &str, said: Said) {
        let pid = pid.to_string();
        self.ask(said, move |c, said| c.rename_job(&pid, said), |m, _| m.draw());
    }
    pub(crate) fn remove_job(self: &Rc<Self>, pid: &str) {
        let pid = pid.to_string();
        self.ask(Said::nothing(), move |c, said| c.remove_job(&pid, said), |m, _| m.draw());
    }
    fn export_package(self: &Rc<Self>) {
        let Some(app) = self.c.view().app.clone() else { return };
        const FILTER: &str = "Vision Station package (*.vsp)";
        (self.out.save)(self.owner(), "Export package", Path::new(&format!("{app}.vsp")), FILTER, self.chosen(|m, path| {
            m.ask(Said::nothing(), move |c, said| c.export_package(&path, false, said), |_, _| {});
        }));
    }
    fn import_package(self: &Rc<Self>) {
        (self.out.open)(self.owner(), "Import package", Path::new(""), "Vision Station package (*.vsp)", self.chosen(|m, path| {
            m.ask(Said::nothing(), move |c, said| c.import_package(&path, said), |m, _| m.draw());
        }));
    }
    /// What to do with the path from a file window. The program went on
    /// meanwhile: a command begun then comes to its end first, and nothing is
    /// done once the program closes.
    pub(crate) fn chosen(self: &Rc<Self>, f: impl FnOnce(&Rc<Main>, PathBuf) + 'static) -> Chosen {
        fn go(me: Weak<Main>, path: PathBuf, f: impl FnOnce(&Rc<Main>, PathBuf) + 'static) {
            let Some(m) = me.upgrade().filter(|m| !m.gone.get()) else { return };
            if m.busy.get() {
                return win::later(50, move || go(me, path, f));
            }
            f(&m, path);
        }
        let me = Rc::downgrade(self);
        Box::new(move |path| if let Some(path) = path { go(me, path, f) })
    }

    // ------------------------------------------------------------ the end
    fn close(self: &Rc<Self>) {
        if self.closing.get() || self.gone.get() || self.busy.get() {
            return;
        }
        self.closing.set(true);
        // first the unsaved edits, then what an editor has to ask, then the end
        self.ask(Said::nothing(), |c, said| c.may_close(said), |m, got| {
            let Some((true, said)) = got else { return m.closing.set(false) };
            let m = m.clone();
            vs_shell::windows().ask_close_editors(Box::new(move |go| if go {
                m.end(said);
            } else {
                m.closing.set(false);
            }));
        });
    }
    fn end(self: &Rc<Self>, said: Said) {
        if self.busy.get() {                                     // begun while an editor asked
            let m = self.clone();
            return win::later(50, move || m.end(said));
        }
        self.ask(said, |c, said| c.close(said), |m, got| {
            if !matches!(got, Some((true, _))) {
                m.closing.set(false);
                return;
            }
            m.keep_place();
            m.tick.stop();
            m.close_windows();
            m.gone.set(true);
            let _ = m.ui.hide();
            let _ = slint::quit_event_loop();
        });
    }
    /// Size and place, the sidebar and the queue as they were left.
    fn keep_place(&self) {
        let g = ui::Main::get(&self.ui);
        self.c.settings().set("main_window", json!({
            "place": win::place(self.ui.window()), "sidebar": self.side.get(), "queue": g.get_queue(), "sidebar_size": g.get_sidebar_size() as f64,
            "queue_size": g.get_queue_size() as f64, "queue_split": g.get_queue_split() as f64, "queue_split_at": g.get_queue_split_at() as f64,
        }));
    }
}
fn cancelled(v: &View) -> bool {
    v.board.as_ref().is_some_and(|b| !b.open && b.next.ends_with(" cancelled  -  scan the next board"))
}
/// A board's job: mark, tone and what the pointer reads.
fn chip(state: &str) -> (&'static str, &'static str, &'static str) {
    match state {
        "pass" => ("✓", "pass", "inspected - ACCEPT"),
        "fail" => ("✗", "fail", "inspected - REJECT"),
        "busy" => ("●", "warn", "being inspected"),
        "next" => ("▶", "warn", "next picture"),
        _ => ("○", "idle", "waiting"),
    }
}
/// Projects in this folder itself, or right under it.
pub(crate) fn projects_in(folder: &Path) -> Vec<PathBuf> {
    if is_project(folder) {
        return vec![absolute(folder)];
    }
    let mut inside: Vec<PathBuf> = std::fs::read_dir(folder).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| is_project(p)).collect();
    inside.sort();
    inside
}
