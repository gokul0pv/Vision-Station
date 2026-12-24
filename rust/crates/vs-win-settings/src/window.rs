//! The Settings window: shows the pages and does what they ask for.
use crate::pages::{Do, Edit, LightNow};
use crate::state::{Pages, CAMERA, PAGES, SECURITY};
use crate::ui::{ListRow, MenuRow, PageView, SettingsWindow};
use crate::view::Models;
use crate::work;
use serde_json::Value;
use slint::{ComponentHandle, ModelRc, Timer, TimerMode, VecModel, Window};
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use vs_core::py::Dict;
use vs_light::firewall;
use vs_station::source::{Camera, SharedCamera};
use vs_station::{settings as keys, Controller, Event};
use vs_ui::{dialogs, window as win};

type Slow<T> = Arc<dyn Fn() -> T + Send + Sync>;
/// What the windows need of this PC beside the controller.
#[derive(Clone)]
pub struct Outside {
    /// serial ports: name, description
    pub ports: Slow<Vec<(String, String)>>,
    /// looks for the light controller on every one
    pub find_light: Slow<Option<String>>,
    /// Basler cameras this PC can discover
    pub cameras: Slow<Result<Vec<Dict>, String>>,
    pub offer_firewall: Slow<bool>,
    pub allow_firewall: Slow<bool>,
    /// how this PC trains or why it cannot, and this PC in words
    pub pc: Slow<(Result<String, String>, String)>,
    /// a folder chosen by the user; the answer comes later
    #[allow(clippy::type_complexity)]
    pub folder: Rc<dyn Fn(&Window, &Path, Box<dyn FnOnce(Option<PathBuf>)>)>,
    pub open: Rc<dyn Fn(&Path)>,
}
impl Default for Outside {
    fn default() -> Outside {
        Outside {
            ports: Arc::new(vs_light::port::list_ports),
            find_light: Arc::new(|| vs_light::light::find_port(None, &vs_light::port::real_opener())),
            cameras: Arc::new(|| vs_camera::list_devices(&*vs_camera::system()).map_err(|e| e.0)),
            offer_firewall: Arc::new(firewall::should_offer),
            allow_firewall: Arc::new(|| firewall::allow(None)),
            pc: Arc::new(|| {
                let trains = vs_engine::training::can_train();
                (trains, vs_os::profile::current(|| vs_engine::infer::gpu_providers().into_iter().map(String::from).collect()).0.describe())
            }),
            folder: Rc::new(|w, start, done| vs_ui::files::ask_folder(Some(w), "Choose a folder", start, done)),
            open: Rc::new(crate::open_folder),
        }
    }
}

pub struct Settings {
    ui: SettingsWindow,
    c: Controller,
    out: Outside,
    pages: RefCell<Pages>,
    models: Vec<Models>,
    colours: RefCell<Option<vs_ui::picker::Pair>>,
    line: work::Line,
    /// the camera held while its page shows its values, and whether an answer
    /// about it still counts
    camera: RefCell<Option<Arc<SharedCamera>>>,
    looking: RefCell<Arc<AtomicBool>>,
    level: Timer,
    applying: Cell<bool>,
}

impl Settings {
    pub fn open(out: Outside, page: &str) -> Option<Rc<Settings>> {
        let ui = SettingsWindow::new().ok()?;
        vs_ui::follow_theme!(ui, crate::ui::Theme);
        let c = vs_shell::windows().controller();
        let pages = Pages::new(&c, &(out.ports)(), &LightNow::at_once(c.light()));
        ui.set_names(ModelRc::new(PAGES.iter().map(|p| ListRow { id: p.0.into(), text: p.1.into(), icon: p.2.into(), ..Default::default() }).collect::<VecModel<_>>()));
        let models: Vec<Models> = (0..PAGES.len()).map(|_| Models::default()).collect();
        let s = Rc::new(Settings {
            ui, c, out, pages: RefCell::new(pages), models, colours: Default::default(), line: work::Line::new(), camera: Default::default(),
            looking: Default::default(), level: Timer::default(), applying: Cell::new(false),
        });
        s.draw();
        let views: VecModel<PageView> = s.models.iter().enumerate().map(|(i, m)| {
            let p = s.pages.borrow();
            let f = p.form(i);
            PageView { title: f.title.into(), subtitle: f.subtitle.into(), can_restore: f.can_restore, groups: m.groups.clone().into(), colours: m.colours.clone().into() }
        }).collect();
        s.ui.set_pages(ModelRc::new(views));
        s.bind();
        s.look_at_pc();
        s.shown(page);
        Some(s)
    }
    pub fn window(&self) -> SettingsWindow {
        self.ui.clone_strong()
    }
    pub fn show(self: &Rc<Self>, page: &str) {
        if self.ui.window().is_visible() {
            self.pages.borrow_mut().go(page);
            self.draw();
            return win::to_front(self.ui.window());
        }
        self.pages.borrow_mut().reload(&self.c, &LightNow::at_once(self.c.light()));
        self.shown(page);
    }
    fn shown(self: &Rc<Self>, page: &str) {
        {
            let mut p = self.pages.borrow_mut();
            p.go(page);
            p.barcode.show_auto_state(&self.c.scanner_text());
        }
        self.look_at_light();
        self.look_at_firewall();
        self.draw();
        win::show(&self.ui, &Value::Null);
        self.ui.invoke_focus_it();
        win::to_front(self.ui.window());
    }
    pub fn camera_angle(&self, index: usize, angle: f64) {
        if self.ui.window().is_visible() && self.pages.borrow().camera.slot() == index as i64 {
            self.with(|p| p.camera.form.set_num("rotation", angle));
        }
    }
    /// The pages as they are now.
    fn draw(&self) {
        let p = self.pages.borrow();
        for (i, m) in self.models.iter().enumerate() {
            let f = p.form(i);
            m.show(f, self.colours.borrow().as_ref());
            if f.colours.is_some() {
                self.colours.replace(f.colours.clone());
            }
        }
        if self.ui.get_page() != p.current as i32 {
            self.ui.set_page(p.current as i32);
            // the field with the focus may be on the page that went
            self.ui.invoke_focus_it();
        }
        self.ui.set_busy(self.applying.get());
    }
    /// Changes the pages, then shows them.
    fn with<T>(&self, f: impl FnOnce(&mut Pages) -> T) -> T {
        let r = f(&mut self.pages.borrow_mut());
        self.draw();
        r
    }

    fn bind(self: &Rc<Self>) {
        let ui = &self.ui;
        macro_rules! edits {
            ($($on:ident $v:ident $e:expr;)*) => {$(
                let me = Rc::downgrade(self);
                ui.$on(move |i, id, $v| if let Some(me) = me.upgrade() { me.edit(i as usize, &id, $e) });
            )*};
        }
        edits! {
            on_toggled v Edit::On(v);
            on_number v Edit::Number(v as f64);
            on_chosen v Edit::Pick(v);
            on_typed v Edit::Text(v.into());
            on_picked v Edit::Colour(v.into());
        }
        macro_rules! calls {
            ($($on:ident($($a:ident),*) $me:ident => $e:expr;)*) => {$(
                let me = Rc::downgrade(self);
                ui.$on(move |$($a),*| if let Some($me) = me.upgrade() { $e });
            )*};
        }
        calls! {
            on_clicked(i, id, x, y) me => {
                // the field left by this click tells its number first
                let id = id.to_string();
                win::later(0, move || me.clicked(i as usize, &id, (x, y)));
            };
            on_custom(_i, id) me => me.act(vec![Do::MixColour(if id == "ngColour" { "ngColour" } else { "okColour" })], (0.0, 0.0));
            on_restore(i) me => me.ask_restore(i as usize);
            on_camera_chosen(a) me => me.edit(CAMERA, "address", Edit::Text(a.into()));
            on_cancel() me => me.close();
            on_apply() me => win::later(0, move || me.apply(false));
            on_done() me => win::later(0, move || me.apply(true));
            on_scanner(text) me => me.with(|p| p.barcode.show_auto_state(&text));
        }
        let me = Rc::downgrade(self);
        ui.window().on_close_requested(move || {
            if let Some(me) = me.upgrade() {
                me.release();
            }
            slint::CloseRequestResponse::HideWindow
        });
        let ui = self.ui.as_weak();
        crate::close_when_locked(&self.c, move || if let Some(ui) = ui.upgrade().filter(|ui| ui.window().is_visible()) { ui.invoke_cancel() });
        // the scanner's search goes on while the page is open
        let ui = self.ui.as_weak();
        self.c.listen(move |e| {
            if let Event::Scanner(text) = e {
                let ui = ui.clone();
                win::on_window_thread(move || {
                    if let Some(ui) = ui.upgrade() {
                        ui.invoke_scanner(text.into());
                    }
                });
            }
        });
    }
    fn clicked(self: &Rc<Self>, i: usize, id: &str, at: (f32, f32)) {
        self.remember_page();
        let todo = self.with(|p| p.edit(&self.c, i, id, &Edit::Click));
        self.act(todo, at);
    }
    fn edit(self: &Rc<Self>, i: usize, id: &str, e: Edit) {
        self.remember_page();
        let todo = self.with(|p| p.edit(&self.c, i, id, &e));
        self.act(todo, (0.0, 0.0));
    }
    /// The list at the left was used.
    fn remember_page(&self) {
        self.pages.borrow_mut().current = self.ui.get_page().max(0) as usize;
    }
    /// `f` with the window as it is then, unless it is gone.
    fn then<T>(self: &Rc<Self>, f: impl FnOnce(&Rc<Settings>, T) + 'static) -> impl FnOnce(T) + 'static {
        let me = Rc::downgrade(self);
        move |v| {
            if let Some(me) = me.upgrade() {
                f(&me, v);
            }
        }
    }

    fn act(self: &Rc<Self>, todo: Vec<Do>, at: (f32, f32)) {
        let (c, set) = (&self.c, self.c.settings());
        let owner = self.ui.window();
        for d in todo {
            match d {
                Do::Theme(t) => {
                    set.set(keys::THEME, t.as_str());
                    vs_ui::theme::apply(&t);
                }
                Do::Glass(on) => {
                    set.set(keys::GLASS, on);
                    vs_ui::theme::set_glass(on);
                }
                Do::Advanced(on) => vs_shell::windows().advanced_mode(on),
                Do::Parallel(on) => c.set_parallel(on),
                Do::Training(on) => c.set_advanced_training(on),
                Do::TrainingSize(s) => set.set(keys::TRAINING_SIZE, s),
                Do::Vivid(on) => set.set(keys::VIVID, on),
                Do::CheckInstallation => vs_shell::windows().check_installation(),
                Do::LoadCamera(i) => {
                    self.release();
                    self.with(|p| p.load_camera(c, i));
                    self.look_at_firewall();
                }
                Do::FindCameras => {
                    let look = self.out.cameras.clone();
                    work::beside(move || look(), self.then(move |me, found: Result<Result<Vec<Dict>, String>, String>| {
                        let found = found.and_then(|f| f);
                        let rows = me.with(|p| p.camera.found(found.as_deref().map_err(|e: &String| e.clone())));
                        if !rows.is_empty() {
                            me.ui.set_found(ModelRc::new(rows.into_iter().map(|(t, a)| MenuRow { id: a.into(), text: t.into(), ..Default::default() })
                                .collect::<VecModel<_>>()));
                            me.ui.invoke_show_found(at.0, at.1);
                        }
                    }));
                }
                Do::Connect => self.connect(),
                Do::Live => {
                    let w = self.pages.borrow().wanted();
                    let c = c.clone();
                    self.line.run(move || {
                        let (i, s) = w.camera();
                        c.apply_camera(i, s);
                        i
                    }, |i| match i {
                        Ok(i) => vs_shell::windows().show_live_camera(Some(i.max(0) as usize)),
                        Err(e) => vs_shell::windows().status(&e, 8000),
                    });
                }
                Do::AllowFirewall => {
                    let allow = self.out.allow_firewall.clone();
                    work::beside(move || allow(), self.then(|me, ok| me.with(|p| match ok {
                        Ok(ok) => p.camera.firewall_answer(ok),
                        Err(e) => p.camera.say(e, "fail"),
                    })));
                }
                Do::KeepAddress => self.keep_address(),
                Do::Balance { save } => self.balance(save),
                Do::FindLight => {
                    self.with(|p| p.light.say("Looking on every serial port...", ""));
                    let (l, find) = (c.light().clone(), self.out.find_light.clone());
                    // connected: it is answering there
                    work::beside(move || if l.connected() { Some(l.port()) } else { find() },
                                 self.then(|me, port: Result<Option<String>, String>| me.with(|p| match port {
                                     Ok(port) => p.light.found(&port.unwrap_or_default()),
                                     Err(e) => p.light.say(e, "fail"),
                                 })));
                }
                Do::TestLight(on) => {
                    let (l, mut v) = (c.light().clone(), self.pages.borrow().light.values());
                    v.insert("enabled".into(), true.into());
                    self.line.run(move || {
                        l.configure(&v);
                        (l.test(on).err().map(|e| e.0), l.port())
                    }, self.then(move |me, r: Result<(_, String), String>| {
                        let (e, port) = r.unwrap_or_else(|e| (Some(e), String::new()));
                        me.with(|p| p.light.tested(on, &port, e));
                    }));
                }
                Do::SendLevel => {
                    let me = Rc::downgrade(self);
                    // the light follows the number
                    self.level.start(TimerMode::SingleShot, Duration::from_millis(150), move || {
                        if let Some(me) = me.upgrade() {
                            me.send_level();
                        }
                    });
                }
                Do::Browse(id) => {
                    let start = self.pages.borrow().form(self.pages.borrow().current).text(id).to_string();
                    let start = if start.is_empty() { std::env::home_dir().unwrap_or_default() } else { start.into() };
                    let page = self.pages.borrow().current;
                    (self.out.folder)(owner, &start, Box::new(self.then(move |me, d: Option<PathBuf>| {
                        // closed meanwhile (Operator Mode does that): as with Cancel
                        let Some(d) = d.filter(|_| me.ui.window().is_visible()) else { return };
                        me.edit(page, id, Edit::Text(vs_station::settings::absolute(&d).to_string_lossy().into_owned()));
                    })));
                }
                Do::Open(d) => {
                    let _ = std::fs::create_dir_all(&d);
                    (self.out.open)(Path::new(&d));
                }
                Do::MixColour(id) => {
                    let p = self.pages.borrow();
                    let Some(pair) = &p.results.form.colours else { continue };
                    let one = if id == "ngColour" { &pair.1 } else { &pair.0 };
                    let taken = one.blocked();
                    let taken = taken.0.map(|h| (h.to_string(), taken.1.to_string()));
                    dialogs::colour(Some(owner), &format!("{} colour", one.name), one.colour(), taken, self.then(move |me, c: Option<String>| {
                        if let Some(c) = c {
                            me.edit(3, id, Edit::Colour(c));
                        }
                    }));
                }
                Do::OperatorMode => {
                    self.close();
                    let on = c.view().operator_mode;
                    let c = c.clone();
                    crate::over_main(|main| {
                        let c = c.clone();
                        vs_shell::ask_through(main, move |said| if on { c.exit_operator_mode(said) } else { c.enter_operator_mode(said) }, |_| ());
                    });
                }
                Do::Password => {
                    let set = set.clone();
                    dialogs::password(Some(owner), "Supervisor password", "New password (empty to remove):", move |p| {
                        if let Some(p) = p.filter(|_| !crate::locked()) {
                            set.set_password(&p);
                        }
                    });
                }
            }
        }
    }

    // ------------------------------------------------------------ looked up beside
    fn look_at_pc(self: &Rc<Self>) {
        let look = self.out.pc.clone();
        work::beside(move || look(), self.then(|me, r: Result<(_, String), String>| {
            let (trains, pc) = r.unwrap_or_else(|e| (Err(e), String::new()));
            me.with(|p| p.general.set_pc(&Some(trains), &pc));
        }));
    }
    fn look_at_light(self: &Rc<Self>) {
        self.pages.borrow_mut().light.say("", "");
        let l = self.c.light().clone();
        self.line.run(move || LightNow::of(&l), self.then(|me, now| me.with(|p| match now {
            Ok(now) => p.light.show_state(&now),
            Err(e) => p.light.say(e, "fail"),
        })));
    }
    fn look_at_firewall(self: &Rc<Self>) {
        let need = self.out.offer_firewall.clone();
        work::beside(move || need(), self.then(|me, need: Result<bool, String>| me.with(|p| p.camera.offer_firewall(need.unwrap_or(false)))));
    }

    // ------------------------------------------------------------ the camera
    fn release(&self) {
        self.looking.borrow().store(false, Ordering::SeqCst);
        if let Some(cam) = self.camera.take() {
            // waits until it is closed, when nobody else has it
            self.line.run(move || cam.stop(), |_| ());
        }
    }
    /// Saves, then opens the camera all jobs and Live View share, and reads
    /// its ranges and current values.
    fn connect(self: &Rc<Self>) {
        self.release();
        let still = Arc::new(AtomicBool::new(true));
        self.looking.replace(still.clone());
        let w = self.with(|p| {
            p.camera.connecting();
            p.wanted()
        });
        let c = self.c.clone();
        self.line.run(move || {
            let (i, s) = w.camera();
            c.apply_camera(i, s);
            Arc::new(c.cameras().open(i))
        }, self.then(move |me, cam: Result<Arc<SharedCamera>, String>| {
            let here = still.load(Ordering::SeqCst);
            let cam = match cam {
                Ok(cam) if here => cam,
                Ok(cam) => return me.line.run(move || cam.stop(), |_| ()),
                Err(e) if here => return me.with(|p| p.camera.not_opened(&e)),
                Err(_) => return,
            };
            me.camera.replace(Some(cam.clone()));
            let going = still.clone();
            work::beside(move || {
                let t = Instant::now();
                while cam.backend().is_none() && cam.is_alive() && t.elapsed().as_secs() < 20 && going.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(50));
                }
                let d = cam.backend().and_then(|_| cam.thread()).and_then(|t| t.describe().ok().flatten());
                (cam.backend(), cam.last_error(), d)
            }, me.then(move |me, r: Result<(Option<String>, String, Option<Dict>), String>| {
                let (backend, error, d) = r.unwrap_or_else(|e| (None, e, None));
                if still.load(Ordering::SeqCst) {
                    me.with(|p| match backend {
                        Some(b) => p.camera.connected(&b, d.as_ref()),
                        None => p.camera.not_opened(&error),
                    });
                }
            }));
        }));
    }
    fn keep_address(self: &Rc<Self>) {
        let t = self.camera.borrow().as_ref().filter(|c| c.backend().as_deref() == Some("pylon")).and_then(|c| c.thread());
        let Some(t) = t else {
            return self.with(|p| p.camera.say("Connect to the camera first.", "warn"));
        };
        work::beside(move || t.call(|c| c.map_or(Ok(None), |c| c.store_ip(None, None, None).map(Some))).map(|ip| ip.map(Value::Object)).map_err(|e| e.0),
                     self.then(|me, ip: Result<_, String>| me.with(|p| p.camera.stored_ip(ip.and_then(|ip| ip)))));
    }
    /// The colour gains that make white white. Reset (`save`) uses the camera
    /// as it is saved, without applying other changes on the page.
    fn balance(self: &Rc<Self>, save: bool) {
        let c = self.c.clone();
        let i = self.pages.borrow().camera.slot();
        let kept = c.settings().camera(i).unwrap_or_default();
        let (view, open) = (c.view(), self.camera.borrow().as_ref().is_some_and(|c| c.is_alive()));
        if !self.with(|p| p.camera.may_balance(&kept, view.running || view.continuous, open, save)) {
            return;
        }
        let progress = dialogs::progress(Some(self.ui.window()), "Vision Station", &format!("Balancing camera {i} on white\u{2026}"), None);
        let mut still = self.looking.borrow().clone();
        if !still.load(Ordering::SeqCst) {
            still = Arc::new(AtomicBool::new(true));
            self.looking.replace(still.clone());
        }
        let held = self.camera.borrow().clone();
        self.line.run(move || {
            let held = held.filter(|_| open).unwrap_or_else(|| Arc::new(c.cameras().open(i)));
            let got = c.white_gains(i);
            if got.is_err() {
                c.cameras().apply(i, &kept);
            }
            (got, held, kept)
        }, self.then(move |me, r: Result<(Result<(f64, f64), String>, Arc<SharedCamera>, vs_camera::CameraSettings), String>| {
            if let Some(p) = progress {
                p.close();
            }
            let here = still.load(Ordering::SeqCst);
            let (got, held, mut kept) = match r {
                Ok(r) => r,
                Err(e) if here => return me.with(|p| p.camera.report(&format!("Color reset failed. {e}"), "warn")),
                Err(_) => return,
            };
            if !here {
                // Operator Mode closed the window meanwhile: nothing is kept
                let c = me.c.clone();
                return me.line.run(move || {
                    if got.is_ok() {
                        c.cameras().apply(i, &kept);
                    }
                    held.stop();
                }, |_| ());
            }
            me.camera.replace(Some(held));
            match got {
                Err(e) => me.with(|p| p.camera.report(&format!("Color reset failed. {e}"), "warn")),
                Ok((r, b)) => {
                    me.with(|p| p.camera.balanced(r, b, save.then_some(&mut kept)));
                    if save {
                        let c = me.c.clone();
                        me.line.run(move || c.apply_camera(i, &kept), |_| ());
                    }
                }
            }
        }));
    }
    fn send_level(self: &Rc<Self>) {
        let (l, p) = (self.c.light().clone(), self.pages.borrow());
        if !l.enabled() || l.port() != p.light.port() {
            return; // not connected with these settings yet
        }
        let level = p.light.form.num("level") as i64;
        self.line.run(move || (!l.send_level(level)).then(|| l.error()), self.then(|me, e: Result<Option<String>, String>| {
            if let Some(e) = e.unwrap_or_else(Some) {
                me.with(|p| p.light.say(if e.is_empty() { "the brightness was not sent".into() } else { e }, "fail"));
            }
        }));
    }

    // ------------------------------------------------------------ defaults, saving
    fn ask_restore(self: &Rc<Self>, i: usize) {
        self.remember_page();
        let owner = self.ui.window();
        if i == SECURITY {
            return self.restore_security();
        }
        let text = self.pages.borrow().restore_question(i);
        dialogs::question(Some(owner), "Restore defaults", &text, false, self.then(move |me, yes| {
            // Operator Mode may have come while it asked
            if yes && !crate::locked() {
                let now = LightNow::at_once(me.c.light());
                let todo = me.with(|p| p.restore(&me.c, i, &now));
                me.act(todo, (0.0, 0.0));
                if i == 2 {
                    me.look_at_light();
                    me.draw();
                }
            }
        }));
    }
    fn restore_security(self: &Rc<Self>) {
        const TITLE: &str = "Restore defaults";
        let owner = self.ui.window();
        if !self.c.settings().has_password() {
            return dialogs::message(Some(owner), dialogs::Kind::Info, TITLE, "Security is at its defaults: no supervisor password.", || ());
        }
        dialogs::password(Some(owner), TITLE, "Restoring the defaults removes the supervisor password.\n\nSupervisor password:", self.then(|me, p: Option<String>| {
            let set = me.c.settings();
            match p.filter(|_| !crate::locked()) {
                Some(p) if set.password_ok(&p) => set.set_password(""),
                Some(_) => dialogs::message(Some(me.ui.window()), dialogs::Kind::Warning, TITLE, "That password is not right.", || ()),
                None => {}
            }
        }));
    }
    fn apply(self: &Rc<Self>, and_close: bool) {
        if self.applying.replace(true) {
            return;
        }
        self.remember_page();
        self.draw();
        let (w, c) = (self.pages.borrow().wanted(), self.c.clone());
        self.line.run(move || w.apply(&c), self.then(move |me, a| {
            me.applying.set(false);
            me.remember_page();
            match a {
                Ok(a) => if me.with(|p| p.applied(a)) && and_close {
                    me.close();
                },
                Err(e) => {
                    me.draw();
                    dialogs::message(Some(me.ui.window()), dialogs::Kind::Warning, "Vision Station", &format!("The settings may not all be applied. {e}"), || ());
                }
            }
        }));
    }
    pub fn close(&self) {
        self.release();
        let _ = self.ui.hide();
    }
}
