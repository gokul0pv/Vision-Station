//! The windows opened from the main one.
use crate::main_window::{model, projects_in, Main};
use crate::ui::{AboutWindow, Cell as TableCell, HistoryWindow, JobsWindow, KeyRow, KeysWindow, ListRow, LiveWindow, OpenWindow, PopupJob, ReportWindow, TableRow};
use crate::work::{beside, stopped};
use crate::actions;
use slint::{CloseRequestResponse, ComponentHandle, SharedString, Window};
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;
use vs_canvas::{Options, Record};
use vs_station::controller::LiveTest;
use vs_station::event::{Said, Q};
use vs_station::settings::{project_name, same_path};
use vs_station::view::History;
use vs_ui::dialogs::{self, Kind};
use vs_ui::window as win;

/// The ones that are open; public for tests.
#[derive(Default)]
pub struct More {
    pub history: RefCell<Option<HistoryWindow>>,
    pub popup: RefCell<Option<JobsWindow>>,
    pub live: RefCell<Option<LiveWindow>>,
    pub report: RefCell<Option<ReportWindow>>,
    pub open: RefCell<Option<OpenWindow>>,
    pub keys: RefCell<Option<KeysWindow>>,
    pub about: RefCell<Option<AboutWindow>>,
}
/// What a job chosen in the popup is for.
#[derive(Clone)]
pub(crate) enum Popup {
    /// its editor opens
    Open,
    Pick(Rc<dyn Fn(&str)>),
}
/// What Open project has to choose from.
#[derive(Debug, Clone, PartialEq)]
pub enum Choice {
    Id(String),
    Folder(PathBuf),
    Heading,
}
fn s(t: &str) -> SharedString {
    t.into()
}
fn cell(text: &str, tone: &str) -> TableCell {
    TableCell { text: text.into(), tone: tone.into(), ..Default::default() }
}

/// Open project's rows: text, hint, what it opens; and the row that is
/// chosen at first.
pub fn projects(root: &Path, apps: &[(String, String)], open: Option<&str>, recent: &[PathBuf]) -> (Vec<(String, String, Choice)>, Option<usize>) {
    let mut out: Vec<_> = apps.iter().map(|(id, name)| (format!("{name}   ({id})"), root.join(id).display().to_string(), Choice::Id(id.clone()))).collect();
    let mut at = apps.iter().position(|a| Some(a.0.as_str()) == open);
    let others: Vec<_> = recent.iter().filter(|p| !p.parent().is_some_and(|f| same_path(f, root))).collect();
    if !others.is_empty() {
        out.push(("Opened from other folders".into(), String::new(), Choice::Heading));
        out.extend(others.into_iter().map(|p| (format!("{}   -   {}", project_name(p), p.display()), p.display().to_string(), Choice::Folder(p.clone()))));
    }
    at = at.or_else(|| out.iter().position(|r| r.2 != Choice::Heading));
    (out, at)
}
const HOURS: [Option<f64>; 5] = [Some(1.0), Some(8.0), Some(24.0), Some(168.0), None];

impl Main {
    pub(crate) fn close_windows(&self) {
        self.close_history();
        if let Some(w) = self.more.popup.take() {
            let _ = w.hide();
        }
        if let Some(w) = self.more.live.take() {
            w.invoke_done();
        }
    }

    // ------------------------------------------------------------ history
    pub(crate) fn show_history(self: &Rc<Self>) {
        let open = self.more.history.borrow().as_ref().map(|w| w.clone_strong());
        if let Some(w) = open {
            self.fill_history(&w);
            return win::to_front(w.window());
        }
        let Ok(w) = HistoryWindow::new() else { return };
        vs_ui::follow_theme!(w, crate::ui::Theme);
        w.set_noun(if self.advanced() { "Job" } else { "Inspection" }.into());
        let me = Rc::downgrade(self);
        let on = move |f: &dyn Fn(&Rc<Main>, &HistoryWindow)| {
            let Some(m) = me.upgrade() else { return };
            let w = m.more.history.borrow().as_ref().map(|w| w.clone_strong());
            if let Some(w) = w {
                f(&m, &w);
            }
        };
        let f = on.clone();
        w.on_refresh(move || f(&|m, w| m.fill_history(w)));
        let f = on.clone();
        w.on_export(move || f(&|m, w| m.export_history(w)));
        let f = on.clone();
        w.on_gone(move || f(&|m, _| m.close_history()));
        w.window().on_close_requested(move || {
            on(&|m, _| m.close_history());
            CloseRequestResponse::KeepWindowShown
        });
        self.more.history.replace(Some(w.clone_strong()));
        self.fill_history(&w);
        win::show(&w, &self.c.settings().get("history_window").unwrap_or_default());
    }
    pub(crate) fn close_history(&self) {
        if let Some(w) = self.more.history.take() {
            self.c.settings().set("history_window", win::place(w.window()));
            let _ = w.hide();
            win::later(0, move || drop(w));          // it may be running one of its own callbacks
        }
    }
    fn fill_history(&self, w: &HistoryWindow) {
        w.set_reading(true);
        let (c, hours, period) = (self.c.clone(), HOURS[w.get_period().clamp(0, 4) as usize], w.get_period());
        let weak = w.as_weak();
        beside(move || c.history(hours), move |h| {
            // another period chosen meanwhile: its own answer follows
            if let Some(w) = weak.upgrade().filter(|w| w.get_period() == period) {
                let h = match h {
                    Ok(h) => h,
                    Err(why) => {
                        w.set_reading(false);
                        return dialogs::message(Some(w.window()), Kind::Warning, "Production History", &stopped(&why), || {});
                    }
                };
                let (jobs, failing) = history_rows(&h);
                let row = |cells: Vec<String>| TableRow { cells: model(cells.iter().map(|c| cell(c, ""))), ..Default::default() };
                w.set_jobs(model(jobs.into_iter().map(row)));
                w.set_failing(model(failing.into_iter().map(row)));
                w.set_reading(false);
            }
        });
    }
    fn export_history(self: &Rc<Self>, w: &HistoryWindow) {
        let (c, hours, weak) = (self.c.clone(), HOURS[w.get_period().clamp(0, 4) as usize], w.as_weak());
        (self.out.folder)(Some(w.window()), "Export history to folder", Path::new(""), self.chosen(move |_, folder| {
            beside(move || c.export_history(&folder, hours), move |got| {
                if let (Err(e), Some(w)) = (got.unwrap_or_else(|why| Err(stopped(&why))), weak.upgrade()) {
                    dialogs::message(Some(w.window()), Kind::Warning, "Export CSV", &e, || {});
                }
            });
        }));
    }

    // ------------------------------------------------------------ Open project
    pub(crate) fn choose_application(self: &Rc<Self>) {
        let Ok(w) = OpenWindow::new() else { return };
        vs_ui::follow_theme!(w, crate::ui::Theme);
        let v = self.c.view();
        let root = self.c.root();
        let (rows, at) = projects(&root, &self.c.applications(), v.app.as_deref(), &self.c.settings().recent());
        w.set_place(s(&format!("Projects in {}", root.display())));
        w.set_projects(model(rows.iter().map(|r| ListRow { text: s(&r.0), tip: s(&r.1), heading: r.2 == Choice::Heading, ..Default::default() })));
        w.set_current(at.map_or(-1, |i| i as i32));
        let (me, weak) = (Rc::downgrade(self), w.as_weak());
        let on = move |f: &dyn Fn(&Rc<Main>, &OpenWindow)| {
            if let (Some(m), Some(w)) = (me.upgrade(), weak.upgrade()) {
                f(&m, &w);
            }
        };
        let close = |m: &Rc<Main>, w: &OpenWindow| {
            m.more.open.take();
            win::close_modal(w);
        };
        let f = on.clone();
        w.on_cancel(move || f(&close));
        let f = on.clone();
        w.on_new(move || f(&|m, w| {
            close(m, w);
            m.new_application();
        }));
        let f = on.clone();
        w.on_open(move || f(&|m, w| {
            let chosen = usize::try_from(w.get_current()).ok().and_then(|i| rows.get(i)).map(|r| r.2.clone());
            match chosen {
                Some(Choice::Id(app)) => {
                    close(m, w);
                    m.open_application(&app);
                }
                Some(Choice::Folder(p)) => {
                    close(m, w);
                    m.open_folder(p);
                }
                _ => {}
            }
        }));
        let f = on.clone();
        w.on_browse(move || f(&|m, w| m.browse(w)));
        let m = Rc::downgrade(self);
        win::open_modal(Some(self.ui.window()), &w, move || {
            if let Some(m) = m.upgrade() {
                m.more.open.take();
            }
            true
        });
        self.more.open.replace(Some(w));
    }
    fn browse(self: &Rc<Self>, w: &OpenWindow) {
        let root = self.c.root();
        let title = "Choose a project folder (with job.json or project.json in it)";
        let weak = w.as_weak();
        (self.out.folder)(Some(w.window()), title, root.parent().unwrap_or(&root), self.chosen(move |m, folder| m.browsed(weak, folder)));
    }
    /// The folder chosen; `weak`: the Open project window, if it is still there.
    fn browsed(self: &Rc<Self>, weak: slint::Weak<OpenWindow>, folder: PathBuf) {
        let w = weak.upgrade();
        let owner = w.as_ref().map(|w| w.window()).or_else(|| self.owner());
        let me = self.clone();
        let open = move |p: PathBuf| {
            if let Some(w) = weak.upgrade() {
                me.more.open.take();
                win::close_modal(&w);
            }
            me.open_folder(p);
        };
        let inside = projects_in(&folder);
        match &inside[..] {
            [] => dialogs::message(owner, Kind::Info, "Open project", &format!(
                "{} is not a Vision Station project and has none in it.\n\nChoose the project's own folder - the one with job.json or project.json in it.",
                folder.display()), || {}),
            [one] => open(one.clone()),
            _ => {
                let names: Vec<String> = inside.iter().map(|p| format!("{}   ({})", project_name(p), p.file_name().unwrap_or_default().to_string_lossy())).collect();
                dialogs::choice(owner, "Open project", &format!("Projects in {}:", folder.display()), &names, 0, move |i| {
                    if let Some(p) = i.and_then(|i| inside.get(i)) {
                        open(p.clone());
                    }
                });
            }
        }
    }

    // ------------------------------------------------------------ the jobs popup
    /// `owner` None: this window.
    pub(crate) fn jobs_popup(self: &Rc<Self>, owner: Option<&Window>, at: (f32, f32), current: Option<&str>, pick: Popup) {
        if self.c.locked_out() {
            return;
        }
        self.close_popup();
        let Ok(w) = JobsWindow::new() else { return };
        vs_ui::follow_theme!(w, crate::ui::Theme);
        let p = Rc::new(JobsPopup { main: self.clone(), ui: w.clone_strong(), current: current.map(String::from), pick, editing: Default::default(), closed: Cell::new(false) });
        p.fill();
        let on = {
            let p = Rc::downgrade(&p);
            move |f: &dyn Fn(&Rc<JobsPopup>)| if let Some(p) = p.upgrade() {
                f(&p);
            }
        };
        // the window keeps the popup alive, and goes when it is closed
        let keep = p.clone();
        w.on_pick(move |pid| keep.picked(&pid));
        let f = on.clone();
        w.on_rename(move |pid| f(&|p| p.rename(&pid)));
        let f = on.clone();
        w.on_renamed(move || f(&|p| p.commit(true)));
        let f = on.clone();
        w.on_delete(move |pid| f(&|p| p.delete(&pid)));
        let f = on.clone();
        w.on_add(move || f(&|p| p.add()));
        let f = on.clone();
        w.on_escape(move || f(&|p| if p.editing.take().is_some() { p.fill() } else { p.close() }));
        w.on_left(move || on(&|p| {
            p.commit(false);
            p.close();
        }));
        win::below(owner.unwrap_or(self.ui.window()), w.window(), at);
        let _ = w.show();
        win::to_front(w.window());
        self.more.popup.replace(Some(w));
    }
    pub(crate) fn close_popup(&self) {
        if let Some(w) = self.more.popup.take() {
            let _ = w.hide();
            win::later(0, move || w.on_pick(|_| {}));    // it holds itself by this one
        }
    }

    // ------------------------------------------------------------ live test
    pub(crate) fn live_test(self: &Rc<Self>, pid: &str) {
        if self.more.live.borrow().is_some() {
            return;
        }
        let Some(test) = self.c.live_test(pid) else { return };
        let Ok(w) = LiveWindow::new() else { return };
        vs_ui::follow_theme!(w, crate::ui::Theme);
        w.set_heading(s(&format!("Live test - {}", self.c.job(pid).map_or(String::new(), |j| j.name))));
        let hub = vs_canvas::displays!(w, crate::ui);
        let display = hub.display(0, Options { records: true, toolbar: false, status: true });
        let test: Rc<RefCell<Option<LiveTest>>> = Rc::new(RefCell::new(Some(test)));
        let timer = Rc::new(slint::Timer::default());
        let show = {
            let (weak, test, seen) = (w.as_weak(), test.clone(), Cell::new((u64::MAX, String::new())).into_inner());
            let seen = RefCell::new(seen);
            move || {
                let (Some(w), Some(now)) = (weak.upgrade(), test.borrow().as_ref().map(LiveTest::state)) else { return };
                w.set_status(s(&now.status));
                w.set_head(s(&now.head));
                w.set_tone(now.tone.name().into());
                if seen.replace((now.frames, now.head.clone())) == (now.frames, now.head.clone()) {
                    return;
                }
                w.set_rows(model(now.rows.iter().map(|r| TableRow {
                    id: s(&r.check), tip: s(&r.message), selected: false,
                    cells: model([cell(&r.check, ""), cell(&r.result, if r.passed { "pass" } else { "fail" }), cell(&r.confidence, ""), cell(&r.lowest, "")]),
                })));
                if let Some(r) = &now.result {
                    display.edit(|d| {
                        d.set_records(vec![Record::new("LastRun.InputImage", r.input.clone(), r.tools().to_vec())], None);
                        d.canvas.fit();
                    });
                }
            }
        };
        show();
        timer.start(slint::TimerMode::Repeated, Duration::from_millis(100), show);
        let with = {
            let test = test.clone();
            move |f: &dyn Fn(&LiveTest)| if let Some(t) = test.borrow().as_ref() {
                f(t);
            }
        };
        let f = with.clone();
        w.on_reset(move || f(&LiveTest::reset));
        w.on_pause(move |on| with(&|t| t.pause(on)));
        let end = {
            let (me, hub) = (Rc::downgrade(self), hub.clone());
            move || {
                timer.stop();
                test.take();                         // the light goes out
                let _alive = &hub;
                if let Some(m) = me.upgrade() {
                    m.more.live.take();
                }
            }
        };
        let (weak, e) = (w.as_weak(), end.clone());
        w.on_done(move || {
            e();
            if let Some(w) = weak.upgrade() {
                win::close_modal(&w);
            }
        });
        win::open_modal(Some(self.ui.window()), &w, move || {
            end();
            true
        });
        self.more.live.replace(Some(w));
    }

    // ------------------------------------------------------------ help
    pub(crate) fn check_installation(self: &Rc<Self>) {
        let Ok(w) = ReportWindow::new() else { return };
        vs_ui::follow_theme!(w, crate::ui::Theme);
        let (me, weak) = (Rc::downgrade(self), w.as_weak());
        let end = move || {
            if let Some(m) = me.upgrade() {
                m.more.report.take();
            }
            true
        };
        let e = end.clone();
        w.on_done(move || {
            e();
            if let Some(w) = weak.upgrade() {
                win::close_modal(&w);
            }
        });
        win::open_modal(self.owner(), &w, end);
        let weak = w.as_weak();
        let no_basler = self.out.no_basler;
        beside(move || vs_package::preflight::look(no_basler()).report().0, move |text| {
            if let Some(w) = weak.upgrade() {
                w.set_report(s(&text.unwrap_or_else(|why| format!("The installation check could not finish: {why}"))));
            }
        });
        self.more.report.replace(Some(w));
    }
    pub(crate) fn show_shortcuts(self: &Rc<Self>) {
        let Ok(w) = KeysWindow::new() else { return };
        vs_ui::follow_theme!(w, crate::ui::Theme);
        w.set_rows(model(shortcut_rows().into_iter().map(|(k, t)| KeyRow { keys: s(&k), text: s(&t) })));
        let (me, weak) = (Rc::downgrade(self), w.as_weak());
        let end = move || {
            if let Some(m) = me.upgrade() {
                m.more.keys.take();
            }
            true
        };
        let e = end.clone();
        w.on_done(move || {
            e();
            if let Some(w) = weak.upgrade() {
                win::close_modal(&w);
            }
        });
        win::open_modal(self.owner(), &w, end);
        self.more.keys.replace(Some(w));
    }
    pub(crate) fn show_about(self: &Rc<Self>) {
        let Ok(w) = AboutWindow::new() else { return };
        vs_ui::follow_theme!(w, crate::ui::Theme);
        w.set_version(s(env!("CARGO_PKG_VERSION")));
        let (me, weak) = (Rc::downgrade(self), w.as_weak());
        let end = move || {
            if let Some(m) = me.upgrade() {
                m.more.about.take();
            }
            true
        };
        let e = end.clone();
        w.on_done(move || {
            e();
            if let Some(w) = weak.upgrade() {
                win::close_modal(&w);
            }
        });
        win::open_modal(self.owner(), &w, end);
        self.more.about.replace(Some(w));
    }
}
/// The shortcuts as (keys, what they do); a heading has no second part, and a
/// line that goes on is joined to the one before.
pub fn shortcut_rows() -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = vec![];
    for l in actions::SHORTCUTS.lines().filter(|l| !l.is_empty()) {
        match l.split_once('\t') {
            Some(("", more)) => if let Some(last) = out.last_mut() {
                last.1 += &format!(" {more}");
            },
            Some((k, t)) => out.push((k.into(), t.into())),
            None => out.push((l.into(), String::new())),
        }
    }
    out
}
/// History's two tables as text.
pub fn history_rows(h: &History) -> (Vec<Vec<String>>, Vec<Vec<String>>) {
    (h.jobs.iter().map(|j| vec![j.name.clone(), j.total.to_string(), j.passed.to_string(), j.yield_text.clone(), j.cycle.clone()]).collect(),
     h.failing.iter().map(|f| vec![f.0.clone(), f.1.clone(), f.2.to_string()]).collect())
}

struct JobsPopup {
    main: Rc<Main>,
    ui: JobsWindow,
    current: Option<String>,
    pick: Popup,
    editing: RefCell<Option<String>>,
    closed: Cell<bool>,
}
impl JobsPopup {
    fn fill(&self) {
        let v = self.main.c.view();
        let w = &self.ui;
        w.set_heading(s(&if v.app_name.is_empty() { "Jobs".into() } else { format!("Jobs in {}", v.app_name) }));
        w.set_can_rename(!v.operator_mode);
        w.set_can_delete(v.is_job_app && v.jobs.len() > 1 && !v.operator_mode);
        w.set_can_add(v.is_job_app && !v.operator_mode);
        let editing = self.editing.borrow();
        w.set_jobs(model(v.jobs.iter().map(|j| PopupJob {
            pid: s(&j.pid), name: s(&j.name), current: self.current.as_deref() == Some(&j.pid), editing: editing.as_deref() == Some(&j.pid),
        })));
        if editing.is_none() {
            w.invoke_focus_it();
        }
    }
    fn close(&self) {
        if !self.closed.replace(true) {
            self.main.close_popup();
        }
    }
    /// A name typed but not confirmed is kept, as a click elsewhere does in
    /// Explorer; Escape drops it. `fill`: the popup stays.
    fn commit(self: &Rc<Self>, fill: bool) {
        let Some(pid) = self.editing.take() else { return };
        let name = self.ui.get_name().trim().to_string();
        let old = self.main.c.job(&pid).map_or(String::new(), |j| j.name);
        if fill {
            self.fill();
        }
        if name.is_empty() || name == old {
            return;
        }
        let me = Rc::downgrade(self);
        self.main.ask(Said::nothing().text(Q::Name, &name), move |c, said| c.rename_job(&pid, said), move |m, _| {
            m.draw();
            if let Some(p) = me.upgrade().filter(|p| !p.closed.get()) {
                p.fill();
            }
        });
    }
    /// Runs `f` once the name being typed is saved.
    fn after(self: &Rc<Self>, f: impl Fn(&Rc<JobsPopup>) + 'static) {
        self.commit(false);
        let me = self.clone();
        fn wait(p: Rc<JobsPopup>, f: Rc<dyn Fn(&Rc<JobsPopup>)>) {
            if p.main.is_busy() {
                win::later(20, move || wait(p, f));
            } else {
                f(&p);
            }
        }
        wait(me, Rc::new(f));
    }
    fn picked(self: &Rc<Self>, pid: &str) {
        let pid = pid.to_string();
        self.after(move |p| {
            p.close();
            p.chosen(&pid);
        });
    }
    fn chosen(&self, pid: &str) {
        match &self.pick {
            Popup::Open => self.main.open_job(pid),
            Popup::Pick(f) => f(pid),
        }
    }
    fn rename(self: &Rc<Self>, pid: &str) {
        let pid = pid.to_string();
        self.after(move |p| {
            p.ui.set_name(s(&p.main.c.job(&pid).map_or(String::new(), |j| j.name)));
            p.editing.replace(Some(pid.clone()));
            p.fill();
        });
    }
    fn delete(self: &Rc<Self>, pid: &str) {
        let pid = pid.to_string();
        self.after(move |p| {
            p.close();
            p.main.remove_job(&pid);
        });
    }
    fn add(self: &Rc<Self>) {
        self.after(|p| {
            p.close();
            let me = p.clone();
            // in the main window a job added is not opened
            p.main.add_job(move |_, pid| if let Popup::Pick(f) = &me.pick {
                f(pid);
            });
        });
    }
}
