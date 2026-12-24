//! The job editor and the tool editor (JobEditor, ToolEditControl, their
//! dialogs; PropertySheet of classic_window.py), each a window of its own.
//! `Editors` answers the calls of `vs_shell::Windows` marked vs-win-editor.
use slint::{ComponentHandle, Window};
use std::cell::RefCell;
use std::rc::{Rc, Weak};
use vs_station::{Controller, Event, FirstPicture};

pub mod ai;
pub mod dialogs;
pub mod first;
pub mod guide;
mod job;
pub mod sheet;
mod show;
pub mod tool;
pub mod tree;

pub use job::JobEd;
pub use tool::ToolEd;

/// Slint's own.
#[allow(clippy::all)]
pub mod ui {
    slint::include_modules!();
}

/// Every editor that is open. A job or a tool opened again comes to the front.
/// Window thread only; made once, before the first window.
#[derive(Clone)]
pub struct Editors(Rc<All>);

pub(crate) struct All {
    pub c: Controller,
    jobs: RefCell<Vec<Rc<JobEd>>>,
    tools: RefCell<Vec<Rc<ToolEd>>>,
    /// the editor used last: the status bar's words go there
    front: RefCell<Option<(String, Option<String>)>>,
    posted: RefCell<Option<ui::PostedWindow>>,
}
thread_local! {
    static OPEN: RefCell<Weak<All>> = const { RefCell::new(Weak::new()) };
}

impl Editors {
    pub fn new(controller: &Controller) -> Editors {
        let all = Rc::new(All { c: controller.clone(), jobs: Default::default(), tools: Default::default(), front: Default::default(), posted: Default::default() });
        OPEN.with_borrow_mut(|o| *o = Rc::downgrade(&all));
        controller.listen(|e| {
            // whatever the main window alone shows does not wake this thread
            if !matches!(e, Event::Beep | Event::Message { .. } | Event::CodeRead { .. } | Event::AskFirewall | Event::Settings(_) | Event::Scanner(_)) {
                vs_ui::window::on_window_thread(move || if let Some(all) = OPEN.with_borrow(Weak::upgrade) {
                    all.hear(&e);
                });
            }
        });
        Editors(all)
    }
    /// Asks about a draft first; nothing opens when editing is locked.
    pub fn open_job(&self, pid: &str) {
        self.with_job(pid, |_| ());
    }
    /// The job editor with its Picture settings panel.
    pub fn picture_settings(&self, pid: &str) {
        self.with_job(pid, |e| e.picture_settings());
    }
    fn with_job(&self, pid: &str, then: impl FnOnce(&JobEd) + 'static) {
        if let Some(e) = self.0.job(pid) {
            self.0.used(pid, None);
            vs_ui::window::to_front(e.ui.window());
            return then(&e);
        }
        let (c, p, all) = (self.0.c.clone(), pid.to_string(), Rc::downgrade(&self.0));
        let pid = pid.to_string();
        with_main(|w| vs_shell::ask_through(w, move |said| c.open_editor(&p, said), move |yes| {
            let Some(all) = all.upgrade().filter(|_| yes) else { return };
            // it may have been opened while the question stood
            let e = all.job(&pid).or_else(|| JobEd::open(&all, &pid).inspect(|e| all.jobs.borrow_mut().push(e.clone())));
            if let Some(e) = e {
                all.used(&pid, None);
                then(&e);
            }
        }));
    }
    pub fn open_tool(&self, pid: &str, tid: &str) {
        if self.0.c.locked_out() {
            return;
        }
        match self.0.tool(pid, tid) {
            Some(e) => vs_ui::window::to_front(e.ui.window()),
            None => match ToolEd::open(&self.0, pid, tid) {
                Some(e) => self.0.tools.borrow_mut().push(e),
                None => return,
            },
        }
        self.0.used(pid, Some(tid));
    }
    pub fn show_posted_items(&self) {
        let _open = self.0.posted.replace(dialogs::posted(&self.0.c));
    }
    /// The first picture of a good part, from a file or the camera.
    pub fn first_picture(&self, owner: &Window, title: &str, done: Box<dyn FnOnce(Option<FirstPicture>)>) {
        first::first_picture(&self.0.c, Some(owner), title, done);
    }
    /// The job of the editor used last, while it is open.
    pub fn active_job(&self) -> Option<String> {
        self.0.front.borrow().as_ref().map(|f| f.0.clone())
    }
    /// Closes the editors of these jobs, or all. False: one is still open, as
    /// it asks about its picture settings or lets the camera go; it closes by
    /// itself unless the person presses Cancel.
    pub fn close(&self, pids: Option<&[String]>) -> bool {
        self.0.close(pids)
    }
    /// The same before the program ends (`Windows::ask_close_editors`).
    pub fn ask_close(&self, done: Box<dyn FnOnce(bool)>) {
        self.0.ask_close(done);
    }
    // for tests
    pub fn job_editor(&self, pid: &str) -> Option<Rc<JobEd>> {
        self.0.job(pid)
    }
    pub fn tool_editor(&self, pid: &str, tid: &str) -> Option<Rc<ToolEd>> {
        self.0.tool(pid, tid)
    }
    pub fn posted_window(&self) -> Option<ui::PostedWindow> {
        self.0.posted.borrow().as_ref().map(|w| w.clone_strong())
    }
}

impl All {
    pub fn job(&self, pid: &str) -> Option<Rc<JobEd>> {
        self.jobs.borrow().iter().find(|e| e.pid == pid).cloned()
    }
    pub fn tool(&self, pid: &str, tid: &str) -> Option<Rc<ToolEd>> {
        self.tools.borrow().iter().find(|e| e.pid == pid && e.tid == tid).cloned()
    }
    pub fn used(&self, pid: &str, tid: Option<&str>) {
        self.front.replace(Some((pid.into(), tid.map(str::to_string))));
    }
    /// The job's windows but this one show its recipe again.
    pub fn changed(&self, pid: &str) {
        if let Some(e) = self.job(pid) {
            e.look();
        }
        let tools = self.tools.borrow().clone(); // not borrowed meanwhile: one may close
        for e in tools.iter().filter(|e| e.pid == pid) {
            e.look();
        }
    }
    /// An editor closed: forgotten once its own callback has returned.
    pub fn forget(&self, pid: &str, tid: Option<&str>) {
        if self.front.borrow().as_ref().is_some_and(|f| f.0 == pid && f.1.as_deref() == tid) {
            // the job's other window is the one in use now
            let next = tid.and(self.job(pid)).map(|e| (e.pid.clone(), None));
            self.front.replace(next);
        }
        match tid {
            Some(t) => {
                let at = self.tools.borrow().iter().position(|e| e.pid == pid && e.tid == t);
                let gone = at.map(|i| self.tools.borrow_mut().remove(i));
                vs_ui::window::later(0, move || drop(gone));
            }
            None => {
                let at = self.jobs.borrow().iter().position(|e| e.pid == pid);
                let gone = at.map(|i| self.jobs.borrow_mut().remove(i));
                vs_ui::window::later(0, move || drop(gone));
            }
        }
    }
    fn close(&self, pids: Option<&[String]>) -> bool {
        let mine = |p: &String| pids.is_none_or(|all| all.contains(p));
        let (tools, jobs) = (self.tools.borrow().clone(), self.jobs.borrow().clone());
        for e in tools.iter().filter(|e| mine(&e.pid)) {
            e.close();
        }
        for e in jobs.iter().filter(|e| mine(&e.pid)) {
            e.ask_close(Box::new(|_| ()));
        }
        !self.jobs.borrow().iter().any(|e| mine(&e.pid))
    }
    /// Before the program ends: one editor after the other, each once the
    /// person has answered it. `done(false)`: one is kept open.
    fn ask_close(self: &Rc<Self>, done: Box<dyn FnOnce(bool)>) {
        self.tools.borrow().clone().iter().for_each(|e| e.close());
        let Some(e) = self.jobs.borrow().first().cloned() else { return done(true) };
        let me = self.clone();
        e.ask_close(Box::new(move |ok| if ok { me.ask_close(done) } else { done(false) }));
    }
    fn hear(&self, e: &Event) {
        let jobs = self.jobs.borrow().clone();
        let tools = self.tools.borrow().clone();
        match e {
            Event::Changed(v) => {
                jobs.iter().for_each(|e| e.follow(v));
                tools.iter().for_each(|e| e.follow(v));
            }
            Event::Status { text, ms } => {
                let Some((pid, tid)) = self.front.borrow().clone() else { return };
                match tid {
                    Some(t) => if let Some(e) = self.tool(&pid, &t) { e.message(text, *ms) },
                    None => if let Some(e) = self.job(&pid) { e.message(text, *ms) },
                }
            }
            Event::Result { pid, .. } | Event::Preview { pid, .. } | Event::JobChanged { pid } => self.changed(pid),
            Event::RunFinished => jobs.iter().for_each(|e| e.run_finished()),
            Event::CloseEditors { pids } => {
                self.close(pids.as_deref());
            }
            _ => {}
        }
    }
}

/// The main window, when there is one, to own a dialog.
pub(crate) fn with_main(f: impl FnOnce(Option<&Window>)) {
    let mut f = Some(f);
    vs_shell::windows().with_main(&mut |w| if let Some(f) = f.take() { f(Some(w)) });
    if let Some(f) = f {
        f(None);
    }
}
