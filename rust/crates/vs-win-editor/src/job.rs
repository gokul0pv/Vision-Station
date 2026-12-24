//! One job in its window (JobEditor of main_window.py): its checks as areas
//! on the picture and as a list, the settings of the chosen one, results.
use crate::sheet::Sheet;
use crate::show::{self, Entry, Fading, Shown};
use crate::tree::{self, Group, Line, SOURCE};
use crate::ui::*;
use crate::{ai, dialogs, guide, All};
use serde_json::{json, Value};
use slint::{CloseRequestResponse, ComponentHandle, Model, Timer, TimerMode, VecModel};
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::path::Path;
use std::rc::{Rc, Weak};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use vs_canvas::display::Record;
use vs_canvas::region::{Pen, Shape as Lines};
use vs_canvas::types::{Drawn, Event, Mode, Roi};
use vs_canvas::{Options, VisionDisplay};
use vs_core::py::{equal, Dict};
use vs_core::schema;
use vs_cv::Mat;
use vs_engine::py::rf;
use vs_station::recipe::{self, Shape, LAST_INPUT, NEXT_INPUT, NO_REGION, QUICK_CHECKS, TEACH};
use vs_station::view::View;
use vs_station::words::{display_name, find, label, text};
use vs_station::{Controller, JobNow};
use vs_ui::dialogs::{self as ask, Kind};
use vs_win_tools::{Host, SidePanel};

const LIVE: &str = "Live camera";
pub(crate) const PICTURES: &str = "Images (*.png *.jpg *.jpeg *.avif *.bmp *.tif *.tiff)";
const SPLIT: &str = "jobEditor/split2";
const SIDE: &str = "jobEditor/side";
const PLACE: &str = "jobEditor/place";

/// What is shown: the job, and its results without the checks deleted since.
pub(crate) struct Now {
    pub job: JobNow,
    pub last: Vec<Value>,
    teach: Vec<Value>,
    simple: bool,
}
impl Now {
    pub fn tools(&self) -> &[Value] {
        recipe::tools_of(&self.job.spec)
    }
    pub fn tool(&self, id: &str) -> Option<&Value> {
        find(self.tools(), id)
    }
    pub fn result(&self) -> Option<&Value> {
        self.job.last.as_ref().map(|r| &*r.json)
    }
}
/// Nothing an editor shows has changed.
pub(crate) fn same(a: &JobNow, b: &JobNow) -> bool {
    fn one<T: ?Sized>(a: &Option<Arc<T>>, b: &Option<Arc<T>>) -> bool {
        match (a, b) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (a, b) => a.is_none() && b.is_none(),
        }
    }
    (Arc::ptr_eq(&a.spec, &b.spec) || a.spec == b.spec) && one(&a.last, &b.last) && one(&a.preview, &b.preview) && a.dirty == b.dirty && a.name == b.name
        && a.source_text == b.source_text && recipe::same_picture(a.reference.as_ref(), b.reference.as_ref())
        && recipe::same_picture(a.current.as_ref(), b.current.as_ref())
}

/// What the teach picture's results were worked out for.
struct Wanted {
    spec: Arc<Dict>,
    reference: Mat,
    examples: Vec<(String, SystemTime)>,
}
/// An area drawn before its check was chosen.
struct Pending {
    area: Shape,
    /// on the canvas
    id: u64,
}
type Hook = Box<dyn FnOnce(Roi)>;

#[derive(Default)]
struct State {
    now: Option<Rc<Now>>,
    sheet: Sheet,
    lines: Vec<Line>,
    /// the lines in sight
    rows: Vec<usize>,
    open: HashSet<String>,
    /// the row chosen: a check, or one of its ends
    at: String,
    end: Option<(bool, String)>,
    /// the check shown last
    was: Option<Option<String>>,
    wanted: Option<Wanted>,
    /// when the job was changed last, as a run's time
    edited: f64,
    /// a check is being added: its area is drawn next
    armed: Option<String>,
    pending: Option<Pending>,
    group: Option<Group>,
    live: Option<Mat>,
    hook: Option<Hook>,
    /// the row whose menu is open
    menu: Option<Line>,
    simple: Option<bool>,
}

pub struct JobEd {
    me: Weak<JobEd>,
    all: Weak<All>,
    c: Controller,
    pub pid: String,
    pub ui: JobWindow,
    pub d: VisionDisplay,
    s: RefCell<State>,
    shown: Shown,
    rows: Rc<VecModel<CheckRow>>,
    /// the change came from the picture or the settings: what is selected there stays
    from_canvas: Cell<bool>,
    /// areas can be edited on the picture that shows
    editable: Cell<bool>,
    /// running continuously from here
    continuous: Cell<bool>,
    closed: Cell<bool>,
    preview: Timer,
    fading: Fading,
    panel: RefCell<Option<(Rc<dyn SidePanel>, Option<Rc<vs_win_tools::FindParts>>)>>,
    /// a dialog of its own, kept while it is open
    dialog: RefCell<Option<Box<dyn std::any::Any>>>,
}

fn now_s() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

impl JobEd {
    pub(crate) fn open(all: &Rc<All>, pid: &str) -> Option<Rc<JobEd>> {
        let ui = JobWindow::new().ok()?;
        vs_ui::follow_theme!(ui, crate::ui::Theme);
        let d = vs_canvas::displays!(ui, crate::ui).display(0, Options::default());
        let rows = Rc::new(VecModel::default());
        ui.set_checks(rows.clone().into());
        let shown = Shown::new(&ui.global::<SheetView>());
        let c = all.c.clone();
        let me = Rc::new_cyclic(|me| JobEd {
            me: me.clone(), all: Rc::downgrade(all), c, pid: pid.into(), ui, d, s: RefCell::new(State { at: SOURCE.into(), ..Default::default() }), shown, rows,
            from_canvas: Cell::default(), editable: Cell::new(true), continuous: Cell::default(), closed: Cell::default(), preview: Timer::default(),
            fading: Fading::default(), panel: RefCell::default(), dialog: RefCell::default(),
        });
        me.connect();
        let set = me.c.settings();
        if let Some(w) = show::split(set, SPLIT, 1) {
            me.ui.set_side_width(w);
        }
        if let Some(h) = show::split(set, SIDE, 0) {
            me.ui.set_list_height(h);
        }
        me.ui.set_guide(true);
        me.follow(&me.c.view());
        me.refresh(false);
        vs_ui::window::show(&me.ui, &set.get(PLACE).unwrap_or(Value::Null));
        Some(me)
    }

    fn connect(&self) {
        let ui = &self.ui;
        // each callback finds its editor, which may be gone
        macro_rules! on {
            ($on:ident, |$e:ident $(, $a:ident)*| $do:expr) => {{
                let me = self.me.clone();
                ui.$on(move |$($a),*| if let Some($e) = me.upgrade() { $e.used(); $do } else { Default::default() });
            }};
        }
        on!(on_command, |e, what| e.command(&what));
        on!(on_jobs_asked, |e, x, y| vs_shell::windows().jobs_popup(e.ui.window(), (x, y), Some(&e.pid), Box::new(|pid| vs_shell::windows().open_job(pid))));
        on!(on_add, |e, ty| e.begin_add(&ty));
        on!(on_drawn_chosen, |e, what| e.drawn_chosen(&what));
        on!(on_tree_menu_asked, |e, i| e.tree_menu(i));
        on!(on_tree_chosen, |e, what| e.tree_chosen(&what));
        on!(on_picked, |e, i| e.picked(i));
        on!(on_opened, |e, i| e.opened(i));
        on!(on_toggled, |e, i| e.toggled(i));
        on!(on_tree_key, |e, k| e.tree_key(&k));
        on!(on_linked, |e, a, b| e.linked(a, b));
        on!(on_filtered, |e, _t| e.put_rows());
        on!(on_sized, |e| e.keep_sizes());
        let me = self.me.clone();
        ui.on_target(move |from, y| me.upgrade().map_or(-1, |e| e.target(from, y)));
        show::listen(&ui.global::<SheetView>(), { let me = self.me.clone(); move |x| if let Some(e) = me.upgrade() {
            e.used();
            e.entered(x);
        } });
        let g = ui.global::<GroupView>();
        macro_rules! group {
            ($on:ident, |$e:ident, $ids:ident $(, $a:ident)*| $do:expr) => {{
                let me = self.me.clone();
                g.$on(move |$($a),*| if let Some($e) = me.upgrade() {
                    $e.used();
                    let $ids = $e.s.borrow().group.as_ref().map(|g| g.members.clone()).unwrap_or_default();
                    $do
                });
            }};
        }
        group!(on_threshold_set, |e, ids, v| {
            e.c.set_group_threshold(&e.pid, &ids, vs_ui::exact(v));
            e.refresh(true);
        });
        group!(on_teach, |e, ids| {
            e.c.teach_group_texts(&e.pid, &ids);
            e.refresh(true);
        });
        group!(on_turned, |e, ids, on| {
            e.c.set_group_enabled(&e.pid, &ids, on);
            e.refresh(true);
        });
        group!(on_select_all, |e, ids| {
            e.d.edit(|v| v.choose_record(TEACH));
            e.d.edit(|v| {
                let there: Vec<String> = ids.iter().filter(|i| v.canvas.region(i).is_some()).cloned().collect();
                v.canvas.select_ids(&there);
                v.canvas.zoom_to_selection();
            });
        });
        let menu: Vec<MenuRow> = guide::catalogue().into_iter().flat_map(|(name, cards)| {
            let head = MenuRow { id: (&name).into(), text: (&name).into(), submenu: true, ..Default::default() };
            std::iter::once(head).chain(cards.into_iter().map(move |c| MenuRow {
                id: (&c.ty).into(), text: (&c.name).into(), icon: format!("tool:{}", c.ty).into(), tip: (&c.why).into(), parent: (&name).into(), ..Default::default()
            })).collect::<Vec<_>>()
        }).collect();
        ui.set_tools(show::model(menu));

        let me = self.me.clone();
        self.d.on_event(move |e| if let Some(me) = me.upgrade() { me.drawn_on(e) });
        let (c, pid) = (self.c.clone(), self.pid.clone());
        self.d.quiet(|v| {
            v.enable_drawing(true);
            // beside a line being drawn: its length, in mm when the job has a scale
            v.canvas.line_text = Some(Box::new(move |a, b| {
                let (px, mm) = ((b.x - a.x).hypot(b.y - a.y), c.mm_per_px(&pid));
                Some(if mm != 0.0 { format!("{:.3} mm", px * mm) } else { format!("{px:.1} px") })
            }));
        });
        let me = self.me.clone();
        ui.window().on_close_requested(move || {
            if let Some(e) = me.upgrade() {
                e.ask_close(Box::new(|_| ()));
            }
            CloseRequestResponse::KeepWindowShown
        });
    }

    // ------------------------------------------------------------ what the program tells
    fn used(&self) {
        if let Some(all) = self.all.upgrade() {
            all.used(&self.pid, None);
        }
    }
    pub(crate) fn message(&self, words: &str, ms: u32) {
        self.ui.set_message(words.into());
        let ui = self.ui.as_weak();
        self.fading.say(ms, move || if let Some(ui) = ui.upgrade() { ui.set_message("".into()) });
    }
    /// In the order of what the station itself says.
    fn say(&self, words: &str, ms: u32) {
        self.c.status(words, ms);
    }
    /// What an editor takes from the program's state: what can be undone,
    /// what runs, the view that is chosen.
    pub(crate) fn follow(&self, v: &View) {
        if self.closed.get() {
            return;
        }
        let row = v.jobs.iter().find(|j| j.pid == self.pid);
        let of = |f: fn(&vs_station::view::JobRow) -> &Option<String>| row.and_then(|r| f(r).clone()).unwrap_or_default();
        self.ui.set_undo(of(|r| &r.undo).into());
        self.ui.set_redo(of(|r| &r.redo).into());
        self.ui.set_locked(v.operator_mode);
        self.ui.set_running(v.running);
        // `v` may be from before this editor started it
        if self.continuous.get() && !v.continuous && !self.c.view().continuous {
            self.continuous.set(false);
        }
        self.ui.set_continuous(self.continuous.get());
        if self.s.borrow().simple.is_some_and(|s| s == show::advanced(&self.c)) {
            self.refresh(false);
        } else {
            self.look();
        }
    }
    /// Shows the job again if anything of it changed.
    pub(crate) fn look(&self) {
        if self.closed.get() {
            return;
        }
        match self.c.job(&self.pid) {
            Some(job) if self.s.borrow().now.as_ref().is_some_and(|n| same(&n.job, &job)) => self.schedule(&job),
            _ => self.refresh(false),
        }
    }
    pub(crate) fn run_finished(&self) {
        let panel = self.panel.borrow().as_ref().map(|p| p.0.clone());
        if let Some(p) = panel {
            p.run_finished();
        }
    }

    // ------------------------------------------------------------ showing
    pub(crate) fn now(&self) -> Option<Rc<Now>> {
        self.s.borrow().now.clone()
    }
    /// Everything read from the job again (refresh).
    pub(crate) fn refresh(&self, from_canvas: bool) {
        if self.closed.get() {
            return;
        }
        let Some(job) = self.c.job(&self.pid) else { return self.shut() };
        self.from_canvas.set(from_canvas);
        self.schedule(&job);
        let simple = !show::advanced(&self.c);
        let kept = |r: &Option<Arc<vs_station::RunResult>>| r.as_ref().map(|r| tree::still_there(r, recipe::tools_of(&job.spec)));
        let (last, teach) = (kept(&job.last), kept(&job.preview));
        let ran_at = job.last.as_ref().and_then(|r| r.json["timestamp"].as_f64()).unwrap_or(0.0);
        let listed = tree::listed(last.as_deref(), teach.as_deref(), self.s.borrow().edited, ran_at);
        let tools = recipe::tools_of(&job.spec);
        let lines = tree::lines(tools, &job.source_text, listed, simple);
        self.ui.set_job(format!("{}{}", job.name, if job.dirty { " *" } else { "" }).into());
        self.ui.set_can_filter(tools.len() >= 6);
        if simple {
            let g = guide::guide(tools, job.last.is_some(), job.dirty);
            self.ui.set_guide_title((&g.title).into());
            self.ui.set_guide_steps(show::model(g.steps.iter().map(|s| GuideStep { text: (&s.text).into(), state: s.state.into() }).collect()));
            self.ui.set_guide_hint(g.hint.into());
            self.ui.set_guide_action(g.action.map_or("", |a| a.1).into());
        }
        let (tone, said, tip) = match &job.last {
            Some(r) => tree::status(r.text("verdict"), r.total_ms(), last.as_deref().unwrap_or(&[]), tools, simple),
            None => (vs_station::Tone::Idle, tree::not_run(simple).into(), String::new()),
        };
        self.ui.set_dot(show::dot(tone));
        self.ui.set_status(said.into());
        self.ui.set_status_tip(tip.into());
        {
            let s = &mut *self.s.borrow_mut();
            if s.simple != Some(simple) {
                s.simple = Some(simple);
                s.sheet.set_simple(simple);
                self.ui.set_simple(simple);
                if simple {
                    self.ui.set_list_height(self.ui.get_list_height().max(440.0));
                }
            }
            if s.at != SOURCE && find(tools, &s.at).is_none() {
                (s.at, s.end) = (SOURCE.into(), None);
            }
            s.lines = lines;
            s.now = Some(Rc::new(Now { last: last.unwrap_or_default(), teach: teach.unwrap_or_default(), simple, job }));
        }
        self.put_rows();
        self.show_selected();
        self.from_canvas.set(false);
    }
    /// The checks run on the teach picture a moment after the last change.
    fn schedule(&self, job: &JobNow) {
        let Some(reference) = &job.reference else { return };
        let examples = recipe::examples_signature(&job.folder);
        let s = &mut *self.s.borrow_mut();
        if s.wanted.as_ref().is_some_and(|w| (Arc::ptr_eq(&w.spec, &job.spec) || recipe::same(&w.spec, &job.spec)) && w.examples == examples
            && recipe::same_picture(Some(&w.reference), Some(reference))) {
            return;
        }
        if s.wanted.is_some() {
            s.edited = now_s(); // a real edit, not the editor opening
        }
        s.wanted = Some(Wanted { spec: job.spec.clone(), reference: reference.clone(), examples });
        let (c, pid) = (self.c.clone(), self.pid.clone());
        self.preview.start(TimerMode::SingleShot, Duration::from_millis(180), move || {
            c.preview(&pid);
        });
    }
    /// The list, as far as it is open and passes the filter.
    fn put_rows(&self) {
        let typed = if self.ui.get_can_filter() { self.ui.get_filter() } else { Default::default() };
        let s = &mut *self.s.borrow_mut();
        s.rows.clear();
        let (mut rows, mut top, mut hidden) = (vec![], 0.0, false);
        for (i, l) in s.lines.iter().enumerate() {
            let head = l.terminal.is_none();
            if head {
                hidden = l.id != SOURCE && !tree::matches(l, &typed);
            }
            let open = s.open.contains(&l.id);
            if hidden || !head && !open {
                continue;
            }
            let parent = head && s.lines.get(i + 1).is_some_and(|n| n.terminal.is_some());
            rows.push(show::check_row(l, top, parent, open));
            top += show::tall(l);
            s.rows.push(i);
        }
        let end = |l: &Line| l.terminal.as_ref().map(|t| (t.output, t.name.clone()));
        let at = s.rows.iter().position(|&i| s.lines[i].id == s.at && end(&s.lines[i]) == s.end)
            .or_else(|| s.rows.iter().position(|&i| s.lines[i].id == s.at && s.lines[i].terminal.is_none()));
        self.ui.set_checks_height(top);
        if self.rows.row_count() == rows.len() {
            for (i, r) in rows.into_iter().enumerate() {
                if self.rows.row_data(i).as_ref() != Some(&r) {
                    self.rows.set_row_data(i, r);
                }
            }
        } else {
            self.rows.set_vec(rows);
        }
        self.ui.set_current(at.map_or(-1, |i| i as i32));
    }
    pub fn selected(&self) -> Option<String> {
        let s = self.s.borrow();
        (s.at != SOURCE).then(|| s.at.clone())
    }
    /// The display's pictures, its areas and the settings of the check chosen.
    fn show_selected(&self) {
        let Some(now) = self.now() else { return };
        let tid = self.selected();
        let (switched, live) = {
            let s = &mut *self.s.borrow_mut();
            let switched = s.was.as_ref() != Some(&tid);
            s.was = Some(tid.clone());
            (switched, s.live.clone())
        };
        // a check chosen in the list is shown on the teach picture, where it
        // is drawn and taught; else the picture the person chose stays
        let prefer = match &tid {
            _ if !switched || self.from_canvas.get() => None,
            Some(_) => Some(TEACH),
            None => now.job.last.is_some().then_some(LAST_INPUT),
        };
        let mut records = tree::records(&now.job, tid.as_deref(), None, &now.last, &now.teach);
        if let Some(m) = live {
            records.push(Record::new(LIVE, Some(m), vec![]));
        }
        self.d.edit(|v| {
            v.set_records(records, prefer);
            v.set_spaces(&show::spaces(now.result()));
        });
        self.put_regions();
        self.put_sheet();
    }
    /// Every check's area on the pictures it belongs on, to be edited there.
    fn put_regions(&self) {
        let Some(now) = self.now() else { return };
        let (tid, armed) = (self.selected(), self.s.borrow().armed.is_some());
        let full = self.d.edit(|v| {
            let rec = v.current_record().to_string();
            let img = v.record(&rec).and_then(|r| r.image.clone());
            let full = tree::areas_fit(&rec, img.as_ref(), &now.job, None);
            let here = if rec == TEACH { &now.teach } else { &now.last };
            v.canvas.sync_regions(&if full { tree::on_picture(now.tools()) } else { vec![] }, Some(&json!({ "tools": here })));
            if !armed { // else the note says what to draw
                let note = tree::found_note(&rec, full, false).filter(|_| img.is_some());
                v.set_note(note.unwrap_or(""), note.map(|_| tree::SHOW_TEACH));
            }
            v.canvas.set_regions_free(true);
            if !self.from_canvas.get() {
                let ids: Vec<String> = tid.iter().filter(|t| v.canvas.region(t).is_some()).cloned().collect();
                v.canvas.select(&ids, true);
            }
            v.sync_transform();
            full
        });
        self.editable.set(full);
    }
    /// The settings of the check chosen; loaded again only for another check,
    /// or when it was changed elsewhere, so that typing is not interrupted.
    fn put_sheet(&self) {
        let Some(now) = self.now() else { return };
        let tid = self.selected();
        let tool = tid.as_deref().and_then(|t| now.tool(t));
        let teach = self.d.edit(|v| v.current_record() == TEACH);
        {
            let s = &mut *self.s.borrow_mut();
            match tool {
                None => {
                    s.sheet.load(None, 0);
                    s.sheet.show_result(None);
                }
                Some(t) => {
                    s.sheet.set_recipe(now.tools());
                    if !s.sheet.shows(t) {
                        s.sheet.set_captures(tree::readable(now.tools(), text(t, "id")));
                        s.sheet.load(Some(t), 0);
                    }
                    let here = if teach && now.job.preview.is_some() { &now.teach } else { &now.last };
                    s.sheet.show_result(tree::result_of(here, text(t, "id")));
                }
            }
        }
        self.ui.set_has_tool(tool.is_some());
        self.draw_sheet();
        self.put_group();
    }
    fn draw_sheet(&self) {
        let s = self.s.borrow();
        self.shown.put(&self.ui.global::<SheetView>(), &s.sheet, tree::none_chosen(s.simple == Some(true)));
    }
    fn put_group(&self) {
        let Some(now) = self.now() else { return };
        let ids = self.d.edit(|v| v.canvas.selected_ids());
        let g = tree::group(now.tools(), &ids, self.selected().as_deref(), &now.last);
        show::group(&self.ui.global::<GroupView>(), g.as_ref());
        self.s.borrow_mut().group = g;
    }

    // ------------------------------------------------------------ the list
    fn line(&self, row: i32) -> Option<Line> {
        let s = self.s.borrow();
        s.rows.get(usize::try_from(row).ok()?).map(|&i| s.lines[i].clone())
    }
    fn picked(&self, row: i32) {
        let Some(l) = self.line(row) else { return };
        {
            let s = &mut *self.s.borrow_mut();
            s.end = l.terminal.map(|t| (t.output, t.name));
            s.at = l.id;
        }
        self.show_selected();
    }
    /// As if it were clicked in the list. False: no such check.
    pub fn select_tool(&self, tid: &str) -> bool {
        if self.now().is_none_or(|n| n.tool(tid).is_none()) {
            return false;
        }
        if self.selected().as_deref() != Some(tid) {
            {
                let s = &mut *self.s.borrow_mut();
                (s.at, s.end) = (tid.into(), None);
            }
            self.put_rows();
            self.show_selected();
        }
        self.ui.invoke_reveal(self.ui.get_current());
        true
    }
    fn opened(&self, row: i32) {
        match self.line(row) {
            Some(l) if l.id == SOURCE => self.image_source(),
            Some(l) => vs_shell::windows().open_tool(&self.pid, &l.id),
            None => {}
        }
    }
    fn toggled(&self, row: i32) {
        let Some(l) = self.line(row) else { return };
        {
            let s = &mut *self.s.borrow_mut();
            if !s.open.remove(&l.id) {
                s.open.insert(l.id);
            }
        }
        self.put_rows();
    }
    fn tree_key(&self, k: &str) -> bool {
        use slint::platform::Key;
        let is = |key: Key| k == slint::SharedString::from(key).as_str();
        let what = if is(Key::Delete) { "delete" } else if is(Key::F2) { "rename" } else if is(Key::Return) { "open" } else { return false };
        if self.selected().is_some() && !self.c.locked_out() {
            self.tree_chosen(what);
        }
        true
    }
    fn target(&self, from: i32, y: f32) -> i32 {
        let at = self.rows.iter().position(|r| y >= r.top && y < r.top + r.tall).map_or(-1, |i| i as i32);
        let ends = |row| self.line(row).and_then(|l| l.terminal);
        match (ends(from), ends(at)) {
            (Some(a), Some(b)) if a.output && !b.output && self.c.can_link(&self.pid, (&b.tool, &b.name), (&a.tool, &a.name)) => at,
            _ => -1,
        }
    }
    fn linked(&self, from: i32, to: i32) {
        if let (Some(a), Some(b)) = (self.line(from).and_then(|l| l.terminal), self.line(to).and_then(|l| l.terminal)) {
            self.c.link(&self.pid, (&b.tool, &b.name), (&a.tool, &a.name));
            self.refresh(false);
        }
    }
    fn tree_menu(&self, at: i32) {
        let row = |id: &str, words: &str| MenuRow { id: id.into(), text: words.into(), ..Default::default() };
        let bar = || MenuRow { separator: true, ..Default::default() };
        let line = self.line(at);
        let end = line.as_ref().and_then(|l| l.terminal.clone()).filter(|t| !t.output);
        self.s.borrow_mut().menu = line;
        let simple = self.s.borrow().simple == Some(true);
        let rows = match (end, self.selected()) {
            (Some(t), _) => {
                let Some(now) = self.now() else { return };
                let from = vs_core::terminals::compatible_sources(now.tools(), &t.tool, &t.name, Some(&tree::by_id(now.job.last.as_deref())));
                let mut v = vec![MenuRow { submenu: true, disabled: from.is_empty(), ..row("link", "Link to") }];
                v.extend(from.iter().map(|(id, out)| MenuRow { parent: "link".into(), ..row(&format!("link\t{id}\t{out}"), &format!("{id}.{out}")) }));
                v.push(row("unlink", "Unlink"));
                v
            }
            (None, Some(_)) => {
                let mut v = if simple { vec![] } else { vec![row("terminals", "Add Terminals...")] };
                v.extend([
                    row("open", if simple { "All settings, training and graphics..." } else { "Open" }), row("rename", "Rename..."), row("toggle", "Enable / disable"),
                    bar(), row("up", "Move up"), row("down", "Move down"), bar(), row("delete", "Delete"),
                ]);
                v
            }
            _ => vec![row("source", "Image Source...")],
        };
        self.ui.set_tree_menu(show::model(rows));
    }
    fn tree_chosen(&self, what: &str) {
        if let Some((id, out)) = what.strip_prefix("link\t").and_then(|w| w.split_once('\t')) {
            if let Some(t) = self.menu_end() {
                self.c.link(&self.pid, (&t.tool, &t.name), (id, out));
                self.refresh(false);
            }
            return;
        }
        let Some(tid) = self.selected() else {
            if what == "source" {
                self.image_source();
            }
            return;
        };
        let (c, pid) = (&self.c, &*self.pid);
        match what {
            "unlink" => if let Some(t) = self.menu_end() { c.unlink(pid, &t.tool, &t.name) },
            "terminals" => return self.keep(dialogs::terminals(c, pid, &tid, self.ui.window())),
            "open" => return vs_shell::windows().open_tool(pid, &tid),
            "rename" => return self.rename(tid),
            "toggle" => c.toggle_tool(pid, &tid),
            "up" => c.move_tool(pid, &tid, -1),
            "down" => c.move_tool(pid, &tid, 1),
            "delete" => {
                c.delete_tools(pid, &[tid]);
            }
            _ => return,
        }
        self.refresh(false);
    }
    fn menu_end(&self) -> Option<tree::Terminal> {
        self.s.borrow().menu.as_ref()?.terminal.clone()
    }
    fn rename(&self, tid: String) {
        let me = self.me.clone();
        ask::text(Some(self.ui.window()), "Rename tool", "New name:", &tid.clone(), move |name| {
            let (Some(e), Some(name)) = (me.upgrade(), name) else { return };
            if e.c.rename_tool(&e.pid, &tid, &name).is_some() {
                if let Some(t) = e.all.upgrade().and_then(|a| a.tool(&e.pid, &tid)) {
                    t.close();
                }
                e.refresh(false);
            }
        });
    }
    fn keep(&self, dialog: Option<Box<dyn std::any::Any>>) {
        let _old = self.dialog.replace(dialog);
    }

    // ------------------------------------------------------------ settings
    fn entered(&self, e: Entry) {
        let new = {
            let s = &mut *self.s.borrow_mut();
            show::enter(&mut s.sheet, e).then(|| (s.sheet.id().to_string(), s.sheet.params()))
        };
        self.draw_sheet();
        if let Some((id, params)) = new {
            self.c.set_params(&self.pid, &id, params);
            self.refresh(true);
        }
    }

    // ------------------------------------------------------------ the picture
    fn drawn_on(&self, e: &Event) {
        let panel = self.panel.borrow().as_ref().map(|p| p.0.clone());
        if panel.is_some_and(|p| p.on_canvas(e)) {
            return;
        }
        if !matches!(e, Event::PixelInfo(_) | Event::ZoomChanged(_)) {
            self.used();
        }
        match e {
            Event::RecordChanged(_) => self.put_regions(),
            Event::SelectionChanged(ids) => {
                if let [id] = &ids[..] {
                    if self.selected().as_ref() != Some(id) {
                        self.from_canvas.set(true);
                        self.select_tool(id);
                        self.from_canvas.set(false);
                        return;
                    }
                }
                self.put_group();
            }
            Event::LiveGeometry(id, roi) => {
                {
                    let s = &mut *self.s.borrow_mut();
                    if s.sheet.id() != id {
                        return;
                    }
                    s.sheet.follow_roi(*roi);
                }
                self.draw_sheet();
            }
            Event::AngleChanged(id, deg) => {
                {
                    let s = &mut *self.s.borrow_mut();
                    if s.sheet.id() == id {
                        s.sheet.follow_angle(rf(*deg, 3));
                    }
                }
                self.draw_sheet();
                // while the grip is dragged the settings only follow
                if !self.d.edit(|v| v.canvas.turning()) {
                    self.areas_moved(id);
                }
            }
            Event::GeometryCommitted(id, _) | Event::PolygonCommitted(id, _) => self.areas_moved(id),
            Event::LockChanged(id, on) => {
                self.c.lock_region(&self.pid, id, *on);
                self.refresh(true);
            }
            Event::DuplicateRequested(ids) => {
                let new = self.c.duplicate_tools(&self.pid, ids);
                if !new.is_empty() {
                    self.refresh(false);
                    self.d.edit(|v| v.canvas.select_ids(&new));
                    if let [one] = &new[..] {
                        self.select_tool(one);
                    }
                }
            }
            Event::DeleteRequested(ids) => {
                self.c.delete_tools(&self.pid, ids);
                self.refresh(false);
            }
            Event::DeleteNothing => self.remove_pending(),
            Event::ShapeDrawn(shape) => self.shape_drawn(shape),
            Event::Escaped => self.cancel_add(),
            // the pointer or the hand taken up while adding: not added
            Event::ModeSet(m) => if !m.is_draw() { self.cancel_add() },
            // drawing on a picture the checks are not drawn on brings the teach picture first
            Event::BeforeDraw => if !self.editable.get() {
                self.d.edit(|v| v.choose_record(TEACH));
                self.say("Drawing on the Teach picture - checks are taught from the picture they are drawn on", 6000);
            },
            Event::NoteAction => {
                if self.s.borrow().armed.is_none() {
                    self.d.edit(|v| v.choose_record(TEACH));
                } else {
                    self.cancel_add();
                }
            }
            Event::ExtraChanged(id, roi, angle) => if let Some(p) = self.s.borrow_mut().pending.as_mut().filter(|p| p.id == *id) {
                match &mut p.area {
                    Shape::Rect { roi: r, angle: a } | Shape::Ellipse { roi: r, angle: a } => (*r, *a) = (roi.map(|v| v as f64), *angle),
                    Shape::Polygon(_) => {}
                }
            },
            _ => {}
        }
    }
    /// Every area that lies elsewhere than in the recipe, the one named
    /// first: together one step to undo.
    fn areas_moved(&self, first: &str) {
        let Some(now) = self.now() else { return };
        let mut moved = self.d.edit(|v| moved_areas(&v.canvas, |id| now.tool(id)));
        if moved.is_empty() {
            return;
        }
        moved.sort_by_key(|m| m.0 != first);
        self.c.set_regions(&self.pid, &moved);
        self.refresh(true);
    }

    // ------------------------------------------------------------ adding by drawing
    /// A check from the menu or the picker: its area is drawn next, where it
    /// belongs. One without an area is added at once, and one whose area was
    /// drawn first.
    pub fn begin_add(&self, ty: &str) {
        if self.c.locked_out() {
            return;
        }
        let Some(now) = self.now() else { return };
        if NO_REGION.contains(&ty) || self.s.borrow().pending.is_some() || now.job.reference.is_none() {
            return self.add_tool(ty);
        }
        self.d.edit(|v| v.choose_record(TEACH));
        self.s.borrow_mut().armed = Some(ty.into());
        let line = ty == "measure_length";
        let name = label(ty);
        self.d.edit(|v| {
            v.choose_tool(if line { Mode::DrawLine } else { Mode::DrawRect });
            if line {
                v.set_note("Drag a line across what to measure - from just outside one edge to just outside the other; its ends snap to the edges. Shift keeps it level. Esc cancels.", Some("Cancel"));
            } else {
                v.light_tool(Mode::DrawRect);
                v.set_note(&format!("Drag on the picture where the {name} check goes - E for an ellipse or circle, P for a polygon. Esc cancels."), Some("Cancel"));
            }
        });
        self.say(&if line { "Draw the line of the new length check".into() } else { format!("Draw the area of the new {name} check") }, 8000);
        self.ui.invoke_focus_picture();
    }
    fn cancel_add(&self) {
        if self.s.borrow_mut().armed.take().is_none() {
            return;
        }
        self.d.edit(|v| {
            v.set_note("", None);
            v.choose_tool(Mode::Select);
            v.light_tool(Mode::Select);
        });
        self.say("Not added", 3000);
    }
    fn add_tool(&self, ty: &str) {
        let area = self.take_pending();
        let Some(new) = self.c.add_tool(&self.pid, ty, area.as_ref()) else { return };
        self.refresh(false);
        self.select_tool(&new.id);
    }
    fn shape_drawn(&self, shape: &Drawn) {
        let hook = self.s.borrow_mut().hook.take();
        if let Some(then) = hook {
            if let Some(roi) = bounds(shape) {
                then(roi);
            }
            return;
        }
        let armed = self.s.borrow_mut().armed.take();
        if let Drawn::Line(a, b) = shape {
            let img = self.d.edit(|v| {
                v.set_note("", None);
                if v.canvas.mode() == Mode::DrawLine {
                    v.after_draw(); // one line: back to the pointer
                }
                v.canvas.image().cloned()
            });
            if armed.as_deref() != Some("measure_length") {
                return; // a line nobody waits for any more
            }
            let Ok(s) = vs_engine::scale::measure_line(img.as_ref(), [a.x, a.y], [b.x, b.y], true, "any", 4.0) else { return };
            if let Some(new) = self.c.add_length_check(&self.pid, s.a, s.b, 0.05, None) {
                self.refresh(false);
                self.select_tool(&new.id);
            }
            return;
        }
        self.keep_pending(shape);
        if let Some(ty) = armed {
            // the check chosen first: its area is what was just drawn
            self.d.edit(|v| v.set_note("", None));
            return self.add_tool(&ty);
        }
        self.say("Area kept - choose the check for it, or add one and it goes exactly here", 8000);
        self.offer_checks(shape);
    }
    /// The checks for an area just drawn, in a menu beside it.
    fn offer_checks(&self, shape: &Drawn) {
        let row = |id: &str, words: &str, icon: &str| MenuRow { id: id.into(), text: words.into(), icon: icon.into(), ..Default::default() };
        let bar = || MenuRow { separator: true, ..Default::default() };
        let mut v = vec![MenuRow { disabled: true, ..row("", "Add a check on this area", "") }];
        v.extend(QUICK_CHECKS.iter().map(|ty| MenuRow {
            tip: schema::tables()["labels"][*ty][1].as_str().unwrap_or("").into(), ..row(ty, &label(ty), &format!("tool:{ty}"))
        }));
        v.extend([row("+more", "More checks...", "add"), bar(), row("+remove", "Remove this area", "delete")]);
        let tid = self.selected().filter(|t| self.now().and_then(|n| Some(!matches!(text(n.tool(t)?, "type"), "distance" | "image_process"))) == Some(true));
        if let Some(t) = tid {
            v.extend([bar(), row("+move", &format!("Move {} here", self.name_of(&t)), "")]);
        }
        self.ui.set_drawn(show::model(v));
        let Some([x, y, w, h]) = bounds(shape) else { return };
        let at = self.d.edit(|v| {
            let (l, t, ..) = v.canvas.viewport();
            let q = v.canvas.from_picture(vs_canvas::p((x + w) as f64, (y + h) as f64));
            (l as f32 + q.x as f32, t as f32 + q.y as f32)
        });
        self.ui.invoke_show_drawn(at.0, at.1);
    }
    fn drawn_chosen(&self, what: &str) {
        match what {
            "" => {} // its heading
            "+more" => self.pick_check(),
            "+remove" => self.remove_pending(),
            "+move" => {
                let (area, tid) = (self.take_pending(), self.selected());
                if let (Some(a), Some(t)) = (area, tid) {
                    self.c.region_here(&self.pid, &t, &a);
                    self.refresh(false);
                    self.select_tool(&t);
                }
            }
            ty => self.add_tool(ty),
        }
    }
    fn name_of(&self, tid: &str) -> String {
        let now = self.now();
        now.as_ref().filter(|n| n.simple).and_then(|n| n.tool(tid)).map_or(tid.into(), display_name)
    }
    /// Shown dashed until a check takes it: dragged, resized and turned meanwhile.
    fn keep_pending(&self, shape: &Drawn) {
        self.drop_pending();
        let pen = Pen::dashed(vs_canvas::paint::SEL, 2.0);
        const TIP: &str = "This area becomes the region of the next check you add - drag it to move it, drag a grip to resize it, drag just outside a corner to turn it";
        let (area, id) = match shape {
            Drawn::Polygon(pts) => (Shape::Polygon(pts.iter().map(|p| [p.x, p.y]).collect()), self.d.edit(|v| v.canvas.add_shape(Lines::Polygon(pts.clone()), pen, 40.0))),
            Drawn::Rect(roi) | Drawn::Ellipse(roi) => {
                let ellipse = matches!(shape, Drawn::Ellipse(_));
                let b = vs_canvas::region::ExtraBox { ellipse, handles: true, fill: Some((vs_canvas::paint::SEL, 26)), tooltip: TIP.into(), z: 40.0, ..vs_canvas::region::ExtraBox::new(*roi, pen) };
                let (r, angle) = (roi.map(|v| v as f64), 0.0);
                (if ellipse { Shape::Ellipse { roi: r, angle } } else { Shape::Rect { roi: r, angle } }, self.d.edit(|v| v.canvas.add_box(b)))
            }
            Drawn::Line(..) => return,
        };
        self.s.borrow_mut().pending = Some(Pending { area, id });
    }
    fn take_pending(&self) -> Option<Shape> {
        let p = self.s.borrow_mut().pending.take()?;
        self.d.edit(|v| v.canvas.remove_extra(p.id));
        Some(p.area)
    }
    fn drop_pending(&self) -> bool {
        self.take_pending().is_some()
    }
    fn remove_pending(&self) {
        if self.drop_pending() {
            self.say("Area removed", 4000);
        }
    }
    /// The check picker, then the check it chose.
    fn pick_check(&self) {
        if self.c.locked_out() {
            return;
        }
        let me = self.me.clone();
        let simple = self.s.borrow().simple == Some(true);
        self.keep(dialogs::pick_check(Some(self.ui.window()), !simple, move |ty| if let Some(e) = me.upgrade() {
            e.begin_add(ty);
            e.ui.invoke_focus_picture();
        }));
    }

    // ------------------------------------------------------------ commands
    fn command(&self, what: &str) {
        let (c, pid) = (&self.c, &*self.pid);
        match what {
            "run" => c.run_job(pid),
            "continuous" => {
                let on = !self.continuous.get();
                self.continuous.set(on);
                self.ui.set_continuous(on);
                if on { c.start_continuous(Some(pid)) } else { c.stop() }
            }
            "save" => {
                c.save_job(pid);
                self.look();
            }
            "undo" => {
                c.undo(pid);
                self.look();
            }
            "redo" => {
                c.redo(pid);
                self.look();
            }
            "reset" => {
                c.reset_job(pid);
                self.refresh(false);
            }
            "source" => self.image_source(),
            "reference-shown" => self.reference_shown(),
            "reference-file" => self.reference_file(),
            "picture" => self.picture_settings(),
            "find-parts" => self.find_parts(vs_win_tools::Kind::Parts),
            "find-text" => self.find_parts(vs_win_tools::Kind::Text),
            "add" => self.pick_check(),
            "open-tool" => if let Some(t) = self.selected() { vs_shell::windows().open_tool(pid, &t) },
            "guide" => {
                let act = self.now().and_then(|n| guide::guide(n.tools(), n.job.last.is_some(), n.job.dirty).action);
                self.command(act.map_or("", |a| a.0));
            }
            _ => {}
        }
    }
    fn image_source(&self) {
        if self.c.locked_out() {
            return;
        }
        self.keep(dialogs::image_source(&self.c, &self.pid, self.ui.window()));
    }
    /// The picture on screen, the last inspection's or the next, else the one
    /// taken last.
    fn reference_shown(&self) {
        let (rec, shown) = self.d.edit(|v| {
            let rec = v.current_record().to_string();
            let img = v.record(&rec).and_then(|r| r.image.clone()).filter(|_| matches!(&*rec, LAST_INPUT | NEXT_INPUT));
            (rec, img)
        });
        let Some(img) = shown.or_else(|| self.now()?.job.current.clone()) else {
            return ask::message(Some(self.ui.window()), Kind::Info, "Good reference", "No picture yet - run the inspection once on a good part, or choose a file.", || ());
        };
        if self.c.set_reference(&self.pid, &img, rec == LAST_INPUT) {
            self.new_reference();
        }
    }
    fn reference_file(&self) {
        let me = self.me.clone();
        vs_ui::files::ask_open(Some(self.ui.window()), "Picture of a GOOD part", Path::new(""), PICTURES, move |p| {
            if let (Some(p), Some(e)) = (p, me.upgrade().filter(|e| !e.closed.get())) {
                e.reference_from(&p);
            }
        });
    }
    pub fn reference_from(&self, file: &Path) {
        if self.c.set_reference_file(&self.pid, file) {
            self.new_reference();
        }
    }
    fn new_reference(&self) {
        self.refresh(false);
        self.d.edit(|v| v.choose_record(TEACH));
    }

    // ------------------------------------------------------------ the side panels
    /// The panel open now lets go first; `then` runs unless the person keeps it.
    fn free_side(&self, then: impl FnOnce(&Rc<JobEd>) + 'static) {
        let me = self.me.clone();
        let go: Box<dyn FnOnce(bool)> = Box::new(move |ok| if let Some(e) = me.upgrade().filter(|_| ok) { then(&e) });
        let panel = self.panel.borrow().as_ref().map(|p| p.0.clone());
        match panel {
            Some(p) => p.ask_close(go),
            None => go(true),
        }
    }
    fn host(&self) -> Option<Rc<dyn Host>> {
        self.me.upgrade().map(|m| m as Rc<dyn Host>)
    }
    pub fn find_parts(&self, kind: vs_win_tools::Kind) {
        // it finds on the teach picture, so that is what is shown under it
        self.d.edit(|v| v.choose_record(TEACH));
        let open = self.panel.borrow().as_ref().and_then(|p| p.1.clone());
        if let Some(p) = open {
            return p.set_kind(kind);
        }
        self.free_side(move |e| {
            e.d.edit(|v| v.choose_record(TEACH));
            let Some(host) = e.host() else { return };
            let p = vs_win_tools::find_parts!(e.ui, host, kind, crate::ui);
            e.panel.replace(Some((p.clone(), Some(p))));
            e.ui.set_side(1);
        });
    }
    pub(crate) fn picture_settings(&self) {
        let Some(host) = self.host() else { return };
        if self.ui.get_side() == 2 {
            return;
        }
        let me = self.me.clone();
        vs_win_tools::may_set_picture(&host, move |yes| if let Some(e) = me.upgrade().filter(|_| yes) {
            e.free_side(|e| {
                let Some(host) = e.host() else { return };
                let p = vs_win_tools::picture_settings!(e.ui, host, crate::ui);
                e.panel.replace(Some((p, None)));
                e.ui.set_side(2);
            });
        });
    }

    // ------------------------------------------------------------ closing
    fn keep_sizes(&self) {
        let set = self.c.settings();
        let k = self.ui.window().scale_factor();
        let size = self.ui.window().size();
        let (side, list) = (self.ui.get_side_width(), self.ui.get_list_height());
        show::save_split(set, SPLIT, [size.width as f32 / k - side, side]);
        show::save_split(set, SIDE, [list, size.height as f32 / k - list]);
    }
    /// Closes the window, once the panel in the side column has let go;
    /// `done(false)`: the person kept it.
    pub fn ask_close(&self, done: Box<dyn FnOnce(bool)>) {
        let panel = self.panel.borrow().as_ref().map(|p| p.0.clone());
        let me = self.me.clone();
        let end: Box<dyn FnOnce(bool)> = Box::new(move |ok| {
            if let Some(e) = me.upgrade().filter(|_| ok) {
                e.shut();
            }
            done(ok);
        });
        match panel {
            Some(p) => p.ask_close(end),
            None => end(true),
        }
    }
    fn shut(&self) {
        if self.closed.replace(true) {
            return;
        }
        let panel = self.panel.take();
        if let Some(p) = panel {
            p.0.close();
        }
        self.keep(None);
        self.preview.stop();
        if self.now().is_some_and(|n| self.c.job(&n.job.pid).is_some()) {
            self.keep_sizes();
        }
        self.c.settings().set(PLACE, vs_ui::window::place(self.ui.window()));
        if self.continuous.get() {
            self.c.stop();
        }
        let _ = self.ui.hide();
        if let Some(all) = self.all.upgrade() {
            all.forget(&self.pid, None);
        }
    }
    /// For tests: a dialog of this editor's own, or none.
    pub fn dialog<T: 'static + ComponentHandle>(&self) -> Option<T> {
        self.dialog.borrow().as_ref().and_then(|d| d.downcast_ref::<T>()).map(|d| d.clone_strong())
    }
    pub fn lines(&self) -> Vec<Line> {
        let s = self.s.borrow();
        s.rows.iter().map(|&i| s.lines[i].clone()).collect()
    }
}

/// Areas of the canvas that differ from the recipe's.
pub(crate) fn moved_areas<'a>(c: &vs_canvas::Canvas, tool: impl Fn(&str) -> Option<&'a Value>) -> Vec<(String, Shape)> {
    c.regions().iter().filter_map(|r| {
        let p = tool(&r.tool_id)?.get("params")?;
        if r.is_polygon() {
            let pts: Vec<[f64; 2]> = r.points().iter().map(|p| [p.x, p.y]).collect();
            return (!equal(&json!(pts), &p["points"])).then(|| (r.tool_id.clone(), Shape::Polygon(pts)));
        }
        let (roi, angle) = (r.roi(), rf(r.angle, 3));
        let was = p.get("angle").and_then(|a| vs_engine::py::float(a).ok()).unwrap_or(0.0);
        let there = p["roi"].as_array().is_some_and(|a| a.len() == 4 && a.iter().zip(roi).all(|(a, b)| a.as_f64() == Some(b as f64)));
        if there && (angle - rf(was, 3)).abs() < 1e-9 {
            return None;
        }
        let roi = roi.map(|v| v as f64);
        Some((r.tool_id.clone(), if r.is_ellipse() { Shape::Ellipse { roi, angle } } else { Shape::Rect { roi, angle } }))
    }).collect()
}
/// A drawn shape as a check's region; a line is none.
pub(crate) fn area(d: &Drawn) -> Option<Shape> {
    Some(match d {
        Drawn::Rect(r) => Shape::Rect { roi: r.map(|v| v as f64), angle: 0.0 },
        Drawn::Ellipse(r) => Shape::Ellipse { roi: r.map(|v| v as f64), angle: 0.0 },
        Drawn::Polygon(q) => Shape::Polygon(q.iter().map(|p| [p.x, p.y]).collect()),
        Drawn::Line(..) => return None,
    })
}
fn bounds(d: &Drawn) -> Option<Roi> {
    match d {
        Drawn::Rect(r) | Drawn::Ellipse(r) => Some(*r),
        Drawn::Polygon(pts) => {
            let r = vs_canvas::geom::Rect::around(pts);
            Some([r.x as i64, r.y as i64, r.w as i64, r.h as i64])
        }
        Drawn::Line(..) => None,
    }
}

impl Host for JobEd {
    fn controller(&self) -> Controller {
        self.c.clone()
    }
    fn pid(&self) -> String {
        self.pid.clone()
    }
    fn with_window(&self, f: &mut dyn FnMut(&slint::Window)) {
        f(self.ui.window());
    }
    fn canvas(&self, f: &mut dyn FnMut(&mut vs_canvas::Canvas)) {
        self.d.edit(|v| f(&mut v.canvas));
    }
    fn draw_box(&self, then: Box<dyn FnOnce(Roi)>) {
        self.s.borrow_mut().hook = Some(then);
        self.d.edit(|v| {
            v.choose_record(TEACH);
            v.choose_tool(Mode::DrawRect);
            v.light_tool(Mode::DrawRect);
        });
        self.ui.invoke_focus_picture();
    }
    fn draw_no_box(&self) {
        if self.s.borrow_mut().hook.take().is_some() {
            self.d.edit(|v| if v.canvas.mode().is_draw() {
                v.choose_tool(Mode::Select);
                v.light_tool(Mode::Select);
            });
        }
    }
    fn show_live(&self, picture: Option<&Mat>) {
        let first = {
            let s = &mut *self.s.borrow_mut();
            let first = s.live.is_none();
            s.live = picture.cloned();
            first
        };
        match picture {
            Some(m) => self.d.edit(|v| {
                let mut all = v.records().to_vec();
                all.retain(|r| r.name != LIVE);
                all.push(Record::new(LIVE, Some(m.clone()), vec![]));
                v.set_records(all, first.then_some(LIVE));
            }),
            None => {
                self.show_selected();
            }
        }
        if first || picture.is_none() {
            self.put_regions();
        }
    }
    fn set_reference(&self, picture: &Mat) -> bool {
        let ok = self.c.set_reference(&self.pid, picture, false);
        if ok {
            self.new_reference();
        }
        ok
    }
    fn ai_reference(&self, done: Box<dyn FnOnce(bool)>) {
        let me = self.me.clone();
        ai::search(&self.c, Some(self.ui.window()), "AI reference image", Some(&self.pid), move |got| {
            let ok = match (me.upgrade(), got) {
                (Some(e), Some(got)) if e.c.use_ai_reference(&e.pid, &got) => {
                    e.new_reference();
                    true
                }
                _ => false,
            };
            done(ok);
        });
    }
    fn status(&self, text: &str, ms: u64) {
        self.say(text, ms as u32);
    }
    fn closed(&self) {
        let old = self.panel.take();
        self.ui.set_side(0);
        // the panel may be the one calling
        vs_ui::window::later(0, move || drop(old));
        if !self.closed.get() {
            self.show_selected();
        }
    }
}
