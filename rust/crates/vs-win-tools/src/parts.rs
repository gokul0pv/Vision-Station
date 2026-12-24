//! Find parts and Find text (part_finder_panel.py): what is in an area of the
//! reference picture, shown as boxes on it, and turned into checks.
use crate::panel::{Host, SidePanel};
use crate::task::Task;
use slint::{Timer, TimerMode};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use vs_canvas::geom::{p, Placed, Rect};
use vs_canvas::region::{rgb, signed, ExtraBox, Pen, Rgb};
use vs_canvas::types::{Event, Roi};
use vs_cv::Mat;
use vs_engine::part_finder::{self as pf, checks, print, turned, Candidates, Part};
use vs_engine::part_library::Library;
use vs_engine::{paths, reader};
use vs_station::recipe::tools_mut;

const PALETTE: [&str; 20] = ["#00B3FF", "#FF9F1C", "#2EC4B6", "#E71D73", "#9B5DE5", "#F15BB5", "#00F5D4", "#FEE440", "#8AC926", "#FF595E",
                             "#6A4C93", "#1982C4", "#FFCA3A", "#C77DFF", "#06D6A0", "#EF476F", "#118AB2", "#FFD166", "#73D2DE", "#D81159"];
const TEXT_COLOUR: &str = "#1F6FFF";
const DROPPED: Rgb = [150, 150, 150];
/// Qt's double-click time, and a little more
const DOUBLE_CLICK: Duration = Duration::from_millis(550);

/// The two tools on the toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Find parts (AI)
    Parts,
    /// Find text (AI)
    Text,
}
impl Kind {
    pub fn title(self) -> &'static str {
        if self == Kind::Parts { "Find parts (AI)" } else { "Find text (AI)" }
    }
    pub fn modes(self) -> [Mode; 2] {
        if self == Kind::Parts { [Mode::Inspect, Mode::Parts] } else { [Mode::Verify, Mode::Read] }
    }
}
/// What is found, and the check each kept box becomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Inspect,
    Parts,
    Verify,
    Read,
}
impl Mode {
    pub fn text(self) -> &'static str {
        match self {
            Mode::Inspect => "Parts + their text + damage  →  all three checks per part",
            Mode::Parts => "Parts  →  Part present checks",
            Mode::Verify => "Text  →  Verify text checks (OCV)",
            Mode::Read => "Text  →  Read text checks (OCR)",
        }
    }
    pub fn kind(self) -> Kind {
        if self.of_text() { Kind::Text } else { Kind::Parts }
    }
    fn of_text(self) -> bool {
        matches!(self, Mode::Verify | Mode::Read)
    }
    fn find_text(self) -> &'static str {
        match self {
            Mode::Inspect => "Find parts and their text",
            Mode::Parts => "Find parts",
            _ => "Find text",
        }
    }
}
pub fn type_colour(t: usize) -> Rgb {
    rgb(PALETTE[t % PALETTE.len()])
}

/// One line of the list: a type of part, or a line of text.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Row {
    pub label: String,
    /// the type's own colour, None: the theme's text
    pub colour: Option<Rgb>,
    /// how many of the type, or the text
    pub found: String,
    pub name: String,
    pub least: f64,
    pub kept: bool,
    pub found_tip: &'static str,
    pub name_tip: &'static str,
    pub least_tip: String,
}
/// Everything the panel shows.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct View {
    pub title: &'static str,
    pub modes: Vec<&'static str>,
    pub mode: usize,
    /// lines of text, not types of parts
    pub of_text: bool,
    pub area: String,
    pub angle: f64,
    pub can_turn: bool,
    pub find: &'static str,
    pub can_find: bool,
    pub can_like: bool,
    /// None: no search; below 0: busy; else the share done
    pub progress: Option<f64>,
    pub status: String,
    pub sensitivity: i64,
    pub any_angle: bool,
    pub alike: i64,
    pub seated: bool,
    /// "Reading confidence for these checks" is there
    pub reads: bool,
    pub confidence: f64,
    pub columns: [&'static str; 4],
    /// counts the lists: another number, other rows
    pub list: u64,
    pub rows: Vec<Row>,
    pub selected: Option<usize>,
    pub add: String,
    pub can_add: bool,
}

enum Answer {
    Found { parts: Vec<Part>, types: usize, names: BTreeMap<usize, String>, ms: f64, device: String, more: usize, candidates: Option<Candidates>, lines: Vec<Part> },
    Similar(Vec<Part>),
}
struct Job {
    task: Task<Answer>,
    cancelled: Arc<AtomicBool>,
    progress: Arc<(AtomicUsize, AtomicUsize)>,
    of_text: bool,
    refilter: bool,
}
/// The last search filtered again: what to show, or None when copies of new
/// parts have to be looked for first.
type Filtered = Option<Box<pf::Search>>;

struct State {
    kind: Option<Kind>,
    mode: Mode,
    image: Option<Mat>,
    area: Option<Roi>,
    area_angle: f64,
    raw: Option<Candidates>,
    lines: Vec<Part>,
    parts: Vec<Part>,
    dropped: BTreeSet<usize>,
    off_types: BTreeSet<usize>,
    /// of a type, or of a line of text
    names: BTreeMap<usize, String>,
    thresholds: BTreeMap<usize, f64>,
    /// cells as they were typed, spaces too, until the list is made anew
    typed: BTreeMap<(usize, usize), String>,
    boxes: Vec<u64>,
    area_box: Option<u64>,
    job: Option<Job>,
    filter: Option<Task<Filtered>>,
    /// boxes of text moved, being read again
    reading: Vec<(usize, Roi, Task<(String, f64)>)>,
    toggles: Vec<(Instant, usize)>,
    selected: Option<usize>,
    list: u64,
    status: String,
    can_find: bool,
    can_like: bool,
    progress: Option<f64>,
    sensitivity: i64,
    any_angle: bool,
    alike: i64,
    seated: bool,
    confidence: f64,
}
impl State {
    fn kept(&self, i: usize) -> bool {
        !self.dropped.contains(&i) && (self.mode.of_text() || !self.off_types.contains(&kind_of(&self.parts[i])))
    }
    fn kept_all(&self) -> Vec<usize> {
        (0..self.parts.len()).filter(|i| self.kept(*i)).collect()
    }
    /// The types there are, in order; each is a row.
    fn types(&self) -> Vec<usize> {
        self.parts.iter().map(kind_of).collect::<BTreeSet<_>>().into_iter().collect()
    }
    /// What a row stands for: a type, or a line's place in the list.
    fn key(&self, row: usize) -> Option<usize> {
        if self.mode.of_text() { (row < self.parts.len()).then_some(row) } else { self.types().get(row).copied() }
    }
    fn row_kept(&self, key: usize) -> bool {
        !if self.mode.of_text() { &self.dropped } else { &self.off_types }.contains(&key)
    }
    fn invalidate(&mut self) {
        self.raw = None;
        self.filter = None;
        if let Some(j) = &self.job {
            j.cancelled.store(true, Ordering::SeqCst);
        }
    }
    fn type_label(&self, t: usize) -> String {
        let name = self.names.get(&t).map_or("", String::as_str);
        format!("Type {}{}{name}", pf::type_name(t), if name.is_empty() { "" } else { " - " })
    }
    /// The names that were given.
    fn named(&self) -> checks::Names {
        self.names.iter().filter(|n| !n.1.is_empty()).map(|(t, n)| (*t, n.clone())).collect()
    }
    /// How box `i` looks: line, filling, caption.
    fn style(&self, i: usize, bold: bool) -> (Pen, Option<(Rgb, u8)>, Option<(String, Rgb)>) {
        let (kept, of_text) = (self.kept(i), self.mode.of_text());
        let c = if !kept { DROPPED } else if of_text { rgb(TEXT_COLOUR) } else { type_colour(kind_of(&self.parts[i])) };
        let width = if bold { 3.5 } else if kept { 2.5 } else { 1.2 };
        let label = of_text.then(|| self.parts[i].text.clone().unwrap_or_default()).filter(|t| !t.is_empty()).map(|t| (t, c));
        (if kept { Pen::solid(c, width) } else { Pen::dashed(c, width) }, kept.then_some((c, 36)), label)
    }
    fn tooltip(&self, i: usize) -> String {
        let p = &self.parts[i];
        let what = if self.mode.of_text() {
            format!("{}  -  confidence {:.2}", p.text.as_deref().unwrap_or(""), p.score)
        } else {
            let reads: String = p.lines.iter().map(|l| format!("\nreads: {}", l.text.as_deref().unwrap_or(""))).collect();
            format!("{}  -  confidence {:.2}{reads}", self.type_label(kind_of(p)), p.score)
        };
        what + "\nclick to keep or drop it; drag to move; drag an edge to resize; drag just outside a corner to turn it"
    }
    fn view(&self) -> View {
        let kind = self.kind.unwrap_or(Kind::Parts);
        let of_text = self.mode.of_text();
        let n = self.kept_all().len();
        let s = if n == 1 { "" } else { "s" };
        let rows = if of_text {
            self.parts.iter().enumerate().map(|(i, p)| Row {
                label: format!(" {}", i + 1),
                found: self.typed.get(&(i, 1)).or(p.text.as_ref()).cloned().unwrap_or_default(),
                name: self.typed.get(&(i, 2)).or(self.names.get(&i)).cloned().unwrap_or_default(),
                kept: !self.dropped.contains(&i),
                found_tip: if self.mode == Mode::Verify {
                    "The text this check must read - correct it if it was misread"
                } else {
                    "The check fails unless this is read here - clear it for text that changes from part to part, such as a serial number"
                },
                name_tip: "e.g. lot_code, serial - the check is named lot_code_01",
                ..Default::default()
            }).collect()
        } else {
            self.types().into_iter().map(|t| Row {
                label: format!(" {}", pf::type_name(t)),
                colour: Some(type_colour(t)),
                found: self.parts.iter().filter(|p| kind_of(p) == t).count().to_string(),
                name: self.typed.get(&(t, 2)).or(self.names.get(&t)).cloned().unwrap_or_default(),
                least: self.thresholds.get(&t).copied().unwrap_or(0.65),
                kept: !self.off_types.contains(&t),
                found_tip: "",
                name_tip: "e.g. inductor, sfp_cage, capacitor - the checks are named inductor_01, inductor_02...",
                least_tip: format!("How closely each {} must match the reference, 0 to 1, for every check of this kind - lower it if good parts are missed, raise it if missing \
                                    parts get through. Can be changed for the whole group later, in the editor.", pf::type_name(t)),
            }).collect()
        };
        View {
            title: kind.title(),
            modes: kind.modes().map(Mode::text).to_vec(),
            mode: kind.modes().iter().position(|m| *m == self.mode).unwrap_or(0),
            of_text,
            area: match self.area {
                Some(a) if self.area_angle != 0.0 => format!("Area: {} x {} px  turned {:.1} deg", a[2], a[3], self.area_angle),
                Some(a) => format!("Area: {} x {} px", a[2], a[3]),
                None => "Area: the whole picture".into(),
            },
            angle: crate::qt::round(self.area_angle, 1),
            can_turn: self.area.is_some(),
            find: self.mode.find_text(),
            can_find: self.can_find,
            can_like: self.can_like,
            progress: self.progress,
            status: self.status.clone(),
            sensitivity: self.sensitivity,
            any_angle: self.any_angle,
            alike: self.alike,
            seated: self.seated,
            reads: self.mode != Mode::Parts,
            confidence: self.confidence,
            columns: match self.mode {
                Mode::Verify => ["Keep", "Text it must read", "Name the check", ""],
                Mode::Read => ["Keep", "Must contain (clear: any)", "Name the check", ""],
                _ => ["Type", "Found", "Name the checks", "Threshold"],
            },
            selected: self.selected.filter(|r| *r < Vec::len(&rows)),
            list: self.list,
            rows,
            add: match self.mode {
                Mode::Inspect => format!("Add checks for {n} part{s}"),
                Mode::Parts => format!("Add {n} Part present check{s}"),
                Mode::Verify => format!("Add {n} Verify text check{s}"),
                Mode::Read => format!("Add {n} Read text check{s}"),
            },
            can_add: n > 0,
        }
    }
}
fn kind_of(p: &Part) -> usize {
    p.kind.unwrap_or(0)
}
fn area_of(a: Option<Roi>) -> Option<[f64; 4]> {
    a.map(|a| a.map(|v| v as f64))
}
/// The parts kept once, beside the program.
fn library() -> Library {
    Library::at(&paths::home().join("part_library"))
}

type Show = Box<dyn Fn(&View)>;
pub struct FindParts {
    me: Weak<FindParts>,
    host: Rc<dyn Host>,
    s: RefCell<State>,
    show: RefCell<Option<Show>>,
    shown: RefCell<Option<View>>,
    timer: Timer,
    refilter: Timer,
    released: Cell<bool>,
}
impl FindParts {
    /// Made by `find_parts!`; a test without a window calls it itself.
    pub fn new(host: Rc<dyn Host>, kind: Kind) -> Rc<FindParts> {
        let image = host.controller().job(&host.pid()).and_then(|j| j.reference);
        let nothing = image.is_none();
        let me = Rc::new_cyclic(|me| FindParts {
            me: me.clone(),
            host,
            s: RefCell::new(State {
                kind: None, mode: Mode::Parts, image, area: None, area_angle: 0.0, raw: None, lines: vec![], parts: vec![], dropped: BTreeSet::new(),
                off_types: BTreeSet::new(), names: BTreeMap::new(), thresholds: BTreeMap::new(), typed: BTreeMap::new(), boxes: vec![], area_box: None, job: None, filter: None,
                reading: vec![], toggles: vec![], selected: None, list: 0, status: String::new(), can_find: true, can_like: true, progress: None,
                sensitivity: 50, any_angle: true, alike: 75, seated: true, confidence: 0.5,
            }),
            show: RefCell::new(None),
            shown: RefCell::new(None),
            timer: Timer::default(),
            refilter: Timer::default(),
            released: Cell::new(false),
        });
        me.set_kind(kind);
        if nothing {
            let mut s = me.s.borrow_mut();
            s.can_find = false;
            s.status = "This inspection has no reference picture yet. Set one first (Good reference), then find its parts.".into();
        }
        me
    }
    /// Where to show it: called now and after every change.
    pub fn on_view(&self, f: impl Fn(&View) + 'static) {
        *self.show.borrow_mut() = Some(Box::new(f));
        *self.shown.borrow_mut() = None;
        self.update();
    }
    pub fn view(&self) -> View {
        self.s.borrow().view()
    }
    fn update(&self) {
        let v = self.view();
        if self.shown.borrow().as_ref() == Some(&v) {
            return;
        }
        if let Some(f) = &*self.show.borrow() {
            f(&v);
        }
        *self.shown.borrow_mut() = Some(v);
    }
    fn say(&self, text: impl Into<String>) {
        self.s.borrow_mut().status = text.into();
        self.update();
    }

    // ---------------------------------------------------------------- mode
    /// Find parts (AI) or Find text (AI): the modes this tool offers.
    pub fn set_kind(&self, kind: Kind) {
        if self.s.borrow().kind == Some(kind) {
            return;
        }
        self.s.borrow_mut().kind = Some(kind);
        self.set_mode(kind.modes()[0]);
    }
    /// The tool that is open.
    pub fn kind(&self) -> Kind {
        self.s.borrow().kind.unwrap_or(Kind::Parts)
    }
    /// The i-th of `View::modes`.
    pub fn choose_mode(&self, i: usize) {
        if let Some(m) = self.kind().modes().get(i).filter(|m| **m != self.s.borrow().mode) {
            self.set_mode(*m);
        }
    }
    /// What was found in the other kind of mode is cleared: it was for other checks.
    pub fn set_mode(&self, mode: Mode) {
        if self.s.borrow().kind.is_some_and(|k| k != mode.kind()) {
            self.set_kind(mode.kind());
            if mode == self.s.borrow().mode {
                return;
            }
        }
        let (changed, other) = {
            let s = &mut *self.s.borrow_mut();
            let changed = mode != s.mode;
            let other = changed && s.mode.of_text() != mode.of_text();
            if changed {
                s.invalidate();
            }
            s.mode = mode;
            if other {
                (s.parts, s.raw, s.names) = (vec![], None, BTreeMap::new());
                (s.dropped, s.off_types) = Default::default();
            }
            (changed, other)
        };
        if changed || other {
            self.fill();
        }
        {
            let s = &mut *self.s.borrow_mut();
            if s.image.is_some() {
                s.can_find = mode.of_text() || pf::available();
                s.status = if !s.can_find {
                    format!("The part-finding model is missing (models/parts/{}).", pf::net::model_file())
                } else if mode.of_text() {
                    format!("Press {}.", mode.find_text())
                } else {
                    format!("Press {}.  Model: {}.", mode.find_text(), pf::model_name())
                };
            }
        }
        self.update();
    }

    // ---------------------------------------------------------------- area
    pub fn draw_area(&self) {
        let me = self.me.clone();
        self.host.draw_box(Box::new(move |roi| if let Some(me) = me.upgrade() { me.set_area(Some(roi)) }));
        self.say("Drag a box round the area to search on the picture.");
    }
    pub fn set_area(&self, roi: Option<Roi>) {
        let old = {
            let s = &mut *self.s.borrow_mut();
            s.invalidate();
            (s.area, s.area_angle) = (roi, 0.0);
            s.status = format!("Press {}.", s.mode.find_text());
            s.area_box.take()
        };
        let mut new = None;
        self.host.canvas(&mut |c| {
            if let Some(id) = old {
                c.remove_extra(id);
            }
            new = roi.map(|r| {
                let mut b = ExtraBox::new(r, Pen::dashed([255, 255, 255], 1.5));
                b.z = 44.0;
                b.tooltip = "The area searched - drag to move it, drag an edge to resize it, drag just outside a corner to turn it (Shift: 15 degree steps)".into();
                c.add_box(b)
            });
        });
        self.s.borrow_mut().area_box = new;
        self.update();
    }
    /// The field "Area angle".
    pub fn turn_area(&self, angle: f64) {
        if angle == self.view().angle {
            return;
        }
        let (Some(id), Some(area)) = (self.s.borrow().area_box, self.s.borrow().area) else { return };
        self.host.canvas(&mut |c| if let Some(b) = c.extra_box_mut(id) { b.angle = angle });
        self.area_moved(area, angle);
    }
    fn area_moved(&self, roi: Roi, angle: f64) {
        {
            let s = &mut *self.s.borrow_mut();
            (s.area, s.area_angle) = (Some(roi), angle);
            s.invalidate();
            s.status = format!("Area changed - press {} again.", s.mode.find_text());
        }
        self.update();
    }

    // -------------------------------------------------------------- finding
    pub fn find(&self) {
        self.search(None, None);
    }
    /// `example`: copies of what is in this box; `raw`: the last search, for
    /// more of the parts it now shows.
    fn search(&self, example: Option<Roi>, raw: Option<Candidates>) {
        {
            let s = &mut *self.s.borrow_mut();
            let Some(img) = s.image.clone().filter(|_| s.job.is_none()) else { return };
            s.filter = None;
            (s.can_find, s.can_like, s.progress) = (false, false, Some(-1.0));
            let of_text = s.mode.of_text();
            s.status = if raw.is_some() {
                "Looking for more of the parts found..."
            } else if example.is_some() {
                "Finding copies at all angles..."
            } else if of_text {
                "Reading text..."
            } else {
                "Finding parts..."
            }.into();
            let (area, angle, any_angle, inspect) = (area_of(s.area), s.area_angle, s.any_angle, s.mode == Mode::Inspect);
            let (least, sensitivity) = (s.alike as f64 / 100.0, s.sensitivity as f64 / 100.0);
            let cancelled = Arc::new(AtomicBool::new(false));
            let progress = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
            let (stop, at, refilter) = (cancelled.clone(), progress.clone(), raw.is_some());
            let task = Task::run("find-parts", move || {
                let tell = |i: usize, n: usize| {
                    at.0.store(i, Ordering::SeqCst);
                    at.1.store(n, Ordering::SeqCst);
                };
                let stop = || stop.load(Ordering::SeqCst);
                let t = Instant::now();
                let said = |e: vs_engine::PyErr| e.msg;
                if let Some([x, y, w, h]) = example {
                    let look = img.slice(y.max(0), (y + h).max(0), x.max(0), (x + w).max(0));
                    let look = turned::Look { picture: &look, least, angles: &turned::full_turn(), stop: &stop };
                    return turned::find_similar(&img, &look, area, angle, 500).map(Answer::Similar).map_err(said);
                }
                if of_text {
                    // a turned area is read in an upright copy of it
                    let view = area.filter(|_| angle.abs() > 1e-6).map(|a| turned::View::of(&img, a, angle)).transpose().map_err(said)?;
                    let parts = match &view {
                        Some(v) => print::find(&v.picture, None, &tell).map(|p| p.iter().map(|p| v.back(p)).collect()),
                        None => print::find(&img, area, &tell),
                    }.map_err(said)?;
                    let device = reader::status().0.unwrap_or("").to_string();
                    return Ok(Answer::Found { types: usize::from(!parts.is_empty()), parts, names: BTreeMap::new(), ms: t.elapsed().as_secs_f64() * 1000.0, device,
                                              more: 0, candidates: None, lines: vec![] });
                }
                let lib = library();
                let ask = pf::Ask { area, angle, sensitivity, any_angle, library: Some(&lib), progress: &tell, stop: &stop };
                let r = pf::find(&img, ask, raw).map_err(said)?;
                let mut lines = vec![];
                if inspect && !refilter && !stop() {
                    // each part's marking read on the part itself
                    lines = print::on_parts(&img, &r.parts, &tell, &stop).map_err(said)?;
                }
                Ok(Answer::Found { parts: r.parts, types: r.types, names: r.names, ms: t.elapsed().as_secs_f64() * 1000.0, device: r.device.into(), more: r.more,
                                   candidates: Some(r.candidates), lines })
            });
            s.job = Some(Job { task, cancelled, progress, of_text, refilter });
        }
        self.watch();
        self.update();
    }
    fn watch(&self) {
        if !self.timer.running() {
            let me = self.me.clone();
            self.timer.start(TimerMode::Repeated, Duration::from_millis(50), move || if let Some(me) = me.upgrade() { me.poll() });
        }
    }
    /// A search, a filtering or a box being read goes on.
    pub fn busy(&self) -> bool {
        let s = self.s.borrow();
        s.job.is_some() || s.filter.is_some() || !s.reading.is_empty() || self.refilter.running()
    }
    fn poll(&self) {
        self.poll_reading();
        self.poll_filter();
        self.poll_job();
        let s = self.s.borrow();
        if s.job.is_none() && s.filter.is_none() && s.reading.is_empty() {
            self.timer.stop();
        }
    }
    fn poll_job(&self) {
        let ended = {
            let s = &mut *self.s.borrow_mut();
            let Some(j) = &s.job else { return };
            let n = j.progress.1.load(Ordering::SeqCst);
            if n > 0 {
                s.progress = Some(j.progress.0.load(Ordering::SeqCst) as f64 / n as f64);
            }
            let answer = j.task.take();
            answer.and_then(|a| {
                s.progress = None;
                s.can_find = s.mode.of_text() || pf::available();
                s.can_like = true;
                Some((s.job.take()?, a))
            })
        };
        let Some((job, answer)) = ended else { return self.update() };
        if job.cancelled.load(Ordering::SeqCst) {
            return self.update();
        }
        match answer {
            Err(e) => self.say(format!("{} failed: {e}", if job.of_text { "Text reading" } else { "The part finder" })),
            _ if job.of_text != self.s.borrow().mode.of_text() => self.update(),     // the mode changed while it ran
            Ok(Answer::Similar(found)) => self.show_similar(found),
            Ok(Answer::Found { parts, types, names, ms, device, more, candidates, lines }) => {
                {
                    let s = &mut *self.s.borrow_mut();
                    s.raw = candidates;
                    if !job.refilter {
                        s.lines = lines;
                        s.thresholds.clear();
                    }
                }
                self.show_found(parts, types, names, ms, &device, more);
            }
        }
    }

    pub fn set_sensitivity(&self, v: i64) {
        let again = {
            let s = &mut *self.s.borrow_mut();
            if s.sensitivity == v {
                return;                            // no signal in Qt: what was dropped stays so
            }
            s.sensitivity = v;
            s.raw.is_some() && !s.mode.of_text()
        };
        if again {
            self.filter_soon();
        }
        self.update();
    }
    fn filter_soon(&self) {
        let me = self.me.clone();
        self.refilter.start(TimerMode::SingleShot, Duration::from_millis(150), move || if let Some(me) = me.upgrade() { me.apply_filter() });
    }
    fn apply_filter(&self) {
        if self.s.borrow().job.is_some() {
            return self.filter_soon();           // after the search running now
        }
        {
            let s = &mut *self.s.borrow_mut();
            if s.mode.of_text() {
                return;
            }
            let (Some(raw), Some(img)) = (s.raw.clone(), s.image.clone()) else { return };
            let (area, angle, any_angle, sensitivity) = (area_of(s.area), s.area_angle, s.any_angle, s.sensitivity as f64 / 100.0);
            s.filter = Some(Task::run("filter-parts", move || {
                let ask = pf::Ask { area, angle, sensitivity, any_angle, ..Default::default() };
                let net = pf::find(&img, ask, Some(raw.clone())).map_err(|e| e.msg)?;
                if !raw.knows(&net.parts) {
                    return Ok(None);
                }
                let lib = library();
                pf::find(&img, pf::Ask { library: Some(&lib), ..ask }, Some(raw)).map(|r| Some(Box::new(r))).map_err(|e| e.msg)
            }));
        }
        self.watch();
    }
    fn poll_filter(&self) {
        let got = {
            let s = &mut *self.s.borrow_mut();
            let Some(got) = s.filter.as_ref().and_then(Task::take) else { return };
            s.filter = None;
            got
        };
        match got {
            Ok(Some(r)) => self.show_found(r.parts, r.types, r.names, r.ms, r.device, r.more),
            // new parts at this sensitivity: their copies are looked for
            Ok(None) => {
                let raw = self.s.borrow().raw.clone();
                self.search(None, raw);
            }
            Err(e) => self.say(format!("The part finder failed: {e}")),
        }
    }

    fn show_found(&self, parts: Vec<Part>, types: usize, names: BTreeMap<usize, String>, ms: f64, device: &str, more: usize) {
        {
            let s = &mut *self.s.borrow_mut();
            s.parts = parts;
            s.names = names.into_iter().filter(|n| !n.1.is_empty()).collect();
            if s.mode == Mode::Inspect {
                if let Err(e) = print::attach(&mut s.parts, s.lines.clone()) {
                    eprintln!("[find parts] {}", e.msg);
                }
            }
            (s.dropped, s.off_types) = Default::default();
            let (n, took) = (s.parts.len(), ms / 1000.0);
            if s.mode.of_text() {
                s.names.clear();
                // a lone character, a doubtful read: shown, one click to keep
                s.dropped = (0..n).filter(|i| {
                    let p = &s.parts[*i];
                    vs_engine::py::strip(p.text.as_deref().unwrap_or("")).chars().count() < 2 || p.score < 0.6
                }).collect();
                s.status = if n == 0 {
                    "No text found in the area.".into()
                } else {
                    format!("{n} line{} of text in {took:.1} s ({device}). Click a row (or its box) to keep or drop it; double-click the text to correct it; \
                             drag a box to move or resize it.", if n == 1 { "" } else { "s" })
                };
            } else {
                let marks = s.parts.iter().filter(|p| !p.lines.is_empty()).count();
                let by_look = if more > 0 { format!("; {more} found by their look") } else { String::new() };
                let marks = if s.mode == Mode::Inspect { format!("; {marks} carry a marking to verify") } else { String::new() };
                s.status = format!("{n} parts of {types} types in {took:.1} s ({device}){by_look}{marks}. Click a box to drop it; drag it to move or resize; click a type's row \
                                    to drop all of them. A part missed: Find all like this round one finds all its copies.");
            }
        }
        self.fill();
        self.update();
    }
    pub fn draw_like(&self) {
        let me = self.me.clone();
        self.host.draw_box(Box::new(move |roi| if let Some(me) = me.upgrade() { me.find_like(roi) }));
        self.say("Drag a box round one part on the picture.");
    }
    fn find_like(&self, roi: Roi) {
        if !self.s.borrow().mode.of_text() {
            self.search(Some(roi), None);
        }
    }
    fn show_similar(&self, found: Vec<Part>) {
        if found.is_empty() {
            return self.say("No copies found - lower 'alike', or draw the box tighter round the part.");
        }
        let status = {
            let s = &mut *self.s.borrow_mut();
            // a new type; parts already found where a copy is give way to it
            let new = s.parts.iter().map(kind_of).max().map_or(0, |t| t + 1);
            let copies: Vec<_> = found.iter().map(Part::turned_box).collect();
            let keep: Vec<usize> = (0..s.parts.len()).filter(|i| {
                let b = s.parts[*i].turned_box();
                !copies.iter().any(|c| turned::overlap(&b, c).unwrap_or(0.0) > 0.5)
            }).collect();
            s.dropped = keep.iter().enumerate().filter(|k| s.dropped.contains(k.1)).map(|k| k.0).collect();
            let n = found.len();
            s.parts = keep.iter().map(|i| s.parts[*i].clone()).chain(found.into_iter().map(|p| Part { kind: Some(new), ..p })).collect();
            format!("Found {n} copies (type {}). Name them in the list.", pf::type_name(new))
        };
        self.fill();
        self.say(status);
    }

    // --------------------------------------------------------------- review
    /// The boxes on the picture made anew.
    fn fill(&self) {
        let (old, new) = {
            let s = &mut *self.s.borrow_mut();
            s.list += 1;
            s.typed.clear();
            // a shorter list: the last row instead of the one that is gone, as in Qt
            s.selected = s.selected.and_then(|r| (0..=r).rev().find(|r| s.key(*r).is_some()));
            let new: Vec<ExtraBox> = s.parts.iter().enumerate().map(|(i, p)| {
                let (pen, fill, label) = s.style(i, false);
                ExtraBox { angle: p.angle.rem_euclid(360.0), fill, label, tooltip: s.tooltip(i), ..ExtraBox::new(p.rect, pen) }
            }).collect();
            (std::mem::take(&mut s.boxes), new)
        };
        let mut ids = vec![];
        self.host.canvas(&mut |c| {
            old.iter().for_each(|id| c.remove_extra(*id));
            ids = new.iter().map(|b| c.add_box(b.clone())).collect();
        });
        self.s.borrow_mut().boxes = ids;
    }
    /// The look of these boxes as they are now.
    fn paint(&self, which: impl Fn(usize) -> bool, bold: impl Fn(usize) -> bool) {
        let looks: Vec<_> = {
            let s = self.s.borrow();
            s.boxes.iter().enumerate().filter(|(i, _)| which(*i)).map(|(i, id)| (*id, s.style(i, bold(i)))).collect()
        };
        self.host.canvas(&mut |c| {
            for (id, (pen, fill, label)) in &looks {
                if let Some(b) = c.extra_box_mut(*id) {
                    (b.pen, b.fill, b.label) = (pen.clone(), *fill, label.clone());
                }
            }
        });
    }
    /// A box was clicked.
    fn toggle_part(&self, i: usize) {
        let whole_type = {
            let s = &mut *self.s.borrow_mut();
            let of = !s.mode.of_text() && s.off_types.remove(&kind_of(&s.parts[i]));
            if !of && !s.dropped.remove(&i) {
                s.dropped.insert(i);
            }
            of
        };
        self.paint(|k| whole_type || k == i, |_| false);
        self.update();
    }
    /// A box moved, resized or turned: the check will use it as it is now; a
    /// text box is read again, upright to it.
    fn box_changed(&self, i: usize, roi: Roi, angle: f64) {
        {
            let s = &mut *self.s.borrow_mut();
            (s.parts[i].rect, s.parts[i].angle) = (roi, angle);
            if let Some(img) = s.image.clone().filter(|_| s.mode.of_text()) {
                s.reading.retain(|r| r.0 != i);
                s.reading.push((i, roi, Task::run("read-box", move || print::in_box(&img, roi.map(|v| v as f64), angle).map_err(|e| e.msg))));
                self.watch();
            }
        }
        self.paint(|k| k == i, |_| false);
        self.update();
    }
    fn poll_reading(&self) {
        let mut done = vec![];
        {
            let s = &mut *self.s.borrow_mut();
            let mut i = 0;
            while i < s.reading.len() {
                let Some(got) = s.reading[i].2.take() else { i += 1; continue };
                let (at, roi, _) = s.reading.remove(i);
                if !s.mode.of_text() || s.parts.get(at).is_none_or(|p| p.rect != roi) {
                    continue;                    // another list by now
                }
                match got {
                    Ok((text, score)) => {
                        s.status = format!("Read again: {}", if text.is_empty() { "no text in this box" } else { &text });
                        s.typed.remove(&(at, 1));
                        (s.parts[at].text, s.parts[at].score) = (Some(text), score);
                        done.push(at);
                    }
                    Err(e) => s.status = format!("Text reading failed: {e}"),
                }
            }
        }
        if !done.is_empty() {
            self.paint(|k| done.contains(&k), |_| false);
        }
        self.update();
    }
    pub fn keep_all(&self, on: bool) {
        {
            let s = &mut *self.s.borrow_mut();
            s.dropped = if on { BTreeSet::new() } else { (0..s.parts.len()).collect() };
            s.off_types.clear();
        }
        self.paint(|_| true, |_| false);
        self.update();
    }

    /// The row is the current one: its boxes stand out and are brought into sight.
    pub fn select_row(&self, row: usize) {
        let sel: Vec<usize> = {
            let s = &mut *self.s.borrow_mut();
            if s.selected == Some(row) {
                return;
            }
            let Some(key) = s.key(row) else { return };
            s.selected = Some(row);
            if s.mode.of_text() { vec![key] } else { (0..s.parts.len()).filter(|k| kind_of(&s.parts[*k]) == key).collect() }
        };
        self.paint(|_| true, |k| sel.contains(&k));
        let ids: Vec<u64> = {
            let s = self.s.borrow();
            sel.iter().filter_map(|k| s.boxes.get(*k).copied()).collect()
        };
        self.host.canvas(&mut |c| {
            let m = 16.0 / c.zoom_factor().max(1e-6) + 2.0;
            let around = ids.iter().filter_map(|id| c.extra_box(*id)).map(|b| {
                Rect::around(&b.rect.grown(m, m, m, m).corners().map(|q| Placed::new(p(0.0, 0.0), b.rect.center(), b.angle).out(q)))
            }).reduce(|a, b| a.united(&b));
            if let Some(r) = around {
                c.ensure_visible(r, 40);
            }
        });
        self.update();
    }
    /// A click anywhere on a row keeps or drops it.
    pub fn click_row(&self, row: usize) {
        self.select_row(row);
        self.s.borrow_mut().toggles.push((Instant::now(), row));
        self.toggle_row(row);
    }
    /// A double click is for editing: the clicks that made it are not meant to
    /// keep or drop the row. True: this column (0 to 3) can be edited.
    pub fn double_click_row(&self, row: usize, column: usize) -> bool {
        let toggles = std::mem::take(&mut self.s.borrow_mut().toggles);
        let now = Instant::now();
        for _ in toggles.iter().filter(|t| t.1 == row && now - t.0 <= DOUBLE_CLICK) {
            self.toggle_row(row);
        }
        self.may_edit(column)
    }
    pub fn may_edit(&self, column: usize) -> bool {
        column == 2 || column == 1 && self.s.borrow().mode.of_text()
    }
    pub fn toggle_row(&self, row: usize) {
        let (key, of_text) = {
            let s = &mut *self.s.borrow_mut();
            let Some(key) = s.key(row) else { return };
            let (kept, of_text) = (s.row_kept(key), s.mode.of_text());
            let out = if of_text { &mut s.dropped } else { &mut s.off_types };
            if kept { out.insert(key) } else { out.remove(&key) };
            (key, of_text)
        };
        let mine: Vec<bool> = self.s.borrow().parts.iter().enumerate().map(|(i, p)| if of_text { i == key } else { kind_of(p) == key }).collect();
        self.paint(|k| mine[k], |_| false);
        self.update();
    }
    /// A cell was typed into: the text to read (1) or a name (2).
    pub fn edit_cell(&self, row: usize, column: usize, text: &str) {
        let words = column == 1 && self.s.borrow().mode.of_text();
        let key = {
            let s = &mut *self.s.borrow_mut();
            let Some(key) = s.key(row) else { return };
            if words || column == 2 {
                s.typed.insert((key, column), text.into());
            }
            let text = vs_engine::py::strip(text).to_string();
            if words {
                s.parts[key].text = Some(text);
            } else if column == 2 {
                s.names.insert(key, text);
            }
            key
        };
        if words {
            self.paint(|k| k == key, |_| false);
        }
        self.update();
    }
    /// The accept threshold every check of this kind of part gets.
    pub fn set_threshold(&self, row: usize, v: f64) {
        {
            let s = &mut *self.s.borrow_mut();
            let Some(t) = s.key(row).filter(|_| !s.mode.of_text()) else { return };
            s.thresholds.insert(t, v);
        }
        self.update();
    }
    pub fn set_any_angle(&self, on: bool) {
        {
            let s = &mut *self.s.borrow_mut();
            s.any_angle = on;
            s.invalidate();
        }
        self.update();
    }
    pub fn set_alike(&self, v: i64) {
        self.s.borrow_mut().alike = v;
        self.update();
    }
    pub fn set_seated(&self, on: bool) {
        self.s.borrow_mut().seated = on;
        self.update();
    }
    pub fn set_confidence(&self, v: f64) {
        self.s.borrow_mut().confidence = v;
        self.update();
    }

    // --------------------------------------------------------------- adding
    /// One check per kept box, in one undo step; their names. The panel stays
    /// open for the next area or kind.
    pub fn add_checks(&self) -> Vec<String> {
        let (host, pid) = (&self.host, self.host.pid());
        let used: Vec<String> = host.controller().job(&pid).map(|j| vs_station::recipe::tools_of(&j.spec).iter()
            .filter_map(|t| t["id"].as_str().map(String::from)).collect()).unwrap_or_default();
        let (kept, new, what, learn) = {
            let s = self.s.borrow();
            let kept = s.kept_all();
            let Some(img) = s.image.clone().filter(|_| !kept.is_empty()) else { return vec![] };
            let size = Some((img.cols() as i64, img.rows() as i64));
            let parts: Vec<Part> = kept.iter().map(|i| s.parts[*i].clone()).collect();
            let names = s.named();
            let (new, what) = match s.mode {
                Mode::Verify | Mode::Read => {
                    let items: Vec<_> = kept.iter().zip(&parts).map(|(i, p)| checks::Print {
                        rect: p.rect, text: p.text.clone().unwrap_or_default(), angle: p.angle, name: s.names.get(i).cloned().unwrap_or_default(),
                    }).collect();
                    let verify = s.mode == Mode::Verify;
                    (checks::text(&items, verify, &used, size, "text", Some(s.confidence)), if verify { "Verify text" } else { "Read text" }.to_string())
                }
                Mode::Inspect => match checks::all(&parts, &names, &used, size, &s.thresholds, s.seated, s.confidence, Some(&img)) {
                    Ok(new) => {
                        let n = |ty: &str| new.iter().filter(|t| t["type"] == ty).count();
                        let what = format!("({} Part present, {} Dents and scratches, {} Verify text)", n("presence"), n("defect_diff"), n("ocv"));
                        (new, what)
                    }
                    Err(e) => {
                        drop(s);
                        self.say(format!("The part finder failed: {}", e.msg));
                        return vec![];
                    }
                },
                Mode::Parts => (checks::presence(&parts, &names, &used, size, &s.thresholds, s.seated), "Part present".into()),
            };
            (kept, new, what, (!s.mode.of_text()).then_some((img, parts, names)))
        };
        let ids: Vec<String> = new.iter().filter_map(|t| t["id"].as_str().map(String::from)).collect();
        if host.controller().edit(&pid, None, |spec| tools_mut(spec).extend(new)).is_none() {
            return vec![];
        }
        if let Some((img, parts, names)) = learn {
            // the kinds kept are found by themselves in every later search
            if let Err(e) = library().learn(&img, &parts, &names) {
                eprintln!("[part library] {}", e.msg);
            }
        }
        let s_ = if ids.len() == 1 { "" } else { "s" };
        host.status(&format!("Added {} {what} check{s_} - each box can be moved, resized or deleted; Ctrl+Z takes them all back", ids.len()), 10000);
        {
            // what was added leaves the list; the rest stays to keep or drop
            let s = &mut *self.s.borrow_mut();
            let left: Vec<Part> = s.parts.iter().enumerate().filter(|(i, _)| !kept.contains(i)).map(|p| p.1.clone()).collect();
            s.dropped = (0..left.len()).collect();
            (s.parts, s.off_types) = (left, BTreeSet::new());
            if s.mode.of_text() {
                s.names.clear();
            }
        }
        self.fill();
        self.say(format!("Added {} {what} check{s_}. Find more - another area or kind - or Close.", ids.len()));
        ids
    }
    /// What was found, as it would be added; for tests.
    pub fn parts(&self) -> Vec<Part> {
        self.s.borrow().parts.clone()
    }
    /// The boxes on the canvas: the parts', and the area's; for tests.
    pub fn boxes(&self) -> (Vec<u64>, Option<u64>) {
        let s = self.s.borrow();
        (s.boxes.clone(), s.area_box)
    }
}
impl SidePanel for FindParts {
    fn on_canvas(&self, e: &Event) -> bool {
        let at = |id: u64| {
            let s = self.s.borrow();
            (s.boxes.iter().position(|b| *b == id), s.area_box == Some(id))
        };
        match e {
            Event::ExtraClicked(id) => match at(*id) {
                (Some(i), _) => self.toggle_part(i),
                (_, area) => return area,
            },
            Event::ExtraChanged(id, roi, angle) => match at(*id) {
                (Some(i), _) => self.box_changed(i, *roi, signed(*angle)),
                (_, true) => self.area_moved(*roi, signed(*angle)),
                _ => return false,
            },
            _ => return false,
        }
        true
    }
    fn ask_close(self: Rc<Self>, done: Box<dyn FnOnce(bool)>) {
        self.close();
        done(true);
    }
    fn close(&self) {
        if self.released.replace(true) {
            return;
        }
        let ids: Vec<u64> = {
            let s = &mut *self.s.borrow_mut();
            s.invalidate();
            (s.job, s.reading) = (None, vec![]);
            s.boxes.drain(..).chain(s.area_box.take()).collect()
        };
        self.timer.stop();
        self.refilter.stop();
        self.host.canvas(&mut |c| ids.iter().for_each(|id| c.remove_extra(*id)));
        self.host.draw_no_box();
        self.host.closed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vs_station::{Controller, Settings, Setup};

    /// An editor nothing is asked of but its (empty) job.
    struct Nobody(Controller);
    impl Host for Nobody {
        fn controller(&self) -> Controller {
            self.0.clone()
        }
        fn pid(&self) -> String {
            "none".into()
        }
        fn with_window(&self, _: &mut dyn FnMut(&slint::Window)) {}
        fn canvas(&self, _: &mut dyn FnMut(&mut vs_canvas::Canvas)) {}
        fn draw_box(&self, _: Box<dyn FnOnce(Roi)>) {}
        fn draw_no_box(&self) {}
        fn show_live(&self, _: Option<&Mat>) {}
        fn set_reference(&self, _: &Mat) -> bool {
            false
        }
        fn ai_reference(&self, _: Box<dyn FnOnce(bool)>) {}
        fn status(&self, _: &str, _: u64) {}
        fn closed(&self) {}
    }

    /// Python reads a moved box at once, so no recording has this: a reading
    /// that ends when the list is another one already.
    #[test]
    fn a_late_reading_stays_out_of_another_list() {
        let root = std::env::temp_dir().join(format!("vs-win-tools-unit-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let mut s = Setup::new(&root, Arc::new(Settings::in_memory()));
        s.start_camera = Arc::new(|_, _| panic!("a test asked for a real camera"));
        let panel = FindParts::new(Rc::new(Nobody(Controller::new(s).unwrap())), Kind::Text);
        let (here, moved) = ([10, 10, 40, 12], [12, 10, 40, 12]);
        // (where it was read, the row, the text afterwards)
        for (read, row, text) in [(moved, 0, "R15"), (here, 0, "read"), (here, 1, "R15")] {
            panel.s.borrow_mut().parts = vec![Part { rect: here, text: Some("R15".into()), ..Part::default() }];
            panel.s.borrow_mut().reading = vec![(row, read, Task::run("read-box", || Ok(("read".into(), 0.9))))];
            let until = Instant::now() + Duration::from_secs(10);
            while !panel.s.borrow().reading.is_empty() {
                assert!(Instant::now() < until, "the reading never ends");
                std::thread::sleep(Duration::from_millis(2));
                panel.poll_reading();
            }
            assert_eq!(panel.parts()[0].text.as_deref(), Some(text), "read at {read:?} for row {row}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}
