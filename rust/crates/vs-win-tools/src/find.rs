//! Find picture (finder_dialog.py): type or scan a barcode, and its saved
//! result pictures are there.
use crate::task::Task;
use slint::{Timer, TimerMode};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::{Rc, Weak};
use std::sync::Arc;
use std::time::Duration;
use vs_cv::{ops, Mat};
use vs_store::picture_index::{Picture, PictureIndex};

pub const COLUMNS: [&str; 5] = ["Barcode", "Date", "Time", "Job", "Result"];
pub const SHOW_AT_MOST: usize = 1000;
/// text, and the verdict looked for
pub const WHICH: [(&str, Option<&str>); 3] = [("All results", None), ("Rejected", Some("REJECT")), ("Accepted", Some("ACCEPT"))];
const CHOOSE: &str = "Choose a picture to see it here";
/// a file above this is a camera picture: read straight at a quarter of its size
const BIG: u64 = 1_500_000;
const REDUCED_4: i32 = 33;       // cv2.IMREAD_REDUCED_COLOR_4

/// The five cells of a picture's row, and the tone of the last.
pub fn cells(p: &Picture) -> ([String; 5], &'static str) {
    let verdict = match p.verdict {
        "" => String::new(),
        v => v[..1].to_string() + &v[1..].to_lowercase(),
    };
    let tone = match p.verdict {
        "" => "",
        "ACCEPT" => "pass",
        _ => "fail",
    };
    let code = if p.code.is_empty() { "-".into() } else { p.code.clone() };
    ([code, p.day.clone(), p.time.clone(), p.job.clone() + if p.original { "  (original)" } else { "" }, verdict], tone)
}

/// What the window asks the system to open.
#[derive(Debug, Clone, PartialEq)]
pub enum Open {
    /// the picture itself, in its own program
    Picture(PathBuf),
    /// its folder, with the picture selected
    InFolder(PathBuf),
}
/// Asks the system; false when it could not.
pub fn open(what: &Open) -> bool {
    use std::process::Command;
    let done = |c: &mut Command| c.spawn().is_ok();
    let program = if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = program;
        match what {
            Open::InFolder(p) if p.is_file() => done(Command::new("explorer").raw_arg(format!("/select,\"{}\"", p.display()))),
            Open::Picture(p) | Open::InFolder(p) => done(Command::new("explorer").arg(p)),
        }
    }
    #[cfg(not(windows))]
    match what {
        Open::Picture(p) => done(Command::new(program).arg(p)),
        Open::InFolder(p) if p.is_dir() => done(Command::new(program).arg(p)),
        Open::InFolder(p) => done(Command::new(program).arg(p.parent().unwrap_or(p))),
    }
}
/// The picture for the preview.
pub fn read(path: &Path) -> Option<Mat> {
    let big = std::fs::metadata(path).ok()?.len() > BIG;
    let m = vs_engine::imio::imread(path, if big { REDUCED_4 } else { ops::IMREAD_COLOR })?;
    // an AVIF is always read whole
    let avif = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("avif"));
    if avif && m.cols() > 2000 { ops::resize(&m, m.cols() as i32 / 4, m.rows() as i32 / 4, ops::AREA).ok() } else { Some(m) }
}
fn relative(p: &Picture) -> String {
    Path::new(&p.path).strip_prefix(&p.root).map_or_else(|_| p.path.clone(), |r| r.to_string_lossy().into_owned())
}
fn thousands(n: usize) -> String {
    let s = n.to_string();
    s.chars().enumerate().flat_map(|(i, c)| [(i > 0 && (s.len() - i) % 3 == 0).then_some(','), Some(c)]).flatten().collect()
}

#[derive(Clone, Default)]
pub struct View {
    pub rows: Vec<Arc<Picture>>,
    pub current: Option<usize>,
    pub preview: Option<Mat>,
    /// shown in the picture's place while there is none
    pub words: &'static str,
    /// below the results folder, and in full
    pub place: String,
    pub path: String,
    pub status: String,
}
struct State {
    query: String,
    which: usize,
    originals: bool,
    version: Option<u64>,
    total: usize,
    entered: Option<(String, String)>,
    /// as the status line says
    scanning: bool,
    shown: Option<String>,
    loading: Option<(String, Task<Mat>)>,
    loads: usize,
    v: View,
}
type Show = Box<dyn Fn(&View)>;
pub struct Finder {
    me: Weak<Finder>,
    index: Arc<PictureIndex>,
    folders: Box<dyn Fn() -> Vec<PathBuf>>,
    open: Box<dyn Fn(&Open) -> bool>,
    s: RefCell<State>,
    show: RefCell<Option<Show>>,
    timer: Timer,
    load: Timer,
    wait: Timer,
}
impl Finder {
    /// `folders`: the folders to search, asked again each time the window
    /// opens; `open`: `find::open`.
    pub fn new(index: Arc<PictureIndex>, folders: impl Fn() -> Vec<PathBuf> + 'static, open: impl Fn(&Open) -> bool + 'static) -> Rc<Finder> {
        let me = Rc::new_cyclic(|me| Finder {
            me: me.clone(), index, folders: Box::new(folders), open: Box::new(open),
            s: RefCell::new(State { query: String::new(), which: 0, originals: false, version: None, total: 0, entered: None, scanning: false, shown: None, loading: None, loads: 0,
                                    v: View { words: CHOOSE, ..Default::default() } }),
            show: RefCell::new(None), timer: Timer::default(), load: Timer::default(), wait: Timer::default(),
        });
        let weak = me.me.clone();
        me.timer.start(TimerMode::Repeated, Duration::from_millis(500), move || if let Some(me) = weak.upgrade() { me.poll() });
        me.refresh();
        me
    }
    pub fn on_view(&self, f: impl Fn(&View) + 'static) {
        *self.show.borrow_mut() = Some(Box::new(f));
        self.update();
    }
    pub fn view(&self) -> View {
        self.s.borrow().v.clone()
    }
    fn update(&self) {
        let v = self.view();
        if let Some(f) = &*self.show.borrow() {
            f(&v);
        }
    }
    /// The folders as Settings has them now, walked again in the background;
    /// what was indexed before is searched meanwhile.
    pub fn refresh(&self) {
        let f: Vec<String> = (self.folders)().iter().map(|p| p.to_string_lossy().into_owned()).collect();
        self.index.set_roots(&f.iter().map(String::as_str).collect::<Vec<_>>());
        self.index.scan_in_background();
        self.search();
    }
    fn poll(&self) {
        if self.s.borrow().version != Some(self.index.version()) {
            self.search();
        } else if self.index.scanning() != self.s.borrow().scanning {
            self.say_status();
            self.update();
        }
    }

    pub fn set_query(&self, t: &str) {
        self.s.borrow_mut().query = t.into();
        self.search();
    }
    pub fn set_which(&self, i: usize) {
        self.s.borrow_mut().which = i.min(WHICH.len() - 1);
        self.search();
    }
    /// The untouched camera pictures too.
    pub fn set_originals(&self, on: bool) {
        self.s.borrow_mut().originals = on;
        self.search();
    }
    fn search(&self) {
        let row = {
            let s = &mut *self.s.borrow_mut();
            s.version = Some(self.index.version());
            let keep = s.v.current.and_then(|i| s.v.rows.get(i)).map(|p| p.path.clone());
            let (found, total) = self.index.search(&s.query, SHOW_AT_MOST, WHICH[s.which].1, s.originals);
            let same = keep.and_then(|k| found.iter().position(|p| p.path == k));
            let row = same.or((!found.is_empty() && !vs_core::py::strip(&s.query).is_empty()).then_some(0));
            (s.v.rows, s.total, s.v.current) = (found, total, None);
            row
        };
        self.choose(row);
        self.say_status();
        self.update();
    }
    fn say_status(&self) {
        let s = &mut *self.s.borrow_mut();
        let roots = self.index.roots();
        if roots.is_empty() {
            s.v.status = "No result folder yet - set one in Settings > Results to keep each part's pictures.".into();
            return;
        }
        let mut t = format!("{} of {} pictures", s.total, thousands(self.index.len()));
        if s.v.rows.len() < s.total {
            t += &format!(" (the newest {} listed - type more to narrow it)", s.v.rows.len());
        }
        s.scanning = self.index.scanning();
        if s.scanning {
            t += "   -   looking through the folders...";
        }
        s.v.status = format!("{t}   -   {}", roots.join("; "));
    }
    /// Enter in the box, with which a scanner ends every code: the newest
    /// picture of that code; Enter again opens its folder.
    pub fn enter(&self) {
        let again = {
            let s = self.s.borrow();
            let cur = s.v.current.and_then(|i| s.v.rows.get(i));
            cur.is_some_and(|p| s.entered.as_ref().is_some_and(|e| e.0 == s.query && e.1 == p.path))
        };
        if again {
            return self.show_in_folder();
        }
        self.first();
        let s = &mut *self.s.borrow_mut();
        if let Some(p) = s.v.rows.first() {
            s.entered = Some((s.query.clone(), p.path.clone()));
        }
    }
    /// Down in the box: into the list. False when it is empty.
    pub fn first(&self) -> bool {
        let any = !self.s.borrow().v.rows.is_empty();
        if any {
            self.select(0);
        }
        any
    }
    pub fn select(&self, row: usize) {
        self.choose(Some(row));
        self.update();
    }
    fn choose(&self, row: Option<usize>) {
        let s = &mut *self.s.borrow_mut();
        s.v.current = row.filter(|r| *r < s.v.rows.len());
        let Some(p) = s.v.current.map(|r| s.v.rows[r].clone()) else {
            (s.shown, s.loading, s.v.preview, s.v.words) = (None, None, None, CHOOSE);
            s.v.place.clear();
            s.v.path.clear();
            return;
        };
        if s.shown.as_ref() == Some(&p.path) {
            return;
        }
        s.shown = Some(p.path.clone());
        s.v.place = relative(&p);
        s.v.path = p.path.clone();
        // read once typing pauses, not a picture per key press
        let me = self.me.clone();
        self.load.start(TimerMode::SingleShot, Duration::from_millis(90), move || if let Some(me) = me.upgrade() { me.start_reading() });
    }
    fn start_reading(&self) {
        let s = &mut *self.s.borrow_mut();
        let Some(path) = s.shown.clone() else { return };
        let file = path.clone();
        s.loads += 1;
        s.loading = Some((path, Task::run("find-picture", move || read(Path::new(&file)).ok_or_else(String::new))));
        let me = self.me.clone();
        self.wait.start(TimerMode::Repeated, Duration::from_millis(15), move || if let Some(me) = me.upgrade() { me.read_done() });
    }
    fn read_done(&self) {
        {
            let s = &mut *self.s.borrow_mut();
            let Some((path, task)) = &s.loading else { return self.wait.stop() };
            let Some(got) = task.take() else { return };
            self.wait.stop();
            let mine = s.shown.as_ref() == Some(path);
            s.loading = None;
            if !mine {
                return;                          // a newer choice is on its way
            }
            s.v.words = "This picture cannot be read - it may have been moved";
            s.v.preview = got.ok();
        }
        self.update();
    }
    fn current(&self) -> Option<Arc<Picture>> {
        let s = self.s.borrow();
        s.v.current.and_then(|i| s.v.rows.get(i).cloned())
    }
    /// How many pictures were read for the preview.
    pub fn loads(&self) -> usize {
        self.s.borrow().loads
    }
    /// A picture chosen is on its way to the preview.
    pub fn reading(&self) -> bool {
        self.load.running() || self.wait.running()
    }
    pub fn show_in_folder(&self) {
        if let Some(p) = self.current() {
            let path = PathBuf::from(&p.path);
            (self.open)(&Open::InFolder(if path.exists() { path } else { path.parent().map_or_else(PathBuf::new, Path::to_path_buf) }));
        }
    }
    pub fn open_picture(&self) {
        if let Some(p) = self.current().map(|p| PathBuf::from(&p.path)).filter(|p| p.exists()) {
            (self.open)(&Open::Picture(p));
        }
    }
}
