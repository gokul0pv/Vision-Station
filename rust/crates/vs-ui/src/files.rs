//! The system's own file windows. `filter` is written as in Qt:
//! "Pictures (*.png *.jpg);;All files (*)".
//!
//! Use the `ask_...` functions: the answer comes to a closure, and the program's
//! windows go on meanwhile, as in Qt. The others return the answer, but on
//! Windows no window is drawn and no timer runs until the file window closes.
use crate::{theme, window};
use slint::Window;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Qt's filter text as (name, extensions); "*" for all files.
pub fn filters(text: &str) -> Vec<(String, Vec<String>)> {
    text.split(";;")
        .filter_map(|f| {
            let (name, rest) = f.rsplit_once('(')?;
            let ext = rest.trim_end().trim_end_matches(')').split_whitespace().map(|p| p.trim_start_matches("*.").to_string()).collect::<Vec<_>>();
            (!ext.is_empty()).then(|| (name.trim().to_string(), ext))
        })
        .collect()
}

/// `start`: a folder, or a file in one whose name is then proposed.
fn dialog(owner: Option<&Window>, title: &str, start: &Path, filter: &str) -> rfd::FileDialog {
    let mut d = rfd::FileDialog::new().set_title(title);
    if start.is_dir() {
        d = d.set_directory(start);
    } else {
        if let Some(p) = start.parent().filter(|p| p.is_dir()) {
            d = d.set_directory(p);
        }
        if let Some(n) = start.file_name() {
            d = d.set_file_name(n.to_string_lossy());
        }
    }
    for (name, ext) in filters(filter) {
        d = d.add_filter(name, &ext);
    }
    match owner {
        Some(w) => d.set_parent(&w.window_handle()),
        None => d,
    }
}

pub fn open(owner: Option<&Window>, title: &str, start: &Path, filter: &str) -> Option<PathBuf> {
    dialog(owner, title, start, filter).pick_file()
}
pub fn open_many(owner: Option<&Window>, title: &str, start: &Path, filter: &str) -> Vec<PathBuf> {
    dialog(owner, title, start, filter).pick_files().unwrap_or_default()
}
pub fn folder(owner: Option<&Window>, title: &str, start: &Path) -> Option<PathBuf> {
    dialog(owner, title, start, "").pick_folder()
}
/// Asks before replacing a file, as the system does.
pub fn save(owner: Option<&Window>, title: &str, start: &Path, filter: &str) -> Option<PathBuf> {
    dialog(owner, title, start, filter).save_file()
}

type Answer = Box<dyn FnOnce(Vec<PathBuf>)>;
thread_local! {
    static OPEN: RefCell<HashMap<u64, Answer>> = RefCell::new(HashMap::new());
    static NEXT: Cell<u64> = const { Cell::new(0) };
}

/// Runs `show` beside the window thread; `owner` takes no clicks or keys until
/// the answer (nothing chosen: empty) has come to `done`, on the window thread.
fn ask(owner: Option<&Window>, d: rfd::FileDialog, show: fn(rfd::FileDialog) -> Vec<PathBuf>, done: impl FnOnce(Vec<PathBuf>) + 'static) {
    let at = owner.map(window::address);
    if let Some(at) = at {
        theme::wait_at(at, 1);
    }
    let id = NEXT.replace(NEXT.get() + 1);
    let answer = move |v| {
        if let Some(at) = at {
            theme::wait_at(at, -1);
        }
        done(v);
    };
    OPEN.with_borrow_mut(|o| o.insert(id, Box::new(answer)));
    let come = move |v| if let Some(f) = OPEN.with_borrow_mut(|o| o.remove(&id)) { f(v) };
    #[cfg(feature = "testing")]
    if let Some(v) = crate::testing::file_answer() {
        return window::later(0, move || come(v));
    }
    // the answer comes in any case, or the owner would stay shut
    let show = move || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| show(d))).unwrap_or_default();
    if cfg!(windows) {
        std::thread::spawn(move || {
            let v = show();
            window::on_window_thread(move || come(v));
        });
    } else {
        window::later(0, move || come(show()));      // a Mac's file window belongs to the window thread and keeps it going
    }
}

pub fn ask_open(owner: Option<&Window>, title: &str, start: &Path, filter: &str, done: impl FnOnce(Option<PathBuf>) + 'static) {
    ask(owner, dialog(owner, title, start, filter), |d| d.pick_file().into_iter().collect(), |v| done(v.into_iter().next()));
}
pub fn ask_open_many(owner: Option<&Window>, title: &str, start: &Path, filter: &str, done: impl FnOnce(Vec<PathBuf>) + 'static) {
    ask(owner, dialog(owner, title, start, filter), |d| d.pick_files().unwrap_or_default(), done);
}
pub fn ask_folder(owner: Option<&Window>, title: &str, start: &Path, done: impl FnOnce(Option<PathBuf>) + 'static) {
    ask(owner, dialog(owner, title, start, ""), |d| d.pick_folder().into_iter().collect(), |v| done(v.into_iter().next()));
}
/// Asks before replacing a file, as the system does.
pub fn ask_save(owner: Option<&Window>, title: &str, start: &Path, filter: &str, done: impl FnOnce(Option<PathBuf>) + 'static) {
    ask(owner, dialog(owner, title, start, filter), |d| d.save_file().into_iter().collect(), |v| done(v.into_iter().next()));
}
